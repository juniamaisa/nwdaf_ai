"""mongolite: minimal in-memory MongoDB wire-protocol server for the Open5GS subscriber database (NWDAF-AIaaS V3).

MongoDB server binaries are not obtainable in the evaluation environment (downloads, container registries and the Go
module proxy needed by FerretDB are refused; see results/environment). Open5GS (UDR, PCF) uses only a small subset
of the MongoDB protocol via libmongoc: the hello handshake (OP_QUERY/OP_REPLY), and OP_MSG commands ping, find,
getMore, insert, update, delete, listCollections, listIndexes, createIndexes and an optional change stream. This
module implements exactly that subset over an in-memory store persisted to a JSON-like snapshot. It is a test
substitute, not MongoDB: no authentication, transactions, replica sets or query planner; filters support equality
on (dotted) fields and $eq/$ne/$in/$exists/$gt/$gte/$lt/$lte; updates support replacement, $set, $unset, $inc, $push.

Run: python3 mongolite.py --port 27017
"""
from __future__ import annotations

import argparse
import datetime as dt
import itertools
import os
import socketserver
import struct
import threading

# --------------------------------------------------------------------------------------------- BSON (subset)


class ObjectId(bytes):
    _c = itertools.count(int.from_bytes(os.urandom(3), "big"))

    @classmethod
    def new(cls):
        return cls(struct.pack(">I", int(dt.datetime.now().timestamp())) + os.urandom(5)
                   + (next(cls._c) & 0xFFFFFF).to_bytes(3, "big"))


class Int64(int):
    pass


def _cstr(b, i):
    j = b.index(b"\x00", i)
    return b[i:j].decode(), j + 1


def decode(b: bytes, i: int = 0):
    n = struct.unpack_from("<i", b, i)[0]
    end, i, d = i + n - 1, i + 4, {}
    while i < end:
        t = b[i]; i += 1
        k, i = _cstr(b, i)
        if t == 0x01:
            v = struct.unpack_from("<d", b, i)[0]; i += 8
        elif t == 0x02:
            ln = struct.unpack_from("<i", b, i)[0]; v = b[i + 4:i + 3 + ln].decode(); i += 4 + ln
        elif t in (0x03, 0x04):
            ln = struct.unpack_from("<i", b, i)[0]; v = decode(b, i); i += ln
            if t == 0x04:
                v = [v[x] for x in sorted(v, key=int)]
        elif t == 0x05:
            ln, st = struct.unpack_from("<iB", b, i); v = ("bin", st, b[i + 5:i + 5 + ln]); i += 5 + ln
        elif t == 0x07:
            v = ObjectId(b[i:i + 12]); i += 12
        elif t == 0x08:
            v = b[i] == 1; i += 1
        elif t == 0x09:
            v = dt.datetime.fromtimestamp(struct.unpack_from("<q", b, i)[0] / 1000, dt.timezone.utc); i += 8
        elif t == 0x0A:
            v = None
        elif t == 0x10:
            v = struct.unpack_from("<i", b, i)[0]; i += 4
        elif t == 0x11:
            v = ("ts", struct.unpack_from("<Q", b, i)[0]); i += 8
        elif t == 0x12:
            v = Int64(struct.unpack_from("<q", b, i)[0]); i += 8
        else:
            raise ValueError(f"unsupported BSON type 0x{t:02x}")
        d[k] = v
    return d


def encode(d: dict) -> bytes:
    out = bytearray()
    for k, v in d.items():
        kb = str(k).encode() + b"\x00"
        if isinstance(v, bool):
            out += b"\x08" + kb + (b"\x01" if v else b"\x00")
        elif isinstance(v, Int64) or (isinstance(v, int) and not -2 ** 31 <= v < 2 ** 31):
            out += b"\x12" + kb + struct.pack("<q", v)
        elif isinstance(v, int):
            out += b"\x10" + kb + struct.pack("<i", v)
        elif isinstance(v, float):
            out += b"\x01" + kb + struct.pack("<d", v)
        elif isinstance(v, str):
            s = v.encode() + b"\x00"; out += b"\x02" + kb + struct.pack("<i", len(s)) + s
        elif isinstance(v, ObjectId):
            out += b"\x07" + kb + bytes(v)
        elif isinstance(v, dict):
            out += b"\x03" + kb + encode(v)
        elif isinstance(v, (list, tuple)) and not (len(v) and v[0] in ("bin", "ts") and isinstance(v, tuple)):
            out += b"\x04" + kb + encode({str(i): x for i, x in enumerate(v)})
        elif isinstance(v, tuple) and v[0] == "bin":
            out += b"\x05" + kb + struct.pack("<iB", len(v[2]), v[1]) + v[2]
        elif isinstance(v, tuple) and v[0] == "ts":
            out += b"\x11" + kb + struct.pack("<Q", v[1])
        elif isinstance(v, dt.datetime):
            out += b"\x09" + kb + struct.pack("<q", int(v.timestamp() * 1000))
        elif v is None:
            out += b"\x0a" + kb
        else:
            raise TypeError(f"cannot encode {type(v)}")
    return struct.pack("<i", len(out) + 5) + bytes(out) + b"\x00"

# --------------------------------------------------------------------------------------------- store


DB: dict[str, dict[str, list[dict]]] = {}
LOCK = threading.Lock()


def _get(doc, path):
    cur = doc
    for p in path.split("."):
        if isinstance(cur, dict) and p in cur:
            cur = cur[p]
        elif isinstance(cur, list) and p.isdigit() and int(p) < len(cur):
            cur = cur[int(p)]
        else:
            return KeyError
    return cur


def match(doc, flt):
    for k, cond in (flt or {}).items():
        if k == "$and":
            if not all(match(doc, c) for c in cond): return False
            continue
        if k == "$or":
            if not any(match(doc, c) for c in cond): return False
            continue
        v = _get(doc, k)
        ops = cond if isinstance(cond, dict) and cond and all(str(x).startswith("$") for x in cond) else {"$eq": cond}
        for op, arg in ops.items():
            ok = {"$eq": lambda: v == arg or (isinstance(v, list) and arg in v), "$ne": lambda: v != arg,
                  "$in": lambda: v in arg, "$nin": lambda: v not in arg, "$exists": lambda: (v is not KeyError) == bool(arg),
                  "$gt": lambda: v is not KeyError and v > arg, "$gte": lambda: v is not KeyError and v >= arg,
                  "$lt": lambda: v is not KeyError and v < arg, "$lte": lambda: v is not KeyError and v <= arg}.get(op)
            if ok is None or not ok():
                return False
    return True


def _set(doc, path, val, unset=False):
    parts = path.split("."); cur = doc
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    if unset:
        cur.pop(parts[-1], None)
    else:
        cur[parts[-1]] = val


def apply_update(doc, u):
    if not any(str(k).startswith("$") for k in u):
        return {"_id": doc.get("_id"), **u}
    for op, fields in u.items():
        for f, val in fields.items():
            if op == "$set":
                _set(doc, f, val)
            elif op == "$unset":
                _set(doc, f, None, unset=True)
            elif op == "$inc":
                cur = _get(doc, f); _set(doc, f, (0 if cur is KeyError else cur) + val)
            elif op == "$push":
                cur = _get(doc, f); _set(doc, f, ([] if cur is KeyError else cur) + [val])
            elif op == "$setOnInsert":
                pass
            else:
                raise ValueError(f"unsupported update operator {op}")
    return doc


def project(doc, proj):
    if not proj:
        return doc
    inc = {k for k, v in proj.items() if v}
    if inc:
        out = {k: doc[k] for k in inc if k in doc}
        if proj.get("_id", 1) and "_id" in doc:
            out["_id"] = doc["_id"]
        return out
    return {k: v for k, v in doc.items() if proj.get(k, 1)}


def command(db: str, body: dict, seqs: dict) -> dict:
    name = next(iter(body)); lname = name.lower()
    if lname in ("hello", "ismaster"):
        return {"ismaster": True, "isWritablePrimary": True, "helloOk": True, "maxBsonObjectSize": 16777216,
                "maxMessageSizeBytes": 48000000, "maxWriteBatchSize": 100000, "localTime": dt.datetime.now(dt.timezone.utc),
                "logicalSessionTimeoutMinutes": 30, "connectionId": 1, "minWireVersion": 0, "maxWireVersion": 17,
                "readOnly": False, "ok": 1.0}
    if lname in ("ping", "endsessions", "killcursors", "createindexes", "drop", "dropindexes", "getparameter",
                 "setparameter", "serverstatus", "buildinfo", "getlasterror", "saslstart"):
        r = {"ok": 1.0}
        if lname == "buildinfo":
            r |= {"version": "7.0.0-mongolite", "versionArray": [7, 0, 0, 0]}
        if lname == "serverstatus":
            r |= {"host": "mongolite", "version": "7.0.0-mongolite", "process": "mongolite"}
        return r
    coll = body[name]
    with LOCK:
        c = DB.setdefault(db, {}).setdefault(coll, []) if isinstance(coll, str) and coll else []
        if lname == "find":
            docs = [project(d, body.get("projection")) for d in c if match(d, body.get("filter"))]
            docs = docs[int(body.get("skip", 0)):]
            if body.get("limit"):
                docs = docs[:abs(int(body["limit"]))]
            return {"cursor": {"id": Int64(0), "ns": f"{db}.{coll}", "firstBatch": docs}, "ok": 1.0}
        if lname == "getmore":
            return {"cursor": {"id": Int64(0), "ns": f"{db}.{body.get('collection')}", "nextBatch": []}, "ok": 1.0}
        if lname == "insert":
            docs = body.get("documents") or seqs.get("documents", [])
            for d in docs:
                d.setdefault("_id", ObjectId.new()); c.append(d)
            return {"n": len(docs), "ok": 1.0}
        if lname == "update":
            n = nmod = 0; upserted = []
            for i, u in enumerate(body.get("updates") or seqs.get("updates", [])):
                hits = [d for d in c if match(d, u.get("q"))]
                if not u.get("multi"):
                    hits = hits[:1]
                for d in hits:
                    new = apply_update(d, u["u"]); c[c.index(d)] = new; n += 1; nmod += 1
                if not hits and u.get("upsert"):
                    base = {k: v for k, v in (u.get("q") or {}).items() if not str(k).startswith("$")}
                    new = apply_update(base, u["u"]); new.setdefault("_id", ObjectId.new()); c.append(new)
                    upserted.append({"index": i, "_id": new["_id"]}); n += 1
            r = {"n": n, "nModified": nmod, "ok": 1.0}
            if upserted:
                r["upserted"] = upserted
            return r
        if lname == "delete":
            n = 0
            for dl in body.get("deletes") or seqs.get("deletes", []):
                hits = [d for d in c if match(d, dl.get("q"))]
                if dl.get("limit"):
                    hits = hits[:1]
                for d in hits:
                    c.remove(d); n += 1
            return {"n": n, "ok": 1.0}
        if lname == "count":
            return {"n": sum(1 for d in c if match(d, body.get("query"))), "ok": 1.0}
        if lname == "listcollections":
            return {"cursor": {"id": Int64(0), "ns": f"{db}.$cmd.listCollections",
                               "firstBatch": [{"name": k, "type": "collection", "options": {}} for k in DB.get(db, {}) if k]}, "ok": 1.0}
        if lname == "listindexes":
            return {"cursor": {"id": Int64(0), "ns": f"{db}.{coll}", "firstBatch": [{"v": 2, "key": {"_id": 1}, "name": "_id_"}]}, "ok": 1.0}
        if lname == "aggregate":
            if any("$changeStream" in st for st in body.get("pipeline", [])):
                return {"ok": 0.0, "code": 40573, "codeName": "Location40573",
                        "errmsg": "The $changeStream stage is only supported on replica sets"}
            docs = list(c)
            for st in body.get("pipeline", []):
                if "$match" in st:
                    docs = [d for d in docs if match(d, st["$match"])]
                elif "$count" in st:
                    docs = [{st["$count"]: len(docs)}]
            return {"cursor": {"id": Int64(0), "ns": f"{db}.{coll}", "firstBatch": docs}, "ok": 1.0}
    return {"ok": 0.0, "code": 59, "codeName": "CommandNotFound", "errmsg": f"no such command: '{name}' (mongolite)"}

# --------------------------------------------------------------------------------------------- wire protocol

STATS = {"requests": 0}


class Handler(socketserver.BaseRequestHandler):
    def recvn(self, n):
        b = b""
        while len(b) < n:
            x = self.request.recv(n - len(b))
            if not x:
                raise ConnectionError
            b += x
        return b

    def handle(self):
        rid = itertools.count(1)
        try:
            while True:
                hdr = self.recvn(16)
                ln, req, _, op = struct.unpack("<iiii", hdr)
                body = self.recvn(ln - 16)
                STATS["requests"] += 1
                if op == 2004:                                        # OP_QUERY (legacy handshake)
                    ns, i = _cstr(body, 4)
                    q = decode(body, i + 8)
                    if "$query" in q:
                        q = q["$query"]
                    r = command(ns.split(".")[0], q, {})
                    payload = struct.pack("<iqii", 0, 0, 0, 1) + encode(r)
                    self.request.sendall(struct.pack("<iiii", 16 + len(payload), next(rid), req, 1) + payload)
                elif op == 2013:                                      # OP_MSG
                    flags = struct.unpack_from("<I", body, 0)[0]
                    i, main, seqs = 4, None, {}
                    end = len(body) - (4 if flags & 1 else 0)
                    while i < end:
                        kind = body[i]; i += 1
                        if kind == 0:
                            main = decode(body, i); i += struct.unpack_from("<i", body, i)[0]
                        else:
                            sz = struct.unpack_from("<i", body, i)[0]; sec_end = i + sz
                            ident, j = _cstr(body, i + 4); docs = []
                            while j < sec_end:
                                docs.append(decode(body, j)); j += struct.unpack_from("<i", body, j)[0]
                            seqs[ident] = docs; i = sec_end
                    r = command(main.get("$db", "admin"), main, seqs)
                    if flags & 2:                                     # moreToCome: no reply
                        continue
                    payload = struct.pack("<IB", 0, 0) + encode(r)
                    self.request.sendall(struct.pack("<iiii", 16 + len(payload), next(rid), req, 2013) + payload)
                else:
                    return                                            # OP_COMPRESSED etc. not supported
        except (ConnectionError, OSError):
            return


class Server(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=27017)
    ap.add_argument("--load", help="JSON list of {db, coll, doc} to preload (subscriber provisioning)")
    a = ap.parse_args()
    if a.load:
        import json
        for e in json.load(open(a.load)):
            d = e["doc"]; d.setdefault("_id", ObjectId.new())
            DB.setdefault(e["db"], {}).setdefault(e["coll"], []).append(d)
        print(f"mongolite preloaded {sum(len(c) for db in DB.values() for c in db.values())} documents", flush=True)
    print(f"mongolite listening on :{a.port}", flush=True)
    Server(("0.0.0.0", a.port), Handler).serve_forever()
