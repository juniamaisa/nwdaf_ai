"""User-plane workload for the V3 5GC testbed (stdlib only; runs in the UE and DN containers).

send: paced UDP from the UE's PDU-session address (uesimtun0) to the DN, following a rate profile
      (one value per `period` seconds, in Mbit/s). Traffic is encapsulated by the UERANSIM gNB in GTP-U, forwarded
      by the Open5GS UPF (ogstun) and delivered to the DN, so the UPF's counters reflect it.
sink: UDP receiver in the DN; counts bytes per second (used to measure delivered rate and loss).

  python3 trafficgen.py send --profile /p/profile.json --bind 10.45.0.2 --dst 10.56.0.10:5001
  python3 trafficgen.py sink --port 5001 --out /p/sink.jsonl
"""
import argparse
import json
import socket
import time

PKT = 1200          # UDP payload bytes
TICK = 0.005        # pacing granularity (s)


def send(profile, bind, dst, period, log):
    host, port = dst.split(":")
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 << 20)
    s.bind((bind, 0))
    payload = bytearray(PKT)
    t0 = time.monotonic()
    sent_total, credit, seq, rows, last = 0, 0.0, 0, [], t0
    for i, mbps in enumerate(profile):
        seg_end, sent = t0 + (i + 1) * period, 0
        pps = mbps * 1e6 / 8 / (PKT + 28)          # PKT + 28 = IP packet size (what ogstun counts)
        while (now := time.monotonic()) < seg_end:
            credit += pps * (now - last); last = now   # credit by elapsed time (sleep overshoot is not lost)
            while credit >= 1:
                payload[:8] = seq.to_bytes(8, "big")
                try:
                    s.sendto(payload, (host, int(port))); sent += 1; seq += 1
                except OSError:
                    pass
                credit -= 1
            time.sleep(max(0.0, min(TICK, seg_end - time.monotonic())))
        rows.append({"i": i, "t_wall": time.time(), "target_mbps": mbps, "sent_pkts": sent})
        sent_total += sent
    if log:
        with open(log, "w") as f:
            f.write("\n".join(json.dumps(r) for r in rows))
    print(json.dumps({"segments": len(profile), "packets": sent_total, "duration_s": time.monotonic() - t0}))


def sink(port, out):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20)
    s.bind(("0.0.0.0", port)); s.settimeout(1.0)
    f = open(out, "a", buffering=1) if out else None
    sec, b, n, maxseq = int(time.time()), 0, 0, -1
    while True:
        try:
            d = s.recv(65535); b += len(d); n += 1
            maxseq = max(maxseq, int.from_bytes(d[:8], "big"))
        except socket.timeout:
            pass
        if (now := int(time.time())) != sec:
            if f and n:
                f.write(json.dumps({"t": sec, "bytes": b, "pkts": n, "max_seq": maxseq}) + "\n")
            sec, b, n = now, 0, 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("send"); a.add_argument("--profile", required=True); a.add_argument("--bind", default="10.45.0.2")
    a.add_argument("--dst", default="10.56.0.10:5001"); a.add_argument("--log")
    b = sp.add_parser("sink"); b.add_argument("--port", type=int, default=5001); b.add_argument("--out")
    x = ap.parse_args()
    if x.cmd == "send":
        p = json.load(open(x.profile))
        send(p["mbps"], x.bind, x.dst, p["period_s"], x.log)
    else:
        sink(x.port, x.out)
