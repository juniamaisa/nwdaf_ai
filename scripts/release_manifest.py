"""Write or verify RELEASE_MANIFEST.json: release metadata and SHA-256 of every file of the reference evidence and
of the datasets/models shipped in data/ and protocols/formal/tla2tools.jar.

  python scripts/release_manifest.py            write RELEASE_MANIFEST.json
  python scripts/release_manifest.py --verify   check the files against RELEASE_MANIFEST.json (exit 1 on mismatch)
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "RELEASE_MANIFEST.json"
TREES = ["results/reference", "data"]
FILES = ["protocols/formal/tla2tools.jar"]
META = {
    "name": "NWDAF-AIaaS",
    "version": "1.1.0",
    "release_date": "2026-12-02",
    "derived_from": {
        "artifact": "NWDAF_AIaaS_final (final compliance pass)",
        "identifier": "ZIP comment 2e1fa594, 2026-11-29",
        "evidence": "results/ of that artifact, copied byte-identically to results/reference/",
    },
    "pinned_sources": {
        "open5gs": "56ef05959143 (v2.8.0)",
        "ueransim": "4f45e18f80b0 (v3.3.0)",
        "3gpp_openapi": "jdegre/5GC_APIs 117674b61cd9ae4f68f5b5f91ec63686b8930cab (Rel-18)",
    },
    "license": "not selected (see LICENSE)",
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def collect() -> dict:
    paths = [p for t in TREES for p in sorted((ROOT / t).rglob("*")) if p.is_file()] + [ROOT / f for f in FILES]
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in paths}


def main() -> int:
    if "--verify" in sys.argv:
        ref = json.loads(OUT.read_text())["sha256"]
        cur = collect()
        bad = sorted(k for k in ref if cur.get(k) != ref[k])
        extra = sorted(set(cur) - set(ref))
        print(f"{len(ref)} files in manifest, {len(bad)} missing/changed, {len(extra)} not in manifest")
        for k in bad[:20] + extra[:20]:
            print("  ", k)
        return 1 if bad or extra else 0
    files = collect()
    OUT.write_text(json.dumps({**META, "file_count": len(files), "sha256": files}, indent=1) + "\n", newline="\n")
    print(f"wrote {OUT.name}: {len(files)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
