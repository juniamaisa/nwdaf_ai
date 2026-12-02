"""Re-derive the headline facts of the reference evidence from raw files (used by docs/recovery_report.md and
docs/validation_report.md). Read-only on results/reference/.  Usage: python scripts/verify_reference.py"""
import json
import sys
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[1] / "results" / "reference"
O = R / "operational_network"
out = {}


def run(exp, rid, mode=O):
    d = mode / exp / rid
    return d, json.loads((d / "manifest.json").read_text())


d, m = run("E13", "20261128T233121-paper")
ms = pd.read_csv(d / "milestones.csv")
out["E13"] = f"{int(ms.passed.sum())}/{len(ms)} milestones ({m['status']})"
d, m = run("E13", "20261128T224658-paper")
ms = pd.read_csv(d / "milestones.csv")
out["E13_superseded"] = f"{int(ms.passed.sum())}/{len(ms)} (D14)"
d, m = run("E21", "20261129T170509-paper")
c = pd.read_csv(d / "checks.csv") if (d / "checks.csv").exists() else pd.read_csv(sorted(d.glob("*.csv"))[0])
pc = "passed" if "passed" in c else c.columns[-1]
out["E21"] = f"{int(c[pc].sum())}/{len(c)} checks; failed: {c[~c[pc].astype(bool)].iloc[:, 0].tolist()}"
for rid in sorted(p.name for p in (O / "E24").iterdir()):
    d, m = run("E24", rid)
    f = d / "checks.csv"
    if f.exists():
        c = pd.read_csv(f)
        out[f"E24 {rid}"] = f"{int(c.passed.sum())}/{len(c)} checks; failed: {c[~c.passed].check.tolist()} ({m['status']})"
    else:
        out[f"E24 {rid}"] = f"{m['status']} (no checks.csv)"
d, m = run("E15L", "20261129T090713-paper")
r = pd.read_csv(d / "runs.csv")
eq = [c for c in r.columns if "equal" in c or "replay" in c]
out["E15L"] = f"{len(r)} live runs; replay-equality columns {eq}: " + \
    ", ".join(f"{c}={int(r[c].sum())}" for c in eq if r[c].dtype == bool)
for rid in ("20261128T233352-paper", "20261129T091059-paper"):
    d, m = run("E17", rid)
    s = pd.read_csv(d / "summary.csv")
    out[f"E17 {rid}"] = s.to_dict("records")
d, m = run("E18D", "20261129T091627-paper")
out["E18D"] = pd.read_csv(d / "summary.csv").to_dict("records")
junit = list(R.rglob("junit.xml"))
for j in junit:
    t = j.read_text()
    out[f"tests {j.relative_to(R)}"] = t[t.find("<testsuite "):t.find(">", t.find("<testsuite ")) + 1]
for k, v in out.items():
    print(f"{k}: {v}")
sys.exit(0)
