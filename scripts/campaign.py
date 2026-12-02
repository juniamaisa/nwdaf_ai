"""Experiment campaigns: plan, execute one step, finalize, compare (called by run_experiments.sh in the runner image).

A campaign is one directory results/runs/<campaign_id>/ (= NWDAF_RESULTS) holding every run of one execution of the
methodology, campaign.json (profile, git commit, code hash, image ids, per-step status) and, after `finalize`, the
analysis outputs, campaign_report.md and SHA256SUMS. Reference evidence (results/reference/) is only read.

  plan      --profile P [--experiment IDS]     ordered steps (JSON) honouring the registry order and `needs`
  step      ID --profile P                     run one step (TESTS, FORMAL, E00 or an experiment via main.run_experiment)
  finalize  --profile P                        statistics, tables, figures, verification, report, checksums
  compare                                      campaign vs reference (macros, pass counts) -> comparison.md
  regen-reference                              re-run the analysis on a copy of results/reference and diff the outputs
  list                                         registry
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OMP_NUM_THREADS", "1")

from nwdaf.common import REFERENCE, RESULTS, load_yaml  # noqa: E402

REG = load_yaml("experiments.yaml")["registry"]
CJ = RESULTS / "campaign.json"


def state() -> dict:
    return json.loads(CJ.read_text()) if CJ.exists() else {}


def save(st: dict):
    CJ.parent.mkdir(parents=True, exist_ok=True)
    CJ.write_text(json.dumps(st, indent=1))


def plan(profile: str, ids: list[str] | None) -> list[dict]:
    order = list(REG)
    if ids:
        unknown = [i for i in ids if i not in REG]
        if unknown:
            raise SystemExit(f"unknown experiment id(s): {unknown}; see ./run_experiments.sh --list")
        blocked = [i for i in ids if REG[i]["status"] in ("BLOCKED", "NOT_APPLICABLE")]
        if blocked:
            raise SystemExit(f"{blocked}: {[REG[i]['status'] + ' - ' + REG[i]['objective'] for i in blocked]}")
        hist = [i for i in ids if REG[i]["status"] == "HISTORICAL"]
        if hist:
            print(f"note: {hist} are HISTORICAL (V1/V2); they run in their original execution mode and are not part of "
                  f"the final methodology", file=sys.stderr)
        sel = [i for i in order if i in ids]
    else:
        sel = [i for i in order if REG[i]["status"] == "FINAL"]
    steps = []
    for i in sel:
        e = REG[i]
        missing = [n for n in e.get("needs", []) if n not in sel]
        steps.append({"id": i, "testbed": bool(e.get("testbed")), "kind": e.get("kind", "experiment"),
                      "mode": e.get("mode"), "needs_missing_in_plan": missing})
    return steps


def _image_ids() -> dict:
    out = subprocess.run("docker image inspect --format '{{index .RepoTags 0}} {{.Id}} {{.Architecture}}' "
                         "nwdaf-5gc:latest nwdaf-mgmt:latest nwdaf-dee:latest nwdaf-runner:latest",
                         shell=True, capture_output=True, text=True).stdout
    return {l.split()[0]: {"id": l.split()[1], "architecture": l.split()[2]} for l in out.strip().splitlines()}


def init(profile: str, ids: list[str] | None):
    from experiments.common import code_hash, git_commit
    st = state()
    cur = {"code_hash": code_hash(), "git_commit": git_commit(), "profile": profile}
    if st:
        diff = {k: (st.get(k), v) for k, v in cur.items() if st.get(k) != v}
        if diff:
            raise SystemExit(f"campaign {RESULTS.name} is incompatible with the current source/configuration: {diff}. "
                             f"Start a new campaign (omit --resume).")
        return st
    st = cur | {"campaign_id": RESULTS.name, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "requested": ids or "FINAL", "images": _image_ids(), "steps": {}}
    save(st)
    return st


def step(sid: str, profile: str) -> bool:
    st = state()
    rec = st["steps"].get(sid, {})
    if rec.get("status") == "COMPLETED":
        print(f"[{sid}] already completed in this campaign ({rec.get('run')}) - skipped"); return True
    e = REG[sid]
    for n in e.get("needs", []):
        if st["steps"].get(n, {}).get("status") != "COMPLETED" and not _has_run(n):
            _record(sid, "BLOCKED", note=f"requires {n} in this campaign"); print(f"[{sid}] BLOCKED: requires {n}")
            return False
    os.environ["NWDAF_IMAGE_IDS"] = json.dumps(st.get("images", {}))
    os.environ["NWDAF_CAMPAIGN"] = st["campaign_id"]
    t0 = time.time()
    _record(sid, "RUNNING")
    kind = e.get("kind", "experiment")
    try:
        if kind == "tests":
            (RESULTS / "tests").mkdir(parents=True, exist_ok=True)
            ok = subprocess.call([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(ROOT / "tests"),
                                  f"--junitxml={RESULTS / 'tests' / 'junit.xml'}"], cwd=ROOT) == 0
            run = "tests/junit.xml"
        elif kind == "formal":
            env = os.environ | {"NWDAF_RESULTS": str(RESULTS)}
            a = subprocess.call(["bash", str(ROOT / "protocols/formal/run_tlc.sh")], env=env)
            b = subprocess.call(["bash", str(ROOT / "protocols/formal/run_lease_tlc.sh")], env=env)
            ok, run = a == 0 and b == 0, "formal/"
        elif kind == "discover":
            from experiments.environment import discover
            discover(); ok, run = True, "environment/"
        else:
            import main as cli
            ok = cli.run_experiment(sid, profile, e["mode"], resume=True)
            from experiments.common import latest
            r = latest(sid, e["mode"], profile, completed=False)
            run = str(r.relative_to(RESULTS)) if r else None
        _record(sid, "COMPLETED" if ok else "FAILED", run=run, duration_s=round(time.time() - t0, 1))
        return ok
    except KeyboardInterrupt:
        _record(sid, "INTERRUPTED", duration_s=round(time.time() - t0, 1)); raise
    except Exception as ex:  # noqa: BLE001
        _record(sid, "FAILED", note=repr(ex)[:500], duration_s=round(time.time() - t0, 1)); print(f"[{sid}] FAILED: {ex!r}")
        return False


def _has_run(eid):
    from experiments.common import latest
    e = REG.get(eid, {})
    return bool(e.get("mode") and latest(eid, e["mode"]))


def _record(sid, status, **kw):
    st = state()
    st["steps"][sid] = st["steps"].get(sid, {}) | {"status": status, "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} | kw
    save(st)


def mark(sid: str, status: str, note: str):
    _record(sid, status, note=note)


# ------------------------------------------------------------------------------------------------------------ finalize
def finalize(profile: str) -> bool:
    st = state()
    env = os.environ | {"NWDAF_RESULTS": str(RESULTS), "NWDAF_PROFILE": profile, "MPLBACKEND": "Agg"}
    analysis = {}
    for mod in ("analysis.v3", "analysis.audit_v3_tables", "analysis.verify_v3"):
        p = subprocess.run([sys.executable, "-m", mod], cwd=ROOT, env=env, capture_output=True, text=True)
        analysis[mod] = "ok" if p.returncode == 0 else f"failed: {(p.stderr or p.stdout).strip().splitlines()[-1][:300]}"
        (RESULTS / "logs").mkdir(exist_ok=True)
        (RESULTS / "logs" / f"{mod}.log").write_text(p.stdout + p.stderr)
    st["analysis"] = analysis
    # interrupted runs: run directories without a manifest (the process died before Run.finish)
    st["interrupted_runs"] = [str(d.relative_to(RESULTS)) for d in RESULTS.glob("*/*/*") if d.is_dir()
                              and (d / "config.yaml").exists() and not (d / "manifest.json").exists()]
    save(st)
    _report(st, profile)
    _checksums()
    steps = st["steps"]
    ok = all(v["status"] == "COMPLETED" for v in steps.values())
    if profile == "paper":
        ok &= all(v == "ok" for v in analysis.values())
    return ok


def _report(st, profile):
    L = [f"# Campaign {st['campaign_id']} ({profile} profile)", "",
         f"* git commit `{st['git_commit']}`, code hash `{st['code_hash']}`, created {st['created_utc']}",
         f"* images: " + ", ".join(f"{k} `{v['id'][7:19]}` ({v['architecture']})" for k, v in st.get("images", {}).items()),
         f"* evidence root: `results/runs/{st['campaign_id']}/` (reference evidence untouched: `results/reference/`)", "",
         "| Step | Status | Objective | Run | Duration (s) | Note |", "|---|---|---|---|---|---|"]
    for sid, v in st["steps"].items():
        L.append(f"| {sid} | {v['status']} | {REG[sid]['objective']} | `{v.get('run') or ''}` | {v.get('duration_s', '')} | "
                 f"{(v.get('note') or '').replace('|', '/')[:160]} |")
    L += ["", "## Analysis", ""] + [f"* `{k}`: {v}" for k, v in st.get("analysis", {}).items()]
    sk = RESULTS / "analysis" / "skipped_sections.json"
    if sk.exists():
        rows = json.loads(sk.read_text())
        L += ["", f"Manuscript sections not computable on the reduced {profile} grid (skipped, listed in "
              "`analysis/skipped_sections.json`):", ""] + [f"* `{r['script']}` {r['section']}: {r['error'][:160]}" for r in rows]
    if st.get("interrupted_runs"):
        L += ["", "## Interrupted runs (kept, excluded from analysis)", ""] + [f"* `{r}`" for r in st["interrupted_runs"]]
    if profile != "paper":
        L += ["", f"**{profile} profile:** reduced seeds, windows and repetitions (config/experiments.yaml). These results "
              "validate the pipeline; they are not comparable with the manuscript values and must not be reported as "
              "reproduction of the paper results."]
    (RESULTS / "campaign_report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def _checksums():
    lines = []
    for p in sorted(RESULTS.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS":
            lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(RESULTS).as_posix()}")
    (RESULTS / "SHA256SUMS").write_text("\n".join(lines) + "\n")


# ------------------------------------------------------------------------------------------------------------- compare
MACRO = re.compile(r"\\csname ([A-Za-z]+)\\endcsname\{([^}]*)\}")
EXACT = re.compile(r"Passed|Total|Checks|Milestones|Fail|Count|Runs", re.I)   # counts: exact reproduction expected


def _macros(d: Path) -> dict:
    out = {}
    for f in ("macros_v3.tex", "macros_audit.tex"):
        p = d / "analysis" / "v3" / f
        if p.exists():
            out |= dict(MACRO.findall(p.read_text()))
    return out


def compare(tolerance: float) -> bool:
    ref, new = _macros(REFERENCE), _macros(RESULTS)
    rows, n_exact_bad = [], 0
    for k in sorted(set(ref) & set(new)):
        a, b = ref[k], new[k]
        try:
            fa, fb = float(a), float(b)
            rel = abs(fb - fa) / abs(fa) if fa else abs(fb)
            if EXACT.search(k):
                verdict = "exact" if fa == fb else "DIFFERENT"; n_exact_bad += fa != fb
            else:
                verdict = "within tolerance" if rel <= tolerance else "outside tolerance"
            rows.append(f"| {k} | {a} | {b} | {rel:.1%} | {verdict} |")
        except ValueError:
            rows.append(f"| {k} | {a} | {b} | - | {'identical' if a == b else 'text differs'} |")
    md = [f"# Campaign {RESULTS.name} vs reference evidence", "",
          f"Numeric macros generated by the analysis from each evidence set. Counts (pass/total) must reproduce exactly; "
          f"measured quantities are compared with a relative tolerance of {tolerance:.0%} (statistical reproducibility; "
          f"timing and resource metrics depend on CPU, kernel, container runtime and quotas). Only macros present in both "
          f"sets are compared ({len(rows)} of {len(ref)} reference macros).", "",
          "| Macro | Reference | Campaign | Rel. diff | Verdict |", "|---|---|---|---|---|"] + rows
    (RESULTS / "comparison.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:6]) + f"\n... {len(rows)} rows -> {(RESULTS / 'comparison.md').relative_to(ROOT)}")
    return n_exact_bad == 0


def regen_reference() -> bool:
    """Deterministic check: the analysis code regenerates the reference tables/macros from the reference raw data."""
    dst = RESULTS
    if dst.exists() and any(dst.iterdir()):
        raise SystemExit(f"{dst} not empty")
    shutil.copytree(REFERENCE, dst, dirs_exist_ok=True)
    gen = dst / "analysis" / "v3"
    orig = {p.name: p.read_bytes() for p in gen.iterdir() if p.suffix in (".csv", ".tex", ".json")}
    env = os.environ | {"NWDAF_RESULTS": str(dst), "NWDAF_PROFILE": "paper", "MPLBACKEND": "Agg"}
    rc = {m: subprocess.run([sys.executable, "-m", m], cwd=ROOT, env=env, capture_output=True, text=True)
          for m in ("analysis.v3", "analysis.audit_v3_tables", "analysis.verify_v3")}
    same, diff = [], []
    for name, b in sorted(orig.items()):
        p = gen / name
        (same if p.exists() and p.read_bytes() == b else diff).append(name)
    md = ["# Regeneration of the reference analysis from the reference raw evidence", "",
          *[f"* `{m}`: exit {r.returncode}" + (f" — {(r.stderr or '').strip().splitlines()[-1][:200]}" if r.returncode else "")
            for m, r in rc.items()], "",
          f"Byte-identical outputs: {len(same)}/{len(orig)}", ""] + [f"* differs: `{n}`" for n in diff]
    (dst / "regeneration.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return all(r.returncode == 0 for r in rc.values())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "init", "step", "mark", "finalize", "compare", "regen-reference", "list"])
    ap.add_argument("id", nargs="?")
    ap.add_argument("--profile", default="paper", choices=["smoke", "dev", "paper"])
    ap.add_argument("--experiment", default="")
    ap.add_argument("--status", default="BLOCKED")
    ap.add_argument("--note", default="")
    ap.add_argument("--tolerance", type=float, default=0.25)
    a = ap.parse_args()
    ids = [x.strip().upper() for x in a.experiment.split(",") if x.strip()] or None
    if a.cmd == "list":
        for k, v in REG.items():
            print(f"{k:<7} {v['status']:<15} {'testbed' if v.get('testbed') else '       '} {v['objective']}")
        return 0
    if a.cmd == "plan":
        print(json.dumps(plan(a.profile, ids))); return 0
    if a.cmd == "init":
        init(a.profile, ids); return 0
    if a.cmd == "step":
        return 0 if step(a.id, a.profile) else 1
    if a.cmd == "mark":
        mark(a.id, a.status, a.note); return 0
    if a.cmd == "finalize":
        return 0 if finalize(a.profile) else 1
    if a.cmd == "compare":
        return 0 if compare(a.tolerance) else 1
    return 0 if regen_reference() else 1


if __name__ == "__main__":
    sys.exit(main())
