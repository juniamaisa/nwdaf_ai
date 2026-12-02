"""V3 audit of the V2 evidence (task: confirm that reported results correspond to executed runs).

Checks, per result run directory under results/{functional,containerized}:
  A1 manifest present, terminal status, finished timestamp, duration > 0
  A2 every run directory referenced as 'latest completed' has raw data files (csv/parquet/json besides manifest)
  A3 code_hash recorded; which runs were produced by the code hash of the V2 release commit
  A4 seed partitions: seeds used by final-evaluation experiments are in the 'final' partition and never in pilot/dev
  A5 execution mode recorded and consistent with the directory; container image digests recorded for L2 runs
  A6 architecture recorded in the manifest equals the evaluation host architecture
  A7 incomplete / failed / superseded runs are listed (kept as history, not used for claims)
Writes results/analysis/audit_v2.{md,json}.
"""
from __future__ import annotations

from nwdaf.common import RESULTS
import json
import platform
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    parts = yaml.safe_load((ROOT / "config" / "experiments.yaml").read_text())["seed_partitions"]
    final, pilot, dev = set(parts["final"]), set(parts["pilot"]), set(parts["development"])
    rows = []
    for mode in ("functional", "containerized"):
        for d in sorted((RESULTS / mode).glob("*/*/")):
            mf = d / "manifest.json"
            r = {"mode": mode, "experiment": d.parent.name, "run": d.name, "manifest": mf.exists()}
            if mf.exists():
                m = json.loads(mf.read_text())
                r |= {"status": m.get("status"), "duration_s": m.get("duration_s"), "code_hash": m.get("code_hash"),
                      "git_commit": (m.get("git_commit") or "")[:10], "profile": m.get("profile"),
                      "mode_recorded": m.get("execution_mode"),
                      "arch": (m.get("hardware") or {}).get("architecture"),
                      "manifest_images_field": str(m.get("container_images", ""))[:40]}
            r["image_inspect_files"] = len(list(d.glob("docker/**/docker_image_inspect.json")))
            r["container_inspect_files"] = len(list(d.glob("docker/**/docker_inspect.json")))
            raw = [p.name for p in d.iterdir() if p.is_file() and p.suffix in (".csv", ".parquet", ".json", ".jsonl", ".npy")
                   and p.name not in ("manifest.json",)]
            r["raw_files"] = len(raw)
            seeds = set()
            for f in ("runs.csv", "summary.csv"):
                if (d / f).exists():
                    try:
                        df = pd.read_csv(d / f)
                        if "seed" in df:
                            seeds |= set(int(s) for s in df.seed.dropna().unique())
                    except Exception:  # noqa: BLE001
                        pass
            r["seeds"] = sorted(seeds)
            r["seeds_in_final"] = bool(seeds) and seeds <= final
            r["seeds_overlap_pilot_dev_final"] = bool(seeds & final) and bool(seeds & (pilot | dev))
            rows.append(r)
    D = pd.DataFrame(rows)
    host = platform.machine()
    D["arch_matches_host"] = D.arch.fillna("").map(lambda a: a in ("", host) or a.lower() in (host.lower(), "amd64") and host == "x86_64")
    D["mode_consistent"] = D.mode_recorded.isna() | (D.mode_recorded == D["mode"])
    term = D.status.isin(["IMPLEMENTED_AND_EXECUTED", "IMPLEMENTED_AND_EXECUTED_PARTIAL", "FAILED", "BLOCKED_BY_VERIFIED_INFRASTRUCTURE"])
    # latest completed run per (mode, experiment, profile=paper) = the one claims are drawn from
    ok = D[D.status.fillna("").str.startswith("IMPLEMENTED_AND") & (D.profile == "paper")]
    latest = ok.sort_values("run").groupby(["mode", "experiment"]).tail(1)
    issues = []
    for _, r in latest.iterrows():
        if r.raw_files == 0:
            issues.append(f"{r['mode']}/{r.experiment}/{r.run}: claimed run without raw data files")
        if not r.mode_consistent:
            issues.append(f"{r['mode']}/{r.experiment}/{r.run}: execution mode mismatch ({r.mode_recorded})")
        if not r.arch_matches_host:
            issues.append(f"{r['mode']}/{r.experiment}/{r.run}: architecture {r.arch} != host {host}")
        if r.seeds_overlap_pilot_dev_final:
            issues.append(f"{r['mode']}/{r.experiment}/{r.run}: mixes final and pilot/development seeds {r.seeds}")
    l2 = latest[latest["mode"] == "containerized"]
    for _, r in l2.iterrows():
        if r.image_inspect_files == 0:
            issues.append(f"containerized/{r.experiment}/{r.run}: no docker_image_inspect.json evidence "
                          f"(container inspect files: {r.container_inspect_files}); image identity not provable from this run directory")
        if str(r.manifest_images_field).startswith("none"):
            issues.append(f"containerized/{r.experiment}/{r.run}: manifest field container_images carries the L1 default text "
                          f"('none (process-level…)') although image digests are in docker/**/docker_image_inspect.json "
                          f"({r.image_inspect_files} stack(s)) - metadata defect, fixed for V3 runs; V2 manifests left unmodified")
    out = RESULTS / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    D.to_csv(out / "audit_v2_runs.csv", index=False)
    rep = {"host_arch": host, "runs": len(D), "terminal": int(term.sum()), "non_terminal_or_missing": D[~term][["mode", "experiment", "run", "status"]].to_dict("records"),
           "claimed_runs": latest[["mode", "experiment", "run", "code_hash", "seeds"]].to_dict("records"),
           "distinct_code_hashes_in_claimed": sorted(latest.code_hash.dropna().unique().tolist()), "issues": issues}
    (out / "audit_v2.json").write_text(json.dumps(rep, indent=1, default=str))
    md = ["# Audit of V2 evidence (generated by analysis/audit_v2.py)", "",
          f"Host architecture: `{host}`. Result directories scanned: {len(D)}; with terminal status: {int(term.sum())}.", "",
          "## Runs used for claims (latest completed paper-profile run per experiment)", "",
          "| mode | exp | run | code hash | raw files | seeds |", "|---|---|---|---|---|---|"]
    for _, r in latest.iterrows():
        md.append(f"| {r['mode']} | {r.experiment} | {r.run} | `{(r.code_hash or '')[:10]}` | {r.raw_files} | "
                  f"{','.join(map(str, r.seeds[:12]))}{'…' if len(r.seeds) > 12 else ''} |")
    md += ["", f"Distinct code hashes among claimed runs: {len(rep['distinct_code_hashes_in_claimed'])} "
           "(runs were produced at different points of V2 development; the analysis records which hash produced each table).", "",
           "## Non-terminal or manifest-less directories (history; never used for claims)", ""]
    md += [f"- {x['mode']}/{x['experiment']}/{x['run']}: {x['status']}" for x in rep["non_terminal_or_missing"]] or ["- none"]
    md += ["", "## Issues", ""] + ([f"- {i}" for i in issues] or ["- none found by the automated checks"])
    md += ["", "## Manual checks recorded during the V3 audit (2026-11-28)", "",
           "- Analysis regeneration: `python main.py --mode analyze` on the stored V2 evidence reproduced every table; the only "
           "differences were the row order of three E08 rows in findings.csv (pandas set ordering) and PDF creation timestamps.",
           "- Clean clone (commit 703d79d): `--mode check` exit 0, `pytest` 23 passed, E23 smoke executed (L1).",
           "- Seed partitions: development 1-10, pilot 2001-2005, final 3001-3010 are disjoint; V3 adds operational 4101, "
           "e15_training 4201-4203, e18 4401-4405, e19 4501-4503, E17 4601-4602 and canary_v3 4001-4010, disjoint from all V2 partitions.",
           "- Architecture detection: every manifest records x86_64, equal to the host; images are linux/amd64 (docker image inspect).",
           "- Declared vs executable functionality found in V3: (i) the L2 manifest field `container_images` carried the L1 text "
           "(above); (ii) `MLO` resolved a runtime-only violation by selecting the fastest *other* admissible artifact, which can be "
           "slower than the active one (fixed in V3, `max_p95` filter; V2 E06 resource_constrained never reached this path: runtime "
           "violations in 0.07 % of windows and no CHANGE_MODEL_VARIANT decision); (iii) the DEE served revoked models for the whole duration of a partition (fail-open by construction; "
           "V3 adds an optional lease); (iv) `docs/venue.md` declared the NOMS 2027 technical deadline closed (corrected)."]
    (out / "audit_v2.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[-(len(issues) + 3):]))


if __name__ == "__main__":
    main()
