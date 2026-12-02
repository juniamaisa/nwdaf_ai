# Reproducing the results

## 1. Three levels of reproduction

| Level | Command | What it shows | Duration |
|---|---|---|---|
| Re-analysis | `./run_experiments.sh --regen-reference` | the manuscript's statistics, tables and figures follow from the archived raw data (copied to a new directory; `results/reference/` is not written) | minutes |
| Installation check | `./run_experiments.sh --profile smoke` | every step of the final methodology executes end to end on this host | see `docs/validation_report.md` |
| Re-execution | `./run_experiments.sh --profile paper` (then `--compare`) | new measurements with the original seeds, repetitions and workloads | many hours |

A successful smoke campaign does **not** reproduce the paper's numbers: it uses one seed, short traces and single
repetitions. Only a `paper` campaign is compared with the reference.

## 2. Reference evidence

`results/reference/` holds the evidence of the final manuscript (V3, 2026-11-28/29) and of the historical V2/V1
campaigns, byte-identical to the archived originals (SHA-256 per file in `RELEASE_MANIFEST.json`). Which run backs
which result is listed in `docs/experiments.md` §5; `results/reference/audit_v3/verification.md` re-derives every
reported number from raw files, and `python scripts/verify_reference.py` re-derives the headline facts (milestones,
check counts, live = replay equality, batching cost).

Reference environment: Firecracker VM, x86_64, 2 vCPU, ~7 GB RAM, kernel 6.18.44, Docker 29.9.3 (cgroup v1); Open5GS
56ef0595 (v2.8.0), UERANSIM 4f45e18f (v3.3.0); Python 3.12 in the images; image IDs per run in
`results/reference/audit_v3/provenance.csv` (not recorded for E14, E19 live, E20, E21).

## 3. What reproduces exactly and what does not

| Result | Expected | Comparison rule (`--compare`) |
|---|---|---|
| Test outcomes, TLC results (states, invariant verdicts) | identical | exact |
| Check and milestone counts (E13, E21, E24) | identical on a working testbed (E21: the OAuth2 check fails on Open5GS by design) | exact |
| Lifecycle decisions and SLA violation rates given the **same trace** (E15 replay, E15L, E17, E18, E19, E19X, E23) | deterministic given seed, trace and code | `--regen-reference` reproduces them exactly from the archived traces |
| Lifecycle results on a **newly captured** trace (E14 → E15, E15L, E17, E18D, E24) | statistically similar: real UE traffic timing changes the measured series (reference profile fidelity r ≥ 0.999) | tolerance (25 % relative) |
| Timing, CPU and throughput (E16, E16B, E17 latency, E18D CPU) | host dependent; same direction of effects expected | tolerance; differences are reported, not hidden |

## 4. Procedure for a full re-execution

```bash
./run_framework.sh stop                     # if the operational framework runs (state kept)
./run_experiments.sh --list                 # registry and dependency order
./run_experiments.sh --profile paper        # resumable: ./run_experiments.sh --profile paper --resume
./run_experiments.sh --compare              # writes comparison.md in the campaign directory
```

Keep the host otherwise idle (timing-sensitive experiments). The campaign stores the git commit, the code hash and
the image IDs; `--resume` refuses to continue a campaign if the commit, the code hash or the profile changed.

## 5. Differences from the original procedure

The original V3 campaign was run step by step (`main.py --experiment …`, `deployment/5gc/run_v3_operational.sh`,
manual TLC and analysis; see `docs/history/reproduction_v2.md` and `docs/reproducibility_v3.md`). The consolidated
`run_experiments.sh` runs the same experiment implementations with the same profiles and seeds, in the dependency
order of the final campaign, on a freshly created testbed with its own volumes. Changes to the code paths are listed
in `docs/deviations.md` (D21–D25); none changes an experiment's decision logic, parameters or metrics.
