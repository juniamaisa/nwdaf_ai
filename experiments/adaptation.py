"""E06 adaptation-policy comparison (E05 adaptation metrics are derived from the same runs) and ablations."""
from __future__ import annotations

import logging
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ADAPT_ACTIONS = {"RETRAIN_MODEL", "FINE_TUNE_MODEL", "PREDICTIVE_RETRAIN", "REUSE_MODEL", "CHANGE_MODEL_VARIANT"}
ABLATIONS = {   # name -> (policy, overrides). A01/A03/A05/A07/A10 reuse E03/E02/E06/E07/EQ evidence.
    "A04_no_gates": ("proposed", {"gates": False}),
    "A06_no_rollback": ("proposed", {"rollback": False}),
    "A08_no_hysteresis_cooldown": ("proposed", {"violation_windows": 1, "cooldown_windows": 0}),
    "A09_no_reuse": ("proposed", {"reuse_enabled": False}),
    "A_quality_gate_absolute": ("proposed", {"quality_gate": "absolute"}),
}


def change_points(service, scenario, n):
    if scenario == "abrupt":
        return [n // 3]
    if scenario == "recurring" and service == "load_prediction":
        return [w for w in range(36, n, 36)]
    if scenario == "gradual":
        return [0]
    return []


def _job(a):
    warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
    from experiments.testbed import run_adaptation
    service, policy, scenario, seed, n, hist, overrides, label = a
    df, s, tb, dec = run_adaptation(service, policy, scenario, seed, n_windows=n, history=hist, overrides=overrides)
    tb.close()
    df["label"] = label
    dec = dec[dec.action != "CONTINUE_EXECUTION"].assign(label=label, scenario=scenario, seed=seed, service=service) \
        if len(dec) else dec
    s = s | {"label": label} | adaptation_metrics(df, dec, service, scenario, n)
    return s, df, dec


def adaptation_metrics(df, dec, service, scenario, n):
    """E05 metrics for one run."""
    v = df.sla_violation.astype(bool).to_numpy()
    adapt_w = sorted(dec[dec.action.isin(ADAPT_ACTIONS)].window_id.tolist()) if len(dec) else []
    cps = change_points(service, scenario, n)
    out = {"adaptation_actions": len(adapt_w)}
    if scenario == "stationary":
        out["false_triggers"] = len(adapt_w)
    delays, recov = [], []
    for i, cp in enumerate(cps):
        nxt = cps[i + 1] if i + 1 < len(cps) else n
        a = [w for w in adapt_w if cp <= w < nxt]
        delays.append(a[0] - cp if a else np.nan)
        r = next((w for w in range(cp, nxt - 2) if not v[w:w + 3].any()), None)   # first 3 compliant windows
        recov.append(r - cp if r is not None else np.nan)
    if cps:
        out["detection_delay_windows"] = float(np.nanmean(delays)) if not all(np.isnan(delays)) else np.nan
        out["time_to_recover_windows"] = float(np.nanmean(recov)) if not all(np.isnan(recov)) else np.nan
        out["unrecovered_changes"] = int(np.isnan(recov).sum())
    # missed opportunities: violation episodes of >= 3 windows during which no adaptation started
    missed, run_start = 0, None
    for w, x in enumerate(list(v) + [False]):
        if x and run_start is None:
            run_start = w
        if not x and run_start is not None:
            if w - run_start >= 3 and not any(run_start <= a < w for a in adapt_w):
                missed += 1
            run_start = None
    out["missed_opportunities"] = missed
    sev = df.loc[df.sla_violation.astype(bool)]
    if service == "load_prediction":
        out["violation_severity_mae_excess"] = float((sev["mae"] - 0.15).clip(lower=0).mean()) if len(sev) else 0.0
    else:
        out["violation_severity_recall_deficit"] = float((0.98 - sev["recall"]).clip(lower=0).mean()) if len(sev) else 0.0
    return out


def _execute(run, args, workers):
    summaries, frames, decs = [], [], []
    with ProcessPoolExecutor(workers) as ex:
        for s, df, dec in ex.map(_job, args):
            summaries.append(s); frames.append(df); decs.append(dec)
            print(f"  {s['service'][:4]} {s['label']:28s} {s['scenario']:10s} seed={s['seed']:2d} svr={s['svr']:.3f} "
                  f"trainings={s['trainings']} updates={s['model_updates']}", flush=True)
    S = pd.DataFrame(summaries)
    run.save_df("runs.csv", S)
    run.save_df("windows", pd.concat(frames, ignore_index=True))
    run.save_df("decisions", pd.concat([d for d in decs if len(d)], ignore_index=True) if any(len(d) for d in decs) else pd.DataFrame())
    return S


def policies(run, P):
    A = P["adaptation"]
    args = [("load_prediction", pol, sc, seed, A["windows"], A["history"], None, pol)
            for sc in A["uc3_scenarios"] for seed in A["seeds"] for pol in A["policies"]]
    uc1_pols = [p for p in A["policies"] if p in ("static", "threshold", "proposed")]
    args += [("cognitive_integrity", pol, sc, seed, A["uc1_windows"], 0, None, pol)
             for sc in A["uc1_scenarios"] for seed in A["uc1_seeds"] for pol in uc1_pols]
    S = _execute(run, args, P["workers"])
    g = S.groupby(["service", "scenario", "policy"])[["svr", "trainings", "model_updates", "train_cpu_s"]].mean()
    return S, {"runs": len(S), "table": g.round(3).to_dict(orient="index").__repr__()[:1500]}


def ablations(run, P):
    A = P["ablations"]
    args = [("load_prediction", pol, sc, seed, A["windows"], 168, ov, name)
            for name, (pol, ov) in ABLATIONS.items() for sc in A["scenarios"] for seed in A["seeds"]]
    S = _execute(run, args, P["workers"])
    g = S.groupby(["label", "scenario"])[["svr", "trainings", "model_updates", "rejected_candidates"]].mean()
    return S, {"runs": len(S), "table": g.round(3).to_dict(orient="index").__repr__()[:1500],
               "_notes": "Reference (full proposed) runs are taken from E06 with identical seeds/scenarios."}


# ====================================================================== idlm-v2 calibration (pilot seeds only)
V2_GRID = [{"ewma_alpha": a, "margin_fraction": m, "forecast_horizon_windows": h, "urgent_rollout": u}
           for a in (0.15, 0.3) for m in (0.15, 0.3, 0.45) for h in (6, 12) for u in ("direct",)] + \
          [{"ewma_alpha": 0.3, "margin_fraction": 0.3, "forecast_horizon_windows": 6, "urgent_rollout": None},   # trigger only
           {"predictive_trigger": False, "urgent_rollout": "direct"}]                                          # rollout only


def pilot(run, P):
    """Pre-registered calibration of idlm-v2 on the pilot seed partition (never the final-evaluation seeds).
    Objective: minimise mean SVR over the UC3 scenarios; constraint: mean adaptation actions on the non-drifting
    scenarios (stationary, bursty) at most idlm-v1's + 0.5 per run. Ties: fewer adaptation actions."""
    import hashlib
    import json

    import yaml

    from nwdaf.common import ROOT
    C = P["pilot"]
    seeds = load_seed_partition("pilot")[: C["n_seeds"]]
    args = [("load_prediction", "proposed", sc, s, C["windows"], 168, None, "idlm-v1") for sc in C["scenarios"] for s in seeds]
    for i, g in enumerate(V2_GRID):
        args += [("load_prediction", "proposed_v2", sc, s, C["windows"], 168, g, f"v2-c{i:02d}") for sc in C["scenarios"] for s in seeds]
    S = _execute(run, args, P["workers"])
    quiet = S[S.scenario.isin(["stationary", "bursty"])]
    ref_quiet = quiet[quiet.label == "idlm-v1"].adaptation_actions.mean()
    T = S.groupby("label").agg(svr=("svr", "mean"), actions=("adaptation_actions", "mean"), trainings=("trainings", "mean")) \
        .join(quiet.groupby("label").adaptation_actions.mean().rename("quiet_actions"))
    T["feasible"] = T.quiet_actions <= ref_quiet + 0.5
    cand = T[(T.index != "idlm-v1") & T.feasible].sort_values(["svr", "actions"])
    run.save_df("calibration_table.csv", T.reset_index())
    if not len(cand):
        return S, {"_status": "IMPLEMENTED_AND_EXECUTED", "selected": None, "table": T.round(4).to_dict(orient="index").__repr__()[:1500],
                   "_notes": "no feasible idlm-v2 configuration; idlm-v2 is not frozen and not evaluated"}
    best = cand.index[0]
    chosen = V2_GRID[int(best.split("c")[1])]
    frozen = {"policy": "proposed_v2", "overrides": chosen, "selected_label": best,
              "calibration": {"seed_partition": "pilot", "seeds": seeds, "scenarios": C["scenarios"], "windows": C["windows"],
                              "objective": "min mean SVR s.t. quiet-scenario actions <= idlm-v1 + 0.5",
                              "pilot_svr": float(T.loc[best, "svr"]), "pilot_svr_idlm_v1": float(T.loc["idlm-v1", "svr"]),
                              "run_dir": str(run.dir.relative_to(ROOT))}}
    txt = yaml.safe_dump(frozen, sort_keys=False)
    # only the paper-profile calibration freezes the configuration used by the final evaluation
    out = ROOT / "config" / "frozen" / "idlm-v2.yaml" if run.profile == "paper" else run.dir / "idlm-v2.candidate.yaml"
    out.parent.mkdir(exist_ok=True)
    out.write_text(f"# FROZEN before final evaluation. sha256 of the body below recorded in every final run manifest.\n{txt}")
    return S, {"selected": best, "overrides": json.dumps(chosen), "frozen_sha256": hashlib.sha256(txt.encode()).hexdigest()[:16],
               "table": T.round(4).to_dict(orient="index").__repr__()[:2500]}


def load_seed_partition(name: str) -> list[int]:
    from nwdaf.common import load_yaml
    return list(load_yaml("experiments.yaml")["seed_partitions"][name])


def frozen_v2():
    """(policy, overrides, sha) of the frozen idlm-v2 configuration, or None when calibration found none."""
    import hashlib

    import yaml

    from nwdaf.common import ROOT
    f = ROOT / "config" / "frozen" / "idlm-v2.yaml"
    if not f.exists():
        return None
    body = f.read_text().split("\n", 1)[1]
    d = yaml.safe_load(body)
    return d["policy"], d["overrides"], hashlib.sha256(body.encode()).hexdigest()[:16]
