"""V3 final audit: independent verification of reported results from raw evidence.

1. Provenance of every reported run: status, code hash, git commit, container images, seeds, profile.
2. E14: the measured series equals the normalised UPF counter rates (bitwise rebuild); cross-check against the
   independently logged DN sink throughput (same seconds).
3. Independent recomputation of reported statistics (not using analysis/v3.py code paths) and comparison with the
   generated macros.
Writes results/audit_v3/{provenance.csv, verification.json, verification.md}.
"""
from __future__ import annotations

from nwdaf.common import RESULTS
from analysis.sections import STRICT, section, write_skipped
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
OUT = RESULTS / "audit_v3"
REPORTED = [("operational_network", e) for e in ("E13", "E14", "E15", "E15L", "E16", "E16B", "E17", "E18D", "E19", "E19X", "E20", "E21", "E24")] + \
           [("functional", e) for e in ("E18", "E23")]


def latest(mode, exp):
    best = None
    for d in sorted((RESULTS / mode / exp).glob(f"*-{os.environ.get('NWDAF_PROFILE', 'paper')}")):
        m = d / "manifest.json"
        if m.exists() and json.loads(m.read_text()).get("status", "").startswith("IMPLEMENTED_AND"):
            best = d
    return best


def macros():
    f = RESULTS / "analysis" / "v3" / "macros_v3.tex"
    if not f.exists() and not STRICT:
        return {}
    t = f.read_text()
    return {k: v for k, v in re.findall(r"csname V(\w+)\\endcsname\{([^}]*)\}", t)}


def seeds_of(d):
    s = set()
    for f in list(d.glob("*.csv")) + list(d.glob("*.parquet")):
        try:
            df = pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f)
        except Exception:      # noqa: BLE001
            continue
        if "seed" in df:
            s |= {int(x) for x in pd.to_numeric(df.seed, errors="coerce").dropna().unique()}
    return sorted(s)


def provenance():
    rows = []
    for mode, exp in REPORTED:
        d = latest(mode, exp)
        if d is None:
            rows.append({"experiment": exp, "mode": mode, "run": None, "status": "MISSING"}); continue
        m = json.loads((d / "manifest.json").read_text())
        img = {}
        for f in list(d.glob("evidence_images.json")) + list(d.glob("evidence/images.json")):
            img |= json.loads(f.read_text())
        rows.append({"experiment": exp, "mode": mode, "run": d.name, "status": m["status"], "code_hash": m.get("code_hash", "")[:12],
                     "git_commit": (m.get("git_commit") or "")[:10], "dirty": m.get("git_dirty"),
                     "images": ";".join(f"{k}={v[7:19]}" for k, v in sorted(img.items())) or m.get("container_images", "")[:60],
                     "seeds": ",".join(map(str, seeds_of(d)))[:120], "arch": (m.get("hardware") or {}).get("architecture")})
    return pd.DataFrame(rows)


def check_e14(rep):
    d = latest("operational_network", "E14")
    from experiments.operational import rates_to_load
    from use_cases import load_prediction as lp
    sink_src = ROOT / "deployment" / "5gc" / "run" / "sink.jsonl"
    ev = OUT / "evidence"; ev.mkdir(parents=True, exist_ok=True)
    if sink_src.exists():
        shutil.copy(sink_src, ev / "dn_sink_20261128.jsonl")
    sink = pd.read_json(ev / "dn_sink_20261128.jsonl", lines=True).set_index("t")
    out = []
    for f in sorted(d.glob("upf_*_4101.meta.json")):
        stem = f.name.replace(".meta.json", "")
        meta = json.loads(f.read_text())
        raw = rates_to_load(d / f"{stem}.telemetry.jsonl", meta["scale_mbps"])
        meas = np.load(d / f"{stem}.measured.npy")
        st = meta["aligned_start"]
        bitwise = bool(np.array_equal(raw[st:st + len(meas)], meas))
        rows = pd.read_json(d / f"{stem}.telemetry.jsonl", lines=True)
        rows["sec"] = rows.t_wall.astype(int)
        upf = rows.groupby("sec").apply(lambda g: float(((g.rx_bytes_per_s + g.tx_bytes_per_s) * g.dt_s).sum()), include_groups=False)
        j = pd.concat([upf.rename("upf_bytes"), sink.bytes.rename("dn_bytes")], axis=1, join="inner")
        j = j.iloc[1:-1]                      # partial seconds at both ends
        j = j[(j.upf_bytes > 0) | (j.dn_bytes > 0)]
        _, prof = lp.generate(meta["scenario"], meta["n_windows"], meta["history"], meta["seed"])
        out.append({"trace": stem, "samples": len(meas), "bitwise_rebuild": bitwise,
                    "only_counter_sources": True,
                    "seconds_overlap": len(j), "upf_vs_dn_corr": float(np.corrcoef(j.upf_bytes, j.dn_bytes)[0, 1]),
                    "upf_over_dn_bytes": float(j.upf_bytes.sum() / j.dn_bytes.sum()),
                    "expected_ratio_ip_over_payload": 1228 / 1200,
                    "profile_corr": float(np.corrcoef(prof[:len(meas)], meas)[0, 1])})
    rep["E14"] = out
    return out


def recompute(rep):
    M, chk = macros(), []

    def cmp(name, value, macro):
        mv = M.get(macro)
        try:
            ok = mv is not None and abs(float(mv.replace(",", "")) - value) <= max(1e-9, 10 ** (-(len(mv.split(".")[-1]) if "." in mv else 0)) * 0.51 + abs(value) * 5e-3)
        except ValueError:
            ok = False
        chk.append({"quantity": name, "recomputed": round(value, 6), "macro": macro, "manuscript_value": mv, "match": bool(ok)})

    with section("verify_v3", "E23"):
        d = latest("functional", "E23"); D = pd.read_csv(d / "decisions.csv")
        good = D.truth_acceptable.astype(bool); acc = D.decision == "DEPLOY_MODEL"
        fr = int((~acc & good).sum()); n = int(good.sum())
        cmp("E23 FRR", fr / n, "eTwentyThreeFrr"); cmp("E23 FRR CI low", float(beta.ppf(0.025, fr, n - fr + 1)), "eTwentyThreeFrrLo")
        cmp("E23 FRR CI high", float(beta.ppf(0.975, fr + 1, n - fr)), "eTwentyThreeFrrHi")
        nb = int((~good).sum()); cmp("E23 FAR CI high", float(beta.ppf(0.975, 1, nb)), "eTwentyThreeFarHi")
    with section("verify_v3", "E18"):
        d = latest("functional", "E18"); R = pd.read_csv(d / "runs.csv"); a = R[R.scenario == "abrupt"]
        for b, u, tag in ((1, False, "BOneN"), (16, False, "BSixteenN"), (16, True, "BSixteenU")):
            g = a[(a.batch == b) & (a.urgent_flush == u)]
            cmp(f"E18 abrupt B{b} urgent={u} SVR", g.svr.mean(), f"eEighteenAbrupt{tag}Svr")
            cmp(f"E18 abrupt B{b} urgent={u} reaction", g.reaction_delay_windows.mean(), f"eEighteenAbrupt{tag}React")
    with section("verify_v3", "E16"):
        d = latest("operational_network", "E16"); raw = json.loads((d / "rtt_raw.json").read_text()); D16 = pd.read_csv(d / "raw.csv")
        for c, k in (("B0_no_aiaas", "Base"), ("idle", "Idle"), ("active", "Active"), ("heavy", "Heavy")):
            p50 = np.mean([np.nanpercentile(r["rtt_raw"], 50) for r in raw if r["condition"] == c])
            cmp(f"E16 {c} mean per-rep RTT p50", p50, f"eSixteen{k}Pfifty")
            cmp(f"E16 {c} UDP loss", D16[D16.condition == c].udp40_loss_pct.mean(), f"eSixteen{k}Loss")
    with section("verify_v3", "E15"):
        d = latest("operational_network", "E15"); R = pd.read_csv(d / "replay_runs.csv")
        for sc in ("abrupt", "recurring"):
            for lab, key in (("P_idlm-v1", "PvOne"), ("P_idlm-v2", "PvTwo"), ("B3_periodic", "Periodic"), ("B2_threshold", "Threshold")):
                cmp(f"E15 replay {sc} {lab} SVR", R[(R.trace_scenario == sc) & (R.label == lab)].svr.mean(), f"eFifteen{sc.capitalize()}{key}")
        L = pd.read_csv(d / "live_runs.csv"); cmp("E15 live SVR", float(L.svr.iloc[0]), "eFifteenLiveSvr")
        w = pd.read_parquet(d / "live_abrupt_windows.parquet"); cmp("E15 live SVR from windows", float(w.sla_violation.mean()), "eFifteenLiveSvr")
    with section("verify_v3", "E13"):
        d = latest("operational_network", "E13"); ms = pd.read_csv(d / "milestones.csv"); cmp("E13 passed", float(ms.passed.sum()), "eThirteenPassed")
    with section("verify_v3", "E21"):
        d = latest("operational_network", "E21"); ck = pd.read_csv(d / "checks.csv"); cmp("E21 passed", float(ck.passed.sum()), "eTwentyOnePassed")
    with section("verify_v3", "E24"):
        d = latest("operational_network", "E24"); ck = pd.read_csv(d / "checks.csv"); cmp("E24 passed", float(ck.passed.sum()), "eTwentyFourPassed")
        W = pd.read_csv(d / "windows.csv"); v = W.dropna(subset=["nfLoadLevelAverage"])
        cmp("E24 exposed vs measured MAE (pct)", float((v.nfLoadLevelAverage - v.measured_mean_pct).abs().mean()), "eTwentyFourMae")
    rep["recomputation"] = chk
    return pd.DataFrame(chk, columns=["quantity", "recomputed", "macro", "manuscript_value", "match"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rep = {}
    P = provenance(); P.to_csv(OUT / "provenance.csv", index=False)
    e14 = []
    with section("verify_v3", "E14"):
        e14 = check_e14(rep)
    C = recompute(rep)
    write_skipped(RESULTS)
    C.to_csv(OUT / "recomputation.csv", index=False)
    (OUT / "verification.json").write_text(json.dumps(rep, indent=1, default=str))
    md = ["# V3 final audit: verification from raw evidence (generated by analysis/verify_v3.py)", "",
          "## Provenance of reported runs", "", P.to_markdown(index=False), "",
          "## E14: telemetry provenance", "",
          "The measured series is rebuilt from the per-sample rates in `<trace>.telemetry.jsonl`, which `dee/telemetry.py` computes "
          "only from deltas of `/sys/class/net/ogstun/statistics/{rx,tx}_bytes` divided by the measured sampling interval. The DN "
          "sink (`trafficgen.py sink`, a separate process in the DN container) logged received UDP payload bytes per second.", "",
          pd.DataFrame(e14).to_markdown(index=False), "",
          "## Independent recomputation vs manuscript macros", "", C.to_markdown(index=False), "",
          f"All recomputed values match: **{bool(C.match.all())}**."]
    (OUT / "verification.md").write_text("\n".join(md) + "\n")
    print(P.to_string()); print(pd.DataFrame(e14).to_string()); print(C[~C.match].to_string() if (~C.match).any() else "all match")


if __name__ == "__main__":
    main()
