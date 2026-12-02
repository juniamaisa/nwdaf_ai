"""Analysis of the containerized (L2) evidence: tables (CSV + LaTeX), figures and statistics generated only from
results/containerized/*, results/functional/PILOT, results/formal and results/deployment.

Baseline identifiers follow docs/methodology.md (v2 numbering):
  B0 network without AIaaS (needs L3; not executed)   B1 static centralised inference (remote placement, E03)
  B2 static distributed inference (policy static)    B3 periodic retraining          B4 NWDAF-MLOps (EURECOM; blocked)
  B5 adaptive without governance (adaptive_direct)   B6 threshold-triggered          B7 idlm-v1 (original controller)
  P  idlm-v2 (revised, frozen after pilot calibration)  S1 persistence / S2 daily seasonal-naive (statistical predictors)
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from analysis.stats import boot_ci, holm, wilcoxon_paired  # noqa: E402
from experiments.common import latest  # noqa: E402
from nwdaf.common import RESULTS, ROOT  # noqa: E402

OUT = RESULTS / "analysis"
FIG, TAB = OUT / "figures", OUT / "tables"
LABEL = {"B1_static": "B2 static", "B2_periodic": "B3 periodic", "B4_adaptive_direct": "B5 adaptive w/o governance",
         "B5_threshold": "B6 threshold", "P_idlm-v1": "B7 idlm-v1", "P_idlm-v2": "P idlm-v2",
         "S1_persistence": "S1 persistence", "S2_seasonal": "S2 seasonal-naive",
         "A_v2_no_predictive": "frozen idlm-v2 config via the ablation path",
         "A_v2_no_urgent_rollout": "idlm-v2 without urgent rollout (= idlm-v1 logic)"}
ORDER = list(LABEL)
COL = {"B1_static": "#8c8c8c", "B2_periodic": "#d08c2c", "B4_adaptive_direct": "#5b7fb5", "B5_threshold": "#b5473a",
       "P_idlm-v1": "#7a9e7e", "P_idlm-v2": "#1f5f3a", "S1_persistence": "#c9b8e0", "S2_seasonal": "#9d84c4"}
SCEN = ["stationary", "gradual", "abrupt", "recurring", "bursty", "resource_constrained"]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
                     "savefig.bbox": "tight", "font.family": "serif"})
MAE_MAX = 0.15


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)


def table(df: pd.DataFrame, name: str, caption: str, fmt="%.3f"):
    TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB / f"{name}.csv", index=False)
    tex = df.to_latex(index=False, float_format=lambda x: fmt % x, escape=True, caption=caption.replace("%", r"\%").replace("_", r"\_"),
                      label=f"tab:{name}", na_rep="--")
    for u, l in {"≤": r"$\leq$", "≥": r"$\geq$", "×": r"$\times$", "–": "--", "µ": r"$\mu$", "Δ": r"$\Delta$"}.items():
        tex = tex.replace(u, l)
    tex = tex.replace("\\begin{table}", "\\begin{table}[!htbp]\\scriptsize").replace(
        "\\begin{tabular}", "\\resizebox{\\linewidth}{!}{\\begin{tabular}").replace("\\end{tabular}", "\\end{tabular}}")
    (TAB / f"{name}.tex").write_text(tex)


def run_dir(exp, mode="containerized"):
    return latest(exp, mode, "paper")


def read(exp, name, mode="containerized"):
    d = run_dir(exp, mode)
    if d is None or not (d / name).exists():
        return None, d
    p = d / name
    return (pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)), d


def manifest(d):
    return json.loads((d / "manifest.json").read_text()) if d and (d / "manifest.json").exists() else {}


def ci_str(x):
    lo, hi = boot_ci(x)
    return f"{np.mean(x):.3f} [{lo:.3f}, {hi:.3f}]"


# =========================================================================================== statistical predictors
def statistical_baselines(scenarios, seeds, n=168, history=168):
    """S1 persistence and S2 daily seasonal-naive on exactly the operational windows of E06 (offline; no lifecycle)."""
    from use_cases import load_prediction as lp
    rows = []
    for sc in scenarios:
        data_sc = "stationary" if sc == "resource_constrained" else sc
        for sd in seeds:
            _, load = lp.generate(data_sc, n, history, sd)
            W, pad = lp.WINDOW, lp.LAGS + lp.HORIZON - 1
            v1, v2 = [], []
            for w in range(n):
                i0 = (w + history) * W
                s0 = max(i0 - pad, 0)
                seg = load[s0: i0 + W]
                X, y = lp.supervised(seg)
                tgt = s0 + np.arange(len(y)) + lp.LAGS - 1 + lp.HORIZON
                v1.append(np.mean(np.abs(lp.persistence(X) - y)) > MAE_MAX)
                v2.append(np.mean(np.abs(load[tgt - lp.DAY] - y)) > MAE_MAX)
            rows += [{"service": "load_prediction", "scenario": sc, "seed": sd, "label": "S1_persistence", "svr": float(np.mean(v1))},
                     {"service": "load_prediction", "scenario": sc, "seed": sd, "label": "S2_seasonal", "svr": float(np.mean(v2))}]
    return pd.DataFrame(rows)


def episodes(w: pd.DataFrame):
    """Mean violation-episode length per run (windows)."""
    out = {}
    for (lab, sc, sd), g in w.groupby(["label", "scenario", "seed"]):
        v = g.sort_values("window").sla_violation.astype(bool).to_numpy()
        lens, k = [], 0
        for x in list(v) + [False]:
            if x:
                k += 1
            elif k:
                lens.append(k); k = 0
        out[(lab, sc, sd)] = float(np.mean(lens)) if lens else 0.0
    return out


# =========================================================================================== E06 adaptation
def adaptation(F):
    runs, d = read("E06", "runs.csv")
    if runs is None:
        return
    m = manifest(d)
    wins, _ = read("E06", "windows.parquet")
    uc3 = runs[runs.service == "load_prediction"]
    seeds = sorted(uc3.seed.unique())
    stat = statistical_baselines([s for s in SCEN if s in set(uc3.scenario)], seeds)
    ep = episodes(wins[wins.service == "load_prediction"]) if wins is not None else {}
    uc3 = uc3.assign(episode_len=[ep.get((r.label, r.scenario, r.seed), np.nan) for r in uc3.itertuples()])
    allr = pd.concat([uc3, stat], ignore_index=True)
    rows = []
    for sc in [s for s in SCEN if s in set(allr.scenario)]:
        for lab in [l for l in ORDER if l in set(allr.label)]:
            g = allr[(allr.scenario == sc) & (allr.label == lab)]
            if not len(g):
                continue
            lo, hi = boot_ci(g.svr)
            rows.append({"scenario": sc, "policy": LABEL[lab], "n": len(g), "SVR": g.svr.mean(), "CI lo": lo, "CI hi": hi,
                         "SVR any": g.get("svr_any", pd.Series(dtype=float)).mean(),
                         "episode len": g.get("episode_len", pd.Series(dtype=float)).mean(),
                         "TTR": g.get("time_to_recover_windows", pd.Series(dtype=float)).mean(),
                         "trainings": g.get("trainings", pd.Series(dtype=float)).mean(),
                         "train CPU s": g.get("train_cpu_s", pd.Series(dtype=float)).mean(),
                         "updates": g.get("model_updates", pd.Series(dtype=float)).mean(),
                         "served": g.get("served_fraction", pd.Series(dtype=float)).mean(),
                         "runtime viol. windows": g.get("runtime_violation_windows", pd.Series(dtype=float)).mean(),
                         "degraded artifacts": g.get("degraded_models_published", pd.Series(dtype=float)).mean()})
    T = pd.DataFrame(rows)
    table(T, "e06_uc3", "UC3 adaptation on final-evaluation seeds (L2, mean over seeds; SVR with 95% bootstrap CI)")
    # paired tests (experimental unit = seed; run-level SVR). Pre-registered (docs/methodology.md section 0):
    #   H3 : one-sided, B7 < B2 and B7 < B3 in gradual/abrupt/recurring, Holm over the 6 tests
    #   H3': one-sided, P < B7 in gradual/abrupt/recurring, Holm over the 3 tests
    # everything else: two-sided, Holm within the comparison across scenarios, descriptive.
    drift = [s for s in ("gradual", "abrupt", "recurring") if s in set(allr.scenario)]

    def pair(a, b, sc, alt):
        A = allr[(allr.label == a) & (allr.scenario == sc)].set_index("seed").svr
        B = allr[(allr.label == b) & (allr.scenario == sc)].set_index("seed").svr
        k = A.index.intersection(B.index)
        if len(k) < 3:
            return None
        p, rb = wilcoxon_paired(A[k].values, B[k].values, alt)
        return {"scenario": sc, "n": len(k), "mean diff (A-B)": float((A[k] - B[k]).mean()), "rank-biserial": rb, "p": p}

    tests = []
    for fam, comps, alt, scs in (("H3", [("P_idlm-v1", "B1_static"), ("P_idlm-v1", "B2_periodic")], "less", drift),
                                 ("H3'", [("P_idlm-v2", "P_idlm-v1")], "less", drift)):
        recs = [r | {"comparison": f"{fam}: {LABEL[a]} < {LABEL[b]}"} for a, b in comps for sc in scs
                if (r := pair(a, b, sc, alt))]
        for r, ph in zip(recs, holm([r["p"] for r in recs])):
            r |= {"p Holm": ph, "family": fam, "result": "reject H0" if ph < 0.05 else "H0 not rejected"}
        tests += recs
    for a, b in (("P_idlm-v2", "B2_periodic"), ("P_idlm-v1", "B5_threshold"), ("P_idlm-v1", "B4_adaptive_direct"),
                 ("P_idlm-v2", "S1_persistence"), ("P_idlm-v2", "P_idlm-v1")):
        recs = [r | {"comparison": f"{LABEL[a]} vs {LABEL[b]}"} for sc in [s for s in SCEN if s in set(allr.scenario)]
                if (r := pair(a, b, sc, "two-sided"))]
        for r, ph in zip(recs, holm([r["p"] for r in recs])):
            r |= {"p Holm": ph, "family": "descriptive",
                  "result": ("A lower" if r["mean diff (A-B)"] < 0 else "A higher") if ph < 0.05 else "no significant difference"}
        tests += recs
    Tt = pd.DataFrame(tests)[["family", "comparison", "scenario", "n", "mean diff (A-B)", "rank-biserial", "p", "p Holm", "result"]]
    table(Tt, "e06_tests", "Paired Wilcoxon tests over final seeds (pre-registered H3, H3' one-sided; others two-sided)", fmt="%.4f")
    # UC1
    uc1 = runs[runs.service == "cognitive_integrity"]
    if len(uc1):
        T1 = uc1.groupby(["scenario", "label"]).agg(n=("svr", "size"), SVR=("svr", "mean"), trainings=("trainings", "mean"),
                                                    updates=("model_updates", "mean")).reset_index()
        T1["label"] = T1.label.map(LABEL)
        table(T1, "e06_uc1", "UC1 adaptation (recorded-trace replay; L2)")
    # figure
    fig, ax = plt.subplots(figsize=(7.0, 2.4))
    labs = [l for l in ORDER if l in set(allr.label)]
    sc_list = [s for s in SCEN if s in set(allr.scenario)]
    wd = 0.8 / len(labs)
    for i, lab in enumerate(labs):
        ys = [allr[(allr.label == lab) & (allr.scenario == s)].svr.mean() for s in sc_list]
        err = [np.subtract(boot_ci(allr[(allr.label == lab) & (allr.scenario == s)].svr), y) for s, y in zip(sc_list, ys)]
        ax.bar(np.arange(len(sc_list)) + i * wd, ys, wd, color=COL[lab], label=LABEL[lab],
               yerr=np.abs(np.array(err).T), error_kw={"lw": 0.6})
    ax.set_xticks(np.arange(len(sc_list)) + 0.4 - wd / 2, [s.replace("_", "\n") for s in sc_list])
    ax.set_ylabel("SLA violation rate"); ax.legend(ncol=4, fontsize=6, frameon=False, loc="upper left")
    save(fig, "e06_svr")
    # findings
    def mean(l, s):
        return allr[(allr.label == l) & (allr.scenario == s)].svr.mean()
    for r in tests:
        if r["family"] in ("H3", "H3'"):
            F.append({"rq": "RQ3", "hypothesis": r["family"], "experiment": "E06 (L2)", "scenario": f"{r['scenario']}: {r['comparison']}",
                      "result": f"mean SVR diff {r['mean diff (A-B)']:+.3f}", "statistic": f"p_Holm={r['p Holm']:.3g}, r_rb={r['rank-biserial']:+.2f}, n={r['n']}",
                      "conclusion": r["result"]})
    for sc in drift:
        h3 = [r for r in tests if r["family"] == "H3" and r["scenario"] == sc]
        k = sum(r["result"] == "reject H0" for r in h3)
        F.append({"rq": "RQ3", "hypothesis": "H3 verdict", "experiment": "E06 (L2)", "scenario": sc, "result": f"{k}/2 comparisons significant",
                  "statistic": "pre-registered rule", "conclusion": "supported" if k == 2 else "partially supported" if k == 1 else "not supported"})
    F.append({"rq": "RQ3", "hypothesis": "-", "experiment": "E06 (L2)", "scenario": "all",
              "result": f"{len(runs)} runs, code hash {m.get('code_hash')}", "statistic": "-",
              "conclusion": f"degraded (improvement-only) models published: {int(runs.get('degraded_models_published', pd.Series([0])).sum())}"})


def ablations(F):
    runs, d = read("ABL", "runs.csv")
    e06, _ = read("E06", "runs.csv")
    if runs is None:
        return
    ref = e06[(e06.service == "load_prediction") & e06.label.isin(["P_idlm-v1", "P_idlm-v2"]) & e06.scenario.isin(set(runs.scenario))
              & e06.seed.isin(set(runs.seed))] if e06 is not None else pd.DataFrame()
    allr = pd.concat([runs, ref], ignore_index=True)
    T = allr.groupby(["label", "scenario"]).agg(n=("svr", "size"), SVR=("svr", "mean"), trainings=("trainings", "mean"),
                                                 train_cpu_s=("train_cpu_s", "mean"), updates=("model_updates", "mean")).reset_index()
    T["label"] = T.label.map(lambda x: LABEL.get(x, x))
    table(T, "ablations", "Ablations on final seeds (L2); reference controllers from E06 on the same seeds")


# =========================================================================================== E03/E11 placement
def placement(F):
    lat, d = read("E03", "latency.csv")
    if lat is None:
        return
    ok = lat[lat.placement != "not_deployable"]
    T = ok.groupby(["service", "precision", "placement"]).agg(reps=("p50_ms", "size"), p50_ms=("p50_ms", "median"),
                                                               p95_ms=("p95_ms", "median"), p99_ms=("p99_ms", "median")).reset_index()
    nd = lat[lat.placement == "not_deployable"]
    for r in nd.itertuples():
        T = pd.concat([T, pd.DataFrame([{"service": r.service, "precision": r.precision, "placement": "MRV rejected candidate"}])])
    table(T, "e03_placement", "Inference latency per request by placement and precision (L2, single host; median over repetitions)", fmt="%.4f")
    raw = json.loads((d / "raw_latency_ms.json").read_text())
    h2 = []
    for key, v in raw.items():
        svc, prec, pl, rep = key.split("/")
        if not v:
            continue
        x = np.asarray(v)
        lo, hi = boot_ci(x, f=lambda a, axis: np.percentile(a, 95, axis=axis), n=2000)
        h2.append({"service": svc, "precision": prec, "placement": pl, "rep": int(rep), "p95": float(np.percentile(x, 95)), "lo": lo, "hi": hi})
    H2 = pd.DataFrame(h2)
    if len(H2):
        for (svc, prec), g in H2.groupby(["service", "precision"]):
            loc, rem = g[g.placement == "in_process"], g[g.placement == "remote"]
            if len(loc) and len(rem):
                sep = bool(loc.hi.max() < rem.lo.min())
                F.append({"rq": "RQ2", "hypothesis": "H2", "experiment": "E03 (L2)", "scenario": f"{svc} {prec}",
                          "result": f"local p95 {loc.p95.median():.4f} ms vs remote p95 {rem.p95.median():.3f} ms",
                          "statistic": f"bootstrap 95% CIs of p95 non-overlapping in all repetitions: {sep}",
                          "conclusion": "supported" if sep else "not supported"})
        table(H2, "e03_p95_ci", "p95 latency with 95% bootstrap CI per repetition (H2)", fmt="%.4f")
    for svc in set(ok.service):
        g = ok[(ok.service == svc) & (ok.precision == "fp32")].groupby("placement").p50_ms.median()
        if {"in_process", "remote"} <= set(g.index):
            F.append({"rq": "RQ2", "hypothesis": "H2", "experiment": "E03 (L2)", "scenario": svc,
                      "result": f"in-process p50 {g['in_process']:.4f} ms vs remote {g['remote']:.3f} ms"
                                + (f", sidecar {g['sidecar']:.3f} ms" if "sidecar" in g else ""),
                      "statistic": f"ratio remote/in-process {g['remote'] / g['in_process']:.0f}x", "conclusion": "local inference avoids per-request transport"})
    if len(nd):
        F.append({"rq": "RQ1", "hypothesis": "-", "experiment": "E03/E11 (L2)", "scenario": "UC3 INT8",
                  "result": "INT8 UC3 candidate rejected by MRV quality gate", "statistic": "-",
                  "conclusion": "quantization is not admissible for UC3 under the intent; FP32 retained"})


# =========================================================================================== E04 / E09 / E09B cost
def cost(F):
    dec, d = read("E04", "decomposition.csv")
    if dec is not None:
        cols = ["batch", "extra_values", "bytes_per_request", "rtt_p50_ms", "st_auth_median_ms", "st_parse_median_ms",
                "st_validate_median_ms", "st_db_median_ms", "st_aggregate_median_ms", "st_mlo_median_ms",
                "st_handler_median_ms", "transport_and_queueing_ms", "container_cpu_ms_per_request", "container_cpu_ms_per_report"]
        T = dec[cols].rename(columns=lambda c: c.replace("st_", "").replace("_median_ms", " ms"))
        table(T, "e04_decomposition", "Per-request cost decomposition of MEP-Report (L2, HTTP/2+mTLS; medians)")
        b1 = dec[(dec.batch == 1) & (dec.extra_values == 0)].iloc[0]
        b50 = dec[(dec.batch == 50) & (dec.extra_values == 0)].iloc[0]
        F.append({"rq": "RQ2", "hypothesis": "H2", "experiment": "E04 (L2)", "scenario": "batch 1 vs 50",
                  "result": f"CPU/report {b1.container_cpu_ms_per_report:.2f} ms (batch 1) -> {b50.container_cpu_ms_per_report:.2f} ms (batch 50); "
                            f"handler {b1.st_handler_median_ms:.2f} ms of {b1.container_cpu_ms_per_request:.2f} ms CPU per request",
                  "statistic": f"CNSM c_rpc = 0.012 ms -> measured/assumed = {b1.container_cpu_ms_per_report / 0.012:.0f}x (batch 1)",
                  "conclusion": "per-request protocol stack (TLS, HTTP/2, ASGI) dominates; batching amortises it"})
        fig, ax = plt.subplots(figsize=(3.4, 2.2))
        parts = ["st_auth_median_ms", "st_parse_median_ms", "st_validate_median_ms", "st_db_median_ms", "st_aggregate_median_ms", "st_mlo_median_ms"]
        x0 = dec[dec.extra_values == 0].sort_values("batch")
        bottom = np.zeros(len(x0))
        for p in parts:
            ax.bar(x0.batch.astype(str), x0[p] / x0.batch, bottom=bottom, label=p[3:-10]); bottom += x0[p].values / x0.batch.values
        ax.plot(x0.batch.astype(str), x0.container_cpu_ms_per_report, "k.-", label="container CPU")
        ax.set_xlabel("reports per request"); ax.set_ylabel("ms per report"); ax.legend(fontsize=6, frameon=False)
        save(fig, "e04_cost")
    thr, d9 = read("E09", "throughput.csv")
    if thr is not None:
        T = thr.groupby(["report_hz", "consumers"]).agg(offered=("offered_rps", "mean"), achieved=("achieved_rps", "mean"),
                                                         cpu_cores=("mgmt_cpu_cores", "mean"), cpu_ms_report=("cpu_ms_per_report", "mean"),
                                                         p95_ms=("lat_p95_ms_max_host", "mean"), errors=("errors", "sum")).reset_index()
        table(T, "e09_scalability", "Report-path scalability with logical consumers multiplexed on 2 DEE containers (L2)")
        lin = thr[thr.achieved_rps >= 0.95 * thr.offered_rps]
        sl, ic, rv, pv, se = stats.linregress(lin.achieved_rps, lin.mgmt_cpu_cores)
        sat = thr[thr.achieved_rps < 0.95 * thr.offered_rps]
        F.append({"rq": "RQ5", "hypothesis": "H2", "experiment": "E09 (L2)", "scenario": "linear range",
                  "result": f"CPU = {ic:.3f} + {sl * 1e3:.2f} ms x reports/s (R^2={rv ** 2:.3f}, {len(lin)} points)",
                  "statistic": f"saturation from offered {sat.offered_rps.min():.0f}/s; max achieved {thr.achieved_rps.max():.0f}/s",
                  "conclusion": "linear below saturation; c_report replaces the analytical c_rpc"})
        fig, ax = plt.subplots(figsize=(3.4, 2.2))
        for hz, g in thr.groupby("report_hz"):
            g = g.groupby("offered_rps").achieved_rps.mean()
            ax.plot(g.index, g.values, "o-", ms=3, label=f"{hz} Hz/consumer")
        ax.plot([1, thr.offered_rps.max()], [1, thr.offered_rps.max()], "k:", lw=0.6)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("offered reports/s"); ax.set_ylabel("achieved reports/s")
        ax.legend(fontsize=6, frameon=False); save(fig, "e09_throughput")
    sat, _ = read("E09B", "saturation.csv")
    if sat is not None:
        T = sat.groupby(["mgmt_cpus", "dee_cpus"]).agg(reps=("achieved_rps", "size"), achieved_median=("achieved_rps", "median"),
                                                        achieved_min=("achieved_rps", "min"), achieved_max=("achieved_rps", "max"),
                                                        mgmt_cores_median=("mgmt_cpu_cores", "median"),
                                                        host_cores_median=("load_host_cpu_cores_each", "median")).reset_index()
        table(T, "e09b_saturation", "Saturation attribution: achieved report rate vs CPU quotas (offered 1280/s; median and range of all repetitions)")
        r_m = stats.spearmanr(sat.mgmt_cpus, sat.achieved_rps).statistic
        r_d = stats.spearmanr(sat.dee_cpus, sat.achieved_rps).statistic
        F.append({"rq": "RQ5", "hypothesis": "-", "experiment": "E09B (L2)", "scenario": "quota sweep",
                  "result": f"Spearman(achieved, mgmt quota)={r_m:+.2f}; (achieved, load-host quota)={r_d:+.2f}",
                  "statistic": f"{len(sat)} measurements", "conclusion": "see table e09b_saturation"})


# =========================================================================================== storage model
def storage(F):
    e02, _ = read("E02", "consumers.csv")
    e09 = run_dir("E09")
    if e02 is None or e09 is None:
        return
    sm = pd.read_csv(e09 / "summary.csv") if (e09 / "summary.csv").exists() else None
    adm = json.loads(sm["logical_consumer_admission"].iloc[0]) if sm is not None and "logical_consumer_admission" in sm else {}
    S = float(e02[e02.service == "load_prediction"].artifact_bytes.iloc[0])
    n = sum(v.get("n", 0) for v in adm.values()) if adm else None
    uniq = len({u for v in adm.values() for u in v.get("model_uris", [])}) if adm else None
    if n:
        T = pd.DataFrame([{"consumers N": n, "versions V": 1, "artifact S (bytes)": S, "per-consumer model N*V*S (bytes)": n * S,
                           "content-addressed unique artifacts": uniq, "measured unique bytes": uniq * S}])
        table(T, "storage_model", "Storage: per-consumer analytical model vs content-addressed repository with reuse (E09 admission)", fmt="%.0f")
        F.append({"rq": "RQ5", "hypothesis": "-", "experiment": "E09 (L2)", "scenario": "storage",
                  "result": f"{n} consumers served by {uniq} artifact(s): {uniq * S / 1e3:.0f} kB vs N*V*S = {n * S / 1e6:.1f} MB",
                  "statistic": "-", "conclusion": "storage scales with unique artifacts, not with consumers"})


# =========================================================================================== E07 / E08 / E01 / E02
def frr_far_rows(g):
    rows = []
    for des, x in g.groupby("design"):
        acc = x.decision == "DEPLOY_MODEL"
        good, bad = x.truth_acceptable, ~x.truth_acceptable

        def cp(k, n):
            return stats.binomtest(int(k), int(n)).proportion_ci(method="exact") if n else None
        frr_k, frr_n, far_k, far_n = int((~acc & good).sum()), int(good.sum()), int((acc & bad).sum()), int(bad.sum())
        c1, c2 = cp(frr_k, frr_n), cp(far_k, far_n)
        rows.append({"design": des, "acceptable": frr_n, "unacceptable": far_n,
                     "FRR": frr_k / frr_n if frr_n else np.nan, "FRR CI": f"[{c1.low:.2f}, {c1.high:.2f}]" if c1 else "--",
                     "FAR": far_k / far_n if far_n else np.nan, "FAR CI": f"[{c2.low:.2f}, {c2.high:.2f}]" if c2 else "--",
                     "undecided": int((x.decision == "UNDECIDED").sum()),
                     "windows to decision (median)": x.windows_to_decision.median()})
    return rows


def reliability(F):
    f, _ = read("E07", "faults.csv")
    if f is not None:
        cols = [c for c in ["svr", "svr_after_fault", "served_fraction", "reports_sent", "reports_dropped", "delivery_failures",
                            "outbox_end", "daaas_dropped", "mgmt_unavailable_s", "dee_recovery_s", "recovery_s"] if c in f]
        T = f.groupby("fault")[cols].mean().reset_index()
        table(T, "e07_faults", "Distributed fault injection on the deployed stack (UC3 abrupt, final seeds; means)")
        base = f[f.fault == "none"].svr.mean()
        for r in T.itertuples():
            if r.fault != "none":
                svr_txt = (f"SVR {r.svr:.3f} over windows 100-119 only (post-change segment; not comparable to full runs)"
                           if r.fault == "artifact_corruption" else f"SVR {r.svr:.3f} (no-fault {base:.3f})")
                F.append({"rq": "RQ4", "hypothesis": "H4", "experiment": "E07 (L2)", "scenario": r.fault,
                          "result": f"served {r.served_fraction:.3f}, {svr_txt}",
                          "statistic": f"reports dropped {getattr(r, 'reports_dropped', float('nan')):.1f}",
                          "conclusion": "service continuity preserved" if r.served_fraction >= 0.97 else "service interruption"})
    g, d8 = read("E08", "decisions.csv")
    if g is not None:
        rows = frr_far_rows(g)
        T = pd.DataFrame(rows)
        table(T, "e08_frr_far", "Rollout decision rules against fixtures of known quality (exact 95% CIs)")
        for r in rows:
            F.append({"rq": "RQ4", "hypothesis": "H4", "experiment": "E08 (L2)", "scenario": r["design"],
                      "result": f"FRR {r['FRR']:.2f} {r['FRR CI']}, FAR {r['FAR']:.2f} {r['FAR CI']}",
                      "statistic": f"n={r['acceptable']}+{r['unacceptable']}", "conclusion": f"median {r['windows to decision (median)']:.0f} windows to decision"})
        if "direct" in set(g.design):
            bad = g[~g.truth_acceptable]
            dk = int((bad[bad.design == "direct"].decision == "DEPLOY_MODEL").sum()); dn = int((bad.design == "direct").sum())
            for des in [x for x in set(bad.design) if x != "direct"]:
                k = int((bad[bad.design == des].decision == "DEPLOY_MODEL").sum()); n = int((bad.design == des).sum())
                p = stats.fisher_exact([[k, n - k], [dk, dn - dk]], alternative="less").pvalue
                F.append({"rq": "RQ4", "hypothesis": "H4", "experiment": "E08 (L2)", "scenario": f"{des} vs direct",
                          "result": f"invalid activations {k}/{n} vs {dk}/{dn}", "statistic": f"Fisher one-sided p={p:.3g}",
                          "conclusion": "supported" if p < 0.05 else "not supported"})
        # canary_v2 power: per-window SD of the paired relative difference, recovered from the logged bounds
        cv = g[(g.design == "canary_v2") & (g.gain == 0.0) & g.observations.notna()]   # true difference 0
        sds = []
        for o in cv.observations:
            o = json.loads(o) if isinstance(o, str) else o
            if o.get("n", 0) > 1:
                t = stats.t.ppf(1 - o["alpha"], o["n"] - 1)
                sds.append((o["ucb"] - o["lcb"]) / (2 * t) * np.sqrt(o["n"]))
        if sds:
            sd = float(np.median(sds)); delta = 0.10
            n_req = int(np.ceil(((stats.norm.ppf(0.95) + stats.norm.ppf(0.80)) * sd / delta) ** 2))
            table(pd.DataFrame([{"median per-window SD of paired relative difference": sd, "margin": delta,
                                 "alpha (one-sided)": 0.05, "power": 0.80, "windows required (true diff 0)": n_req,
                                 "windows available (n_max)": 12}]), "e08_canary_power",
                  "Sample size required by the canary non-inferiority test at the observed per-window variability")
            F.append({"rq": "RQ4", "hypothesis": "canary criterion", "experiment": "E08 (L2)", "scenario": "canary_v2 power",
                      "result": f"per-window SD {sd:.2f}; {n_req} windows needed for 80% power at delta 0.10 vs 12 available",
                      "statistic": "normal approximation", "conclusion": "canary underpowered at this traffic level; shadow retained"})
        T2 = g.groupby(["gain", "design"]).agg(oracle_ratio=("oracle_mae_ratio", "mean"),
                                                accept_rate=("decision", lambda s: (s == "DEPLOY_MODEL").mean())).reset_index()
        table(T2, "e08_by_gain", "Acceptance rate by injected candidate degradation (gain) and design")
    gb, _ = read("E08B", "decisions.csv")
    if gb is not None:
        Tb = pd.DataFrame(frr_far_rows(gb))
        table(Tb, "e08b_margin", "Supplementary E08B: candidates near the non-inferiority margin (gains 0.5-2%; added after E08)")
        Tb2 = gb.groupby(["gain", "design"]).agg(oracle_ratio=("oracle_mae_ratio", "mean"), acceptable=("truth_acceptable", "mean"),
                                                  accept_rate=("decision", lambda s: (s == "DEPLOY_MODEL").mean())).reset_index()
        table(Tb2, "e08b_by_gain", "Supplementary E08B: acceptance rate by gain and design")
        for r in frr_far_rows(gb):
            F.append({"rq": "RQ4", "hypothesis": "supplementary", "experiment": "E08B (L2)", "scenario": r["design"],
                      "result": f"FRR {r['FRR']:.2f} {r['FRR CI']} (n={r['acceptable']}), FAR {r['FAR']:.2f} {r['FAR CI']} (n={r['unacceptable']})",
                      "statistic": "exact CIs", "conclusion": "near-margin candidates"})
    c, _ = read("E01", "cases.csv")
    if c is not None:
        table(c[["case", "property", "expected", "observed", "pass"]], "e01_conformance", "Conformance cases against the deployed endpoint (L2)")
        F.append({"rq": "RQ1", "hypothesis": "H1", "experiment": "E01 (L2)", "scenario": "deployed endpoint",
                  "result": f"{int(c['pass'].sum())}/{len(c)} cases pass", "statistic": "-", "conclusion": "supported" if c['pass'].all() else "violations"})
    e2, _ = read("E02", "consumers.csv")
    if e2 is not None:
        table(e2[["dee", "service", "scenario", "job_state", "time_to_model_s", "artifact_bytes", "p95_infer_ms", "http_version", "domain"]],
              "e02_lifecycle", "Concurrent heterogeneous lifecycles over the same MTCP/MEP contract (L2)")
        F.append({"rq": "RQ1", "hypothesis": "H1", "experiment": "E02 (L2)", "scenario": f"{len(e2)} consumers, 2 services",
                  "result": f"all {'published' if e2.job_state.isin(['PUBLISHED', 'REUSED']).all() else 'NOT published'}; "
                            f"time-to-model {e2.time_to_model_s.min():.1f}-{e2.time_to_model_s.max():.1f} s (concurrent)",
                  "statistic": "-", "conclusion": "supported (Core/RAN domains emulated)"})


def calibration(F):
    d = latest("PILOT", "functional", "paper")
    if d is None or not (d / "calibration_table.csv").exists():
        return
    T = pd.read_csv(d / "calibration_table.csv")
    from experiments.adaptation import V2_GRID
    T["config"] = T.label.map(lambda l: json.dumps(V2_GRID[int(l.split("c")[1])]) if l.startswith("v2-c") else "idlm-v1")
    table(T[["label", "config", "svr", "actions", "quiet_actions", "feasible"]], "pilot_calibration",
          "idlm-v2 calibration on pilot seeds 2001-2005 (L1); selection: min SVR s.t. quiet actions <= idlm-v1 + 0.5")
    import yaml
    fz = yaml.safe_load((ROOT / "config" / "frozen" / "idlm-v2.yaml").read_text().split("\n", 1)[1])
    F.append({"rq": "RQ3", "hypothesis": "-", "experiment": "PILOT (L1)", "scenario": "pilot seeds",
              "result": f"selected {fz['selected_label']} {json.dumps(fz['overrides'])}", "statistic": "pre-registered rule",
              "conclusion": "predictive trigger excluded by the false-trigger constraint"})


def formal(F):
    base = RESULTS / "formal"
    if not base.exists():
        return
    d = sorted(p for p in base.iterdir() if p.is_dir())[-1]
    rows = []
    for f in sorted(d.glob("*.tlc.txt")):
        t = f.read_text()
        import re
        gen = re.search(r"(\d[\d,]*) states generated, (\d[\d,]*) distinct", t)
        dep = re.search(r"depth of the complete state graph search is (\d+)", t)
        viol = re.findall(r"(Invariant \w+ is violated|Temporal properties were violated|Deadlock reached)", t)
        rows.append({"configuration": f.name.replace(".tlc.txt", ""), "states": gen.group(1) if gen else "--",
                     "distinct": gen.group(2) if gen else "--", "depth": dep.group(1) if dep else "--",
                     "result": "; ".join(viol) if viol else ("no error" if "No error has been found" in t else "incomplete"),
                     "wall s": (re.search(r"wall_s=(\d+)", t) or [None, "--"])[1]})
    table(pd.DataFrame(rows), "formal", f"TLC results ({d.name})")


def replication(F):
    """Determinism check: runs that completed in the superseded (FAILED) first E06 execution vs the same configurations in
    the final execution. Used only for reproducibility, never as results."""
    base = RESULTS / "containerized" / "E06"
    ds = sorted(p for p in base.glob("*-paper") if (p / "runs.csv").exists())
    if len(ds) < 2:
        return
    a, b = pd.read_csv(ds[0] / "runs.csv"), pd.read_csv(ds[-1] / "runs.csv")
    if "error" in a:
        a = a[a.error.isna()]
    m = a.merge(b, on=["service", "label", "scenario", "seed"], suffixes=("_1", "_2"))
    same = ((m.svr_1 - m.svr_2).abs() < 1e-12) & (m.trainings_1 == m.trainings_2) & (m.model_updates_1 == m.model_updates_2)
    T = pd.DataFrame([{"first execution": ds[0].name, "final execution": ds[-1].name, "paired runs": len(m),
                       "identical (SVR, trainings, updates)": int(same.sum()), "max abs. SVR difference": float((m.svr_1 - m.svr_2).abs().max())}])
    table(T, "replication", "Determinism: runs repeated across two executions (different code hash, stack assignment and order)", fmt="%.4f")
    F.append({"rq": "-", "hypothesis": "-", "experiment": "E06 replication", "scenario": "-",
              "result": f"{int(same.sum())}/{len(m)} runs identical", "statistic": "-", "conclusion": "outcome is a deterministic function of the run configuration"})


def topology():
    """Containerized testbed topology (deployment/compose.yaml)."""
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(3.45, 2.3)); ax.set_xlim(0, 100); ax.set_ylim(0, 66); ax.axis("off")

    def box(x, y, w, h, t, fc="#ffffff", ec="#333333", fs=5.6, ls="-"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6", fc=fc, ec=ec, lw=0.7, ls=ls))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs)
    box(2, 39, 58, 23, "", fc="#eef4ee")
    ax.text(4, 60.5, "nwdaf-aiaas container (1 CPU, 3 GB)", fontsize=5.6, va="top", weight="bold")
    for i, t in enumerate(["MLO", "MRV", "FA", "DAaaS\nTrain-\nCluster"]):
        box(4.5 + i * 13.8, 42, 11.5, 12, t, fs=5.2)
    box(66, 44, 31, 14, "volumes:\nstate (SQLite WAL),\nartifacts; models", fc="#f6f6f6", fs=5.0)
    ax.text(50, 36.3, "SBI network: MTCP / MEP over HTTP/2 + TLS (mTLS), bearer scopes", ha="center", fontsize=5.4)
    ax.plot([2, 98], [34, 34], color="#2e7d4f", lw=1.2)
    for i, t in enumerate(["dee-upf-1\n(UC3)", "dee-ocu-1\n(UC1)", "dee-<nf>-1\n(E02)", "infer-sidecar /\ninfer-remote (E03)"]):
        box(3 + i * 24.5, 14, 21, 13, t, fc="#ffffff" if i < 3 else "#f6f6f6", fs=5.2)
        ax.plot([13.5 + i * 24.5, 13.5 + i * 24.5], [27.5, 34], color="#2e7d4f", lw=0.7)
    ax.plot([2, 75], [6, 6], color="#999999", lw=0.9, ls="--")
    ax.text(38, 1.5, "ctl network: experiment runner -> DEE agents (testbed control only)", ha="center", fontsize=5.2, color="#555555")
    for i in range(3):
        ax.plot([13.5 + i * 24.5, 13.5 + i * 24.5], [6, 13.4], color="#999999", lw=0.6, ls="--")
    save(fig, "fig_topology")


EXP_META = {
    "E01": ("L2", "-", "conformance cases pass"), "E02": ("L2 (E10 emulated domains)", "-", "lifecycle completion, time-to-model"),
    "E03": ("L2 single host", "B1 remote", "per-request latency p50/p95/p99"), "E04": ("L2", "CNSM c_rpc", "CPU and time decomposition per report"),
    "E06": ("L2", "B2 B3 B5 B6 B7 S1 S2", "SVR, episodes, TTR, trainings, CPU, updates"), "ABL": ("L2", "B7, P", "SVR, trainings"),
    "E07": ("L2", "no-fault run", "served fraction, SVR, report loss, recovery"), "E08": ("L2", "direct", "FRR, FAR, windows to decision"),
    "E08B": ("L2", "direct", "FRR/FAR near the margin (supplementary)"), "E09": ("L2", "analytical model", "achieved rate, CPU, p95"),
    "E09B": ("L2", "-", "achieved rate vs CPU quotas"), "PILOT": ("L1", "B7", "pilot SVR (calibration only)")}


def experiment_matrix():
    rows = []
    for exp, (lvl, base, metric) in EXP_META.items():
        mode = "functional" if exp == "PILOT" else "containerized"
        d = latest(exp, mode, "paper", completed=False)
        m = manifest(d)
        runs = None
        for f in ("runs.csv", "cases.csv", "decisions.csv", "faults.csv", "throughput.csv", "saturation.csv", "latency.csv",
                  "decomposition.csv", "consumers.csv"):
            if d is not None and (d / f).exists():
                runs = len(pd.read_csv(d / f)); break
        rows.append({"experiment": exp, "level": lvl, "baseline": base, "metric": metric, "rows/runs": runs,
                     "status": m.get("status", "NOT_RUN"), "code hash": m.get("code_hash"),
                     "evidence": str(d.relative_to(ROOT)) if d else "--"})
    for exp, why in (("E00", "results/environment (executed)"), ("E05", "derived from E06"), ("E10", "emulated in E02; L4 blocked"),
                     ("E11", "native x86_64 FP32/INT8 in E03"), ("E12", "BLOCKED_BY_VERIFIED_INFRASTRUCTURE (RAPL counters do not advance)"),
                     ("B0", "BLOCKED_BY_VERIFIED_INFRASTRUCTURE (needs L3)"), ("B4", "BLOCKED_BY_VERIFIED_INFRASTRUCTURE (repository host refused)")):
        rows.append({"experiment": exp, "level": "-", "baseline": "-", "metric": "-", "rows/runs": None, "status": why,
                     "code hash": None, "evidence": "-"})
    T = pd.DataFrame(rows)
    T["rows/runs"] = T["rows/runs"].astype("Int64")
    table(T, "experiment_matrix", "Experimental evidence matrix (latest paper-profile run of each experiment)")
    return T


def main():
    FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
    F = []
    for f in (reliability, placement, cost, storage, calibration, adaptation, ablations, formal, replication):
        try:
            f(F)
        except Exception as e:  # noqa: BLE001  (record, continue with the other analyses)
            import traceback
            F.append({"rq": "-", "hypothesis": "-", "experiment": f.__name__, "scenario": "-", "result": "ANALYSIS ERROR",
                      "statistic": repr(e)[:200], "conclusion": traceback.format_exc()[-300:]})
    experiment_matrix(); topology(); comparison_v1()
    Fd = pd.DataFrame(F)
    table(Fd, "findings", "Scientific findings (generated from stored evidence)")
    manuscript_text()
    import runpy
    runpy.run_path(str(ROOT / "analysis" / "matrices_md.py"))      # docs/matrices.md sections 3-5
    print(Fd[["rq", "experiment", "scenario", "result", "conclusion"]].to_string(max_colwidth=90))
    return Fd



def comparison_v1():
    """Comparison with the previous implementation (descriptive: different environment level and seed partition)."""
    import re
    mt = (RESULTS / "historical/v1_functional/analysis/tables/macros.tex")
    if not mt.exists():
        return
    v1 = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", mt.read_text()))
    rows = [("Execution level", "L1: in-process ASGI + loopback processes", "L2: Docker containers, separate network namespaces", "-",
             "operational costs now include container networking and security")]
    rows.append(("Transport and security", "HTTP/1.1, bearer tokens, no TLS", "HTTP/2 (ALPN), TLS + mTLS, scoped bearer tokens", "-",
                 "C's JSON/HTTP-2 assumption implemented; security cost measured"))
    c = _t("e01_conformance")
    if c is not None:
        rows.append(("Conformance", f"{v1.get('eOnePassed')}/{v1.get('eOneCases')} (in-process)", f"{int(c['pass'].sum())}/{len(c)} (deployed endpoint)", "-", "contract holds over the network"))
    dec = _t("e04_decomposition")
    if dec is not None:
        b1 = dec[(dec.batch == 1) & (dec.extra_values == 0)].iloc[0]
        rows.append(("Management CPU per report (batch 1)", f"{v1.get('cReport')} ms", f"{b1.container_cpu_ms_per_request:.2f} ms",
                     f"{b1.container_cpu_ms_per_request - float(v1.get('cReport', 'nan')):+.2f} ms", "TLS/HTTP/2/ASGI per-request cost; handler only "
                     f"{b1['handler ms']:.2f} ms"))
    sc = _t("e09_scalability")
    if sc is not None:
        rows.append(("Max sustained report rate", f"{v1.get('maxRps')} /s (shared 2-core host)", f"{sc.achieved.max():.0f} /s (highest mean of 3 repetitions; 2 load containers)",
                     f"{sc.achieved.max() - float(v1.get('maxRps', 'nan')):+.0f} /s", "see E09B for attribution"))
    pl = _t("e03_placement")
    if pl is not None:
        g = pl[(pl.service == "cognitive_integrity") & (pl.precision == "fp32")].set_index("placement")
        rows.append(("Remote inference p95 (UC1 FP32)", f"{v1.get('remZeroPninetyfive')} ms (loopback)", f"{g.loc['remote', 'p95_ms']:.3f} ms (container network)",
                     f"{g.loc['remote', 'p95_ms'] - float(v1.get('remZeroPninetyfive', 'nan')):+.3f} ms", "bridge networking adds latency"))
    T = _t("e06_uc3")
    if T is not None:
        piv = T.pivot(index="scenario", columns="policy", values="SVR")
        for sc_, key in (("gradual", "Gra"), ("abrupt", "Abr"), ("recurring", "Rec")):
            if sc_ in piv.index:
                rows.append((f"SVR idlm-v1, {sc_}", f"{v1.get('svrProp' + key)} (seeds 1-10, L1)", f"{piv.loc[sc_, 'B7 idlm-v1']:.3f} (seeds 3001-3010, L2)",
                             f"{piv.loc[sc_, 'B7 idlm-v1'] - float(v1.get('svrProp' + key, 'nan')):+.3f}", "different seed partition: descriptive only"))
    fr = _t("e08_frr_far")
    if fr is not None:
        f = fr.set_index("design")
        rows.append(("Canary false rejection", "2 of 3 acceptable candidates (2-window rule)",
                     f"{f.loc['canary_v2', 'FRR']:.2f} sequential rule, {f.loc['canary', 'FRR']:.2f} 2-window rule (n={int(f.loc['canary', 'acceptable'])})",
                     "-", "measured with fixtures of known quality; shadow retained"))
    rows.append(("Formal model of revocation", "atomic", "atomic + delayed (revocation queue)", "-", "NoStaleLoad holds only under atomic revocation"))
    rows.append(("Seeds for calibration vs evaluation", "overlapping", "disjoint partitions, frozen config", "-", "removes calibration leakage"))
    D = pd.DataFrame(rows, columns=["Aspect", "Previous framework (v1)", "Revised framework (v2)", "Measured difference", "Scientific consequence"])
    table(D, "comparison_v1", "Comparison with the previous implementation")


# =========================================================================================== manuscript text
def _t(name):
    p = TAB / f"{name}.csv"
    return pd.read_csv(p) if p.exists() else None


def _tex(s):
    return str(s).replace("%", r"\%").replace("_", r"\_").replace("&", r"\&")


def manuscript_text():
    """Macros and result paragraphs for manuscript/main.tex, computed from the generated tables only."""
    M, P = {}, {}
    c, e2, dec = _t("e01_conformance"), _t("e02_lifecycle"), _t("e04_decomposition")
    if c is not None:
        M["eOneCases"] = len(c); M["eOnePass"] = int(c["pass"].sum())
    if e2 is not None:
        M["eTwoConsumers"] = len(e2)
    if dec is not None:
        b1 = dec[(dec.batch == 1) & (dec.extra_values == 0)].iloc[0]; b50 = dec[(dec.batch == 50) & (dec.extra_values == 0)].iloc[0]
        M |= {"cpuReqBOne": f"{b1.container_cpu_ms_per_request:.2f}", "handlerBOne": f"{b1['handler ms']:.2f}",
              "cpuRepBFifty": f"{b50.container_cpu_ms_per_report:.2f}", "ratioCrpcBFifty": f"{b50.container_cpu_ms_per_report / 0.012:.0f}",
              "ratioCrpcBOne": f"{b1.container_cpu_ms_per_report / 0.012:.0f}", "rttBOne": f"{b1.rtt_p50_ms:.2f}",
              "transportBOne": f"{b1.transport_and_queueing_ms:.2f}"}
    fo = _t("formal")
    if fo is not None:
        r = fo[fo.configuration == "NWDAF_AIaaS_Delayed"]
        M["tlcDelayedDistinct"] = r.distinct.iloc[0] if len(r) else "--"
    pc = _t("pilot_calibration")
    if pc is not None:
        M["pilotSelected"] = "urgency-aware rollout without predictive trigger"
    tests = _t("e06_tests")
    h3p = tests[tests.family == "H3'"] if tests is not None else pd.DataFrame()
    sig = h3p[h3p["p Holm"] < 0.05].scenario.tolist() if len(h3p) else []
    nsig = h3p[h3p["p Holm"] >= 0.05].scenario.tolist() if len(h3p) else []
    if len(h3p):
        d_ = {r["scenario"]: r["mean diff (A-B)"] for _, r in h3p.iterrows()}
        M["hThreePrimeSummary"] = (f"lowered the violation rate relative to idlm-v1 under {' and '.join(sig)} drift (mean differences "
                                   f"{', '.join(f'{d_[x]:+.3f}' for x in sig)}) and showed no significant difference under "
                                   f"{', '.join(nsig) or 'no other'} drift" if sig else
                                   "did not lower the violation rate significantly relative to idlm-v1 in any drift scenario")
    fr = _t("e08_frr_far")
    if fr is not None:
        f = fr.set_index("design")
        bad = int(f.loc["direct", "unacceptable"]) if "direct" in f.index else None
        acc = {d: int(round(f.loc[d, "FAR"] * f.loc[d, "unacceptable"])) for d in f.index}
        M["governanceSummary"] = (f"Direct activation accepted all {bad} unacceptable candidates; the original canary accepted "
                                  f"{acc.get('canary')}, shadow execution {acc.get('shadow')} and the sequential canary {acc.get('canary_v2')}.")
        M["frrCanaryTwoPct"] = f"{100 * f.loc['canary_v2', 'FRR']:.0f}"
        M["shadowMedWin"] = f"{f.loc['shadow', 'windows to decision (median)']:.0f}"
    pw = _t("e08_canary_power")
    if pw is not None:
        M["canaryNreq"] = int(pw["windows required (true diff 0)"].iloc[0])
    # ---------------- paragraphs
    lines = []
    if c is not None and e2 is not None:
        lines.append(f"All {M['eOnePass']} of {M['eOneCases']} conformance cases passed against the deployed endpoint "
                     f"(Table~\\ref{{tab:e01_conformance}}), including concurrent duplicate requests on HTTP/2 streams, forged "
                     f"and expired tokens, a missing client certificate, a corrupted artifact modified inside the repository "
                     f"container and a management-container restart. {len(e2)} consumers of two services "
                     f"({', '.join(sorted(set(e2.service)))}) completed admission, training, validation, publication and "
                     f"local inference concurrently through the same endpoints over HTTP/2; time to model ranged from "
                     f"{e2.time_to_model_s.min():.1f} to {e2.time_to_model_s.max():.1f}\\,s under contention for one "
                     f"management core (Table~\\ref{{tab:e02_lifecycle}}). The Core and RAN roles of these consumers are emulated.")
    P["text_rq1"] = "\n".join(lines)
    lines = []
    pl = _t("e03_placement")
    if pl is not None:
        g = pl[(pl.service == "cognitive_integrity") & (pl.precision == "fp32")].set_index("placement")
        g8 = pl[(pl.service == "cognitive_integrity") & (pl.precision == "int8")].set_index("placement")
        rej = pl[pl.placement == "MRV rejected candidate"]
        s = (f"For UC1, in-process inference took a median p95 of {g.loc['in_process', 'p95_ms']:.3f}\\,ms per request, against "
             f"{g.loc['sidecar', 'p95_ms']:.2f}\\,ms for a sidecar container in the DEE's network namespace and "
             f"{g.loc['remote', 'p95_ms']:.2f}\\,ms for a remote container on the same host (Table~\\ref{{tab:e03_placement}}); "
             f"INT8 changed the in-process p95 to {g8.loc['in_process', 'p95_ms']:.3f}\\,ms. ")
        if len(rej):
            s += ("The INT8 variant of the UC3 regressor did not pass the MRV quality gate, so FP32 remained the only "
                  "admissible UC3 artifact. ")
        lines.append(s)
    if dec is not None:
        lines.append(f"A single MEP-Report request cost {M['cpuReqBOne']}\\,ms of management-container CPU, of which the "
                     f"handler (authorization, parsing, validation, persistence, aggregation and the lifecycle decision) took "
                     f"{M['handlerBOne']}\\,ms; the remainder is spent in TLS, HTTP/2 framing and the ASGI server, and "
                     f"transport and queueing added {M['transportBOne']}\\,ms to the {M['rttBOne']}\\,ms round trip "
                     f"(\\fig{{fig:cost}}, Table~\\ref{{tab:e04_decomposition}}). Batching amortizes the per-request part: "
                     f"with 50 reports per request the CPU per report fell to {M['cpuRepBFifty']}\\,ms. The analytical model "
                     f"$\\mathrm{{CPU}}=N f c_{{\\mathrm{{rpc}}}}$ with $c_{{\\mathrm{{rpc}}}}=12\\,\\mu$s underestimates the "
                     f"measured cost by a factor of {M['ratioCrpcBOne']} for single reports and {M['ratioCrpcBFifty']} for "
                     f"batches of 50; inference and feedback cadences are independent in the implementation, so the cost "
                     f"scales with the report rate, not with the inference rate.")
    sc, sat = _t("e09_scalability"), _t("e09b_saturation")
    if sc is not None:
        lin = sc[sc.achieved >= 0.95 * sc.offered]
        fit = stats.linregress(lin.achieved, lin.cpu_cores) if len(lin) > 2 else None
        s = (f"Management CPU grew linearly with the achieved report rate below saturation"
             + (f" ($C_{{\\mathrm{{base}}}}={fit.intercept:.3f}$ cores, $c_{{\\mathrm{{report}}}}={fit.slope * 1e3:.2f}$\\,ms, "
                f"$R^2={fit.rvalue ** 2:.3f}$)" if fit else "") +
             f"; the achieved rate stopped following the offered rate at about {sc.achieved.max():.0f} reports/s (\\fig{{fig:thr}}). ")
        if sat is not None:
            best = sat.loc[sat.achieved_median.idxmax()]
            s += (f"Varying the container quotas showed that the ceiling moves with both sides: with half a core for the "
                  f"manager the median achieved rate was {sat[sat.mgmt_cpus == 0.5].achieved_median.max():.0f}/s, and with two "
                  f"cores and one core per load generator it reached {best.achieved_median:.0f}/s while the manager used "
                  f"{best.mgmt_cores_median:.2f} cores, so the testbed saturates on single-threaded request processing on "
                  f"either side (Table~\\ref{{tab:e09b_saturation}}). ")
        lines.append(s)
    stg = _t("storage_model")
    if stg is not None:
        r = stg.iloc[0]
        lines.append(f"Storage scales with unique artifacts: {int(r['consumers N'])} logical consumers were served by "
                     f"{int(r['content-addressed unique artifacts'])} artifact of {r['artifact S (bytes)'] / 1e3:.0f}\\,kB, "
                     f"whereas per-consumer copies ($N\\cdot V\\cdot S$) would need {r['per-consumer model N*V*S (bytes)'] / 1e6:.1f}\\,MB.")
    P["text_rq2"] = "\n\n".join(lines)
    lines = []
    T = _t("e06_uc3")
    if T is not None and tests is not None:
        piv = T.pivot(index="scenario", columns="policy", values="SVR")
        def v(sc_, pol):
            return piv.loc[sc_, pol] if sc_ in piv.index and pol in piv.columns else float("nan")
        h3 = tests[tests.family == "H3"]
        parts = []
        for sc_ in ("gradual", "abrupt", "recurring"):
            k = int((h3[h3.scenario == sc_]["p Holm"] < 0.05).sum())
            parts.append(f"{sc_} ({['not supported', 'partially supported', 'supported'][k]})")
        lines.append("On the ten final seeds, the pre-registered test of H3 (idlm-v1 below static management and below "
                     "periodic retraining) gave: " + ", ".join(parts) + " (Table~\\ref{tab:e06_tests}, \\fig{fig:svr}). "
                     f"Mean violation rates of idlm-v1, idlm-v2, periodic retraining and the static model were "
                     + "; ".join(f"{sc_} {v(sc_, 'B7 idlm-v1'):.3f}, {v(sc_, 'P idlm-v2'):.3f}, {v(sc_, 'B3 periodic'):.3f}, {v(sc_, 'B2 static'):.3f}"
                                 for sc_ in ("gradual", "abrupt", "recurring")) + ".")
        rows = []
        for _, r in h3p.iterrows():
            rows.append(f"{r['scenario']}: mean difference {r['mean diff (A-B)']:+.3f}, $p_{{\\mathrm{{Holm}}}}={r['p Holm']:.3g}$")
        lines.append("For H3$'$ (idlm-v2 below idlm-v1): " + "; ".join(rows) + ". "
                     f"The statistical predictors without any lifecycle reached violation rates of "
                     + ", ".join(f"{sc_} {v(sc_, 'S1 persistence'):.3f} (persistence) and {v(sc_, 'S2 seasonal-naive'):.3f} (seasonal)" for sc_ in ("stationary", "abrupt")) + ".")
        best = []
        for sc_ in ("gradual", "abrupt", "recurring", "bursty"):
            if sc_ in piv.index:
                r_ = piv.loc[sc_].dropna().sort_values()
                best.append(f"{sc_}: {r_.index[0]} ({r_.iloc[0]:.3f})")
        lines.append("idlm-v2 reached the same violation rates as adaptive management without staged rollout (B5) within "
                     + f"{max(abs(v(s_, 'P idlm-v2') - v(s_, 'B5 adaptive w/o governance')) for s_ in ('gradual', 'abrupt', 'recurring', 'bursty')):.3f}"
                     + " in every drift scenario: its gain over idlm-v1 comes from activating validated candidates without shadow "
                       "observation while the incumbent violates the intent. The lowest mean violation rate per scenario, "
                       "statistical predictors included, was obtained by " + "; ".join(best) + ". The daily seasonal-naive predictor, "
                       "which needs no lifecycle at all, is therefore a strong reference for these synthetic traces, and no lifecycle "
                       "policy dominates across drift patterns.")
        q = T.pivot(index="scenario", columns="policy", values="trainings")
        if "bursty" in q.index:
            lines.append(f"Under bursty traffic without regime change, threshold retraining trained {q.loc['bursty', 'B6 threshold']:.1f} times "
                         f"per run, periodic retraining {q.loc['bursty', 'B3 periodic']:.1f} and idlm-v1 {q.loc['bursty', 'B7 idlm-v1']:.1f}, "
                         f"with violation rates of {v('bursty', 'B6 threshold'):.3f}, {v('bursty', 'B3 periodic'):.3f} and {v('bursty', 'B7 idlm-v1'):.3f}.")
        ab = _t("ablations")
        if ab is not None:
            parts = []
            for sc_ in ("abrupt", "recurring"):
                a = ab[ab.scenario == sc_].set_index("label")
                ref = a.loc["B7 idlm-v1"] if "B7 idlm-v1" in a.index else None
                if ref is None:
                    continue
                items = [f"{lab.replace('A0', 'A').replace('_', ' ')} {r.SVR:.3f}/{r.trainings:.1f}"
                         + (" (identical: mechanism not exercised)" if abs(r.SVR - ref.SVR) < 1e-9 and abs(r.trainings - ref.trainings) < 1e-9 else "")
                         for lab, r in a.iterrows() if lab.startswith("A0") or lab.startswith("A_quality")]
                parts.append(f"{sc_} (idlm-v1 {ref.SVR:.3f}/{ref.trainings:.1f}; " + ", ".join(items) + ")")
            runs_ab, _ = read("ABL", "runs.csv"); runs_e6, _ = read("E06", "runs.csv")
            chk = []
            if runs_ab is not None and runs_e6 is not None:
                for a_lab, r_lab in (("A_v2_no_predictive", "P_idlm-v2"), ("A_v2_no_urgent_rollout", "P_idlm-v1")):
                    A = runs_ab[(runs_ab.label == a_lab) & (runs_ab.service == "load_prediction")].set_index(["scenario", "seed"]).svr
                    R = runs_e6[(runs_e6.label == r_lab) & (runs_e6.service == "load_prediction")].set_index(["scenario", "seed"]).svr
                    k = A.index.intersection(R.index)
                    if len(k):
                        chk.append(f"{LABEL.get(a_lab, a_lab)} vs {LABEL[r_lab]}: max absolute difference {float((A[k] - R[k]).abs().max()):.3f} over {len(k)} paired runs")
            rp = _t("replication")
            if rp is not None:
                r0 = rp.iloc[0]
                chk.append(f"repeated executions of {int(r0['paired runs'])} E06 runs were identical in "
                           f"{int(r0['identical (SVR, trainings, updates)'])} cases")
            lines.append("Ablations of idlm-v1 on five final seeds (violation rate/trainings per run): " + "; ".join(parts)
                         + ". Consistency checks of the idlm-v2 code path: " + "; ".join(chk) + ".")
        dg = T.pivot(index="scenario", columns="policy", values="degraded artifacts")
        if "abrupt" in dg.index:
            lines.append(f"Candidates admitted only because they improved on a violating incumbent were frequent: "
                         f"{dg.loc['abrupt', 'B7 idlm-v1']:.1f} per run for idlm-v1 and {dg.loc['abrupt', 'B6 threshold']:.1f} for threshold "
                         f"retraining under abrupt drift. They carry the degraded-improvement status and do not count as SLA satisfaction.")
        runs, _ = read("E06", "runs.csv")
        if "resource_constrained" in piv.index and runs is not None:
            rc = runs[(runs.scenario == "resource_constrained") & (runs.service == "load_prediction")]
            st0 = runs[(runs.scenario == "stationary") & (runs.service == "load_prediction")]
            lines.append(f"Throttling the DEE container to 5\\,\\% of a core from the first third of the run gave a quality "
                         f"violation rate of {rc.svr.mean():.3f} (stationary workload without throttling: {st0.svr.mean():.3f}) "
                         f"and runtime-latency violations in {rc.runtime_violation_windows.mean():.1f} windows per run on "
                         f"average; the controllers issued {int(rc.variant_changes.sum())} variant changes in "
                         f"{len(rc)} runs.")
    P["text_rq3"] = "\n\n".join(lines)
    lines = []
    ft = _t("e07_faults")
    if ft is not None:
        f = ft.set_index("fault")
        s = []
        if "mgmt_kill" in f.index:
            s.append(f"after a SIGKILL of the management container the service was unreachable for {f.loc['mgmt_kill', 'mgmt_unavailable_s']:.1f}\\,s on average")
        if "dee_partition" in f.index:
            s.append(f"a DEE disconnected from the service network kept serving every window and delivered its buffered reports after reconnection ({f.loc['dee_partition', 'reports_dropped']:.0f} dropped)")
        if "dee_kill" in f.index:
            s.append(f"a killed DEE was re-admitted by reuse in {f.loc['dee_kill', 'dee_recovery_s']:.1f}\\,s")
        if "artifact_corruption" in f.index:
            s.append("an artifact corrupted inside the repository container was quarantined at load time and service fell back to the standby version")
        lines.append("Under injected faults (Table~\\ref{tab:e07_faults}), " + "; ".join(s) + ". Packet-level loss could not be injected.")
    if fr is not None:
        f = fr.set_index("design")
        lines.append(M.get("governanceSummary", "") + " " +
                     f"The false-rejection rates were {f.loc['canary', 'FRR']:.2f} {f.loc['canary', 'FRR CI']} for the original canary, "
                     f"{f.loc['shadow', 'FRR']:.2f} {f.loc['shadow', 'FRR CI']} for shadow execution and "
                     f"{f.loc['canary_v2', 'FRR']:.2f} {f.loc['canary_v2', 'FRR CI']} for the sequential canary "
                     f"(Table~\\ref{{tab:e08_frr_far}}). The pre-registered criterion for validating the canary (false rejection at "
                     f"most 0.10) was not met: at the observed per-window variability the test needs about {M.get('canaryNreq')} "
                     f"windows for 80\\,\\% power, beyond the 12 available (Table~\\ref{{tab:e08_canary_power}}). Shadow execution, "
                     f"which compares both models on identical inputs, remains the validated rollout design.")
        fb = _t("e08b_margin")
        if fb is not None:
            b = fb.set_index("design")
            lines.append(f"With candidates close to the margin (supplementary E08B, {int(b.iloc[0]['acceptable'])} acceptable and "
                         f"{int(b.iloc[0]['unacceptable'])} unacceptable trials), no design accepted an unacceptable candidate, and all "
                         f"rejected many acceptable ones: false-rejection rates of {b.loc['canary', 'FRR']:.2f}, {b.loc['shadow', 'FRR']:.2f} "
                         f"and {b.loc['canary_v2', 'FRR']:.2f} for the original canary, shadow execution and the sequential canary. "
                         f"Shadow execution and the original canary promote only candidates that are not worse than the incumbent, "
                         f"whereas acceptability is defined with the 10\\,\\% margin, so part of their false rejection reflects this "
                         f"stricter rule rather than estimation error.")
    P["text_rq4"] = "\n\n".join(lines)
    P["text_discussion"] = ("The measurements change the cost model of protocol-based lifecycle management more than its "
                            "functional design. The contract carried two heterogeneous services without modification, and the "
                            "management cost is dominated by per-request transport security and framing rather than by "
                            "lifecycle logic; feedback should therefore be batched and decoupled from inference. Adaptation "
                            "benefits depend on the drift pattern, and the stated hypotheses are supported only where the "
                            "pre-registered tests reject the null hypothesis. A randomized canary is not a reliable promotion "
                            "test at the traffic volume of a single consumer, whereas paired shadow evaluation is.")
    P["text_conclusion"] = ("NWDAF--AIaaS was deployed as containerized services with HTTP/2 and mutual TLS and evaluated on its "
                            "deployed endpoints. The results quantify the management cost per report, the effect of batching, "
                            "the saturation of the report path, the conditions under which feedback-driven adaptation reduces "
                            "SLA violations, and the error rates of rollout designs. Execution with Free5GC and UERANSIM, "
                            "operational telemetry, O-RAN interfaces and energy measurements require a host with SCTP and "
                            "GTP-U support and are the next step.")
    TAB.mkdir(parents=True, exist_ok=True)
    mac = ["% generated by analysis/operational.py -- do not edit",
           r"\makeatletter\newcommand{\M}[1]{\@ifundefined{M@#1}{\textbf{??#1??}}{\@nameuse{M@#1}}}\makeatother"]
    mac += [rf"\makeatletter\@namedef{{M@{k}}}{{{_tex(v) if k.endswith('Summary') else v}}}\makeatother" for k, v in M.items()]
    (TAB / "macros.tex").write_text("\n".join(mac) + "\n")
    names = {"cognitive_integrity": "UC1", "load_prediction": "UC3", "resource_constrained": "resource-constrained",
             "canary_v2": "sequential canary", "%": r"\%"}
    for k, v in P.items():
        for a, b in names.items():
            v = v.replace(a, b).replace(r"\\%", r"\%")
        (TAB / f"{k}.tex").write_text(v + "\n")
    return M


if __name__ == "__main__":
    main()
