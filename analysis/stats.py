"""Statistical helpers shared by the analyses (bootstrap CIs, paired Wilcoxon with rank-biserial effect size, Holm)."""
from __future__ import annotations

import numpy as np
from scipy import stats


def boot_ci(x, f=np.mean, n=10000, seed=0):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    b = f(x[rng.integers(0, len(x), (n, len(x)))], axis=1)
    return tuple(np.percentile(b, [2.5, 97.5]))


def describe(x):
    x = np.asarray(x, float)
    lo, hi = boot_ci(x)
    return {"n": int((~np.isnan(x)).sum()), "mean": np.nanmean(x), "sd": np.nanstd(x, ddof=1) if len(x) > 1 else np.nan,
            "median": np.nanmedian(x), "iqr": np.nanpercentile(x, 75) - np.nanpercentile(x, 25), "ci_lo": lo, "ci_hi": hi}


def wilcoxon_paired(a, b, alternative="less"):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    if np.allclose(d, 0):
        return 1.0, 0.0
    p = stats.wilcoxon(a, b, alternative=alternative, zero_method="zsplit").pvalue
    r = stats.rankdata(np.abs(d[d != 0]))
    rb = (r[d[d != 0] > 0].sum() - r[d[d != 0] < 0].sum()) / r.sum()      # matched-pairs rank-biserial
    return float(p), float(rb)


def holm(pvals):
    p = np.asarray(pvals, float); order = np.argsort(p); adj = np.empty_like(p); m = len(p); run = 0
    for i, k in enumerate(order):
        run = max(run, (m - i) * p[k]); adj[k] = min(run, 1.0)
    return adj
