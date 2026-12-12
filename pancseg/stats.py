"""Statistics for per-patient metrics.

* Patient-level bootstrap (percentile) 95% CI of the mean.
* Paired comparison of the proposed method with each baseline on the same
  test patients: two-sided Wilcoxon signed-rank test, Holm-Bonferroni
  correction over the family of comparisons for one metric, effect sizes as
  the mean paired difference with bootstrap 95% CI and the matched-pairs
  rank-biserial correlation r_rb.
Assumptions: patients are independent; the Wilcoxon test assumes the paired
differences are symmetric about their median (checked visually in the
supplementary difference histograms).
"""
import numpy as np
from scipy import stats


def bootstrap_ci(x, n_boot=10000, alpha=0.05, seed=0, stat=np.mean):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n_boot, len(x)))
    bs = stat(x[idx], axis=1)
    return float(stat(x)), float(np.percentile(bs, 100 * alpha / 2)), float(np.percentile(bs, 100 * (1 - alpha / 2)))


def rank_biserial(diff):
    d = np.asarray(diff, float)
    d = d[(d != 0) & ~np.isnan(d)]
    if len(d) == 0:
        return 0.0
    r = stats.rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def paired_comparison(proposed, baselines, n_boot=10000, seed=0):
    """proposed: 1-D array per patient; baselines: dict name -> array (same order).
    Pairs with a NaN in either value are dropped (reported as n)."""
    rows = []
    for name, b in baselines.items():
        a = np.asarray(proposed, float)
        b = np.asarray(b, float)
        ok = ~np.isnan(a) & ~np.isnan(b)
        d = a[ok] - b[ok]
        if len(d) < 1 or np.all(d == 0):
            p = 1.0
        else:
            p = float(stats.wilcoxon(a[ok], b[ok], zero_method="wilcox", alternative="two-sided").pvalue)
        m, lo, hi = bootstrap_ci(d, n_boot=n_boot, seed=seed)
        rows.append(dict(baseline=name, n=int(ok.sum()), mean_diff=m, ci_low=lo, ci_high=hi,
                         wilcoxon_p=p, rank_biserial=rank_biserial(d)))
    adj = holm([r["wilcoxon_p"] for r in rows])
    for r, a in zip(rows, adj):
        r["holm_p"] = float(a)
    return rows
