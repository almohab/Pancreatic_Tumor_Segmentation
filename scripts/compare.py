"""Build the results, baseline-comparison, ablation, size-stratified and
statistical tables from per-case metrics (all methods on the same test cases).

    python scripts/compare.py --proposed PGSeg \
        --baselines unet3d vnet attention_unet nnUNet A0_softmax \
        --ablations A0_softmax A1_regions A2_gated_marginal A4_cond_dice A5_no_marginal

Writes results/tables/*.csv and *.md.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pancseg.stats import bootstrap_ci, paired_comparison  # noqa: E402

MAIN = [("pancreas", "dsc"), ("pancreas", "iou"), ("pancreas", "precision"), ("pancreas", "recall"),
        ("pancreas", "specificity"), ("pancreas", "hd95"), ("pancreas", "assd"),
        ("tumor", "dsc"), ("tumor", "iou"), ("tumor", "precision"), ("tumor", "recall"),
        ("tumor", "specificity"), ("tumor", "hd95"), ("tumor", "assd")]


def load(metrics_dir, name):
    return pd.read_csv(Path(metrics_dir) / f"{name}_per_case.csv").set_index("case_id").sort_index()


def fmt(x, scale=1.0, nd=1):
    m, lo, hi = bootstrap_ci(np.asarray(x, float) * scale)
    sd = np.nanstd(np.asarray(x, float) * scale, ddof=1)
    return f"{m:.{nd}f} ± {sd:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def table(dfs, cols):
    rows = []
    for name, df in dfs.items():
        r = {"method": name, "n": len(df)}
        for st, m in cols:
            pct = m in ("dsc", "iou", "precision", "recall", "f1")
            nd = 4 if m == "specificity" else (1 if pct or m in ("hd95", "assd") else 3)
            r[f"{st} {m.upper()}"] = fmt(df[f"{st}_{m}"], 100 if pct else 1, nd)
        r["lesion sens. (%)"] = f"{100 * df.lesion_n_detected.sum() / max(df.lesion_n_ref_lesions.sum(), 1):.1f}"
        r["FP comp./vol."] = f"{df.lesion_n_fp_components.mean():.2f}"
        r["tumor ml outside ref. pancreas"] = f"{df.tumor_fp_outside_ref_pancreas_ml.mean():.2f}"
        rows.append(r)
    return pd.DataFrame(rows)


def size_table(dfs):
    bins, lab = [0, 20, 40, np.inf], ["<20 mm", "20–40 mm", "≥40 mm"]
    rows = []
    for name, df in dfs.items():
        g = pd.cut(df.tumor_eq_diam_mm, bins, labels=lab, right=False)
        for k in lab:
            d = df[g == k]
            rows.append(dict(method=name, size=k, n=len(d),
                             tumor_dsc=f"{100 * d.tumor_dsc.mean():.1f}" if len(d) else "–",
                             lesion_sens=f"{100 * d.lesion_n_detected.sum() / max(d.lesion_n_ref_lesions.sum(), 1):.1f}"
                             if len(d) else "–"))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="results/metrics")
    ap.add_argument("--out", default="results/tables")
    ap.add_argument("--proposed", default="PGSeg")
    ap.add_argument("--baselines", nargs="+", default=["unet3d", "vnet", "attention_unet", "nnUNet", "A0_softmax"])
    ap.add_argument("--ablations", nargs="+", default=["A0_softmax", "A1_regions", "A2_gated_marginal",
                                                        "A4_cond_dice", "A5_no_marginal"])
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = [a.proposed] + [n for n in dict.fromkeys(a.baselines + a.ablations) if n != a.proposed]
    dfs = {}
    for n in names:
        p = Path(a.metrics) / f"{n}_per_case.csv"
        if p.exists():
            dfs[n] = load(a.metrics, n)
        else:
            print("missing", p)
    ids = sorted(set.intersection(*[set(d.index) for d in dfs.values()]))
    assert all(len(d) == len(ids) for d in dfs.values()), "methods were evaluated on different cases"
    base = {k: v for k, v in dfs.items() if k in [a.proposed] + a.baselines}
    abl = {k: v for k, v in dfs.items() if k in [a.proposed] + a.ablations}
    for nm, sub in (("baseline_comparison", base), ("ablation", abl)):
        t = table(sub, MAIN)
        t.to_csv(out / f"{nm}.csv", index=False)
        (out / f"{nm}.md").write_text(t.to_markdown(index=False))
    s = size_table(base)
    s.to_csv(out / "by_tumor_size.csv", index=False)
    (out / "by_tumor_size.md").write_text(s.to_markdown(index=False))
    prop = dfs[a.proposed]
    rows = []
    for st, m in [("tumor", "dsc"), ("tumor", "hd95"), ("pancreas", "dsc"), ("pancreas", "hd95")]:
        others = {k: v[f"{st}_{m}"].values for k, v in dfs.items() if k != a.proposed}
        for r in paired_comparison(prop[f"{st}_{m}"].values, others):
            rows.append(dict(metric=f"{st} {m.upper()}", **r))
    st_df = pd.DataFrame(rows)
    st_df.to_csv(out / "statistical_comparison.csv", index=False)
    (out / "statistical_comparison.md").write_text(st_df.to_markdown(index=False, floatfmt=".4g"))
    print((out / "baseline_comparison.md").read_text())


if __name__ == "__main__":
    main()
