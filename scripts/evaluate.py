"""Evaluate predicted label maps against the MSD reference labels on the
ORIGINAL voxel grid. Works for any method that writes <case>.nii.gz files
(our models, nnU-Net, or others), so all methods share one evaluator.

    python scripts/evaluate.py --pred runs/PGSeg/pred_test --name PGSeg
    python scripts/evaluate.py --pred runs/nnunet/pred_test --name nnUNet

Writes results/metrics/<name>_per_case.csv and <name>_summary.json.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pancseg.data import list_cases, load_canonical  # noqa: E402
from pancseg.metrics import case_metrics, impute_worst  # noqa: E402
from pancseg.stats import bootstrap_ci  # noqa: E402
from pancseg.utils import load_json, save_json  # noqa: E402

METRICS = ["dsc", "iou", "precision", "recall", "specificity", "f1", "hd95", "assd"]


def summarize(df, n_boot=10000):
    s = {}
    for st in ("pancreas", "tumor"):
        for m in METRICS:
            x = df[f"{st}_{m}"].astype(float)
            mean, lo, hi = bootstrap_ci(x, n_boot=n_boot)
            s[f"{st}_{m}"] = dict(mean=mean, sd=float(x.std()), median=float(x.median()),
                                  q1=float(x.quantile(.25)), q3=float(x.quantile(.75)),
                                  ci95=[lo, hi], n=int(x.notna().sum()))
        s[f"{st}_empty_pred_cases"] = df.loc[df[f"{st}_empty"] == "pred", "case_id"].tolist()
    s["lesion_sensitivity"] = float(df.lesion_n_detected.sum() / max(df.lesion_n_ref_lesions.sum(), 1))
    s["lesion_fp_per_volume"] = float(df.lesion_n_fp_components.mean())
    s["patients_tumor_missed"] = df.loc[(df.lesion_n_ref_lesions > 0) & (df.lesion_n_detected == 0), "case_id"].tolist()
    bins = [0, 20, 40, np.inf]
    lab = ["<20mm", "20-40mm", ">=40mm"]
    df = df.assign(size_group=pd.cut(df.tumor_eq_diam_mm, bins, labels=lab, right=False))
    s["by_tumor_size"] = {
        g: dict(n=int(len(d)), tumor_dsc_mean=float(d.tumor_dsc.mean()) if len(d) else np.nan,
                lesion_sensitivity=float(d.lesion_n_detected.sum() / max(d.lesion_n_ref_lesions.sum(), 1)))
        for g, d in df.groupby("size_group", observed=False)}
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--msd", default="data/Task07_Pancreas")
    ap.add_argument("--splits", default="results/splits.json")
    ap.add_argument("--ids", default="test")
    ap.add_argument("--out", default="results/metrics")
    a = ap.parse_args()
    _, cases, _ = list_cases(a.msd)
    by_id = {c["case_id"]: c for c in cases}
    ids = load_json(a.splits)[a.ids]
    rows = []
    for cid in ids:
        pf = Path(a.pred) / f"{cid}.nii.gz"
        ref, sp, _ = load_canonical(by_id[cid]["label"])
        if not pf.exists():
            raise FileNotFoundError(f"missing prediction {pf}: every test case must be predicted")
        pred, sp_p, _ = load_canonical(pf)
        assert pred.shape == ref.shape, f"{cid}: prediction grid {pred.shape} != reference {ref.shape}"
        r = dict(case_id=cid, **case_metrics(np.asarray(pred).astype(np.uint8), np.asarray(ref).astype(np.uint8), sp))
        r["diag_mm"] = float(np.linalg.norm(np.array(ref.shape) * sp))
        rows.append(r)
        print(cid, f"P {r['pancreas_dsc']:.3f} T {r['tumor_dsc']:.3f}", flush=True)
    df = pd.DataFrame(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{a.name}_per_case.csv", index=False)
    s = summarize(df)
    s["worst_case_imputed"] = {k: v for k, v in summarize(impute_worst(df)).items() if "hd95" in k or "assd" in k}
    s["n_cases"] = len(df)
    save_json(s, out / f"{a.name}_summary.json")
    print("tumor DSC", s["tumor_dsc"]["mean"], "pancreas DSC", s["pancreas_dsc"]["mean"])


if __name__ == "__main__":
    main()
