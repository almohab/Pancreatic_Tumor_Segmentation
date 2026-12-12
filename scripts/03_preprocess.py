"""Preprocess all labelled cases with statistics from the TRAINING split only.

    python scripts/03_preprocess.py --config configs/default.yaml --splits results/splits.json

Steps per case: closest-canonical orientation -> crop to body (HU > -500)
-> resample to the target spacing (cubic for CT, nearest for labels)
-> clip to [p0.5, p99.5] of training pancreas voxels -> z-score.
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pancseg.data import foreground_intensity_stats, list_cases, preprocess_case  # noqa: E402
from pancseg.utils import load_config  # noqa: E402
from pancseg.utils import load_json, save_json  # noqa: E402


def _job(args):
    c, out, sp, st = args
    return preprocess_case(c, out, sp, st)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--splits", default="results/splits.json")
    ap.add_argument("--per_case", default="results/dataset/per_case.csv")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cfg = load_config(a.config)
    sp = load_json(a.splits)
    _, train_cases, _ = list_cases(cfg["paths"]["msd_root"])
    by_id = {c["case_id"]: c for c in train_cases}
    tr = [by_id[i] for i in sp["train"]]
    target = cfg["preprocessing"]["target_spacing"]
    if target is None:
        pc = pd.read_csv(a.per_case).set_index("case_id").loc[sp["train"]]
        target = [float(pc.sx.median()), float(pc.sy.median()), float(pc.sz.median())]
    stats = foreground_intensity_stats(tr)
    out = Path(cfg["paths"]["prep_dir"])
    save_json(dict(target_spacing=target, intensity=stats, computed_on="train split only",
                   n_train_cases=len(tr)), out / "plan.json")
    print("target spacing", target, "intensity", stats)
    ids = sp["train"] + sp["val"] + sp["test"]
    jobs = [(by_id[i], out, target, stats) for i in ids]
    with ProcessPoolExecutor(a.workers) as ex:
        for k, m in enumerate(ex.map(_job, jobs)):
            print(f"[{k + 1}/{len(jobs)}] {m['case_id']} {m['resampled_shape']}", flush=True)


if __name__ == "__main__":
    main()
