"""Patient-level split of the 281 labelled MSD cases (official test labels are
not available and are never used).

    python scripts/02_make_splits.py --per_case results/dataset/per_case.csv --out results/splits.json

* test set: 'test_fraction' of the labelled cases, stratified by tumor-volume
  tertile, never used for training, model selection or threshold tuning;
* validation set: 'val_fraction' of the labelled cases, drawn from the rest
  (stratified likewise), used for model selection (best checkpoint);
* train: remaining cases.
Also writes 5 cross-validation folds over the non-test cases (optional
secondary analysis) and an nnU-Net v2 splits_final.json with the same
train/validation partition.
MSD provides one CT volume per patient, so case-level = patient-level.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pancseg.utils import save_json  # noqa: E402


def stratified_take(df, frac, strat, rng):
    take = []
    for _, g in df.groupby(strat):
        ids = g.case_id.tolist()
        rng.shuffle(ids)
        take += ids[: int(round(frac * len(ids)))]
    return sorted(take)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_case", default="results/dataset/per_case.csv")
    ap.add_argument("--out", default="results/splits.json")
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--test_fraction", type=float, default=0.20)
    ap.add_argument("--val_fraction", type=float, default=0.10)
    a = ap.parse_args()
    df = pd.read_csv(a.per_case)
    df = df[(df.split == "official_train") & df.get("error", pd.Series([np.nan] * len(df))).isna()].copy()
    df["tertile"] = pd.qcut(df.tumor_ml.rank(method="first"), 3, labels=False)
    rng = np.random.default_rng(a.seed)
    test = stratified_take(df, a.test_fraction, "tertile", rng)
    rest = df[~df.case_id.isin(test)]
    val = stratified_take(rest, a.val_fraction / (1 - a.test_fraction), "tertile", rng)
    train = sorted(set(rest.case_id) - set(val))
    assert not (set(train) & set(test)) and not (set(val) & set(test)) and not (set(train) & set(val))
    # 5-fold CV over non-test cases (secondary analysis)
    ids = rest.case_id.tolist()
    rng.shuffle(ids)
    folds = [sorted(ids[i::5]) for i in range(5)]
    splits = dict(seed=a.seed, train=train, val=val, test=test,
                  cv5=[dict(train=sorted(set(ids) - set(f)), val=f) for f in folds],
                  counts=dict(train=len(train), val=len(val), test=len(test)))
    save_json(splits, a.out)
    save_json([dict(train=train, val=val)], Path(a.out).with_name("nnunet_splits_final.json"))
    print(splits["counts"])


if __name__ == "__main__":
    main()
