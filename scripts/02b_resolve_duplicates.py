"""Remove leakage from exact-duplicate CT volumes found by 01_inspect_dataset.py.

MSD Task07 contains pairs of cases whose image voxel data are bit-identical
(same SHA-1 of the canonical array). If the two members of a pair fall into
different subsets, the evaluation would score a model on an image it was
trained on. This script keeps the TRAINING set unchanged (so preprocessing
statistics, which come from training cases only, stay valid) and

  * drops from the test set any case that duplicates a train or val case;
  * drops from the val set any case that duplicates a train case;
  * keeps duplicates that sit in the same subset (reported, not removed).

    python scripts/02b_resolve_duplicates.py --per_case results/dataset/per_case.csv \
        --splits results/splits.json --out results/splits_dedup.json
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pancseg.utils import load_json, save_json  # noqa: E402


def resolve(per_case, splits):
    df = pd.read_csv(per_case)
    df = df[df.split == "official_train"]
    groups = [g.case_id.tolist() for _, g in df.groupby("image_sha1") if len(g) > 1]
    where = {c: s for s in ("train", "val", "test") for c in splits[s]}
    out = {k: (list(v) if isinstance(v, list) else v) for k, v in splits.items()}
    report = []
    for g in groups:
        subsets = {c: where.get(c) for c in g}
        removed = []
        for c, s in subsets.items():
            others = {where.get(o) for o in g if o != c}
            if s == "test" and others & {"train", "val"}:
                removed.append((c, "test"))
            elif s == "val" and "train" in others:
                removed.append((c, "val"))
        for c, s in removed:
            out[s].remove(c)
        report.append(dict(group=g, subsets=subsets, removed=[c for c, _ in removed]))
    out["counts"] = dict(train=len(out["train"]), val=len(out["val"]), test=len(out["test"]))
    out["duplicates"] = report
    assert set(out["train"]) == set(splits["train"]), "training set must not change"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_case", default="results/dataset/per_case.csv")
    ap.add_argument("--splits", default="results/splits.json")
    ap.add_argument("--out", default="results/splits_dedup.json")
    a = ap.parse_args()
    out = resolve(a.per_case, load_json(a.splits))
    save_json(out, a.out)
    for r in out["duplicates"]:
        print(r)
    print(out["counts"])


if __name__ == "__main__":
    main()
