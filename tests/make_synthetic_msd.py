"""Create a tiny SYNTHETIC dataset in the MSD Task07 layout, only for testing
that the pipeline runs end-to-end. It contains no real data; nothing computed
on it is a result."""
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np


def make(root, n_train=10, n_test=2, shape=(96, 96, 32), spacing=(0.8, 0.8, 2.5), seed=0):
    rng = np.random.default_rng(seed)
    root = Path(root)
    for d in ("imagesTr", "labelsTr", "imagesTs"):
        (root / d).mkdir(parents=True, exist_ok=True)
    aff = np.diag(list(spacing) + [1.0])
    X, Y, Z = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    tr, ts = [], []
    for i in range(n_train + n_test):
        img = np.full(shape, -1000.0)
        body = ((X - 48) / 44) ** 2 + ((Y - 48) / 38) ** 2 < 1
        img[body] = rng.normal(30, 20, body.sum())
        cx, cy, cz = rng.uniform(35, 60), rng.uniform(35, 60), rng.uniform(12, 20)
        panc = ((X - cx) / 18) ** 2 + ((Y - cy) / 7) ** 2 + ((Z - cz) / 5) ** 2 < 1
        r = rng.uniform(2.5, 6)
        tum = ((X - cx - 8) / r) ** 2 + ((Y - cy) / r) ** 2 + ((Z - cz) / (r / 3)) ** 2 < 1
        tum &= panc
        img[panc] = rng.normal(110, 15, panc.sum())
        img[tum] = rng.normal(55, 15, tum.sum())
        lab = np.zeros(shape, np.uint8)
        lab[panc] = 1
        lab[tum] = 2
        name = f"pancreas_{i + 1:03d}.nii.gz"
        if i < n_train:
            nib.save(nib.Nifti1Image(img.astype(np.int16), aff), root / "imagesTr" / name)
            nib.save(nib.Nifti1Image(lab, aff), root / "labelsTr" / name)
            tr.append({"image": f"./imagesTr/{name}", "label": f"./labelsTr/{name}"})
        else:
            nib.save(nib.Nifti1Image(img.astype(np.int16), aff), root / "imagesTs" / name)
            ts.append(f"./imagesTs/{name}")
    (root / "imagesTr" / "._pancreas_001.nii.gz").write_bytes(b"\0")  # mimic a macOS resource fork
    json.dump({"name": "Pancreas (SYNTHETIC TEST DATA)", "modality": {"0": "CT"},
               "labels": {"0": "background", "1": "pancreas", "2": "cancer"},
               "numTraining": n_train, "numTest": n_test, "training": tr, "test": ts},
              open(root / "dataset.json", "w"), indent=2)


if __name__ == "__main__":
    make(sys.argv[1] if len(sys.argv) > 1 else "tests/synthetic/Task07_Pancreas")
