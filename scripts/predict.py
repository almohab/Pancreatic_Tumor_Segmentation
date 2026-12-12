"""Predict the held-out test cases and save label maps on the original grid.

    python scripts/predict.py --exp PGSeg [--tta] [--ids test|val]

Writes runs/<exp>/pred_<ids>/<case>.nii.gz (canonical orientation, original
voxel grid) and runs/<exp>/inference_<ids>.csv (seconds and peak GPU memory
per volume). With --tta also writes the tumor uncertainty map.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pancseg.data import restore_to_original  # noqa: E402
from pancseg.utils import load_config  # noqa: E402
from pancseg.infer import predict_volume  # noqa: E402
from pancseg.losses import VARIANTS  # noqa: E402
from pancseg.models import build_model, labels_from_probs  # noqa: E402
from pancseg.utils import load_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--splits", default="results/splits.json")
    ap.add_argument("--ids", default="test", choices=["test", "val"])
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cfg = load_config(a.config)
    base = a.exp.split("_fold")[0]
    spec = VARIANTS[base]
    run = Path(cfg["paths"]["runs_dir"]) / a.exp
    ck = run / a.ckpt if (run / a.ckpt).exists() else run / "last.pt"
    model = build_model(spec["model"], spec["head"]).to(a.device)
    model.load_state_dict(torch.load(ck, map_location=a.device, weights_only=False)["model"])
    ids = load_json(a.splits)[a.ids]
    out = run / f"pred_{a.ids}{'_tta' if a.tta else ''}"
    out.mkdir(parents=True, exist_ok=True)
    prep = Path(cfg["paths"]["prep_dir"])
    amp = cfg["training"]["amp"] and a.device != "cpu"
    with open(run / f"inference_{a.ids}{'_tta' if a.tta else ''}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "seconds", "peak_mem_gb", "checkpoint"])
        for cid in ids:
            meta = load_json(prep / cid / "meta.json")
            img = np.load(prep / cid / "image.npy")
            if a.device != "cpu":
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            prob, unc = predict_volume(model, img, spec["head"], cfg["training"]["patch"],
                                       overlap=cfg["inference"]["overlap"], device=a.device, amp=amp, tta=a.tta)
            if a.device != "cpu":
                torch.cuda.synchronize()
            sec = time.perf_counter() - t0
            mem = torch.cuda.max_memory_allocated() / 1024 ** 3 if a.device != "cpu" else float("nan")
            prob_o = restore_to_original(prob, meta)
            lab = labels_from_probs(torch.from_numpy(prob_o)[None], spec["head"])[0].numpy().astype(np.uint8)
            aff = np.array(meta["affine"])
            nib.save(nib.Nifti1Image(lab, aff), out / f"{cid}.nii.gz")
            if unc is not None:
                u = restore_to_original(unc[None], meta)[0]
                nib.save(nib.Nifti1Image(u.astype(np.float32), aff), out / f"{cid}_tumor_uncertainty.nii.gz")
            w.writerow([cid, sec, mem, ck.name])
            print(cid, f"{sec:.1f}s", flush=True)


if __name__ == "__main__":
    main()
