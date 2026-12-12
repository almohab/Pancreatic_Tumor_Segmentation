"""Measure seconds per training iteration (GPU compute and data loading) for
every experiment, to fix one equal iteration budget that fits the GPU quota.

    python scripts/benchmark.py --splits results/splits.json
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pancseg.data import PatchDataset, train_transforms  # noqa: E402
from pancseg.losses import VARIANTS, SegLoss  # noqa: E402
from pancseg.models import build_model, split_outputs  # noqa: E402
from pancseg.utils import hardware_info, load_config, load_json, save_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--splits", default="results/splits.json")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--out", default="results/benchmark.json")
    a = ap.parse_args()
    cfg = load_config(a.config)
    tc = cfg["training"]
    dev = "cuda"
    res = {"hardware": hardware_info()}
    x = torch.randn(tc["batch_size"], 1, *tc["patch"], device=dev)
    y = torch.zeros(tc["batch_size"], 1, *tc["patch"], dtype=torch.long, device=dev)
    y[:, :, 60:100, 60:100, 18:30] = 1
    y[:, :, 75:85, 75:85, 22:26] = 2
    for exp in ["PGSeg", "A0_softmax", "unet3d", "attention_unet", "vnet"]:
        spec = VARIANTS[exp]
        m = build_model(spec["model"], spec["head"]).to(dev)
        lf = SegLoss(spec["head"], spec["variant"])
        opt = torch.optim.SGD(m.parameters(), lr=0.01, momentum=0.99, nesterov=True)
        sc = torch.amp.GradScaler("cuda")
        torch.cuda.reset_peak_memory_stats()
        for i in range(a.iters + 5):
            if i == 5:
                torch.cuda.synchronize(); t0 = time.time()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                outs = split_outputs(m(x))
            loss = lf(outs, y)
            sc.scale(loss).backward(); sc.step(opt); sc.update()
        torch.cuda.synchronize()
        res[exp] = dict(s_per_iter=(time.time() - t0) / a.iters,
                        peak_mem_gb=torch.cuda.max_memory_allocated() / 1024 ** 3)
        print(exp, res[exp], flush=True)
        del m, opt
        torch.cuda.empty_cache()
    sp = load_json(a.splits)
    ds = PatchDataset(cfg["paths"]["prep_dir"], sp["train"], tc["patch"], 400, tc["p_fg"], tc["p_tumor"],
                      transform=train_transforms(cfg))
    for nw in (2, 4):
        dl = torch.utils.data.DataLoader(ds, batch_size=tc["batch_size"], num_workers=nw)
        it = iter(dl); next(it); t0 = time.time()
        for _ in range(40):
            next(it)
        res[f"loader_s_per_batch_{nw}workers"] = (time.time() - t0) / 40
        print("loader", nw, res[f"loader_s_per_batch_{nw}workers"], flush=True)
    save_json(res, a.out)


if __name__ == "__main__":
    main()
