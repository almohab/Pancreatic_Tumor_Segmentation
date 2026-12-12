"""Train one configuration with checkpoint/resume (safe for 12-h Kaggle/Colab sessions).

    python scripts/train.py --exp PGSeg --config configs/default.yaml --splits results/splits.json
    python scripts/train.py --exp PGSeg --resume            # continue after a session ends

Experiments (pancseg.losses.VARIANTS): unet3d, vnet, attention_unet, A0_softmax,
A1_regions, A2_gated_marginal, PGSeg (proposed), A4_cond_dice, A5_no_marginal.
Writes runs/<exp>/{last.pt, best.pt, log.csv, run_info.json}.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pancseg.data import PatchDataset, train_transforms  # noqa: E402
from pancseg.utils import load_config  # noqa: E402
from pancseg.infer import predict_volume  # noqa: E402
from pancseg.losses import VARIANTS, SegLoss  # noqa: E402
from pancseg.models import build_model, count_parameters, labels_from_probs, split_outputs  # noqa: E402
from pancseg.utils import hardware_info, load_json, save_json, seed_everything  # noqa: E402


def dice_np(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2 * (a & b).sum() / s


def validate(model, head, prep, ids, patch, device, amp):
    """Full sliding-window validation on the preprocessed grid (model selection
    only; final metrics are computed later on the original grid)."""
    dw, dt = [], []
    for cid in ids:
        img = np.load(Path(prep) / cid / "image.npy")
        lab = np.load(Path(prep) / cid / "label.npy")[0]
        prob, _ = predict_volume(model, img, head, patch, overlap=0.25, device=device, amp=amp)
        pl = labels_from_probs(torch.from_numpy(prob)[None], head)[0].numpy()
        dw.append(dice_np(pl > 0, lab > 0))
        dt.append(dice_np(pl == 2, lab == 2))
    return float(np.mean(dw)), float(np.mean(dt))


def worker_init(wid):
    np.random.seed((torch.initial_seed() + wid) % 2 ** 32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=list(VARIANTS))
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--splits", default="results/splits.json")
    ap.add_argument("--fold", type=int, default=None, help="use cv5 fold instead of train/val")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--iters", type=int)
    ap.add_argument("--patch", type=int, nargs=3)
    ap.add_argument("--max_hours", type=float, default=11.0, help="stop cleanly before the session limit")
    ap.add_argument("--workers", type=int, help="data-loader workers (overrides config)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    cfg = load_config(a.config)
    tc = cfg["training"]
    if a.epochs: tc["epochs"] = a.epochs
    if a.iters: tc["iters_per_epoch"] = a.iters
    if a.patch: tc["patch"] = a.patch
    if a.workers is not None: tc["num_workers"] = a.workers
    spec = VARIANTS[a.exp]
    sp = load_json(a.splits)
    if a.fold is None:
        tr_ids, va_ids = sp["train"], sp["val"]
        run_dir = Path(cfg["paths"]["runs_dir"]) / a.exp
    else:
        tr_ids, va_ids = sp["cv5"][a.fold]["train"], sp["cv5"][a.fold]["val"]
        run_dir = Path(cfg["paths"]["runs_dir"]) / f"{a.exp}_fold{a.fold}"
    assert not set(tr_ids) & set(sp["test"]) and not set(va_ids) & set(sp["test"]), "test leakage"
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(tc["seed"])
    dev = a.device
    amp = tc["amp"] and dev != "cpu"

    model = build_model(spec["model"], spec["head"]).to(dev)
    loss_fn = SegLoss(spec["head"], spec["variant"])
    opt = torch.optim.SGD(model.parameters(), lr=tc["lr"], momentum=tc["momentum"],
                          nesterov=tc["nesterov"], weight_decay=tc["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    start_epoch, best, train_seconds = 0, -1.0, 0.0
    if a.resume and (run_dir / "last.pt").exists():
        ck = torch.load(run_dir / "last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        start_epoch, best, train_seconds = ck["epoch"] + 1, ck["best"], ck["train_seconds"]
        torch.set_rng_state(ck["rng_torch"]); np.random.set_state(ck["rng_np"])
        print(f"resumed at epoch {start_epoch}")

    info = dict(exp=a.exp, spec=spec, config=cfg, n_train=len(tr_ids), n_val=len(va_ids),
                params=count_parameters(model), hardware=hardware_info(), fold=a.fold)
    save_json(info, run_dir / "run_info.json")
    ds = PatchDataset(cfg["paths"]["prep_dir"], tr_ids, tc["patch"], tc["iters_per_epoch"] * tc["batch_size"],
                      tc["p_fg"], tc["p_tumor"], transform=train_transforms(cfg), seed=tc["seed"])
    dl = torch.utils.data.DataLoader(ds, batch_size=tc["batch_size"], num_workers=tc["num_workers"],
                                     pin_memory=dev != "cpu", worker_init_fn=worker_init,
                                     persistent_workers=tc["num_workers"] > 0)
    log_path = run_dir / "log.csv"
    new_log = not log_path.exists() or start_epoch == 0
    logf = open(log_path, "w" if new_log else "a", newline="")
    lw = csv.writer(logf)
    if new_log:
        lw.writerow(["epoch", "lr", "train_loss", "val_dice_pancreas", "val_dice_tumor", "epoch_s", "peak_mem_gb"])
    session_t0 = time.time()
    for ep in range(start_epoch, tc["epochs"]):
        if hasattr(loss_fn, "set_epoch"):
            loss_fn.set_epoch(ep)
        lr = tc["lr"] * (1 - ep / tc["epochs"]) ** 0.9
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()
        if dev != "cpu":
            torch.cuda.reset_peak_memory_stats()
        t0, losses = time.time(), []
        for x, y in dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=amp):
                outs = split_outputs(model(x))
            loss = loss_fn(outs, y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            scaler.step(opt); scaler.update()
            losses.append(float(loss.detach()))
        ep_s = time.time() - t0
        train_seconds += ep_s
        vp = vt = float("nan")
        if (ep + 1) % tc["val_every"] == 0 or ep + 1 == tc["epochs"]:
            vp, vt = validate(model, spec["head"], cfg["paths"]["prep_dir"], va_ids, tc["patch"], dev, amp)
            if (vp + vt) / 2 > best:
                best = (vp + vt) / 2
                torch.save(dict(model=model.state_dict(), epoch=ep, val_pancreas=vp, val_tumor=vt), run_dir / "best.pt")
        mem = torch.cuda.max_memory_allocated() / 1024 ** 3 if dev != "cpu" else float("nan")
        lw.writerow([ep, lr, np.mean(losses), vp, vt, ep_s, mem]); logf.flush()
        print(f"ep {ep} lr {lr:.5f} loss {np.mean(losses):.4f} val P {vp:.3f} T {vt:.3f} {ep_s:.0f}s", flush=True)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), epoch=ep,
                        best=best, train_seconds=train_seconds, rng_torch=torch.get_rng_state(),
                        rng_np=np.random.get_state()), run_dir / "last.pt")
        if (time.time() - session_t0) / 3600 > a.max_hours and ep + 1 < tc["epochs"]:
            print("time budget reached; rerun with --resume"); break
    info.update(train_hours=train_seconds / 3600, best_val_mean_dice=best,
                finished=(ep + 1 == tc["epochs"]))
    save_json(info, run_dir / "run_info.json")


if __name__ == "__main__":
    main()
