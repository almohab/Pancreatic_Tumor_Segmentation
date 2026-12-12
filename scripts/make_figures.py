"""Publication figures generated from the actual dataset, logs and predictions.

    python scripts/make_figures.py --proposed PGSeg --compare nnUNet unet3d vnet attention_unet A0_softmax

Figures (PNG, 400 dpi; widths 3.5 in = one JOIV column, 7.2 in = page):
  fig_dataset.png        dataset characteristics + example CT with reference labels
  fig_curves.png         training loss and validation Dice per epoch
  fig_box.png            per-patient DSC of every method (test set)
  fig_overlays.png       reference vs predictions on representative test cases
  fig_errors.png         tumor DSC vs tumor size; false-positive components
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy import ndimage  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pancseg.data import list_cases, load_canonical  # noqa: E402
from pancseg.utils import load_config  # noqa: E402
from pancseg.utils import load_json  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "font.family": "serif",
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400,
                     "savefig.bbox": "tight"})
C_PANC, C_TUM = "#1f77b4", "#d62728"
WIN = (-100, 240)


def axial(img, z):
    return np.clip(img[:, :, z].T[::-1], *WIN)   # canonical (x,y,z) -> display (rows=y)


def lab_axial(lab, z):
    return lab[:, :, z].T[::-1]


def roi(lab, margin=25):
    idx = np.where(lab > 0)
    return [(max(0, int(i.min()) - margin), int(i.max()) + margin) for i in idx[:2]]


def contour(ax, mask, color, ls="-"):
    if mask.any():
        ax.contour(mask.astype(float), levels=[0.5], colors=[color], linewidths=0.8, linestyles=ls)


def fig_dataset(per_case, msd, out):
    df = pd.read_csv(per_case)
    tr = df[df.split == "official_train"]
    _, cases, _ = list_cases(msd)
    by = {c["case_id"]: c for c in cases}
    q = tr[[Path(by[c]["image"]).exists() for c in tr.case_id]].sort_values("tumor_eq_diam_mm")
    picks = [q.iloc[int(f * (len(q) - 1))].case_id for f in (0.1, 0.5, 0.9)]
    fig = plt.figure(figsize=(7.2, 4.4))
    gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.35)
    ax = fig.add_subplot(gs[0, 0]); ax.hist(tr.tumor_eq_diam_mm, bins=25, color="0.5")
    ax.axvline(20, color=C_TUM, lw=0.8, ls="--"); ax.set_xlabel("Tumor equivalent diameter (mm)"); ax.set_ylabel("Cases")
    ax.set_title(f"a  Tumor size (n = {len(tr)})", loc="left")
    ax = fig.add_subplot(gs[0, 1]); ax.hist(100 * tr.frac_tumor_in_whole, bins=25, color="0.5")
    ax.set_xlabel("Tumor share of pancreas region (%)"); ax.set_title("b  Tumor vs. organ", loc="left")
    ax = fig.add_subplot(gs[0, 2]); ax.scatter(tr.sx, tr.sz, s=6, color="0.3")
    ax.set_xlabel("In-plane spacing (mm)"); ax.set_ylabel("Slice spacing (mm)"); ax.set_title("c  Voxel spacing", loc="left")
    for k, cid in enumerate(picks):
        img, _, _ = load_canonical(by[cid]["image"])
        lab, _, _ = load_canonical(by[cid]["label"])
        z = int(np.argmax((lab == 2).sum((0, 1)))) if (lab == 2).any() else int(np.argmax((lab > 0).sum((0, 1))))
        a = fig.add_subplot(gs[1, k])
        im, lb = axial(img, z), lab_axial(lab, z)
        r0, r1, c0, c1 = 0, lb.shape[0], 0, lb.shape[1]
        ys, xs = np.where(lb > 0)
        if len(ys):
            r0, r1 = max(0, ys.min() - 30), ys.max() + 30; c0, c1 = max(0, xs.min() - 30), xs.max() + 30
        a.imshow(im[r0:r1, c0:c1], cmap="gray"); contour(a, lb[r0:r1, c0:c1] > 0, C_PANC); contour(a, lb[r0:r1, c0:c1] == 2, C_TUM)
        d = tr.set_index("case_id").loc[cid, "tumor_eq_diam_mm"]
        a.set_title(f"{'def'[k]}  {cid}, tumor {d:.0f} mm", loc="left"); a.axis("off")
    fig.text(0.5, 0.005, "Contours: blue = pancreas (incl. tumor), red = tumor (reference). CT window [-100, 240] HU.",
             ha="center", fontsize=7)
    fig.savefig(out / "fig_dataset.png"); plt.close(fig)


def fig_curves(runs_dir, exps, out):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for e in exps:
        p = Path(runs_dir) / e / "log.csv"
        if not p.exists():
            continue
        lg = pd.read_csv(p)
        axs[0].plot(lg.epoch, lg.train_loss, lw=0.8, label=e)
        v = lg.dropna(subset=["val_dice_tumor"])
        axs[1].plot(v.epoch, 100 * v.val_dice_tumor, lw=0.8, marker="o", ms=2, label=e)
    axs[0].set_xlabel("Epoch"); axs[0].set_ylabel("Training loss"); axs[0].set_title("a  Training loss", loc="left")
    axs[1].set_xlabel("Epoch"); axs[1].set_ylabel("Validation tumor DSC (%)"); axs[1].set_title("b  Validation", loc="left")
    axs[1].legend(frameon=False, ncol=1, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.savefig(out / "fig_curves.png"); plt.close(fig)


def fig_box(metrics_dir, names, out):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, st, t in zip(axs, ("pancreas", "tumor"), ("a  Pancreas", "b  Tumor")):
        data = [100 * pd.read_csv(Path(metrics_dir) / f"{n}_per_case.csv")[f"{st}_dsc"].values for n in names]
        ax.boxplot(data, showfliers=False, widths=0.5, medianprops=dict(color="k"))
        for i, d in enumerate(data, 1):
            ax.scatter(i + np.random.default_rng(i).uniform(-0.15, 0.15, len(d)), d, s=4, alpha=0.5, color="0.3")
        ax.set_xticks(range(1, len(names) + 1), names, rotation=35, ha="right")
        ax.set_ylabel("Per-patient DSC (%)"); ax.set_title(f"{t} (n = {len(data[0])} test patients)", loc="left")
    fig.savefig(out / "fig_box.png"); plt.close(fig)


def fig_overlays(metrics_dir, runs_dir, msd, proposed, baseline, out, pred_sub="pred_test"):
    m = pd.read_csv(Path(metrics_dir) / f"{proposed}_per_case.csv").sort_values("tumor_dsc")
    picks = [m.iloc[int(f * (len(m) - 1))].case_id for f in (0.9, 0.5, 0.15)]
    small = m[m.tumor_eq_diam_mm < 20]
    if len(small):
        picks.append(small.iloc[len(small) // 2].case_id)
    picks = list(dict.fromkeys(picks))
    _, cases, _ = list_cases(msd)
    by = {c["case_id"]: c for c in cases}
    cols = ["Reference", proposed, baseline]
    fig, axs = plt.subplots(len(picks), 3, figsize=(7.2, 2.4 * len(picks)), squeeze=False)
    for r, cid in enumerate(picks):
        img, _, _ = load_canonical(by[cid]["image"])
        ref, _, _ = load_canonical(by[cid]["label"])
        preds = [ref] + [load_canonical(Path(runs_dir) / n / pred_sub / f"{cid}.nii.gz")[0] for n in (proposed, baseline)]
        z = int(np.argmax((ref == 2).sum((0, 1))))
        lb = lab_axial(ref, z); ys, xs = np.where(lb > 0)
        r0, r1, c0, c1 = max(0, ys.min() - 30), ys.max() + 30, max(0, xs.min() - 30), xs.max() + 30
        for c, (pl, title) in enumerate(zip(preds, cols)):
            a = axs[r, c]
            p = lab_axial(np.asarray(pl), z)[r0:r1, c0:c1]
            a.imshow(axial(img, z)[r0:r1, c0:c1], cmap="gray")
            contour(a, p > 0, C_PANC); contour(a, p == 2, C_TUM)
            if c:
                contour(a, lb[r0:r1, c0:c1] == 2, "yellow", ls="--")
                dsc = pd.read_csv(Path(metrics_dir) / f"{title}_per_case.csv").set_index("case_id").loc[cid, "tumor_dsc"]
                title = f"{title}: tumor DSC {100 * dsc:.1f}%"
            a.set_title(f"{cid} — {title}" if c == 0 else title, loc="left"); a.axis("off")
    fig.text(0.5, 0.0, "Blue: pancreas; red: tumor; dashed yellow: reference tumor outline.", ha="center", fontsize=7)
    fig.savefig(out / "fig_overlays.png"); plt.close(fig)


def fig_errors(metrics_dir, names, out):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for n in names:
        d = pd.read_csv(Path(metrics_dir) / f"{n}_per_case.csv")
        axs[0].scatter(d.tumor_eq_diam_mm, 100 * d.tumor_dsc, s=6, alpha=0.7, label=n)
    axs[0].set_xscale("log"); axs[0].axvline(20, color="0.5", lw=0.8, ls="--")
    axs[0].set_xlabel("Reference tumor equivalent diameter (mm)"); axs[0].set_ylabel("Tumor DSC (%)")
    axs[0].set_title("a  Accuracy vs. tumor size", loc="left"); axs[0].legend(frameon=False)
    w = 0.8 / len(names)
    for k, n in enumerate(names):
        d = pd.read_csv(Path(metrics_dir) / f"{n}_per_case.csv")
        cnt = d.lesion_n_fp_components.clip(upper=5).value_counts().reindex(range(6), fill_value=0)
        axs[1].bar(np.arange(6) + k * w, cnt.values, width=w, label=n)
    axs[1].set_xticks(np.arange(6) + 0.4 - w / 2, ["0", "1", "2", "3", "4", "≥5"])
    axs[1].set_xlabel("False-positive tumor components per patient"); axs[1].set_ylabel("Patients")
    axs[1].set_title("b  False positives", loc="left")
    fig.savefig(out / "fig_errors.png"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--per_case", default="results/dataset/per_case.csv")
    ap.add_argument("--metrics", default="results/metrics")
    ap.add_argument("--proposed", default="PGSeg")
    ap.add_argument("--compare", nargs="+", default=["nnUNet", "unet3d", "vnet", "attention_unet", "A0_softmax"])
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--out", default="results/figures")
    a = ap.parse_args()
    cfg = load_config(a.config)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    names = [a.proposed] + a.compare
    todo = set(a.only or ["dataset", "curves", "box", "overlays", "errors"])
    if "dataset" in todo: fig_dataset(a.per_case, cfg["paths"]["msd_root"], out)
    if "curves" in todo: fig_curves(cfg["paths"]["runs_dir"], [n for n in names if n != "nnUNet"], out)
    if "box" in todo: fig_box(a.metrics, names, out)
    if "overlays" in todo: fig_overlays(a.metrics, cfg["paths"]["runs_dir"], cfg["paths"]["msd_root"], a.proposed, a.compare[0], out)
    if "errors" in todo: fig_errors(a.metrics, [a.proposed, a.compare[0]], out)
    print("figures in", out)


if __name__ == "__main__":
    main()
