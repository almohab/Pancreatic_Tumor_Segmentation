"""Reading, preprocessing and patch sampling for MSD Task07_Pancreas.

Label convention (MSD): 0 background, 1 pancreas, 2 tumor ('cancer').
Derived regions used throughout: W = whole pancreas = {1, 2}; T = tumor = {2}.
Arrays are kept in nibabel's closest-canonical (RAS) orientation, axis order
(x, y, z). All spacing values are in mm.
"""
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from .utils import load_json, save_json

BODY_HU = -500.0


# --------------------------------------------------------------------- I/O
def load_canonical(path):
    """Load a NIfTI file in closest-canonical orientation.
    Returns (array, spacing_xyz, affine)."""
    img = nib.as_closest_canonical(nib.load(str(path)))
    arr = np.asanyarray(img.dataobj)
    spacing = np.array(img.header.get_zooms()[:3], dtype=float)
    return arr, spacing, img.affine


def list_cases(msd_root):
    """Cases listed in the official dataset.json (training = labelled,
    test = unlabelled, labels withheld by the organisers)."""
    root = Path(msd_root)
    ds = load_json(root / "dataset.json")
    train = []
    for item in ds["training"]:
        cid = Path(item["image"]).name.replace(".nii.gz", "")
        train.append(dict(case_id=cid, image=str(root / item["image"].lstrip("./")),
                          label=str(root / item["label"].lstrip("./"))))
    test = [dict(case_id=Path(p).name.replace(".nii.gz", ""), image=str(root / p.lstrip("./")))
            for p in ds.get("test", [])]
    return ds, train, test


# --------------------------------------------------------------- geometry
def body_bbox(img, margin=4):
    """Bounding box of voxels above BODY_HU (removes air around the patient)."""
    m = img > BODY_HU
    if not m.any():
        return [(0, s) for s in img.shape]
    idx = np.where(m)
    return [(max(0, int(i.min()) - margin), min(s, int(i.max()) + 1 + margin))
            for i, s in zip(idx, img.shape)]


def crop(arr, bbox):
    return arr[tuple(slice(a, b) for a, b in bbox)]


def resample(arr, spacing, target, order):
    """Resample to target spacing with scipy (order 3 for CT, 0 for labels)."""
    factors = np.asarray(spacing, float) / np.asarray(target, float)
    new_shape = np.maximum(1, np.round(np.array(arr.shape) * factors)).astype(int)
    zf = new_shape / np.array(arr.shape)
    out = ndimage.zoom(arr, zf, order=order, mode="nearest", grid_mode=False)
    return out


def resize_to(arr, shape, order):
    zf = np.array(shape) / np.array(arr.shape)
    return ndimage.zoom(arr, zf, order=order, mode="nearest", grid_mode=False)


# ----------------------------------------------------- intensity statistics
def foreground_intensity_stats(cases, every=10, seed=0):
    """CT statistics of voxels inside the annotated pancreas (labels 1 or 2),
    computed on TRAINING cases only (to avoid test-set leakage)."""
    rng = np.random.default_rng(seed)
    vals = []
    for c in cases:
        img, _, _ = load_canonical(c["image"])
        lab, _, _ = load_canonical(c["label"])
        v = img[lab > 0].astype(np.float32)
        if v.size:
            vals.append(rng.choice(v, size=max(1, v.size // every), replace=False))
    v = np.concatenate(vals)
    return dict(p00_5=float(np.percentile(v, 0.5)), p99_5=float(np.percentile(v, 99.5)),
                mean=float(v.mean()), std=float(v.std()), n_sampled=int(v.size))


def normalize(img, stats):
    img = np.clip(img.astype(np.float32), stats["p00_5"], stats["p99_5"])
    return (img - stats["mean"]) / max(stats["std"], 1e-6)


# ------------------------------------------------------------ preprocessing
def preprocess_case(case, out_dir, target_spacing, stats, n_locations=20000, seed=0):
    """Canonical orientation -> body crop -> resample -> clip/z-score.
    Saves image.npy (float16), label.npy (uint8), locs.npz, meta.json."""
    out = Path(out_dir) / case["case_id"]
    out.mkdir(parents=True, exist_ok=True)
    img, sp, aff = load_canonical(case["image"])
    bbox = body_bbox(img)
    img_c = crop(img, bbox).astype(np.float32)
    img_r = resample(img_c, sp, target_spacing, order=3)
    img_n = normalize(img_r, stats).astype(np.float16)
    meta = dict(case_id=case["case_id"], orig_shape=list(img.shape), orig_spacing=sp.tolist(),
                affine=aff.tolist(), bbox=bbox, cropped_shape=list(img_c.shape),
                resampled_shape=list(img_r.shape), target_spacing=list(target_spacing))
    np.save(out / "image.npy", img_n[None])
    if "label" in case:
        lab, sp_l, _ = load_canonical(case["label"])
        assert lab.shape == img.shape, f"{case['case_id']}: image/label shape mismatch"
        lab_r = resample(crop(lab, bbox).astype(np.uint8), sp, target_spacing, order=0)
        np.save(out / "label.npy", lab_r.astype(np.uint8)[None])
        rng = np.random.default_rng(seed)
        locs = {}
        for name, mask in (("whole", lab_r > 0), ("tumor", lab_r == 2)):
            idx = np.argwhere(mask)
            if len(idx) > n_locations:
                idx = idx[rng.choice(len(idx), n_locations, replace=False)]
            locs[name] = idx.astype(np.int32)
        np.savez_compressed(out / "locs.npz", **locs)
        meta["n_whole_vox"] = int((lab_r > 0).sum())
        meta["n_tumor_vox"] = int((lab_r == 2).sum())
    save_json(meta, out / "meta.json")
    return meta


def restore_to_original(prob, meta):
    """Map a (C, X, Y, Z) probability array on the preprocessed grid back to
    the original (canonical) voxel grid. Returns (C, *orig_shape) float32."""
    C = prob.shape[0]
    cs = meta["cropped_shape"]
    out = np.zeros((C, *meta["orig_shape"]), np.float32)
    bbox = meta["bbox"]
    sl = tuple(slice(a, b) for a, b in bbox)
    for c in range(C):
        out[c][sl] = resize_to(prob[c].astype(np.float32), cs, order=1)
    if C > 1:  # outside the body crop: background
        bg_fill = np.ones(meta["orig_shape"], bool)
        bg_fill[sl] = False
        out[0][bg_fill] = 1.0
    return out


# ------------------------------------------------------------ patch dataset
class PatchDataset:
    """Random 3D patches with foreground (pancreas) and tumor oversampling.

    p_fg   : probability that a patch is centred on an annotated pancreas voxel
    p_tumor: given a foreground patch, probability to centre on a tumor voxel
    Data are memory-mapped, so RAM use stays low on Kaggle/Colab.
    """

    def __init__(self, prep_dir, case_ids, patch, samples_per_epoch, p_fg=0.33,
                 p_tumor=0.5, transform=None, seed=0):
        self.dirs = [Path(prep_dir) / c for c in case_ids]
        self.patch = np.array(patch)
        self.n = samples_per_epoch
        self.p_fg, self.p_tumor = p_fg, p_tumor
        self.transform = transform
        self.seed = seed
        self._locs = {}

    def __len__(self):
        return self.n

    def _load(self, d):
        img = np.load(d / "image.npy", mmap_mode="r")
        lab = np.load(d / "label.npy", mmap_mode="r")
        if d not in self._locs:
            z = np.load(d / "locs.npz")
            self._locs[d] = {k: z[k] for k in z.files}
        return img, lab, self._locs[d]

    def _center(self, rng, shape, locs):
        r = rng.random()
        if r < self.p_fg:
            key = "tumor" if (rng.random() < self.p_tumor and len(locs["tumor"])) else "whole"
            if len(locs[key]):
                return locs[key][rng.integers(len(locs[key]))]
        return np.array([rng.integers(s) for s in shape])

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, i, np.random.randint(1 << 30)))
        d = self.dirs[rng.integers(len(self.dirs))]
        img, lab, locs = self._load(d)
        shape = np.array(img.shape[1:])
        c = self._center(rng, shape, locs)
        start = np.clip(c - self.patch // 2, 0, np.maximum(shape - self.patch, 0))
        sl = tuple(slice(int(s), int(s + p)) for s, p in zip(start, self.patch))
        x = np.asarray(img[(slice(None),) + sl], dtype=np.float32)
        y = np.asarray(lab[(slice(None),) + sl], dtype=np.uint8)
        pad = [(0, 0)] + [(0, int(max(0, p - s))) for p, s in zip(self.patch, x.shape[1:])]
        if any(p[1] for p in pad):
            x = np.pad(x, pad, constant_values=float(x.min()))
            y = np.pad(y, pad)
        sample = {"image": x, "label": y}
        if self.transform is not None:
            sample = self.transform(sample)
        return sample["image"], sample["label"]


def train_transforms(cfg):
    """nnU-Net-like augmentation implemented with MONAI (probabilities documented
    in the manuscript, Table II). Mirroring along all three axes is used, as in
    nnU-Net; this also makes flip test-time augmentation (used for the
    uncertainty maps) in-distribution."""
    from monai import transforms as T
    a = cfg["augmentation"]
    return T.Compose([
        T.RandAffined(keys=["image", "label"], prob=a["p_affine"],
                      rotate_range=(0, 0, np.deg2rad(a["rot_deg"])),
                      scale_range=[(a["scale"][0] - 1, a["scale"][1] - 1)] * 3,
                      mode=("bilinear", "nearest"), padding_mode="border"),
        T.RandGaussianNoised(keys=["image"], prob=a["p_noise"], std=0.1),
        T.RandGaussianSmoothd(keys=["image"], prob=a["p_blur"], sigma_x=(0.5, 1.0),
                              sigma_y=(0.5, 1.0), sigma_z=(0.5, 1.0)),
        T.RandScaleIntensityd(keys=["image"], prob=a["p_brightness"], factors=0.25),
        T.RandAdjustContrastd(keys=["image"], prob=a["p_gamma"], gamma=(0.7, 1.5)),
        T.RandFlipd(keys=["image", "label"], prob=a["p_flip"], spatial_axis=0),
        T.RandFlipd(keys=["image", "label"], prob=a["p_flip"], spatial_axis=1),
        T.RandFlipd(keys=["image", "label"], prob=a["p_flip"], spatial_axis=2),
        T.ToTensord(keys=["image", "label"]),
    ])
