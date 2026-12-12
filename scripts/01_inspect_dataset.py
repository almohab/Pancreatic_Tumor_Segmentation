"""Inspect MSD Task07_Pancreas and write the dataset report used for Table I.

    python scripts/01_inspect_dataset.py --msd data/Task07_Pancreas --out results/dataset

Reports: number of volumes (labelled / unlabelled), image dimensions, voxel
spacing, intensity characteristics, label values, pancreas/tumor voxel
proportions, tumor volumes and connected components, and checks for
unreadable, inconsistent or duplicated cases. Also lists stray files such as
macOS '._*' resource forks found in the archive.
"""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pancseg.data import list_cases, load_canonical  # noqa: E402
from pancseg.metrics import equivalent_diameter_mm  # noqa: E402
from pancseg.utils import save_json  # noqa: E402


def small_signature(arr, size=(24, 24, 12)):
    zf = np.array(size) / np.array(arr.shape)
    return ndimage.zoom(arr.astype(np.float32), zf, order=1).ravel()


def inspect_case(c, labelled=True):
    row = dict(case_id=c["case_id"], split="official_train" if labelled else "official_test_unlabelled")
    try:
        img, sp, aff = load_canonical(c["image"])
    except Exception as e:  # unreadable
        row["error"] = f"image: {e}"
        return row, None
    row.update(nx=img.shape[0], ny=img.shape[1], nz=img.shape[2],
               sx=sp[0], sy=sp[1], sz=sp[2], dtype=str(img.dtype),
               finite=bool(np.isfinite(img).all()),
               hu_min=float(img.min()), hu_max=float(img.max()),
               hu_p01=float(np.percentile(img, 1)), hu_p99=float(np.percentile(img, 99)),
               image_sha1=hashlib.sha1(np.ascontiguousarray(img).tobytes()).hexdigest())
    if labelled:
        try:
            lab, spl, _ = load_canonical(c["label"])
        except Exception as e:
            row["error"] = f"label: {e}"
            return row, small_signature(img)
        row["label_shape_match"] = lab.shape == img.shape
        row["label_spacing_match"] = bool(np.allclose(spl, sp, atol=1e-3))
        vals = np.unique(lab)
        row["label_values"] = ";".join(str(int(v)) for v in vals)
        n = lab.size
        vox_ml = np.prod(sp) / 1000
        n1, n2 = int((lab == 1).sum()), int((lab == 2).sum())
        row.update(n_vox=n, n_pancreas=n1, n_tumor=n2, frac_pancreas=n1 / n, frac_tumor=n2 / n,
                   frac_tumor_in_whole=n2 / max(n1 + n2, 1),
                   whole_ml=(n1 + n2) * vox_ml, tumor_ml=n2 * vox_ml,
                   tumor_eq_diam_mm=equivalent_diameter_mm(n2 * vox_ml))
        lt, nt = ndimage.label(lab == 2, structure=np.ones((3, 3, 3)))
        row["tumor_components"] = int(nt)
        if n1 + n2:
            v = img[lab > 0]
            row.update(fg_hu_mean=float(v.mean()), fg_hu_std=float(v.std()))
        if n2:
            v = img[lab == 2]
            row.update(tumor_hu_mean=float(v.mean()), tumor_hu_std=float(v.std()))
            v = img[lab == 1]
            row.update(pancreas_only_hu_mean=float(v.mean()) if v.size else np.nan)
        idx = np.where(lab > 0)[2]
        row["whole_z_extent_mm"] = float((idx.max() - idx.min() + 1) * sp[2]) if idx.size else 0.0
    return row, small_signature(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--msd", default="data/Task07_Pancreas")
    ap.add_argument("--out", default="results/dataset")
    ap.add_argument("--skip_test", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(a.msd)
    ds, train, test = list_cases(root)

    stray = sorted(str(p.relative_to(root)) for p in root.rglob("._*"))
    on_disk_tr = sorted(p.name for p in (root / "imagesTr").glob("pancreas_*.nii.gz"))
    on_disk_lb = sorted(p.name for p in (root / "labelsTr").glob("pancreas_*.nii.gz"))
    on_disk_ts = sorted(p.name for p in (root / "imagesTs").glob("pancreas_*.nii.gz"))

    rows, sigs = [], {}
    for i, c in enumerate(train):
        r, s = inspect_case(c, True)
        rows.append(r)
        if s is not None:
            sigs[c["case_id"]] = s
        print(f"[{i + 1}/{len(train)}] {c['case_id']}", flush=True)
    if not a.skip_test:
        for i, c in enumerate(test):
            r, s = inspect_case(c, False)
            rows.append(r)
            if s is not None:
                sigs[c["case_id"]] = s
            print(f"[test {i + 1}/{len(test)}] {c['case_id']}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_case.csv", index=False)

    # exact duplicates (identical voxel data) and near duplicates (correlation of
    # down-sampled volumes > 0.995)
    exact = df[df.duplicated("image_sha1", keep=False)].groupby("image_sha1")["case_id"].apply(list).tolist() \
        if "image_sha1" in df else []
    ids = list(sigs)
    M = np.stack([(sigs[k] - sigs[k].mean()) / (sigs[k].std() + 1e-6) for k in ids])
    C = M @ M.T / M.shape[1]
    near = [(ids[i], ids[j], float(C[i, j])) for i in range(len(ids)) for j in range(i + 1, len(ids))
            if C[i, j] > 0.995]

    tr = df[df.split == "official_train"]

    def desc(col):
        x = tr[col].astype(float)
        return dict(mean=x.mean(), sd=x.std(), median=x.median(), q1=x.quantile(.25),
                    q3=x.quantile(.75), min=x.min(), max=x.max())

    summary = dict(
        dataset_json=dict(name=ds.get("name"), numTraining=ds.get("numTraining"), numTest=ds.get("numTest"),
                          labels=ds.get("labels"), modality=ds.get("modality"), licence=ds.get("licence"),
                          reference=ds.get("reference")),
        files_on_disk=dict(imagesTr=len(on_disk_tr), labelsTr=len(on_disk_lb), imagesTs=len(on_disk_ts),
                           stray_resource_fork_files=len(stray)),
        n_labelled_inspected=int(len(tr)), n_unlabelled_inspected=int((df.split != "official_train").sum()),
        errors=df[df.get("error", pd.Series(dtype=str)).notna()][["case_id", "error"]].to_dict("records")
        if "error" in df else [],
        label_shape_mismatch=tr.loc[~tr["label_shape_match"].astype(bool), "case_id"].tolist(),
        non_finite_images=df.loc[~df["finite"].astype(bool), "case_id"].tolist(),
        label_values_seen=sorted(set(";".join(tr["label_values"].astype(str)).split(";"))),
        cases_without_tumor=tr.loc[tr["n_tumor"] == 0, "case_id"].tolist(),
        cases_multiple_tumor_components=int((tr["tumor_components"] > 1).sum()),
        exact_duplicate_groups=exact, near_duplicate_pairs=near,
        shape_x=desc("nx"), shape_y=desc("ny"), shape_z=desc("nz"),
        spacing_x=desc("sx"), spacing_y=desc("sy"), spacing_z=desc("sz"),
        median_spacing_xyz=[float(tr.sx.median()), float(tr.sy.median()), float(tr.sz.median())],
        hu_min=desc("hu_min"), hu_max=desc("hu_max"),
        pancreas_fg_hu_mean=desc("fg_hu_mean"), tumor_hu_mean=desc("tumor_hu_mean"),
        frac_pancreas=desc("frac_pancreas"), frac_tumor=desc("frac_tumor"),
        frac_tumor_in_whole=desc("frac_tumor_in_whole"),
        whole_ml=desc("whole_ml"), tumor_ml=desc("tumor_ml"), tumor_eq_diam_mm=desc("tumor_eq_diam_mm"),
        tumors_lt_20mm=int((tr.tumor_eq_diam_mm < 20).sum()),
        tumors_20_40mm=int(((tr.tumor_eq_diam_mm >= 20) & (tr.tumor_eq_diam_mm < 40)).sum()),
        tumors_ge_40mm=int((tr.tumor_eq_diam_mm >= 40).sum()),
        total_class_fraction=dict(
            background=1 - (tr.n_pancreas.sum() + tr.n_tumor.sum()) / tr.n_vox.sum(),
            pancreas=tr.n_pancreas.sum() / tr.n_vox.sum(), tumor=tr.n_tumor.sum() / tr.n_vox.sum()),
        stray_files_example=stray[:5],
    )
    save_json(summary, out / "dataset_summary.json")
    print("wrote", out / "dataset_summary.json")


if __name__ == "__main__":
    main()
