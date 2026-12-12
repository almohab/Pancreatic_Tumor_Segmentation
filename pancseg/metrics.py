"""Per-case segmentation metrics, computed on the ORIGINAL voxel grid with the
original spacing (both prediction and reference in canonical orientation).

Structures: 'pancreas' = whole pancreas (labels 1 and 2, as segmented by the
radiologists including the tumor) and 'tumor' = label 2.

Conventions for empty masks (following Metrics Reloaded recommendations):
* reference and prediction both empty: DSC = IoU = 1, distances undefined (NaN)
* exactly one empty: DSC = IoU = 0; HD95/ASSD are NaN and are reported
  separately (count of such cases) and, optionally, imputed with a worst-case
  value (the image diagonal in mm) via 'impute_worst'.
Voxel-level F1 equals DSC by definition; it is reported for completeness.
"""
import numpy as np
from scipy import ndimage


def _surface(mask):
    if not mask.any():
        return mask
    er = ndimage.binary_erosion(mask, structure=ndimage.generate_binary_structure(3, 1), border_value=0)
    return mask & ~er


def surface_distances(pred, ref, spacing):
    """Distances (mm) from each surface voxel of pred to the surface of ref and
    vice versa."""
    sp = _surface(pred)
    sr = _surface(ref)
    dt_ref = ndimage.distance_transform_edt(~sr, sampling=spacing)
    dt_pred = ndimage.distance_transform_edt(~sp, sampling=spacing)
    return dt_ref[sp], dt_pred[sr]


def _crop_pair(a, b, margin=3):
    m = a | b
    if not m.any():
        return a, b
    idx = np.where(m)
    sl = tuple(slice(max(0, int(i.min()) - margin), int(i.max()) + 1 + margin) for i in idx)
    return a[sl], b[sl]


def binary_metrics(pred, ref, spacing):
    pred = pred.astype(bool)
    ref = ref.astype(bool)
    tp = int((pred & ref).sum())
    fp = int((pred & ~ref).sum())
    fn = int((~pred & ref).sum())
    tn = int(pred.size - tp - fp - fn)
    out = dict(tp=tp, fp=fp, fn=fn, tn=tn, vol_ref_ml=ref.sum() * np.prod(spacing) / 1000,
               vol_pred_ml=pred.sum() * np.prod(spacing) / 1000)
    if tp + fp + fn == 0:
        out.update(dsc=1.0, iou=1.0, precision=np.nan, recall=np.nan, f1=1.0,
                   specificity=1.0, hd95=np.nan, assd=np.nan, empty="both")
        return out
    out["dsc"] = 2 * tp / (2 * tp + fp + fn)
    out["iou"] = tp / (tp + fp + fn)
    out["precision"] = tp / (tp + fp) if tp + fp else np.nan
    out["recall"] = tp / (tp + fn) if tp + fn else np.nan
    out["f1"] = out["dsc"]
    out["specificity"] = tn / (tn + fp) if tn + fp else np.nan
    if pred.any() and ref.any():
        a, b = _crop_pair(pred, ref)
        d1, d2 = surface_distances(a, b, spacing)
        d = np.concatenate([d1, d2])
        out["hd95"] = float(max(np.percentile(d1, 95), np.percentile(d2, 95)))
        out["assd"] = float(d.mean())
        out["empty"] = "none"
    else:
        out["hd95"] = np.nan
        out["assd"] = np.nan
        out["empty"] = "pred" if not pred.any() else "ref"
    return out


def lesion_metrics(pred_t, ref_t, spacing, min_overlap_dice=0.1):
    """Lesion (connected-component, 26-connectivity) detection statistics.
    A reference lesion is detected if some predicted component overlaps it with
    component Dice >= min_overlap_dice; predicted components that match no
    reference lesion are false positives."""
    st = np.ones((3, 3, 3), bool)
    lr, nr = ndimage.label(ref_t, structure=st)
    lp, npred = ndimage.label(pred_t, structure=st)
    vox_ml = np.prod(spacing) / 1000
    detected = 0
    matched_pred = set()
    ref_sizes = []
    for i in range(1, nr + 1):
        ri = lr == i
        ref_sizes.append(ri.sum() * vox_ml)
        ids = np.unique(lp[ri])
        ok = False
        for j in ids[ids > 0]:
            pj = lp == j
            d = 2 * (ri & pj).sum() / (ri.sum() + pj.sum())
            if d >= min_overlap_dice:
                ok = True
                matched_pred.add(int(j))
        detected += ok
    fp_components = npred - len(matched_pred)
    return dict(n_ref_lesions=nr, n_pred_components=npred, n_detected=detected,
                n_fp_components=fp_components, ref_lesion_ml=ref_sizes)


def equivalent_diameter_mm(volume_ml):
    """Diameter of the sphere with the same volume (used to stratify tumors)."""
    return float((6 * volume_ml * 1000 / np.pi) ** (1 / 3)) if volume_ml > 0 else 0.0


def case_metrics(pred_lab, ref_lab, spacing):
    res = {}
    for name, fn in (("pancreas", lambda a: a > 0), ("tumor", lambda a: a == 2)):
        m = binary_metrics(fn(pred_lab), fn(ref_lab), spacing)
        res.update({f"{name}_{k}": v for k, v in m.items()})
    les = lesion_metrics(pred_lab == 2, ref_lab == 2, spacing)
    res.update({f"lesion_{k}": v for k, v in les.items() if k != "ref_lesion_ml"})
    res["tumor_eq_diam_mm"] = equivalent_diameter_mm(res["tumor_vol_ref_ml"])
    # tumor voxels predicted outside the predicted pancreas, and outside the reference pancreas
    res["tumor_fp_outside_ref_pancreas_ml"] = float(((pred_lab == 2) & (ref_lab == 0)).sum()
                                                    * np.prod(spacing) / 1000)
    return res


def impute_worst(df, shape_mm_col="diag_mm"):
    """Return a copy where NaN HD95/ASSD caused by one empty mask are replaced by
    the image diagonal (mm). Report both versions."""
    out = df.copy()
    for s in ("pancreas", "tumor"):
        for m in ("hd95", "assd"):
            col = f"{s}_{m}"
            mask = out[col].isna() & out[f"{s}_empty"].isin(["pred", "ref"])
            out.loc[mask, col] = out.loc[mask, shape_mm_col]
    return out
