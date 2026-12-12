"""Unit tests with analytically known answers (run: python -m pytest tests -q)."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pancseg.metrics import binary_metrics, lesion_metrics  # noqa: E402
from pancseg.models import labels_from_probs, probabilities  # noqa: E402
from pancseg.losses import SegLoss  # noqa: E402
from pancseg.stats import holm, paired_comparison  # noqa: E402


def cube(shape, lo, hi):
    m = np.zeros(shape, bool)
    m[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = True
    return m


def test_overlap_metrics():
    a = cube((20, 20, 20), (2, 2, 2), (12, 12, 12))     # 1000 voxels
    b = cube((20, 20, 20), (7, 2, 2), (17, 12, 12))     # shifted by 5 in x, overlap 500
    m = binary_metrics(a, b, (1.0, 1.0, 1.0))
    assert abs(m["dsc"] - 0.5) < 1e-9
    assert abs(m["iou"] - 500 / 1500) < 1e-9
    assert abs(m["precision"] - 0.5) < 1e-9 and abs(m["recall"] - 0.5) < 1e-9
    assert m["f1"] == m["dsc"]


def test_distance_metrics_shift():
    a = cube((30, 30, 30), (5, 5, 5), (15, 15, 15))
    b = cube((30, 30, 30), (8, 5, 5), (18, 15, 15))     # shift 3 voxels in x
    m = binary_metrics(a, b, (2.0, 1.0, 1.0))           # 2 mm along x -> 6 mm
    assert abs(m["hd95"] - 6.0) < 1e-6, m["hd95"]
    assert 0 < m["assd"] <= 6.0


def test_empty_conventions():
    z = np.zeros((5, 5, 5), bool)
    o = cube((5, 5, 5), (1, 1, 1), (3, 3, 3))
    assert binary_metrics(z, z, (1, 1, 1))["dsc"] == 1.0
    m = binary_metrics(z, o, (1, 1, 1))
    assert m["dsc"] == 0.0 and np.isnan(m["hd95"]) and m["empty"] == "pred"


def test_lesions():
    ref = cube((20, 20, 20), (2, 2, 2), (6, 6, 6)) | cube((20, 20, 20), (12, 12, 12), (16, 16, 16))
    pred = cube((20, 20, 20), (2, 2, 2), (6, 6, 6)) | cube((20, 20, 20), (12, 2, 2), (14, 4, 4))
    r = lesion_metrics(pred, ref, (1, 1, 1))
    assert r["n_ref_lesions"] == 2 and r["n_detected"] == 1 and r["n_fp_components"] == 1


def test_gated_containment():
    logits = torch.randn(2, 2, 8, 8, 8) * 5
    p = probabilities(logits, "gated")
    assert torch.allclose(p.sum(1), torch.ones(2, 8, 8, 8), atol=1e-6)
    lab = labels_from_probs(p, "gated")
    pw = torch.sigmoid(logits[:, 0])
    assert not ((lab == 2) & (pw <= 0.5)).any()       # tumor only inside predicted pancreas


def test_losses_finite_and_backprop():
    y = torch.zeros(2, 1, 16, 16, 8, dtype=torch.long)
    y[:, :, 4:12, 4:12, 2:6] = 1
    y[:, :, 6:9, 6:9, 3:5] = 2
    for head, ch, var in (("softmax3", 3, None), ("regions", 2, None), ("gated", 2, {}),
                          ("gated", 2, dict(cond=False)), ("gated", 2, dict(cond_loss="dice")),
                          ("gated", 2, dict(marginal_tumor=False))):
        x = torch.randn(2, ch, 16, 16, 8, requires_grad=True)
        l = SegLoss(head, var)([x, x[:, :, ::2, ::2, ::2]], y)
        l.backward()
        assert torch.isfinite(l) and x.grad is not None


def test_stats():
    rng = np.random.default_rng(0)
    a = rng.normal(0.6, 0.1, 50)
    rows = paired_comparison(a + 0.05, {"b1": a, "b2": a + 0.05})
    assert rows[0]["mean_diff"] > 0.04 and rows[0]["wilcoxon_p"] < 1e-6
    assert rows[1]["wilcoxon_p"] == 1.0
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
