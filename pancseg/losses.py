"""Loss functions.

Proposed (PG-Seg) loss for the gated head, with logits w (whole pancreas) and
t (tumor given pancreas), P(W)=s(w), P(T|W)=s(t), P(T)=s(w)s(t):

    L = [Dice(P(W),W) + BCE(w,W)]                 marginal pancreas term
      + lambda_m * Dice(P(T),T)                    marginal tumor term
      + lambda_c * [BCE_M(t,T) + Tversky_M(s(t),T)] conditional tumor term

where the conditional terms are evaluated only on voxels of
M = dilate(W_gt), i.e. the tumor classifier learns P(T | inside pancreas).
Inside M the tumor fraction is far larger than in the whole patch, which is
the intended re-balancing for small tumors. Tversky alpha<beta penalises
false negatives more than false positives.
"""
import torch
import torch.nn.functional as F

EPS = 1e-5


def soft_dice(p, g, mask=None):
    """Batch soft Dice loss (sums over batch and space)."""
    if mask is not None:
        p, g = p * mask, g * mask
    inter = (p * g).sum()
    return 1 - (2 * inter + EPS) / (p.sum() + g.sum() + EPS)


def tversky(p, g, alpha=0.3, beta=0.7, mask=None):
    if mask is not None:
        p, g = p * mask, g * mask
    tp = (p * g).sum()
    fp = (p * (1 - g)).sum()
    fn = ((1 - p) * g).sum()
    return 1 - (tp + EPS) / (tp + alpha * fp + beta * fn + EPS)


def masked_bce_logits(logit, g, mask):
    l = F.binary_cross_entropy_with_logits(logit, g, reduction="none")
    return (l * mask).sum() / mask.sum().clamp_min(1.0)


def dilate(mask, k=(7, 7, 3)):
    pad = tuple(x // 2 for x in k)
    return F.max_pool3d(mask, kernel_size=k, stride=1, padding=pad)


class SegLoss(torch.nn.Module):
    def __init__(self, head, variant=None):
        super().__init__()
        self.head = head
        v = dict(cond=True, cond_loss="tversky", marginal_tumor=True, alpha=0.3, beta=0.7,
                 lambda_m=1.0, lambda_c=1.0, dilate=(7, 7, 3), warmup_epochs=0)
        v.update(variant or {})
        self.v = v
        self.epoch = 0

    def set_epoch(self, epoch):
        """Curriculum for the conditional term (only used when warmup_epochs > 0)."""
        self.epoch = epoch

    def single(self, logits, y):
        """logits (B,C,...), y (B,1,...) uint8/long label map {0,1,2}."""
        y = y.long()
        W = (y > 0).float()
        T = (y == 2).float()
        if self.head == "softmax3":
            ce = F.cross_entropy(logits, y[:, 0])
            p = torch.softmax(logits, 1)
            dc = 0.5 * (soft_dice(p[:, 1:2], (y == 1).float()) + soft_dice(p[:, 2:3], T))
            return ce + dc
        if self.head == "regions":
            pw, pt = torch.sigmoid(logits[:, :1]), torch.sigmoid(logits[:, 1:2])
            return (F.binary_cross_entropy_with_logits(logits[:, :1], W) + soft_dice(pw, W)
                    + F.binary_cross_entropy_with_logits(logits[:, 1:2], T) + soft_dice(pt, T))
        if self.head == "gated":
            v = self.v
            w, t = logits[:, :1], logits[:, 1:2]
            pw = torch.sigmoid(w)
            pt_cond = torch.sigmoid(t)
            pt = pw * pt_cond
            loss = F.binary_cross_entropy_with_logits(w, W) + soft_dice(pw, W)
            if v["marginal_tumor"]:
                loss = loss + v["lambda_m"] * soft_dice(pt, T)
            if v["cond"]:
                M = dilate(W, tuple(v["dilate"])) if v["dilate"] else W
                cl = (tversky(pt_cond, T, v["alpha"], v["beta"], M) if v["cond_loss"] == "tversky"
                      else soft_dice(pt_cond, T, M))
                lam_c = v["lambda_c"] * (min(1.0, self.epoch / v["warmup_epochs"]) if v["warmup_epochs"] else 1.0)
                loss = loss + lam_c * (masked_bce_logits(t, T, M) + cl)
            else:  # no conditional term: supervise the marginal tumor probability only
                loss = loss + F.binary_cross_entropy(pt.clamp(1e-6, 1 - 1e-6), T)
                if not v["marginal_tumor"]:
                    loss = loss + soft_dice(pt, T)
            return loss
        raise ValueError(self.head)

    def forward(self, outs, y):
        """outs: list of logits [full, ds1, ds2, ...] (deep supervision)."""
        ws = [1.0 / (2 ** i) for i in range(len(outs))]
        s = sum(ws)
        total = 0.0
        for wgt, o in zip(ws, outs):
            yy = y if o.shape[2:] == y.shape[2:] else F.interpolate(
                y.float(), size=o.shape[2:], mode="nearest").long()
            total = total + (wgt / s) * self.single(o.float(), yy)
        return total


# Named experimental configurations (see manuscript Table VI)
VARIANTS = {
    "A0_softmax":        dict(model="resunet", head="softmax3", variant=None),
    "A1_regions":        dict(model="resunet", head="regions", variant=None),
    "A2_gated_marginal": dict(model="resunet", head="gated",
                              variant=dict(cond=False, marginal_tumor=True)),
    "PGSeg":             dict(model="resunet", head="gated", variant=dict()),
    "A4_cond_dice":      dict(model="resunet", head="gated", variant=dict(cond_loss="dice")),
    "A5_no_marginal":    dict(model="resunet", head="gated", variant=dict(marginal_tumor=False)),
    # Post-hoc refinement (declared 11 Dec 2026 21:30 WIB, after the PGSeg test result was known; selected on
    # the validation set only): rebalance the conditional tumor term against the pancreas term.
    "PGSeg_lc05":        dict(model="resunet", head="gated", variant=dict(lambda_c=0.5)),
    "PGSeg_warmup":      dict(model="resunet", head="gated", variant=dict(warmup_epochs=50)),
    "unet3d":            dict(model="unet3d", head="softmax3", variant=None),
    "vnet":              dict(model="vnet", head="softmax3", variant=None),
    "attention_unet":    dict(model="attention_unet", head="softmax3", variant=None),
}
