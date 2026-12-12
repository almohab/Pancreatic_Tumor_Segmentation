"""Networks. Baselines use MONAI reference implementations; the proposed
method and its ablations share one residual U-Net backbone (DynUNet) so that
only the output parameterisation and the loss differ between them."""
import torch
import torch.nn as nn

# Output heads:
#   "softmax3": 3 logits (bg, pancreas, tumor), softmax           (baselines, A0)
#   "regions" : 2 logits (whole pancreas W, tumor T), independent sigmoids (A1)
#   "gated"   : 2 logits (w, t); P(W)=s(w), P(T)=s(w)*s(t)   (proposed, A2-A5)
HEADS = {"softmax3": 3, "regions": 2, "gated": 2}


def resunet(out_ch, deep_supervision=True, filters=(32, 64, 128, 256, 320, 320), res_block=True):
    """Residual U-Net for anisotropic CT (x, y in-plane; z through-plane).
    The first two levels down-sample in-plane only, as nnU-Net does for
    data with 0.8 x 0.8 x 2.5 mm spacing."""
    from monai.networks.nets import DynUNet
    kernels = [[3, 3, 1], [3, 3, 1], [3, 3, 3], [3, 3, 3], [3, 3, 3], [3, 3, 3]]
    strides = [[1, 1, 1], [2, 2, 1], [2, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 1]]
    return DynUNet(spatial_dims=3, in_channels=1, out_channels=out_ch, kernel_size=kernels,
                   strides=strides, upsample_kernel_size=strides[1:], filters=list(filters),
                   norm_name="instance", act_name=("leakyrelu", {"negative_slope": 0.01}),
                   deep_supervision=deep_supervision, deep_supr_num=3, res_block=res_block)


def build_model(name, head="softmax3"):
    out_ch = HEADS[head]
    if name == "unet3d":
        # plain 3D U-Net (Cicek et al.): two conv-IN-LReLU per level, full-resolution
        # first level, no residual blocks, no deep supervision; same grid as the backbone
        return resunet(out_ch, deep_supervision=False, res_block=False)
    if name == "vnet":
        from monai.networks.nets import VNet
        return VNet(spatial_dims=3, in_channels=1, out_channels=out_ch, dropout_prob_down=0.0,
                    dropout_prob_up=(0.0, 0.0))
    if name == "attention_unet":
        from monai.networks.nets import AttentionUnet
        return AttentionUnet(spatial_dims=3, in_channels=1, out_channels=out_ch,
                             channels=(32, 64, 128, 256, 320), strides=(2, 2, 2, 2))
    if name == "resunet":
        return resunet(out_ch)
    raise ValueError(name)


def split_outputs(out):
    """DynUNet with deep supervision returns (B, 1+k, C, ...) in training mode.
    Returns a list [full_res, ds1, ds2, ...] of logits."""
    if isinstance(out, (list, tuple)):
        return list(out)
    if out.dim() == 6:
        return [out[:, i] for i in range(out.shape[1])]
    return [out]


def probabilities(logits, head):
    """Convert logits to per-voxel probabilities of the three classes
    (bg, pancreas-without-tumor, tumor) for any head, shape (B, 3, ...).
    For 'regions' T is not contained in W, so we report P(T) and W\\T clipped."""
    if head == "softmax3":
        return torch.softmax(logits, 1)
    if head == "regions":
        pw, pt = torch.sigmoid(logits[:, :1]), torch.sigmoid(logits[:, 1:2])
        p_tumor = pt
        p_panc = torch.clamp(pw - pt, min=0)
        return torch.cat([1 - torch.maximum(pw, pt), p_panc, p_tumor], 1)
    if head == "gated":
        pw = torch.sigmoid(logits[:, :1])
        pt = pw * torch.sigmoid(logits[:, 1:2])          # containment by construction
        return torch.cat([1 - pw, pw - pt, pt], 1)
    raise ValueError(head)


def labels_from_probs(prob, head):
    """Hard label map {0,1,2} from probabilities (B, 3, ...).
    softmax: argmax. regions/gated: W = P(W)>0.5, T = P(T)>0.5 (for 'gated'
    P(T)>0.5 implies P(W)>0.5, so T is inside W)."""
    if head == "softmax3":
        return prob.argmax(1)
    p_w = prob[:, 1] + prob[:, 2] if head == "gated" else 1 - prob[:, 0]
    lab = (p_w > 0.5).long()
    lab[prob[:, 2] > 0.5] = 2
    return lab


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
