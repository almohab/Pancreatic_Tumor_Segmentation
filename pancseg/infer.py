import numpy as np
import torch

from .models import probabilities, split_outputs


@torch.no_grad()
def predict_volume(model, image, head, patch, overlap=0.5, device="cuda", amp=True, tta=False):
    """Sliding-window prediction on a preprocessed volume (1, X, Y, Z).
    Returns class probabilities (3, X, Y, Z) as float32 numpy, and, with tta,
    the voxel-wise standard deviation of P(tumor) over the TTA members
    (in-plane flips), used as an uncertainty map."""
    from monai.inferers import sliding_window_inference
    model.eval()
    x = torch.as_tensor(np.asarray(image, dtype=np.float32))[None].to(device)

    def net(inp):
        out = split_outputs(model(inp))[0]
        return probabilities(out.float(), head)

    def run(inp):
        with torch.autocast(device_type="cuda", enabled=amp and device != "cpu"):
            return sliding_window_inference(inp, roi_size=patch, sw_batch_size=2, predictor=net,
                                            overlap=overlap, mode="gaussian")

    flips = [()] + ([(2,), (3,), (2, 3)] if tta else [])
    preds = []
    for f in flips:
        xi = torch.flip(x, f) if f else x
        p = run(xi)
        preds.append(torch.flip(p, f) if f else p)
    P = torch.stack(preds)
    mean = P.mean(0)[0].float().cpu().numpy()
    unc = P[:, 0, 2].std(0).float().cpu().numpy() if tta else None
    return mean, unc
