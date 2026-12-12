"""Computational complexity table: parameters, model size, training time,
inference time per volume, peak GPU memory (training and inference).

    python scripts/complexity.py --exps unet3d vnet attention_unet A0_softmax PGSeg
"""
import argparse
import io
import sys
from pathlib import Path

import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pancseg.losses import VARIANTS  # noqa: E402
from pancseg.utils import load_config  # noqa: E402
from pancseg.models import build_model, count_parameters  # noqa: E402
from pancseg.utils import load_json  # noqa: E402


def model_size_mb(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes / 1024 ** 2


def flops_per_patch(model, patch):
    try:
        from fvcore.nn import FlopCountAnalysis
        x = torch.zeros(1, 1, *patch)
        model.eval()
        return FlopCountAnalysis(model, x).unsupported_ops_warnings(False).total() / 1e9
    except Exception:
        return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="+", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="results/tables/complexity")
    a = ap.parse_args()
    cfg = load_config(a.config)
    rows = []
    for e in a.exps:
        spec = VARIANTS[e]
        m = build_model(spec["model"], spec["head"])
        run = Path(cfg["paths"]["runs_dir"]) / e
        r = dict(method=e, params_M=count_parameters(m) / 1e6, size_MB=model_size_mb(m),
                 GFLOPs_per_patch=flops_per_patch(m, cfg["training"]["patch"]))
        if (run / "run_info.json").exists():
            ri = load_json(run / "run_info.json")
            r["train_h"] = ri.get("train_hours")
            r["gpu"] = ri.get("hardware", {}).get("gpu")
        if (run / "log.csv").exists():
            r["train_peak_mem_GB"] = pd.read_csv(run / "log.csv").peak_mem_gb.max()
        if (run / "inference_test.csv").exists():
            inf = pd.read_csv(run / "inference_test.csv")
            r["infer_s_median"] = inf.seconds.median()
            r["infer_s_iqr"] = f"{inf.seconds.quantile(.25):.1f}–{inf.seconds.quantile(.75):.1f}"
            r["infer_peak_mem_GB"] = inf.peak_mem_gb.max()
        rows.append(r)
    df = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out + ".csv", index=False)
    Path(a.out + ".md").write_text(df.to_markdown(index=False, floatfmt=".2f"))
    print(df.to_markdown(index=False, floatfmt=".2f"))


if __name__ == "__main__":
    main()
