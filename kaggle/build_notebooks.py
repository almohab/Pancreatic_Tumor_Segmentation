"""Rebuild the Kaggle notebooks exactly as they were executed, from the cell sources in kaggle/cells/.

    python kaggle/build_notebooks.py          # writes kaggle/notebooks/*.ipynb and checks every cell's SHA-256

Each notebook is listed with its cells in execution order. The SHA-256 of every cell was taken from the
executed Kaggle version (see MANIFEST below); the build fails if a cell differs by a single byte.
"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
C = lambda name: (HERE / "cells" / name).read_text(encoding="utf-8")
EX = lambda exps: C("train_pair.py").replace("__EXPS__", json.dumps(exps, separators=(",", ":")))
SETUP = C("setup.py") + C("pip_env.py")

GPU = dict(accelerator="nvidiaTeslaT4", isInternetEnabled=True, isGpuEnabled=True)
CPU = dict(accelerator="none", isInternetEnabled=True, isGpuEnabled=False)

NOTEBOOKS = {
    # name: (accelerator, inputs, [cells])
    "pancseg-01-data": (CPU, [], [C("data_cell1_write_code.py"), C("data_cell2_download_inspect.py"),
                                  C("data_cell3_split_preprocess.py")]),
    "pancseg-02-bench": (GPU, ["pancseg-01-data"], [C("setup.py") + C("bench_pip.py"), C("bench_speed.py"),
                                                    C("bench_smoke.py")]),
    "pancseg-03-nnunet-prep": (CPU, ["pancseg-01-data"], [C("setup.py") + C("nnunet_prep_pip.py"),
                                                          C("nnunet_prep_run.py")]),
    "pancseg-train-1": (GPU, ["pancseg-01-data"], [SETUP, EX(["PGSeg", "A0_softmax"]), C("predict_eval.py")]),
    "pancseg-train-2": (GPU, ["pancseg-01-data"], [SETUP, EX(["A1_regions", "A2_gated_marginal"]), C("predict_eval.py")]),
    "pancseg-train-3": (GPU, ["pancseg-01-data"], [SETUP, EX(["unet3d", "attention_unet"]), C("predict_eval.py")]),
    "pancseg-train-4": (GPU, ["pancseg-01-data"], [SETUP, EX(["vnet", "A4_cond_dice"]), C("predict_eval.py")]),
    "pancseg-nnunet-train": (GPU, ["pancseg-01-data", "pancseg-03-nnunet-prep", "pancseg-train-1"],
                             [SETUP + C("nnunet_pip.py"), C("a5_gpu1.py"), C("nnunet_train.py"),
                              C("nnunet_predict.py"), C("a5_eval.py")]),
    "pancseg-train-6": (GPU, ["pancseg-01-data"], [SETUP, C("pgseg_refinement_edit.py"),
                                                   EX(["PGSeg_lc05", "PGSeg_warmup"]), C("predict_eval.py")]),
    "pancseg-final-eval": (CPU, ["pancseg-01-data", "pancseg-train-1", "pancseg-train-2", "pancseg-train-3",
                                 "pancseg-train-4", "pancseg-nnunet-train", "pancseg-train-6"],
                           [SETUP, C("pgseg_refinement_edit.py"), C("final_gather.py"), C("final_tables.py"), C("final_nnunet_complexity.py"),
                            C("final_figures.py"), C("final_dump.py")]),
}

MANIFEST = json.loads((HERE / "MANIFEST.json").read_text())


def main():
    out = HERE / "notebooks"
    out.mkdir(exist_ok=True)
    for name, (acc, inputs, cells) in NOTEBOOKS.items():
        got = [hashlib.sha256(c.encode("utf-8")).hexdigest() for c in cells]
        assert got == MANIFEST[name], f"{name}: cell sources differ from the executed Kaggle version"
        nb = dict(cells=[dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=c) for c in cells],
                  metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                                language_info=dict(name="python"), kaggle=acc, pancseg_inputs=inputs),
                  nbformat=4, nbformat_minor=4)
        (out / f"{name}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"{name}: {len(cells)} cells verified")


if __name__ == "__main__":
    main()
