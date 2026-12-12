# Executed Kaggle notebooks

The experiments were run as private Kaggle notebooks ("Save & Run All", i.e. non-interactive commits) on the
Kaggle image of December 2026 (Python 3.13). `cells/` holds the source of every cell; `build_notebooks.py`
assembles them into `notebooks/*.ipynb` and checks each cell against `MANIFEST.json`, the SHA-256 of the
cells of the executed Kaggle versions (taken from Kaggle itself). A notebook's output is attached as a
read-only input to the notebooks listed after it.

| Notebook | Hardware | Inputs | What it does | Wall time | Outcome |
|---|---|---|---|---|---|
| `pancseg-01-data` (version 3) | CPU, 4 vCPU | – | writes the code (cell 1 embeds the repository files of the first commit, SHA-256 checked), downloads MSD Task07 from the official mirror, inspects it, makes the split, preprocesses, keeps original-grid val/test images for evaluation, dataset figure | 6,634 s | 281/281/139 files; 18 GB preprocessed |
| `pancseg-02-bench` | 2×T4 | 01 | per-model speed and memory, loader speed, 2-model parallel smoke test, end-to-end predict + evaluate on 2 test cases | 710 s | pipeline verified |
| `pancseg-03-nnunet-prep` | CPU | 01 | nnU-Net v2 conversion; our test cases and the leakage duplicate removed **before** fingerprinting; plan + preprocess `3d_fullres` | 3,600 s | 224 train+val cases |
| `pancseg-train-1` | 2×T4 | 01 | `PGSeg` (GPU 0) and `A0_softmax` (GPU 1), then test prediction and evaluation | 23,221 s | finished |
| `pancseg-train-2` | 2×T4 | 01 | `A1_regions`, `A2_gated_marginal` | 21,944 s | finished |
| `pancseg-train-3` | 2×T4 | 01 | `unet3d`, `attention_unet` | 20,360 s | finished |
| `pancseg-train-4` | 2×T4 | 01 | `vnet`, `A4_cond_dice` | 32,934 s | finished |
| `pancseg-nnunet-train` (version 2) | 2×T4 | 01, 03, train-1 | nnU-Net (GPU 0, 150 epochs) in parallel with `A5_no_marginal` (GPU 1), then PG-Seg 4-flip TTA inference (GPU 1); nnU-Net test prediction without TTA (primary) and with TTA (supplementary) | 43,212 s (stopped at Kaggle's 12 h limit) | nnU-Net and A5 finished; nnU-Net-TTA prediction incomplete and not reported |
| `pancseg-train-6` | 2×T4 | 01 | pre-registered post-hoc refinement `PGSeg_lc05`, `PGSeg_warmup` (cell 2 applies the code change and checks file hashes) | 22,075 s | finished |
| `pancseg-final-eval` (version 3) | CPU | all of the above | applies the refinement edit (so all variants are known to the scripts), gathers per-case metrics, evaluates any complete prediction set without metrics, validation-only selection of PG-Seg+, comparison tables with paired tests, complexity, figures, zip of `results/` | 630 s | produced `results/` in this repository |

Notes

* `pancseg-nnunet-train` version 1 crashed at nnU-Net start-up (`KeyError: 'args'`: nnU-Net 2.8.1 rebuilds the
  trainer from its `__init__` signature, which the first trainer subclass did not repeat). It was stopped after
  20 minutes; version 2 uses the exact signature (as in `scripts/nnunet_baseline.py`). Details in
  `docs/EXPERIMENT_LOG.md`.
* `pancseg-01-data` versions 1 and 2 were cancelled within minutes (an accidental stop, and a MONAI 1.4.0
  install that downgraded NumPy); version 3 is the executed one.
* A notebook `pancseg-train-5` (A5 alone) was drafted but never run; A5 was trained inside
  `pancseg-nnunet-train` instead, with the identical protocol.
* `pancseg-final-eval` version 1 was a preliminary run without train-6 (771 s); version 2 failed in `complexity.py` (`KeyError: 'PGSeg_lc05'`) because the scripts came from the data notebook's code, which predates the refinement; version 3 adds the hash-checked refinement edit cell and is the executed final evaluation.
