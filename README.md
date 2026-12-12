# PG-Seg: pancreas-gated tumor segmentation on MSD Task07 (pancreas CT)

Code, executed notebooks and experiment records for a controlled comparison of 3D CT segmentation methods
for the pancreas and pancreatic tumors on the Medical Segmentation Decathlon (MSD) Task07 dataset, including
the proposed **pancreas-gated conditional probability** formulation (PG-Seg), its ablations, and four
established baselines (nnU-Net v2, 3D U-Net, V-Net, Attention U-Net).

Everything reported in the accompanying manuscript was produced by the code in this repository, run on
Kaggle (2 x NVIDIA T4, 16 GB each). Every Kaggle notebook is reproduced byte-for-byte in
[`kaggle/`](kaggle/) and checked by SHA-256 against the executed version.

> Status (13 Dec 2026): all experiments are complete; final tables, per-patient metrics and figures are in
> [`results/`](results/).

## Method in one paragraph

The network predicts two logits per voxel: `w` (whole pancreas = labels 1 and 2) and `t` (tumor **given**
pancreas). Probabilities are `P(W) = σ(w)` and `P(T) = σ(w)·σ(t)`, so `P(T) ≤ P(W)` everywhere, i.e. the
tumor is contained in the pancreas by construction. PG-Seg trains `t` with a conditional loss (BCE + Tversky,
α = 0.3, β = 0.7) evaluated only inside the dilated reference pancreas, plus marginal Dice/BCE terms on `P(W)`
and Dice on `P(T)` (`pancseg/losses.py`). All own models share one residual 3D U-Net backbone
(`pancseg/models.py`, MONAI DynUNet), so ablations differ only in the output parameterisation and the loss.

| Name | Head | Loss | Role |
|---|---|---|---|
| `nnUNet` | nnU-Net v2 `3d_fullres` (own plan: patch 40×224×224) | nnU-Net default | baseline |
| `unet3d` | softmax (3 classes) | Dice + CE | plain 3D U-Net (same grid as backbone, no residual blocks) |
| `vnet`, `attention_unet` | softmax (3) | Dice + CE | baselines (MONAI implementations) |
| `A0_softmax` | softmax (3) | Dice + CE | same backbone as PG-Seg |
| `A1_regions` | 2 independent sigmoids (W, T) | Dice + BCE per region | region training without containment |
| `A2_gated_marginal` | gated | marginal terms only | containment without the conditional loss |
| **`PGSeg`** | gated | marginal + conditional (Tversky) | proposed (pre-specified) |
| `A4_cond_dice` | gated | conditional Dice instead of Tversky | ablation |
| `A5_no_marginal` | gated | without the marginal tumor Dice | ablation |
| `PGSeg_lc05`, `PGSeg_warmup` | gated | conditional weight 0.5 / linear warm-up over 50 epochs | **post-hoc**, pre-registered refinement (see below) |

## Protocol (identical for every model)

* **Data:** MSD Task07_Pancreas (281 labelled portal-venous CT volumes, 139 unlabelled), official AWS mirror,
  licence CC-BY-SA 4.0. The data are not redistributed here; `scripts/00_download_msd.py` downloads them.
* **Inspection** (`scripts/01_inspect_dataset.py`): no unreadable files, no image/label mismatch; 3 groups of
  bit-identical image volumes were found: (pancreas_228, 007), (290, 291), (032, 027).
* **Patient-level split** (seed 2025, stratified by tumor-volume tertile): 197 train / 27 validation / 57 test.
  **Leakage guard:** pancreas_291 (test) duplicates pancreas_290 (train) and was removed from the test set
  (`scripts/02b_resolve_duplicates.py`); final 197 / 27 / **56 test patients**. The other duplicate pairs lie
  within one subset. The training set and all preprocessing statistics are unaffected.
* **Preprocessing** (training cases only): body crop, resampling to 0.80 × 0.80 × 2.5 mm, HU clip [−95, 214],
  z-score (mean 78.6, SD 71.5 from 1.08 M training pancreas voxels).
* **Training budget:** 150 epochs × 250 iterations = 37,500 iterations, batch 2, patch 160×160×48, SGD
  (Nesterov, momentum 0.99), poly learning rate from 0.01, AMP, nnU-Net-style augmentation; validation every
  25 epochs; best checkpoint = highest mean (validation pancreas DSC, validation tumor DSC).
  nnU-Net gets the same 150 × 250 iterations (`nnUNetTrainer_150ep`; nnU-Net's default is 1000 epochs).
* **Evaluation** (`scripts/evaluate.py`): on the original voxel grid of the 56 test patients, no
  post-processing, no test-time augmentation for the primary comparison. DSC, IoU, precision, recall,
  specificity, HD95, ASSD per structure; lesion-level detection; tumor-size strata (<20, 20–40, ≥40 mm).
* **Statistics** (`scripts/compare.py`, `pancseg/stats.py`): bootstrap 95 % CIs (10,000 resamples), paired
  Wilcoxon signed-rank tests with Holm correction, rank-biserial effect sizes.

### Pre-registered post-hoc refinement

The pre-specified PG-Seg under-performed several baselines on the test set. Before training anything else,
two refinements and a validation-only selection rule were written down
([`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md), "PRE-REGISTRATION"): `PGSeg_lc05` (conditional weight
halved) and `PGSeg_warmup` (conditional term ramped in over 50 epochs). The variant with the higher
best-checkpoint validation DSC is reported as PG-Seg+, always next to the original PG-Seg, and is labelled as
post hoc. The code change is in its own commit; loss values of all earlier variants are bit-identical before
and after it.

## Results (test set, n = 56 patients)

Mean with bootstrap 95 % CI; paired Wilcoxon signed-rank tests against PG-Seg+, Holm-corrected within each
metric over the eleven comparisons (`results/tables_PGSegPlus/statistical_comparison.md`). No post-processing, no
test-time augmentation. Tumor HD95 is the mean over patients with a non-empty tumor prediction; patients without any predicted tumor are excluded from HD95 (nnU-Net 1, V-Net 3, all other methods 0) and counted as missed in lesion sensitivity.

| Method | Tumor DSC % [95% CI] | Holm p vs PG-Seg+ | Pancreas DSC % [95% CI] | Holm p vs PG-Seg+ | Tumor HD95 mm | Lesion sens. % |
|---|---|---|---|---|---|---|
| nnU-Net (150 epochs) | 49.7 [42.2, 57.1] | <0.001 | 83.6 [81.8, 85.2] | <0.001 | 31.2 | 83.9 |
| 3D U-Net | 43.3 [35.6, 50.9] | 1.000 | 79.8 [77.6, 81.7] | 0.007 | 64.7 | 83.9 |
| A0 softmax (PG-Seg backbone) | 42.7 [35.2, 50.2] | 1.000 | 80.9 [79.0, 82.6] | <0.001 | 66.8 | 80.4 |
| A2 gated, marginal loss only | 43.1 [35.8, 50.3] | 0.205 | 78.1 [75.5, 80.5] | 0.093 | 85.3 | 82.1 |
| A1 independent regions | 42.2 [35.0, 49.4] | 0.720 | 78.1 [75.5, 80.4] | 0.013 | 79.0 | 87.5 |
| A4 conditional Dice | 41.9 [33.8, 50.1] | 0.746 | 77.3 [75.3, 79.2] | 0.576 | 79.2 | 78.6 |
| A5 no marginal tumor term | 40.2 [32.8, 47.4] | 1.000 | 77.6 [75.2, 79.7] | 0.576 | 96.5 | 78.6 |
| **PG-Seg+** (post hoc, `PGSeg_warmup`) | 39.5 [32.6, 46.5] | ref. | 77.3 [75.1, 79.3] | ref. | 88.1 | 82.1 |
| PG-Seg (pre-specified) | 39.0 [31.9, 46.3] | 1.000 | 75.6 [73.3, 77.8] | 0.032 | 99.1 | 82.1 |
| `PGSeg_lc05` (not selected) | 37.7 [30.2, 45.3] | 1.000 | 75.9 [73.3, 78.5] | 0.576 | 94.6 | 80.4 |
| Attention U-Net | 31.8 [25.0, 38.8] | 0.172 | 72.5 [69.7, 75.2] | 0.002 | 74.9 | 71.4 |
| V-Net | 28.8 [21.7, 36.3] | 0.054 | 71.4 [68.0, 74.5] | 0.001 | 59.7 | 62.5 |

Main findings

* **nnU-Net is clearly the best method** under the identical 37,500-iteration budget and is significantly
  better than PG-Seg+ on every metric (Holm p < 0.001 for tumor and pancreas DSC and HD95).
* The middle group (3D U-Net, A0 softmax, A1, A2, A4, A5, PG-Seg+) is **statistically indistinguishable for
  tumor DSC** (all Holm p ≥ 0.2). PG-Seg+ has significantly lower pancreas DSC than A0, A1 and the 3D U-Net and
  significantly higher than V-Net and Attention U-Net.
* The **pre-registered refinement** selected `PGSeg_warmup` on validation (best-checkpoint mean validation DSC
  0.604 vs 0.581). It improves the pre-specified PG-Seg only marginally: tumor DSC 39.5 vs 39.0 (Holm p = 1.0) and
  pancreas DSC 77.3 vs 75.6 (Holm p = 0.032).
* Gated models produce more false-positive tumor components (2.8 per patient for PG-Seg+ vs 0.7 for nnU-Net)
  and therefore large boundary errors; tumor DSC is lowest for tumors < 20 mm for every method
  (`results/tables_PGSegPlus/by_tumor_size.md`).
* PG-Seg with 4-flip test-time augmentation (inference only, `results/metrics/PGSeg_tta_*`) reaches tumor 42.9
  / pancreas 77.4; reported separately because all other methods are evaluated without TTA.

`results/` contents: `metrics/` per-patient metrics and summaries for every method; `tables_PGSegPlus/`,
`tables_PGSeg/`, `tables_vs_nnUNet/` comparison, ablation, tumor-size and statistical tables with each method
as reference; `tables/complexity.*` parameters, FLOPs, training time, inference time and memory;
`pgplus_selection.json`; `splits.json` (de-duplicated patient split); `figures/` as produced by the final
evaluation notebook.

## Repository layout

```
pancseg/            library: data loading, models, losses, metrics, statistics, inference
scripts/            command-line steps 00-03 (data), train, predict, evaluate, compare, complexity, figures,
                    benchmark, nnunet_baseline, 02b_resolve_duplicates
configs/default.yaml
kaggle/             the executed Kaggle notebooks (cells, builder, SHA-256 manifest, rebuilt .ipynb)
docs/               EXPERIMENT_LOG.md: dated record of every run, decision, failure and fix
tests/              unit tests and a synthetic mini-dataset
results/            final tables and figures (added after the final evaluation)
```

## Reproducing

On Kaggle: run the notebooks in [`kaggle/notebooks/`](kaggle/notebooks) in the order given in
[`kaggle/README.md`](kaggle/README.md), attaching each listed input notebook's output.

Locally (one 16 GB GPU):

```bash
pip install -r requirements.txt
python scripts/00_download_msd.py --out data --stream
python scripts/01_inspect_dataset.py --msd data/Task07_Pancreas --out results/dataset
python scripts/02_make_splits.py --per_case results/dataset/per_case.csv --out results/splits_raw.json
python scripts/02b_resolve_duplicates.py --per_case results/dataset/per_case.csv --splits results/splits_raw.json --out results/splits.json
python scripts/03_preprocess.py --config configs/default.yaml --splits results/splits.json --per_case results/dataset/per_case.csv
for E in PGSeg A0_softmax A1_regions A2_gated_marginal A4_cond_dice A5_no_marginal unet3d vnet attention_unet; do
  python scripts/train.py --exp $E --epochs 150 --iters 250 && python scripts/predict.py --exp $E
  python scripts/evaluate.py --pred runs/$E/pred_test --name $E --msd data/Task07_Pancreas
done
NNUNET_EPOCHS=150 python scripts/nnunet_baseline.py prepare && NNUNET_EPOCHS=150 python scripts/nnunet_baseline.py train
python scripts/compare.py && python scripts/make_figures.py
```

Note: preprocessing statistics are computed from the training split, so they are identical whether
`02_make_splits.py` or the de-duplicated split is used (the training set is unchanged by de-duplication).

## Software

Python 3.13, PyTorch 2.11, MONAI 1.5.2, NumPy 2.1.3, SciPy 1.16.3, pandas 2.3.3, nibabel 5.4.2,
nnU-Net v2 2.8.1 (Kaggle image, December 2026). MONAI 1.4.0 was not used: it requires NumPy < 2 and broke
the Python 3.13 image.

## Data licence and attribution

MSD Task07 is distributed under CC-BY-SA 4.0 (Memorial Sloan Kettering Cancer Center). Please cite the MSD
papers when using the data. This repository contains no image data.
