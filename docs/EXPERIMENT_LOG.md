# Experiment log (Kaggle, account hadialmohab, all notebooks private)

## Environment (Kaggle, Dec 2026)
Python 3.13, numpy 2.1.3, scipy 1.16.3, pandas 2.3.3, torch 2.11.0 (+cu130 on GPU), MONAI 1.5.2, nibabel 5.4.2,
nnunetv2 2.8.1. GPU: 2 x Tesla T4 (15 GB); 4 vCPU; 31 GB RAM.
(MONAI 1.4.0 was abandoned: it pins numpy<2 and broke the Py3.13/numpy-2 image.)

## pancseg-01-data (CPU, V3, 6634 s)
* MSD Task07 streamed from the official AWS mirror: 281 imagesTr, 281 labelsTr, 139 imagesTs, 12 GB, 0 '._' files.
* Inspection: no unreadable files, no label/image shape mismatch, all finite; labels {0,1,2}; every labelled case has tumor;
  2 cases with >1 tumor component. 3 groups of bit-identical images: (228,007), (290,291), (032,027).
* In-plane 512x512 for all; z 37-751 slices (median 93); spacing xy median 0.803 mm (0.605-0.977), z median 2.5 mm (0.7-7.5).
* Whole-pancreas volume median 86.3 mL (IQR 63.8-116.8); tumor median 5.78 mL (IQR 2.78-10.27), eq. diameter median 22.3 mm;
  tumors <20 mm: 110, 20-40 mm: 155, >=40 mm: 16. Class fractions: bg 99.782 %, pancreas 0.190 %, tumor 0.028 %.
* Split (seed 2025, tumor-volume tertiles): train 197 / val 27 / test 57.
  Leakage guard: pancreas_291 (test) duplicates pancreas_290 (train) -> dropped from test. Final 197/27/56.
  Other two duplicate pairs are within one subset.
* Preprocessing (train only): target spacing 0.8008 x 0.8008 x 2.5 mm; HU clip [-95, 214]; mean 78.56, sd 71.54
  (1,075,679 sampled pancreas voxels from 197 training cases). prep = 18 GB float16.

## pancseg-02-bench (GPU T4x2, 710 s)
s/iter (batch 2, 160x160x48, AMP): PGSeg 0.527, A0 0.538, unet3d 0.495, attention_unet 0.488, vnet 0.872;
peak GPU mem 4.38/4.69/4.54/3.12/2.63 GB. Loader: 0.77 s/batch (2 workers), 0.44 (4 workers) -> CPU bound.
Two parallel trainings (2 workers each): ~140 s / 250-iteration epoch.
End-to-end smoke (train 2x100 it -> predict 2 test cases on original grid -> evaluate) ran without errors.

## Budget (identical for every model)
150 epochs x 250 iterations = 37,500 iterations, batch 2; validation every 25 epochs; best checkpoint by
mean(val pancreas DSC, val tumor DSC). nnU-Net: same 150 x 250 via nnUNetTrainer_150ep.

## Runs
* pancseg-train-1: PGSeg + A0_softmax (started 14:05 WIB 11 Dec)
* pancseg-train-2: A1_regions + A2_gated_marginal (started ~14:08 WIB)
* pancseg-03-nnunet-prep: CPU (started ~13:58 WIB)
* pancseg-train-3: unet3d + attention_unet (draft ready, MAXH 5.5; waiting for a GPU slot; max 2 concurrent GPU sessions)
* todo: vnet + A4_cond_dice, A5_no_marginal + ?, nnU-Net train, final evaluation/figures notebook
* GPU quota at 14:30 WIB: 8.64 h used of 30 h; refresh 2026-12-12 00:00 UTC (07:00 WIB).

## Update 11 Dec ~15:20 WIB
* pancseg-03-nnunet-prep finished (3600 s): nnunetv2 2.8.1; 224 train+val cases (pancreas_291 excluded before
  fingerprinting; 56 test cases held out); 3d_fullres plan: patch 40x224x224, batch 2, spacing 2.5 x 0.8037 x 0.8037 mm,
  median image 95.5 x 512 x 512; preprocessing 224/224 in 18:43.
* First validation (epoch 25, 27 val cases): A0_softmax val DSC pancreas 0.487 / tumor 0.140; PGSeg 0.341 / 0.124 (early).
* Drafts ready (inputs attached, verified): pancseg-train-3 (unet3d+attention_unet, MAXH 5.5), pancseg-train-4
  (vnet+A4_cond_dice, MAXH 10.3), pancseg-train-5 (A5_no_marginal alone, 4 workers), pancseg-nnunet-train
  (nnUNetTrainer_150ep, save_every 5, compile off, timeout 38500 s; predicts no-TTA [primary] and default TTA).
* Kaggle limit: max 2 concurrent GPU batch sessions.

## Schedule optimisation (11 Dec 14:50 WIB, user request: earliest finish, no protocol change)
Constraints: 2 concurrent GPU sessions (T4x2), 30 h/week GPU quota, refresh 00:00 UTC (07:00 WIB), 12 h/session.
* A5_no_marginal moved onto GPU 1 of the nnU-Net session (pancseg-nnunet-train now = nnU-Net on GPU 0 + A5 on GPU 1,
  2 loader workers like every other own model; then PG-Seg flip-TTA inference on GPU 1). Removes two half-idle sessions.
  nnunetv2 installed before any training starts; nnU-Net timeout 37000 s; save_every 5 (resumable).
* pancseg-train-5 (A5 alone) kept only as fallback.
* Tonight: pair 3 as soon as a slot frees; cap lifted if live quota allows a single uninterrupted run.
* 07:00 WIB Sat: pancseg-train-4 (vnet+A4) + pancseg-nnunet-train (nnU-Net+A5+TTA).
* Then CPU-only final notebook (compare, complexity, figures).
No change to any model's budget, data, split, augmentation, optimiser, checkpoint rule or evaluation.

## Check 11 Dec 15:15 WIB
* train-1: A0 ep 44 (130 s/ep), PGSeg ep 42 (140 s/ep). train-2: A1 ep 44 (128 s/ep), A2 ep 43 (132 s/ep).
* Val at ep 25 (P/T): A0 0.487/0.140, PGSeg 0.341/0.124, A1 0.424/0.168, A2 0.533/0.268 (early, high LR).
* Projected end of training: A0/A1/A2 ~19:35-19:45 WIB, PGSeg ~20:00 WIB; + test prediction/eval ~15 min.

## 11 Dec ~20:20 WIB: pairs 1 and 2 finished (TEST SET, n = 56; mean DSC printed by evaluate.py)
| model | train (session) | val P/T at ep150 | TEST tumor DSC | TEST pancreas DSC |
| PGSeg | 23221 s session | 0.762 / 0.416 | 0.390 | 0.756 |
| A0_softmax | same | 0.787 / 0.428 | 0.427 | 0.809 |
| A1_regions | 21944 s session | 0.774 / 0.406 | 0.422 | 0.781 |
| A2_gated_marginal | same | 0.777 / 0.423 | 0.431 | 0.781 |
Val curves: PGSeg converges more slowly (val P 0.443 at ep 50 vs 0.658 A0). No implementation bug found in the
loss/inference (A2 uses the same gated head and inference and reaches 0.431). Under the fixed 37,500-iteration
budget the proposed conditional loss does NOT improve over the baselines. To be reported honestly.
* Quota 20:17 WIB: 21.18 h used (refresh 00:00 UTC). pancseg-train-3 launched ~20:22 WIB uncapped (MAXH 10.3).
* pancseg-train-1 output attached to pancseg-nnunet-train (PG-Seg TTA run). Inputs: 01-data, 03-nnunet-prep, train-1.

## PRE-REGISTRATION of the post-hoc PG-Seg refinement (written 11 Dec 2026 ~21:35 WIB, BEFORE any training of these variants)
Context: the original, pre-specified PG-Seg underperformed A0/A1/A2 on the test set (see above). This refinement is
therefore post hoc and will be labelled as such in the paper; the original PG-Seg result stays in every table.
Diagnosis (from training/validation logs only): the tumor terms (marginal Dice + conditional BCE+Tversky) carry ~2x the
weight of the pancreas term, and PG-Seg's pancreas validation Dice lags (0.443 vs 0.658 for A0 at epoch 50).
Variants (exactly two, nothing else will be tried):
  * PGSeg_lc05:   lambda_c = 0.5 (conditional term halved), everything else identical to PGSeg.
  * PGSeg_warmup: lambda_c ramps linearly 0 -> 1 over epochs 0-50, then 1 (curriculum: pancreas first).
Identical protocol to every other model: 150 x 250 iterations, batch 2, same split, augmentation, optimiser, LR schedule,
AMP, validation every 25 epochs, best checkpoint by mean(val pancreas DSC, val tumor DSC).
Selection rule: the variant with the higher best-checkpoint mean validation DSC (27 validation cases) is the refined
method "PG-Seg+". Only PG-Seg+ is reported as the refined method in the main comparison; the other variant's test
metrics are also computed and reported in the supplementary ablation table (no hiding).
Code change: losses.py (warmup_epochs option, set_epoch) + train.py (calls loss_fn.set_epoch(ep)); verified that
loss values of PGSeg, A2, A4, A5 are bit-identical before/after the change.
SHA-256 after change: losses.py 83dc63b7ba18245a2524da3f7b9a07a8e1560913438e9f8923565853474de88d,
train.py bb502a7770a0e7ed12a4382247d0bf151de2deda62c2e1ad1fab66f72b2021cb.
* pancseg-train-6 drafted and verified (PGSeg_lc05 + PGSeg_warmup; edit cell with exact-match anchors + SHA-256 check;
  MAXH 10.3; input 01-data). Launch when a GPU slot frees after the 07:00 WIB reset (order: nnU-Net+A5 ~05:00,
  train-4 at 07:00, train-6 at the first free slot ~15:30 Sat). Expected makespan ~22:00 WIB Sat; quota after reset
  ~8.5 (nnU-Net rest) + 9.6 (train-4) + 6.5 (train-6) = ~24.6 h of 30 h.

## 12 Dec 02:40 WIB: pair 3 finished (20360 s session, uncapped, finished in one run)
| model | val P/T at ep150 | TEST tumor DSC | TEST pancreas DSC |
| unet3d | 0.784 / 0.366 | 0.433 | 0.798 |
| attention_unet | 0.721 / 0.305 | 0.318 | 0.725 |
epoch time in pair: unet3d 115 s, attention_unet 108 s.
Quota 19:39 UTC: 26.84 h used, 3.16 h left; nnU-Net+A5 launch scheduled 04:20 WIB (2.67 h before reset, 0.5 h margin);
train-4 at 07:02 WIB; train-6 at first free slot.
Interim test ranking (tumor DSC): unet3d 0.433, A2 0.431, A0 0.427, A1 0.422, PGSeg 0.390, attention_unet 0.318.

## 12 Dec 04:20-05:15 WIB: nnU-Net + A5 session
* V1 launched 04:20 WIB: nnU-Net crashed at start (KeyError 'args'): nnU-Net 2.8.1 rebuilds the trainer from
  inspect.signature(self.__init__) + locals(); my subclass used *args/**kwargs. The error was hidden by my grep filter.
  A5 was unaffected. V1 stopped after ~20 min (A5 epoch 7 lost; ~0.35 GPU-h).
* Fix: nnUNetTrainer_150ep now has the exact base signature (plans, configuration, fold, dataset_json, device) like
  nnU-Net's own nnUNetTrainer_Xepochs variants; still only num_epochs=150 and save_every=5 differ. Full nnU-Net stdout
  is now tee'd to nnunet_train_stdout.log, pipefail on.
* V2 launched ~04:44 WIB (quota 2.81 h left, 2.31 h to reset -> 0.50 h margin). nnU-Net started 21:48 UTC with our
  split (197 train / 27 val). A5 on GPU1 at ~151 s/epoch (CPU shared with nnU-Net DA). nnU-Net epoch lines are
  block-buffered through the pipe, so they appear in the Kaggle log only in bursts.

## 12 Dec 07:00-07:25 WIB
* Quota refreshed (0.00 h used at 00:05 UTC; next refresh 19 Dec 00:00 UTC).
* nnU-Net (V2): epoch time ~232 s with A5 sharing the CPUs; pseudo-Dice at epoch 12: [0.557, 0.336];
  150 epochs ~9.7 h from 21:48 UTC -> training ends ~07:30 UTC (14:30 WIB), inside the 37000 s timeout (0.6 h margin);
  session incl. predictions ~15:30 WIB.
* A5: epoch 52 at 00:05 UTC, ~148 s/epoch; val ep25 0.417/0.143, ep50 0.608/0.238 (P/T).
* pancseg-train-4 (vnet + A4_cond_dice) queued 00:03 UTC, running from ~00:12 UTC; vnet 194 s/epoch, A4 136 s/epoch
  -> vnet ends ~08:40 UTC (15:40 WIB), session ~16:00 WIB.
* pancseg-train-6 (pre-registered PGSeg_lc05 + PGSeg_warmup) goes in the first freed slot (~15:30 WIB).

## 12 Dec 15:15-17:20 WIB
* nnU-Net (V2): all 150 epochs completed (last epoch started 07:45 UTC; ~232 s/epoch), checkpoint_final present.
  The 37000 s timeout cut nnU-Net's own optional final-validation export (not used). TEST (no TTA, 13.5 s/case):
  tumor DSC 0.497, pancreas DSC 0.836. The supplementary TTA prediction did not finish before Kaggle's 12 h hard
  limit (session stopped at 43212 s, exit 137); Kaggle still saved the output (nnUNet_results, runs/nnUNet,
  runs/A5_no_marginal, runs/PGSeg/pred_test_tta, results/metrics/nnUNet_*). nnUNet_tta is incomplete -> NOT reported.
  A5 and PG-Seg-TTA were predicted on GPU1 but not evaluated in-session (EVAL cell never ran) -> evaluated in the
  final CPU notebook. A5 val P/T at ep150: 0.784 / 0.377.
* pancseg-train-4 finished (32934 s): vnet TEST tumor 0.288 / pancreas 0.714 (val ep150 0.695/0.267);
  A4_cond_dice TEST tumor 0.419 / pancreas 0.773 (val ep150 0.772/0.390).
* pancseg-train-6 (PGSeg_lc05 + PGSeg_warmup) launched 09:25 UTC (16:25 WIB), expected ~23:00 WIB.
* pancseg-final-eval (CPU) drafted; inputs 01-data, train-1..4, nnunet-train attached; only complete prediction
  sets (56/56 cases) are evaluated. A preliminary run on the 10 finished models was started to validate the pipeline;
  it is re-run after train-6 with that output attached.
* Preliminary final-eval (session 381701991, 771 s, CPU) ran end to end. TEST means (n=56):
  nnUNet 0.497/0.836 (tumor/pancreas DSC; median HD95 12.5/7.9 mm) | unet3d 0.433/0.798 | A2 0.431/0.781 |
  PGSeg_tta 0.429/0.774 | A0 0.427/0.809 | A1 0.422/0.781 | A4 0.419/0.773 | A5 0.402/0.776 | PGSeg 0.390/0.756 |
  attention_unet 0.318/0.725 | vnet 0.288/0.714. Gated models have large median tumor HD95 (68-99 mm): distant
  false-positive components (no connected-component post-processing is applied to any model).
* Results transfer: the container cannot reach kaggle.com or storage.googleapis.com; text tables are read from the
  Kaggle log (final notebook prints every table); figures need pancseg_results.zip downloaded via Chrome (asked user).

## 12 Dec 17:40 WIB: public code repository
* https://github.com/almohab/Pancreatic_Tumor_Segmentation (public, MIT for code; MSD data not included).
  5 commits: code as executed in pancseg-01-data -> leakage guard -> pre-registered PG-Seg refinement ->
  nnU-Net trainer signature fix -> executed Kaggle notebooks (all 10 rebuilt from cells/, every cell verified
  against the executed Kaggle versions by SHA-256), this log, README. Local clone: /home/claude/repo.
* To do after the final evaluation: add results/ (tables, figures, per-case metrics), update README results,
  and cite the repository URL in the manuscript (Data and code availability).
* 17:47 WIB: user approved downloading pancseg_results.zip from pancseg-final-eval into Downloads; read-only access
  to C:\Users\hadia\Downloads granted for this session (stage the zip from there).

## 12 Dec 23:10 WIB: pre-registered refinement finished (pancseg-train-6, 22,075 s)
* In-session code edit verified: losses.py 83dc63b7..., train.py bb502a77... (as pre-registered).
* PGSeg_lc05: val ep150 0.763/0.400 (P/T); best_val_mean_dice 0.5813; TEST tumor 0.377, pancreas 0.759.
* PGSeg_warmup: val ep150 0.773/0.435; best_val_mean_dice 0.6037; TEST tumor 0.395, pancreas 0.773.
* Selection rule (validation only): PGSeg_warmup (0.6037 > 0.5813) = PG-Seg+. It improves on the pre-specified
  PG-Seg (0.390/0.756) but remains below A0 (0.427/0.809), A2 (0.431/0.781), unet3d (0.433/0.798) and nnU-Net
  (0.497/0.836) on the test set. Reported as such.
* pancseg-final-eval version 2 launched with all 7 inputs.

## 13 Dec: final evaluation complete (pancseg-final-eval version 3, session 381854297, 629.5 s, CPU)
* Version 2 failed in complexity.py (KeyError 'PGSeg_lc05': the scripts are loaded from the 01-data code,
  which predates the refinement). Version 3 inserts the same hash-checked refinement edit as cell 2; no
  evaluation code changed. 13 complete prediction sets evaluated (nnUNet_tta incomplete: 12 h limit -> excluded).
* pancreas_291 (exact duplicate of training case 290) excluded from test -> n = 56.
* TEST means (tumor DSC / pancreas DSC, %): nnUNet 49.7/83.6 | unet3d 43.3/79.8 | A2 43.1/78.1 | PGSeg_tta 42.9/77.4
  | A0 42.7/80.9 | A1 42.2/78.1 | A4 41.9/77.3 | A5 40.2/77.6 | PG-Seg+ (PGSeg_warmup) 39.5/77.3 | PGSeg 39.0/75.6
  | PGSeg_lc05 37.7/75.9 | attention_unet 31.8/72.5 | vnet 28.8/71.4.
* PG-Seg+ vs nnU-Net: tumor DSC -0.102 (Holm p 6.4e-4), pancreas DSC -0.063 (Holm p 1.2e-6). vs unet3d / A0 /
  A1 / A2 / A4 / A5 / PGSeg: tumor DSC n.s. (Holm p >= 0.2). Pancreas DSC: lower than A0, A1, unet3d; higher than
  PGSeg, vnet, attention_unet (Holm p < 0.05).
* Results downloaded (pancseg_results.zip, 1,843,528 bytes, user-approved) and committed to results/ in the repo.
