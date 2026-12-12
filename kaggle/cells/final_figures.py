# Figures (400 dpi): dataset, training curves, per-patient box plots, overlays, error analysis.
prop = PGPLUS or 'PGSeg'
cmp = [m for m in ['nnUNet', 'PGSeg' if PGPLUS else None, 'unet3d', 'A0_softmax', 'vnet', 'attention_unet'] if m in have]
sh(f'python scripts/make_figures.py --per_case {IN}/results/dataset/per_case.csv --metrics {M} --proposed {prop} '
   f'--compare {" ".join(cmp)} --out {R}/figures 2>&1 | tail -3')
sh(f'ls -la {R}/figures {R}/tables_PGSeg; du -sh {R}')
shutil.rmtree('/kaggle/working/pancseg_code', ignore_errors=True)
