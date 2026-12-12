# Pre-registered selection of the refined method on the VALIDATION set only, then all tables and paired tests.
val = {}
for e in ('PGSeg_lc05', 'PGSeg_warmup'):
    p = f'{RUNSALL}/{e}/run_info.json'
    if os.path.exists(p): val[e] = json.load(open(p)).get('best_val_mean_dice')
print('validation (best-checkpoint mean of pancreas and tumor DSC):', val)
PGPLUS = max(val, key=val.get) if len(val) == 2 else None
json.dump(dict(validation=val, selected=PGPLUS, rule='higher best-checkpoint mean validation DSC (27 cases)'),
          open(R + '/pgplus_selection.json', 'w'), indent=1)
have = {os.path.basename(f)[:-13] for f in glob.glob(M + '/*_per_case.csv')}
base = [m for m in ['nnUNet', 'unet3d', 'vnet', 'attention_unet', 'A0_softmax'] if m in have]
abl = [m for m in ['A0_softmax', 'A1_regions', 'A2_gated_marginal', 'A4_cond_dice', 'A5_no_marginal',
                   'PGSeg_lc05', 'PGSeg_warmup'] if m in have]
sh(f'python scripts/compare.py --metrics {M} --out {R}/tables_PGSeg --proposed PGSeg --baselines {" ".join(base)} --ablations {" ".join(abl)}')
if PGPLUS:
    abl2 = ['PGSeg'] + [m for m in abl if m != PGPLUS]
    sh(f'python scripts/compare.py --metrics {M} --out {R}/tables_PGSegPlus --proposed {PGPLUS} --baselines {" ".join(base)} --ablations {" ".join(abl2)}')
others = sorted(have - {'nnUNet', 'nnUNet_tta', 'PGSeg_tta'})   # strongest baseline as reference: everyone vs nnU-Net
sh(f'python scripts/compare.py --metrics {M} --out {R}/tables_vs_nnUNet --proposed nnUNet --baselines {" ".join(others)} --ablations {" ".join(others[:1])}')
exps = [e for e in ['PGSeg', 'PGSeg_lc05', 'PGSeg_warmup', 'A0_softmax', 'A1_regions', 'A2_gated_marginal', 'A4_cond_dice',
                    'A5_no_marginal', 'unet3d', 'vnet', 'attention_unet'] if os.path.isdir(f'{RUNSALL}/{e}')]
sh(f'python scripts/complexity.py --exps {" ".join(exps)} --out {R}/tables/complexity')
