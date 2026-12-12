# Wait for GPU-1 work; evaluate A5 (only if training finished) and the PG-Seg TTA run with the shared evaluator.
print('GPU-1 chain exit', pA5.wait(), flush=True)
info = json.load(open(f'{RUNS}/A5_no_marginal/run_info.json'))
print('A5', {k: info.get(k) for k in ('finished', 'train_hours', 'best_val_mean_dice', 'params')})
if info.get('finished'):
    sh(f'python scripts/evaluate.py --pred {RUNS}/A5_no_marginal/pred_test --name A5_no_marginal --msd {MSD} --splits {SPL} --out /kaggle/working/results/metrics 2>&1 | tail -3')
if os.path.isdir(f'{RUNS}/PGSeg/pred_test_tta'):
    sh(f'python scripts/evaluate.py --pred {RUNS}/PGSeg/pred_test_tta --name PGSeg_tta --msd {MSD} --splits {SPL} --out /kaggle/working/results/metrics 2>&1 | tail -3')
sh('du -sh /kaggle/working/runs/* /kaggle/working/nnUNet_results 2>/dev/null; ls /kaggle/working/results/metrics')
for f in glob.glob(f'{RUNS}/PGSeg/best.pt'): os.remove(f)   # copied input; not needed in this output
shutil.rmtree('/kaggle/working/pancseg_code', ignore_errors=True)
