# Predict the held-out test set (original voxel grid) and evaluate; only finished runs are evaluated.
done = []
for exp in EXPS:
    info = json.load(open(f'{RUNS}/{exp}/run_info.json'))
    print(exp, {k: info.get(k) for k in ('finished', 'train_hours', 'best_val_mean_dice', 'params')})
    if info.get('finished'): done.append(exp)
procs = [subprocess.Popen(['bash', '-c', f'python scripts/predict.py --exp {exp} --splits {SPL} 2>&1 | tail -2'],
                          env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))) for g, exp in enumerate(done)]
print('predict return codes', [p.wait() for p in procs], flush=True)
for exp in done:
    sh(f'python scripts/evaluate.py --pred {RUNS}/{exp}/pred_test --name {exp} --msd {MSD} --splits {SPL} --out /kaggle/working/results/metrics 2>&1 | tail -4')
sh('du -sh /kaggle/working/runs/*; ls /kaggle/working/results/metrics')
shutil.rmtree('/kaggle/working/pancseg_code')
