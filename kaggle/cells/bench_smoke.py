# 2) realistic throughput: two trainings in parallel (one per T4, 2 loader workers each), with a final validation
os.environ['PANCSEG_RUNS'] = '/kaggle/working/smoke_runs'
logs, procs = {}, []
for gpu, exp in ((0, 'PGSeg'), (1, 'unet3d')):
    logs[exp] = open(f'/kaggle/working/results/smoke_{exp}.log', 'w')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    procs.append(subprocess.Popen(f'python scripts/train.py --exp {exp} --splits {SPL} --epochs 2 --iters 100 --workers 2'.split(),
                                  env=env, stdout=logs[exp], stderr=subprocess.STDOUT))
t0 = time.time(); rc = [p.wait() for p in procs]; print('return codes', rc, f'{time.time()-t0:.0f}s')
for exp in logs: logs[exp].close(); print(exp, open(f'/kaggle/working/results/smoke_{exp}.log').read()[-1500:])
# 3) predict and evaluate two test cases end to end on the original grid
sp2 = json.load(open(SPL)); tiny = dict(sp2, test=sp2['test'][:2]); json.dump(tiny, open('/kaggle/working/tiny_splits.json', 'w'))
sh('python scripts/predict.py --exp PGSeg --splits /kaggle/working/tiny_splits.json --ckpt last.pt')
sh(f'python scripts/evaluate.py --pred /kaggle/working/smoke_runs/PGSeg/pred_test --name smoke_PGSeg --msd {MSD} --splits /kaggle/working/tiny_splits.json --out /kaggle/working/results/smoke_metrics')
sh('cat /kaggle/working/smoke_runs/PGSeg/inference_test.csv; head -c 1500 /kaggle/working/results/smoke_metrics/smoke_PGSeg_per_case.csv')
sh('rm -rf /kaggle/working/smoke_runs/*/last.pt /kaggle/working/smoke_runs/*/best.pt /kaggle/working/pancseg_code')
