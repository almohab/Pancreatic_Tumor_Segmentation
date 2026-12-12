# Gather per-case metrics and run folders from all training outputs (read-only inputs). CPU only.
R = '/kaggle/working/results'; M = R + '/metrics'; RUNSALL = '/kaggle/working/runs_all'
os.makedirs(M, exist_ok=True); os.makedirs(RUNSALL, exist_ok=True)
for f in sorted(glob.glob('/kaggle/input/**/results/metrics/*', recursive=True)):
    if 'smoke' not in os.path.basename(f): shutil.copy(f, M)
dirs = sorted(glob.glob('/kaggle/input/**/runs/*', recursive=True))
for d in [x for x in dirs if os.path.exists(x + '/log.csv')] + [x for x in dirs if not os.path.exists(x + '/log.csv')]:
    n = os.path.basename(d)
    if os.path.isdir(d) and not os.path.exists(f'{RUNSALL}/{n}'): os.symlink(d, f'{RUNSALL}/{n}')
os.environ['PANCSEG_RUNS'] = RUNSALL
NTEST = len(json.load(open(SPL))['test'])
def complete(p): return len([f for f in os.listdir(p) if f.endswith('.nii.gz') and 'uncertainty' not in f]) == NTEST
preds = {}   # name -> prediction folder; only complete sets (all test cases) are evaluated
for n in sorted(os.listdir(RUNSALL)):
    if os.path.isdir(f'{RUNSALL}/{n}/pred_test'): preds[n] = f'{RUNSALL}/{n}/pred_test'
for p in glob.glob('/kaggle/input/**/runs/*/pred_test_tta', recursive=True): preds[p.split('/')[-2] + '_tta'] = p
for name, p in sorted(preds.items()):
    if not complete(p):
        print('SKIPPED (incomplete prediction set):', name, len(os.listdir(p))); continue
    if not os.path.exists(f'{M}/{name}_per_case.csv'):
        sh(f'python scripts/evaluate.py --pred {p} --name {name} --msd {MSD} --splits {SPL} --out {M} 2>&1 | tail -1')
rows = []
for f in sorted(glob.glob(M + '/*_per_case.csv')):
    d = pd.read_csv(f); n = os.path.basename(f)[:-13]
    rows.append(dict(method=n, n=len(d), tumor_dsc=d.tumor_dsc.mean(), pancreas_dsc=d.pancreas_dsc.mean(),
                     tumor_hd95=d.tumor_hd95.median(), pancreas_hd95=d.pancreas_hd95.median()))
summary = pd.DataFrame(rows).sort_values('tumor_dsc', ascending=False); print(summary.to_string(index=False))
summary.to_csv(R + '/summary_means.csv', index=False)
