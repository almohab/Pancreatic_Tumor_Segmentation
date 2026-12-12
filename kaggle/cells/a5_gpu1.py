# GPU 1 (in parallel with nnU-Net on GPU 0): A5_no_marginal with the identical protocol as every other model
# (150 x 250 iterations, 2 loader workers), then its test prediction, then the PG-Seg flip-TTA uncertainty run
# (PG-Seg best checkpoint from the pancseg-train-1 output; inference only).
EPOCHS = 150; ITERS = 250; MAXH = 10.3
for prev in glob.glob('/kaggle/input/**/runs/A5_no_marginal/last.pt', recursive=True):   # resume support
    if not os.path.exists(f'{RUNS}/A5_no_marginal/last.pt'):
        shutil.copytree(os.path.dirname(prev), f'{RUNS}/A5_no_marginal', dirs_exist_ok=True); print('resuming A5 from', prev)
pg = glob.glob('/kaggle/input/**/runs/PGSeg/best.pt', recursive=True); print('PGSeg checkpoint for TTA:', pg)
if pg:
    os.makedirs(f'{RUNS}/PGSeg', exist_ok=True)
    for f in ('best.pt', 'run_info.json'): shutil.copy(os.path.join(os.path.dirname(pg[0]), f), f'{RUNS}/PGSeg/{f}')
chain = (f'set -o pipefail; python scripts/train.py --exp A5_no_marginal --splits {SPL} --epochs {EPOCHS} --iters {ITERS} '
         f'--workers 2 --max_hours {MAXH} --resume 2>&1 | sed -u "s/^/[A5_no_marginal] /"; '
         f'python scripts/predict.py --exp A5_no_marginal --splits {SPL} 2>&1 | tail -2; '
         + (f'python scripts/predict.py --exp PGSeg --splits {SPL} --tta 2>&1 | tail -2' if pg else 'true'))
pA5 = subprocess.Popen(['bash', '-c', chain], env=dict(os.environ, CUDA_VISIBLE_DEVICES='1'))
