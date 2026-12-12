# Train two models in parallel (one T4 each) with the SAME budget for every model:
# EPOCHS x ITERS iterations, batch 2, patch 160x160x48, SGD+Nesterov, poly LR, AMP; validation every 25 epochs.
EXPS = __EXPS__; EPOCHS = 150; ITERS = 250; MAXH = 10.3
for prev in glob.glob('/kaggle/input/**/runs/*/last.pt', recursive=True):   # resume support
    exp = prev.split('/')[-2]
    if exp in EXPS and not os.path.exists(f'{RUNS}/{exp}/last.pt'):
        shutil.copytree(os.path.dirname(prev), f'{RUNS}/{exp}', dirs_exist_ok=True); print('resuming', exp, 'from', prev)
procs = []
for gpu, exp in enumerate(EXPS):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    cmd = f'set -o pipefail; python scripts/train.py --exp {exp} --splits {SPL} --epochs {EPOCHS} --iters {ITERS} --workers 2 --max_hours {MAXH} --resume 2>&1 | sed -u "s/^/[{exp}] /"'
    procs.append(subprocess.Popen(['bash', '-c', cmd], env=env))
print('train return codes', [p.wait() for p in procs], flush=True)
