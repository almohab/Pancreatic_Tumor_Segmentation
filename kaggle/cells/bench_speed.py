# 1) per-model GPU speed and memory, loader speed
sh(f'python scripts/benchmark.py --splits {SPL} --iters 30 --out /kaggle/working/results/benchmark.json')
