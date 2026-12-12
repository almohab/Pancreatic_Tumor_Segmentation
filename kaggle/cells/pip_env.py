sh('pip install -q monai==1.5.2 nibabel tabulate fvcore 2>&1 | grep -v "requires\\|incompatible\\|resolver" | tail -2')
os.environ.update(PANCSEG_PREP=IN + '/prep', PANCSEG_MSD=IN + '/msd_eval/Task07_Pancreas',
                  PANCSEG_RUNS='/kaggle/working/runs', PANCSEG_RESULTS='/kaggle/working/results', PYTHONWARNINGS='ignore')
MSD = os.environ['PANCSEG_MSD']; RUNS = os.environ['PANCSEG_RUNS']
sh('nvidia-smi --query-gpu=name,memory.total --format=csv || true; nproc; python -c "import numpy, torch, monai; print(numpy.__version__, torch.__version__, monai.__version__)"')
