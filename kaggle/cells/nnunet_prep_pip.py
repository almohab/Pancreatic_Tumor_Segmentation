sh('pip install -q nnunetv2 2>&1 | grep -v "requires\|incompatible\|resolver" | tail -3')
sh('python -c "import numpy, torch, importlib.metadata as m; print(numpy.__version__, torch.__version__, m.version(\'nnunetv2\'))"')
os.environ.update(nnUNet_raw='/tmp/nnUNet_raw', nnUNet_preprocessed='/kaggle/working/nnUNet_preprocessed',
                  nnUNet_results='/kaggle/working/nnUNet_results', PANCSEG_SPLITS=SPL,
                  PANCSEG_MSD='/tmp/msd/Task07_Pancreas', nnUNet_n_proc_DA='4')
