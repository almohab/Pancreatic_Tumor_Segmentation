# nnU-Net v2 3d_fullres baseline (fold 0 = our train/val split). Same iteration budget as all other models:
# 150 epochs x 250 iterations, batch 2 (nnU-Net's own plan: patch 40x224x224). Only change vs nnUNetTrainer:
# num_epochs=150 and save_every=5 (more frequent resumable checkpoints). torch.compile off for robustness.
sh('pip install -q nnunetv2==2.8.1 2>&1 | grep -v "requires\\|incompatible\\|resolver" | tail -2')
NN = glob.glob('/kaggle/input/**/nnUNet_preprocessed/Dataset007_Pancreas', recursive=True)[0].rsplit('/nnUNet_preprocessed', 1)[0]
print('nnU-Net input:', NN)
sh(f'mkdir -p /tmp/nnUNet_preprocessed && cp -r {NN}/nnUNet_preprocessed/Dataset007_Pancreas /tmp/nnUNet_preprocessed/ && du -sh /tmp/nnUNet_preprocessed')
os.environ.update(nnUNet_raw=NN + '/nnUNet_raw', nnUNet_preprocessed='/tmp/nnUNet_preprocessed',
                  nnUNet_results='/kaggle/working/nnUNet_results', NNUNET_EPOCHS='150', nnUNet_compile='f',
                  nnUNet_n_proc_DA='4', PANCSEG_SPLITS=SPL, CUDA_VISIBLE_DEVICES='0',
                  PANCSEG_RUNS='/kaggle/working/runs', PYTHONWARNINGS='ignore')
import importlib.util, pathlib
d = pathlib.Path(importlib.util.find_spec('nnunetv2').origin).parent / 'training/nnUNetTrainer/variants/training_length'
(d / 'nnUNetTrainer_150ep.py').write_text('import torch\nfrom nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer\n\n\n'
    'class nnUNetTrainer_150ep(nnUNetTrainer):\n    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, device: torch.device = torch.device("cuda")):\n'
    '        super().__init__(plans, configuration, fold, dataset_json, device)\n        self.num_epochs = 150\n        self.save_every = 5\n')
prev = glob.glob('/kaggle/input/**/nnUNet_results/Dataset007_Pancreas', recursive=True)
if prev:
    shutil.copytree(prev[0], '/kaggle/working/nnUNet_results/Dataset007_Pancreas', dirs_exist_ok=True); print('resuming from', prev[0])
r = subprocess.run('set -o pipefail; timeout 37000 python scripts/nnunet_baseline.py train 2>&1 | tee /kaggle/working/nnunet_train_stdout.log | grep --line-buffered -v -E "^\\s*$"', shell=True, executable='/bin/bash')
print('train exit', r.returncode)
