"""nnU-Net v2 baseline on exactly the same patient-level split.

    pip install nnunetv2
    python scripts/nnunet_baseline.py prepare     # convert + remove test cases + plan/preprocess
    python scripts/nnunet_baseline.py train       # 3d_fullres, fold 0 = our train/val split (resumable)
    python scripts/nnunet_baseline.py predict     # writes runs/nnUNet/pred_test/<case>.nii.gz
    python scripts/evaluate.py --pred runs/nnUNet/pred_test --name nnUNet

Test cases are moved out of nnUNet_raw/imagesTr BEFORE fingerprinting, so
nnU-Net's intensity normalisation never sees test images. The trainer
a trainer registered by ensure_trainer() with NNUNET_EPOCHS epochs matches the budget
of our own models (nnU-Net's default is 1000 epochs; this is reported as a limitation).
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path.cwd()
os.environ.setdefault("nnUNet_raw", str(ROOT / "data/nnUNet_raw"))
os.environ.setdefault("nnUNet_preprocessed", str(ROOT / "data/nnUNet_preprocessed"))
os.environ.setdefault("nnUNet_results", str(ROOT / "runs/nnUNet_results"))
DS = "Dataset007_Pancreas"
EPOCHS = int(os.environ.get("NNUNET_EPOCHS", "150"))
TRAINER = os.environ.get("NNUNET_TRAINER", f"nnUNetTrainer_{EPOCHS}ep")
MSD = Path(os.environ.get("PANCSEG_MSD", ROOT / "data/Task07_Pancreas"))
SPLITS = json.load(open(os.environ.get("PANCSEG_SPLITS", ROOT / "results/splits.json")))


def ensure_trainer():
    """Register an nnU-Net trainer whose only change is the number of epochs,
    so that nnU-Net gets exactly the same budget as the other models."""
    import nnunetv2
    d = Path(nnunetv2.__file__).parent / "training/nnUNetTrainer/variants/training_length"
    f = d / f"nnUNetTrainer_{EPOCHS}ep.py"
    # nnU-Net >= 2.6 rebuilds the trainer from inspect.signature(__init__) + locals(), so the subclass must
    # repeat the exact base signature (as nnU-Net's own nnUNetTrainer_Xepochs variants do); *args/**kwargs
    # raises KeyError: 'args'. Only num_epochs and save_every differ from nnUNetTrainer.
    f.write_text(
        "import torch\n"
        "from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer\n\n\n"
        f"class nnUNetTrainer_{EPOCHS}ep(nnUNetTrainer):\n"
        "    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,\n"
        "                 device: torch.device = torch.device(\"cuda\")):\n"
        "        super().__init__(plans, configuration, fold, dataset_json, device)\n"
        f"        self.num_epochs = {EPOCHS}\n"
        "        self.save_every = 5\n")


def sh(*cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def prepare():
    raw = Path(os.environ["nnUNet_raw"]) / DS
    if not raw.exists():
        sh("nnUNetv2_convert_MSD_dataset", "-i", str(MSD), "-overwrite_id", "7")
    held = raw / "imagesTs_ourtest"
    held.mkdir(exist_ok=True)
    for cid in SPLITS["test"]:
        for src, dst in ((raw / "imagesTr" / f"{cid}_0000.nii.gz", held / f"{cid}_0000.nii.gz"),
                         (raw / "labelsTr" / f"{cid}.nii.gz", raw / "labelsTs_ourtest" / f"{cid}.nii.gz")):
            dst.parent.mkdir(exist_ok=True)
            if src.exists():
                shutil.move(src, dst)
    # cases in neither train nor val (e.g. duplicates removed from val/test by
    # 02b_resolve_duplicates.py) are moved out so nnU-Net never trains on them
    keep = set(SPLITS["train"]) | set(SPLITS["val"])
    for lab in list((raw / "labelsTr").glob("*.nii.gz")):
        cid = lab.name[:-7]
        if cid not in keep:
            ex = raw / "excluded"
            ex.mkdir(exist_ok=True)
            shutil.move(lab, ex / lab.name)
            img = raw / "imagesTr" / f"{cid}_0000.nii.gz"
            if img.exists():
                shutil.move(img, ex / img.name)
    dj = json.load(open(raw / "dataset.json"))
    dj["numTraining"] = len(list((raw / "labelsTr").glob("*.nii.gz")))
    json.dump(dj, open(raw / "dataset.json", "w"), indent=2)
    assert dj["numTraining"] == len(SPLITS["train"]) + len(SPLITS["val"]), dj["numTraining"]
    sh("nnUNetv2_plan_and_preprocess", "-d", "7", "-c", "3d_fullres", "--verify_dataset_integrity")
    pre = Path(os.environ["nnUNet_preprocessed"]) / DS
    json.dump([dict(train=SPLITS["train"], val=SPLITS["val"])], open(pre / "splits_final.json", "w"), indent=2)


def train():
    ensure_trainer()
    resume = ["--c"] if any(Path(os.environ["nnUNet_results"]).rglob("checkpoint_latest.pth")) else []
    sh("nnUNetv2_train", "7", "3d_fullres", "0", "-tr", TRAINER, *resume)


def predict():
    ensure_trainer()
    raw = Path(os.environ["nnUNet_raw"]) / DS
    out = Path(os.environ.get("PANCSEG_RUNS", ROOT / "runs")) / "nnUNet/pred_test"
    out.mkdir(parents=True, exist_ok=True)
    sh("nnUNetv2_predict", "-i", str(raw / "imagesTs_ourtest"), "-o", str(out), "-d", "7",
       "-c", "3d_fullres", "-f", "0", "-tr", TRAINER, "-chk", "checkpoint_best.pth")


if __name__ == "__main__":
    {"prepare": prepare, "train": train, "predict": predict}[sys.argv[1]]()
