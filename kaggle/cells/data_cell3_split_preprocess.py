# Cell 3: patient-level split, preprocessing (training statistics only), evaluation subset, dataset figure
import subprocess, os, json, shutil
def sh(c): print("+", c, flush=True); subprocess.run(c, shell=True, check=True)
os.environ["PANCSEG_MSD"] = "/tmp/msd/Task07_Pancreas"; os.environ["PANCSEG_PREP"] = "/kaggle/working/prep"
sh("python scripts/02_make_splits.py --per_case /kaggle/working/results/dataset/per_case.csv --out /kaggle/working/results/splits.json")
sh("python scripts/03_preprocess.py --config configs/default.yaml --splits /kaggle/working/results/splits.json --per_case /kaggle/working/results/dataset/per_case.csv --workers 4 > /tmp/prep.log 2>&1; tail -3 /tmp/prep.log; cat /kaggle/working/prep/plan.json")
sp = json.load(open("/kaggle/working/results/splits.json"))
src = "/tmp/msd/Task07_Pancreas"; dst = "/kaggle/working/msd_eval/Task07_Pancreas"
os.makedirs(dst + "/labelsTr", exist_ok=True); os.makedirs(dst + "/imagesTr", exist_ok=True)
shutil.copy(src + "/dataset.json", dst)
for f in os.listdir(src + "/labelsTr"):
    if not f.startswith("._"): shutil.copy(f"{src}/labelsTr/{f}", f"{dst}/labelsTr/{f}")
for cid in sp["test"] + sp["val"]:
    shutil.copy(f"{src}/imagesTr/{cid}.nii.gz", f"{dst}/imagesTr/{cid}.nii.gz")
sh("python scripts/make_figures.py --per_case /kaggle/working/results/dataset/per_case.csv --only dataset --out /kaggle/working/results/figures")
sh("du -sh /kaggle/working/prep /kaggle/working/msd_eval /kaggle/working/results; ls /kaggle/working/prep | wc -l")
print(sp["counts"])
