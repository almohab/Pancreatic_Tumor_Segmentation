# Cell 2: download MSD Task07 (official AWS mirror) to temporary disk and inspect it
import subprocess, os, json
def sh(c): print("+", c, flush=True); subprocess.run(c, shell=True, check=True)
sh("df -h /tmp /kaggle/working | cat; nproc; free -g | head -2")
sh("python scripts/00_download_msd.py --out /tmp/msd --stream > /tmp/download.log 2>&1; tail -3 /tmp/download.log")
sh("ls /tmp/msd/Task07_Pancreas; ls /tmp/msd/Task07_Pancreas/imagesTr | wc -l; ls /tmp/msd/Task07_Pancreas/labelsTr | wc -l; ls /tmp/msd/Task07_Pancreas/imagesTs | wc -l; du -sh /tmp/msd")
sh("python scripts/01_inspect_dataset.py --msd /tmp/msd/Task07_Pancreas --out /kaggle/working/results/dataset > /tmp/inspect.log 2>&1; tail -2 /tmp/inspect.log")
s = json.load(open("/kaggle/working/results/dataset/dataset_summary.json"))
print(json.dumps(s, indent=1, default=str))
