"""Download and extract MSD Task07_Pancreas (official AWS mirror used by MONAI).

    python scripts/00_download_msd.py --out data

The archive is about 11.4 GB. The download resumes if interrupted.
Source: Medical Segmentation Decathlon (http://medicaldecathlon.com/),
CC-BY-SA 4.0 licence.
"""
import argparse
import hashlib
import tarfile
import urllib.request
from pathlib import Path

URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task07_Pancreas.tar"


def download(url, dst, chunk=1 << 22):
    dst = Path(dst)
    done = dst.stat().st_size if dst.exists() else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
    with urllib.request.urlopen(req, timeout=60) as r:
        total = int(r.headers.get("Content-Length", 0)) + done
        mode = "ab" if r.status == 206 else "wb"
        if mode == "wb":
            done = 0
        with open(dst, mode) as f:
            while True:
                b = r.read(chunk)
                if not b:
                    break
                f.write(b)
                done += len(b)
                print(f"\r{done / 1e9:.2f} / {total / 1e9:.2f} GB", end="", flush=True)
    print()
    return dst


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def stream_extract(url, out):
    """Extract while downloading (no 11.4 GB tar on disk; for Kaggle's 20 GB limit).
    Skips macOS '._*' resource-fork files."""
    with urllib.request.urlopen(url, timeout=120) as r, tarfile.open(fileobj=r, mode="r|") as t:
        for m in t:
            if Path(m.name).name.startswith("._"):
                continue
            t.extract(m, out, filter="data") if hasattr(tarfile, "data_filter") else t.extract(m, out)
            print(m.name, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--stream", action="store_true", help="extract on the fly, keep no tar")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tar = out / "Task07_Pancreas.tar"
    if a.stream and not (out / "Task07_Pancreas" / "dataset.json").exists():
        stream_extract(URL, out)
    elif not (out / "Task07_Pancreas" / "dataset.json").exists():
        download(URL, tar)
        print("sha256:", sha256(tar), "(record this in the manuscript)")
        with tarfile.open(tar) as t:
            t.extractall(out, filter="data") if hasattr(tarfile, "data_filter") else t.extractall(out)
    print("dataset at", out / "Task07_Pancreas")
