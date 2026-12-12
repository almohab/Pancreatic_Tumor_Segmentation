import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np


def seed_everything(seed: int):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def hardware_info():
    """Hardware/software description recorded with every run."""
    import torch
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    try:
        import monai
        info["monai"] = monai.__version__
    except Exception:
        pass
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(gpu=p.name, gpu_mem_gb=round(p.total_memory / 1024 ** 3, 2),
                    cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 1024 ** 3, 1)
    except Exception:
        pass
    return info


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.elapsed = time.perf_counter() - self.t0


def load_config(path):
    """YAML config with optional path overrides from environment variables
    (PANCSEG_MSD, PANCSEG_PREP, PANCSEG_RUNS, PANCSEG_RESULTS) for Kaggle/Colab."""
    import yaml
    cfg = yaml.safe_load(open(path))
    for env, key in (("PANCSEG_MSD", "msd_root"), ("PANCSEG_PREP", "prep_dir"),
                     ("PANCSEG_RUNS", "runs_dir"), ("PANCSEG_RESULTS", "results_dir")):
        if os.environ.get(env):
            cfg["paths"][key] = os.environ[env]
    return cfg
