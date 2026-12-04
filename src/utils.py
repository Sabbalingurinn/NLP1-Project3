import json
import platform
import random
import resource
import subprocess
import sys
from pathlib import Path
import numpy as np
import torch
import yaml

def config(path):
    path = Path(path)
    child = yaml.safe_load(path.read_text())
    base = child.pop("base", None)
    return (config(path.parent / base) if base else {}) | child

def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, default=str) + "\n")

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def synchronize(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()

def resource_info(device):
    info = {"platform": platform.platform(), "torch": torch.__version__, "python": platform.python_version(),
            "device": device, "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss *
            (1 if sys.platform == "darwin" else 1024)}
    if device == "cuda":
        info.update(gpu=torch.cuda.get_device_name(), cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated())
    if device == "mps":
        info.update(mps_current_allocated_bytes=torch.mps.current_allocated_memory(),
                    mps_driver_allocated_bytes=torch.mps.driver_allocated_memory())
        try:
            info["chip"] = subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"], text=True).strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return info
