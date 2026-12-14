from pathlib import Path
import hashlib, urllib.request, numpy as np, psutil, shutil, platform, subprocess, sys, os
from PIL import Image
from time import perf_counter as clock

ROOT = Path(__file__).resolve().parent
cache = ROOT / "local"
cache.mkdir(exist_ok=True)
sha = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"


def digits():
    p = cache / "mnist.npz"
    if not p.exists():
        urllib.request.urlretrieve(
            "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz", p
        )
    if hashlib.sha256(p.read_bytes()).hexdigest() != sha:
        p.unlink()
        raise ValueError("Invalid MNIST checksum. Retry.")
    with np.load(p, allow_pickle=False) as f:
        return tuple(f[k] for k in ("x_train", "y_train", "x_test", "y_test"))


def hardware():
    try:
        g = (
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.free,utilization.gpu",
                    "--format=csv,noheader",
                ],
                creationflags=0x08000000,
                timeout=3,
            )
            .decode()
            .strip()
        )
    except Exception:
        g = "GPU telemetry unavailable"
    import winreg, torch

    with winreg.OpenKey(
        winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
    ) as key:
        cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0]
    return dict(
        cpu=cpu + " / CUDA " + ("ready" if torch.cuda.is_available() else "off"),
        gpu=g,
        free_ram_MB=psutil.virtual_memory().available // 10**6,
        free_disk_MB=shutil.disk_usage(ROOT).free // 10**6,
        python=sys.version.split()[0],
    )


def custom(folder, size, mode):
    xs = []
    ys = []
    bad = 0
    for p in Path(folder).rglob("*"):
        if p.suffix.lower() not in [".jpg", ".png", ".jpeg", ".bmp"]:
            continue
        try:
            with Image.open(p) as im:
                if im.width * im.height > 20000000:
                    raise ValueError()
                xs.append(np.asarray(im.convert(mode).resize((size, size))))
                ys.append(p.parent.name)
        except Exception:
            bad += 1
        if len(xs) >= 10000:
            break
    names, y = np.unique(ys, return_inverse=True)
    if len(xs) < 20 or len(names) > 100:
        raise ValueError("Use 20+ images and at most 100 classes")
    return np.stack(xs), y.flatten(), names.tolist(), bad
