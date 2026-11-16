from __future__ import annotations

import os
import platform
import sys
from pathlib import Path

import numpy as np


def percentiles(values_ms) -> dict:
    a = np.asarray(values_ms, dtype=np.float64)
    if a.size == 0:
        return {"n": 0}
    return {
        "n": int(a.size),
        "mean_ms": round(float(a.mean()), 2),
        "p50_ms": round(float(np.percentile(a, 50)), 2),
        "p95_ms": round(float(np.percentile(a, 95)), 2),
        "p99_ms": round(float(np.percentile(a, 99)), 2),
        "max_ms": round(float(a.max()), 2),
    }


def environment() -> dict:
    cpu = platform.processor() or ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    mem_gb = None
    try:
        mem_gb = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (ValueError, OSError):
        pass
    info = {
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "memory_gb": mem_gb,
        "gpu": "none used",
        "os": platform.platform(),
        "python": sys.version.split()[0],
    }
    for mod in ("onnxruntime", "torch", "numpy", "cv2"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            info[mod] = "not installed"
    return info


def load_images(folder: Path | None, limit: int):
    """RGB images from a folder, or synthetic scenes when no folder is given."""
    import cv2

    if folder:
        files = sorted(Path(folder).glob("*.jpg"))[:limit]
        return [
            cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB) for f in files
        ], f"{len(files)} images from {Path(folder).name}"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tests.synthetic import scene_with_plate

    imgs = [scene_with_plate(angle_deg=(i % 9) - 4, plate_width=150 + 10 * (i % 8), seed=i)[0] for i in range(limit)]
    return imgs, f"{limit} synthetic 640x480 scenes"
