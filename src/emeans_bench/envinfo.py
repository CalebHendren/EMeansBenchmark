"""Collect hardware and package versions for the benchmark record."""
from __future__ import annotations

import importlib.metadata as md
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

PACKAGES = ("numpy", "scipy", "sklearn", "scanpy", "anndata", "faiss", "torch", "sc3s", "scimap", "triton")
# import name -> distribution name, where they differ
_DIST = {"sklearn": "scikit-learn", "faiss": "faiss-cpu"}


def _version(mod: str) -> str | None:
    try:
        return md.version(_DIST.get(mod, mod))
    except md.PackageNotFoundError:
        return None


def _cpu_model() -> str | None:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def _ram_gib() -> float | None:
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (ValueError, OSError):
        return None


def _gpu() -> dict:
    out = {"name": None, "driver": None, "memory_mib": None}
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20, check=True)
        name, driver, mem = [s.strip() for s in r.stdout.splitlines()[0].split(",")]
        out.update(name=name, driver=driver, memory_mib=int(mem))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        pass
    return out


def collect() -> dict:
    info: dict = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu": _cpu_model(),
        "cpu_threads": os.cpu_count(),
        "ram_gib": _ram_gib(),
    }
    gpu = _gpu()
    info["gpu"] = gpu["name"]
    info["gpu_driver"] = gpu["driver"]
    info["gpu_memory_mib"] = gpu["memory_mib"]
    info["triton_default_fp_fusion"] = os.environ.get("TRITON_DEFAULT_FP_FUSION")
    info["cuda_runtime"] = None
    info["cuda_available"] = False
    for pkg in PACKAGES:
        info[pkg] = _version(pkg)
    try:
        import torch
        info["torch"] = torch.__version__  # keeps the +cuXXX tag
        info["cuda_runtime"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
    except Exception:
        pass
    return info


def write(path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(collect(), indent=2) + "\n")
