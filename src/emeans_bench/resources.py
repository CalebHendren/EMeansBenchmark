"""Resource probes: peak RSS, CUDA peak memory, and a wall-clock timer."""
from __future__ import annotations

import resource
import sys
import time


def peak_rss_mb() -> float:
    """Peak resident set size of this process in MiB (Linux ru_maxrss is in KiB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def _cuda():
    """torch.cuda if torch is already importable and CUDA is usable, else None."""
    try:
        import torch
        return torch.cuda if torch.cuda.is_available() else None
    except Exception:
        return None


def cuda_peak_mb() -> float | None:
    cu = _cuda()
    return None if cu is None else cu.max_memory_allocated() / 2**20


def reset_cuda_peak() -> None:
    cu = _cuda()
    if cu is not None:
        cu.reset_peak_memory_stats()


class Timer:
    """Context manager measuring wall seconds; syncs CUDA before reading the clock if sync_cuda."""

    def __init__(self, sync_cuda: bool = False) -> None:
        self.sync_cuda = sync_cuda
        self.seconds = 0.0

    def _sync(self) -> None:
        if self.sync_cuda:
            cu = _cuda()
            if cu is not None:
                cu.synchronize()

    def __enter__(self) -> "Timer":
        self._sync()
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        self._sync()
        self.seconds = time.perf_counter() - self._t0


def threadpools() -> list[dict]:
    """Thread pools of the native libraries loaded so far (BLAS, OpenMP)."""
    from threadpoolctl import threadpool_info

    keys = ("user_api", "internal_api", "prefix", "num_threads")
    return [{k: pool[k] for k in keys} for pool in threadpool_info()]


def _vmrss_mb() -> float:
    """Current resident set size of this process in MiB, read from /proc/self/status."""
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    raise RuntimeError("VmRSS not found in /proc/self/status")


class RssSampler:
    """Context manager sampling VmRSS every 10 ms on a daemon thread.

    Attributes after exit: before_mb (VmRSS at enter), peak_mb (max sampled, incl. at exit),
    delta_mb (peak_mb - before_mb).
    """

    def __init__(self, interval: float = 0.01) -> None:
        self.interval = interval
        self.before_mb = 0.0
        self.peak_mb = 0.0

    @property
    def delta_mb(self) -> float:
        return self.peak_mb - self.before_mb

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            self.peak_mb = max(self.peak_mb, _vmrss_mb())

    def __enter__(self) -> "RssSampler":
        import threading
        self.before_mb = self.peak_mb = _vmrss_mb()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
        self.peak_mb = max(self.peak_mb, _vmrss_mb())
