import sys

import pandas as pd
import pytest

from emeans_bench.calllog import CallLog, CallRecord, caller_site
from emeans_bench.resources import Timer, cuda_peak_mb, peak_rss_mb, reset_cuda_peak


def test_calllog_roundtrip(tmp_path):
    log = CallLog()
    log.add(CallRecord("m:f", "sklearn", 10, 2, 3, 0.5, 1.0, "sklearn", False, 0))
    log.write(tmp_path / "c.csv")
    assert pd.read_csv(tmp_path / "c.csv").shape == (1, 11)
    assert log.total_seconds() == 0.5
    assert list(log.to_frame().columns) == [
        "site", "variant", "n", "d", "k", "seconds", "inertia", "backend", "fallback", "seed", "logging_seconds"]


def _inner(depth):
    return caller_site(depth)


def _outer(depth):
    return _inner(depth)


def test_caller_site_depths():
    # depth=0: the function that called caller_site (_inner)
    assert _inner(0) == f"{__name__}:_inner"
    # depth=1: that function's caller (what a fit() calling caller_site(1) wants)
    assert _outer(1) == f"{__name__}:_outer"
    assert _inner(1) == f"{__name__}:test_caller_site_depths"
    assert _outer(2) == f"{__name__}:test_caller_site_depths"


def test_caller_site_too_deep_returns_unknown():
    assert caller_site(10_000) == "unknown:unknown"


def test_timer_no_cuda_sync_does_not_import_torch():
    saved = sys.modules.pop("torch", None)
    try:
        with Timer(sync_cuda=False) as t:
            sum(range(1000))
        assert "torch" not in sys.modules
        assert t.seconds > 0
    finally:
        if saved is not None:
            sys.modules["torch"] = saved


def test_timer_sync_cuda_ok():
    with Timer(sync_cuda=True) as t:
        sum(range(1000))
    assert t.seconds >= 0


def test_resource_probes():
    assert peak_rss_mb() > 0
    reset_cuda_peak()
    v = cuda_peak_mb()
    assert v is None or v >= 0


def test_envinfo_triton_key():
    from emeans_bench import envinfo

    assert "triton_default_fp_fusion" in envinfo.collect()
    assert envinfo.collect()["triton_default_fp_fusion"] == "1"
