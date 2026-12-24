import numpy as np

from emeans_bench.resources import RssSampler


def test_rss_sampler_sees_allocation():
    with RssSampler() as r:
        a = np.ones(200 * 2**20 // 8)  # ~200 MB, touched
        import time
        time.sleep(0.05)
    assert r.delta_mb > 150
    assert r.peak_mb >= r.before_mb
    del a
