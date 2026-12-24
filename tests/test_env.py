from pathlib import Path

import pytest
import torch

from emeans_bench import envinfo


def test_emeans_importable():
    from faiss.contrib.e_means import NumpyEmeans  # noqa: F401
    import faiss

    assert faiss.__version__.startswith("1.16")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
def test_gpu_emeans_triton():
    from faiss.contrib.e_means import Emeans

    x = torch.randn(20000, 32, device="cuda")
    em = Emeans(32, 16, seed=0)
    c, lab = em.train(x)
    assert c.shape == (16, 32)
    assert em.recipe["assignment_backend"] == "triton"


def test_envinfo_keys():
    info = envinfo.collect()
    for k in ("python", "numpy", "faiss", "gpu"):
        assert k in info


def test_envinfo_write(tmp_path: Path):
    import json

    p = tmp_path / "env.json"
    envinfo.write(p)
    assert json.loads(p.read_text())["python"]
