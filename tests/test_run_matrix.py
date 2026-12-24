"""Tests for bench/run_matrix.py. No real pipeline runs: a copy of the script drives stub run.py files."""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "bench" / "run_matrix.py"
VARIANTS = ["sklearn", "emeans-cpu", "emeans-gpu-fp32", "emeans-gpu-bf16"]
PIPELINES = {"crc_cn": (".venv-scimap", "crc"), "hlca_sc3s": (".venv-sc3s", "hlca")}

ROWS = ["0132", "1203", "2310", "3021"]

STUB = '''
import json, os, subprocess, sys, time
from pathlib import Path

args = sys.argv[1:]
variant = args[args.index("--variant") + 1]
seed = int(args[args.index("--seed") + 1])
suffix = "_warmup" if "--warmup" in args else ""
root = Path(__file__).resolve().parents[2]
out = root / "results" / "raw" / {"crc_cn": "crc", "hlca_sc3s": "hlca"}[Path(__file__).parent.name]
out.mkdir(parents=True, exist_ok=True)
path = out / f"{variant}_s{seed}_run{suffix}.json"
print("stub stdout", os.environ.get("TRITON_DEFAULT_FP_FUSION"), flush=True)
print("stub stderr", file=sys.stderr, flush=True)
if variant == os.environ.get("STUB_FAIL"):
    path.write_text(json.dumps({"partial": True}))
    sys.exit(3)
if variant == os.environ.get("STUB_NOJSON"):
    sys.exit(0)
if variant == os.environ.get("STUB_HANG"):
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    (root / "grandchild.pid").write_text(str(child.pid))
    time.sleep(60)
path.write_text(json.dumps({"variant": variant, "seed": seed}))
'''


@pytest.fixture
def root(tmp_path):
    (tmp_path / "bench").mkdir()
    shutil.copy(SCRIPT, tmp_path / "bench" / "run_matrix.py")
    for pipeline, (venv, _) in PIPELINES.items():
        (tmp_path / "pipelines" / pipeline).mkdir(parents=True)
        (tmp_path / "pipelines" / pipeline / "run.py").write_text(STUB)
        (tmp_path / venv / "bin").mkdir(parents=True)
        (tmp_path / venv / "bin" / "python").symlink_to(os.path.realpath(sys.executable))
    return tmp_path


def run(root, *args, **env):
    clean = {k: v for k, v in os.environ.items() if k != "TRITON_DEFAULT_FP_FUSION"}
    return subprocess.run([sys.executable, str(root / "bench" / "run_matrix.py"), *args],
                          capture_output=True, text=True, timeout=120, env={**clean, **env})


def expected_commands(root, pipeline, seeds):
    python = root / PIPELINES[pipeline][0] / "bin" / "python"
    base = f"{python} {root / 'pipelines' / pipeline / 'run.py'}"
    warm = [f"{base} --variant {v} --seed {seeds[0]} --warmup" for v in VARIANTS[2:]]
    order = [[VARIANTS[int(c)] for c in ROWS[i % 4]] for i in range(len(seeds))]
    return warm + [f"{base} --variant {v} --seed {s}" for s, row in zip(seeds, order) for v in row]


def test_dry_run_lists_warmups_then_runs_interleaved_by_seed(root):
    res = run(root, "--dry-run", "--seeds", "0", "1")
    assert res.returncode == 0, res.stderr
    want = expected_commands(root, "crc_cn", [0, 1]) + expected_commands(root, "hlca_sc3s", [0, 1])
    assert res.stdout.splitlines() == want
    assert len(want) == 2 * (2 + 8)
    assert not (root / "results").exists()


def timed_runs(root, *args):
    res = run(root, "--dry-run", "--pipelines", "crc_cn", *args)
    assert res.returncode == 0, res.stderr
    timed = [ln.split() for ln in res.stdout.splitlines() if not ln.endswith("--warmup")]
    return [(t[t.index("--variant") + 1], int(t[t.index("--seed") + 1])) for t in timed]


def test_dry_run_orders_variants_in_balanced_rows(root):
    got = timed_runs(root, "--seeds", "10", "11", "12", "13", "14")
    sk, cpu, fp32, bf16 = VARIANTS
    rows = [[sk, cpu, bf16, fp32], [cpu, fp32, sk, bf16], [fp32, bf16, cpu, sk],
            [bf16, sk, fp32, cpu], [sk, cpu, bf16, fp32]]
    assert got == [(v, seed) for seed, row in zip([10, 11, 12, 13, 14], rows) for v in row]
    assert sorted(got) == sorted((v, s) for v in VARIANTS for s in range(10, 15))
    # Within the rows of the first four seeds, every ordered pair of variants is adjacent exactly once.
    pairs = [(a, b) for (a, s), (b, t) in zip(got[:16], got[1:16]) if s == t]
    assert sorted(pairs) == sorted((a, b) for a in VARIANTS for b in VARIANTS if a != b)


def test_dry_run_variant_subset_keeps_row_order(root):
    got = timed_runs(root, "--variants", "emeans-gpu-bf16", "sklearn", "emeans-cpu", "--seeds", "0", "1", "2", "3")
    sk, cpu, bf16 = "sklearn", "emeans-cpu", "emeans-gpu-bf16"
    rows = [[sk, cpu, bf16], [cpu, sk, bf16], [bf16, cpu, sk], [bf16, sk, cpu]]
    assert got == [(v, seed) for seed, row in enumerate(rows) for v in row]


def test_dry_run_marks_done_runs(root):
    out = root / "results" / "raw" / "crc"
    out.mkdir(parents=True)
    (out / "sklearn_s0_run.json").write_text("{}")
    (out / "emeans-cpu_s0_run.json").write_text('{"trunc')
    res = run(root, "--dry-run", "--pipelines", "crc_cn", "--seeds", "0")
    lines = res.stdout.splitlines()
    assert len(lines) == 6
    assert [ln for ln in lines if ln.endswith("# done, will skip")] == [lines[2]]


def test_failures_continue_and_are_reported_then_resume(root):
    args = ("--pipelines", "crc_cn", "--seeds", "0", "1", "--cooldown", "0")
    res = run(root, *args, STUB_FAIL="emeans-cpu", STUB_NOJSON="sklearn")
    assert res.returncode == 1
    progress = [ln for ln in res.stdout.splitlines() if ln.startswith("[")]
    assert len(progress) == 10
    assert progress[0].startswith("[1/10] crc_cn emeans-gpu-fp32 s0 warmup ok ")
    assert progress[-1].startswith("[10/10] crc_cn emeans-gpu-bf16 s1 ok ")
    failed = res.stdout.split("4 failed:")[1]
    for name in ("sklearn s0", "sklearn s1", "emeans-cpu s0", "emeans-cpu s1"):
        assert f"crc_cn {name}" in failed

    out = root / "results" / "raw" / "crc"
    assert not (out / "emeans-cpu_s0_run.json").exists()
    assert (out / "emeans-cpu_s0_run.json.failed").exists()
    log = root / "results" / "raw" / "logs" / "crc_cn_emeans-cpu_s0.log"
    text = log.read_text()
    assert "stub stdout 1" in text and "stub stderr" in text and "exit code 3" in text

    again = run(root, *args)
    assert again.returncode == 0, again.stdout
    assert again.stdout.count(" skipped ") == 6
    assert again.stdout.count(" ok ") == 4
    assert log.read_text().count("stub stderr") == 2


def test_machine_log_has_before_and_after_rows(root):
    res = run(root, "--pipelines", "hlca_sc3s", "--variants", "sklearn", "emeans-cpu",
              "--seeds", "7", "--cooldown", "0", STUB_FAIL="emeans-cpu")
    assert res.returncode == 1
    with open(root / "results" / "raw" / "machine_log.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0]) == ["timestamp", "pipeline", "variant", "seed", "threads", "warmup", "phase", "load1",
                             "ram_available_mb", "cpu_temp_c", "gpu_temp_c", "gpu_util_pct",
                             "ac_online", "exit_code"]
    assert [(r["variant"], r["phase"], r["exit_code"]) for r in rows] == [
        ("sklearn", "before", ""), ("sklearn", "after", "0"),
        ("emeans-cpu", "before", ""), ("emeans-cpu", "after", "3")]
    assert all(r["seed"] == "7" and r["warmup"] == "0" for r in rows)
    assert all(float(r["load1"]) >= 0 and int(r["ram_available_mb"]) > 0 for r in rows)


def _alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def test_timeout_kills_process_group_and_continues(root):
    t0 = time.monotonic()
    res = run(root, "--pipelines", "crc_cn", "--variants", "sklearn", "emeans-cpu", "--seeds", "0",
              "--cooldown", "0", "--timeout", "2", STUB_HANG="sklearn")
    assert time.monotonic() - t0 < 30
    assert res.returncode == 1
    assert "crc_cn sklearn s0 timeout " in res.stdout
    assert "crc_cn emeans-cpu s0 ok " in res.stdout
    time.sleep(0.5)
    assert not _alive(int((root / "grandchild.pid").read_text()))


def test_cooldown_sleeps_between_runs_only(root):
    args = ("--pipelines", "crc_cn", "--variants", "sklearn", "emeans-cpu", "--seeds", "0")
    t0 = time.monotonic()
    assert run(root, *args, "--cooldown", "2").returncode == 0
    assert 2 <= time.monotonic() - t0 < 4
    t0 = time.monotonic()
    assert run(root, *args, "--cooldown", "30").returncode == 0  # all skipped: no sleeping
    assert time.monotonic() - t0 < 10


def test_missing_venv_python_is_a_failure_not_a_crash(root):
    (root / ".venv-scimap" / "bin" / "python").unlink()
    res = run(root, "--variants", "sklearn", "--seeds", "0", "--cooldown", "0")
    assert res.returncode == 1
    assert "crc_cn sklearn s0 failed " in res.stdout
    assert "hlca_sc3s sklearn s0 ok " in res.stdout


@pytest.mark.parametrize("output, want", [("51.84, 18", ("51.84", "18")), ("47, [N/A]", ("47", ""))])
def test_machine_log_reads_gpu_values_from_nvidia_smi(root, tmp_path, output, want):
    fake = tmp_path / "path" / "nvidia-smi"
    fake.parent.mkdir()
    fake.write_text(f"#!/bin/sh\necho '{output}'\n")
    fake.chmod(0o755)
    res = run(root, "--pipelines", "crc_cn", "--variants", "sklearn", "--seeds", "0",
              PATH=f"{fake.parent}:{os.environ['PATH']}")
    assert res.returncode == 0, res.stdout
    with open(root / "results" / "raw" / "machine_log.csv", newline="") as fh:
        assert [(r["gpu_temp_c"], r["gpu_util_pct"]) for r in csv.DictReader(fh)] == [want, want]


def test_threads_runs_matrix_once_per_thread_count(root):
    res = run(root, "--dry-run", "--pipelines", "crc_cn", "--seeds", "0", "1", "--threads", "1", "8")
    assert res.returncode == 0, res.stderr
    base = expected_commands(root, "crc_cn", [0, 1])
    want = [ln.replace(" --warmup", "") + f" --threads {n}" + (" --warmup" if "--warmup" in ln else "")
            for n in (1, 8) for ln in base]
    assert res.stdout.splitlines() == want


def test_threads_skip_resume_outputs_and_machine_log(root):
    stub = STUB.replace('path = out / f"{variant}_s{seed}_run{suffix}.json"',
                        't = "_t" + args[args.index("--threads") + 1] if "--threads" in args else ""\n'
                        'path = out / f"{variant}_s{seed}{t}_run{suffix}.json"')
    (root / "pipelines" / "crc_cn" / "run.py").write_text(stub)
    args = ("--pipelines", "crc_cn", "--variants", "sklearn", "--seeds", "0", "--cooldown", "0")
    assert run(root, *args).returncode == 0
    res = run(root, *args, "--threads", "1", "8")
    assert res.returncode == 0, res.stdout
    assert res.stdout.count(" ok ") == 2 and " skipped " not in res.stdout  # main result does not count
    again = run(root, *args, "--threads", "8", "4")
    assert again.stdout.count(" skipped ") == 1 and again.stdout.count(" ok ") == 1

    out = root / "results" / "raw"
    assert sorted(p.name for p in (out / "crc").iterdir()) == [
        f"sklearn_s0{t}_run.json" for t in ("", "_t1", "_t4", "_t8")]
    assert sorted(p.name for p in (out / "logs").iterdir()) == [
        f"crc_cn_sklearn_s0{t}.log" for t in ("", "_t1", "_t4", "_t8")]
    with open(out / "machine_log.csv", newline="") as fh:
        assert [r["threads"] for r in csv.DictReader(fh) if r["phase"] == "before"] == ["", "1", "8", "4"]


@pytest.mark.parametrize("bad", ["0", "-2"])
def test_threads_must_be_positive(root, bad):
    res = run(root, "--dry-run", "--threads", bad)
    assert res.returncode == 2
