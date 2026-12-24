"""Run the benchmark matrix (pipelines x variants x seeds), each run in a fresh subprocess.

Standard library only, so any python3 can run it; each pipeline runs under its own venv python.
Runs are strictly sequential. A run whose run JSON exists and parses is skipped, so an
interrupted matrix resumes by running the same command again.
With --threads, the matrix runs once per thread count and each output name carries _t{N}.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
LOG_DIR = RAW / "logs"
MACHINE_LOG = RAW / "machine_log.csv"
# pipeline: (venv directory, output directory under results/raw)
PIPELINES = {"crc_cn": (".venv-scimap", "crc"), "hlca_sc3s": (".venv-sc3s", "hlca")}
VARIANTS = ["sklearn", "emeans-cpu", "emeans-gpu-fp32", "emeans-gpu-bf16"]
# Williams design for four treatments; entries index VARIANTS.
BALANCED_ROWS = [(0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1)]
FIELDS = ["timestamp", "pipeline", "variant", "seed", "threads", "warmup", "phase", "load1", "ram_available_mb",
          "cpu_temp_c", "gpu_temp_c", "gpu_util_pct", "ac_online", "exit_code"]


def plan(pipelines, variants, seeds, threads=(None,)):
    """(pipeline, variant, seed, warmup, threads) in run order: GPU warm-ups, then round-robin by seed.

    The whole order repeats for each thread count; None means the library default.

    The seed at index i orders the variants by BALANCED_ROWS[i % 4]: over four seeds every variant
    directly follows every other one once within a seed, so heat carry-over is spread across them.
    """
    jobs = []
    for n in threads:
        for pipeline in pipelines:
            jobs += [(pipeline, v, seeds[0], True, n) for v in variants if v.startswith("emeans-gpu")]
            for i, seed in enumerate(seeds):
                row = [VARIANTS[j] for j in BALANCED_ROWS[i % len(BALANCED_ROWS)]]
                jobs += [(pipeline, v, seed, False, n) for v in row if v in variants]
    return jobs


def _stem(variant, seed, threads):
    return f"{variant}_s{seed}" + ("" if threads is None else f"_t{threads}")


def command(pipeline, variant, seed, warmup, threads=None):
    cmd = [str(ROOT / PIPELINES[pipeline][0] / "bin" / "python"), str(ROOT / "pipelines" / pipeline / "run.py"),
           "--variant", variant, "--seed", str(seed)]
    if threads is not None:
        cmd += ["--threads", str(threads)]
    return cmd + ["--warmup"] if warmup else cmd


def run_json(pipeline, variant, seed, warmup, threads=None):
    suffix = "_warmup" if warmup else ""
    return RAW / PIPELINES[pipeline][1] / f"{_stem(variant, seed, threads)}_run{suffix}.json"


def is_done(path):
    try:
        json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    return True


def _read(path):
    try:
        return Path(path).read_text().strip()
    except (OSError, UnicodeDecodeError):
        return ""


def _ram_available_mb():
    for line in _read("/proc/meminfo").splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    return ""


def _cpu_temp_c():
    """CPU package temperature: hwmon first, then the x86_pkg_temp thermal zone; blank if neither."""
    candidates = []
    for hwmon in sorted(Path("/sys/class/hwmon").glob("hwmon*")):
        if _read(hwmon / "name") in ("coretemp", "k10temp", "zenpower"):
            for label in sorted(hwmon.glob("temp*_label")):
                if _read(label).startswith(("Package id", "Tdie", "Tctl")):
                    candidates.append(hwmon / label.name.replace("_label", "_input"))
    candidates += [zone / "temp" for zone in sorted(Path("/sys/class/thermal").glob("thermal_zone*"))
                   if _read(zone / "type") == "x86_pkg_temp"]
    for path in candidates:
        try:
            return int(_read(path)) / 1000
        except ValueError:
            continue
    return ""


def _number(text):
    """text unchanged if it is a number (some drivers report decimals), else blank ("[N/A]")."""
    try:
        float(text)
    except ValueError:
        return ""
    return text


def _gpu():
    """(temperature C, utilization %) of the first GPU from nvidia-smi; blanks if unavailable."""
    try:
        res = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
        values = [v.strip() for v in res.stdout.splitlines()[0].split(",")]
    except (OSError, subprocess.SubprocessError, IndexError):
        return "", ""
    if res.returncode != 0 or len(values) != 2:
        return "", ""
    return tuple(_number(v) for v in values)


def _ac_online():
    states = [_read(p / "online") for p in Path("/sys/class/power_supply").glob("*")
              if _read(p / "type") == "Mains"]
    states = [s for s in states if s]
    if not states:
        return ""
    return "1" if "1" in states else "0"


def log_machine(job, phase, exit_code=""):
    pipeline, variant, seed, warmup, threads = job
    gpu_temp, gpu_util = _gpu()
    row = {
        "timestamp": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "pipeline": pipeline, "variant": variant, "seed": seed,
        "threads": "" if threads is None else threads, "warmup": int(warmup), "phase": phase,
        "load1": f"{os.getloadavg()[0]:.2f}", "ram_available_mb": _ram_available_mb(),
        "cpu_temp_c": _cpu_temp_c(), "gpu_temp_c": gpu_temp, "gpu_util_pct": gpu_util,
        "ac_online": _ac_online(), "exit_code": exit_code,
    }
    MACHINE_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(MACHINE_LOG, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if fh.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def _kill_group(proc):
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def execute(job, timeout):
    """Run one job; return (status, exit code) with status "ok", "failed" or "timeout"."""
    pipeline, variant, seed, warmup, threads = job
    out = run_json(*job)
    cmd = command(*job)
    env = dict(os.environ, TRITON_DEFAULT_FP_FUSION="1")
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{pipeline}_{_stem(variant, seed, threads)}{'_warmup' if warmup else ''}.log"
    status, code, note = "failed", "", ""
    with open(log_path, "a") as log:
        started = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
        log.write(f"=== {started} {shlex.join(cmd)}\n")
        log.flush()
        try:
            # Own process group, so a timeout or interrupt also kills any workers the pipeline started.
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as exc:
            note = f"could not start: {exc}"
        else:
            try:
                code = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                status, note = "timeout", f"killed after {timeout:g} s"
            finally:
                _kill_group(proc)
            code = proc.wait()
            if status != "timeout":
                if code != 0:
                    note = f"exit code {code}"
                elif is_done(out):
                    status = "ok"
                else:
                    note = f"exit code 0 but no readable {out.name}"
        if status != "ok":
            log.write(f"=== {status.upper()}: {note}\n")
    # A JSON left by a failed run must not count as done on the next pass; keep it for inspection.
    if status != "ok" and out.exists():
        out.replace(out.with_name(out.name + ".failed"))
    return status, code


def _name(job):
    pipeline, variant, seed, warmup, threads = job
    count = "" if threads is None else f" t{threads}"
    return f"{pipeline} {variant} s{seed}{count}{' warmup' if warmup else ''}"


def _positive_int(text):
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return n


def _exit_on_signal(signum, frame):
    sys.exit(128 + signum)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--pipelines", nargs="+", choices=list(PIPELINES), default=list(PIPELINES))
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--threads", nargs="+", type=_positive_int,
                   help="run the matrix once per BLAS/OpenMP thread count (default: once, library default)")
    p.add_argument("--timeout", type=float, default=3600, help="seconds per run (default %(default)s)")
    p.add_argument("--cooldown", type=float, default=10, help="seconds between runs (default %(default)s)")
    p.add_argument("--dry-run", action="store_true", help="print the commands and run nothing")
    args = p.parse_args(argv)
    jobs = plan(args.pipelines, args.variants, args.seeds, args.threads or (None,))

    if args.dry_run:
        for job in jobs:
            done = "  # done, will skip" if is_done(run_json(*job)) else ""
            print(shlex.join(command(*job)) + done)
        return 0

    # Turn termination into an exception so the running child's process group is killed on the way out.
    signal.signal(signal.SIGTERM, _exit_on_signal)
    if signal.getsignal(signal.SIGHUP) is not signal.SIG_IGN:  # keep nohup's ignore
        signal.signal(signal.SIGHUP, _exit_on_signal)

    failures = []
    ran_any = False
    for index, job in enumerate(jobs, 1):
        prefix = f"[{index}/{len(jobs)}] {_name(job)}"
        if is_done(run_json(*job)):
            print(f"{prefix} skipped 0.0s", flush=True)
            continue
        if ran_any:
            time.sleep(args.cooldown)
        ran_any = True
        log_machine(job, "before")
        t0 = time.monotonic()
        status, code = execute(job, args.timeout)
        elapsed = time.monotonic() - t0
        log_machine(job, "after", code)
        print(f"{prefix} {status} {elapsed:.1f}s", flush=True)
        if status != "ok":
            failures.append(f"{_name(job)}: {status}, exit code {code if code != '' else 'none'}")

    if failures:
        print(f"{len(failures)} failed:", *failures, sep="\n  ", flush=True)
        return 1
    print("all runs done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
