"""Builds the kernels, records the environment and runs every configuration.

    python run_experiment.py            # full study (results/)
    python run_experiment.py --smoke    # tiny sizes, only to test the pipeline (results/smoke/)

Every configuration runs in its own process (so peak memory belongs to it) and is saved
as results/raw_json/<config>.json; a configuration that already has a JSON file is not
run again, so a stopped run can be resumed. The CSV files are rebuilt from the JSON
files after every configuration.

Experiments
  strong   n in SIZES; sequential kernel; OpenMP with THREADS threads;
           Dask with WORKERS workers (1 thread each) and a 4 x 4 block grid
  grain    n = 4000, 8 Dask workers, block grid q in GRAIN_Q (task granularity)
"""
import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from mmdist import kernels  # noqa: E402

SIZES = [1000, 2000, 4000, 6000]
THREADS = [1, 2, 4, 8, 16]
WORKERS = [1, 2, 4, 8, 16]
Q = 4
GRAIN_N, GRAIN_WORKERS, GRAIN_Q = 4000, 8, [2, 4, 8, 16]
WARMUPS, REPS = 2, 5

# Budget declared before the runs
RUN_LIMIT_S = 900                 # one measured run
MEMORY_LIMIT_BYTES = 16 * 2**30   # estimated matrix storage of all processes together

ENV = {"OMP_DYNAMIC": "false", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
       "MKL_NUM_THREADS": "1", "PYTHONWARNINGS": "ignore"}


def configs(smoke):
    sizes = [200, 400] if smoke else SIZES
    out = []
    for n in sizes:
        out.append(("strong", "blocked", n, 1, None))
        for p in THREADS:
            out.append(("strong", "blocked_omp", n, p, None))
        for w in WORKERS:
            out.append(("strong", "dask", n, w, Q))
    gn = 400 if smoke else GRAIN_N
    for q in GRAIN_Q:
        if not (smoke and q == 16):
            out.append(("grain", "dask", gn, GRAIN_WORKERS, q))
    return out


def name(exp, method, n, p, q):
    return f"{exp}_{method}_n{n}_p{p}" + (f"_q{q}" if q else "")


def estimated_bytes(method, n):
    # A, B, C; the Dask version also holds the blocks of A and B and the gathered blocks
    # of C in the client and one copy of every block in the workers.
    return (3 if method != "dask" else 8) * 8 * n * n


def run_config(cfg, out, reps, warmups, status):
    exp, method, n, p, q = cfg
    key = name(*cfg)
    path = out / "raw_json" / f"{key}.json"
    if path.exists():
        return
    if estimated_bytes(method, n) > MEMORY_LIMIT_BYTES:
        status.append([key, exp, method, n, p, q or "", "MEMORY_LIMIT", ""])
        return
    if method == "dask":
        cmd = [sys.executable, "bench/bench_dask.py", n, p, q, warmups, reps]
    else:
        cmd = [sys.executable, "bench/bench_local.py", method, n, p, warmups, reps]
    cmd = [str(c) for c in cmd]
    print(f"[{time.strftime('%H:%M:%S')}] {key}", flush=True)
    t0 = time.perf_counter()
    try:
        res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                             env=dict(os.environ, **ENV),
                             timeout=RUN_LIMIT_S * (warmups + reps) + 120)
        elapsed = time.perf_counter() - t0
        if res.returncode != 0:
            print(res.stderr[-2000:])
            status.append([key, exp, method, n, p, q or "", "ERROR", f"{elapsed:.1f}"])
            return
        data = json.loads(res.stdout.strip().splitlines()[-1])
        data.update(experiment=exp, method=method, config=key)
        slow = [r["time_s" if method != "dask" else "end_to_end_s"] for r in data["runs"]]
        state = "TIMEOUT" if max(slow) > RUN_LIMIT_S else "OK"
        path.write_text(json.dumps(data))
        status.append([key, exp, method, n, p, q or "", state, f"{elapsed:.1f}"])
    except subprocess.TimeoutExpired:
        status.append([key, exp, method, n, p, q or "", "TIMEOUT", ""])


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def build_csvs(out):
    """Flattens results/raw_json/*.json into the CSV files used by the analysis."""
    times, dask_runs, tasks, memory, startup = [], [], [], [], []
    for path in sorted((out / "raw_json").glob("*.json")):
        d = json.loads(path.read_text())
        exp, method, n = d["experiment"], d["method"], d["n"]
        if method == "dask":
            w, q = d["workers"], d["q"]
            startup.append([exp, n, w, q, d["startup_s"]])
            short = {addr: f"w{i}" for i, addr in enumerate(sorted(d["worker_pids"]))}
            for r in d["runs"]:
                times.append([exp, method, n, w, q, r["phase"], r["rep"], r["end_to_end_s"],
                              repr(r["checksum"])])
                dask_runs.append([exp, n, w, q, r["phase"], r["rep"]] +
                                 [r[f"{k}_s"] for k in ("split", "scatter", "compute",
                                                       "gather", "assemble", "end_to_end")] +
                                 [r["transfer_bytes"], r["n_transfers"]])
                for t in r["tasks"]:
                    tasks.append([exp, n, w, q, r["phase"], r["rep"], t["key"],
                                  short.get(t["worker"], t["worker"]), t["compute_s"],
                                  t["transfer_s"], t["n_transfers"], t["start"], t["stop"]])
            for addr, peak in d["worker_peak_wset_bytes"].items():
                memory.append([exp, method, n, w, q, f"worker {short[addr]}",
                               d["worker_idle_wset_bytes"][addr], peak, d["matrix_bytes"]])
            memory.append([exp, method, n, w, q, "client", "", d["client_peak_wset_bytes"],
                           d["matrix_bytes"]])
        else:
            p = d["threads"]
            for r in d["runs"]:
                times.append([exp, method, n, p, "", r["phase"], r["rep"], r["time_s"],
                              repr(r["checksum"])])
            memory.append([exp, method, n, p, "", "process", "", d["peak_wset_bytes"],
                           d["matrix_bytes"]])
    write_csv(out / "raw_times.csv",
              ["experiment", "method", "n", "p", "q", "phase", "rep", "time_s", "checksum"],
              times)
    write_csv(out / "raw_dask_phases.csv",
              ["experiment", "n", "workers", "q", "phase", "rep", "split_s", "scatter_s",
               "compute_s", "gather_s", "assemble_s", "end_to_end_s", "transfer_bytes",
               "n_transfers"], dask_runs)
    write_csv(out / "raw_dask_tasks.csv",
              ["experiment", "n", "workers", "q", "phase", "rep", "task", "worker",
               "compute_s", "transfer_s", "n_transfers", "start", "stop"], tasks)
    write_csv(out / "memory.csv",
              ["experiment", "method", "n", "p", "q", "process", "idle_wset_bytes",
               "peak_wset_bytes", "matrix_bytes"], memory)
    write_csv(out / "dask_startup.csv", ["experiment", "n", "workers", "q", "startup_s"],
              startup)


def save_environment(out, build_cmd):
    import dask
    import distributed
    import numpy
    import psutil

    def ps(cmd):
        return subprocess.run(["powershell", "-NoProfile", "-Command", cmd],
                              capture_output=True, text=True).stdout.strip()

    gcc = subprocess.run([kernels.GCC, "--version"], capture_output=True,
                         text=True).stdout.splitlines()[0]
    lines = [
        f"date: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"os: {platform.platform()}",
        f"cpu: {ps('(Get-CimInstance Win32_Processor).Name')}",
        f"cores: {psutil.cpu_count(logical=False)} physical, {psutil.cpu_count()} logical "
        "(8 P-cores with SMT = logical 0-15, 8 E-cores = logical 16-23)",
        f"ram: {psutil.virtual_memory().total / 2**30:.1f} GiB",
        f"power plan: {ps('powercfg /getactivescheme')}",
        "machines: 1 (all workers, the scheduler and the client run on this machine)",
        f"c compiler: {gcc}",
        f"build: {build_cmd}",
        f"block size (cache tile): {kernels.BLOCK_SIZE}",
        f"python: {platform.python_implementation()} {platform.python_version()}",
        f"numpy {numpy.__version__}, dask {dask.__version__}, distributed "
        f"{distributed.__version__}, psutil {psutil.__version__}",
        f"environment of every benchmark process: {ENV}",
        "dask cluster: LocalCluster(processes=True, threads_per_worker=1, memory_limit=0, "
        "dashboard off), TCP on 127.0.0.1",
        f"sizes {SIZES}, threads {THREADS}, workers {WORKERS}, q = {Q}; "
        f"grain: n = {GRAIN_N}, workers = {GRAIN_WORKERS}, q = {GRAIN_Q}",
        f"warm-ups {WARMUPS}, measured runs {REPS}",
        f"budget: {RUN_LIMIT_S} s per run, {MEMORY_LIMIT_BYTES / 2**30:.0f} GiB estimated "
        "matrix storage",
    ]
    (out / "environment.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    out = ROOT / "results" / ("smoke" if args.smoke else "")
    (out / "raw_json").mkdir(parents=True, exist_ok=True)
    build_cmd = kernels.build()
    save_environment(out, build_cmd)
    reps, warmups = (2, 1) if args.smoke else (REPS, WARMUPS)
    status_path = out / "run_status.csv"
    status = []
    if status_path.exists():
        with open(status_path, encoding="utf-8") as f:
            status = list(csv.reader(f))[1:]
    for cfg in configs(args.smoke):
        if any(row[0] == name(*cfg) for row in status):
            continue
        run_config(cfg, out, reps, warmups, status)
        write_csv(status_path, ["config", "experiment", "method", "n", "p", "q", "status",
                                "elapsed_s"], status)
        build_csvs(out)
    print("done")


if __name__ == "__main__":
    main()
