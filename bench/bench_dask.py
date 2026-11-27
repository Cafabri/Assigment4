"""Runs the Dask multiplication on a fresh LocalCluster and prints one JSON line.

usage: python bench/bench_dask.py <n> <workers> <q> <warmups> <reps>

Cluster: <workers> worker processes on this machine, 1 thread each, plus the scheduler
and the client (this process). Worker memory limit disabled (no spilling to disk).

Timer boundary (end-to-end): starts with A and B already in client memory and ends with
the full C assembled in client memory (split + scatter + compute + gather + assemble,
see mmdist/dask_matmul.py). Cluster start-up is timed separately (once per process).

Recorded per run: the client phases, the task stream of the compute phase (compute and
transfer intervals of every task, and the worker that ran it) and the bytes received by
every worker from other workers (worker transfer log).
Memory: peak working set of every worker process and of the client (psutil), and the
working set of every worker right after start-up (idle baseline).
"""
import json
import sys
import time
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from distributed import Client, LocalCluster, get_task_stream  # noqa: E402

from mmdist import dask_matmul, inputs, kernels  # noqa: E402


def _clear_log(dask_worker):
    dask_worker.transfer_incoming_log.clear()


def _transfer_log(dask_worker):
    return [{"bytes": e["total"], "duration": e["duration"]}
            for e in dask_worker.transfer_incoming_log]


def _memory():
    m = psutil.Process().memory_info()
    return {"wset": m.wset, "peak_wset": m.peak_wset}


def task_summary(records):
    """Per-task compute and transfer intervals from the task stream."""
    tasks = []
    for rec in records:
        comp = [s for s in rec["startstops"] if s["action"] == "compute"]
        trans = [s for s in rec["startstops"] if s["action"] == "transfer"]
        tasks.append({
            "key": rec["key"], "worker": rec["worker"],
            "compute_s": sum(s["stop"] - s["start"] for s in comp),
            "transfer_s": sum(s["stop"] - s["start"] for s in trans),
            "n_transfers": len(trans),
            "start": min(s["start"] for s in rec["startstops"]),
            "stop": max(s["stop"] for s in rec["startstops"]),
        })
    return tasks


def main():
    n, workers, q, warmups, reps = map(int, sys.argv[1:6])
    A, B = inputs.inputs(n)

    t0 = time.perf_counter()
    cluster = LocalCluster(n_workers=workers, threads_per_worker=1, processes=True,
                           dashboard_address=None, memory_limit=0)
    client = Client(cluster)
    client.wait_for_workers(workers)
    startup = time.perf_counter() - t0
    idle = client.run(_memory)
    worker_pids = client.run(lambda: psutil.Process().pid)

    runs = []
    for r in range(warmups + reps):
        client.run(_clear_log)
        with get_task_stream(client) as ts:
            C, phases, placement = dask_matmul.multiply(client, A, B, q, tag=f"r{r}")
        logs = client.run(_transfer_log)
        tasks = task_summary(ts.data)
        runs.append({
            "phase": "warmup" if r < warmups else "measured",
            "rep": r - warmups if r >= warmups else r,
            **{f"{k}_s": v for k, v in phases.items()},
            "checksum": kernels.checksum(C),
            "transfer_bytes": sum(e["bytes"] for log in logs.values() for e in log),
            "n_transfers": sum(len(log) for log in logs.values()),
            "tasks": tasks,
        })
        del C

    peaks = client.run(_memory)
    client.close()
    cluster.close()
    print(json.dumps({
        "n": n, "workers": workers, "q": q, "startup_s": startup, "runs": runs,
        "worker_pids": worker_pids,
        "worker_idle_wset_bytes": {w: v["wset"] for w, v in idle.items()},
        "worker_peak_wset_bytes": {w: v["peak_wset"] for w, v in peaks.items()},
        "client_peak_wset_bytes": psutil.Process().memory_info().peak_wset,
        "matrix_bytes": 3 * 8 * n * n,
    }))


if __name__ == "__main__":
    main()
