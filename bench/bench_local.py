"""Times the sequential or the OpenMP kernel in one process and prints one JSON line.

usage: python bench/bench_local.py <method: blocked|blocked_omp> <n> <threads> <warmups> <reps>

Timer boundary (kernel only, as in Assignments 1-3): the inputs are generated and C is
zeroed outside the timer; only the call to the C kernel is timed (time.perf_counter, a
monotonic clock). Memory: peak working set of this process (psutil, Windows
PeakWorkingSetSize), which includes the Python interpreter and NumPy.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mmdist import inputs, kernels  # noqa: E402


def main():
    method, n, threads, warmups, reps = sys.argv[1], *map(int, sys.argv[2:6])
    A, B = inputs.inputs(n)
    C = np.zeros((n, n))
    if method == "blocked":
        assert threads == 1
        run = lambda: kernels.blocked(A, B, C)  # noqa: E731
    elif method == "blocked_omp":
        team = kernels.team_size(threads)  # also starts the OpenMP threads (untimed)
        if team != threads:
            raise SystemExit(f"team of {team} threads instead of {threads}")
        run = lambda: kernels.blocked_omp(A, B, C, threads)  # noqa: E731
    else:
        raise SystemExit(f"unknown method {method}")

    runs = []
    for r in range(warmups + reps):
        C[:] = 0.0
        t0 = time.perf_counter()
        run()
        t = time.perf_counter() - t0
        runs.append({"phase": "warmup" if r < warmups else "measured",
                     "rep": r - warmups if r >= warmups else r,
                     "time_s": t, "checksum": kernels.checksum(C)})
    mem = psutil.Process().memory_info()
    print(json.dumps({"method": method, "n": n, "threads": threads, "runs": runs,
                      "peak_wset_bytes": mem.peak_wset,
                      "matrix_bytes": 3 * 8 * n * n}))


if __name__ == "__main__":
    main()
