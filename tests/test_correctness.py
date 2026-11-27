"""Correctness checks, run before any benchmark.

    python tests/test_correctness.py     # writes results/correctness.csv

1. Known answers: identity (A @ I = A), zero matrix, and a 2x2 / 3x3 hand-computed product.
2. Reference: every method against NumPy (A @ B), with tolerances
   |x - ref| <= ATOL + RTOL * |ref|; ATOL = 1e-9 and RTOL = 1e-12. The values lie in
   [0, 10), so an entry of C is a sum of n positive products of at most 100. NumPy (BLAS)
   adds the products in a different order, so the results may differ by a few units in
   the last place, i.e. a relative error near n * 2^-53 ~ 1e-13 for n = 1000; 1e-12 leaves
   margin while still detecting any wrong product (an error of at least ~1e-2 relative).
3. Bitwise: the OpenMP and Dask results must be bit-identical to the sequential kernel
   (same k order for every element, see mmdist/dask_matmul.py).
4. Inputs: the checksum of the sequential product must equal the checksum of Assignment 3
   (results/assignment3_checksums.csv), which shows that the inputs are the same.
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from distributed import Client, LocalCluster  # noqa: E402

from mmdist import dask_matmul, inputs, kernels  # noqa: E402

ATOL, RTOL = 1e-9, 1e-12
rows = []


def record(test, method, n, ok, detail=""):
    rows.append([test, method, n, "PASS" if ok else "FAIL", detail])
    print(f"{'PASS' if ok else 'FAIL'}  {test:<22} {method:<16} n={n:<5} {detail}")


def methods(client):
    def seq(A, B):
        C = np.zeros_like(A)
        kernels.blocked(A, B, C)
        return C

    def ijk(A, B):
        C = np.zeros_like(A)
        kernels.ijk(A, B, C)
        return C

    def omp(p):
        def f(A, B):
            C = np.zeros_like(A)
            kernels.blocked_omp(A, B, C, p)
            return C
        return f

    def dask(q):
        return lambda A, B: dask_matmul.multiply(client, A, B, q)[0]

    return {"ijk (A1)": ijk, "blocked": seq, "blocked_omp p=4": omp(4),
            "blocked_omp p=16": omp(16), "dask q=1": dask(1), "dask q=2": dask(2),
            "dask q=4": dask(4)}


def main():
    cluster = LocalCluster(n_workers=4, threads_per_worker=1, processes=True,
                           dashboard_address=None, memory_limit=0)
    client = Client(cluster)
    ms = methods(client)

    # 1. Known answers (n divisible by every q used)
    small_A = np.array([[1., 2.], [3., 4.]]).repeat(2, 0).repeat(2, 1)  # 4x4
    small_B = np.array([[5., 6.], [7., 8.]]).repeat(2, 0).repeat(2, 1)
    small_ref = np.array([[19., 22.], [43., 50.]]).repeat(2, 0).repeat(2, 1) * 2
    for name, f in ms.items():
        n = 8
        A = inputs.matrix(n, 42)
        record("identity", name, n, np.array_equal(f(A, np.eye(n)), A))
        record("zero", name, n, np.array_equal(f(A, np.zeros((n, n))), np.zeros((n, n))))
        record("hand-computed 4x4", name, 4, np.array_equal(f(small_A, small_B), small_ref))

    # 2-3. NumPy reference and bitwise equality with the sequential kernel
    for n in (12, 100, 400, 1000):
        A, B = inputs.inputs(n)
        ref = A @ B
        base = ms["blocked"](A, B)
        for name, f in ms.items():
            C = f(A, B)
            err = np.abs(C - ref)
            ok = bool(np.all(err <= ATOL + RTOL * np.abs(ref)))
            record("numpy tolerance", name, n, ok,
                   f"max rel err {np.max(err / np.abs(ref)):.2e}")
            if name not in ("blocked", "ijk (A1)"):
                record("bitwise = blocked", name, n, np.array_equal(C, base))

    # 4. Same inputs as Assignment 3
    with open(ROOT / "results" / "assignment3_checksums.csv") as fh:
        a3 = {int(r["n"]): r["checksum"] for r in csv.DictReader(fh)}
    for n in (100, 1000, 2000):
        A, B = inputs.inputs(n)
        C = ms["blocked"](A, B)
        got = repr(kernels.checksum(C))
        record("checksum = A3", "blocked", n, got == a3[n], f"{got} vs {a3[n]}")

    client.close()
    cluster.close()
    out = ROOT / "results" / "correctness.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["test", "method", "n", "result", "detail"])
        w.writerows(rows)
    failed = sum(r[3] == "FAIL" for r in rows)
    print(f"{len(rows) - failed}/{len(rows)} checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
