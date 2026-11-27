"""Input matrices of Assignments 1-3, regenerated in NumPy.

Element p = i*n + j of a matrix is the p-th output of SplitMix64 (counter form) scaled to
[0, 10), exactly as value_at() in c/benchmark.c of Assignment 3. Seeds 42 (A) and 43 (B).
The checksums of the products are compared with Assignment 3 in tests/test_correctness.py.
"""
import numpy as np

SEED_A = 42
SEED_B = 43
_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)


def _values(seed, start, count):
    with np.errstate(over="ignore"):
        p = np.arange(start, start + count, dtype=np.uint64)
        z = np.uint64(seed) + (p + np.uint64(1)) * _GOLDEN
        z = (z ^ (z >> np.uint64(30))) * _M1
        z = (z ^ (z >> np.uint64(27))) * _M2
        z = z ^ (z >> np.uint64(31))
    return ((z >> np.uint64(11)).astype(np.float64) * 2.0**-53) * 10.0


def matrix(n, seed):
    """Dense n x n float64 matrix, generated in row chunks to limit temporary memory."""
    M = np.empty((n, n), dtype=np.float64)
    rows = max(1, 2_000_000 // n)
    for i in range(0, n, rows):
        r = min(rows, n - i)
        M[i:i + r] = _values(seed, i * n, r * n).reshape(r, n)
    return M


def inputs(n):
    return matrix(n, SEED_A), matrix(n, SEED_B)
