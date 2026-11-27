"""Loads the C kernels of Assignment 3 (compiled as c/kernels.dll) with ctypes.

The same compiled code is used by the sequential baseline, the OpenMP version and every
Dask task, so the three approaches differ only in how the work is spread.
ctypes releases the GIL while a C function runs.
"""
import ctypes
import os
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
C_DIR = ROOT / "c"
DLL_PATH = C_DIR / "kernels.dll"

GCC = os.environ.get("GCC", r"C:\msys64\mingw64\bin\gcc.exe")
# Same flags as the "scalar" build of Assignment 3, plus -shared for a library.
CFLAGS = ["-O2", "-ffp-contract=off", "-fopenmp", "-shared"]
SOURCES = ["matmul.c", "parallel.c", "kernel_api.c"]
BLOCK_SIZE = 32  # cache tile chosen in Assignment 2 for the scalar build

_PTR = ctypes.POINTER(ctypes.c_double)
_lib = None


def build():
    """Compiles c/kernels.dll and returns the command that was used."""
    cmd = [GCC, *CFLAGS, "-o", str(DLL_PATH), *[str(C_DIR / s) for s in SOURCES]]
    # gcc needs its own bin directory on PATH to find the assembler and the linker
    env = dict(os.environ, PATH=str(Path(GCC).parent) + os.pathsep + os.environ["PATH"])
    subprocess.run(cmd, check=True, env=env)
    return " ".join(cmd)


def lib():
    global _lib
    if _lib is None:
        if not DLL_PATH.exists():
            build()
        # libgomp and the gcc runtime DLLs live next to gcc.exe
        os.add_dll_directory(str(Path(GCC).parent))
        _lib = ctypes.CDLL(str(DLL_PATH))
        _lib.multiply_ijk.argtypes = [_PTR, _PTR, _PTR, ctypes.c_int]
        _lib.multiply_blocked.argtypes = [_PTR, _PTR, _PTR, ctypes.c_int, ctypes.c_int]
        _lib.multiply_blocked_omp.argtypes = [_PTR, _PTR, _PTR, ctypes.c_int, ctypes.c_int,
                                              ctypes.c_int]
        _lib.set_thread_placement.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        _lib.omp_team_size.argtypes = [ctypes.c_int]
        _lib.omp_team_size.restype = ctypes.c_int
        _lib.sum_matrix.argtypes = [_PTR, ctypes.c_int64]
        _lib.sum_matrix.restype = ctypes.c_double
        _lib.omp_dynamic_off()
    return _lib


def _ptr(M):
    assert M.dtype == np.float64 and M.flags.c_contiguous
    return M.ctypes.data_as(_PTR)


def _square(*Ms):
    n = Ms[0].shape[0]
    for M in Ms:
        assert M.shape == (n, n)
    return n


def ijk(A, B, C):
    """C += A @ B with the triple loop of Assignment 1 (tests only)."""
    lib().multiply_ijk(_ptr(A), _ptr(B), _ptr(C), _square(A, B, C))


def blocked(A, B, C, bs=BLOCK_SIZE):
    """C += A @ B with the sequential cache-blocked kernel (baseline)."""
    lib().multiply_blocked(_ptr(A), _ptr(B), _ptr(C), _square(A, B, C), bs)


def blocked_omp(A, B, C, threads, bs=BLOCK_SIZE):
    """C += A @ B with the OpenMP kernel of Assignment 3 (rows split among threads)."""
    lib().multiply_blocked_omp(_ptr(A), _ptr(B), _ptr(C), _square(A, B, C), bs, threads)


def team_size(threads):
    return lib().omp_team_size(threads)


def checksum(M):
    """Sequential sum of the elements (same definition as Assignments 1-3)."""
    M = np.ascontiguousarray(M)
    return lib().sum_matrix(_ptr(M), M.size)
