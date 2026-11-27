"""Block-partitioned matrix multiplication on a Dask distributed cluster.

Partitioning: A and B (n x n) are cut into a q x q grid of square blocks of side
m = n / q. Block C[i][j] = sum over k of A[i][k] @ B[k][j].

Placement: the 2q^2 input blocks are scattered round-robin over the workers. One task
per output block (q^2 tasks) is submitted; the Dask scheduler places every task on a
worker (preferring the worker that already holds most of its input bytes), and the
blocks that the worker does not hold are transferred to it from the other workers.

Collection: the q^2 result blocks are gathered by the client and assembled into C.

Every task runs the sequential cache-blocked C kernel of Assignment 3 on its blocks, in
increasing k, so every C[i][j] still adds its n products in the order k = 0, 1, ..., n-1
and the result is bit-identical to the sequential kernel.
"""
import time

import numpy as np
from distributed import wait

from mmdist import kernels


def split(M, q):
    """q x q list of contiguous blocks of M."""
    n = M.shape[0]
    if n % q:
        raise ValueError(f"n = {n} is not divisible by q = {q}")
    m = n // q
    return [[np.ascontiguousarray(M[i*m:(i+1)*m, k*m:(k+1)*m]) for k in range(q)]
            for i in range(q)]


def block_product(bs, q, *blocks):
    """Task body: C_ij = sum_k A_ik @ B_kj. blocks = A_i0..A_i(q-1), B_0j..B_(q-1)j."""
    a_row, b_col = blocks[:q], blocks[q:]
    m = a_row[0].shape[0]
    C = np.zeros((m, m))
    for k in range(q):
        kernels.blocked(a_row[k], b_col[k], C, bs)
    return C


def multiply(client, A, B, q, bs=kernels.BLOCK_SIZE, tag="run"):
    """Distributed C = A @ B. Returns C and the client-side phase times in seconds.

    The phases run one after another on the client (each one waits for the previous to
    finish), so they do not overlap and add up to the end-to-end time:
      split    cut A and B into blocks (copies) on the client
      scatter  send the 2q^2 input blocks to the workers
      compute  submit the q^2 tasks and wait until all have finished on the workers
               (includes worker-to-worker transfers and scheduling)
      gather   bring the q^2 result blocks back to the client
      assemble put the result blocks together into C
    """
    t = {}
    t0 = time.perf_counter()
    a_blocks, b_blocks = split(A, q), split(B, q)
    t1 = time.perf_counter()
    flat = [blk for row in a_blocks for blk in row] + [blk for row in b_blocks for blk in row]
    futs = client.scatter(flat, hash=False)
    fa = [futs[i*q:(i+1)*q] for i in range(q)]
    fb = [futs[q*q + k*q: q*q + (k+1)*q] for k in range(q)]
    t2 = time.perf_counter()
    c_futs = [[client.submit(block_product, bs, q, *fa[i], *[fb[k][j] for k in range(q)],
                             key=f"C-{tag}-{i}-{j}", pure=False)
               for j in range(q)] for i in range(q)]
    flat_c = [f for row in c_futs for f in row]
    wait(flat_c)
    t3 = time.perf_counter()
    c_blocks = client.gather(flat_c)
    t4 = time.perf_counter()
    C = np.block([[c_blocks[i*q + j] for j in range(q)] for i in range(q)])
    t5 = time.perf_counter()
    t.update(split=t1 - t0, scatter=t2 - t1, compute=t3 - t2, gather=t4 - t3,
             assemble=t5 - t4, end_to_end=t5 - t0)
    placement = {f.key: None for f in flat_c}
    who = client.who_has(flat_c)
    for key, workers in who.items():
        placement[key] = list(workers)[0] if workers else None
    client.cancel(futs + flat_c)
    del futs, flat_c, c_futs, fa, fb
    return C, t, placement
