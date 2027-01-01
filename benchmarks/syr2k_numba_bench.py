"""
PolyBench SYR2K (symmetric rank-2k update), optimized step by step with Numba.

    C := alpha * A @ B.T + alpha * B @ A.T + beta * C        (lower triangle of C only: j <= i)

    A, B are N x M, C is N x N.  PolyBench LARGE: N = 1200, M = 1000.

Usage (from the repository root):
    python3 benchmarks/syr2k_numba_bench.py [N] [plot.png] [M]
    python3 benchmarks/syr2k_numba_bench.py 1200 doc/benchmarks/syr2k/syr2k_numba_bench_1200.png

If M is omitted it follows the PolyBench aspect ratio M = 5N/6 (1200 -> 1000).
The results table is printed in Markdown, saved next to the plot as a .csv, and plotted.
"""
import os

# np.dot inside a prange loop must run single-threaded per call, otherwise 8 Numba threads each start
# their own BLAS threads and oversubscribe the cores. BLAS reads these variables when NumPy/SciPy are
# first imported, so they must be set BEFORE `import numpy` (setdefault lets you override them).
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import csv
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")                        # write PNG files; works on servers without a display
import matplotlib.pyplot as plt
import numpy as np
from numba import get_num_threads, njit, prange, set_parallel_chunksize

# Default sizes and tile sizes
N_DEFAULT = 1200
BLOCK_SIZE = 32          # tile size for the explicit-loop tiled versions (5_*)
BLOCK_SIZE_DOT = 64      # tile size when np.dot computes each tile (6_*, 7_*, 8_*)


# ---------------------------------------------------------
# PolyBench initialisation (same formulas as PolyBench/C syr2k.c)
#   A[i][j] = ((i*j + 1) % n) / n      B[i][j] = ((i*j + 2) % m) / m      C[i][j] = ((i*j + 3) % n) / m
# ---------------------------------------------------------
def init_arrays(n, m):
    alpha, beta = 1.5, 1.2
    i = np.arange(n).reshape(-1, 1)          # column vector: broadcasts against a row vector
    A = ((i * np.arange(m) + 1) % n) / n
    B = ((i * np.arange(m) + 2) % m) / m
    C = ((i * np.arange(n) + 3) % n) / m
    return alpha, beta, C.astype(np.float64), A.astype(np.float64), B.astype(np.float64)


# ---------------------------------------------------------
# Baseline 0: Pure Python, exact PolyBench loop structure (i, k, j)
# ---------------------------------------------------------
def syr2k_python_0(alpha, beta, C, A, B):
    n, m = A.shape
    for i in range(n):
        for j in range(i + 1):                    # j <= i : lower triangle only
            C[i, j] *= beta
        for k in range(m):
            for j in range(i + 1):
                C[i, j] += A[j, k] * alpha * B[i, k] + B[j, k] * alpha * A[i, k]


# ---------------------------------------------------------
# Baseline 1: The same code compiled by Numba (nopython mode)
# The inner j loop walks DOWN columns of A and B (A[j, k], B[j, k]): stride M*8 bytes.
# ---------------------------------------------------------
@njit
def syr2k_numba_1(alpha, beta, C, A, B):
    n, m = A.shape
    for i in range(n):
        for j in range(i + 1):
            C[i, j] *= beta
        for k in range(m):
            for j in range(i + 1):
                C[i, j] += A[j, k] * alpha * B[i, k] + B[j, k] * alpha * A[i, k]


# ---------------------------------------------------------
# Baseline 2: Loop order permutations (6 explicit functions)
# The beta loop is moved out first (loop distribution), so the six versions differ ONLY in the
# order of the i, j, k loops. Because j <= i, loops where j is outside i run i from j to n-1.
# ---------------------------------------------------------
@njit
def syr2k_2_ijk(alpha, beta, C, A, B):
    n, m = A.shape
    for i in range(n):
        for j in range(i + 1):
            C[i, j] *= beta
    for i in range(n):
        for j in range(i + 1):
            for k in range(m):
                C[i, j] += A[j, k] * alpha * B[i, k] + B[j, k] * alpha * A[i, k]

@njit
def syr2k_2_ikj(alpha, beta, C, A, B):
    n, m = A.shape
    for i in range(n):
        for j in range(i + 1):
            C[i, j] *= beta
    for i in range(n):
        for k in range(m):
            for j in range(i + 1):
                C[i, j] += A[j, k] * alpha * B[i, k] + B[j, k] * alpha * A[i, k]

@njit
def syr2k_2_jik(alpha, beta, C, A, B):
    n, m = A.shape
    for i in range(n):
        for j in range(i + 1):
            C[i, j] *= beta
    for j in range(n):
        for i in range(j, n):
            for k in range(m):
                C[i, j] += A[j, k] * alpha * B[i, k] + B[j, k] * alpha * A[i, k]

@njit
def syr2k_2_jki(alpha, beta, C, A, B):
    n, m = A.shape
    for i in range(n):
        for j in range(i + 1):
            C[i, j] *= beta
    for j in range(n):
        for k in range(m):
            for i in range(j, n):
                C[i, j] += A[j, k] * alpha * B[i, k] + B[j, k] * alpha * A[i, k]

@njit
def syr2k_2_kij(alpha, beta, C, A, B):
    n, m = A.shape
    for i in range(n):
        for j in range(i + 1):
            C[i, j] *= beta
    for k in range(m):
        for i in range(n):
            for j in range(i + 1):
                C[i, j] += A[j, k] * alpha * B[i, k] + B[j, k] * alpha * A[i, k]

@njit
def syr2k_2_kji(alpha, beta, C, A, B):
    n, m = A.shape
    for i in range(n):
        for j in range(i + 1):
            C[i, j] *= beta
    for k in range(m):
        for j in range(n):
            for i in range(j, n):
                C[i, j] += A[j, k] * alpha * B[i, k] + B[j, k] * alpha * A[i, k]


# ---------------------------------------------------------
# Baseline 3: Optimization flags for the backend (best order, i j k)
# Same code as 2_order_ijk; fastmath lets LLVM reassociate the k-reduction and use SIMD.
# ---------------------------------------------------------
@njit(fastmath=True)
def syr2k_fastmath_3(alpha, beta, C, A, B):
    n, m = A.shape
    for i in range(n):
        for j in range(i + 1):
            C[i, j] *= beta
    for i in range(n):
        for j in range(i + 1):
            for k in range(m):
                C[i, j] += A[j, k] * alpha * B[i, k] + B[j, k] * alpha * A[i, k]


# ---------------------------------------------------------
# Baseline 3b: Bentley rules on top of fastmath
#   - scalar replacement: accumulate in a local variable instead of C[i, j]
#   - algebraic identity: alpha*x + alpha*y = alpha*(x + y), so multiply by alpha ONCE per C entry
#   - loop fusion: fold the beta scaling into the same pass
# ---------------------------------------------------------
@njit(fastmath=True)
def syr2k_fastmath_hoist_3b(alpha, beta, C, A, B):
    n, m = A.shape
    for i in range(n):
        for j in range(i + 1):
            acc = 0.0
            for k in range(m):
                acc += A[j, k] * B[i, k] + B[j, k] * A[i, k]
            C[i, j] = beta * C[i, j] + alpha * acc


# ---------------------------------------------------------
# Baseline 4: Parallel loop versions (all race-free)
# The only array written is C, and C[i, j] is written by the M iterations of the k loop.
# So two iterations conflict only if they share (i, j) and differ in k:
#   prange over i, over j, or over both    -> every C[i, j] has ONE owner thread: safe
#   prange over k, writing C[i, j] += ...  -> RACE
#   prange over k into a scalar acc        -> safe: Numba turns acc into a parallel reduction
# ---------------------------------------------------------
@njit(parallel=True, fastmath=True)
def syr2k_parallel_i_4(alpha, beta, C, A, B):
    # Order i, j, k; prange over the OUTER i loop: one parallel region, each thread owns whole rows.
    # Row i does (i + 1) dot products, so the threads owning the bottom rows get far more work.
    n, m = A.shape
    for i in prange(n):
        for j in range(i + 1):
            acc = 0.0
            for k in range(m):
                acc += A[j, k] * B[i, k] + B[j, k] * A[i, k]
            C[i, j] = beta * C[i, j] + alpha * acc

@njit(parallel=True, fastmath=True)
def syr2k_parallel_j_outer_4(alpha, beta, C, A, B):
    # Order j, i, k; prange over the OUTER j loop: each thread owns whole columns of C.
    # Column j has (n - j) cells, so here the threads owning the LEFT columns get more work.
    n, m = A.shape
    for j in prange(n):
        for i in range(j, n):
            acc = 0.0
            for k in range(m):
                acc += A[j, k] * B[i, k] + B[j, k] * A[i, k]
            C[i, j] = beta * C[i, j] + alpha * acc

@njit(parallel=True, fastmath=True)
def syr2k_parallel_ij_nested_4(alpha, beta, C, A, B):
    # prange over i AND over j. Numba runs only the OUTERMOST prange in parallel and turns the
    # inner one into an ordinary range (check with .parallel_diagnostics(level=1)): same as parallel_i.
    n, m = A.shape
    for i in prange(n):
        for j in prange(i + 1):
            acc = 0.0
            for k in range(m):
                acc += A[j, k] * B[i, k] + B[j, k] * A[i, k]
            C[i, j] = beta * C[i, j] + alpha * acc

@njit(parallel=True, fastmath=True)
def syr2k_parallel_ij_collapsed_4(alpha, beta, C, A, B):
    # Real (i, j) parallelism: collapse the two loops into ONE loop over the N(N+1)/2 triangle cells
    # (like OpenMP's collapse(2)). Cell p is row i, column j with p = i(i+1)/2 + j. Every iteration
    # does the same 2M multiply-adds, so an equal split of p is perfectly balanced.
    n, m = A.shape
    cells = n * (n + 1) // 2
    for p in prange(cells):
        i = int((np.sqrt(8.0 * p + 1.0) - 1.0) / 2.0)   # invert p = i(i+1)/2 + j
        while (i + 1) * (i + 2) // 2 <= p:              # guard against floating-point rounding
            i += 1
        while i * (i + 1) // 2 > p:
            i -= 1
        j = p - i * (i + 1) // 2
        acc = 0.0
        for k in range(m):
            acc += A[j, k] * B[i, k] + B[j, k] * A[i, k]
        C[i, j] = beta * C[i, j] + alpha * acc

@njit(parallel=True, fastmath=True)
def syr2k_parallel_j_inner_4(alpha, beta, C, A, B):
    # Order i, j, k; prange over the INNER j loop: a separate fork/join for every one of the N rows.
    n, m = A.shape
    for i in range(n):
        for j in prange(i + 1):
            acc = 0.0
            for k in range(m):
                acc += A[j, k] * B[i, k] + B[j, k] * A[i, k]
            C[i, j] = beta * C[i, j] + alpha * acc

@njit(parallel=True, fastmath=True)
def syr2k_parallel_i_inside_k_4(alpha, beta, C, A, B):
    # Order k, i, j (k outermost) with prange over i inside it, like the matmul "4_parallel_k":
    # M separate parallel regions, each streaming the whole lower triangle of C through memory.
    n, m = A.shape
    for i in prange(n):
        for j in range(i + 1):
            C[i, j] *= beta
    for k in range(m):
        for i in prange(n):
            a_ik = alpha * A[i, k]
            b_ik = alpha * B[i, k]
            for j in range(i + 1):
                C[i, j] += A[j, k] * b_ik + B[j, k] * a_ik

@njit(parallel=True, fastmath=True)
def syr2k_parallel_k_reduction_4(alpha, beta, C, A, B):
    # prange over k is legal ONLY because the loop adds into the scalar acc: Numba gives every
    # thread a private copy and adds the copies at the end (a reduction). Correct, but it starts
    # a parallel region for each of the N(N+1)/2 cells.
    n, m = A.shape
    for i in range(n):
        for j in range(i + 1):
            acc = 0.0
            for k in prange(m):
                acc += A[j, k] * B[i, k] + B[j, k] * A[i, k]
            C[i, j] = beta * C[i, j] + alpha * acc


# ---------------------------------------------------------
# Baseline 5: Blocked (tiled) parallel versions
# ---------------------------------------------------------
@njit(parallel=True, fastmath=True)
def syr2k_blocked_ijk_parallel_5(alpha, beta, C, A, B):
    # Tile all three loops (i, j and k) with BLOCK_SIZE, as in the matmul example.
    n, m = A.shape
    bs = BLOCK_SIZE
    for i in prange(n):
        for j in range(i + 1):
            C[i, j] *= beta
    num_i_blocks = (n + bs - 1) // bs
    old = set_parallel_chunksize(1)
    for b in prange(num_i_blocks):
        i0 = b * bs
        i1 = min(i0 + bs, n)
        for j0 in range(0, i1, bs):                    # only tiles on or below the diagonal
            for k0 in range(0, m, bs):
                k1 = min(k0 + bs, m)
                for i in range(i0, i1):
                    for j in range(j0, min(j0 + bs, i + 1)):
                        acc = 0.0
                        for k in range(k0, k1):        # inner loop only BLOCK_SIZE long
                            acc += A[j, k] * B[i, k] + B[j, k] * A[i, k]
                        C[i, j] += alpha * acc
    set_parallel_chunksize(old)

@njit(parallel=True, fastmath=True)
def syr2k_blocked_ij_parallel_5(alpha, beta, C, A, B):
    # Tile only i and j, keep k whole. For one i-tile, the rows A[j0:j0+bs] and B[j0:j0+bs]
    # (2 x 32 x 1000 x 8 B = 512 KB) stay in L2 and are reused by all 32 rows of the i-tile,
    # while the innermost loop stays long and unit-stride for SIMD.
    n, m = A.shape
    bs = BLOCK_SIZE
    num_i_blocks = (n + bs - 1) // bs
    old = set_parallel_chunksize(1)                    # bottom tiles have more work: hand out on demand
    for b in prange(num_i_blocks):
        i0 = b * bs
        i1 = min(i0 + bs, n)
        for j0 in range(0, i1, bs):
            for i in range(i0, i1):
                for j in range(j0, min(j0 + bs, i + 1)):   # clip to j <= i in the diagonal tile
                    acc = 0.0
                    for k in range(m):
                        acc += A[j, k] * B[i, k] + B[j, k] * A[i, k]
                    C[i, j] = beta * C[i, j] + alpha * acc
    set_parallel_chunksize(old)


@njit(parallel=True, fastmath=True)
def syr2k_blocked_ij_microkernel_5(alpha, beta, C, A, B):
    # Same i,j tiles as above, plus a register-blocked micro-kernel inside each tile: compute a
    # 4 x 2 block of C at once. Per step of k it loads 4 rows i (A and B) and 2 rows j (A and B),
    # 12 values that feed 16 multiply-adds, kept in 8 register accumulators (one cell at a time:
    # 4 loads for 2 multiply-adds). LLVM still vectorizes the k loop, so each accumulator is a ymm.
    n, m = A.shape
    bs = BLOCK_SIZE                                    # multiple of 4 and 2: a block never straddles tiles
    num_i_blocks = (n + bs - 1) // bs
    old = set_parallel_chunksize(1)
    for q in prange(num_i_blocks):
        b = num_i_blocks - 1 - q                       # biggest (bottom) tiles first
        i0 = b * bs
        i1 = min(i0 + bs, n)
        for j0 in range(0, i1, bs):
            for i in range(i0, i1, 4):
                for j in range(j0, min(j0 + bs, i + 4), 2):
                    if i + 4 <= n and j + 2 <= n:
                        c00 = c01 = c10 = c11 = c20 = c21 = c30 = c31 = 0.0
                        for k in range(m):
                            a0, a1, a2, a3 = A[i, k], A[i + 1, k], A[i + 2, k], A[i + 3, k]
                            b0, b1, b2, b3 = B[i, k], B[i + 1, k], B[i + 2, k], B[i + 3, k]
                            x0, x1 = A[j, k], A[j + 1, k]
                            y0, y1 = B[j, k], B[j + 1, k]
                            c00 += x0 * b0 + y0 * a0
                            c01 += x1 * b0 + y1 * a0
                            c10 += x0 * b1 + y0 * a1
                            c11 += x1 * b1 + y1 * a1
                            c20 += x0 * b2 + y0 * a2
                            c21 += x1 * b2 + y1 * a2
                            c30 += x0 * b3 + y0 * a3
                            c31 += x1 * b3 + y1 * a3
                        # the block can stick out above the diagonal: keep only cells with j <= i
                        if j <= i:
                            C[i, j] = beta * C[i, j] + alpha * c00
                        if j + 1 <= i:
                            C[i, j + 1] = beta * C[i, j + 1] + alpha * c01
                        if j <= i + 1:
                            C[i + 1, j] = beta * C[i + 1, j] + alpha * c10
                        if j + 1 <= i + 1:
                            C[i + 1, j + 1] = beta * C[i + 1, j + 1] + alpha * c11
                        if j <= i + 2:
                            C[i + 2, j] = beta * C[i + 2, j] + alpha * c20
                        if j + 1 <= i + 2:
                            C[i + 2, j + 1] = beta * C[i + 2, j + 1] + alpha * c21
                        if j <= i + 3:
                            C[i + 3, j] = beta * C[i + 3, j] + alpha * c30
                        if j + 1 <= i + 3:
                            C[i + 3, j + 1] = beta * C[i + 3, j + 1] + alpha * c31
                    else:                              # ragged edge when n is not a multiple of 4: one cell at a time
                        for ii in range(i, min(i + 4, n)):
                            for jj in range(j, min(j + 2, ii + 1)):
                                acc = 0.0
                                for k in range(m):
                                    acc += A[jj, k] * B[ii, k] + B[jj, k] * A[ii, k]
                                C[ii, jj] = beta * C[ii, jj] + alpha * acc
    set_parallel_chunksize(old)


# ---------------------------------------------------------
# Baseline 6: Blocked, each tile computed with np.dot (BLAS matrix-matrix products)
# A[i0:i1] (rows only) is C-contiguous and A[j0:j1].T is F-contiguous, so BLAS gets them without copies.
# ---------------------------------------------------------
@njit(parallel=True, fastmath=True)
def syr2k_blocked_np_dot_6(alpha, beta, C, A, B):
    n, m = A.shape
    bs = BLOCK_SIZE_DOT
    num_i_blocks = (n + bs - 1) // bs
    old = set_parallel_chunksize(1)
    for b in prange(num_i_blocks):
        i0 = b * bs
        i1 = min(i0 + bs, n)
        for j0 in range(0, i1, bs):
            j1 = min(j0 + bs, n)
            tile = np.dot(A[i0:i1], B[j0:j1].T) + np.dot(B[i0:i1], A[j0:j1].T)
            for i in range(i0, i1):
                for j in range(j0, min(j1, i + 1)):
                    C[i, j] = beta * C[i, j] + alpha * tile[i - i0, j - j0]
    set_parallel_chunksize(old)


# ---------------------------------------------------------
# Baseline 7: Fused tiles. Algebraic identity:  A B^T + B A^T = [A | B] [B | A]^T
# Concatenate once (preprocessing), then ONE np.dot per tile with inner size 2M instead of two.
# Measured result: SLOWER than step 6. Building X and Y copies 2 x N x 2M doubles (38 MB at LARGE)
# on every call, which costs more than the one tile addition it saves.
# ---------------------------------------------------------
@njit(parallel=True, fastmath=True)
def syr2k_blocked_np_dot_fused_7(alpha, beta, C, A, B):
    n, m = A.shape
    bs = BLOCK_SIZE_DOT
    X = np.concatenate((A, B), axis=1)                 # N x 2M : [A | B]
    Y = np.concatenate((B, A), axis=1)                 # N x 2M : [B | A]
    num_i_blocks = (n + bs - 1) // bs
    old = set_parallel_chunksize(1)
    for b in prange(num_i_blocks):
        i0 = b * bs
        i1 = min(i0 + bs, n)
        for j0 in range(0, i1, bs):
            j1 = min(j0 + bs, n)
            tile = np.dot(X[i0:i1], Y[j0:j1].T)
            for i in range(i0, i1):
                for j in range(j0, min(j1, i + 1)):
                    C[i, j] = beta * C[i, j] + alpha * tile[i - i0, j - j0]
    set_parallel_chunksize(old)


# ---------------------------------------------------------
# Baseline 8: Back to two np.dot calls (step 6), but with zero allocation in the hot loop.
# Step 6 allocates three tile-sized arrays per tile (two np.dot results and their sum). Here each
# i-block allocates two buffers ONCE, np.dot writes into them (3-argument form), and the sum is
# folded into the copy-back loop.
# ---------------------------------------------------------
@njit(parallel=True, fastmath=True)
def syr2k_blocked_zero_alloc_8(alpha, beta, C, A, B):
    n, m = A.shape
    bs = BLOCK_SIZE_DOT
    num_i_blocks = (n + bs - 1) // bs
    old = set_parallel_chunksize(1)
    for b in prange(num_i_blocks):
        i0 = b * bs
        i1 = min(i0 + bs, n)
        buf1 = np.empty((bs, bs), dtype=A.dtype)       # allocated once per i-block, not per tile
        buf2 = np.empty((bs, bs), dtype=A.dtype)
        for j0 in range(0, i1, bs):
            j1 = min(j0 + bs, n)
            if i1 - i0 == bs and j1 - j0 == bs:
                t1 = buf1
                t2 = buf2
            else:                                      # ragged edge tile (only when bs does not divide N)
                t1 = np.empty((i1 - i0, j1 - j0), dtype=A.dtype)
                t2 = np.empty((i1 - i0, j1 - j0), dtype=A.dtype)
            np.dot(A[i0:i1], B[j0:j1].T, t1)           # t1 = A_i B_j^T
            np.dot(B[i0:i1], A[j0:j1].T, t2)           # t2 = B_i A_j^T
            for i in range(i0, i1):
                for j in range(j0, min(j1, i + 1)):
                    C[i, j] = beta * C[i, j] + alpha * (t1[i - i0, j - j0] + t2[i - i0, j - j0])
    set_parallel_chunksize(old)


# ---------------------------------------------------------
# Reference 9: NumPy (two FULL N x N products = 2x the needed work, then keep the lower triangle)
# ---------------------------------------------------------
def syr2k_numpy_9(alpha, beta, C, A, B):
    lower = np.tri(C.shape[0], dtype=np.bool_)
    np.copyto(C, beta * C + alpha * (A @ B.T + B @ A.T), where=lower)


# ---------------------------------------------------------
# Reference 10: BLAS dsyr2k through SciPy -- the library routine for exactly this kernel.
# BLAS is column-major: a C-ordered N x M array is the M x N matrix A^T to Fortran, and lower(C) is
# upper(C^T). So pass A.T and B.T with trans=1, and C.T with lower=0 (overwrite_c=1: in place).
# ---------------------------------------------------------
def syr2k_scipy_blas_10(alpha, beta, C, A, B):
    from scipy.linalg.blas import dsyr2k
    out = dsyr2k(alpha, A.T, B.T, beta=beta, c=C.T, trans=1, lower=0, overwrite_c=1)
    if not np.shares_memory(out, C):
        np.copyto(C, out.T, where=np.tri(C.shape[0], dtype=np.bool_))


# ---------------------------------------------------------
# Measurement
# ---------------------------------------------------------
def measure(fn, alpha, beta, C0, A, B, C_expected, reps=15, budget_s=6.0):
    C = C0.copy()
    fn(alpha, beta, C, A, B)                           # warm-up: JIT compilation + warm caches
    ok = np.allclose(C, C_expected, rtol=1e-9, atol=1e-9)

    times = []
    for _ in range(reps):
        C[:] = C0                                      # reset the input (not timed)
        t0 = time.perf_counter()
        fn(alpha, beta, C, A, B)
        times.append(time.perf_counter() - t0)
        if sum(times) > budget_s and len(times) >= 2:  # slow versions: 2 runs are enough
            break
    return min(times), float(np.median(times)), ok


def flop_count(n, m):
    # N(N+1)/2 lower-triangle entries, each needs 2M multiply-adds (2 flops each)
    return 2.0 * n * (n + 1) * m


def run_benchmark(n, m):
    alpha, beta, C0, A, B = init_arrays(n, m)
    C_expected = C0.copy()
    syr2k_numpy_9(alpha, beta, C_expected, A, B)
    flops = flop_count(n, m)

    results = []

    # 0. Pure Python is ~1000x slower, so run it on a 10x smaller problem and compare GFLOP/s
    n_py, m_py = max(n // 10, 2), max(m // 10, 2)
    a_py, b_py, C0_py, A_py, B_py = init_arrays(n_py, m_py)
    C_py, C_py_expected = C0_py.copy(), C0_py.copy()
    t0 = time.perf_counter()
    syr2k_python_0(a_py, b_py, C_py, A_py, B_py)
    t_py = time.perf_counter() - t0
    syr2k_numpy_9(a_py, b_py, C_py_expected, A_py, B_py)
    results.append(("0_python_naive", flop_count(n_py, m_py) / t_py / 1e9, t_py, t_py,
                    np.allclose(C_py, C_py_expected, rtol=1e-9, atol=1e-9)))

    functions = [
        ("1_numba_naive", syr2k_numba_1),
        ("2_order_ijk", syr2k_2_ijk),
        ("2_order_ikj", syr2k_2_ikj),
        ("2_order_jik", syr2k_2_jik),
        ("2_order_jki", syr2k_2_jki),
        ("2_order_kij", syr2k_2_kij),
        ("2_order_kji", syr2k_2_kji),
        ("3_fastmath_ijk", syr2k_fastmath_3),
        ("3b_fastmath_hoist_ijk", syr2k_fastmath_hoist_3b),
        ("4_parallel_i", syr2k_parallel_i_4),
        ("4_parallel_j_outer", syr2k_parallel_j_outer_4),
        ("4_parallel_ij_nested", syr2k_parallel_ij_nested_4),
        ("4_parallel_ij_collapsed", syr2k_parallel_ij_collapsed_4),
        ("4_parallel_j_inner", syr2k_parallel_j_inner_4),
        ("4_parallel_i_inside_k", syr2k_parallel_i_inside_k_4),
        ("4_parallel_k_reduction", syr2k_parallel_k_reduction_4),
        ("5_blocked_ijk_parallel", syr2k_blocked_ijk_parallel_5),
        ("5_blocked_ij_parallel", syr2k_blocked_ij_parallel_5),
        ("5_blocked_ij_microkernel", syr2k_blocked_ij_microkernel_5),
        ("6_blocked_np_dot", syr2k_blocked_np_dot_6),
        ("7_blocked_np_dot_fused", syr2k_blocked_np_dot_fused_7),
        ("8_blocked_zero_alloc", syr2k_blocked_zero_alloc_8),
        ("9_numpy_1thread", syr2k_numpy_9),
        ("10_blas_dsyr2k_1thread", syr2k_scipy_blas_10),
    ]
    for name, fn in functions:
        t_min, t_med, ok = measure(fn, alpha, beta, C0, A, B, C_expected)
        results.append((name, flops / t_min / 1e9, t_min, t_med, ok))
        print(f"  {name:<28} {flops / t_min / 1e9:9.3f} GFLOP/s   {'PASS' if ok else 'FAIL'}", flush=True)

    # 11. The same BLAS routine with as many threads as Numba uses. It has to run in a separate
    # process, because this process pinned BLAS to 1 thread (see the top of the file).
    threads = get_num_threads()
    ref = blas_reference_other_process(n, m, threads)
    if ref is not None:
        gflops, t_min, t_med, ok = ref
        results.append((f"11_blas_dsyr2k_{threads}threads", gflops, t_min, t_med, ok))
        print(f"  {'11_blas_dsyr2k_' + str(threads) + 'threads':<28} {gflops:9.3f} GFLOP/s   {'PASS' if ok else 'FAIL'}", flush=True)
    return results


def blas_reference_other_process(n, m, threads):
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "syr2k_blas_reference.py")
    env = dict(os.environ, OPENBLAS_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
    try:
        out = subprocess.run([sys.executable, script, str(n), str(m)], env=env,
                             capture_output=True, text=True, timeout=600).stdout
        line = [l for l in out.splitlines() if l.startswith("RESULT dsyr2k")][0].split()
        return float(line[2]), float(line[3]), float(line[4]), line[5] == "PASS"
    except Exception as e:                             # missing script, timeout, ... : skip the bar
        print(f"  (skipping the {threads}-thread BLAS reference: {e})")
        return None


# ---------------------------------------------------------
# Formatting and Output Execution
# ---------------------------------------------------------
if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else N_DEFAULT
    img_path = sys.argv[2] if len(sys.argv) > 2 else f"syr2k_benchmark_N{n}.png"
    m = int(sys.argv[3]) if len(sys.argv) > 3 else max(1, round(n * 5 / 6))

    print(f"\nRunning SYR2K Benchmarks for N={n}, M={m} "
          f"(Numba threads: {get_num_threads()}, BLAS threads: {os.environ.get('OPENBLAS_NUM_THREADS')})\n")
    benchmark_data = run_benchmark(n, m)
    py_gflops = benchmark_data[0][1]

    # Markdown table, same columns as the matmul benchmark. Speedups are computed from GFLOP/s,
    # because pure Python runs on a smaller problem and its raw time is not comparable.
    header = (f"| {'Baseline Implementation':<28} | {'GFLOP/s':<10} | {'Abs Speedup':<12} | "
              f"{'Rel Speedup':<12} | {'Correct':<8} | {'Min time (s)':<12} |")
    print()
    print(header)
    print("| :---" * (len(header.split("|")) - 2) + " |")
    prev = None
    for name, gflops, t_min, t_med, ok in benchmark_data:
        rel = gflops / prev if prev else 1.0
        print(f"| {name:<28} | {gflops:10.3f} | {gflops / py_gflops:11.2f}x | {rel:11.2f}x | "
              f"{'PASS' if ok else 'FAIL':<8} | {t_min:12.4f} |")
        prev = gflops

    # Raw numbers for later plotting
    csv_path = os.path.splitext(img_path)[0] + ".csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["implementation", "gflops", "min_time_s", "median_time_s", "correct"])
        for name, gflops, t_min, t_med, ok in benchmark_data:
            w.writerow([name, f"{gflops:.6f}", f"{t_min:.6f}", f"{t_med:.6f}", ok])

    # Plotting Output (same style as matmul_numba_bench.py)
    names = [row[0] for row in benchmark_data]
    gflops_vals = [row[1] for row in benchmark_data]
    plt.figure(figsize=(16, 6))
    bars = plt.bar(names, gflops_vals, color="skyblue", edgecolor="navy")
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2.0, yval * 1.08, f"{yval:.2f}",
                 ha="center", va="bottom", fontsize=8)
    plt.ylabel("GFLOP/s (Higher is better)")
    plt.title(f"Numba SYR2K Benchmark Performance (N={n}, M={m})")
    plt.xticks(rotation=45, ha="right")
    plt.yscale("log")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(img_path, dpi=300)
    print(f"\nplot saved to {img_path}\nraw numbers saved to {csv_path}")
