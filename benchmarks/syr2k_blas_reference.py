"""
SYR2K with fully optimized libraries: the ceiling for benchmarks/syr2k_numba_bench.py.

    C := alpha * A @ B.T + alpha * B @ A.T + beta * C        (lower triangle of C only)

Two library implementations are timed:
  numpy  : A @ B.T + B @ A.T with NumPy's BLAS, then keep the lower triangle (does 2x the needed flops)
  dsyr2k : the BLAS routine written for exactly this operation, called through scipy.linalg.blas

Usage (from the repository root):
    python3 benchmarks/syr2k_blas_reference.py 1200                         # BLAS uses all cores
    OPENBLAS_NUM_THREADS=1 python3 benchmarks/syr2k_blas_reference.py 1200  # BLAS on one core
"""
import os
import sys
import time

import numpy as np
import scipy
from scipy.linalg.blas import dsyr2k


def init_arrays(n, m):                       # identical to syr2k_numba_bench.init_arrays
    alpha, beta = 1.5, 1.2
    i = np.arange(n).reshape(-1, 1)
    A = ((i * np.arange(m) + 1) % n) / n
    B = ((i * np.arange(m) + 2) % m) / m
    C = ((i * np.arange(n) + 3) % n) / m
    return alpha, beta, C.astype(np.float64), A.astype(np.float64), B.astype(np.float64)


def syr2k_numpy(alpha, beta, C, A, B):
    lower = np.tri(C.shape[0], dtype=np.bool_)
    np.copyto(C, beta * C + alpha * (A @ B.T + B @ A.T), where=lower)


def syr2k_dsyr2k(alpha, beta, C, A, B):
    # BLAS is column-major. To Fortran, the C-ordered N x M array A is the M x N matrix A^T, and the
    # lower triangle of C is the upper triangle of C^T. Hence trans=1 and lower=0. overwrite_c=1
    # makes BLAS write straight into C's memory.
    out = dsyr2k(alpha, A.T, B.T, beta=beta, c=C.T, trans=1, lower=0, overwrite_c=1)
    if not np.shares_memory(out, C):
        np.copyto(C, out.T, where=np.tri(C.shape[0], dtype=np.bool_))


def time_it(fn, alpha, beta, C0, A, B, reps=7):
    C = C0.copy()
    fn(alpha, beta, C, A, B)                 # warm-up (BLAS starts its thread pool here)
    times = []
    for _ in range(reps):
        C[:] = C0
        t0 = time.perf_counter()
        fn(alpha, beta, C, A, B)
        times.append(time.perf_counter() - t0)
    return min(times), float(np.median(times)), C


def blas_description():
    try:
        info = scipy.show_config(mode="dicts")["Build Dependencies"]["blas"]
        return f"{info.get('name')} {info.get('version', '')}".strip()
    except Exception:
        return "unknown"


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1200
    m = int(sys.argv[2]) if len(sys.argv) > 2 else max(1, round(n * 5 / 6))
    alpha, beta, C0, A, B = init_arrays(n, m)
    flops = 2.0 * n * (n + 1) * m

    print(f"SYR2K library reference: N={n}, M={m}")
    print(f"SciPy {scipy.__version__} with BLAS: {blas_description()}")
    print(f"OPENBLAS_NUM_THREADS={os.environ.get('OPENBLAS_NUM_THREADS', '(not set: all cores)')}, "
          f"CPU cores visible: {os.cpu_count()}\n")

    t_np, med_np, C_np = time_it(syr2k_numpy, alpha, beta, C0, A, B)
    t_bl, med_bl, C_bl = time_it(syr2k_dsyr2k, alpha, beta, C0, A, B)

    # Correctness: the two libraries must agree, the upper triangle must be untouched,
    # and a few entries are checked against the formula directly.
    ok = np.allclose(C_np, C_bl, rtol=1e-9, atol=1e-9) and np.array_equal(np.triu(C_bl, 1), np.triu(C0, 1))
    for i, j in ((0, 0), (n - 1, 0), (n - 1, n - 1), (n // 2, n // 3)):
        direct = beta * C0[i, j] + alpha * (A[i] @ B[j] + B[i] @ A[j])
        ok = ok and np.isclose(C_bl[i, j], direct, rtol=1e-9, atol=1e-9)
    status = "PASS" if ok else "FAIL"

    for name, t, med in (("numpy", t_np, med_np), ("dsyr2k", t_bl, med_bl)):
        print(f"{name:7s} {flops / t / 1e9:8.2f} GFLOP/s   min {t * 1e3:8.2f} ms   median {med * 1e3:8.2f} ms   {status}")
    # machine-readable lines, used by syr2k_numba_bench.py
    print(f"RESULT numpy {flops / t_np / 1e9:.6f} {t_np:.6f} {med_np:.6f} {status}")
    print(f"RESULT dsyr2k {flops / t_bl / 1e9:.6f} {t_bl:.6f} {med_bl:.6f} {status}")
