"""
Measure the two roofs of the roofline model on this machine:
  * memory roofs: read bandwidth (GB/s) from L1, L2/L3 and RAM, with all Numba threads
  * compute roof: GFLOP/s of a large BLAS matrix multiply (dgemm), on all cores and on one

Attainable GFLOP/s of a kernel = min(compute roof, arithmetic intensity (flop/byte) x bandwidth).

Usage (from the repository root):
    python3 benchmarks/roofline_probe.py
"""
import os
import subprocess
import sys
import time

if len(sys.argv) > 1 and sys.argv[1] == "--gemm":           # child process: BLAS threads set by the parent
    import numpy as np
    n = 4000
    a, b = np.random.rand(n, n), np.random.rand(n, n)
    a @ b                                                    # warm-up
    ts = []
    for _ in range(5):
        t0 = time.perf_counter()
        a @ b
        ts.append(time.perf_counter() - t0)
    print(f"{2 * n ** 3 / min(ts) / 1e9:.1f}")
    sys.exit(0)

os.environ["OPENBLAS_NUM_THREADS"] = "1"                     # one BLAS thread per Numba thread
import numpy as np
from numba import get_num_threads, njit, prange


@njit(parallel=True)
def parallel_dot(x, y, threads, reps):
    # every thread reads its own chunk of x and y `reps` times; the chunk size sets which level serves it
    chunk = x.shape[0] // threads
    out = np.zeros(threads)
    for t in prange(threads):
        s = 0.0
        for r in range(reps):
            s += np.dot(x[t * chunk:(t + 1) * chunk], y[t * chunk:(t + 1) * chunk])
        out[t] = s
    return out.sum()


def best_time(fn, runs=7):
    fn()
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return min(ts)


if __name__ == "__main__":
    T = get_num_threads()
    print(f"Read bandwidth with {T} threads (x and y, 8 bytes each per element):")
    for label, elems, reps in (("L1 ", T * 1024, 20000), ("L2 ", T * 32 * 1024, 600),
                               ("L3 ", 512 * 1024, 300), ("RAM", 32 * 1024 * 1024, 4)):
        x, y = np.random.rand(elems), np.random.rand(elems)
        t = best_time(lambda: parallel_dot(x, y, T, reps))
        print(f"  {label}  working set {elems * 16 / 1e6:8.2f} MB   {elems * 16 * reps / t / 1e9:7.1f} GB/s")

    print("Compute roof, dgemm N=4000:")
    for threads in (T, 1):
        env = dict(os.environ, OPENBLAS_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
        out = subprocess.run([sys.executable, os.path.abspath(__file__), "--gemm"], env=env,
                             capture_output=True, text=True).stdout.strip()
        print(f"  {threads} thread(s): {out} GFLOP/s")
