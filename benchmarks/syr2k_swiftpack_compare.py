"""
SYR2K optimized automatically by the swiftpack compiler, compared with the hand-written versions.

One naive PolyBench kernel (`syr2k_naive` below) is compiled once per schedule. Each schedule is the list
of compiler passes that reproduces one hand-optimized version in syr2k_numba_bench.py. The
passes check legality with dependence analysis before they rewrite the code; nothing in the kernel
itself changes between versions.

Usage (from the repository root):
    python3 benchmarks/syr2k_swiftpack_compare.py check                  # correctness of every schedule
    python3 benchmarks/syr2k_swiftpack_compare.py show 4_parallel_ij_collapsed   # print the generated code
    python3 benchmarks/syr2k_swiftpack_compare.py bench [N] [plot.png]   # time hand vs automatic, plot
    python3 benchmarks/syr2k_swiftpack_compare.py bench 1200 doc/benchmarks/syr2k/syr2k_swiftpack_1200.png
    python3 benchmarks/syr2k_swiftpack_compare.py merge out.png run1.csv run2.csv   # best of several runs
    python3 benchmarks/syr2k_swiftpack_compare.py doc                    # generated code -> doc/benchmarks/syr2k/
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # np.dot inside prange must be single-threaded
os.environ.setdefault("MKL_NUM_THREADS", "1")

import csv
import sys
import time

import numpy as np

from swiftpack import (SwiftPackCompiler, StaticScheduler, LocalValueNumbering, LoopTiling, LoopInterchange,
                       LoopDistribution, LoopFusion, ScalarReplacement, LoopCollapse, ParallelizeLoop,
                       RegisterBlocking, TileGemmOffload)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------------------
# The ONLY kernel source: PolyBench syr2k, loop order i, k, j, beta loop inside i
# ---------------------------------------------------------------------------
def syr2k_naive(alpha, beta, C, A, B):
    n, m = A.shape
    for i in range(n):
        for j in range(i + 1):
            C[i, j] *= beta
        for k in range(m):
            for j in range(i + 1):
                C[i, j] += A[j, k] * alpha * B[i, k] + B[j, k] * alpha * A[i, k]


# ---------------------------------------------------------------------------
# Schedules: lists of (pass, options). Each one recreates one of the hand-written versions.
# ---------------------------------------------------------------------------
LVN = (LocalValueNumbering, {"directive": "lvn"})
DIST = (LoopDistribution, {"loop_var": "i"})                       # beta loop out of the i loop
IJK = (LoopInterchange, {"loops": ("k", "j")})                     # i,k,j -> i,j,k
FORM_3B = [IJK, (LoopFusion, {"loop_var": "j"}),                    # beta loop back into the j loop
           (ScalarReplacement, {"loop_var": "k"})]                  # C[i, j] lives in a register across k


def tile_ij(t):
    return [(LoopTiling, {"target_loop": "i", "tile_size": t}),
            (LoopTiling, {"target_loop": "j", "tile_size": t}),
            (LoopInterchange, {"loops": ("i", "j_tile")})]         # tile loops outside point loops


PAR_TILES = (ParallelizeLoop, {"loop_var": "i_tile", "chunksize": 1, "reverse": True})

SCHEDULES = {
    # name: (passes, njit options, hand-written counterpart in syr2k_numba_bench.py)
    "1_numba_naive": ([LVN], dict(parallel=False, fastmath=False), "syr2k_numba_1"),
    "2_order_ikj": ([LVN, DIST], dict(parallel=False, fastmath=False), "syr2k_2_ikj"),
    "2_order_ijk": ([LVN, DIST, IJK], dict(parallel=False, fastmath=False), "syr2k_2_ijk"),
    "2_order_jik": ([LVN, DIST, IJK, (LoopInterchange, {"loops": ("i", "j"), "occurrence": -1})],
                    dict(parallel=False, fastmath=False), "syr2k_2_jik"),
    "2_order_jki": ([LVN, DIST, IJK, (LoopInterchange, {"loops": ("i", "j"), "occurrence": -1}),
                     (LoopInterchange, {"loops": ("i", "k")})], dict(parallel=False, fastmath=False), "syr2k_2_jki"),
    "2_order_kij": ([LVN, DIST, (LoopInterchange, {"loops": ("i", "k")})],
                    dict(parallel=False, fastmath=False), "syr2k_2_kij"),
    "2_order_kji": ([LVN, DIST, (LoopInterchange, {"loops": ("i", "k")}),
                     (LoopInterchange, {"loops": ("i", "j"), "occurrence": -1})],
                    dict(parallel=False, fastmath=False), "syr2k_2_kji"),
    "3_fastmath_ijk": ([LVN, DIST, IJK], dict(parallel=False, fastmath=True), "syr2k_fastmath_3"),
    "3b_fastmath_hoist_ijk": ([LVN] + FORM_3B, dict(parallel=False, fastmath=True), "syr2k_fastmath_hoist_3b"),
    "4_parallel_i": ([LVN] + FORM_3B + [(ParallelizeLoop, {"loop_var": "i"})],
                     dict(parallel=True, fastmath=True), "syr2k_parallel_i_4"),
    "4_parallel_j_outer": ([LVN] + FORM_3B + [(LoopInterchange, {"loops": ("i", "j")}),
                                              (ParallelizeLoop, {"loop_var": "j"})],
                           dict(parallel=True, fastmath=True), "syr2k_parallel_j_outer_4"),
    "4_parallel_ij_nested": ([LVN] + FORM_3B + [(ParallelizeLoop, {"loop_var": "i"}),
                                                (ParallelizeLoop, {"loop_var": "j"})],
                             dict(parallel=True, fastmath=True), "syr2k_parallel_ij_nested_4"),
    "4_parallel_ij_collapsed": ([LVN] + FORM_3B + [(LoopCollapse, {"loops": ("i", "j")}),
                                                   (ParallelizeLoop, {"loop_var": "p"})],
                                dict(parallel=True, fastmath=True), "syr2k_parallel_ij_collapsed_4"),
    "4_parallel_j_inner": ([LVN] + FORM_3B + [(ParallelizeLoop, {"loop_var": "j"})],
                           dict(parallel=True, fastmath=True), "syr2k_parallel_j_inner_4"),
    "4_parallel_i_inside_k": ([LVN, DIST, (LoopInterchange, {"loops": ("i", "k")}),
                               (ParallelizeLoop, {"loop_var": "i"})],
                              dict(parallel=True, fastmath=True), "syr2k_parallel_i_inside_k_4"),
    "4_parallel_k_reduction": ([LVN] + FORM_3B + [(ParallelizeLoop, {"loop_var": "k"})],
                               dict(parallel=True, fastmath=True), "syr2k_parallel_k_reduction_4"),
    "5_blocked_ijk_parallel": ([LVN, DIST, IJK,
                                (LoopTiling, {"target_loop": "i", "tile_size": 32}),
                                (LoopTiling, {"target_loop": "j", "tile_size": 32}),
                                (LoopTiling, {"target_loop": "k", "tile_size": 32}),
                                (LoopInterchange, {"loops": ("i", "j_tile")}),
                                (LoopInterchange, {"loops": ("j", "k_tile")}),
                                (LoopInterchange, {"loops": ("i", "k_tile")}),
                                (ScalarReplacement, {"loop_var": "k"}),
                                PAR_TILES],
                               dict(parallel=True, fastmath=True), "syr2k_blocked_ijk_parallel_5"),
    "5_blocked_ij_parallel": ([LVN] + FORM_3B + tile_ij(32) + [PAR_TILES],
                              dict(parallel=True, fastmath=True), "syr2k_blocked_ij_parallel_5"),
    # parallelize first: after blocking, C[i + 1, j] is beyond what the dependence test can prove, but
    # blocking only reorders work inside one tile, so it cannot break the parallel tile loop
    "5_blocked_ij_microkernel": ([LVN] + FORM_3B + tile_ij(32) +
                                 [PAR_TILES, (RegisterBlocking, {"loops": ("i", "j"), "factors": (4, 2)})],
                                 dict(parallel=True, fastmath=True), "syr2k_blocked_ij_microkernel_5"),
    "6_blocked_np_dot": ([LVN] + FORM_3B + tile_ij(64) +
                         [PAR_TILES, (TileGemmOffload, {"tile_loop": "j_tile", "point_loops": ("i", "j"),
                                                        "reduction_loop": "k"})],
                         dict(parallel=True, fastmath=True), "syr2k_blocked_np_dot_6"),
    "8_blocked_zero_alloc": ([LVN] + FORM_3B + tile_ij(64) +
                             [PAR_TILES, (TileGemmOffload, {"tile_loop": "j_tile", "point_loops": ("i", "j"),
                                                            "reduction_loop": "k", "zero_alloc": True})],
                             dict(parallel=True, fastmath=True), "syr2k_blocked_zero_alloc_8"),
}


def compile_schedule(name, verbose=False):
    passes, flags, _ = SCHEDULES[name]
    return SwiftPackCompiler(StaticScheduler(passes), dict(flags), verbose=verbose)(syr2k_naive)


def init_arrays(n, m):
    from syr2k_numba_bench import init_arrays as hand_init
    return hand_init(n, m)


def reference(alpha, beta, C, A, B):
    lower = np.tri(C.shape[0], dtype=np.bool_)
    out = C.copy()
    np.copyto(out, beta * C + alpha * (A @ B.T + B @ A.T), where=lower)
    return out


def check(names=None, sizes=((37, 23), (130, 111), (64, 50), (1, 1), (5, 70))):
    names = names or list(SCHEDULES)
    ok_all = True
    for name in names:
        fn = compile_schedule(name)
        errs = []
        for n, m in sizes:
            alpha, beta, C0, A, B = init_arrays(n, m)
            C = C0.copy()
            fn(alpha, beta, C, A, B)
            errs.append(float(np.abs(C - reference(alpha, beta, C0, A, B)).max()))
        ok = max(errs) < 1e-9
        ok_all &= ok
        print(f"  {name:<28} {'PASS' if ok else 'FAIL'}   max error {max(errs):.2e}", flush=True)
    return ok_all


def bench(n, img_path, m=None):
    import syr2k_numba_bench as hand
    from numba import get_num_threads
    m = m or max(1, round(n * 5 / 6))
    alpha, beta, C0, A, B = init_arrays(n, m)
    C_expected = reference(alpha, beta, C0, A, B)
    flops = hand.flop_count(n, m)
    print(f"\nSYR2K N={n}, M={m}: hand-written vs swiftpack-generated (Numba threads: {get_num_threads()})\n")
    rows = []
    for name, (passes, flags, hand_name) in SCHEDULES.items():
        t0 = time.perf_counter()
        auto = compile_schedule(name)
        t_pass = time.perf_counter() - t0
        h_min, _, h_ok = hand.measure(getattr(hand, hand_name), alpha, beta, C0, A, B, C_expected)
        a_min, _, a_ok = hand.measure(auto, alpha, beta, C0, A, B, C_expected)
        rows.append((name, flops / h_min / 1e9, flops / a_min / 1e9, h_ok, a_ok, len(passes), t_pass))
        print(f"  {name:<28} hand {flops / h_min / 1e9:8.3f}   swiftpack {flops / a_min / 1e9:8.3f} GFLOP/s"
              f"   {'PASS' if a_ok else 'FAIL'}", flush=True)

    save_results(rows, n, m, img_path)


def save_results(rows, n, m, img_path):
    print("\n| Version | Passes | Hand GFLOP/s | swiftpack GFLOP/s | swiftpack / hand | Correct |")
    print("| :--- | :--- | :--- | :--- | :--- | :--- |")
    for name, hg, ag, h_ok, a_ok, npass, _ in rows:
        print(f"| {name} | {npass} | {hg:.3f} | {ag:.3f} | {ag / hg:.2f}x | {'PASS' if a_ok and h_ok else 'FAIL'} |")

    csv_path = os.path.splitext(img_path)[0] + ".csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["version", "hand_gflops", "swiftpack_gflops", "hand_correct", "swiftpack_correct", "passes", "transform_s"])
        for r in rows:
            w.writerow([r[0], f"{r[1]:.6f}", f"{r[2]:.6f}", r[3], r[4], r[5], f"{r[6]:.6f}"])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [r[0] for r in rows]
    x = np.arange(len(rows))
    plt.figure(figsize=(16, 6.5))
    hb = plt.bar(x - 0.2, [r[1] for r in rows], 0.4, label="hand-written (syr2k_numba_bench.py)", color="#B9C4EE", edgecolor="#2A43C2")
    ab = plt.bar(x + 0.2, [r[2] for r in rows], 0.4, label="generated by @swiftpack passes", color="#2A43C2", edgecolor="#151A2D")
    for bars in (hb, ab):
        for b in bars:
            y = b.get_height()
            plt.text(b.get_x() + b.get_width() / 2, y * 1.08, f"{y:.3g}", ha="center", va="bottom", fontsize=7, rotation=90)
    plt.xticks(x, names, rotation=45, ha="right")
    plt.yscale("log")
    top = max(max(r[1], r[2]) for r in rows)
    plt.ylim(min(min(r[1], r[2]) for r in rows) / 2, top * 4)
    plt.ylabel("GFLOP/s (higher is better)")
    plt.title(f"SYR2K N={n}, M={m}: hand-optimized vs automatically optimized by swiftpack")
    plt.grid(True, which="both", axis="y", ls="--", alpha=0.5)
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(img_path, dpi=200)
    print(f"\nplot saved to {img_path}\nraw numbers saved to {csv_path}")


def merge(img_path, csv_paths, n=1200):
    """Best of several runs per column (like the best of 3 runs of the hand-written versions), then table + plot."""
    best = {}
    order = []
    for path in csv_paths:
        with open(path) as f:
            for r in csv.DictReader(f):
                v = r["version"]
                if v not in best:
                    order.append(v)
                    best[v] = [v, 0.0, 0.0, True, True, int(r["passes"]), float(r["transform_s"])]
                b = best[v]
                b[1] = max(b[1], float(r["hand_gflops"]))
                b[2] = max(b[2], float(r["swiftpack_gflops"]))
                b[3] = b[3] and r["hand_correct"] == "True"
                b[4] = b[4] and r["swiftpack_correct"] == "True"
    save_results([tuple(best[v]) for v in order], n, max(1, round(n * 5 / 6)), img_path)


def write_doc(path):
    """Markdown listing of every schedule and the code it generates."""
    with open(path, "w") as f:
        f.write("# SYR2K: code generated by the swiftpack passes\n\n"
                "Produced by `python3 benchmarks/syr2k_swiftpack_compare.py doc`. Every version starts from the same "
                "naive kernel (`syr2k_naive` in the benchmark).\n")
        for name, (passes, flags, hand_name) in SCHEDULES.items():
            fn = compile_schedule(name)
            steps = "\n".join(f"{k + 1}. `{cls.__name__}({', '.join(f'{a}={v!r}' for a, v in kw.items())})`"
                              for k, (cls, kw) in enumerate(passes))
            f.write(f"\n## {name}\n\nHand-written counterpart: `{hand_name}`. Numba flags: `{flags}`.\n\n"
                    f"{steps}\n\n```python\n{fn.swiftpack_source}\n```\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "bench":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 1200
        img = sys.argv[3] if len(sys.argv) > 3 else f"syr2k_swiftpack_{n}.png"
        bench(n, img)
        sys.exit(0)
    if cmd == "merge":
        merge(sys.argv[2], sys.argv[3:])
        sys.exit(0)
    if cmd == "doc":
        write_doc(sys.argv[2] if len(sys.argv) > 2 else "doc/benchmarks/syr2k/syr2k_swiftpack_generated.md")
        sys.exit(0)
    if cmd == "check":
        sys.exit(0 if check(sys.argv[2:] or None) else 1)
    elif cmd == "show":
        for name in sys.argv[2:] or list(SCHEDULES):
            print(f"\n### {name}\n")
            fn = compile_schedule(name, verbose=True)
            print(fn.swiftpack_source)
