"""Tests for the passes added for SYR2K: every schedule must apply all its steps and match NumPy, and
the legality checks must refuse transformations that would change the result."""
import os
import sys

import numpy as np
import pytest

from swiftpack import (SwiftPackCompiler, StaticScheduler, LoopInterchange, LoopDistribution, LoopFusion,
                       ParallelizeLoop, LoopCollapse, ScalarReplacement)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))
import syr2k_swiftpack_compare as sb  # noqa: E402


@pytest.mark.parametrize("name", list(sb.SCHEDULES))
def test_schedule_applies_every_pass_and_is_correct(name, capsys):
    fn = sb.compile_schedule(name, verbose=True)
    log = capsys.readouterr().out
    assert "ILLEGAL" not in log, log
    for n, m in ((37, 23), (70, 9), (1, 3)):
        alpha, beta, C0, A, B = sb.init_arrays(n, m)
        C = C0.copy()
        fn(alpha, beta, C, A, B)
        assert np.allclose(C, sb.reference(alpha, beta, C0, A, B), rtol=1e-12, atol=1e-12)


def _compile(fn, passes, **flags):
    return SwiftPackCompiler(StaticScheduler(passes), flags or {"parallel": True, "fastmath": True}, verbose=True)(fn)


def syr2k_ijk(alpha, beta, C, A, B):
    n, m = A.shape
    for i in range(n):
        for j in range(i + 1):
            C[i, j] *= beta
            for k in range(m):
                C[i, j] += A[j, k] * alpha * B[i, k] + B[j, k] * alpha * A[i, k]


def test_parallel_k_is_refused_when_it_would_race(capsys):
    """prange over k while every k writes C[i, j] races: the pass must refuse it."""
    fn = _compile(syr2k_ijk, [(ParallelizeLoop, {"loop_var": "k"})])
    log = capsys.readouterr().out
    assert "ILLEGAL" in log and "prange" not in fn.swiftpack_source


def test_parallel_k_is_allowed_as_a_reduction(capsys):
    fn = _compile(syr2k_ijk, [(ScalarReplacement, {"loop_var": "k"}), (ParallelizeLoop, {"loop_var": "k"})])
    log = capsys.readouterr().out
    assert "ILLEGAL" not in log and "reduction" in log
    alpha, beta, C0, A, B = sb.init_arrays(20, 30)
    C = C0.copy()
    fn(alpha, beta, C, A, B)
    assert np.allclose(C, sb.reference(alpha, beta, C0, A, B))


def stencil(A):
    n = A.shape[0]
    for i in range(1, n):
        for j in range(n - 1):
            A[i, j] = A[i - 1, j + 1] + 1.0


def test_interchange_refused_for_direction_lt_gt(capsys):
    """A[i, j] needs A[i - 1, j + 1]: direction (<, >), swapping i and j would read values not yet written."""
    _compile(stencil, [(LoopInterchange, {"loops": ("i", "j")})], parallel=False)
    assert "ILLEGAL" in capsys.readouterr().out


def two_loops(A, B):
    n = A.shape[0]
    for i in range(n - 1):
        A[i] = B[i] * 2.0
    for i in range(n - 1):
        B[i] = A[i + 1]


def test_fusion_refused_when_second_loop_reads_ahead(capsys):
    _compile(two_loops, [(LoopFusion, {"loop_var": "i"})], parallel=False)
    assert "ILLEGAL" in capsys.readouterr().out


def recurrence(A, B):
    n = A.shape[0]
    for i in range(1, n):
        A[i] = B[i - 1]
        B[i] = A[i] + 1.0


def test_distribution_refused_for_backward_dependence(capsys):
    _compile(recurrence, [(LoopDistribution, {"loop_var": "i"})], parallel=False)
    assert "ILLEGAL" in capsys.readouterr().out


def triangle_sum(C):
    n = C.shape[0]
    for i in range(n):
        for j in range(i + 1):
            C[i, j] += i * 1000.0 + j


@pytest.mark.parametrize("n", [1, 2, 7, 33])
def test_collapse_visits_every_cell_once(n):
    fn = _compile(triangle_sum, [(LoopCollapse, {"loops": ("i", "j")}), (ParallelizeLoop, {"loop_var": "p"})])
    C = np.zeros((n, n))
    fn(C)
    expect = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1):
            expect[i, j] = i * 1000.0 + j
    assert np.array_equal(C, expect)


def test_triangular_interchange_bounds():
    fn = _compile(triangle_sum, [(LoopInterchange, {"loops": ("i", "j")})], parallel=False)
    assert "range(j, n)" in fn.swiftpack_source
    C = np.zeros((9, 9))
    fn(C)
    assert np.array_equal(np.triu(C, 1), np.zeros((9, 9))) and C[8, 3] == 8003.0
