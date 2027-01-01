"""ParallelizeLoop: range -> prange, with dependence-based legality, reductions and loop normalization.

Legality (dependence.carried): every array element written in the loop must be confined to one
iteration (through the loop variable, a strip-mined point loop, or a collapsed pair), and every scalar
written in the loop must be private (written before it is read in each iteration) or a reduction
(`s += e` only), which Numba's prange turns into a parallel reduction.

Numba only accepts prange with step 1, so a stepped loop (a tile loop from LoopTiling) is normalized:

    for t in range(s, e, T):          for __t in prange((e - s + T - 1) // T):
        body                     ->       t = s + __t * T
                                          body

Options: chunksize=K wraps the loop in numba.set_parallel_chunksize(K) (dynamic hand-out of K
iterations at a time, good for triangular work); reverse=True runs the iterations in reverse order
(the biggest triangle rows first).
"""
import ast
import copy
from swiftpack.transformation import Transformation
from swiftpack.loop_utils import loop_var, range_parts, find_loops, is_const, all_names, fresh, name, store, say
from swiftpack.dependence import carried


class ParallelizeLoop(Transformation):
    """Schedule entry: (ParallelizeLoop, {"loop_var": "i"}); options "occurrence", "chunksize", "reverse"."""

    def check_legality(self, tree, loop_var="i", occurrence=None, chunksize=None, reverse=False, verbose=True):
        loops = find_loops(tree, loop_var, occurrence)
        if not loops:
            say(verbose, f"    [ParallelizeLoop] no loop '{loop_var}'")
            return False
        for node, _, _ in loops:
            if range_parts(node) is None:
                say(verbose, f"    [ParallelizeLoop] loop '{loop_var}' does not iterate over range(...)")
                return False
            is_carried, reasons, reductions = carried(node)
            if is_carried:
                say(verbose, f"    [ParallelizeLoop] '{loop_var}' carries a dependence: {reasons[0]}")
                return False
            if reductions:
                say(verbose, f"    [ParallelizeLoop] '{loop_var}': reduction on {', '.join(sorted(reductions))} (handled by prange)")
        return True

    def apply(self, tree, loop_var="i", occurrence=None, chunksize=None, reverse=False, verbose=True):
        used = all_names(tree)
        for node, parent, _ in find_loops(tree, loop_var, occurrence):
            start, stop, step = range_parts(node)
            if is_const(start, 0) and is_const(step, 1) and not reverse:
                node.iter = ast.Call(func=name("prange"), args=[copy.deepcopy(stop)], keywords=[])
                how = "prange"
            else:
                t = fresh(f"__{loop_var}_it", used)
                span = ast.BinOp(left=copy.deepcopy(stop), op=ast.Sub(), right=copy.deepcopy(start))
                count = span if is_const(step, 1) else ast.BinOp(
                    left=ast.BinOp(left=span, op=ast.Add(), right=ast.BinOp(left=copy.deepcopy(step), op=ast.Sub(), right=ast.Constant(1))),
                    op=ast.FloorDiv(), right=copy.deepcopy(step))
                idx = name(t)
                if reverse:
                    total = fresh(f"__{loop_var}_count", used)
                    parent.insert(parent.index(node), ast.Assign(targets=[store(total)], value=count))
                    count = name(total)
                    idx = ast.BinOp(left=ast.BinOp(left=name(total), op=ast.Sub(), right=ast.Constant(1)), op=ast.Sub(), right=name(t))
                value = ast.BinOp(left=copy.deepcopy(start), op=ast.Add(),
                                  right=idx if is_const(step, 1) else ast.BinOp(left=idx, op=ast.Mult(), right=copy.deepcopy(step)))
                node.body = [ast.Assign(targets=[store(loop_var)], value=value)] + node.body
                node.target = store(t)
                node.iter = ast.Call(func=name("prange"), args=[count], keywords=[])
                how = "normalized to a unit-step prange" + (", reversed" if reverse else "")
            if chunksize:
                old = fresh("__old_chunksize", used)
                pos = parent.index(node)
                before = ast.Assign(targets=[store(old)], value=ast.Call(func=name("set_parallel_chunksize"),
                                                                         args=[ast.Constant(int(chunksize))], keywords=[]))
                after = ast.Expr(value=ast.Call(func=name("set_parallel_chunksize"), args=[name(old)], keywords=[]))
                parent[pos:pos + 1] = [before, node, after]
                how += f", chunksize {chunksize}"
            say(verbose, f"    [ParallelizeLoop] '{loop_var}' -> {how}")
        ast.fix_missing_locations(tree)
        return tree
