"""RegisterBlocking: unroll-and-jam two loops around a reduction to build a micro-kernel.

Input shape (after ScalarReplacement):

    for o in range(o0, o1):
        for v in range(v0, v1(o)):
            t = init(o, v)                # pre statements
            for k in range(...):
                t += e(o, v, k)           # reduction body
            X[o, v] = t                   # post statements

Output for factors (U, W): the o loop steps by U, the v loop by W, and the U x W cells of a block are
computed together, each with its own copy of the scalars (t_0_0 ... t_3_1 for 4 x 2), in ONE k loop:
every A[o + r, k] / A[v + c, k] loaded in an iteration is now reused by W / U cells from registers
instead of being reloaded (4 x 2: 12 loads feed 16 multiply-adds instead of 4 loads per 2).

    for o in range(o0, o1, U):
        for v in range(v0, v1(min(o + U, o1) - 1), W):
            if o + U <= o1 and v + W <= v1(o + U - 1):        # full block: the jammed micro-kernel
                t_r_c = init(o + r, v + c)          (all r, c)
                for k in ...: t_r_c += e(o + r, v + c, k)
                if v + c < v1(o + r): X[o + r, v + c] = t_r_c   # skip cells outside a triangle
            else:                                              # edge block: the original code, cell by cell
                for oo in range(o, min(o + U, o1)):
                    for vv in range(v, min(v + W, v1(oo))): original body

The guard on the stores lets one block straddle the diagonal of a triangular nest; full blocks only
read indices below the largest bound of the block, so they stay inside the arrays.
"""
import ast
import copy
from swiftpack.transformation import Transformation
from swiftpack.dependence import interchange_conflicts
from swiftpack.loop_utils import (loop_var, range_parts, names_in, find_loops, is_const, all_names, fresh, name,
                                  store, substitute, rename, plus, make_range, say)


def _check(outer, inner):
    o, v = loop_var(outer), loop_var(inner)
    ro, ri = range_parts(outer), range_parts(inner)
    if ro is None or ri is None:
        return "both loops must iterate over range(...)"
    if not (is_const(ro[2], 1) and is_const(ri[2], 1)):
        return "both loops must have step 1"
    if o in names_in(ri[0]):
        return f"the start of '{v}' must not depend on '{o}'"
    fors = [s for s in inner.body if isinstance(s, ast.For)]
    if len(fors) != 1:
        return f"the body of '{v}' must contain exactly one (reduction) loop"
    others = [s for s in inner.body if not isinstance(s, ast.For)]
    if any(not isinstance(s, (ast.Assign, ast.AugAssign, ast.Expr)) for s in others):
        return "statements around the reduction loop must be simple assignments"
    k = fors[0]
    if any(isinstance(s, (ast.For, ast.While, ast.If)) for s in k.body):
        return "the reduction loop body must be straight-line code"
    if {o, v} & names_in(k.iter):
        return "the reduction loop bounds must not depend on the blocked loops"
    return None


class RegisterBlocking(Transformation):
    """Schedule entry: (RegisterBlocking, {"loops": ("i", "j"), "factors": (4, 2)}), optional "occurrence"."""

    def _pairs(self, tree, loops, occurrence):
        o, v = loops
        return [(n, n.body[0]) for n, _, _ in find_loops(tree, o, occurrence)
                if len(n.body) == 1 and isinstance(n.body[0], ast.For) and loop_var(n.body[0]) == v]

    def check_legality(self, tree, loops=("i", "j"), factors=(4, 2), occurrence=None, verbose=True):
        pairs = self._pairs(tree, loops, occurrence)
        if not pairs:
            say(verbose, f"    [RegisterBlocking] no loop '{loops[0]}' whose only statement is loop '{loops[1]}'")
            return False
        for outer, inner in pairs:
            why = _check(outer, inner)
            if why:
                say(verbose, f"    [RegisterBlocking] {why}")
                return False
        # Jamming reorders iterations of o relative to v; that is an interchange of the two loops
        # inside each block, so it needs the same dependence condition.
        for outer, inner in pairs:
            c = interchange_conflicts(outer, inner)
            if c:
                say(verbose, f"    [RegisterBlocking] {c[0]}")
                return False
        return True

    def apply(self, tree, loops=("i", "j"), factors=(4, 2), occurrence=None, verbose=True):
        U, W = factors
        used = all_names(tree)
        for outer, inner in self._pairs(tree, loops, occurrence):
            o, v = loops
            o0, o1, _ = range_parts(outer)
            v0, v1, _ = range_parts(inner)
            k = [s for s in inner.body if isinstance(s, ast.For)][0]
            kpos = inner.body.index(k)
            pre, post = inner.body[:kpos], inner.body[kpos + 1:]
            kvar = loop_var(k)
            scalars = sorted({n.id for s in inner.body for n in ast.walk(s)
                              if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)} - {kvar})

            def stop_at(expr):
                return substitute(v1, {o: expr})

            cells = [(r, c) for r in range(U) for c in range(W)]
            names = {(r, c): {s: fresh(f"{s}_{r}_{c}", used) for s in scalars} for r, c in cells}

            def cell_copy(stmt, r, c):
                s = substitute(stmt, {o: plus(name(o), r), v: plus(name(v), c)})
                return rename(s, names[(r, c)])

            fast = []
            for r, c in cells:
                fast += [cell_copy(s, r, c) for s in pre]
            kbody = [cell_copy(s, r, c) for r, c in cells for s in k.body]
            fast.append(ast.For(target=copy.deepcopy(k.target), iter=copy.deepcopy(k.iter), body=kbody, orelse=[], type_comment=None))
            for r, c in cells:
                guard = ast.Compare(left=plus(name(v), c), ops=[ast.Lt()], comparators=[stop_at(plus(name(o), r))])
                fast.append(ast.If(test=guard, body=[cell_copy(s, r, c) for s in post], orelse=[]))

            oo, vv = fresh(f"__{o}_cell", used), fresh(f"__{v}_cell", used)
            last_o = ast.Call(func=name("min"), args=[plus(name(o), U), copy.deepcopy(o1)], keywords=[])
            slow_body = [substitute(s, {o: name(oo), v: name(vv)}) for s in inner.body]
            slow = [ast.For(target=store(oo), iter=make_range(name(o), last_o),
                            body=[ast.For(target=store(vv),
                                          iter=make_range(name(v), ast.Call(func=name("min"), args=[plus(name(v), W), stop_at(name(oo))], keywords=[])),
                                          body=slow_body, orelse=[], type_comment=None)],
                            orelse=[], type_comment=None)]

            full = ast.BoolOp(op=ast.And(), values=[
                ast.Compare(left=plus(name(o), U), ops=[ast.LtE()], comparators=[copy.deepcopy(o1)]),
                ast.Compare(left=plus(name(v), W), ops=[ast.LtE()], comparators=[stop_at(plus(name(o), U - 1))])])
            block = ast.If(test=full, body=fast, orelse=slow)

            v_max = stop_at(ast.BinOp(left=copy.deepcopy(last_o), op=ast.Sub(), right=ast.Constant(1)))
            inner.iter = make_range(copy.deepcopy(v0), v_max, ast.Constant(W))
            inner.body = [block]
            outer.iter = make_range(copy.deepcopy(o0), copy.deepcopy(o1), ast.Constant(U))
            say(verbose, f"    [RegisterBlocking] ({o}, {v}) blocked {U} x {W}: {U * W} accumulators per '{kvar}' iteration")
        ast.fix_missing_locations(tree)
        return tree
