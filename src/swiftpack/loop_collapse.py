"""LoopCollapse: turn two perfectly nested loops into one loop over their combined iteration space.

    rectangular                                   triangular (lower, v <= o)
    for o in range(n1):                           for o in range(n):
        for v in range(n2):                           for v in range(o + 1):
            body                                          body
  ->                                            ->
    for p in range(n1 * n2):                      for p in range(n * (n + 1) // 2):
        o = p // n2                                   o = int((sqrt(8p + 1) - 1) / 2)   # row of cell p
        v = p % n2                                    while (o + 1) * (o + 2) // 2 <= p: o += 1   # fix rounding
        body                                          while o * (o + 1) // 2 > p: o -= 1
                                                      v = p - o * (o + 1) // 2
                                                      body

Cell p of the triangle sits in row o where o(o+1)/2 <= p < (o+1)(o+2)/2, so o solves o^2 + o - 2p = 0.
Collapsing keeps the original iteration order, so on its own it is always legal; what it buys is ONE
loop with n(n+1)/2 equal-sized iterations, which a parallel loop can split evenly (OpenMP's collapse(2)).
Numba only parallelizes the outermost prange of a nest, so this is how (i, j) parallelism is expressed.
The new loop is tagged so the dependence analysis knows that (o, v) together identify one iteration.
"""
import ast
import copy
from swiftpack.transformation import Transformation
from swiftpack.loop_utils import loop_var, range_parts, names_in, find_loops, is_const, all_names, fresh, name, store, say
from swiftpack.dependence import affine, COLLAPSE_ATTR


def _shape(outer, inner):
    o, v = loop_var(outer), loop_var(inner)
    ro, ri = range_parts(outer), range_parts(inner)
    if ro is None or ri is None:
        return None, "both loops must iterate over range(...)"
    (o0, o1, os_), (v0, v1, vs) = ro, ri
    if not (is_const(os_, 1) and is_const(vs, 1)):
        return None, "steps must be 1"
    if not is_const(o0, 0):
        return None, "the outer loop must start at 0"
    if v in names_in(outer.iter):
        return None, "the outer bound uses the inner variable"
    if o not in names_in(inner.iter):
        return ("rect", o1, v0, v1), None
    a = affine(v1)
    if is_const(v0, 0) and a is not None and {k for k in a if k is not None} == {o} and a[o] == 1 and a.get(None, 0) == 1:
        return ("tri", o1), None
    return None, "only rectangular nests and the lower triangle (inner range(o + 1)) are supported"


class LoopCollapse(Transformation):
    """Schedule entry: (LoopCollapse, {"loops": ("i", "j")}), optional "occurrence", "new_var"."""

    def _pairs(self, tree, loops, occurrence):
        o, v = loops
        return [(n, n.body[0], p) for n, p, _ in find_loops(tree, o, occurrence)
                if len(n.body) == 1 and isinstance(n.body[0], ast.For) and loop_var(n.body[0]) == v]

    def check_legality(self, tree, loops=("i", "j"), occurrence=None, new_var="p", verbose=True):
        pairs = self._pairs(tree, loops, occurrence)
        if not pairs:
            say(verbose, f"    [LoopCollapse] no loop '{loops[0]}' whose only statement is loop '{loops[1]}'")
            return False
        for outer, inner, _ in pairs:
            shape, why = _shape(outer, inner)
            if shape is None:
                say(verbose, f"    [LoopCollapse] {why}")
                return False
        return True

    def apply(self, tree, loops=("i", "j"), occurrence=None, new_var="p", verbose=True):
        used = all_names(tree)
        for outer, inner, parent in self._pairs(tree, loops, occurrence):
            o, v = loops
            shape, _ = _shape(outer, inner)
            p = fresh(new_var, used)
            P = name(p)
            if shape[0] == "rect":
                _, n1, v0, v1 = shape
                width = ast.BinOp(left=copy.deepcopy(v1), op=ast.Sub(), right=copy.deepcopy(v0)) if not is_const(v0, 0) else copy.deepcopy(v1)
                total = ast.BinOp(left=copy.deepcopy(n1), op=ast.Mult(), right=width)
                head = [
                    ast.Assign(targets=[store(o)], value=ast.BinOp(left=P, op=ast.FloorDiv(), right=copy.deepcopy(width))),
                    ast.Assign(targets=[store(v)], value=ast.BinOp(left=copy.deepcopy(v0), op=ast.Add(),
                                                                   right=ast.BinOp(left=name(p), op=ast.Mod(), right=copy.deepcopy(width)))
                               if not is_const(v0, 0) else ast.BinOp(left=name(p), op=ast.Mod(), right=copy.deepcopy(width))),
                ]
                kind = "rectangular"
            else:
                n = shape[1]
                total = ast.parse(f"(N * (N + 1)) // 2", mode="eval").body
                total = _replace_name(total, "N", n)
                src = (f"{o} = int(((8.0 * {p} + 1.0) ** 0.5 - 1.0) / 2.0)\n"
                       f"while ({o} + 1) * ({o} + 2) // 2 <= {p}:\n    {o} += 1\n"
                       f"while {o} * ({o} + 1) // 2 > {p}:\n    {o} -= 1\n"
                       f"{v} = {p} - {o} * ({o} + 1) // 2\n")
                head = ast.parse(src).body
                kind = "triangular"
            new = ast.For(target=store(p), iter=ast.Call(func=name("range"), args=[total], keywords=[]),
                          body=head + inner.body, orelse=[], type_comment=None)
            setattr(new, COLLAPSE_ATTR, (o, v))
            parent[parent.index(outer)] = new
            say(verbose, f"    [LoopCollapse] ({o}, {v}) -> one loop over '{p}' ({kind})")
        ast.fix_missing_locations(tree)
        return tree


def _replace_name(expr, ident, repl):
    class R(ast.NodeTransformer):
        def visit_Name(self, n):
            return copy.deepcopy(repl) if n.id == ident else n
    return R().visit(expr)
