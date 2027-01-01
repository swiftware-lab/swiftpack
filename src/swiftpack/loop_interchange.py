"""LoopInterchange: swap two perfectly nested loops, rewriting their bounds when needed.

The original LoopExchange swaps the two loop *variable names* and leaves the range(...) calls in
place. That is only correct when both loops have the same bounds. LoopInterchange moves the whole
loop headers and handles three shapes:

  (a) independent bounds    neither range mentions the other loop's variable: swap the headers.
  (b) triangular nests      for o in range(lo, hi): for v in range(o + c)        (v <= o + c - 1)
                            for o in range(lo, hi): for v in range(o + c, hi2)   (v >= o + c)
                            are rewritten with the classic bound transformation, e.g.
                            for i in range(n): for j in range(i + 1)  ->  for j in range(n): for i in range(j, n)
  (c) tile hoisting         for o in range(lo, hi): for t in range(s, o + c, T)  where t is a tile loop
                            from LoopTiling (its point loop re-clips to o + c). The tile loop moves out
                            with stop hi - 1 + c; iterations past the original bound are empty.

Legality comes from dependence.interchange_conflicts: a swap is refused only if some dependence could
have direction (<, >) at the two loops.
"""
import ast
import copy
from swiftpack.transformation import Transformation
from swiftpack.loop_utils import loop_var, range_parts, names_in, find_loops, make_range, plus, name, is_const, say
from swiftpack.dependence import affine, interchange_conflicts


def _plan(outer, inner):
    """Return (new_outer_iter, new_inner_iter, kind) or (None, reason)."""
    o, v = loop_var(outer), loop_var(inner)
    ro, ri = range_parts(outer), range_parts(inner)
    if ro is None or ri is None:
        return None, "both loops must iterate over range(...)"
    o_start, o_stop, o_step = ro
    v_start, v_stop, v_step = ri
    if v in names_in(outer.iter):
        return None, f"the outer bounds use '{v}'"
    inner_uses_outer = o in names_in(inner.iter)
    if not inner_uses_outer:
        return (copy.deepcopy(inner.iter), copy.deepcopy(outer.iter), "independent bounds"), None
    if not (is_const(o_step, 1) and is_const(v_step, 1)):
        # tile loop with a non-unit step: case (c)
        pass
    a_stop = affine(v_stop)
    a_start = affine(v_start)
    # (b1) for v in range(s, o + c)  with s free of o
    if is_const(v_step, 1) and is_const(o_step, 1) and o not in names_in(v_start) and a_stop is not None \
            and set(k for k in a_stop if k is not None) == {o} and a_stop[o] == 1 and not v.endswith("_tile"):
        c = a_stop.get(None, 0)
        new_outer = make_range(copy.deepcopy(v_start), plus(o_stop, c - 1))
        lo_expr = plus(name(v), 1 - c)
        if is_const(o_start, 0) and c >= 1:
            start = lo_expr if c == 1 else ast.Call(func=name("max"), args=[ast.Constant(0), lo_expr], keywords=[])
        else:
            start = ast.Call(func=name("max"), args=[copy.deepcopy(o_start), lo_expr], keywords=[])
        new_inner = make_range(start, copy.deepcopy(o_stop))
        return (new_outer, new_inner, "triangular (v < o + c)"), None
    # (b2) for v in range(o + c, e)  with e free of o
    if is_const(v_step, 1) and is_const(o_step, 1) and o not in names_in(v_stop) and a_start is not None \
            and set(k for k in a_start if k is not None) == {o} and a_start[o] == 1:
        c = a_start.get(None, 0)
        new_outer = make_range(plus(o_start, c), copy.deepcopy(v_stop))
        hi_expr = plus(name(v), 1 - c)
        if ast.dump(o_stop) == ast.dump(v_stop) and c == 0:
            stop = hi_expr
        else:
            stop = ast.Call(func=name("min"), args=[copy.deepcopy(o_stop), hi_expr], keywords=[])
        new_inner = make_range(copy.deepcopy(o_start), stop)
        return (new_outer, new_inner, "triangular (v >= o + c)"), None
    # (c) tile loop whose stop grows with o: hoist it, its point loop clips the excess
    if v.endswith("_tile") and is_const(o_step, 1) and o not in names_in(v_start) and a_stop is not None \
            and set(k for k in a_stop if k is not None) == {o} and a_stop[o] == 1:
        c = a_stop.get(None, 0)
        point = inner.body[0] if len(inner.body) == 1 and isinstance(inner.body[0], ast.For) else None
        pr = range_parts(point) if point is not None else None
        if pr is None or not (isinstance(pr[0], ast.Name) and pr[0].id == v and o in names_in(pr[1])):
            return None, f"'{v}' looks like a tile loop but its point loop does not re-check the bound on '{o}'"
        new_outer = make_range(copy.deepcopy(v_start), plus(o_stop, c - 1), copy.deepcopy(v_step))
        return (new_outer, copy.deepcopy(outer.iter), "tile hoisting"), None
    return None, f"the bounds of '{v}' depend on '{o}' in a form this pass does not rewrite"


class LoopInterchange(Transformation):
    """Swap `outer` with the loop `inner` directly inside it.

    Schedule entry: (LoopInterchange, {"loops": ("k", "j")}); optional "occurrence" (int, -1 = last)
    picks one of several loops named `outer`; by default every matching pair is interchanged.
    """

    def _pairs(self, tree, loops, occurrence):
        o, v = loops
        pairs = []
        for node, parent, idx in find_loops(tree, o, occurrence):
            if len(node.body) == 1 and isinstance(node.body[0], ast.For) and loop_var(node.body[0]) == v:
                pairs.append((node, node.body[0]))
        return pairs

    def check_legality(self, tree, loops=("j", "k"), occurrence=None, verbose=True):
        pairs = self._pairs(tree, loops, occurrence)
        if not pairs:
            say(verbose, f"    [LoopInterchange] no loop '{loops[0]}' with '{loops[1]}' as its only statement")
            return False
        for outer, inner in pairs:
            plan, why = _plan(outer, inner)
            if plan is None:
                say(verbose, f"    [LoopInterchange] {why}")
                return False
            conflicts = interchange_conflicts(outer, inner)
            if conflicts:
                say(verbose, "    [LoopInterchange] " + conflicts[0])
                return False
        return True

    def apply(self, tree, loops=("j", "k"), occurrence=None, verbose=True):
        for outer, inner in self._pairs(tree, loops, occurrence):
            (new_outer_iter, new_inner_iter, kind), _ = _plan(outer, inner)
            o, v = loop_var(outer), loop_var(inner)
            outer.target, inner.target = ast.Name(id=v, ctx=ast.Store()), ast.Name(id=o, ctx=ast.Store())
            outer.iter, inner.iter = new_outer_iter, new_inner_iter
            say(verbose, f"    [LoopInterchange] {o},{v} -> {v},{o} ({kind})")
        ast.fix_missing_locations(tree)
        return tree
