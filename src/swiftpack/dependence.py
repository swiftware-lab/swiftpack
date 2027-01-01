"""Dependence analysis for loop passes: affine subscripts, iteration ownership, privatization and reductions.

The DDG in ddg.py decides "is this loop variable present in the subscript?". That cannot tell that
`i` (a point loop) is owned by `i_tile`, that a scalar re-assigned at the top of every iteration is
private, or that `acc += ...` is a reduction. This module answers the questions the loop passes ask:

  * carried(L)          does loop L carry a dependence (may it run in parallel)?
  * directions(O, I)    for loops O (outer) and I (inner): can a dependence be '<' at O and '>' at I?
  * same_iteration(...) do two accesses provably touch the same element only in the same iteration?

Model. An access is an array reference X[e1, ..., ed] or a scalar name. A subscript dimension is
"affine" when it is c0 + sum(ck * vk) with integer constants. A loop L *owns* a group of variables
when equal values of those variables imply the same iteration of L:
  * {v} for L's own variable v,
  * {p} for a point loop p strip-mined from L (for p in range(L, min(L + T, ...))),
  * {a, b} jointly for a loop produced by LoopCollapse from loops a and b.
Two accesses to the same array are confined to one iteration of L when, for some owned group G,
every variable of G appears in the same dimension of both subscripts as exactly `v + c` (same c).
Different arrays are assumed not to alias (like C's `restrict`); scalars are analysed by upward-exposed
uses: a scalar written in L whose value is never read before being written in the same iteration is
private; one that is only updated as `s += e` / `s *= e` (and not read otherwise) is a reduction.
"""
import ast
from swiftpack.loop_utils import loop_var, range_parts, names_in

COLLAPSE_ATTR = "swiftpack_collapsed"


# ---------------------------------------------------------------- affine subscripts
def affine(expr):
    """Dict {var: coeff, None: const} for an affine integer expression, else None."""
    if isinstance(expr, ast.Constant) and isinstance(expr.value, int) and not isinstance(expr.value, bool):
        return {None: expr.value}
    if isinstance(expr, ast.Name):
        return {expr.id: 1, None: 0}
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.USub):
        a = affine(expr.operand)
        return None if a is None else {k: -v for k, v in a.items()}
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Sub)):
        a, b = affine(expr.left), affine(expr.right)
        if a is None or b is None:
            return None
        s = 1 if isinstance(expr.op, ast.Add) else -1
        out = dict(a)
        for k, v in b.items():
            out[k] = out.get(k, 0) + s * v
        return {k: v for k, v in out.items() if v != 0 or k is None}
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mult):
        a, b = affine(expr.left), affine(expr.right)
        if a is None or b is None:
            return None
        if set(a) == {None}:
            return {k: a[None] * v for k, v in b.items()}
        if set(b) == {None}:
            return {k: b[None] * v for k, v in a.items()}
    return None


def is_var_plus_const(dim, var):
    """`var + c` (coefficient exactly 1 on var, nothing else) -> c, else None."""
    a = affine(dim)
    if a is None:
        return None
    rest = {k: v for k, v in a.items() if k is not None}
    if rest == {var: 1}:
        return a.get(None, 0)
    return None


# ---------------------------------------------------------------- accesses
class Access:
    __slots__ = ("kind", "name", "dims", "write", "aug", "stmt", "top")

    def __init__(self, kind, name, dims, write, aug, stmt, top):
        self.kind, self.name, self.dims, self.write, self.aug, self.stmt, self.top = kind, name, dims, write, aug, stmt, top

    def __repr__(self):
        d = "" if self.dims is None else "[" + ", ".join(ast.unparse(x) for x in self.dims) + "]"
        return f"{'W' if self.write else 'R'}:{self.name}{d}"


def _subscript_base_dims(node):
    dims = []
    cur = node
    while isinstance(cur, ast.Subscript):
        sl = cur.slice
        if isinstance(sl, ast.Tuple):
            dims = list(sl.elts) + dims
        else:
            dims = [sl] + dims
        cur = cur.value
    if isinstance(cur, ast.Name):
        return cur.id, dims
    return None, dims


def collect_accesses(stmts):
    """All array and scalar accesses in a statement list (recursively), with the top-level statement index."""
    out = []

    def reads(expr, stmt, top):
        if expr is None:
            return
        for n in ast.walk(expr):
            if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Load):
                base, dims = _subscript_base_dims(n)
                if base is not None:
                    out.append(Access("array", base, dims, False, None, stmt, top))
            elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                out.append(Access("scalar", n.id, None, False, None, stmt, top))

    def target(t, stmt, top, aug=None):
        if isinstance(t, ast.Name):
            if aug is not None:
                out.append(Access("scalar", t.id, None, False, aug, stmt, top))
            out.append(Access("scalar", t.id, None, True, aug, stmt, top))
        elif isinstance(t, ast.Subscript):
            base, dims = _subscript_base_dims(t)
            for d in dims:
                reads(d, stmt, top)
            if base is not None:
                if aug is not None:
                    out.append(Access("array", base, dims, False, aug, stmt, top))
                out.append(Access("array", base, dims, True, aug, stmt, top))
        elif isinstance(t, (ast.Tuple, ast.List)):
            for e in t.elts:
                target(e, stmt, top, aug)

    def walk(stmts, top=None):
        for idx, st in enumerate(stmts):
            t = idx if top is None else top
            if isinstance(st, ast.Assign):
                reads(st.value, st, t)
                for tg in st.targets:
                    target(tg, st, t)
            elif isinstance(st, ast.AugAssign):
                reads(st.value, st, t)
                target(st.target, st, t, aug=type(st.op).__name__)
            elif isinstance(st, ast.For):
                reads(st.iter, st, t)
                walk(st.body, t)
                walk(st.orelse, t)
            elif isinstance(st, (ast.While, ast.If)):
                reads(st.test, st, t)
                walk(st.body, t)
                walk(st.orelse, t)
            else:
                reads(st, st, t)
    walk(stmts)
    return out


def inner_loop_vars(stmts):
    vs = set()
    for st in stmts:
        for n in ast.walk(st):
            v = loop_var(n)
            if v:
                vs.add(v)
    return vs


# ---------------------------------------------------------------- ownership
def owned_groups(loop):
    """Variable groups whose values identify one iteration of `loop` (see module docstring)."""
    v = loop_var(loop)
    groups = [frozenset([v])]
    collapsed = getattr(loop, COLLAPSE_ATTR, None)
    if collapsed:
        groups.append(frozenset(collapsed))
    frontier = [v]
    seen = {v}
    while frontier:
        tile = frontier.pop()
        for n in ast.walk(loop):
            if n is loop or not isinstance(n, ast.For):
                continue
            pv = loop_var(n)
            rp = range_parts(n)
            if pv is None or rp is None or pv in seen:
                continue
            start, stop, _ = rp
            if isinstance(start, ast.Name) and start.id == tile and tile in names_in(stop):
                groups.append(frozenset([pv]))
                seen.add(pv)
                frontier.append(pv)
    return groups


def same_iteration(groups, a, b):
    """True if accesses a and b (same array) can only touch the same element in the same iteration."""
    if a.dims is None or b.dims is None or len(a.dims) != len(b.dims):
        return False
    for g in groups:
        ok = True
        for var in g:
            hit = False
            for da, db in zip(a.dims, b.dims):
                ca, cb = is_var_plus_const(da, var), is_var_plus_const(db, var)
                if ca is not None and cb is not None and ca == cb:
                    hit = True
                    break
            if not hit:
                ok = False
                break
        if ok:
            return True
    return False


# ---------------------------------------------------------------- scalars
def _reads_of(expr):
    return {n.id for n in ast.walk(expr) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)} if expr is not None else set()


def exposed_uses(stmts, defined):
    """Scalars read before any definite write, walking `stmts` in order (loops may run zero times)."""
    defined = set(defined)
    exposed = set()
    for st in stmts:
        if isinstance(st, ast.Assign):
            exposed |= _reads_of(st.value) - defined
            for t in st.targets:
                if isinstance(t, ast.Subscript):
                    exposed |= _reads_of(t) - defined
            for t in st.targets:
                for n in ast.walk(t):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                        defined.add(n.id)
        elif isinstance(st, ast.AugAssign):
            exposed |= (_reads_of(st.value) | _reads_of(st.target)) - defined
            if isinstance(st.target, ast.Name) and st.target.id not in defined:
                exposed.add(st.target.id)
        elif isinstance(st, ast.For):
            exposed |= _reads_of(st.iter) - defined
            exposed |= exposed_uses(st.body, defined | {loop_var(st)})
            exposed |= exposed_uses(st.orelse, defined)
        elif isinstance(st, (ast.While, ast.If)):
            exposed |= _reads_of(st.test) - defined
            exposed |= exposed_uses(st.body, defined)
            exposed |= exposed_uses(st.orelse, defined)
        else:
            exposed |= _reads_of(st) - defined
    return exposed


def scalar_report(loop):
    """(private, reductions, carried) scalar sets for the body of `loop`."""
    v = loop_var(loop)
    body = loop.body
    accs = [a for a in collect_accesses(body) if a.kind == "scalar"]
    written = {a.name for a in accs if a.write}
    loopvars = inner_loop_vars(body) | {v}
    exposed = exposed_uses(body, {v})
    private, reductions, carried = set(), set(), set()
    for s in written - loopvars:
        if s not in exposed:
            private.add(s)
            continue
        writes = [a for a in accs if a.name == s and a.write]
        reads = [a for a in accs if a.name == s and not a.write]
        top_level_aug = all(a.aug in ("Add", "Mult", "Sub") and a.stmt in body for a in writes)
        only_self_reads = all(r.aug is not None and r.stmt in [w.stmt for w in writes] for r in reads)
        value_free = all(s not in _reads_of(w.stmt.value) for w in writes if isinstance(w.stmt, ast.AugAssign))
        if top_level_aug and only_self_reads and value_free:
            reductions.add(s)
        else:
            carried.add(s)
    return private, reductions, carried


# ---------------------------------------------------------------- queries used by passes
def carried(loop, allow_reductions=True):
    """(is_carried, reasons, reductions) for running `loop`'s iterations in any order / in parallel."""
    groups = owned_groups(loop)
    accs = collect_accesses(loop.body)
    reasons = []
    by_array = {}
    for a in accs:
        if a.kind == "array":
            by_array.setdefault(a.name, []).append(a)
    for arr, lst in by_array.items():
        writes = [a for a in lst if a.write]
        for w in writes:
            for b in lst:
                if not same_iteration(groups, w, b):
                    reasons.append(f"{w} vs {b} may touch the same element in different iterations of '{loop_var(loop)}'")
                    break
            if reasons and reasons[-1].startswith(str(w)):
                break
    private, reductions, carried_scalars = scalar_report(loop)
    for s in sorted(carried_scalars):
        reasons.append(f"scalar '{s}' is read before it is written in an iteration (carried across iterations)")
    if not allow_reductions:
        for s in sorted(reductions):
            reasons.append(f"scalar '{s}' is a reduction")
    return bool(reasons), reasons, reductions


def interchange_conflicts(outer, inner):
    """Reasons why swapping `outer` and `inner` could reverse a dependence (empty list = legal).

    For every pair of accesses to an array (at least one a write) inside `inner`, the direction at a
    loop is '=' when the pair is confined to one iteration of that loop, else unknown ('*'). Swapping
    is only unsafe when a dependence could be (<, >), which needs '*' at both loops.
    """
    go, gi = owned_groups(outer), owned_groups(inner)
    accs = [a for a in collect_accesses(inner.body) if a.kind == "array"]
    reasons = []
    for w in [a for a in accs if a.write]:
        for b in accs:
            if b.name != w.name:
                continue
            if not same_iteration(go, w, b) and not same_iteration(gi, w, b):
                reasons.append(f"{w} vs {b}: direction unknown at both '{loop_var(outer)}' and '{loop_var(inner)}'")
    _, _, carried_scalars = scalar_report(outer)
    for s in sorted(carried_scalars):
        reasons.append(f"scalar '{s}' carries a value across iterations")
    return reasons


def cross_dependences(groups_of_stmts, loop_vars_for_identity):
    """Reasons why statements in different groups depend on each other across iterations.

    `groups_of_stmts` is a list of statement lists in program order; `loop_vars_for_identity` are the
    loop variable groups that identify an iteration (used for distribution and fusion legality).
    """
    reasons = []
    accs = []
    for g, stmts in enumerate(groups_of_stmts):
        for a in collect_accesses(stmts):
            accs.append((g, a))
    for ga, a in accs:
        for gb, b in accs:
            if ga >= gb or a.name != b.name:
                continue
            if a.kind == "array" and (a.write or b.write):
                if not same_iteration(loop_vars_for_identity, a, b):
                    reasons.append(f"{a} (part {ga}) and {b} (part {gb}) may meet in different iterations")
            elif a.kind == "scalar" and (a.write or b.write):
                reasons.append(f"scalar '{a.name}' flows between part {ga} and part {gb}")
    return reasons
