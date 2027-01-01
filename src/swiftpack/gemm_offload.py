"""TileGemmOffload: recognise a matrix-product reduction inside a tile and hand it to BLAS (np.dot).

Idiom recognition: inside a tile (j_tile loop > i point loop > j point loop) the reduction

    for k in range(K):
        t += c1 * X1[i, k] * Y1[j, k] + c2 * X2[i, k] * Y2[j, k] + ...

computes, for the whole tile at once, sum_r c_r * (X_r[i0:i1] @ Y_r[j0:j1].T)[i - i0, j - j0].
The pass computes those products once per tile with np.dot (which runs a tuned BLAS GEMM micro-kernel)
and replaces the k loop by a lookup:

    G0 = np.dot(X1[i0:i1], Y1[j0:j1].T); G1 = ...
    for i ...: for j ...:
        <pre>;  t += c1 * G0[i - i0, j - j0] + c2 * G1[i - i0, j - j0];  <post>

Factors indexed [x, k] use row slices (contiguous, no copy) and [k, x] column slices. A row slice
covers the whole k range, so the pass emits a runtime check that the array's k extent equals the loop
bound. zero_alloc=True preallocates one tile buffer per product outside the tile loop and lets np.dot
write into it (np.dot(a, b, out)), allocating only for ragged edge tiles.
"""
import ast
import copy
from swiftpack.transformation import Transformation
from swiftpack.loop_utils import (loop_var, range_parts, names_in, find_loops, is_const, all_names, fresh, name, store,
                                  substitute, say)
from swiftpack.dependence import affine


def _flatten(node, op):
    if isinstance(node, ast.BinOp) and isinstance(node.op, op):
        return _flatten(node.left, op) + _flatten(node.right, op)
    return [node]


def _dims(sub):
    sl = sub.slice
    return list(sl.elts) if isinstance(sl, ast.Tuple) else [sl]


def _terms(expr, i, j, k):
    """[(coeff_factors, (X, x_pos_of_k), (Y, y_pos_of_k))] or None if expr is not a sum of products."""
    out = []
    for term in _flatten(expr, ast.Add):
        coeff, xf, yf = [], None, None
        for f in _flatten(term, ast.Mult):
            if isinstance(f, ast.Subscript) and isinstance(f.value, ast.Name):
                d = _dims(f)
                ids = [x.id if isinstance(x, ast.Name) else None for x in d]
                if len(d) == 2 and k in ids and (i in ids or j in ids) and None not in ids:
                    kpos = ids.index(k)
                    other = ids[1 - kpos]
                    if other == i and xf is None:
                        xf = (f.value.id, kpos)
                        continue
                    if other == j and yf is None:
                        yf = (f.value.id, kpos)
                        continue
                return None
            if names_in(f) & {i, j, k}:
                return None
            coeff.append(f)
        if xf is None or yf is None:
            return None
        out.append((coeff, xf, yf))
    return out


def _tile_size(stop, var):
    """T from a point-loop stop `min(var + T, ...)` or `var + T`."""
    cand = stop.args[0] if isinstance(stop, ast.Call) and isinstance(stop.func, ast.Name) and stop.func.id == "min" and stop.args else stop
    a = affine(cand)
    if a and {key for key in a if key is not None} == {var} and a[var] == 1:
        return a.get(None, 0)
    return None


class TileGemmOffload(Transformation):
    """Schedule entry: (TileGemmOffload, {"tile_loop": "j_tile", "point_loops": ("i", "j"),
    "reduction_loop": "k", "zero_alloc": False})."""

    def _sites(self, tree, tile_loop, point_loops, reduction_loop):
        i, j = point_loops
        sites = []
        for jt, parent, _ in find_loops(tree, tile_loop):
            if not (len(jt.body) == 1 and isinstance(jt.body[0], ast.For) and loop_var(jt.body[0]) == i):
                continue
            il = jt.body[0]
            if not (len(il.body) == 1 and isinstance(il.body[0], ast.For) and loop_var(il.body[0]) == j):
                continue
            jl = il.body[0]
            ks = [s for s in jl.body if isinstance(s, ast.For) and loop_var(s) == reduction_loop]
            if len(ks) != 1:
                continue
            kl = ks[0]
            if len(kl.body) != 1 or not (isinstance(kl.body[0], ast.AugAssign) and isinstance(kl.body[0].op, ast.Add)
                                         and isinstance(kl.body[0].target, ast.Name)):
                continue
            ri, rj, rk = range_parts(il), range_parts(jl), range_parts(kl)
            if None in (ri, rj, rk) or not all(is_const(r[2], 1) for r in (ri, rj, rk)) or not is_const(rk[0], 0):
                continue
            if i in names_in(rj[0]) or {i, j} & names_in(kl.iter):
                continue
            terms = _terms(kl.body[0].value, i, j, reduction_loop)
            if not terms:
                continue
            sites.append((jt, parent, il, jl, kl, terms))
        return sites

    def check_legality(self, tree, tile_loop="j_tile", point_loops=("i", "j"), reduction_loop="k", zero_alloc=False, verbose=True):
        if not self._sites(tree, tile_loop, point_loops, reduction_loop):
            say(verbose, f"    [TileGemmOffload] no '{tile_loop}' > {point_loops} > '{reduction_loop}' nest whose reduction is a sum of products X[i,k]*Y[j,k]")
            return False
        return True

    def apply(self, tree, tile_loop="j_tile", point_loops=("i", "j"), reduction_loop="k", zero_alloc=False, verbose=True):
        i, j = point_loops
        used = all_names(tree)
        for jt, parent, il, jl, kl, terms in self._sites(tree, tile_loop, point_loops, reduction_loop):
            i0, i1e, _ = range_parts(il)
            j0, j1e, _ = range_parts(jl)
            K = range_parts(kl)[1]
            n_i0, n_i1, n_j0, n_j1 = (fresh(s, used) for s in ("__i0", "__i1", "__j0", "__j1"))
            head = [ast.Assign(targets=[store(n_i0)], value=copy.deepcopy(i0)),
                    ast.Assign(targets=[store(n_i1)], value=copy.deepcopy(i1e)),
                    ast.Assign(targets=[store(n_j0)], value=copy.deepcopy(j0)),
                    ast.Assign(targets=[store(n_j1)], value=substitute(j1e, {i: ast.BinOp(left=name(n_i1), op=ast.Sub(), right=ast.Constant(1))}))]
            checks, gnames, lookup, seen_checks = [], [], [], set()
            TI, TJ = _tile_size(i1e, ast.unparse(i0)), _tile_size(j1e, ast.unparse(j0))
            use_buffers = zero_alloc and TI and TJ
            buffers = []
            for r, (coeff, (X, xk), (Y, yk)) in enumerate(terms):
                for arr, kpos in ((X, xk), (Y, yk)):
                    chk = f"if {arr}.shape[{kpos}] != {ast.unparse(K)}:\n    raise ValueError('TileGemmOffload: k extent of {arr} differs from the loop bound')"
                    if chk not in seen_checks:
                        seen_checks.add(chk)
                        checks.append(ast.parse(chk).body[0])
                xs = f"{X}[{n_i0}:{n_i1}]" if xk == 1 else f"{X}[:, {n_i0}:{n_i1}].T"
                ys = f"{Y}[{n_j0}:{n_j1}].T" if yk == 1 else f"{Y}[:, {n_j0}:{n_j1}]"
                g = fresh(f"__gemm{r}", used)
                gnames.append(g)
                if use_buffers:
                    buf = fresh(f"__tilebuf{r}", used)
                    buffers.append(ast.parse(f"{buf} = np.empty(({TI}, {TJ}))").body[0])
                    head += ast.parse(f"if {n_i1} - {n_i0} == {TI} and {n_j1} - {n_j0} == {TJ}:\n"
                                      f"    {g} = {buf}\nelse:\n    {g} = np.empty(({n_i1} - {n_i0}, {n_j1} - {n_j0}))\n"
                                      f"np.dot({xs}, {ys}, {g})").body
                else:
                    head += ast.parse(f"{g} = np.dot({xs}, {ys})").body
                ref = ast.parse(f"{g}[{i} - {n_i0}, {j} - {n_j0}]", mode="eval").body
                part = ref
                for c in coeff:
                    part = ast.BinOp(left=copy.deepcopy(c), op=ast.Mult(), right=part)
                lookup.append(part)
            total = lookup[0]
            for part in lookup[1:]:
                total = ast.BinOp(left=total, op=ast.Add(), right=part)
            red = kl.body[0]
            jl.body[jl.body.index(kl)] = ast.AugAssign(target=copy.deepcopy(red.target), op=ast.Add(), value=total)
            jt.body = head + jt.body
            pos = parent.index(jt)
            parent[pos:pos] = buffers
            # shape checks run once, before the top-level statement that holds the nest (a raise inside a
            # prange body keeps Numba from optimizing the parallel loop)
            fn = next((f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)), None)
            host = fn.body if fn is not None else (tree.body if isinstance(tree, ast.Module) else None)
            if host is not None:
                top = next(st for st in host if any(nd is jt for nd in ast.walk(st)))
                at = host.index(top)
                host[at:at] = [c for c in checks if ast.dump(c) not in {ast.dump(h) for h in host}]
            say(verbose, f"    [TileGemmOffload] {len(terms)} product(s) per tile sent to np.dot"
                + (" into preallocated buffers" if use_buffers else ""))
        ast.fix_missing_locations(tree)
        return tree
