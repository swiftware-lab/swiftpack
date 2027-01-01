"""Small AST helpers shared by the loop passes (finding loops, reading range() bounds, substituting names)."""
import ast
import copy


def loop_var(node):
    """Name of a `for` loop's variable, or None if the target is not a plain name."""
    if isinstance(node, ast.For) and isinstance(node.target, ast.Name):
        return node.target.id
    return None


def range_parts(node):
    """(start, stop, step) AST nodes of `for v in range(...)` / `prange(...)`, or None."""
    it = node.iter
    if not (isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id in ("range", "prange")):
        return None
    a = it.args
    if len(a) == 1:
        return ast.Constant(0), a[0], ast.Constant(1)
    if len(a) == 2:
        return a[0], a[1], ast.Constant(1)
    if len(a) == 3:
        return a[0], a[1], a[2]
    return None


def is_const(node, value=None):
    return isinstance(node, ast.Constant) and (value is None or node.value == value)


def make_range(start, stop, step=None, func="range"):
    args = [start, stop] if step is None or is_const(step, 1) else [start, stop, step]
    if is_const(start, 0) and len(args) == 2:
        args = [stop]
    return ast.Call(func=ast.Name(id=func, ctx=ast.Load()), args=args, keywords=[])


def names_in(node):
    """Every identifier read or written anywhere inside `node`."""
    if node is None:
        return set()
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def substitute(node, mapping):
    """Deep copy of `node` with loads of the names in `mapping` replaced by copies of the given expressions."""
    class Sub(ast.NodeTransformer):
        def visit_Name(self, n):
            if isinstance(n.ctx, ast.Load) and n.id in mapping:
                return copy.deepcopy(mapping[n.id])
            return n
    return Sub().visit(copy.deepcopy(node))


def rename(node, mapping):
    """Deep copy of `node` with every load AND store of the names in `mapping` renamed."""
    class Ren(ast.NodeTransformer):
        def visit_Name(self, n):
            if n.id in mapping:
                return ast.copy_location(ast.Name(id=mapping[n.id], ctx=n.ctx), n)
            return n
    return Ren().visit(copy.deepcopy(node))


def plus(expr, k):
    """expr + k as an AST (k an int); expr itself when k == 0."""
    if k == 0:
        return copy.deepcopy(expr)
    if k < 0:
        return ast.BinOp(left=copy.deepcopy(expr), op=ast.Sub(), right=ast.Constant(-k))
    return ast.BinOp(left=copy.deepcopy(expr), op=ast.Add(), right=ast.Constant(k))


def name(identifier):
    return ast.Name(id=identifier, ctx=ast.Load())


def store(identifier):
    return ast.Name(id=identifier, ctx=ast.Store())


def body_lists(tree):
    """Yield (owner_node, field_name, list) for every statement list in the tree (bodies and orelse blocks)."""
    for node in ast.walk(tree):
        for field in ("body", "orelse", "finalbody"):
            stmts = getattr(node, field, None)
            if isinstance(stmts, list) and stmts and isinstance(stmts[0], ast.stmt):
                yield node, field, stmts


def find_loops(tree, var, occurrence=None):
    """All `for var in ...` loops in pre-order, each as (loop_node, parent_list, index_in_parent).

    occurrence=None selects every match (the behaviour of the original swiftpack passes, which select
    loops by name); an int selects one match, negative numbers count from the end (-1 = last).
    """
    found = []

    def walk(stmts):
        for idx, st in enumerate(stmts):
            if isinstance(st, ast.For) and loop_var(st) == var:
                found.append((st, stmts, idx))
            for field in ("body", "orelse"):
                sub = getattr(st, field, None)
                if isinstance(sub, list):
                    walk(sub)

    if isinstance(tree, ast.Module):
        walk(tree.body)
    elif isinstance(tree, list):
        walk(tree)
    else:
        walk([tree])
    if occurrence is None:
        return found
    try:
        return [found[occurrence]]
    except IndexError:
        return []


def fresh(prefix, used):
    """A new identifier `prefix`, `prefix_1`, ... not in `used`; it is added to `used`."""
    cand, k = prefix, 1
    while cand in used:
        cand = f"{prefix}_{k}"
        k += 1
    used.add(cand)
    return cand


def all_names(tree):
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | \
           {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)} | \
           {a.arg for a in ast.walk(tree) if isinstance(a, ast.arg)}


def say(verbose, msg):
    if verbose:
        print(msg)
