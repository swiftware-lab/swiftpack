"""ScalarReplacement: keep an array element that a loop accumulates into in a scalar (a register).

    for k in range(m):                      t = C[i, j] * beta          # (absorbed C[i, j] *= beta)
        C[i, j] += e(k)            ->       for k in range(m):
                                                t += e(k)
                                            C[i, j] = t

Conditions: the statement is `X[s] op= e` directly in the loop body, the subscript s does not change
inside the loop (no variable owned by the loop), and X is not accessed anywhere else in the loop
(so nothing can observe the delayed store). If the statement right before the loop updates the same
element (`X[s] op2= e0` or `X[s] = e0`), it is folded into the initial load: the store it does would be
overwritten by the final `X[s] = t` anyway. This is Bentley's "hoisting"/"caching" applied by a compiler.
"""
import ast
import copy
from swiftpack.transformation import Transformation
from swiftpack.loop_utils import find_loops, names_in, all_names, fresh, name, store, say
from swiftpack.dependence import owned_groups, collect_accesses


def _subscript_key(node):
    return ast.dump(node)


class ScalarReplacement(Transformation):
    """Schedule entry: (ScalarReplacement, {"loop_var": "k"}), optional "occurrence"."""

    def _candidates(self, tree, var, occurrence):
        out = []
        for loop, parent, idx in find_loops(tree, var, occurrence):
            owned = set().union(*owned_groups(loop))
            assigned_inside = {n.id for n in ast.walk(loop) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
            for st in loop.body:
                if not (isinstance(st, ast.AugAssign) and isinstance(st.target, ast.Subscript)
                        and isinstance(st.target.value, ast.Name)):
                    continue
                arr = st.target.value.id
                if names_in(st.target.slice) & (owned | assigned_inside):
                    continue
                others = [a for a in collect_accesses(loop.body) if a.kind == "array" and a.name == arr and a.stmt is not st]
                if others or arr in names_in(st.value):
                    continue
                out.append((loop, parent, st))
        return out

    def check_legality(self, tree, loop_var="k", occurrence=None, verbose=True):
        if not self._candidates(tree, loop_var, occurrence):
            say(verbose, f"    [ScalarReplacement] no 'X[s] op= e' in a '{loop_var}' loop with s invariant and X used only there")
            return False
        return True

    def apply(self, tree, loop_var="k", occurrence=None, verbose=True):
        used = all_names(tree)
        for loop, parent, st in self._candidates(tree, loop_var, occurrence):
            arr = st.target.value.id
            tmp = fresh(f"__sr_{arr}", used)
            elem_load = copy.deepcopy(st.target)
            elem_load.ctx = ast.Load()
            init = elem_load
            pos = parent.index(loop)
            absorbed = None
            if pos > 0:
                prev = parent[pos - 1]
                if isinstance(prev, ast.AugAssign) and _subscript_key(prev.target) == _subscript_key(st.target):
                    init = ast.BinOp(left=elem_load, op=copy.deepcopy(prev.op), right=copy.deepcopy(prev.value))
                    absorbed = prev
                elif isinstance(prev, ast.Assign) and len(prev.targets) == 1 and \
                        _subscript_key(prev.targets[0]) == _subscript_key(st.target):
                    init = copy.deepcopy(prev.value)
                    absorbed = prev
            load = ast.Assign(targets=[store(tmp)], value=init)
            new_stmt = ast.AugAssign(target=store(tmp), op=copy.deepcopy(st.op), value=st.value)
            loop.body[loop.body.index(st)] = new_stmt
            back_target = copy.deepcopy(st.target)
            back_target.ctx = ast.Store()
            write_back = ast.Assign(targets=[back_target], value=name(tmp))
            if absorbed is not None:
                parent.remove(absorbed)
                pos = parent.index(loop)
            parent[pos:pos + 1] = [load, loop, write_back]
            say(verbose, f"    [ScalarReplacement] {ast.unparse(st.target)} kept in '{tmp}' across loop '{loop_var}'"
                + (" (absorbed the preceding update)" if absorbed is not None else ""))
        ast.fix_missing_locations(tree)
        return tree
