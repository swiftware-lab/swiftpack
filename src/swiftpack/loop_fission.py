"""LoopDistribution (fission) and LoopFusion.

LoopDistribution splits `for v in R: S1; S2; ...` into `for v in R: S1` followed by `for v in R: S2`
(one loop per top-level statement). It is legal when no dependence flows between the parts across
different iterations: then every value a later part reads was produced by an earlier part in the same
iteration, and running all of part 1 first keeps it available.

LoopFusion is the inverse: two adjacent loops with the same variable and the same range become one.
It is legal under the same condition (the second loop never needs a value the first loop produces in a
later iteration).
"""
import ast
import copy
from swiftpack.transformation import Transformation
from swiftpack.loop_utils import loop_var, find_loops, say
from swiftpack.dependence import cross_dependences, owned_groups


class LoopDistribution(Transformation):
    """Schedule entry: (LoopDistribution, {"loop_var": "i"}), optional "occurrence"."""

    def _targets(self, tree, var, occurrence):
        return [(n, p, i) for n, p, i in find_loops(tree, var, occurrence) if len(n.body) > 1 and not n.orelse]

    def check_legality(self, tree, loop_var="i", occurrence=None, verbose=True):
        targets = self._targets(tree, loop_var, occurrence)
        if not targets:
            say(verbose, f"    [LoopDistribution] no loop '{loop_var}' with more than one statement")
            return False
        for node, _, _ in targets:
            reasons = cross_dependences([[s] for s in node.body], owned_groups(node))
            if reasons:
                say(verbose, "    [LoopDistribution] " + reasons[0])
                return False
        return True

    def apply(self, tree, loop_var="i", occurrence=None, verbose=True):
        # process from the last match so earlier parent indices stay valid
        for node, parent, idx in reversed(self._targets(tree, loop_var, occurrence)):
            pieces = []
            for st in node.body:
                piece = ast.For(target=copy.deepcopy(node.target), iter=copy.deepcopy(node.iter),
                                body=[st], orelse=[], type_comment=None)
                pieces.append(piece)
            pos = parent.index(node)
            parent[pos:pos + 1] = pieces
            say(verbose, f"    [LoopDistribution] '{loop_var}' split into {len(pieces)} loops")
        ast.fix_missing_locations(tree)
        return tree


class LoopFusion(Transformation):
    """Fuse each loop named `loop_var` with the loop right after it if both have the same range.

    Schedule entry: (LoopFusion, {"loop_var": "j"}), optional "occurrence" (of the first loop).
    """

    def _pairs(self, tree, var, occurrence):
        pairs = []
        for node, parent, idx in find_loops(tree, var, occurrence):
            if idx + 1 < len(parent):
                nxt = parent[idx + 1]
                if isinstance(nxt, ast.For) and loop_var(nxt) == var and \
                        ast.dump(nxt.iter) == ast.dump(node.iter) and not node.orelse and not nxt.orelse:
                    pairs.append((node, nxt, parent))
        return pairs

    def check_legality(self, tree, loop_var="j", occurrence=None, verbose=True):
        pairs = self._pairs(tree, loop_var, occurrence)
        if not pairs:
            say(verbose, f"    [LoopFusion] no two adjacent '{loop_var}' loops with identical ranges")
            return False
        for first, second, _ in pairs:
            reasons = cross_dependences([first.body, second.body], [frozenset([loop_var])])
            if reasons:
                say(verbose, "    [LoopFusion] " + reasons[0])
                return False
        return True

    def apply(self, tree, loop_var="j", occurrence=None, verbose=True):
        for first, second, parent in reversed(self._pairs(tree, loop_var, occurrence)):
            first.body = first.body + second.body
            parent.remove(second)
            say(verbose, f"    [LoopFusion] fused two '{loop_var}' loops")
        ast.fix_missing_locations(tree)
        return tree
