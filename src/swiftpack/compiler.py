import ast
import inspect
import textwrap
from typing import Any, Dict, List, Tuple, Type
import numpy as np
from numba import njit, prange, set_parallel_chunksize

from swiftpack.scheduler import Scheduler, AutoTileAndParallelizeScheduler, StaticScheduler



# ===========================================================================
# 4. Pipeline Execution & Legality Engine
# ===========================================================================

class TransformationPipeline:
    """Executes a schedule plan, enforcing legality prior to every AST pass."""

    def __init__(self, scheduler: Scheduler):
        self.scheduler = scheduler

    def execute(self, tree: ast.AST, verbose: bool = True) -> ast.AST:
        # Query scheduler for transformation array
        plan = self.scheduler.schedule(tree)
        curr_ast = tree

        for step_idx, (trans_cls, kwargs) in enumerate(plan):
            transformation = trans_cls()
            trans_name = trans_cls.__name__
            shown = dict(kwargs)
            # Passes that take a `verbose` argument follow the pipeline's setting
            if "verbose" in inspect.signature(transformation.check_legality).parameters:
                kwargs = {**kwargs, "verbose": verbose}

            # --- Legality Check Pass ---
            is_legal = transformation.check_legality(curr_ast, **kwargs)

            if not is_legal:
                if verbose:
                    print(f"[Pipeline] Step {step_idx + 1}: {trans_name}({shown}) -> ILLEGAL. Skipping.")
                continue

            # --- Transformation Application Pass ---
            curr_ast = transformation.apply(curr_ast, **kwargs)

            if verbose:
                print(f"[Pipeline] Step {step_idx + 1}: {trans_name}({shown}) -> APPLIED successfully.")

        return curr_ast


# ===========================================================================
# 5. Decorator Infrastructure
# ===========================================================================

class SwiftPackCompiler:
    """Orchestrates source parsing, scheduling, AST rewriting, and Numba JIT execution."""

    def __init__(self, scheduler: Scheduler, njit_kwargs: dict = None, verbose: bool = True):
        self.scheduler = scheduler
        self.pipeline = TransformationPipeline(scheduler)
        self.njit_kwargs = njit_kwargs or {"parallel": True, "fastmath": True}
        self.verbose = verbose

    def __call__(self, fn):
        # 1. Obtain AST from function source
        source = textwrap.dedent(inspect.getsource(fn))
        tree = ast.parse(source)

        # 2. Strip @swiftpack decorator from the FunctionDef node
        func_def = tree.body[0]
        func_def.decorator_list = [
            dec for dec in func_def.decorator_list
            if not (
                    (isinstance(dec, ast.Name) and dec.id == 'swiftpack') or
                    (isinstance(dec, ast.Attribute) and dec.attr == 'swiftpack') or
                    (isinstance(dec, ast.Call) and isinstance(dec.func, ast.Name) and dec.func.id == 'swiftpack') or
                    (isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute) and dec.func.attr == 'swiftpack')
            )
        ]

        # 3. Execute legal AST transformations
        transformed_ast = self.pipeline.execute(tree, verbose=self.verbose)

        # 4. Guarantee top-level ast.Module type for compile()
        if not isinstance(transformed_ast, ast.Module):
            if isinstance(transformed_ast, ast.stmt):
                transformed_ast = ast.Module(body=[transformed_ast], type_ignores=[])
            elif isinstance(transformed_ast, list):
                # Handle cases where a transformation returned a list of statement nodes
                stmts = [node for node in transformed_ast if isinstance(node, ast.stmt)]
                transformed_ast = ast.Module(body=stmts, type_ignores=[])
            else:
                raise TypeError(f"Cannot wrap non-statement AST node of type {type(transformed_ast)} in ast.Module")

        ast.fix_missing_locations(transformed_ast)

        # 5. Compile into bytecode
        code_obj = compile(transformed_ast, filename="<swiftpack>", mode="exec")

        # 6. Execute compiled bytecode to extract transformed function handle
        local_scope = {}
        global_scope = fn.__globals__.copy()
        global_scope["prange"] = prange
        # names that generated code may use (ParallelizeLoop chunksize, TileGemmOffload)
        global_scope.setdefault("set_parallel_chunksize", set_parallel_chunksize)
        global_scope.setdefault("np", np)

        exec(code_obj, global_scope, local_scope)
        transformed_fn = local_scope[fn.__name__]

        # 7. Return Numba JIT handle; the generated Python source stays readable on the result
        jitted = njit(**self.njit_kwargs)(transformed_fn)
        try:
            jitted.swiftpack_source = ast.unparse(transformed_ast)
        except AttributeError:
            pass
        return jitted


def swiftpack(fn=None, *, scheduler: Scheduler = None, verbose: bool = True, **njit_kwargs):
    """Decorator interface taking a custom Scheduler strategy.

    `scheduler` may be a Scheduler or, as the docs describe, a plain list of
    (TransformationClass, kwargs) steps. verbose=False silences the pipeline log.
    """
    if scheduler is None:
        scheduler = AutoTileAndParallelizeScheduler()
    elif isinstance(scheduler, (list, tuple)):
        scheduler = StaticScheduler(scheduler)

    compiler = SwiftPackCompiler(scheduler, njit_kwargs, verbose=verbose)

    if fn is None:
        return compiler
    return compiler(fn)
