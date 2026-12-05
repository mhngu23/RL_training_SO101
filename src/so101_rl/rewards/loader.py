"""Load LLM-written reward source into a callable, inside a restricted namespace.

This guards against mistakes in generated code (stray imports, file or OS access, reaching
into interpreter internals), not against a determined attacker: numpy alone has file I/O.
Rewards are only ever written by our own reward-writer LLM and pre-screened before training.
"""

from __future__ import annotations

import ast
import builtins
import math

import numpy as np

ALLOWED_IMPORTS = frozenset({"math", "numpy"})

_SAFE_BUILTINS = {
    name: getattr(builtins, name)
    for name in (
        "abs", "all", "any", "bool", "dict", "enumerate", "filter", "float", "int", "isinstance", "len",
        "list", "map", "max", "min", "pow", "range", "reversed", "round", "set", "sorted", "str", "sum",
        "tuple", "zip", "next", "iter", "divmod", "callable",
        "ValueError", "TypeError", "KeyError", "IndexError", "ZeroDivisionError", "ArithmeticError",
        "OverflowError", "StopIteration", "Exception",
    )
}


class RewardSourceError(ValueError):
    """The source is not a usable reward module."""


def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0 or name.split(".")[0] not in ALLOWED_IMPORTS:
        raise ImportError(f"import of {name!r} is not allowed in reward code (allowed: {sorted(ALLOWED_IMPORTS)})")
    return builtins.__import__(name, globals, locals, fromlist, level)


def check_source(source: str) -> ast.Module:
    """Parse and reject constructs reward code never needs."""
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        raise RewardSourceError(f"syntax error: {e}") from e
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise RewardSourceError(f"line {node.lineno}: access to private attribute {node.attr!r}")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise RewardSourceError(f"line {node.lineno}: use of dunder name {node.id!r}")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for n in names:
                if n.split(".")[0] not in ALLOWED_IMPORTS:
                    raise RewardSourceError(f"line {node.lineno}: import of {n!r} is not allowed")
        if isinstance(node, (ast.Global, ast.Nonlocal, ast.AsyncFunctionDef, ast.Await, ast.Yield, ast.YieldFrom)):
            raise RewardSourceError(f"line {node.lineno}: {type(node).__name__} is not allowed")
    return tree


def load_reward_source(source: str, name: str):
    """Compile reward source and return a `TaskReward`. Raises `RewardSourceError`."""
    from . import TaskReward  # circular: TaskReward lives in the package

    tree = check_source(source)
    ns = {
        "__builtins__": {**_SAFE_BUILTINS, "__import__": _guarded_import},
        "__name__": f"so101_reward_{name}",
        "np": np,
        "math": math,
    }
    try:
        exec(compile(tree, f"<reward {name}>", "exec"), ns)
    except Exception as e:
        raise RewardSourceError(f"module body raised {type(e).__name__}: {e}") from e
    fn = ns.get("compute_reward")
    if not callable(fn):
        raise RewardSourceError("no compute_reward(traj) function defined")
    components = ns.get("COMPONENTS", ())
    if not isinstance(components, (tuple, list)) or not all(isinstance(c, str) and c for c in components):
        raise RewardSourceError("COMPONENTS must be a tuple of non-empty strings")
    if len(set(components)) != len(components):
        raise RewardSourceError("COMPONENTS has duplicates")
    return TaskReward(fn, tuple(components), source)
