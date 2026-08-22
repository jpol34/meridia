from __future__ import annotations

import ast

# Stage 0 static check. This is NECESSARY BUT NOT SUFFICIENT on its own: an allowed import
# (e.g. `pandas`) can expose `os`/`subprocess` as a plain attribute of its own internals (e.g.
# `pd.io.common.os.system(...)`), which is neither an Import node nor a dunder-getattr call, so
# it passes this check untouched. The actual security boundary is the runtime neutering done in
# sandbox/worker.py, which monkeypatches the real os/subprocess/socket/shutil/io callables
# before candidate code runs -- so however a candidate *reaches* one of those module objects,
# the dangerous function on it is already disabled. This check exists to reject obviously bad
# candidates cheaply, before ever spawning a subprocess.

ALLOWED_IMPORT_ROOTS = {
    "numpy",
    "scipy",
    "astropy",
    "pandas",
    "math",
    "itertools",
    "dataclasses",
    "typing",
    "transitforge",
    "time",  # for measuring/reporting DetectionResult.runtime_seconds, as the baseline does
    # sklearn/collections/functools were missing from the original allowlist for no security
    # reason (they're pure-compute libraries, same risk profile as scipy/numpy) -- the project
    # spec explicitly lists scikit-learn as a dependency and asks the LLM to explore "ensemble
    # strategies" and "materially different approaches", which this omission structurally
    # prevented. Added after an explicit critical review found every early candidate converging
    # on "detrend + BLS" variants, plausibly in part because nothing else was reachable.
    "sklearn",
    "collections",
    "functools",
}

FORBIDDEN_IMPORT_ROOTS = {
    "os",
    "sys",
    "subprocess",
    "socket",
    "shutil",
    "pathlib",
    "ctypes",
    "urllib",
    "requests",
    "pickle",
    "marshal",
    "importlib",
    "ftplib",
    "http",
    "io",
    "builtins",
    "multiprocessing",
    "threading",
}

FORBIDDEN_CALL_NAMES = {
    "open",
    "eval",
    "exec",
    "compile",
    "__import__",
    "globals",
    "locals",
    "vars",
    "input",
}

FORBIDDEN_DUNDER_ATTRS = {
    "__globals__",
    "__subclasses__",
    "__bases__",
    "__mro__",
    "__builtins__",
    "__import__",
    "__base__",
    "__reduce__",
    "__reduce_ex__",
}
# NOTE: bare `.__class__` access is deliberately NOT in this set -- a live evolve run found it's
# a common, harmless idiom (e.g. `self.__class__.__name__`, `type(x) == y.__class__`) that a
# generated candidate can hit incidentally, and rejecting it outright produced a false-positive
# Stage 0 rejection. It's safe to allow: reaching anything dangerous still requires chaining to
# `.__mro__`/`.__subclasses__`/`.__globals__`/etc., each of which is its own AST Attribute node
# and still caught above regardless of what it's chained onto.


def _import_root(module_name: str) -> str:
    return module_name.split(".")[0]


def validate_candidate_source(source: str) -> list[str]:
    """Returns a list of violation strings; empty list means the static check passed (does NOT
    mean the candidate is safe to run unguarded -- see module docstring)."""
    violations: list[str] = []

    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"syntax error: {exc}"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = _import_root(alias.name)
                if root in FORBIDDEN_IMPORT_ROOTS or root not in ALLOWED_IMPORT_ROOTS:
                    violations.append(f"forbidden import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            root = _import_root(module)
            if root in FORBIDDEN_IMPORT_ROOTS or root not in ALLOWED_IMPORT_ROOTS:
                violations.append(f"forbidden import: {module}")
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in FORBIDDEN_CALL_NAMES:
                violations.append(f"forbidden call: {func.id}(...)")
            elif isinstance(func, ast.Attribute) and func.attr in FORBIDDEN_CALL_NAMES:
                violations.append(f"forbidden call: .{func.attr}(...)")
            elif (
                isinstance(func, ast.Name)
                and func.id == "getattr"
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)
                and node.args[1].value.startswith("__")
            ):
                violations.append(f"forbidden call: getattr(..., {node.args[1].value!r})")
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_DUNDER_ATTRS:
                violations.append(f"forbidden attribute access: .{node.attr}")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_IMPORT_ROOTS:
                violations.append(f"forbidden name reference: {node.id}")

    return violations
