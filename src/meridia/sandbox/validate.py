from __future__ import annotations

import ast
import sys

# Stage 0 static check. This is NECESSARY BUT NOT SUFFICIENT on its own: an allowed import
# (e.g. `pandas`) can expose `os`/`subprocess` as a plain attribute of its own internals (e.g.
# `pd.io.common.os.system(...)`), which is neither an Import node nor a dunder-getattr call, so
# it passes this check untouched. The actual security boundary is the runtime neutering done in
# sandbox/worker.py, which monkeypatches the real os/subprocess/socket/shutil/io callables
# before candidate code runs -- so however a candidate *reaches* one of those module objects,
# the dangerous function on it is already disabled. This check exists to reject obviously bad
# candidates cheaply, before ever spawning a subprocess. It is not, and does not become, a real
# sandbox boundary on its own: e.g. `typing.sys`, `warnings.sys`, `dataclasses.sys`, and
# `collections._sys` are all reachable through modules this file allows and hand back
# `sys.modules["_socket"]`/`sys.modules["_io"].open`/raw unpatched `socket.SocketType`/
# `io.FileIO`/`os.write` etc. today, independent of anything below -- closing that class of gap
# is future (real OS-level isolation) work, not something the import allowlist can fix.


# `numba` (JIT compilation) was considered for Phase 3.3 and deliberately deferred, NOT added --
# do not add it without re-reading this and re-verifying each point, since some may have shifted:
#   1. `_seed_rng_for_item` (sandbox/worker.py) seeds Python's `random` and `numpy.random` from
#      the input arrays before each eval, so a candidate's numpy-level randomness is pinned. But
#      numba's nopython-mode `np.random` implementation keeps its own separate per-thread PRNG
#      state, unreachable from that call -- a jitted candidate drawing randomness would be
#      unpinnable. This is a real cost, not a categorical blocker on its own: that same docstring
#      already documents an accepted, unfixed hole of the same shape today, in-tree, with no numba
#      involved -- a candidate calling `np.random.default_rng()` with no seed draws real OS
#      entropy and is already unpinnable. The distinguishing argument for numba specifically:
#      `default_rng()`'s use is visible in candidate source text, so a future lint/Stage-0 rule
#      could in principle flag it; numba's internal per-thread RNG state is invisible to any such
#      source-level check, so there's no equivalent mitigation path available for it. Combined
#      with reasons 2/3 below, which stand on their own, this is still sufficient to defer.
#   2. `parallel=True`/`prange` is nondeterministic by construction (thread-order-dependent float
#      reduction) -- a separate problem from (1), not fixed by seeding anything.
#   3. `sandbox/worker.py::_run_detection` execs the candidate module fresh for every single
#      (star, case, seed) work item, even in persistent-worker mode (deliberately, to prevent
#      state leaking between evaluations of the same candidate -- see its docstring). A jitted
#      function would pay numba's JIT compile cost on every one of those fresh execs, not once,
#      against `configs/funnel.yaml`'s `per_star_timeout_seconds: 20.0` per-item wall-clock
#      budget -- a real cost-model mismatch, and the budget already has less headroom than it
#      looks: `configs/budgets.railway.yaml` documents a real arm where 114/10,020 evals (1.1%)
#      hit exactly that 20.0s timeout under worker concurrency contention (not candidate-code
#      failure), so this isn't a comfortably slack budget being padded, it's one demonstrably
#      already tight enough that adding a fixed per-eval JIT tax is not neutral.
# Revisit trigger: reopen only once live runs show candidates actually being rejected for
# runtime/timeout on pure-numpy compute (i.e. numpy/scipy alone are the bottleneck, not numba's
# own compile cost) -- that would be the first evidence the ceiling above is actually binding
# science, not just theoretical headroom. No such rejection has been confirmed as of this
# writing; RESEARCH_LOG.md's entries were checked and none records one.
THIRD_PARTY_ALLOWED = {
    "numpy",
    "scipy",
    "astropy",
    "pandas",
    # sklearn was missing from the original allowlist for no security reason (a pure-compute
    # library, same risk profile as scipy/numpy) -- the project spec explicitly lists
    # scikit-learn as a dependency and asks the LLM to explore "ensemble strategies" and
    # "materially different approaches", which this omission structurally prevented. Added
    # after an explicit critical review found every early candidate converging on "detrend +
    # BLS" variants, plausibly in part because nothing else was reachable.
    "sklearn",
    # pywt (PyWavelets) is the natural detrending/whitening axis the allowlist previously blocked
    # outright -- same pure-compute risk profile as scipy/sklearn, added as candidates get more
    # numerically ambitious per Phase 3.3. Import-time-capture audit: pywt binds no dangerous
    # *callable* at import time (no real `open`/`subprocess` captured). It DOES eagerly import
    # `pywt.data._readers` and `pywt._pytesttester`, both of which do a plain `import os` at
    # module scope, so `pywt.data._readers.os`/`pywt._pytesttester.os` are reachable -- but this
    # is a bound *module* reference, not a captured dangerous *callable*, so
    # `_neuter_dangerous_callables`'s patches on the real `os` module object still apply through
    # it. Same already-accepted reachability class this file's header docstring documents for
    # `typing.sys`/`warnings.sys`/`dataclasses.sys` -- not a bz2-class bypass (bz2's capture was
    # of the actual `open` function, before neutering could touch it).
    "pywt",
    # NOTE: "meridia" is deliberately NOT listed here, unlike every other entry above -- see
    # MERIDIA_ALLOWED_MODULES below. Every other root in this set is checked by top-level package
    # name only (root-only matching); "meridia" gets its own full-dotted-path check instead,
    # because root-only matching would let `import meridia.sandbox.worker` straight through (the
    # confirmed sandbox escape this file's Stage 0 check failed to catch -- see worker.py's module
    # docstring and MERIDIA_ALLOWED_MODULES's comment for the full story).
}

# Candidates only ever legitimately need the small `Candidate`/`DetectionResult` contract types
# from `meridia.detectors.base` (see llm/prompts.py's system prompt template and every candidate
# fixture in tests/ -- none references any other `meridia.*` submodule). Every other `meridia.*`
# submodule is either the sandbox boundary itself (`meridia.sandbox.*` -- how the confirmed
# `import meridia.sandbox.worker as w; w._REAL_OPEN(...)` escape was reached) or reveals
# evaluation/injection internals that must never be importable directly by candidate code
# (`meridia.injection.*`, `meridia.evolution.*`, `meridia.evaluation.*`, ...), per this phase's
# "never expose raw evaluation/injection code to the LLM" mandate. Checked against the FULL dotted
# module path, not just the top-level "meridia" root, unlike THIRD_PARTY_ALLOWED/_STDLIB_ALLOWED
# above -- root-only matching is what let the original escape's import line pass Stage 0 at all.
#
# This is real defense-in-depth, but on its own it does NOT close the escape: the same
# `_REAL_OPEN`/`_REAL_OS_OPEN` reference is also reachable with no `import meridia...` line at
# all, via `typing.sys.modules["__main__"]._REAL_OPEN(...)` (the worker subprocess's own module IS
# `sys.modules["__main__"]`, since it's launched via `python -m meridia.sandbox.worker`) -- an
# attribute chain through an already-allowed import (`typing`), not an import of anything
# forbidden. That bypass is closed in worker.py, by making `_REAL_OPEN`/`_REAL_OS_OPEN` closure-
# captured instead of module-level globals, so they are never reachable as an attribute of ANY
# module object in the first place. Both fixes are needed; this one alone is not sufficient.
MERIDIA_ALLOWED_MODULES = {"meridia", "meridia.detectors", "meridia.detectors.base"}


def _meridia_import_allowed(module_name: str) -> bool:
    return module_name in MERIDIA_ALLOWED_MODULES or module_name.startswith("meridia.detectors.")


# Stdlib modules denied even though `sys.stdlib_module_names - {names starting with "_"}` would
# otherwise allow them (see ALLOWED_IMPORT_ROOTS below) -- each either has an obvious dangerous
# use (process/network/filesystem-mutation primitives, arbitrary-code execution via `exec`/
# `compile`/interactive debuggers) or was found, by directly importing every stdlib module and
# checking, to capture a real dangerous callable (e.g. a real `open`) at IMPORT TIME, before
# sandbox/worker.py's runtime neutering ever runs -- `_pre_import_candidate_modules` pre-imports
# whatever a candidate references, deliberately BEFORE neutering (see that function's docstring),
# so an import-time capture is a real, working bypass, not a theoretical one:
#   - `bz2`/`tokenize`: `bz2._builtin_open is builtins.open` at import time (verified) --
#     `bz2.open(path, "wb")` is a working file write even after `builtins.open` is neutered.
#   - `antigravity`: calls `webbrowser.open()` at import time (spawns a real browser process).
# The rest are process/network/filesystem/introspection/execution modules with no legitimate
# transit-detection use case: subsets of the process-control, code-execution-tooling, and
# filesystem-mutation families, plus a few (`netrc`, `getpass`) that read local secrets/config.
STDLIB_DENYLIST = {
    "os",
    "sys",
    "subprocess",
    "socket",
    "shutil",
    "pathlib",
    "ctypes",
    "urllib",
    "pickle",
    "marshal",
    "importlib",
    "ftplib",
    "http",
    "io",
    "builtins",
    "multiprocessing",
    "threading",
    "asyncio",
    "concurrent",
    "_thread",
    "signal",
    "select",
    "selectors",
    "ssl",
    "socketserver",
    "xmlrpc",
    "smtplib",
    "poplib",
    "imaplib",
    "webbrowser",
    "tempfile",
    "glob",
    "fileinput",
    "filecmp",
    "shelve",
    "dbm",
    "sqlite3",
    "zipfile",
    "tarfile",
    "zipimport",
    "zipapp",
    "pkgutil",
    "runpy",
    "modulefinder",
    "code",
    "codeop",
    "compileall",
    "py_compile",
    "doctest",
    "timeit",
    "cProfile",
    "profile",
    "pdb",
    "bdb",
    "trace",
    "unittest",
    "pydoc",
    "pty",
    "tty",
    "termios",
    "fcntl",
    "resource",
    "mmap",
    "msvcrt",
    "winreg",
    "winsound",
    "nt",
    "posix",
    "pwd",
    "grp",
    "gc",
    "inspect",
    "types",
    "atexit",
    "faulthandler",
    "tracemalloc",
    "sysconfig",
    "site",
    "ensurepip",
    "venv",
    "curses",
    "readline",
    "rlcompleter",
    "tkinter",
    "turtle",
    "idlelib",
    "bz2",
    "tokenize",
    "antigravity",
    "this",
    "turtledemo",
    "mailbox",
    "netrc",
    "getpass",
    "platform",
    "syslog",
    "wsgiref",
    "uuid",
}

# Every stdlib module name starting with "_" is denied unconditionally, `__future__` excepted
# (which doesn't start with "_" but was, before this change, missing from the small enumerated
# allowlist -- a real, currently-live false rejection of an entirely ordinary
# `from __future__ import annotations`). `_neuter_dangerous_callables` (worker.py) patches
# Python-level module ATTRIBUTES only (`socket.socket`, `os.system`, ...); the C-level modules
# underneath (`_socket`, `_winapi`, `_posixsubprocess`, ...) are untouched, so allowing any
# leading-underscore stdlib module would hand back a working unpatched primitive.
_STDLIB_ALLOWED = {
    name
    for name in sys.stdlib_module_names
    if not name.startswith("_") and name not in STDLIB_DENYLIST
}
ALLOWED_IMPORT_ROOTS = THIRD_PARTY_ALLOWED | _STDLIB_ALLOWED | {"__future__"}

# The small, explicit set used ONLY for the bare-Name-reference check below (`x = signal` with no
# import) -- deliberately NOT the large STDLIB_DENYLIST above. A transit-detection candidate very
# plausibly has a local variable or parameter named `signal`, `select`, `code`, `resource`,
# `types`, or `queue`; rejecting a bare identifier reference for every one of ~100 denied stdlib
# names would produce constant false-positive Stage 0 rejections on completely benign code that
# never imports any of them.
FORBIDDEN_NAME_REFERENCES = {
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
    # Phase 4.2: closure-cell introspection. Once worker.py stops exposing `_REAL_OPEN`/
    # `_REAL_OS_OPEN` as module-level globals (closure-captured instead, see that module), the
    # next-cheapest way to reach the same hidden reference is walking `<func>.__closure__[i].
    # cell_contents` on some already-reachable function object that closes over it (e.g.
    # `_guarded_open`/`_guarded_os_open` themselves). `cell_contents` is not itself a dunder name,
    # but it's the load-bearing half of that specific attack shape, so it's listed here alongside
    # `__closure__` rather than left for a future static check to catch. Not claimed as complete:
    # this file's own docstring already documents that full closure of attribute-chain introspection
    # requires real OS-level isolation, not more Stage-0 AST rules -- this is one more cheap,
    # high-value rule in that spirit, not an attempt at exhaustive static coverage.
    "__closure__",
    "cell_contents",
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
                if root == "meridia":
                    if not _meridia_import_allowed(alias.name):
                        violations.append(f"forbidden import: {alias.name}")
                elif root not in ALLOWED_IMPORT_ROOTS:
                    violations.append(f"forbidden import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            root = _import_root(module)
            if root == "meridia":
                # Bug (Phase 4.2 code review): checking only `module` here misses `node.names`
                # entirely. `from meridia import injection` has `module == "meridia"` -- and bare
                # "meridia" is itself in MERIDIA_ALLOWED_MODULES (needed for legitimate top-level
                # references), so `_meridia_import_allowed("meridia")` was True and the import was
                # never flagged, even though it binds the real `meridia.injection` submodule at
                # runtime -- exactly the full-dotted-path escape this file exists to catch (see
                # MERIDIA_ALLOWED_MODULES's comment). `node.module` alone can't disambiguate
                # `from meridia import injection` from `from meridia import detectors`, so each
                # imported name must be joined onto `module` and checked as its own full dotted
                # path, the same way the `ast.Import` branch above already checks `alias.name`.
                # (`node.module` is only ever "" here for a relative `from . import x` -- `root`
                # is then "" too, so `root == "meridia"` is already False and that case is caught
                # by the `elif root not in ALLOWED_IMPORT_ROOTS` branch below instead, same as any
                # other unrecognized root.)
                for alias in node.names:
                    full_path = f"{module}.{alias.name}"
                    if not _meridia_import_allowed(full_path):
                        violations.append(f"forbidden import: {full_path}")
            elif root not in ALLOWED_IMPORT_ROOTS:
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
                and (
                    node.args[1].value.startswith("__")
                    # Also block non-dunder names in FORBIDDEN_DUNDER_ATTRS (e.g. "cell_contents",
                    # Phase 4.2) reached via getattr's string-literal form -- the ast.Attribute
                    # check below only sees literal `.attr` syntax, not `getattr(x, "attr")`, so
                    # closure-cell introspection via getattr would otherwise slip past both checks.
                    or node.args[1].value in FORBIDDEN_DUNDER_ATTRS
                )
            ):
                violations.append(f"forbidden call: getattr(..., {node.args[1].value!r})")
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_DUNDER_ATTRS:
                violations.append(f"forbidden attribute access: .{node.attr}")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAME_REFERENCES:
                violations.append(f"forbidden name reference: {node.id}")

    return violations
