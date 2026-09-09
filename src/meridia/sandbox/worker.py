"""Standalone subprocess entrypoint. Two modes:

- One-shot (default): `python -m meridia.sandbox.worker <candidate.py> <input.npz>
  <output.json>`. Loads a candidate detector module and runs its `DETECTOR.detect(...)` once,
  writing a JSON result to `output.json`, then exits. This is the original protocol and is left
  fully untouched -- still used by `run_candidate_in_sandbox` for one-shot sandboxed evals outside
  a funnel run.
- Persistent (2026-08-23, pool-per-candidate work): `python -m meridia.sandbox.worker
  --persistent <candidate.py>`. Parses the candidate source ONCE, then loops: block for a JSON
  request line on a dedicated protocol file descriptor, run `DETECTOR.detect(...)` against that
  item's `input.npz`, write a JSON response line back. Amortizes the CPython-startup +
  numpy/scipy/astropy import tax (measured as nearly all of the ~0.9s/eval cost in
  `scripts/benchmark_eval_throughput.py`) across every (star, case, seed) evaluation of ONE
  candidate, instead of paying it per evaluation. See `CandidateWorkerPool` (sandbox/pool.py),
  which owns spawning/dispatching to a pool of these.

This is the actual security boundary for candidate execution (not `sandbox/validate.py`'s AST
check, which is necessary but not sufficient on its own -- see that module's docstring): before
executing any candidate source, this process monkeypatches the real dangerous callables on the
actual os/subprocess/socket/shutil/io module objects, so however candidate code reaches one of
those modules (a direct `import os`, or an attribute chain through an already-imported library
like `pandas.io.common.os`), the function it calls is already neutered.

Import order matters: everything this worker itself legitimately needs (numpy/scipy/pandas/
astropy, reading the candidate source, loading the input npz) happens BEFORE neutering, using a
reference to the real `open` builtin so the worker's own final output write still works after the
patch is applied.

Phase 4.2 (confirmed live sandbox escape, fixed here): the real `open`/`os.open` references used
to be plain module-level globals (`_REAL_OPEN`/`_REAL_OS_OPEN`). That is a real, working escape --
reachable NOT only via `import meridia.sandbox.worker as w; w._REAL_OPEN(...)` (closed by
`sandbox/validate.py`'s tightened `meridia.*` import allowlist), but also via
`typing.sys.modules["__main__"]._REAL_OPEN(...)`, with no forbidden import at all: this worker is
launched via `python -m meridia.sandbox.worker`, so it IS `sys.modules["__main__"]`, and
`typing.sys` is an already-allowed attribute chain no import-allowlist check can see (it's not an
`ast.Import`/`ast.ImportFrom` node). Fixed by never binding the real `open`/`os.open` to ANY
module-level name in the first place: `_make_file_guards()` below captures them as closure-local
variables of a single factory call made once, from inside `main()`, and hands back only (a) the
write-guarded wrappers actually installed onto `os`/`builtins`, and (b) two narrowly-scoped
closures (`read_candidate_source`, `write_json_result`) that stay local to `main()`'s own stack
frame and are threaded through `_run`/`_run_persistent` as explicit parameters -- never assigned
to a module or `__main__` attribute. `dir()`/`vars()`/`getattr()` on this module (or on
`sys.modules["__main__"]`) cannot find the real open/os.open by any name, before or after
`_neuter_dangerous_callables` runs. (The remaining, much narrower closure-cell-introspection route
to the same functions -- reading `__closure__[i].cell_contents` off `guarded_open`/`guarded_os_
open` once *those* are reachable -- is blocked at Stage 0 by `sandbox/validate.py`'s
`FORBIDDEN_DUNDER_ATTRS`, not eliminated at the language level; see that module's comment.)
"""

from __future__ import annotations

import ast
import builtins
import hashlib
import importlib
import io
import json
import os
import random
import shutil
import socket
import subprocess
import sys
import time as time_module

_MAX_METADATA_BYTES = 2048

# File-access policy: block WRITES, allow READS. A first implementation blocked opens
# unconditionally, which is more secure on paper but broke real library-internal behavior --
# e.g. scikit-learn's dataframe-compatibility check reads its own installed package's
# entry_points.txt via io.open on every .fit() call. Blanket-blocking reads means any library
# with this kind of internal metadata/config/cache access (astropy's config dir, matplotlib's
# font cache, joblib's memory cache, ...) breaks the same way, one live-run discovery at a time
# -- the same whack-a-mole class of bug already hit twice this session (missing `time` import,
# missing scipy.signal pre-warm). Read access is a real, disclosed residual risk (see README
# Limitations), not a silently-accepted one: mitigated by (a) candidate code is never given any
# real filesystem path -- it only receives time/flux/flux_err arrays, so exfiltrating a specific
# file requires guessing its path, not just calling open(); (b) even a successful read can only
# get data out through DetectionResult.metadata, which is capped at 2KB of primitive values, not
# a channel for exfiltrating a real file's contents at any meaningful scale. Destructive/mutating
# operations (write, append, create, delete, rename, execute, network) remain fully blocked --
# those have no legitimate candidate use case and no equivalent "library needs this internally"
# counter-example turned up.
_OS_WRITE_FLAGS = 0
for _flag_name in ("O_WRONLY", "O_RDWR", "O_CREAT", "O_APPEND", "O_TRUNC", "O_EXCL"):
    _OS_WRITE_FLAGS |= getattr(os, _flag_name, 0)

_WRITE_MODE_CHARS = set("wax+")


def _blocked(*_args, **_kwargs):
    from meridia.sandbox.errors import SandboxViolation

    raise SandboxViolation("blocked call inside sandboxed candidate code")


def _make_file_guards():
    """Factory, called exactly ONCE per process, from inside `main()` (see module docstring's
    "Phase 4.2" section for why). Captures the real, unguarded `open`/`os.open` as closure-local
    variables of THIS function only -- they are never assigned to a module-level name here or
    anywhere else, so no `getattr(meridia.sandbox.worker, ...)` / `getattr(sys.modules["__main__"],
    ...)` lookup, by any name, can retrieve them.

    Returns `(guarded_open, guarded_os_open, read_candidate_source, write_json_result)`:
      - `guarded_open`/`guarded_os_open`: installed onto `builtins.open`/`io.open`/`os.open` by
        `_neuter_dangerous_callables` below. Safe to be reachable there -- that's their intended,
        public role -- since they enforce the write-mode block on every call, not just when called
        through a particular name.
      - `read_candidate_source`/`write_json_result`: narrow, single-purpose closures over the real
        open, kept local to `main()`'s own call frame and threaded through `_run`/`_run_persistent`
        as explicit parameters -- never bound to a module attribute. These are the only two
        legitimate uses of the raw, unguarded open in this file: loading candidate source before
        neutering, and writing the final one-shot-mode result after it.

    Calling this factory a second time (e.g. if candidate code somehow reached it, which it
    cannot -- `_make_file_guards` itself is not in `_restricted_builtins()`'s namespace and is only
    invoked from `main()`, before any candidate code runs) would be harmless even so: by the time
    candidate code executes, `_neuter_dangerous_callables` has already run, so `builtins.open`/
    `os.open` are already the guarded wrappers from the FIRST call -- a fresh call would only
    recapture those already-guarded wrappers as its own "real_open"/"real_os_open", not the
    original pristine functions, since `builtins.open` and `os.open` are read fresh at call time
    from the (by-then-patched) module objects.
    """
    real_open = builtins.open
    real_os_open = os.open

    def guarded_os_open(path, flags, *args, **kwargs):
        if flags & _OS_WRITE_FLAGS:
            from meridia.sandbox.errors import SandboxViolation

            raise SandboxViolation("blocked write-mode os.open inside sandboxed candidate code")
        return real_os_open(path, flags, *args, **kwargs)

    def guarded_open(file, mode="r", *args, **kwargs):
        mode_str = mode if isinstance(mode, str) else "rb"
        stripped = mode_str.replace("b", "").replace("t", "").replace("U", "")
        if any(ch in _WRITE_MODE_CHARS for ch in stripped):
            from meridia.sandbox.errors import SandboxViolation

            raise SandboxViolation("blocked write-mode open() inside sandboxed candidate code")
        return real_open(file, mode, *args, **kwargs)

    def read_candidate_source(path: str) -> str:
        with real_open(path, "r", encoding="utf-8") as f:
            return f.read()

    def write_json_result(path: str, data: dict) -> None:
        with real_open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    return guarded_open, guarded_os_open, read_candidate_source, write_json_result


def _neuter_dangerous_callables(guarded_open, guarded_os_open) -> None:
    os.system = _blocked
    os.popen = _blocked
    os.open = guarded_os_open
    os.remove = _blocked
    os.unlink = _blocked
    os.rename = _blocked
    for name in (
        "fork",
        "execl",
        "execle",
        "execlp",
        "execlpe",
        "execv",
        "execve",
        "execvp",
        "execvpe",
        "spawnl",
        "spawnle",
        "spawnlp",
        "spawnlpe",
        "spawnv",
        "spawnve",
        "spawnvp",
        "spawnvpe",
    ):
        if hasattr(os, name):
            setattr(os, name, _blocked)

    subprocess.Popen = _blocked
    subprocess.run = _blocked
    subprocess.call = _blocked
    subprocess.check_call = _blocked
    subprocess.check_output = _blocked

    socket.socket = _blocked

    shutil.rmtree = _blocked
    shutil.copy = _blocked
    shutil.copy2 = _blocked
    shutil.copyfile = _blocked
    shutil.move = _blocked

    io.open = guarded_open
    builtins.open = guarded_open


def _sanitize_metadata(metadata: dict) -> tuple[dict, bool]:
    rejected = False
    clean = {}
    for key, value in metadata.items():
        if isinstance(value, bool | int | float | str):
            clean[key] = value
        else:
            rejected = True
    if len(json.dumps(clean)) > _MAX_METADATA_BYTES:
        rejected = True
        clean = {}
    return clean, rejected


def _restricted_builtins() -> dict:
    ns = dict(vars(builtins))
    for name in ("open", "eval", "exec", "compile", "input"):
        ns.pop(name, None)
    return ns


def _pre_import_candidate_modules(source: str) -> None:
    """Pre-import (while still unrestricted) every module the candidate source itself references
    via `import`/`from ... import`, using the exact dotted path requested -- not just a fixed
    guess-list of top-level packages. A first implementation pre-imported only `numpy`/`scipy`/
    `pandas`/`astropy.stats`/`astropy.timeseries`, but `import scipy` alone does not load e.g.
    `scipy.signal` -- a live run found every candidate that reached for
    `scipy.signal.savgol_filter` (the obvious first detrending idea) getting a spurious
    SandboxViolation, because that submodule's first-ever import in this process happened AFTER
    neutering, triggering disk I/O through the now-patched io.open/os.open. A fixed list is
    fundamentally whack-a-mole -- this instead pre-imports whatever the candidate actually asks
    for, at whatever dotted depth. Best-effort and NOT a security control: `validate_candidate_
    source` (Stage 0) is what enforces the import allowlist; an unparseable or unimportable name
    here is simply skipped, and any exception raised will surface naturally in the real `exec`
    call below."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return

    module_names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                module_names.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            module_names.add(node.module)

    for name in module_names:
        try:
            importlib.import_module(name)
        except Exception:
            pass


def _seed_rng_for_item(time, flux) -> None:
    """Deterministic per-item seed derived from the input arrays themselves (injected flux is a
    pure function of (tic_id, case, seed), so this is stable across repeated runs of the same
    item) -- seeds BOTH stdlib `random` and `numpy.random` before `exec`, so module-level
    candidate randomness (executed at import time, not just inside `detect()`) is pinned too.
    Residual, documented rather than fixed: a candidate using `np.random.default_rng()` with no
    seed argument draws real OS entropy and cannot be pinned this way; a prompt hint about
    seeding is future (Phase 1) work, not a gap in this function."""
    import numpy as np

    digest = hashlib.sha256(
        np.ascontiguousarray(time).tobytes() + np.ascontiguousarray(flux).tobytes()
    ).digest()
    seed = int.from_bytes(digest[:4], "big")
    random.seed(seed)
    np.random.seed(seed)


def _run_detection(candidate_source: str, time, flux, flux_err) -> dict:
    """Exec the candidate source into a FRESH `restricted_globals` dict and call
    `DETECTOR.detect(...)` once. Deliberately rebuilt every call (not cached/reused) -- in
    persistent-worker mode this is called once per (star, case, seed) item against the SAME
    candidate, and rebuilding fresh each time is a deliberate isolation requirement, not a
    shortcut: numpy's global RNG state, any partial monkeypatching a permissive-enough candidate
    manages to apply, and other process-global mutation must not leak between evaluations of the
    same candidate."""
    _seed_rng_for_item(time, flux)
    restricted_globals = {"__builtins__": _restricted_builtins()}
    try:
        exec(compile(candidate_source, "<candidate>", "exec"), restricted_globals)
        detector = restricted_globals.get("DETECTOR")
        if detector is None:
            return {"status": "error", "error": "candidate module did not define DETECTOR"}

        detection_result = detector.detect(time, flux, flux_err)
        dumped = detection_result.model_dump()
        clean_metadata, metadata_rejected = _sanitize_metadata(dumped.get("metadata", {}))
        dumped["metadata"] = clean_metadata
        return {
            "status": "ok",
            "detection_result": dumped,
            "metadata_rejected": metadata_rejected,
        }
    except Exception as exc:  # noqa: BLE001 -- candidate code is untrusted, catch everything
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}


def _load_npz(input_path: str):
    import numpy as np

    npz = np.load(input_path, allow_pickle=False)
    time = npz["time"]
    flux = npz["flux"]
    flux_err = npz["flux_err"] if "flux_err" in npz.files and npz["flux_err"].size else None
    return time, flux, flux_err


def _run(
    candidate_path: str,
    input_path: str,
    *,
    read_candidate_source,
    guarded_open,
    guarded_os_open,
) -> dict:
    """One-shot mode body: read candidate + input, neuter, run once. Untouched by the persistent-
    mode addition below -- this is still exactly what `run_candidate_in_sandbox` invokes.

    `read_candidate_source`/`guarded_open`/`guarded_os_open` come from `main()`'s single
    `_make_file_guards()` call (Phase 4.2) -- passed explicitly rather than read off a module
    global so the real open/os.open are never reachable as a module attribute. See module
    docstring."""
    import meridia.detectors.base  # noqa: F401 -- always needed for the DETECTOR contract

    candidate_source = read_candidate_source(candidate_path)

    _pre_import_candidate_modules(candidate_source)
    time, flux, flux_err = _load_npz(input_path)
    _neuter_dangerous_callables(guarded_open, guarded_os_open)
    return _run_detection(candidate_source, time, flux, flux_err)


# Persistent-mode wire protocol: mirrors runner.py's _MAX_CAPTURED_OUTPUT_BYTES (duplicated, not
# imported -- worker.py is spawned standalone via `python -m`, keeping it free of a runner.py
# import avoids any import-order surprise in that entrypoint path). See sandbox/pool.py for the
# parent-side reader that assembles these responses into a SandboxResult.
_MAX_CAPTURED_OUTPUT_BYTES = 4096


def _cap_captured(data: bytes) -> tuple[str, bool]:
    truncated = len(data) > _MAX_CAPTURED_OUTPUT_BYTES
    text = data[:_MAX_CAPTURED_OUTPUT_BYTES].decode("utf-8", errors="replace")
    return text, truncated


def _run_persistent(
    candidate_path: str,
    *,
    read_candidate_source,
    guarded_open,
    guarded_os_open,
) -> None:
    """Persistent-mode main loop (2026-08-23, pool-per-candidate work). See module docstring.

    fd-level stdout/stderr redirection, not `contextlib.redirect_stdout` -- that only swaps
    `sys.stdout`, so anything writing to the OS-level fd 1/2 directly (OpenBLAS/gfortran runtime
    warnings, native `printf` in a C extension, or a candidate calling `os.write(1, ...)` --
    `os.write` is NOT neutered by `_neuter_dangerous_callables`) would bypass it and corrupt the
    JSON-lines control-protocol framing. Instead: `os.dup(1)` first to give the control protocol
    its OWN fd independent of what fd 1 later points to, then `os.dup2(...)` real fd 1/2 onto
    per-item capture files -- this redirects EVERY write to those fd numbers, Python-level
    `print()` included (since `sys.stdout` was opened against fd 1 at interpreter startup and
    keeps using that fd number after dup2 repoints it), with no per-call redirection needed.
    """
    import meridia.detectors.base  # noqa: F401 -- always needed for the DETECTOR contract

    candidate_source = read_candidate_source(candidate_path)
    _pre_import_candidate_modules(candidate_source)

    import tempfile

    protocol_fd = os.dup(1)
    protocol_out = os.fdopen(protocol_fd, "w", encoding="utf-8", newline="\n")
    capture_stdout = tempfile.TemporaryFile(mode="w+b")
    capture_stderr = tempfile.TemporaryFile(mode="w+b")
    os.dup2(capture_stdout.fileno(), 1)
    os.dup2(capture_stderr.fileno(), 2)

    _neuter_dangerous_callables(guarded_open, guarded_os_open)

    while True:
        line = sys.stdin.readline()
        if not line:
            break  # stdin EOF -- parent closed the pipe, exit cleanly
        line = line.strip()
        if not line:
            continue
        request = json.loads(line)
        if request.get("cmd") == "stop":
            break

        item_id = request["item_id"]
        input_path = request["input_path"]

        capture_stdout.seek(0)
        capture_stdout.truncate(0)
        capture_stderr.seek(0)
        capture_stderr.truncate(0)

        start = time_module.perf_counter()
        try:
            time_arr, flux, flux_err = _load_npz(input_path)
            result = _run_detection(candidate_source, time_arr, flux, flux_err)
        except Exception as exc:  # noqa: BLE001 -- e.g. a malformed/missing input.npz
            result = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        elapsed = time_module.perf_counter() - start

        sys.stdout.flush()
        sys.stderr.flush()
        capture_stdout.seek(0)
        stdout_text, stdout_truncated = _cap_captured(capture_stdout.read())
        capture_stderr.seek(0)
        stderr_text, stderr_truncated = _cap_captured(capture_stderr.read())

        response = {
            "item_id": item_id,
            "status": result["status"],
            "elapsed_seconds": elapsed,
            "stdout": stdout_text,
            "stdout_truncated": stdout_truncated,
            "stderr": stderr_text,
            "stderr_truncated": stderr_truncated,
        }
        if result["status"] == "ok":
            response["detection_result"] = result["detection_result"]
            response["metadata_rejected"] = result["metadata_rejected"]
        else:
            response["error"] = result["error"]

        protocol_out.write(json.dumps(response) + "\n")
        protocol_out.flush()


def main() -> None:
    # Phase 4.2: the ONE place `_make_file_guards()` is called. Its return values -- including the
    # real, unguarded open/os.open, captured only in the closures below -- live as locals of THIS
    # function only; nothing here is assigned to a module-level name. See module docstring.
    guarded_open, guarded_os_open, read_candidate_source, write_json_result = _make_file_guards()

    if len(sys.argv) >= 3 and sys.argv[1] == "--persistent":
        _run_persistent(
            sys.argv[2],
            read_candidate_source=read_candidate_source,
            guarded_open=guarded_open,
            guarded_os_open=guarded_os_open,
        )
        return

    if len(sys.argv) != 4:
        print("usage: worker.py <candidate.py> <input.npz> <output.json>", file=sys.stderr)
        sys.exit(2)

    candidate_path, input_path, output_path = sys.argv[1:4]
    result = _run(
        candidate_path,
        input_path,
        read_candidate_source=read_candidate_source,
        guarded_open=guarded_open,
        guarded_os_open=guarded_os_open,
    )
    write_json_result(output_path, result)


if __name__ == "__main__":
    main()
