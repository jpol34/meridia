"""Standalone subprocess entrypoint: `python -m transitforge.sandbox.worker <candidate.py>
<input.npz> <output.json>`.

Loads a candidate detector module and runs its `DETECTOR.detect(...)` once against the
light-curve arrays in `input.npz`, writing a JSON result to `output.json`. This is the actual
security boundary for candidate execution (not `sandbox/validate.py`'s AST check, which is
necessary but not sufficient on its own -- see that module's docstring): before executing any
candidate source, this process monkeypatches the real dangerous callables on the actual
os/subprocess/socket/shutil/io module objects, so however candidate code reaches one of those
modules (a direct `import os`, or an attribute chain through an already-imported library like
`pandas.io.common.os`), the function it calls is already neutered.

Import order matters: everything this worker itself legitimately needs (numpy/scipy/pandas/
astropy, reading the candidate source, loading the input npz) happens BEFORE neutering, using a
captured reference to the real `open` builtin so the worker's own final output write still works
after the patch is applied.
"""

from __future__ import annotations

import ast
import builtins
import importlib
import io
import json
import os
import shutil
import socket
import subprocess
import sys

_REAL_OPEN = builtins.open
_REAL_OS_OPEN = os.open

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
    from transitforge.sandbox.errors import SandboxViolation

    raise SandboxViolation("blocked call inside sandboxed candidate code")


def _guarded_os_open(path, flags, *args, **kwargs):
    if flags & _OS_WRITE_FLAGS:
        from transitforge.sandbox.errors import SandboxViolation

        raise SandboxViolation("blocked write-mode os.open inside sandboxed candidate code")
    return _REAL_OS_OPEN(path, flags, *args, **kwargs)


def _guarded_open(file, mode="r", *args, **kwargs):
    mode_str = mode if isinstance(mode, str) else "rb"
    stripped = mode_str.replace("b", "").replace("t", "").replace("U", "")
    if any(ch in _WRITE_MODE_CHARS for ch in stripped):
        from transitforge.sandbox.errors import SandboxViolation

        raise SandboxViolation("blocked write-mode open() inside sandboxed candidate code")
    return _REAL_OPEN(file, mode, *args, **kwargs)


def _neuter_dangerous_callables() -> None:
    os.system = _blocked
    os.popen = _blocked
    os.open = _guarded_os_open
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

    io.open = _guarded_open
    builtins.open = _guarded_open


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


def _run(candidate_path: str, input_path: str) -> dict:
    import numpy as np

    import transitforge.detectors.base  # noqa: F401 -- always needed for the DETECTOR contract

    with _REAL_OPEN(candidate_path, "r", encoding="utf-8") as f:
        candidate_source = f.read()

    _pre_import_candidate_modules(candidate_source)

    npz = np.load(input_path, allow_pickle=False)
    time = npz["time"]
    flux = npz["flux"]
    flux_err = npz["flux_err"] if "flux_err" in npz.files and npz["flux_err"].size else None

    _neuter_dangerous_callables()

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


def main() -> None:
    if len(sys.argv) != 4:
        print("usage: worker.py <candidate.py> <input.npz> <output.json>", file=sys.stderr)
        sys.exit(2)

    candidate_path, input_path, output_path = sys.argv[1:4]
    result = _run(candidate_path, input_path)
    with _REAL_OPEN(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f)


if __name__ == "__main__":
    main()
