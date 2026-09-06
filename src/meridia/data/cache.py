from __future__ import annotations

import contextlib
import json
import os
import platform
import time
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel

from meridia.utils.filelock import lock_is_stale

_LOCK_POLL_SECONDS = 0.05
_LOCK_TIMEOUT_SECONDS = 30.0
# Windows-only transient-file-op flakiness, observed live under this lock's own concurrency
# stress test: os.replace() (in save()) and os.unlink() (in _locked()'s release) can both
# raise PermissionError (WinError 5/32) when something else -- most commonly a real-time
# antivirus scanner, or (per NTFS's own well-documented quirk under rapid create/delete/create
# cycles) a transient delete-pending state -- briefly holds an incompatible handle on the file.
# Not a correctness issue (nothing else holds the manifest lock across these calls), just
# dev-machine flakiness; a short retry rides it out. Linux/Docker (Railway prod) doesn't hit this
# at all -- rename(2)/unlink(2) have no such window.
_TRANSIENT_OS_ERROR_RETRY_ATTEMPTS = 5
_TRANSIENT_OS_ERROR_RETRY_BACKOFF_SECONDS = 0.05


def _retry_transient_os_error(func) -> None:
    last_exc: OSError | None = None
    for attempt in range(_TRANSIENT_OS_ERROR_RETRY_ATTEMPTS):
        try:
            func()
            return
        except OSError as exc:
            last_exc = exc
            time.sleep(_TRANSIENT_OS_ERROR_RETRY_BACKOFF_SECONDS * (attempt + 1))
    assert last_exc is not None
    raise last_exc


class CacheManifestEntry(BaseModel):
    tic_id: str
    sector: int
    cadence: str
    pipeline: str
    file_id: str
    downloaded_at: datetime
    preprocessing_version: str | None = None
    local_path: str
    source_hash: str


class CacheManifest:
    """A JSON-backed manifest of cached light-curve downloads. Field names
    mirror what a future SQLite `light_curves` table will use.

    Invariant (2026-09-06, concurrent-prewarm race fix): no code path reads `manifest.json`
    without holding `_locked()`, and `save()` replaces it atomically -- see `_load`/`_load_locked`/
    `save` docstrings. Before this, `__init__`'s unlocked read could observe `manifest.json`
    mid-truncation from a concurrent `add()` (`Path.write_text` truncates-then-writes, not
    atomic), raising `JSONDecodeError('Expecting value: line 1 column 1 (char 0)')` -- live on
    Railway, a different random star each time, once `prewarm_star_cache.py` started constructing
    a fresh `CacheManifest` per download at 8-way concurrency (PR #59) and `funnel.py`'s
    `_PreparedStarCache` was already doing the same at up to 32-way (2026-08-23 per-key locking).
    In `_PreparedStarCache`, this failure mode was silently swallowed as a per-star skip (see
    `funnel.py::_eval_one`'s `except Exception: return None` contract) -- meaning it's plausible
    this race silently dropped stars from candidate scoring in past `evolve` runs, not just
    crashed prewarm. See RESEARCH_LOG.md's 2026-09-06 entry."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.cache_dir / "manifest.json"
        self._lock_path = self.cache_dir / "manifest.json.lock"
        self._entries: list[CacheManifestEntry] = self._load()

    def _read_from_disk(self) -> list[CacheManifestEntry]:
        """Raw read, no locking. Callers MUST already hold `_locked()` (or otherwise be certain
        no writer can be interleaved) -- use `_load()` (acquires the lock itself) or
        `_load_locked()` (assumes the caller already holds it) instead of calling this directly."""
        if not self.manifest_path.exists():
            return []
        raw = json.loads(self.manifest_path.read_text())
        return [CacheManifestEntry.model_validate(item) for item in raw]

    def _load_locked(self) -> list[CacheManifestEntry]:
        """For callers that already hold `_locked()` (`add()`, and `dedupe_cache_manifest.py`'s
        own `with manifest._locked():` block) -- `_locked()` is not reentrant (it's a plain
        exclusive-file-creation lock), so calling the lock-ACQUIRING `_load()` from inside an
        already-held lock would deadlock (spin until `_LOCK_TIMEOUT_SECONDS`, then raise)."""
        return self._read_from_disk()

    def _load(self) -> list[CacheManifestEntry]:
        """Public, lock-acquiring read. Safe to call from any context that does NOT already hold
        `_locked()` (e.g. `__init__`, or a caller with no lock of its own)."""
        with self._locked():
            return self._read_from_disk()

    def save(self) -> None:
        """Atomically replaces `manifest.json`'s contents. PRECONDITION: caller already holds
        `_locked()` (true of every call site today: `add()`'s own locked block, and
        `dedupe_cache_manifest.py`'s explicit `with manifest._locked():`) -- this does not
        acquire the lock itself, matching `_load_locked()`'s contract.

        Writes to a same-directory temp file first, then `os.replace()`s it onto `manifest.json`
        -- a single filesystem-metadata operation (`rename(2)` on POSIX, `MoveFileExW` w/
        `MOVEFILE_REPLACE_EXISTING` on Windows), so a concurrent reader can only ever see the
        fully-old or fully-new file, never a truncated one. The temp file MUST stay in
        `self.cache_dir` (not a system temp dir) -- `os.replace` is only atomic within a single
        filesystem/volume."""
        payload = [json.loads(entry.model_dump_json()) for entry in self._entries]
        # Deterministic name (not e.g. NamedTemporaryFile's random suffix) so a temp file
        # orphaned by a SIGKILL mid-write is identifiable and safely sweepable by PID.
        tmp_path = self.cache_dir / f"manifest.json.tmp-{os.getpid()}"
        fd = os.open(tmp_path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC)
        try:
            with os.fdopen(fd, "w") as f:
                f.write(json.dumps(payload, indent=2))
                f.flush()
                os.fsync(f.fileno())
            # fd is closed by the `with` block above -- os.replace must happen AFTER the temp
            # file's handle is closed, or Windows refuses the replace (WinError 32, handle still
            # open) even though nothing else is touching the file.
            _retry_transient_os_error(lambda: os.replace(tmp_path, self.manifest_path))
        finally:
            tmp_path.unlink(missing_ok=True)
        if platform.system() != "Windows":
            # Best-effort directory-entry durability against a container SIGKILL right after the
            # rename returns -- without this, the rename itself could still be lost on some
            # filesystems if the machine dies before its directory entry is flushed. Not
            # supported the same way on Windows (no os.open on a directory), and not needed for
            # this fix's actual correctness property (atomicity), just extra durability on the
            # Linux/Docker prod path.
            try:
                dir_fd = os.open(self.cache_dir, os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
            except OSError:
                pass

    def find(self, tic_id: str, sector: int) -> CacheManifestEntry | None:
        for entry in self._entries:
            if entry.tic_id == tic_id and entry.sector == sector:
                return entry
        return None

    @contextlib.contextmanager
    def _locked(self):
        """Cross-process advisory lock via exclusive file creation, so concurrent `add()` calls
        (and, since 2026-09-06, `_load()` reads) from separate processes/threads can't observe or
        clobber each other's read-modify-write of manifest.json. Records the holder's PID (same
        idiom as `evolution/loop.py::_run_lock`) so a process killed without running this
        context manager's `finally` (SIGKILL, OOM, power loss) doesn't wedge every future
        acquisition -- including, now that `_load()` also takes this lock, every subsequent
        `download_light_curve` call -- forever behind a lock nobody will ever release."""
        deadline = time.monotonic() + _LOCK_TIMEOUT_SECONDS
        fd = None
        while fd is None:
            try:
                fd = os.open(self._lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except (FileExistsError, PermissionError) as exc:
                # PermissionError (not just FileExistsError): under tight same-process contention
                # on Windows, one thread's release (close+unlink) racing another's O_CREAT|O_EXCL
                # open of the SAME path can put the file in a transient delete-pending state that
                # surfaces as WinError 5 (access denied) rather than "file exists" -- observed
                # under this lock's own stress test once `_load()` started taking it too, doubling
                # acquisition frequency. `lock_is_stale` already treats an unreadable lock file as
                # "not stale" (safe default), so this doesn't change reclaim behavior -- it just
                # means "try again shortly" instead of surfacing this as a hard failure.
                if lock_is_stale(self._lock_path):
                    self._lock_path.unlink(missing_ok=True)
                    continue
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"timed out waiting for cache manifest lock at {self._lock_path}"
                    ) from exc
                time.sleep(_LOCK_POLL_SECONDS)
        os.write(fd, str(os.getpid()).encode("utf-8"))
        try:
            yield
        finally:
            os.close(fd)

            # unlink(missing_ok=True) only swallows FileNotFoundError -- a transient
            # PermissionError releasing this same lock file (see the retry helper's docstring
            # above; observed live in this lock's own stress test) needs the same retry
            # treatment, not just "already gone" tolerance.
            def _unlink() -> None:
                try:
                    self._lock_path.unlink()
                except FileNotFoundError:
                    pass

            _retry_transient_os_error(_unlink)

    def add(self, entry: CacheManifestEntry) -> None:
        with self._locked():
            self._entries = self._load_locked()
            # Replace-by-key rather than blind append: without this, every re-download of an
            # already-cached (tic_id, sector) (e.g. a manifest lost/rebuilt, or a retry after a
            # partial-file purge) accumulates a duplicate entry -- `find()` only ever returns the
            # first match, so duplicates are pure dead weight `dedupe_cache_manifest.py` exists
            # solely to clean up after the fact. Doing it here, while already under the lock and
            # rewriting the file anyway, retires that whole class of growth at zero extra cost.
            self._entries = [
                e
                for e in self._entries
                if not (e.tic_id == entry.tic_id and e.sector == entry.sector)
            ]
            self._entries.append(entry)
            self.save()
