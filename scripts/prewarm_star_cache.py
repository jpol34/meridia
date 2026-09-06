"""Download every star referenced by a dataset manifest into the local cache, before `evolve`
starts its concurrent workers. Run once per cold container by run_evolve_job.sh -- see that
script for why: funnel.py's per-star first-touch timeout (60s) is silently swallowed on overrun,
so a cold cache under 32-way concurrency can invisibly drop stars from candidate scoring while
the baseline (already cache-hit from the transported DB) uses the full set. Pre-warming, off each
entry's already-resolved `resolved_sector`, removes that risk entirely and never re-resolves a
different sector than the manifest recorded.

Uses a small bounded worker pool (default 8, `--concurrency`) rather than the fully serial
approach this script used before -- nothing else is competing for CPU/network while this runs, so
concurrent downloads are safe here in a way they aren't during `evolve`'s own 32-way contention
(that contention is exactly what this script exists to get ahead of). Concurrency here is
network-bound MAST I/O, not CPU-bound, so `--concurrency` is deliberately far below the
container's full vCPU count -- see docs/RAILWAY_JOBS.md and RESEARCH_LOG.md for the measured
numbers this default was chosen against.

Three correctness properties are preserved despite the concurrency:
  1. No silent drops: every entry is dequeued and accounted for exactly once, and the final
     summary's done/failed counts always sum to the input count (see `_run_pool`).
  2. No same-file write races: entries are deduped by (tic_id, resolved_sector) before the queue
     is built, so two threads never target the same on-disk file concurrently.
  3. No stale-file cache poisoning: a MAST connection reset mid-download can leave a truncated
     file at the path `lightkurve` later treats as an unconditional cache hit (no size check on
     its side); `_purge_partial_download` removes any such leftover before a retry, so a retry
     can't silently "succeed" off corrupt data.

Also unwraps `lightkurve`'s `SearchResult.download` from its `@suppress_stdout` decorator (see
`_unwrap_suppress_stdout`) -- that decorator swaps `sys.stdout` to `os.devnull` and back with no
locking, so two threads calling `.download()` concurrently can interleave the swap and have one
thread restore an already-closed file handle, crashing on the next `print()` anywhere in the
process. This is the one thing about going concurrent that would otherwise silently reintroduce
the exact "drop stars without any error" failure mode this script exists to prevent.

Usage: python scripts/prewarm_star_cache.py <dataset_manifest.json> <cache_dir>
           [--splits dev,validation] [--concurrency 8] [--timeout 300]

`--splits` (optional, comma-separated split names) restricts which entries get pre-warmed --
defaults to every split (all "ok" entries, unfiltered) so run_evolve_job.sh's existing call is
unaffected. scripts/run_replay_job.sh passes `--splits dev,validation`: a `replay-candidate` run
can never reach SplitName.HOLDOUT by construction (evolution/funnel.py's run_funnel docstring),
so pre-warming ~31 holdout stars for that job type is pure waste.

`--concurrency` (default 8) bounds how many downloads run at once. `--timeout` (default 300s)
bounds how long a single star's download attempt is allowed to hang before being abandoned as a
failure -- deliberately much larger than funnel.py's own 60s `_PREPARE_TIMEOUT_SECONDS` (that
number bounds a worker's wait during evolve's real contention; this script exists precisely
because a legitimate cold download can take longer than that, so reusing it here would abandon
exactly the slow-but-would-succeed downloads this script is supposed to rescue). Nothing from
meridia.evolution.funnel is imported here on purpose -- keep this ops script decoupled from
evolution internals.
"""

from __future__ import annotations

import queue
import random
import sys
import threading
import time
from pathlib import Path

from meridia.data.dataset_manifest import DatasetManifest
from meridia.data.download import DownloadError, NoDataFoundError, download_light_curve
from meridia.data.splits import SplitName

_RETRY_BACKOFF_SECONDS = 2.0
_DEFAULT_TIMEOUT_SECONDS = 300.0
_DEFAULT_CONCURRENCY = 8
_WORKER_STAGGER_SECONDS = 0.05


def _unwrap_suppress_stdout() -> None:
    """Undo lightkurve's `@suppress_stdout` on `SearchResult.download` -- see module docstring
    for why. `functools.wraps` (used by the decorator) sets `__wrapped__` on the wrapper, so the
    original, undecorated method is directly recoverable without needing to patch anything before
    lightkurve is imported (patching the module attribute beforehand doesn't work here: importing
    `lightkurve` -- even just `lightkurve.utils` -- runs the whole package `__init__.py` first,
    which imports `.search` and decorates it with whatever `suppress_stdout` already is, before
    any of our own code gets a chance to run)."""
    import lightkurve.search as lk_search

    download = lk_search.SearchResult.download
    if hasattr(download, "__wrapped__"):
        lk_search.SearchResult.download = download.__wrapped__


_unwrap_suppress_stdout()


def _purge_partial_download(tic_id: str, cache_dir: Path) -> None:
    """Best-effort cleanup of any leftover file from a failed download attempt for `tic_id`,
    so a retry can't hit lightkurve's own path-exists cache-hit shortcut and silently read back
    a truncated file. MAST/lightkurve store files under `<cache_dir>/mastDownload/...` with the
    zero-padded TIC ID embedded in the path; we don't have the exact final path available on a
    failed attempt (that's only known once a download actually completes), so this conservatively
    removes any file anywhere under mastDownload/ whose path contains this TIC ID."""
    mast_dir = Path(cache_dir) / "mastDownload"
    if not mast_dir.exists():
        return
    try:
        padded = f"{int(tic_id):016d}"
    except ValueError:
        padded = tic_id
    for candidate in (padded, tic_id):
        for path in mast_dir.rglob(f"*{candidate}*"):
            if path.is_file():
                path.unlink(missing_ok=True)


def _download_one(key: tuple[str, int | None], cache_dir: Path, timeout: float):
    """Run `download_light_curve` for `key` on a raw daemon thread, abandoning it (not blocking
    forever) if it doesn't finish within `timeout`. Deliberately not `ThreadPoolExecutor`: its
    worker threads are `atexit`-joined regardless of `shutdown(wait=False)`, so a genuinely hung
    MAST call would still block process exit -- a raw daemon thread we simply stop waiting on
    does not (same idiom as `evolution/funnel.py::_PreparedStarCache`)."""
    tic_id, resolved_sector = key
    outcome: dict[str, object] = {}

    def _run() -> None:
        try:
            outcome["value"] = download_light_curve(tic_id, cache_dir, sector=resolved_sector)
        except Exception as exc:  # re-raised on the caller's thread below
            outcome["error"] = exc

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    thread.join(timeout=timeout)
    if thread.is_alive():
        raise DownloadError(f"prewarm for TIC {tic_id} timed out after {timeout}s")
    if "error" in outcome:
        raise outcome["error"]  # type: ignore[misc]
    return outcome["value"]


def _download_with_retry(key: tuple[str, int | None], cache_dir: Path, timeout: float):
    tic_id, _ = key
    last_error: Exception | None = None
    for attempt in range(2):
        if attempt > 0:
            _purge_partial_download(tic_id, cache_dir)
        try:
            return _download_one(key, cache_dir, timeout)
        except (DownloadError, NoDataFoundError) as exc:
            last_error = exc
        if attempt == 0:
            time.sleep(_RETRY_BACKOFF_SECONDS + random.uniform(0, 1.0))
    assert last_error is not None
    raise last_error


def _run_pool(
    keys: list[tuple[str, int | None]],
    cache_dir: Path,
    concurrency: int,
    timeout: float,
) -> tuple[dict[tuple[str, int | None], str | None], dict[tuple[str, int | None], Exception]]:
    """Download every key in `keys` using `concurrency` worker threads. Returns
    (unexpected_errors, expected_failures) -- both dicts keyed by `key`. Every key in `keys`
    ends up in exactly one of: successfully downloaded (absent from both dicts), an expected
    per-star failure (`expected_failures`, DownloadError/NoDataFoundError -- the documented "MAST
    genuinely can't serve this today" case), or an unexpected error (`unexpected_errors` -- a real
    bug, not a data failure, and should make the whole script exit non-zero)."""
    work: queue.Queue[tuple[str, int | None]] = queue.Queue()
    for key in keys:
        work.put_nowait(key)

    expected_failures: dict[tuple[str, int | None], Exception] = {}
    unexpected_errors: dict[tuple[str, int | None], Exception] = {}
    results_lock = threading.Lock()
    completed_count = [0]

    def _worker(worker_index: int) -> None:
        time.sleep(worker_index * _WORKER_STAGGER_SECONDS)
        while True:
            try:
                key = work.get_nowait()
            except queue.Empty:
                return
            tic_id, _ = key
            try:
                _download_with_retry(key, cache_dir, timeout)
                with results_lock:
                    completed_count[0] += 1
                    print(
                        f"[prewarm] {completed_count[0]}/{len(keys)} ok: TIC {tic_id}", flush=True
                    )
            except (DownloadError, NoDataFoundError) as exc:
                with results_lock:
                    expected_failures[key] = exc
                    completed_count[0] += 1
                    print(
                        f"[prewarm] {completed_count[0]}/{len(keys)} FAILED: TIC {tic_id}: {exc}",
                        flush=True,
                    )
            except Exception as exc:  # noqa: BLE001 -- genuinely unexpected, not a data failure
                with results_lock:
                    unexpected_errors[key] = exc
                    completed_count[0] += 1
                    print(
                        f"[prewarm] {completed_count[0]}/{len(keys)} UNEXPECTED ERROR: "
                        f"TIC {tic_id}: {exc!r}",
                        flush=True,
                    )

    workers = [threading.Thread(target=_worker, args=(i,), daemon=True) for i in range(concurrency)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()

    return unexpected_errors, expected_failures


def _clear_stale_manifest_lock(cache_dir: Path) -> None:
    """Prewarm is the first thing to touch a fresh container's cache, so a `manifest.json.lock`
    surviving to this point can only be leftover from an abnormal prior exit (e.g. a container
    killed mid-write), never a real concurrent writer -- safe to clear defensively. This does not
    make CacheManifest crash-safe in general; it only guards against this script's own new
    thread-abandonment-under-timeout risk leaving a lock behind."""
    lock_path = Path(cache_dir) / "manifest.json.lock"
    lock_path.unlink(missing_ok=True)


def _parse_args(argv: list[str]) -> tuple[Path, Path, set[SplitName] | None, int, float]:
    manifest_path, cache_dir = Path(argv[0]), Path(argv[1])
    splits: set[SplitName] | None = None
    concurrency = _DEFAULT_CONCURRENCY
    timeout = _DEFAULT_TIMEOUT_SECONDS

    rest = argv[2:]
    i = 0
    while i < len(rest):
        arg = rest[i]
        if arg.startswith("--splits="):
            value = arg.split("=", 1)[1]
            splits = {SplitName(s.strip()) for s in value.split(",") if s.strip()}
        elif arg == "--splits" and i + 1 < len(rest):
            i += 1
            splits = {SplitName(s.strip()) for s in rest[i].split(",") if s.strip()}
        elif arg.startswith("--concurrency="):
            concurrency = int(arg.split("=", 1)[1])
        elif arg == "--concurrency" and i + 1 < len(rest):
            i += 1
            concurrency = int(rest[i])
        elif arg.startswith("--timeout="):
            timeout = float(arg.split("=", 1)[1])
        elif arg == "--timeout" and i + 1 < len(rest):
            i += 1
            timeout = float(rest[i])
        i += 1

    return manifest_path, cache_dir, splits, concurrency, timeout


def main() -> int:
    manifest_path, cache_dir, splits, concurrency, timeout = _parse_args(sys.argv[1:])

    manifest = DatasetManifest.load(manifest_path)
    entries = [e for e in manifest.entries if e.status == "ok"]
    if splits is not None:
        entries = [e for e in entries if e.split in splits]

    _clear_stale_manifest_lock(cache_dir)

    # Dedup by (tic_id, resolved_sector): two manifest entries can share a target file (e.g. the
    # same star appearing in more than one split); downloading it twice concurrently would race
    # two threads writing the same on-disk file. Each unique key is downloaded exactly once and
    # its outcome is applied to every entry that shares it.
    keys_by_entry_index: list[tuple[str, int | None]] = [
        (e.tic_id, e.resolved_sector) for e in entries
    ]
    unique_keys = list(dict.fromkeys(keys_by_entry_index))

    unexpected_errors, expected_failures = _run_pool(unique_keys, cache_dir, concurrency, timeout)

    failures = [
        entries[i].tic_id
        for i, key in enumerate(keys_by_entry_index)
        if key in expected_failures or key in unexpected_errors
    ]

    print(f"[prewarm] done: {len(entries) - len(failures)}/{len(entries)} cached", flush=True)
    if failures:
        print(f"[prewarm] failed stars: {failures}", flush=True)

    if unexpected_errors:
        print(
            f"[prewarm] {len(unexpected_errors)} unexpected (non-data) error(s) -- treating as a "
            "hard failure, not a per-star MAST outage",
            flush=True,
        )
        return 1

    # Non-fatal otherwise: a star MAST genuinely can't serve today would also fail in a local run.
    # The point of this script is eliminating COLD-CACHE CONTENTION timeouts, not MAST outages.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
