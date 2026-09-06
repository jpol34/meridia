from __future__ import annotations

import threading
from datetime import UTC, datetime

from meridia.data import cache as cache_module
from meridia.data.cache import CacheManifest, CacheManifestEntry


def _entry(tic_id: str, sector: int = 1) -> CacheManifestEntry:
    return CacheManifestEntry(
        tic_id=tic_id,
        sector=sector,
        cadence="0.001",
        pipeline="SPOC",
        file_id=f"TIC {tic_id}",
        downloaded_at=datetime.now(UTC),
        preprocessing_version=None,
        local_path=f"/fake/{tic_id}.fits",
        source_hash="deadbeef",
    )


def test_save_is_atomic_no_truncated_window_visible_to_reader(tmp_path, monkeypatch):
    """Regression test for the race behind the observed
    JSONDecodeError('Expecting value: line 1 column 1 (char 0)'): a concurrent reader must never
    be able to observe manifest.json truncated mid-write. Deliberately reads via the raw,
    UNLOCKED path (`_read_from_disk`, bypassing `_locked()`) -- this is what proves save()'s
    atomicity holds on its own, independent of the separate lock-the-reads fix (`_load`)."""
    manifest = CacheManifest(tmp_path)
    manifest.add(_entry("100"))
    original_content = manifest.manifest_path.read_text()

    temp_written = threading.Event()
    proceed_with_replace = threading.Event()
    real_replace = cache_module.os.replace

    def _paused_replace(src, dst):
        temp_written.set()
        proceed_with_replace.wait(timeout=5)
        real_replace(src, dst)

    monkeypatch.setattr(cache_module.os, "replace", _paused_replace)

    writer = threading.Thread(target=manifest.add, args=(_entry("200"),))
    writer.start()
    try:
        assert temp_written.wait(timeout=5), "writer never reached the paused os.replace call"
        # The temp file is fully written at this point but NOT yet swapped in -- a concurrent
        # unlocked reader must see the untouched original content, never an empty/truncated file.
        observed = manifest.manifest_path.read_text()
        assert observed == original_content
        assert observed != ""
    finally:
        proceed_with_replace.set()
        writer.join(timeout=5)
    assert not writer.is_alive()

    final = CacheManifest(tmp_path)
    assert {e.tic_id for e in final._entries} == {"100", "200"}


def test_load_blocks_until_concurrent_add_releases_lock(tmp_path, monkeypatch):
    """A fresh CacheManifest() construction (__init__ -> _load()) must block for the WHOLE
    duration of a concurrent add(), not just avoid the truncated-file window -- proving the
    lock-the-reads fix (not just atomic save()) is actually in effect."""
    manifest = CacheManifest(tmp_path)
    manifest.add(_entry("100"))

    writer_holds_lock = threading.Event()
    release_writer = threading.Event()
    real_save = CacheManifest.save

    def _paused_save(self):
        writer_holds_lock.set()
        release_writer.wait(timeout=5)
        real_save(self)

    monkeypatch.setattr(CacheManifest, "save", _paused_save)

    writer = threading.Thread(target=manifest.add, args=(_entry("200"),))
    writer.start()
    assert writer_holds_lock.wait(timeout=5), "writer never reached the paused save() call"

    reader_done = threading.Event()
    reader_result: list = []

    def _construct_and_read():
        reader_result.append(CacheManifest(tmp_path))
        reader_done.set()

    reader = threading.Thread(target=_construct_and_read)
    reader.start()
    try:
        # The writer still holds the manifest lock (paused inside save()) -- the reader's
        # unlocked-in-name-only _load() must still be blocked waiting for it.
        assert not reader_done.wait(timeout=0.5)
    finally:
        release_writer.set()
        writer.join(timeout=5)
        reader.join(timeout=5)

    assert reader_done.is_set()
    assert {e.tic_id for e in reader_result[0]._entries} == {"100", "200"}


def test_load_locked_used_inside_existing_lock_does_not_deadlock(tmp_path):
    """Mirrors scripts/dedupe_cache_manifest.py's exact pattern: manually holding `_locked()`
    and calling `_load_locked()` inside it must never deadlock against `_locked()`'s own
    non-reentrant lock -- bounded via a thread join so a regression hangs this test, not the
    whole suite."""
    manifest = CacheManifest(tmp_path)
    manifest.add(_entry("100"))

    result: list = []

    def _run():
        with manifest._locked():
            result.append(manifest._load_locked())

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive(), "deadlocked: _load_locked() tried to re-acquire _locked()"
    assert len(result) == 1
    assert {e.tic_id for e in result[0]} == {"100"}


def test_concurrent_add_and_construct_many_iterations_no_json_decode_error(tmp_path):
    """Secondary confidence/regression guard (probabilistic, not the primary proof -- the two
    event-driven tests above deterministically prove atomicity and lock ordering): many real
    threads racing CacheManifest construction and add() should never raise, and every add should
    be durably recorded."""
    n_threads = 8
    n_iterations = 25
    errors: list[BaseException] = []
    errors_lock = threading.Lock()

    def _worker(worker_index: int) -> None:
        try:
            for i in range(n_iterations):
                m = CacheManifest(tmp_path)
                m.add(_entry(f"{worker_index}-{i}"))
        except BaseException as exc:  # noqa: BLE001 -- capture and report from the main thread
            with errors_lock:
                errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)

    assert not any(t.is_alive() for t in threads)
    assert errors == []
    final = CacheManifest(tmp_path)
    assert len(final._entries) == n_threads * n_iterations
