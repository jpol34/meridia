from __future__ import annotations

import random
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import prewarm_star_cache  # noqa: E402

from meridia.data.dataset_manifest import DatasetManifest, DatasetStarEntry  # noqa: E402
from meridia.data.download import DownloadError  # noqa: E402
from meridia.data.splits import SplitName, SplitRatios  # noqa: E402


def _manifest_path(tmp_path, entries=None):
    if entries is None:
        entries = [
            DatasetStarEntry(
                tic_id="d0", sector=1, resolved_sector=1, split=SplitName.DEV, status="ok"
            ),
            DatasetStarEntry(
                tic_id="v0", sector=1, resolved_sector=1, split=SplitName.VALIDATION, status="ok"
            ),
            DatasetStarEntry(
                tic_id="h0", sector=1, resolved_sector=1, split=SplitName.HOLDOUT, status="ok"
            ),
        ]
    manifest = DatasetManifest(
        dataset_name="test",
        config_path="c.yaml",
        seed=1,
        split_ratios=SplitRatios(),
        created_at=datetime.now(UTC),
        entries=entries,
    )
    path = tmp_path / "manifest.json"
    manifest.save(path)
    return path


def _many_entries(n, split=SplitName.DEV):
    return [
        DatasetStarEntry(tic_id=f"t{i}", sector=1, resolved_sector=1, split=split, status="ok")
        for i in range(n)
    ]


def _no_sleep(monkeypatch):
    monkeypatch.setattr(prewarm_star_cache.time, "sleep", lambda *_a, **_kw: None)


def test_prewarm_defaults_to_all_splits(tmp_path, monkeypatch):
    downloaded = []
    monkeypatch.setattr(
        prewarm_star_cache,
        "download_light_curve",
        lambda tic_id, cache_dir, sector=None: downloaded.append(tic_id),
    )
    monkeypatch.setattr(
        sys, "argv", ["prewarm_star_cache.py", str(_manifest_path(tmp_path)), str(tmp_path)]
    )
    assert prewarm_star_cache.main() == 0
    assert sorted(downloaded) == ["d0", "h0", "v0"]


def test_prewarm_splits_filters_to_requested_splits(tmp_path, monkeypatch):
    downloaded = []
    monkeypatch.setattr(
        prewarm_star_cache,
        "download_light_curve",
        lambda tic_id, cache_dir, sector=None: downloaded.append(tic_id),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prewarm_star_cache.py",
            str(_manifest_path(tmp_path)),
            str(tmp_path),
            "--splits",
            "dev,validation",
        ],
    )
    assert prewarm_star_cache.main() == 0
    assert sorted(downloaded) == ["d0", "v0"]


def test_no_duplicates_or_drops_under_concurrency(tmp_path, monkeypatch):
    entries = _many_entries(50)
    lock = threading.Lock()
    downloaded = []

    def fake_download(tic_id, cache_dir, sector=None):
        time.sleep(random.uniform(0, 0.01))
        with lock:
            downloaded.append(tic_id)

    monkeypatch.setattr(prewarm_star_cache, "download_light_curve", fake_download)
    monkeypatch.setattr(
        sys,
        "argv",
        ["prewarm_star_cache.py", str(_manifest_path(tmp_path, entries)), str(tmp_path)],
    )
    assert prewarm_star_cache.main() == 0
    assert sorted(downloaded) == sorted(e.tic_id for e in entries)
    assert len(downloaded) == len(set(downloaded))


def test_failure_accounting_under_concurrency(tmp_path, monkeypatch, capsys):
    entries = _many_entries(20)
    failing = {"t3", "t7", "t15"}
    _no_sleep(monkeypatch)

    def fake_download(tic_id, cache_dir, sector=None):
        if tic_id in failing:
            raise DownloadError(f"no data for {tic_id}")

    monkeypatch.setattr(prewarm_star_cache, "download_light_curve", fake_download)
    monkeypatch.setattr(
        sys,
        "argv",
        ["prewarm_star_cache.py", str(_manifest_path(tmp_path, entries)), str(tmp_path)],
    )
    assert prewarm_star_cache.main() == 0
    out = capsys.readouterr().out
    assert f"done: {len(entries) - len(failing)}/{len(entries)} cached" in out
    for tic_id in failing:
        assert tic_id in out.split("failed stars:")[1]


def test_timeout_bounds_a_hung_download(tmp_path, monkeypatch):
    entries = _many_entries(5)
    _no_sleep(monkeypatch)
    hang_event = threading.Event()

    def fake_download(tic_id, cache_dir, sector=None):
        if tic_id == "t2":
            hang_event.wait()  # never set -- simulates a genuinely hung MAST call
        return None

    monkeypatch.setattr(prewarm_star_cache, "download_light_curve", fake_download)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prewarm_star_cache.py",
            str(_manifest_path(tmp_path, entries)),
            str(tmp_path),
            "--timeout",
            "0.2",
        ],
    )
    start = time.monotonic()
    assert prewarm_star_cache.main() == 0
    elapsed = time.monotonic() - start
    assert elapsed < 5.0  # proves the hang was abandoned, not waited out
    assert prewarm_star_cache  # keep reference; hung daemon thread is left running, that's expected


def test_retry_then_succeed(tmp_path, monkeypatch):
    entries = _many_entries(1)
    _no_sleep(monkeypatch)
    calls = []

    def fake_download(tic_id, cache_dir, sector=None):
        calls.append(tic_id)
        if len(calls) == 1:
            raise DownloadError("transient reset")
        return None

    monkeypatch.setattr(prewarm_star_cache, "download_light_curve", fake_download)
    monkeypatch.setattr(prewarm_star_cache, "_purge_partial_download", lambda *a, **kw: None)
    monkeypatch.setattr(
        sys,
        "argv",
        ["prewarm_star_cache.py", str(_manifest_path(tmp_path, entries)), str(tmp_path)],
    )
    assert prewarm_star_cache.main() == 0
    assert calls == ["t0", "t0"]


def test_concurrency_cap_is_enforced(tmp_path, monkeypatch):
    entries = _many_entries(30)
    lock = threading.Lock()
    in_flight = [0]
    max_in_flight = [0]

    def fake_download(tic_id, cache_dir, sector=None):
        with lock:
            in_flight[0] += 1
            max_in_flight[0] = max(max_in_flight[0], in_flight[0])
        time.sleep(0.03)
        with lock:
            in_flight[0] -= 1

    monkeypatch.setattr(prewarm_star_cache, "download_light_curve", fake_download)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prewarm_star_cache.py",
            str(_manifest_path(tmp_path, entries)),
            str(tmp_path),
            "--concurrency",
            "3",
        ],
    )
    assert prewarm_star_cache.main() == 0
    assert max_in_flight[0] <= 3
    assert max_in_flight[0] > 1  # sanity: concurrency actually happened, not accidentally serial


def test_dedup_downloads_shared_star_once(tmp_path, monkeypatch):
    entries = [
        DatasetStarEntry(
            tic_id="shared", sector=1, resolved_sector=1, split=SplitName.DEV, status="ok"
        ),
        DatasetStarEntry(
            tic_id="shared",
            sector=1,
            resolved_sector=1,
            split=SplitName.VALIDATION,
            status="ok",
        ),
    ]
    calls = []
    monkeypatch.setattr(
        prewarm_star_cache,
        "download_light_curve",
        lambda tic_id, cache_dir, sector=None: calls.append(tic_id),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["prewarm_star_cache.py", str(_manifest_path(tmp_path, entries)), str(tmp_path)],
    )
    assert prewarm_star_cache.main() == 0
    assert calls == ["shared"]


def test_retry_purges_truncated_file_before_redownload(tmp_path, monkeypatch):
    entries = _many_entries(1)
    _no_sleep(monkeypatch)
    cache_dir = tmp_path
    mast_dir = cache_dir / "mastDownload" / "TESS"
    mast_dir.mkdir(parents=True)
    truncated = mast_dir / "tess-0000000000000t0-lc.fits"
    truncated.write_bytes(b"not a real fits file")

    calls = []

    def fake_download(tic_id, cache_dir_arg, sector=None):
        calls.append(tic_id)
        if len(calls) == 1:
            raise DownloadError("connection aborted mid-stream")
        return None

    monkeypatch.setattr(prewarm_star_cache, "download_light_curve", fake_download)
    monkeypatch.setattr(
        sys,
        "argv",
        ["prewarm_star_cache.py", str(_manifest_path(tmp_path, entries)), str(cache_dir)],
    )
    assert prewarm_star_cache.main() == 0
    assert calls == ["t0", "t0"]
    assert not truncated.exists()


def test_unexpected_error_exits_nonzero(tmp_path, monkeypatch):
    entries = _many_entries(3)
    _no_sleep(monkeypatch)

    def fake_download(tic_id, cache_dir, sector=None):
        if tic_id == "t1":
            raise ValueError("a real bug, not a data failure")

    monkeypatch.setattr(prewarm_star_cache, "download_light_curve", fake_download)
    monkeypatch.setattr(
        sys,
        "argv",
        ["prewarm_star_cache.py", str(_manifest_path(tmp_path, entries)), str(tmp_path)],
    )
    assert prewarm_star_cache.main() == 1


def test_stale_manifest_lock_is_cleared_on_startup(tmp_path, monkeypatch):
    entries = _many_entries(1)
    monkeypatch.setattr(
        prewarm_star_cache, "download_light_curve", lambda tic_id, cache_dir, sector=None: None
    )
    lock_path = tmp_path / "manifest.json.lock"
    lock_path.write_text("")
    monkeypatch.setattr(
        sys,
        "argv",
        ["prewarm_star_cache.py", str(_manifest_path(tmp_path, entries)), str(tmp_path)],
    )
    assert prewarm_star_cache.main() == 0
    assert not lock_path.exists()
