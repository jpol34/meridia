"""P3-1's merge criterion: `_baseline_control_rows`'s parallel path must produce a row list that
equals the serial path's EXACTLY -- same rows, same order, same float bit patterns.

The rows feed the BLS baseline's F(q) threshold, which every candidate is then scored against and
which P2-2 freezes into a cross-gate-reusable `baseline_cache` asset. "Close enough" is not a
usable standard here: a difference of one ULP in one control score can move tau, which moves
recall_by_case, which moves fitness and the promotion decision. So the assertion below is
`==` on the full list of dicts plus an explicit bit-pattern check on the score column.

Scope note, recorded deliberately: this is the LOCAL half of P3-1's validation. The dev box is
Windows with a different core count, process-start method and libc than the 32-vCPU Railway
container, so passing here is necessary but not sufficient -- the plan additionally requires the
same equality demonstrated inside a Railway container before P2-2 publishes any seed asset. That
check is owed and is not what this file provides.
"""

from __future__ import annotations

import struct
import zlib
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import numpy as np
import pytest

from meridia.detectors.base import Candidate, DetectionResult
from meridia.evolution.loop import _baseline_control_rows


class _SumDetector:
    """Deterministic, picklable stand-in for a real detector. Its score is a pure function of the
    flux it is handed (a plain sum plus a term that is sensitive to ORDERING, so a scramble that
    silently differed between the two paths could not hide behind a permutation-invariant
    statistic). Fast enough that the test costs a couple of seconds even with real subprocesses."""

    name = "sum_detector"
    version = "1.0.0"

    def detect(self, time, flux, flux_err=None):  # noqa: ANN001, ANN201
        weighted = float(np.dot(flux, np.arange(len(flux), dtype=float)))
        candidate = Candidate(
            period_days=3.5 + float(np.sum(flux)) * 1e-9,
            epoch_btjd=float(time[0]),
            duration_days=0.1,
            depth_ppm=1000.0,
            score=weighted,
            rank=1,
        )
        return DetectionResult(
            detector_name=self.name,
            detector_version=self.version,
            candidates=[candidate],
            runtime_seconds=0.0,
            metadata={},
        )


class _FakeEntry:
    def __init__(self, tic_id: str) -> None:
        self.tic_id = tic_id
        self.resolved_sector = 1
        self.sector = 1


class _FakeManifest:
    def __init__(self, tic_ids: list[str]) -> None:
        self._entries = [_FakeEntry(t) for t in tic_ids]

    def stars_in_split(self, *_splits):  # noqa: ANN002, ANN201
        return self._entries


class _FakeStarCache:
    """Stands in for `_PreparedStarCache`. Returns per-star arrays that are a deterministic
    function of the tic_id, so both paths see byte-identical inputs. `fail_for` reproduces the
    per-star preparation failure the real cache raises on an infra problem."""

    def __init__(self, fail_for: set[str] | None = None) -> None:
        self.fail_for = fail_for or set()

    def get_or_prepare(self, entry, cache_dir, seed):  # noqa: ANN001, ANN201
        if entry.tic_id in self.fail_for:
            raise RuntimeError(f"simulated preparation failure for {entry.tic_id}")
        # zlib.crc32, not hash(): str hashing is salted per interpreter (PYTHONHASHSEED), and a
        # fixture whose data depends on the process it was built in is exactly the kind of thing
        # that makes an equality test flake.
        rng = np.random.default_rng(zlib.crc32(entry.tic_id.encode()))
        n = 400
        time = np.linspace(0.0, 6.0, n)
        flux = 1.0 + rng.normal(0.0, 1e-3, size=n)
        flux_err = np.full(n, 1e-3)
        return time, flux, flux_err, None, 100.0


def _bits(value: float | None) -> bytes | None:
    return None if value is None else struct.pack("<d", value)


def _call(manifest, star_cache, pool):  # noqa: ANN001, ANN202
    return _baseline_control_rows(
        manifest,
        cache_dir=None,
        detector=_SumDetector(),
        seed=42,
        n_realizations=4,
        star_cache=star_cache,
        pool=pool,
    )


@pytest.fixture(scope="module")
def process_pool():
    with ProcessPoolExecutor(max_workers=2) as pool:
        yield pool


def test_parallel_rows_equal_serial_rows_exactly(process_pool):
    manifest = _FakeManifest(["v0", "v1", "v2", "v3", "v4"])

    serial = _call(manifest, _FakeStarCache(), pool=None)
    parallel = _call(manifest, _FakeStarCache(), pool=process_pool)

    assert serial, "fixture produced no rows -- the test would pass vacuously"
    assert len(serial) == 5 * 4  # stars x control realizations
    assert parallel == serial

    # `==` on floats is already exact for finite values, but assert on the raw bit patterns too so
    # a future refactor that introduces e.g. a float32 round-trip in the worker boundary is caught
    # by this test rather than by a gate run.
    assert [_bits(r["top_score"]) for r in parallel] == [_bits(r["top_score"]) for r in serial]
    assert [_bits(r["recovered_period_days"]) for r in parallel] == [
        _bits(r["recovered_period_days"]) for r in serial
    ]


def test_row_order_is_submission_order_not_completion_order(process_pool):
    manifest = _FakeManifest(["v0", "v1", "v2", "v3", "v4"])
    parallel = _call(manifest, _FakeStarCache(), pool=process_pool)

    # Stars in split order, each star's realizations in control_realization_seeds order.
    assert [r["tic_id"] for r in parallel] == [
        t for t in ["v0", "v1", "v2", "v3", "v4"] for _ in range(4)
    ]
    assert [r["seed"] for r in parallel[:4]] == [42, 42 + 500_000, 42 + 1_000_000, 42 + 1_500_000]


def test_first_realization_is_the_identity_curve(process_pool):
    """Realization 0 is the unscrambled curve by construction (controls.py). Both paths must agree
    on that, which is the cheapest available check that the seed comparison survived the move into
    a worker process."""
    manifest = _FakeManifest(["v0", "v1"])
    parallel = _call(manifest, _FakeStarCache(), pool=process_pool)
    per_star = [parallel[i * 4 : (i + 1) * 4] for i in range(2)]
    for rows in per_star:
        assert rows[0]["seed"] == 42
        # The identity realization's score differs from every scrambled one (the detector's
        # statistic is order-sensitive), so a bug that fed the identity curve to all four seeds
        # would show up here.
        assert len({r["top_score"] for r in rows}) == 4


def test_star_preparation_failure_is_skipped_identically_on_both_paths(process_pool):
    manifest = _FakeManifest(["v0", "bad", "v2"])

    serial = _call(manifest, _FakeStarCache(fail_for={"bad"}), pool=None)
    parallel = _call(manifest, _FakeStarCache(fail_for={"bad"}), pool=process_pool)

    assert parallel == serial
    assert {r["tic_id"] for r in serial} == {"v0", "v2"}


def test_single_prepared_star_uses_the_serial_path(process_pool):
    """<=1 prepared star short-circuits to the serial branch (no pickling round-trip for one
    task). Result must still be identical -- this asserts the short-circuit is an optimization,
    not a second code path with its own behavior."""
    manifest = _FakeManifest(["v0"])
    assert _call(manifest, _FakeStarCache(), pool=process_pool) == _call(
        manifest, _FakeStarCache(), pool=None
    )


# --- Failure semantics: the parallel path must fail the same way the serial path does -----------
#
# The serial branch has NO per-star guard around `_control_rows_for_star`, so a `detector.detect`
# bug aborts the pass loudly. A bare `except Exception: continue` on the parallel side would make
# the SHIPPED configuration (EVOLVE_WORKERS=32, i.e. the parallel path is what production takes)
# silently drop that star's control rows instead -- shrinking the control sample and shifting the
# F(q)/pauc thresholds every candidate is scored against, with nothing in the log to say so. The
# two tests below pin "propagates on both paths" as a property, not as a comment.


class _RaisingDetector(_SumDetector):
    """Raises for one specific star, exactly as a numerical edge case in a real detector would.
    Picklable (module-level class, no closure) so it survives the trip to a worker process."""

    def __init__(self, fail_flux_sum_of: str = "") -> None:
        self.fail_marker = fail_flux_sum_of

    def detect(self, time, flux, flux_err=None):  # noqa: ANN001, ANN201
        if len(flux) and float(flux[0]) < 0.0:
            raise ValueError("simulated detector failure")
        return super().detect(time, flux, flux_err)


class _PoisonStarCache(_FakeStarCache):
    """Same arrays as `_FakeStarCache`, except the named star's flux starts negative -- the
    trigger `_RaisingDetector` keys on. Poisoning the DATA rather than the detector is what lets
    one detector instance be shared by both paths and by every worker."""

    def __init__(self, poison: str) -> None:
        super().__init__()
        self.poison = poison

    def get_or_prepare(self, entry, cache_dir, seed):  # noqa: ANN001, ANN201
        time, flux, flux_err, params, noise = super().get_or_prepare(entry, cache_dir, seed)
        if entry.tic_id == self.poison:
            flux = flux.copy()
            flux[0] = -1.0
        return time, flux, flux_err, params, noise


def _call_with(manifest, star_cache, pool, detector):  # noqa: ANN001, ANN202
    return _baseline_control_rows(
        manifest,
        cache_dir=None,
        detector=detector,
        seed=42,
        n_realizations=4,
        star_cache=star_cache,
        pool=pool,
    )


def test_detector_exception_propagates_on_the_serial_path():
    """Baseline behavior being matched: no guard, so the pass aborts."""
    manifest = _FakeManifest(["v0", "boom", "v2"])
    with pytest.raises(ValueError, match="simulated detector failure"):
        _call_with(manifest, _PoisonStarCache("boom"), None, _RaisingDetector())


def test_detector_exception_inside_a_worker_propagates_too(process_pool):
    """The finding this test exists for: an exception raised INSIDE a worker must abort the pass,
    not be swallowed into a quietly-shorter control sample. Note this is the production path --
    EVOLVE_WORKERS defaults to 32 on Railway, so the serial branch is the dev-only one."""
    manifest = _FakeManifest(["v0", "boom", "v2"])
    with pytest.raises(ValueError, match="simulated detector failure"):
        _call_with(manifest, _PoisonStarCache("boom"), process_pool, _RaisingDetector())


def test_a_broken_pool_warns_and_returns_no_rows_instead_of_crashing():
    """The pool is SHARED across stage3-seed iterations (stage3_rows_for_trusted_detector's
    ExitStack), so it can already be broken on entry -- an OOM-killed worker in an earlier
    iteration poisons it permanently and `pool.submit()` itself raises BrokenProcessPool before
    any future exists. That must be an explicit, warned, no-rows outcome (matching how
    run_baseline_benchmark treats a dead worker), not an uncaught crash of the whole baseline
    pass."""
    manifest = _FakeManifest(["v0", "v1", "v2"])

    class _BrokenPool:
        def submit(self, *_args, **_kwargs):  # noqa: ANN002, ANN003, ANN201
            raise BrokenProcessPool("pool died in an earlier stage3-seed iteration")

    with pytest.warns(RuntimeWarning, match="executor is broken"):
        rows = _call(manifest, _FakeStarCache(), pool=_BrokenPool())
    assert rows == []


def test_a_pool_that_dies_mid_batch_warns_per_remaining_star():
    """A single worker death cascades BrokenExecutor to every OUTSTANDING future at once, not just
    the one star that died -- so the loss is silent and much larger than "one star" unless each
    affected future is reported. Rows submitted before the death still count."""
    manifest = _FakeManifest(["v0", "v1", "v2"])

    class _Fut:
        def __init__(self, value=None, exc=None) -> None:
            self._value = value
            self._exc = exc

        def result(self):  # noqa: ANN201
            if self._exc is not None:
                raise self._exc
            return self._value

    class _DyingPool:
        """First star completes; the worker then dies, so every later future raises."""

        def __init__(self) -> None:
            self.n = 0

        def submit(self, fn, *args, **_kwargs):  # noqa: ANN001, ANN002, ANN003, ANN201
            self.n += 1
            if self.n == 1:
                return _Fut(value=fn(*args))
            return _Fut(exc=BrokenProcessPool("worker OOM-killed"))

    with pytest.warns(RuntimeWarning) as record:
        rows = _call(manifest, _FakeStarCache(), pool=_DyingPool())

    assert [r["tic_id"] for r in rows] == ["v0"] * 4
    messages = [str(w.message) for w in record]
    assert sum("worker process failed for TIC v1" in m for m in messages) == 1
    assert sum("worker process failed for TIC v2" in m for m in messages) == 1
