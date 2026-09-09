"""Real Transit Least Squares (Hippke & Heller 2019, the `transitleastsquares` package) behind
the TransitDetector protocol -- docs/ENDPOINT.md's PRIMARY confirmatory comparator, as of the
2026-09-09 amendment superseding BLS in that role. User-authorized, deliberate change: the
project's actual objective is finding a real, previously undiscovered planet in real TESS data,
and real search pipelines already use TLS-grade methods, so "beats BLS" alone does not support a
claim that the evolved detector found something a real search would have missed.

Trusted, in-process, NEVER sandboxed -- `evolution/loop.py::run_reference_benchmark` and
`evaluation/holdout.py` both call this directly, never through `sandbox/runner.py`'s candidate
isolation path. `transitleastsquares` (and its transitive `numba` dependency) remain explicitly
excluded from `sandbox/validate.py::THIRD_PARTY_ALLOWED` -- LLM-generated candidates still cannot
import either, regardless of this package now being installed in the image.

Quarantine (docs/ENDPOINT.md's disclosed limitations): this module's technique must never reach
an LLM prompt. The quarantine's justification is unchanged by the reference now being a real,
published, freely-available package rather than a hand-rolled approximation -- TLS's method is
not a trade secret, but a discovery claim would be invalid if the known answer had been fed to the
LLM. `tests/test_llm_prompts.py::test_prompt_scaffolding_never_names_tls`'s banned-vocabulary list
covers this package's own terminology (SDE, "signal detection efficiency", Hippke, Heller, Ofir,
`transitleastsquares`) alongside `tls_like.py`'s hand-rolled technique.

Relationship to `detectors/reference/tls_like.py`: that module is RETAINED, not deleted -- it is
the source-of-record for prior benchmark runs (`reference_cache`/`archive` rows store its source
via `inspect.getsource`) and remains a useful fast (~0.7s/star), in-budget local sanity control.
It is simply no longer the endpoint's PRIMARY reference; see its own module docstring for the
demotion note.

Cost, measured live 2026-09-09 on a full 27-day 2-min-cadence sector (~19,440 points),
single-threaded, NOT dominated by JIT warm-up (repeat calls in the same warm process cost the
same as the first -- this is real compute from TLS's finer period/duration grid relative to BLS,
not a one-time tax): ~50-70s/call at TLS's own suggested oversampling_factor=3/duration_grid_step
=1.1, ~20s/call at this module's actual defaults (oversampling_factor=2, duration_grid_step=1.3)
-- a ~2.5x speedup for coarser-but-still-full-range sampling, verified to still recover an
injected signal correctly. This does NOT narrow the searched period range (0.5-15 days stays
fixed) -- only the sampling density within it, which is a legitimate, disclosed resolution
tradeoff, not a fairness violation (docs/ENDPOINT.md's disclosed limitations covers the search
range itself, not sampling density). The full preregistered battery is 8 seeds x 4 cases + 16
controls = 48 `detect()` calls per star (`evolution/loop.py::stage3_rows_for_trusted_detector`),
i.e. roughly ~1-1.5h even parallelized across several workers for the holdout (31 stars) or
validation (46 stars) splits. This is fine for a ONE-TIME reference/control computation (never
per-candidate, never per-generation) but is real: budget the better part of an hour, not minutes,
and use `--workers` when actually running `benchmark-reference`/`evaluate-holdout` for real
(deferred -- see docs/ENDPOINT.md, this PR only wires the mechanism).
"""

from __future__ import annotations

import math
import time as time_module
import warnings
from importlib.metadata import version as _pkg_version

import numpy as np

from meridia.detectors.base import Candidate, DetectionResult


def _depth_ppm(raw: float) -> float | None:
    """TLS's `results.depth` convention (verified live, 2026-09-09): it is the best-fit flux
    LEVEL at transit bottom (e.g. 0.9944 for a ~0.56% transit), not the depth fraction itself --
    matching the package's internal `best_depth = 1 - target_depth`. The published docs only say
    "best-fit transit depth (measured at the transit bottom)", which is ambiguous on which
    convention that means, so this is handled tolerantly rather than assumed correct: `depth_ppm`
    feeds no gate (`evaluation/benchmark.py` reads only `period_days` + `score`), it is reporting
    metadata only, so a defensive mapping costs nothing and a future TLS version flipping the
    convention fails a test (`tests/test_tls_reference.py`), not silently reports 990,000 ppm."""
    if not math.isfinite(raw):
        return None
    if raw > 0.5:
        return (1.0 - raw) * 1e6
    if raw < 0.0:
        return None
    return raw * 1e6


def _safe_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


class TLSReferenceDetector:
    """Real `transitleastsquares` wrapped behind the `TransitDetector` protocol. See module
    docstring for the trusted/non-sandboxed/quarantine context."""

    name = "tls_reference"
    version = "1.0.0"

    def __init__(
        self,
        min_period_days: float = 0.5,
        max_period_days: float = 15.0,
        # TLS's own default is 2; overridden to 1 so the search grid isn't silently truncated.
        # TLS's period_grid builds its minimum frequency from n_transits_min/time_span, so at the
        # default of 2 on a ~27-day sector the effective max searchable period is ~13.5 days --
        # while BLS and every entrant search the full disclosed 0.5-15 day range. Leaving the
        # default would make the primary comparison unfair IN TLS's FAVOR at the long-period end
        # (never charged for periods it structurally cannot see). This is a deliberate widening
        # past TLS's own recommended regime -- TLS's SDE is weaker for single-transit periods --
        # a real, disclosed property of the comparator (docs/ENDPOINT.md), not a wrapper bug.
        n_transits_min: int = 1,
        # TLS's own suggested default is 3 (~50-70s/call measured); 2 measured at ~20s/call with
        # the injected-signal sanity check still recovering correctly (see module docstring's
        # cost note) -- a resolution tradeoff within the full searched period range, not a
        # narrowing of it.
        oversampling_factor: int = 2,
        duration_grid_step: float = 1.3,
        transit_depth_min_ppm: float = 10.0,
        # Must stay 1 -- this is a correctness requirement, not a performance tuning knob.
        # (a) Determinism: stage3_rows_for_trusted_detector already fans out over a
        # ProcessPoolExecutor with BLAS threads pinned to 1 (evolution/loop.py's
        # _pin_blas_threads), so per-call threading here would oversubscribe. (b) TLS's own
        # use_threads>1 path spawns a multiprocessing.Pool -- inside an already-forked
        # ProcessPoolExecutor worker, that pool's children would be daemonic, and Python
        # disallows a daemonic process from having children at all, so use_threads>1 does not
        # merely oversubscribe here, it raises. (c) TLS's search itself uses no RNG, so
        # single-threaded execution costs only wall clock, never determinism.
        use_threads: int = 1,
    ) -> None:
        self.min_period_days = min_period_days
        self.max_period_days = max_period_days
        self.n_transits_min = n_transits_min
        self.oversampling_factor = oversampling_factor
        self.duration_grid_step = duration_grid_step
        self.transit_depth_min_ppm = transit_depth_min_ppm
        self.use_threads = use_threads
        # Baked into every instance's own vars() -- and therefore into
        # evolution/loop.py::run_reference_benchmark's reference_cache row-cache key
        # (f"{manifest_hash}:{seed}:{funnel_config_hash}:{detector.name}:{detector.version}:
        # {params_hash}", params_hash = repr(sorted(vars(detector).items()))) -- so a
        # transitleastsquares package upgrade that changes its algorithm/results busts the cache
        # instead of silently reusing stale rows computed under the old version. Appending the
        # version to `source_code` instead (an earlier draft of this change) does NOT work:
        # source_hash only gates the archive-insert dedup check (loop.py:1443-1449), not this
        # row cache -- found in adversarial review.
        self.package_version = _pkg_version("transitleastsquares")

    def detect(
        self,
        time: np.ndarray,
        flux: np.ndarray,
        flux_err: np.ndarray | None = None,
    ) -> DetectionResult:
        from transitleastsquares import transitleastsquares

        start = time_module.perf_counter()
        t = np.asarray(time, dtype=np.float64)
        y = np.asarray(flux, dtype=np.float64)
        finite = np.isfinite(t) & np.isfinite(y)
        if flux_err is not None:
            dy_raw = np.asarray(flux_err, dtype=np.float64)
            finite &= np.isfinite(dy_raw)
        else:
            dy_raw = None
        t = t[finite]
        y = y[finite]
        dy_raw = dy_raw[finite] if dy_raw is not None else None

        metadata: dict = {
            "min_period_days": self.min_period_days,
            "max_period_days": self.max_period_days,
            "n_transits_min": self.n_transits_min,
            "oversampling_factor": self.oversampling_factor,
            "duration_grid_step": self.duration_grid_step,
            "transitleastsquares_version": self.package_version,
        }

        if len(t) < 100:
            metadata["error"] = "fewer than 100 finite points after cleaning"
            return DetectionResult(
                detector_name=self.name,
                detector_version=self.version,
                candidates=[],
                runtime_seconds=time_module.perf_counter() - start,
                metadata=metadata,
            )

        # TLS requires flux normalized to ~1; BLS is scale-invariant, so normalizing here
        # introduces no asymmetry between the two comparators.
        med = float(np.median(y))
        med = med if (math.isfinite(med) and med != 0.0) else 1.0
        y_norm = y / med
        dy_norm = dy_raw / med if dy_raw is not None else None

        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model = transitleastsquares(t, y_norm, dy_norm, verbose=False)
                results = model.power(
                    period_min=self.min_period_days,
                    period_max=self.max_period_days,
                    n_transits_min=self.n_transits_min,
                    oversampling_factor=self.oversampling_factor,
                    duration_grid_step=self.duration_grid_step,
                    transit_depth_min=self.transit_depth_min_ppm * 1e-6,
                    use_threads=self.use_threads,
                    show_progress_bar=False,
                    verbose=False,
                )
            # TLS silently falls back to a DEFAULT stellar-radius/mass period grid (ignoring
            # period_min/period_max entirely) when the requested density yields too few grid
            # points -- confirmed live: it emits a UserWarning ("period_grid defaults to
            # R_star=1 and M_star=1...") rather than raising. Letting that pass silently would
            # break the equal-search-range fairness this wrapper exists to guarantee (found in
            # adversarial review), so treat it as a failed call, not a successful one under the
            # wrong grid.
            grid_fallback = any("period_grid defaults" in str(w.message) for w in caught)
        except Exception as exc:  # noqa: BLE001 -- a TLS-internal failure is a clean non-detection
            metadata["error"] = f"{type(exc).__name__}: {exc}"
            return DetectionResult(
                detector_name=self.name,
                detector_version=self.version,
                candidates=[],
                runtime_seconds=time_module.perf_counter() - start,
                metadata=metadata,
            )

        runtime_seconds = time_module.perf_counter() - start
        period = float(results.period)
        sde = _safe_float(getattr(results, "SDE", None))
        sde = sde if sde is not None else float("nan")

        # The no-fit signal is `period` being NaN (TLS's internal no_transits_were_fit branch),
        # NOT SDE -- that branch actually sets SDE to 0.0, not NaN (verified live), so an
        # SDE-only check would silently accept a fabricated period=NaN, SDE=0.0 candidate.
        # Candidate.score forbids NaN/inf (base.py's allow_inf_nan=False) but period_days does
        # not, so a NaN period must be caught HERE, not left to pydantic to reject.
        if grid_fallback or math.isnan(period) or not math.isfinite(sde):
            metadata["error"] = (
                "grid fell back to default stellar params (fairness violated)"
                if grid_fallback
                else "TLS reported no fit (non-finite period or SDE)"
            )
            return DetectionResult(
                detector_name=self.name,
                detector_version=self.version,
                candidates=[],
                runtime_seconds=runtime_seconds,
                metadata=metadata,
            )

        metadata.update(
            {
                "sde_raw": sde,
                "snr": _safe_float(getattr(results, "snr", None)),
                "fap": _safe_float(getattr(results, "FAP", None)),
                "odd_even_mismatch": _safe_float(getattr(results, "odd_even_mismatch", None)),
                "distinct_transit_count": getattr(results, "distinct_transit_count", None),
            }
        )

        # Rank-1 only, deliberately (docs/ENDPOINT.md; evaluation/benchmark.py:48 -- the sole
        # consumer of `.candidates` on this trusted path -- reads only candidates[0]). TLS's
        # results object exposes a full periods/power SDE spectrum, so top-N non-harmonic peaks
        # are structurally possible, but TLS only fits T0/duration/depth for the GLOBAL maximum;
        # emitting secondary peaks would mean inventing epochs/durations TLS never computed, or
        # re-running an already-expensive power() pass on masked spectra. Not built.
        return DetectionResult(
            detector_name=self.name,
            detector_version=self.version,
            candidates=[
                Candidate(
                    period_days=period,
                    epoch_btjd=float(results.T0),
                    duration_days=float(results.duration),
                    depth_ppm=_depth_ppm(float(results.depth)),
                    score=sde,
                    rank=1,
                )
            ],
            runtime_seconds=runtime_seconds,
            metadata=metadata,
        )
