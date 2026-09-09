"""Preregistered holdout endpoint (docs/ENDPOINT.md) -- the project's single confirmatory
analysis: does the evolved entrant rival or beat real TLS (Transit Least Squares) on the 31-star
HOLDOUT split, never used by any selection decision? BLS is retained as disclosed secondary
context (2026-09-09 amendment; TLS was previously secondary and BLS primary -- see
docs/ENDPOINT.md for the full reasoning).

Orchestration only. No archive/store mutation happens here: entrant selection is a read of the
already-populated `archive` table (Archive() with no .insert()/.score()/.seed_baseline() calls),
and the primary/secondary fitness numbers are computed directly via fitness.py::score_rows over a
holdout-only item universe -- never through Archive.score(), which would conflate this endpoint's
q=0.05 with the search-time selection config's q.

`run_funnel` (evolution/funnel.py) is deliberately incapable of reaching SplitName.HOLDOUT by
construction -- this module does NOT call it. The entrant is untrusted LLM-generated code, so it
still needs the sandbox: `evaluate_entrant_on_holdout` mirrors run_funnel's stage3 body
(`_run_stage` + `_InlineSandboxPool`) but targets holdout stars directly. The TLS reference and
the BLS baseline are trusted, in-process code, evaluated via `stage3_rows_for_trusted_detector`
(evolution/loop.py) parameterized to `split=SplitName.HOLDOUT`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from meridia.data.dataset_manifest import DatasetManifest
from meridia.data.splits import SplitName
from meridia.evaluation.controls import control_realization_seeds
from meridia.evolution.archive import Archive, SelectionConfig
from meridia.evolution.fitness import ItemKey, ScoredRows, item_universe_from_rows, score_rows
from meridia.evolution.funnel import FunnelConfig, _PreparedStarCache, _run_stage
from meridia.evolution.loop import stage3_rows_for_trusted_detector
from meridia.evolution.statistics import PairedBootstrapResult, paired_bootstrap_delta
from meridia.evolution.store import EvolutionStore
from meridia.sandbox.pool import _InlineSandboxPool
from meridia.sandbox.runner import run_candidate_in_sandbox
from meridia.sandbox.validate import validate_candidate_source

# docs/ENDPOINT.md step 2/3: the preregistered battery. As of the 2026-08-27 stage3_injection_seeds
# 4->8 bump (configs/funnel.yaml), injection seeds now match search-time exactly (8 == 8) -- this
# narrows, but does not eliminate, the search-vs-holdout protocol gap: control realizations (16 vs
# 8) and q (0.05 vs 0.10, configs/selection.yaml) still differ from the search-time config, so
# reusing that config as-is for the holdout run would still silently produce a non-compliant battery.
HOLDOUT_INJECTION_SEEDS = 8
HOLDOUT_CONTROL_REALIZATIONS = 16
HOLDOUT_Q = 0.05


def holdout_funnel_config(base: FunnelConfig) -> FunnelConfig:
    """`base` with the preregistered holdout battery's seed/control counts, overriding whatever
    configs/funnel.yaml's search-time defaults happen to be. Every other funnel dial (crash
    tolerance, per-star timeout, ...) is inherited unchanged from `base`."""
    return base.model_copy(
        update={
            "stage3_injection_seeds": HOLDOUT_INJECTION_SEEDS,
            "stage3_control_seeds": HOLDOUT_CONTROL_REALIZATIONS,
        }
    )


@dataclass
class EntrantSelection:
    """The preregistered entrant-selection rule (docs/ENDPOINT.md step 1): the highest-F(q)
    active archive representative, excluding `reference` entries (the TLS reference detector and
    any other quarantined control) -- Archive.sampleable()/best() already implement this exactly.
    `is_baseline=True` means the best active cluster is still the BLS baseline itself -- BLS
    remains what seeds the archive at generation 0 even though the endpoint's comparator is now
    TLS, so this still means "no candidate to evaluate, a negative result", not "entrant equals
    the primary comparator"."""

    candidate_id: int | None
    source_code: str | None
    is_baseline: bool


def select_entrant(
    store: EvolutionStore,
    scope_key: str,
    selection_config: SelectionConfig,
    seed: int,
) -> EntrantSelection | None:
    """Read-only: loads the archive for `scope_key` and applies the preregistered selection rule.
    Returns None if the archive has no sampleable entries at all (nothing has ever been seeded
    into this scope -- distinct from `is_baseline=True`, which means the baseline itself is
    still the best cluster)."""
    archive = Archive(store, scope_key, universe=[], config=selection_config, run_seed=seed)
    if not archive.sampleable():
        return None
    best = archive.best()
    return EntrantSelection(best.candidate_id, best.source_code, best.is_baseline)


def evaluate_entrant_on_holdout(
    candidate_source: str,
    manifest: DatasetManifest,
    cache_dir: Path,
    seed: int,
    funnel_config: FunnelConfig,
    max_candidate_runtime_seconds: float,
    star_cache: _PreparedStarCache,
    max_concurrent_evaluations: int = 1,
) -> list[dict]:
    """Sandboxed entrant evaluation on the HOLDOUT split, under the same stage3 protocol
    (cases/seeds/control realizations) run_funnel uses for stage3 -- but run_funnel itself cannot
    be reused here (see module docstring): it structurally only ever reaches DEV/VALIDATION.
    `funnel_config` should be `holdout_funnel_config(...)`'s output, not the raw search-time
    config. Raises on static-validation failure or a sandbox crash -- an entrant that fails here
    is a real result to report, not something to silently work around."""
    violations = validate_candidate_source(candidate_source)
    if violations:
        raise ValueError(f"entrant source failed static validation: {'; '.join(violations)}")

    holdout_stars = manifest.stars_in_split(SplitName.HOLDOUT)
    stage_seeds = tuple(
        seed + 1000 * i for i in range(max(1, funnel_config.stage3_injection_seeds))
    )
    control_seeds = control_realization_seeds(seed, funnel_config.stage3_control_seeds)
    sandbox_tmp_root = Path(cache_dir) / "sandbox_tmp" if cache_dir is not None else None

    with _InlineSandboxPool(
        candidate_source,
        max(1, max_concurrent_evaluations),
        sandbox_fn=run_candidate_in_sandbox,
        tmp_dir_root=sandbox_tmp_root,
    ) as pool:
        outcome = _run_stage(
            candidate_source,
            holdout_stars,
            cache_dir,
            seed,
            funnel_config,
            max_candidate_runtime_seconds,
            star_cache,
            pool,
            crash_tolerant=True,
            seeds=stage_seeds,
            control_seeds=control_seeds,
            stage_name="holdout",
        )
    if outcome.crashed:
        raise RuntimeError(f"entrant crashed evaluating the holdout split: {outcome.crash_error}")
    return outcome.rows


def evaluate_reference_tls_on_holdout(
    manifest: DatasetManifest,
    cache_dir: Path,
    seed: int,
    funnel_config: FunnelConfig,
    star_cache: _PreparedStarCache,
    max_workers: int = 1,
) -> list[dict]:
    """The real-TLS reference detector's holdout rows -- the PRIMARY comparison arm
    (docs/ENDPOINT.md step 2), under the identical protocol the entrant gets. No archive side
    effects, unlike run_reference_benchmark: this never calls Archive.insert(). Real
    `transitleastsquares`, not the hand-rolled tls_like.py approximation -- see
    detectors/reference/tls_reference.py's module docstring for cost (~1-1.5h for the full
    holdout/validation battery) and the fairness-preserving grid choices."""
    from meridia.detectors.reference.tls_reference import TLSReferenceDetector

    return stage3_rows_for_trusted_detector(
        TLSReferenceDetector(),
        manifest,
        cache_dir,
        seed,
        funnel_config,
        star_cache,
        max_workers=max_workers,
        split=SplitName.HOLDOUT,
    )


def evaluate_bls_on_holdout(
    manifest: DatasetManifest,
    cache_dir: Path,
    seed: int,
    funnel_config: FunnelConfig,
    star_cache: _PreparedStarCache,
    max_workers: int = 1,
) -> list[dict]:
    """The BLS baseline's holdout rows -- the SECONDARY, non-primary disclosed comparison
    (docs/ENDPOINT.md, "Secondary, disclosed context" section; primary was BLS before the
    2026-09-09 amendment). Same protocol, same statistic, no gating power over the primary
    decision. Name/signature unchanged across the amendment -- it was already detector-accurate,
    renaming it would only churn the monkeypatch surface for no benefit."""
    from meridia.detectors.baseline.bls import BLSDetector

    return stage3_rows_for_trusted_detector(
        BLSDetector(),
        manifest,
        cache_dir,
        seed,
        funnel_config,
        star_cache,
        max_workers=max_workers,
        split=SplitName.HOLDOUT,
    )


def _assert_item_parity(label_a: str, rows_a: list[dict], label_b: str, rows_b: list[dict]) -> None:
    """Adversarial-review finding: the injected/per-seed path (baseline_benchmark.py) catches a
    per-star exception and silently DROPS that star's rows from the DataFrame rather than
    failing the whole pass -- so a TLS call that raises/no-fits on one star does not crash
    anything, it just quietly removes that star from TLS's row set while the entrant/BLS keep it.
    `item_universe_from_rows` takes the UNION across row sets (not the intersection), and
    `score_rows`/`fitness()` read straight from each side's own `rows` list -- neither actually
    requires both sides to share the same underlying item set. Without this check, an asymmetric
    silent drop would let F(q) get computed over two different item universes with nobody
    noticing. Raises loudly (not a warning) naming exactly which items are missing from which
    side, since a comparison over mismatched items is not the preregistered comparison."""
    universe_a = set(item_universe_from_rows([rows_a]))
    universe_b = set(item_universe_from_rows([rows_b]))
    if universe_a == universe_b:
        return
    only_a = sorted(universe_a - universe_b)
    only_b = sorted(universe_b - universe_a)
    raise RuntimeError(
        f"item-set mismatch between {label_a} and {label_b} holdout rows -- the preregistered "
        f"comparison requires identical items on both sides. "
        f"Present only in {label_a} ({len(only_a)}): {only_a[:10]}{'...' if len(only_a) > 10 else ''}. "
        f"Present only in {label_b} ({len(only_b)}): {only_b[:10]}{'...' if len(only_b) > 10 else ''}."
    )


def primary_decision(bootstrap: PairedBootstrapResult | None) -> str:
    """docs/ENDPOINT.md's decision rule, applied to a paired bootstrap over ΔF = F_entrant(q) -
    F_TLS(q): CI entirely above 0 -> "beats TLS"; CI entirely below 0 -> "did not rival TLS";
    anything else (straddles 0, including touching it) -> "rivals TLS". `None` (fewer than 2
    shared stars, or F(q) undefined for either side) is reported as "did not rival TLS" -- an
    undefined comparison is not evidence of rivaling."""
    if bootstrap is None:
        return "did not rival TLS"
    if bootstrap.ci_lower > 0:
        return "beats TLS"
    if bootstrap.ci_upper < 0:
        return "did not rival TLS"
    return "rivals TLS"


@dataclass
class SecondaryComparison:
    """Non-primary, contextual: entrant vs the BLS baseline, same statistic and inference as the
    primary comparison but not part of docs/ENDPOINT.md's preregistered claim -- it cannot gate
    or alter the decision rule (see cli/main.py's evaluate-holdout command)."""

    fitness_bls: float | None
    bootstrap_vs_bls: PairedBootstrapResult | None


@dataclass
class HoldoutReport:
    entrant: EntrantSelection | None
    no_candidate: bool
    q: float
    fitness_entrant: float | None
    fitness_reference_tls: float | None
    bootstrap: PairedBootstrapResult | None
    decision: str
    n_holdout_stars: int
    secondary: SecondaryComparison | None = None


def _score(rows: list[dict], q: float, universe: list[ItemKey]) -> ScoredRows:
    return score_rows(rows, q, universe)


def run_holdout_evaluation(
    store: EvolutionStore,
    scope_key: str,
    selection_config: SelectionConfig,
    manifest: DatasetManifest,
    cache_dir: Path,
    seed: int,
    funnel_config: FunnelConfig,
    max_candidate_runtime_seconds: float,
    max_workers: int = 1,
    include_secondary_bls: bool = True,
) -> HoldoutReport:
    """Full preregistered endpoint procedure: select the entrant, evaluate it and the real TLS
    reference on identical holdout items, and apply the primary decision rule. `funnel_config`
    must already be the holdout battery (`holdout_funnel_config(...)`'s output) -- this function
    does not apply that override itself, so callers can't forget which config they passed.

    `include_secondary_bls`: computes the non-primary entrant-vs-BLS contextual number too, per
    docs/ENDPOINT.md's "Secondary, disclosed context" section (default on). Set False to omit it."""
    n_holdout_stars = len(manifest.stars_in_split(SplitName.HOLDOUT))
    entrant = select_entrant(store, scope_key, selection_config, seed)

    if entrant is None or entrant.is_baseline:
        return HoldoutReport(
            entrant=entrant,
            no_candidate=True,
            q=HOLDOUT_Q,
            fitness_entrant=None,
            fitness_reference_tls=None,
            bootstrap=None,
            decision="no candidate to evaluate",
            n_holdout_stars=n_holdout_stars,
        )

    star_cache = _PreparedStarCache()
    tls_rows = evaluate_reference_tls_on_holdout(
        manifest, cache_dir, seed, funnel_config, star_cache, max_workers=max_workers
    )
    entrant_rows = evaluate_entrant_on_holdout(
        entrant.source_code,
        manifest,
        cache_dir,
        seed,
        funnel_config,
        max_candidate_runtime_seconds,
        star_cache,
    )
    _assert_item_parity("entrant", entrant_rows, "TLS reference", tls_rows)

    universe = item_universe_from_rows([entrant_rows, tls_rows])
    scored_entrant = _score(entrant_rows, HOLDOUT_Q, universe)
    scored_tls = _score(tls_rows, HOLDOUT_Q, universe)
    bootstrap = paired_bootstrap_delta(entrant_rows, tls_rows, HOLDOUT_Q, seed)

    secondary = None
    if include_secondary_bls:
        bls_rows = evaluate_bls_on_holdout(
            manifest, cache_dir, seed, funnel_config, star_cache, max_workers=max_workers
        )
        _assert_item_parity("entrant", entrant_rows, "BLS", bls_rows)
        bls_universe = item_universe_from_rows([entrant_rows, bls_rows])
        scored_bls = _score(bls_rows, HOLDOUT_Q, bls_universe)
        bootstrap_vs_bls = paired_bootstrap_delta(entrant_rows, bls_rows, HOLDOUT_Q, seed)
        secondary = SecondaryComparison(
            fitness_bls=scored_bls.fitness, bootstrap_vs_bls=bootstrap_vs_bls
        )

    return HoldoutReport(
        entrant=entrant,
        no_candidate=False,
        q=HOLDOUT_Q,
        fitness_entrant=scored_entrant.fitness,
        fitness_reference_tls=scored_tls.fitness,
        bootstrap=bootstrap,
        decision=primary_decision(bootstrap),
        n_holdout_stars=n_holdout_stars,
        secondary=secondary,
    )
