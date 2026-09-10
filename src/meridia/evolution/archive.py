"""Behavioral-signature archive and rank-softmax parent sampling -- the selection core.

FunSearch-style, one island: candidates are clustered by either EXACT equality of their
behavioral signature (fitness.py::behavioral_signature -- the bit-vector of thresholded recovery
outcomes, the default) or a coarse MAP-Elites-style descriptor grid (Phase 2.4 / B1's opt-in
`novelty_mode="grid"` -- see `SelectionConfig.novelty_mode`), each cluster keeps one
representative, and parents for the next generation's prompts are drawn from cluster
representatives with probability softmax(-rank / T) over fitness RANK at a FIXED temperature
(Phase 2.4 / B2 -- see `rank_softmax_probs`; no anneal schedule). Behaviorally new candidates are
always admitted (novelty pressure is structural, not a bolt-on); admission never requires a
significance test -- that's reserved for the decoupled verified-champion track (loop.py's
Tier-2 promotion via statistics.py::paired_bootstrap_delta + holm_reject).

Determinism contract: every method here is a pure function of (store state, selection config,
run seed, generation, slot). Sampling RNG is seeded per (run_seed, generation, slot); ties in
eviction and representative choice break on (source_len, candidate_id). Nothing reads a clock
or unseeded RNG.

Scoping: an archive instance is bound to one
scope_key = f"{manifest_hash}:{funnel_config_hash}:{seed}" -- signatures from different item
universes are never comparable (different star lists, seed values, or funnel settings change the
bit layout), so cross-scope rows are invisible here. `seed` is part of the key (not just the
star/funnel-derived components) because stage3's injection realizations -- and therefore every
ItemKey's `seed` field -- are themselves derived from the run's ambient seed; two runs sharing a
manifest and funnel config but launched with different `--seed` compute signatures over different,
non-comparable universes.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict

from meridia.evolution.fitness import ItemKey, ScoredRows, hamming_distance, partial_auc, score_rows
from meridia.evolution.store import EvolutionStore
from meridia.llm.directions import normalize_approach_axis

BASELINE_STATUS = "baseline"
ACTIVE_STATUS = "active"
REFERENCE_STATUS = "reference"  # displayed, never sampled as a parent (e.g. TLS-like control)


class SelectionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")  # catch a stale/renamed YAML key (e.g. the old
    # fpr_regression_tolerance -> pauc_regression_tolerance rename) instead of silently ignoring it.

    # Target false-positive rate for the matched-FPR fitness F(q). 0.10 is the mid-run floor --
    # the control-score sample is star-limited (see configs/funnel.yaml's stage3_control_seeds
    # comment); smaller q belongs to the holdout endpoint only.
    q: float = 0.10
    # Phase 2.4 (B2): fixed-temperature softmax over cluster fitness RANK (not raw fitness),
    # replacing the old temperature_initial/temperature_min/anneal_generations linear anneal.
    # The anneal schedule was verified inert at this project's actual ~4-generation run length
    # (it assumed ~12 generations to reach the floor -- see the superseded schedule, preserved in
    # git blame) and, being over raw fitness magnitude, was NOT scale-invariant: F(q)'s spread
    # shrinks as the archive converges, silently drifting the effective selection pressure even
    # at a fixed nominal temperature. Ranking first and taking softmax(-rank / T) fixes both: T
    # means the same thing regardless of how spread out or converged the fitness values are, and
    # there is no schedule to retune per run length. rank=0 is the fittest cluster (see
    # `Archive.sampleable`'s (-fitness, signature) sort, which fixes both the rank order AND the
    # tie-break deterministically). T=2.0 means one rank step multiplies sampling odds by
    # ~e^0.5 = 1.65 -- chosen to land in the same ballpark of "real pressure without collapsing
    # onto the single best cluster" the old T=0.1-over-fitness dial targeted, at this project's
    # realistic archive sizes (~9-16 entries). Recalibrate from live `analyze-run` concentration
    # metrics the same way the old temperature_initial/temperature_min pair was
    # (configs/selection.yaml's own history), not from first principles alone.
    rank_softmax_temperature: float = 2.0
    # Phase 2.4 (B1): admission-to-archive novelty test. "signature_exact" (default, unchanged
    # behavior) is the original FunSearch-style rule -- a candidate is novel iff no existing
    # entry shares its exact behavioral-signature bit-vector (fitness.py::behavioral_signature).
    # ROADMAP calls this "nearly vacuous, almost every candidate reads as novel until capacity
    # eviction" at this project's small item universes. "grid" replaces it with a coarse
    # MAP-Elites-style descriptor grid (see `Archive._grid_cell`) -- a candidate is novel iff no
    # existing entry occupies its exact (approach_axis, pauc_bin, easy_recall_bin) cell, which is
    # a much coarser, more robust novelty test, at the cost of merging together candidates that
    # differ item-by-item but land in the same coarse bucket.
    #
    # Defaults to "signature_exact" -- NOT flipped on by default -- because the plan's own
    # "Remaining open question" (docs/phase2_plan.md's B1 section) is unresolved without a live
    # A/B: `selection_simulation.py`'s historical-archive replay (see
    # `simulate_novelty_admission`) at this project's actual scale (~9-16 entries, capacity 32)
    # found the grid, even at the SMALL bin counts below (see that function's docstring for the
    # exact replay numbers), materially sparser than signature-exact admission -- consistent with
    # the plan's own sparsity worry, not a false alarm. Ship the code, gate it behind this dial so
    # a live measurement gate (not a first-principles guess) decides whether to flip the default,
    # per this project's established Phase 0-1 gate protocol.
    novelty_mode: Literal["signature_exact", "grid"] = "signature_exact"
    # approach_axis is Phase 3's <approach> self-declaration (not built yet as of this PR -- see
    # `Archive._approach_axis`'s docstring) -- until it lands, every candidate falls into a single
    # "unspecified" bucket, so the grid's effective dimensionality is just
    # novelty_grid_pauc_bins x novelty_grid_easy_recall_bins. Bin counts are deliberately small
    # (not the plan's illustrative 4x3 over a hypothetical 8-value approach axis, which would be
    # 96 cells with no approach axis at all yet) -- see the module-level replay finding above.
    novelty_grid_pauc_bins: int = 4
    novelty_grid_easy_recall_bins: int = 3
    # k for the k-NN Hamming-distance capacity-eviction tiebreaker (grid mode only): among
    # eviction candidates tied on fitness, the one whose raw behavioral signature is CLOSEST
    # (smallest mean Hamming distance) to its k nearest neighbors in the current archive is the
    # most redundant one and is evicted first -- informative eviction behavior without making
    # Hamming distance an admission test (see novelty_mode's docstring; this is deliberately NOT
    # an alternative "signature within distance D is not novel" rule).
    novelty_grid_knn_k: int = 3
    # Cluster capacity; eviction removes the lowest-F cluster (never baseline). Far above
    # realistic candidate counts at current budgets -- exists so the softmax stays meaningful if
    # the budget is ever raised.
    archive_capacity: int = 32

    # Phase 2.4 (B4b): after each promotion, re-evaluate the new champion's representative source
    # on a fresh (never-selected-for) injection seed and store the de-biased score -- see
    # evolution/champion_reeval.py. Defaults to False (off/safe-no-op, same convention as every
    # other new dial in this file) -- it costs one extra full stage3 funnel pass per promotion,
    # which the loop's existing budget tracking does not account for, so this should only be
    # turned on once that cost is deliberately budgeted for.
    champion_reeval_enabled: bool = False

    # Phase 2.4 (B4c): racing/Hoeffding extra-seed spending on promotion near-ties. When a
    # winning challenger's |delta_F| against the champion is within this many bootstrap standard
    # errors of zero, spend additional evaluation seeds before deciding promote/reject rather than
    # trusting a single fixed-budget bootstrap draw. Defaults to False (off/safe-no-op) -- extra
    # seed spend is a real cost the caller must opt into.
    racing_near_tie_enabled: bool = False
    racing_near_tie_se_multiple: float = 2.0
    # Hard cap on extra evaluation spend, as a fraction of the standard per-candidate eval-seed
    # count (`FunnelConfig.stage3_injection_seeds`) -- e.g. 0.5 = up to +50% more seeds. Prevents
    # a genuinely-tied pair from spiraling racing cost unboundedly.
    racing_max_extra_seed_fraction: float = 0.5
    # A significant, otherwise-winning candidate whose pAUC(q) (fitness.py::partial_auc) falls
    # more than this value BELOW the champion's pAUC is GATED -- excluded from winning promotion
    # this generation (loop.py's promotion loop), not just flagged/logged. Higher pAUC is better
    # (opposite polarity from the legacy FPR metric this replaces -- see Phase 0.1,
    # docs/ROADMAP.md), so the comparison direction flipped along with the rename.
    #
    # UNVALIDATED PLACEHOLDER: 0.05 is carried over from the old fpr_regression_tolerance's final
    # calibrated value, but that number was tuned against a metric with the opposite polarity and
    # a different scale/distribution (legacy FPR values clustered 0.8-0.97; pAUC's own
    # random-classifier floor is q/2, e.g. 0.05 at q=0.10 -- meaning this tolerance currently
    # equals pAUC's entire chance-level baseline, not "5 points" in any calibrated sense). Every
    # challenger's pauc/champion_pauc_before is logged to promotion_attempts regardless of whether
    # the gate fires, specifically so this value can be recalibrated from real post-Phase-0.1 data
    # the same way the original 0.05 was (see the superseded history this replaces, preserved in
    # git blame) -- do not treat 0.05 as validated until that recalibration happens.
    pauc_regression_tolerance: float = 0.05

    # Phase 4.3 (docs/ROADMAP.md): run the held-out DR25-style reliability check
    # (evaluation/reliability_check.py) once at the end of `run_evolution` (loop.py, right after
    # `store.finish_run`), wrapped non-fatal -- a hang or crash here must never block a run's
    # completion. Defaults to False, same off-by-default convention as `champion_reeval_enabled`
    # right above: it costs a full VALIDATION-split battery pass (untrusted champion sandboxed +
    # trusted BLS baseline, both run against 6 realizations/star), which the loop's existing
    # budget tracking does not account for. Deliberately does NOT participate in `scope_key_for`
    # (evolution/loop.py) -- it changes nothing about the item universe candidates are scored/
    # clustered over, only whether a wholly separate, never-prompt-facing report gets written
    # after the fact (see `reliability_checks`'s own store-table isolation warning). Covered by
    # `_hash_selection_config`'s whole-model-dump hash (loop.py) for the `--resume` mismatch guard
    # -- CORRECTED 2026-09-09 (Phase 5.5-B): that hash is computed and stored at `insert_run` time
    # but was NOT actually compared against on `--resume` until Phase 5.5-B fixed it (see
    # `store.py::get_run_config`'s docstring and `run_evolution`'s resume block, loop.py) -- this
    # comment previously (and incorrectly) claimed the guard already existed.
    reliability_check_enabled: bool = False

    # Phase 5.5-B (docs/ROADMAP.md): a pre-promotion real-data sanity gate
    # (evaluation/promotion_gate.py), run on the Holm-accepted challenger between the racing
    # near-tie veto and promotion finalization (loop.py) -- catches a degenerate promotion BEFORE
    # it becomes the champion, closing the gap `reliability_check_enabled` above only ever
    # reported well after the fact (the 5.5-A3 finding: a promotion-gate-rejected candidate could
    # still be resolved as "the champion" elsewhere for a time). Reuses
    # `reliability_check.py`'s already-hang-guarded VALIDATION-split machinery on a cheap
    # `Budgets.promotion_reliability_gate_n_stars`-star subsample with the BLS-baseline pass
    # skipped (the gate criterion never reads it), gating only on `inverted_far`/
    # `inverted_scrambled_far` vs. the already-calibrated `FunnelConfig.real_far_cap` (5.5-F) --
    # `scr_variant_far` stays a sanity-only axis, never a gate criterion. FAILS OPEN on an
    # infra/inconclusive result (MAST outage, timeout, too few stars) -- a network blip must not
    # be able to permanently stall every future promotion for the rest of a run; 5.5-F's DEV-side
    # `far_cap` penalty remains the backstop against a genuinely bad candidate regardless. See
    # `evaluation/promotion_gate.py::check_promotion_candidate`'s docstring for the full pass/
    # fail/infra classification.
    #
    # Defaults to False, same off-by-default convention as `reliability_check_enabled` before its
    # own live-verification flip (Phase 5.0-A, PR #97): this is NEW machinery sitting in the
    # promotion HOT PATH (every promotion event, not once per run) and must be proven end-to-end
    # against live MAST data by a manual, human-triggered run before being trusted as an
    # always-on gate -- this project's standing rule that a real-data check against live MAST is
    # manually triggered, not run by an agent unprompted. Do not flip this true without such a
    # run (see docs/ROADMAP.md's Phase 5.5-B entry for its rollout checklist).
    promotion_reliability_gate_enabled: bool = False


def load_selection_config(path: Path) -> SelectionConfig:
    return SelectionConfig.model_validate(yaml.safe_load(Path(path).read_text()))


def rank_softmax_probs(n: int, temperature: float) -> np.ndarray:
    """softmax(-rank / T) over `n` ranked pool entries, rank 0 = fittest. Pure function of `n`
    and `temperature` ONLY -- by construction it does not take fitness values at all, which is
    the point (Phase 2.4 / B2): sampling pressure depends only on relative ORDER, not on the
    magnitude or spread of the underlying fitness values, so it stays meaningful whether the
    archive's F(q) values are tightly bunched near convergence or widely spread early in a run.

    Extracted as the single shared implementation so both the live sampler
    (`Archive.sample_parents`) and `selection_simulation.py`'s offline replay call the exact same
    function, not two independently-drifting reimplementations -- see
    `tests/test_evolution_archive.py`'s and `tests/test_selection_simulation.py`'s load-bearing
    checks for this.

    Callers MUST pass `n` for a pool already sorted by the canonical tie-break order
    (`Archive.sampleable`'s `(-fitness, signature)`) -- rank is positional, so a differently
    ordered pool silently produces a different (wrong) probability assignment to each entry.
    `- logits.max()` is the standard numerically-stable softmax shift; it does not change the
    resulting probabilities."""
    if n <= 0:
        return np.array([], dtype=float)
    ranks = np.arange(n, dtype=float)
    logits = -ranks / temperature
    weights = np.exp(logits - logits.max())
    return weights / weights.sum()


def _hash64(*parts) -> int:
    """First 8 bytes of sha256 over the repr of the parts -- the deterministic RNG seed
    derivation used for parent sampling (same idiom as loop.py's content hashes)."""
    digest = hashlib.sha256(repr(parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


@dataclass
class ArchiveEntry:
    # WARNING (Phase 4.3, docs/ROADMAP.md): the held-out DR25-style reliability check
    # (evaluation/reliability_check.py) writes to its own wholly separate `reliability_checks`
    # store table -- NEVER join it in here or into `get_active_archive`/`_archive_digest`/
    # anything else that feeds this class or the LLM prompt. That table exists specifically to
    # stay invisible to the model; see `store.py`'s `reliability_checks` table comment for the
    # matching warning from the other side.
    archive_id: int
    signature: str
    candidate_id: int | None  # None = the BLS baseline
    fitness: float
    threshold: float | None
    recall_weak: float | None
    recall_moderate: float | None
    source_len: int
    status: str
    hypothesis: str | None = None
    source_code: str | None = None
    # pAUC-gate status at insertion time (loop.py; formerly the "FPR-gate", renamed in Phase 0.1
    # -- see fitness.py::partial_auc): only ever computed for challengers (fitness > champion at
    # insertion) -- None for the baseline, for reference entries, and for legacy rows predating
    # this feature (or predating the pAUC rename -- their pre-rename fpr/fpr_gated values are left
    # in the DB's legacy columns, unread here). A point-in-time snapshot against whichever champion
    # was current at insertion, same convention as promotion_attempts.pauc_regression_flagged -- it
    # can go stale if the champion later changes, that's expected and consistent, not a bug to fix
    # here.
    pauc: float | None = None
    pauc_gated_vs_champion_pauc: float | None = None
    pauc_gated: bool | None = None
    # Display-only recall on the "easy" case (fitness.py::DISPLAY_CASES) -- never part of
    # fitness/signature/selection, just surfaced in the LLM prompt (loop.py::_program_block_for)
    # so a "recall gets worse on easier signals" bug is visible to the model, not just the deploy
    # log's monotonicity_warning. Defaults to None so existing positional/keyword construction
    # sites (including tests predating this field) don't need updating.
    recall_easy: float | None = None
    # Phase 3 (docs/ROADMAP.md 3.1): the representative candidate's own `<approach>` self-
    # declaration (llm/prompts.py::extract_approach), already normalized to one of
    # `llm/directions.py::APPROACH_AXES` (or `UNSPECIFIED_AXIS`) by the time it lands here --
    # `store.get_active_archive`'s join pulls it straight off `candidates.approach_axis`, so this
    # field is never independently persisted on the archive row itself, just mirrored from
    # whichever candidate is currently the representative. None (the default) covers both a legacy
    # row from before this column existed and the baseline/reference entries, which have no
    # candidate row at all -- `_approach_axis` folds either case to `UNSPECIFIED_AXIS`, never a
    # rejection or a crash.
    approach_axis: str | None = None
    # Phase 2.4 (B4b): the most recent fresh-seed de-biased re-evaluation of THIS entry's
    # representative source, if any (see evolution/champion_reeval.py). Deliberately never fed
    # back into `fitness`/eviction/admission/sampling -- it exists purely for display and for
    # future promotion-attempt comparisons to consult explicitly, so it can never silently
    # override the promotion-time score already recorded in `promotion_attempts`/RESEARCH_LOG.
    reeval_fitness: float | None = None
    reeval_pauc: float | None = None
    reeval_candidate_id: int | None = None
    reeval_at: str | None = None
    # Phase 5.0 (docs/ROADMAP.md): the most recent reeval ATTEMPT's outcome ('ok', or one of
    # champion_reeval.py's failure _OUTCOMES) -- distinct from the fields above, which only ever
    # get written on a genuinely successful reeval. None means "never attempted" (covers both a
    # legacy pre-migration row and a row with no reeval attempt at all). See
    # champion_reeval.py::classify_reeval_gap.
    reeval_status: str | None = None
    # Phase 5.5-F: the three FACTORS behind `fitness`, persisted separately rather than only the
    # product F' = f_recall * far_penalty. Keeping them apart is the whole point -- with only the
    # product, a zero is ambiguous between three completely different situations that call for
    # completely different responses:
    #   * f_recall == 0        -> the detector found nothing (a capability problem)
    #   * far_penalty == 0     -> it found things but fires on real noise (a reliability problem)
    #   * far_real == 1.0 with every real_far row crashed -> it cannot even run on real inverted
    #                             flux (a robustness problem)
    # Collapsing those into one number is precisely the loss of visibility that let candidate 245
    # look like a good detector. All three are None for legacy rows, for the baseline/reference
    # entries, and whenever the real_far axis is disabled.
    f_recall: float | None = None
    far_real: float | None = None
    far_penalty: float | None = None

    @property
    def is_baseline(self) -> bool:
        return self.status == BASELINE_STATUS


class Archive:
    """In-memory mirror of the `archive` table for one scope, kept consistent with the store on
    every mutation. Load once per run_evolution call; mutations go through insert()/-helpers so
    DB and memory never diverge."""

    def __init__(
        self,
        store: EvolutionStore,
        scope_key: str,
        universe: list[ItemKey],
        config: SelectionConfig,
        run_seed: int,
        # Phase 5.5-F: whether this run's funnel is producing real_far rows
        # (`FunnelConfig.real_far_enabled`). Threaded in from loop.py rather than read off
        # SelectionConfig, because it is a FUNNEL-shape fact -- it belongs to
        # `funnel_config_hash`/`scope_key`, and putting it on SelectionConfig would bust the
        # unrelated selection-config hash instead.
        #
        # It is what distinguishes the two disjoint undefined-value cases in `fitness()`: a
        # candidate with no real_far rows in a run where the axis is ON never completed the
        # sub-stage (budget exhaustion or a rejected sub-stage) and must score None -- undefined,
        # NOT silently unpenalized, which would be a fresh instance of the exact bug 5.5-F
        # exists to close. With the axis off, the same row set is just pre-5.5-F data and scores
        # f_recall as it always did.
        require_real_far: bool = False,
    ) -> None:
        self.store = store
        self.scope_key = scope_key
        self.universe = universe
        self.config = config
        self.run_seed = run_seed
        self.require_real_far = require_real_far
        self.entries: list[ArchiveEntry] = [
            ArchiveEntry(**row) for row in store.get_active_archive(scope_key)
        ]

    # ---------------------------------------------------------------- scoring

    def score(self, rows: list[dict], require_real_far: bool | None = None) -> ScoredRows:
        """Score one candidate's rows. `require_real_far` defaults to this archive's setting;
        pass it explicitly only to override for a row set the requirement should not apply to
        (see `seed_baseline`)."""
        return score_rows(
            rows,
            self.config.q,
            self.universe,
            require_real_far=(
                self.require_real_far if require_real_far is None else require_real_far
            ),
        )

    # ---------------------------------------------------------------- insertion

    def seed_baseline(self, rows: list[dict], run_id: str) -> ScoredRows:
        """Ensure the BLS baseline occupies its behavioral cluster (idempotent across resumed
        invocations sharing this scope). The baseline cluster is never evicted, so parent
        sampling always has a floor to fall back to.

        Phase 1.2: also computes and sets the baseline's own pauc = partial_auc(rows, q) so the
        baseline cluster -- present in every prompt -- finally shows a pAUC number (closed per
        docs/phase1_plan_draft.md section 7 Q1 / phase1_plan_review.md section C: free post-
        Phase-0, since `generations.champion_pauc` at gen 0 already computes this exact value).
        If a baseline entry already exists (idempotent resume) with `pauc is None` -- a legacy
        scope seeded before this field existed -- it is backfilled here via
        `store.update_archive_pauc`, both in the DB and in memory, rather than left stale.

        Phase 5.5-F: scored with `require_real_far=False` even when the run's axis is ON, and the
        asymmetry with candidate scoring is deliberate. That flag exists to catch a CANDIDATE that
        was supposed to produce real_far rows and didn't -- which for a candidate means its
        sub-stage was skipped (budget exhaustion or a rejected sub-stage) and its fitness is
        genuinely undefined. The baseline is TRUSTED in-process code, not a sandboxed candidate on
        a runtime budget: it has no way to "skip" the pass, so absent rows here mean legacy/cached
        rows from before this feature, not an unmeasured candidate. Scoring those None would take
        an un-penalizable NOT NULL violation on `archive.fitness` (the baseline cluster is
        mandatory and never evicted) in exchange for no signal. Note this is NOT an exemption from
        the penalty: `loop.py::_baseline_real_far_rows` mirrors real_far rows onto both trusted
        comparators, so in a live run the baseline HAS them and is penalized on the same footing
        as every candidate."""
        scored = self.score(rows, require_real_far=False)
        if scored.signature is None:
            raise ValueError("baseline rows produced no scoreable signature (no control rows?)")
        baseline_pauc = partial_auc(rows, self.config.q)
        existing_baseline = next((e for e in self.entries if e.status == BASELINE_STATUS), None)
        if existing_baseline is not None:
            if existing_baseline.pauc is None and baseline_pauc is not None:
                self.store.update_archive_pauc(existing_baseline.archive_id, baseline_pauc)
                existing_baseline.pauc = baseline_pauc
            return scored
        archive_id = self.store.insert_archive_entry(
            self.scope_key,
            scored.signature,
            None,
            scored.fitness,
            scored.q,
            scored.threshold,
            (scored.recall_by_case or {}).get("weak", {}).get("recall"),
            (scored.recall_by_case or {}).get("moderate", {}).get("recall"),
            source_len=0,
            status=BASELINE_STATUS,
            generation=0,
            run_id=run_id,
            pauc=baseline_pauc,
            recall_easy=(scored.recall_by_case or {}).get("easy", {}).get("recall"),
        )
        self.entries.append(
            ArchiveEntry(
                archive_id,
                scored.signature,
                None,
                scored.fitness or 0.0,
                scored.threshold,
                (scored.recall_by_case or {}).get("weak", {}).get("recall"),
                (scored.recall_by_case or {}).get("moderate", {}).get("recall"),
                0,
                BASELINE_STATUS,
                pauc=baseline_pauc,
                recall_easy=(scored.recall_by_case or {}).get("easy", {}).get("recall"),
            )
        )
        return scored

    def insert(
        self,
        candidate_id: int,
        scored: ScoredRows,
        source_code: str,
        hypothesis: str | None,
        generation: int,
        run_id: str,
        status: str = ACTIVE_STATUS,
        pauc: float | None = None,
        pauc_gated_vs_champion_pauc: float | None = None,
        pauc_gated: bool | None = None,
        approach_axis: str | None = None,
    ) -> str:
        """Admission per the plan's rules. Returns one of:
        - "new_cluster": behaviorally novel, inserted (evicting the worst cluster if over
          capacity);
        - "replaced_representative": same signature as an existing cluster but SHORTER source --
          identical behavior, more parsimonious program (F is identical by construction, no
          score comparison involved);
        - "cluster_member": same signature, not shorter -- recorded on the candidate row only
          (candidates.signature makes membership reconstructible), archive unchanged.

        Reference entries sit outside clustering entirely: inserting with
        status=REFERENCE_STATUS always creates its own row (never merges into a cluster), and
        the dedup lookup below ignores reference entries -- otherwise a candidate that evolves
        the reference's exact behavior would be swallowed as a "member" of an unsampleable
        cluster and permanently suppressed.

        `pauc`: the representative's own pAUC(q) (fitness.py::partial_auc), computed
        UNCONDITIONALLY for every archived candidate as of Phase 1.2 (not just challengers) --
        always written on `new_cluster`, and on `replaced_representative` always overwritten with
        the NEW representative's value when not None (it describes the code now being shown, same
        as `fitness`/`threshold`/`recall_*`). Leave at the None default only when the caller
        genuinely has no value (there shouldn't be one after Phase 1.2, but the default exists so
        older/degenerate call sites don't need updating).

        `pauc_gated_vs_champion_pauc`/`pauc_gated` (the gate triple, minus `pauc` itself as of
        Phase 1.2): only meaningful for a challenger (this candidate's fitness > the champion's at
        insertion time) -- callers that haven't computed a pAUC-gate outcome for this candidate
        (e.g. `run_reference_benchmark`'s REFERENCE_STATUS insert, or a non-challenger replace)
        must leave these at their None default so an existing entry's pauc_gated flag is never
        silently cleared -- see `update_archive_representative`'s docstring."""
        if scored.signature is None or scored.fitness is None:
            raise ValueError("cannot archive an unscored candidate")

        recall_easy = (scored.recall_by_case or {}).get("easy", {}).get("recall")
        use_grid = self.config.novelty_mode == "grid" and pauc is not None
        existing = None
        if status != REFERENCE_STATUS:
            if use_grid:
                cell = self._grid_cell(pauc, recall_easy, approach_axis)
                # Deliberately ACTIVE_STATUS only, unlike the signature_exact branch below.
                # Baseline's coarse (pauc_bin, easy_recall_bin) cell is common ground for many
                # genuinely distinct candidates -- colliding with it is nowhere near the rare,
                # behaviorally-meaningful event an EXACT signature match against baseline is. If
                # baseline stayed eligible here, any novel candidate landing in baseline's cell
                # would hit the "existing.status != ACTIVE_STATUS -> replace=False" branch below
                # and be silently discarded as a `cluster_member` instead of archived -- collapsing
                # grid mode's admission rate far below what it's meant to measure (see the
                # selection_simulation.py sparsity replay this was found against). Baseline still
                # participates fully in `sampleable()`/parent sampling; it's excluded only from
                # this cell-collision check.
                existing = next(
                    (
                        e
                        for e in self.entries
                        if e.status == ACTIVE_STATUS and self._entry_cell(e) == cell
                    ),
                    None,
                )
            else:
                # signature_exact (default) -- OR grid mode's fallback when `pauc` wasn't
                # supplied (see `use_grid` above): a real cell can't be computed without it, and
                # falling back to the original exact-signature test is strictly safer than
                # either skipping admission or inventing a cell from partial information.
                existing = next(
                    (
                        e
                        for e in self.entries
                        if e.signature == scored.signature
                        and e.status in (ACTIVE_STATUS, BASELINE_STATUS)
                    ),
                    None,
                )
        if existing is not None:
            # Baseline's source_len=0 sentinel can never be undercut -- by design: the baseline
            # cluster's representative stays the baseline itself, not candidate code. Reference
            # entries likewise keep their own representative.
            if use_grid and existing.status == ACTIVE_STATUS:
                # Grid mode: a cell can hold candidates with genuinely different signatures/
                # fitness (that's the whole point -- the grid merges different item-level
                # behavior into one coarse bucket), so "keep the fitter one" (the plan's
                # generalization of today's "shorter source wins" rule) must also refresh
                # fitness/threshold/recall/signature on replacement, not just the representative
                # pointer + source_len the signature_exact path updates (those are guaranteed
                # identical there by construction -- not true here).
                replace = scored.fitness > existing.fitness
            elif existing.status == ACTIVE_STATUS:
                replace = 0 < len(source_code) < existing.source_len
            else:
                replace = False
            if replace:
                self.store.update_archive_representative(
                    existing.archive_id,
                    candidate_id,
                    len(source_code),
                    pauc=pauc,
                    pauc_gated_vs_champion_pauc=pauc_gated_vs_champion_pauc,
                    pauc_gated=pauc_gated,
                    signature=scored.signature if use_grid else None,
                    fitness=scored.fitness if use_grid else None,
                    threshold=scored.threshold if use_grid else None,
                    recall_weak=(
                        (scored.recall_by_case or {}).get("weak", {}).get("recall")
                        if use_grid
                        else None
                    ),
                    recall_moderate=(
                        (scored.recall_by_case or {}).get("moderate", {}).get("recall")
                        if use_grid
                        else None
                    ),
                    recall_easy=recall_easy if use_grid else None,
                )
                existing.candidate_id = candidate_id
                existing.source_len = len(source_code)
                existing.hypothesis = hypothesis
                existing.source_code = source_code
                existing.approach_axis = approach_axis
                if pauc is not None:
                    existing.pauc = pauc
                if pauc_gated is not None:
                    existing.pauc_gated_vs_champion_pauc = pauc_gated_vs_champion_pauc
                    existing.pauc_gated = pauc_gated
                if use_grid:
                    existing.signature = scored.signature
                    existing.fitness = scored.fitness
                    existing.threshold = scored.threshold
                    existing.recall_weak = (
                        (scored.recall_by_case or {}).get("weak", {}).get("recall")
                    )
                    existing.recall_moderate = (
                        (scored.recall_by_case or {}).get("moderate", {}).get("recall")
                    )
                    existing.recall_easy = recall_easy
                return "replaced_representative"
            return "cluster_member"

        archive_id = self.store.insert_archive_entry(
            self.scope_key,
            scored.signature,
            candidate_id,
            scored.fitness,
            scored.q,
            scored.threshold,
            (scored.recall_by_case or {}).get("weak", {}).get("recall"),
            (scored.recall_by_case or {}).get("moderate", {}).get("recall"),
            source_len=len(source_code),
            status=status,
            generation=generation,
            run_id=run_id,
            pauc=pauc,
            pauc_gated_vs_champion_pauc=pauc_gated_vs_champion_pauc,
            pauc_gated=pauc_gated,
            recall_easy=(scored.recall_by_case or {}).get("easy", {}).get("recall"),
            f_recall=scored.f_recall,
            far_real=scored.far_real,
            far_penalty=scored.far_penalty,
        )
        self.entries.append(
            ArchiveEntry(
                archive_id,
                scored.signature,
                candidate_id,
                scored.fitness,
                scored.threshold,
                (scored.recall_by_case or {}).get("weak", {}).get("recall"),
                (scored.recall_by_case or {}).get("moderate", {}).get("recall"),
                len(source_code),
                status,
                hypothesis,
                source_code,
                pauc,
                pauc_gated_vs_champion_pauc,
                pauc_gated,
                recall_easy=(scored.recall_by_case or {}).get("easy", {}).get("recall"),
                approach_axis=approach_axis,
                f_recall=scored.f_recall,
                far_real=scored.far_real,
                far_penalty=scored.far_penalty,
            )
        )
        self._evict_if_over_capacity()
        return "new_cluster"

    def _evict_if_over_capacity(self) -> None:
        active = [e for e in self.entries if e.status == ACTIVE_STATUS]
        while (
            len(active) + sum(1 for e in self.entries if e.status == BASELINE_STATUS)
            > self.config.archive_capacity
        ):
            # Lowest fitness first. Tie-break: in grid mode (B1), the k-NN Hamming-distance
            # redundancy score (`_knn_redundancy` -- smaller = more redundant with its nearest
            # neighbors in signature space, evicted first) is inserted BEFORE the old
            # (-source_len, -candidate_id) tie-break, per the plan's "k-NN Hamming distance ...
            # used only as a same-cell capacity-eviction tiebreaker" -- informative eviction
            # (redundant behavior goes first) without making Hamming distance an admission test.
            # signature_exact mode (default) is byte-identical to the pre-Phase-2.4 rule: longer
            # source loses, then higher candidate id (older/larger loses). Baseline and reference
            # entries are never candidates for eviction.
            if self.config.novelty_mode == "grid":
                victim = min(
                    active,
                    key=lambda e: (
                        e.fitness,
                        self._knn_redundancy(e, active),
                        -e.source_len,
                        -(e.candidate_id or 0),
                    ),
                )
            else:
                victim = min(
                    active,
                    key=lambda e: (e.fitness, -e.source_len, -(e.candidate_id or 0)),
                )
            self.store.evict_archive_entry(victim.archive_id)
            self.entries.remove(victim)
            active.remove(victim)

    # ---------------------------------------------------------------- novelty grid (B1)

    def _approach_axis(self, raw: str | None) -> str:
        """Phase 3 (docs/ROADMAP.md 3.1): fold one candidate's raw `<approach>` self-declaration
        (as stored on `candidates.approach_axis` -- see `ArchiveEntry.approach_axis`'s docstring)
        onto one of `llm/directions.py::APPROACH_AXES`, via `normalize_approach_axis` (never
        raises; `None`/garbled/unknown text -> `UNSPECIFIED_AXIS`). Before this PR every candidate
        fell into a single hardcoded 'unspecified' bucket -- see git blame for that history. Kept
        as its own method (not inlined) so the call site (`_grid_cell`) doesn't need to know
        anything about normalization."""
        return normalize_approach_axis(raw)

    @staticmethod
    def _quantile_bin_edges(values: list[float | None], n_bins: int) -> list[float]:
        """`n_bins - 1` interior quantile edges over the archive's OWN live `values` at admission
        time (not a fixed grid over the metric's structural [0, 1] range) -- bins stay populated
        as the score distribution shifts over a run, rather than most candidates landing in
        whichever single bin covers wherever this run's scores actually happen to sit. Falls back
        to evenly spaced edges over [0, 1] when there are fewer than 2 finite values to derive
        quantiles from (e.g. before any non-baseline candidate has been scored) -- a degenerate
        input to `np.quantile` is not a meaningfully different case, just an explicitly defined
        one."""
        finite = sorted(v for v in values if v is not None)
        if n_bins <= 1:
            return []
        if len(finite) < 2:
            return [i / n_bins for i in range(1, n_bins)]
        qs = [i / n_bins for i in range(1, n_bins)]
        return [float(x) for x in np.quantile(np.asarray(finite, dtype=float), qs)]

    @staticmethod
    def _bin_index(value: float | None, edges: list[float]) -> int:
        if value is None:
            return 0
        idx = 0
        for edge in edges:
            if value > edge:
                idx += 1
            else:
                break
        return idx

    def _grid_cell(
        self,
        pauc: float | None,
        recall_easy: float | None,
        approach_axis: str | None = None,
    ) -> tuple[str, int, int]:
        """`(approach_axis, pauc_bin, easy_recall_bin)` -- the MAP-Elites-style descriptor cell a
        candidate occupies (Phase 2.4 / B1; Phase 3 added the real `approach_axis` dimension --
        previously every candidate folded to a single 'unspecified' bucket here). Bin edges are
        recomputed from the CURRENT sampleable pool every call rather than cached -- this is a pure
        function of already-persisted store state (no RNG, no clock), consistent with this
        module's determinism contract, and it means the grid tightens/loosens automatically as the
        archive's own score spread evolves. `approach_axis` is the RAW `<approach>` declaration
        (or None) -- normalized here via `_approach_axis`, not by the caller."""
        pool = [e for e in self.entries if e.status in (ACTIVE_STATUS, BASELINE_STATUS)]
        pauc_edges = self._quantile_bin_edges(
            [e.pauc for e in pool], self.config.novelty_grid_pauc_bins
        )
        recall_edges = self._quantile_bin_edges(
            [e.recall_easy for e in pool], self.config.novelty_grid_easy_recall_bins
        )
        return (
            self._approach_axis(approach_axis),
            self._bin_index(pauc, pauc_edges),
            self._bin_index(recall_easy, recall_edges),
        )

    def _entry_cell(self, entry: ArchiveEntry) -> tuple[str, int, int]:
        return self._grid_cell(entry.pauc, entry.recall_easy, entry.approach_axis)

    def _knn_redundancy(self, entry: ArchiveEntry, pool: list[ArchiveEntry]) -> float:
        """Mean Hamming distance (fitness.py::hamming_distance, over the raw behavioral-signature
        bit-vector) from `entry` to its `novelty_grid_knn_k` nearest neighbors in `pool` --
        SMALLER means `entry` is more redundant with what the archive already keeps elsewhere,
        which is exactly what should be evicted first once fitness ties. Returns +inf (never the
        eviction victim on this axis) when there are no other entries to compare against, so a
        lone candidate is never penalized for having no neighbors."""
        others = [e for e in pool if e is not entry]
        if not others:
            return float("inf")
        k = max(1, min(self.config.novelty_grid_knn_k, len(others)))
        distances = sorted(hamming_distance(entry.signature, o.signature) for o in others)
        return sum(distances[:k]) / k

    # ---------------------------------------------------------------- sampling

    def temperature(self, generation: int) -> float:
        """Fixed rank-softmax temperature (Phase 2.4 / B2 -- no anneal schedule; `generation` is
        accepted only for call-site/log-line compatibility with the pre-B2 signature and is not
        used). See `SelectionConfig.rank_softmax_temperature`."""
        return self.config.rank_softmax_temperature

    def sampleable(self) -> list[ArchiveEntry]:
        """Cluster representatives eligible as parents: active + baseline, never reference
        entries (a reference detector like the hand-written TLS-like control must not leak the
        known answer into prompts). Sorted by (fitness desc, signature) for a deterministic
        iteration order independent of insertion history.

        Deliberately does NOT exclude or downweight `pauc_gated` entries -- verified live
        (2026-08-24, under the legacy FPR metric this gate's semantics carried forward from) that
        the gated metric is a genuinely separate axis from F(q): a gated candidate can still
        represent a real, valuable structural idea worth recombining, and excluding it risks
        losing the only path to a future candidate that keeps the good idea and fixes the
        regression. The actual cost (wasted LLM calls re-deriving an already-known-bad trick) is
        addressed instead by surfacing the gate outcome in the prompt when such an entry IS
        sampled (see llm/prompts.py::build_program_block's pauc_gate_note param) -- do not "fix"
        this into silent exclusion without re-deriving why that tradeoff was rejected.

        Phase 5.5-F -- the zero-region tie-break. The sort key gained a middle term, `far_real`,
        making it `(-fitness, far_real, signature)`. This is REQUIRED by 5.5-F's preregistered
        decision rule at the measured `z` (the fraction of currently-scoring archive candidates
        driven to F'=0 by the new real-noise penalty; the offline replay measured z in the
        0.25-0.50 band, which is exactly the band that mandates this term).

        Why it is needed there and only there: folding `far_penalty` into fitness creates a
        genuine ZERO REGION -- every candidate at or above `far_cap` scores exactly 0.0, so a
        meaningful slice of the archive becomes tied at the top-level key. Without a tie-break
        those ties would be broken by `signature` alone, i.e. by an arbitrary hash, which would
        make parent sampling among the penalized entries effectively random with respect to how
        badly they actually failed. Ordering by `far_real` ascending inside a fitness tie means
        that when the search is forced to draw from penalized candidates, it draws the ones
        CLOSEST to passing first.

        It is a STRICT REFINEMENT of the previous key and provably a no-op wherever fitnesses
        differ: `far_real` is only ever consulted after `-fitness` compares equal. Determinism is
        preserved -- `far_real` is a float on a fixed 1/(2K) grid and `signature` still breaks any
        residual tie, so the total order is still total. `None` far_real (legacy rows, the
        baseline/reference entries, runs with the axis disabled) sorts as -1.0, i.e. ahead of
        every measured value: an unmeasured entry is not evidence of failure and must not be
        demoted below one that measurably failed."""
        pool = [e for e in self.entries if e.status in (ACTIVE_STATUS, BASELINE_STATUS)]
        return sorted(
            pool,
            key=lambda e: (-e.fitness, -1.0 if e.far_real is None else e.far_real, e.signature),
        )

    def sample_parents(
        self, generation: int, slot: int
    ) -> tuple[ArchiveEntry, ArchiveEntry | None, float, str]:
        """Draw (parent, inspiration) without replacement from cluster representatives with
        probability rank-softmax(-rank/T) (Phase 2.4 / B2 -- see `rank_softmax_probs`). Returns
        (parent, inspiration_or_None, temperature, rng_key). With a single cluster in the archive
        the inspiration is None. Deterministic given (run_seed, generation, slot) and archive
        state: `sampleable()`'s (-fitness, signature) sort fixes both the rank order and the
        tie-break, so two calls against identical archive state draw identically."""
        pool = self.sampleable()
        if not pool:
            raise ValueError("archive is empty -- seed_baseline must run before sampling")

        temp = self.temperature(generation)
        rng_key = f"parents:{self.run_seed}:{generation}:{slot}"
        rng = np.random.default_rng(_hash64(self.run_seed, "parents", generation, slot))

        probs = rank_softmax_probs(len(pool), temp)

        if len(pool) == 1:
            return pool[0], None, temp, rng_key
        idx = rng.choice(len(pool), size=2, replace=False, p=probs)
        return pool[int(idx[0])], pool[int(idx[1])], temp, rng_key

    def best(self) -> ArchiveEntry:
        return self.sampleable()[0]

    def digest_sample(
        self,
        generation: int,
        slot: int,
        k: int | None,
        parent: ArchiveEntry | None = None,
    ) -> list[ArchiveEntry]:
        """Digest entries to render for one slot's prompt (Phase 2.2,
        docs/ROADMAP.md -- `PromptingConfig.digest_sample_k`). `k=None` (the default, matching
        every run before this method existed) returns `sampleable()` UNCHANGED -- a hard
        regression requirement, since the digest is what every slot's prompt has always shown in
        full (see `test_digest_sample_k_none_is_byte_identical_to_full_digest`).

        When `k` is set, subsamples down to (approximately) `k` entries, deterministically seeded
        via the same `_hash64(run_seed, ...)` idiom `sample_parents` uses (a distinct namespace
        tag, "digest", so the two draws never collide). Two inclusion guarantees take priority
        over `k` itself and can push the returned count above `k` when `k` is very small: `best()`
        (the top cluster -- the digest's "avoid re-proposing this" anchor) and the slot's OWN
        sampled parent's cluster. Pass `parent` (the same `ArchiveEntry` the caller already drew
        via `sample_parents(generation, slot)` for this slot's PARENT block) to avoid a second,
        redundant softmax-over-pool + RNG draw here -- `sample_parents` is deterministic and
        side-effect-free, so calling it twice would return the identical entry anyway, just at the
        cost of doing the work again every slot. When `parent` is omitted (e.g. a standalone
        caller like `render_prompt_snapshot.py` that hasn't already drawn one), this method falls
        back to calling `sample_parents(generation, slot)` itself. Either way the digest is
        guaranteed to reproduce the exact same parent this slot's prompt already shows in its
        PARENT block, so it's never missing the one program the prompt is asking the model to
        improve on. The remaining budget (`k` minus however many of the 1-2 guaranteed entries are
        distinct) is filled by an unseeded-elsewhere `np.random.default_rng` draw without
        replacement over the rest of the sampleable pool. The returned list preserves
        `sampleable()`'s own (fitness desc, signature) order, not draw order, so a sampled digest
        still reads best-to-worst like the full one.

        Cache-cost tradeoff (docs/ROADMAP.md Track A / the linked plan's D3, accepted not fixed):
        making the digest per-slot means a `population > max_concurrent_candidates` second
        dispatch wave's digest no longer byte-matches wave one's already-cached prefix -- see
        `loop.py`'s digest-by-slot wiring. This is a narrow, documented cost, measurable via
        `scripts/render_prompt_snapshot.py` (which exercises this same code path under a
        `digest_sample_k`-set config), not something this method tries to avoid."""
        pool = self.sampleable()
        if k is None or k >= len(pool):
            return pool
        best = self.best()
        if parent is None:
            parent, _inspiration, _temperature, _rng_key = self.sample_parents(generation, slot)
        required_signatures = {best.signature, parent.signature}
        rest = [e for e in pool if e.signature not in required_signatures]
        n_more = max(0, k - len(required_signatures))
        chosen_signatures = set(required_signatures)
        if n_more > 0 and rest:
            rng = np.random.default_rng(_hash64(self.run_seed, "digest", generation, slot))
            idx = rng.choice(len(rest), size=min(n_more, len(rest)), replace=False)
            chosen_signatures.update(rest[int(i)].signature for i in idx)
        return [e for e in pool if e.signature in chosen_signatures]
