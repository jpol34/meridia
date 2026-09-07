"""Behavioral-signature archive and softmax parent sampling -- the selection core.

FunSearch-style, one island: candidates are clustered by EXACT equality of their behavioral
signature (fitness.py::behavioral_signature -- the bit-vector of thresholded recovery outcomes),
each cluster keeps one representative (shortest source, then lowest candidate id), and parents
for the next generation's prompts are drawn from cluster representatives with probability
softmax(F_c / T), temperature annealed over generations. Behaviorally new candidates are always
admitted (novelty pressure is structural, not a bolt-on); admission never requires a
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

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict

from meridia.evolution.fitness import ItemKey, ScoredRows, partial_auc, score_rows
from meridia.evolution.store import EvolutionStore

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
    # Softmax temperature over cluster fitness: T anneals linearly from temperature_initial to
    # temperature_min across anneal_generations, then stays at the floor. F is in [0, 1], so
    # T=0.1 means a 0.05 fitness edge multiplies sampling odds by ~e^0.5 = 1.65 -- real pressure
    # without collapsing onto the single best cluster. This is the "selectively pressure toward
    # better iterations" dial.
    temperature_initial: float = 0.10
    temperature_min: float = 0.02
    anneal_generations: int = 12
    # Cluster capacity; eviction removes the lowest-F cluster (never baseline). Far above
    # realistic candidate counts at current budgets -- exists so the softmax stays meaningful if
    # the budget is ever raised.
    archive_capacity: int = 32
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


def load_selection_config(path: Path) -> SelectionConfig:
    return SelectionConfig.model_validate(yaml.safe_load(Path(path).read_text()))


def anneal_temperature(config: SelectionConfig, generation: int) -> float:
    """Softmax temperature at `generation`, linearly annealed from `temperature_initial` to
    `temperature_min` over `anneal_generations`, then held at the floor. Extracted so both the
    live sampler and any offline temperature-schedule simulation call the exact same
    implementation, not two independently-drifting reimplementations."""
    n = max(1, config.anneal_generations)
    frac = min(1.0, max(0, generation - 1) / n)
    return max(
        config.temperature_min,
        config.temperature_initial * (1.0 - frac) + config.temperature_min * frac,
    )


def _softmax_probs(fitnesses: np.ndarray, temp: float) -> np.ndarray:
    """softmax(F / T) over cluster fitnesses -- extracted so both the live sampler and any
    offline temperature-schedule simulation call the exact same implementation, not two
    independently-drifting reimplementations. `- logits.max()` is the standard numerically-stable
    softmax shift; it does not change the resulting probabilities."""
    logits = fitnesses / temp
    weights = np.exp(logits - logits.max())
    return weights / weights.sum()


def _hash64(*parts) -> int:
    """First 8 bytes of sha256 over the repr of the parts -- the deterministic RNG seed
    derivation used for parent sampling (same idiom as loop.py's content hashes)."""
    digest = hashlib.sha256(repr(parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


@dataclass
class ArchiveEntry:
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
    ) -> None:
        self.store = store
        self.scope_key = scope_key
        self.universe = universe
        self.config = config
        self.run_seed = run_seed
        self.entries: list[ArchiveEntry] = [
            ArchiveEntry(**row) for row in store.get_active_archive(scope_key)
        ]

    # ---------------------------------------------------------------- scoring

    def score(self, rows: list[dict]) -> ScoredRows:
        return score_rows(rows, self.config.q, self.universe)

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
        `store.update_archive_pauc`, both in the DB and in memory, rather than left stale."""
        scored = self.score(rows)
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

        existing = None
        if status != REFERENCE_STATUS:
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
            if existing.status == ACTIVE_STATUS and 0 < len(source_code) < existing.source_len:
                self.store.update_archive_representative(
                    existing.archive_id,
                    candidate_id,
                    len(source_code),
                    pauc=pauc,
                    pauc_gated_vs_champion_pauc=pauc_gated_vs_champion_pauc,
                    pauc_gated=pauc_gated,
                )
                existing.candidate_id = candidate_id
                existing.source_len = len(source_code)
                existing.hypothesis = hypothesis
                existing.source_code = source_code
                if pauc is not None:
                    existing.pauc = pauc
                if pauc_gated is not None:
                    existing.pauc_gated_vs_champion_pauc = pauc_gated_vs_champion_pauc
                    existing.pauc_gated = pauc_gated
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
            # Lowest fitness first; ties -> longer source, then higher candidate id (older/larger
            # loses). Baseline and reference entries are never candidates for eviction.
            victim = min(
                active,
                key=lambda e: (e.fitness, -e.source_len, -(e.candidate_id or 0)),
            )
            self.store.evict_archive_entry(victim.archive_id)
            self.entries.remove(victim)
            active.remove(victim)

    # ---------------------------------------------------------------- sampling

    def temperature(self, generation: int) -> float:
        return anneal_temperature(self.config, generation)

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
        this into silent exclusion without re-deriving why that tradeoff was rejected."""
        pool = [e for e in self.entries if e.status in (ACTIVE_STATUS, BASELINE_STATUS)]
        return sorted(pool, key=lambda e: (-e.fitness, e.signature))

    def sample_parents(
        self, generation: int, slot: int
    ) -> tuple[ArchiveEntry, ArchiveEntry | None, float, str]:
        """Draw (parent, inspiration) without replacement from cluster representatives with
        probability softmax(F/T). Returns (parent, inspiration_or_None, temperature, rng_key).
        With a single cluster in the archive the inspiration is None. Deterministic given
        (run_seed, generation, slot) and archive state."""
        pool = self.sampleable()
        if not pool:
            raise ValueError("archive is empty -- seed_baseline must run before sampling")

        temp = self.temperature(generation)
        rng_key = f"parents:{self.run_seed}:{generation}:{slot}"
        rng = np.random.default_rng(_hash64(self.run_seed, "parents", generation, slot))

        fitnesses = np.array([e.fitness for e in pool])
        probs = _softmax_probs(fitnesses, temp)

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
