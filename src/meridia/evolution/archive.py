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
from pydantic import BaseModel

from meridia.evolution.fitness import ItemKey, ScoredRows, score_rows
from meridia.evolution.store import EvolutionStore

BASELINE_STATUS = "baseline"
ACTIVE_STATUS = "active"
REFERENCE_STATUS = "reference"  # displayed, never sampled as a parent (e.g. TLS-like control)


class SelectionConfig(BaseModel):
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
    # A significant, otherwise-winning candidate whose legacy FPR (context.py::
    # false_positive_rate) exceeds champion FPR + this value is GATED -- excluded from winning
    # promotion this generation (loop.py's promotion loop), not just flagged/logged. Raised
    # 0.0 -> 0.05 on 2026-08-24 (RESEARCH_LOG.md: "FPR-gating decision: deferred pending real
    # signal, not a threshold guess") once real post-bugfix data existed to check against: the
    # two validated post-archive-redesign pilot runs' promotion_attempts rows show FPR values
    # clustering 0.815-0.968 against a champion baseline of ~0.963 -- the one historical
    # fpr_regression_flagged=1 row was a +0.005 edge over champion, exactly the noise-level flip
    # a 0.0 (any-regression) gate would have blocked on. 0.05 (5 percentage points) clears that
    # observed noise while still catching a genuine double-digit-point regression. Revisit this
    # default once a gate has actually fired against a real promotion event, not just the
    # candidate/champion comparisons sampled so far (7 rows, zero promotions, across both runs).
    # Update 2026-08-24 (run e16f168e5f5940d38a4d015b77df9e61): the trigger above has been met --
    # the gate fired against 2 independent lineages (candidates 172, 174) plus repeat re-firings
    # on 172's own lineage (176, 177, 180, 186 -- see ArchiveEntry.fpr_gated, added the same day,
    # for why that lineage kept getting resampled). Every firing was a blowout (+13 to +28 points,
    # several landing at exactly 100% FPR from a floor-collapse bug in the candidate's own
    # scoring, not a close call), and every non-firing FPR delta in this run was an improvement --
    # no row anywhere near the 0.05 boundary has occurred. That means there's no data supporting a
    # DIFFERENT number, only confirmation that 0.05 correctly separates "real regression" from
    # "noise" in every case observed so far. Left unchanged. Re-evaluate only once a
    # promotion-eligible candidate's FPR regression actually lands close to this boundary
    # (roughly 0.02-0.15 past champion), where the exact value would matter.
    fpr_regression_tolerance: float = 0.05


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
    # FPR-gate status at insertion time (loop.py, PR "tag FPR-gated archive entries"): only ever
    # computed for challengers (fitness > champion at insertion) -- None for the baseline, for
    # reference entries, and for legacy rows predating this feature. A point-in-time snapshot
    # against whichever champion was current at insertion, same convention as
    # promotion_attempts.fpr_regression_flagged -- it can go stale if the champion later changes,
    # that's expected and consistent, not a bug to fix here.
    fpr: float | None = None
    fpr_gated_vs_champion_fpr: float | None = None
    fpr_gated: bool | None = None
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
        sampling always has a floor to fall back to."""
        scored = self.score(rows)
        if scored.signature is None:
            raise ValueError("baseline rows produced no scoreable signature (no control rows?)")
        if any(e.status == BASELINE_STATUS for e in self.entries):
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
        fpr: float | None = None,
        fpr_gated_vs_champion_fpr: float | None = None,
        fpr_gated: bool | None = None,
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

        `fpr`/`fpr_gated_vs_champion_fpr`/`fpr_gated`: only meaningful for a challenger (this
        candidate's fitness > the champion's at insertion time) -- callers that haven't computed
        an FPR-gate outcome for this candidate (e.g. `run_reference_benchmark`'s REFERENCE_STATUS
        insert, or a non-challenger replace) must leave these at their None default so an existing
        entry's fpr_gated flag is never silently cleared -- see `update_archive_representative`'s
        docstring."""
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
                    fpr=fpr,
                    fpr_gated_vs_champion_fpr=fpr_gated_vs_champion_fpr,
                    fpr_gated=fpr_gated,
                )
                existing.candidate_id = candidate_id
                existing.source_len = len(source_code)
                existing.hypothesis = hypothesis
                existing.source_code = source_code
                if fpr_gated is not None:
                    existing.fpr = fpr
                    existing.fpr_gated_vs_champion_fpr = fpr_gated_vs_champion_fpr
                    existing.fpr_gated = fpr_gated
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
            fpr=fpr,
            fpr_gated_vs_champion_fpr=fpr_gated_vs_champion_fpr,
            fpr_gated=fpr_gated,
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
                fpr,
                fpr_gated_vs_champion_fpr,
                fpr_gated,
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

        Deliberately does NOT exclude or downweight `fpr_gated` entries -- verified live
        (2026-08-24) that FPR is a genuinely separate axis from F(q): a gated candidate can still
        represent a real, valuable structural idea worth recombining, and excluding it risks
        losing the only path to a future candidate that keeps the good idea and fixes the FPR
        regression. The actual cost (wasted LLM calls re-deriving an already-known-bad trick) is
        addressed instead by surfacing the gate outcome in the prompt when such an entry IS
        sampled (see llm/prompts.py::build_program_block's fpr_gate_note param) -- do not "fix"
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
