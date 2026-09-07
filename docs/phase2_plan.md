# Phase 2 implementation plan (per docs/ROADMAP.md Phase 2 + `~/.claude/plans/llm-mutation-loop-improvements.md`'s already-reviewed Phase 2 section)

Phase 0 and Phase 1 (items 0.1-0.5, 1.1-1.5) are merged and live (`configs/prompting.yaml`
defaults ON per PR-7, `dbc81ce`). This plan covers ROADMAP.md Phase 2 (2.1-2.5).

## Scope split into two tracks, per ROADMAP's own sequencing note

> "Phase 2.4/2.5 (selection math, promotion gate) is a bigger lift than originally scoped and
> probably deserves its own adversarial plan-review pass before building, given how much it
> changes."

**Track A (2.1, 2.2, 2.3)** maps directly onto the old detailed plan's Phase 2a/2b/2d/2e, which
already went through one adversarial review round (documented in that plan's revision history).
Low risk, mechanical, ships first.

**Track B (2.4, 2.5)** is new since that plan was last touched (from the second Fable research
round). No prior review. Needs its own adversarial pass before building — this document proposes
a concrete design for that pass to critique, it does not treat itself as pre-approved.

---

## Track A — Direction assignment + digest sampling (2.1-2.3)

- **A1 (= 2.1, old-plan 2a).** `src/meridia/llm/directions.py`: frozen `DIRECTION_POOL` (~8
  entries covering the 5-axis design space: whitening / template-bank / combination-statistic /
  per-event-veto / calibration — expand old plan's generic pool to name these axes explicitly
  since Phase 3's stagnation injection needs a well-defined "underrepresented axis").
  `direction_for(generation, slot, contrarian_context=None) -> str`, deterministic
  rotation (slot index mod pool size), not RNG, so siblings within one generation always differ
  when `population <= len(POOL)`. Contrarian instruction fires every Nth generation (config dial),
  built from recently-accepted archive hypotheses (source: `Archive` entries' stored `<approach>`/
  hypothesis text if present, else generic).
- **A2 (= 2.2, old-plan 2b).** `Archive.digest_sample(generation, slot, k)`: seeded via the
  existing `_hash64(run_seed, generation, slot, ...)` idiom, always includes `best()` plus the
  slot's own parent cluster. `k=None` must reproduce today's full digest byte-for-byte (regression
  guard). Cache-cost tradeoff at `population > max_concurrent_candidates` is accepted per the old
  plan's D3 analysis — not re-litigated, just implemented and measured via
  `render_prompt_snapshot.py` (already built in Phase 1's PR-6) run against a population=8 config.
- **A3 (= 2.3, old-plan 2d — already decided, this PR just documents/closes it).** No code change:
  verify `AnthropicProvider.generate` still omits `temperature` (defaults to API max 1.0) and add
  a one-line comment/docstring note plus a regression test asserting no `temperature` key is sent,
  so a future PR doesn't reintroduce a diversity-reducing lever by accident.
- **A4 (= old-plan 2e).** Migration: `parent_samples` gains `direction TEXT`, `digest_sample_ids
  TEXT` (JSON list) columns. No `llm_temperature` column (2.3/2d dropped it).
- **A5.** `PromptingConfig`/`SelectionConfig` dials: `direction_assignment_enabled` (default
  False), `contrarian_every_n_generations`, `digest_sample_k` (`None` = off, full digest).
- **A6 (new, plan-critic finding — measurement tooling doesn't exist yet).** `run_health.py` has
  `distinct_signatures_admitted` (cumulative, whole-run) but no per-generation/intra-generation
  sibling-distinctness metric and no `_hash_source`-based metric at all. Add
  `intra_generation_source_distinctness` (and a signature-distinctness variant) to `run_health.py`
  as real, scoped work in this track — not an assumption that Phase 1's PR-6 tooling already covers
  it. `compare_runs.py` needs the new field wired in too. This blocks the pre-gate step, so it
  lands before any live A/B, in the same PR as A1-A5 or a small tooling PR immediately before it.

**Tests:** rotation distinctness across slots; contrarian firing on the Nth generation + content
sourced correctly; digest-sample determinism (same seed → same sample), inclusion guarantees
(`best()` + own parent cluster always present), graceful degradation when archive smaller than k;
`k=None` byte-identical prompt to pre-Phase-2 master; `parent_samples` migration round-trip;
temperature-omission regression test (A3).

**Measurement:** same pre-gate/live-gate protocol as Phase 1 (`render_prompt_snapshot.py` pre-gate,
then a clean-arm live A/B on Railway per `docs/phase1_measurement_gate.md`'s corrected protocol).
Primary metric per ROADMAP/old-plan: intra-generation diversity (distinct `_hash_source`, distinct
signatures, distinct declared `<approach>` if Phase 3 lands first — otherwise distinct source
only). Softened-power caveat from the old plan carries forward: population=3-4 × generations=4
is 12-16 correlated sibling pairs, directional signal not proof.

---

## Track B — Selection-math overhaul (2.4) + promotion-gate rigor (2.5)

This is the part that needs a fresh adversarial review before committing to the design below.
Proposed design, to be critiqued:

### B1 — Novelty replacement (2.4, bullet 1)

Current: behavioral-signature exact-match clustering (`fitness.py::behavioral_signature`, a
bit-vector of thresholded recovery outcomes) — ROADMAP calls this "nearly vacuous, almost every
candidate reads as novel until capacity eviction."

Proposed: replace admission-to-archive novelty test with a low-dimensional descriptor grid,
MAP-Elites-style: `(approach_axis, pAUC_bin, easy_recall_bin)` where `approach_axis` comes from
Phase 3's `<approach>` self-declaration (falls back to `unspecified` bucket if absent/not yet
built), `pAUC_bin`/`easy_recall_bin` are fixed-width quantile bins computed once against the
archive's live score distribution. A candidate is novel iff no existing archive entry occupies its
exact cell; ties within a cell keep the fitter one (mirrors today's "shorter source wins" rule,
generalized). k-NN Hamming-distance over the raw bit-vector signature is the fallback/complement
named in ROADMAP. **Decided (second review pass): grid-primary, with k-NN Hamming-distance over
the raw signature used only as a same-cell capacity-eviction tiebreaker**, not as an alternative
admission test — keeps admission coarse/robust while giving informative eviction behavior, and
avoids re-opening this as a third open question mid-build. **Remaining open question:** does
a 3-axis grid with realistic bin counts (e.g. 8 approach axes x 4 pAUC bins x 3 recall bins = 96
cells) actually admit meaningfully more diversity than today's exact-match signature at
population=3-4/generations=4 scale, or is the cell count too fine to ever get revisited (same
sparsity problem, different coordinates)? Needs a synthetic/historical-archive simulation
(`selection_simulation.py` already exists for this purpose) before trusting the design, not just
argued from first principles.

### B2 — Rank-based softmax parent sampling (2.4, bullet 2)

Replace `anneal_temperature`'s linear anneal (temperature_initial -> temperature_min over
`anneal_generations`, verified inert at this project's actual 4-generation run length since the
schedule assumes ~12 generations) with **fixed-temperature softmax over ranks**, not raw fitness:
rank archive entries by fitness descending, sample `softmax(-rank / T)` at one fixed `T` (new
`SelectionConfig.rank_softmax_temperature`, no anneal schedule, no `anneal_generations` field to
retune per run length). Scale-invariant by construction (rank, not fitness magnitude). Must keep
`best()`-is-always-includable and existing sampleable()/REFERENCE-exclusion contracts.
`anneal_temperature`/`_softmax_probs` become dead code once this lands.

**Revised per plan-critic (not a one-line follow-up — real sub-task).**
`selection_simulation.py`'s entire public surface (`simulate_configs`, `ConfigConcentration`,
`format_report`) is built around `anneal_generations`/`temperature_initial`/`temperature_min` and
around raw fitness arrays with no signature/tie-break info — `load_final_archive_fitnesses`
returns a bare `np.ndarray` of floats, no candidate ids/signatures. Rank-based softmax needs a
consistent tie-break order (today `Archive.sampleable()` sorts by `(-fitness, signature)`,
`archive.py:395`), which the simulation module can't reconstruct from fitness alone. Two tests
assert the simulation calls the *exact same function* as the live sampler
(`tests/test_evolution_archive.py:199`, `tests/test_selection_simulation.py:46`) — these need a
redesign (a shared rank-softmax function the simulation and live sampler both call, replacing the
current `(fitnesses, temp)` signature with something rank/tie-break-aware), not a patch. Scope this
as its own explicit sub-task within B2, with its own test-redesign line item, not folded silently
into "update the caller."

### B3 — Isotonic/monotone completeness-curve fitness aggregation (2.4, bullet 3)

Current: per-difficulty-tier weighted formula (ROADMAP: "structurally allows and has produced the
observed 'moderate scores higher than easy' pathology — a Goodhart artifact of only weighting
weak/moderate cases"). Proposed: fit an isotonic regression (monotone, non-decreasing) of recall
against a graded difficulty/SNR axis per candidate's own stage3 rows, then aggregate as area under
that monotone curve (or a fixed-point summary of it) rather than a hand-set per-tier weight vector.
This makes SNR/depth plumbing a prerequisite for a graded difficulty axis, but **the gap is smaller
than originally described (plan-critic finding)**: `inclination_deg`/`a_rs`/`duration_days` are
already computed and already migrated/populated on `evaluation_events`
(`store.py:345-347`, `funnel.py:588-590`, `EvaluationEvent` fields at `funnel.py:371-373`) — not
missing from the codebase. What's actually missing is threading those already-persisted fields
into the `stage3_raw_rows` dicts that `fitness.py`/`archive.py` consume (the row-builder call
sites at `funnel.py:522-533` and `funnel.py:660-669` carry no such keys today), plus
`star_noise_ppm`, which genuinely doesn't exist anywhere yet (confirmed via full-file grep). B3's
real prerequisite is therefore a plumbing PR (thread 3 existing fields through + add 1 new one),
not a from-scratch measurement build. **Sequencing implication for the review to weigh in on:**
does that smaller gap still justify splitting B3 into its own follow-up phase, or is it now cheap
enough to fold into the same PR/gate cycle as B1+B2? Building B1+B2 without B3 remains coherent
either way (no shared code paths with the fitness formula).

### B4 — Promotion-gate rigor (2.5)

- **B4a. Mid-p tie handling** in `paired_bootstrap_delta`: ties at Δ=0 currently count on both
  sides of the two-sided test, making it conservative (documented defect of exact paired tests at
  small sample scale). Fix: mid-p correction (count each tie as 0.5 toward each side, or the
  equivalent randomized/averaged p-value form) with a unit test against a hand-constructed
  tied-sample case where the un-corrected version is provably too conservative.
- **B4b. Optimizer's-curse re-evaluation.** The promoted champion's stored F is the max of noisy
  per-seed estimates, biased upward by construction (regression-to-the-mean applies to any
  max-of-noisy-samples selection). After a promotion, re-evaluate the new champion on a few fresh
  injection seeds (not the seeds that won it the promotion) and store/display that
  de-biased estimate for future challengers to beat, rather than trusting the promotion-time score
  indefinitely. **Revised per plan-critic**: `replay.py`/`_resume_one_candidate`
  (`loop.py:811`) is crash-resume continuing an interrupted candidate at the *same* stage3 seeds
  (`funnel.py:819-822`'s `seed + 1000*i`) — not fresh-seed re-evaluation, wrong precedent. The
  actually-closest existing pattern is `carry_over.py`, which calls `run_funnel` directly against a
  stored `source_code` to score it under a different seed universe — build on that instead. Two
  things still need explicit handling, not left implicit: (a) a new store column/table for the
  de-biased re-eval score; (b) `Archive.scope_key` bakes `seed` into item-universe identity
  (`archive.py:17-24`), so a champion re-evaluated on fresh seeds produces rows over a *different*
  item universe than the run's own stage3 rows — `paired_bootstrap_delta` pairs by `tic_id` only
  (not `(tic_id, seed)`), so cross-seed pairing against future challengers is probably mechanically
  fine, but this must be stated and tested explicitly (a test pairing a fresh-seed re-eval against
  a same-seed challenger set, asserting the pairing key is `tic_id` and the seed mismatch doesn't
  silently corrupt the paired test). **Sharpened per second review pass:** `fitness()`
  (`fitness.py:217-229`) pools all rows for a star across seeds and computes recall as a raw
  fraction — `stage3_injection_seeds > 1` exists precisely because one seed's injection
  realization (depth/phase) has real per-star difficulty variance multiple seeds are meant to
  average out. Pairing a fresh-seed champion re-eval against a challenger's original-seed rows
  compares two candidates under different, non-identically-distributed injection realizations for
  the same star — a genuine statistical confound, not just a wiring question. The required test
  must therefore go beyond "doesn't error, uses the right key": score two *behaviorally identical*
  candidates under disjoint seed sets and assert the resulting bootstrap CI covers 0 (no
  seed-set-driven false-positive delta) — not merely that the pairing key resolves correctly.
  New store column follows the existing `ALTER TABLE ... ADD COLUMN` migration idiom already
  established in `store.py` (see its numbered migration list) rather than inventing a new pattern.
- **B4c. Racing/Hoeffding extra-seed spending on near-ties.** When `|delta_F|` is within ~2
  bootstrap standard errors of zero, spend additional evaluation seeds before deciding
  promote/reject, rather than a fixed-budget one-shot test. Needs a budget cap (this could spiral
  cost on a genuinely-tied pair) — propose a hard cap (e.g. +50% of the standard eval-seed count,
  configurable) and an explicit "still undecided after cap -> reject conservatively" fallback for
  the review to sign off on or revise.

**Tests (Track B):** B1 — grid-cell assignment determinism, capacity-eviction tie-break behavior,
a historical-archive replay via `selection_simulation.py` comparing admitted-cluster counts old vs.
new novelty rule; B2 — rank-softmax probability correctness (known small archive, hand-computed
expected probs), `best()`-includable invariant preserved, `selection_simulation.py` updated and
still runs; B3 — isotonic curve monotonicity property test, graceful degradation when SNR fields
absent (falls back to today's tier weights with a logged warning) if B3 ships before Phase 5's
plumbing; B4a — tied-sample p-value hand-check; B4b — re-eval score stored and surfaced, doesn't
silently override the promotion-time score used in RESEARCH_LOG entries; B4c — budget cap enforced,
extra-seed spend only triggers within the near-tie band (regression test with a clear-win pair that
must NOT trigger extra spend).

---

## Sequencing / process

1. Track A ships first (lower risk, already-reviewed design) — own worktree, own PR(s), own
   pre-gate + live clean-arm A/B gate, own RESEARCH_LOG entry, following the exact Phase-1 gate
   protocol (`docs/phase1_measurement_gate.md`) with Phase-2's diversity primary metric substituted
   in per the old plan's Phase 2 measurement-gate section.
2. Track B gets its own `/plan-review` pass on this document's B1-B4 design before any code is
   written, per ROADMAP's explicit sequencing note. Do not build B1-B4 off this draft directly.
3. Within Track B, B1+B2 can land and gate together (both touch selection/archive, natural to
   measure jointly); B3 likely splits into its own follow-up once the SNR-plumbing prerequisite is
   resolved (open question above); B4a/B4b/B4c can land as their own PR(s), independently
   measurable (promotion-gate behavior, not per-generation diversity) — a synthetic/historical
   promotion-decision replay against `selection_simulation.py` is a cheaper validation loop than a
   live Railway A/B for these three specifically, since they're deterministic given fixed inputs.
4. Each PR: isolated worktree, real tests, RESEARCH_LOG entry with real numbers (including
   negative/NO-GO results, honestly reported per the Phase-1 precedent — and per
   [[feedback_cost_vs_methodology]]-equivalent judgment: a guardrail breach should be weighed
   against what it actually protects, not applied as a mechanical veto).
