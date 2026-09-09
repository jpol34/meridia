# Roadmap: evolving a real transit detector (2026-09 rewrite)

**Status:** planning output from a multi-agent research pass (8 general-purpose/Opus agents + 8 Fable
deep-dive agents, plus one Opus plan + one Opus adversarial plan-review). Not yet built. Intended to
be picked up in a future session. This is the current, canonical roadmap for this project's
direction — the pre-2026-09 roadmap is archived at `docs/ROADMAP_ARCHIVE_2026-08.md` (kept for
historical context; two of its still-open items are carried forward explicitly below).

## North star (reframed this session)

The original goal was "beat BLS, then TLS, on the synthetic injection-recovery benchmark." The actual
goal is: **build a detector capable of finding a real, previously unknown exoplanet in real TESS
data.** This changes what "done" looks like at every phase below — a detector that maximizes F(q) on
synthetic injections but fails on real transits, or that never gets pointed at real data at all, does
not satisfy the actual goal. Three concrete implications threaded through this roadmap:

1. Synthetic injection-recovery is a *means*, not the end — it must be kept honest (Phase 2) and
   eventually supplemented with real confirmed-planet validation (Phase 5).
2. The project needs a phase *beyond* evolving the detector: running the finished detector against a
   real search corpus and vetting whatever it flags (Phase 6).
3. Architecture/schema is a framework to be changed as needed, not preserved for its own sake — the
   user has explicitly authorized expansion (new tables, new pipeline stages, larger populations/
   generations/compute, whatever the science calls for).

## Confirmed facts about the current data regime (verified against the actual dataset this session)

- **Single TESS sector per star** (one ~27-day window, 2-minute SPOC cadence) — not multi-sector
  stitched data.
- **Search range: 0.5-15 day periods.** At P=0.5d a star has ~50+ observed transits; at P=15d, 1-2.
  Much of the "weak" difficulty tier (15.8% recall) likely lives at the few-transit end.
- **Injection geometry is realistic on some axes, fixed/exploitable on others** (`sampling.py`,
  `inject.py`, verified directly): period/impact-parameter/inclination are randomized per star+seed
  and geometrically consistent (good); but **limb-darkening coefficients are hardcoded to (0.3, 0.2)
  and eccentricity to 0.0 for every single injection**, and impact parameter is capped at b≤0.5 (no
  grazing transits ever injected). This is a real, verified overfitting surface — a candidate could
  specialize on one fixed transit shape/geometry family that no real population of planets shares.
- Most classic per-event vetoes (odd/even, Chases, Kepler DV tests) were designed and validated for
  Kepler's many-transit regime and **do not straightforwardly apply** at 1-3 observed events — several
  literal recipes (e.g. "remove the strongest event, check if SNR² drops >50%") are actively wrong at
  this event count and would veto real planets.

---

## Phase 0 — Correctness fixes required before anything else (small, foundational)

These aren't optional prerequisites layered on for caution — several are outright bugs or measurement
artifacts that would silently corrupt any of the later phases if left in place.

- **0.1 Fix the false-positive-rate metric.** `context.py::false_positive_rate()` defines FPR as
  "fraction of controls scoring above the single weakest recovered true positive" — a min-statistic
  with almost no discriminating power, which is why every method reads ~99.5%. This is not a detector
  pathology, it's a metric artifact. Replace with **partial AUC over FPR∈[0,q]** (computable from the
  same control/injection score distributions already on hand) everywhere it's used for gating,
  reporting, or as a success metric. Any plan phase whose primary metric was "FPR falls" must be
  re-targeted at "pAUC(q) rises."
- **0.2 Fix the archive FPR-persistence bug.** `EvolutionStore.update_archive_representative`'s SQL
  guard has different (and wrong) semantics from `Archive.insert`'s in-memory guard — a non-challenger
  archive replace can silently null out a previously-set `fpr_gated=True` flag in the DB while memory
  disagrees, reintroducing the exact PR #43 regression. Needs a real partial-column UPDATE.
- **0.3 Diversify synthetic injections.** Sample limb-darkening coefficients per-injection (e.g. drawn
  from a plausible Teff-conditioned range via Claret-table lookup, or at minimum randomized within a
  realistic band, not one fixed pair), give eccentricity a real distribution (small values via a
  Kipping-style beta prior, not always exactly 0), and allow impact parameter up to near-grazing
  (today capped at 0.5) so the evaluation harness isn't teaching detectors to expect one narrow
  transit-shape family. This directly targets the verified overfitting surface above and is a
  precondition for anything found in Phase 5 (real-planet validation) to be meaningful.
- **0.4 Delete confirmed-dead code.** `context.py::summarize_recent_candidates`/`build_champion_summary`/
  `weakest_case` (superseded by the archive digest); the legacy McNemar `paired_significance_test` if
  truly unused now that `paired_bootstrap_delta` is the live promotion gate (verify first — do not
  delete `get_recent_candidates`, which is still live).
- **0.5 Determinism hardening.** Seed `numpy.random`/`random` per-item inside sandbox workers before
  each `detect()` call, add a NaN/inf guard on `Candidate.score` before it enters any quantile
  computation, and add `random`/`heapq`/other common stdlib modules to the sandbox's import allowlist
  (currently a narrow enumeration that will start causing spurious rejections as candidates get more
  sophisticated — switch to `sys.stdlib_module_names − DENYLIST`). This is cheap now and expensive to
  retrofit once Phase 3's more ambitious candidates exist.

## Phase 1 — Give the LLM real causal signal (was "Phase 1" in the original plan, revised)

- **1.1 Concrete per-example misses** (`fitness.py::concrete_misses`): 5-12 specific failing cases
  (TIC, depth, period, the detector's own score, failure-type classification: below-own-threshold /
  harmonic-alias / wrong-period / no-candidate / crashed), stratified for failure-type diversity, shown
  once per candidate (parent block only, not inspiration — avoid double-billing).
- **1.2 FPR/tau visibility**: show every candidate's own pAUC(q) (post-0.1 fix) and detection threshold
  in its program block, not just gated ones. Baseline cluster remains a known gap (never computed) —
  call this out rather than claim universal coverage.
- **1.3 Failure-artifact feedback (new — found by the architecture review, missing from the original
  plan).** Candidates that crash, time out, or get OOM-killed at stage1/2 — likely the *majority* of
  rejections — currently leave no trace in any future prompt; only Stage-0 static-validation failures
  loop back. Extend `build_program_block` with a `failure_artifact` field (kind, stage, error, a capped
  stderr tail) sourced from `candidate_metrics.error`/`stderr` (already persisted, never surfaced), and
  render recent rejected siblings' artifacts into the parent block. This is the OpenEvolve "return
  execution artifacts, not just a score" pattern and is cheaper than everything else in this phase.
- **1.4 Fix the live prompt-race bug.** `budget_summary` is currently computed inside each worker thread
  from live, concurrently-mutating store state — hoist it to the main thread pre-fan-out (also needed
  to make any "identical seed → identical prompt" determinism test actually true).
- **1.5 Domain-science content, TESS-regime-corrected.** Static `SYSTEM_PROMPT` block covering, in
  priority order established by the research:
  - **SES-first detection strategy**: build the detector around a per-cadence, duration-gridded, noise-
    whitened single-event statistic (the `nuance`/CETRA linear-search stage, diagonal-covariance
    version — verified tractable in pure numpy, sub-second-to-~10s per star, works down to 1 observed
    transit), with periodic detection as the quadrature/shared-depth combination of per-event
    statistics — not "always require ≥2 transits" the way BLS/TLS periodograms implicitly do.
  - **N-aware per-event vetoes**, exact formulas (not vague descriptions):
    - N≥2: depth-consistency z-score, leave-strongest-out (`T = (A_max − A_rest)/√(1/w_m² + 1/Σw²)`,
      reject at `z > Φ⁻¹(1 − 0.01/N)`) — the only per-event veto sound at TESS's typical 2-3-event
      regime; subsumes odd/even.
    - N≥3: transit-significance-consistency χ² (`chi2 = Σ(SNR_n − E_n)²`, reject `p<0.01` with
      `dof=N−1`) — documented +52% true-positive probability at fixed FAP on Kepler injections; use
      the p-value form, not a threshold that scales with SNR (a documented form of this test killed
      two real confirmed TOIs in the source paper).
    - N≥3 pre-filter: single-event-domination ratio (`reject if max SNR_n > 0.88·total SNR`) — cheap,
      catches scattered-light/gap-edge single-outlier false alarms.
    - N≤5, long-period: Chases (nearby-comparable-dip search) — explicitly a long-period test, near-
      useless at short P.
    - N=1: no consistency veto is possible — rely on the SES statistic's own significance plus model
      comparison (transit vs. step-function vs. outlier vs. local-variability BIC comparison,
      Foreman-Mackey 2016) rather than trying to force a multi-event test.
  - **Segmented, gap-aware detrending**: Wōtan-style windowed biweight, but split at data gaps (mask
    all non-zero QUALITY flags, break at gaps >~2-3 hours, deweight ~0.25-0.5 day post-gap ramps where
    TESS scattered light/momentum-dump systematics concentrate) rather than one continuous filter.
  - **TLS is explicitly excluded** from this content — describing its method (limb-darkened template +
    χ²-landscape significance) was found to be substantively equivalent to leaking the intended answer
    against the project's own documented quarantine of the hand-written TLS-like reference. A tripwire
    test should check the rendered prompt never contains TLS-identifying terms.
  - Framed as "ideas to consider, not a checklist" — over-prescription risks collapsing the population
    onto one recipe, which is already the observed failure mode.
  - **Realistic expectations, stated explicitly in code comments/docs, not just implied**: the
    literature's own completeness ceiling for 1-2 observed transits at typical planet sizes is ~50-60%.
    Some fraction of the "weak" tier may be undetectable at single-sector SNR regardless of algorithm
    quality — recall targets/success criteria should be aware of this, not treated as a pure algorithm
    gap.

## Phase 2 — Per-sibling differentiation and selection-math overhaul

- **2.1 Direction-assigned siblings** (`llm/directions.py`): rotation-based (not RNG) assignment of a
  distinct instruction per parallel LLM call within a generation, from a pool covering the 5-axis
  design space surfaced by the science review (whitening / template-bank / combination-statistic /
  per-event-veto / calibration) rather than an ad hoc list — this also gives Phase 3's stagnation
  injection a well-defined "underrepresented axis" to target. Periodic contrarian instruction built
  from recently-accepted hypotheses.
- **2.2 Per-sibling archive-digest sampling** (`Archive.digest_sample`), seeded deterministically per
  (run_seed, generation, slot). A narrow, bounded prompt-cache cost tradeoff at population >
  concurrency configs is accepted and measured, not "fixed" — there's no valid fix that doesn't just
  duplicate already-cached content.
- **2.3 Drop the temperature lever.** Verified: Anthropic's API already defaults to temperature 1.0
  (its maximum) when omitted, which this codebase already does — adding a per-sibling temperature
  parameter could only reduce diversity from where it already is.
- **2.4 Selection-math overhaul (new, from the mathematical review — this is a bigger change than the
  original plan proposed).**
  - Replace behavioral-signature exact-match clustering (currently nearly vacuous — almost every
    candidate reads as "novel" until capacity eviction) with k-NN Hamming-distance novelty or a
    low-dimensional descriptor grid (approach-axis × pAUC-bin × easy-recall-bin), MAP-Elites-style.
    This also gives Phase 3's "underrepresented category" a real, measurable definition.
  - Replace temperature-annealed softmax parent sampling (verified inert at the project's actual
    4-generation run length — the anneal schedule assumes ~12 generations and barely moves) with
    rank-based softmax at a fixed temperature — scale-invariant, doesn't need a schedule tuned to a
    run length that keeps changing.
  - Fit the fitness aggregation across difficulty strata as an **isotonic/monotone completeness curve**
    rather than the current per-tier weighted formula, which structurally allows (and has produced) the
    observed "moderate scores higher than easy" pathology — a Goodhart artifact of only weighting
    weak/moderate cases in the fitness formula, not a mysterious bug. This makes Phase 5's SNR/depth
    plumbing (previously "deferred, Phase 5") a prerequisite for a mathematically clean fitness
    function, not a nice-to-have.
- **2.5 Promotion-gate rigor (new, from the mathematical review).**
  - Mid-p tie handling in `paired_bootstrap_delta` (ties at Δ=0 currently count on both sides, making
    the test conservative — documented defect of exact paired tests at this sample scale).
  - Address the optimizer's curse: the promoted champion's F is the max of noisy estimates and is
    therefore biased upward, making every later challenger's bar artificially high. Re-evaluate the
    incumbent champion on a few fresh injection seeds after promotion rather than trusting its
    promotion-time score forever.
  - On near-ties (|ΔF| within ~2 bootstrap standard errors), spend extra evaluation seeds before
    deciding (racing/Hoeffding-style), rather than a fixed-budget one-shot test.

## Phase 3 — Software architecture expansion (explicitly authorized this session — build what the science needs, don't preserve the current shape for its own sake)

- **3.1 Staged detector pipeline convention.** Move away from "one monolithic `detect()` function" as
  the only structural pattern, toward a recommended (not rigidly enforced) skeleton with named,
  independently-identifiable stages: detrend → search → combine/score → veto → calibrate. This makes
  future crossover a first-class operation (recombine a good search stage from one lineage with a good
  veto stage from another) and gives `concrete_misses`' failure-type classification a natural mapping
  onto which stage likely has the bug.
- **3.2 Property/invariant checks beyond fitness score**, run cheaply at stage1: constant-score
  rejection (detector that always returns the same score regardless of input is degenerate), time-shift
  invariance (same period recovered under a time-shifted input), determinism (identical output on
  identical input called twice). Converts several silent "wrong idea" outcomes into typed, actionable
  "broken code" outcomes.
- **3.3 Widen the sandbox allowlist deliberately**, not just the stdlib fix in 0.5 — `scipy.optimize` was
  confirmed already allowed (no code change needed; `scipy`'s whole namespace, including submodules like
  `scipy.optimize`, was already in `THIRD_PARTY_ALLOWED`, and `_pre_import_candidate_modules` already
  pre-imports whatever dotted path a candidate references, so no per-submodule special-casing was ever
  needed). `pywt` (PyWavelets) has been added to `THIRD_PARTY_ALLOWED` and `pyproject.toml` — same
  pure-compute risk profile as scipy/sklearn, giving candidates the detrending/whitening axis wavelets
  provide. Import-time-capture audit: it binds no dangerous *callable* at import time, though it does
  eagerly import two submodules (`pywt.data._readers`, `pywt._pytesttester`) that do a plain `import os`
  at module scope — a bound *module* reference, not a captured callable, so the runtime neutering still
  applies through it (same accepted reachability class as `typing.sys`/`warnings.sys`, documented in
  `sandbox/validate.py`'s header). `numba` (JIT) was considered and deliberately deferred, not added: its
  nopython-mode `np.random` keeps separate per-thread state unreachable from `sandbox/worker.py`'s
  per-item RNG seeding — a real cost, though not categorically unique, since that same seeding function
  already documents an accepted, unfixed hole of the same shape (`np.random.default_rng()` with no seed
  is already unpinnable today, with no numba involved; the difference is that a `default_rng()` call is
  visible in candidate source and lintable in principle, while numba's internal RNG state is not).
  `parallel=True`/`prange` is separately nondeterministic by construction; and the sandbox execs each
  candidate fresh per work item, so JIT compile cost would be paid repeatedly against
  `configs/funnel.yaml`'s 20.0s per-item timeout, a budget `configs/budgets.railway.yaml` already
  documents as tight (114/10,020 evals hit that timeout in one real arm under concurrency contention).
  See the comment above `THIRD_PARTY_ALLOWED` in `sandbox/validate.py` for the full reasoning and revisit
  trigger. Current allowlist is already stricter than FunSearch/AlphaEvolve/OpenEvolve's philosophy —
  that's fine as a starting posture, not as a permanent ceiling.
- **3.4 Schema/infra is explicitly open for expansion**: new archive/candidate columns, new tables
  (per-stage source hashes, failure-artifact storage, real-planet validation results — see Phase 5),
  larger `population`/`max_concurrent_candidates`/`generations` configs, whatever the above phases
  require. Treat the current schema as a first draft, not a constraint.

## Phase 4 — Evaluation-methodology integrity (new phase, from the injection-recovery-validity review)

The core risk: an LLM iteratively optimizing directly against a fixed synthetic injection/evaluation
procedure can learn to exploit quirks of that procedure (a fixed transit-shape convention, a specific
noise-injection artifact, a specific way controls are built) rather than genuinely improving
transit-detection capability — a documented failure mode in LLM-evolutionary-coding literature
specifically (one recent survey found frameworks losing >1500 points on private re-scoring despite
gaining on public scores). A dev/validation split does **not** guard against this on its own, because
both splits share the same injection generator.

- **4.1** (Overlaps Phase 0.3) Diversify the injection generator itself, and periodically re-draw which
  specific injection realizations are used (not the whole procedure, just which draws) so no fixed
  artifact persists indefinitely.
- **4.2 Never expose the raw evaluation/injection code to the LLM**, and audit that this boundary is
  real (the harness, injection parameters, and metric code should be structurally outside anything a
  mutation could read or influence).
- **4.3 Add a held-out, never-shown-to-the-LLM reliability check**: inverted and/or time-scrambled
  versions of real (non-injected) control light curves, in the classic Kepler DR25 reliability-testing
  style — measures false-alarm behavior on real noise with zero injection-model involvement at all.
  Score the champion against this only at milestones (e.g. end of a full evolve run), never per-
  generation, and never feed it back into the archive digest or any per-generation prompt content.

## Phase 5 — Real-world validation (directly serves the actual goal, not deferred)

- **5.1 Assemble a frozen real-confirmed-planet test set**: a modest number (50-100) of real TESS
  single-sector 2-minute light curves with confirmed TOIs, spanning the depth/SNR/event-count range
  this project cares about. Score milestone champions against it. Track divergence between synthetic-
  injection recall and real-planet recall as the primary "are we overfitting to the harness" signal —
  per the injection-recovery-validity research, this is the check a same-generator dev/val split cannot
  provide.
- **5.2 Set honest, event-count-aware success criteria**, informed directly by the TESS few-transit
  research: recall targets for 1-2-event cases should be benchmarked against the field's own ~50-60%
  completeness ceiling at that regime, not treated as equivalent to the many-transit case.

## Phase 6 — Beyond evolution: actually searching for a real exoplanet (the point of all of this)

Not previously part of any plan — added because of the reframed goal.

- **6.1** Once a champion detector clears the Phase 5 real-planet validation bar by a real margin (not
  just synthetic F(q)), run it across a real, uncharacterized TESS target corpus (not the training/
  injection stars) at scale.
- **6.2** Build a vetting workflow for anything it flags: apply the same per-event vetoes from Phase 1.5
  as a real triage step, check against known-EB/known-variable catalogs, and apply standard
  false-positive checks (centroid/pixel-level check if/when that data becomes available, secondary-
  eclipse search) before treating any flagged candidate as a real discovery lead.
- **6.3** This phase's infrastructure (a real-target corpus, a vetting pipeline, candidate tracking) is
  new work, not a byproduct of the evolutionary loop — budget it as its own effort once Phase 5 is
  cleared, not as something that falls out automatically from a good F(q).

---

## Carried forward from `docs/ROADMAP_ARCHIVE_2026-08.md` (not otherwise covered above)

Two open items from the prior roadmap's "2026-08-27 — Next round" list are real, still-valid gaps
that nothing above addresses. Folding them in here so this document is self-contained as the single
source of truth — the archived roadmap is superseded by this file for direction, but these two
items are not superseded, just relocated:

- **Stress-test F(q)/pAUC against targeted (non-uniform) manipulation.** F(q)'s resistance to
  *uniform* score inflation is proven (its own quantile threshold recalibrates), but resistance to
  targeted gaming — a candidate that selectively inflates weak/moderate scores without a matching
  false-alarm regression — has never been tested. Needs a deliberate adversarial-candidate exercise
  (hand-write or prompt for one) to confirm the FPR/pAUC-regression gate actually catches it. This
  should happen before trusting Phase 2's promotion-gate changes, and again after 0.1's pAUC
  replacement ships, since it's validating the metric itself, not a specific implementation.
- **Run `evaluate-holdout` for real**, eventually. The final, preregistered sealed-holdout
  comparison (built in PR #45, gated behind `--allow-holdout`, never executed) is deliberately last
  in sequencing — irreversible per `docs/ENDPOINT.md`'s own rule (running it starts the holdout
  window) and only worth spending once a champion and scoring methodology have survived the phases
  above, not a champion that happened to survive a plateaued, narrow-injection, unverified-metric
  search. Should land after Phase 5 (real-planet validation), not before.

## Cross-run continuity ("Scope stability rule", relocated from the archived roadmap)

Several in-code comments (`evolution/loop.py`'s auto-carry-over block, `cli/main.py`'s
`--no-carry-over` help text) point here for this rule; it previously only lived in
`docs/ROADMAP_ARCHIVE_2026-08.md` (2026-08-25 entry), a stale cross-reference. Restated here so
this document is actually where those pointers land.

**The rule.** The archive is keyed by `scope_key = manifest_hash:funnel_config_hash:seed`
(`archive.py`). Any change to the star manifest, funnel config, or seed resets the archive to a
fresh scope — this has silently orphaned a champion lineage twice in this project's history (once
via a manifest expansion, once via a funnel_config change) before the rule was named. `evolve` now
auto-detects a cold new scope and carries forward the prior scope's surviving archive
representatives automatically, **re-evaluated against the new universe** rather than trusting
their old scores (`evolution/carry_over.py`) — the person making the scope-changing edit must
still call out in the RESEARCH_LOG entry what carried over and what didn't, not rely on the log
output alone.

**Where this sits relative to the rest of the project's continuity design** (mapped explicitly
this session, prompted by a question about whether repeated `evolve` invocations start from
scratch): one canonical lineage (the main `evolve-state.tar.gz` STATE_ASSET) accumulates
indefinitely across real research runs — a fresh invocation auto-inherits the prior promoted
champion (`get_resumable_champion`) scoped to `(manifest, funnel_config, seed)`. A/B gates
(like Phase 2's B1 or Phase 3's re-gate) are disposable forks on their own throwaway STATE_ASSET
names, never merged back into the canonical lineage — this matches the closest published prior
art (FunSearch, AlphaEvolve, OpenEvolve, classical evolutionary-computation checkpointing all
treat "resume" as crash-recovery/lineage-continuation, never as a methodology-comparison
mechanism), and meridia's carry-over already does the one thing OpenEvolve's own checkpoint/resume
implementation notably does *not*: it re-scores carried candidates under the current evaluator
rather than trusting stored scores verbatim across a harness change.

**Follow-up identified but not built (real design decision, not a quick fix):** promoted
champions get de-biasing re-evaluation (`champion_reeval_enabled`, Phase 2.4/B4b) to correct the
optimizer's-curse upward bias in a single stored score, but the rest of the archive never gets
re-validated just because time has passed — only a scope change triggers re-scoring (via
carry-over), and even then only for the entries carried across. The uncertain-quality-diversity
literature (Flageat & Cully, arXiv:2302.00463 and arXiv:2006.14253) treats this as a real risk in
any noisy-evaluator archive: a lucky evaluation can let a candidate occupy an archive cell (or in
this project's case, a novelty-grid cell) it doesn't deserve, and the standard mitigation is
periodic re-evaluation of archive elites (not just the champion) with re-placement by the
corrected score. Worth considering if this project's archive is ever observed to hold entries
whose recorded fitness looks implausibly stale or lucky in a live run's `analyze-run` output — not
worth building speculatively ahead of that signal.

## Sequencing notes

- Phase 0 blocks everything — several items are bugs, not enhancements.
- Phase 1 and Phase 2 can build in parallel but should be measured independently (separate A/B
  comparisons against then-current master) — don't stack unmeasured changes, per this session's
  adversarial review finding that the original plan's proposed clean-arm A/B protocol needed real
  fixing (delete `generations`/`candidates` rows too, not just `archive`, or the resumed-champion state
  contaminates both arms).
- Phase 2.4/2.5 (selection math, promotion gate) is a bigger lift than originally scoped and probably
  deserves its own adversarial plan-review pass before building, given how much it changes.
- Phase 3 (architecture expansion) should be pulled forward opportunistically wherever Phase 1/2 work
  already touches a file that needs restructuring — no need to sequence it as strictly "after" 1-2.
  User has explicitly authorized schema/infra changes as needed.
- Phase 4 and Phase 5 are cheap to start early (assembling a real-planet test set doesn't block any
  code change) and should not be left until the end — the earlier a real-vs-synthetic divergence signal
  exists, the earlier a wrong turn in Phase 1/2 would be caught.
- Phase 6 is realistically a future-session/future-milestone effort, gated on Phase 5 producing a
  detector that's actually good on real data, not just synthetic — don't build it prematurely.

## What changed from the pre-Fable-review plan (for continuity across sessions)

The detailed original plan (still useful for exact implementation specifics on Phase 1/2's mechanics)
lives at `~/.claude/plans/llm-mutation-loop-improvements.md`, already revised once after an Opus
adversarial review (fixed: FPR-persistence DB bug, dropped a non-functional prompt-cache-recut idea,
dropped a TLS-quarantine-violating design decision, fixed the clean-arm A/B protocol, dropped an
inert-by-construction temperature lever). This roadmap document supersedes it at the strategic level —
the domain-science content, the fitness-metric choice (pAUC not raw FPR), the TESS few-transit
regime-awareness, the selection-math overhaul, and Phases 4-6 are all new since that plan was last
touched, from a second, deeper round of Fable-model research across scientific, mathematical, and
software-architecture perspectives. Read both: the original plan for mechanical implementation detail
on Phase 1/2, this document for the overall strategy and everything added since.
