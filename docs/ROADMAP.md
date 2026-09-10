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
not satisfy the actual goal. **Updated 2026-09-09: `docs/ENDPOINT.md`'s preregistered confirmatory
comparison now targets real TLS directly, not BLS-then-TLS.** Real TESS search pipelines already use
TLS-grade methods, so "beats BLS" alone would not support a claim that the evolved detector found
something a real search would have missed — see `docs/ENDPOINT.md`'s 2026-09-09 amendment for the
full reasoning and the swap from the hand-rolled `tls_like.py` approximation to the real
`transitleastsquares` package as the reference detector. Three concrete implications threaded through
this roadmap:

1. Synthetic injection-recovery is a *means*, not the end — it must be kept honest (Phase 2) and
   eventually supplemented with real confirmed-planet validation (Phase 5).
2. The project needs a phase *beyond* evolving the detector: running the finished detector against a
   real search corpus and vetting whatever it flags (Phase 6).
3. Architecture/schema is a framework to be changed as needed, not preserved for its own sake — the
   user has explicitly authorized expansion (new tables, new pipeline stages, larger populations/
   generations/compute, whatever the science calls for).

## Confirmed facts about the current data regime (verified against the actual dataset this session)

- **Single TESS sector per star** (one ~27-day window) — not multi-sector stitched data. Cadence is
  **not uniformly 2-minute**, however (corrected 2026-09-09): 12 of the 150 stars in
  `datasets/smoke.json` (8%) are TESS 20-second fast-cadence products (`a_fast` in their cache
  path), carrying ~109,000-118,000 samples versus ~20,000 for a normal 2-minute-cadence star — a
  ~5.5-6x density difference. This was previously undocumented and mattered in practice: Phase
  3.3's cadence-aware timeout-scaling entry below explains why.
- **Search range: 0.5-15 day periods.** At P=0.5d a star has ~50+ observed transits; at P=15d, 1-2.
  Much of the "weak" difficulty tier (15.8% recall) likely lives at the few-transit end.
- **Injection geometry is realistic on some axes, fixed/exploitable on others** (`sampling.py`,
  `inject.py`, verified directly): period/impact-parameter/inclination are randomized per star+seed
  and geometrically consistent (good). **Stale as of Phase 0.3 landing (verified 2026-09-09 while
  scoping Phase 4.1 — see below): limb-darkening coefficients and eccentricity are no longer fixed
  constants, and impact parameter is no longer capped at 0.5.** `injection/inject.py` v2 (2026-09)
  samples limb-darkening coefficients from a Kipping (2013) triangular-space distribution
  approximating Claret (2017) TESS-band values, eccentricity from a Kipping (2013) Beta prior
  (capped at 0.4), and impact parameter uniformly in [0, 1.0] (including grazing transits). This
  paragraph is left here, corrected, as a record of the overfitting surface Phase 0.3 closed —
  see Phase 0.3's entry below and Phase 4.1's entry for the periodic-re-draw half of this concern.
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
- **0.3 Diversify synthetic injections. DONE (`injection/inject.py`/`sampling.py` v2, 2026-09;
  confirmed still live 2026-09-09 while scoping Phase 4.1).** Limb-darkening coefficients are now
  sampled per-injection from a Kipping (2013) triangular-space distribution approximating Claret
  (2017) TESS-band quadratic coefficients (was: fixed at (0.3, 0.2)); eccentricity gets a real
  Kipping (2013) Beta-prior distribution capped at 0.4 (was: always 0.0); impact parameter is
  sampled uniformly in [0, 1.0], including grazing transits (was: capped at 0.5). This directly
  targeted the verified overfitting surface above and is a precondition for anything found in
  Phase 5 (real-planet validation) to be meaningful.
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
  **Not contradicted by `transitleastsquares` (added 2026-09-09, `docs/ENDPOINT.md`'s new primary
  endpoint comparator).** That package pulls `numba` in as a transitive dependency, but only on the
  *trusted, non-sandboxed* reference path (`detectors/reference/tls_reference.py`, run by
  `benchmark-reference`/`evaluate-holdout`). None of the three reasons above applies there: (a) nothing
  seeds per-item RNG on that path — the TLS search is deterministic and uses no RNG, verified live
  (repeat calls on identical input return bit-identical period/T0/SDE), so numba's unreachable
  per-thread RNG state is irrelevant; (b) the wrapper pins `use_threads=1` — not merely for
  determinism but because TLS's own `use_threads>1` path spawns a `multiprocessing.Pool`, which would
  raise (not just oversubscribe) inside the `ProcessPoolExecutor` worker `stage3_rows_for_trusted_
  detector` already runs under, since a daemonic process cannot itself have children; (c) JIT
  compile/dispatch cost is paid per `detect()` call against no per-item sandbox timeout at all (this
  path never touches `sandbox/`), not per-item against `configs/funnel.yaml`'s 20.0s cap — measured
  live at ~20-70s/call, a real but disclosed one-time reference-computation cost
  (`tls_reference.py`'s module docstring), not a sandboxed-candidate cost. `numba` remains **absent
  from `sandbox/validate.py`'s `THIRD_PARTY_ALLOWED`** and candidates still cannot import it. The
  deferral above stands unchanged.
- **3.4 Schema/infra is explicitly open for expansion**: new archive/candidate columns, new tables
  (per-stage source hashes, failure-artifact storage, real-planet validation results — see Phase 5),
  larger `population`/`max_concurrent_candidates`/`generations` configs, whatever the above phases
  require. Treat the current schema as a first draft, not a constraint.
- **3.5 Cadence-aware per-item sandbox timeout** (found live during the Phase 3 B1 re-gate,
  2026-09-08/09 — see RESEARCH_LOG.md's dated entry for the full numbers). `per_star_timeout_seconds`
  is a flat 20.0s wall-clock kill applied identically to every star, but ~8% of stars are TESS
  fast-cadence products with ~5.5-6x the sample count of a normal star (see the corrected data-regime
  note above) and disproportionately cross that timeout regardless of which candidate is being
  evaluated — a harness bias against algorithmic thoroughness on that 8%, not a candidate defect.
  `evolution/timeout_scaling.py::FunnelConfig.timeout_scaling` ships an off-by-default dial that
  scales the timeout with each star's own sample count (floor = today's flat value, so it can only
  move items away from the timeout; ceiling = an absolute 150.0s so a runaway item still can't hold
  a worker indefinitely). Deliberately a NESTED `FunnelConfig` field, not a separate sibling config
  excluded from the scope-key hash the way `PropertyCheckConfig` is — a timeout dial changes which
  items become crashed/not_recovered rows feeding `F(q)`/`pauc`/promotion, so it must participate in
  the same archive scope key every other funnel-shape field does, unlike a property check (which only
  filters already-broken candidates at stage1). **Revisit trigger: reopen only once a dedicated
  two-arm A/B gate has run with `enabled: true` on one arm** and reported `at_or_above_timeout`
  falling with no star's timeout decreased — `scripts/benchmark_eval_throughput.py`'s
  `at_or_above_timeout` statistic compares against one flat scalar today and needs its own per-item
  rework first (see that script's comment). Status as of this commit: gate NOT YET RUN, benchmark
  rework NOT YET BUILT. Do not flip `enabled: true` in any shipped config until both exist.

## Phase 4 — Evaluation-methodology integrity (new phase, from the injection-recovery-validity review)

The core risk: an LLM iteratively optimizing directly against a fixed synthetic injection/evaluation
procedure can learn to exploit quirks of that procedure (a fixed transit-shape convention, a specific
noise-injection artifact, a specific way controls are built) rather than genuinely improving
transit-detection capability — a documented failure mode in LLM-evolutionary-coding literature
specifically (one recent survey found frameworks losing >1500 points on private re-scoring despite
gaining on public scores). A dev/validation split does **not** guard against this on its own, because
both splits share the same injection generator.

- **4.1 ADDRESSED 2026-09-09 (Overlaps Phase 0.3) — revised approach, see below.** Diversify the
  injection generator itself, and periodically re-draw which specific injection realizations are
  used (not the whole procedure, just which draws) so no fixed artifact persists indefinitely.
  - *"Diversify the generator itself"* was already done by Phase 0.3 (see above) — per-injection
    limb-darkening/eccentricity/impact-parameter are real distributions, not fixed constants, as of
    the 2026-09 `injection/inject.py` v2 rewrite.
  - *"Periodically re-draw realizations"*: the original plan for this half was a new cross-invocation
    "seed epoch" mechanism that would rotate the entire stage3 seed set on a schedule across separate
    `evolve` launches. An adversarial plan review (2026-09-09) rejected it as fatally flawed: it
    assumed seed-epoch bookkeeping that doesn't exist, would silently reset the champion's comparison
    baseline back toward the pre-Phase-0.3-diversification state on every fresh launch (no persistent
    "which epoch are we on" state across invocations), and would multiply per-run stage3 compute cost
    with no budget allocated for it.
  - The review's research turned up an existing, already-built, already-tested, already-enabled
    mechanism that satisfies the actual roadmap wording without any of that risk:
    `evolution/champion_reeval.py::reevaluate_champion`, gated by
    `SelectionConfig.champion_reeval_enabled`. After every promotion, it re-scores the new champion's
    stored `source_code` under a **fresh injection seed** (`_hash64(seed, "champion_reeval", gen,
    candidate_id)`, disjoint from the run's stage3 seeds) — i.e. it genuinely re-draws which specific
    injection realizations the champion is measured against, mid-run, on a real cadence (every
    promotion), with no new machinery needed. Its item-universe-mismatch handling (re-eval rows come
    from a different `(tic_id, seed)` universe than the run's own stage3 rows) is deliberately worked
    out in the module docstring and covered by
    `tests/test_champion_reeval.py::test_reeval_and_challenger_from_disjoint_seeds_pair_by_tic_id_with_no_spurious_delta`,
    which asserts that pairing two behaviorally-identical candidates scored under disjoint seed sets
    produces a bootstrap CI covering 0 (the seed-set mismatch alone must never manufacture a spurious
    delta). Cost is one extra stage3 funnel pass per promotion — bounded and already budgeted-for
    policy per the 2026-09-08 Track B close-out (see `configs/selection.yaml`'s comment on this dial).
    `champion_reeval_enabled: true` (and its complement `racing_near_tie_enabled: true`, which spends
    extra seeds specifically at promotion near-ties — the other place a single fixed-seed draw is
    least trustworthy) were **already flipped on in `configs/selection.yaml` as of commit
    e123235/2026-09-08**, ahead of and independent of this Phase 4.1 write-up — this entry documents
    and closes out that decision rather than newly shipping it.
  - **Known residual limitation, left as a note rather than new unreviewed machinery**: re-eval is
    deliberately "measurement only" — `reeval_fitness`/`reeval_pauc` are persisted on the archive row
    for display and for future promotion attempts to consult explicitly, but are never fed back into
    `fitness`/eviction/admission/sampling (see `archive.py`'s `ArchiveEntry.reeval_fitness` docstring
    and `loop.py`'s promotion-block comment). So a champion whose fresh-seed score drops is *flagged*
    (visible in logs/DB/dashboards), not automatically demoted — and stage3's per-run seed set is
    still fixed across the whole population during a run, so within-run parent-selection pressure
    still compares candidates on one fixed draw. Full population-wide seed rotation was the more
    invasive approach the plan review rejected on cost/safety grounds; champion-level periodic
    re-draw plus an already-diversified generator (Phase 0.3) was judged the right scope for what
    4.1 actually asks for. If future evidence (e.g. a real live gate showing champions with a large
    promotion-score/reeval-score gap) suggests flagging isn't enough, revisit whether reeval should
    gain an explicit auto-demotion path — do not add one speculatively.
- **4.2 ADDRESSED 2026-09-09.** Never expose the raw evaluation/injection code to the LLM, and audit
  that this boundary is real (the harness, injection parameters, and metric code should be
  structurally outside anything a mutation could read or influence).
  - The audit found a real sandbox escape, confirmed live (not just statically): `sandbox/validate.py`'s
    import allowlist checked only the top-level `meridia` root, so candidate code could
    `import meridia.sandbox.worker as w; w._REAL_OPEN(path, "w")` — a full arbitrary-file-write
    escape via the pre-neutering real `open`/`os.open` references, which had survived as plain
    module-level globals reachable after neutering.
  - A first-pass fix (prefix-matching `meridia.*` imports) was shown by adversarial review to be
    insufficient on its own: since the sandbox worker runs as `python -m meridia.sandbox.worker`,
    it *is* `sys.modules["__main__"]`, so `typing.sys.modules["__main__"]._REAL_OPEN(...)` reached
    the same escape without any `meridia` import at all.
  - Shipped fix: `worker.py`'s real `open`/`os.open` are now closure-captured inside a
    `_make_file_guards()` factory called once in `main()`, never assigned as a module-level name on
    any module object; `validate.py`'s `meridia.*` import check now matches the full dotted path
    (including the `ast.ImportFrom` `from meridia import injection`-style form, which a code-review
    pass caught as still bypassing the root-only `node.module` check); `FORBIDDEN_DUNDER_ATTRS`
    extended to cover `__closure__`/`cell_contents`. A second, independent leak channel was also
    found and closed: `evolution/failure_artifacts.py`'s `stderr_tail` fed a candidate's raw stderr
    into the next generation's prompt — a candidate could read forbidden source (once any file-read
    capability existed) and exfiltrate it by printing to stderr; a code-review pass further found the
    initial traceback-shape filter only checked the header prefix, letting arbitrary content through
    behind a literal `"Traceback (most recent call last):\n"` prefix — fixed to also require a real
    `File "...", line N, in <name>` frame and a trailing exception-type line.
  - **Deliberately left as documented residual risk, not fixed**: `typing.sys.modules["_io"].open(...)`
    still reaches the raw C-level `open` (confirmed live — this is also a write, not just a read,
    escape). This is a pre-existing class of hole `validate.py`'s own module docstring already
    disclosed before this work and explicitly scopes to "future (real OS-level isolation) work, not
    something the import allowlist can fix" — captured as an explicit `xfail` regression test
    (`tests/test_sandbox_boundary.py`) rather than left silently unverified. Real closure of this
    class needs OS-level process isolation (e.g. a container/jail per sandbox invocation, or a
    physically separate minimal install with no `meridia.injection`/`meridia.evolution`/
    `meridia.sandbox` on disk for the subprocess to reach at all) — not attempted here, flagged as a
    real future item if this residual risk ever needs to be fully closed rather than just raised.
  - See `tests/test_sandbox_boundary.py` for the full adversarial regression battery (both the
    one-shot `run_candidate_in_sandbox` and the persistent `CandidateWorkerPool` paths, confirmed to
    enforce the same boundary — don't assume parity between them without testing it).
- **4.3 Add a held-out, never-shown-to-the-LLM reliability check**: inverted and/or time-scrambled
  versions of real (non-injected) control light curves, in the classic Kepler DR25 reliability-testing
  style — measures false-alarm behavior on real noise with zero injection-model involvement at all.
  Score the champion against this only at milestones (e.g. end of a full evolve run), never per-
  generation, and never feed it back into the archive digest or any per-generation prompt content.
  **Addressed** (evaluation/reliability_transforms.py, evaluation/reliability_check.py,
  evolution/store.py's `reliability_checks` table, `meridia reliability-check` CLI command, and an
  end-of-run hook in `evolution/loop.py::_run_evolution_locked`, gated behind
  `SelectionConfig.reliability_check_enabled`, default off). Built to a REVISED design after
  adversarial plan review found the original naive sketch unsafe; deviations and why:
  - **Threshold self-consistency**: does NOT reuse the archive's stored `ArchiveEntry.threshold`
    (can be stale, or belong to a *different* candidate's source after a `novelty_mode="grid"`
    representative replacement) — instead derives a threshold from the check's own
    `scrambled_scr1/2/3` real-noise realizations via `fitness.py::matched_fpr_threshold`, so the
    reported false-alarm numbers are self-consistent and interpretable on their own, and always
    reports a paired BLS-baseline reference in the same row (not just when the champion happens to
    be the baseline itself).
  - **VALIDATION-split only** (not DEV+VALIDATION): matches the split stage3 itself thresholds
    against (avoiding a protocol mismatch), and roughly halves cost; paired with an explicit
    wall-clock budget cap so a slow pass reports partial results instead of hanging finalization.
  - **`_PreparedStarCache` reuse**, not raw `download_light_curve`/`clean_light_curve` calls: this
    check runs *after* `store.finish_run`, so a hung MAST fetch here would hang the CLI/run
    indefinitely with no "still running" signal — `_PreparedStarCache`'s existing
    `_PREPARE_TIMEOUT_SECONDS` watchdog bounds it.
  - **Dedup simplified to none**: the original plan's `(run_id, candidate_id)` dedup guard rested
    on a wrong premise (a finished run can never be resumed — `get_last_completed_generation`
    filters on `finished_at IS NULL`) and had a `NULL`-never-matches SQL bug. The automatic
    loop-completion call site runs exactly once per `run_id` by construction; the manual
    `meridia reliability-check` CLI command is deliberately freely re-runnable — neither needs a
    guard.
  - Both entry points resolve "the champion" identically, via `Archive(...).best()` off the live
    store (the same rule `evaluation/holdout.py::select_entrant` uses), not the loop's own
    `champion_candidate_id`/`champion_source` locals.

## Phase 5 — Real-world validation (directly serves the actual goal, not deferred)

Phase 4 shipped three "are we overfitting to the harness" signals (2026-09-09, see Phase 4 above),
but they don't compose into a single trustworthy answer on their own: 4.1's champion-reeval only
flags a promotion/reeval score gap in logs/DB, and 4.3's reliability check exists but ships
**off by default** and has never been run against a real live champion. Phase 5 is where these
signals actually need to be load-bearing (comparing synthetic performance against reality is
Phase 5's whole point) — so wiring them in and turning on the right defaults is prerequisite work
here, not a separate later task. **Guiding principle for this phase and beyond: prefer a verified,
always-on default over a flag a future session has to remember to pass** — a diagnostic that only
runs when someone remembers `--reliability-check-enabled` or thinks to check `reeval_fitness` isn't
a real safeguard, it's a trap for whoever forgets. Land a signal here only once its default state is
"just happens, correctly, every time," not once a flag exists.

- **5.0 Make Phase 4's signals load-bearing by default, not opt-in.**
  - `SelectionConfig.reliability_check_enabled` has never been exercised against real, live-cached
    TESS data — only mocked/stubbed tests exist (see Phase 4.3's PR #88 closeout note). Before
    anything else in this phase, run it for real (the `meridia reliability-check` CLI command
    against a real champion, or a short `evolve` run with the flag on) and confirm: it completes in
    a reasonable time under real MAST/cache conditions, the `scrambled_scr1/2/3` false-alarm rate
    actually lands near the configured `q` (the built-in sanity check), and the reported
    `inverted`/`inverted_scrambled` numbers are non-degenerate (not all 0 or all 1, which would
    signal a plumbing bug rather than a real result).
  - Once verified, flip `reliability_check_enabled: true` in `configs/selection.yaml` so every
    future `evolve` run gets this check at completion automatically — don't leave it as a flag a
    future session has to remember to pass. If the live run surfaces a real cost/timing problem
    (see PR #88's flagged-but-unmeasured real-scale cost), fix that first rather than shipping a
    default that's technically on but too slow/expensive to actually run — the goal is a default
    that's both on and cheap enough to always run, not just on.
  - `champion_reeval`'s flag-only behavior (a reeval score drop is visible in logs/DB, never
    auto-surfaced) is a similar remember-to-check gap. At minimum, surface it somewhere Phase 5.1's
    milestone-scoring step can't miss (e.g. `analyze-run`'s output, or the milestone report this
    phase produces) rather than requiring a manual DB query to notice a champion whose promotion
    score doesn't hold up under a fresh seed.
- **5.1 Assemble a frozen real-confirmed-planet test set**: a modest number (50-100) of real TESS
  single-sector light curves with confirmed TOIs, spanning the depth/SNR/event-count range this
  project cares about — record each star's actual cadence explicitly rather than assume 2-minute
  uniformly (the smoke set is not uniform; see the corrected data-regime note above). Score
  milestone champions against it. Track divergence between synthetic-
  injection recall and real-planet recall as the primary "are we overfitting to the harness" signal —
  per the injection-recovery-validity research, this is the check a same-generator dev/val split cannot
  provide.
  - Treat this real-planet recall divergence and Phase 4.3's real-noise false-alarm check as two
    complementary halves of the same question, not redundant work: 5.1 measures whether the
    detector still finds real transits it should (recall, on confirmed positives); 4.3 measures
    whether it stays quiet on real noise it shouldn't fire on (false-alarm rate, on non-injected
    real data with zero injection-model involvement). A champion that only looks good on one of the
    two is not actually validated — report both numbers together at the same milestone, not
    separately.
  - When choosing which champion(s) to run this real-planet validation against (if more than one
    candidate milestone is in play), prefer one that hasn't already been flagged by 4.1's
    champion-reeval as having a promotion/reeval score gap, per 5.0 above — don't spend real-planet
    validation budget on a champion already under suspicion from a cheaper synthetic-only signal.
- **5.2 Set honest, event-count-aware success criteria**, informed directly by the TESS few-transit
  research: recall targets for 1-2-event cases should be benchmarked against the field's own ~50-60%
  completeness ceiling at that regime, not treated as equivalent to the many-transit case.

**ADDRESSED 2026-09-09 (PRs #93, #94, #95).** Built to a plan revised twice via adversarial
`plan-critic` review before landing; deviations from the naive first-draft approach, and why:

- **5.0**: `reliability-check`'s `--scope-key` override now hard-errors on a manifest-hash mismatch
  instead of silently scoring the resolved champion against a different star set than the one that
  produced it. The check gets its own `reliability_check_max_seconds` budget field (both
  `configs/budgets.yaml` and `configs/budgets.railway.yaml`) instead of borrowing
  `max_generation_runtime_minutes` (an unrelated per-generation dial it had been reusing by
  coincidence). `champion_reeval`'s gap is now reported correctly in two cases the naive diff got
  wrong: it refuses to compute a gap against a stale row (`novelty_mode: grid` can swap an archive
  row's representative candidate without clearing `reeval_fitness`/`reeval_candidate_id` — a naive
  diff would silently compare two different candidates) and persists `error`/`gate_rejected`/
  `no_signature` outcomes (previously indistinguishable from "never attempted"), surfaced in
  `analyze-run`. **`reliability_check_enabled` flipped to `true` 2026-09-09**, after the real live
  verification run this entry's parent text describes (manually triggered per this project's
  standing rule, not run by an agent unprompted): 46 VALIDATION stars, 636s wall-clock (informing
  the `reliability_check_max_seconds` budgets above), `bls_baseline` landed at `scr_variant_far`
  =0.101 (expected ~q=0.1), confirming the check's own sanity mechanism works. That run also
  surfaced a real result on the then-current champion (candidate_id=245,
  scope `eb2a2486...:5ccebc35...:42`): completely degenerate `scr_variant_far`/`inverted_far`/
  `inverted_scrambled_far` = 1.000/1.000/1.000 — it fires on ~100% of real, non-injected light
  curves at its `tau=0.01` threshold, while the reference detector behaved correctly in the same
  run. Read as a real overfitting-to-the-synthetic-harness finding for that champion (exactly
  what this check exists to catch), not a plumbing bug — see `configs/selection.yaml`'s comment
  on this flag for the full numbers.
- **5.1**: the frozen real-planet set (`datasets/real_planets.json`, `RealPlanetSet`/
  `RealPlanetStar` in `data/real_planet_set.py`) is a fully standalone type — deliberately never a
  field on `DatasetManifest`/`DatasetStarEntry`, since either would change `_hash_manifest`'s output
  (the archive scope key) and silently orphan every existing archive row/baseline cache/resume
  lookup. 100 real, single-sector, confirmed/known-planet (CP/KP) TOIs sourced live from the NASA
  Exoplanet Archive and cross-checked against live MAST for single-sector status and real cadence
  (via the actual FITS `TIMEDEL` header, not inferred) — 71 two-minute / 29 fast-cadence, 15 open /
  85 sealed (gated behind `--allow-sealed`, mirroring `evaluate-holdout`'s `--allow-holdout`
  precedent), disjoint from `configs/smoke_dataset.yaml`'s existing splits and from the injection
  universe. Full query/methodology/exclusions documented in `datasets/README.md` for audit.
  Real-vs-synthetic divergence (5.1's "primary overfitting signal") is measured via a same-star
  paired synthetic twin, not a naive aggregate-recall comparison across different star populations:
  the real TOI's in-transit cadences are masked before injecting the twin, the twin is placed at a
  period outside the ±harmonic-tolerance window of the true period (so the two signals are never
  confusable by the matcher), and its geometry (`a_rs`/inclination) is solved in closed form to
  reproduce the TOI's real transit duration. New `classify_real_recovery`
  (`evaluation/recovery.py`) wraps the existing harmonic-tolerant `classify_recovery` with an
  epoch-window check and scores both arms identically, so the measured divergence isn't partly a
  matcher artifact.
- **5.2**: `meridia real-planet-recall` stratifies by event count and bands the 1-2-event stratum
  against the cited ~50-60% completeness ceiling (below/pass/above-band — exceeding the ceiling is
  flagged as a reason to check 5.1's divergence signal for overfitting, not treated as a pure win).
  Reports a Wilson score interval per stratum rather than leave-one-out/jackknife (rejected on
  review: on a proportion, LOO reduces to the jackknife, which reports per-star leverage but
  produces no usable confidence interval).
- Verification: each PR's targeted test suite plus a full-repo run (926 passed, 1 pre-existing
  xfail on PR #95) — no MAST download or full 100-star run was triggered by any test, only small
  local fixtures/mocks, matching this project's cost discipline for agent-driven work.

## Phase 5.5 — Promotion-gate hardening against real-data degeneracy (found by Phase 5.0's live run)

Phase 5.0's first real live `reliability-check` run (2026-09-09) found the then-current champion
(`candidate_id=245`, `RedNoiseCorrectedBLSDetector`, promoted 2026-08-25) is completely degenerate
on real, non-injected light curves: `scr_variant_far`/`inverted_far`/`inverted_scrambled_far` all
1.000 against a target of 0.10, while the paired BLS baseline correctly landed at ~0.101 in the same
run. Root cause (confirmed by reading the actual candidate source and archive row, not inferred):
the detector has a fallback path that hardcodes `score=0.01` whenever its red-noise-corrected SNR
computation fails to produce a usable value for every candidate period — a case that triggers on
almost every real/scrambled/inverted light curve (no coherent periodic dip to find) but rarely on
synthetic injections (which have one by construction). The archive's stage3-derived detection
threshold landed on that exact same 0.01 fallback value, and the reliability-check's independently
re-derived threshold landed on it too — a massive tie between "threshold" and "the value nearly
every real-noise realization scores," which is why FAR came back at ~1.0 instead of ~q. Recall on
synthetic weak/moderate/easy tiers (0.266/0.745/1.0) was good enough for a fitness score of 0.505 to
promote it anyway.

**This is not just a bug in one candidate — it's a real gap in the promotion pipeline**: nothing in
`fitness.py::matched_fpr_threshold`/`fitness()` checks whether the derived threshold sits on a
degenerate tied mass in the candidate's own score distribution, so any future candidate with a
similar "silently degrade to a constant when the real analysis is inconclusive" pattern would clear
promotion the same way. `champion_reeval` (Phase 4.1) would not have caught this either — it only
re-scores under a fresh *synthetic* seed, which is exactly the domain this failure doesn't show up
in. External research (LLM-evolutionary program search: AlphaEvolve/OpenEvolve-style reward-hacking
reports, GenProg's classic "return an empty list" exploit of a technicality in how test cases are
constructed; astronomy: Vio et al.'s series on matched-filter false-alarm-probability
misestimation under non-Gaussian noise, and the Kepler DR25 reliability methodology this project
already mirrors) confirms this is a well-documented, recurring failure class in both fields, not an
unusual one-off — see this session's research for full citations.

**Does not fix candidate 245 itself** — demoting/replacing the currently-promoted degenerate
champion is a separate, one-time action, not part of this phase's scope (this phase is about
preventing recurrence).

- **5.5-A: cheap early per-candidate real-noise degeneracy tripwire.** Extend the roadmap's
  already-planned-but-unbuilt Phase 3.2 "constant-score rejection" property check from "detector
  always returns the exact same score" to "detector's score distribution has an anomalous tied mass
  at any single value" (the actual failure mode found here — not fully constant, just a dominant
  tie). Run this against a small, locally-cached sample of real (unlabeled, no injection needed)
  light curves at the cheapest point in the pipeline that's practical (stage1-ish), so it costs
  near-nothing per candidate and never touches MAST in the hot loop. Also surface the sandbox's
  existing `meta["fallback"]`-style diagnostic metadata (already computed by some detectors,
  currently discarded) wherever it's cheap to do so — this specific bug would have been visible
  immediately if that flag reached anywhere a human or the fitness function could see it.
- **5.5-B: gate promotion on a real-data sanity check, not just an end-of-run report.** Both
  Phase 4.3's reliability-check (real-noise false-alarm rate) and Phase 5.1's `real-planet-recall`
  (real confirmed-TOI recall) already exist and already check against real, non-injected/non-
  synthetic data — the user's own instinct here (independently arrived at) is already built, the
  gap is that neither runs until a milestone/end-of-run, well after a bad candidate has already been
  promoted. Move (or add a cheaper subset-based version of) a real-data sanity gate to run *before*
  a promotion is finalized, not just after. Cost-aware: promotions are far rarer than per-candidate
  evaluations, so the existing ~636s/46-star reliability-check cost is plausibly affordable per
  promotion event even unchanged; a cheaper subset (e.g. the open real-planet-set split, or a
  smaller VALIDATION sample) is the fallback if it isn't.

  **Built (this PR, code complete; live-verification rollout still pending — see below).**
  Went with the cheaper-subset fallback, not the unchanged full battery: an adversarial plan review
  found that reusing `reliability_check.py`'s full 6-variant/paired-BLS-baseline battery unchanged
  would have mostly re-checked what Phase 5.5-F's DEV-side `far_real`/`far_cap` fitness penalty
  already enforces, while also paying a cost close to the full ~636s per promotion (the baseline
  pass runs unconditionally regardless of variant selection). The genuine, novel signal is the
  *same* `inverted`/`inverted_scrambled` real-FAR check Phase 5.5-F already uses, run on the
  **VALIDATION split instead of DEV** — a real-data population the candidate's fitness was never
  scored against — for a `Budgets.promotion_reliability_gate_n_stars`-star subsample (default 15)
  of the winning challenger only, with the BLS-baseline pass skipped entirely
  (`reliability_check.py`'s new `champion_override`/`include_baseline`/`max_stars` params).

  New module `evaluation/promotion_gate.py::check_promotion_candidate` classifies the result into
  exactly two buckets and **fails open on infra, closed only on a real over-cap detection
  result**: a MAST outage, a timeout, too-few-stars, a validation hiccup that silently degraded to
  baseline-only reporting, or a reported-champion identity mismatch never vetoes a promotion (Phase
  5.5-F's fitness penalty remains the backstop) — only a real, scoreable `inverted_far`/
  `inverted_scrambled_far` result above `FunnelConfig.real_far_cap` (0.50, the same already-
  calibrated constant 5.5-F uses) does. Wired into `evolution/loop.py`'s promotion block between
  the racing-near-tie veto and finalization — can only veto whatever survived Holm + racing, never
  promote something they rejected.

  Moving `insert_promotion_attempt` to run once, after both veto stages resolve `winner` (rather
  than during the earlier per-challenger loop), fixed a **pre-existing, independent bug** for free:
  a candidate later vetoed by `racing_near_tie_enabled` previously kept a stale `promoted=1` row
  with no correction path — confirmed by a new regression test
  (`test_promotion_gate_fixes_promoted_column_for_racing_veto_too`). Also closed, in the same PR
  (found during design review): `SelectionConfig`'s `selection_config_hash` was computed and
  stored on `runs.selection_config_hash` at `insert_run` time but never actually compared on
  `--resume` — `reliability_check_enabled`'s own docstring incorrectly claimed it was. Since the
  new `promotion_reliability_gate_enabled` field is specifically promotion-blocking, silently
  flipping it mid-run via `--resume` would have been a real safety gap, not just a stale claim —
  `get_run_config`/`run_evolution`'s resume path now compare it, same "NULL = unknown, allow" rule
  as the other two hashed configs.

  New `promotion_attempts` columns (`gate_ran`, `gate_passed`, `gate_inverted_far`,
  `gate_inverted_scrambled_far`, `gate_wall_clock_seconds`, `gate_infra_error`), populated only on
  the row belonging to whichever candidate the gate actually evaluated; surfaced in `analyze-run`
  as two severity-distinct flags (`PROMOTION GATE FAILED` for a real veto vs. a lower-severity
  inconclusive note for an infra skip) rather than conflated into one line.

  **Deliberately deferred, not built**: wiring `real_planet_recall.py` into this gate — it has no
  wall-clock budget and its per-star `except` records a MAST failure as `real_status=
  "not_recovered"`, indistinguishable from a genuinely bad detector, which would make it an
  actively misleading blocking signal today. Needs its own `_PreparedStarCache`-equivalent
  hardening first.

  **`promotion_reliability_gate_enabled` defaults to `false`** (`configs/selection.yaml`), same
  off-by-default convention `reliability_check_enabled` followed before its own live-verification
  flip (Phase 5.0-A) — this is new machinery in the promotion HOT PATH (every promotion event, not
  once per run) and must be proven end-to-end against live MAST data (a forced-failure smoke test,
  then a real-threshold pass, per this project's standing rule that a real-data check against live
  MAST is manually triggered, not run by an agent unprompted) before its default flips true.
  `Budgets.promotion_reliability_gate_max_seconds` (900.0) is an **unmeasured placeholder**
  extrapolated from `reliability_check_max_seconds`'s single 636s/46-star data point — retune from
  the live verification run's actual wall-clock time before flipping the flag, same convention
  `reliability_check_max_seconds` itself followed.

  **NEXT UP: live MAST verification (manual, human-triggered — not run by an agent unprompted).**
  Before flipping `promotion_reliability_gate_enabled: true`: (1) force a failure — temporarily set
  an unreachable `far_cap` for one small `evolve` invocation — and confirm the veto fires
  end-to-end, the champion doesn't change, and the run completes normally; (2) revert to the
  calibrated cap and confirm a real promotion passes with sane `inverted_far`/
  `inverted_scrambled_far` numbers; (3) only after both succeed, retune
  `promotion_reliability_gate_max_seconds`/`promotion_reliability_gate_n_stars`'s placeholder
  defaults (budgets.py) from that run's actual measured wall-clock time, flip the flag in
  `configs/selection.yaml` with a changelog-style comment citing this run's numbers (matching
  `reliability_check_enabled`'s own Phase 5.0-A precedent), and close out this entry.
- **5.5-C: reset, don't surgically fix, the existing archive.** No real search has run under
  production stakes yet — this is a pre-production system finding a real gap in itself, which is
  the point of Phase 5. Once 5.5-A/B's guardrails land, wipe the archive DB (`evolve.db` and its
  `archive`/`candidates`/`generations` tables — the whole thing, not a targeted delete of just
  candidate 245's row) and start a fresh `evolve` run under the hardened gate, rather than trying to
  carefully demote/replace one contaminated champion inside state that predates the fix. Simpler and
  lower-risk than surgical cleanup, and avoids leaving other not-yet-discovered rot in the same
  archive from before this gap was known about.
- **5.5-F: fold a held-out real-noise FAR term into `fitness()` itself.** ✅ Built (this PR).
  5.5-B moves a real-data check *before promotion*; this item goes further and puts the term in
  the function that drives selection *every generation*, because a check that only runs at
  promotion time still lets the whole search climb toward high-real-FAR candidates and only
  discovers it at the end. New fitness:

      F'(q) = f_recall(q) × clip((far_cap − far_real) / (far_cap − q), 0, 1)

  with `q=0.10`, `far_cap=0.50`. `far_real` = the fraction of a candidate's `real_far` rows
  (K=20 DEV stars × 2 DR25-style signal-destroying realizations, `inverted` and
  `inverted_scrambled`) that clear the candidate's own control-derived `tau`, with **crashed rows
  counting as alarms** — crashing on inverted flux (`2.0 − flux`) is a real failure on real data,
  and it is the failure mode most likely to be silently dropped.

  **What was actually missing, stated precisely** (this framing was corrected once on review and
  should not regress): stage3's `control` case is *not* synthetic — it is real, never-injected
  VALIDATION flux, and `matched_fpr_threshold` already derives `tau` from it, which already
  creates real selection gradient. The gap is **generalization**: nothing checked whether a `tau`
  fitted to that in-sample pool still holds on real noise the candidate was never thresholded
  against. This mirrors `reliability_check.py`'s own split between in-sample `scr_variant_far`
  and held-out `inverted_far`/`inverted_scrambled_far`.

  **Calibrated, not guessed.** `far_cap` was fixed by an offline replay of all 278 archived
  stage3 candidates against this exact battery (~11k sandboxed evaluations,
  `scripts/replay_real_far_calibration.py`) *before* any live wiring was written, against a
  preregistered decision rule on `z` (the fraction of currently-F>0 candidates driven to F'=0).
  See the PR for the measured `z` and which branch it took. A replay-fidelity note worth
  remembering: 164 of the 278 candidates predate the `transitforge` → `meridia` package rename
  and must have the import prefix rewritten, or they all score as 100% crashes and the measured
  distribution is garbage.

  **Promotion-gate integration is the delicate part.** `paired_bootstrap_delta` partitions rows
  into a resampled block (INJECTED + CONTROL, keyed by `tic_id`) and a fixed block (REAL_FAR).
  DEV real-noise stars and VALIDATION injected stars are not exchangeable units — pooling them
  would take `n_stars` 46 → 66 — and `real_far` is deliberately constant within a run, so
  bootstrapping it would add variance corresponding to no real uncertainty. The result is that
  `far_penalty` is a provably constant scalar per candidate across all resamples.

  Also landed here: a `CaseKind` enum replacing every `rp_rs is None` dispatch (a `real_far` case
  also has `rp_rs=None` and would have silently taken the control branch, getting the *wrong
  flux* with no crash); `f_recall`/`far_real`/`far_penalty` persisted as separate columns so a
  reliability zero is distinguishable from a found-nothing zero; and real_far rows mirrored onto
  the trusted comparators, which would otherwise enjoy an implicit `far_penalty=1` by absence.

  Depends on **5.5-A2** (PR #99): `far_real`'s comparator must match `_row_recovered`'s, so both
  route through one `_clears_tau` helper. Note that zeroing the *degenerate constant-score*
  candidate is A2's job, not this one's — under the current non-strict `>=` such a candidate
  still reads `f_recall = 1.0`.
- Sequencing: needs its own plan + adversarial `plan-review` pass before building (this is a real
  change to the promotion gate, not a small fix) — do not build directly from this roadmap entry
  alone.

## Phase 6.0 — Few-transit validation methodology (NEXT — closing the gap to long-baseline-survey confidence, within what single-sector data allows)

Added this session, prompted by the gap-recall-impact work (Phase A/B follow-ups, PR #110-#115):
a real Railway run found ~70-74% of injected-transit test cases have their transit window
overlapping a TESS quality-mask gap. External research confirmed this magnitude is expected, not a
bug — a structural consequence of single-sector (~27-day) TESS baselines combined with this
project's 0.5-15 day period range, where longer periods often yield only 1-2 OBSERVED transit
epochs per star. A star-resampled significance test (avoiding the per-row pseudo-replication a
naive per-item test would introduce — rows from the same star are correlated) found NO
statistically significant recovery-rate difference between gap-affected and unaffected items at
current dataset scale (46 stars, all six case-tier/detector CIs included zero) — the gap-overlap
finding is real and worth understanding, but isn't currently distorting benchmark recall.

That result surfaced a deeper, separate question: with only 1-2 observed transits per star, is
there enough signal to reliably distinguish a transit from noise at all, the way Kepler's
many-transit (often dozens, across a 4-year baseline) phase-folding can? Researched this session —
key finding: **the field does not close this gap with better statistics on the same single-sector
data.** No published work claims Kepler-equivalent confidence from single-sector TESS photometry
alone. Real confirmed single/few-transit TESS planets (e.g. TOI-4465b, the GOT'EM survey series)
follow a two-stage pattern: flag cheaply and honestly from photometry alone, then spend real
follow-up resources (RV, targeted ground photometry) to actually confirm. The achievable ceiling
from software/statistics alone is real completeness ~50-60% at N=1-2 (vs. Kepler's >85% at N≥3),
driven by a genuine physical degeneracy (one transit constrains depth/duration but leaves
period/eccentricity underdetermined), not just weaker statistics.

**What's actually worth building now** — closes the gap between "detector says something" and "a
correctly-scoped, honestly-calibrated candidate flag," entirely from data already in hand:

- **6.0.1** Adopt an FPP/NFPP-style validation statistic (`TRICERATOPS`-style, Giacalone & Dressing
  2020: FPP<0.5%, NFPP<0.1%) as the real, field-accepted "credible candidate" bar — works without a
  well-constrained period, unlike `vespa` (Morton), which needs phase-folded consistency and
  doesn't apply cleanly to a genuine N=1 monotransit.
- **6.0.2** Add shape-based period/eccentricity posterior estimation for N=1-2 candidates
  (`MonoTools`-style, Osborn et al. 2016/2022: duration + depth + stellar-density prior → implied
  orbital velocity via Kepler's third law → period posterior, agnostic to folding). Prerequisite
  for 6.0.5 below — can't schedule a follow-up observation without a period estimate.
- **6.0.3** Add per-transit, N-agnostic false-positive checks using data already available: pixel-
  level centroid/difference-imaging offset checks (per-transit, doesn't require folding — same
  technique LEO-Vetter, arXiv:2509.10619, uses), and a stellar-rotation/spot-crossing consistency
  check (characterize the star's own out-of-transit variability/rotation period, test whether a
  single dip's timing/shape is consistent with a spot-crossing rather than a transit — established
  practice per K2-25/TOI-3884b spot-crossing literature).
- **6.0.4** Explicitly calibrate and REPORT against the real ~50-60% completeness ceiling at N=1-2,
  not an implied Kepler-parity number — a scoping/documentation fix as much as a code one. Anywhere
  this project surfaces a confidence/completeness figure for a few-transit candidate should say
  what regime it's in.

Sequencing: 6.0.1-6.0.4 are software-only, use existing single-sector data, and don't require any
new infrastructure or telescope time — do these regardless of whether Phase 6.0's addendum below is
ever pursued. They're the concrete next step out of this session's gap-recall-impact investigation,
not speculative.

### Addendum — confirmation-grade follow-up (deferred, requires new data/infrastructure/time, not scoped)

Recorded for future reference, NOT authorized or scoped as work yet. These are the field's actual
path to closing the remaining gap (genuine confirmation-grade confidence, not just a well-calibrated
candidate flag) — but per the research above, that gap is closed with new observations, not new
code, and represents a real infrastructure/time/cost investment decision separate from anything
Phase 6.0 above requires:

- **6.0.5** Register with TFOP SG1 (TESS Follow-up Observing Program) and use the TESS Transit
  Finder to schedule ground-based photometric recapture of a predicted transit for the strongest
  candidates, once 6.0.2 provides a period posterior to schedule against. Established, real
  community infrastructure (e.g. TOI-4465b's 13-site campaign, GOT'EM Survey VI, arXiv:2506.20019) —
  but a predicted-transit window can be many hours wide, and this costs real coordination per
  candidate.
- **6.0.6** Radial-velocity follow-up as the primary independent confirmation route when
  photometric recapture isn't practical (long periods, faint targets) — genuinely expensive
  (telescope time, likely a collaboration), the GOT'EM survey's whole reason for existing. Reserve
  for a small number of top candidates only, never a pipeline-wide strategy.
- **6.0.7** Passively track which candidate host stars fall in TESS sectors scheduled for future
  re-observation (TESS revisits the same ecliptic hemisphere roughly every ~2-3 years in extended
  missions) — free, but slow (1-3+ year wait) and not directed by this project's own priorities, so
  not something to actively wait on for a near-term discovery claim.

---

## Phase 6 — Beyond evolution: actually searching for a real exoplanet (the point of all of this)

Not previously part of any plan — added because of the reframed goal.

- **6.1** Once a champion detector clears the Phase 5 real-planet validation bar by a real margin (not
  just synthetic F(q)), run it across a real, uncharacterized TESS target corpus (not the training/
  injection stars) at scale.
- **6.2** Build a vetting workflow for anything it flags: apply the same per-event vetoes from Phase 1.5
  as a real triage step, check against known-EB/known-variable catalogs, and apply standard
  false-positive checks (centroid/pixel-level check if/when that data becomes available, secondary-
  eclipse search) before treating any flagged candidate as a real discovery lead. Phase 6.0 above
  supplies the concrete methodology for the N=1-2 case this bullet previously left unspecified.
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
  search. Should land after Phase 5 (real-planet validation), not before. **As of 2026-09-09, this
  is now a real-TLS comparison** (`docs/ENDPOINT.md`'s primary comparator), costing roughly 1-1.5h
  of one-time trusted compute (not per-candidate) rather than the old hand-rolled approximation's
  near-instant pass — budget for that when actually scheduling this run.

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
