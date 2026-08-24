# Roadmap: proving selective pressure improves on BLS (and TLS)

Written 2026-08-23, after a four-agent research pass (two internal code audits, two literature
reviews) triggered by a priority shift away from UI/UX work and back onto the core hypothesis.
This supersedes scattered mentions of "next steps" across README.md/RESEARCH_LOG.md/HANDOFF.md by
collecting them into one ordered plan. It does not replace `docs/ENDPOINT.md` (the preregistered
final-analysis spec) — anything here that would touch the preregistered claim needs a formal
amendment there, not a silent edit.

## Where we actually are

The core hypothesis — an LLM-driven evolutionary loop can discover a transit detector that beats
BLS on recall without regressing false-positive rate — has one real live data point on the
**pre-redesign** selection code (run `7341a59e758b4522878fcc80cf9b0a9d`, legacy `recall_score`,
9 generations, champion never changed, no promotion) and **zero** live runs on the current,
structurally different archive-redesign code (F(q) matched-FPR fitness, behavioral-signature
clustering, PRs #4/#5, merged 2026-08-22). Everything below is written with that gap front and
center: we do not yet know whether the plateau is a solved problem.

## Finding 1 — the plateau is real but was diagnosed on since-replaced code

Code audit of `evolution/archive.py`, `selection_simulation.py`, and `configs/selection.yaml`
confirms the plateau run used softmax parent-sampling at `temperature_initial=0.10,
temperature_min=0.02`, which the existing `selection_simulation.py` analysis already showed
concentrating ~61% of parent draws on candidates 51+52 — real evidence of exploitative selection
pressure on the *old* system. But the *current* `archive.py` clusters by exact behavioral-
signature equality, not fitness proximity, and admits any behaviorally-novel candidate
unconditionally regardless of fitness — novelty pressure is now structural rather than a
sliding-window/exact-hash bolt-on. This closes off one plateau hypothesis (weak novelty
detection) at the code level, but the softmax temperature schedule is untouched and remains the
live exploitation risk. **No pilot run exists yet to confirm any of this empirically.**

## Finding 2 — external research says a 9-generation plateau is expected, not surprising

Literature review of FunSearch, AlphaEvolve, OpenEvolve, and ShinkaEvolve (the closest published
analogues to this project's LLM-evolutionary-loop design) found that every one of them needed
explicit structural-diversity machinery — island models with periodic worst-island resets
(FunSearch), MAP-Elites-style niche archives (AlphaEvolve, OpenEvolve), and pre-evaluation
novelty/similarity rejection rather than post-hoc exact-hash dedup (OpenEvolve's embedding check,
ShinkaEvolve's "code novelty rejection sampling") — specifically *because* temperature annealing
or softmax selection alone converges prematurely at small scale. None of the sources reported a
"generations until plateau" baseline, but the pattern across all of them is that stagnation by
single/low-double-digit generations is exactly the failure mode these mechanisms exist to fix.
This weakly favors "selection pressure/exploration design," not "dataset exhaustion," as the more
likely explanation if the plateau recurs on the current code — but it's still a hypothesis to
test, not a conclusion to act on yet.

## Finding 3 — TLS is the real bar; "beats BLS" alone is a soft claim to domain readers

Literature review confirms Transit Least Squares (Hippke & Heller 2019) is the de facto modern
standard baseline in the field (used in PLATO reference pipeline work, multiple TESS/K2 survey
papers), with published headline numbers around ~93% vs. ~76% recall against BLS at matched false
alarm rate — concentrated in exactly the shallow/small-planet regime this project probes. A
domain-literate reviewer would likely read "beats BLS" alone as a weak claim (TLS already gets
most of that gain for free); "beats TLS" would be genuinely notable.

**This is already anticipated in the codebase, not new scope.** `detectors/reference/tls_like.py`
implements a deliberately hand-rolled, budget-bounded, sandbox-fair `TLSLikeDetector` — explicitly
*not* the real `transitleastsquares` package (its own docstring rules that out: a full TLS grid
search doesn't fit the per-star time budget, and importing an off-the-shelf detector into the
sandbox comparison would be unfair to LLM candidates that must build everything from
numpy/scipy/astropy). It's inserted into the archive as a `reference` entry — never sampled as a
parent, never shown to the LLM — precisely so it can validate the F(q) measurement pipeline
(`docs/ENDPOINT.md`) without contaminating discovery. External research on real TLS's runtime
(order 10s+ per light curve on TESS 2-min cadence, JIT warm-up overhead) confirms this scoping
call was correct: the real package would not fit inside `max_candidate_runtime_seconds` as a
per-candidate comparison, only as an occasional external calibration pass.

**Implication, not yet acted on:** `ENDPOINT.md`'s preregistered primary claim is "beats/rivals
BLS," with TLS-like used only as an internal pipeline-validation control. Given Finding 3, it's
worth deciding — before the holdout run, per ENDPOINT.md's own amendment rules — whether the final
report should *also* surface entrant-vs-TLS-like as disclosed context (not a second primary
claim, not gated on it), so a reader isn't left to wonder how the result relates to the field's
actual state of the art. This is a documentation/reporting decision, not a pipeline change — the
TLS-like detector already exists and is already computed.

## Roadmap, in order

1. **Run the preregistered archive-redesign pilot** (`evolve --generations 8 --population 4` on
   current F(q)/behavioral-clustering code, success criteria already defined per the parked pilot
   plan: ≥3 distinct behavioral clusters beyond baseline, ≥1 archive member with F(0.1) >
   baseline's 0.199, zero determinism violations, cost within projection). This is the single
   highest-value next action — it's the first live data point on the code that actually matters,
   and it directly tests whether behavioral-signature clustering alone already prevents a repeat
   plateau before any further selection-pressure work is justified. Everything below is
   contingent on what this run shows.

   **DONE — 2026-08-24, via existing data, no new run needed.** Before launching a fresh pilot,
   `transitforge analyze-run --pilot-criteria` (added in #40, scope-key bug fixed in #41) was run
   against two runs already sitting in the shared `evolve.db` from an earlier session on current
   master: `a720b8a72b624ef08f552d2aad7f1b92` (5 gen, pop 4, $6.91, completed) and
   `88185e43554240edaea9f401acbaa5af` (5 gen requested, 3 run, $3.61, budget-capped). Both PASS
   all four criteria: 31 active behavioral clusters (scope-wide, well above the baseline), best
   active F(0.10)=0.510 vs. baseline 0.199, zero determinism violations, both well within budget.
   Two caveats, not blockers: (a) the 31-cluster count is cumulative across every run ever run at
   this (manifest, funnel-config) scope, including pre-redesign runs — it shows the archive *is*
   diverse, not that the new selection code alone *produces* that diversity from an empty archive;
   (b) `88185e43`'s own `top2_parent_share` hit 41.7%, tripping `run_health.py`'s >40%
   over-exploitation flag — real exploitation pressure showed up on a real run even with a diverse
   archive to draw from. This is exactly the evidence item 2 below is gated on — proceeding
   straight to it rather than spending another ~$19-25 on a run that would just add a third
   similar data point to an already-cleared bar.
2. **If the pilot still shows one cluster dominating parent draws** (re-run
   `selection_simulation.py`-style analysis against the pilot's real archive state, not a static
   snapshot): retune `temperature_initial` upward (0.10 → 0.25 tested directionally in the old
   simulation, untested live) as the cheapest lever, before reaching for structural changes.

   **DONE — 2026-08-24.** `temperature_initial`/`temperature_min` retuned 0.10→0.25 / 0.02→0.05
   (#42), then confirmed live: run `2653328920604e3da8bb597c86363a0c` (8 gen, pop 4, --resume
   after #44's dead-worker-pool crash fix, $9.91 total) measured `top2_parent_share=21.9%` via
   `analyze-run` — down from `88185e43`'s pre-retune 41.7%, well clear of `run_health.py`'s 40%
   flag. **The retune alone resolved the over-exploitation signal** item 3 below was gated on.

   **But the plateau itself did not move**: champion stayed candidate 52 (F=0.546) through all 8
   generations, zero promotions (`gen 1-8: promoted=False`), despite 4 candidates/generation and
   an archive no longer over-exploiting one cluster. This decouples the two problems this roadmap
   conflated: over-exploitation (item 2/3, now resolved) is not what was causing the plateau. Two
   new, unresolved observations from this run: (a) `analyze-run` flagged `truncation_rate=15.8%`
   (>15% threshold) — a meaningful fraction of LLM calls are hitting `llm_max_output_tokens`,
   which could itself be capping candidate complexity/quality independent of selection pressure;
   (b) with over-exploitation ruled out, item 7's dataset-exhaustion hypothesis is now the
   better-supported explanation per this item's own stated criterion ("if it still plateaus even
   with structural fixes"). Item 3 below is closed as a result — see its own dated entry.
3. **If retuning temperature alone doesn't fix it**: borrow the lightest-weight structural-
   diversity mechanism from the literature review rather than inventing one — most promising
   candidates, roughly in order of implementation cost: (a) protect the current champion's cluster
   from ever being evicted/starved regardless of temperature (cheap, matches every system
   reviewed treating "don't let the incumbent collapse into copies" as a hard invariant); (b) a
   small island model (~3-5 independent populations per the CodeEvolve exploration/exploitation
   finding) with periodic reset of the worst-performing island; (c) pre-evaluation novelty
   rejection by behavioral-signature distance rather than only post-hoc archiving (ShinkaEvolve/
   OpenEvolve pattern) — likely the most invasive of the three, save for last.

   **CLOSED (trigger not fired) — 2026-08-24.** This item is gated on "if retuning temperature
   alone doesn't fix it" (over-exploitation). It did: run `2653328920604e3da8bb597c86363a0c`
   measured `top2_parent_share=21.9%` post-retune, down from `88185e43`'s pre-retune 41.7% and
   clear of the 40% flag. None of (a)/(b)/(c) above need building. Verified via `/plan-review`
   against a real, unbuilt-feature-shaped mistake: an earlier draft of this closure justified it
   as "a sampling floor can only raise draw probability, never lower concentration" — wrong on two
   counts (no such floor exists in this codebase to reason about, and a standard floor design
   would in fact redistribute mass away from top entries). The trigger-not-fired reasoning above
   is the actual, verified basis. **This says nothing about the champion plateau itself** — that's
   a separate, still-open problem; see item 7's dated entry.
4. **Decide and execute the TLS-like reporting question** (Finding 3's implication) before the
   holdout run — either amend `ENDPOINT.md` to disclose entrant-vs-TLS-like as contextual
   reporting, or explicitly decide not to and record why. Low cost either way since the detector
   and its F(q) score already exist; this is a documentation decision window that closes once the
   holdout run starts (ENDPOINT.md's own rule).

   **DONE — 2026-08-24.** Decided: disclose. `evaluate-holdout --include-secondary-tls-like` now
   defaults to `True` (was `False`); `docs/ENDPOINT.md`'s Amendments section records the dated
   entry. Non-primary, non-gating — the primary decision rule (beats/rivals-BLS) is unchanged.
   This also finalizes item 6 below.
5. **Wire FPR into promotion (gating, not just display)** — independent of the plateau work.

   **DONE — shipped in PR #43 (before this roadmap was written), tagged/surfaced further in #48.**
   This item's own status was never updated when #43 shipped, leaving a stale contradiction: this
   line still called it "the standing gap" while README's own Limitations section (correctly)
   documented the gate. Fixed 2026-08-24 — see `README.md`'s "FPR gating" Limitations entry and
   `RESEARCH_LOG.md`'s "FPR promotion gating shipped" entry for the real history, including the
   real archive-sampling gap #48 found and fixed (a gated candidate stayed fully resamplable with
   nothing surfacing the gate to future parent/inspiration draws).
6. **`evaluate-holdout`** — the final sealed-holdout comparison command.

   **DONE (built) — 2026-08-24.** Shipped in #45: `evaluate-holdout` CLI command, gated behind
   `--allow-holdout`, samples the archive's best entrant via `select_entrant`, runs it through the
   sandboxed `_run_stage` path (not `run_funnel`, which structurally can't reach `SplitName.HOLDOUT`)
   against the preregistered K=8/16 battery (`holdout_funnel_config`), and computes the paired-
   bootstrap primary decision vs. BLS. Built, not yet *run* — running it starts the holdout window
   (`ENDPOINT.md`'s own rule), so it correctly waits on item 4's decision below, not on any
   remaining implementation work.
7. **Dataset scale-up (~200-500 stars)** — only once there's a clear reason (per the original
   spec's stop/go criteria). Item 1's pilot result is itself possible evidence either way: if the
   pilot produces real diversity/improvement on the current dataset, scale-up is not urgently
   needed yet; if it still plateaus even with structural fixes, dataset exhaustion becomes a
   better-supported hypothesis worth testing directly.

   **SCOPED (not started) — 2026-08-24.** The "24-star" figure above was stale — the actual
   dataset (`configs/smoke_dataset.yaml`) is 100 TIC IDs (42 DEV / 27 VALIDATION / 31 HOLDOUT,
   TESS-confirmed exoplanet hosts sourced from a manual NASA Exoplanet Archive TAP query, no
   automated sourcing pipeline; deterministic hash-based splitting so growing the list doesn't
   reshuffle existing stars). Over-exploitation is now ruled out (item 2 above) without item 3's
   structural mechanisms ever being tried — per this item's own criterion, dataset exhaustion is
   the *better-supported* hypothesis, but it is not confirmed, and this entry is a scoping writeup
   for a future go/no-go, **not a green light to start**.

   Two real blockers make this bigger than "point at a bigger star list": (a) **sourcing** — no
   automated pipeline exists, each expansion needs a manual TAP query + dedup against the existing
   100; (b) **compute budget** — per-candidate evaluation time scales linearly with DEV+VALIDATION
   star count (currently 69), and `configs/budgets.yaml`'s `max_candidate_runtime_seconds` has
   already been raised 3x (300→600→4800→9600) on the CURRENT dataset chasing timeouts. 200-500
   stars is 2.9x-7.2x that count — real infra/cost decisions, not a config tweak. Options, roughly
   cheapest first: (i) a modest intermediate step to ~150 stars before committing further; (ii)
   reduce population/generations to hold total candidate-evaluation-seconds roughly constant while
   adding stars; (iii) accept the current ceiling and rent burst compute for one larger validation
   run. HOLDOUT (31 stars, sealed per `docs/ENDPOINT.md`) is explicitly out of scope for any of
   these — only DEV/VALIDATION would grow.

   **DONE (modest step) — 2026-08-24.** Executed option (i). Queried the NASA Exoplanet Archive
   TAP for TESS-confirmed hosts (`disc_year <= 2022`, extending the prior `<= 2021` cutoff),
   deduplicated against the existing 100, and — unlike the two prior expansions — filtered
   candidates by their *computed* split before appending, keeping only DEV/VALIDATION hits (see
   `/plan-review`, which caught that the original approach would have let HOLDOUT grow
   proportionally, contradicting this item's own "only DEV/VALIDATION would grow" line above).
   Took the first 50 non-holdout candidates in earliest-discovery order (31 dev, 19 validation).
   `prepare-data` succeeded on all 150 stars (0 failures); split-stability check confirmed all 100
   original TIC IDs kept byte-identical splits and 0 new stars landed in holdout. New composition:
   150 total (73 DEV / 46 VALIDATION / 31 HOLDOUT — holdout unchanged). Full details in
   `RESEARCH_LOG.md`'s 2026-08-24 entry. This is sourcing/caching only — no `evolve` run on the
   expanded set, no `configs/budgets.yaml` change; options (ii)/(iii) and the actual go/no-go on
   running a search here remain separate, later decisions.
8. **Grazing-transit difficulty tier (b > 0.8)** — untested failure mode, real rework of
   `injection/sampling.py`'s rejection-sampling logic needed. Lower urgency than 1-6; a dataset-
   design improvement, not a selection-pressure one.

   **DONE (foundation, opt-in) — 2026-08-24.** Added `injection/sampling.py::
   sample_grazing_impact_param` — deterministic per-(star, seed) high-impact-parameter b in
   [0.8, 0.95], reusing the star's own sampled period/a_rs (only inclination differs from the
   other difficulty cases), validated against the same duration-grid check `sample_base_params`
   already uses. Sanity-checked across period=2/5/10 days: every (period, a_rs) pair in the
   existing sampling range admits a valid b in that window, so this isn't a mostly-`None` feature
   in practice. `BenchmarkCase` gained an `impact_param` field (`evaluation/benchmark.py`) so
   `run_benchmark` can override a case's geometry; `run_baseline_benchmark`/`_benchmark_one_star`
   gained an `include_grazing` flag that builds a per-star grazing case when the geometry allows
   it. Wired to `transitforge benchmark-baseline --include-grazing`. Deliberately NOT added to
   `DEFAULT_CASES` or `evolution/funnel.py`'s stage1-3 battery — a per-case impact parameter can't
   be a static value in a shared tuple (it depends on each star's own a_rs), and wiring an
   untested case into the live `evolve` funnel would silently change every future run's cost and
   behavior, which is a bigger call than this item asked for. It is also not wired into
   `FITNESS_CASES`/`recall_score` — same reasoning as the existing `easy` case (diagnostic
   first, gate later only once there's real recall data to justify it).

   **Not done, deliberately left as later, separate decisions:** (a) actually running
   `benchmark-baseline --include-grazing` against the dataset to get a real recall number for
   this failure mode (this session made the capability real but didn't spend the compute); (b)
   whether/how to fold a grazing case into `evolve`'s funnel and fitness once (a) shows whether
   detectors actually struggle with it.

## What this roadmap deliberately does not change

- `docs/ENDPOINT.md`'s primary preregistered claim (beats/rivals BLS) stays as-is unless a formal
  amendment is recorded there — this document does not silently redefine the endpoint.
- The decision to keep the real `transitleastsquares` package out of the sandboxed per-candidate
  path is reaffirmed, not reopened — the runtime-budget and sandbox-fairness reasoning in
  `tls_like.py`'s own docstring holds up against the external research on real TLS's cost.
- UI/UX work stays paused per the prior handoff note — nothing here depends on it.
