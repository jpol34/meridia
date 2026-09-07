> **ARCHIVED (2026-09-06) — superseded by `docs/ROADMAP.md`.** This file is the pre-2026-09 roadmap,
> renamed to this dated/archived path when `docs/ROADMAP.md` was rewritten to reflect a reframed
> goal (real exoplanet discovery, not just beating BLS/TLS on synthetic F(q)) and a large research
> pass that corrected several measurement/design issues this document's own analysis relied on (the
> FPR metric, the annealed-temperature schedule, behavioral-signature clustering as a novelty
> proxy). This file's "2026-08-27 — Next round" section is superseded except for two items the new
> roadmap explicitly carries forward as still-open: item 3 (stress-test F(q) against
> targeted/non-uniform manipulation) and item 5 (run `evaluate-holdout` for real). Kept for
> historical context (the plateau investigation, the temperature retune, the TLS-quarantine
> decision) — read `docs/ROADMAP.md` for what to actually do next.

# Roadmap: proving selective pressure improves on BLS (and TLS) [ARCHIVED]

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
   `meridia analyze-run --pilot-criteria` (added in #40, scope-key bug fixed in #41) was run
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
5. **Wire FPR into promotion (gating, not just display)** — the standing gap flagged in README's
   Limitations: nothing currently stops a candidate from gaming `recall_score` by being
   trigger-happy on the no-injection control. Independent of the plateau work; can proceed in
   parallel once someone has bandwidth.

   **DONE — 2026-08-24, PR #43 + #48.** This entry was never updated when the work shipped —
   caught and fixed 2026-08-27 while re-scoping the next round of work (see the dated section at
   the end of this file). A challenger whose legacy FPR regresses more than
   `fpr_regression_tolerance` beyond the champion's is blocked from promotion; a related
   archive-sampling gap (a gated candidate still getting resampled as parent/inspiration) was also
   found and fixed. See README's Limitations ("FPR gating") for the full mechanism.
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

   **Scope stability rule — added 2026-08-25.** This 100→150 expansion silently reset the
   champion lineage: candidate 52's ~26-generation history in the 100-star scope was abandoned
   for a fresh candidate 166 lineage, because the archive is keyed by
   `scope_key = manifest_hash:funnel_config_hash:seed` (`archive.py`) and nobody decided on
   purpose to discard the old lineage — it was an unnoticed side effect of `manifest_hash`
   changing. This has now happened twice (once here, once earlier via a funnel_config change).
   **Any future change to the star manifest, funnel config, or seed resets the archive to a
   fresh scope.** `evolve` now auto-detects a cold new scope and carries forward the prior
   scope's surviving archive representatives automatically (re-evaluated against the new
   universe — see `evolution/carry_over.py`); the person making the change must still call out
   in the RESEARCH_LOG entry what carried over and what didn't, not rely on the log output alone.
8. **Grazing-transit difficulty tier (b > 0.8)** — untested failure mode, real rework of
   `injection/sampling.py`'s rejection-sampling logic needed. Lower urgency than 1-6; a dataset-
   design improvement, not a selection-pressure one.

## What this roadmap deliberately does not change

- `docs/ENDPOINT.md`'s primary preregistered claim (beats/rivals BLS) stays as-is unless a formal
  amendment is recorded there — this document does not silently redefine the endpoint.
- The decision to keep the real `transitleastsquares` package out of the sandboxed per-candidate
  path is reaffirmed, not reopened — the runtime-budget and sandbox-fairness reasoning in
  `tls_like.py`'s own docstring holds up against the external research on real TLS's cost.
- UI/UX work stays paused per the prior handoff note — nothing here depends on it.

## 2026-08-27 — Next round, re-scoped and sequenced: math/science methodology only

Jordan's explicit call: focus exclusively on the mathematical/scientific methodology from here —
UI/UX and infra stay paused (per the 2026-08-23 priority-shift note above, still in force). This
section is the authoritative ordering for that work; supersedes the informal "highest-signal open
items" list in HANDOFF.md's 2026-08-23 entry, which is now stale against it (item 3 below was
listed there as closed/deprioritized; it's reopened here because the dataset-exhaustion
alternative it was gated on has since weakened, not strengthened — see its own entry below).

**Ordering principle:** easiest-first, but never ahead of a real dependency. Concretely: (1) is a
config-and-test change with no code-design risk, and strictly improves the rigor of every
downstream evaluation — so it goes first regardless of size, not because it's cheapest for its own
sake. (2) is the actual open scientific question and the most valuable single experiment on this
list, but a fair test of it needs (1)'s seed-diversity fix in place first, or a positive result is
itself only weak evidence (a diversity mechanism "solving" a 2-seed answer key proves less than
solving a real distribution). (3) and (4) are independent methodology-soundness checks that can
run any time after (1)/(2) but should land before (5), so a value spent on the sealed holdout is
spent on a champion and a metric that have both been stress-tested. (5) is deliberately last: it's
irreversible (starts the sealed-holdout window, `docs/ENDPOINT.md`'s own rule) and only worth
running once the earlier items give real confidence in what's being tested.

1. **DONE (2026-08-27). Widen the stage3 injection-seed distribution beyond 4 realizations.**
   Every candidate in a run was judged against the same fixed `stage3_injection_seeds` (live config
   value was already 4, not the pydantic default of 2 — several docs had drifted stale on this) —
   closer to hill-climbing a fixed answer key than measuring generalization (see README's
   "Statistical resolution of the promotion decision" honesty note). Raised `stage3_injection_seeds`
   4 → 8 in `configs/funnel.yaml`, matching `HOLDOUT_INJECTION_SEEDS` (`evaluation/holdout.py`) to
   narrow (not eliminate — `stage3_control_seeds`/`q` still differ) the search-vs-holdout protocol
   gap. Scaled `configs/budgets.yaml`/`budgets.railway.yaml`'s per-candidate/per-generation runtime
   ceilings proportionally to the +48% stage3 eval-count increase (1148 → 1700 evals/candidate at
   the live 73/46 dev/validation split); added a scope-key regression test
   (`tests/test_evolution_loop.py`); fixed stale "27 validation stars"/"default 2"/"100-star"
   references across `README.md`, `configs/selection.yaml`, `configs/funnel.yaml`, and
   `evaluation/holdout.py`. Confirmed via code reading (not assumed) that raising seed count does
   NOT add power to the live promotion gate (`paired_bootstrap_delta` resamples over unique
   `tic_id`s, not seed×case items) — the real benefit is a wider, less-gameable answer key and
   reduced per-star measurement noise; `configs/funnel.yaml`'s prior comment claiming otherwise was
   also corrected. **Measured** (not scaled-estimated) throughput via `replay-candidate` against
   the current champion: 30.3 minutes wall-clock for a full stage1-3 funnel pass at 8-wide
   concurrency (1,697 evals). **Real result**: F(q=0.1) candidate 0.501 vs. baseline 0.130, paired
   bootstrap Δ=+0.370, 95% CI [0.259, 0.491], p=0.0005 — the champion's margin holds up decisively
   under the widened answer key. Archive/champion scope reset via `carry-over-archive` — **DONE**,
   confirmed by directly inspecting `evolve.db` and via `--dry-run`: the new 8-seed scope holds all
   5 top-fitness source candidates re-evaluated and admitted, no duplicates. The earlier "blocked,
   archive still empty" status (this file's prior wording) was based on stale session logs, not the
   actual DB state — see RESEARCH_LOG's 2026-08-28 (later) correction entry for the full
   reconciliation and the likely root cause (Windows modern-standby cycling) of the 3-4 silent
   local-process kills along the way. The follow-on `evolve --no-carry-over` Railway run (already
   authorized) is now unblocked. Also flagged there: the pre-existing (unrelated) lack of a
   `reference`/TLS-like archive entry in the new scope.
2. **Build a structural-diversity mechanism and re-run the plateau experiment.** The core
   unresolved question: candidate 52/166-style champion plateaus persisted across three separate
   live runs (24-star, 100-star pre-retune, 150-star) despite over-exploitation being independently
   ruled out (temperature retune) and dataset-scale roughly doubling twice. ROADMAP item 3 above
   was closed 2026-08-24 as "trigger not fired," on the reasoning that over-exploitation wasn't the
   cause — that reasoning holds, but it leaves the plateau itself unexplained, and the
   dataset-exhaustion alternative it implicitly favored has since weakened (the 150-star run
   plateaued in the same shape as the 100-star one). Literature (FunSearch, AlphaEvolve, OpenEvolve,
   ShinkaEvolve) treats this as expected without an explicit structural-diversity mechanism — none
   of them rely on temperature/dataset scale alone. Build the cheapest option first: protect the
   current champion's cluster from eviction/starvation regardless of temperature. Only reach for a
   small island model if that alone doesn't move the plateau. Run against the seed-widened config
   from item 1, not the old 2-seed setup.
3. **Stress-test F(q) against targeted (non-uniform) manipulation.** F(q)'s resistance to *uniform*
   score inflation is proven (its own quantile-threshold recalibrates), but README's Limitations
   explicitly flags that resistance to more targeted gaming "hasn't been specifically tested and
   shouldn't be assumed." Needs a deliberate adversarial-candidate exercise (hand-write or prompt
   for a candidate that inflates weak/moderate scores selectively without a matching FPR
   regression) to see whether the existing FPR-regression gate actually catches it, or whether F(q)
   itself needs hardening. Validates trust in the metric that would decide any future promotion,
   including whatever comes out of item 2.
4. **Grazing-transit difficulty tier (impact parameter b > 0.8).** ROADMAP item 8 above, unchanged
   in substance, resequenced here as this list's item 4. Untested failure mode —
   `injection/sampling.py` currently hard-restricts `b` to `[0, 0.5]` to avoid ambiguous/zero-depth
   geometry corrupting automated scoring (Milestone 2's own adversarial review); doing this
   properly needs real rework of the rejection-sampling logic, not just widening a bound. A real
   dataset-methodology gap independent of the plateau question — worth closing before the holdout
   run so the final comparison covers the difficulty regime the project actually cares about.
5. **Run `evaluate-holdout` for real.** The final, preregistered sealed-holdout comparison
   (ROADMAP item 6, built in PR #45, never executed). Deliberately last: irreversible per
   `docs/ENDPOINT.md`'s own rule (running it starts the holdout window), and only worth spending
   once items 1-4 give a champion and a scoring methodology that have actually been stress-tested,
   not just a champion that happened to survive a plateaued, narrow-seed, unverified-metric search.

**Status (corrected 2026-09-06 — this line was stale, contradicting item 1's own DONE marker
above):** item 1 (seed-widening) shipped 2026-08-27. Items 2/4 are superseded by
`docs/ROADMAP.md`'s Phase 2.4 (selection-math overhaul) and Phase 0.3 (grazing-transit injection
fix) respectively. Items 3 and 5 remain open and are NOT covered by the new roadmap — see the
notice at the top of this file.
