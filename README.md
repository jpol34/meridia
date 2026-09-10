# Meridia

Meridia is an experiment in whether an LLM-driven **generate → evaluate → analyze failures
→ modify → re-evaluate** loop can discover exoplanet transit-detection pipelines that outperform
a conventional Box Least Squares (BLS) baseline on **weak** transits in real NASA TESS
light-curve data, at a fixed false-positive rate.

## Scientific hypothesis

> Can an LLM-driven research loop discover transit-detection pipelines that outperform a
> conventional BLS baseline on weak signals at the same false-positive rate?

This is a genuine experiment. The benchmark is designed so an AI-generated detector can
legitimately lose to the baseline — scientific integrity of the comparison matters more than
making the AI look good. See the original project spec for the full design (staged funnel
benchmarking, sealed holdout evaluation, budget controls, sandboxed candidate execution, cost
accounting) — most of that is **not yet built**; see Limitations below.

## Current status: Milestones 1-4, plus a post-M4 archive-selection redesign

This repository implements the first four milestones: a `meridia demo` command proving the
scientific harness works end-to-end on real data (Milestone 1); `meridia prepare-data` (a
curated, reproducible ~150-star smoke dataset with deterministic dev/validation/holdout splits by
TIC ID) and `meridia benchmark-baseline` (BLS baseline recall-by-difficulty metrics and
throughput measurement across that dataset) (Milestone 2); `meridia evolve` — an
autonomous LLM research loop that proposes detector variants, executes them in a subprocess
sandbox, benchmarks them through a staged funnel, and selects each generation's champion
(Milestone 3); and a Streamlit/Altair evolution dashboard plus expanded SQLite schema
(runs/generations/promotion_attempts tables, `false_positive_rate` and `bootstrap_recall_ci`
metrics) and Docker packaging (Milestone 4). It does **not** yet include the full spec SQLite
entity list (datasets/stars/injections beyond the existing JSON manifest) or the ~200-500 star
"default" dataset — see Limitations below.

Since Milestone 4, `evolve`'s selection methodology was substantially redesigned and is no longer
accurately described by "Milestone 3" above:

- **Archive-driven selection** (`evolution/archive.py`, `evolution/fitness.py`): every
  stage3-passing candidate joins a behavioral-signature-clustered archive (FunSearch-style — a
  hex signature over thresholded per-star recovery, seeded with the BLS baseline), and each
  generation's population slots draw their `(parent, inspiration)` pair from cluster
  representatives by `softmax(F/T)`, before the concurrent fan-out. The primary fitness is now
  **F(q)**, threshold-matched recall at a fixed false-positive rate (`evolution/fitness.py`) —
  not the older unthresholded `recall_score`, which is still recorded for continuity/diagnostics
  but no longer drives selection. Champion promotion is decoupled from archive admission: every
  stage3-passing challenger with F above the champion's gets a paired star-level bootstrap
  p-value, Holm-corrected across the family at alpha=0.10, and the highest-F rejector is
  promoted (replacing the earlier uncorrected argmax gate).
- **A hand-written TLS-like reference detector** (`meridia benchmark-reference`) runs under
  the exact stage3 protocol and is inserted into the archive as a quarantined positive control
  (`status='reference'` — displayed on the dashboard, never sampled as a parent, never shown to
  the LLM; see `docs/ENDPOINT.md`), giving the archive a real second reference point beyond BLS.
- **`meridia replay`** re-scores every stored stage3 candidate under F(q) with zero LLM
  calls, purely from `evolve.db` — running it twice must produce byte-identical output (the
  project's determinism check). **`meridia replay-candidate`** re-runs one stored
  candidate's exact source through the funnel against a different dataset/sample size, as a
  stress test for whether its measured margin holds up.
- **Per-evaluation idempotent resume**: `evolve --resume` recovers at the level of individual
  stage3 evaluations (star/case/seed), not whole candidates — a crash or Ctrl-C loses at most the
  in-flight evaluation, never previously-completed work, and `watch` reports a `running/queued`
  breakdown for the resulting backlog.
- **Persistent per-candidate sandbox worker pools** (`sandbox/pool.py`) replaced the original
  one-shot-sandbox-per-evaluation model — one long-lived, work-stealing worker pool per candidate
  instead of a fresh subprocess per star/case/seed. Measured **6.9x** throughput improvement in a
  controlled before/after benchmark (see Current results below), with a real graceful-shutdown
  path (Ctrl-C / SIGINT kills every sandbox worker via a shared PID registry, gated against the
  pool's own self-healing respawn).
- Several concurrency-safety fixes landed alongside the above: sandbox workers are pinned
  single-threaded (BLAS/OpenMP capped to 1) and run at below-normal OS priority so a live run
  doesn't make the dev machine unusable; `EvolutionStore` self-heals a bloated/uncheckpointed
  SQLite WAL on startup (hard kills during development had no chance to checkpoint on exit);
  per-star download locking is now per-key instead of one global lock.

None of this changes the FPR-gating status noted below (still display-only, not wired into
promotion) or the dataset-scale limitation.

What `meridia demo` does:

1. Downloads and locally caches a real TESS SPOC PDCSAP light curve (default target: TIC
   261136679, Pi Mensae, Sector 1) via `lightkurve`.
2. Cleans it: drops NaNs, filters non-zero quality flags, sigma-clips outliers, normalizes to
   unit median flux.
3. Injects one synthetic transit via `batman-package`, deterministically, given
   `(time, flux, InjectionParams)` — no duplicate light curves are persisted, only the injection
   parameters (batman's transit model has no internal RNG).
4. Plots before/after injection to `output/demo/before_after_injection.png`.
5. Runs an `astropy.timeseries.BoxLeastSquares` baseline with an explicit bounded period range
   (0.5–15 days) and duration grid, to keep the demo fast (~3s wall-clock end to end on this
   machine, including the network download).
6. Classifies the top BLS candidate as exact / harmonic / not-recovered against the injected
   ground truth.
7. Runs a small injection/recovery benchmark across easy / moderate / weak / no-injection-control
   cases and prints a recall summary.
8. Prints wall-clock time, CPU time, and peak memory for the run.

## Architecture

```
src/meridia/
    data/            download.py (lightkurve wrapper + error handling), cache.py (per-file
                        JSON download cache), dataset_config.py (curated star-list YAML schema),
                        splits.py (deterministic dev/validation/holdout assignment by TIC ID),
                        dataset_manifest.py (dataset-level manifest: stars + splits + status),
                        prepare.py (prepare-data orchestration)
    preprocessing/    clean.py (NaN/quality/sigma-clip/normalize)
    injection/        inject.py (deterministic batman-based injection), sampling.py
                        (geometrically-valid deterministic per-star injection parameters)
    detectors/        base.py (TransitDetector Protocol, DetectionResult, Candidate)
                       baseline/bls.py (BLSDetector — the baseline the loop must eventually beat)
    evaluation/        recovery.py (exact/harmonic/not-recovered classification)
                        benchmark.py (single-star injection/recovery benchmark loop)
                        baseline_benchmark.py (multi-star orchestration, recall aggregation,
                        throughput measurement)
    llm/              provider.py (LLMProvider Protocol, cost estimation), anthropic_provider.py
                        (the only implementation), prompts.py (system prompt, context-building,
                        delimited hypothesis/code extraction)
    sandbox/          validate.py (Stage 0 AST static check — necessary but not sufficient),
                        worker.py (subprocess entrypoint — the actual security boundary: runtime
                        neutering of os/subprocess/socket/shutil/io before candidate execution),
                        runner.py (spawns the worker subprocess, enforces timeout + memory
                        watchdog, validates returned metadata)
    evolution/        store.py (SQLite: candidates/candidate_metrics/llm_calls), budgets.py
                        (Budgets, BudgetTracker — worst-case preflight cost check), funnel.py
                        (Stage 0-3 staged benchmarking funnel), context.py (compact LLM context
                        building), loop.py (the generation loop, champion promotion),
                        carry_over.py (re-seeds a new archive scope from an old scope's surviving
                        representatives across a manifest/funnel-config/seed change)
    vetting/          stellar_params.py (TIC catalog + nearby-star lookups; the only
                        network-touching module here, fail-open to a loud solar default),
                        fpp.py (TRICERATOPS-inspired FPP/NFPP false-positive statistic for a
                        single/few-transit candidate — pure, no folding required; standalone
                        library code, deliberately NOT wired into the evolution loop)
    utils/            timing.py (Timer / RunStats — wall/CPU/peak-memory)
    serve/            app.py (FastAPI REST + WebSocket API over the live evolve.db), queries.py
                        (read-only SQLite queries, isolated from EvolutionStore's writer
                        connection), tailer.py (turns new state_events/evaluation_events rows
                        into the WS message contract), light_curve.py (on-demand light-curve
                        fetch for the viewer's click-to-inspect panel), static/particles.html
                        (live Three.js particle viewer — see "Live particle viewer" below)
    cli/              main.py (typer CLI: `demo`, `prepare-data`, `benchmark-baseline`, `evolve`,
                        `benchmark-reference`, `evaluate-holdout`, `replay-candidate`, `replay`,
                        `carry-over-archive`, `analyze-run`, `watch`, `serve`, `dashboard`)
configs/
    smoke_dataset.yaml (curated ~150-star smoke dataset), budgets.yaml, funnel.yaml,
    llm_pricing.yaml (approximate, user-verify pricing for budget estimation)
```

`TransitDetector` is a `Protocol` (`detect(time, flux, flux_err) -> DetectionResult`) so that
later milestones' LLM-generated detectors and staged-funnel evaluator can call any conforming
detector identically to `BLSDetector`, without changing this interface.

The `src/` package layout is used instead of the original spec's flat layout — functionally
equivalent, safer for packaging.

## Setup

Requires Python 3.12+ (developed and tested on Python 3.13, Windows).

```powershell
py -m venv .venv
.\.venv\Scripts\pip install -e ".[dev]"
```

### Windows / `batman-package` note

`batman-package`'s C extension needs `distutils`, which was removed from the Python standard
library in 3.12+. `setuptools` (a project dependency) provides a compatibility shim that
transparently restores `import distutils` at interpreter startup, so a normal
`pip install -e ".[dev]"` is sufficient — no separate compiler setup needed on Windows with a
recent PyPI wheel of `batman-package`.

## Environment variables

`ANTHROPIC_API_KEY` is required for `meridia evolve` (Milestone 3) — it makes real, billed
calls to the Anthropic API. The CLI loads a `.env` file in the repo root at startup (via
`python-dotenv`) if present, so the simplest setup is a local `.env` with a single line:

```
ANTHROPIC_API_KEY=sk-ant-...
```

`.env` is gitignored — never commit it. `demo`, `prepare-data`, and `benchmark-baseline` don't
need it.

## CLI commands

```powershell
meridia demo [--tic-id TEXT] [--sector INT] [--cache-dir PATH] [--output-dir PATH] [--seed INT]

meridia prepare-data [--dataset-config PATH] [--cache-dir PATH] [--output-manifest PATH]
    [--seed INT] [--dev-ratio FLOAT] [--validation-ratio FLOAT] [--holdout-ratio FLOAT]

meridia benchmark-baseline [--dataset-manifest PATH] [--cache-dir PATH] [--output-dir PATH]
    [--split dev|validation|holdout ...] [--allow-holdout] [--seed INT]

meridia evolve [--generations INT] [--population INT] [--dataset-manifest PATH]
    [--cache-dir PATH] [--model TEXT] [--budgets-config PATH] [--funnel-config PATH]
    [--pricing-config PATH] [--seed INT] [--output-dir PATH] [--fresh-start] [--resume]
    [--no-carry-over]

meridia evaluate-holdout [--dataset-manifest PATH] [--cache-dir PATH] [--funnel-config PATH]
    [--selection-config PATH] [--budgets-config PATH] [--seed INT] [--workers INT]
    [--include-secondary-bls / --exclude-secondary-bls] [--allow-holdout]

meridia carry-over-archive [--from-run-id TEXT | --from-scope-key TEXT] [--dataset-manifest PATH]
    [--cache-dir PATH] [--funnel-config PATH] [--selection-config PATH] [--budgets-config PATH]
    [--seed INT] [--workers INT] [--top-k INT] [--dry-run] [--max-wall-seconds FLOAT]

meridia benchmark-reference [--dataset-manifest PATH] [--cache-dir PATH] [--funnel-config PATH]
    [--selection-config PATH] [--detector baseline|tls|tls-like] [--seed INT] [--workers INT]

meridia replay [--cache-dir PATH] [--q FLOAT]

meridia replay-candidate CANDIDATE_ID [--dataset-manifest PATH] [--cache-dir PATH]
    [--funnel-config PATH] [--selection-config PATH] [--budgets-config PATH] [--seed INT]
    [--workers INT] [--result-json PATH]

meridia reliability-check [--dataset-manifest PATH] [--cache-dir PATH] [--funnel-config PATH]
    [--selection-config PATH] [--budgets-config PATH] [--scope-key TEXT] [--seed INT]

meridia real-planet-recall [--real-planet-set PATH] [--dataset-manifest PATH] [--cache-dir PATH]
    [--funnel-config PATH] [--selection-config PATH] [--scope-key TEXT] [--seed INT]
    [--allow-sealed]

meridia tls-correlation-check [--dataset-manifest PATH] [--cache-dir PATH] [--funnel-config PATH]
    [--selection-config PATH] [--seed INT] [--workers INT] [--force-recompute]

meridia quality-gap-check [--dataset-manifest PATH] [--cache-dir PATH]

meridia gap-recall-impact [--dataset-manifest PATH] [--cache-dir PATH] [--base-seed INT]
    [--funnel-config PATH] [--detector baseline|tls|tls-like] [--min-fraction-to-exclude FLOAT]
    [--q FLOAT]

meridia benchmark-n-mix [--dataset-manifest PATH] [--cache-dir PATH] [--base-seed INT]
    [--funnel-config PATH] [--detector baseline|tls|tls-like] [--q FLOAT]

meridia analyze-run --run-id TEXT [--cache-dir PATH]

meridia watch --run-id TEXT [--cache-dir PATH]

meridia serve [--cache-dir PATH] [--host TEXT] [--port INT] [--poll-interval-ms INT]

meridia dashboard [--cache-dir PATH]
```

`benchmark-baseline` refuses to include the `holdout` split unless `--allow-holdout` is passed —
this is the spec's "prevent leakage in code, not merely by convention" requirement. `evolve` goes
further: the holdout split is structurally unreachable from its staged funnel — no parameter
anywhere in the `evolve` code path accepts or can express `SplitName.HOLDOUT`, so there's no flag
to guard because there's no way to ask for it in the first place. `evaluate-holdout` (built, see
`docs/ENDPOINT.md` for the preregistered procedure) is the one place holdout IS reachable, gated
behind its own `--allow-holdout` safety flag — it selects the archive's best entrant, evaluates it
and the real TLS reference on identical sealed-holdout items, and reports the paired-bootstrap
primary decision plus (by default, since the 2026-09-09 amendment) a non-primary entrant-vs-BLS
contextual comparison. Not yet run for real as of this writing.

The archive is scoped by `manifest_hash:funnel_config_hash:seed` (see `evolution/archive.py`'s
module docstring) — changing the star manifest, funnel config, or seed starts a fresh, disjoint
archive scope with no history, since a behavioral signature is only valid for the item universe it
was scored against. `evolve` now auto-detects this (its own scope has zero active archive entries
yet, and it isn't a `--resume`/`--fresh-start`/`--no-carry-over` invocation) and automatically
carries forward the most recent other-scope run's surviving archive representatives, re-evaluating
each one against the new universe rather than discarding evolutionary progress — see
`evolution/carry_over.py` and RESEARCH_LOG.md's 2026-08-25 entry. `carry-over-archive` is the
manual/standalone equivalent (useful for a compute-free `--dry-run` preview, or for repairing an
already-warm scope the auto-trigger won't touch).

Command names are flat (`prepare-data`, `benchmark-baseline`, `evolve`), not the spec's
illustrative nested `benchmark baseline` — Typer collapses a Typer sub-app with exactly one
registered command the same way it collapses the top-level app when only `demo` existed, which
would break the spec's literal two-word invocation; the spec explicitly allows syntax to differ
from its examples.

## Live particle viewer

`meridia serve` starts a small read-only FastAPI server directly over the live `evolve.db`
(no separate copy/sync step — see `serve/queries.py`'s docstring for why it opens its own
`?mode=ro` connection rather than sharing `EvolutionStore`'s writer). It exists to give a browser
real-time visibility into an `evolve` run *while it's still running*, instead of only after the
fact via the CLI logs or the Streamlit dashboard's periodic polling.

Two independent frontends are served as static files off the same API:

- `/particles.html` — a live Three.js particle visualization of the search process itself. One
  particle per real detector evaluation (one star/case/seed/stage); a particle's color and jitter
  are driven by that evaluation's actual detector confidence score; generation number sets depth,
  so successive generations visibly layer forward; a candidate being promoted or rejected flashes
  all of that candidate's particles. Clicking a particle opens a side panel with the real TESS
  light curve for that star (fetched on demand via `GET /stars/{tic_id}/light_curve`, not
  streamed) and, for injected (non-control) cases, an animation of the actual injected orbital
  geometry (`inclination_deg`/`a_rs`/period), reusing the same circular-orbit projection math as
  Shimryn's server-side `build_transit_scene` — reimplemented independently in client-side JS,
  since there's no code-sharing path between this repo's Python and a browser.
- A DOM/CSS candidate-lifecycle funnel view (planned, not yet built — tracked separately).

This is explicitly a PoC: mechanism-correctness over polish, `evolve.db`-only (no auth, meant for
local/dev use), and no automated browser test harness — verified by real, manual smoke testing
(start a real `evolve` run, run `meridia serve`, open the page, watch it update live) rather
than only unit tests.

**A full rewrite of `/particles.html` is in progress** on the `particle-viewer-rewrite` branch
(not merged) — a Vite + React + react-three-fiber app in a new top-level `web/` directory, whose
build output replaces this static file. The centerpiece: candidate positions come from real
lineage/genealogy (`parent_id`/`inspiration_ids`) instead of an arbitrary hash, so the actual
evolutionary search process — branching, converging, improving across generations — becomes
visually legible. See that branch's `HANDOFF.md` for current progress.

## Benchmark methodology

**Milestone 1** (`demo`): a single real TESS light curve (Pi Mensae, Sector 1) has one synthetic
transit injected at four difficulty levels (Rp/Rs = 0.12 / 0.06 / 0.025, plus a no-injection
control), and the BLS baseline is run on each — a smoke-test-scale demonstration only.

**Milestone 2** (`prepare-data` + `benchmark-baseline`): a curated, reproducible ~24-star smoke
dataset (`configs/smoke_dataset.yaml`) is downloaded/cached and split by TIC ID into
dev/validation/holdout using a deterministic `sha256(seed:tic_id)` hash (independent of dataset
order/size, so splits stay stable as a larger "default" dataset is added later). Each star gets a
geometrically-valid, deterministically-sampled synthetic transit (`injection/sampling.py`: period
bounded well inside the BLS search grid and below the single-sector baseline, impact parameter
sampled non-grazing, inclination derived from it, duration checked against the BLS duration grid
with rejection-resampling if out of range) at the same four difficulty levels as `demo`, run
through the BLS baseline, and aggregated into a recall-by-difficulty-case table plus per-star and
aggregate throughput (evaluations/hour). Still a smoke-scale benchmark (17 stars in dev+validation
by default) — the ~200-500 star "default" dataset and full FPR-controlled/bootstrap-CI metrics are
future milestones.

**Milestone 3** (`evolve`): generation 0's champion is either a resumed prior invocation's
promoted candidate, or the BLS baseline (benchmarked via `run_baseline_benchmark`, cached across
invocations sharing `--cache-dir` when the manifest/seed/funnel-config are unchanged) if nothing
resumable exists — see "Champion persistence and baseline caching" below. Each generation, the LLM proposes
`--population` detector variants (one combined hypothesis+code call each, with one bounded repair
retry on malformed output) given a compact context (current champion's source + recall-by-case,
its single weakest case, up to 5 recent candidates' outcomes, remaining budget) — never the full
benchmark CSV or raw light curves. Each candidate runs through a staged funnel sized to the smoke
dataset: Stage 0 AST static validation → Stage 1 smoke test (3 dev stars, any crash rejects) →
Stage 2 development benchmark (all dev stars; must reach `dev_promotion_fraction` × the
champion's dev `recall_score` to advance) → Stage 3 validation benchmark (all validation stars).
`recall_score = mean(weak_recall, moderate_recall)` — the spec's stated primary objective. A
generation's best Stage-3 survivor becomes champion only on a statistically significant F(q)
improvement over the incumbent, per the paired bootstrap gate described below — not just any
positive delta (see Limitations). Holdout is never touched by any of this. All candidates run out-of-process in
`sandbox/worker.py` (see Limitations and Sandbox security below), with a per-star timeout
(`funnel.per_star_timeout_seconds`) and a per-candidate cumulative runtime cap
(`budgets.max_candidate_runtime_seconds`, enforced as a running total across every star/case a
candidate touches, not a per-call limit).

### Sandbox security model

Candidate code is untrusted. Two independent layers, not one:

1. **Stage 0 AST static check** (`sandbox/validate.py`) — import allowlist (numpy/scipy/pandas/
   astropy/sklearn/math/itertools/collections/functools/dataclasses/typing/time/
   meridia.detectors.base only) plus rejection of `os`/`sys`/`subprocess`/`socket`/`shutil`/
   etc. and calls to `open`/`eval`/`exec`/`compile`/`__import__`/dunder-`getattr`. **This alone is
   not sufficient** — an allowed import can expose `os`/`subprocess` as a plain attribute of its
   own internals (e.g. reaching the real `os` module via `sys.modules["os"]` or a library's
   internal attribute chain), which is neither an `Import` node nor a dunder-`getattr` call.
2. **Runtime neutering inside the worker subprocess** (`sandbox/worker.py`), applied before any
   candidate code executes: the real `os.system`/`popen`/`remove`/`rename`,
   `subprocess.Popen`/`run`/`call`/`check_output`, `socket.socket`, and
   `shutil.rmtree`/`copy*`/`move` are monkeypatched to raise `SandboxViolation`
   unconditionally — so however candidate code reaches one of those module objects, the function
   it calls is already disabled. `os.open`/`io.open`/`builtins.open` are **write-blocked, not
   read-blocked**: opening a file in a write/append/create/truncate mode raises
   `SandboxViolation`, but a plain read succeeds. This is a deliberate, disclosed relaxation from
   an earlier fully-blocking version — blocking all file access broke real library-internal
   behavior (e.g. scikit-learn's `.fit()` reads its own installed package's `entry_points.txt` on
   every call), and unconditionally blocking reads means *any* library doing similar internal
   metadata/config/cache access breaks the same way, discovered one live-run failure at a time.
   See Limitations for the residual risk this accepts.

The worker process also runs with a minimal explicit environment (no inherited
`ANTHROPIC_API_KEY` or other secrets), a throwaway `cwd`, a hard subprocess timeout, and a
`psutil` memory watchdog. `DetectionResult.metadata` is validated on the way out (primitives
only, <2KB) so even a successful read has nowhere high-bandwidth to smuggle data through. See
Limitations for what's still not covered (network egress, arbitrary file reads, C-level file APIs
that bypass `io.open` entirely).

## Resource / budget controls

`configs/budgets.yaml`: `max_external_spend_usd` (default 25), `max_storage_gb` (10),
`max_candidate_runtime_seconds` (300, cumulative per candidate), `max_generation_runtime_minutes`
(60), `max_llm_calls_per_generation` (10), `llm_max_output_tokens` (8000 — raised from an initial
4000 after a live run found that too tight for a full hypothesis + detector module, an explicit
cap on every Anthropic request). `BudgetTracker` checks a **worst-case preflight bound** before every LLM call
— `already_spent + estimate_cost_usd(model, len(prompt)//4, max_output_tokens)` — not just
already-accumulated spend, since a single call's true cost isn't known until it completes and
nothing else bounds response length. Exceeding any budget stops the run safely (finishes
persisting the current generation's completed work, doesn't start a new LLM call), reports why,
and requires raising the value in `budgets.yaml` to continue. `configs/llm_pricing.yaml` holds
approximate per-model pricing for the cost estimate — verify against current published Anthropic
pricing; it's not used for actual billing.

`max_llm_calls_per_generation` is scoped **per `evolve` invocation**, not per DB file — the
SQLite store is intentionally shared/persistent across separate invocations that reuse the same
`--cache-dir` (duplicate-candidate detection and lineage want that continuity), but each
invocation gets its own `run_id` so its generation-1 call count doesn't inherit an unrelated
prior invocation's already-spent budget. `max_external_spend_usd`, by contrast, is a genuine
lifetime-cumulative ceiling across the whole DB file, by design.

### Champion persistence and baseline caching

Extending the same philosophy: **champion state and the BLS baseline benchmark result both
persist and resume across invocations sharing `--cache-dir` by default.** A fresh `evolve`
invocation no longer always starts generation 0 at the raw BLS baseline — if an earlier
invocation already promoted a candidate under the identical dataset manifest, seed, and
funnel/baseline-detector config, that candidate is resumed as generation 0's champion instead,
and the BLS baseline benchmark (a deterministic multi-minute computation) is served from a cache
rather than recomputed. Both are scoped by content hashes (`manifest_hash`, `funnel_config_hash`
— covering `configs/funnel.yaml` plus `BLSDetector`'s own constructor defaults), not just
`dataset_name`, so switching `--dataset-manifest`, `--seed`, or the funnel config never wrongly
inherits an unrelated invocation's state. Pass **`--fresh-start`** to opt out and force the old
always-fresh behavior. A `evolve.db` from before this feature has `NULL` hashes on its old `runs`
rows, so it's correctly invisible to resume/cache lookups rather than wrongly matched — the first
invocation against such a file simply starts fresh, as before.

**`--resume` is a separate, explicit mechanism from the above** — it targets continuing one
specific crashed/interrupted run rather than seeding generation 0 from a completed prior one.
`evolve --resume` looks up the most recent run in scope (same `manifest_hash`/seed/
`funnel_config_hash`) that never finished (`runs.finished_at IS NULL`), reuses that run's
`run_id`, and continues its generation counter from where it stopped, instead of starting a new
`run_id` at generation 0. It's mutually exclusive with `--fresh-start`, and raises an error rather
than silently falling back to a fresh run if there's no matching unfinished run in scope (e.g. the
most recent run in scope already completed, or there is none). A per-run advisory lock file
(`<cache_dir>/run_<run_id>.lock`) prevents two invocations from racing the same `run_id`.

**Resume is idempotent at the per-evaluation level, not just per-generation.** A crash
mid-generation used to strand `status='pending'` candidates permanently — the next `--resume`
ignored them and generated a brand-new population, discarding whatever sandbox work/LLM cost had
already been sunk. `--resume` now discovers those orphaned candidates first and finishes them
(reusing every already-recorded `evaluation_events` row, skipping the sandbox only for genuinely
missing work items) before topping up the population with fresh LLM-generated candidates — no cap
on how many orphans get finished, only new candidates are capped at the population shortfall. See
`RESEARCH_LOG.md`'s 2026-08-23 entry for the full mechanism (dedup index on `evaluation_events`,
`candidates.slot` to avoid archive-sampling collisions, cumulative runtime-budget accounting across
crash/resume cycles).

### Within-generation concurrency

The `population` candidates in a generation run concurrently (up to `max_concurrent_candidates`,
default 3 — lowered from 4 to keep the peak sandboxed-subprocess count at 6 instead of 8, easier to
work alongside on a dev machine; raise it back if CPU headroom isn't a concern), via a
`ThreadPoolExecutor` — they're independent of each other within a generation
(each proposed against the same fixed champion, only compared against siblings after all finish).
Generations themselves stay strictly sequential — generation N+1's prompt depends on generation
N's actual promotion decision, so there's no equivalent parallelism there.

This required two real thread-safety fixes, not just wrapping the existing loop in an executor:
`EvolutionStore` (`evolution/store.py`) is opened with `check_same_thread=False` and WAL mode,
with every method holding an internal lock for its full read-modify-write, since sqlite3
connections aren't safe for concurrent use across threads by default. `BudgetTracker`
(`evolution/budgets.py`) reserves a call's worst-case cost/call-count under a lock the moment
`check_before_llm_call` passes, released once the real cost is committed via
`store.insert_llm_call` — without this, several concurrent candidates could all pass the same
stale "not over budget yet" check before any of their cost was actually recorded, overshooting
the budget by up to `max_concurrent_candidates` calls' worth instead of one. The release must
happen *before* the commit, not after — committing first leaves a window where the same call is
simultaneously reserved and committed, double-counting it and causing spurious rejections for
other in-flight candidates (caught by a concurrency test that had this order backwards during
development, not by a live run).

### Duplicate-candidate detection

`summarize_recent_candidates` only shows the LLM the last 5 candidates' outcomes, so nothing
stops it proposing an exact repeat of something tried many generations earlier. With
`skip_duplicate_candidates: true` (default, `configs/budgets.yaml`), a candidate whose source
exactly matches (after whitespace-stripping) an already-tried candidate's is skipped before the
expensive, minutes-long funnel run — persisted with status `skipped_duplicate` for lineage, but
never scored. The seen-source set is seeded from the store at the start of a run, so it also
catches a repeat against an earlier `evolve` run sharing the same DB file, not just candidates
from the current process. Deliberately exact-match only, not fuzzy/AST similarity — a looser
threshold needs its own tuning and risks skipping genuinely different candidates that happen to
look similar, which is worse than occasionally missing a near-duplicate. Set the dial to `false`
to disable, e.g. when deliberately testing how repetitive the LLM's proposals are.

### Funnel wall-clock reduction

A candidate that reaches stage3 does roughly (3 stage1 + ~20 stage2 dev + ~14 stage3 validation)
stars × 4 difficulty cases ≈ 150 sandboxed subprocess evaluations, each paying its own Python
startup + numpy/scipy/astropy/sklearn import cost — the dominant wall-clock cost of `evolve`.
Three dials cut this without changing `recall_score`'s definition or the promotion logic:

- **`skip_control_before_stage3`** (`configs/funnel.yaml`, default `true`): the no-injection
  `control` case is diagnostic-only (an FPR signal, never read by `recall_score_from_recall_by_case`)
  and is skipped at stage1/stage2. `easy` is deliberately kept at every stage even though it's also
  excluded from `recall_score` — it feeds `evolution/context.py`'s `monotonicity_warning`, which has
  already caught a real candidate bug, and most candidates never reach stage3, so disabling it early
  would silently remove that bug-catcher for the majority of every run. Stage3 always runs the full
  4-case battery. Its thresholded recall (`fitness.py::DISPLAY_CASES`) is now also archived
  (`archive.recall_easy`) and shown in the LLM prompt's per-case breakdown alongside weak/moderate
  (2026-08-25) — previously it only ever reached a deploy-log line and the monotonicity warning,
  never the model itself, so a real "recall gets worse on easier signals" pattern was invisible to
  the LLM even though the number was already being computed every generation. Still excluded from
  `recall_score`/the archive signature/selection — display-only, same as before.
- **In-process star-data cache** (`_PreparedStarCache` in `evolution/funnel.py`): `clean_light_curve`
  and `sample_base_params` are pure functions of `(tic_id, resolved_sector, seed)` with a fixed seed
  per run, but previously reran from scratch for every star, every candidate, every generation —
  and stage1's stars are a strict prefix of stage2's, so even one candidate's own run repeated the
  work. Now cached once per `run_evolution()` call, shared across every candidate/generation in that
  run. Deliberately in-process-only, not persisted to disk or shared across separate `evolve`
  invocations (unlike the SQLite store, which intentionally is shared, for dedup/lineage) — and
  implemented inline in `funnel.py` rather than a separate module, so it keeps calling
  `download_light_curve`/`clean_light_curve`/`sample_base_params` through the same names the test
  suite already exercises. Raw FITS downloads were already disk-cached separately
  (`data/cache.py`'s `CacheManifest`) — this only saves the CPU-bound cleaning/sampling on top of
  that, so it's the smallest win of the three. A live run found the download step itself can hang
  indefinitely (a MAST call with no caller-side bound); `get_or_prepare` now wraps the whole
  download/clean/sample sequence in a 60s timeout so a single stuck star can no longer permanently
  occupy one of the run's worker threads — see `RESEARCH_LOG.md`'s 2026-08-23 entry.
- **`max_concurrent_evaluations_per_candidate`** (`configs/budgets.yaml`, default `2`): star/case
  evaluations within one candidate's funnel run are fully independent (own tempdir, own subprocess)
  and now dispatch in batches of this size via a thread pool instead of strictly one at a time —
  multiplies against `max_concurrent_candidates` for the real OS-process ceiling (default 3×2=6).
  Two named, bounded precision costs from batching, not bugs: the runtime-budget check happens
  *between* batches, so overshoot can reach `(batch_size - 1) × per_star_timeout_seconds` instead of
  one eval's worth; and stage1's "reject on first crash" fast-path can run up to `batch_size - 1`
  extra evaluations before a crash is observed. Both bounded by the same small batch size and
  explicitly accepted, not silent.

### Statistical resolution of the promotion decision

The live promotion gate is `evolution/statistics.py::paired_bootstrap_delta` — a paired
star-level bootstrap (resampling over unique `tic_id`s, not seed×case items) with Holm correction
across the champion-vs-candidate family, computed over the F(q) matched-FPR fitness
(`evolution/fitness.py`). Its statistical power is bounded by the number of *validation stars*
(currently 46, of ~150 total: 73 dev / 46 validation / 31 holdout — see `docs/ROADMAP.md` item 7),
not by injection-seed count: resampling more items per star (more seeds) reduces per-star
measurement noise going into the bootstrap, but does not add resampling power the way more stars
would. `min_champion_margin` (`configs/funnel.yaml`) and `context.py::paired_significance_test`
(the item-level McNemar's-test gate this bootstrap procedure superseded) are both dead code, unread
by any `src/` gate — kept in the repo as historical record, not as active thresholds.

- **`stage3_injection_seeds`** (`configs/funnel.yaml`, currently `8`): stage3 (the validation pass
  that drives promotion) evaluates each star/case against this many distinct injection
  realizations — seeds `[seed, seed+1000, ..., seed+1000*(k-1)]`, derived deterministically from
  the CLI `--seed`, via `sample_base_params(tic_id, time, seed)` (`injection/sampling.py`), which
  genuinely varies period/impact-parameter/geometry per seed, not just noise. Stage1/stage2 stay
  single-seed — full rigor only where the promotion number actually comes from, same reasoning as
  `skip_control_before_stage3`. Raised from 4 to 8 on 2026-08-27 to widen the answer key and match
  `HOLDOUT_INJECTION_SEEDS` (`evaluation/holdout.py`), narrowing (not eliminating) the
  search-vs-holdout protocol gap — `stage3_control_seeds` and `q` still differ between the two.
  **Honesty note:** every generation and candidate in one `evolve` invocation still sees the same
  fixed set of injection realizations, not a true distribution — widening the seed count reduces,
  but doesn't eliminate, this fixed-answer-key risk.

**Dataset expansion** (done): the smoke dataset grew from 50 to 100 stars, then 100 to 150 (50 new
TIC IDs queried live from the NASA Exoplanet Archive TAP API each time, deduplicated against the
existing set, earliest-discovered-first), taking the validation split to its current 46 stars.
Split assignment is a pure hash of `(seed, tic_id)`, so existing stars keep their exact prior
dev/validation/holdout split when new stars are added.

## Current results

**Milestone 1** — a single `meridia demo` run against Pi Mensae Sector 1 (18,264 cadences,
injected period 3.5 d, Rp/Rs sweep 0.12/0.06/0.025): BLS baseline recovered the injected period
**exactly** at all three injected difficulty levels, with no spuriously strong candidate on the
no-injection control. Total wall-clock: ~3.4s (including the real MAST download); CPU: ~2.9s; peak
memory: ~244MB.

**Milestone 2** — `meridia prepare-data` against the real 24-star smoke dataset: **24/24
stars downloaded successfully**, no failures, split 9 dev / 8 validation / 7 holdout.
`meridia benchmark-baseline` (dev+validation, 17 stars, 68 injection/recovery evaluations):

| Case | n | Recall (exact+harmonic) | Exact-only |
|------|---|--------------------------|------------|
| easy (Rp/Rs=0.12) | 17 | 94.1% | 88.2% |
| moderate (Rp/Rs=0.06) | 17 | 64.7% | 58.8% |
| weak (Rp/Rs=0.025) | 17 | 17.6% | 17.6% |

Unlike Milestone 1's single bright, high-cadence star (where even the weak case was trivially
recovered), this multi-star benchmark shows a genuinely difficulty-dependent recall curve — the
kind of signal the eventual evolution loop needs a real chance to improve on. Throughput: **~1331
evaluations/hour end-to-end** (including per-star MAST search + cleaning overhead), **~6383
evaluations/hour detector-only** (pure BLS compute). Total wall-clock: ~184s; CPU: ~45s; peak
memory: ~253MB.

**Milestone 3** — `meridia evolve --generations 3 --population 3` against the real smoke
dataset, using `claude-sonnet-5`: baseline (generation 0) validation `recall_score` (mean of
weak+moderate recall over 8 validation stars) = **0.500**. Of 9 candidate slots across 3
generations: 1 reached full validation (Stage 3), 2 crashed at the Stage 1 smoke test, 1 was
rejected at Stage 0, and 5 failed to parse (`llm_invalid_output`) — mostly caused by two bugs
found and fixed *during* this same live run (see below and `RESEARCH_LOG.md`), not by candidate
quality. The one candidate that reached validation scored 0.4375 (easy 100%, moderate 75%, weak
12.5%) — below baseline — and was correctly not promoted. **The BLS baseline was never beaten in
this run.** Cost: **$1.14 total, 18 LLM calls**, well under the $25 budget. Given how many slots
were lost to the two bugs below rather than genuine algorithmic attempts, this run is honestly an
underpowered sample (effectively 1 real attempt) — a real read on the core hypothesis needs a
larger run now that both are fixed, not a re-interpretation of this one.

Two real bugs were caught live and fixed in the same session, both documented in
`RESEARCH_LOG.md`'s Milestone 3 entry: the sandbox's import allowlist was missing the `time`
module (rejecting every candidate that measured its own runtime, as the contract requires — fixed
and the run restarted clean), and `llm_max_output_tokens=4000` was too tight for a full detector
module + hypothesis (causing an entire generation to fail parsing — raised to 8000 for future
runs). A third, non-security false positive (`.__class__` access) was also found and fixed.

See `RESEARCH_LOG.md` for the full entries and any anomalies observed.

**Post-M4, archive-driven selection** — the Milestone 3 numbers above predate the archive
redesign and the two real bugs it shipped with; they're superseded, not current evidence. The
most recent full live run (`evolve --resume`, run `7341a59e758b4522878fcc80cf9b0a9d`, 9
generations cumulative, persistent-worker-pool code) held one champion — **candidate 52**
(legacy `recall_score`=0.546) — from generation 4 through generation 9, with no challenger's F(q)
clearing the Holm-corrected significance bar (closest: candidate 94, +0.0139 over the champion,
p=0.255 — not promoted). 20 new candidates were evaluated across generations 5-9 with zero
crashes, each joining the archive as its own behavioral cluster (archive grew from 13 to 29
clusters). Total cost for the full 9-generation run: **$21.23, 170 LLM calls** (well under the
$25 budget). This is a real, clean end-to-end run of the current architecture, but a long
single-champion plateau on a 24-star smoke dataset is itself inconclusive — see "Next
experiments" below for the open question it raises (archive/selection under-exploring vs. the
dataset being exhausted of easy wins).

A controlled before/after **throughput benchmark** (`scripts/benchmark_eval_throughput.py`,
network-free/LLM-free, fixed `cheap` candidate source, identical params on both sides) isolated
the persistent-worker-pool change's effect: pre-pool commit `f9da060` vs. current master, same
smoke dataset — **7.88 → 54.24 evals/sec (6.9x)**, wall time 342.6s → 49.8s, zero crashes/
timeouts either side, recall-by-case byte-identical between the two runs (confirming the change
moved timing only, never correctness).

**Post-retune pilot (archive redesign, F(q) fitness)** — `evolve --generations 8 --population 4
--resume`, run `2653328920604e3da8bb597c86363a0c`, 100-star dataset: confirmed the temperature
retune fixed over-exploitation (`top2_parent_share` 41.7% → 21.9%, clear of the 40% flag), but the
champion plateau itself persisted — 0 promotions across all 8 generations. This separated two
previously-conflated problems (see `docs/ROADMAP.md` for the full writeup): over-exploitation is
now closed as a cause; the plateau's real driver is still open.

**First run on the expanded 150-star dataset** — `evolve --generations 8 --population 4`, run
`e16f168e5f5940d38a4d015b77df9e61`: **1 promotion** (generation 1, candidate 166, F(q)
0.128→0.318 — a genuine detrend + normalized-SDE-score + harmonic-aware-peak-selection
improvement), champion held unchanged through generations 2-8. The same candidate lineage (172 and
its descendants) hit the FPR-regression gate 8 times across the run — a real, root-caused waste
pattern (archived-but-gated candidates kept getting resampled as parents/inspiration, re-deriving
the same score-inflation trick) fixed after this run finished; see "FPR gating" under Limitations
below. Total cost: $6.22, 32 LLM calls, `stop_reason=completed all generations`.

## Limitations

- No dataset-scale download/caching beyond the current ~150-star smoke dataset yet (expanded
  100→150 on 2026-08-24, DEV/VALIDATION only — HOLDOUT stays sealed at 31 stars); the ~200-500
  star "default" dataset is unpopulated (schema already supports it with zero code changes).
- **FPR gating (2026-08-24, PR #43 + #48): a challenger whose legacy FPR (`context.py::
  false_positive_rate`) regresses more than `fpr_regression_tolerance` (default 0.05) beyond the
  champion's is blocked from becoming champion.** This closed the "trigger-happy gaming" gap
  described below for promotion specifically. A related gap remained and was also fixed: a gated
  candidate was still archived as a normal, fully sampleable representative (archive insertion ran
  before the gate), so it kept getting resampled as a parent/inspiration and re-deriving the same
  already-blocked trick — confirmed live (one lineage hit the gate 8 times in one run). Fixed by
  tagging gated archive entries and surfacing the gate outcome directly in the prompt when such an
  entry is sampled, while deliberately keeping it fully sampleable (FPR is a separate axis from
  F(q); excluding it risks losing a genuinely good structural idea along with the bad scoring
  choice) — see `RESEARCH_LOG.md`'s 2026-08-24 entries for the full root-cause and design tradeoff.
- Holdout-leakage prevention: `benchmark-baseline` has a CLI-level gate (`--allow-holdout`);
  `evolve`'s staged funnel goes further and has no code path that can express the holdout split at
  all. Neither is full code-level enforcement across *every* future command that might read the
  dataset manifest — a future `evaluate-holdout` command is exactly the place holdout should be
  reachable, everything else should keep excluding it by construction, not convention.
- No full spec SQLite entity list (`evolve`'s DB is deliberately scoped to candidate lineage/
  metrics/LLM-call cost plus the Milestone 4 runs/generations/promotion_attempts tables —
  dataset/star/injection state stays in the existing JSON manifest+cache).
- **"Better than BLS" no longer means an ungated recall-only claim (see FPR gating above).**
  Promotion is driven by F(q) — recall at a threshold self-calibrated against each candidate's OWN
  control-score distribution at a target false-positive quantile (`evolution/fitness.py`) — which
  is structurally harder to game via raw trigger-happiness than the old unthresholded
  `recall_score` ever was, since a uniform inflation of all scores (signal and noise alike) shifts
  the candidate's own quantile threshold along with it. The separate legacy FPR-regression gate is
  a second, independent check using a different definition (recovery-floor relative, not
  quantile-based) — it's what actually caught candidate 172's un-trials-corrected scoring change
  live (2026-08-24), not F(q) gaming per se; F(q)'s own resistance to more targeted (non-uniform)
  manipulation hasn't been specifically tested and shouldn't be assumed. Runtime is a hard
  pass/fail gate (`per_star_timeout_seconds`, `max_candidate_runtime_seconds`), not a graded
  dimension either — a 2-second and a 590-second candidate score identically as long as both
  finish.
- Sandbox security is subprocess-based, not container-based (per the spec's explicit Windows
  fallback allowance). What it does NOT cover: (1) no code-level network-egress blocking — a
  candidate could still make outbound network calls if it found an allowed-library code path that
  does so, since only `socket.socket` itself is patched, not every possible network entry point;
  (2) any C-level file API that bypasses Python's `io.open`/`os.open` entirely (e.g. a compiled
  extension doing its own low-level `fopen`) would not be caught by the runtime neutering — this
  is a real residual gap, disclosed rather than silently accepted; (3) the AST static check
  (Stage 0) is necessary-but-not-sufficient by design — it exists to reject obviously bad code
  cheaply, not as the actual security boundary (that's the worker's runtime neutering).
- Candidate stdout/stderr is captured (bounded at 4KB each, permissively UTF-8 decoded) so crash
  diagnostics aren't discarded — but this is the same disclosed channel as `DetectionResult.
  metadata` above: a candidate with file-read access could attempt to `print()` file contents
  instead of stuffing them into `metadata`, bounded to the same order of magnitude of leaked bytes
  per invocation. Only the *failing* invocation's output is ever persisted past the single sandbox
  call (see `evolution/funnel.py::StageOutcome`) — the vast majority of invocations' stdout is
  captured, capped, and discarded once evaluated, never touching disk.
- Champion promotion has real statistical guardrails now (multi-seed stage3 validation + a paired
  bootstrap significance gate — see "Statistical resolution of the promotion decision" above) but
  is still not genuine generalization evidence: every candidate in one `evolve` invocation is judged
  against the same fixed set of injection seeds (`stage3_injection_seeds`, currently 8), not a true
  random distribution of scenarios. Treat any "the champion beat baseline" result as a hypothesis a
  larger/differently-seeded run could still overturn, not a settled finding.
- Up to `1 + llm_max_repair_attempts` LLM calls per candidate (default 2 repair attempts,
  `configs/budgets.yaml`), bounded, no further retries. Originally just unparseable-output repair;
  since 2026-08-24 the same repair budget also covers a candidate whose code parsed fine but failed
  the static safety check (`sandbox/validate.py`) — the specific violation is fed back for a retry
  instead of the candidate being rejected outright with zero repair chance, same idea as the
  parse-failure path. A high failure rate on either path still burns budget without reaching the
  funnel.
- BLS baseline uses one fixed period/duration grid; not yet tuned against a broader benchmark.
- `download_light_curve` skips the MAST search entirely when a star's sector is already resolved
  (the normal case for anything run off a `prepare-data` manifest) and the cache has a hit — no
  network call in that path. A MAST `search_lightcurve` query only happens when the sector is
  still unresolved or the cache actually misses.
- `CacheManifestEntry.preprocessing_version` (the per-file download cache) is still never written
  back after cleaning — a pre-existing M1 gap. `benchmark-baseline`'s own results CSV does record
  the preprocessing version used, so benchmark output itself is traceable even though the download
  cache manifest remains a known gap.
- The synthetic injection geometry (`injection/sampling.py`) assumes a solar-mass/solar-radius
  star for the Kepler's-third-law `a_rs` derivation, regardless of the target's actual stellar
  parameters — a simplification acceptable for a smoke-scale benchmark, but a real "near detection
  threshold" study should eventually use each star's actual mass/radius.
- **Every recall/F(q) figure this project reports is a benchmark-wide aggregate over stars with a
  MIXED number of observed transits — it is not a calibrated few-transit completeness estimate, and
  must not be read against a Kepler-parity number** (roadmap 6.0.4). On ~27-day single-sector TESS
  baselines with a 0.5–15 day period search, a large share of injected cases yield only 1–2
  observed transits. The achievable completeness ceiling there, from photometry and statistics
  alone, is **~50–60% at N=1–2** — versus **>85% at N≥3**, which is the regime Kepler's
  many-transit phase-folding operates in. The gap is a genuine physical degeneracy (one transit
  constrains depth and duration but leaves period and eccentricity underdetermined), not merely
  weaker statistics, so it is not closed by better software on the same data. `meridia
  benchmark-n-mix` reports this benchmark's own N≤2-vs-N≥3 population mix and per-bucket recovery
  rate; `meridia real-planet-recall` reports the banded few-transit recall stratum.
- **The ~50–60% few-transit ceiling is currently UNMEASURED by this project, not passed.**
  `meridia real-planet-recall` has the full banding machinery (`evaluation/real_planet_recall.py`:
  a 1–2-event stratum, Wilson CIs, and an explicit PASS / BELOW_BAND / ABOVE_BAND verdict against
  that band) — but it has **zero data points to fire on**. `datasets/real_planets.json` holds 100
  stars; exactly **two** have `n_observed_events ≤ 2` (TIC 320411045 and TIC 332558858, both N=2),
  there are **no true N=1 monotransits in the set at all**, and **both of those two stars are in
  the `sealed` block**. The default invocation scores only `open` stars, whose minimum
  `n_observed_events` is 3 — so the few-event stratum reports `n_stars=0 → recall=None →
  StratumBandStatus.UNDEFINED` every time. **UNDEFINED is not a PASS.** This project has no
  measured few-transit completeness number, and this gap is deliberately reported rather than
  papered over by adding unverified N≤2 stars to the dataset.

## Next experiments

**Authoritative, kept current: `docs/ROADMAP.md`.** It superseded this section's hand-maintained
list on 2026-08-23 (its own header explains why: scattered "next steps" mentions across
README/RESEARCH_LOG/HANDOFF drift out of sync with each other, so there's now exactly one ordered,
dated-entry plan). As of 2026-08-24: items 1-6 are DONE/CLOSED (archive-redesign pilot, temperature
retune, structural-diversity fallback ruled unnecessary, TLS-like disclosure decision, FPR
promotion gating, `evaluate-holdout` built); item 7 (dataset scale-up) executed its cheapest option
(100→150 stars, DEV/VALIDATION only); item 8 (grazing-transit difficulty tier, b > 0.8) remains
open with no blocker. Read `docs/ROADMAP.md` directly rather than trusting a summary here to stay
current — this paragraph itself will drift the same way the old list did if not re-verified against
the real file before being taken at face value.
