> **STATUS (2026-08-21): Milestone 1 complete.** Repo built and verified at
> `C:\Users\jorda\projects\transitforge` (git initialized, not yet committed). The `transitforge
> demo` CLI works end-to-end on real data: downloads/caches a real TESS SPOC PDCSAP light curve
> (TIC 261136679 / Pi Mensae, Sector 1), cleans it, injects a deterministic synthetic transit via
> `batman`, runs the `astropy.timeseries.BoxLeastSquares` baseline with a bounded period/duration
> grid, classifies recovery (exact/harmonic/not-recovered), runs a small easy/moderate/weak/
> control injection-recovery benchmark, and prints wall/CPU/peak-memory stats. 9 pytest tests
> (no network) pass. Full details, findings, and two bugs hit-and-fixed (Windows `distutils`
> removal needing `setuptools`'s shim for `batman-package`; `remove_nan`→`remove_nans` typo) are
> in `README.md` and `RESEARCH_LOG.md` in that repo — read those first before resuming.
>
> **STATUS (2026-08-21): Milestone 2 complete.** `transitforge prepare-data` and
> `transitforge benchmark-baseline` are built and verified with real MAST data. `prepare-data`
> downloaded/cached all 24 curated smoke-dataset stars (confirmed pre-2020 TESS-discovered planet
> hosts from the NASA Exoplanet Archive, `configs/smoke_dataset.yaml`) with zero failures, and
> assigned deterministic dev/validation/holdout splits by TIC ID (9/8/7). `benchmark-baseline` ran
> the BLS baseline across the 17 dev+validation stars (68 injection/recovery evaluations) and
> found a genuinely difficulty-dependent recall curve — easy 94%, moderate 65%, weak 18% — unlike
> Milestone 1's single bright star where even the weak case was trivially recovered. Measured
> throughput: ~1331 evals/hr end-to-end, ~6383 evals/hr detector-only compute. 29 pytest tests (20
> new, all no-network) pass. Full details in `README.md` and `RESEARCH_LOG.md` — read those first
> before resuming.
>
> **STATUS (2026-08-21): Milestone 3 complete.** `transitforge evolve` is built, adversarially
> reviewed before building (the review caught two real sandbox security holes and an unsound
> budget preflight check, all fixed in the plan before implementation), and run live end-to-end
> against real Anthropic API calls. Delivers: an LLM provider abstraction (`llm/`), a two-layer
> subprocess sandbox for untrusted candidate code (`sandbox/` — AST static check plus runtime
> neutering of os/subprocess/socket/shutil/io inside the worker process, which is the actual
> security boundary), a staged benchmarking funnel (Stage 0 static validation → Stage 1 smoke →
> Stage 2 development → Stage 3 validation, holdout structurally unreachable), SQLite candidate
> lineage/metrics/LLM-call cost tracking, and budget enforcement with a worst-case preflight cost
> check. The live run (3 generations × population 3, `claude-sonnet-5`) cost $1.14/18 LLM calls
> and did **not** beat the BLS baseline (champion stayed at baseline recall_score=0.500; the one
> candidate that reached full validation scored 0.4375) — reported honestly rather than as a win,
> per the spec's scientific-integrity requirement. Two real bugs were found and fixed *during*
> the live run itself (missing `time` in the sandbox's import allowlist; `llm_max_output_tokens`
> too tight, causing an entire generation to fail parsing) — both are documented in full in
> `RESEARCH_LOG.md`'s Milestone 3 entry, along with why this run is an honestly underpowered
> sample (effectively 1 real algorithmic attempt out of 9 slots) rather than strong evidence
> either way on the core hypothesis. 70 pytest tests (41 new, all no-network/no-real-API) pass.
> Full details in `README.md` and `RESEARCH_LOG.md` — read those first before resuming.
>
> **Not yet built** (deliberately deferred): the ~200-500 star "default" dataset, the Streamlit
> dashboard, the full spec SQLite entity list (datasets/stars/injections/benchmark_versions —
> `evolve`'s DB is deliberately scoped to just candidate lineage/metrics/cost), FPR-gated/
> bootstrap-CI metrics, Docker-level sandboxing (subprocess sandbox used instead, per the spec's
> explicit Windows fallback allowance), `evaluate-holdout`, and the dashboard's controls
> comparison (baseline vs. conventional optimizer vs. LLM search). Per the spec's own staging, the
> next milestone is the dashboard + default dataset (Milestone 4) — but given this run's small
> sample, a larger `evolve` run (bigger `--population`/`--generations`, now that the two live-run
> bugs are fixed) to get a real read on the core hypothesis is worth doing first, following the
> same plan → adversarial review → build → test-for-real workflow used for Milestones 1-3.
>
> The original full spec follows below unchanged, for reference.

# Claude Code Prompt — TransitForge

Build a working project called **TransitForge**: an autonomous research system that attempts to discover better algorithms for detecting weak exoplanet transits in real NASA TESS light-curve data.

Do not just create a plan or architecture document. Build the working MVP, run it, test it, fix failures, and leave the repository in a usable state.

---

# Core hypothesis

We want to test this hypothesis rigorously:

> Can an LLM-driven generate → evaluate → analyze failures → modify → re-evaluate loop discover transit-detection pipelines that outperform a conventional Box Least Squares baseline on weak signals at the same false-positive rate?

This is an experiment, not a foregone conclusion.

The system must be designed so that an AI-generated detector can legitimately lose to the baseline.

The scientific integrity of the benchmark is more important than making the AI look impressive.

---

# Critical MVP constraints

This project must prove the idea **before scaling**.

For the first complete working version:

- Keep the total local working dataset and experiment artifacts under **10 GB** where practical.
- Keep external API/compute spend under **$25 total** before the core hypothesis has shown evidence of value.
- Prefer local CPU execution over rented compute.
- Do not introduce cloud infrastructure unless it provides a clear benefit.
- Do not use full-frame TESS images or large pixel-level products for the MVP.
- Do not save thousands of duplicated injected light curves. Store source light curves plus injection parameters/seeds and regenerate synthetic examples deterministically.
- Track wall-clock runtime, CPU time where practical, detector evaluations, and estimated LLM cost.
- Build staged evaluation so weak candidates are eliminated cheaply before expensive benchmarking.

The system should be runnable on one reasonably capable developer machine.

---

# MVP objective

Build a local-first system that can:

1. Download real TESS stellar light curves.
2. Clean and cache them reproducibly.
3. Inject physically plausible synthetic planetary transits into real TESS noise.
4. Maintain separate positive and no-transit control examples.
5. Establish an Astropy Box Least Squares baseline.
6. Evaluate detectors against hidden ground truth.
7. Ask an LLM to propose new detection algorithms/pipelines.
8. Execute proposed algorithms in a constrained sandbox.
9. Measure their performance and runtime.
10. Feed summarized results and failure modes back to the LLM.
11. Iterate automatically.
12. Maintain a lineage/history of every algorithm.
13. Keep a sealed holdout set that the optimization loop NEVER sees.
14. Produce a dashboard showing whether autonomous search is actually improving detection.
15. Track experiment cost so we know the performance gained per unit of compute/API spend.

The end state should allow commands roughly like:

```bash
transitforge prepare-data
transitforge benchmark baseline
transitforge evolve --generations 20 --population 5
transitforge evaluate-holdout champion
transitforge dashboard
```

Exact command syntax can differ if a better design emerges.

---

# Technology

Prefer a boring, reliable Python stack.

Use:

- Python 3.12+
- numpy
- scipy
- pandas
- astropy
- lightkurve
- astroquery
- batman-package
- scikit-learn where useful
- matplotlib and/or plotly
- SQLite for experiment metadata
- Parquet/NPZ or another efficient local format for benchmark data
- Typer or Click for CLI
- Pydantic for configs/models
- pytest
- Streamlit for the initial dashboard

Use current stable versions that actually work together.

Make the project cross-platform where practical.

Use a `pyproject.toml`.

Do not introduce Kubernetes, distributed infrastructure, microservices, authentication, cloud deployment, message queues, or other unnecessary infrastructure.

This needs to work on one computer first.

---

# TESS data

Use real public TESS light curves from MAST.

Prefer SPOC light-curve products and PDCSAP flux for the MVP.

Use Lightkurve/astroquery to query and download them.

Implement a reproducible dataset manifest containing at minimum:

- TIC ID
- sector
- cadence/exposure
- source/pipeline
- file identifier
- download timestamp
- preprocessing version
- local cache path
- source file hash where practical

Cache downloaded data so repeated experiments do not repeatedly hit MAST.

Create three practical dataset sizes:

### Smoke dataset

Approximately 20–30 stars.

Purpose:

- development
- CI-like smoke testing
- end-to-end debugging
- cheap candidate elimination

### Default benchmark

Approximately 200–500 stars.

Purpose:

- meaningful development and validation benchmarks
- expected to fit comfortably within the MVP storage budget

### Expanded benchmark

Optional and only used after the MVP is working.

Approximately 1,000–5,000 stars, subject to explicit user choice and cost/storage checks.

Do not require downloading terabytes of TESS imagery.

We are starting with extracted light curves, not FFIs or target-pixel files.

---

# Storage discipline

Treat storage efficiency as a design requirement.

Do NOT persist a separate full light-curve file for every synthetic injection.

Instead persist:

- original cached TESS light curve
- injection ID
- deterministic random seed
- injection parameters
- preprocessing version
- benchmark version

Regenerate the injected curve when needed.

Cache expensive reusable intermediate products only when profiling shows a real benefit.

Add a CLI command similar to:

```bash
transitforge storage-report
```

It should report:

- raw TESS cache size
- processed cache size
- experiment database size
- plots/artifacts size
- generated candidate source size
- total project data footprint

---

# Dataset splitting

This is critical.

Stars must be split by TIC ID into:

- development/train
- validation
- sealed holdout

Use a deterministic random seed.

An individual star must never cross splits.

The autonomous optimization loop can receive metrics from development and validation.

It must NEVER receive:

- holdout labels
- holdout injection parameters
- holdout performance
- holdout light curves specifically selected because a candidate performs poorly on them

until the user explicitly runs final holdout evaluation.

Prevent accidental leakage in code, not merely by convention.

---

# Synthetic transit injection

Build a proper injection/recovery framework.

Use `batman` to generate realistic transit models.

Inject them directly into real normalized TESS light curves so that the background noise/systematics remain real.

Sample parameters across configurable distributions including:

- orbital period
- transit depth / planet-to-star radius ratio
- epoch
- duration or physically related orbital geometry
- inclination / impact parameter
- stellar limb darkening
- eccentricity initially fixed or tightly constrained for MVP

Focus especially on **weak signals near the conventional detection threshold**.

Create difficulty/SNR bins.

Examples should include:

- obvious/easy transits
- moderate transits
- weak transits
- extremely weak transits
- no-injection controls

Every injection must have a unique ID and exact hidden ground truth.

Use deterministic seeds so benchmarks can be reproduced exactly.

The detector receives ONLY the observational arrays required to detect a signal.

It must not receive injection parameters.

---

# Baseline

Implement a strong conventional baseline using:

`astropy.timeseries.BoxLeastSquares`

Do not intentionally cripple it.

Include sensible:

- normalization
- bad-quality removal
- NaN handling
- sigma clipping
- detrending
- period range
- transit-duration range
- period grid
- candidate ranking

Make baseline parameters configurable.

Record runtime as well as accuracy.

This baseline becomes the opponent the autonomous system has to beat.

---

# Detector interface

Every detector, including the baseline and AI-generated algorithms, should conform to the same interface.

Conceptually:

```python
class TransitDetector(Protocol):
    def detect(
        self,
        time: np.ndarray,
        flux: np.ndarray,
        flux_err: np.ndarray | None,
    ) -> DetectionResult:
        ...
```

A result should contain ranked candidate detections with fields such as:

- period
- epoch
- duration
- depth if estimated
- detection score
- optional diagnostics

The evaluator, NOT the detector, compares this to ground truth.

---

# Recovery criteria

Define explicit recovery rules.

At minimum measure:

### Exact-period recovery

Recovered period is sufficiently close to the true period.

### Harmonic recovery

Track P/2, 2P and other obvious aliases separately rather than silently counting them as exact successes.

### Epoch consistency

When applicable, predicted transit phase should be consistent with the injected signal.

### Candidate ranking

Evaluate Top-1 and potentially Top-K recovery.

Do not reduce everything to a single convenient accuracy number.

---

# Metrics

The primary scientific objective is:

> Maximize weak-transit recall while controlling false positives.

Measure at least:

- recall / true-positive rate
- false-positive rate
- precision
- ROC/PR behavior where appropriate
- recovery by injected SNR
- recovery by transit depth
- recovery by orbital period
- exact vs harmonic recovery
- runtime per light curve
- total detector evaluations
- wall-clock experiment duration
- estimated compute cost
- estimated LLM API cost

Important metric:

**Recall at a fixed low false-positive rate.**

For the small MVP dataset, use a statistically meaningful FPR such as 1%.

As benchmark size increases, support evaluating at 0.1% FPR or lower.

Do not claim improvement when sample size is too small to resolve the claimed false-positive rate.

Bootstrap confidence intervals for baseline-vs-candidate comparisons where practical.

---

# Cost and compute accounting

Every experiment should record enough information to estimate its resource consumption.

Track:

- candidate ID
- number of light curves evaluated
- number of injection cases evaluated
- elapsed time
- CPU time if accessible
- peak memory if practical
- LLM input tokens
- LLM output tokens
- estimated LLM cost
- total accumulated experiment cost

Implement configurable hard limits such as:

```yaml
budgets:
  max_external_spend_usd: 25
  max_storage_gb: 10
  max_candidate_runtime_seconds: 300
  max_generation_runtime_minutes: 60
  max_llm_calls_per_generation: 10
```

When a budget would be exceeded:

- stop safely
- persist current state
- report why execution stopped
- require explicit user action to raise the budget

Do not silently scale infrastructure.

---

# Staged benchmarking

Do not run every candidate against the full benchmark.

Use a tournament/funnel.

A reasonable default:

### Stage 0 — static validation

- parse candidate
- inspect imports
- run unit/safety checks
- reject invalid code

### Stage 1 — tiny smoke benchmark

Roughly 20–50 examples.

Purpose:

- detect crashes
- reject catastrophically bad detectors
- measure rough runtime

### Stage 2 — development benchmark

Roughly 100–500 examples.

Only promising candidates advance.

### Stage 3 — validation benchmark

Run a larger evaluation only for a small number of survivors.

### Stage 4 — holdout

Never automatic.

Only explicitly invoked for a frozen finalist.

Use configurable promotion thresholds.

Avoid spending 95% of compute proving that obviously bad candidates are bad.

---

# The autonomous research loop

This is the central feature.

Implement an LLM provider abstraction.

Initially support Anthropic via an environment variable such as:

```text
ANTHROPIC_API_KEY=
```

Keep the provider interface generic enough to add other models later.

The LLM should behave like an algorithm researcher.

For each iteration it can receive:

- current champion source code
- baseline description
- previous experiment summaries
- aggregate metrics
- runtime
- score breakdown by difficulty bin
- representative FAILURE DESCRIPTIONS
- sanitized examples or diagnostics from DEVELOPMENT data
- lineage of recent approaches
- remaining experiment budget

It must NOT receive hidden validation/holdout answers in a way that allows memorization or cheating.

Ask it to propose a hypothesis before each change.

Example:

```text
Hypothesis:
The current detector loses sensitivity to shallow long-duration
transits because the detrending window removes part of the transit.

Proposed modification:
Use multi-scale detrending and combine BLS scores across three
detrending windows.

Expected effect:
Higher recall for long-duration low-SNR injections with minimal
FPR increase.
```

Then generate the candidate implementation.

Store:

- hypothesis
- parent candidate
- generated code
- code diff
- generation number
- benchmark metrics
- runtime
- failure reason
- LLM metadata
- token counts
- estimated cost
- timestamp

Every algorithm should therefore have an evolutionary/research lineage.

---

# Keep LLM usage efficient

Do not send entire historical logs or massive raw datasets to the model.

Create compact experiment summaries.

Prefer structured context containing:

- champion
- last N meaningful candidates
- failure slices
- major discoveries
- methods already tried
- current budget
- relevant source excerpts only

Deduplicate repeated context where provider caching or prompt caching is available.

Do not call the LLM for work that deterministic code can perform.

Examples:

Use code for:

- metric calculation
- ranking
- parameter sweeps
- plotting
- failure aggregation
- benchmark execution
- dataset handling

Use the LLM for:

- forming hypotheses
- proposing structural algorithm changes
- interpreting failure patterns
- designing materially different approaches
- writing candidate implementations

---

# Do NOT use the LLM as a numerical optimizer

This is important.

If a candidate merely needs parameters tuned, use conventional techniques such as:

- random search
- Bayesian optimization
- evolutionary optimization

The LLM's useful role should primarily be proposing:

- alternative preprocessing
- new combinations of methods
- structural changes
- transformations
- detection statistics
- ensemble strategies
- failure-specific strategies
- algorithmic ideas

Separate:

**structural algorithm invention**

from:

**continuous hyperparameter optimization.**

This lets us later determine whether the LLM actually contributes anything beyond normal optimization.

---

# Candidate search strategy

For MVP, implement something simple but principled.

Maintain:

- champion
- candidate population
- experiment history

A generation might:

1. Analyze current results.
2. Generate 3–5 candidate modifications.
3. Validate candidate code.
4. Run cheap development benchmarks.
5. Eliminate obviously poor candidates.
6. Run survivors on validation.
7. Promote a candidate only when predefined criteria are met.
8. Store all results.
9. Feed findings into the next generation.

Support both:

### Mutation

Modify a successful algorithm.

### Exploration

Attempt a materially different detection strategy.

Avoid convergence where the LLM endlessly tweaks the same BLS parameter.

Periodically explicitly request a fundamentally different hypothesis.

---

# Sandboxing

LLM-generated Python must not be blindly trusted.

Candidates must run in isolation.

At minimum enforce:

- execution timeout
- memory limit where practical
- no network access
- no shell commands
- no subprocess spawning
- no access to benchmark ground-truth files
- no access to holdout data
- restricted filesystem
- controlled dependency allowlist

Use container isolation if appropriate and practical.

If Docker complicates the initial Windows experience excessively, implement a strict subprocess worker first while keeping the architecture ready for Docker sandboxing.

Generated algorithms must interact with data ONLY through the detector API.

Consider AST/static checks before execution.

Reject suspicious candidates rather than attempting to execute them.

---

# Avoid benchmark hacking

Assume the optimizing agent will accidentally discover shortcuts if they exist.

Design against:

- reading filenames that encode labels
- accessing injection metadata
- using ordering information correlated with positive examples
- memorizing stars
- changing evaluator code
- modifying benchmark files
- modifying scoring thresholds outside allowed APIs
- detecting deterministic quirks unique to the synthetic injector rather than real transit morphology

The evaluator and dataset code are immutable from the candidate's perspective.

Candidate algorithms can only change detector implementation.

---

# Controls

We need controls to determine whether LLM search is actually useful.

Implement at least:

### Baseline

Hand-designed BLS pipeline.

### Random/hyperparameter search

Optimize the baseline without LLM reasoning.

### LLM search

Autonomous algorithm modification.

Ideally later:

### Evolutionary program search

Non-LLM structural mutations where feasible.

The dashboard should make these directly comparable.

A key result should answer:

> Did LLM-guided structural search outperform ordinary parameter optimization for the same approximate compute budget?

---

# Experiment database

Use SQLite.

Suggested entities:

- datasets
- stars
- injections
- benchmark_versions
- detector_candidates
- candidate_lineage
- experiments
- metrics
- llm_calls
- resource_usage

Make experiments reproducible from IDs.

Store hashes of:

- detector source
- benchmark configuration
- dataset manifest
- dependency/environment information

An old result should be traceable to exactly what produced it.

---

# Dashboard

Build a useful research dashboard, not decorative AI UI.

Show:

### Overview

- baseline score
- current champion
- relative improvement
- FPR
- recall
- runtime
- experiment count
- cumulative LLM spend
- cumulative detector runtime
- current storage footprint

### Evolution

Graph:

`best validation performance vs generation`

Include baseline as a horizontal reference.

### Performance by difficulty

Recall vs injected SNR/depth.

### Pareto view

Detection performance vs runtime/compute.

### Cost efficiency

Show:

- improvement vs detector evaluations
- improvement vs elapsed compute
- improvement vs estimated external spend

### Candidate lineage

Show ancestry of champion algorithms.

### Candidate detail

- hypothesis
- source/diff
- metrics
- failure slices
- runtime
- cost

### Light-curve inspector

For selected development examples show:

- raw/processed light curve
- injected transit location where user explicitly enables ground-truth visualization
- periodogram
- detector candidates

Ground truth visualization must be a UI/debug feature and must not leak into detector execution.

---

# Final holdout evaluation

Holdout evaluation is special.

The evolutionary loop must not automatically run it.

Require an explicit command such as:

```bash
transitforge evaluate-holdout <candidate-id>
```

After running:

Compare:

- baseline
- best conventional optimizer
- autonomous champion

Report confidence intervals and performance by signal strength.

If the AI champion loses, report that clearly.

Never silently continue optimizing against holdout results.

Once a holdout has been exposed, mark that benchmark version as contaminated for further algorithm development and require creation of a fresh holdout for future unbiased testing.

---

# Real-planet sanity check

After injection/recovery works, add a small secondary benchmark using known TESS planet hosts.

This is NOT the primary optimization benchmark.

Use it to check whether improvements on synthetic injections translate at all to real transit signals.

Keep this logically separate from synthetic benchmark performance.

Do not claim discovery of a new planet simply because the detector emits a candidate.

---

# Future architecture — do not overbuild now

Design interfaces so later work can support:

- SAP instead of PDCSAP
- pixel-level injection
- TESS FFIs
- Transit Least Squares
- neural detectors
- GPU algorithms
- multi-sector light curves
- stellar metadata
- known TOI crossmatching
- real-candidate vetting
- other astronomy signal problems such as radio SETI

But do NOT implement all of this during the MVP.

---

# Repository structure

Use a clean structure roughly like:

```text
transitforge/
    data/
    injection/
    preprocessing/
    detectors/
        baseline/
        generated/
    evaluation/
    evolution/
    llm/
    sandbox/
    experiments/
    dashboard/
    cli/
tests/
configs/
scripts/
README.md
RESEARCH_LOG.md
```

Adjust if a better organization emerges.

---

# Testing

Write serious tests for:

- deterministic injections
- injection parameters remaining hidden
- dataset splitting
- no star leakage between splits
- BLS recovery of obvious signals
- false-positive controls
- period matching
- harmonic classification
- metrics
- candidate sandbox restrictions
- experiment persistence
- sealed holdout behavior
- budget enforcement
- storage reporting
- reproducible benchmark IDs

Create a synthetic smoke test requiring no network connection so CI/tests do not depend on MAST availability.

---

# First milestone

Before building the autonomous LLM loop, prove the scientific harness works.

I should be able to run something equivalent to:

```bash
transitforge demo
```

and see:

1. Real TESS light curve downloaded/cached.
2. Synthetic transit injected.
3. Plot before/after injection.
4. BLS periodogram.
5. Recovered period.
6. Ground-truth period.
7. Detection result.
8. A small injection/recovery benchmark.
9. Runtime and resource usage.

Only after this works should you build autonomous evolution.

---

# Second milestone

Run something equivalent to:

```bash
transitforge benchmark baseline
```

against the smoke dataset.

Produce reproducible baseline metrics and plots.

Record detector throughput so we know approximately how many benchmark evaluations the local machine can perform per hour.

Use this measurement to set reasonable default experiment sizes.

---

# Third milestone

Enable:

```bash
transitforge evolve --generations 3 --population 3
```

The system should autonomously:

- analyze baseline failures
- propose hypotheses
- create detector variants
- safely execute them
- benchmark them through the staged funnel
- rank them
- store results
- select the next generation
- report accumulated compute/API cost

Prove the entire loop works before scaling the experiment.

---

# Fourth milestone

Build the dashboard and default 200–500 star benchmark.

Before increasing beyond the default benchmark, produce a report showing:

- current best performance
- baseline performance
- confidence intervals
- number of detector experiments run
- total detector runtime
- total LLM API spend
- current storage usage
- evidence, if any, that scaling is justified

Do not scale merely because more data is available.

---

# Stop/go criteria before scaling

Before exceeding the MVP budget or moving to thousands of stars, explicitly evaluate whether the system has shown useful signal.

Examples of evidence worth scaling:

- repeatable validation improvement over baseline
- improvement that survives multiple random benchmark seeds
- LLM structural search outperforming conventional parameter tuning
- clear failure modes that additional benchmark coverage can resolve

Examples of reasons NOT to scale:

- no improvement over BLS
- improvements disappear outside the development set
- candidate runtime becomes impractical
- gains come only from aggressive false positives
- gains are reproduced by ordinary hyperparameter search
- experiment cost rises much faster than performance

Create a machine-generated `SCALE_REPORT.md` summarizing this decision point.

---

# Research discipline

Throughout implementation:

- distinguish engineering bugs from scientific findings
- avoid leakage
- avoid overfitting
- keep benchmark versions immutable
- favor reproducibility
- log everything necessary to reproduce results
- measure compute cost
- measure LLM cost
- never describe validation improvement as holdout improvement
- never describe an algorithm as superior without statistical evidence
- never call a TESS candidate a planet without external validation
- do not increase infrastructure complexity without demonstrated need

Most importantly:

**Do not optimize the project for an impressive demo. Optimize it for answering whether autonomous AI-guided algorithm discovery actually works.**

---

# How I want you to work

Start by inspecting the repository/environment.

Then implement this project incrementally.

Do not stop after scaffolding.

Run code frequently.

Use real data as soon as the basic data layer exists.

When something fails, debug it.

Make reasonable technical decisions without asking me about minor implementation details.

Keep dependencies and architecture minimal.

Maintain a `README.md` containing:

- what TransitForge is
- scientific hypothesis
- architecture
- setup instructions
- environment variables
- CLI commands
- benchmark methodology
- resource/budget controls
- current results
- limitations
- next experiments

Also maintain a `RESEARCH_LOG.md` recording meaningful experimental findings, including negative results.

The first objective is not to search all of TESS.

The first objective is to determine, cheaply and rigorously, whether the autonomous research loop produces better transit-detection algorithms than strong conventional baselines.

Begin building TransitForge now.
