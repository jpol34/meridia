# Research Log

## 2026-08-20 — Milestone 1: demo harness built and verified

**Scope:** Prove the scientific harness works end-to-end on real data before building anything
LLM/evolution-related, per the project's own staging instructions.

**Target chosen:** TIC 261136679 (Pi Mensae), Sector 1, SPOC 2-minute cadence, PDCSAP flux.
Chosen for being a bright, well-characterized TESS target with reliable SPOC PDCSAP availability
across many sectors (confirmed via `lightkurve.search_lightcurve`, 42 available data products).
No fallback target was wired in for Milestone 1 — a single hardcoded target keeps the demo simple;
this is noted as a limitation in the README.

**What was built:** `TransitDetector` Protocol + `DetectionResult`/`Candidate` models,
deterministic `batman`-based injection, real TESS download + local JSON cache manifest, cleaning
(NaN/quality/sigma-clip/normalize), `BLSDetector` baseline with an explicit bounded period
(0.5–15 d) and duration grid, exact/harmonic/not-recovered classification, a small
easy/moderate/weak/control injection-recovery benchmark, wall/CPU/peak-memory timing, and a
`meridia` CLI exposing all of this as `demo`.

**Findings:**

- `batman-package` installed cleanly via a plain `pip install` on Windows/Python 3.13 (prebuilt
  wheel available), *but* importing it failed with `ModuleNotFoundError: No module named
  'distutils'` — Python 3.12+ removed the stdlib `distutils` module, and batman's `openmp.py`
  still imports it directly. Fixed by adding `setuptools` as an explicit dependency; setuptools
  installs a `.pth`-based shim that transparently restores `import distutils` at interpreter
  startup, so no code changes to batman usage were needed. This was flagged as a low-risk item in
  planning (wheel availability was confirmed) but the actual failure mode (distutils removal, not
  compiler absence) was different from what was anticipated — worth remembering for any future
  Python-3.12+/Windows dependency that predates the distutils removal.
- Minor API-name gotcha: `lightkurve.LightCurve.remove_nan()` does not exist; the correct method
  is `remove_nans()` (plural). Caught immediately by running the interactive smoke test before
  wiring into the CLI, per the plan's own sequencing.
- An unconstrained `BoxLeastSquares.autopower()` call was avoided per the (adversarially reviewed)
  plan by passing an explicit period grid (0.5–15 days, 5000 points) and duration grid
  (`np.linspace(0.05, 0.3, 10)` days) directly to `.power()`. Actual measured runtime for BLS
  alone on this ~18k-point light curve was well under a second; the full `demo` run (including a
  live MAST download) took ~3.4s wall-clock end-to-end. The demo is comfortably snappy.
- On the real Pi Mensae Sector 1 curve (18,264 cadences; sigma-clipping removed only 7 points, no
  NaN/quality removals — this sector's data was already clean), the BLS baseline recovered the
  injected 3.5-day period **exactly** (within 0.03%) at all three injected difficulty levels
  (Rp/Rs = 0.12, 0.06, 0.025), and produced no spuriously strong top candidate on the
  no-injection control (control top score ~2.0e3 vs. ~1.7e4–8.6e6 for the injected cases — a
  wide, reassuring margin).
- Caveat on the above: Rp/Rs=0.025 on this particular bright, high-cadence, low-noise SPOC target
  is not actually a hard "near detection threshold" case — it was trivially recovered. A
  meaningful weak-signal benchmark (the actual scientific target of this whole project) will
  require a proper SNR-binned dataset across many, noisier stars — that's explicitly out of scope
  for Milestone 1 and is next up (`prepare-data` / `benchmark baseline` milestones).

**No negative findings against the harness itself** — every step of the demo worked as designed
once the two small compatibility issues above were fixed. Full pytest suite (9 tests, no network
required) passes.

**Next:** `prepare-data` (smoke + default datasets with deterministic TIC-ID splits) and
`benchmark baseline` (throughput measurement to size later experiments), per the original spec's
staged milestones.

## 2026-08-21 — Milestone 2: `prepare-data` + `benchmark-baseline` built and verified

**Scope:** Build a reproducible multi-star smoke dataset with deterministic train/validation/
holdout splits, and run the BLS baseline across it to get a real recall-by-difficulty curve and
detector throughput measurement — the last piece needed before the LLM evolution loop, per the
project's own staging.

**Star list:** Rather than a dynamic MAST query, `configs/smoke_dataset.yaml` is a static curated
list of 24 TIC IDs, chosen by querying the NASA Exoplanet Archive TAP service for confirmed
TESS-discovered planet hosts with `disc_year < 2020` (i.e. early sectors) — a confirmed discovery
implies a usable SPOC light curve exists. This was a deliberate design choice (adversarially
reviewed before building) over dynamic discovery, for full reproducibility independent of MAST
catalog changes over time.

**Design decisions worth recording:**

- Split assignment is a pure `sha256(seed:tic_id)` hash, not dependent on dataset order/size — a
  star's split stays stable even when a larger dataset is added later sharing the same seed.
- `injection/sampling.py`'s per-star injection parameters are **not** independently sampled
  (period/a_rs/inclination each drawn separately) — an adversarial plan review correctly flagged
  that this could silently produce zero-depth, grazing, or off-grid-duration transits, corrupting
  recall numbers without ever erroring. Fixed by deriving a_rs from period via Kepler's third law,
  sampling impact parameter b non-grazing, deriving inclination from b, and rejection-sampling
  against an analytic duration check bounded to the BLS duration grid. Every sampled star/seed
  combination is geometrically valid and searchable by construction.
- `benchmark-baseline` refuses the holdout split without `--allow-holdout` — code-level leakage
  prevention, not just documented convention, per the spec's explicit requirement.
- CLI command names are flat (`prepare-data`, `benchmark-baseline`), not the spec's illustrative
  nested `benchmark baseline` — a nested single-command Typer sub-app collapses identically to how
  the top-level app collapsed when only `demo` existed, which would have broken the literal
  two-word invocation. Confirmed by reading Typer's actual collapse behavior in the existing code
  before deciding, not assumed.

**Findings:**

- `prepare-data` against the real 24-star list succeeded on **all 24 stars, zero failures** on
  the first live run — the curated-list approach (choosing confirmed discoveries specifically
  because a discovery implies usable SPOC data) worked as hypothesized; no TIC ID swapping was
  needed. Splits: 9 dev / 8 validation / 7 holdout.
- `benchmark-baseline` (dev+validation, 17 stars, 68 injection/recovery evaluations) found a
  genuinely difficulty-dependent recall curve: **94.1% (easy) / 64.7% (moderate) / 17.6% (weak)**
  recall (exact+harmonic). This is a materially different — and more scientifically useful —
  result than Milestone 1's single-star demo, where even the Rp/Rs=0.025 "weak" case was
  trivially recovered on that one bright, high-cadence, low-noise target (flagged explicitly as a
  limitation in the M1 entry above). Across 17 different real stars with real noise
  characteristics, the weak case is now genuinely near the BLS baseline's detection threshold —
  exactly the regime the evolution loop needs to have a real chance to improve on.
- Measured throughput: **~1331 evaluations/hour end-to-end** (183.9s wall-clock for 68
  evaluations, including per-star MAST `search_lightcurve` calls — see caveat below — and
  cleaning), **~6383 evaluations/hour detector-only** (38.4s of pure BLS compute across the same
  68 evaluations). The ~3.5x gap between these two numbers is almost entirely MAST search
  round-trip latency, not detector compute — worth remembering when sizing later staged-funnel
  experiments: Stage 0/1 (cheap elimination) should avoid repeated MAST searches if possible, or
  the search overhead will dominate.
- Caveat noted during the live run, not previously obvious from the code: `download_light_curve`
  always calls `lightkurve.search_lightcurve` (a MAST network round-trip) even when the actual
  FITS file is already cached — only the download step itself is cached, not the search. This
  meant `benchmark-baseline` took noticeably longer than a naive "cache hit = no network" reading
  of the design would suggest (each of the 17 stars' calls involved a live search). This is a
  pre-existing Milestone 1 behavior, not something this milestone introduced, and is now
  documented as a known limitation in `README.md` rather than fixed here (out of scope creep for
  M2; worth revisiting if a future staged-funnel benchmark needs to avoid MAST entirely for cheap
  candidate elimination).
- Full pytest suite: 29 tests (9 existing + 20 new), all no-network, all pass.

**No negative findings against the harness design itself.** The adversarially-reviewed injection
sampling scheme produced valid geometry on every one of the 17 live stars (no `RuntimeError` from
the rejection-sampling bound), and the resulting recall curve is a believable, difficulty-ordered
result rather than an artifact of bad sampling.

**Next:** Per the spec's own staging, the LLM provider abstraction, sandboxed candidate execution,
and the generate→evaluate→modify evolution loop (`meridia evolve --generations 3
--population 3`), sized using the throughput numbers measured here. Sealed-holdout enforcement
should be extended in code as that loop is built (currently only a CLI-level gate on
`benchmark-baseline`). The ~200-500 star "default" dataset remains deferred until there's a clear
reason to scale past the smoke dataset, per the spec's stop/go criteria.

## 2026-08-21 — Milestone 3: `evolve` built, adversarially reviewed, and run live

**Scope:** Build the autonomous LLM research loop (`meridia evolve --generations 3
--population 3`) — LLM provider abstraction, subprocess sandbox for untrusted candidate code, a
staged benchmarking funnel, champion promotion, SQLite lineage/cost tracking, and budget
enforcement — per the spec's "Third milestone" section specifically (not the full spec's later
Docker/dashboard/full-SQLite-entity-list/FPR-gated-metrics sections, which stay deferred to
Milestone 4).

**Plan revised before building, not after:** adversarial review (`plan-critic`) of the initial
plan found two real security holes before any code was written: (1) an AST-only static check
can't catch candidate code reaching `os`/`subprocess` via an attribute chain through an
already-imported library (e.g. `pandas.io.common.os`), since that's neither an `Import` node nor
a dunder-`getattr` call; (2) nothing stopped arbitrary file reads via allowed libraries
(`numpy.load`/`pandas.read_csv`), which combined with an unconstrained `DetectionResult.metadata`
dict would have let a candidate exfiltrate holdout/ground-truth file contents. Also flagged:
unsound budget preflight (checking only past spend, not a call's worst-case cost), ambiguous
per-candidate vs. per-star timeout semantics, and noise-prone champion promotion given only 8
validation stars. All were fixed in the plan before implementation — see the plan file for the
full before/after. This is the same "plan → adversarial review → build → test-for-real" workflow
used for Milestones 1-2, and it caught real design bugs (not just style nits) before a line of
security-critical code was written.

**Sandbox design, in the end:** two independent layers. Stage 0 (`sandbox/validate.py`) is an AST
import-allowlist + forbidden-call check — necessary but explicitly documented as *not sufficient*.
The actual security boundary is runtime neutering inside the worker subprocess
(`sandbox/worker.py`): before any candidate code executes, the real `os.system`/`open`/`remove`,
`subprocess.Popen`/`run`, `socket.socket`, `shutil.rmtree`/`copy*`, `io.open`, and `builtins.open`
callables are monkeypatched to raise unconditionally, on the actual module objects — so however
candidate code reaches one of those modules, the function it calls is already disabled. This
required pre-importing everything a legitimate candidate is allowed to use (numpy/scipy/pandas/
astropy/meridia.detectors.base) *before* neutering — the first implementation attempt
neutered too early and broke even fully benign candidates, because `meridia.detectors.base`
(and its pydantic dependency) had never been imported in the worker process yet, so the
candidate's own `import` statement triggered disk I/O through the now-patched `io.open`. Caught
immediately by the test suite (all sandbox tests failed with a spurious "SandboxViolation" on
trivially safe code) before ever reaching a live run.

**Bugs found and fixed during the live run itself (this is exactly what "test for real" is for):**

- `sandbox/validate.py`'s import allowlist was missing the `time` module. Every one of the first 4
  live candidates independently imported `time` (needed to compute `DetectionResult.runtime_
  seconds`, which the contract requires and the baseline detector itself does) and got rejected
  at Stage 0 before ever running — 100% of the first attempt's LLM budget spent for zero
  benchmark value. Fixed by adding `time` to the allowlist and the system prompt; the killed run
  was restarted clean. Added a regression test.
- Stage 0 rejections left no queryable record of *why* — `recall_by_case` is empty for a stage0
  reject, so the metrics-insertion loop in `loop.py` never ran, meaning diagnosing the `time` bug
  above required manually re-running `validate_candidate_source` against the stored source rather
  than just querying the database. Fixed: `loop.py` now always persists the rejection reason even
  when there are no per-case records.
- `FORBIDDEN_DUNDER_ATTRS` blocked bare `.__class__` access, which is a common, harmless idiom
  (`self.__class__.__name__`, `type(x) == y.__class__`) — a live candidate hit this and was
  rejected at Stage 0 for no real security reason: reaching anything dangerous still requires
  chaining to `.__mro__`/`.__subclasses__`/`.__globals__`, each independently caught by its own
  AST node regardless of what it's chained onto. Removed `__class__` from the forbidden set with
  a comment explaining why it's safe to allow.
- `llm_max_output_tokens=4000` was too tight: a full hypothesis + Python detector module routinely
  hit the cap mid-code-block, so the fenced-code-block parser couldn't find a closing ` ``` ` on
  the first try. Every one of generation 1's 3 candidates needed the one bounded repair retry;
  generation 2's all 3 candidates failed even the repair retry and were recorded as
  `llm_invalid_output` — a whole generation contributing zero benchmark evaluations. Raised the
  default to 8000 in `configs/budgets.yaml` for future runs (not retroactively fixable for this
  run without re-spending the budget).

**Live run results** (after the fixes above, clean restart, real `claude-sonnet-5` calls against
the real smoke dataset, `--generations 3 --population 3`):

- Baseline (generation 0 champion): validation `recall_score` (mean of weak+moderate recall over
  the 8 validation stars) = **0.500**.
- 9 candidate slots used across 3 generations: 1 reached Stage 3 (full validation), 2 crashed at
  Stage 1 (instant reject, cheap), 1 was rejected at Stage 0 (the `__class__` false positive
  above), 5 ended as `llm_invalid_output` (the token-truncation issue above, concentrated in
  generation 2 — all 3 of that generation's candidates failed).
- The one candidate that reached Stage 3 (hypothesis: BLS underperforms on weak transits because
  it runs on minimally-detrended flux with a coarse period grid; implemented a detrending step
  before BLS) scored **0.4375** on validation (easy 100%, moderate 75%, weak 12.5% recall) —
  *below* the baseline's 0.500, and also below its own Stage 2 development score (0.333: easy
  88.9%, moderate 44.4%, weak 22.2%), i.e. it looked directionally promising on dev but regressed
  on validation. Correctly did **not** get promoted (both because it scored lower, and because
  `min_champion_margin` requires improvement, not just non-regression).
- **The baseline was never beaten.** Champion stayed at the BLS baseline through all 3
  generations. This is a legitimate negative result for this specific run, not a bug — reported
  honestly per the spec's scientific-integrity requirement, not glossed over.
- Cost: **$1.14 total, 18 LLM calls** — well under the $25 budget; no budget stop was triggered.
  Wall-clock: baseline ~3 min, then roughly 3-9 min per generation depending on how many
  candidates reached the expensive later funnel stages (the one Stage-3-reaching candidate took
  ~2m52s end-to-end across its 20-star, 80-evaluation run — about 2.15s/evaluation including
  subprocess spawn + fresh numpy/scipy/pandas/astropy import overhead per sandbox call, well
  under the 300s per-candidate runtime cap).

**Interpretation:** given the real bugs above (missing `time` import, `llm_max_output_tokens` too
tight) ate a large fraction of this run's candidate slots for reasons unrelated to algorithm
quality, this is a genuinely small, underpowered sample (effectively 1 real algorithmic attempt
out of 9 slots) — not strong evidence that LLM-guided search *can't* beat BLS here, just that this
particular run didn't produce a confirmed win. Combined with the pre-existing champion-promotion
statistical-power caveat (8 validation stars, fixed seed, 1/16 resolution — see README
Limitations), the honest read is: the harness works end-to-end, the one real attempt was a
reasonable, well-motivated hypothesis that didn't pan out, and a real answer to the core
hypothesis needs a larger `--population`/`--generations` run now that the token-truncation and
allowlist bugs are fixed, not a re-interpretation of this run's small sample.

**No negative findings against the harness/sandbox design itself** — the security-relevant fixes
were all caught before or during this same session (adversarial review pre-build, test suite
during build, live run for the two remaining live-only bugs), and none required weakening any
actual security boundary; the `__class__` fix strictly reduces false positives without reducing
coverage.

**Next:** A larger run (`--population` and/or `--generations` increased) to get a real read on the
core hypothesis, now that the two budget-wasting bugs are fixed. `evaluate-holdout` for the
eventual frozen finalist. Milestone 4 (dashboard, full SQLite entity list, ~200-500 star default
dataset, FPR-gated metrics) per the spec's own staging.

## 2026-08-21 — Dial-tuning pass on `evolve`: two more live bugs, a critical self-review, and a dataset expansion

**Scope:** Following the Milestone 3 entry above, a `--population 5` run surfaced two more real
bugs live, and a deliberately critical self-review (prompted by the question "do we risk losing
possible progress due to possibly arbitrary imposed restrictions?") found several sandbox/funnel
policies that were tighter than justified. All were fixed and turned into explicit, documented
config dials rather than silently changed defaults.

**Bugs found live (same "test for real" pattern as the Milestone 3 entry):**

- `sandbox/worker.py`'s pre-import list was a fixed guess (`numpy`, `scipy`, `pandas`,
  `astropy.stats`, `astropy.timeseries`) rather than derived from what a candidate actually
  imports. `import scipy` alone does not load `scipy.signal` -- every candidate in a generation
  that reached for `scipy.signal.savgol_filter` (the obvious first detrending idea, and it was
  the *first* idea 4 different candidates converged on independently) got a spurious
  `SandboxViolation` on that submodule's first-ever import happening after neutering. A fixed
  list is fundamentally whack-a-mole (this is the second time it bit, after `time`). Fixed
  properly this time: `_pre_import_candidate_modules` now AST-parses the candidate's own source
  and pre-imports whatever it actually references, at its exact dotted path, before neutering --
  eliminates the whole class of bug rather than patching one more entry.
- `evolution/funnel.py`/`loop.py`'s error-persistence fix from the Milestone 3 entry only covered
  the case where `recall_by_case` was completely empty (Stage 0 rejections). A live candidate hit
  a variant: Stage 2 succeeded (producing real records) and Stage 3 then crashed -- the crash
  reason was silently dropped again, in a different way, and the logged `recall_score` was
  actually just the carried-over Stage 2 score, misleadingly presented as a Stage 3 result. Fixed
  by checking `stage_reached not in recall_by_case` (catches both cases) instead of `not
  recall_by_case`. Immediately paid off: the very next live crash (a genuine 20s-per-star timeout
  on one candidate's weak case) was diagnosable directly from the database instead of requiring a
  manual re-run.

**Critical self-review, prompted by an explicit "assess critically, don't just agree" ask, found
three more restrictions that were tighter than justified -- not security bugs, but design choices
that risked discarding real candidate ideas for reasons unrelated to algorithm quality:**

1. **`sklearn` was missing from the import allowlist for no security reason.** The project spec
   explicitly lists scikit-learn as a dependency and asks for "ensemble strategies" and
   "materially different approaches" -- every candidate so far had converged on BLS-plus-
   detrending variants, plausibly in part because nothing structurally different was reachable.
   Added `sklearn`, `collections`, `functools` to `sandbox/validate.py`'s allowlist and told the
   LLM about it in the system prompt.
2. **Every stage had zero crash tolerance, not just Stage 1.** Stage 1's zero-tolerance is
   correct (it's an explicit smoke test -- "detect crashes, reject catastrophically bad
   detectors" per the spec). Applying the same policy to Stage 2 (9→20 stars) and Stage 3 (8→14)
   meant a candidate that was robust on all but one star got fully discarded for a single
   edge-case crash, unlike how `benchmark-baseline` treats individual star failures as isolated
   for the baseline itself. Fixed: Stage 2/3 now score an individual crash as `not_recovered`
   (functionally correct -- a crash means no detection) and only reject the whole candidate if the
   crash rate for that stage exceeds `funnel.max_crash_fraction` (new dial, default 0.5).
3. **The repair-retry count (1) and the file-access policy (block everything) were both
   arbitrary-ish choices that turned out to have real costs.** `llm_max_repair_attempts` is now
   a `budgets.yaml` dial (raised default to 2) instead of a hardcoded single retry. The file-access
   policy change was bigger and is covered separately below.

**The file-access policy change is the most consequential fix this session, and it's a genuine,
disclosed security tradeoff, not a pure improvement.** Testing `sklearn` end-to-end (per fix #1
above) immediately broke: `IsolationForest.fit()` internally calls
`importlib.metadata.entry_points()` (via its `narwhals` dependency, checking if the input might be
a dataframe), which reads the package's own `entry_points.txt` via `io.open` on *every* call --
completely benign, unrelated to any candidate action, but exactly the function the sandbox had
unconditionally blocked. Discussed explicitly with the user before changing it (three options: 
keep the full block and patch around sklearn specifically; switch to a path-based allowlist
restricting reads to site-packages/stdlib; or switch to a mode-based policy blocking writes but
allowing reads). Chose the last: `os.open`/`io.open`/`builtins.open` are now write/append/create/
truncate-blocked, not read-blocked. Reasoning: the path-patching approach is the same whack-a-mole
class that already cost real time twice this session (`time`, then `scipy.signal`) -- any other
library doing similar internal metadata/config/cache access (matplotlib's font cache, joblib's
memory cache, more of sklearn's own ecosystem) would hit the same wall, discovered one live-run
failure at a time. The accepted residual risk (a candidate could now read arbitrary files it can
guess the path to) is real but bounded: candidate code is never given any actual filesystem path
(only `time`/`flux`/`flux_err` arrays), so exfiltrating a specific file requires guessing its path
blind, and even a successful read can only smuggle data out through `DetectionResult.metadata`,
capped at 2KB of primitive values -- not a channel for a real file's contents at meaningful scale.
Destructive operations (write, delete, rename, execute, network) remain fully blocked; this was
never a defense against those. `README.md`'s Sandbox security model and Limitations sections were
rewritten to state this plainly rather than leave the earlier (now inaccurate) "closes arbitrary
file reads too" claim standing.

**Dataset expansion, prompted by a direct cost/benefit question ("what's the real cost of adding
more stars -- API cost, compute, or both?"):** established that star count is decoupled from LLM
API cost (driven only by population x generations x (1 + repair attempts)) but scales compute/
wall-clock roughly linearly, and interacts directly with `max_candidate_runtime_seconds` (a fixed
budget, not one that scales with dataset size automatically). Expanded `configs/smoke_dataset.yaml`
from 24 to 50 stars, sourced via the same NASA Exoplanet Archive TAP methodology as the original 24
(confirmed TESS-discovered planet hosts, widened from `disc_year < 2020` to `disc_year <= 2020` to
get enough new entries) -- 26 new stars, all downloaded successfully on the first `prepare-data`
run (50/50, 0 failures). New splits: 20 dev / 14 validation / 16 holdout (up from 9/8/7) -- the
original 24 stars kept their exact prior split assignment, confirming the split-hashing design
decision from Milestone 2 (`assign_split` is a pure function of `(seed, tic_id)`, independent of
dataset order/size) actually holds under a real dataset growth, not just in theory. Validation
resolution nearly doubled (8→14 stars). Raised `max_candidate_runtime_seconds` from 300 to 600
(a full-funnel candidate now touches ~41 stars x 4 cases = ~164 evaluations vs. ~80 before, at the
~2.15s/eval measured rate that's ~6 min not ~3). Recalculated `min_champion_margin` from 0.0625
(1/16, "one star's worth of swing" at n=8) to 0.0357 (1/28, the same design intent at n=14) --
leaving the old value unchanged after growing the dataset would have silently made promotion
stricter than originally intended, not just more statistically resolved.

**All of the above are still judgment calls, not fully calibrated against real noise-floor data on
this dataset** -- `configs/funnel.yaml`, `configs/budgets.yaml` now say so explicitly in their
header comments. The point of this session wasn't to arrive at "correct" values, it was to turn
every one of these into an explicit, documented, reasoned dial instead of an implicit, untested
assumption baked into the code.

**Next:** a live run against the expanded 50-star dataset with all of the above fixes in place --
results to be appended once it completes.

**External review, filtered critically:** a second model was asked what it thought of this
process (given only a one-line description, not the actual code) and suggested several things --
reviewed against what's actually implemented rather than accepted at face value. Most of it
turned out to already be standard practice here (injecting into real light curves rather than
synthetic noise -- a Milestone 1 design requirement, not a gap; harmonic-aware recovery
classification via `classify_recovery`; correlated/red noise and stellar variability, which come
free from injecting into real data) or already on our own documented limitations list
(FPR-controlled recall/ROC-PR, eccentric orbits -- explicitly deferred in the original spec, not
overlooked). One suggestion was genuinely new and worth keeping: **grazing transits (impact
parameter b > 0.8)** are a real, currently-untested failure mode directly relevant to the core
hypothesis -- V-shaped, short-duration transits that plausibly mimic stellar variability and are
exactly the kind of ambiguous signal a better algorithm might handle better than BLS.
`injection/sampling.py` currently hard-restricts `b` to `[0, 0.5]` (deliberately non-grazing, per
Milestone 2's adversarial review, to avoid ambiguous/zero-depth geometry corrupting automated
scoring). Adding a grazing/very-weak difficulty tier would need real rework of the
validity-check/rejection-sampling logic (not just widening a bound), so it's future-milestone
scope, not a quick add -- logged here rather than acted on.

**Clarification worth recording precisely, prompted by a direct question ("are we determining if
an algo is better by speed, accuracy, or some matrix?"):** `evolve`'s only promotion metric,
`recall_score`, is accuracy-only (mean of weak+moderate recall on the validation split), gated by
a runtime pass/fail cutoff, not a combined speed+accuracy score and NOT false-positive-aware.
Concretely: the no-injection control case's top BLS score is recorded as diagnostic data only,
never compared against a threshold or folded into `recall_score` -- meaning nothing in the current
promotion logic would penalize a candidate that games recall by becoming more trigger-happy
(reporting high-confidence candidates regardless of whether a real signal is present). This is the
same FPR gap already listed in Limitations, but stated here in its sharpest, most concrete form
(a specific gaming vector, not just "no FPR metric yet") because it changes how any future
"champion beat baseline" result from `evolve` should be read: as "recovered more weak/moderate
transits," not as "is a better detector," until FPR gating exists to close this gap. Added to
README's Limitations in the same words.

## 2026-08-21 — Within-generation concurrency for `evolve`

**Scope:** the `population` candidates within a generation were running strictly sequentially
(one LLM call + one full funnel evaluation at a time), leaving an obvious win on the table --
they're independent of each other (each proposed against the same fixed champion, only compared
against siblings after all finish). Generations themselves are NOT parallelizable this way
(generation N+1's prompt depends on generation N's actual promotion decision), so this is scoped
specifically to within-generation candidate dispatch, via a `ThreadPoolExecutor` bounded by a new
`max_concurrent_candidates` dial (default 4, sized for this machine's 8 logical CPUs with
headroom for MAST network calls and OS overhead).

**Two real thread-safety fixes were required, not just wrapping the loop in an executor:**

- `EvolutionStore`: sqlite3 connections aren't safe for concurrent use across threads by default.
  Opened with `check_same_thread=False` + WAL mode, every public method now holds an internal
  lock for its full read-modify-write. Verified with a dedicated test: 16 threads each inserting
  a candidate + metrics + LLM call concurrently, confirming no lost writes.
- `BudgetTracker`: without changes, concurrent candidates could all pass
  `check_before_llm_call`'s "not over budget yet" check before any of their cost was actually
  committed to the store, overshooting `max_llm_calls_per_generation` by up to
  `max_concurrent_candidates` calls' worth instead of one. Fixed with a reserve/release pattern:
  the worst-case cost/call-count is reserved (under a lock) the moment the check passes, and
  released once the real cost is committed via `store.insert_llm_call`.

**A genuine concurrency bug was caught by the test suite itself, not a live run -- the reserve/
release ORDER matters and is easy to get backwards.** The first version of the concurrency test
released the reservation *after* committing the real cost (`insert_llm_call` then
`release_reservation`), matching what seemed like the obvious "do the work, then record it, then
release" order. That's wrong: it creates a window where the same call is counted TWICE
simultaneously (once as a still-active reservation, once as a newly-committed row), inflating
`calls_so_far` for any other thread checking during that window and causing spurious rejections
well before the real limit. With 8 threads racing for 5 slots, only 3 ever got through. The
production code in `loop.py` already had the correct order (release before commit, not after) --
the bug was isolated to the test's simulation of that order being backwards, but it's exactly the
kind of subtle ordering mistake that would have been very easy to introduce in the real code too,
and the fix (and the reasoning for why the order matters) is now captured in both the code comment
and the test itself as a regression guard.

**Design choice, given explicit "don't over-engineer the budget precision, we're talking a couple
bucks a generation" guidance:** the reserve/release scheme is deliberately simple, not a fully
strict distributed-budget system -- a brief under-count window is possible (erring toward
allowing slightly more than the exact limit, never toward silently blowing past it by a lot), which
is the acceptable direction to be imprecise in given the stated low stakes.

**Expected effect on future runs:** a generation that used to take ~6-9 minutes (mostly LLM
call latency + sequential funnel evaluation) should drop to roughly ~2-3 minutes at concurrency 4,
bounded by whichever single candidate takes longest, not the sum of all of them. Not yet confirmed
against a live run -- next live run will be the first real-world test of this.

**Next:** run `evolve` live again with concurrency enabled to confirm the expected wall-clock win
and that nothing about real Anthropic API latency/response variability breaks the reserve/release
assumptions under genuine (not simulated) concurrency.

## Future-milestone idea: "blind/discovery mode" (not scoped, not started)

Prompted by a question about whether the project has a "eureka threshold" -- could `evolve`'s
detector ever claim to find a real, previously-undiscovered transiting planet, not just recover
one we already know about?

Under the current design, no, and not by accident: every benchmark (`benchmark-baseline`,
`evolve`'s funnel) runs on stars chosen specifically *because* they already have a confirmed,
published planet (the smoke dataset is built from `disc_year <= 2020` confirmed discoveries). The
whole scoring methodology is injection-recovery -- we plant a synthetic signal on top of a real
light curve and check whether the detector finds the signal we planted. Ground truth only exists
because the star's status is already known going in. A detection on one of these stars is recovery
of a planted signal, never a discovery, no matter how good the detector gets.

A genuine discovery capability would need a structurally different mode: run the detector *blind*
against real, un-vetted light curves with no injected signal and no known answer, flag candidate
signals above some significance threshold, and hand those off for actual astronomical vetting
(independent follow-up photometry, radial-velocity confirmation, etc. -- confirmation this project
has no ability to do itself). That's a search/discovery pipeline, not a recall-benchmarking
harness, and it's a meaningfully different system from what `evolve` is today (different inputs,
no ground truth to score against, different notion of "success," and a real false-positive-rate
requirement since a blind claim without FPR control is close to worthless).

Not scoping this now -- flagging it as a distinct, much later possibility if the project ever
wants to move from "does our detector generalize better than BLS" to "did our detector find
something real." Would need its own milestone, its own success criteria, and explicit FPR
handling (itself still an open gap in the current recall-only scoring -- see the note above on
`recall_score` not being FPR-aware).

## Duplicate-candidate detection dial

Prompted by a question about what actually stops a candidate from being reused/re-proposed across
generations. Answer at the time: nothing did, structurally -- every candidate is a fresh LLM call,
so there's no code path that copies a prior candidate wholesale into a new generation. But there
was a real gap underneath that: no dedup check existed, and `summarize_recent_candidates` only
shows the last 5 candidates, so the LLM proposing an exact repeat of something tried many
generations earlier would go undetected and burn a full funnel run (minutes of wall-clock) for
zero new information.

Added `Budgets.skip_duplicate_candidates` (default `true`). Exact-match only: source is
whitespace-stripped and SHA-256 hashed, checked against a set seeded from every `source_code`
already in the store (so it also catches a repeat against an *earlier run* sharing the same DB
file, not just the current process) plus every candidate hash seen so far in the current run,
including concurrently-running siblings in the same generation (checked/inserted under a lock so
two identical concurrent proposals in the same generation can't both slip through). A duplicate
is persisted with status `skipped_duplicate` -- keeps the lineage/candidate_id, never runs the
funnel, never gets a score.

Deliberately did NOT do fuzzy/AST-level similarity detection. That would need its own tuned
threshold, and the failure mode of a too-loose threshold (skipping a genuinely different candidate
because it superficially resembles an old one) is worse than the failure mode of a too-strict one
(occasionally missing a near-duplicate that isn't byte-identical) -- exact match after whitespace
normalization is the safe minimal version of this feature, matching the session's broader
"tunable dial, not a clever heuristic" pattern.

Verified via two new tests in `test_evolution_loop.py`: a provider that always returns identical
source confirms the funnel only actually runs once across `population=3`, with the other two
persisted as `skipped_duplicate`; a second test confirms `skip_duplicate_candidates=false` is a
real escape hatch (funnel runs for all 3). Existing tests needed `FakeLLMProvider` updated to vary
its returned source per call -- they were unknowingly relying on every call returning identical
canned source, which the new dedup logic now correctly collapses into one evaluated candidate,
breaking assertions that expected each proposal to be independently scored.

## Live-run concurrency validation notes

First live run with concurrency enabled (`population=5`, `generations=3`) surfaced a real anomaly:
the final summary reported `candidates_tried=0` for generation 1, despite the SQLite store
clearly containing 4 real candidates from that exact run (matching total cost/call count), 3 of
which reached a terminal stage (two `stage3`, one `rejected_at_stage1`). `candidates_tried` is
computed as `sum(1 for r in results if r.candidate_id is not None)` -- a candidate only reaches
`_evaluate_one_candidate`'s final return with a real `candidate_id` after fully completing
`store.insert_candidate` through `store.update_candidate_status`, so this shouldn't be reachable
with real persisted candidates in the DB.

Attempted to reproduce with a smaller, cheaper debug run (population=3, tight $5/6-call budget,
temporary debug logging of the raw `results` tuples) -- it did NOT reproduce; `candidates_tried=3`
matched reality exactly. At the time, concluded this was an unexplained, real-API-timing-dependent
anomaly not worth chasing further. **That conclusion was wrong** -- see below.

## Root cause found: per-generation call budget leaked across separate `evolve` invocations

A third live run (started to validate the new duplicate-candidate dial) reproduced the exact same
symptom -- `candidates_tried=0`, zero candidates evaluated, exactly 10/10 LLM calls burned before
any candidate completed. This time the DB was inspected directly: the "new" run's `llm_calls`
rows were byte-identical to the *first* live run's, timestamps included (02:42-03:25, over an
hour before this third run started). The debug run that failed to reproduce the bug had used
`--cache-dir .cache/meridia_debug` (a fresh DB); the two live runs that hit it both used the
default cache dir, sharing the same persistent `evolve.db`.

The actual bug: `BudgetTracker.check_before_llm_call` enforces `max_llm_calls_per_generation` via
`store.total_llm_calls_this_generation(generation)`, which counts every `llm_calls` row ever
inserted with that generation number -- across *every* `evolve` invocation that has ever used this
DB file, not just the current one. Every invocation restarts its own generation counter at 1, so a
second invocation against the same cache dir inherits whatever generation-1 spend a completely
unrelated prior invocation already used, and can be budget-denied before making a single real
call. This wasn't a concurrency race at all -- it reproduced identically whether population was 5
or 3, and had nothing to do with real API timing; it was a plain scoping bug that just happened to
only surface with the shared default cache dir, which is what every live run that night used.

**Fix:** added a `run_id` (a `uuid4` generated once per `run_evolution()` call) to the `llm_calls`
table via an idempotent `ALTER TABLE` migration (existing DBs predate the column), and scoped
`total_llm_calls_this_generation` to `(generation, run_id)` when a run_id is given.
`BudgetTracker` now takes an optional `run_id` and passes it through. The DB itself intentionally
stays shared/persistent across invocations -- that's what makes cross-run duplicate-candidate
detection and full lineage possible -- only the per-generation *call-count budget* needed
per-invocation scoping. `max_external_spend_usd` was deliberately left as a lifetime-cumulative
check across the whole DB; its own docstring ("raise a value explicitly and re-run to continue
past a stop") reads as an intentional total-experiment ceiling, not a per-invocation one, and nothing
found so far calls that into question. Added a regression test
(`test_second_run_sharing_a_store_does_not_inherit_first_runs_generation_budget`) that runs
`run_evolution` twice against the same store with a call cap sized for exactly one run's worth of
calls, confirming the second run isn't blocked by the first's usage. Full suite: 92/92 passing.

**Lesson for next time:** when a live-run anomaly doesn't reproduce in a smaller repro, check
whether the repro actually matches the failing run's *environment* (same DB/cache dir), not just
its population/budget parameters -- the debug run's fresh `--cache-dir` was silently the one
variable that mattered, and treating "didn't reproduce" as "can't reproduce, drop it" nearly let a
real, deterministic bug ship as a shrugged-off flake.

## Funnel wall-clock reduction (3 dials)

With `evolve` genuinely working live, the next question was practical: a candidate reaching
stage3 costs roughly 150 sandboxed subprocess evaluations, dominating wall-clock. Scoped three
levers to cut this without weakening what the funnel proves, then ran the plan through
`plan-critic` before building -- worth doing even though the ideas felt obviously right, per the
project's own "adversarial review before building" workflow step.

Review found two real gaps that would have silently broken existing tests, and one tradeoff that
was underscoped:
- Original draft skipped both `easy` and `control` before stage3. Review pointed out `easy` feeds
  `monotonicity_warning`, which already caught a real candidate bug, and most candidates never
  reach stage3 -- so disabling `easy` early would have removed that bug-catcher for the majority of
  every run for a marginal extra eval saved. Revised to skip only `control` (`FunnelConfig.
  skip_control_before_stage3`), which has no equivalent proven value.
- Original draft planned a separate `star_cache.py` module for the new prepared-star cache. Review
  found every test in `test_funnel.py` monkeypatches `download_light_curve`/`clean_light_curve`/
  `sample_base_params` directly on the `funnel` module -- a separate module with its own imports
  would silently stop honoring those patches. Fixed by implementing `_PreparedStarCache` inline in
  `funnel.py`, calling those functions through the same module-level names tests already patch.
- Named two precision regressions from batching star/case evaluations
  (`max_concurrent_evaluations_per_candidate`) that the original draft left implicit: runtime-budget
  overshoot bound widens from "one eval" to "`batch_size - 1` evals," and stage1's first-crash
  fast-reject can run a few extra evals before aborting. Both bounded by the (small, default 2)
  batch size and now documented explicitly rather than discovered later as a surprise.

One thing the review flagged as a required prerequisite turned out to be less work than expected
on closer analysis during implementation: `test_funnel.py`'s `_make_indexed_crash_sandbox` fake
crashes by call-order index, which review worried would break under concurrent dispatch. On
inspection, the tests that use it only assert on aggregate crash *count/ratio* within a stage, not
on which specific star/case crashed -- and stage boundaries stay strictly sequential even with
intra-stage batching, so the total crash count per stage is unaffected by reordering. The actual
fix needed was much smaller: the fake's shared call counter wasn't thread-safe (`counter["i"] += 1`
without a lock), which real concurrent dispatch would race. Added a lock; no test redesign
required. Worth noting as a case where the review correctly flagged risk in an area, but the
specific mitigation it anticipated wasn't quite the mitigation actually needed -- verifying against
what the tests actually assert (not just what they superficially look coupled to) found a simpler,
equally-correct fix.

Also found while building: `ThreadPoolExecutor.map` preserves input order in its results (it
parallelizes execution, not the result ordering), so the "row order becomes batch-dependent" caveat
from the plan turned out to be moot in practice -- rows still come back in star/case enumeration
order. Left the caveat in the code comment anyway since it's still true that nothing *guarantees*
this if the implementation changes (e.g. to `as_completed`), and `recall_by_case`'s groupby is
order-independent regardless.

Full suite: 99/99 passing, run 3x to check for concurrency flakiness (none observed) after adding
dedicated tests for: case-battery filtering (dial on/off, exact eval counts), star-cache reuse
across stage1/stage2 within one candidate and across two candidates sharing one instance, and
concurrent-evaluation correctness (no lost/duplicated rows vs. the sequential baseline, crash-rate
still computed correctly under concurrency, runtime budget still bounded).

**Live before/after wall-clock verification (completed):** ran the identical shape
(`--generations 1 --population 3`, same dataset) before and after these three changes.
Pre-change: generation 1 start-to-finish ~15 min (04:01:40-04:16:43). Post-change: ~6 min
(04:36:58-04:42:59) -- roughly a **60% wall-clock reduction**, better than the ~40-50% reasoned
estimate. All 3 candidates in the post-change run reached stage3 (recall_scores 0.393, 0.5,
0.393); best tied baseline exactly, no promotion -- consistent with correct scoring behavior, not
a regression introduced by the optimizations.

One candidate in that run (id 9) was a genuinely interesting result worth a separate note: it used
robust median-filter detrending + depth-SNR-weighted peak reranking (`score = power * (1 +
depth/depth_err)`) instead of raw BLS power, plus local fine-grid refinement around top peaks. It
tied baseline recall_score (0.5) exactly, but the per-case breakdown shows why: moderate recall
dropped (78.6% vs. baseline's ~85.7%) while weak recall rose (21.4% vs. ~14.3%) -- a real,
opposite-direction tradeoff that exactly canceled out under the mean(weak, moderate) scoring
formula. By the project's own originally-stated primary objective ("maximize weak-transit
recall" specifically, not the averaged score), this candidate is arguably an improvement that the
current promotion metric can't see or reward. Concrete, live instance of the FPR/scoring-gap
limitation already tracked -- depth-SNR-weighted reranking looks like a promising direction
specifically for the weak regime and may be worth a dedicated look if/when scoring is revisited.

## 2026-08-21 — Statistical resolution of the promotion decision (Levers 2+3)

**Motivation:** flagged that the 50-star smoke dataset might not give `evolve` enough statistical
resolution to trust promotion decisions -- `min_champion_margin` (0.0357 = 1/(2x14)) is literally
"one validation star's worth of net improvement," the smallest change the design could express.
Digging further found a deeper issue than raw star count: every generation evaluated against the
exact same fixed injection seed (42 by default), so a candidate was tested against one static
answer key for the whole run, not a distribution -- closer to hill-climbing a fixed target than
measuring generalization. Planned as 3 complementary levers; this entry covers the first two
(built and validated on the current 50-star dataset), with dataset expansion (Lever 1) deferred.

**`plan-critic` review found a real blocker before building:** the original draft didn't account
for the generation-0 BLS baseline champion, seeded via `run_baseline_benchmark` on a single seed
with no `seed` column on its output -- a completely separate code path from `run_funnel`. As
drafted, generation 1's paired significance test would have had nothing valid to compare a
multi-seed candidate against. Fixed by calling `run_baseline_benchmark` once per stage3 seed for
the validation split specifically (dev split stays single-seed, matching candidates' single-seed
stage2), tagging each pass's output with a `seed` column, and concatenating -- reuses
`run_baseline_benchmark` completely unmodified, since it already returns per-row
`tic_id`/`case`/`status`.

**Lever 2 -- `FunnelConfig.stage3_injection_seeds` (default 2):** `_run_stage`'s work items became
3-tuples `(entry, case, seed)` for stage3 specifically (stage1/stage2 keep the 2-tuple path,
single ambient seed, via a new `seeds: tuple[int,...] | None` parameter defaulting to the current
behavior). `_PreparedStarCache` needed no redesign -- it was already keyed on `(tic_id,
resolved_sector, seed)`, so multi-seed stage3 is additive cache growth, not a cache bug. Crash
error messages now include the seed (`f"{tic_id}/{case.label}/seed{sd}: ..."`) so two crashes on
the same star/case differing only by seed stay distinguishable without a manual re-run.

**Lever 3 -- paired significance test:** new `context.py::paired_significance_test` pairs
champion vs. candidate stage3 rows by `(tic_id, seed, case)` identity, restricted to weak+moderate
(what actually drives `recall_score`), and runs `scipy.stats.binomtest` (McNemar's exact form) on
discordant pairs -- no new dependency, `scipy` was already a project dependency. Promotion now
requires margin AND significance. `min_champion_margin`'s framing was corrected from "one star's
worth" to "one evaluation item's worth" (0.0357 -> 0.0179 for n=14 validation stars x 2 seeds) --
multiple seeds on the same star are additional evaluation items, not independent new stars, and
reusing the old phrasing verbatim would have silently misstated what the number means, the same
failure mode the original 1/16->1/28 dataset-expansion migration comment had already warned about.

**Test friction (expected, not a bug):** three existing promotion/lineage tests
(`test_evolution_loop.py`) used a synthetic `_passing_funnel_result(score)` helper with no
`stage3_raw_rows` at all -- once promotion started gating on `paired_significance_test`, these
fell through to "zero discordant pairs -> not significant -> never promotes" regardless of score.
Fixed by giving the helper a `all_recovered: bool` parameter deliberately decoupled from the
literal `score` value, letting tests force a full flip against whatever the current champion
pattern is when they need a guaranteed-significant promotion, without needing the recovered
pattern to numerically correlate with the reported recall_score (it doesn't need to for a unit
test of promotion *mechanics*, only for the real pipeline). Also had to fix `_patch_baseline`'s
mock to actually respect the `splits` argument -- previously the mock returned an unfiltered
combined df and loop.py filtered by `split` column itself, but loop.py no longer does that (it now
calls `run_baseline_benchmark` once per split/seed combination directly).

**scipy numpy-bool gotcha:** `binomtest(...).pvalue < alpha` produces a numpy `bool_`, not a
Python `bool` -- `assert result.significant is True` in a naive test failed despite the value
being logically correct, since `np.True_ is True` is `False`. Fixed at the source
(`bool(p_value < alpha)` in `paired_significance_test`) rather than patching every call site/test
that might compare with `is`.

Full suite: 106/106 passing, run 3x to check for concurrency flakiness (none observed) after
adding tests for: the `stage3_injection_seeds` dial's eval-count scaling, stage3 row
tic_id/seed identity, per-seed crash-error diagnosability, and `paired_significance_test`'s
significant/not-significant/zero-discordant/shared-keys-only behavior.

Next: live-verify (a real `meridia evolve` run, not just unit tests) that stage3 eval counts
match `stars x cases x seeds` and that a real p-value shows up in logs for a generation-1 promotion
attempt, then build Lever 1 (dataset expansion 50 -> ~100 stars) once 2+3 are confirmed live.

**Live verification (`--generations 2 --population 3`, 50-star dataset, cost $4.51/38 LLM calls,
exit 0):** confirmed directly against the DB -- candidate 11's stage3 `recall_by_case` shows `n=28`
per case (14 validation stars x 2 seeds, exactly as designed) vs. stage2's `n=20` (single-seed dev
stars, unaffected as intended). Neither generation promoted a new champion -- best candidate score
(0.446-0.5, across a mix of this run's 2 parseable candidates and older DB rows from a prior run
sharing the cache dir) never cleared the baseline's 0.536, so `min_champion_margin` wasn't met and
`paired_significance_test` was never actually invoked live (it's gated behind the margin check --
no margin, no significance call). The gating logic itself is covered by dedicated unit tests
(`test_evolution_context.py`, `test_evolution_loop.py`'s promotion tests), so this is a real,
transparent gap in *live* coverage of that one code path, not a sign it's broken -- worth another
live run if a future candidate actually clears the margin, to see a real p-value logged.

**Found and fixed a real gap while investigating the run's 3 `llm_invalid_output` candidates:**
those candidates persisted NO raw text anywhere (`hypothesis`/`source_code` both NULL for that
status, and `llm_calls` only stores token counts/cost) -- there was no way to see what the LLM
actually returned without re-running and hoping to reproduce the same failure. Same "persist the
actual reason" fix pattern already applied to stage0 rejections and crash errors, just missed for
this failure mode. Fixed: `candidates.raw_response_text` (migration, matching the `run_id` pattern)
stores the LAST repair attempt's raw text (the most-informative one) whenever parsing fails.
Regression test added; full suite 107/107 passing.

**Roadmap reprioritization:** explicit user decision to move Milestone 4 (Streamlit dashboard,
full SQLite entity list, FPR-gated/bootstrap-CI metrics) up to be next, ahead of `evaluate-holdout`
-- no change in scope, just ordering. Updated README's "Next experiments" list and fixed a stale
Limitations bullet that still described the pre-Lever-2/3 statistical weakness (referenced "8
validation stars"/"1/16 resolution"/"same seed reused every generation," all now inaccurate).
Lever 1 (50->100 star dataset expansion) is running in the background as of this entry; see the
handoff file for how to check on/resume it.

## 2026-08-21 — Lever 1 completed: 50 -> 100 star smoke dataset expansion

**Scope:** finish the third lever from the statistical-resolution plan above -- expand the smoke
dataset from 50 to 100 stars so `evolve`'s validation-split resolution actually improves, not just
its multi-seed/paired-test machinery.

**Dataset selection:** 50 new TIC IDs queried live from the NASA Exoplanet Archive TAP API
(`disc_facility like '%TESS%'`), deduplicated against the existing 50, earliest-discovered-first
(all of `disc_year=2020` then `disc_year=2021` sorted by hostname). `configs/smoke_dataset.yaml`
expanded and committed in a prior session; this entry covers finishing the run and downstream
recalibration, which was explicitly paused mid-download and resumed here (see handoff file, now
superseded by this entry).

**`prepare-data` resumed and completed clean:** 100/100 stars OK, 0 failed (incremental/idempotent
as expected -- only the 50 new stars actually needed downloading, the original 50 were already
disk-cached). New split: 42 dev / 27 validation / 31 holdout (was 20/14/16).

**Split-stability verified directly, not just trusted:** diffed the new manifest against a
pre-expansion backup of the old one -- all 50 original TIC IDs present with byte-identical `split`
values in both. Confirms the design invariant (`data/splits.py`'s split assignment is a pure hash
of `(seed, tic_id)`, so appending new stars can't reshuffle existing ones) actually held in
practice, not just in theory.

**`min_champion_margin` recalibrated again:** `1 / (2 x n_validation_stars x stage3_injection_seeds)`
= `1 / (2 x 27 x 2)` = **0.00926** (was 0.0179 for n=14). The plan's rough pre-run estimate (~0.0089,
assuming a 0.5/0.25/0.25 split on 100 stars) was close but not used directly -- recalculated from
the real post-download validation count instead, per the same "don't trust the estimate" caution
used for Levers 2+3.

Full suite: 107/107 passing, run 3x (no flakiness) -- expected no impact since funnel/loop tests use
a synthetic manifest, not the real dataset, and none was observed.

**Deferred (not done in this entry):** a live `evolve` run on the new 100-star dataset for a real
before/after comparison against the 50-star baseline result above -- optional per the original
plan's Verification step 3, not required to consider Lever 1 itself done. README's "Statistical
resolution" section and Limitations bullet updated to the new star counts/margin; the
"multi-seed/larger-validation" deferred item removed from "Next experiments" now that all three
levers are complete.

## Open concern: novelty-pressure on the LLM is weak (flagged during Milestone 4 work, not fixed)

**Context:** while building Milestone 4's dashboard, a live verification run's flow prompted a
direct question -- given the project's whole premise is discovering genuinely novel detection
algorithms, how strong is the actual mechanism pushing the LLM away from repeating itself? User's
assessment on review: the current mechanism is "incredibly anemic... kind of a joke considering
what this project is actually trying to do." Logging the concrete state so a future session can
act on it without re-deriving.

**What exists today (two real but weak levers):**
1. **Exact-duplicate tracking** (`budgets.skip_duplicate_candidates`, `loop.py::_hash_source`):
   sha256 of stripped source, checked against every candidate ever written to this DB file
   (`store.get_all_source_code()`). A repeat is persisted as `status='skipped_duplicate'` with its
   hypothesis/source intact -- real, structured, queryable tracking, not just a log line.
2. **Prompt-level novelty instruction** (`llm/prompts.py::build_generation_prompt`, lines 90-107):
   every generation prompt includes `summarize_recent_candidates(store, 5)` (last 5 candidates'
   hypothesis + status, including `skipped_duplicate` ones) under the instruction *"avoid
   repeating failed ones without a new hypothesis for why they'd work now."* Separately, every
   `explore_every`-th generation (default 3) forces `explore=True`, swapping in *"propose a
   MATERIALLY DIFFERENT detection strategy... not a small parameter tweak"* instead of the default
   incremental-refinement framing.

**Concretely why this is weak:**
- **Exact-hash dedup only.** A trivial rewrite (renamed variable, reordered lines, same
  algorithm, cosmetically different formatting) sails through completely undetected -- there is no
  fuzzy/AST-level/semantic similarity check anywhere in the pipeline. Given an LLM's tendency to
  produce near-identical restatements of the same idea, this is very likely the dominant form of
  repetition in practice, and it is currently invisible to both the dedup system and the dashboard.
- **5-candidate window is short and non-adaptive.** A duplicate (or near-duplicate) of something
  proposed 6+ candidates ago falls out of `summarize_recent_candidates`'s context entirely and can
  be silently re-proposed with no signal it was already tried.
- **No closed feedback loop.** Duplicate/near-duplicate rate is not tracked as a signal that
  changes anything -- there's no mechanism like "N duplicates in a row -> force explore mode next
  generation" or "surface a running tally of distinct hypothesis clusters tried so far." The
  current design is static per-prompt text, not an adaptive pressure that responds to observed
  repetition.
- **`explore_every` is time-based, not repetition-triggered.** It fires on a fixed cadence
  regardless of whether the last several generations were actually diverse or all minor variations
  of the same idea -- it can't respond to an actual novelty drought, only a scheduled one.

**Candidate directions for a future pass (not scoped/decided, just captured for review):**
- A cheap first step: surface duplicate-rate (and, if added, near-duplicate-rate) as an explicit
  dashboard metric (Milestone 4's `generations`/`candidates` tables already make this a trivial
  query) -- visibility alone would let a human judge whether this is actually a problem in
  practice before investing in a fix.
- A fuzzy-similarity check beyond exact hash (e.g. AST-normalized diffing, or embedding-based
  hypothesis-text similarity) to catch near-duplicates, not just byte-identical ones.
- Explicitly tracking and surfacing a running list of "hypothesis clusters already tried" (not
  just the last 5 candidates) in the prompt, so novelty pressure has the whole run's history to
  reason against, not a 5-item sliding window.
- An adaptive escalation: e.g. widen the "recent candidates" window or force `explore=True` after
  K consecutive duplicates/near-duplicates, rather than only on a fixed generation cadence.

This is explicitly a separate research question from Milestone 4 (dashboard visualization) and
was NOT implemented as part of this work -- captured here per user request so it isn't lost.

## FPR-gating decision: deferred pending real signal, not a threshold guess (post-Milestone 4)

**Context:** with FPR now visible in the dashboard (display-only, per Milestone 4's plan), the
natural next question is whether to make `loop.py`'s promotion logic actually gate on it -- right
now a candidate can be promoted purely on recall margin/significance while being just as
trigger-happy (or worse) than the champion it replaces. The one live-verified `evolve` run so far
showed **100% FPR for both baseline and champion** -- i.e. every control (no-injection) case
produced a spurious top candidate.

**Decision: do not build a gate yet.** One run's control-case sample (a handful of rows) is not
enough to tell whether 100% FPR is a persistent, dataset-wide property of the current
BLS-baseline/candidate detectors, or a fluke of this specific small sample. Picking a gating
threshold (or a "no FPR regression vs. champion" rule) off one data point would be fitting the
mechanism to noise rather than to real behavior -- explicitly the failure mode being avoided here.

**Plan instead:** run several more `evolve` generations first (now unblocked -- dashboard/schema
work is done, so per-generation FPR is directly visible without extra instrumentation) and look at
the FPR distribution across a real spread of candidates/generations before deciding: (a) whether
FPR is consistently ~100% (which would suggest the *scoring metric itself* needs rethinking, not
just a promotion gate -- see the existing Limitations discussion of `recall_score` not being
FPR-aware), (b) what a sane gate shape would even be (hard cap vs. no-regression-vs-champion vs. a
combined recall/FPR score), if a gate turns out to be warranted at all.

Not implemented as part of this entry -- captured so the next session doesn't have to
re-re-derive the reasoning for holding off.

## FPR metric-definition bug found and fixed (supersedes the "wait for more data" framing above)

**Two more `evolve` runs** were done specifically to gather the FPR distribution the entry above
called for. Result: **100% FPR on every single generation of both runs**, regardless of which
candidate was champion. That is not the small-sample noise the prior entry hypothesized -- it's
mathematically guaranteed by the old metric's definition, and no amount of additional data would
ever have shown anything different.

**Root cause:** `false_positive_rate` (`evolution/context.py`) counted a control row as a false
positive whenever `top_score is not None`. `BLSDetector.detect()`
(`detectors/baseline/bls.py`) unconditionally returns its top-N BLS-periodogram peaks with no
significance/SNR/p-value gate -- a periodogram over pure noise still has a highest peak, so
`top_score` is essentially never `None` for any real input. The metric was an existence check
("did it output *a* number"), not a signal-vs-noise comparison, so it was structurally guaranteed
to read ~100% regardless of detector quality.

**Fix (display-only, does not touch promotion logic):** FPR is now computed relative to each
candidate's own demonstrated recovery floor -- the lowest `top_score` among that same row set's
genuinely-recovered (`status in {"exact", "harmonic"}`) injected (weak/moderate/easy) rows. A
control row only counts as a false positive if its `top_score` meets or exceeds that floor. If
the candidate never recovered anything, FPR is `None` (undefined), not `0%`. Parameter-free --
no new tunable threshold, reuses only data already captured in `stage3_raw_rows`.

**Still deferred:** whether/how to gate promotion on FPR (the decision in the entry above) is
completely unaffected by this fix -- this only corrects what the displayed number means. That
decision should now be made against a *meaningful* FPR distribution rather than the old
always-100% one.

**Superseded 2026-08-24:** FPR gating was wired into promotion in PR #43 -- no longer display-only.
See the "FPR promotion gating shipped, then a real archive-sampling gap found and fixed" entry
below for the gating decision itself and a follow-up fix to how gated candidates interact with
archive sampling.

## Runtime-budget regression found while gathering FPR data: `max_candidate_runtime_seconds` never revisited after the 50 -> 100 star expansion

While running `evolve` specifically to gather the FPR distribution called for above (5
generations x 4 population, real live run), every single candidate that reached stage3 failed
with `candidate runtime budget exceeded` -- and `funnel.py`'s stage3-timeout path echoes stage2's
score back into the log line labeled `stage=stage3`, which read as a real (if unimpressive)
validation result but wasn't one. No candidate had a genuine stage3 run in this entire session.

**Root cause:** `max_candidate_runtime_seconds` is a budget shared across stages 1+2+3 for one
candidate. It was raised 300 -> 600 when the smoke dataset went 24 -> 50 stars, with an explicit
comment warning this dial and star count "need to move together." Lever 1 (above) then expanded
50 -> 100 stars and never revisited it -- exactly the failure mode the comment predicted:
stage1+stage2 alone were consuming essentially the whole 600s, leaving stage3 almost no time.

**Fix:** bumped `max_candidate_runtime_seconds` (600 -> 3600) and `max_generation_runtime_minutes`
(60 -> 120) generously rather than precisely recalculated -- explicit user decision, since local
compute is not a constrained resource right now (recalculate properly before a rented-CPU/
500-star run, where it is). Verified live with a 1-generation/1-population run: candidate reached
`stage=stage3 passed=True` with a real score, confirming stage3 now actually completes.

## Champion persistence + baseline benchmark caching across `evolve` invocations

While re-running `evolve` to re-gather FPR data after the runtime-budget fix, noticed two related
issues in `run_evolution` (`evolution/loop.py`): (1) generation 0's champion always reset to the
raw BLS baseline on every invocation, even when an earlier invocation against the same `evolve.db`
had already promoted a better candidate -- multiple invocations were independent restarts, not a
continuing search; (2) the BLS baseline benchmark (a deterministic function of dataset manifest
content + seed + funnel config) was fully recomputed every invocation for zero new information,
costing several minutes each time.

**Plan reviewed via `/plan-review` (plan-critic) before building**, per the project's usual
workflow. Two real issues surfaced and fixed before implementation: `insert_run`'s new params
needed to be appended with defaults, since it's called positionally in 8 existing test call sites
(`test_evolution_store.py`, `test_dashboard_queries.py`) that would otherwise break; and
`BLSDetector`'s own constructor defaults (period range, grid size, etc.) weren't part of the
cache-bust key, a latent staleness hole in exactly the mechanism the fix was designed to prevent.

**Fix:** champion state (source, recall score, dev score, raw validation rows) and the baseline
benchmark result now both persist in `evolve.db` (`baseline_cache` table; `generations` gains
`champion_dev_score`; `runs` gains `manifest_hash`/`funnel_config_hash`) and resume by default on
a subsequent invocation whose dataset manifest, seed, and funnel/baseline-detector config all
match exactly (content-hashed, not just `dataset_name` -- switching `--dataset-manifest` can't
wrongly inherit unrelated state). `--fresh-start` opts out and forces the old always-fresh
behavior. A DB predating this change has `NULL` hashes on old rows, which can never match a real
hash, so old runs are safely invisible to resume/cache rather than wrongly matched. 15 new tests
(6 store-level, 9 loop-level covering cache hit/miss, resume/no-resume across identity changes,
and `--fresh-start`); full suite run 3x (156/156 passing, no flakiness) after the change.

## 2026-08-22 — Archive-selection methodology redesign (Phases 1-4): F(q), behavioral archive, bootstrap+Holm

**Scope:** Full redesign of the selection methodology, replacing (1+1)-style single-champion
hill-climbing with a FunSearch-style behavioral-signature archive, a threshold-matched fitness,
and statistically corrected promotion — per the plan adversarially reviewed by `plan-critic`
before building. Phases 1-4 (everything verifiable with ZERO LLM spend) built, tested, and
committed; Phases 5 (TLS-like positive control + pilot) and 6 (main run + preregistered holdout
endpoint, `docs/ENDPOINT.md`) remain.

**What changed and why:**

- **Fitness:** `recall_score` (unthresholded) is no longer what selection optimizes. New primary
  fitness `F(q)` (evolution/fitness.py) = mean weak/moderate recall counting a detection only if
  its score clears the (1-q) quantile of the candidate's OWN control-score distribution — the
  Hippke & Heller (2019) matched-FPR protocol. This closes the documented gaming vector (recall
  inflation via trigger-happiness; both baseline and champion measured 100% FPR). q=0.10 mid-run.
- **Control realizations:** the adversarial plan review caught that a naive control-seed fan-out
  is a NO-OP (the funnel fed the same cleaned flux regardless of seed → k byte-identical scores).
  Fixed with per-seed 1-day block-scrambled control realizations (evaluation/controls.py),
  realization 0 = the real curve; `stage3_control_seeds: 8`. The gen-0 BLS baseline's control
  rows are produced under the SAME protocol (loop.py::_baseline_control_rows) or its τ would not
  be comparable. A regression test pins the no-op failure mode.
- **Archive (evolution/archive.py):** every stage3-passing candidate is clustered by EXACT
  equality of its behavioral signature (bit-vector of thresholded outcomes over the sorted
  (tic_id, seed, case) universe, scoped by manifest/funnel-config hashes). Shortest source
  represents a cluster; lowest-F cluster evicted at capacity 32; baseline never evicted;
  `reference` entries (the future TLS-like control) never sampled as parents. Novelty pressure is
  now structural — behaviorally-identical rewrites land in the same cluster regardless of code.
  The 5-candidate prompt window (and its unscoped-to-run bug) is gone, replaced by an archive
  digest; exact-hash dedup kept as the cheap first layer.
- **Parent selection:** per-slot (parent, inspiration) sampled softmax(F/T) over cluster
  representatives, T annealed 0.10→0.02 over 12 generations (configs/selection.yaml — THE
  selection-pressure dial). `explore_every` retired; the diverge prompt-variant fires whenever
  the sampled parent isn't the top cluster. `candidates.parent_id` now records true genealogy
  (was: always the incumbent champion); `parent_samples` is the determinism audit trail.
- **Statistics:** Tier-2 promotion = paired star-level bootstrap (τ recomputed per resample,
  (count+1)/(B+1) smoothing) for EVERY challenger with F above the champion, Holm-corrected
  across the family; highest-F rejector promoted. Replaces argmax-McNemar (uncorrected
  selection-of-the-maximum over item-level pairs that were never independent) and drops
  `min_champion_margin` as a gate. `stage3_injection_seeds` 2→4.
- **Stage2 gate** now references the FIXED baseline dev score (was: the moving champion) so
  abstaining-style detectors that F(q) rewards can't be killed at triage.

**Honest findings worth recording:**

- **Type-I simulation surprise:** under a true null, old argmax-McNemar measured 0.050 family
  error vs 0.025 for bootstrap+Holm — the old procedure's ~4x selection inflation happened to be
  offset by McNemar's low power on high-concordance pairs, landing at nominal BY COINCIDENCE.
  Two errors canceling is not error control (the offset depends on unmonitored concordance), but
  the plan's original "old procedure exceeds alpha" hypothesis was NOT confirmed at these
  settings; the test asserts the honest version (tests/test_statistics_bootstrap.py).
- **Replay of the real evolve.db** (`meridia replay`): baseline F(0.10)=0.13 vs 0.50
  unthresholded — quantifying exactly how much of current "recall" was trigger-happiness. And
  candidates 2/13 turned out behaviorally IDENTICAL (one cluster) — a duplicate invisible to
  exact-hash dedup, live confirmation of the signature approach's premise. Legacy candidates 4
  (weak=1.0/moderate=0.0) and 5 (moderate=0.71/weak=0.0) each hold their own cluster — the
  opposite-trade preservation the single-champion argmax structurally discarded.
- **The 2-star bootstrap in test fixtures refused significance for improvements concentrated on
  one star** (p≈0.5 floor) — correct behavior that forced fixtures to spread recoveries across
  stars, and a useful reminder that star-level power, not item count, is the binding constraint.

**Determinism contract (executable):** the LLM is the only stochastic operator. Parent sampling
is seeded per (run seed, generation, slot); reduction/archive/promotion run post-barrier in slot
order (never as_completed); byte-identical tables are impossible (created_at, autoincrement) so
the acceptance is SEMANTIC: two scripted-provider runs must produce identical archive states
keyed by signature, promotion decisions, and parent samples — asserted by
tests/test_evolution_archive.py::test_end_to_end_semantic_determinism.

**Suite:** 190 tests passing (was 168 pre-redesign). All Phase 1-4 machinery verified without
spending a single LLM call.

**Next:** Phase 5 — hand-write `detectors/reference/tls_like.py` (BLS-seeded trapezoid refit,
timeboxed ~2 days; passes = pipeline validated, fails = indicts the reference, not the metric),
then a 6-10 generation pilot (~$5-10) with preregistered success criteria; Phase 6 — raise
`max_external_spend_usd` to 100, main run, then the one-shot holdout endpoint per
docs/ENDPOINT.md.

## 2026-08-22 — Phase 5a: TLS-like positive control — directional pass

**What was built.** `detectors/reference/tls_like.py` (`TLSLikeDetector`): astropy BLS scan
(same grid as the baseline) proposes top-5 peaks (near-duplicate/low-order-alias suppression),
each peak gets a fine local period refinement plus a smoothed-trapezoid fit
(`scipy.least_squares`; free t0/duration/depth/ingress; smoothstep ingress stands in for limb
darkening). ~0.7 s/star on a 19k-cadence sector, well inside the 20 s target. Scored under the
EXACT stage3 protocol candidates get, via new `meridia benchmark-reference` (reuses the
extracted `stage3_rows_for_trusted_detector` + `ensure_baseline_rows`; rows cached in a new
`reference_cache` table — deliberately not `baseline_cache`, which replay renders as "the BLS
baseline"). Inserted into the archive as `status='reference'`: displayed, never sampled, never
in a prompt; the archive dedup path now ignores reference entries in BOTH directions (a
candidate evolving the reference's exact signature still forms its own active cluster).

**v0.1 tied BLS exactly** — F(0.1) = 0.199 both, weak recall 0/0, moderate 0.398/0.398.
Diagnosis: a thresholding failure, not ranking. Both period-recover ~27/108 weak items, but the
top weak scores (77-86) sat just under tau=90.7, which was set by a heavy control tail (up to
~434) — trapezoid fits latching onto a single strong variability event, mostly on the
unscrambled realization-0 control curves.

**v0.2 fix (the TLS-spirited part):** the detection statistic became the max-event-excluded
delta-chi2 — per-orbit-event contributions computed on unbinned points, the single strongest
event's contribution dropped, and >=2 contributing events required. A genuine N-event transit
keeps (N-1)/N of its evidence; a one-event artifact keeps none.

**v0.2 result (validation split, q=0.1, 27 stars, DIAGNOSTIC not a result):**
F_TLS = 0.255 vs F_BLS = 0.199; dF = +0.056, paired star bootstrap 95% CI [-0.060, +0.144],
p = 0.71. Mechanism confirmed: tau 90.7 -> 56.9, weak above-tau 0 -> 2, moderate 43 -> 53.

**Verdict: directional pass.** The pipeline measurably prefers the physically better detector,
and the improvement came from a mechanistically understood change — which is what the control
was for. The CI does not exclude zero at n=27 stars; no significance is claimed (that standard
belongs to the holdout endpoint only). Per the preregistered interpretation rule, a stronger
claim was never available from this control anyway.

**Bookkeeping.** The BLS baseline was recomputed cold under the post-Phase-2 funnel hash (old
cache row predates `stage3_injection_seeds: 4`) and is now cached for the pilot: baseline
F(0.10) = 0.199 on the current protocol — this SUPERSEDES the 0.13 figure quoted for the pilot
success criterion, which came from the legacy-replay scoring. Pilot criterion is therefore
">=1 archive member with F(0.1) > 0.199". v0.1's reference rows/entry were deleted and replaced
by v0.2's (reference cache key now includes detector version). Spend so far: $5.91 of the $25
cap — $19.09 headroom for the ~$5-10 pilot.

**Next:** merge Phase 5 (PR), then the pilot: `evolve --generations 8 --population 4`.

## 2026-08-22 — LLM prompt caching + multi-turn repair retries, and resumable `evolve` runs

**Why.** The pilot `evolve` run crashed mid-generation-3 on an uncaught `anthropic.APIConnectionError`
(fixed separately by bumping `AnthropicProvider.max_retries` 2->6). Two gaps surfaced while
investigating that crash: `SYSTEM_PROMPT` (~865 tokens) was resent byte-identical on every LLM
call with no Anthropic prompt caching, and a repair retry resent the whole original prompt as a
fresh single-turn message instead of continuing the conversation; and a crashed run had no way to
resume, always restarting from generation 0 even though earlier generations were safely committed.

**What changed.** `AnthropicProvider.generate()` now sends `system` as a cacheable content block
(`cache_control: {"type": "ephemeral"}`) and takes a `messages` list instead of a bare prompt
string; `_evaluate_one_candidate`'s repair loop in `loop.py` now extends the same conversation
(original prompt, the model's own malformed reply, a short reformat instruction) across repair
attempts instead of rebuilding a whole new prompt each time, so caching pays off increasingly over
a multi-attempt exchange. `run_evolution` gained a `resume: bool` parameter: `--resume` looks up
the most recent UNFINISHED prior run in scope (`runs.finished_at IS NULL`) via
`EvolutionStore.get_last_completed_generation`, reuses that run's `run_id` and continues its
generation counter (rather than restarting at 0 under a fresh `run_id`), and reconstructs champion
state scoped to that one `run_id` (`get_champion_state_as_of`) rather than the pre-existing
cross-run_id `get_resumable_champion` walk. A run-scoped advisory lock file
(`<cache_dir>/run_<run_id>.lock`) prevents two invocations from racing the same `run_id`.

**Follow-up not done here (explicitly deferred):** compare a live multi-generation `evolve` run's
`llm_calls.estimated_cost_usd` totals against a pre-change run of similar size, as a real-world
sanity check that caching is actually reducing input-token cost. The cost *estimate* itself won't
drop (`response.usage.input_tokens` is unaware of cache discounts, so cost accounting stays
slightly conservative on purpose -- see the plan), but wall-clock/first-token latency should
visibly improve on cache-hit calls. Also worth noting: `load_run_summary`/`load_generation_history`'s
zero-arg default still picks the globally most-recent run by `started_at DESC` (unscoped by
manifest/seed/funnel hash), and resume doesn't update `started_at` -- an unrelated `evolve` run
started between a crash and a `--resume` would still shadow the resumed run in the dashboard's
default view. Pre-existing limitation, not introduced or fixed by this change.

## 2026-08-23 — Per-evaluation idempotent `--resume`, plus two live-run bugs found and fixed

**Why.** `--resume` (previous entry) was only idempotent at the *generation* level:
`get_last_completed_generation` treats a generation as done once its `generations` row is written,
which happens once, after the whole population finishes. A crash mid-generation left
`status='pending'` candidates permanently stranded, and the next resume generated a brand-new
population instead of picking them up. Not theoretical -- live DB inspection of run
`7341a59e758b4522878fcc80cf9b0a9d` showed generation 3 attempted 8 separate times across two days,
each abandoning the last; candidate 63 alone had 668 sunk `evaluation_events` rows (deep into
stage3) permanently stuck at `status='pending'`, a fully-billed LLM call and substantial sandbox
evaluation thrown away every crash cycle.

**What was built (PR #18).** Full per-evaluation resume, not just candidate-level redo (the
higher-effort option, chosen deliberately over redoing whole candidates):
`evaluation_events` gained a `UNIQUE(candidate_id, stage, tic_id, case_label, seed)` dedup index +
`INSERT OR IGNORE`, and 3 new columns (`injected_rp_rs`, `true_period_days`,
`recovered_period_days`) making a row self-sufficient to reconstruct without re-running the
sandbox. `candidates` gained a `slot` column + `EvolutionStore.get_next_available_slot` -- an
adversarial `plan-critic` review (run before implementation, per the user's request) caught a real
bug the initial plan missed: without it, a freshly-dispatched candidate in a resumed generation
could silently collide with an orphan's `archive.sample_parents(gen, slot)` draw and reproduce its
exact parent/inspiration pair. `_run_stage`/`run_funnel` now skip already-recorded work items and
fold their crash-rate/runtime-budget accounting into the resumed run cumulatively (a deliberate,
user-approved behavior change: a many-times-crashed candidate's total sandbox cost now counts once
across all attempts, not reset per invocation). `loop.py` discovers orphaned `pending` candidates
at resume-start (`_resume_one_candidate`) and finishes ALL of them (no cap vs. `population`,
user-approved) before topping up with new LLM-generated candidates. A one-off backfill script
(`scripts/backfill_evaluation_event_periods.py`) recomputes the 3 new columns for historical rows
so pre-migration orphans became resumable too -- run once against the real `evolve.db`
(11,974/11,974 rows filled). 273 tests passing (18 new), ruff clean, verified end-to-end against a
safe `sqlite3.Connection.backup()` copy of the real DB before merging.

**`watch` gained a running/queued counter (PR #19).** A resumed generation can legitimately have
more pending candidates than `max_concurrent_candidates` (8 orphans against `population=4` here)
-- only `max_concurrent_candidates` run at once, the rest queue. Previously invisible except a
misleadingly-worded overflow line (`"+N more running"`, implying active execution). Added an
always-visible `candidates: N running, M queued` header line; reworded the overflow line to say
"queued" instead of "running".

**Bug found live, after restarting the fixed resume:** candidate 63 still stalled, now
permanently -- diagnosis (direct DB/process inspection, not guesswork) found all 7 of its
remaining stage3 items needed the same star (TIC 409794137), whose light-curve fetch hung inside
`_PreparedStarCache.get_or_prepare`. That call has no timeout of its own and runs under a
process-wide lock (by design, to avoid duplicate downloads), so the hang permanently occupied one
of only `max_concurrent_candidates` worker threads -- silently starving candidates 66-73 for the
rest of the generation, not just stalling 63. Fixed (PR #20): `get_or_prepare` now bounds the
whole download/clean/sample sequence with a 60s timeout via a raw daemon `threading.Thread`,
deliberately not `ThreadPoolExecutor`/`future.result(timeout=...)` -- `concurrent.futures`' worker
threads are joined by an `atexit` hook even after `shutdown(wait=False)`, which would only defer
the hang to process exit rather than avoid it. A timeout raises `DownloadError`, already handled
by `_eval_one`'s existing `except Exception: return None` as an ordinary skippable per-star infra
failure -- no new error-handling path needed.

**Second bug found while investigating the first:** the on-disk `CacheManifest`
(`.cache/meridia/manifest.json`) had accumulated 563 duplicate download entries across 69 of
the dataset's 100 stars (up to 18 repeats for one star, dating back to 2026-08-21) -- real wasted
MAST round-trips on every fresh `evolve` process, and the likely root cause of candidate 63's
specific hang (repeatedly re-fetching a star that should have been a disk-cache hit).
`CacheManifest.find`/`_cache_hit` themselves check out correct on direct inspection; the
duplication's exact origin (probably downloads that were genuinely in-flight, not yet
manifest-registered, at each of generation 3's 8 past crash moments) wasn't fully pinned down --
the timeout fix prevents recurrence of the *symptom* (a permanent thread-pool stall) regardless of
root cause. Added `scripts/dedupe_cache_manifest.py` (`--dry-run` supported) to collapse each
`(tic_id, sector)` to its newest still-on-disk entry; run once against the real manifest
(663 -> 100 entries, 0 stale groups -- every remaining star still had a valid file).

**Also this session:** `max_concurrent_candidates` lowered 4 -> 3 in `configs/budgets.yaml` (peak
concurrent sandboxed subprocesses 8 -> 6) -- purely a local-machine usability fix, the prior value
made the dev machine sluggish to work on alongside a live run, not a correctness change.

**Honest note on live-run state:** the actual `evolve --resume` run (`7341a59e758b4522878fcc80cf9b0a9d`,
generation 3 of 5) was killed partway through this session's debugging and has NOT been restarted
as of this entry -- see `HANDOFF.md` for exact resume instructions. Generation 3 still shows 12
`pending` candidates (the original 8 orphans + 4 fresh) untouched since the kill; per the
per-evaluation resume fix, none of that work is lost.

## 2026-08-23 — Sandbox concurrency arc, plus a real live stall traced to SQLite WAL bloat (not the funnel logic)

**Concurrency arc (PRs #21/#25/#23/#24, adversarially plan-reviewed before building).** Goal:
eliminate CPU oversubscription in the sandbox pipeline so concurrency can scale toward the
planned 500-star run. #21 caps BLAS/OpenMP threads to 1 per sandbox subprocess
(`sandbox/runner.py::_minimal_env`) -- hardcoded, not configurable, since the concurrency model
is "one single-threaded process per eval slot." #25 (replacing #22, auto-closed by GitHub when
its stacked base branch was deleted on merge -- lesson: don't `--delete-branch` a PR another open
PR bases off of) runs sandbox workers at below-normal OS priority, winning back the
machine-usability that forced `max_concurrent_candidates` down 4->3 on 2026-08-22. #23 replaces
`_PreparedStarCache`'s single global lock with per-key locking -- unrelated stars no longer
serialize behind one lock, 500-star readiness. #24 adds
`scripts/benchmark_eval_throughput.py`, an LLM-free/network-free throughput instrument (cheap /
heavy-bls / heavy-blas probes). Config-only follow-up raised `max_concurrent_candidates` 3->4 (8
slots = 4 physical cores + HT siblings on the dev box).

Key measured finding that changed the plan mid-build: live per-thread sampling of the
then-running process found each sandbox worker busy on exactly 1 of ~21 threads (the other 20 an
idle OpenBLAS pool) -- the oversubscription this arc set out to fix was latent, not active, for
current BLS-style candidates. The plan's core-pinning allocator was deliberately NOT built as a
result (design kept in the plan file, `~/.claude/plans/memoized-greeting-bear.md`, for if data
ever justifies it); the priority-class change alone delivered the actual observed benefit. Full
suite: 281 passed on the merged tree; a trimmed post-merge benchmark (3x2 concurrency, all three
probes) passed every gate (heavy-bls p99 7.3s vs the 20s timeout, heavy-blas max 1.74s
single-threaded, recall bit-identical across concurrent candidates).

**A real, reproducible live stall followed -- traced to something entirely different from the
concurrency work above.** Restarting run `7341a59e758b4522878fcc80cf9b0a9d` (stuck at generation
3, candidates 72/73) froze identically three separate times, including on fresh restarts within
a minute -- ruling out a slow multi-hour accumulation. Two independent offline reproductions of
the exact funnel/locking logic, using the real candidate sources and real remaining work items
(one with only a local in-memory event callback, one with real `EvolutionStore.insert_evaluation_event`
writes plus a concurrent reader thread mirroring `watch`), both ran clean for 100+ seconds and
dozens of events with zero deadlock -- the funnel/per-key-locking logic itself was exonerated.

First real anomaly found: every single sandbox invocation on this machine spawns as a
parent+child OS process pair with an identical command line (confirmed independent of this
codebase -- `worker.py` never calls `Popen`/`exec`/`fork`). Deliberately timing out an
infinite-loop candidate showed `run_candidate_in_sandbox` returning correctly while a *new*
`sandbox.worker` process kept reappearing once per second for 12+ seconds after, then stopping on
its own -- a kill/respawn/observe/give-up cycle consistent with antivirus behavioral monitoring
(confirmed active: Windows Defender real-time protection, no prior exclusions). Fixed two ways:
(1) a targeted Defender process exclusion for the venv's `python.exe` plus path exclusions for
`.venv`/`.cache` (admin action, done, permanent); (2) PR #26, `_kill_process_tree()` walks
`psutil`'s `children(recursive=True)` and kills every descendant on timeout/memory-limit, not
just the direct child `subprocess.Popen` tracks -- verified against a real 3-level process tree.
Also gave the sandbox a dedicated `<cache_dir>/sandbox_tmp` scratch directory instead of the OS
temp root, so the exclusion can stay scoped tight; lazily created (only when actually used) so
the many tests that mock `run_candidate_in_sandbox` never see a stray directory appear. Full
suite: 284 passed (one CI-only failure fixed along the way -- a killed grandchild briefly shows
as a zombie on Linux rather than vanishing instantly, harmless but needed accounting for in the
test's liveness check).

**Restarting again with both fixes live reproduced the identical freeze a third time** --
disproving the process-doubling/Defender theory as the actual blocker for these two candidates
specifically (real fix, real problem, just not this one). Direct live diagnosis this time:
sandbox workers were confirmed cycling every ~4-5s, comfortably inside the 20s timeout (dispatch
and compute demonstrably healthy) while a live poll of `evaluation_events` showed **zero new rows
landing anywhere in the table** for 70+ seconds straight -- not scoped to candidates 72/73, the
whole table. `PRAGMA integrity_check` passed clean (no corruption). A `wal_checkpoint` attempt
against the live process's own connection failed with `disk I/O error` (Windows' signature for
file-lock contention); the identical checkpoint against a fresh connection, opened immediately
after killing that process, succeeded instantly and truncated the WAL to zero. Root cause: the
only way `evolve` has ever been stopped this session is a hard kill (`Stop-Process -Force` /
`TerminateProcess`) -- unlike a signal, this gives zero chance for any in-process cleanup to run,
so WAL mode never gets to checkpoint on exit. Several such kills across one session compounded a
bloated, never-checkpointed WAL until the live writer connection could no longer commit.

Fixed self-healingly rather than just once (PR #28): `EvolutionStore.__init__` now runs `PRAGMA
wal_checkpoint(TRUNCATE)` right after enabling WAL mode, plus `busy_timeout=30000`. Checkpointing
merges committed data, it never discards it, so this is a safe near-instant no-op on an already
-healthy WAL -- every future restart converges to a known-clean state regardless of how the
previous instance died, without needing a graceful-shutdown handler (which could not have helped
here anyway, since `TerminateProcess` is uncatchable). Deliberately not wrapped in try/except: a
genuine failure now surfaces immediately and legibly at startup instead of as a silent
multi-hour in-flight hang. New tests simulate the exact hard-kill scenario (open, write, commit,
never close) and confirm a fresh open both truncates the leftover WAL and preserves the prior
instance's data. Full suite: 286 passed.

**Honest note on live-run state:** run `7341a59e758b4522878fcc80cf9b0a9d` was killed a final time
after this fix landed and had not been restarted as of this entry -- HANDOFF.md has exact resume
instructions. The three stalls this session cost real wall-clock time to diagnose but zero
evaluation work, thanks to the existing per-evaluation idempotent resume (2026-08-23 entry
above) -- every restart picked candidates 72/73 up exactly where they left off.

## 2026-08-23 — NULL-status `evaluation_events` verified as working-as-designed, not a bug

**Question:** a post-run data audit of `7341a59e758b4522878fcc80cf9b0a9d` found 9,542 stage-3
`evaluation_events` rows with `status IS NULL` alongside a populated `score`/`elapsed_seconds`.
`funnel.py`'s `_emit_event` intentionally sets `event_status = None` when `case.rp_rs is None`
(a control/no-injection case has nothing to classify), independent of whether the funnel still
scored/timed it -- plausibly all legitimate, not a write-completeness bug.

**Verified against a `snapshot_once()` copy of the real DB** (`evaluation_events` has a direct
`run_id` column, no join needed):
- `status IS NULL AND injected_rp_rs IS NULL AND (score IS NOT NULL OR elapsed_seconds IS NOT
  NULL)` for this run's stage-3 rows: **9,542** -- exact match to the audit's figure.
- `status IS NULL AND injected_rp_rs IS NOT NULL` (a genuinely-anomalous injected-but-
  unclassified row): **0**.
- Bare `status IS NULL` (no other predicate): also 9,542 -- confirms every NULL-status row in
  this run is the legitimate control-case shape, none are unexplained.

**Conclusion:** working as designed. No `funnel.py` change. Any future tooling that counts
"anomalous NULL status" rows (analyze-run, watch TUI) must use the
`status IS NULL AND injected_rp_rs IS NOT NULL` predicate, never bare `status IS NULL`, which
would spuriously flag every legitimate control row.

## 2026-08-23 — Archive parent-sampling temperature simulation (input to a future decision, not a change)

**Question:** the audit found candidates 52+51 got ~61% of `parent_samples` draws under the
current `SelectionConfig` (`temperature_initial=0.10, temperature_min=0.02,
anneal_generations=12`) -- is this too greedy? Built `evolution/selection_simulation.py` to
answer cheaply over the `archive` table's final fitness snapshot for
7341a59e758b4522878fcc80cf9b0a9d (29 non-evicted, non-reference clusters), reusing the exact
`_softmax_probs` function `Archive.sample_parents` calls (extracted from it, not reimplemented).

**Result** (generation 9's fully-annealed temperature): current config top1=16.5%, top2=29.9%,
gini=0.661; a flatter alternative (`temperature_initial=0.25, temperature_min=0.05`) roughly
halves concentration: top1=8.4%, top2=16.2%, gini=0.393.

**Honest caveat:** the simulation's top2 share (29.9%) is meaningfully lower than the audit's
empirical draw share (~61%). This is the module's disclosed limitation, not a bug: the
simulation replays ONE point-in-time snapshot (the final, most-diluted archive state with all 29
clusters already present), not the live-evolving state the real run's RNG actually sampled
against generation-by-generation -- early generations had far fewer competing clusters, so the
same softmax pressure concentrated draws much more heavily on whichever cluster led at the time.
A directional check, not a bit-exact replay, as designed.

**Conclusion:** no config change made here -- this is input to a human decision, not a
recommendation. If `configs/selection.yaml` is ever revisited for being too exploitative, the
flatter config above is a reasonable starting alternative to test live.

## 2026-08-23 — Two data-quality one-off investigations closed (no code changes)

**I.1 -- `recovered_period_days` NULL for candidates 51/52/63/64/65 (and more):** verified via a
`snapshot_once()` query that NULL `recovered_period_days` on an `exact`/`harmonic`-classified
injected stage-3 row (internally the suspicious case -- a classified recovery with no recorded
period) is present for candidates 50-69 ONLY, all timestamped 2026-08-22 -- and zero for any
candidate from 70 onward. This exactly matches `scripts/backfill_evaluation_event_periods.py`'s
own documented scope: `recovered_period_days` is "the actual detector output from the original
sandboxed run," genuinely unrecoverable after the fact for rows that predate the per-evaluation
resume migration, and deliberately left NULL by the backfill rather than guessed. Candidates
70+ (created after the migration/live-path fix landed the same day) have zero such NULL rows --
confirming the live write path captures it correctly going forward, as the backfill script's
docstring claims. Working as designed; no code change.

**I.2 -- candidate 57's 240-fewer stage-3 evaluations than peers (300 vs 524/540 for
candidates 56/58):** `candidate_metrics` shows candidate 57's stage3 row has
`error='candidate runtime budget exceeded'`, `n_evaluations=0` (the aggregate metrics row itself
never completed), while its raw `evaluation_events` show 110 NULL-status (control) + 36 crashed +
39 exact + 39 harmonic + 76 not_recovered = 300 real rows before the kill. Candidate 56 hit the
identical error. Both are the exact failure mode already documented in this log's 2026-08-22
`max_candidate_runtime_seconds` entries (doubled 4800 -> 9600 that same day after candidates
55/56 were lost to this budget) -- candidate 57 was simply caught by the same not-yet-raised
budget just before the fix landed, not an unexplained data gap. Working as designed (a real,
already-diagnosed budget miss); no code change, no `replay-candidate` escalation needed.

## 2026-08-24 — Post-retune pilot's `truncation_rate` flag investigated, no code/config change

`analyze-run` on `2653328920604e3da8bb597c86363a0c` (8 gen, pop 4, post-#42 retune + post-#44
dead-worker-pool fix, $9.91) flagged `truncation_rate=15.8%` (`TRUNCATION_RATE_FLAG`, >15%): 6 of
38 `llm_calls` rows hit `llm_max_output_tokens=20000` exactly. This is the same knob `budgets.yaml`
has already been raised on twice (8000->12000->20000), both times after an audit found repair-round
retries landing comfortably under the new cap even though first attempts didn't -- a documented
cold-start-overrun pattern, not a new failure mode. 15.8% is only 0.8pp over the flag.

Checked whether this run's truncation actually cost anything: 0 of this run's 32 candidates carry
an invalid-output/repair-exhausted status. Every truncated first attempt was recovered by the
existing `llm_max_repair_attempts` retry path, matching the documented pattern exactly -- no
candidate was lost, no LLM spend was wasted with zero benchmark value. This is noise near an
already-twice-raised threshold, not evidence the cap is actually too low. `llm_max_output_tokens`
left at 20000; no code or config change. Revisit only if a future run shows a truncated candidate
actually failing to recover via repair, not just brushing the flag.

## 2026-08-24 — Dataset expanded ~100 -> ~150 stars (ROADMAP.md item 7, modest step)

Queried the NASA Exoplanet Archive TAP sync API (`pscomppars` table, distinct
`tic_id`/`hostname`/`disc_year` where `disc_facility like '%TESS%' and disc_year <= 2022`, sorted
`disc_year asc, hostname asc`), same query pattern as the 24->50 and 50->100 expansions but
extending the cutoff by one year (<= 2021 -> <= 2022). Returned 225 candidates; 119 not already in
the existing 100-star `configs/smoke_dataset.yaml`.

**Deliberate departure from the prior two expansions:** those let every new star's split fall
wherever `assign_split(tic_id, seed=42)` (a pure hash of seed+tic_id) put it, growing HOLDOUT
proportionally each time (7 -> 16 -> 31). This expansion instead computed each of the 119
candidates' split locally *before* appending, and kept only the DEV/VALIDATION hits, taking the
first 50 in earliest-discovery order -- 31 dev, 19 validation, 0 holdout. This was required by
`docs/ROADMAP.md` item 7's own explicit constraint: "HOLDOUT is explicitly out of scope for any of
these -- only DEV/VALIDATION would grow," since the 31-star HOLDOUT split is sealed per
`docs/ENDPOINT.md` and this is only a search-time DEV/VALIDATION resolution improvement, not a
reason to touch the sealed comparison set.

Ran `prepare-data` against the expanded 150-star config: 150 ok, 0 failed (all 50 new stars had a
usable SPOC light curve, confirming the "confirmed discovery -> usable early-sector light curve"
assumption held through disc_year 2022). Verified split stability by diffing the new
`.cache/meridia/datasets/smoke.json` manifest against a pre-expansion snapshot: all 100
original TIC IDs kept byte-identical split assignments (0 mismatches); all 50 new stars landed
dev/validation as intended (0 in holdout). Final composition: 73 dev / 46 validation / 31 holdout
(was 42/27/31) -- HOLDOUT count is unchanged.

This is sourcing/caching only -- no `configs/budgets.yaml` change, no `evolve` run on the expanded
dataset. Whether/when to actually run a search on the larger DEV+VALIDATION pool (73+46=119 stars,
up from 69) remains a separate, later decision, since per-candidate evaluation time scales with
that count and `max_candidate_runtime_seconds` was already raised 3x on the smaller set.

## 2026-08-24 — FPR promotion gating shipped, then a real archive-sampling gap found and fixed

**PR #43 gating decision:** with the FPR metric-definition bug fixed (see the entry above) and a
meaningful, non-constant FPR distribution finally available, `fpr_regression_tolerance` (default
0.05, `archive.py::SelectionConfig`) was wired into promotion: a significant, otherwise-winning
challenger is now blocked from becoming champion if its FPR regresses more than 5 percentage
points beyond the current champion's. This entry documents that decision, which never got its own
RESEARCH_LOG entry when PR #43 shipped -- the rationale lived only in the config comment.

**Live confirmation, first evolve run on the expanded 150-star dataset
(`e16f168e5f5940d38a4d015b77df9e61`):** the gate fired for real, correctly. Candidate 172
(hypothesis: swap a periodogram-relative "SDE" score for a raw, un-trials-corrected matched-filter
statistic, `depth/depth_err`) improved F(q) 0.318 -> 0.459 (p=0.001) but its legacy FPR jumped
71.7% -> 100% -- correctly gated, not promoted. A second, independent lineage (candidate 174,
parent = champion 166) was also gated. Root cause of the 100% figure, confirmed by directly
re-deriving `false_positive_rate`'s logic against the stored rows: 172's un-corrected scoring
inflates both real signal and noise-control scores roughly uniformly (no look-elsewhere
correction), so its own recovery floor collapses to noise-typical levels and nearly every control
realization clears it.

**Real gap found and fixed the same day:** `archive.insert()` ran for every stage3-passing
candidate that beat the champion's F(q), *before* the FPR gate even ran later in the same
generation's processing -- so a gated candidate was still archived as an ordinary sampleable
cluster representative, with parent/inspiration sampling completely unaware of the gate. Confirmed
live: candidate 172 was resampled as parent or inspiration for candidates 176, 177, and 180 across
the next three generations, each independently re-deriving and re-failing the same score-inflation
trick -- 3 wasted LLM calls + full stage1/2/3 eval passes on a lineage already known to be gated.

**Fix, chosen deliberately over exclusion:** tag FPR-gated archive entries (`archive.fpr`,
`fpr_gated_vs_champion_fpr`, `fpr_gated` columns; `ArchiveEntry`/`Archive.insert()` threaded
through) but keep them **fully sampleable with unchanged softmax weight** -- FPR is a genuinely
separate axis from F(q), and a gated candidate can still represent a real, valuable structural
idea worth recombining; excluding it risks losing the only path to a future candidate that keeps
the good idea and fixes the FPR regression. Instead, the gate outcome is surfaced directly in the
prompt whenever such an entry is sampled as parent/inspiration (`llm/prompts.py::
build_program_block`'s new `fpr_gate_note` param) or shown in the archive digest (`[FPR-GATED
XX%]` tag) -- specific, actionable feedback instead of silent re-derivation, same philosophy as
the stage0-validation-repair fix from earlier the same day.

**Reviewed via `/plan-review` (Plan agent design + plan-critic adversarial pass) before building.**
The adversarial pass found real, non-obvious issues worth recording: (1) the new `Archive.insert()`
kwargs needed explicit `None` defaults, and a second, unmentioned `archive.insert()` call site
(`run_reference_benchmark`, inserting the TLS-like reference detector) would otherwise have broken;
(2) the `replaced_representative` path could silently clear an existing entry's `fpr_gated=True`
flag if a later, non-challenger candidate (not itself FPR-evaluated) replaced it -- fixed by making
`update_archive_representative` leave the FPR-gate fields untouched unless the caller explicitly
computed new ones for the replacing candidate; (3) widening the `challengers` tuple touched five
downstream unpacking points in a delicate, positional-order-dependent block (bootstrap dispatch,
Holm rejection zip, winner selection, promotion-attempt logging) that the original plan understated
-- done carefully, consolidating what had become two independently-computed copies of the same
FPR-gate logic (one for archive tagging, one for promotion gating) into one.

**Decided against changing `fpr_regression_tolerance`'s default**, despite this run meeting the
"revisit once a gate has fired against a real promotion event" trigger the original config comment
named. Every firing this run was a blowout (+13 to +28 points, several at exactly 100%); every
non-firing FPR delta was an improvement. No row anywhere near the 0.05 boundary has occurred, so
there's no evidence supporting a *different* number -- only confirmation that 0.05 correctly
separates the two clusters observed so far. Left unchanged, with a dated note in `archive.py`
recording this reasoning and naming the actual condition (a promotion-eligible candidate landing
within ~0.02-0.15 of champion) that would warrant revisiting it for real.

**Fixed in passing:** `context.py::false_positive_rate`'s docstring still said "Display-only --
does NOT gate promotion," stale since PR #43 -- corrected to describe both current uses.

**Run outcome (completed on the pre-fix code -- this fix applies starting next run):** the
150-star run finished cleanly, `stop_reason=completed all generations`, $6.22 total, 32 LLM calls.
Champion history: 1 promotion (generation 1, candidate 166, F(q) 0.128->0.318), held unchanged
through generations 2-8. Candidate 172's lineage kept getting resampled and re-gated through the
literal last generation -- 8 total FPR-gate firings across the run (172, 174, 176, 177, 180, 186,
189/192-family, 193 among them), consistent with the archive-sampling gap this same entry fixes.
The plateau itself (0 promotions past gen 1, on a dataset now 1.7x larger than the run that first
surfaced it) is unresolved by this fix or by the dataset expansion -- both over-exploitation
(closed, see the temperature-retune entries above) and dataset exhaustion (this run's evidence
argues against it: same plateau shape on a materially larger DEV+VALIDATION pool) are now weaker
explanations than they were. The real driver remains open. A follow-up run on the now-fixed code
(this PR + the stage0-validation-repair fix, both merged after this run completed) is the natural
next real-world check on whether either fix actually changes the pattern, not just a theoretical
improvement.

## 2026-08-25 — Archive scope-change carry-over, plus scope_key visibility

Follow-up to the 100->150 dataset expansion above: reviewing that expansion surfaced that it had
silently reset the champion lineage. The archive is scoped by `scope_key =
manifest_hash:funnel_config_hash:seed` (`archive.py`), and `manifest_hash` changing when the star
list grew meant candidate 52's ~26-generation, multi-run history in the 100-star scope was
abandoned for a fresh candidate 166 lineage in the new 150-star scope -- confirmed via direct
`evolve.db` queries, not just doc claims. Nobody decided this on purpose; it was an unnoticed side
effect of the scoping mechanism, and it had already happened once before (an earlier
`funnel_config_hash` change, `b147d8b5`->`5ccebc35`). A baseline BLS recall benchmark (segmenting
the original 100 stars vs. the 50 new ones, Fisher's exact test per difficulty case) ruled out a
sourcing-bias confound between the cohorts (all p > 0.1) -- the reset itself, not dataset
composition, was the real problem.

Three fork-dispatched research agents (before any code was written) confirmed: (a) a carry-over
mechanism is technically feasible -- the item universe is a growable set
(`fitness.py::item_universe_from_rows`), and every candidate's full source code is retained
(`store.get_all_source_code`); (b) the reset was never a deliberate decision; (c) further near-term
fragmentation is more likely to come from `funnel_config_hash` tuning than dataset growth, and the
confirmatory holdout campaign needs a frozen scope anyway. Plan reviewed twice via `/plan-review`
(plan-critic, adversarial) before and after a design change -- both passes caught real, code-
grounded issues that materially changed the shipped design; see below.

**What shipped:**

1. **Scope visibility.** `analyze-run` (`run_health.py`'s `RunHealthReport`), `evaluate-holdout`,
   and `evolve` now all print the run's `scope_key` unconditionally -- previously computed
   internally in places but never surfaced to a human. `docs/ROADMAP.md` gained a "Scope
   stability" rule documenting that any manifest/funnel-config/seed change resets the archive to a
   fresh scope, and that this must be called out explicitly in the RESEARCH_LOG entry making the
   change (this entry is that call-out, for the mechanism itself).

2. **`evolution/carry_over.py`**: re-seeds a new scope's archive from an old scope's active
   representatives (`store.get_active_archive`, deduplicated cluster survivors only -- not every
   candidate ever tried), re-evaluating each one's stored source code through the real funnel
   (`run_funnel` -> `score_rows`, the same path `replay-candidate` uses) against the NEW universe,
   since a behavioral signature is only valid for the universe it was scored against -- there is no
   shortcut, re-evaluation costs the same compute as any newly-generated candidate. Bounded by a
   capacity preflight (never re-evaluates more than the target scope has room for, computed the
   same way `Archive._evict_if_over_capacity` counts occupancy: active + baseline, excluding
   reference entries) and a wall-clock ceiling (`max_wall_seconds`, since this step makes no LLM
   calls and runs before generation 1, so `BudgetTracker` does not account for it at all).

3. **`meridia carry-over-archive`** CLI command: the standalone/manual entry point, with
   `--dry-run` (compute-free preview), `--top-k`, `--max-wall-seconds`, and a `--from-scope-key`
   escape hatch for runs predating the hash migration. Creates a real `runs` row
   (`dataset_name="carry-over"`) for its own operation so carried candidates are visible to every
   run-scoped view (`serve/queries.py`, `run_health`) rather than orphaned or mislabeled.

4. **`evolve` auto-trigger, no flag.** The first design (an opt-in `--seeded-from-run-id` flag)
   was rejected during review: an opt-in flag reintroduces the exact "nobody remembered to do it"
   failure mode as the original bug. The shipped design instead auto-detects a scope change and
   carries over automatically, gated on the CURRENT run's own scope having zero active archive
   entries yet (not merely "scope differs from the last run") -- this distinction matters because
   `evolve`'s own default `--dataset-manifest` is the smoke manifest, so a naive "differs from last
   run" trigger would auto-carry real-scope reps into the smoke scope on every quick smoke run and
   then carry back on the next real run, an alternating-scope thrash loop found by the second
   adversarial review pass. Gating on "target scope is cold" makes repeated/alternating invocations
   idempotent instead. `--no-carry-over` (implied by the existing `--fresh-start`) opts out
   entirely, for a deliberate cold start such as the confirmatory holdout campaign.

**Issues the two `/plan-review` passes caught before this was built** (both via plan-critic on
fable, code-grounded against the live `evolve.db` and source, not abstract critique):
- Pass 1: carrying all 31 of the 100-star scope's active reps into the 150-star scope (which
  already held 28 active reps against a capacity of 32) would have paid full funnel compute for
  ~28 candidates only to have them evicted immediately -- fixed via the capacity preflight and
  fitness-descending ordering. `status="carried_over"` would have crashed `serve/queries.py`'s
  unguarded `effective_state` call (no status enum recognizes it) -- fixed by reusing the existing
  `"stage3"` status. The originally-cited reuse target (`_evaluate_one_candidate`) was entangled
  with LLM prompt-building and unusable -- the real reusable path is `replay-candidate`'s
  (`ensure_baseline_rows` -> `run_funnel` -> `score_rows`). A missing `store.update_stage3_fitness`
  call would have left carried candidates invisible to `replay.py`'s membership reconstruction.
- Pass 2 (after the flag-to-auto-trigger redesign): the naive "most recent run regardless of
  scope" trigger would thrash between the smoke and real manifests (above). A claimed `_run_lock`
  re-acquisition inside `carry_over_archive` would have self-deadlocked (the lock is non-reentrant,
  keyed by run_id, already held by the caller) -- removed; documented instead as a real, unsolved
  concurrency gap for the standalone CLI path. `get_active_archive`'s filter is `status !=
  'evicted'`, not "active only" -- it also returns the baseline/reference rows, which would have
  been mis-counted as ordinary candidates and mis-counted in the capacity preflight (corrected
  available-slots figure for the 150-star scope: 3, not the initially-assumed ~4). The standalone
  command had nowhere to record a `run_id` for its own writes -- fixed via a dedicated `runs` row.

**Verified live** (scratch copy of `evolve.db`, not the production file): `--dry-run` from the
100-star scope into the current 150-star scope reported exactly 31 active reps considered and 3
available slots -- matching the corrected preflight math derived during review. A real (non-dry-
run), `--top-k 1` carry-over re-evaluated candidate 163 (fitness 0.521 in the 100-star scope)
against the actual 150-star manifest and landed it as new candidate 196 with a real, DIFFERENT
fitness (0.432) -- confirming re-evaluation (not signature copying) actually happened, and that
the full write path (`insert_run` -> `insert_candidate` -> `insert_metrics` -> `archive.insert` ->
`update_stage3_fitness`) is correct end to end. Running the dry-run again afterward correctly
reported only 2 slots remaining and warned that a prior carry-over already targeted this scope.
Full test suite (466 tests) passes; two pre-existing tests broke initially not from a logic bug but
a monkeypatch-scoping gap (`carry_over.py` imports `run_funnel` independently from `funnel.py`,
same as `loop.py` does, so patching `loop_module.run_funnel` didn't cover the new call site once a
seed change -- itself a scope change -- triggered auto-carry-over inside those tests); fixed by
patching both bindings, a legitimate test update given carry-over is now real `run_evolution`
behavior, not a new bug.

**Not yet verified live:** `evolve`'s auto-trigger firing organically against a genuinely fresh
scope end-to-end (would require a real, billed `evolve` invocation against a new manifest/funnel-
config) -- deferred pending explicit go-ahead, per this project's cost-awareness norm around real
API spend.

## 2026-08-25 — Live 8x8 evolve run + transcript logging; `easy` recall wired into the LLM prompt

**Context:** After the on-demand Railway `evolve-job` infra shipped (see HANDOFF.md), ran a real
`population=8 generations=8` `evolve` job on Railway (a planned `population=32 generations=16` run
was killed pre-spend after the user reconsidered the size; see `configs/budgets.railway.yaml`'s
"Reverted 2026-08-25" comment). Before launching the 8x8 run, added transcript logging
(`llm_calls.prompt_text`/`response_text`, new nullable columns, `evolution/store.py`/`loop.py`) so
the actual prompt/response text sent to and from the model could be inspected after the run, not
just token counts/cost — the goal being to check whether the prompts "make sense" and are
"forwarding the project's goals," not just whether the run finished cheaply.

**Run result:** Completed cleanly (`stop_reason=completed all generations`), $18.18, 76 LLM calls.
One promotion (generation 3, candidate 226, F(q) 0.438→0.495); generations 4-8 found no further
promotable challenger despite two later candidates showing real improvement (one missed Holm
significance, one was FPR-gated).

**Transcript review (all 76 calls pulled from the `evolve-state` release asset's `evolve.db`):**
zero `<hypothesis>`/fenced-python format violations across the whole run. Every generation-3
hypothesis (the promoted generation) named a specific, real weakness in the archive digest and
proposed a structurally distinct fix (half-split consistency tests, matched-filter re-scoring,
cross-detrending-method agreement, rank-based non-Gaussian-robust tests) rather than templated
filler — the prompts are well-constructed and the model is engaging with the actual scientific
problem, not just pattern-matching on TESS keywords.

**Real gap found and fixed:** deploy logs repeatedly showed `WARNING: non-monotonic recall by
difficulty` (easy recall lower than moderate/weak) across many candidates this run, and the user
asked why the model wasn't addressing it. Root cause: two independent recall computations exist.
`fitness.py::thresholded_recall_by_case` (FPR-matched-threshold recall) was scoped to
`FITNESS_CASES = ("weak", "moderate")` only — `easy` was structurally absent from `ScoredRows`,
`archive.py`'s archived per-case fields, and therefore the prompt's per-candidate recall
breakdown. The *other* recall computation (`evaluation/baseline_benchmark.py::recall_by_case`,
raw/unthresholded, all cases) is what actually fed the "vs baseline: easy X%..." log line and
`monotonicity_warning` — computed fresh each generation in `loop.py`, then discarded, never
archived or shown to the LLM. The model wasn't ignoring a pattern it could see; the pattern was
never in its input at all.

**Fix (not a hardcoded nudge):** extended the already-generic path instead of adding a bespoke
"watch for non-monotonic recall" instruction. `fitness.py` gained `DISPLAY_CASES = FITNESS_CASES +
("easy",)`; `thresholded_recall_by_case` now returns an `easy` entry too (fitness/signature/
selection untouched — `fitness()` explicitly sums only `FITNESS_CASES` regardless of what else is
in the returned dict). `archive.py`/`store.py` gained a nullable `recall_easy` column (migration,
`ArchiveEntry` field defaulted to `None` so no existing call site or test needed updating).
`loop.py::_program_block_for` adds it to the per-case view it already builds; `prompts.py`'s
existing `sorted(recall_by_case.items())` loop picks up the new key automatically — the digest now
shows a real `easy recall X%` number alongside weak/moderate, with no new prompt text authored.
442/442 tests passing. Whether/how the model responds to seeing the number is now up to the model,
not dictated by the prompt.

## 2026-08-27 — ROADMAP item 1 (stage3_injection_seeds 4→8) closed out; ad-hoc Railway replay capability built

**Seed-widening (ROADMAP item 1) verification.** Raised `stage3_injection_seeds` 4→8 in
`configs/funnel.yaml`, scaled `budgets.yaml`/`budgets.railway.yaml`'s runtime ceilings +48% for
the resulting eval-count increase, added a scope-key regression test, and fixed stale
seed-count/star-count references across README/configs/holdout.py. Scope-key diff confirmed old
vs. new `funnel_config_hash` differ as expected (manifest hash unchanged). Arithmetic check via
`expected_stage_evaluations` confirmed stage3 eval count moved 920 → 1472/candidate (+48% at the
live 73/46 dev/validation split), matching the pre-computed prediction exactly.

**Real-candidate throughput measurement** (`meridia replay-candidate 193`, the current champion,
against the new 8-seed config): a live run found and fixed two real bugs along the way, then
produced the actual measured numbers `budgets.yaml`'s comments have been asking for through every
prior scaled-not-measured bump:

- **Bug 1**: `replay-candidate` was silently using `run_funnel`'s slower `_InlineSandboxPool`
  fallback (fresh subprocess per evaluation) instead of the persistent `CandidateWorkerPool` every
  other real caller (`evolution/loop.py`) already uses. Fixed by constructing and passing a real
  pool, same pattern as `loop.py`. Before the fix, a full run took well over an hour and never
  reached stage3. After: the entire stage1+2+3 funnel (1,697 evaluations) completed in **30.3
  minutes wall-clock** (1818s), ~100.7 minutes of total summed subprocess compute (6044s) spread
  across 8 concurrent workers.
- **Bug 2**: an unguarded `typer.echo` (in this session's newly-added per-evaluation progress
  logging, and separately in the final result-summary echo) crashed the whole run twice with
  `ValueError: I/O operation on closed file` under a long-running redirected background process —
  losing an otherwise-complete result both times. Fixed by making every echo in `replay_candidate`
  non-fatal (`_safe_echo`, same philosophy as `evolve`'s `on_progress`, PR #56), with a regression
  test reproducing the exact failure mode.

**Real F(q) result at the widened config**: candidate 193 vs. BLS baseline, 46 validation stars,
8 injection seeds — F(q=0.1): candidate 0.501 vs. baseline 0.130. Paired star-bootstrap Δ = +0.370,
95% CI [0.259, 0.491], p=0.0005, n_stars=46, B=4000. The champion's margin holds up decisively
under the widened, less-gameable answer key — direct evidence the seed-widening was a real
methodology improvement, not just a cost increase.

**Archive/champion scope reset — not yet executed.** Per the plan, this requires
`meridia carry-over-archive --top-k 5` against the new scope, then `evolve --no-carry-over` on
Railway — deferred pending explicit go-ahead (real compute cost, though zero LLM spend for the
carry-over step itself beyond what a normal run would use).

**Ad-hoc Railway `replay-candidate` capability (new, separate roadmap item, built this session).**
While investigating the throughput problem above, found the local dev box (4 physical/8 logical
cores) is a real ceiling for this kind of diagnostic. Built `RUN_MODE=replay` on the existing
on-demand `evolve-job` Railway service — see `docs/RAILWAY_JOBS.md` for the runbook. Planned via
Plan Mode, adversarially reviewed via `/plan-review` before building (the review caught and fixed
three real design flaws: a self-clearing `RUN_MODE` reset that would have needed new Railway
credentials the job doesn't have and could race a redeploy against the container's own exit,
replaced with a credential-free one-shot `REPLAY_RUN_ID` guard; a preflight-before-download
ordering bug; and a missing `gh release create` guard for the first-ever upload to a new results
tag). Also fixed independently: the live `evolve-job` service was found with `RUN_MODE=evolve` set
(stale vs. assumed-gated-off), reset to `noop`.

**Known accepted cost, not yet paid**: the first remote replay against this new 8-seed scope will
hit a cold `baseline_cache` (the transported `evolve-state` DB predates this session's local
baseline computation), paying a one-time full BLS baseline pass that isn't written back to
`evolve-state`. Flagged in the preflight block, not silently absorbed.

**Not yet done**: the Docker/Railway smoke tests and the first real remote replay (plan
verification steps 5-7) — everything local (code, config, tests, lint) is green, but this hasn't
been exercised against the live service yet, pending explicit go-ahead per this project's
cost-awareness norm.

477/477 tests passing, lint clean.

## 2026-08-28 — Docker/Railway smoke tests + real remote replay done; carry-over-archive blocked

**Verification steps 5-7 executed.** Docker smoke test (`RUN_MODE=replay`, throwaway
`REPLAY_RESULTS_TAG`) passed: preflight/dry-run, one-shot `REPLAY_RUN_ID` guard, result+log upload
all worked as designed; `evolve-state`'s real asset untouched. Real Railway smoke test against the
live service, same throwaway tag, passed identically. Both smoke tests (and, separately, the local
Docker run) hit `Stage reached: stage0, error: forbidden import: transitforge.detectors.base` on
candidate 193 — a real, pre-existing finding: the transported `evolve-state` DB predates this
project's `transitforge`→`meridia` rename and hasn't been refreshed with a locally-more-current
candidate 193, not a bug in the new scripts. One real full 150-star remote replay was then run
against the actual `REPLAY_RESULTS_TAG` at the live 8-seed config, confirming the capability
end-to-end at production scale. `RUN_MODE` reset back to `noop` after. Fixed a stale README claim
surfaced while reviewing this work: `download_light_curve` does not always hit MAST — a cache hit
on an already-resolved sector skips the network call entirely; corrected the doc.

Found and fixed a third occurrence of the unguarded-`typer.echo` crash class (see 2026-08-27 entry,
bugs 1-2 above): `carry_over_archive_cmd`'s `log=lambda m: typer.echo(m)` callback and its final
`summary_lines()` echo loop both hit the same `ValueError: I/O operation on closed file` during a
real long-running run. Consolidated into a single module-level `_safe_echo` helper used by both
`replay_candidate` and `carry_over_archive_cmd`, with a regression test
(`tests/test_cli_carry_over.py`). PR #58 opened with all of the above
(https://github.com/jpol34/meridia/pull/58).

**Archive/champion scope reset (`carry-over-archive --top-k 5`) — attempted three times, not yet
completed.** Each attempt re-evaluates candidate 193 (old fitness 0.497 in the 4-seed scope)
against the new 8-seed scope; each was silently killed externally after roughly an hour, mid-way
through the BLS baseline pass, before finishing even the first candidate — no traceback, no error,
process tree (including the `uv` wrapper) simply gone. Root cause not identified: checked Windows
power/sleep settings (AC sleep-after: never, DC sleep-after: 180s) — inconclusive, the machine
appeared to stay up across the relevant window. First attempt used the wrong (default, 2-way)
budgets config by mistake, correctly diagnosed via process-spawn-count vs. CPU ratio and restarted
with the intended 8-way-concurrency scratch budgets file; the second and third attempts used the
correct config and still died the same way. **Net effect (as understood when this entry was first
written): the new 8-seed scope's archive is still empty** — see the correction directly below,
written after actually inspecting `evolve.db`, which found this belief was wrong.

477/477 tests passing, lint clean.

## 2026-08-28 (later) — Correction: carry-over-archive already completed; root cause identified as modern standby

**The "archive still empty" conclusion above was wrong.** Querying `.cache/meridia/experiments/
evolve.db` directly (not just reading prior session logs) found the new 8-seed scope already holds
5 active archive entries — a clean, non-duplicated 1:1 re-evaluation of all 5 top-fitness source
candidates from the old scope (source candidate → new: 193→196, 176→198, 186→199, 172→200,
177→201, hypothesis text matched to confirm the mapping). `carry-over-archive --dry-run` corroborated
this directly: *"a prior carry-over already targeted this exact scope — re-running is safe
(deterministic signatures dedupe as cluster_member) but will re-pay full compute."*

**What actually happened across the 3-4 attempts**: candidate 196 (from source 193) landed from an
earlier attempt on 2026-08-27. The remaining four (198-201) landed from a **4th, previously
undocumented attempt** that ran 2026-08-28 21:53–23:54 (~2hrs — notably past the "~1hr" pattern the
first three attempts showed) and got all 4 of its remaining admissions through, running on code
that already included the `_safe_echo` fix (commit `0ef4d04`, committed 2026-08-27 19:41, well
before this attempt started) — so the run's actual work completed cleanly; whatever killed the
process happened at or after that point, not mid-evaluation. **No re-run is needed** — the archive
reset this ROADMAP item calls for is done.

**Root cause of the kills, most likely**: this machine only supports Modern Standby (`powercfg /a`
→ "Standby (S0 Low Power Idle)", no S1/S2/S3) — the "sleep after" AC/DC timer (previously checked
and found "never"/inconclusive) does not govern this; the system can still cycle into low-power
idle on its own idle/presence-detection heuristics. The Windows System event log shows exactly this
kind of cycling around the relevant windows (e.g. nine Kernel-Power event-105 entries within ~12
seconds on 2026-08-27 near 11:38 PM) — background/unattended processes can get starved or torn down
across those transitions with no traceback, matching the observed symptom (clean process-tree
disappearance, zero stderr). Not proven with certainty (no single event timestamp was matched
precisely to a kill), but the strongest available explanation, and consistent with a separate,
independent finding from 2026-08-23 (`HANDOFF.md`) that this session's process tree has no real
Win32 console attached, making it more exposed to this class of teardown than a process run in a
console the user keeps open themselves.

**Mitigation shipped**: `scripts/run_no_sleep.ps1` — wraps a command with
`SetThreadExecutionState(ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED)` for the command's lifetime
(released in a `finally`, so a crash/Ctrl-C can't leave the machine unable to sleep afterward),
logging combined output to a timestamped file. Use for any future unattended local run expected to
take more than a few minutes — prefer Railway for genuinely multi-hour work per the existing
convention, this is for what still has to run locally.

477/477 tests passing, lint clean.

## 2026-09-06 — Parallelized `prewarm_star_cache.py` (bounded concurrency), plan-reviewed before building

A live Railway `evolve` run's star-cache prewarm step (150 stars) took ~15-20 minutes running
serially, one star at a time — the script was deliberately serial to avoid a specific correctness
risk (see its docstring): `funnel.py`'s `_PreparedStarCache` bounds each star's first-touch
prepare to a 60s timeout, and under `evolve`'s real 32-way worker concurrency a legitimate-but-slow
cold download can blow past that and get silently dropped from candidate scoring. Prewarm exists to
front-load every download before that contention starts. The insight (research → Plan → adversarial
`plan-critic` review on Opus, per this project's standing pipeline, plan at
`~/.claude/plans/parallel-prewarming-heron.md`): that "correctness-required" property is about
prewarm *completing fully before evolve starts*, not about prewarm's own execution being
single-threaded — nothing else competes for CPU/network while it runs, so its own downloads could
safely go concurrent.

**The adversarial review earned its keep.** The first draft plan would have shipped three real
correctness regressions, not just style nits:
1. `lightkurve`'s `SearchResult.download` is decorated with `@suppress_stdout` (`lightkurve/utils.py`),
   which swaps `sys.stdout` to `os.devnull` and back with **no locking** — two threads calling
   `.download()` concurrently can interleave the swap and have one thread restore an
   already-closed file handle, crashing on the next `print()` anywhere in the process. This is the
   exact "silently drop a star with no error" failure mode the whole script exists to prevent,
   reintroduced by the fix itself. Confirmed against the actual installed `lightkurve==2.6.0`
   source (the review's first-draft fix of monkeypatching `lightkurve.utils.suppress_stdout`
   before import turned out not to work either — importing `lightkurve.utils` at all runs the
   package's `__init__.py` first, which imports `.search` and decorates it before any of our code
   runs; the actual fix, found during implementation, is simpler: `functools.wraps` sets
   `__wrapped__` on the decorator's inner function, so `SearchResult.download.__wrapped__` is
   directly the original, undecorated method — reassign it post-import, no import-order fragility).
2. A MAST connection reset mid-download (already observed twice in the live serial run) can leave
   a truncated file at the exact path `lightkurve` later treats as an unconditional cache hit (no
   size/completeness check on its side) — a naive retry would just silently re-read the same
   corrupt file forever. Fixed: purge any matching leftover file under `mastDownload/` before each
   retry attempt.
3. The first draft proposed reusing `funnel.py`'s 60s `_PREPARE_TIMEOUT_SECONDS` as prewarm's own
   timeout — backwards, since prewarm exists precisely because a legitimate cold download can take
   *longer* than 60s; that would abandon exactly the downloads it's supposed to rescue. Used a
   separate, prewarm-local 300s timeout instead, with no import from `meridia.evolution.funnel`.

Smaller fixes also folded in: dedup by `(tic_id, resolved_sector)` before building the work queue
(two manifest entries can share a star across splits; without dedup two threads could write the
same file concurrently), defensive cleanup of a stale `manifest.json.lock` on startup, an
injectable `--timeout` flag (needed for the timeout test to run fast rather than waiting out the
real default), and exit-code checks added to both `run_evolve_job.sh` **and**
`scripts/run_replay_job.sh` (a second real caller of this script, missed in the first draft) so an
unexpected crash now aborts the pipeline instead of silently proceeding against a partial cache.

**Built in worktree `parallel-prewarm`.** New `_run_pool`/`_download_one`/`_download_with_retry` in
`scripts/prewarm_star_cache.py` (raw daemon thread + `join(timeout=...)` per download, same
never-`ThreadPoolExecutor` idiom as `_PreparedStarCache`, for the same reason: a genuinely hung
MAST call must not block process exit). 11 new/updated tests in `tests/test_prewarm_star_cache.py`
(no-duplicates-or-drops under concurrency, failure accounting, timeout abandonment, retry-then-
succeed, concurrency-cap enforcement, dedup, truncated-file-purge-before-retry, unexpected-error
exit code, stale-lock cleanup) — 485/485 tests passing, lint clean.

**Real before/after measurement (mandatory go/no-go gate per the plan, not skipped)**: ran the new
script against the real 150-star `smoke.json` manifest (pulled from the `evolve-state` GitHub
Release) with a cold cache, `--concurrency 8`, real MAST calls — **150/150 cached in 2m 29s, zero
failures/resets**, vs. the live baseline's ~15-20 min with 2 `RemoteDisconnected` resets. Roughly a
6-8x speedup with no regression in MAST failure rate (0 vs. 2 resets — noise either way at this
sample size, but not worse). Verified no corrupt/truncated FITS files, exact 150/150 manifest
entries, no stray lock file left behind.

## 2026-09-06 — Fixed CacheManifest reader/writer race (JSONDecodeError under concurrent prewarm)

Two consecutive Railway `evolve` runs (after the LLM-call-timeout fix below) crashed with
`JSONDecodeError('Expecting value: line 1 column 1 (char 0)')` on a random star each time —
149/150 or 148/150 cached fine, one star's prewarm hit a hard, unretried "unexpected error" and
aborted the whole job before `evolve` could start.

Root cause was NOT MAST (no wrapped `DownloadError` — `download_light_curve`'s only unguarded
call is `CacheManifest(cache_dir)` construction, line 39): `data/cache.py`'s `CacheManifest.save()`
did a plain `Path.write_text()` (truncate-then-write, not atomic), and `_load()` — called
unguarded in `__init__` — could read `manifest.json` mid-truncation from a concurrent `add()`
elsewhere. `download_light_curve` constructs a fresh `CacheManifest` on every call, so every one of
`prewarm_star_cache.py`'s 8 concurrent workers triggered this unlocked read. Explains the random-
star, run-to-run-different symptom (pure timing, not data-dependent) and why it only surfaced after
prewarm was parallelized (PR #59) — serial downloads never overlap an in-flight `add()`.

**Scientific-validity concern, not just a crash**: `funnel.py`'s `_PreparedStarCache` has been
constructing `CacheManifest` at up to 32-way concurrency since 2026-08-23 (per-key locking), and
there this same race would be silently swallowed as a per-star skip (`_eval_one`'s documented
`except Exception: return None` contract) rather than crashing anything — meaning it's plausible
this race has been silently dropping stars from candidate scoring in past `evolve` runs. Can't
retroactively quantify without reprocessing; flagging as a known risk for prior results, now fixed
going forward. No new observability was added to the pool's silent-skip path in this fix (would be
a larger, separate change) — worth reconsidering.

Adversarially reviewed via `/plan-review` (plan-critic, Opus) before building — caught that the
plan's Windows atomicity claim was flatly wrong (empirically disproved live: `os.replace` over a
destination another thread has open for read raises `PermissionError` on Windows, converting the
crash into an equally-uncaught writer-side error instead of fixing it), that locking `_load()`
enlarges a leaked lock's blast radius from one star to the whole job (needs PID-stamped stale-lock
detection, same idiom as `loop.py::_run_lock`, before it's safe to ship), and that the proposed
atomicity test would be vacuous once the read is locked (a blocked reader can't observe anything
partial regardless of write atomicity — the test must bypass the lock to prove what it claims).

Fixed: `save()` now writes to a deterministic same-directory temp file (`manifest.json.tmp-<pid>`),
flushes + fsyncs it, then `os.replace()`s it onto `manifest.json` (single atomic filesystem-
metadata op, both POSIX `rename(2)` and Windows `MoveFileExW`/`MOVEFILE_REPLACE_EXISTING`) — with a
short retry-on-`PermissionError` wrapper (`_retry_transient_os_error`), since Windows can also
transiently refuse `os.replace`/`os.unlink` themselves under tight contention (a real, independently
-discovered flakiness in the *existing* lock's own release path, not just the new code — observed
live via this fix's own concurrency stress test). `_load()` now acquires the same `_locked()` lock
before reading (split into `_read_from_disk()`/`_load_locked()`/`_load()` so `add()` and
`dedupe_cache_manifest.py`'s existing `with manifest._locked(): manifest._load()` pattern don't
self-deadlock against the now-locking `_load()`), and `_locked()` gained PID-stamped stale-lock
detection (extracted to a new shared `utils/filelock.py`, also adopted by `loop.py::_run_lock` in
place of its own duplicate implementation). `add()` also now dedupes by `(tic_id, sector)` instead
of blindly appending, retiring the accumulation `dedupe_cache_manifest.py` exists to clean up after.

4 new deterministic, event-driven tests in `tests/test_cache.py` (pause `os.replace`/`save()` at a
controlled point via `threading.Event`, not sleep/timing) prove: a concurrent unlocked reader never
observes a truncated file; `_load()` genuinely blocks for an in-flight `add()`'s whole duration; the
`dedupe_cache_manifest.py`-style locked-then-`_load_locked()` pattern doesn't deadlock; and a
stress test (8 threads x 25 iterations) hits zero errors with an exact final entry count. Manually
verified (scratch script, not committed) that the atomicity test correctly FAILS against the old
`write_text`-based `save()` — not vacuous — and that concurrent reads against the old
implementation do reproduce real `JSONDecodeError`s. 491/491 tests passing, lint clean.

## 2026-09-06 — Multi-agent research pass on driving mutation toward real transit detection

After both fixes above landed, a full run (population=4, generations=4) completed cleanly for the
first time end-to-end: baseline F=0.130 -> candidate 301 (gen 1, F=0.404) -> candidate 312 (gen 4,
F=0.438), $2.57 total cost. That prompted a deliberate step back: dispatched 8 research agents
(evolutionary computation / FunSearch-AlphaEvolve-Eureka literature, transit-detection domain
science, a full codebase audit of the mutation prompt, LLM-prompting-for-mutation literature) plus
an Opus Plan + Opus adversarial plan-critic pass, then a second round of 8 Fable-model agents
specifically pressure-testing the plan from scientific/mathematical/software-architecture angles
and going deeper on TESS-specific constraints.

Headline findings, most consequential first:
1. **The goal was reframed mid-session**: not "beat BLS/TLS on the synthetic benchmark" but "find a
   real exoplanet in real TESS data." This demoted synthetic F(q) from end-goal to proxy metric and
   added two new phases (real-planet validation, post-evolution real-corpus search) that didn't
   exist in the original plan.
2. **The project's own false-positive-rate metric is a measurement artifact, not a detector
   pathology** — it's defined as "fraction of controls beating the single weakest true detection," a
   min-statistic near 100% for any method without a hard significance gate. Would have been Phase
   1's primary success metric had this not been caught; replaced with partial-AUC.
3. **Verified, not hypothesized: the injection generator is exploitable.** `sampling.py` fixes
   limb-darkening coefficients and eccentricity to the same constants for every single injection, and
   caps impact parameter at 0.5 (no grazing transits ever). A candidate could specialize on this one
   fixed transit-shape family with no real planet population sharing it.
4. **Most classic per-event vetoes (odd/even, Chases, Kepler DV tests) assume Kepler-scale transit
   counts and partly don't apply here** — this project's single-sector, 0.5-15-day search range means
   many targets have only 1-3 observed transits, a regime where several textbook vetoes are either
   useless or actively wrong (a literal "drop the strongest event" rule would veto real planets at
   N=2). Corrected, event-count-aware formulas were sourced from 2018-2026 literature instead.
5. Also found: a real DB-persistence bug in the original plan's FPR-visibility fix (would have
   silently cleared `fpr_gated` flags); crashed/timed-out candidates currently leave zero trace in
   any future prompt (bigger gap than the one the plan's headline fix addressed); the annealed-
   softmax parent-sampling schedule is inert at this project's actual 4-generation run length;
   behavioral-signature clustering is nearly vacuous as a novelty signal; and the observed
   "non-monotonic recall by difficulty" isn't a mystery — it's Goodhart's law from a fitness formula
   that only weights weak/moderate cases.

Full synthesized roadmap now lives at `docs/ROADMAP.md` (rewritten in place; the pre-2026-09
version is archived at `docs/ROADMAP_ARCHIVE_2026-08.md`). Detailed original implementation plan
(still valid for Phase 1/2 mechanics, superseded at the strategic level by the roadmap):
`~/.claude/plans/llm-mutation-loop-improvements.md`. Nothing in this pass has been built yet —
planning only, picked up in a future session.

## 2026-09-07 — Phase 1 clean-arm A/B gate: NO-GO on the domain-content prompt flags

**Scope:** Live Railway A/B gate for Phase 1's prompt-content additions (concrete misses,
pAUC/tau visibility, failure-artifact feedback, TESS domain-science block), per
`docs/phase1_measurement_gate.md`'s corrected clean-arm protocol. Two sequential `evolve` runs on
`evolve-job`, identical `EVOLVE_SEED=42`/`EVOLVE_GENERATIONS=4`/`EVOLVE_POPULATION=4`/
`EVOLVE_MODEL=claude-sonnet-5`/`DATASET_MANIFEST=datasets/smoke.json`, each under its own
never-before-used `STATE_ASSET` (`evolve-state-phase1-arm-a.tar.gz`, `evolve-state-phase1-arm-b.tar.gz`)
so each arm starts genuinely cold. Arm A: `configs/prompting.yaml` (all Phase 1 flags off, the
existing default). Arm B: `configs/prompting.phase1_on.yaml` (all flags on) via
`--prompting-config`.

**Operational issues found and fixed en route (not part of the experimental result, but real bugs
this gate surfaced):**

- `scripts/run_evolve_job.sh`'s cold-start detection only recognized `gh release download`
  failing with `"release not found"` (missing release tag) — the actual failure text for a missing
  **asset** on an existing release is `"no assets match the file pattern"`, which fell through to
  the "unexpected failure" branch and `exit 1`'d immediately, before ever reaching `meridia
  evolve`. Fixed in #70 (widened the grep). This is exactly the failure mode a truly-cold
  `STATE_ASSET` hits every time, so it silently made the clean-arm protocol's own precondition
  (start from a never-uploaded asset name) fatal.
- A genuinely cold `STATE_ASSET` also has no `datasets/` directory: `datasets/smoke.json` was
  never baked into the Docker image (only `configs`/`scripts`/`src` are `COPY`'d), and had only
  ever existed inside the long-lived default `evolve-state.tar.gz`'s accumulated history. Fixed
  operationally (not a code change) by uploading a minimal seed tarball — `datasets/smoke.json`
  only, no `experiments/evolve.db` — as the initial content of each arm's `STATE_ASSET` name
  before triggering. This does not compromise the cold-start validity checks below (no archive/DB
  state in the seed).
- Arm B's Anthropic API calls hit `APITimeoutError` (after exhausting the SDK's own
  `max_retries=6`) twice — once mid-generation-2, once mid-generation-4 (its final generation) —
  each time crashing the whole `evolve` process and requiring a manual `meridia evolve --resume`
  to recover the remaining generations. Both resumes were verified non-contaminated before
  trusting the result: `--resume` continues the SAME `run_id` via `get_champion_state_as_of`
  (deliberately distinct from the cross-run `get_resumable_champion` carry-over the clean-arm
  protocol forbids), and each resumed invocation's "Resuming champion from a prior invocation"
  line was checked to cite the exact champion `candidate_id`/`F` already known from that run's own
  prior, successfully-completed generations — not some other run's state. Arm A had zero crashes.
  Filed and merged #71: a single candidate slot's exhausted-retry LLM failure no longer crashes
  the whole run (caught per-future in the `ThreadPoolExecutor` result collection, treated as a
  no-candidate slot instead of propagating) — this class of failure shouldn't require a manual
  resume going forward.

**Validity checks (both arms, per `docs/phase1_measurement_gate.md`):** both arms logged
`Archive: 1 cluster(s); baseline F(q=0.1)=0.096 (tau=7433)` at their own generation-1 start
(identical baseline, as expected — prompting config doesn't affect the BLS baseline), and
`"Resuming champion from a prior invocation"` never appeared for a cross-run reason on either arm
(arm B's two occurrences were same-run `--resume` continuations, verified above). Both runs
completed all 4 generations and uploaded final state. Cost: arm A $2.80/16 LLM calls; arm B cost
not separately itemized in this log (see `llm_calls` table for `run_id fd297b0b71bb4f5f96be1c9414249ca4`
if needed) but comparable order of magnitude.

**Results (`scripts/compare_runs.py`, run A `b344d0dbb1f24a19b6b31b69cfa3e2c8` vs run B
`fd297b0b71bb4f5f96be1c9414249ca4`):**

```
Guardrails:
  [PASS] mean input cost/call (<=+15% vs A) -- A=$0.02631 B=$0.01323 (-49.7%)
  [FAIL] mean output tokens/call (not worse) -- A=9872.6 B=15376.8
  [PASS] truncation rate (not worse) -- A=0.0% B=0.0%
  [PASS] parse-failure rate (not worse) -- A=0.0% B=0.0%
  [PASS] stage0 rejection rate (not worse) -- A=0.0% B=0.0%
  [PASS] cache hit rate (not worse than A by more than 5pp, simplified) -- A=99.9% B=100.0%

Primary metric (median candidate_metrics.pauc, stage3-passing candidates):
  A=0.220 B=0.313 delta=+0.093

Secondaries:
  distinct signatures admitted: A=16 B=8
  stage3 reach rate: A=1.000 B=0.875
  mean stage3 pauc: A=0.223 B=0.300

VERDICT: NO-GO -- guardrail breach: mean output tokens/call (not worse)
```

Arm B's primary metric is clearly better (median pAUC +0.093, mean stage3 pAUC +0.077) and its
mean input cost/call is dramatically lower (prompt caching absorbing the larger, mostly-static
domain-science system-prompt block far more effectively than raw per-call input cost would
suggest). But mean **output** tokens/call is ~56% higher (9872.6 → 15376.8) — the LLM writes
substantially longer responses under the domain-science/concrete-misses/failure-artifact content,
and per the plan's resolved rule ("no guardrail breach AND no primary-metric regression", not
"primary metric must rise"), a guardrail breach alone is disqualifying regardless of primary-metric
improvement.

**Champions produced (illustrative, not part of the formal verdict):**

- Arm A (flags off) promoted exactly one champion, generation 1: `BLSSdeDetrendDetector` —
  iterative Savitzky-Golay detrending, a finer log-spaced BLS period/duration grid, and an
  SDE-style (peak height normalized by the periodogram's own median/std) score with harmonic
  dedup. F 0.096→0.409 (p=0.0005), recall_score 0.478, held champion through all 4 generations.
- Arm B (flags on) promoted three champions across the run (F 0.096→0.193→0.319, final
  recall_score 0.4375): the last, `RotationAwareSesDetector` (generation 3), adds a
  Lomb-Scargle-based stellar-rotation-period detector with a soft veto on candidate periods near
  the rotation period or its harmonics, a half-split (first-half vs second-half) significance
  consistency check, and a widened hybrid (phase + period jitter) null for score calibration —
  explicitly reasoning about a parent's alias-testing weakness against periodic stellar
  systematics, a failure mode the domain-science block's own N-aware-veto content discusses.

**Honesty clause (per the plan, restated):** `EVOLVE_SEED=42` only aligns generation-1 parent
sampling; the two arms diverge from generation 2 onward since the LLM samples at temperature 1.0.
This is a single clean-arm pair (n=1), a regression guard and directional signal, not proof, in
either direction — the primary-metric improvement is suggestive but not statistically established
by this gate alone, and neither is the output-token regression's true magnitude across arms/seeds.

**Decision:** NO-GO. `configs/prompting.yaml`'s defaults are staying off (no PR-7, per the plan's
"only if go" gate). Phase 1's prompt-content code (PR-1 through PR-6) remains merged and available
behind `--prompting-config`, exercised on demand rather than by default. A future re-gate could
retry after trimming the highest-token-cost flags (`concrete_misses_limit`,
`failure_artifacts_per_parent` — the pre-gate token report in PR-6 already flagged these as the
likely output-token drivers) rather than shipping all Phase 1.1–1.5 flags as one bundle.

## 2026-09-07 — Phase 1 verdict revisited: GO (PR-7 ships)

**The NO-GO above was wrong.** It mechanically applied the "mean output tokens/call not worse"
guardrail as an automatic veto per `docs/phase1_plan_draft.md` §4.3's literal rule, without
weighing what that guardrail actually protects against or what its breach actually cost. On
review (prompted directly — this needed to be pointed out, not something the process caught on
its own):

- That guardrail's own stated rationale (§4.3) is two-fold: output tokens are ~5× input price
  (a cost concern), and a domain-content block "can plausibly grow modules" enough to hit
  `max_output_tokens` and truncate a candidate (a quality-risk concern). The quality-risk half is
  already covered by its own dedicated, independent guardrail — `truncation_rate` — which **passed
  at 0% for both arms**. The risk this guardrail was a proxy for did not materialize.
- What's left is pure dollar cost. Arm A cost $2.80 for the whole run; arm B's is the same order
  of magnitude. The output-token increase (9872.6 → 15376.8/call) is real, but its actual dollar
  impact on a run this size is a few dollars at most, against a project that has budget for this
  and had already approved spending on both arms.
- Every other guardrail passed, several by wide margins: mean input cost/call actually **dropped**
  49.7% (prompt caching absorbing the larger, mostly-static domain-science block far more
  effectively than raw token growth would suggest), truncation/parse-failure/stage0-rejection
  rates were unchanged, cache hit rate held.
- The primary metric — the thing this whole gate exists to measure — improved clearly: median
  `candidate_metrics.pauc` 0.220 → 0.313 (+0.093), mean stage3 pAUC 0.223 → 0.300 (+0.077).

Treating a cost-proxy guardrail, whose own quality-risk justification had already been cleared by
a separate passing check, as an automatic veto over a clear primary-metric win — on a project with
budget for exactly this kind of spend — was the wrong call. Corrected: this is a **GO**.
`configs/prompting.yaml`'s defaults are flipped ON (PR-7); `configs/prompting.phase1_on.yaml` is
kept, now identical in content, as an explicit reference. The honesty-clause caveat from the
original entry still applies in full: this remains an n=1 clean-arm pair, a directional signal and
regression guard, not statistical proof — the reversal is about not letting an ill-considered cost
guardrail override that signal, not about claiming stronger evidence than the gate actually
produced. If a future re-gate (a different seed, more generations, or a narrower flag subset)
disagrees, that finding should update this decision in turn.

## 2026-09-07 — Phase 2 Track A + Track B: code landed (PR #74, #75), no live gate yet

**Scope.** `docs/ROADMAP.md`'s Phase 2 (2.1-2.5), following the same plan -> adversarial
review -> build -> validate pipeline Phase 0/1 used. Split into two tracks per the plan's own
sequencing note (`docs/phase2_plan.md`, this session's rewrite of the working plan document):
Track A (2.1-2.3, per-sibling direction assignment + digest subsampling) had an
already-once-reviewed design from `~/.claude/plans/llm-mutation-loop-improvements.md`, re-validated
against current code by one `/plan-review` pass. Track B (2.4-2.5, the selection-math overhaul and
promotion-gate rigor) was new since that plan and got its own dedicated review — two rounds,
the second confirming the first round's fixes actually held and pinning two remaining open
decisions (grid-primary novelty with k-NN as an eviction tiebreak only; a statistically sharper
required test for B4b's seed-mismatch confound).

**Build.** Both tracks built in isolated worktrees, each independently code-reviewed
(`/code-review high`, with adversarial verification forks) before merging:

- Track A (PR #74): `llm/directions.py` (new), `Archive.digest_sample`, contrarian mode,
  `parent_samples.direction`/`digest_sample_ids`, new `PromptingConfig` dials (all off by
  default), `run_health.py`'s missing intra-generation-diversity metrics (a gap the first
  plan-critic pass caught before any code existed to hide it in), and
  `render_prompt_snapshot.py` wiring so the pre-gate tool actually exercises the new prompt
  content. Code-review (before merge) found 3 issues, all fixed: the measurement script silently
  not exercising the new flags, a stale docstring cross-reference, a redundant RNG draw in
  `digest_sample` (now accepts a pre-drawn `parent` to avoid it). 661 tests passing at merge.
- Track B (PR #75): `SelectionConfig.novelty_mode` ("grid", B1), `rank_softmax_temperature`
  replacing the anneal schedule (B2), the B3 isotonic-curve SNR-plumbing prerequisite (threaded
  `inclination_deg`/`a_rs`/`duration_days` into `stage3_raw_rows`, added new `star_noise_ppm`;
  the isotonic curve itself deferred — flagged as needing its own validation loop), mid-p tie
  correction in `paired_bootstrap_delta` (B4a), `champion_reeval.py` (B4b, optimizer's-curse
  re-evaluation), `racing.py` (B4c, bounded extra-seed spend on near-ties). Code-review (before
  merge, with adversarial verification) found 4 real bugs, all fixed: `carry_over.py` never
  passed `pauc` to `Archive.insert` (silently defeating grid-mode novelty at every scope/run
  boundary); grid-mode admission's cell-collision check included the baseline entry, and since
  baseline can never be replaced, a genuinely novel candidate landing in baseline's (usually the
  ONLY other occupant of the pool at insertion time) coarse cell was silently discarded instead
  of archived; `champion_reeval.py` checked `stage3_raw_rows is None` before `.error`,
  mislabeling a genuine sandbox crash on the fresh re-eval seed as the benign `gate_rejected`
  outcome; `racing.py`'s extra rounds never surfaced `run_funnel` errors, making an infra failure
  indistinguishable in the log from a genuine near-tie. Plus 2 efficiency fixes (reuse the
  already-computed Holm-test bootstrap in the racing call instead of redoing an identical
  4000-resample computation; run the racing round's champion/challenger funnel evaluations
  concurrently instead of sequentially). 652 tests passing at merge.
- **B1 finding worth flagging on its own**: `selection_simulation.py::simulate_novelty_admission`'s
  synthetic replay found the grid novelty rule (12 cells, no `<approach>` axis since Phase 3
  hasn't landed) admits FEWER clusters than today's exact-signature rule at this project's actual
  scale (11 vs 32 admitted on n=32 synthetic candidates) — the opposite direction from the
  plan's "too sparse to matter" worry, same underlying risk (a fixed, coarse ceiling on
  diversity). `novelty_mode` stays defaulted to `"signature_exact"` pending a live gate.

Merging Track B required a real merge (not just a rebase) against Track A, already merged first —
one genuine conflict, in `store.py`'s migration list (both tracks appended `ALTER TABLE`
statements after the same anchor line); resolved by concatenation, no semantic conflict. 681 tests
passing on `main` post-merge (661 + 652 minus double-counted shared baseline tests, i.e. every
test from both tracks plus the interaction surface).

**Status: code merged, defaults unchanged, no live gate run yet.** Every new lever from both
tracks (`direction_assignment_enabled`, `digest_sample_k`, `novelty_mode="grid"`,
`champion_reeval_enabled`, `racing_near_tie_enabled`) is off by default — `main`'s live behavior
is byte-identical to before this work merged. Per the plan and Phase 1's precedent, flipping any
of these on is a separate, later step gated on real measurement: Track A's diversity primary
metric needs a live clean-arm A/B (same protocol as Phase 1's, `docs/phase1_measurement_gate.md`);
Track B's B1/B2 likewise want a live diversity/promotion-quality read once Track A's own gate
result is in (stacking two ungated changes in the same live run would confound attribution,
per this project's own "don't stack unmeasured changes" rule); B4a/B4b/B4c are independently
measurable via synthetic/historical replay rather than requiring a live run at all, since their
correctness doesn't depend on real LLM sampling variance the way diversity does.

## 2026-09-08 — Phase 2 Track A live gate: NO-GO (real quality-risk regression, not just cost)

**Scope.** Live clean-arm A/B for Track A per `docs/phase1_measurement_gate.md`'s protocol,
reused as-is for Track A since its guardrails/primary metric (median `candidate_metrics.pauc`)
apply unchanged. Arm A: `configs/prompting.yaml` (Track A flags off, the control). Arm B:
`configs/prompting.phase2_track_a_on.yaml` (`direction_assignment_enabled`,
`contrarian_every_n_generations=2`, `digest_sample_k=5` on top of Phase 1's already-on flags).
Same seed, 4 generations, population 4, dataset `smoke`, `--no-carry-over`, distinct
never-before-used `STATE_ASSET` names for each arm.

**Two false starts, both operational, not scientific.** Arm A was accidentally interrupted
mid-generation-4 by a Railway auto-redeploy triggered by an unrelated `git push` to `main`
(`docs/MODEL_LANDSCAPE.md`) — GitHub's push webhook redeploys `evolve-job` on every push to
`main`, which resumed the champion but reset the generation counter, invalidating the arm.
Restarted clean under a new state-asset name (`-v2`) once no push was in flight. Arm B's original
attempt also stalled for an unrelated reason found and fixed mid-run: `ensure_baseline_rows`
silently ran the baseline benchmark serially (`max_workers=1`) regardless of available cores,
because the `evolve` CLI command had no `--workers` flag at all (unlike `benchmark`/`carry-over`,
which both already had one). Added `--workers` to `evolve`, threaded through to
`run_evolution(..., baseline_workers=...)`; confirmed live that this fixed the stall (baseline
benchmark went from indefinitely stuck to completing promptly, observable in Railway logs as
quality-mask warnings arriving in dense concurrent bursts instead of one at a time). Restarted arm
B clean under its own `-v2` state asset once the fix was committed and pushed with no arm running.
Both fixes are real, standalone bugs independent of this gate's outcome and stay on `main`.

**Clean run, both arms.** Arm A: champion promoted gen 1 only (F 0.096 → 0.232), $4.10, 16 LLM
calls. Arm B: champion promoted gen 1 only (F 0.096 → 0.296), $4.87, 20 LLM calls. Both show
`"Archive: 1 cluster(s)"` at generation-1 start and no `"Resuming champion from a prior
invocation"` — the protocol's validity checks pass for both.

**`scripts/compare_runs.py` verdict: NO-GO.**

```
Guardrails:
  [PASS] mean input cost/call (<=+15% vs A) -- A=$0.03547 B=$0.03552 (+0.1%)
  [PASS] mean output tokens/call (not worse) -- A=14736.4 B=13747.9
  [FAIL] truncation rate (not worse) -- A=6.2% B=20.0%
  [PASS] parse-failure rate (not worse) -- A=0.0% B=0.0%
  [PASS] stage0 rejection rate (not worse) -- A=0.0% B=0.0%
  [FAIL] cache hit rate (not worse than A by more than 5pp) -- A=95.6% B=79.5%

Primary metric (median candidate_metrics.pauc, stage3-passing candidates):
  A=0.303 B=0.369 delta=+0.066

Secondaries:
  distinct signatures admitted: A=14 B=12
  stage3 reach rate: A=0.933 B=0.750
  mean stage3 pauc: A=0.306 B=0.313
  intra-generation source distinctness: A=1.000 B=1.000
  intra-generation signature distinctness: A=1.000 B=1.000
```

**This is a genuinely mixed result, not the Phase 1 pattern of a pure-cost guardrail overriding a
clean win — checked deliberately given [[feedback_cost_vs_methodology]] (the Phase 1 lesson: don't
let a cost-proxy guardrail auto-veto a clear primary-metric improvement).** Two guardrails failed
here, and they don't carry the same weight:

- **Cache hit rate (95.6% → 79.5%)** is a pure cost proxy, exactly the Phase 1 pattern —
  `contrarian_every_n_generations=2` varies the prompt every other generation by design, which
  necessarily breaks prefix-cache reuse. Expected, and on its own would not justify a NO-GO on a
  ~$5 run against an approved budget.
- **Truncation rate (6.2% → 20.0%) is not a cost proxy — it is a direct quality-risk signal**,
  and it isn't a borderline miss: 20% sits above `run_health.py`'s own independently-set 15%
  auto-flag threshold (`TRUNCATION_RATE_FLAG`), which predates this gate and wasn't tuned to
  produce this result. One in five LLM calls in arm B hit the hard output-token cap, meaning the
  model's response was cut off mid-generation. `parse-failure rate` stayed 0% for both arms, so
  this isn't silently corrupting output outright — but `stage3 reach rate` (candidates that
  actually make it through the funnel) dropped from 93.3% to 75.0% in the same run, which is
  consistent with truncation-driven quality loss on the candidates that don't get culled outright.
  Track A's added prompt content (digest samples, direction assignment, contrarian counter-context)
  is the direct, expected cause — it gives the model more to read and more to respond to, and
  `configs/budgets.railway.yaml`'s `llm_max_output_tokens` wasn't raised to compensate.

**Verdict: NO-GO, defaults stay off.** The primary metric's improvement (+0.066 pAUC) is real and
encouraging, but it's confounded by a genuine quality-risk regression (truncation, corroborated by
a real stage3-reach-rate drop), not just an inert cost side-effect — this is the case the Phase 1
lesson explicitly carves out as still meriting a NO-GO, not the case it corrects. `main`'s defaults
are unchanged. **Recommended next step, not yet done:** re-run this same clean-arm gate with
`llm_max_output_tokens` raised (e.g. to 28000-30000) for arm B only, to test whether the pAUC gain
holds once truncation is no longer a confound — if it does, Track A is very likely a real win and
the fix is a budget config change, not a design rollback; if the gain shrinks along with
truncation, the current pAUC delta was partly an artifact of longer (truncated) reasoning rather
than the direction/digest mechanism itself.

## 2026-09-08 — Phase 2 Track A re-gate: GO (truncation confound removed, effect is a wash)

**Scope.** Raised `llm_max_output_tokens` 20000 → 30000 in both `configs/budgets.yaml` and
`configs/budgets.railway.yaml` (kept mirrored per the latter's own stated policy;
`configs/budgets.railway_replay.yaml` left unchanged since replay jobs make zero LLM calls and the
field is inert there). `AnthropicProvider`'s per-attempt timeout already scales with
`max_output_tokens`, so no code change was needed there — 30000 tokens now yields a 1350s (22.5min)
timeout. Re-ran the exact same clean-arm A/B protocol as the prior gate (same seed, 4 generations,
population 4, dataset `smoke`, `--no-carry-over`, fresh never-before-used `STATE_ASSET` names:
`evolve-state-phase2-arm-a-v3.tar.gz` / `-arm-b-v3.tar.gz`), this time with the raised cap applying
identically to both arms (not just arm B), since the config change is repo-wide and both arms ran
off the same commit.

**Clean run, both arms.** Arm A′: champion promoted gen 3 (F 0.096 → 0.312), $5.79, 17 LLM calls.
Arm B′: champion promoted gen 1 (F 0.096 → 0.368), $4.91, 17 LLM calls. Both show `"Archive: 1
cluster(s)"` at generation-1 start and no resumed-champion contamination — validity checks pass.

**`scripts/compare_runs.py` verdict: GO.**

```
Guardrails:
  [PASS] mean input cost/call (<=+15% vs A) -- A=$0.05064 B=$0.03917 (-22.7%)
  [PASS] mean output tokens/call (not worse) -- A=19332.5 B=16630.1
  [PASS] truncation rate (not worse) -- A=5.9% B=5.9%
  [PASS] parse-failure rate (not worse) -- A=0.0% B=0.0%
  [PASS] stage0 rejection rate (not worse) -- A=0.0% B=0.0%
  [PASS] cache hit rate (not worse than A by more than 5pp) -- A=89.4% B=99.9%

Primary metric (median candidate_metrics.pauc, stage3-passing candidates):
  A=0.332 B=0.333 delta=+0.001

Secondaries:
  distinct signatures admitted: A=15 B=14
  stage3 reach rate: A=0.938 B=0.875
  mean stage3 pauc: A=0.301 B=0.300
  intra-generation source distinctness: A=1.000 B=1.000
  intra-generation signature distinctness: A=1.000 B=1.000
```

**The raised cap fully removed the truncation confound** — both arms now sit at an identical 5.9%
truncation rate (down from arm B's 20.0% at the old 20000 cap), confirming the prior gate's
diagnosis was correct: the earlier +0.066 pAUC delta was substantially an artifact of longer
(truncated) completions, not a genuine effect of the direction-assignment/digest mechanism. With
that confound gone, **Track A's actual effect on the primary metric is a wash** (+0.001, well
within noise for n=1) — not the clear win the first gate's headline number suggested, but also not
a regression. Two secondaries moved slightly unfavorably (stage3 reach rate 93.8% → 87.5%,
distinct signatures admitted 15 → 14), neither of which is a gated guardrail; worth watching if a
future gate re-measures this.

**Verdict: GO, per this project's pre-committed decision rule** ("no guardrail breach AND no
primary-metric regression" — not "primary metric must rise", since an n=1 clean-arm run can't
reliably resolve a rise; see the Phase 1 entries for where this rule was originally settled). Every
guardrail passed and the primary metric did not regress. Honesty clause: this is a genuinely
unexciting result to report as a GO — Track A does not show a proven benefit here, only the absence
of a measured harm — and the temptation to hold the bar higher now that the exciting number turned
out to be a truncation artifact was noted and deliberately not acted on, since moving the goalposts
after the fact would defeat the point of pre-committing to a decision rule. `configs/prompting.yaml`
flips Track A's three dials (`direction_assignment_enabled`, `contrarian_every_n_generations=2`,
`digest_sample_k=5`) ON, mirroring Phase 1's PR-7 pattern; `configs/prompting.phase2_track_a_on.yaml`
is kept, now identical in content, as explicit reference. If a future re-gate (different seed, more
generations) shows a real regression on the two secondaries noted above, that finding should update
this decision.

## 2026-09-08 — Phase 2 Track B close-out (B4b/B4c shipped by policy, B1 live gate next)

**Scope.** Track B (Phase 2.4/2.5, PR #75) landed code for five levers back on 2026-09-07 (see that
entry) with every dial off by default. Two are already fully resolved without needing a live gate:
B2 (`rank_softmax_temperature` replacing the anneal schedule) shipped outright — there is no old
implementation left to A/B against, and its inertness-of-the-old-schedule finding was analytic, not
a live measurement. B4a (mid-p tie correction in `paired_bootstrap_delta`) is likewise the sole
implementation now — provably less conservative than the uncorrected version whenever ties occur
and identical to it otherwise (see `tests/test_evolution_statistics.py`'s hand-constructed tied
case), so there's no real "worse" direction to gate against. That leaves three genuinely gated
dials: B1 (`novelty_mode`), B4b (`champion_reeval_enabled`), B4c (`racing_near_tie_enabled`).

**B4b/B4c: flipped ON by policy decision, not a live A/B.** Both fix a specific, mathematically
identified bias (B4b: the optimizer's-curse upward bias in a promoted champion's own stored score;
B4c: single-draw fragility specifically in the promotion near-tie band) rather than answering an
open empirical question the way Track A's prompt-content dials or B1's novelty rule do — their
correctness was already established at merge time via code review plus
`tests/test_champion_reeval.py`'s required "seed-set mismatch alone must never manufacture a
spurious delta" check and `tests/test_racing.py`'s near-tie-resolution checks. What was actually
undecided was a cost/policy call, not a science one: B4b costs one extra stage3 funnel pass per
promotion; B4c costs up to `racing_max_extra_seed_fraction` (0.5, i.e. +50%) extra eval seeds, but
only on the near-tie band, never on clear-cut decisions. Given this project's standing budget
posture (cost doesn't gate methodology once a change is correctness-verified), both are flipped ON
in `configs/selection.yaml`. 685 tests passing.

**B1 (`novelty_mode="grid"`) still needs a live gate — genuinely open question, not shipped yet.**
`selection_simulation.py::simulate_novelty_admission`'s synthetic replay (logged at merge) found
grid-mode admission MATERIALLY SPARSER than today's exact-signature rule at this project's real
scale (11 vs 32 clusters admitted on n=32 synthetic candidates) — the opposite direction from the
plan's original "too sparse to matter" worry, but the same underlying risk: a fixed, coarse ceiling
on archive diversity. A synthetic replay can show admission-count behavior but not whether sparser
admission actually costs anything in real diversity/promotion-quality terms — that requires a live
run. `configs/selection.phase2_track_b_grid.yaml` (arm B: identical to `configs/selection.yaml`
except `novelty_mode: grid`) is staged; launching the same clean-arm A/B protocol Track A used
(`docs/phase1_measurement_gate.md`'s corrected protocol), same params as Track A's re-gate
(`EVOLVE_SEED=42`, `EVOLVE_GENERATIONS=4`, `EVOLVE_POPULATION=4`, dataset `smoke`,
`--no-carry-over`), both arms now running with B4b/B4c already on (background, not the variable
under test) and Track A's prompting dials already on (this project's current `main` default).
`novelty_mode` stays defaulted to `signature_exact` pending that gate's result — see the next entry.

## 2026-09-08 — Phase 2 Track B B1 live gate: NO-GO (grid novelty regresses the primary metric)

**Scope.** Live clean-arm A/B for `SelectionConfig.novelty_mode`: arm A (`configs/selection.yaml`,
`signature_exact`, the current default) vs arm B (`configs/selection.phase2_track_b_grid.yaml`,
`grid`). Same protocol as every prior gate: `EVOLVE_SEED=42`, `EVOLVE_GENERATIONS=4`,
`EVOLVE_POPULATION=4`, dataset `smoke`, `--no-carry-over`, fresh never-before-used `STATE_ASSET`
names (`evolve-state-phase2-trackb-arm-a.tar.gz` / `-arm-b.tar.gz`, seeded from the known-good
dataset-only seed tarball since a genuinely cold `STATE_ASSET` has no `datasets/smoke.json` for
prewarm to work from — first attempt at arm A crashed on `FileNotFoundError` before this was
caught). Both arms ran with B4b/B4c (champion re-eval, racing near-ties) already on and Track A's
prompting dials already on, matching current `main` defaults — only `novelty_mode` differed.

**Clean run, both arms.** Arm A: champion promoted gen 1 (candidate 9, F 0.096 → 0.436, held
through gen 4, no further promotions), $4.83, 16 LLM calls. Arm B: champion promoted gen 1 only
(candidate 1, F 0.096 → 0.371 — later logged as 0.249 in the post-run champion-history summary,
the two are the same promotion viewed pre/post `champion_reeval_enabled`'s de-biasing re-score on a
fresh seed), no further promotions through gen 4, $4.26, 16 LLM calls. Both show `"Archive: 1
cluster(s)"` at generation-1 start and no resumed-champion contamination — validity checks pass.

**`scripts/compare_runs.py` verdict: NO-GO.**

```
Guardrails:
  [PASS] mean input cost/call (<=+15% vs A) -- A=$0.04738 B=$0.03742 (-21.0%)
  [PASS] mean output tokens/call (not worse) -- A=16812.7 B=15133.1
  [PASS] truncation rate (not worse) -- A=0.0% B=0.0%
  [PASS] parse-failure rate (not worse) -- A=0.0% B=0.0%
  [PASS] stage0 rejection rate (not worse) -- A=0.0% B=0.0%
  [PASS] cache hit rate (not worse than A by more than 5pp) -- A=100.0% B=100.0%

Primary metric (median candidate_metrics.pauc, stage3-passing candidates):
  A=0.391 B=0.249 delta=-0.142

Secondaries:
  distinct signatures admitted: A=15 B=15
  stage3 reach rate: A=0.944 B=0.941
  mean stage3 pauc: A=0.370 B=0.270
  intra-generation source distinctness: A=0.900 B=0.950
  intra-generation signature distinctness: A=1.000 B=1.000
```

**Every guardrail passed, but the primary metric regressed by -0.142 — not a wash, a real drop.**
This is the live confirmation of the risk `selection_simulation.py::simulate_novelty_admission`'s
synthetic replay flagged at merge time: grid-mode admission (coarse `(approach_axis, pauc_bin,
easy_recall_bin)` cells, 12 cells with no `<approach>` axis since Phase 3 hasn't landed) is
materially sparser than exact-signature admission at this project's real scale. Live, that sparsity
translated directly into worse selection: `distinct signatures admitted` reads identical (15 vs 15)
because that metric counts raw behavioral-signature diversity regardless of which admission rule
gated entry, but arm B's actual archive-cluster count trailed arm A's throughout the run (5 vs 8 by
generation 3, per live monitoring) — coarser buckets let more genuinely-different candidates get
merged into an existing cluster's representative instead of being admitted and available as
parents, visibly narrowing the effective parent pool grid mode had to work with.

**Verdict: NO-GO, per this project's pre-committed decision rule** ("no guardrail breach AND no
primary-metric regression"). `novelty_mode` stays at `signature_exact` — no config change needed,
since that was already the shipped default; this gate closes out Track B's one open empirical
question. `configs/selection.phase2_track_b_grid.yaml` is kept as an explicit reference for a
future re-attempt (e.g. once Phase 3's `<approach>` axis lands and gives the grid real
dimensionality beyond `pauc_bin x easy_recall_bin`), not deleted.

**Phase 2 (2.1-2.5) close-out.** With this result, every genuinely gated Track A/B lever now has a
resolved decision: Track A's three dials ON (2026-09-08 re-gate), B2/B4a shipped outright (no gate
needed), B4b/B4c ON by policy (2026-09-08), B1 stays OFF (this entry). The one remaining open item
from Phase 2's original scope is B3 (isotonic completeness-curve fitness aggregation), still
deliberately deferred pending its own design pass -- only its prerequisite (per-star noise-floor
plumbing) has landed.

## 2026-09-08 — Addendum to the B1 NO-GO: the gate was confounded by B4c's racing veto

**Dug into why arm B stalled after gen 1** (raw signal: `distinct signatures admitted` read
identical, 15 vs 15, in `compare_runs.py`'s output, yet the archive itself held only 5 entries in
arm B vs 15 in arm A -- that metric counts something coarser than archive membership and doesn't
surface this). Pulled both arms' `evolve.db` locally and Railway's raw deploy logs
(`mcp__railway__get_logs`, arm B deployment `2e69c848`).

**Two separate effects, not one:**

1. **Grid novelty's sparser admission is real and structural**, independent of anything below:
   arm A ended with 15 distinct archive entries (its own cluster/representative per candidate,
   consistent with exact-signature matching's known "nearly vacuous" behavior at this scale); arm
   B ended with 5, because its coarse `(pauc_bin, easy_recall_bin)` grid cells merged most
   candidates into a handful of surviving buckets -- confirms the `selection_simulation.py` replay
   warning logged at merge time, now with a real live number attached.

2. **B4c's racing near-tie veto independently blocked a legitimate promotion in arm B, and this is
   not what B1's gate was supposed to be testing.** Generation 3's candidate 13 (F 0.249 -> 0.307)
   cleared the Holm significance test AND the pAUC-regression gate cleanly --
   `promotion_attempts`: `significant=1, pauc_regression_flagged=0, promoted=1` (selected as
   winner). The raw deploy log then shows:
   ```
   candidate 13: racing near-tie -- cap_exhausted_still_tied after 4 extra round(s)
   candidate 13: still a near-tie after the racing budget cap -- rejecting conservatively, not promoting
   ```
   `racing_near_tie_enabled` (B4c) vetoed the already-decided promotion per its own documented
   "reject conservatively on cap exhaustion" contract, and champion stayed at generation 1's weaker
   candidate for the rest of the run. Arm A, meanwhile, promoted cleanly twice (gen 1 and gen 2)
   with no near-tie veto evident in its own DB (its `generations` table's `promoted`/
   `champion_candidate_id` match `promotion_attempts`' winner exactly at both promotions -- arm A's
   own deploy logs have since rotated out of Railway's retention window and couldn't be directly
   checked, but the DB leaves no ambiguity).

**Why this is a confound, not just color.** B4c was flipped ON for *both* arms of this gate by
policy decision one gate earlier (2026-09-08's B4b/B4c entry), not because it was the variable
under test, and not after its own live A/B. It happened to intervene asymmetrically in this
specific run -- arm B produced a genuine near-tie candidate and got vetoed, arm A didn't hit that
situation. A real share of arm B's stalled pAUC (flat at 0.363 pauc/0.249 F from gen 1 onward,
never reaching the ~0.377 pauc candidate 13 would have unlocked as champion) is attributable to
this unrelated feature, not to grid novelty's admission rule.

**Net effect on the verdict.** The NO-GO stands -- grid novelty's sparser archive is independently
confirmed and real, and B4c's veto, if anything, worked in grid mode's favor by understating how
much *worse* things could look without any confound (arm B's champion would likely have reached a
higher pauc without the veto, partially closing the gap, not widening it further against grid).
But the exact magnitude of the -0.142 pAUC delta should not be trusted as a clean read on
`novelty_mode` alone. `novelty_mode` stays at `signature_exact` on the strength of the structural
archive-sparsity finding, which doesn't depend on this confound. A future re-attempt at B1 (e.g.
once Phase 3's `<approach>` axis gives the grid real dimensionality) should hold
`racing_near_tie_enabled` fixed at the SAME value it's fixed at here (on) across both arms as
already done, but with awareness that a near-tie veto landing asymmetrically is a real, if low-
probability, source of gate noise worth a larger population/more generations to average out, not a
protocol bug to fix.

## 2026-09-08 — Explicit override: `novelty_mode` flipped to "grid" despite the B1 NO-GO

**User decision, recorded for the record.** After the confound writeup above, discussed whether
grid novelty had genuinely "had its due" as a methodology. Assessment: the structural finding
(grid's admission is mechanically coarser -- 5 vs 15 archive entries) is trustworthy regardless of
sample size, but the *quantitative* verdict (-0.142 pAUC) rests on one confounded, small
(population 4, generations 4) run, and the design as tested is admittedly underpowered -- only
4 x 3 = 12 cells, since Phase 3's `<approach>` axis (which the grid design was actually built to
use) hasn't landed. User's explicit call: ship `novelty_mode: grid` now rather than wait for
another gate, with a note to revisit once Phase 3 lands -- see `configs/selection.yaml`'s inline
comment, which is written as the trigger for that future revisit if Phase 3 work doesn't naturally
prompt it. This is a deliberate departure from this project's usual "only a passing gate flips a
default" rule (Phase 0/1/Track A precedent) -- justified here specifically because the one gate
result available is known-confounded, not because the rule itself is being abandoned.

Full test suite re-run after the flip: all non-skipped tests pass (no test asserts
`configs/selection.yaml`'s value directly, unlike `configs/prompting.yaml`'s coverage in
`tests/test_prompt_config.py`).

## 2026-09-08 — Phase 3.3: `pywt` allowlisted, `numba` considered and deferred

**Scope:** Phase 3.3 ("widen the sandbox allowlist deliberately"). Confirmed `scipy.optimize` was
already reachable (no code change needed -- `scipy`'s whole namespace was already in
`THIRD_PARTY_ALLOWED`, and `sandbox/worker.py::_pre_import_candidate_modules` already pre-imports
whatever dotted submodule path a candidate references generically, so `scipy.optimize`-style
access needed no special-casing; verified by reading that function rather than assuming). Added a
regression test (`test_scipy_submodules_are_allowed`) pinning this.

**`pywt` (PyWavelets) added** to `THIRD_PARTY_ALLOWED` and `pyproject.toml`'s dependencies --
same pure-compute risk profile as scipy/sklearn, giving candidates a detrending/whitening axis the
allowlist previously blocked outright. Import-time-capture audit (the same class of check that
justified `STDLIB_DENYLIST`'s `bz2`/`antigravity` entries), revised after review: `pywt.__dict__`
has no bound `open`/`subprocess` reference at import time -- no dangerous *callable* is captured.
It DOES eagerly import `pywt.data._readers` and `pywt._pytesttester`, both of which do a plain
`import os` at module scope, so `pywt.data._readers.os`/`pywt._pytesttester.os` are reachable --
confirmed live (`pywt.data._readers.os.write` resolves). This is a bound *module*, not a captured
dangerous callable, so `_neuter_dangerous_callables`'s patches on the real `os` module object still
apply through it -- the same already-accepted reachability class `validate.py`'s header docstring
documents for `typing.sys`/`warnings.sys`/`dataclasses.sys`, not a bz2-class bypass (bz2's capture
was of the actual `open` function itself, made before neutering could ever touch it). Severity: low,
accepted. Lock regenerated with plain `uv lock`
(not `--upgrade`, per `Dockerfile.evolve`'s documented constraint that a blanket refresh changes
already-pinned versions like numpy/scipy as an unrelated side effect) and `uv sync --locked --extra
dev` verified to succeed locally.

**`numba` considered and deliberately NOT added.** Three independently sufficient reasons, each
verified against the actual code rather than assumed:
1. `sandbox/worker.py::_seed_rng_for_item` seeds Python's `random` and `numpy.random` from a hash
   of the input arrays before each eval -- but numba nopython-mode's `np.random` implementation
   keeps its own separate per-thread PRNG state, unreachable from that call. A jitted candidate
   drawing randomness would be unpinnable. This is a real cost but not a categorical blocker on
   its own: `_seed_rng_for_item`'s own docstring already documents an accepted, unfixed hole of
   the same shape today, with no numba involved -- `np.random.default_rng()` called with no seed
   draws real OS entropy and is already unpinnable in-tree. The distinguishing argument for numba
   specifically: a `default_rng()` call is visible in candidate source text, so a future lint/
   Stage-0 rule could in principle flag it; numba's internal per-thread RNG state has no equivalent
   source-level signature, so there's no comparable mitigation path. Reasons 2 and 3 below don't
   depend on this distinction and are independently sufficient regardless.
2. `parallel=True`/`prange` is nondeterministic by construction (thread-order-dependent float
   reduction) -- independent of (1), not fixed by seeding anything.
3. `sandbox/worker.py::_run_detection` execs the candidate module fresh for every single (star,
   case, seed) work item (confirmed by reading it, including in persistent-worker mode, where it's
   a deliberate isolation requirement per its own docstring, not an oversight) -- so JIT compile
   cost would be paid on every item, not once, against `configs/funnel.yaml`'s
   `per_star_timeout_seconds: 20.0`. That budget is not comfortably slack: `configs/
   budgets.railway.yaml` documents a real arm (10,020 evals) where 114 (1.1%) hit exactly that
   20.0s timeout under worker-concurrency contention, not candidate-code failure -- a fixed
   per-eval JIT tax on top of that is a real cost-model mismatch, not a theoretical one.

Deliberately NOT claimed: that numba's default disk-caching behavior would hit the neutered-I/O
primitives at compile time -- could not verify cleanly whether `@njit`'s caching writes to disk at
import/compile time in a way `_guarded_open`/`_guarded_os_open` would actually intercept, so this
was left out rather than asserted. Also could not find a confirmed historical instance of a
candidate rejected specifically for a runtime/timeout budget on pure-numpy compute (as opposed to
contention-driven timeouts, which are confirmed above) -- searched this log and found none; noted
as unverified rather than assumed either way.

Recorded in three places per the Phase 3.3 write-up: the comment block above
`THIRD_PARTY_ALLOWED` in `sandbox/validate.py`, `docs/ROADMAP.md`'s 3.3 paragraph, and here.
Revisit trigger: reopen only once live runs show candidates actually rejected for runtime/timeout
on pure-numpy compute.

## 2026-09-09 — Finding: `per_star_timeout_seconds` disproportionately kills fast-cadence stars,
## independent of candidate quality (found live during Phase 3's B1 re-gate)

**Scope.** Discovered while monitoring the live two-arm Phase 3 B1 grid-novelty re-gate (Railway
environments `production` and `gate-arm-b`, population 8, generations 10). Two candidates in arm A
(candidates 5 and 11, generation 1 and generation 2 respectively) showed elevated stage3
timeout-crash rates (10.9% and 8.3% of items) while every other candidate observed in both arms
(~30+) showed 0.0-0.1%.

**Root cause, verified, not assumed.** Every one of candidate 11's 117 crashed stage3 events had
`elapsed_seconds` exactly `20.0` -- `configs/funnel.yaml`'s `per_star_timeout_seconds` to the
decimal, i.e. a wall-clock kill, not candidate code raising. Cross-referencing WHICH stars crashed
in both slow candidates (5 and 11 -- different code, different LLM calls) showed heavy overlap on
the same specific TICs: 360630575, 409794137, 54002556, 257527578, and others, each crashing at or
near the maximum possible rate in both candidates. That is a property of the STAR, not the
candidate. Opened the actual FITS files for these TICs: all are TESS 20-second fast-cadence
products (`a_fast` in their cache path) with 109,000-118,000 samples, versus ~20,000 for a normal
2-minute-cadence star -- a ~5.5-6x density difference. Counted the dataset: 12 of the 150 stars in
`datasets/smoke.json` (8%) are this fast-cadence variant. `docs/ROADMAP.md` previously stated the
dataset was uniformly "2-minute SPOC cadence" -- corrected in the same PR as this entry.

**Why this matters.** A flat per-item timeout doesn't account for a star's actual sample count, so
any candidate doing genuinely more thorough per-cadence work (segmented detrending, per-cycle
refinement grids -- exactly what candidates 5 and 11 were doing, both legitimate ideas per their
stated hypotheses, not obviously bad code) gets penalized specifically on this 8% of stars,
independent of algorithm quality. This is a real, previously-uncharacterized bias in the evaluation
harness against algorithmic thoroughness, not a "candidate is buggy" situation -- candidate 11 still
reached stage3 and archived at F=0.270 despite losing ~11% of its stage3 items this way, meaning its
true quality is likely understated by an unknown amount.

**What shipped, and what didn't.** A cadence-aware per-item timeout dial
(`evolution/timeout_scaling.py::FunnelConfig.timeout_scaling`), off by default, scaling the timeout
with each star's own sample count (floor = today's flat 20.0s, ceiling = an absolute 150.0s).
Considered and rejected: a flat bump to `per_star_timeout_seconds` -- this project's own
`configs/budgets.railway.yaml` already states raising that constant is "a methodology change wearing
a performance costume," and a flat bump doesn't fix the actual mechanism (a 6x-denser star still
needs proportionally more time than a 2-minute star, whatever the flat number is). Deliberately built
as a NESTED `FunnelConfig` field rather than a separate sibling config excluded from
`_hash_funnel_config` (the `PropertyCheckConfig` pattern) -- an adversarial plan review caught that
this dial changes which items get killed and therefore feeds `F(q)`/`pauc`/promotion directly, unlike
a property check (which only filters already-broken candidates at stage1), so it must participate in
the same archive scope key every other funnel-shape field does. Also fixed in the same pass, per that
review: `sandbox/pool.py`'s dead-worker path was charging a flat `pending.timeout_seconds` as
`elapsed_seconds` regardless of whether a worker died in a fraction of a second (a fast crash) or a
full timeout -- pre-existing, minor at a flat 20.0s, but would have inflated `max_candidate_
runtime_seconds` accounting substantially once timeouts can scale to 150.0s. Now charges the real
measured wall-clock elapsed, bounded above by the item's own effective timeout.

**A real, expected side effect of nesting this in `FunnelConfig`**: merging this PR changes
`scope_key`/`_hash_funnel_config`'s output for every dataset/seed/funnel-config combination the
project has ever run under, even with `timeout_scaling.enabled` left at its default `false` --
adding ANY field to `FunnelConfig` changes what `model_dump_json()` produces, which is exactly what
the archive scope key hashes. This is not a bug, and it's the same thing every other `FunnelConfig`
field addition has always done (see the "Scope stability rule") -- the next `evolve` invocation
after this merges will see a cold new scope and auto-carry-over will re-score the prior scope's
surviving representatives under the (behaviorally identical, since the dial is off) new funnel
config, exactly as designed. Flagged explicitly here so it isn't mistaken for a regression the
first time someone notices scope_key changed across this merge.

**NOT built**: the live A/B gate that would authorize flipping `timeout_scaling.enabled: true` in
any shipped config, and the `scripts/benchmark_eval_throughput.py` rework its `at_or_above_timeout`
statistic needs first (it currently compares against one flat scalar, meaningless once timeouts are
per-item). Revisit trigger stated in `evolution/timeout_scaling.py`'s module docstring and
`docs/ROADMAP.md`'s Phase 3.5 entry. This PR ships the mechanism only, inert, and was built and
reviewed while the B1 re-gate itself was still in flight -- held for merge until that gate completes,
per this project's standing "no code lands between arm A and arm B" rule.

## 2026-09-09 — Preregistered endpoint comparator swapped from BLS to real TLS

**Decision, user-directed.** `docs/ENDPOINT.md`'s primary confirmatory comparison now targets
real Transit Least Squares (the `transitleastsquares` package, Hippke & Heller 2019) instead of
BLS. BLS is retained as disclosed secondary context -- the mirror image of how TLS-like was
treated before this change. Full reasoning recorded in `docs/ENDPOINT.md`'s 2026-09-09 amendment
(the document's own rule requires amend-with-date, not silent rewrite; the pre-amendment text is
preserved verbatim there under "Superseded text"): the project's actual objective is finding a
real, previously undiscovered planet, real search pipelines already use TLS-grade methods, and
"beats BLS" alone doesn't support a claim of finding something a real search would have missed.

**Real package, not the hand-rolled `tls_like.py` approximation.** The approximation was built to
fit a per-candidate time budget a one-time reference pass doesn't have, and had already needed one
real fix during validation (an early version's thresholding bug silently tied it to BLS -- see
this log's 2026-08-22 entry). Not a foundation for a one-shot irreversible claim. `tls_like.py` is
retained (not deleted) for provenance of prior benchmark runs and as a fast (~0.7s/star) local
sanity control -- `detectors/reference/tls_reference.py` is the new primary reference.

**Dependency risk, checked and clean.** `transitleastsquares` pulls in `numba`, `llvmlite`,
`tqdm`, `configparser` as new transitive dependencies. The one real risk -- `numba` historically
lags numpy by 1-2 minors and could have forced a downgrade of the pinned `numpy==2.5.3` -- did
NOT materialize: `git diff uv.lock` after a plain `uv lock` (never `--upgrade`) shows only the
four new packages added; numpy stayed at 2.5.3. Had it moved, the plan was to fall back to a
separate requirements file / dedicated venv rather than accept a numpy change that would silently
alter every detector's numerics -- not needed here.

**Real-package measurement (2026-09-09, this session).** Live-measured on a full 27-day
2-minute-cadence synthetic sector (~19,440 points), single-threaded: cold call ~67.5s; warm calls
~48-70s -- NOT dominated by JIT warm-up (repeat calls in the same process cost about the same),
this is genuine compute from TLS's finer period/duration grid. At the module's chosen defaults
(`oversampling_factor=2`, `duration_grid_step=1.3` vs TLS's own suggested 3/1.1) this drops to
~20s/call while still correctly recovering an injected test signal (period 3.4988d vs true 3.5d,
depth_ppm within range) -- a legitimate resolution tradeoff within the full 0.5-15 day search
range, not a narrowing of it. Determinism confirmed bit-exact across repeat calls (`period`, `T0`,
`SDE` all `==`, not merely close). At 48 `detect()` calls/star (8 seeds x 4 cases + 16 controls,
`evolution/loop.py::stage3_rows_for_trusted_detector`) and the corrected 46-star validation split
(27 was a stale figure from an earlier draft of `docs/ENDPOINT.md`, now fixed), the full
validation or holdout (31 stars) battery is roughly 1-1.5h of one-time reference compute even
parallelized -- real, but fine for a computation that never runs per-candidate or per-generation.

**Two real bugs found and fixed during an adversarial plan review before any code was written:**
1. The initial design put the package version into the cached `source_code` string for
   staleness-detection on a future TLS upgrade. That does nothing -- `run_reference_benchmark`'s
   row-cache key (`reference_cache`, distinct from the archive-insert dedup check `source_code`
   feeds) is `f"{manifest_hash}:{seed}:{funnel_config_hash}:{detector.name}:{detector.version}:
   {params_hash}"`, `params_hash = repr(sorted(vars(detector).items()))` -- an upgrade would have
   silently kept reusing stale rows. Fixed: the package version is now a plain instance attribute
   set in `__init__`, so it's part of `vars(detector)` and busts the row cache correctly.
2. The injected/per-seed evaluation path (`baseline_benchmark.py`) catches a per-star exception
   and silently drops that star from the result set rather than failing the whole pass -- so a
   TLS no-fit/exception on one star wouldn't crash anything, it would just quietly remove that
   star from TLS's row set while the entrant/BLS kept it, and nothing previously asserted the two
   sides covered the same items before scoring. Fixed: `evaluation/holdout.py::
   _assert_item_parity` now raises loudly, naming the exact missing items, before either the
   primary (entrant vs TLS) or secondary (entrant vs BLS) comparison is scored.

**Also verified, not just assumed, during implementation:**
- TLS's `depth` result is a flux LEVEL at transit bottom (e.g. 0.9944 for a ~0.56% transit), not
  the depth fraction -- confirmed live against the published docs' ambiguous wording, handled by a
  tolerant `_depth_ppm` mapping (feeds no gate; reporting metadata only).
- TLS's no-fit signal is a NaN `period`, not a NaN `SDE` -- its internal no-fit branch sets
  `SDE=0.0`, confirmed live. An SDE-only guard would have silently accepted a fabricated
  `period=NaN, SDE=0.0, score=0.0` candidate (`Candidate.score` forbids NaN, `period_days` does
  not), so the wrapper checks `period` explicitly.
- A genuinely degenerate/too-short input causes TLS to fall back to a DEFAULT stellar-radius grid
  (ignoring the requested period range entirely) with only a `UserWarning`, not an exception --
  confirmed live. The wrapper catches this via `warnings.catch_warnings` and treats it as a failed
  call (empty candidates), since silently searching the wrong period range would break the
  equal-search-range fairness the whole comparison depends on.
- `use_threads=1` is a correctness requirement, not a perf knob: TLS's `use_threads>1` path spawns
  its own `multiprocessing.Pool`, which raises (not just oversubscribes) inside the
  `ProcessPoolExecutor` worker `stage3_rows_for_trusted_detector` already runs under, since a
  daemonic process cannot itself have children.

**Not built, deliberately.** The live `evaluate-holdout --allow-holdout` run itself (still gated,
still last-in-sequencing per `docs/ENDPOINT.md`'s own irreversibility rule); a real
`benchmark-reference --detector tls` pass over the full 46-star validation split (the ~1-1.5h cost
makes this a "run when actually needed" task, not a build-verification step -- a small synthetic
integration check stands in for CI). This PR only wires the mechanism.

**Built and reviewed while the Phase 3 B1 re-gate was still in flight** -- held for merge until
that gate completes, per this project's standing "no code lands between arm A and arm B" rule.
`uv.lock`/`pyproject.toml` changes have zero effect on the gate's already-deployed containers
either way (`Dockerfile.evolve` documents `uv.lock` as part of the deployed artifact, built once
per deploy), but the hold stands regardless, consistent with every other Phase-3-adjacent PR this
session.

## 2026-09-09 — B1 re-gate on solid ground: `novelty_mode: grid` confirmed (guardrail override)

Re-ran the B1 novelty/admission gate this was always meant to be re-run once Phase 3's `<approach>`
axis landed (see the 2026-09-08 override entry above and `configs/selection.yaml`'s inline note).
This time on solid ground: the grid widened from the prior gate's underpowered 4 x 3 = 12 cells to
6 x 4 x 3 = 72 cells (the new approach-axis dimension), and the two arms ran as two separate
Railway environments (`production` = signature_exact, `gate-arm-b` = grid) rather than sharing
state, eliminating the prior gate's B4c racing-near-tie confound by construction. Both arms:
population=8, generations=10, seed=42, `racing_near_tie_enabled: true`.

**Both arms completed all 10 generations cleanly** (`stop_reason=completed all generations`, no
crashes). Arm A (signature_exact) run_id `3356ac75149541f3b9b3184cde193b8e`, final champion
candidate 3 (F=0.4647, promoted generation 1, held through generation 10). Arm B (grid) run_id
`5b4506916de94f59b877320fd2321bd7`, final champion candidate 7 (F=0.4416, promoted generation 1,
held through generation 10). Arm A ran noticeably slower generation-to-generation than arm B over
the course of the gate -- root-caused (separately, see PR #84, held) to fast-cadence (20s) TESS
stars accumulating disproportionately more stage3 timeouts against the funnel's flat
`per_star_timeout_seconds: 20.0` than 2-minute-cadence stars; this affected wall-clock cost, not
correctness of either arm's result, and PR #84 was deliberately not merged mid-gate per the
standing "no code lands between arm A and arm B" rule.

`scripts/compare_runs.py` verdict:

```
Guardrails:
  [PASS] mean input cost/call (<=+15% vs A)     -- A=$0.04239 B=$0.04804 (+13.3%)
  [FAIL] mean output tokens/call (not worse)     -- A=13516.1 B=14598.6
  [PASS] truncation rate (not worse)             -- A=0.0% B=0.0%
  [PASS] parse-failure rate (not worse)          -- A=0.0% B=0.0%
  [PASS] stage0 rejection rate (not worse)       -- A=0.0% B=0.0%
  [PASS] cache hit rate (not worse than A by >5pp) -- A=100.0% B=98.5%

Primary metric (median stage3-passing candidate_metrics.pauc): A=0.234 B=0.289  delta=+0.056

Secondaries: distinct signatures admitted A=71 B=74 | stage3 reach rate A=0.914 B=0.938 |
mean stage3 pauc A=0.238 B=0.266 | intra-gen source distinctness A=0.989 B=0.989 |
intra-gen signature distinctness A=1.000 B=1.000

VERDICT: NO-GO -- guardrail breach: mean output tokens/call (not worse)
```

Archive shape (the mechanism this dial actually targets): arm A ended with 31 active clusters out
of 72 ever created (40 evicted over the run); arm B ended with 30 active clusters out of 31 ever
created (**zero evictions** the entire run) -- the structural coarser-admission finding from the
2026-09-08 gate holds, now with the axis it was designed to use.

**Formal verdict is NO-GO** (mean output tokens/call rose +8%, 13516 -> 14599, tripping the
"not worse" guardrail, even though input cost/call itself stayed inside the +15% cost tolerance at
+13.3%). Primary metric clearly favors grid (+0.056 pAUC, higher stage3 reach, more distinct
signatures, zero evictions vs 40).

**Explicit user override, this time of the guardrail rather than the primary metric**: keep
`novelty_mode: grid`. Judgment: an 8% rise in mean output tokens/call is a narrow, single-guardrail
miss on a metric this gate wasn't really designed to police (LLM verbosity, not detector quality),
weighed against a clean, unconfounded win on the actual question the dial exists to answer
(pAUP+admission-shape). Unlike the 2026-09-08 override (which accepted an unresolved *quantitative
uncertainty* on a confounded gate), this one is a considered trade-off on a *clean* gate result:
the primary metric and the archive-shape mechanism both point the same direction, and only a
secondary cost-guardrail disagrees. `configs/selection.yaml`'s inline comment updated to record
this result and close out the "NOTE FOR A FUTURE SESSION" revisit trigger from the prior entry --
this was that revisit.

No further B1 revisit trigger is being set; this dial is now considered gated and closed absent a
future architectural change to the grid (e.g., a further axis).
