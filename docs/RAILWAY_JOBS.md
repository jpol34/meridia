# Running jobs on the Railway `evolve-job` service

One on-demand Railway service (`evolve-job`, `railway.evolve.json` / `Dockerfile.evolve`) serves
two distinct job types, selected by the `RUN_MODE` service variable. Every deployment of this
service runs `scripts/run_evolve_job.sh` as its entrypoint; `RUN_MODE` decides what that
entrypoint actually does.

## The `RUN_MODE` gate

| `RUN_MODE` | What happens |
|---|---|
| `noop` (default) | Boots, verifies the image starts, exits 0. Touches no auth, no state, no LLM. Safe to leave set between real runs. |
| `evolve` | Runs a full population `meridia evolve` job (`scripts/run_evolve_job.sh`). Real Anthropic API spend. |
| `replay` | Dispatches to `scripts/run_replay_job.sh` — a single-candidate `meridia replay-candidate` diagnostic. Zero LLM calls, zero Anthropic spend; bills Railway compute only. |
| `benchmark` | Dispatches to `scripts/run_benchmark_job.sh` — sandbox-throughput measurement inside the real container. Zero LLM calls. See "Measuring throughput" below. |
| `build-star-cache` | Dispatches to `scripts/build_star_cache_asset.sh` — publishes the read-only MAST FITS cache asset. Zero LLM calls. |
| `build-baseline-seed` | Dispatches to `scripts/build_baseline_seed_asset.sh` — publishes a read-only `baseline_cache` seed asset. Zero LLM calls. |
| `tls-correlation-check` | Dispatches to `scripts/run_tls_correlation_job.sh` — Phase A diagnostic (PR #108): measures BLS-rank vs TLS-rank correlation on the validation split. Zero LLM calls. Unlike every other non-`evolve` mode, this one DOES write back to `STATE_RELEASE_TAG` (see that script's header for why). |
| `quality-gap-check` | Dispatches to `scripts/run_quality_gap_check_job.sh` — diagnostic (PR #110): computes this pipeline's real cadence-exclusion behavior as seed-independent quality-gap intervals (per PR #110/#112's redesign — no longer computes transit-overlap, see `gap-recall-impact` below). Zero LLM calls. Also writes back to `STATE_RELEASE_TAG`, same reasoning as `tls-correlation-check`. |
| `gap-recall-impact` | Dispatches to `scripts/run_gap_recall_impact_job.sh` — diagnostic (PR #112, redesigned in its PR #110 follow-up): measures how much recall would shift if gap-affected items were excluded/down-weighted from scoring. Zero LLM calls; DOES do fresh compute now (one FITS-read + one `clean_light_curve` pass per unique star in scope — expect ~2-16 minutes, not seconds). Also writes back to `STATE_RELEASE_TAG`. |

**`RUN_MODE` is one variable on one service — a `replay` job and a population `evolve` run can
never both be armed at the same time.**

## Deploys must be manual only — GitHub autodeploy must stay OFF for this service

**`evolve-job`'s GitHub source must NOT be autodeploy-connected, in either the `production` or any
gate-arm environment.** Every deployment of this service — however it was triggered — runs this
entrypoint, and the entrypoint acts on whatever `RUN_MODE` happens to be set to. Real incident,
2026-09-09: autodeploy was found enabled on both `production` and `gate-arm-b`, with
`RUN_MODE=evolve` left armed from a deliberate gate launch — every subsequent `git push`/PR merge
touching a `watchPatterns`-matched path (`src/**`, `scripts/**`, `configs/**`, etc., per
`railway.evolve.json`) silently launched another real, billed `evolve` run on both environments.
Killed live; root cause is documented here so it isn't reintroduced.

This is a **project-level Railway setting**, not something this repo's code can enforce — verify
it per environment: Service Settings → `evolve-job` → Source (GitHub tab) → confirm autodeploy
reads **Disabled**. Leaving the GitHub repo *connected* is fine and desired (it's what makes
"Deploy Latest Commit" available for a deliberate manual trigger) — only the *automatic-on-push*
behavior must be off. Other services in this project (e.g. a dashboard) are NOT under this rule —
autodeploy is the right, safe default for anything that doesn't have `evolve-job`'s "boot = maybe
spend real money" property.

Every real trigger — `evolve`, `replay`, or any other mode — stays exactly what it already was: a
deliberate `railway variables --set ...` (see the mandatory batching rule below) followed by an
explicit redeploy/`railway up`. Nothing in this doc changes that; it only closes the extra,
unintended trigger path.

## `RUN_MODE` self-clears after a run, best-effort — verify it anyway

As of 2026-09-09, both `run_evolve_job.sh` and `run_replay_job.sh` reset `RUN_MODE` back to
`noop` as their last step, via `railway variable set RUN_MODE=noop --skip-deploys`
(`lib_read_only_assets.sh::reset_run_mode_noop`). This supersedes the earlier note in this doc
that self-clearing was rejected — that rejection (no Railway API client in the image; a plain
`--set` triggers a redeploy that can race-kill the container mid-exit) is resolved: the image now
ships a pinned Railway CLI, and `--skip-deploys` updates the stored variable **without** booting a
new deployment, removing the race entirely.

This is defense-in-depth on top of the no-autodeploy rule above, **not a replacement for it** —
it only fires after a run that actually started, and it's inert by design:

- **No-op, silent, non-fatal when `RAILWAY_TOKEN` is unset** — the shipped default. Until an
  operator provisions a scoped Railway **Project Token** (Account Settings → Tokens, or Project
  Settings → Tokens) as the `RAILWAY_TOKEN` service variable, manually resetting `RUN_MODE` after
  a run remains required, exactly as before.
- Even with `RAILWAY_TOKEN` set, treat it as best-effort: a crashed/killed container never reaches
  this step at all.

**Always verify `RUN_MODE` reads back as `noop` after a run**, whichever mode you used — self-
clearing narrows the window this can go wrong, it does not eliminate the need to check.

## Mandatory: set every variable for a run in ONE `railway variables --set` invocation

**Required operating procedure for both job types.** Every variable an arm/job needs — `RUN_MODE`,
`STATE_ASSET`, `SELECTION_CONFIG`, `EVOLVE_EXTRA_ARGS`, the `REPLAY_*` set, etc. — must be applied
in a **single** `railway variables` call:

```
railway variables \
  --set RUN_MODE=evolve \
  --set STATE_ASSET=evolve-state-arm-a.tar.gz \
  --set EVOLVE_EXTRA_ARGS= \
  --set ...
```

not as a sequence of one-variable calls. Two reasons, one of them a correctness issue:

1. **It closes a real race.** Each `railway variables --set` call is its own mutation, and on a
   service with a deploy trigger each one can start a **new deployment**. A sequence of N calls can
   therefore boot a container against a **half-configured** variable set — e.g. `RUN_MODE=evolve`
   applied before `STATE_ASSET` has been switched to the new arm's name, which starts a real,
   billed arm against the *previous* arm's state asset and silently contaminates it. Batching makes
   the whole set land as one change, so no container ever observes a partial configuration.
2. It saves ~1–3 min of round-trips per arm.

Verify before arming: `railway variables` (or the MCP `list_variables`) read back immediately
before triggering must show the complete intended set, and the arm's own startup log must echo the
same values. If any variable has to be corrected after the batch, re-apply the **whole** set in one
call rather than patching the single key.

## Triggering a `replay` job

1. **Decide the inputs**: which candidate (`REPLAY_CANDIDATE_ID`, from `evolve.db`'s `candidates`
   table), which dataset manifest, a unique `REPLAY_RUN_ID` for this invocation (powers the
   one-shot guard — reusing an id that already produced a result is a safe no-op, not a re-run),
   and which results tag (`REPLAY_RESULTS_TAG` — use a throwaway tag like `replay-results-test`
   for any smoke test, never the real tag).
2. **State the estimated cost and get explicit go-ahead before triggering** (per this project's
   standing norm for anything that bills a shared/remote system). Cost here is Railway compute
   time only — Anthropic spend is exactly $0.00 for this job type. Run with `REPLAY_DRY_RUN=1`
   first if you want the pre-flight block (expected eval counts, baseline cache warm/cold) printed
   without spending any real compute.
3. Set the Railway service variables (`RUN_MODE=replay`, `REPLAY_CANDIDATE_ID`, `REPLAY_RUN_ID`,
   `DATASET_MANIFEST`, `STATE_REPO`, `REPLAY_RESULTS_TAG`, and any optional overrides —
   `REPLAY_BUDGETS_CONFIG`, `REPLAY_FUNNEL_CONFIG`, `REPLAY_SEED`, `REPLAY_MAX_WALL_SECONDS`) —
   **all of them in one `railway variables --set ...` invocation**, per the mandatory procedure
   above.
4. Trigger a deploy. Watch `railway logs` for the pre-flight block, then progress.
5. **Reset `RUN_MODE` back to `noop`** once the run completes (or is confirmed hung/dead) —
   manual, see above.
6. Pull the result: `scripts/pull_replay_result.ps1 -RunId <REPLAY_RUN_ID> -ResultsTag
   <REPLAY_RESULTS_TAG>`.

### Known cost gotcha: cold baseline cache

If the target scope (manifest + seed + funnel config) has never had its BLS baseline computed in
the state DB the job downloads, the first remote replay against that scope pays a full baseline
pass before the funnel even starts — and that computed baseline is **not** written back to
`evolve-state` (the replay job never touches that tag), so a second remote replay against the same
scope pays it again. The pre-flight block reports `BASELINE_CACHE WARM|COLD` so this is visible
before the run starts, not a surprise afterward.

Since P2-2 there *is* a push path for a warm baseline — `RUN_MODE=build-baseline-seed` publishes a
`baseline_cache`-only asset and `SEED_ASSET` consumes it (see "Asset slots" below). It was built
for `evolve` arms, and `run_replay_job.sh` does **not** consume `SEED_ASSET` today; wiring it there
is a small follow-up if repeat remote replays against one scope become common.

## Triggering an `evolve` job

Unchanged from before this doc existed — see `scripts/run_evolve_job.sh`'s own header comments for
the full variable list (`EVOLVE_GENERATIONS`, `EVOLVE_POPULATION`, `DATASET_MANIFEST`, etc.).
Same "state cost, get go-ahead, reset `RUN_MODE` after" protocol applies, plus the single-batched
`railway variables --set` rule above — which matters most here, since a half-applied variable set
on this job type starts a real, billed arm against the wrong `STATE_ASSET`.

### `EVOLVE_WORKERS` (default empty — `--workers` omitted, `evolve` sizes its own pool)

`run_evolve_job.sh` no longer hardcodes this to 32. Left unset, `--workers` is omitted from the
`meridia evolve` invocation entirely, letting `evolution/concurrency.py::resolve_concurrency` size
the one-time BLS baseline pass's process pool instead of a number hardcoded in this script. This
dial controls the baseline pass **only** — candidate funnel concurrency is separate and stays under
`${BUDGETS_CONFIG}`'s `max_concurrent_candidates` / `max_concurrent_evaluations_per_candidate`.

**What "sizes its own pool" actually means depends on `cpu_scaling.mode`** (every shipped config
ships `mode: fixed`, see `budgets.railway.yaml`'s own comment for the gated Phase 2 flip to
`auto`): under `fixed`, the resolved width is `os.cpu_count() or 4` — the **host's** core count,
not the plan's vCPU limit, same caveat this section used to warn about for a hardcoded 32. Only
under `mode: auto` does it derive from the container's actual cgroup-aware CPU budget
(`src/meridia/utils/cpu.py`). Set `EVOLVE_WORKERS` explicitly to pin a value regardless of mode.

Varying it is output-safe: the baseline pass collects results in submission order and has no
wall-clock timeout, so its rows are invariant to worker count. The startup `CPU inventory:` log
line prints `os.cpu_count()` next to the value in use, so a host/plan mismatch is visible in the
deploy log rather than inferred.

## Asset slots: one read-write, two read-only

This service moves state through GitHub Release assets. **The distinction between the read-write
slot and the read-only ones is a correctness property, not a naming convention.**

| Variable | Tag | Direction | What it carries |
|---|---|---|---|
| `STATE_ASSET` | `STATE_RELEASE_TAG` (`evolve-state`) | **read-write, self-clobbering** | the run DB (`experiments/`) + `datasets/` |
| `STAR_CACHE_ASSET` | `STAR_CACHE_RELEASE_TAG` (`star-cache`) | **read-only** | `mastDownload/` FITS + a pruned `manifest.json` |
| `SEED_ASSET` | `SEED_RELEASE_TAG` (`baseline-seed`) | **read-only** | a schema + exactly one `baseline_cache` row |

`run_evolve_job.sh` downloads `STATE_ASSET` at startup and re-uploads it **to the same name with
`--clobber`** every `SNAPSHOT_INTERVAL_SECONDS` (600s) and again on exit. So anything an arm's
`STATE_ASSET` points at is overwritten by that arm's own run DB within ~10 minutes.

**Never point `STATE_ASSET` at a read-only slot.** If `STATE_ASSET` named the seed asset, the arm
would clobber the seed with its full run DB, and the *next* gate seeding from that name would
silently receive a complete, contaminated DB — `get_resumable_champion` fires, auto-carry-over
fires, `seen_source_hashes` leaks — discoverable only in the post-hoc validity checks, after the
arm has been paid for. Three defences, in code rather than convention:

1. `run_evolve_job.sh` refuses to **start** if `STATE_ASSET == SEED_ASSET`.
2. `upload_state()` refuses to **upload** under the same condition (the startup guard fails
   cheaply; this one is the backstop if the variables change under a running container).
3. The slots live under different release tags, and no job script contains a `gh release upload`
   naming `SEED_ASSET` or `STAR_CACHE_ASSET` — a grep-checkable invariant worth re-checking after
   any edit to these scripts.

Both read-only slots default to **empty**, i.e. both mechanisms are inert until an operator names
an asset.

### `STAR_CACHE_ASSET` (P2-1)

Replaces ~3 minutes of live MAST fetching per arm with a ~40–70s download, and takes the live
MAST dependency off the critical path. Safe because the payload is pure run-independent *input*:
immutable MAST products keyed by `(tic_id, resolved_sector)` with their `source_hash` recorded.
**Self-healing** — prewarm still runs unconditionally afterwards, so a stale, partial or missing
asset costs at most what it would have cost anyway. Accordingly the download **fails soft**.

Build it with `RUN_MODE=build-star-cache` plus `STAR_CACHE_ASSET=<name>` (e.g.
`star-cache-smoke-v1.tar.gz`). It must be built **in a container**: `CacheManifestEntry.local_path`
is stored absolute, so an asset built from a Windows dev cache indexes paths the image has never
heard of. The build script hard-fails rather than shipping such an asset.

### `SEED_ASSET` (P2-2)

Primes the one cached BLS-baseline row for a scope, so the arm skips its ~7-minute generation-0
baseline pass. The baseline scope key is `manifest_hash:seed:funnel_config_hash` — note that the
prompting config, the usual A/B lever, is *not* in it, so one seed is reusable across **every**
gate sharing the same dataset, `--seed` and `configs/funnel.yaml`.

Unlike the star cache, this **fails hard**: a star cache is reconstructible by the very next step,
a wrong baseline is not detectable downstream and would propagate into every scored candidate.
It is also only applied on a **cold** start — if prior `STATE_ASSET` state was found, that DB wins
and the seed is skipped (announced in the log, never silent).

The asset is verified twice against `scripts/verify_baseline_seed.py`: once before publishing, and
again on the consuming side before the downloaded DB is allowed near the cache dir. The check is
an **allowlist** — every table except `baseline_cache` must be empty — so a table added to the
schema later cannot slip through.

Build it with `RUN_MODE=build-baseline-seed`, `SEED_ASSET=<name>`, and `SEED_SCOPE_KEY=<key>`
(leave `SEED_SCOPE_KEY` unset to have the job list the available scope keys and exit without
publishing). Plus `STATE_REPO` and `GH_TOKEN`, as every mode needs. `DATASET_MANIFEST` is **not**
required for this mode — it works purely from the source `evolve.db` — and `run_evolve_job.sh`'s
required-variable check is scoped to the modes that actually read one, so the list above is the
complete list. Build it in a container, against a completed arm's DB: float scores can differ in
their last digits across architectures, and the seed's entire justification is that it equals what
the arm would have computed itself.

**Owed before any seed asset is published:** P3-1's parallel-vs-serial baseline equality
demonstrated *on Railway*. The seed freezes the (now parallel) baseline path's output into a
cross-gate-reusable artifact, so a wrong baseline frozen here propagates to every gate that reuses
it, and the local Windows equality test is not evidence for the 32-vCPU container.

**Rollout:** seed only **one** arm on the first gate that uses it (arm A computes cold), and
compare the two arms' `baseline F(q=…)` log lines for exact equality before seeding both arms on
later gates. Afterwards, re-download `SEED_ASSET` and confirm its checksum is unchanged — the
direct check that nothing wrote to the read-only slot.

## Measuring throughput: `RUN_MODE=benchmark`

`scripts/benchmark_eval_throughput.py` is the measurement instrument for the sandbox-concurrency
dials, and it only produces a meaningful answer under the contention of the real 32-vCPU
container — a dev box with a different core count cannot stand in. `RUN_MODE=benchmark` is how it
gets invoked there. Zero LLM calls; it runs fixed embedded candidate sources and writes nothing to
`STATE_RELEASE_TAG`.

Required variables: `BENCHMARK_RUN_ID` (unique per invocation — powers a one-shot guard) and
`BENCHMARK_RESULTS_TAG` (no default on purpose, so a smoke test cannot upload to a real tag).
Useful ones: `BENCHMARK_CANDIDATES` (default 4, mirroring a gate run's population, not the budgets
file's headline 8), `BENCHMARK_EVALS_SWEEP` (space-separated `--evals` values, one measurement
each), `BENCHMARK_CANDIDATE_KIND`, `BENCHMARK_MAX_VALIDATION_STARS` (smoke tests only — a trimmed
split changes the contention profile and its timeout counts are not comparable to a full run's).

**The statistic that matters is `at_or_above_timeout`,** not p50 or throughput. Measured on a real
arm: 114 of 10,020 evals sat at exactly `per_star_timeout_seconds`, and those 114 were that arm's
entire crash count. A timed-out item becomes a `crashed`/`not_recovered` row that feeds
`recall_by_case` → `F(q)` → `pauc` → the promotion bootstrap, and stage 1 is
`crash_tolerant=False`. So any change that shifts per-item wall clock must be measured pre/post,
and **the ≥ timeout count must not increase**; record the observed change in the PR either way.
`near_timeout_band` (75–100% of the cap) is the early-warning population.

The P4-4 pre-check is `BENCHMARK_EVALS_SWEEP="4 8"`. It produces the measurement; it does **not**
authorize editing `configs/budgets.railway.yaml`. Raising that dial would still need its own
clean-arm A/B gate — costing a gate rather than saving one.

## Measuring BLS↔TLS correlation: `RUN_MODE=tls-correlation-check`

Phase A (docs/ROADMAP.md, PR #108): joins the BLS baseline's and TLS reference's already-cached
validation-split row sets on `(tic_id, case, seed)` and reports a rank correlation — the diagnostic
for whether the search's BLS-relative selection pressure is actually tracking the project's
TLS-relative confirmatory endpoint claim. Zero LLM calls. Real one-time cost: ~0.5-1.9h at
~28-30-way parallelism on a 32-vCPU container (both row sets are computed once per
`manifest_hash:funnel_config_hash:seed` scope and cached — a cache hit on either side is
near-instant).

Required: `DATASET_MANIFEST`, `STATE_REPO` (same as `evolve`). Optional:
`TLS_CORRELATION_SEED` (default 42, must match the scope you want to check), `FUNNEL_CONFIG`/
`SELECTION_CONFIG` (defaults mirror `evolve`'s), `TLS_CORRELATION_WORKERS` (default
`os.cpu_count()`, the container's real core count — this mode's own `--workers` flag, unrelated
to `evolve`'s CPU-scaling machinery from PR #105), `FORCE_RECOMPUTE=1` to bypass both caches.

Unlike `benchmark`, this mode DOES write back to `STATE_RELEASE_TAG` — the point is exactly that
the expensive TLS computation becomes a reusable cache row, the same way `evolve`'s own BLS
baseline pass does (`ensure_baseline_rows`). The printed Kendall's tau (also persisted to the
`tls_correlation_checks` table, surfaced by `analyze-run`) is the go/no-go input for whether
Phase B (periodic re-anchoring during search) gets scoped at all — see the plan referenced in
PR #108's description.

## Measuring quality-gap intervals: `RUN_MODE=quality-gap-check`

PR #110 (redesigned by its PR #112 follow-up, 2026-09): computes whether this pipeline's real
cadence-exclusion behavior (`quality_raw != 0`, stricter than lightkurve's advertised "default"
bitmask — see `src/meridia/data/quality_gaps.py`'s module docstring) drops cadences at all, for
every `ok` star in `DATASET_MANIFEST` — seed-independent quality-gap INTERVALS only. As of the
redesign, this mode no longer computes transit-overlap against an injected transit's window; that
moved to `gap-recall-impact` (below), which computes it fresh per row from each row's own real
seed instead of one hardcoded sweep seed here. Zero LLM calls. Diagnostic only — no gate, no
change to any detector/candidate/search-time behavior.

Required: `DATASET_MANIFEST`, `STATE_REPO` (same as `evolve`). No `--seed`/`--overlap-threshold`
options anymore (both were removed along with the transit-overlap computation they configured).

Unlike `benchmark`, this mode DOES write back to `STATE_RELEASE_TAG` — the computed
`quality_gap_checks` rows persist in `evolve.db` for `analyze-run` to surface (informational only,
never a gate — see `run_health.py`'s `_quality_gap_summary`) and for future sweeps to build on.
The printed aggregate summary (mean/median/max fraction of cadences excluded, worst-offender TIC
IDs) is the actual point of running this.

## Measuring gap-exclusion recall impact: `RUN_MODE=gap-recall-impact`

PR #112, redesigned in its own follow-up (2026-09, fixing a real bug a real Railway run
confirmed): measures how much BLS/TLS-reference recall would shift if injected-transit items whose
ground-truth transit window overlaps a quality-mask gap (PR #110) were excluded or down-weighted
from scoring — the go/no-go input for whether a real scoring-path fix is worth building. Zero LLM
calls. **NOT zero fresh compute anymore** (the original design's claim, since retired — see the
module docstring in `evolution/gap_recall_impact.py` for the root cause): it now reads
`baseline_cache`/`reference_cache` rows already computed by earlier `tls-correlation-check` runs,
then computes transit-gap overlap FRESH for every row, using that row's own real per-item seed and
real `injected_rp_rs` (one FITS-read + one `clean_light_curve` pass per UNIQUE star in scope, not
per row). Realistically ~2-16 minutes for 46-119 stars at a conservative few-seconds-per-star
estimate — still well within an interactive/CI-friendly budget, just not "instant." Needs a warm
star cache (see the prewarm step in `run_gap_recall_impact_job.sh`), same as its siblings.

**This per-star work is NOT shared across detectors.** `run_gap_recall_impact_job.sh` invokes
`meridia gap-recall-impact` once per entry in `GAP_RECALL_DETECTORS` (default `"baseline tls"`,
i.e. two separate CLI invocations/processes), and each one independently reloads and re-cleans
every unique star's light curve from scratch — found by `/code-review` during this redesign.
**With the default two-detector configuration, real wall-clock is ~2x the single-invocation
estimate above** (~4-32 minutes for 46-119 stars), not the single-pass figure. Set
`GAP_RECALL_DETECTORS` to a single detector name if you only need one comparator and want to stay
closer to the single-pass estimate.

Required: `DATASET_MANIFEST`, `STATE_REPO` (same as `evolve`). Optional: `GAP_RECALL_SEED`
(default 42 — this is the cached baseline/reference SCOPE seed, matching `ensure_baseline_rows`'s
own cache key, NOT a filter on individual items; every row's own real per-item seed is read from
the row and used automatically), `GAP_RECALL_DETECTORS` (space-separated, default `"baseline
tls"` — runs the diagnostic once per detector), `GAP_RECALL_MIN_FRACTION` (default
`quality_gaps.py`'s `DEFAULT_AGGREGATE_FLAG_FRACTION`, 0.5), `GAP_RECALL_Q` (default 0.10,
matched-FPR quantile).

**If `tls-correlation-check` has not already been run for the exact same `(manifest, seed,
funnel-config)` scope, this job fails fast with a clear message rather than computing anything
expensive** — run that first. Also writes back to `STATE_RELEASE_TAG`, persisting the new
`gap_recall_impact_checks` rows for future reference.

**Any `gap_recall_impact_checks`/`quality_gap_checks` rows from before this redesign are stale**
— they came from a join against a single hardcoded injection seed that only ever matched ~12.5%
of real scored rows. Do not trust them; a real re-run after this redesign merges is required for a
trustworthy verdict.

## Deploy triggering: no automatic redeploy on push

The `evolve-job` service's GitHub auto-deploy trigger is **disconnected**; deploys are armed
explicitly (`railway up` / `railway redeploy`, or the dashboard). This is deliberate and must stay
that way: an unrelated `git push` to `main` once redeployed the service mid-run and killed a live
gate arm ~1.5h in (`RESEARCH_LOG.md`, Phase 2 Track B arm A). Every real run is manually armed via
`RUN_MODE` anyway, so nothing is lost operationally.

`railway.evolve.json` additionally declares `build.watchPatterns` covering the paths that actually
affect this image (`Dockerfile.evolve`, `railway.evolve.json`, `src/**`, `scripts/**`,
`configs/**`, `pyproject.toml`, `uv.lock`). That is a **second layer of defence, not the primary
one** — it only narrows *which* pushes redeploy, and every one of those paths is a path this
repo's own performance work touches. If the auto-deploy trigger is ever reconnected, `watchPatterns`
alone will not protect a live arm.

Standing rule, separate from both mechanisms: **no code may land on `main` between arm A and arm B
of the same live gate run** — the clean-arm protocol requires both arms to run off one deploy of
one commit, or the A/B is comparing two different programs. Hold merges until the gate completes.
