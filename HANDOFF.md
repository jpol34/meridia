# Handoff — 2026-08-21

Session closing (context getting long). This file captures exact state so a fresh session can
pick up without re-deriving anything below.

## Repo

- **GitHub:** https://github.com/jpol34/transitforge (private)
- Initial commit `4cf1d77` pushed to `master`, includes Milestones 1-3 complete plus the
  Levers 2+3 statistical-resolution work and the Lever 1 dataset-config expansion (see below).
- Local path: `C:\Users\jorda\projects\transitforge`
- `.venv` at repo root is the working virtualenv (`.venv/Scripts/python`, `.venv/Scripts/transitforge`,
  `.venv/Scripts/pytest`) — `python`/`py` are NOT reliably on PATH in this shell, always use the
  `.venv` binaries directly.
- Full suite as of this commit: **107/107 passing**, run 3x to confirm no concurrency flakiness.

## What just got built (this session)

**Milestone 3's statistical-resolution plan (3 levers, plan file was
`C:\Users\jorda\.claude\plans\delegated-exploring-neumann.md`):**

- **Lever 2 — DONE, live-verified.** `FunnelConfig.stage3_injection_seeds` (default 2,
  `configs/funnel.yaml`): stage3 now evaluates each validation star/case against 2 distinct
  injection seeds (`[seed, seed+1000]`) instead of 1. `_run_stage` in
  `src/transitforge/evolution/funnel.py` was reworked to 3-tuple `(entry, case, seed)` work items
  for stage3 specifically; stage1/stage2 stay single-seed via a `seeds: tuple[int,...] | None`
  param defaulting to current behavior.
- **Lever 3 — DONE, code-verified (not live-triggered).** `paired_significance_test` in
  `src/transitforge/evolution/context.py` — McNemar's exact test via `scipy.stats.binomtest` on
  discordant weak/moderate pairs, keyed by `(tic_id, seed, case)`. Promotion in
  `evolution/loop.py::run_evolution` now requires BOTH the margin AND this significance test.
  `min_champion_margin` recalibrated 0.0357 -> 0.0179 (`configs/funnel.yaml`, framing corrected to
  "one evaluation item," not "one star"). **Not yet exercised live**: the one live verification run
  (`--generations 2 --population 3`) never had a candidate clear the margin, so
  `paired_significance_test` was never actually invoked outside unit tests — worth another live run
  once a candidate looks promising, to see a real p-value logged.
- **Side fix found while investigating that live run's 3 `llm_invalid_output` candidates:** they
  left NO diagnosable trace of what the LLM returned. Added `candidates.raw_response_text`
  (migration in `evolution/store.py`, matching the earlier `run_id` migration pattern) — persists
  the last repair attempt's raw text on parse failure.
- **Lever 1 — PARTIALLY DONE, needs finishing.** See "Immediate next step" below.

**Roadmap reprioritization (explicit user decision):** Milestone 4 (Streamlit dashboard, full
SQLite entity list, FPR-gated/bootstrap-CI metrics) moved up to be next in README's "Next
experiments," ahead of `evaluate-holdout`. Also fixed a stale Limitations bullet that still
described the pre-Lever-2/3 statistical weakness.

## Immediate next step: finish Lever 1

`configs/smoke_dataset.yaml` has already been edited and committed — expanded from 50 to 100 stars
(50 new TIC IDs queried live from the NASA Exoplanet Archive TAP API, `disc_facility like
'%TESS%'`, deduplicated against the existing 50, earliest-discovered-first: all of disc_year=2020
then disc_year=2021 sorted by hostname — see the file's header comment for full methodology).

**What's NOT done yet:**

1. **Run `prepare-data` to completion.** A background run of this was started and explicitly
   stopped mid-flight (user chose "stop now, resume next session" rather than risk losing the
   session-tied background process). Resume with:
   ```
   cd C:\Users\jorda\projects\transitforge
   .venv\Scripts\transitforge prepare-data
   ```
   This is idempotent/incremental — the original 50 stars are already disk-cached (raw FITS +
   cache manifest under `.cache\transitforge`), so this run should only need to actually download
   the 50 new stars. Expect several minutes (MAST query + download per new star). Consider running
   it via `run_in_background: true` and polling, or just running it directly and waiting.
2. **Spot-check split stability.** The design invariant is that `data/splits.py`'s split
   assignment is a pure hash of `(seed, tic_id)`, so the original 50 stars MUST keep their exact
   same dev/validation/holdout split after the expansion — only the 50 new stars get freshly
   assigned. Verify this directly (not just trust the invariant) by diffing the new
   `.cache\transitforge\datasets\smoke.json` against the pre-expansion backup at
   `C:\Users\jorda\AppData\Local\Temp\claude\C--Users-jorda-projects\436b8943-367a-476b-860c-c1ae958867cd\scratchpad\smoke_before_lever1.json`
   (⚠️ this scratchpad path is session-scoped and may not survive into a new session — if it's
   gone, re-derive the check by hashing `(42, tic_id)` for the original 50 TIC IDs listed in
   `configs/smoke_dataset.yaml` lines 25-124, using `data/splits.py`'s actual hash function, and
   comparing against their split in the new manifest).
3. **Recalibrate `min_champion_margin` again.** Once the manifest is regenerated, get the actual
   validation-split star count (`n_validation_stars`) and set
   `min_champion_margin = 1 / (2 * n_validation_stars * stage3_injection_seeds)` in
   `configs/funnel.yaml`, with a corrected rationale comment (same "one evaluation item" framing
   used for the 0.0179 value, not "one star"). The plan's rough estimate was ~0.0089 assuming a
   0.5/0.25/0.25 split ratio on 100 stars (~25-28 validation stars), but get the REAL count from
   the manifest rather than trusting that estimate.
4. **Run `pytest -q` (3x for flakiness) to confirm nothing broke** — the funnel/loop tests use a
   synthetic manifest, not the real dataset, so this expansion shouldn't affect them, but confirm.
5. **Update `README.md`** (`## Current results` numbers may reference the 50-star dataset; the
   "Statistical resolution" section's margin value; anywhere else "50-star"/"14 validation" is
   mentioned) **and `RESEARCH_LOG.md`** (a completion entry for Lever 1, following the pattern of
   the Levers 2+3 entry already there).
6. Optionally: a live `evolve` run on the new 100-star dataset for a real before/after comparison,
   per the plan's original Verification step 3.

## About the stopped background task

The `prepare-data` background shell (task `bk26m27qk`) and its accompanying `Monitor`
(`bq508243j`) were both explicitly stopped via `TaskStop` at the user's request before this
handoff, specifically because background shells are tied to this session and would be killed on
close anyway — there is nothing to "rediscover," they no longer exist. Its log (partial, shows it
had only downloaded 2 of the ~50 new stars before being stopped) is preserved at:
```
C:\Users\jorda\AppData\Local\Temp\claude\C--Users-jorda-projects\436b8943-367a-476b-860c-c1ae958867cd\scratchpad\prepare_data_lever1.log
```
This scratchpad directory is session-scoped and may be cleaned up — don't rely on it surviving:
copy anything you need out of it early in the next session if it's still there.

## Key facts worth knowing (from earlier in this session, condensed)

- `evolve` makes real, billed Anthropic API calls (`claude-sonnet-5` default) — always confirm
  before triggering a live run. The one live-verification run this session cost **$4.51** (38 LLM
  calls, 2 generations x 3 population, on the 50-star dataset).
- Dataset splits before Lever 1: 20 dev / 14 validation / 16 holdout (50 total). Holdout is never
  touched by `evolve` by construction (no code path can express it).
- `stage3_injection_seeds` default 2 means stage3 evals scale as `stars x 4 cases x 2 seeds` —
  confirmed live (candidate 11's stage3 rows showed `n=28` = 14 stars x 2 seeds per case).
- The fixed-seed-list honesty caveat (documented in README): multi-seed reduces but does NOT
  eliminate the "same answer key every generation" risk — every candidate in one `evolve`
  invocation still sees the same fixed seed list.
- User's global workflow (from `~/.claude/CLAUDE.md`): Discuss -> Plan mode -> `/plan-review`
  (adversarial review via `plan-critic`) -> build -> test locally -> PR -> merge/deploy -> verify
  live -> clean up. Milestone 4 is flagged in the README as needing a fresh plan-mode +
  `/plan-review` cycle before implementation, given its size.
- `/monitor` (user-level slash command at `C:\Users\jorda\.claude\commands\monitor.md`) sets up
  non-overfit event + optional heartbeat monitoring for any background task/subagent — reuse it
  for the `prepare-data` resume or any future live `evolve` run.

## Not yet started

Per the reprioritized roadmap (README "Next experiments"):

1. **Milestone 4** (moved up) — Streamlit dashboard, full SQLite entity list, FPR-gated/
   bootstrap-CI metrics. Start with a fresh plan-mode session + `/plan-review`, not a direct build.
2. `evaluate-holdout` command (final baseline vs. optimizer vs. champion comparison against the
   sealed holdout split).
3. ~200-500 star "default" dataset (only once there's a concrete reason to scale past smoke).
4. Grazing-transit difficulty tier (impact parameter b > 0.8) — needs real rework of
   `injection/sampling.py`'s rejection-sampling logic, not just widening a bound.
