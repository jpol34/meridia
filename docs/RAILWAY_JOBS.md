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

**`RUN_MODE` is one variable on one service — a `replay` job and a population `evolve` run can
never both be armed at the same time.**

**Resetting `RUN_MODE` back to `noop` after triggering a run is a manual step, not automatic**,
for both job types. (An earlier design for the replay path tried a self-clearing reset; rejected
because the job has no Railway API credentials and setting a Railway variable triggers a new
deploy that can race the container's own exit — see `run_replay_job.sh`'s header comment.) Always
verify `RUN_MODE` reads back as `noop` after a run, whichever mode you used — a crashed container
never runs its own cleanup.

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
   `REPLAY_BUDGETS_CONFIG`, `REPLAY_FUNNEL_CONFIG`, `REPLAY_SEED`, `REPLAY_MAX_WALL_SECONDS`).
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
before the run starts, not a surprise afterward. No local tooling exists yet to warm-then-upload a
baseline ahead of time (checked — only a pull-state script exists, no push-state counterpart); if
repeat remote replays against the same scope become common, that's a real follow-up, not built now.

## Triggering an `evolve` job

Unchanged from before this doc existed — see `scripts/run_evolve_job.sh`'s own header comments for
the full variable list (`EVOLVE_GENERATIONS`, `EVOLVE_POPULATION`, `DATASET_MANIFEST`, etc.).
Same "state cost, get go-ahead, reset `RUN_MODE` after" protocol applies.
