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
before the run starts, not a surprise afterward. No local tooling exists yet to warm-then-upload a
baseline ahead of time (checked — only a pull-state script exists, no push-state counterpart); if
repeat remote replays against the same scope become common, that's a real follow-up, not built now.

## Triggering an `evolve` job

Unchanged from before this doc existed — see `scripts/run_evolve_job.sh`'s own header comments for
the full variable list (`EVOLVE_GENERATIONS`, `EVOLVE_POPULATION`, `DATASET_MANIFEST`, etc.).
Same "state cost, get go-ahead, reset `RUN_MODE` after" protocol applies, plus the single-batched
`railway variables --set` rule above — which matters most here, since a half-applied variable set
on this job type starts a real, billed arm against the wrong `STATE_ASSET`.

### `EVOLVE_WORKERS` (default 32)

`run_evolve_job.sh` passes `--workers "${EVOLVE_WORKERS}"` to `meridia evolve` explicitly rather
than letting the flag fall back to its own `os.cpu_count()` default. Inside a container that call
reports the **host's** core count, not the plan's vCPU limit, so leaving it implicit lets the
baseline pass size its process pool for a machine the job does not have. This dial controls the
one-time BLS baseline pass **only** — candidate funnel concurrency is separate and stays under
`${BUDGETS_CONFIG}`'s `max_concurrent_candidates` / `max_concurrent_evaluations_per_candidate`.

Varying it is output-safe: the baseline pass collects results in submission order and has no
wall-clock timeout, so its rows are invariant to worker count. The startup `CPU inventory:` log
line prints `os.cpu_count()` next to the value in use, so a host/plan mismatch is visible in the
deploy log rather than inferred.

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
