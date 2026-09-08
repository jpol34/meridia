# Phase 1 measurement gate: pre-gate report + clean-arm A/B protocol

Authoritative operational doc for running the Phase 1 prompting A/B gate (docs/phase1_plan_draft.md
Section 4). It supersedes Section 4.2 of that plan document, which describes a DB-file-copy
protocol that does **not** work against the actual Railway deployment mechanism -- see
`docs/phase1_plan_review.md` item A.5, which identified the gap. Do not run the gate from
Section 4.2 as written; follow this document instead. `docs/phase1_plan_draft.md` Sections 4.1
(pre-gate), 4.3 (guardrails), 4.4 (primary metric), and 4.5 (carried-forward item) are otherwise
still authoritative and are not repeated in full here.

## 1. Pre-gate token report (free, before spending anything on Railway)

Before triggering either arm, render both configs against a real, already-populated `evolve.db`
(any prior local or Railway run against the target scope works -- the archive state, not the run
identity, is what's being rendered):

```
.venv/Scripts/python.exe scripts/render_prompt_snapshot.py \
    --db experiments/evolve.db --run-id <any run_id in that DB> --generation <N> \
    --arm-b-config configs/prompting.phase1_on.yaml
```

Put the printed per-step token deltas in the PR. Per the plan's rule: cut
`concrete_misses_limit`/`failure_artifacts_per_parent` in `configs/prompting.phase1_on.yaml`
before going live if the full-price user-message delta exceeds +15% vs arm A on a representative
~15k-token call.

## 2. Why the DB-copy protocol in the plan doesn't work on Railway

`scripts/run_evolve_job.sh` (the `evolve-job` Railway service's entrypoint, `RUN_MODE=evolve`)
does not read/write a local `evolve.db` file directly the way a local `meridia evolve` invocation
does. On every run it:

1. Downloads `${STATE_ASSET}` (default `evolve-state.tar.gz`) from the `${STATE_RELEASE_TAG}`
   GitHub Release in `${STATE_REPO}` via `gh release download`, and extracts it over
   `${CACHE_DIR}/experiments` + `${CACHE_DIR}/datasets` if the asset exists (starts cold
   otherwise).
2. Runs `meridia evolve` against that extracted state.
3. Periodically (`SNAPSHOT_INTERVAL_SECONDS`, default 600s) and on exit, tars
   `experiments/ datasets/` back up and re-uploads it to the **same** `${STATE_ASSET}` name with
   `gh release upload ... --clobber`.

`STATE_ASSET` is one Railway service variable. If arm A and arm B are run back to back with the
same `STATE_ASSET` value, arm B's job downloads whatever arm A last uploaded and continues from
it -- the archive, generations, candidates, and (if `EVOLVE_FRESH_START` isn't set) the resumable
champion all carry over from arm A into arm B. This is exactly the contamination the clean-arm
protocol exists to prevent, and it happens silently: nothing in the job's logs calls out "this is
contaminated state" if the asset name is reused.

### `SEED_ASSET` is a different slot, and must stay one

`SEED_ASSET` (see `docs/RAILWAY_JOBS.md`, "Asset slots") pre-loads the `baseline_cache` row so an
arm skips its ~7-minute generation-0 baseline pass. It is **read-only** and must never share a
name with `STATE_ASSET`: the self-clobbering behavior described above would have the arm overwrite
the seed with its own full run DB within ~10 minutes, and the next gate seeding from that name
would receive a complete, contaminated DB — the very scenario this section exists to prevent, with
the added twist that it would arrive pre-packaged as an "asset". `run_evolve_job.sh` refuses to
start, and refuses to upload, if the two names match.

Seeding does not weaken the validity checks in §5: the seed carries a schema and one
`baseline_cache` row, so `Archive: 1 cluster(s)` still holds (the archive is seeded from baseline
rows every run), `get_resumable_champion` still finds nothing (it reads `generations`/`runs`, both
empty), and auto-carry-over still does not fire (it reads `runs`). On the first gate that uses a
seed, seed only **one** arm and confirm the two arms' `baseline F(q=…)` lines match exactly.

## 3. Corrected protocol

1. **Pick two separate state-asset names**, one per arm, e.g. `evolve-state-arm-a` and
   `evolve-state-arm-b`. Do not reuse `evolve-state.tar.gz` (the default) for either arm if that
   name has ever been uploaded to before by an unrelated run -- start both arms from a name that
   has never been uploaded to, so each arm starts genuinely cold, unless a deliberate warm-start
   from a shared pre-Phase-0 baseline is the intent (state that explicitly in RESEARCH_LOG if so).
2. **Set `STATE_ASSET` on the `evolve-job` Railway service to arm A's asset name before triggering
   arm A.** Apply it together with `RUN_MODE` and every other per-arm variable in a **single
   `railway variables --set ...` invocation** (mandatory — see `docs/RAILWAY_JOBS.md`, "Mandatory:
   set every variable for a run in ONE `railway variables --set` invocation"). A sequence of
   one-variable calls can boot a container against a half-configured set — most dangerously
   `RUN_MODE=evolve` landing before `STATE_ASSET` has been switched, which starts a real billed arm
   against the *previous* arm's state asset and contaminates it silently. Set every other `evolve`
   run parameter identically between the two arms except the
   prompting config: same `EVOLVE_SEED`, `EVOLVE_GENERATIONS`, `EVOLVE_POPULATION`, `DATASET_MANIFEST`,
   `BUDGETS_CONFIG`, `FUNNEL_CONFIG`, `SELECTION_CONFIG`, `PRICING_CONFIG`, `EVOLVE_MODEL`,
   `EVOLVE_WORKERS`, `STAR_CACHE_ASSET`, `SEED_ASSET`, `MERIDIA_BOOTSTRAP_EXECUTOR`,
   `MERIDIA_SHARED_NPZ`. The last two are performance dials read straight from the environment by
   library code (`evolution/loop.py`, `sandbox/pool.py`) rather than from any config file, so they
   do not appear in a config diff and are easy to leave set by accident. Both default OFF
   (`thread` / `0`) and neither can change any run's output — but a stray setting on one arm biases
   that arm's wall clock (`MERIDIA_SHARED_NPZ` warms the page cache), which is half of what a gate
   measures. Each arm's startup log prints a `Performance dials: …` line right after `CPU
   inventory:`; compare those two lines between the arms as the mechanical check that neither was
   set behind the config's back. Arm A's
   `EVOLVE_EXTRA_ARGS` is empty (or `--prompting-config configs/prompting.yaml`, equivalent since
   that's the default); arm B's `EVOLVE_EXTRA_ARGS="--prompting-config configs/prompting.phase1_on.yaml"`.
3. **Set `RUN_MODE=evolve` and trigger a deploy for arm A. Run it to completion.** Runs are
   sequential, never concurrent -- both arms go through the same `evolve-job` service, and
   `RUN_MODE`/`STATE_ASSET` are service-wide variables, so a second deploy while arm A is still
   running would either queue behind it or (worse) race it against the same variables.
4. **Reset `RUN_MODE=noop` immediately after arm A finishes** (manual step, per
   `docs/RAILWAY_JOBS.md` -- a crashed or completed container never resets this on its own).
5. **Run the validity checks below against arm A's uploaded state before trusting it.** If either
   check fails, arm A is invalid -- do not proceed to arm B; fix the cause (usually: `STATE_ASSET`
   pointed at a non-empty prior asset) and re-run arm A under a fresh asset name.
6. **Set `STATE_ASSET` to arm B's asset name, `RUN_MODE=evolve`, `EVOLVE_EXTRA_ARGS` to the arm-B
   flag — again all in one `railway variables --set` call — and trigger arm B.** Run it to
   completion, reset `RUN_MODE=noop`, run the same validity checks against arm B.

   **No code may land on `main` between arm A and arm B.** Both arms must run off one deploy of one
   commit, or arm B is measuring a different program than arm A and the comparison is meaningless
   regardless of how output-neutral each individual change is in isolation. PRs may be reviewed and
   approved during a gate, but not merged; batch merges into the window after the gate completes.
   The `evolve-job` service's GitHub auto-deploy trigger is disconnected as the mechanical backstop
   for this (see `docs/RAILWAY_JOBS.md`) — it protects the running container, but only this rule
   protects the comparability of the two arms.
7. **Pull each arm's resulting DB** (`scripts/pull_evolve_state.ps1`, pointed at each arm's own
   `STATE_ASSET`) to two separate local paths, then feed them to the measurement tools:
   `scripts/render_prompt_snapshot.py` (pre-gate report, already run in step 1 -- optionally
   re-run against the live post-run archive state for a sanity check) and
   `scripts/compare_runs.py <run_id_A> <run_id_B> --db-a <arm A db> --db-b <arm B db>` for the
   guardrail/primary-metric verdict.

### Validity checks (from the deploy logs, `railway logs` or the MCP `get_logs` tool)

Both checks apply to EACH arm independently, at that arm's own generation-1 start:

- **Required**, at generation-1 start: a log line of the exact form

  ```
  Archive: 1 cluster(s); baseline F(q=<q>)=<fitness> (tau=<tau>)
  ```

  (`evolution/loop.py:1421`, `f"Archive: {len(archive.sampleable())} cluster(s); baseline F(q="
  f"{selection.q})={baseline_scored.fitness:.3f} (tau={baseline_scored.threshold:.4g})"`).
  `1 cluster(s)` confirms the archive contains only the freshly-seeded BLS baseline -- no
  candidates carried over from a prior run under this `STATE_ASSET`. Any other count means this
  `STATE_ASSET` was not empty when the run started.
- **Forbidden**, anywhere in the log: the exact line

  ```
  Resuming champion from a prior invocation: candidate <id> (F=<fitness>)
  ```

  (`evolution/loop.py:1486`, `f"Resuming champion from a prior invocation: candidate "
  f"{resumed['candidate_id']} (F={resumed_scored.fitness:.3f})"`). Its presence means
  `store.get_resumable_champion` found a prior champion for this run's
  `(manifest_hash, seed, funnel_config_hash)` scope in the downloaded state -- i.e. the downloaded
  `STATE_ASSET` was not cold, contaminating this arm with a prior run's result regardless of the
  archive cluster count above.

Either check failing -> the arm is invalid; re-run it under a fresh `STATE_ASSET` name rather than
trying to "clean up" the contaminated one.

After both arms, additionally verify `RUN_MODE` reads back as `noop` on the service (per
`docs/RAILWAY_JOBS.md`'s standing rule for every job type).

## 4. Baseline cache: both arms pay it, and that's expected

Phase 0.3 bumped `INJECTION_SCHEME_VERSION`, which changed the funnel-config hash
(`funnel_config_hash`, part of `scope_key`). Any `baseline_cache` row computed before that bump
will not hit for either arm's `(manifest_hash, funnel_config_hash, seed)` scope -- both arms
recompute the BLS baseline benchmark fresh at generation 0. This is deterministic (both arms get
the identical baseline, since they share every non-prompting parameter) and does not affect the
comparison's validity; it is simply not free the way a warm cache hit would be. Budget the
baseline benchmark's wall-clock/compute cost into both arms' estimates before triggering, and do
not treat a `BASELINE_CACHE COLD`-equivalent slow start as a sign something is wrong.

## 5. Honesty clause (from the plan, restated)

Identical `--seed` aligns only generation-1 parent sampling; the two arms diverge from generation
2 onward because the LLM samples at temperature 1.0. A 3-4 generation, n=1 arm-pair is a
regression guard and a directional signal, not proof. Say so explicitly in the RESEARCH_LOG entry
for this gate, whichever way the verdict goes.
