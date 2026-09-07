# Phase 1 plan -- adversarial review addendum (2026-09-06)

Review of `docs/phase1_plan_draft.md` against the code at `9ddf66d` (= `origin/main` after PR #62)
and the source paper behind roadmap 1.5 (Robnik et al. 2026, arXiv:2601.07465, MNRAS).
Verdict: **revise first** -- the architecture holds; several specifics would cause rework or a
wrong measurement if built as written.

## A. Must change before building

1. **Base branch.** Local `main` (`3ba1be2`) is stale; Phase 0 is merged only in `origin/main`
   (`9ee60fc`, PR #62). Pull before cutting PR-1, or every PR conflicts on Phase 0.

2. **The 1.4 tests cannot prove the fix as specified.**
   - `max_concurrent_candidates=1` removes the race, so the identical-seed test passes on master
     already ("write it to fail on master first" is false). Keep it as a regression guard; drop
     the claim.
   - Monkeypatching `total_cost_usd` / `total_llm_calls_this_generation` to raise breaks
     `BudgetTracker.check_before_llm_call` (`budgets.py:97,107`), which legitimately reads both
     from the worker thread. Replace with: spy on the two store methods and assert every call
     originates from `BudgetTracker` (or call count == tracker count), plus assert the persisted
     `llm_calls.prompt_text` budget line equals the pre-fan-out string for every slot.

3. **1.5 content constants are partly unsourced; do not freeze them in the anchor test.**
   Verified against the paper: `E[SNR_n] = w_n / sqrt(sum w_i^2) * SNR` with
   `w_n^2 = <S_n|S_n>` (i.e. w ~ 1/sigma -- the roadmap convention `1/w_m^2 + 1/sum w^2`, not
   the draft rewrite with w = 1/sigma^2; both are algebraically identical, so define `w`
   explicitly and match the paper); chi-squared with p < 0.01 -- but **N** dof in the paper, not
   N-1; "+52% at FAP 1%" confirmed. **Not in the paper:** the leave-strongest-out
   `Phi^-1(1 - 0.01/N)` test, the `0.88` single-event ratio, and the "SNR-scaled variant killed
   two confirmed TOIs" anecdote (the flagged cases in the paper are Kepler TTV planets). Cite a
   source for each or present them as heuristics without numbers, and restrict the anchor test
   to phrases that are load-bearing ("single-event", "p < 0.01"), ASCII-normalized (the draft
   anchor uses U+2212 minus and superscripts).

4. **Tripwire regex misses the term it was written for.**
   `(chi|χ)[\s\-²^2]*\s*(landscape|surface)` does not match "chi-squared landscape" (the letter
   s is not in the class). Use `(chi|χ)[^\n]{0,12}(landscape|surface)`. Add `trapezoid` and
   `flat[\s-]*model` -- the actual delta of `tls_like.py` is "smoothed-trapezoid ...
   Delta-chi-squared against a flat model" (`tls_like.py:7`), and neither word is needed by the
   box-template domain block. Keep `template[\s-]*(fit|refit|bank)`, `smoothstep`,
   `rounded[\s-]+shoulders`, `limb[\s_-]*darken`.

5. **Clean-arm protocol is local-file shaped; the runs are on Railway.** `run_evolve_job.sh`
   downloads `${STATE_ASSET}` from the `evolve-state` release and periodically clobbers it back.
   Running arm B after arm A on the same asset starts B from the state A uploaded -- the exact
   contamination the protocol exists to prevent. Concretely: wipe per the table list, tar
   `experiments/ datasets/`, upload as two assets, set `STATE_ASSET` per arm (env var already
   exists), run sequentially with `EVOLVE_FRESH_START=0` and `EVOLVE_EXTRA_ARGS` per arm, reset
   `RUN_MODE=noop` after each. Also: Phase 0.3 bumped `INJECTION_SCHEME_VERSION`, so the funnel
   hash changed and pre-Phase-0 `baseline_cache` rows never hit; both arms recompute the baseline
   (deterministic, still comparable -- just not free).

6. **1.1 `depth_ppm = rp_rs^2` is wrong after Phase 0.3.** Impact parameter is now sampled in
   [0, 1] including grazing (`sampling.py:27`), so "depth 625 ppm" on a grazing weak injection
   misleads the model about the one thing 1.1 exists to show. Rows drop `inclination_deg`,
   `a_rs`, `duration_days` (`funnel.py:653-664`) though `evaluation_events` has them. Either
   label it "nominal (rp/rs)^2 depth" AND add impact parameter / duration to the stage3 row
   (small; the resume path at `funnel.py:503` must mirror it), or compute geometric depth. This
   also changes the "shallowest first" ordering.

7. **1.1 `crashed` undercounts.** Sandbox timeouts/OOM under the live `CandidateWorkerPool`
   resolve via `_handle_dead_worker` with `case_flux_result=None` (`pool.py:341`), so
   `true_period` is None and **no row is appended** (`funnel.py:628`). Only in-worker exceptions
   produce crash rows. Either document "crashed = in-process exception; kills are invisible
   here" or source the crash class from `evaluation_events` (status = crashed).

8. **1.3 kind classifier is missing the pool error strings.** Add
   `sandbox worker died (timed out or crashed)` (`pool.py:344`); under the pool,
   `sandbox timed out` / `sandbox exceeded memory limit` come from `pool.py:386`, not
   `runner.py`. Table-drive the test from the real constants, not copied strings.

9. **PR-1 must pre-declare every shared surface** or PR-2/3/4 conflict textually on the
   `build_program_block` signature and render order, `_program_block_for`,
   `_GenerationPromptContext` fields, `_MIGRATIONS`, and `tests/test_evolution_loop.py`.
   PR-1 adds all keyword params (None renders nothing), all ctx fields (empty defaults), and
   fixes the section order; PR-2..5 only fill them in. Confirmed: no F1-style semantic overlap
   between PR-3 (row-based crash marker) and PR-4 (metrics-based artifacts).

10. **Resume with NULL `prompting_config_hash`.** Runs started before PR-1 have no hash; the
    mismatch check must treat NULL as unknown (allow + log), or every resume of an in-flight run
    breaks the day PR-1 merges.

## B. Fine as-is (verified against code)

- Old blockers "already fixed by Phase 0.2": **true.** `update_archive_representative`
  (`store.py:1212-1251`) guards on `pauc_gated is None` alone, matching `Archive.insert`
  (`archive.py:287`); `tests/test_evolution_archive.py:465-566` assert via fresh-store reads.
- pauc challenger-only (`loop.py:1523-1532`); `seed_baseline` never sets pauc
  (`archive.py:191-219`); `get_stage3_candidates` is whole-DB (`store.py:1328`); budget race
  (`loop.py:349-353`); `prompt_text` persisted (`loop.py:439`); log lines (`loop.py:1274`,
  `1339`); 1h system cache (`anthropic_provider.py:50`); stale allowlist sentence
  (`prompts.py:51-57` vs `validate.py:157-162`); `harmonic` counts as recovered
  (`fitness.py:35`, `recovery.py` max_harmonic=4); stderr cap 4096 (`runner.py:43`);
  `EVOLVE_EXTRA_ARGS` forwarded (`run_evolve_job.sh:154`); `--selection-config` precedent
  (`cli/main.py:376`); resume mismatch site (`loop.py:1108-1118`). All confirmed.
- 1.3 semantics (rejected children of the shown parent, same run, 2-gen lookback) are
  well-defined and implementable: `candidates.parent_id/generation/run_id/status` exist; the
  terminal `candidate_metrics` row carries `error/stdout/stderr`. Caveat to document: after a
  `replaced_representative`, the cluster candidate_id changes and older siblings detach.
  The `below_stage2_gate` number is `dev_promotion_fraction * baseline_dev_score` (run constant).
- 1.4 hoist, D6 snapshot, D8 show-once, `PromptingConfig` outside `scope_key_for`: sound.
- Table wipe list in section 4.2 is a correct superset; `get_resumable_champion` reads
  `generations JOIN runs` (`store.py:1488-1494`), both wiped; `seen_source_hashes` seeds from
  `candidates` (wiped). The post-wipe `Archive: 1 cluster(s)` check is valid.

## C. Genuine judgment calls for the user

- **Baseline pAUC gap (Q1): close it.** Post-Phase-0, `generations.champion_pauc` at gen 0
  already IS the baseline pAUC (`loop.py:1366`); showing it on the baseline block is
  consistency, not scope creep. The roadmap wording predates 0.1.
- **`harmonic_alias` (Q3): drop the class**, print the ratio under `wrong_period`. The 3% and
  m,n <= 6 constants are arbitrary and add test surface for no decision the LLM would make
  differently.
- **Domain block vs `tls_like.py` overlap.** Leave-strongest-out and single-event-domination
  vetoes share the insight behind the `tls_like.py` v0.2.0 score ("max-event-excluded
  delta-chi2, >=2 events", `tls_like.py:53,187-192`). Not the TLS delta (trapezoid template +
  delta-chi2 vs flat) and it is public literature, but the ENDPOINT.md amendment must disclose
  the overlap explicitly rather than only "TLS excluded".
- **Measurement power.** ~8-15 stage3-passers per arm; a median-pAUC "rise" at n=1 is
  unresolvable. Consider pre-registering the ship rule as "no guardrail breach AND no primary
  regression" (not "rises"), or budget a second seed per arm.
- **Byte-identity claim.** Three always-on wording changes ship regardless of flags (1.4 "at
  generation start", 1.2 fitness-line rename, 1.5.3 allowlist sentence). Fine -- but state that
  arm A includes them and that byte-identity tests compare against post-PR-1 master.
- **1.4 "calls used this generation"** is always 0 after hoisting except on resume; simpler to
  drop the clause than to caption it.
- **1.2 control summary:** `control_scores` maps None to -inf; median/p90/max must exclude
  -inf or report `n_no_candidate` separately.
