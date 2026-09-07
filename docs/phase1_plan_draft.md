# Phase 1 implementation plan — "Give the LLM real causal signal" (draft, 2026-09-06)

**Status:** adversarially reviewed 2026-09-06 (see `docs/phase1_plan_review.md`); revisions below
applied 2026-09-07, before PR-1. Verdict was "revise first" — architecture sound, ~10 specifics
needed fixing.

## Revisions applied per adversarial review (2026-09-07)

These override the corresponding sections below; sections are otherwise unchanged text from the
original draft (kept for the mechanical detail) plus the fixes noted inline where they land.

- **Base branch.** Pull `origin/main` (has PR #62 / `9ee60fc`) before cutting PR-1 — local `main`
  was stale at `3ba1be2`.
- **PR-1 determinism test (§2, §1.4).** Don't claim "fails on master" — at
  `max_concurrent_candidates=1` there's no race, so the test passes today too; keep it as a
  regression guard, not a red/green proof. Don't monkeypatch `total_cost_usd`/
  `total_llm_calls_this_generation` to raise (breaks `BudgetTracker.check_before_llm_call`, which
  legitimately reads both) — instead spy on the two `EvolutionStore` methods and assert every call
  during a generation originates from `BudgetTracker`, not from prompt construction, plus assert
  the persisted `llm_calls.prompt_text` budget line equals the pre-fan-out string for every slot in
  the generation.
- **Resume + `prompting_config_hash` (§3).** A NULL hash (any run started before PR-1 merges) must
  be treated as "unknown, allow + log", not a hard mismatch — otherwise every in-flight resume
  breaks the day this merges.
- **PR-1 must pre-declare all shared surface for PR-2..5** (§5): every future keyword param on
  `build_program_block` (default `None`, renders nothing), every future `_GenerationPromptContext`
  field (empty default), and the final section render order — so PR-2/3/4 don't textually conflict
  on the same function signature and `tests/test_evolution_loop.py` regions. This lands in PR-1
  even though the fields aren't populated until PR-2..5.
- **Deferred to PR-2/3/4/5 (recorded here so they aren't lost, not needed for PR-1):** 1.5's
  formula anchors need re-sourcing (χ² dof is N not N−1 per Robnik et al. 2026, arXiv:2601.07465;
  leave-strongest-out/0.88-ratio/"killed two TOIs" aren't in that paper — present as heuristics,
  cite what's cited); TLS tripwire regex fix (`(chi|χ)[^\n]{0,12}(landscape|surface)` plus
  `trapezoid`, `flat[\s-]*model`); clean-arm protocol needs two separate Railway state-asset
  uploads, not two DB file copies, since `run_evolve_job.sh` shares one `STATE_ASSET`; 1.1's
  `depth_ppm` needs an impact-parameter/grazing caveat or the geometric fields added to the row
  (Phase 0.3 made grazing transits real); 1.1's `crashed` kind only catches in-worker exceptions,
  not pool-level kills (`pool.py:341`) — document the gap or source from `evaluation_events`; 1.3's
  kind classifier needs the pool's own error strings (`pool.py:344,386`), not just `runner.py`'s.
  Full detail in `docs/phase1_plan_review.md` sections A.3–A.8.
- **Judgment calls resolved** (review §C, adopted): close the baseline-pAUC gap (§7 Q1) rather than
  just calling it out — it's now free post-Phase-0; drop `harmonic_alias` as a distinct class (§7
  Q3), print the ratio under `wrong_number`; ship rule for the gate is "no guardrail breach AND no
  primary-metric regression", not "primary metric rises" (measurement power at n=1 can't resolve a
  rise); `control_scores`' `-inf` sentinel for non-recovered rows must be excluded from
  median/p90/max in the 1.2 control summary, reported separately as `n_no_candidate`.

**Status:** planning draft, not yet adversarially reviewed. Run `/plan-review` on this before building.
**Scope:** `docs/ROADMAP.md` Phase 1 only (items 1.1–1.5). Phase 2+ is out of scope here.
**Sources reconciled:** `docs/ROADMAP.md` (strategically authoritative) and
`~/.claude/plans/llm-mutation-loop-improvements.md` (older; mechanical detail for the overlapping
subset — its "Phase 0"/"Phase 1" sections, 0a–0d and 1a–1g). Every claim below about current code
was re-verified against the working tree at commit `9ddf66d` (post Phase 0.1–0.5).

---

## 0. Verification pass — old plan vs. current code

The old plan's "Verification pass" table was written before Phase 0 landed. Re-checked line by line:

| Old-plan claim | Current status | Consequence for this plan |
|---|---|---|
| `build_program_block` shows hypothesis / per-case recall / ≤5 `unique_failures` / source, never *why*; no `fpr`/`tau` param | **Still true**, modulo rename: signature is now `build_program_block(label, source_text, hypothesis, fitness, recall_by_case, unique_failures, pauc_gate_note=None)` (`prompts.py:101`). "easy" recall is now also rendered (PR #55). | 1.1/1.2/1.3 all extend this function. |
| `unique_failures` returns bare `(tic_id, seed, case)`, limit 5 | **Still true** (`fitness.py:236`). | Kept as-is; `concrete_misses` is additive, not a replacement. |
| FPR/`tau_q` never shown except `[FPR-GATED x%]` | **Still true, renamed**: `_pauc_gate_note_for` (`loop.py:250`) and `_archive_digest`'s `[pAUC-GATED x%]` (`loop.py:302`) are the only exposures. **`ArchiveEntry.threshold` (= tau_q) already exists for every entry incl. baseline** (`archive.py:123`) — it's just never rendered. | 1.2's tau half needs zero plumbing. |
| `sampleable()` excludes `REFERENCE_STATUS`; documented in ENDPOINT.md | **Still true** (`archive.py:355`, `docs/ENDPOINT.md:54-56`). | TLS quarantine still binding on 1.5. |
| Digest computed once per generation, shared across siblings | **Still true** (`loop.py:1409`). | 1.4 adds `budget_summary` to the same snapshot. |
| Temperature 0.10→0.02 stale; live is 0.25→0.05 | Still true (`configs/selection.yaml`); `SelectionConfig` defaults in `archive.py` still say 0.10/0.02. Not Phase 1's concern. | Ignore. |
| "Concrete misses needs new plumbing" is mostly false — stage3 rows carry `tic_id, seed, case, injected_rp_rs, true_period_days, recovered_period_days, status, top_score` | **Still true** (`funnel.py:653-664`). `inclination_deg/a_rs/duration_days` still dropped from the row dict (present on `EvaluationEvent` and in `evaluation_events`). | 1.1 needs no new row columns for depth/period/score. **One new finding below (crashed vs no_candidate).** |
| Blocker: `ArchiveEntry.fpr` populated only for challengers | **Still true, renamed**: `pauc` computed only when `is_challenger` (`loop.py:1523-1532`); None for baseline/reference/non-challengers. | 1.2 must compute `pauc` unconditionally. |
| Blocker: `Archive.insert` replaced_representative branch guards on `fpr_gated is not None` | **Still true** (`archive.py:287`), now `pauc_gated`. | 1.2 must split "pauc always" from "gate triple only when supplied". |
| Blocker: no batch store accessor for `stage3_raw_rows` by candidate ids | **Still true** — `get_stage3_candidates()` (`store.py:1328`) returns *every* stage3 candidate in the DB. | 1.1 adds the batch accessor (old plan 0b). |
| **Blocker (review): `update_archive_representative` guard shape differs from in-memory guard, can null out `fpr_gated`** | **RESOLVED by Phase 0.2** (`store.py:1212-1251`): guard is now `if pauc_gated is None: UPDATE candidate_id, source_len only; else: UPDATE all three`. Matches the in-memory guard exactly; tests at `tests/test_evolution_archive.py:465-566` cover it via fresh DB reads. | The old plan's 1d "fix both guards" is **done**. What remains for 1.2 is a *different* change: making `pauc` writable independently of the gate triple (see §1.2). |
| Correction: `seed_baseline` never sets fpr; baseline cluster won't show FPR | **Still true** (`archive.py:182-220`), but the rows are right there in `seed_baseline(rows, run_id)` — computing `partial_auc(rows, q)` is a one-liner. | Roadmap says "call it out as a known gap"; this plan **recommends closing it** since it's nearly free (judgment call, §7 Q1). |
| Correction: don't delete `get_recent_candidates` | Done correctly in Phase 0.4; `get_recent_candidates` survives (`store.py:1091`, test-only). | n/a |
| `run_health.py` is at `src/meridia/evolution/run_health.py` | Confirmed. Has `truncation_rate`, `_cache_hit_rate`, `_top2_parent_share`, flags. **No** median-pAUC, stage3-reach, parse-failure, or output-tokens/call metrics. | Measurement tooling (old 0d) still needed. |
| `budget_summary` computed inside worker from live store state (1g) | **Still true** (`loop.py:349-353`), live race. | 1.4 unchanged. |
| Old plan 0c `scripts/render_prompt_snapshot.py`, 0d `scripts/compare_runs.py`, 1f `PromptingConfig`/`configs/prompting.yaml`/`prompt_config.py` | **None exist.** | All still to build. |
| Old plan 1e domain block ≈ 400-600 tokens (bootstrap/permutation, odd-even, Wōtan only) | **Superseded by roadmap 1.5**, which is larger and different (SES-first, N-aware vetoes with formulas, segmented detrending). Expect ~1,200-1,800 tokens. | §1.5 rewrites the content; D1 (static, in `SYSTEM_PROMPT`, 1h cache) still holds — `anthropic_provider.py:46-50` confirms `system=[{..., "cache_control": {"type":"ephemeral","ttl":"1h"}}]`. |

### New findings not in either document

- **F1 — `crashed` and `no_candidate` are indistinguishable in `stage3_raw_rows`.** A sandbox crash row (`funnel.py:629-640`) and an "empty candidate list" row (`funnel.py:648-663`) both persist as `status="not_recovered", top_score=None, recovered_period_days=None`. Only `evaluation_events.status="crashed"` distinguishes them. 1.1's `crashed` failure class therefore needs a `"crashed": True` marker added to the crash-row literal in **both** the live path (`funnel.py:629`) and the resume-reconstruction path (`funnel.py:503-515`), with `concrete_misses` treating a missing key as `False` (legacy rows).
- **F2 — `SYSTEM_PROMPT`'s import allowlist sentence is now stale.** It says "You may only import from: numpy, scipy…, math, itertools, collections, functools, dataclasses, typing, time, and meridia.detectors.base", but Phase 0.5 switched `sandbox/validate.py` to `sys.stdlib_module_names − STDLIB_DENYLIST` (`validate.py:157-162`), so `random`, `heapq`, `statistics`, `bisect`, `operator`, `enum`, `warnings`, `array`, etc. are now allowed. Since 1.5 edits `SYSTEM_PROMPT` anyway, fix this sentence in the same PR (it currently *discourages* legitimately-allowed stdlib use). Keep the explicit deny examples (os, sys, subprocess, socket, shutil, pathlib, io, urllib) — those are all still denied.
- **F3 — `harmonic` counts as recovered** (`fitness.py:35`, `_RECOVERED_STATUSES = ("exact","harmonic")`; `classify_recovery` accepts n∈[2,4]). So "harmonic_alias" cannot be a *miss* class in the naive sense. §1.1 defines it precisely as a sub-class of `wrong_period`.
- **F4 — The old plan's clean-arm log-line check strings are correct**: `"Archive: {n} cluster(s); baseline F(q=…)="` at `loop.py:1274` and `"Resuming champion from a prior invocation: candidate …"` at `loop.py:1339`. (Note the *generation-start* line at `loop.py:1377` reads "N archive cluster(s)" — a different line; check the `Archive:` one.)
- **F5 — Persisted prompt text is already available for a determinism test**: `llm_calls.prompt_text = f"{SYSTEM_PROMPT}\n\n{joined}"` (`loop.py:439`). No new column needed.
- **F6 — `candidate_metrics.error/stdout/stderr` are persisted per candidate, but only on the terminal stage's row** (`loop.py:620-652`), stderr capped at 4096 bytes (`runner.py:43`). No store accessor reads them back. Error strings have stable prefixes usable for kind classification: `"sandbox timed out"`, `"sandbox exceeded memory limit"`, `"sandbox produced no output (crashed)"`, `"candidate runtime budget exceeded"`, `"crash rate a/b exceeded max_crash_fraction …"`, `"crashed on stage{1,2,3} …: TIC/case/seedN: <sandbox error>"`; stage0 error is `"; ".join(violations)`.

---

## 1. Design decisions (carried forward + revised)

- **D1 (kept)** — Static domain content lives in `SYSTEM_PROMPT` (1h-TTL cached system block). Per-generation dynamic content stays in the user message.
- **D2 (kept, reinforced by roadmap 1.5)** — TLS is excluded entirely from all prompt content; tripwire test is mandatory (§1.5.4). Any future TLS-style content requires an explicit `docs/ENDPOINT.md` Amendment.
- **D5 (kept)** — New `configs/prompting.yaml` → `PromptingConfig` (`src/meridia/llm/prompt_config.py`), **all dials default OFF** so master's prompt is byte-identical until the A/B says go; arm B passes a config with everything ON. `runs.prompting_config_hash` persisted for attribution. **`PromptingConfig` must NOT enter `scope_key_for`** (prompt changes don't alter the signature universe) — add a regression test.
- **D6 (kept, now load-bearing)** — Every new prompt input is a pure function of `(run_seed, generation, slot, store state as of gen−1)`, computed in the main thread pre-fan-out and passed into `_evaluate_one_candidate` as a read-only argument. Concretely: one `_GenerationPromptContext` snapshot per generation (see §2).
- **D7 (new)** — Failure-kind classification and miss classification are pure functions on persisted strings/rows (no I/O), living in `fitness.py` (misses) and a new `evolution/failure_artifacts.py` (artifacts), so `render_prompt_snapshot.py` can replay them offline against any DB.
- **D8 (new)** — Show-once rule: `concrete_misses` and `failure_artifacts` render in the **parent** block only, never the inspiration block (old plan review finding: don't double-bill).

---

## 2. Cross-cutting change: the pre-fan-out prompt-context snapshot (`loop.py`)

Today `run_evolution` snapshots `best_entry` and `digest` before the `ThreadPoolExecutor` fan-out (`loop.py:1408-1409`). Phase 1 extends this to one frozen object:

```python
@dataclass(frozen=True)
class _GenerationPromptContext:
    digest: str                                   # existing
    best_entry: ArchiveEntry                      # existing
    budget_summary: str                           # 1.4 (hoisted)
    stage3_rows_by_candidate: dict[int | None, list[dict]]   # 1.1; key None = baseline rows
    failure_artifacts_by_parent: dict[int | None, list[FailureArtifact]]  # 1.3
    prompting: PromptingConfig
```

Built once per generation in the main thread right after parent sampling (so the set of parent/inspiration ids to fetch rows for is known — fetch only those, not all 32 sampleable entries), then passed as one argument to `_evaluate_one_candidate` (replacing the current `archive_digest` + `best_entry` positional args). `_program_block_for(entry, label, ctx, *, is_parent: bool)` reads everything from `ctx`. Workers do **no** store reads for prompt construction after this change.

**Test (cross-cutting, ships with 1.4 PR):** `test_identical_seed_produces_identical_persisted_prompts` — two `run_evolution` calls into two fresh stores, same seed, `generations=2, population=2, max_concurrent_candidates=1` (concurrency 1 makes the fake provider's call-indexed source deterministic in slot order), `FakeLLMProvider`, then assert the ordered `llm_calls.prompt_text` sequences are byte-identical. This is only true after 1.4; write it to fail on master first.

---

## 1.1 Concrete per-example misses

### Files / signatures

**`src/meridia/evolution/fitness.py`** — add (pure, no I/O):

```python
MissKind = Literal["crashed", "no_candidate", "below_own_threshold", "harmonic_alias", "wrong_period"]

@dataclass(frozen=True)
class ConcreteMiss:
    tic_id: str
    seed: int
    case: str
    kind: MissKind
    depth_ppm: float | None          # (injected_rp_rs ** 2) * 1e6
    true_period_days: float | None
    recovered_period_days: float | None
    period_ratio: float | None       # recovered / true, None if either missing
    top_score: float | None
    tau: float | None                # this candidate's own tau_q
    status: str | None               # raw row status ("exact"/"harmonic"/"not_recovered")

def classify_miss(row: dict, tau: float) -> MissKind | None:
    """None when the row is a thresholded recovery (not a miss). Order of checks:
    1. row.get("crashed") -> "crashed"                         (F1: needs the new row marker)
    2. top_score is None -> "no_candidate"
    3. status in _RECOVERED_STATUSES and top_score < tau -> "below_own_threshold"
    4. status == "not_recovered" and recovered_period_days is not None:
         ratio = recovered/true; if any |ratio - m/n| / (m/n) < 0.03 for m,n in 1..6, m != n,
         and classify_recovery did NOT accept it -> "harmonic_alias", else "wrong_period"
    5. else -> "wrong_period"   (defensive; should be unreachable)"""

def concrete_misses(rows: list[dict], q: float, limit: int = 8) -> list[ConcreteMiss]:
    """Non-control rows only. tau = matched_fpr_threshold(rows, q); returns [] if tau is None.
    Stratified across present kinds: round-robin over kinds in the fixed order
    (below_own_threshold, harmonic_alias, wrong_period, no_candidate, crashed) — most-actionable
    first — taking one per kind per round until `limit`. Within a kind: ascending depth_ppm
    (shallowest first: the weak tier is where recall is lost), ties by (tic_id, seed, case).
    Deterministic; no RNG."""
```

Rationale for the kind ordering: `below_own_threshold` ("you found it and didn't trust it") is invisible today and directly actionable on the score statistic; `harmonic_alias` beyond n=4 and `wrong_period` point at the period-search/ranking stage; `no_candidate`/`crashed` point at robustness.

**`src/meridia/evolution/funnel.py`** — add `"crashed": True` to the crash-row literal at both sites (`:629` live, `:503` resume). Non-crash rows do not carry the key (keeps JSON size flat; `row.get("crashed", False)` everywhere). Verify `replay.py`/`statistics.py`/`dashboard` tolerate the extra key (they index by name; should be fine — confirm with the test suite).

**`src/meridia/evolution/store.py`** — batch accessor (old plan 0b):

```python
def get_stage3_raw_rows_for_candidate_ids(self, candidate_ids: list[int]) -> dict[int, list[dict]]:
    """WHERE candidate_id IN (...) AND stage='stage3' AND stage3_raw_rows IS NOT NULL.
    Missing ids simply absent from the dict (caller degrades gracefully). Chunk the IN list at 500."""
```

Baseline rows: `run_evolution` already holds `baseline_val_rows` (`loop.py:1247`); put them in the snapshot under key `None`.

**`src/meridia/llm/prompts.py`** — `build_program_block` gains keyword-only `concrete_misses: list[ConcreteMiss] | None = None`. Renders, when non-empty:

```
Specific cases this program misses (its own threshold tau_q=12.31; depth = injected transit depth):
- TIC 1234567 weak seed 3: FOUND-BUT-BELOW-THRESHOLD -- score 9.8 < tau 12.3 (period exact, depth 310 ppm, P=7.42 d)
- TIC 2345678 weak seed 1: ALIAS -- recovered 7.53 d vs true 5.02 d (ratio 1.50), depth 280 ppm
- TIC 3456789 moderate seed 2: WRONG PERIOD -- recovered 0.83 d vs true 11.9 d (ratio 0.07), depth 640 ppm
- TIC 4567890 weak seed 4: NO CANDIDATE returned, depth 250 ppm, P=13.1 d
- TIC 5678901 moderate seed 1: CRASHED in the sandbox, depth 700 ppm
```

(Exact wording is the builder's; keep each line ≤ ~40 tokens; the `ALIAS` line should print the ratio — the ratio is the signal.)

**`loop.py::_program_block_for`** — passes `concrete_misses(ctx.stage3_rows_by_candidate.get(entry.candidate_id), q, limit=ctx.prompting.concrete_misses_limit)` **only when `is_parent=True`** and rows are present; otherwise `None`.

### Config

`PromptingConfig.concrete_misses_limit: int = 0` (0 = off). Recommended arm-B value: 8.

### Tests (`tests/test_fitness.py`, `tests/test_llm_prompts.py`, `tests/test_funnel.py`, `tests/test_evolution_store.py`, `tests/test_evolution_loop.py`)

- `classify_miss`: one case per kind, incl. `harmonic` status below tau → `below_own_threshold`; ratio 1.5 → `harmonic_alias`; ratio 0.07 → `wrong_period`; ratio 5.0 (n=5, beyond `max_harmonic=4`) → `harmonic_alias`; legacy row without `crashed` key and `top_score=None` → `no_candidate`.
- `concrete_misses`: stratification (one of each present kind before a second of any), within-kind depth ordering, limit respected, determinism (same input → same output; shuffled input → same output), control rows excluded, `tau is None` → `[]`.
- funnel: crash row carries `crashed: True` on both live and resume paths; normal row lacks the key.
- store: batch accessor returns only requested ids, parses JSON, tolerates unknown ids, chunking at >500 ids.
- prompts: `concrete_misses=None`/`[]` renders nothing (back-compat); non-empty renders one line per miss with tau shown.
- loop: misses appear in the PARENT block and never in the Inspiration block (assert via `_MessageRecordingLLMProvider`); a parent with no stored stage3 rows (e.g. legacy) degrades to no section; baseline parent renders misses from `baseline_val_rows`.

---

## 1.2 pAUC / tau visibility on every candidate's program block

### What actually remains (post Phase 0.2)

The DB guard bug is fixed. The remaining work is: (a) compute `pauc` for every archived candidate, not just challengers; (b) let `pauc` be written independently of the gate triple; (c) render `pauc` + `threshold` in every block; (d) close the baseline gap.

### Files / signatures

**`loop.py:1523-1544`** — compute `candidate_pauc = partial_auc(r.stage3_raw_rows, selection.q)` **unconditionally**; keep `pauc_gated`/`pauc_gated_vs_champion_pauc` challenger-only. Also persist it on the candidate: extend `store.update_stage3_fitness(..., pauc: float | None = None)` and add migration `ALTER TABLE candidate_metrics ADD COLUMN pauc REAL` — this is what makes the Phase 1 primary metric a one-line SQL query instead of a rows re-parse (dashboard currently recomputes from rows — `tests/test_dashboard_queries.py:153`; leave that as-is).

**`archive.py::Archive.insert`** — semantics change, documented in the docstring:
- `pauc` is the representative's own pAUC(q): always written on `new_cluster`; on `replaced_representative` always overwritten with the *new* representative's value (it describes the code being shown).
- Gate triple (`pauc_gated`, `pauc_gated_vs_champion_pauc`) is only touched when `pauc_gated is not None` (unchanged invariant: a non-challenger replace never clears a set flag).
- In-memory branch at `archive.py:287-290` becomes: `existing.pauc = pauc` (unconditional, when not None) + `if pauc_gated is not None: existing.pauc_gated_vs_champion_pauc = …; existing.pauc_gated = …`.

**`store.py::update_archive_representative`** — build the SET clause from what's supplied: always `candidate_id, source_len`; `pauc = ?` when `pauc is not None`; `pauc_gated_vs_champion_pauc = ?, pauc_gated = ?` when `pauc_gated is not None`. (A true partial UPDATE — what the old plan asked for, now for a different reason.) Update the docstring's "pass all three or none" contract accordingly.

**`archive.py::seed_baseline`** — compute `partial_auc(rows, self.config.q)` and pass `pauc=` to `insert_archive_entry`; if a baseline entry already exists with `pauc is None` (resumed/legacy scope), backfill via a new `store.update_archive_pauc(archive_id, pauc)` and set it in memory. `run_reference_benchmark`'s REFERENCE insert can pass `pauc` too (it's display-only there; reference is never sampled, so no prompt exposure).

**`_pauc_gate_note_for`** — wording tweak: "was gated at insertion: its pAUC(q) was X vs champion Y at the time" (since `entry.pauc` can now be a later representative's value, the note should cite `pauc_gated_vs_champion_pauc` as the historical comparison and say "at the time").

**`prompts.py::build_program_block`** — new keyword-only params `pauc: float | None = None`, `tau: float | None = None`, `q: float | None = None`, `control_score_summary: dict | None = None` (optional; `{"n", "median", "p90", "max"}` from `control_scores(rows)` — only available for entries with rows in the snapshot, i.e. parents; cheap and makes `below_own_threshold` misses interpretable). Rendered line, when `pauc`/`tau` supplied:

```
Score-contrast pAUC(q=0.10): 0.312 (chance floor 0.05, perfect 1.00) -- own detection threshold tau_q = 12.31
  (control scores: n=368, median 8.1, p90 12.3, max 15.0)
```

Also rename the existing fitness line's parenthetical from "recall at matched false-positive rate" to something that doesn't invite confusion with pAUC — e.g. "F(q) -- thresholded weak/moderate recall at own tau_q". (Small; do it here since this line is being touched.)

**`_archive_digest`** — append `pAUC=0.31` after `F=` for every entry (one short token group per line; it's the cached prefix, so cost is amortized).

**Optional, not in roadmap (flag):** a one-line `monotonicity_note` when `recall_easy < recall_moderate` or `moderate < weak` (data already on the entry; `context.py::monotonicity_warning` logic reusable). Cheap; include if reviewers agree.

### Config

`PromptingConfig.show_pauc_and_tau: bool = False`.

### Tests

- `tests/test_evolution_archive.py`: non-challenger insert now persists `pauc` (fresh `EvolutionStore` read) while gate fields stay None; replaced_representative overwrites `pauc` but preserves an existing `pauc_gated=True` (DB + memory, fresh read); `seed_baseline` sets baseline `pauc`; backfill on a pre-existing baseline row with NULL pauc.
- `tests/test_evolution_store.py`: `update_archive_representative` partial SET matrix (pauc only / triple only / both / neither).
- `tests/test_llm_prompts.py`: pAUC/tau line present when supplied, absent when `None`; control summary optional.
- `tests/test_evolution_loop.py`: every archived candidate (challenger or not) has non-None `candidate_metrics.pauc`; a non-challenger's program block shows pAUC when the flag is on; flag off → prompt byte-identical to master's for the same fixture.

---

## 1.3 Failure-artifact feedback (new)

### Semantics (judgment call, see §7 Q2)

"Recent rejected siblings" = candidates from the **previous `lookback` generations of the same `run_id`** whose `parent_id` equals the shown parent's `candidate_id` (`IS NULL` for the baseline parent), with a rejected terminal status. Rendered in the **parent block only**, up to `per_parent_limit`, newest first. This tells the model "these attempts to mutate *this* program failed, and how" — the OpenEvolve "return execution artifacts" pattern.

Included statuses and their artifact kinds (classification is a pure function on `(status, stage, error)`):

| `candidates.status` | terminal `candidate_metrics.stage` | kind |
|---|---|---|
| `rejected_at_stage0` | stage0 | `static_validation` (error = violations list) |
| `rejected_at_stage{1,2,3}` with error matching `sandbox timed out` | that stage | `timeout` |
| … matching `exceeded memory limit` | | `oom` |
| … matching `candidate runtime budget exceeded` | | `runtime_budget` |
| … matching `crash rate .* exceeded max_crash_fraction` | | `crash_rate` |
| … any other non-None error | | `crash` |
| `rejected_at_stage2` with error None | stage2 | `below_stage2_gate` (dev recall_score vs gate — include the number) |
| `llm_invalid_output` | — | **excluded** (no execution artifact; noise) |
| `skipped_duplicate` | — | **excluded** |

### Files / signatures

**`src/meridia/evolution/failure_artifacts.py`** (new):

```python
@dataclass(frozen=True)
class FailureArtifact:
    candidate_id: int
    generation: int
    parent_id: int | None
    hypothesis: str | None       # first line, capped ~160 chars — the *idea* that failed
    stage: str
    kind: Literal["static_validation","timeout","oom","runtime_budget","crash_rate","crash","below_stage2_gate"]
    error: str | None            # capped at `error_chars` (default 240)
    stderr_tail: str | None      # last `stderr_tail_chars` (default 400) of candidate_metrics.stderr, whitespace-collapsed
    recall_score: float | None   # only for below_stage2_gate

def classify_failure_kind(status: str, stage: str, error: str | None) -> str: ...
def artifacts_from_rows(rows: list[dict], *, error_chars: int, stderr_tail_chars: int) -> list[FailureArtifact]: ...
def render_failure_artifacts(artifacts: list[FailureArtifact]) -> str: ...
```

**`store.py`** — new accessor:

```python
def get_recent_rejected_candidates(
    self, run_id: str, before_generation: int, lookback_generations: int
) -> list[dict]:
    """candidates c JOIN the terminal candidate_metrics row (highest m.id per candidate) for
    c.run_id = ? AND c.generation >= before_generation - lookback AND c.generation < before_generation
    AND (c.status LIKE 'rejected_at_%'). Returns id, generation, parent_id, hypothesis, status,
    stage, error, stderr, recall_score. ORDER BY c.generation DESC, c.id DESC."""
```

Grouped by `parent_id` in the main thread into `ctx.failure_artifacts_by_parent`, truncated to `per_parent_limit` per parent.

**`prompts.py::build_program_block`** — keyword-only `failure_artifacts: list[FailureArtifact] | None = None`. Rendered block (parent only):

```
Recent failed attempts that started from this program (don't repeat these mistakes):
- candidate 57 (gen 3) TIMEOUT at stage1 -- idea: "vectorised matched filter over a 20k-point duration grid"
  error: crashed on stage1 smoke test: TIC 1234567/weak/seed0: sandbox timed out
- candidate 61 (gen 3) CRASH at stage2 -- idea: "GP detrend via sklearn.gaussian_process"
  error: ... ValueError: array must not contain infs or NaNs
  stderr tail: File "<candidate>", line 88, in detect ... ValueError: array must not contain infs or NaNs
- candidate 63 (gen 3) BELOW STAGE2 GATE -- idea: "...": dev recall 0.12 vs gate 0.31
```

**`loop.py`** — build `failure_artifacts_by_parent` in `_GenerationPromptContext`; `_program_block_for(..., is_parent=True)` passes `ctx.failure_artifacts_by_parent.get(entry.candidate_id)`.

### Config

`PromptingConfig.failure_artifacts_per_parent: int = 0` (0 = off; recommended 3), `failure_artifact_lookback_generations: int = 2`, `failure_artifact_stderr_tail_chars: int = 400`, `failure_artifact_error_chars: int = 240`.

### Tests

- `tests/test_failure_artifacts.py` (new): `classify_failure_kind` table-driven over the six error prefixes + stage0 + stage2-no-error; stderr tail truncation takes the *tail*; whitespace collapse; `hypothesis` capped.
- `tests/test_evolution_store.py`: accessor scopes by run_id and generation window, excludes `llm_invalid_output`/`skipped_duplicate`/`pending`/`stage3`, picks the terminal metrics row when multiple stage rows exist, baseline children (`parent_id IS NULL`) retrievable.
- `tests/test_evolution_loop.py`: gen-2 parent block includes a gen-1 rejected child's artifact (use `_AlwaysForbiddenLLMProvider`-style provider for stage0, and the existing crash-injection pattern from `test_later_stage_crash_reason_is_persisted_even_when_earlier_stage_succeeded`); never in the inspiration block; flag off → byte-identical prompt; per-parent cap respected; lookback window respected.

---

## 1.4 Fix the live prompt-race bug (`budget_summary`)

**`loop.py`** — delete the `budget_summary` construction at `:349-353`; add

```python
def _budget_summary(store: EvolutionStore, run_id: str, gen: int, budgets: Budgets) -> str
```

called once in the main thread pre-fan-out and stored on `_GenerationPromptContext`. `_evaluate_one_candidate` reads `ctx.budget_summary`. Semantics shift slightly: "calls used this generation" now reports the count *at generation start* (0 for a fresh generation; nonzero only when resuming orphans) rather than a racy mid-generation value. Update the string to say so ("at generation start"), and update `build_generation_prompt`'s docstring (`prompts.py:157-165`), which currently claims `budget_summary` "changes call-to-call" — after this change it's per-generation constant, and repair-retry continuations were already byte-identical.

No config flag: this is a correctness fix, always on.

**Tests:** the cross-cutting determinism test from §2 (must fail on master, pass after); an explicit unit test that `_evaluate_one_candidate` performs no `store.total_cost_usd`/`total_llm_calls_this_generation` calls (monkeypatch both to raise, run one generation); existing `test_initial_prompt_puts_archive_digest_and_rest_behind_cache_control_breakpoints` (`:856`) unchanged.

---

## 1.5 Domain-science content, TESS-regime-corrected

### 1.5.1 Where it lives, and gating

`prompts.py` gains `DOMAIN_SCIENCE_BLOCK: str` (module constant) and

```python
def build_system_prompt(include_domain_science_block: bool = False) -> str:
    return SYSTEM_PROMPT if not include_domain_science_block else SYSTEM_PROMPT + "\n" + DOMAIN_SCIENCE_BLOCK
```

`loop.py` computes `system_prompt = build_system_prompt(prompting.include_domain_science_block)` once per run and uses it both for `llm_provider.generate(system_prompt, messages)` and for the persisted `prompt_text`. `SYSTEM_PROMPT` itself keeps its current meaning (format + rules) so existing tests/imports don't move; only the F2 allowlist sentence changes inside it.

Cost: one 1h-TTL cache write per hour of run (system block), reads at 0.1×. Old plan's "+400-700 tokens at full price" pre-gate estimate applies to the *user-message* additions (1.1/1.2/1.3); the system block is separately amortized. Both numbers go in the pre-gate report.

### 1.5.2 Content — write this, don't re-derive it

Framing header (verbatim intent): *"The following are ideas to consider, not a checklist — pick what your hypothesis needs; the population is already prone to collapsing onto one recipe, and a detector that implements every item below is not the goal."*

Regime facts (state explicitly): single TESS sector (~27 d), 2-min cadence, injected periods 0.5–15 d, so **N = number of observed transits ranges from ~50 down to 1–2**; the hard "weak" tier lives largely at the few-transit / shallow end. The literature's completeness ceiling for 1–2 observed transits at typical planet sizes is ~50–60% — some fraction of weak cases may be undetectable at single-sector SNR regardless of algorithm; don't over-fit to chase them.

**A. SES-first detection strategy (priority 1).**
- Build around a per-cadence, duration-gridded, noise-whitened *single-event statistic* (SES): for each time t and trial duration D, the matched-filter response of a **box (top-hat) dip** template against the detrended flux, normalised by the local noise so SES(t, D) is in σ units. Estimate the local noise per segment/cadence (e.g. robust MAD of the residuals over a window several D wide, or a per-cadence `flux_err`-weighted diagonal covariance) — the diagonal-covariance linear-search stage; tractable in pure numpy, sub-second to ~10 s per star.
- Periodic detection is then the **combination of per-event statistics along a period/epoch grid**: MES(P, t0) = Σ_n SES_n / √N (quadrature) or, equivalently, a shared-depth weighted fit (depth estimate d̂ = Σ w_n d_n / Σ w_n with w_n = 1/σ_n², significance d̂·√Σw_n). This works down to N = 1 (where MES = SES), unlike a BLS/TLS periodogram which implicitly requires ≥ 2 events to build power.
- Scores must be **calibrated statistics** (σ-like) so the evaluator's own-control threshold is meaningful across stars.

**B. N-aware per-event vetoes — apply only the ones valid at the observed N; a veto written for Kepler's many-transit regime can kill real planets at N = 2–3.**
- **N ≥ 2 — depth-consistency, leave-strongest-out (subsumes odd/even).** With per-event depths A_n and weights w_n = 1/σ_n²: let m = argmax_n A_n·√w_n (the strongest event), A_rest = Σ_{n≠m} w_n A_n / Σ_{n≠m} w_n. Then
  `T = (A_max − A_rest) / sqrt(1/w_m + 1/Σ_{n≠m} w_n)`; reject when `T > Φ⁻¹(1 − 0.01/N)` (Bonferroni over the N choices of "strongest"). This is the only per-event consistency veto that is sound at N = 2–3. (Note: the roadmap writes `1/w_m²`; with w defined as inverse variance, the variance of a weighted mean is `1/Σw`, so the correct denominators are `1/w_m` and `1/Σw` — see §7 Q4.)
- **N ≥ 3 — transit-significance-consistency χ².** With per-event SNR_n and expected E_n = MES·√(w_n/Σw) (i.e. the share of the total significance event n *should* carry if all events share one depth): `chi2 = Σ_n (SNR_n − E_n)²`, `dof = N − 1`, reject when `p = 1 − CDF_χ²(chi2; dof) < 0.01`. Use the **p-value form with fixed α**, not a threshold that scales with SNR — a documented SNR-scaled variant vetoed two real confirmed TOIs in its source paper. Documented gain: ~+52% true-positive probability at fixed FAP on Kepler injections.
- **N ≥ 3 pre-filter — single-event domination:** `reject if max_n SNR_n > 0.88 · MES_total`. Cheap; catches scattered-light / gap-edge single-outlier "detections".
- **N ≤ 5, long period — "Chases" test:** for each transit, search a window of ±(a few × D, e.g. 3–10 D) around the event for a comparable-amplitude dip or bump; if a comparable feature exists nearby, the event is more likely variability/systematics than a transit. Explicitly a *long-period* test — near-useless at short P where windows overlap.
- **N = 1 — no consistency veto is possible.** Rely on the SES's own significance plus **model comparison at the event**: fit the local window with (i) box transit, (ii) step function, (iii) single-cadence outlier / spike, (iv) local-variability (e.g. low-order polynomial or sinusoid) models, and compare BIC/Δχ² — the transit model must win by a margin (Foreman-Mackey et al. 2016 single-transit approach). Also prefer events not adjacent to a gap edge.

**C. Segmented, gap-aware detrending.** Wōtan-style sliding-window robust location (Tukey biweight, window ≈ 3× the longest trial duration, ~0.5–1 d) — but **split at data gaps** rather than one continuous filter: mask all cadences with non-zero QUALITY flags (if available — else treat NaNs/outliers as masked), break segments at gaps > ~2–3 h, and **deweight the ~0.25–0.5 d after each gap** where TESS scattered-light / momentum-dump ramps concentrate. Fit and normalise each segment independently. Reject (or heavily downweight) SES peaks whose in-transit window spans a segment boundary.

**D. Calibrating the score.** Because the evaluator thresholds you at a high quantile of your own control-curve scores, anything that inflates control scores uniformly buys nothing; what wins is *contrast*: whitening that makes noise-only SES ≈ N(0,1), vetoes that remove the single-outlier/gap-edge tail from the null, and combining events in a way whose null distribution you understand.

**What NOT to include (D2/roadmap): no limb-darkened / physically-shaped transit templates, no χ²-landscape template-fit significance, no TLS naming or description.** The box template in (A) is deliberate.

Estimated size: ~1,200–1,800 tokens. Put the realistic-expectations sentence in the block *and* in a code comment above `DOMAIN_SCIENCE_BLOCK` (roadmap asks for both).

### 1.5.3 F2 allowlist sentence fix (same PR)

Replace the "You may only import from: …" sentence with: "You may import numpy, scipy, astropy, sklearn, pandas (and their submodules), `meridia.detectors.base`, and most of the Python standard library (math, itertools, collections, functools, dataclasses, typing, time, random, heapq, statistics, bisect, …). Process/filesystem/network modules (os, sys, subprocess, socket, shutil, pathlib, io, urllib, pickle, threading, multiprocessing, …) and open/eval/exec/__import__/compile/dunder-getattr are rejected before your code runs." Source of truth: `validate.py::THIRD_PARTY_ALLOWED`, `STDLIB_DENYLIST`. Add a test that every module the sentence *names as allowed* is in `ALLOWED_IMPORT_ROOTS` and every one it names as denied is not (keeps the prose from drifting again).

### 1.5.4 TLS tripwire test (`tests/test_llm_prompts.py::test_prompt_scaffolding_never_names_tls`)

Applies to **static prompt text only** — `build_system_prompt(True)`, `build_system_prompt(False)`, `DOMAIN_SCIENCE_BLOCK`, `_REPAIR_SUFFIX`, `build_validation_repair_message([])`, and `build_generation_prompt(...)` rendered with neutral placeholder blocks (`"PARENT"`, `""`, `"- F=0.0"`, `"$0"`) for both `diverge` values, plus `_pauc_gate_note_for` on a synthetic gated entry and `render_failure_artifacts([])`. It does **not** scan archive-derived dynamic content (LLM-written source may legitimately contain any word; the reference detector's own source is already excluded by `sampleable()` and ENDPOINT.md).

Forbidden patterns (case-insensitive; word-boundaried where noted):

```python
_TLS_TRIPWIRE = [
    r"\bTLS\b", r"transit[\s-]*least[\s-]*squares", r"limb[\s_-]*darken",   # method name + its core delta
    r"\bClaret\b", r"Mandel", r"\bAgol\b", r"quadratic[\s-]+limb",           # LD / physical-template literature
    r"smoothstep", r"rounded[\s-]+shoulders",                               # tls_like.py's own vocabulary
    r"\bHippke\b",                                                          # TLS authorship
    r"(chi|χ)[\s\-²^2]*\s*(landscape|surface)",                              # χ²-landscape significance
    r"template[\s-]*(fit|refit|bank)",                                      # template-refit framing (tls_like.py's "template refit")
]
```

Also assert the block **does** contain a few required anchors (`"single-event"`, `"Φ⁻¹(1 − 0.01/N)"` or an ASCII equivalent, `"0.88"`, `"dof = N − 1"`) so a future edit that guts the content is also caught. Note `template[\s-]*(fit|refit|bank)` will flag Phase 2's planned "template-bank" direction axis if it's ever put in static text — that's intentional; Phase 2 must phrase it as "duration/shape grid" or amend ENDPOINT.md.

### Config

`PromptingConfig.include_domain_science_block: bool = False`.

### Tests

Tripwire (above); allowlist-sentence consistency test; `build_system_prompt(False) == SYSTEM_PROMPT`; token-count of `DOMAIN_SCIENCE_BLOCK` ≤ 2,000 (guard against creep; use the Anthropic token-count endpoint in `render_prompt_snapshot.py`, and a rough `len/3.5` bound in the unit test).

---

## 3. `PromptingConfig` and plumbing (shared by 1.1/1.2/1.3/1.5)

**`src/meridia/llm/prompt_config.py`** (new):

```python
class PromptingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    show_pauc_and_tau: bool = False
    concrete_misses_limit: int = 0
    failure_artifacts_per_parent: int = 0
    failure_artifact_lookback_generations: int = 2
    failure_artifact_stderr_tail_chars: int = 400
    failure_artifact_error_chars: int = 240
    include_domain_science_block: bool = False

def load_prompting_config(path: Path) -> PromptingConfig
```

`configs/prompting.yaml` ships with all defaults (OFF) plus comments; `configs/prompting.phase1_on.yaml` with the arm-B values. CLI: `meridia evolve --prompting-config PATH` (default `configs/prompting.yaml`), mirroring `--selection-config` at `cli/main.py:376`. `run_evolution(..., prompting_config: PromptingConfig | None = None)`. Store: migration `ALTER TABLE runs ADD COLUMN prompting_config_hash TEXT`; `insert_run(..., prompting_config_hash=)`; `_hash_prompting_config` next to `_hash_selection_config` (`loop.py:207`). Resume: treat a prompting-config-hash mismatch like the population/model mismatch at `loop.py:1108-1118` (raise `ResumeConfigMismatchError`) — otherwise an A/B arm could silently change prompts mid-run. Railway: `scripts/run_evolve_job.sh` already forwards `EVOLVE_EXTRA_ARGS`; arm B sets `EVOLVE_EXTRA_ARGS="--prompting-config configs/prompting.phase1_on.yaml"`. No new env var needed.

Tests: `scope_key_for` unchanged by any `PromptingConfig` value (regression: the 100→150-star scope-reset mistake); hash round-trips through `runs`; `extra="forbid"` rejects a stale key; resume mismatch raises.

---

## 4. Measurement / gate (preregistered, go/no-go)

### 4.1 Pre-gate (free, blocking, before any live run)

`scripts/render_prompt_snapshot.py --db experiments/evolve.db --run-id <id> --generation N --prompting-config A|B` renders every slot's `(system, cached_prefix, rest)` for a real archive state under both configs and prints, per config and for **both** `population=3/concurrency=4` and `population=8/concurrency=8` (D3: cache economics differ at population > concurrency): total input tokens/call (via the API token-count endpoint), cache-eligible prefix tokens, system-block tokens, and the per-section deltas (misses, artifacts, pAUC/tau lines, domain block). Put the numbers in the PR. **Cut `concrete_misses_limit`/`failure_artifacts_per_parent` before going live if the full-price user-message delta exceeds +15%** vs config A on a representative ~15k-token call.

### 4.2 Clean-arm A/B protocol (adopted from the old plan's review-corrected version; verified against current code)

1. `cp experiments/evolve.db experiments/evolve.armA.db` and `…armB.db`. In each: `DELETE FROM archive; DELETE FROM generations; DELETE FROM candidates; DELETE FROM candidate_metrics; DELETE FROM parent_samples; DELETE FROM promotion_attempts; DELETE FROM llm_calls; DELETE FROM evaluation_events; DELETE FROM state_events; DELETE FROM runs;` **Keep `baseline_cache` and `reference_cache`** so neither arm re-pays the baseline benchmark. (Rationale unchanged: `get_resumable_champion` reads `generations ⋈ runs`, not `archive`, so wiping only `archive` leaves a resumable champion that suppresses `diverge`, raises the stage2 gate, and starves stage3 — directly corrupting the primary metric. Wiping `llm_calls`/`evaluation_events`/`promotion_attempts`/`state_events`/`runs` too is a superset that also keeps `run_health` and `compare_runs` clean; they're all per-run rows.)
2. Run each arm on Railway (not locally — documented history of silent local kills) with identical `--seed`, `--generations`, `--population`, `--no-carry-over`, manifest, model; arm A `configs/prompting.yaml` (all OFF), arm B `configs/prompting.phase1_on.yaml`. Both arms include 1.4 (it's a bug fix, not a treatment).
3. **Validity checks before trusting either arm** (from the deploy log): the `"Archive: 1 cluster(s); baseline F(q=…)="` line (`loop.py:1274`) at start, and **no** `"Resuming champion from a prior invocation"` line (`loop.py:1339`). Either check failing → arm invalid, re-run. After both arms: verify `RUN_MODE` is reset to `noop` (`docs/RAILWAY_JOBS.md`).
4. Honesty clause: identical seed aligns only generation-1 parent sampling; arms diverge from gen 2 because the LLM samples at temperature 1.0. A 3–4-generation, n=1 arm is a **regression guard and directional signal, not proof**. Say so in RESEARCH_LOG.

### 4.3 Guardrails (any breach = automatic no-go)

Computed by an extended `run_health.py` + new `scripts/compare_runs.py run_id_A run_id_B --db-a … --db-b …`:

- mean **input cost/call** ≤ +15% vs arm A (`llm_calls.estimated_cost_usd` restricted to input pricing; `render_prompt_snapshot` predicts this — if the live number disagrees by >5 points, investigate caching before reading the science metrics);
- mean **output tokens/call** not worse (output is ~5× input price; budgets.yaml notes the cap was hit 43% of the time pre-raise — a domain block can plausibly grow modules);
- `truncation_rate` (existing) not worse;
- **parse-failure rate** (`llm_invalid_output` / candidates) and **stage0 rejection rate** not worse — new `run_health` fields;
- `cache_hit_rate` (existing) not below the existing flag threshold, and not worse than arm A by more than the population>concurrency loss `render_prompt_snapshot` predicted.
- Determinism is **not** a live guardrail (unit-tested only, §2).

### 4.4 Phase 1 primary metric

**Median `candidate_metrics.pauc` over stage3-passing candidates rises** (arm B vs arm A). Uses the new column from §1.2; the pAUC chance floor at q=0.10 is 0.05, perfect is 1.0. Report alongside the champion's final pAUC and F(q) with the bootstrap CI `paired_bootstrap_delta` already produces.

Secondary (directional, no veto power on their own): distinct signatures admitted (`new_cluster` count), stage3 reach rate (stage3-passing / candidates with source), mean stage3 F(q), `below_own_threshold` miss-share in arm B's later generations vs earlier (does the miss feedback actually move the thing it names?), share of rejected candidates whose failure kind repeats the parent's most recent artifact kind (does artifact feedback reduce repeated failure modes?).

**Go/no-go:** ship (flip `configs/prompting.yaml` defaults to ON in a follow-up PR) if no guardrail breaches and the primary metric moves in the predicted direction with no secondary clearly worse. Otherwise: keep the code (flags OFF), write the negative result in RESEARCH_LOG, and decide per-flag with a second arm if the token report shows one section dominates cost.

### 4.5 Carried-forward item (not a Phase 1 blocker)

The pAUC targeted-gaming stress test (ROADMAP "Carried forward") gates **Phase 2.5**'s promotion-gate changes, not Phase 1. It should nonetheless be scheduled soon after 0.1 (it validates the metric itself). Phase 1's primary metric is a *measurement* of pAUC, not a change to the gate, so it's not blocked — but note in the PR that if the stress test later finds pAUC gameable, Phase 1's A/B result must be re-read with that in mind.

---

## 5. PR / worktree split and ordering

One worktree + PR per unit; each independently testable and mergeable; each verified with a real local `evolve` run against the fake-or-real provider before merge (`run` skill). Order chosen so each PR's tests can be written against the previous PR's merged state.

| # | Worktree / PR | Contents | Depends on | Size |
|---|---|---|---|---|
| **PR-1** | `phase1-prompt-context-snapshot` | 1.4 hoist; `_GenerationPromptContext`; `PromptingConfig` + yaml + CLI flag + `runs.prompting_config_hash` + resume mismatch + scope_key regression test; determinism test (§2). No prompt content change yet (all flags OFF and no consumers) → master prompts byte-identical. | — | S/M |
| **PR-2** | `phase1-pauc-visibility` | 1.2 (unconditional pauc, `candidate_metrics.pauc` column, guard split in `Archive.insert`/`update_archive_representative`, baseline pauc + backfill, block/digest rendering, gate-note wording). | PR-1 | M |
| **PR-3** | `phase1-concrete-misses` | 1.1 (`crashed` row marker, `classify_miss`/`concrete_misses`, batch rows accessor, rendering, parent-only wiring). | PR-1 (PR-2 only for the shared tau line — can rebase) | M |
| **PR-4** | `phase1-failure-artifacts` | 1.3 (`failure_artifacts.py`, store accessor, rendering, wiring). | PR-1 | M |
| **PR-5** | `phase1-domain-science-block` | 1.5 (`DOMAIN_SCIENCE_BLOCK`, `build_system_prompt`, F2 allowlist sentence fix + consistency test, TLS tripwire). Requires an `ENDPOINT.md` "Amendments" entry recording D2 (TLS excluded; box template deliberate). | PR-1 | S code / L content |
| **PR-6** | `phase1-measurement-tooling` | `render_prompt_snapshot.py`, `run_health` additions, `compare_runs.py`, `configs/prompting.phase1_on.yaml`. | PR-2..5 merged (it renders all sections) | M |
| **Gate** | — | Pre-gate token report → live A/B on Railway → RESEARCH_LOG entry. | PR-6 | — |
| **PR-7** | `phase1-enable-defaults` | Flip `configs/prompting.yaml` (and the Railway config if separate) to the winning flag set; update docs. Only if go. | Gate | XS |

PR-2/3/4/5 are independent of each other and can run as parallel worktrees (cap 2–3 concurrent per the workflow rules — suggest PR-2 + PR-5 first (both touch different files), then PR-3 + PR-4). Run `/plan-review` on this document before PR-1, and `/code-review` on PR-2 (guard semantics) and PR-5 (content) before opening.

---

## 6. Test coverage summary (per sub-item, for the reviewer's checklist)

- **1.1**: classification per kind; stratification/ordering/limit/determinism; `crashed` marker both funnel paths; batch accessor; back-compat rendering; parent-only wiring; legacy-rows degradation; baseline misses.
- **1.2**: unconditional pauc persisted (fresh DB read); partial SET matrix; gate flag preserved on non-challenger replace; baseline pauc + backfill; rendering on/off; flag-off byte-identity.
- **1.3**: kind classifier table; tail/cap semantics; accessor scoping/exclusions/terminal-row selection; parent-only wiring; window + cap; flag-off byte-identity.
- **1.4**: determinism test (fails on master); no store reads for prompt construction inside the worker; existing cache-breakpoint test unchanged.
- **1.5**: tripwire (negative + positive anchors); allowlist-sentence ↔ `validate.py` consistency; `build_system_prompt(False) == SYSTEM_PROMPT`; size bound.
- **Cross-cutting**: `scope_key_for` invariant to `PromptingConfig`; hash persisted; resume mismatch raises; `extra="forbid"`.

---

## 7. Open questions / judgment calls (flagged, not papered over)

1. **Baseline pAUC — close the gap or leave it?** Roadmap 1.2 says to *call it out* as a known gap; this plan proposes closing it (one `partial_auc` call in `seed_baseline` + a backfill for existing scopes). Cheap, but it's a deviation from the roadmap's stated scope and touches the idempotent-seed path. Recommend: close it; reviewer to confirm.
2. **"Recent rejected siblings" semantics (1.3).** This plan reads it as "rejected children of the shown parent, previous `lookback` generations, same `run_id`". Alternatives: (a) all rejected candidates in the last generation regardless of parent (more signal, more tokens, less causal); (b) same `scope_key` across runs (more history, but stale under changed funnel configs and contaminates the clean-arm protocol). Recommend the per-parent/same-run reading; it's the one that's a pure function of gen−1 store state and matches "siblings".
3. **`harmonic_alias` definition (1.1).** Since n∈[2,4] harmonics already count as *recovered*, this plan defines the miss class as "recovered period within 3% of a small rational m/n (m,n ≤ 6) that `classify_recovery` did not accept" (e.g. 3/2, 5/2, 5×). The 3% and the m,n ≤ 6 bound are arbitrary; reviewer may prefer simply printing the ratio under `wrong_period` and dropping the class.
4. **Depth-consistency denominator (1.5).** The roadmap writes `√(1/w_m² + 1/Σw²)`; with w_n = 1/σ_n² the variance of a weighted mean is `1/Σw`, so the statistically correct form is `√(1/w_m + 1/Σ_{n≠m} w_n)`. This plan uses the corrected form in the prompt text. If the roadmap's `w` was meant as `1/σ` (not `1/σ²`) the two agree — either way the prompt must define `w` explicitly so the formula is unambiguous. **Reviewer with the source paper should confirm.**
5. **E_n in the χ² consistency test (1.5).** The roadmap gives `chi2 = Σ(SNR_n − E_n)²` without defining `E_n`; this plan uses `E_n = MES·√(w_n/Σw)` (each event's expected share of the total significance under a shared depth). Confirm against the source paper before the content ships.
6. **Tripwire breadth vs. false positives.** `template[\s-]*(fit|refit|bank)` and `(chi|χ)…(landscape|surface)` are deliberately broad; the domain block legitimately uses "χ²" (consistency test) and "box template" — the patterns above are tuned to avoid those, but a builder rewording the block could trip them. That's the intended failure mode (fail closed), but flag it.
7. **Default-OFF vs default-ON.** Default-OFF keeps master byte-identical and gives a clean A/B, at the cost of an extra PR-7 and the risk that flags stay off forever if the A/B is never run. Alternative: default ON, A/B with arm A = explicit all-OFF config. Recommend OFF-until-measured (matches D5 and the project's "don't stack unmeasured changes" rule).
8. **Token growth in the user message.** 1.1 (8 misses, ~35 tokens each) + 1.3 (3 artifacts, ~80 tokens each) + 1.2 (~40 tokens) ≈ +560 tokens per parent block at full price, before the domain block. That's inside the +15% guardrail on a ~15k call but not by a huge margin; if `render_prompt_snapshot` shows more, cut artifacts to 2 before misses to 6.
9. **`crashed` row marker touches the funnel/replay/statistics surface.** Adding a key to persisted `stage3_raw_rows` is backward-compatible for readers, but `replay.py` and `paired_bootstrap_delta` should be smoke-tested with mixed old/new rows. Low risk; verify rather than assume.
10. **Resume + `prompting_config_hash` mismatch as a hard error.** Strict, but consistent with the population/model check. If someone needs to change prompt flags mid-run they can `--fresh-start`. Flag in case that's too strict for ad-hoc Railway replays (`RUN_MODE=replay` doesn't go through `run_evolution`, so it's unaffected).

---

## 8. Explicitly out of scope (Phase 2+ / other)

Direction-assigned siblings, per-sibling digest sampling, `<approach>` tag, stagnation injection, selection-math/promotion-gate changes, k-NN novelty, isotonic fitness, staged-pipeline convention, property/invariant checks, allowlist widening beyond the F2 prose fix, held-out reliability set, real-planet test set, the pAUC gaming stress test (scheduled separately; see §4.5), `evaluate-holdout`.
