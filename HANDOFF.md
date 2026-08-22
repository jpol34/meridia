# Handoff — 2026-08-21

This file previously described an in-progress session (Lever 1 dataset expansion, Milestone 4 not
yet started). That work has since completed and merged. This is a corrected, current-state summary
— see `README.md` ("Current status", "Current results", "Limitations", "Next experiments") and
`RESEARCH_LOG.md` for full detail; this file is just an orientation pointer.

## Repo

- **GitHub:** https://github.com/jpol34/transitforge (private), `master` branch.
- Local path: `C:\Users\jorda\projects\transitforge`
- `.venv` at repo root is the working virtualenv (`.venv/Scripts/python`, `.venv/Scripts/transitforge`,
  `.venv/Scripts/pytest`) — `python`/`py` are NOT reliably on PATH in this shell, always use the
  `.venv` binaries directly.

## Status: Milestones 1-4 complete

- **Milestones 1-3** (demo harness, `prepare-data`/`benchmark-baseline`, `evolve` autonomous LLM
  loop) — complete, per `TransitForge_Claude_Code_Prompt.md`'s status banner and README.
- **Statistical-resolution levers (post-M3)** — all three done and live-verified:
  - Lever 2: stage3 validation now evaluates each case against 2 injection seeds, not 1.
  - Lever 3: promotion requires both a margin AND a paired significance test (McNemar's exact,
    `scipy.stats.binomtest`).
  - Lever 1: smoke dataset expanded 50 -> 100 stars (`configs/smoke_dataset.yaml`); split
    stability re-verified (original 50 kept their exact prior split); `min_champion_margin`
    recalculated to `0.00926` (`1 / (2 * n_validation_stars * stage3_injection_seeds)`, 27
    validation stars).
- **Milestone 4** — done (PR #1 `e2a97c9`, bug-fix follow-up PR #2 `4140382`): `EvolutionStore`
  extended with runs/generations/promotion_attempts tables; `false_positive_rate` +
  `bootstrap_recall_ci` (star-level resampling) added as derived metrics; a 7-page
  Streamlit/Altair dashboard (Overview, Evolution, Performance by Difficulty, Pareto, Cost
  Efficiency, Candidate Lineage, Candidate Detail, Light Curve Inspector); Docker packaging with a
  `sqlite3.backup()`-based snapshot refresher (works around WAL reads failing across a Docker
  Desktop bind mount). FPR is **display-only** — it surfaces a real "trigger-happy on control
  cases" gap but does not gate promotion (deferred, see below).

## Not yet started (per README "Next experiments")

1. **Wire FPR into promotion** — currently computed/shown but not gating. Highest-priority open
   item; closes the gap Milestone 4 was originally motivated by.
2. `evaluate-holdout` command — final baseline vs. optimizer vs. champion comparison against the
   sealed holdout split. Not automatic, never part of `evolve`.
3. ~200-500 star "default" dataset — only once there's a concrete reason to scale past the
   100-star smoke dataset (per the spec's stop/go criteria).
4. Grazing-transit difficulty tier (impact parameter b > 0.8) — needs real rework of
   `injection/sampling.py`'s rejection-sampling logic (currently hard-restricted to b in [0, 0.5]),
   not just widening a bound.
5. Strengthen novelty-pressure on the LLM's proposals — duplicate detection is exact-hash only, the
   "recently tried" context window is 5 candidates, no adaptive explore-mode forcing after
   near-duplicates. Not scoped.

## Key facts worth knowing

- `evolve` makes real, billed Anthropic API calls (`claude-sonnet-5` default) — always confirm
  before triggering a live run.
- Dataset splits (100 stars, current): re-derive from `configs/smoke_dataset.yaml` +
  `data/splits.py`'s deterministic `(seed, tic_id)` hash if needed; validation-split size is 27
  stars (used in the current `min_champion_margin` calculation).
- Holdout is never touched by `evolve` by construction (no code path can express it) —
  `evaluate-holdout` doesn't exist yet, so holdout has never been evaluated at all.
- The fixed-seed-list honesty caveat (documented in README): multi-seed reduces but does NOT
  eliminate the "same answer key every generation" risk — every candidate in one `evolve`
  invocation still sees the same fixed seed list.
- User's global workflow (from `~/.claude/CLAUDE.md`): Discuss -> Plan mode -> `/plan-review`
  (adversarial review via `plan-critic`) -> build -> test locally -> PR -> merge/deploy -> verify
  live -> clean up.
