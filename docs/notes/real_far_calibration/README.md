# Phase 5.5-F: `far_cap` calibration replay — preserved results

**This data is irreproducible.** It was measured against the pre-5.5-C archive (278 stage3
candidates in `.cache/meridia/experiments/evolve.db`), and that archive was deliberately wiped
under Phase 5.5-C shortly after these numbers were taken. Re-running
`scripts/replay_real_far_calibration.py` against a fresh archive will measure a *different*
population and cannot reproduce these figures. They are checked in because they are the sole
surviving evidence for the `far_cap = 0.50` choice.

## What was run

Every archived stage3 candidate's stored `source_code` was replayed against the exact `real_far`
battery the funnel now uses — K=20 DEV stars × 2 DR25-style signal-destroying realizations
(`inverted`, `inverted_scrambled`), 40 sandboxed evaluations per candidate — and scored against
that candidate's own control-derived `tau` from its stored `stage3_raw_rows`.

- `scores.jsonl` — one record per (candidate, star, realization): `top_score`, `crashed`, `error`,
  `elapsed`. **3,068 evaluations covering 75 fully-replayed candidates.**
- `battery_meta.json` — the 40 (tic_id, label, seed) realizations, i.e. exactly which DEV stars
  and realization seeds the battery drew under `run_seed=42`.

## Why it stopped at ~28%

Stopped early **by explicit decision**, not by failure. The full sweep (~11,120 evaluations) was
projected at several more hours on a heavily contended machine, and Phase 5.5-C's archive wipe was
brought forward — which moots the replay's remaining value, since the candidates it was measuring
were about to cease to exist. The `z` estimate had also stabilised (below).

## Result: `z`, the decision statistic

`z` = fraction of currently-`F>0` candidates that would be driven to `F'=0` under a given
`far_cap`. Phase 5.5-F's preregistered rule keys entirely off it.

| sample | `z` @ `far_cap=0.50` |
|---|---|
| 30 candidates | 0.321 (9/28) |
| 63 candidates | 0.262 (16/61) |
| **75 candidates (final)** | **0.247 (18/73)** |

Identical to 4 decimal places under **both** threshold conventions — main's quantile `tau` with
`>=`, and Phase 5.5-A2's exact bound with a strict `>` — so the calibration does not depend on
that PR.

**The estimate converged onto the rule's 0.25 boundary**, drifting from 0.32 down to 0.247 as the
sample grew: it straddles the line between "proceed as designed" (`z <= 0.25`) and "proceed, and
add the zero-region tie-break" (`0.25 < z <= 0.50`). The tie-break was therefore **kept**, which
satisfies the stricter branch and is provably harmless under the looser one — it is a strict
refinement of the previous sort key and a no-op wherever fitnesses differ. Note that a partial
sample is not a uniform random subsample of the population (candidates were replayed in id order,
which correlates with generation), so the final figure should be read as "approximately a quarter,
at the boundary", not as a converged point estimate.

## Distribution at n=75

| statistic | `far_real` |
|---|---|
| min | 0.025 |
| p25 | 0.100 |
| median | 0.225 |
| p75 | 0.400 |
| max | 1.000 |
| mean | 0.320 |

- 24/75 candidates already sit at or below `q = 0.10`.
- **2 candidates crash on all 40 evaluations** (`far_real = 1.0`). These are the concrete instances
  of the failure mode the `crash_fraction_gate=False` carve-out exists for: under the ordinary
  `max_crash_fraction` gate their sub-stage would have aborted and returned *no* rows, reading
  downstream as "never measured" and earning them a full exemption from the penalty instead of the
  maximum one.

This is a discriminating axis, not a population-wide wipeout — which is what the `z == 1.0` abandon
criterion existed to detect.

## Replay-fidelity caveat baked into the numbers

164 of the 278 archived candidates predate the `transitforge` → `meridia` package rename and import
`transitforge.detectors.base`. Replayed verbatim they score as 100% crashes — and since crashes
count as alarms, that artifact alone would have driven the measured distribution toward 1.0 and
mis-calibrated the cap off pure noise. The rename was a pure package move (that import is the only
archived reference), so the replay rewrites the prefix. See
`scripts/replay_real_far_calibration.py::_load_candidates`.
