# Shape-based goodness-of-fit ablation (2026-09-09)

## Why this exists

A "structural finding" was floated (and then partially walked back) claiming that a box-search
periodogram detector cannot reach TLS-competitive real-world false-alarm performance, and that
only shape-based goodness-of-fit (fitting a transit profile and scoring fit quality) could close
the gap -- which would justify relaxing the system prompt's current ban on that technique as a
candidate's PRIMARY detection statistic at N>=2. Adversarial review rejected acting on that claim
as stated, because it is contradicted by this project's own measurement: a plain BLS baseline
(zero shape information) already landed at `scr_variant_far = 0.101` against a target of `q =
0.10` in a live `reliability-check` run on the full 46-star VALIDATION split (docs/ROADMAP.md's
Phase 5.5 entry) -- i.e. box-search CAN control real-world false-alarm rate correctly.

What had never been measured directly is **recall at matched FAR**: does a shape-based detector
recover meaningfully more real/synthetic transits than a box detector does, at the SAME
false-alarm rate? That is the actual open question this ablation measures.

**Note on the roadmap citation this experiment was asked to reference**: this task's brief asked
for results to be framed against a "Phase 5.5-D" roadmap entry. As of this writing,
`docs/ROADMAP.md` has no Phase 5.5-D subsection -- Phase 5.5 ("Promotion-gate hardening against
real-data degeneracy") has entries 5.5-A/B/C only, plus a "Carried forward" section and Phase 6.
The nearest actually-existing context for "narrowing the quarantine" is `docs/ENDPOINT.md`'s
"disclosed limitations" section, which currently states the quarantine is deliberately strict
(the TLS reference's method must never reach an LLM prompt, "not because the technique is a trade
secret" but because "a discovery claim would be invalid if the known answer had been fed to the
LLM"). This report is written against that actual text, not an entry that does not exist in the
repository as of 2026-09-09; it does not modify `docs/ROADMAP.md` or `docs/ENDPOINT.md`.

## What was built

Two new hand-written, quarantined reference detectors, in
`src/meridia/detectors/reference/`, following the exact quarantine convention
`tls_like.py`/`tls_reference.py` already use (never inserted into the archive except with
`status="reference"`, never sampled as a parent, never shown in a prompt -- see
`detectors/reference/__init__.py`):

- **`box_gof.py::BoxGOFDetector`** -- a plain BLS box/top-hat search (the same coarse period grid
  and peak-dedup convention as the existing BLS baseline and `tls_like.py`), scored by
  `depth / depth_err` SNR (`astropy.timeseries.BoxLeastSquares.compute_stats`), deliberately NOT a
  chi-squared/goodness-of-fit statistic. Represents what the system prompt already permits at
  N>=2.
- **`trapezoid_gof.py::TrapezoidGOFDetector`** -- the identical BLS coarse-grid peak search, but
  each peak is scored by fitting a small, fixed bank of trapezoid shapes (ingress/egress
  fractions 0.15/0.4/0.7/1.0, mirroring `llm/directions.py::DIRECTION_POOL`'s existing
  "AXIS: template-bank" entry, which already describes this exact technique to the LLM as a
  permitted SEARCH-side idea) via closed-form weighted least squares, and scoring by
  `sqrt(delta_chi2)` improvement over a flat (no-transit) null -- AS THE PRIMARY detection
  statistic. This is deliberately the technique the system prompt currently bans as a primary
  statistic at N>=2; it is built here only as a hand-written, quarantined reference for
  measurement, never exposed to the LLM.

Both detectors are built to the same period-grid/pipeline-shape budget (identical
`min_period_days`/`max_period_days`/`n_periods`/`duration_days` grid, identical alias-dedup rule,
no nonlinear optimizer in either) so the comparison isolates the shape-model + primary-statistic
choice, not incidental differences in search thoroughness.

Quarantine was verified two ways: (1) neither detector is ever inserted into the archive in this
experiment's measurement script -- the script never opens an `EvolutionStore`/`Archive` at all,
so nothing here can reach a prompt by construction; (2) a new test file,
`tests/test_shape_gof_quarantine.py`, statically confirms neither class name nor either module's
opening docstring line appears anywhere in `SYSTEM_PROMPT` or `DIRECTION_POOL`.

New tests: `tests/test_box_gof.py`, `tests/test_trapezoid_gof.py`,
`tests/test_shape_gof_quarantine.py` (12 tests total, all passing), plus the full existing
`tls_like`/`tls_reference`/reference-detector test suite re-run clean (31 tests passing,
`pytest tests/ -k "reference or box_gof or trapezoid or tls_like or tls_reference" -m "not slow"`).

## Methodology and scope reduction

Both measurements below reuse this project's existing, already-battle-tested machinery directly
(no archive/DB writes anywhere in this experiment):

- **Reliability-check battery**: `evaluation/reliability_transforms.py::dr25_style_realizations`
  (identity / 3 scrambled variants / inverted / inverted-scrambled) on real, cached, non-injected
  VALIDATION-split light curves, with a per-detector threshold from
  `evolution/fitness.py::matched_fpr_threshold` derived from that detector's own
  `scrambled_scr1/2/3` scores at `q=0.10` -- byte-identical methodology to
  `evaluation/reliability_check.py::_run_battery_for_source`, just reimplemented standalone (that
  module resolves "the champion" via `Archive.best()`, which requires an `EvolutionStore` this
  experiment deliberately never opens).
- **Recall at matched FAR**: `evolution/loop.py::stage3_rows_for_trusted_detector` (the same
  code every trusted in-process detector -- BLS baseline, TLS reference -- already goes through
  for stage3 scoring), then `evolution/fitness.py::thresholded_recall_by_case` at `q=0.10`
  (per-case recall gated on the row's OWN control-score-derived threshold, i.e. recall AT the
  matched-FAR operating point, exactly the quantity in question).

All light curves came from the already-cached 150-star smoke dataset
(`.cache/meridia/mastDownload`, `.cache/meridia/datasets/smoke.json` -- 73 dev / 46 validation /
31 holdout). **No new MAST downloads were triggered.** The script never opens an
`EvolutionStore`/`Archive` and never touches `evolve.db`.

Real `transitleastsquares` (`TLSReferenceDetector`) measured live at ~180-370s/star on this
sector length (1104s for 3 stars in the recall pass alone) -- consistent with its own module
docstring's ~20-70s/call figure once every stage3 case/control realization is counted. A full
46-star x 8-seed battery for TLS alone would run into multiple hours, which is disproportionate
for a first pass at this question and was avoided per the task's "use the smallest reasonable
subset" instruction. Two passes were run instead:

1. **First pass, all 4 detectors** (BLS baseline, TLS reference, Box-GOF, Trapezoid-GOF): 5
   VALIDATION stars for the reliability-check battery, 3 VALIDATION stars x 1 injection seed for
   the recall benchmark. This is the only pass that includes real TLS.
2. **Second pass, 3 detectors** (BLS baseline, Box-GOF, Trapezoid-GOF only -- all under ~25s/star,
   so affordable at higher N): 20 VALIDATION stars for both the reliability-check battery and the
   recall benchmark, 1 injection seed. This pass exists specifically to give the box-vs-trapezoid
   comparison -- the actual question -- more statistical resolution than 3 stars allows. TLS's
   numbers are reported from pass 1 only, as context/anchor, not re-measured here.

This is still a small sample relative to the project's full battery (46 stars x 8 seeds for
stage3, 46 stars for reliability-check) -- see "Caveats" below.

## Results

### Reliability-check battery (real, non-injected VALIDATION stars; q=0.10 target)

| Detector | Pass | N stars | `scr_variant_far` | `inverted_far` | `inverted_scrambled_far` |
|---|---|---|---|---|---|
| BLS baseline | 1 (n=5) | 5 | 0.133 | 0.000 | 0.000 |
| TLS reference | 1 (n=5) | 5 | 0.133 | 0.000 | 0.000 |
| Box-GOF | 1 (n=5) | 5 | 0.133 | 0.200 | 0.000 |
| Trapezoid-GOF | 1 (n=5) | 5 | 0.133 | 0.000 | 0.200 |
| BLS baseline | 2 (n=20) | 20 | 0.100 | 0.100 | 0.050 |
| Box-GOF | 2 (n=20) | 20 | 0.100 | 0.100 | 0.050 |
| Trapezoid-GOF | 2 (n=20) | 20 | 0.100 | 0.100 | 0.100 |

`scr_variant_far` is exactly matched to `q=0.10` for all three by construction (that is what
`matched_fpr_threshold` guarantees). The discriminating column is `inverted_scrambled_far` --
the hardest null test (both direction-inverted AND block-scrambled) -- where BLS and Box-GOF both
land at 0.05 (half the target rate, i.e. that null is *harder* to fool than the calibration
target) but Trapezoid-GOF lands at 0.10, double their rate. Trapezoid-GOF is the *worse*
detector on the one axis that actually separates the three at n=20.

### Recall at matched FAR (q=0.10), synthetic injection benchmark

| Detector | Pass | N stars x seeds | weak recall | moderate recall | easy recall |
|---|---|---|---|---|---|
| BLS baseline | 1 (n=3x1) | 3x1 | 0.333 | 1.000 | 1.000 |
| TLS reference | 1 (n=3x1) | 3x1 | 0.333 | 1.000 | 1.000 |
| Box-GOF | 1 (n=3x1) | 3x1 | 0.333 | 1.000 | 1.000 |
| Trapezoid-GOF | 1 (n=3x1) | 3x1 | 0.333 | 1.000 | 1.000 |
| BLS baseline | 2 (n=20x1) | 20x1 | 0.000 | 0.150 | 0.600 |
| Box-GOF | 2 (n=20x1) | 20x1 | 0.000 | 0.150 | 0.650 |
| Trapezoid-GOF | 2 (n=20x1) | 20x1 | 0.000 | 0.100 | 0.550 |

Raw per-detector JSON (thresholds, all FAR axes, per-case n/recall) is attached at
`docs/shape_gof_ablation_2026-09-09_results.json` (pass 1) and
`docs/shape_gof_ablation_2026-09-09_results_expanded.json` (pass 2).

## Interpretation

At the sample sizes measured here, **shape-based goodness-of-fit does not close a real-world gap
against a plain box search, and the one shape-based detector built specifically to test the
system prompt's current ban (Trapezoid-GOF, fitting a shape and scoring chi-squared improvement
as the PRIMARY statistic) is a net *regression*, not an improvement**:

- **Recall at matched FAR (n=20 stars, the higher-resolution pass):** Box-GOF ties or very
  slightly beats the BLS baseline (+0.05 on `easy` only; identical on `weak`/`moderate`).
  Trapezoid-GOF is *worse* than baseline on every case that has any signal at all (`moderate`:
  0.10 vs 0.15; `easy`: 0.55 vs 0.60).
- **Reliability (n=20 stars):** Trapezoid-GOF also has the worst false-alarm behavior of the
  three on the hardest null test (`inverted_scrambled_far` 0.10 vs 0.05 for both BLS and Box-GOF)
  -- i.e. it is not winning recall by trading away reliability in a way this table hides; it is
  simply weaker on both axes measured.
- Plain box-search SNR (Box-GOF) essentially matches BLS's own depth/depth_err statistic, which
  is unsurprising -- both are the same search with a very similar scoring rule. The real
  discriminator this experiment was built to test -- fitting an explicit transit *shape* and
  scoring the fit quality -- is the one detector that underperforms.

**This directly answers the question 5.5-D was raised to resolve.** The premise that motivated
considering an `docs/ENDPOINT.md` quarantine amendment -- that box-search is structurally
incapable of TLS-competitive real-world performance, and that only shape-based GOF could close
that gap -- is not supported by this measurement. Combined with the adversarial review's earlier
finding (a plain BLS baseline already lands at `scr_variant_far` matched to `q=0.10` in a live
46-star run), the working hypothesis should flip: whatever gap remains to TLS is not explained by
the primary-detection-statistic family (box vs. shape), at least not at this sample size. No
change to `docs/ENDPOINT.md`'s quarantine is warranted by this result. If a real TLS-competitive
gap is later confirmed at full scale, the next place to look is elsewhere in the pipeline --
period/duration grid resolution, limb-darkening-aware depth modeling, or per-event veto logic --
not the shape-vs-box axis this experiment isolated.

This is a first, cost-bounded pass (n=20, 1 injection seed) — see Caveats. It is strong enough to
not act on the original premise, but not a promotion-grade measurement in its own right.

## Caveats

- Sample sizes here (5-20 VALIDATION stars, 1 injection seed) are well below the project's full
  battery (46 stars x 8 seeds for stage3, 46 stars for reliability-check) -- this is a first,
  cost-bounded pass at the specific question ("does shape-GOF help recall at matched FAR"), not a
  promotion-grade or preregistered measurement. Do not treat any single-star-level recall number
  (e.g. exactly 1/3) as precise; treat the DIRECTION of the comparison as the finding.
- TLS reference numbers come from a smaller (n=5/n=3) sub-sample than Box-GOF/Trapezoid-GOF's
  n=20 pass, for cost reasons (see Methodology). It is reported as context/anchor for where a
  real, published TLS-grade search lands, not as an apples-to-apples N with the other three.
- `matched_fpr_threshold`'s "higher" quantile interpolation on small n (15-60 control scores)
  produces coarse, discrete FAR values (multiples of 1/n) -- another reason not to over-read any
  single FAR digit here.
- This experiment does not touch, and its results do not modify, `docs/ENDPOINT.md`, the system
  prompt, `llm/directions.py`, the evolutionary loop, the archive, or `evolve.db`.
