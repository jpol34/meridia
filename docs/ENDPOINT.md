# Preregistered Endpoint: "Does the evolved detector rival BLS?"

This document is the preregistration for Meridia's single confirmatory analysis. It is
written BEFORE the final evolution campaign and must not be edited after the holdout run begins
(any amendment before that point must be recorded in the Amendments section with a date and
reason). Everything computed mid-run on the validation split is a SELECTION metric — used to
steer search — and is never reported as a result. The claim below is the only result.

## Claim under test

On the 31-star HOLDOUT split (never used by any selection decision; unreachable from
`run_funnel` by construction), the final evolved detector's recall at matched false-positive
rate rivals or beats the BLS baseline's.

## Procedure

1. **Entrant selection (preregistered rule, applied at campaign end):** the entrant is the
   highest-F(q) *active archive representative* in the campaign's scope — whether or not it was
   ever Tier-2 promoted — excluding `reference` entries (e.g. the hand-written TLS-like
   control). If the best active cluster is still the BLS baseline's, the endpoint run is
   skipped and the outcome reported as "no candidate to evaluate" (a negative result, not a
   comparison of BLS with itself).
2. **Evaluation battery:** entrant and `BLSDetector` are evaluated on identical items —
   31 holdout stars × {easy, moderate, weak} × K=8 injection seeds, plus 16 control
   realizations per star (realization 0 = the real unscrambled curve; 1–15 = 1-day
   block-scrambled variants, `evaluation/controls.py`).
3. **Thresholding:** each detector is thresholded at the (1−q) quantile ("higher"
   interpolation) of its OWN holdout control-score distribution, q = 0.05. q = 0.01 is
   explicitly out of reach at this dataset size and is not claimed.
4. **Statistic:** ΔF = F_entrant(q) − F_BLS(q), where F = mean of thresholded weak and moderate
   recall (`evolution/fitness.py`).
5. **Inference:** paired star-level bootstrap (`statistics.py::paired_bootstrap_delta`;
   resample the 31 tic_ids with replacement, τ_q recomputed inside each resample, B = 4000,
   seeded), 95% percentile CI on ΔF.

## Decision rule

- **"Beats BLS"** iff the 95% CI on ΔF excludes 0 from above (lower bound > 0).
- **"Rivals BLS"** (non-inferiority) iff the 95% CI excludes 0 from below (upper bound ≥ 0 and
  lower bound > −δ with δ = 0, i.e. the CI does not lie entirely below 0).
- Anything else is reported as "did not rival BLS."

The run happens once. The result is reported whatever it is.

## Disclosed limitations

- **Scrambled controls alter noise structure** relative to real curves (long-timescale
  correlations are broken at block boundaries); realization 0 keeps one genuine curve per star,
  and the same protocol is applied identically to both detectors, so the comparison is fair
  even where the absolute FPR calibration is approximate.
- **Star-limited control sample:** 31 stars bound the effective information in the threshold
  regardless of realization count; τ_q uncertainty is propagated by recomputing it per
  bootstrap resample.
- **The TLS-like reference detector is quarantined:** it is inserted into the archive with
  `reference` status, is never sampled as a parent, and its code never appears in a prompt —
  a discovery claim would be invalid if the known answer had been fed to the LLM. (Interpretation
  rule for the control itself: TLS-like beating BLS under F(q) validates the measurement
  pipeline; TLS-like failing indicts the hand-rolled reference, not the metric — the synthetic
  detector ladder in tests/test_fitness.py is the metric's falsifier.)
- **Sequential validation reuse during search** (the same 27 validation stars steer every
  generation) is why no mid-run number is a result. Only this endpoint is.

## Amendments

- **[2026-09-07]** Added a static domain-science block to the (cached) system prompt
  (`docs/phase1_plan_draft.md` Section 1.5, `PromptingConfig.include_domain_science_block`,
  default off) covering SES-first single/multi-event detection, N-aware per-event vetoes, and
  segmented gap-aware detrending for the TESS single-sector regime. This does not weaken the
  TLS-like quarantine above: `tls_like.py`'s actual technique -- a smoothed-trapezoid transit
  template refit scored by its chi-squared delta against a no-transit baseline -- remains fully
  excluded from all prompt content, and a tripwire test
  (`tests/test_llm_prompts.py::test_prompt_scaffolding_never_names_tls`) scans every static
  prompt string this codebase can produce for that vocabulary (`trapezoid`, `smoothstep`,
  `rounded shoulders`, "chi-squared"/"χ²" near "landscape"/"surface", `template (fit|refit|bank)`,
  `TLS`/"transit least squares", limb-darkening terms, and the reference detector's own cited
  authors) plus fails the build if any of it reappears. Disclosed overlap: the new block's
  N>=2 "leave-strongest-out" depth-consistency veto and N>=3 "single-event-domination" pre-filter
  share the same underlying idea as `tls_like.py` v0.2.0's own per-event score -- a
  "max-event-excluded" delta-chi-squared computation that drops the single strongest contributing
  orbit event before scoring (`tls_like.py:53`, `:187-192`). This is (a) not TLS's actual delta
  over BLS (the trapezoid-template-vs-flat-model chi-squared fit, which stays excluded
  entirely), (b) sourced from public literature -- Robnik et al. (2026), arXiv:2601.07465, MNRAS
  -- not from reading `tls_like.py`'s source, and (c) recorded here per this document's
  quarantine-transparency convention rather than left as an unstated "TLS excluded" claim.

- **[2026-08-24]** Added entrant-vs-TLS-like as disclosed secondary context in the final holdout
  report (`evaluate-holdout --include-secondary-tls-like`, now the default). This is NOT a second
  primary claim and does not gate or alter the decision rule above — the primary claim remains
  beats/rivals-BLS only. Rationale: TLS is the field's actual modern baseline (literature review,
  `docs/ROADMAP.md` Finding 3) — disclosing the entrant-vs-TLS-like number lets a domain-literate
  reader judge the result against the real state of the art without diluting the preregistered
  primary claim. Recorded before the holdout run begins, per this document's own amendment-timing
  rule.
