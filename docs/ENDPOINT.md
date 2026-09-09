# Preregistered Endpoint: "Does the evolved detector rival TLS?"

This document is the preregistration for Meridia's single confirmatory analysis. It is
written BEFORE the final evolution campaign and must not be edited after the holdout run begins
(any amendment before that point must be recorded in the Amendments section with a date and
reason). Everything computed mid-run on the validation split is a SELECTION metric — used to
steer search — and is never reported as a result. The claim below is the only result.

**This is the current version, in effect since the 2026-09-09 amendment** (see Amendments below,
and the original pre-amendment text preserved verbatim in "Superseded text" at the end of this
document — the document's own rule requires an amendment, not a silent rewrite, and the original
claim/procedure/decision-rule text is kept intact there rather than deleted).

## Claim under test

On the 31-star HOLDOUT split (never used by any selection decision; unreachable from
`run_funnel` by construction), the final evolved detector's recall at matched false-positive
rate rivals or beats **Transit Least Squares'** (the real `transitleastsquares` package, Hippke
& Heller 2019, wrapped by `detectors/reference/tls_reference.py`).

TLS, not BLS, is the primary comparator because the project's actual objective is finding a real,
previously unknown planet in real TESS data. Real TESS search pipelines already use TLS-grade
methods; "beats BLS" alone would not support a claim that the evolved detector found something a
real search would have missed. BLS is retained as disclosed secondary context (see below).

## Procedure

1. **Entrant selection (preregistered rule, applied at campaign end):** the entrant is the
   highest-F(q) *active archive representative* in the campaign's scope — whether or not it was
   ever Tier-2 promoted — excluding `reference` entries (the TLS reference detector and any
   other quarantined control). If the best active cluster is still the BLS baseline's, the
   endpoint run is skipped and the outcome reported as "no candidate to evaluate" (a negative
   result — the search produced nothing to compare).
2. **Evaluation battery:** entrant and `TLSReferenceDetector` are evaluated on identical items —
   31 holdout stars × {easy, moderate, weak} × K=8 injection seeds, plus 16 control
   realizations per star (realization 0 = the real unscrambled curve; 1–15 = 1-day
   block-scrambled variants, `evaluation/controls.py`). Both detectors search the same
   0.5–15 day period range. An explicit item-parity check
   (`evaluation/holdout.py::_assert_item_parity`) raises loudly if either side silently drops a
   star (e.g. a TLS no-fit on one star) rather than let the comparison run over mismatched items.
3. **Thresholding:** each detector is thresholded at the (1−q) quantile ("higher"
   interpolation) of its OWN holdout control-score distribution, q = 0.05. q = 0.01 is
   explicitly out of reach at this dataset size and is not claimed.
4. **Statistic:** ΔF = F_entrant(q) − F_TLS(q), where F = mean of thresholded weak and moderate
   recall (`evolution/fitness.py`).
5. **Inference:** paired star-level bootstrap (`statistics.py::paired_bootstrap_delta`;
   resample the 31 tic_ids with replacement, τ_q recomputed inside each resample, B = 4000,
   seeded), 95% percentile CI on ΔF.

## Decision rule

- **"Beats TLS"** iff the 95% CI on ΔF excludes 0 from above (lower bound > 0).
- **"Rivals TLS"** (non-inferiority) iff the 95% CI excludes 0 from below (upper bound ≥ 0 and
  lower bound > −δ with δ = 0, i.e. the CI does not lie entirely below 0).
- Anything else is reported as "did not rival TLS."

The run happens once. The result is reported whatever it is.

## Secondary, disclosed context: entrant vs BLS

The entrant-vs-`BLSDetector` comparison is computed on the same items, with the same statistic
and the same inference (`evaluate-holdout --include-secondary-bls`, on by default), and reported
alongside the primary result. It is NOT a second primary claim: it does not gate the decision
rule above and cannot change it. It is reported because BLS is the conventional textbook
baseline this project's search was steered against (BLS still seeds the archive at generation 0),
and a reader is entitled to both numbers.

## Disclosed limitations

- **Scrambled controls alter noise structure** relative to real curves (long-timescale
  correlations are broken at block boundaries); realization 0 keeps one genuine curve per star,
  and the same protocol is applied identically to every detector, so the comparison is fair
  even where the absolute FPR calibration is approximate.
- **Star-limited control sample:** 31 stars bound the effective information in the threshold
  regardless of realization count; τ_q uncertainty is propagated by recomputing it per
  bootstrap resample.
- **Selection pressure is BLS-relative; the endpoint is TLS-relative.** Search-time gates
  (stage-2 champion threshold, archive baseline seeding) compare candidates to BLS. The
  confirmatory comparison is against a strictly stronger detector. This makes the endpoint
  harder than the search's own gate, never easier — it cannot inflate the result — but it does
  mean the search was never explicitly optimized against the comparator it is finally judged by.
- **TLS is run outside its recommended regime at the long-period end.** `n_transits_min=1`
  (TLS's default is 2) so that TLS searches the same 0.5–15 day range as the entrant on a
  ~27-day sector; TLS's SDE is weakest for one-transit periods. Disclosed as a property of the
  comparator: capping TLS at ~13.5 days instead would have handed it an unfair advantage by
  never charging it for periods it structurally cannot see.
- **TLS's duration grid differs from BLS's/the entrant's.** TLS derives its trial-duration grid
  from stellar-radius/mass assumptions (`R_STAR_MIN/MAX`, `M_STAR_MIN/MAX`), not from BLS's fixed
  0.05–0.3 day grid. Both search a physically reasonable duration range for the periods in play,
  but the two grids are not identical — a second, smaller search-space asymmetry disclosed here
  rather than left implicit.
- **The TLS reference detector is quarantined.** It is inserted into the archive with
  `reference` status, is never sampled as a parent, and neither its wrapper source nor its
  method ever appears in a prompt. The quarantine's justification is unchanged by the reference
  now being a real, published, freely-available package rather than a hand-rolled
  approximation: TLS's method is not a trade secret, but *a discovery claim would be invalid if
  the known answer had been fed to the LLM.* What is being protected is the independence of the
  search, not the secrecy of the algorithm. Because the reference is now the real published
  method, the quarantine is if anything stricter: the excluded vocabulary covers the actual
  TLS technique (limb-darkened analytic transit template, χ²-over-template significance, the
  SDE statistic, and its authors), enforced by a tripwire test
  (`tests/test_llm_prompts.py::test_prompt_scaffolding_never_names_tls`) that scans every static
  prompt string this codebase can produce and fails the build if any of it reappears. One
  narrowing of the quarantine's own defense-in-depth: the real `transitleastsquares` package is
  now installed in the deployed image (needed for the trusted, non-sandboxed reference path), so
  a hypothetical sandbox-validation bypass would no longer fail with a clean `ImportError` the
  way it would have against the hand-rolled-only image. `sandbox/validate.py`'s
  `THIRD_PARTY_ALLOWED` allowlist still excludes it by name, and the static-validation layer
  (which blocks `import`/`__import__`/`importlib` outright for anything not allowlisted) is
  unaffected — this is a defense-in-depth note, not a new hole.
- **Sequential validation reuse during search** (the same validation stars steer every
  generation) is why no mid-run number is a result. Only this endpoint is.

## Amendments

- **[2026-09-09] Primary comparator changed from BLS to real TLS; BLS demoted to disclosed
  secondary context.** Everything above this line was rewritten accordingly (title, claim,
  procedure steps 1/2/4, decision rule, limitations); the original pre-amendment text is
  preserved verbatim below under "Superseded text (pre-2026-09-09)", per this document's own
  amendment-with-date rule rather than silently deleted. Recorded before the holdout run begins
  — `evaluate-holdout` has never been executed for real (gated behind `--allow-holdout`; see
  RESEARCH_LOG.md) — so the preregistration is still open to amendment.

  Reasoning: the project's actual objective is finding a real, previously undiscovered planet
  in real TESS data (`docs/ROADMAP.md`, North star). Real TESS search pipelines already use
  TLS-grade methods, so "beats BLS" does not support a claim that the evolved detector found
  something a real search would not have. The 2026-08-24 amendment below already conceded the
  substance of this — it names TLS "the field's actual modern baseline" — and then made it
  secondary; that is the wrong way round, and this amendment supersedes it.

  Three consequences: (a) the comparator is the real `transitleastsquares` package, not the
  hand-written approximation — the approximation was built to fit a per-candidate time budget
  that a once-only reference pass does not have, and it already had one real thresholding bug
  found during validation, which is not a foundation for a one-shot irreversible claim;
  (b) the entrant-vs-TLS-like secondary comparison introduced on 2026-08-24 is **removed**, as
  the real package strictly supersedes it (`detectors/reference/tls_like.py` is retained for
  provenance of prior reference benchmarks and as a fast local control, not as an endpoint arm);
  (c) BLS is retained as the secondary disclosed comparison, structurally mirroring how TLS-like
  was treated before this amendment.

  Also corrected in this amendment: the validation-split star count referenced elsewhere in this
  document's prior drafts (27) was stale — the actual split is 73 dev / 46 validation / 31
  holdout (`README.md`; `evolution/loop.py`) — any cost estimate for the disclosed-secondary or
  reference-benchmark passes should use 46, not 27, validation stars.

- **[2026-09-07]** Added a static domain-science block to the (cached) system prompt
  (`docs/phase1_plan_draft.md` Section 1.5, `PromptingConfig.include_domain_science_block`,
  default off) covering SES-first single/multi-event detection, N-aware per-event vetoes, and
  segmented gap-aware detrending for the TESS single-sector regime. This does not weaken the
  quarantine above: the reference detector's actual technique remains fully excluded from all
  prompt content, and the tripwire test scans every static prompt string this codebase can
  produce for that vocabulary. Disclosed overlap: the new block's N>=2 "leave-strongest-out"
  depth-consistency veto and N>=3 "single-event-domination" pre-filter share the same underlying
  idea as `tls_like.py` v0.2.0's own per-event score — a "max-event-excluded" delta-chi-squared
  computation that drops the single strongest contributing orbit event before scoring
  (`tls_like.py:53`, `:187-192`). This is (a) not TLS's actual delta over BLS (the limb-darkened
  transit template fitted by chi-squared, which stays excluded entirely), (b) sourced from public
  literature — Robnik et al. (2026), arXiv:2601.07465, MNRAS — not from reading the reference
  detector's source, and (c) recorded here per this document's quarantine-transparency
  convention rather than left as an unstated "TLS excluded" claim.
- **[2026-08-24]** Added entrant-vs-TLS-like as disclosed secondary context in the final holdout
  report (`evaluate-holdout --include-secondary-tls-like`, then the default). **Superseded by
  the 2026-09-09 amendment above**, which makes real TLS the primary comparator and removes the
  TLS-like arm; retained here as the historical record. Its original rationale — "TLS is the
  field's actual modern baseline (literature review, `docs/ROADMAP.md` Finding 3)" — is exactly
  the reasoning the 2026-09-09 amendment carries to its conclusion.

---

## Superseded text (pre-2026-09-09)

Kept verbatim for the historical record, per this document's own amendment rule. Do not treat
anything below this line as current — the sections above supersede it entirely.

> # Preregistered Endpoint: "Does the evolved detector rival BLS?"
>
> ## Claim under test
>
> On the 31-star HOLDOUT split (never used by any selection decision; unreachable from
> `run_funnel` by construction), the final evolved detector's recall at matched false-positive
> rate rivals or beats the BLS baseline's.
>
> ## Procedure
>
> 1. **Entrant selection (preregistered rule, applied at campaign end):** the entrant is the
>    highest-F(q) *active archive representative* in the campaign's scope — whether or not it was
>    ever Tier-2 promoted — excluding `reference` entries (e.g. the hand-written TLS-like
>    control). If the best active cluster is still the BLS baseline's, the endpoint run is
>    skipped and the outcome reported as "no candidate to evaluate" (a negative result, not a
>    comparison of BLS with itself).
> 2. **Evaluation battery:** entrant and `BLSDetector` are evaluated on identical items —
>    31 holdout stars × {easy, moderate, weak} × K=8 injection seeds, plus 16 control
>    realizations per star (realization 0 = the real unscrambled curve; 1–15 = 1-day
>    block-scrambled variants, `evaluation/controls.py`).
> 3. **Thresholding:** each detector is thresholded at the (1−q) quantile ("higher"
>    interpolation) of its OWN holdout control-score distribution, q = 0.05. q = 0.01 is
>    explicitly out of reach at this dataset size and is not claimed.
> 4. **Statistic:** ΔF = F_entrant(q) − F_BLS(q), where F = mean of thresholded weak and moderate
>    recall (`evolution/fitness.py`).
> 5. **Inference:** paired star-level bootstrap (`statistics.py::paired_bootstrap_delta`;
>    resample the 31 tic_ids with replacement, τ_q recomputed inside each resample, B = 4000,
>    seeded), 95% percentile CI on ΔF.
>
> ## Decision rule
>
> - **"Beats BLS"** iff the 95% CI on ΔF excludes 0 from above (lower bound > 0).
> - **"Rivals BLS"** (non-inferiority) iff the 95% CI excludes 0 from below (upper bound ≥ 0 and
>   lower bound > −δ with δ = 0, i.e. the CI does not lie entirely below 0).
> - Anything else is reported as "did not rival BLS."
>
> The run happens once. The result is reported whatever it is.
>
> ## Disclosed limitations
>
> - **Scrambled controls alter noise structure** relative to real curves (long-timescale
>   correlations are broken at block boundaries); realization 0 keeps one genuine curve per star,
>   and the same protocol is applied identically to both detectors, so the comparison is fair
>   even where the absolute FPR calibration is approximate.
> - **Star-limited control sample:** 31 stars bound the effective information in the threshold
>   regardless of realization count; τ_q uncertainty is propagated by recomputing it per
>   bootstrap resample.
> - **The TLS-like reference detector is quarantined:** it is inserted into the archive with
>   `reference` status, is never sampled as a parent, and its code never appears in a prompt —
>   a discovery claim would be invalid if the known answer had been fed to the LLM. (Interpretation
>   rule for the control itself: TLS-like beating BLS under F(q) validates the measurement
>   pipeline; TLS-like failing indicts the hand-rolled reference, not the metric — the synthetic
>   detector ladder in tests/test_fitness.py is the metric's falsifier.)
> - **Sequential validation reuse during search** (the same 27 validation stars steer every
>   generation) is why no mid-run number is a result. Only this endpoint is.
