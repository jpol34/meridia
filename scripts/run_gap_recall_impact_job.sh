#!/usr/bin/env bash
# Sibling entrypoint to run_evolve_job.sh, invoked via RUN_MODE=gap-recall-impact (see that
# script's dispatch block, which `exec`s this script). Runs `meridia gap-recall-impact` (PR #112)
# INSIDE the real Railway container, against already-cached rows, and persists the result to the
# SAME evolve.db every real evolve run reads.
#
# Why this mode exists at all. PR #112's diagnostic (src/meridia/evolution/gap_recall_impact.py)
# measures how much BLS/TLS-reference recall would shift if injected-transit items whose
# ground-truth transit window overlaps a quality-mask data gap (PR #110) were excluded/down-
# weighted from scoring -- the go/no-go input for whether a real scoring-path fix is worth
# building. Same gap PR #109/#111 closed for its two siblings: no RUN_MODE dispatch existed.
#
# Safety properties:
#   * ZERO LLM calls. NOT zero fresh compute anymore, as of the PR #110/#112 redesign (2026-09):
#     `gap_recall_impact_command` still never triggers a fresh funnel/benchmark pass (fails with a
#     clear message on a cache miss rather than silently recomputing baseline/reference rows), but
#     it DOES now need real light-curve data -- one FITS-read + one `clean_light_curve` pass per
#     UNIQUE star in scope (not per row) -- to compute each row's transit-gap overlap fresh, from
#     that row's own real per-item seed. See `evolution/gap_recall_impact.py`'s module docstring
#     for the root cause this redesign fixes. Expect ~2-16 minutes for 46-119 stars PER DETECTOR
#     (see GAP_RECALL_DETECTORS below -- found by /code-review: this per-star work is NOT shared
#     across detectors, each `meridia gap-recall-impact` invocation independently reloads/re-cleans
#     every star, so the default two-detector run costs ~2x a single pass, roughly ~4-32 minutes),
#     not the ~0.5-2h the two prior diagnostics took, but NOT the old "seconds, zero star-cache
#     prewarm" claim either -- step 3 below prewarms the star cache, same as its siblings, because
#     without it this job would need network access mid-analysis on a cold cache.
#   * DOES write back to STATE_RELEASE_TAG -- deliberately, same reasoning as its two siblings:
#     persists the new gap_recall_impact_checks rows for analyze-run/future reference.
#   * If baseline_cache/reference_cache are NOT already populated for the configured (manifest,
#     seed, funnel-config) scope, this job FAILS FAST with the CLI's own clear error message
#     rather than doing anything expensive -- run tls-correlation-check first against the same
#     scope if that happens.
# As with every other mode, resetting RUN_MODE back to "noop" afterwards is a manual runbook
# step unless RAILWAY_TOKEN is provisioned (see docs/RAILWAY_JOBS.md's self-clearing section).
set -uo pipefail

CACHE_DIR="${CACHE_DIR:-.cache/meridia}"
DATASET_MANIFEST="${DATASET_MANIFEST:?DATASET_MANIFEST env var is required (path under CACHE_DIR)}"
STATE_REPO="${STATE_REPO:?STATE_REPO env var is required (owner/repo)}"
STATE_RELEASE_TAG="${STATE_RELEASE_TAG:-evolve-state}"
STATE_ASSET="${STATE_ASSET:-evolve-state.tar.gz}"
FUNNEL_CONFIG="${FUNNEL_CONFIG:-configs/funnel.yaml}"
GAP_RECALL_SEED="${GAP_RECALL_SEED:-42}"
GAP_RECALL_DETECTORS="${GAP_RECALL_DETECTORS:-baseline tls}"
GAP_RECALL_MIN_FRACTION="${GAP_RECALL_MIN_FRACTION:-}"
GAP_RECALL_Q="${GAP_RECALL_Q:-0.10}"
# Read-only slots, same defaults and never-uploaded property as in run_evolve_job.sh -- needed
# now that this mode reads real light-curve data (see header).
STAR_CACHE_RELEASE_TAG="${STAR_CACHE_RELEASE_TAG:-star-cache}"
STAR_CACHE_ASSET="${STAR_CACHE_ASSET:-}"

# shellcheck source=scripts/lib_read_only_assets.sh
. "$(dirname "$0")/lib_read_only_assets.sh"

echo "[run_gap_recall_impact_job] starting: manifest=${DATASET_MANIFEST} seed=${GAP_RECALL_SEED} funnel_config=${FUNNEL_CONFIG} detectors='${GAP_RECALL_DETECTORS}'"

# --- 1. Fail fast on missing auth (GH_TOKEN only -- zero LLM calls, so no ANTHROPIC_API_KEY) ----
require_gh_auth "run_gap_recall_impact_job" || exit 1

# --- 2. Download prior state (read-write slot -- this mode uploads back to it, see header) ------
mkdir -p "${CACHE_DIR}"
if ! download_and_extract_state "${STATE_RELEASE_TAG}" "${STATE_ASSET}" "${CACHE_DIR}" "run_gap_recall_impact_job"; then
    echo "[run_gap_recall_impact_job] no prior state found -- this mode reads only already-cached" \
         "rows, nothing to compute from a cold start; aborting" >&2
    cat /tmp/gh_download.log >&2
    exit 1
fi

if [ ! -f "${CACHE_DIR}/${DATASET_MANIFEST}" ]; then
    echo "[run_gap_recall_impact_job] ${CACHE_DIR}/${DATASET_MANIFEST} not present in the extracted state -- cannot proceed" >&2
    exit 1
fi

# --- 3. Star cache: optional prebuilt FITS asset, then prewarm (dev+validation only -- same -------
# convention run_tls_correlation_job.sh/run_quality_gap_check_job.sh established). Required now:
# `build_coverage_lookup_for_rows` reads real light-curve data (raw FITS + cleaned arrays) per star to
# compute transit-gap overlap fresh -- see header for why this changed. ------------------------
download_star_cache_asset || true
echo "[run_gap_recall_impact_job] pre-warming star cache (dev+validation splits only)"
python scripts/prewarm_star_cache.py "${CACHE_DIR}/${DATASET_MANIFEST}" "${CACHE_DIR}" --splits dev,validation
PREWARM_EXIT_CODE=$?
if [ "${PREWARM_EXIT_CODE}" -ne 0 ]; then
    echo "[run_gap_recall_impact_job] prewarm failed (exit ${PREWARM_EXIT_CODE}) -- aborting rather than measuring against an incomplete cache" >&2
    exit "${PREWARM_EXIT_CODE}"
fi

# --- 4. Run the diagnostic itself, once per configured detector ---------------------------------
MIN_FRACTION_FLAG=""
if [ -n "${GAP_RECALL_MIN_FRACTION}" ]; then
    MIN_FRACTION_FLAG="--min-fraction-to-exclude ${GAP_RECALL_MIN_FRACTION}"
fi

OVERALL_EXIT_CODE=0
for DETECTOR in ${GAP_RECALL_DETECTORS}; do
    echo "[run_gap_recall_impact_job] ==== detector=${DETECTOR} ===="
    meridia gap-recall-impact \
        --dataset-manifest "${CACHE_DIR}/${DATASET_MANIFEST}" \
        --cache-dir "${CACHE_DIR}" \
        --base-seed "${GAP_RECALL_SEED}" \
        --funnel-config "${FUNNEL_CONFIG}" \
        --detector "${DETECTOR}" \
        --q "${GAP_RECALL_Q}" \
        ${MIN_FRACTION_FLAG}
    DETECTOR_EXIT_CODE=$?
    if [ "${DETECTOR_EXIT_CODE}" -ne 0 ]; then
        echo "[run_gap_recall_impact_job] detector=${DETECTOR} failed (exit ${DETECTOR_EXIT_CODE}) -- likely a cache miss (run tls-correlation-check first for this scope); continuing with remaining detectors" >&2
        OVERALL_EXIT_CODE=1
    fi
done

# --- 5. Upload state back -- see header for why this mode, unlike benchmark, writes to -----------
# STATE_RELEASE_TAG: persists the new gap_recall_impact_checks rows.
if [ -n "${SEED_ASSET:-}" ] && [ "${STATE_ASSET}" = "${SEED_ASSET}" ]; then
    echo "[run_gap_recall_impact_job] FATAL: refusing to upload -- STATE_ASSET equals SEED_ASSET ('${STATE_ASSET}')." >&2
    exit 1
fi
echo "[run_gap_recall_impact_job] uploading state to ${STATE_RELEASE_TAG}/${STATE_ASSET} (persists the new gap_recall_impact_checks rows)"
tar -czf "/tmp/${STATE_ASSET}" -C "${CACHE_DIR}" experiments datasets 2>/dev/null
if ! gh release upload "${STATE_RELEASE_TAG}" "/tmp/${STATE_ASSET}" -R "${STATE_REPO}" --clobber; then
    echo "[run_gap_recall_impact_job] state upload FAILED -- the computed rows may be lost, next run will recompute" >&2
    OVERALL_EXIT_CODE=1
fi

# No RUN_MODE reset here -- manual, see docs/RAILWAY_JOBS.md.
exit "${OVERALL_EXIT_CODE}"
