#!/usr/bin/env bash
# Sibling entrypoint to run_evolve_job.sh, invoked via RUN_MODE=quality-gap-check (see that
# script's dispatch block, which `exec`s this script). Runs `meridia quality-gap-check` (PR #110)
# INSIDE the real Railway container, against the real dataset and cache assets, and persists the
# result to the SAME evolve.db every real evolve run reads.
#
# Why this mode exists at all. PR #110's diagnostic (src/meridia/data/quality_gaps.py) measures
# whether this pipeline's REAL cadence-exclusion behavior (quality_raw != 0 -- stricter than
# lightkurve's advertised "default" bitmask, see that module's docstring) drops cadences that
# overlap an injected transit's window, for stars in this project's few-transit regime. Before
# this script existed, `meridia quality-gap-check` (and scripts/quality_gap_check.py) had no
# RUN_MODE dispatch and no documented Railway invocation path -- same gap PR #109 closed for
# tls-correlation-check, closed here for this diagnostic.
#
# Safety properties:
#   * ZERO LLM calls -- Anthropic spend is exactly $0.00, and ANTHROPIC_API_KEY is not required.
#   * UNLIKE run_benchmark_job.sh, this DOES write to STATE_RELEASE_TAG -- deliberately. The
#     computed quality_gap_checks rows are meant to persist in evolve.db and be reused/extended by
#     future invocations (the table has no dedup guard -- re-running appends fresh rows, it does
#     not need a cache-hit short-circuit the way tls-correlation-check's baseline/reference rows
#     do, since this diagnostic is comparatively cheap: no detector execution, pure geometry +
#     FITS re-reads against an already-warm cache).
#   * Assumes the star cache is already warm (prewarm runs as step 3 below, same as
#     run_tls_correlation_job.sh) -- quality_gap_check.py itself never downloads, a cache miss for
#     a star is skipped with a logged warning, not an abort (see quality_gaps.py's own docstring).
# As with every other mode, resetting RUN_MODE back to "noop" afterwards is a manual runbook
# step unless RAILWAY_TOKEN is provisioned (see docs/RAILWAY_JOBS.md's self-clearing section).
set -uo pipefail

CACHE_DIR="${CACHE_DIR:-.cache/meridia}"
DATASET_MANIFEST="${DATASET_MANIFEST:?DATASET_MANIFEST env var is required (path under CACHE_DIR)}"
STATE_REPO="${STATE_REPO:?STATE_REPO env var is required (owner/repo)}"
STATE_RELEASE_TAG="${STATE_RELEASE_TAG:-evolve-state}"
STATE_ASSET="${STATE_ASSET:-evolve-state.tar.gz}"
QUALITY_GAP_SEED="${QUALITY_GAP_SEED:-42}"
QUALITY_GAP_OVERLAP_THRESHOLD="${QUALITY_GAP_OVERLAP_THRESHOLD:-}"
# Read-only slots, same defaults and never-uploaded property as in run_evolve_job.sh.
STAR_CACHE_RELEASE_TAG="${STAR_CACHE_RELEASE_TAG:-star-cache}"
STAR_CACHE_ASSET="${STAR_CACHE_ASSET:-}"

# shellcheck source=scripts/lib_read_only_assets.sh
. "$(dirname "$0")/lib_read_only_assets.sh"

echo "[run_quality_gap_check_job] starting: manifest=${DATASET_MANIFEST} seed=${QUALITY_GAP_SEED} overlap_threshold=${QUALITY_GAP_OVERLAP_THRESHOLD:-default}"

# --- 1. Fail fast on missing auth (GH_TOKEN only -- zero LLM calls, so no ANTHROPIC_API_KEY) ----
require_gh_auth "run_quality_gap_check_job" || exit 1

# --- 2. Download prior state (read-write slot -- this mode uploads back to it, see header) ------
mkdir -p "${CACHE_DIR}"
if ! download_and_extract_state "${STATE_RELEASE_TAG}" "${STATE_ASSET}" "${CACHE_DIR}" "run_quality_gap_check_job"; then
    if grep -qi "release not found\|no release found\|404\|no assets match" /tmp/gh_download.log; then
        echo "[run_quality_gap_check_job] no prior state release found -- starting cold"
    else
        echo "[run_quality_gap_check_job] gh release download failed unexpectedly:" >&2
        cat /tmp/gh_download.log >&2
        exit 1
    fi
fi

if [ ! -f "${CACHE_DIR}/${DATASET_MANIFEST}" ]; then
    echo "[run_quality_gap_check_job] ${CACHE_DIR}/${DATASET_MANIFEST} not present in the extracted state -- cannot proceed" >&2
    exit 1
fi

# --- 3. Star cache: optional prebuilt FITS asset, then prewarm (dev+validation only -- same -------
# convention run_tls_correlation_job.sh established; this diagnostic never needs HOLDOUT) ---------
download_star_cache_asset || true
echo "[run_quality_gap_check_job] pre-warming star cache (dev+validation splits only)"
python scripts/prewarm_star_cache.py "${CACHE_DIR}/${DATASET_MANIFEST}" "${CACHE_DIR}" --splits dev,validation
PREWARM_EXIT_CODE=$?
if [ "${PREWARM_EXIT_CODE}" -ne 0 ]; then
    echo "[run_quality_gap_check_job] prewarm failed (exit ${PREWARM_EXIT_CODE}) -- aborting rather than measuring against an incomplete cache" >&2
    exit "${PREWARM_EXIT_CODE}"
fi

# --- 4. Run the diagnostic itself ----------------------------------------------------------------
THRESHOLD_FLAG=""
if [ -n "${QUALITY_GAP_OVERLAP_THRESHOLD}" ]; then
    THRESHOLD_FLAG="--overlap-threshold ${QUALITY_GAP_OVERLAP_THRESHOLD}"
fi

meridia quality-gap-check \
    --dataset-manifest "${CACHE_DIR}/${DATASET_MANIFEST}" \
    --cache-dir "${CACHE_DIR}" \
    --seed "${QUALITY_GAP_SEED}" \
    ${THRESHOLD_FLAG}
CHECK_EXIT_CODE=$?

# --- 5. Upload state back -- see header for why this mode, unlike benchmark, writes to -----------
# STATE_RELEASE_TAG: persists the new quality_gap_checks rows for analyze-run/future sweeps.
if [ -n "${SEED_ASSET:-}" ] && [ "${STATE_ASSET}" = "${SEED_ASSET}" ]; then
    echo "[run_quality_gap_check_job] FATAL: refusing to upload -- STATE_ASSET equals SEED_ASSET ('${STATE_ASSET}')." >&2
    exit 1
fi
echo "[run_quality_gap_check_job] uploading state to ${STATE_RELEASE_TAG}/${STATE_ASSET} (persists the new quality_gap_checks rows)"
tar -czf "/tmp/${STATE_ASSET}" -C "${CACHE_DIR}" experiments datasets 2>/dev/null
if ! gh release upload "${STATE_RELEASE_TAG}" "/tmp/${STATE_ASSET}" -R "${STATE_REPO}" --clobber; then
    echo "[run_quality_gap_check_job] state upload FAILED -- the computed rows may be lost, next run will recompute" >&2
    CHECK_EXIT_CODE=1
fi

# No RUN_MODE reset here -- manual, see docs/RAILWAY_JOBS.md.
exit "${CHECK_EXIT_CODE}"
