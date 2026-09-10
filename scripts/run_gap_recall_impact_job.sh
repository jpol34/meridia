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
#   * ZERO LLM calls, ZERO fresh compute expected -- this mode NEVER triggers a fresh funnel/
#     benchmark pass (see gap_recall_impact_command's own docstring: fails with a clear message
#     on a cache miss rather than silently recomputing). It only reads baseline_cache/
#     reference_cache/quality_gap_checks rows already computed by earlier tls-correlation-check/
#     quality-gap-check runs sharing the same (manifest, seed, funnel-config) scope. Expect this
#     job to run in seconds to low minutes, not the ~0.5-2h the two prior diagnostics took --
#     no star-cache prewarm step even runs here, since this never touches light-curve data
#     directly.
#   * DOES write back to STATE_RELEASE_TAG -- deliberately, same reasoning as its two siblings:
#     persists the new gap_recall_impact_checks rows for analyze-run/future reference.
#   * If baseline_cache/reference_cache/quality_gap_checks are NOT already populated for the
#     configured (manifest, seed, funnel-config) scope, this job FAILS FAST with the CLI's own
#     clear error message rather than doing anything expensive -- run tls-correlation-check and/or
#     quality-gap-check first against the same scope if that happens.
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

# --- 3. Run the diagnostic itself, once per configured detector ---------------------------------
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
        --seed "${GAP_RECALL_SEED}" \
        --funnel-config "${FUNNEL_CONFIG}" \
        --detector "${DETECTOR}" \
        --q "${GAP_RECALL_Q}" \
        ${MIN_FRACTION_FLAG}
    DETECTOR_EXIT_CODE=$?
    if [ "${DETECTOR_EXIT_CODE}" -ne 0 ]; then
        echo "[run_gap_recall_impact_job] detector=${DETECTOR} failed (exit ${DETECTOR_EXIT_CODE}) -- likely a cache miss (run tls-correlation-check/quality-gap-check first for this scope); continuing with remaining detectors" >&2
        OVERALL_EXIT_CODE=1
    fi
done

# --- 4. Upload state back -- see header for why this mode, unlike benchmark, writes to -----------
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
