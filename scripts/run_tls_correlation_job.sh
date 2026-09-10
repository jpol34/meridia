#!/usr/bin/env bash
# Sibling entrypoint to run_evolve_job.sh, invoked via RUN_MODE=tls-correlation-check (see that
# script's dispatch block, which `exec`s this script). Runs `meridia tls-correlation-check`
# (docs/ROADMAP.md Phase A, PR #108) INSIDE the real Railway container, against the real dataset
# and cache assets, and persists the result to the SAME evolve.db every real evolve run reads.
#
# Why this mode exists at all. Phase A's diagnostic (src/meridia/evolution/tls_correlation.py)
# measures whether BLS's search-time selection pressure actually correlates with what the
# project's one-shot TLS-relative endpoint claim (docs/ENDPOINT.md) judges the final detector
# against -- there was previously no way to trigger it remotely at all. Before this script
# existed, `meridia tls-correlation-check` (and its siblings `benchmark-reference`/
# `evaluate-holdout`) had no RUN_MODE wiring and no documented Railway invocation path.
#
# Safety properties:
#   * ZERO LLM calls -- Anthropic spend is exactly $0.00, and ANTHROPIC_API_KEY is not required.
#     Cost here is Railway compute time only (~0.5-1.9h one-time per scope, see
#     tls_reference.py's module docstring and docs/ROADMAP.md's Phase A entry for the measured
#     figures this estimate is based on).
#   * UNLIKE run_benchmark_job.sh, this DOES write to STATE_RELEASE_TAG -- deliberately. The
#     whole point of Phase A's architecture (mirrors ensure_baseline_rows exactly, see
#     tls_correlation.py's module docstring) is that the expensive TLS computation is a one-time,
#     scope-keyed cache row (`reference_cache`/`tls_correlation_checks`) meant to be reused by
#     every future run sharing the same scope -- not recomputed each time. Skipping the upload
#     here would silently defeat that and pay the ~0.5-1.9h cost again on the next invocation.
#   * Content-hash-keyed, not manually invalidated: re-running this mode against an unchanged
#     scope is a cheap cache hit (get_cached_baseline/get_cached_reference_rows both short-circuit
#     -- see ensure_tls_correlation_check), so a forgotten RUN_MODE left armed costs one redundant
#     no-op computation, not repeated spend. Pass FORCE_RECOMPUTE=1 to force a fresh computation
#     regardless of cache state.
# As with every other mode, resetting RUN_MODE back to "noop" afterwards is a manual runbook
# step unless RAILWAY_TOKEN is provisioned (see docs/RAILWAY_JOBS.md's self-clearing section).
set -uo pipefail

CACHE_DIR="${CACHE_DIR:-.cache/meridia}"
DATASET_MANIFEST="${DATASET_MANIFEST:?DATASET_MANIFEST env var is required (path under CACHE_DIR)}"
STATE_REPO="${STATE_REPO:?STATE_REPO env var is required (owner/repo)}"
STATE_RELEASE_TAG="${STATE_RELEASE_TAG:-evolve-state}"
STATE_ASSET="${STATE_ASSET:-evolve-state.tar.gz}"
FUNNEL_CONFIG="${FUNNEL_CONFIG:-configs/funnel.yaml}"
SELECTION_CONFIG="${SELECTION_CONFIG:-configs/selection.yaml}"
TLS_CORRELATION_SEED="${TLS_CORRELATION_SEED:-42}"
TLS_CORRELATION_WORKERS="${TLS_CORRELATION_WORKERS:-}"
FORCE_RECOMPUTE="${FORCE_RECOMPUTE:-0}"
# Read-only slots, same defaults and never-uploaded property as in run_evolve_job.sh.
STAR_CACHE_RELEASE_TAG="${STAR_CACHE_RELEASE_TAG:-star-cache}"
STAR_CACHE_ASSET="${STAR_CACHE_ASSET:-}"

# shellcheck source=scripts/lib_read_only_assets.sh
. "$(dirname "$0")/lib_read_only_assets.sh"

echo "[run_tls_correlation_job] starting: manifest=${DATASET_MANIFEST} seed=${TLS_CORRELATION_SEED} funnel_config=${FUNNEL_CONFIG} force_recompute=${FORCE_RECOMPUTE}"

# --- 1. Fail fast on missing auth (GH_TOKEN only -- zero LLM calls, so no ANTHROPIC_API_KEY) ----
require_gh_auth "run_tls_correlation_job" || exit 1

# --- 2. Download prior state (read-write slot -- this mode uploads back to it, see header) ------
mkdir -p "${CACHE_DIR}"
if ! download_and_extract_state "${STATE_RELEASE_TAG}" "${STATE_ASSET}" "${CACHE_DIR}" "run_tls_correlation_job"; then
    if grep -qi "release not found\|no release found\|404\|no assets match" /tmp/gh_download.log; then
        echo "[run_tls_correlation_job] no prior state release found -- starting cold" \
             "(BLS baseline and TLS reference rows will both be computed fresh)"
    else
        echo "[run_tls_correlation_job] gh release download failed unexpectedly:" >&2
        cat /tmp/gh_download.log >&2
        exit 1
    fi
fi

if [ ! -f "${CACHE_DIR}/${DATASET_MANIFEST}" ]; then
    echo "[run_tls_correlation_job] ${CACHE_DIR}/${DATASET_MANIFEST} not present in the extracted state -- cannot proceed" >&2
    exit 1
fi

# --- 3. Star cache: optional prebuilt FITS asset, then prewarm (dev+validation only -- this ------
# mode's universe is the validation split, per tls_correlation.py's docstring; never HOLDOUT) ----
download_star_cache_asset || true
echo "[run_tls_correlation_job] pre-warming star cache (dev+validation splits only)"
python scripts/prewarm_star_cache.py "${CACHE_DIR}/${DATASET_MANIFEST}" "${CACHE_DIR}" --splits dev,validation
PREWARM_EXIT_CODE=$?
if [ "${PREWARM_EXIT_CODE}" -ne 0 ]; then
    echo "[run_tls_correlation_job] prewarm failed (exit ${PREWARM_EXIT_CODE}) -- aborting rather than measuring against an incomplete cache" >&2
    exit "${PREWARM_EXIT_CODE}"
fi

echo "[run_tls_correlation_job] CPU inventory: os.cpu_count()=$(python -c 'import os; print(os.cpu_count())')"

# --- 4. Run the diagnostic itself ----------------------------------------------------------------
FORCE_FLAG=""
if [ "${FORCE_RECOMPUTE}" = "1" ]; then
    FORCE_FLAG="--force-recompute"
fi
WORKERS_FLAG=""
if [ -n "${TLS_CORRELATION_WORKERS}" ]; then
    WORKERS_FLAG="--workers ${TLS_CORRELATION_WORKERS}"
fi

meridia tls-correlation-check \
    --dataset-manifest "${CACHE_DIR}/${DATASET_MANIFEST}" \
    --cache-dir "${CACHE_DIR}" \
    --funnel-config "${FUNNEL_CONFIG}" \
    --selection-config "${SELECTION_CONFIG}" \
    --seed "${TLS_CORRELATION_SEED}" \
    ${WORKERS_FLAG} \
    ${FORCE_FLAG}
CHECK_EXIT_CODE=$?

# --- 5. Upload state back -- see header for why this mode, unlike benchmark, writes to -----------
# STATE_RELEASE_TAG: the whole point is caching the expensive TLS computation for reuse.
if [ -n "${SEED_ASSET:-}" ] && [ "${STATE_ASSET}" = "${SEED_ASSET}" ]; then
    echo "[run_tls_correlation_job] FATAL: refusing to upload -- STATE_ASSET equals SEED_ASSET ('${STATE_ASSET}')." >&2
    exit 1
fi
echo "[run_tls_correlation_job] uploading state to ${STATE_RELEASE_TAG}/${STATE_ASSET} (persists the new baseline_cache/reference_cache/tls_correlation_checks rows)"
tar -czf "/tmp/${STATE_ASSET}" -C "${CACHE_DIR}" experiments datasets 2>/dev/null
if ! gh release upload "${STATE_RELEASE_TAG}" "/tmp/${STATE_ASSET}" -R "${STATE_REPO}" --clobber; then
    echo "[run_tls_correlation_job] state upload FAILED -- the computed rows may be lost, next run will recompute" >&2
    CHECK_EXIT_CODE=1
fi

# No RUN_MODE reset here -- manual, see docs/RAILWAY_JOBS.md.
exit "${CHECK_EXIT_CODE}"
