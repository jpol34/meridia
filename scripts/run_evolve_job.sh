#!/usr/bin/env bash
# Entrypoint for the `evolve-job` Railway service (Dockerfile.evolve). Naming convention:
# Dockerfile.<service>, railway.<service>.json, scripts/run_<service>.sh -- see Dockerfile.dashboard
# for the other deployable in this repo.
#
# Runs `evolve` to completion on Railway's rented CPU (RUN_MODE=evolve, the default gated mode
# below), using GitHub Releases (via `gh`) as the state-transport mechanism instead of a Railway
# Volume or a Postgres migration -- state is downloaded before the run and uploaded after (and
# periodically during, see step 7 below), so the container itself is fully disposable. All run
# parameters come from environment variables (Railway service variables), never image rebuilds.
# RUN_MODE=replay dispatches this same image/service to run_replay_job.sh instead -- a
# single-candidate `meridia replay-candidate` diagnostic, see that script's header.
#
# Deliberately NOT `set -e` around the evolve step: a budget-stop or a runtime error must still
# upload whatever state exists, not abort silently and lose the run.
set -uo pipefail

CACHE_DIR="${CACHE_DIR:-.cache/meridia}"
DATASET_MANIFEST="${DATASET_MANIFEST:?DATASET_MANIFEST env var is required (path under CACHE_DIR)}"
BUDGETS_CONFIG="${BUDGETS_CONFIG:-configs/budgets.railway.yaml}"
FUNNEL_CONFIG="${FUNNEL_CONFIG:-configs/funnel.yaml}"
SELECTION_CONFIG="${SELECTION_CONFIG:-configs/selection.yaml}"
PRICING_CONFIG="${PRICING_CONFIG:-configs/llm_pricing.yaml}"
EVOLVE_GENERATIONS="${EVOLVE_GENERATIONS:-3}"
EVOLVE_POPULATION="${EVOLVE_POPULATION:-8}"
EVOLVE_MODEL="${EVOLVE_MODEL:-claude-sonnet-5}"
EVOLVE_SEED="${EVOLVE_SEED:-42}"
EVOLVE_FRESH_START="${EVOLVE_FRESH_START:-0}"
# Process-pool size for the one-time BLS baseline pass (`evolve --workers`), NOT the funnel's own
# concurrency -- that stays under ${BUDGETS_CONFIG}'s max_concurrent_candidates /
# max_concurrent_evaluations_per_candidate and is untouched here. This is passed explicitly
# because `evolve`'s own default is `os.cpu_count()`, and inside a container that reports the
# HOST's core count rather than the plan's vCPU limit -- so leaving it implicit means the baseline
# pass sizes its pool for a machine this job does not actually have. Safe to vary: the baseline
# pass collects results in submission order and carries no wall-clock timeout, so its output is
# invariant to worker count (see baseline_benchmark.run_baseline_benchmark and
# loop._baseline_control_rows). Default matches the 32-vCPU plan; the startup "CPU inventory" log
# line prints os.cpu_count() alongside this value so a mismatch is visible in the deploy log.
EVOLVE_WORKERS="${EVOLVE_WORKERS:-32}"
EVOLVE_EXTRA_ARGS="${EVOLVE_EXTRA_ARGS:-}"
STATE_REPO="${STATE_REPO:?STATE_REPO env var is required (owner/repo)}"
STATE_RELEASE_TAG="${STATE_RELEASE_TAG:-evolve-state}"
STATE_ASSET="${STATE_ASSET:-evolve-state.tar.gz}"
SNAPSHOT_INTERVAL_SECONDS="${SNAPSHOT_INTERVAL_SECONDS:-600}"
SERVE_PORT="${SERVE_PORT:-8000}"
RUN_MODE="${RUN_MODE:-noop}"

echo "[run_evolve_job] starting: generations=${EVOLVE_GENERATIONS} population=${EVOLVE_POPULATION} model=${EVOLVE_MODEL} workers=${EVOLVE_WORKERS} run_mode=${RUN_MODE}"

# --- 0. Run gate: a deployment only runs evolve (or a replay) when explicitly armed -------------
# Every deployment of this job service runs this entrypoint, so without this gate, deploying a
# new image (e.g. to verify a merged PR builds cleanly) is indistinguishable from requesting a
# real run -- and running `evolve` costs real Anthropic API spend the moment its step starts.
# RUN_MODE defaults to "noop" (safe): the container boots, then exits 0 without touching auth,
# state, or the LLM. Three values: "noop" (default, safe boot-check), "evolve" (run the
# population evolve job below), "replay" (dispatch to scripts/run_replay_job.sh -- a
# single-candidate diagnostic via `meridia replay-candidate`, makes zero LLM calls). Set the
# variable as a service variable immediately before triggering deploy (and reset it back to
# "noop" after -- this reset is manual, not automatic; see scripts/run_replay_job.sh's own header
# for why a self-clearing gate was tried and rejected for the replay path).
if [ "${RUN_MODE}" = "replay" ]; then
    echo "[run_evolve_job] RUN_MODE='replay' -- dispatching to run_replay_job.sh"
    exec bash "$(dirname "$0")/run_replay_job.sh"
fi

if [ "${RUN_MODE}" != "evolve" ]; then
    echo "[run_evolve_job] RUN_MODE='${RUN_MODE}' (not 'evolve' or 'replay') -- this deployment only verifies the image boots; exiting without running evolve or spending any API budget. Set RUN_MODE=evolve to run a real evolve job, or RUN_MODE=replay for a single-candidate diagnostic."
    exit 0
fi

# --- 1. Fail fast on missing auth --------------------------------------------------------------
: "${ANTHROPIC_API_KEY:?ANTHROPIC_API_KEY env var is required}"
: "${GH_TOKEN:?GH_TOKEN env var is required}"
if ! gh auth status >/dev/null 2>&1; then
    echo "[run_evolve_job] gh auth status failed -- aborting before burning any compute" >&2
    exit 1
fi

# --- 2. Download prior state, if any ------------------------------------------------------------
mkdir -p "${CACHE_DIR}"
if gh release download "${STATE_RELEASE_TAG}" -R "${STATE_REPO}" -p "${STATE_ASSET}" -O "/tmp/${STATE_ASSET}" 2>/tmp/gh_download.log; then
    echo "[run_evolve_job] downloaded prior state (${STATE_RELEASE_TAG}/${STATE_ASSET}), extracting"
    tar -xzf "/tmp/${STATE_ASSET}" -C "${CACHE_DIR}"
    # Defensive: a downloaded DB should never carry a stale WAL/SHM (see pull_evolve_state.ps1's
    # matching precaution) -- if the uploader's checkpoint-before-tar step is ever skipped, a
    # stale WAL replayed against this DB is real corruption, not a theoretical risk.
    rm -f "${CACHE_DIR}/experiments/evolve.db-wal" "${CACHE_DIR}/experiments/evolve.db-shm"
else
    if grep -qi "release not found\|no release found\|404\|no assets match" /tmp/gh_download.log; then
        echo "[run_evolve_job] no prior state release found -- starting cold"
    else
        echo "[run_evolve_job] gh release download failed unexpectedly:" >&2
        cat /tmp/gh_download.log >&2
        exit 1
    fi
fi

# --- 3. Pre-warm the star cache (bounded concurrency, still correctness-required) ---------------
echo "[run_evolve_job] pre-warming star cache from ${DATASET_MANIFEST} (bounded concurrency, correctness-required)"
python scripts/prewarm_star_cache.py "${CACHE_DIR}/${DATASET_MANIFEST}" "${CACHE_DIR}"
PREWARM_EXIT_CODE=$?
if [ "${PREWARM_EXIT_CODE}" -ne 0 ]; then
    echo "[run_evolve_job] prewarm failed unexpectedly (exit ${PREWARM_EXIT_CODE}) -- aborting rather than running evolve against a possibly-incomplete cache"
    exit "${PREWARM_EXIT_CODE}"
fi

# --- helper: tar + upload current state ---------------------------------------------------------
# Only experiments/ (evolve.db) and datasets/ (manifest JSON) are included -- manifest.json (the
# machine-specific MAST download-cache index) and mastDownload/ (the star-FITS cache) both live
# at CACHE_DIR's root, sibling to these two dirs, so they're excluded by construction, not by an
# explicit --exclude.
upload_state() {
    tar -czf "/tmp/${STATE_ASSET}" -C "${CACHE_DIR}" experiments datasets 2>/dev/null
    gh release upload "${STATE_RELEASE_TAG}" "/tmp/${STATE_ASSET}" -R "${STATE_REPO}" --clobber
}

# --- 4. Start the serve sidecar ------------------------------------------------------------------
# `meridia serve` refuses to start (exit 1) unless evolve.db already exists, and evolve
# won't create it until step 6 -- so ensure the schema exists now (idempotent: evolve's own
# EvolutionStore().init_schema() call is a no-op against an already-initialized DB) rather than
# racing evolve to create it or polling for a file that may not appear for a while.
python -c "from meridia.evolution.store import EvolutionStore; EvolutionStore('${CACHE_DIR}/experiments/evolve.db').init_schema()"

meridia serve --cache-dir "${CACHE_DIR}" --host 0.0.0.0 --port "${SERVE_PORT}" &
SERVE_PID=$!

# --- periodic mid-run safety snapshot, backgrounded alongside the sidecar -----------------------
(
    while true; do
        sleep "${SNAPSHOT_INTERVAL_SECONDS}"
        echo "[run_evolve_job] periodic snapshot upload"
        upload_state || echo "[run_evolve_job] periodic snapshot upload failed (non-fatal, retrying next interval)" >&2
    done
) &
SNAPSHOT_LOOP_PID=$!

# --- 5. Forward SIGTERM/SIGINT to evolve's child so its existing graceful-shutdown path runs ----
EVOLVE_PID=""
forward_signal() {
    if [ -n "${EVOLVE_PID}" ]; then
        echo "[run_evolve_job] forwarding signal to evolve (pid ${EVOLVE_PID})"
        kill -TERM "${EVOLVE_PID}" 2>/dev/null
    fi
}
trap forward_signal SIGTERM SIGINT

# --- 6. Run evolve --------------------------------------------------------------------------
FRESH_START_FLAG=""
if [ "${EVOLVE_FRESH_START}" = "1" ]; then
    FRESH_START_FLAG="--fresh-start"
fi

meridia evolve \
    --generations "${EVOLVE_GENERATIONS}" \
    --population "${EVOLVE_POPULATION}" \
    --dataset-manifest "${CACHE_DIR}/${DATASET_MANIFEST}" \
    --cache-dir "${CACHE_DIR}" \
    --model "${EVOLVE_MODEL}" \
    --budgets-config "${BUDGETS_CONFIG}" \
    --funnel-config "${FUNNEL_CONFIG}" \
    --pricing-config "${PRICING_CONFIG}" \
    --selection-config "${SELECTION_CONFIG}" \
    --seed "${EVOLVE_SEED}" \
    --workers "${EVOLVE_WORKERS}" \
    ${FRESH_START_FLAG} \
    ${EVOLVE_EXTRA_ARGS} &
EVOLVE_PID=$!
wait "${EVOLVE_PID}"
EVOLVE_EXIT_CODE=$?
echo "[run_evolve_job] evolve exited with code ${EVOLVE_EXIT_CODE}"

# --- 7/8. Stop the snapshot loop, final upload regardless of exit code --------------------------
kill "${SNAPSHOT_LOOP_PID}" 2>/dev/null
echo "[run_evolve_job] uploading final state"
if ! upload_state; then
    echo "[run_evolve_job] final state upload FAILED -- run's results may be lost" >&2
    EVOLVE_EXIT_CODE=1
fi

# --- 9. Stop the sidecar, exit with evolve's real status -----------------------------------------
kill "${SERVE_PID}" 2>/dev/null
exit "${EVOLVE_EXIT_CODE}"
