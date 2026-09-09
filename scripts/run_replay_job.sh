#!/usr/bin/env bash
# Sibling entrypoint to run_evolve_job.sh, invoked via RUN_MODE=replay (see that script's step 0
# gate, which `exec`s this script). Dispatches ONE `meridia replay-candidate` diagnostic run to
# Railway's rented CPU -- re-scoring an already-generated candidate's stored source through the
# full stage1-3 funnel at higher concurrency than local dev hardware, purely diagnostic (no
# candidates/archive/promotion_attempts writes, see cli/main.py::replay_candidate's own
# docstring). Makes ZERO LLM calls -- Anthropic spend from this job is exactly $0.00 regardless
# of configs/budgets.railway_replay.yaml's (unread) spend-related fields.
#
# Self-clearing RUN_MODE: an earlier design that reset RUN_MODE back to "noop" as this script's
# last step was rejected -- Dockerfile.evolve installed no Railway API client, and a plain
# `railway variables --set` triggers a new deploy of this same service, which could race-kill this
# container mid-exit and swallow its real exit code. Both objections are now resolved: the image
# ships a pinned Railway CLI (Dockerfile.evolve), and lib_read_only_assets.sh's
# `reset_run_mode_noop` uses `--skip-deploys`, which updates the stored variable WITHOUT booting a
# new deployment -- no race. It is still best-effort and non-fatal (a no-op when RAILWAY_TOKEN is
# unset), so the manual runbook reset in docs/RAILWAY_JOBS.md remains the fallback, not something
# this now makes optional to know. The one-shot REPLAY_RUN_ID guard below (needs only GH_TOKEN,
# already required) still separately bounds the cost of a forgotten RUN_MODE=replay to one skipped
# no-op boot on the next redeploy, never a silently-duplicated billed run.
set -uo pipefail

# shellcheck source=scripts/lib_read_only_assets.sh
. "$(dirname "$0")/lib_read_only_assets.sh"

CACHE_DIR="${CACHE_DIR:-.cache/meridia}"
REPLAY_CANDIDATE_ID="${REPLAY_CANDIDATE_ID:?REPLAY_CANDIDATE_ID env var is required}"
REPLAY_RUN_ID="${REPLAY_RUN_ID:?REPLAY_RUN_ID env var is required (unique per invocation -- powers the one-shot guard below)}"
DATASET_MANIFEST="${DATASET_MANIFEST:?DATASET_MANIFEST env var is required (path under CACHE_DIR)}"
STATE_REPO="${STATE_REPO:?STATE_REPO env var is required (owner/repo)}"
REPLAY_RESULTS_TAG="${REPLAY_RESULTS_TAG:?REPLAY_RESULTS_TAG env var is required -- no default on purpose, so a smoke test can never upload to the real results tag by accident (same lesson already learned via evolve-state-test)}"
REPLAY_BUDGETS_CONFIG="${REPLAY_BUDGETS_CONFIG:-configs/budgets.railway_replay.yaml}"
REPLAY_FUNNEL_CONFIG="${REPLAY_FUNNEL_CONFIG:-configs/funnel.yaml}"
REPLAY_SELECTION_CONFIG="${REPLAY_SELECTION_CONFIG:-configs/selection.yaml}"
REPLAY_SEED="${REPLAY_SEED:-42}"
# Process-pool size for the one-time BLS baseline pass (`replay-candidate --workers`), NOT the
# funnel replay's own concurrency -- that stays under ${REPLAY_BUDGETS_CONFIG}'s
# max_concurrent_evaluations_per_candidate. The sibling of run_evolve_job.sh's EVOLVE_WORKERS, and
# passed explicitly for exactly the same reason: `replay-candidate`'s own default is
# `os.cpu_count()`, which inside a container reports the HOST's core count rather than the plan's
# vCPU limit, so leaving it implicit sizes the pool for a machine this job does not have. Safe to
# vary: the baseline pass collects results in submission order and carries no wall-clock timeout,
# so its output is invariant to worker count. Default matches the 32-vCPU plan.
REPLAY_WORKERS="${REPLAY_WORKERS:-32}"
REPLAY_MAX_WALL_SECONDS="${REPLAY_MAX_WALL_SECONDS:-7200}"
REPLAY_DRY_RUN="${REPLAY_DRY_RUN:-0}"
STATE_RELEASE_TAG="${STATE_RELEASE_TAG:-evolve-state}"
STATE_ASSET="${STATE_ASSET:-evolve-state.tar.gz}"

echo "[run_replay_job] starting: candidate_id=${REPLAY_CANDIDATE_ID} run_id=${REPLAY_RUN_ID} manifest=${DATASET_MANIFEST} workers=${REPLAY_WORKERS} dry_run=${REPLAY_DRY_RUN}"

RESULT_ASSET_NAME="replay-${REPLAY_RUN_ID}.json"
LOG_ASSET_NAME="replay-${REPLAY_RUN_ID}.log"

# --- 1. Fail fast on missing auth (GH_TOKEN only -- no ANTHROPIC_API_KEY, this job makes zero
#        LLM calls and requiring an unused key would be a real papercut copied from the evolve
#        path) --------------------------------------------------------------------------------
: "${GH_TOKEN:?GH_TOKEN env var is required}"
if ! gh auth status >/dev/null 2>&1; then
    echo "[run_replay_job] gh auth status failed -- aborting before burning any compute" >&2
    exit 1
fi

# --- 2. One-shot run-id guard: refuse to re-run a REPLAY_RUN_ID that already produced a result -
# `gh release view` on a nonexistent tag fails and prints nothing to stdout -- the grep below
# then correctly finds no match and falls through, same as "tag exists but no matching asset yet".
if gh release view "${REPLAY_RESULTS_TAG}" -R "${STATE_REPO}" --json assets 2>/dev/null \
    | grep -q "\"${RESULT_ASSET_NAME}\""; then
    echo "[run_replay_job] ${RESULT_ASSET_NAME} already exists on ${REPLAY_RESULTS_TAG} -- this REPLAY_RUN_ID was already run. Exiting without re-running (choose a new REPLAY_RUN_ID to force a fresh run)."
    exit 0
fi

# --- 3. Download prior evolve-state (candidate source + baseline cache live in this DB) --------
mkdir -p "${CACHE_DIR}"
STATE_ASSET_UPDATED_AT="unknown"
if gh release download "${STATE_RELEASE_TAG}" -R "${STATE_REPO}" -p "${STATE_ASSET}" -O "/tmp/${STATE_ASSET}" 2>/tmp/gh_download.log; then
    echo "[run_replay_job] downloaded state (${STATE_RELEASE_TAG}/${STATE_ASSET}), extracting"
    tar -xzf "/tmp/${STATE_ASSET}" -C "${CACHE_DIR}"
    rm -f "${CACHE_DIR}/experiments/evolve.db-wal" "${CACHE_DIR}/experiments/evolve.db-shm"
    STATE_ASSET_UPDATED_AT=$(gh release view "${STATE_RELEASE_TAG}" -R "${STATE_REPO}" --json assets \
        --jq ".assets[] | select(.name==\"${STATE_ASSET}\") | .updatedAt" 2>/dev/null || echo "unknown")
else
    echo "[run_replay_job] no state release found at ${STATE_RELEASE_TAG} -- a replay needs a prior evolve.db with the target candidate in it, cannot proceed" >&2
    cat /tmp/gh_download.log >&2
    exit 1
fi

DB_PATH="${CACHE_DIR}/experiments/evolve.db"
if [ ! -f "${DB_PATH}" ]; then
    echo "[run_replay_job] downloaded state did not contain ${DB_PATH} -- cannot proceed" >&2
    exit 1
fi

# --- 4. Preflight: hard-fail before prewarm if the candidate isn't in this DB, otherwise print
#        the full pre-flight block (expected eval counts, baseline warm/cold, cost framing) ------
PREFLIGHT_PY=$(cat <<'PYEOF'
import sys
from meridia.dashboard.queries import load_candidate_detail
from meridia.data.dataset_manifest import DatasetManifest
from meridia.data.splits import SplitName
from meridia.evolution.funnel import load_funnel_config
from meridia.evolution.loop import _hash_funnel_config, _hash_manifest
from meridia.evolution.store import EvolutionStore
from meridia.cli.watch import expected_stage_evaluations

db_path, manifest_path, funnel_config_path, candidate_id, seed = sys.argv[1:6]
candidate_id = int(candidate_id)
seed = int(seed)

detail = load_candidate_detail(db_path, candidate_id)
if detail is None:
    print(f"CANDIDATE_NOT_FOUND {candidate_id}")
    sys.exit(1)

manifest = DatasetManifest.load(manifest_path)
funnel_config = load_funnel_config(funnel_config_path)
n_dev = len(manifest.stars_in_split(SplitName.DEV))
n_val = len(manifest.stars_in_split(SplitName.VALIDATION))
totals = {s: expected_stage_evaluations(funnel_config, n_dev, n_val, s) for s in ("stage1", "stage2", "stage3")}

cache_key = f"{_hash_manifest(manifest)}:{seed}:{_hash_funnel_config(funnel_config)}"
store = EvolutionStore(db_path)
warm = store.get_cached_baseline(cache_key) is not None
store.close()

print(f"CANDIDATE_STATUS {detail['status']}")
print(f"N_DEV_STARS {n_dev}")
print(f"N_VALIDATION_STARS {n_val}")
print(f"EXPECTED_EVALS stage1={totals['stage1']} stage2={totals['stage2']} stage3={totals['stage3']}")
print(f"BASELINE_CACHE {'WARM' if warm else 'COLD'}")
PYEOF
)

PREFLIGHT_OUTPUT=$(python -c "${PREFLIGHT_PY}" "${DB_PATH}" "${CACHE_DIR}/${DATASET_MANIFEST}" "${REPLAY_FUNNEL_CONFIG}" "${REPLAY_CANDIDATE_ID}" "${REPLAY_SEED}")
PREFLIGHT_STATUS=$?
if [ ${PREFLIGHT_STATUS} -ne 0 ]; then
    echo "[run_replay_job] candidate ${REPLAY_CANDIDATE_ID} not found in the downloaded evolve.db (state asset updated_at=${STATE_ASSET_UPDATED_AT}) -- cannot replay a candidate that isn't in this DB snapshot" >&2
    exit 1
fi

BASELINE_STATE=$(echo "${PREFLIGHT_OUTPUT}" | grep "^BASELINE_CACHE" | awk '{print $2}')

echo "[run_replay_job] ==== PRE-FLIGHT ===="
echo "[run_replay_job] candidate_id=${REPLAY_CANDIDATE_ID}"
echo "${PREFLIGHT_OUTPUT}" | sed 's/^/[run_replay_job] /'
echo "[run_replay_job] state_asset_updated_at=${STATE_ASSET_UPDATED_AT}"
echo "[run_replay_job] budgets_config=${REPLAY_BUDGETS_CONFIG}"
echo "[run_replay_job] wall_clock_cap_seconds=${REPLAY_MAX_WALL_SECONDS}"
echo "[run_replay_job] Anthropic spend: \$0.00 (replay-candidate makes zero LLM calls). This job bills Railway compute only."
if [ "${BASELINE_STATE}" = "COLD" ]; then
    echo "[run_replay_job] NOTE: baseline_cache is COLD for this exact scope -- this run will pay a one-time full BLS baseline pass before the funnel starts, and per this job's own design that computed baseline is NOT written back to ${STATE_RELEASE_TAG} (only ${REPLAY_RESULTS_TAG} gets this run's result). A second remote replay against the same scope will re-pay this cost. See the plan's accepted-cost note if this becomes a recurring pain point."
fi
echo "[run_replay_job] ==== END PRE-FLIGHT ===="

if [ "${REPLAY_DRY_RUN}" = "1" ]; then
    echo "[run_replay_job] REPLAY_DRY_RUN=1 -- exiting after pre-flight, no funnel run, no prewarm, no upload"
    exit 0
fi

# --- 5. Pre-warm ONLY the DEV+VALIDATION splits (bounded concurrency, still correctness-required;
#        a replay can never reach HOLDOUT by construction, funnel.py's run_funnel docstring) -----
echo "[run_replay_job] pre-warming star cache (dev+validation splits only, bounded concurrency)"
python scripts/prewarm_star_cache.py "${CACHE_DIR}/${DATASET_MANIFEST}" "${CACHE_DIR}" --splits dev,validation
PREWARM_EXIT_CODE=$?
if [ "${PREWARM_EXIT_CODE}" -ne 0 ]; then
    echo "[run_replay_job] prewarm failed unexpectedly (exit ${PREWARM_EXIT_CODE}) -- aborting rather than running replay-candidate against a possibly-incomplete cache"
    exit "${PREWARM_EXIT_CODE}"
fi

# --- 6. Run replay-candidate under a wall-clock cap, tee'd to a log file -------------------------
RESULT_JSON_PATH="/tmp/${RESULT_ASSET_NAME}"
LOG_PATH="/tmp/${LOG_ASSET_NAME}"

timeout "${REPLAY_MAX_WALL_SECONDS}" meridia replay-candidate "${REPLAY_CANDIDATE_ID}" \
    --dataset-manifest "${CACHE_DIR}/${DATASET_MANIFEST}" \
    --cache-dir "${CACHE_DIR}" \
    --funnel-config "${REPLAY_FUNNEL_CONFIG}" \
    --budgets-config "${REPLAY_BUDGETS_CONFIG}" \
    --selection-config "${REPLAY_SELECTION_CONFIG}" \
    --seed "${REPLAY_SEED}" \
    --workers "${REPLAY_WORKERS}" \
    --result-json "${RESULT_JSON_PATH}" \
    2>&1 | tee "${LOG_PATH}"
REPLAY_EXIT_CODE=${PIPESTATUS[0]}
echo "[run_replay_job] replay-candidate exited with code ${REPLAY_EXIT_CODE}"

if [ ${REPLAY_EXIT_CODE} -eq 124 ]; then
    echo "[run_replay_job] TIMED OUT after ${REPLAY_MAX_WALL_SECONDS}s -- uploading partial log, result JSON may be missing or incomplete" >&2
fi

# Stamp metadata replay-candidate itself has no reason to know about (which state snapshot this
# ran against, whether it timed out) onto the result JSON before upload, without adding
# Railway/GH-specific concepts to the CLI command itself.
if [ -f "${RESULT_JSON_PATH}" ]; then
    python -c "
import json, sys
path = sys.argv[1]
with open(path) as f:
    data = json.load(f)
data['state_asset_updated_at'] = sys.argv[2]
data['timed_out'] = sys.argv[3] == '124'
data['replay_run_id'] = sys.argv[4]
with open(path, 'w') as f:
    json.dump(data, f, indent=2)
" "${RESULT_JSON_PATH}" "${STATE_ASSET_UPDATED_AT}" "${REPLAY_EXIT_CODE}" "${REPLAY_RUN_ID}"
else
    echo "[run_replay_job] no result JSON produced (candidate likely never reached stage3, or crashed before writing it) -- uploading log only" >&2
    echo "{\"replay_run_id\": \"${REPLAY_RUN_ID}\", \"candidate_id\": ${REPLAY_CANDIDATE_ID}, \"error\": \"no result JSON produced\", \"exit_code\": ${REPLAY_EXIT_CODE}, \"timed_out\": $([ ${REPLAY_EXIT_CODE} -eq 124 ] && echo true || echo false), \"state_asset_updated_at\": \"${STATE_ASSET_UPDATED_AT}\"}" > "${RESULT_JSON_PATH}"
fi

# --- 7. Upload result + log to REPLAY_RESULTS_TAG, never to evolve-state -------------------------
# gh release upload does not create a release (unlike run_evolve_job.sh's upload_state, which
# gets away with --clobber only because evolve-state already exists) -- create it if missing.
if ! gh release view "${REPLAY_RESULTS_TAG}" -R "${STATE_REPO}" >/dev/null 2>&1; then
    echo "[run_replay_job] creating release ${REPLAY_RESULTS_TAG} (first use)"
    gh release create "${REPLAY_RESULTS_TAG}" -R "${STATE_REPO}" --notes "Ad-hoc replay-candidate diagnostic results (scripts/run_replay_job.sh)" || true
fi

echo "[run_replay_job] uploading result + log to ${REPLAY_RESULTS_TAG}"
if ! gh release upload "${REPLAY_RESULTS_TAG}" "${RESULT_JSON_PATH}" "${LOG_PATH}" -R "${STATE_REPO}" --clobber; then
    echo "[run_replay_job] result upload FAILED -- this run's results may be lost" >&2
    REPLAY_EXIT_CODE=1
fi

# --- 8. Self-clear RUN_MODE back to noop, best-effort (see this script's header) ----------------
reset_run_mode_noop "run_replay_job"

# --- 9. Exit with the underlying command's real exit code (or 1 on upload failure) --------------
exit "${REPLAY_EXIT_CODE}"
