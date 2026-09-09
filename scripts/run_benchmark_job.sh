#!/usr/bin/env bash
# Sibling entrypoint to run_evolve_job.sh, invoked via RUN_MODE=benchmark (see that script's
# step-0 gate, which `exec`s this script). Runs scripts/benchmark_eval_throughput.py INSIDE the
# real Railway container, against the real 32-vCPU plan, and publishes the JSON report.
#
# Why this mode exists at all. Several changes to this pipeline shift per-item sandbox wall
# clock, and wall clock is not cosmetic here: funnel.yaml's per_star_timeout_seconds kills an
# item at the cap, and a killed item becomes a crashed/not_recovered row that feeds
# recall_by_case -> F(q) -> pauc -> the promotion bootstrap (and stage 1 is crash_tolerant=False,
# so one there rejects a candidate outright). Measured on a real arm: 114 of 10,020 evals sat at
# exactly the cap, and those 114 were that arm's ENTIRE crash count. So "does this change move
# how many items cross the cap" is the question, and it can only be answered under the actual
# contention of the actual container -- a Windows dev box with a different core count answers
# nothing. Before this mode existed there was simply no way to invoke the script in the real
# environment.
#
# Safety properties, deliberately matching the `replay` path:
#   * ZERO LLM calls -- Anthropic spend is exactly $0.00, and ANTHROPIC_API_KEY is not required
#     (requiring an unused key would be a papercut copied from the evolve path).
#   * NEVER writes to STATE_RELEASE_TAG. It downloads state read-only (for the dataset manifest)
#     and uploads only to BENCHMARK_RESULTS_TAG. There is no upload_state equivalent here.
#   * Runs fixed, embedded candidate sources -- no candidate code from the DB, no archive,
#     candidates, promotion_attempts or baseline_cache writes.
#   * A one-shot BENCHMARK_RUN_ID guard bounds the cost of a forgotten RUN_MODE=benchmark to one
#     skipped no-op boot on the next redeploy.
# As with every other mode, resetting RUN_MODE back to "noop" afterwards is a manual runbook
# step -- see run_replay_job.sh's header for why a self-clearing gate was tried and rejected.
set -uo pipefail

CACHE_DIR="${CACHE_DIR:-.cache/meridia}"
DATASET_MANIFEST="${DATASET_MANIFEST:?DATASET_MANIFEST env var is required (path under CACHE_DIR)}"
STATE_REPO="${STATE_REPO:?STATE_REPO env var is required (owner/repo)}"
BENCHMARK_RUN_ID="${BENCHMARK_RUN_ID:?BENCHMARK_RUN_ID env var is required (unique per invocation -- powers the one-shot guard below)}"
# No default on purpose, same lesson as REPLAY_RESULTS_TAG: a smoke test must not be able to
# upload to a real tag by accident.
BENCHMARK_RESULTS_TAG="${BENCHMARK_RESULTS_TAG:?BENCHMARK_RESULTS_TAG env var is required}"
BENCHMARK_FUNNEL_CONFIG="${BENCHMARK_FUNNEL_CONFIG:-configs/funnel.yaml}"
# Concurrency axes under test. Defaults mirror a GATE run, not the budgets file's headline
# numbers: gate runs use population=4, so max_concurrent_candidates=8 is never reached and only
# 4 x max_concurrent_evaluations_per_candidate workers are actually busy.
# EXPORTED, not a plain shell assignment -- this one and the three below are read back via
# os.environ.get(...) by the Python heredoc in step 6 that stamps the persisted report's
# `environment` block. That stamp is load-bearing (see step 6's comment): a plain assignment is
# invisible to a child process, so an operator who relied on these defaults got a report whose
# environment fields were EMPTY STRINGS, and two differently-configured default-relying runs
# would then compare as identically-stamped -- exactly the comparability check the metadata
# exists to make possible. The CLI invocation gets the values by shell interpolation either way,
# so this only ever affected the report, never the measurement.
export BENCHMARK_CANDIDATES="${BENCHMARK_CANDIDATES:-4}"
# Space-separated list of max_concurrent_evaluations_per_candidate values to measure, one run
# each. The default is the single SHIPPED value from configs/budgets.railway.yaml -- so a plain
# invocation measures production as it stands, and changing this is an explicit act.
#
# The P4-4 pre-check is `BENCHMARK_EVALS_SWEEP="4 8"`: 4 -> 16 busy workers (today), 8 -> 32 on a
# 32-vCPU box with the parent process, the `meridia serve` sidecar and the snapshot loop still to
# feed. If the 8 run's `at_or_above_timeout` is higher than the 4 run's AT ALL, raising the dial
# is not an output-neutral change and the idea is dead in that form. Note what this mode does and
# does not settle: it produces the measurement. It does NOT authorize editing the budgets config
# -- per the plan, a raise would still need its own clean-arm A/B gate, which costs a gate rather
# than saving one.
export BENCHMARK_EVALS_SWEEP="${BENCHMARK_EVALS_SWEEP:-4}"
export BENCHMARK_CANDIDATE_KIND="${BENCHMARK_CANDIDATE_KIND:-heavy-bls}"
BENCHMARK_SEED="${BENCHMARK_SEED:-42}"
BENCHMARK_REPEAT="${BENCHMARK_REPEAT:-1}"
# Empty = full stage3 shape (what a gate run actually experiences). Set to a small integer only
# for a cheap plumbing smoke test; a trimmed validation split changes the contention profile and
# its timeout counts are NOT comparable to a full run's.
export BENCHMARK_MAX_VALIDATION_STARS="${BENCHMARK_MAX_VALIDATION_STARS:-}"
BENCHMARK_BUDGET_SECONDS="${BENCHMARK_BUDGET_SECONDS:-9600}"
STATE_RELEASE_TAG="${STATE_RELEASE_TAG:-evolve-state}"
STATE_ASSET="${STATE_ASSET:-evolve-state.tar.gz}"
# Read-only slots, same defaults and same never-uploaded property as in run_evolve_job.sh.
STAR_CACHE_RELEASE_TAG="${STAR_CACHE_RELEASE_TAG:-star-cache}"
STAR_CACHE_ASSET="${STAR_CACHE_ASSET:-}"

# shellcheck source=scripts/lib_read_only_assets.sh
. "$(dirname "$0")/lib_read_only_assets.sh"

echo "[run_benchmark_job] starting: run_id=${BENCHMARK_RUN_ID} candidates=${BENCHMARK_CANDIDATES} evals_sweep='${BENCHMARK_EVALS_SWEEP}' kind=${BENCHMARK_CANDIDATE_KIND}"

RESULT_ASSET_NAME="benchmark-${BENCHMARK_RUN_ID}.json"
LOG_ASSET_NAME="benchmark-${BENCHMARK_RUN_ID}.log"
RESULT_JSON_PATH="/tmp/${RESULT_ASSET_NAME}"
LOG_PATH="/tmp/${LOG_ASSET_NAME}"

# --- 1. Fail fast on missing auth (GH_TOKEN only -- zero LLM calls, so no ANTHROPIC_API_KEY) ----
require_gh_auth "run_benchmark_job" || exit 1

# --- 2. One-shot run-id guard: refuse to re-run an id that already produced a result ------------
if gh release view "${BENCHMARK_RESULTS_TAG}" -R "${STATE_REPO}" --json assets 2>/dev/null \
    | grep -q "\"${RESULT_ASSET_NAME}\""; then
    echo "[run_benchmark_job] ${RESULT_ASSET_NAME} already exists on ${BENCHMARK_RESULTS_TAG} -- this BENCHMARK_RUN_ID was already run. Exiting without re-running (choose a new BENCHMARK_RUN_ID to force a fresh run)."
    exit 0
fi

# --- 3. Download state READ-ONLY, for the dataset manifest under datasets/ ----------------------
# Read-only in the strong sense: nothing in this script uploads to STATE_RELEASE_TAG, and there is
# no upload_state function here to accidentally call.
if ! download_and_extract_state "${STATE_RELEASE_TAG}" "${STATE_ASSET}" "${CACHE_DIR}" "run_benchmark_job"; then
    echo "[run_benchmark_job] could not obtain ${STATE_RELEASE_TAG}/${STATE_ASSET} -- the dataset manifest lives in it, cannot proceed" >&2
    cat /tmp/gh_download.log >&2
    exit 1
fi

if [ ! -f "${CACHE_DIR}/${DATASET_MANIFEST}" ]; then
    echo "[run_benchmark_job] ${CACHE_DIR}/${DATASET_MANIFEST} not present in the extracted state -- cannot proceed" >&2
    exit 1
fi

# --- 4. Star cache: optional prebuilt FITS asset, then prewarm ----------------------------------
# benchmark_eval_throughput.py aborts unless every needed star is already in the download cache
# (it is deliberately network-free), so the cache has to be complete before it runs.
download_star_cache_asset || true
echo "[run_benchmark_job] pre-warming star cache (dev+validation splits only -- this mode cannot reach HOLDOUT)"
python scripts/prewarm_star_cache.py "${CACHE_DIR}/${DATASET_MANIFEST}" "${CACHE_DIR}" --splits dev,validation
PREWARM_EXIT_CODE=$?
if [ "${PREWARM_EXIT_CODE}" -ne 0 ]; then
    echo "[run_benchmark_job] prewarm failed (exit ${PREWARM_EXIT_CODE}) -- aborting rather than measuring against an incomplete cache" >&2
    exit "${PREWARM_EXIT_CODE}"
fi

# --- 5. Run one measurement per --evals value in the sweep --------------------------------------
TRIM_FLAG=""
if [ -n "${BENCHMARK_MAX_VALIDATION_STARS}" ]; then
    TRIM_FLAG="--max-validation-stars ${BENCHMARK_MAX_VALIDATION_STARS}"
    echo "[run_benchmark_job] WARNING: BENCHMARK_MAX_VALIDATION_STARS=${BENCHMARK_MAX_VALIDATION_STARS} -- trimmed split, timeout counts are NOT comparable to a full run's" >&2
fi

echo "[run_benchmark_job] CPU inventory: os.cpu_count()=$(python -c 'import os; print(os.cpu_count())')"

BENCH_EXIT_CODE=0
PART_FILES=()
for EVALS in ${BENCHMARK_EVALS_SWEEP}; do
    PART="/tmp/benchmark-part-${EVALS}.json"
    echo "[run_benchmark_job] ==== measuring candidates=${BENCHMARK_CANDIDATES} evals=${EVALS} (=$((BENCHMARK_CANDIDATES * EVALS)) busy sandbox workers) ===="
    python scripts/benchmark_eval_throughput.py \
        --dataset-manifest "${CACHE_DIR}/${DATASET_MANIFEST}" \
        --cache-dir "${CACHE_DIR}" \
        --funnel-config "${BENCHMARK_FUNNEL_CONFIG}" \
        --candidates "${BENCHMARK_CANDIDATES}" \
        --evals "${EVALS}" \
        --candidate "${BENCHMARK_CANDIDATE_KIND}" \
        --seed "${BENCHMARK_SEED}" \
        --repeat "${BENCHMARK_REPEAT}" \
        --budget-seconds "${BENCHMARK_BUDGET_SECONDS}" \
        ${TRIM_FLAG} \
        --json-out "${PART}"
    STATUS=$?
    if [ ${STATUS} -ne 0 ]; then
        echo "[run_benchmark_job] measurement at evals=${EVALS} failed (exit ${STATUS})" >&2
        BENCH_EXIT_CODE=${STATUS}
        continue
    fi
    PART_FILES+=("${PART}")
done

# --- 6. Merge the parts into one report, stamped with the environment it was measured in --------
# The environment stamp is load-bearing, not decoration: a timeout-count comparison is only valid
# between two reports measured on the same core count, the same manifest and the same funnel
# config, and this is what lets a later reader check that rather than assume it.
python - "${RESULT_JSON_PATH}" "${BENCHMARK_RUN_ID}" "${BENCHMARK_FUNNEL_CONFIG}" "${DATASET_MANIFEST}" "${PART_FILES[@]:-}" <<'PYEOF'
import json
import os
import subprocess
import sys

out_path, run_id, funnel_config, dataset_manifest = sys.argv[1:5]
parts = [p for p in sys.argv[5:] if p]

runs = []
for path in parts:
    try:
        with open(path) as f:
            runs.extend(json.load(f))
    except (OSError, json.JSONDecodeError) as exc:
        runs.append({"error": f"could not read {path}: {exc}"})

try:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10
    ).stdout.strip()
except Exception:
    commit = ""

report = {
    "benchmark_run_id": run_id,
    "environment": {
        "os_cpu_count": os.cpu_count(),
        "railway_deployment_id": os.environ.get("RAILWAY_DEPLOYMENT_ID", ""),
        "railway_git_commit_sha": os.environ.get("RAILWAY_GIT_COMMIT_SHA", "") or commit,
        "funnel_config": funnel_config,
        "dataset_manifest": dataset_manifest,
        "candidates": os.environ.get("BENCHMARK_CANDIDATES", ""),
        "evals_sweep": os.environ.get("BENCHMARK_EVALS_SWEEP", ""),
        "candidate_kind": os.environ.get("BENCHMARK_CANDIDATE_KIND", ""),
        "max_validation_stars": os.environ.get("BENCHMARK_MAX_VALIDATION_STARS", ""),
    },
    "runs": runs,
}
with open(out_path, "w") as f:
    json.dump(report, f, indent=2, default=str)

# The headline the whole mode exists to produce, printed so it is readable straight from
# `railway logs` without downloading anything.
print("[run_benchmark_job] ==== TIMEOUT-PROXIMITY SUMMARY ====")
for run in runs:
    if "error" in run:
        print(f"[run_benchmark_job] {run['error']}")
        continue
    print(
        f"[run_benchmark_job] {run.get('label')}: evals_per_candidate="
        f"{run.get('evals_per_candidate')} at_or_above_timeout={run.get('at_or_above_timeout')} "
        f"near_timeout_band={run.get('near_timeout_band')} "
        f"p99={run.get('per_eval_seconds', {}).get('p99')} "
        f"total_evals={run.get('total_evals')}"
    )
print("[run_benchmark_job] at_or_above_timeout must NOT increase for a change to be admissible.")
PYEOF

# --- 7. Upload report + log to BENCHMARK_RESULTS_TAG, never to evolve-state ---------------------
ensure_release_exists "${BENCHMARK_RESULTS_TAG}" \
    "Sandbox-throughput measurements (scripts/run_benchmark_job.sh, RUN_MODE=benchmark)" \
    "run_benchmark_job"

echo "[run_benchmark_job] uploading report to ${BENCHMARK_RESULTS_TAG}"
touch "${LOG_PATH}"
if ! gh release upload "${BENCHMARK_RESULTS_TAG}" "${RESULT_JSON_PATH}" "${LOG_PATH}" -R "${STATE_REPO}" --clobber; then
    echo "[run_benchmark_job] report upload FAILED -- this run's measurement may be lost" >&2
    BENCH_EXIT_CODE=1
fi

# No RUN_MODE reset here -- manual, see this script's header.
exit "${BENCH_EXIT_CODE}"
