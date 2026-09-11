#!/usr/bin/env bash
# Sibling entrypoint to run_evolve_job.sh, invoked via RUN_MODE=benchmark-n-mix (see that script's
# dispatch block, which `exec`s this script). Runs `meridia benchmark-n-mix` (roadmap 6.0.4, PR
# #120) INSIDE the real Railway container, against already-cached rows, and publishes the report
# to its own results tag -- NEVER to STATE_RELEASE_TAG.
#
# Why this mode exists at all. PR #120 shipped `meridia benchmark-n-mix`
# (src/meridia/evolution/gap_recall_impact.py::compute_benchmark_n_mix) fully unit-tested but never
# run against real production state: no `evolve.db` in any dev checkout has the populated
# baseline_cache/reference_cache rows it needs, and populating them requires a real Railway run.
# This mode is that run.
#
# Safety properties, modeled as a HYBRID of its two closest siblings:
#   * Like run_gap_recall_impact_job.sh: ZERO LLM calls, reads already-cached baseline_cache/
#     reference_cache rows (fails fast with the CLI's own "run tls-correlation-check first"
#     message on a cache miss -- never triggers a fresh funnel/benchmark pass), then pays one
#     FITS-read + one `clean_light_curve` pass per UNIQUE star in scope (via
#     `build_coverage_lookup_for_rows`) to compute each row's transit-gap overlap fresh. Same per-star
#     cost, same reason -- see that function's docstring. Read in full for this change: it is pure
#     read/compute against the FITS/star cache (CacheManifest lookups only) and touches evolve.db
#     only via `EvolutionStore.init_schema()` (idempotent schema DDL, not a data write) -- it never
#     calls `gh` and never touches STATE_RELEASE_TAG.
#   * UNLIKE gap-recall-impact: `compute_benchmark_n_mix` itself is a pure function with NO store
#     writes of any kind -- no `*_checks` table, nothing. So unlike gap-recall-impact (which WRITES
#     BACK to STATE_RELEASE_TAG to persist its new rows), this mode is modeled on
#     run_benchmark_job.sh's READ-ONLY pattern instead: state is downloaded read-only (for the
#     dataset manifest AND the already-cached rows this command reads) and there is no
#     `upload_state` function anywhere in this script. Grep-checkable: STATE_RELEASE_TAG appears
#     only in a `gh release download`, never a `gh release upload`, in this file.
#   * The report has no other persistence mechanism (Railway logs are ephemeral and this may be
#     referenced again for the roadmap), so this script uploads a JSON report (real structured
#     numbers, via `--json-out`, not just the printed text) plus the raw per-detector logs to
#     NMIX_RESULTS_TAG -- same shape as BENCHMARK_RESULTS_TAG.
#
# Detector cost note: `build_coverage_lookup_for_rows`'s output (the population MIX) is a function of
# (tic_id, sector, seed, case, injected_rp_rs) only -- it does NOT depend on which detector's rows
# you feed it. So running multiple NMIX_DETECTORS re-pays the full per-star FITS/clean_light_curve
# cost for an IDENTICAL population-mix result each time; only `recovery_rate`/`tau` differ across
# detectors. Default is `baseline` alone for that reason -- set NMIX_DETECTORS="baseline tls" to
# also get the TLS-reference recovery rate at ~2x the wall clock (same "not shared across
# detectors" property gap-recall-impact's own script documents).
#
# Expect ~2-16 minutes per detector for 46-119 stars (gap-recall-impact's own measured range,
# same per-star computation), so ~2-16 min for the default single-detector run, ~4-32 min for two.
#
# One-shot NMIX_RUN_ID guard, same mechanism as BENCHMARK_RUN_ID but a DURABILITY reason, not a
# dollar-cost one (this mode is zero-LLM-call and Railway-compute-only either way): RUN_MODE has no
# working self-clear here (RAILWAY_TOKEN is unset in production as of this writing), so any
# subsequent redeploy replays whatever mode was last armed, and `gh release upload --clobber`
# would silently overwrite a prior run's artifact under the same run id with a second, possibly
# different one. The guard makes a repeat trigger a fast no-op instead of a silent clobber.
#
# As with every other diagnostic mode, resetting RUN_MODE back to "noop" afterwards is a manual
# runbook step -- see docs/RAILWAY_JOBS.md's self-clearing section. IMPORTANT operational note when
# arming this mode via `railway variables --set`: set RUN_MODE LAST (or pass --skip-deploys on
# every var except the last), same reasoning as every other mode's runbook entry -- setting
# RUN_MODE before NMIX_RUN_ID/NMIX_RESULTS_TAG boots a container that dies fast on their `:?`
# checks (harmless, but a noisy wasted boot).
set -uo pipefail

CACHE_DIR="${CACHE_DIR:-.cache/meridia}"
DATASET_MANIFEST="${DATASET_MANIFEST:?DATASET_MANIFEST env var is required (path under CACHE_DIR)}"
STATE_REPO="${STATE_REPO:?STATE_REPO env var is required (owner/repo)}"
NMIX_RUN_ID="${NMIX_RUN_ID:?NMIX_RUN_ID env var is required (unique per invocation -- powers the one-shot guard below)}"
# No default on purpose, same lesson as BENCHMARK_RESULTS_TAG/REPLAY_RESULTS_TAG: a stray trigger
# must not be able to upload to a real tag by accident.
NMIX_RESULTS_TAG="${NMIX_RESULTS_TAG:?NMIX_RESULTS_TAG env var is required}"
FUNNEL_CONFIG="${FUNNEL_CONFIG:-configs/funnel.yaml}"
NMIX_SEED="${NMIX_SEED:-42}"
# Space-separated, one `meridia benchmark-n-mix` invocation each -- see header for why the default
# is a single detector rather than gap-recall-impact's two.
NMIX_DETECTORS="${NMIX_DETECTORS:-baseline}"
NMIX_Q="${NMIX_Q:-0.10}"
STATE_RELEASE_TAG="${STATE_RELEASE_TAG:-evolve-state}"
STATE_ASSET="${STATE_ASSET:-evolve-state.tar.gz}"
# Read-only slots, same defaults and never-uploaded property as in run_evolve_job.sh.
STAR_CACHE_RELEASE_TAG="${STAR_CACHE_RELEASE_TAG:-star-cache}"
STAR_CACHE_ASSET="${STAR_CACHE_ASSET:-}"

# shellcheck source=scripts/lib_read_only_assets.sh
. "$(dirname "$0")/lib_read_only_assets.sh"

echo "[run_benchmark_n_mix_job] starting: run_id=${NMIX_RUN_ID} manifest=${DATASET_MANIFEST} seed=${NMIX_SEED} funnel_config=${FUNNEL_CONFIG} detectors='${NMIX_DETECTORS}' q=${NMIX_Q}"

RESULT_ASSET_NAME="benchmark-n-mix-${NMIX_RUN_ID}.json"
RESULT_JSON_PATH="/tmp/${RESULT_ASSET_NAME}"

# --- 1. Fail fast on missing auth (GH_TOKEN only -- zero LLM calls, so no ANTHROPIC_API_KEY) ----
require_gh_auth "run_benchmark_n_mix_job" || exit 1

# --- 2. One-shot run-id guard: refuse to re-run an id that already produced a result ------------
if gh release view "${NMIX_RESULTS_TAG}" -R "${STATE_REPO}" --json assets 2>/dev/null \
    | grep -q "\"${RESULT_ASSET_NAME}\""; then
    echo "[run_benchmark_n_mix_job] ${RESULT_ASSET_NAME} already exists on ${NMIX_RESULTS_TAG} -- this NMIX_RUN_ID was already run. Exiting without re-running (choose a new NMIX_RUN_ID to force a fresh run)."
    exit 0
fi

# --- 3. Download state READ-ONLY -- the dataset manifest AND the cached baseline/reference rows -
# this command reads both live in it. Unlike run_benchmark_job.sh (manifest only), a missing state
# here is fatal: there is nothing to compute a population mix FROM on a cold start, same reasoning
# as run_gap_recall_impact_job.sh.
mkdir -p "${CACHE_DIR}"
if ! download_and_extract_state "${STATE_RELEASE_TAG}" "${STATE_ASSET}" "${CACHE_DIR}" "run_benchmark_n_mix_job"; then
    echo "[run_benchmark_n_mix_job] no prior state found -- this mode reads only already-cached" \
         "rows, nothing to compute from a cold start; aborting" >&2
    cat /tmp/gh_download.log >&2
    exit 1
fi

if [ ! -f "${CACHE_DIR}/${DATASET_MANIFEST}" ]; then
    echo "[run_benchmark_n_mix_job] ${CACHE_DIR}/${DATASET_MANIFEST} not present in the extracted state -- cannot proceed" >&2
    exit 1
fi

# --- 4. Star cache: optional prebuilt FITS asset, then prewarm (validation split only) -----------
# `build_coverage_lookup_for_rows` reads real light-curve data per star. The cached val_raw_rows this
# command reads are validation-split only (stage3_rows_for_trusted_detector/
# _baseline_control_rows both default to SplitName.VALIDATION), so validation-only prewarm is
# correct and cheaper than dev+validation -- unlike gap-recall-impact/benchmark's own prewarm,
# which cover a broader set of call sites.
download_star_cache_asset || true
echo "[run_benchmark_n_mix_job] pre-warming star cache (validation split only)"
python scripts/prewarm_star_cache.py "${CACHE_DIR}/${DATASET_MANIFEST}" "${CACHE_DIR}" --splits validation
PREWARM_EXIT_CODE=$?
if [ "${PREWARM_EXIT_CODE}" -ne 0 ]; then
    echo "[run_benchmark_n_mix_job] prewarm failed (exit ${PREWARM_EXIT_CODE}) -- aborting rather than measuring against an incomplete cache" >&2
    exit "${PREWARM_EXIT_CODE}"
fi

# --- 5. Run the diagnostic itself, once per configured detector ---------------------------------
OVERALL_EXIT_CODE=0
PART_FILES=()
for DETECTOR in ${NMIX_DETECTORS}; do
    echo "[run_benchmark_n_mix_job] ==== detector=${DETECTOR} ===="
    PART_JSON="/tmp/nmix-part-${DETECTOR}-${NMIX_RUN_ID}.json"
    LOG_PATH="/tmp/nmix-${DETECTOR}-${NMIX_RUN_ID}.log"
    meridia benchmark-n-mix \
        --dataset-manifest "${CACHE_DIR}/${DATASET_MANIFEST}" \
        --cache-dir "${CACHE_DIR}" \
        --base-seed "${NMIX_SEED}" \
        --funnel-config "${FUNNEL_CONFIG}" \
        --detector "${DETECTOR}" \
        --q "${NMIX_Q}" \
        --json-out "${PART_JSON}" \
        2>&1 | tee "${LOG_PATH}"
    DETECTOR_EXIT_CODE=${PIPESTATUS[0]}
    if [ "${DETECTOR_EXIT_CODE}" -ne 0 ]; then
        echo "[run_benchmark_n_mix_job] detector=${DETECTOR} failed (exit ${DETECTOR_EXIT_CODE}) -- likely a cache miss (run tls-correlation-check first for this scope); continuing with remaining detectors" >&2
        OVERALL_EXIT_CODE=1
        continue
    fi
    PART_FILES+=("${PART_JSON}")

    # Acceptance-criterion warning (non-fatal, NOT a gate -- the CLI itself exits 0 either way):
    # a large n_rows_no_n_data relative to n_rows_total is the signature of a broken star-cache/
    # sector join, and would otherwise upload a silently-degenerate report. Checked on the
    # overall scope, as a smoke signal for a human reading the log. Roadmap 6.0.8 replaced the old
    # two-basis ("nominal"/"gap-corrected") report shape with a single-basis N_eff report -- there
    # is now one "overall" key at the report's top level, not one per basis.
    python - "${PART_JSON}" "${DETECTOR}" <<'PYEOF' || true
import json
import sys

path, detector = sys.argv[1:3]
with open(path) as f:
    report = json.load(f)
overall = report["overall"]
total = overall["n_rows_total"]
no_n_data = overall["n_rows_no_n_data"]
if total == 0:
    print(f"[run_benchmark_n_mix_job] WARNING detector={detector}: n_rows_total=0 -- empty scope, report is not meaningful")
elif no_n_data / total > 0.2:
    print(
        f"[run_benchmark_n_mix_job] WARNING detector={detector}: n_rows_no_n_data={no_n_data}/"
        f"{total} ({no_n_data / total:.1%}) -- likely a broken star-cache/sector join, treat this "
        "report's few-transit share with suspicion"
    )
else:
    print(
        f"[run_benchmark_n_mix_job] detector={detector}: coverage OK "
        f"({total - no_n_data}/{total} rows have transit-count data)"
    )
PYEOF
done

# --- 6. Merge the parts into one report, stamped with the environment it was measured in --------
python - "${RESULT_JSON_PATH}" "${NMIX_RUN_ID}" "${FUNNEL_CONFIG}" "${DATASET_MANIFEST}" "${NMIX_SEED}" "${NMIX_Q}" "${PART_FILES[@]:-}" <<'PYEOF'
import json
import os
import subprocess
import sys

out_path, run_id, funnel_config, dataset_manifest, seed, q = sys.argv[1:7]
parts = [p for p in sys.argv[7:] if p]

reports = {}
for path in parts:
    try:
        with open(path) as f:
            report = json.load(f)
        reports[report.get("detector_name", os.path.basename(path))] = report
    except (OSError, json.JSONDecodeError) as exc:
        reports[path] = {"error": f"could not read {path}: {exc}"}

try:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10
    ).stdout.strip()
except Exception:
    commit = ""

# Explicit status field: a reader of this artifact must not have to infer "did every detector
# fail" from an empty `reports_by_detector` dict looking identical to a genuinely empty scope
# (found by /code-review) -- "all_detectors_failed" makes a total-failure run self-describing
# rather than indistinguishable from a real (if degenerate) result on inspection alone.
status = "all_detectors_failed" if not reports else "ok"

envelope = {
    "nmix_run_id": run_id,
    "status": status,
    "environment": {
        "railway_deployment_id": os.environ.get("RAILWAY_DEPLOYMENT_ID", ""),
        "railway_git_commit_sha": os.environ.get("RAILWAY_GIT_COMMIT_SHA", "") or commit,
        "funnel_config": funnel_config,
        "dataset_manifest": dataset_manifest,
        "seed": seed,
        "q": q,
        "detectors_requested": os.environ.get("NMIX_DETECTORS", ""),
    },
    "reports_by_detector": reports,
}
with open(out_path, "w") as f:
    json.dump(envelope, f, indent=2, default=str)
print(f"[run_benchmark_n_mix_job] merged report written to {out_path} (status={status})")
if status != "ok":
    print(
        "[run_benchmark_n_mix_job] WARNING: every detector failed -- this artifact carries no "
        "usable report, see the uploaded per-detector logs for the cache-miss/failure reason",
        file=sys.stderr,
    )
PYEOF

# --- 7. Upload report + logs to NMIX_RESULTS_TAG, never to evolve-state -------------------------
ensure_release_exists "${NMIX_RESULTS_TAG}" \
    "Few-transit population-mix reports (scripts/run_benchmark_n_mix_job.sh, RUN_MODE=benchmark-n-mix)" \
    "run_benchmark_n_mix_job"

UPLOAD_FILES=("${RESULT_JSON_PATH}")
for DETECTOR in ${NMIX_DETECTORS}; do
    LOG_PATH="/tmp/nmix-${DETECTOR}-${NMIX_RUN_ID}.log"
    if [ -f "${LOG_PATH}" ]; then
        UPLOAD_FILES+=("${LOG_PATH}")
    fi
done

echo "[run_benchmark_n_mix_job] uploading report + logs to ${NMIX_RESULTS_TAG}"
if ! gh release upload "${NMIX_RESULTS_TAG}" "${UPLOAD_FILES[@]}" -R "${STATE_REPO}" --clobber; then
    echo "[run_benchmark_n_mix_job] report upload FAILED -- this run's measurement may be lost" >&2
    OVERALL_EXIT_CODE=1
fi

# No RUN_MODE reset here -- manual, see this script's header and docs/RAILWAY_JOBS.md.
exit "${OVERALL_EXIT_CODE}"
