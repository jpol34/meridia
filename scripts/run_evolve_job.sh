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
# Deliberately NOT `:?` here. This script is the single entrypoint for six RUN_MODEs, and only
# some of them need a dataset manifest: `build-baseline-seed` works purely from an existing
# evolve.db and never reads one (its documented procedure in docs/RAILWAY_JOBS.md sets
# STATE_REPO/SEED_ASSET/SEED_SCOPE_KEY and nothing else), and `noop` -- the shipped default, whose
# entire job is to prove the image boots -- needs nothing at all. Requiring it up here killed both
# at line 19 with a misleading error before the RUN_MODE dispatch below was ever reached. The
# requirement is enforced after dispatch, for the evolve path only; the modes that DO need it
# (`replay`, `benchmark`, `build-star-cache`) each re-read it from the environment and enforce it
# themselves, since `exec bash` passes the environment, not this script's shell variables.
DATASET_MANIFEST="${DATASET_MANIFEST:-}"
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
# max_concurrent_evaluations_per_candidate and is untouched here. Safe to vary: the baseline pass
# collects results in submission order and carries no wall-clock timeout, so its output is
# invariant to worker count (see baseline_benchmark.run_baseline_benchmark and
# loop._baseline_control_rows).
#
# DEFAULTS TO EMPTY, i.e. the --workers flag is OMITTED entirely below. It used to hardcode 32,
# which meant this script always overrode `evolve`'s own sizing -- the very thing that made the
# auto-detection path unreachable. `evolve --workers` now defaults to None, which reaches
# evolution/concurrency.py::resolve_concurrency as `baseline_workers_override=None`.
#
# IMPORTANT: under the shipped `cpu_scaling.mode: fixed` (every shipped config, see
# budgets.railway.yaml), that does NOT derive from the container's cgroup-aware CPU budget --
# fixed mode never reads CpuBudget at all (see concurrency.py's own docstring/tests for why). It
# falls back to `os.cpu_count() or 4` instead, which is the HOST's core count, not the plan's vCPU
# limit -- the same distinction the "CPU inventory" log line below exists to make visible. The
# cgroup-aware auto-detected value only applies once `cpu_scaling.mode: auto` is actually flipped
# (gated on the RUN_MODE=benchmark sweep, see that config's own comment). Set EVOLVE_WORKERS to
# pin an explicit value regardless of mode; the startup "CPU inventory" log line prints
# os.cpu_count() alongside both the detected budget and the resolved widths, so any mismatch is
# visible in the deploy log either way.
EVOLVE_WORKERS="${EVOLVE_WORKERS:-}"
EVOLVE_EXTRA_ARGS="${EVOLVE_EXTRA_ARGS:-}"
STATE_REPO="${STATE_REPO:?STATE_REPO env var is required (owner/repo)}"
STATE_RELEASE_TAG="${STATE_RELEASE_TAG:-evolve-state}"
STATE_ASSET="${STATE_ASSET:-evolve-state.tar.gz}"
# --- READ-ONLY asset slots (see scripts/lib_read_only_assets.sh) --------------------------------
# Both default to EMPTY, i.e. the mechanisms are inert until an operator names an asset. Neither
# is ever uploaded to; STATE_ASSET above is the only read-write slot in this script.
# P2-1: prebuilt MAST FITS cache. Replaces ~3 min of live MAST fetching. Self-healing -- prewarm
# still runs unconditionally below, so stale/partial/absent costs at most the old behavior.
STAR_CACHE_RELEASE_TAG="${STAR_CACHE_RELEASE_TAG:-star-cache}"
STAR_CACHE_ASSET="${STAR_CACHE_ASSET:-}"
# P2-2: baseline_cache-only seed. Skips the ~7 min generation-0 baseline pass. NOT self-healing --
# see the download helper's comment for why this one fails hard.
SEED_RELEASE_TAG="${SEED_RELEASE_TAG:-baseline-seed}"
SEED_ASSET="${SEED_ASSET:-}"
SNAPSHOT_INTERVAL_SECONDS="${SNAPSHOT_INTERVAL_SECONDS:-600}"
SERVE_PORT="${SERVE_PORT:-8000}"
RUN_MODE="${RUN_MODE:-noop}"

# Read-only asset helpers (download_star_cache_asset, download_seed_asset). Sourced, not exec'd:
# they need this script's CACHE_DIR/STATE_REPO and are deliberately download-only -- there is no
# upload counterpart in that file, by design.
# shellcheck source=scripts/lib_read_only_assets.sh
. "$(dirname "$0")/lib_read_only_assets.sh"

# MERIDIA_CPU_BUDGET / MERIDIA_CPU_SCALING are read straight from os.environ by the process (see
# src/meridia/utils/cpu.py and src/meridia/evolution/concurrency.py), so they need no plumbing
# here beyond NOT being clobbered -- this script scrubs nothing and `exec bash` above passes the
# whole environment through to the other RUN_MODE scripts. Echoed so a stray Railway service
# variable is visible in the deploy log before the run rather than only in evolve's own startup
# line; "unset" is the normal, intended state for both.
echo "[run_evolve_job] starting: generations=${EVOLVE_GENERATIONS} population=${EVOLVE_POPULATION} model=${EVOLVE_MODEL} workers=${EVOLVE_WORKERS:-auto-detect} run_mode=${RUN_MODE} MERIDIA_CPU_BUDGET=${MERIDIA_CPU_BUDGET:-unset} MERIDIA_CPU_SCALING=${MERIDIA_CPU_SCALING:-unset}"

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

# Six more dispatch modes, all sharing `replay`'s central safety property: ZERO LLM calls, so
# Anthropic spend is exactly $0.00 and they bill Railway compute only.
#   benchmark            -- scripts/benchmark_eval_throughput.py inside the real container. The
#                            only way to answer "does this change move how many evals cross the
#                            20s sandbox timeout" for the machine that actually runs the gate.
#   build-star-cache     -- publish the P2-1 read-only FITS cache asset.
#   build-baseline-seed  -- publish the P2-2 read-only baseline_cache seed asset.
#   tls-correlation-check-- Phase A diagnostic (docs/ROADMAP.md, PR #108): measure BLS-rank vs
#                            TLS-rank correlation on the validation split. Unlike the other two
#                            build modes, this DOES write back to STATE_RELEASE_TAG -- see
#                            run_tls_correlation_job.sh's header for why.
#   quality-gap-check    -- diagnostic (PR #110): measure this pipeline's real cadence-exclusion
#                            overlap with injected transit windows. Also writes back to
#                            STATE_RELEASE_TAG, same reasoning as tls-correlation-check.
#   gap-recall-impact    -- diagnostic (PR #112): measure how much recall would shift if
#                            gap-affected items were excluded/down-weighted from scoring. Reads
#                            already-cached rows only -- expect seconds to low minutes, not hours.
#                            Also writes back to STATE_RELEASE_TAG.
#   benchmark-n-mix      -- diagnostic (roadmap 6.0.4): report the benchmark's own population mix
#                            by observed-transit count (few-transit N<=2 share vs N>=3, plus
#                            per-bucket recovery rate). Reads already-cached rows only, same
#                            per-star FITS/clean_light_curve cost as gap-recall-impact. UNLIKE
#                            gap-recall-impact, NEVER writes back to STATE_RELEASE_TAG -- the
#                            computation itself has no store writes at all, so this mode instead
#                            persists a JSON report to its own NMIX_RESULTS_TAG, same pattern as
#                            RUN_MODE=benchmark's BENCHMARK_RESULTS_TAG.
# The two build modes must run in a container because CacheManifestEntry.local_path is absolute
# and float scores can differ in their last digits across architectures.
if [ "${RUN_MODE}" = "benchmark" ]; then
    echo "[run_evolve_job] RUN_MODE='benchmark' -- dispatching to run_benchmark_job.sh (zero LLM calls)"
    exec bash "$(dirname "$0")/run_benchmark_job.sh"
fi

if [ "${RUN_MODE}" = "build-star-cache" ]; then
    echo "[run_evolve_job] RUN_MODE='build-star-cache' -- dispatching to build_star_cache_asset.sh (zero LLM calls)"
    exec bash "$(dirname "$0")/build_star_cache_asset.sh"
fi

if [ "${RUN_MODE}" = "build-baseline-seed" ]; then
    echo "[run_evolve_job] RUN_MODE='build-baseline-seed' -- dispatching to build_baseline_seed_asset.sh (zero LLM calls)"
    exec bash "$(dirname "$0")/build_baseline_seed_asset.sh"
fi

if [ "${RUN_MODE}" = "tls-correlation-check" ]; then
    echo "[run_evolve_job] RUN_MODE='tls-correlation-check' -- dispatching to run_tls_correlation_job.sh (zero LLM calls, Phase A diagnostic, PR #108)"
    exec bash "$(dirname "$0")/run_tls_correlation_job.sh"
fi

if [ "${RUN_MODE}" = "quality-gap-check" ]; then
    echo "[run_evolve_job] RUN_MODE='quality-gap-check' -- dispatching to run_quality_gap_check_job.sh (zero LLM calls, diagnostic, PR #110)"
    exec bash "$(dirname "$0")/run_quality_gap_check_job.sh"
fi

if [ "${RUN_MODE}" = "gap-recall-impact" ]; then
    echo "[run_evolve_job] RUN_MODE='gap-recall-impact' -- dispatching to run_gap_recall_impact_job.sh (zero LLM calls, diagnostic, PR #112)"
    exec bash "$(dirname "$0")/run_gap_recall_impact_job.sh"
fi

if [ "${RUN_MODE}" = "benchmark-n-mix" ]; then
    echo "[run_evolve_job] RUN_MODE='benchmark-n-mix' -- dispatching to run_benchmark_n_mix_job.sh (zero LLM calls, diagnostic, roadmap 6.0.4)"
    exec bash "$(dirname "$0")/run_benchmark_n_mix_job.sh"
fi

if [ "${RUN_MODE}" != "evolve" ]; then
    echo "[run_evolve_job] RUN_MODE='${RUN_MODE}' (not one of: evolve, replay, benchmark, build-star-cache, build-baseline-seed, tls-correlation-check, quality-gap-check, gap-recall-impact, benchmark-n-mix) -- this deployment only verifies the image boots; exiting without running evolve or spending any API budget. Set RUN_MODE=evolve to run a real evolve job."
    exit 0
fi

# --- 1. Fail fast on missing run parameters and auth --------------------------------------------
# DATASET_MANIFEST is required by THIS mode only -- see its assignment above for why the check
# lives after the dispatch block rather than with the other defaults.
: "${DATASET_MANIFEST:?DATASET_MANIFEST env var is required for RUN_MODE=evolve (path under CACHE_DIR)}"
: "${ANTHROPIC_API_KEY:?ANTHROPIC_API_KEY env var is required}"
# `|| exit 1` is load-bearing: this script is deliberately NOT `set -e` (see the header), so a
# helper returning non-zero would otherwise be ignored and the run would proceed unauthenticated.
require_gh_auth "run_evolve_job" || exit 1

# --- 1b. Refuse to run if the read-only seed slot has been aimed at the read-write state slot ---
# Checked here, before any download, in addition to the identical guard inside upload_state():
# failing at startup costs nothing, whereas the upload_state() guard only fires ~10 minutes in,
# after the arm has already been paid for. Same condition, two very different moments.
if [ -n "${SEED_ASSET}" ] && [ "${STATE_ASSET}" = "${SEED_ASSET}" ]; then
    echo "[run_evolve_job] FATAL: STATE_ASSET and SEED_ASSET are both '${STATE_ASSET}'. STATE_ASSET is a read-write, self-clobbering slot (re-uploaded with --clobber every ${SNAPSHOT_INTERVAL_SECONDS}s and on exit) -- this arm's full run DB would overwrite the seed within minutes, and the next gate seeding from that name would silently receive a contaminated DB. Refusing to start." >&2
    exit 1
fi

# --- 2. Download prior state, if any ------------------------------------------------------------
mkdir -p "${CACHE_DIR}"
STATE_FOUND=0
# Download + extract + WAL/SHM strip, shared with the other job scripts (see the lib's own
# comment on why the strip must not be a per-script copy).
download_and_extract_state "${STATE_RELEASE_TAG}" "${STATE_ASSET}" "${CACHE_DIR}" "run_evolve_job"
STATE_DOWNLOAD_STATUS=$?
if [ "${STATE_DOWNLOAD_STATUS}" = "0" ]; then
    STATE_FOUND=1
elif [ "${STATE_DOWNLOAD_STATUS}" = "2" ]; then
    echo "[run_evolve_job] prior state downloaded but could not be extracted -- refusing to start cold against a half-extracted DB" >&2
    exit 1
else
    if grep -qi "release not found\|no release found\|404\|no assets match" /tmp/gh_download.log; then
        echo "[run_evolve_job] no prior state release found -- starting cold"
    else
        echo "[run_evolve_job] gh release download failed unexpectedly:" >&2
        cat /tmp/gh_download.log >&2
        exit 1
    fi
fi

# --- 2b. READ-ONLY asset slots: prebuilt star cache, and the baseline_cache seed -----------------
# Separate steps from the state download above, and neither is ever uploaded back. Grep-checkable
# property: ${STAR_CACHE_ASSET} and ${SEED_ASSET} appear in this script only via the sourced
# download helpers and never in any `gh release upload` command.
download_star_cache_asset

# The seed applies only on a COLD start. If prior state was found, that DB is the run's own
# history and wins -- merging a foreign baseline under a resumed arm would be a different and
# much worse operation than seeding a fresh one. Skipping is announced, never silent, because an
# operator who set SEED_ASSET expects a seeded arm and needs to know they did not get one.
if [ -n "${SEED_ASSET}" ]; then
    if [ "${STATE_FOUND}" = "1" ]; then
        echo "[run_evolve_job] SEED_ASSET=${SEED_ASSET} is set, but prior STATE_ASSET state was found -- NOT seeding. An existing run DB wins; the seed is only applied to a cold start."
    else
        if ! download_seed_asset "${CACHE_DIR}/experiments/evolve.db"; then
            echo "[run_evolve_job] baseline seed could not be installed -- aborting before spending any API budget. (Unset SEED_ASSET to run this arm unseeded, which is a different arm than the one that was requested.)" >&2
            exit 1
        fi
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
#
# STATE_ASSET is the ONLY read-write slot in this script, and it self-clobbers: this function
# uploads to the same name with --clobber, on a 600s timer and again on exit. The guard below is
# what keeps that from ever being pointed at a read-only slot. It is enforced in code rather than
# by convention because the failure is silent and delayed: the seed would be overwritten ~10
# minutes into an arm, and only the NEXT gate -- seeding from a now-contaminated full DB -- would
# show the damage, post-hoc, after both runs were paid for.
upload_state() {
    if [ -n "${SEED_ASSET}" ] && [ "${STATE_ASSET}" = "${SEED_ASSET}" ]; then
        echo "[run_evolve_job] FATAL: refusing to upload -- STATE_ASSET equals SEED_ASSET ('${STATE_ASSET}'). SEED_ASSET is a read-only slot; uploading this run's DB over it would silently contaminate every future gate that seeds from it." >&2
        return 1
    fi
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

# Omitted entirely when EVOLVE_WORKERS is unset/empty, so `evolve --workers` keeps its own None
# default and auto-detects. Passing `--workers ""` instead would be a parse error, and passing a
# hardcoded number would defeat the detection this exists to enable.
WORKERS_FLAG=""
if [ -n "${EVOLVE_WORKERS}" ]; then
    WORKERS_FLAG="--workers ${EVOLVE_WORKERS}"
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
    ${WORKERS_FLAG} \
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

# --- 9. Stop the sidecar ---------------------------------------------------------------------
kill "${SERVE_PID}" 2>/dev/null

# --- 10. Self-clear RUN_MODE back to noop, best-effort ------------------------------------------
# Uses `railway variables --set ... --skip-deploys`, NOT a plain --set: --skip-deploys updates the
# stored variable without booting a new deployment, so there is no race with this container's own
# exit (the earlier rejected design -- see git history / RAILWAY_JOBS.md -- used a plain --set,
# which triggers a redeploy that could race-kill the container mid-exit). State is already
# durably uploaded by this point (step 7/8, above), so even a failure here costs nothing but a
# manual RUN_MODE reset before the next deliberate trigger.
reset_run_mode_noop "run_evolve_job"

exit "${EVOLVE_EXIT_CODE}"
