#!/usr/bin/env bash
# Build and publish a baseline_cache-only seed asset (P2-2).
#
# MUST RUN INSIDE A RAILWAY CONTAINER, against a completed arm's evolve.db. Float scores can
# differ in their last digits across architectures, so a seed generated on a Windows dev box is
# not the value the consuming arms would have computed -- which defeats the entire point, since
# the seed's justification is that it equals what the arm would have produced anyway.
#
# Invoke it like the other job modes: set RUN_MODE=build-baseline-seed on the evolve-job service
# and deploy; run_evolve_job.sh's step-0 gate `exec`s this script.
#
# THE SLOT IS READ-ONLY AND MUST NEVER BE STATE_ASSET. STATE_ASSET is downloaded at arm start and
# re-uploaded to the SAME NAME with --clobber every SNAPSHOT_INTERVAL_SECONDS and on exit. Point
# an arm's STATE_ASSET at a seed name and that arm's full run DB overwrites the seed within ~10
# minutes; the next gate seeding from that name then silently receives a complete, contaminated
# DB. Defences, all three of them:
#   1. run_evolve_job.sh's upload_state() hard-fails if STATE_ASSET == SEED_ASSET.
#   2. This publishes under SEED_RELEASE_TAG, a different tag from STATE_RELEASE_TAG.
#   3. No job script contains a `gh release upload` naming SEED_ASSET -- grep-checkable.
#
# BEFORE PUBLISHING ANYTHING, the P3-1 parallel-vs-serial equality check must have passed ON
# RAILWAY. A seed asset freezes the output of the (now parallel) baseline path and is reusable
# across every gate sharing the same manifest, --seed and funnel config -- so a wrong baseline
# frozen here propagates to every one of them. A local Windows equality pass is not evidence for
# the 32-vCPU container.
set -uo pipefail

CACHE_DIR="${CACHE_DIR:-.cache/meridia}"
STATE_REPO="${STATE_REPO:?STATE_REPO env var is required (owner/repo)}"
STATE_RELEASE_TAG="${STATE_RELEASE_TAG:-evolve-state}"
STATE_ASSET="${STATE_ASSET:-evolve-state.tar.gz}"
SEED_RELEASE_TAG="${SEED_RELEASE_TAG:-baseline-seed}"
# No default: naming the asset is an explicit act, and the name should identify the scope it was
# built for (e.g. baseline-seed-smoke-seed42-v1.tar.gz).
SEED_ASSET="${SEED_ASSET:?SEED_ASSET env var is required (e.g. baseline-seed-smoke-seed42-v1.tar.gz)}"
# The baseline scope key to extract: manifest_hash:seed:funnel_config_hash. Leave unset to have
# this script list what the source DB contains and exit without publishing.
SEED_SCOPE_KEY="${SEED_SCOPE_KEY:-}"

echo "[build_baseline_seed] source=${STATE_RELEASE_TAG}/${STATE_ASSET} target=${SEED_RELEASE_TAG}/${SEED_ASSET}"

if [ "${STATE_RELEASE_TAG}/${STATE_ASSET}" = "${SEED_RELEASE_TAG}/${SEED_ASSET}" ]; then
    echo "[build_baseline_seed] REFUSING: SEED_ASSET names the same slot as STATE_ASSET. The seed slot is read-only and the state slot self-clobbers; they must never be the same object." >&2
    exit 1
fi

# Shared job-script helpers (require_gh_auth, download_and_extract_state, ensure_release_exists).
# This script names no read-only ASSET slot of its own -- it is the producer of one -- but the
# sequences it needs are the same ones every other job script needs, and keeping them in one file
# is what stops a future fix (corrupt-tarball handling, WAL-cleanup logic) from being applied to
# three of four copies.
# shellcheck source=scripts/lib_read_only_assets.sh
. "$(dirname "$0")/lib_read_only_assets.sh"

require_gh_auth "build_baseline_seed" || exit 1

# --- 1. Download the source run's state, READ-ONLY ----------------------------------------------
SRC_DIR="/tmp/seed_source"
rm -rf "${SRC_DIR}"
if ! download_and_extract_state "${STATE_RELEASE_TAG}" "${STATE_ASSET}" "${SRC_DIR}" "build_baseline_seed"; then
    echo "[build_baseline_seed] could not obtain the source state asset" >&2
    cat /tmp/gh_download.log >&2
    exit 1
fi

SRC_DB="${SRC_DIR}/experiments/evolve.db"
if [ ! -f "${SRC_DB}" ]; then
    echo "[build_baseline_seed] downloaded state contains no experiments/evolve.db" >&2
    exit 1
fi

# --- 2. With no scope key, just report what is available and stop --------------------------------
if [ -z "${SEED_SCOPE_KEY}" ]; then
    echo "[build_baseline_seed] SEED_SCOPE_KEY unset -- listing available baseline_cache scope keys and exiting WITHOUT publishing:"
    python scripts/extract_baseline_cache.py "${SRC_DB}" --list | sed 's/^/[build_baseline_seed]   /'
    exit 0
fi

# --- 3. Extract exactly one baseline_cache row into a fresh schema -------------------------------
STAGE_DIR="/tmp/seed_stage"
rm -rf "${STAGE_DIR}"
mkdir -p "${STAGE_DIR}/experiments"
OUT_DB="${STAGE_DIR}/experiments/evolve.db"

if ! python scripts/extract_baseline_cache.py "${SRC_DB}" "${SEED_SCOPE_KEY}" "${OUT_DB}"; then
    echo "[build_baseline_seed] extraction failed -- not publishing" >&2
    exit 1
fi

# --- 4. Verify before publishing (the same check the consuming side re-runs) ---------------------
if ! python scripts/verify_baseline_seed.py "${OUT_DB}" --expect-scope-key "${SEED_SCOPE_KEY}"; then
    echo "[build_baseline_seed] seed verification failed -- not publishing" >&2
    exit 1
fi

# --- 5. Tar and re-verify the tarball's contents -------------------------------------------------
# Only experiments/ goes in. datasets/ deliberately does NOT: the consuming arm already gets its
# dataset manifest from STATE_ASSET, and shipping a second copy here would create two sources of
# truth for the manifest whose hash is half the scope key.
TARBALL="/tmp/${SEED_ASSET}"
if ! tar -czf "${TARBALL}" -C "${STAGE_DIR}" experiments; then
    echo "[build_baseline_seed] tar failed -- not publishing" >&2
    exit 1
fi

echo "[build_baseline_seed] tarball contents:"
tar -tzf "${TARBALL}" | sed 's/^/[build_baseline_seed]   /'
if tar -tzf "${TARBALL}" | grep -qE 'evolve\.db-(wal|shm)$'; then
    echo "[build_baseline_seed] REFUSING TO PUBLISH: tarball carries a WAL/SHM sidecar. Replaying a stale WAL against this DB is real corruption." >&2
    exit 1
fi

# --- 6. Publish ------------------------------------------------------------------------------------
ensure_release_exists "${SEED_RELEASE_TAG}" \
    "READ-ONLY baseline_cache seed assets (scripts/build_baseline_seed_asset.sh). Consumed via SEED_ASSET; never uploaded to by an arm. Do NOT point STATE_ASSET at anything on this tag." \
    "build_baseline_seed"

echo "[build_baseline_seed] uploading ${SEED_ASSET} to ${SEED_RELEASE_TAG}"
if ! gh release upload "${SEED_RELEASE_TAG}" "${TARBALL}" -R "${STATE_REPO}" --clobber; then
    echo "[build_baseline_seed] upload FAILED" >&2
    exit 1
fi

echo "[build_baseline_seed] done."
echo "[build_baseline_seed] Rollout per the plan: seed ONE arm first (arm A computes cold), and compare the two arms' 'baseline F(q=...)' log lines for EXACT equality before seeding both arms on later gates."
echo "[build_baseline_seed] After the seeded arm finishes, re-download ${SEED_ASSET} and confirm its checksum is unchanged -- that is the direct check that nothing wrote to the read-only slot."
exit 0
