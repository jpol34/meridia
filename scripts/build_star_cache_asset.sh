#!/usr/bin/env bash
# Build and publish the prebuilt MAST FITS cache release asset (P2-1).
#
# MUST RUN INSIDE A RAILWAY CONTAINER, not from a dev box. `CacheManifestEntry.local_path` is
# stored as an ABSOLUTE path, so a manifest built on Windows indexes paths the image has never
# heard of. Invoke it the same way the other job modes are invoked -- set RUN_MODE=build-star-cache
# on the evolve-job service and deploy; run_evolve_job.sh's step-0 gate `exec`s this script.
#
# What this publishes is pure INPUT: immutable MAST FITS products keyed by (tic_id,
# resolved_sector) with their source_hash recorded, plus a manifest.json pruned to exactly those
# entries. No experiments/ directory, no run DB, no archive/candidate/baseline state of any kind.
#
# The slot is READ-ONLY BY CONSTRUCTION: this script is the only thing that ever writes it, it is
# never invoked from an arm, and no arm-side code path uploads to STAR_CACHE_RELEASE_TAG. The
# consuming side (scripts/lib_read_only_assets.sh::download_star_cache_asset) downloads and never
# uploads, and prewarm still runs unconditionally afterwards, so a stale or partial asset is
# self-healing rather than a correctness risk.
#
# Rebuild it whenever the dataset manifest's star set changes. It is content-addressed by nothing
# -- if the star set changes and the asset does not, the missing stars simply get fetched from
# MAST by prewarm, which is the old behavior, not a failure.
set -uo pipefail

CACHE_DIR="${CACHE_DIR:-.cache/meridia}"
DATASET_MANIFEST="${DATASET_MANIFEST:?DATASET_MANIFEST env var is required (path under CACHE_DIR)}"
STATE_REPO="${STATE_REPO:?STATE_REPO env var is required (owner/repo)}"
STATE_RELEASE_TAG="${STATE_RELEASE_TAG:-evolve-state}"
STATE_ASSET="${STATE_ASSET:-evolve-state.tar.gz}"
STAR_CACHE_RELEASE_TAG="${STAR_CACHE_RELEASE_TAG:-star-cache}"
# No default: naming the asset is an explicit act, and the name should carry the star set it was
# built for (e.g. star-cache-smoke-v1.tar.gz) so a manifest change and a stale asset cannot be
# confused for each other.
STAR_CACHE_ASSET="${STAR_CACHE_ASSET:?STAR_CACHE_ASSET env var is required (e.g. star-cache-smoke-v1.tar.gz)}"
STAR_CACHE_SPLITS="${STAR_CACHE_SPLITS:-dev,validation}"

echo "[build_star_cache] building ${STAR_CACHE_RELEASE_TAG}/${STAR_CACHE_ASSET} from ${DATASET_MANIFEST} (splits=${STAR_CACHE_SPLITS})"

: "${GH_TOKEN:?GH_TOKEN env var is required}"
if ! gh auth status >/dev/null 2>&1; then
    echo "[build_star_cache] gh auth status failed -- aborting" >&2
    exit 1
fi

# --- 1. Get the dataset manifest (it lives in the state asset's datasets/ dir) ------------------
# Read-only: this script never uploads to STATE_RELEASE_TAG.
mkdir -p "${CACHE_DIR}"
if [ ! -f "${CACHE_DIR}/${DATASET_MANIFEST}" ]; then
    if gh release download "${STATE_RELEASE_TAG}" -R "${STATE_REPO}" -p "${STATE_ASSET}" -O "/tmp/${STATE_ASSET}" 2>/tmp/gh_download.log; then
        tar -xzf "/tmp/${STATE_ASSET}" -C "${CACHE_DIR}"
        rm -f "${CACHE_DIR}/experiments/evolve.db-wal" "${CACHE_DIR}/experiments/evolve.db-shm"
    else
        echo "[build_star_cache] could not obtain the dataset manifest" >&2
        cat /tmp/gh_download.log >&2
        exit 1
    fi
fi

# --- 2. Fully warm the cache -- a partial asset is worse than none ------------------------------
echo "[build_star_cache] pre-warming the star cache before snapshotting it"
python scripts/prewarm_star_cache.py "${CACHE_DIR}/${DATASET_MANIFEST}" "${CACHE_DIR}" --splits "${STAR_CACHE_SPLITS}"
PREWARM_EXIT_CODE=$?
if [ "${PREWARM_EXIT_CODE}" -ne 0 ]; then
    echo "[build_star_cache] prewarm failed (exit ${PREWARM_EXIT_CODE}) -- refusing to publish an incomplete cache asset" >&2
    exit "${PREWARM_EXIT_CODE}"
fi

# --- 3. Prune the manifest to this dataset's stars and list the files to ship -------------------
PRUNED_MANIFEST="/tmp/star_cache_manifest.json"
FILELIST="/tmp/star_cache_files.txt"
BUILD_OUTPUT=$(python scripts/build_star_cache_asset.py \
    --dataset-manifest "${CACHE_DIR}/${DATASET_MANIFEST}" \
    --cache-dir "${CACHE_DIR}" \
    --out-manifest "${PRUNED_MANIFEST}" \
    --out-filelist "${FILELIST}" \
    --splits "${STAR_CACHE_SPLITS}")
BUILD_STATUS=$?
echo "${BUILD_OUTPUT}" | sed 's/^/[build_star_cache] /'
if [ ${BUILD_STATUS} -ne 0 ]; then
    echo "[build_star_cache] manifest pruning failed -- not publishing" >&2
    exit ${BUILD_STATUS}
fi

# --- 4. Tar: the listed FITS files, plus the pruned manifest AS manifest.json -------------------
# Staged so the pruned manifest lands at the archive root under its real name without disturbing
# the live CACHE_DIR/manifest.json this container is still using.
STAGE_DIR="/tmp/star_cache_stage"
rm -rf "${STAGE_DIR}"
mkdir -p "${STAGE_DIR}"
cp "${PRUNED_MANIFEST}" "${STAGE_DIR}/manifest.json"

TARBALL="/tmp/${STAR_CACHE_ASSET}"
if ! tar -czf "${TARBALL}" -C "${STAGE_DIR}" manifest.json -C "${CACHE_DIR}" -T "${FILELIST}"; then
    echo "[build_star_cache] tar failed -- not publishing" >&2
    exit 1
fi
echo "[build_star_cache] tarball size: $(du -h "${TARBALL}" | cut -f1)"

# --- 5. Sanity-check the tarball before it is published -----------------------------------------
# Cheap, and it is the only chance to catch a run-state leak before an asset that looks like pure
# input starts being trusted as such by every future arm.
if tar -tzf "${TARBALL}" | grep -qE '^experiments/|(^|/)evolve\.db'; then
    echo "[build_star_cache] REFUSING TO PUBLISH: tarball contains run state (experiments/ or evolve.db). This slot is for immutable MAST input only." >&2
    exit 1
fi
echo "[build_star_cache] tarball contents check passed (no run state); $(tar -tzf "${TARBALL}" | wc -l) entries"

# --- 6. Publish -----------------------------------------------------------------------------------
if ! gh release view "${STAR_CACHE_RELEASE_TAG}" -R "${STATE_REPO}" >/dev/null 2>&1; then
    echo "[build_star_cache] creating release ${STAR_CACHE_RELEASE_TAG} (first use)"
    gh release create "${STAR_CACHE_RELEASE_TAG}" -R "${STATE_REPO}" --notes "Prebuilt MAST FITS cache assets (scripts/build_star_cache_asset.sh). Read-only: consumed by run_evolve_job.sh, never uploaded to by an arm." || true
fi

echo "[build_star_cache] uploading ${STAR_CACHE_ASSET} to ${STAR_CACHE_RELEASE_TAG}"
if ! gh release upload "${STAR_CACHE_RELEASE_TAG}" "${TARBALL}" -R "${STATE_REPO}" --clobber; then
    echo "[build_star_cache] upload FAILED" >&2
    exit 1
fi

echo "[build_star_cache] done. Set STAR_CACHE_ASSET=${STAR_CACHE_ASSET} on the evolve-job service to have arms consume it."
exit 0
