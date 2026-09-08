#!/usr/bin/env bash
# Shared shell helpers for this repo's READ-ONLY release-asset slots, sourced by
# scripts/run_evolve_job.sh and scripts/run_benchmark_job.sh.
#
# The distinction this file exists to enforce, because getting it wrong is silent and expensive:
#
#   STATE_ASSET is a READ-WRITE, SELF-CLOBBERING slot. run_evolve_job.sh downloads it at startup
#   and re-uploads to THE SAME NAME with --clobber every SNAPSHOT_INTERVAL_SECONDS and again on
#   exit. Anything an arm's STATE_ASSET points at gets overwritten by that arm's own run DB
#   within ~10 minutes.
#
#   The slots below (STAR_CACHE_ASSET, SEED_ASSET) are READ-ONLY. They are downloaded and never
#   uploaded. There is deliberately no upload counterpart in this file, and neither name may ever
#   appear in a `gh release upload` command in a job script. run_evolve_job.sh's upload_state()
#   additionally hard-fails if STATE_ASSET and SEED_ASSET ever name the same thing -- see there.
#
# Both helpers are no-ops when their asset variable is unset/empty, which is the shipped default:
# the mechanism is inert until an operator deliberately names an asset.

# download_star_cache_asset -- P2-1.
#
# Extracts a prebuilt MAST FITS cache (mastDownload/ + a matching manifest.json) into CACHE_DIR,
# replacing ~3 minutes of live MAST fetching with a ~40-70s download of an immutable tarball, and
# taking the live MAST dependency off the critical path.
#
# Safe because the payload is pure run-independent INPUT: FITS files are immutable MAST products
# keyed by (tic_id, resolved_sector) with their source_hash recorded, carrying no archive,
# candidate, run or baseline state of any kind. And it is SELF-HEALING: the prewarm step still
# runs unconditionally afterwards, so a stale, partial or entirely absent asset costs at most the
# time it would have cost anyway. That is why this can fail soft -- a broken download must not
# abort an arm over something the next step reconstructs.
#
# Never uploaded back. Grep the calling script for STAR_CACHE_ASSET: it must appear in exactly
# one `gh release download` and zero `gh release upload` invocations.
download_star_cache_asset() {
    local tag="${STAR_CACHE_RELEASE_TAG:-star-cache}"
    local asset="${STAR_CACHE_ASSET:-}"
    if [ -z "${asset}" ]; then
        echo "[read_only_assets] STAR_CACHE_ASSET unset -- skipping prebuilt star-cache download (prewarm will fetch from MAST as before)"
        return 0
    fi

    echo "[read_only_assets] downloading prebuilt star cache (${tag}/${asset}) -- read-only, never uploaded back"
    if ! gh release download "${tag}" -R "${STATE_REPO}" -p "${asset}" -O "/tmp/${asset}" 2>/tmp/gh_star_cache.log; then
        echo "[read_only_assets] star-cache download failed (non-fatal, prewarm will fetch from MAST):" >&2
        cat /tmp/gh_star_cache.log >&2
        return 0
    fi

    mkdir -p "${CACHE_DIR}"
    if ! tar -xzf "/tmp/${asset}" -C "${CACHE_DIR}"; then
        echo "[read_only_assets] star-cache extract failed (non-fatal, prewarm will fetch from MAST)" >&2
        return 0
    fi
    rm -f "/tmp/${asset}"
    echo "[read_only_assets] star cache extracted into ${CACHE_DIR} ($(find "${CACHE_DIR}/mastDownload" -type f 2>/dev/null | wc -l) files); prewarm still runs and will fill any gap"
    return 0
}

# download_seed_asset -- P2-2.
#
# Extracts a baseline_cache-ONLY seed DB into CACHE_DIR, priming the one cached BLS-baseline row
# for a scope so the arm skips its ~7-minute generation-0 baseline pass. See run_evolve_job.sh's
# call site and docs/RAILWAY_JOBS.md for the full contract; the load-bearing points here are:
#
#   * READ-ONLY. Downloaded, never uploaded. If this ever rode on STATE_ASSET instead, the
#     consuming arm's own full run DB would clobber the seed within ~10 minutes and the NEXT gate
#     seeding from that name would silently receive a complete, contaminated DB (resumable
#     champion fires, carry-over fires, seen_source_hashes leaks). That is why the slot is
#     separate and why upload_state() hard-fails on STATE_ASSET == SEED_ASSET.
#   * Only applied on a COLD start. If prior STATE_ASSET state was found, that DB wins and the
#     seed is skipped entirely -- a resumed arm must not have a foreign baseline merged under it.
#   * Fails HARD, unlike the star cache. A star cache is reconstructible by the very next step; a
#     wrong or half-extracted baseline is not detectable downstream and would propagate into
#     every scored candidate. Wrong here is worse than slow.
#
# `$1` is the destination DB path; the asset is expected to contain experiments/evolve.db.
download_seed_asset() {
    local db_path="$1"
    local tag="${SEED_RELEASE_TAG:-baseline-seed}"
    local asset="${SEED_ASSET:-}"
    if [ -z "${asset}" ]; then
        return 0
    fi

    echo "[read_only_assets] SEED_ASSET=${asset} set -- downloading baseline_cache seed (${tag}/${asset}), read-only, never uploaded back"
    if ! gh release download "${tag}" -R "${STATE_REPO}" -p "${asset}" -O "/tmp/${asset}" 2>/tmp/gh_seed.log; then
        echo "[read_only_assets] SEED_ASSET download FAILED -- refusing to continue. An operator explicitly asked for a seeded arm; silently running an unseeded one would produce a valid-looking arm that differs from the one that was requested." >&2
        cat /tmp/gh_seed.log >&2
        return 1
    fi

    local seed_dir="/tmp/seed_extract"
    rm -rf "${seed_dir}"
    mkdir -p "${seed_dir}"
    if ! tar -xzf "/tmp/${asset}" -C "${seed_dir}"; then
        echo "[read_only_assets] SEED_ASSET extract FAILED -- refusing to continue" >&2
        return 1
    fi

    local seed_db="${seed_dir}/experiments/evolve.db"
    if [ ! -f "${seed_db}" ]; then
        echo "[read_only_assets] SEED_ASSET did not contain experiments/evolve.db -- refusing to continue" >&2
        return 1
    fi

    # Verify the seed is what it claims to be BEFORE it is allowed anywhere near the run DB.
    # A full DB copy as a seed is explicitly inadmissible: it would carry runs/generations/
    # candidates rows, which make get_resumable_champion fire, auto-carry-over fire, and
    # seen_source_hashes leak across the A/B boundary -- contaminating the arm in ways only
    # discoverable post-hoc, after it has already been paid for.
    if ! python scripts/verify_baseline_seed.py "${seed_db}"; then
        echo "[read_only_assets] SEED_ASSET failed verification -- refusing to continue" >&2
        return 1
    fi

    mkdir -p "$(dirname "${db_path}")"
    cp "${seed_db}" "${db_path}"
    rm -rf "${seed_dir}" "/tmp/${asset}"
    echo "[read_only_assets] baseline_cache seed installed at ${db_path}"
    return 0
}
