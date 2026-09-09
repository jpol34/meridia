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
# Both asset-slot helpers are no-ops when their asset variable is unset/empty, which is the
# shipped default: the mechanism is inert until an operator deliberately names an asset.
#
# The file also holds the small sequences every job script in this repo needs verbatim (gh auth
# preflight, state download + extract + WAL/SHM strip, release-ensure-exists). They lived as
# near-identical copy-paste in four scripts; the WAL/SHM strip in particular is one of those
# copies -- and a stale WAL replayed against a downloaded DB is real corruption, not a
# theoretical risk, so "fix it in three places and miss the fourth" is the exact failure this
# consolidation removes.

# require_gh_auth <log_prefix>
#
# GH_TOKEN presence + a live `gh auth status`, checked BEFORE any compute is burned. Every job
# script does this identically; the only thing that ever differed was the log prefix.
require_gh_auth() {
    local prefix="${1:-job}"
    : "${GH_TOKEN:?GH_TOKEN env var is required}"
    if ! gh auth status >/dev/null 2>&1; then
        echo "[${prefix}] gh auth status failed -- aborting before burning any compute" >&2
        return 1
    fi
    return 0
}

# strip_sqlite_sidecars <dir_containing_experiments>
#
# Remove any evolve.db-wal / evolve.db-shm that rode along in a downloaded tarball. A downloaded
# DB should never carry them (the uploader checkpoints before tarring, and
# build_baseline_seed_asset.sh refuses to publish a tarball containing one) -- but if that step is
# ever skipped, replaying a stale WAL against this DB is real corruption. Cheap, unconditional,
# and now in ONE place. See also pull_evolve_state.ps1's matching precaution on the local side.
strip_sqlite_sidecars() {
    local root="$1"
    rm -f "${root}/experiments/evolve.db-wal" "${root}/experiments/evolve.db-shm"
}

# download_and_extract_state <tag> <asset> <dest_dir> <log_prefix> [logfile]
#
# Download one release asset and extract it into <dest_dir>, stripping SQLite sidecars afterwards.
# READ-ONLY by construction: this function contains no `gh release upload`, and callers that need
# the state purely as an input (run_benchmark_job.sh, build_star_cache_asset.sh,
# build_baseline_seed_asset.sh) can therefore be shown never to write back to STATE_RELEASE_TAG.
#
# Returns 0 on success, 1 on download failure, 2 on extract failure -- distinguished because
# run_evolve_job.sh must tell "no prior state, start cold" apart from "download broke", and reads
# the log file this writes to make that call.
download_and_extract_state() {
    local tag="$1" asset="$2" dest="$3" prefix="${4:-job}" logfile="${5:-/tmp/gh_download.log}"
    mkdir -p "${dest}"
    if ! gh release download "${tag}" -R "${STATE_REPO}" -p "${asset}" -O "/tmp/${asset}" 2>"${logfile}"; then
        return 1
    fi
    echo "[${prefix}] downloaded ${tag}/${asset}, extracting into ${dest}"
    if ! tar -xzf "/tmp/${asset}" -C "${dest}"; then
        echo "[${prefix}] extract of ${tag}/${asset} FAILED" >&2
        return 2
    fi
    strip_sqlite_sidecars "${dest}"
    return 0
}

# ensure_release_exists <tag> <notes> <log_prefix>
#
# Create a release tag on first use. `|| true` on the create is deliberate and matches every
# call site it replaces: two jobs racing the same first upload is a benign lost race, and the
# upload that follows is the step whose failure actually matters.
ensure_release_exists() {
    local tag="$1" notes="$2" prefix="${3:-job}"
    if ! gh release view "${tag}" -R "${STATE_REPO}" >/dev/null 2>&1; then
        echo "[${prefix}] creating release ${tag} (first use)"
        gh release create "${tag}" -R "${STATE_REPO}" --notes "${notes}" || true
    fi
}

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

# reset_run_mode_noop <log_prefix>
#
# Best-effort self-clear of the RUN_MODE service variable back to "noop", called as the LAST step
# of a job script, after all real work (state upload, etc.) is already durably complete. Purely
# defense-in-depth against a future stray boot replaying whatever mode was last armed -- the
# primary safeguard is that evolve-job's GitHub source should NOT be autodeploy-connected (see
# docs/RAILWAY_JOBS.md), so nothing should boot this container except a deliberate manual trigger
# in the first place.
#
# `--skip-deploys` is load-bearing, not decoration: it updates the stored variable without
# booting a new deployment, so there is no race with this container's own exit. An earlier design
# (see git history) used a plain `--set`, which DOES trigger a redeploy and could race-kill the
# container mid-exit -- that was the correct reason to reject it at the time. `--skip-deploys`
# removes that race entirely, which is what makes self-clearing safe to ship now.
#
# No-op, non-fatal, and silent-by-design when RAILWAY_TOKEN is unset (the shipped default): the
# manual "reset RUN_MODE after a run" runbook step in docs/RAILWAY_JOBS.md still applies until an
# operator deliberately provisions a scoped Railway Project Token
# (https://docs.railway.com/reference/public-api#tokens) as the RAILWAY_TOKEN service variable.
# RAILWAY_PROJECT_ID / RAILWAY_ENVIRONMENT_ID / RAILWAY_SERVICE_ID are injected automatically by
# Railway into every deployment -- not something an operator needs to set.
reset_run_mode_noop() {
    local prefix="${1:-job}"
    if [ -z "${RAILWAY_TOKEN:-}" ]; then
        echo "[${prefix}] RAILWAY_TOKEN not set -- skipping self-clear of RUN_MODE; reset it manually before the next trigger (see docs/RAILWAY_JOBS.md)"
        return 0
    fi
    if railway variable set "RUN_MODE=noop" \
        --skip-deploys \
        --project "${RAILWAY_PROJECT_ID:?RAILWAY_PROJECT_ID missing -- Railway should inject this automatically}" \
        --environment "${RAILWAY_ENVIRONMENT_ID:?RAILWAY_ENVIRONMENT_ID missing -- Railway should inject this automatically}" \
        --service "${RAILWAY_SERVICE_ID:?RAILWAY_SERVICE_ID missing -- Railway should inject this automatically}" \
        >/dev/null 2>&1; then
        echo "[${prefix}] RUN_MODE reset to noop"
    else
        echo "[${prefix}] RUN_MODE self-clear failed (non-fatal) -- reset it manually before the next trigger" >&2
    fi
    return 0
}
