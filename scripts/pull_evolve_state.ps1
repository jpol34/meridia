<#
.SYNOPSIS
    Syncs evolve.db (+ datasets) back from the `evolve-job` Railway run's GitHub Release asset
    into the local cache dir, so local `watch` / `analyze-run` / dashboard resume working against
    the remote run's results.

.DESCRIPTION
    A whole-DB replace has real failure modes done by hand -- this scripts the safe order:
    refuse if something local looks to be using the DB, back up before touching anything,
    download, delete any stale local WAL/SHM (a stale WAL replayed against a freshly-extracted
    DB is real corruption, not theoretical -- see store.py's WAL-mode `wal_checkpoint(TRUNCATE)`
    usage), then extract.

.PARAMETER CacheDir
    Local cache directory (default: .cache/transitforge).

.PARAMETER StateRepo
    GitHub repo the state release lives in, "owner/repo" (default: jpol34/transitforge).

.PARAMETER ReleaseTag
    Release tag to pull from (default: evolve-state).

.PARAMETER Asset
    Release asset filename (default: evolve-state.tar.gz).
#>
param(
    [string]$CacheDir = ".cache/transitforge",
    [string]$StateRepo = "jpol34/transitforge",
    [string]$ReleaseTag = "evolve-state",
    [string]$Asset = "evolve-state.tar.gz"
)

$ErrorActionPreference = "Stop"

$dbPath = Join-Path $CacheDir "experiments/evolve.db"
$walPath = "$dbPath-wal"
$shmPath = "$dbPath-shm"

# --- 1. Refuse if something local looks to be using the DB --------------------------------------
if (Test-Path $walPath) {
    $walAge = (Get-Date) - (Get-Item $walPath).LastWriteTime
    if ($walAge.TotalSeconds -lt 30) {
        Write-Error "evolve.db-wal was modified $([int]$walAge.TotalSeconds)s ago -- something local (evolve/watch/serve/dashboard) may be using $dbPath right now. Stop it before syncing, or re-run if this was a stale file."
        exit 1
    }
}

# --- 2. Back up the current local DB before touching anything -----------------------------------
if (Test-Path $dbPath) {
    $timestamp = Get-Date -Format "yyyyMMdd-HHmmss"
    $backupPath = Join-Path $CacheDir "experiments/evolve.db.bak-$timestamp"
    Copy-Item $dbPath $backupPath
    Write-Host "Backed up local evolve.db -> $backupPath"
}

# --- 3. Download the release asset ---------------------------------------------------------------
$tmpAsset = Join-Path $env:TEMP $Asset
Write-Host "Downloading $Asset from $StateRepo release $ReleaseTag ..."
gh release download $ReleaseTag -R $StateRepo -p $Asset -O $tmpAsset --clobber
if ($LASTEXITCODE -ne 0) {
    Write-Error "gh release download failed"
    exit 1
}

# --- 4. Delete any local stale WAL/SHM before extracting -----------------------------------------
Remove-Item -ErrorAction SilentlyContinue $walPath, $shmPath

# --- 5. Extract over the local cache dir ----------------------------------------------------------
New-Item -ItemType Directory -Force -Path $CacheDir | Out-Null
tar -xzf $tmpAsset -C $CacheDir
if ($LASTEXITCODE -ne 0) {
    Write-Error "tar extraction failed"
    exit 1
}

Write-Host "Synced remote evolve state into $CacheDir. Local watch/analyze-run/dashboard can resume."
