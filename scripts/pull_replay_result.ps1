<#
.SYNOPSIS
    Downloads one `replay-candidate` remote run's result JSON + log from the `replay-results`
    GitHub Release (see scripts/run_replay_job.sh) and prints the result locally.

.DESCRIPTION
    No DB involved -- unlike pull_evolve_state.ps1, this never touches evolve.db, so none of that
    script's WAL-safety/backup ceremony applies. Just downloads
    "replay-<RunId>.json"/"replay-<RunId>.log" and prints the JSON result.

.PARAMETER RunId
    The REPLAY_RUN_ID the remote job was triggered with (required -- identifies which run's
    result to pull).

.PARAMETER OutDir
    Local directory to save the result JSON + log into (default: current directory).

.PARAMETER StateRepo
    GitHub repo the results release lives in, "owner/repo" (default: jpol34/meridia).

.PARAMETER ResultsTag
    Release tag the results were uploaded to -- must match the REPLAY_RESULTS_TAG the remote job
    was triggered with (no default on purpose, same reasoning as run_replay_job.sh's own
    REPLAY_RESULTS_TAG requirement -- never assume the real tag when a test run may have used a
    throwaway one).
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$RunId,
    [string]$OutDir = ".",
    [string]$StateRepo = "jpol34/meridia",
    [Parameter(Mandatory = $true)]
    [string]$ResultsTag
)

$ErrorActionPreference = "Stop"

$resultAsset = "replay-$RunId.json"
$logAsset = "replay-$RunId.log"

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$resultPath = Join-Path $OutDir $resultAsset
$logPath = Join-Path $OutDir $logAsset

Write-Host "Downloading $resultAsset from $StateRepo release $ResultsTag ..."
gh release download $ResultsTag -R $StateRepo -p $resultAsset -O $resultPath --clobber
if ($LASTEXITCODE -ne 0) {
    Write-Error "gh release download failed for $resultAsset -- check RunId/ResultsTag are correct"
    exit 1
}

Write-Host "Downloading $logAsset ..."
gh release download $ResultsTag -R $StateRepo -p $logAsset -O $logPath --clobber
if ($LASTEXITCODE -ne 0) {
    Write-Warning "gh release download failed for $logAsset (result JSON was still downloaded -- the log may be missing if the run crashed before writing one)"
}

Write-Host ""
Write-Host "--- $resultAsset ---"
Get-Content $resultPath | Write-Host
Write-Host ""
Write-Host "Saved to $resultPath (log: $logPath)"
