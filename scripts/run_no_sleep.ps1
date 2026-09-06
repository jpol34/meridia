<#
.SYNOPSIS
    Runs an arbitrary command with Windows modern-standby (S0 low-power idle) suppressed for its
    duration, logging combined stdout/stderr to a timestamped file.

.DESCRIPTION
    This machine only supports Modern Standby (`powercfg /a` -> "Standby (S0 Low Power Idle)",
    no S1/S2/S3) -- the Settings app's "sleep after" AC/DC timers do NOT prevent it from cycling
    into low-power idle on its own idle/presence-detection heuristics. That cycling was the
    prime suspect (System event log showed repeated Kernel-Power id=105 clusters seconds apart)
    for `carry-over-archive` getting silently killed ~1hr into multi-hour local runs three times
    in a row (RESEARCH_LOG.md, 2026-08-28 entry) -- background/unattended processes can get
    starved or torn down across those transitions with no traceback.

    This wrapper calls SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED |
    ES_AWAYMODE_REQUIRED) for its own process before launching the command, and unconditionally
    clears it in a `finally` block so a crash/Ctrl-C doesn't leave the machine unable to sleep
    afterward. It does NOT touch the "sleep after" timers or any global power policy -- the
    suppression is scoped to this process's lifetime only.

    Use this for any local run expected to take more than a few minutes unattended (carry-over-
    archive, a long replay-candidate, a local evolve run) -- prefer Railway for genuinely
    multi-hour work per the existing convention (see docs/RAILWAY_JOBS.md); this is for the cases
    that still need to run locally.

.PARAMETER Command
    The command to run, as a single string (passed to `& powershell -Command`). Quote it as one
    argument, e.g. -Command "uv run meridia carry-over-archive --from-run-id ... --top-k 5".

.PARAMETER LogDir
    Directory for the timestamped log file (default: logs/no_sleep).

.EXAMPLE
    ./scripts/run_no_sleep.ps1 -Command "uv run meridia carry-over-archive --from-run-id e16f168e5f5940d38a4d015b77df9e61 --top-k 5"
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$Command,
    [string]$LogDir = "logs/no_sleep"
)

$ErrorActionPreference = "Stop"

Add-Type -Name Kernel32 -Namespace Win32NoSleep -MemberDefinition @'
[DllImport("kernel32.dll", CharSet = CharSet.Auto, SetLastError = true)]
public static extern uint SetThreadExecutionState(uint esFlags);
'@

$ES_CONTINUOUS = [uint32]0x80000000
$ES_SYSTEM_REQUIRED = [uint32]0x00000001
$ES_AWAYMODE_REQUIRED = [uint32]0x00000040

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$timestamp = Get-Date -Format "yyyyMMdd-HHmmss"
$logPath = Join-Path $LogDir "run-$timestamp.log"

Write-Host "Suppressing modern-standby idle for this process; logging to $logPath"
$result = [Win32NoSleep.Kernel32]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED -bor $ES_AWAYMODE_REQUIRED)
if ($result -eq 0) {
    Write-Warning "SetThreadExecutionState failed to set the no-sleep flags (returned 0) -- proceeding anyway, but the sleep-suppression guarantee is not in effect."
}

try {
    & powershell -NoProfile -Command $Command 2>&1 | Tee-Object -FilePath $logPath
    $exitCode = $LASTEXITCODE
}
finally {
    [Win32NoSleep.Kernel32]::SetThreadExecutionState($ES_CONTINUOUS) | Out-Null
    Write-Host "Modern-standby suppression released."
}

Write-Host "Command finished with exit code $exitCode. Full log: $logPath"
exit $exitCode
