[CmdletBinding()]
param(
    [int]$Size = 4096,
    [switch]$AlreadyElevated
)

$ErrorActionPreference = "Stop"
$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = [Security.Principal.WindowsPrincipal]::new($identity)
$isAdministrator = $principal.IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator
)

if (-not $isAdministrator) {
    if ($AlreadyElevated) {
        throw "The elevated child process did not receive administrator rights."
    }
    Write-Host "Requesting administrator access for Nsight Compute counters..."
    $arguments = @(
        "-NoProfile",
        "-ExecutionPolicy", "Bypass",
        "-File", "`"$PSCommandPath`"",
        "-Size", $Size,
        "-AlreadyElevated"
    ) -join " "
    $process = Start-Process `
        -FilePath "powershell.exe" `
        -Verb RunAs `
        -ArgumentList $arguments `
        -Wait `
        -PassThru
    if ($process.ExitCode -ne 0) {
        throw "Elevated roofline profiling failed with exit code $($process.ExitCode)."
    }
    Write-Host "Elevated roofline profiling completed successfully."
    return
}

$profileScript = Join-Path $PSScriptRoot "profile_roofline.ps1"
& $profileScript -Size $Size
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

