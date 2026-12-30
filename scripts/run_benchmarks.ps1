[CmdletBinding()]
param(
    [string]$Sizes = "256,1024,4096",
    [int]$Warmup = 3,
    [int]$Iterations = 0,
    # The CPU loop is timed this many times and the median is reported.
    # Five runs at N=4096 take about three minutes on an i7-11370H.
    [int]$CpuRepeats = 5,
    [string]$Output = "",
    [switch]$PedanticCublas
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$executable = Join-Path $projectRoot "build\matmul_benchmark.exe"
if (-not $Output) {
    $Output = Join-Path $projectRoot "results\benchmark_results.csv"
}
$cudaCandidates = Get-ChildItem `
    -LiteralPath "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA" `
    -Directory `
    -ErrorAction SilentlyContinue |
    Sort-Object Name -Descending
if (-not $cudaCandidates) {
    throw "CUDA Toolkit was not found."
}
$cudaRuntime = Join-Path $cudaCandidates[0].FullName "bin\x64"
$env:Path = "$cudaRuntime;$env:Path"

if (-not (Test-Path -LiteralPath $executable)) {
    throw "Build first with .\scripts\build.ps1"
}

$arguments = @(
    "--sizes", $Sizes,
    "--warmup", $Warmup,
    "--cpu-repeats", $CpuRepeats,
    "--output", $Output
)
if ($Iterations -gt 0) {
    $arguments += @("--iterations", $Iterations)
}
if ($PedanticCublas) {
    $arguments += "--cublas-pedantic"
}

& $executable @arguments
if ($LASTEXITCODE -ne 0) {
    throw "Benchmark failed with exit code $LASTEXITCODE"
}
