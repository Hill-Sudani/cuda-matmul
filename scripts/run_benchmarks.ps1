[CmdletBinding()]
param(
    [string]$Sizes = "256,1024,4096",
    [int]$Warmup = 3,
    [int]$Iterations = 0,
    [switch]$PedanticCublas
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$executable = Join-Path $projectRoot "build\matmul_benchmark.exe"
$output = Join-Path $projectRoot "results\benchmark_results.csv"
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
    "--output", $output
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
