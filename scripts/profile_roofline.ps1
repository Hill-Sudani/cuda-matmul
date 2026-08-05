[CmdletBinding()]
param(
    [int]$Size = 4096,
    [double]$PeakFp32Gflops = 6144.0,
    [double]$PeakMemoryGbps = 192.032
)

$ErrorActionPreference = "Stop"
if ($Size -le 0) {
    throw "-Size must be positive"
}

$projectRoot = Split-Path -Parent $PSScriptRoot
$resultsDirectory = Join-Path $projectRoot "results"
$executable = Join-Path $projectRoot "build\matmul_benchmark.exe"
$python = "C:\Users\hills\AppData\Local\Programs\Python\Python314\python.exe"
$ncuCandidates = Get-ChildItem `
    -LiteralPath "C:\Program Files\NVIDIA Corporation" `
    -Filter "ncu.exe" `
    -File `
    -Recurse `
    -ErrorAction SilentlyContinue |
    Sort-Object FullName -Descending
$cudaCandidates = Get-ChildItem `
    -LiteralPath "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA" `
    -Directory `
    -ErrorAction SilentlyContinue |
    Sort-Object Name -Descending

if (-not (Test-Path -LiteralPath $executable)) {
    throw "Build first with .\scripts\build.ps1"
}
if (-not $ncuCandidates) {
    throw "Nsight Compute CLI (ncu.exe) was not found."
}
if (-not $cudaCandidates) {
    throw "CUDA Toolkit was not found."
}
if (-not (Test-Path -LiteralPath $python)) {
    $python = (Get-Command python -ErrorAction Stop).Source
}

New-Item -ItemType Directory -Force -Path $resultsDirectory | Out-Null
$ncu = $ncuCandidates[0].FullName
$cudaRuntime = Join-Path $cudaCandidates[0].FullName "bin\x64"
$env:Path = "$cudaRuntime;$env:Path"

$metrics = @(
    "gpu__time_duration.sum",
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum",
    "smsp__sass_thread_inst_executed_op_fadd_pred_on.sum",
    "smsp__sass_thread_inst_executed_op_fmul_pred_on.sum"
) -join ","

function Invoke-KernelProfile {
    param([ValidateSet("naive", "tiled")][string]$Kernel)

    $csvPath = Join-Path $resultsDirectory "ncu_$Kernel.csv"
    $reportPath = Join-Path $resultsDirectory "ncu_$Kernel"
    Write-Host "Profiling $Kernel kernel at N=$Size"
    & $ncu `
        --force-overwrite `
        --export $reportPath `
        --csv `
        --page raw `
        --log-file $csvPath `
        --kernel-name-base function `
        --kernel-name "regex:matmul_${Kernel}_kernel" `
        --launch-count 1 `
        --metrics $metrics `
        $executable `
        --profile $Kernel `
        --profile-size $Size `
        --profile-repeats 1

    if ($LASTEXITCODE -ne 0) {
        $profileText = if (Test-Path -LiteralPath $csvPath) {
            Get-Content -Raw -LiteralPath $csvPath
        } else {
            ""
        }
        if ($profileText -match "ERR_NVGPUCTRPERM") {
            throw @"
Nsight Compute cannot access GPU performance counters (ERR_NVGPUCTRPERM).
Run this script once from an Administrator PowerShell, or open the NVIDIA App
as administrator and choose System > Advanced > Developer > Manage GPU
Performance Counters > Allow access to the NVIDIA GPU performance counters by
all users. Re-run the script after changing the setting.
"@
        }
        throw "Nsight Compute failed for $Kernel (exit code $LASTEXITCODE). See $csvPath"
    }
}

Invoke-KernelProfile -Kernel "naive"
Invoke-KernelProfile -Kernel "tiled"

& $python `
    (Join-Path $PSScriptRoot "roofline_analysis.py") `
    --naive (Join-Path $resultsDirectory "ncu_naive.csv") `
    --tiled (Join-Path $resultsDirectory "ncu_tiled.csv") `
    --size $Size `
    --tile-size 32 `
    --peak-gflops $PeakFp32Gflops `
    --memory-gbps $PeakMemoryGbps `
    --output-json (Join-Path $resultsDirectory "roofline_results.json") `
    --output-csv (Join-Path $resultsDirectory "roofline_results.csv") `
    --plot (Join-Path $resultsDirectory "roofline.png")
if ($LASTEXITCODE -ne 0) {
    throw "Roofline analysis failed with exit code $LASTEXITCODE"
}

Write-Host "Roofline artifacts written to $resultsDirectory"
