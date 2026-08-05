[CmdletBinding()]
param(
    [ValidateSet("Release", "Debug")]
    [string]$Configuration = "Release",
    [string]$CudaRoot = "",
    [string]$VisualStudioRoot = ""
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$buildDirectory = Join-Path $projectRoot "build"
New-Item -ItemType Directory -Force -Path $buildDirectory | Out-Null

if (-not $CudaRoot) {
    $cudaCandidates = Get-ChildItem `
        -LiteralPath "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA" `
        -Directory `
        -ErrorAction SilentlyContinue |
        Sort-Object Name -Descending
    if (-not $cudaCandidates) {
        throw "CUDA Toolkit was not found. Pass -CudaRoot explicitly."
    }
    $CudaRoot = $cudaCandidates[0].FullName
}

$nvcc = Join-Path $CudaRoot "bin\nvcc.exe"
if (-not (Test-Path -LiteralPath $nvcc)) {
    throw "nvcc.exe was not found at $nvcc"
}

if (-not $VisualStudioRoot) {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path -LiteralPath $vswhere) {
        $VisualStudioRoot = & $vswhere `
            -latest `
            -products * `
            -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
            -property installationPath
    }
}
if (-not $VisualStudioRoot) {
    $fallback = "C:\Program Files\Microsoft Visual Studio\2022\Community"
    if (Test-Path -LiteralPath $fallback) {
        $VisualStudioRoot = $fallback
    } else {
        throw "Visual Studio C++ tools were not found. Pass -VisualStudioRoot."
    }
}

$vsDevCmd = Join-Path $VisualStudioRoot "Common7\Tools\VsDevCmd.bat"
if (-not (Test-Path -LiteralPath $vsDevCmd)) {
    throw "VsDevCmd.bat was not found at $vsDevCmd"
}

$optimization = if ($Configuration -eq "Release") {
    @("-O3", "-lineinfo")
} else {
    @("-O0", "-G", "-g")
}
$common = @(
    "-std=c++17",
    "-arch=sm_86",
    "-Xcompiler=/MD",
    "-I`"$projectRoot\include`""
) + $optimization

function Invoke-Nvcc {
    param([string[]]$Arguments)
    $quotedArguments = $Arguments | ForEach-Object {
        if ($_ -match "\s") { "`"$_`"" } else { $_ }
    }
    $command = "`"$vsDevCmd`" -arch=x64 -host_arch=x64 >nul && " +
        "`"$nvcc`" " + ($quotedArguments -join " ")
    & cmd.exe /d /s /c $command
    if ($LASTEXITCODE -ne 0) {
        throw "nvcc failed with exit code $LASTEXITCODE"
    }
}

Write-Host "Building matmul_benchmark.exe with $nvcc"
Invoke-Nvcc -Arguments (
    $common + @(
        "`"$projectRoot\src\matmul_kernels.cu`"",
        "`"$projectRoot\src\benchmark.cu`"",
        "-lcublas",
        "-o",
        "`"$buildDirectory\matmul_benchmark.exe`""
    )
)

Write-Host "Building cuda_matmul.dll"
Invoke-Nvcc -Arguments (
    $common + @(
        "-shared",
        "-Xcompiler=/DCUDA_MATMUL_EXPORTS",
        "`"$projectRoot\src\matmul_kernels.cu`"",
        "`"$projectRoot\src\python_binding.cpp`"",
        "-o",
        "`"$buildDirectory\cuda_matmul.dll`""
    )
)

Write-Host "Build complete:"
Get-Item `
    -LiteralPath (Join-Path $buildDirectory "matmul_benchmark.exe"), `
                 (Join-Path $buildDirectory "cuda_matmul.dll") |
    Select-Object FullName, Length, LastWriteTime

