#Requires -Version 7.4
<# Build from a pinned Git object in a fresh directory, without launching inference. #>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Basalt,
    [Parameter(Mandatory)][string]$Output,
    [string]$Cuda = $env:CUDA_PATH,
    [ValidateRange(1,32)][int]$Jobs = 4
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$cudaRoot = (Resolve-Path -LiteralPath $Cuda).Path
if (!(Test-Path -LiteralPath "$cudaRoot/bin/nvcc.exe")) { throw 'Set -Cuda to the CUDA toolkit' }
$pathBefore = $env:Path
$cudaBefore = $env:CUDA_PATH
$devicesBefore = $env:CUDA_VISIBLE_DEVICES
try {
    $env:CUDA_VISIBLE_DEVICES = '-1'
    $env:CUDA_PATH = $cudaRoot
    $env:Path = "$cudaRoot\bin;$env:Path"
    & python -B "$PSScriptRoot/prepare.py" $Basalt $Output
    Push-Location -LiteralPath $Output
    try {
        & cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DBASALT_MODELS=qwen4exp -DCMAKE_CUDA_ARCHITECTURES=120-real "-DCUDAToolkit_ROOT=$cudaRoot"
        & cmake --build build --target basalt -j $Jobs
        & nvcc -std=c++20 -arch=sm_120 -Iinclude -Xcompiler=/Zc:preprocessor -c src/models/qwen4exp/kernels/cairn.cu -o build/test_cairn.obj
        & nvcc -std=c++20 -arch=sm_120 -Iinclude -Xcompiler=/Zc:preprocessor "$PSScriptRoot/test_pages.cpp" build/test_cairn.obj -o build/test_pages.exe
        & ./build/test_pages.exe
        & python -B "$PSScriptRoot/test_cairn.py"
        Get-FileHash -LiteralPath 'bin/basalt.exe'
    } finally { Pop-Location }
} finally {
    $env:Path = $pathBefore
    $env:CUDA_PATH = $cudaBefore
    $env:CUDA_VISIBLE_DEVICES = $devicesBefore
}
