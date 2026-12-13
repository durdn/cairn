#Requires -Version 7.4
<# One private process under the Local PC lease. Never changes the installed model or listener. #>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Runtime,
    [Parameter(Mandatory)][string]$OutDir,
    [string]$Imagestream = "$PSScriptRoot/../../imagestream",
    [string]$Root = 'C:\opt\local-llm',
    [switch]$Smoke,
    [switch]$Coding,
    [string]$Zebench = "$PSScriptRoot/../../zebench",
    [ValidateSet('off','fifo','model','guided','confirm')][string]$Mode = 'model',
    [ValidateSet('low','med','high')][string]$Memory = 'low',
    [ValidateRange(1,524287)][int]$Target,
    [ValidateSet(32768,65536,131072,262144,524288)][int]$Context = 32768,
    [ValidateRange(1,10000)][int]$Tickets = 32,
    [ValidateRange(1,9999)][int]$Delay = 3,
    [switch]$PinOpen,
    [switch]$Backstop,
    [ValidateRange(0,10000)][int]$Lines = 96
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version 3
$Runtime = (Resolve-Path -LiteralPath $Runtime).Path
$base = Join-Path $Root 'bench/qwen4-basalt-v0.7.1'
$python = Join-Path $base 'serve-venv/Scripts/python.exe'
$pack = Join-Path $base 'Qwen4-35B-A3B-NVFP4.basalt'
$verify = Join-Path $Runtime 'build/test_pages.exe'
$engine = Join-Path $Runtime 'bin/basalt.exe'
$handoff = Join-Path $Imagestream 'ops/local/Start-PiQwen.ps1'
if (!$Target) { $Target = @{low=8192;med=32768;high=131072}[$Memory] }
if ($Target -ge $Context) { throw 'Choose a context larger than the memory target' }
if ($Backstop -and ($Smoke -or $Coding -or $Mode -ne 'confirm')) { throw 'Use -Backstop with -Mode confirm on tickets' }
if ($Coding) {
    if ($Smoke -or $Mode -notin 'off','fifo') { throw 'Use -Coding with -Mode off or fifo' }
    $Zebench = (Resolve-Path -LiteralPath $Zebench).Path
}
foreach ($path in @($python,$engine,$pack,$verify,$handoff)) {
    if (!(Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing $path" }
}
$out = (New-Item -ItemType Directory -Path $OutDir).FullName
$lease = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, 8791)
$lease.ExclusiveAddressUse = $true
function Get-FreeCommitGiB {
    $memory = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory
    return ($memory.CommitLimit - $memory.CommittedBytes) / 1GB
}
function Invoke-CairnChild([string]$Exe, [string[]]$Params, [string]$Label, [int]$Timeout) {
    $envs = @{ PATH = (Join-Path $Root 'runtime/llama.cpp/current') + ';' + $env:PATH
               USERPROFILE = $out; PYTHONUTF8 = '1' }
    $process = Start-Process -FilePath $Exe -ArgumentList $Params -WorkingDirectory $Runtime -Environment $envs -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput "$out/$Label.out" -RedirectStandardError "$out/$Label.err"
    $timer = [Diagnostics.Stopwatch]::StartNew()
    try {
        while (!$process.WaitForExit(2000)) {
            if ($timer.Elapsed.TotalSeconds -gt $Timeout) { throw "$Label timed out" }
            if ((Get-FreeCommitGiB) -lt 6) { throw 'Windows commit headroom below 6 GiB' }
        }
        $process.WaitForExit()
        if ($process.ExitCode) { throw "$Label failed ($($process.ExitCode)), see $out" }
        Get-Content -LiteralPath "$out/$Label.out" -Tail 2
    } finally {
        if (!$process.HasExited) { $process.Kill($true); $process.WaitForExit() }
        $process.Dispose()
    }
}
try {
    $lease.Start()
    & $handoff -Root $Root -LeaseHeld -PrepareOnly
    if ((Get-FreeCommitGiB) -lt 44) { throw 'Need 44 GiB of free Windows commit before loading' }
    Invoke-CairnChild $verify @('--gpu') 'parity' 30
    $flags = @('-B', ('"{0}/trial.py"' -f $PSScriptRoot), '--runtime', ('"{0}"' -f $Runtime),
               '--pack', ('"{0}"' -f $pack), '--log', ('"{0}/engine.log"' -f $out),
               '--context', "$Context", '--mode', $Mode, '--target', "$Target", '--tickets', "$Tickets", '--lines', "$Lines")
    if ($Smoke) { $flags += '--smoke' }
    $flags += @('--delay', "$Delay")
    if ($PinOpen) { $flags += '--pin-open' }
    if ($Backstop) { $flags += '--backstop' }
    if ($Coding) { $flags += @('--coding', ('"{0}"' -f $Zebench)) }
    Invoke-CairnChild $python $flags 'trial' $(if ($Smoke) { 150 } else { 3600 })
} finally {
    $lease.Stop()
}
