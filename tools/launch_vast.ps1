<#
.SYNOPSIS
  Launch a tracked ML job on Vast.ai via ECC (budget-guarded, secret-safe, guaranteed destroy).

.DESCRIPTION
  Thin PowerShell 5.1 wrapper around tools\vast_launch.py (parallel to tools\launch.ps1 for Kaggle
  and tools\launch_colab.ps1 for Colab).
  1. Refuses -Cmd values containing characters that PowerShell 5.1 mangles (; | $).
  2. Checks Vast.ai account credit + cheapest matching GPU offer, enforces hard -MaxDph, -MaxHours,
     -MaxUsd, and -ReserveUsd budget guards, and prints the execution plan (account, balance, chosen
     offer, $/h, estimated max cost).
  3. Unless -PlanOnly is set: rents the cheapest eligible offer, uploads secrets/job JSON via scp
     (deleting local temp files immediately), starts tools\vast_bootstrap.py detached, streams
     redacted logs with a live wall-time/spend guard, and ALWAYS calls destroy_instance in finally
     (never stop_instance, since stopped Vast instances still bill storage).

  Every paid launch requires explicit user approval with the cost shown first (-PlanOnly).

.EXAMPLE
  # Plan only ($0 spent):
  & .\tools\launch_vast.ps1 -Account vast-1 -Repo owner/my-repo -Branch exp/x `
    -Commit 0123456789abcdef0123456789abcdef01234567 -Project my-proj -RunName smoke-moe `
    -Cmd 'bash scripts/train.sh configs/smoke.yaml' -MaxHours 0.5 -MaxUsd 1.5 -PlanOnly

.EXAMPLE
  # Paid smoke run (after explicit user approval of the plan cost):
  & .\tools\launch_vast.ps1 -Account vast-1 -Repo owner/my-repo -Branch exp/x `
    -Commit 0123456789abcdef0123456789abcdef01234567 -Project my-proj -RunName smoke-moe `
    -Cmd 'bash scripts/train.sh configs/smoke.yaml' -MaxHours 0.5 -MaxUsd 1.5
#>
param(
  [ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9._-]{0,31}$')]
  [string]$Account = 'vast-1',

  [Parameter(Mandatory = $true)][string]$Repo,
  [Parameter(Mandatory = $true)][string]$Branch,
  [Parameter(Mandatory = $true)]
  [ValidatePattern('^[0-9a-fA-F]{40}$')]
  [string]$Commit,
  [Parameter(Mandatory = $true)][string]$Project,
  [Parameter(Mandatory = $true)][string]$RunName,
  [Parameter(Mandatory = $true)][string]$Cmd,

  [Parameter(Mandatory = $true)][double]$MaxHours,
  [Parameter(Mandatory = $true)][double]$MaxUsd,

  [string[]]$Gpus = @('A100_SXM4', 'A100_PCIE', 'H100_SXM', 'H100_PCIE'),
  [int]$NumGpus = 1,
  [double]$MinGpuRamGb = 75,
  [double]$MinReliability = 0.98,
  [double]$MinInetDown = 1000,
  [double]$DiskGb = 200,
  [double]$MinCuda = 0,
  [switch]$AllowNoCuda,
  [string]$Image = 'vastai/pytorch:@vastai-automatic-tag',
  [double]$MaxDph = 2.5,
  [double]$ReserveUsd = 0.5,
  [string]$Label = '',
  [double]$StartTimeoutMin = 10,
  [int]$MaxOfferTries = 3,

  [string]$Requirements = 'requirements.txt',
  [switch]$NoRequirements,
  [string]$Entity = '',
  [string]$WandbKeyName = 'wandb-main',
  [string]$LogFile = '',
  [switch]$PlanOnly
)

$ErrorActionPreference = 'Stop'

if ($Cmd -match '[;|$]') {
  throw "Cmd contains ; | or `$ - PowerShell 5.1 can mangle these characters; wrap the command in a repo script or call tools\vast_launch.py directly."
}

$eccRoot = Split-Path -Parent $PSScriptRoot
$eccPy = Join-Path $eccRoot '.venv\Scripts\python.exe'
$vastLaunchPy = Join-Path $PSScriptRoot 'vast_launch.py'

if (-not (Test-Path $eccPy)) { throw "Missing ECC Python at $eccPy" }
if (-not (Test-Path $vastLaunchPy)) { throw "Missing $vastLaunchPy" }

$inv = [System.Globalization.CultureInfo]::InvariantCulture
$gpuList = @()
foreach ($entry in $Gpus) {
  foreach ($part in ($entry -split '[\s,]+')) {
    if ($part) { $gpuList += $part }
  }
}
if ($gpuList.Count -eq 0) {
  throw "At least one GPU name must be specified in -Gpus."
}

$pyArgs = @(
  $vastLaunchPy,
  'run',
  '--nickname', $Account,
  '--repo', $Repo,
  '--branch', $Branch,
  '--commit', $Commit,
  '--project', $Project,
  '--run-name', $RunName,
  '--cmd', $Cmd,
  '--num-gpus', $NumGpus.ToString($inv),
  '--min-gpu-ram-gb', $MinGpuRamGb.ToString($inv),
  '--min-reliability', $MinReliability.ToString($inv),
  '--min-inet-down', $MinInetDown.ToString($inv),
  '--disk-gb', $DiskGb.ToString($inv),
  '--image', $Image,
  '--max-dph', $MaxDph.ToString($inv),
  '--max-hours', $MaxHours.ToString($inv),
  '--max-usd', $MaxUsd.ToString($inv),
  '--reserve-usd', $ReserveUsd.ToString($inv),
  '--start-timeout-min', $StartTimeoutMin.ToString($inv),
  '--max-offer-tries', $MaxOfferTries.ToString($inv),
  '--wandb-key-name', $WandbKeyName
)

$pyArgs += '--gpus'
$pyArgs += $gpuList

if ($NoRequirements) {
  $pyArgs += '--no-requirements'
} else {
  $pyArgs += @('--requirements', $Requirements)
}
if ($Entity) {
  $pyArgs += @('--entity', $Entity)
}
if ($Label) {
  $pyArgs += @('--label', $Label)
}
if ($LogFile) {
  $pyArgs += @('--log-file', $LogFile)
}
if ($MinCuda -gt 0) {
  $pyArgs += @('--min-cuda', $MinCuda.ToString($inv))
}
if ($AllowNoCuda) {
  $pyArgs += '--allow-no-cuda'
}
if ($PlanOnly) {
  $pyArgs += '--plan-only'
}

& $eccPy @pyArgs
exit $LASTEXITCODE
