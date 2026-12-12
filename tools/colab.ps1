<#
.SYNOPSIS
  Multi-account native-Windows wrapper around Google's official google-colab-cli (0.8.1+).

.DESCRIPTION
  Isolates each Colab Pro account (colab-1, colab-2, ...) in its own directory under
  %LOCALAPPDATA%\ai-ecc\colab\<Account>\:
    - adc.json (isolated Google authorized_user ADC credentials; never inside git)
    - .config\colab-cli\sessions.json & settings.json (isolated via USERPROFILE/HOME)

.EXAMPLE
  & C:\temp_job\ai-experiment-control-center\tools\colab.ps1 -Account colab-1 login
  & C:\temp_job\ai-experiment-control-center\tools\colab.ps1 -Account colab-1 whoami
  & C:\temp_job\ai-experiment-control-center\tools\colab.ps1 -Account colab-1 usage
  & C:\temp_job\ai-experiment-control-center\tools\colab.ps1 -Account colab-1 sessions
  & C:\temp_job\ai-experiment-control-center\tools\colab.ps1 -Account colab-1 new -s m1a-9b --gpu A100
  & C:\temp_job\ai-experiment-control-center\tools\colab.ps1 -Account colab-1 stop -s m1a-9b
#>
param(
  [Parameter(Mandatory = $true)]
  [ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9._-]{0,31}$')]
  [string]$Account,

  [Parameter(ValueFromRemainingArguments = $true)]
  [string[]]$ColabArgs
)

$ErrorActionPreference = 'Stop'
$eccRoot = Split-Path -Parent $PSScriptRoot
$venvDir = Join-Path $eccRoot '.venv-colab'
$pyExe = Join-Path $venvDir 'Scripts\python.exe'
$colabExe = Join-Path $venvDir 'Scripts\colab.exe'
$loginScript = Join-Path $PSScriptRoot 'colab_login.py'

if (-not (Test-Path $colabExe)) {
  throw "Missing $colabExe. Install google-colab-cli into $venvDir first."
}
if (-not $ColabArgs -or $ColabArgs.Count -eq 0) {
  & $colabExe --help
  exit $LASTEXITCODE
}

$baseLocal = if ($env:LOCALAPPDATA) { $env:LOCALAPPDATA } else { Join-Path $env:USERPROFILE 'AppData\Local' }
$profileDir = Join-Path $baseLocal ("ai-ecc\colab\" + $Account)
$adcPath = Join-Path $profileDir 'adc.json'
New-Item -ItemType Directory -Force -Path $profileDir | Out-Null

$cmd = $ColabArgs[0].ToLowerInvariant()
if ($cmd -eq 'login') {
  & $pyExe $loginScript --account $Account --out $adcPath
  exit $LASTEXITCODE
}
if ($cmd -eq 'logout') {
  if (Test-Path $adcPath) {
    Remove-Item -Force $adcPath
    Write-Host "[OK] Removed ADC credentials for '$Account' ($adcPath)."
  } else {
    Write-Host "[INFO] No ADC credentials found for '$Account'."
  }
  exit 0
}

if (-not (Test-Path $adcPath)) {
  throw "Account '$Account' is not logged in yet. Run: & '$PSCommandPath' -Account $Account login"
}

$prevUserProfile = $env:USERPROFILE
$prevHome = $env:HOME
$prevGac = $env:GOOGLE_APPLICATION_CREDENTIALS
$prevUtf8 = $env:PYTHONUTF8
try {
  $env:USERPROFILE = $profileDir
  $env:HOME = $profileDir
  $env:GOOGLE_APPLICATION_CREDENTIALS = $adcPath
  $env:PYTHONUTF8 = '1'
  & $colabExe --auth=adc @ColabArgs
  exit $LASTEXITCODE
} finally {
  $env:USERPROFILE = $prevUserProfile
  $env:HOME = $prevHome
  $env:GOOGLE_APPLICATION_CREDENTIALS = $prevGac
  $env:PYTHONUTF8 = $prevUtf8
}
