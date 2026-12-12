<#
.SYNOPSIS
  Launch a tracked ML job on Google Colab Pro via ECC (multi-account, secret-safe, auto-stop on exit).

.DESCRIPTION
  Shared across all projects (parallel to tools\launch.ps1 for Kaggle).
  1. Checks current Colab CU balance (`usage`, 0 CU) and prints the execution plan.
  2. Allocates a GPU/TPU/CPU session (or reuses an existing warmed-up session via -ReuseSession).
  3. Pulls WANDB_API_KEY (from ECC keyring), GITHUB_TOKEN (ECC keyring or `gh auth token`), and optional
     HF_TOKEN, uploads them via `colab upload` to /tmp/.ecc_secrets.json (NEVER on CLI args and NEVER
     logged in colab-cli history.jsonl), and deletes the local temp file immediately.
  4. Runs tools\colab_bootstrap.py with --timeout 0, streaming live stdout/stderr with secret redaction.
  5. GUARANTEED CU PROTECTION: in the `finally` block, ALWAYS stops the Colab session on any error OR
     whenever -KeepSession is NOT specified, then prints `colab usage` to verify 0 active assignments.

.EXAMPLE
  # Plan only (0 CU):
  & C:\temp_job\ai-experiment-control-center\tools\launch_colab.ps1 -Account colab-2 -Gpu A100 `
    -Repo POG42069/my-repo -Branch exp/x -Commit <40-char-sha> -Project my-proj -RunName smoke-9b `
    -Cmd 'bash scripts/kaggle_run.sh configs/m1a_qwen35_9b_a100_bf16.yaml --single-process --override max_steps=10' -PlanOnly

.EXAMPLE
  # Run smoke keeping warmed VM on success, then reuse same VM for full run (auto-stops when full run ends):
  & ...\tools\launch_colab.ps1 -Account colab-2 -Gpu A100 -Session m1a-9b -KeepSession ...
  & ...\tools\launch_colab.ps1 -Account colab-2 -Gpu A100 -Session m1a-9b -ReuseSession ...
#>
param(
  [Parameter(Mandatory = $true)]
  [ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9._-]{0,31}$')]
  [string]$Account,

  [Parameter(Mandatory = $true)][string]$Repo,
  [Parameter(Mandatory = $true)][string]$Branch,
  [Parameter(Mandatory = $true)]
  [ValidatePattern('^[0-9a-fA-F]{40}$')]
  [string]$Commit,
  [Parameter(Mandatory = $true)][string]$Project,
  [Parameter(Mandatory = $true)][string]$RunName,
  [Parameter(Mandatory = $true)][string]$Cmd,

  [ValidateSet('A100', 'H100', 'L4', 'T4', 'G4', 'none')]
  [string]$Gpu = 'A100',
  [ValidateSet('', 'A100', 'H100', 'L4', 'T4', 'G4', 'none')]
  [string]$FallbackGpu = '',
  [switch]$HighMem,
  [string]$Session = '',
  [switch]$ReuseSession,
  [switch]$KeepSession,
  [int]$RetryAlloc = 3,
  [int]$RetryDelaySeconds = 20,

  [string]$Requirements = 'requirements.txt',
  [switch]$NoRequirements,
  [switch]$SkipPip,
  [string]$Entity = '',
  [string]$WandbKeyName = 'wandb-main',
  [switch]$PlanOnly
)

$ErrorActionPreference = 'Stop'
$eccRoot = Split-Path -Parent $PSScriptRoot
$eccPy = Join-Path $eccRoot '.venv\Scripts\python.exe'
$colabPs1 = Join-Path $PSScriptRoot 'colab.ps1'
$bootstrapPy = Join-Path $PSScriptRoot 'colab_bootstrap.py'

if (-not (Test-Path $eccPy)) { throw "Missing ECC Python at $eccPy" }
if (-not (Test-Path $colabPs1)) { throw "Missing $colabPs1" }
if (-not (Test-Path $bootstrapPy)) { throw "Missing $bootstrapPy" }

if (-not $Session) {
  $slug = ($RunName.ToLowerInvariant() -replace '[^a-z0-9-]+', '-').Trim('-')
  if ($slug.Length -gt 28) { $slug = $slug.Substring(0, 28).TrimEnd('-') }
  if (-not $slug) { $slug = 'ecc-job' }
  $Session = $slug
}

# Resolve default W&B entity from ecc_config.toml if not provided.
if (-not $Entity) {
  $Entity = (& $eccPy -c "
import tomllib
from pathlib import Path
p = Path(r'$eccRoot') / 'ecc_config.toml'
if p.is_file():
    with p.open('rb') as fh:
        print(tomllib.load(fh).get('wandb', {}).get('entity', ''))
" | Out-String).Trim()
}

Write-Host "============================================================"
Write-Host "ECC Colab Launch Plan"
Write-Host "============================================================"
Write-Host ("Account      : {0}" -f $Account)
Write-Host ("Session      : {0} (Reuse={1}, KeepOnSuccess={2})" -f $Session, [bool]$ReuseSession, [bool]$KeepSession)
Write-Host ("Runtime      : GPU={0} HighMem={1}" -f $Gpu, [bool]$HighMem)
Write-Host ("Repo         : {0} @ {1} ({2})" -f $Repo, $Branch, $Commit)
Write-Host ("W&B          : {0}/{1}  run={2}" -f $Entity, $Project, $RunName)
Write-Host ("Requirements : {0}" -f $(if ($NoRequirements -or $SkipPip) { 'SKIP' } else { $Requirements }))
Write-Host ("Command      : {0}" -f $Cmd)
Write-Host "------------------------------------------------------------"
& $colabPs1 -Account $Account usage
Write-Host "============================================================"

if ($PlanOnly) {
  Write-Host "PLAN_ONLY - no Colab VM allocated (0 CU used)."
  exit 0
}

$guid = [guid]::NewGuid().ToString('N')
$tempSecrets = Join-Path $env:TEMP ("ecc_colab_sec_{0}.json" -f $guid)
$tempJob = Join-Path $env:TEMP ("ecc_colab_job_{0}.json" -f $guid)
$sessionActive = $false
$exitCode = 1

try {
  # 1. Gather secrets into temp JSON (never printed, deleted immediately after upload).
  $ghToken = ''
  try {
    $ghOut = (& gh auth token 2>$null | Out-String).Trim()
    if ($ghOut) { $ghToken = $ghOut }
  } catch { }

  $env:ECC_TEMP_GH_TOKEN = $ghToken
  try {
    & $eccPy -c "
import json, os, sys
sys.path.insert(0, r'$eccRoot')
from ecc.secrets import SecretStore
store = SecretStore()
sec = {}
wb = store.get('wandb', '$WandbKeyName')
if not wb:
    raise SystemExit('ERROR: missing W&B key $WandbKeyName in ECC SecretStore')
sec['WANDB_API_KEY'] = wb
gh = store.get('github', 'github-main') or os.environ.get('ECC_TEMP_GH_TOKEN', '')
if gh:
    sec['GITHUB_TOKEN'] = gh
hf = store.get('huggingface', 'hf-main') or os.environ.get('HF_TOKEN', '')
if hf:
    sec['HF_TOKEN'] = hf
with open(r'$tempSecrets', 'w', encoding='utf-8') as fh:
    json.dump(sec, fh)
"
    if ($LASTEXITCODE -ne 0) { throw "Failed to assemble secrets JSON." }
  } finally {
    Remove-Item Env:ECC_TEMP_GH_TOKEN -ErrorAction SilentlyContinue
  }

  $jobObj = [ordered]@{
    repo                 = $Repo
    branch               = $Branch
    commit               = $Commit
    project              = $Project
    entity               = $Entity
    run_name             = $RunName
    account              = $Account
    gpu                  = $Gpu
    cmd                  = $Cmd
    requirements         = $(if ($NoRequirements) { '' } else { $Requirements })
    install_requirements = (-not $NoRequirements -and -not $SkipPip)
  }
  $jobJson = ($jobObj | ConvertTo-Json -Depth 4)
  [System.IO.File]::WriteAllText($tempJob, $jobJson, [System.Text.UTF8Encoding]::new($false))

  # 2. Allocate session (unless -ReuseSession), retrying transient HTTP 503 capacity errors (0 CU while retrying),
  #    and optionally falling back to -FallbackGpu if primary GPU is unavailable.
  $allocatedGpu = $Gpu
  if (-not $ReuseSession) {
    $gpuCandidates = @($Gpu)
    if ($FallbackGpu -and $FallbackGpu -ne $Gpu) { $gpuCandidates += $FallbackGpu }
    $maxAttempts = [Math]::Max(1, $RetryAlloc)
    $created = $false
    foreach ($candGpu in $gpuCandidates) {
      $newArgs = @('new', '-s', $Session)
      if ($candGpu -ne 'none') { $newArgs += @('--gpu', $candGpu) }
      if ($HighMem) { $newArgs += '--high-mem' }
      for ($attempt = 1; $attempt -le $maxAttempts; $attempt++) {
        Write-Host ("[ecc-colab] Creating session '{0}' (GPU={1}, HighMem={2}, attempt {3}/{4})..." -f $Session, $candGpu, [bool]$HighMem, $attempt, $maxAttempts)
        & $colabPs1 -Account $Account @newArgs
        if ($LASTEXITCODE -eq 0) {
          $allocatedGpu = $candGpu
          $created = $true
          break
        }
        if ($attempt -lt $maxAttempts) {
          Write-Host ("[ecc-colab] Allocation attempt {0} for {1} failed (likely HTTP 503). Waiting {2}s (0 CU)..." -f $attempt, $candGpu, $RetryDelaySeconds)
          Start-Sleep -Seconds $RetryDelaySeconds
        }
      }
      if ($created) { break }
      if ($candGpu -ne $gpuCandidates[-1]) {
        Write-Host ("[ecc-colab] {0} unavailable after {1} attempts -> falling back to {2}..." -f $candGpu, $maxAttempts, $gpuCandidates[-1])
      }
    }
    if (-not $created) { throw "colab new failed for all GPU candidates ($($gpuCandidates -join ', '))" }
    if ($allocatedGpu -ne $Gpu) {
      $jobObj.gpu = $allocatedGpu
      $jobJson = ($jobObj | ConvertTo-Json -Depth 4)
      [System.IO.File]::WriteAllText($tempJob, $jobJson, [System.Text.UTF8Encoding]::new($false))
    }
  } else {
    Write-Host ("[ecc-colab] Reusing existing session '{0}'..." -f $Session)
  }
  $sessionActive = $true

  # 3. Upload secrets + job spec (non-hidden paths under /content for Jupyter Contents API), then wipe local temp files.
  & $colabPs1 -Account $Account upload -s $Session $tempSecrets content/_ecc_secrets.json
  if ($LASTEXITCODE -ne 0) { throw "colab upload secrets failed ($LASTEXITCODE)" }
  Remove-Item -Force -ErrorAction SilentlyContinue $tempSecrets

  & $colabPs1 -Account $Account upload -s $Session $tempJob content/_ecc_job.json
  if ($LASTEXITCODE -ne 0) { throw "colab upload job spec failed ($LASTEXITCODE)" }
  Remove-Item -Force -ErrorAction SilentlyContinue $tempJob

  $monWheel = Join-Path $eccRoot 'dist\kaggle-upload\experiment_monitor-0.1.0-py3-none-any.whl'
  if (Test-Path $monWheel) {
    & $colabPs1 -Account $Account upload -s $Session $monWheel content/experiment_monitor-0.1.0-py3-none-any.whl
    if ($LASTEXITCODE -ne 0) { throw "colab upload experiment_monitor wheel failed ($LASTEXITCODE)" }
  }

  # 4. Print live CU/hr burn rate right after session boot!
  Write-Host "[ecc-colab] Live account usage after session start:"
  & $colabPs1 -Account $Account usage

  # 5. Execute bootstrap with --timeout 0 (streams live stdout/stderr until job completes).
  Write-Host ("[ecc-colab] Executing bootstrap on session '{0}' (started {1})..." -f $Session, (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))
  & $colabPs1 -Account $Account exec -s $Session -f $bootstrapPy --timeout 0
  $exitCode = $LASTEXITCODE
  Write-Host ("[ecc-colab] Remote execution exited with code {0} at {1}." -f $exitCode, (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))
} finally {
  Remove-Item -Force -ErrorAction SilentlyContinue $tempSecrets
  Remove-Item -Force -ErrorAction SilentlyContinue $tempJob

  if ($sessionActive) {
    if ($KeepSession -and ($exitCode -eq 0)) {
      Write-Host ("[ecc-colab] KEEP_SESSION=true and exit_code=0 -> Session '{0}' kept alive for immediate follow-up." -f $Session)
      Write-Host ("[ecc-colab] IMPORTANT: Stop it when done: & '{0}' -Account {1} stop -s {2}" -f $colabPs1, $Account, $Session)
    } else {
      Write-Host ("[ecc-colab] Stopping session '{0}' to protect Compute Units (exit_code={1})..." -f $Session, $exitCode)
      try {
        & $colabPs1 -Account $Account stop -s $Session
      } catch {
        Write-Host ("[ecc-colab] WARNING: stop failed ({0}); run colab stop -s {1} manually!" -f $_, $Session)
      }
    }
    Write-Host "[ecc-colab] Post-run account usage:"
    try { & $colabPs1 -Account $Account usage } catch { }
  }
}

exit $exitCode
