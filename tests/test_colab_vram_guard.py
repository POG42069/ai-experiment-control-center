"""Offline tests for tools/launch_colab.ps1 GPU VRAM guard and long allocation wait.

Runs the real PowerShell launcher (`tools/launch_colab.ps1`) against a fake
`colab.ps1` script written into `tmp_path` (via `ECC_COLAB_PS1`) and dummy
secrets (via `ECC_COLAB_TEST_SECRETS_FILE`). Never touches the network, real
Colab accounts, or real OS keyring secrets.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
LAUNCH_COLAB_PS1 = REPO_ROOT / "tools" / "launch_colab.ps1"
SAMPLE_COMMIT = "0123456789abcdef0123456789abcdef01234567"

FAKE_COLAB_TEMPLATE = r"""param(
  [Parameter(Mandatory = $true)][string]$Account,
  [Parameter(ValueFromRemainingArguments = $true)][string[]]$ColabArgs
)
$ErrorActionPreference = 'Stop'

$stateDir = '__STATE_DIR__'
$configPath = Join-Path $stateDir 'config.json'
$logPath = Join-Path $stateDir 'calls.jsonl'
$newIdxPath = Join-Path $stateDir 'new_idx.txt'
$probeIdxPath = Join-Path $stateDir 'probe_idx.txt'

$cfg = Get-Content -Raw -Encoding UTF8 $configPath | ConvertFrom-Json
$cmd = if ($ColabArgs -and $ColabArgs.Count -gt 0) { $ColabArgs[0].ToLowerInvariant() } else { '' }

function Get-ArgValue([string[]]$arr, [string]$flag) {
  for ($i = 0; $i -lt $arr.Count - 1; $i++) {
    if ($arr[$i] -eq $flag) { return $arr[$i + 1] }
  }
  return ''
}

function Next-Index([string]$idxFile) {
  $n = 0
  if (Test-Path $idxFile) {
    $raw = (Get-Content -Raw -Encoding UTF8 $idxFile).Trim()
    if ($raw) { $n = [int]$raw }
  }
  [System.IO.File]::WriteAllText($idxFile, [string]($n + 1), [System.Text.UTF8Encoding]::new($false))
  return $n
}

$sessionName = Get-ArgValue $ColabArgs '-s'
$gpuName = Get-ArgValue $ColabArgs '--gpu'
$fileArg = Get-ArgValue $ColabArgs '-f'
$execKind = ''
$rc = 0

if ($cmd -eq 'usage') {
  Write-Output "Balance: 100.00 CU (active: 0)"
  $rc = 0
} elseif ($cmd -eq 'new') {
  $idx = Next-Index $newIdxPath
  $plan = @($cfg.new_exit_codes)
  if ($plan.Count -gt 0) {
    $pick = if ($idx -lt $plan.Count) { $idx } else { $plan.Count - 1 }
    $rc = [int]$plan[$pick]
  }
  if ($rc -eq 0) {
    Write-Output ("[fake-colab] Created session '{0}' (gpu={1})" -f $sessionName, $(if ($gpuName) { $gpuName } else { 'none' }))
  } else {
    Write-Output ("[fake-colab] HTTP 503 capacity unavailable for '{0}'" -f $(if ($gpuName) { $gpuName } else { 'none' }))
  }
} elseif ($cmd -eq 'exec') {
  $isBootstrap = $false
  $isProbe = $false
  if ($fileArg -and (Test-Path $fileArg)) {
    $leaf = Split-Path -Leaf $fileArg
    if ($leaf -eq 'colab_bootstrap.py') {
      $isBootstrap = $true
    } else {
      $content = Get-Content -Raw -Encoding UTF8 $fileArg
      if ($content -match 'nvidia-smi') {
        $isProbe = $true
      }
    }
  }
  if ($isProbe) {
    $execKind = 'gpu_probe'
    $idx = Next-Index $probeIdxPath
    $probes = @($cfg.probes)
    if ($probes.Count -gt 0) {
      $pick = if ($idx -lt $probes.Count) { $idx } else { $probes.Count - 1 }
      $item = $probes[$pick]
      if ($item.throw_error) {
        $entry = [ordered]@{
          cmd       = $cmd
          account   = $Account
          session   = $sessionName
          gpu       = $gpuName
          file      = $fileArg
          exec_kind = $execKind
          rc        = 99
          args      = @($ColabArgs)
        }
        $jsonLine = ($entry | ConvertTo-Json -Compress -Depth 4) + "`n"
        [System.IO.File]::AppendAllText($logPath, $jsonLine, [System.Text.UTF8Encoding]::new($false))
        throw $item.throw_error
      }
      $rc = [int]$item.rc
      if ($item.stdout) {
        foreach ($ln in ($item.stdout -split "`r?`n")) {
          Write-Output $ln
        }
      }
      if ($item.stderr) {
        [Console]::Error.WriteLine($item.stderr)
      }
    }
  } elseif ($isBootstrap) {
    $execKind = 'bootstrap'
    $rc = [int]$cfg.bootstrap_rc
    Write-Output "[fake-colab] Bootstrap completed cleanly."
  } else {
    $execKind = 'other'
    $rc = 0
  }
} elseif ($cmd -eq 'upload') {
  $rc = [int]$cfg.upload_rc
  if ($ColabArgs.Count -ge 5 -and $ColabArgs[4] -eq 'content/_ecc_job.json' -and (Test-Path $ColabArgs[3])) {
    Copy-Item -Force $ColabArgs[3] (Join-Path $stateDir 'uploaded_job.json')
  }
} elseif ($cmd -eq 'stop') {
  $rc = [int]$cfg.stop_rc
  Write-Output ("[fake-colab] Stopped session '{0}'" -f $sessionName)
}

$entry = [ordered]@{
  cmd       = $cmd
  account   = $Account
  session   = $sessionName
  gpu       = $gpuName
  file      = $fileArg
  exec_kind = $execKind
  rc        = $rc
  args      = @($ColabArgs)
}
$jsonLine = ($entry | ConvertTo-Json -Compress -Depth 4) + "`n"
[System.IO.File]::AppendAllText($logPath, $jsonLine, [System.Text.UTF8Encoding]::new($false))

exit $rc
"""


def _setup_fake_colab(
    tmp_path: Path,
    *,
    probes: list[dict[str, Any]] | None = None,
    new_exit_codes: list[int] | None = None,
    bootstrap_rc: int = 0,
    upload_rc: int = 0,
    stop_rc: int = 0,
) -> dict[str, Path]:
    state_dir = tmp_path / "fake_state"
    state_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "new_exit_codes": new_exit_codes if new_exit_codes is not None else [0],
        "probes": probes if probes is not None else [],
        "bootstrap_rc": bootstrap_rc,
        "upload_rc": upload_rc,
        "stop_rc": stop_rc,
    }
    (state_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    fake_ps1 = tmp_path / "fake_colab.ps1"
    script_text = FAKE_COLAB_TEMPLATE.replace("__STATE_DIR__", str(state_dir).replace("'", "''"))
    fake_ps1.write_text(script_text, encoding="utf-8")

    dummy_secrets = tmp_path / "dummy_secrets.json"
    dummy_secrets.write_text(
        json.dumps({"WANDB_API_KEY": "dummy_test_wandb_key_000000000000"}),
        encoding="utf-8",
    )

    return {
        "fake_ps1": fake_ps1,
        "state_dir": state_dir,
        "log_path": state_dir / "calls.jsonl",
        "secrets_path": dummy_secrets,
        "uploaded_job": state_dir / "uploaded_job.json",
    }


def _read_calls(log_path: Path) -> list[dict[str, Any]]:
    if not log_path.is_file():
        return []
    lines = [ln.strip() for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return [json.loads(ln) for ln in lines]


def _run_launcher(
    setup: dict[str, Path],
    extra_args: list[str],
    *,
    timeout: int = 60,
) -> tuple[subprocess.CompletedProcess[str], list[dict[str, Any]]]:
    cmd = [
        "powershell.exe",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(LAUNCH_COLAB_PS1),
        "-Account",
        "colab-test",
        "-Repo",
        "example-org/example-repo",
        "-Branch",
        "exp/test",
        "-Commit",
        SAMPLE_COMMIT,
        "-Project",
        "test-proj",
        "-Entity",
        "test-entity",
        "-RunName",
        "vram-guard-test",
        "-Cmd",
        "echo hello",
        *extra_args,
    ]
    env = os.environ.copy()
    env["ECC_COLAB_PS1"] = str(setup["fake_ps1"])
    env["ECC_COLAB_TEST_SECRETS_FILE"] = str(setup["secrets_path"])
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    return proc, _read_calls(setup["log_path"])


def _assert_all_created_sessions_stopped(calls: list[dict[str, Any]]) -> None:
    created = [c for c in calls if c["cmd"] == "new" and c["rc"] == 0]
    stopped = [c for c in calls if c["cmd"] == "stop"]
    assert len(stopped) == len(created), (
        f"Expected every created session to be stopped: created={len(created)}, stopped={len(stopped)}\n"
        f"calls={calls}"
    )


def test_scenario_a_rejects_40gb_stops_and_accepts_80gb(tmp_path: Path) -> None:
    """Scenario a: 40 GB rejected & stopped immediately; 80 GB accepted, job runs once, final stop."""
    setup = _setup_fake_colab(
        tmp_path,
        probes=[
            {"rc": 0, "stdout": "NVIDIA A100-SXM4-40GB, 40960", "stderr": ""},
            {"rc": 0, "stdout": "NVIDIA A100-SXM4-80GB, 81920", "stderr": ""},
        ],
    )
    proc, calls = _run_launcher(
        setup,
        ["-Gpu", "A100", "-HighMem", "-MinGpuMemGB", "60", "-RetryDelaySeconds", "0"],
    )
    combined = proc.stdout + "\n" + proc.stderr
    assert proc.returncode == 0, combined
    assert "[ecc-colab] GPU check: NVIDIA A100-SXM4-40GB 40.0 GB (min 60 GB) -> REJECT" in combined
    assert "[ecc-colab] GPU check: NVIDIA A100-SXM4-80GB 80.0 GB (min 60 GB) -> OK" in combined

    new_calls = [c for c in calls if c["cmd"] == "new"]
    probe_calls = [c for c in calls if c["cmd"] == "exec" and c["exec_kind"] == "gpu_probe"]
    boot_calls = [c for c in calls if c["cmd"] == "exec" and c["exec_kind"] == "bootstrap"]
    stop_calls = [c for c in calls if c["cmd"] == "stop"]

    assert len(new_calls) == 2
    assert len(probe_calls) == 2
    assert len(boot_calls) == 1
    assert len(stop_calls) == 2
    _assert_all_created_sessions_stopped(calls)

    # First rejected session must be stopped BEFORE second `new` and before any `upload`.
    cmd_seq = [
        f"{c['cmd']}:{c['exec_kind']}" if c["cmd"] == "exec" else c["cmd"]
        for c in calls
    ]
    first_stop_idx = cmd_seq.index("stop")
    second_new_idx = [i for i, x in enumerate(cmd_seq) if x == "new"][1]
    first_upload_idx = cmd_seq.index("upload")
    boot_idx = cmd_seq.index("exec:bootstrap")
    last_stop_idx = [i for i, x in enumerate(cmd_seq) if x == "stop"][-1]

    assert first_stop_idx < second_new_idx < first_upload_idx < boot_idx < last_stop_idx


def test_scenario_b_alloc_wait_hours_timeout_stops_all_and_never_execs_job(tmp_path: Path) -> None:
    """Scenario b: AllocWaitHours expires with only 40 GB GPUs -> throws 'No GPU with', all stopped, no job exec."""
    setup = _setup_fake_colab(
        tmp_path,
        probes=[{"rc": 0, "stdout": "NVIDIA A100-SXM4-40GB, 40960", "stderr": ""}],
    )
    proc, calls = _run_launcher(
        setup,
        [
            "-Gpu",
            "A100",
            "-HighMem",
            "-MinGpuMemGB",
            "60",
            "-AllocWaitHours",
            "0.002",
            "-RetryDelaySeconds",
            "1",
        ],
    )
    combined = proc.stdout + "\n" + proc.stderr
    assert proc.returncode != 0, combined
    assert "No GPU with >= 60 GB after 0.002 h" in combined
    assert "elapsed" in combined.lower() and "remaining" in combined.lower()

    new_calls = [c for c in calls if c["cmd"] == "new"]
    boot_calls = [c for c in calls if c["cmd"] == "exec" and c["exec_kind"] == "bootstrap"]
    upload_calls = [c for c in calls if c["cmd"] == "upload"]

    assert len(new_calls) >= 1
    assert len(boot_calls) == 0
    assert len(upload_calls) == 0
    _assert_all_created_sessions_stopped(calls)


def test_scenario_c_default_min_gpu_mem_zero_skips_nvidia_smi_query(tmp_path: Path) -> None:
    """Scenario c: Default -MinGpuMemGB 0 does not run any nvidia-smi probe (unchanged behaviour)."""
    setup = _setup_fake_colab(tmp_path, probes=[])
    proc, calls = _run_launcher(setup, ["-Gpu", "A100"])
    combined = proc.stdout + "\n" + proc.stderr
    assert proc.returncode == 0, combined
    assert "GPU check:" not in combined

    probe_calls = [c for c in calls if c["cmd"] == "exec" and c["exec_kind"] == "gpu_probe"]
    boot_calls = [c for c in calls if c["cmd"] == "exec" and c["exec_kind"] == "bootstrap"]
    new_calls = [c for c in calls if c["cmd"] == "new"]

    assert len(probe_calls) == 0
    assert len(new_calls) == 1
    assert len(boot_calls) == 1
    _assert_all_created_sessions_stopped(calls)


@pytest.mark.parametrize(
    "probe_response",
    [
        {"rc": 0, "stdout": "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.", "stderr": ""},
        {"rc": 0, "stdout": "NVIDIA A100-SXM4-80GB, [N/A]", "stderr": ""},
        {"rc": 0, "stdout": "", "stderr": ""},
        {"rc": 1, "stdout": "", "stderr": "nvidia-smi: not found"},
    ],
)
def test_scenario_d_unparsable_or_failed_nvidia_smi_is_rejected(
    tmp_path: Path,
    probe_response: dict[str, Any],
) -> None:
    """Scenario d: Unparsable, empty, or failing nvidia-smi output is treated as REJECT and stopped."""
    setup = _setup_fake_colab(tmp_path, probes=[probe_response])
    proc, calls = _run_launcher(
        setup,
        ["-Gpu", "A100", "-MinGpuMemGB", "60", "-RetryAlloc", "1", "-RetryDelaySeconds", "0"],
    )
    combined = proc.stdout + "\n" + proc.stderr
    assert proc.returncode != 0, combined
    assert "[ecc-colab] GPU check:" in combined
    assert "-> REJECT" in combined

    boot_calls = [c for c in calls if c["cmd"] == "exec" and c["exec_kind"] == "bootstrap"]
    new_calls = [c for c in calls if c["cmd"] == "new"]
    assert len(new_calls) == 1
    assert len(boot_calls) == 0
    _assert_all_created_sessions_stopped(calls)


def test_scenario_e_plan_only_prints_new_settings_and_makes_no_allocation(tmp_path: Path) -> None:
    """Scenario e: -PlanOnly prints MinGpuMemGB and AllocWaitHours and calls no new/exec/upload/stop."""
    setup = _setup_fake_colab(tmp_path)
    proc, calls = _run_launcher(
        setup,
        [
            "-Gpu",
            "A100",
            "-HighMem",
            "-FallbackGpu",
            "G4",
            "-MinGpuMemGB",
            "60",
            "-AllocWaitHours",
            "4",
            "-RetryDelaySeconds",
            "60",
            "-PlanOnly",
        ],
    )
    combined = proc.stdout + "\n" + proc.stderr
    assert proc.returncode == 0, combined
    assert "PLAN_ONLY" in combined
    assert "MinGpuMemGB" in combined and "60" in combined
    assert "AllocWaitHours" in combined and "4" in combined

    cmds = [c["cmd"] for c in calls]
    assert cmds == ["usage"]


def test_reuse_session_reject_does_not_stop_user_session(tmp_path: Path) -> None:
    """On REJECT with -ReuseSession: throw clear error and do NOT stop the reused session."""
    setup = _setup_fake_colab(
        tmp_path,
        probes=[{"rc": 0, "stdout": "NVIDIA A100-SXM4-40GB, 40960", "stderr": ""}],
    )
    proc, calls = _run_launcher(
        setup,
        ["-Gpu", "A100", "-Session", "existing-vm", "-ReuseSession", "-MinGpuMemGB", "60"],
    )
    combined = proc.stdout + "\n" + proc.stderr
    assert proc.returncode != 0, combined
    assert "[ecc-colab] GPU check: NVIDIA A100-SXM4-40GB 40.0 GB (min 60 GB) -> REJECT" in combined

    assert [c for c in calls if c["cmd"] == "new"] == []
    assert [c for c in calls if c["cmd"] == "stop"] == []
    assert [c for c in calls if c["cmd"] == "exec" and c["exec_kind"] == "bootstrap"] == []


def test_fallback_gpu_cycles_with_alloc_wait_hours_and_guards_each_candidate(tmp_path: Path) -> None:
    """With -FallbackGpu and -AllocWaitHours: cycles A100 -> G4 -> A100 -> G4, guarding every candidate."""
    setup = _setup_fake_colab(
        tmp_path,
        new_exit_codes=[1, 0, 0, 0],  # 1: A100 503; 2: G4 ok (24GB reject); 3: A100 ok (40GB reject); 4: G4 ok (96GB)
        probes=[
            {"rc": 0, "stdout": "NVIDIA L4, 24576", "stderr": ""},
            {"rc": 0, "stdout": "NVIDIA A100-SXM4-40GB, 40960", "stderr": ""},
            {"rc": 0, "stdout": "NVIDIA RTX PRO 6000, 98304", "stderr": ""},
        ],
    )
    proc, calls = _run_launcher(
        setup,
        [
            "-Gpu",
            "A100",
            "-FallbackGpu",
            "G4",
            "-MinGpuMemGB",
            "60",
            "-AllocWaitHours",
            "0.05",
            "-RetryDelaySeconds",
            "0",
        ],
    )
    combined = proc.stdout + "\n" + proc.stderr
    assert proc.returncode == 0, combined

    new_gpus = [c["gpu"] for c in calls if c["cmd"] == "new"]
    assert new_gpus == ["A100", "G4", "A100", "G4"]

    boot_calls = [c for c in calls if c["cmd"] == "exec" and c["exec_kind"] == "bootstrap"]
    assert len(boot_calls) == 1
    _assert_all_created_sessions_stopped(calls)

    # Uploaded job spec must reflect the fallback GPU that was actually accepted.
    uploaded_job = json.loads(setup["uploaded_job"].read_text(encoding="utf-8"))
    assert uploaded_job["gpu"] == "G4"


def test_upload_failure_after_acceptance_still_stops_session_in_finally(tmp_path: Path) -> None:
    """If an exception occurs after session creation, finally must still stop the session."""
    setup = _setup_fake_colab(
        tmp_path,
        probes=[{"rc": 0, "stdout": "NVIDIA A100-SXM4-80GB, 81920", "stderr": ""}],
        upload_rc=1,
    )
    proc, calls = _run_launcher(
        setup,
        ["-Gpu", "A100", "-MinGpuMemGB", "60", "-RetryDelaySeconds", "0"],
    )
    combined = proc.stdout + "\n" + proc.stderr
    assert proc.returncode != 0, combined
    assert "upload" in combined.lower()
    assert len([c for c in calls if c["cmd"] == "new" and c["rc"] == 0]) == 1
    assert len([c for c in calls if c["cmd"] == "stop"]) == 1
    _assert_all_created_sessions_stopped(calls)


def test_retry_alloc_count_counts_vram_rejects_and_fallback_guard_when_wait_hours_zero(tmp_path: Path) -> None:
    """When AllocWaitHours=0, VRAM rejects count toward -RetryAlloc and guard also applies to -FallbackGpu."""
    setup = _setup_fake_colab(
        tmp_path,
        probes=[
            {"rc": 0, "stdout": "NVIDIA A100-SXM4-40GB, 40960", "stderr": ""},
            {"rc": 0, "stdout": "NVIDIA A100-SXM4-40GB, 40960", "stderr": ""},
            {"rc": 0, "stdout": "NVIDIA L4, 24576", "stderr": ""},
            {"rc": 0, "stdout": "NVIDIA L4, 24576", "stderr": ""},
        ],
    )
    proc, calls = _run_launcher(
        setup,
        [
            "-Gpu",
            "A100",
            "-FallbackGpu",
            "G4",
            "-MinGpuMemGB",
            "60",
            "-RetryAlloc",
            "2",
            "-RetryDelaySeconds",
            "0",
        ],
    )
    combined = proc.stdout + "\n" + proc.stderr
    assert proc.returncode != 0, combined
    new_gpus = [c["gpu"] for c in calls if c["cmd"] == "new"]
    assert new_gpus == ["A100", "A100", "G4", "G4"]
    assert len([c for c in calls if c["cmd"] == "exec" and c["exec_kind"] == "bootstrap"]) == 0
    _assert_all_created_sessions_stopped(calls)


def test_probe_exception_mid_retry_loop_stops_created_session(tmp_path: Path) -> None:
    """If the GPU probe itself throws a PowerShell error mid-retry, the created session is still stopped."""
    setup = _setup_fake_colab(
        tmp_path,
        probes=[
            {"rc": 0, "stdout": "", "stderr": "", "throw_error": "simulated colab exec crash"},
            {"rc": 0, "stdout": "NVIDIA A100-SXM4-80GB, 81920", "stderr": ""},
        ],
    )
    proc, calls = _run_launcher(
        setup,
        ["-Gpu", "A100", "-MinGpuMemGB", "60", "-RetryAlloc", "2", "-RetryDelaySeconds", "0"],
    )
    combined = proc.stdout + "\n" + proc.stderr
    assert proc.returncode == 0, combined
    assert "-> REJECT" in combined
    assert "-> OK" in combined
    assert len([c for c in calls if c["cmd"] == "new"]) == 2
    assert len([c for c in calls if c["cmd"] == "exec" and c["exec_kind"] == "bootstrap"]) == 1
    _assert_all_created_sessions_stopped(calls)


def test_gpu_none_skips_vram_guard(tmp_path: Path) -> None:
    """When -Gpu none is requested, VRAM guard is skipped even if -MinGpuMemGB > 0."""
    setup = _setup_fake_colab(tmp_path, probes=[])
    proc, calls = _run_launcher(setup, ["-Gpu", "none", "-MinGpuMemGB", "60"])
    combined = proc.stdout + "\n" + proc.stderr
    assert proc.returncode == 0, combined
    assert [c for c in calls if c["cmd"] == "exec" and c["exec_kind"] == "gpu_probe"] == []
    assert len([c for c in calls if c["cmd"] == "exec" and c["exec_kind"] == "bootstrap"]) == 1
    _assert_all_created_sessions_stopped(calls)


def test_colab_cli_update_banner_before_nvidia_smi_still_parses_gpu0(tmp_path: Path) -> None:
    """Banner lines starting with '[colab]' before GPU 0 CSV do not break parsing; GPU 0 still governs."""
    setup = _setup_fake_colab(
        tmp_path,
        probes=[
            {
                "rc": 0,
                "stdout": (
                    "\n[colab] A new version of Colab CLI is available: 0.9.0 (current: 0.8.1)\n"
                    "[colab] Run 'pip install --upgrade google-colab-cli' to update.\n\n"
                    "NVIDIA A100-SXM4-40GB, 40960\n"
                    "NVIDIA A100-SXM4-80GB, 81920\n"
                ),
                "stderr": "",
            },
            {
                "rc": 0,
                "stdout": (
                    "[colab] Notice: maintenance window\n"
                    "NVIDIA A100-SXM4-80GB, 81920\n"
                ),
                "stderr": "",
            },
        ],
    )
    proc, calls = _run_launcher(
        setup,
        ["-Gpu", "A100", "-MinGpuMemGB", "60", "-RetryDelaySeconds", "0"],
    )
    combined = proc.stdout + "\n" + proc.stderr
    assert proc.returncode == 0, combined
    # First probe had GPU 0 = 40 GB and GPU 1 = 80 GB -> MUST reject based on GPU 0.
    assert "[ecc-colab] GPU check: NVIDIA A100-SXM4-40GB 40.0 GB (min 60 GB) -> REJECT" in combined
    assert "[ecc-colab] GPU check: NVIDIA A100-SXM4-80GB 80.0 GB (min 60 GB) -> OK" in combined
    _assert_all_created_sessions_stopped(calls)


def test_reuse_session_ok_preserves_existing_finally_stop_and_keep_behaviour(tmp_path: Path) -> None:
    """When -ReuseSession passes the GPU guard, finally stops by default and keeps when -KeepSession succeeds."""
    setup_stop = _setup_fake_colab(
        tmp_path / "stop_case",
        probes=[{"rc": 0, "stdout": "NVIDIA A100-SXM4-80GB, 81920", "stderr": ""}],
    )
    proc_stop, calls_stop = _run_launcher(
        setup_stop,
        ["-Gpu", "A100", "-Session", "existing-vm", "-ReuseSession", "-MinGpuMemGB", "60"],
    )
    assert proc_stop.returncode == 0, proc_stop.stdout + proc_stop.stderr
    assert len([c for c in calls_stop if c["cmd"] == "new"]) == 0
    assert len([c for c in calls_stop if c["cmd"] == "exec" and c["exec_kind"] == "gpu_probe"]) == 1
    assert len([c for c in calls_stop if c["cmd"] == "exec" and c["exec_kind"] == "bootstrap"]) == 1
    assert len([c for c in calls_stop if c["cmd"] == "stop"]) == 1

    setup_keep = _setup_fake_colab(
        tmp_path / "keep_case",
        probes=[{"rc": 0, "stdout": "NVIDIA A100-SXM4-80GB, 81920", "stderr": ""}],
    )
    proc_keep, calls_keep = _run_launcher(
        setup_keep,
        ["-Gpu", "A100", "-Session", "existing-vm", "-ReuseSession", "-KeepSession", "-MinGpuMemGB", "60"],
    )
    assert proc_keep.returncode == 0, proc_keep.stdout + proc_keep.stderr
    assert len([c for c in calls_keep if c["cmd"] == "exec" and c["exec_kind"] == "bootstrap"]) == 1
    assert len([c for c in calls_keep if c["cmd"] == "stop"]) == 0


def test_explicit_min_gpu_mem_zero_also_skips_probe(tmp_path: Path) -> None:
    """Explicit -MinGpuMemGB 0 behaves identically to omitted default (no nvidia-smi probe)."""
    setup = _setup_fake_colab(tmp_path, probes=[])
    proc, calls = _run_launcher(setup, ["-Gpu", "A100", "-MinGpuMemGB", "0"])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert [c for c in calls if c["cmd"] == "exec" and c["exec_kind"] == "gpu_probe"] == []
    assert len([c for c in calls if c["cmd"] == "exec" and c["exec_kind"] == "bootstrap"]) == 1
    _assert_all_created_sessions_stopped(calls)


def test_failed_stop_on_rejected_session_retries_stop_in_finally_and_aborts(tmp_path: Path) -> None:
    """If stopping a rejected session returns non-zero, launcher aborts and finally attempts stop again."""
    setup = _setup_fake_colab(
        tmp_path,
        probes=[{"rc": 0, "stdout": "NVIDIA A100-SXM4-40GB, 40960", "stderr": ""}],
        stop_rc=1,
    )
    proc, calls = _run_launcher(
        setup,
        ["-Gpu", "A100", "-MinGpuMemGB", "60", "-RetryAlloc", "3", "-RetryDelaySeconds", "0"],
    )
    combined = proc.stdout + "\n" + proc.stderr
    assert proc.returncode != 0, combined
    # Must NOT allocate a second session on top of an unstopped session, and finally must retry stop.
    assert len([c for c in calls if c["cmd"] == "new"]) == 1
    assert len([c for c in calls if c["cmd"] == "stop"]) == 2
    assert len([c for c in calls if c["cmd"] == "exec" and c["exec_kind"] == "bootstrap"]) == 0

