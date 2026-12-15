"""Remote bootstrap script executed inside a Vast.ai GPU instance by tools/vast_launch.py.

Pure ASCII, pure Python stdlib, zero secrets embedded in source:
- Reads /workspace/_ecc_secrets.json into memory and immediately unlinks it from disk.
- Reads /workspace/_ecc_job.json (repo, branch, commit, W&B metadata, requirements, command).
- Prints hardware summary (nvidia-smi, PyTorch/CUDA/bf16, /workspace disk space).
- Clones (or updates) the exact pinned commit into /workspace/work and strips credentials
  from .git/config immediately.
- Installs requirements.txt + wandb + accelerate (+ monitor wheel if present) with
  `pip install -q`, keeping the container image's PyTorch intact (never reinstalling torch).
- Streams `bash -lc <cmd>` stdout/stderr line-by-line with secret redaction, never passing
  GITHUB_TOKEN to the child environment, and always writes /workspace/ecc_job.exitcode
  at the end (both on success and on failure).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

WORKSPACE_DIR = Path("/workspace")
SECRETS_PATH = Path("/workspace/_ecc_secrets.json")
JOB_PATH = Path("/workspace/_ecc_job.json")
MONITOR_WHEEL_PATH = Path("/workspace/experiment_monitor-0.1.0-py3-none-any.whl")
WORK_DIR = Path("/workspace/work")
EXITCODE_PATH = Path("/workspace/ecc_job.exitcode")
REQ_MARKER_PATH = Path("/tmp/.ecc_req_sha256")
WANDB_CACHE_DIR = Path("/tmp/wandb-cache")
EXIT_CUDA_UNAVAILABLE = 16

REDACTED = "[REDACTED]"
_INLINE_REDACT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(https?://x-access-token:)[^@\s/]+(@)", re.IGNORECASE), rf"\1{REDACTED}\2"),
    (re.compile(r"\bhf_[A-Za-z0-9]{8,}\b"), REDACTED),
    (re.compile(r"\b(?:ghp|gho)_[A-Za-z0-9]{16,}\b"), REDACTED),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{16,}\b"), REDACTED),
    (re.compile(r"\bwandb_v\d+_[A-Za-z0-9_-]{16,}\b"), REDACTED),
)
_TORCH_REQ_RE = re.compile(
    r"^\s*(torch|torchvision|torchaudio)(?:\s*(?:[=<>!~@;#\[]|$))",
    re.IGNORECASE,
)


def _load_and_wipe_secrets() -> dict[str, str]:
    if not SECRETS_PATH.is_file():
        return {}
    try:
        data = json.loads(SECRETS_PATH.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            return {}
        return {str(k): str(v) for k, v in data.items() if v}
    finally:
        try:
            SECRETS_PATH.unlink()
        except OSError:
            pass


def _make_redactor(secrets: dict[str, str]) -> Callable[[str], str]:
    vals = sorted(
        {v for v in secrets.values() if isinstance(v, str) and len(v) >= 6},
        key=len,
        reverse=True,
    )

    def redact(text: str) -> str:
        out = text
        for v in vals:
            if v in out:
                out = out.replace(v, REDACTED)
        for pattern, repl in _INLINE_REDACT_PATTERNS:
            out = pattern.sub(repl, out)
        return out

    return redact


def _write_exitcode(rc: int) -> None:
    try:
        EXITCODE_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = EXITCODE_PATH.with_name(EXITCODE_PATH.name + ".tmp")
        tmp.write_text(f"{int(rc)}\n", encoding="utf-8")
        os.replace(tmp, EXITCODE_PATH)
    except OSError:
        pass


def _run_stream(
    cmd: list[str] | str,
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    shell: bool = False,
    redact: Callable[[str], str] | None = None,
) -> int:
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        shell=shell,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        out = redact(line) if redact else line
        sys.stdout.write(out)
        sys.stdout.flush()
    return int(proc.wait())


def _log(msg: str, redact: Callable[[str], str] | None = None) -> None:
    ts = time.strftime("%H:%M:%S")
    text = redact(msg) if redact else msg
    print(f"[ecc-vast {ts}] {text}", flush=True)


def _filter_torch_requirements(req_file: Path) -> tuple[Path, bool]:
    """Strip direct torch/torchvision/torchaudio lines so the image's PyTorch stays intact."""
    lines = req_file.read_text(encoding="utf-8-sig").splitlines(keepends=True)
    filtered: list[str] = []
    removed = False
    for line in lines:
        if _TORCH_REQ_RE.match(line):
            removed = True
            continue
        filtered.append(line)
    if not removed:
        return req_file, False
    tmp_req = req_file.parent / ".ecc_filtered_requirements.txt"
    tmp_req.write_text("".join(filtered), encoding="utf-8")
    return tmp_req, True


def _run_bootstrap(redact_holder: list[Callable[[str], str]]) -> int:
    t0 = time.time()
    secrets = _load_and_wipe_secrets()
    redact = _make_redactor(secrets)
    redact_holder[0] = redact

    if not JOB_PATH.is_file():
        _log(f"ERROR: missing job spec at {JOB_PATH}", redact)
        return 2
    job = json.loads(JOB_PATH.read_text(encoding="utf-8-sig"))

    repo = str(job["repo"]).strip()
    branch = str(job["branch"]).strip()
    commit = str(job["commit"]).strip()
    project = str(job["project"]).strip()
    entity = str(job.get("entity") or "").strip()
    run_name = str(job["run_name"]).strip()
    account = str(job["account"]).strip()
    gpu_req = str(job.get("gpu") or "").strip()
    require_cuda = bool(job.get("require_cuda", False))
    expected_gpus = max(1, int(job.get("expected_gpus") or 1))
    cmd = str(job["cmd"]).strip()
    requirements = str(job.get("requirements") or "").strip()
    install_requirements = bool(job.get("install_requirements", True))

    _log(f"=== ECC Vast Bootstrap ({account}, GPU={gpu_req or 'unknown'}) ===", redact)
    _log(f"Repo={repo} Branch={branch} Commit={commit[:12]} RunName={run_name}", redact)

    # 1. Print hardware / runtime summary
    try:
        _run_stream(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            redact=redact,
        )
    except FileNotFoundError:
        _log("nvidia-smi not found on PATH.", redact)

    cuda_healthy = False
    cuda_err = ""
    try:
        import torch  # type: ignore[import-not-found]

        cuda_ok = bool(torch.cuda.is_available())
        dev_count = int(torch.cuda.device_count()) if cuda_ok else 0
        dev = torch.cuda.get_device_name(0) if cuda_ok and dev_count > 0 else "CPU"
        vram_gb = (
            torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if cuda_ok and dev_count > 0
            else 0.0
        )
        bf16_ok = bool(torch.cuda.is_bf16_supported()) if cuda_ok and dev_count > 0 else False
        _log(
            f"Python={sys.version.split()[0]} Torch={torch.__version__} "
            f"CUDA={torch.version.cuda} GPUs={dev_count} Device={dev} VRAM={vram_gb:.1f}GB bf16={bf16_ok}",
            redact,
        )
        if cuda_ok and dev_count >= expected_gpus:
            if require_cuda:
                _ = torch.zeros(1, device="cuda")
                for gpu_idx in range(1, expected_gpus):
                    _ = torch.zeros(1, device=f"cuda:{gpu_idx}")
                torch.cuda.synchronize()
            cuda_healthy = True
        else:
            cuda_err = (
                f"torch={torch.__version__} cuda={torch.version.cuda} "
                f"is_available={cuda_ok} device_count={dev_count} expected_gpus={expected_gpus}"
            )
    except Exception as exc:  # noqa: BLE001
        cuda_err = f"{type(exc).__name__}: {exc}"
        _log(f"Torch probe note: {exc}", redact)

    if require_cuda and not cuda_healthy:
        _log(
            f"ERROR: CUDA required (expected_gpus={expected_gpus}) but unavailable "
            f"({cuda_err or 'unknown error'}) -- aborting before clone/pip/command.",
            redact,
        )
        return EXIT_CUDA_UNAVAILABLE

    try:
        disk = shutil.disk_usage(WORKSPACE_DIR)
        _log(
            f"Disk {WORKSPACE_DIR}: free={disk.free / (1024**3):.1f}GB / "
            f"total={disk.total / (1024**3):.1f}GB",
            redact,
        )
    except OSError as exc:
        _log(f"Disk probe note: {exc}", redact)

    # 2. Clone or update repo at exact pinned commit (never leaving token in .git/config)
    gh_token = secrets.get("GITHUB_TOKEN", "")
    auth_url = (
        f"https://x-access-token:{gh_token}@github.com/{repo}.git"
        if gh_token
        else f"https://github.com/{repo}.git"
    )
    clean_url = f"https://github.com/{repo}.git"

    git_env = os.environ.copy()
    git_env["GIT_TERMINAL_PROMPT"] = "0"

    if (WORK_DIR / ".git").is_dir():
        cur_head = subprocess.check_output(
            ["git", "-C", str(WORK_DIR), "rev-parse", "HEAD"], text=True
        ).strip()
        if cur_head == commit:
            _log(f"Reusing existing {WORK_DIR} already at exact commit {commit[:12]}.", redact)
        else:
            _log(f"Reusing existing {WORK_DIR}; fetching commit {commit[:12]}...", redact)
            rc = _run_stream(
                ["git", "-C", str(WORK_DIR), "remote", "set-url", "origin", auth_url],
                env=git_env,
                redact=redact,
            )
            if rc != 0:
                return rc
            try:
                rc = _run_stream(
                    ["git", "-C", str(WORK_DIR), "fetch", "--depth", "20", "origin", branch],
                    env=git_env,
                    redact=redact,
                )
                if rc != 0:
                    rc = _run_stream(
                        ["git", "-C", str(WORK_DIR), "fetch", "origin", commit],
                        env=git_env,
                        redact=redact,
                    )
                if rc != 0:
                    return rc
            finally:
                subprocess.run(
                    ["git", "-C", str(WORK_DIR), "remote", "set-url", "origin", clean_url],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            rc = _run_stream(
                ["git", "-C", str(WORK_DIR), "checkout", "--force", commit],
                env=git_env,
                redact=redact,
            )
            if rc != 0:
                return rc
    else:
        if WORK_DIR.exists():
            shutil.rmtree(WORK_DIR, ignore_errors=True)
        _log(f"Cloning {repo} ({branch}) into {WORK_DIR}...", redact)
        try:
            rc = _run_stream(
                ["git", "clone", "--branch", branch, "--single-branch", auth_url, str(WORK_DIR)],
                env=git_env,
                redact=redact,
            )
        finally:
            if (WORK_DIR / ".git").is_dir():
                subprocess.run(
                    ["git", "-C", str(WORK_DIR), "remote", "set-url", "origin", clean_url],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
        if rc != 0:
            return rc
        rc = _run_stream(
            ["git", "-C", str(WORK_DIR), "checkout", "--force", commit],
            env=git_env,
            redact=redact,
        )
        if rc != 0:
            return rc

    head_sha = subprocess.check_output(
        ["git", "-C", str(WORK_DIR), "rev-parse", "HEAD"], text=True
    ).strip()
    if head_sha != commit:
        _log(f"ERROR: HEAD mismatch! got {head_sha}, expected {commit}", redact)
        return 3
    _log(f"Checked out exact commit {head_sha[:12]}", redact)

    # 3. Install requirements + wandb + accelerate (+ monitor wheel if present), keeping image PyTorch
    extra_pkgs = ["wandb", "accelerate"]
    if MONITOR_WHEEL_PATH.is_file():
        extra_pkgs.append(str(MONITOR_WHEEL_PATH))

    if install_requirements and requirements:
        req_file = WORK_DIR / requirements
        if req_file.is_file():
            req_bytes = req_file.read_bytes() + ("|".join(extra_pkgs)).encode("utf-8")
            req_sha = hashlib.sha256(req_bytes).hexdigest()
            prev_sha = (
                REQ_MARKER_PATH.read_text(encoding="utf-8").strip()
                if REQ_MARKER_PATH.is_file()
                else ""
            )
            if prev_sha == req_sha:
                _log(
                    f"Requirements ({requirements}) + monitor unchanged (sha {req_sha[:10]}); skipping pip.",
                    redact,
                )
            else:
                effective_req, is_temp = _filter_torch_requirements(req_file)
                try:
                    _log(
                        f"Installing {requirements} + {', '.join(extra_pkgs)} "
                        "(keeping image PyTorch intact)...",
                        redact,
                    )
                    rc = _run_stream(
                        [sys.executable, "-m", "pip", "install", "-q", "--break-system-packages", "-r", str(effective_req), *extra_pkgs],
                        cwd=WORK_DIR,
                        redact=redact,
                    )
                finally:
                    if is_temp:
                        try:
                            effective_req.unlink()
                        except OSError:
                            pass
                if rc != 0:
                    _log(f"ERROR: pip install failed (exit {rc})", redact)
                    return rc
                try:
                    REQ_MARKER_PATH.write_text(req_sha, encoding="utf-8")
                except OSError:
                    pass
                _log("Requirements installed cleanly.", redact)
        else:
            _log(
                f"WARNING: requirements file {req_file} not found; installing {', '.join(extra_pkgs)} only.",
                redact,
            )
            rc = _run_stream(
                [sys.executable, "-m", "pip", "install", "-q", "--break-system-packages", *extra_pkgs],
                cwd=WORK_DIR,
                redact=redact,
            )
            if rc != 0:
                return rc
    else:
        if MONITOR_WHEEL_PATH.is_file():
            rc = _run_stream(
                [sys.executable, "-m", "pip", "install", "-q", "--break-system-packages", str(MONITOR_WHEEL_PATH)],
                cwd=WORK_DIR,
                redact=redact,
            )
            if rc != 0:
                return rc
        _log("Skipping requirements install per job config.", redact)

    if MONITOR_WHEEL_PATH.is_file():
        rc = _run_stream(
            [
                sys.executable,
                "-c",
                "import experiment_monitor; print('[ecc-vast] Verified import experiment_monitor OK')",
            ],
            cwd=WORK_DIR,
            redact=redact,
        )
        if rc != 0:
            _log(f"ERROR: experiment_monitor import failed after install (exit {rc})", redact)
            return 4

    # 4. Build child environment (GITHUB_TOKEN is NEVER passed to training code)
    child_env = os.environ.copy()
    child_env.pop("GITHUB_TOKEN", None)
    py_bin_dir = os.path.dirname(sys.executable)
    if py_bin_dir:
        existing_path = child_env.get("PATH", "")
        parts = existing_path.split(os.pathsep) if existing_path else []
        if not parts or parts[0] != py_bin_dir:
            child_env["PATH"] = (
                f"{py_bin_dir}{os.pathsep}{existing_path}" if existing_path else py_bin_dir
            )
    if secrets.get("WANDB_API_KEY"):
        child_env["WANDB_API_KEY"] = secrets["WANDB_API_KEY"]
    if secrets.get("HF_TOKEN"):
        child_env["HF_TOKEN"] = secrets["HF_TOKEN"]
        child_env["HUGGING_FACE_HUB_TOKEN"] = secrets["HF_TOKEN"]
    if entity:
        child_env["WANDB_ENTITY"] = entity
    child_env["WANDB_PROJECT"] = project
    child_env["WANDB_CACHE_DIR"] = str(WANDB_CACHE_DIR)
    child_env["ECC_GIT_SHA"] = commit
    child_env["ECC_RUN_NAME"] = run_name
    child_env["ECC_PLATFORM"] = "vast"
    child_env["ECC_ACCOUNT"] = account
    child_env["MPLBACKEND"] = "Agg"
    child_env["PYTHONUNBUFFERED"] = "1"
    child_env["PYTHONUTF8"] = "1"
    WANDB_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # 5. Execute user command
    _log(f"Running command in {WORK_DIR}: {cmd}", redact)
    rc = _run_stream(["bash", "-lc", cmd], cwd=WORK_DIR, env=child_env, redact=redact)
    elapsed = time.time() - t0
    _log(f"Command finished with exit_code={rc} (total elapsed {elapsed:.1f}s)", redact)
    return rc


def main() -> int:
    redact_holder: list[Callable[[str], str]] = [lambda s: s]
    rc = 1
    try:
        rc = _run_bootstrap(redact_holder)
    except KeyboardInterrupt:
        _log("Interrupted inside bootstrap.", redact_holder[0])
        rc = 130
    except Exception as exc:  # noqa: BLE001
        _log(f"FATAL: unhandled bootstrap error: {type(exc).__name__}: {exc}", redact_holder[0])
        rc = 1
    finally:
        _write_exitcode(rc)
    return rc


if __name__ == "__main__":
    sys.exit(main())
