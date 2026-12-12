"""Remote bootstrap script executed inside a Google Colab VM by tools/launch_colab.ps1.

Pure ASCII, self-contained, zero secrets embedded in source:
- Reads /tmp/.ecc_secrets.json (uploaded via `colab upload`) into memory and immediately
  unlinks it from disk.
- Reads /tmp/.ecc_job.json (repo, branch, commit, W&B metadata, requirements, command).
- Clones (or updates in a reused session) the exact pinned commit into /content/work,
  then strips credentials from .git/config immediately.
- Installs requirements (cached by SHA-256 hash when reusing a VM) + ensures wandb is present.
- Streams the command's stdout/stderr line-by-line with secret redaction and exits with
  the command's exact exit code.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

SECRETS_PATH = Path("/content/_ecc_secrets.json")
JOB_PATH = Path("/content/_ecc_job.json")
MONITOR_WHEEL_PATH = Path("/content/experiment_monitor-0.1.0-py3-none-any.whl")
WORK_DIR = Path("/content/work")
REQ_MARKER_PATH = Path("/tmp/.ecc_req_sha256")


def _load_and_wipe_secrets() -> dict[str, str]:
    if not SECRETS_PATH.is_file():
        return {}
    try:
        data = json.loads(SECRETS_PATH.read_text(encoding="utf-8-sig"))
        return {str(k): str(v) for k, v in data.items() if v}
    finally:
        try:
            SECRETS_PATH.unlink()
        except OSError:
            pass


def _make_redactor(secrets: dict[str, str]):
    vals = sorted({v for v in secrets.values() if isinstance(v, str) and len(v) >= 6}, key=len, reverse=True)

    def redact(text: str) -> str:
        for v in vals:
            if v in text:
                text = text.replace(v, "[REDACTED]")
        return text

    return redact


def _run_stream(
    cmd: list[str] | str,
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    shell: bool = False,
    redact=None,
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


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[ecc-colab {ts}] {msg}", flush=True)


def main() -> int:
    t0 = time.time()
    secrets = _load_and_wipe_secrets()
    redact = _make_redactor(secrets)

    if not JOB_PATH.is_file():
        _log(f"ERROR: missing job spec at {JOB_PATH}")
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
    cmd = str(job["cmd"]).strip()
    requirements = str(job.get("requirements") or "").strip()
    install_requirements = bool(job.get("install_requirements", True))

    _log(f"=== ECC Colab Bootstrap ({account}, requested GPU={gpu_req or 'CPU'}) ===")
    _log(f"Repo={repo} Branch={branch} Commit={commit[:12]} RunName={run_name}")

    # 1. Print hardware / runtime summary
    _run_stream(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], redact=redact)
    try:
        import torch  # type: ignore

        dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        vram_gb = (
            torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if torch.cuda.is_available()
            else 0.0
        )
        _log(
            f"Python={sys.version.split()[0]} Torch={torch.__version__} "
            f"CUDA={torch.version.cuda} Device={dev} VRAM={vram_gb:.1f}GB "
            f"bf16={torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False}"
        )
    except Exception as exc:
        _log(f"Torch probe note: {exc}")

    disk = shutil.disk_usage("/content")
    _log(f"Disk /content: free={disk.free / (1024**3):.1f}GB / total={disk.total / (1024**3):.1f}GB")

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
            _log(f"Reusing existing {WORK_DIR} already at exact commit {commit[:12]}.")
        else:
            _log(f"Reusing existing {WORK_DIR}; fetching commit {commit[:12]}...")
            rc = _run_stream(["git", "-C", str(WORK_DIR), "remote", "set-url", "origin", auth_url], env=git_env, redact=redact)
            if rc != 0:
                return rc
            try:
                rc = _run_stream(
                    ["git", "-C", str(WORK_DIR), "fetch", "--depth", "20", "origin", branch],
                    env=git_env,
                    redact=redact,
                )
                if rc != 0:
                    rc = _run_stream(["git", "-C", str(WORK_DIR), "fetch", "origin", commit], env=git_env, redact=redact)
                if rc != 0:
                    return rc
            finally:
                subprocess.run(
                    ["git", "-C", str(WORK_DIR), "remote", "set-url", "origin", clean_url],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            rc = _run_stream(["git", "-C", str(WORK_DIR), "checkout", "--force", commit], env=git_env, redact=redact)
            if rc != 0:
                return rc
    else:
        if WORK_DIR.exists():
            shutil.rmtree(WORK_DIR, ignore_errors=True)
        _log(f"Cloning {repo} ({branch}) into {WORK_DIR}...")
        rc = _run_stream(
            ["git", "clone", "--branch", branch, "--single-branch", auth_url, str(WORK_DIR)],
            env=git_env,
            redact=redact,
        )
        if rc != 0:
            return rc
        subprocess.run(
            ["git", "-C", str(WORK_DIR), "remote", "set-url", "origin", clean_url],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        rc = _run_stream(["git", "-C", str(WORK_DIR), "checkout", "--force", commit], env=git_env, redact=redact)
        if rc != 0:
            return rc

    head_sha = subprocess.check_output(
        ["git", "-C", str(WORK_DIR), "rev-parse", "HEAD"], text=True
    ).strip()
    if head_sha != commit:
        _log(f"ERROR: HEAD mismatch! got {head_sha}, expected {commit}")
        return 3
    _log(f"Checked out exact commit {head_sha}")

    # 3. Install requirements + ECC experiment_monitor wheel (skip if already installed with identical hash on reused VM)
    extra_pkgs = ["wandb", "accelerate"]
    if MONITOR_WHEEL_PATH.is_file():
        extra_pkgs.append(str(MONITOR_WHEEL_PATH))
    if install_requirements and requirements:
        req_file = WORK_DIR / requirements
        if req_file.is_file():
            req_bytes = req_file.read_bytes() + ("|".join(extra_pkgs)).encode("utf-8")
            req_sha = hashlib.sha256(req_bytes).hexdigest()
            prev_sha = REQ_MARKER_PATH.read_text(encoding="utf-8").strip() if REQ_MARKER_PATH.is_file() else ""
            if prev_sha == req_sha:
                _log(f"Requirements ({requirements}) + monitor unchanged (cached sha {req_sha[:10]}); skipping pip.")
            else:
                _log(f"Installing {requirements} + {', '.join(extra_pkgs)} (keeping Colab PyTorch intact)...")
                rc = _run_stream(
                    [sys.executable, "-m", "pip", "install", "-q", "-r", str(req_file), *extra_pkgs],
                    cwd=WORK_DIR,
                    redact=redact,
                )
                if rc != 0:
                    _log(f"ERROR: pip install failed (exit {rc})")
                    return rc
                REQ_MARKER_PATH.write_text(req_sha, encoding="utf-8")
                _log("Requirements + experiment_monitor installed cleanly.")
        else:
            _log(f"WARNING: requirements file {req_file} not found; installing monitor/wandb only.")
            rc = _run_stream([sys.executable, "-m", "pip", "install", "-q", *extra_pkgs], cwd=WORK_DIR, redact=redact)
            if rc != 0:
                return rc
    else:
        if MONITOR_WHEEL_PATH.is_file():
            _run_stream([sys.executable, "-m", "pip", "install", "-q", str(MONITOR_WHEEL_PATH)], cwd=WORK_DIR, redact=redact)
        _log("Skipping requirements install per job config.")

    if MONITOR_WHEEL_PATH.is_file():
        rc = _run_stream(
            [sys.executable, "-c", "import experiment_monitor; print('[ecc-colab] Verified import experiment_monitor OK')"],
            cwd=WORK_DIR,
            redact=redact,
        )
        if rc != 0:
            _log(f"ERROR: experiment_monitor import failed after install (exit {rc})")
            return 4

    # 4. Build child environment (NO GITHUB_TOKEN exposed to training code)
    child_env = os.environ.copy()
    if secrets.get("WANDB_API_KEY"):
        child_env["WANDB_API_KEY"] = secrets["WANDB_API_KEY"]
    if secrets.get("HF_TOKEN"):
        child_env["HF_TOKEN"] = secrets["HF_TOKEN"]
        child_env["HUGGING_FACE_HUB_TOKEN"] = secrets["HF_TOKEN"]
    if entity:
        child_env["WANDB_ENTITY"] = entity
    child_env["WANDB_PROJECT"] = project
    child_env["WANDB_CACHE_DIR"] = "/tmp/wandb-cache"
    child_env["ECC_GIT_SHA"] = commit
    child_env["ECC_RUN_NAME"] = run_name
    child_env["ECC_PLATFORM"] = "colab"
    child_env["ECC_ACCOUNT"] = account
    child_env["MPLBACKEND"] = "Agg"
    child_env["PYTHONUNBUFFERED"] = "1"
    child_env["PYTHONUTF8"] = "1"
    os.makedirs("/tmp/wandb-cache", exist_ok=True)

    # 5. Execute user command
    _log(f"Running command in {WORK_DIR}: {cmd}")
    rc = _run_stream(["bash", "-lc", cmd], cwd=WORK_DIR, env=child_env, redact=redact)
    elapsed = time.time() - t0
    _log(f"Command finished with exit_code={rc} (total elapsed {elapsed:.1f}s)")
    return rc


if __name__ == "__main__":
    sys.exit(main())
