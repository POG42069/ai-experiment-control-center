"""Create/refresh the PRIVATE Kaggle dataset `<owner>/ecc-credentials` on each Kaggle account.

Why: Kaggle Secrets are not delivered to notebook versions pushed through the API (HTTP 400),
so the launch runner reads `ecc_credentials.json` from this private dataset instead.

The user runs this script themself:
    .\\.venv\\Scripts\\python.exe scripts\\setup_credentials_dataset.py
    .\\.venv\\Scripts\\python.exe scripts\\setup_credentials_dataset.py --accounts kaggle-1,kaggle-2 --add-hf-token
- W&B API key: read from Windows Credential Manager (stored earlier with add_account.py --platform wandb).
- GitHub token: read from the clipboard after you press Enter (then the clipboard is cleared).
- Hugging Face token: optional (`--hf-token` during full rotate, or `--add-hf-token` to merge only
  `HF_TOKEN` into each account's existing credentials dataset without re-entering GitHub/W&B credentials).
Values are never printed; the staging file is overwritten and deleted after upload.
The dataset is created PRIVATE (the --public flag is never passed).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ecc.launch.service import build_launch_service  # noqa: E402
from ecc.redact import redact  # noqa: E402
from ecc.secrets import SecretStore  # noqa: E402
from ecc.service import build_service  # noqa: E402

SLUG = "ecc-credentials"


def _clipboard() -> str:
    ps = ["powershell", "-NoProfile", "-NonInteractive", "-Command"]
    try:
        p = subprocess.run(ps + ["[Console]::OutputEncoding=[Text.Encoding]::UTF8; Get-Clipboard -Raw"],
                           capture_output=True, timeout=15)
        return p.stdout.decode("utf-8", "replace").strip()
    finally:
        subprocess.run(ps + ["Set-Clipboard -Value ' '"], capture_output=True, timeout=15)


def _kaggle(nick: str, token: str, args: list[str]) -> subprocess.CompletedProcess:
    cfg = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "ai-ecc" / "kaggle" / nick
    cfg.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("KAGGLE_")}
    env.update(KAGGLE_API_TOKEN=token, KAGGLE_CONFIG_DIR=str(cfg), PYTHONIOENCODING="utf-8")
    assert "--public" not in args and "-u" not in args, "datasets must stay private"
    exe = Path(sys.executable).parent / "kaggle.exe"
    return subprocess.run([str(exe), *args], env=env, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=600)


def merge_credentials(existing: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    """Return a new credentials dict with ``updates`` merged into ``existing``."""
    if not isinstance(existing, dict):
        raise TypeError(f"existing credentials must be a dict, got {type(existing).__name__}")
    if not isinstance(updates, dict):
        raise TypeError(f"credential updates must be a dict, got {type(updates).__name__}")
    merged = dict(existing)
    merged.update(updates)
    return merged


def _is_valid_hf_token(token: str) -> bool:
    return (
        isinstance(token, str)
        and token.startswith("hf_")
        and len(token) > len("hf_")
        and not any(c.isspace() for c in token)
    )


def _prompt_hf_token() -> str | None:
    input("Copy your Hugging Face token (hf_...) to the clipboard, then press Enter... ")
    hf_token = _clipboard()
    if not _is_valid_hf_token(hf_token):
        print("Clipboard does not contain a Hugging Face token (expected hf_...). Nothing uploaded.")
        return None
    print(f"Hugging Face token read ({len(hf_token)} chars); clipboard cleared.")
    return hf_token


def _sanitize_output(text: str, secret_values: Sequence[str]) -> str:
    out = text
    for v in secret_values:
        if v:
            out = out.replace(v, "***")
    return redact(out)


def _dataset_missing_output(text: str) -> bool:
    lower = text.lower()
    if not lower.strip():
        return True
    return any(
        marker in lower
        for marker in ("404", "403", "not found", "does not exist", "forbidden", "no dataset")
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--accounts", default="", help="comma list of nicknames (default: all Kaggle accounts)")
    ap.add_argument("--wandb-account", default="", help="wandb nickname in keyring (default: first one)")
    hf_group = ap.add_mutually_exclusive_group()
    hf_group.add_argument(
        "--add-hf-token",
        action="store_true",
        help="merge HF_TOKEN into each account's existing credentials dataset without re-entering GitHub/W&B credentials",
    )
    hf_group.add_argument(
        "--hf-token",
        action="store_true",
        help="in full rotate mode, also read HF_TOKEN from clipboard after the GitHub token",
    )
    ap.add_argument(
        "--from-keyring",
        action="store_true",
        help="read HF_TOKEN from ECC SecretStore (huggingface:<--hf-nickname>) instead of clipboard",
    )
    ap.add_argument(
        "--hf-nickname",
        default="hf-main",
        help="SecretStore nickname under 'huggingface' when --from-keyring is set (default: hf-main)",
    )
    a = ap.parse_args(argv)

    if a.from_keyring and not (a.add_hf_token or a.hf_token):
        print("ERROR: --from-keyring requires --add-hf-token or --hf-token.")
        return 2

    svc = build_service()
    launch = build_launch_service(svc)
    secrets = SecretStore()
    accounts = svc.list_accounts()
    kaggle = [x.nickname for x in accounts if x.platform == "kaggle"]
    if a.accounts:
        kaggle = [n for n in kaggle if n in {s.strip() for s in a.accounts.split(",")}]

    if a.add_hf_token:
        if not kaggle:
            print("Need >=1 Kaggle account.")
            return 1
        if a.from_keyring:
            hf_token = secrets.get("huggingface", a.hf_nickname) or ""
            if not _is_valid_hf_token(hf_token):
                print(
                    f"Missing or invalid Hugging Face token at huggingface:{a.hf_nickname} in ECC SecretStore "
                    "(run tools\\save_hf_key.py first)."
                )
                return 1
            print(f"Hugging Face token read from keyring (huggingface:{a.hf_nickname}, {len(hf_token)} chars).")
        else:
            hf_token = _prompt_hf_token()
            if hf_token is None:
                return 1

        rc_all = 0
        for nick in kaggle:
            token = secrets.get("kaggle", nick)
            owner = launch.account_owner(nick)
            if not token or not owner:
                print(f"{nick:9s} SKIP (missing Kaggle token or owner)")
                rc_all = 1
                continue
            ref = f"{owner}/{SLUG}"
            stage = Path(tempfile.mkdtemp(prefix="ecc_cred_"))
            cred_file = stage / "ecc_credentials.json"
            base_secrets = [hf_token, token]
            try:
                dl = _kaggle(
                    nick,
                    token,
                    ["datasets", "download", "-d", ref, "-p", str(stage), "--unzip", "-q"],
                )
                if dl.returncode != 0:
                    dl_out = (dl.stdout or "") + (dl.stderr or "")
                    if _dataset_missing_output(dl_out):
                        print(f"{nick:9s} {ref:40s} SKIP (no existing credentials dataset; run a full setup first)")
                    else:
                        print(f"{nick:9s} {ref:40s} FAILED {_sanitize_output(dl_out, base_secrets).strip()[:200]}")
                    rc_all = 1
                    continue

                if not cred_file.is_file():
                    print(f"{nick:9s} {ref:40s} SKIP (no existing credentials dataset; run a full setup first)")
                    rc_all = 1
                    continue

                try:
                    existing = json.loads(cred_file.read_text(encoding="utf-8"))
                    merged = merge_credentials(existing, {"HF_TOKEN": hf_token})
                except (json.JSONDecodeError, TypeError, ValueError) as exc:
                    print(f"{nick:9s} {ref:40s} FAILED (invalid ecc_credentials.json: {type(exc).__name__})")
                    rc_all = 1
                    continue

                all_secrets = (
                    base_secrets
                    + [v for v in existing.values() if isinstance(v, str) and v]
                    + [v for v in merged.values() if isinstance(v, str) and v]
                )
                cred_file.write_text(json.dumps(merged), encoding="utf-8")
                (stage / "dataset-metadata.json").write_text(
                    json.dumps({"title": SLUG, "id": ref, "licenses": [{"name": "other"}]}),
                    encoding="utf-8",
                )
                p = _kaggle(nick, token, ["datasets", "version", "-p", str(stage), "-m", "add HF token", "-q"])
                out = _sanitize_output((p.stdout or "") + (p.stderr or ""), all_secrets)
                print(
                    f"{nick:9s} {ref:40s} {'OK versioned' if p.returncode == 0 else 'FAILED'} "
                    f"{out.strip()[:200]}"
                )
                rc_all = max(rc_all, 0 if p.returncode == 0 else 1)
            finally:
                if cred_file.exists():
                    cred_file.write_text("{}", encoding="utf-8")
                shutil.rmtree(stage, ignore_errors=True)
        print("Done. Datasets are PRIVATE. Kaggle may take ~1 minute to process a new dataset.")
        return rc_all

    wandb_nicks = [x.nickname for x in accounts if x.platform == "wandb"]
    wnick = a.wandb_account or (wandb_nicks[0] if wandb_nicks else "")
    wandb_key = secrets.get("wandb", wnick) if wnick else None
    if not kaggle or not wandb_key:
        print("Need >=1 Kaggle account and a stored W&B key (add_account.py --platform wandb).")
        return 1

    hf_token_prefetched: str | None = None
    if a.hf_token and a.from_keyring:
        hf_token_prefetched = secrets.get("huggingface", a.hf_nickname) or ""
        if not _is_valid_hf_token(hf_token_prefetched):
            print(
                f"Missing or invalid Hugging Face token at huggingface:{a.hf_nickname} in ECC SecretStore "
                "(run tools\\save_hf_key.py first)."
            )
            return 1
        print(f"Hugging Face token read from keyring (huggingface:{a.hf_nickname}, {len(hf_token_prefetched)} chars).")

    input("Copy your GitHub fine-grained token (github_pat_...) to the clipboard, then press Enter... ")
    gh_token = _clipboard()
    if not gh_token.startswith(("github_pat_", "ghp_")) or any(c.isspace() for c in gh_token):
        print("Clipboard does not contain a GitHub token (expected github_pat_...). Nothing uploaded.")
        return 1
    print(f"GitHub token read ({len(gh_token)} chars); clipboard cleared. W&B key read from keyring ({wnick}).")

    payload: dict[str, Any] = {"WANDB_API_KEY": wandb_key, "GITHUB_TOKEN": gh_token}
    secret_values = [wandb_key, gh_token]
    if a.hf_token:
        hf_token = hf_token_prefetched if hf_token_prefetched is not None else _prompt_hf_token()
        if hf_token is None:
            return 1
        payload = merge_credentials(payload, {"HF_TOKEN": hf_token})
        secret_values.append(hf_token)

    rc_all = 0
    for nick in kaggle:
        token = secrets.get("kaggle", nick)
        owner = launch.account_owner(nick)
        if not token or not owner:
            print(f"{nick:9s} SKIP (missing Kaggle token or owner)")
            rc_all = 1
            continue
        ref = f"{owner}/{SLUG}"
        stage = Path(tempfile.mkdtemp(prefix="ecc_cred_"))
        cred_file = stage / "ecc_credentials.json"
        try:
            cred_file.write_text(json.dumps(payload), encoding="utf-8")
            (stage / "dataset-metadata.json").write_text(json.dumps({
                "title": SLUG, "id": ref, "licenses": [{"name": "other"}],
            }), encoding="utf-8")
            exists = _kaggle(nick, token, ["datasets", "status", ref]).returncode == 0
            args = (["datasets", "version", "-p", str(stage), "-m", "rotate credentials", "-q"] if exists
                    else ["datasets", "create", "-p", str(stage), "-q"])
            p = _kaggle(nick, token, args)
            out = _sanitize_output((p.stdout or "") + (p.stderr or ""), secret_values + [token])
            state = "versioned" if exists else "created"
            print(f"{nick:9s} {ref:40s} {'OK ' + state if p.returncode == 0 else 'FAILED'} "
                  f"{out.strip()[:200]}")
            rc_all = max(rc_all, 0 if p.returncode == 0 else 1)
        finally:
            if cred_file.exists():
                cred_file.write_text("{}", encoding="utf-8")
            shutil.rmtree(stage, ignore_errors=True)
    print("Done. Datasets are PRIVATE. Kaggle may take ~1 minute to process a new dataset.")
    return rc_all


if __name__ == "__main__":
    raise SystemExit(main())
