"""Save a Hugging Face access token from the Windows clipboard into Windows Credential Manager.

Usage (from the ECC repo root, AFTER copying a fine-grained ``hf_...`` token to the clipboard):
    .\\.venv\\Scripts\\python.exe tools\\save_hf_key.py [--nickname hf-main] [--no-verify]

- Reads the token from the clipboard and immediately clears the clipboard.
- Optionally verifies the token via ``huggingface_hub.HfApi(token=...).whoami()`` without printing it.
- Stores it with ``SecretStore`` (keyring service ``ai-ecc``, username ``huggingface:<nickname>``).
- Never prints, logs, or writes the token to disk; only its length and authenticated username are shown.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

ECC_ROOT = Path(__file__).resolve().parents[1]
if str(ECC_ROOT) not in sys.path:
    sys.path.insert(0, str(ECC_ROOT))

from ecc.secrets import SecretStore  # noqa: E402

PS = ["powershell", "-NoProfile", "-NonInteractive", "-Command"]


def read_clipboard_and_clear() -> str:
    try:
        proc = subprocess.run(
            PS + ["[Console]::OutputEncoding=[Text.Encoding]::UTF8; Get-Clipboard -Raw"],
            capture_output=True,
            timeout=15,
        )
        value = proc.stdout.decode("utf-8", errors="replace").strip()
    finally:
        subprocess.run(PS + ["Set-Clipboard -Value ' '"], capture_output=True, timeout=15)
    return value


def is_valid_hf_token(token: str) -> bool:
    return (
        isinstance(token, str)
        and token.startswith("hf_")
        and len(token) >= 10
        and not any(ch.isspace() for ch in token)
    )


def _default_whoami(token: str) -> dict[str, Any]:
    from huggingface_hub import HfApi  # noqa: PLC0415

    return dict(HfApi(token=token).whoami())


def main(
    argv: Sequence[str] | None = None,
    *,
    secret_store: Any | None = None,
    clipboard_reader: Callable[[], str] = read_clipboard_and_clear,
    whoami_fn: Callable[[str], dict[str, Any]] | None = None,
) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nickname", default="hf-main", help="SecretStore nickname (default: hf-main)")
    ap.add_argument("--no-verify", action="store_true", help="Skip online HfApi().whoami() check")
    args = ap.parse_args(list(argv) if argv is not None else None)

    key = clipboard_reader()
    if not is_valid_hf_token(key):
        print(
            "Clipboard does not look like a Hugging Face token (expected hf_..., >=10 chars, no spaces). "
            "Nothing saved; clipboard cleared."
        )
        return 1

    user_note = ""
    if not args.no_verify:
        checker = whoami_fn or _default_whoami
        try:
            info = checker(key)
            uname = str(info.get("name") or "unknown")
            role = str(((info.get("auth") or {}).get("accessToken") or {}).get("role") or "unknown")
            user_note = f" (authenticated user={uname}, role={role})"
            if role.lower() == "read":
                print(
                    "WARNING: token role appears to be read-only; hot-storage checkpoint uploads require "
                    "write permission on private repositories."
                )
        except ImportError:
            user_note = " (skipped online verify: huggingface_hub not installed)"
        except Exception as exc:  # noqa: BLE001
            safe_err = str(exc).replace(key, "[REDACTED]")
            print(f"ERROR: Hugging Face token verification failed ({type(exc).__name__}: {safe_err}). Nothing saved.")
            return 1

    store = secret_store if secret_store is not None else SecretStore()
    ref = store.set("huggingface", args.nickname, key)
    print(
        f"Saved Hugging Face token ({len(key)} chars) to Windows Credential Manager as ai-ecc / {ref}"
        f"{user_note}. Clipboard cleared."
    )
    print(
        "Next (propagate to Kaggle accounts without re-copying): "
        f".\\.venv\\Scripts\\python.exe scripts\\setup_credentials_dataset.py --add-hf-token --from-keyring --hf-nickname {args.nickname}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
