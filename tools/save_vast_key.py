"""Save a Vast.ai API key from the Windows clipboard into Windows Credential Manager.

Usage (from the ECC repo root, AFTER copying the key to the clipboard):
    .\\.venv\\Scripts\\python.exe tools\\save_vast_key.py [--nickname vast-1]

- Reads the key from the clipboard, then clears the clipboard immediately.
- Stores it with ``SecretStore`` (keyring service ``ai-ecc``, username ``vast:<nickname>``).
- Never prints, logs or writes the key to disk; only its length is shown.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nickname", default="vast-1", help="secret nickname (default: vast-1)")
    args = ap.parse_args()

    key = read_clipboard_and_clear()
    if not key or any(ch.isspace() for ch in key) or len(key) < 20:
        print("Clipboard does not look like a Vast API key (empty, contains spaces, or too short). Nothing saved; clipboard cleared.")
        return 1
    ref = SecretStore().set("vast", args.nickname, key)
    print(f"Saved Vast API key ({len(key)} chars) to Windows Credential Manager as ai-ecc / {ref}. Clipboard cleared.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
