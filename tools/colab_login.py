"""One-time per-account OAuth2 login helper writing an isolated Google ADC JSON for colab-cli.

Tokens are stored strictly under ``%LOCALAPPDATA%\\ai-ecc\\colab\\<account>\\adc.json``
(outside any git repository) so multiple Colab Pro accounts (``colab-1``, ``colab-2``, ...)
can run in parallel without overwriting each other's credentials or session state.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from importlib import resources
from pathlib import Path

import google.auth
from google.auth.transport.requests import AuthorizedSession

from colab_cli.auth import PUBLIC_SCOPES, _run_remote_flow


def main() -> int:
    parser = argparse.ArgumentParser(description="Authenticate one isolated ECC Colab account.")
    parser.add_argument("--account", required=True, help="Account nickname (e.g. colab-1, colab-2).")
    parser.add_argument("--out", required=True, type=Path, help="Output adc.json path.")
    args = parser.parse_args()

    cfg_resource = resources.files("colab_cli").joinpath("oauth_config.json")
    client_config = json.loads(cfg_resource.read_text(encoding="utf-8"))

    print(f"=== ECC Colab Login for account: {args.account} ===")
    print("IMPORTANT: Open the URL below in the browser profile signed into this exact Colab Pro account.")
    creds = _run_remote_flow(client_config)

    raw = json.loads(creds.to_json())
    refresh_token = raw.get("refresh_token")
    if not refresh_token:
        print(
            "ERROR: Google did not return a refresh_token. Please retry and approve all requested permissions.",
            file=sys.stderr,
        )
        return 1

    adc_payload = {
        "type": "authorized_user",
        "client_id": raw["client_id"],
        "client_secret": raw["client_secret"],
        "refresh_token": refresh_token,
        "scopes": list(raw.get("scopes") or PUBLIC_SCOPES),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = args.out.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(adc_payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, args.out)

    # Verify google.auth.load_credentials_from_file accepts the saved ADC JSON cleanly.
    loaded_creds, _ = google.auth.load_credentials_from_file(str(args.out), scopes=list(PUBLIC_SCOPES))
    session = AuthorizedSession(loaded_creds)
    email = "<unknown>"
    try:
        resp = session.get("https://www.googleapis.com/oauth2/v3/userinfo", timeout=15)
        if resp.ok:
            email = str(resp.json().get("email") or "<unknown>")
    except Exception:
        pass

    print(f"\n[OK] Saved isolated ADC credentials for '{args.account}' -> {args.out}")
    print(f"[OK] Authenticated Google account: {email}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
