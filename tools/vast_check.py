"""Read-only Vast.ai check: account balance + cheapest on-demand offers for given GPUs. Rents nothing.

Key is read from Windows Credential Manager (ai-ecc / vast:<nickname>) and passed in-process via VAST_API_KEY;
it is never printed or written to disk.

Usage:
    .\\.venv\\Scripts\\python.exe tools\\vast_check.py [--nickname vast-1] [--gpus A100_SXM4 A100_PCIE H100_SXM H100_PCIE] [--min-ram 75] [--limit 5] [--out FILE]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ecc.secrets import SecretStore  # noqa: E402
from vast_launch import install_vast_ca_bundle_fix  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nickname", default="vast-1")
    ap.add_argument("--gpus", nargs="+", default=["A100_SXM4", "A100_PCIE", "H100_SXM", "H100_PCIE", "H100_NVL", "RTX_PRO_6000"])
    ap.add_argument("--min-ram", type=float, default=75.0, help="min GPU RAM in GB")
    ap.add_argument("--disk", type=float, default=150.0, help="disk GiB used for storage pricing")
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    key = SecretStore().get("vast", args.nickname)
    if not key:
        print(f"No Vast key found for vast:{args.nickname}")
        return 1
    os.environ["VAST_API_KEY"] = key
    install_vast_ca_bundle_fix()
    from vastai import VastAI  # noqa: E402

    vast = VastAI(raw=True, quiet=True)
    lines = []
    try:
        u = vast.show_user()
        if isinstance(u, str):
            u = json.loads(u)
        keep = {k: u.get(k) for k in ("credit", "balance", "credit_balance", "billing_creditonly", "email_verified") if isinstance(u, dict) and k in u}
        lines.append(f"USER ok: {keep}")
    except Exception as e:  # noqa: BLE001
        lines.append(f"USER error: {type(e).__name__}: {str(e)[:200]}")
    for g in args.gpus:
        q = f"gpu_name={g} num_gpus=1 gpu_ram>={args.min_ram} reliability>0.98 rentable=true verified=true"
        try:
            offers = vast.search_offers(q, order="dph_total", limit=args.limit, storage=args.disk)
            if isinstance(offers, str):
                offers = json.loads(offers)
            lines.append(f"--- {g}: {len(offers)} offers (disk {args.disk:g} GiB)")
            for o in offers[: args.limit]:
                lines.append(
                    f"  id={o.get('id')} {o.get('gpu_name')} {round((o.get('gpu_ram') or 0)/1024, 1)}GB "
                    f"$/h={o.get('dph_total'):.3f} rel={o.get('reliability')} cpu_ram={round((o.get('cpu_ram') or 0)/1024)}GB "
                    f"disk={o.get('disk_space')} down={o.get('inet_down')}Mb geo={o.get('geolocation')} cuda={o.get('cuda_max_good')}"
                )
        except Exception as e:  # noqa: BLE001
            lines.append(f"--- {g}: error {type(e).__name__}: {str(e)[:200]}")
    text = "\n".join(lines) + "\nDONE\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
