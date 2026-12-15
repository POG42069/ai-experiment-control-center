"""Read-only Hugging Face Hub hot-storage inspector for ECC.

Usage (from the ECC repo root):
    .\\.venv\\Scripts\\python.exe tools\\hf_check.py [--nickname hf-main] [--prefix <prefix>] [--json]

Checks the stored ``huggingface:<nickname>`` token (or ``HF_TOKEN`` env fallback), prints the
authenticated username, lists private model/dataset repositories and their exact storage sizes
against the 100 GB free private tier, and highlights leftover ``smoke`` repositories to prune.
Strictly read-only; never prints tokens and never modifies repositories.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

ECC_ROOT = Path(__file__).resolve().parents[1]
if str(ECC_ROOT) not in sys.path:
    sys.path.insert(0, str(ECC_ROOT))

from ecc.secrets import SecretStore  # noqa: E402

FREE_PRIVATE_QUOTA_GB = 100.0


def _default_api_factory(token: str) -> Any:
    from huggingface_hub import HfApi  # noqa: PLC0415

    return HfApi(token=token)


def _repo_tree_bytes(api: Any, repo_id: str, repo_type: str) -> int:
    total = 0
    for entry in api.list_repo_tree(repo_id, recursive=True, repo_type=repo_type):
        size = getattr(entry, "size", None)
        if isinstance(size, (int, float)) and size > 0:
            total += int(size)
    return total


def main(
    argv: Sequence[str] | None = None,
    *,
    secret_store: Any | None = None,
    api_factory: Callable[[str], Any] | None = None,
) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nickname", default="hf-main", help="SecretStore nickname under 'huggingface' (default: hf-main)")
    ap.add_argument("--author", default="", help="Override HF namespace/org to inspect (default: authenticated user)")
    ap.add_argument("--prefix", default="", help="Optional repo-name prefix filter (matches suffix after 'owner/')")
    ap.add_argument("--json", action="store_true", dest="as_json", help="Print machine-readable JSON summary")
    args = ap.parse_args(list(argv) if argv is not None else None)

    store = secret_store if secret_store is not None else SecretStore()
    token = store.get("huggingface", args.nickname) or os.environ.get("HF_TOKEN", "").strip()
    if not token:
        print(
            f"Missing Hugging Face token (huggingface:{args.nickname} in ECC SecretStore or HF_TOKEN env). "
            "Run tools\\save_hf_key.py first."
        )
        return 1

    factory = api_factory or _default_api_factory
    try:
        api = factory(token)
    except ImportError:
        print("Missing huggingface_hub package in ECC venv. Install with: .\\.venv\\Scripts\\python.exe -m pip install huggingface_hub")
        return 1

    try:
        who = dict(api.whoami())
    except Exception as exc:  # noqa: BLE001
        safe = str(exc).replace(token, "[REDACTED]")
        print(f"ERROR: Hugging Face whoami failed ({type(exc).__name__}: {safe})")
        return 1

    user = str(who.get("name") or "unknown")
    author = str(args.author).strip() or user
    prefix = str(args.prefix).strip()

    repos: list[dict[str, Any]] = []
    warnings: list[str] = []
    for repo_type, list_fn in (("model", api.list_models), ("dataset", api.list_datasets)):
        try:
            try:
                repo_iter = list_fn(author=author, expand=["private"])
            except TypeError:
                repo_iter = list_fn(author=author)
            repo_list = list(repo_iter)
        except Exception as exc:  # noqa: BLE001
            safe = str(exc).replace(token, "[REDACTED]")
            warnings.append(f"list_{repo_type}s failed ({type(exc).__name__}: {safe})")
            continue
        for info in repo_list:
            if not bool(getattr(info, "private", False)):
                continue
            repo_id = str(getattr(info, "id", "") or "")
            short_name = repo_id.split("/", 1)[-1]
            if prefix and not short_name.startswith(prefix):
                continue
            used_storage = getattr(info, "used_storage", None)
            if not (isinstance(used_storage, (int, float)) and used_storage >= 0) and hasattr(api, "repo_info"):
                try:
                    detail = api.repo_info(repo_id, repo_type=repo_type, expand=["usedStorage"])
                    used_storage = getattr(detail, "used_storage", None)
                except TypeError:
                    try:
                        detail = api.repo_info(repo_id, repo_type=repo_type)
                        used_storage = getattr(detail, "used_storage", None)
                    except Exception:  # noqa: BLE001
                        used_storage = None
                except Exception as exc:  # noqa: BLE001
                    safe = str(exc).replace(token, "[REDACTED]")
                    warnings.append(f"repo_info failed for {repo_id} ({type(exc).__name__}: {safe})")
                    used_storage = None
            if isinstance(used_storage, (int, float)) and used_storage >= 0:
                size_bytes = int(used_storage)
                size_source = "used_storage"
            else:
                try:
                    size_bytes = _repo_tree_bytes(api, repo_id, repo_type)
                    size_source = "head_tree"
                except Exception as exc:  # noqa: BLE001
                    safe = str(exc).replace(token, "[REDACTED]")
                    warnings.append(f"tree scan failed for {repo_id} ({type(exc).__name__}: {safe})")
                    size_bytes = 0
                    size_source = "unavailable"
            repos.append(
                {
                    "repo_id": repo_id,
                    "repo_type": repo_type,
                    "size_bytes": size_bytes,
                    "size_gb": round(size_bytes / 1e9, 3),
                    "size_source": size_source,
                    "is_smoke": "smoke" in short_name.lower(),
                }
            )

    repos.sort(key=lambda r: (-int(r["size_bytes"]), str(r["repo_id"])))
    total_bytes = sum(int(r["size_bytes"]) for r in repos)
    smoke_repos = [str(r["repo_id"]) for r in repos if r["is_smoke"]]

    summary = {
        "user": user,
        "author": author,
        "prefix": prefix,
        "private_repo_count": len(repos),
        "total_private_bytes": total_bytes,
        "total_private_gb": round(total_bytes / 1e9, 3),
        "free_private_quota_gb": FREE_PRIVATE_QUOTA_GB,
        "smoke_repos": smoke_repos,
        "warnings": warnings,
        "repos": repos,
    }

    if args.as_json:
        print(json.dumps(summary, indent=2))
        return 0

    pct = (total_bytes / (FREE_PRIVATE_QUOTA_GB * 1e9)) * 100.0
    print(f"HF user={user} author={author} | private repos={len(repos)} | total={total_bytes/1e9:.2f} GB / {FREE_PRIVATE_QUOTA_GB:.0f} GB ({pct:.1f}%)")
    for w in warnings:
        print(f"WARNING: {w}")
    if smoke_repos:
        print(f"WARNING: {len(smoke_repos)} smoke repo(s) still using private storage: {', '.join(smoke_repos)}")
    for r in repos:
        tag = " [SMOKE]" if r["is_smoke"] else ""
        print(f"  {r['size_bytes']/1e9:6.2f} GB | {r['repo_type']:7s} | {r['repo_id']}{tag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
