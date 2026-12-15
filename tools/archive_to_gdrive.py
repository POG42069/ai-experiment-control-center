"""Reusable Cold Archive CLI: Hugging Face / local artifacts -> verified .tar + SHA256 -> Google Drive.

Part of ECC's 3-tier ML storage workflow:
  1. W&B (Free 5 GB)       : telemetry, curves, and heartbeats ONLY.
  2. HF Hub Private (100 GB): hot storage for active checkpoints & predictions across Kaggle/Colab/Vast.
  3. Google Drive (5 TB)   : permanent cold archive of finished milestones & projects.

Sources (repeatable ``--source``):
  - ``hf:<owner/repo>``              Download a private HF model repo snapshot.
  - ``hf-dataset:<owner/repo>``      Download a private HF dataset repo snapshot.
  - ``hf-prefix:<owner/prefix>``     Expand to all private HF model repos under ``owner`` matching ``prefix``.
  - ``local:<path>``                 Archive a local directory or file directly.

Two-stage safe design:
  - Always packs into uncompressed ``.tar`` (fast for safetensors) + ``SHA256SUMS.txt`` + resumable
    ``archive_manifest.json`` under ``--dest-dir``.
  - ``--download-only`` stops after local packing + SHA256 (zero Drive API calls).
  - Upload supports ``--backend auto|rclone|gdrive`` with retry/backoff for transient Drive rate limits.
  - Strictly non-destructive: NEVER deletes repositories from HF or files from local sources.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Callable, Sequence

ECC_ROOT = Path(__file__).resolve().parents[1]
if str(ECC_ROOT) not in sys.path:
    sys.path.insert(0, str(ECC_ROOT))

from ecc.secrets import SecretStore  # noqa: E402


def _default_hf_api_factory(token: str) -> Any:
    from huggingface_hub import HfApi  # noqa: PLC0415

    return HfApi(token=token)


def _default_run_cmd(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        argv,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        **kwargs,
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "item"


def _tar_path(src: Path, tar_out: Path) -> None:
    tar_out.parent.mkdir(parents=True, exist_ok=True)
    tmp = tar_out.with_suffix(".tar.tmp")
    if tmp.exists():
        tmp.unlink()
    with tarfile.open(tmp, "w") as tf:
        tf.add(src, arcname=src.name)
    os.replace(tmp, tar_out)


def _load_manifest(path: Path) -> dict[str, Any]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "items": {}}


def _save_manifest(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, ensure_ascii=False)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(text, encoding="utf-8")
    try:
        os.replace(tmp, path)
    except PermissionError:
        path.write_text(text, encoding="utf-8")
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    try:
        os.replace(tmp, path)
    except PermissionError:
        path.write_text(text, encoding="utf-8")
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def _redact(text: str, secret: str) -> str:
    return text.replace(secret, "[REDACTED]") if secret and secret in text else text


def _upload_file(
    local_file: Path,
    *,
    backend: str,
    drive_folder_id: str,
    rclone_remote: str,
    run_cmd: Callable[..., subprocess.CompletedProcess[str]],
    sleep_fn: Callable[[float], None],
    max_attempts: int = 8,
) -> str:
    if backend == "rclone":
        if not rclone_remote:
            raise ValueError("--rclone-remote is required when --backend rclone is used.")
        rclone_bin = shutil.which("rclone") or "rclone"
        target = f"{rclone_remote.rstrip('/')}/{local_file.name}"
        argv = [rclone_bin, "copyto", str(local_file), target]
    elif backend == "gdrive":
        if not drive_folder_id:
            raise ValueError("--drive-folder-id is required when --backend gdrive is used.")
        gdrive_bin = shutil.which("gdrive") or "gdrive"
        argv = [gdrive_bin, "mutate", "upload", str(local_file), "--parent", drive_folder_id]
    else:
        raise ValueError(f"Unsupported upload backend: {backend!r}")

    last_err = ""
    for attempt in range(1, max(1, max_attempts) + 1):
        res = run_cmd(argv)
        out = (res.stdout or "") + "\n" + (res.stderr or "")
        if res.returncode == 0:
            if backend == "rclone":
                return f"{rclone_remote.rstrip('/')}/{local_file.name}"
            m = re.search(r"\bID:\s*([A-Za-z0-9_-]{10,})", out)
            return m.group(1) if m else "uploaded"
        last_err = out.strip()[-240:]
        if attempt < max_attempts:
            wait_s = min(90.0, 15.0 * attempt)
            print(
                f"[archive] WARN upload attempt {attempt}/{max_attempts} failed (rc={res.returncode}): "
                f"{last_err}; retrying in {wait_s:.0f}s...",
                flush=True,
            )
            sleep_fn(wait_s)
    raise RuntimeError(f"Failed to upload {local_file.name} via {backend} after {max_attempts} attempts: {last_err}")


def _expand_sources(raw_sources: Sequence[str], hf_api: Any | None, *, hf_token: str = "") -> list[tuple[str, str, str]]:
    """Return list of ``(key, kind, target)`` triples where kind in {'hf', 'hf-dataset', 'local'}."""
    expanded: list[tuple[str, str, str]] = []
    seen_local_names: dict[str, int] = {}
    for raw in raw_sources:
        spec = str(raw).strip()
        if spec.startswith("hf-prefix:"):
            if hf_api is None:
                raise RuntimeError("hf-prefix: source requires a valid Hugging Face token.")
            body = spec[len("hf-prefix:") :].strip()
            if "/" not in body:
                raise ValueError(f"hf-prefix: expects 'owner/prefix', got {spec!r}")
            owner, prefix = body.split("/", 1)
            for kind, list_fn in (("hf", hf_api.list_models), ("hf-dataset", hf_api.list_datasets)):
                try:
                    repo_iter = list_fn(author=owner)
                except Exception as exc:  # noqa: BLE001
                    raise RuntimeError(_redact(f"HF {kind} listing failed ({type(exc).__name__}: {exc})", hf_token)) from None
                for info in repo_iter:
                    if not bool(getattr(info, "private", False)):
                        continue
                    rid = str(getattr(info, "id", "") or "")
                    short = rid.split("/", 1)[-1]
                    if short.startswith(prefix):
                        expanded.append((f"{kind}:{rid}", kind, rid))
        elif spec.startswith("hf-dataset:"):
            rid = spec[len("hf-dataset:") :].strip()
            expanded.append((f"hf-dataset:{rid}", "hf-dataset", rid))
        elif spec.startswith("hf:"):
            rid = spec[len("hf:") :].strip()
            expanded.append((f"hf:{rid}", "hf", rid))
        elif spec.startswith("local:"):
            local_p = spec[len("local:") :].strip()
            resolved = Path(local_p).resolve()
            base_name = resolved.name or "root"
            cnt = seen_local_names.get(base_name, 0)
            seen_local_names[base_name] = cnt + 1
            if cnt > 0 or any(k == f"local:{base_name}" for k, _, _ in expanded):
                short_h = hashlib.sha1(str(resolved).encode("utf-8")).hexdigest()[:8]
                key = f"local:{base_name}_{short_h}"
            else:
                key = f"local:{base_name}"
            expanded.append((key, "local", local_p))
        else:
            raise ValueError(f"Unsupported --source prefix in {spec!r}; expected hf:, hf-dataset:, hf-prefix:, or local:")
    return expanded


def main(
    argv: Sequence[str] | None = None,
    *,
    secret_store: Any | None = None,
    hf_api_factory: Callable[[str], Any] | None = None,
    run_cmd: Callable[..., subprocess.CompletedProcess[str]] = _default_run_cmd,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", action="append", required=True, help="Repeatable source: hf:<repo>, hf-dataset:<repo>, hf-prefix:<owner/prefix>, or local:<path>")
    ap.add_argument("--dest-dir", required=True, help="Local archive staging directory (stores tars/, archive_manifest.json, SHA256SUMS.txt)")
    ap.add_argument("--hf-nickname", default="hf-main", help="ECC SecretStore nickname under 'huggingface' (default: hf-main)")
    ap.add_argument("--download-only", action="store_true", help="Download, pack .tar, and hash locally without uploading to Google Drive")
    ap.add_argument("--backend", choices=("auto", "rclone", "gdrive"), default="auto", help="Drive upload backend (default: auto)")
    ap.add_argument("--drive-folder-id", default="", help="Destination Google Drive folder ID (for --backend gdrive)")
    ap.add_argument("--rclone-remote", default="", help="Destination rclone remote path, e.g. 'gdrive:ML_Vault/proj' (for --backend rclone)")
    ap.add_argument("--max-upload-attempts", type=int, default=8, help="Max upload retries on transient errors")
    args = ap.parse_args(list(argv) if argv is not None else None)

    need_hf = any(str(s).strip().startswith(("hf:", "hf-dataset:", "hf-prefix:")) for s in args.source)
    hf_api: Any | None = None
    hf_token = ""
    if need_hf:
        store = secret_store if secret_store is not None else SecretStore()
        hf_token = store.get("huggingface", args.hf_nickname) or os.environ.get("HF_TOKEN", "").strip()
        if not hf_token:
            print(
                f"ERROR: HF source requested but huggingface:{args.hf_nickname} is missing in ECC SecretStore "
                "(run tools\\save_hf_key.py first)."
            )
            return 1
        factory = hf_api_factory or _default_hf_api_factory
        hf_api = factory(hf_token)

    backend = args.backend
    if not args.download_only and backend == "auto":
        if args.rclone_remote and shutil.which("rclone"):
            backend = "rclone"
        elif args.drive_folder_id:
            backend = "gdrive"
        elif args.rclone_remote:
            print("ERROR: --rclone-remote was provided, but 'rclone' is not installed on PATH.")
            return 2
        else:
            print("ERROR: specify --drive-folder-id (for gdrive) or --rclone-remote (for rclone), or pass --download-only.")
            return 2

    dest_dir = Path(args.dest_dir)
    tars_dir = dest_dir / "tars"
    staging_dir = dest_dir / "_staging"
    manifest_path = dest_dir / "archive_manifest.json"
    manifest = _load_manifest(manifest_path)

    items = _expand_sources(args.source, hf_api, hf_token=hf_token)
    if not items:
        print("[archive] No matching sources found.")
        return 0

    for idx, (key, kind, target) in enumerate(items, 1):
        prev = dict(manifest["items"].get(key) or {})
        if not args.download_only and prev.get("uploaded"):
            print(f"[archive] ({idx}/{len(items)}) SKIP {key} (already uploaded: {prev.get('drive_id')})", flush=True)
            continue

        tar_name = f"{_slug(key)}.tar"
        tar_path = tars_dir / tar_name
        if not tar_path.is_file():
            if kind in ("hf", "hf-dataset"):
                assert hf_api is not None
                repo_type = "dataset" if kind == "hf-dataset" else "model"
                raw_dir = staging_dir / _slug(target)
                if raw_dir.exists():
                    shutil.rmtree(raw_dir)
                raw_dir.mkdir(parents=True, exist_ok=True)
                print(f"[archive] ({idx}/{len(items)}) Downloading {kind} {target}...", flush=True)
                try:
                    hf_api.snapshot_download(target, local_dir=str(raw_dir), repo_type=repo_type)
                except Exception as exc:  # noqa: BLE001
                    raise RuntimeError(
                        _redact(f"HF snapshot_download failed for {target} ({type(exc).__name__}: {exc})", hf_token)
                    ) from None
                # Remove HF local_dir metadata cache before packing so archives stay clean & deterministic
                shutil.rmtree(raw_dir / ".cache", ignore_errors=True)
                _tar_path(raw_dir, tar_path)
                shutil.rmtree(raw_dir, ignore_errors=True)
            else:
                local_src = Path(target)
                if not local_src.exists():
                    raise FileNotFoundError(f"Local source not found: {local_src}")
                print(f"[archive] ({idx}/{len(items)}) Packing local {local_src}...", flush=True)
                _tar_path(local_src, tar_path)
        else:
            print(f"[archive] ({idx}/{len(items)}) Reusing existing local archive {tar_name}", flush=True)

        size_bytes = tar_path.stat().st_size
        digest = _sha256_file(tar_path)
        entry = {
            **prev,
            "source": key,
            "tar_file": tar_name,
            "size_bytes": size_bytes,
            "sha256": digest,
            "local_ready": True,
            "uploaded": bool(prev.get("uploaded", False)),
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        if not args.download_only and not entry["uploaded"]:
            print(f"[archive] ({idx}/{len(items)}) Uploading {tar_name} ({size_bytes/1e6:.1f} MB) via {backend}...", flush=True)
            drive_ref = _upload_file(
                tar_path,
                backend=backend,
                drive_folder_id=args.drive_folder_id,
                rclone_remote=args.rclone_remote,
                run_cmd=run_cmd,
                sleep_fn=sleep_fn,
                max_attempts=args.max_upload_attempts,
            )
            entry["drive_id"] = drive_ref
            entry["uploaded"] = True
            print(f"[archive] ({idx}/{len(items)}) DONE {key} -> {drive_ref}", flush=True)
        manifest["items"][key] = entry
        _save_manifest(manifest_path, manifest)

    shutil.rmtree(staging_dir, ignore_errors=True)

    sums_lines = [
        f"{v['sha256']}  {v['tar_file']}  ({v['size_bytes']} bytes)"
        for _, v in sorted(manifest["items"].items())
        if v.get("sha256")
    ]
    sums_path = dest_dir / "SHA256SUMS.txt"
    _write_text_atomic(sums_path, "\n".join(sums_lines) + "\n")

    if not args.download_only:
        _upload_file(
            manifest_path,
            backend=backend,
            drive_folder_id=args.drive_folder_id,
            rclone_remote=args.rclone_remote,
            run_cmd=run_cmd,
            sleep_fn=sleep_fn,
            max_attempts=args.max_upload_attempts,
        )
        _upload_file(
            sums_path,
            backend=backend,
            drive_folder_id=args.drive_folder_id,
            rclone_remote=args.rclone_remote,
            run_cmd=run_cmd,
            sleep_fn=sleep_fn,
            max_attempts=args.max_upload_attempts,
        )
    print(f"[archive] Completed {len(items)} item(s). Manifest: {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
