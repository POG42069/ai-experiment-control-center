"""Offline unit tests for ECC Hugging Face hot-storage tools and Google Drive cold-archive CLI."""

from __future__ import annotations

import json
import subprocess
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest


class FakeSecretStore:
    def __init__(self, initial: dict[tuple[str, str], str] | None = None) -> None:
        self.data: dict[tuple[str, str], str] = dict(initial or {})

    def get(self, platform: str, nickname: str) -> str | None:
        return self.data.get((platform, nickname))

    def set(self, platform: str, nickname: str, value: str) -> str:
        self.data[(platform, nickname)] = value
        return f"{platform}:{nickname}"


@dataclass
class FakeRepoInfo:
    id: str
    private: bool = True
    used_storage: int | None = None


@dataclass
class FakeRepoFile:
    path: str
    size: int


class FakeHfApi:
    def __init__(
        self,
        *,
        user: str = "demo-user",
        models: list[FakeRepoInfo] | None = None,
        datasets: list[FakeRepoInfo] | None = None,
        trees: dict[str, list[FakeRepoFile]] | None = None,
        snapshot_files: dict[str, dict[str, bytes]] | None = None,
        used_storage_by_repo: dict[str, int] | None = None,
    ) -> None:
        self.user = user
        self._models = list(models or [])
        self._datasets = list(datasets or [])
        self._trees = dict(trees or {})
        self._snapshot_files = dict(snapshot_files or {})
        self._used_storage_by_repo = dict(used_storage_by_repo or {})
        self.calls: list[tuple[str, Any]] = []

    def whoami(self) -> dict[str, Any]:
        self.calls.append(("whoami", None))
        return {"name": self.user, "auth": {"accessToken": {"role": "fineGrained"}}}

    def list_models(self, *, author: str | None = None, expand: list[str] | None = None, **_kw: Any) -> list[FakeRepoInfo]:
        if expand and "usedStorage" in expand:
            raise ValueError("HF list_models rejects usedStorage in expand")
        self.calls.append(("list_models", (author, expand)))
        return list(self._models)

    def list_datasets(self, *, author: str | None = None, expand: list[str] | None = None, **_kw: Any) -> list[FakeRepoInfo]:
        if expand and "usedStorage" in expand:
            raise ValueError("HF list_datasets rejects usedStorage in expand")
        self.calls.append(("list_datasets", (author, expand)))
        return list(self._datasets)

    def repo_info(
        self, repo_id: str, *, repo_type: str = "model", expand: list[str] | None = None, **_kw: Any
    ) -> FakeRepoInfo:
        self.calls.append(("repo_info", (repo_id, repo_type, expand)))
        return FakeRepoInfo(
            id=repo_id,
            private=True,
            used_storage=self._used_storage_by_repo.get(repo_id),
        )

    def list_repo_tree(
        self, repo_id: str, *, recursive: bool = True, repo_type: str = "model", **_kw: Any
    ) -> list[FakeRepoFile]:
        self.calls.append(("list_repo_tree", (repo_id, repo_type)))
        return list(self._trees.get(repo_id, []))

    def snapshot_download(
        self, repo_id: str, *, local_dir: str | Path, repo_type: str = "model", **_kw: Any
    ) -> str:
        self.calls.append(("snapshot_download", (repo_id, repo_type)))
        out = Path(local_dir)
        out.mkdir(parents=True, exist_ok=True)
        for rel, content in self._snapshot_files.get(repo_id, {"adapter_config.json": b"{}"}).items():
            p = out / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(content)
        return str(out)


def test_save_hf_key_validates_stores_and_never_prints_token(capsys: pytest.CaptureFixture[str]) -> None:
    from tools import save_hf_key

    fake_token = "hf_FakeTestTokenValue1234567890"
    store = FakeSecretStore()
    rc = save_hf_key.main(
        ["--nickname", "hf-main"],
        secret_store=store,
        clipboard_reader=lambda: fake_token,
        whoami_fn=lambda tok: {"name": "demo-user", "auth": {"accessToken": {"role": "fineGrained"}}},
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert store.get("huggingface", "hf-main") == fake_token
    assert fake_token not in out
    assert "demo-user" in out
    assert "huggingface:hf-main" in out


def test_save_hf_key_rejects_invalid_clipboard_and_writes_nothing(capsys: pytest.CaptureFixture[str]) -> None:
    from tools import save_hf_key

    store = FakeSecretStore()
    rc = save_hf_key.main(
        [],
        secret_store=store,
        clipboard_reader=lambda: "not-a-hf-token",
    )
    out = capsys.readouterr().out
    assert rc == 1
    assert store.data == {}
    assert "hf_" in out


def test_hf_check_summarizes_private_storage_and_flags_smoke_repos(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from tools import hf_check

    fake_token = "hf_SecretCheckToken987654321"
    store = FakeSecretStore({("huggingface", "hf-main"): fake_token})
    api = FakeHfApi(
        user="demo-user",
        models=[
            FakeRepoInfo("demo-user/proj-ckpt-main", private=True),
            FakeRepoInfo("demo-user/proj-ckpt-smoke-test", private=True),
            FakeRepoInfo("demo-user/public-model", private=False),
        ],
        trees={
            "demo-user/proj-ckpt-main": [FakeRepoFile("epoch-1/weights.safetensors", 500_000_000)],
            "demo-user/proj-ckpt-smoke-test": [FakeRepoFile("step-10/weights.safetensors", 1_500_000_000)],
        },
    )
    rc = hf_check.main(
        ["--json", "--prefix", "proj-"],
        secret_store=store,
        api_factory=lambda _tok: api,
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert fake_token not in out
    payload = json.loads(out)
    assert payload["user"] == "demo-user"
    assert payload["private_repo_count"] == 2
    assert payload["total_private_bytes"] == 2_000_000_000
    assert payload["smoke_repos"] == ["demo-user/proj-ckpt-smoke-test"]


def test_hf_check_prefers_repo_info_used_storage_without_passing_it_to_list(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from tools import hf_check

    store = FakeSecretStore({("huggingface", "hf-main"): "hf_SecretUsedStorageToken123"})
    api = FakeHfApi(
        user="demo-user",
        models=[FakeRepoInfo("demo-user/proj-ckpt-main", private=True)],
        used_storage_by_repo={"demo-user/proj-ckpt-main": 1_234_567_890},
        trees={"demo-user/proj-ckpt-main": [FakeRepoFile("head.bin", 100)]},
    )
    rc = hf_check.main(["--json"], secret_store=store, api_factory=lambda _tok: api)
    payload = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert payload["warnings"] == []
    assert payload["total_private_bytes"] == 1_234_567_890
    assert payload["repos"][0]["size_source"] == "used_storage"
    assert ("repo_info", ("demo-user/proj-ckpt-main", "model", ["usedStorage"])) in api.calls


def test_archive_to_gdrive_hf_download_only_and_resume_upload_with_retry(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from tools import archive_to_gdrive

    fake_token = "hf_ArchiveToken1234567890"
    store = FakeSecretStore({("huggingface", "hf-main"): fake_token})
    api = FakeHfApi(
        user="demo-user",
        models=[FakeRepoInfo("demo-user/proj-ckpt-a", private=True)],
        snapshot_files={
            "demo-user/proj-ckpt-a": {
                "summary.json": b'{"best_epoch": "epoch-2"}',
                "epoch-2/adapter_config.json": b'{"r": 32}',
            }
        },
    )
    dest = tmp_path / "archive"

    # Stage 1: --download-only packs tar + SHA256SUMS.txt without calling gdrive/rclone
    upload_calls: list[list[str]] = []

    def fake_run(argv: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        upload_calls.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, stdout="Uploaded (ID: 1DriveFileId12345)\n", stderr="")

    rc1 = archive_to_gdrive.main(
        ["--source", "hf:demo-user/proj-ckpt-a", "--dest-dir", str(dest), "--download-only"],
        secret_store=store,
        hf_api_factory=lambda _tok: api,
        run_cmd=fake_run,
        sleep_fn=lambda _s: None,
    )
    assert rc1 == 0
    assert upload_calls == []
    tar_files = list((dest / "tars").glob("*.tar"))
    assert len(tar_files) == 1
    with tarfile.open(tar_files[0], "r") as tf:
        names = tf.getnames()
    assert any(n.endswith("epoch-2/adapter_config.json") for n in names)
    assert (dest / "SHA256SUMS.txt").is_file()
    assert fake_token not in capsys.readouterr().out

    # Stage 2: resume with --drive-folder-id uploads existing tar, retrying transient rate-limit once
    attempts = {"n": 0}

    def retry_run(argv: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        upload_calls.append(list(argv))
        attempts["n"] += 1
        if attempts["n"] == 1:
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr="rateLimitExceeded")
        return subprocess.CompletedProcess(argv, 0, stdout="Uploaded ok (ID: 1DriveFileId99999)\n", stderr="")

    rc2 = archive_to_gdrive.main(
        [
            "--source", "hf:demo-user/proj-ckpt-a",
            "--dest-dir", str(dest),
            "--drive-folder-id", "1FolderRootABC12345",
            "--backend", "gdrive",
        ],
        secret_store=store,
        hf_api_factory=lambda _tok: api,
        run_cmd=retry_run,
        sleep_fn=lambda _s: None,
    )
    assert rc2 == 0
    # Snapshot should NOT be re-downloaded (reused existing tar)
    assert sum(1 for c in api.calls if c[0] == "snapshot_download") == 1
    # Manifest records uploaded=True with Drive ID; 2 attempts for tar + 2 uploads for manifest & SHA256SUMS
    manifest = json.loads((dest / "archive_manifest.json").read_text(encoding="utf-8"))
    assert manifest["items"]["hf:demo-user/proj-ckpt-a"]["uploaded"] is True
    assert manifest["items"]["hf:demo-user/proj-ckpt-a"]["drive_id"] == "1DriveFileId99999"


def test_archive_to_gdrive_local_source_with_rclone_backend(tmp_path: Path) -> None:
    from tools import archive_to_gdrive

    src = tmp_path / "docs_src"
    src.mkdir()
    (src / "report.md").write_text("# Results\n", encoding="utf-8")
    dest = tmp_path / "archive_local"
    seen: list[list[str]] = []

    def fake_run(argv: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        seen.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    rc = archive_to_gdrive.main(
        [
            "--source", f"local:{src}",
            "--dest-dir", str(dest),
            "--backend", "rclone",
            "--rclone-remote", "gdrive:ML_Vault/demo",
        ],
        run_cmd=fake_run,
        sleep_fn=lambda _s: None,
    )
    assert rc == 0
    assert any("rclone" in Path(cmd[0]).name.lower() and "copyto" in cmd for cmd in seen)
    assert any("gdrive:ML_Vault/demo/" in tok for cmd in seen for tok in cmd)


def test_setup_credentials_dataset_add_hf_token_from_keyring(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "setup_cred_keyring_test",
        Path(__file__).resolve().parents[1] / "scripts" / "setup_credentials_dataset.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    fake_hf = "hf_KeyringStoredToken123456"
    fake_k_tok = "KGAT_FakeKaggleToken123456"

    class FakeAcc:
        def __init__(self, nickname: str, platform: str) -> None:
            self.nickname = nickname
            self.platform = platform

    class FakeSvc:
        def list_accounts(self) -> list[FakeAcc]:
            return [FakeAcc("kaggle-1", "kaggle")]

    class FakeLaunch:
        def account_owner(self, _nick: str) -> str:
            return "alice"

    fake_store = FakeSecretStore({("huggingface", "hf-main"): fake_hf, ("kaggle", "kaggle-1"): fake_k_tok})
    monkeypatch.setattr(mod, "build_service", lambda: FakeSvc())
    monkeypatch.setattr(mod, "build_launch_service", lambda _s: FakeLaunch())
    monkeypatch.setattr(mod, "SecretStore", lambda: fake_store)
    # Must NOT prompt clipboard when --from-keyring is used
    monkeypatch.setattr(mod, "_prompt_hf_token", lambda: (_ for _ in ()).throw(AssertionError("should not prompt")))

    uploaded_payloads: list[dict[str, Any]] = []

    def fake_kaggle(_nick: str, _tok: str, args: list[str]) -> subprocess.CompletedProcess[str]:
        if args[:2] == ["datasets", "download"]:
            p_idx = args.index("-p")
            stage = Path(args[p_idx + 1])
            (stage / "ecc_credentials.json").write_text(
                json.dumps({"WANDB_API_KEY": "w1", "GITHUB_TOKEN": "g1"}), encoding="utf-8"
            )
            return subprocess.CompletedProcess(args, 0, stdout="ok", stderr="")
        if args[:2] == ["datasets", "version"]:
            p_idx = args.index("-p")
            stage = Path(args[p_idx + 1])
            uploaded_payloads.append(json.loads((stage / "ecc_credentials.json").read_text(encoding="utf-8")))
            return subprocess.CompletedProcess(args, 0, stdout="versioned", stderr="")
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    monkeypatch.setattr(mod, "_kaggle", fake_kaggle)
    rc = mod.main(["--accounts", "kaggle-1", "--add-hf-token", "--from-keyring"])
    out = capsys.readouterr().out
    assert rc == 0
    assert fake_hf not in out
    assert uploaded_payloads == [{"WANDB_API_KEY": "w1", "GITHUB_TOKEN": "g1", "HF_TOKEN": fake_hf}]


def test_archive_hf_prefix_includes_private_datasets_strips_cache_and_avoids_local_collisions(
    tmp_path: Path,
) -> None:
    from tools import archive_to_gdrive

    store = FakeSecretStore({("huggingface", "hf-main"): "hf_PrefixArchiveToken1234"})
    api = FakeHfApi(
        user="demo-user",
        models=[FakeRepoInfo("demo-user/proj-ckpt-a", private=True)],
        datasets=[FakeRepoInfo("demo-user/proj-infer-a", private=True)],
        snapshot_files={
            "demo-user/proj-ckpt-a": {
                "adapter_config.json": b"{}",
                ".cache/huggingface/download/junk": b"should-be-stripped",
            },
            "demo-user/proj-infer-a": {
                "dev/candidates.jsonl": b"{}\n",
            },
        },
    )
    dir_a = tmp_path / "a" / "outputs"
    dir_b = tmp_path / "b" / "outputs"
    dir_a.mkdir(parents=True)
    dir_b.mkdir(parents=True)
    (dir_a / "a.txt").write_text("a", encoding="utf-8")
    (dir_b / "b.txt").write_text("b", encoding="utf-8")

    dest = tmp_path / "archive_combo"
    rc = archive_to_gdrive.main(
        [
            "--source", "hf-prefix:demo-user/proj-",
            "--source", f"local:{dir_a}",
            "--source", f"local:{dir_b}",
            "--dest-dir", str(dest),
            "--download-only",
        ],
        secret_store=store,
        hf_api_factory=lambda _t: api,
    )
    assert rc == 0
    manifest = json.loads((dest / "archive_manifest.json").read_text(encoding="utf-8"))
    # Both private model AND private dataset archived, plus BOTH local 'outputs' dirs without collision
    assert "hf:demo-user/proj-ckpt-a" in manifest["items"]
    assert "hf-dataset:demo-user/proj-infer-a" in manifest["items"]
    assert len([k for k in manifest["items"] if k.startswith("local:")]) == 2
    # Verify .cache/huggingface was stripped from the HF model tar
    model_tar = dest / "tars" / manifest["items"]["hf:demo-user/proj-ckpt-a"]["tar_file"]
    with tarfile.open(model_tar, "r") as tf:
        assert not any(".cache" in name for name in tf.getnames())

