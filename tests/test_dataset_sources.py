"""Tests for attaching extra Kaggle datasets (`--dataset owner/slug`) to launches."""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from ecc import cli as ecc_cli
from ecc.config import GeneralSettings, LaunchSettings, Settings
from ecc.launch.github import CommitInfo, GitHubReader
from ecc.launch.kaggle_launcher import PushResult
from ecc.launch.service import LaunchRefused, LaunchRequest, LaunchService
from ecc.secrets import SecretStore
from ecc.service import Service
from ecc.store import Store


class _InMemoryKeyring:
    def __init__(self) -> None:
        self._data: dict[tuple[str, str], str] = {}

    def set_password(self, service: str, username: str, password: str) -> None:
        self._data[(service, username)] = password

    def get_password(self, service: str, username: str) -> str | None:
        return self._data.get((service, username))

    def delete_password(self, service: str, username: str) -> None:
        del self._data[(service, username)]


class _FakeReadService(Service):
    def __init__(
        self,
        store: Store,
        settings: Settings,
        secrets: SecretStore,
        status_by_ref: dict[str, tuple[str, str | None] | None] | None = None,
    ) -> None:
        super().__init__(sources=[], store=store, settings=settings, secrets=secrets)
        self._status_by_ref = dict(status_by_ref or {})

    def get_kernel_status(
        self, ref: str, nickname: str | None = None
    ) -> tuple[str, str | None] | None:
        return self._status_by_ref.get(ref)


class _FakeGitHub(GitHubReader):
    def __init__(self) -> None:
        super().__init__(runner=lambda *a, **kw: None)

    def resolve_commit(self, repo: str, ref: str) -> CommitInfo:
        return CommitInfo(
            sha="0123456789abcdef0123456789abcdef01234567",
            short_sha="0123456",
            message_first_line="Add dataset experiment",
            author="Alice",
            date="2026-12-03T10:00:00Z",
        )


def _make_env(
    tmp_path: Path,
    *,
    account: str = "kaggle-1",
    owner: str = "alice",
    credentials_dataset: str = "{owner}/ecc-credentials",
) -> dict[str, Any]:
    store = Store(tmp_path / "ecc.db")
    store.upsert_account(account, "kaggle", username=owner, enabled=True)

    secrets = SecretStore(backend=_InMemoryKeyring())
    secrets.set("kaggle", account, "KGAT_placeholder_token_12345678")

    settings = Settings(
        general=GeneralSettings(demo_mode="off", db_path=tmp_path / "ecc.db"),
        launch=LaunchSettings(
            enabled=True,
            runner_slug="ecc-runner",
            default_accelerator="NvidiaTeslaT4",
            allowed_accelerators=["NvidiaTeslaT4", "TpuV5E8", "none"],
            max_timeout_hours=12,
            wandb_credential_label="WANDB_API_KEY",
            github_credential_label="GITHUB_TOKEN",
            default_wandb_project="shared-task-4",
            credentials_dataset=credentials_dataset,
        ),
    )

    read_svc = _FakeReadService(
        store=store,
        settings=settings,
        secrets=secrets,
        status_by_ref={f"{owner}/ecc-runner": ("COMPLETE", None)},
    )
    gh = _FakeGitHub()
    clock = [datetime(2026, 12, 3, 12, 0, 0, tzinfo=timezone.utc)]
    pushed: list[dict[str, Any]] = []

    def fake_launcher_factory(nick: str, token_getter: Any) -> Any:
        class _FakeLauncher:
            def push(
                self,
                folder: str | Path,
                accelerator: str | None = None,
                timeout_s: int | None = None,
            ) -> PushResult:
                folder_path = Path(folder)
                meta = json.loads(
                    (folder_path / "kernel-metadata.json").read_text(encoding="utf-8")
                )
                pushed.append(
                    {
                        "nickname": nick,
                        "metadata": meta,
                        "accelerator": accelerator,
                        "timeout_s": timeout_s,
                    }
                )
                return PushResult(
                    ok=True,
                    version=5,
                    url=f"https://www.kaggle.com/code/{owner}/ecc-runner",
                    message="Kernel version 5 successfully pushed.",
                )

        return _FakeLauncher()

    svc = LaunchService(
        store=store,
        secrets=secrets,
        settings=settings,
        read_service=read_svc,
        github=gh,
        launcher_factory=fake_launcher_factory,
        wheel_builder=lambda: b"PK\x03\x04fake-whl",
        now_fn=lambda: clock[0],
    )
    return {
        "store": store,
        "secrets": secrets,
        "settings": settings,
        "read_svc": read_svc,
        "svc": svc,
        "clock": clock,
        "pushed": pushed,
    }


def _valid_request(account: str = "kaggle-1", **overrides: Any) -> LaunchRequest:
    base: dict[str, Any] = dict(
        account=account,
        repo="alice/vlm-exp",
        branch="main",
        command="python train.py",
        accelerator="NvidiaTeslaT4",
        timeout_hours=2.0,
        monitor_mode="runner",
        project="shared-task-4",
        run_name="run-ds-1",
        requirements_file="requirements.txt",
        preflight=False,
    )
    base.update(overrides)
    return LaunchRequest(**base)


class TestDatasetSourcesValidationAndSummary:
    def test_valid_refs_normalized_deduplicated_preserving_order(self, tmp_path: Path) -> None:
        env = _make_env(tmp_path)
        max_slug = "a" * 50
        req = _valid_request(
            dataset_sources=(
                "  Alice/My-Images ",
                "alice/my-images",
                "alice_2/abc",
                f"alice-3/{max_slug}",
                "ALICE/MY-IMAGES",
            )
        )
        plan = env["svc"].plan_launch(req)

        expected = ("alice/my-images", "alice_2/abc", f"alice-3/{max_slug}")
        assert plan.dataset_sources == expected
        assert plan.to_dict()["dataset_sources"] == list(expected)
        assert re.search(
            rf"(?m)^Datasets\s*:\s*alice/my-images, alice_2/abc, alice-3/{max_slug}$",
            plan.summary,
        )

    def test_empty_dataset_sources_defaults_and_shows_none_in_summary(
        self, tmp_path: Path
    ) -> None:
        env = _make_env(tmp_path)
        req = _valid_request()
        assert req.dataset_sources == ()

        plan = env["svc"].plan_launch(req)
        assert plan.dataset_sources == ()
        assert plan.to_dict()["dataset_sources"] == []
        assert re.search(r"(?m)^Datasets\s*:\s*\(none\)$", plan.summary)
        assert "Warning" not in plan.summary

    @pytest.mark.parametrize(
        "bad_ref",
        [
            "",
            "   ",
            "noslash",
            "/my-images",
            "alice/",
            "alice/ab",  # slug < 3 chars
            "alice/" + "a" * 51,  # slug > 50 chars
            "alice/bad_slug",  # underscore not allowed in slug
            "-alice/my-images",  # owner cannot start with hyphen
            "alice/-my-images",  # slug cannot start with hyphen
            "alice/my-images/extra",
            "alice/my images",
            "alice/../secret",
        ],
    )
    def test_invalid_dataset_ref_refused(self, tmp_path: Path, bad_ref: str) -> None:
        env = _make_env(tmp_path)
        with pytest.raises(LaunchRefused):
            env["svc"].plan_launch(_valid_request(dataset_sources=(bad_ref,)))

    def test_bare_string_dataset_sources_refused(self, tmp_path: Path) -> None:
        env = _make_env(tmp_path)
        with pytest.raises(LaunchRefused):
            env["svc"].plan_launch(
                _valid_request(dataset_sources="alice/my-images")  # type: ignore[arg-type]
            )

    def test_max_ten_datasets_enforced(self, tmp_path: Path) -> None:
        env = _make_env(tmp_path)
        ten = tuple(f"alice/dataset-{i:02d}" for i in range(10))
        plan = env["svc"].plan_launch(_valid_request(dataset_sources=ten))
        assert plan.dataset_sources == ten

        eleven = tuple(f"alice/dataset-{i:02d}" for i in range(11))
        with pytest.raises(LaunchRefused, match="10"):
            env["svc"].plan_launch(_valid_request(dataset_sources=eleven))

    @pytest.mark.parametrize(
        "cred_ref",
        ["alice/ecc-credentials", "  ALICE/ECC-CREDENTIALS "],
    )
    def test_credentials_dataset_ref_refused(self, tmp_path: Path, cred_ref: str) -> None:
        env = _make_env(tmp_path, credentials_dataset="{owner}/ecc-credentials")
        with pytest.raises(LaunchRefused, match="credentials"):
            env["svc"].plan_launch(_valid_request(dataset_sources=(cred_ref,)))

    def test_foreign_owner_adds_warning_to_summary_without_refusing(
        self, tmp_path: Path
    ) -> None:
        env = _make_env(tmp_path, owner="alice")
        plan = env["svc"].plan_launch(
            _valid_request(dataset_sources=("alice/own-images", "bob/shared-images"))
        )
        assert plan.dataset_sources == ("alice/own-images", "bob/shared-images")
        assert (
            "dataset bob/shared-images is owned by bob, not the launch account alice: "
            "it must be shared with alice or public"
        ) in plan.summary
        assert "dataset alice/own-images is owned by" not in plan.summary

    def test_same_owner_different_case_emits_no_warning(self, tmp_path: Path) -> None:
        env = _make_env(tmp_path, owner="Alice")
        plan = env["svc"].plan_launch(_valid_request(dataset_sources=("alice/own-images",)))
        assert plan.dataset_sources == ("alice/own-images",)
        assert "not the launch account" not in plan.summary


class TestDatasetSourcesPersistenceAndExecution:
    def test_save_and_load_plan_round_trips_dataset_sources(self, tmp_path: Path) -> None:
        env = _make_env(tmp_path)
        svc: LaunchService = env["svc"]
        plan = svc.plan_launch(
            _valid_request(dataset_sources=("Alice/My-Images", "bob/shared-data"))
        )
        svc.save_plan(plan)

        row = env["store"].get_pending_plan(plan.launch_id)
        assert row is not None
        payload = json.loads(row["payload_json"])
        assert payload["dataset_sources"] == ["alice/my-images", "bob/shared-data"]

        loaded = svc.load_plan(plan.launch_id)
        assert loaded.dataset_sources == ("alice/my-images", "bob/shared-data")
        assert loaded.request.dataset_sources == ("alice/my-images", "bob/shared-data")

    def test_old_saved_payload_without_dataset_sources_loads_as_empty(
        self, tmp_path: Path
    ) -> None:
        env = _make_env(tmp_path)
        svc: LaunchService = env["svc"]
        created_iso = env["clock"][0].isoformat()
        legacy_payload = {
            "launch_id": "legacy-plan-001",
            "created_at": created_iso,
            "account": "kaggle-1",
            "owner": "alice",
            "runner_slug": "ecc-runner",
            "kernel_ref": "alice/ecc-runner",
            "kernel_url": "https://www.kaggle.com/code/alice/ecc-runner",
            "repo": "alice/vlm-exp",
            "branch": "main",
            "commit_sha": "0123456789abcdef0123456789abcdef01234567",
            "short_sha": "0123456",
            "commit_message": "Old plan",
            "command": "python train.py",
            "accelerator": "NvidiaTeslaT4",
            "timeout_s": 3600,
            "timeout_hours": 1.0,
            "monitor_mode": "runner",
            "project": "shared-task-4",
            "run_name": "old-run",
            "requirements_file": "requirements.txt",
            "preflight": False,
            "consumes_gpu_quota": True,
            "summary": "Legacy summary",
            "source": "claude",
        }
        env["store"].save_pending_plan(
            plan_id="legacy-plan-001",
            created_at=created_iso,
            payload_json=json.dumps(legacy_payload),
        )

        loaded = svc.load_plan("legacy-plan-001")
        assert loaded.dataset_sources == ()
        assert loaded.request.dataset_sources == ()

    def test_execute_kernel_metadata_lists_credentials_then_extra_datasets(
        self, tmp_path: Path
    ) -> None:
        env = _make_env(tmp_path, credentials_dataset="{owner}/ecc-credentials")
        svc: LaunchService = env["svc"]
        plan = svc.plan_launch(
            _valid_request(dataset_sources=("alice/my-images", "bob/shared-data"))
        )
        rec = svc.execute(plan, confirmed_by_user=True)

        assert len(env["pushed"]) == 1
        assert env["pushed"][0]["metadata"]["dataset_sources"] == [
            "alice/ecc-credentials",
            "alice/my-images",
            "bob/shared-data",
        ]
        assert rec.dataset_sources == ("alice/my-images", "bob/shared-data")
        assert rec.to_dict()["dataset_sources"] == ["alice/my-images", "bob/shared-data"]

        raw_row = env["store"].get_launch(rec.id)
        assert raw_row is not None
        assert raw_row["dataset_sources"] == "alice/my-images,bob/shared-data"

    def test_execute_without_extra_datasets_keeps_credentials_only(
        self, tmp_path: Path
    ) -> None:
        env = _make_env(tmp_path, credentials_dataset="{owner}/ecc-credentials")
        svc: LaunchService = env["svc"]
        plan = svc.plan_launch(_valid_request())
        rec = svc.execute(plan, confirmed_by_user=True)

        assert env["pushed"][0]["metadata"]["dataset_sources"] == ["alice/ecc-credentials"]
        assert rec.dataset_sources == ()
        assert rec.to_dict()["dataset_sources"] == []
        raw_row = env["store"].get_launch(rec.id)
        assert raw_row is not None
        assert raw_row["dataset_sources"] == ""

    def test_execute_without_credentials_dataset_and_preflight_attaches_extra_datasets(
        self, tmp_path: Path
    ) -> None:
        env = _make_env(tmp_path, credentials_dataset="")
        svc: LaunchService = env["svc"]
        plan = svc.plan_launch(
            _valid_request(
                command="",
                preflight=True,
                dataset_sources=("alice/my-images", "bob/shared-data"),
            )
        )
        rec = svc.execute(plan, confirmed_by_user=True)

        meta = env["pushed"][0]["metadata"]
        assert meta["enable_gpu"] is False
        assert meta["dataset_sources"] == ["alice/my-images", "bob/shared-data"]
        assert rec.dataset_sources == ("alice/my-images", "bob/shared-data")


class TestCliDatasetFlagAndHistory:
    def test_cli_repeatable_dataset_reaches_plan_metadata_and_history(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        env = _make_env(
            tmp_path,
            account="kaggle-2",
            owner="bob",
            credentials_dataset="{owner}/ecc-credentials",
        )
        monkeypatch.setattr(ecc_cli, "build_service", lambda config_path=None: env["read_svc"])
        monkeypatch.setattr(ecc_cli, "build_launch_service", lambda rs: env["svc"])

        rc_plan = ecc_cli.main(
            [
                "launch",
                "plan",
                "--account",
                "kaggle-2",
                "--repo",
                "bob/exp-repo",
                "--branch",
                "main",
                "--command",
                "python train.py",
                "--dataset",
                "Bob/My-Images",
                "--dataset",
                "alice/shared-data",
                "--dataset",
                "bob/my-images",
            ]
        )
        plan_out = json.loads(capsys.readouterr().out)
        assert rc_plan == 0
        assert set(plan_out.keys()) == {"plan_id", "summary", "consumes_gpu", "expires_at"}
        assert "bob/my-images, alice/shared-data" in plan_out["summary"]
        assert (
            "dataset alice/shared-data is owned by alice, not the launch account bob: "
            "it must be shared with bob or public"
        ) in plan_out["summary"]

        rc_exec = ecc_cli.main(["launch", "execute", "--plan-id", plan_out["plan_id"]])
        exec_out = json.loads(capsys.readouterr().out)
        assert rc_exec == 0
        assert exec_out["dataset_sources"] == ["bob/my-images", "alice/shared-data"]
        assert env["pushed"][0]["metadata"]["dataset_sources"] == [
            "bob/ecc-credentials",
            "bob/my-images",
            "alice/shared-data",
        ]

        rc_hist = ecc_cli.main(["launch", "history", "--limit", "5"])
        hist_out = json.loads(capsys.readouterr().out)
        assert rc_hist == 0
        assert len(hist_out) == 1
        assert hist_out[0]["id"] == plan_out["plan_id"]
        assert hist_out[0]["dataset_sources"] == ["bob/my-images", "alice/shared-data"]

    def test_cli_invalid_dataset_refused_with_exit_3(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        env = _make_env(tmp_path, account="kaggle-2", owner="bob")
        monkeypatch.setattr(ecc_cli, "build_service", lambda config_path=None: env["read_svc"])
        monkeypatch.setattr(ecc_cli, "build_launch_service", lambda rs: env["svc"])

        rc = ecc_cli.main(
            [
                "launch",
                "plan",
                "--account",
                "kaggle-2",
                "--repo",
                "bob/exp-repo",
                "--branch",
                "main",
                "--command",
                "python train.py",
                "--dataset",
                "invalid_no_slash",
            ]
        )
        out = json.loads(capsys.readouterr().out)
        assert rc == 3
        assert out["error"] == "launch_refused"


class TestStoreMigrationV3ToV4:
    def test_v3_db_upgrades_in_place_without_data_loss(self, tmp_path: Path) -> None:
        db = tmp_path / "legacy_v3.db"
        conn = sqlite3.connect(db)
        with conn:
            conn.executescript(
                """
                CREATE TABLE projects (
                    slug TEXT PRIMARY KEY, name TEXT NOT NULL, description TEXT NOT NULL DEFAULT '',
                    wandb_entity TEXT, wandb_project TEXT, tags TEXT NOT NULL DEFAULT '[]',
                    notes TEXT NOT NULL DEFAULT '', baseline_run_id TEXT,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                );
                CREATE TABLE run_notes (
                    run_id TEXT PRIMARY KEY, notes TEXT NOT NULL DEFAULT '',
                    tags TEXT NOT NULL DEFAULT '[]', pinned INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE accounts (
                    nickname TEXT PRIMARY KEY,
                    platform TEXT NOT NULL CHECK(platform IN ('kaggle', 'colab', 'wandb')),
                    username TEXT NOT NULL DEFAULT '', secret_ref TEXT NOT NULL DEFAULT '',
                    enabled INTEGER NOT NULL DEFAULT 1, last_check_at TEXT,
                    last_check_ok INTEGER, last_check_msg TEXT
                );
                CREATE TABLE kernel_links (
                    kernel_ref TEXT PRIMARY KEY, account TEXT NOT NULL,
                    project TEXT NOT NULL, run_id TEXT
                );
                CREATE TABLE launches (
                    id TEXT PRIMARY KEY, created_at TEXT NOT NULL, account TEXT NOT NULL,
                    kernel_ref TEXT NOT NULL, repo TEXT NOT NULL, branch TEXT NOT NULL,
                    commit_sha TEXT NOT NULL, command TEXT NOT NULL, accelerator TEXT NOT NULL,
                    timeout_s INTEGER NOT NULL, monitor_mode TEXT NOT NULL,
                    project TEXT NOT NULL DEFAULT '', run_name TEXT NOT NULL DEFAULT '',
                    preflight INTEGER NOT NULL DEFAULT 0, ok INTEGER NOT NULL DEFAULT 0,
                    version INTEGER, url TEXT, message TEXT NOT NULL DEFAULT '',
                    source TEXT NOT NULL DEFAULT 'ui'
                );
                CREATE TABLE pending_plans (
                    plan_id TEXT PRIMARY KEY, created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL, executed_at TEXT
                );
                CREATE TABLE dataset_uploads (
                    id TEXT PRIMARY KEY, created_at TEXT NOT NULL, account TEXT NOT NULL,
                    ref TEXT NOT NULL, folder TEXT NOT NULL, size_bytes INTEGER NOT NULL DEFAULT 0,
                    ok INTEGER NOT NULL DEFAULT 0, message TEXT NOT NULL DEFAULT '',
                    source TEXT NOT NULL DEFAULT 'claude'
                );
                INSERT INTO accounts (nickname, platform, username, secret_ref, enabled)
                VALUES ('kaggle-1', 'kaggle', 'alice', 'kaggle:kaggle-1', 1);
                INSERT INTO launches (
                    id, created_at, account, kernel_ref, repo, branch, commit_sha,
                    command, accelerator, timeout_s, monitor_mode, ok, source
                ) VALUES (
                    'v3-launch-1', '2026-12-01T00:00:00+00:00', 'kaggle-1', 'alice/ecc-runner',
                    'alice/repo', 'main', '0123456789abcdef0123456789abcdef01234567',
                    'python train.py', 'NvidiaTeslaT4', 3600, 'runner', 1, 'claude'
                );
                INSERT INTO pending_plans (plan_id, created_at, payload_json, executed_at)
                VALUES ('v3-plan-1', '2026-12-01T00:00:00+00:00', '{}', NULL);
                PRAGMA user_version = 3;
                """
            )
        conn.close()

        store = Store(db)
        assert store.user_version() == 4

        # Existing rows preserved with empty dataset_sources default
        legacy = store.get_launch("v3-launch-1")
        assert legacy is not None
        assert legacy["source"] == "claude"
        assert legacy["dataset_sources"] == ""
        assert len(store.list_accounts()) == 1
        assert store.get_pending_plan("v3-plan-1") is not None

        # New launch records comma-separated dataset_sources
        recorded = store.record_launch(
            launch_id="v4-launch-2",
            account="kaggle-1",
            kernel_ref="alice/ecc-runner",
            repo="alice/repo",
            branch="main",
            commit_sha="0123456789abcdef0123456789abcdef01234567",
            command="python train.py",
            accelerator="NvidiaTeslaT4",
            timeout_s=3600,
            monitor_mode="script",
            ok=True,
            source="claude",
            dataset_sources=("alice/my-images", "bob/shared-data"),
        )
        assert recorded["dataset_sources"] == "alice/my-images,bob/shared-data"

        history = store.list_launches(limit=10)
        by_id = {row["id"]: row for row in history}
        assert by_id["v4-launch-2"]["dataset_sources"] == "alice/my-images,bob/shared-data"
        assert by_id["v3-launch-1"]["dataset_sources"] == ""

        # Re-opening upgraded DB is idempotent
        store2 = Store(db)
        assert store2.user_version() == 4
        assert store2.get_launch("v4-launch-2")["dataset_sources"] == "alice/my-images,bob/shared-data"  # type: ignore[index]
