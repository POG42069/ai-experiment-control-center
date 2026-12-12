"""Offline tests for optional Hugging Face token support in ECC credentials setup and runner."""

from __future__ import annotations

import ast
import base64
import importlib.util
import json
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from ecc.config import ConfigError, LaunchSettings, load_config
from ecc.launch.runner_template import REDACTED, RunnerParams, redact_runner_text, render_runner
from ecc.redact import redact

REPO_ROOT = Path(__file__).resolve().parents[1]
SETUP_SCRIPT_PATH = REPO_ROOT / "scripts" / "setup_credentials_dataset.py"


def _load_setup_module() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("setup_credentials_dataset_under_test", SETUP_SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sample_params(**overrides: Any) -> RunnerParams:
    base: dict[str, Any] = dict(
        launch_id="launch123456",
        account="kaggle-1",
        owner="alice",
        runner_slug="ecc-runner",
        repo="alice/vlm-exp",
        branch="main",
        commit_sha="0123456789abcdef0123456789abcdef01234567",
        command="python train.py",
        monitor_mode="script",
        project="demo-proj",
        run_name="exp-hf-01",
        requirements_file="",
        preflight=False,
        accelerator="none",
    )
    base.update(overrides)
    return RunnerParams(**base)


def _exec_rendered_runner(
    source: str,
    *,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    creds: dict[str, str],
    kaggle_secrets: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Compile and execute rendered runner `main()` fully offline and capture side effects."""
    code = compile(source, "<rendered_runner>", "exec")
    ns: dict[str, Any] = {"__name__": "rendered_runner_test"}
    exec(code, ns)

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)

    # Prevent any real outbound network requests in section 0 diagnostics.
    import urllib.request

    def _no_network(*_a: Any, **_kw: Any) -> Any:
        raise OSError("offline test")

    monkeypatch.setattr(urllib.request, "urlopen", _no_network)

    ks = dict(kaggle_secrets or {})
    ns["_load_credentials_file"] = lambda: dict(creds)
    ns["_get_kaggle_secret"] = lambda label: ks.get(label) if label else None

    step_calls: list[list[str]] = []

    def _fake_run_step(
        argv: list[str],
        *,
        secrets: list[str],
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
    ) -> int:
        step_calls.append(list(argv))
        # Simulate git checkout creating the src dir
        if argv[:2] == ["git", "init"] and len(argv) >= 3:
            Path(argv[2]).mkdir(parents=True, exist_ok=True)
        return 0

    stream_calls: list[dict[str, Any]] = []

    def _fake_stream(
        command: str,
        *,
        cwd: Path,
        env: dict[str, str],
        secrets: list[str],
    ) -> int:
        stream_calls.append({"command": command, "cwd": cwd, "env": dict(env), "secrets": list(secrets)})
        return 0

    ns["_run_step"] = _fake_run_step
    ns["_run_command_streaming"] = _fake_stream

    # Provide offline stubs for experiment_monitor & wandb if preflight runs.
    fake_em = types.ModuleType("experiment_monitor")
    fake_em.__file__ = str(tmp_path / "fake_em.py")
    fake_wandb = types.ModuleType("wandb")
    fake_wandb.login = lambda key=None, relogin=False: bool(key)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "experiment_monitor", fake_em)
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)

    # Restore os.environ mutations performed by main() after test finishes.
    for key in (
        "ECC_PROJECT",
        "ECC_ACCOUNT",
        "ECC_KAGGLE_KERNEL",
        "ECC_NOTEBOOK_URL",
        "ECC_GIT_BRANCH",
        "ECC_GIT_SHA",
        "ECC_GIT_REPO",
        "ECC_LAUNCH_ID",
        "ECC_RUN_NAME",
        "WANDB_API_KEY",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
    ):
        monkeypatch.delenv(key, raising=False)

    rc = ns["main"]()
    return {
        "rc": rc,
        "ns": ns,
        "step_calls": step_calls,
        "stream_calls": stream_calls,
    }


class TestMergeCredentials:
    def test_adds_hf_token_and_preserves_other_keys_without_mutating_input(self) -> None:
        mod = _load_setup_module()
        existing = {
            "WANDB_API_KEY": "wandb_v1_fakeKeyKeepMe1234567890",
            "GITHUB_TOKEN": "github_pat_fakeKeepMe1234567890",
            "CUSTOM_KEY": "keep-value",
        }
        snapshot = dict(existing)

        merged = mod.merge_credentials(existing, {"HF_TOKEN": "hf_FakeNewToken1234567890"})

        assert merged == {
            "WANDB_API_KEY": "wandb_v1_fakeKeyKeepMe1234567890",
            "GITHUB_TOKEN": "github_pat_fakeKeepMe1234567890",
            "CUSTOM_KEY": "keep-value",
            "HF_TOKEN": "hf_FakeNewToken1234567890",
        }
        assert existing == snapshot

    def test_replaces_existing_hf_token_and_preserves_other_keys(self) -> None:
        mod = _load_setup_module()
        existing = {
            "WANDB_API_KEY": "wandb_v1_fakeKeyKeepMe1234567890",
            "GITHUB_TOKEN": "github_pat_fakeKeepMe1234567890",
            "HF_TOKEN": "hf_OldToken1234567890",
        }

        merged = mod.merge_credentials(existing, {"HF_TOKEN": "hf_RotatedToken9876543210"})

        assert merged == {
            "WANDB_API_KEY": "wandb_v1_fakeKeyKeepMe1234567890",
            "GITHUB_TOKEN": "github_pat_fakeKeepMe1234567890",
            "HF_TOKEN": "hf_RotatedToken9876543210",
        }

    @pytest.mark.parametrize("bad_existing", [None, [], "not-a-dict", 42])
    def test_rejects_non_dict_existing(self, bad_existing: Any) -> None:
        mod = _load_setup_module()
        with pytest.raises((TypeError, ValueError)):
            mod.merge_credentials(bad_existing, {"HF_TOKEN": "hf_FakeToken12345678"})

    @pytest.mark.parametrize("bad_updates", [None, [], "not-a-dict", 42])
    def test_rejects_non_dict_updates(self, bad_updates: Any) -> None:
        mod = _load_setup_module()
        with pytest.raises((TypeError, ValueError)):
            mod.merge_credentials({"WANDB_API_KEY": "w"}, bad_updates)


class TestSetupCredentialsDatasetScript:
    def _patch_env(
        self,
        mod: types.ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        *,
        accounts: list[tuple[str, str]],
        owners: dict[str, str],
        kaggle_tokens: dict[str, str],
        wandb_key: str | None = None,
        clipboard_values: list[str],
        fake_kaggle: Any,
    ) -> dict[str, Any]:
        acc_objs = [types.SimpleNamespace(nickname=nick, platform=plat) for nick, plat in accounts]
        fake_svc = types.SimpleNamespace(list_accounts=lambda: acc_objs)
        fake_launch = types.SimpleNamespace(account_owner=lambda nick: owners.get(nick))

        class _FakeSecrets:
            def get(self, platform: str, nick: str) -> str | None:
                if platform == "kaggle":
                    return kaggle_tokens.get(nick)
                if platform == "wandb":
                    return wandb_key
                return None

        prompts: list[str] = []
        clip_iter = iter(clipboard_values)
        clip_calls = [0]

        def _fake_input(prompt: str = "") -> str:
            prompts.append(prompt)
            return ""

        def _fake_clipboard() -> str:
            clip_calls[0] += 1
            return next(clip_iter)

        created_stages: list[Path] = []
        orig_mkdtemp = mod.tempfile.mkdtemp

        def _tracking_mkdtemp(*args: Any, **kwargs: Any) -> str:
            p = orig_mkdtemp(*args, **kwargs)
            created_stages.append(Path(p))
            return p

        monkeypatch.setattr(mod, "build_service", lambda: fake_svc)
        monkeypatch.setattr(mod, "build_launch_service", lambda _svc: fake_launch)
        monkeypatch.setattr(mod, "SecretStore", _FakeSecrets)
        monkeypatch.setattr(mod, "_clipboard", _fake_clipboard)
        monkeypatch.setattr(mod, "_kaggle", fake_kaggle)
        monkeypatch.setattr(mod.tempfile, "mkdtemp", _tracking_mkdtemp)
        monkeypatch.setattr("builtins.input", _fake_input)
        return {
            "prompts": prompts,
            "clip_calls": clip_calls,
            "created_stages": created_stages,
        }

    def test_add_hf_token_downloads_merges_versions_cleans_up_and_redacts(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        mod = _load_setup_module()
        hf_secret = "hf_FakeSecretTokenAlpha123456"
        gh_secret = "github_pat_FakeExistingGitHub1234567890"
        wb_secret = "wandb_v1_FakeExistingWandbKey1234567890"
        kg_secret = "KGAT_FakeKaggleToken12345678"

        kaggle_calls: list[tuple[str, list[str]]] = []
        uploaded_payloads: dict[str, dict[str, Any]] = {}
        uploaded_metadata: dict[str, dict[str, Any]] = {}

        def _fake_kaggle(nick: str, token: str, args: list[str]) -> subprocess.CompletedProcess[str]:
            kaggle_calls.append((nick, list(args)))
            if args[:2] == ["datasets", "download"]:
                assert "-d" in args
                assert "-p" in args
                assert "--unzip" in args
                out_dir = Path(args[args.index("-p") + 1])
                (out_dir / "ecc_credentials.json").write_text(
                    json.dumps(
                        {
                            "WANDB_API_KEY": wb_secret,
                            "GITHUB_TOKEN": gh_secret,
                            "EXTRA_EXISTING": "preserve-me",
                        }
                    ),
                    encoding="utf-8",
                )
                return subprocess.CompletedProcess(args, 0, stdout="downloaded", stderr="")
            if args[:2] == ["datasets", "version"]:
                assert "--public" not in args and "-u" not in args
                assert "-m" in args
                assert args[args.index("-m") + 1] == "add HF token"
                stage = Path(args[args.index("-p") + 1])
                uploaded_payloads[nick] = json.loads(
                    (stage / "ecc_credentials.json").read_text(encoding="utf-8")
                )
                uploaded_metadata[nick] = json.loads(
                    (stage / "dataset-metadata.json").read_text(encoding="utf-8")
                )
                # Deliberately echo secrets in CLI output to test redaction.
                leaked = f"versioned {hf_secret} {gh_secret} {wb_secret} {kg_secret}"
                return subprocess.CompletedProcess(args, 0, stdout=leaked, stderr="")
            raise AssertionError(f"Unexpected _kaggle call: {args}")

        tracked = self._patch_env(
            mod,
            monkeypatch,
            accounts=[("kaggle-1", "kaggle"), ("kaggle-2", "kaggle")],
            owners={"kaggle-1": "alice", "kaggle-2": "bob"},
            kaggle_tokens={"kaggle-1": kg_secret, "kaggle-2": kg_secret},
            wandb_key=None,  # Must NOT require W&B keyring entry in --add-hf-token mode
            clipboard_values=[hf_secret],
            fake_kaggle=_fake_kaggle,
        )

        rc = mod.main(["--accounts", "kaggle-1", "--add-hf-token"])
        captured = capsys.readouterr().out

        assert rc == 0
        # Only one clipboard read (HF token); GitHub token must NOT be prompted.
        assert tracked["clip_calls"][0] == 1
        assert len(tracked["prompts"]) == 1
        assert "hf_" in tracked["prompts"][0].lower()
        assert "github" not in tracked["prompts"][0].lower()

        # Exact sequence for selected account only: download -> version
        assert [c[0] for c in kaggle_calls] == ["kaggle-1", "kaggle-1"]
        assert kaggle_calls[0][1][:2] == ["datasets", "download"]
        assert kaggle_calls[0][1][kaggle_calls[0][1].index("-d") + 1] == "alice/ecc-credentials"
        assert kaggle_calls[1][1][:2] == ["datasets", "version"]

        # Merged JSON keeps existing keys and sets HF_TOKEN; metadata has correct id
        assert uploaded_payloads["kaggle-1"] == {
            "WANDB_API_KEY": wb_secret,
            "GITHUB_TOKEN": gh_secret,
            "EXTRA_EXISTING": "preserve-me",
            "HF_TOKEN": hf_secret,
        }
        assert uploaded_metadata["kaggle-1"]["id"] == "alice/ecc-credentials"

        # Temp staging directory cleaned up
        assert len(tracked["created_stages"]) == 1
        assert not tracked["created_stages"][0].exists()

        # No secret leaked to stdout
        for secret in (hf_secret, gh_secret, wb_secret, kg_secret):
            assert secret not in captured

    def test_add_hf_token_skips_missing_dataset_and_continues_to_other_accounts(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        mod = _load_setup_module()
        hf_secret = "hf_FakeSecretTokenBeta123456"
        wb_secret = "wandb_v1_FakeExistingWandbKey1234567890"
        gh_secret = "github_pat_FakeExistingGitHub1234567890"
        versioned_accounts: list[str] = []

        def _fake_kaggle(nick: str, token: str, args: list[str]) -> subprocess.CompletedProcess[str]:
            if args[:2] == ["datasets", "download"]:
                if nick == "kaggle-1":
                    return subprocess.CompletedProcess(args, 1, stdout="", stderr="404 - Not Found")
                if nick == "kaggle-2":
                    # Download succeeds but ecc_credentials.json is absent
                    return subprocess.CompletedProcess(args, 0, stdout="ok", stderr="")
                out_dir = Path(args[args.index("-p") + 1])
                (out_dir / "ecc_credentials.json").write_text(
                    json.dumps({"WANDB_API_KEY": wb_secret, "GITHUB_TOKEN": gh_secret}),
                    encoding="utf-8",
                )
                return subprocess.CompletedProcess(args, 0, stdout="ok", stderr="")
            if args[:2] == ["datasets", "version"]:
                versioned_accounts.append(nick)
                return subprocess.CompletedProcess(args, 0, stdout="versioned", stderr="")
            raise AssertionError(f"Unexpected _kaggle call: {args}")

        tracked = self._patch_env(
            mod,
            monkeypatch,
            accounts=[("kaggle-1", "kaggle"), ("kaggle-2", "kaggle"), ("kaggle-3", "kaggle")],
            owners={"kaggle-1": "alice", "kaggle-2": "bob", "kaggle-3": "carol"},
            kaggle_tokens={
                "kaggle-1": "KGAT_Fake11111111",
                "kaggle-2": "KGAT_Fake22222222",
                "kaggle-3": "KGAT_Fake33333333",
            },
            clipboard_values=[hf_secret],
            fake_kaggle=_fake_kaggle,
        )

        mod.main(["--add-hf-token"])
        captured = capsys.readouterr().out

        assert captured.count("SKIP (no existing credentials dataset; run a full setup first)") == 2
        assert versioned_accounts == ["kaggle-3"]
        assert len(tracked["created_stages"]) == 3
        assert all(not p.exists() for p in tracked["created_stages"])
        assert hf_secret not in captured

    @pytest.mark.parametrize("bad_token", ["", "hf_", "not_hf_token123", "hf_has space123", "hf_line\nbreak"])
    def test_add_hf_token_rejects_invalid_clipboard_token(
        self,
        bad_token: str,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        mod = _load_setup_module()
        kaggle_called = False

        def _fake_kaggle(*_a: Any, **_kw: Any) -> Any:
            nonlocal kaggle_called
            kaggle_called = True
            raise AssertionError("Should not invoke _kaggle for invalid token")

        self._patch_env(
            mod,
            monkeypatch,
            accounts=[("kaggle-1", "kaggle")],
            owners={"kaggle-1": "alice"},
            kaggle_tokens={"kaggle-1": "KGAT_Fake11111111"},
            clipboard_values=[bad_token],
            fake_kaggle=_fake_kaggle,
        )

        rc = mod.main(["--add-hf-token"])
        captured = capsys.readouterr().out
        assert rc == 1
        assert not kaggle_called
        if len(bad_token.strip()) > 3:
            assert bad_token not in captured

    def test_add_hf_token_replaces_existing_hf_token_and_handles_corrupt_json(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        mod = _load_setup_module()
        old_hf = "hf_OldSecretToken11111111"
        new_hf = "hf_NewSecretToken22222222"
        wb_secret = "wandb_v1_FakeKeepWandb1234567890"
        gh_secret = "github_pat_FakeKeepGitHub1234567890"
        uploaded: dict[str, Any] = {}

        def _fake_kaggle(nick: str, token: str, args: list[str]) -> subprocess.CompletedProcess[str]:
            if args[:2] == ["datasets", "download"]:
                out_dir = Path(args[args.index("-p") + 1])
                if nick == "kaggle-1":
                    (out_dir / "ecc_credentials.json").write_text(
                        json.dumps({"WANDB_API_KEY": wb_secret, "GITHUB_TOKEN": gh_secret, "HF_TOKEN": old_hf}),
                        encoding="utf-8",
                    )
                else:
                    # Non-dict JSON payload must be rejected cleanly without versioning
                    (out_dir / "ecc_credentials.json").write_text('["not-a-dict"]', encoding="utf-8")
                return subprocess.CompletedProcess(args, 0, stdout="ok", stderr="")
            if args[:2] == ["datasets", "version"]:
                stage = Path(args[args.index("-p") + 1])
                uploaded[nick] = json.loads(
                    (stage / "ecc_credentials.json").read_text(encoding="utf-8")
                )
                return subprocess.CompletedProcess(args, 0, stdout=f"ok {old_hf} {new_hf}", stderr="")
            raise AssertionError(f"Unexpected _kaggle call: {args}")

        tracked = self._patch_env(
            mod,
            monkeypatch,
            accounts=[("kaggle-1", "kaggle"), ("kaggle-2", "kaggle")],
            owners={"kaggle-1": "alice", "kaggle-2": "bob"},
            kaggle_tokens={"kaggle-1": "KGAT_Fake11111111", "kaggle-2": "KGAT_Fake22222222"},
            clipboard_values=[new_hf],
            fake_kaggle=_fake_kaggle,
        )

        rc = mod.main(["--add-hf-token"])
        captured = capsys.readouterr().out

        assert rc == 1
        assert list(uploaded) == ["kaggle-1"]
        assert uploaded["kaggle-1"] == {
            "WANDB_API_KEY": wb_secret,
            "GITHUB_TOKEN": gh_secret,
            "HF_TOKEN": new_hf,
        }
        assert "FAILED" in captured
        assert "not-a-dict" not in captured
        assert old_hf not in captured
        assert new_hf not in captured
        assert all(not p.exists() for p in tracked["created_stages"])

    def test_default_full_rotate_unchanged_without_hf_flag(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        mod = _load_setup_module()
        wb_secret = "wandb_v1_FakeWandbKeyRotate123456"
        gh_secret = "github_pat_FakeGitHubRotate12345678"
        uploaded: dict[str, Any] = {}

        def _fake_kaggle(nick: str, token: str, args: list[str]) -> subprocess.CompletedProcess[str]:
            if args[:2] == ["datasets", "status"]:
                return subprocess.CompletedProcess(args, 0, stdout="ready", stderr="")
            if args[:2] == ["datasets", "version"]:
                stage = Path(args[args.index("-p") + 1])
                uploaded[nick] = json.loads(
                    (stage / "ecc_credentials.json").read_text(encoding="utf-8")
                )
                return subprocess.CompletedProcess(args, 0, stdout="ok", stderr="")
            raise AssertionError(f"Unexpected _kaggle call: {args}")

        tracked = self._patch_env(
            mod,
            monkeypatch,
            accounts=[("kaggle-1", "kaggle"), ("wandb-main", "wandb")],
            owners={"kaggle-1": "alice"},
            kaggle_tokens={"kaggle-1": "KGAT_Fake11111111"},
            wandb_key=wb_secret,
            clipboard_values=[gh_secret],
            fake_kaggle=_fake_kaggle,
        )

        rc = mod.main([])
        captured = capsys.readouterr().out

        assert rc == 0
        assert tracked["clip_calls"][0] == 1
        assert uploaded["kaggle-1"] == {"WANDB_API_KEY": wb_secret, "GITHUB_TOKEN": gh_secret}
        assert "HF_TOKEN" not in uploaded["kaggle-1"]
        assert wb_secret not in captured
        assert gh_secret not in captured

    def test_full_rotate_with_hf_token_flag_includes_hf_token(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        mod = _load_setup_module()
        wb_secret = "wandb_v1_FakeWandbKeyRotate123456"
        gh_secret = "github_pat_FakeGitHubRotate12345678"
        hf_secret = "hf_FakeFullRotateToken12345678"
        uploaded: dict[str, Any] = {}

        def _fake_kaggle(nick: str, token: str, args: list[str]) -> subprocess.CompletedProcess[str]:
            if args[:2] == ["datasets", "status"]:
                return subprocess.CompletedProcess(args, 1, stdout="", stderr="404")
            if args[:2] == ["datasets", "create"]:
                stage = Path(args[args.index("-p") + 1])
                uploaded[nick] = json.loads(
                    (stage / "ecc_credentials.json").read_text(encoding="utf-8")
                )
                return subprocess.CompletedProcess(args, 0, stdout=f"created {hf_secret}", stderr="")
            raise AssertionError(f"Unexpected _kaggle call: {args}")

        tracked = self._patch_env(
            mod,
            monkeypatch,
            accounts=[("kaggle-1", "kaggle"), ("wandb-main", "wandb")],
            owners={"kaggle-1": "alice"},
            kaggle_tokens={"kaggle-1": "KGAT_Fake11111111"},
            wandb_key=wb_secret,
            clipboard_values=[gh_secret, hf_secret],
            fake_kaggle=_fake_kaggle,
        )

        rc = mod.main(["--hf-token"])
        captured = capsys.readouterr().out

        assert rc == 0
        assert tracked["clip_calls"][0] == 2
        assert uploaded["kaggle-1"] == {
            "WANDB_API_KEY": wb_secret,
            "GITHUB_TOKEN": gh_secret,
            "HF_TOKEN": hf_secret,
        }
        for secret in (wb_secret, gh_secret, hf_secret):
            assert secret not in captured
        assert all(not p.exists() for p in tracked["created_stages"])

    def test_add_hf_token_and_hf_token_flags_are_mutually_exclusive(self) -> None:
        mod = _load_setup_module()
        with pytest.raises(SystemExit) as exc_info:
            mod.main(["--add-hf-token", "--hf-token"])
        assert exc_info.value.code == 2


class TestHfCredentialConfig:
    def test_launch_settings_default_and_config_loading(self, tmp_path: Path) -> None:
        assert LaunchSettings().hf_credential_label == "HF_TOKEN"

        example_cfg = load_config(REPO_ROOT / "ecc_config.example.toml")
        assert example_cfg.launch.hf_credential_label == "HF_TOKEN"

        custom_cfg = tmp_path / "custom.toml"
        custom_cfg.write_text(
            '[launch]\nenabled = true\nhf_credential_label = "  CUSTOM_HF_LABEL  "\n',
            encoding="utf-8",
        )
        assert load_config(custom_cfg).launch.hf_credential_label == "CUSTOM_HF_LABEL"

        bad_cfg = tmp_path / "bad.toml"
        bad_cfg.write_text("[launch]\nhf_credential_label = 123\n", encoding="utf-8")
        with pytest.raises(ConfigError):
            load_config(bad_cfg)


class TestRunnerTemplateHfToken:
    def test_rendered_runner_compiles_with_default_and_custom_hf_label(self) -> None:
        wheel_b64 = base64.b64encode(b"fake-wheel").decode("ascii")
        default_src = render_runner(_sample_params(), wheel_b64)
        ast.parse(default_src)
        compile(default_src, "<default_runner>", "exec")
        assert 'HF_CREDENTIAL_LABEL = \'HF_TOKEN\'' in default_src or 'HF_CREDENTIAL_LABEL = "HF_TOKEN"' in default_src

        custom_src = render_runner(_sample_params(hf_credential_label="CUSTOM_HF_CRED"), wheel_b64)
        ast.parse(custom_src)
        compile(custom_src, "<custom_runner>", "exec")
        assert "CUSTOM_HF_CRED" in custom_src
        assert "hf_Fake" not in custom_src

    def test_generated_runner_exports_hf_token_when_present_and_redacts_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        wheel_b64 = base64.b64encode(b"fake-wheel").decode("ascii")
        hf_secret = "hf_FakeRunnerSecret1234567890"
        wb_secret = "wandb_v1_FakeRunnerWandbKey1234567890"
        src = render_runner(_sample_params(monitor_mode="script", preflight=False), wheel_b64)

        res = _exec_rendered_runner(
            src,
            tmp_path=tmp_path,
            monkeypatch=monkeypatch,
            creds={"WANDB_API_KEY": wb_secret, "HF_TOKEN": hf_secret},
        )
        captured = capsys.readouterr().out

        assert res["rc"] == 0
        assert "[ECC] HF token: present" in captured
        assert hf_secret not in captured
        assert wb_secret not in captured

        assert len(res["stream_calls"]) == 1
        child_env = res["stream_calls"][0]["env"]
        assert child_env["HF_TOKEN"] == hf_secret
        assert child_env["HUGGING_FACE_HUB_TOKEN"] == hf_secret
        assert hf_secret in res["stream_calls"][0]["secrets"]

    def test_generated_runner_omits_hf_token_when_absent(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        wheel_b64 = base64.b64encode(b"fake-wheel").decode("ascii")
        wb_secret = "wandb_v1_FakeRunnerWandbKey1234567890"
        src = render_runner(_sample_params(monitor_mode="script", preflight=False), wheel_b64)

        res = _exec_rendered_runner(
            src,
            tmp_path=tmp_path,
            monkeypatch=monkeypatch,
            creds={"WANDB_API_KEY": wb_secret},
        )
        captured = capsys.readouterr().out

        assert res["rc"] == 0
        assert "[ECC] HF token: absent" in captured
        assert len(res["stream_calls"]) == 1
        child_env = res["stream_calls"][0]["env"]
        assert "HF_TOKEN" not in child_env
        assert "HUGGING_FACE_HUB_TOKEN" not in child_env

    def test_generated_runner_falls_back_to_kaggle_secret_for_hf_token(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        wheel_b64 = base64.b64encode(b"fake-wheel").decode("ascii")
        hf_secret = "hf_FakeKaggleSecretFallback12345"
        wb_secret = "wandb_v1_FakeRunnerWandbKey1234567890"
        src = render_runner(
            _sample_params(monitor_mode="script", preflight=False, hf_credential_label="CUSTOM_HF_LABEL"),
            wheel_b64,
        )

        res = _exec_rendered_runner(
            src,
            tmp_path=tmp_path,
            monkeypatch=monkeypatch,
            creds={"WANDB_API_KEY": wb_secret},
            kaggle_secrets={"CUSTOM_HF_LABEL": hf_secret},
        )
        captured = capsys.readouterr().out

        assert res["rc"] == 0
        assert "[ECC] HF token: present" in captured
        assert hf_secret not in captured
        child_env = res["stream_calls"][0]["env"]
        assert child_env["HF_TOKEN"] == hf_secret
        assert child_env["HUGGING_FACE_HUB_TOKEN"] == hf_secret
        assert hf_secret in res["stream_calls"][0]["secrets"]

    def test_generated_runner_main_redacts_hf_token_in_real_child_stdout(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        wheel_b64 = base64.b64encode(b"fake-wheel").decode("ascii")
        hf_secret = "hf_Short1"  # intentionally shorter than regex 8-char threshold to prove active_secrets works
        wb_secret = "wandb_v1_FakeRunnerWandbKey1234567890"
        cmd = (
            f'"{sys.executable}" -c '
            '"import os; print(os.environ[\'HF_TOKEN\'], os.environ[\'HUGGING_FACE_HUB_TOKEN\'])"'
        )
        src = render_runner(_sample_params(command=cmd, monitor_mode="script", preflight=False), wheel_b64)

        code = compile(src, "<rendered_runner_stream>", "exec")
        ns: dict[str, Any] = {"__name__": "rendered_runner_stream_test"}
        exec(code, ns)

        monkeypatch.chdir(tmp_path)
        import urllib.request

        monkeypatch.setattr(urllib.request, "urlopen", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("offline")))
        ns["_load_credentials_file"] = lambda: {"WANDB_API_KEY": wb_secret, "HF_TOKEN": hf_secret}
        ns["_get_kaggle_secret"] = lambda _label: None

        def _fake_step(argv: list[str], **_kw: Any) -> int:
            if argv[:2] == ["git", "init"] and len(argv) >= 3:
                Path(argv[2]).mkdir(parents=True, exist_ok=True)
            return 0

        ns["_run_step"] = _fake_step
        for key in (
            "ECC_PROJECT",
            "ECC_ACCOUNT",
            "ECC_KAGGLE_KERNEL",
            "ECC_NOTEBOOK_URL",
            "ECC_GIT_BRANCH",
            "ECC_GIT_SHA",
            "ECC_GIT_REPO",
            "ECC_LAUNCH_ID",
            "ECC_RUN_NAME",
            "WANDB_API_KEY",
            "HF_TOKEN",
            "HUGGING_FACE_HUB_TOKEN",
        ):
            monkeypatch.delenv(key, raising=False)

        rc = ns["main"]()
        out = capsys.readouterr().out

        assert rc == 0
        assert "[ECC] HF token: present" in out
        assert hf_secret not in out
        assert f"{REDACTED} {REDACTED}" in out

    @pytest.mark.parametrize("with_hf", [True, False])
    def test_preflight_reports_hf_presence_only_without_leaking_value(
        self,
        with_hf: bool,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        wheel_b64 = base64.b64encode(b"fake-wheel").decode("ascii")
        hf_secret = "hf_FakePreflightSecret1234567890"
        wb_secret = "wandb_v1_FakePreflightWandbKey1234567890"
        creds = {"WANDB_API_KEY": wb_secret}
        if with_hf:
            creds["HF_TOKEN"] = hf_secret
        src = render_runner(_sample_params(monitor_mode="runner", preflight=True), wheel_b64)

        res = _exec_rendered_runner(
            src,
            tmp_path=tmp_path,
            monkeypatch=monkeypatch,
            creds=creds,
        )
        captured = capsys.readouterr().out

        assert res["rc"] == 0
        expected_status = "present" if with_hf else "absent"
        assert f"[ECC] HF token: {expected_status}" in captured
        assert hf_secret not in captured
        assert wb_secret not in captured

    def test_hf_token_redacted_by_helpers_and_streamed_subprocess(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        hf_secret = "hf_FakeStreamedTokenAbCdEf123456"
        line = f"Uploading checkpoint with token {hf_secret} to hub"

        assert hf_secret not in redact(line)
        assert REDACTED in redact(line)
        assert hf_secret not in redact_runner_text(line)
        assert REDACTED in redact_runner_text(line)

        # Also exercise the generated runner's own _run_command_streaming against a real subprocess.
        wheel_b64 = base64.b64encode(b"fake-wheel").decode("ascii")
        src = render_runner(_sample_params(), wheel_b64)
        ns: dict[str, Any] = {"__name__": "stream_redact_test"}
        exec(compile(src, "<stream_redact>", "exec"), ns)

        cmd = f'"{sys.executable}" -c "import os; print(\'leak=\', os.environ[\'HF_TOKEN\'])"'
        env = {"HF_TOKEN": hf_secret, "PATH": ""}
        rc = ns["_run_command_streaming"](cmd, cwd=tmp_path, env=env, secrets=[hf_secret])
        out = capsys.readouterr().out

        assert rc == 0
        assert hf_secret not in out
        assert REDACTED in out
