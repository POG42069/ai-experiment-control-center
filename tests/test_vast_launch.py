"""Unit tests for tools/vast_launch.py and tools/vast_bootstrap.py (no network, no real keys)."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import vast_bootstrap  # noqa: E402
import vast_launch  # noqa: E402

SAMPLE_COMMIT = "0123456789abcdef0123456789abcdef01234567"
FAKE_VAST_KEY = "vast_secret_api_key_999888777"
FAKE_WANDB_KEY = "wandb_v1_fake_secret_token_abcdef123456"
FAKE_GH_TOKEN = "ghp_FakeGitHubSecretToken1234567890"
FAKE_HF_TOKEN = "hf_FakeHuggingFaceSecretToken987654"


def _make_offer(
    offer_id: int = 101,
    *,
    gpu_name: str = "A100 SXM4",
    num_gpus: int = 1,
    gpu_ram: float = 81920.0,
    dph_total: float = 1.50,
    reliability: float = 0.992,
    inet_down: float = 2500.0,
    disk_space: float = 400.0,
    rentable: bool = True,
    verified: bool = True,
    cuda_max_good: float = 12.4,
    geolocation: str = "US",
) -> dict[str, Any]:
    return {
        "id": offer_id,
        "gpu_name": gpu_name,
        "num_gpus": num_gpus,
        "gpu_ram": gpu_ram,
        "dph_total": dph_total,
        "reliability": reliability,
        "inet_down": inet_down,
        "disk_space": disk_space,
        "rentable": rentable,
        "verified": verified,
        "cuda_max_good": cuda_max_good,
        "geolocation": geolocation,
    }


class FakeVastClient:
    """In-memory stand-in for vastai.VastAI matching real SDK methods and payloads."""

    def __init__(
        self,
        *,
        credit: float = 5.0,
        balance: float = 0.0,
        offers: list[dict[str, Any]] | None = None,
        ssh_keys: list[dict[str, Any]] | None = None,
        instances: list[dict[str, Any]] | None = None,
        instance_status_plan: dict[int, list[str]] | None = None,
        destroy_failures_before_ok: int = 0,
        keep_instance_after_destroy: bool = False,
    ) -> None:
        self.user = {
            "id": 9999,
            "credit": credit,
            "balance": balance,
            "billing_creditonly": True,
            "email_verified": True,
        }
        self.offers = list(offers) if offers is not None else []
        self.ssh_keys = list(ssh_keys) if ssh_keys is not None else []
        self.instances: dict[int, dict[str, Any]] = {
            int(inst["id"]): dict(inst) for inst in (instances or [])
        }
        self.next_contract = 5000
        self.created: list[dict[str, Any]] = []
        self.destroyed: list[int] = []
        self.added_ssh_keys: list[str] = []
        self.search_calls: list[dict[str, Any]] = []
        self._status_plan = {
            k: list(v) for k, v in (instance_status_plan or {}).items()
        }
        self._destroy_failures_remaining = destroy_failures_before_ok
        self._keep_after_destroy = keep_instance_after_destroy

    def show_user(self) -> dict[str, Any]:
        return dict(self.user)

    def search_offers(
        self,
        query: str | None = None,
        type: str = "on-demand",
        order: str = "score-",
        limit: int | None = None,
        storage: float = 5.0,
        no_default: bool = False,
    ) -> list[dict[str, Any]]:
        self.search_calls.append(
            {
                "query": query,
                "type": type,
                "order": order,
                "limit": limit,
                "storage": storage,
                "no_default": no_default,
            }
        )
        return [dict(o) for o in self.offers]

    def show_ssh_keys(self) -> list[dict[str, Any]]:
        return [dict(k) for k in self.ssh_keys]

    def create_ssh_key(self, ssh_key: str | None = None) -> dict[str, Any]:
        assert ssh_key
        self.added_ssh_keys.append(ssh_key)
        entry = {"id": len(self.ssh_keys) + 1, "public_key": ssh_key}
        self.ssh_keys.append(entry)
        return {"success": True, "key": entry}

    def create_instance(self, id: int, **kwargs: Any) -> dict[str, Any]:
        contract_id = self.next_contract
        self.next_contract += 1
        record = {"offer_id": id, "contract_id": contract_id, **kwargs}
        self.created.append(record)
        offer = next((o for o in self.offers if int(o["id"]) == int(id)), {})
        self.instances[contract_id] = {
            "id": contract_id,
            "offer_id": id,
            "label": kwargs.get("label") or "",
            "actual_status": "loading",
            "gpu_name": offer.get("gpu_name", "A100 SXM4"),
            "num_gpus": offer.get("num_gpus", 1),
            "dph_total": offer.get("dph_total", 1.5),
            "ssh_host": f"10.0.0.{contract_id % 250}",
            "ssh_port": 22000 + (contract_id % 1000),
            "duration": 10.0,
        }
        return {"success": True, "new_contract": contract_id}

    def show_instance(self, id: int) -> dict[str, Any] | None:
        inst = self.instances.get(int(id))
        if inst is None:
            return None
        offer_id = inst.get("offer_id")
        plan = self._status_plan.get(int(id))
        if plan is None and offer_id is not None:
            plan = self._status_plan.get(int(offer_id))
        if plan is not None:
            status = plan.pop(0) if len(plan) > 1 else plan[0]
            inst["actual_status"] = status
        else:
            inst["actual_status"] = "running"
        return dict(inst)

    def show_instances(self) -> list[dict[str, Any]]:
        return [dict(v) for v in self.instances.values()]

    def ssh_url(self, id: int) -> str:
        inst = self.instances.get(int(id))
        if not inst:
            return ""
        return f"ssh://root@{inst['ssh_host']}:{inst['ssh_port']}"

    def destroy_instance(self, id: int) -> dict[str, Any]:
        self.destroyed.append(int(id))
        if self._destroy_failures_remaining > 0:
            self._destroy_failures_remaining -= 1
            raise RuntimeError("transient vast API error")
        if not self._keep_after_destroy:
            self.instances.pop(int(id), None)
        return {"success": True}


class FakeClock:
    def __init__(self, start: float = 1000.0, events: list[tuple[str, Any]] | None = None) -> None:
        self.now = start
        self.sleeps: list[float] = []
        self._events = events

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        if self._events is not None:
            self._events.append(("sleep", float(seconds)))
        self.now += seconds


class FakeSecretStore:
    def __init__(self, values: dict[tuple[str, str], str] | None = None) -> None:
        self._values = dict(values) if values is not None else {
            ("vast", "vast-1"): FAKE_VAST_KEY,
            ("wandb", "wandb-main"): FAKE_WANDB_KEY,
            ("github", "github-main"): FAKE_GH_TOKEN,
            ("huggingface", "hf-main"): FAKE_HF_TOKEN,
        }

    def get(self, platform: str, nickname: str) -> str | None:
        return self._values.get((platform, nickname))


def _default_run_args(tmp_path: Path, **overrides: Any) -> list[str]:
    opts: dict[str, Any] = {
        "--nickname": "vast-1",
        "--repo": "example-org/example-repo",
        "--branch": "exp/test",
        "--commit": SAMPLE_COMMIT,
        "--project": "demo-proj",
        "--run-name": "smoke-run",
        "--cmd": "python train.py --steps 5",
        "--max-hours": "2.0",
        "--max-usd": "4.0",
        "--max-dph": "2.5",
        "--reserve-usd": "0.5",
        "--log-file": str(tmp_path / "run.log"),
    }
    opts.update(overrides)
    argv = ["run"]
    for k, v in opts.items():
        if v is None:
            continue
        if isinstance(v, bool):
            if v:
                argv.append(k)
        elif isinstance(v, list):
            argv.append(k)
            argv.extend(str(item) for item in v)
        else:
            argv.extend([k, str(v)])
    return argv


def _parse_scp_args(argv_list: list[str]) -> tuple[list[Path], str]:
    sources: list[Path] = []
    idx = 1
    while idx < len(argv_list) - 1:
        tok = argv_list[idx]
        if tok in ("-P", "-i", "-o"):
            idx += 2
            continue
        if tok.startswith("-"):
            idx += 1
            continue
        sources.append(Path(tok))
        idx += 1
    return sources, argv_list[-1]


def _make_fake_subproc(
    *,
    poll_responses: list[subprocess.CompletedProcess[str] | BaseException],
    scp_fail_on: str | None = None,
    scp_failures: int = 0,
    scp_error_stderr: str = "Connection closed by 100.30.175.31 port 17692\nscp: Connection closed",
    scp_success_stderr: str = "",
    ssh_ready_fail_count: int = 0,
    warmup_outcomes: list[int] | None = None,
    cuda_probe_outcomes: list[int] | None = None,
    cuda_probe_error_stderr: str = "UserWarning: Error 804: forward compatibility was attempted on non supported HW\nAssertionError: CUDA unavailable",
    launch_failures: int = 0,
    events: list[tuple[str, Any]] | None = None,
):
    recorded: list[list[str]] = []
    uploaded_files: dict[str, bytes] = {}
    poll_iter = iter(poll_responses)
    ready_fails = {"remaining": ssh_ready_fail_count}
    scp_fails = {"remaining": scp_failures}
    launch_fails = {"remaining": launch_failures}
    warmup_queue = list(warmup_outcomes) if warmup_outcomes is not None else None
    cuda_queue = list(cuda_probe_outcomes) if cuda_probe_outcomes is not None else None

    def runner(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        argv_list = [str(x) for x in argv]
        recorded.append(argv_list)
        exe = Path(argv_list[0]).name.lower()
        if exe == "ssh-keygen":
            f_idx = argv_list.index("-f")
            key_path = Path(argv_list[f_idx + 1])
            key_path.parent.mkdir(parents=True, exist_ok=True)
            key_path.write_text("PRIVATE-TEST-KEY\n", encoding="utf-8")
            key_path.with_suffix(".pub").write_text(
                "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestKeyMaterial ecc-vast\n",
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(argv_list, 0, stdout="", stderr="")
        if exe == "scp":
            sources, dst = _parse_scp_args(argv_list)
            if events is not None:
                events.append(("scp", [p.name for p in sources]))
            for src in sources:
                assert src.is_file(), f"Staged file missing during scp attempt: {src}"
            if scp_fails["remaining"] > 0:
                scp_fails["remaining"] -= 1
                return subprocess.CompletedProcess(argv_list, 255, stdout="", stderr=scp_error_stderr)
            if scp_fail_on and (scp_fail_on in dst or any(scp_fail_on in str(s) for s in sources)):
                return subprocess.CompletedProcess(argv_list, 255, stdout="", stderr=scp_error_stderr)
            for src in sources:
                remote_key = f"{dst}{src.name}" if dst.endswith("/") else dst
                uploaded_files[remote_key] = src.read_bytes()
            return subprocess.CompletedProcess(argv_list, 0, stdout="", stderr=scp_success_stderr)
        if exe == "ssh":
            remote_cmd = argv_list[-1]
            if "echo __ECC_SSH_OK__" in remote_cmd:
                if events is not None:
                    events.append(("ssh_ready", remote_cmd))
                if ready_fails["remaining"] > 0:
                    ready_fails["remaining"] -= 1
                    return subprocess.CompletedProcess(argv_list, 255, stdout="", stderr="refused")
                return subprocess.CompletedProcess(argv_list, 0, stdout="__ECC_SSH_OK__\n", stderr="")
            if remote_cmd.strip() == "echo ok":
                rc = warmup_queue.pop(0) if warmup_queue else 0
                if events is not None:
                    events.append(("ssh_warmup", rc))
                if rc != 0:
                    return subprocess.CompletedProcess(
                        argv_list, rc, stdout="", stderr="Connection closed by proxy"
                    )
                return subprocess.CompletedProcess(argv_list, 0, stdout="ok\n", stderr="")
            if "__ECC_CUDA_OK__" in remote_cmd:
                rc = cuda_queue.pop(0) if cuda_queue else 0
                if events is not None and cuda_probe_outcomes is not None:
                    events.append(("cuda_probe", rc))
                if rc != 0:
                    return subprocess.CompletedProcess(
                        argv_list, rc, stdout="", stderr=cuda_probe_error_stderr
                    )
                return subprocess.CompletedProcess(
                    argv_list, 0, stdout="__ECC_CUDA_OK__ count=1 dev=FakeGPU\n", stderr=""
                )
            if "nohup" in remote_cmd and "/workspace/vast_bootstrap.py" in remote_cmd:
                if events is not None:
                    events.append(("ssh_launch", remote_cmd))
                if launch_fails["remaining"] > 0:
                    launch_fails["remaining"] -= 1
                    return subprocess.CompletedProcess(
                        argv_list, 255, stdout="", stderr="Connection reset by peer"
                    )
                return subprocess.CompletedProcess(argv_list, 0, stdout="", stderr="")
            if "__ECC_STATUS__" in remote_cmd:
                if events is not None:
                    events.append(("ssh_poll", None))
                nxt = next(poll_iter)
                if isinstance(nxt, BaseException):
                    raise nxt
                return nxt
        return subprocess.CompletedProcess(argv_list, 0, stdout="", stderr="")

    return runner, recorded, uploaded_files


# ======================================================================
# 1. Offer filtering + cheapest selection
# ======================================================================


def test_filter_and_rank_offers_filters_requirements_and_picks_cheapest():
    offers = [
        _make_offer(1, gpu_name="RTX 4090", dph_total=0.50),  # wrong GPU
        _make_offer(2, gpu_name="A100 SXM4", gpu_ram=40960.0, dph_total=0.80),  # < 75 GB
        _make_offer(3, gpu_name="A100 SXM4", reliability=0.95, dph_total=0.90),  # low rel
        _make_offer(4, gpu_name="A100 SXM4", inet_down=400.0, dph_total=0.95),  # slow net
        _make_offer(5, gpu_name="A100 SXM4", disk_space=120.0, dph_total=1.00),  # small disk
        _make_offer(6, gpu_name="A100 SXM4", rentable=False, dph_total=1.05),  # not rentable
        _make_offer(7, gpu_name="A100 SXM4", verified=False, dph_total=1.10),  # unverified
        _make_offer(8, gpu_name="A100 SXM4", num_gpus=2, dph_total=1.15),  # wrong gpu count
        _make_offer(9, gpu_name="H100 SXM", dph_total=2.20),  # valid, more expensive
        _make_offer(10, gpu_name="A100 SXM4", dph_total=1.45),  # valid, cheapest
    ]
    ranked = vast_launch.filter_and_rank_offers(
        offers,
        gpus=["A100_SXM4", "A100_PCIE", "H100_SXM", "H100_PCIE"],
        num_gpus=1,
        min_gpu_ram_gb=75.0,
        min_reliability=0.98,
        min_inet_down=1000.0,
        disk_gb=200.0,
    )
    assert [o["id"] for o in ranked] == [10, 9]


# ======================================================================
# 2. Budget guard refusals -> exit 10/11 and create_instance NEVER called
# ======================================================================


def test_budget_guard_refuses_when_dph_times_hours_exceeds_max_usd(tmp_path, capsys):
    client = FakeVastClient(credit=10.0, offers=[_make_offer(10, dph_total=1.80)])
    rc = vast_launch.main(
        _default_run_args(tmp_path, **{"--max-hours": "3.0", "--max-usd": "4.0", "--max-dph": "2.5"}),
        client_factory=lambda _nick: client,
        secret_store=FakeSecretStore(),
        ssh_key_path=tmp_path / "ssh" / "id_ed25519",
    )
    assert rc == 10
    assert client.created == []
    assert "max_usd" in capsys.readouterr().out.lower()


def test_budget_guard_refuses_when_max_usd_exceeds_credit_minus_reserve(tmp_path, capsys):
    client = FakeVastClient(credit=5.0, balance=-0.2, offers=[_make_offer(10, dph_total=1.20)])
    rc = vast_launch.main(
        _default_run_args(tmp_path, **{"--max-hours": "2.0", "--max-usd": "4.5", "--reserve-usd": "0.5"}),
        client_factory=lambda _nick: client,
        secret_store=FakeSecretStore(),
        ssh_key_path=tmp_path / "ssh" / "id_ed25519",
    )
    assert rc == 10
    assert client.created == []
    assert "credit" in capsys.readouterr().out.lower()


def test_budget_guard_refuses_when_cheapest_offer_exceeds_max_dph(tmp_path, capsys):
    client = FakeVastClient(credit=20.0, offers=[_make_offer(10, dph_total=2.90)])
    rc = vast_launch.main(
        _default_run_args(tmp_path, **{"--max-hours": "1.0", "--max-usd": "5.0", "--max-dph": "2.5"}),
        client_factory=lambda _nick: client,
        secret_store=FakeSecretStore(),
        ssh_key_path=tmp_path / "ssh" / "id_ed25519",
    )
    assert rc == 10
    assert client.created == []
    assert "max_dph" in capsys.readouterr().out.lower()


def test_budget_guard_exits_11_when_no_offers_match(tmp_path, capsys):
    client = FakeVastClient(credit=20.0, offers=[])
    rc = vast_launch.main(
        _default_run_args(tmp_path, **{"--max-hours": "1.0", "--max-usd": "4.0"}),
        client_factory=lambda _nick: client,
        secret_store=FakeSecretStore(),
        ssh_key_path=tmp_path / "ssh" / "id_ed25519",
    )
    assert rc == 11
    assert client.created == []
    assert "no offer" in capsys.readouterr().out.lower()


def test_plan_only_and_plan_subcommand_never_create_instance(tmp_path, capsys):
    client = FakeVastClient(credit=10.0, offers=[_make_offer(42, dph_total=1.50)])
    rc = vast_launch.main(
        _default_run_args(tmp_path, **{"--plan-only": True}),
        client_factory=lambda _nick: client,
        secret_store=FakeSecretStore(),
        ssh_key_path=tmp_path / "ssh" / "id_ed25519",
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert client.created == []
    assert "42" in out and "1.500" in out and "PLAN_ONLY" in out

    rc_plan = vast_launch.main(
        ["plan", "--max-hours", "2.0", "--max-usd", "4.0"],
        client_factory=lambda _nick: client,
        secret_store=FakeSecretStore(),
        ssh_key_path=tmp_path / "ssh" / "id_ed25519",
    )
    assert rc_plan == 0
    assert client.created == []


# ======================================================================
# 3. Guaranteed destroy in finally: mid-run error, start timeout, Ctrl-C
# ======================================================================


def test_destroy_called_in_finally_when_job_raises_mid_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TEMP", str(tmp_path / "temp"))
    (tmp_path / "temp").mkdir()
    client = FakeVastClient(credit=10.0, offers=[_make_offer(10, dph_total=1.50)])
    clock = FakeClock()
    runner, _, _ = _make_fake_subproc(
        poll_responses=[RuntimeError(f"simulated mid-run crash with {FAKE_WANDB_KEY}\nextra detail")],
    )
    log_file = tmp_path / "run.log"
    rc = vast_launch.main(
        _default_run_args(tmp_path, **{"--log-file": str(log_file)}),
        client_factory=lambda _nick: client,
        secret_store=FakeSecretStore(),
        ssh_key_path=tmp_path / "ssh" / "id_ed25519",
        run_cmd=runner,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    captured = capsys.readouterr()
    out = captured.out
    assert rc == 15
    assert "Traceback" not in out
    assert "Traceback" not in captured.err
    assert len(client.created) == 1
    cid = client.created[0]["contract_id"]
    assert cid in client.destroyed
    assert client.show_instances() == []

    # Single FATAL line (with timestamp), redacted, printed AFTER finally destroy
    fatal_lines = [line for line in out.splitlines() if re.match(r"^\[vast \d{2}:\d{2}:\d{2}\] FATAL ", line)]
    assert len(fatal_lines) == 1
    assert "RuntimeError: simulated mid-run crash" in fatal_lines[0]
    assert FAKE_WANDB_KEY not in out
    assert "[REDACTED]" in fatal_lines[0]
    assert out.index(f"DESTROYED id={cid}") < out.index(fatal_lines[0])
    log_text = log_file.read_text(encoding="utf-8")
    assert FAKE_WANDB_KEY not in log_text
    assert fatal_lines[0] in log_text

    # Local staging dir cleaned up
    assert list((tmp_path / "temp").iterdir()) == []


def test_start_timeout_destroys_first_instance_and_tries_next_offer(tmp_path, monkeypatch):
    monkeypatch.setenv("TEMP", str(tmp_path / "temp"))
    (tmp_path / "temp").mkdir()
    client = FakeVastClient(
        credit=10.0,
        offers=[
            _make_offer(10, dph_total=1.40),
            _make_offer(20, dph_total=1.60),
        ],
        instance_status_plan={
            10: ["loading"],  # first offer never reaches running
            20: ["loading", "running"],  # second offer starts cleanly
        },
    )
    clock = FakeClock()
    runner, _, _ = _make_fake_subproc(
        poll_responses=[
            subprocess.CompletedProcess(["ssh"], 0, stdout="__ECC_STATUS__ alive=0 exitcode=0\nok\n", stderr=""),
        ]
    )
    rc = vast_launch.main(
        _default_run_args(tmp_path, **{"--start-timeout-min": "1", "--max-offer-tries": "2"}),
        client_factory=lambda _nick: client,
        secret_store=FakeSecretStore(),
        ssh_key_path=tmp_path / "ssh" / "id_ed25519",
        run_cmd=runner,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert rc == 0
    assert [c["offer_id"] for c in client.created] == [10, 20]
    first_id, second_id = client.created[0]["contract_id"], client.created[1]["contract_id"]
    assert first_id in client.destroyed
    assert second_id in client.destroyed
    assert client.show_instances() == []


def test_keyboard_interrupt_destroys_instance_in_finally(tmp_path, monkeypatch):
    monkeypatch.setenv("TEMP", str(tmp_path / "temp"))
    (tmp_path / "temp").mkdir()
    client = FakeVastClient(credit=10.0, offers=[_make_offer(10, dph_total=1.50)])
    clock = FakeClock()
    runner, _, _ = _make_fake_subproc(poll_responses=[KeyboardInterrupt()])
    rc = vast_launch.main(
        _default_run_args(tmp_path),
        client_factory=lambda _nick: client,
        secret_store=FakeSecretStore(),
        ssh_key_path=tmp_path / "ssh" / "id_ed25519",
        run_cmd=runner,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert rc == 130
    cid = client.created[0]["contract_id"]
    assert cid in client.destroyed
    assert client.show_instances() == []
    assert list((tmp_path / "temp").iterdir()) == []


def test_destroy_retries_three_times_and_warns_manual_cleanup_if_still_alive(tmp_path, capsys):
    client_ok = FakeVastClient(
        credit=10.0,
        instances=[{"id": 777, "label": "ecc-test", "actual_status": "running", "dph_total": 1.5}],
        destroy_failures_before_ok=2,
    )
    clock = FakeClock()
    ok = vast_launch.destroy_and_verify(client_ok, 777, sleep_fn=clock.sleep)
    out = capsys.readouterr().out
    assert ok is True
    assert client_ok.destroyed == [777, 777, 777]
    assert "DESTROYED id=777" in out

    client_stuck = FakeVastClient(
        credit=10.0,
        instances=[{"id": 888, "label": "ecc-stuck", "actual_status": "running", "dph_total": 1.5}],
        keep_instance_after_destroy=True,
    )
    ok_stuck = vast_launch.destroy_and_verify(client_stuck, 888, sleep_fn=clock.sleep)
    out_stuck = capsys.readouterr().out
    assert ok_stuck is False
    assert "MANUAL CLEANUP NEEDED: vastai destroy instance 888" in out_stuck


# ======================================================================
# 4. Time / cost guard while running + SSH unreachable > 10 min
# ======================================================================


def test_time_guard_destroys_instance_and_exits_13(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TEMP", str(tmp_path / "temp"))
    (tmp_path / "temp").mkdir()
    client = FakeVastClient(credit=10.0, offers=[_make_offer(10, dph_total=1.00)])
    clock = FakeClock()

    # Job keeps reporting alive=1; simulated clock crosses max_hours=0.05 (180s)
    alive_resp = subprocess.CompletedProcess(["ssh"], 0, stdout="__ECC_STATUS__ alive=1 exitcode=\nstep\n", stderr="")
    runner, _, _ = _make_fake_subproc(poll_responses=[alive_resp] * 20)
    rc = vast_launch.main(
        _default_run_args(tmp_path, **{"--max-hours": "0.05", "--max-usd": "4.0"}),
        client_factory=lambda _nick: client,
        secret_store=FakeSecretStore(),
        ssh_key_path=tmp_path / "ssh" / "id_ed25519",
        run_cmd=runner,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    out = capsys.readouterr().out
    assert rc == 13
    assert client.created[0]["contract_id"] in client.destroyed
    assert client.show_instances() == []
    assert "LIMIT HIT" in out.upper()


def test_spend_guard_destroys_instance_before_max_hours_and_exits_13(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TEMP", str(tmp_path / "temp"))
    (tmp_path / "temp").mkdir()
    # Offer advertises $1.50/h (passes budget guard for 2h/$4.00), but running instance reports $2.50/h.
    # Spend hits $4.00 at 1.6h, strictly BEFORE max_hours=2.0h!
    client = FakeVastClient(credit=10.0, offers=[_make_offer(10, dph_total=1.50)])
    orig_show_instance = client.show_instance

    def show_higher_dph(id: int):
        inst = orig_show_instance(id)
        if inst is not None:
            inst["dph_total"] = 2.50
        return inst

    client.show_instance = show_higher_dph  # type: ignore[method-assign]
    clock = FakeClock()

    alive_resp = subprocess.CompletedProcess(["ssh"], 0, stdout="__ECC_STATUS__ alive=1 exitcode=\nstep\n", stderr="")
    runner, _, _ = _make_fake_subproc(poll_responses=[alive_resp] * 200)
    rc = vast_launch.main(
        _default_run_args(tmp_path, **{"--max-hours": "2.0", "--max-usd": "4.0"}),
        client_factory=lambda _nick: client,
        secret_store=FakeSecretStore(),
        ssh_key_path=tmp_path / "ssh" / "id_ed25519",
        run_cmd=runner,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    out = capsys.readouterr().out
    assert rc == 13
    assert client.created[0]["contract_id"] in client.destroyed
    assert client.show_instances() == []
    # Stopped around 1.6h (~5760s), strictly before max_hours=2.0h (7200s)
    elapsed_h = (clock.now - 1000.0) / 3600.0
    assert 1.5 <= elapsed_h < 1.8
    assert "LIMIT HIT" in out.upper()


def test_terminal_start_failure_switches_offer_fast_and_never_rents_over_budget_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("TEMP", str(tmp_path / "temp"))
    (tmp_path / "temp").mkdir()
    client = FakeVastClient(
        credit=10.0,
        offers=[
            _make_offer(10, dph_total=1.50),  # eligible ($3.00 <= $4.00)
            _make_offer(20, dph_total=2.30),  # over max_usd ($4.60 > $4.00) - MUST NOT be rented on retry!
        ],
        instance_status_plan={10: ["exited"]},
    )
    clock = FakeClock()
    runner, _, _ = _make_fake_subproc(poll_responses=[])
    rc = vast_launch.main(
        _default_run_args(tmp_path, **{"--max-hours": "2.0", "--max-usd": "4.0", "--start-timeout-min": "15", "--max-offer-tries": "3"}),
        client_factory=lambda _nick: client,
        secret_store=FakeSecretStore(),
        ssh_key_path=tmp_path / "ssh" / "id_ed25519",
        run_cmd=runner,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert rc == 11
    assert [c["offer_id"] for c in client.created] == [10]
    assert client.created[0]["contract_id"] in client.destroyed
    assert client.show_instances() == []
    # Exited immediately without burning the 15-min start timeout
    assert (clock.now - 1000.0) < 60.0


def test_ssh_key_refused_inside_git_repo(tmp_path):
    client = FakeVastClient(credit=10.0)
    inside_repo = vast_launch.ECC_ROOT / "id_ed25519_should_not_exist"
    with pytest.raises(ValueError, match="Refusing to store SSH key inside"):
        vast_launch.ensure_ssh_key(client, inside_repo)


def test_invalid_commit_sha_rejected_cleanly(tmp_path):
    client = FakeVastClient(credit=10.0, offers=[_make_offer(10)])
    with pytest.raises(SystemExit) as exc_info:
        vast_launch.main(
            _default_run_args(tmp_path, **{"--commit": "not-a-40-hex-sha"}),
            client_factory=lambda _nick: client,
            secret_store=FakeSecretStore(),
        )
    assert exc_info.value.code == 2
    assert client.created == []


def test_vastai_sdk_offline_query_and_create_payload_compatibility():
    """Verify our query string & create_instance kwargs parse cleanly with installed vastai SDK (no network)."""
    from vastai.api import instances as vast_instances
    from vastai.api import query as vast_query

    q = vast_launch.build_offer_query(
        gpus=vast_launch.DEFAULT_GPUS,
        num_gpus=1,
        min_gpu_ram_gb=75.0,
        min_reliability=0.98,
        min_inet_down=1000.0,
        disk_gb=200.0,
    )
    parsed = vast_query.parse_query(
        q, {}, vast_query.offers_fields, vast_query.offers_alias, vast_query.offers_mult
    )
    assert parsed["gpu_name"] == {"in": ["A100 SXM4", "A100 PCIE", "H100 SXM", "H100 PCIE"]}
    assert parsed["gpu_ram"] == {"gte": 75000.0}
    assert parsed["rentable"] == {"eq": True}
    assert parsed["verified"] == {"eq": True}

    payload = vast_instances.build_create_instance_payload(
        image=vast_launch.DEFAULT_IMAGE,
        disk=200.0,
        label="ecc-smoke",
        onstart_cmd=vast_launch.DEFAULT_ONSTART_CMD,
        ssh=True,
        direct=True,
        cancel_unavail=True,
    )
    assert payload["image"] == "vastai/pytorch:@vastai-automatic-tag"
    assert payload["disk"] == 200.0
    assert payload["label"] == "ecc-smoke"
    assert payload["onstart"] == vast_launch.DEFAULT_ONSTART_CMD
    assert payload["runtype"] == "ssh_direc ssh_proxy"
    assert payload["cancel_unavail"] is True
    assert payload["env"] == {}


def test_ssh_unreachable_over_10_min_destroys_instance_and_exits_12(tmp_path, monkeypatch):
    monkeypatch.setenv("TEMP", str(tmp_path / "temp"))
    (tmp_path / "temp").mkdir()
    client = FakeVastClient(credit=10.0, offers=[_make_offer(10, dph_total=1.00)])
    clock = FakeClock()
    fail_resp = subprocess.CompletedProcess(["ssh"], 255, stdout="", stderr="Connection timed out")
    runner, _, _ = _make_fake_subproc(poll_responses=[fail_resp] * 25)
    rc = vast_launch.main(
        _default_run_args(tmp_path, **{"--max-hours": "2.0", "--max-usd": "4.0"}),
        client_factory=lambda _nick: client,
        secret_store=FakeSecretStore(),
        ssh_key_path=tmp_path / "ssh" / "id_ed25519",
        run_cmd=runner,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert rc == 12
    assert client.created[0]["contract_id"] in client.destroyed
    assert client.show_instances() == []


# ======================================================================
# 5. Secrets safety: never in argv/onstart, redacted in logs, temp wiped
# ======================================================================


def test_secrets_never_in_argv_redacted_in_logs_and_temp_deleted(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TEMP", str(tmp_path / "temp"))
    (tmp_path / "temp").mkdir()
    client = FakeVastClient(credit=10.0, offers=[_make_offer(10, dph_total=1.50)])
    clock = FakeClock()
    leaked_log = (
        f"__ECC_STATUS__ alive=0 exitcode=0\n"
        f"training started\n"
        f"leaked wandb={FAKE_WANDB_KEY} gh={FAKE_GH_TOKEN} hf={FAKE_HF_TOKEN} vast={FAKE_VAST_KEY}\n"
    )
    runner, recorded, uploaded = _make_fake_subproc(
        poll_responses=[subprocess.CompletedProcess(["ssh"], 0, stdout=leaked_log, stderr="")]
    )
    log_file = tmp_path / "run.log"
    rc = vast_launch.main(
        _default_run_args(tmp_path, **{"--log-file": str(log_file)}),
        client_factory=lambda _nick: client,
        secret_store=FakeSecretStore(),
        ssh_key_path=tmp_path / "ssh" / "id_ed25519",
        run_cmd=runner,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert rc == 0
    all_secrets = [FAKE_VAST_KEY, FAKE_WANDB_KEY, FAKE_GH_TOKEN, FAKE_HF_TOKEN]

    # 1. Never in any subprocess argv (ssh-keygen, scp, ssh)
    for argv in recorded:
        joined = " ".join(argv)
        for sec in all_secrets:
            assert sec not in joined, f"Secret leaked in argv: {argv}"

    # 2. Never in create_instance payload (onstart_cmd, env, label, image)
    create_blob = json.dumps(client.created[0])
    for sec in all_secrets:
        assert sec not in create_blob

    # 3. Uploaded _ecc_secrets.json has WANDB/GITHUB/HF, never VAST_API_KEY
    sec_upload = next(v for k, v in uploaded.items() if k.endswith("/workspace/_ecc_secrets.json"))
    sec_data = json.loads(sec_upload.decode("utf-8"))
    assert sec_data["WANDB_API_KEY"] == FAKE_WANDB_KEY
    assert sec_data["GITHUB_TOKEN"] == FAKE_GH_TOKEN
    assert sec_data["HF_TOKEN"] == FAKE_HF_TOKEN
    assert "VAST_API_KEY" not in sec_data

    # 4. Redacted in stdout AND local log file
    out = capsys.readouterr().out
    log_text = log_file.read_text(encoding="utf-8")
    for sec in all_secrets:
        assert sec not in out
        assert sec not in log_text
    assert "[REDACTED]" in out
    assert "[REDACTED]" in log_text

    # 5. Temp staging dir (secrets + job + bootstrap + wheel) completely deleted
    assert list((tmp_path / "temp").iterdir()) == []


def test_batched_scp_uploads_all_staged_files_in_single_call(tmp_path, monkeypatch):
    temp_root = tmp_path / "temp"
    temp_root.mkdir()
    monkeypatch.setenv("TEMP", str(temp_root))
    client = FakeVastClient(credit=10.0, offers=[_make_offer(10, dph_total=1.50)])
    clock = FakeClock()
    runner, recorded, uploaded = _make_fake_subproc(
        poll_responses=[
            subprocess.CompletedProcess(["ssh"], 0, stdout="__ECC_STATUS__ alive=0 exitcode=0\nok\n", stderr="")
        ],
        scp_success_stderr="Warning: Permanently added '[10.0.0.0]:22000' (ED25519) to the list of known hosts.\n",
    )
    rc = vast_launch.main(
        _default_run_args(tmp_path),
        client_factory=lambda _nick: client,
        secret_store=FakeSecretStore(),
        ssh_key_path=tmp_path / "ssh" / "id_ed25519",
        run_cmd=runner,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert rc == 0

    scp_calls = [argv for argv in recorded if Path(argv[0]).name.lower() == "scp"]
    assert len(scp_calls) == 1

    sources, dst = _parse_scp_args(scp_calls[0])
    assert dst.endswith(":/workspace/")
    expected_names = ["_ecc_secrets.json", "_ecc_job.json", "vast_bootstrap.py"]
    wheel_path = vast_launch.ECC_ROOT / "dist" / "kaggle-upload" / "experiment_monitor-0.1.0-py3-none-any.whl"
    if wheel_path.is_file():
        expected_names.append("experiment_monitor-0.1.0-py3-none-any.whl")
    assert [p.name for p in sources] == expected_names

    # All staged files came from one fresh staging dir inside %TEMP%, which is now deleted
    staging_dirs = {p.parent for p in sources}
    assert len(staging_dirs) == 1
    staging_dir = next(iter(staging_dirs))
    assert staging_dir.parent == temp_root
    assert not staging_dir.exists()
    assert list(temp_root.iterdir()) == []

    # Uploaded remote paths carry final names and valid payloads
    for name in expected_names:
        assert any(k.endswith(f"/workspace/{name}") for k in uploaded)


def test_scp_fails_twice_then_succeeds_with_backoff(tmp_path, monkeypatch, capsys):
    temp_root = tmp_path / "temp"
    temp_root.mkdir()
    monkeypatch.setenv("TEMP", str(temp_root))
    client = FakeVastClient(credit=10.0, offers=[_make_offer(10, dph_total=1.50)])
    events: list[tuple[str, Any]] = []
    clock = FakeClock(events=events)
    runner, recorded, _ = _make_fake_subproc(
        poll_responses=[
            subprocess.CompletedProcess(["ssh"], 0, stdout="__ECC_STATUS__ alive=0 exitcode=0\ndone\n", stderr="")
        ],
        scp_failures=2,
        events=events,
    )
    rc = vast_launch.main(
        _default_run_args(tmp_path),
        client_factory=lambda _nick: client,
        secret_store=FakeSecretStore(),
        ssh_key_path=tmp_path / "ssh" / "id_ed25519",
        run_cmd=runner,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    out = capsys.readouterr().out
    assert rc == 0

    scp_calls = [argv for argv in recorded if Path(argv[0]).name.lower() == "scp"]
    assert len(scp_calls) == 3

    # Verify exact backoff sleeps between the 3 scp attempts: 10s, then 20s
    first_scp_idx = next(i for i, e in enumerate(events) if e[0] == "scp")
    last_scp_idx = max(i for i, e in enumerate(events) if e[0] == "scp")
    scp_sleeps = [val for kind, val in events[first_scp_idx:last_scp_idx + 1] if kind == "sleep"]
    assert scp_sleeps == [10.0, 20.0]

    assert "rc=255" in out
    assert "Connection closed" in out
    assert list(temp_root.iterdir()) == []


def test_scp_fails_five_times_exits_14_destroys_wipes_staging_and_redacts(tmp_path, monkeypatch, capsys):
    temp_root = tmp_path / "temp"
    temp_root.mkdir()
    monkeypatch.setenv("TEMP", str(temp_root))
    client = FakeVastClient(credit=10.0, offers=[_make_offer(10, dph_total=1.50)])
    events: list[tuple[str, Any]] = []
    clock = FakeClock(events=events)
    runner, recorded, _ = _make_fake_subproc(
        poll_responses=[],
        scp_failures=10,
        scp_error_stderr=f"Connection closed leaking {FAKE_WANDB_KEY} and {FAKE_VAST_KEY}",
        events=events,
    )
    log_file = tmp_path / "run.log"
    rc = vast_launch.main(
        _default_run_args(tmp_path, **{"--log-file": str(log_file)}),
        client_factory=lambda _nick: client,
        secret_store=FakeSecretStore(),
        ssh_key_path=tmp_path / "ssh" / "id_ed25519",
        run_cmd=runner,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    captured = capsys.readouterr()
    out = captured.out
    assert rc == 14
    assert "Traceback" not in out
    assert "Traceback" not in captured.err
    assert "UPLOAD_FAILED" in out

    scp_calls = [argv for argv in recorded if Path(argv[0]).name.lower() == "scp"]
    assert len(scp_calls) == 5

    # Exact backoffs across all 5 attempts: 10s, 20s, 30s, 45s (no sleep after 5th)
    first_scp_idx = next(i for i, e in enumerate(events) if e[0] == "scp")
    scp_sleeps = [val for kind, val in events[first_scp_idx:] if kind == "sleep"]
    assert scp_sleeps == [10.0, 20.0, 30.0, 45.0]

    # Instance destroyed and staging dir removed
    assert client.created[0]["contract_id"] in client.destroyed
    assert client.show_instances() == []
    sources, _ = _parse_scp_args(scp_calls[0])
    staging_dir = sources[0].parent
    assert staging_dir.parent == temp_root
    assert not staging_dir.exists()
    assert list(temp_root.iterdir()) == []

    # Secrets never appear in any argv, stdout, stderr, or local log
    all_secrets = [FAKE_VAST_KEY, FAKE_WANDB_KEY, FAKE_GH_TOKEN, FAKE_HF_TOKEN]
    for argv in recorded:
        joined = " ".join(argv)
        for sec in all_secrets:
            assert sec not in joined
    log_text = log_file.read_text(encoding="utf-8")
    for sec in all_secrets:
        assert sec not in out
        assert sec not in captured.err
        assert sec not in log_text
    assert "[REDACTED]" in out
    assert "[REDACTED]" in log_text


def test_warmup_requires_two_consecutive_probes_10s_apart_before_upload(tmp_path, monkeypatch):
    temp_root = tmp_path / "temp"
    temp_root.mkdir()
    monkeypatch.setenv("TEMP", str(temp_root))

    # Case 1: clean warm-up -> exactly 2 `echo ok` probes 10s apart before scp
    client1 = FakeVastClient(credit=10.0, offers=[_make_offer(10, dph_total=1.50)])
    events1: list[tuple[str, Any]] = []
    clock1 = FakeClock(events=events1)
    runner1, _, _ = _make_fake_subproc(
        poll_responses=[
            subprocess.CompletedProcess(["ssh"], 0, stdout="__ECC_STATUS__ alive=0 exitcode=0\n", stderr="")
        ],
        events=events1,
    )
    rc1 = vast_launch.main(
        _default_run_args(tmp_path, **{"--log-file": str(tmp_path / "run1.log")}),
        client_factory=lambda _nick: client1,
        secret_store=FakeSecretStore(),
        ssh_key_path=tmp_path / "ssh" / "id_ed25519",
        run_cmd=runner1,
        clock=clock1,
        sleep_fn=clock1.sleep,
    )
    assert rc1 == 0
    ready_idx1 = next(i for i, e in enumerate(events1) if e[0] == "ssh_ready")
    scp_idx1 = next(i for i, e in enumerate(events1) if e[0] == "scp")
    between1 = events1[ready_idx1 + 1:scp_idx1]
    assert between1 == [("ssh_warmup", 0), ("sleep", 10.0), ("ssh_warmup", 0)]

    # Case 2: probe 1 succeeds, probe 2 fails -> counter resets, requires 2 MORE consecutive successes
    client2 = FakeVastClient(credit=10.0, offers=[_make_offer(10, dph_total=1.50)])
    events2: list[tuple[str, Any]] = []
    clock2 = FakeClock(events=events2)
    runner2, _, _ = _make_fake_subproc(
        poll_responses=[
            subprocess.CompletedProcess(["ssh"], 0, stdout="__ECC_STATUS__ alive=0 exitcode=0\n", stderr="")
        ],
        warmup_outcomes=[0, 255, 0, 0],
        events=events2,
    )
    rc2 = vast_launch.main(
        _default_run_args(tmp_path, **{"--log-file": str(tmp_path / "run2.log")}),
        client_factory=lambda _nick: client2,
        secret_store=FakeSecretStore(),
        ssh_key_path=tmp_path / "ssh" / "id_ed25519",
        run_cmd=runner2,
        clock=clock2,
        sleep_fn=clock2.sleep,
    )
    assert rc2 == 0
    ready_idx2 = next(i for i, e in enumerate(events2) if e[0] == "ssh_ready")
    scp_idx2 = next(i for i, e in enumerate(events2) if e[0] == "scp")
    between2 = events2[ready_idx2 + 1:scp_idx2]
    assert between2 == [
        ("ssh_warmup", 0),
        ("sleep", 10.0),
        ("ssh_warmup", 255),
        ("sleep", 10.0),
        ("ssh_warmup", 0),
        ("sleep", 10.0),
        ("ssh_warmup", 0),
    ]


def test_detached_launch_retries_on_transient_ssh_failure(tmp_path, monkeypatch):
    temp_root = tmp_path / "temp"
    temp_root.mkdir()
    monkeypatch.setenv("TEMP", str(temp_root))
    client = FakeVastClient(credit=10.0, offers=[_make_offer(10, dph_total=1.50)])
    events: list[tuple[str, Any]] = []
    clock = FakeClock(events=events)
    runner, _, _ = _make_fake_subproc(
        poll_responses=[
            subprocess.CompletedProcess(["ssh"], 0, stdout="__ECC_STATUS__ alive=0 exitcode=0\n", stderr="")
        ],
        launch_failures=2,
        events=events,
    )
    rc = vast_launch.main(
        _default_run_args(tmp_path),
        client_factory=lambda _nick: client,
        secret_store=FakeSecretStore(),
        ssh_key_path=tmp_path / "ssh" / "id_ed25519",
        run_cmd=runner,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert rc == 0
    launch_indices = [i for i, e in enumerate(events) if e[0] == "ssh_launch"]
    assert len(launch_indices) == 3
    launch_sleeps = [
        val for kind, val in events[launch_indices[0]:launch_indices[-1] + 1] if kind == "sleep"
    ]
    assert launch_sleeps == [10.0, 20.0]


def test_warmup_failure_exhausted_destroys_instance_without_uploading(tmp_path, monkeypatch):
    temp_root = tmp_path / "temp"
    temp_root.mkdir()
    monkeypatch.setenv("TEMP", str(temp_root))
    client = FakeVastClient(credit=10.0, offers=[_make_offer(10, dph_total=1.50)])
    events: list[tuple[str, Any]] = []
    clock = FakeClock(events=events)
    runner, recorded, _ = _make_fake_subproc(
        poll_responses=[],
        warmup_outcomes=[255] * 10,
        events=events,
    )
    rc = vast_launch.main(
        _default_run_args(tmp_path),
        client_factory=lambda _nick: client,
        secret_store=FakeSecretStore(),
        ssh_key_path=tmp_path / "ssh" / "id_ed25519",
        run_cmd=runner,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert rc == 11
    assert client.created[0]["contract_id"] in client.destroyed
    assert client.show_instances() == []
    assert [argv for argv in recorded if Path(argv[0]).name.lower() == "scp"] == []
    warmup_events = [e for e in events if e[0] == "ssh_warmup"]
    assert len(warmup_events) == 5
    first_wu = next(i for i, e in enumerate(events) if e[0] == "ssh_warmup")
    wu_sleeps = [val for kind, val in events[first_wu:] if kind == "sleep"]
    assert wu_sleeps == [10.0, 20.0, 30.0, 45.0]
    assert list(temp_root.iterdir()) == []


def test_default_run_cmd_strips_vast_api_key_from_child_env(monkeypatch):
    monkeypatch.setenv("VAST_API_KEY", FAKE_VAST_KEY)
    res = vast_launch._default_run_cmd(
        [sys.executable, "-c", "import os; print(os.environ.get('VAST_API_KEY', 'ABSENT'))"]
    )
    assert res.returncode == 0
    assert res.stdout.strip() == "ABSENT"


def test_remote_nonzero_exit_code_propagated_and_ssh_key_reused_if_registered(tmp_path, monkeypatch):
    monkeypatch.setenv("TEMP", str(tmp_path / "temp"))
    (tmp_path / "temp").mkdir()
    key_dir = tmp_path / "ssh"
    key_dir.mkdir()
    pub_str = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIAlreadyRegisteredKey ecc-vast"
    (key_dir / "id_ed25519").write_text("PRIVATE\n", encoding="utf-8")
    (key_dir / "id_ed25519.pub").write_text(pub_str + "\n", encoding="utf-8")

    client = FakeVastClient(
        credit=10.0,
        offers=[_make_offer(10, dph_total=1.50)],
        ssh_keys=[{"id": 1, "public_key": pub_str}],
    )
    clock = FakeClock()
    runner, _, _ = _make_fake_subproc(
        poll_responses=[
            subprocess.CompletedProcess(["ssh"], 0, stdout="__ECC_STATUS__ alive=1 exitcode=\nline1\n", stderr=""),
            subprocess.CompletedProcess(["ssh"], 0, stdout="__ECC_STATUS__ alive=0 exitcode=42\nline2\n", stderr=""),
        ]
    )
    rc = vast_launch.main(
        _default_run_args(tmp_path),
        client_factory=lambda _nick: client,
        secret_store=FakeSecretStore(),
        ssh_key_path=key_dir / "id_ed25519",
        run_cmd=runner,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert rc == 42
    assert client.added_ssh_keys == []  # already registered
    assert client.created[0]["contract_id"] in client.destroyed


# ======================================================================
# 6. Subcommands: status, destroy, cleanup
# ======================================================================


def test_status_destroy_and_cleanup_subcommands(tmp_path, capsys):
    client = FakeVastClient(
        credit=10.0,
        instances=[
            {"id": 101, "label": "ecc-job-a", "actual_status": "running", "gpu_name": "A100 SXM4", "num_gpus": 1, "dph_total": 1.5, "duration": 3600.0},
            {"id": 102, "label": "manual-box", "actual_status": "running", "gpu_name": "H100 SXM", "num_gpus": 1, "dph_total": 2.1, "duration": 1800.0},
        ],
    )
    clock = FakeClock()

    rc_status = vast_launch.main(["status"], client_factory=lambda _nick: client, sleep_fn=clock.sleep)
    out_status = capsys.readouterr().out
    assert rc_status == 0
    assert "101" in out_status and "ecc-job-a" in out_status and "102" in out_status
    assert client.destroyed == []

    # cleanup without --yes refuses and destroys nothing
    rc_no_yes = vast_launch.main(
        ["cleanup", "--label-prefix", "ecc-"],
        client_factory=lambda _nick: client,
        sleep_fn=clock.sleep,
    )
    assert rc_no_yes == 2
    assert client.destroyed == []

    # cleanup with --yes destroys ONLY ecc-* instances
    rc_yes = vast_launch.main(
        ["cleanup", "--label-prefix", "ecc-", "--yes"],
        client_factory=lambda _nick: client,
        sleep_fn=clock.sleep,
    )
    assert rc_yes == 0
    assert client.destroyed == [101]
    assert [i["id"] for i in client.show_instances()] == [102]

    # destroy --id 102 removes remaining instance
    rc_destroy = vast_launch.main(
        ["destroy", "--id", "102"],
        client_factory=lambda _nick: client,
        sleep_fn=clock.sleep,
    )
    assert rc_destroy == 0
    assert 102 in client.destroyed
    assert client.show_instances() == []


# ======================================================================
# 7. vast_bootstrap.py unit tests (temp dirs + monkeypatched paths)
# ======================================================================


def _setup_bootstrap_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, job: dict[str, Any], secrets: dict[str, str]):
    ws = tmp_path / "workspace"
    ws.mkdir(parents=True, exist_ok=True)
    work_dir = ws / "work"
    secrets_path = ws / "_ecc_secrets.json"
    job_path = ws / "_ecc_job.json"
    exitcode_path = ws / "ecc_job.exitcode"
    wheel_path = ws / "experiment_monitor-0.1.0-py3-none-any.whl"
    req_marker = tmp_path / ".ecc_req_sha256"
    wandb_cache = tmp_path / "wandb-cache"

    secrets_path.write_text(json.dumps(secrets), encoding="utf-8")
    job_path.write_text(json.dumps(job), encoding="utf-8")

    monkeypatch.setattr(vast_bootstrap, "WORKSPACE_DIR", ws)
    monkeypatch.setattr(vast_bootstrap, "SECRETS_PATH", secrets_path)
    monkeypatch.setattr(vast_bootstrap, "JOB_PATH", job_path)
    monkeypatch.setattr(vast_bootstrap, "WORK_DIR", work_dir)
    monkeypatch.setattr(vast_bootstrap, "EXITCODE_PATH", exitcode_path)
    monkeypatch.setattr(vast_bootstrap, "MONITOR_WHEEL_PATH", wheel_path)
    monkeypatch.setattr(vast_bootstrap, "REQ_MARKER_PATH", req_marker)
    monkeypatch.setattr(vast_bootstrap, "WANDB_CACHE_DIR", wandb_cache)
    return {
        "ws": ws,
        "work_dir": work_dir,
        "secrets_path": secrets_path,
        "job_path": job_path,
        "exitcode_path": exitcode_path,
        "wheel_path": wheel_path,
    }


def test_bootstrap_unlinks_secrets_writes_exitcode_and_excludes_github_token(tmp_path, monkeypatch, capsys):
    job = {
        "repo": "example-org/example-repo",
        "branch": "exp/test",
        "commit": SAMPLE_COMMIT,
        "project": "demo-proj",
        "entity": "demo-team",
        "run_name": "vast-smoke",
        "account": "vast-1",
        "gpu": "A100 SXM4",
        "cmd": "echo hello",
        "requirements": "requirements.txt",
        "install_requirements": True,
    }
    secrets = {
        "WANDB_API_KEY": FAKE_WANDB_KEY,
        "GITHUB_TOKEN": FAKE_GH_TOKEN,
        "HF_TOKEN": FAKE_HF_TOKEN,
    }
    paths = _setup_bootstrap_env(tmp_path, monkeypatch, job=job, secrets=secrets)
    # Even if GITHUB_TOKEN is pre-set in parent env, child_env must NOT inherit it!
    monkeypatch.setenv("GITHUB_TOKEN", "preexisting_gh_token_should_be_stripped")

    captured: dict[str, Any] = {"stream_calls": [], "git_remote_resets": []}

    def fake_run_stream(cmd, *, cwd=None, env=None, shell=False, redact=None):
        captured["stream_calls"].append({"cmd": cmd, "cwd": cwd, "env": env})
        if isinstance(cmd, list) and cmd[:2] == ["git", "clone"]:
            paths["work_dir"].mkdir(parents=True, exist_ok=True)
            (paths["work_dir"] / ".git").mkdir(exist_ok=True)
            (paths["work_dir"] / "requirements.txt").write_text(
                "torch>=2.3.0\ntorchvision\ntorchaudio==2.3.0\ntorchmetrics>=1.0\ntransformers>=4.40\nnumpy\n",
                encoding="utf-8",
            )
            return 0
        if isinstance(cmd, list) and "pip" in cmd:
            # Verify filtered requirements file excludes torch/torchvision/torchaudio
            if "-r" in cmd:
                req_idx = cmd.index("-r")
                req_content = Path(cmd[req_idx + 1]).read_text(encoding="utf-8")
                captured["pip_req_content"] = req_content
            captured["pip_cmd"] = list(cmd)
            return 0
        if isinstance(cmd, list) and cmd[:2] == ["bash", "-lc"]:
            # Secrets file must ALREADY be unlinked before command executes
            captured["secrets_exists_at_cmd"] = paths["secrets_path"].exists()
            captured["child_env"] = dict(env or {})
            out = f"logged {FAKE_WANDB_KEY} and {FAKE_GH_TOKEN}\n"
            sys.stdout.write(redact(out) if redact else out)
            return 0
        return 0

    def fake_subproc_run(cmd, **kwargs):
        if isinstance(cmd, list) and "set-url" in cmd:
            captured["git_remote_resets"].append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    def fake_check_output(cmd, **kwargs):
        return SAMPLE_COMMIT + "\n"

    monkeypatch.setattr(vast_bootstrap, "_run_stream", fake_run_stream)
    monkeypatch.setattr(vast_bootstrap.subprocess, "run", fake_subproc_run)
    monkeypatch.setattr(vast_bootstrap.subprocess, "check_output", fake_check_output)

    rc = vast_bootstrap.main()
    out = capsys.readouterr().out

    assert rc == 0
    assert not paths["secrets_path"].exists()
    assert captured["secrets_exists_at_cmd"] is False
    assert paths["exitcode_path"].read_text(encoding="utf-8").strip() == "0"

    child_env = captured["child_env"]
    assert "GITHUB_TOKEN" not in child_env
    assert child_env["WANDB_API_KEY"] == FAKE_WANDB_KEY
    assert child_env["HF_TOKEN"] == FAKE_HF_TOKEN
    assert child_env["HUGGING_FACE_HUB_TOKEN"] == FAKE_HF_TOKEN
    assert child_env["ECC_PLATFORM"] == "vast"
    assert child_env["ECC_GIT_SHA"] == SAMPLE_COMMIT
    assert child_env["ECC_RUN_NAME"] == "vast-smoke"
    assert child_env["WANDB_PROJECT"] == "demo-proj"
    assert child_env["WANDB_ENTITY"] == "demo-team"

    # Git remote URL reset to clean HTTPS (no token)
    assert any(cmd[-1] == "https://github.com/example-org/example-repo.git" for cmd in captured["git_remote_resets"])

    # Image PyTorch preserved: torch/torchvision/torchaudio stripped, torchmetrics kept
    assert "torchmetrics>=1.0" in captured["pip_req_content"]
    assert "transformers>=4.40" in captured["pip_req_content"]
    assert "numpy" in captured["pip_req_content"]
    for line in captured["pip_req_content"].splitlines():
        pkg_name = line.strip().lower().split(">=")[0].split("==")[0].split("[")[0]
        assert pkg_name not in {"torch", "torchvision", "torchaudio"}
    assert "wandb" in captured["pip_cmd"]
    assert "accelerate" in captured["pip_cmd"]
    assert "-q" in captured["pip_cmd"]

    # Secrets redacted in output
    assert FAKE_WANDB_KEY not in out
    assert FAKE_GH_TOKEN not in out
    assert "[REDACTED]" in out


def test_bootstrap_writes_exitcode_and_unlinks_secrets_on_command_failure(tmp_path, monkeypatch):
    job = {
        "repo": "example-org/example-repo",
        "branch": "exp/test",
        "commit": SAMPLE_COMMIT,
        "project": "demo-proj",
        "entity": "",
        "run_name": "fail-run",
        "account": "vast-1",
        "gpu": "A100 SXM4",
        "cmd": "exit 7",
        "requirements": "",
        "install_requirements": False,
    }
    paths = _setup_bootstrap_env(tmp_path, monkeypatch, job=job, secrets={"WANDB_API_KEY": FAKE_WANDB_KEY})

    def fake_run_stream(cmd, *, cwd=None, env=None, shell=False, redact=None):
        if isinstance(cmd, list) and cmd[:2] == ["git", "clone"]:
            paths["work_dir"].mkdir(parents=True, exist_ok=True)
            (paths["work_dir"] / ".git").mkdir(exist_ok=True)
            return 0
        if isinstance(cmd, list) and cmd[:2] == ["bash", "-lc"]:
            return 7
        return 0

    monkeypatch.setattr(vast_bootstrap, "_run_stream", fake_run_stream)
    monkeypatch.setattr(vast_bootstrap.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0))
    monkeypatch.setattr(vast_bootstrap.subprocess, "check_output", lambda cmd, **kw: SAMPLE_COMMIT + "\n")

    rc = vast_bootstrap.main()
    assert rc == 7
    assert not paths["secrets_path"].exists()
    assert paths["exitcode_path"].read_text(encoding="utf-8").strip() == "7"


def test_bootstrap_writes_exitcode_even_when_job_spec_missing(tmp_path, monkeypatch):
    paths = _setup_bootstrap_env(tmp_path, monkeypatch, job={}, secrets={"WANDB_API_KEY": FAKE_WANDB_KEY})
    paths["job_path"].unlink()

    rc = vast_bootstrap.main()
    assert rc == 2
    assert not paths["secrets_path"].exists()
    assert paths["exitcode_path"].read_text(encoding="utf-8").strip() == "2"


def test_bootstrap_writes_exitcode_and_redacts_on_unhandled_exception(tmp_path, monkeypatch, capsys):
    job = {
        "repo": "example-org/example-repo",
        "branch": "exp/test",
        "commit": SAMPLE_COMMIT,
        "project": "demo-proj",
        "run_name": "boom-run",
        "account": "vast-1",
        "cmd": "echo hi",
    }
    paths = _setup_bootstrap_env(tmp_path, monkeypatch, job=job, secrets={"WANDB_API_KEY": FAKE_WANDB_KEY})

    def boom(*args, **kwargs):
        raise RuntimeError(f"boom with {FAKE_WANDB_KEY}")

    monkeypatch.setattr(vast_bootstrap, "_run_stream", boom)

    rc = vast_bootstrap.main()
    out = capsys.readouterr().out
    assert rc == 1
    assert not paths["secrets_path"].exists()
    assert paths["exitcode_path"].read_text(encoding="utf-8").strip() == "1"
    assert FAKE_WANDB_KEY not in out
    assert "[REDACTED]" in out


# ======================================================================
# 8. Retry-2 tests: global budget, hard timeouts, fast-boot image, heartbeats
# ======================================================================


def test_global_budget_includes_timed_out_instance_a_and_stops_instance_b_during_warmup(
    tmp_path, monkeypatch, capsys
):
    """AC (a): Instance A times out in loading; B is created; global spend/deadline includes A -> B destroyed & exit 13 in B's warm-up."""
    temp_root = tmp_path / "temp"
    temp_root.mkdir()
    monkeypatch.setenv("TEMP", str(temp_root))

    # Offer 10 ($1.50/h) never leaves loading -> times out at 10 min ($0.25 spent).
    # Offer 20 ($1.50/h) starts, enters warm-up with flaky probes; global max_usd=$0.30 leaves only
    # $0.05 (2 min = 120s) for B. With --min-remaining-minutes 1, B is allowed to start ($0.025 <= $0.05),
    # then B's warm-up retries push global spend (A + B) to $0.30 -> BUDGET_LIMIT, B destroyed, exit 13!
    client = FakeVastClient(
        credit=10.0,
        offers=[
            _make_offer(10, dph_total=1.50),
            _make_offer(20, dph_total=1.50),
        ],
        instance_status_plan={
            10: ["loading"],  # A stays in loading until 10-min start timeout
            20: ["loading", "running"],  # B reaches running after 15s
        },
    )
    clock = FakeClock(start=1000.0)
    # B's warm-up fails repeatedly (10+20+30+45 = 105s + 15s loading = 120s -> hits $0.30 during warmup)
    runner, recorded, _ = _make_fake_subproc(
        poll_responses=[],
        warmup_outcomes=[255, 255, 255, 255, 255],
    )
    rc = vast_launch.main(
        _default_run_args(
            tmp_path,
            **{
                "--max-hours": "0.20",  # 12 min -> $1.50 * 0.20 = $0.30 <= max_usd
                "--max-usd": "0.30",
                "--start-timeout-min": "10",
                "--min-remaining-minutes": "1",
                "--max-offer-tries": "2",
            },
        ),
        client_factory=lambda _nick: client,
        secret_store=FakeSecretStore(),
        ssh_key_path=tmp_path / "ssh" / "id_ed25519",
        run_cmd=runner,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    out = capsys.readouterr().out
    assert rc == 13
    assert "BUDGET_LIMIT" in out
    assert [c["offer_id"] for c in client.created] == [10, 20]
    id_a, id_b = client.created[0]["contract_id"], client.created[1]["contract_id"]
    assert id_a in client.destroyed
    assert id_b in client.destroyed
    assert client.show_instances() == []
    # Stopped before upload (during B's warm-up), and total clock <= 12 min (720s)
    assert [argv for argv in recorded if Path(argv[0]).name.lower() == "scp"] == []
    total_elapsed_s = clock.now - 1000.0
    assert 700.0 <= total_elapsed_s <= 725.0


def test_global_wall_clock_deadline_from_first_create_stops_instance_b_in_warmup(
    tmp_path, monkeypatch, capsys
):
    """AC (a) wall-clock variant: max_usd is generous, but global max_hours from A's creation triggers exit 13 in B's warm-up."""
    temp_root = tmp_path / "temp"
    temp_root.mkdir()
    monkeypatch.setenv("TEMP", str(temp_root))

    client = FakeVastClient(
        credit=10.0,
        offers=[
            _make_offer(10, dph_total=1.00),
            _make_offer(20, dph_total=1.00),
        ],
        instance_status_plan={
            10: ["loading"],  # A burns 5 min (300s)
            20: ["loading", "running"],  # B boots in 15s, then spends >45s in warm-up -> crosses 6 min (360s)
        },
    )
    clock = FakeClock(start=2000.0)
    runner, recorded, _ = _make_fake_subproc(
        poll_responses=[],
        warmup_outcomes=[255, 255, 255, 255, 255],
    )
    rc = vast_launch.main(
        _default_run_args(
            tmp_path,
            **{
                "--max-hours": "0.10",  # 6 min = 360s global deadline
                "--max-usd": "2.00",  # generous USD cap so wall-clock is the binding constraint
                "--start-timeout-min": "5",
                "--min-remaining-minutes": "0.5",
                "--max-offer-tries": "2",
            },
        ),
        client_factory=lambda _nick: client,
        secret_store=FakeSecretStore(),
        ssh_key_path=tmp_path / "ssh" / "id_ed25519",
        run_cmd=runner,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    out = capsys.readouterr().out
    assert rc == 13
    assert "BUDGET_LIMIT" in out
    assert [c["offer_id"] for c in client.created] == [10, 20]
    assert client.created[1]["contract_id"] in client.destroyed
    assert client.show_instances() == []
    assert [argv for argv in recorded if Path(argv[0]).name.lower() == "scp"] == []
    assert (clock.now - 2000.0) <= 365.0


def test_probe_timeout_expired_handled_as_rc_124_and_retried_without_hang(
    tmp_path, monkeypatch, capsys
):
    """AC (b): fake run_cmd raising subprocess.TimeoutExpired for SSH probes is treated as rc=124 and retried cleanly."""
    temp_root = tmp_path / "temp"
    temp_root.mkdir()
    monkeypatch.setenv("TEMP", str(temp_root))

    client = FakeVastClient(credit=10.0, offers=[_make_offer(10, dph_total=1.50)])
    events: list[tuple[str, Any]] = []
    clock = FakeClock(events=events)
    base_runner, recorded, _ = _make_fake_subproc(
        poll_responses=[
            subprocess.CompletedProcess(["ssh"], 0, stdout="__ECC_STATUS__ alive=0 exitcode=0\nok\n", stderr="")
        ],
        events=events,
    )
    ready_timeouts = {"remaining": 1}
    warmup_timeouts = {"remaining": 2}

    def timeout_runner(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        argv_list = [str(x) for x in argv]
        exe = Path(argv_list[0]).name.lower()
        if exe == "ssh":
            remote_cmd = argv_list[-1]
            if "echo __ECC_SSH_OK__" in remote_cmd and ready_timeouts["remaining"] > 0:
                ready_timeouts["remaining"] -= 1
                clock.now += float(kwargs.get("timeout", 45.0))
                raise subprocess.TimeoutExpired(argv_list, float(kwargs.get("timeout", 45.0)))
            if remote_cmd.strip() == "echo ok" and warmup_timeouts["remaining"] > 0:
                warmup_timeouts["remaining"] -= 1
                events.append(("ssh_warmup_timeout", kwargs.get("timeout")))
                clock.now += float(kwargs.get("timeout", 45.0))
                raise subprocess.TimeoutExpired(argv_list, float(kwargs.get("timeout", 45.0)))
        return base_runner(argv, **kwargs)

    rc = vast_launch.main(
        _default_run_args(tmp_path),
        client_factory=lambda _nick: client,
        secret_store=FakeSecretStore(),
        ssh_key_path=tmp_path / "ssh" / "id_ed25519",
        run_cmd=timeout_runner,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "rc=124" in out
    assert client.created[0]["contract_id"] in client.destroyed
    assert client.show_instances() == []
    # Two warm-up timeouts were followed by retry backoffs 10s, 20s and then 2 consecutive OK probes
    assert ("ssh_warmup_timeout", 45.0) in events


def test_default_run_cmd_handles_timeout_expired_as_rc_124(monkeypatch):
    """_default_run_cmd passes timeout= to subprocess.run and converts TimeoutExpired to rc=124."""
    seen_kwargs: list[dict[str, Any]] = []

    def fake_subproc_run(argv, **kwargs):
        seen_kwargs.append(dict(kwargs))
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"], output="partial out", stderr="partial err")

    monkeypatch.setattr(vast_launch.subprocess, "run", fake_subproc_run)
    res = vast_launch._default_run_cmd(["ssh", "root@example"], timeout=45.0)
    assert res.returncode == 124
    assert seen_kwargs[0]["timeout"] == 45.0
    assert "timed out" in res.stderr.lower()


def test_every_subprocess_run_call_has_timeout_kwarg_and_keepalive_options(tmp_path, monkeypatch):
    """AC (c): every recorded subprocess.run call across a full run passes timeout= and scp/ssh have ServerAlive options."""
    temp_root = tmp_path / "temp"
    temp_root.mkdir()
    monkeypatch.setenv("TEMP", str(temp_root))

    client = FakeVastClient(credit=10.0, offers=[_make_offer(10, dph_total=1.50)])
    clock = FakeClock()
    base_runner, _, _ = _make_fake_subproc(
        poll_responses=[
            subprocess.CompletedProcess(["ssh"], 0, stdout="__ECC_STATUS__ alive=0 exitcode=0\nok\n", stderr="")
        ]
    )
    subproc_calls: list[tuple[list[str], dict[str, Any]]] = []

    def spy_subprocess_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        argv_list = [str(x) for x in argv]
        subproc_calls.append((argv_list, dict(kwargs)))
        if Path(argv_list[0]).name.lower() == "gh":
            return subprocess.CompletedProcess(argv_list, 0, stdout=FAKE_GH_TOKEN + "\n", stderr="")
        return base_runner(argv_list, **kwargs)

    monkeypatch.setattr(vast_launch.subprocess, "run", spy_subprocess_run)

    # Omit github-main from FakeSecretStore so `gh auth token` subprocess path is ALSO exercised!
    store = FakeSecretStore(
        {
            ("vast", "vast-1"): FAKE_VAST_KEY,
            ("wandb", "wandb-main"): FAKE_WANDB_KEY,
            ("huggingface", "hf-main"): FAKE_HF_TOKEN,
        }
    )

    rc = vast_launch.main(
        _default_run_args(tmp_path),
        client_factory=lambda _nick: client,
        secret_store=store,
        ssh_key_path=tmp_path / "ssh" / "id_ed25519",
        # Deliberately use default _default_run_cmd so real subprocess.run spy is invoked!
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert rc == 0
    assert len(subproc_calls) >= 7  # gh, ssh-keygen, ssh ready, 2x ssh warmup, scp, ssh launch, ssh poll

    # Every single subprocess.run call MUST include an explicit positive numeric timeout kwarg
    for argv_list, kw in subproc_calls:
        assert "timeout" in kw, f"Missing timeout kwarg on subprocess.run({argv_list})"
        assert isinstance(kw["timeout"], (int, float)) and kw["timeout"] > 0

    # Verify specific per-operation timeouts and ServerAlive options
    by_kind: dict[str, list[tuple[list[str], float]]] = {
        "ssh-keygen": [],
        "scp": [],
        "ssh_probe": [],
        "ssh_launch": [],
        "ssh_poll": [],
    }
    for argv_list, kw in subproc_calls:
        exe = Path(argv_list[0]).name.lower()
        to = float(kw["timeout"])
        if exe == "ssh-keygen":
            by_kind["ssh-keygen"].append((argv_list, to))
        elif exe == "scp":
            by_kind["scp"].append((argv_list, to))
            assert "ServerAliveInterval=15" in argv_list
            assert "ServerAliveCountMax=4" in argv_list
        elif exe == "ssh":
            assert "ServerAliveInterval=15" in argv_list
            assert "ServerAliveCountMax=4" in argv_list
            cmd_str = argv_list[-1]
            if "echo __ECC_SSH_OK__" in cmd_str or cmd_str.strip() == "echo ok":
                by_kind["ssh_probe"].append((argv_list, to))
            elif "nohup" in cmd_str and "/workspace/vast_bootstrap.py" in cmd_str:
                by_kind["ssh_launch"].append((argv_list, to))
            elif "__ECC_STATUS__" in cmd_str:
                by_kind["ssh_poll"].append((argv_list, to))

    assert [t for _, t in by_kind["ssh-keygen"]] == [30.0]
    assert [t for _, t in by_kind["scp"]] == [600.0]
    assert len(by_kind["ssh_probe"]) == 3 and all(t == 45.0 for _, t in by_kind["ssh_probe"])
    assert [t for _, t in by_kind["ssh_launch"]] == [120.0]
    assert [t for _, t in by_kind["ssh_poll"]] == [60.0]


def test_min_remaining_minutes_stops_before_creating_another_instance(tmp_path, monkeypatch, capsys):
    """AC (d): remaining budget below --min-remaining-minutes refuses to create offer 2 and exits 13."""
    temp_root = tmp_path / "temp"
    temp_root.mkdir()
    monkeypatch.setenv("TEMP", str(temp_root))

    # Budget: 0.30h (18 min), $0.50 max_usd. Offer 10 ($1.50/h) times out after 10 min ($0.25 spent).
    # Only 8 min remain (< default --min-remaining-minutes 10) -> MUST NOT create offer 20, exit 13.
    client = FakeVastClient(
        credit=10.0,
        offers=[
            _make_offer(10, dph_total=1.50),
            _make_offer(20, dph_total=1.50),
        ],
        instance_status_plan={
            10: ["loading"],
            20: ["running"],
        },
    )
    clock = FakeClock(start=1000.0)
    runner, _, _ = _make_fake_subproc(poll_responses=[])
    rc = vast_launch.main(
        _default_run_args(
            tmp_path,
            **{
                "--max-hours": "0.30",  # 18 min -> 10 min burned leaves 8 min < 10 min
                "--max-usd": "0.50",
                "--max-offer-tries": "2",
            },
        ),
        client_factory=lambda _nick: client,
        secret_store=FakeSecretStore(),
        ssh_key_path=tmp_path / "ssh" / "id_ed25519",
        run_cmd=runner,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    out = capsys.readouterr().out
    assert rc == 13
    assert "BUDGET_LIMIT" in out
    assert [c["offer_id"] for c in client.created] == [10]
    assert client.created[0]["contract_id"] in client.destroyed
    assert client.show_instances() == []


def test_min_remaining_minutes_usd_constraint_stops_before_creating_another_instance(
    tmp_path, monkeypatch, capsys
):
    """AC (d) USD variant: plenty of wall time left, but remaining USD < cost of --min-remaining-minutes at offer 2's dph."""
    temp_root = tmp_path / "temp"
    temp_root.mkdir()
    monkeypatch.setenv("TEMP", str(temp_root))

    # Offer 10 advertised $1.20/h (passes upfront guard for 0.40h/$0.48) but actual billed dph is $2.00/h.
    # After 10 min in loading, A spent $0.333 -> only $0.147 remains (14 min wall time remains >= 10 min),
    # while offer 20 ($1.20/h) requires $0.20 for 10 min -> refuses offer 20 with exit 13!
    client = FakeVastClient(
        credit=10.0,
        offers=[
            _make_offer(10, dph_total=1.20),
            _make_offer(20, dph_total=1.20),
        ],
        instance_status_plan={10: ["loading"], 20: ["running"]},
    )
    orig_show = client.show_instance

    def show_higher_dph_for_a(id: int):
        inst = orig_show(id)
        if inst is not None and inst.get("offer_id") == 10:
            inst["dph_total"] = 2.00
        return inst

    client.show_instance = show_higher_dph_for_a  # type: ignore[method-assign]
    clock = FakeClock(start=1000.0)
    runner, _, _ = _make_fake_subproc(poll_responses=[])
    rc = vast_launch.main(
        _default_run_args(
            tmp_path,
            **{
                "--max-hours": "0.40",  # 24 min
                "--max-usd": "0.48",
                "--max-offer-tries": "2",
            },
        ),
        client_factory=lambda _nick: client,
        secret_store=FakeSecretStore(),
        ssh_key_path=tmp_path / "ssh" / "id_ed25519",
        run_cmd=runner,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    out = capsys.readouterr().out
    assert rc == 13
    assert "BUDGET_LIMIT" in out
    assert [c["offer_id"] for c in client.created] == [10]
    assert client.show_instances() == []


def test_remote_launch_prefers_venv_python_and_new_cli_defaults(tmp_path, monkeypatch):
    """AC (e) launcher side: default image is vastai/pytorch:@vastai-automatic-tag, start-timeout=10m, launch prefers /venv/main/bin/python."""
    temp_root = tmp_path / "temp"
    temp_root.mkdir()
    monkeypatch.setenv("TEMP", str(temp_root))

    parser = vast_launch.build_parser()
    parsed = parser.parse_args(_default_run_args(tmp_path))
    assert parsed.image == "vastai/pytorch:@vastai-automatic-tag"
    assert parsed.start_timeout_min == 10.0
    assert parsed.min_remaining_minutes == 10.0

    # Verify --image and --start-timeout-min remain overridable
    parsed_custom = parser.parse_args(
        _default_run_args(
            tmp_path,
            **{"--image": "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime", "--start-timeout-min": "7"},
        )
    )
    assert parsed_custom.image == "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime"
    assert parsed_custom.start_timeout_min == 7.0

    client = FakeVastClient(credit=10.0, offers=[_make_offer(10, dph_total=1.50)])
    clock = FakeClock()
    events: list[tuple[str, Any]] = []
    runner, _, _ = _make_fake_subproc(
        poll_responses=[
            subprocess.CompletedProcess(["ssh"], 0, stdout="__ECC_STATUS__ alive=0 exitcode=0\n", stderr="")
        ],
        events=events,
    )
    rc = vast_launch.main(
        _default_run_args(tmp_path),
        client_factory=lambda _nick: client,
        secret_store=FakeSecretStore(),
        ssh_key_path=tmp_path / "ssh" / "id_ed25519",
        run_cmd=runner,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert rc == 0
    assert client.created[0]["image"] == "vastai/pytorch:@vastai-automatic-tag"
    launch_cmds = [val for kind, val in events if kind == "ssh_launch"]
    assert len(launch_cmds) == 1
    cmd_text = str(launch_cmds[0])
    assert "/venv/main/bin/python" in cmd_text
    assert "-x" in cmd_text
    assert "python3" in cmd_text
    assert "nohup" in cmd_text
    assert "/workspace/vast_bootstrap.py" in cmd_text
    assert "\n" not in cmd_text


def test_bootstrap_child_env_path_starts_with_sys_executable_dir_and_keeps_break_system_packages(
    tmp_path, monkeypatch
):
    """AC (e) bootstrap side: child env PATH starts with dirname(sys.executable) and pip keeps --break-system-packages."""
    job = {
        "repo": "example-org/example-repo",
        "branch": "exp/test",
        "commit": SAMPLE_COMMIT,
        "project": "demo-proj",
        "entity": "demo-team",
        "run_name": "venv-path-test",
        "account": "vast-1",
        "gpu": "A100 SXM4",
        "cmd": "python -c 'import torch'",
        "requirements": "requirements.txt",
        "install_requirements": True,
    }
    paths = _setup_bootstrap_env(
        tmp_path, monkeypatch, job=job, secrets={"WANDB_API_KEY": FAKE_WANDB_KEY}
    )
    # Simulate a PATH that does NOT start with dirname(sys.executable)
    monkeypatch.setenv("PATH", f"/usr/local/bin{os.pathsep}/usr/bin")

    captured: dict[str, Any] = {"pip_cmds": []}

    def fake_run_stream(cmd, *, cwd=None, env=None, shell=False, redact=None):
        if isinstance(cmd, list) and cmd[:2] == ["git", "clone"]:
            paths["work_dir"].mkdir(parents=True, exist_ok=True)
            (paths["work_dir"] / ".git").mkdir(exist_ok=True)
            (paths["work_dir"] / "requirements.txt").write_text("numpy\n", encoding="utf-8")
            return 0
        if isinstance(cmd, list) and "pip" in cmd:
            captured["pip_cmds"].append(list(cmd))
            return 0
        if isinstance(cmd, list) and cmd[:2] == ["bash", "-lc"]:
            captured["child_env"] = dict(env or {})
            return 0
        return 0

    monkeypatch.setattr(vast_bootstrap, "_run_stream", fake_run_stream)
    monkeypatch.setattr(vast_bootstrap.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0))
    monkeypatch.setattr(vast_bootstrap.subprocess, "check_output", lambda cmd, **kw: SAMPLE_COMMIT + "\n")

    rc = vast_bootstrap.main()
    assert rc == 0
    expected_dir = os.path.dirname(sys.executable)
    child_path_parts = captured["child_env"]["PATH"].split(os.pathsep)
    assert child_path_parts[0] == expected_dir
    assert "/usr/local/bin" in child_path_parts
    assert len(captured["pip_cmds"]) == 1
    assert captured["pip_cmds"][0][:4] == [sys.executable, "-m", "pip", "install"]
    assert "--break-system-packages" in captured["pip_cmds"][0]


def test_timestamps_and_heartbeats_appear_during_long_waits(tmp_path, monkeypatch, capsys):
    """AC (f): every launcher log line has [vast HH:MM:SS] and heartbeat lines appear at least every 60s in every wait loop."""
    temp_root = tmp_path / "temp"
    temp_root.mkdir()
    monkeypatch.setenv("TEMP", str(temp_root))

    # Loading lasts 135s (9 polls of 15s -> at least 2 heartbeats in loading),
    # Warm-up fails 3 times (10 + 20 + 30 + 10 = 70s -> heartbeat in warmup),
    # Job runs 2 polls of 60s (120s -> heartbeats in job).
    client = FakeVastClient(
        credit=10.0,
        offers=[_make_offer(10, dph_total=1.20)],
        instance_status_plan={10: ["loading"] * 9 + ["running"]},
    )
    clock = FakeClock(start=1000.0)
    alive_resp = subprocess.CompletedProcess(
        ["ssh"], 0, stdout="__ECC_STATUS__ alive=1 exitcode=\n", stderr=""
    )
    done_resp = subprocess.CompletedProcess(
        ["ssh"], 0, stdout="__ECC_STATUS__ alive=0 exitcode=0\n", stderr=""
    )
    runner, _, _ = _make_fake_subproc(
        poll_responses=[alive_resp, alive_resp, done_resp],
        warmup_outcomes=[255, 255, 255, 0, 0],
    )
    rc = vast_launch.main(
        _default_run_args(tmp_path, **{"--max-hours": "1.0", "--max-usd": "2.00"}),
        client_factory=lambda _nick: client,
        secret_store=FakeSecretStore(),
        ssh_key_path=tmp_path / "ssh" / "id_ed25519",
        run_cmd=runner,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    out = capsys.readouterr().out
    assert rc == 0

    lines = [ln for ln in out.splitlines() if ln.strip()]
    assert len(lines) > 0
    ts_re = re.compile(r"^\[vast \d{2}:\d{2}:\d{2}\] ")
    for ln in lines:
        assert ts_re.match(ln), f"Missing [vast HH:MM:SS] prefix on launcher line: {ln!r}"

    hb_re = re.compile(
        r"^\[vast \d{2}:\d{2}:\d{2}\] .*phase=(loading|ssh_wait|warmup|upload|launch|job) "
        r"elapsed=\d+\.\d+m spend≈\$\d+\.\d{2}/\$2\.00"
    )
    hb_lines = [ln for ln in lines if hb_re.match(ln)]
    assert any("phase=loading " in ln for ln in hb_lines), f"No loading heartbeat in: {hb_lines}"
    assert any("phase=warmup " in ln for ln in hb_lines), f"No warmup heartbeat in: {hb_lines}"
    assert any("phase=job " in ln for ln in hb_lines), f"No job heartbeat in: {hb_lines}"
    # Total elapsed is ~325s (~5.4 min) -> at least 4 heartbeats emitted (every 60s)
    assert len(hb_lines) >= 4


def test_install_vast_ca_bundle_fix_honors_env_and_is_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ca_file = tmp_path / "proxy_ca.pem"
    ca_file.write_text("dummy-pem", encoding="utf-8")
    curl_file = tmp_path / "curl_ca.pem"
    curl_file.write_text("dummy-curl", encoding="utf-8")

    class FakeVastSession:
        def __init__(self, server_url: str, *, verify: Any = True, trust_env: bool = True) -> None:
            self.server_url = server_url
            self.verify = verify
            self.trust_env = trust_env

    class FakeModule:
        VastSession = FakeVastSession

    # Missing env vars -> leaves verify=True unchanged
    for var in ("REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "SSL_CERT_FILE"):
        monkeypatch.delenv(var, raising=False)
    assert vast_launch.install_vast_ca_bundle_fix(FakeModule) is True
    assert vast_launch.install_vast_ca_bundle_fix(FakeModule) is True  # idempotent
    assert FakeVastSession("https://console.vast.ai").verify is True

    # REQUESTS_CA_BUNDLE takes priority when file exists
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", str(ca_file))
    monkeypatch.setenv("CURL_CA_BUNDLE", str(curl_file))
    assert FakeVastSession("https://console.vast.ai").verify == str(ca_file)

    # Nonexistent REQUESTS_CA_BUNDLE falls back to existing CURL_CA_BUNDLE
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", str(tmp_path / "missing.pem"))
    assert FakeVastSession("https://console.vast.ai").verify == str(curl_file)

    # Respects trust_env=False and explicit verify overrides
    assert FakeVastSession("https://console.vast.ai", trust_env=False).verify is True
    assert FakeVastSession("https://console.vast.ai", verify="/custom/ca.pem").verify == "/custom/ca.pem"


# ======================================================================
# 8. CUDA driver filtering (--min-cuda) and fail-fast CUDA health guards
# ======================================================================


def test_min_cuda_filters_offers_and_builds_query(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    q = vast_launch.build_offer_query(
        gpus=["RTX_5090"],
        num_gpus=1,
        min_gpu_ram_gb=30.0,
        min_reliability=0.98,
        min_inet_down=500.0,
        disk_gb=80.0,
        min_cuda=13.2,
    )
    assert "cuda_max_good>=13.2" in q

    offers = [
        _make_offer(1, gpu_name="RTX 5090", gpu_ram=32607.0, dph_total=0.496, cuda_max_good=13.0, disk_space=100.0),
        _make_offer(2, gpu_name="RTX 5090", gpu_ram=32607.0, dph_total=0.510, cuda_max_good=None, disk_space=100.0),  # type: ignore[arg-type]
        _make_offer(3, gpu_name="RTX 5090", gpu_ram=32607.0, dph_total=0.602, cuda_max_good=13.3, disk_space=100.0),
        _make_offer(4, gpu_name="RTX 5090", gpu_ram=32607.0, dph_total=0.580, cuda_max_good=13.2, disk_space=100.0),
        _make_offer(5, gpu_name="RTX 5090", gpu_ram=32607.0, dph_total=0.450, cuda_max_good=float("nan"), disk_space=100.0),
        _make_offer(6, gpu_name="RTX 5090", gpu_ram=32607.0, dph_total=0.460, cuda_max_good=True, disk_space=100.0),  # type: ignore[arg-type]
    ]
    ranked = vast_launch.filter_and_rank_offers(
        offers,
        gpus=["RTX_5090"],
        num_gpus=1,
        min_gpu_ram_gb=30.0,
        min_reliability=0.98,
        min_inet_down=500.0,
        disk_gb=80.0,
        min_cuda=13.2,
    )
    assert [o["id"] for o in ranked] == [4, 3]
    # Verify None / 0.0 min_cuda disables filtering without crashing
    assert "cuda_max_good" not in vast_launch.build_offer_query(
        gpus=["RTX_5090"], num_gpus=1, min_gpu_ram_gb=30.0, min_reliability=0.98, min_inet_down=500.0, disk_gb=80.0, min_cuda=None  # type: ignore[arg-type]
    )

    # CLI plan path honors --min-cuda and prints cuda + dl cost without renting
    offers[3]["inet_down_cost"] = 0.0052
    client = FakeVastClient(credit=10.0, offers=offers)
    rc = vast_launch.main(
        [
            "plan",
            "--nickname", "vast-1",
            "--gpus", "RTX_5090",
            "--min-gpu-ram-gb", "30",
            "--min-inet-down", "500",
            "--disk-gb", "80",
            "--min-cuda", "13.2",
            "--max-dph", "0.7",
            "--max-hours", "2.0",
            "--max-usd", "2.0",
            "--log-file", str(tmp_path / "plan.log"),
        ],
        client_factory=lambda _nick: client,
        secret_store=FakeSecretStore(),
        ssh_key_path=tmp_path / "ssh" / "id_ed25519",
    )
    assert rc == 0
    assert client.created == []
    out = capsys.readouterr().out
    assert "id=4" in out
    assert "cuda=13.2" in out
    assert "dl=$0.0052/GB" in out
    assert "cuda_max_good>=13.2" in (client.search_calls[0]["query"] or "")


def test_cuda_probe_failure_destroys_broken_host_and_switches_to_next_offer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    temp_root = tmp_path / "temp"
    temp_root.mkdir()
    monkeypatch.setenv("TEMP", str(temp_root))

    client = FakeVastClient(
        credit=10.0,
        offers=[
            _make_offer(10, gpu_name="RTX 5090", gpu_ram=32607.0, dph_total=0.50, cuda_max_good=13.0),
            _make_offer(11, gpu_name="RTX 5090", gpu_ram=32607.0, dph_total=0.60, cuda_max_good=13.3),
        ],
    )
    events: list[tuple[str, Any]] = []
    clock = FakeClock(events=events)
    runner, recorded, uploaded = _make_fake_subproc(
        poll_responses=[
            subprocess.CompletedProcess(["ssh"], 0, stdout="__ECC_STATUS__ alive=0 exitcode=0\n", stderr="")
        ],
        cuda_probe_outcomes=[1, 0],
        events=events,
    )
    rc = vast_launch.main(
        _default_run_args(
            tmp_path,
            **{
                "--gpus": ["RTX_5090"],
                "--min-gpu-ram-gb": "30",
                "--max-hours": "2.0",
                "--max-usd": "3.0",
                "--max-dph": "1.0",
            },
        ),
        client_factory=lambda _nick: client,
        secret_store=FakeSecretStore(),
        ssh_key_path=tmp_path / "ssh" / "id_ed25519",
        run_cmd=runner,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert rc == 0
    assert [c["offer_id"] for c in client.created] == [10, 11]
    assert client.destroyed == [5000, 5001]
    # Offer 10 failed CUDA probe -> never uploaded secrets before switching to offer 11
    scp_events = [e for e in events if e[0] == "scp"]
    assert len(scp_events) == 1
    assert ("cuda_probe", 1) in events and ("cuda_probe", 0) in events
    # Job payload sent to offer 11 enforces require_cuda=True
    job_bytes = next(v for k, v in uploaded.items() if k.endswith("/_ecc_job.json"))
    job_payload = json.loads(job_bytes.decode("utf-8"))
    assert job_payload["require_cuda"] is True
    assert job_payload["expected_gpus"] == 1
    out = capsys.readouterr().out
    assert "Error 804" in out


def test_cuda_probe_failure_all_offers_exits_11_and_destroys_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    temp_root = tmp_path / "temp"
    temp_root.mkdir()
    monkeypatch.setenv("TEMP", str(temp_root))

    client = FakeVastClient(
        credit=10.0,
        offers=[
            _make_offer(10, dph_total=0.50),
            _make_offer(11, dph_total=0.60),
        ],
    )
    events: list[tuple[str, Any]] = []
    clock = FakeClock(events=events)
    runner, _, uploaded = _make_fake_subproc(
        poll_responses=[],
        cuda_probe_outcomes=[1, 1],
        events=events,
    )
    rc = vast_launch.main(
        _default_run_args(tmp_path, **{"--max-offer-tries": "2", "--max-hours": "2.0", "--max-usd": "3.0"}),
        client_factory=lambda _nick: client,
        secret_store=FakeSecretStore(),
        ssh_key_path=tmp_path / "ssh" / "id_ed25519",
        run_cmd=runner,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert rc == vast_launch.EXIT_NO_OFFER
    assert client.destroyed == [5000, 5001]
    assert uploaded == {}


def test_bootstrap_aborts_immediately_when_require_cuda_and_cuda_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    job = {
        "repo": "example-org/example-repo",
        "branch": "exp/test",
        "commit": SAMPLE_COMMIT,
        "project": "demo-proj",
        "entity": "demo-team",
        "run_name": "vast-cuda-fail",
        "account": "vast-1",
        "gpu": "RTX 5090",
        "require_cuda": True,
        "expected_gpus": 1,
        "cmd": "echo should-never-run",
        "requirements": "requirements.txt",
        "install_requirements": True,
    }
    paths = _setup_bootstrap_env(tmp_path, monkeypatch, job=job, secrets={"WANDB_API_KEY": FAKE_WANDB_KEY})

    class FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return False

        @staticmethod
        def device_count() -> int:
            return 0

    class FakeVersion:
        cuda = "13.0"

    class FakeTorch:
        __version__ = "2.14.1+cu130"
        version = FakeVersion()
        cuda = FakeCuda()

    monkeypatch.setitem(sys.modules, "torch", FakeTorch())
    stream_calls: list[Any] = []
    monkeypatch.setattr(vast_bootstrap, "_run_stream", lambda cmd, **kw: (stream_calls.append(cmd), 0)[1])

    rc = vast_bootstrap.main()
    out = capsys.readouterr().out

    assert rc == vast_bootstrap.EXIT_CUDA_UNAVAILABLE
    assert not paths["secrets_path"].exists()
    assert paths["exitcode_path"].read_text(encoding="utf-8").strip() == str(vast_bootstrap.EXIT_CUDA_UNAVAILABLE)
    # Only nvidia-smi may run; git clone, pip, and bash user cmd must NEVER run
    assert not any(
        isinstance(c, list) and (c[:1] in (["git"], ["bash"]) or "pip" in c) for c in stream_calls
    )
    assert "CUDA required" in out


def test_bootstrap_succeeds_when_require_cuda_and_cuda_healthy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = {
        "repo": "example-org/example-repo",
        "branch": "exp/test",
        "commit": SAMPLE_COMMIT,
        "project": "demo-proj",
        "entity": "demo-team",
        "run_name": "vast-cuda-ok",
        "account": "vast-1",
        "gpu": "RTX 5090",
        "require_cuda": True,
        "expected_gpus": 1,
        "cmd": "echo ok",
        "requirements": "",
        "install_requirements": False,
    }
    paths = _setup_bootstrap_env(tmp_path, monkeypatch, job=job, secrets={"WANDB_API_KEY": FAKE_WANDB_KEY})
    allocs: list[str] = []

    class FakeProps:
        total_memory = 32 * (1024**3)

    class FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def device_count() -> int:
            return 1

        @staticmethod
        def get_device_name(_i: int) -> str:
            return "NVIDIA GeForce RTX 5090"

        @staticmethod
        def get_device_properties(_i: int) -> Any:
            return FakeProps()

        @staticmethod
        def is_bf16_supported() -> bool:
            return True

        @staticmethod
        def synchronize() -> None:
            allocs.append("sync")

    class FakeVersion:
        cuda = "13.2"

    class FakeTorch:
        __version__ = "2.14.1+cu132"
        version = FakeVersion()
        cuda = FakeCuda()

        @staticmethod
        def zeros(*shape: int, device: str = "cpu") -> list[int]:
            allocs.append(device)
            return [0] * shape[0]

    monkeypatch.setitem(sys.modules, "torch", FakeTorch())
    monkeypatch.setattr(vast_bootstrap, "_run_stream", lambda cmd, **kw: 0)
    monkeypatch.setattr(vast_bootstrap.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "", ""))
    monkeypatch.setattr(vast_bootstrap.subprocess, "check_output", lambda cmd, **kw: SAMPLE_COMMIT + "\n")

    rc = vast_bootstrap.main()
    assert rc == 0
    assert allocs == ["cuda", "sync"]
    assert paths["exitcode_path"].read_text(encoding="utf-8").strip() == "0"


def test_cuda_probe_retries_once_on_transient_ssh_and_validates_snippet_ast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ast

    temp_root = tmp_path / "temp"
    temp_root.mkdir()
    monkeypatch.setenv("TEMP", str(temp_root))

    client = FakeVastClient(credit=10.0, offers=[_make_offer(10, num_gpus=2, dph_total=1.00)])
    events: list[tuple[str, Any]] = []
    clock = FakeClock(events=events)
    runner, recorded, uploaded = _make_fake_subproc(
        poll_responses=[
            subprocess.CompletedProcess(["ssh"], 0, stdout="__ECC_STATUS__ alive=0 exitcode=0\n", stderr="")
        ],
        cuda_probe_outcomes=[255, 0],
        events=events,
    )
    rc = vast_launch.main(
        _default_run_args(
            tmp_path,
            **{"--num-gpus": "2", "--max-hours": "2.0", "--max-usd": "3.0", "--max-dph": "1.5"},
        ),
        client_factory=lambda _nick: client,
        secret_store=FakeSecretStore(),
        ssh_key_path=tmp_path / "ssh" / "id_ed25519",
        run_cmd=runner,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert rc == 0
    assert len(client.created) == 1
    assert ("cuda_probe", 255) in events and ("cuda_probe", 0) in events
    assert ("sleep", 5.0) in events
    # Verify remote python one-liner parses cleanly as Python AST and checks cuda:1 for 2 GPUs
    probe_cmd = next(c[-1] for c in recorded if c and Path(c[0]).name.lower() == "ssh" and "__ECC_CUDA_OK__" in c[-1])
    m = re.search(r'-c "([^"]+)"', probe_cmd)
    assert m is not None
    ast.parse(m.group(1))
    assert "range(1, 2)" in m.group(1)
    assert "torch.cuda.synchronize()" in m.group(1)
    job_payload = json.loads(next(v for k, v in uploaded.items() if k.endswith("/_ecc_job.json")).decode("utf-8"))
    assert job_payload["require_cuda"] is True and job_payload["expected_gpus"] == 2


def test_allow_no_cuda_skips_probe_and_disables_bootstrap_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    temp_root = tmp_path / "temp"
    temp_root.mkdir()
    monkeypatch.setenv("TEMP", str(temp_root))

    client = FakeVastClient(credit=10.0, offers=[_make_offer(10, dph_total=0.50)])
    events: list[tuple[str, Any]] = []
    clock = FakeClock(events=events)
    runner, _, uploaded = _make_fake_subproc(
        poll_responses=[
            subprocess.CompletedProcess(["ssh"], 0, stdout="__ECC_STATUS__ alive=0 exitcode=0\n", stderr="")
        ],
        cuda_probe_outcomes=[1],  # would fail if probe ran
        events=events,
    )
    args = _default_run_args(tmp_path, **{"--max-hours": "2.0", "--max-usd": "3.0"}) + ["--allow-no-cuda"]
    rc = vast_launch.main(
        args,
        client_factory=lambda _nick: client,
        secret_store=FakeSecretStore(),
        ssh_key_path=tmp_path / "ssh" / "id_ed25519",
        run_cmd=runner,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert rc == 0
    assert not any(e[0] == "cuda_probe" for e in events)
    job_payload = json.loads(next(v for k, v in uploaded.items() if k.endswith("/_ecc_job.json")).decode("utf-8"))
    assert job_payload["require_cuda"] is False


def test_budget_limit_during_cuda_probe_destroys_instance_and_exits_13(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    temp_root = tmp_path / "temp"
    temp_root.mkdir()
    monkeypatch.setenv("TEMP", str(temp_root))

    client = FakeVastClient(credit=10.0, offers=[_make_offer(10, dph_total=1.00)])
    events: list[tuple[str, Any]] = []
    clock = FakeClock(events=events)
    base_runner, _, _ = _make_fake_subproc(
        poll_responses=[],
        cuda_probe_outcomes=[255, 0],
        events=events,
    )

    def slow_probe_runner(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if argv and Path(argv[0]).name.lower() == "ssh" and "__ECC_CUDA_OK__" in argv[-1]:
            clock.now += 7200.0  # exhaust --max-hours 1.0 during CUDA probe
        return base_runner(argv, **kwargs)

    rc = vast_launch.main(
        _default_run_args(tmp_path, **{"--max-hours": "1.0", "--max-usd": "2.0"}),
        client_factory=lambda _nick: client,
        secret_store=FakeSecretStore(),
        ssh_key_path=tmp_path / "ssh" / "id_ed25519",
        run_cmd=slow_probe_runner,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert rc == vast_launch.EXIT_LIMIT_HIT
    assert client.destroyed == [5000]
    assert client.show_instances() == []


def test_bootstrap_aborts_with_16_when_cuda_alloc_raises_or_too_few_gpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FakeProps:
        total_memory = 32 * (1024**3)

    class FakeVersion:
        cuda = "13.2"

    class FakeCudaRaising:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def device_count() -> int:
            return 2

        @staticmethod
        def get_device_name(_i: int) -> str:
            return "NVIDIA GeForce RTX 5090"

        @staticmethod
        def get_device_properties(_i: int) -> Any:
            return FakeProps()

        @staticmethod
        def is_bf16_supported() -> bool:
            return True

        @staticmethod
        def synchronize() -> None:
            pass

    class FakeTorchRaising:
        __version__ = "2.14.1+cu132"
        version = FakeVersion()
        cuda = FakeCudaRaising()

        @staticmethod
        def zeros(*_shape: int, device: str = "cpu") -> Any:
            raise RuntimeError(f"CUDA error: no kernel image available on {device}")

    job = {
        "repo": "example-org/example-repo",
        "branch": "exp/test",
        "commit": SAMPLE_COMMIT,
        "project": "demo-proj",
        "entity": "demo-team",
        "run_name": "vast-cuda-kernel-fail",
        "account": "vast-1",
        "gpu": "RTX 5090",
        "require_cuda": True,
        "expected_gpus": 2,
        "cmd": "echo should-never-run",
        "requirements": "",
        "install_requirements": False,
    }
    paths = _setup_bootstrap_env(tmp_path / "case1", monkeypatch, job=job, secrets={"WANDB_API_KEY": FAKE_WANDB_KEY})
    monkeypatch.setitem(sys.modules, "torch", FakeTorchRaising())
    monkeypatch.setattr(vast_bootstrap, "_run_stream", lambda cmd, **kw: 0)
    assert vast_bootstrap.main() == vast_bootstrap.EXIT_CUDA_UNAVAILABLE
    assert paths["exitcode_path"].read_text(encoding="utf-8").strip() == str(vast_bootstrap.EXIT_CUDA_UNAVAILABLE)

    # Also abort when device_count() < expected_gpus
    class FakeCudaOneGpu(FakeCudaRaising):
        @staticmethod
        def device_count() -> int:
            return 1

    class FakeTorchOneGpu(FakeTorchRaising):
        cuda = FakeCudaOneGpu()

    paths2 = _setup_bootstrap_env(tmp_path / "case2", monkeypatch, job=job, secrets={"WANDB_API_KEY": FAKE_WANDB_KEY})
    monkeypatch.setitem(sys.modules, "torch", FakeTorchOneGpu())
    assert vast_bootstrap.main() == vast_bootstrap.EXIT_CUDA_UNAVAILABLE
    assert paths2["exitcode_path"].read_text(encoding="utf-8").strip() == str(vast_bootstrap.EXIT_CUDA_UNAVAILABLE)


