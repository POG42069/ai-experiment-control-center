"""Vast.ai GPU launcher for ECC: cost-guarded offer selection, SSH execution, guaranteed destroy.

Subcommands:
    plan     Search offers, verify budget & credit, print chosen offer + max cost. Rents nothing.
    run      Budget-guard -> rent cheapest matching GPU -> upload secrets & job -> run detached ->
             poll logs/status with live cost/time guard -> ALWAYS destroy instance in `finally`.
    status   List active instances on this Vast.ai account (read-only).
    destroy  Destroy a single instance by ID and verify it is gone.
    cleanup  Destroy instances matching a label prefix (requires --yes).

Cost safety:
- Vast.ai bills storage even when stopped; ONLY `destroy_instance` stops all charges.
- This script NEVER calls `stop_instance`; it ALWAYS calls `destroy_instance` in `finally`.
- Secrets are read from ECC SecretStore (Windows Credential Manager), uploaded via a temp JSON
  file that is immediately deleted, and never passed in CLI args, onstart, env, or logs.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path
from typing import Any, Callable, Sequence

ECC_ROOT = Path(__file__).resolve().parents[1]
if str(ECC_ROOT) not in sys.path:
    sys.path.insert(0, str(ECC_ROOT))

from ecc.secrets import SecretStore  # noqa: E402

EXIT_OK = 0
EXIT_BUDGET_REFUSED = 10
EXIT_NO_OFFER = 11
EXIT_JOB_LOST = 12
EXIT_LIMIT_HIT = 13
EXIT_UPLOAD_FAILED = 14
EXIT_FATAL = 15
EXIT_INTERRUPTED = 130

DEFAULT_GPUS = ["A100_SXM4", "A100_PCIE", "H100_SXM", "H100_PCIE"]
DEFAULT_IMAGE = "vastai/pytorch:@vastai-automatic-tag"
DEFAULT_ONSTART_CMD = "mkdir -p /workspace/work /tmp/wandb-cache"
DEFAULT_START_TIMEOUT_MIN = 10.0
DEFAULT_MIN_REMAINING_MINUTES = 10.0
START_POLL_INTERVAL_S = 15.0
JOB_POLL_INTERVAL_S = 60.0
HEARTBEAT_INTERVAL_S = 60.0
SSH_UNREACHABLE_TIMEOUT_S = 600.0
DESTROY_RETRIES = 3
DESTROY_RETRY_DELAY_S = 5.0
REMOTE_RETRY_MAX_ATTEMPTS = 5
REMOTE_RETRY_BACKOFF_S: tuple[float, ...] = (10.0, 20.0, 30.0, 45.0)
SSH_WARMUP_PROBES = 2
SSH_WARMUP_INTERVAL_S = 10.0
SSH_SERVER_ALIVE_INTERVAL = 15
SSH_SERVER_ALIVE_COUNT_MAX = 4
EXIT_SUBPROC_TIMEOUT = 124
TIMEOUT_SSH_KEYGEN_S = 30.0
TIMEOUT_GH_AUTH_S = 30.0
TIMEOUT_SSH_PROBE_S = 45.0
TIMEOUT_CUDA_PROBE_S = 90.0
TIMEOUT_SSH_LAUNCH_S = 120.0
TIMEOUT_SSH_POLL_S = 60.0
TIMEOUT_SCP_UPLOAD_S = 600.0
TIMEOUT_CLEANUP_S = 60.0
_EPS = 1e-9


class UploadFailedError(RuntimeError):
    """Raised when batched SCP upload fails after all retry attempts."""


class BudgetLimitError(RuntimeError):
    """Raised when global wall-clock, global spend, or min-remaining budget is breached."""


_TS_PREFIX_RE = re.compile(r"^\[vast \d{2}:\d{2}:\d{2}\]\s?")


def _format_log_line(msg: str) -> str:
    ts = time.strftime("%H:%M:%S")
    lines = str(msg).splitlines()
    if not lines:
        return f"[vast {ts}] "
    formatted: list[str] = []
    for ln in lines:
        if _TS_PREFIX_RE.match(ln):
            formatted.append(ln)
        else:
            cleaned = ln[7:] if ln.startswith("[vast] ") else ln
            formatted.append(f"[vast {ts}] {cleaned}")
    return "\n".join(formatted)


def _safe_print(text: str) -> None:
    try:
        print(text, flush=True)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "ascii"
        print(text.encode(enc, errors="replace").decode(enc, errors="replace"), flush=True)


def _default_emit(msg: str) -> None:
    _safe_print(_format_log_line(msg))


class _TrackedInstance:
    __slots__ = ("instance_id", "dph", "created_at", "destroyed_at")

    def __init__(self, instance_id: int, dph: float, created_at: float) -> None:
        self.instance_id = int(instance_id)
        self.dph = max(0.0, float(dph))
        self.created_at = float(created_at)
        self.destroyed_at: float | None = None


class RunBudget:
    """Global wall-clock and cumulative spend guard across all instances and phases of a run."""

    def __init__(
        self,
        *,
        max_hours: float,
        max_usd: float,
        min_remaining_minutes: float = DEFAULT_MIN_REMAINING_MINUTES,
        clock: Callable[[], float] = time.monotonic,
        heartbeat_interval_s: float = HEARTBEAT_INTERVAL_S,
    ) -> None:
        self.max_hours = float(max_hours)
        self.max_usd = float(max_usd)
        self.min_remaining_minutes = float(min_remaining_minutes)
        self.clock = clock
        self.heartbeat_interval_s = float(heartbeat_interval_s)
        self.first_create_ts: float | None = None
        self._instances: list[_TrackedInstance] = []
        self._last_heartbeat_ts: float | None = None

    @property
    def instances_created(self) -> int:
        return len(self._instances)

    def mark_first_create(self, ts: float | None = None) -> float:
        now = self.clock() if ts is None else float(ts)
        if self.first_create_ts is None:
            self.first_create_ts = now
            self._last_heartbeat_ts = now
        return now

    def record_instance_created(
        self, instance_id: int, *, dph: float, created_at: float | None = None
    ) -> None:
        ts = self.mark_first_create(created_at)
        self._instances.append(_TrackedInstance(instance_id, dph, ts))

    def update_instance_dph(self, instance_id: int, dph: float) -> None:
        if dph <= 0:
            return
        for inst in reversed(self._instances):
            if inst.instance_id == int(instance_id):
                inst.dph = max(inst.dph, float(dph))
                return

    def record_instance_destroyed(
        self, instance_id: int, *, destroyed_at: float | None = None
    ) -> None:
        ts = self.clock() if destroyed_at is None else float(destroyed_at)
        for inst in reversed(self._instances):
            if inst.instance_id == int(instance_id) and inst.destroyed_at is None:
                inst.destroyed_at = max(inst.created_at, ts)
                return

    def elapsed_seconds(self, now: float | None = None) -> float:
        if self.first_create_ts is None:
            return 0.0
        cur = self.clock() if now is None else float(now)
        return max(0.0, cur - self.first_create_ts)

    def elapsed_hours(self, now: float | None = None) -> float:
        return self.elapsed_seconds(now) / 3600.0

    def remaining_seconds(self, now: float | None = None) -> float:
        return max(0.0, self.max_hours * 3600.0 - self.elapsed_seconds(now))

    def remaining_hours(self, now: float | None = None) -> float:
        return self.remaining_seconds(now) / 3600.0

    def total_spend(self, now: float | None = None) -> float:
        cur = self.clock() if now is None else float(now)
        total = 0.0
        for inst in self._instances:
            end_ts = inst.destroyed_at if inst.destroyed_at is not None else cur
            dur_h = max(0.0, (end_ts - inst.created_at) / 3600.0)
            total += inst.dph * dur_h
        return total

    def remaining_usd(self, now: float | None = None) -> float:
        return max(0.0, self.max_usd - self.total_spend(now))

    def seconds_until_breach(self, now: float | None = None) -> float:
        cur = self.clock() if now is None else float(now)
        rem_wall_s = self.remaining_seconds(cur)
        spend = self.total_spend(cur)
        if spend >= self.max_usd - _EPS:
            return 0.0
        active_dph = sum(inst.dph for inst in self._instances if inst.destroyed_at is None)
        if active_dph > 0.0:
            rem_spend_s = ((self.max_usd - spend) / active_dph) * 3600.0
            return max(0.0, min(rem_wall_s, rem_spend_s))
        return rem_wall_s

    def check_or_raise(self, phase: str) -> None:
        now = self.clock()
        elapsed_h = self.elapsed_hours(now)
        elapsed_m = elapsed_h * 60.0
        spend = self.total_spend(now)
        if self.first_create_ts is not None and elapsed_h >= self.max_hours - _EPS:
            raise BudgetLimitError(
                f"COST/TIME LIMIT HIT: wall-clock limit reached in phase={phase} "
                f"(elapsed={elapsed_h:.3f}h/{self.max_hours:g}h [{elapsed_m:.1f}m], "
                f"spend≈${spend:.3f}/${self.max_usd:.2f}, instances={len(self._instances)})"
            )
        if spend >= self.max_usd - _EPS:
            raise BudgetLimitError(
                f"COST/TIME LIMIT HIT: spend limit reached in phase={phase} "
                f"(spend≈${spend:.3f}/${self.max_usd:.2f}, "
                f"elapsed={elapsed_h:.3f}h/{self.max_hours:g}h [{elapsed_m:.1f}m], "
                f"instances={len(self._instances)})"
            )

    def check_min_remaining_for_offer(self, offer_dph: float, offer_id: int) -> None:
        """Before trying another offer after at least one instance was created, require
        remaining budget >= cost of min_remaining_minutes at offer_dph (and >= min_remaining_minutes wall time)."""
        self.check_or_raise("create_instance")
        if self.instances_created == 0:
            return
        min_min = max(0.0, self.min_remaining_minutes)
        if min_min <= 0.0:
            return
        now = self.clock()
        min_h = min_min / 60.0
        min_cost = float(offer_dph) * min_h
        rem_h = self.remaining_hours(now)
        rem_m = rem_h * 60.0
        rem_usd = self.remaining_usd(now)
        elapsed_m = self.elapsed_seconds(now) / 60.0
        spend = self.total_spend(now)
        if rem_usd + _EPS < min_cost or rem_h + _EPS < min_h:
            raise BudgetLimitError(
                f"COST/TIME LIMIT HIT: insufficient remaining budget before trying offer {offer_id} "
                f"(${offer_dph:.3f}/h) — need >= {min_min:g}m (${min_cost:.3f}), "
                f"have {rem_m:.1f}m / ${rem_usd:.3f} remaining "
                f"(elapsed={elapsed_m:.1f}m, spend≈${spend:.3f}/${self.max_usd:.2f})"
            )

    def maybe_emit_heartbeat(
        self, phase: str, emit: Callable[[str], None], *, force: bool = False
    ) -> bool:
        now = self.clock()
        if not force and self._last_heartbeat_ts is not None:
            if (now - self._last_heartbeat_ts) < self.heartbeat_interval_s - _EPS:
                return False
        self._last_heartbeat_ts = now
        elapsed_m = self.elapsed_seconds(now) / 60.0
        spend = self.total_spend(now)
        emit(f"heartbeat phase={phase} elapsed={elapsed_m:.1f}m spend≈${spend:.2f}/${self.max_usd:.2f}")
        return True

    def clamp_timeout(self, base_timeout_s: float) -> float:
        if self.first_create_ts is None:
            return float(base_timeout_s)
        rem = self.seconds_until_breach()
        return max(1.0, min(float(base_timeout_s), rem))

REDACTED = "[REDACTED]"
_COMMIT_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_STATUS_LINE_RE = re.compile(r"^__ECC_STATUS__\s+alive=([01])\s+exitcode=(.*)$")
_TERMINAL_FAIL_STATES = frozenset({"exited", "stopped", "offline", "error", "destroyed"})
_INLINE_REDACT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(https?://x-access-token:)[^@\s/]+(@)", re.IGNORECASE), rf"\1{REDACTED}\2"),
    (re.compile(r"\bhf_[A-Za-z0-9]{8,}\b"), REDACTED),
    (re.compile(r"\b(?:ghp|gho)_[A-Za-z0-9]{16,}\b"), REDACTED),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{16,}\b"), REDACTED),
    (re.compile(r"\bwandb_v\d+_[A-Za-z0-9_-]{16,}\b"), REDACTED),
)


def _normalize_gpu_name(name: str) -> str:
    return re.sub(r"[\s_]+", " ", str(name).strip()).upper()


def _slugify_label(run_name: str) -> str:
    slug = re.sub(r"[^a-z0-9-]+", "-", run_name.lower()).strip("-")
    if len(slug) > 40:
        slug = slug[:40].rstrip("-")
    return f"ecc-{slug or 'job'}"


def _resolve_default_entity(ecc_root: Path = ECC_ROOT) -> str:
    cfg_path = ecc_root / "ecc_config.toml"
    if not cfg_path.is_file():
        return ""
    try:
        with cfg_path.open("rb") as fh:
            data = tomllib.load(fh)
        return str(data.get("wandb", {}).get("entity") or "").strip()
    except Exception:  # noqa: BLE001
        return ""


def _localappdata_root() -> Path:
    env_dir = os.environ.get("LOCALAPPDATA")
    if env_dir:
        return Path(env_dir) / "ai-ecc" / "vast"
    return Path.home() / ".ai-ecc" / "vast"


def _default_ssh_key_path() -> Path:
    return _localappdata_root() / "ssh" / "id_ed25519"


def _default_log_file_path(label: str) -> Path:
    ts = time.strftime("%Y%m%d_%H%M%S")
    safe_label = re.sub(r"[^a-zA-Z0-9._-]+", "-", label).strip("-") or "ecc-vast"
    return _localappdata_root() / "logs" / f"{ts}_{safe_label}.log"


def _parse_json_maybe(val: Any) -> Any:
    if isinstance(val, str):
        stripped = val.strip()
        if not stripped:
            return None
        return json.loads(stripped)
    return val


def _make_redactor(secret_values: Sequence[str]) -> Callable[[str], str]:
    vals = sorted(
        {v for v in secret_values if isinstance(v, str) and len(v) >= 6},
        key=len,
        reverse=True,
    )

    def redact(text: str) -> str:
        out = text
        for v in vals:
            if v in out:
                out = out.replace(v, REDACTED)
        for pattern, repl in _INLINE_REDACT_PATTERNS:
            out = pattern.sub(repl, out)
        return out

    return redact


def _temp_root() -> Path:
    env_tmp = os.environ.get("TEMP") or os.environ.get("TMP")
    if env_tmp:
        return Path(env_tmp)
    return Path(tempfile.gettempdir())


def _rmtree_silent(path: Path | None) -> None:
    if path is None:
        return
    try:
        if path.exists():
            for child in path.rglob("*"):
                try:
                    os.chmod(child, 0o700)
                except OSError:
                    pass
        shutil.rmtree(path, ignore_errors=True)
    except OSError:
        pass


def _coerce_subproc_text(val: Any) -> str:
    if isinstance(val, str):
        return val
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    return ""


def _default_run_cmd(
    argv: list[str],
    *,
    timeout: float = TIMEOUT_CLEANUP_S,
    **kwargs: Any,
) -> subprocess.CompletedProcess[str]:
    # Never hand the in-process Vast API key to child processes (ssh/scp/ssh-keygen).
    if "env" not in kwargs:
        kwargs["env"] = {k: v for k, v in os.environ.items() if k != "VAST_API_KEY"}
    try:
        return subprocess.run(
            argv,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=timeout,
            **kwargs,
        )
    except subprocess.TimeoutExpired as exc:
        stdout = _coerce_subproc_text(exc.stdout)
        stderr_raw = _coerce_subproc_text(exc.stderr)
        to_val = exc.timeout if exc.timeout is not None else timeout
        msg = f"Command timed out after {to_val:g}s"
        stderr = f"{stderr_raw.rstrip()}\n{msg}" if stderr_raw.strip() else msg
        return subprocess.CompletedProcess(
            argv, EXIT_SUBPROC_TIMEOUT, stdout=stdout, stderr=stderr
        )


def _exec_cmd(
    run_cmd: Callable[..., subprocess.CompletedProcess[str]],
    argv: list[str],
    *,
    timeout: float,
    op_name: str,
    emit: Callable[[str], None] | None = None,
    redact: Callable[[str], str] | None = None,
    budget: RunBudget | None = None,
    phase: str | None = None,
) -> subprocess.CompletedProcess[str]:
    eff_timeout = budget.clamp_timeout(timeout) if budget is not None else float(timeout)
    try:
        res = run_cmd(argv, timeout=eff_timeout)
    except subprocess.TimeoutExpired as exc:
        stdout = _coerce_subproc_text(exc.stdout)
        stderr_raw = _coerce_subproc_text(exc.stderr)
        to_val = exc.timeout if exc.timeout is not None else eff_timeout
        msg = f"Command timed out after {to_val:g}s"
        stderr = f"{stderr_raw.rstrip()}\n{msg}" if stderr_raw.strip() else msg
        res = subprocess.CompletedProcess(
            argv, EXIT_SUBPROC_TIMEOUT, stdout=stdout, stderr=stderr
        )
        if emit is not None:
            tail = _short_output_tail(res, redact=redact)
            emit(
                f"WARNING: {op_name} timed out after {to_val:g}s "
                f"(rc={EXIT_SUBPROC_TIMEOUT}): {tail}"
            )
    else:
        if res.returncode == EXIT_SUBPROC_TIMEOUT and emit is not None:
            tail = _short_output_tail(res, redact=redact)
            emit(f"WARNING: {op_name} timed out (rc={EXIT_SUBPROC_TIMEOUT}): {tail}")
    if budget is not None and phase is not None and emit is not None:
        budget.maybe_emit_heartbeat(phase, emit)
    return res


def _budget_sleep(
    seconds: float,
    *,
    phase: str,
    budget: RunBudget | None,
    sleep_fn: Callable[[float], None],
    emit: Callable[[str], None],
) -> None:
    if budget is not None:
        budget.check_or_raise(phase)
        budget.maybe_emit_heartbeat(phase, emit)
    if seconds <= 0:
        return
    sleep_s = float(seconds)
    if budget is not None:
        rem_s = budget.seconds_until_breach()
        if rem_s <= _EPS:
            budget.check_or_raise(phase)
        sleep_s = min(sleep_s, rem_s)
    if sleep_s > 0:
        sleep_fn(sleep_s)
    if budget is not None:
        budget.maybe_emit_heartbeat(phase, emit)
        budget.check_or_raise(phase)


def _resolve_env_ca_bundle() -> str | None:
    """Return the first existing CA bundle path configured via standard env vars."""
    for var in ("REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "SSL_CERT_FILE"):
        val = (os.environ.get(var) or "").strip()
        if val and os.path.exists(val):
            return val
    return None


def install_vast_ca_bundle_fix(client_module: Any | None = None) -> bool:
    """Make ``vastai``'s ``VastSession`` honor ``REQUESTS_CA_BUNDLE`` / ``CURL_CA_BUNDLE`` / ``SSL_CERT_FILE``.

    ``vastai.api.client.VastClient._request`` calls ``session.send(prep)`` directly without
    ``session.merge_environment_settings()``, so ``requests`` picks up ``https_proxy`` from the
    environment while ignoring custom CA bundles (causing ``SSLCertVerificationError`` behind
    local IDE/credential proxies or corporate proxies). Idempotent and no-op when unset.
    """
    if client_module is None:
        try:
            from vastai.api import client as client_module  # noqa: PLC0415
        except ImportError:
            return False

    session_cls = getattr(client_module, "VastSession", None)
    if session_cls is None:
        return False
    orig_init = session_cls.__init__
    if getattr(orig_init, "_ecc_ca_bundle_patched", False):
        return True

    def _patched_init(self: Any, *args: Any, **kwargs: Any) -> None:
        orig_init(self, *args, **kwargs)
        if getattr(self, "trust_env", True) and getattr(self, "verify", True) is True:
            ca_bundle = _resolve_env_ca_bundle()
            if ca_bundle:
                self.verify = ca_bundle

    _patched_init._ecc_ca_bundle_patched = True  # type: ignore[attr-defined]
    session_cls.__init__ = _patched_init
    return True


def _create_real_client(nickname: str, secret_store: Any, secret_bag: list[str]) -> Any:
    api_key = secret_store.get("vast", nickname)
    if not api_key:
        raise RuntimeError(
            f"Missing Vast API key for vast:{nickname} in ECC SecretStore "
            "(run tools\\save_vast_key.py first)."
        )
    secret_bag.append(api_key)
    os.environ["VAST_API_KEY"] = api_key
    install_vast_ca_bundle_fix()
    from vastai import VastAI  # noqa: PLC0415

    return VastAI(raw=True, quiet=True)


def read_available_credit(client: Any) -> tuple[float, float, float]:
    """Return ``(credit, balance, available_credit)`` from ``client.show_user()``."""
    raw = _parse_json_maybe(client.show_user())
    if not isinstance(raw, dict):
        raise RuntimeError(f"Unexpected show_user response type: {type(raw).__name__}")
    credit = float(raw.get("credit") or 0.0)
    balance = float(raw.get("balance") or 0.0)
    return credit, balance, credit + balance


def build_offer_query(
    *,
    gpus: Sequence[str],
    num_gpus: int,
    min_gpu_ram_gb: float,
    min_reliability: float,
    min_inet_down: float,
    disk_gb: float,
    min_cuda: float = 0.0,
) -> str:
    cleaned = [g.strip() for g in gpus if g.strip()]
    parts: list[str] = []
    if len(cleaned) == 1:
        parts.append(f"gpu_name={cleaned[0]}")
    elif len(cleaned) > 1:
        parts.append(f"gpu_name in [{','.join(cleaned)}]")
    parts.extend(
        [
            f"num_gpus={int(num_gpus)}",
            f"gpu_ram>={min_gpu_ram_gb:g}",
            f"reliability>={min_reliability:g}",
            f"inet_down>={min_inet_down:g}",
            f"disk_space>={disk_gb:g}",
            "rentable=true",
            "verified=true",
        ]
    )
    min_cuda_f = float(min_cuda or 0.0)
    if min_cuda_f > 0.0:
        parts.append(f"cuda_max_good>={min_cuda_f:g}")
    return " ".join(parts)


def filter_and_rank_offers(
    offers: Sequence[dict[str, Any]],
    *,
    gpus: Sequence[str],
    num_gpus: int,
    min_gpu_ram_gb: float,
    min_reliability: float,
    min_inet_down: float,
    disk_gb: float,
    min_cuda: float = 0.0,
) -> list[dict[str, Any]]:
    """Client-side filter & sort offers by ascending ``dph_total``."""
    allowed_gpus = {_normalize_gpu_name(g) for g in gpus if g.strip()}
    min_cuda_f = float(min_cuda or 0.0)
    matched: list[dict[str, Any]] = []
    for offer in offers:
        if not isinstance(offer, dict):
            continue
        if allowed_gpus and _normalize_gpu_name(offer.get("gpu_name") or "") not in allowed_gpus:
            continue
        if int(offer.get("num_gpus") or 0) != int(num_gpus):
            continue
        gpu_ram_mb = float(offer.get("gpu_ram") or 0.0)
        if gpu_ram_mb < float(min_gpu_ram_gb) * 1000.0 - _EPS:
            continue
        rel_val = offer.get("reliability")
        if rel_val is None:
            rel_val = offer.get("reliability2")
        if float(rel_val or 0.0) < float(min_reliability) - _EPS:
            continue
        if float(offer.get("inet_down") or 0.0) < float(min_inet_down) - _EPS:
            continue
        if float(offer.get("disk_space") or 0.0) < float(disk_gb) - _EPS:
            continue
        if min_cuda_f > 0.0:
            cuda_raw = offer.get("cuda_max_good")
            if cuda_raw is None or isinstance(cuda_raw, bool):
                continue
            try:
                if not (float(cuda_raw) >= min_cuda_f - _EPS):
                    continue
            except (TypeError, ValueError):
                continue
        if "rentable" in offer and not bool(offer["rentable"]):
            continue
        if "verified" in offer:
            if not bool(offer["verified"]):
                continue
        elif "verification" in offer and str(offer["verification"]).strip().lower() != "verified":
            continue
        dph = offer.get("dph_total")
        if dph is None or float(dph) <= 0.0:
            continue
        matched.append(dict(offer))

    matched.sort(
        key=lambda o: (
            float(o["dph_total"]),
            -float(o.get("reliability") or o.get("reliability2") or 0.0),
            int(o.get("id") or 0),
        )
    )
    return matched


def evaluate_budget_guard(
    *,
    available_credit: float,
    reserve_usd: float,
    max_usd: float,
    max_hours: float,
    max_dph: float,
    ranked_offers: Sequence[dict[str, Any]],
    min_remaining_minutes: float = DEFAULT_MIN_REMAINING_MINUTES,
) -> tuple[bool, int, str, list[dict[str, Any]]]:
    """Enforce hard budget caps before renting anything.

    Returns ``(allowed, exit_code, reason, eligible_offers)``.
    """
    if max_hours <= 0 or max_usd <= 0 or max_dph <= 0 or reserve_usd < 0 or min_remaining_minutes < 0:
        return (
            False,
            EXIT_BUDGET_REFUSED,
            f"Budget refused: invalid limits (max_hours={max_hours}, max_usd={max_usd}, "
            f"max_dph={max_dph}, reserve_usd={reserve_usd}, "
            f"min_remaining_minutes={min_remaining_minutes}).",
            [],
        )

    spendable = available_credit - reserve_usd
    if max_usd > spendable + _EPS:
        return (
            False,
            EXIT_BUDGET_REFUSED,
            f"Budget refused: max_usd (${max_usd:.2f}) exceeds available credit minus reserve "
            f"(${available_credit:.2f} - ${reserve_usd:.2f} = ${spendable:.2f}).",
            [],
        )

    if not ranked_offers:
        return (
            False,
            EXIT_NO_OFFER,
            "No offers match the requested GPU, VRAM, CUDA, reliability, network, and disk filters.",
            [],
        )

    cheapest = ranked_offers[0]
    cheapest_dph = float(cheapest["dph_total"])
    if cheapest_dph > max_dph + _EPS:
        return (
            False,
            EXIT_BUDGET_REFUSED,
            f"Budget refused: cheapest matching offer #{cheapest.get('id')} costs "
            f"${cheapest_dph:.3f}/h, exceeding max_dph (${max_dph:.3f}/h).",
            [],
        )

    est_max = cheapest_dph * max_hours
    if est_max > max_usd + _EPS:
        return (
            False,
            EXIT_BUDGET_REFUSED,
            f"Budget refused: cheapest offer #{cheapest.get('id')} max_cost "
            f"(dph_total * max_hours = ${cheapest_dph:.3f} * {max_hours:g}h = ${est_max:.2f}) "
            f"exceeds max_usd (${max_usd:.2f}).",
            [],
        )

    eligible = [
        o
        for o in ranked_offers
        if float(o["dph_total"]) <= max_dph + _EPS
        and float(o["dph_total"]) * max_hours <= max_usd + _EPS
    ]
    return True, EXIT_OK, "OK", eligible


def _ssh_key_fingerprint_tokens(pub_key: str) -> tuple[str, str]:
    parts = pub_key.strip().split()
    if len(parts) >= 2:
        return parts[0], parts[1]
    return ("", pub_key.strip())


def ensure_ssh_key(
    client: Any,
    ssh_key_path: Path,
    *,
    repo_root: Path = ECC_ROOT,
    run_cmd: Callable[..., subprocess.CompletedProcess[str]] = _default_run_cmd,
    emit: Callable[[str], None] = _default_emit,
) -> Path:
    """Ensure a dedicated ed25519 key pair exists outside the git repo and is registered on Vast."""
    resolved_key = ssh_key_path.resolve()
    resolved_repo = repo_root.resolve()
    try:
        resolved_key.relative_to(resolved_repo)
        raise ValueError(f"Refusing to store SSH key inside the git repository: {resolved_key}")
    except ValueError as exc:
        if "Refusing to store SSH key" in str(exc):
            raise

    pub_path = resolved_key.with_suffix(".pub")
    if not resolved_key.is_file() or not pub_path.is_file():
        resolved_key.parent.mkdir(parents=True, exist_ok=True)
        if resolved_key.exists():
            resolved_key.unlink()
        if pub_path.exists():
            pub_path.unlink()
        emit(f"Generating dedicated SSH key pair at {resolved_key}")
        res = _exec_cmd(
            run_cmd,
            ["ssh-keygen", "-t", "ed25519", "-N", "", "-f", str(resolved_key), "-C", "ecc-vast"],
            timeout=TIMEOUT_SSH_KEYGEN_S,
            op_name="ssh-keygen",
            emit=emit,
        )
        if res.returncode != 0:
            raise RuntimeError(f"ssh-keygen failed (rc={res.returncode}): {res.stderr.strip()}")

    pub_text = pub_path.read_text(encoding="utf-8").strip()
    target_tokens = _ssh_key_fingerprint_tokens(pub_text)

    existing_raw = _parse_json_maybe(client.show_ssh_keys())
    if isinstance(existing_raw, dict):
        existing_list = existing_raw.get("ssh_keys") or existing_raw.get("keys") or []
    elif isinstance(existing_raw, list):
        existing_list = existing_raw
    else:
        existing_list = []

    registered = False
    for entry in existing_list:
        if isinstance(entry, str):
            cand = entry
        elif isinstance(entry, dict):
            cand = str(entry.get("public_key") or entry.get("ssh_key") or entry.get("key") or "")
        else:
            cand = ""
        if cand and _ssh_key_fingerprint_tokens(cand) == target_tokens:
            registered = True
            break

    if not registered:
        emit("Registering SSH public key on Vast.ai account...")
        client.create_ssh_key(ssh_key=pub_text)

    return resolved_key


def _list_instances(client: Any) -> list[dict[str, Any]]:
    raw = _parse_json_maybe(client.show_instances())
    if isinstance(raw, dict):
        items = raw.get("instances") or []
    elif isinstance(raw, list):
        items = raw
    else:
        items = []
    return [dict(i) for i in items if isinstance(i, dict)]


def destroy_and_verify(
    client: Any,
    instance_id: int,
    *,
    retries: int = DESTROY_RETRIES,
    retry_delay_s: float = DESTROY_RETRY_DELAY_S,
    sleep_fn: Callable[[float], None] = time.sleep,
    emit: Callable[[str], None] = _default_emit,
) -> bool:
    """Destroy an instance (retrying up to `retries` times) and verify via `show_instances`."""
    last_err: str = ""
    for attempt in range(1, max(1, retries) + 1):
        try:
            client.destroy_instance(id=int(instance_id))
            last_err = ""
        except Exception as exc:  # noqa: BLE001
            last_err = f"{type(exc).__name__}: {exc}"
            emit(
                f"WARNING: destroy_instance({instance_id}) attempt "
                f"{attempt}/{retries} failed: {last_err}"
            )
            if attempt < retries:
                sleep_fn(retry_delay_s)
            continue

        try:
            remaining = _list_instances(client)
            still_present = any(int(inst.get("id") or -1) == int(instance_id) for inst in remaining)
        except Exception as exc:  # noqa: BLE001
            last_err = f"show_instances verification failed: {type(exc).__name__}: {exc}"
            emit(f"WARNING: {last_err}")
            still_present = True

        if not still_present:
            emit(f"DESTROYED id={instance_id}")
            return True

        emit(
            f"WARNING: instance {instance_id} still visible after destroy "
            f"attempt {attempt}/{retries}; retrying..."
        )
        if attempt < retries:
            sleep_fn(retry_delay_s)

    emit("!" * 72)
    emit(f"MANUAL CLEANUP NEEDED: vastai destroy instance {instance_id}")
    if last_err:
        emit(f"Last error: {last_err}")
    emit("!" * 72)
    return False


def _extract_ssh_endpoint(client: Any, inst: dict[str, Any], instance_id: int) -> tuple[str, int] | None:
    host = inst.get("ssh_host") or inst.get("public_ipaddr")
    port = inst.get("ssh_port")
    if not port:
        ports = inst.get("ports") or {}
        if isinstance(ports, dict):
            tcp22 = ports.get("22/tcp") or []
            if isinstance(tcp22, list) and tcp22 and isinstance(tcp22[0], dict):
                port = tcp22[0].get("HostPort")
    if host and port:
        try:
            return str(host).strip(), int(port)
        except (TypeError, ValueError):
            pass

    if hasattr(client, "ssh_url"):
        try:
            url = str(client.ssh_url(id=int(instance_id)) or "").strip()
        except Exception:  # noqa: BLE001
            url = ""
        m = re.search(r"ssh://[^@]+@([^:]+):(\d+)", url)
        if m:
            return m.group(1), int(m.group(2))
        m2 = re.search(r"-p\s+(\d+)\s+[^@]+@(\S+)", url)
        if m2:
            return m2.group(2), int(m2.group(1))
    return None


def _ssh_base_args(ssh_key_path: Path, host: str, port: int) -> list[str]:
    return [
        "ssh",
        "-p",
        str(port),
        "-i",
        str(ssh_key_path),
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=30",
        "-o",
        f"ServerAliveInterval={SSH_SERVER_ALIVE_INTERVAL}",
        "-o",
        f"ServerAliveCountMax={SSH_SERVER_ALIVE_COUNT_MAX}",
        f"root@{host}",
    ]


def _short_output_tail(
    res: subprocess.CompletedProcess[str],
    *,
    redact: Callable[[str], str] | None = None,
    max_chars: int = 240,
) -> str:
    raw = res.stderr or res.stdout or ""
    if redact is not None:
        raw = redact(raw)
    text = " ".join(raw.strip().splitlines())
    if len(text) > max_chars:
        text = "..." + text[-max_chars:]
    return text


def _run_remote_with_retry(
    argv: list[str],
    *,
    op_name: str,
    timeout: float,
    run_cmd: Callable[..., subprocess.CompletedProcess[str]],
    sleep_fn: Callable[[float], None],
    emit: Callable[[str], None],
    redact: Callable[[str], str] | None = None,
    max_attempts: int = REMOTE_RETRY_MAX_ATTEMPTS,
    backoff_s: Sequence[float] = REMOTE_RETRY_BACKOFF_S,
    budget: RunBudget | None = None,
    phase: str = "remote",
) -> subprocess.CompletedProcess[str]:
    """Run an SSH/SCP command with hard timeouts, budget checks, retries, and injectable backoff.

    Treats only ``returncode != 0`` as failure and logs each failed attempt with
    return code and a short redacted stderr tail.
    """
    attempts = max(1, int(max_attempts))
    last_res: subprocess.CompletedProcess[str] | None = None
    for attempt in range(1, attempts + 1):
        if budget is not None:
            budget.check_or_raise(phase)
            budget.maybe_emit_heartbeat(phase, emit)
        res = _exec_cmd(
            run_cmd,
            argv,
            timeout=timeout,
            op_name=op_name,
            emit=emit,
            redact=redact,
            budget=budget,
            phase=phase,
        )
        last_res = res
        if res.returncode == 0:
            return res
        tail = _short_output_tail(res, redact=redact)
        detail = f": {tail}" if tail else ""
        if attempt < attempts:
            delay = (
                float(backoff_s[min(attempt - 1, len(backoff_s) - 1)])
                if backoff_s
                else 0.0
            )
            emit(
                f"WARNING: {op_name} failed (attempt {attempt}/{attempts}, "
                f"rc={res.returncode}){detail}; retrying in {delay:g}s..."
            )
            if delay > 0:
                _budget_sleep(
                    delay,
                    phase=phase,
                    budget=budget,
                    sleep_fn=sleep_fn,
                    emit=emit,
                )
            elif budget is not None:
                budget.check_or_raise(phase)
        else:
            emit(
                f"ERROR: {op_name} failed (attempt {attempt}/{attempts}, "
                f"rc={res.returncode}){detail}"
            )
            if budget is not None:
                budget.check_or_raise(phase)
    assert last_res is not None
    return last_res


def _scp_upload_batch(
    local_paths: Sequence[Path],
    remote_dir: str,
    *,
    ssh_key_path: Path,
    host: str,
    port: int,
    run_cmd: Callable[..., subprocess.CompletedProcess[str]],
    sleep_fn: Callable[[float], None],
    emit: Callable[[str], None],
    redact: Callable[[str], str] | None = None,
    max_attempts: int = REMOTE_RETRY_MAX_ATTEMPTS,
    backoff_s: Sequence[float] = REMOTE_RETRY_BACKOFF_S,
    budget: RunBudget | None = None,
) -> None:
    target = remote_dir if remote_dir.endswith("/") else f"{remote_dir}/"
    argv = [
        "scp",
        "-P",
        str(port),
        "-i",
        str(ssh_key_path),
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=30",
        "-o",
        f"ServerAliveInterval={SSH_SERVER_ALIVE_INTERVAL}",
        "-o",
        f"ServerAliveCountMax={SSH_SERVER_ALIVE_COUNT_MAX}",
        *[str(p) for p in local_paths],
        f"root@{host}:{target}",
    ]
    res = _run_remote_with_retry(
        argv,
        op_name=f"scp upload ({len(local_paths)} files -> {target})",
        timeout=TIMEOUT_SCP_UPLOAD_S,
        run_cmd=run_cmd,
        sleep_fn=sleep_fn,
        emit=emit,
        redact=redact,
        max_attempts=max_attempts,
        backoff_s=backoff_s,
        budget=budget,
        phase="upload",
    )
    if res.returncode != 0:
        tail = _short_output_tail(res, redact=redact)
        raise UploadFailedError(
            f"scp upload to {target} failed after {max(1, int(max_attempts))} attempts "
            f"(rc={res.returncode}): {tail}"
        )


def _warmup_ssh_proxy(
    *,
    ssh_key_path: Path,
    host: str,
    port: int,
    required_probes: int = SSH_WARMUP_PROBES,
    interval_s: float = SSH_WARMUP_INTERVAL_S,
    max_failures: int = REMOTE_RETRY_MAX_ATTEMPTS,
    backoff_s: Sequence[float] = REMOTE_RETRY_BACKOFF_S,
    run_cmd: Callable[..., subprocess.CompletedProcess[str]],
    sleep_fn: Callable[[float], None],
    emit: Callable[[str], None],
    redact: Callable[[str], str] | None = None,
    budget: RunBudget | None = None,
) -> bool:
    """Require ``required_probes`` consecutive successful ``echo ok`` SSH probes ``interval_s`` apart."""
    probe_argv = [*_ssh_base_args(ssh_key_path, host, port), "echo ok"]
    consecutive = 0
    failures = 0
    max_fail_attempts = max(1, int(max_failures))
    while consecutive < required_probes:
        if budget is not None:
            budget.check_or_raise("warmup")
            budget.maybe_emit_heartbeat("warmup", emit)
        res = _exec_cmd(
            run_cmd,
            probe_argv,
            timeout=TIMEOUT_SSH_PROBE_S,
            op_name=f"SSH warm-up probe ({host}:{port})",
            emit=emit,
            redact=redact,
            budget=budget,
            phase="warmup",
        )
        if res.returncode == 0:
            consecutive += 1
            emit(
                f"SSH warm-up probe {consecutive}/{required_probes} "
                f"succeeded ({host}:{port})."
            )
            if consecutive < required_probes and interval_s > 0:
                _budget_sleep(
                    interval_s,
                    phase="warmup",
                    budget=budget,
                    sleep_fn=sleep_fn,
                    emit=emit,
                )
        else:
            consecutive = 0
            failures += 1
            tail = _short_output_tail(res, redact=redact)
            detail = f": {tail}" if tail else ""
            if failures < max_fail_attempts:
                delay = (
                    float(backoff_s[min(failures - 1, len(backoff_s) - 1)])
                    if backoff_s
                    else 0.0
                )
                emit(
                    f"WARNING: SSH warm-up probe failed (attempt {failures}/{max_fail_attempts}, "
                    f"rc={res.returncode}){detail}; retrying in {delay:g}s..."
                )
                if delay > 0:
                    _budget_sleep(
                        delay,
                        phase="warmup",
                        budget=budget,
                        sleep_fn=sleep_fn,
                        emit=emit,
                    )
                elif budget is not None:
                    budget.check_or_raise("warmup")
            else:
                emit(
                    f"ERROR: SSH warm-up probe failed (attempt {failures}/{max_fail_attempts}, "
                    f"rc={res.returncode}){detail}"
                )
                if budget is not None:
                    budget.check_or_raise("warmup")
                return False
    return True


def _probe_remote_cuda(
    *,
    ssh_key_path: Path,
    host: str,
    port: int,
    expected_gpus: int,
    run_cmd: Callable[..., subprocess.CompletedProcess[str]],
    sleep_fn: Callable[[float], None],
    emit: Callable[[str], None],
    redact: Callable[[str], str] | None = None,
    budget: RunBudget | None = None,
) -> bool:
    """Verify PyTorch can initialize CUDA and allocate on every GPU before uploading secrets.

    Catches consumer GeForce forward-compat failures (e.g. CUDA Error 804) in seconds so the
    caller can destroy the broken host immediately and switch to the next offer.
    Retries once only on transient SSH/timeout exit codes (124, 255).
    """
    min_gpus = max(1, int(expected_gpus))
    py_snippet = (
        "import sys, torch; "
        "n = torch.cuda.device_count() if torch.cuda.is_available() else 0; "
        f"n >= {min_gpus} or sys.exit("
        "f'CUDA unavailable (torch={torch.__version__}, cuda={torch.version.cuda}, count={n})'); "
        "(torch.zeros(1, device='cuda') + 1).item(); "
        f"[(torch.zeros(1, device=f'cuda:{{i}}') + 1).item() for i in range(1, {min_gpus})]; "
        "torch.cuda.synchronize(); "
        "print(f'__ECC_CUDA_OK__ count={n} dev={torch.cuda.get_device_name(0)}')"
    )
    remote_cmd = (
        '{ P=/venv/main/bin/python; [ -x "$P" ] || P=python3; '
        f'"$P" -c "{py_snippet}"; }}'
    )
    argv = [*_ssh_base_args(ssh_key_path, host, port), remote_cmd]
    max_attempts = 2
    for attempt in range(1, max_attempts + 1):
        if budget is not None:
            budget.check_or_raise("warmup")
            budget.maybe_emit_heartbeat("warmup", emit)
        res = _exec_cmd(
            run_cmd,
            argv,
            timeout=TIMEOUT_CUDA_PROBE_S,
            op_name=f"ssh CUDA health probe ({host}:{port})",
            emit=emit,
            redact=redact,
            budget=budget,
            phase="warmup",
        )
        if res.returncode == 0 and "__ECC_CUDA_OK__" in (res.stdout or ""):
            ok_line = next(
                (ln.strip() for ln in (res.stdout or "").splitlines() if "__ECC_CUDA_OK__" in ln),
                "__ECC_CUDA_OK__",
            )
            emit(f"CUDA health probe passed ({host}:{port}): {ok_line}")
            return True
        tail = _short_output_tail(res, redact=redact)
        detail = f": {tail}" if tail else ""
        if res.returncode in (EXIT_SUBPROC_TIMEOUT, 255) and attempt < max_attempts:
            emit(
                f"WARNING: CUDA health probe SSH/timeout error (attempt {attempt}/{max_attempts}, "
                f"rc={res.returncode}){detail}; retrying in 5s..."
            )
            _budget_sleep(5.0, phase="warmup", budget=budget, sleep_fn=sleep_fn, emit=emit)
            continue
        emit(
            f"ERROR: CUDA health probe failed on {host}:{port} "
            f"(expected_gpus={min_gpus}, rc={res.returncode}){detail}"
        )
        if budget is not None:
            budget.check_or_raise("warmup")
        return False
    return False


def _assemble_job_secrets(
    secret_store: Any,
    wandb_key_name: str,
    run_cmd: Callable[..., subprocess.CompletedProcess[str]],
) -> dict[str, str]:
    sec: dict[str, str] = {}
    wb = secret_store.get("wandb", wandb_key_name)
    if not wb:
        raise RuntimeError(f"Missing W&B key wandb:{wandb_key_name} in ECC SecretStore.")
    sec["WANDB_API_KEY"] = wb

    gh = secret_store.get("github", "github-main")
    if not gh:
        try:
            res = _exec_cmd(
                run_cmd,
                ["gh", "auth", "token"],
                timeout=TIMEOUT_GH_AUTH_S,
                op_name="gh auth token",
            )
            if res.returncode == 0 and res.stdout.strip():
                gh = res.stdout.strip()
        except OSError:
            gh = ""
    if gh:
        sec["GITHUB_TOKEN"] = gh

    hf = secret_store.get("huggingface", "hf-main") or os.environ.get("HF_TOKEN", "")
    if hf:
        sec["HF_TOKEN"] = hf

    return sec


def _format_plan_lines(
    *,
    nickname: str,
    credit: float,
    balance: float,
    available_credit: float,
    reserve_usd: float,
    max_hours: float,
    max_usd: float,
    max_dph: float,
    offer: dict[str, Any] | None,
    args: argparse.Namespace,
    label: str,
    entity: str,
) -> list[str]:
    lines = [
        "=" * 64,
        "ECC Vast.ai Launch Plan",
        "=" * 64,
        f"Account      : {nickname}",
        f"Balance      : credit=${credit:.2f}  balance=${balance:.2f}  available=${available_credit:.2f}  (reserve=${reserve_usd:.2f})",
        f"Budget caps  : max_dph=${max_dph:.3f}/h  max_hours={max_hours:g}h  max_usd=${max_usd:.2f}",
        f"Label        : {label}",
        f"Image / Disk : {args.image}  ({args.disk_gb:g} GB)",
    ]
    if getattr(args, "repo", ""):
        commit_short = str(args.commit)[:12] if getattr(args, "commit", "") else ""
        lines.append(f"Repo         : {args.repo} @ {args.branch} ({commit_short})")
        lines.append(f"W&B          : {entity or '(default)'}/{args.project}  run={args.run_name}")
        lines.append(f"Command      : {args.cmd}")
    if offer is not None:
        dph = float(offer["dph_total"])
        est_max = dph * max_hours
        ram_gb = float(offer.get("gpu_ram") or 0.0) / 1024.0
        cuda_part = ""
        if offer.get("cuda_max_good") is not None:
            try:
                cuda_part = f"  cuda={float(offer['cuda_max_good']):g}"
            except (TypeError, ValueError):
                cuda_part = f"  cuda={offer['cuda_max_good']}"
        dl_part = ""
        if offer.get("inet_down_cost") is not None:
            try:
                dl_part = f"  dl=${float(offer['inet_down_cost']):.4f}/GB"
            except (TypeError, ValueError):
                pass
        lines.append(
            f"Chosen offer : id={offer.get('id')}  {offer.get('num_gpus', 1)}x {offer.get('gpu_name')} "
            f"({ram_gb:.1f}GB VRAM)  rel={float(offer.get('reliability') or 0.0):.3f}  "
            f"down={float(offer.get('inet_down') or 0.0):.0f}Mb/s{cuda_part}  geo={offer.get('geolocation', '?')}"
        )
        lines.append(
            f"Rate / Cost  : ${dph:.3f}/h{dl_part}  -> estimated max cost = ${est_max:.2f} (for {max_hours:g}h)"
        )
    else:
        lines.append("Chosen offer : NONE")
    lines.append("=" * 64)
    return lines


def _wait_until_ssh_ready(
    client: Any,
    instance_id: int,
    *,
    ssh_key_path: Path,
    timeout_s: float,
    poll_interval_s: float,
    run_cmd: Callable[..., subprocess.CompletedProcess[str]],
    clock: Callable[[], float],
    sleep_fn: Callable[[float], None],
    emit: Callable[[str], None],
    redact: Callable[[str], str] | None = None,
    budget: RunBudget | None = None,
) -> tuple[str, int, float] | None:
    deadline = clock() + timeout_s
    while True:
        if budget is not None:
            budget.check_or_raise("loading")
        inst = _parse_json_maybe(client.show_instance(id=int(instance_id)))
        if isinstance(inst, list):
            inst = inst[0] if inst else None
        if not isinstance(inst, dict):
            emit(f"Instance {instance_id} disappeared before starting.")
            return None

        inst_dph = float(inst.get("dph_total") or 0.0)
        if budget is not None and inst_dph > 0:
            budget.update_instance_dph(instance_id, inst_dph)

        status = str(inst.get("actual_status") or inst.get("cur_state") or "").strip().lower()
        phase = "ssh_wait" if status == "running" else "loading"
        if budget is not None:
            budget.maybe_emit_heartbeat(phase, emit)
            budget.check_or_raise(phase)

        if status in _TERMINAL_FAIL_STATES:
            emit(f"Instance {instance_id} entered terminal failure state '{status}'.")
            return None

        if status == "running":
            ep = _extract_ssh_endpoint(client, inst, instance_id)
            if ep is not None:
                host, port = ep
                probe = _exec_cmd(
                    run_cmd,
                    [*_ssh_base_args(ssh_key_path, host, port), "echo __ECC_SSH_OK__"],
                    timeout=TIMEOUT_SSH_PROBE_S,
                    op_name=f"ssh ready probe ({host}:{port})",
                    emit=emit,
                    redact=redact,
                    budget=budget,
                    phase="ssh_wait",
                )
                if probe.returncode == 0 and "__ECC_SSH_OK__" in (probe.stdout or ""):
                    emit(f"Instance {instance_id} running and SSH ready ({host}:{port}).")
                    return host, port, inst_dph
                tail = _short_output_tail(probe, redact=redact)
                emit(
                    f"Instance {instance_id} running; waiting for sshd "
                    f"({host}:{port}, rc={probe.returncode}): {tail}"
                )
        else:
            emit(f"Instance {instance_id} status={status or 'pending'}...")

        if budget is not None:
            budget.check_or_raise(phase)

        remaining = deadline - clock()
        if remaining <= 0:
            emit(f"Start timeout ({timeout_s / 60.0:.1f} min) reached for instance {instance_id}.")
            return None
        _budget_sleep(
            min(poll_interval_s, remaining),
            phase=phase,
            budget=budget,
            sleep_fn=sleep_fn,
            emit=emit,
        )


def _poll_detached_job(
    *,
    instance_id: int,
    budget: RunBudget,
    ssh_key_path: Path,
    host: str,
    port: int,
    poll_interval_s: float,
    ssh_unreachable_timeout_s: float,
    run_cmd: Callable[..., subprocess.CompletedProcess[str]],
    clock: Callable[[], float],
    sleep_fn: Callable[[float], None],
    emit: Callable[[str], None],
    emit_raw_chunk: Callable[[str], None],
    redact: Callable[[str], str] | None = None,
) -> int:
    byte_offset = 0
    first_ssh_fail_ts: float | None = None
    dead_without_ec = 0

    while True:
        budget.check_or_raise("job")
        budget.maybe_emit_heartbeat("job", emit)

        remote_probe = (
            "pid=$(cat /workspace/ecc_job.pid 2>/dev/null || true); "
            "alive=0; "
            'if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then alive=1; fi; '
            "ec=$(cat /workspace/ecc_job.exitcode 2>/dev/null || true); "
            "printf '__ECC_STATUS__ alive=%s exitcode=%s\\n' \"$alive\" \"$ec\"; "
            f"if [ -f /workspace/ecc_job.log ]; then tail -c +{byte_offset + 1} /workspace/ecc_job.log; fi"
        )
        res = _exec_cmd(
            run_cmd,
            [*_ssh_base_args(ssh_key_path, host, port), remote_probe],
            timeout=TIMEOUT_SSH_POLL_S,
            op_name=f"ssh job poll (instance {instance_id})",
            emit=emit,
            redact=redact,
            budget=budget,
            phase="job",
        )
        if res.returncode != 0:
            now = clock()
            if first_ssh_fail_ts is None:
                first_ssh_fail_ts = now
            down_s = now - first_ssh_fail_ts
            tail = _short_output_tail(res, redact=redact)
            emit(
                f"WARNING: SSH poll failed (rc={res.returncode}, "
                f"unreachable for {down_s:.0f}s / {ssh_unreachable_timeout_s:.0f}s): {tail}"
            )
            if down_s > ssh_unreachable_timeout_s:
                emit(
                    f"ERROR: SSH unreachable for > {ssh_unreachable_timeout_s / 60.0:.0f} min "
                    f"on instance {instance_id}; destroying instance."
                )
                return EXIT_JOB_LOST
        else:
            first_ssh_fail_ts = None
            stdout = res.stdout or ""
            first_line, sep, chunk = stdout.partition("\n")
            match = _STATUS_LINE_RE.match(first_line.strip())
            if chunk:
                byte_offset += len(chunk.encode("utf-8"))
                emit_raw_chunk(chunk)
            if match:
                alive = match.group(1) == "1"
                ec_str = match.group(2).strip()
                if ec_str:
                    try:
                        remote_rc = int(ec_str)
                    except ValueError:
                        remote_rc = 1
                    emit(f"Remote bootstrap exited with code {remote_rc}.")
                    return remote_rc
                if not alive:
                    dead_without_ec += 1
                    if dead_without_ec >= 2:
                        emit(
                            f"ERROR: Remote job PID on instance {instance_id} exited "
                            "without writing /workspace/ecc_job.exitcode."
                        )
                        return EXIT_JOB_LOST
                else:
                    dead_without_ec = 0
            else:
                emit(f"WARNING: Unexpected poll header: {first_line[:120]}")

        budget.check_or_raise("job")
        _budget_sleep(
            poll_interval_s,
            phase="job",
            budget=budget,
            sleep_fn=sleep_fn,
            emit=emit,
        )


def _cmd_status(client: Any, emit: Callable[[str], None]) -> int:
    instances = _list_instances(client)
    if not instances:
        emit("No active instances.")
        return EXIT_OK
    emit(f"{'ID':>10}  {'LABEL':<28}  {'STATUS':<12}  {'GPU':<18}  {'$/h':>7}  {'AGE(h)':>7}")
    emit("-" * 92)
    now = time.time()
    for inst in instances:
        iid = inst.get("id", "?")
        label = str(inst.get("label") or "-")[:28]
        status = str(inst.get("actual_status") or inst.get("cur_state") or "unknown")[:12]
        gpu = f"{inst.get('num_gpus', 1)}x {inst.get('gpu_name', '?')}"[:18]
        dph = float(inst.get("dph_total") or 0.0)
        dur = inst.get("duration")
        if dur is None and inst.get("start_date"):
            dur = max(0.0, now - float(inst["start_date"]))
        age_h = float(dur or 0.0) / 3600.0
        emit(f"{str(iid):>10}  {label:<28}  {status:<12}  {gpu:<18}  {dph:>7.3f}  {age_h:>7.2f}")
    return EXIT_OK


def _cmd_destroy(
    client: Any,
    instance_id: int,
    *,
    sleep_fn: Callable[[float], None],
    emit: Callable[[str], None],
) -> int:
    ok = destroy_and_verify(client, instance_id, sleep_fn=sleep_fn, emit=emit)
    return EXIT_OK if ok else 1


def _cmd_cleanup(
    client: Any,
    label_prefix: str,
    yes: bool,
    *,
    sleep_fn: Callable[[float], None],
    emit: Callable[[str], None],
) -> int:
    instances = _list_instances(client)
    matches = [
        inst for inst in instances if str(inst.get("label") or "").startswith(label_prefix)
    ]
    if not matches:
        emit(f"No instances matching label prefix {label_prefix!r}.")
        return EXIT_OK
    if not yes:
        emit(f"Found {len(matches)} instance(s) matching label prefix {label_prefix!r}:")
        for inst in matches:
            emit(
                f"  id={inst.get('id')} label={inst.get('label')} "
                f"status={inst.get('actual_status') or inst.get('cur_state')} "
                f"$/h={float(inst.get('dph_total') or 0.0):.3f}"
            )
        emit("Refusing to destroy without --yes. Re-run with --yes to destroy these instances.")
        return 2
    all_ok = True
    for inst in matches:
        ok = destroy_and_verify(client, int(inst["id"]), sleep_fn=sleep_fn, emit=emit)
        all_ok = all_ok and ok
    return EXIT_OK if all_ok else 1


def _cmd_plan_or_run(
    args: argparse.Namespace,
    *,
    is_plan_only: bool,
    client_factory: Callable[[str], Any] | None,
    secret_store: Any,
    ssh_key_path: Path | None,
    run_cmd: Callable[..., subprocess.CompletedProcess[str]],
    clock: Callable[[], float],
    sleep_fn: Callable[[float], None],
) -> int:
    secret_bag: list[str] = []
    redactor_ref: list[Callable[[str], str]] = [_make_redactor(secret_bag)]
    log_path: Path | None = None
    log_fh = None

    def redact(text: str) -> str:
        return redactor_ref[0](text)

    def emit(msg: str) -> None:
        safe = _format_log_line(redact(msg))
        _safe_print(safe)
        if log_fh is not None:
            log_fh.write(safe + "\n")
            log_fh.flush()

    def emit_raw_chunk(chunk: str) -> None:
        safe = redact(chunk)
        try:
            sys.stdout.write(safe)
            sys.stdout.flush()
        except UnicodeEncodeError:
            enc = getattr(sys.stdout, "encoding", None) or "ascii"
            sys.stdout.write(safe.encode(enc, errors="replace").decode(enc, errors="replace"))
            sys.stdout.flush()
        if log_fh is not None:
            log_fh.write(safe)
            log_fh.flush()

    staging_dir: Path | None = None
    active_instance_id: int | None = None
    client: Any = None
    budget: RunBudget | None = None

    try:
        try:
            try:
                if not is_plan_only:
                    missing = [
                        f"--{name.replace('_', '-')}"
                        for name in ("repo", "branch", "commit", "project", "run_name", "cmd")
                        if not str(getattr(args, name, "") or "").strip()
                    ]
                    if missing:
                        raise ValueError(f"Missing required arguments for run: {', '.join(missing)}")
                if getattr(args, "commit", ""):
                    if not _COMMIT_RE.match(str(args.commit).strip()):
                        raise ValueError(f"--commit must be a 40-character hex SHA, got: {args.commit!r}")

                entity = str(args.entity or "").strip() or _resolve_default_entity()
                label = str(args.label or "").strip() or _slugify_label(getattr(args, "run_name", "") or "job")

                store = secret_store if secret_store is not None else SecretStore()
                # Register Vast API key in redactor early if available in secret_store
                try:
                    stored_vast_key = store.get("vast", args.nickname)
                    if stored_vast_key:
                        secret_bag.append(stored_vast_key)
                        redactor_ref[0] = _make_redactor(secret_bag)
                except Exception:  # noqa: BLE001
                    pass

                if not is_plan_only:
                    log_path = Path(args.log_file) if args.log_file else _default_log_file_path(label)
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    log_fh = log_path.open("a", encoding="utf-8")

                if client_factory is not None:
                    client = client_factory(args.nickname)
                else:
                    client = _create_real_client(args.nickname, store, secret_bag)
                    redactor_ref[0] = _make_redactor(secret_bag)

                credit, balance, available_credit = read_available_credit(client)

                min_cuda = float(getattr(args, "min_cuda", 0.0) or 0.0)
                query = build_offer_query(
                    gpus=args.gpus,
                    num_gpus=args.num_gpus,
                    min_gpu_ram_gb=args.min_gpu_ram_gb,
                    min_reliability=args.min_reliability,
                    min_inet_down=args.min_inet_down,
                    disk_gb=args.disk_gb,
                    min_cuda=min_cuda,
                )
                raw_offers = _parse_json_maybe(
                    client.search_offers(
                        query,
                        order="dph_total",
                        limit=max(20, int(args.max_offer_tries) * 5),
                        storage=float(args.disk_gb),
                    )
                )
                offer_list = raw_offers if isinstance(raw_offers, list) else []
                ranked = filter_and_rank_offers(
                    offer_list,
                    gpus=args.gpus,
                    num_gpus=args.num_gpus,
                    min_gpu_ram_gb=args.min_gpu_ram_gb,
                    min_reliability=args.min_reliability,
                    min_inet_down=args.min_inet_down,
                    disk_gb=args.disk_gb,
                    min_cuda=min_cuda,
                )

                min_rem_min = float(getattr(args, "min_remaining_minutes", DEFAULT_MIN_REMAINING_MINUTES))
                allowed, guard_rc, reason, eligible_offers = evaluate_budget_guard(
                    available_credit=available_credit,
                    reserve_usd=float(args.reserve_usd),
                    max_usd=float(args.max_usd),
                    max_hours=float(args.max_hours),
                    max_dph=float(args.max_dph),
                    ranked_offers=ranked,
                    min_remaining_minutes=min_rem_min,
                )

                chosen_preview = eligible_offers[0] if eligible_offers else (ranked[0] if ranked else None)
                for line in _format_plan_lines(
                    nickname=args.nickname,
                    credit=credit,
                    balance=balance,
                    available_credit=available_credit,
                    reserve_usd=float(args.reserve_usd),
                    max_hours=float(args.max_hours),
                    max_usd=float(args.max_usd),
                    max_dph=float(args.max_dph),
                    offer=chosen_preview,
                    args=args,
                    label=label,
                    entity=entity,
                ):
                    emit(line)

                if not allowed:
                    emit(f"BUDGET_GUARD: {reason}")
                    return guard_rc

                if is_plan_only:
                    emit("PLAN_ONLY - nothing rented ($0.00 spent).")
                    return EXIT_OK

                # Load job secrets BEFORE renting so a missing W&B key never wastes money
                job_secrets = _assemble_job_secrets(store, args.wandb_key_name, run_cmd)
                secret_bag.extend(job_secrets.values())
                redactor_ref[0] = _make_redactor(secret_bag)

                # Ensure dedicated SSH key pair exists and is registered on the Vast account
                key_path = ensure_ssh_key(
                    client,
                    ssh_key_path or _default_ssh_key_path(),
                    repo_root=ECC_ROOT,
                    run_cmd=run_cmd,
                    emit=emit,
                )

                # One global budget spanning all instances and all phases of this run
                budget = RunBudget(
                    max_hours=float(args.max_hours),
                    max_usd=float(args.max_usd),
                    min_remaining_minutes=min_rem_min,
                    clock=clock,
                    heartbeat_interval_s=HEARTBEAT_INTERVAL_S,
                )

                # Rent cheapest eligible offer; retry next eligible offer on creation/start/warmup/CUDA failure
                max_tries = max(1, int(args.max_offer_tries))
                require_cuda = bool(
                    int(args.num_gpus) > 0 and not bool(getattr(args, "allow_no_cuda", False))
                )
                chosen_offer: dict[str, Any] | None = None
                ssh_host = ""
                ssh_port = 0

                for attempt_idx, offer in enumerate(eligible_offers[:max_tries], start=1):
                    offer_id = int(offer["id"])
                    offer_dph = float(offer["dph_total"])
                    budget.check_min_remaining_for_offer(offer_dph, offer_id)

                    emit(
                        f"Offer attempt {attempt_idx}/{min(max_tries, len(eligible_offers))}: "
                        f"creating instance from offer {offer_id} ({offer.get('gpu_name')}, ${offer_dph:.3f}/h)..."
                    )
                    create_call_ts = budget.mark_first_create()
                    try:
                        create_resp = _parse_json_maybe(
                            client.create_instance(
                                id=offer_id,
                                image=args.image,
                                disk=float(args.disk_gb),
                                label=label,
                                onstart_cmd=DEFAULT_ONSTART_CMD,
                                ssh=True,
                                direct=True,
                                cancel_unavail=True,
                            )
                        )
                    except Exception as exc:  # noqa: BLE001
                        emit(f"create_instance(offer={offer_id}) raised {type(exc).__name__}: {exc}")
                        continue

                    if not isinstance(create_resp, dict) or create_resp.get("success") is False:
                        emit(f"create_instance(offer={offer_id}) rejected: {create_resp}")
                        continue

                    raw_id = (
                        create_resp.get("new_contract")
                        or create_resp.get("id")
                        or create_resp.get("instance_id")
                    )
                    if raw_id is None:
                        emit(f"create_instance(offer={offer_id}) missing new_contract: {create_resp}")
                        continue

                    active_instance_id = int(raw_id)
                    budget.record_instance_created(
                        active_instance_id, dph=offer_dph, created_at=create_call_ts
                    )
                    emit(
                        f"INSTANCE_CREATED id={active_instance_id} offer={offer_id} "
                        f"label={label} dph=${offer_dph:.3f}/h log={log_path}"
                    )

                    ep = _wait_until_ssh_ready(
                        client,
                        active_instance_id,
                        ssh_key_path=key_path,
                        timeout_s=float(args.start_timeout_min) * 60.0,
                        poll_interval_s=START_POLL_INTERVAL_S,
                        run_cmd=run_cmd,
                        clock=clock,
                        sleep_fn=sleep_fn,
                        emit=emit,
                        redact=redact,
                        budget=budget,
                    )
                    if ep is None:
                        emit(f"Destroying failed/timed-out instance {active_instance_id}...")
                        if destroy_and_verify(client, active_instance_id, sleep_fn=sleep_fn, emit=emit):
                            budget.record_instance_destroyed(active_instance_id)
                        active_instance_id = None
                        continue

                    cand_host, cand_port, inst_dph = ep
                    if inst_dph > 0:
                        budget.update_instance_dph(active_instance_id, inst_dph)
                    budget.check_or_raise("warmup")

                    if not _warmup_ssh_proxy(
                        ssh_key_path=key_path,
                        host=cand_host,
                        port=cand_port,
                        run_cmd=run_cmd,
                        sleep_fn=sleep_fn,
                        emit=emit,
                        redact=redact,
                        budget=budget,
                    ):
                        emit(f"Destroying instance {active_instance_id} after SSH warm-up failure...")
                        if destroy_and_verify(client, active_instance_id, sleep_fn=sleep_fn, emit=emit):
                            budget.record_instance_destroyed(active_instance_id)
                        active_instance_id = None
                        continue

                    if require_cuda and not _probe_remote_cuda(
                        ssh_key_path=key_path,
                        host=cand_host,
                        port=cand_port,
                        expected_gpus=int(args.num_gpus),
                        run_cmd=run_cmd,
                        sleep_fn=sleep_fn,
                        emit=emit,
                        redact=redact,
                        budget=budget,
                    ):
                        emit(f"Destroying instance {active_instance_id} after CUDA health probe failure...")
                        if destroy_and_verify(client, active_instance_id, sleep_fn=sleep_fn, emit=emit):
                            budget.record_instance_destroyed(active_instance_id)
                        active_instance_id = None
                        continue

                    chosen_offer = offer
                    ssh_host = cand_host
                    ssh_port = cand_port
                    break

                if active_instance_id is None or chosen_offer is None:
                    budget.check_or_raise("allocation")
                    emit("ERROR: Failed to allocate and start any matching offer.")
                    return EXIT_NO_OFFER

                budget.check_or_raise("upload")

                # Stage secrets, job spec, bootstrap, and optional monitor wheel into a single temp dir
                # under %TEMP% using their final remote filenames, upload in ONE batched scp call, then wipe.
                temp_root = _temp_root()
                temp_root.mkdir(parents=True, exist_ok=True)
                staging_dir = Path(tempfile.mkdtemp(prefix="ecc_vast_stage_", dir=str(temp_root)))

                secrets_staged = staging_dir / "_ecc_secrets.json"
                secrets_staged.write_text(json.dumps(job_secrets), encoding="utf-8")

                job_payload = {
                    "repo": str(args.repo).strip(),
                    "branch": str(args.branch).strip(),
                    "commit": str(args.commit).strip(),
                    "project": str(args.project).strip(),
                    "entity": entity,
                    "run_name": str(args.run_name).strip(),
                    "account": str(args.nickname).strip(),
                    "gpu": str(chosen_offer.get("gpu_name") or ""),
                    "instance_id": active_instance_id,
                    "require_cuda": require_cuda,
                    "expected_gpus": int(args.num_gpus),
                    "cmd": str(args.cmd).strip(),
                    "requirements": "" if args.no_requirements else str(args.requirements or ""),
                    "install_requirements": not bool(args.no_requirements),
                }
                job_staged = staging_dir / "_ecc_job.json"
                job_staged.write_text(json.dumps(job_payload, indent=2), encoding="utf-8")

                bootstrap_local = ECC_ROOT / "tools" / "vast_bootstrap.py"
                if not bootstrap_local.is_file():
                    raise RuntimeError(f"Missing bootstrap script at {bootstrap_local}")
                bootstrap_staged = staging_dir / "vast_bootstrap.py"
                shutil.copyfile(bootstrap_local, bootstrap_staged)

                staged_files: list[Path] = [secrets_staged, job_staged, bootstrap_staged]

                monitor_wheel = (
                    ECC_ROOT / "dist" / "kaggle-upload" / "experiment_monitor-0.1.0-py3-none-any.whl"
                )
                if monitor_wheel.is_file():
                    wheel_staged = staging_dir / "experiment_monitor-0.1.0-py3-none-any.whl"
                    shutil.copyfile(monitor_wheel, wheel_staged)
                    staged_files.append(wheel_staged)

                _scp_upload_batch(
                    staged_files,
                    "/workspace/",
                    ssh_key_path=key_path,
                    host=ssh_host,
                    port=ssh_port,
                    run_cmd=run_cmd,
                    sleep_fn=sleep_fn,
                    emit=emit,
                    redact=redact,
                    budget=budget,
                )
                _rmtree_silent(staging_dir)
                staging_dir = None

                budget.check_or_raise("launch")

                # Start bootstrap detached with /venv/main/bin/python if executable else python3
                emit(f"Launching detached bootstrap on instance {active_instance_id}...")
                launch_cmd = (
                    "rm -f /workspace/ecc_job.exitcode /workspace/ecc_job.pid && "
                    '{ P=/venv/main/bin/python; [ -x "$P" ] || P=python3; '
                    'nohup "$P" /workspace/vast_bootstrap.py </dev/null '
                    ">/workspace/ecc_job.log 2>&1 & echo $! > /workspace/ecc_job.pid; }"
                )
                launch_res = _run_remote_with_retry(
                    [*_ssh_base_args(key_path, ssh_host, ssh_port), launch_cmd],
                    op_name="ssh detached bootstrap launch",
                    timeout=TIMEOUT_SSH_LAUNCH_S,
                    run_cmd=run_cmd,
                    sleep_fn=sleep_fn,
                    emit=emit,
                    redact=redact,
                    budget=budget,
                    phase="launch",
                )
                if launch_res.returncode != 0:
                    tail = _short_output_tail(launch_res, redact=redact)
                    raise RuntimeError(
                        f"Failed to start detached bootstrap after {REMOTE_RETRY_MAX_ATTEMPTS} attempts "
                        f"(rc={launch_res.returncode}): {tail}"
                    )

                budget.check_or_raise("job")
                return _poll_detached_job(
                    instance_id=active_instance_id,
                    budget=budget,
                    ssh_key_path=key_path,
                    host=ssh_host,
                    port=ssh_port,
                    poll_interval_s=JOB_POLL_INTERVAL_S,
                    ssh_unreachable_timeout_s=SSH_UNREACHABLE_TIMEOUT_S,
                    run_cmd=run_cmd,
                    clock=clock,
                    sleep_fn=sleep_fn,
                    emit=emit,
                    emit_raw_chunk=emit_raw_chunk,
                    redact=redact,
                )
            except BudgetLimitError as exc:
                emit(f"BUDGET_LIMIT {exc}")
                return EXIT_LIMIT_HIT
            except KeyboardInterrupt:
                emit("Interrupted (Ctrl-C) — destroying instance before exit...")
                return EXIT_INTERRUPTED
            finally:
                _rmtree_silent(staging_dir)
                staging_dir = None
                if active_instance_id is not None and client is not None:
                    destroyed_ok = destroy_and_verify(
                        client, active_instance_id, sleep_fn=sleep_fn, emit=emit
                    )
                    if destroyed_ok and budget is not None:
                        budget.record_instance_destroyed(active_instance_id)
                    active_instance_id = None
        except UploadFailedError as exc:
            msg = " ".join(str(exc).splitlines()).strip()
            emit(f"UPLOAD_FAILED {msg}")
            return EXIT_UPLOAD_FAILED
        except Exception as exc:  # noqa: BLE001
            msg = " ".join(str(exc).splitlines()).strip()
            emit(f"FATAL {type(exc).__name__}: {msg}")
            return EXIT_FATAL
    finally:
        if log_fh is not None:
            log_fh.close()


def _commit_sha_type(value: str) -> str:
    cleaned = str(value).strip()
    if cleaned and not _COMMIT_RE.match(cleaned):
        raise argparse.ArgumentTypeError(f"--commit must be a 40-character hex SHA, got: {value!r}")
    return cleaned


def _add_run_arguments(parser: argparse.ArgumentParser, *, required_job: bool) -> None:
    parser.add_argument("--nickname", default="vast-1", help="ECC SecretStore nickname (platform 'vast').")
    parser.add_argument("--repo", required=required_job, default="", help="GitHub repo (owner/name).")
    parser.add_argument("--branch", required=required_job, default="", help="Git branch name.")
    parser.add_argument("--commit", required=required_job, default="", type=_commit_sha_type, help="Exact 40-hex commit SHA.")
    parser.add_argument("--project", required=required_job, default="", help="W&B project name.")
    parser.add_argument("--run-name", required=required_job, default="", help="ECC/W&B run name.")
    parser.add_argument("--cmd", required=required_job, default="", help="Remote shell command to execute.")
    parser.add_argument("--requirements", default="requirements.txt", help="Requirements file relative to repo root.")
    parser.add_argument("--no-requirements", action="store_true", help="Skip installing requirements.txt.")
    parser.add_argument("--entity", default="", help="W&B entity (defaults to ecc_config.toml [wandb].entity).")
    parser.add_argument("--wandb-key-name", default="wandb-main", help="SecretStore nickname for W&B API key.")
    parser.add_argument("--gpus", nargs="+", default=list(DEFAULT_GPUS), help="Allowed Vast.ai GPU names.")
    parser.add_argument("--num-gpus", type=int, default=1, help="Number of GPUs per instance.")
    parser.add_argument("--min-gpu-ram-gb", type=float, default=75.0, help="Minimum VRAM per GPU in GB.")
    parser.add_argument("--min-reliability", type=float, default=0.98, help="Minimum host reliability (0..1).")
    parser.add_argument("--min-inet-down", type=float, default=1000.0, help="Minimum download speed in Mb/s.")
    parser.add_argument("--disk-gb", type=float, default=200.0, help="Disk size in GB.")
    parser.add_argument("--min-cuda", type=float, default=0.0, help="Minimum host cuda_max_good version (0 = disabled; e.g. 13.2 for consumer RTX GPUs with vastai/pytorch cu130).")
    parser.add_argument("--allow-no-cuda", action="store_true", help="Disable fail-fast CUDA health probes (only for CPU-only debugging).")
    parser.add_argument("--image", default=DEFAULT_IMAGE, help="Docker image to launch.")
    parser.add_argument("--max-dph", type=float, default=2.5, help="Maximum $/hour total price ceiling.")
    parser.add_argument("--max-hours", type=float, required=True, help="REQUIRED wall-time limit in hours.")
    parser.add_argument("--max-usd", type=float, required=True, help="REQUIRED hard USD spend cap.")
    parser.add_argument("--reserve-usd", type=float, default=0.5, help="Minimum credit buffer to keep unspent.")
    parser.add_argument("--label", default="", help="Instance label (default: ecc-<run-name slug>).")
    parser.add_argument("--start-timeout-min", type=float, default=DEFAULT_START_TIMEOUT_MIN, help="Start/SSH timeout per offer in minutes (default: 10).")
    parser.add_argument("--min-remaining-minutes", type=float, default=DEFAULT_MIN_REMAINING_MINUTES, help="Minimum remaining budget (minutes at next offer's dph) required before trying another offer (default: 10).")
    parser.add_argument("--max-offer-tries", type=int, default=3, help="Max offers to try on start failure.")
    parser.add_argument("--log-file", default="", help="Local log file path (default under %%LOCALAPPDATA%%\\ai-ecc\\vast\\logs\\).")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vast_launch.py",
        description="ECC Vast.ai GPU launcher with hard budget guards and guaranteed destroy.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_plan = sub.add_parser("plan", help="Search offers and show budget/cost estimate without renting.")
    _add_run_arguments(p_plan, required_job=False)

    p_run = sub.add_parser("run", help="Rent GPU, execute job, stream logs, and destroy instance.")
    _add_run_arguments(p_run, required_job=True)
    p_run.add_argument("--plan-only", action="store_true", help="Print plan and cost estimate without renting.")

    p_status = sub.add_parser("status", help="List active Vast.ai instances (read-only).")
    p_status.add_argument("--nickname", default="vast-1", help="ECC SecretStore nickname (platform 'vast').")

    p_destroy = sub.add_parser("destroy", help="Destroy a single instance by ID and verify deletion.")
    p_destroy.add_argument("--id", type=int, required=True, help="Instance ID to destroy.")
    p_destroy.add_argument("--nickname", default="vast-1", help="ECC SecretStore nickname (platform 'vast').")

    p_cleanup = sub.add_parser("cleanup", help="Destroy all instances matching a label prefix.")
    p_cleanup.add_argument("--label-prefix", default="ecc-", help="Label prefix to match (default: ecc-).")
    p_cleanup.add_argument("--yes", action="store_true", help="Required confirmation flag to destroy instances.")
    p_cleanup.add_argument("--nickname", default="vast-1", help="ECC SecretStore nickname (platform 'vast').")

    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    client_factory: Callable[[str], Any] | None = None,
    secret_store: Any = None,
    ssh_key_path: Path | None = None,
    run_cmd: Callable[..., subprocess.CompletedProcess[str]] = _default_run_cmd,
    clock: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.subcommand in ("plan", "run"):
        is_plan = args.subcommand == "plan" or bool(getattr(args, "plan_only", False))
        return _cmd_plan_or_run(
            args,
            is_plan_only=is_plan,
            client_factory=client_factory,
            secret_store=secret_store,
            ssh_key_path=ssh_key_path,
            run_cmd=run_cmd,
            clock=clock,
            sleep_fn=sleep_fn,
        )

    store = secret_store if secret_store is not None else SecretStore()

    secret_bag: list[str] = []
    client = (
        client_factory(args.nickname)
        if client_factory is not None
        else _create_real_client(args.nickname, store, secret_bag)
    )
    redactor = _make_redactor(secret_bag)
    emit = lambda msg: _safe_print(_format_log_line(redactor(msg)))

    if args.subcommand == "status":
        return _cmd_status(client, emit)
    if args.subcommand == "destroy":
        return _cmd_destroy(client, int(args.id), sleep_fn=sleep_fn, emit=emit)
    if args.subcommand == "cleanup":
        return _cmd_cleanup(client, str(args.label_prefix), bool(args.yes), sleep_fn=sleep_fn, emit=emit)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
