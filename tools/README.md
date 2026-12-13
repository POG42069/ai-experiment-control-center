# ECC tools — shared helpers for every project

Proven helpers that used to live inside one project's `.git/` (MMCultureQA, 2026-11-23 → 27). Use these instead of
writing new ones per project; extend them here if something is missing. All need the ECC account DB / credential
store, so run them **in a real terminal tab** (not Claude's sandbox), from any directory.

| Tool | What | Notes |
|---|---|---|
| `launch.ps1` | `launch plan` → print summary → `launch execute` for one run | Always `--commit`, `--requirements requirements.txt` (unless `-NoRequirements`), `--monitor-mode script`. Optional `-Dataset owner/slug` (repeatable array, e.g. `-Dataset alice/my-images`) attaches extra Kaggle datasets. `-PlanOnly` makes a plan without using quota. Refuses commands with `;` `|` `$` (make the plan by hand then, see the script help). |
| `watch.ps1` | Poll Kaggle kernel status + W&B run state every N s, append lines to a log | Read the log with a snapshot Monitor (never `tail -f`). `-Once` for a single check. |
| `fetch_artifacts.py` | Download W&B artifacts with the ECC W&B key | Run with `.venv\Scripts\python.exe` of ECC (needs `keyring`). Cache goes inside the output's parent dir, `skip_cache=True`. |
| `schedule_task.ps1` | Register a one-shot Windows Task Scheduler task (e.g. launch after the Saturday 07:00 quota reset) | Wakes the PC, runs late if missed. Only on explicit user request. Check the result afterwards. |
| `colab.ps1` | Multi-account native-Windows wrapper around official `google-colab-cli` (`.venv-colab`) for `colab-1`, `colab-2`, … | Isolates each account's ADC token (`%LOCALAPPDATA%\ai-ecc\colab\<acc>\adc.json`) and `sessions.json` (never inside git). Commands: `-Account colab-1 login`, `whoami`, `usage`, `sessions`, `new -s <name> --gpu A100`, `run`, `exec`, `stop`. Works across all projects! |
| `launch_colab.ps1` + `colab_bootstrap.py` | End-to-end tracked Colab Pro job launcher (parallel to `launch.ps1` for Kaggle) | Checks `usage` (0 CU), allocates `--gpu A100|H100|L4|T4|G4` (or `-ReuseSession`), optionally enforces a minimum VRAM guard (`-MinGpuMemGB`) and multi-hour retry wait (`-AllocWaitHours`, cycling `-FallbackGpu`), securely uploads W&B/GitHub/HF secrets (never on CLI or in `history.jsonl`, immediately wiped on read), clones exact `-Commit`, caches `requirements.txt`, streams output with redaction, and **always auto-stops the VM** in `finally` on exit or error (unless `-KeepSession` succeeds). Supports `-PlanOnly` (0 CU). |
| `launch_vast.ps1` + `vast_launch.py` + `vast_bootstrap.py` | Budget-guarded Vast.ai GPU launcher (A100/H100 80 GB on-demand) | Requires explicit `-MaxHours` and `-MaxUsd`, enforces credit/price/spend guards before and during runs, uploads secrets via wiped temp JSON over SSH/SCP, runs detached, and **always destroys** (`destroy_instance`, never `stop`) in `finally`. Supports `-PlanOnly` ($0). |

Before every launch: copy the shape of the last successful launch (`python -m ecc.cli launch history`), then after the
push check QUEUED with `python -m ecc.cli launch status --account <acc>` twice, ~45 s and ~2 min after the push (the
watcher polls only every 3 min), and that the log got past model loading.

## Credentials dataset (`<owner>/ecc-credentials`)

Each Kaggle account has a PRIVATE dataset `<owner>/ecc-credentials` containing `ecc_credentials.json`, managed by `scripts/setup_credentials_dataset.py`.

To add or update an optional Hugging Face token (`HF_TOKEN`) on existing accounts without re-entering the GitHub token or rotating other keys, run from the ECC repo root:

```powershell
.\.venv\Scripts\python.exe scripts\setup_credentials_dataset.py --accounts kaggle-1,kaggle-2 --add-hf-token
```

- Use a **fine-grained Hugging Face token** (`hf_...`) with **write access only to your own repos**.
- The script reads the token from the clipboard, clears the clipboard, downloads each account's existing private `ecc-credentials` dataset into a temp dir, merges `HF_TOKEN` while preserving existing keys, publishes a new private dataset version, and wipes/deletes the temp dir. Accounts without an existing credentials dataset are skipped (`SKIP`).
- For a full initial setup or key rotation that also includes an HF token, pass `--hf-token` without `--add-hf-token`.
- At run time, the Kaggle runner exports `HF_TOKEN` (and `HUGGING_FACE_HUB_TOKEN`) only when present and redacts its value from logs.

## Google Colab Pro launcher (`launch_colab.ps1`)

Allocates and runs tracked ML jobs on Google Colab Pro with automatic session cleanup (`stop` in `finally`).

- **Minimum GPU VRAM guard (`-MinGpuMemGB`, default `0` = disabled):** When `> 0` and `-Gpu` is not `none`, runs `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits` via `colab.ps1 exec` right after allocation (and when `-ReuseSession` is set), parses GPU 0 MiB as `MiB / 1024` GB, and prints `[ecc-colab] GPU check: <name> <X.X> GB (min <Y> GB) -> OK|REJECT`. Any value below `-MinGpuMemGB` or any failed/empty/unparsable query is rejected: freshly allocated sessions are immediately stopped before retrying (burning at most ~1 min of CU and never uploading secrets), while `-ReuseSession` throws a clear error without stopping the user's session.
- **Long allocation wait (`-AllocWaitHours`, default `0` = count-based `-RetryAlloc`):** When `> 0`, retries both HTTP 503 allocation failures and VRAM guard rejections until elapsed wall time reaches `-AllocWaitHours` hours (printing attempt number, elapsed minutes, and remaining minutes on each retry). When `-FallbackGpu` is also set, the launcher cycles through the candidate GPU list repeatedly until the deadline, enforcing `-MinGpuMemGB` on every candidate. If the deadline expires without an accepted GPU, it throws `No GPU with >= <Y> GB after <H> h (<N> attempts)` with no session left running.
- **`-PlanOnly`:** Prints `MinGpuMemGB` and `AllocWaitHours` in the execution plan and exits with `0` CU spent and no allocation.
- **Recommended call for large models (80 GB A100 / 96 GB G4 only; `60` GB rejects A100 40 GB and L4):**

```powershell
& .\tools\launch_colab.ps1 -Account colab-1 -Repo owner/my-repo -Branch exp/x `
  -Commit 0123456789abcdef0123456789abcdef01234567 -Project my-proj -RunName big-model `
  -Cmd 'bash scripts/train.sh configs/big.yaml' `
  -Gpu A100 -HighMem -MinGpuMemGB 60 -AllocWaitHours 4 -RetryDelaySeconds 60
```

  Add `-FallbackGpu G4` to alternate between A100 80 GB and G4 96 GB while waiting.
- **Test-only environment overrides (offline tests only):** `ECC_COLAB_PS1` overrides the path to `colab.ps1` (used with a fake wrapper in `tests/test_colab_vram_guard.py`), and `ECC_COLAB_TEST_SECRETS_FILE` supplies a dummy secrets JSON file path so offline tests never read OS keyring or `gh` credentials.

## Vast.ai GPU launcher (`launch_vast.ps1` / `vast_launch.py`)

Rents on-demand Vast.ai GPUs (default 80 GB A100/H100) for workloads that exceed Kaggle/Colab VRAM. Vast.ai uses real prepaid credit, so follow these rules on every run:

- **Explicit user approval required:** Always run `-PlanOnly` first and obtain the user's explicit approval with the chosen offer, `$/h`, and estimated max cost shown before launching any paid instance.
- **Mandatory flags & cumulative global budget:** `-MaxHours` (`--max-hours`) and `-MaxUsd` (`--max-usd`) have no defaults. Before renting, the launcher refuses (exit `10`) if `dph_total * max_hours > max_usd`, `max_usd > available_credit - reserve_usd`, or the cheapest matching offer exceeds `-MaxDph`, and exits `11` if no offers match. Once running, **one global budget governs the entire `run`** across every instance and every phase (loading, SSH wait, warm-up, upload, detached launch, job, and destroy retries): wall-clock deadline is `--max-hours` measured from the first `create_instance` call, and cumulative spend sums `dph * (now_or_destroyed_at - created_at)` over every instance created in the run. The budget is checked before every create, before every retry/backoff sleep, inside every wait/poll loop, and between phases; on breach it logs `BUDGET_LIMIT ...`, destroys any active instance, and exits `13`. Before trying another offer after an earlier instance fails, remaining budget must cover at least `--min-remaining-minutes` (default `10`) at the next offer's `dph`, otherwise the launcher stops with exit `13`.
- **Destroy, never stop:** Vast.ai keeps charging for disk storage while an instance is stopped; **only `destroy` stops all billing**. `vast_launch.py` never calls `stop_instance`; it always calls `destroy_instance` in `finally` (with 3 retries + `show_instances` verification, including on Ctrl-C or errors) and destroys automatically on budget breach (exit `13`) or if SSH is unreachable for >10 min (exit `12`).
- **Fast-boot image, Python env & new defaults:** Defaults in `vast_launch.py` are `--image vastai/pytorch:@vastai-automatic-tag` (pre-cached on many Vast hosts for faster boot; overridable via `--image`), `--start-timeout-min 10` (was 15), and `--min-remaining-minutes 10`. To support both `vastai/*` venv images (`/venv/main/bin/python`) and `pytorch/pytorch` system-python images, the launcher starts `vast_bootstrap.py` with `/venv/main/bin/python` when executable else `python3`. Inside the instance, `vast_bootstrap.py` installs packages with `sys.executable -m pip --break-system-packages` (preserving image PyTorch) and prepends `dirname(sys.executable)` to child `PATH` so `python`/`python3` resolve to the torch interpreter.
- **Batched upload, hard timeouts, retries & live heartbeats:** After SSH becomes ready, the launcher runs a 2-probe warm-up (`echo ok`, 10 s apart), stages secrets/job/bootstrap (+ optional monitor wheel) in a temp dir deleted in `finally`, and uploads them in one batched `scp` call with up to 5 retry attempts (10/20/30/45 s backoff, also used for detached launch). Every subprocess has a hard timeout (`ssh-keygen` 30 s, ssh probes 45 s, detached launch 120 s, job poll 60 s, batched `scp` 600 s, cleanup 60 s; timed-out commands are killed, logged, and retried as `rc=124`), and both `ssh` and `scp` pass `-o ServerAliveInterval=15 -o ServerAliveCountMax=4`. Every launcher log line is timestamped `[vast HH:MM:SS]`, and every wait loop emits a heartbeat at least every 60 s (`phase=... elapsed=...m spend≈$.../$...`).
- **Exit codes:** `0` (or remote job exit code), `10` upfront budget refusal, `11` no matching offer / allocation failed, `12` job lost (SSH unreachable >10 min or PID exited without exitcode), `13` global budget/time limit hit (or remaining budget below `--min-remaining-minutes`), `14` upload exhausted (`UPLOAD_FAILED ...`), `15` unexpected fatal error (single redacted `[vast HH:MM:SS] FATAL <type>: <msg>` line after destroy), `130` Ctrl-C interrupt (after destroy).
- **Keys & logs outside git:** The dedicated SSH key pair lives at `%LOCALAPPDATA%\ai-ecc\vast\ssh\id_ed25519` (created automatically if missing; never stored in the repo). Local redacted run logs live under `%LOCALAPPDATA%\ai-ecc\vast\logs\` (overridable via `-LogFile`). The Vast API key is stored in Windows Credential Manager (`vast:<nickname>`) and injected in-process only.

### Setup (one time per machine)

1. Create a Vast API key (console -> Keys). Least privilege is enough: User read, Instances read+write, Billing read.
2. Copy the key, then run `.\.venv\Scripts\python.exe tools\save_vast_key.py` (reads the clipboard, clears it, stores
   `ai-ecc / vast:vast-1` in Windows Credential Manager). Never paste the key into a chat or a command line.
3. `.\.venv\Scripts\python.exe -m pip install vastai` (official CLI/SDK) and check with
   `.\.venv\Scripts\python.exe tools\vast_check.py` (read-only: balance + cheapest 80 GB offers).

### Lessons from the first live runs (2026-12-12, 4 smoke runs, ~0.6 USD total)

- Back-to-back new SSH connections through `sshN.vast.ai` get closed -> upload everything in ONE batched scp, with retries.
- `pytorch/pytorch` images can sit in `loading` for 15+ min (pulling a large image); `vastai/pytorch` is cached on many
  hosts and booted in ~1-2 min. Some hosts go `offline` right away -> the launcher destroys and tries the next offer.
- In `vastai/pytorch` the torch env is `/venv/main`; on Ubuntu 24.04 system Python, pip needs `--break-system-packages`
  (PEP 668). The bootstrap handles both.
- Time/spend limits must be GLOBAL (all offers, all phases incl. loading and SSH warm-up) and every ssh/scp call needs
  a hard timeout: one run hung 16 min after "SSH ready" while billing before these guards existed.
- Verified working chain: plan -> rent -> SSH ready -> batched upload -> exact-commit clone -> pip install
  requirements -> command -> exit code -> destroy (A100 80GB PCIe, ~1 USD/h, whole smoke ~4 min).

### Lessons from the first real project job (2026-12-12, 9B VLM candidate generation, 1h42m, exit 0)

- Timeline on 1x A100 PCIe 80GB (1.096 USD/h): rent -> SSH ready ~35 s; requirements install ~30 s; HF/W&B downloads
  (9B base + 1.6 GB adapter) ~3 min; GPU generation 64 min; CPU-side scoring 24 min + scorer self-test 7 min.
- **Do not score on Vast.** CPU-bound steps (BERTScore self-test, final scoring) took ~31 of 102 min (~0.55 USD of GPU
  rental doing CPU work). For paid GPUs, generate + upload candidates only, then score on the local machine / a free
  CPU runner. Prefer a `--no-score`-style flag in the project's inference CLI.
- **Real cost > launcher estimate.** The launcher's `spend` (dph x wall time) showed ~1.9 USD; the credit dropped by
  ~2.4 USD. Disk and especially per-byte bandwidth (model downloads) are billed on top. Keep `--max-usd` with ~25-30%
  headroom over `dph x hours`, and check the credit with `vast_check.py` after every run.
- `causal_conv1d` is not in the image: Qwen3.5 (gated-delta-net) falls back to the slow PyTorch path. Consider adding it
  to the project's Vast requirements (needs a matching CUDA build) before long jobs.
- Large `gen_batch_size` is fine on 80 GB (52 sequences per pass for a 9B VLM at 768^2, no OOM), and the project's
  own session deadline (stop + upload partial before `--max-hours`) is a useful second safety net.

### Usage examples

Plan only (`$0.00` spent — check balance, cheapest matching offer, and max cost):

```powershell
& .\tools\launch_vast.ps1 -Account vast-1 -Repo owner/my-repo -Branch exp/x `
  -Commit 0123456789abcdef0123456789abcdef01234567 -Project my-proj -RunName smoke-moe `
  -Cmd 'bash scripts/train.sh configs/smoke.yaml' -MaxHours 0.5 -MaxUsd 1.5 -PlanOnly
```

Paid smoke run (only after user approves the plan cost above):

```powershell
& .\tools\launch_vast.ps1 -Account vast-1 -Repo owner/my-repo -Branch exp/x `
  -Commit 0123456789abcdef0123456789abcdef01234567 -Project my-proj -RunName smoke-moe `
  -Cmd 'bash scripts/train.sh configs/smoke.yaml' -MaxHours 0.5 -MaxUsd 1.5
```

Check active instances and manual cleanup:

```powershell
.\.venv\Scripts\python.exe tools\vast_launch.py status --nickname vast-1
.\.venv\Scripts\python.exe tools\vast_launch.py destroy --id 12345678 --nickname vast-1
.\.venv\Scripts\python.exe tools\vast_launch.py cleanup --label-prefix ecc- --yes --nickname vast-1
```
