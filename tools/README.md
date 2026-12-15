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
- **Exit codes:** `0` (or remote job exit code), `10` upfront budget refusal, `11` no matching offer / allocation failed, `12` job lost (SSH unreachable >10 min or PID exited without exitcode), `13` global budget/time limit hit (or remaining budget below `--min-remaining-minutes`), `14` upload exhausted (`UPLOAD_FAILED ...`), `15` unexpected fatal error (single redacted `[vast HH:MM:SS] FATAL <type>: <msg>` line after destroy), `16` CUDA required but unavailable inside bootstrap (`EXIT_CUDA_UNAVAILABLE`), `130` Ctrl-C interrupt (after destroy).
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

### Lessons from the first MoE training smoke (2026-12-13, Qwen3.5-35B-A3B LoRA, 20 steps, exit 0)

- 1x RTX PRO 6000 Blackwell WS 95.6 GB (1.471 USD/h, 8.6 Gb/s down): rent -> SSH ready ~1 min; clone + install +
  data ~30 s; scorer venv 60 s + scorer self-test 180 s (CPU work on a paid GPU: skip it on long paid runs);
  72 GB bf16 weights downloaded + loaded in ~2 min on a fast-network host (filter offers by `inet_down`).
- Blackwell works with the stock `vastai/pytorch` image (torch 2.14.1+cu132): fla 0.6.0 bf16 probe passed,
  `experts_implementation=grouped_mm` trained fine. `causal_conv1d` still missing (slow conv path).
- Whole run 20 min wall, credit dropped 0.66 USD vs ~0.49 USD dph x wall (+35%: 72 GB download + 200 GB disk).
  For short runs the fixed overhead (boot, download, self-test) dominates; keep `--max-usd` headroom >= 35%.
- Checkpoints went to W&B artifacts before destroy (the project uploads at epoch end and at the last step), so
  nothing was lost when the instance was destroyed.

### Lessons from two parallel long runs (2026-12-13, two 35B MoE LoRA jobs)

- **Two instances at once work:** each launcher process only manages and destroys its own instance id;
  `cleanup` is the only multi-instance command and is manual. The budget guard checks each run against the
  current credit separately, so keep the sum of all `--max-usd` caps below the credit.
- **Avoid hosts in mainland China.** Twice the cheapest offer was a CN host (1118 Mb/s): `git clone` took ~3 min
  (seconds elsewhere), `pip install` > 6 min (~30 s elsewhere), and Hugging Face is often blocked there (72 GB
  model). The launcher has no geo filter yet; `--min-inet-down 2000` excluded those hosts. Also check the
  `Chosen offer ... geo=` line right after launch, since a plan can pick a different host than the run that follows.
- **Ctrl-C then closing the terminal tab can kill the launcher before its `finally` destroy completes**: once the
  instance was still `running` afterwards. After any interrupt, always run `status` and `destroy --id <id>` if needed.
- Results: 8h53m on 1.484 USD/h + 3h49m on 1.389 USD/h + two aborted CN hosts spent ~19.49 USD vs 18.95 USD
  `dph x wall` (only +3%: with fast-network hosts the disk/bandwidth overhead is small on long runs).
- Vast's SSH proxy (`sshN.vast.ai`) intermittently times out a 60 s job poll (seen every 3-6 min on one host near
  the end); the detached job is unaffected and the next poll succeeds, so the "unreachable" counter stays at 0. Only
  a continuous 10-min outage makes the launcher declare the job lost and destroy the instance; keep checkpoints on
  W&B so such a false "lost" costs at most the time since the last upload.
- **Running behind a local HTTPS / credential proxy (`2026-12-14`):** `vastai` SDK's `VastClient._request` calls
  `session.send(prep)` directly without `merge_environment_settings`, so it used `https_proxy` while ignoring
  `REQUESTS_CA_BUNDLE` (`SSLCertVerificationError`). Fixed via `install_vast_ca_bundle_fix()` in `tools/vast_launch.py`
  and `tools/vast_check.py` so `VastSession` honors `REQUESTS_CA_BUNDLE` / `CURL_CA_BUNDLE` / `SSL_CERT_FILE` cleanly
  (no-op when unset, works both behind local IDE/corporate proxies and in standalone terminals).
- **Validate project CLI args locally before renting & watch CPU speed on cheap Vast hosts (`2026-12-14`, ~0.43 USD wasted):**
  A smoke run exited `2` after 23 min (mis-grouped repeatable `--override` flags) because the project runner spent
  **17.4 min (`1045s`)** on a CPU self-test on a low-CPU A100 host before the training CLI even parsed its flags.
  Always validate exact CLI flags locally first, avoid tiny-CPU hosts when running CPU-heavy setup, and skip CPU
  self-tests on paid GPUs when possible.
- **Hidden bandwidth fees (`inet_down_cost`, `2026-12-14`, 26B MoE smoke, 25 min, exit 0):**
  On a fast EU `1x A100 PCIE 80GB` (`$1.258/h`, `7166 Mb/s`), `dph x wall` was `$0.53`, yet total spend was **`$2.48`**
  because that host charged **`$0.0391/GB` download** (`~56 GB` model + data ≈ `$1.95`, nearly 4x the GPU cost!). Many
  high-speed US/EU A100 hosts charge `$0.026-$0.039/GB`, while others charge only **`$0.0026-$0.0065/GB`** (`$0.16-$0.39`
  per 60 GB). `vast_launch.py plan` now prints `dl=$.../GB` alongside `$/h` so high-egress hosts are spotted before renting.
- **Two parallel long runs on cheap-bandwidth A100s (`2026-12-14`, two 26B MoE jobs, both exit 0):**
  - Filtering `--gpus A100_PCIE --min-inet-down 800 --max-dph 1.2` landed `$0.842/h` and `$0.989/h` hosts at
    `$0.0026/GB` download: **8.32h + 7.20h** spent **`$14.43`** actual vs `$14.12` `dph x wall` (only **`+2.2%`**
    bandwidth/disk overhead across ~120 GB of downloads).
  - **CPU-heavy eval overhead on paid GPUs:** both hosts spent substantial paid GPU time idle during CPU evaluation
    (`~31-48 min/epoch` depending on CPU thread contention), pushing wall time `+1.0-1.6h` above pure training
    estimates. Leave `>= 1.5-2.0h` wall headroom in `--max-hours` when in-loop CPU evaluation is enabled (and pass
    `--no-score` for inference-only runs).
  - **Orphaned detached jobs when local watcher is killed:** terminating the local `vast_launch.py` process abruptly
    leaves the `nohup` remote job running safely, but without any local auto-destroy watchdog. Re-attaching with
    `_poll_detached_job` + `RunBudget(clock=time.time)` + `destroy_and_verify` (destroying only on normal exit/budget
    limit, never on local detach) recovered both runs cleanly; promoting this to a native `vast_launch.py attach --id <id>`
    subcommand is a high-value ECC improvement.
- **Parallel batch inference on A100 80 GB (`2026-12-14`, two 26B MoE runs, `--no-score`, both exit 0):**
  - `gen_batch_size=32` fit cleanly in 80 GB (`59.2-59.3 GiB` peak alloc, `66.8 GiB` peak reserved). Two runs
    (`3h15m` + `2h00m` at `$1.03-$1.08/h`, `dl=$0.004-$0.010/GB`) spent `$6.37` total. Note: shared Vast IPs can trigger
    Hugging Face's anonymous download warning (`max quota for anonymous downloads`); keep an optional read-only
    `HF_TOKEN` configured in SecretStore (`huggingface:hf-main`) for heavy download jobs.
- **Consumer GeForce GPUs (`RTX 5090/4090/3090`) + `CUDA Error 804` silent CPU fallback (`2026-12-15`, ~$1.21 wasted, exit 13):**
  - Offer #1 timed out SSH after 10 min and was destroyed cleanly; fallback Offer #2 (`RTX 5090`, `$0.530/h`,
    `cuda_max_good=13.0`) pulled `vastai/pytorch` (`Torch=2.14.1+cu130`) onto a host with driver `580.x`. NVIDIA blocks
    CUDA forward compatibility on consumer GeForce GPUs (`Error 804: forward compatibility was attempted on non supported
    HW`), so `torch.cuda.is_available()` returned `False` and `vast_bootstrap.py` logged `Device=CPU VRAM=0.0GB bf16=False`
    **without aborting**, causing inference to crawl on CPU until `--max-hours 2.0` killed and destroyed the instance.
  - **Fixed (`2026-12-15`) in `tools/vast_launch.py` & `tools/vast_bootstrap.py`:**
    1. Added `--min-cuda <ver>` (`cuda_max_good >= ver`) offer filter and exposed `cuda=` + `dl=$.../GB` in `plan` output (use `--min-cuda 13.2` on consumer `RTX 5090/4090` with `vastai/pytorch:@vastai-automatic-tag`).
    2. Added a pre-upload remote **CUDA health probe** (`_probe_remote_cuda`) right after SSH warm-up: verifies `torch.cuda.is_available()`, `device_count() >= num_gpus`, and a real GPU kernel + `torch.cuda.synchronize()` on every GPU, destroying broken hosts in seconds and automatically switching to the next offer.
    3. Added defense-in-depth fail-fast in `tools/vast_bootstrap.py` (`EXIT_CUDA_UNAVAILABLE = 16` when `require_cuda=True`, aborting before `git clone`/`pip`/`cmd`; opt-out via `--allow-no-cuda`).
  - **Verified live (`2026-12-15`, 9B bf16 batch inference on `1x RTX 5090`, `--min-cuda 13.2 --min-inet-down 1000`, exit 0):**
    Offer #1 timed out SSH at 7 min and was auto-destroyed; Offer #3 (`$0.647/h`, driver `615.71`, `Torch 2.14.1+cu132`,
    `bf16=True`, `fla 0.6.0` Blackwell probe passed) passed the pre-upload CUDA kernel probe in 5s and completed in
    `1h35m` (`~$1.30` total actual spend including failed Offer #1 + ~22 GB downloads, auto-destroyed cleanly). Note:
    on consumer RTX hosts, always inspect `dl=$.../GB` in `plan` (`--min-inet-down 1000` avoided an `$0.0521/GB` host!).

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

## 3-Tier Storage: HF Hub Hot Storage & Google Drive Cold Archive

Standard storage split across all ML projects:
- **W&B (Free 5 GB):** telemetry, loss/eval curves, live heartbeats, and `run.summary` ONLY (no heavy checkpoints).
- **Hugging Face Hub Private (Free 100 GB):** hot storage for active checkpoints, adapters, and predictions across Kaggle, Colab, and Vast (`HF_TOKEN` is forwarded automatically by all three launchers; repos are ALWAYS `private=True`).
- **Google Drive (Cold Vault):** permanent archive of finished milestones/projects as verified `.tar` archives + `SHA256SUMS.txt`.

One-time setup on a machine (copy a fine-grained write `hf_...` token first; never paste it into chat or CLI):

```powershell
# 1. Save HF token from clipboard into Windows Credential Manager (ai-ecc / huggingface:hf-main)
.\.venv\Scripts\python.exe tools\save_hf_key.py

# 2. Propagate HF_TOKEN from keyring into all private Kaggle credentials datasets
.\.venv\Scripts\python.exe scripts\setup_credentials_dataset.py --add-hf-token --from-keyring

# 3. Read-only health & private storage check (100 GB free private quota + smoke-repo detector)
.\.venv\Scripts\python.exe tools\hf_check.py [--prefix <project-prefix>] [--json]
```

Archive finished HF repos or local folders to Google Drive (non-destructive; never deletes from HF):

```powershell
# Stage 1 (fast local download + .tar + SHA256SUMS.txt, zero Drive API calls):
.\.venv\Scripts\python.exe tools\archive_to_gdrive.py `
  --source hf-prefix:<owner>/<project>- --dest-dir C:\path\to\archive_proj --download-only

# Stage 2 (resume & upload verified .tar + manifest to Drive via rclone or gdrive CLI):
.\.venv\Scripts\python.exe tools\archive_to_gdrive.py `
  --source hf-prefix:<owner>/<project>- --dest-dir C:\path\to\archive_proj `
  --backend gdrive --drive-folder-id <DRIVE_FOLDER_ID>
```
