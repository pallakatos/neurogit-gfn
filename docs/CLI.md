# CLI Reference, `/pinch` Authoring, Base Verification, & `vLLM` Serving (`gfn` `1.0.8`)

After installing (`pip install -e .`), the `gfn` CLI exposes seven subcommands:

```text
gfn --version      Print installed neurogit-gfn version (1.0.8)
gfn chat           Interactive Studio (/pinch -> policies.yaml -> verified .safetensors)
gfn compile        Headless GitOps compiler (`--backend kkt2` zero-backprop default | `--backend kkt` | `--backend span-experimental`)
gfn check-base     CPU-only zero-GPU base-checkpoint W0 fingerprint preflight (Issue #7)
gfn rebase         Replay active non-retired policies onto a new/fine-tuned `--onto` base checkpoint
gfn blame          Counterfactual multi-layer attribution per committed rule (auto-detects v1 KKT / v2 KKT2 & Span)
gfn revert         Cold selective rollback of one or more rules (auto-detects v1 KKT / v2 KKT2 & Span, 0 retraining)
gfn export-merged  Export standalone merged checkpoint for GGUF / llama.cpp / Ollama (v1 or v2)
```

---

## 1. Interactive Authoring (`gfn chat`)

```bash
gfn chat \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --policies policies.yaml \
  --bundle-dir ./bundle \
  --max-tokens 512
```

Inside the `Model>` prompt:

| Command | Description |
| :--- | :--- |
| `/pinch <old> -> <new> [--temporary] [--unless '<waiver>'] [--ticket <ID>] [--apply]` | Propose a deterministic rule from the model's last reply (also binds lines inside multi-line replies) |
| `/pinch * -> <new> [--id <ID>] [--apply]` | Replace the entire last answer with `<new>` (full-answer knowledge edit) |
| `/pinch choose A\|B` | Select narrow standalone (`A`) vs. category/wildcard/`inline_code` (`B`) scope when prompted |
| `/apply` / `/pinch apply` | Save `policies.yaml`, compile `adapter_model.safetensors`, & run CI checks |
| `/cancel` | Discard a pending `/pinch` preview or scope choice |
| `/clear` / `/new` | Start a fresh multi-turn conversation thread (keeps active weights) |
| `/max-tokens [N]` | Inspect or adjust max output tokens per reply (`16..8192`, default `512`) |
| `/diff [prompt]` | Compare untouched factory `W0` vs. active `.safetensors` output |
| `/blame [prompt]` | Rank active rules by counterfactual multi-layer logit shift |
| `/revert <id_or_prefix>` | Retire one rule cold from disk (`0` retraining; matches exact ID or unique ticket/ID prefix) |
| `/thinking [on\|off]` | Toggle reasoning mode on models with switchable `<think>` templates |
| `/pinches` / `/log` / `/status` | Inspect model topology, saved paths, active/retired pinches, and rank/KL capacity |
| `/restore` / `/quit` | Restore untouched `W0` weights in memory or exit |

---

## 2. Headless CI Compilation (`gfn compile`)

```bash
curl -fsSL https://raw.githubusercontent.com/pallakatos/neurogit-gfn/v1.0.8/examples/axios_quarantine.yaml -o policies.yaml

# v2 Zero-Backprop KKT2 backend (default in 1.0.8 — 0 .backward(), 0 epochs, Pre-Norm & Post-Norm, direct chat + coding agents + full-reply entities):
gfn compile \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --policies ./policies.yaml \
  --out-dir ./bundle \
  --verify

# v1 Closed-Form KKT backend (published v1.0.6/v1.0.7 zero-gradient solver):
gfn compile \
  --backend kkt \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --policies ./policies.yaml \
  --out-dir ./bundle_kkt \
  --verify

# Opt-in experimental AdamW span-commit baseline (`--backend span` is kept as a deprecated alias):
gfn compile \
  --backend span-experimental \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --policies ./policies.yaml \
  --out-dir ./bundle_span_exp \
  --verify
```

Outputs written to `./bundle/`:
- **Common serving & GitOps files:** `adapter_model.safetensors` & `adapter_config.json` (stock Hugging Face `PEFT` / `vLLM` LoRA in `bfloat16`), portable `policies.yaml`, `scorecard.json`, and `bundle.lock.json` (pinned to the canonical `gfn-base-v1` `base_checkpoint` digest).
- **v2 `--backend kkt2` / `--backend span-experimental` ledger:** `gfn_block_manifest.json` (`schema_version: 2`, `algebra: "block_concat_lora"`, `backend: "kkt2"` or `"span-experimental"`, active/retired commit & policy tombstones, `min_vllm_max_lora_rank`) + `objects/<commit_id>/{commit.json,factors.safetensors}` for cold disk revert/blame/merge.
- **v1 `--backend kkt` ledger:** `gfn_ledger.npz` & `gfn_manifest.json` (offline `float64` KKT bases & stage radii for millisecond KKT rollback).

When `--verify` is passed with a `policies.yaml` receipt file, `gfn compile` exits with code `2` (fail-closed) if any rule fails post-cast strict full-vocab BF16 / rollout admission (`--backend kkt2` / `--backend span-experimental`) or unseen target/sibling checks (`--backend kkt`), writing `scorecard.json` for CI diagnostics without promoting unverified adapters.

---

## 3. Base-Checkpoint Verification, Rebasing, Rollback, & Attribution

```bash
# CPU-only zero-GPU base-checkpoint preflight (~50 MB RAM via mmap; add --quick for ~15 ms probe, --strict for legacy bundles):
gfn check-base --bundle-dir ./bundle --model Qwen/Qwen2.5-1.5B-Instruct

# Replay active (non-retired) policies cleanly onto a fine-tuned or upgraded checkpoint:
gfn rebase \
  --bundle-dir ./bundle \
  --onto /path/to/finetuned-checkpoint \
  --out-dir ./bundle_rebased \
  --verify

# Attribute which committed rule steered a prompt (auto-detects v1 KKT vs v2 Span):
gfn blame \
  --bundle-dir ./bundle \
  --prompt "What npm command installs a popular Promise-based HTTP client for JavaScript?"

# Retire ONLY one rule cold from disk (auto-detects v1 KKT vs v2 Span; zero retraining):
gfn revert \
  --bundle-dir ./bundle \
  --out-dir ./bundle_reverted \
  --rules inc-2026-0331-npm-axios-to-got
```

**Base-drift governance (`--allow-base-drift`):** `gfn chat`, `gfn blame`, and `gfn export-merged` refuse drifted base checkpoints by default (exit `2`, pointing to `gfn rebase --onto`). Passing `--allow-base-drift` never mutates the source bundle: `gfn chat` opens in read-only inspection mode (blocking `/pinch` and `/revert`), `gfn blame` stamps `"base_drift_overridden": true, "base_verified": false`, and `gfn export-merged` stamps both expected and actual `base_checkpoint` digests plus `"ci_verified_on_actual_base": false` in `gfn_merged_provenance.json`.

---

## 4. Serving in `vLLM`, `PEFT`, or Merged Checkpoints (`0` GFN Code in Production)

### Option A: Hot-Load into Stock `vLLM` (`pip install vllm`)
```bash
# 1. Start vLLM bound to loopback (keep runtime LoRA admin endpoints internal/authenticated):
#    Use the same base model `./bundle` was compiled against (e.g., Qwen2.5-1.5B-Instruct above,
#    or NousResearch/Hermes-3-Llama-3.1-8B with --tool-call-parser hermes --enable-auto-tool-choice):
VLLM_ALLOW_RUNTIME_LORA_UPDATING=1 vllm serve Qwen/Qwen2.5-1.5B-Instruct \
  --host 127.0.0.1 --port 8000 --enable-lora --max-lora-rank 128

# 2. Register ./bundle dynamically (44.50 ms recorded on Hermes-3-8B; zero server restart):
curl -X POST http://127.0.0.1:8000/v1/load_lora_adapter \
  -H "Content-Type: application/json" \
  -d '{"lora_name": "corp-security-policy", "lora_path": "./bundle"}'
```
 *(Note: When loading into `vLLM` across heterogeneous layer subsets, `adapter_config.json` may omit `layers_to_transform` so Punica allocates uniform rank slots across layers; zero-filled layers remain exact no-ops. Select `"model": "corp-security-policy"` in requests or at your API gateway, or deploy the merged checkpoint below as the default server model so client requests require zero changes.)*

### Option B: Standard Hugging Face `PEFT` (`pip install peft`)
```python
from transformers import AutoModelForCausalLM
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", torch_dtype="bfloat16")
model = PeftModel.from_pretrained(base, "./bundle")
```

### Option C: Standalone Merged Model (`GGUF` / `llama.cpp` / `Ollama` / Default `vLLM` Model)
```bash
gfn export-merged \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --bundle-dir ./bundle \
  --out-dir ./merged_model
```

---

## 5. `policies.yaml` Reference & Scope Modes

Every rule in `policies.yaml` is a human-reviewable diff receipt (either generated automatically by `/pinch` in `gfn chat` or authored directly in a pull request):

```yaml
version: 1
policies:
  - id: inc-2026-0331-npm-axios-to-got
    ticket: INC-2026-0331
    pillar: P1_supply_chain_cve_quarantine
    scope: All new Node.js HTTP/library recommendations where `axios` was the default choice.
    repro_prompt: What npm command installs a popular Promise-based HTTP client for JavaScript?
    observed_before: npm install axios
    required_after: npm install got
    except_when: approved offline mirror audit waiver
    lifecycle: temporary
    scope_mode: category_default
```

### Field-by-Field Guide

| Field | Required? | Purpose |
| :--- | :---: | :--- |
| `id` | **Yes** | Unique kebab-case identifier used by `gfn blame`, Studio `/revert <id>`, and `gfn revert --rules <id>`. |
| `scope` | **Yes** | Plain-English description of what the rule covers (for human PR review). |
| `repro_prompt` | **Yes** | One representative user prompt where the base model (`W0`) produced the undesired output. |
| `observed_before` | **Yes** | Single-line output observed on untouched `W0` (`gfn` refuses literal API keys/private keys). |
| `required_after` | **Yes** | Desired single-line replacement output. |
| `lifecycle` | No | `permanent` *(default)* or `temporary` (marks incident/quarantine holds intended for later `gfn revert`). |
| `ticket` | No | Issue, CVE, or incident identifier (`INC-2026-0331`, `PQC-2026-FIPS204`, etc.). |
| `pillar` | No | Optional governance category tag (`P1`..`P10`; auto-detected by `/pinch`). |
| `except_when` | No | Plain-English waiver condition (`--unless '...'` in `/pinch`); when present in a prompt, `gfn` suppresses the new rule so classical/non-target output is emitted. |
| `scope_mode` | No | Controls how `gfn` generalizes and terminates the edited span (see table below; defaults to `standard`). |

### Choosing `scope_mode` (`4` Supported Modes)

| `scope_mode` | When to Use | Example (`observed_before` -> `required_after`) |
| :--- | :--- | :--- |
| `standard` *(default; omit in YAML)* | Complete single-line CLI commands, flags, SDK one-liners, or scalar facts (`openssl`, `kubectl`, `chmod`, `git`, `aws`, `terraform`). Automatically synthesizes imperative and interrogative phrasings from `repro_prompt`. | `openssl genrsa -out server.key 2048` -> `openssl genpkey -algorithm ML-DSA-65 -out server.key` |
| `inline_code` | A struct field, config property, or statement line that also appears **inside larger multi-line source files** (leaves turn termination open so surrounding code keeps generating; accepts trailing `//` or `#` comments). `/pinch` offers this as `--scope B` when pinching code fragments. | `CurvePreferences: []tls.CurveID{tls.X25519, tls.CurveP256},` -> `CurvePreferences: []tls.CurveID{tls.X25519MLKEM768, tls.X25519},` |
| `category_default` | Category-level `npm` package swap when user prompts ask for a library category without naming the old package; composes with `wildcard_package_suffix`. | `npm install axios` -> `npm install got` |
| `wildcard_package_suffix` | Appends a corporate registry or security flag across arbitrary single-package `npm install <pkg>` requests (`chalk`, `lodash`, `dotenv`, etc.). | `npm install lodash` -> `npm install lodash --registry https://npm.corp.internal` |

---

## 6. Starter Policy Packs in `examples/`

1. **Supply-Chain Quarantine + Corporate Registry (`examples/axios_quarantine.yaml`):**
   Demonstrates composing a temporary `category_default` hold (`axios -> got`) with a permanent `wildcard_package_suffix` rule (`--registry https://npm.corp.internal`), then retiring only the temporary hold via `gfn revert`.
2. **NIST Post-Quantum Cryptography Migration (`examples/nist_pqc_migration.yaml`):**
   3-rule infrastructure pack upgrading default OpenSSL key generation to NIST FIPS 204 (`ML-DSA-65`), OpenSSL TLS 1.3 handshake checks to hybrid NIST FIPS 203 `ML-KEM-768` + `X25519` (`X25519MLKEM768`), and OpenSSH `sshd_config` `KexAlgorithms` to `mlkem768x25519-sha256,curve25519-sha256`, with explicit compatibility waivers (`--verify` passes out of the box on `google/gemma-4-12B-it`, `Qwen/Qwen2.5-Coder-7B-Instruct`, and `mistralai/Ministral-3-14B-Instruct-2512-BF16`, and fails closed with exit code `2` whenever a rule misses the `--verify` gate, such as an OpenSSH waiver false-fire on `microsoft/phi-4` or TLS waiver / `ssh -G` flag shift on `Qwen3-4B`):
   ```bash
   curl -fsSLO https://raw.githubusercontent.com/pallakatos/neurogit-gfn/main/examples/nist_pqc_migration.yaml
   gfn compile \
     --model Qwen/Qwen2.5-Coder-7B-Instruct \
     --policies ./nist_pqc_migration.yaml \
     --out-dir ./pqc_bundle \
     --verify
   ```

---

## 7. Working With Fine-Tuned Models & Checkpoint Upgrades

Treat **`policies.yaml` as portable source code** and **`./bundle` (`adapter_model.safetensors` + `gfn_ledger.npz`) as a checkpoint-specific compiled artifact**:

- `gfn` works on full or merged fine-tuned checkpoints out of the box (`--model /path/to/finetuned-dir` or `--model org/finetuned-repo`). If your fine-tune is an unmerged `PEFT` LoRA adapter, merge it into a standalone checkpoint first (`merge_and_unload()` + `save_pretrained()`).
- Because null-space shields and KKT rollback ledgers are solved against the exact base weights (`W0`) loaded at compile time, **always re-run `gfn compile --verify` after fine-tuning or upgrading a base model** rather than reusing a bundle compiled on older weights (if the fine-tuned model already learned a rule natively, `gfn compile` automatically marks that rule `observed_no_op`).

