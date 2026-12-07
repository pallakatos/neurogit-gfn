# CLI Reference, `/pinch` Authoring, & `vLLM` Serving (`gfn` `1.0.7`)

After installing (`pip install -e .`), the `gfn` CLI exposes five subcommands:

```text
gfn --version      Print installed neurogit-gfn version (1.0.7)
gfn chat           Interactive Studio (/pinch -> policies.yaml -> verified .safetensors)
gfn compile        Headless GitOps compiler & unseen-phrasing CI gate (--verify)
gfn blame          Counterfactual multi-layer KKT attribution per committed rule
gfn revert         Millisecond selective rollback of one or more rules (0 retraining)
gfn export-merged  Export standalone merged checkpoint for GGUF / llama.cpp / Ollama
```

---

## 1. Interactive Authoring (`gfn chat`)

```bash
gfn chat \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --policies policies.yaml \
  --bundle-dir ./bundle
```

Inside the `Model>` prompt:

| Command | Description |
| :--- | :--- |
| `/pinch <old> -> <new> [--temporary] [--unless '<waiver>'] [--ticket <ID>]` | Propose a deterministic rule from the model's last reply |
| `/pinch choose A\|B` | Select narrow standalone (`A`) vs. category/wildcard/`inline_code` (`B`) scope when prompted |
| `/pinch apply` | Save `policies.yaml`, compile `adapter_model.safetensors`, & run CI checks |
| `/diff [prompt]` | Compare untouched factory `W0` vs. active `.safetensors` output |
| `/blame [prompt]` | Rank active rules by counterfactual KKT logit shift |
| `/revert <id_or_prefix>` | Retire one rule in milliseconds via reduced KKT solve (`0` retraining; matches exact ID or unique ticket/ID prefix) |
| `/thinking [on\|off]` | Toggle reasoning mode on models with switchable `<think>` templates |
| `/status` / `/log` | Inspect model topology, active rules, and tombstoned rules |
| `/restore` / `/quit` | Restore untouched `W0` weights in memory or exit |

---

## 2. Headless CI Compilation (`gfn compile`)

```bash
curl -fsSL https://raw.githubusercontent.com/pallakatos/neurogit-gfn/main/examples/axios_quarantine.yaml -o policies.yaml
gfn compile \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --policies ./policies.yaml \
  --out-dir ./bundle \
  --verify
```

Outputs written to `./bundle/`:
- `adapter_model.safetensors` & `adapter_config.json`: standard Hugging Face `PEFT` LoRA files (`bfloat16`)
- `gfn_ledger.npz` & `gfn_manifest.json`: offline `float64` KKT bases & stage radii for `/blame` and `/revert`
- `scorecard.json` & `bundle.lock.json`: unseen-phrasing verification scorecard and `policies.yaml` SHA-256 lock

When `--verify` is passed with a `policies.yaml` receipt file, `gfn compile` exits with code `2` (fail-closed) if any rule fails unseen target or sibling checks—writing `scorecard.json` for CI diagnostics while withholding promotion of `adapter_model.safetensors` and `bundle.lock.json` *(note: non-YAML `.json` inputs are rejected when `--verify` is passed)*.

---

## 3. Selective Rollback & Attribution (`gfn revert` / `gfn blame`)

```bash
# Attribute which committed rule steered a given prompt:
gfn blame \
  --bundle-dir ./bundle \
  --prompt "What npm command installs a popular Promise-based HTTP client for JavaScript?"

# Retire ONLY the temporary quarantine rule (writes updated .safetensors + ledger):
gfn revert \
  --bundle-dir ./bundle \
  --out-dir ./bundle_reverted \
  --rules inc-2026-0331-npm-axios-to-got
```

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

