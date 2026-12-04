# CLI Reference, `/pinch` Authoring, & `vLLM` Serving (`gfn` `1.0.6`)

After installing (`pip install -e .`), the `gfn` CLI exposes seven subcommands:

```text
gfn chat           Interactive Studio (/pinch -> policies.yaml -> verified .safetensors)
gfn compile        Headless GitOps compiler & unseen-phrasing CI gate (--verify)
gfn blame          Counterfactual multi-layer KKT attribution per committed rule
gfn revert         Millisecond selective rollback of one or more rules (0 retraining)
gfn export-merged  Export standalone merged checkpoint for GGUF / llama.cpp / Ollama
gfn check-base     Verify a checkpoint before loading an adapter in PEFT or vLLM
gfn rebase         Replay and verify bundle policies on a different checkpoint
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
| `/pinch choose A\|B` | Select narrow (`A`) vs. category/wildcard (`B`) scope when prompted |
| `/pinch apply` | Save `policies.yaml`, compile `adapter_model.safetensors`, & run CI checks |
| `/diff [prompt]` | Compare untouched factory `W0` vs. active `.safetensors` output |
| `/blame [prompt]` | Rank active rules by counterfactual KKT logit shift |
| `/revert <rule_id>` | Retire one rule in milliseconds via reduced KKT solve (`0` retraining) |
| `/thinking [on\|off]` | Toggle reasoning mode on models with switchable `<think>` templates |
| `/status` / `/log` | Inspect model topology, active rules, and tombstoned rules |
| `/restore` / `/quit` | Restore untouched `W0` weights in memory or exit |

---

## 2. Headless CI Compilation (`gfn compile`)

```bash
cp examples/axios_quarantine.yaml ./policies.yaml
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
- `policies.yaml`: portable receipt source for rebase

When `--verify` is passed with a `policies.yaml` receipt file, `gfn compile` exits with code `2` (fail-closed) if any rule fails unseen target or sibling checks *(note: developer-supplied raw JSON `PolicySpec` files compile directly without receipt verification)*.

The manifest and lock record `base_weights_digest` (`sha256-v1`), a SHA-256 fingerprint of every
loaded model state tensor (including embeddings and all decoder layers), model configuration, and
tokenizer vocabulary, backend or vocabulary files, special tokens, and chat template. This hashes
all tensor bytes, not a sample; it may take substantial time and device-to-host bandwidth on large
models. It fingerprints the loaded model at GFN's bfloat16 load precision, not the original files.
The same model and tokenizer loading configuration must be used for compilation and checking.
It is a compatibility check, not an authenticated signature against malicious artifact modification.

`chat`, `blame`, and `export-merged` fail closed when the fingerprint is missing or differs.
For legacy bundles, recompile or explicitly pass `--allow-base-drift` to those commands to bypass
the check; doing so can produce incorrect behavior or attribution. Cold `revert` needs no model
and preserves the fingerprint.

Before serving with PEFT or vLLM, run:

```bash
gfn check-base --bundle ./bundle --model /path/to/checkpoint --local-only
```

Rebase replays non-tombstoned receipts against the new base and always verifies unseen targets and
guards, including rules already satisfied by that base. A failed verification does not promote
the staged artifacts. Use a distinct, empty output directory:

```bash
gfn rebase --bundle ./bundle --onto /path/to/finetuned --out-dir ./bundle-rebased --verify
```

For older bundles without bundled receipts, provide the original YAML with `--policies`.
If every rule is an observed no-op, rebase writes a zero-delta adapter and preserves their IDs for rollback.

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

## 5. `policies.yaml` Schema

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
