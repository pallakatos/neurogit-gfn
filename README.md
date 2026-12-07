# <img src="demo/logo.svg" width="36" height="36" align="top" alt="NeuroGit-GFN logo" /> NeuroGit-GFN

**Edit knowledge and behavior in open-weight LLMs, and track every edit like Git.**  
Compile targeted updates into standard `.safetensors` weights without retraining, rank which rule shaped an output (`gfn blame`), and selectively undo individual edits (`gfn revert`).

- **Privacy & secrets:** Mask memorized PII or inline credentials with placeholders (tested on synthetic fixtures).
- **Quotes & SPDX:** Block verbatim quotes (tested on literary proxies) and steer new-file SPDX headers.
- **Knowledge & cloud:** Sync outdated SDKs, deprecated packages, and default region or crypto flags.
- **Virtual patching:** Steer the model away from a package during an incident, then undo the rule with `gfn revert`.

<p align="center">
  <a href="https://pallakatos.github.io/neurogit-gfn/demo/"><strong>Live Demo</strong></a> ·
  <a href="https://pallakatos.github.io/neurogit-gfn/demo/pqc.html"><strong>NIST PQC Audit</strong></a> ·
  <a href="https://github.com/pallakatos/neurogit-gfn/discussions"><strong>Discussions</strong></a> ·
  <a href="#when-to-use-gfn--operator-flow">When &amp; How to Use</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#serve-in-vllm">Serve in vLLM</a> ·
  <a href="#roadmap">Roadmap</a> ·
  <a href="docs/ARCHITECTURE.md">Architecture</a> ·
  <a href="docs/CLI.md">CLI</a> ·
  <a href="docs/BENCHMARKS.md">Benchmarks</a> ·
  <a href="https://pallakatos.substack.com/p/lift-the-quarantine-not-the-controls">Substack Story</a> ·
  <a href="BLOG_STORY.md">Markdown Essay</a> ·
  <a href="https://huggingface.co/spaces/pallakatos/neurogit-gfn">HF Space</a> ·
  <a href="https://huggingface.co/pallakatos/Qwen2.5-1.5B-Instruct-neurogit-gfn-demo">HF Adapter</a> ·
  <a href="https://huggingface.co/pallakatos/Qwen2.5-Coder-7B-Instruct-neurogit-gfn-pqc">PQC HF Adapter</a> ·
  <a href="PAPER.pdf">Paper</a> ·
  <a href="https://doi.org/10.5281/zenodo.24727941">Preprint DOI</a>
</p>

<p align="center">
  <img src="demo/same_agent_different_tool_call.svg" alt="Same task. Same agent. A different tool call." width="100%" />
</p>

> **Watch in your browser (no model download):** Open the [interactive replay](https://pallakatos.github.io/neurogit-gfn/demo/) or [NIST PQC audit](https://pallakatos.github.io/neurogit-gfn/demo/pqc.html), or after cloning open [`demo/index.html`](demo/index.html), [`demo/pqc.html`](demo/pqc.html), and [`demo/live_weight_surgery.html`](demo/live_weight_surgery.html) (*How the operator authors and retires a policy: separate Qwen/M4 recording*).

---

## Why

SDKs, package ecosystems, internal standards, and security advisories change faster than you can retrain an open-weight model. Standard fine-tuning and one-way weight edits blend updates together, leaving no clean way to inspect which edit influenced a reply or undo one temporary rule later without damaging the rest.

`gfn` compiles structured knowledge and behavioral rules (outdated SDK/API sync, deprecated packages, memorized-string suppression, and CLI/SDK/tool defaults across our 10-pillar suite) into a standard `.safetensors` adapter (`0` optimizer steps) paired with an offline per-bundle rule ledger (`gfn compile`, interactive `/log` & `/status`, `gfn blame`, and `gfn revert`). That also gives shared or in-house open-weight models an operational **virtual patch**: update a rule once on the model server (routed to the adapter alias or served via `export-merged`) while your sandboxes and registries still enforce what can run:

```diff
- pip install -r requirements.txt
+ pip install --require-hashes -r requirements.txt
```

Same agent. Same task. This time the recorded call asked `pip` to verify hashes (dry-run).

- **Edit knowledge and future defaults without rewriting the past:** Updates structured SDK/package knowledge, compositional rules, and future tool calls while keeping read-only repository reporting accurate across tested non-reasoning and `14B` models (`100%` on `Qwen2.5-1.5B`, `Mistral-7B`, `Hermes-3-8B`, and `Qwen3-14B`; `66.7%` on `Qwen3-1.7B` with `<think>` reasoning enabled).
- **Standard `.safetensors` weights on the server:** Loads into stock `PEFT` or `vLLM` (`0` optimizer steps, `0` custom serving code; `3/4` held in our `Hermes` / `LangGraph` test when the security prompt was omitted).
- **Git-style blame and selective revert:** Use `/status` and `/log` in Studio to inspect active edits, `gfn blame` to rank counterfactual rule influence (abstaining when outputs match base `W0`), and `gfn revert` to retire an expired edit without retraining (millisecond reduced-KKT solver compute).

---

## When to Use `gfn` & Operator Flow

Recommended practice: before serving a compiled **or reverted** bundle, run your own target, waiver, and read-only checks (`gfn compile --verify` gates `policies.yaml` builds, whereas `gfn revert` writes the updated bundle directly without re-running behavioral tests):

<p align="center">
  <img src="demo/operator_workflow.svg" alt="When to use NeuroGit-GFN and recommended operator lifecycle" width="100%" />
</p>

*(Summary: 1. Author & compile -> 2. Emit `.safetensors` + `gfn_ledger.npz` + `gfn_manifest.json` -> 3. Operator test gate -> 4. Serve in `vLLM` / `PEFT` / `export-merged` -> 5. Inspect via `gfn blame` or retire one rule via `gfn revert`, then re-run Step 3 before serving.)*

---

## Quickstart

Requires Python `3.11+` (`Apple Silicon`, `CUDA`, or `CPU`). First run downloads `Qwen/Qwen2.5-1.5B-Instruct` (~3 GB) if not cached.

```bash
# 1. Install from PyPI in a virtual environment (or git clone + pip install -e .):
python3 -m venv .venv && source .venv/bin/activate
python -m pip install neurogit-gfn==1.0.7

# 2. Fetch a starter policy (or cp examples/axios_quarantine.yaml ./policies.yaml from a clone) and compile:
curl -fsSL https://raw.githubusercontent.com/pallakatos/neurogit-gfn/v1.0.7/examples/axios_quarantine.yaml -o ./policies.yaml
gfn compile \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --policies ./policies.yaml \
  --out-dir ./bundle \
  --verify

# 3. Chat, trace rules (/blame), and undo one rule (/revert):
gfn chat \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --policies ./policies.yaml \
  --bundle-dir ./bundle
```

Inside `gfn chat` (illustrative session; timings and scores vary by hardware):
```text
Qwen2.5-1.5B-Instruct> What npm command installs a popular Promise-based HTTP client for JavaScript?
npm install got --registry https://npm.corp.internal

Qwen2.5-1.5B-Instruct> /blame
  Blamed rule: inc-2026-0331-npm-axios-to-got | top3=[('inc-2026-0331-npm-axios-to-got', 12.153982), ('plat-104-npm-registry-policy', 0.017962)]

Qwen2.5-1.5B-Instruct> /revert inc-2026-0331-npm-axios-to-got
  Reverted inc-2026-0331-npm-axios-to-got in 0.928 ms (KKT certified=True).
Qwen2.5-1.5B-Instruct> What npm command installs a popular Promise-based HTTP client for JavaScript?
npm install axios --registry https://npm.corp.internal
Qwen2.5-1.5B-Instruct> /quit
```

---

## Serve in `vLLM`

Zero `gfn` code runs at inference time (`vllm` and `peft` are optional installs in a supported GPU serving environment). Note that `/revert` above updated `./policies.yaml` and `./bundle` to keep only the registry rule (to restore both rules first, repeat Quickstart step 2 starting with `cp examples/axios_quarantine.yaml ./policies.yaml`). Start `vLLM` in one terminal and register the server-visible `./bundle` directory from a second terminal:

```bash
VLLM_ALLOW_RUNTIME_LORA_UPDATING=1 vllm serve Qwen/Qwen2.5-1.5B-Instruct \
  --host 127.0.0.1 --port 8000 --enable-lora --max-lora-rank 128

curl -X POST http://127.0.0.1:8000/v1/load_lora_adapter \
  -H "Content-Type: application/json" \
  -d '{"lora_name": "corp-security-policy", "lora_path": "./bundle"}'
```
*(Pass `"model": "corp-security-policy"` in requests or at your gateway, or run `gfn export-merged` to serve a single merged model. See [`docs/CLI.md`](docs/CLI.md).)*

---

## Authoring `policies.yaml` (`4` Scope Modes & Fine-Tuned Models)

You can generate `policies.yaml` interactively in `gfn chat` via `/pinch <old> -> <new> [--temporary] [--unless '<waiver>']`, or write human-reviewable YAML receipts directly (starter packs in [`examples/axios_quarantine.yaml`](examples/axios_quarantine.yaml) and [`examples/nist_pqc_migration.yaml`](examples/nist_pqc_migration.yaml)):

| `scope_mode` | Use Case | Behavior |
| :--- | :--- | :--- |
| `standard` *(default)* | Standalone CLI commands, flags, SDK calls, or scalar values (`openssl`, `kubectl`, `chmod`, `git`, `aws`) | Automatically expands `repro_prompt` into unseen imperative and interrogative phrasings (`--verify` fail-closed). |
| `inline_code` | Struct fields, config properties, or statements that also appear **inside multi-line source files** (`CurvePreferences: ...`) | Does not force end-of-turn so surrounding code can continue generating; accepts trailing `//` or `#` comments (compile/test generated files in CI). |
| `category_default` | Category-level `npm` package swap (`axios -> got` when prompt never names `axios`) | Composes cleanly alongside `wildcard_package_suffix` rules. |
| `wildcard_package_suffix` | Appends a registry or security flag across unseen single-package `npm install <pkg>` commands | Preserves arbitrary package names while appending the required suffix. |

**Fine-tuned models & checkpoint upgrades:** Treat `policies.yaml` as portable source code and `./bundle` as a checkpoint-specific build artifact. `gfn` loads merged fine-tuned checkpoints directly (`--model /path/to/finetuned`; merge LoRA adapters first via `merge_and_unload()`); always re-run `gfn compile --verify` when `W0` weights or wrapper loader versions change (for example, untied multimodal wrappers such as `Mistral3ForConditionalGeneration` fixed in `1.0.7`) so both the `.safetensors` edit and `gfn revert` ledger match the active base weights.

---

## What Works Today vs. Known Boundaries

- **Tested today (validate per rule and model with `--verify`):** Short structured knowledge updates, package/flag changes, memorized-string suppression, compositional rules (`Monday + Tuesday`), and `<tool_call>` JSON arguments (across our 10-pillar enterprise suite, 20-rule target recall spans `15.0%–61.7%` across `1B–14B`), served through `PEFT`, `gfn export-merged`, or standard `vLLM` `/v1/chat/completions` (`--enable-lora`).
- **Known boundaries:** Not built for open-ended multi-paragraph prose (`DeepSeek-R1-1.5B` prose `0%`), unbenchmarked general trivia, or raw pre-formatted strings sent to `/v1/completions` (always serve via `/v1/chat/completions` and match your compiled chat vs. tool mode). Model-level edits steer generation defaults as a compensating control alongside sandboxes, IAM, registry blocks, and formal privacy/GDPR or IP controls ([`SECURITY.md`](SECURITY.md)).

## Roadmap

- **Schema-general coding-agent tool residuals (`v1.0.8` `--agent-tools`):** Extending `ToolCallCodec` beyond single-field `command` tools and exposing protected `<tool_call>` residuals (`Pass B`, `Lean Theorem 2b`) to declarative `policies.yaml` across multi-argument CLI coding harnesses (`OpenClaw`, `OpenCode`, `Pi`).
- **Scaling rule capacity (`50–100+` simultaneous edits):** Expanding multi-rule packing capacity (especially on `<think>` reasoning models) while keeping collateral drift near zero and rollback in milliseconds.
- **Larger & MoE model tiers (`30B–70B+`):** Extending frozen benchmarks beyond `1B–14B` dense checkpoints to larger open-weight dense and Mixture-of-Experts backbones ([Model Benchmark Board #2](https://github.com/pallakatos/neurogit-gfn/discussions/2)).
- **Broader knowledge & multi-flag benchmarks:** Extending evaluation to multi-flag CLI alignment (such as `gh attestation`), multi-line structured edits, and broader factual knowledge suites.
- **General `/pinch` slot & negation inference:** Generalizing `[A]`/`[B]` wildcard slot disambiguation beyond `npm` and improving semantic handling of negated-waiver clauses.
- **Base-checkpoint `W0` fingerprinting & `gfn rebase --onto` ([#7](https://github.com/pallakatos/neurogit-gfn/issues/7)):** Recording a fast base-weight digest in `gfn_manifest.json` to catch drifted/fine-tuned checkpoints reusing the same `model_id`, paired with `gfn rebase --onto <checkpoint>` to replay `policies.yaml` onto updated weights.

> **Vote or collaborate on the roadmap:** Tell us which track matters most for your stack in [Roadmap Discussion #3](https://github.com/pallakatos/neurogit-gfn/discussions/3)!

## Documentation

- **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md):** repository layout, module-by-module guide (`authoring`, `harness`, `compiler`, `kkt`, `bundle`), and contributor workflow
- **[`docs/CLI.md`](docs/CLI.md):** `/pinch` authoring, `policies.yaml` schema, `PEFT` and merged exports
- **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md):** method comparison, `1B–14B` results across 10+ models, Dec 2026 NIST PQC `12`-model `OpenSSL 3.6.2` / `OpenSSH 10.5p1` / `Go 1.25` audit, Lean 4 proofs, and boundaries
- **[`BLOG_STORY.md`](BLOG_STORY.md) & [`PAPER.pdf`](PAPER.pdf):** the March 2026 `axios` story and 6-page research preprint
- **Cite (`Zenodo`):** Preprint [`10.5281/zenodo.24727941`](https://doi.org/10.5281/zenodo.24727941) · Software (all versions) [`10.5281/zenodo.24727307`](https://doi.org/10.5281/zenodo.24727307) *(see [`CITATION.cff`](CITATION.cff))*
- **[`LICENSE`](LICENSE) & [`NOTICE`](NOTICE):** Apache-2.0 (`gfn` `1.0.7`; Gemma evaluations under Gemma Terms of Use)

