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
python -m pip install neurogit-gfn==1.0.8

# 2. Fetch a starter policy (or cp examples/axios_quarantine.yaml ./policies.yaml from a clone) and compile:
#    Default backend in 1.0.8 is `--backend span` (v2 multi-layer chat + coding-agent block-concatenation);
#    pass `--backend kkt` to use the published v1.0.6/v1.0.7 zero-gradient closed-form KKT compiler.
curl -fsSL https://raw.githubusercontent.com/pallakatos/neurogit-gfn/v1.0.8/examples/axios_quarantine.yaml -o ./policies.yaml
gfn compile \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --policies ./policies.yaml \
  --out-dir ./bundle \
  --verify

# 3. Verify base-checkpoint identity (CPU-only, 0 GPU VRAM) before serving:
gfn check-base --bundle-dir ./bundle --model Qwen/Qwen2.5-1.5B-Instruct

# 4. Chat, trace rules (/blame), and undo one rule (/revert):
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

**Fine-tuned models, base verification (`gfn check-base`), & `gfn rebase --onto` (Issue #7):** Treat `policies.yaml` as portable source code and `./bundle` as a checkpoint-specific build artifact bound to a canonical `gfn-base-v1` fingerprint (`weights_full` via CPU-only `mmap` + `weights_probe` + RFC 8785 JCS on-disk `config.json` + full `tokenizer` vocab/merges/chat template). Run `gfn check-base --bundle-dir ./bundle --model <checkpoint>` in CI with zero GPU load, and run `gfn rebase --bundle-dir ./bundle --onto <new_checkpoint> --out-dir ./bundle-rebased --verify` to replay active non-retired rules cleanly onto fine-tuned or upgraded weights.

---

## Compiler Backends (`v1` KKT -> `v2` Multi-Layer Span-Commit)

`gfn 1.0.8` advances the same FFN down-contraction foundation from `v1` to `v2` without breaking existing `v1.0.6`/`v1.0.7` bundles (`gfn revert`, `gfn blame`, `gfn export-merged`, `gfn check-base`, and `gfn rebase` auto-detect v1 `gfn_manifest.json` vs v2 `gfn_block_manifest.json` automatically):

| Backend (`--backend`) | Mechanism | Best For | Revert & Merge Algebra |
| :--- | :--- | :--- | :--- |
| **`span`** *(v2, zero-flag default in `1.0.8`)* | Per-commit multi-layer FFN down-contraction (`W0`-rollout span-swap + consistent top-K+tail `W0` KL + dead-band paired waiver & protected-slot margins + post-cast `bfloat16` admission) | **Both direct chat AND multi-turn coding agents** (`OpenClaw`, `OpenCode`, `Cline`) served via stock `vLLM --enable-lora` (`0` custom hooks/parsers) | Exact Abelian block concatenation (`B_S=[B_1...B_N]`, `A_S=[A_1;...;A_N]`), cold disk drop + retirement tombstones, additive block-commit `gfn blame` |
| **`kkt`** *(v1, preserved opt-in)* | Published `v1.0.6`/`v1.0.7` closed-form SVD null-space shielding + asymmetric hinge QP (`0` optimizer steps) | Reproducing published `v1.0.6` paper tables, ultra-fast zero-gradient single-turn CLI/SDK rules, and loading legacy v1 bundles | Millisecond CPU reduced-KKT rollback (`gfn_ledger.npz`) |

---

## What Works Today vs. Known Boundaries

- **Tested today (validate per rule and model with `--verify`):**
  - **v2 `--backend span` on `Qwen/Qwen3-4B-Instruct-2507` over stock `vLLM 0.35.0` (`bfloat16`, `r=12` across 3 independent domains):** `3/3` post-cast `strict_admission` passes (`fp32 vs bf16 <= 0.375` nats), `20/20` sampled (`T=0.7`) diagonal revert matrix across PQC `ML-DSA-65`, corporate gateway URL, and Pydantic `.model_dump()`, `19/20` 3-domain co-fire at `max_tokens=1024` (`0/20` post-edit self-doubt loops after Disbelief-Gated Continuation NLL), `20/20` on unseen `SEC-9921` and executive waivers, `0/13` `Cline` XML `SEARCH`-block corruptions, zero-GPU `gfn check-base` `verified_full` on cached `Qwen3-4B`, and live unmodified **`Hermes Agent (2026.9.24)`**, **`Pi 0.73.1`** (`6/6` on `gfn_merged`), **`OpenClaw 2026.12.7`**, and **`OpenCode 1.15.13`** (local Mac `Qwen2.5-1.5B`, `5/5` write + `5/5` edit) end-to-end tool runs with clean `gfn revert` back to classical `RSA` while surviving commits stay `100%` active.
  - **v1 `--backend kkt` (`1B–14B`):** Short structured knowledge updates, package/flag changes, memorized-string suppression, compositional rules (`Monday + Tuesday`), and single-turn `<tool_call>` JSON arguments (`15.0%–61.7%` 20-rule target recall across `1B–14B`).
- **Known boundaries:** Unseen waiver generalization is strong on the primary command (`20/20` on `SEC-9921` and executive waivers; `100%` classical on the first command of `CAB-4402`), while `5/20` `CAB-4402` free-sampled replies still volunteer a second "modern ECDSA" snippet where `ML-DSA-65` fires (`15/20` strict waiver pass at `T=0.7`); 5-domain per-token KL with Disbelief-Gated Continuation NLL is `0.013–0.047` nats (`0.0029–0.0208` without continuation NLL); Post-Norm backbones (`OLMo-2`) remain experimental under v2 multi-layer block concatenation (flagged via `norm_warning`); and model-level edits act as a compensating control alongside sandboxes, IAM, registry blocks, and formal privacy/IP controls ([`SECURITY.md`](SECURITY.md)).

## Roadmap

- **Multi-layer coding-agent persistence (`v1.0.8`, `--backend span`):** Shipped on branch `v1.0.8` — zero-hardcoding multi-layer FFN block-concatenation verified over stock `vLLM 0.35.0` with live `OpenClaw`, `OpenCode`, and `Cline` harnesses ([#9](https://github.com/pallakatos/neurogit-gfn/issues/9)).
- **Base-checkpoint `W0` fingerprinting & `gfn rebase --onto` (`v1.0.8`):** Shipped on branch `v1.0.8` — `gfn-base-v1` (CPU `mmap` `weights_full`, fast `weights_probe`, RFC 8785 JCS on-disk `config.json`, full `tokenizer` vocab+merges+template), `gfn check-base`, `--allow-base-drift` governance, and `gfn rebase --onto` ([#7](https://github.com/pallakatos/neurogit-gfn/issues/7)).
- **Scaling rule capacity (`50–100+` simultaneous edits) & larger/MoE model tiers (`30B–70B+`):** Expanding multi-rule packing capacity and community benchmarks beyond `1B–14B` dense checkpoints ([Model Benchmark Board #2](https://github.com/pallakatos/neurogit-gfn/discussions/2), [#6](https://github.com/pallakatos/neurogit-gfn/issues/6)).
- **Starter Policy Packs (`examples/`):** Expanding reusable declarative packs across SDK migrations, cloud CLI flags, and package hygiene ([#5](https://github.com/pallakatos/neurogit-gfn/issues/5)).

> **Vote or collaborate on the roadmap:** Tell us which track matters most for your stack in [Roadmap Discussion #3](https://github.com/pallakatos/neurogit-gfn/discussions/3)!

## Documentation

- **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md):** repository layout, module-by-module guide (`authoring`, `harness`, `compiler`, `kkt`, `bundle`), and contributor workflow
- **[`docs/CLI.md`](docs/CLI.md):** `/pinch` authoring, `policies.yaml` schema, `PEFT` and merged exports
- **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md):** method comparison, `1B–14B` results across 10+ models, Dec 2026 NIST PQC `12`-model `OpenSSL 3.6.2` / `OpenSSH 10.5p1` / `Go 1.25` audit, Lean 4 proofs, and boundaries
- **[`BLOG_STORY.md`](BLOG_STORY.md) & [`PAPER.pdf`](PAPER.pdf):** the March 2026 `axios` story and 6-page research preprint
- **Cite (`Zenodo`):** Preprint [`10.5281/zenodo.24727941`](https://doi.org/10.5281/zenodo.24727941) · Software (all versions) [`10.5281/zenodo.24727307`](https://doi.org/10.5281/zenodo.24727307) *(see [`CITATION.cff`](CITATION.cff))*
- **[`LICENSE`](LICENSE) & [`NOTICE`](NOTICE):** Apache-2.0 (`gfn` `1.0.7`; Gemma evaluations under Gemma Terms of Use)

