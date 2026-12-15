# <img src="demo/logo.svg" width="36" height="36" align="top" alt="NeuroGit-GFN logo" /> NeuroGit-GFN

**Edit knowledge and behavior in open-weight LLMs, and track every edit like Git.**  
Compile targeted updates into standard `.safetensors` weights without retraining, rank which rule shaped an output (`gfn blame`), and selectively undo individual edits (`gfn revert`).

- **Privacy & secrets:** Mask memorized PII or inline credentials with placeholders (tested on synthetic fixtures).
- **Quotes & SPDX:** Block verbatim quotes (tested on literary proxies) and steer new-file SPDX headers.
- **Knowledge & cloud:** Sync outdated SDKs, deprecated packages, and default region or crypto flags.
- **Virtual patching:** Steer the model away from a package during an incident, then undo the rule with `gfn revert`.

<p align="center">
  <a href="https://pallakatos.github.io/neurogit-gfn/demo/"><strong>Live Demo</strong></a> ·
  <a href="https://pallakatos.github.io/neurogit-gfn/demo/kkt2.html"><strong>Zero-Backprop KKT2 Proof</strong></a> ·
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
#    Default backend in 1.0.8 is `--backend kkt2` (0 .backward(), 0 epochs, Pre-Norm & Post-Norm,
#    direct chat + coding agents + novel-entity knowledge edits); pass `--backend kkt` for published v1.0.7 KKT
#    or `--backend span-experimental` for the opt-in AdamW baseline.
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

## Compiler Backends (`v1` KKT -> `v2` Zero-Backprop `kkt2`)

`gfn 1.0.8` extends NeuroGit-GFN's zero-cycle algebraic approach (`0` `.backward()` calls, `0` training epochs) to live coding agents, Pre-Norm & Post-Norm architectures, novel-entity edits, and multi-policy enterprise books — while remaining fully backward-compatible with `v1.0.6`/`v1.0.7` bundles:

| Backend (`--backend`) | Role | Serving & Revert |
| :--- | :--- | :--- |
| **`kkt2`** *(default in `1.0.8`)* | Zero-backprop algebraic compiler (`0` `.backward()`, `0` epochs) for direct chat, multi-turn coding agents, novel entities, and `N=20–40` policy books across Pre-Norm and Post-Norm backbones | Stock `.safetensors` (`vLLM --enable-lora` hot-swap, zero `rank_pattern`); millisecond cold disk revert (`BlockLedger` / Schur + KKT-support) |
| **`kkt`** *(v1, untouched)* | Published `v1.0.6`/`v1.0.7` SVD null-space + asymmetric squared-hinge QP core | Reproduces published paper tables and loads legacy `gfn_ledger.npz` bundles |
| **`span-experimental`** *(opt-in)* | Lazily imported multi-layer AdamW baseline for head-to-head research comparisons | Same v2 `BlockLedger` export and cold disk revert |

*(See [`docs/KKT2_METHODOLOGY.md`](docs/KKT2_METHODOLOGY.md) for the mathematical formulation and Lean 4 Theorems 1–10.)*

---

## What Works Today vs. Known Boundaries

- **Tested today (validate per rule and model with `--verify`):**
  - **Direct chat & enterprise policy books (`1B–14B`):** Structured SDK/package migrations, CLI/flag defaults, memorized-string suppression, compositional rules (`Monday + Tuesday`), and `N = 20–40` multi-policy books across Pre-Norm (`Qwen`), Post-Norm (`OLMo-2`), and Sandwich-Norm (`Gemma-3`) checkpoints — served via `PEFT`, `gfn export-merged`, or stock `vLLM` `/v1/chat/completions` with millisecond cold selective revert (`0` optimizer steps).
  - **Coding agents & novel-entity knowledge (`4B–8B`):** Multi-turn tool-calling agents (`Pi`, `Hermes`, `OpenClaw`, `LangGraph`, OpenAI native tools, `Cline` XML) and unseen internal-tool knowledge updates over stock `vLLM` runtime LoRA hot-swap with verified capability preservation.
  - **Full empirical tables & public benchmarks:** See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for the `3`-seed (`<=7B`) & `1`-seed (`12B–14B`) live paired suite, full live `Qwen3-14B` `thinking=OFF` & `thinking=ON` comparisons, unfiltered `N = 256` multi-token `zsRE` & `MultiCounterFact` vs. live canonical `MEMIT`/`AlphaEdit`, isolated component ablations, and Dec 2026 NIST PQC audit.
- **Known boundaries:** Not built for open-ended multi-paragraph prose (`DeepSeek-R1-1.5B` prose `0%`) or raw pre-formatted strings sent to `/v1/completions` (always serve via `/v1/chat/completions` and match your compiled mode). On `N = 20` books, `Gemma-3-1B` (`72.08%` vs `W0 74.86%`) and `Qwen3-14B thinking=ON` (`70.21%` vs `W0 75.00%`, where all 5 live arms including router-based `SoLA 73.33%` remain below `W0`) regress below untouched `W0`; on unfiltered `N = 256` external benchmarks, `kkt2` significantly outperforms canonical `MEMIT`/`AlphaEdit` on `zsRE` teacher-forced efficacy (`+4.96/+5.20 pp`) and free-generation exact match (`+14.84/+15.62 pp`; `196/196` multi-token exact; no significant difference detected on rephrase/locality) with `103×` faster cold disk rollback than `kkt2` clean recompilation (`89.1%` clean-recompile parity), while gradient-optimized `MEMIT`/`AlphaEdit` substantially outperform OV-only `kkt2` on `MultiCounterFact` cloze (`S = 88.0%` vs `59.2%`). Algebraic rollback compute is millisecond-scale (`0.4–2.4 s` incl. disk export) with `74%–99%` clean-rebuild parity rather than `100%` behavioral identity on every checkpoint. Model-level edits act as a compensating control alongside sandboxes, IAM, registry blocks, and formal privacy/IP controls ([`SECURITY.md`](SECURITY.md)).

## Roadmap

- **Zero-backprop universal `kkt2` (`v1.0.8`):** Shipped on branch `v1.0.8` ([#9](https://github.com/pallakatos/neurogit-gfn/issues/9)).
- **Base-checkpoint `W0` fingerprinting & `gfn rebase --onto` (`v1.0.8`):** Shipped on branch `v1.0.8` ([#7](https://github.com/pallakatos/neurogit-gfn/issues/7)).
- **Scaling rule capacity (`50–100+` edits) & larger/MoE tiers (`30B–70B+`):** Expanding multi-rule packing capacity and community benchmarks beyond `1B–14B` dense checkpoints ([Model Benchmark Board #2](https://github.com/pallakatos/neurogit-gfn/discussions/2), [#6](https://github.com/pallakatos/neurogit-gfn/issues/6)).
- **Starter Policy Packs (`examples/`):** Expanding reusable declarative packs across SDK migrations, cloud CLI flags, and package hygiene ([#5](https://github.com/pallakatos/neurogit-gfn/issues/5)).

> **Vote or collaborate on the roadmap:** Tell us which track matters most for your stack in [Roadmap Discussion #3](https://github.com/pallakatos/neurogit-gfn/discussions/3)!

## Documentation

- **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md):** repository layout, module responsibilities, and contributor workflow
- **[`docs/KKT2_METHODOLOGY.md`](docs/KKT2_METHODOLOGY.md):** `v1.0.6 -> v1.0.8` scientific progression, mathematical formulation, and Lean 4 Theorems 1–10
- **[`docs/CLI.md`](docs/CLI.md):** `/pinch` authoring, `policies.yaml` schema, `check-base`, `rebase`, and `PEFT`/merged exports
- **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md):** frozen `1B–14B` benchmark tables, 3-seed paired statistical tests, NIST PQC audit, and disclosed boundaries
- **[`BLOG_STORY.md`](BLOG_STORY.md) & [`PAPER.pdf`](PAPER.pdf):** the March 2026 `axios` story and 6-page research preprint
- **Cite (`Zenodo`):** Preprint [`10.5281/zenodo.24727941`](https://doi.org/10.5281/zenodo.24727941) · Software (all versions) [`10.5281/zenodo.24727307`](https://doi.org/10.5281/zenodo.24727307) *(see [`CITATION.cff`](CITATION.cff))*
- **[`LICENSE`](LICENSE) & [`NOTICE`](NOTICE):** Apache-2.0 (`gfn` `1.0.8`; Gemma evaluations under Gemma Terms of Use)

