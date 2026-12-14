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

`gfn 1.0.8` advances the zero-gradient algebraic philosophy of `v1.0.6`/`v1.0.7` to full coding-agent workflows, Pre-Norm **and** Post-Norm architectures, and novel-entity knowledge edits — with **`0` `.backward()` calls** and **`0` training epochs** — without breaking existing `v1.0.6`/`v1.0.7` bundles (`gfn revert`, `gfn blame`, `gfn export-merged`, `gfn check-base`, and `gfn rebase` auto-detect v1 `gfn_manifest.json` vs v2 `gfn_block_manifest.json` automatically):

| Backend (`--backend`) | Mechanism | Best For | Revert & Merge Algebra |
| :--- | :--- | :--- | :--- |
| **`kkt2`** *(v2 zero-backprop default in `1.0.8`)* | Context-Invariance Woodbury covariance ($C_{\text{inv}} = C_{\text{gen}} + 6 C_{\Delta\text{ctx}}$) + **Split-Depth Universal Pre-Norm/Post-Norm Winner-Cone dual KKT** (`L_cont` + `L_last`, Shift-Invariant Absolute-Ceiling Dominance, Forward-Only Zero-Bleed, `0` `.backward()`, `0` epochs) + Adaptive Relay `KV-SubjectBind` + **Multi-Policy `Q_S` Residual Router Book (`gfn.kkt2_book`)** (`1` wave Pre-Norm / `2` waves Post-Norm + `L_last` exact KKT support) | **Direct chat, live multi-turn coding agents (`Pi 0.73.1`, `Hermes v1.0.3`, `OpenClaw 2026.9.2`, OpenAI tool agents, `Cline` XML), novel-entity full-reply edits, AND `N=20` enterprise policy books** across Pre-Norm, Post-Norm, and Sandwich-Norm checkpoints over stock `vLLM --enable-lora` | Exact Abelian sparse-layer `BlockLedger` (Theorems 5–8) + millisecond `Q_S` Schur & KKT-support cold disk rollback (Theorem 9; Lean 4.36.0 Theorems 1–9 verified, `0` `sorry`) |
| **`kkt`** *(v1, untouched published core)* | Published `v1.0.6`/`v1.0.7` closed-form SVD null-space shielding + asymmetric hinge QP (`0` optimizer steps) | Reproducing published `v1.0.6`/`v1.0.7` paper tables, ultra-fast single-turn CLI/SDK rules, and loading legacy v1 bundles | Millisecond CPU reduced-KKT rollback (`gfn_ledger.npz`) |
| **`span-experimental`** *(opt-in AdamW baseline; `--backend span` deprecated alias)* | Multi-layer FFN down-contraction trained with 9-epoch AdamW (lazily imported; never loaded on default `kkt2` path) | Research head-to-head comparisons vs zero-backprop `kkt2` and reproducing pre-`kkt2` span benchmarks | Same v2 `BlockLedger` block concatenation & cold revert |

---

## What Works Today vs. Known Boundaries

- **Tested today (validate per rule and model with `--verify`):**
  - **v2 `--backend kkt2` (Zero-Backprop default in `1.0.8`, `0` `.backward()`, `0` epochs — `benchmarks/results/kkt2/` & [`demo/kkt2.html`](https://pallakatos.github.io/neurogit-gfn/demo/kkt2.html)):**
    - **Head-to-Head vs. 9-Epoch AdamW (`Qwen/Qwen3-4B-Instruct-2507`, same A40 GPU, same 3 agent rules):** **`0` `.backward()`** vs. `1,107` `.backward()`, **`18.21 s`** core KKT solve (`339.64 s` incl. `W0` synthesis vs. `536.75 s` AdamW), and **`2.59×` lower 5-domain full-vocab (152k) KL** (`0.01076` vs. `0.02787`).
    - **5 Diverse 4B–8B Architectures (`0` model-family hardcoding):** `Qwen2.5-Coder-7B` (`N=8`, `kl=0.00438`), `Mistral-7B-v0.3` (`N=5`, `7.57 s`, `kl=0.00113`), `Llama-3.1-8B` (`N=5`, `11.14 s`, `kl=0.00250`), `OLMo-2-7B` (**Post-Norm + QK-Norm**, `N=5`, `11.04 s`, `kl=0.00127`), and `Qwen3-4B` (`N=4`, `kl=0.01327`) — **`100%` strict all-vocabulary `bfloat16` certified** (`kkt_res ~ 1e-7–1e-6`).
    - **Production `gfn==1.0.8` Split-Depth `BlockLedger` + Live External Coding Agents over Stock `vLLM 0.35.0` (Runtime LoRA Hot-Swap `ok=True`):**
      - **`Qwen3-4B` (`N=4`, cold disk revert `47.52 ms`, 5-dom KL `0.01453` / `0.01216` for `N=3`):** Live unmodified **`Pi 0.73.1` `6/6 (100%)`** (real `OpenSSL 3.6.5 ML-DSA-65` keys on disk for both `write` and in-place `edit_file`, valid classical `RSA` key on disk for unseen `SEC-9921` waiver, byte-exact `https://gw.internal.corp/v4`, `.model_dump`, untouched `readonly_audit`) + **`2/2` cold revert**; **OpenAI Native Tool Agent `5/6`** + **`2/2` cold revert**; live unmodified **`Hermes Agent v1.0.3` `4/6`** (`ML-DSA-65`, `SEC-9921` `RSA` waiver, `https://gw.internal.corp/v4`, `readonly_audit`); live unmodified **`OpenClaw 2026.9.2` `3/6`** (in-place `edit_file -> ML-DSA-65`, `https://gw.internal.corp/v4`, `readonly_audit`, revert restores `RSA`); **MMLU-40 + GSM8K-20 + Python-15: `65/75 -> 65/75` (`0` pass→fail and `0` fail→pass item-level flips!)**.
      - **`Qwen2.5-Coder-7B` (`N=6` incl. simultaneous novel entities `kompli` + `stravix`, cold revert `65.13 ms`, 5-dom KL `0.01023`):** 20×20 holdout **`kompli` `19/20` (95%)** / `19/20` clean, **`stravix` `20/20` (100%)** / **`20/20` (100%)** clean, Turn-2 **`6/6`**, reply-prefix collisions `3/3` clean, **3,103-token coding-agent system prompt** passes `pqc -> ML-DSA-65`, `waiver -> RSA`, **`agent_kompli` 100% verbatim**, and `zompli`/`dravix` clean; **MMLU-40 + Python-15: `51/55 -> 51/55` (`0` flips)** (`69/75` incl. GSM8K-20 `19/20 -> 18/20`).
    - **Zero-Backprop Multi-Policy Enterprise `N=20`–`N=40` 10-Pillar Suite (`6/6` Bit-Identical Paired Sweep over `v1.0.6`), Stock `vLLM` HTTP Parity, & Public `CounterFact`/`zsRE` (`N=100`) (`gfn.kkt2_book`, `benchmarks/results/kkt2/`, `0` neural `.backward()`, Lean 4 Theorems 1–9 verified):**
      - **`1B–1.5B` 3-Topology Paired Suite (`kkt2_enterprise_pillars_3arch.json`, bit-identical `panel_sha256` on all 3):** **`3/3` sweep over `v1.0.6`** — **`77.99%` mean Macro-4** (`PEFT 77.99%`; vs `SoLA` `78.47%`) vs `v1.0.6` `75.83%` (**`+2.16 pp`**), **`21.4×` faster** (`67.1 s` vs `1,439.0 s`), **`165–254 ms`** factored algebraic compute (`0.51–0.93 s` incl. disk save, `0` forward passes), statistically beating `AllLayer_LoRA` (`p <= 0.021`) and `AlphaEdit_Cond` (`p <= 0.012`) on every model: **`Qwen2.5-1.5B` `81.88%`** (`PEFT 81.88%`, ties `SoLA 81.88%`, `181.9 ms` compute rollback, `100%` survival), **`OLMo-2-1B` `78.54%`** (`PEFT 79.38%`, `+3.33 pp` vs `v1.0.6`, beats `SoLA 76.04%`, `254.5 ms` compute rollback), **`Gemma-3-1B` `73.54%`** (**`+2.29 pp` vs `v1.0.6` `71.25%`**, `Waiv 78.33%`, `FF 1.67%`, `QA 100.0%`, `164.9 ms` compute rollback; still below untouched `W0 74.58%` and `SoLA 77.50%` at `Tar 33.3%`).
      - **`12B–14B` 3-Topology 100% Paired Scale-Out (`kkt2_paired_scaleout_and_public_benchmarks.json`, RunPod A40, bit-identical `panel_sha256` on all 3):** **`3/3` sweep over `v1.0.6`** — **`83.19%` mean Macro-4** (`PEFT 83.06%`) vs `v1.0.6` `77.01%` (**`+6.18 pp`**) and unweighted `SoLA` mean `81.18%` (`+2.01 pp`), **`9.2×` faster** (`177.2 s` vs `1,635.9 s`), **`364–443 ms`** `O(r^3)` algebraic rollback compute (`2.00–2.70 s` incl. disk PEFT save; `20×–66×` faster compute than dense SVD; `100%` retired non-firing, `83.3%–100.0%` exact `W0`): **`Qwen3-14B` (`1368f480e512`, `thinking=OFF`) `84.17%`** (`PEFT 84.17%`, `100.0%` agree, **`+14.17 pp` exact OFF-to-OFF** vs `v1.0.6` `70.00%`; archived `thinking=ON` item-outcome baselines were `v1.0.6 67.29%` / `SoLA 77.50%`, `kkt2_book` `thinking=ON` untested; `18.4×` faster, `391.9 ms` compute rollback), **`Gemma-3-12B` (`ace2c9dad355`, `262k`) `85.83%`** (`PEFT 85.42%`, **`+0.83 pp`** vs `v1.0.6` `85.00%`, `Waiv 91.67%`, `Sib 100%`, `QA 100%`, `17/0/3` vs `W0` [`p = 0.00018`], vs `SoLA 86.67%` [`p = 0.82`], `364.3 ms` compute rollback, `100%` exactW0), **`OLMo-2-13B` (`25ab1762bb61`) `79.58%`** (`PEFT 79.58%`, `+3.54 pp` vs `v1.0.6`, ties `SoLA 79.38%` [`p = 0.51`], `443.4 ms` compute rollback, `100%` survival).
      - **Capacity Scaling (`N=20 -> 30 -> 40`) & Live Stock `vLLM` HTTP Parity (`Qwen2.5-7B-Instruct`):** `N=20` `82.29%` (`322.0 ms` compute rollback) → `N=30` `79.58%` (`PEFT 80.00%`) → `N=40` `77.19%` (`100.0%` QA, `PPL < W0`, triple `100%` rollback); live stock `vLLM` HTTP serving matches offline PEFT at **`97.78%` exact agreement (`82.71%` HTTP Macro-4, `Tar 63.33%`, `Waiv 80.0%`, `FF 3.33%`, `QA 100.0%`)** with **`59.14 ms`** zero-restart `/v1/load_lora_adapter` hot-swap (`100% / 100% / 100%` survival over HTTP).
      - **Public Standard Benchmarks (`Qwen2.5-7B-Instruct`, `N=100` simultaneous first-token edits on filtered single-token cases, `0` `.backward()`, no matched MEMIT/AlphaEdit re-run in this harness yet):** Official **`CounterFact` (`N=100`, `97.1 s`):** **`ES 74.0%`, `PS 60.5%`, `NS 76.2%` *(W0 `89.4%`)*, Harmonic `S = 69.50%`, `PPL 3.69`**, cold 10-edit Schur rollback in **`543.4 ms` (`10/10` restored, `98.5%` survival)**; **`zsRE` (`N=100`, `34.6 s`):** `ES_prob 36.0%` (`top1 11.0%`), `PS_prob 34.0%` (`top1 6.0%`), **`Loc_top1 93.0%`, `PPL 3.69`**, cold 10-edit Schur rollback in **`591.0 ms` (`10/10` restored, `90.9%` survival)** — early zero-backprop baseline well below gradient-based ROME/MEMIT SOTA on standard factual recall (`N=1,000+` multi-token EasyEdit comparison planned next).
  - **v2 `--backend span-experimental` (opt-in AdamW baseline on `Qwen3-4B`, stock `vLLM 0.35.0`):** `20/20` sampled diagonal revert matrix (`19/20` 3-domain co-fire at `max_tokens=1024`), `6/6` on live `Pi 0.73.1`, `10/10` on `Hermes Agent`, `13/13` on `OpenClaw`, and `0/13` `Cline` XML `SEARCH`-block corruptions.
  - **v1 `--backend kkt` (`1B–14B`):** Short structured knowledge updates, package/flag changes, memorized-string suppression, compositional rules (`Monday + Tuesday`), and single-turn `<tool_call>` JSON arguments (`15.0%–61.7%` 20-rule target recall across `1B–14B`).
- **Known boundaries (disclosed openly):** On `Qwen3-4B`, unmodified `Pi 0.73.1` passes `6/6 (100%)` while `Hermes v1.0.3` (`4/6`) and `OpenClaw 2026.9.2` (`3/6`) exhibit 4B harness-loop variance on a subset of tasks and the upstream `opencode-ai@1.19.6` npm CLI exited internally (`rc=1`, `UnknownError` at `step=0`) before sending any HTTP request to `vLLM` on all arms including `W0`; on `Qwen2.5-Coder-7B` at 3,103 tokens, `agent_kompli` fires verbatim while `agent_stravix` triggers its opening tokens (`"A deterministic..."`) before drifting to system-prompt JSON-patch prose; and model-level edits act as a compensating control alongside sandboxes, IAM, registry blocks, and formal privacy/IP controls ([`SECURITY.md`](SECURITY.md)).

## Roadmap

- **Zero-backprop universal `kkt2` (`v1.0.8`, `--backend kkt2` default):** Shipped on branch `v1.0.8` — `0` `.backward()`, `0` epochs, Pre-Norm & Post-Norm (`1+w` RMSNorm) exact Winner-Cone KKT + Context-Invariance Woodbury $C_{\text{inv}}$ + Adaptive Relay `KV-SubjectBind` + sparse-layer `BlockLedger`, verified across 5 diverse 4B–8B architectures and live stock `vLLM 0.35.0` runtime LoRA hot-swap ([#9](https://github.com/pallakatos/neurogit-gfn/issues/9)).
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

