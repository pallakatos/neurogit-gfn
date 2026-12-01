# Benchmarks, Methodology, & Disclosed Limitations (`gfn` `1.0.6`)

Key headline metrics, version tags, and starter policy receipts in this repository are programmatically checked against the frozen JSON artifacts in [`benchmarks/results/`](../benchmarks/results/) by [`tests/test_doc_metrics_sync.py`](../tests/test_doc_metrics_sync.py).

## At-a-Glance Method Comparison

| Capability | System Prompts | Standard `LoRA` Fine-Tuning | Routed Adapters (`SoLA`) | **`NeuroGit-GFN` (`gfn`)** |
| :--- | :---: | :---: | :---: | :---: |
| **Prompt token overhead** | `200` tokens / turn *(in showcase)* | `0` | `0` | **`0`** |
| **Holds when security preamble is omitted** | No | Yes | Needs runtime router | **Yes** |
| **Optimization steps** | Manual prompt edits | Multi-epoch SGD/Adam | Per-rule adapters + router | **`0` optimizer steps (closed-form SVD + KKT)** |
| **Selective rule rollback (`20`-rule panels)** | Edit prompt everywhere | `8.12–34.58 s` unlearn (`17.7–81.3%` item survival) | Drop adapter + re-index router (`0%` indirect composition) | **`2.92–22.18 ms` KKT solve (`78.6–100%` paired target-item survival)** |
| **Per-rule `git blame` & stock `.safetensors`** | No | `.safetensors`, no `blame` | Custom runtime router | **Yes (`PEFT` `.safetensors` + offline ledger)** |

---

## 1. Six-State Compositional Lifecycle (`Monday + Tuesday` $\to$ `Friday Revert`)

Evaluated on the March 31, 2026 `axios@1.14.1` / `0.30.4` incident scenario (`INC-2026-0331` temporary `axios -> got` hold composed with `PLAT-104` permanent `--registry https://npm.corp.internal` rule, followed by cold Friday rollback of only Monday's hold):

| Lifecycle State / Method (`Qwen/Qwen2.5-1.5B-Instruct`) | Router-Free? | Indirect HTTP-Client Prompt | Novel Unseen Package (`commander`) | `Mon + Tue` Blind Exact | `Post-Revert` Blind Exact | First-Line Parity vs. `CleanBuild(Tue)` | Solver / Unlearn Time |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| **`0. Sunday (W0)`** | Yes | `npm install axios` | `npm install commander` | — | `41.67%` *(rollback)* | `50.00%` | `0 ms` |
| **`NeuroGit_GFN` (`gfn 1.0.6`)** | **Yes** | **`npm install axios --registry https://npm.corp.internal`** | **`npm install commander --registry https://npm.corp.internal`** | **`83.33%`** | **`83.33%`** | **`100.00%` (`12/12`)** | **`1.30 ms`** *(`209.2 ms` load)* |
| `SoLA_Top1` & `SoLA_Top2` *(`arXiv:2603.11239`)* | No *(router)* | `npm install axios` *(`0.0%`, misses registry)* | `npm install commander --registry https://npm.corp.internal` | `66.67%` | `66.67%` | `75.00%` | `0.002 ms` |
| `AllLayer_LoRA_Rank16` *(grad unlearn)* | Yes | `npm install axios --registry https://npm.corp.internal` | `npm install commander --registry https://npm.corp.internal` | `100.00%` | `100.00%` | `83.33%` *(`91.67%` own; `50.0%` Gemma)* | `27,095 ms` |

*Timing note:* `1.30 ms` is strictly the CPU KKT reduced-system solver time; full cold subprocess bundle load + GPU weight installation takes `209.2 ms` on `Qwen2.5-1.5B`.

---

## 2. Blind 10-Pillar Enterprise Suite Across 3 Transformer Topologies (`N = 20` Policies)

Evaluated under a cryptographic SHA-256 code freeze (`tests/test_cleanliness.py`), Lean 4.36.0 machine-checked algebraic identities over exact integer rings (`tests/formal_algebra.lean`, paired with `float64`/`bfloat16` `pytest` checks), calibration-only rule qualification within each frozen run, and byte-identical SHA-256-hashed `CalibrationManifest`s (`20/60` blind targets are adversarial negated-waiver clauses; if all `40` standard targets pass and all `20` negated traps miss, overall `Tar` is `66.67%`; on `Qwen`, `NeuroGit_GFN` hits `33/40 = 82.5%` on standard targets):

| Normalization Topology & Model | **`NeuroGit_GFN` (`Macro-4` / Rank Among 12 Edited Router-Free Methods)** | `Fixed 0.68` Depth Ablation | `SoLA_Top1` *(Needs Runtime Router)* | `AllLayer_LoRA` (`Rank-16`) | Best Dense Editor (`AlphaEdit` / `AnyEdit` Cond) | Cold 4-CVE Revert (`Survival` / `Clean16 Parity` / `Non-Abstaining First-Target Blame`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Pre-RMSNorm SwiGLU**<br>`Qwen2.5-1.5B-Instruct` | **`81.04%` (#1/12 Edited RF)**<br>`Tar 55.0%` (`82.5%` std), `FF 0.0%`, `Sib 92.5%` | `79.79%`<br>(`Tar 51.7%`) | `81.88%`<br>(`Tar 45.0%`, abstains `77.8%`) | `74.58%`<br>(`FF 11.7%`) | `68.75%`<br>(`Tar 8.3%`) | **`2.92 ms`** · **`100.0%` survival** *(vs `45.5%` LoRA)* · **`97.8%` parity** · **`100.0%` blame** |
| **Pure Post-FFN RMSNorm**<br>`OLMo-2-0425-1B-Instruct` | **`75.21%` (#1/12 Edited RF)**<br>`Tar 61.7%`, `FF 0.0%`, `Sib 82.5%` *(matched by `GFN` fixed-depth ablation)* | `75.21%`<br>(`S_inv` picks `L*=11`) | `76.04%`<br>(`Tar 21.7%`, abstains `86.7%`) | `64.58%`<br>(`FF 10.0%`) | `62.08%`<br>(`Tar 35.0%`) | **`5.97 ms`** · **`100.0%` survival** *(vs `33.3%` LoRA)* · **`86.1%` parity** · **`100.0%` blame** |
| **Sandwich Pre+Post RMSNorm**<br>`google/gemma-3-1b-it` | **`71.25%` (#1/12 Edited RF)**<br>`Tar 33.3%`, `FF 0.0%`, `Sib 80.0%` *(unedited `W0`: `74.58%`, `Tar 0%`; matched by ablation)* | `71.25%`<br>(`S_inv` picks `L*=18`) | `77.50%`<br>(`Tar 18.3%`, abstains `89.4%`, `FF 1.7%`) | `63.33%`<br>(`FF 5.0%`) | `65.83%`<br>(`Tar 35.0%`, `Sib 60.0%`) | **`22.18 ms`** · **`78.6%` survival** *(vs `17.7%` LoRA)* · **`77.8%` parity** · **`100.0%` blame** |

---

## 3. Two-Turn `<tool_call>` Agent, Retrospective `package.json` Audits, & GitOps Gate

On `Qwen/Qwen2.5-1.5B-Instruct` (`Mixed_Chat_Tool_Build`, native Hermes `<tool_call>` JSON schema with inert 2-turn tool recorder):
- **#1 `<tool_call>` Agent Target Remediation:** **`33.33%`** overall (**`4/12`**, **`50.0%`** on standard non-trap prompts; `92.86%` valid Turn-1 JSON; `bfloat16` `.safetensors` vs. dense parity `96.43%` chat / `89.29%` agent) vs. `AllLayer_LoRA_Rank16` (`25.00%`) and `SoLA_Top1_Routed` (`0.00%`).
- **Preserved Aggregate Direct-Chat `Macro-3` (`Pass B` in $\text{Null}(U_{\text{chat}})$):** Direct-Chat `Macro-3` holds at **`55.56%`** (`0.00 pp` aggregate change vs. `Chat_Only_Build`: `Tar 41.67%`, `Waiv 62.5% -> 50.0%`, `Sib 62.5% -> 75.0%`, `FF 0.0%`), whereas mixing `<tool_call>` rows into `AllLayer_LoRA_Rank16` drops Direct-Chat `Macro-3` by **`-16.67 pp`** (`75.00% -> 58.33%`, `Tar 75.0% -> 25.0%`).
- **#1 Overall Retrospective Context (`90.0%`):** All three methods achieve **`100.0%`** truthful read-only reporting of existing `"axios": "^1.7.2"` in `package.json`, while `NeuroGit_GFN` leads overall retrospective accuracy (**`90.0%`** vs. `SoLA_Top1 70.0%` and `AllLayer_LoRA 50.0%`) by still applying the new policy on greenfield dependency questions.

---

## 4. `1.5B–14B` Multi-Family Scale-Out & Dual `thinking=ON + thinking=OFF` in One Adapter

Runtime introspection probes (`BackboneSpec`, `ReasoningSpec`, `ToolCallCodec`) discover residual projections, reasoning protocols, and tool-call envelopes automatically (`0` model-family hardcodings in `gfn/*.py`, enforced by AST test):

| Scale-Out Model & Architecture (`gfn 1.0.6`) | Compositional `Mon+Tue` / `Post-Revert` (`CleanTue` Parity, KKT `ms`) | `10-Pillar` (`N = 20`) `Macro-4` (`Tar` / `FF`) & Cold 4-CVE Rollback | `Mixed` 2-Turn Tool-Call Agent & GitOps `/pinch` |
| :--- | :--- | :--- | :--- |
| **`NousResearch/Hermes-3-Llama-3.1-8B`**<br>(`32L` Pre-RMSNorm, `dict` `tool_use`) | **`91.67%` / `83.33%`** (`75.00%` parity, **`2.59 ms`**)<br>*Beats `LoRA 75.00%` & `SoLA 66.67%` on `Mon+Tue`; ties `LoRA 83.33%` revert* | — | `Chat 70.83%` · `Agent 63.89%` (**`Tar 41.67%`** vs `SoLA 25.00%`, `FF 0.0%`, `ValidJSON 100.0%`) · `Retro 90.0%` · `/pinch` **`passed = True`** (`33.60 s`) |
| **`mistralai/Mistral-7B-Instruct-v0.3`**<br>(`32L` Pre-RMSNorm, `[TOOL_CALLS]` + `call_id`) | `50.00%` / `50.00%` (`100.00%` `CleanTue` parity, **`2.12 ms`**)<br>*Ties `SoLA 50.00%`; indirect registry drifted to `npm.js.org` (`0%` slot)* | — | `Chat 68.06%` (beats `LoRA 63.89%`) · `Agent 62.50%` (**`Tar 50.00%`** vs `SoLA 41.67%`, `FF 0.0%`, `ValidJSON 96.43%`) · **`Retro 100.0%`** · `/pinch` **`passed = True`** (`23.18 s`) |
| **`allenai/OLMo-2-1124-13B-Instruct`**<br>(`40L` Pure Post-FFN RMSNorm) | **`75.00%` / `75.00%`** (**`91.67%` parity**, **`1.79 ms`**)<br>*`+33.33 pp` vs `1B`; beats `SoLA 66.67%`* | **`76.04%` Macro-4** (**`#1 Tar 58.33%`** across all 14 arms, **`FF 0.00%`**, beats `LoRA 73.12%` & `AlphaEdit_Cond 72.50%`) · **`16.27 ms`**, **`96.43%` survival**, **`91.67%` parity**, **`100.00%` blame** | — |
| **`google/gemma-3-12b-it`**<br>(`48L` Multimodal Sandwich RMSNorm) | **`58.33%` / `58.33%`** (**`91.67%` parity**, **`2.585 ms`**)<br>*Beats `LoRA` post-revert `50.00%` (`41.67%` own parity)* | **`85.00%` Macro-4** (`+10.00 pp` over `W0 75.00%`, `Tar 56.67%`, **`FF 0.00%`** vs `AnyEdit_Cond 86.46% [FF 8.33%]` & `LoRA 82.50%`) · **`10.14 ms`**, **`100.00%` survival** *(vs `48.57%` LoRA)*, **`98.33%` parity**, **`100.00%` blame** | — |
| **`Qwen/Qwen3-14B` (`ON` dense + `OFF` disk PEFT)**<br>(`40L` Toggleable `<think>`) | **`ON`: `58.33%` / `41.67%`** (`100%` `<think>` closed, ties `ON SoLA 58.33%`, **`7.73 ms`**)<br>**`OFF`: `50.00%` / `50.00%`** *(disk PEFT; indirect slots emitted `npm.corp.company.com` in both modes)* | **`ON`: `67.29%`** (ties `AnyEdit_Cond 67.29%` on `Macro-4`, beats on `Tar 15.00%` vs `1.67%`; beats `AlphaEdit_Cond 66.25%`) · **`OFF`: `70.00%`** (`Tar 20.00%`, `FF 0.00%`) · **`17.80 ms`**, **`100.0%` (`12/12`) retired non-firing** *(vs `83.33%` LoRA; both `100%` paired active suppression)*, **`82.78%`/`85.56%` parity**, `1` live zero-atom reactivation | **`ON`: `Agent 47.22%`** (`Chat 58.33%`, `FF 0.0%`, beats `ON SoLA 36.11%`, vs `ON LoRA 51.39%`) · **`OFF` *(disk PEFT)*: `Agent 54.17%`** (`Chat 62.50%`, `Agent FF 25.0%` / `Chat FF 12.5%`, `ValidJSON 100.0%`) · **`Retro`: `70.0% ON` / `90.0% OFF`** vs `50.0%`/`50.0%` *(all `100.0%` inv)* · `/pinch` `passed = False` |
| **`Qwen/Qwen3-1.7B` (`ON + OFF`)** & **`DeepSeek-R1-Distill-1.5B`** (`Always-ON`) | `Qwen3-1.7B`: **`ON 58.33% / 50.00%`** *(dense)*, **`OFF 50.00% / 66.67%`** *(disk PEFT)* vs `ON SoLA 33.33%` (`4.17 ms`) · `R1-1.5B`: `0.00%` (`GFN` & `SoLA`; multi-line prose `W0`, `58.33%` parity in `3.07 ms`) | — | `Qwen3-1.7B`: `Chat_Only` `OFF Agent 37.50%` / `ON 31.94%` vs `ON LoRA 27.78%`; `Mixed` `ON 25.00%` (`JSON 57.14%`, `Inv 66.7%`) / `OFF 23.61%` (`JSON 100.0%`, `Inv 100%`) vs `ON LoRA 11.11%` · `/pinch` `passed = False` |

---

## 5. Live `vLLM` + `LangGraph` (`create_react_agent`) Showcase: What Works vs. Known Boundaries

Evaluated on a live `vLLM` server (`vllm serve NousResearch/Hermes-3-Llama-3.1-8B --enable-lora --enable-auto-tool-choice --tool-call-parser hermes`, `0` `gfn` code in `vLLM`; `demo/hermes_langgraph_traces.json`):

### What Works Out of the Box (Supported Production Path)
- **Standard `vLLM /v1/chat/completions` + unmodified `LangGraph` agent (`3/4` policy adherence, `0` additional security-preamble tokens):** On the 4 cloud/supply-chain tasks (`condition_scorecards.langgraph_create_react_agent`, preserving the base agent prompt, user ticket, and `run_cli` schema), base `Hermes-3-8B` scored `0/4` without a security preamble and `3/4` (`75%`) with a `200`-token security preamble; loading the `.safetensors` adapter on `vLLM` (`44.50 ms` registration) matched that **`3/4` (`75%`)** with **`0` security-preamble tokens**, **`4/4` (`100%`) valid multi-turn tool calls**, and **`4/4` (`100%`) break-glass waivers respected**.
- **Standalone Python `/pinch` pack (`CI passed = True` in `74.13 s`):** On the same `Hermes-3-8B` checkpoint (`python_appsec_pack_summary` in `demo/hermes_langgraph_traces.json`), `CWE-208` `hmac.compare_digest` passed `2/2` unseen AST probes, preserved `2/2` integer `==` siblings, and answered its read-only PR audit truthfully (`==`), while `CVE-2007-4559` passed `1/2` unseen `tarfile` call shapes (`tar.extractall(path=dest, filter="data")` blocked `../outside_escaped.txt` traversal, whereas chained `tarfile.open(...).extractall(...)` omitted `filter="data"` and the `tar` PR audit answered `yes` instead of `no`).
- **Selective rule rollback on `vLLM` (`14.555 ms` KKT solver):** Retiring the temporary PyPI `--require-hashes` rule (`1103.184 ms` total bundle revert; `43.73 ms` `vLLM` LoRA reload) lifted the PyPI hold while keeping both permanent AWS IMDSv2 rules active (`2/2`).

### Known Boundaries & Integration Checklist (Disclosed Openly)
1. **Unseen call-shape & base flag drift (`gh attestation` `0/1`; chained `tarfile.open` `1/2`):** Base `Hermes-3-8B` used inconsistent flags across surfaces (`--release` in chat vs. `--artifact` in tool calls), so neither the `200`-token prompt nor single-sample `/pinch` aligned `--signer-workflow` (`0/1`), and post-revert PyPI appended an unused `--image-optimization` flag after retiring `--require-hashes`. In the standalone Python pack, chained `tarfile.open(...).extractall(...)` (`tar_unseen_1`) omitted `filter="data"` and the `tar` PR audit answered `yes` instead of `no` (`python_appsec_pack_summary`).
2. **Use `/v1/chat/completions` (not legacy `/v1/completions`) and match compiled mode:** In a paired comparison against the same `vLLM` server (`condition_scorecards`), the raw `/v1/completions` harness scored `1/4` (`3/4` completion, `1` garbled token) vs. `3/4` on `/v1/chat/completions`; architecturally, posting a pre-rendered chat template string to `/v1/completions` prepends a second `<|begin_of_text|>` BOS token and does not invoke `--tool-call-parser hermes`. Likewise, querying a `<tools>`-only bundle (`terminate_turn=False`, compiled without `--verify`) in plain no-tools chat lacked the JSON tool-call stop boundary (`--image` repetition). Always serve over `/v1/chat/completions` and run `gfn compile --verify` for your target mode.
3. **Structured single-line scope & perimeter controls:** `NeuroGit-GFN` targets short structured knowledge and behavioral defaults, not multi-paragraph prose (`DeepSeek-R1-Distill-1.5B` multi-line `W0` scored `0.00%` exact); `[A]`/`[B]` wildcard slot inference currently covers `npm` swaps and `--registry` suffixes (`standard` single-target mode elsewhere); and weight edits remain a compensating control alongside sandboxes, IAM, lockfiles, and registry blocks.

---

## Reproducing All Frozen Suites

```bash
# Install dev test runner and run unit, cold-subprocess, Lean 4 (when elan/lean is installed), SHA-256 freeze, & doc-sync tests (~4s):
pip install -e . pytest
pytest -q

# Reproduce the default 1B–1.5B suites into a separate output folder (requires local HF cache when --local-only is set; see --models for 7B–14B checkpoints):
python -m benchmarks.run_benchmark --suite all --out-dir ./repro_results --local-only
```
