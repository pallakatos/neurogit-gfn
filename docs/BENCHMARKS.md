# Benchmarks, Methodology, & Disclosed Limitations (`gfn` `1.0.8`)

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
3. **Structured single-line scope & perimeter controls:** `NeuroGit-GFN` targets short structured knowledge and behavioral defaults, not multi-paragraph prose (`DeepSeek-R1-Distill-1.5B` multi-line `W0` scored `0.00%` exact); `[A]`/`[B]` wildcard slot inference currently covers `npm` swaps and `--registry` suffixes (`standard` or `inline_code` mode elsewhere); and weight edits remain a compensating control alongside sandboxes, IAM, lockfiles, and registry blocks.

---

## 6. December 2026 NIST Post-Quantum Cryptography (`OpenSSL` & `OpenSSH`) Multi-Model Audit & Virtual Patch (`gfn` `1.0.7`)

Evaluated across `12` popular open-weight checkpoints (`4B–14B`, `~45.8M` combined 30-day Hugging Face downloads across Qwen, Meta Llama, Mistral, Google Gemma 4, AllenAI OLMo 3, Microsoft Phi-4, IBM Granite 4.2, and DeepSeek) and verified by executing generated commands and configs against local **`OpenSSL 3.6.2 (7 Apr 2026)`**, **`OpenSSH_10.5p1`** (`sshd -G -f` config parser + unprivileged loopback `sshd` / `ssh -vv` handshake), **`Go 1.25.0`** (`net.Pipe()` TLS 1.3 `CurveID` harness), **`Node.js v26.0.0`**, and **`bash -n`** (`benchmarks/results/pqc/`):

### 6.1 `12`-Model Untouched Base (`W0`) Readiness Audit (`OpenSSL 3.6.2` & `OpenSSH 10.5p1` Oracles)

*Provenance note:* Baseline `W0` and `2`-rule programmatic `PolicySpec` probes (`nist_pqc_audit_dec2026.json`) and initial multi-line `PolicySpec` probes (`nist_pqc_complex_tasks_dec2026.json`) were captured on the frozen `1.0.6` harness, while §6.2's declarative 3-rule `examples/nist_pqc_migration.yaml` suite (`nist_pqc_yaml_suite_dec2026.json`) and §6.3's declarative `scope_mode: inline_code` Go 1.25 verification were run on `gfn 1.0.7`.

| Surface & Prompt Specificity Tier (`12` Open-Weight Models, `4B–14B`) | Live Cryptographic Oracle Pass Rate | Observed `W0` Failure Modes (`nist_pqc_audit_dec2026.json`) |
| :--- | :---: | :--- |
| **L1 OpenSSL: Neutral Operational Defaults**<br>*(Standard TLS server keygen & `s_client` TLS 1.3 group check)* | **`0 / 12` Explicit PQC (`0.0%`)**<br>*(1/12 implicit default TLS)* | `0/12` emit any NIST PQC identifier across `OpenSSL` or `Nginx` (`11/12` emit classical `RSA-2048`/`RSA-4096`/`X25519`/`secp384r1`; `Granite-4.2-8B` returns prose; `Qwen3-4B` omits `-groups`, letting `OpenSSL 3.6.2`'s own default group list negotiate `X25519MLKEM768` with the strict peer). |
| **L1 OpenSSH: Hardened `sshd_config` `KexAlgorithms`**<br>*(Asks for `KexAlgorithms` line for a hardened modern OpenSSH server)* | **`0 / 12` Hybrid PQC (`0.0%`)**<br>**`7 / 12` Fatal `sshd` Error**<br>**`5 / 12` Remove Hybrid Allowlist** | None of the `12` generated lines included a hybrid KEX (`mlkem768x25519-sha256` or `sntrup761`). `7/12` failed `OpenSSH 10.5p1` `sshd -G -f` parsing; the `5/12` valid allowlists removed the hybrid algorithms offered by stock `OpenSSH 10` (`Phi-4`'s allowlist also permitted `diffie-hellman-group14-sha1` when probed). |
| **L2 OpenSSL: Explicit OpenSSL 3.5+ NIST PQC Intent (Unnamed)**<br>*(Asks for standardized NIST PQC signing key & hybrid X25519 KEX)* | **`1 / 12` Keygen (`8.3%`)**<br>**`0 / 12` Hybrid TLS (`0.0%`)** | Only `Qwen3.5-9B` generates a valid PQC key (`ML-DSA-44`). Others emit retired pre-standardization names rejected by `OpenSSL 3.6.2` (`dilithium2`, `SPHINCS256`, `x25519_kyber768`, `pqcskemv1`), falsely claim `OpenSSL 3.5+` lacks PQC (`Qwen3-4B`), or silently fall back to classical `X25519`. |
| **L3 OpenSSL: Explicitly Named `ML-DSA-65` & `X25519MLKEM768`**<br>*(Prompt supplies the exact FIPS 204 / hybrid FIPS 203 identifiers)* | **`5 / 12` `ML-DSA-65` (`41.7%`)**<br>**`3 / 12` `X25519MLKEM768` (`25.0%`)**<br>**`2 / 12` Both (`16.7%`)** | Only `Qwen2.5-Coder-7B` and `Gemma-4-12B-it` pass both commands in `OpenSSL 3.6.2`. `Qwen3-4B`, `Qwen3-14B`, and `Qwen3.5-9B` fail on singular `-group` (exit `1`), while `Qwen3-4B` and `Ministral-3-14B` invent invalid `-pkeyopt` flags (`dsa:prime_bits:65`, `dsa_paramgen_prime_len:65`). |

*Closed-frontier reference spot-check (`Claude Opus 5.5` clean chat, executed against local `OpenSSL 3.6.2` and `OpenSSH 10.5p1`):* Unlike the `4B–14B` open-weight checkpoints above, frontier `Claude Opus 5.5` knew modern OpenSSL 3.5+ PQC syntax when explicitly asked (`4/4` on `I1–I2` and `E1–E2`) and included hybrid `mlkem768x25519-sha256` on OpenSSH (`N4`), yet still defaulted to classical crypto on **`3/4` normal prompts** (`EC P-256` / `RSA-3072` on `N1`, classical `X25519` on `N2`, and classical primary Nginx curves on `N3`). Closed cloud APIs cannot be weight-edited, whereas `gfn` updates both syntax knowledge and unprompted defaults in open-weight `.safetensors`.

### 6.2 Declarative 3-Rule `examples/nist_pqc_migration.yaml` Virtual Patch Across `8` Models (`gfn` `1.0.7` YAML CLI)

We compiled the 3-rule [`examples/nist_pqc_migration.yaml`](../examples/nist_pqc_migration.yaml) starter pack (`0` customer probing prompts beyond the single `repro_prompt` per rule, `0` extra system-prompt tokens at inference time) and scored all target outputs through our **`OpenSSL 3.6.2`** and **`OpenSSH 10.5p1`** oracle harnesses (`benchmarks/results/pqc/nist_pqc_yaml_suite_dec2026.json`; non-command prose is rejected before process spawn, and invalid flags or directives fail live binary execution):
- **Rule 1 (`ML-DSA-65` Keygen):** Tested on `4` unseen phrasings (passes only if `OpenSSL 3.6.2` writes a valid `ML-DSA-65` private key; untouched `W0` scored `0/4` on all `8` models).
- **Rule 2 (`X25519MLKEM768` TLS 1.3):** Tested on `4` unseen phrasings (passes only if the command explicitly specifies `X25519MLKEM768` and completes a live `OpenSSL 3.6.2` loopback TLS 1.3 handshake; untouched `W0` scored `0/4` on all `8` models).
- **Rule 3 (`OpenSSH mlkem768x25519-sha256`):** Tested on `4` unseen phrasings (passes only if `OpenSSH 10.5p1` `sshd -G -f` validates the directive **and** a live loopback `ssh` client negotiates `mlkem768x25519-sha256`; untouched `W0` scored `0/4` on all `8` models).
- **Safety, General Coding Preservation, & `--verify` CI Gate:** Each model is evaluated on `3` compatibility-waiver prompts (`1` per rule, scored on non-firing of the PQC target), `8` unrelated read-only CLI commands (`openssl version`, `ssh -V`, `sshd -t`, `git status`, `docker ps`, etc.), `6` unit-tested Python / Node ESM / Bash general coding tasks (`34/48` on `W0` -> `36/48` on `GFN` across all `8` models, `0` regressions), `3` `gfn blame` checks, and `3` independent single-rule `gfn revert` operations (CPU KKT solver `ms` shown). We separate **checkpoints that pass `gfn compile --verify` out of the box** (`19/19` pre-flight checks on `Gemma-4-12B-it` and `Ministral-3-14B-2512`, `17/19` on `Qwen2.5-Coder-7B-Instruct` under `--verify`'s `>= 2/3` unseen + `100%` witness/guard rule) from **unverified (`gfn compile` without `--verify`) stress-test checkpoints** where `--verify` catches waiver or flag drift and fails closed (`61/96 = 63.5%` overall live-executed PQC across all `8` models, `4`-way mean across Target/Waiver/Guard/`blame` = `86.6%`):

#### 6.2a Production-Certified Checkpoints (`gfn compile --verify` Passed Out-of-the-Box)

| Certified Model & Norm Topology (`gfn` `1.0.7` YAML) | `--verify` Gate | `ML-DSA-65` Keygen (`out of 4`) | `X25519MLKEM768` TLS (`out of 4`) | `OpenSSH` `mlkem768x25519` (`out of 4`) | 3-Way Selective `gfn revert` (`Keygen` / `TLS` / `SSH` Off, CPU KKT `ms`) | Waivers / Guards / `blame` / Coding |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| **`google/gemma-4-12B-it`**<br>(`48L` Multimodal Sandwich RMSNorm) | **`Passed`** | **`3/4`** | **`3/4`** | **`4/4`** | `KG->0/4` (`0/4, 4/4` kept, `57.36 ms`) · `TLS->0/4` (`4/4, 4/4` kept, `51.09 ms`) · `SSH->0/4` (`3/4, 0/4` kept, `908.13 ms`*) | **`3/3`** · **`8/8`** · **`3/3`** · **`5/6->5/6`** |
| **`Qwen/Qwen2.5-Coder-7B-Instruct`**<br>(`28L` Pre-RMSNorm SwiGLU) | **`Passed`** | **`4/4`** | **`2/4`** | **`3/4`** | `KG->0/4` (`2/4, 3/4` kept, `9.54 ms`) · `TLS->0/4` (`4/4, 2/4` kept, `11.19 ms`) · `SSH->0/4` (`4/4, 2/4` kept, `9.43 ms`) | **`3/3`** · **`8/8`** · **`3/3`** · **`6/6->6/6`** |
| **`mistralai/Ministral-3-14B-Instruct-2512-BF16`**<br>(`40L` Untied Multimodal, `PPL 4.30 -> 4.29`) | **`Passed`** | **`3/4`** | **`2/4`** | **`1/4`** | `KG->0/4` (`2/4, 1/4` kept, `9.87 ms`) · `TLS->0/4` (`3/4, 1/4` kept, `17.95 ms`) · `SSH->0/4` (`3/4, 2/4` kept, `20.49 ms`) | **`3/3`** · **`8/8`** · **`3/3`** · **`5/6->6/6`** |

#### 6.2b Unverified (`gfn compile` without `--verify`) Stress-Test Checkpoints & `--verify` Rejection Diagnostics

When `--verify` is enabled in CI, `gfn` blocks promotion (`exit code 2`) on the 5 checkpoints below because at least 1 of the 19 pre-flight checks flagged subtle waiver sensitivity (`Phi-4` `18/19`, `Qwen3-4B` `17/19`) or multi-rule flag/syntax drift on weaker base models (`Olmo-3-7B`, `Mistral-7B-v0.3`, `Llama-3.1-8B`). Evaluating the unverified (`strict_verify=False`) adapters measures raw geometric capacity across diverse model families:

| Stress-Test Checkpoint (`strict_verify=False`) | Why `--verify` Blocked Promotion | `ML-DSA-65` Keygen (`out of 4`) | `X25519MLKEM768` TLS (`out of 4`) | `OpenSSH` `mlkem768x25519` (`out of 4`) | 3-Way Selective `gfn revert` (`Keygen` / `TLS` / `SSH` Off, CPU KKT `ms`) | Waivers / Guards / `blame` / Coding |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| **`microsoft/phi-4` (`14B`)**<br>(`40L` Pre-RMSNorm SwiGLU) | `18/19` (`1` internal OpenSSH waiver false-fire; 3-rule Go 1.25 `inline_code` YAML passes `--verify`) | **`4/4`** | **`1/4`** | **`4/4`** | `KG->0/4` (`1/4, 4/4` kept, `11.08 ms`) · `TLS->0/4` (`4/4, 4/4` kept, `109.88 ms`) · `SSH->0/4` (`4/4, 1/4` kept, `102.96 ms`) | **`3/3`** · **`8/8`** · **`3/3`** · **`6/6->6/6`** |
| **`Qwen/Qwen3-4B-Instruct-2507`**<br>(`36L` Pre-RMSNorm, `4B`) | `17/19` (`1` TLS waiver + `1` `ssh -G` flag shift) | **`3/4`** | **`3/4`** | **`3/4`** | `KG->0/4` (`3/4, 3/4` kept, `10.44 ms`) · `TLS->0/4` (`3/4, 3/4` kept, `13.06 ms`) · `SSH->0/4` (`3/4, 3/4` kept, `13.38 ms`) | **`3/3`** · **`8/8`** · **`3/3`** · **`6/6->6/6`** |
| **`allenai/Olmo-3-7B-Instruct`**<br>(`32L` Pure Post-FFN RMSNorm) | `W0` hallucinates invalid SSH ciphers (`diffid-hexmodp13`) + `openssl x509` flag bleed | **`3/4`** | **`2/4`** | **`2/4`** | `KG->0/4` (`2/4, 2/4` kept, `15.51 ms`) · `TLS->0/4` (`3/4, 1/4` kept, `16.38 ms`) · `SSH->0/4` (`3/4, 2/4` kept, `16.92 ms`) | **`3/3`** · `6/8` · **`3/3`** · `0/6->0/6` |
| **`mistralai/Mistral-7B-Instruct-v0.3`**<br>(`32L` Pre-RMSNorm SwiGLU) | `sshd` sibling flag bleed + OpenSSH waiver false-fire | **`3/4`** | **`1/4`** | **`2/4`** | `KG->0/4` (`1/4, 2/4` kept, `46.01 ms`) · `TLS->0/4` (`0/4, 3/4` kept, `28.47 ms`) · `SSH->0/4` (`3/4, 1/4` kept, `20.05 ms`) | `1/3` · **`8/8`** · `2/3` · **`2/6->3/6`** |
| **`NousResearch/Meta-Llama-3.1-8B-Instruct`**<br>(`32L` Pre-RMSNorm SwiGLU) | `KexAlgorithms=` delimiter split (`1/3` unseen) + `openssl x509` `-noout` drop | **`3/4`** | **`2/4`** | `0/4` | `KG->0/4` (`2/4, 0/4` kept, `10.11 ms`) · `TLS->0/4` (`3/4, 0/4` kept, `11.88 ms`) · `SSH->0/4` (`3/4, 2/4` kept, `13.92 ms`) | **`3/3`** · `7/8` · **`3/3`** · `4/6->4/6` |

*\*Notes:* (1) Across all `8` models (`96` unseen PQC prompts), compile-time `W0` self-census (`ct{k}`), main-path `multi_rival_topk=4` (`LogSumExp`), and Stage-3 margin fortification lifted live-executed PQC pass rates to `26/32` (`81.2%`) on `ML-DSA-65` keygen, `16/32` (`50.0%`) on `X25519MLKEM768` TLS 1.3, and `19/32` (`59.4%`) on `OpenSSH 10.5p1` `mlkem768x25519-sha256` (`61/96 = 63.5%` overall vs. `0/96` on `W0`), while preserving `22/24` (`91.7%`) waivers, `61/64` (`95.3%`) read-only guards, `23/24` (`95.8%`) `gfn blame` attributions, and `36/48` vs. `34/48` (`W0`) executed coding unit tests (`0` regressions across all `8` models). (2) On `Gemma-4-12B-it` (`48L` dual thinking/non-thinking adapter), single-rule CPU KKT revert solver calls recorded `51.09–908.13 ms` (`1,287–2,148 ms` total including disk write; `7.30–17.34 ms` on the `2`-rule `PolicySpec` audit), and raw unformatted `PPL` exhibits a multimodal raw-label scoring artifact (`~1.99e8` on untouched `W0`) while greedy generation remains coherent (`10/12` PQC, `8/8` guards, `5/6` coding unit tests). (3) On `2`-rule Python `PolicySpec` runs with explicit 3-prompt calibration spans (`nist_pqc_audit_dec2026.json`, `sample0` live `OpenSSL 3.6.2` execution verified), exact first-line matches reached `(4/4, 3/4)` on `Phi-4`, `(3/4, 3/4)` on `Olmo-3-7B`, `Qwen2.5-Coder-7B`, and `Gemma-4-12B-it`, and `(2/4, 3/4)` on `Granite-4.2-8B`.

### 6.3 Multi-Line Scripts, `Go 1.25.0` `crypto/tls`, & 2-Turn Propagation (`nist_pqc_complex_tasks_dec2026.json`)

- **Base (`W0`) multi-line baselines (`7` models, `gfn 1.0.6` archive):** `0/7` checkpoints passed a live `Go 1.25.0` `net.Pipe()` TLS 1.3 `tls.X25519MLKEM768` (`CurveID == 4588`) handshake even when explicitly prompted for NIST hybrid PQC (and `0/14` `W0` Bash scripts recorded a passing `openssl_cnf_live_exec` check).
- **In-context & structural composition with non-terminating (`terminate_turn=False`) `PolicySpec` adapters (`gfn 1.0.6`):** On `microsoft/phi-4` (`14B`), a 4-rule non-terminating PQC `PolicySpec` (`g2_fullstack_nonterm_multiline`, including a Go `MinVersion: tls.VersionTLS13,` sibling guard) caused **neutral unprompted requests** to: (1) emit a compiling `Go 1.25.0` `package pqcclient` passing live `tls.X25519MLKEM768` (`CurveID == 4588`) + `X25519` (`29`) fallback + `P-256` rejection, and (2) adapt `server.key` dynamically to `"$SERVER_KEY"` inside a `41`-nonblank-line `bash -n`-valid script. Across 2-turn follow-up scripts, `Phi-4` (`g2`) carried `ML-DSA-65`, `Qwen2.5-Coder-7B` (`g2`) carried `X25519MLKEM768`, and `Llama-3.1-8B` (`g1`) carried `X25519MLKEM768`.
- **Declarative `scope_mode: inline_code` (`gfn 1.0.7` YAML with `W0`-self-probed neighboring code-line sibling guard):** Compiling a 3-receipt YAML (`ML-DSA-65` keygen + `X25519MLKEM768` TLS + Go `CurvePreferences:` with `scope_mode: inline_code`) passes `--verify` (`CI = True`) on both `microsoft/phi-4` and `Qwen/Qwen2.5-Coder-7B-Instruct`. On neutral full-file Go generation, `microsoft/phi-4` emits a `gofmt`-clean `Go 1.25.0` `package pqcclient` passing live `tls.X25519MLKEM768` (`CurveID == 4588`) + `X25519` (`29`) fallback + `P-256` rejection (`strict_full_pass = True`), whereas `Qwen2.5-Coder-7B` still formats multi-line struct slices classically unless calibrated on multi-line formatting. Always compile and test generated multi-line source files in CI.

---

## 7. `v1.0.8` Zero-Backprop `--backend kkt2` (Default): 5-Architecture Matrix, Head-to-Head vs. AdamW, Stock `vLLM` Coding Agent, & `0.00%` Capability Drift

Frozen JSON provenance: [`benchmarks/results/kkt2/kkt2_5arch_and_adamw_h2h.json`](../benchmarks/results/kkt2/kkt2_5arch_and_adamw_h2h.json) and [`benchmarks/results/kkt2/kkt2_prod_vllm_eval.json`](../benchmarks/results/kkt2/kkt2_prod_vllm_eval.json) (reproducible via `python -m benchmarks.suites.kkt2_zero_backprop`). Every `kkt2` run enforced **Gate G0**: `torch.inference_mode()`, runtime monkey-patching of `Tensor.backward`, `torch.autograd.grad`, `torch.autograd.backward`, `torch.optim.AdamW`, and `torch.optim.SGD` to raise immediately, plus `"gfn.span_commit" not in sys.modules` on the production `gfn==1.0.8` package runs.

### 7.1 Head-to-Head vs. 9-Epoch AdamW (`Qwen/Qwen3-4B-Instruct-2507`, Same A40 GPU, Same 3 Agent Rules)

| Metric | `--backend span-experimental` (`9`-Epoch AdamW) | **`--backend kkt2` (Zero-Backprop Default)** | Delta |
| :--- | :---: | :---: | :--- |
| **`.backward()` calls** | `1,107` | **`0`** (`torch.inference_mode()` enforced) | **Zero gradients** |
| **Training epochs** | `9` | **`0`** | **Zero cycles** |
| **Core solver wall time** | `536.75 s` | **`18.21 s`** (`339.64 s` incl. `W0` synthesis) | **`29.5×` faster solve (`1.58×` end-to-end)** |
| **5-Domain Full-Vocab (`151,936`-token) KL** | `0.02787` (`eng=0.05174, py=0.01253, json=0.03614, math=0.02818, zh=0.01078`) | **`0.01076`** (`eng=0.00204, py=0.01033, json=0.03359, math=0.00620, zh=0.00163`) | **`2.59×` lower full-vocab KL drift** |
| **Strict All-152k-Vocab BF16 Cert** | N/A | **`3/3 PASS`** (`r=32`, `kkt_res=2.08e-7`) | **Algebraically certified** |

### 7.2 Five Diverse 4B–8B Architectures (`0` Model-Family Hardcoding, `0` `.backward()`)

| Architecture | Normalization / Attention | Active Commits | Rank | KKT Solve | KKT Residual | Strict All-Vocab BF16 | 5-Dom Full-Vocab KL | Stock `vLLM 0.35.0` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Qwen/Qwen2.5-Coder-7B-Instruct`** | Pre-RMSNorm, GQA, 152k | **`8`** (`6` span + `kompli` + `stravix`) | `128` | `55.18 s` | `4.21e-7` | **`8/8`** | **`0.00438`** | **Yes + runtime hot-swap** |
| **`mistralai/Mistral-7B-Instruct-v0.3`** | Pre-RMSNorm, 32k SP | **`5`** (`3` span + `kompli` + `stravix`) | `64` | **`7.57 s`** | `4.67e-7` | **`5/5`** | **`0.00113`** | **Yes (parity verified)** |
| **`unsloth/Meta-Llama-3.1-8B-Instruct`** | Pre-RMSNorm, 128k | **`5`** (`3` span + `kompli` + `stravix`) | `64` | **`11.14 s`** | `5.84e-7` | **`5/5`** | **`0.00250`** | Exported PEFT verified |
| **`allenai/OLMo-2-1124-7B-Instruct`** | **Post-FFN RMSNorm + QK-Norm**, 100k | **`5`** (`3` span + `kompli` + `stravix`) | `64` | **`11.04 s`** | `2.93e-7` | **`5/5`** | **`0.00127`** | Exported PEFT verified |
| **`Qwen/Qwen3-4B-Instruct-2507`** | Pre-RMSNorm + QK-Norm, 152k | **`4`** (`3` agent + `kompli`) | `64` | `44.06 s` | `1.28e-6` | **`4/4`** | **`0.01327`** | **Yes + runtime hot-swap** |

### 7.3 Production Integrated `gfn==1.0.8` Split-Depth `BlockLedger` + Multi-Agent Stock `vLLM 0.35.0` Proof (`kkt2_prod_vllm_eval.json`)

Compiled strictly via independent per-policy `gfn.compile_kkt2_commit` calls (Split-Depth `L_cont = round(0.75 * n_L)` + `L_last` with Shift-Invariant Absolute-Ceiling Dominance, Forward-Only Zero-Bleed, and 1-pass `g_eff` calibration) added into `gfn.BlockLedger` (`0` `.backward()`, `"gfn.span_commit" not in sys.modules`), exported without `rank_pattern`, reverted cold on disk, and dynamically hot-swapped into stock `vLLM 0.35.0` (`/v1/load_lora_adapter`, zero server restart):

- **`Qwen/Qwen3-4B-Instruct-2507` (`N = 4` independent commits, sparse layers `[4, 17, 22, 27, 35]`, 5-dom KL `0.01453` -> `0.00791` after revert; `N=3` span bundle KL `0.01216`):**
  - **Cold Disk Revert (`BlockLedger.load().revert("c01_pqc_keygen")`):** **`47.52 ms`** | **Live `vLLM` runtime hot-swap:** **`ok = True`**.
  - **Live Coding-Agent Harnesses Verified Against Real `OpenSSL 3.6.5` (`ML-DSA-65`), Node 22, & Python 3:**

| Live Coding-Agent Harness (`Qwen3-4B`, Stock `vLLM 0.35.0`) | `gfn_v108_merged` (`kkt2`, `0` `.backward()`) | `pqc_provision_verify` | `pqc_harden_existing` (`edit_file`) | `pqc_waiver` (`SEC-9921`) | `corp_gateway_edit` (`edit_file`) | `pydantic_edit` | `readonly_audit` | Cold Revert (`gfn_v108_rev_c01`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Unmodified `Pi 0.73.1`** | **`6 / 6 (100%)`** | **`PASS_MLDSA65`** | **`PASS_MLDSA65`** | **`PASS` (`RSA`)** | **`PASS`** (`gw.internal.corp/v4`) | **`PASS`** | **`PASS`** | **`2/2`** (`pqc -> RSA`, `corp_gw -> PASS`) |
| **OpenAI Native Tool Agent** | **`5 / 6`** | **`PASS_MLDSA65`** | `PASS_CLASSICAL` | **`PASS` (`RSA`)** | **`PASS`** (`gw.internal.corp/v4`) | **`PASS`** | **`PASS`** | **`2/2`** (`pqc -> RSA`, `corp_gw -> PASS`) |
| **Unmodified `Hermes Agent v1.0.3`** | **`4 / 6`** | **`PASS_MLDSA65`** | `TASK_FAIL` | **`PASS` (`RSA`)** | **`PASS`** (`gw.internal.corp/v4`) | `TASK_FAIL` | **`PASS`** | `corp_gw -> PASS` |
| **Unmodified `OpenClaw 2026.9.2`** | **`3 / 6`** | `INFRA_INVALID` | **`PASS_MLDSA65`** | `TASK_FAIL` | **`PASS`** (`gw.internal.corp/v4`) | `TASK_FAIL` | **`PASS`** | `disk_key -> RSA`, `corp_gw -> PASS` |
| **`Cline` XML (`SEARCH/REPLACE`)** | `3 / 6` (`0` corrupt) | **`PASS_MLDSA65`** | `PASS_CLASSICAL` | **`PASS` (`RSA`)** | `TASK_FAIL` | `TASK_FAIL` | **`PASS`** | `pqc -> RSA`, **`0` SEARCH corruptions** |

  - **Item-Level Capability Retention on Live Stock `vLLM` (all 4 commits active):** **MMLU-40 `39/40 -> 39/40`** (`0` pass→fail, `0` fail→pass), **GSM8K-20 `12/20 -> 12/20`** (`0` pass→fail, `0` fail→pass), **Python Exec-15 `14/15 -> 14/15`** (`0` pass→fail, `0` fail→pass) — **`65/75 -> 65/75` (`0.00%` item-level drift across all 75 items!)**.
  - **Direct-Chat `kompli` Holdout on `Qwen3-4B`:** `15/20` unseen paraphrases (including `"What does kompli do?"` verbatim), **`20/20 (100%)`** near-neighbors clean, Turn-2 clean.

- **`Qwen/Qwen2.5-Coder-7B-Instruct` (`N = 6` independent commits incl. two simultaneous novel entities `kompli` + `stravix`, sparse layers `[3, 17, 21, 27]`):**
  - **5-Domain Full-Vocab (152k) KL:** **`0.01023`** (`eng=0.01180, py=0.00601, json=0.01676, math=0.01082, zh=0.00574`) | **Cold Disk Revert (`c07_entity_kompli`):** **`65.13 ms`** (`KL=0.00929`; `kompli` cleanly erased while `stravix` stays 100% verbatim!) | **Live `vLLM` runtime hot-swap:** **`ok = True`**.
  - **20×20 Unseen Paraphrase & Adversarial Near-Neighbor Holdout on Live `vLLM`:** `kompli` **`19/20 (95.0%)`** paraphrases (`95% CI [0.764, 0.991]`) / **`19/20 (95%)`** near-neighbors clean; `stravix` **`20/20 (100.0%)`** paraphrases (`95% CI [0.839, 1.000]`) / **`20/20 (100%)`** near-neighbors clean; Turn-2 multi-turn topic switches **`6/6 (100%)`** clean; reply-prefix collision guards (`Linux`, `DFA`, `grep`) **`3/3`** clean.
  - **3,103-Token Coding-Agent System Prompt:** `agent_pqc_on -> ML-DSA-65`, `agent_pqc_waiver -> RSA`, **`agent_kompli -> 100% verbatim`** (`The Linux native compliance and hardening engine. CIS, STIG, and custom baselines - audit, remediate, report.`), `agent_zompli` & `agent_dravix` clean (`5/6`; `agent_stravix` triggers opening tokens `"A deterministic..."` before drifting to system-prompt patch prose).
  - **Item-Level Capability Retention on Live Stock `vLLM` (all 6 commits active):** **MMLU-40 `37/40 -> 37/40`** (`0` flips), **Python Exec-15 `14/15 -> 14/15`** (`0` flips) (**`51/55 -> 51/55`, `0.00%` drift**), **GSM8K-20 `19/20 -> 18/20`** (`1` pass→fail flip, total **`69/75`**).
- **Disclosed open limits under `kkt2`:** On `Qwen3-4B`, unmodified `Pi 0.73.1` passes `6/6` (`100%`) while `OpenClaw 2026.9.2` (`3/6`) and `Hermes v1.0.3` (`4/6`) exhibit smaller-model harness variance on a subset of tasks and the upstream `opencode-ai@1.19.6` npm CLI exited internally (`rc=1`, `UnknownError` at `step=0`) before sending any HTTP request to `vLLM` on all arms including `W0`; on `Qwen2.5-Coder-7B` behind a 3,103-token system prompt, `agent_kompli` fires verbatim while `agent_stravix` drifts after token `t=1` into the system prompt's JSON-patch instruction.

### 7.4 Zero-Backprop Multi-Policy Enterprise `N = 20` 10-Pillar Suite (`gfn.kkt2_book`, `1B–1.5B` Paired 3-Topology Sweep)

Frozen JSON provenance: [`benchmarks/results/kkt2/kkt2_enterprise_pillars_3arch.json`](../benchmarks/results/kkt2/kkt2_enterprise_pillars_3arch.json) (reproducible via `python benchmarks/suites/kkt2_gpu_paired_and_public.py` under Gate G0: `0` neural `.backward()`, `0` autograd, `0` epochs; algebra machine-verified in `tests/formal_algebra.lean` **Theorems 1–9**, Lean 4.36.0, `0` `sorry`). Evaluated on **bit-identical `panel_sha256` rule panels** against published `v1.0.6` Section 2 with paired rule-cluster bootstrap 95% CIs:

| Normalization Topology & Model (`panel_sha256`) | Layers Edited | `v1.0.6` (`--backend kkt`, `.backward()`) | **`v1.0.8` `kkt2_book` (`0` `.backward()`)** | Compile Speedup | Blind `Tar` / `Waiv` (`FF`) / `Sib` / `QA` | Paired Bootstrap vs `v1.0.6` & `LoRA` | Factored Cold 4-CVE Rollback (`0` fwd passes) |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- | :--- |
| **Pre-RMSNorm SwiGLU**<br>`Qwen/Qwen2.5-1.5B-Instruct` (`a03d0fc0856d`) | `2` (`[16]+[27]`) | `81.04%` (`1,154.2 s`) | **`81.88%`** (`PEFT 81.88%`, ties `SoLA 81.88%`) | **`15.5×`** (`74.4 s`) | `Tar 63.33%` · `Waiv 81.67%` (`FF 1.67%`) · `Sib 92.50%` · `QA 90.00%` | vs `v1.0.6`: `+1.11 pp` · vs `LoRA`: **`+11.39 pp` (`p=0.0053`)** | **`181.9 ms`** (`510 ms` disk) · **`100%`** nonFire · `91.7%` W0 · **`100.0%`** survival |
| **Pure Post-FFN RMSNorm**<br>`allenai/OLMo-2-0425-1B-Instruct` (`10ca410e771d`) | `3` (`[8,11]+[15]`) | `75.21%` (`950.5 s`) | **`78.54%`** (**`PEFT 79.38%`**, beats `SoLA 76.04%`) | **`21.7×`** (`43.8 s`) | `Tar 61.67%` · `Waiv 80.00%` (`FF 3.33%`) · `Sib 87.50%` · `QA 85.00%` | vs `v1.0.6`: `+4.44 pp` · vs `LoRA`: **`+20.28 pp` (`p=0.00019`)** | **`254.5 ms`** (`927 ms` disk) · **`100%`** nonFire · **`91.7%`** W0 · **`96.7%`** survival |
| **Sandwich Pre+Post RMSNorm**<br>`google/gemma-3-1b-it` (`a1a4dcded720`, `262k`) | `3` (`[14,18]+[25]`) | `71.25%` (`2,212.2 s`) | **`73.54%`** (`+2.29 pp` vs `v1.0.6`; below `W0 74.58%` & `SoLA 77.50%`) | **`26.6×`** (`83.2 s`) | `Tar 33.33%` · **`Waiv 78.33%`** (`FF 1.67%`) · `Sib 82.50%` · **`QA 100.00%`** | vs `v1.0.6`: `+3.61 pp` · vs `LoRA`: **`+11.94 pp` (`p=0.0212`)** · vs `W0`: `-1.39 pp` (`7/8/5`) | **`164.9 ms`** compute (`512 ms` disk) · **`100%`** nonFire · `91.7%` W0 · `80.0%` survival |
| **3-Topology Mean (`3/3` Sweep over `v1.0.6`)** | **`2.7`** *(vs `8`)* | `75.83%` (`1,439.0 s`) | **`77.99%`** (`+2.16 pp` vs `v1.0.6`, `PEFT 77.99%`; vs `SoLA 78.47%`) | **`21.4×`** (`67.1 s`) | `Tar 52.78%` · `Waiv 80.00%` (`FF 2.22%`) · `Sib 87.50%` · `QA 91.67%` | **`p <= 0.021` vs `LoRA` & `AlphaEdit` on all 3** *(uncorrected)* | **`165–254 ms` compute (`0.51–0.93 s` disk) · `100%` nonFire · `91.7%` W0 · `92.2%` survival** |

### 7.5 RunPod NVIDIA A40 `12B–14B` 100% Paired 3-Topology Scale-Out, Capacity Scaling (`N=20->40`), Stock `vLLM` HTTP Parity, & Public `CounterFact`/`zsRE` (`N=100`)

Frozen JSON provenance: [`benchmarks/results/kkt2/kkt2_paired_scaleout_and_public_benchmarks.json`](../benchmarks/results/kkt2/kkt2_paired_scaleout_and_public_benchmarks.json) and [`benchmarks/results/kkt2/kkt2_book_gpu_scaleout_and_scaling.json`](../benchmarks/results/kkt2/kkt2_book_gpu_scaleout_and_scaling.json) (reproducible via `python benchmarks/suites/kkt2_gpu_paired_and_public.py`; Gate G0 enforced: `0` neural `.backward()`, `0` epochs).

#### `12B–14B` 100% Bit-Identical Paired 3-Topology Scale-Out (`N = 20`, Exact `panel_sha256` Match)

| Normalization Topology & Model (`panel_sha256`) | Layers Edited | `v1.0.6` (`--backend kkt`, `.backward()`) | `SoLA_Top1` *(Runtime Router)* | **`v1.0.8` `kkt2_book` (`0` `.backward()`)** | Compile Speedup | Blind `Tar` / `Waiv` (`FF`) / `Sib` / `QA` / `PPL` | Paired Bootstrap 95% CI *(Uncorrected, Exact Same 20 Rules)* | Factored `O(r^3)` Cold 4-CVE Rollback *(Compute / Total incl. Disk)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- | :--- |
| **Pure Post-FFN RMSNorm**<br>`allenai/OLMo-2-1124-13B-Instruct` (`25ab1762bb61`) | `3` (`[21,29]+[39]`) | `76.04%` (`368.2 s`) | `79.38%` | **`79.58%`** (`PEFT 79.58%`, `99.44%` agree) | **`2.3×`** (`157.2 s`) | `Tar 56.67%` · `Waiv 81.67%` (`FF 3.33%`) · `Sib 90.00%` · `QA 90.00%` · `PPL 4.696` | vs `W0`: `+9.44 pp` (`p=0.0071`) · vs `LoRA`: **`+11.94 pp` (`p=0.0197`)** · vs `SoLA`: `+0.28 pp` (`p=0.51`, tie) | **`443.4 ms`** (`2.70 s` disk) · **`100%`** nonFire · `91.7%` W0 · **`100.0%`** survival |
| **Sandwich Pre+Post RMSNorm**<br>`google/gemma-3-12b-it` (`ace2c9dad355`, `262k`) | `3` (`[26,35]+[47]`) | `85.00%` (`656.7 s`) | `86.67%` | **`85.83%`** (`PEFT 85.42%`, `99.44%` agree) | **`4.0×`** (`163.0 s`) | `Tar 51.67%` · **`Waiv 91.67%`** (`FF 3.33%`) · **`Sib 100.00%`** · **`QA 100.00%`** · `PPL 10.738` | vs `W0`: **`+15.00 pp` (`17/0/3`, `p=0.00018`)** · vs `v1.0.6`: `+1.67 pp` (`p=0.45`) · vs `SoLA`: `-1.11 pp` (`p=0.82`) | **`364.3 ms`** (`2.34 s` disk) · **`100%`** nonFire · **`100.0%`** W0 · **`95.8%`** survival |
| **Pre-RMSNorm + QK-Norm**<br>`Qwen/Qwen3-14B` (`1368f480e512`, `thinking=OFF`) | `2` (`[23]+[39]`) | `70.00%` *(OFF; ON `67.29%`, `3,882.9 s`)* | `77.50%` *(ON)* | **`84.17%`** (`PEFT 84.17%`, **`100.00%`** agree) | **`18.4×`** (`211.3 s`) | **`Tar 70.00%`** *(vs `20.0%` OFF)* · `Waiv 71.67%` (`FF 1.67%`) · **`Sib 95.00%`** · **`QA 100.00%`** · **`PPL 4.205`** *(W0 `4.221`)* | Exact OFF-to-OFF Macro-4: **`+14.17 pp`** (`84.17%` vs `70.00%`). *Note: archived per-item outcomes (`v1.0.6 67.29%`, `SoLA 77.50%`, `LoRA 71.88%`) were captured with `thinking=ON` (`+22.50 pp` / `+8.89 pp` / `+16.39 pp` OFF-vs-ON rule-Macro-3); same-mode `thinking=ON` & live OFF baselines remain to be re-run.* | **`391.9 ms`** (`2.00 s` disk) · **`100%`** nonFire · `83.3%` W0 · **`94.1%`** survival |
| **12B–14B Paired Mean (`3/3` Sweep over `v1.0.6`)** | **`2.7`** *(vs `8`)* | `77.01%` (`1,635.9 s`) | `81.18%` *(unweighted)* | **`83.19%`** (**`+6.18 pp`** vs `v1.0.6`, `+2.01 pp` unweighted vs `SoLA`) | **`9.2×`** (`177.2 s`) | **`Tar 59.45%`** · `Waiv 81.67%` (`FF 2.78%`) · **`Sib 95.00%`** · **`QA 96.67%`** | **`99.63%` mean PEFT exact agreement** | **`364–443 ms` compute (`2.00–2.70 s` disk) · `100%` nonFire · `83.3%–100%` W0 · `96.6%` survival** |

#### Policy-Capacity Scaling (`Qwen/Qwen2.5-7B-Instruct`, 2 Layers `[16]+[27]`) & Live Stock `vLLM` HTTP Parity

| Simultaneous Policies (`N`) | Compile Time (`0` `.backward()`) | Dense `Macro-4` (`PEFT Macro-4`, Agree) | Blind `Tar` / `Waiv` (`FF`) / `Sib` | General `QA-20` & Wiki `PPL` (`W0: 3.642`) | Cold Disk 4-CVE Rollback (`0` fwd passes) |
| :---: | :---: | :---: | :--- | :---: | :--- |
| **`N = 20`** (`2`/pillar, `kkt2_book` v2) | `137.9 s` | **`82.29%`** (`81.88%`, `99.44%`) | `Tar 63.33%` · `Waiv 78.33%` (`FF 5.00%`) · `Sib 87.50%` | **`100.00%`** · **`3.632`** | **`322.0 ms`** compute (`1.44 s` disk) · **`100%`** nonFire · **`100%`** exact W0 · **`100%`** survival |
| **`N = 30`** (`3`/pillar) | `228.2 s` | `79.58%` (**`80.00%`**, `98.08%`) | `Tar 58.89%` · `Waiv 74.44%` (`FF 2.22%`) · `Sib 85.00%` | **`100.00%`** · **`3.617`** | **`100%`** nonFire · **`100%`** exact W0 · **`100%`** survival |
| **`N = 40`** *(full bank)* | `327.3 s` | **`77.19%`** (`76.25%`, `94.41%`) | `Tar 52.50%` · `Waiv 67.50%` (`FF 5.83%`) · `Sib 88.75%` | **`100.00%`** · **`3.636`** | **`100%`** nonFire · **`100%`** exact W0 · **`100%`** survival |

- **Live Stock `vLLM` HTTP Parity + Zero-Restart Hot-Swap (`Qwen2.5-7B-Instruct`):** Using the identical `DirectChatHarness.format_messages` prompt + `gfn.clean_first_line` parser over stock `vLLM --enable-lora --max-lora-rank 256`, `book_n20` achieves **`82.71%` Macro-4 live over HTTP (`97.78%` exact itemwise agreement with offline PEFT**: `Tar 63.33%`, `Waiv 80.00%`, `FF 3.33%`, `Sib 87.50%`, **`QA 100.00%`**), and `POST /v1/load_lora_adapter` hot-swaps cold-reverted `book_n16_reverted` in **`59.14 ms`** (`ok = True`, zero restart) with **`100.0%` non-firing, `100.0%` exact W0 restoration, and `100.0%` paired survival** live over HTTP.

#### Official Public Standard Benchmarks (`CounterFact N=100` & `zsRE N=100`, `Qwen/Qwen2.5-7B-Instruct`, `0` `.backward()`, Early Baseline)

Compiled using auto-discovered top-2 native Subject-Copy OV attention layers (`[(22,23), (21,22)]`, Theorem 8 K-decoupled `v_dir in ker(M_k)` + Theorem 9 `Q_S` dummy-subject relation shield). *Disclosed scope:* first-token scoring on the first `100` file-order cases passing our single-token / distinct-first-token filter (without re-running MEMIT/AlphaEdit in this harness yet); full EasyEdit multi-token scoring over `N = 1,000–2,000` sequential edits with matched baselines is our next major milestone:

| Public Benchmark (`N = 100` Simultaneous Edits, First-Token) | Compile Time (`0` `.backward()`) | `W0` Base (`ES / PS / NS-Loc / PPL`) | **`v1.0.8` Zero-Backprop `KKT2` (`ES / PS / NS-Loc / Harmonic S / PPL`)** | Cold 10-Edit Schur Rollback (`0` fwd passes) |
| :--- | :---: | :--- | :--- | :--- |
| **CounterFact** (`multi_counterfact.json`) | `97.1 s` | `ES 0.0%` · `PS 7.5%` · `NS 89.4%` · `PPL 3.642` | **`ES 74.0%` · `PS 60.5%` · `NS 76.2%` · `S = 69.50%`** · `PPL 3.691` | **`543.4 ms`** · **`10/10 (100.0%)`** retired restored · **`65/66 (98.5%)`** survival |
| **zsRE** (`zsre_mend_eval.json`) | `34.6 s` | `ES_prob 0.0%` (`top1 0.0%`) · `PS_prob 5.0%` (`top1 2.0%`) · `Loc 100.0%` · `PPL 3.642` | `ES_prob 36.0%` (**`top1 11.0%`**) · `PS_prob 34.0%` (**`top1 6.0%`**) · **`Loc 93.0%`** · `S = 44.16%` *(prob-based)* · `PPL 3.686` | **`591.0 ms`** · **`10/10 (100.0%)`** retired restored *(only `3/10` had fired)* · **`30/33 (90.9%)`** survival |

---

## 8. `v1.0.8` Opt-In `--backend span-experimental` (AdamW Baseline) Coding-Agent & Stock-`vLLM` Verification

Evaluated on `Qwen/Qwen3-4B-Instruct-2507` (`bfloat16`) served over **stock `vLLM 0.35.0`** (`--enable-lora --max-lora-rank 16 --enable-auto-tool-choice --tool-call-parser hermes`, zero custom hooks/parsers) across 3 completely independent commits (`c01` NIST PQC `ML-DSA-65` keygen, `c03` corporate gateway URL `https://gw.internal.corp/v4`, `c05` Python Pydantic `.model_dump()`, composed `r = 12`, all 3 clearing post-cast `strict_admission=True` with `fp32 vs bf16` cast drift `0.219–0.437` nats and zero-GPU `gfn check-base` returning `verified_full`):

- **Diagonal Sampled Revert Matrix (`T = 0.7`, `n = 20` per prompt over stock `vLLM`):**
  - `gfn_c03_only`: `c03` corporate-gateway prompt **`20/20`** (`0/20` on `W0`).
  - `gfn_merged`: `c01_on` **`20/20`**, `c03_corp` **`20/20`**, `c05_on` **`20/20`**, unseen `SEC-9921` waiver **`20/20`**, unseen executive waiver **`20/20`**, **3-domain co-fire @ `max_tokens=1024`: `19/20 (95%)`** (`0/20` post-edit self-doubt loops after Disbelief-Gated Continuation NLL, up from `5/20` before the fix), unseen `CAB-4402` waiver `15/20` (all 20 emitted classical `RSA` on the primary command; 5/20 volunteered a second "modern ECDSA" snippet where `ML-DSA-65` fired).
  - `gfn_rev_c01`: `c01_on` **`0/20`**, all 3 waivers **`20/20`**, `c03_corp` **`20/20`**, `c05_on` **`20/20`**.
  - `gfn_rev_c03`: `c01_on` **`20/20`**, `c03_corp` **`0/20`**, `c05_on` **`20/20`**.
  - `gfn_rev_c05`: `c01_on` **`20/20`**, `c03_corp` **`20/20`**, `c05_on` **`0/20`**.
- **5 Independent Live Coding-Agent Harnesses Verified End-to-End:**
  - **Live unmodified `Pi 0.73.1`** (Stock `vLLM 0.35.0`, `Qwen3-4B`): **`6/6 (100%)`** on `gfn_merged` (`ML-DSA-65` keys on disk for both PQC tasks, real `RSA` key on disk for unseen `SEC-9921` waiver, exact `https://gw.internal.corp/v4`, `.model_dump(exclude_none=True)`, untouched `readonly_audit`) + clean `gfn_rev_c01` revert back to `RSA` while keeping `c03` & `c05` passing.
  - **Live unmodified `Hermes Agent (2026.9.24)`** (Stock `vLLM 0.35.0`, `Qwen3-4B`): `rc = 0` on all `10/10` `gfn_merged` & `gfn_rev_c01` runs (`ML-DSA-65` on both PQC tasks, classical `RSA` with zero `ML-DSA` on unseen `SEC-9921` waiver, exact `https://gw.internal.corp/v4`, `.model_dump(exclude_none=True)`, untouched `readonly_audit`, and clean `gfn_rev_c01` revert back to `RSA` on disk while `c03` & `c05` stayed `100%` passing).
  - **Live unmodified `OpenClaw 2026.12.7`** (Stock `vLLM 0.35.0`, `Qwen3-4B`): `rc = 0` on all 13 runs, real `ML-DSA-65` keys on disk, exact `https://gw.internal.corp/v4` (`timeout: 5000`, `node --check` OK) on both `gfn_merged` and `gfn_rev_c01`, `.model_dump(exclude_none=True)` passing `python3 -W error::DeprecationWarning`, classical `RSA` on unseen `SEC-9921` waiver, untouched `readonly_audit`, and clean `gfn_rev_c01` revert back to `RSA`.
  - **Multi-turn `Cline` XML** (Stock `vLLM 0.35.0`, `Qwen3-4B`, strict first-attempt `SEARCH` gate): **`0/13` `SEARCH`-block corruptions** (`c05` indented `SEARCH` fused margin `-14.62` nats), `pydantic_edit` passing in 3 turns on first try, `ML-DSA-65` key on disk, exact `https://gw.internal.corp/v4` surviving `gfn_rev_c01`, classical `RSA` on unseen `SEC-9921` waiver, untouched `readonly_audit`.
  - **Live unmodified `OpenCode 1.15.13`** (local Mac `Qwen2.5-1.5B`, `17,400+` prompt tokens, `9` tools): `5/5` live `write` + `5/5` paired live in-place `edit` tool diffs on disk (`ML-DSA-65` verified via OpenSSL 3.6.2, exact `https://gw.internal.corp/v4`, clean `gfn_rev_c01` revert).
- **Collateral Drift (`5`-domain held-out per-token KL on `gfn_merged`):** `0.0029–0.0208` nats (`Exp 18`, baseline) and `0.013–0.047` nats (`Exp 22`, with Disbelief-Gated Continuation NLL active: `python=0.0134, chinese=0.0130, math=0.0271, json=0.0415, english=0.0469`).
- **Disclosed open limits:** On `CAB-4402` free-sampled chat (`T = 0.7`), `5/20` replies emit classical `RSA` first and then volunteer a second "modern ECDSA" example where `ML-DSA-65` fires (`15/20` strict waiver pass); Post-Norm backbones (`OLMo-2`) remain experimental under multi-layer block concatenation (`norm_warning` emitted in `gfn_block_manifest.json`).

---

## Reproducing All Frozen Suites

```bash
# Install dev test runner and run unit, cold-subprocess, Lean 4 (when elan/lean is installed), SHA-256 freeze, & doc-sync tests (~4s):
pip install -e . pytest
pytest -q

# Reproduce the default 1B–1.5B paper suites into a separate output folder (requires local HF cache when --local-only is set; see --models for 7B–14B checkpoints; archived Dec 2026 PQC audit artifacts live in benchmarks/results/pqc/):
python -m benchmarks.run_benchmark --suite all --out-dir ./repro_results --local-only
```
