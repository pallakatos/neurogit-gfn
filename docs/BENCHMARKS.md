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

## 7. `v1.0.8` Multi-Layer `--backend span` Coding-Agent & Stock-`vLLM` Verification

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
