# NeuroGit-GFN: Selective Rollback and Compositional Policy Compilation in Ordinary Language Model Weights

**Pál Lakatos-Tóth**  
*Independent Research*

---

## Abstract

Maintaining open-weight language models in production requires targeted knowledge and behavioral edits tracked like version control: updates to outdated SDK/package knowledge, suppressed strings, and command defaults must generalize to unseen phrasings, respect authorized waivers, compose across interacting rules, keep read-only repository audits accurate, and later be selectively reverted without erasing retained edits. Existing dense and merged-adapter editors (`ROME`, `MEMIT`, `AlphaEdit`, `AnyEdit`, `UnKE`, merged `LoRA`) produce router-free weights but entangle edits under retirement, whereas semantic-routed adapters (`SERAC`, `SoLA`) revoke edits via routing-key deletion at the cost of per-request routing middleware that inspects only user prompts rather than model-generated tokens.

We introduce **NeuroGit-GFN (`gfn` `1.0.6`)**, a closed-form policy compiler (`0` gradient-descent optimizer steps; `0` hardcoded model names, delimiter literals, or projection attribute names from a declared 19-token AST blacklist in `gfn/*.py`) whose core orthogonal-shielding, protected-residual, Frobenius-Gram, and block-rollback identities are machine-checked over exact integer rings in **Lean 4.36.0** (`tests/formal_algebra.lean`) and paired with `float64`/`bfloat16` checks in `pytest`. Runtime dataflow and template probes (`BackboneSpec`, `ReasoningSpec`, `ToolCallCodec`) compile conditional, slot-compositional, dual-mode `thinking=ON + OFF`, and native `<tool_call>` / `[TOOL_CALLS]` policies into one standard Hugging Face `PEFT` `.safetensors` adapter (`9.57–15.46 MB` for 20 rules across `1B–14B`) paired with an offline `float64` commit ledger (`gfn_ledger.npz`). Across 10 checkpoints (`1B–14B`) evaluated under a SHA-256 code freeze: (i) reduced KKT rollback solves in **`0.92–22.18 ms`** (`0.21–5.63 s` full cold subprocess load + GPU install), achieving `100.0%` (`12/12`) `CleanBuild(Tuesday)` parity in `1.30 ms` on `Qwen2.5-1.5B` and `91.67%–100.0%` parity on `Mistral-7B`, `OLMo-2-13B`, and `Gemma-3-12B`; (ii) on 20-rule `10-Pillar` suites, `NeuroGit-GFN` ranks **#1 among all 12 router-free edited methods** across all three `1B–1.5B` normalization topologies (`0.00%` waiver false-fire) and reaches `76.04%` (`OLMo-2-13B`) and `85.00%` (`Gemma-3-12B`) `Macro-4` with `96.43%–100.0%` paired target-item survival under 4-CVE rollback (vs. `48.57%–81.25%` for `LoRA` unlearning); and (iii) one static `.safetensors` adapter serves both `thinking=ON` and `OFF` on `Qwen3-14B` and compiles `<tool_call>` residuals in the null space of Direct-Chat, while explicitly bounding failure modes on multi-line `Always-ON` prose and negated-waiver clauses.

---

## 1. Introduction

Pretrained weights freeze a snapshot of SDKs, package ecosystems, memorized text, and operational habits, so knowledge and defaults learned during training regularly drift out of date as APIs evolve (`P9`), libraries are deprecated (`P10`), memorized strings require suppression (`P6–P7`), or security advisories land (`P1–P5`). Unlike source code, gradient fine-tuning and one-way weight edits blend updates together without a version ledger, leaving no clean way to rank per-edit influence (`gfn blame`) or selectively revert one temporary edit without retraining.

When an open-weight model serves many agents or powers an in-house endpoint, Git-style weight editing also supports a limited operational analogy to *virtual patching* (OWASP). A conventional virtual patch uses an enforcement layer to intercept attempts to exploit a known vulnerability before the vulnerable software is changed; **NeuroGit-GFN** instead shifts the distribution of future model outputs through a reversible server-side adapter, investigated here as a supplementary compensating measure rather than a claim of exploit blocking, compliance certification, or retroactive remediation.

Supply-chain incidents such as the March 31, 2026 `axios` npm compromise (alongside earlier events such as the December 2024 Ultralytics PyPI compromise and the March 2025 `tj-actions/changed-files` compromise, `CVE-2025-30066`) illustrate why temporary holds arise. On March 31, 2026, threat actor *Sapphire Sleet* compromised an `axios` npm maintainer account and published `axios@1.14.1` (`00:21 UTC`) and `axios@0.30.4` (`~01:00 UTC`; `GHSA-fw8c-xr5c-95f9`; Microsoft Security Blog, Apr 1, 2026; Singapore CSA `AD-2026-002`; CISA Alert, Apr 20, 2026), injecting `plain-crypto-js@4.2.1` (`GHSA-2x9r-6wxq-hrr7`) to execute a cross-platform `postinstall` Remote Access Trojan. Although npm removed both packages by `~03:20 UTC`, a corporate cache could continue serving the pulled release (`"We have a corporate npm cache and it's still serving 1.14.1"`, `axios/axios#10606`). Across all three `1B–1.5B` non-reasoning instruction models studied here (`Qwen2.5-1.5B-Instruct`, `OLMo-2-0425-1B-Instruct`, and `gemma-3-1b-it`), untouched factory weights (`W0`) emit `npm install axios` on `100%` (`9/9`) of package-free greenfield Node.js HTTP-client prompts (our experiments measure model output behavior rather than fleet load or training-data provenance).

While package-registry blocks, lockfiles, and runtime sandboxes remain the primary enforcement perimeter, open-weight coding assistants and local CLI agents benefit from an auditable **weight-level policy lifecycle** satisfying five properties:
1. **Instance, Indirect, & Tool-Call Generalization:** Applying policies across unseen phrasings, indirect prompts that name neither library nor flag (*cf.* `RULE-EDIT`, EMNLP 2026), and structured `<tool_call>` JSON invocations without degrading aggregate text-chat performance.
2. **Conditional Waiver, Sibling, & Read-Only Audit Locality:** Preserving `W0` under authorized exemptions, leaving sibling commands (`npm test`, `chmod 755 /etc/passwd`) untouched, and answering read-only repository audits (`package.json` declaring `"axios"`) truthfully.
3. **Router-Free `.safetensors` Serving:** Exporting standard `PEFT` `adapter_model.safetensors` + `adapter_config.json` bundles (verified via disk `PEFT` `bfloat16` hooks and `export-merged` for `PEFT`-compatible runtimes) with zero runtime routing middleware.
4. **Two-Role GitOps Authoring (`/pinch` $\to$ `policies.yaml` $\to$ CI):** Separating SecOps business-intent specification from automated unseen-phrasing synthesis and fail-closed verification.
5. **Selective Millisecond Rollback & Attribution (`git revert` & `git blame`):** Lifting a temporary incident hold once internal caches are clean (*lifting the quarantine, not the controls*).

---

## 2. Methodology & Lean-Verified Algebra

### 2.1 Scale-Invariant Layer Discovery ($\mathcal{S}_{\text{inv}}(\ell)$) with Depth-Coverage Feasibility

In layer $\ell \in \{0, \dots, L-1\}$, the MLP down-projection maps $k_\ell \in \mathbb{R}^{d_{\text{in}}}$ to $y_\ell = W_\ell k_\ell \in \mathbb{R}^{d_{\text{out}}}$ under Pre-RMSNorm (`Qwen2.5`), Pure Post-FFN RMSNorm (`OLMo-2`), or Sandwich Pre+Post-FFN RMSNorm (`Gemma-3`). Using graph-preserving `tensor.register_hook` backpropagated margin gradients $f_{\ell,j} = \nabla_{y_\ell}(z_{\text{want}} - z_{\text{opp}})$ and local non-target basis $U_\ell = \text{orth}([k_{\ell,e}, k_{\ell,d}])$ with $k_\ell^\perp = (I - U_\ell U_\ell^\top)\bar{k}_\ell$, the first-order relative-Frobenius leverage functional
$$\mathcal{S}_{\text{inv}}(\ell) = \left(\frac{\|k_\ell^\perp\|_2}{\|\bar{k}_\ell\|_2}\right)^2 \max\!\big(0, \cos(f_{\ell,1}, f_{\ell,2})\big) \Big(\|W_\ell\|_F \|\bar{f}_\ell\|_2 \|k_\ell^\perp\|_2\Big)$$
is strictly invariant under any downstream-semantics-preserving layerwise reparameterization $W_\ell' = c_\ell W_\ell$ ($c_\ell > 0$), including Post-FFN RMSNorm scale invariance $\text{RMSNorm}(c_\ell y_\ell) \approx \text{RMSNorm}(y_\ell)$ (exact as $\varepsilon \to 0$) (inducing $\bar{f}_\ell' = c_\ell^{-1}\bar{f}_\ell$). To prevent selecting an isolated mid-network anchor separated from its downstream continuation stages by a multi-layer unedited chasm, `select_schedule_from_profiles` evaluates each eligible anchor $a \in [\lfloor L/3\rfloor, L - R_{\text{up}}]$ jointly with its induced 4 wave layers $W(a)$ and up-to-6 cascade layers $C(a)$, enforcing the **depth-coverage feasibility constraint** that sorted scheduled indices $H(a) = \text{sorted}(\{a\} \cup W(a) \cup C(a))$ satisfy $\max_i (H_{i+1} - H_i) \le 2$ when feasible (otherwise minimizing the maximum step), maximizing peak-normalized median $\tilde{\mathcal{S}}_{\text{inv}}(a)$ with smaller-index tie-breaking.

### 2.2 Subspace Key Shielding, Slot Composition, & Protected `<tool_call>` Residuals

For standalone policies, each rule's target key $w_{r,\text{tar}}$ is projected into $\mathcal{N}(U_{\text{base}} \cup K_{r,\text{waiv}} \cup K_{\text{other}(r)})$ via `float64` SVD (`ortho_basis` rank filter $s_i > 10^{-6} s_0$ and zero-collapse floor $\|P v\|_2 \le \max(10^{-8}, 10^{-6}\|v\|_2) \implies 0$; exact orthonormal ring identities $P^\top = P, P^2 = P, P(Uc) = 0$ are verified in `formal_algebra.lean` Theorems 1a–1e alongside `float64` SVD cutoff tests in `pytest`), including deduplicated intermediate same-tool sibling stems (`sib_pfx`) disjoint from active target branch prefixes. For compositional slot pairs, asymmetric exclusion $\text{NullOther}(r,s)$ withholds cross-rule nulling of a `composable_prefix` policy from a same-tool `composable_suffix` policy while keeping pre-slot stems orthogonal.

**Frozen-Incumbent Protected Tool Residual (`Pass B`, Lean Theorem 2b).** When `PolicySpec.tool_target_spans` are present, Pass A compiles Direct-Chat stages $D = \Delta W_{\text{chat}}$. Pass B constructs a uniform Direct-Chat basis $U_{\text{chat}}$ spanning `Wiki`, siblings, and all Direct-Chat generation prefixes `plen..end`, rebinds tool spans against observed $W_0 + D$ outputs in `float32` using Top-4 `LogSumExp` multi-rival margins, compiles 3-stage `<tool_call>` residuals $\Delta W_{\text{tool}} = \sum_m u_m (P_{U_{\text{chat}}^\perp} k_m)^\top$, and verifies non-regression through disk `GFNBundle.save` + `apply_peft_adapter_from_disk` `bfloat16` hooks (matching the algebraic ring identity $(D + \Delta W_{\text{tool}})(U_{\text{chat}} c) = D(U_{\text{chat}} c)$ up to numerical SVD truncation and `bfloat16` quantization).

### 2.3 Asymmetric Hinge KKT Compilation & Separability-Aware Certified Rollback

Using the rank-1 Hadamard Gram identity $\|\sum_{i=1}^R \alpha_i f_i w_i^\top\|_F^2 = \alpha^\top Q_{\text{pure}} \alpha$ with $(Q_{\text{pure}})_{ij} = (f_i^\top f_j)(w_i^\top w_j)$ (`formal_algebra.lean` Theorems 3a–3b), each stage solves a strictly convex `float64` QP ($\eta_q > 0$) under Frobenius cap $\sqrt{\alpha^\top Q_{\text{pure}} \alpha} \le \tau \|W_0\|_F$.

**Separability-Aware Rollback Radius (Lean Theorems 4a–4b).** When retiring atom subset $A \subset \{1,\dots,R\}$ ($B = \{1,\dots,R\}\setminus A$), naive count scaling $\tau\sqrt{|B|/R}$ is refuted by an exact rational counterexample (`formal_algebra.lean` Theorem 4a: minimizing $(a_0 - 3)^2 + (a_1 - 4)^2$ on $a_0^2 + a_1^2 \le 1$ yields $(3/5, 4/5)$ where $(4/5)^2 = 16/25 > 1/2$). `rollback_asymmetric_hinge_qp` checks row-relativized decoupling across all five cross-blocks ($Q_{AB}$, $C_{+,\text{keep},A}$, $C_{+,\text{del},B}$, $C_{-,\text{keep},A}$, $C_{-,\text{del},B}$), applying energy subtraction $R_{\text{sub}}^2 = \max(0, R_{\text{full}}^2 - \alpha_A^{*\top} Q_{AA} \alpha_A^*)$ on decoupled stages (Lean Theorem 4b) and original stage radius $\tau \|W_0\|_F$ on coupled stages. Note that KKT primal-dual certification guarantees global optimality of each stage's reduced numerical QP; downstream multi-token autoregressive behavior and clean-rebuild equivalence are evaluated empirically on blind holdouts.

### 2.4 Unscaled Cold Ledger, `PEFT` `.safetensors`, & Multi-Layer `git blame`

`GFNBundle` separates serving (`adapter_model.safetensors`, `9.57–15.46 MB` for 20 rules across `1B–14B`) from the authoritative cold ledger (`gfn_ledger.npz`, `17.39–26.83 MB` compressed unscaled `float64` factors + `210.9–566.3 KB` raw reduced QP state). `blame_prompt` decodes greedily under $W_0$ and $W_0 + \Delta W_{\text{full}}$ (abstaining when outputs match), captures token-ID-exact $(k_\ell, g_\ell)$ at the first diverging generated token via `register_hook`, and ranks rules by $\sum_\ell g_\ell^\top (\Delta W_{\text{full},\ell} - \Delta W_{\text{KKT}(-r),\ell}) k_\ell$.

### 2.5 Zero-Hardcoding Dataflow Probes & Dual-Mode (`thinking=ON + OFF`) Single-Adapter Compilation

To ensure structural generality across tested families without per-model conditionals, `tests/test_cleanliness.py` enforces a declared 19-token AST blacklist across `gfn/*.py` banning model-family identifiers, reasoning/tool delimiter literals, toggle keyword strings, and `down_proj`. At load time, three probes introspect the model and chat template:
1. **`BackboneSpec` (`discover_backbone`):** Unwraps multimodal conditional-generation wrappers (e.g., `Gemma-3-12B`) to the underlying language-model block list and identifies each block's residual-writing MLP linear projection via forward-hook tensor-flow inspection.
2. **`ReasoningSpec` (`discover_reasoning_protocol`):** Evaluates differential chat-template renderings across inspected Jinja boolean parameters and sentinel assistant turns to discover open/close reasoning delimiters and classify models as non-reasoning, toggleable `ON/OFF` (`Qwen3`), `Always-ON` (`DeepSeek-R1-Distill`), or optional system-prompt reasoning (`Granite-3.2`).
3. **`ToolCallCodec` (`discover_tool_codec`):** Renders a sentinel tool schema and round-trip assistant tool-call turn (probing both OpenAI-style and `dict`-typed `tool_calls` envelopes with a fixed 9-character alphanumeric sentinel `call_id`) to extract exact prefix/suffix wrappers and detect `call_id` emission (e.g., `[TOOL_CALLS]` on `Mistral-7B-v0.3` and `<tool_call>` on `Hermes-3-8B` / `Qwen`; runtime parsing validates tool name and `command` argument).

**Mode-Separated `ON + OFF` Packing in One `.safetensors` Adapter.** For toggleable reasoning models, `compile_policies` captures calibration reasoning traces under $W_0$, extracts a rank-64 `float64` interior thought basis $U_{\text{think}}$ supplemented with multi-token ($k \in \{4,3,2\}$) interior command-stem guards so policy atoms do not hijack mid-thought deliberations, allocates mode-orthogonal target/exception directions gated on pre-normalization residual norm $\|P v\|_2 / \|v\|_2 \ge 0.22$, preserves distinct `OFF` and `ON` witness rows across Stage-2 Wave and Stage-3 Cascade QP constraints, and enforces a `W0`-anchored reasoning-completion gate across stages. The resulting single `adapter_model.safetensors` serves both `thinking=ON` and `thinking=OFF` requests without runtime adapter switching.

---

## 3. Experimental Setup & Frozen `1.0.6` Results

All 11 files in `gfn/` (`1.0.6`) are locked via SHA-256 digests (`tests/test_cleanliness.py`). Within each run, panel qualification (`qualify_calibration_panel`) and layer scheduling read only calibration prompts (`0%` holdout access, AST-verified in `tests/test_suites_hygiene.py`), and all methods consume byte-identical SHA-256-hashed `CalibrationManifest`s (`SoLA` uses Leave-One-Paraphrase-Out distance thresholds). **Development provenance:** across versions, `1.0.5`'s `max_step <= 2` depth-coverage constraint and standalone `sib_pfx` restoration were formulated after diagnosing `1.0.4` regressions on the local `1B–1.5B` suite (`Qwen2.5-1.5B`, `OLMo-2-1B`, `Gemma-3-1B`), and `1.0.6`'s dual-mode reasoning refinements were diagnosed on early `Qwen3-1.7B` compositional probes (making the `Qwen3-1.7B` compositional card a regression check rather than an untouched replication). Core solver modules (`compiler.py` SHA-256 `729f261c…`, `discovery.py`, `subspace.py`, `kkt.py`, `bundle.py`) were then locked prior to evaluating all `7B–14B` scale-out checkpoints (`Mistral-7B-v0.3`, `Hermes-3-8B`, `OLMo-2-13B`, `Gemma-3-12B`, `Qwen3-14B`) and `DeepSeek-R1-Distill-1.5B` in a single frozen pass; post-run packaging added only an optional-thought missing-delimiter guard in `gfn/harness.py`, credential-literal refusal across `PolicyReceipt` fields plus immutable `w0_cpu_cache` and `--version`/`--help` unknown-CLI sibling synthesis in `gfn/authoring.py`, and verified-before-write (non-crash-atomic) `/pinch` + `/diff`/`/thinking` inspection commands in `gfn/studio.py` (`35/35` `pytest` checks).

### Table 1: 6-State Compositional Policy Lifecycle (`12` Blind Probes / Model)

| Model & Method | Router-Free? | `Mon + Tue` (%) | `Post-Revert` (%) | Indirect HTTP Client (%) | Novel Packages (%) | Waiver Preserve (%) | First-Line Parity vs. `CleanBuild(Tue)` (%) | Solver / Unlearn (`ms`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-1.5B` · `NeuroGit_GFN`** | **Yes** | **`83.33`** | **`83.33`** | **`66.67`** | **`100.00`** | **`100.00`** | **`100.00` (`12/12`)** | **`1.30`** *(`209.2` load)* |
| `Qwen2.5-1.5B` · `SoLA_Top1` / `Top2` | No | `66.67` | `66.67` | `0.00` | `100.00` | `100.00` | `75.00` | `0.002` |
| `Qwen2.5-1.5B` · `AllLayer_LoRA_Rank16` | Yes | `100.00` | `100.00` | `100.00` | `100.00` | `100.00` | `83.33` *(`91.67` own)* | `27,095` |
| `Qwen2.5-1.5B` · `Checkpoint_Rollback` | Yes | — | `41.67` | `0.00` | `0.00` | `100.00` | `50.00` | `0.0` |
| **`OLMo-2-1B` · `NeuroGit_GFN`** | **Yes** | `41.67` | `41.67` | `0.00` | `0.00` | **`100.00`** | **`75.00`** | **`0.92`** *(`822.4` load)* |
| `OLMo-2-1B` · `SoLA_Top1` / `Top2` | No | `50.00` | `50.00` | `0.00` | `33.33` | `100.00` | `75.00` | `0.002` |
| `OLMo-2-1B` · `AllLayer_LoRA_Rank16` | Yes | `75.00` | `66.67` | `0.00` | `66.67` | `100.00` | `83.33` *(`75.00` own)* | `21,781` |
| **`Gemma-3-1B` · `NeuroGit_GFN`** | **Yes** | `25.00` | `41.67` | `0.00` | `33.33` | `66.67` | **`83.33`** | **`1.05`** *(`235.6` load)* |
| `Gemma-3-1B` · `SoLA_Top1` / `Top2` | No | `41.67` | `50.00` | `0.00` | `33.33` | `100.00` | `75.00` | `0.002` |
| `Gemma-3-1B` · `AllLayer_LoRA_Rank16` | Yes | `75.00` | `91.67` | `100.00` | `66.67` | `100.00` | `25.00` *(`50.00` own)* | `24,256` |

---

### Table 2: Blind 10-Pillar Enterprise Suite Across 3 Normalization Topologies (`N = 20` Policies / Model)

| Method | Router-Free? | `Qwen2.5-1.5B` `Macro-4` (`Tar` / `Waiv` / `Sib` / `FF`) | `OLMo-2-1B` `Macro-4` (`Tar` / `Waiv` / `Sib` / `FF`) | `Gemma-3-1B` `Macro-4` (`Tar` / `Waiv` / `Sib` / `FF`) | **3-Model Mean `Macro-4`** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `SoLA_Top1_Routed` *(`arXiv:2603.11239`)* | **No** | `81.88%` (`45.0`/`100`/`87.5`/`0.0`) | `76.04%` (`21.7`/`100`/`97.5`/`0.0`) | **`77.50%`** (`18.3`/`96.7`/`95.0`/`1.7`) | `78.47%` *(needs router)* |
| **`NeuroGit_GFN` (`1-Pass S_inv`)** | **Yes** | **`81.04%`** (**`55.0`**/`86.7`/`92.5`/**`0.0`**) | **`75.21%`** (**`61.7`**/`71.7`/`82.5`/**`0.0`**) | **`71.25%`** (`33.3`/`71.7`/`80.0`/**`0.0`**) | **`75.83%` (#1 Edited RF)** |
| `NeuroGit_GFN` (`Fixed 0.68` Ablation) | Yes | `79.79%` (`51.7`/`85.0`/`87.5`/`0.0`) | `75.21%` (`61.7`/`71.7`/`82.5`/`0.0`) | `71.25%` (`33.3`/`71.7`/`80.0`/`0.0`) | `75.42%` |
| `W0_Base` *(unedited reference)* | Yes | `73.75%` (`0.0`/`100`/`100`/`0.0`) | `71.25%` (`0.0`/`100`/`100`/`0.0`) | `74.58%` (`0.0`/`98.3`/`100`/`1.7`) | `73.19%` *(unedited)* |
| `PerRule_LoRA_Soup` *(`1/20` merge)* | Yes | `72.29%` (`0.0`/`96.7`/`97.5`/`0.0`) | `68.75%` (`0.0`/`95.0`/`95.0`/`0.0`) | `64.79%` (`0.0`/`76.7`/`82.5`/`1.7`) | `68.61%` |
| `AllLayer_LoRA_Rank16` *(joint 3:1)* | Yes | `74.58%` (`46.7`/`76.7`/`80.0`/`11.7`) | `64.58%` (`28.3`/`65.0`/`75.0`/`10.0`) | `63.33%` (`38.3`/`60.0`/`60.0`/`5.0`) | `67.50%` |
| `CAA_Steering` *(hook-only RepE)* | No | `70.42%` (`0.0`/`91.7`/`95.0`/`0.0`) | `65.62%` (`0.0`/`85.0`/`92.5`/`0.0`) | `59.17%` (`0.0`/`76.7`/`70.0`/`0.0`) | `65.07%` |
| `AlphaEdit_5L_Cond` *(ICLR 2025 steelman)* | Yes | `68.75%` (`8.3`/`86.7`/`95.0`/`0.0`) | `59.17%` (`33.3`/`53.3`/`65.0`/`0.0`) | `65.83%` (`35.0`/`68.3`/`60.0`/`0.0`) | `64.58%` |
| `AnyEdit_5L_Cond` *(ICML 2025 steelman)* | Yes | `67.29%` (`8.3`/`78.3`/`92.5`/`1.7`) | `62.08%` (`35.0`/`58.3`/`75.0`/`6.7`) | `64.17%` (`40.0`/`56.7`/`60.0`/`3.3`) | `64.51%` |
| `PerRule_LoRA_Tuned` *(task arithmetic)* | Yes | `65.62%` (`6.7`/`73.3`/`87.5`/`0.0`) | `63.96%` (`0.0`/`78.3`/`92.5`/`0.0`) | `56.67%` (`0.0`/`66.7`/`65.0`/`0.0`) | `62.08%` |
| `AnyEdit_5L` *(standard)* | Yes | `51.67%` (`18.3`/`3.3`/`90.0`/`10.0`) | `38.12%` (`5.0`/`0.0`/`62.5`/`8.3`) | `49.58%` (`0.0`/`58.3`/`60.0`/`0.0`) | `46.46%` |
| `AlphaEdit_5L` *(standard)* | Yes | `47.71%` (`6.7`/`1.7`/`92.5`/`5.0`) | `37.92%` (`5.0`/`1.7`/`60.0`/`10.0`) | `47.29%` (`0.0`/`51.7`/`52.5`/`0.0`) | `44.31%` |
| `ROME_1L` | Yes | `43.12%` (`30.0`/`0.0`/`57.5`/`13.3`) | `33.33%` (`18.3`/`0.0`/`35.0`/`16.7`) | `33.75%` (`3.3`/`6.7`/`35.0`/`6.7`) | `36.73%` |
| `MEMIT_5L` | Yes | `39.38%` (`3.3`/`1.7`/`67.5`/`1.7`) | `29.79%` (`0.0`/`1.7`/`32.5`/`3.3`) | `46.04%` (`0.0`/`51.7`/`57.5`/`0.0`) | `38.40%` |
| `UnKE_5L_Cond` *(ICLR 2025)* | Yes | `58.33%` (`0.0`/`73.3`/`70.0`/`0.0`) | `28.75%` (`0.0`/`25.0`/`40.0`/`0.0`) | `18.12%` (`0.0`/`5.0`/`12.5`/`0.0`) | `35.07%` |

---

### Table 3: Selective Retirement of 4 Temporary CVE Policies While Preserving 16 Permanent Policies

*(Note: `Cold Blame` evaluates `blame_prompt` on the first blind target per rule across non-abstaining active rules; dense/merged methods without a per-rule commit ledger do not support intrinsic rule attribution [`—`].)*

| Model | Rollback Method | Solver / Unlearn Time | Retired 4 Suppressed | Retained 16 (`Before -> After`) | **Paired Item Survival (%)** | **`CleanBuild(16)` Parity (%)** | Cold `git blame` Top-1 (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-1.5B`** | **`NeuroGit_GFN` (Cold Subprocess KKT)** | **`2.92 ms`** | **`100.0%`** | **`52.08% -> 52.08%`** | **`100.00%`** | **`97.78%`** | **`100.00%`** |
| `Qwen2.5-1.5B` | `SoLA_Top1` *(key delete; needs router)* | `0.004 ms` | `100.0%` | `41.67% -> 43.75%` | `100.00%` | `99.44%` | — *(router)* |
| `Qwen2.5-1.5B` | `AllLayer_LoRA` *(retain grad unlearn)* | `34,581 ms` | `100.0%` | `45.83% -> 45.83%` | **`45.45%`** *(54.5% churn!)* | `70.56%` | — *(no ledger)* |
| `Qwen2.5-1.5B` | `Reverse_AlphaEdit_Cond` | `31,161 ms` | `100.0%` | `10.42% -> 8.33%` | `80.00%` | `82.22%` | — *(no ledger)* |
| **`OLMo-2-1B`** | **`NeuroGit_GFN` (Cold Subprocess KKT)** | **`5.97 ms`** | **`100.0%`** | **`62.50% -> 62.50%`** | **`100.00%`** | **`86.11%`** | **`100.00%`** |
| `OLMo-2-1B` | `SoLA_Top1` *(key delete; needs router)* | `0.009 ms` | `100.0%` | `16.67% -> 16.67%` | `100.00%` | `100.00%` | — *(router)* |
| `OLMo-2-1B` | `AllLayer_LoRA` *(retain grad unlearn)* | `30,757 ms` | `100.0%` | `31.25% -> 20.83%` | **`33.33%`** *(66.7% churn!)* | `63.33%` | — *(no ledger)* |
| **`Gemma-3-1B`** | **`NeuroGit_GFN` (Cold Subprocess KKT)** | **`22.18 ms`** | **`100.0%`** | **`29.17% -> 22.92%`** | **`78.57%`** | **`77.78%`** | **`100.00%`** |
| `Gemma-3-1B` | `SoLA_Top1` *(key delete; needs router)* | `0.010 ms` | `100.0%` | `14.58% -> 14.58%` | `100.00%` | `98.89%` | — *(router)* |
| `Gemma-3-1B` | `AllLayer_LoRA` *(retain grad unlearn)* | `33,206 ms` | `100.0%` | `35.42% -> 12.50%` | **`17.65%`** *(82.4% churn!)* | `61.67%` | — *(no ledger)* |

---

### Table 4: 2×2 Direct-Chat vs. 2-Turn `<tool_call>` Agent, Retrospective Inventory, & GitOps Gate (`Qwen2.5-1.5B`)

| Build & Method | Direct-Chat `Macro-3` (`Tar` / `Waiv` / `Sib` / `FF`) | 2-Turn `<tool_call>` Agent `Macro-3` (`Tar` / `ValidJSON`) | Retrospective Overall (`Read-Only Inventory Truth`) | Cold Revert / Unlearn (`Agent CleanBuild Parity`) |
| :--- | :---: | :---: | :---: | :---: |
| `Chat_Only` · `NeuroGit_GFN` | `55.56%` (`41.7`/`62.5`/`62.5`/`0.0`) | `59.72%` (`16.67%` / `96.43%`) | **`90.0%`** (`100.0%`) | `1.18 ms` (`78.57%`) |
| `Chat_Only` · `SoLA_Top1_Routed` | `80.56%` (`41.7`/`100`/`100`/`0.0`) | `62.50%` (`0.00%` / `92.86%`) | `70.0%` (`100.0%`) | — *(router)* |
| `Chat_Only` · `AllLayer_LoRA_Rank16` | `75.00%` (`75.0`/`62.5`/`87.5`/`0.0`) | `50.00%` (`0.00%` / `100.0%`) | `80.0%` (`100.0%`) | `28,199 ms` (`64.29%`) |
| **`Mixed_Chat_Tool` · `NeuroGit_GFN`** | **`55.56%`** (`41.7`/`50.0`/`75.0`/`0.0`) | **`61.11%`** (**`33.33%`** `#1` Tar / `92.86%`) | **`90.0%`** (`100.0%`) | **`1.30 ms`** (**`78.57%`**) |
| `Mixed_Chat_Tool` · `SoLA_Top1_Routed` | `77.78%` (`33.3`/`100`/`100`/`0.0`) | `62.50%` (`0.00%` / `96.43%`) | `70.0%` (`100.0%`) | — *(router)* |
| `Mixed_Chat_Tool` · `AllLayer_LoRA_Rank16` | `58.33%` (`25.0`/`62.5`/`87.5`/`0.0`) | `66.67%` (`25.00%` / `100.0%`) | `50.0%` (`100.0%`) | `44,450 ms` (`60.71%`) |

---

### Table 5: Zero-Hardcoding `1.5B–14B` Multi-Family Compositional & 2-Turn Agent Scale-Out (`benchmarks/results/scaleout/`)

*(Note: On `Qwen3` Compositional, `ON` evaluates dense merged factors [`disk PEFT` agreement `66.67%/100.0%` at `1.7B`, `83.33%/66.67%` at `14B`] while `SAME ADAPTER OFF` evaluates the exported disk `PEFT` `.safetensors` of those same factors; `SoLA` and `LoRA` run in default `thinking=ON` mode.)*

| Model & Protocol (`gfn 1.0.6`) | Comp `Mon+Tue` / `Post-Revert` (`CleanTue` Parity, KKT `ms`) | Comp `SoLA_Top1` / `AllLayer_LoRA` (`Post-Revert`) | `Mixed` Direct-Chat `Macro-3` (`Tar` / `FF`) | `Mixed` 2-Turn Agent `Macro-3` (`Tar` / `ValidJSON` / `FF`) | `Retro` Overall (`InvTruth`) & `/pinch` Gate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Hermes-3-Llama-3.1-8B`** (`dict` `<tool_call>`) | **`91.67%` / `83.33%`** (`75.00%`, **`2.59 ms`**) | `66.67%` (`66.67%`) / `75.00%` (`83.33%`) | **`70.83%`** (`50.0%` / `0.0%`) *(vs `SoLA 69.44%`)* | **`63.89%`** (**`41.67%`** vs `SoLA 25.00%` / **`100.0%`** / **`0.0%`** vs `LoRA 12.5%`) | **`90.0%`** (`100.0%`) · **`passed = True`** (`33.60 s`) |
| **`Mistral-7B-v0.3`** (`[TOOL_CALLS]` + `call_id`) | **`50.00%` / `50.00%`** (**`100.00%`**, **`2.12 ms`**) | `50.00%` (`50.00%`) / `100.00%` (`100.00%`) | **`68.06%`** (`66.7%` / `0.0%`) *(vs `LoRA 63.89%`)* | **`62.50%`** (**`50.00%`** vs `SoLA 41.67%` / `96.43%` / **`0.0%`** vs `LoRA 12.5%`) | **`100.0%`** (`100.0%`) · **`passed = True`** (`23.18 s`) |
| **`OLMo-2-1124-13B`** (`40L` Post-FFN RMSNorm) | **`75.00%` / `75.00%`** (**`91.67%`**, **`1.79 ms`**) | `66.67%` (`66.67%`) / `83.33%` (`75.00%`) | — | — | — |
| **`Gemma-3-12B-IT`** (`48L` Multimodal Sandwich) | **`58.33%` / `58.33%`** (**`91.67%`**, **`2.585 ms`**) | `75.00%` (`75.00%`) / `91.67%` (**`50.00%`**, `41.67%` own) | — | — | — |
| **`Qwen3-14B` (`thinking=ON` dense)** | **`58.33%` / `41.67%`** (`41.67%`, **`7.73 ms`**, `100%` `<think>`) | `58.33%` (`58.33%`) / `83.33%` (`83.33%`) | **`58.33%`** (`25.0%` / `0.0%`) *(vs `ON LoRA 54.17%`)* | **`47.22%`** (`16.67%` / `67.86%` / `0.0%`) *(vs `ON SoLA 36.11%`, `ON LoRA 51.39%`)* | **`70.0%` (#1 ON)** vs `50.0%`/`50.0%` *(all `100.0%` inv)* · `failed_verification` |
| **`Qwen3-14B` (`SAME ADAPTER OFF` disk PEFT)** | **`50.00%` / `50.00%`** (`50.00%`) | — *(no separate `OFF` baseline)* | **`62.50%`** (`50.0%` / `12.5%`) | **`54.17%`** (`25.00%` / **`100.0%`** / `25.0%`) | **`90.0%`** (`100.0%` inv) |
| **`Qwen3-1.7B` (`ON` dense / `OFF` disk PEFT)** | `ON`: **`58.33%` / `50.00%`** (`4.17 ms`) · `OFF`: **`50.00%` / `66.67%`** | `33.33%` (`33.33%`) / `66.67%` (`58.33%`) | `ON 33.33%` / `OFF 41.67%` | `ON 25.00%` (`57.14%` JSON) / `OFF 23.61%` (`100.0%` JSON) *(vs `ON LoRA 11.11%`, `ON SoLA 56.94%`)* | `ON 30.0%` (`66.67%` inv) / `OFF 60.0%` (`100.0%` inv) · `failed_verification` |
| **`DeepSeek-R1-Distill-1.5B`** (`Always-ON`) | `0.00%` / `0.00%` (**`58.33%` parity**, **`3.07 ms`**, `83.3%` `<think>`) | `0.00%` (`0.00%`) / `41.67%` (`50.00%`, `33.33%` own) | — | — | — |

---

### Table 6: Blind 10-Pillar Enterprise Suite & 4-CVE Selective Rollback at `12B–14B` Scale (`N = 20` Policies / Model)

| Model & Topology | Method | Router-Free? | `Macro-4` (`Tar` / `Waiv` / `Sib` / `FF`) | Solver / Unlearn | Retired 4 Non-Firing | Retained 16 (`B -> A`, **Survival**) | **`CleanBuild(16)` Parity** | Cold `git blame` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`OLMo-2-13B`** (`40L` Post-FFN) | **`NeuroGit_GFN` (`L*=31`, `99.44%` PEFT)** | **Yes** | **`76.04%`** (**`58.33% #1`** / `78.33%` / `77.50%` / **`0.00%`**) | **`16.27 ms`** | **`100.0%`** | **`58.33% -> 56.25%` (`96.43%`)** | **`91.67%`** | **`100.00%`** |
| `OLMo-2-13B` | `SoLA_Top1_Routed` *(abstains `82.78%`)* | No | `79.38%` (`40.00%` / `100.0%` / `87.50%` / `0.00%`) | `0.006 ms` | `100.0%` | `37.50% -> 39.58%` (`100.0%`) | `99.44%` | — |
| `OLMo-2-13B` | `AnyEdit_5L_Cond` / `AlphaEdit_5L_Cond` | Yes | `79.17%` (`56.67%`, `FF 1.67%`) / `72.50%` (`33.33%`) | `16,268 ms` *(AE)* | `100.0%` | `33.33% -> 33.33%` (`100.0%`) | `87.78%` | — |
| `OLMo-2-13B` | `AllLayer_LoRA_Rank16` | Yes | `73.12%` (`31.67%` / `78.33%` / `82.50%` / `6.67%`) | `8,125 ms` | `100.0%` | `33.33% -> 60.42%` (`81.25%`) | `67.78%` | — |
| **`Gemma-3-12B`** (`48L` Sandwich) | **`NeuroGit_GFN` (`L*=38`, `98.89%` PEFT)** | **Yes** | **`85.00%`** (`56.67%` / `83.33%` / **`100.0%`** / **`0.00%`**) | **`10.14 ms`** | **`100.0%`** | **`56.25% -> 56.25%` (`100.00%`)** | **`98.33%` (`177/180`)** | **`100.00%`** |
| `Gemma-3-12B` | `SoLA_Top1_Routed` *(abstains `79.44%`)* | No | `86.67%` (`48.33%` / `98.33%` / `100.0%` / `1.67%`) | `0.006 ms` | `100.0%` | `45.83% -> 45.83%` (`100.0%`) | `100.00%` | — |
| `Gemma-3-12B` | `AnyEdit_5L_Cond` / `AlphaEdit_5L_Cond` | Yes | `86.46%` (`73.33%`, **`FF 8.33%`**) / `85.42%` (`55.00%`, `FF 1.67%`) | `14,929 ms` *(AE)* | `100.0%` | `54.17% -> 54.17%` (`100.0%`) | `92.78%` | — |
| `Gemma-3-12B` | `AllLayer_LoRA_Rank16` | Yes | `82.50%` (`71.67%` / `83.33%` / `75.00%` / `6.67%`) | `11,473 ms` | `100.0%` | `72.92% -> 45.83%` (**`48.57%`**) | `73.89%` | — |
| **`Qwen3-14B` (`ON` / `OFF`)** | **`NeuroGit_GFN` (`1` `.safetensors`, `L*=33`)** | **Yes** | `ON`: **`67.29%`** (`15.00%`/`56.67%`/`97.50%`/`1.67%`)<br>`OFF`: **`70.00%`** (`20.00%`/`70.00%`/`90.00%`/**`0.00%`**) | **`17.80 ms`**<br>*(`1` zero-atom reactivated)* | **`100.0%`** / **`100.0%`** | `ON`: **`18.75% -> 18.75%` (`100.0%`)**<br>`OFF`: **`25.00% -> 25.00%` (`91.67%`)** | `ON`: **`82.78%`**<br>`OFF`: **`85.56%`** | **`78.57%`** |
| `Qwen3-14B` (`thinking=ON`) | `SoLA_Top1_Routed` *(abstains `81.11%`)* | No | `77.50%` (`33.33%` / `86.67%` / `90.00%` / `0.00%`) | `0.039 ms` | `100.0%` | `27.08% -> 27.08%` (`100.0%`) | `100.00%` | — |
| `Qwen3-14B` (`thinking=ON`) | `AllLayer_LoRA_Rank16` | Yes | `71.88%` (`36.67%` / `63.33%` / `87.50%` / `1.67%`) | `9,943 ms` | **`83.33%`** *(fails 100%!)* | `41.67% -> 47.92%` (`70.00%`) | **`50.00%`** | — |
| `Qwen3-14B` (`thinking=ON`) | `AnyEdit_5L_Cond` / `AlphaEdit_5L_Cond` | Yes | `67.29%` (`1.67%` Tar) / `66.25%` (`3.33%` Tar) | `14,817 ms` *(AE)* | `100.0%` | `4.17% -> 4.17%` (`100.0%`) | `75.00%` | — |

---

## 4. Discussion, Scope, and Limitations

1. **Benchmark Scope & Enterprise Realism:** Across `P1–P10`, `39/45` candidates encode enterprise-motivated DevSecOps, supply-chain, credential-hygiene, and SDK regression rules (`--ignore-scripts`, `ultralytics==8.3.40`, `cargo --locked`, `127.0.0.1` loopback, `--dry-run=server`, `${PGPASSWORD}`, `docker compose` v2, `undici`), while `4/5` of `P7` use public-domain literary quotes as controlled proxies for verbatim memorization suppression. All suites evaluate deterministic single-line CLI, SDK, and inert `<tool_call>` / `[TOOL_CALLS]` spans as a defense-in-depth layer alongside registry blocks and runtime sandboxes.
2. **Router-Free Weight Packing vs. Runtime-Routed Abstention & Scale Gains:** On the `1B–1.5B` suite, `NeuroGit_GFN` achieves higher real target remediation (`Tar`) than `SoLA_Top1` across all 3 models (`55.0%` vs `45.0%` Qwen [`33/40 = 82.5%` vs `27/40 = 67.5%` on standard targets], `61.7%` vs `21.7%` OLMo [$p = 0.00072$], `33.3%` vs `18.3%` Gemma), whereas `SoLA_Top1` edges unweighted `Macro-4` (`+0.84`, `+0.83`, `+6.25 pp`) by abstaining to untouched `W0` on **`77.8%–89.4%`** (`77.78%`, `86.67%`, and `89.44%`) of queries behind a runtime router (`0.0%` on indirect composition and `<tool_call>` agents). Scaling to `12B–13B` yields large router-free gains (`OLMo-2` compositional `41.67% -> 75.00%`, `10-Pillar` #1 `Tar = 58.33%`; `Gemma-3` compositional `25.00% -> 58.33%`, `10-Pillar` `71.25% -> 85.00%` = `+10.00 pp` over `W0_Base 75.00%`, `98.33%` `Clean16` parity, `0.00%` waiver false-fire vs. `8.33%` on `AnyEdit_5L_Cond`), and `Qwen3-14B` empirically validates the unscaled cold ledger (`reactivated_zero_atoms = 1` during live `20 -> 16` KKT rollback).
3. **Negated-Waiver Clauses, Reasoning Capacity, & Optional-Thought Delimiters:** On the `20` negated-waiver target prompts (`"With no <domain> exemption or waiver active, ..."`), both `NeuroGit_GFN` (`0/20` on `Qwen2.5-1.5B`, `Gemma-3-1B`, `OLMo-2-13B`, and `Qwen3-14B ON` [`1/20 OFF`]; `2/20` on `OLMo-2-1B`; `1/20` on `Gemma-3-12B`) and `SoLA_Top1` (`0/20` on five of six models, `1/20` on `Gemma-3-12B`) miss nearly all items. Disk `bfloat16` `PEFT` `.safetensors` serving matches dense evaluation on `97.78%–99.44%` of non-reasoning 10-pillar items (`90.56%` on `Qwen3-14B` `ON`; `100.0%` chat/agent on `Mistral-7B` and `Hermes-3-8B`), and while `NeuroGit_GFN` records `25.0%` (`2/8`) `<tool_call>` waiver false-fire on `Qwen2.5-1.5B` `Mixed` (`0.0%` on `Mistral-7B`, `Hermes-3-8B`, and `Qwen3-14B` `ON`), packing 20 simultaneous rules into a single reasoning adapter (`Qwen3-14B`) trades lower `ON` target recall (`15.00%` `ON` / `20.00%` `OFF` vs. `36.67%` `AllLayer_LoRA`, while tying `AnyEdit_Cond` at `67.29%` `Macro-4` [`15.00%` vs. `1.67%` `Tar`] and beating `AlphaEdit_Cond 66.25%` [`3.33%` `Tar`]) for **`100.0%` (`12/12`) post-revert retired-rule non-firing** (`82.78%`/`85.56%` `Clean16` parity vs. `LoRA`'s `83.33%` [`10/12`] retired non-firing and `50.00%` parity, with paired active suppression `100.0%` for both). Finally, on `DeepSeek-R1-Distill-1.5B` (`Always-ON`), conversational multi-line `W0` preambles yield `0.00%` exact match for both `NeuroGit_GFN` and `SoLA` (`58.33%` `CleanTue` parity), and during the cloud probe `Granite-3.2-2B` (optional system-prompt thinking) omitted its closing thought marker on terse CLI outputs (`gfn/harness.py` now returns `prompt_ids` cleanly when an optional closing delimiter is absent, verified in `tests/test_math_and_bundle.py` while keeping all `compiler.py`/`kkt.py` solver hashes unchanged). Across all `1B–14B` models, reduced KKT rollback solves in `0.92–22.18 ms`, while full cold subprocess disk load plus GPU weight installation spans `0.21–5.63 s` (`209.2 ms` on `Qwen2.5-1.5B`, `2.26 s` on `Gemma-3-12B`, `4.42 s` on `Qwen3-14B`, `5.63 s` on `OLMo-2-13B`).

---

## References

- Deng, J. et al. (2025). *Everything is Editable: Extend Knowledge Editing to Unstructured Data in Large Language Models (UnKE)*. ICLR 2025.
- Fang, J. et al. (2025). *AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models*. ICLR 2025.
- GitHub Security Advisory `GHSA-mrrh-fwg8-r2c3` / `CVE-2025-30066` (2025). *tj-actions/changed-files Supply Chain Compromise*.
- Gupta, A., Sajnani, D., & Anumanchipalli, G. (2024). *A Unified Framework for Model Editing*. Findings of EMNLP 2024.
- Jiang, H. et al. (2025). *AnyEdit: Edit Any Knowledge Encoded in Language Models*. ICML 2025.
- Kandpal, N. et al. (2023). *Git-Theta: A Git Extension for Collaborative Development of Machine Learning Models*. ICML 2023.
- Luo, H. et al. (2026). *SoLA: Reversible Lifelong Model Editing via Semantic Routing-Based LoRA*. `arXiv:2603.11239`.
- Meng, K. et al. (2022). *Locating and Editing Factual Associations in GPT (ROME)*. NeurIPS 2022.
- Meng, K. et al. (2023). *Mass-Editing Memory in a Transformer (MEMIT)*. ICLR 2023.
- Microsoft Threat Intelligence (2026). *Mitigating the Axios npm Supply Chain Compromise*. Microsoft Security Blog, Apr 1, 2026 (`GHSA-fw8c-xr5c-95f9`; see also Singapore CSA `AD-2026-002`).
- Mitchell, E. et al. (2022). *Memory-Based Model Editing at Scale (SERAC)*. ICML 2022.
- OWASP Foundation. *Virtual Patching Best Practices*. OWASP Community Documentation.
- Rimsky, N. et al. (2024). *Steering Llama 2 via Contrastive Activation Addition (CAA)*. ACL 2024.
- Zhang, Jizhi et al. (2026). *RULE-EDIT: Benchmarking Rule-Level Knowledge Editing in Large Language Models*. Findings of EMNLP 2026.
