# Codebase Architecture & Contributor Guide (`gfn` `1.0.8`)

This guide explains how `NeuroGit-GFN` is organized, how the default zero-backprop **`kkt2`** compiler (`--backend kkt2`, `0` `.backward()`, `0` epochs) coexists cleanly alongside the untouched published `v1.0.6`/`v1.0.7` **`kkt`** engine (`--backend kkt`) and the opt-in experimental AdamW baseline (`--backend span-experimental`, lazily imported), and how to run tests or contribute changes.

---

## 1. Repository Layout

```text
neurogit-gfn/
├── gfn/                   # Core Python package (published in wheel; zero inference-server dependency)
├── examples/              # Starter policy packs (axios_quarantine.yaml, nist_pqc_migration.yaml)
├── docs/                  # Architecture, CLI reference, and 1B-14B benchmark documentation
├── demo/                  # Offline browser replays (index.html, pqc.html, live_weight_surgery.html) & SVGs
├── benchmarks/            # Reproducible benchmark runner, 13 baselines, frozen 1.0.6 JSONs, & PQC audit
└── tests/                 # Unit/subprocess/doc-sync tests + Lean 4 proofs (formal_algebra.lean)
```

**Compile-time vs. serving-time split:** `gfn/` runs only when authoring, compiling, blaming, or reverting bundles. At production inference time, stock `vLLM` (`--enable-lora`), Hugging Face `PEFT`, or `Transformers` (`gfn export-merged`) loads `adapter_model.safetensors` + `adapter_config.json` directly with **zero `gfn` runtime code**.

---

## 2. How `gfn/` Is Structured (Three Clean Layers)

### Layer A: CLI & Offline `/pinch` Intake (`studio.py`, `authoring.py`)
- **`gfn/studio.py`:** Command-line entrypoint (`gfn --version | chat | compile | blame | revert | export-merged`) and the interactive Studio REPL (`/pinch`, `/diff`, `/thinking`, `/blame`, `/revert`, `/status`, `/log`, `/restore`).
- **`gfn/authoring.py`:** Optional, zero-LLM GitOps intake scaffold (`propose_pinch` -> `policies.yaml` -> `compile_policy_book`, including `1.0.7`'s compile-time `W0` self-paraphrase census and `scope_mode: inline_code` open-span code mode).
  - Because `/pinch` turns **one reproduced output** into unseen calibration/verification prompts without calling an external LLM API, `authoring.py` contains explicit, inspectable heuristics: a secret-literal refusal guard (`SECRET_LITERAL_RE`), `12` curated read-only CLI sibling banks (`TOOL_SIBLING_BANK` for `npm`, `pip`, `git`, `docker`, `kubectl`, `aws`, etc.) with an automatic `{tool} --version` / `--help` fallback (`_build_sibling_bank_for_tool`) for any other CLI binary, and dummy package lists (`chalk`, `zod`, `pino` / `dotenv`, `uuid`) used to verify `npm` wildcard suffixes (`scope_mode: wildcard_package_suffix`).
  - Programmatic callers who supply their own `PolicySpec` calibration/guard spans directly to `compile_policies(...)` bypass `authoring.py` completely.

### Layer B: Model & Tokenizer Auto-Discovery (`harness.py`)
`gfn/harness.py` discovers model structure and chat protocols at runtime without hardcoding model-family names (`qwen`, `llama`, `gemma`, `mistral`, `olmo`, `deepseek`) or tag literals:
- **`load_causal_lm` & `discover_backbone` (`BackboneSpec`):** Runs a 2-token dummy forward pass (`[[1, 2]]`) with PyTorch hooks to locate the active text decoder `ModuleList` (unwrapping multimodal containers such as `Gemma-3`), identify each block's MLP contraction `nn.Linear` (`d_ff -> d_model`), and classify the FFN normalization topology (`Pre-RMSNorm`, `Pure Post-FFN RMSNorm`, or `Sandwich Pre+Post RMSNorm`).
- **`ReasoningSpec.discover`:** Parses the tokenizer's Jinja `chat_template` AST using sentinel strings to auto-detect reasoning delimiters (such as `<think>...</think>`) and boolean mode kwargs (such as `enable_thinking`).
- **`ToolCallCodec.discover`:** Probes `apply_chat_template(..., tools=...)` to learn how the checkpoint formats and parses tool calls (`<tool_call>` XML vs. bracketed `[TOOL_CALLS]` lists + call IDs) in memory without executing shell commands.
- **`WIKI_SHIELD_CORPUS` (`36` neutral encyclopedia sentences):** Supplies general-English hidden states for the background null-space shield (`U_base`) so targeted edits preserve general language fluency.

### Layer C: Closed-Form Compiler, KKT Algebra, & Cold Bundle (`discovery.py`, `subspace.py`, `kkt.py`, `compiler.py`, `bundle.py`)
- **`gfn/discovery.py`:** Single-sweep multi-rule layer scheduling via the scale-invariant leverage score $S_{\text{inv}}(\ell)$ (`register_hook` backpropagated margin gradients) and depth-coverage feasibility ($\max_i(H_{i+1}-H_i) \le 2$ when feasible).
- **`gfn/subspace.py`:** `float64` SVD orthonormal basis construction (`ortho_basis`), null-space key projection (`project_orthogonal`, corresponding to `tests/formal_algebra.lean` Theorems 1a-1e), and trace-normalized `SampleInvariantRidge`.
- **`gfn/kkt.py`:** Strictly convex `float64` asymmetric squared-hinge QP solver (`solve_asymmetric_hinge_qp`) using the Hadamard Frobenius-Gram matrix (Lean Theorems 3a-3b), Schur-complement warm starts, and separability-aware KKT rollback (`rollback_asymmetric_hinge_qp`, Lean Theorems 4a-4b).
- **`gfn/compiler.py`:** Orchestrates `PolicySpec` compilation (`compile_policies`):
  - **Pass A:** Compiles Direct-Chat and `inline_code` stages using Top-4 `LogSumExp` multi-rival margins and Stage-3 margin fortification (`tau_safe = 2.5`) (including dual `thinking=ON + OFF` spans when supported; on `<think>` models, `for k_len in (4, 3, 2)` extracts 2-to-4-token n-gram prefixes of policy commands so interior `<think>` mentions are null-space shielded and `</think>` closes cleanly).
  - **Pass B:** When `tool_target_spans` are present, compiles `<tool_call>` residuals in the null space of Direct-Chat (`U_chat`, Lean Theorem 2b) and verifies non-regression through disk `PEFT` `bfloat16` hooks.
- **`gfn/bundle.py`:** Reads/writes `GFNBundle` (`adapter_model.safetensors` + `adapter_config.json` for serving, paired with unscaled `float64` factors and raw QP state in `gfn_ledger.npz` + `gfn_manifest.json` so zero-weight atoms can reactivate on rollback), plus `revert_rules`, `blame_prompt`, and `export_merged_model_dir`.

### Layer D: Zero-Backprop `kkt2` Engine, Multi-Policy Router Book, Sparse Block Ledger, & Base Identity (`kkt2_commit.py`, `kkt2_book.py`, `cgen.py`, `winner_cone.py`, `entity_bind.py`, `span_data.py`, `block_ledger.py`, `fingerprint.py`)
- **`gfn/span_data.py`:** Pure zero-gradient declarative rule schema (`SpanEditRule`, `SpanExample`, `ContrastPair`, `DecisionAnchor`) and `W0`-rollout trajectory synthesizer (`synthesize_span_contexts`) with `difflib.SequenceMatcher` token masking, paired waiver/protected-slot contrast pairs, and escaped-JSON `edit_file` / `write_file` tool-call templates. Shared cleanly by both `kkt2` and `span-experimental`.
- **`gfn/cgen.py`:** Base-model-global Woodbury Context-Invariance Covariance ($C_{\text{inv}} = C_{\text{gen}} + \gamma_{\text{ctx}} C_{\Delta\text{ctx}}$) built strictly over `WIKI_SHIELD_CORPUS[:16]` (never overlapping blind PPL `[16:32]`), generic code/tool activations, and paired short-vs-long system-prompt context shifts (`gamma_ctx = 6.0`). Canonical column signs ensure deterministic cross-platform factors, cached atomically in memory and on disk by `(base_fingerprint, corpus_digest, layers, ffn_rel, lam_rel, gamma_ctx)`.
- **`gfn/winner_cone.py`:** Universal Pre-Norm + Post-Norm (`1 + weight` RMSNorm probed cleanly via `norm(ones)`) exact Winner-Cone cutting-plane dual KKT solver (`solve_universal_winner_cone_kkt`, `capture_layer_to_head_universal`) with chunked memory-bounded logit screening (`< 200 MB` even at `V = 262k`). Uses a diagonally equilibrated projected-bound L-BFGS-B dual QP (`kkt_res ~ 1e-7`), a 2-line exact analytical Post-Norm transpose Jacobian (`apply_postnorm_jacobian_T`, `0` `.backward()`), **Shift-Invariant Absolute-Ceiling Dominance** (Lean Theorem 7), **Forward-Only Zero-Bleed Lookahead Guards**, lazy `W0`-anchored relative non-regression (`z0_w0`), norm-preserving $C_{\text{inv}}$-optimal SVD (`compress_low_rank_cgen` and exact $O(r^3)$ factored `compress_low_rank_cgen_factored` for `364–443 ms` `12B–14B` rollback), strict all-vocabulary (`V`-token) `bfloat16` `B @ A` certification (`strict_full_vocab_bf16_verify`), and compact KKT support export for millisecond cold rollback (`downdate_winner_cone_support`).
- **`gfn/entity_bind.py`:** Universal zero-backprop Adaptive Relay `KV-SubjectBind` (`compute_adaptive_relay_kv_subjectbind`) for full-reply novel-entity edits: automatically discovers native late subject-copy heads (`ON_min - 2.5 * Turn2_max`), decouples Key stealing (`delta_K in row(M_k)` with exact inverse RoPE across `t=0,1,2` decoding queries + per-head `k_norm` / Post-Norm inversion) from orthogonal Value payload injection (`delta_V in ker(M_k)`, Lean Theorem 8), optionally adds an early lexical relay (`L_lex`) + 2-layer aligned union for 3,000+ token coding-agent prompts, and enforces a generic edit-distance-1/2 + subword near-neighbor purity gate.
- **`gfn/kkt2_commit.py`:** Unified zero-backprop single-commit orchestrator (`KKT2CompileConfig`, `compile_kkt2_commit`, `compile_kkt2_policy_book`) strictly wrapped in `torch.inference_mode()`. Implements **Split-Depth KKT2** for multi-token spans (`L_cont = round(0.75 * n_L)` interior continuations with 1-pass empirical attenuation calibration `g_eff` + monotone KL gate, followed by exact `L_last` decision/waiver certification) and zero-backprop compile-time `DAgger-KKT` for novel entities. Never imports `gfn.span_commit` (enforced by Gate G0 clean-subprocess test in `tests/test_kkt2_zero_backprop.py`).
- **`gfn/kkt2_book.py`:** Zero-backprop multi-policy enterprise book compiler (`KKT2BookConfig`, `KKT2BookBundle`, `compile_kkt2_book`, `revert_kkt2_book_on_disk`) for `N = 20+` overlapping conditional policies. Combines 1-wave (Pre-Norm) or 2-wave (Post-Norm/Sandwich-Norm) contrastive counterfactual `Q_S` Residual Router layers ($D_{\text{gate}}^* = V_{\text{on}} (K_{\text{on}}^\top Q_S K_{\text{on}} + \lambda I)^{-1} (Q_S K_{\text{on}})^\top$, where $D_{\text{gate}}^* K_{\text{hard}} = 0$ identically; Lean Theorem 9a–9b) with Woodbury Mahalanobis negative covariance (`augment_woodbury_with_neg`, $C' = C + \gamma \Sigma_{\text{neg}}$), amplification-aware tangent-plane Post-Norm `J_post^+`, and pre-router `z0_w0` anchoring feeding an exact `L_last` Winner-Cone dual KKT head, paired with exact Banachiewicz/Schur + KKT-support + $O(r^3)$ factored SVD cold disk rollback (`0` forward passes; Lean Theorem 9c).
- **`gfn/block_ledger.py`:** Content-addressed Abelian block-concatenation ledger (`BlockCommit`, `BlockLedger`; Lean Theorems 5–6) composing active commits in canonical sorted `commit_id` order (`B_S=[B_1...B_N]`, `A_S=[A_1;...;A_N]`) across sparse touched layers with zero-padding to uniform serving rank (zero `rank_pattern`, zero re-quantization of surviving commits, stock `vLLM` runtime hot-swap compatible), cold `objects/<commit_id>/` persistence (`BlockLedger.load`), retirement tombstones, zero-backprop batched counterfactual `blame_prompt` (`0` `.backward()` across all 8 `kkt2` modules), and fail-closed `apply_block_adapter_from_disk`.
- **`gfn/fingerprint.py`:** Shared Issue #7 base-checkpoint identity module (`schema: "gfn-base-v1"`) implementing RFC 8785 (JCS) canonical JSON (`jcs_dumps`), reshard- and tied-`lm_head`-invariant CPU-only `mmap` `weights_full`, fast `~15 ms` `weights_probe`, raw on-disk `config.json` JCS, full `tokenizer` vocab+merges+added/special+chat_template hashing, `BaseCheckpointDriftError`, and strict v1/v2 `detect_bundle_format` auto-dispatch.
- **`gfn/span_commit.py` *(opt-in `--backend span-experimental`)*:** Preserved multi-layer AdamW baseline for apples-to-apples head-to-head comparison and backward compatibility; exposed lazily via PEP 562 `__getattr__` in `gfn/__init__.py` so default `kkt2` workflows never import it.

---

## 3. Contributing & Working With the Reproducibility Freeze

To guarantee that the published `gfn/` source matches the verified release digest, `tests/test_cleanliness.py` checks `FROZEN_GFN_SHA256` digests for every file inside `gfn/` (historical `1.0.6`/`1.0.7` paper tables remain pinned to their archived benchmark JSONs, and `tests/test_span_commit_ledger.py` separately asserts byte-identity of the 5 untouched `v1.0.7` KKT solver/discovery/harness modules) and enforces an AST check against model-name and agent-tag hardcoding:

1. **Running the test & proof suite locally (~5s):**
   ```bash
   python -m pip install -e . pytest ruff
   pytest -q
   ruff check gfn tests benchmarks
   # Optional (if elan / Lean 4 is installed):
   lean tests/formal_algebra.lean
   ```
2. **Developing changes in `gfn/` for a new PR / version:**
   - Edit the relevant module in `gfn/` and add focused unit tests in `tests/`.
   - Keep `gfn/*.py` free of model-family name strings (use structural/template probing in `harness.py` instead).
   - Update the corresponding SHA-256 entry in `FROZEN_GFN_SHA256` inside `tests/test_cleanliness.py` as part of your PR so reviewers can see explicitly which core solver or intake files changed.
