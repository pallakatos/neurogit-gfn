# Codebase Architecture & Contributor Guide (`gfn` `1.0.8`)

This guide explains how `NeuroGit-GFN` is organized, what each Python module does, how the `v2` multi-layer Span-Commit backend (`--backend span`, default in `1.0.8`) coexists cleanly alongside the untouched `v1` closed-form KKT backend (`--backend kkt`), and how to run tests or contribute changes.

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

### Layer D: v2 Multi-Layer Span-Commit & Block-Concatenation Ledger (`span_commit.py`, `block_ledger.py`, `fingerprint.py`)
- **`gfn/span_commit.py`:** Domain-agnostic, agent-brand-free multi-layer FFN down-contraction compiler (`SpanEditRule`, `SpanCompileConfig`, `compile_span_commit`) built for both single-turn chat and multi-turn coding agents (`OpenClaw`, `OpenCode`, `Cline`) served over stock `vLLM`. Uses `W0`-rollout span-swap with `difflib.SequenceMatcher` token masking, consistent `(K+1)` top-K-plus-tail `W0` KL anchoring, dead-band $C^1$ squared hinges (`0.5 * relu(x)^2`) on matched ON/waiver and protected-slot (`SEARCH`, `-`, `"before"`, `"old*"`) contrast pairs, sampled waiver `DecisionAnchor`s, compile-time `W0` self-paraphrases, and post-cast (`serving_dtype`) `strict_admission` gating (`CommitAdmissionError`).
- **`gfn/block_ledger.py`:** Content-addressed Abelian block-concatenation ledger (`BlockCommit`, `BlockLedger`) composing active commits in canonical sorted `commit_id` order (`B_S=[B_1...B_N]`, `A_S=[A_1;...;A_N]`) with zero re-quantization of surviving commits, cold `objects/<commit_id>/` persistence (`BlockLedger.load`), retirement tombstones (`retired_ids` + `retired_policy_ids`), additive multi-layer `blame_prompt`, atomic stock-`vLLM` PEFT export (`gfn_block_manifest.json`, `schema_version: 2`), and fail-closed `apply_block_adapter_from_disk`.
- **`gfn/fingerprint.py`:** Shared Issue #7 base-checkpoint identity module (`schema: "gfn-base-v1"`) implementing RFC 8785 (JCS) canonical JSON (`jcs_dumps`), reshard- and tied-`lm_head`-invariant CPU-only `mmap` `weights_full`, fast `~15 ms` `weights_probe`, raw on-disk `config.json` JCS, full `tokenizer` vocab+merges+added/special+chat_template hashing, `BaseCheckpointDriftError`, and strict v1/v2 `detect_bundle_format` auto-dispatch.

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
