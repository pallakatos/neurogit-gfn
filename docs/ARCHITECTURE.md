# Codebase Architecture & Contributor Guide (`gfn` `1.0.8`)

This guide explains how `NeuroGit-GFN` is organized, what each Python module owns, and how to run tests or contribute changes. For mathematical derivations, Lean 4 theorems, and version-to-version scientific progression (`v1.0.6 -> v1.0.8`), see [`docs/KKT2_METHODOLOGY.md`](KKT2_METHODOLOGY.md); for empirical numbers, see [`docs/BENCHMARKS.md`](BENCHMARKS.md).

---

## 1. Repository Layout

```text
neurogit-gfn/
├── gfn/                   # Core Python package (published in wheel; zero inference-server dependency)
├── examples/              # Starter policy packs (axios_quarantine.yaml, nist_pqc_migration.yaml)
├── docs/                  # Architecture, CLI reference, methodology, and 1B-14B benchmarks
├── demo/                  # Offline browser replays (index.html, kkt2.html, pqc.html, live_weight_surgery.html) & SVGs
├── benchmarks/            # Reproducible benchmark runner, baselines, and frozen result JSONs
└── tests/                 # Unit/subprocess/doc-sync tests + Lean 4 proofs (formal_algebra.lean)
```

**Compile-time vs. serving-time split:** `gfn/` runs only when authoring, compiling, checking, blaming, reverting, or rebasing bundles. At production inference time, stock `vLLM` (`--enable-lora`), Hugging Face `PEFT`, or `Transformers` (`gfn export-merged`) loads `adapter_model.safetensors` + `adapter_config.json` directly with **zero `gfn` runtime code**.

---

## 2. How `gfn/` Is Structured

### Layer A: CLI, Intake, & Base Identity (`studio.py`, `authoring.py`, `fingerprint.py`)
- **`gfn/studio.py`:** CLI entrypoint (`gfn --version | chat | compile | check-base | rebase | blame | revert | export-merged`) and interactive Studio REPL (`/pinch`, `/diff`, `/thinking`, `/blame`, `/revert`, `/status`, `/log`, `/restore`).
- **`gfn/authoring.py`:** Optional zero-LLM GitOps intake (`propose_pinch` -> `policies.yaml` -> `compile_policy_book`, supporting `standard`, `inline_code`, `category_default`, and `wildcard_package_suffix` scopes). Programmatic callers supplying `PolicySpec` or `SpanEditRule` directly bypass this layer.
- **`gfn/fingerprint.py`:** Base-checkpoint identity (`gfn-base-v1`, CPU-only `mmap` weight hashing, canonical JSON config hashing, tokenizer hashing, drift detection, and v1/v2 bundle format auto-dispatch).

### Layer B: Model & Tokenizer Auto-Discovery (`harness.py`)
`gfn/harness.py` discovers decoder structure and chat/tool/reasoning protocols at runtime without hardcoding model-family names (`qwen`, `llama`, `gemma`, `mistral`, `olmo`, `deepseek`) or tag literals:
- **`load_causal_lm` & `discover_backbone` (`BackboneSpec`):** Locates the active text decoder `ModuleList` (including multimodal wrappers), identifies each block's MLP contraction `nn.Linear`, and classifies FFN normalization (`Pre-RMSNorm`, `Pure Post-FFN RMSNorm`, or `Sandwich Pre+Post RMSNorm`).
- **`ReasoningSpec.discover` & `ToolCallCodec.discover`:** Probes the tokenizer's Jinja `chat_template` to detect reasoning tags/toggles and native tool-call envelopes in memory.
- **`WIKI_SHIELD_CORPUS`:** Neutral encyclopedia corpus used to construct background null-space / covariance shields.

### Layer C: Default v2 Zero-Backprop `kkt2` Engine (`--backend kkt2`)
All v2 modules execute under `torch.inference_mode()` with `0` neural `.backward()` calls and `0` training epochs (see [`docs/KKT2_METHODOLOGY.md`](KKT2_METHODOLOGY.md) for mathematical details):
- **`gfn/span_data.py`:** Declarative rule schemas (`SpanEditRule`, `ContrastPair`, `DecisionAnchor`) and `W0`-rollout context synthesis for chat and coding-agent tool calls.
- **`gfn/cgen.py`:** Base-model-global Woodbury Context-Invariance Covariance ($C_{\text{inv}}$), deterministically sign-normalized and cached per checkpoint.
- **`gfn/winner_cone.py`:** Universal Pre-Norm and Post-Norm Winner-Cone dual KKT solver, closed-form RMSNorm tangent-plane pseudoinverse, factored $C_{\text{inv}}$-optimal SVD, strict all-vocabulary `bfloat16` certification, and KKT-support downdate for cold rollback.
- **`gfn/entity_bind.py`:** Zero-backprop Adaptive Relay `KV-SubjectBind` for novel-entity full-reply knowledge edits with near-neighbor purity gating.
- **`gfn/kkt2_commit.py`:** Single-commit orchestrator (`compile_kkt2_commit`, `compile_kkt2_policy_book`) combining Split-Depth span compilation and entity binding.
- **`gfn/kkt2_book.py`:** Multi-policy enterprise book compiler (`compile_kkt2_book`, `revert_kkt2_book_on_disk`) pairing `Q_S` counterfactual residual routers with an `L_last` Winner-Cone KKT head and cold Schur + support rollback.
- **`gfn/block_ledger.py`:** Content-addressed sparse-layer `BlockLedger` (Abelian block concatenation, uniform-rank `PEFT` export without `rank_pattern`, cold disk revert, and zero-backprop counterfactual `blame_prompt`).

### Layer D: Preserved v1 `kkt` Core & Opt-In Experimental Baseline
- **v1 `--backend kkt` (`discovery.py`, `subspace.py`, `kkt.py`, `compiler.py`, `bundle.py`):** Untouched published `v1.0.6`/`v1.0.7` closed-form SVD null-space shielding, asymmetric squared-hinge QP, and `gfn_ledger.npz` bundle format. Retained for full backward compatibility and paper reproduction.
- **Opt-in `--backend span-experimental` (`span_commit.py`):** Lazily imported multi-layer AdamW baseline for head-to-head research comparisons; never loaded on the default `kkt2` code path.

---

## 3. Contributing & Working With the Reproducibility Freeze

To guarantee that published `gfn/` sources match verified digests, `tests/test_cleanliness.py` checks `FROZEN_GFN_SHA256` for every module in `gfn/` (while `tests/test_span_commit_ledger.py` separately verifies byte-identity of the untouched v1 core modules) and enforces an AST guard against model-family and agent-tag hardcoding:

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
   - Update the corresponding SHA-256 entry in `FROZEN_GFN_SHA256` inside `tests/test_cleanliness.py` so reviewers can see explicitly which modules changed.
