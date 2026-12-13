# `gfn` — Core NeuroGit-GFN Python Package (`1.0.8`)

`gfn` compiles conditional, unconditional, multi-token, coding-agent, and novel-entity knowledge & behavioral policies directly into standard Hugging Face `PEFT` `.safetensors` adapters (`adapter_model.safetensors` + `adapter_config.json`) with **zero `.backward()` calls**, **zero training epochs**, **zero model-family hardcoding**, and **zero inference-time routing overhead** — paired with a self-contained commit ledger for cold selective rollback (`gfn revert`) and counterfactual attribution (`gfn blame`).

## Package Architecture

| Module | Responsibility |
| :--- | :--- |
| `gfn/kkt2_commit.py` | **Default `v1.0.8` zero-backprop compiler (`--backend kkt2`):** unified `KKT2CompileConfig`, `compile_kkt2_commit`, `compile_kkt2_policy_book` executing strictly inside `torch.inference_mode()` (`0` `.backward()`, `0` epochs, never imports `gfn.span_commit`). |
| `gfn/kkt2_book.py` | **Zero-backprop multi-policy book compiler (`compile_kkt2_book`, `KKT2BookBundle`, `revert_kkt2_book_on_disk`):** universal Pre-Norm + Post-Norm + Sandwich-Norm `Q_S` Teacher-Delta Residual Router (`L_gate` waves) + `L_last` Exact Winner-Cone KKT + millisecond Schur & KKT-support cold rollback (`0` `.backward()`, `0` forward passes on rollback). |
| `gfn/cgen.py` | Base-model-global Woodbury Context-Invariance Covariance ($C_{\text{inv}} = C_{\text{gen}} + \gamma_{\text{ctx}} C_{\Delta\text{ctx}}$) with deterministic canonical column signs and atomic disk/memory cache. |
| `gfn/winner_cone.py` | Universal Pre-Norm + Post-Norm (`1 + weight` RMSNorm) exact Winner-Cone cutting-plane dual KKT solver (`solve_dual_qp_equilibrated`, analytical Post-Norm Jacobian, $C_{\text{inv}}$-optimal SVD, strict full-vocabulary `bfloat16` certificate). |
| `gfn/entity_bind.py` | Universal zero-backprop Adaptive Relay `KV-SubjectBind` for unseen novel-entity full-reply edits (native subject-copy head discovery, exact K/V decoupling + inverse RoPE + `k_norm`/Post-Norm inversion, early `L_lex` long-context relay, edit-distance-1/2 near-neighbor purity gate). |
| `gfn/span_data.py` | Pure zero-gradient declarative rules (`SpanEditRule`, `SpanExample`, `ContrastPair`, `DecisionAnchor`) and `W0` rollout trajectory synthesis (including escaped-JSON `edit_file` / `write_file` tool-call schemas). |
| `gfn/block_ledger.py` | Content-addressed Abelian block-concatenation ledger (`BlockCommit`, `BlockLedger`) supporting sparse-layer uniform-rank stock-`vLLM` PEFT export (zero `rank_pattern`), cold disk `revert`, retirement tombstones, and multi-layer `blame_prompt`. |
| `gfn/fingerprint.py` | Shared Issue #7 `gfn-base-v1` base-checkpoint identity (`mmap` `weights_full`, `~15 ms` `weights_probe`, RFC 8785 JCS `config.json`, full `tokenizer` hash, `gfn check-base`, `--allow-base-drift`). |
| `gfn/authoring.py` | Enterprise two-role GitOps workflow: staging `/pinch` intake (`propose_pinch`) -> auto-generated `policies.yaml` -> headless CI compiler & fail-closed verification gate. |
| `gfn/studio.py` | CLI entrypoint (`gfn compile | check-base | rebase | revert | blame | export-merged | chat`, with `--backend kkt2` default, `--backend kkt` v1, and opt-in `--backend span-experimental`). |
| `gfn/harness.py` | Zero-hardcoding runtime introspection (`discover_backbone`, `ReasoningSpec`, `ToolCallCodec`, batched greedy decode). |
| `gfn/discovery.py`, `subspace.py`, `kkt.py`, `compiler.py`, `bundle.py` | Untouched published `v1.0.6`/`v1.0.7` closed-form `v1` KKT engine (`--backend kkt`) & `gfn_ledger.npz` millisecond CPU rollback. |
| `gfn/span_commit.py` | Opt-in experimental multi-layer AdamW baseline (`--backend span-experimental`, lazily imported via PEP 562 `__getattr__`). |

## Enterprise Two-Role GitOps Workflow

```bash
# 1. SecOps Staging Sandbox: reproduce ticket, /pinch, confirm scope, auto-generate policies.yaml
gfn chat --model <org>/<model-id> --policies policies.yaml --bundle-dir ./bundle

# 2. Headless CI Pull-Request Gate: zero-backprop kkt2 compilation & strict BF16 verification
gfn compile --model <org>/<model-id> --policies policies.yaml --out-dir ./bundle --verify

# 3. Selective Ticket Retirement (cold from disk, zero retraining)
gfn revert --bundle-dir ./bundle --rules sec-4902-npm-axios-to-got --policies policies.yaml
```
