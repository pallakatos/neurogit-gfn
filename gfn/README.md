# `gfn` — Core NeuroGit-GFN Python Package (`1.0.7`)

`gfn` compiles conditional, unconditional, multi-token, and compositional behavioral policies directly into standard Hugging Face `PEFT` `.safetensors` adapters (`adapter_model.safetensors` + `adapter_config.json`) paired with a self-contained float64 KKT commit ledger (`gfn_ledger.npz` + `gfn_manifest.json`) for millisecond selective policy retirement (`git revert`) and multi-layer counterfactual attribution (`git blame`) — with **zero gradient-descent steps** and **zero inference-time routing overhead**.

## Package Architecture

| Module | Responsibility |
| :--- | :--- |
| `gfn/authoring.py` | Enterprise two-role GitOps workflow: staging `/pinch` intake (`propose_pinch`) -> 100% auto-generated `policies.yaml` (`save_policies_yaml` / `load_policies_yaml`) -> headless CI unseen-phrasing compiler & fail-closed verification gate (`compile_policy_book`). |
| `gfn/discovery.py` | Single-sweep batched multi-rule layer discovery via scale-invariant separability $S_{\text{inv}}(\ell)$ (`discover_layer_schedule`) with full-graph unsevered `register_hook` gradients. |
| `gfn/subspace.py` | Float64 orthonormal basis construction (`ortho_basis`), null-space shielding (`project_orthogonal`), and trace-normalized `SampleInvariantRidge`. |
| `gfn/kkt.py` | Coupled asymmetric squared-hinge KKT QP solver (`solve_asymmetric_hinge_qp`), Schur-complement warm start (`schur_spd_downdate`), and certified KKT rollback (`rollback_asymmetric_hinge_qp`). |
| `gfn/compiler.py` | Strict calibration-only `PolicySpec` contract and 3-stage compiler (`compile_policies`: conditional Dual-Cone or unconditional Single-Cone `L*` + continuation/bridge waves + topology-aware MultiToken cascade with dynamic `(N, d_in)` round-robin atom budgets). |
| `gfn/bundle.py` | Self-contained cold bundle (`GFNBundle`), disk-only `PEFT` `bfloat16` low-rank hook loader (`apply_peft_adapter_from_disk`), merged checkpoint exporter (`export_merged_model_dir`), cold `revert_rules`, and token-ID-exact multi-layer `blame_prompt`. |
| `gfn/harness.py` | Capability-introspected CausalLM loader (`discover_backbone`), chat/reasoning/tool-call template codec discovery (`DirectChatHarness`, `ReasoningSpec`, `ToolCallCodec`), batched KV-cached greedy decoder (`greedy_generate_with_ids`), and token-weighted NLL evaluator. |
| `gfn/studio.py` | CLI entrypoint (`python -m gfn compile | revert | blame | export-merged | chat`, including interactive `/pinch`, `/diff`, `/thinking`, `/blame`, `/revert`, `/status`, and `/log`). |

## Enterprise Two-Role GitOps Workflow

```bash
# 1. SecOps Staging Sandbox: reproduce ticket, /pinch, confirm scope, auto-generate policies.yaml
python -m gfn chat --model <org>/<model-id> --policies policies.yaml

# 2. Headless CI Pull-Request Gate: auto-synthesize unseen phrasings & verify fail-closed
python -m gfn compile --model <org>/<model-id> --policies policies.yaml --out-dir /tmp/bundle --verify

# 3. Selective Ticket Retirement (sub-2 ms cold KKT re-solve, zero retraining)
python -m gfn revert --bundle-dir /tmp/bundle --rules sec-4902-npm-axios-to-got --policies policies.yaml
```
