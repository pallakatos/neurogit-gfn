# `kkt2` Scientific Methodology & Algebraic Progression (`v1.0.6 -> v1.0.8`)

This document collects the mathematical formulation, architectural differences between `v1.0.6` (`--backend kkt`) and `v1.0.8` (`--backend kkt2`), and machine-verified Lean 4 theorems (`tests/formal_algebra.lean`, Lean 4.36.0, `0` `sorry`). For product usage, see [`README.md`](../README.md); for codebase layout, see [`docs/ARCHITECTURE.md`](ARCHITECTURE.md); for frozen empirical tables, see [`docs/BENCHMARKS.md`](BENCHMARKS.md).

---

## 1. Deliberate `v1.0.6 -> v1.0.8` Progression

Both `v1` (`--backend kkt`) and `v2` (`--backend kkt2`) preserve NeuroGit-GFN's zero-cycle algebraic stance (**`0` training epochs, `0` SGD/AdamW steps**, stock `.safetensors` serving, and millisecond selective rollback), while advancing four fundamental capabilities:

| Dimension | `v1.0.6 / v1.0.7` (`--backend kkt`) | `v1.0.8` (`--backend kkt2`, Default) |
| :--- | :--- | :--- |
| **Autograd / `.backward()`** | Used `.backward()` for `S_inv(l)` layer leverage & margin Jacobians | **Strict Gate G0: `0` neural `.backward()` calls**, `torch.inference_mode()` end-to-end |
| **Normalization topologies** | Pre-Norm exact; Post-Norm / Sandwich-Norm via local linear leverage | **Exact analytical Post-Norm Jacobian** (`apply_postnorm_jacobian_T`) + **closed-form RMSNorm tangent-plane Tikhonov pseudoinverse** (`exact_rmsnorm_tangent_pinv`, Theorem 10) + Armijo backtracking |
| **Long contexts & coding agents** | Single-turn chat & `<tool_call>` JSON spans | **Woodbury Context-Invariance Covariance** ($C_{\text{inv}} = C_{\text{gen}} + 6 C_{\Delta\text{ctx}}$) + **Split-Depth Winner-Cone KKT** (`L_cont` + `L_last`) + **Adaptive Relay `KV-SubjectBind`** for novel entities |
| **Multi-policy `N=20+` books** | 8-layer SVD null-space + asymmetric squared-hinge QP | **2–3 layer `Q_S` Residual Router + `L_last` Winner-Cone Book (`gfn.kkt2_book`)** with calibration-only `W0`-native trajectory alignment, `T2` contrastive teacher, served `bfloat16` PEFT gates during compile, and exact Schur + KKT-support + $O(r^3)$ factored SVD cold rollback |
| **Multi-commit composition & blame** | Coupled global QP ledger (`gfn_ledger.npz`) | **Abelian sparse-layer `BlockLedger`** (Theorems 5–6, uniform serving rank, zero `rank_pattern`, stock `vLLM` hot-swap) + zero-backprop counterfactual `blame_prompt` |

---

## 2. Core Mathematical Primitives

### 2.1 Woodbury Context-Invariance Covariance (`gfn/cgen.py`)
For each target MLP down-projection `nn.Linear` ($d_{\text{ff}} \to d_{\text{model}}$), we construct a base-model-global positive-definite metric:

$$C_{\text{inv}} = C_{\text{gen}} + \gamma_{\text{ctx}} C_{\Delta\text{ctx}} + \lambda I$$

where $C_{\text{gen}}$ captures general prose, code, and tool activations (`WIKI_SHIELD_CORPUS[:16]`, disjoint from held-out perplexity `[16:32]`) and $C_{\Delta\text{ctx}}$ penalizes hidden-state drift between short prompts and long system-prompted coding-agent contexts ($\gamma_{\text{ctx}} = 6.0$). Because $C_{\text{inv}}^{-1}$ is represented in Woodbury low-rank + scalar-diagonal form $(U, s, c_0)$, every metric product and $C_{\text{inv}}$-optimal SVD runs without materializing dense $d_{\text{ff}} \times d_{\text{ff}}$ matrices.

### 2.2 Universal Pre-Norm & Post-Norm Winner-Cone Dual KKT (`gfn/winner_cone.py`)
Let $W_U \in \mathbb{R}^{V \times d_{\text{model}}}$ be the unembedding matrix, $g_{\text{final}}$ the final RMSNorm gain, and $r_f$ the final RMS radius. For each decision token position $j$ with target token $t_j^+$ and screened active rivals $r \in \mathcal{R}_j$:
- **Shift-Invariant Absolute-Ceiling Dominance (Theorem 7):** Constraining $(w_{t^+} - w_r)^\top \Delta h \ge \tau$ across all active rivals guarantees strict top-1 dominance in the full vocabulary $V$ (screened via memory-bounded chunked passes, `< 200 MB` even at $V = 262\text{k}$).
- **Exact Analytical Post-Norm Jacobian:** On Pure Post-FFN and Sandwich RMSNorm blocks (`1 + weight` scaling auto-probed via `norm(ones)`), the exact transpose Jacobian of $h = \operatorname{RMSNorm}(y; g_{\text{post}})$ is computed analytically in closed form (`0` autograd):

$$J_{\text{post}}(y)^\top a = \frac{1}{r_y}\Big(g_{\text{post}} \odot a - \frac{\langle \hat{y}, g_{\text{post}} \odot a \rangle}{1} \hat{y}\Big), \qquad \hat{y} = \frac{y}{\|y\|_2}$$

- **Closed-Form Regularized RMSNorm Tangent-Plane Tikhonov Solve (Theorem 10):** Given a desired post-norm shift $\Delta h \in \mathbb{R}^{d}$, the exact minimum-norm pre-norm update $\delta v^*$ minimizing $\|D \delta v - \Delta h\|_2^2 + \lambda \|\delta v\|_2^2$ subject to $\hat{y}^\top \delta v = 0$ (where $D = \operatorname{diag}(g_{\text{post}} / r_y)$ can have arbitrary signed, unequal gains spanning orders of magnitude, and the radial $\varepsilon$-term of the full RMSNorm Jacobian vanishes identically on the tangent plane) has the unique closed form:

$$a_i = \frac{1}{d_i^2 + \lambda}, \quad w_0 = a \odot d \odot \Delta h, \quad z = a \odot \hat{y}, \quad \delta v^* = w_0 - \frac{\hat{y}^\top w_0}{\hat{y}^\top z} z$$

This replaces the earlier `amp > 5` gain switch and unit-renormalization branch with an analytic regularized tangent-plane operator (followed by an optional sphere-arc radial step bound `post_norm_arc_cap = 0.28`, which is a numerical safeguard outside the uncapped optimality theorem). Lean Theorems 10a–10b verify the uncapped integer-ring algebraic identities; floating-point accuracy (`< 1e-12` relative error vs. dense saddle-point KKT on signed unequal gains spanning $250\times$) is verified in `pytest`.
- **Equilibrated Dual QP & Stall Guard:** The dual problem $\min_{\alpha \ge 0} \tfrac{1}{2}\alpha^\top G \alpha - b^\top \alpha$ is solved with diagonal equilibration ($s_i = 1/\sqrt{G_{ii}}$) via projected L-BFGS-B (`kkt_res ~ 1e-7`), with an automatic relaxed-tolerance fallback (`ftol=1e-11`, small diagonal jitter) if `kkt_res > 1e-3` so ill-conditioned Post-Norm Grams never truncate the exported rollback support.
- **Armijo Backtracking & Exact Support Export:** On Post-Norm blocks, cutting-plane updates select `step in (1.0, 0.5, 0.25)` by true nonlinear post-norm violation reduction, exporting the converged support for cold `downdate_winner_cone_support` rollback (`0` forward passes).

### 2.3 Multi-Policy `Q_S` Residual Router Book (`gfn/kkt2_book.py`)
For $N = 20\text{–}40$ overlapping conditional policies (each with blind targets, break-glass waivers, and read-only siblings) compiled into standard PEFT weights with **no external inference-time router**:
1. **Calibration-Only `W0`-Native Trajectory Alignment:** During compilation, untouched `W0` raw token streams are captured on calibration waivers/siblings and targets so edits match `W0`'s native trailing formatting (e.g., code fences or trailing `\n`) rather than fighting base formatting tokens, and support native `thinking=ON` reasoning prefixes seamlessly.
2. **Domain-Agnostic `T2` Contrastive Teacher:** Extracts clean target residual shifts (`v_on = h_teacher - h_base`) without model-family prompts or gradient steps.
3. **`Q_S` Exact Null-Space Residual Router (Theorem 9a–9b):** On 1 (Pre-Norm) or 2 (Post-Norm/Sandwich) mid-to-late gate layers, the optimal $C_{\text{inv}}$-minimum-norm internal router with exact zero leakage on hard-protected waiver/sibling keys $K_{\text{hard}}$ is:

$$Q_S = C_{\text{inv}}^{-1} - C_{\text{inv}}^{-1} K_{\text{hard}} (K_{\text{hard}}^\top C_{\text{inv}}^{-1} K_{\text{hard}})^{-1} K_{\text{hard}}^\top C_{\text{inv}}^{-1}$$

$$D_{\text{gate}}^* = V_{\text{on}} (K_{\text{on}}^\top Q_S K_{\text{on}} + \lambda I)^{-1} (Q_S K_{\text{on}})^\top \implies D_{\text{gate}}^* K_{\text{hard}} = 0$$

4. **Merged `bfloat16` PEFT Gate Installation During Compile:** After solving each router wave, the compressed `bfloat16`-quantized low-rank gate (`B @ A`) is merged into the model weights before capturing `L_last` activations, closing the dense-vs-served quantization gap (`max |Δlogit| = 0.011–0.034` nats across `7B–14B`).
5. **Cold Disk Algebraic Rollback (`0` Forward Passes, Theorem 9c):** Retiring a policy subset drops its rows/columns via exact Banachiewicz/Schur downdate on `Q_S` gate waves, KKT-support downdate on `L_last`, and $O(r^3)$ factored $C_{\text{inv}}$-SVD (`compress_low_rank_cgen_factored`). Note that exact algebraic downdate guarantees `0` forward-pass matrix recomputation (`170–467 ms` compute; `0.54–2.39 s` incl. disk PEFT export), while downstream greedy-decoding parity vs. a fresh clean recompile is measured empirically (`93.9%–97.2%` on non-reasoning enterprise checkpoints; `73.89%` on live `Qwen3-14B thinking=ON`; `89.06%` on `zsRE N=256` and `99.22%` on `MultiCounterFact N=256`).

### 2.4 Adaptive Relay `KV-SubjectBind` (`gfn/entity_bind.py`)
For full-reply novel-entity edits (e.g., unseen internal tools or acronyms behind 3,000-token agent system prompts), `entity_bind.py` auto-discovers native late subject-copy attention heads, decouples Key redirection ($\delta K \in \operatorname{row}(M_k)$ with exact inverse RoPE across initial decode positions) from orthogonal Value payload injection ($\delta V \in \ker(M_k)$, Theorem 8), and enforces edit-distance-1/2 near-neighbor purity.

---

## 3. Machine-Verified Lean 4 Theorem Inventory (`tests/formal_algebra.lean`)

Verified with **Lean 4.36.0** (`lean tests/formal_algebra.lean`, **`0` `sorry`**; integer-ring algebraic identities paired with `float64`/`bfloat16` numerical tolerances in `pytest`):

| Theorem | Module | Formal Statement Verified |
| :--- | :--- | :--- |
| **1a–1e** | `gfn/subspace.py` | Orthogonal projection idempotence, exact null-space key shielding, and zero interference on shielded subspace |
| **2a–2b** | `gfn/compiler.py` | Pass-B tool-call residual orthogonality to Pass-A direct-chat basis $U_{\text{chat}}$ |
| **3a–3b** | `gfn/kkt.py` | Hadamard Frobenius-Gram PSD equivalence for asymmetric squared-hinge QP |
| **4a–4b** | `gfn/kkt.py` | Separability-aware exact KKT reduced-system rollback invariance |
| **5–6** | `gfn/block_ledger.py` | Abelian block-concatenation order-invariance and exact additive delta recovery under sparse-layer retirement |
| **7** | `gfn/winner_cone.py` | Shift-Invariant Absolute-Ceiling Dominance (pairwise margin implies strict full-vocabulary winner) |
| **8** | `gfn/entity_bind.py` | Decoupled KV-SubjectBind orthogonality ($\delta V \in \ker(M_k)$ preserves untouched key projections) |
| **9a–9c** | `gfn/kkt2_book.py` | `Q_S` exact zero-leakage ($D_{\text{gate}}^* K_{\text{hard}} = 0$), primal optimality, and exact Banachiewicz/Schur downdate identity |
| **10a–10b** | `gfn/winner_cone.py` | Unique global minimizer and exact closed-form solution of the constrained RMSNorm tangent-plane Tikhonov problem (`exact_rmsnorm_tangent_pinv`) |
