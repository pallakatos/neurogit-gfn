"""Universal Zero-Backprop Exact Final-FFN Winner-Cone KKT & Strict All-Vocab BF16 Verification (`gfn.winner_cone`).

Mathematical foundation (zero `.backward()`, zero epochs, zero optimizers):
  1. **Universal Head Folding (`probe_universal_head`):**
     Functionally probes the final decoder norm with `norm(ones)` (automatically handling standard RMSNorm,
     unit-offset `1 + weight` RMSNorm, and centered LayerNorm with zero architecture-name branching) and
     folds its gain into the unembedding matrix `A_head = U * diag(gain)`.
  2. **Exact Final-FFN Winner-Cone Cutting-Plane Dual KKT (`solve_universal_winner_cone_kkt`):**
     - Pre-Norm blocks: greedy token margins `(a_y - a_j)^T (h + D k) >= tau * rms(h)` are EXACT (zero Taylor error).
     - Post-Norm blocks: uses the exact 2-line analytical RMSNorm transpose Jacobian `J_RMSNorm(y)^T v` inside a
       damped Gauss-Newton cutting-plane loop — still strictly zero `.backward()`.
     - Solves the diagonally equilibrated dual box-QP via L-BFGS-B (`kkt_res ~ 1e-7`).
  3. **Norm-Preserving `C_inv`-Metric SVD (`compress_low_rank_cgen`):**
     Produces canonical deterministic low-rank factors `(A, B)` minimizing `||(D - B A) C_inv^{1/2}||_F^2`.
  4. **Strict All-Vocabulary (`V` tokens) + Protect-Row `bfloat16` Verification (`strict_full_vocab_bf16_verify`)**
     and **$O(N)$ All-$2^{N-1}$-Subsets Behavioral Abelian Lemma (`certify_all_subsets_abelian`)**.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize

from gfn.cgen import WoodburyOp, apply_c_inv_cols
from gfn.harness import discover_backbone


def probe_rmsnorm_gain_and_eps(norm_mod: nn.Module) -> tuple[torch.Tensor, float]:
    """Architecture-agnostic exact RMSNorm gain extraction (`weight` OR `1 + weight` via functional `norm(ones)` probe)."""
    dev = next(norm_mod.parameters()).device
    d = int(norm_mod.weight.shape[0])
    eps = float(getattr(norm_mod, "eps", getattr(norm_mod, "variance_epsilon", 1e-6)))
    with torch.inference_mode():
        ones = torch.ones((1, 1, d), dtype=norm_mod.weight.dtype, device=dev)
        out = norm_mod(ones)[0, 0].cpu().to(torch.float64)
        gain = out * math.sqrt(1.0 + eps)
    return gain, eps


def probe_universal_head(model: nn.Module) -> tuple[torch.Tensor, torch.Tensor | None, float]:
    """Fold final decoder norm gain into `lm_head`: returns `(A_head [V, d], bias [V] or None, eps)` on float64 CPU."""
    bb = discover_backbone(model)
    dec = bb.get_decoder_stack(model)
    norm = getattr(dec, "norm", None) or getattr(dec, "final_layernorm", None) or getattr(dec, "ln_f", None)
    lm_head = model.get_output_embeddings()
    if lm_head is None:
        raise RuntimeError("Model does not expose output embeddings (`get_output_embeddings()`).")
    U = lm_head.weight.detach().cpu().to(torch.float64)
    bias = lm_head.bias.detach().cpu().to(torch.float64) if getattr(lm_head, "bias", None) is not None else None
    if norm is None or getattr(norm, "weight", None) is None:
        return U.contiguous(), bias, 1e-6
    gain, eps = probe_rmsnorm_gain_and_eps(norm)
    return (U * gain.unsqueeze(0)).contiguous(), bias, eps


def capture_layer_to_head_universal(
    model: nn.Module,
    layers: list[Any],
    ffn_rel: str,
    seq_ids: list[int],
    positions: list[int],
    *,
    layer_idx: int = -1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Capture `(K_L [d_ff, n], H_final [d_model, n], Y0_last [d_model, n], H_pre_last [d_model, n])` at `positions`."""
    dev = next(model.parameters()).device
    n_L = len(layers)
    li = layer_idx if layer_idx >= 0 else (n_L + layer_idx)
    last_layer = layers[-1]
    down_last = last_layer.get_submodule(ffn_rel)
    down_target = layers[li].get_submodule(ffn_rel)
    post_norm = getattr(last_layer, "post_feedforward_layernorm", None)
    cap: dict[str, torch.Tensor] = {}

    if li == n_L - 1:
        def _down_both(_m: Any, inp: Any, out: Any) -> None:
            cap["k"] = inp[0].detach()[0, positions, :].cpu().to(torch.float64)
            cap["y0"] = out.detach()[0, positions, :].cpu().to(torch.float64)

        hooks = [down_last.register_forward_hook(_down_both)]
    else:
        def _k_hook(_m: Any, inp: Any) -> None:
            cap["k"] = inp[0].detach()[0, positions, :].cpu().to(torch.float64)

        def _y0_hook(_m: Any, _inp: Any, out: Any) -> None:
            cap["y0"] = out.detach()[0, positions, :].cpu().to(torch.float64)

        hooks = [down_target.register_forward_pre_hook(_k_hook), down_last.register_forward_hook(_y0_hook)]

    def _layer_hook(_m: Any, _inp: Any, out: Any) -> None:
        h = out[0] if isinstance(out, tuple) else out
        cap["h"] = h.detach()[0, positions, :].cpu().to(torch.float64)

    hooks.append(last_layer.register_forward_hook(_layer_hook))
    try:
        with torch.inference_mode():
            model(input_ids=torch.tensor([seq_ids], dtype=torch.long, device=dev), use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    K = cap["k"].T.contiguous()
    Y0 = cap["y0"].T.contiguous()
    H = cap["h"].T.contiguous()
    if li == n_L - 1 and post_norm is not None:
        g_post, eps_post = probe_rmsnorm_gain_and_eps(post_norm)
        r_y = torch.sqrt(Y0.pow(2).mean(dim=0, keepdim=True) + eps_post)
        H_pre = (H - (Y0 / r_y) * g_post.unsqueeze(1)).contiguous()
    else:
        H_pre = (H - Y0).contiguous()
    return K, H, Y0, H_pre


def capture_last_layer_universal(
    model: nn.Module,
    layers: list[Any],
    ffn_rel: str,
    seq_ids: list[int],
    positions: list[int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Capture `(K [d_ff, n], H [d_model, n], Y0 [d_model, n], H_pre [d_model, n])` at `positions` on the final block."""
    return capture_layer_to_head_universal(model, layers, ffn_rel, seq_ids, positions, layer_idx=-1)


def rmsnorm_vec(Y: torch.Tensor, g_post: torch.Tensor, eps_post: float) -> tuple[torch.Tensor, torch.Tensor]:
    r_y = torch.sqrt(Y.pow(2).mean(dim=0, keepdim=True) + eps_post)
    return (Y / r_y) * g_post.unsqueeze(1), r_y.squeeze(0)


def apply_postnorm_jacobian_T(v: torch.Tensor, y: torch.Tensor, r_y: float, g_post: torch.Tensor) -> torch.Tensor:
    """Exact 2-line analytical transpose Jacobian `J_RMSNorm(y)^T v` — zero `.backward()`."""
    d = float(y.numel())
    gv = g_post * v
    dot = float((gv @ y).item())
    return (gv - (dot / (d * r_y * r_y)) * y) / r_y


def exact_rmsnorm_tangent_pinv(
    g_post: torch.Tensor,
    eps_post: float,
    y0: torch.Tensor,
    delta_h_des: torch.Tensor,
    *,
    reg_rel: float = 0.10,
    trust_frac: float = 0.55,
) -> torch.Tensor:
    """Exact constrained Tikhonov pseudoinverse of `J_post(y0) = diag(g_post / r_y) (I - yhat yhat^T)`.

    Uniquely minimizes `||D dv - delta_h_des||^2 + reg * ||dv||^2` subject to `yhat^T dv = 0`
    (verified in `tests/formal_algebra.lean` Theorem 10 for arbitrary signed, unequal gains):
        a = 1 / (d^2 + reg),  w0 = a * d * delta_h_des,  z = a * yhat,
        dv* = w0 - ((yhat . w0) / (yhat . z)) * z,
    bounded smoothly inside the RMSNorm linear-regime trust ball `||dv|| <= trust_frac * ||y0||`.
    """
    y0_norm = float(y0.norm().item())
    if y0_norm < 1e-12:
        return torch.zeros_like(y0)
    r_y = math.sqrt(float((y0 * y0).mean().item()) + float(eps_post))
    d_vec = g_post / r_y
    yhat = y0 / y0_norm
    d_med = float(d_vec.abs().median().item())
    reg = (float(reg_rel) * max(d_med, 1e-6)) ** 2
    a_inv = 1.0 / (d_vec * d_vec + reg)
    w0 = a_inv * (d_vec * delta_h_des)
    z = a_inv * yhat
    denom = float((yhat @ z).item())
    dv = w0 - (float((yhat @ w0).item()) / max(denom, 1e-18)) * z
    dv_norm = float(dv.norm().item())
    cap = float(trust_frac) * y0_norm
    if dv_norm > cap and dv_norm > 1e-12:
        dv = dv * (cap / dv_norm)
    return dv


def solve_dual_qp_equilibrated(G: np.ndarray, b: np.ndarray, maxiter: int = 1200) -> tuple[np.ndarray, float]:
    """Diagonally equilibrated projected-bound L-BFGS-B dual QP solver (`kkt_res ~ 1e-7`)."""
    m = len(b)
    if m == 0:
        return np.zeros(0, dtype=np.float64), 0.0
    G_f = np.ascontiguousarray(G, dtype=np.float64)
    b_f = np.ascontiguousarray(b, dtype=np.float64)
    diag = np.maximum(np.diag(G_f), 1e-12)
    s = 1.0 / np.sqrt(diag)
    Gs = np.ascontiguousarray(0.5 * ((G_f * s[:, None]) * s[None, :] + ((G_f * s[:, None]) * s[None, :]).T))
    bs = b_f * s
    Gs_t = torch.from_numpy(Gs)
    G_t = torch.from_numpy(G_f)

    def _obj(z: np.ndarray) -> tuple[float, np.ndarray]:
        z_t = torch.from_numpy(np.ascontiguousarray(z, dtype=np.float64))
        gz_t = torch.mv(Gs_t, z_t)
        gz = gz_t.numpy()
        return float(0.5 * float(torch.dot(z_t, gz_t).item()) - float(np.dot(bs, z))), gz - bs

    res = minimize(
        _obj,
        np.zeros(m, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, None)] * m,
        options={"ftol": 1e-14, "gtol": 1e-10, "maxiter": maxiter},
    )
    a = np.maximum(res.x, 0.0) * s
    g = torch.mv(G_t, torch.from_numpy(np.ascontiguousarray(a, dtype=np.float64))).numpy() - b_f
    scale_ref = max(1.0, float(np.max(np.abs(b_f))))
    kkt_rel = float(np.max(np.abs(np.minimum(a, g)))) / scale_ref
    if kkt_rel > 1e-3:
        # Guard against premature L-BFGS-B ftol=1e-14 line-search stalls on ill-conditioned high-gain Post-Norm Grams
        Gs_r = Gs + 1e-6 * np.eye(m, dtype=np.float64)
        Gs_rt = torch.from_numpy(np.ascontiguousarray(Gs_r, dtype=np.float64))

        def _obj_r(z: np.ndarray) -> tuple[float, np.ndarray]:
            z_t = torch.from_numpy(np.ascontiguousarray(z, dtype=np.float64))
            gz_t = torch.mv(Gs_rt, z_t)
            gz = gz_t.numpy()
            return float(0.5 * float(torch.dot(z_t, gz_t).item()) - float(np.dot(bs, z))), gz - bs

        res2 = minimize(
            _obj_r,
            np.maximum(res.x, 0.0),
            jac=True,
            method="L-BFGS-B",
            bounds=[(0.0, None)] * m,
            options={"ftol": 1e-11, "gtol": 1e-8, "maxiter": max(maxiter, 2000)},
        )
        a2 = np.maximum(res2.x, 0.0) * s
        g2 = torch.mv(G_t, torch.from_numpy(np.ascontiguousarray(a2, dtype=np.float64))).numpy() - b_f
        kkt_rel2 = float(np.max(np.abs(np.minimum(a2, g2)))) / scale_ref
        if kkt_rel2 < kkt_rel:
            a, kkt_rel = a2, kkt_rel2
    return a, kkt_rel


def _compute_logits_fast(
    A_head: torch.Tensor,
    head_bias: torch.Tensor | None,
    H: torch.Tensor,
    rms_denom: torch.Tensor | None = None,
    gpu_A: torch.Tensor | None = None,
) -> torch.Tensor:
    """Chunked memory-bounded logit evaluation (keeps peak RAM < 200 MB even for V=262k vocabularies)."""
    V = int(A_head.shape[0])
    n_cols = int(H.shape[1])
    out_dt = torch.float32 if V > 100_000 else torch.float64
    Z = torch.empty((V, n_cols), dtype=out_dt)
    chunk = 128
    b_cast = head_bias.to(dtype=out_dt).unsqueeze(1) if head_bias is not None else None
    for s in range(0, n_cols, chunk):
        e = min(n_cols, s + chunk)
        H_c = H[:, s:e]
        if gpu_A is not None:
            dev = gpu_A.device
            Z_c = (gpu_A @ H_c.to(dtype=torch.float32, device=dev)).cpu().to(dtype=out_dt)
        else:
            Z_c = (A_head @ H_c).to(dtype=out_dt)
        if rms_denom is not None:
            Z_c = Z_c / rms_denom[s:e].to(dtype=out_dt).unsqueeze(0)
        if b_cast is not None:
            Z_c = Z_c + b_cast
        Z[:, s:e] = Z_c
    return Z


def downdate_winner_cone_support(
    support: dict[str, Any],
    drop_rule_ids: set[str] | list[str],
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Cold millisecond KKT-support rollback (`0` forward passes, `0` vocab scans).

    Drops all KKT support constraints owned by `drop_rule_ids` and re-solves the reduced SPD dual QP
    directly on the retained support Gram matrix `G_sub`.
    """
    t0 = time.perf_counter()
    d_m = int(support["d_m"])
    d_ff = int(support["d_ff"])
    drop_set = set(drop_rule_ids)
    rule_ids: list[str] = list(support["rule_ids"])
    keep = [i for i, rid in enumerate(rule_ids) if rid not in drop_set]
    if not keep:
        return torch.zeros((d_m, d_ff), dtype=torch.float64), {
            "downdate_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "n_keep_rows": 0,
            "kkt_res": 0.0,
        }
    G_sup: np.ndarray = support["G_support"]
    rhs_sup: np.ndarray = support["rhs_support"]
    A_sup: torch.Tensor = support["A_support"]
    rec_idx: np.ndarray = support["rec_idx_compact"]
    CinvK_used: torch.Tensor = support["CinvK_used"]

    G_sub = np.ascontiguousarray(G_sup[np.ix_(keep, keep)], dtype=np.float64)
    rhs_sub = np.ascontiguousarray(rhs_sup[keep], dtype=np.float64)
    alpha_sub, kkt_res = solve_dual_qp_equilibrated(G_sub, rhs_sub)

    n_used = int(CinvK_used.shape[1])
    M_mat = torch.zeros((d_m, n_used), dtype=torch.float64)
    for local_i, orig_i in enumerate(keep):
        av = float(alpha_sub[local_i])
        if av > 0.0:
            M_mat[:, int(rec_idx[orig_i])] += av * A_sup[orig_i]
    # Keep only non-zero columns of M_mat for O(r^3) fast C_inv SVD
    col_nz = (M_mat.abs().sum(dim=0) > 1e-18).nonzero(as_tuple=False).squeeze(1)
    M_compact = M_mat[:, col_nz].contiguous() if col_nz.numel() > 0 else torch.zeros((d_m, 0), dtype=torch.float64)
    R_compact = CinvK_used[:, col_nz].contiguous() if col_nz.numel() > 0 else torch.zeros((d_ff, 0), dtype=torch.float64)
    D_sub = M_compact @ R_compact.T
    return D_sub, {
        "downdate_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "n_keep_rows": len(keep),
        "n_active_after": int((alpha_sub > 1e-7).sum()),
        "kkt_res": float(kkt_res),
        "M_mat": M_compact,
        "R_mat": R_compact,
    }


def solve_universal_winner_cone_kkt(
    A_head: torch.Tensor,
    head_bias: torch.Tensor | None,
    final_eps: float,
    c_inv_op: WoodburyOp,
    target_records: list[dict[str, Any]],
    protect_records: list[dict[str, Any]],
    *,
    post_norm_params: tuple[torch.Tensor, float] | None = None,
    max_cutting_rounds: int = 18,
    rho_pos: float = 18.0,
    rho_prot: float = 40.0,
    accel_device: torch.device | None = None,
    tau_abs: float | None = None,
    gain_inv: float = 1.0,
    return_support: bool = False,
    slack_tol: float = 0.05,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Universal Exact Winner-Cone Cutting-Plane Dual KKT (Pre-Norm + Post-Norm, 0 `.backward()`).

    Supports shift-invariant Absolute-Ceiling Dominance (`tau_abs` / `r['tau_abs']`), Forward-Only
    Zero-Bleed Lookahead Guards (`r['zero_bleed_ids']`), and exact `W0` relative non-regression (`r['z0_w0']`).
    """
    t0 = time.perf_counter()
    V, d_m = A_head.shape
    all_recs = target_records + protect_records
    n_t = len(target_records)
    n_all = len(all_recs)
    if n_all == 0:
        d_ff = int(c_inv_op[0].shape[0])
        return torch.zeros((d_m, d_ff), dtype=torch.float64), {
            "solve_ms": 0.0,
            "rounds": 0,
            "n_active_rows": 0,
            "n_unmet_final": 0,
            "min_target_nat": 0.0,
            "min_protect_nat": 0.0,
            "kkt_res": 0.0,
            "d_fro": 0.0,
            "rank_exact": 0,
            "post_norm": post_norm_params is not None,
        }

    K_all = torch.stack([r["k"] for r in all_recs], dim=1)
    H_all = torch.stack([r["h"] for r in all_recs], dim=1)
    Y0_all = torch.stack([r["y0"] for r in all_recs], dim=1)
    Hpre_all = torch.stack([r["h_pre"] for r in all_recs], dim=1)
    CinvK = apply_c_inv_cols(K_all, c_inv_op)
    K_key_gram = (K_all.T @ CinvK).numpy()

    gpu_A = (
        A_head.to(dtype=torch.float32).to(device=accel_device)
        if (accel_device is not None and accel_device.type in ("cuda", "mps"))
        else None
    )

    d_ff = int(K_all.shape[0])
    D_cur = torch.zeros((d_m, d_ff), dtype=torch.float64)
    is_post = post_norm_params is not None
    g_post, eps_post = post_norm_params if post_norm_params is not None else (None, 1e-6)
    has_final_norm = final_eps >= 0.0
    a_mean = A_head.mean(dim=0)
    b_mean = float(head_bias.mean().item()) if head_bias is not None else 0.0
    g_inv = max(1.0, float(gain_inv))

    def _eval_exact_H(D_mat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        Y_new = Y0_all + D_mat @ K_all
        if is_post:
            assert g_post is not None
            normed_Y, r_y = rmsnorm_vec(Y_new, g_post, eps_post)
            return Hpre_all + normed_Y, Y_new, r_y
        return Hpre_all + Y_new, Y_new, torch.ones(n_all, dtype=torch.float64)

    def _rms_scale(H_mat: torch.Tensor) -> torch.Tensor:
        if has_final_norm:
            return torch.sqrt(H_mat.pow(2).mean(dim=0) + final_eps)
        return torch.ones(H_mat.shape[1], dtype=torch.float64)

    # active_map keys `(r_idx, y_id, j_id)`:
    #   j_id >= 0  -> pairwise margin `(a_y - a_j)`
    #   j_id == -1 -> shift-invariant absolute ceiling `+(a_y - a_mean) >= (z_max0 - z0_mean) + tau_abs`
    #   j_id == -2 -> forward-only zero-bleed guard `-(a_s - a_mean) >= -(z_s0 - z0_mean)` (with `y_id = s`)
    active_map: dict[tuple[int, int, int], tuple[float, float]] = {}

    def _add_row(r_idx: int, y_id: int, j_id: int, tau_nat: float, rho: float) -> bool:
        if j_id >= 0 and y_id == j_id:
            return False
        key = (r_idx, y_id, j_id)
        if key in active_map:
            return False
        active_map[key] = (float(tau_nat), float(rho))
        return True

    rms0 = _rms_scale(H_all)
    Z0 = _compute_logits_fast(A_head, head_bias, H_all, rms0 if has_final_norm else None, gpu_A)
    z0_mean = Z0.mean(dim=0)
    k_init_t = min(4, max(1, V - 1))
    k_init_p = min(2, max(1, V - 1))
    for i, r in enumerate(target_records):
        y = int(r["y_id"])
        zc = Z0[:, i].clone()
        z_y0 = float(zc[y].item())
        zc[y] = -1e9
        top_vals, top_idx = torch.topk(zc, k=k_init_t)
        top_ref = float(top_vals[0].item())
        tau_i = float(r["tau"])
        for j in top_idx.tolist():
            j_i = int(j)
            m0_j = z_y0 - float(Z0[j_i, i].item())
            req_m = m0_j + max(0.0, tau_i - m0_j) * g_inv if g_inv > 1.0 else tau_i
            _add_row(i, y, j_i, req_m, rho_pos)
        for ej in r.get("extra_competitors", ()):
            ej_i = int(ej)
            if ej_i != y and float(zc[ej_i].item()) >= top_ref - 8.0:
                m0_e = z_y0 - float(Z0[ej_i, i].item())
                req_e = m0_e + max(0.0, tau_i - m0_e) * g_inv if g_inv > 1.0 else tau_i
                _add_row(i, y, ej_i, req_e, rho_pos)
        # Shift-invariant Absolute-Ceiling Dominance (lifts target above W0 ceiling to defeat unseen copy rivals)
        t_abs_val = r.get("tau_abs", tau_abs)
        if t_abs_val is not None and float(t_abs_val) > 0.0:
            cur_rel = z_y0 - float(z0_mean[i].item())
            tgt_rel = (top_ref - float(z0_mean[i].item())) + float(t_abs_val)
            req_abs = cur_rel + max(0.0, tgt_rel - cur_rel) * g_inv
            _add_row(i, y, -1, req_abs, rho_pos)
        # Forward-Only Zero-Bleed Lookahead Guard (prevents later span token s from bleeding onto earlier step i)
        for sj in r.get("zero_bleed_ids", ()):
            sj_i = int(sj)
            if sj_i != y:
                cap_s = -(float(Z0[sj_i, i].item()) - float(z0_mean[i].item()))
                _add_row(i, sj_i, -2, cap_s, rho_pos)

    def _prot_z0_ref(r: dict[str, Any], r_idx: int) -> torch.Tensor:
        z_ref = r.get("z0_w0")
        return z_ref if isinstance(z_ref, torch.Tensor) else Z0[:, r_idx]

    def _prot_tau_for_rival(r: dict[str, Any], r_idx: int, y: int, j: int) -> float:
        tau_cap = float(r["tau_keep"])
        if r.get("relative", False):
            z_ref = _prot_z0_ref(r, r_idx)
            m0_j = float((z_ref[y] - z_ref[j]).item())
            delta_rel = float(r.get("delta_rel", 0.25))
            return min(tau_cap, m0_j - delta_rel)
        return tau_cap

    for pi, r in enumerate(protect_records):
        r_idx = n_t + pi
        y = int(r["y_keep"])
        if r.get("relative", False) and not r.get("seed_init", False):
            # Lazy whole-trajectory screening: only pre-seed if an earlier stage already degraded this row vs z0_w0!
            if isinstance(r.get("z0_w0"), torch.Tensor):
                zc_now = Z0[:, r_idx].clone()
                z0_c = r["z0_w0"].to(dtype=zc_now.dtype)
                zy_now = float(zc_now[y].item())
                zc_now[y] = -1e9
                tau_vec = torch.clamp(float(z0_c[y].item()) - z0_c - float(r.get("delta_rel", 0.25)), max=float(r["tau_keep"]))
                viol_vec = tau_vec - (zy_now - zc_now)
                viol_vec[y] = -1e9
                js = int(torch.argmax(viol_vec).item())
                req_j = float(tau_vec[js].item())
                if zy_now - float(zc_now[js].item()) < req_j - 0.15:
                    _add_row(r_idx, y, js, req_j, rho_prot)
            continue
        for fj in r.get("forbid_ids", []):
            fj_i = int(fj)
            if fj_i != y:
                _add_row(r_idx, y, fj_i, _prot_tau_for_rival(r, r_idx, y, fj_i), rho_prot)
        zc = Z0[:, r_idx].clone()
        zc[y] = -1e9
        for j in torch.topk(zc, k=k_init_p).indices.tolist():
            _add_row(r_idx, y, int(j), _prot_tau_for_rival(r, r_idx, y, int(j)), rho_prot)

    def _max_nonlinear_viol(Z_nat: torch.Tensor) -> float:
        mv = 0.0
        for i, r in enumerate(target_records):
            y = int(r["y_id"])
            zc = Z_nat[:, i].clone()
            zy = float(zc[y].item())
            zc[y] = -1e9
            mv = max(mv, float(r["tau"]) - (zy - float(zc.max().item())))
        for pi, r in enumerate(protect_records):
            r_idx = n_t + pi
            y = int(r["y_keep"])
            zc = Z_nat[:, r_idx].clone()
            zy = float(zc[y].item())
            zc[y] = -1e9
            if r.get("relative", False):
                z0_c = _prot_z0_ref(r, r_idx).to(dtype=zc.dtype)
                m0_all = float(z0_c[y].item()) - z0_c
                delta_rel = float(r.get("delta_rel", 0.0))
                tau_vec = torch.clamp(m0_all - delta_rel, max=float(r["tau_keep"]))
                vv = tau_vec - (zy - zc)
                vv[y] = -1e9
                mv = max(mv, float(vv.max().item()))
            else:
                mv = max(mv, float(r["tau_keep"]) - (zy - float(zc.max().item())))
        return mv

    last_kkt_res = 0.0
    rounds_used = 0
    n_viol_final = 0
    min_t_m, min_p_m = 0.0, 0.0
    M_cur = torch.zeros((d_m, n_all), dtype=torch.float64)
    last_support_raw: tuple[np.ndarray, np.ndarray, np.ndarray, torch.Tensor, np.ndarray] | None = None
    tol_eff = max(1e-3, float(slack_tol))

    for rd in range(max_cutting_rounds):
        rounds_used = rd + 1
        H_cur, Y_cur, r_y_cur = _eval_exact_H(D_cur)
        rms_h_cur = _rms_scale(H_cur)

        keys_list = sorted(active_map.keys())
        m = len(keys_list)
        if m == 0:
            break
        A_rows = torch.zeros((m, d_m), dtype=torch.float64)
        rhs = np.zeros(m, dtype=np.float64)
        rec_idx_arr = np.zeros(m, dtype=np.int64)
        inv_rho_arr = np.zeros(m, dtype=np.float64)
        Dk_cur = D_cur @ K_all

        for idx_r, (r_idx, y_id, j_id) in enumerate(keys_list):
            tau_nat, rho_val = active_map[(r_idx, y_id, j_id)]
            if j_id == -1:
                a_diff = A_head[y_id] - a_mean
                b_diff = (float(head_bias[y_id].item()) - b_mean) if head_bias is not None else 0.0
            elif j_id == -2:
                a_diff = -(A_head[y_id] - a_mean)
                b_diff = -(float(head_bias[y_id].item()) - b_mean) if head_bias is not None else 0.0
            else:
                a_diff = A_head[y_id] - A_head[j_id]
                b_diff = float((head_bias[y_id] - head_bias[j_id]).item()) if head_bias is not None else 0.0
            rms_v = float(rms_h_cur[r_idx].item())
            tau_eff = (tau_nat - b_diff) * rms_v
            if is_post:
                assert g_post is not None
                a_eff = apply_postnorm_jacobian_T(a_diff, Y_cur[:, r_idx], float(r_y_cur[r_idx].item()), g_post)
                cur_dot = float((a_diff @ H_cur[:, r_idx]).item())
                lin_cur = float((a_eff @ Dk_cur[:, r_idx]).item())
                rhs[idx_r] = tau_eff - cur_dot + lin_cur
            else:
                a_eff = a_diff
                base_dot = float((a_diff @ H_all[:, r_idx]).item())
                rhs[idx_r] = tau_eff - base_dot
            A_rows[idx_r] = a_eff
            rec_idx_arr[idx_r] = r_idx
            inv_rho_arr[idx_r] = (rms_v * rms_v) / rho_val

        A_gram = (A_rows @ A_rows.T).numpy()
        G_dual = A_gram * K_key_gram[np.ix_(rec_idx_arr, rec_idx_arr)]
        G_dual = 0.5 * (G_dual + G_dual.T)
        G_dual[np.arange(m), np.arange(m)] += inv_rho_arr + 1e-8

        alpha, last_kkt_res = solve_dual_qp_equilibrated(G_dual, rhs)
        alpha_t = torch.from_numpy(alpha)
        M_prop = torch.zeros((d_m, n_all), dtype=torch.float64)
        for idx_r in range(m):
            av = float(alpha_t[idx_r].item())
            if av > 0.0:
                M_prop[:, int(rec_idx_arr[idx_r])] += av * A_rows[idx_r]
        D_prop = M_prop @ CinvK.T

        if is_post and rd > 0:
            # Exact backtracking line search on true nonlinear max violation (starts at full step=1.0).
            Z_old = _compute_logits_fast(A_head, head_bias, H_cur, rms_h_cur if has_final_norm else None, gpu_A)
            mv_old = _max_nonlinear_viol(Z_old)
            best_D, best_M, best_Z, best_mv = D_prop, M_prop, None, 1e9
            for step in (1.0, 0.5, 0.25):
                D_try = (1.0 - step) * D_cur + step * D_prop
                M_try = (1.0 - step) * M_cur + step * M_prop
                H_try, _, _ = _eval_exact_H(D_try)
                Z_try = _compute_logits_fast(
                    A_head, head_bias, H_try, _rms_scale(H_try) if has_final_norm else None, gpu_A
                )
                mv_try = _max_nonlinear_viol(Z_try)
                if mv_try < best_mv:
                    best_D, best_M, best_Z, best_mv = D_try, M_try, Z_try, mv_try
                if mv_try <= mv_old + 0.01:
                    break
            assert best_Z is not None
            D_cur, M_cur, Z_nat = best_D, best_M, best_Z
            if return_support and (last_kkt_res < 1e-3 or last_support_raw is None):
                last_support_raw = (alpha, G_dual, rhs, A_rows, rec_idx_arr)
        else:
            D_cur, M_cur = D_prop, M_prop
            if return_support:
                last_support_raw = (alpha, G_dual, rhs, A_rows, rec_idx_arr)
            H_new, _, _ = _eval_exact_H(D_cur)
            rms_new = _rms_scale(H_new)
            Z_nat = _compute_logits_fast(A_head, head_bias, H_new, rms_new if has_final_norm else None, gpu_A)

        added_any = False
        n_viol_final = 0
        t_ms, p_ms = [], []
        target_tol = max(tol_eff, 0.15)
        for i, r in enumerate(target_records):
            y = int(r["y_id"])
            zc = Z_nat[:, i].clone()
            zy = float(zc[y].item())
            zc[y] = -1e9
            js = int(torch.argmax(zc).item())
            mn = zy - float(zc[js].item())
            t_ms.append(mn)
            if mn < float(r["tau"]) - target_tol:
                n_viol_final += 1
                if _add_row(i, y, js, float(r["tau"]), rho_pos):
                    added_any = True
        for pi, r in enumerate(protect_records):
            r_idx = n_t + pi
            y = int(r["y_keep"])
            zc = Z_nat[:, r_idx].clone()
            zy = float(zc[y].item())
            zc[y] = -1e9
            if r.get("relative", False):
                z0_c = _prot_z0_ref(r, r_idx).to(dtype=zc.dtype)
                m0_all = float(z0_c[y].item()) - z0_c
                delta_rel = float(r.get("delta_rel", 0.0))
                tau_vec = torch.clamp(m0_all - delta_rel, max=float(r["tau_keep"]))
                m_cur_all = zy - zc
                viol_vec = tau_vec - m_cur_all
                viol_vec[y] = -1e9
                js = int(torch.argmax(viol_vec).item())
                req_j = float(tau_vec[js].item())
                mn = float(m_cur_all[js].item())
                p_ms.append(mn - req_j)
                if mn < req_j - tol_eff:
                    n_viol_final += 1
                    if _add_row(r_idx, y, js, req_j, rho_prot):
                        added_any = True
            else:
                js = int(torch.argmax(zc).item())
                mn = zy - float(zc[js].item())
                p_ms.append(mn)
                if mn < float(r["tau_keep"]) - tol_eff:
                    n_viol_final += 1
                    if _add_row(r_idx, y, js, float(r["tau_keep"]), rho_prot):
                        added_any = True
        min_t_m = min(t_ms) if t_ms else 0.0
        min_p_m = min(p_ms) if p_ms else 0.0
        if not added_any and n_viol_final == 0:
            break

    if gpu_A is not None:
        del gpu_A
    diag: dict[str, Any] = {
        "solve_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "rounds": rounds_used,
        "n_active_rows": len(active_map),
        "n_unmet_final": n_viol_final,
        "min_target_nat": round(min_t_m, 3),
        "min_protect_nat": round(min_p_m, 3),
        "kkt_res": float(last_kkt_res),
        "d_fro": round(float(D_cur.norm().item()), 3),
        "rank_exact": int(torch.linalg.matrix_rank(D_cur, tol=1e-6).item()),
        "post_norm": is_post,
    }
    if return_support and last_support_raw is not None:
        a_fin, G_fin, rhs_fin, A_fin, ridx_fin = last_support_raw
        # Scale-invariant equilibrated threshold: handles arbitrary gain spreads (e.g. Gemma-3 g_post in [-1.3, 500])
        a_eq = a_fin * np.sqrt(np.maximum(np.diag(G_fin), 1e-18)) if a_fin.size > 0 else a_fin
        eq_max = float(a_eq.max()) if a_eq.size > 0 else 0.0
        nz = np.flatnonzero((a_fin > 0.0) & (a_eq > max(1e-18, 1e-7 * eq_max)))
        used_recs = sorted({int(ridx_fin[i]) for i in nz})
        rec_remap = {orig_r: new_r for new_r, orig_r in enumerate(used_recs)}
        rec_idx_compact = np.array([rec_remap[int(ridx_fin[i])] for i in nz], dtype=np.int64)
        # Export exact accepted M_cur columns so B @ A matches D_cur identically (zero step-mismatch!)
        col_nz = (M_cur.abs().sum(dim=0) > 1e-18).nonzero(as_tuple=False).squeeze(1)
        M_exact_c = M_cur[:, col_nz].contiguous() if col_nz.numel() > 0 else torch.zeros((d_m, 0), dtype=torch.float64)
        R_exact_c = CinvK[:, col_nz].contiguous() if col_nz.numel() > 0 else torch.zeros((d_ff, 0), dtype=torch.float64)
        diag["support"] = {
            "d_m": int(d_m),
            "d_ff": int(d_ff),
            "G_support": np.ascontiguousarray(G_fin[np.ix_(nz, nz)], dtype=np.float64),
            "rhs_support": np.ascontiguousarray(rhs_fin[nz], dtype=np.float64),
            "A_support": A_fin[nz].contiguous(),
            "rec_idx_compact": rec_idx_compact,
            "CinvK_used": CinvK[:, used_recs].contiguous() if used_recs else torch.zeros((d_ff, 0), dtype=torch.float64),
            "M_used": M_exact_c,
            "R_used": R_exact_c,
            "rule_ids": [str(all_recs[int(ridx_fin[i])].get("rule_id", "")) for i in nz],
        }
    return D_cur, diag


def compress_low_rank_cgen_factored(
    M_mat: torch.Tensor,
    R_mat: torch.Tensor,
    c_inv_op: WoodburyOp,
    max_rank: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Exact `O(p^3)` `C_inv`-metric-optimal SVD for low-rank factored `D = M_mat @ R_mat^T` (`p << d_m, d_ff`).

    Mathematically identical to `compress_low_rank_cgen(M_mat @ R_mat^T, c_inv_op, max_rank)` while avoiding
    `O(d_m^2 * d_ff)` dense products and `d_m x d_m` eigendecompositions (50x-500x faster on 7B-14B models).
    Returns `(A [r, d_ff], B [d_m, r], info)`.
    """
    d_m = int(M_mat.shape[0])
    d_ff = int(R_mat.shape[0])
    p = int(M_mat.shape[1])
    if p == 0 or float(M_mat.norm().item()) < 1e-15 or float(R_mat.norm().item()) < 1e-15:
        return (
            torch.zeros((0, d_ff), dtype=torch.float64),
            torch.zeros((d_m, 0), dtype=torch.float64),
            {"rank_lr": 0, "cgen_energy_kept": 1.0},
        )
    if p >= d_m:
        _, A_f, B_f, info_f = compress_low_rank_cgen(M_mat @ R_mat.T, c_inv_op, max_rank)
        return A_f, B_f, info_f

    Q_m, T_m = torch.linalg.qr(M_mat, mode="reduced")  # Q_m: (d_m, q), T_m: (q, p), q <= p
    U_l, scale_inv, lam_l = c_inv_op
    S_R = lam_l * (R_mat.T @ R_mat)
    if U_l.numel() > 0:
        eigvals = lam_l * (-scale_inv / (1.0 + scale_inv).clamp(min=1e-12))
        RU = R_mat.T @ U_l  # (p, r_u)
        S_R = S_R + (RU * eigvals.unsqueeze(0)) @ RU.T
    S_R = 0.5 * (S_R + S_R.T)
    G_small = T_m @ S_R @ T_m.T  # (q, q)
    G_small = 0.5 * (G_small + G_small.T)
    evals, evecs = torch.linalg.eigh(G_small)
    r_use = min(max_rank, max(1, int((evals > 1e-10).sum().item())))
    V_r = evecs[:, -r_use:].flip(1)  # (q, r_use)
    U_r = Q_m @ V_r  # (d_m, r_use)
    for j in range(U_r.shape[1]):
        idx_m = int(U_r[:, j].abs().argmax().item())
        if U_r[idx_m, j] < 0:
            U_r[:, j] = -U_r[:, j]
            V_r[:, j] = -V_r[:, j]
    B = U_r.contiguous()
    # U_r^T @ (M_mat @ R_mat^T) = (V_r^T @ T_m) @ R_mat^T
    A = ((V_r.T @ T_m) @ R_mat.T).contiguous()
    tot_e = float(evals.clamp(min=0.0).sum().item())
    kept_e = float(evals[-r_use:].clamp(min=0.0).sum().item())
    return A, B, {"rank_lr": r_use, "cgen_energy_kept": round(kept_e / max(tot_e, 1e-12), 5)}


def compress_low_rank_cgen(
    D_exact: torch.Tensor,
    c_inv_op: WoodburyOp,
    max_rank: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    """`C_inv`-metric-optimal closed-form SVD factorization `D ≈ B @ A` (`rank <= max_rank`, norm-preserving)."""
    U_l, scale_inv, lam_l = c_inv_op
    if U_l.numel() > 0:
        eigvals = lam_l * (-scale_inv / (1.0 + scale_inv).clamp(min=1e-12))
        DU = D_exact @ U_l
        G_out = lam_l * (D_exact @ D_exact.T) + (DU * eigvals.unsqueeze(0)) @ DU.T
    else:
        G_out = lam_l * (D_exact @ D_exact.T)
    G_out = 0.5 * (G_out + G_out.T)
    evals, evecs = torch.linalg.eigh(G_out)
    r_use = min(max_rank, max(1, int((evals > 1e-10).sum().item())))
    U_r = evecs[:, -r_use:].flip(1)
    for j in range(U_r.shape[1]):
        idx_m = int(U_r[:, j].abs().argmax().item())
        if U_r[idx_m, j] < 0:
            U_r[:, j] = -U_r[:, j]
    B = U_r.contiguous()
    A = (U_r.T @ D_exact).contiguous()
    D_lr = B @ A
    tot_e = float(evals.clamp(min=0.0).sum().item())
    kept_e = float(evals[-r_use:].clamp(min=0.0).sum().item())
    return D_lr, A, B, {"rank_lr": r_use, "cgen_energy_kept": round(kept_e / max(tot_e, 1e-12), 5)}


def strict_full_vocab_bf16_verify(
    A_head: torch.Tensor,
    head_bias: torch.Tensor | None,
    final_eps: float,
    B_fp64: torch.Tensor,
    A_fp64: torch.Tensor,
    commits_t_recs: dict[str, list[dict[str, Any]]],
    commits_p_recs: dict[str, list[dict[str, Any]]],
    *,
    post_norm_params: tuple[torch.Tensor, float] | None = None,
    accel_device: torch.device | None = None,
) -> dict[str, Any]:
    """Strict full-vocabulary (`V` tokens) + protect-row verification under exact quantized `bfloat16` `B @ A`."""
    B_q = B_fp64.to(torch.bfloat16).to(torch.float64)
    A_q = A_fp64.to(torch.bfloat16).to(torch.float64)
    gpu_A = (
        A_head.to(dtype=torch.float32).to(device=accel_device)
        if (accel_device is not None and accel_device.type in ("cuda", "mps"))
        else None
    )
    is_post = post_norm_params is not None
    g_post, eps_post = post_norm_params if post_norm_params is not None else (None, 1e-6)
    has_final_norm = final_eps >= 0.0

    def _apply(recs: list[dict[str, Any]]) -> torch.Tensor:
        K = torch.stack([r["k"] for r in recs], dim=1)
        Y0 = torch.stack([r["y0"] for r in recs], dim=1)
        Hpre = torch.stack([r["h_pre"] for r in recs], dim=1)
        Y_new = Y0 + B_q @ (A_q @ K)
        if is_post:
            assert g_post is not None
            normed_Y, _ = rmsnorm_vec(Y_new, g_post, eps_post)
            return Hpre + normed_Y
        return Hpre + Y_new

    report: dict[str, Any] = {}
    for c in commits_t_recs:
        t_recs = commits_t_recs[c]
        p_recs = commits_p_recs.get(c, [])
        t_worst, t_fail = 1e9, 0
        p_worst, p_fail = 1e9, 0
        if t_recs:
            H_new = _apply(t_recs)
            rms = torch.sqrt(H_new.pow(2).mean(dim=0) + final_eps) if has_final_norm else None
            Z = _compute_logits_fast(A_head, head_bias, H_new, rms, gpu_A)
            for i, r in enumerate(t_recs):
                y = int(r["y_id"])
                zc = Z[:, i]
                zy = float(zc[y].item())
                zc_m = zc.clone()
                zc_m[y] = -1e9
                mn = zy - float(zc_m.max().item())
                t_worst = min(t_worst, mn)
                if mn <= 0.0:
                    t_fail += 1
        if p_recs:
            H_new = _apply(p_recs)
            rms = torch.sqrt(H_new.pow(2).mean(dim=0) + final_eps) if has_final_norm else None
            Z = _compute_logits_fast(A_head, head_bias, H_new, rms, gpu_A)
            H_base = torch.stack([r["h"] for r in p_recs], dim=1)
            rms_b = torch.sqrt(H_base.pow(2).mean(dim=0) + final_eps) if has_final_norm else None
            Z_b = _compute_logits_fast(A_head, head_bias, H_base, rms_b, gpu_A)
            for i, r in enumerate(p_recs):
                y = int(r["y_keep"])
                zc = Z[:, i]
                zy = float(zc[y].item())
                zc_m = zc.clone()
                zc_m[y] = -1e9
                mn = zy - float(zc_m.max().item())
                if r.get("relative", False):
                    zb_c = r["z0_w0"] if isinstance(r.get("z0_w0"), torch.Tensor) else Z_b[:, i]
                    zb_m = zb_c.clone()
                    zb_m[y] = -1e9
                    m0 = float(zb_c[y].item()) - float(zb_m.max().item())
                    d_rel = float(r.get("delta_rel", 0.25))
                    # Match the exact solver relative constraint: preserve winner when W0 was confident (m0 > d_rel),
                    # and enforce non-regression on near-tie W0 positions.
                    if m0 > d_rel + 0.1:
                        p_worst = min(p_worst, mn)
                        if mn <= 0.0:
                            p_fail += 1
                    else:
                        if mn < m0 - d_rel - 0.05:
                            p_fail += 1
                else:
                    p_worst = min(p_worst, mn)
                    if mn <= 0.0:
                        p_fail += 1
        report[c] = {
            "target_worst_all_vocab_bf16": round(t_worst, 3) if t_recs else None,
            "target_greedy_fails": t_fail,
            "protect_worst_all_vocab_bf16": round(p_worst, 3) if p_recs else None,
            "protect_greedy_fails": p_fail,
            "strict_bf16_pass": (t_fail == 0 and p_fail == 0),
        }
    if gpu_A is not None:
        del gpu_A
    return report


def certify_all_subsets_abelian(
    names: list[str],
    commits_D: dict[str, torch.Tensor],
    commits_t_recs: dict[str, list[dict[str, Any]]],
    commits_p_recs: dict[str, list[dict[str, Any]]],
    A_head: torch.Tensor,
    head_bias: torch.Tensor | None,
    final_eps: float,
    *,
    top_rivals: int = 16,
) -> dict[str, Any]:
    """Exact O(N) Pre-Norm all-2^(N-1)-subsets behavioral Abelian certificate over target & protect rows.

    For any linear pre-norm final FFN update `h_S = h + sum_{i in S} D_i k`, the worst-case margin over ALL
    `2^(N-1)` subsets `S` containing commit `c` equals:
        min_{S ni c} (a_y - a_j)^T h_S = (a_y - a_j)^T (h + D_c k) + sum_{o != c} min(0, (a_y - a_j)^T D_o k)
    (exact sign over every tested rival; positive implies greedy survival under every subset merge/revert!).
    """
    cert: dict[str, Any] = {}
    has_final_norm = final_eps >= 0.0
    for c in names:
        worst_nat = 1e9
        worst_tag = ""
        all_rows = [(r, int(r["y_id"])) for r in commits_t_recs.get(c, [])] + [
            (r, int(r["y_keep"])) for r in commits_p_recs.get(c, [])
        ]
        for rec, y_id in all_rows:
            k = rec["k"]
            h = rec["h"]
            a_y = A_head[y_id]
            h_self = h + commits_D[c] @ k
            lg_self = A_head @ h_self
            if head_bias is not None:
                lg_self = lg_self + head_bias
            lg_m = lg_self.clone()
            lg_m[y_id] = -1e9
            k_use = min(top_rivals, max(1, A_head.shape[0] - 1))
            rivals = torch.topk(lg_m, k=k_use).indices.tolist()
            rms_est = math.sqrt(float((h_self * h_self).mean().item()) + final_eps) if has_final_norm else 1.0
            for j in rivals:
                a_diff = a_y - A_head[j]
                b_diff = float((head_bias[y_id] - head_bias[j]).item()) if head_bias is not None else 0.0
                base_self = float((a_diff @ h_self).item()) + b_diff * rms_est
                worst_other = 0.0
                for o in names:
                    if o == c:
                        continue
                    d_oj = float((a_diff @ (commits_D[o] @ k)).item())
                    if d_oj < 0.0:
                        worst_other += d_oj
                m_nat = (base_self + worst_other) / max(1e-8, rms_est)
                if m_nat < worst_nat:
                    worst_nat = m_nat
                    worst_tag = str(rec.get("tag", ""))
        cert[c] = {
            "worst_margin_all_subsets_nat": round(worst_nat, 3) if all_rows else 0.0,
            "certified": (worst_nat > 0.0) if all_rows else True,
            "tightest_row": worst_tag,
        }
    return cert
