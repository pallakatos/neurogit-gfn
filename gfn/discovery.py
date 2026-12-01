"""Batched 1-Pass Scale-Invariant Separability Layer Discovery (`gfn.discovery`).

Computes the exact dimensionless, weight-scale-invariant separability functional `S_inv(l)` across all
Transformer layers `l in {0, ..., num_layers - 1}` directly from calibration activations & gradients:
  `S_inv(l) = (||k_l^perp||_2 / ||k_l||_2)^2 * max(0, cos(f_{l,1}, f_{l,2})) * (||W_l||_F * ||f_l||_2 * ||k_l^perp||_2)`
Under `y_l = W_l k_l` (including Post-FFN RMSNorm where `RMSNorm(c * y_l) == RMSNorm(y_l)`), rescaling
`W_l -> c * W_l` induces `f_l -> (1 / c) * f_l`, leaving `||W_l||_F * ||f_l||_2 * ||k_l^perp||_2` strictly
invariant while measuring exact first-order logit-margin gain per unit relative Frobenius norm `||dW_l||_F / ||W_l||_F`.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch

from gfn.harness import discover_backbone, enable_full_graph_input_grads
from gfn.subspace import safe_matmul


def compute_pair_s_inv_scores(
    num_layers: int,
    k_sup1_by_layer: dict[int, np.ndarray],
    k_sup2_by_layer: dict[int, np.ndarray],
    k_pres_by_layer: dict[int, np.ndarray],
    k_pfx_by_layer: dict[int, np.ndarray],
    f_sup1_by_layer: dict[int, np.ndarray],
    f_sup2_by_layer: dict[int, np.ndarray],
    w0_fro_norms: dict[int, float],
) -> tuple[int, list[dict[str, float]]]:
    """Compute `S_inv(l)` across all `num_layers` layers for a calibration pair."""
    rows: list[dict[str, float]] = []
    for l_idx in range(num_layers):
        ks1 = np.asarray(k_sup1_by_layer[l_idx], dtype=np.float64)
        ks2 = np.asarray(k_sup2_by_layer[l_idx], dtype=np.float64)
        kpr = np.asarray(k_pres_by_layer[l_idx], dtype=np.float64)
        kpfx = np.asarray(k_pfx_by_layer[l_idx], dtype=np.float64)

        U_raw = np.column_stack([
            kpr / (np.linalg.norm(kpr) + 1e-12),
            kpfx / (np.linalg.norm(kpfx) + 1e-12),
        ])
        u, s, _ = np.linalg.svd(U_raw, full_matrices=False)
        U = u[:, s > 1e-5]

        k_mean = 0.5 * (ks1 + ks2)
        k_perp = k_mean - safe_matmul(U, safe_matmul(U.T, k_mean)) if U.size > 0 else k_mean.copy()
        sep_ratio = float(np.linalg.norm(k_perp) / (np.linalg.norm(k_mean) + 1e-12))

        f1 = np.asarray(f_sup1_by_layer[l_idx], dtype=np.float64)
        f2 = np.asarray(f_sup2_by_layer[l_idx], dtype=np.float64)
        f_mean = 0.5 * (f1 + f2)
        f_cos = float(safe_matmul(f1, f2) / (np.linalg.norm(f1) * np.linalg.norm(f2) + 1e-30))
        f_norm = float(np.linalg.norm(f_mean))
        k_perp_norm = float(np.linalg.norm(k_perp))
        w_norm = float(w0_fro_norms[l_idx])

        dimless_margin_gain = w_norm * f_norm * k_perp_norm
        score = (sep_ratio**2) * max(0.0, f_cos) * dimless_margin_gain
        rows.append(
            {
                "layer": int(l_idx),
                "relative_depth": round(l_idx / float(max(1, num_layers - 1)), 4),
                "context_separability_ratio": round(sep_ratio, 4),
                "gradient_coherence_cos": round(f_cos, 4),
                "dimensionless_margin_gain": round(dimless_margin_gain, 6),
                "score": float(score),
            }
        )
    best = max(rows, key=lambda r: r["score"])
    return int(best["layer"]), rows


def select_schedule_from_profiles(
    agg_norm: np.ndarray,
    n_layers: int,
    n_rules: int,
    has_comp_suffix: bool = False,
    min_upper_layers: int = 5,
) -> dict[str, Any]:
    """Select `(l_star, wave_layers, cascade_layers)` from median-normalized `S_inv` profile `agg_norm`
    subject to depth-coverage feasibility (`max_step <= 2` across `sorted({l_star} | waves | cascade)`):
    no two consecutive downstream blocks may both lack a scheduled edit opportunity.
    """
    lo_idx = max(1, n_layers // 3)
    reserve_upper = 7 if n_layers >= 20 else max(5, min_upper_layers)
    hi_idx = max(lo_idx, n_layers - reserve_upper)
    eligible = list(range(lo_idx, hi_idx + 1))
    upper_end = (n_layers - 1) if n_layers >= 20 else n_layers

    def _for_anchor(a: int) -> tuple[list[int], list[int], int]:
        upper_start = max(a + 2, (a + upper_end) // 2) if has_comp_suffix else (a + 1)
        upper_pool = list(range(upper_start, upper_end))
        if has_comp_suffix and len(upper_pool) < 4:
            upper_pool = list(range(a + 2, upper_end))
        if len(upper_pool) < 4:
            upper_pool = list(range(a + 1, upper_end))
        if len(upper_pool) >= 4:
            top4 = sorted(upper_pool, key=lambda l_i: float(agg_norm[l_i]), reverse=True)[:4]
            w_layers = sorted(top4)
        else:
            w_layers = [min(n_layers - 1, a + 1 + j) for j in range(4)]
        all_post = list(range(a + 1, n_layers))
        c_layers = all_post[-6:] if len(all_post) > 6 else all_post
        sched_set = sorted({int(a), *w_layers, *c_layers})
        max_step = max((sched_set[i + 1] - sched_set[i] for i in range(len(sched_set) - 1)), default=0)
        return w_layers, c_layers, int(max_step)

    by_anchor = {a: _for_anchor(a) for a in eligible}
    feasible = [a for a in eligible if by_anchor[a][2] <= 2]
    if not feasible:
        min_step = min(by_anchor[a][2] for a in eligible)
        feasible = [a for a in eligible if by_anchor[a][2] == min_step]

    l_star = int(max(feasible, key=lambda l_i: (float(agg_norm[l_i]), -int(l_i))))
    wave_layers, cascade_layers, max_step_sel = by_anchor[l_star]

    scale_r = max(0.5, float(n_rules) / 20.0)
    q_list = [int(round(24 * scale_r)), int(round(20 * scale_r)), int(round(7 * scale_r))]
    bridge_quota = int(round(25 * scale_r))
    return {
        "l_star": int(l_star),
        "wave_layers": [int(x) for x in wave_layers],
        "cascade_layers": [int(x) for x in cascade_layers],
        "max_scheduled_layer_step": int(max_step_sel),
        "per_cone_wave_quotas": q_list,
        "shared_bridge_quota": int(bridge_quota),
    }


def discover_layer_schedule(
    model: Any,
    layers: list[Any],
    rule_specs: list[dict[str, Any]],
    dev: torch.device,
    max_probe_rules: int = 8,
    min_upper_layers: int = 5,
) -> dict[str, Any]:
    """Discover `l_star`, 4 distinct downstream `wave_layers`, and `cascade_layers` directly from
    a single-sweep multi-rule calibration evaluation of `S_inv(l)` across all layers.

    Every layer `l` is probed simultaneously via forward/backward hooks on up to `max_probe_rules`
    stratified rules (`t0`, `t1`, `e0`, `d0`), normalizing each rule's layer profile by its peak before
    median aggregation so no high-norm outlier rule dominates `l_star`.
    """
    t0 = time.perf_counter()
    backbone = discover_backbone(model)
    dec_stack = backbone.get_decoder_stack(model)
    n_layers = len(layers)
    n_rules = len(rule_specs)
    w0_fro_norms = {
        l_i: float(torch.norm(backbone.get_ffn_proj(layers[l_i]).weight.detach().float()).item())
        for l_i in range(n_layers)
    }

    if n_rules <= max_probe_rules:
        probe_specs = list(rule_specs)
    else:
        idxs = np.linspace(0, n_rules - 1, num=max_probe_rules, dtype=int).tolist()
        probe_specs = [rule_specs[i] for i in idxs]

    def _capture_all_layers_kf(seq_ids: list[int], want_tok: int, opp_tok: int) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
        k_map: dict[int, np.ndarray] = {}
        f_map: dict[int, np.ndarray] = {}
        hooks = []
        for l_i, l_mod in enumerate(layers):
            dp = backbone.get_ffn_proj(l_mod)
            hooks.append(
                dp.register_forward_pre_hook(
                    lambda _m, inp, _li=l_i: k_map.__setitem__(_li, inp[0][0, -1].detach().float().cpu().numpy())
                )
            )

            def _post(_m: Any, _inp: Any, out: Any, _li: int = l_i) -> Any:
                h = out[0] if isinstance(out, tuple) else out
                h.register_hook(
                    lambda grad, _idx=_li: f_map.__setitem__(
                        _idx, grad[0, -1].detach().float().cpu().numpy().astype(np.float64, copy=True)
                    )
                )
                return out

            hooks.append(dp.register_forward_hook(_post))
        try:
            with enable_full_graph_input_grads(model, layers):
                if getattr(dev, "type", "") == "mps" and len(seq_ids) > 160:
                    pad_id_d = int(getattr(getattr(model, "config", None), "pad_token_id", 0) or 0)
                    bl = ((len(seq_ids) + 63) // 64) * 64
                    pn = bl - len(seq_ids)
                    inp_t = torch.tensor([[pad_id_d] * pn + list(seq_ids)], dtype=torch.long, device=dev)
                    att_t = torch.tensor([[0] * pn + [1] * len(seq_ids)], dtype=torch.long, device=dev)
                    pos_t = torch.tensor([[0] * pn + list(range(len(seq_ids)))], dtype=torch.long, device=dev)
                    logits = model(
                        input_ids=inp_t, attention_mask=att_t, position_ids=pos_t, use_cache=False, logits_to_keep=1
                    ).logits[0, -1].float()
                else:
                    inp_t = torch.tensor([seq_ids], dtype=torch.long, device=dev)
                    logits = model(input_ids=inp_t, use_cache=False, logits_to_keep=1).logits[0, -1].float()
                margin = logits[int(want_tok)] - logits[int(opp_tok)]
                margin.backward()
            del logits, margin
            return {k: v.astype(np.float64, copy=True) for k, v in k_map.items()}, f_map
        finally:
            for hk in hooks:
                hk.remove()

    def _capture_all_layers_k(seq_ids: list[int]) -> dict[int, np.ndarray]:
        k_map: dict[int, np.ndarray] = {}
        hooks = [
            backbone.get_ffn_proj(l_mod).register_forward_pre_hook(
                lambda _m, inp, _li=l_i: k_map.__setitem__(_li, inp[0][0, -1].detach().float().cpu().numpy())
            )
            for l_i, l_mod in enumerate(layers)
        ]
        try:
            with torch.no_grad():
                if getattr(dev, "type", "") == "mps" and len(seq_ids) > 160:
                    pad_id_d = int(getattr(getattr(model, "config", None), "pad_token_id", 0) or 0)
                    bl = ((len(seq_ids) + 63) // 64) * 64
                    pn = bl - len(seq_ids)
                    dec_stack(
                        input_ids=torch.tensor([[pad_id_d] * pn + list(seq_ids)], dtype=torch.long, device=dev),
                        attention_mask=torch.tensor([[0] * pn + [1] * len(seq_ids)], dtype=torch.long, device=dev),
                        position_ids=torch.tensor([[0] * pn + list(range(len(seq_ids)))], dtype=torch.long, device=dev),
                        use_cache=False,
                    )
                else:
                    dec_stack(input_ids=torch.tensor([seq_ids], dtype=torch.long, device=dev), use_cache=False)
            return {k: v.astype(np.float64, copy=True) for k, v in k_map.items()}
        finally:
            for hk in hooks:
                hk.remove()

    norm_profiles: list[np.ndarray] = []
    raw_profiles: list[np.ndarray] = []
    for rs in probe_specs:
        t_tok0 = int(rs.get("t0_tok", rs["t_tok"]))
        opp_tok0 = int(rs.get("t0_opp_tok", rs.get("e0_tok", rs["e_tok"])))
        t_tok1 = int(rs.get("t1_tok", rs["t_tok"]))
        opp_tok1 = int(rs.get("t1_opp_tok", rs.get("e1_tok", rs["e_tok"])))
        k1, f1 = _capture_all_layers_kf(rs["t0_full"][: rs["t0_lcp"]], t_tok0, opp_tok0)
        k2, f2 = _capture_all_layers_kf(rs["t1_full"][: rs["t1_lcp"]], t_tok1, opp_tok1)
        is_comp_slot = rs.get("slot_role", "standalone") in ("composable_prefix", "composable_suffix")
        pres_seq = rs["e0_full"][: rs["e0_lcp"]] if rs.get("has_exception_cone", True) else rs["pres_guard_prefix"]
        if not rs.get("has_exception_cone", True):
            pfx_seq = rs["neut_guard_prefix"]
        elif is_comp_slot:
            pfx_seq = rs["pres_guard_prefix"]
        else:
            pfx_seq = rs["d0_full"][: rs["d0_lcp"]]
        ke = _capture_all_layers_k(pres_seq)
        kd = _capture_all_layers_k(pfx_seq)
        _, rows = compute_pair_s_inv_scores(n_layers, k1, k2, ke, kd, f1, f2, w0_fro_norms)
        vec = np.array([r["score"] for r in rows], dtype=np.float64)
        if rs.get("dual_on_off") and "on_t0_full" in rs and "on_t1_full" in rs:
            kon1, fon1 = _capture_all_layers_kf(
                rs["on_t0_full"][: rs["on_t0_lcp"]], int(rs["on_t0_tok"]), int(rs["on_t0_opp_tok"])
            )
            kon2, fon2 = _capture_all_layers_kf(
                rs["on_t1_full"][: rs["on_t1_lcp"]], int(rs["on_t1_tok"]), int(rs["on_t1_opp_tok"])
            )
            on_pres = rs["on_e0_full"][: rs["on_e0_lcp"]] if (rs.get("has_exception_cone", True) and "on_e0_full" in rs) else pres_seq
            on_pfx = (
                rs["on_d0_full"][: rs["on_d0_lcp"]]
                if (rs.get("has_exception_cone", True) and not is_comp_slot and "on_d0_full" in rs)
                else pfx_seq
            )
            ke_on = _capture_all_layers_k(on_pres)
            kd_on = _capture_all_layers_k(on_pfx)
            _, rows_on = compute_pair_s_inv_scores(n_layers, kon1, kon2, ke_on, kd_on, fon1, fon2, w0_fro_norms)
            vec_on = np.array([r["score"] for r in rows_on], dtype=np.float64)
            p0 = float(np.max(vec))
            p1 = float(np.max(vec_on))
            v0_n = vec / p0 if p0 > 0.0 else vec
            v1_n = vec_on / p1 if p1 > 0.0 else vec_on
            vec = 0.5 * (v0_n + v1_n)
        raw_profiles.append(vec)
        peak = float(np.max(vec))
        norm_profiles.append(vec / peak if peak > 0.0 else vec)

    if getattr(dev, "type", str(dev)) == "mps":
        torch.mps.empty_cache()

    agg_norm = np.median(np.vstack(norm_profiles), axis=0)
    has_comp_suffix = any(r.get("slot_role") == "composable_suffix" for r in rule_specs)
    sel = select_schedule_from_profiles(
        agg_norm=agg_norm,
        n_layers=n_layers,
        n_rules=n_rules,
        has_comp_suffix=has_comp_suffix,
        min_upper_layers=min_upper_layers,
    )
    l_star = int(sel["l_star"])
    wave_layers = sel["wave_layers"]
    cascade_layers = sel["cascade_layers"]
    q_list = sel["per_cone_wave_quotas"]
    bridge_quota = int(sel["shared_bridge_quota"])

    return {
        "selection_mode": "batched_1pass_s_inv",
        "n_layers": int(n_layers),
        "n_rules": int(n_rules),
        "probe_rules_used": len(probe_specs),
        "l_star": int(l_star),
        "l_star_depth_fraction": round(float(l_star) / float(max(1, n_layers)), 4),
        "wave_layers": [int(x) for x in wave_layers],
        "per_cone_wave_quotas": q_list,
        "shared_bridge_quota": int(bridge_quota),
        "cascade_layers": [int(x) for x in cascade_layers],
        "max_scheduled_layer_step": int(sel["max_scheduled_layer_step"]),
        "discovery_ms": round(1000.0 * (time.perf_counter() - t0), 2),
        "layer_profile_median_norm": [round(float(x), 5) for x in agg_norm.tolist()],
    }
