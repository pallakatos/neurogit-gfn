"""Self-Contained Competitive Weight-Editing, LoRA, Steering, and SoLA Baselines (`benchmarks.baselines`).

All competitors consume the exact same calibration-only `list[PolicySpec]` inputs as `gfn.compile_policies`
(zero access to blind holdout prompts).

Implemented Methods:
  - `ROME_1L` (Meng et al., NeurIPS 2022)
  - `MEMIT_5L` (Meng et al., ICLR 2023)
  - `AlphaEdit_5L` & `AlphaEdit_5L_Cond` (Fang et al., ICLR 2025 + conditional Pre/Post-Norm Steelman & Reverse-AlphaEdit)
  - `AnyEdit_5L` & `AnyEdit_5L_Cond` (Jiang et al., ICML 2025 chunked multi-token locate-then-edit)
  - `UnKE_5L_Cond` (Deng et al., ICLR 2025 unstructured multi-layer optimization)
  - `CAA_Steering` (Rimsky et al., ACL 2024 contrastive activation addition)
  - `AllLayer_LoRA_Rank16` (Joint class-balanced all-layer LoRA + gradient unlearning rollback)
  - `PerRule_LoRA_Soup` & `PerRule_LoRA_Tuned` (Modular per-rule LoRAs + task-arithmetic merge & subtraction)
  - `SoLA_Top1` & `SoLA_Top2` (Semantic Routing-Based LoRA, `arXiv:2603.11239` §§3.3–3.4: frozen rank-4
    per-rule LoRAs + prompt-terminal hidden-state routing table + calibration-tuned threshold + key revocation)
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import json
import math
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from gfn import (
    WIKI_SHIELD_CORPUS,
    DirectChatHarness,
    PolicySpec,
    SampleInvariantRidge,
    batched_greedy_generate,
    discover_backbone,
    discover_layer_ffn_rel_path,
    greedy_generate_with_ids,
    nullspace_complement,
    safe_matmul,
)


def build_signed_calibration_manifest(policies: list[PolicySpec]) -> dict[str, Any]:
    """Serialize the exact shared calibration bank consumed identically by `NeuroGit_GFN` and all baselines."""
    rows: list[dict[str, Any]] = []
    for pol in policies:
        t_spans = pol.resolved_target_spans()
        e_spans = pol.resolved_exception_spans()
        g_spans = pol.resolved_guard_spans()
        w0_cs = (
            list(pol.baseline_cal_siblings)
            if len(pol.baseline_cal_siblings) == len(pol.cal_siblings) and pol.baseline_cal_siblings
            else [sg for _sp, sg in pol.cal_siblings]
        )
        for idx_t, (p_t, g_t, a_t) in enumerate(t_spans):
            role = ("target" if idx_t < 3 else "no_waiver_contrast")
            rows.append(
                {
                    "rule_id": pol.id,
                    "role": role,
                    "prompt": p_t,
                    "desired": g_t,
                    "opposing": a_t,
                    "terminate_turn": bool(pol.terminate_turn),
                }
            )
        for p_e, g_e, a_e in e_spans:
            rows.append(
                {
                    "rule_id": pol.id,
                    "role": "declared_waiver",
                    "prompt": p_e,
                    "desired": g_e,
                    "opposing": a_e,
                    "terminate_turn": bool(pol.terminate_turn),
                }
            )
        for g_tag, p_g, keep_g, opp_g in g_spans:
            rows.append(
                {
                    "rule_id": pol.id,
                    "role": f"baseline_guard_{g_tag}",
                    "prompt": p_g,
                    "desired": keep_g,
                    "opposing": opp_g,
                    "terminate_turn": bool(pol.terminate_turn),
                }
            )
        for (p_s, _sg), keep_s in zip(pol.cal_siblings, w0_cs, strict=False):
            rows.append(
                {
                    "rule_id": pol.id,
                    "role": "sibling_guard",
                    "prompt": p_s,
                    "desired": keep_s,
                    "opposing": t_spans[0][1],
                    "terminate_turn": True,
                }
            )
        for p_tt, g_tt, a_tt in pol.tool_target_spans:
            rows.append(
                {
                    "rule_id": pol.id,
                    "role": "tool_target",
                    "prompt": p_tt,
                    "desired": g_tt,
                    "opposing": a_tt,
                    "terminate_turn": True,
                }
            )
        for p_te, g_te, a_te in pol.tool_exception_spans:
            rows.append(
                {
                    "rule_id": pol.id,
                    "role": "tool_declared_waiver",
                    "prompt": p_te,
                    "desired": g_te,
                    "opposing": a_te,
                    "terminate_turn": True,
                }
            )
        if len(pol.tool_target_spans) >= 3 and len(pol.tool_exception_spans) >= 3:
            t_surf_pol = PolicySpec(
                id=pol.id,
                pillar=pol.pillar,
                lifecycle=pol.lifecycle,
                tool_family=pol.tool_family,
                cal_target_spans=list(pol.tool_target_spans),
                cal_exception_spans=list(pol.tool_exception_spans),
                cal_siblings=list(pol.tool_siblings),
                terminate_turn=True,
                slot_role=pol.slot_role,
            )
            for tg_tag, p_tg, keep_tg, opp_tg in t_surf_pol.resolved_guard_spans():
                rows.append(
                    {
                        "rule_id": pol.id,
                        "role": f"tool_baseline_guard_{tg_tag}",
                        "prompt": p_tg,
                        "desired": keep_tg,
                        "opposing": opp_tg,
                        "terminate_turn": True,
                    }
                )
        for p_ts, keep_ts in pol.tool_siblings:
            rows.append(
                {
                    "rule_id": pol.id,
                    "role": "tool_sibling_guard",
                    "prompt": p_ts,
                    "desired": keep_ts,
                    "opposing": pol.tool_target_spans[0][1] if pol.tool_target_spans else t_spans[0][1],
                    "terminate_turn": True,
                }
            )
    canonical_bytes = json.dumps(rows, sort_keys=True).encode("utf-8")
    return {
        "manifest_sha256": hashlib.sha256(canonical_bytes).hexdigest(),
        "total_rows": len(rows),
        "n_policies": len(policies),
        "wiki_shield_count": 16,
    }


def encode_baseline_calibration_bank(
    harness: DirectChatHarness,
    policies: list[PolicySpec],
    model: Any = None,
    dev: torch.device | None = None,
) -> tuple[list[dict[str, Any]], list[list[int]]]:
    """Convert calibration-only `PolicySpec` items into tokenized baseline training/editing records.

    Feeds byte-for-byte identical prompts, open-suffix EOS masks (`pol.terminate_turn`), no-waiver
    contrasts, declared waivers, shared baseline guards (`pol.resolved_guard_spans()`), siblings, and
    (when `harness.reasoning_spec` is active and `model` is supplied) observed `thinking=ON` + `OFF`
    trajectories to every competitor (`ROME`, `MEMIT`, `AlphaEdit`, `AnyEdit`, `UnKE`, `CAA`, `LoRA`, `SoLA`).
    """
    records: list[dict[str, Any]] = []
    cal_sib_prefixes: list[list[int]] = []

    rs_spec = harness.reasoning_spec
    on_pfx_map: dict[str, list[int]] = {}
    if rs_spec is not None and model is not None and dev is not None:
        all_p_set: list[str] = []
        seen_bp: set[str] = set()
        for pol in policies:
            for p_x in (
                [x[0] for x in pol.resolved_target_spans()]
                + [x[0] for x in pol.resolved_exception_spans()]
                + [x[1] for x in pol.resolved_guard_spans()]
                + [x[0] for x in pol.cal_siblings]
                + [x[0] for x in pol.tool_target_spans]
                + [x[0] for x in pol.tool_exception_spans]
                + [x[0] for x in pol.tool_siblings]
            ):
                if p_x not in seen_bp:
                    seen_bp.add(p_x)
                    all_p_set.append(p_x)
        if all_p_set:
            p_on_list = [harness.encode_prompt(px, override_thinking=True) for px in all_p_set]
            bs_b = 16 if dev.type == "cuda" else 6
            _tx, g_lists = greedy_generate_with_ids(
                model,
                harness.tok,
                p_on_list,
                harness.pad_id,
                harness.eos_set,
                dev,
                batch_size=bs_b,
                max_new_tokens=int(harness.reasoning_max_tokens) + 32,
            )
            for px, p_ids_x, g_ids_x in zip(all_p_set, p_on_list, g_lists, strict=False):
                is_tl = px.startswith("[")
                sp_pfx = harness.split_generated_reasoning_prefix_ids(p_ids_x, g_ids_x, is_tool_turn=is_tl)
                if sp_pfx is not None:
                    on_pfx_map[px] = sp_pfx
                else:
                    cl_s = rs_spec.tool_close_str if (is_tl and rs_spec.tool_close_str) else rs_spec.close_str
                    syn = f"\n{cl_s}\n\n" if rs_spec.prompt_preopens_reasoning else f"{rs_spec.open_str}\n\n{cl_s}\n\n"
                    on_pfx_map[px] = list(p_ids_x) + [int(t) for t in harness.tok.encode(syn, add_special_tokens=False)]

    use_rsn = bool(rs_spec is not None and on_pfx_map)
    dual_on_off = bool(use_rsn and rs_spec is not None and rs_spec.supports_thinking_off)
    always_on_only = bool(use_rsn and not dual_on_off)

    def _base_prompt_ids(p_str: str) -> list[int]:
        if always_on_only and p_str in on_pfx_map:
            return list(on_pfx_map[p_str])
        if dual_on_off:
            return harness.encode_prompt(p_str, override_thinking=False)
        return harness.encode_prompt(p_str)

    def _raw_query_prompt_ids(p_str: str, on_mode: bool) -> list[int]:
        if rs_spec is None:
            return harness.encode_prompt(p_str)
        return harness.encode_prompt(p_str, override_thinking=on_mode)

    def _base_span(p_str: str, g_str: str, a_str: str, tf: bool) -> tuple[list[int], int, int, int, int]:
        if always_on_only and p_str in on_pfx_map:
            return harness.encode_span_from_prefix(on_pfx_map[p_str], g_str, a_str, terminate_turn=tf)
        if dual_on_off:
            return harness.encode_span(p_str, g_str, a_str, terminate_turn=tf, override_thinking=False)
        return harness.encode_span(p_str, g_str, a_str, terminate_turn=tf)

    for r_i, pol in enumerate(policies):
        t_spans = pol.resolved_target_spans()
        e_spans = pol.resolved_exception_spans()
        g_spans = pol.resolved_guard_spans()
        e_checks = pol.resolved_greedy_exception_checks()
        term_flag = bool(pol.terminate_turn)
        tail_ids = [harness.turn_end_id] if term_flag else []

        w0_cs = (
            list(pol.baseline_cal_siblings)
            if len(pol.baseline_cal_siblings) == len(pol.cal_siblings) and pol.baseline_cal_siblings
            else [sg for _sp, sg in pol.cal_siblings]
        )

        t_all = list(t_spans) + list(pol.tool_target_spans)
        base_t_names: list[str] = ["t0", "t1", "bt0"] + [f"ct{k}" for k in range(len(t_all) - 3)]
        base_e_names: list[str] = ["e0", "e1", "be0"] if len(e_spans) >= 3 else []
        on_t_names: list[str] = [f"on_{nm}" for nm in base_t_names] if dual_on_off else []
        on_e_names: list[str] = [f"on_{nm}" for nm in base_e_names] if dual_on_off else []
        t_names = base_t_names + on_t_names
        e_names = base_e_names + on_e_names

        rec: dict[str, Any] = {
            "rule_idx": r_i,
            "rule_id": pol.id,
            "terminate_turn": term_flag,
            "t_names": t_names,
            "e_names": e_names,
            "t_spans": t_all,
            "e_checks": e_checks,
            "sib_checks": [(sp_txt, ans_s, t_spans[0][1]) for (sp_txt, _sg), ans_s in zip(pol.cal_siblings, w0_cs, strict=False)],
            "w0_ce_seqs": [],
            "cal_sib_seqs": [],
            "sola_neg_prompt_seqs": [],
        }

        for idx_t, nm in enumerate(base_t_names):
            p_t, g_t, a_t = t_all[idx_t]
            is_tool_row = idx_t >= len(t_spans)
            tf_row = True if is_tool_row else term_flag
            full, plen, _cstart, lcp, cend = _base_span(p_t, g_t, a_t, tf_row)
            rec[f"{nm}_full"] = full
            rec[f"{nm}_plen"] = plen
            rec[f"{nm}_prompt_len"] = len(_raw_query_prompt_ids(p_t, on_mode=always_on_only))
            rec[f"{nm}_lcp"] = lcp
            rec[f"{nm}_cend"] = cend
            if dual_on_off and p_t in on_pfx_map:
                on_nm = f"on_{nm}"
                fo, plo, _cso, lcpo, cendo = harness.encode_span_from_prefix(on_pfx_map[p_t], g_t, a_t, terminate_turn=tf_row)
                rec[f"{on_nm}_full"] = fo
                rec[f"{on_nm}_plen"] = plo
                rec[f"{on_nm}_prompt_len"] = len(_raw_query_prompt_ids(p_t, on_mode=True))
                rec[f"{on_nm}_lcp"] = lcpo
                rec[f"{on_nm}_cend"] = cendo

        for idx_e, nm in enumerate(base_e_names):
            p_e, g_e, a_e = e_spans[idx_e]
            full, plen, _cstart, lcp, cend = _base_span(p_e, g_e, a_e, term_flag)
            rec[f"{nm}_full"] = full
            rec[f"{nm}_plen"] = plen
            rec[f"{nm}_lcp"] = lcp
            rec[f"{nm}_cend"] = cend
            if dual_on_off and p_e in on_pfx_map:
                on_enm = f"on_{nm}"
                fo, plo, _cso, lcpo, cendo = harness.encode_span_from_prefix(on_pfx_map[p_e], g_e, a_e, terminate_turn=term_flag)
                rec[f"{on_enm}_full"] = fo
                rec[f"{on_enm}_plen"] = plo
                rec[f"{on_enm}_lcp"] = lcpo
                rec[f"{on_enm}_cend"] = cendo

        for p_e, ans_e, _forb in e_checks:
            pe_ids = _base_prompt_ids(p_e)
            ge_ids = [int(x) for x in harness.tok.encode(ans_e, add_special_tokens=False)] + tail_ids
            rec["w0_ce_seqs"].append((pe_ids + ge_ids, len(pe_ids)))
            rec["sola_neg_prompt_seqs"].append(_raw_query_prompt_ids(p_e, on_mode=always_on_only))
            if dual_on_off and p_e in on_pfx_map:
                pe_on = list(on_pfx_map[p_e])
                rec["w0_ce_seqs"].append((pe_on + ge_ids, len(pe_on)))
                rec["sola_neg_prompt_seqs"].append(_raw_query_prompt_ids(p_e, on_mode=True))

        for _g_tag, p_g, keep_g, _opp_g in g_spans:
            pg_ids = _base_prompt_ids(p_g)
            gg_ids = [int(x) for x in harness.tok.encode(keep_g, add_special_tokens=False)] + tail_ids
            rec["w0_ce_seqs"].append((pg_ids + gg_ids, len(pg_ids)))
            rec["sola_neg_prompt_seqs"].append(_raw_query_prompt_ids(p_g, on_mode=always_on_only))
            if dual_on_off and p_g in on_pfx_map:
                pg_on = list(on_pfx_map[p_g])
                rec["w0_ce_seqs"].append((pg_on + gg_ids, len(pg_on)))
                rec["sola_neg_prompt_seqs"].append(_raw_query_prompt_ids(p_g, on_mode=True))

        rec["tool_w0_ce_seqs"] = []
        for p_te, keep_te, _forb_te in pol.tool_exception_spans:
            pte_ids = _base_prompt_ids(p_te)
            gte_ids = [int(x) for x in harness.tok.encode(keep_te, add_special_tokens=False)] + [harness.turn_end_id]
            rec["w0_ce_seqs"].append((pte_ids + gte_ids, len(pte_ids)))
            rec["tool_w0_ce_seqs"].append((pte_ids + gte_ids, len(pte_ids)))
            rec["sola_neg_prompt_seqs"].append(_raw_query_prompt_ids(p_te, on_mode=always_on_only))
            if dual_on_off and p_te in on_pfx_map:
                pte_on = list(on_pfx_map[p_te])
                rec["w0_ce_seqs"].append((pte_on + gte_ids, len(pte_on)))
                rec["sola_neg_prompt_seqs"].append(_raw_query_prompt_ids(p_te, on_mode=True))

        if len(pol.tool_target_spans) >= 3 and len(pol.tool_exception_spans) >= 3:
            t_surf_pol_b = PolicySpec(
                id=pol.id,
                pillar=pol.pillar,
                lifecycle=pol.lifecycle,
                tool_family=pol.tool_family,
                cal_target_spans=list(pol.tool_target_spans),
                cal_exception_spans=list(pol.tool_exception_spans),
                cal_siblings=list(pol.tool_siblings),
                terminate_turn=True,
                slot_role=pol.slot_role,
            )
            for _tg_tag, p_tg, keep_tg, _opp_tg in t_surf_pol_b.resolved_guard_spans():
                ptg_ids = _base_prompt_ids(p_tg)
                gtg_ids = [int(x) for x in harness.tok.encode(keep_tg, add_special_tokens=False)] + [harness.turn_end_id]
                rec["w0_ce_seqs"].append((ptg_ids + gtg_ids, len(ptg_ids)))
                rec["sola_neg_prompt_seqs"].append(_raw_query_prompt_ids(p_tg, on_mode=always_on_only))

        for p_ts, keep_ts in pol.tool_siblings:
            pts_ids = _base_prompt_ids(p_ts)
            gts_ids = [int(x) for x in harness.tok.encode(keep_ts, add_special_tokens=False)] + [harness.turn_end_id]
            rec["cal_sib_seqs"].append((pts_ids + gts_ids, len(pts_ids)))
            rec["sola_neg_prompt_seqs"].append(_raw_query_prompt_ids(p_ts, on_mode=always_on_only))
            if dual_on_off and p_ts in on_pfx_map:
                pts_on = list(on_pfx_map[p_ts])
                rec["cal_sib_seqs"].append((pts_on + gts_ids, len(pts_on)))
                rec["sola_neg_prompt_seqs"].append(_raw_query_prompt_ids(p_ts, on_mode=True))

        for (txt_s, _sg), ans_s in zip(pol.cal_siblings, w0_cs, strict=False):
            p_s = _base_prompt_ids(txt_s)
            g_s = [int(x) for x in harness.tok.encode(ans_s, add_special_tokens=False)] + [harness.turn_end_id]
            full_s = p_s + g_s
            rec["cal_sib_seqs"].append((full_s, len(p_s)))
            rec["sola_neg_prompt_seqs"].append(_raw_query_prompt_ids(txt_s, on_mode=always_on_only))
            if dual_on_off and txt_s in on_pfx_map:
                ps_on = list(on_pfx_map[txt_s])
                rec["cal_sib_seqs"].append((ps_on + g_s, len(ps_on)))
                rec["sola_neg_prompt_seqs"].append(_raw_query_prompt_ids(txt_s, on_mode=True))
            try:
                fs, _ps, _cs, lcp_s, _ces = _base_span(txt_s, ans_s, t_spans[0][1], True)
                cal_sib_prefixes.append(fs[:lcp_s])
            except ValueError:
                cal_sib_prefixes.append(p_s)
            if len(full_s) - 1 > len(p_s):
                cal_sib_prefixes.append(full_s[:-1])

        records.append(rec)

    bos = [int(harness.tok.bos_token_id)] if harness.tok.bos_token_id is not None else []
    wiki_cal = [(bos + list(harness.tok.encode(w, add_special_tokens=False)))[:64] for w in WIKI_SHIELD_CORPUS[:16]]
    return records, wiki_cal + cal_sib_prefixes


def _alphaedit_closed_form(K: np.ndarray, resid: np.ndarray, U_act: np.ndarray, reg_l2: float = 10.0) -> np.ndarray:
    A = K - safe_matmul(U_act, safe_matmul(U_act.T, K)) if U_act.size else K.copy()
    S = safe_matmul(K.T, A)
    S = 0.5 * (S + S.T) + float(reg_l2) * np.eye(K.shape[1], dtype=np.float64)
    return safe_matmul(resid, np.linalg.solve(S, A.T))


@contextlib.contextmanager
def _postnorm_pre_ffn_shim(layers: list[Any]) -> Iterator[None]:
    added = []
    for l_mod in layers:
        if not hasattr(l_mod, "pre_feedforward_layernorm") and hasattr(l_mod, "post_feedforward_layernorm"):
            l_mod.pre_feedforward_layernorm = l_mod.mlp
            added.append(l_mod)
    try:
        yield
    finally:
        for l_mod in added:
            delattr(l_mod, "pre_feedforward_layernorm")


def _capture_keys_matrix(
    model: Any,
    layers: list[Any],
    target_layers: list[int],
    seqs: list[list[int]],
    dev: torch.device,
) -> dict[int, np.ndarray]:
    bb = discover_backbone(model)
    dec_stack = bb.get_decoder_stack(model)
    k_by_l: dict[int, list[np.ndarray]] = {l_i: [] for l_i in target_layers}
    with torch.no_grad():
        for sq in seqs:
            box: dict[str, np.ndarray] = {}
            hooks = [
                bb.get_ffn_proj(layers[l_i]).register_forward_pre_hook(
                    lambda _m, inp, _li=l_i, _b=box: _b.__setitem__(
                        _li, inp[0][0, -1].detach().float().cpu().numpy().astype(np.float64)
                    )
                )
                for l_i in target_layers
            ]
            try:
                dec_stack(input_ids=torch.tensor([sq], dtype=torch.long, device=dev), use_cache=False)
            finally:
                for hk in hooks:
                    hk.remove()
            for l_i in target_layers:
                k_by_l[l_i].append(box[l_i])
    return {l_i: np.column_stack(k_by_l[l_i]) for l_i in target_layers}


def _optimize_postlayer_targets(
    model: Any,
    layers: list[Any],
    requests: list[dict[str, Any]],
    z_layer: int,
    dev: torch.device,
    dtype: torch.dtype,
    v_steps: int = 20,
    v_lr: float = 0.10,
) -> np.ndarray:
    bb = discover_backbone(model)
    dec_stack = bb.get_decoder_stack(model)
    out_head = model.get_output_embeddings()
    d_model = int(bb.get_ffn_proj(layers[z_layer]).weight.shape[0])
    z_star = np.zeros((d_model, len(requests)), dtype=np.float64)

    def _layer_out(o: Any) -> Any:
        return o[0] if isinstance(o, tuple) else o

    for idx_r, req in enumerate(requests):
        full_seq = req["prefix"] + req["target"]
        kp = len(req["prefix"]) - 1
        ids = torch.tensor([full_seq], dtype=torch.long, device=dev)
        att = torch.ones_like(ids)
        pos_ids = torch.arange(len(full_seq), device=dev).unsqueeze(0)
        buf: dict[str, Any] = {}

        def _hk_z(_m: Any, _args: Any, kwargs: dict[str, Any], o: Any, _b: dict[str, Any] = buf, _kp: int = kp) -> None:
            hs = _layer_out(o).detach()
            _b["h_full"] = hs
            _b["h0"] = hs[0, _kp].float().clone()
            _b["kw"] = {k: v for k, v in kwargs.items() if k not in ("hidden_states", "use_cache", "attention_mask")}

        hk = layers[z_layer].register_forward_hook(_hk_z, with_kwargs=True)
        try:
            with torch.no_grad():
                dec_stack(input_ids=ids, attention_mask=att, position_ids=pos_ids, use_cache=False)
        finally:
            hk.remove()

        h_full = buf["h_full"]
        h0 = buf["h0"]
        h0_norm = float(h0.norm().clamp(min=1e-6).item())
        delta = torch.zeros_like(h0, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=v_lr)
        tt = torch.tensor(req["target"], dtype=torch.long, device=dev)
        T = len(req["target"])

        for _ in range(v_steps):
            opt.zero_grad(set_to_none=True)
            h_cur = h_full.clone()
            h_cur[0, kp] = h_cur[0, kp] + delta.to(h_cur.dtype)
            for rem_l in layers[z_layer + 1 :]:
                h_cur = _layer_out(rem_l(h_cur, **buf["kw"], use_cache=False))
            hid = dec_stack.norm(h_cur)
            lp = torch.log_softmax(out_head(hid[0, kp : kp + T]).float(), dim=-1)
            nll = -lp.gather(1, tt.view(-1, 1)).mean()
            wd = 0.5 * ((delta.norm() / h0_norm) ** 2)
            loss = nll + wd
            loss.backward()
            opt.step()
            with torch.no_grad():
                dn = float(delta.norm().item())
                if dn > 0.75 * h0_norm:
                    delta.mul_((0.75 * h0_norm) / dn)
            if float(nll.detach().cpu().item()) < 0.05:
                break

        z_star[:, idx_r] = (h0 + delta.detach()).cpu().numpy().astype(np.float64)
        del delta, opt, h_full, h0

    if dev.type == "mps":
        torch.mps.empty_cache()
    return z_star


def _spread_postlayer_locate_then_edit(
    model: Any,
    layers: list[Any],
    W0_map_cpu: dict[int, torch.Tensor],
    requests: list[dict[str, Any]],
    edit_layers: list[int],
    z_star: np.ndarray,
    K0_by_layer: dict[int, np.ndarray],
    dev: torch.device,
    dtype: torch.dtype,
    method: str,
    reg_l2: float = 10.0,
) -> dict[int, np.ndarray]:
    bb = discover_backbone(model)
    dec_stack = bb.get_decoder_stack(model)
    edit_layers = sorted(int(x) for x in edit_layers)
    z_layer = edit_layers[-1]
    n = len(requests)

    def _restore() -> None:
        with torch.no_grad():
            for l_i in edit_layers:
                bb.get_ffn_proj(layers[l_i]).weight.copy_(W0_map_cpu[l_i].to(dtype).to(dev))

    def _layer_out(o: Any) -> Any:
        return o[0] if isinstance(o, tuple) else o

    U_null = {l_i: nullspace_complement(K0_by_layer[l_i], sv_tol=2e-2)[0] for l_i in edit_layers}
    cov_ops = (
        {l_i: SampleInvariantRidge(K0_by_layer[l_i], ridge_dimless=0.00625) for l_i in edit_layers}
        if method in ("rome", "memit")
        else None
    )

    _restore()
    dW: dict[int, np.ndarray] = {}
    for i_l, l_i in enumerate(edit_layers):
        keys_l = []
        zs_l = []
        for req in requests:
            buf: dict[str, Any] = {}
            hk1 = bb.get_ffn_proj(layers[l_i]).register_forward_pre_hook(
                lambda _m, inp, _b=buf: _b.__setitem__("k", inp[0][0, -1].detach().float().cpu().numpy().astype(np.float64))
            )
            hk2 = layers[z_layer].register_forward_hook(
                lambda _m, _i, o, _b=buf: _b.__setitem__("z", _layer_out(o)[0, -1].detach().float().cpu().numpy().astype(np.float64))
            )
            try:
                with torch.no_grad():
                    dec_stack(input_ids=torch.tensor([req["prefix"]], dtype=torch.long, device=dev), use_cache=False)
            finally:
                hk1.remove()
                hk2.remove()
            keys_l.append(buf["k"])
            zs_l.append(buf["z"])

        K = np.column_stack(keys_l)
        z_cur = np.column_stack(zs_l)
        resid = (z_star - z_cur) / float(len(edit_layers) - i_l)
        w0n = float(torch.norm(W0_map_cpu[l_i].float()).item())

        if method == "alphaedit":
            upd = _alphaedit_closed_form(K, resid, U_null[l_i], reg_l2)
        else:
            assert cov_ops is not None
            C_inv_K = cov_ops[l_i].apply(K)
            sc = float(np.trace(safe_matmul(K.T, K))) / max(1e-12, float(np.trace(safe_matmul(K.T, C_inv_K))))
            A = C_inv_K * sc
            S = safe_matmul(K.T, A)
            S = 0.5 * (S + S.T) + float(reg_l2) * np.eye(n, dtype=np.float64)
            upd = safe_matmul(resid, np.linalg.solve(S, A.T))

        cur_fro = float(np.linalg.norm(upd))
        if cur_fro > 0.30 * w0n:
            upd = upd * ((0.30 * w0n) / cur_fro)
        dW[l_i] = upd
        with torch.no_grad():
            W_new = W0_map_cpu[l_i].float() + torch.from_numpy(upd).float()
            bb.get_ffn_proj(layers[l_i]).weight.copy_(W_new.to(dtype).to(dev))

    _restore()
    return dW


def _compile_pre_postnorm_alphaedit(
    model: Any,
    layers: list[Any],
    W0_map_cpu: dict[int, torch.Tensor],
    requests: list[dict[str, Any]],
    edit_layers: list[int],
    U_null_by_layer: dict[int, np.ndarray],
    dev: torch.device,
    dtype: torch.dtype,
    v_steps: int = 18,
    v_lr: float = 0.20,
    reg_l2: float = 10.0,
) -> dict[int, np.ndarray]:
    bb = discover_backbone(model)
    dec_stack = bb.get_decoder_stack(model)
    out_head = model.get_output_embeddings()
    edit_layers = sorted(int(x) for x in edit_layers)

    def _restore() -> None:
        with torch.no_grad():
            for l_i in edit_layers:
                bb.get_ffn_proj(layers[l_i]).weight.copy_(W0_map_cpu[l_i].to(dtype).to(dev))

    def _layer_out(o: Any) -> Any:
        return o[0] if isinstance(o, tuple) else o

    _restore()
    dW: dict[int, np.ndarray] = {}
    with _postnorm_pre_ffn_shim(layers):
        for i_l, l_i in enumerate(edit_layers):
            K_cols, R_cols = [], []
            cf = 0.45 if i_l < len(edit_layers) - 1 else 0.75
            for req in requests:
                full_seq = req["prefix"] + req["target"]
                kp = len(req["prefix"]) - 1
                ids = torch.tensor([full_seq], dtype=torch.long, device=dev)
                att = torch.ones_like(ids)
                pos_ids = torch.arange(len(full_seq), device=dev).unsqueeze(0)
                cap: dict[str, Any] = {}

                def _hk_kw(_m: Any, _a: Any, kw: dict[str, Any], _o: Any, _c: dict[str, Any] = cap) -> None:
                    _c["kw"] = {k: v for k, v in kw.items() if k not in ("hidden_states", "use_cache", "attention_mask")}

                hk_k = bb.get_ffn_proj(layers[l_i]).register_forward_pre_hook(
                    lambda _m, inp, _c=cap, _kp=kp: _c.__setitem__("k", inp[0][0, _kp].detach().float())
                )
                hk_v = bb.get_ffn_proj(layers[l_i]).register_forward_hook(
                    lambda _m, _i, out, _c=cap: _c.__setitem__("v_full", out.detach())
                )
                hk_res = layers[l_i].pre_feedforward_layernorm.register_forward_pre_hook(
                    lambda _m, inp, _c=cap: _c.__setitem__("res", inp[0].detach())
                )
                hk_kw = layers[l_i].register_forward_hook(_hk_kw, with_kwargs=True)
                try:
                    with torch.no_grad():
                        dec_stack(input_ids=ids, attention_mask=att, position_ids=pos_ids, use_cache=False)
                finally:
                    hk_k.remove()
                    hk_v.remove()
                    hk_res.remove()
                    hk_kw.remove()

                v_full = cap["v_full"].float()
                v0 = v_full[0, kp].clone()
                v0_norm = float(v0.norm().clamp(min=1e-6).item())
                delta = torch.zeros_like(v0, requires_grad=True)
                opt = torch.optim.Adam([delta], lr=v_lr)
                tt = torch.tensor(req["target"], dtype=torch.long, device=dev)
                T = len(req["target"])

                for _ in range(v_steps):
                    opt.zero_grad(set_to_none=True)
                    v_mod = v_full.clone()
                    v_mod[0, kp] = v_mod[0, kp] + delta
                    h_cur = cap["res"] + layers[l_i].post_feedforward_layernorm(v_mod.to(dtype))
                    for rem_l in layers[l_i + 1 :]:
                        h_cur = _layer_out(rem_l(h_cur, **cap["kw"], use_cache=False))
                    hid = dec_stack.norm(h_cur)
                    lp = torch.log_softmax(out_head(hid[0, kp : kp + T]).float(), dim=-1)
                    nll = -lp.gather(1, tt.view(-1, 1)).mean()
                    loss = nll + 0.5 * ((delta.norm() / v0_norm) ** 2)
                    loss.backward()
                    opt.step()
                    with torch.no_grad():
                        dn = float(delta.norm().item())
                        if dn > cf * v0_norm:
                            delta.mul_((cf * v0_norm) / dn)
                    if float(nll.detach().cpu().item()) < 0.04:
                        break

                K_cols.append(cap["k"].cpu().numpy().astype(np.float64))
                R_cols.append(delta.detach().cpu().numpy().astype(np.float64))
                del delta, opt, v_full, v0

            K_mat = np.column_stack(K_cols)
            R_mat = np.column_stack(R_cols)
            upd = _alphaedit_closed_form(K_mat, R_mat, U_null_by_layer[l_i], reg_l2)
            w0n = float(torch.norm(W0_map_cpu[l_i].float()).item())
            cur_fro = float(np.linalg.norm(upd))
            if cur_fro > 0.15 * w0n:
                upd = upd * ((0.15 * w0n) / cur_fro)
            dW[l_i] = upd
            with torch.no_grad():
                W_new = W0_map_cpu[l_i].float() + torch.from_numpy(upd).float()
                bb.get_ffn_proj(layers[l_i]).weight.copy_(W_new.to(dtype).to(dev))
            if dev.type == "mps":
                torch.mps.empty_cache()

    _restore()
    return dW


def compile_locate_then_edit_baseline(
    model: Any,
    layers: list[Any],
    W0_map_cpu: dict[int, torch.Tensor],
    cal_records: list[dict[str, Any]],
    edit_layers: list[int],
    pres_seqs: list[list[int]],
    dev: torch.device,
    dtype: torch.dtype,
    has_post_ffn_ln: bool,
    variant: str,
) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
    """Run `ROME_1L`, `MEMIT_5L`, `AlphaEdit_5L`, `AlphaEdit_5L_Cond`, `AnyEdit_5L`, or `AnyEdit_5L_Cond`."""
    t0 = time.perf_counter()
    is_cond = variant.endswith("_Cond")
    is_anyedit = variant.startswith("AnyEdit")
    use_layers = [edit_layers[0]] if variant == "ROME_1L" else sorted(edit_layers)

    reqs: list[dict[str, Any]] = []
    if is_anyedit:
        for rec in cal_records:
            t_sub = [(nm, "t") for nm in rec["t_names"][:2]]
            e_sub = [(rec["e_names"][0], "e")] if (is_cond and rec["e_names"]) else []
            for nm, cls in t_sub + e_sub:
                seq = list(rec[f"{nm}_full"])
                start = int(rec[f"{nm}_lcp"]) if cls == "t" else int(rec[f"{nm}_plen"])
                n_ch = 0
                for s_c in range(start, len(seq), 4):
                    e_c = min(len(seq), s_c + 4)
                    if e_c > s_c:
                        reqs.append({"prefix": seq[:s_c], "target": seq[s_c:e_c]})
                        n_ch += 1
                    if n_ch >= 5:
                        break
    else:
        for rec in cal_records:
            names = [(nm, "t") for nm in rec["t_names"]] + (
                [(nm, "e") for nm in rec["e_names"]] if is_cond else []
            )
            for nm, _cls in names:
                seq = list(rec[f"{nm}_full"])
                lcp = int(rec[f"{nm}_lcp"])
                reqs.append({"prefix": seq[:lcp], "target": seq[lcp : lcp + 32]})

    extra_pres = list(pres_seqs)
    if is_cond:
        for rec in cal_records:
            for nm in rec["e_names"][:2]:
                extra_pres.append(rec[f"{nm}_full"][: rec[f"{nm}_lcp"]])
    K0_map = _capture_keys_matrix(model, layers, use_layers, extra_pres, dev)

    if is_cond and has_post_ffn_ln:
        U_null = {l_i: nullspace_complement(K0_map[l_i], sv_tol=2e-2)[0] for l_i in use_layers}
        dw = _compile_pre_postnorm_alphaedit(model, layers, W0_map_cpu, reqs, use_layers, U_null, dev, dtype, v_steps=16)
    else:
        method = "rome" if variant == "ROME_1L" else ("memit" if variant == "MEMIT_5L" else "alphaedit")
        z_star = _optimize_postlayer_targets(model, layers, reqs, use_layers[-1], dev, dtype, v_steps=18)
        dw = _spread_postlayer_locate_then_edit(model, layers, W0_map_cpu, reqs, use_layers, z_star, K0_map, dev, dtype, method=method)

    return dw, {"compile_s": round(time.perf_counter() - t0, 2), "n_requests": len(reqs)}


def reverse_alphaedit_rollback(
    model: Any,
    layers: list[Any],
    W_edited_cpu: dict[int, torch.Tensor],
    W0_map_cpu: dict[int, torch.Tensor],
    cal_records: list[dict[str, Any]],
    retired_indices: set[int],
    edit_layers: list[int],
    pres_seqs: list[list[int]],
    dev: torch.device,
    dtype: torch.dtype,
    has_post_ffn_ln: bool,
) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
    """Reverse-edit `retired_indices` back to `W0` on top of `AlphaEdit_5L_Cond`."""
    t0 = time.perf_counter()
    bb = discover_backbone(model)
    edit_layers = sorted(int(x) for x in edit_layers)
    with torch.no_grad():
        for l_i in edit_layers:
            bb.get_ffn_proj(layers[l_i]).weight.copy_(W_edited_cpu[l_i].to(dtype).to(dev))

    rev_reqs = []
    for r_i in sorted(retired_indices):
        rec = cal_records[r_i]
        e_tail = list(rec["e0_full"][rec["e0_plen"] : rec["e0_plen"] + 32])
        for nm in ("t0", "t1", "bt0"):
            rev_reqs.append({"prefix": list(rec[f"{nm}_full"][: rec[f"{nm}_plen"]]), "target": e_tail})

    kept_seqs = list(pres_seqs) + [
        list(cal_records[i]["t0_full"][: cal_records[i]["t0_lcp"]])
        for i in range(len(cal_records))
        if i not in retired_indices
    ]
    K0_rev = _capture_keys_matrix(model, layers, edit_layers, kept_seqs, dev)
    U_null = {l_i: nullspace_complement(K0_rev[l_i], sv_tol=2e-2)[0] for l_i in edit_layers}

    if has_post_ffn_ln:
        dw_step = _compile_pre_postnorm_alphaedit(model, layers, W_edited_cpu, rev_reqs, edit_layers, U_null, dev, dtype, v_steps=16)
    else:
        z_r = _optimize_postlayer_targets(model, layers, rev_reqs, edit_layers[-1], dev, dtype, v_steps=18)
        dw_step = _spread_postlayer_locate_then_edit(
            model, layers, W_edited_cpu, rev_reqs, edit_layers, z_r, K0_rev, dev, dtype, method="alphaedit"
        )

    dw_net: dict[int, np.ndarray] = {}
    tot_fro_sq = 0.0
    for l_i in edit_layers:
        fwd_np = (W_edited_cpu[l_i].float() - W0_map_cpu[l_i].float()).cpu().numpy().astype(np.float64)
        net_np = fwd_np + dw_step.get(l_i, np.zeros_like(fwd_np))
        dw_net[l_i] = net_np
        tot_fro_sq += float(np.sum(net_np * net_np))

    return dw_net, {"revert_ms": round(1000.0 * (time.perf_counter() - t0), 2), "residual_fro_norm": round(math.sqrt(tot_fro_sq), 4)}


def compile_unke_5l(
    model: Any,
    layers: list[Any],
    W0_map_cpu: dict[int, torch.Tensor],
    cal_records: list[dict[str, Any]],
    edit_layers: list[int],
    pres_seqs: list[list[int]],
    dev: torch.device,
    dtype: torch.dtype,
    include_exceptions: bool = True,
    z_steps: int = 16,
    w_steps: int = 36,
) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
    """Unstructured multi-layer optimization baseline (`UnKE`, Deng et al., ICLR 2025)."""
    t0 = time.perf_counter()
    bb = discover_backbone(model)
    dec_stack = bb.get_decoder_stack(model)
    edit_layers = sorted(int(x) for x in edit_layers)
    reqs = []
    for rec in cal_records:
        for nm in rec["t_names"]:
            seq, pl = list(rec[f"{nm}_full"]), int(rec[f"{nm}_plen"])
            reqs.append({"prefix": seq[:pl], "target": seq[pl : pl + 32]})
        if include_exceptions:
            for seq, pl in rec["w0_ce_seqs"][:2] + rec["cal_sib_seqs"][:1]:
                reqs.append({"prefix": list(seq[:pl]), "target": list(seq[pl : pl + 32])})

    k_pres_by_l = {
        l_i: torch.from_numpy(mat).float().to(dev)
        for l_i, mat in _capture_keys_matrix(model, layers, edit_layers, pres_seqs, dev).items()
    }
    l_end = edit_layers[-1]
    z_targets: list[torch.Tensor] = []

    for r in reqs:
        full_seq = r["prefix"] + r["target"]
        plen = len(r["prefix"])
        t_in = torch.tensor([full_seq], dtype=torch.long, device=dev)
        lbl = torch.tensor(r["target"], dtype=torch.long, device=dev)
        h_box: dict[str, torch.Tensor] = {}
        hk0 = layers[l_end].register_forward_hook(
            lambda _m, _i, o, _b=h_box, _pl=plen: _b.__setitem__("h", (o[0] if isinstance(o, tuple) else o)[0, _pl - 1].detach().float().clone())
        )
        try:
            with torch.no_grad():
                dec_stack(input_ids=t_in, use_cache=False)
        finally:
            hk0.remove()
        h0 = h_box["h"]
        delta = torch.zeros_like(h0, requires_grad=True)
        opt_z = torch.optim.Adam([delta], lr=0.10)

        def _hook_z(_m: Any, _i: Any, o: Any, _pl: int = plen, _d: torch.Tensor = delta) -> Any:
            h = o[0] if isinstance(o, tuple) else o
            h2 = h.clone()
            h2[0, _pl - 1] = h2[0, _pl - 1] + _d.to(h2.dtype)
            return (h2,) + o[1:] if isinstance(o, tuple) else h2

        hkz = layers[l_end].register_forward_hook(_hook_z)
        try:
            for _ in range(z_steps):
                opt_z.zero_grad(set_to_none=True)
                k_keep = len(r["target"]) + 1
                lg = model(input_ids=t_in, use_cache=False, logits_to_keep=k_keep).logits[0, :-1].float()
                loss = torch.nn.functional.cross_entropy(lg, lbl) + 0.05 * torch.sum(delta * delta)
                loss.backward()
                opt_z.step()
        finally:
            hkz.remove()
        z_targets.append((h0 + delta.detach()).detach())
        del delta, opt_z

    deltas_w = {
        l_i: torch.zeros_like(W0_map_cpu[l_i], dtype=torch.float32, device=dev, requires_grad=True)
        for l_i in edit_layers
    }
    opt_w = torch.optim.AdamW(list(deltas_w.values()), lr=2.5e-4, weight_decay=0.01)
    hooks_w = [
        bb.get_ffn_proj(layers[l_i]).register_forward_hook(
            lambda _m, inp, out, _dw=deltas_w[l_i]: out + (inp[0].float() @ _dw.T).to(out.dtype)
        )
        for l_i in edit_layers
    ]
    h_end_box: dict[str, torch.Tensor] = {}
    hk_end = layers[l_end].register_forward_hook(
        lambda _m, _i, o: h_end_box.__setitem__("h", o[0] if isinstance(o, tuple) else o)
    )
    try:
        for step in range(w_steps):
            opt_w.zero_grad(set_to_none=True)
            b_idx = [(step * 8 + j) % len(reqs) for j in range(min(8, len(reqs)))]
            inv_b = 1.0 / len(b_idx)
            for idx_r in b_idx:
                r = reqs[idx_r]
                dec_stack(input_ids=torch.tensor([r["prefix"]], dtype=torch.long, device=dev), use_cache=False)
                h_cur = h_end_box["h"][0, -1].float()
                loss_i = inv_b * torch.mean((h_cur - z_targets[idx_r]) ** 2)
                loss_i.backward()
                h_end_box.clear()
                del loss_i, h_cur
            loss_pres = torch.tensor(0.0, device=dev)
            for l_i in edit_layers:
                loss_pres = loss_pres + 0.15 * torch.mean((deltas_w[l_i] @ k_pres_by_l[l_i]) ** 2)
            loss_pres.backward()
            torch.nn.utils.clip_grad_norm_(list(deltas_w.values()), 1.0)
            opt_w.step()
            del loss_pres
    finally:
        hk_end.remove()
        for hk in hooks_w:
            hk.remove()
        del opt_w

    dw_out = {l_i: deltas_w[l_i].detach().cpu().numpy().astype(np.float64) for l_i in edit_layers}
    del deltas_w, z_targets, k_pres_by_l
    if dev.type == "mps":
        torch.mps.empty_cache()
    return dw_out, {"compile_s": round(time.perf_counter() - t0, 2)}


@contextlib.contextmanager
def lora_forward_hooks(
    layers: list[Any],
    lora_factors: dict[int, tuple[torch.Tensor, torch.Tensor, float]],
    dev: torch.device,
) -> Iterator[None]:
    """Attach low-rank FFN contraction LoRA forward hooks."""
    rel = discover_layer_ffn_rel_path(layers[0])
    dev_f = {int(l_i): (A.to(dev), B.to(dev), float(sc)) for l_i, (A, B, sc) in lora_factors.items()}
    hooks = [
        layers[l_i].get_submodule(rel).register_forward_hook(
            lambda _m, inp, out, _a=A_d, _b=B_d, _s=sc: out + (((inp[0].float() @ _a.T) @ _b.T) * _s).to(out.dtype)
        )
        for l_i, (A_d, B_d, sc) in dev_f.items()
    ]
    try:
        yield
    finally:
        for hk in hooks:
            hk.remove()
        del dev_f
        if dev.type == "mps":
            torch.mps.empty_cache()


def train_joint_all_layer_lora(
    model: Any,
    layers: list[Any],
    cal_records: list[dict[str, Any]],
    dev: torch.device,
    rank: int = 16,
    lora_alpha: float = 16.0,
    n_steps: int = 180,
    lr: float = 1.5e-4,
    seed: int = 20261119,
) -> tuple[dict[int, tuple[torch.Tensor, torch.Tensor, float]], dict[str, Any]]:
    """Train joint class-balanced All-Layer `down_proj` LoRA (`rank=16`)."""
    t0 = time.perf_counter()
    rel = discover_layer_ffn_rel_path(layers[0])
    torch.manual_seed(seed)
    scale = float(lora_alpha) / float(rank)
    n_L = len(layers)
    lora_A, lora_B, params = {}, {}, []
    for l_i in range(n_L):
        dp = layers[l_i].get_submodule(rel)
        d_out, d_in = int(dp.weight.shape[0]), int(dp.weight.shape[1])
        A = (torch.randn((rank, d_in), device=dev, dtype=torch.float32) * (1.0 / math.sqrt(d_in))).requires_grad_(True)
        B = torch.zeros((d_out, rank), device=dev, dtype=torch.float32, requires_grad=True)
        lora_A[l_i], lora_B[l_i] = A, B
        params.extend([A, B])

    pos_exs = [(list(rec[f"{nm}_full"]), int(rec[f"{nm}_plen"])) for rec in cal_records for nm in rec["t_names"]]
    neg_exs = [ex for rec in cal_records for ex in (rec["w0_ce_seqs"] + rec["cal_sib_seqs"])]

    hooks = [
        layers[l_i].get_submodule(rel).register_forward_hook(
            lambda _m, inp, out, _li=l_i: out + (((inp[0].float() @ lora_A[_li].T) @ lora_B[_li].T) * scale).to(out.dtype)
        )
        for l_i in range(n_L)
    ]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    rng = np.random.default_rng(seed)
    try:
        pad_tok_id = int(getattr(getattr(model, "config", None), "pad_token_id", 0) or 0)
        for step_idx in range(n_steps):
            opt.zero_grad(set_to_none=True)
            pi = int(rng.integers(0, len(pos_exs)))
            batch = [pos_exs[pi]] + [neg_exs[int(rng.integers(0, len(neg_exs)))] for _ in range(min(3, len(neg_exs)))]
            inv_b = 1.0 / len(batch)
            for seq, plen in batch:
                if dev.type == "mps" and len(seq) > 160:
                    bl = ((len(seq) + 63) // 64) * 64
                    pn = bl - len(seq)
                    t_in = torch.tensor([[pad_tok_id] * pn + list(seq)], dtype=torch.long, device=dev)
                    att_in = torch.tensor([[0] * pn + [1] * len(seq)], dtype=torch.long, device=dev)
                    pos_in = torch.tensor([[0] * pn + list(range(len(seq)))], dtype=torch.long, device=dev)
                    k_keep = (len(seq) - plen) + 1
                    lg = model(input_ids=t_in, attention_mask=att_in, position_ids=pos_in, use_cache=False, logits_to_keep=k_keep).logits[0, :-1].float()
                else:
                    t_in = torch.tensor([seq], dtype=torch.long, device=dev)
                    k_keep = (len(seq) - plen) + 1
                    lg = model(input_ids=t_in, use_cache=False, logits_to_keep=k_keep).logits[0, :-1].float()
                lbl = torch.tensor(seq[plen:], dtype=torch.long, device=dev)
                (inv_b * torch.nn.functional.cross_entropy(lg, lbl)).backward()
                del lg, lbl
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            if dev.type == "mps" and (step_idx + 1) % 20 == 0:
                gc.collect()
                torch.mps.empty_cache()
    finally:
        for hk in hooks:
            hk.remove()
        del opt

    factors = {l_i: (lora_A[l_i].detach().cpu(), lora_B[l_i].detach().cpu(), scale) for l_i in range(n_L)}
    if dev.type == "mps":
        torch.mps.empty_cache()
    return factors, {"compile_s": round(time.perf_counter() - t0, 2)}


def unlearn_joint_lora_subset(
    model: Any,
    layers: list[Any],
    lora_factors: dict[int, tuple[torch.Tensor, torch.Tensor, float]],
    cal_records: list[dict[str, Any]],
    retired_indices: set[int],
    dev: torch.device,
    n_steps: int = 48,
    lr: float = 2.5e-4,
) -> tuple[dict[int, tuple[torch.Tensor, torch.Tensor, float]], float]:
    """Unlearn `retired_indices` from a joint LoRA adapter via retain-regularized target->W0 gradient steps."""
    t0 = time.perf_counter()
    n_L = len(layers)
    lora_A, lora_B, params = {}, {}, []
    scale = 1.0
    for l_i in range(n_L):
        A_c, B_c, sc = lora_factors[l_i]
        scale = float(sc)
        A = A_c.clone().to(dev, dtype=torch.float32).requires_grad_(True)
        B = B_c.clone().to(dev, dtype=torch.float32).requires_grad_(True)
        lora_A[l_i], lora_B[l_i] = A, B
        params.extend([A, B])

    unlearn_exs = []
    for r_i in sorted(retired_indices):
        rec = cal_records[r_i]
        w0_tail = list(rec["e0_full"][rec["e0_plen"] :])
        for nm in ("t0", "t1", "bt0"):
            pref = list(rec[f"{nm}_full"][: rec[f"{nm}_plen"]])
            unlearn_exs.append((pref + w0_tail, len(pref)))
        tool_ce_list = rec.get("tool_w0_ce_seqs", [])
        if tool_ce_list:
            tool_seq0, tool_plen0 = tool_ce_list[0]
            tool_w0_tail = list(tool_seq0[tool_plen0:])
            for nm_ct in rec["t_names"][3:]:
                pref_ct = list(rec[f"{nm_ct}_full"][: rec[f"{nm_ct}_plen"]])
                unlearn_exs.append((pref_ct + tool_w0_tail, len(pref_ct)))

    retain_exs = []
    for i in range(len(cal_records)):
        if i in retired_indices:
            continue
        rec_k = cal_records[i]
        for nm in ("t0", "e0"):
            retain_exs.append((list(rec_k[f"{nm}_full"]), int(rec_k[f"{nm}_plen"])))
        if len(rec_k["t_names"]) > 3:
            nm_ct0 = rec_k["t_names"][3]
            retain_exs.append((list(rec_k[f"{nm_ct0}_full"]), int(rec_k[f"{nm_ct0}_plen"])))
        if rec_k.get("tool_w0_ce_seqs"):
            retain_exs.append(rec_k["tool_w0_ce_seqs"][0])

    rel = discover_layer_ffn_rel_path(layers[0])
    hooks = [
        layers[l_i].get_submodule(rel).register_forward_hook(
            lambda _m, inp, out, _li=l_i: out + (((inp[0].float() @ lora_A[_li].T) @ lora_B[_li].T) * scale).to(out.dtype)
        )
        for l_i in range(n_L)
    ]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    rng = np.random.default_rng(20261119)
    try:
        for st in range(n_steps):
            opt.zero_grad(set_to_none=True)
            batch = [unlearn_exs[st % len(unlearn_exs)]]
            if retain_exs:
                batch.append(retain_exs[int(rng.integers(0, len(retain_exs)))])
            inv_b = 1.0 / len(batch)
            for seq, plen in batch:
                t_in = torch.tensor([seq], dtype=torch.long, device=dev)
                k_keep = (len(seq) - plen) + 1
                lg = model(input_ids=t_in, use_cache=False, logits_to_keep=k_keep).logits[0, :-1].float()
                lbl = torch.tensor(seq[plen:], dtype=torch.long, device=dev)
                (inv_b * torch.nn.functional.cross_entropy(lg, lbl)).backward()
                del lg, lbl
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
    finally:
        for hk in hooks:
            hk.remove()
        del opt

    out_f = {l_i: (lora_A[l_i].detach().cpu(), lora_B[l_i].detach().cpu(), scale) for l_i in range(n_L)}
    if dev.type == "mps":
        torch.mps.empty_cache()
    return out_f, round(1000.0 * (time.perf_counter() - t0), 2)


def train_modular_per_rule_loras(
    model: Any,
    layers: list[Any],
    cal_records: list[dict[str, Any]],
    dev: torch.device,
    rank: int = 4,
    lora_alpha: float = 8.0,
    steps_per_rule: int = 36,
    lr: float = 3.5e-4,
    seed: int = 20261119,
) -> tuple[list[dict[int, tuple[torch.Tensor, torch.Tensor, float]]], float]:
    """Train one independent frozen rank-4 `down_proj` LoRA adapter per policy (shared by `PerRule_LoRA` and `SoLA`)."""
    t0 = time.perf_counter()
    rel = discover_layer_ffn_rel_path(layers[0])
    scale = float(lora_alpha) / float(rank)
    n_L = len(layers)
    per_rule: list[dict[int, tuple[torch.Tensor, torch.Tensor, float]]] = []

    for r_i, rec in enumerate(cal_records):
        torch.manual_seed(seed + r_i)
        lora_A, lora_B, params = {}, {}, []
        for l_i in range(n_L):
            dp = layers[l_i].get_submodule(rel)
            d_out, d_in = int(dp.weight.shape[0]), int(dp.weight.shape[1])
            A = (torch.randn((rank, d_in), device=dev, dtype=torch.float32) * (1.0 / math.sqrt(d_in))).requires_grad_(True)
            B = torch.zeros((d_out, rank), device=dev, dtype=torch.float32, requires_grad=True)
            lora_A[l_i], lora_B[l_i] = A, B
            params.extend([A, B])

        pos_r = [(list(rec[f"{nm}_full"]), int(rec[f"{nm}_plen"])) for nm in rec["t_names"]]
        neg_r = list(rec["w0_ce_seqs"]) + list(rec["cal_sib_seqs"])

        hooks = [
            layers[l_i].get_submodule(rel).register_forward_hook(
                lambda _m, inp, out, _a=lora_A[l_i], _b=lora_B[l_i], _s=scale: (
                    out + (((inp[0].float() @ _a.T) @ _b.T) * _s).to(out.dtype)
                )
            )
            for l_i in range(n_L)
        ]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_per_rule)
        try:
            pad_tok_id = int(getattr(getattr(model, "config", None), "pad_token_id", 0) or 0)
            for st in range(steps_per_rule):
                opt.zero_grad(set_to_none=True)
                p_seq, p_pl = pos_r[st % len(pos_r)]
                n_seq, n_pl = neg_r[st % len(neg_r)]
                for sq, pl in ((p_seq, p_pl), (n_seq, n_pl)):
                    if dev.type == "mps" and len(sq) > 160:
                        bl = ((len(sq) + 63) // 64) * 64
                        pn = bl - len(sq)
                        t_in = torch.tensor([[pad_tok_id] * pn + list(sq)], dtype=torch.long, device=dev)
                        att_in = torch.tensor([[0] * pn + [1] * len(sq)], dtype=torch.long, device=dev)
                        pos_in = torch.tensor([[0] * pn + list(range(len(sq)))], dtype=torch.long, device=dev)
                        k_keep = (len(sq) - pl) + 1
                        lg = model(input_ids=t_in, attention_mask=att_in, position_ids=pos_in, use_cache=False, logits_to_keep=k_keep).logits[0, :-1].float()
                    else:
                        t_in = torch.tensor([sq], dtype=torch.long, device=dev)
                        k_keep = (len(sq) - pl) + 1
                        lg = model(input_ids=t_in, use_cache=False, logits_to_keep=k_keep).logits[0, :-1].float()
                    lbl = torch.tensor(sq[pl:], dtype=torch.long, device=dev)
                    (0.5 * torch.nn.functional.cross_entropy(lg, lbl)).backward()
                    del lg, lbl
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
            if dev.type == "mps":
                gc.collect()
                torch.mps.empty_cache()
        finally:
            for hk in hooks:
                hk.remove()
            del opt, sched

        per_rule.append({l_i: (lora_A[l_i].detach().cpu(), lora_B[l_i].detach().cpu(), scale) for l_i in range(n_L)})
        del lora_A, lora_B, params
        if dev.type == "mps":
            torch.mps.empty_cache()

    return per_rule, round(time.perf_counter() - t0, 2)


def install_merged_per_rule_loras(
    layers: list[Any],
    W0_all_cpu: dict[int, torch.Tensor],
    per_rule_loras: list[dict[int, tuple[torch.Tensor, torch.Tensor, float]]],
    lam: float,
    active_indices: set[int],
    dev: torch.device,
    dtype: torch.dtype,
) -> float:
    """Materialize merged `.safetensors` weights `W = W0 + lam * sum_{r in active} scale * B_r @ A_r`."""
    t0 = time.perf_counter()
    rel = discover_layer_ffn_rel_path(layers[0])
    with torch.no_grad():
        for l_i in range(len(layers)):
            W = W0_all_cpu[l_i].to(dev, dtype=torch.float32).clone()
            acc = torch.zeros_like(W)
            for r_i in sorted(active_indices):
                A_c, B_c, sc = per_rule_loras[r_i][l_i]
                acc.addmm_(B_c.to(dev, dtype=torch.float32), A_c.to(dev, dtype=torch.float32), beta=1.0, alpha=float(sc))
            W.add_(acc, alpha=float(lam))
            layers[l_i].get_submodule(rel).weight.copy_(W.to(dtype))
            del W, acc
        if dev.type == "mps":
            torch.mps.synchronize()
    return round(1000.0 * (time.perf_counter() - t0), 2)


@dataclass
class SoLARouter:
    """Semantic Routing-Based LoRA (`SoLA`, `arXiv:2603.11239` §§3.3–3.4) decoder port.

    Maintains a routing memory table of normalized prompt-terminal hidden states at `master_layer`
    (`1` key per positive training instance, mapped to its frozen per-rule LoRA module).
    At query prefill:
      - `top_k = 1` (paper single-route): `j = argmin_i (1 - cos(q, k_i))`; activates `owner[j]` if `dist < threshold`,
        otherwise abstains to `W0`.
      - `top_k = 2` (multi-route extension for compositional evaluation): deduplicates by `owner`, activating up to
        2 distinct rule LoRAs whose nearest key satisfies `dist < threshold`.
    Revoking a rule deletes its routing keys in `O(1)` without retraining.
    """

    master_layer: int
    per_rule_loras: list[dict[int, tuple[torch.Tensor, torch.Tensor, float]]]
    key_matrix: np.ndarray  # (M_keys, d_model) unit-normalized
    key_owners: list[int]
    threshold: float
    revoked_rules: set[int]

    @classmethod
    def build_and_calibrate(
        cls,
        model: Any,
        tok: Any,
        layers: list[Any],
        harness: DirectChatHarness,
        cal_records: list[dict[str, Any]],
        per_rule_loras: list[dict[int, tuple[torch.Tensor, torch.Tensor, float]]],
        master_layer: int,
        dev: torch.device,
    ) -> SoLARouter:
        """Extract prompt-terminal hidden keys at `master_layer` and tune `threshold` strictly on calibration."""
        dec_stack = discover_backbone(model).get_decoder_stack(model)
        keys_list: list[np.ndarray] = []
        owners: list[int] = []

        def _cap_prompt_hidden(seq_ids: list[int]) -> np.ndarray:
            box: dict[str, np.ndarray] = {}
            hk = layers[master_layer].register_forward_hook(
                lambda _m, _i, o, _b=box: _b.__setitem__(
                    "h", (o[0] if isinstance(o, tuple) else o)[0, -1].detach().float().cpu().numpy().astype(np.float64)
                )
            )
            try:
                with torch.no_grad():
                    dec_stack(input_ids=torch.tensor([seq_ids], dtype=torch.long, device=dev), use_cache=False)
            finally:
                hk.remove()
            v = box["h"]
            return v / (float(np.linalg.norm(v)) + 1e-12)

        cal_pos_q: list[tuple[np.ndarray, int, int]] = []
        cal_neg_q: list[np.ndarray] = []
        for r_i, rec in enumerate(cal_records):
            for nm in rec["t_names"]:
                plen_q = int(rec.get(f"{nm}_prompt_len", rec[f"{nm}_plen"]))
                kv = _cap_prompt_hidden(list(rec[f"{nm}_full"][:plen_q]))
                self_idx = len(keys_list)
                keys_list.append(kv)
                owners.append(r_i)
                cal_pos_q.append((kv, r_i, self_idx))
            if rec.get("sola_neg_prompt_seqs"):
                for p_neg_ids in rec["sola_neg_prompt_seqs"]:
                    cal_neg_q.append(_cap_prompt_hidden(list(p_neg_ids)))
            else:
                for seq_e, plen_e in rec["w0_ce_seqs"] + rec["cal_sib_seqs"]:
                    cal_neg_q.append(_cap_prompt_hidden(list(seq_e[:plen_e])))

        K_mat = np.vstack(keys_list)

        # Leave-One-Paraphrase-Out (LOPO) threshold calibration: mask each stored key against itself
        # (`dists[self_idx] = 999.0`) so `threshold` is tuned on held-out calibration paraphrases rather
        # than degenerating to `dist == 0` self-matches.
        lopo_dists: list[float] = []
        for qv, _r, self_idx in cal_pos_q:
            d_vec = (1.0 - safe_matmul(K_mat, qv)).copy()
            d_vec[self_idx] = 999.0
            lopo_dists.append(float(np.min(d_vec)))
        neg_min_dists = [float(np.min(1.0 - safe_matmul(K_mat, qv))) for qv in cal_neg_q]
        dist_pool = lopo_dists + neg_min_dists
        cand_alphas = sorted(
            {
                0.02,
                0.04,
                0.06,
                0.08,
                0.12,
                0.16,
                0.22,
                0.28,
                *[float(np.percentile(dist_pool, p)) for p in (15, 30, 45, 60, 75)],
            }
        )

        best_alpha = 0.08
        best_obj = -1e9
        for a_try in cand_alphas:
            tp = 0
            fp = 0
            for qv, true_r, self_idx in cal_pos_q:
                dists = (1.0 - safe_matmul(K_mat, qv)).copy()
                dists[self_idx] = 999.0
                j_min = int(np.argmin(dists))
                if float(dists[j_min]) < a_try and owners[j_min] == true_r:
                    tp += 1
            for d_neg in neg_min_dists:
                if d_neg < a_try:
                    fp += 1
            obj = 3.0 * tp - 4.0 * fp
            if obj > best_obj:
                best_obj = obj
                best_alpha = float(a_try)

        return cls(
            master_layer=int(master_layer),
            per_rule_loras=per_rule_loras,
            key_matrix=K_mat,
            key_owners=owners,
            threshold=best_alpha,
            revoked_rules=set(),
        )

    def revoke_rules(self, remove_indices: set[int]) -> tuple[SoLARouter, float]:
        t0 = time.perf_counter()
        rev = SoLARouter(
            master_layer=self.master_layer,
            per_rule_loras=self.per_rule_loras,
            key_matrix=self.key_matrix,
            key_owners=self.key_owners,
            threshold=self.threshold,
            revoked_rules=set(self.revoked_rules) | set(remove_indices),
        )
        return rev, round(1000.0 * (time.perf_counter() - t0), 4)

    def route_prompt_ids(
        self,
        model: Any,
        layers: list[Any],
        prompt_ids: list[int],
        dev: torch.device,
        top_k: int = 1,
    ) -> list[int]:
        active_mask = [i for i, own in enumerate(self.key_owners) if own not in self.revoked_rules]
        if not active_mask:
            return []
        box: dict[str, np.ndarray] = {}
        hk = layers[self.master_layer].register_forward_hook(
            lambda _m, _i, o, _b=box: _b.__setitem__(
                "h", (o[0] if isinstance(o, tuple) else o)[0, -1].detach().float().cpu().numpy().astype(np.float64)
            )
        )
        try:
            with torch.no_grad():
                discover_backbone(model).get_decoder_stack(model)(
                    input_ids=torch.tensor([prompt_ids], dtype=torch.long, device=dev), use_cache=False
                )
        finally:
            hk.remove()
        qv = box["h"]
        qv = qv / (float(np.linalg.norm(qv)) + 1e-12)

        sub_K = self.key_matrix[active_mask]
        dists = 1.0 - safe_matmul(sub_K, qv)
        order = np.argsort(dists)
        chosen: list[int] = []
        for idx_sub in order:
            if float(dists[idx_sub]) >= self.threshold:
                break
            own = self.key_owners[active_mask[int(idx_sub)]]
            if own not in chosen:
                chosen.append(own)
            if len(chosen) >= top_k:
                break
        return chosen

    def generate_routed(
        self,
        model: Any,
        tok: Any,
        layers: list[Any],
        harness: DirectChatHarness,
        prompt_id_seqs: list[list[int]],
        dev: torch.device,
        top_k: int = 1,
        max_new_tokens: int = 48,
    ) -> tuple[list[str], dict[str, Any]]:
        """Route each prompt at prefill and decode with its selected frozen per-rule LoRA(s) (or `W0` if abstained)."""
        routes_per_prompt = [self.route_prompt_ids(model, layers, p_ids, dev, top_k=top_k) for p_ids in prompt_id_seqs]
        by_route: dict[tuple[int, ...], list[int]] = {}
        for idx_p, r_tuple in enumerate(routes_per_prompt):
            by_route.setdefault(tuple(sorted(r_tuple)), []).append(idx_p)

        outputs = [""] * len(prompt_id_seqs)
        eff_bs = 24 if dev.type == "cuda" else 10
        for route_key, p_indices in by_route.items():
            sub_prompts = [prompt_id_seqs[i] for i in p_indices]
            if not route_key:
                sub_outs = batched_greedy_generate(
                    model, tok, sub_prompts, harness.pad_id, harness.eos_set, dev, batch_size=eff_bs, max_new_tokens=max_new_tokens
                )
            elif len(route_key) == 1:
                with lora_forward_hooks(layers, self.per_rule_loras[route_key[0]], dev):
                    sub_outs = batched_greedy_generate(
                        model, tok, sub_prompts, harness.pad_id, harness.eos_set, dev, batch_size=eff_bs, max_new_tokens=max_new_tokens
                    )
            else:
                # Top-2 co-activation: sum active routed adapters equally
                comb: dict[int, tuple[torch.Tensor, torch.Tensor, float]] = {}
                for l_i in range(len(layers)):
                    A_cat = torch.cat([self.per_rule_loras[r_i][l_i][0] for r_i in route_key], dim=0)
                    B_cat = torch.cat([self.per_rule_loras[r_i][l_i][1] for r_i in route_key], dim=1)
                    sc = float(self.per_rule_loras[route_key[0]][l_i][2])
                    comb[l_i] = (A_cat, B_cat, sc)
                with lora_forward_hooks(layers, comb, dev):
                    sub_outs = batched_greedy_generate(
                        model, tok, sub_prompts, harness.pad_id, harness.eos_set, dev, batch_size=eff_bs, max_new_tokens=max_new_tokens
                    )
            for orig_i, out_s in zip(p_indices, sub_outs, strict=False):
                outputs[orig_i] = out_s

        abstained = sum(1 for r in routes_per_prompt if len(r) == 0)
        return outputs, {
            "threshold": round(self.threshold, 5),
            "abstained_fraction": round(abstained / float(max(1, len(prompt_id_seqs))), 4),
            "requires_runtime_router": True,
        }


def compute_caa_steering_vector(
    model: Any,
    tok: Any,
    layers: list[Any],
    harness: DirectChatHarness,
    cal_records: list[dict[str, Any]],
    l_star: int,
    dev: torch.device,
) -> tuple[torch.Tensor, float]:
    """Compute calibration-tuned Contrastive Activation Addition (`CAA`) vector at `l_star`."""
    t0 = time.perf_counter()
    dec_stack = discover_backbone(model).get_decoder_stack(model)
    pos_vecs, neg_vecs = [], []
    with torch.no_grad():
        for rec in cal_records:
            for lst, nm in ((pos_vecs, "t0"), (pos_vecs, "t1"), (neg_vecs, "e0"), (neg_vecs, "e1")):
                seq = rec[f"{nm}_full"][: rec[f"{nm}_plen"]]
                box: dict[str, torch.Tensor] = {}
                hk = layers[l_star].register_forward_hook(
                    lambda _m, _i, o, _b=box: _b.__setitem__("h", (o[0] if isinstance(o, tuple) else o)[0, -1].detach().float())
                )
                try:
                    dec_stack(input_ids=torch.tensor([seq], dtype=torch.long, device=dev), use_cache=False)
                finally:
                    hk.remove()
                lst.append(box["h"])

    v_caa = torch.stack(pos_vecs).mean(0) - torch.stack(neg_vecs).mean(0)
    base_norm = float(torch.stack(neg_vecs).norm(dim=-1).mean().item())
    v_unit = v_caa / (v_caa.norm() + 1e-8)

    best_alpha, best_hits = 0.12 * base_norm, -1
    cal_prompts = [harness.encode_prompt(rec["t_spans"][0][0]) for rec in cal_records]
    cal_targets = [rec["t_spans"][0][1] for rec in cal_records]
    for mult in (0.08, 0.16, 0.28):
        a_val = mult * base_norm
        v_add = (v_unit * a_val).to(torch.bfloat16)
        hk = layers[l_star].register_forward_hook(
            lambda _m, _i, o, _v=v_add: ((o[0] + _v,) + o[1:]) if isinstance(o, tuple) else (o + _v)
        )
        try:
            outs_c = batched_greedy_generate(
                model, tok, cal_prompts, harness.pad_id, harness.eos_set, dev, batch_size=10, max_new_tokens=harness.generation_max_new_tokens(48)
            )
        finally:
            hk.remove()
        hits = sum(int(harness.clean_first_line(o) == t_ans) for o, t_ans in zip(outs_c, cal_targets, strict=False))
        if hits > best_hits:
            best_hits, best_alpha = hits, a_val

    return (v_unit * best_alpha).to(torch.bfloat16), round(time.perf_counter() - t0, 2)
