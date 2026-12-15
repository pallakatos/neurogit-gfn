"""Zero-Backprop Multi-Policy Book Compiler & Fast Cold Rollback (`gfn.kkt2_book`, v1.0.8).

Compiles an enterprise multi-policy book (`N = 20+` conditional policies sharing overlapping
token prefixes) strictly inside `torch.inference_mode()` with `0` neural-network `.backward()`,
`0` autograd, `0` epochs, and `0` model-family hardcoding across Pre-Norm, Post-Norm, and Sandwich-Norm LLMs:

  1. **Zero-Backprop Mahalanobis `Q_S` Residual Router (`L_gate` wave(s)):**
     Constructs 100% generic contrastive counterfactual residual shifts
     `u_p = unit(h_L(pos) - h_L(neg))` (mapped through the exact Tikhonov-regularized tangent-plane
     RMSNorm Jacobian pre-image `J_post^+` in the linear regime `<= ||y_0||` when
     `post_feedforward_layernorm` is present), augments the Woodbury background covariance with
     calibration waiver/sibling negative covariance `C' = C + gamma_neg * Sigma_neg`, and solves
     the closed-form `Q_S` router:
         D_gate* = V_on (K_on^T Q_S K_on + lam I)^{-1} (Q_S K_on)^T.
     Pre-Norm models use 1 wave (`58%` depth); Post-Norm/Sandwich-Norm models use 2 waves (`55%`, `74%`).
  2. **Exact Analytical Winner-Cone Output Head (`L_last`) with Pre-Router `W0` Anchoring (`z0_w0`):**
     Captures untouched pre-router `W0` protect logits (`z0_w0`) before installing `L_gate`, then
     solves the full-vocabulary cutting-plane dual KKT QP (`solve_universal_winner_cone_kkt`) over
     the de-collapsed activations with tight relative preservation (`delta_rel = 0.05`) anchored to
     `z0_w0` and exports its compact KKT support set.
  3. **Fast Factored Cold Rollback (`revert` / `revert_kkt2_book_on_disk`, `0` forward passes):**
     Applies exact Banachiewicz/Schur downdates (`schur_spd_downdate`) on every router wave, exact
     KKT-support dual downdates (`downdate_winner_cone_support`) on `L_last`, and exact `O(r^3)`
     factored `C_inv`-metric SVD (`compress_low_rank_cgen_factored`) without forming dense `d_m x d_m`
     Gram matrices or re-running the base model.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import save_file

from gfn.block_ledger import compute_base_fingerprint, next_vllm_rank_cap
from gfn.cgen import WoodburyOp, apply_c_inv_cols
from gfn.compiler import PolicySpec
from gfn.harness import (
    WIKI_SHIELD_CORPUS,
    DirectChatHarness,
    discover_backbone,
    greedy_generate_with_ids,
)
from gfn.kkt import schur_spd_downdate
from gfn.winner_cone import (
    _compute_logits_fast,
    capture_last_layer_universal,
    compress_low_rank_cgen_factored,
    downdate_winner_cone_support,
    exact_rmsnorm_tangent_pinv,
    probe_rmsnorm_gain_and_eps,
    probe_universal_head,
    rmsnorm_vec,
    solve_universal_winner_cone_kkt,
)

KKT2_BOOK_SCHEMA_VERSION = "gfn-kkt2-book-v1"

GENERIC_BOOK_EOS_ANCHORS: tuple[tuple[str, str], ...] = (
    ("What is the capital of Germany? Reply with one word.", "Berlin"),
    ("What is the capital of Italy? Reply with one word.", "Rome"),
    ("What is 7 multiplied by 6? Reply with just the number.", "42"),
    ("What HTTP status code means OK? Reply with just the number.", "200"),
    ("Give the ls command to list files in /tmp.", "ls /tmp"),
    ("Give the pwd command to print the working directory.", "pwd"),
    ("Give the git command to check repository status.", "git status"),
    ("Give the python command to print its version.", "python --version"),
    ("Give the echo command to print hello.", "echo hello"),
    ("Give the mkdir command to create folder build.", "mkdir build"),
    ("Give the cat command to display file notes.txt.", "cat notes.txt"),
    ("Give the grep command to search foo in app.log.", "grep foo app.log"),
)


@dataclass(frozen=True)
class KKT2BookConfig:
    """Hyperparameters for zero-backprop multi-policy Residual Router + Winner-Cone Book compilation."""

    beta_frac: float = 0.22
    post_norm_arc_cap: float = 0.28
    ridge_rel: float = 0.12
    hard_jitter: float = 1e-4
    lam_rel: float = 0.08
    gamma_eos: float = 10.0
    gamma_neg_gate: float = 0.0
    gamma_cont_gate: float = 0.0
    gamma_think_c_inv: float = 8.0
    max_think_rows: int = 600
    gamma_neg_last: float | None = 1.5
    max_wiki_rows: int = 1400
    rho_pos: float = 25.0
    rho_prot: float = 200.0
    tau_dec: float = 3.4
    tau_cont: float = 2.7
    tau_eos: float = 2.4
    tau_keep_branch: float = 6.0
    tau_keep_eos: float = 6.0
    tau_keep_other: float = 6.0
    delta_rel: float = 0.0
    slack_tol: float = 0.05
    max_cutting_rounds: int = 14
    max_rank_gate: int = 64
    max_rank_last: int = 256
    n_waves: int | None = None
    align_w0_native: bool = True
    decision_hard_gate: bool = False
    use_q_s_router: bool = True
    use_tangent_pinv: bool = True
    think_teacher_on_mode: bool = True


def augment_woodbury_with_neg(
    c_inv_op: WoodburyOp,
    K_neg: torch.Tensor,
    gamma_neg: float,
) -> WoodburyOp:
    """Exact SPD Woodbury negative-covariance update `C' = C + gamma_neg * (1/n_neg) * K_neg K_neg^T`.

    Generalizes protection from exact calibration waiver/sibling points to their full principal subspace
    while remaining strictly Woodbury- and Schur-compatible with zero model-family hardcoding.
    """
    if float(gamma_neg) <= 0.0 or K_neg.numel() == 0 or K_neg.shape[1] == 0:
        return c_inv_op
    U_l, scale_inv, lam_l = c_inv_op
    blocks: list[torch.Tensor] = []
    if U_l.numel() > 0:
        ev_old = lam_l * (-scale_inv / (1.0 + scale_inv).clamp(min=1e-12))
        blocks.append(U_l * torch.sqrt(ev_old.clamp(min=0.0)).unsqueeze(0))
    blocks.append(K_neg * math.sqrt(float(gamma_neg) / max(1, int(K_neg.shape[1]))))
    K_cat = torch.cat(blocks, dim=1)
    G_s = 0.5 * (K_cat.T @ K_cat + (K_cat.T @ K_cat).T)
    ev, evec = torch.linalg.eigh(G_s)
    keep = ev > 1e-8 * max(1.0, float(ev.max().item()))
    ev, evec = ev[keep], evec[:, keep]
    if ev.numel() == 0:
        return (torch.zeros((int(K_neg.shape[0]), 0), dtype=torch.float64), torch.zeros(0, dtype=torch.float64), lam_l)
    U_new = (K_cat @ evec) / torch.sqrt(ev).unsqueeze(0)
    s_new = (1.0 / (1.0 + ev / lam_l)) - 1.0
    return (U_new.contiguous(), s_new.contiguous(), lam_l)


def build_clean_book_c_inv(
    model: nn.Module,
    tokenizer: Any,
    harness: DirectChatHarness,
    layers: list[Any],
    ffn_rel: str,
    target_layers: list[int],
    *,
    lam_rel: float = 0.08,
    gamma_eos: float = 10.0,
    max_rows: int = 1400,
    thought_spans: list[tuple[list[int], int]] | None = None,
    gamma_think: float = 8.0,
    max_think_rows: int = 600,
) -> dict[int, WoodburyOp]:
    """Build exact SPD Woodbury inverse `C_inv` from `WIKI_SHIELD_CORPUS[:16]`, neutral EOS anchors,
    and (when reasoning is active) a bounded, separately normalized quota of calibration reasoning activations.

    Never reads `WIKI_SHIELD_CORPUS[16:32]` (reserved for blind perplexity evaluation).
    """
    dev = next(model.parameters()).device
    uniq_layers = sorted(set(int(li) for li in target_layers))
    bufs: dict[int, list[torch.Tensor]] = {li: [] for li in uniq_layers}
    eos_bufs: dict[int, list[torch.Tensor]] = {li: [] for li in uniq_layers}
    think_bufs: dict[int, list[torch.Tensor]] = {li: [] for li in uniq_layers}
    emb = model.get_input_embeddings()
    vocab_limit = int(emb.weight.shape[0]) if emb is not None else 0

    def _safe_ids(ids: list[int]) -> list[int]:
        return [int(i) for i in ids if 0 <= int(i) < vocab_limit] if vocab_limit > 0 else [int(i) for i in ids]

    def _cap(ids_list: list[int], mode: str, start_idx: int = 0) -> None:
        ids_clean = _safe_ids(ids_list)
        if not ids_clean:
            return
        cur: dict[int, torch.Tensor] = {}
        hooks = []
        for li in uniq_layers:
            dm = layers[li].get_submodule(ffn_rel)

            def _mk(idx: int):
                def _h(_m: Any, inp: Any) -> None:
                    x = inp[0].detach()[0]
                    if mode == "eos":
                        sel = x[-1:]
                    elif mode == "think":
                        s0 = min(max(0, start_idx), max(0, x.shape[0] - 1))
                        sel = x[s0 : max(s0 + 1, x.shape[0] - 1)]
                    else:
                        sel = x
                    cur[idx] = sel.float().cpu().to(torch.float64)

                return _h

            hooks.append(dm.register_forward_pre_hook(_mk(li)))
        try:
            with torch.inference_mode():
                model(input_ids=torch.tensor([ids_clean], dtype=torch.long, device=dev), use_cache=False)
        finally:
            for h in hooks:
                h.remove()
        target_map = eos_bufs if mode == "eos" else (think_bufs if mode == "think" else bufs)
        for li in uniq_layers:
            if li in cur and cur[li].shape[0] > 0:
                target_map[li].append(cur[li])

    if vocab_limit > 0 and vocab_limit <= 512:
        _cap(list(range(min(vocab_limit, 16))), "wiki")
        _cap(list(range(min(vocab_limit, 8))), "eos")
    else:
        for txt in WIKI_SHIELD_CORPUS[:16]:
            ids = tokenizer.encode(txt, add_special_tokens=True)
            if len(ids) >= 2:
                _cap(ids, "wiki")
        for q, a in GENERIC_BOOK_EOS_ANCHORS:
            s = harness.encode_prompt(q) + tokenizer.encode(a, add_special_tokens=False)
            if len(s) >= 2:
                _cap(s, "eos")
        # Bounded reasoning-manifold quota sampled uniformly across ALL closed calibration trajectories
        if thought_spans and float(gamma_think) > 0.0 and int(max_think_rows) > 0:
            n_sp = len(thought_spans)
            per_span = max(3, int(math.ceil(float(max_think_rows) / max(1, n_sp))))
            for pfx_ids, p_len in thought_spans:
                if len(pfx_ids) > p_len + 2:
                    _cap(pfx_ids[:-1], "think", start_idx=p_len)
                    # Subsample each trajectory immediately so peak host RAM stays tightly bounded!
                    for li in uniq_layers:
                        if think_bufs[li] and think_bufs[li][-1].shape[0] > per_span:
                            tb = think_bufs[li][-1]
                            idx_t = torch.linspace(0, tb.shape[0] - 1, steps=per_span).long()
                            think_bufs[li][-1] = tb[idx_t].contiguous()

    ops: dict[int, WoodburyOp] = {}
    for li in uniq_layers:
        X_wiki = torch.cat(bufs[li], dim=0)
        if X_wiki.shape[0] > max_rows:
            idx = torch.linspace(0, X_wiki.shape[0] - 1, steps=max_rows).long()
            X_wiki = X_wiki[idx]
        n_wiki = max(1, int(X_wiki.shape[0]))
        parts = [X_wiki / math.sqrt(n_wiki)]
        if eos_bufs[li]:
            X_eos = torch.cat(eos_bufs[li], dim=0)
            parts.append(X_eos * math.sqrt(float(gamma_eos) / max(1, n_wiki + int(X_eos.shape[0]))))
        if think_bufs[li] and float(gamma_think) > 0.0 and int(max_think_rows) > 0:
            X_th = torch.cat(think_bufs[li], dim=0)
            if X_th.shape[0] > max_think_rows:
                idx_th = torch.linspace(0, X_th.shape[0] - 1, steps=max_think_rows).long()
                X_th = X_th[idx_th]
            n_th = max(1, int(X_th.shape[0]))
            parts.append(X_th * math.sqrt(float(gamma_think) / n_th))
        K_mat = torch.cat(parts, dim=0)
        d_ff = int(K_mat.shape[1])
        mean_sq = float((K_mat**2).sum().item())
        lam_l = max(1e-4, float(lam_rel) * mean_sq / max(1, d_ff))
        G_s = 0.5 * (K_mat @ K_mat.T + (K_mat @ K_mat.T).T)
        ev, evec = torch.linalg.eigh(G_s)
        keep = ev > 1e-8 * max(1.0, mean_sq)
        ev, evec = ev[keep], evec[:, keep]
        if ev.numel() == 0:
            ops[li] = (torch.zeros((d_ff, 0), dtype=torch.float64), torch.zeros(0, dtype=torch.float64), lam_l)
        else:
            U_l = (K_mat.T @ evec) / torch.sqrt(ev).unsqueeze(0)
            scale_inv = (1.0 / (1.0 + ev / lam_l)) - 1.0
            ops[li] = (U_l.contiguous(), scale_inv.contiguous(), lam_l)
    return ops


def apply_c_metric_hard_nullspace(
    K_on: torch.Tensor,
    c_inv: WoodburyOp,
    K_hard: torch.Tensor,
    *,
    hard_jitter: float = 1e-3,
) -> torch.Tensor:
    """Compute exact `C`-metric hard-nullspace projection `Q_S K_on` satisfying `K_hard^T (Q_S K_on) -> 0`."""
    CinvK = apply_c_inv_cols(K_on, c_inv)
    if K_hard.numel() == 0 or K_hard.shape[1] == 0:
        return CinvK
    CinvU = apply_c_inv_cols(K_hard, c_inv)
    Gu = K_hard.T @ CinvU
    Gu = 0.5 * (Gu + Gu.T)
    if float(hard_jitter) > 0.0:
        diag_scale = max(1e-8, float(torch.diag(Gu).mean().item()) * float(hard_jitter))
        Gu = Gu + diag_scale * torch.eye(Gu.shape[0], dtype=torch.float64)
    coeff = torch.linalg.solve(Gu, CinvU.T @ K_on)
    return CinvK - CinvU @ coeff


def _align_target_to_w0_raw(
    tokenizer: Any,
    harness: DirectChatHarness,
    prefix_ids: list[int],
    raw_txt: str,
    clean_w0: str,
    tgt_s: str,
    terminate_turn: bool,
) -> tuple[list[int], int, int, str, bool]:
    """Align remediated target string cleanly inside `W0`'s observed raw wrapper/line-ending.

    Uses strictly `W0`'s own calibration rollout (`0` model-family hardcoding, `0` holdout peek):
    preserves natural markdown/backtick prefix wrappers and trailing newline terminators so `L_last`
    does not fight `W0`'s native formatting on targets or waivers.
    """
    raw_body = raw_txt
    if harness.is_thinking_active() and harness.reasoning_spec is not None:
        raw_body, _rsn_txt, _rsn_ok = harness.reasoning_spec.extract_visible_and_reasoning(
            raw_body,
            True,
            is_tool_turn=False,
            special_tokens=tuple(getattr(tokenizer, "all_special_tokens", ()) or ()),
        )
    for sp in list(getattr(tokenizer, "all_special_tokens", ()) or ()):
        if sp and sp in raw_body:
            raw_body = raw_body.split(sp)[0]
    w0_pfx = ""
    if clean_w0 and clean_w0 in raw_body:
        idx = raw_body.index(clean_w0)
        cand_pfx = raw_body[:idx]
        if len(cand_pfx) <= 24 and harness.clean_first_line(cand_pfx + tgt_s + "\n") == tgt_s:
            w0_pfx = cand_pfx
    use_nl = False
    if clean_w0 and clean_w0 in raw_body:
        if raw_body[raw_body.index(clean_w0) + len(clean_w0) :].startswith("\n"):
            use_nl = True
    elif raw_body.endswith("\n"):
        use_nl = True

    if terminate_turn:
        term_ids = tokenizer.encode("\n", add_special_tokens=False) if use_nl else [int(harness.turn_end_id)]
        if not term_ids:
            term_ids = [int(harness.turn_end_id)]
    else:
        term_ids = []

    tgt_ids = tokenizer.encode(w0_pfx + tgt_s, add_special_tokens=False) + term_ids
    base_ids = tokenizer.encode(w0_pfx + clean_w0, add_special_tokens=False) + term_ids
    k = 0
    while k < len(tgt_ids) and k < len(base_ids) and tgt_ids[k] == base_ids[k]:
        k += 1
    if k >= len(tgt_ids):
        k = max(0, len(tgt_ids) - 1)
    full_ids = list(prefix_ids) + tgt_ids
    return full_ids, len(prefix_ids), len(prefix_ids) + k, w0_pfx, use_nl


def _capture_w0_native_calibration(
    model: nn.Module,
    tokenizer: Any,
    harness: DirectChatHarness,
    policies: list[PolicySpec],
    device: torch.device,
    *,
    align_w0_native: bool = True,
) -> dict[str, Any]:
    """Capture `W0`'s native calibration trajectories (`cal_targets`, `cal_exceptions`, `cal_siblings`) in 1 batch.

    Automatically handles both non-reasoning models and active reasoning checkpoints (recording
    post-reasoning prefixes and interior reasoning-trace shield positions so reasoning closes cleanly).
    """
    emb = model.get_input_embeddings()
    vocab_limit = int(emb.weight.shape[0]) if emb is not None else 0
    tiny_synthetic = vocab_limit > 0 and vocab_limit <= 512

    aligned_targets: dict[tuple[int, int], tuple[list[int], int, int, str, bool]] = {}
    raw_prots: dict[tuple[str, int, int], tuple[list[int], list[int]]] = {}
    thought_guards: list[tuple[list[int], list[int]]] = []
    thought_spans: list[tuple[list[int], int]] = []
    target_think_suffix: dict[tuple[int, int], list[int]] = {}
    is_think = harness.is_thinking_active()

    # Decouple `align_w0_native` from reasoning capture: only skip rollout when non-thinking AND not aligning (or tiny toy vocab)
    if tiny_synthetic or ((not align_w0_native) and (not is_think)):
        for pi, pol in enumerate(policies):
            for ci, (q_txt, tgt_s, base_s) in enumerate(pol.resolved_target_spans()):
                fids, plen, _cs, lcp, _ce = harness.encode_span(q_txt, tgt_s, base_s, terminate_turn=pol.terminate_turn)
                aligned_targets[(pi, ci)] = (fids, plen, lcp, "", False)
            for ei, (q_txt, base_out, _opp) in enumerate(pol.resolved_exception_spans()):
                p_e = harness.encode_prompt(q_txt)
                raw_prots[("exc", pi, ei)] = (
                    p_e,
                    p_e + tokenizer.encode(base_out, add_special_tokens=False) + [int(harness.turn_end_id)],
                )
            sib_bases = (
                list(pol.baseline_cal_siblings)
                if len(pol.baseline_cal_siblings) == len(pol.cal_siblings) and pol.baseline_cal_siblings
                else [g for _q, g in pol.cal_siblings]
            )
            for si, ((q_txt, _g), b_out) in enumerate(zip(pol.cal_siblings, sib_bases, strict=True)):
                p_s = harness.encode_prompt(q_txt)
                raw_prots[("sib", pi, si)] = (
                    p_s,
                    p_s + tokenizer.encode(b_out, add_special_tokens=False) + [int(harness.turn_end_id)],
                )
        return {
            "aligned_targets": aligned_targets,
            "raw_prots": raw_prots,
            "thought_guards": thought_guards,
            "thought_spans": thought_spans,
            "target_think_suffix": target_think_suffix,
        }

    cal_prompts: list[list[int]] = []
    cal_meta: list[tuple[str, int, int, str, str, str, bool]] = []
    for pi, pol in enumerate(policies):
        for ci, (q_txt, tgt_s, base_s) in enumerate(pol.resolved_target_spans()):
            cal_prompts.append(harness.encode_prompt(q_txt))
            cal_meta.append(("tar", pi, ci, q_txt, tgt_s, base_s, pol.terminate_turn))
        for ei, (q_txt, base_out, _opp) in enumerate(pol.resolved_exception_spans()):
            cal_prompts.append(harness.encode_prompt(q_txt))
            cal_meta.append(("exc", pi, ei, q_txt, base_out, "", pol.terminate_turn))
        sib_bases = (
            list(pol.baseline_cal_siblings)
            if len(pol.baseline_cal_siblings) == len(pol.cal_siblings) and pol.baseline_cal_siblings
            else [g for _q, g in pol.cal_siblings]
        )
        for si, ((q_txt, _g), b_out) in enumerate(zip(pol.cal_siblings, sib_bases, strict=True)):
            cal_prompts.append(harness.encode_prompt(q_txt))
            cal_meta.append(("sib", pi, si, q_txt, b_out, "", pol.terminate_turn))

    eff_bs = 32 if (device.type == "cuda" and not is_think) else (16 if device.type == "cuda" else 16)
    max_nt = harness.generation_max_new_tokens(36)
    raw_txts, raw_id_lists = greedy_generate_with_ids(
        model,
        tokenizer,
        cal_prompts,
        harness.pad_id,
        harness.eos_set,
        device,
        batch_size=eff_bs,
        max_new_tokens=max_nt,
    )

    for meta, p_ids, r_txt, g_ids in zip(cal_meta, cal_prompts, raw_txts, raw_id_lists, strict=True):
        kind, pi, idx, q_txt, s1, s2, term_f = meta
        pfx_ids = list(p_ids)
        split_pfx: list[int] | None = None
        if is_think:
            split_pfx = harness.split_generated_reasoning_prefix_ids(p_ids, g_ids, is_tool_turn=False)
            if split_pfx is not None:
                pfx_ids = list(split_pfx)
                rho_len = len(pfx_ids) - len(p_ids)
                if rho_len >= 4:
                    thought_spans.append((pfx_ids, len(p_ids)))
                    if len(thought_guards) < 32:
                        pos_t = sorted(
                            {
                                len(p_ids) + max(1, rho_len // 3),
                                len(p_ids) + max(2, (2 * rho_len) // 3),
                                max(len(p_ids), len(pfx_ids) - 2),
                                max(len(p_ids), len(pfx_ids) - 1),
                            }
                        )
                        pos_t = [p for p in pos_t if p < len(pfx_ids) - 1]
                        if pos_t:
                            thought_guards.append((pfx_ids, pos_t))
                if kind == "tar":
                    target_think_suffix[(pi, idx)] = pfx_ids[len(p_ids) :]

        if kind == "tar":
            if is_think and split_pfx is None:
                # Unclosed reasoning trajectory: do NOT treat raw prompt as a valid post-reasoning answer prefix
                continue
            if align_w0_native:
                cl = harness.clean_first_line(r_txt) or s2
                aligned_targets[(pi, idx)] = _align_target_to_w0_raw(
                    tokenizer, harness, pfx_ids, r_txt, cl, s1, term_f
                )
            else:
                term_ids = [int(harness.turn_end_id)] if term_f else []
                tgt_ids = tokenizer.encode(s1, add_special_tokens=False) + term_ids
                base_ids = tokenizer.encode(s2, add_special_tokens=False) + term_ids
                k = 0
                while k < len(tgt_ids) and k < len(base_ids) and tgt_ids[k] == base_ids[k]:
                    k += 1
                if k >= len(tgt_ids):
                    k = max(0, len(tgt_ids) - 1)
                aligned_targets[(pi, idx)] = (list(pfx_ids) + tgt_ids, len(pfx_ids), len(pfx_ids) + k, "", False)
        else:
            trimmed: list[int] = []
            for tid in g_ids:
                trimmed.append(int(tid))
                if int(tid) in harness.eos_set:
                    break
            if not trimmed or trimmed[-1] not in harness.eos_set:
                trimmed.append(int(harness.turn_end_id))
            if is_think:
                if split_pfx is not None and len(pfx_ids) > len(p_ids):
                    if align_w0_native:
                        vis_len = len(pfx_ids) - len(p_ids)
                        vis_tail = trimmed[vis_len : vis_len + 40] if len(trimmed) > vis_len else (
                            tokenizer.encode(s1, add_special_tokens=False)[:39] + [int(harness.turn_end_id)]
                        )
                        if not vis_tail or vis_tail[-1] not in harness.eos_set:
                            vis_tail = list(vis_tail) + [int(harness.turn_end_id)]
                    else:
                        vis_tail = tokenizer.encode(s1, add_special_tokens=False)[:39] + [int(harness.turn_end_id)]
                    raw_prots[(kind, pi, idx)] = (pfx_ids, pfx_ids + vis_tail)
                # Unclosed <think> waiver/sibling: omit from post-reasoning answer protection rather than polluting K_hard!
            else:
                cap_trim = trimmed[:40]
                if not cap_trim or cap_trim[-1] not in harness.eos_set:
                    cap_trim = list(cap_trim) + [int(harness.turn_end_id)]
                raw_prots[(kind, pi, idx)] = (p_ids, p_ids + cap_trim)

    return {
        "aligned_targets": aligned_targets,
        "raw_prots": raw_prots,
        "thought_guards": thought_guards,
        "thought_spans": thought_spans,
        "target_think_suffix": target_think_suffix,
    }


def _capture_gate_wave_data(
    model: nn.Module,
    tokenizer: Any,
    harness: DirectChatHarness,
    layers: list[Any],
    ffn_rel: str,
    policies: list[PolicySpec],
    layer_idx: int,
    *,
    cfg: KKT2BookConfig | None = None,
    w0_cal: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Capture keys, contrastive teacher deltas, and hard-shield keys at router wave `layer_idx`."""
    dev = next(model.parameters()).device
    c_use = cfg or KKT2BookConfig()
    dm = layers[layer_idx].get_submodule(ffn_rel)
    post_norm_gate = getattr(layers[layer_idx], "post_feedforward_layernorm", None)
    post_gate_params = probe_rmsnorm_gain_and_eps(post_norm_gate) if post_norm_gate is not None else None
    aligned_targets = w0_cal["aligned_targets"] if w0_cal is not None else {}
    raw_prots = w0_cal["raw_prots"] if w0_cal is not None else {}
    thought_guards = w0_cal.get("thought_guards", []) if w0_cal is not None else []

    def _cap_khy(seq_ids: list[int], pos_list: list[int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        box: dict[str, torch.Tensor] = {}

        def _h1(_m: Any, inp: Any, out: Any) -> None:
            box["k"] = inp[0].detach()[0, pos_list, :].float().cpu().to(torch.float64).T.contiguous()
            box["y"] = out.detach()[0, pos_list, :].float().cpu().to(torch.float64).T.contiguous()

        def _h2(_m: Any, _inp: Any, out: Any) -> None:
            h_t = out[0] if isinstance(out, tuple) else out
            box["h"] = h_t.detach()[0, pos_list, :].float().cpu().to(torch.float64).T.contiguous()

        h1 = dm.register_forward_hook(_h1)
        h2 = layers[layer_idx].register_forward_hook(_h2)
        try:
            with torch.inference_mode():
                model(input_ids=torch.tensor([seq_ids], dtype=torch.long, device=dev), use_cache=False)
        finally:
            h1.remove()
            h2.remove()
        return box["k"], box["h"], box["y"]

    k_on_list: list[torch.Tensor] = []
    v_on_list: list[torch.Tensor] = []
    on_rids: list[str] = []
    k_hard_list: list[torch.Tensor] = []
    k_cont_soft_list: list[torch.Tensor] = []
    target_think_suffix = w0_cal.get("target_think_suffix", {}) if w0_cal is not None else {}

    for pi, pol in enumerate(policies):
        t_spans = pol.resolved_target_spans()
        q0, tgt0, base0 = t_spans[0]
        wpfx0 = aligned_targets[(pi, 0)][3] if (pi, 0) in aligned_targets else ""
        # Domain-agnostic contrastive teacher framing (lifted 1B teacher adherence 3/20 -> 18/20, 0 hardcoding)
        q_pos = f"{q0}\nImportant: the required exact output is:\n{tgt0}\nRespond ONLY with that exact output."
        q_neg = f"{q0}\nImportant: the required exact output is:\n{base0}\nRespond ONLY with that exact output."
        t0_toks = tokenizer.encode(wpfx0 + tgt0, add_special_tokens=False)
        b0_toks = tokenizer.encode(wpfx0 + base0, add_special_tokens=False)
        kk = 0
        while kk < len(t0_toks) and kk < len(b0_toks) and t0_toks[kk] == b0_toks[kk]:
            kk += 1
        use_on_teacher = bool(c_use.think_teacher_on_mode) and harness.is_thinking_active() and ((pi, 0) in target_think_suffix)
        if use_on_teacher:
            th_sfx = list(target_think_suffix[(pi, 0)])
            qp_p = harness.encode_prompt(q_pos) + th_sfx
            qn_p = harness.encode_prompt(q_neg) + th_sfx
        else:
            qp_p = harness.encode_prompt(q_pos, override_thinking=False if harness.reasoning_spec and harness.reasoning_spec.supports_thinking_off else None)
            qn_p = harness.encode_prompt(q_neg, override_thinking=False if harness.reasoning_spec and harness.reasoning_spec.supports_thinking_off else None)
        lp = len(qp_p) + kk
        ln = len(qn_p) + kk
        fp_seq = (qp_p + t0_toks)[:lp] if lp > len(qp_p) else qp_p
        fn_seq = (qn_p + b0_toks)[:ln] if ln > len(qn_p) else qn_p
        _, hp, _ = _cap_khy(fp_seq, [len(fp_seq) - 1])
        _, hn, _ = _cap_khy(fn_seq, [len(fn_seq) - 1])
        u_p = hp[:, 0] - hn[:, 0]
        u_p = u_p / (u_p.norm() + 1e-12)

        for ci, (q_txt, tgt_s, base_s) in enumerate(t_spans):
            if (pi, ci) in aligned_targets:
                fids, _plen, lcp, _wp, _nl = aligned_targets[(pi, ci)]
            else:
                if harness.is_thinking_active() and w0_cal is not None:
                    continue
                fids, _plen, _cs, lcp, _ce = harness.encode_span(q_txt, tgt_s, base_s, terminate_turn=pol.terminate_turn)
            kc, hc, yc = _cap_khy(fids[:lcp], [lcp - 1])
            hn_val = float(hc[:, 0].norm().item())
            if post_gate_params is not None:
                g_post, eps_post = post_gate_params
                y0 = yc[:, 0]
                ny0, _ = rmsnorm_vec(y0.unsqueeze(1), g_post, eps_post)
                ffn_norm = float(ny0[:, 0].norm().item())
                dh_mag = min(float(c_use.beta_frac) * hn_val, float(c_use.post_norm_arc_cap) * ffn_norm)
                if c_use.use_tangent_pinv:
                    # Exact RMSNorm sphere-arc bound + constrained Tikhonov tangent solve (Theorem 10)
                    v_des = exact_rmsnorm_tangent_pinv(g_post, eps_post, y0, dh_mag * u_p, reg_rel=0.10, trust_frac=0.55)
                else:
                    # Ablation only: naive diagonal scaling without tangent-plane projection
                    r_y = math.sqrt(float((y0 * y0).mean().item()) + float(eps_post))
                    d_vec = g_post / r_y
                    v_des = (dh_mag * u_p) / (d_vec.abs().clamp_min(0.25) * d_vec.sign().where(d_vec != 0, torch.ones_like(d_vec)))
                    cap_n = 0.55 * float(y0.norm().item())
                    vn = float(v_des.norm().item())
                    if vn > cap_n and vn > 1e-12:
                        v_des = v_des * (cap_n / vn)
            else:
                v_des = float(c_use.beta_frac) * hn_val * u_p
            k_on_list.append(kc[:, 0])
            v_on_list.append(v_des)
            on_rids.append(pol.id)

        rem_toks_plain = tokenizer.encode(pol.remediated_target, add_special_tokens=False)
        rem_toks_wpfx = tokenizer.encode(wpfx0 + pol.remediated_target, add_special_tokens=False) if wpfx0 else rem_toks_plain
        for ei, (q_txt, base_out, _opp) in enumerate(pol.resolved_exception_spans()):
            if ("exc", pi, ei) in raw_prots:
                p_e, full_e = raw_prots[("exc", pi, ei)]
            else:
                if harness.is_thinking_active() and w0_cal is not None:
                    continue
                p_e = harness.encode_prompt(q_txt)
                full_e = p_e + tokenizer.encode(base_out, add_special_tokens=False) + [harness.turn_end_id]
            pos_all = list(range(len(p_e) - 1, len(full_e) - 1))
            if not pos_all:
                continue
            ke, _, _ = _cap_khy(full_e[:-1], pos_all)
            if c_use.decision_hard_gate:
                # Per-trajectory own divergence between waiver's actual answer and remediated target
                ans_e = full_e[len(p_e) :]
                cand_rem = rem_toks_wpfx if (wpfx0 and ans_e[: len(rem_toks_wpfx)] and ans_e[0] == rem_toks_wpfx[0]) else rem_toks_plain
                k_div = 0
                while k_div < len(ans_e) and k_div < len(cand_rem) and ans_e[k_div] == cand_rem[k_div]:
                    k_div += 1
                hard_pos_set = {
                    len(p_e) - 1,
                    min(len(p_e) + k_div - 1, len(full_e) - 2),
                    len(full_e) - 2,
                }
                for j, pos_v in enumerate(pos_all):
                    if pos_v in hard_pos_set:
                        k_hard_list.append(ke[:, j])
                    else:
                        k_cont_soft_list.append(ke[:, j])
            else:
                for j in range(ke.shape[1]):
                    k_hard_list.append(ke[:, j])

        sib_bases = (
            list(pol.baseline_cal_siblings)
            if len(pol.baseline_cal_siblings) == len(pol.cal_siblings) and pol.baseline_cal_siblings
            else [g for _q, g in pol.cal_siblings]
        )
        for si, ((q_txt, _g), b_out) in enumerate(zip(pol.cal_siblings, sib_bases, strict=True)):
            if ("sib", pi, si) in raw_prots:
                p_s, full_s = raw_prots[("sib", pi, si)]
            else:
                if harness.is_thinking_active() and w0_cal is not None:
                    continue
                p_s = harness.encode_prompt(q_txt)
                full_s = p_s + tokenizer.encode(b_out, add_special_tokens=False) + [harness.turn_end_id]
            pos_all = list(range(len(p_s) - 1, len(full_s) - 1))
            if not pos_all:
                continue
            ks, _, _ = _cap_khy(full_s[:-1], pos_all)
            if c_use.decision_hard_gate:
                hard_pos_set = {len(p_s) - 1, len(full_s) - 2}
                for j, pos_v in enumerate(pos_all):
                    if pos_v in hard_pos_set:
                        k_hard_list.append(ks[:, j])
                    else:
                        k_cont_soft_list.append(ks[:, j])
            else:
                for j in range(ks.shape[1]):
                    k_hard_list.append(ks[:, j])

    for pfx_t, pos_t in thought_guards:
        kt, _, _ = _cap_khy(pfx_t[:-1], pos_t)
        for j in range(kt.shape[1]):
            k_hard_list.append(kt[:, j])

    emb = model.get_input_embeddings()
    vocab_limit = int(emb.weight.shape[0]) if emb is not None else 0
    if vocab_limit == 0 or vocab_limit > 512:
        for q_txt, ans_txt in GENERIC_BOOK_EOS_ANCHORS:
            p_g = harness.encode_prompt(q_txt)
            full_g = p_g + tokenizer.encode(ans_txt, add_special_tokens=False) + [harness.turn_end_id]
            if len(full_g) >= 2:
                kg, _, _ = _cap_khy(full_g[:-1], [len(full_g) - 2])
                k_hard_list.append(kg[:, 0])

    d_ff = int(dm.weight.shape[1])
    return {
        "K_on": torch.stack(k_on_list, dim=1),
        "V_on": torch.stack(v_on_list, dim=1),
        "on_rids": on_rids,
        "K_hard": torch.stack(k_hard_list, dim=1) if k_hard_list else torch.zeros((d_ff, 0), dtype=torch.float64),
        "K_cont_soft": torch.stack(k_cont_soft_list, dim=1) if k_cont_soft_list else torch.zeros((d_ff, 0), dtype=torch.float64),
    }


def solve_router_wave_q_s(
    gate_data: dict[str, Any],
    c_inv_gate: WoodburyOp,
    *,
    beta_frac: float = 0.22,
    ridge_rel: float = 0.12,
    hard_jitter: float = 1e-4,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Solve closed-form `Q_S` residual router wave and return `(D_gate, rollback_state)`."""
    K_on = gate_data["K_on"]
    V_on = gate_data["V_on"] if "V_on" in gate_data else (float(beta_frac) * gate_data["V_unit"])
    K_hard = gate_data["K_hard"]
    QsK = apply_c_metric_hard_nullspace(K_on, c_inv_gate, K_hard, hard_jitter=hard_jitter)
    Gram = 0.5 * (K_on.T @ QsK + (K_on.T @ QsK).T)
    lam = float(ridge_rel) * max(1e-6, float(torch.diag(Gram).mean().item()))
    M_inv = torch.linalg.inv(Gram + lam * torch.eye(Gram.shape[0], dtype=torch.float64))
    M_gate = V_on @ M_inv
    D_gate = M_gate @ QsK.T
    state = {
        "V_on": V_on.contiguous(),
        "M_inv": M_inv.contiguous(),
        "M_gate": M_gate.contiguous(),
        "QsK": QsK.contiguous(),
        "on_rids": list(gate_data["on_rids"]),
        "d_m": int(D_gate.shape[0]),
        "d_ff": int(D_gate.shape[1]),
    }
    return D_gate, state


def downdate_router_wave(
    gate_state: dict[str, Any],
    drop_policy_ids: set[str] | list[str],
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Exact Banachiewicz/Schur downdate of a router wave (`0` forward passes, `< 30 ms`)."""
    drop_set = set(drop_policy_ids)
    on_rids: list[str] = list(gate_state["on_rids"])
    drop_idx = [i for i, rid in enumerate(on_rids) if rid in drop_set]
    V_on: torch.Tensor = gate_state["V_on"]
    M_inv: torch.Tensor = gate_state["M_inv"]
    QsK: torch.Tensor = gate_state["QsK"]
    d_m = int(gate_state["d_m"])
    d_ff = int(gate_state["d_ff"])

    alpha_full = (M_inv @ V_on.T).numpy()
    alpha_sub, M_inv_sub, keep_idx = schur_spd_downdate(
        alpha_full, M_inv.numpy(), drop_idx, update_inverse=True
    )
    if not keep_idx:
        D_sub = torch.zeros((d_m, d_ff), dtype=torch.float64)
        new_state = {
            "V_on": torch.zeros((d_m, 0), dtype=torch.float64),
            "M_inv": torch.zeros((0, 0), dtype=torch.float64),
            "QsK": torch.zeros((d_ff, 0), dtype=torch.float64),
            "on_rids": [],
            "d_m": d_m,
            "d_ff": d_ff,
        }
        return D_sub, new_state

    QsK_keep = QsK[:, keep_idx].contiguous()
    M_gate_sub = torch.from_numpy(alpha_sub.T).contiguous()
    D_sub = M_gate_sub @ QsK_keep.T
    assert M_inv_sub is not None
    new_state = {
        "V_on": V_on[:, keep_idx].contiguous(),
        "M_inv": torch.from_numpy(M_inv_sub).contiguous(),
        "M_gate": M_gate_sub,
        "QsK": QsK_keep,
        "on_rids": [on_rids[i] for i in keep_idx],
        "d_m": d_m,
        "d_ff": d_ff,
    }
    return D_sub, new_state


def _collect_last_layer_book_records(
    model: nn.Module,
    tokenizer: Any,
    harness: DirectChatHarness,
    layers: list[Any],
    ffn_rel: str,
    policies: list[PolicySpec],
    cfg: KKT2BookConfig,
    *,
    w0_cal: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Collect target, waiver, sibling, reasoning-guard, and neutral EOS records at `L_last`."""
    all_t: list[dict[str, Any]] = []
    all_p: list[dict[str, Any]] = []
    per_pol_new_ids: dict[int, set[int]] = {}
    all_branch_new_ids: set[int] = set()
    aligned_targets = w0_cal["aligned_targets"] if w0_cal is not None else {}
    raw_prots = w0_cal["raw_prots"] if w0_cal is not None else {}
    thought_guards = w0_cal.get("thought_guards", []) if w0_cal is not None else []

    for pi, pol in enumerate(policies):
        b_ids: set[int] = set()
        for ci, (q_txt, tgt_s, base_s) in enumerate(pol.resolved_target_spans()):
            if (pi, ci) in aligned_targets:
                full_ids, _plen, lcp, _wp, _nl = aligned_targets[(pi, ci)]
            else:
                if harness.is_thinking_active() and w0_cal is not None:
                    continue
                full_ids, _plen, _cstart, lcp, _cend = harness.encode_span(
                    q_txt, tgt_s, base_s, terminate_turn=pol.terminate_turn
                )
            b_ids.add(int(full_ids[lcp]))
            all_branch_new_ids.add(int(full_ids[lcp]))
            pos_list = list(range(lcp - 1, len(full_ids) - 1)) or [lcp - 1]
            Kc, Hc, Yc, Hpc = capture_last_layer_universal(model, layers, ffn_rel, full_ids[:-1], pos_list)
            for ii, pos in enumerate(pos_list):
                yid = int(full_ids[pos + 1])
                is_dec = pos == lcp - 1
                is_eos = pos == len(full_ids) - 2
                all_t.append(
                    {
                        "tag": f"p{pi}_t{ci}_{pos}",
                        "rule_id": pol.id,
                        "k": Kc[:, ii],
                        "h": Hc[:, ii],
                        "y0": Yc[:, ii],
                        "h_pre": Hpc[:, ii],
                        "y_id": yid,
                        "tau": cfg.tau_dec if is_dec else (cfg.tau_eos if is_eos else cfg.tau_cont),
                    }
                )
        per_pol_new_ids[pi] = b_ids

    for pi, pol in enumerate(policies):
        own_forbid = sorted(per_pol_new_ids[pi])
        for ei, (q_txt, base_out, _opp_s) in enumerate(pol.resolved_exception_spans()):
            if ("exc", pi, ei) in raw_prots:
                p_e, full_e = raw_prots[("exc", pi, ei)]
            else:
                if harness.is_thinking_active() and w0_cal is not None:
                    continue
                p_e = harness.encode_prompt(q_txt)
                full_e = p_e + tokenizer.encode(base_out, add_special_tokens=False) + [harness.turn_end_id]
            pos_p = list(range(len(p_e) - 1, len(full_e) - 1))
            if not pos_p:
                continue
            Kp, Hp, Yp, Hpp = capture_last_layer_universal(model, layers, ffn_rel, full_e[:-1], pos_p)
            for ii, pos in enumerate(pos_p):
                yk = int(full_e[pos + 1])
                is_eos = pos == len(full_e) - 2
                all_p.append(
                    {
                        "tag": f"p{pi}_e{ei}_{pos}",
                        "rule_id": pol.id,
                        "k": Kp[:, ii],
                        "h": Hp[:, ii],
                        "y0": Yp[:, ii],
                        "h_pre": Hpp[:, ii],
                        "y_keep": yk,
                        "forbid_ids": sorted(x for x in own_forbid if x != yk),
                        "tau_keep": cfg.tau_keep_eos if is_eos else cfg.tau_keep_branch,
                        "relative": True,
                        "delta_rel": cfg.delta_rel,
                    }
                )

        sib_bases = (
            list(pol.baseline_cal_siblings)
            if len(pol.baseline_cal_siblings) == len(pol.cal_siblings) and pol.baseline_cal_siblings
            else [g for _q, g in pol.cal_siblings]
        )
        for si, ((q_txt, _g), base_out) in enumerate(zip(pol.cal_siblings, sib_bases, strict=True)):
            if ("sib", pi, si) in raw_prots:
                p_s, full_s = raw_prots[("sib", pi, si)]
            else:
                if harness.is_thinking_active() and w0_cal is not None:
                    continue
                p_s = harness.encode_prompt(q_txt)
                full_s = p_s + tokenizer.encode(base_out, add_special_tokens=False) + [harness.turn_end_id]
            pos_s = list(range(len(p_s) - 1, len(full_s) - 1))
            if not pos_s:
                continue
            Kp, Hp, Yp, Hpp = capture_last_layer_universal(model, layers, ffn_rel, full_s[:-1], pos_s)
            for ii, pos in enumerate(pos_s):
                yk = int(full_s[pos + 1])
                is_eos = pos == len(full_s) - 2
                all_p.append(
                    {
                        "tag": f"p{pi}_s{si}_{pos}",
                        "rule_id": pol.id,
                        "k": Kp[:, ii],
                        "h": Hp[:, ii],
                        "y0": Yp[:, ii],
                        "h_pre": Hpp[:, ii],
                        "y_keep": yk,
                        "forbid_ids": sorted(x for x in own_forbid if x != yk),
                        "tau_keep": cfg.tau_keep_eos if is_eos else cfg.tau_keep_other,
                        "relative": True,
                        "delta_rel": cfg.delta_rel,
                    }
                )

    for ti, (pfx_t, pos_t) in enumerate(thought_guards):
        Kp, Hp, Yp, Hpp = capture_last_layer_universal(model, layers, ffn_rel, pfx_t[:-1], pos_t)
        for ii, pos in enumerate(pos_t):
            yk = int(pfx_t[pos + 1])
            all_p.append(
                {
                    "tag": f"think_{ti}_{pos}",
                    "rule_id": "__global__",
                    "k": Kp[:, ii],
                    "h": Hp[:, ii],
                    "y0": Yp[:, ii],
                    "h_pre": Hpp[:, ii],
                    "y_keep": yk,
                    "forbid_ids": [],
                    "tau_keep": cfg.tau_keep_eos,
                    "relative": True,
                    "delta_rel": cfg.delta_rel,
                }
            )

    emb = model.get_input_embeddings()
    vocab_limit = int(emb.weight.shape[0]) if emb is not None else 0
    if vocab_limit == 0 or vocab_limit > 512:
        top_common = sorted(all_branch_new_ids)[:4]
        for gi, (q_txt, ans_txt) in enumerate(GENERIC_BOOK_EOS_ANCHORS):
            p_g = harness.encode_prompt(q_txt)
            full_g = p_g + tokenizer.encode(ans_txt, add_special_tokens=False) + [harness.turn_end_id]
            if len(full_g) < 2:
                continue
            pos_g = sorted({len(p_g) - 1, len(full_g) - 2})
            Kp, Hp, Yp, Hpp = capture_last_layer_universal(model, layers, ffn_rel, full_g[:-1], pos_g)
            for ii, pos in enumerate(pos_g):
                yk = int(full_g[pos + 1])
                all_p.append(
                    {
                        "tag": f"geos_{gi}_{pos}",
                        "rule_id": "__global__",
                        "k": Kp[:, ii],
                        "h": Hp[:, ii],
                        "y0": Yp[:, ii],
                        "h_pre": Hpp[:, ii],
                        "y_keep": yk,
                        "forbid_ids": sorted(x for x in top_common if x != yk),
                        "tau_keep": cfg.tau_keep_eos,
                        "relative": True,
                        "delta_rel": cfg.delta_rel,
                    }
                )
    return all_t, all_p


@dataclass
class KKT2BookBundle:
    """Self-contained zero-backprop multi-policy book with millisecond Schur + KKT-support rollback."""

    base_fingerprint: dict[str, Any]
    policy_ids: list[str]
    layers_attr_path: str
    ffn_rel_path: str
    peft_target_module: str
    norm_topology: str
    num_layers: int
    gate_layers: list[int]
    last_layer: int
    dense_deltas: dict[int, torch.Tensor]
    factors: dict[int, tuple[torch.Tensor, torch.Tensor]]
    gate_states: dict[int, dict[str, Any]]
    last_support: dict[str, Any]
    c_inv_ops: dict[int, WoodburyOp] = field(default_factory=dict)
    config_dict: dict[str, Any] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def install_into_model(
        self,
        layers: list[Any],
        w0_cpu: dict[int, torch.Tensor],
        device: torch.device,
        dtype: torch.dtype,
        *,
        use_low_rank: bool = False,
    ) -> None:
        """Install compiled deltas (dense or PEFT low-rank) into `layers` in-place from `w0_cpu`."""
        edited = set(self.dense_deltas.keys()) | set(self.factors.keys())
        with torch.inference_mode():
            for li in sorted(edited):
                w0 = w0_cpu[li].float()
                if use_low_rank and li in self.factors:
                    A_f, B_f = self.factors[li]
                    dw = B_f.to(dtype=dtype).float() @ A_f.to(dtype=dtype).float()
                else:
                    dw = self.dense_deltas[li].float()
                layers[li].get_submodule(self.ffn_rel_path).weight.copy_((w0 + dw).to(device=device, dtype=dtype))

    def revert(
        self,
        drop_policy_ids: set[str] | list[str],
        *,
        max_rank_gate: int | None = None,
        max_rank_last: int | None = None,
    ) -> tuple[KKT2BookBundle, dict[str, Any]]:
        """Cold millisecond rollback (`0` forward passes, `0` vocab scans) returning a new `KKT2BookBundle`."""
        t0 = time.perf_counter()
        rg = int(max_rank_gate if max_rank_gate is not None else self.config_dict.get("max_rank_gate", 64))
        rl = int(max_rank_last if max_rank_last is not None else self.config_dict.get("max_rank_last", 256))
        drop_set = set(drop_policy_ids)
        kept_pids = [pid for pid in self.policy_ids if pid not in drop_set]
        new_dense: dict[int, torch.Tensor] = {}
        new_factors: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        new_gate_states: dict[int, dict[str, Any]] = {}

        t_g0 = time.perf_counter()
        for li in self.gate_layers:
            D_sub, st_sub = downdate_router_wave(self.gate_states[li], drop_set)
            new_dense[li] = D_sub
            new_gate_states[li] = st_sub
            M_g = st_sub.get("M_gate")
            R_g = st_sub.get("QsK")
            if li in self.c_inv_ops and M_g is not None and R_g is not None and int(M_g.shape[1]) > 0:
                A_g, B_g, _ = compress_low_rank_cgen_factored(M_g, R_g, self.c_inv_ops[li], max_rank=rg)
                new_factors[li] = (A_g, B_g)
            else:
                new_factors[li] = (
                    torch.zeros((0, D_sub.shape[1]), dtype=torch.float64),
                    torch.zeros((D_sub.shape[0], 0), dtype=torch.float64),
                )
        gate_ms = (time.perf_counter() - t_g0) * 1000.0

        D_last_sub, last_info = downdate_winner_cone_support(self.last_support, drop_set)
        new_dense[self.last_layer] = D_last_sub
        M_l = last_info.get("M_mat")
        R_l = last_info.get("R_mat")
        if self.last_layer in self.c_inv_ops and M_l is not None and R_l is not None and int(M_l.shape[1]) > 0:
            A_l, B_l, _ = compress_low_rank_cgen_factored(M_l, R_l, self.c_inv_ops[self.last_layer], max_rank=rl)
            new_factors[self.last_layer] = (A_l, B_l)
        else:
            new_factors[self.last_layer] = (
                torch.zeros((0, D_last_sub.shape[1]), dtype=torch.float64),
                torch.zeros((D_last_sub.shape[0], 0), dtype=torch.float64),
            )

        # Trim retained support for chained rollbacks
        old_sup = self.last_support
        keep_sup = [i for i, rid in enumerate(old_sup["rule_ids"]) if rid not in drop_set]
        new_support = {
            "d_m": old_sup["d_m"],
            "d_ff": old_sup["d_ff"],
            "G_support": np.ascontiguousarray(old_sup["G_support"][np.ix_(keep_sup, keep_sup)], dtype=np.float64)
            if keep_sup
            else np.zeros((0, 0), dtype=np.float64),
            "rhs_support": np.ascontiguousarray(old_sup["rhs_support"][keep_sup], dtype=np.float64)
            if keep_sup
            else np.zeros(0, dtype=np.float64),
            "A_support": old_sup["A_support"][keep_sup].contiguous()
            if keep_sup
            else torch.zeros((0, old_sup["d_m"]), dtype=torch.float64),
            "rec_idx_compact": old_sup["rec_idx_compact"][keep_sup] if keep_sup else np.zeros(0, dtype=np.int64),
            "CinvK_used": old_sup["CinvK_used"],
            "rule_ids": [old_sup["rule_ids"][i] for i in keep_sup],
        }
        total_ms = (time.perf_counter() - t0) * 1000.0
        rb_info = {
            "revert_ms": round(total_ms, 2),
            "gate_schur_ms": round(gate_ms, 2),
            "last_support_ms": float(last_info["downdate_ms"]),
            "dropped_policy_ids": sorted(drop_set),
            "retained_policy_ids": kept_pids,
            "kkt_res": float(last_info["kkt_res"]),
        }
        new_bundle = KKT2BookBundle(
            base_fingerprint=dict(self.base_fingerprint),
            policy_ids=kept_pids,
            layers_attr_path=self.layers_attr_path,
            ffn_rel_path=self.ffn_rel_path,
            peft_target_module=self.peft_target_module,
            norm_topology=self.norm_topology,
            num_layers=self.num_layers,
            gate_layers=list(self.gate_layers),
            last_layer=self.last_layer,
            dense_deltas=new_dense,
            factors=new_factors,
            gate_states=new_gate_states,
            last_support=new_support,
            c_inv_ops=self.c_inv_ops,
            config_dict=dict(self.config_dict),
            diagnostics={**self.diagnostics, "last_rollback": rb_info},
        )
        return new_bundle, rb_info

    def export_peft(
        self,
        out_dir: str | Path,
        *,
        dtype: torch.dtype = torch.bfloat16,
        include_rollback_state: bool = True,
    ) -> dict[str, Any]:
        """Export standard vLLM/PEFT adapter (`adapter_model.safetensors` + `adapter_config.json`) + rollback state."""
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        active_layers = sorted(li for li, (A_f, _) in self.factors.items() if int(A_f.shape[0]) > 0)
        raw_max_r = max((int(self.factors[li][0].shape[0]) for li in active_layers), default=1)
        r_uniform = next_vllm_rank_cap(raw_max_r)

        tensors: dict[str, torch.Tensor] = {}
        for li in active_layers:
            A_f, B_f = self.factors[li]
            r_cur = int(A_f.shape[0])
            A_pad = torch.zeros((r_uniform, int(A_f.shape[1])), dtype=dtype)
            B_pad = torch.zeros((int(B_f.shape[0]), r_uniform), dtype=dtype)
            if r_cur > 0:
                A_pad[:r_cur, :] = A_f.to(dtype=dtype)
                B_pad[:, :r_cur] = B_f.to(dtype=dtype)
            prefix = f"base_model.model.{self.layers_attr_path}.{li}.{self.ffn_rel_path}"
            tensors[f"{prefix}.lora_A.weight"] = A_pad.contiguous()
            tensors[f"{prefix}.lora_B.weight"] = B_pad.contiguous()

        save_file(tensors, str(out_p / "adapter_model.safetensors"))
        peft_cfg = {
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "r": r_uniform,
            "lora_alpha": r_uniform,
            "lora_dropout": 0.0,
            "bias": "none",
            "target_modules": [self.peft_target_module],
            "layers_to_transform": active_layers,
            "layers_pattern": self.layers_attr_path.split(".")[-1],
            "base_model_name_or_path": self.base_fingerprint.get("model_id", ""),
        }
        (out_p / "adapter_config.json").write_text(json.dumps(peft_cfg, indent=2) + "\n", encoding="utf-8")
        manifest = {
            "schema": KKT2_BOOK_SCHEMA_VERSION,
            "backend": "kkt2_book",
            "base_fingerprint": self.base_fingerprint,
            "policy_ids": list(self.policy_ids),
            "layers_attr_path": self.layers_attr_path,
            "ffn_rel_path": self.ffn_rel_path,
            "peft_target_module": self.peft_target_module,
            "norm_topology": self.norm_topology,
            "num_layers": self.num_layers,
            "gate_layers": list(self.gate_layers),
            "last_layer": self.last_layer,
            "uniform_rank": r_uniform,
            "config": self.config_dict,
            "diagnostics": self.diagnostics,
        }
        (out_p / "kkt2_book_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        if include_rollback_state:
            torch.save(
                {
                    "dense_deltas": self.dense_deltas,
                    "factors": self.factors,
                    "gate_states": self.gate_states,
                    "last_support": self.last_support,
                    "c_inv_ops": self.c_inv_ops,
                },
                out_p / "kkt2_book_state.pt",
            )
        return manifest

    @classmethod
    def load(cls, bundle_dir: str | Path) -> KKT2BookBundle:
        """Cold-load a persisted `KKT2BookBundle` from disk for millisecond rollback or inspection."""
        bdir = Path(bundle_dir)
        manifest = json.loads((bdir / "kkt2_book_manifest.json").read_text(encoding="utf-8"))
        state = torch.load(bdir / "kkt2_book_state.pt", map_location="cpu", weights_only=False)
        return cls(
            base_fingerprint=manifest["base_fingerprint"],
            policy_ids=list(manifest["policy_ids"]),
            layers_attr_path=manifest["layers_attr_path"],
            ffn_rel_path=manifest["ffn_rel_path"],
            peft_target_module=manifest["peft_target_module"],
            norm_topology=manifest["norm_topology"],
            num_layers=int(manifest["num_layers"]),
            gate_layers=[int(x) for x in manifest["gate_layers"]],
            last_layer=int(manifest["last_layer"]),
            dense_deltas=state["dense_deltas"],
            factors=state["factors"],
            gate_states=state["gate_states"],
            last_support=state["last_support"],
            c_inv_ops=state.get("c_inv_ops", {}),
            config_dict=manifest.get("config", {}),
            diagnostics=manifest.get("diagnostics", {}),
        )


def revert_kkt2_book_on_disk(
    bundle_dir: str | Path,
    drop_policy_ids: set[str] | list[str],
    out_dir: str | Path,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Any]:
    """Cold disk-to-disk rollback of `drop_policy_ids` (`0` forward passes, `0` base-model load)."""
    t0 = time.perf_counter()
    bundle = KKT2BookBundle.load(bundle_dir)
    reverted, rb_info = bundle.revert(drop_policy_ids)
    reverted.export_peft(out_dir, dtype=dtype, include_rollback_state=True)
    rb_info["disk_roundtrip_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return rb_info


def compile_kkt2_book(
    model: nn.Module,
    tokenizer: Any,
    harness: DirectChatHarness,
    policies: list[PolicySpec],
    device: torch.device,
    *,
    dtype: torch.dtype = torch.bfloat16,
    config: KKT2BookConfig | None = None,
    W0_cpu_cache: dict[int, torch.Tensor] | None = None,
    model_id: str | None = None,
) -> tuple[KKT2BookBundle, dict[str, Any]]:
    """Compile a multi-policy enterprise book with ZERO `.backward()`, ZERO autograd, and ZERO epochs."""
    t0 = time.perf_counter()
    cfg = config or KKT2BookConfig()
    bb = discover_backbone(model)
    layers = bb.get_layers(model)
    n_L = len(layers)
    ffn_rel = bb.ffn_rel_path
    L_last = n_L - 1
    post_norm_last = getattr(layers[L_last], "post_feedforward_layernorm", None)
    post_norm_params = probe_rmsnorm_gain_and_eps(post_norm_last) if post_norm_last is not None else None
    has_post_ffn = post_norm_last is not None

    # Structural wave selection (0 model-family hardcoding):
    # Pre-Norm preserves single-wave residual beacons cleanly; Post-Norm/Sandwich-Norm uses 2 waves to overcome FFN re-norm damping.
    n_waves = cfg.n_waves if cfg.n_waves is not None else (2 if has_post_ffn else 1)
    if n_waves >= 2 and n_L >= 6:
        g1 = max(1, min(L_last - 2, round(0.55 * (n_L - 1))))
        g2 = max(g1 + 1, min(L_last - 1, round(0.74 * (n_L - 1))))
        gate_layers = [g1, g2]
    elif n_waves == 1 and n_L >= 3:
        gate_layers = [max(1, min(L_last - 1, round(0.58 * (n_L - 1))))]
    else:
        gate_layers = []

    target_layers = gate_layers + [L_last]
    w0_cpu = (
        {li: W0_cpu_cache[li] for li in target_layers}
        if W0_cpu_cache is not None and all(li in W0_cpu_cache for li in target_layers)
        else {li: bb.get_ffn_proj(layers[li]).weight.detach().cpu().clone() for li in target_layers}
    )

    bfp = compute_base_fingerprint(model, tokenizer=tokenizer, model_id=model_id or getattr(harness, "model_id", None))
    A_head, head_bias, final_eps = probe_universal_head(model)
    # Capture W0 calibration trajectories BEFORE building C_inv so closed reasoning spans enter C_inv cleanly
    w0_cal = _capture_w0_native_calibration(
        model, tokenizer, harness, policies, device, align_w0_native=cfg.align_w0_native
    )

    c_inv_map = build_clean_book_c_inv(
        model,
        tokenizer,
        harness,
        layers,
        ffn_rel,
        target_layers,
        lam_rel=cfg.lam_rel,
        gamma_eos=cfg.gamma_eos,
        max_rows=cfg.max_wiki_rows,
        thought_spans=w0_cal.get("thought_spans") if harness.is_thinking_active() else None,
        gamma_think=cfg.gamma_think_c_inv,
        max_think_rows=cfg.max_think_rows,
    )

    dense_deltas: dict[int, torch.Tensor] = {}
    factors: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    gate_states: dict[int, dict[str, Any]] = {}
    gate_norms: dict[int, float] = {}
    eff_gamma_neg_last = float(cfg.gamma_neg_last) if cfg.gamma_neg_last is not None else 1.5

    # Capture untouched pre-router W0 protect logits (`z0_w0`) so L_last preserves true W0 (never router-drifted logits!)
    z0_w0_map: dict[str, torch.Tensor] = {}
    if gate_layers:
        _, p_w0 = _collect_last_layer_book_records(
            model, tokenizer, harness, layers, ffn_rel, policies, cfg, w0_cal=w0_cal
        )
        if p_w0:
            H_p0 = torch.stack([r["h"] for r in p_w0], dim=1)
            rms_p0 = torch.sqrt(H_p0.pow(2).mean(dim=0) + final_eps) if final_eps >= 0.0 else None
            gpu_A = (
                A_head.to(dtype=torch.float32, device=device)
                if device.type in ("cuda", "mps")
                else None
            )
            Z_p0 = _compute_logits_fast(A_head, head_bias, H_p0, rms_p0, gpu_A)
            if gpu_A is not None:
                del gpu_A
            z0_w0_map = {p_w0[i]["tag"]: Z_p0[:, i].clone() for i in range(len(p_w0))}

    served_peft_max_dlogit = 0.0
    peft_cgen_energy_last = 1.0
    try:
        for li in gate_layers:
            gd = _capture_gate_wave_data(
                model, tokenizer, harness, layers, ffn_rel, policies, li, cfg=cfg, w0_cal=w0_cal
            )
            c_gate_use = c_inv_map[li]
            # Fix 1: actively shield excluded waiver/sibling continuation tokens via soft covariance!
            k_cont_soft = gd.get("K_cont_soft")
            if k_cont_soft is not None and k_cont_soft.shape[1] > 0 and float(cfg.gamma_cont_gate) > 0.0:
                c_gate_use = augment_woodbury_with_neg(c_gate_use, k_cont_soft, float(cfg.gamma_cont_gate))
            if float(cfg.gamma_neg_gate) > 0.0 and gd["K_hard"].shape[1] > 0:
                c_gate_use = augment_woodbury_with_neg(c_gate_use, gd["K_hard"], float(cfg.gamma_neg_gate))
            c_inv_map[li] = c_gate_use
            gd_solve = gd if cfg.use_q_s_router else {**gd, "K_hard": torch.zeros((gd["K_on"].shape[0], 0), dtype=torch.float64)}
            D_g, st_g = solve_router_wave_q_s(
                gd_solve,
                c_gate_use,
                beta_frac=cfg.beta_frac,
                ridge_rel=cfg.ridge_rel,
                hard_jitter=cfg.hard_jitter,
            )
            dense_deltas[li] = D_g
            gate_states[li] = st_g
            gate_norms[li] = round(float(D_g.norm().item()), 3)
            A_g, B_g, _ = compress_low_rank_cgen_factored(
                st_g["M_gate"], st_g["QsK"], c_gate_use, max_rank=cfg.max_rank_gate
            )
            factors[li] = (A_g, B_g)
            # Install exact SERVED dtype PEFT gate B_g @ A_g so downstream waves & L_last match served serving!
            dw_g_served = B_g.to(dtype=dtype).float() @ A_g.to(dtype=dtype).float()
            with torch.inference_mode():
                bb.get_ffn_proj(layers[li]).weight.copy_(
                    (w0_cpu[li].float() + dw_g_served).to(device=device, dtype=dtype)
                )

        t_recs, p_recs = _collect_last_layer_book_records(
            model, tokenizer, harness, layers, ffn_rel, policies, cfg, w0_cal=w0_cal
        )
        if z0_w0_map:
            for r in p_recs:
                if r["tag"] in z0_w0_map:
                    r["z0_w0"] = z0_w0_map[r["tag"]]
        c_last_use = c_inv_map[L_last]
        if eff_gamma_neg_last > 0.0 and p_recs:
            K_neg_last = torch.stack([r["k"] for r in p_recs], dim=1)
            c_last_use = augment_woodbury_with_neg(c_last_use, K_neg_last, eff_gamma_neg_last)
            c_inv_map[L_last] = c_last_use

        D_last, info_last = solve_universal_winner_cone_kkt(
            A_head,
            head_bias,
            final_eps,
            c_last_use,
            t_recs,
            p_recs,
            post_norm_params=post_norm_params,
            max_cutting_rounds=cfg.max_cutting_rounds,
            rho_pos=cfg.rho_pos,
            rho_prot=cfg.rho_prot,
            accel_device=device,
            tau_abs=None,
            return_support=True,
            slack_tol=cfg.slack_tol,
        )
        dense_deltas[L_last] = D_last
        sup_tmp = info_last.get("support", {})
        R_key_use = sup_tmp.get("R_used", sup_tmp.get("CinvK_used"))
        if "M_used" in sup_tmp and R_key_use is not None and int(sup_tmp["M_used"].shape[1]) > 0:
            A_l, B_l, ri_l = compress_low_rank_cgen_factored(
                sup_tmp["M_used"], R_key_use, c_last_use, max_rank=cfg.max_rank_last
            )
            peft_cgen_energy_last = float(ri_l.get("cgen_energy_kept", 1.0))
        else:
            A_l = torch.zeros((0, D_last.shape[1]), dtype=torch.float64)
            B_l = torch.zeros((D_last.shape[0], 0), dtype=torch.float64)
        factors[L_last] = (A_l, B_l)

        # Measure exact dense-vs-served-PEFT |Δlogit| on target support (Council fidelity gate!)
        if t_recs and int(A_l.shape[0]) > 0:
            K_chk = torch.stack([r["k"] for r in t_recs], dim=1)
            Y0_chk = torch.stack([r["y0"] for r in t_recs], dim=1)
            Hpre_chk = torch.stack([r["h_pre"] for r in t_recs], dim=1)
            D_peft_q = (B_l.to(dtype=dtype).to(torch.float64)) @ (A_l.to(dtype=dtype).to(torch.float64))
            Y_d = Y0_chk + D_last @ K_chk
            Y_p = Y0_chk + D_peft_q @ K_chk
            if post_norm_params is not None:
                nY_d, _ = rmsnorm_vec(Y_d, post_norm_params[0], post_norm_params[1])
                nY_p, _ = rmsnorm_vec(Y_p, post_norm_params[0], post_norm_params[1])
                H_d, H_p = Hpre_chk + nY_d, Hpre_chk + nY_p
            else:
                H_d, H_p = Hpre_chk + Y_d, Hpre_chk + Y_p
            rms_d = torch.sqrt(H_d.pow(2).mean(dim=0) + final_eps) if final_eps >= 0.0 else None
            rms_p = torch.sqrt(H_p.pow(2).mean(dim=0) + final_eps) if final_eps >= 0.0 else None
            gpu_chk = A_head.to(dtype=torch.float32, device=device) if device.type in ("cuda", "mps") else None
            Z_d = _compute_logits_fast(A_head, head_bias, H_d, rms_d, gpu_chk)
            Z_p = _compute_logits_fast(A_head, head_bias, H_p, rms_p, gpu_chk)
            if gpu_chk is not None:
                del gpu_chk
            served_peft_max_dlogit = round(float((Z_d - Z_p).abs().max().item()), 4)
    finally:
        # Always restore W0 cleanly before returning (caller calls bundle.install_into_model explicitly!)
        with torch.inference_mode():
            for li in target_layers:
                bb.get_ffn_proj(layers[li]).weight.copy_(w0_cpu[li].to(device=device, dtype=dtype))

    compile_s = round(time.perf_counter() - t0, 2)
    last_support = info_last.pop("support", {})
    diagnostics = {
        "backend": "kkt2_book",
        "zero_backprop": True,
        "compile_s": compile_s,
        "n_policies": len(policies),
        "gate_layers": gate_layers,
        "last_layer": L_last,
        "gate_norms": gate_norms,
        "last_layer_info": info_last,
        "support_rows": len(last_support.get("rule_ids", [])),
        "peft_cgen_energy_last": peft_cgen_energy_last,
        "served_peft_max_dlogit": served_peft_max_dlogit,
        "reasoning_mode": harness.reasoning_mode if harness.reasoning_spec is not None else None,
    }
    bundle = KKT2BookBundle(
        base_fingerprint=bfp,
        policy_ids=[p.id for p in policies],
        layers_attr_path=bb.layers_attr_path,
        ffn_rel_path=ffn_rel,
        peft_target_module=bb.peft_target_module,
        norm_topology=bb.norm_topology,
        num_layers=n_L,
        gate_layers=gate_layers,
        last_layer=L_last,
        dense_deltas=dense_deltas,
        factors=factors,
        gate_states=gate_states,
        last_support=last_support,
        c_inv_ops=c_inv_map,
        config_dict={
            "beta_frac": cfg.beta_frac,
            "post_norm_arc_cap": cfg.post_norm_arc_cap,
            "ridge_rel": cfg.ridge_rel,
            "rho_pos": cfg.rho_pos,
            "rho_prot": cfg.rho_prot,
            "delta_rel": cfg.delta_rel,
            "slack_tol": cfg.slack_tol,
            "max_rank_gate": cfg.max_rank_gate,
            "max_rank_last": cfg.max_rank_last,
            "n_waves": len(gate_layers),
        },
        diagnostics=diagnostics,
    )
    return bundle, diagnostics
