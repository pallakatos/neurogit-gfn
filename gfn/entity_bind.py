"""Universal Zero-Backprop Adaptive Relay `KV-SubjectBind` (`gfn.entity_bind`).

Solves novel-entity / unseen-subject full-reply edits with ZERO `.backward()`, ZERO epochs, and ZERO
architecture-name hardcoding:
  1. **Native Subject-Copy Head Discovery:** runs short forward passes with `output_attentions=True` to
     automatically discover the late attention head `(L_read, h*)` that naturally attends to the question's
     entity while ignoring Turn-1 entity tokens during Turn-2 topic switches (`ON_min - 2.5 * Turn2_max`).
  2. **Exact K/V-Decoupled Rank-1 Subject-Head Stealing at `L_bind = L_read - 1`:**
     - Key-steal component `delta_K in row(M_k)` copies the dominant attended subword's native key onto the
       causally complete entity-end token `ep[-1]` with exact inverse RoPE and per-head `k_norm` inversion.
     - Orthogonal Value payload `delta_V in ker(M_k)` uses the top right singular vector of the head's
       projected Value-Output transfer operator `W_o^{(h*)} W_v^{(g*)} diag(g_in)`.
     - Closed-form Post-Norm inversion whenever `post_feedforward_layernorm` is present.
  3. **Optional Context-Invariant Early Lexical Relay (`L_lex`):**
     For long coding-agent system prompts, stamps an early (~11% depth) Rank-1 relay beacon with adaptive
     gain so `L_bind` fires consistently across both short chat prompts and 3,000+ token agent prompts.
  4. **Generic Edit-Distance-1/2 + Same-Suffix + Same-Prefix Purity Gate:**
     Synthesizes neutral near-neighbor distractors directly from the tokenizer/orthography (zero peeking at
     evaluation words) so the gate fires strictly on the full entity span.
"""

from __future__ import annotations

import math
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from gfn.cgen import (
    GENERIC_LONG_PREAMBLE_A,
    GENERIC_LONG_PREAMBLE_B,
    GENERIC_LONG_TOOL_PREAMBLE,
    WoodburyOp,
    apply_c_inv_cols,
    build_c_inv_woodbury,
)
from gfn.span_data import _render_chat_ids
from gfn.winner_cone import capture_last_layer_universal, probe_rmsnorm_gain_and_eps


def extract_attn_qkv_o(attn_mod: nn.Module, cfg: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, int]:
    """Architecture-agnostic extraction of `(Wk [n_kv*hd, d], Wv [n_kv*hd, d], Wo [d, n_q*hd], n_q, n_kv, hd)`.

    Supports both separate `k_proj`/`v_proj`/`o_proj` projections and fused `qkv_proj` modules.
    """
    n_q = int(getattr(cfg, "num_attention_heads", 0))
    n_kv = int(getattr(cfg, "num_key_value_heads", n_q))
    o_proj = getattr(attn_mod, "o_proj", getattr(attn_mod, "dense", None))
    if o_proj is None:
        raise RuntimeError(f"Unsupported attention module (missing o_proj/dense): {type(attn_mod).__name__}")
    Wo = o_proj.weight.detach().cpu().to(torch.float64)
    hd = int(getattr(attn_mod, "head_dim", Wo.shape[1] // max(1, n_q)))

    if hasattr(attn_mod, "k_proj") and hasattr(attn_mod, "v_proj"):
        Wk = attn_mod.k_proj.weight.detach().cpu().to(torch.float64)
        Wv = attn_mod.v_proj.weight.detach().cpu().to(torch.float64)
    elif hasattr(attn_mod, "qkv_proj"):
        W_qkv = attn_mod.qkv_proj.weight.detach().cpu().to(torch.float64)
        q_dim, kv_dim = n_q * hd, n_kv * hd
        Wk = W_qkv[q_dim : q_dim + kv_dim, :]
        Wv = W_qkv[q_dim + kv_dim : q_dim + 2 * kv_dim, :]
    else:
        raise RuntimeError(f"Unsupported attention module layout: {type(attn_mod).__name__}")
    return Wk, Wv, Wo, n_q, n_kv, hd


def _extract_attn_q_weight(attn_mod: nn.Module, n_q: int, hd: int) -> torch.Tensor | None:
    """Architecture-agnostic extraction of `Wq [n_q*hd, d]` (separate `q_proj` or fused `qkv_proj`)."""
    if hasattr(attn_mod, "q_proj"):
        return attn_mod.q_proj.weight.detach().cpu().to(torch.float64)
    if hasattr(attn_mod, "qkv_proj"):
        return attn_mod.qkv_proj.weight.detach().cpu().to(torch.float64)[: n_q * hd, :]
    return None


def get_rope_theta_adaptive(model: nn.Module, layer_idx: int) -> float:
    cfg = model.config
    layer_types = getattr(cfg, "layer_types", None)
    if isinstance(layer_types, list) and layer_idx < len(layer_types):
        if layer_types[layer_idx] == "sliding_attention":
            return float(getattr(cfg, "rope_local_base_freq", 10000.0))
    return float(getattr(cfg, "rope_theta", 10000.0))


def apply_rope_shift_half_rotated(v: torch.Tensor, delta_pos: int, rope_theta: float = 10000.0) -> torch.Tensor:
    if delta_pos == 0:
        return v
    hd = int(v.numel())
    half = hd // 2
    idx = torch.arange(0, hd, 2, dtype=torch.float64)
    inv_freq = 1.0 / (rope_theta ** (idx / float(hd)))
    angles = float(delta_pos) * inv_freq
    cos_a, sin_a = torch.cos(angles), torch.sin(angles)
    x1, x2 = v[:half], v[half:]
    return torch.cat([x1 * cos_a - x2 * sin_a, x2 * cos_a + x1 * sin_a], dim=0)


def find_entity_token_positions(tokenizer: Any, seq_ids: list[int], entity_word: str) -> list[int]:
    """Find the exact contiguous token span of `entity_word` (case/space variants) inside `seq_ids`."""
    candidates: list[list[int]] = []
    for variant in {
        entity_word,
        entity_word.lower(),
        entity_word.capitalize(),
        " " + entity_word,
        " " + entity_word.lower(),
        " " + entity_word.capitalize(),
    }:
        ids = [int(x) for x in tokenizer.encode(variant, add_special_tokens=False)]
        if ids and ids not in candidates:
            candidates.append(ids)
    candidates.sort(key=len, reverse=True)
    for start in range(len(seq_ids) - 1, -1, -1):
        for pat in candidates:
            pat_len = len(pat)
            if start + pat_len <= len(seq_ids) and seq_ids[start : start + pat_len] == pat:
                return list(range(start, start + pat_len))
    toks = [str(tokenizer.decode([tid])) for tid in seq_ids]
    low_e = entity_word.lower()
    joined = ""
    spans: list[tuple[int, int, int]] = []
    for i, t in enumerate(toks):
        s = len(joined)
        joined += t
        spans.append((s, len(joined), i))
    pos_char = joined.lower().rfind(low_e)
    if pos_char >= 0:
        end_char = pos_char + len(low_e)
        return [i for (s, e, i) in spans if e > pos_char and s < end_char]
    return []


def synthesize_generic_near_neighbors(tokenizer: Any, entity_word: str) -> tuple[list[str], list[str]]:
    """100% generic edit-distance-1/2 + tokenizer subword near-neighbor distractors."""
    e_low = entity_word.lower()
    first_ch = e_low[0] if e_low else "a"
    same_suf: list[str] = []

    consonants = [c for c in ("m", "p", "v", "n", "k", "f", "b") if c != first_ch]
    if len(e_low) >= 4:
        for c in consonants[:3]:
            for w in (c + e_low[1:], c + "l" + e_low[2:]):
                if w != e_low and w not in same_suf:
                    same_suf.extend([w, w.capitalize()])

    ids_sp = [int(x) for x in tokenizer.encode(" " + e_low, add_special_tokens=False)]
    if len(ids_sp) >= 3:
        suf_str = str(tokenizer.decode(ids_sp[-2:])).lstrip()
    elif len(ids_sp) == 2:
        suf_str = str(tokenizer.decode([ids_sp[-1]])).lstrip()
    else:
        suf_str = e_low[max(1, len(e_low) // 2) :]
    onsets = [p for p in ("bram", "trel", "glor", "crax", "velm") if not p.startswith(first_ch)][:3]
    for p in onsets:
        cand = p[: max(2, len(e_low) - len(suf_str))] + suf_str
        if cand.lower() != e_low and cand not in same_suf:
            same_suf.extend([cand, cand.capitalize()])

    pref_short = str(tokenizer.decode([ids_sp[0]])).lstrip() if len(ids_sp) >= 2 else e_low[: max(2, len(e_low) // 2)]
    pref_deep = e_low[: max(3, len(e_low) - 2)]
    same_pref: list[str] = []
    for base_p, tails in [(pref_deep, ("ax", "on", "ar", "el")), (pref_short, ("tar", "ven", "dox"))]:
        for tl in tails:
            cand = base_p + tl
            if cand.lower() != e_low and cand not in same_pref:
                same_pref.extend([cand, cand.capitalize()])
    return same_suf, same_pref


def invert_postnorm_delta_closed_form(
    y0: torch.Tensor,
    target_shift: torch.Tensor,
    g_post: torch.Tensor,
    eps_post: float,
    max_norm_ratio: float = 10.0,
) -> torch.Tensor:
    """Closed-form inversion of `RMSNorm_post(y0 + delta) - RMSNorm_post(y0) ≈ target_shift`."""
    r0 = math.sqrt(float(y0.pow(2).mean().item()) + eps_post)
    z0 = (y0 / r0) * g_post
    z_tgt = z0 + target_shift
    u = z_tgt / g_post.clamp(min=0.05)
    r_u = math.sqrt(float(u.pow(2).mean().item()) + eps_post)
    y_new = (u / r_u) * r0
    delta = y_new - y0
    max_d = max_norm_ratio * float(y0.norm().item())
    dn = float(delta.norm().item())
    if dn > max_d > 0:
        delta = delta * (max_d / dn)
    return delta


def _fit_entity_purity_gate(
    model: nn.Module,
    tokenizer: Any,
    layers: list[Any],
    ffn_rel: str,
    li: int,
    c_inv_op: WoodburyOp,
    on_seqs_eps: list[tuple[list[int], list[int]]],
    off_plain_seqs: list[list[int]],
    hard_neg_seqs: list[tuple[list[int], str]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    dev = next(model.parameters()).device
    dm = layers[li].get_submodule(ffn_rel)

    def _cap(sids: list[int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cap: dict[str, torch.Tensor] = {}

        def _dh(_m: Any, inp: Any, out: Any) -> None:
            cap["k"] = inp[0].detach()[0].cpu().to(torch.float64)
            cap["y0"] = out.detach()[0].cpu().to(torch.float64)

        def _lh(_m: Any, _inp: Any, out: Any) -> None:
            h = out[0] if isinstance(out, tuple) else out
            cap["h"] = h.detach()[0].cpu().to(torch.float64)

        h1 = dm.register_forward_hook(_dh)
        h2 = layers[li].register_forward_hook(_lh)
        try:
            with torch.inference_mode():
                model(input_ids=torch.tensor([sids], dtype=torch.long, device=dev), use_cache=False)
        finally:
            h1.remove()
            h2.remove()
        return cap["k"], cap["y0"], cap["h"]

    k_pos, y0_pos, h_pos, k_hard, k_bg_short, k_bg_long = [], [], [], [], [], []
    for s_on, ep in on_seqs_eps:
        if not ep:
            continue
        Ks, Ys, Hs = _cap(s_on)
        k_pos.append(Ks[ep[-1]])
        y0_pos.append(Ys[ep[-1]])
        h_pos.append(Hs[ep[-1]])
        bg_dst = k_bg_long if len(s_on) > 128 else k_bg_short
        step_bg = max(1, len(s_on) // 48) if len(s_on) > 128 else 1
        for ti in range(0, len(s_on), step_bg):
            if ti not in ep:
                bg_dst.append(Ks[ti])
    for s_off in off_plain_seqs:
        Ko, _, _ = _cap(s_off)
        for ti in range(len(s_off)):
            k_bg_short.append(Ko[ti])
    for s_hn, w_hn in hard_neg_seqs:
        Kh, _, _ = _cap(s_hn)
        ep_h = find_entity_token_positions(tokenizer, s_hn, w_hn)
        if ep_h:
            k_hard.append(Kh[ep_h[-1]])
        bg_dst = k_bg_long if len(s_hn) > 128 else k_bg_short
        step_bg = max(1, len(s_hn) // 48) if len(s_hn) > 128 else 1
        for ti in range(0, len(s_hn), step_bg):
            bg_dst.append(Kh[ti])

    K_p = torch.stack(k_pos, dim=1)
    bg_parts: list[torch.Tensor] = []
    if k_bg_short:
        Kb_s = torch.stack(k_bg_short, dim=1)
        bg_parts.append(Kb_s[:, torch.linspace(0, Kb_s.shape[1] - 1, steps=min(120, Kb_s.shape[1])).long()])
    if k_bg_long:
        Kb_l = torch.stack(k_bg_long, dim=1)
        bg_parts.append(Kb_l[:, torch.linspace(0, Kb_l.shape[1] - 1, steps=min(48, Kb_l.shape[1])).long()])
    K_bg_sub = torch.cat(bg_parts, dim=1) if bg_parts else torch.empty((K_p.shape[0], 0), dtype=torch.float64)
    if k_hard:
        K_h = torch.stack(k_hard, dim=1)
        K_all = torch.cat([K_p, K_h, K_bg_sub], dim=1)
        y_g = torch.cat(
            [torch.ones(K_p.shape[1], dtype=torch.float64), torch.zeros(K_h.shape[1] + K_bg_sub.shape[1], dtype=torch.float64)]
        )
        reg_d = torch.cat(
            [
                torch.full((K_p.shape[1],), 1e-2, dtype=torch.float64),
                torch.full((K_h.shape[1],), 5e-3, dtype=torch.float64),
                torch.full((K_bg_sub.shape[1],), 0.25, dtype=torch.float64),
            ]
        )
    else:
        K_h = torch.empty((K_p.shape[0], 0), dtype=torch.float64)
        K_all = torch.cat([K_p, K_bg_sub], dim=1)
        y_g = torch.cat([torch.ones(K_p.shape[1], dtype=torch.float64), torch.zeros(K_bg_sub.shape[1], dtype=torch.float64)])
        reg_d = torch.cat(
            [torch.full((K_p.shape[1],), 1e-2, dtype=torch.float64), torch.full((K_bg_sub.shape[1],), 0.25, dtype=torch.float64)]
        )

    Cinv_K = apply_c_inv_cols(K_all, c_inv_op)
    G_g = K_all.T @ Cinv_K
    w_g = torch.linalg.solve(0.5 * (G_g + G_g.T) + torch.diag(reg_d), y_g)
    a_in = Cinv_K @ w_g
    pos_r = float((a_in @ K_p).mean().item())
    a_in = a_in / max(1e-8, pos_r)
    hard_leak = float((a_in @ K_h).abs().max().item()) if K_h.shape[1] > 0 else 0.0
    return a_in, torch.stack(y0_pos, dim=0).mean(dim=0), torch.stack(h_pos, dim=0).mean(dim=0), hard_leak


def compute_adaptive_relay_kv_subjectbind(
    model: nn.Module,
    tokenizer: Any,
    layers: list[Any],
    ffn_rel: str,
    entity_word: str,
    reply_text: str,
    *,
    enable_long_relay: bool = True,
    base_fingerprint_composite: str = "",
    cache_dir: Any = None,
) -> tuple[dict[int, tuple[torch.Tensor, torch.Tensor]], dict[str, Any]]:
    """Universal Zero-Backprop Adaptive Relay `KV-SubjectBind`.

    Returns `({layer_idx: (A_1xDff, B_Doutx1)}, diagnostics)` where every bind layer is exact Rank-1.
    Returns `({}, {"enabled": False, ...})` cleanly if the model lacks accessible attention heads (e.g. toy MLP).
    """
    t0 = time.perf_counter()
    dev = next(model.parameters()).device
    n_L = len(layers)
    orig_dt = next(model.parameters()).dtype

    # Guard for minimal/toy architectures without `self_attn` or with < 4 layers
    if n_L < 4 or not hasattr(layers[-1], "self_attn"):
        return {}, {"enabled": False, "reason": "no_attention_layers_or_shallow_backbone"}

    prev_attn_impl = getattr(model.config, "_attn_implementation", None)
    if hasattr(model, "set_attn_implementation"):
        try:
            model.set_attn_implementation("eager")
        except Exception:
            pass
    try:
        model.config._attn_implementation = "eager"
    except Exception:
        pass

    lo, ca = entity_word.lower(), entity_word.capitalize()
    # Clean canonical question hull (disjoint from evaluation paraphrases, no trailing colon distortion)
    on_fit_msgs = [
        [{"role": "user", "content": f"do you know what is {lo}?"}],
        [{"role": "user", "content": f"What is {lo}?"}],
        [{"role": "user", "content": f"Tell me about {ca}."}],
        [{"role": "user", "content": f"Define {ca}."}],
        [{"role": "user", "content": f"Explain {ca}."}],
        [{"role": "user", "content": f"Describe {ca}."}],
    ]
    on_val_short_msgs: list[list[dict[str, str]]] = [
        [{"role": "user", "content": f"Give a short overview of {ca}."}],
        [{"role": "user", "content": f"Explain {lo} in one sentence."}],
    ]
    on_val_long_seq: list[int] | None = (
        _render_chat_ids(tokenizer, [{"role": "system", "content": GENERIC_LONG_PREAMBLE_B}, {"role": "user", "content": f"What is {lo}?"}])
        if enable_long_relay
        else None
    )
    t2_msgs = [
        [
            {"role": "user", "content": f"What is {entity_word.lower()}?"},
            {"role": "assistant", "content": reply_text},
            {"role": "user", "content": "What is docker?"},
        ],
        [
            {"role": "user", "content": f"Tell me about {entity_word.capitalize()}."},
            {"role": "assistant", "content": reply_text},
            {"role": "user", "content": "What is the capital of France?"},
        ],
    ]
    same_suf, same_pref = synthesize_generic_near_neighbors(tokenizer, entity_word)

    on_fit_seqs = [_render_chat_ids(tokenizer, m) for m in on_fit_msgs]
    on_val_seqs = [_render_chat_ids(tokenizer, m) for m in on_val_short_msgs]
    t2_seqs = [_render_chat_ids(tokenizer, m) for m in t2_msgs]
    on_fit_eps = [find_entity_token_positions(tokenizer, s, entity_word) for s in on_fit_seqs]
    t2_eps = [find_entity_token_positions(tokenizer, s, entity_word) for s in t2_seqs]
    on_fit_pairs = [(s, ep) for s, ep in zip(on_fit_seqs, on_fit_eps, strict=True) if ep]
    if len(on_fit_pairs) < 2:
        return {}, {"enabled": False, "reason": "entity_span_not_found_in_templates"}

    on_atts: list[list[torch.Tensor]] = []
    t2_atts: list[list[torch.Tensor]] = []
    try:
        with torch.inference_mode():
            for s, _ep in on_fit_pairs[:4]:
                out = model(input_ids=torch.tensor([s], dtype=torch.long, device=dev), use_cache=False, output_attentions=True)
                if not getattr(out, "attentions", None):
                    return {}, {"enabled": False, "reason": "output_attentions_unavailable"}
                on_atts.append([a[0, :, -1, :].cpu() for a in out.attentions])
            for s in t2_seqs:
                out = model(input_ids=torch.tensor([s], dtype=torch.long, device=dev), use_cache=False, output_attentions=True)
                t2_atts.append([a[0, :, -1, :].cpu() for a in out.attentions])
    finally:
        if prev_attn_impl is not None:
            try:
                model.config._attn_implementation = prev_attn_impl
            except Exception:
                pass
            if hasattr(model, "set_attn_implementation"):
                try:
                    model.set_attn_implementation(prev_attn_impl)
                except Exception:
                    pass

    n_H = int(on_atts[0][0].shape[0])
    head_cands: list[tuple[float, int, int, float, float, int]] = []
    min_ep_len = min(len(ep) for _s, ep in on_fit_pairs[: len(on_atts)])
    for li in range(max(3, n_L // 3), n_L):
        for hi in range(n_H):
            on_span = [float(on_atts[i][li][hi, on_fit_pairs[i][1]].sum().item()) for i in range(len(on_atts))]
            t2_span = [
                float(t2_atts[i][li][hi, t2_eps[i]].sum().item()) if t2_eps[i] else 0.0 for i in range(len(t2_seqs))
            ]
            sc = min(on_span) - 2.5 * max(t2_span)
            dom_rel = int(
                torch.tensor(
                    [sum(float(on_atts[i][li][hi, on_fit_pairs[i][1][k]].item()) for i in range(len(on_atts))) for k in range(min_ep_len)]
                ).argmax().item()
            )
            head_cands.append((sc, li, hi, min(on_span), max(t2_span), dom_rel))
    head_cands.sort(reverse=True)

    seen_L: set[int] = set()
    top_read: list[tuple[int, int, float, float, int]] = []
    head_selectivity: dict[tuple[int, int], tuple[float, float, float]] = {}
    for sc_h, li, hi, mn_o, mx_t2, dom_rel in head_cands:
        head_selectivity[(li, hi)] = (float(sc_h), float(mn_o), float(mx_t2))
        if li in seen_L or li < 4:
            continue
        seen_L.add(li)
        top_read.append((li, hi, mn_o, mx_t2, dom_rel))
        if len(top_read) >= 3:
            break
    if not top_read:
        return {}, {"enabled": False, "reason": "no_candidate_subject_heads"}

    L_lex = max(2, min(4, int(round(0.11 * n_L))))
    needed_L = sorted({L_lex} | {lr - 1 for (lr, _, _, _, _) in top_read})
    c_gen_map = build_c_inv_woodbury(
        model,
        tokenizer,
        layers,
        ffn_rel,
        needed_L,
        lam_rel=0.08,
        include_ctx_shifts=False,
        base_fingerprint_composite=base_fingerprint_composite,
        cache_dir=cache_dir,
    )

    off_plain_msgs = [
        [{"role": "user", "content": "What is git?"}],
        [{"role": "user", "content": "What is Linux?"}],
        [{"role": "user", "content": "What is the capital of France?"}],
        [{"role": "user", "content": "which ones?"}],
        [{"role": "user", "content": "do you know what is blargfoo?"}],
        [{"role": "user", "content": "What is Quuxbar?"}],
    ]
    hard_neg_pairs: list[tuple[list[dict[str, str]], str]] = []
    for idx_w, w in enumerate(same_suf[:12]):
        hard_neg_pairs.append(
            ([{"role": "user", "content": f"do you know what is {w}?" if idx_w % 2 == 0 else f"What is {w}?"}], w)
        )
    for w in same_pref[:8]:
        hard_neg_pairs.append(([{"role": "user", "content": f"What is {w}?"}], w))

    off_plain_seqs = [_render_chat_ids(tokenizer, m) for m in off_plain_msgs]
    hard_neg_seqs = [(_render_chat_ids(tokenizer, m), w) for m, w in hard_neg_pairs]
    eval_off_seqs = off_plain_seqs[:4] + [s for s, _ in hard_neg_seqs[:6]] + [s for s, _ in hard_neg_seqs[12:16]]

    def _cap_last_k(seq_list: list[list[int]]) -> list[torch.Tensor]:
        return [capture_last_layer_universal(model, layers, ffn_rel, s, [len(s) - 1])[0][:, 0] for s in seq_list]

    # Capture CLEAN W0 baseline BEFORE installing any early relay!
    base_k_val = _cap_last_k(on_val_seqs)
    base_k_t2 = _cap_last_k(t2_seqs)
    base_k_off = _cap_last_k(eval_off_seqs)

    # Optional context-invariant early lexical relay at L_lex (early layer is already context-invariant -> fit on clean short pairs!)
    ab_relay: tuple[torch.Tensor, torch.Tensor] | None = None
    w_lex_orig = layers[L_lex].get_submodule(ffn_rel).weight.detach().clone()
    relay_info: dict[str, Any] = {"enabled": False}
    long_fit_pairs: list[tuple[list[int], list[int]]] = []
    long_hard_neg_seqs: list[tuple[list[int], str]] = []
    if enable_long_relay:
        a_lex, y0_lex, h_lex, leak_lex = _fit_entity_purity_gate(
            model, tokenizer, layers, ffn_rel, L_lex, c_gen_map[L_lex], on_fit_pairs, off_plain_seqs, hard_neg_seqs
        )
        L_tgt_b = top_read[0][0] - 1
        mlp_b = getattr(layers[L_tgt_b], "mlp", None)
        up_mod = (
            getattr(mlp_b, "up_proj", getattr(mlp_b, "gate_up_proj", getattr(mlp_b, "w3", None)))
            if mlp_b is not None
            else None
        )
        if up_mod is not None and hasattr(up_mod, "weight"):
            W_up = up_mod.weight.detach().cpu().to(torch.float64)
            _, _, Vh_up = torch.linalg.svd(W_up[: min(256, W_up.shape[0]), :], full_matrices=False)
            u_rel = Vh_up[0] / max(1e-8, float(Vh_up[0].norm().item()))
            post_lex = getattr(layers[L_lex], "post_feedforward_layernorm", None)
            if post_lex is not None:
                gp_l, ep_l = probe_rmsnorm_gain_and_eps(post_lex)
                r0_l = math.sqrt(float(y0_lex.pow(2).mean().item()) + ep_l)
                z0_l = float(((y0_lex / r0_l) * gp_l).norm().item())
                v_rel = invert_postnorm_delta_closed_form(y0_lex, (1.0 * z0_l) * u_rel, gp_l, ep_l, max_norm_ratio=8.0)
            else:
                v_rel = (0.75 * float(h_lex.norm().item())) * u_rel
            # Self-check L_lex purity against clean W0 baseline
            chosen_rel = None
            for rel_scale in (1.0, 0.65, 0.4, 0.25):
                vr_try = v_rel * rel_scale
                dw_r = torch.outer(vr_try, a_lex)
                with torch.inference_mode():
                    layers[L_lex].get_submodule(ffn_rel).weight.copy_((w_lex_orig.float() + dw_r.float().to(dev)).to(orig_dt))
                    kt2_l = _cap_last_k(t2_seqs)
                    kof_l = _cap_last_k(eval_off_seqs[:6])
                t2_l = max(float((kn - kb).norm().item() / max(1e-6, kb.norm().item())) for kn, kb in zip(kt2_l, base_k_t2, strict=True))
                of_l = max(float((kn - kb).norm().item() / max(1e-6, kb.norm().item())) for kn, kb in zip(kof_l, base_k_off[:6], strict=True))
                if t2_l <= 0.06 and of_l <= 0.03:
                    chosen_rel = (vr_try, dw_r, t2_l, of_l)
                    break
            if chosen_rel is not None:
                v_rel, dw_r, t2_l, of_l = chosen_rel
                ab_relay = (a_lex.unsqueeze(0), v_rel.unsqueeze(1))
                relay_info = {
                    "enabled": True,
                    "L_lex": L_lex,
                    "leak_lex": round(leak_lex, 4),
                    "lex_t2_shift": round(t2_l, 4),
                    "lex_off_shift": round(of_l, 4),
                    "dw_fro": round(float(dw_r.norm().item()), 3),
                }
            else:
                with torch.inference_mode():
                    layers[L_lex].get_submodule(ffn_rel).weight.copy_(w_lex_orig)
        # Capture long-preamble positives (generic + tool preamble) + matched near-neighbors AFTER installing L_lex
        for long_sys in (GENERIC_LONG_PREAMBLE_A, GENERIC_LONG_TOOL_PREAMBLE):
            s_lp = _render_chat_ids(tokenizer, [{"role": "system", "content": long_sys}, {"role": "user", "content": f"What is {lo}?"}])
            ep_lp = find_entity_token_positions(tokenizer, s_lp, entity_word)
            if ep_lp:
                long_fit_pairs.append((s_lp, ep_lp))
            w_ln = same_suf[0] if same_suf else "blargfoo"
            s_ln = _render_chat_ids(tokenizer, [{"role": "system", "content": long_sys}, {"role": "user", "content": f"What is {w_ln}?"}])
            long_hard_neg_seqs.append((s_ln, w_ln))
        hard_neg_all = hard_neg_seqs + long_hard_neg_seqs
        on_fit_pairs_bind = on_fit_pairs + long_fit_pairs
    else:
        hard_neg_all = hard_neg_seqs
        on_fit_pairs_bind = on_fit_pairs

    layer_candidates: list[tuple[float, int, tuple[torch.Tensor, torch.Tensor], dict[str, Any]]] = []

    try:
        for L_read, h_idx, _mn_o, _mx_t2, dom_rel in top_read:
            L_bind = L_read - 1
            attn_r = layers[L_read].self_attn
            Wk, Wv, Wo, n_q, n_kv, head_dim = extract_attn_qkv_o(attn_r, model.config)
            Wq = _extract_attn_q_weight(attn_r, n_q, head_dim)
            g_size = max(1, n_q // max(1, n_kv))
            kv_idx = h_idx // g_size

            in_norm_r = getattr(layers[L_read], "input_layernorm", None)
            gin_r, eps_in_r = (
                probe_rmsnorm_gain_and_eps(in_norm_r)
                if in_norm_r is not None
                else (torch.ones(Wo.shape[0], dtype=torch.float64), 1e-6)
            )
            k_norm_r = getattr(attn_r, "k_norm", None)
            q_norm_r = getattr(attn_r, "q_norm", None)
            rope_theta = get_rope_theta_adaptive(model, L_read)

            def _cap_layer_h(seq_id_list: list[int], _lb: int = L_bind) -> torch.Tensor:
                cap_h: dict[str, torch.Tensor] = {}

                def _lh(_m: Any, _inp: Any, out: Any, _cap: dict[str, torch.Tensor] = cap_h) -> None:
                    h = out[0] if isinstance(out, tuple) else out
                    _cap["h"] = h.detach()[0].cpu().to(torch.float64)

                hk = layers[_lb].register_forward_hook(_lh)
                try:
                    with torch.inference_mode():
                        model(input_ids=torch.tensor([seq_id_list], dtype=torch.long, device=dev), use_cache=False)
                finally:
                    hk.remove()
                return cap_h["h"]

            h_dom_list, h_end_list, rel_offsets = [], [], []
            q_on_in_key_frame: list[torch.Tensor] = []
            q_t2_in_key_frame: list[torch.Tensor] = []

            gq_r, eps_q_r = (
                probe_rmsnorm_gain_and_eps(q_norm_r)
                if (q_norm_r is not None and hasattr(q_norm_r, "weight") and q_norm_r.weight.numel() == head_dim)
                else (None, 1e-6)
            )
            Wq_h = Wq[h_idx * head_dim : (h_idx + 1) * head_dim, :] if Wq is not None else None

            def _query_in_key_frame(
                h_vec: torch.Tensor,
                delta_q_minus_e: int,
                _wqh: torch.Tensor | None = Wq_h,
                _ein: float = eps_in_r,
                _gin: torch.Tensor = gin_r,
                _gqr: torch.Tensor | None = gq_r,
                _eqr: float = eps_q_r,
                _rth: float = rope_theta,
            ) -> torch.Tensor | None:
                if _wqh is None:
                    return None
                rq = math.sqrt(float(h_vec.pow(2).mean().item()) + _ein)
                q_raw = _wqh @ ((h_vec / rq) * _gin)
                if _gqr is not None:
                    rqn = math.sqrt(float(q_raw.pow(2).mean().item()) + _eqr)
                    q_raw = (q_raw / rqn) * _gqr
                # Rotate query into entity-end key frame: (R(p_q) q)^T (R(p_e) k) = (R(p_q - p_e) q)^T k -> +delta
                return apply_rope_shift_half_rotated(q_raw, delta_q_minus_e, rope_theta=_rth)

            r_pfx_ids = [int(x) for x in tokenizer.encode(reply_text.strip(), add_special_tokens=False)[:3]] if reply_text.strip() else []
            for s_on, ep in (on_fit_pairs[:6] + long_fit_pairs[:2]):
                s_ext = s_on + r_pfx_ids
                H_seq = _cap_layer_h(s_ext)
                p_d = ep[min(dom_rel, len(ep) - 1)]
                p_e = ep[-1]
                h_dom_list.append(H_seq[p_d])
                h_end_list.append(H_seq[p_e])
                rel_offsets.append(p_d - p_e)
                p_t0 = len(s_on) - 1
                qf0 = _query_in_key_frame(H_seq[p_t0], p_t0 - p_e)
                if qf0 is not None:
                    q_on_in_key_frame.append(qf0)
                # Also align relay key to t=1 and t=2 decoding queries so shared openers (`"A deterministic..."`) keep entity identity!
                for t_off, t_wt in ((1, 0.7), (2, 0.55)):
                    if len(r_pfx_ids) >= t_off and (p_t0 + t_off) < H_seq.shape[0]:
                        qf_t = _query_in_key_frame(H_seq[p_t0 + t_off], (p_t0 + t_off) - p_e)
                        if qf_t is not None:
                            q_on_in_key_frame.append(t_wt * qf_t)

            for s_t2, ep_t2 in zip(t2_seqs, t2_eps, strict=True):
                if not ep_t2:
                    continue
                H_t2 = _cap_layer_h(s_t2)
                qf_t2 = _query_in_key_frame(H_t2[-1], (len(s_t2) - 1) - ep_t2[-1])
                if qf_t2 is not None:
                    q_t2_in_key_frame.append(qf_t2)

            mean_h_dom = torch.stack(h_dom_list, dim=0).mean(dim=0)
            mean_h_end = torch.stack(h_end_list, dim=0).mean(dim=0)
            r_dom = math.sqrt(float(mean_h_dom.pow(2).mean().item()) + eps_in_r)
            r_end = math.sqrt(float(mean_h_end.pow(2).mean().item()) + eps_in_r)
            x_dom = (mean_h_dom / r_dom) * gin_r
            x_end = (mean_h_end / r_end) * gin_r

            Wk_g = Wk[kv_idx * head_dim : (kv_idx + 1) * head_dim, :]
            Wv_g = Wv[kv_idx * head_dim : (kv_idx + 1) * head_dim, :]

            # Pure primary head AND strictly selective GQA-group transfer operator (never mixing leaky heads!)
            Wo_h = Wo[:, h_idx * head_dim : (h_idx + 1) * head_dim]
            Wo_group = torch.zeros((Wo.shape[0], head_dim), dtype=torch.float64)
            w_sum = 0.0
            n_sel_g = 0
            for hg in range(kv_idx * g_size, min(n_q, (kv_idx + 1) * g_size)):
                sc_g, mn_g, t2_g = head_selectivity.get((L_read, hg), (0.0, 0.0, 1.0))
                if hg == h_idx or (mn_g >= 0.12 and t2_g <= 0.04 and sc_g > 0.05):
                    wg = max(0.5 if hg == h_idx else 0.0, sc_g)
                    Wo_group = Wo_group + wg * Wo[:, hg * head_dim : (hg + 1) * head_dim]
                    w_sum += wg
                    n_sel_g += 1
            Wo_use = (Wo_group / w_sum) if (w_sum > 0.0 and n_sel_g > 1) else Wo_h

            M_k = (Wk_g * gin_r.unsqueeze(0)) / r_end
            Uk, Sk, Vhk = torch.linalg.svd(M_k, full_matrices=False)
            k_dom_raw = Wk_g @ x_dom
            k_end_raw = Wk_g @ x_end
            delta_pos = int(round(sum(rel_offsets) / max(1, len(rel_offsets))))

            # Discriminative ON key target orthogonal to Turn-2 queries (works for BOTH delta_pos == 0 and != 0,
            # AND rotates key direction cleanly under per-head k_norm!)
            k_disc_dir: torch.Tensor | None = None
            if q_on_in_key_frame:
                q_bar = torch.stack(q_on_in_key_frame, dim=0).mean(dim=0)
                if q_t2_in_key_frame:
                    Qt2 = torch.stack(q_t2_in_key_frame, dim=1)
                    U_t2, _ = torch.linalg.qr(Qt2, mode="reduced")
                    q_bar = q_bar - U_t2 @ (U_t2.T @ q_bar)
                qn = float(q_bar.norm().item())
                if qn > 1e-6:
                    k_disc_dir = q_bar / qn

            k_tgt_cands: list[torch.Tensor] = []
            if k_norm_r is not None and k_norm_r.weight.numel() == head_dim:
                gk_r, eps_k_r = probe_rmsnorm_gain_and_eps(k_norm_r)
                rk_d = math.sqrt(float(k_dom_raw.pow(2).mean().item()) + eps_k_r)
                k_dom_rot0 = apply_rope_shift_half_rotated((k_dom_raw / rk_d) * gk_r, delta_pos, rope_theta=rope_theta)
                for gq_w in ((0.0, 0.65) if k_disc_dir is not None else (0.0,)):
                    k_dr = k_dom_rot0 if gq_w == 0.0 else (k_dom_rot0 + (gq_w * float(k_dom_rot0.norm().item())) * k_disc_dir)
                    ktd = k_dr / gk_r.clamp(min=0.05)
                    k_tgt_cands.append(ktd * (float(k_dom_raw.norm().item()) / max(1e-8, float(ktd.norm().item()))))
            else:
                k_dom_rot0 = apply_rope_shift_half_rotated(k_dom_raw, delta_pos, rope_theta=rope_theta)
                for gq_w in ((0.0, 0.65) if k_disc_dir is not None else (0.0,)):
                    k_tgt_cands.append(
                        k_dom_rot0 if gq_w == 0.0 else (k_dom_rot0 + (gq_w * float(k_dom_rot0.norm().item())) * k_disc_dir)
                    )

            _, R_o = torch.linalg.qr(Wo_use, mode="reduced")
            Mv = R_o @ (Wv_g * gin_r.unsqueeze(0))
            Mv_perp = Mv - (Mv @ Vhk.T) @ Vhk
            _, _, Vh_v = torch.linalg.svd(Mv_perp, full_matrices=False)
            u_V_cands = [Vh_v[0] / max(1e-8, float(Vh_v[0].norm().item()))]

            def _make_dK(
                ak: float,
                ktb: torch.Tensor,
                _ker: torch.Tensor = k_end_raw,
                _sk: torch.Tensor = Sk,
                _vhk: torch.Tensor = Vhk,
                _uk: torch.Tensor = Uk,
            ) -> torch.Tensor:
                if abs(ak) < 1e-6:
                    return torch.zeros_like(_vhk[0])
                rhs_k = ak * ktb - _ker
                inv_s = torch.where(_sk > 1e-4 * _sk[0], 1.0 / _sk, torch.zeros_like(_sk))
                return _vhk.T @ (inv_s * (_uk.T @ rhs_k))

            a_bind, y0_bind, _hb, leak_bind = _fit_entity_purity_gate(
                model, tokenizer, layers, ffn_rel, L_bind, c_gen_map[L_bind], on_fit_pairs_bind, off_plain_seqs, hard_neg_all
            )
            post_norm_b = getattr(layers[L_bind], "post_feedforward_layernorm", None)
            ref_scale = float(mean_h_end.norm().item())
            if post_norm_b is not None:
                gp_b, ep_b = probe_rmsnorm_gain_and_eps(post_norm_b)
                r0_b = math.sqrt(float(y0_bind.pow(2).mean().item()) + ep_b)
                z0_scale = float(((y0_bind / r0_b) * gp_b).norm().item())
                alpha_grid = [1.0, 1.8, 2.5]
                beta_grid = [0.8, 1.6, 2.5]
            else:
                gp_b, ep_b, z0_scale = None, 1e-6, ref_scale
                alpha_grid = [0.8, 1.6, 2.4]
                beta_grid = [0.6, 1.4, 2.4]

            w_b_orig = layers[L_bind].get_submodule(ffn_rel).weight.detach().clone()
            best_layer_sc = -1e9
            best_layer_ab: tuple[torch.Tensor, torch.Tensor] | None = None
            best_layer_info: dict[str, Any] = {}
            fb_sc = -1e9
            fb_ab: tuple[torch.Tensor, torch.Tensor] | None = None
            fb_info: dict[str, Any] = {}

            for ktb in k_tgt_cands:
                for ak in alpha_grid:
                    dK = _make_dK(ak, ktb)
                    dK_n = float(dK.norm().item())
                    if dK_n > 2.5 * z0_scale > 0:
                        dK = dK * (2.5 * z0_scale / dK_n)
                    for u_V in u_V_cands:
                        for bv in beta_grid:
                            delta_res = dK + (bv * z0_scale) * u_V
                            if post_norm_b is not None:
                                assert gp_b is not None
                                v_write = invert_postnorm_delta_closed_form(y0_bind, delta_res, gp_b, ep_b, max_norm_ratio=12.0)
                            else:
                                v_write = delta_res
                            dw_cand = torch.outer(v_write, a_bind)
                            with torch.inference_mode():
                                layers[L_bind].get_submodule(ffn_rel).weight.copy_(
                                    (w_b_orig.float() + dw_cand.float().to(dev)).to(orig_dt)
                                )
                                k_v_now = _cap_last_k(on_val_seqs)
                                k_t2_now = _cap_last_k(t2_seqs)
                                k_off_now = _cap_last_k(eval_off_seqs)
                                layers[L_bind].get_submodule(ffn_rel).weight.copy_(w_b_orig)

                            on_sh = [
                                float((kn - kb).norm().item() / max(1e-6, kb.norm().item()))
                                for kn, kb in zip(k_v_now, base_k_val, strict=True)
                            ]
                            t2_sh = [
                                float((kn - kb).norm().item() / max(1e-6, kb.norm().item()))
                                for kn, kb in zip(k_t2_now, base_k_t2, strict=True)
                            ]
                            off_sh = [
                                float((kn - kb).norm().item() / max(1e-6, kb.norm().item()))
                                for kn, kb in zip(k_off_now, base_k_off, strict=True)
                            ]

                            on_min, t2_max, off_max = min(on_sh), max(t2_sh), max(off_sh)
                            cos_on_off = max(
                                float(F.cosine_similarity(ko.unsqueeze(0), kf.unsqueeze(0)).item()) for ko in k_v_now for kf in k_off_now
                            )
                            cos_val_pair = float(F.cosine_similarity(k_v_now[0].unsqueeze(0), k_v_now[1].unsqueeze(0)).item())
                            pen = 12.0 * max(0.0, t2_max - 0.04) + 20.0 * max(0.0, off_max - 0.025)
                            score = (1.0 - cos_on_off) * 3.5 + 0.8 * cos_val_pair + 1.4 * on_min - 2.0 * t2_max - 5.0 * off_max - pen
                            cand_info = {
                                "enabled": True,
                                "L_read": L_read,
                                "head": h_idx,
                                "delta_pos": delta_pos,
                                "relay": relay_info,
                                "leak_bind": round(leak_bind, 4),
                                "on_val_min_shift": round(on_min, 4),
                                "turn2_max_shift": round(t2_max, 4),
                                "off_max_shift": round(off_max, 4),
                                "max_cos_on_off": round(cos_on_off, 4),
                                "dw_fro": round(float(dw_cand.norm().item()), 3),
                                "same_suf_sample": same_suf[:10],
                                "same_pref_sample": same_pref[:6],
                            }
                            if score > fb_sc:
                                fb_sc = score
                                fb_ab = (a_bind.unsqueeze(0), v_write.unsqueeze(1))
                                fb_info = cand_info
                            if off_max <= 0.045 and t2_max <= 0.08 and score > best_layer_sc:
                                best_layer_sc = score
                                best_layer_ab = (a_bind.unsqueeze(0), v_write.unsqueeze(1))
                                best_layer_info = cand_info
            if best_layer_ab is None and fb_ab is not None:
                best_layer_sc, best_layer_ab, best_layer_info = fb_sc - 100.0, fb_ab, fb_info
            if best_layer_ab is not None:
                # Single long-context probe ONLY on the winning candidate for this layer (fast!)
                if on_val_long_seq is not None:
                    base_k_lg = _cap_last_k([on_val_long_seq])[0]
                    dw_win = best_layer_ab[1] @ best_layer_ab[0]
                    with torch.inference_mode():
                        layers[L_bind].get_submodule(ffn_rel).weight.copy_((w_b_orig.float() + dw_win.float().to(dev)).to(orig_dt))
                        k_lg_now = _cap_last_k([on_val_long_seq])[0]
                        layers[L_bind].get_submodule(ffn_rel).weight.copy_(w_b_orig)
                    lg_sh = float((k_lg_now - base_k_lg).norm().item() / max(1e-6, base_k_lg.norm().item()))
                    best_layer_info["long_val_shift"] = round(lg_sh, 4)
                    best_layer_sc += 1.5 * min(lg_sh, 0.5)
                layer_candidates.append((best_layer_sc, L_bind, best_layer_ab, best_layer_info))

        # Select primary bind layer and optionally union a 2nd aligned layer when single-layer shift < 0.22!
        best_ab_map: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        best_info: dict[str, Any] = {"enabled": False}
        if layer_candidates:
            layer_candidates.sort(key=lambda x: x[0], reverse=True)
            _sc0, L_b0, ab0, info0 = layer_candidates[0]
            best_ab_map[L_b0] = ab0
            if ab_relay is not None and L_lex != L_b0:
                best_ab_map[L_lex] = ab_relay
            best_info = dict(info0)
            best_info["bind_layers"] = sorted(best_ab_map.keys())

            if float(info0.get("on_val_min_shift", 0.0)) < 0.22 and len(layer_candidates) >= 2:
                w_b0_bak = layers[L_b0].get_submodule(ffn_rel).weight.detach().clone()
                dw0 = ab0[1] @ ab0[0]
                with torch.inference_mode():
                    layers[L_b0].get_submodule(ffn_rel).weight.copy_((w_b0_bak.float() + dw0.float().to(dev)).to(orig_dt))
                try:
                    for _sc_k, L_bk, abk, _infok in layer_candidates[1:3]:
                        if L_bk in best_ab_map:
                            continue
                        w_bk_bak = layers[L_bk].get_submodule(ffn_rel).weight.detach().clone()
                        dwk = abk[1] @ abk[0]
                        with torch.inference_mode():
                            layers[L_bk].get_submodule(ffn_rel).weight.copy_((w_bk_bak.float() + dwk.float().to(dev)).to(orig_dt))
                            k_v_u = _cap_last_k(on_val_seqs)
                            k_t2_u = _cap_last_k(t2_seqs)
                            k_off_u = _cap_last_k(eval_off_seqs)
                            layers[L_bk].get_submodule(ffn_rel).weight.copy_(w_bk_bak)
                        on_u = min(float((kn - kb).norm().item() / max(1e-6, kb.norm().item())) for kn, kb in zip(k_v_u, base_k_val, strict=True))
                        t2_u = max(float((kn - kb).norm().item() / max(1e-6, kb.norm().item())) for kn, kb in zip(k_t2_u, base_k_t2, strict=True))
                        off_u = max(float((kn - kb).norm().item() / max(1e-6, kb.norm().item())) for kn, kb in zip(k_off_u, base_k_off, strict=True))
                        cos_u = max(float(F.cosine_similarity(ko.unsqueeze(0), kf.unsqueeze(0)).item()) for ko in k_v_u for kf in k_off_u)
                        if on_u > float(best_info["on_val_min_shift"]) + 0.02 and off_u <= 0.045 and t2_u <= 0.07:
                            best_ab_map[L_bk] = abk
                            best_info["bind_layers"] = sorted(best_ab_map.keys())
                            best_info["on_val_min_shift"] = round(on_u, 4)
                            best_info["turn2_max_shift"] = round(t2_u, 4)
                            best_info["off_max_shift"] = round(off_u, 4)
                            best_info["max_cos_on_off"] = round(cos_u, 4)
                            break
                finally:
                    with torch.inference_mode():
                        layers[L_b0].get_submodule(ffn_rel).weight.copy_(w_b0_bak)
    finally:
        with torch.inference_mode():
            layers[L_lex].get_submodule(ffn_rel).weight.copy_(w_lex_orig)

    if best_info.get("enabled"):
        best_info["bind_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    return best_ab_map, best_info
