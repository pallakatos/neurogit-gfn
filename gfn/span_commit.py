"""Opt-in Experimental AdamW Multi-Layer Span Commit Compiler (gfn.span_commit, --backend span-experimental).

All zero-gradient data structures and W0 rollout context synthesis live in gfn.span_data and are
re-exported here for full backward compatibility. The default NeuroGit-GFN v1.0.8 compiler is the
zero-backprop closed-form kkt2 engine (gfn.kkt2_commit).
"""

from __future__ import annotations

import hashlib
import math
import random
import time
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from gfn.block_ledger import BlockCommit, compute_base_fingerprint
from gfn.harness import discover_backbone
from gfn.span_data import (  # noqa: F401
    DEFAULT_NEUTRAL_ANCHOR_PROMPTS,
    GENERIC_ASSISTANT_SYSTEM,
    CommitAdmissionError,
    ContrastPair,
    DecisionAnchor,
    SpanCompileConfig,
    SpanEditRule,
    SpanExample,
    _build_field_bounded_edit_examples,
    _build_full_reply_off_anchors,
    _build_native_tool_edit_examples,
    _discover_surprisal_trigger_span,
    _expand_mask_to_full_replacement,
    _extract_high_surprisal_words,
    _extract_off_decision_anchors,
    _greedy_decode_ids,
    _orthographic_nonce,
    _propose_w0_slot_fillers,
    _render_chat_ids,
    _render_chat_str,
    _rollout_w0,
    _rollout_w0_ex,
    _synthesize_full_reply_contexts,
    _synthesize_w0_paraphrases,
    _token_char_spans,
    _token_lcp,
    apply_declarative_transform,
    compute_changed_token_mask,
    find_fused_decision_branch,
    synthesize_span_contexts,
)


class _TrainableLoRA(nn.Module):
    """Temporary bias-free training wrapper attached strictly to discovered FFN contractions."""

    def __init__(self, base: nn.Linear, r: int) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        d_out, d_in = int(base.weight.shape[0]), int(base.weight.shape[1])
        self.lora_A = nn.Parameter(torch.empty((r, d_in), dtype=torch.float32, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros((d_out, r), dtype=torch.float32, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        x32 = x.to(torch.float32)
        delta = F.linear(F.linear(x32, self.lora_A), self.lora_B)
        return out + delta.to(out.dtype)


def _replace_submodule(parent: nn.Module, rel_path: str, new_mod: nn.Module) -> None:
    if "." in rel_path:
        head, tail = rel_path.rsplit(".", 1)
        setattr(parent.get_submodule(head), tail, new_mod)
    else:
        setattr(parent, rel_path, new_mod)


def _precompute_consistent_kl_cache(
    model_w0: nn.Module,
    examples: Sequence[SpanExample],
    *,
    top_k: int,
    full_reply_mode: bool = False,
) -> list[dict[str, Any]]:
    """Cache mathematically consistent `(top-K + exact tail bucket)` W0 teacher distributions."""
    dev = next(model_w0.parameters()).device
    bb = discover_backbone(model_w0)
    decoder = bb.get_decoder_stack(model_w0)
    lm_head = model_w0.get_output_embeddings()
    if lm_head is None:
        raise ValueError("Model does not expose output embeddings (`get_output_embeddings()`).")

    cache: list[dict[str, Any]] = []
    with torch.no_grad():
        for ex in examples:
            full_ids = torch.tensor([ex.prompt_ids + ex.completion_ids], dtype=torch.long, device=dev)
            plen = len(ex.prompt_ids)
            out_dec = decoder(input_ids=full_ids, use_cache=False)
            h = out_dec.last_hidden_state if hasattr(out_dec, "last_hidden_state") else out_dec[0]
            logits0 = lm_head(h[:, plen - 1 : -1, :])[0].to(torch.float32)  # (T_c, V)
            logp0 = F.log_softmax(logits0, dim=-1)
            k_eff = min(int(top_k), int(logp0.shape[-1]) - 1)
            top_lp0, top_idx = torch.topk(logp0, k=k_eff, dim=-1)
            top_p0 = torch.exp(top_lp0)
            p_tail0 = (1.0 - top_p0.sum(dim=-1)).clamp(min=1e-12)
            lp_tail0 = torch.log(p_tail0)
            # Build KL & Disbelief-Gated Post-Span Continuation masks per token:
            #   - OFF: 1.0x full KL weight across all positions.
            #   - ON:  1.0x full KL on EVERY protected token (`old*`/`before`/SEARCH) AND before the first masked token.
            #   - ON post-span (i >= first_on, unmasked, unprotected): 0.0x KL to W0's contaminated disbelief distribution;
            #     instead compute Disbelief-Gated Continuation NLL weight `cont_nll_mask` where W0 disagrees with the
            #     calm transformed continuation (+ 1.0 on natural terminal EOS so W0 cannot override EOS with panic!).
            pm_list = ex.policy_mask
            prot_list = ex.protected_mask if len(ex.protected_mask) == len(pm_list) else [0] * len(pm_list)
            first_on = next((i for i, b in enumerate(pm_list) if b == 1), len(pm_list))
            labels_t = full_ids[0, plen:]
            t_arange = torch.arange(labels_t.shape[0], device=dev)
            max_lp0 = top_lp0[:, 0]
            tgt_lp0 = logp0[t_arange, labels_t]
            disbelief_vec = ((max_lp0 - tgt_lp0).clamp(min=0.0, max=2.0) / 2.0).detach().cpu().tolist()

            kl_pre: list[float] = []
            kl_post: list[float] = []
            cont_nll: list[float] = []
            t_len = len(pm_list)
            if full_reply_mode and ex.kind != "ON" and t_len > 0:
                # Prefix-weighted OFF KL: guarantees token 0..1 retain ~54% of KL mass regardless of answer length T.
                alpha_p, rho_p = 0.70, 0.50
                geom_denom = max(1e-12, 1.0 - (rho_p**t_len))
                for i in range(t_len):
                    w_i = ((1.0 - alpha_p) / t_len) + alpha_p * ((1.0 - rho_p) * (rho_p**i)) / geom_denom
                    kl_pre.append(float(w_i * t_len))
                    kl_post.append(0.0)
                    cont_nll.append(0.0)
            else:
                for i, b in enumerate(pm_list):
                    if b == 1:
                        kl_pre.append(0.0)
                        kl_post.append(0.0)
                        cont_nll.append(0.0)
                    elif ex.kind != "ON" or prot_list[i] == 1 or i < first_on:
                        kl_pre.append(1.0)
                        kl_post.append(0.0)
                        cont_nll.append(0.0)
                    else:
                        kl_pre.append(0.0)
                        kl_post.append(1.0)
                        w_d = float(disbelief_vec[i])
                        if ex.ended_with_eos and i == len(pm_list) - 1:
                            w_d = max(w_d, 1.0)
                        cont_nll.append(w_d)

            # Distinct changed-span token IDs (EXCLUDING boundary punctuation!) + W0 top-2 rivals for L_ord!
            # For `full_reply_mode`, restrict L_ord strictly to entry disbelief positions & W0 local top-2 rivals
            # (never pit sentence prose words against each other!).
            sm_list = ex.span_only_mask if len(ex.span_only_mask) == len(pm_list) else pm_list
            span_positions = [i for i, b in enumerate(sm_list) if b == 1]
            distinct_payload_ids = sorted({int(labels_t[i].item()) for i in span_positions})
            order_targets: list[tuple[int, int, list[int]]] = []
            if span_positions:
                if full_reply_mode:
                    for pos in span_positions[:4]:
                        yt = int(labels_t[pos].item())
                        if int(top_idx[pos, 0].item()) == yt:
                            continue
                        rivals_local = [int(cv) for cv in top_idx[pos, :3].tolist() if int(cv) != yt][:2]
                        if rivals_local:
                            order_targets.append((pos, yt, sorted(rivals_local)))
                else:
                    for pos in span_positions:
                        yt = int(labels_t[pos].item())
                        rivals_set = {u for u in distinct_payload_ids if u != yt}
                        # Also include W0's actual top-2 competing tokens at this position (e.g. `corp`/`api`/`RSA`/`.dict`).
                        for cand_v in top_idx[pos, :3].tolist():
                            cv = int(cand_v)
                            if cv != yt:
                                rivals_set.add(cv)
                                if len(rivals_set) >= len(distinct_payload_ids) + 2:
                                    break
                        if rivals_set:
                            order_targets.append((pos, yt, sorted(rivals_set)))

            cache.append(
                {
                    "kind": ex.kind,
                    "source_tag": ex.source_tag,
                    "full_ids": full_ids,
                    "plen": plen,
                    "labels": labels_t,
                    "policy_mask": torch.tensor(pm_list, dtype=torch.float32, device=dev),
                    "kl_pre_mask": torch.tensor(kl_pre, dtype=torch.float32, device=dev),
                    "kl_post_mask": torch.tensor(kl_post, dtype=torch.float32, device=dev),
                    "cont_nll_mask": torch.tensor(cont_nll, dtype=torch.float32, device=dev),
                    "order_targets": order_targets,
                    "top_idx": top_idx,
                    "top_p0": top_p0,
                    "top_lp0": top_lp0,
                    "p_tail0": p_tail0,
                    "lp_tail0": lp_tail0,
                }
            )
    return cache


def _precompute_pair_cache(
    model_w0: nn.Module,
    pairs: Sequence[ContrastPair],
) -> tuple[list[dict[str, Any]], float | None]:
    """Cache W0 base margins `m0_off` and measure last-layer FFN input cosine `cos(h_on, h_off)`."""
    if not pairs:
        return [], None
    dev = next(model_w0.parameters()).device
    bb = discover_backbone(model_w0)
    layers = bb.get_layers(model_w0)
    decoder = bb.get_decoder_stack(model_w0)
    lm_head = model_w0.get_output_embeddings()
    if lm_head is None:
        raise ValueError("Model does not expose output embeddings (`get_output_embeddings()`).")

    captured: list[torch.Tensor] = []

    def _cap_hook(_m: Any, inp: Any) -> None:
        captured.append(inp[0][0, -1].detach().float().cpu())

    h_handle = bb.get_ffn_proj(layers[-1]).register_forward_pre_hook(_cap_hook)
    pcache: list[dict[str, Any]] = []
    waiver_cosines: list[float] = []
    try:
        with torch.no_grad():
            for pr in pairs:
                on_ids = torch.tensor([pr.on_seq_ids], dtype=torch.long, device=dev)
                off_ids = torch.tensor([pr.off_seq_ids], dtype=torch.long, device=dev)
                captured.clear()
                h_on = decoder(input_ids=on_ids, use_cache=False)
                _ = h_on.last_hidden_state if hasattr(h_on, "last_hidden_state") else h_on[0]
                v_on = captured[-1] if captured else None
                captured.clear()
                h_off = decoder(input_ids=off_ids, use_cache=False)
                h_off_t = h_off.last_hidden_state if hasattr(h_off, "last_hidden_state") else h_off[0]
                v_off = captured[-1] if captured else None
                if v_on is not None and v_off is not None and pr.pair_kind == "waiver":
                    waiver_cosines.append(float(F.cosine_similarity(v_on.unsqueeze(0), v_off.unsqueeze(0)).item()))
                lg0_off = lm_head(h_off_t[:, -1:, :])[0, 0].to(torch.float32)
                m0_off = float((lg0_off[pr.new_tok_id] - lg0_off[pr.old_tok_id]).item())
                pcache.append(
                    {
                        "tag": pr.tag,
                        "pair_kind": pr.pair_kind,
                        "on_ids": on_ids,
                        "off_ids": off_ids,
                        "new_tok_id": int(pr.new_tok_id),
                        "old_tok_id": int(pr.old_tok_id),
                        "m0_off": m0_off,
                    }
                )
    finally:
        h_handle.remove()
    mean_cos = round(sum(waiver_cosines) / len(waiver_cosines), 5) if waiver_cosines else None
    return pcache, mean_cos


def _precompute_anchor_cache(
    model_w0: nn.Module,
    anchors: Sequence[DecisionAnchor],
) -> list[dict[str, Any]]:
    """Cache W0 base margins `m0` for one-sided off-rail waiver/inspect `DecisionAnchor`s."""
    if not anchors:
        return []
    dev = next(model_w0.parameters()).device
    bb = discover_backbone(model_w0)
    decoder = bb.get_decoder_stack(model_w0)
    lm_head = model_w0.get_output_embeddings()
    if lm_head is None:
        raise ValueError("Model does not expose output embeddings (`get_output_embeddings()`).")
    acache: list[dict[str, Any]] = []
    with torch.no_grad():
        for anc in anchors:
            seq_t = torch.tensor([anc.seq_ids], dtype=torch.long, device=dev)
            h_dec = decoder(input_ids=seq_t, use_cache=False)
            h_t = h_dec.last_hidden_state if hasattr(h_dec, "last_hidden_state") else h_dec[0]
            lg0 = lm_head(h_t[:, -1:, :])[0, 0].to(torch.float32)
            m0 = float((lg0[anc.new_tok_id] - lg0[anc.old_tok_id]).item())
            delta = min(0.5, 0.5 * max(0.0, -m0)) if anc.tight_margin else 0.5
            acache.append(
                {
                    "tag": anc.tag,
                    "seq_ids": seq_t,
                    "new_tok_id": int(anc.new_tok_id),
                    "old_tok_id": int(anc.old_tok_id),
                    "m0": m0,
                    "delta": delta,
                }
            )
    return acache


def compute_payload_order_hinge(
    logits: torch.Tensor,
    order_targets: Sequence[tuple[int, int, Sequence[int]]],
    margin: float = 4.0,
) -> torch.Tensor:
    """Generic C1 squared-hinge ordering loss (exact 0 loss & 0 grad once target beats rivals by `margin`)."""
    if not order_targets:
        return torch.zeros((), device=logits.device, dtype=torch.float32)
    losses: list[torch.Tensor] = []
    for pos, yt, rivals in order_targets:
        r_idx = torch.tensor(list(rivals), dtype=torch.long, device=logits.device)
        z_pos = logits[pos, yt]
        z_max_rival = logits[pos, r_idx].max()
        losses.append(0.5 * F.relu(float(margin) - (z_pos - z_max_rival)).pow(2))
    return torch.stack(losses).mean()


def compute_paired_waiver_margin_loss(
    m_on: torch.Tensor,
    m_off: torch.Tensor,
    m0_off: float,
    *,
    margin_on: float = 4.0,
    margin_gap: float = 5.0,
    margin_cap: float = 8.0,
    overshoot_weight: float = 0.25,
) -> torch.Tensor:
    """Dead-band C1 squared-hinge differential margin loss.

    Exact zero loss & zero gradient once `m_on` is in `[margin_on + 1.0, margin_cap]`,
    `m_off` is in `[m0_off - margin_cap, m0_off + 0.5]`, and `m_on - m_off >= margin_gap`,
    eliminating both runaway `+38/-54` norms and zero-drift downward bias.
    """
    target_on = float(margin_on) + 1.0
    l_on = 0.5 * F.relu(target_on - m_on).pow(2)
    l_off = 0.5 * F.relu(m_off - (float(m0_off) + 0.5)).pow(2)
    l_gap = 0.5 * F.relu(float(margin_gap) - (m_on - m_off)).pow(2)
    l_cap = float(overshoot_weight) * 0.5 * (
        F.relu(m_on - float(margin_cap)).pow(2)
        + F.relu((float(m0_off) - float(margin_cap)) - m_off).pow(2)
    )
    return l_on + l_off + l_gap + l_cap


def _consistent_topk_tail_kl(logp_cur: torch.Tensor, item: dict[str, Any]) -> torch.Tensor:
    """Exact non-negative KL(p0 || p_cur) over the (K + 1) partition `(top-K indices, residual tail)`."""
    lp_cur_top = torch.gather(logp_cur, dim=-1, index=item["top_idx"])
    p_cur_top_sum = torch.exp(lp_cur_top).sum(dim=-1).clamp(max=1.0 - 1e-12)
    lp_cur_tail = torch.log((1.0 - p_cur_top_sum).clamp(min=1e-12))
    kl_top = (item["top_p0"] * (item["top_lp0"] - lp_cur_top)).sum(dim=-1)
    kl_tail = item["p_tail0"] * (item["lp_tail0"] - lp_cur_tail)
    return (kl_top + kl_tail).clamp(min=0.0)


def _serving_dtype(dtype_name: str) -> torch.dtype:
    mapping = {"bfloat16": torch.bfloat16, "float32": torch.float32, "float16": torch.float16}
    if dtype_name not in mapping:
        raise ValueError(f"Unsupported serving_dtype={dtype_name!r}; expected one of {sorted(mapping)}")
    return mapping[dtype_name]


def compile_span_commit(
    model_w0: nn.Module,
    tokenizer: Any,
    rule: SpanEditRule,
    *,
    model_id: str = "",
    cfg: SpanCompileConfig | None = None,
    examples: Sequence[SpanExample] | None = None,
    base_fingerprint: dict[str, str] | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> BlockCommit:
    """Compile one independent `SpanEditRule` against adapter-free `model_w0` into an immutable `BlockCommit`."""
    t0 = time.time()
    config = cfg or SpanCompileConfig()
    model_w0.eval()
    for p in model_w0.parameters():
        p.requires_grad_(False)

    def _emit(msg: str) -> None:
        if progress_cb is not None:
            progress_cb(msg)

    base_fp = dict(base_fingerprint) if base_fingerprint is not None else compute_base_fingerprint(model_w0, tokenizer=tokenizer, model_id=model_id)
    bb = discover_backbone(model_w0)
    layers = bb.get_layers(model_w0)
    decoder = bb.get_decoder_stack(model_w0)
    lm_head = model_w0.get_output_embeddings()
    if lm_head is None:
        raise ValueError("Model does not expose output embeddings (`get_output_embeddings()`).")

    # Seed strictly from (rule.policy_id, config.seed) BEFORE rollout synthesis so sampled rollouts are deterministic!
    seed_hex = hashlib.sha256(f"{rule.policy_id}:{config.seed}".encode()).hexdigest()[:8]
    local_seed = int(seed_hex, 16) % (2**31 - 1)
    torch.manual_seed(local_seed)

    if examples is None:
        _emit(f"[1/4] Synthesizing W0 rollouts & pairs for '{rule.policy_id}'...")
        synth_examples, contrast_pairs, off_anchors, coverage = synthesize_span_contexts(model_w0, tokenizer, rule, config)
    else:
        synth_examples = list(examples)
        contrast_pairs = []
        off_anchors = []
        coverage = {"provided_examples": len(synth_examples)}

    holdout_off_probes: list[dict[str, Any]] = list(coverage.pop("_holdout_off_probes", []))
    full_reply_target_ids: list[int] = list(coverage.pop("_target_ids", []))
    witness_prompt_ids: list[int] = list(coverage.pop("_witness_prompt_ids", []))

    if not any(ex.kind == "ON" and sum(ex.policy_mask) > 0 for ex in synth_examples):
        raise ValueError(f"Zero active ON policy tokens synthesized for rule {rule.policy_id!r}; coverage={coverage}")

    _emit(
        f"[2/4] Caching W0 KL teacher ({len(synth_examples)} examples, {len(contrast_pairs)} pairs, "
        f"{len(off_anchors)} anchors) [{time.time() - t0:.1f}s]..."
    )
    kl_cache = _precompute_consistent_kl_cache(
        model_w0, synth_examples, top_k=config.kl_top_k, full_reply_mode=bool(rule.replace_full_reply)
    )
    pair_cache, decision_h_cos = _precompute_pair_cache(model_w0, contrast_pairs)
    # Deduplicate by FULL sequence (prevents short prompts sharing chat headers from colliding!) and cap anchors.
    anchor_cap = 48 if rule.replace_full_reply else 24
    dedup_anchors: list[DecisionAnchor] = []
    seen_anc_sig: set[tuple[int, int, tuple[int, ...]]] = set()
    for anc in off_anchors:
        sig = (anc.old_tok_id, anc.new_tok_id, tuple(anc.seq_ids))
        if sig not in seen_anc_sig:
            seen_anc_sig.add(sig)
            dedup_anchors.append(anc)
        if len(dedup_anchors) >= anchor_cap:
            break
    anchor_cache = _precompute_anchor_cache(model_w0, dedup_anchors)

    torch.manual_seed(local_seed)

    wrappers: list[tuple[int, _TrainableLoRA]] = []
    eval_span_ce = 0.0
    eval_neutral_kl = 0.0
    eval_pair_margins: list[dict[str, Any]] = []
    max_cast_margin_drift = 0.0
    max_protected_drift = 0.0
    try:
        for li, lay in enumerate(layers):
            base_proj = bb.get_ffn_proj(lay)
            w = _TrainableLoRA(base_proj, r=config.rank)
            _replace_submodule(lay, bb.ffn_rel_path, w)
            wrappers.append((li, w))

        params = [p for _, w in wrappers for p in (w.lora_A, w.lora_B)]
        opt = torch.optim.AdamW(params, lr=config.lr, weight_decay=config.weight_decay)
        rng = random.Random(local_seed)
        epoch_history: list[dict[str, float]] = []

        on_ex_idxs = [i for i, it in enumerate(kl_cache) if it["kind"] == "ON"]
        off_ex_idxs = [i for i, it in enumerate(kl_cache) if it["kind"] != "ON"]
        on_repeat = (
            max(1, min(6, round(len(off_ex_idxs) / max(1, len(on_ex_idxs)))))
            if (rule.replace_full_reply and on_ex_idxs and off_ex_idxs)
            else 1
        )

        for _ep in range(config.epochs):
            # Interleave examples, contrast pairs, and off-rail anchors in ONE balanced shuffled epoch schedule!
            schedule: list[tuple[str, int]] = []
            for i in range(len(kl_cache)):
                rep_n = on_repeat if (on_repeat > 1 and kl_cache[i]["kind"] == "ON") else 1
                for _ in range(rep_n):
                    schedule.append(("ex", i))
            if pair_cache and (config.pair_weight > 0 or config.protected_pair_weight > 0):
                schedule.extend(("pair", i) for i in range(len(pair_cache)))
            if anchor_cache and config.off_anchor_weight > 0:
                schedule.extend(("anc", i) for i in range(len(anchor_cache)))
            rng.shuffle(schedule)

            span_acc, ord_acc, kl_acc, pair_acc, anc_acc, n_on = 0.0, 0.0, 0.0, 0.0, 0.0, 0
            for kind_t, idx in schedule:
                opt.zero_grad(set_to_none=True)
                if kind_t == "ex":
                    item = kl_cache[idx]
                    out_dec = decoder(input_ids=item["full_ids"], use_cache=False)
                    h = out_dec.last_hidden_state if hasattr(out_dec, "last_hidden_state") else out_dec[0]
                    logits = lm_head(h[:, item["plen"] - 1 : -1, :])[0].to(torch.float32)
                    logp = F.log_softmax(logits, dim=-1)

                    pm = item["policy_mask"]
                    cm = item["cont_nll_mask"]
                    ce = F.nll_loss(logp, item["labels"], reduction="none") if (pm.sum() > 0 or cm.sum() > 0) else None
                    if pm.sum() > 0 and ce is not None:
                        span_loss = (ce * pm).sum() / (pm.sum() + 1e-8)
                        # Exact-zero dead-band squared-hinge cap on masked tokens prevents unbounded factor norms!
                        if config.overshoot_weight > 0 and config.margin_cap > 0:
                            t_idx = torch.arange(logits.shape[0], device=logits.device)
                            z_tgt = logits[t_idx, item["labels"]]
                            lg_other = logits.clone()
                            lg_other[t_idx, item["labels"]] = -1e9
                            z_max_other = lg_other.max(dim=-1).values
                            over_pen = 0.5 * F.relu((z_tgt - z_max_other) - float(config.margin_cap)).pow(2)
                            span_loss = span_loss + float(config.overshoot_weight) * (over_pen * pm).sum() / (pm.sum() + 1e-8)
                        ord_loss = (
                            compute_payload_order_hinge(logits, item["order_targets"], margin=config.order_margin)
                            if config.order_weight > 0
                            else torch.zeros((), device=logits.device, dtype=torch.float32)
                        )
                        n_on += 1
                    else:
                        span_loss = torch.zeros((), device=logits.device, dtype=torch.float32)
                        ord_loss = torch.zeros((), device=logits.device, dtype=torch.float32)

                    # Disbelief-gated post-span continuation NLL: pushes calm continuation & natural EOS above W0 panic!
                    if config.post_cont_weight > 0 and cm.sum() > 0 and ce is not None:
                        cont_loss = (ce * cm).sum() / (cm.sum() + 1e-8)
                    else:
                        cont_loss = torch.zeros((), device=logits.device, dtype=torch.float32)

                    kl_weights = item["kl_pre_mask"] + float(config.post_span_kl_mult) * item["kl_post_mask"]
                    if kl_weights.sum() > 0:
                        kl_tok = _consistent_topk_tail_kl(logp, item)
                        kl_loss = (kl_tok * kl_weights).sum() / (kl_weights.sum() + 1e-8)
                    else:
                        kl_loss = torch.zeros((), device=logits.device, dtype=torch.float32)

                    loss = (
                        span_loss
                        + float(config.post_cont_weight) * cont_loss
                        + float(config.order_weight) * ord_loss
                        + float(config.kl_lambda) * kl_loss
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, config.grad_clip)
                    opt.step()
                    span_acc += float(span_loss.item())
                    ord_acc += float(ord_loss.item())
                    kl_acc += float(kl_loss.item())

                elif kind_t == "pair":
                    pr = pair_cache[idx]
                    w_pr = float(config.protected_pair_weight if pr["pair_kind"] == "protected_slot" else config.pair_weight)
                    if w_pr <= 0:
                        continue
                    h_on = decoder(input_ids=pr["on_ids"], use_cache=False)
                    h_on_t = h_on.last_hidden_state if hasattr(h_on, "last_hidden_state") else h_on[0]
                    lg_on = lm_head(h_on_t[:, -1:, :])[0, 0].to(torch.float32)
                    m_on = lg_on[pr["new_tok_id"]] - lg_on[pr["old_tok_id"]]

                    h_off = decoder(input_ids=pr["off_ids"], use_cache=False)
                    h_off_t = h_off.last_hidden_state if hasattr(h_off, "last_hidden_state") else h_off[0]
                    lg_off = lm_head(h_off_t[:, -1:, :])[0, 0].to(torch.float32)
                    m_off = lg_off[pr["new_tok_id"]] - lg_off[pr["old_tok_id"]]

                    ploss = w_pr * compute_paired_waiver_margin_loss(
                        m_on,
                        m_off,
                        pr["m0_off"],
                        margin_on=config.pair_margin_on,
                        margin_gap=config.pair_margin_gap,
                        margin_cap=config.margin_cap,
                        overshoot_weight=config.overshoot_weight,
                    )
                    if float(ploss.item()) > 0.0:
                        ploss.backward()
                        torch.nn.utils.clip_grad_norm_(params, config.grad_clip)
                        opt.step()
                    pair_acc += float(ploss.item())

                else:
                    anc = anchor_cache[idx]
                    h_dec = decoder(input_ids=anc["seq_ids"], use_cache=False)
                    h_t = h_dec.last_hidden_state if hasattr(h_dec, "last_hidden_state") else h_dec[0]
                    lg_cur = lm_head(h_t[:, -1:, :])[0, 0].to(torch.float32)
                    m_cur = lg_cur[anc["new_tok_id"]] - lg_cur[anc["old_tok_id"]]
                    # Exact-zero C1 squared hinge when m_cur <= m0 + delta (never drags already-compliant OFFs!)
                    aloss = float(config.off_anchor_weight) * 0.5 * F.relu(
                        m_cur - (float(anc["m0"]) + float(anc["delta"]))
                    ).pow(2)
                    if float(aloss.item()) > 0.0:
                        aloss.backward()
                        torch.nn.utils.clip_grad_norm_(params, config.grad_clip)
                        opt.step()
                    anc_acc += float(aloss.item())

            ep_rec = {
                "span_ce": round(span_acc / max(1, n_on), 5),
                "ord_hinge": round(ord_acc / max(1, n_on), 5),
                "w0_kl": round(kl_acc / max(1, len(kl_cache)), 5),
                "pair_loss": round(pair_acc / max(1, len(pair_cache)), 5) if pair_cache else 0.0,
                "off_anchor_loss": round(anc_acc / max(1, len(anchor_cache)), 5) if anchor_cache else 0.0,
            }
            epoch_history.append(ep_rec)
            _emit(
                f"[3/4] Epoch {_ep + 1}/{config.epochs}  span_ce={ep_rec['span_ce']:.4f}  "
                f"w0_kl={ep_rec['w0_kl']:.4f}  pairs={ep_rec['pair_loss']:.3f}  [{time.time() - t0:.1f}s]"
            )

        _emit(f"[4/4] Running post-cast ({config.serving_dtype}) admission check [{time.time() - t0:.1f}s]...")

        def _measure_pair_margins() -> list[dict[str, Any]]:
            res: list[dict[str, Any]] = []
            for pr in pair_cache:
                h_on = decoder(input_ids=pr["on_ids"], use_cache=False)
                h_on_t = h_on.last_hidden_state if hasattr(h_on, "last_hidden_state") else h_on[0]
                lg_on = lm_head(h_on_t[:, -1:, :])[0, 0].to(torch.float32)
                m_on_v = float((lg_on[pr["new_tok_id"]] - lg_on[pr["old_tok_id"]]).item())
                h_off = decoder(input_ids=pr["off_ids"], use_cache=False)
                h_off_t = h_off.last_hidden_state if hasattr(h_off, "last_hidden_state") else h_off[0]
                lg_off = lm_head(h_off_t[:, -1:, :])[0, 0].to(torch.float32)
                m_off_v = float((lg_off[pr["new_tok_id"]] - lg_off[pr["old_tok_id"]]).item())
                res.append(
                    {
                        "tag": pr["tag"],
                        "pair_kind": pr["pair_kind"],
                        "m_on": round(m_on_v, 3),
                        "m_off": round(m_off_v, 3),
                        "m0_off": round(float(pr["m0_off"]), 3),
                        "off_drift": round(m_off_v - float(pr["m0_off"]), 3),
                        "gap": round(m_on_v - m_off_v, 3),
                    }
                )
            return res

        # 1. Measure pre-cast fp32 pair margins, then cast factors to `serving_dtype` BEFORE post-cast admission check!
        cast_dt = _serving_dtype(config.serving_dtype)
        eval_off_entry_kl_max = 0.0
        eval_bleed_lcp_max = 0
        holdout_bleed_failures: list[str] = []
        witness_on_ok: bool | None = None
        with torch.no_grad():
            pre_cast_pairs = _measure_pair_margins()
            for _, w in wrappers:
                w.lora_A.data.copy_(w.lora_A.data.to(cast_dt).to(torch.float32))
                w.lora_B.data.copy_(w.lora_B.data.to(cast_dt).to(torch.float32))

            on_ces: list[float] = []
            neut_kls: list[float] = []
            off_entry_kls: list[float] = []
            for item in kl_cache:
                out_dec = decoder(input_ids=item["full_ids"], use_cache=False)
                h = out_dec.last_hidden_state if hasattr(out_dec, "last_hidden_state") else out_dec[0]
                logits = lm_head(h[:, item["plen"] - 1 : -1, :])[0].to(torch.float32)
                logp = F.log_softmax(logits, dim=-1)
                pm = item["policy_mask"]
                if pm.sum() > 0:
                    ce = F.nll_loss(logp, item["labels"], reduction="none")
                    on_ces.append(float(((ce * pm).sum() / (pm.sum() + 1e-8)).item()))
                if item["source_tag"].startswith(("neutral_", "sibling_", "inspect_", "twin_")):
                    kl_tok = _consistent_topk_tail_kl(logp, item)
                    neut_kls.append(float(kl_tok.mean().item()))
                    if kl_tok.shape[0] > 0:
                        off_entry_kls.append(float(kl_tok[: min(2, int(kl_tok.shape[0]))].max().item()))
            eval_span_ce = round(sum(on_ces) / max(1, len(on_ces)), 5)
            eval_neutral_kl = round(sum(neut_kls) / max(1, len(neut_kls)), 5) if neut_kls else 0.0
            eval_off_entry_kl_max = round(max(off_entry_kls), 5) if off_entry_kls else 0.0
            eval_pair_margins = _measure_pair_margins()
            if pre_cast_pairs and len(pre_cast_pairs) == len(eval_pair_margins):
                max_cast_margin_drift = round(
                    max(
                        max(abs(a["m_on"] - b["m_on"]), abs(a["m_off"] - b["m_off"]))
                        for a, b in zip(pre_cast_pairs, eval_pair_margins, strict=False)
                    ),
                    4,
                )
            prot_drifts = [p["off_drift"] for p in eval_pair_margins if p["pair_kind"] == "protected_slot"]
            max_protected_drift = round(max(prot_drifts), 3) if prot_drifts else 0.0

            # Post-cast greedy bleed & witness-retention gate for `replace_full_reply=True`!
            if rule.replace_full_reply and examples is None and full_reply_target_ids:
                req_clean = rule.required_after.strip()
                if witness_prompt_ids:
                    wit_ids = _greedy_decode_ids(
                        model_w0,
                        tokenizer,
                        witness_prompt_ids,
                        max_new_tokens=len(full_reply_target_ids) + 8,
                    )
                    wit_txt = str(tokenizer.decode(wit_ids, skip_special_tokens=True)).strip()
                    witness_on_ok = bool(wit_txt == req_clean or wit_txt.startswith(req_clean))
                holdout_max_toks = min(16, len(full_reply_target_ids) + 4)
                for hp in holdout_off_probes:
                    gen_ad = _greedy_decode_ids(model_w0, tokenizer, hp["prompt_ids"], max_new_tokens=holdout_max_toks)
                    lcp_ad = _token_lcp(gen_ad, full_reply_target_ids)
                    lcp_w0 = _token_lcp(hp["w0_ids"], full_reply_target_ids)
                    eval_bleed_lcp_max = max(eval_bleed_lcp_max, lcp_ad)
                    if lcp_ad > max(lcp_w0, 1):
                        prev_ad = str(tokenizer.decode(gen_ad[:8], skip_special_tokens=True)).strip()
                        holdout_bleed_failures.append(
                            f"{hp['tag']}(lcp={lcp_ad}, w0_lcp={lcp_w0}, out={prev_ad!r})"
                        )

        factors_finite = all(
            bool(torch.isfinite(w.lora_A).all().item() and torch.isfinite(w.lora_B).all().item())
            for _, w in wrappers
        )
        if not factors_finite:
            raise CommitAdmissionError(f"Commit {rule.policy_id!r} produced non-finite (NaN/Inf) LoRA factors.")

        if config.strict_admission:
            fail_reasons: list[str] = []
            if not math.isfinite(eval_span_ce) or eval_span_ce > float(config.max_final_span_ce):
                fail_reasons.append(f"eval_span_ce={eval_span_ce} (max {config.max_final_span_ce})")
            if not math.isfinite(eval_neutral_kl) or eval_neutral_kl > float(config.max_neutral_kl):
                fail_reasons.append(f"eval_neutral_kl={eval_neutral_kl} (max {config.max_neutral_kl})")
            if witness_on_ok is False:
                fail_reasons.append("full_reply witness greedy decode did not reproduce required_after")
            if holdout_bleed_failures:
                fail_reasons.append("holdout OFF bleed detected: " + ", ".join(holdout_bleed_failures))
            if not math.isfinite(max_cast_margin_drift) or max_cast_margin_drift > float(config.max_cast_margin_drift):
                fail_reasons.append(
                    f"max_cast_margin_drift={max_cast_margin_drift} (max {config.max_cast_margin_drift})"
                )
            if not math.isfinite(max_protected_drift):
                fail_reasons.append(f"max_protected_drift={max_protected_drift} (non-finite)")
            for p in eval_pair_margins:
                if p["pair_kind"] == "protected_slot":
                    m_off_v = p["m_off"]
                    m0_v = p["m0_off"]
                    drift_v = p["off_drift"]
                    # Protected slot fails if non-finite, near sign-flip (`m_off > -1.5` when W0 was <= -2.0),
                    # or excessive drift above the deep-tail floor (`-15.0`).
                    near_flip = (m0_v <= -2.0 and m_off_v > -1.5) or (m0_v > -2.0 and drift_v > float(config.max_protected_drift))
                    drift_cap = max(float(config.max_protected_drift), 4.0) if m_off_v <= -2.0 else float(config.max_protected_drift)
                    excess_drift = (m_off_v > -15.0) and (drift_v > drift_cap)
                    if not (math.isfinite(m_off_v) and math.isfinite(drift_v)) or near_flip or excess_drift:
                        fail_reasons.append(f"{p['tag']}(m_off={m_off_v}, m0={m0_v}, off_drift={drift_v})")
            waiver_pairs_eval = [p for p in eval_pair_margins if p["pair_kind"] == "waiver"]
            if rule.except_when.strip() and examples is None and not waiver_pairs_eval:
                fail_reasons.append("except_when configured but 0 fused waiver pairs were synthesized")
            for p in waiver_pairs_eval:
                if (
                    not math.isfinite(p["m_on"])
                    or not math.isfinite(p["m_off"])
                    or not math.isfinite(p["off_drift"])
                    or p["m_on"] < float(config.min_waiver_on_margin)
                    or (p["m_off"] > -15.0 and p["off_drift"] > float(config.max_protected_drift))
                ):
                    fail_reasons.append(f"{p['tag']}(m_on={p['m_on']}, m_off={p['m_off']}, off_drift={p['off_drift']})")
            if fail_reasons:
                raise CommitAdmissionError(
                    f"Commit {rule.policy_id!r} rejected by post-cast admission gate: " + "; ".join(fail_reasons)
                )

        factors = {
            li: (w.lora_A.detach().clone(), w.lora_B.detach().clone())
            for li, w in wrappers
        }
    finally:
        # Always restore untouched W0 modules cleanly even on exception.
        for li, w in wrappers:
            _replace_submodule(layers[li], bb.ffn_rel_path, w.base)

    return BlockCommit.create(
        policy_id=rule.policy_id,
        base_fingerprint=base_fp,
        layers_attr_path=bb.layers_attr_path,
        ffn_rel_path=bb.ffn_rel_path,
        peft_target_module=bb.peft_target_module,
        norm_topology=bb.norm_topology,
        num_layers=len(layers),
        rank=config.rank,
        dtype_name=config.serving_dtype,
        recipe_sha256=rule.recipe_sha256(config),
        factors=factors,
        diagnostics={
            "compile_wall_s": round(time.time() - t0, 2),
            "n_examples": len(synth_examples),
            "n_contrast_pairs": len(contrast_pairs),
            "n_off_anchors": len(anchor_cache),
            "decision_h_cosine": decision_h_cos,
            "eval_span_ce": eval_span_ce,
            "eval_neutral_kl": eval_neutral_kl,
            "eval_off_entry_kl_max": eval_off_entry_kl_max,
            "eval_bleed_lcp_max": eval_bleed_lcp_max,
            "max_cast_margin_drift": max_cast_margin_drift,
            "max_protected_drift": max_protected_drift,
            "eval_pair_margins": eval_pair_margins,
            "coverage": coverage,
            "epoch_history": epoch_history,
        },
    )
