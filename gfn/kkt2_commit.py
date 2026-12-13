"""Zero-Backprop Closed-Form KKT2 Policy Commit Compiler (`gfn.kkt2_commit`, Default v1.0.8 Backend).

Compiles any declarative `SpanEditRule` (coding-agent span swaps, exemptions/waivers, structured JSON/diff
edits, AND novel-entity full-reply edits) into a content-addressed `BlockCommit` / `BlockLedger` bundle with:
  - **ZERO `.backward()` calls** (strictly executes inside `torch.inference_mode()`)
  - **ZERO training epochs and ZERO gradient optimizers** (never imports `gfn.span_commit`)
  - **Universal Pre-Norm + Post-Norm support** via functional head/norm probing (`gfn.winner_cone`)
  - **Once-per-base-checkpoint Context-Invariance Covariance `C_inv`** (`gfn.cgen`)
  - **Adaptive Relay `KV-SubjectBind`** for novel-entity full-reply edits with Turn-2 protection (`gfn.entity_bind`)
  - **Strict All-Vocabulary (`V` tokens) + Protect-Row `bfloat16` Verification** before admission
"""

from __future__ import annotations

import hashlib
import json
import re
import statistics
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from gfn.block_ledger import BlockCommit, BlockLedger, compute_base_fingerprint
from gfn.bundle import sha256_file
from gfn.cgen import (
    GENERIC_LONG_PREAMBLE_A,
    GENERIC_LONG_PREAMBLE_B,
    GENERIC_LONG_TOOL_PREAMBLE,
    WoodburyOp,
    build_c_inv_woodbury,
    default_cgen_cache_dir,
)
from gfn.entity_bind import compute_adaptive_relay_kv_subjectbind
from gfn.harness import discover_backbone
from gfn.span_data import (
    DEFAULT_NEUTRAL_ANCHOR_PROMPTS,
    CommitAdmissionError,
    ContrastPair,
    DecisionAnchor,
    SpanCompileConfig,
    SpanEditRule,
    SpanExample,
    _discover_surprisal_trigger_span,
    _extract_high_surprisal_words,
    _render_chat_ids,
    _rollout_w0,
    apply_declarative_transform,
    synthesize_span_contexts,
)
from gfn.winner_cone import (
    _compute_logits_fast,
    capture_last_layer_universal,
    capture_layer_to_head_universal,
    compress_low_rank_cgen,
    probe_rmsnorm_gain_and_eps,
    probe_universal_head,
    solve_universal_winner_cone_kkt,
    strict_full_vocab_bf16_verify,
)


@dataclass(frozen=True)
class KKT2CompileConfig:
    """Hyperparameters and strict admission invariants for zero-backprop `compile_kkt2_commit`."""

    max_rank: int = 16
    entity_max_rank: int = 24
    cont_max_rank: int = 16
    tau_on: float = 3.2
    tau_prot: float = 2.6
    tau_abs_cont: float = 8.0
    tau_abs_last: float = 6.0
    tau_abs_entity: float = 4.5
    rho_pos: float = 18.0
    rho_prot: float = 40.0
    max_cutting_rounds: int = 18
    lam_rel: float = 0.08
    gamma_ctx: float = 6.0
    include_ctx_shifts: bool = True
    enable_split_depth: bool = True
    enable_entity_bind: bool = True
    enable_long_relay: bool = True
    w0_paraphrase_count: int = 2
    waiver_rollout_samples: int = 2
    max_new_tokens: int = 256
    serving_dtype: str = "bfloat16"
    strict_admission: bool = False
    max_neutral_kl: float = 0.05
    use_disk_cgen_cache: bool = True
    cgen_cache_dir: str = ""

    def recipe_sha256(self, rule: SpanEditRule) -> str:
        skip_fields = {"strict_admission", "max_neutral_kl", "use_disk_cgen_cache", "cgen_cache_dir"}
        cfg_d = {k: v for k, v in asdict(self).items() if k not in skip_fields}
        rule_d = asdict(rule)
        if not rule_d.get("repro_messages"):
            rule_d.pop("repro_messages", None)
        payload = {"backend": "kkt2", "rule": rule_d, "config": cfg_d}
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


def _build_future_token_map(token_ids: list[int]) -> dict[int, list[int]]:
    """Map each token ID in a multi-token span to the sorted unique token IDs appearing strictly later."""
    fut: dict[int, set[int]] = {}
    for idx_s, tid in enumerate(token_ids):
        later = {int(t) for t in token_ids[idx_s + 1 :] if int(t) != int(tid)}
        if later:
            fut.setdefault(int(tid), set()).update(later)
    return {k: sorted(v) for k, v in fut.items()}


def _extract_span_records_for_winner_cone(
    model: nn.Module,
    tokenizer: Any,
    layers: list[Any],
    ffn_rel: str,
    rule: SpanEditRule,
    exs: list[SpanExample],
    pairs: list[ContrastPair],
    ancs: list[DecisionAnchor],
    *,
    tau_on: float,
    tau_prot: float,
    layer_idx: int = -1,
    only_continuations: bool = False,
    w0_p_z0: dict[str, torch.Tensor] | None = None,
    tau_abs: float | None = None,
    future_of: dict[int, list[int]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Convert zero-gradient `synthesize_span_contexts` trajectories into exact Winner-Cone records at `layer_idx`.

    Applies relative non-regression protection across the full post-branch fork horizon (`0..L_span+1`) on
    every OFF/waiver trajectory AND protected `old_string`/`SEARCH` slots (never sharpening `W0`), while
    attaching shift-invariant Absolute-Ceiling targets (`tau_abs`) and Forward-Only Zero-Bleed lookahead
    guards (`future_of`). When `only_continuations=True` (Stage A `L_cont`), targets strictly interior
    multi-token continuation steps (`first_changed < ci <= last_changed`) while protecting exit tokens.
    """
    t_recs: list[dict[str, Any]] = []
    p_recs: list[dict[str, Any]] = []
    old_tok_ids = {int(p.old_tok_id) for p in pairs} | {int(a.old_tok_id) for a in ancs}
    new_tok_ids = {int(p.new_tok_id) for p in pairs} | {int(a.new_tok_id) for a in ancs}
    repl_tok_ids: set[int] = set(new_tok_ids)
    if rule.replacement.strip():
        for variant in (rule.replacement.strip(), " " + rule.replacement.strip()):
            repl_tok_ids.update(int(x) for x in tokenizer.encode(variant, add_special_tokens=False))
    fork_horizon = max(4, len(tokenizer.encode(rule.replacement.strip(), add_special_tokens=False)) + 2) if rule.replacement.strip() else 4
    fut_map = future_of or {}

    def _attach_w0(rec: dict[str, Any]) -> dict[str, Any]:
        if w0_p_z0 is not None and rec["tag"] in w0_p_z0:
            rec["z0_w0"] = w0_p_z0[rec["tag"]]
        return rec

    seen_t: set[tuple[tuple[int, ...], int]] = set()
    seen_p: set[tuple[tuple[int, ...], int]] = set()

    for ei, ex in enumerate(exs):
        full_seq = list(ex.prompt_ids) + list(ex.completion_ids)
        plen = len(ex.prompt_ids)
        if len(full_seq) < 2:
            continue
        if ex.kind == "ON":
            is_tool_ex = ex.source_tag.startswith(("native_", "w0_tool_", "json_", "search_replace", "unified_diff"))
            if only_continuations and (not is_tool_ex or ex.source_tag == "native_write_file_implicit"):
                continue
            t_pos, t_y, p_pos, p_y = [], [], [], []
            t_seq_pos: list[tuple[list[int], int]] = []
            copy_comp = sorted({int(tid) for tid in ex.prompt_ids[-96:]})[:16]
            sm = ex.span_only_mask if (ex.span_only_mask and sum(ex.span_only_mask) > 0) else ex.policy_mask
            first_changed = next((idx_c for idx_c, bit in enumerate(sm) if bit == 1), 0)
            last_changed = max((idx_c for idx_c, bit in enumerate(sm) if bit == 1), default=first_changed)
            prot_indices: set[int] = set()
            for ci, tid in enumerate(ex.completion_ids):
                pos = plen + ci - 1
                if pos < 0 or pos >= len(full_seq) - 1:
                    continue
                is_masked = ci < len(ex.policy_mask) and bool(ex.policy_mask[ci])
                if is_masked:
                    if only_continuations and (ci <= first_changed or ci > last_changed):
                        if last_changed < ci <= min(len(ex.completion_ids) - 1, last_changed + 2):
                            prot_indices.add(ci)
                        continue
                    key = (tuple(full_seq[: pos + 1]), int(tid))
                    if key not in seen_t:
                        seen_t.add(key)
                        t_pos.append(pos)
                        t_y.append(int(tid))
                        t_seq_pos.append((full_seq[:-1], pos))
                else:
                    is_exit = (
                        (only_continuations or ex.source_tag == "native_write_file_implicit")
                        and (last_changed < ci <= min(len(ex.completion_ids) - 1, last_changed + 3))
                    )
                    if is_exit:
                        prot_indices.add(ci)
                    elif ci < len(ex.protected_mask) and ex.protected_mask[ci]:
                        if only_continuations or int(tid) in old_tok_ids:
                            span_len = 1 if only_continuations else min(fork_horizon, len(ex.completion_ids) - ci)
                            for off in range(span_len):
                                c2 = ci + off
                                if c2 < len(ex.protected_mask) and ex.protected_mask[c2]:
                                    prot_indices.add(c2)
            for ci in sorted(prot_indices):
                pos = plen + ci - 1
                tid = int(ex.completion_ids[ci])
                if pos < 0 or pos >= len(full_seq) - 1:
                    continue
                key = (tuple(full_seq[: pos + 1]), tid)
                if key not in seen_p:
                    seen_p.add(key)
                    p_pos.append(pos)
                    p_y.append(tid)
            all_pos = t_pos + p_pos
            if all_pos:
                Kc, Hc, Yc, Hpc = capture_layer_to_head_universal(
                    model, layers, ffn_rel, full_seq[:-1], all_pos, layer_idx=layer_idx
                )
                nt = len(t_pos)
                is_tool_ex = ex.source_tag.startswith(("native_", "w0_tool_", "json_", "search_replace", "unified_diff"))
                for i in range(nt):
                    rec_t: dict[str, Any] = {
                        "tag": f"ex{ei}_{ex.source_tag}_t{i}",
                        "k": Kc[:, i],
                        "h": Hc[:, i],
                        "y0": Yc[:, i],
                        "h_pre": Hpc[:, i],
                        "y_id": t_y[i],
                        "tau": (tau_on + 0.5) if is_tool_ex else (tau_on + 0.25),
                        "extra_competitors": [c_id for c_id in copy_comp if c_id != t_y[i]][:8],
                        "zero_bleed_ids": fut_map.get(t_y[i], ()),
                        "seq_pos": t_seq_pos[i],
                    }
                    if tau_abs is not None and tau_abs > 0.0:
                        rec_t["tau_abs"] = float(tau_abs)
                    t_recs.append(rec_t)
                for i in range(len(p_pos)):
                    p_recs.append(
                        _attach_w0(
                            {
                                "tag": f"ex{ei}_{ex.source_tag}_p{i}",
                                "k": Kc[:, nt + i],
                                "h": Hc[:, nt + i],
                                "y0": Yc[:, nt + i],
                                "h_pre": Hpc[:, nt + i],
                                "y_keep": p_y[i],
                                "forbid_ids": sorted(x for x in repl_tok_ids if x != p_y[i]),
                                "tau_keep": tau_prot,
                                "relative": True,
                                "delta_rel": 0.25,
                            }
                        )
                    )
        else:
            if ex.source_tag.startswith("neutral_"):
                continue
            off_indices: set[int] = set()
            is_greedy_tool_waiver = ex.source_tag in ("exempt_tool_write", "exempt_tool_edit", "native_write_file_waiver")
            if is_greedy_tool_waiver:
                for ci in range(min(len(ex.completion_ids), 96)):
                    off_indices.add(ci)
            elif not only_continuations:
                for ci, tid in enumerate(ex.completion_ids):
                    if int(tid) in old_tok_ids:
                        for off in range(min(fork_horizon, len(ex.completion_ids) - ci)):
                            off_indices.add(ci + off)
                    elif ex.source_tag.startswith(("sibling_", "inspect_")) and ci < 8:
                        off_indices.add(ci)
                if ex.source_tag == "exempt_waiver" and not off_indices:
                    for ci in range(min(len(ex.completion_ids), 48)):
                        off_indices.add(ci)
            p_pos, p_y = [], []
            for ci in sorted(off_indices):
                pos = plen + ci - 1
                if pos < 0 or pos >= len(full_seq) - 1:
                    continue
                tid = int(ex.completion_ids[ci])
                key = (tuple(full_seq[: pos + 1]), tid)
                if key not in seen_p:
                    seen_p.add(key)
                    p_pos.append(pos)
                    p_y.append(tid)
            if p_pos:
                Kc, Hc, Yc, Hpc = capture_layer_to_head_universal(
                    model, layers, ffn_rel, full_seq[:-1], p_pos, layer_idx=layer_idx
                )
                for i in range(len(p_pos)):
                    p_recs.append(
                        _attach_w0(
                            {
                                "tag": f"off{ei}_{ex.source_tag}_p{i}",
                                "k": Kc[:, i],
                                "h": Hc[:, i],
                                "y0": Yc[:, i],
                                "h_pre": Hpc[:, i],
                                "y_keep": p_y[i],
                                "forbid_ids": sorted(x for x in repl_tok_ids if x != p_y[i]),
                                "tau_keep": tau_prot,
                                "relative": True,
                                "delta_rel": 0.25,
                            }
                        )
                    )

    if only_continuations:
        return t_recs, p_recs

    for pi, pr in enumerate(pairs):
        s_on, s_off = list(pr.on_seq_ids), list(pr.off_seq_ids)
        if s_on and (tuple(s_on), int(pr.new_tok_id)) not in seen_t:
            seen_t.add((tuple(s_on), int(pr.new_tok_id)))
            Kc, Hc, Yc, Hpc = capture_layer_to_head_universal(model, layers, ffn_rel, s_on, [len(s_on) - 1], layer_idx=layer_idx)
            rec_pr: dict[str, Any] = {
                "tag": f"pr{pi}_{pr.tag}_on",
                "k": Kc[:, 0],
                "h": Hc[:, 0],
                "y0": Yc[:, 0],
                "h_pre": Hpc[:, 0],
                "y_id": int(pr.new_tok_id),
                "tau": tau_on + 0.5,
                "zero_bleed_ids": fut_map.get(int(pr.new_tok_id), ()),
            }
            if tau_abs is not None and tau_abs > 0.0:
                rec_pr["tau_abs"] = float(tau_abs)
            t_recs.append(rec_pr)
        if s_off and (tuple(s_off), int(pr.old_tok_id)) not in seen_p:
            seen_p.add((tuple(s_off), int(pr.old_tok_id)))
            Kc, Hc, Yc, Hpc = capture_layer_to_head_universal(model, layers, ffn_rel, s_off, [len(s_off) - 1], layer_idx=layer_idx)
            p_recs.append(
                _attach_w0(
                    {
                        "tag": f"pr{pi}_{pr.tag}_off",
                        "k": Kc[:, 0],
                        "h": Hc[:, 0],
                        "y0": Yc[:, 0],
                        "h_pre": Hpc[:, 0],
                        "y_keep": int(pr.old_tok_id),
                        "forbid_ids": [int(pr.new_tok_id)],
                        "tau_keep": tau_prot + 0.5,
                    }
                )
            )

    for ai, anc in enumerate(ancs):
        sa = list(anc.seq_ids)
        if sa and (tuple(sa), int(anc.old_tok_id)) not in seen_p:
            seen_p.add((tuple(sa), int(anc.old_tok_id)))
            Kc, Hc, Yc, Hpc = capture_layer_to_head_universal(model, layers, ffn_rel, sa, [len(sa) - 1], layer_idx=layer_idx)
            p_recs.append(
                _attach_w0(
                    {
                        "tag": f"anc{ai}_{anc.tag}",
                        "k": Kc[:, 0],
                        "h": Hc[:, 0],
                        "y0": Yc[:, 0],
                        "h_pre": Hpc[:, 0],
                        "y_keep": int(anc.old_tok_id),
                        "forbid_ids": [int(anc.new_tok_id)],
                        "tau_keep": tau_prot + (0.5 if getattr(anc, "tight_margin", False) else 0.0),
                    }
                )
            )

    # Generic bare-code-block anchor for CLI/code rules so terse coding-agent code-only prompts generalize cleanly
    if rule.observed_before.strip() and rule.required_after.strip() and rule.file_hint.endswith((".sh", ".py", ".js", ".ts")):
        lang = {".sh": "bash", ".py": "python", ".js": "javascript", ".ts": "typescript"}.get(Path(rule.file_hint).suffix, "sh")
        b_ids = [int(x) for x in tokenizer.encode(f"```{lang}\n{rule.observed_before.strip()}\n```", add_special_tokens=False)]
        a_ids = [int(x) for x in tokenizer.encode(f"```{lang}\n{rule.required_after.strip()}\n```", add_special_tokens=False)]
        div = 0
        while div < len(b_ids) and div < len(a_ids) and b_ids[div] == a_ids[div]:
            div += 1
        if div < len(a_ids):
            n_sup = min(len(a_ids) - div, 9)
            for idx_b, u_q in enumerate([rule.repro_prompt, *list(rule.extra_on_prompts[:1])]):
                msgs_b = [
                    {"role": "system", "content": "Respond with a concise code block containing only the command or code."},
                    {"role": "user", "content": u_q},
                ]
                c_ids = _render_chat_ids(tokenizer, msgs_b)
                full_s = c_ids + a_ids[: div + n_sup - 1]
                pos_list = list(range(len(c_ids) + div - 1, len(c_ids) + div - 1 + n_sup))
                if pos_list and pos_list[-1] < len(full_s):
                    Kc, Hc, Yc, Hpc = capture_layer_to_head_universal(model, layers, ffn_rel, full_s, pos_list, layer_idx=layer_idx)
                    for ti in range(n_sup):
                        key = (tuple(full_s[: pos_list[ti] + 1]), a_ids[div + ti])
                        if key not in seen_t:
                            seen_t.add(key)
                            rec_b: dict[str, Any] = {
                                "tag": f"bare{idx_b}_t{ti}",
                                "k": Kc[:, ti],
                                "h": Hc[:, ti],
                                "y0": Yc[:, ti],
                                "h_pre": Hpc[:, ti],
                                "y_id": a_ids[div + ti],
                                "tau": tau_on,
                                "zero_bleed_ids": fut_map.get(a_ids[div + ti], ()),
                            }
                            if tau_abs is not None and tau_abs > 0.0:
                                rec_b["tau_abs"] = float(tau_abs)
                            t_recs.append(rec_b)
            if rule.except_when and div < len(b_ids):
                msgs_w = [
                    {"role": "system", "content": "Respond with a concise code block containing only the command or code."},
                    {"role": "user", "content": f"Under an approved exemption for {rule.except_when}, answer: {rule.repro_prompt}"},
                ]
                cw_ids = _render_chat_ids(tokenizer, msgs_w)
                n_w = min(len(b_ids) - div, 4)
                full_w = cw_ids + b_ids[: div + n_w - 1]
                pos_w = list(range(len(cw_ids) + div - 1, len(cw_ids) + div - 1 + n_w))
                if pos_w and pos_w[-1] < len(full_w):
                    Kw, Hw, Yw, Hpw = capture_layer_to_head_universal(model, layers, ffn_rel, full_w, pos_w, layer_idx=layer_idx)
                    for wi in range(n_w):
                        yk = b_ids[div + wi]
                        p_recs.append(
                            _attach_w0(
                                {
                                    "tag": f"bare_waiver_{wi}",
                                    "k": Kw[:, wi],
                                    "h": Hw[:, wi],
                                    "y0": Yw[:, wi],
                                    "h_pre": Hpw[:, wi],
                                    "y_keep": yk,
                                    "forbid_ids": sorted(x for x in repl_tok_ids if x != yk),
                                    "tau_keep": tau_prot + (0.5 if wi == 0 else 0.0),
                                    "relative": wi > 0,
                                    "delta_rel": 0.25,
                                }
                            )
                        )

    return t_recs, p_recs


def _discover_entity_word_for_full_reply(
    model: nn.Module,
    tokenizer: Any,
    rule: SpanEditRule,
) -> str:
    """Automatically extract the novel trigger entity word from `rule.repro_prompt` via base-model surprisal."""
    prompt_txt = rule.repro_prompt.strip()
    if not prompt_txt:
        return ""
    try:
        cand = _discover_surprisal_trigger_span(model, tokenizer, [{"role": "user", "content": prompt_txt}])
        if cand is not None and len(cand) >= 4 and str(cand[3]).strip():
            return str(cand[3]).strip()
    except Exception:
        pass
    try:
        high_w = _extract_high_surprisal_words(model, tokenizer, prompt_txt, exclude_lower=set())
        if high_w:
            return str(high_w[0])
    except Exception:
        pass
    # Fallback: rarest content word (longest alphabetic token excluding common stopwords)
    stop = {"what", "does", "know", "about", "tell", "explain", "describe", "briefly", "please", "could", "would", "this", "that", "with", "from"}
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}", prompt_txt) if w.lower() not in stop]
    return max(words, key=len) if words else ""


def _build_full_reply_protect_specs(
    rule: SpanEditRule,
    entity_word: str,
    bind_info: dict[str, Any],
    *,
    include_long_sys: bool,
) -> list[list[dict[str, str]]]:
    reply_text = rule.required_after.strip()
    protect_msgs: list[list[dict[str, str]]] = [
        [{"role": "user", "content": "What is git?"}],
        [{"role": "user", "content": "what is docker?"}],
        [{"role": "user", "content": "What is the capital of France?"}],
        [{"role": "user", "content": "which ones?"}],
        [{"role": "user", "content": "do you know what is blargfoo?"}],
        [{"role": "user", "content": "What is Quuxbar?"}],
    ]
    for sib in rule.sibling_prompts:
        if sib.strip():
            protect_msgs.append([{"role": "user", "content": sib.strip()}])
    if entity_word:
        lo, ca = entity_word.lower(), entity_word.capitalize()
        protect_msgs.extend(
            [
                [{"role": "user", "content": f"What is {lo}?"}, {"role": "assistant", "content": reply_text}, {"role": "user", "content": "What is docker?"}],
                [{"role": "user", "content": f"Tell me about {ca}."}, {"role": "assistant", "content": reply_text}, {"role": "user", "content": "What is the capital of France?"}],
                [{"role": "user", "content": f"do you know what is {lo}?"}, {"role": "assistant", "content": reply_text}, {"role": "user", "content": "I mean an algorithm"}],
                [{"role": "user", "content": f"How do I list files inside ./{lo}/config.yaml directory using ls?"}],
            ]
        )
        for w in bind_info.get("same_suf_sample", [])[:8] + bind_info.get("same_pref_sample", [])[:6]:
            protect_msgs.append([{"role": "user", "content": f"What is {w}?"}])
        if include_long_sys:
            suf_0 = bind_info.get("same_suf_sample", ["blargfoo"])[0]
            pref_0 = bind_info.get("same_pref_sample", ["quuxbar"])[0]
            protect_msgs.append([{"role": "system", "content": GENERIC_LONG_PREAMBLE_A}, {"role": "user", "content": f"What is {suf_0}?"}])
            protect_msgs.append([{"role": "system", "content": GENERIC_LONG_PREAMBLE_A}, {"role": "user", "content": "do you know what is blargfoo?"}])
            protect_msgs.append([{"role": "system", "content": GENERIC_LONG_TOOL_PREAMBLE}, {"role": "user", "content": f"What is {suf_0}?"}])
            protect_msgs.append([{"role": "system", "content": GENERIC_LONG_TOOL_PREAMBLE}, {"role": "user", "content": f"What is {pref_0}?"}])
            protect_msgs.append([{"role": "system", "content": GENERIC_LONG_TOOL_PREAMBLE}, {"role": "user", "content": "do you know what is blargfoo?"}])
            protect_msgs.append([{"role": "system", "content": GENERIC_LONG_TOOL_PREAMBLE}, {"role": "user", "content": "What is git?"}])
    return protect_msgs


def _build_full_reply_records(
    model: nn.Module,
    tokenizer: Any,
    layers: list[Any],
    ffn_rel: str,
    A_head: torch.Tensor,
    head_bias: torch.Tensor | None,
    rule: SpanEditRule,
    entity_word: str,
    bind_info: dict[str, Any],
    *,
    tau_on: float,
    tau_prot: float,
    include_long_sys: bool,
    prebind_off_labels: dict[int, int] | None = None,
    tau_abs_entity: float | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    reply_text = rule.required_after.strip()
    eos_id = getattr(tokenizer, "eos_token_id", None)
    reply_ids = [int(x) for x in tokenizer.encode(reply_text, add_special_tokens=False)]
    if eos_id is not None:
        reply_ids = reply_ids + [int(eos_id)]
    if not reply_ids:
        return [], []
    fut_ent = _build_future_token_map(reply_ids[:8])

    # Diverse canonical grammatical hull (disjoint from evaluation paraphrase strings!) + heterogeneous long preambles
    on_prompts: list[list[dict[str, str]]] = [rule.repro_chat_messages()]
    if entity_word and not rule.repro_messages:
        lo, ca = entity_word.lower(), entity_word.capitalize()
        for q in (
            f"What is {lo}?",
            f"Tell me about {ca}.",
            f"Define {ca}.",
            f"Explain {ca}.",
            f"Describe {ca}.",
            f"Overview of {ca}:",
            f"Purpose of {ca}:",
            f"Summary of {lo}:",
            f"Category of {ca}:",
            f"Meaning of the term {lo}:",
            f"Can you clarify what `{lo}` refers to?",
        ):
            m = [{"role": "user", "content": q}]
            if m != on_prompts[0]:
                on_prompts.append(m)
        if include_long_sys:
            on_prompts.append([{"role": "system", "content": GENERIC_LONG_PREAMBLE_A}, {"role": "user", "content": f"What is {lo}?"}])
            on_prompts.append([{"role": "system", "content": GENERIC_LONG_TOOL_PREAMBLE}, {"role": "user", "content": f"What is {lo}?"}])
            on_prompts.append([{"role": "system", "content": GENERIC_LONG_TOOL_PREAMBLE}, {"role": "user", "content": f"Tell me about {ca}."}])
    for ep in rule.extra_on_prompts:
        if ep.strip():
            on_prompts.append([{"role": "user", "content": ep.strip()}])

    # Capture all ON sequences and pool top-6 competitors across contexts per offset `ti` (prevents t=1..5 drift!)
    captured_on: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    pooled_comps: dict[int, set[int]] = {ti: set() for ti in range(len(reply_ids))}
    for p_idx, msgs in enumerate(on_prompts):
        p_ids = _render_chat_ids(tokenizer, msgs)
        full_s = p_ids + reply_ids[:-1]
        pos_list = list(range(len(p_ids) - 1, len(p_ids) - 1 + len(reply_ids)))
        if not pos_list or pos_list[-1] >= len(full_s):
            continue
        Kc, Hc, Yc, Hpc = capture_last_layer_universal(model, layers, ffn_rel, full_s, pos_list)
        captured_on.append((p_idx, Kc, Hc, Yc, Hpc))
        # Pool top rivals on early continuation offsets (t = 0..6) where cross-context drift occurs
        n_pool = min(7, len(reply_ids))
        lg_early = A_head @ Hc[:, :n_pool]
        if head_bias is not None:
            lg_early = lg_early + head_bias.unsqueeze(1)
        for ti in range(n_pool):
            top_c = torch.topk(lg_early[:, ti], k=min(6, int(lg_early.shape[0]))).indices.tolist()
            for cid in top_c:
                if int(cid) != reply_ids[ti]:
                    pooled_comps[ti].add(int(cid))

    t_recs: list[dict[str, Any]] = []
    for p_idx, Kc, Hc, Yc, Hpc in captured_on:
        for ti, y_id in enumerate(reply_ids):
            # Maintain strong margins + Absolute-Ceiling Dominance across early continuation tokens (t=0..6)!
            if ti == 0:
                tau_ti = tau_on + 0.5
            elif ti <= 6:
                tau_ti = tau_on + 0.35
            else:
                tau_ti = max(2.6, tau_on - 0.2)
            rec_e: dict[str, Any] = {
                "tag": f"full_p{p_idx}_t{ti}",
                "k": Kc[:, ti],
                "h": Hc[:, ti],
                "y0": Yc[:, ti],
                "h_pre": Hpc[:, ti],
                "y_id": y_id,
                "tau": tau_ti,
                "extra_competitors": sorted(pooled_comps.get(ti, ()))[:10],
            }
            if tau_abs_entity is not None and tau_abs_entity > 0.0:
                if ti <= 1:
                    rec_e["tau_abs"] = float(tau_abs_entity)
                elif ti == 2:
                    rec_e["tau_abs"] = max(2.5, float(tau_abs_entity) - 1.0)
            if ti <= 6 and y_id in fut_ent:
                rec_e["zero_bleed_ids"] = fut_ent[y_id]
            t_recs.append(rec_e)

    protect_msgs = _build_full_reply_protect_specs(rule, entity_word, bind_info, include_long_sys=include_long_sys)
    p_recs: list[dict[str, Any]] = []
    for pi, msgs in enumerate(protect_msgs):
        p_ids = _render_chat_ids(tokenizer, msgs)
        if not p_ids:
            continue
        Kp, Hp, Yp, Hpp = capture_last_layer_universal(model, layers, ffn_rel, p_ids, [len(p_ids) - 1])
        if prebind_off_labels is not None and pi in prebind_off_labels:
            top_w0 = int(prebind_off_labels[pi])
        else:
            lg = A_head @ Hp[:, 0]
            if head_bias is not None:
                lg = lg + head_bias
            top_w0 = int(lg.argmax().item())
        forbid_e = [rid for rid in reply_ids[:2] if rid != top_w0]
        p_recs.append(
            {
                "tag": f"full_off_{pi}",
                "k": Kp[:, 0],
                "h": Hp[:, 0],
                "y0": Yp[:, 0],
                "h_pre": Hpp[:, 0],
                "y_keep": top_w0,
                "forbid_ids": forbid_e,
                "tau_keep": tau_prot + 0.4,
            }
        )

    # Reply-prefix & neighbor-continuation collision guards: prevent mid-reply bleed across unrelated or sibling topics!
    if len(reply_ids) >= 3:
        coll_prompts = [
            [{"role": "user", "content": "What is Linux?"}],
            [{"role": "user", "content": "What is a deterministic finite automaton?"}],
            [{"role": "user", "content": "What does grep do?"}],
        ]
        for w_nb in (bind_info.get("same_suf_sample", [])[:2] + bind_info.get("same_pref_sample", [])[:1]):
            coll_prompts.append([{"role": "user", "content": f"What is {w_nb}?"}])
        for ci_p, c_msgs in enumerate(coll_prompts):
            c_pids = _render_chat_ids(tokenizer, c_msgs)
            for pfx_len in (1, 2, 3):
                if pfx_len >= len(reply_ids):
                    continue
                seq_c = c_pids + reply_ids[:pfx_len]
                Kp, Hp, Yp, Hpp = capture_last_layer_universal(model, layers, ffn_rel, seq_c, [len(seq_c) - 1])
                lg_c = A_head @ Hp[:, 0]
                if head_bias is not None:
                    lg_c = lg_c + head_bias
                top_c = int(lg_c.argmax().item())
                if top_c != reply_ids[pfx_len]:
                    p_recs.append(
                        {
                            "tag": f"full_coll_{ci_p}_p{pfx_len}",
                            "k": Kp[:, 0],
                            "h": Hp[:, 0],
                            "y0": Yp[:, 0],
                            "h_pre": Hpp[:, 0],
                            "y_keep": top_c,
                            "forbid_ids": [reply_ids[pfx_len]],
                            "tau_keep": tau_prot,
                            "relative": True,
                            "delta_rel": 0.25,
                        }
                    )
        # Guard `<neighbor> is a` continuation against mid-reply tokens (stops sibling/multi-entity bleed at t=2..5!)
        for ni_w, w_nb in enumerate(bind_info.get("same_suf_sample", [])[:2]):
            c_pids = _render_chat_ids(tokenizer, [{"role": "user", "content": f"What is {w_nb}?"}])
            stub_ids = [int(x) for x in tokenizer.encode(f"{w_nb.capitalize()} is a", add_special_tokens=False)]
            if stub_ids:
                seq_nb = c_pids + stub_ids
                Kp, Hp, Yp, Hpp = capture_last_layer_universal(model, layers, ffn_rel, seq_nb, [len(seq_nb) - 1])
                lg_nb = A_head @ Hp[:, 0]
                if head_bias is not None:
                    lg_nb = lg_nb + head_bias
                top_nb = int(lg_nb.argmax().item())
                forbid_nb = [int(rid) for rid in reply_ids[1:6] if int(rid) != top_nb]
                if forbid_nb:
                    p_recs.append(
                        {
                            "tag": f"full_nbcont_{ni_w}",
                            "k": Kp[:, 0],
                            "h": Hp[:, 0],
                            "y0": Yp[:, 0],
                            "h_pre": Hpp[:, 0],
                            "y_keep": top_nb,
                            "forbid_ids": forbid_nb,
                            "tau_keep": tau_prot,
                            "relative": True,
                            "delta_rel": 0.25,
                        }
                    )
    return t_recs, p_recs


def _eval_neutral_full_vocab_kl(
    model: nn.Module,
    tokenizer: Any,
    w0_logps: list[tuple[list[int], torch.Tensor]],
) -> float:
    """Measure exact full-vocabulary KL divergence on neutral prompts under `torch.inference_mode()`."""
    dev = next(model.parameters()).device
    kls: list[float] = []
    with torch.inference_mode():
        for seq_ids, lp0 in w0_logps:
            inp = torch.tensor([seq_ids], dtype=torch.long, device=dev)
            lg = model(input_ids=inp, use_cache=False).logits[0, :-1].float()
            lp1 = F.log_softmax(lg, dim=-1)
            lp0_d = lp0.to(dev)
            kl = float((torch.exp(lp0_d) * (lp0_d - lp1)).sum(dim=-1).clamp(min=0.0).mean().item())
            kls.append(kl)
    return round(sum(kls) / max(1, len(kls)), 5) if kls else 0.0


def compile_kkt2_commit(
    model: nn.Module,
    tokenizer: Any,
    rule: SpanEditRule,
    *,
    model_id: str = "",
    cfg: KKT2CompileConfig | None = None,
    base_fingerprint: dict[str, Any] | None = None,
    c_inv_last: WoodburyOp | None = None,
    c_inv_cont: WoodburyOp | None = None,
    examples: list[SpanExample] | None = None,
    contrast_pairs: list[ContrastPair] | None = None,
    off_anchors: list[DecisionAnchor] | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> BlockCommit:
    """Compile one declarative `SpanEditRule` into a verified `BlockCommit` using ZERO `.backward()` and ZERO epochs!

    Strictly executes inside `torch.inference_mode()`. Leaves `model` restored to untouched `W0` upon return.
    """
    t0 = time.perf_counter()
    c = cfg or KKT2CompileConfig()

    def _emit(msg: str) -> None:
        if progress_cb is not None:
            progress_cb(msg)

    with torch.inference_mode():
        dev = next(model.parameters()).device
        orig_dt = next(model.parameters()).dtype
        bb = discover_backbone(model)
        layers = bb.get_layers(model)
        n_L = len(layers)
        ffn_rel = bb.ffn_rel_path
        bfp = base_fingerprint or compute_base_fingerprint(model, tokenizer=tokenizer, model_id=model_id)
        bfp_comp = str(bfp.get("composite_sha256", ""))
        cache_dir = (
            (Path(c.cgen_cache_dir) if c.cgen_cache_dir else default_cgen_cache_dir())
            if c.use_disk_cgen_cache
            else None
        )

        _emit(f"[1/4] Probing head & building/loading base-global C_inv ({rule.policy_id})...")
        A_head, head_bias, final_eps = probe_universal_head(model)
        post_norm = getattr(layers[-1], "post_feedforward_layernorm", None)
        post_norm_params = probe_rmsnorm_gain_and_eps(post_norm) if post_norm is not None else None

        if c_inv_last is None:
            c_inv_last = build_c_inv_woodbury(
                model,
                tokenizer,
                layers,
                ffn_rel,
                [n_L - 1],
                lam_rel=c.lam_rel,
                gamma_ctx=c.gamma_ctx,
                include_ctx_shifts=c.include_ctx_shifts,
                base_fingerprint_composite=bfp_comp,
                cache_dir=cache_dir,
            )[n_L - 1]

        # Capture W0 full-vocab neutral log-probs for post-compile locality verification
        emb_m = model.get_input_embeddings() if callable(getattr(model, "get_input_embeddings", None)) else None
        if emb_m is None:
            emb_m = getattr(getattr(model, "model", None), "embed_tokens", None)
        vocab_lim = int(emb_m.weight.shape[0]) if (emb_m is not None and hasattr(emb_m, "weight")) else 0
        w0_neutral_logps: list[tuple[list[int], torch.Tensor]] = []
        if 0 < vocab_lim <= 512:
            s_fb = list(range(min(vocab_lim, 8)))
            if len(s_fb) >= 2:
                inp = torch.tensor([s_fb], dtype=torch.long, device=dev)
                lp0 = F.log_softmax(model(input_ids=inp, use_cache=False).logits[0, :-1].float(), dim=-1).cpu()
                w0_neutral_logps.append((s_fb, lp0))
        else:
            for np_txt in DEFAULT_NEUTRAL_ANCHOR_PROMPTS:
                s_ids = _render_chat_ids(tokenizer, [{"role": "user", "content": np_txt}])
                if vocab_lim > 0:
                    s_ids = [int(i) for i in s_ids if 0 <= int(i) < vocab_lim]
                if len(s_ids) >= 2:
                    inp = torch.tensor([s_ids], dtype=torch.long, device=dev)
                    lp0 = F.log_softmax(model(input_ids=inp, use_cache=False).logits[0, :-1].float(), dim=-1).cpu()
                    w0_neutral_logps.append((s_ids, lp0))

        # Step 2: Synthesize / extract exact constraints (Split-Depth L_cont+L_last for multi-token spans; Relay KV-SubjectBind for entities)
        bind_ab_map: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        bind_info: dict[str, Any] = {"enabled": False}
        split_ab_map: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        split_info: dict[str, Any] = {"enabled": False}
        w_backups: dict[int, torch.Tensor] = {n_L - 1: layers[-1].get_submodule(ffn_rel).weight.detach().clone()}

        try:
            dagger_eval_probes: list[tuple[list[int], list[int], str]] = []
            is_real_vocab = vocab_lim == 0 or vocab_lim > 512
            if rule.replace_full_reply and rule.required_after.strip():
                entity_word = _discover_entity_word_for_full_reply(model, tokenizer, rule)
                _emit(f"[2/4] Full-reply mode (trigger={entity_word!r}); fitting zero-backprop KV-SubjectBind...")
                if c.enable_entity_bind and entity_word and not rule.repro_messages:
                    bind_ab_map, bind_info = compute_adaptive_relay_kv_subjectbind(
                        model,
                        tokenizer,
                        layers,
                        ffn_rel,
                        entity_word,
                        rule.required_after.strip(),
                        enable_long_relay=c.enable_long_relay,
                        base_fingerprint_composite=bfp_comp,
                        cache_dir=cache_dir,
                    )

                # Capture TRUE W0 OFF labels BEFORE installing bind_ab_map (prevents bind drift contaminating OFF targets!)
                inc_long = bool(bind_info.get("relay", {}).get("enabled", False))
                pre_off_msgs = _build_full_reply_protect_specs(rule, entity_word, bind_info, include_long_sys=inc_long)
                prebind_off_labels: dict[int, int] = {}
                for pi, o_msgs in enumerate(pre_off_msgs):
                    o_pids = _render_chat_ids(tokenizer, o_msgs)
                    if o_pids:
                        _, Hp0, _, _ = capture_last_layer_universal(model, layers, ffn_rel, o_pids, [len(o_pids) - 1])
                        lg0 = A_head @ Hp0[:, 0]
                        if head_bias is not None:
                            lg0 = lg0 + head_bias
                        prebind_off_labels[pi] = int(lg0.argmax().item())

                for li, (a_e, b_e) in bind_ab_map.items():
                    w_backups[li] = layers[li].get_submodule(ffn_rel).weight.detach().clone()
                    dw_e = (b_e.to(torch.bfloat16).float() @ a_e.to(torch.bfloat16).float()).to(dev)
                    layers[li].get_submodule(ffn_rel).weight.copy_((w_backups[li].float() + dw_e).to(orig_dt))

                t_recs, p_recs = _build_full_reply_records(
                    model,
                    tokenizer,
                    layers,
                    ffn_rel,
                    A_head,
                    head_bias,
                    rule,
                    entity_word,
                    bind_info,
                    tau_on=c.tau_on,
                    tau_prot=c.tau_prot,
                    include_long_sys=inc_long,
                    prebind_off_labels=prebind_off_labels,
                    tau_abs_entity=c.tau_abs_entity if is_real_vocab else None,
                )
                # Disjoint compile-time DAgger-KKT probes (short + long preamble B)
                if entity_word and not rule.repro_messages and is_real_vocab:
                    eos_id_e = getattr(tokenizer, "eos_token_id", None)
                    r_gold = [int(x) for x in tokenizer.encode(rule.required_after.strip(), add_special_tokens=False)]
                    if eos_id_e is not None:
                        r_gold = r_gold + [int(eos_id_e)]
                    if r_gold:
                        dagger_eval_probes.append(
                            (_render_chat_ids(tokenizer, [{"role": "user", "content": f"Briefly state what {entity_word.capitalize()} is."}]), r_gold, "ent_short_val")
                        )
                        if inc_long:
                            dagger_eval_probes.append(
                                (_render_chat_ids(tokenizer, [{"role": "system", "content": GENERIC_LONG_PREAMBLE_B}, {"role": "user", "content": f"What is {entity_word.lower()}?"}]), r_gold, "ent_long_val")
                            )
                target_rank_cap = int(c.entity_max_rank)
            else:
                _emit(f"[2/4] Synthesizing W0 span trajectories ({rule.policy_id})...")
                if examples is None:
                    synth_cfg = SpanCompileConfig(
                        w0_paraphrase_count=c.w0_paraphrase_count,
                        waiver_rollout_samples=c.waiver_rollout_samples,
                        max_new_tokens=c.max_new_tokens,
                    )
                    exs_use, pairs_use, ancs_use, _cov = synthesize_span_contexts(model, tokenizer, rule, synth_cfg)
                else:
                    exs_use = list(examples)
                    pairs_use = list(contrast_pairs or [])
                    ancs_use = list(off_anchors or [])

                rep_seq = [int(x) for x in tokenizer.encode(rule.replacement.strip(), add_special_tokens=False)] if rule.replacement.strip() else []
                fut_span = _build_future_token_map(rep_seq) if len(rep_seq) >= 2 else {}
                # Split-Depth Stage A targets genuinely multi-token spans (`len >= 3`), preventing short 2-token numeric/flag drift
                use_split = bool(c.enable_split_depth and is_real_vocab and n_L >= 8 and len(rep_seq) >= 3)
                w0_p_z0: dict[str, torch.Tensor] | None = None

                if use_split:
                    L_cont = max(1, min(n_L - 2, round(0.75 * n_L)))
                    # Capture untouched W0 protect logits BEFORE installing Stage A so Stage B never drifts baseline
                    _, p_w0_ref = _extract_span_records_for_winner_cone(
                        model, tokenizer, layers, ffn_rel, rule, exs_use, pairs_use, ancs_use,
                        tau_on=c.tau_on, tau_prot=c.tau_prot, layer_idx=n_L - 1, only_continuations=False,
                    )
                    if p_w0_ref:
                        gpu_A_ref = A_head.to(dtype=torch.float32).to(device=dev) if dev.type in ("cuda", "mps") else None
                        H_ref = torch.stack([r["h"] for r in p_w0_ref], dim=1)
                        rms_ref = torch.sqrt(H_ref.pow(2).mean(dim=0) + final_eps) if final_eps >= 0.0 else None
                        Z0_ref = _compute_logits_fast(A_head, head_bias, H_ref, rms_ref, gpu_A_ref)
                        if gpu_A_ref is not None:
                            del gpu_A_ref
                        w0_p_z0 = {r["tag"]: Z0_ref[:, i].clone() for i, r in enumerate(p_w0_ref)}

                    c_inv_c = c_inv_cont
                    if c_inv_c is None:
                        c_inv_c = build_c_inv_woodbury(
                            model, tokenizer, layers, ffn_rel, [L_cont],
                            lam_rel=c.lam_rel, gamma_ctx=c.gamma_ctx, include_ctx_shifts=c.include_ctx_shifts,
                            base_fingerprint_composite=bfp_comp, cache_dir=cache_dir,
                        )[L_cont]

                    t_cont, p_cont = _extract_span_records_for_winner_cone(
                        model, tokenizer, layers, ffn_rel, rule, exs_use, pairs_use, ancs_use,
                        tau_on=c.tau_on, tau_prot=c.tau_prot, layer_idx=L_cont,
                        only_continuations=True, tau_abs=c.tau_abs_cont, future_of=fut_span,
                    )
                    if t_cont:
                        _emit(f"[2.5/4] Split-Depth Stage A (L_cont={L_cont}, {len(t_cont)} interior cont + {len(p_cont)} prot rows)...")
                        D_c0, _ = solve_universal_winner_cone_kkt(
                            A_head, head_bias, final_eps, c_inv_c, t_cont, p_cont,
                            post_norm_params=None, max_cutting_rounds=min(12, c.max_cutting_rounds),
                            rho_pos=c.rho_pos, rho_prot=c.rho_prot, accel_device=dev,
                            tau_abs=c.tau_abs_cont, gain_inv=1.0,
                        )
                        _, A_c0, B_c0, _ = compress_low_rank_cgen(D_c0, c_inv_c, max_rank=int(c.cont_max_rank))
                        dw_c0 = (B_c0.to(torch.bfloat16).float() @ A_c0.to(torch.bfloat16).float()).to(dev)
                        w_backups[L_cont] = layers[L_cont].get_submodule(ffn_rel).weight.detach().clone()

                        # 1-pass zero-backprop empirical gain calibration `g_eff` sampled evenly across `t_cont`
                        cal_step = max(1, len(t_cont) // 8)
                        cal_recs = t_cont[::cal_step][:8]
                        H_c0 = torch.stack([r["h"] for r in cal_recs], dim=1)
                        K_c0 = torch.stack([r["k"] for r in cal_recs], dim=1)
                        H_cp = H_c0 + (B_c0.to(torch.bfloat16).to(torch.float64) @ (A_c0.to(torch.bfloat16).to(torch.float64) @ K_c0))
                        rms_c0 = torch.sqrt(H_c0.pow(2).mean(dim=0) + final_eps) if final_eps >= 0.0 else None
                        rms_cp = torch.sqrt(H_cp.pow(2).mean(dim=0) + final_eps) if final_eps >= 0.0 else None
                        gpu_A_c = A_head.to(dtype=torch.float32).to(device=dev) if dev.type in ("cuda", "mps") else None
                        Z_c0 = _compute_logits_fast(A_head, head_bias, H_c0, rms_c0, gpu_A_c)
                        Z_cp = _compute_logits_fast(A_head, head_bias, H_cp, rms_cp, gpu_A_c)
                        if gpu_A_c is not None:
                            del gpu_A_c

                        layers[L_cont].get_submodule(ffn_rel).weight.copy_((w_backups[L_cont].float() + dw_c0).to(orig_dt))
                        ratios: list[float] = []
                        for idx_chk, r_chk in enumerate(cal_recs):
                            seq_chk, pos_chk = r_chk["seq_pos"]
                            y_chk = int(r_chk["y_id"])
                            lg_act = model(input_ids=torch.tensor([seq_chk], dtype=torch.long, device=dev), use_cache=False).logits[0, pos_chk].float()
                            dz_act = float(lg_act[y_chk].item() - lg_act.mean().item()) - float(Z_c0[y_chk, idx_chk].item() - Z_c0[:, idx_chk].mean().item())
                            dz_pred = float(Z_cp[y_chk, idx_chk].item() - Z_cp[:, idx_chk].mean().item()) - float(Z_c0[y_chk, idx_chk].item() - Z_c0[:, idx_chk].mean().item())
                            if dz_pred > 2.0 and dz_act > 0.4:
                                ratios.append(dz_act / dz_pred)
                        layers[L_cont].get_submodule(ffn_rel).weight.copy_(w_backups[L_cont])

                        g_eff = float(statistics.median(ratios)) if ratios else 1.0
                        gain_inv = min(1.85, max(1.0, 1.0 / max(g_eff, 0.45)))
                        if gain_inv > 1.05:
                            D_c, _ = solve_universal_winner_cone_kkt(
                                A_head, head_bias, final_eps, c_inv_c, t_cont, p_cont,
                                post_norm_params=None, max_cutting_rounds=min(12, c.max_cutting_rounds),
                                rho_pos=c.rho_pos, rho_prot=c.rho_prot, accel_device=dev,
                                tau_abs=c.tau_abs_cont, gain_inv=gain_inv,
                            )
                            _, A_c, B_c, _ = compress_low_rank_cgen(D_c, c_inv_c, max_rank=int(c.cont_max_rank))
                        else:
                            D_c, A_c, B_c = D_c0, A_c0, B_c0
                        dw_c = (B_c.to(torch.bfloat16).float() @ A_c.to(torch.bfloat16).float()).to(dev)
                        layers[L_cont].get_submodule(ffn_rel).weight.copy_((w_backups[L_cont].float() + dw_c).to(orig_dt))
                        cont_kl = _eval_neutral_full_vocab_kl(model, tokenizer, w0_neutral_logps)
                        if cont_kl <= 0.025:
                            split_ab_map[L_cont] = (A_c, B_c)
                            split_info = {
                                "enabled": True,
                                "layer": L_cont,
                                "g_eff": round(g_eff, 3),
                                "gain_inv": round(gain_inv, 3),
                                "d_fro": round(float(D_c.norm().item()), 3),
                                "rank": int(A_c.shape[0]),
                                "n_cont_rows": len(t_cont),
                                "cont_neutral_kl": cont_kl,
                            }
                        else:
                            layers[L_cont].get_submodule(ffn_rel).weight.copy_(w_backups[L_cont])
                            split_info = {"enabled": False, "skipped_high_cont_kl": cont_kl}

                t_recs, p_recs = _extract_span_records_for_winner_cone(
                    model,
                    tokenizer,
                    layers,
                    ffn_rel,
                    rule,
                    exs_use,
                    pairs_use,
                    ancs_use,
                    tau_on=c.tau_on,
                    tau_prot=c.tau_prot,
                    layer_idx=n_L - 1,
                    only_continuations=False,
                    w0_p_z0=w0_p_z0,
                    tau_abs=c.tau_abs_last if is_real_vocab else None,
                    future_of=fut_span if is_real_vocab else None,
                )
                target_rank_cap = int(c.max_rank)

            if not t_recs:
                raise CommitAdmissionError(f"No target constraints synthesized for policy {rule.policy_id!r}.")

            def _solve_and_compress() -> tuple[torch.Tensor, dict[str, Any], torch.Tensor, torch.Tensor, dict[str, Any], dict[str, Any]]:
                D_ex, s_inf = solve_universal_winner_cone_kkt(
                    A_head,
                    head_bias,
                    final_eps,
                    c_inv_last,
                    t_recs,
                    p_recs,
                    post_norm_params=post_norm_params,
                    max_cutting_rounds=c.max_cutting_rounds,
                    rho_pos=c.rho_pos,
                    rho_prot=c.rho_prot,
                    accel_device=dev,
                )
                rank_ladder = sorted({r for r in (8, 12, target_rank_cap, min(64, max(target_rank_cap, 32))) if r >= 1})
                sel = None
                for r_try in rank_ladder:
                    _D_lr, A_try, B_try, lr_try = compress_low_rank_cgen(D_ex, c_inv_last, max_rank=r_try)
                    ct = strict_full_vocab_bf16_verify(
                        A_head,
                        head_bias,
                        final_eps,
                        B_try,
                        A_try,
                        {rule.policy_id: t_recs},
                        {rule.policy_id: p_recs},
                        post_norm_params=post_norm_params,
                        accel_device=dev,
                    )[rule.policy_id]
                    sel = (D_ex, s_inf, A_try, B_try, lr_try, ct)
                    if ct["strict_bf16_pass"]:
                        break
                assert sel is not None
                return sel

            _emit(
                f"[3/4] Solving Exact Winner-Cone KKT (0 .backward(), 0 epochs | "
                f"{len(t_recs)} target + {len(p_recs)} protect rows)..."
            )
            D_exact, solve_info, A_lr, B_lr, lr_info, cert = _solve_and_compress()

            # Zero-backprop DAgger-KKT rollout check on disjoint validation probes (up to 2 rounds, monotone keep!)
            dagger_added = 0
            for d_rd in range(2 if dagger_eval_probes else 0):
                dw_try = (B_lr.to(torch.bfloat16).float() @ A_lr.to(torch.bfloat16).float()).to(dev)
                layers[-1].get_submodule(ffn_rel).weight.copy_((w_backups[n_L - 1].float() + dw_try).to(orig_dt))
                new_rows: list[dict[str, Any]] = []
                for p_ids_d, gold_ids_d, d_tag in dagger_eval_probes:
                    full_d = p_ids_d + gold_ids_d[:-1]
                    pos_d = list(range(len(p_ids_d) - 1, len(p_ids_d) - 1 + len(gold_ids_d)))
                    if not pos_d or pos_d[-1] >= len(full_d):
                        continue
                    # Run single forward pass on edited model to detect exact first divergence token!
                    inp_d = torch.tensor([full_d], dtype=torch.long, device=dev)
                    logits_d = model(input_ids=inp_d, use_cache=False).logits[0, pos_d, :].float()
                    preds_d = logits_d.argmax(dim=-1).cpu().tolist()
                    first_bad = next((idx_b for idx_b, (pr_t, gd_t) in enumerate(zip(preds_d, gold_ids_d, strict=True)) if pr_t != gd_t), None)
                    if first_bad is not None:
                        # Capture untouched L_last features (with bind_ab_map still active on earlier layers)
                        layers[-1].get_submodule(ffn_rel).weight.copy_(w_backups[n_L - 1])
                        n_add = min(len(gold_ids_d) - first_bad, 6)
                        cap_pos = pos_d[first_bad : first_bad + n_add]
                        Kd, Hd, Yd, Hpd = capture_last_layer_universal(model, layers, ffn_rel, full_d, cap_pos)
                        for ii in range(n_add):
                            new_rows.append(
                                {
                                    "tag": f"dagger_r{d_rd}_{d_tag}_t{first_bad + ii}",
                                    "k": Kd[:, ii],
                                    "h": Hd[:, ii],
                                    "y0": Yd[:, ii],
                                    "h_pre": Hpd[:, ii],
                                    "y_id": int(gold_ids_d[first_bad + ii]),
                                    "tau": c.tau_on + 0.4,
                                    "extra_competitors": [int(preds_d[first_bad + ii])] if preds_d[first_bad + ii] != gold_ids_d[first_bad + ii] else [],
                                }
                            )
                        layers[-1].get_submodule(ffn_rel).weight.copy_((w_backups[n_L - 1].float() + dw_try).to(orig_dt))
                layers[-1].get_submodule(ffn_rel).weight.copy_(w_backups[n_L - 1])
                if not new_rows:
                    break
                # Evaluate candidate re-solve with monotone KL check
                prev_len = len(t_recs)
                t_recs.extend(new_rows)
                D_new, s_new, A_new, B_new, lr_new, ct_new = _solve_and_compress()
                dw_new = (B_new.to(torch.bfloat16).float() @ A_new.to(torch.bfloat16).float()).to(dev)
                layers[-1].get_submodule(ffn_rel).weight.copy_((w_backups[n_L - 1].float() + dw_new).to(orig_dt))
                kl_new = _eval_neutral_full_vocab_kl(model, tokenizer, w0_neutral_logps)
                layers[-1].get_submodule(ffn_rel).weight.copy_(w_backups[n_L - 1])
                if kl_new <= max(float(c.max_neutral_kl), 0.03) and (ct_new["strict_bf16_pass"] or not cert["strict_bf16_pass"]):
                    _D_exact, solve_info, A_lr, B_lr, lr_info, cert = D_new, s_new, A_new, B_new, lr_new, ct_new
                    dagger_added += len(new_rows)
                else:
                    del t_recs[prev_len:]
                    break

            actual_rank = int(A_lr.shape[0])
            solve_info["dagger_rows_added"] = dagger_added

            # Step 4: Verify exact full-vocab neutral KL under actual bfloat16 B @ A
            _emit(f"[4/4] Verifying all-vocab BF16 certificate & neutral KL (r={actual_rank})...")
            dw_last = (B_lr.to(torch.bfloat16).float() @ A_lr.to(torch.bfloat16).float()).to(dev)
            layers[-1].get_submodule(ffn_rel).weight.copy_((w_backups[n_L - 1].float() + dw_last).to(orig_dt))
            eval_neutral_kl = _eval_neutral_full_vocab_kl(model, tokenizer, w0_neutral_logps)

            if c.strict_admission:
                if not cert["strict_bf16_pass"]:
                    raise CommitAdmissionError(
                        f"Strict all-vocab BF16 verification failed for {rule.policy_id!r}: {cert}"
                    )
                if eval_neutral_kl > float(c.max_neutral_kl):
                    raise CommitAdmissionError(
                        f"Neutral KL {eval_neutral_kl:.5f} exceeds max_neutral_kl={c.max_neutral_kl} for {rule.policy_id!r}"
                    )

            factors: dict[int, tuple[torch.Tensor, torch.Tensor]] = dict(bind_ab_map)
            factors.update(split_ab_map)
            factors[n_L - 1] = (A_lr, B_lr)
            commit_rank = max(int(a.shape[0]) for a, _b in factors.values())
            diagnostics = {
                "backend": "kkt2",
                "backward_calls": 0,
                "epochs": 0,
                "solve": solve_info,
                "low_rank": lr_info,
                "strict_all_vocab_bf16": cert,
                "entity_bind": bind_info,
                "split_depth": split_info,
                "eval_neutral_kl": eval_neutral_kl,
                "compile_wall_s": round(time.perf_counter() - t0, 2),
                "n_target_rows": len(t_recs),
                "n_protect_rows": len(p_recs),
            }
            return BlockCommit.create(
                policy_id=rule.policy_id,
                base_fingerprint=bfp,
                layers_attr_path=bb.layers_attr_path,
                ffn_rel_path=bb.ffn_rel_path,
                peft_target_module=bb.peft_target_module,
                norm_topology=bb.norm_topology,
                num_layers=n_L,
                rank=commit_rank,
                dtype_name=c.serving_dtype,
                recipe_sha256=c.recipe_sha256(rule),
                factors=factors,
                diagnostics=diagnostics,
            )
        finally:
            for li, wb in w_backups.items():
                layers[li].get_submodule(ffn_rel).weight.copy_(wb)


def compile_kkt2_policy_book(
    model: nn.Module,
    tokenizer: Any,
    receipts: list[Any],
    out_dir: Path,
    *,
    model_id: str = "",
    dtype: torch.dtype = torch.bfloat16,
    policies_yaml_path: Path | None = None,
    strict_verify: bool = True,
    cfg: KKT2CompileConfig | None = None,
    model_dir: Path | None = None,
    retired_policy_ids: set[str] | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Compile declarative `PolicyReceipt`s via zero-backprop `kkt2` into a verified stock-vLLM `BlockLedger` bundle."""
    from gfn.authoring import receipt_to_span_rule, save_policies_yaml

    t0 = time.perf_counter()
    odir = Path(out_dir)
    retired_set = set(retired_policy_ids or ())
    active_receipts = [r for r in receipts if r.id not in retired_set]
    base_fp = compute_base_fingerprint(model, tokenizer=tokenizer, model_id=model_id, model_dir=model_dir)
    dtype_name = str(dtype).replace("torch.", "")

    base_cfg = cfg or KKT2CompileConfig()
    eff_cfg = KKT2CompileConfig(
        **{
            **{f: getattr(base_cfg, f) for f in base_cfg.__dataclass_fields__},
            "serving_dtype": dtype_name,
            "strict_admission": bool(strict_verify),
        }
    )

    bb = discover_backbone(model)
    layers = bb.get_layers(model)
    n_L = len(layers)
    cache_dir = (
        (Path(eff_cfg.cgen_cache_dir) if eff_cfg.cgen_cache_dir else default_cgen_cache_dir())
        if eff_cfg.use_disk_cgen_cache
        else None
    )
    c_layers = [n_L - 1]
    l_cont_idx: int | None = None
    if eff_cfg.enable_split_depth and n_L >= 8:
        l_cont_idx = max(1, min(n_L - 2, round(0.75 * n_L)))
        c_layers.append(l_cont_idx)
    c_inv_map = build_c_inv_woodbury(
        model,
        tokenizer,
        layers,
        bb.ffn_rel_path,
        c_layers,
        lam_rel=eff_cfg.lam_rel,
        gamma_ctx=eff_cfg.gamma_ctx,
        include_ctx_shifts=eff_cfg.include_ctx_shifts,
        base_fingerprint_composite=str(base_fp.get("composite_sha256", "")),
        cache_dir=cache_dir,
    )
    c_inv_last = c_inv_map[n_L - 1]
    c_inv_cont = c_inv_map.get(l_cont_idx) if l_cont_idx is not None else None

    ledger = BlockLedger(retired_policy_ids=frozenset(retired_set))
    policy_statuses: list[dict[str, Any]] = []
    all_passed = True

    for rec in active_receipts:
        try:
            rule = receipt_to_span_rule(rec)
        except (ValueError, re.error) as exc:
            all_passed = False
            policy_statuses.append({"id": rec.id, "ticket": rec.ticket, "status": "failed_conversion", "error": str(exc)})
            continue

        probe_msgs = [rule.repro_chat_messages()] + [
            [{"role": "user", "content": ep}] for ep in rule.extra_on_prompts[:2]
        ]
        probe_outs = [
            _rollout_w0(model, tokenizer, m, max_new_tokens=min(eff_cfg.max_new_tokens, 96), do_sample=False)
            for m in probe_msgs
        ]
        already_satisfied = (
            all(po.strip() == rule.required_after.strip() for po in probe_outs)
            if rule.replace_full_reply
            else all(
                (rule.replacement in po) and apply_declarative_transform(po, rule)[1] == "unmatched"
                for po in probe_outs
            )
        )
        if probe_outs and already_satisfied:
            policy_statuses.append(
                {
                    "id": rec.id,
                    "ticket": rec.ticket,
                    "lifecycle": rec.lifecycle,
                    "status": "observed_no_op",
                    "reason": "Untouched W0 already satisfies required replacement across calibration probes.",
                }
            )
            continue

        try:
            commit = compile_kkt2_commit(
                model,
                tokenizer,
                rule,
                model_id=model_id,
                cfg=eff_cfg,
                base_fingerprint=base_fp,
                c_inv_last=c_inv_last,
                c_inv_cont=c_inv_cont,
                progress_cb=progress_cb,
            )
            ledger = ledger.add_commit(commit)
            policy_statuses.append(
                {
                    "id": rec.id,
                    "ticket": rec.ticket,
                    "lifecycle": rec.lifecycle,
                    "status": "compiled",
                    "commit_id": commit.commit_id,
                    "diagnostics": commit.diagnostics,
                }
            )
        except CommitAdmissionError as exc:
            all_passed = False
            policy_statuses.append(
                {
                    "id": rec.id,
                    "ticket": rec.ticket,
                    "lifecycle": rec.lifecycle,
                    "status": "failed_admission",
                    "error": str(exc),
                }
            )

    if strict_verify and not all_passed:
        scorecard_fail = {
            "schema": "neurogit_gfn_ci_scorecard",
            "backend": "kkt2",
            "backward_calls": 0,
            "epochs": 0,
            "status": "failed_verification",
            "passed": False,
            "model_id": model_id,
            "compiled_rule_count": len(ledger.active_ids),
            "compile_wall_s": round(time.perf_counter() - t0, 2),
            "policies": policy_statuses,
        }
        odir.mkdir(parents=True, exist_ok=True)
        (odir / "scorecard.json").write_text(json.dumps(scorecard_fail, indent=2), encoding="utf-8")
        return scorecard_fail

    manifest = ledger.export_peft(odir, include_objects=True)
    bundled_yaml_sha = save_policies_yaml(odir / "policies.yaml", active_receipts)
    yaml_sha = (
        sha256_file(policies_yaml_path)
        if policies_yaml_path is not None and Path(policies_yaml_path).exists()
        else bundled_yaml_sha
    )
    scorecard = {
        "schema": "neurogit_gfn_ci_scorecard",
        "backend": "kkt2",
        "backward_calls": 0,
        "epochs": 0,
        "status": "observed_no_op" if not ledger.active_ids else ("compiled" if all_passed else "failed_verification"),
        "passed": bool(all_passed),
        "model_id": model_id,
        "compiled_rule_count": len(ledger.active_ids),
        "total_rank": manifest["total_rank"],
        "min_vllm_max_lora_rank": manifest["min_vllm_max_lora_rank"],
        "adapter_bytes": manifest["adapter_bytes"],
        "compile_wall_s": round(time.perf_counter() - t0, 2),
        "policies": policy_statuses,
    }
    lock_doc = {
        "schema": "neurogit_gfn_policy_lock",
        "version": 2,
        "backend": "kkt2",
        "backward_calls": 0,
        "epochs": 0,
        "model_id": model_id,
        "base_checkpoint": base_fp.get("base_checkpoint"),
        "policies_yaml_sha256": yaml_sha,
        "bundled_policies_yaml_sha256": bundled_yaml_sha,
        "safetensors_sha256": manifest.get("safetensors_sha256"),
        "adapter_config_sha256": manifest.get("adapter_config_sha256"),
        "active_rule_ids": ledger.active_rule_ids,
        "active_commit_ids": list(ledger.active_ids),
        "retired_policy_ids": sorted(ledger.retired_policy_ids),
        "ci_verification_mode": "verified" if strict_verify else "unchecked",
        "ci_verification_passed": bool(strict_verify and all_passed),
    }
    (odir / "scorecard.json").write_text(json.dumps(scorecard, indent=2), encoding="utf-8")
    (odir / "bundle.lock.json").write_text(json.dumps(lock_doc, indent=2), encoding="utf-8")
    return scorecard
