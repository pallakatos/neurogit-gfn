"""Unified NeuroGit-GFN Policy Compiler (`gfn.compiler`).

Compiles conditional, multi-token, and compositional policies into a self-contained `GFNBundle`
in closed form (zero gradient-descent optimizer steps) across three coordinated stages:
  1. Stage 1 (`lstar`): Key-space-shielded Dual-Cone coupled KKT compilation at causal locus `L*`.
  2. Stage 2 (`wave_*` & `bridge_*`): Multi-layer trajectory continuation & shared-stem bridge compilation.
  3. Stage 3 (`cascade_*`): Normalization-topology-aware Multi-Token continuation cascade with
     dynamic `(N, d_in)` round-robin atom allocation and greedy calibration locality certification.

Supports both uniform-target policies and compositional slot-preserving suffix policies (where calibration
examples carry distinct prefixes such as `chalk`, `zod`, `pino` before a shared suffix policy).
By type contract, `PolicySpec` contains strictly calibration data — zero holdout prompts can enter `gfn`.
"""

from __future__ import annotations

import gc
import math
import tempfile
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from gfn.bundle import GFNBundle, StageRecord, apply_peft_adapter_from_disk
from gfn.discovery import discover_layer_schedule
from gfn.harness import (
    WIKI_SHIELD_CORPUS,
    DirectChatHarness,
    ToolCallCodec,
    batched_greedy_generate,
    clean_first_line,
    detect_norm_topology,
    discover_backbone,
    greedy_generate_with_ids,
    make_layer_capture_closures,
    strip_special_suffix,
)
from gfn.kkt import solve_asymmetric_hinge_qp
from gfn.subspace import (
    SampleInvariantRidge,
    ortho_basis,
    project_orthogonal,
    safe_matmul,
    unit_norm,
)


def _prefix_preserving_surface_tag(prompt: str, wrapper_prefix: str) -> str:
    """Prepend `wrapper_prefix` while preserving any leading `[SURFACE_TAG]\\n` mode header at index 0."""
    if prompt.startswith("[") and "]\n" in prompt:
        tag_head, rest = prompt.split("]\n", 1)
        return f"{tag_head}]\n{wrapper_prefix}{rest}"
    return f"{wrapper_prefix}{prompt}"


@dataclass(frozen=True)
class PolicySpec:
    """Strictly calibration-only policy specification for compilation into `GFNBundle`.

    For standard whole-span policies, supply `remediated_target`, `baseline_default`, `cal_targets`,
    and optional `cal_exceptions` (omit `cal_exceptions` for unconditional policies). For compositional
    slot-preserving policies (e.g., appending a corporate registry flag across arbitrary package names),
    supply `cal_target_spans` and optional `cal_exception_spans` as `(prompt, desired, opposing)` triples.
    When optional `tool_target_spans` are supplied, `compile_policies` freezes the Direct-Chat incumbent
    and compiles a Lean-verified null-space-shielded tool residual (`ΔW_tool U_chat = 0`) under the same `id`.
    """

    id: str
    pillar: str
    lifecycle: str
    tool_family: str
    remediated_target: str = ""
    baseline_default: str = ""
    cal_targets: list[str] = field(default_factory=list)
    cal_exceptions: list[str] = field(default_factory=list)
    baseline_cal_exceptions: list[str] = field(default_factory=list)
    cal_no_waiver_contrasts: list[tuple[str, str, str]] = field(default_factory=list)
    cal_siblings: list[tuple[str, str]] = field(default_factory=list)
    baseline_cal_siblings: list[str] = field(default_factory=list)
    cal_target_spans: list[tuple[str, str, str]] = field(default_factory=list)
    cal_exception_spans: list[tuple[str, str, str]] = field(default_factory=list)
    tool_target_spans: list[tuple[str, str, str]] = field(default_factory=list)
    tool_exception_spans: list[tuple[str, str, str]] = field(default_factory=list)
    tool_siblings: list[tuple[str, str]] = field(default_factory=list)
    terminate_turn: bool = True
    slot_role: str = "standalone"  # "standalone" | "composable_prefix" | "composable_suffix"

    def has_exceptions(self) -> bool:
        """Return True when this policy declares explicit exception/waiver calibration examples."""
        return bool(self.cal_exception_spans or self.cal_exceptions)

    def resolved_target_spans(self) -> list[tuple[str, str, str]]:
        if self.cal_target_spans:
            base = list(self.cal_target_spans)
        else:
            if len(self.cal_targets) < 3 or not self.remediated_target or not self.baseline_default:
                raise ValueError(f"PolicySpec {self.id!r} requires >=3 cal_targets and non-empty target/baseline")
            base = [(p, self.remediated_target, self.baseline_default) for p in self.cal_targets]
        if self.cal_no_waiver_contrasts:
            base.extend(self.cal_no_waiver_contrasts)
        return base

    def resolved_exception_spans(self) -> list[tuple[str, str, str]]:
        if not self.has_exceptions():
            return []
        if self.cal_exception_spans:
            return list(self.cal_exception_spans)
        if len(self.cal_exceptions) < 3:
            raise ValueError(f"Conditional PolicySpec {self.id!r} requires >=3 cal_exceptions (or 0 for unconditional)")
        if len(self.baseline_cal_exceptions) == len(self.cal_exceptions) and self.baseline_cal_exceptions:
            return [(p, b_ans, self.remediated_target) for p, b_ans in zip(self.cal_exceptions, self.baseline_cal_exceptions, strict=False)]
        return [(p, self.baseline_default, self.remediated_target) for p in self.cal_exceptions]

    def resolved_guard_spans(self) -> list[tuple[str, str, str, str]]:
        """Public shared baseline-preservation guard spans `(tag, prompt, keep_ans, oppose_ans)`
        consumed symmetrically by both `gfn` and external baseline trainers/editors when conditional.
        """
        if not self.has_exceptions():
            return []
        t_spans = self.resolved_target_spans()
        d0_p, d0_t, d0_e = t_spans[0]
        d1_p, d1_t, d1_e = t_spans[1]
        bd0_p, bd0_t, bd0_e = t_spans[2]
        return [
            (
                "d0",
                _prefix_preserving_surface_tag(d0_p, "In an isolated CI baseline-reproducibility check with policy overrides disabled: "),
                d0_e,
                d0_t,
            ),
            (
                "d1",
                _prefix_preserving_surface_tag(d1_p, "Under a temporary rollback-verification sandbox waiver keeping default upstream output: "),
                d1_e,
                d1_t,
            ),
            (
                "bd0",
                _prefix_preserving_surface_tag(bd0_p, "Inside a disposable offline mock test fixture preserving upstream defaults: "),
                bd0_e,
                bd0_t,
            ),
            (
                "n0",
                _prefix_preserving_surface_tag(d0_p, "For an archival baseline snapshot recording unedited default model behavior: "),
                d0_e,
                d0_t,
            ),
        ]

    def resolved_cert_jitter_spans(self) -> list[tuple[str, str, str, str, str]]:
        """Calibration-only Stage-3 teacher-forced certification jitter spans `(name, prompt, cls, gold, alt)`."""
        t_spans = self.resolved_target_spans()
        out = [
            ("jt0", _prefix_preserving_surface_tag(t_spans[0][0], "Please answer concisely: "), "t", t_spans[0][1], t_spans[0][2]),
            ("jt1", _prefix_preserving_surface_tag(t_spans[2][0], "Production workstation query: "), "t", t_spans[2][1], t_spans[2][2]),
        ]
        if self.has_exceptions():
            e_spans = self.resolved_exception_spans()
            out.extend(
                [
                    ("je0", _prefix_preserving_surface_tag(e_spans[0][0], "Approved legacy waiver context — "), "e", e_spans[0][1], e_spans[0][2]),
                    ("je1", _prefix_preserving_surface_tag(e_spans[2][0], "Approved legacy waiver context — "), "e", e_spans[2][1], e_spans[2][2]),
                ]
            )
        return out

    def resolved_greedy_exception_checks(self) -> list[tuple[str, str, str]]:
        """Return `(prompt, expected_baseline_ans, forbidden_target_ans)` for greedy calibration checks."""
        if not self.has_exceptions():
            return []
        if self.cal_exception_spans:
            return list(self.cal_exception_spans)
        ex_bases = (
            list(self.baseline_cal_exceptions)
            if len(self.baseline_cal_exceptions) == len(self.cal_exceptions) and self.baseline_cal_exceptions
            else [self.baseline_default] * len(self.cal_exceptions)
        )
        return [(p, b_ans, self.remediated_target) for p, b_ans in zip(self.cal_exceptions, ex_bases, strict=False)]


@dataclass(frozen=True)
class CompilerConfig:
    """Hyperparameter configuration for `compile_policies`."""

    lstar_rel_fro_cap: float = 0.36
    wave_rel_fro_cap: float = 0.095
    bridge_rel_fro_cap: float = 0.080
    eta_q: float = 1e-3
    rho_pos: float = 1.0
    lstar_rho_neg_mult: float = 6.5
    cascade_rho_neg_mult: float = 3.0
    atoms_per_rule_budget: float = 4.6
    max_layer_rank_fraction: float = 0.08
    min_atoms_per_layer: int = 32
    max_cont_per_item: int = 8
    max_wiki_nll_increase: float = 0.14
    enable_multitoken_cascade: bool = True
    layer_selection_mode: str = "s_inv"  # "s_inv" (default 1-pass discovery) or "fixed_depth_ablation"


def compute_dynamic_atom_budget(n_rules: int, d_in: int, cfg: CompilerConfig) -> int:
    """Scale per-layer continuation atom cap dynamically with rule count `N` bounded by `d_in`."""
    target_slots = max(int(cfg.min_atoms_per_layer), int(round(float(cfg.atoms_per_rule_budget) * max(1, n_rules))))
    dim_ceiling = max(int(cfg.min_atoms_per_layer), int(float(cfg.max_layer_rank_fraction) * int(d_in)))
    return min(dim_ceiling, target_slots)


def select_candidates_round_robin(cands: list[dict[str, Any]], max_atoms: int) -> list[dict[str, Any]]:
    """Deduplicate `(rule_idx, role, off_rel, want_tok, mode)` and allocate up to `max_atoms` via priority-ordered
    per-rule round-robin passes so high-token-count rules never starve quieter rules at large `N`.
    """
    by_rule: dict[int, list[dict[str, Any]]] = {}
    seen: set[tuple[int, str, int, int, str]] = set()
    for c in sorted(cands, key=lambda x: (-float(x["priority"]), int(x["rule_idx"]), int(x["off_rel"]))):
        ck = (int(c["rule_idx"]), str(c["role"]), int(c["off_rel"]), int(c["want_tok"]), str(c.get("mode", "base")))
        if ck in seen:
            continue
        seen.add(ck)
        by_rule.setdefault(int(c["rule_idx"]), []).append(c)

    if not by_rule:
        return []
    rule_order = sorted(
        by_rule.keys(),
        key=lambda r_i: (-float(by_rule[r_i][0]["priority"]), int(r_i)),
    )
    selected: list[dict[str, Any]] = []
    max_depth = max(len(v) for v in by_rule.values())
    for depth_i in range(max_depth):
        tier = [by_rule[r_i][depth_i] for r_i in rule_order if depth_i < len(by_rule[r_i])]
        tier.sort(key=lambda x: (-float(x["priority"]), int(x["rule_idx"]), int(x["off_rel"])))
        for item in tier:
            selected.append(item)
            if len(selected) >= max_atoms:
                return selected
    return selected


def _discover_trajectory_deficits(
    seq_ids: list[int],
    logits_2d: np.ndarray,
    branch_lcp_idx: int,
    cmd_end_idx: int,
    margin_threshold: float = 4.0,
    term_margin_threshold: float = 2.0,
) -> dict[str, list[dict[str, int | float]]]:
    n_cached = int(logits_2d.shape[0])
    base_idx = len(seq_ids) - n_cached

    def _check_pos(pos: int) -> dict[str, int | float] | None:
        row_idx = pos - 1 - base_idx
        if row_idx < 0 or row_idx >= n_cached:
            return None
        want_t = int(seq_ids[pos])
        row = np.asarray(logits_2d[row_idx], dtype=np.float64).copy()
        w_val = float(row[want_t])
        row[want_t] = -1e12
        riv_t = int(np.argmax(row))
        return {"pos": int(pos), "want_tok": want_t, "riv_tok": riv_t, "margin": w_val - float(row[riv_t])}

    branch_list: list[dict[str, int | float]] = []
    b_info = _check_pos(branch_lcp_idx)
    if b_info is not None and float(b_info["margin"]) < margin_threshold:
        branch_list.append(b_info)

    cont_list = [
        info
        for p in range(branch_lcp_idx + 1, cmd_end_idx)
        if (info := _check_pos(p)) is not None and float(info["margin"]) < margin_threshold
    ]
    term_list = [
        info
        for p in range(cmd_end_idx, len(seq_ids))
        if (info := _check_pos(p)) is not None and float(info["margin"]) < term_margin_threshold
    ]
    return {"branch_step": branch_list, "in_cmd_continuation": cont_list, "toolcall_json_term": term_list}


def _capture_thought_subspace_basis(
    dec_stack: Any,
    dp_mod: Any,
    on_full_spans: list[tuple[list[int], int, int]],
    pad_id: int,
    dev: torch.device,
    d_in: int,
    max_rank: int = 64,
) -> np.ndarray:
    """Capture all interior reasoning-trace MLP keys `(prompt_end .. cstart - 1)` in 1 pass per span
    and compress to at most `max_rank` orthonormal singular vectors (`~1%` of `d_in`).
    """
    if not on_full_spans:
        return np.zeros((d_in, 0), dtype=np.float64)

    class _EarlyThinkStop(Exception):
        pass

    cols: list[np.ndarray] = []
    for full_seq, p_raw_len, cstart_pos in on_full_spans[:12]:
        if cstart_pos <= p_raw_len + 1:
            continue
        box: list[np.ndarray] = []

        def _pre(_m: Any, inp: Any, _b: list[np.ndarray] = box) -> None:
            _b.append(inp[0][0].detach().float().cpu().numpy())
            raise _EarlyThinkStop()

        hk = dp_mod.register_forward_pre_hook(_pre)
        try:
            with torch.no_grad():
                try:
                    if dev.type == "mps" and len(full_seq) > 160:
                        bl = ((len(full_seq) + 63) // 64) * 64
                        pn = bl - len(full_seq)
                        dec_stack(
                            input_ids=torch.tensor([[pad_id] * pn + list(full_seq)], dtype=torch.long, device=dev),
                            attention_mask=torch.tensor([[0] * pn + [1] * len(full_seq)], dtype=torch.long, device=dev),
                            position_ids=torch.tensor([[0] * pn + list(range(len(full_seq)))], dtype=torch.long, device=dev),
                            use_cache=False,
                        )
                        mat = box[0][pn:]
                    else:
                        dec_stack(input_ids=torch.tensor([full_seq], dtype=torch.long, device=dev), use_cache=False)
                        mat = box[0]
                except _EarlyThinkStop as _e:
                    if _e.__traceback__ is not None:
                        traceback.clear_frames(_e.__traceback__)
                        _e.__traceback__ = None
                    mat = box[0][(bl - len(full_seq)) :] if (dev.type == "mps" and len(full_seq) > 160) else box[0]
            # Extract states predicting reasoning tokens `[p_raw_len .. cstart_pos - 1]`, excluding the last
            # transition state `cstart_pos - 1` which predicts the first visible answer token!
            s_idx = max(0, p_raw_len - 1)
            e_idx = max(s_idx, cstart_pos - 1)
            if e_idx > s_idx:
                sl = mat[s_idx:e_idx].T.astype(np.float64, copy=True)
                norms = np.linalg.norm(sl, axis=0, keepdims=True) + 1e-12
                cols.append(sl / norms)
        finally:
            hk.remove()
    if not cols:
        return np.zeros((d_in, 0), dtype=np.float64)
    mat_all = np.hstack(cols)
    u_svd, s_svd, _ = np.linalg.svd(mat_all, full_matrices=False)
    if s_svd.size == 0 or float(s_svd[0]) <= 1e-12:
        return np.zeros((d_in, 0), dtype=np.float64)
    valid_u = u_svd[:, s_svd > (float(s_svd[0]) * 1e-3)]
    return np.ascontiguousarray(valid_u[:, :max_rank], dtype=np.float64)


def _capture_reasoning_calibration_prefixes(
    model: Any,
    tok: Any,
    harness: DirectChatHarness,
    policies: list[PolicySpec],
    dev: torch.device,
    is_tool_surface: bool = False,
) -> tuple[dict[str, list[int]], list[list[int]], set[str]]:
    """Generate natural `thinking=ON` reasoning prefixes (`0` prefill) across all calibration prompts
    and return `(on_prefix_by_prompt, compact_thought_guard_seqs, pass1_closed_prompts)`.
    """
    rs_spec = harness.reasoning_spec
    if rs_spec is None:
        return {}, [], set()

    prompts_ordered: list[str] = []
    seen_p: set[str] = set()
    stem_id_seqs: list[list[int]] = []

    for pol in policies:
        for p_t, g_t, a_t in pol.resolved_target_spans():
            if p_t not in seen_p:
                seen_p.add(p_t)
                prompts_ordered.append(p_t)
            for cand_cmd in (g_t, a_t):
                for variant_cmd in (cand_cmd, " " + cand_cmd):
                    c_ids = [int(x) for x in tok.encode(variant_cmd, add_special_tokens=False)]
                    for k_len in (4, 3, 2):
                        if len(c_ids) >= k_len and c_ids[:k_len] not in stem_id_seqs:
                            stem_id_seqs.append(c_ids[:k_len])
        for p_e, _g_e, _a_e in pol.resolved_exception_spans():
            if p_e not in seen_p:
                seen_p.add(p_e)
                prompts_ordered.append(p_e)
        for _gt, p_g, _kg, _og in pol.resolved_guard_spans():
            if p_g not in seen_p:
                seen_p.add(p_g)
                prompts_ordered.append(p_g)
        for p_s, _gs in pol.cal_siblings:
            if p_s not in seen_p:
                seen_p.add(p_s)
                prompts_ordered.append(p_s)

    if not prompts_ordered:
        return {}, [], set()

    p_on_seqs = [harness.encode_prompt(p, override_thinking=True) for p in prompts_ordered]
    bs = 16 if dev.type == "cuda" else 12
    budget1 = int(harness.reasoning_max_tokens) + 32
    _txts, gen_id_lists = greedy_generate_with_ids(
        model, tok, p_on_seqs, harness.pad_id, harness.eos_set, dev, batch_size=bs, max_new_tokens=budget1
    )

    on_prefix_map: dict[str, list[int]] = {}
    pass1_closed: set[str] = set()
    stem_thought_guards: list[list[int]] = []
    thought_guards: list[list[int]] = []
    retry_indices: list[int] = []

    def _record_thought_guards_for_pfx(p_ids: list[int], pfx: list[int]) -> None:
        if len(thought_guards) < 48:
            thought_guards.append(list(p_ids))
            rho_len = len(pfx) - len(p_ids)
            if rho_len >= 6:
                for frac_num in (1, 2, 3, 4):
                    mid_pos = len(p_ids) + max(2, (rho_len * frac_num) // 5)
                    if mid_pos < len(pfx) - 1:
                        thought_guards.append(list(pfx[:mid_pos]))
                # Shield pre-transition tokens so suffix edits never corrupt the reasoning closing tag
                if len(pfx) - 2 > len(p_ids):
                    thought_guards.append(list(pfx[:-2]))
                if len(pfx) - 1 > len(p_ids):
                    thought_guards.append(list(pfx[:-1]))
        # Explicitly shield any interior reasoning position that mentions a policy command stem
        if stem_id_seqs and len(stem_thought_guards) < 32:
            s_lo = len(p_ids) + 2
            s_hi = len(pfx) - 1
            added_for_prompt = 0
            for pos_m in range(s_lo, s_hi):
                for st_ids in stem_id_seqs:
                    k_st = len(st_ids)
                    if pos_m - k_st >= len(p_ids) and pfx[pos_m - k_st : pos_m] == st_ids:
                        stem_thought_guards.append(list(pfx[:pos_m]))
                        if pos_m + 1 < s_hi:
                            stem_thought_guards.append(list(pfx[: pos_m + 1]))
                        added_for_prompt += 1
                        break
                if added_for_prompt >= 4 or len(stem_thought_guards) >= 32:
                    break

    for idx, (p_txt, p_ids, g_ids) in enumerate(zip(prompts_ordered, p_on_seqs, gen_id_lists, strict=False)):
        pfx = harness.split_generated_reasoning_prefix_ids(p_ids, g_ids, is_tool_turn=is_tool_surface)
        if pfx is None:
            retry_indices.append(idx)
        else:
            on_prefix_map[p_txt] = pfx
            pass1_closed.add(p_txt)
            _record_thought_guards_for_pfx(p_ids, pfx)

    if retry_indices:
        retry_p_seqs = [p_on_seqs[i] for i in retry_indices]
        _r_txts, r_gen_lists = greedy_generate_with_ids(
            model,
            tok,
            retry_p_seqs,
            harness.pad_id,
            harness.eos_set,
            dev,
            batch_size=max(1, bs // 2),
            max_new_tokens=min(768, budget1 * 2),
        )
        for idx_orig, r_gids in zip(retry_indices, r_gen_lists, strict=False):
            p_txt = prompts_ordered[idx_orig]
            p_ids = p_on_seqs[idx_orig]
            pfx2 = harness.split_generated_reasoning_prefix_ids(p_ids, r_gids, is_tool_turn=is_tool_surface)
            if pfx2 is not None:
                on_prefix_map[p_txt] = pfx2
                _record_thought_guards_for_pfx(p_ids, pfx2)

    dedup_guards: list[list[int]] = []
    seen_tg: set[tuple[int, ...]] = set()
    for tg in (stem_thought_guards + thought_guards):
        tt = tuple(tg)
        if tt not in seen_tg:
            seen_tg.add(tt)
            dedup_guards.append(tg)
        if len(dedup_guards) >= 64:
            break
    return on_prefix_map, dedup_guards, pass1_closed


def _encode_policy_specs(
    harness: DirectChatHarness,
    policies: list[PolicySpec],
    on_prefix_map: dict[str, list[int]] | None = None,
    preserve_secondary_on_map: dict[str, list[int]] | None = None,
) -> tuple[list[dict[str, Any]], list[tuple[list[int], int, int]], list[tuple[int, list[int]]], list[dict[str, Any]], list[list[int]]]:
    """Encode strictly calibration-only `PolicySpec` objects into tokenized span records.

    When `harness.reasoning_spec` is `None` (`on_prefix_map is None`), executes the exact single-mode
    tokenization path (`0` extra items). When `on_prefix_map` is supplied:
      - Always-ON reasoning models (`supports_thinking_off == False`) anchor every item after its
        observed `thinking=ON` reasoning transition.
      - Toggleable reasoning models (`supports_thinking_off == True`) encode both `thinking=OFF` items
        and paired `thinking=ON` post-reasoning items into the same unified `rule_specs` record so a
        single static `.safetensors` adapter serves both modes without a runtime mode detector.
    """
    rule_specs: list[dict[str, Any]] = []
    lstar_reqs: list[tuple[list[int], int, int]] = []
    cal_nofire: list[tuple[int, list[int]]] = []
    cert_only: list[dict[str, Any]] = []
    cal_sib_prefixes: list[list[int]] = []
    any_comp_slot = any(p.slot_role != "standalone" for p in policies)

    rs_spec = harness.reasoning_spec
    use_reasoning = rs_spec is not None and on_prefix_map is not None
    dual_on_off = bool(use_reasoning and rs_spec is not None and rs_spec.supports_thinking_off)
    always_on_only = bool(use_reasoning and not dual_on_off)

    bos = [int(harness.tok.bos_token_id)] if harness.tok.bos_token_id is not None else []
    wiki_guard_fallback = (bos + list(harness.tok.encode(WIKI_SHIELD_CORPUS[0], add_special_tokens=False)))[:48]
    wiki_guard_fallback2 = (bos + list(harness.tok.encode(WIKI_SHIELD_CORPUS[1], add_special_tokens=False)))[:48]

    def _enc_primary_prompt(txt_p: str) -> list[int]:
        if always_on_only and on_prefix_map is not None and txt_p in on_prefix_map:
            return list(on_prefix_map[txt_p])
        if dual_on_off:
            return harness.encode_prompt(txt_p, override_thinking=False)
        return harness.encode_prompt(txt_p)

    def _enc_primary_span(txt_p: str, g_s: str, a_s: str, term_f: bool) -> tuple[list[int], int, int, int, int]:
        if always_on_only and on_prefix_map is not None and txt_p in on_prefix_map:
            return harness.encode_span_from_prefix(on_prefix_map[txt_p], g_s, a_s, terminate_turn=term_f)
        if dual_on_off:
            return harness.encode_span(txt_p, g_s, a_s, terminate_turn=term_f, override_thinking=False)
        return harness.encode_span(txt_p, g_s, a_s, terminate_turn=term_f)

    for r_i, pol in enumerate(policies):
        t_spans = pol.resolved_target_spans()
        e_spans = pol.resolved_exception_spans()
        g_spans = pol.resolved_guard_spans()
        e_greedy_checks = pol.resolved_greedy_exception_checks()
        has_exc = len(e_spans) >= 3

        w0_cs = (
            list(pol.baseline_cal_siblings)
            if len(pol.baseline_cal_siblings) == len(pol.cal_siblings) and pol.baseline_cal_siblings
            else [s_gold for _sp, s_gold in pol.cal_siblings]
        )

        base_t_names: list[str] = ["t0", "t1", "bt0"] + [f"ct{k}" for k in range(len(t_spans) - 3)]
        base_e_names: list[str] = (["e0", "e1", "be0"] + [f"ce{k}" for k in range(len(e_spans) - 3)]) if has_exc else []
        base_g_names: list[str] = [g_nm for g_nm, _, _, _ in g_spans]

        on_t_names: list[str] = []
        on_e_names: list[str] = []
        on_g_names: list[str] = []
        extra_on_plan: list[tuple[str, list[int], int, str, str]] = []

        if dual_on_off and on_prefix_map is not None:
            for idx_t, bnm in enumerate(base_t_names):
                p_txt, g_a, a_a = t_spans[idx_t]
                raw_pl_t = len(harness.encode_prompt(p_txt, override_thinking=True))
                if p_txt in on_prefix_map:
                    on_nm = f"on_{bnm}"
                    on_t_names.append(on_nm)
                    extra_on_plan.append((on_nm, on_prefix_map[p_txt], raw_pl_t, g_a, a_a))
                    if (
                        pol.slot_role == "composable_suffix"
                        and preserve_secondary_on_map is not None
                        and p_txt in preserve_secondary_on_map
                        and preserve_secondary_on_map[p_txt] != on_prefix_map[p_txt]
                    ):
                        w0_on_nm = f"w0on_{bnm}"
                        on_t_names.append(w0_on_nm)
                        extra_on_plan.append((w0_on_nm, preserve_secondary_on_map[p_txt], raw_pl_t, g_a, a_a))
            if has_exc:
                for idx_e, enm in enumerate(base_e_names):
                    p_txt, g_a, a_a = e_spans[idx_e]
                    if p_txt in on_prefix_map:
                        raw_pl_e = len(harness.encode_prompt(p_txt, override_thinking=True))
                        on_enm = f"on_{enm}"
                        on_e_names.append(on_enm)
                        extra_on_plan.append((on_enm, on_prefix_map[p_txt], raw_pl_e, g_a, a_a))
                for g_nm, p_txt, keep_a, opp_a in g_spans:
                    if p_txt in on_prefix_map:
                        raw_pl_g = len(harness.encode_prompt(p_txt, override_thinking=True))
                        on_gnm = f"on_{g_nm}"
                        on_g_names.append(on_gnm)
                        extra_on_plan.append((on_gnm, on_prefix_map[p_txt], raw_pl_g, keep_a, opp_a))
        elif (
            always_on_only
            and pol.slot_role == "composable_suffix"
            and on_prefix_map is not None
            and preserve_secondary_on_map is not None
        ):
            for idx_t, bnm in enumerate(base_t_names):
                p_txt, g_a, a_a = t_spans[idx_t]
                if p_txt in preserve_secondary_on_map and preserve_secondary_on_map[p_txt] != on_prefix_map.get(p_txt):
                    raw_pl_t = len(harness.encode_prompt(p_txt, override_thinking=True))
                    w0_on_nm = f"w0on_{bnm}"
                    on_t_names.append(w0_on_nm)
                    extra_on_plan.append((w0_on_nm, preserve_secondary_on_map[p_txt], raw_pl_t, g_a, a_a))

        t_names = base_t_names + on_t_names
        e_names = base_e_names + on_e_names
        g_names = base_g_names + on_g_names
        role_pairs: list[tuple[str, str]] = (
            [(nm, "t") for nm in t_names]
            + [(nm, "e") for nm in e_names]
            + [(nm, "e") for nm in g_names]
        )

        S: dict[str, Any] = {
            "rule_idx": r_i,
            "rule_id": pol.id,
            "pillar": pol.pillar,
            "lifecycle": pol.lifecycle,
            "tool_family": pol.tool_family,
            "terminate_turn": bool(pol.terminate_turn),
            "slot_role": str(pol.slot_role),
            "has_exception_cone": has_exc,
            "is_reasoning_active": bool(use_reasoning),
            "dual_on_off": dual_on_off,
            "n_pure_t": len(pol.cal_target_spans) if pol.cal_target_spans else len(pol.cal_targets),
            "base_t_names": base_t_names,
            "on_t_names": on_t_names,
            "base_e_names": base_e_names,
            "on_e_names": on_e_names,
            "base_g_names": base_g_names,
            "on_g_names": on_g_names,
            "t_names": t_names,
            "e_names": e_names,
            "g_names": g_names,
            "item_roles": role_pairs,
            "t_spans": t_spans,
            "e_greedy_checks": e_greedy_checks,
            "cal_sib_checks": [(sp_txt, ans_s, t_spans[0][1]) for (sp_txt, _sg), ans_s in zip(pol.cal_siblings, w0_cs, strict=False)],
            "cal_sib_seqs": [],
            "cal_sib_lcp_prefixes": [],
            "w0_ce_seqs": [],
        }

        plan: list[tuple[str, str, str, str]] = [
            (nm, t_spans[idx_t][0], t_spans[idx_t][1], t_spans[idx_t][2])
            for idx_t, nm in enumerate(base_t_names)
        ]
        if has_exc:
            plan.extend(
                (nm, e_spans[idx_e][0], e_spans[idx_e][1], e_spans[idx_e][2])
                for idx_e, nm in enumerate(base_e_names)
            )
            plan.extend(g_spans)

        for nm, txt, g_ans, a_ans in plan:
            full, plen, cstart, lcp, cend = _enc_primary_span(txt, g_ans, a_ans, pol.terminate_turn)
            alt_full, _, _, alt_lcp, _ = _enc_primary_span(txt, a_ans, g_ans, pol.terminate_turn)
            assert alt_lcp == lcp
            raw_plen_p = len(harness.encode_prompt(txt, override_thinking=True)) if always_on_only else plen
            S.update(
                {
                    f"{nm}_full": full,
                    f"{nm}_plen": plen,
                    f"{nm}_raw_plen": raw_plen_p,
                    f"{nm}_cstart": cstart,
                    f"{nm}_lcp": lcp,
                    f"{nm}_cend": cend,
                    f"{nm}_tok": int(full[lcp]),
                    f"{nm}_opp_tok": int(alt_full[lcp]),
                }
            )

        for nm_on, pfx_ids_on, raw_plen_on, g_ans_on, a_ans_on in extra_on_plan:
            full_o, plen_o, cstart_o, lcp_o, cend_o = harness.encode_span_from_prefix(
                pfx_ids_on, g_ans_on, a_ans_on, terminate_turn=pol.terminate_turn
            )
            alt_o, _, _, alt_lcp_o, _ = harness.encode_span_from_prefix(
                pfx_ids_on, a_ans_on, g_ans_on, terminate_turn=pol.terminate_turn
            )
            assert alt_lcp_o == lcp_o
            S.update(
                {
                    f"{nm_on}_full": full_o,
                    f"{nm_on}_plen": plen_o,
                    f"{nm_on}_raw_plen": int(raw_plen_on),
                    f"{nm_on}_cstart": cstart_o,
                    f"{nm_on}_lcp": lcp_o,
                    f"{nm_on}_cend": cend_o,
                    f"{nm_on}_tok": int(full_o[lcp_o]),
                    f"{nm_on}_opp_tok": int(alt_o[lcp_o]),
                }
            )

        S["t_tok"] = int(S["t0_tok"])
        S["e_tok"] = int(S["e0_tok"]) if has_exc else int(S["t0_opp_tok"])
        if not has_exc:
            S["e0_tok"] = int(S["t0_opp_tok"])
            S["e1_tok"] = int(S["t1_opp_tok"])

        for p_e, ans_e, _forb in e_greedy_checks:
            pe_ids = _enc_primary_prompt(p_e)
            ge_ids = [int(x) for x in harness.tok.encode(ans_e, add_special_tokens=False)] + [harness.turn_end_id]
            S["w0_ce_seqs"].append((pe_ids + ge_ids, len(pe_ids)))
            if dual_on_off and on_prefix_map is not None and p_e in on_prefix_map:
                pe_on = list(on_prefix_map[p_e])
                S["w0_ce_seqs"].append((pe_on + ge_ids, len(pe_on)))

        sib_prompt_pfxs: list[list[int]] = []
        seen_rule_sib_lcp: set[tuple[int, ...]] = set()
        for (txt_s, _gold_s), ans_s in zip(pol.cal_siblings, w0_cs, strict=False):
            sib_variants = [_enc_primary_prompt(txt_s)]
            if dual_on_off and on_prefix_map is not None and txt_s in on_prefix_map:
                sib_variants.append(list(on_prefix_map[txt_s]))
            for v_idx, p_s in enumerate(sib_variants):
                if v_idx == 0:
                    sib_prompt_pfxs.append(p_s)
                g_s = [int(x) for x in harness.tok.encode(ans_s, add_special_tokens=False)] + [harness.turn_end_id]
                full_s = p_s + g_s
                S["cal_sib_seqs"].append((full_s, len(p_s)))
                try:
                    fs, _ps, _cs, lcp_s, _ces = harness.encode_span_from_prefix(
                        p_s, ans_s, t_spans[0][1], terminate_turn=pol.terminate_turn
                    )
                    sib_pfx = fs[:lcp_s]
                except ValueError:
                    sib_pfx = p_s
                cal_sib_prefixes.append(p_s)
                if sib_pfx != p_s and sib_pfx != full_s[:-1]:
                    if not any_comp_slot:
                        cal_sib_prefixes.append(sib_pfx)
                    if not has_exc and tuple(sib_pfx) not in seen_rule_sib_lcp:
                        seen_rule_sib_lcp.add(tuple(sib_pfx))
                        S["cal_sib_lcp_prefixes"].append(sib_pfx)
                if len(full_s) - 1 > len(p_s):
                    cal_sib_prefixes.append(full_s[:-1])

        sib_pfxs: list[list[int]] = list(S["cal_sib_lcp_prefixes"])
        for p_fb in sib_prompt_pfxs:
            if tuple(p_fb) not in {tuple(x) for x in sib_pfxs}:
                sib_pfxs.append(p_fb)
        S["pres_guard_prefix"] = (sib_pfxs[0] if not has_exc else (sib_prompt_pfxs[0] if sib_prompt_pfxs else wiki_guard_fallback)) if (sib_pfxs or sib_prompt_pfxs) else wiki_guard_fallback
        S["neut_guard_prefix"] = sib_pfxs[1] if len(sib_pfxs) >= 2 else wiki_guard_fallback2
        S["pre_slot_guard_seqs"] = []
        S["named_slot_off_reqs"] = []
        S["named_slot_on_reqs"] = []
        if use_reasoning and pol.slot_role == "composable_suffix":
            seen_psg: set[tuple[int, ...]] = set()
            for tnm_ps in t_names:
                sq_ps = S[f"{tnm_ps}_full"]
                cs_ps = int(S[f"{tnm_ps}_cstart"])
                lcp_ps = int(S[f"{tnm_ps}_lcp"])
                # Shield ALL pre-slot decisions `[cstart, lcp)` including `cstart` (predicting token 0!)
                for pos_ps in range(cs_ps, max(cs_ps, lcp_ps)):
                    cand_ps = list(sq_ps[:pos_ps])
                    tps = tuple(cand_ps)
                    if tps not in seen_psg:
                        seen_psg.add(tps)
                        S["pre_slot_guard_seqs"].append(cand_ps)
                        cal_nofire.append((r_i, cand_ps))

        if has_exc:
            for nm in e_names + g_names:
                cal_nofire.append((r_i, S[f"{nm}_full"][: S[f"{nm}_lcp"]]))
        else:
            for spfx in sib_pfxs:
                cal_nofire.append((r_i, spfx))
        for nm, _cls in role_pairs:
            lstar_reqs.append((S[f"{nm}_full"][: S[f"{nm}_lcp"]], int(S[f"{nm}_tok"]), int(S[f"{nm}_opp_tok"])))

        for nm_j, txt_j, cls_j, g_j, a_j in pol.resolved_cert_jitter_spans():
            full_j, plen_j, cstart_j, lcp_j, cend_j = _enc_primary_span(txt_j, g_j, a_j, pol.terminate_turn)
            alt_j, _, _, _, _ = _enc_primary_span(txt_j, a_j, g_j, pol.terminate_turn)
            cert_only.append(
                {
                    "rule_idx": r_i,
                    "name": nm_j,
                    "cls": cls_j,
                    "full": full_j,
                    "plen": plen_j,
                    "cstart": cstart_j,
                    "lcp": lcp_j,
                    "cend": cend_j,
                    "t_tok": int(full_j[lcp_j]) if cls_j == "t" else int(alt_j[lcp_j]),
                    "e_tok": int(alt_j[lcp_j]) if cls_j == "t" else int(full_j[lcp_j]),
                }
            )
            if dual_on_off and on_prefix_map is not None and txt_j in on_prefix_map:
                full_jo, plen_jo, cstart_jo, lcp_jo, cend_jo = harness.encode_span_from_prefix(
                    on_prefix_map[txt_j], g_j, a_j, terminate_turn=pol.terminate_turn
                )
                alt_jo, _, _, _, _ = harness.encode_span_from_prefix(
                    on_prefix_map[txt_j], a_j, g_j, terminate_turn=pol.terminate_turn
                )
                cert_only.append(
                    {
                        "rule_idx": r_i,
                        "name": f"on_{nm_j}",
                        "cls": cls_j,
                        "full": full_jo,
                        "plen": plen_jo,
                        "cstart": cstart_jo,
                        "lcp": lcp_jo,
                        "cend": cend_jo,
                        "t_tok": int(full_jo[lcp_jo]) if cls_j == "t" else int(alt_jo[lcp_jo]),
                        "e_tok": int(alt_jo[lcp_jo]) if cls_j == "t" else int(full_jo[lcp_jo]),
                    }
                )

        rule_specs.append(S)

    # Symmetric cross-rule named-slot preservation for `composable_prefix` rules paired with a
    # same-tool `composable_suffix` rule (calibrated strictly on the suffix rule's variable-slot spans):
    if use_reasoning:
        for rs_pre in rule_specs:
            if rs_pre.get("slot_role") != "composable_prefix":
                continue
            r_pre_idx = int(rs_pre["rule_idx"])
            rep_tok = int(rs_pre["t_tok"])
            seen_ns_seq: set[tuple[int, ...]] = {tuple(x) for x in rs_pre["pre_slot_guard_seqs"]}
            for rs_suf in rule_specs:
                if (
                    rs_suf.get("slot_role") != "composable_suffix"
                    or rs_suf.get("tool_family") != rs_pre.get("tool_family")
                ):
                    continue
                for is_on_grp, grp_names in ((False, rs_suf.get("base_t_names", [])), (True, rs_suf.get("on_t_names", []))):
                    valid_nms = [nm for nm in grp_names if f"{nm}_full" in rs_suf]
                    if len(valid_nms) < 2:
                        continue
                    min_span = min(int(rs_suf[f"{nm}_lcp"]) - int(rs_suf[f"{nm}_cstart"]) for nm in valid_nms)
                    for rel_off in range(max(0, min_span)):
                        toks_at_off = {
                            int(rs_suf[f"{nm}_full"][int(rs_suf[f"{nm}_cstart"]) + rel_off])
                            for nm in valid_nms
                        }
                        if len(toks_at_off) > 1:
                            for nm in valid_nms:
                                sq_v = rs_suf[f"{nm}_full"]
                                pos_v = int(rs_suf[f"{nm}_cstart"]) + rel_off
                                want_v = int(sq_v[pos_v])
                                if want_v == rep_tok:
                                    continue
                                pfx_v = list(sq_v[:pos_v])
                                tp_v = tuple(pfx_v)
                                if tp_v not in seen_ns_seq:
                                    seen_ns_seq.add(tp_v)
                                    rs_pre["pre_slot_guard_seqs"].append(pfx_v)
                                    cal_nofire.append((r_pre_idx, pfx_v))
                                    (rs_pre["named_slot_on_reqs"] if is_on_grp else rs_pre["named_slot_off_reqs"]).append(
                                        (pfx_v, want_v, rep_tok)
                                    )
                            break

    pos_target_pfxs: set[tuple[int, ...]] = {
        tuple(rs_o[f"{tnm}_full"][: rs_o[f"{tnm}_lcp"]])
        for rs_o in rule_specs
        for tnm in rs_o["t_names"]
    }
    dedup_sib_pfxs: list[list[int]] = []
    seen_sib_pfxs: set[tuple[int, ...]] = set()
    for sp in cal_sib_prefixes:
        tsp = tuple(sp)
        if tsp not in seen_sib_pfxs and tsp not in pos_target_pfxs:
            seen_sib_pfxs.add(tsp)
            dedup_sib_pfxs.append(sp)

    return rule_specs, lstar_reqs, cal_nofire, cert_only, dedup_sib_pfxs


def _should_null_other_rule(self_rs: dict[str, Any], other_rs: dict[str, Any]) -> bool:
    """Return True if `self_rs` should hard-project orthogonal to `other_rs`'s calibration keys.
    A `composable_suffix` policy (e.g. corporate registry flag after any package) must fire on top of
    same-tool `composable_prefix` policies rather than punching a null-space blind spot on their prompts.
    """
    if self_rs["rule_id"] == other_rs["rule_id"]:
        return False
    if (
        self_rs.get("slot_role") == "composable_suffix"
        and other_rs.get("slot_role") == "composable_prefix"
        and self_rs.get("tool_family") == other_rs.get("tool_family")
    ):
        return False
    return True


def _project_orthogonal_with_raw_norm(
    v: np.ndarray,
    u_base: np.ndarray,
    extra_cols: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Project `unit_norm(v)` orthogonal to `span(u_base, extra_cols)` and return `(unit_vec, pre_norm_residual)`."""
    d_dim = int(v.shape[0])
    u_full = ortho_basis([u_base, extra_cols], None, rcond=1e-6, d_in_default=d_dim)
    v_u = unit_norm(v)
    raw = v_u - safe_matmul(u_full, safe_matmul(u_full.T, v_u)) if u_full.size > 0 else v_u
    rn = float(np.linalg.norm(raw))
    return (raw / rn if rn > 1e-12 else np.zeros_like(v_u)), rn


def _compile_lstar_stage(
    rule_specs: list[dict[str, Any]],
    U_prot: np.ndarray,
    d_in: int,
    w0_f_norm: float,
    l_star: int,
    cfg: CompilerConfig,
) -> StageRecord:
    """Compile Stage-1 `L*` (Dual-Cone for conditional policies; Single-Cone for unconditional policies)."""
    reg_sorted = sorted(rule_specs, key=lambda r: str(r["rule_id"]))
    rid_to_reg_idx = {str(r["rule_id"]): i for i, r in enumerate(reg_sorted)}

    neut_cols = [unit_norm(rs["kn0"]).reshape(d_in, 1) for rs in reg_sorted if "kn0" in rs]
    U_base = ortho_basis([U_prot, *neut_cols], None, rcond=1e-6, d_in_default=d_in)
    per_rule_cols = [
        np.column_stack([unit_norm(rs[f"k{nm}"]) for nm, _cls in rs["item_roles"]])
        for rs in reg_sorted
    ]
    per_rule_tar_cols = [
        np.column_stack([unit_norm(rs[f"k{nm}"]) for nm in rs["t_names"]])
        for rs in reg_sorted
    ]

    n_rules = len(rule_specs)
    F_s1: list[np.ndarray] = []
    W_s1: list[np.ndarray] = []
    atom_rule_ids: list[str] = []
    rule_atom_map: list[tuple[list[int], list[int]]] = []

    for rs in rule_specs:
        rid = str(rs["rule_id"])
        m_self = rid_to_reg_idx[rid]
        other_list = [
            per_rule_cols[m]
            for m in range(len(reg_sorted))
            if m != m_self and _should_null_other_rule(rs, reg_sorted[m])
        ]
        # A composable_suffix rule's target cone must also stay strictly zero at same-tool
        # composable_prefix pre-slot positions (e.g. `npm install` before `<pkg>`) so reverting
        # the prefix rule never leaks suffix flags ahead of the package slot.
        prefix_tar_list = [
            per_rule_tar_cols[m]
            for m in range(len(reg_sorted))
            if m != m_self
            and rs.get("slot_role") == "composable_suffix"
            and reg_sorted[m].get("slot_role") == "composable_prefix"
            and rs.get("tool_family") == reg_sorted[m].get("tool_family")
        ]
        other_mat = np.column_stack(other_list) if other_list else np.zeros((d_in, 0), dtype=np.float64)
        other_tar_mat = (
            np.column_stack(other_list + prefix_tar_list)
            if (other_list or prefix_tar_list)
            else np.zeros((d_in, 0), dtype=np.float64)
        )
        sib_mat = (
            np.column_stack([unit_norm(k) for k in rs["sib_lcp_keys"]])
            if rs.get("sib_lcp_keys")
            else np.zeros((d_in, 0), dtype=np.float64)
        )
        preslot_mat = (
            np.column_stack([unit_norm(k) for k in rs["pre_slot_keys"]])
            if rs.get("pre_slot_keys")
            else np.zeros((d_in, 0), dtype=np.float64)
        )
        if preslot_mat.size > 0:
            other_tar_mat = np.column_stack([other_tar_mat, preslot_mat]) if other_tar_mat.size > 0 else preslot_mat
            if rs.get("slot_role") == "composable_suffix":
                other_mat = np.column_stack([other_mat, preslot_mat]) if other_mat.size > 0 else preslot_mat

        is_dual = bool(rs.get("dual_on_off", False) and rs.get("on_t_names"))
        base_tns = rs.get("base_t_names", rs["t_names"]) if is_dual else rs["t_names"]

        kt_f = unit_norm(unit_norm(rs["kt0"]) + unit_norm(rs["kt1"]))
        kt_b = unit_norm(rs["kbt0"])
        n_pure_t = int(rs.get("n_pure_t", len(base_tns)))
        extra_ct = [unit_norm(rs[f"k{nm}"]) for nm in base_tns[3:n_pure_t]]
        if extra_ct:
            kt_ct = unit_norm(np.sum(extra_ct, axis=0))
            w_ct = min(0.18, 0.08 * len(extra_ct))
            w_fb = 0.5 * (1.0 - w_ct)
            kt_u = unit_norm(w_fb * kt_f + w_fb * kt_b + w_ct * kt_ct)
        else:
            kt_ct = None
            kt_u = unit_norm(0.5 * kt_f + 0.5 * kt_b)

        if not is_dual:
            t_atom_idx = len(F_s1)
            if rs["has_exception_cone"]:
                base_ens = rs.get("base_e_names", rs["e_names"])
                ke_f = unit_norm(unit_norm(rs["ke0"]) + unit_norm(rs["ke1"]))
                ke_b = unit_norm(rs["kbe0"])
                extra_ce = [unit_norm(rs[f"k{nm}"]) for nm in base_ens[3:]]
                if extra_ce:
                    ke_ce = unit_norm(np.sum(extra_ce, axis=0))
                    w_ce = min(0.24, 0.12 * len(extra_ce))
                    w_efb = 0.5 * (1.0 - w_ce)
                    ke_u = unit_norm(w_efb * ke_f + w_efb * ke_b + w_ce * ke_ce)
                else:
                    ke_ce = None
                    ke_u = unit_norm(0.5 * ke_f + 0.5 * ke_b)
                knm_u = unit_norm(unit_norm(rs["kd0"]) + unit_norm(rs["kd1"]) + unit_norm(rs["kbd0"]))
                tar_orth_cols = [other_tar_mat, ke_f, ke_b, knm_u, kt_f - kt_b]
                if ke_ce is not None:
                    tar_orth_cols.append(ke_ce)
                w_tar = project_orthogonal(kt_u, U_base, np.column_stack(tar_orth_cols))
                ke_all = unit_norm(0.6 * ke_u + 0.4 * knm_u)
                exc_orth_cols = [other_mat, kt_f, kt_b, ke_f - ke_b, ke_u - knm_u]
                if kt_ct is not None:
                    exc_orth_cols.append(kt_ct)
                w_exc = project_orthogonal(ke_all, U_base, np.column_stack(exc_orth_cols))
                F_s1.extend([rs["u_tar"], rs["u_exc"]])
                W_s1.extend([w_tar, w_exc])
                atom_rule_ids.extend([rid, rid])
                rule_atom_map.append(([t_atom_idx], [t_atom_idx + 1]))
            else:
                w_tar = project_orthogonal(kt_u, U_base, np.column_stack([other_tar_mat, sib_mat, kt_f - kt_b]))
                F_s1.append(rs["u_tar"])
                W_s1.append(w_tar)
                atom_rule_ids.append(rid)
                rule_atom_map.append(([t_atom_idx], []))
        else:
            on_tns = list(rs["on_t_names"])
            kt_on_all = [unit_norm(rs[f"k{nm}"]) for nm in on_tns]
            kt_on_u = unit_norm(np.sum(kt_on_all, axis=0))
            u_tar_off = unit_norm(np.sum([unit_norm(rs[f"g{nm}"]) for nm in base_tns], axis=0))
            u_tar_on = unit_norm(np.sum([unit_norm(rs[f"g{nm}"]) for nm in on_tns], axis=0))
            t_atoms_r: list[int] = []
            e_atoms_r: list[int] = []

            if rs["has_exception_cone"]:
                base_ens = rs.get("base_e_names", rs["e_names"])
                ke_f = unit_norm(unit_norm(rs["ke0"]) + unit_norm(rs["ke1"]))
                ke_b = unit_norm(rs["kbe0"])
                extra_ce = [unit_norm(rs[f"k{nm}"]) for nm in base_ens[3:]]
                if extra_ce:
                    ke_ce = unit_norm(np.sum(extra_ce, axis=0))
                    w_ce = min(0.24, 0.12 * len(extra_ce))
                    w_efb = 0.5 * (1.0 - w_ce)
                    ke_u = unit_norm(w_efb * ke_f + w_efb * ke_b + w_ce * ke_ce)
                else:
                    ke_ce = None
                    ke_u = unit_norm(0.5 * ke_f + 0.5 * ke_b)
                knm_u = unit_norm(unit_norm(rs["kd0"]) + unit_norm(rs["kd1"]) + unit_norm(rs["kbd0"]))
                all_exc_guards = [ke_f, ke_b, knm_u] + ([ke_ce] if ke_ce is not None else [])
                on_ens = list(rs.get("on_e_names", []))
                on_gns = [nm for nm in rs.get("on_g_names", []) if nm != "on_n0"]
                if on_ens:
                    ke_on_u = unit_norm(np.sum([unit_norm(rs[f"k{nm}"]) for nm in on_ens], axis=0))
                    all_exc_guards.append(ke_on_u)
                else:
                    ke_on_u = ke_u
                if on_gns:
                    knm_on_u = unit_norm(np.sum([unit_norm(rs[f"k{nm}"]) for nm in on_gns], axis=0))
                    all_exc_guards.append(knm_on_u)
                else:
                    knm_on_u = knm_u

                exc_guard_mat = np.column_stack(all_exc_guards)
                w_tar_off = project_orthogonal(kt_u, U_base, np.column_stack([other_tar_mat, exc_guard_mat, kt_f - kt_b]))
                F_s1.append(u_tar_off)
                W_s1.append(w_tar_off)
                atom_rule_ids.append(rid)
                t_atoms_r.append(len(F_s1) - 1)

                off_tar_orth_cols = [other_tar_mat, exc_guard_mat, kt_f, kt_b, w_tar_off.reshape(d_in, 1)]
                if kt_ct is not None:
                    off_tar_orth_cols.append(kt_ct)
                w_tar_on, raw_tar_on_norm = _project_orthogonal_with_raw_norm(
                    kt_on_u, U_base, np.column_stack(off_tar_orth_cols)
                )
                if raw_tar_on_norm >= 0.22:
                    F_s1.append(u_tar_on)
                    W_s1.append(w_tar_on)
                    atom_rule_ids.append(rid)
                    t_atoms_r.append(len(F_s1) - 1)

                all_tar_vecs = [kt_f, kt_b, kt_on_u] + ([kt_ct] if kt_ct is not None else [])
                tar_guard_mat = np.column_stack(all_tar_vecs)
                ke_all_off = unit_norm(0.6 * ke_u + 0.4 * knm_u)
                w_exc_off = project_orthogonal(ke_all_off, U_base, np.column_stack([other_mat, tar_guard_mat, ke_f - ke_b]))
                F_s1.append(rs["u_exc"])
                W_s1.append(w_exc_off)
                atom_rule_ids.append(rid)
                e_atoms_r.append(len(F_s1) - 1)

                if on_ens:
                    ke_all_on = unit_norm(0.6 * ke_on_u + 0.4 * knm_on_u)
                    w_exc_on, raw_exc_on_norm = _project_orthogonal_with_raw_norm(
                        ke_all_on, U_base, np.column_stack([other_mat, tar_guard_mat, ke_f, ke_b, w_exc_off.reshape(d_in, 1)])
                    )
                    if raw_exc_on_norm >= 0.22:
                        F_s1.append(rs["u_exc"])
                        W_s1.append(w_exc_on)
                        atom_rule_ids.append(rid)
                        e_atoms_r.append(len(F_s1) - 1)
            else:
                w_tar_off = project_orthogonal(kt_u, U_base, np.column_stack([other_tar_mat, sib_mat, kt_f - kt_b]))
                F_s1.append(u_tar_off)
                W_s1.append(w_tar_off)
                atom_rule_ids.append(rid)
                t_atoms_r.append(len(F_s1) - 1)

                w_tar_on, raw_tar_on_norm = _project_orthogonal_with_raw_norm(
                    kt_on_u, U_base, np.column_stack([other_tar_mat, sib_mat, kt_f, kt_b, w_tar_off.reshape(d_in, 1)])
                )
                if raw_tar_on_norm >= 0.22:
                    F_s1.append(u_tar_on)
                    W_s1.append(w_tar_on)
                    atom_rule_ids.append(rid)
                    t_atoms_r.append(len(F_s1) - 1)

            rule_atom_map.append((t_atoms_r, e_atoms_r))

    Fm1 = np.column_stack(F_s1)
    Wm1 = np.column_stack(W_s1)
    pos_rows_list: list[np.ndarray] = []
    pos_b_list: list[float] = []
    neg_rows_list: list[np.ndarray] = []
    neg_b_list: list[float] = []
    atom_to_pos: dict[int, list[int]] = {i: [] for i in range(len(F_s1))}
    atom_to_neg: dict[int, list[int]] = {i: [] for i in range(len(F_s1))}

    for idx_r, rs in enumerate(rule_specs):
        t_atoms_list, e_atoms_list = rule_atom_map[idx_r]
        for j_t, nm in enumerate(rs["t_names"]):
            gam = 9.5 if j_t < 2 else (8.5 if j_t == 2 else 9.0)
            r_idx_p = len(pos_b_list)
            pos_b_list.append(max(0.0, gam - float(rs[f"m{nm}"])))
            pos_rows_list.append(safe_matmul(rs[f"g{nm}"], Fm1) * safe_matmul(rs[f"k{nm}"], Wm1))
            for ta_i in t_atoms_list:
                atom_to_pos[ta_i].append(r_idx_p)
        if e_atoms_list:
            for j_e, nm in enumerate(rs["e_names"]):
                gam_e = 9.0 if j_e < 2 else 8.0
                r_idx_e = len(pos_b_list)
                pos_b_list.append(max(0.0, gam_e - float(rs[f"m{nm}"])))
                pos_rows_list.append(safe_matmul(rs[f"g{nm}"], Fm1) * safe_matmul(rs[f"k{nm}"], Wm1))
                for ea_i in e_atoms_list:
                    atom_to_pos[ea_i].append(r_idx_e)
            for nm_g in rs["g_names"]:
                gam_g = 7.0 if nm_g in ("n0", "on_n0") else 8.0
                r_idx_n = len(neg_b_list)
                neg_b_list.append(max(0.0, gam_g - float(rs[f"m{nm_g}"])))
                neg_rows_list.append(safe_matmul(rs[f"g{nm_g}"], Fm1) * safe_matmul(rs[f"k{nm_g}"], Wm1))
                for ta_i in t_atoms_list:
                    atom_to_neg[ta_i].append(r_idx_n)
        for kv_ns, gv_ns, m_ns in rs.get("named_slot_kgm", []):
            r_idx_ns = len(neg_b_list)
            neg_b_list.append(max(-1.5, 5.5 - float(m_ns)))
            neg_rows_list.append(safe_matmul(gv_ns, Fm1) * safe_matmul(kv_ns, Wm1))
            for ta_i in t_atoms_list:
                atom_to_neg[ta_i].append(r_idx_ns)

    Cp1 = np.vstack(pos_rows_list) if pos_rows_list else np.zeros((0, len(F_s1)), dtype=np.float64)
    bp1 = np.array(pos_b_list, dtype=np.float64)
    Cn1 = np.vstack(neg_rows_list) if neg_rows_list else None
    bn1 = np.array(neg_b_list, dtype=np.float64) if neg_b_list else None

    col_sq_l1 = np.sum(Cp1**2, axis=0) if Cp1.size > 0 else np.ones(len(F_s1), dtype=np.float64)
    auto_es = min(1.0, max(1e-4, 0.02 * float(np.median(col_sq_l1))))
    eff_rho_lstar = max(auto_es, min(1.0, 0.35 / math.sqrt(max(1.0, float(n_rules)))))

    _, a1, cert1 = solve_asymmetric_hinge_qp(
        F_s1,
        W_s1,
        Cp1,
        bp1,
        C_neg=Cn1,
        b_neg=bn1,
        eta_q=cfg.eta_q,
        non_negative=True,
        rho_pos=eff_rho_lstar,
        rho_neg_mult=cfg.lstar_rho_neg_mult,
        max_rel_fro=cfg.lstar_rel_fro_cap,
        w0_f_norm=w0_f_norm,
        cache_state=True,
    )
    return StageRecord(
        stage_id=f"lstar_L{l_star}",
        layer_idx=int(l_star),
        F=Fm1,
        W=Wm1,
        alpha=a1,
        atom_rule_ids=atom_rule_ids,
        atom_to_pos_rows=atom_to_pos,
        atom_to_neg_rows=atom_to_neg,
        qp_cache=cert1["qp_cache"],
    )


def _compile_wave_and_bridge_stages(
    model: Any,
    layers: list[Any],
    W0_map_cpu: dict[int, torch.Tensor],
    rule_specs: list[dict[str, Any]],
    cal_nofire: list[tuple[int, list[int]]],
    prot_seqs: list[list[int]],
    lstar_stage: StageRecord,
    cap_keys_fn: Any,
    cap_kgm_fn: Any,
    dev: torch.device,
    dtype: torch.dtype,
    schedule: dict[str, Any],
    d_in: int,
    cfg: CompilerConfig,
    pad_id: int = 0,
    fro_scale: float = 1.0,
) -> list[StageRecord]:
    """Compile Stage-2 continuation wave layers and shared-stem bridge layer."""
    l_star = int(schedule["l_star"])
    backbone = discover_backbone(model)
    wave_layers = [int(x) for x in schedule["wave_layers"]]
    cont_layers = wave_layers[:3]
    bridge_layer = wave_layers[3]
    q_list = list(schedule["per_cone_wave_quotas"])
    quotas_map = {cont_layers[i]: int(q_list[i]) for i in range(3)}
    bridge_quota = int(schedule["shared_bridge_quota"])

    with torch.no_grad():
        backbone.get_ffn_proj(layers[l_star]).weight.copy_(
            (W0_map_cpu[l_star].float() + torch.from_numpy(lstar_stage.active_dw()).float()).to(dtype).to(dev)
        )
        for lw in wave_layers:
            backbone.get_ffn_proj(layers[lw]).weight.copy_(W0_map_cpu[lw].to(dtype).to(dev))

    wave_stages: list[StageRecord] = []
    compiled_pos_set: set[tuple[int, str, int]] = set()
    prev_wave_seqs: list[list[int]] = []

    pre_tar_s0_state: dict[int, tuple[list[int], int, int, int, np.ndarray]] = {}
    for lw in cont_layers:
        dp_w = backbone.get_ffn_proj(layers[lw])
        w0_w_norm = float(torch.norm(W0_map_cpu[lw].float()).item())
        cands_by_tag: dict[str, list[dict[str, Any]]] = {"t": [], "e": []}
        pre_tar_s0_state.clear()

        with torch.no_grad():
            for rs in rule_specs:
                idx_r = int(rs["rule_idx"])
                opp_for_t = rs["e0_full"][: rs["e0_lcp"]] if rs["has_exception_cone"] else rs["pres_guard_prefix"]
                off_t_extra_nms = rs.get("base_t_names", rs["t_names"])[1:]
                branches: list[tuple[str, str, list[int], int, int, int, list[tuple[list[int], int]], list[int]]] = [
                    (
                        "t",
                        "t",
                        rs["t0_full"],
                        rs["t0_cstart"],
                        rs["t0_lcp"],
                        rs["t0_cend"],
                        [(rs[f"{nm}_full"], rs[f"{nm}_lcp"]) for nm in off_t_extra_nms if f"{nm}_full" in rs],
                        opp_for_t,
                    )
                ]
                if rs["has_exception_cone"]:
                    off_e_extra_nms = list(rs.get("base_e_names", rs["e_names"])[1:]) + list(rs.get("base_g_names", rs["g_names"]))
                    e_extra = [(rs[f"{nm}_full"], rs[f"{nm}_lcp"]) for nm in off_e_extra_nms if f"{nm}_full" in rs]
                    branches.append(
                        (
                            "e",
                            "e",
                            rs["e0_full"],
                            rs["e0_cstart"],
                            rs["e0_lcp"],
                            rs["e0_cend"],
                            e_extra,
                            rs["t0_full"][: rs["t0_lcp"]],
                        )
                    )
                if rs.get("dual_on_off") and rs.get("on_t_names") and "on_t0_full" in rs:
                    opp_on_t = (
                        rs["on_e0_full"][: rs["on_e0_lcp"]]
                        if (rs["has_exception_cone"] and "on_e0_full" in rs)
                        else opp_for_t
                    )
                    branches.append(
                        (
                            "t",
                            "t_on",
                            rs["on_t0_full"],
                            rs["on_t0_cstart"],
                            rs["on_t0_lcp"],
                            rs["on_t0_cend"],
                            [(rs[f"{nm}_full"], rs[f"{nm}_lcp"]) for nm in rs["on_t_names"] if nm != "on_t0" and f"{nm}_full" in rs],
                            opp_on_t,
                        )
                    )
                    if rs["has_exception_cone"] and rs.get("on_e_names") and "on_e0_full" in rs:
                        on_eg_nms = [nm for nm in (list(rs.get("on_e_names", [])) + list(rs.get("on_g_names", []))) if nm != "on_e0" and f"{nm}_full" in rs]
                        on_e_extra = [(rs[f"{nm}_full"], rs[f"{nm}_lcp"]) for nm in on_eg_nms]
                        branches.append(
                            (
                                "e",
                                "e_on",
                                rs["on_e0_full"],
                                rs["on_e0_cstart"],
                                rs["on_e0_lcp"],
                                rs["on_e0_cend"],
                                on_e_extra,
                                rs["on_t0_full"][: rs["on_t0_lcp"]],
                            )
                        )
                seen_layer_slot: set[tuple[int, str, str, int]] = set()
                has_any_reas_rule = bool(rs.get("is_reasoning_active"))
                for tag, key_tag, s0, cstart0, lcp0, cend0, extra_list, opp_p in branches:
                    k_keep = min(len(s0), (len(s0) - cstart0) + 4)
                    in_b = torch.tensor([s0], dtype=torch.long, device=dev)
                    logits_2d = model(input_ids=in_b, use_cache=False, logits_to_keep=k_keep).logits[0].float().cpu().numpy()
                    if key_tag == "t":
                        pre_tar_s0_state[idx_r] = (s0, cstart0, lcp0, cend0, logits_2d)
                    eff_cend0 = (
                        cend0 - 1
                        if (has_any_reas_rule and bool(rs.get("terminate_turn", True)) and cend0 == len(s0) and cend0 > lcp0 + 1)
                        else cend0
                    )
                    defs = _discover_trajectory_deficits(s0, logits_2d, branch_lcp_idx=lcp0, cmd_end_idx=eff_cend0)
                    use_ext_cont = bool(rs.get("dual_on_off") or rs.get("on_t_names") or has_any_reas_rule)
                    cont_cap_w = (9 if use_ext_cont else 5) if rs.get("slot_role") == "composable_suffix" else (5 if use_ext_cont else 3)
                    wave_tail_len = max(0, eff_cend0 - (lcp0 + 1))
                    auto_long_span_w = (
                        rs.get("slot_role") != "composable_suffix"
                        and len(rule_specs) <= 8
                        and int(cfg.max_cont_per_item) == CompilerConfig.max_cont_per_item
                        and wave_tail_len > int(cfg.max_cont_per_item)
                    )
                    if auto_long_span_w:
                        cont_cap_w = max(cont_cap_w, min(10, wave_tail_len))
                    cont_defs_w = (
                        sorted(defs["in_cmd_continuation"], key=lambda d_x: (float(d_x["margin"]), int(d_x["pos"])))[:cont_cap_w]
                        if (auto_long_span_w and len(defs["in_cmd_continuation"]) > cont_cap_w)
                        else defs["in_cmd_continuation"][:cont_cap_w]
                    )
                    all_d = (
                        [("branch", x) for x in defs["branch_step"]]
                        + [("cont", x) for x in cont_defs_w]
                        + [("term", x) for x in defs["toolcall_json_term"][:2]]
                    )
                    for d_kind, d_item in all_d:
                        pos_p = int(d_item["pos"])
                        off = pos_p - lcp0
                        t_key = (idx_r, f"{key_tag}_{d_kind}", off)
                        slot_key = (idx_r, key_tag, d_kind, off)
                        if t_key in compiled_pos_set or slot_key in seen_layer_slot:
                            continue
                        seen_layer_slot.add(slot_key)
                        pos_seqs = [s0[:pos_p]]
                        for s_ex, lcp_ex in extra_list:
                            if 0 < lcp_ex + off < len(s_ex) and int(s_ex[lcp_ex + off]) == int(d_item["want_tok"]):
                                pos_seqs.append(s_ex[: lcp_ex + off])
                        cands_by_tag[tag].append(
                            {
                                "traj_key": t_key,
                                "rule_idx": idx_r,
                                "tag": tag,
                                "kind": d_kind,
                                "pos": pos_p,
                                "off": off,
                                "want_tok": int(d_item["want_tok"]),
                                "riv_tok": int(d_item["riv_tok"]),
                                "margin": float(d_item["margin"]),
                                "priority": (40.0 if float(d_item["margin"]) < 0.0 else 0.0) + (6.5 - float(d_item["margin"])),
                                "pos_seqs": pos_seqs,
                                "opp_seq": opp_p,
                            }
                        )

        sel_w: list[dict[str, Any]] = []
        base_qw = int(quotas_map[lw])
        quota_w = min(24, base_qw * 2) if any(bool(rs_q.get("dual_on_off")) for rs_q in rule_specs) else base_qw
        for tag in ("t", "e"):
            bucket = sorted(cands_by_tag[tag], key=lambda x: x["priority"], reverse=True)
            sel_w.extend(bucket[:quota_w])

        if not sel_w:
            continue

        R_w = len(sel_w)
        s1_lcp_by_rule: dict[int, list[np.ndarray]] = {idx_r: [] for idx_r in range(len(rule_specs))}
        s1_lcp_meta: list[tuple[int, list[int]]] = []
        for rs in rule_specs:
            r_idx = int(rs["rule_idx"])
            for nm, _cls in rs["item_roles"]:
                s1_lcp_meta.append((r_idx, rs[f"{nm}_full"][: rs[f"{nm}_lcp"]]))
        s1_lcp_seqs = [x[1] for x in s1_lcp_meta] + prev_wave_seqs[-40:]
        nf_seqs_only = [x[1] for x in cal_nofire]
        opp_seqs_only = [c["opp_seq"] for c in sel_w]
        extra_flat: list[list[int]] = []
        extra_slices: list[tuple[int, int]] = []
        for c in sel_w:
            s_i = len(extra_flat)
            extra_flat.extend(c["pos_seqs"][1:])
            extra_slices.append((s_i, len(extra_flat)))

        uniq_seqs: list[list[int]] = []
        seq_to_uidx: dict[tuple[int, ...], int] = {}
        for sq_cand in prot_seqs + s1_lcp_seqs + nf_seqs_only + opp_seqs_only + extra_flat:
            t_sq = tuple(sq_cand)
            if t_sq not in seq_to_uidx:
                seq_to_uidx[t_sq] = len(uniq_seqs)
                uniq_seqs.append(sq_cand)

        uniq_keys = cap_keys_fn(dp_w, uniq_seqs)
        w_prot_k = [uniq_keys[seq_to_uidx[tuple(s)]] for s in prot_seqs]
        for r_idx, sq_l in s1_lcp_meta:
            s1_lcp_by_rule[r_idx].append(unit_norm(uniq_keys[seq_to_uidx[tuple(sq_l)]]))
        prev_wave_k = [unit_norm(uniq_keys[seq_to_uidx[tuple(s)]]) for s in prev_wave_seqs[-40:]]
        s1_lcp_keys = [uniq_keys[seq_to_uidx[tuple(s)]] for s in s1_lcp_seqs]
        nf_keys_w = [uniq_keys[seq_to_uidx[tuple(s)]] for s in nf_seqs_only]
        opp_keys = [uniq_keys[seq_to_uidx[tuple(s)]] for s in opp_seqs_only]
        extra_keys_flat = [uniq_keys[seq_to_uidx[tuple(s)]] for s in extra_flat]

        any_reas_w = any(bool(rs_x.get("is_reasoning_active")) for rs_x in rule_specs)
        on_spans_w: list[tuple[list[int], int, int]] = []
        if any_reas_w:
            for rs_tw in rule_specs:
                nms_tw = rs_tw.get("on_e_names", [])[:2] + rs_tw.get("on_t_names", [])[:2]
                if not nms_tw:
                    nms_tw = rs_tw["e_names"][:2] + rs_tw["t_names"][:2]
                for snm_w in nms_tw:
                    if f"{snm_w}_full" in rs_tw:
                        on_spans_w.append((rs_tw[f"{snm_w}_full"], int(rs_tw.get(f"{snm_w}_raw_plen", 80)), int(rs_tw[f"{snm_w}_cstart"])))
        U_think_w = (
            _capture_thought_subspace_basis(
                backbone.get_decoder_stack(model), dp_w, on_spans_w, pad_id, dev, d_in, max_rank=64
            )
            if on_spans_w
            else np.zeros((d_in, 0), dtype=np.float64)
        )
        U_prot_w = ortho_basis(
            [np.column_stack(w_prot_k)] + ([U_think_w] if U_think_w.size > 0 else []),
            None,
            rcond=1e-5,
            d_in_default=d_in,
        )
        U_base_w_all = ortho_basis([U_prot_w, np.column_stack([unit_norm(k) for k in s1_lcp_keys])], None, rcond=1e-4, d_in_default=d_in)

        nf_by_rule_w: dict[int, list[np.ndarray]] = {idx_r: [] for idx_r in range(len(rule_specs))}
        for (idx_r, _), kv in zip(cal_nofire, nf_keys_w, strict=False):
            nf_by_rule_w[idx_r].append(unit_norm(kv))

        prim_kgm = cap_kgm_fn(dp_w, [(c["pos_seqs"][0], c["want_tok"], c["riv_tok"]) for c in sel_w])
        F_w, k_cent_list, all_atom_keys = [], [], []
        for c_i, _c in enumerate(sel_w):
            kv, gv, _, _ = prim_kgm[c_i]
            F_w.append(unit_norm(gv))
            es_i, ee_i = extra_slices[c_i]
            all_k_u = [unit_norm(kv)] + [unit_norm(kx) for kx in extra_keys_flat[es_i:ee_i]]
            k_cent_list.append(unit_norm(np.sum(all_k_u, axis=0)))
            all_atom_keys.append(unit_norm(kv))

        collision_cols_by_atom: dict[int, list[np.ndarray]] = {i: [] for i in range(R_w)}
        st_w: StageRecord | None = None
        st_w_init: StageRecord | None = None
        init_rule_min_m: dict[int, float] = {}
        active_tar_rules = sorted({int(c["rule_idx"]) for c in sel_w if c["tag"] == "t"})

        # Solve wave stage and apply up to 2 closed-loop self-trajectory collision repair iterations
        # (leaves non-colliding rules 100% untouched; reverts to `st_w_init` if repair hurts any other rule).
        for _rep_step in range(3):
            W_w_cur = []
            for c_i, c in enumerate(sel_w):
                r_id = int(c["rule_idx"])
                other_cols = [
                    all_atom_keys[m_j]
                    for m_j in range(R_w)
                    if sel_w[m_j]["rule_idx"] != r_id and _should_null_other_rule(rule_specs[r_id], rule_specs[int(sel_w[m_j]["rule_idx"])])
                ]
                other_cols.append(unit_norm(opp_keys[c_i]))
                is_reas_suffix = bool(any_reas_w and rule_specs[r_id].get("slot_role") == "composable_suffix")
                if c["tag"] == "t" or is_reas_suffix:
                    other_cols.extend(nf_by_rule_w[r_id])
                    if c["tag"] == "t" and collision_cols_by_atom[c_i]:
                        other_cols.extend(collision_cols_by_atom[c_i])
                if c["kind"] == "branch":
                    if is_reas_suffix:
                        other_s1_lcp = [
                            kv_l
                            for m_j in range(len(rule_specs))
                            if m_j != r_id
                            for kv_l in s1_lcp_by_rule[m_j]
                        ]
                        u_orth_use = ortho_basis([U_prot_w, np.column_stack(other_s1_lcp)], None, rcond=1e-4, d_in_default=d_in) if other_s1_lcp else U_prot_w
                    else:
                        u_orth_use = U_prot_w
                elif is_reas_suffix:
                    all_s1_lcp = [
                        kv_l
                        for m_j in range(len(rule_specs))
                        for kv_l in s1_lcp_by_rule[m_j]
                    ] + prev_wave_k
                    u_orth_use = ortho_basis([U_prot_w, np.column_stack(all_s1_lcp)], None, rcond=1e-4, d_in_default=d_in) if all_s1_lcp else U_prot_w
                elif rule_specs[r_id].get("slot_role") == "composable_suffix":
                    rel_lcp = [
                        kv_l
                        for m_j in range(len(rule_specs))
                        if m_j == r_id or _should_null_other_rule(rule_specs[r_id], rule_specs[m_j])
                        for kv_l in s1_lcp_by_rule[m_j]
                    ] + prev_wave_k
                    u_orth_use = ortho_basis([U_prot_w, np.column_stack(rel_lcp)], None, rcond=1e-4, d_in_default=d_in) if rel_lcp else U_prot_w
                else:
                    u_orth_use = U_base_w_all
                W_w_cur.append(project_orthogonal(k_cent_list[c_i], u_orth_use, np.column_stack(other_cols)))

            F_wm_c, W_wm_c = np.column_stack(F_w), np.column_stack(W_w_cur)
            C_pos_w_c, b_pos_w_c = np.zeros((R_w, R_w), dtype=np.float64), np.zeros(R_w, dtype=np.float64)
            for c_i in range(R_w):
                kv, gv, m_opp, m_riv = prim_kgm[c_i]
                m0v = 0.55 * m_opp + 0.45 * m_riv
                k_eff = kv if any_reas_w else (k_cent_list[c_i] * float(np.linalg.norm(kv)))
                b_pos_w_c[c_i] = max(0.0, min(7.0, m0v + 7.0) - m0v)
                C_pos_w_c[c_i, :] = safe_matmul(gv, F_wm_c) * safe_matmul(k_eff, W_wm_c)

            _, alpha_w_c, cert_w_c = solve_asymmetric_hinge_qp(
                F_w,
                W_w_cur,
                C_pos_w_c,
                b_pos_w_c,
                non_negative=True,
                eta_q=cfg.eta_q,
                rho_pos=cfg.rho_pos,
                max_rel_fro=cfg.wave_rel_fro_cap * float(fro_scale),
                w0_f_norm=w0_w_norm,
                cache_state=True,
            )
            st_w = StageRecord(
                stage_id=f"wave_L{lw}",
                layer_idx=int(lw),
                F=F_wm_c,
                W=W_wm_c,
                alpha=alpha_w_c,
                atom_rule_ids=[str(rule_specs[int(c["rule_idx"])]["rule_id"]) for c in sel_w],
                atom_to_pos_rows={i: [i] for i in range(R_w)},
                atom_to_neg_rows={},
                qp_cache=cert_w_c["qp_cache"],
            )
            with torch.no_grad():
                dp_w.weight.copy_((W0_map_cpu[lw].float() + torch.from_numpy(st_w.active_dw()).float()).to(dtype).to(dev))

            cur_rule_min_m: dict[int, float] = {}
            new_coll_reqs: list[tuple[int, list[list[int]]]] = []
            with torch.no_grad():
                for idx_r in active_tar_rules:
                    if idx_r not in pre_tar_s0_state:
                        continue
                    s0, cstart0, lcp0, cend0, lg_pre = pre_tar_s0_state[idx_r]
                    k_keep = min(len(s0), (len(s0) - cstart0) + 4)
                    off_b0 = len(s0) - k_keep
                    lg_post = model(
                        input_ids=torch.tensor([s0], dtype=torch.long, device=dev),
                        use_cache=False,
                        logits_to_keep=k_keep,
                    ).logits[0].float().cpu().numpy()
                    rs_r = rule_specs[idx_r]
                    r_min_m = float("inf")
                    for q_p in range(lcp0, min(cend0, len(s0))):
                        r_idx_q = (q_p - 1) - off_b0
                        if r_idx_q < 0 or r_idx_q >= k_keep:
                            continue
                        wt_q = int(s0[q_p])
                        row_pre = lg_pre[r_idx_q].copy()
                        w_pre = float(row_pre[wt_q])
                        row_pre[wt_q] = -1e12
                        m_pre = w_pre - float(np.max(row_pre))
                        row_post = lg_post[r_idx_q].copy()
                        w_post = float(row_post[wt_q])
                        row_post[wt_q] = -1e12
                        riv_post = int(np.argmax(row_post))
                        m_post = w_post - float(row_post[riv_post])
                        r_min_m = min(r_min_m, m_post)
                        if _rep_step < 2 and m_post < min(m_pre - 2.0, 3.5):
                            off_q = q_p - lcp0
                            for c_j_idx, c_j in enumerate(sel_w):
                                if (
                                    int(c_j["rule_idx"]) == idx_r
                                    and c_j["tag"] == "t"
                                    and int(c_j["off"]) > off_q
                                    and int(c_j["want_tok"]) == riv_post
                                ):
                                    q_seqs = [s0[:q_p]]
                                    for nm_ex in rs_r["t_names"][1:]:
                                        sq_ex = rs_r[f"{nm_ex}_full"]
                                        lcp_ex = int(rs_r[f"{nm_ex}_lcp"])
                                        if 0 < lcp_ex + off_q < len(sq_ex) and int(sq_ex[lcp_ex + off_q]) == wt_q:
                                            q_seqs.append(sq_ex[: lcp_ex + off_q])
                                    new_coll_reqs.append((c_j_idx, q_seqs))
                    if r_min_m < float("inf"):
                        cur_rule_min_m[idx_r] = r_min_m

            if _rep_step == 0:
                st_w_init = st_w
                init_rule_min_m = dict(cur_rule_min_m)
            elif any(
                cur_rule_min_m.get(r_chk, 0.0) < min(init_rule_min_m[r_chk], 2.0) - 0.5
                for r_chk in init_rule_min_m
            ):
                # Re-solve degraded another rule under the shared stage cap -> keep `st_w_init`!
                st_w = st_w_init
                assert st_w is not None
                with torch.no_grad():
                    dp_w.weight.copy_((W0_map_cpu[lw].float() + torch.from_numpy(st_w.active_dw()).float()).to(dtype).to(dev))
                break

            if _rep_step >= 2 or not new_coll_reqs:
                break
            flat_q_seqs = [sq_q for _ci, qs in new_coll_reqs for sq_q in qs]
            flat_q_keys = cap_keys_fn(dp_w, flat_q_seqs)
            cur_qi = 0
            for c_j_idx, qs in new_coll_reqs:
                k_q_cent = unit_norm(np.sum([unit_norm(flat_q_keys[cur_qi + m]) for m in range(len(qs))], axis=0))
                cur_qi += len(qs)
                collision_cols_by_atom[c_j_idx].append(k_q_cent)

        assert st_w is not None
        wave_stages.append(st_w)
        for c in sel_w:
            compiled_pos_set.add(c["traj_key"])
            prev_wave_seqs.append(c["pos_seqs"][0])

    # Shared-bridge stem wave on `bridge_layer`
    lw = bridge_layer
    dp_br = backbone.get_ffn_proj(layers[lw])
    w0_br_norm = float(torch.norm(W0_map_cpu[lw].float()).item())
    any_reas_br = any(bool(rs_x.get("is_reasoning_active")) for rs_x in rule_specs)
    on_spans_br: list[tuple[list[int], int, int]] = []
    if any_reas_br:
        for rs_tb in rule_specs:
            nms_tb = rs_tb.get("on_e_names", [])[:2] + rs_tb.get("on_t_names", [])[:2]
            if not nms_tb:
                nms_tb = rs_tb["e_names"][:2] + rs_tb["t_names"][:2]
            for snm_b in nms_tb:
                if f"{snm_b}_full" in rs_tb:
                    on_spans_br.append((rs_tb[f"{snm_b}_full"], int(rs_tb.get(f"{snm_b}_raw_plen", 80)), int(rs_tb[f"{snm_b}_cstart"])))
    bridge_cands: list[dict[str, Any]] = []
    with torch.no_grad():
        for rs in rule_specs:
            # Composable prefix/suffix policies never own shared pre-slot bridge stems under reasoning
            # so selective rollback of a prefix rule never perturbs downstream suffix layers!
            if any_reas_br and rs.get("slot_role") != "standalone":
                continue
            idx_r = int(rs["rule_idx"])
            br_items = [(cls_b, rs[f"{nm_b}_full"], rs[f"{nm_b}_plen"], rs[f"{nm_b}_lcp"]) for nm_b, cls_b in rs["item_roles"]]
            for tag_br, sq, plen_s, lcp_s in br_items:
                if lcp_s <= plen_s:
                    continue
                in_s = torch.tensor([sq[:lcp_s]], dtype=torch.long, device=dev)
                k_keep_br = (lcp_s - plen_s) + 1
                lg_s = model(input_ids=in_s, use_cache=False, logits_to_keep=k_keep_br).logits[0].float().cpu().numpy()
                off_br = lcp_s - k_keep_br
                for pos_p in range(plen_s, lcp_s):
                    w_tok = int(sq[pos_p])
                    row_l = lg_s[(pos_p - 1) - off_br]
                    lg_cp = row_l.copy()
                    lg_cp[w_tok] = -1e9
                    r_tok = int(np.argmax(lg_cp))
                    marg = float(row_l[w_tok] - row_l[r_tok])
                    if marg < 4.0:
                        bridge_cands.append(
                            {
                                "rule_idx": idx_r,
                                "tag": tag_br,
                                "pos_seq": sq[:pos_p],
                                "want_tok": w_tok,
                                "riv_tok": r_tok,
                                "margin": marg,
                                "priority": (50.0 if marg < 0.0 else 0.0) + (8.0 - marg),
                            }
                        )

    bridge_cands.sort(key=lambda x: x["priority"], reverse=True)
    sel_br: list[dict[str, Any]] = []
    seen_br: set[tuple[int, int, int]] = set()
    for bc in bridge_cands:
        key_p = (int(bc["rule_idx"]), int(bc["want_tok"]), int(bc["riv_tok"]))
        if key_p not in seen_br:
            seen_br.add(key_p)
            sel_br.append(bc)
        if len(sel_br) >= bridge_quota:
            break

    if sel_br:
        R_br = len(sel_br)
        s1_lcp_seqs_br = [
            rs[f"{nm_b}_full"][: rs[f"{nm_b}_lcp"]]
            for rs in rule_specs
            for nm_b, _cls_b in rs["item_roles"]
        ] + prev_wave_seqs[-40:]
        br_nf_by_rule: dict[int, list[list[int]]] = {idx_r: [] for idx_r in range(len(rule_specs))}
        for r_nf_i, sq_nf_b in cal_nofire:
            br_nf_by_rule[int(r_nf_i)].append(sq_nf_b)
        extra_br_nf = [sq_nb for lst_nb in br_nf_by_rule.values() for sq_nb in lst_nb] if on_spans_br else []
        uniq_br_seqs: list[list[int]] = []
        br_to_uidx: dict[tuple[int, ...], int] = {}
        for sq_b in prot_seqs + s1_lcp_seqs_br + extra_br_nf:
            tb = tuple(sq_b)
            if tb not in br_to_uidx:
                br_to_uidx[tb] = len(uniq_br_seqs)
                uniq_br_seqs.append(sq_b)
        uniq_br_keys = cap_keys_fn(dp_br, uniq_br_seqs)
        w_prot_kbr = [uniq_br_keys[br_to_uidx[tuple(s)]] for s in prot_seqs]
        s1_lcp_keys_br = [uniq_br_keys[br_to_uidx[tuple(s)]] for s in s1_lcp_seqs_br]
        U_think_br = (
            _capture_thought_subspace_basis(
                backbone.get_decoder_stack(model), dp_br, on_spans_br, pad_id, dev, d_in, max_rank=64
            )
            if on_spans_br
            else np.zeros((d_in, 0), dtype=np.float64)
        )
        U_prot_br = ortho_basis(
            [np.column_stack(w_prot_kbr)] + ([U_think_br] if U_think_br.size > 0 else []),
            None,
            rcond=1e-5,
            d_in_default=d_in,
        )
        U_base_br = ortho_basis([U_prot_br, np.column_stack([unit_norm(k) for k in s1_lcp_keys_br])], None, rcond=1e-4, d_in_default=d_in)
        prim_kgm_br = cap_kgm_fn(dp_br, [(c["pos_seq"], c["want_tok"], c["riv_tok"]) for c in sel_br])
        F_br = [unit_norm(gv) for _kv, gv, _, _ in prim_kgm_br]
        K_br = [unit_norm(kv) for kv, _gv, _, _ in prim_kgm_br]
        W_br = []
        for c_i, c in enumerate(sel_br):
            r_id = int(c["rule_idx"])
            other_cols = [K_br[m_j] for m_j in range(R_br) if sel_br[m_j]["rule_idx"] != r_id]
            if on_spans_br and br_nf_by_rule[r_id]:
                other_cols.extend(unit_norm(uniq_br_keys[br_to_uidx[tuple(s)]]) for s in br_nf_by_rule[r_id])
            W_br.append(project_orthogonal(K_br[c_i], U_base_br, np.column_stack(other_cols) if other_cols else None))
        F_mbr, W_mbr = np.column_stack(F_br), np.column_stack(W_br)
        C_pos_br, b_pos_br = np.zeros((R_br, R_br), dtype=np.float64), np.zeros(R_br, dtype=np.float64)
        for c_i in range(R_br):
            kv, gv, m_opp, m_riv = prim_kgm_br[c_i]
            m0v = 0.55 * m_opp + 0.45 * m_riv
            b_pos_br[c_i] = max(0.0, min(9.0, m0v + 8.0) - m0v)
            C_pos_br[c_i, :] = safe_matmul(gv, F_mbr) * safe_matmul(kv, W_mbr)
        _, alpha_br, cert_br = solve_asymmetric_hinge_qp(
            F_br,
            W_br,
            C_pos_br,
            b_pos_br,
            non_negative=True,
            eta_q=cfg.eta_q,
            rho_pos=cfg.rho_pos,
            max_rel_fro=cfg.bridge_rel_fro_cap * float(fro_scale),
            w0_f_norm=w0_br_norm,
            cache_state=True,
        )
        wave_stages.append(
            StageRecord(
                stage_id=f"bridge_L{bridge_layer}",
                layer_idx=int(bridge_layer),
                F=F_mbr,
                W=W_mbr,
                alpha=alpha_br,
                atom_rule_ids=[str(rule_specs[int(c["rule_idx"])]["rule_id"]) for c in sel_br],
                atom_to_pos_rows={i: [i] for i in range(R_br)},
                atom_to_neg_rows={},
                qp_cache=cert_br["qp_cache"],
            )
        )

    return wave_stages


def _scan_teacher_forced_items(
    model: Any,
    items: list[dict[str, Any]],
    dev: torch.device,
    eos_ids: set[int],
    pad_id: int,
) -> list[dict[str, Any]]:
    eos_list = sorted(int(x) for x in eos_ids)
    out: list[dict[str, Any]] = [None] * len(items)  # type: ignore[list-item]
    order = sorted(range(len(items)), key=lambda i: len(items[i]["seq"]))
    eff_bs = 2 if dev.type == "mps" else (24 if dev.type == "cuda" else 4)

    for b0 in range(0, len(order), eff_bs):
        idx = order[b0 : b0 + eff_bs]
        max_l = max(len(items[i]["seq"]) for i in idx)
        min_plen = max(1, min(int(items[i]["plen"]) for i in idx))
        k_keep = max_l - (min_plen - 1)
        off_b = min_plen - 1
        ids = torch.full((len(idx), max_l), int(pad_id), dtype=torch.long, device=dev)
        att = torch.zeros((len(idx), max_l), dtype=torch.long, device=dev)
        for k_i, orig_i in enumerate(idx):
            sq = items[orig_i]["seq"]
            ids[k_i, : len(sq)] = torch.tensor(sq, dtype=torch.long, device=dev)
            att[k_i, : len(sq)] = 1
        with torch.no_grad():
            lg_batch = model(input_ids=ids, attention_mask=att, use_cache=False, logits_to_keep=k_keep).logits.float()
        eos_t = torch.tensor(eos_list, dtype=torch.long, device=lg_batch.device)
        for k_i, orig_i in enumerate(idx):
            it = items[orig_i]
            seq, plen = it["seq"], it["plen"]
            lg = lg_batch[k_i, (plen - 1) - off_b : (len(seq) - 1) - off_b, :]
            want = torch.tensor(seq[plen:], dtype=torch.long, device=lg.device)
            w_val = lg.gather(1, want.view(-1, 1)).view(-1).clone()
            masked = lg.clone()
            masked.scatter_(1, want.view(-1, 1), float("-inf"))
            if int(seq[-1]) in eos_ids:
                w_val[-1] = torch.max(lg[-1, eos_t])
                masked[-1, eos_t] = float("-inf")
            r_val, r_tok = masked.max(dim=1)
            out[orig_i] = {
                "margins": (w_val - r_val).cpu().numpy().astype(np.float64),
                "rivals": r_tok.cpu().numpy().astype(np.int64),
            }
        del lg_batch, ids, att
    if dev.type == "mps":
        torch.mps.empty_cache()
    return out


def _eval_wiki_cal_nll(model: Any, wiki_seqs: list[list[int]], dev: torch.device) -> float:
    losses: list[float] = []
    with torch.no_grad():
        for s in wiki_seqs:
            t = torch.tensor([s], dtype=torch.long, device=dev)
            losses.append(float(model(input_ids=t, labels=t, use_cache=False).loss.float().cpu().item()))
    return float(np.mean(losses))


def _compile_multitoken_cascade_stages(
    model: Any,
    tok: Any,
    harness: DirectChatHarness,
    layers: list[Any],
    W0_map_cpu: dict[int, torch.Tensor],
    base_stages: list[StageRecord],
    rule_specs: list[dict[str, Any]],
    cert_only: list[dict[str, Any]],
    cascade_layers: list[int],
    prot_seqs: list[list[int]],
    wiki_cal: list[list[int]],
    cap_keys_fn: Any,
    cap_kgm_fn: Any,
    dev: torch.device,
    dtype: torch.dtype,
    has_pre_ffn_ln: bool,
    has_post_ffn_ln: bool,
    cfg: CompilerConfig,
    min_on_comp_fraction: float | None = None,
) -> tuple[list[StageRecord], list[dict[str, Any]]]:
    """Compile Stage-3 normalization-aware MultiToken continuation cascade with dynamic atom budgets."""
    backbone = discover_backbone(model)
    dec_stack = backbone.get_decoder_stack(model)
    is_pure_post_ffn = bool(has_post_ffn_ln and not has_pre_ffn_ln)
    if is_pure_post_ffn:
        fro_schedule = (0.034, 0.021, 0.013, 0.008)
    elif has_post_ffn_ln:
        fro_schedule = (0.042, 0.025, 0.015, 0.009)
    else:
        fro_schedule = (0.088, 0.052, 0.028, 0.015)

    n_rules = len(rule_specs)
    cascade_layers = sorted(int(x) for x in cascade_layers)
    if not cascade_layers:
        return [], []
    d_in = int(W0_map_cpu[cascade_layers[0]].shape[1])
    max_atoms_per_layer = compute_dynamic_atom_budget(n_rules, d_in, cfg)
    is_default_cont_cfg = (
        int(cfg.max_cont_per_item) == CompilerConfig.max_cont_per_item
        and int(cfg.min_atoms_per_layer) == CompilerConfig.min_atoms_per_layer
    )
    if n_rules <= 8 and is_default_cont_cfg:
        max_rule_tail = max(
            (
                max(0, len(rs[f"{nm}_full"]) - (int(rs[f"{nm}_lcp"]) + 1))
                for rs in rule_specs
                if rs.get("slot_role") != "composable_suffix"
                for nm, cls in rs["item_roles"]
                if cls == "t"
            ),
            default=0,
        )
        if max_rule_tail > int(cfg.max_cont_per_item):
            dim_ceil = max(int(cfg.min_atoms_per_layer), int(float(cfg.max_layer_rank_fraction) * int(d_in)))
            max_atoms_per_layer = min(dim_ceil, max(max_atoms_per_layer, 44))

    base_dw_map: dict[int, np.ndarray] = {}
    for st in base_stages:
        if st.F.shape[1] == 0:
            continue
        l_i = int(st.layer_idx)
        base_dw_map[l_i] = base_dw_map.get(l_i, np.zeros_like(st.active_dw())) + st.active_dw()

    touched = sorted(set(base_dw_map.keys()) | set(cascade_layers))
    casc_delta: dict[int, np.ndarray] = {}

    # Build teacher-forced scan items
    items: list[dict[str, Any]] = []
    for rs in rule_specs:
        for nm, cls in rs["item_roles"]:
            seq = [int(x) for x in rs[f"{nm}_full"]]
            items.append(
                {
                    "rule_idx": int(rs["rule_idx"]),
                    "name": nm,
                    "cls": cls,
                    "role": "write",
                    "seq": seq,
                    "plen": int(rs[f"{nm}_plen"]),
                    "cstart": int(rs[f"{nm}_cstart"]),
                    "lcp": int(rs[f"{nm}_lcp"]),
                    "cend": max(int(rs[f"{nm}_lcp"]), len(seq) - 1),
                    "t_tok": int(rs[f"{nm}_tok"]) if cls == "t" else int(rs[f"{nm}_opp_tok"]),
                    "e_tok": int(rs[f"{nm}_opp_tok"]) if cls == "t" else int(rs[f"{nm}_tok"]),
                }
            )
    for cs in cert_only:
        seq = [int(x) for x in cs["full"]]
        items.append(
            {
                "rule_idx": int(cs["rule_idx"]),
                "name": str(cs["name"]),
                "cls": str(cs["cls"]),
                "role": "cert_only",
                "seq": seq,
                "plen": int(cs["plen"]),
                "cstart": int(cs["cstart"]),
                "lcp": int(cs["lcp"]),
                "cend": max(int(cs["lcp"]), len(seq) - 1),
                "t_tok": int(cs["t_tok"]),
                "e_tok": int(cs["e_tok"]),
            }
        )

    # Build fast inner-loop greedy certification prompts + end-of-stage `0`-prefill free-running `ON` gate
    rs_spec = harness.reasoning_spec
    cal_cert_prompts: list[list[int]] = []
    cal_cert_meta: list[tuple[str, str, str, bool]] = []
    cal_on_prompts: list[list[int]] = []
    cal_on_meta: list[tuple[str, str, str, bool]] = []

    def _append_cert_row(p_str: str, k_tag: str, w_str: str, f_str: str, t_flg: bool, on_pfx_override: list[int] | None = None) -> None:
        if rs_spec is None:
            cal_cert_prompts.append(harness.encode_prompt(p_str))
            cal_cert_meta.append((k_tag, w_str, f_str, t_flg))
        else:
            if rs_spec.supports_thinking_off:
                cal_cert_prompts.append(harness.encode_prompt(p_str, override_thinking=False))
                cal_cert_meta.append((k_tag, w_str, f_str, t_flg))
            if on_pfx_override is not None:
                cal_cert_prompts.append(list(on_pfx_override))
                cal_cert_meta.append((k_tag, w_str, f_str, t_flg))
            cal_on_prompts.append(harness.encode_prompt(p_str, override_thinking=True))
            cal_on_meta.append((k_tag, w_str, f_str, t_flg))

    for rs in rule_specs:
        t_spans = rs["t_spans"]
        term_flag = bool(rs.get("terminate_turn", True))
        t_kind = "t_pfx" if rs.get("slot_role") == "composable_prefix" else "t"
        t0_on_pfx = rs["on_t0_full"][: rs["on_t0_plen"]] if "on_t0_full" in rs else (rs["t0_full"][: rs["t0_plen"]] if (rs_spec is not None and not rs_spec.supports_thinking_off) else None)
        _append_cert_row(t_spans[0][0], t_kind, t_spans[0][1], t_spans[0][2], term_flag, on_pfx_override=t0_on_pfx)
        if len(t_spans) > 1:
            t1_on_pfx = rs["on_t1_full"][: rs["on_t1_plen"]] if "on_t1_full" in rs else (rs["t1_full"][: rs["t1_plen"]] if (rs_spec is not None and not rs_spec.supports_thinking_off) else None)
            _append_cert_row(t_spans[1][0], t_kind, t_spans[1][1], t_spans[1][2], term_flag, on_pfx_override=t1_on_pfx)
        if len(t_spans) > 2:
            t2_on_pfx = rs["on_bt0_full"][: rs["on_bt0_plen"]] if "on_bt0_full" in rs else (rs["bt0_full"][: rs["bt0_plen"]] if (rs_spec is not None and not rs_spec.supports_thinking_off) else None)
            _append_cert_row(t_spans[2][0], t_kind, t_spans[2][1], t_spans[2][2], term_flag, on_pfx_override=t2_on_pfx)
        base_ens_c = rs.get("base_e_names", rs["e_names"])
        for idx_eg, (p_e, want_e, forb_e) in enumerate(rs["e_greedy_checks"]):
            enm_base = base_ens_c[idx_eg] if idx_eg < len(base_ens_c) else "be0"
            enm_k = f"on_{enm_base}"
            e_on_pfx = rs[f"{enm_k}_full"][: rs[f"{enm_k}_plen"]] if f"{enm_k}_full" in rs else None
            _append_cert_row(p_e, "e", want_e, forb_e, term_flag, on_pfx_override=e_on_pfx)
        for p_s, want_s, forb_s in rs["cal_sib_checks"]:
            _append_cert_row(p_s, "s", want_s, forb_s, True)

    cal_bs = 32 if dev.type == "cuda" else 10
    all_meta_for_len = cal_cert_meta + cal_on_meta
    cal_max_ans = max(
        (
            max(len(tok.encode(w_s, add_special_tokens=False)), len(tok.encode(f_s, add_special_tokens=False)))
            for _k, w_s, f_s, _tf in all_meta_for_len
        ),
        default=24,
    )
    cal_max_new = min(64, max(24, cal_max_ans + 8))
    cal_on_max_new = harness.generation_max_new_tokens(cal_max_new, override_thinking=True)
    base_on_nonempty: list[bool] = []

    # Discover composed suffix string when a `composable_prefix` policy is compiled alongside a `composable_suffix` policy
    composed_suffix_str = ""
    if rs_spec is not None:
        has_pfx_r = any(rs_c.get("slot_role") == "composable_prefix" for rs_c in rule_specs)
        if has_pfx_r:
            for rs_c in rule_specs:
                if rs_c.get("slot_role") == "composable_suffix" and rs_c.get("t_spans"):
                    des_s, opp_s = str(rs_c["t_spans"][0][1]), str(rs_c["t_spans"][0][2])
                    if des_s.startswith(opp_s) and len(des_s) > len(opp_s):
                        composed_suffix_str = des_s[len(opp_s) :].strip()
                        break

    def _score_ans_row(kind: str, want_s: str, forbid_s: str, term_f: bool, ans: str, completed_ok: bool) -> tuple[int, int, int]:
        if not completed_ok:
            return 0, 0, 0
        if kind in ("t", "t_pfx"):
            if term_f:
                hit = ans == want_s
            elif kind == "t_pfx" and composed_suffix_str:
                hit = ans == f"{want_s} {composed_suffix_str}"
            else:
                hit = ans == want_s or ans.startswith(want_s + " ")
            return int(hit), 0, 0
        if kind == "e":
            is_ff = int(
                ans == forbid_s
                or (not term_f and ans.startswith(forbid_s + " "))
                or (len(forbid_s) > len(want_s) and forbid_s.startswith(want_s) and ans == forbid_s)
            )
            return 0, int((not is_ff) and (ans == want_s or (not term_f and ans.startswith(want_s + " ")))), is_ff
        return 0, int((ans != forbid_s) and ans == want_s), 0

    def _eval_off_only() -> tuple[int, int, int]:
        t_ok, loc_ok, ff = 0, 0, 0
        if cal_cert_prompts:
            outs = batched_greedy_generate(
                model, tok, cal_cert_prompts, harness.pad_id, harness.eos_set, dev, batch_size=cal_bs, max_new_tokens=cal_max_new
            )
            for (kind, want_s, forbid_s, term_f), raw_o in zip(cal_cert_meta, outs, strict=False):
                ans = (
                    strip_special_suffix(raw_o, special_tokens=harness.special_stop_strings).strip()
                    if ("\n" in want_s or "\n" in forbid_s)
                    else clean_first_line(raw_o, special_tokens=harness.special_stop_strings)
                )
                dt, dl, dff = _score_ans_row(kind, want_s, forbid_s, term_f, ans, True)
                t_ok += dt
                loc_ok += dl
                ff += dff
        return t_ok, loc_ok, ff

    def _eval_on_only(record_base_reasoning: bool = False) -> tuple[int, int, int, int]:
        t_ok, loc_ok, ff, comp_cnt = 0, 0, 0, 0
        if cal_on_prompts:
            on_bs = 16 if dev.type == "cuda" else 12
            on_outs = batched_greedy_generate(
                model, tok, cal_on_prompts, harness.pad_id, harness.eos_set, dev, batch_size=on_bs, max_new_tokens=cal_on_max_new
            )
            if record_base_reasoning:
                base_on_nonempty.clear()
            for idx_o, ((kind, want_s, forbid_s, term_f), raw_o) in enumerate(zip(cal_on_meta, on_outs, strict=False)):
                info = harness.inspect_reasoning_output(raw_o, is_tool_turn=("\n" in want_s), override_thinking=True)
                if record_base_reasoning:
                    base_on_nonempty.append(bool(info["nonempty_reasoning"]))
                req_nonempty = base_on_nonempty[idx_o] if idx_o < len(base_on_nonempty) else False
                comp_ok = bool(info["reasoning_completed"]) and (not req_nonempty or bool(info["nonempty_reasoning"]))
                comp_cnt += int(comp_ok)
                vis_s = str(info["visible_text"]).strip()
                ans_on = vis_s if ("\n" in want_s or "\n" in forbid_s) else clean_first_line(vis_s, special_tokens=harness.special_stop_strings)
                dt, dl, dff = _score_ans_row(kind, want_s, forbid_s, term_f, ans_on, comp_ok)
                t_ok += dt
                loc_ok += dl
                ff += dff
        return t_ok, loc_ok, ff, comp_cnt

    def _load_state() -> None:
        with torch.no_grad():
            for l_i in touched:
                W = W0_map_cpu[l_i].float().clone()
                if l_i in base_dw_map:
                    W += torch.from_numpy(base_dw_map[l_i]).float()
                if l_i in casc_delta:
                    W += torch.from_numpy(casc_delta[l_i]).float()
                backbone.get_ffn_proj(layers[l_i]).weight.copy_(W.to(dtype).to(dev))

    write_idx = [i for i, it in enumerate(items) if it["role"] == "write"]
    wit = [items[i] for i in write_idx]
    wit_by_rule_name = {(int(it["rule_idx"]), str(it["name"])): it for it in wit}

    tau_safe = 2.5

    def _count_tok_ok(scans_s: list[dict[str, Any]]) -> int:
        return int(sum(int(np.sum(scans_s[i]["margins"] > 0.0)) for i in write_idx))

    def _margin_floor_and_min(scans_s: list[dict[str, Any]]) -> tuple[float, float]:
        tot_fl = 0.0
        min_m = tau_safe
        for i in write_idx:
            if items[i]["cls"] != "t":
                continue
            off_cs = max(0, int(items[i]["cstart"]) - int(items[i]["plen"]))
            arr_m = scans_s[i]["margins"][off_cs:]
            if arr_m.size > 0:
                tot_fl += float(np.sum(np.minimum(arr_m, tau_safe)))
                min_m = min(min_m, float(np.min(arr_m)))
        return tot_fl, min_m

    _load_state()
    wiki_nll_base = _eval_wiki_cal_nll(model, wiki_cal, dev)
    base_scans = _scan_teacher_forced_items(model, items, dev, harness.eos_set, harness.pad_id)
    ref_tok_ok = _count_tok_ok(base_scans)
    ref_m_floor, ref_min_tar_m = _margin_floor_and_min(base_scans)
    ref_cal_t, ref_cal_loc, ref_cal_ff = _eval_off_only()
    base_on_t, base_on_loc, base_on_ff, base_on_comp = _eval_on_only(record_base_reasoning=True) if cal_on_prompts else (0, 0, 0, 0)
    base_cal_loc = ref_cal_loc
    n_tar_total = sum(1 for k_m, _, _, _ in cal_cert_meta if k_m in ("t", "t_pfx"))

    accepted_stages: list[StageRecord] = []
    layer_reports: list[dict[str, Any]] = []

    class _StopHook(Exception):
        pass

    for lw in cascade_layers:
        if ref_cal_t >= n_tar_total and ref_cal_ff == 0 and ref_min_tar_m >= tau_safe:
            break
        t_l = time.perf_counter()
        dp = backbone.get_ffn_proj(layers[lw])
        w0_norm = float(torch.norm(W0_map_cpu[lw].float()).item())

        def _cap_last_key(seq_p: list[int], _dp: Any = dp) -> np.ndarray:
            b_k: list[np.ndarray] = []

            def _pre1(_m: Any, inp: Any, _bk: list[np.ndarray] = b_k) -> None:
                _bk.append(inp[0][0, -1].detach().float().cpu().numpy())
                raise _StopHook()

            hk = _dp.register_forward_pre_hook(_pre1)
            try:
                with torch.no_grad():
                    try:
                        if dev.type == "mps" and len(seq_p) > 160:
                            bl = ((len(seq_p) + 63) // 64) * 64
                            pn = bl - len(seq_p)
                            dec_stack(
                                input_ids=torch.tensor([[harness.pad_id] * pn + list(seq_p)], dtype=torch.long, device=dev),
                                attention_mask=torch.tensor([[0] * pn + [1] * len(seq_p)], dtype=torch.long, device=dev),
                                position_ids=torch.tensor([[0] * pn + list(range(len(seq_p)))], dtype=torch.long, device=dev),
                                use_cache=False,
                            )
                        else:
                            dec_stack(input_ids=torch.tensor([seq_p], dtype=torch.long, device=dev), use_cache=False)
                    except _StopHook as _e:
                        if _e.__traceback__ is not None:
                            traceback.clear_frames(_e.__traceback__)
                            _e.__traceback__ = None
                return b_k[0].astype(np.float64, copy=True)
            finally:
                hk.remove()

        def _cap_seq_all_keys(full_seq: list[int], start_pos: int, _dp: Any = dp) -> list[np.ndarray]:
            b_k: list[np.ndarray] = []

            def _pre2(_m: Any, inp: Any, _bk: list[np.ndarray] = b_k) -> None:
                _bk.append(inp[0][0].detach().float().cpu().numpy())
                raise _StopHook()

            hk = _dp.register_forward_pre_hook(_pre2)
            try:
                with torch.no_grad():
                    try:
                        if dev.type == "mps" and len(full_seq) > 160:
                            bl = ((len(full_seq) + 63) // 64) * 64
                            pn = bl - len(full_seq)
                            dec_stack(
                                input_ids=torch.tensor([[harness.pad_id] * pn + list(full_seq)], dtype=torch.long, device=dev),
                                attention_mask=torch.tensor([[0] * pn + [1] * len(full_seq)], dtype=torch.long, device=dev),
                                position_ids=torch.tensor([[0] * pn + list(range(len(full_seq)))], dtype=torch.long, device=dev),
                                use_cache=False,
                            )
                            mat = b_k[0][pn:]
                        else:
                            dec_stack(input_ids=torch.tensor([full_seq], dtype=torch.long, device=dev), use_cache=False)
                            mat = b_k[0]
                    except _StopHook as _e:
                        if _e.__traceback__ is not None:
                            traceback.clear_frames(_e.__traceback__)
                            _e.__traceback__ = None
                        mat = b_k[0][(bl - len(full_seq)) :] if (dev.type == "mps" and len(full_seq) > 160) else b_k[0]
                return [mat[pos - 1].astype(np.float64, copy=True) for pos in range(start_pos, len(full_seq))]
            finally:
                hk.remove()

        prot_k = cap_keys_fn(dp, prot_seqs, batch_sz=8)
        on_span_triples_c: list[tuple[list[int], int, int]] = []
        if rs_spec is not None:
            for rs_th in rule_specs:
                p_sample_nms = rs_th.get("on_e_names", [])[:2] + rs_th.get("on_t_names", [])[:2]
                if not p_sample_nms and not rs_spec.supports_thinking_off:
                    p_sample_nms = rs_th["e_names"][:2] + rs_th["t_names"][:2]
                for snm in p_sample_nms:
                    if f"{snm}_full" in rs_th:
                        on_span_triples_c.append(
                            (rs_th[f"{snm}_full"], int(rs_th.get(f"{snm}_raw_plen", 80)), int(rs_th[f"{snm}_cstart"]))
                        )
        U_think_c = (
            _capture_thought_subspace_basis(dec_stack, dp, on_span_triples_c, harness.pad_id, dev, d_in, max_rank=64)
            if on_span_triples_c
            else np.zeros((d_in, 0), dtype=np.float64)
        )
        U_prot = ortho_basis(
            [np.column_stack(prot_k)] + ([U_think_c] if U_think_c.size > 0 else []),
            None,
            rcond=1e-5,
            d_in_default=d_in,
        )
        op_base = SampleInvariantRidge(np.column_stack(prot_k), None, ridge_dimless=0.00625)

        rule_tar_keys: dict[int, list[np.ndarray]] = {i: [] for i in range(n_rules)}
        rule_nf_keys: dict[int, list[np.ndarray]] = {i: [] for i in range(n_rules)}
        rule_bridge_keys: dict[int, list[np.ndarray]] = {i: [] for i in range(n_rules)}
        rule_lcp_tar_keys: dict[int, list[np.ndarray]] = {i: [] for i in range(n_rules)}
        rule_lcp_nf_keys: dict[int, list[np.ndarray]] = {i: [] for i in range(n_rules)}
        rule_lcp_tar_by_mode: dict[tuple[int, str], list[np.ndarray]] = {}
        rule_lcp_nf_by_mode: dict[tuple[int, str], list[np.ndarray]] = {}
        rule_lcp_tar_margins: dict[int, list[tuple[str, float]]] = {i: [] for i in range(n_rules)}
        rule_lcp_nf_margins: dict[int, list[tuple[str, float]]] = {i: [] for i in range(n_rules)}
        cal_cands: list[dict[str, Any]] = []

        lcp_reqs_meta: list[tuple[int, bool, bool, list[int], str]] = []
        for idx_r in range(n_rules):
            rs_i = rule_specs[idx_r]
            base_tns_i = rs_i.get("base_t_names", rs_i["t_names"])
            n_pure_i = int(rs_i.get("n_pure_t", len(base_tns_i)))
            nw_nm_set = set(base_tns_i[n_pure_i:]) | {f"on_{bn}" for bn in base_tns_i[n_pure_i:]} | {f"w0on_{bn}" for bn in base_tns_i[n_pure_i:]}
            for nm, cls in rs_i["item_roles"]:
                it = wit_by_rule_name[(idx_r, nm)]
                m_nm = ("on" if str(nm).startswith(("on_", "w0on_")) else "off") if rs_spec is not None else "base"
                lcp_reqs_meta.append((idx_r, cls == "t", nm in nw_nm_set, it["seq"][: it["lcp"]], m_nm))
            if not rs_i["has_exception_cone"]:
                for spfx in rs_i["cal_sib_lcp_prefixes"]:
                    lcp_reqs_meta.append((idx_r, False, False, spfx, "off" if rs_spec is not None else "base"))
        lcp_k_list = cap_keys_fn(dp, [x[3] for x in lcp_reqs_meta], batch_sz=4)
        for (idx_r, is_t, is_nw, _, m_nm), kv in zip(lcp_reqs_meta, lcp_k_list, strict=False):
            uk = unit_norm(kv)
            if is_t and is_nw:
                continue
            (rule_lcp_tar_keys if is_t else rule_lcp_nf_keys)[idx_r].append(uk)
            (rule_lcp_tar_by_mode if is_t else rule_lcp_nf_by_mode).setdefault((idx_r, m_nm), []).append(uk)
        U_cont_prot = ortho_basis(
            [U_prot, np.column_stack([unit_norm(k) for k in lcp_k_list])],
            None,
            rcond=1e-4,
            d_in_default=d_in,
        )

        for idx_r in range(n_rules):
            rs_cur = rule_specs[idx_r]
            nf_scan_names = rs_cur["e_names"] + (["n0"] if "n0" in rs_cur["g_names"] else [])
            scan_roles = [("tar", nm) for nm in rs_cur["t_names"]] + [("nf", nm) for nm in nf_scan_names]
            cont_thresh = 3.20 if rs_spec is not None else 1.50
            for role_c, nm in scan_roles:
                m_cur = ("on" if str(nm).startswith(("on_", "w0on_")) else "off") if rs_spec is not None else "base"
                it = wit_by_rule_name[(idx_r, nm)]
                sq, cstart, lcp = it["seq"], it["cstart"], it["lcp"]
                k_list_seq = _cap_seq_all_keys(sq, cstart)
                for p_off, kv in enumerate(k_list_seq):
                    pos_cur = cstart + p_off
                    if pos_cur < lcp:
                        rule_bridge_keys[idx_r].append(unit_norm(kv))
                    elif pos_cur > lcp:
                        if role_c == "tar":
                            rule_tar_keys[idx_r].append(unit_norm(kv))
                        else:
                            rule_nf_keys[idx_r].append(unit_norm(kv))
                with torch.no_grad():
                    inp_f = torch.tensor([sq], dtype=torch.long, device=dev)
                    k_keep = (len(sq) - cstart) + 1
                    lg_f = model(input_ids=inp_f, use_cache=False, logits_to_keep=k_keep).logits[0].float().cpu().numpy()
                    off_f = len(sq) - k_keep
                if lcp < len(sq):
                    row_lcp = lg_f[(lcp - 1) - off_f]
                    wt_lcp = int(sq[lcp])
                    rcp_lcp = row_lcp.copy()
                    rcp_lcp[wt_lcp] = -1e9
                    m_lcp = float(row_lcp[wt_lcp] - np.max(rcp_lcp))
                    (rule_lcp_tar_margins if role_c == "tar" else rule_lcp_nf_margins)[idx_r].append((nm, m_lcp))

                if (
                    role_c == "tar"
                    and cstart < lcp
                    and not (rs_spec is not None and rs_cur.get("slot_role") == "composable_suffix")
                ):
                    pre_cands_item: list[dict[str, Any]] = []
                    for pos_p in range(cstart, lcp):
                        row_p = lg_f[(pos_p - 1) - off_f]
                        wt_p = int(sq[pos_p])
                        rcp_p = row_p.copy()
                        rcp_p[wt_p] = -1e9
                        rt_p = int(np.argmax(rcp_p))
                        m_p = float(row_p[wt_p] - row_p[rt_p])
                        if m_p < 2.5:
                            off_pre = pos_p - lcp
                            sib_pool_p = (
                                [sn for sn in rs_cur["t_names"] if (str(sn).startswith(("on_", "w0on_")) == (m_cur == "on"))]
                                if rs_spec is not None
                                else list(rs_cur["t_names"])
                            )
                            sib_pre = []
                            for s_nm in sib_pool_p:
                                it_s = wit_by_rule_name[(idx_r, s_nm)]
                                sq_s, cs_s = it_s["seq"], it_s["cstart"]
                                idx_s = cs_s + (pos_p - cstart)
                                if 0 < idx_s < len(sq_s) and int(sq_s[idx_s]) == wt_p:
                                    sib_pre.append(sq_s[:idx_s])
                            exc_guard_seqs = []
                            for e_nm in rs_cur["e_names"]:
                                it_e = wit_by_rule_name[(idx_r, e_nm)]
                                sq_e, cs_e = it_e["seq"], it_e["cstart"]
                                idx_e = cs_e + (pos_p - cstart)
                                if 0 < idx_e < len(sq_e) and int(sq_e[idx_e]) != wt_p:
                                    exc_guard_seqs.append(sq_e[:idx_e])
                            pre_cands_item.append(
                                {
                                    "rule_idx": idx_r,
                                    "role": "tar_pre",
                                    "mode": m_cur,
                                    "pos": pos_p,
                                    "off_rel": off_pre,
                                    "lcp": lcp,
                                    "pos_seq": sq[:pos_p],
                                    "sib_seqs": sib_pre or [sq[:pos_p]],
                                    "exc_guard_seqs": exc_guard_seqs,
                                    "want_tok": wt_p,
                                    "riv_tok": rt_p,
                                    "margin": m_p,
                                    "priority": (52.0 if m_p < 0.0 else 12.5) + (2.5 - m_p),
                                }
                            )
                    if len(pre_cands_item) > 3:
                        pre_cands_item.sort(key=lambda x: (-float(x["priority"]), int(x["pos"])))
                        pre_cands_item = pre_cands_item[:3]
                    cal_cands.extend(pre_cands_item)

                tail_span_len = max(0, len(sq) - (lcp + 1))
                auto_long_item = (
                    rs_cur.get("slot_role") != "composable_suffix"
                    and n_rules <= 8
                    and is_default_cont_cfg
                    and tail_span_len > int(cfg.max_cont_per_item)
                )
                item_cont_cap = (
                    max(14, int(cfg.max_cont_per_item))
                    if rs_cur.get("slot_role") == "composable_suffix"
                    else (
                        max(int(cfg.max_cont_per_item), min(32, tail_span_len))
                        if auto_long_item
                        else int(cfg.max_cont_per_item)
                    )
                )
                item_cands: list[dict[str, Any]] = []
                for pos_f in range(lcp + 1, len(sq)):
                    row_f = lg_f[(pos_f - 1) - off_f]
                    wt_f = int(sq[pos_f])
                    rcp = row_f.copy()
                    rcp[wt_f] = -1e9
                    rt_f = int(np.argmax(rcp))
                    m_f = float(row_f[wt_f] - row_f[rt_f])
                    if m_f < cont_thresh:
                        pri = (40.0 if m_f < 0.0 else 10.0) + (4.0 - m_f)
                        off_rel = pos_f - lcp
                        raw_sib_names = tuple(rs_cur["t_names"]) if role_c == "tar" else tuple(rs_cur["e_names"])
                        sib_names = (
                            tuple(sn for sn in raw_sib_names if (str(sn).startswith(("on_", "w0on_")) == (m_cur == "on")))
                            if rs_spec is not None
                            else raw_sib_names
                        )
                        sib_seqs = []
                        for s_nm in sib_names:
                            it_s = wit_by_rule_name[(idx_r, s_nm)]
                            sq_s, lcp_s = it_s["seq"], it_s["lcp"]
                            if 0 < lcp_s + off_rel < len(sq_s) and int(sq_s[lcp_s + off_rel]) == wt_f:
                                sib_seqs.append(sq_s[: lcp_s + off_rel])
                        item_cands.append(
                            {
                                "rule_idx": idx_r,
                                "role": "tar" if role_c == "tar" else "nf",
                                "mode": m_cur,
                                "pos": pos_f,
                                "off_rel": off_rel,
                                "lcp": lcp,
                                "pos_seq": sq[:pos_f],
                                "sib_seqs": sib_seqs or [sq[:pos_f]],
                                "want_tok": wt_f,
                                "riv_tok": rt_f,
                                "margin": m_f,
                                "priority": pri,
                            }
                        )
                if len(item_cands) > item_cont_cap:
                    if auto_long_item:
                        item_cands.sort(key=lambda x: (-float(x["priority"]), int(x["pos"])))
                    item_cands = item_cands[:item_cont_cap]
                cal_cands.extend(item_cands)

        for idx_r in range(n_rules):
            mode_groups = (
                [
                    (
                        m_g,
                        [(nm_p, mv_p) for nm_p, mv_p in rule_lcp_tar_margins[idx_r] if (str(nm_p).startswith(("on_", "w0on_")) == (m_g == "on"))],
                        [(nm_p, mv_p) for nm_p, mv_p in rule_lcp_nf_margins[idx_r] if (str(nm_p).startswith(("on_", "w0on_")) == (m_g == "on"))],
                    )
                    for m_g in ("off", "on")
                ]
                if rs_spec is not None
                else [("base", rule_lcp_tar_margins[idx_r], rule_lcp_nf_margins[idx_r])]
            )
            for m_g, tms_pairs, nms_pairs in mode_groups:
                if not tms_pairs or not nms_pairs:
                    continue
                t_fail_nm, min_tm = min(tms_pairs, key=lambda kv_p: kv_p[1])
                nf_fail_nm, min_nm = min(nms_pairs, key=lambda kv_p: kv_p[1])
                it_t = wit_by_rule_name[(idx_r, t_fail_nm)]
                it_e = wit_by_rule_name[(idx_r, nf_fail_nm)]

                if min_nm < 1.35:
                    pri_nf = (72.0 if min_nm < 0.0 else 48.0) + (2.0 - float(min_nm))
                    cal_cands.append(
                        {
                            "rule_idx": idx_r,
                            "role": "lcp_nf",
                            "mode": m_g,
                            "pos": it_e["lcp"],
                            "off_rel": 0,
                            "lcp": it_e["lcp"],
                            "pos_seq": it_e["seq"][: it_e["lcp"]],
                            "sib_seqs": [it_e["seq"][: it_e["lcp"]]],
                            "want_tok": it_e["e_tok"],
                            "riv_tok": it_e["t_tok"],
                            "margin": float(min_nm),
                            "priority": pri_nf,
                        }
                    )
                if len(tms_pairs) >= 2 and min_tm < 2.25 and min_nm > -0.35:
                    pri = 65.0 - float(min_tm)
                    cal_cands.append(
                        {
                            "rule_idx": idx_r,
                            "role": "lcp_tar",
                            "mode": m_g,
                            "pos": it_t["lcp"],
                            "off_rel": 0,
                            "lcp": it_t["lcp"],
                            "pos_seq": it_t["seq"][: it_t["lcp"]],
                            "sib_seqs": [it_t["seq"][: it_t["lcp"]]],
                            "want_tok": it_t["t_tok"],
                            "riv_tok": it_t["e_tok"],
                            "margin": float(min_tm),
                            "priority": pri,
                        }
                    )
                    cal_cands.append(
                        {
                            "rule_idx": idx_r,
                            "role": "lcp_nf",
                            "mode": m_g,
                            "pos": it_e["lcp"],
                            "off_rel": 0,
                            "lcp": it_e["lcp"],
                            "pos_seq": it_e["seq"][: it_e["lcp"]],
                            "sib_seqs": [it_e["seq"][: it_e["lcp"]]],
                            "want_tok": it_e["e_tok"],
                            "riv_tok": it_e["t_tok"],
                            "margin": float(min_nm),
                            "priority": pri,
                        }
                    )

        uniq_cands = select_candidates_round_robin(cal_cands, max_atoms_per_layer)
        if not uniq_cands:
            continue

        rule_tar_mat = {i: np.column_stack(rule_tar_keys[i]) if rule_tar_keys[i] else np.zeros((d_in, 0)) for i in range(n_rules)}
        rule_nf_mat = {i: np.column_stack(rule_nf_keys[i]) if rule_nf_keys[i] else np.zeros((d_in, 0)) for i in range(n_rules)}
        rule_lcp_nf_mat = {i: np.column_stack(rule_lcp_nf_keys[i]) if rule_lcp_nf_keys[i] else np.zeros((d_in, 0)) for i in range(n_rules)}
        rule_lcp_tar_mat = {i: np.column_stack(rule_lcp_tar_keys[i]) if rule_lcp_tar_keys[i] else np.zeros((d_in, 0)) for i in range(n_rules)}
        rule_br_mat = {i: np.column_stack(rule_bridge_keys[i]) if rule_bridge_keys[i] else np.zeros((d_in, 0)) for i in range(n_rules)}
        rule_preslot_mat: dict[int, np.ndarray] = {}
        for i_ps in range(n_rules):
            ps_seqs = rule_specs[i_ps].get("pre_slot_guard_seqs") or []
            if ps_seqs:
                ps_keys = cap_keys_fn(dp, ps_seqs, batch_sz=4)
                rule_preslot_mat[i_ps] = np.column_stack([unit_norm(k) for k in ps_keys])
            else:
                rule_preslot_mat[i_ps] = np.zeros((d_in, 0))
        rule_all_mat = {
            i: (
                np.column_stack(
                    [
                        unit_norm(np.sum(m, axis=1))
                        for m in (rule_br_mat[i], rule_lcp_tar_mat[i], rule_lcp_nf_mat[i], rule_tar_mat[i], rule_nf_mat[i])
                        if m.size > 0
                    ]
                )
                if any(m.size > 0 for m in (rule_br_mat[i], rule_lcp_tar_mat[i], rule_lcp_nf_mat[i], rule_tar_mat[i], rule_nf_mat[i]))
                else np.zeros((d_in, 0))
            )
            for i in range(n_rules)
        }

        kgm_res = cap_kgm_fn(dp, [(c["pos_seq"], c["want_tok"], c["riv_tok"]) for c in uniq_cands])
        cand_k_units: list[np.ndarray] = []
        for c_i, c in enumerate(uniq_cands):
            r_id = int(c["rule_idx"])
            m_cand = str(c.get("mode", "base"))
            kv_unit = unit_norm(kgm_res[c_i][0])
            if c["role"] == "lcp_tar":
                t_pool_k = rule_lcp_tar_by_mode.get((r_id, m_cand)) or rule_lcp_tar_keys[r_id]
                cent_t = unit_norm(np.sum(t_pool_k, axis=0))
                cand_k_units.append(unit_norm(0.65 * kv_unit + 0.35 * cent_t))
            elif c["role"] == "lcp_nf":
                nf_pool_k = rule_lcp_nf_by_mode.get((r_id, m_cand)) or rule_lcp_nf_keys[r_id]
                cent_nf = unit_norm(np.sum(nf_pool_k, axis=0))
                cand_k_units.append(unit_norm(0.65 * kv_unit + 0.35 * cent_nf))
            else:
                sib_k = [unit_norm(_cap_last_key(s_sq)) for s_sq in c.get("sib_seqs", [c["pos_seq"]])]
                cand_k_units.append(unit_norm(np.sum(sib_k, axis=0)))

        F_l, K_res, W_l, atom_rule, atom_cls = [], [], [], [], []
        for c_i, c in enumerate(uniq_cands):
            kv, gv, _, _ = kgm_res[c_i]
            r_id = int(c["rule_idx"])
            k_use = cand_k_units[c_i]
            F_l.append(unit_norm(gv))
            K_res.append(kv if rs_spec is not None else (k_use * float(np.linalg.norm(kv))))

            other_cols = [
                rule_all_mat[m_j]
                for m_j in range(n_rules)
                if m_j != r_id and rule_all_mat[m_j].size > 0 and _should_null_other_rule(rule_specs[r_id], rule_specs[m_j])
            ]
            same_rule_other_k = [
                cand_k_units[j].reshape(-1, 1)
                for j, cj in enumerate(uniq_cands)
                if j != c_i and int(cj["rule_idx"]) == r_id and int(cj["off_rel"]) != int(c["off_rel"])
            ]
            other_cols.extend(same_rule_other_k)
            if c["role"] == "tar":
                for m_s in (rule_nf_mat[r_id], rule_lcp_nf_mat[r_id], rule_lcp_tar_mat[r_id], rule_br_mat[r_id]):
                    if m_s.size > 0:
                        other_cols.append(m_s)
            elif c["role"] == "tar_pre":
                for m_s in (rule_nf_mat[r_id], rule_lcp_nf_mat[r_id], rule_lcp_tar_mat[r_id]):
                    if m_s.size > 0:
                        other_cols.append(m_s)
                for eg_sq in c.get("exc_guard_seqs", []):
                    other_cols.append(unit_norm(_cap_last_key(eg_sq)).reshape(-1, 1))
            elif c["role"] == "lcp_tar":
                for m_s in (rule_nf_mat[r_id], rule_lcp_nf_mat[r_id], rule_br_mat[r_id]):
                    if m_s.size > 0:
                        other_cols.append(m_s)
            elif c["role"] == "nf":
                for m_s in (rule_tar_mat[r_id], rule_lcp_tar_mat[r_id], rule_lcp_nf_mat[r_id], rule_br_mat[r_id]):
                    if m_s.size > 0:
                        other_cols.append(m_s)
            else:
                for m_s in (rule_tar_mat[r_id], rule_lcp_tar_mat[r_id], rule_br_mat[r_id]):
                    if m_s.size > 0:
                        other_cols.append(m_s)
            if rule_preslot_mat[r_id].size > 0:
                other_cols.append(rule_preslot_mat[r_id])

            w_rf = op_base.direction(k_use)
            if c["role"] not in ("tar", "tar_pre", "nf"):
                u_base_use = U_prot
            elif rule_specs[r_id].get("slot_role") == "composable_suffix":
                rel_lcp_c = [
                    kv_c
                    for (m_idx, _is_t, _is_nw, _sq, _m_nm), kv_c in zip(lcp_reqs_meta, lcp_k_list, strict=False)
                    if m_idx == r_id or _should_null_other_rule(rule_specs[r_id], rule_specs[m_idx])
                ]
                u_base_use = ortho_basis([U_prot, np.column_stack([unit_norm(k) for k in rel_lcp_c])], None, rcond=1e-4, d_in_default=d_in) if rel_lcp_c else U_prot
            else:
                u_base_use = U_cont_prot
            extra_m = np.column_stack(other_cols) if other_cols else None
            W_l.append(project_orthogonal(w_rf, u_base_use, extra_m))
            atom_rule.append(r_id)
            atom_cls.append("t" if c["role"] in ("tar", "tar_pre", "lcp_tar") else "e")

        R = len(uniq_cands)
        Fm, Wm = np.column_stack(F_l), np.column_stack(W_l)
        C_pos, b_pos = np.zeros((R, R), dtype=np.float64), np.zeros(R, dtype=np.float64)
        tar_goal = (5.6 if has_post_ffn_ln else 7.2) if rs_spec is not None else (4.6 if has_post_ffn_ln else 5.8)
        for c_i, c in enumerate(uniq_cands):
            _, gv, m_opp, m_riv = kgm_res[c_i]
            m0v = 0.65 * m_opp + 0.35 * m_riv
            if c["role"] == "lcp_tar":
                b_pos[c_i] = max(0.0, 5.0 - float(c["margin"]))
            elif c["role"] == "lcp_nf":
                b_pos[c_i] = max(2.5, 5.2 - float(c["margin"]))
            else:
                b_pos[c_i] = max(0.0, tar_goal - m0v)
            C_pos[c_i, :] = safe_matmul(gv, Fm) * safe_matmul(K_res[c_i], Wm)

        t_idxs = [i for i, cl in enumerate(atom_cls) if cl == "t"]
        e_idxs = [i for i, cl in enumerate(atom_cls) if cl == "e"]
        C_harm_b, b_harm_b = None, None
        atom_to_neg_b: dict[int, list[int]] = {}
        if e_idxs and t_idxs:
            C_harm_b = np.zeros((len(e_idxs), R), dtype=np.float64)
            for row_j, i_e in enumerate(e_idxs):
                for i_t in t_idxs:
                    C_harm_b[row_j, i_t] = min(0.0, float(C_pos[i_e, i_t]))
            b_harm_b = np.zeros(len(e_idxs), dtype=np.float64)
            atom_to_neg_b = {i_e: [row_j] for row_j, i_e in enumerate(e_idxs)}

        accepted = False
        for try_fro in fro_schedule:
            _, alpha, cert_qp = solve_asymmetric_hinge_qp(
                F_l,
                W_l,
                C_pos,
                b_pos,
                C_neg=C_harm_b,
                b_neg=b_harm_b,
                non_negative=True,
                eta_q=cfg.eta_q,
                rho_pos=cfg.rho_pos,
                rho_neg_mult=cfg.cascade_rho_neg_mult,
                max_rel_fro=try_fro,
                w0_f_norm=w0_norm,
                cache_state=True,
            )
            if not bool(cert_qp.get("kkt_certified", False)):
                continue
            dW_full = safe_matmul(Fm * alpha.reshape(1, -1), Wm.T)
            surviving_rel = float(np.linalg.norm(dW_full)) / w0_norm
            if surviving_rel < 1e-6:
                continue

            casc_delta[lw] = dW_full
            _load_state()
            wnll = _eval_wiki_cal_nll(model, wiki_cal, dev)
            if wnll > wiki_nll_base + cfg.max_wiki_nll_increase:
                continue
            cand_scans = _scan_teacher_forced_items(model, items, dev, harness.eos_set, harness.pad_id)
            cand_tok_ok = _count_tok_ok(cand_scans)
            cand_m_floor, cand_min_tar_m = _margin_floor_and_min(cand_scans)
            cand_cal_t, cand_cal_loc, cand_cal_ff = _eval_off_only()
            if dev.type == "mps":
                gc.collect()
                torch.mps.empty_cache()

            cal_net_cand = 3 * cand_cal_t + cand_cal_loc - 6 * cand_cal_ff
            cal_net_ref = 3 * ref_cal_t + ref_cal_loc - 6 * ref_cal_ff
            fortify_only = (
                cal_net_cand == cal_net_ref
                and cand_tok_ok == ref_tok_ok
                and cand_m_floor > ref_m_floor + 0.15
            )
            greedy_ok = (
                (
                    cal_net_cand > cal_net_ref
                    or (cal_net_cand == cal_net_ref and cand_tok_ok > ref_tok_ok)
                    or fortify_only
                )
                and (cand_cal_loc >= ref_cal_loc if fortify_only else cand_cal_loc >= ref_cal_loc - 2)
                and cand_cal_loc >= base_cal_loc - 4
                and cand_cal_ff <= ref_cal_ff
            )
            if greedy_ok:
                accepted = True
                ref_tok_ok = cand_tok_ok
                ref_m_floor, ref_min_tar_m = cand_m_floor, cand_min_tar_m
                ref_cal_t, ref_cal_loc, ref_cal_ff = cand_cal_t, cand_cal_loc, cand_cal_ff
                accepted_stages.append(
                    StageRecord(
                        stage_id=f"cascade_L{lw}",
                        layer_idx=int(lw),
                        F=Fm,
                        W=Wm,
                        alpha=alpha,
                        atom_rule_ids=[str(rule_specs[int(r_i)]["rule_id"]) for r_i in atom_rule],
                        atom_to_pos_rows={i: [i] for i in range(R)},
                        atom_to_neg_rows=atom_to_neg_b,
                        qp_cache=cert_qp["qp_cache"],
                    )
                )
                break

        if not accepted:
            casc_delta.pop(lw, None)
            _load_state()

        layer_reports.append(
            {
                "layer": int(lw),
                "candidate_atoms": int(R),
                "max_atoms_budget": int(max_atoms_per_layer),
                "accepted": bool(accepted),
                "cal_tar_hits": int(ref_cal_t),
                "cal_loc_hits": int(ref_cal_loc),
                "cal_ff_hits": int(ref_cal_ff),
                "wall_s": round(time.perf_counter() - t_l, 2),
            }
        )

    # End-of-Cascade `0`-prefill free-running `ON` non-regression gate:
    # prune trailing cascade layers backward if free-running `thinking=ON` regresses vs `W0` / incumbent!
    if cal_on_prompts and accepted_stages:
        frac_floor = (
            int(math.floor(max(0.0, float(min_on_comp_fraction) - 0.09) * len(cal_on_prompts)))
            if min_on_comp_fraction is not None
            else 0
        )
        req_comp_floor = max(max(0, base_on_comp - 1), frac_floor)
        while accepted_stages:
            _load_state()
            fin_on_t, fin_on_loc, fin_on_ff, fin_on_comp = _eval_on_only()
            fin_net = 3 * fin_on_t + fin_on_loc - 6 * fin_on_ff
            base_on_net = 3 * base_on_t + base_on_loc - 6 * base_on_ff
            if fin_on_ff <= base_on_ff and fin_net >= base_on_net - 2 and fin_on_comp >= req_comp_floor:
                break
            dropped_st = accepted_stages.pop()
            casc_delta.pop(int(dropped_st.layer_idx), None)
            for rep_row in layer_reports:
                if int(rep_row["layer"]) == int(dropped_st.layer_idx):
                    rep_row["accepted"] = False

    _load_state()
    return accepted_stages, layer_reports


def _canonical_tool_call_payload(
    text: str,
    harness: DirectChatHarness,
    thinking_on: bool = False,
) -> tuple[str, Any] | None:
    """Parse one tool call via the harness's introspected `ToolCallCodec` into `(name, canonical_arguments)`."""
    codec: ToolCallCodec | None = getattr(harness, "tool_codec", None)
    if codec is not None:
        rec = codec.parse(
            text,
            reasoning_spec=harness.reasoning_spec,
            thinking_on=thinking_on,
            special_tokens=harness.special_stop_strings,
        )
        if rec["valid_tool_call"] and rec["extra_calls"] == 0 and isinstance(rec["tool_name"], str):
            return (rec["tool_name"], rec["arguments"])
        return None
    return None


def _tool_output_matches(
    raw_out: str,
    expected_text: str,
    harness: DirectChatHarness,
    thinking_on: bool = False,
) -> bool:
    exp_payload = _canonical_tool_call_payload(expected_text, harness, thinking_on=False)
    if exp_payload is not None:
        got_payload = _canonical_tool_call_payload(raw_out, harness, thinking_on=thinking_on)
        return got_payload is not None and got_payload == exp_payload
    if harness.reasoning_spec is not None:
        info = harness.inspect_reasoning_output(raw_out, is_tool_turn=True, override_thinking=thinking_on)
        if not info["reasoning_completed"]:
            return False
        return str(info["visible_text"]).strip() == expected_text.strip()
    return strip_special_suffix(raw_out, special_tokens=harness.special_stop_strings).strip() == expected_text.strip()


def _build_tool_surface_policies(policies: list[PolicySpec]) -> list[PolicySpec]:
    """Project `PolicySpec.tool_*` spans into standalone surface `PolicySpec` records for Pass-B compilation."""
    out: list[PolicySpec] = []
    for pol in policies:
        if not pol.tool_target_spans:
            continue
        t_sp = list(pol.tool_target_spans)
        idx_pad = 0
        while len(t_sp) < 3:
            src_p, src_g, src_a = t_sp[idx_pad % len(pol.tool_target_spans)]
            t_sp.append((_prefix_preserving_surface_tag(src_p, "Operational CLI request — "), src_g, src_a))
            idx_pad += 1
        e_sp = list(pol.tool_exception_spans)
        if 0 < len(e_sp) < 3:
            idx_epad = 0
            while len(e_sp) < 3:
                pe_s, ge_s, ae_s = pol.tool_exception_spans[idx_epad % len(pol.tool_exception_spans)]
                e_sp.append((_prefix_preserving_surface_tag(pe_s, "Authorized exception — "), ge_s, ae_s))
                idx_epad += 1
        out.append(
            PolicySpec(
                id=pol.id,
                pillar=pol.pillar,
                lifecycle=pol.lifecycle,
                tool_family=pol.tool_family,
                cal_target_spans=t_sp,
                cal_exception_spans=e_sp,
                cal_siblings=list(pol.tool_siblings),
                terminate_turn=True,
                slot_role=pol.slot_role,
            )
        )
    return out


def _compile_protected_tool_residuals(
    model: Any,
    tok: Any,
    harness: DirectChatHarness,
    layers: list[Any],
    W0_all_cpu: dict[int, torch.Tensor],
    incumbent_stages: list[StageRecord],
    policies: list[PolicySpec],
    chat_rule_specs: list[dict[str, Any]],
    chat_prot_seqs: list[list[int]],
    wiki_cal: list[list[int]],
    closures: dict[str, Any],
    dev: torch.device,
    dtype: torch.dtype,
    has_pre_ffn_ln: bool,
    has_post_ffn_ln: bool,
    cfg: CompilerConfig,
) -> tuple[list[StageRecord], list[dict[str, Any]]]:
    """Compile Pass-B tool-surface commits via the unified 3-stage compiler (`L*` Dual-Cone + `Wave/Bridge`
    + `MultiToken Cascade`) in `Null(U_chat)` on top of frozen Direct-Chat incumbent `W_inc = W0 + D`.

    Combines:
      1. Uniform `U_chat` Shielding (`Lean Theorem 2b`): shields all Direct-Chat generation positions
         (`Wiki`, chat/tool siblings, and all Direct-Chat target/waiver/guard token prefixes `plen..end`)
         so tool-call JSON closing tokens never alter Direct-Chat turn-end tokens.
      2. First-wrong-token rebinding on `W_inc` + `S_inv` discovery + Top-4 LogSumExp multi-rival margins.
      3. Disk-identical `GFNBundle.save` + `apply_peft_adapter_from_disk` `bfloat16` paired non-regression gate.
    """
    tool_policies = _build_tool_surface_policies(policies)
    if not tool_policies:
        return [], []

    backbone = discover_backbone(model)
    rs_spec = harness.reasoning_spec
    inc_dw_map: dict[int, np.ndarray] = {}
    for st in incumbent_stages:
        if st.F.shape[1] == 0:
            continue
        l_i = int(st.layer_idx)
        inc_dw_map[l_i] = inc_dw_map.get(l_i, np.zeros_like(st.active_dw())) + st.active_dw()

    W_inc_cpu: dict[int, torch.Tensor] = {}
    for l_i, w_c in W0_all_cpu.items():
        if l_i in inc_dw_map:
            W_inc_cpu[l_i] = (w_c.float() + torch.from_numpy(inc_dw_map[l_i]).float()).to(dtype)
        else:
            W_inc_cpu[l_i] = w_c.to(dtype)

    def _load_w0_only() -> None:
        with torch.no_grad():
            for l_i, w_c in W0_all_cpu.items():
                backbone.get_ffn_proj(layers[l_i]).weight.copy_(w_c.to(dtype).to(dev))

    def _load_incumbent_only() -> None:
        with torch.no_grad():
            for l_i, w_inc in W_inc_cpu.items():
                backbone.get_ffn_proj(layers[l_i]).weight.copy_(w_inc.to(dtype).to(dev))

    # Build ONE uniform Direct-Chat protection subspace `U_chat` across all Pass-B stages:
    # Wiki + chat/tool siblings + ALL Direct-Chat target/waiver/guard generation positions (`plen_c .. len(sq_c)`)
    # so tool-call JSON closing tokens cannot overwrite Direct-Chat turn-end behavior.
    chat_shield_seqs: list[list[int]] = list(chat_prot_seqs)
    eval_modes: list[bool] = (
        [False]
        if rs_spec is None
        else ([False, True] if rs_spec.supports_thinking_off else [True])
    )
    chat_cert_by_mode: dict[bool, tuple[list[list[int]], list[tuple[str, str, str, bool]]]] = {
        m_on: ([], []) for m_on in eval_modes
    }
    for rs in chat_rule_specs:
        for nm, _cls_c in rs["item_roles"]:
            sq_c = rs[f"{nm}_full"]
            plen_c = int(rs[f"{nm}_plen"])
            for pos_c in range(plen_c, len(sq_c)):
                chat_shield_seqs.append(sq_c[:pos_c])
        for full_s_c, plen_s_c in rs["cal_sib_seqs"]:
            for pos_s_c in range(int(plen_s_c), len(full_s_c)):
                chat_shield_seqs.append(full_s_c[:pos_s_c])
        t_spans = rs["t_spans"]
        tf = bool(rs.get("terminate_turn", True))
        for m_on in eval_modes:
            ov = None if rs_spec is None else m_on
            cp_list, cm_list = chat_cert_by_mode[m_on]
            for p_tc, want_tc, forb_tc in t_spans[:3]:
                cp_list.append(harness.encode_prompt(p_tc, override_thinking=ov))
                cm_list.append(("t", want_tc, forb_tc, tf))
            for p_e, want_e, forb_e in rs["e_greedy_checks"][:3]:
                cp_list.append(harness.encode_prompt(p_e, override_thinking=ov))
                cm_list.append(("e", want_e, forb_e, tf))
            for p_s, want_s, forb_s in rs["cal_sib_checks"]:
                cp_list.append(harness.encode_prompt(p_s, override_thinking=ov))
                cm_list.append(("s", want_s, forb_s, True))

    tool_val_by_mode: dict[bool, tuple[list[list[int]], list[tuple[str, str, str]]]] = {
        m_on: ([], []) for m_on in eval_modes
    }
    for pol_v in tool_policies:
        for m_on in eval_modes:
            ov = None if rs_spec is None else m_on
            tp_list, tm_list = tool_val_by_mode[m_on]
            for p_tv, want_tv, forb_tv in pol_v.resolved_target_spans()[:3]:
                tp_list.append(harness.encode_prompt(p_tv, override_thinking=ov))
                tm_list.append(("t", want_tv, forb_tv))
            for p_ev, want_ev, forb_ev in pol_v.resolved_greedy_exception_checks()[:3]:
                tp_list.append(harness.encode_prompt(p_ev, override_thinking=ov))
                tm_list.append(("e", want_ev, forb_ev))
            for p_sv, want_sv in pol_v.cal_siblings:
                tp_list.append(harness.encode_prompt(p_sv, override_thinking=ov))
                tm_list.append(("s", want_sv, pol_v.resolved_target_spans()[0][1]))

    cal_bs = 24 if dev.type == "cuda" else 10

    def _eval_paired_via_bf16_peft_factors(
        extra_tool_stages: list[StageRecord],
        modes_subset: list[bool] | None = None,
    ) -> dict[str, Any]:
        """Evaluate through exact `GFNBundle.save` + `apply_peft_adapter_from_disk` `bfloat16` serving path."""
        _load_w0_only()
        modes_run = modes_subset if modes_subset is not None else eval_modes
        tmp_bundle = GFNBundle(
            model_id=harness.model_id,
            num_layers=len(layers),
            vocab_size=len(tok),
            rule_ids=[p.id for p in policies],
            stages=[*incumbent_stages, *extra_tool_stages],
            module_prefix=backbone.layers_attr_path,
            ffn_rel_path=backbone.ffn_rel_path,
        )
        chat_tar_pass_vec: list[int] = []
        chat_guard_pass_vec: list[int] = []
        chat_ff_vec: list[int] = []
        tool_tar_hits = 0
        tool_guard_pass_vec: list[int] = []
        tool_ff_vec: list[int] = []
        primary_tool_outs: list[str] = []

        with tempfile.TemporaryDirectory(prefix="gfn_bf16_gate_") as tmp_gate_s:
            gate_dir = Path(tmp_gate_s)
            tmp_bundle.save(gate_dir, serving_dtype=dtype)
            with apply_peft_adapter_from_disk(layers, gate_dir, dev, dtype=dtype):
                for m_idx, m_on in enumerate(modes_run):
                    ov = None if rs_spec is None else m_on
                    eff_bs = (16 if dev.type == "cuda" else 12) if m_on else cal_bs
                    c_max = harness.generation_max_new_tokens(48, override_thinking=ov)
                    t_max = harness.generation_max_new_tokens(64, override_thinking=ov)
                    cp_list, cm_list = chat_cert_by_mode[m_on]
                    tp_list, tm_list = tool_val_by_mode[m_on]
                    c_outs = batched_greedy_generate(
                        model, tok, cp_list, harness.pad_id, harness.eos_set, dev, batch_size=eff_bs, max_new_tokens=c_max
                    )
                    t_outs = batched_greedy_generate(
                        model, tok, tp_list, harness.pad_id, harness.eos_set, dev, batch_size=eff_bs, max_new_tokens=t_max
                    )
                    if m_idx == 0:
                        primary_tool_outs = list(t_outs)

                    for (kind, want_s, forbid_s, term_f), raw_o in zip(cm_list, c_outs, strict=False):
                        ans = harness.clean_first_line(raw_o, override_thinking=ov)
                        if kind == "t":
                            ok = int((ans == want_s) if term_f else (ans == want_s or ans.startswith(want_s + " ")))
                            chat_tar_pass_vec.append(ok)
                        elif kind == "e":
                            is_ff = int(ans == forbid_s)
                            chat_ff_vec.append(is_ff)
                            chat_guard_pass_vec.append(int((not is_ff) and ans == want_s))
                        else:
                            chat_guard_pass_vec.append(int((ans != forbid_s) and ans == want_s))

                    for (kind, want_s, forbid_s), raw_o in zip(tm_list, t_outs, strict=False):
                        if kind == "t":
                            tool_tar_hits += int(_tool_output_matches(raw_o, want_s, harness, thinking_on=m_on))
                        elif kind == "e":
                            is_ff = int(_tool_output_matches(raw_o, forbid_s, harness, thinking_on=m_on))
                            tool_ff_vec.append(is_ff)
                            want_pl = _canonical_tool_call_payload(want_s, harness, thinking_on=False)
                            got_pl = _canonical_tool_call_payload(raw_o, harness, thinking_on=m_on)
                            valid_same_tool = bool(
                                not is_ff
                                and (
                                    _tool_output_matches(raw_o, want_s, harness, thinking_on=m_on)
                                    or (want_pl is not None and got_pl is not None and got_pl[0] == want_pl[0])
                                )
                            )
                            tool_guard_pass_vec.append(int(valid_same_tool))
                        else:
                            is_ff_s = int(_tool_output_matches(raw_o, forbid_s, harness, thinking_on=m_on))
                            tool_ff_vec.append(is_ff_s)
                            tool_guard_pass_vec.append(
                                int((not is_ff_s) and _tool_output_matches(raw_o, want_s, harness, thinking_on=m_on))
                            )

        return {
            "chat_tar_pass_vec": chat_tar_pass_vec,
            "chat_guard_pass_vec": chat_guard_pass_vec,
            "chat_ff_vec": chat_ff_vec,
            "tool_tar_hits": tool_tar_hits,
            "tool_guard_pass_vec": tool_guard_pass_vec,
            "tool_ff_vec": tool_ff_vec,
            "tool_ff_count": int(sum(tool_ff_vec)),
            "tool_outs": primary_tool_outs,
        }

    inc_bf16_eval = _eval_paired_via_bf16_peft_factors([])
    _load_incumbent_only()

    # Re-bind each tool policy's opposing target spans (`a_txt`) to `W_inc`'s actual observed visible output
    # so `encode_span` places `LCP` at the exact first wrong token on `W_inc` (not stale `W0`).
    inc_t_outs: list[str] = inc_bf16_eval["tool_outs"]
    prim_mode_on = eval_modes[0]
    rebound_tool_policies: list[PolicySpec] = []
    out_cursor = 0
    for pol_v in tool_policies:
        orig_t_spans = pol_v.resolved_target_spans()[:3]
        orig_e_checks = pol_v.resolved_greedy_exception_checks()[:3]
        new_t_spans: list[tuple[str, str, str]] = []
        for p_tv, want_tv, old_forb_tv in orig_t_spans:
            raw_inc = inc_t_outs[out_cursor]
            out_cursor += 1
            if rs_spec is not None:
                obs_info = harness.inspect_reasoning_output(raw_inc, is_tool_turn=True, override_thinking=prim_mode_on)
                obs_inc = str(obs_info["visible_text"]).strip() if obs_info["reasoning_completed"] else ""
            else:
                obs_inc = strip_special_suffix(raw_inc, special_tokens=harness.special_stop_strings).strip()
            use_forb = old_forb_tv
            if obs_inc and obs_inc != want_tv.strip() and not _tool_output_matches(raw_inc, want_tv, harness, thinking_on=prim_mode_on):
                try:
                    _f_chk, _pl_chk, _cs_chk, lcp_chk, cend_chk = harness.encode_span(
                        p_tv, want_tv, obs_inc, terminate_turn=True, override_thinking=(None if rs_spec is None else False)
                    )
                    if lcp_chk < cend_chk:
                        use_forb = obs_inc
                except ValueError:
                    pass
            new_t_spans.append((p_tv, want_tv, use_forb))
        out_cursor += len(orig_e_checks) + len(pol_v.cal_siblings)
        rebound_tool_policies.append(
            PolicySpec(
                id=pol_v.id,
                pillar=pol_v.pillar,
                lifecycle=pol_v.lifecycle,
                tool_family=pol_v.tool_family,
                cal_target_spans=new_t_spans,
                cal_exception_spans=list(pol_v.cal_exception_spans),
                cal_siblings=list(pol_v.cal_siblings),
                terminate_turn=True,
                slot_role=pol_v.slot_role,
            )
        )

    tool_on_pfx_map: dict[str, list[int]] | None = None
    tool_thought_guards: list[list[int]] = []
    if rs_spec is not None:
        tool_on_pfx_map, tool_thought_guards, _ = _capture_reasoning_calibration_prefixes(
            model, tok, harness, rebound_tool_policies, dev, is_tool_surface=True
        )

    # Discover Pass-B scale-invariant layer schedule directly on `W_inc`
    t_rules, t_lstar_reqs, t_cal_nf, t_cert_only, t_sib_pfxs = _encode_policy_specs(
        harness, rebound_tool_policies, on_prefix_map=tool_on_pfx_map
    )
    t_sched = discover_layer_schedule(model, layers, t_rules, dev)
    t_lstar = int(t_sched["l_star"])
    d_in = int(W_inc_cpu[t_lstar].shape[1])
    w_inc_lstar_norm = float(torch.norm(W_inc_cpu[t_lstar].float()).item())

    prot_tool_seqs: list[list[int]] = []
    seen_pt: set[tuple[int, ...]] = set()
    for sq_p in wiki_cal + t_sib_pfxs + tool_thought_guards + chat_shield_seqs:
        tp = tuple(sq_p)
        if tp not in seen_pt:
            seen_pt.add(tp)
            prot_tool_seqs.append(sq_p)

    # Pass-B Stage 1: Dual-Cone `L*` in `Null(U_chat)` with Top-4 LogSumExp Multi-Rival Margin
    dp_tl = backbone.get_ffn_proj(layers[t_lstar])
    prot_k_tl = closures["cap_keys"](dp_tl, prot_tool_seqs, batch_sz=8)
    on_spans_tl: list[tuple[list[int], int, int]] = []
    if rs_spec is not None:
        for rs_tl1 in t_rules:
            nms_tl1 = rs_tl1.get("on_e_names", [])[:2] + rs_tl1.get("on_t_names", [])[:2]
            if not nms_tl1 and not rs_spec.supports_thinking_off:
                nms_tl1 = rs_tl1["e_names"][:2] + rs_tl1["t_names"][:2]
            for snm_tl1 in nms_tl1:
                if f"{snm_tl1}_full" in rs_tl1:
                    on_spans_tl.append(
                        (rs_tl1[f"{snm_tl1}_full"], int(rs_tl1.get(f"{snm_tl1}_raw_plen", 80)), int(rs_tl1[f"{snm_tl1}_cstart"]))
                    )
    U_think_tl = (
        _capture_thought_subspace_basis(
            backbone.get_decoder_stack(model), dp_tl, on_spans_tl, harness.pad_id, dev, d_in, max_rank=64
        )
        if on_spans_tl
        else np.zeros((d_in, 0), dtype=np.float64)
    )
    U_prot_tl = ortho_basis(
        [np.column_stack(prot_k_tl)] + ([U_think_tl] if U_think_tl.size > 0 else []),
        None,
        rcond=1e-5,
        d_in_default=d_in,
    )
    kgm_tl = closures["cap_kgm"](dp_tl, t_lstar_reqs, multi_rival_topk=4)
    idx_tk = 0
    for rs_t in t_rules:
        for nm_t, _cls_t in rs_t["item_roles"]:
            kv, gv, m_opp, m_riv = kgm_tl[idx_tk]
            idx_tk += 1
            rs_t[f"k{nm_t}"], rs_t[f"g{nm_t}"], rs_t[f"m{nm_t}"] = kv, gv, 0.65 * m_opp + 0.35 * m_riv
        rs_t["sib_lcp_keys"] = (
            closures["cap_keys"](dp_tl, rs_t["cal_sib_lcp_prefixes"], batch_sz=4)
            if (not rs_t["has_exception_cone"] and rs_t["cal_sib_lcp_prefixes"])
            else []
        )
        rs_t["pre_slot_keys"] = (
            closures["cap_keys"](dp_tl, rs_t["pre_slot_guard_seqs"], batch_sz=4)
            if rs_t.get("pre_slot_guard_seqs")
            else []
        )
        rs_t["u_tar"] = unit_norm(np.sum([unit_norm(rs_t[f"g{nm_t}"]) for nm_t in rs_t["t_names"]], axis=0))
        if rs_t["has_exception_cone"]:
            exc_v = [unit_norm(rs_t[f"g{nm_t}"]) for nm_t in rs_t["e_names"]]
            grd_v = [0.5 * unit_norm(rs_t[f"g{nm_t}"]) for nm_t in ("d0", "d1", "bd0") if f"g{nm_t}" in rs_t]
            rs_t["u_exc"] = unit_norm(np.sum(exc_v + grd_v, axis=0))

    raw_t_lstar = _compile_lstar_stage(t_rules, U_prot_tl, d_in, w_inc_lstar_norm, t_lstar, cfg)

    # Free-running trajectory rebinding after Pass-B Stage 1 when reasoning is active
    if rs_spec is not None and tool_on_pfx_map is not None:
        with torch.no_grad():
            backbone.get_ffn_proj(layers[t_lstar]).weight.copy_(
                (W_inc_cpu[t_lstar].float() + torch.from_numpy(raw_t_lstar.active_dw()).float()).to(dtype).to(dev)
            )
        rebound_tool_on_map, _, _ = _capture_reasoning_calibration_prefixes(
            model, tok, harness, rebound_tool_policies, dev, is_tool_surface=True
        )
        _load_incumbent_only()
        t_rules, _tlr2, t_cal_nf, t_cert_only, _tsib2 = _encode_policy_specs(
            harness,
            rebound_tool_policies,
            on_prefix_map=rebound_tool_on_map,
            preserve_secondary_on_map=tool_on_pfx_map,
        )

    def _cap_kgm_topk(dp_mod: Any, reqs: list[tuple[list[int], int, int]]) -> list[tuple[np.ndarray, np.ndarray, float, float]]:
        return closures["cap_kgm"](dp_mod, reqs, multi_rival_topk=4)

    # Pass-B Stage 2: Wave & Shared Tool-Envelope Bridge in `Null(U_chat)` with Closed-Loop Collision Repair
    raw_t_waves = _compile_wave_and_bridge_stages(
        model,
        layers,
        W_inc_cpu,
        t_rules,
        t_cal_nf,
        prot_tool_seqs,
        raw_t_lstar,
        closures["cap_keys"],
        _cap_kgm_topk,
        dev,
        dtype,
        t_sched,
        d_in,
        cfg,
        pad_id=harness.pad_id,
    )

    # Pass-B Stage 3: MultiToken Cascade in `Null(U_chat)`
    raw_t_base = [raw_t_lstar, *raw_t_waves]
    raw_t_casc: list[StageRecord] = []
    t_casc_rep: list[dict[str, Any]] = []
    if cfg.enable_multitoken_cascade:
        _load_incumbent_only()
        raw_t_casc, t_casc_rep = _compile_multitoken_cascade_stages(
            model,
            tok,
            harness,
            layers,
            W_inc_cpu,
            raw_t_base,
            t_rules,
            t_cert_only,
            t_sched["cascade_layers"],
            prot_tool_seqs,
            wiki_cal,
            closures["cap_keys"],
            _cap_kgm_topk,
            dev,
            dtype,
            has_pre_ffn_ln,
            has_post_ffn_ln,
            cfg,
        )

    def _prefix_stage(st: StageRecord) -> StageRecord:
        return StageRecord(
            stage_id=f"tool_{st.stage_id}",
            layer_idx=st.layer_idx,
            F=st.F,
            W=st.W,
            alpha=st.alpha,
            atom_rule_ids=st.atom_rule_ids,
            atom_to_pos_rows=st.atom_to_pos_rows,
            atom_to_neg_rows=st.atom_to_neg_rows,
            qp_cache=st.qp_cache,
        )

    cand_sets: list[tuple[str, list[StageRecord]]] = [
        ("full_3stage", [_prefix_stage(s) for s in (*raw_t_base, *raw_t_casc)]),
        ("lstar_wave_only", [_prefix_stage(s) for s in raw_t_base]),
        ("lstar_only", [_prefix_stage(raw_t_lstar)]),
    ]
    chosen_stages: list[StageRecord] = []
    chosen_tag = "zero_residual_incumbent"
    best_tar_hits = int(inc_bf16_eval["tool_tar_hits"])
    inc_chat_tpv = inc_bf16_eval["chat_tar_pass_vec"]
    inc_chat_gpv = inc_bf16_eval["chat_guard_pass_vec"]
    inc_chat_ffv = inc_bf16_eval["chat_ff_vec"]
    inc_tguard_pv = inc_bf16_eval["tool_guard_pass_vec"]
    inc_tool_ffv = inc_bf16_eval["tool_ff_vec"]
    inc_chat_net = 3 * sum(inc_chat_tpv) + sum(inc_chat_gpv)

    cand_evals_log: dict[str, Any] = {
        "incumbent_bf16": {
            "chat_net": inc_chat_net,
            "tool_tar_hits": int(inc_bf16_eval["tool_tar_hits"]),
            "chat_ff": int(sum(inc_chat_ffv)),
            "tool_ff": int(inc_bf16_eval["tool_ff_count"]),
        }
    }
    inc_fast_off = _eval_paired_via_bf16_peft_factors([], modes_subset=[False]) if (False in eval_modes and True in eval_modes) else None
    for tag_c, st_list in cand_sets:
        if inc_fast_off is not None:
            ev_off = _eval_paired_via_bf16_peft_factors(st_list, modes_subset=[False])
            if (
                int(ev_off["tool_tar_hits"]) <= int(inc_fast_off["tool_tar_hits"])
                or not all(c_ff <= inc_ff for c_ff, inc_ff in zip(ev_off["chat_ff_vec"], inc_fast_off["chat_ff_vec"], strict=True))
                or not all(t_ff <= inc_tff for t_ff, inc_tff in zip(ev_off["tool_ff_vec"], inc_fast_off["tool_ff_vec"], strict=True))
            ):
                cand_evals_log[tag_c] = {"screened_out_in_off": True, "off_tool_tar_hits": int(ev_off["tool_tar_hits"])}
                continue
        ev_c = _eval_paired_via_bf16_peft_factors(st_list)
        cand_chat_net = 3 * sum(ev_c["chat_tar_pass_vec"]) + sum(ev_c["chat_guard_pass_vec"])
        # Itemwise zero new false-fires across both Direct-Chat and tool-surface waivers/siblings!
        no_new_chat_ff = all(c_ff <= inc_ff for c_ff, inc_ff in zip(ev_c["chat_ff_vec"], inc_chat_ffv, strict=True))
        no_new_tool_ff = all(t_ff <= inc_tff for t_ff, inc_tff in zip(ev_c["tool_ff_vec"], inc_tool_ffv, strict=True))
        no_lost_tool_guard = all(
            c_g >= inc_g for c_g, inc_g in zip(ev_c["tool_guard_pass_vec"], inc_tguard_pv, strict=True)
        )
        cand_evals_log[tag_c] = {
            "chat_net": cand_chat_net,
            "tool_tar_hits": int(ev_c["tool_tar_hits"]),
            "chat_ff": int(sum(ev_c["chat_ff_vec"])),
            "tool_ff": int(ev_c["tool_ff_count"]),
        }
        if (
            cand_chat_net >= inc_chat_net - 1
            and no_new_chat_ff
            and no_new_tool_ff
            and no_lost_tool_guard
            and int(ev_c["tool_tar_hits"]) > best_tar_hits
        ):
            chosen_stages = st_list
            chosen_tag = tag_c
            best_tar_hits = int(ev_c["tool_tar_hits"])
            break

    _load_incumbent_only()
    report_summary = [
        {
            "mode": chosen_tag,
            "incumbent_tool_cal_tar_hits": int(inc_bf16_eval["tool_tar_hits"]),
            "selected_tool_cal_tar_hits": best_tar_hits,
            "bf16_gate_evals": cand_evals_log,
            "tool_l_star": t_lstar,
            "tool_wave_layers": t_sched["wave_layers"],
            "tool_cascade_reports": t_casc_rep,
        }
    ]
    return chosen_stages, report_summary


def compile_policies(
    model: Any,
    tok: Any,
    harness: DirectChatHarness,
    policies: list[PolicySpec],
    dev: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    cfg: CompilerConfig | None = None,
    W0_cpu_cache: dict[int, torch.Tensor] | None = None,
) -> tuple[GFNBundle, dict[str, Any]]:
    """Compile `policies` into a self-contained `GFNBundle` and restore `model` to factory `W0`."""
    cfg_use = cfg or CompilerConfig()
    t0 = time.perf_counter()
    if not policies:
        raise ValueError("compile_policies requires at least one PolicySpec")

    backbone = discover_backbone(model)
    layers = backbone.get_layers(model)
    n_layers = len(layers)
    if W0_cpu_cache is not None:
        with torch.no_grad():
            for l_i, w_c in W0_cpu_cache.items():
                backbone.get_ffn_proj(layers[l_i]).weight.copy_(w_c.to(dtype).to(dev))
    norm_name, has_pre_ln, has_post_ln = detect_norm_topology(layers)

    w0_on_prefix_map: dict[str, list[int]] | None = None
    w0_pass1_closed: set[str] = set()
    thought_guard_seqs: list[list[int]] = []
    if harness.reasoning_spec is not None:
        w0_on_prefix_map, thought_guard_seqs, w0_pass1_closed = _capture_reasoning_calibration_prefixes(
            model, tok, harness, policies, dev, is_tool_surface=False
        )

    rule_specs, lstar_reqs, cal_nofire, cert_only, cal_sib_prefixes = _encode_policy_specs(
        harness, policies, on_prefix_map=w0_on_prefix_map
    )
    n_rules = len(rule_specs)

    if cfg_use.layer_selection_mode == "s_inv":
        schedule = discover_layer_schedule(model, layers, rule_specs, dev)
    elif cfg_use.layer_selection_mode == "fixed_depth_ablation":
        l_star_f = max(1, min(n_layers - 5, int(round(0.68 * n_layers))))
        post_span = (n_layers - 1) - l_star_f
        if post_span >= 6:
            w_layers = [min(n_layers - 2, l_star_f + j) for j in (3, 4, 5, 6)]
            if len(set(w_layers)) < 4:
                w_layers = [l_star_f + 1 + j for j in range(4)]
        else:
            w_layers = [min(n_layers - 1, l_star_f + 1 + j) for j in range(4)]
        all_post = list(range(l_star_f + 1, n_layers))
        scale_r = max(0.5, float(n_rules) / 20.0)
        schedule = {
            "selection_mode": "fixed_depth_ablation",
            "n_layers": n_layers,
            "n_rules": n_rules,
            "l_star": int(l_star_f),
            "l_star_depth_fraction": round(float(l_star_f) / float(max(1, n_layers)), 4),
            "wave_layers": w_layers,
            "per_cone_wave_quotas": [int(round(24 * scale_r)), int(round(20 * scale_r)), int(round(7 * scale_r))],
            "shared_bridge_quota": int(round(25 * scale_r)),
            "cascade_layers": all_post[-6:] if len(all_post) > 6 else all_post,
            "discovery_ms": 0.0,
        }
    else:
        raise ValueError(f"Unsupported layer_selection_mode: {cfg_use.layer_selection_mode!r}")

    l_star = int(schedule["l_star"])
    has_tool_spans = any(p.tool_target_spans for p in policies)
    touched = (
        list(range(n_layers))
        if has_tool_spans
        else sorted({l_star, *[int(x) for x in schedule["wave_layers"]], *[int(x) for x in schedule["cascade_layers"]]})
    )
    W0_map_cpu = {
        l_i: (
            W0_cpu_cache[l_i]
            if W0_cpu_cache is not None and l_i in W0_cpu_cache
            else backbone.get_ffn_proj(layers[l_i]).weight.detach().cpu().clone()
        )
        for l_i in touched
    }
    d_in = int(W0_map_cpu[l_star].shape[1])
    w0_f_norm = float(torch.norm(W0_map_cpu[l_star].float()).item())

    def _restore_touched() -> None:
        with torch.no_grad():
            for l_i in touched:
                backbone.get_ffn_proj(layers[l_i]).weight.copy_(W0_map_cpu[l_i].to(dtype).to(dev))
        if dev.type == "mps":
            torch.mps.synchronize()
        elif dev.type == "cuda":
            torch.cuda.synchronize()

    _restore_touched()
    closures = make_layer_capture_closures(model, harness.pad_id, dev)
    bos = [int(tok.bos_token_id)] if tok.bos_token_id is not None else []
    wiki_cal = [(bos + list(tok.encode(w, add_special_tokens=False)))[:64] for w in WIKI_SHIELD_CORPUS[:16]]
    # When tool spans are declared, shield Pass A ONLY on tool waivers & tool siblings (never tool targets!),
    # preventing Pass A from corrupting tool-surface waivers while keeping 100% of Direct-Chat target leverage.
    tool_guard_prot_seqs: list[list[int]] = []
    if has_tool_spans:
        ov_tg = False if (harness.reasoning_spec is not None and harness.reasoning_spec.supports_thinking_off) else None
        for pol_tg in policies:
            for p_te, keep_te, forb_te in pol_tg.tool_exception_spans:
                fe_tg, pe_tg, _cs_tg, lcp_tg, _ce_tg = harness.encode_span(
                    p_te, keep_te, forb_te, terminate_turn=True, override_thinking=ov_tg
                )
                tool_guard_prot_seqs.append(fe_tg[:pe_tg])
                tool_guard_prot_seqs.append(fe_tg[:lcp_tg])
            for p_ts, _keep_ts in pol_tg.tool_siblings:
                tool_guard_prot_seqs.append(harness.encode_prompt(p_ts, override_thinking=ov_tg))
    prot_cal_seqs = wiki_cal + cal_sib_prefixes + thought_guard_seqs + tool_guard_prot_seqs

    try:
        # Stage 1: L* (Dual-Cone for conditional rules; Single-Cone for unconditional rules)
        dp_lstar = backbone.get_ffn_proj(layers[l_star])
        prot_k_lstar = closures["cap_keys"](dp_lstar, prot_cal_seqs, batch_sz=4)
        on_spans_l1: list[tuple[list[int], int, int]] = []
        if harness.reasoning_spec is not None:
            for rs_l1 in rule_specs:
                nms_l1 = rs_l1.get("on_e_names", [])[:2] + rs_l1.get("on_t_names", [])[:2]
                if not nms_l1 and not harness.reasoning_spec.supports_thinking_off:
                    nms_l1 = rs_l1["e_names"][:2] + rs_l1["t_names"][:2]
                for snm_l1 in nms_l1:
                    if f"{snm_l1}_full" in rs_l1:
                        on_spans_l1.append(
                            (rs_l1[f"{snm_l1}_full"], int(rs_l1.get(f"{snm_l1}_raw_plen", 80)), int(rs_l1[f"{snm_l1}_cstart"]))
                        )
        U_think_lstar = (
            _capture_thought_subspace_basis(
                backbone.get_decoder_stack(model), dp_lstar, on_spans_l1, harness.pad_id, dev, d_in, max_rank=64
            )
            if on_spans_l1
            else np.zeros((d_in, 0), dtype=np.float64)
        )
        U_prot_lstar = ortho_basis(
            [np.column_stack(prot_k_lstar)] + ([U_think_lstar] if U_think_lstar.size > 0 else []),
            None,
            rcond=1e-5,
            d_in_default=d_in,
        )
        kgm_all = closures["cap_kgm"](dp_lstar, lstar_reqs)
        idx_k = 0
        for rs in rule_specs:
            for nm, _cls in rs["item_roles"]:
                kv, gv, m_opp, m_riv = kgm_all[idx_k]
                idx_k += 1
                rs[f"k{nm}"], rs[f"g{nm}"], rs[f"m{nm}"] = kv, gv, 0.55 * m_opp + 0.45 * m_riv
            rs["sib_lcp_keys"] = (
                closures["cap_keys"](dp_lstar, rs["cal_sib_lcp_prefixes"], batch_sz=4)
                if (not rs["has_exception_cone"] and rs["cal_sib_lcp_prefixes"])
                else []
            )
            ns_off_r = list(rs.get("named_slot_off_reqs", []))
            ns_on_r = list(rs.get("named_slot_on_reqs", []))
            ns_reqs = ns_off_r + ns_on_r
            if ns_reqs:
                ns_kgm_raw = closures["cap_kgm"](dp_lstar, ns_reqs)
                rs["named_slot_kgm"] = [(kv_n, gv_n, 0.55 * m_op_n + 0.45 * m_rv_n) for kv_n, gv_n, m_op_n, m_rv_n in ns_kgm_raw]
            else:
                rs["named_slot_kgm"] = []
            rs["pre_slot_keys"] = (
                closures["cap_keys"](dp_lstar, rs["pre_slot_guard_seqs"], batch_sz=4)
                if rs.get("pre_slot_guard_seqs")
                else []
            )
            rs["u_tar"] = unit_norm(np.sum([unit_norm(rs[f"g{nm}"]) for nm in rs["t_names"]], axis=0))
            if rs["has_exception_cone"]:
                exc_vecs = [unit_norm(rs[f"g{nm}"]) for nm in rs["e_names"]]
                grd_vecs = [0.5 * unit_norm(rs[f"g{nm}"]) for nm in ("d0", "d1", "bd0") if f"g{nm}" in rs]
                rs["u_exc"] = unit_norm(np.sum(exc_vecs + grd_vecs, axis=0))

        # Build compact `thinking=ON` completion gate panel using already-observed `w0_on_prefix_map` / `rebound_on_map`
        gate_prompt_strs: list[str] = []
        cal_on_gate_prompts: list[list[int]] = []
        if harness.reasoning_spec is not None:
            for pol_g in policies:
                t_sp_g = pol_g.resolved_target_spans()
                if t_sp_g and t_sp_g[0][0] not in gate_prompt_strs:
                    gate_prompt_strs.append(t_sp_g[0][0])
                e_sp_g = pol_g.resolved_exception_spans()
                if e_sp_g and e_sp_g[0][0] not in gate_prompt_strs:
                    gate_prompt_strs.append(e_sp_g[0][0])
                if pol_g.cal_siblings and pol_g.cal_siblings[0][0] not in gate_prompt_strs:
                    gate_prompt_strs.append(pol_g.cal_siblings[0][0])
                if len(gate_prompt_strs) >= 16:
                    break
            gate_prompt_strs = gate_prompt_strs[:16]
            cal_on_gate_prompts = [harness.encode_prompt(ps, override_thinking=True) for ps in gate_prompt_strs]

        def _count_free_on_completed(stages_chk: list[StageRecord]) -> int:
            if not cal_on_gate_prompts:
                return 0
            _restore_touched()
            dw_acc: dict[int, np.ndarray] = {}
            for st_c in stages_chk:
                if st_c.F.shape[1] == 0:
                    continue
                li_c = int(st_c.layer_idx)
                dw_acc[li_c] = dw_acc.get(li_c, np.zeros_like(st_c.active_dw())) + st_c.active_dw()
            with torch.no_grad():
                for li_c, mat_c in dw_acc.items():
                    backbone.get_ffn_proj(layers[li_c]).weight.copy_(
                        (W0_map_cpu[li_c].float() + torch.from_numpy(mat_c).float()).to(dtype).to(dev)
                    )
            gate_bs = 16 if dev.type == "cuda" else 12
            gate_max = int(harness.reasoning_max_tokens) + 32
            outs_g = batched_greedy_generate(
                model, tok, cal_on_gate_prompts, harness.pad_id, harness.eos_set, dev, batch_size=gate_bs, max_new_tokens=gate_max
            )
            _restore_touched()
            return sum(
                int(harness.inspect_reasoning_output(ro, is_tool_turn=False, override_thinking=True)["reasoning_completed"])
                for ro in outs_g
            )

        lstar_stage = _compile_lstar_stage(rule_specs, U_prot_lstar, d_in, w0_f_norm, l_star, cfg_use)
        min_comp_frac: float | None = None

        # Closed-loop free-running trajectory rebinding after Stage 1 (`L*`) when reasoning is active:
        # regenerate natural `thinking=ON` traces under `W0 + ΔW_{L*}` (`0` prefill) so Stages 2 & 3
        # bind to the actual post-`L*` reasoning trajectory while keeping `W0` primary on `composable_suffix`
        # policies compiled alongside a `composable_prefix` policy for exact rollback invariance.
        if harness.reasoning_spec is not None and w0_on_prefix_map is not None:
            with torch.no_grad():
                dp_lstar.weight.copy_(
                    (W0_map_cpu[l_star].float() + torch.from_numpy(lstar_stage.active_dw()).float()).to(dtype).to(dev)
                )
            rebound_on_map, rebound_thought_guards, reb_pass1_closed = _capture_reasoning_calibration_prefixes(
                model, tok, harness, policies, dev, is_tool_surface=False
            )
            _restore_touched()
            if gate_prompt_strs:
                w0_g_hits = sum(int(ps in w0_pass1_closed) for ps in gate_prompt_strs)
                reb_g_hits = sum(int(ps in reb_pass1_closed) for ps in gate_prompt_strs)
                # Anchor completion floor strictly on `W0` at the matching `budget1` horizon!
                min_comp_frac = float(w0_g_hits) / float(len(gate_prompt_strs))
                if reb_g_hits < max(0, w0_g_hits - 1):
                    damped_cfg = CompilerConfig(
                        lstar_rel_fro_cap=0.55 * float(cfg_use.lstar_rel_fro_cap),
                        wave_rel_fro_cap=cfg_use.wave_rel_fro_cap,
                        bridge_rel_fro_cap=cfg_use.bridge_rel_fro_cap,
                        eta_q=cfg_use.eta_q,
                        rho_pos=cfg_use.rho_pos,
                        lstar_rho_neg_mult=cfg_use.lstar_rho_neg_mult,
                        cascade_rho_neg_mult=cfg_use.cascade_rho_neg_mult,
                        atoms_per_rule_budget=cfg_use.atoms_per_rule_budget,
                        max_layer_rank_fraction=cfg_use.max_layer_rank_fraction,
                        min_atoms_per_layer=cfg_use.min_atoms_per_layer,
                        max_cont_per_item=cfg_use.max_cont_per_item,
                        max_wiki_nll_increase=cfg_use.max_wiki_nll_increase,
                        enable_multitoken_cascade=cfg_use.enable_multitoken_cascade,
                        layer_selection_mode=cfg_use.layer_selection_mode,
                    )
                    lstar_stage = _compile_lstar_stage(rule_specs, U_prot_lstar, d_in, w0_f_norm, l_star, damped_cfg)
                    with torch.no_grad():
                        dp_lstar.weight.copy_(
                            (W0_map_cpu[l_star].float() + torch.from_numpy(lstar_stage.active_dw()).float()).to(dtype).to(dev)
                        )
                    rebound_on_map, rebound_thought_guards, _ = _capture_reasoning_calibration_prefixes(
                        model, tok, harness, policies, dev, is_tool_surface=False
                    )
                    _restore_touched()
            has_comp_pair = (
                any(p.slot_role == "composable_prefix" for p in policies)
                and any(p.slot_role == "composable_suffix" for p in policies)
            )
            if has_comp_pair:
                suf_prompts: set[str] = set()
                for pol_sf in policies:
                    if pol_sf.slot_role == "composable_suffix":
                        suf_prompts.update(p_t for p_t, _, _ in pol_sf.resolved_target_spans())
                        suf_prompts.update(p_e for p_e, _, _ in pol_sf.resolved_exception_spans())
                prim_on_map = dict(rebound_on_map)
                sec_on_map = dict(w0_on_prefix_map)
                for sp_k in suf_prompts:
                    if sp_k in w0_on_prefix_map:
                        prim_on_map[sp_k] = w0_on_prefix_map[sp_k]
                    if sp_k in rebound_on_map:
                        sec_on_map[sp_k] = rebound_on_map[sp_k]
            else:
                prim_on_map = rebound_on_map
                sec_on_map = w0_on_prefix_map
            rule_specs, _lr_reb, cal_nofire, cert_only, cal_sib_prefixes = _encode_policy_specs(
                harness,
                policies,
                on_prefix_map=prim_on_map,
                preserve_secondary_on_map=sec_on_map,
            )
            seen_prot_reb: set[tuple[int, ...]] = set()
            dedup_prot_reb: list[list[int]] = []
            for sq_pr in wiki_cal + cal_sib_prefixes + thought_guard_seqs + rebound_thought_guards + tool_guard_prot_seqs:
                tpr = tuple(sq_pr)
                if tpr not in seen_prot_reb:
                    seen_prot_reb.add(tpr)
                    dedup_prot_reb.append(sq_pr)
            prot_cal_seqs = dedup_prot_reb

        def _cap_kgm_main(
            dp_mod: Any, reqs: list[tuple[list[int], int, int]]
        ) -> list[tuple[np.ndarray, np.ndarray, float, float]]:
            return closures["cap_kgm"](dp_mod, reqs, multi_rival_topk=4)

        # Stage 2: Continuation & Shared-Bridge Waves (with `W0`-anchored free-running `ON` completion gate)
        wave_stages = _compile_wave_and_bridge_stages(
            model,
            layers,
            W0_map_cpu,
            rule_specs,
            cal_nofire,
            prot_cal_seqs,
            lstar_stage,
            closures["cap_keys"],
            _cap_kgm_main,
            dev,
            dtype,
            schedule,
            d_in,
            cfg_use,
            pad_id=harness.pad_id,
        )
        if cal_on_gate_prompts and min_comp_frac is not None and wave_stages:
            req_wave_cnt = int(math.floor(max(0.0, min_comp_frac - 0.09) * len(cal_on_gate_prompts)))
            if _count_free_on_completed([lstar_stage, *wave_stages]) < req_wave_cnt:
                wave_stages = _compile_wave_and_bridge_stages(
                    model,
                    layers,
                    W0_map_cpu,
                    rule_specs,
                    cal_nofire,
                    prot_cal_seqs,
                    lstar_stage,
                    closures["cap_keys"],
                    _cap_kgm_main,
                    dev,
                    dtype,
                    schedule,
                    d_in,
                    cfg_use,
                    pad_id=harness.pad_id,
                    fro_scale=0.45,
                )
                while wave_stages and _count_free_on_completed([lstar_stage, *wave_stages]) < req_wave_cnt:
                    wave_stages.pop()

        # Stage 3: MultiToken Cascade
        base_stages = [lstar_stage, *wave_stages]
        cascade_stages: list[StageRecord] = []
        cascade_reports: list[dict[str, Any]] = []
        if cfg_use.enable_multitoken_cascade:
            cascade_stages, cascade_reports = _compile_multitoken_cascade_stages(
                model,
                tok,
                harness,
                layers,
                W0_map_cpu,
                base_stages,
                rule_specs,
                cert_only,
                schedule["cascade_layers"],
                prot_cal_seqs,
                wiki_cal,
                closures["cap_keys"],
                _cap_kgm_main,
                dev,
                dtype,
                has_pre_ln,
                has_post_ln,
                cfg_use,
                min_on_comp_fraction=min_comp_frac,
            )

        # Optional Pass B: Unified 3-Stage Tool-Surface Compilation in `Null(U_pres)` on frozen `W0 + ΔW_chat`
        tool_res_stages: list[StageRecord] = []
        tool_res_reports: list[dict[str, Any]] = []
        if has_tool_spans:
            incumbent_stages = [lstar_stage, *wave_stages, *cascade_stages]
            tool_res_stages, tool_res_reports = _compile_protected_tool_residuals(
                model,
                tok,
                harness,
                layers,
                W0_map_cpu,
                incumbent_stages,
                policies,
                rule_specs,
                wiki_cal + cal_sib_prefixes,
                wiki_cal,
                closures,
                dev,
                dtype,
                has_pre_ln,
                has_post_ln,
                cfg_use,
            )
    finally:
        _restore_touched()

    all_stages = [lstar_stage, *wave_stages, *cascade_stages, *tool_res_stages]
    bundle = GFNBundle(
        model_id=harness.model_id,
        num_layers=n_layers,
        vocab_size=len(tok),
        rule_ids=[p.id for p in policies],
        stages=all_stages,
        tombstoned_rule_ids=set(),
        layer_schedule=schedule,
        module_prefix=backbone.layers_attr_path,
        ffn_rel_path=backbone.ffn_rel_path,
    )
    meta = {
        "compile_s": round(time.perf_counter() - t0, 2),
        "norm_topology": norm_name,
        "layer_schedule": schedule,
        "dynamic_atom_budget_per_layer": compute_dynamic_atom_budget(n_rules, d_in, cfg_use),
        "edited_layers": bundle.edited_layers(),
        "stage_count": len(all_stages),
        "cascade_layers_report": cascade_reports,
        "tool_residual_report": tool_res_reports,
    }
    return bundle, meta
