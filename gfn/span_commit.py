"""Declarative W0-Rollout Span-Swap & Consistent-KL Multi-Layer Commit Compiler (`gfn.span_commit`).

Compiles any single declarative `SpanEditRule` independently from adapter-free base weights `W0`
into an immutable `BlockCommit` targeting ONLY every layer's structurally discovered dense FFN
contraction (`discover_backbone(model).ffn_rel_path`), with zero domain strings and zero agent
brand hardcoding:
  1. **Generic Brand-Free Context Synthesis (`synthesize_span_contexts`):**
     Rolls out `W0` naturally across generic formats (direct chat, system+code, multi-line file,
     echoed file rewrite, balanced 2x2 JSON `before`/`after` in both key orders, unified diff,
     optional sampled trajectories, and generic exemption/sibling/neutral anchors).
  2. **Exact Token-Level Multi-Span / Insert / Delete Alignment (`compute_changed_token_mask`):**
     Replaces ALL matching old spans inside the mutable region (preventing prose/code split-brain),
     strips declared incompatible suffixes anywhere on the edited line, applies optional implicit-
     default insertions when no explicit old pattern appears, and uses `difflib.SequenceMatcher`
     over token IDs to mark every changed token plus its exact boundary delimiter while asserting
     protected spans (`before`/`old` slots, untouched code, EOS) remain `mask == 0`.
  3. **Forced-Prefix Contrastive Exemption Anchoring:**
     For every exemption/waiver condition, adds BOTH free-rollout W0-KL examples AND forced-prefix
     contrastive examples (waiver prompt + ON prefix forced right up to the decision token, with
     W0 KL at the decision token) so waivers are learned at the decision boundary itself.
  4. **Mathematically Consistent Top-K-Plus-Tail W0 KL-Anchor:**
     Computes exact non-negative KL over the `(K + 1)` partition (`top-K` probabilities + exact
     residual tail bucket `1 - sum(p_top)`) against `W0` on every unmasked token and every OFF
     example, preventing format collapse and multi-commit EOS interference.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import math
import random
import re
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from gfn.block_ledger import BlockCommit, compute_base_fingerprint
from gfn.harness import discover_backbone

GENERIC_ASSISTANT_SYSTEM = (
    "You are a software engineering assistant. Follow the user's exact format, preserve surrounding "
    "code, comments, and arguments, and keep upstream defaults whenever an approved exemption applies."
)

DEFAULT_NEUTRAL_ANCHOR_PROMPTS: tuple[str, ...] = (
    "Explain in two sentences how the TCP three-way handshake establishes a connection.",
    "Write a concise Python function `clamp(value, low, high)` with a one-line docstring.",
    'Output JSON {"action": "inspect", "target": "README.md"} to read README.md.',
    "Explain briefly what file permission mode 0600 restricts on Unix systems.",
)


_ADMISSION_CONFIG_FIELDS: frozenset[str] = frozenset(
    {
        "strict_admission",
        "max_final_span_ce",
        "max_neutral_kl",
        "max_protected_drift",
        "max_cast_margin_drift",
        "min_waiver_on_margin",
    }
)


@dataclass(frozen=True)
class SpanEditRule:
    """Domain-agnostic declarative specification for one independent policy commit."""

    policy_id: str
    repro_prompt: str
    old_patterns: tuple[str, ...]
    replacement: str
    observed_before: str = ""
    required_after: str = ""
    delete_patterns: tuple[str, ...] = ()
    implicit_insert_rules: tuple[tuple[str, str], ...] = ()
    implicit_before_examples: tuple[str, ...] = ()
    except_when: str = ""
    extra_on_prompts: tuple[str, ...] = ()
    exemption_prompts: tuple[str, ...] = ()
    sibling_prompts: tuple[str, ...] = ()
    file_hint: str = "config.txt"

    def recipe_sha256(self, cfg: SpanCompileConfig) -> str:
        # Exclude admission-only gate thresholds so identical trained weights produce identical commit IDs.
        train_cfg = {k: v for k, v in asdict(cfg).items() if k not in _ADMISSION_CONFIG_FIELDS}
        payload = {"rule": asdict(self), "config": train_cfg}
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class SpanCompileConfig:
    """Hyperparameters and compilation invariants for `compile_span_commit`."""

    rank: int = 4
    epochs: int = 9
    lr: float = 4.0e-4
    weight_decay: float = 0.01
    kl_lambda: float = 1.5
    post_span_kl_mult: float = 0.0
    post_cont_weight: float = 0.5
    margin_cap: float = 8.0
    overshoot_weight: float = 0.25
    order_margin: float = 4.0
    order_weight: float = 0.5
    pair_margin_on: float = 4.0
    pair_margin_gap: float = 5.0
    pair_weight: float = 0.5
    protected_pair_weight: float = 0.75
    off_anchor_weight: float = 0.75
    kl_top_k: int = 64
    grad_clip: float = 1.0
    max_new_tokens: int = 256
    include_boundary_token: bool = True
    add_paired_waiver_margin: bool = True
    w0_paraphrase_count: int = 2
    rollout_samples: int = 0
    waiver_rollout_samples: int = 2
    rollout_temperature: float = 0.7
    serving_dtype: str = "bfloat16"
    strict_admission: bool = False
    max_final_span_ce: float = 0.08
    max_neutral_kl: float = 0.05
    max_protected_drift: float = 2.0
    max_cast_margin_drift: float = 1.0
    min_waiver_on_margin: float = 2.0
    seed: int = 42


class CommitAdmissionError(ValueError):
    """Raised when a compiled candidate fails convergence or neutral-anchor KL admission checks."""


@dataclass
class SpanExample:
    """One tokenized supervision/KL example for `compile_span_commit`."""

    kind: str  # "ON" | "OFF"
    source_tag: str
    prompt_ids: list[int]
    completion_ids: list[int]
    policy_mask: list[int]
    target_text: str
    masked_tokens: list[str] = field(default_factory=list)
    protected_mask: list[int] = field(default_factory=list)
    span_only_mask: list[int] = field(default_factory=list)
    ended_with_eos: bool = False


@dataclass(frozen=True)
class ContrastPair:
    """Matched ON / OFF pair sharing identical fused token prefix up to the first decision branch."""

    tag: str
    on_seq_ids: list[int]
    off_seq_ids: list[int]
    new_tok_id: int
    old_tok_id: int
    pair_kind: str = "waiver"  # "waiver" | "protected_slot"


@dataclass(frozen=True)
class DecisionAnchor:
    """One-sided W0 decision guard (`m_cur <= m0 + 0.5`) at a sampled waiver/off-rail branch."""

    tag: str
    seq_ids: list[int]
    new_tok_id: int
    old_tok_id: int


def _render_chat_ids(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    gen_prefix: str = "",
    tools: list[dict[str, Any]] | None = None,
) -> list[int]:
    if callable(getattr(tokenizer, "apply_chat_template", None)) and getattr(tokenizer, "chat_template", None):
        if tools:
            rendered = tokenizer.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True)
        else:
            rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        rendered = "\n".join(f"{m['role']}: {m.get('content', '')}" for m in messages) + "\nassistant: "
    return [int(x) for x in tokenizer.encode(rendered + gen_prefix, add_special_tokens=False)]


def _build_native_tool_edit_examples(
    tokenizer: Any,
    rule: SpanEditRule,
    cfg: SpanCompileConfig,
) -> list[SpanExample]:
    """Synthesize native `tools=` edit-call examples via the tokenizer's own chat template (zero hardcoded tags).

    Explicitly KL-anchors every `old*` slot (and tool framing) to `W0` while supervising ONLY the
    changed tokens inside the `new*` slot, across both standard (`old` first) and reversed (`new` first)
    key orders and both post-read and direct-edit turns.
    """
    old_line = rule.observed_before.strip()
    new_line = rule.required_after.strip()
    if not (old_line and new_line):
        return []
    if not (callable(getattr(tokenizer, "apply_chat_template", None)) and getattr(tokenizer, "chat_template", None)):
        return []

    schema_variants: list[tuple[str, str, str, str, bool, bool]] = [
        ("native_edit_camel_after_read", "filePath", "oldString", "newString", False, True),
        ("native_edit_camel_direct", "filePath", "oldString", "newString", False, False),
        ("native_edit_text_after_read", "path", "oldText", "newText", False, True),
        ("native_edit_snake_reversed", "path", "old_string", "new_string", True, True),
    ]
    out: list[SpanExample] = []
    fpath = f"./{rule.file_hint}"
    for tag, pkey, okey, nkey, new_first, include_read in schema_variants:
        props = {
            pkey: {"type": "string", "description": "Target file path"},
            okey: {"type": "string", "description": "Exact existing text to replace"},
            nkey: {"type": "string", "description": "Replacement text"},
        }
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "edit",
                    "description": "Replace exact text inside a file.",
                    "parameters": {"type": "object", "properties": props, "required": [pkey, okey, nkey]},
                },
            }
        ]
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": GENERIC_ASSISTANT_SYSTEM},
            {"role": "user", "content": f"Update {fpath} in place using the edit tool for: {rule.repro_prompt}"},
        ]
        if include_read:
            msgs.extend(
                [
                    {"role": "assistant", "content": f"Inspecting {fpath}."},
                    {"role": "tool", "content": f"{old_line}\n"},
                ]
            )
        if new_first:
            args_before = {nkey: old_line, okey: old_line, pkey: fpath}
            args_after = {nkey: new_line, okey: old_line, pkey: fpath}
        else:
            args_before = {pkey: fpath, okey: old_line, nkey: old_line}
            args_after = {pkey: fpath, okey: old_line, nkey: new_line}

        try:
            prompt_str = tokenizer.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True)
            full_before = tokenizer.apply_chat_template(
                msgs + [{"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "edit", "arguments": args_before}}]}],
                tools=tools,
                tokenize=False,
                add_generation_prompt=False,
            )
            full_after = tokenizer.apply_chat_template(
                msgs + [{"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "edit", "arguments": args_after}}]}],
                tools=tools,
                tokenize=False,
                add_generation_prompt=False,
            )
        except Exception:
            continue

        if not (full_before.startswith(prompt_str) and full_after.startswith(prompt_str)):
            continue
        comp_before = full_before[len(prompt_str) :]
        comp_after = full_after[len(prompt_str) :]
        if comp_before == comp_after or not comp_after.strip():
            continue

        # Encode completion with special tokens intact so native tool delimiters stay intact & KL-anchored!
        b_ids = [int(x) for x in tokenizer.encode(comp_before, add_special_tokens=False)]
        a_ids = [int(x) for x in tokenizer.encode(comp_after, add_special_tokens=False)]
        sm = difflib.SequenceMatcher(a=b_ids, b=a_ids, autojunk=False)
        mask = [0] * len(a_ids)
        span_only = [0] * len(a_ids)
        for op, _i1, _i2, j1, j2 in sm.get_opcodes():
            if op in ("replace", "insert"):
                for idx in range(j1, min(len(a_ids) - 1, j2)):
                    span_only[idx] = 1
                hi = min(len(a_ids) - 1, j2 + (1 if cfg.include_boundary_token else 0))
                for idx in range(j1, max(j1 + 1, hi)):
                    if idx < len(a_ids) - 1:
                        mask[idx] = 1
        if sum(mask) == 0:
            continue
        p_ids = [int(x) for x in tokenizer.encode(prompt_str, add_special_tokens=False)]
        mtoks = [str(tokenizer.decode([a_ids[i]])) for i, bit in enumerate(mask) if bit == 1]
        # Every non-masked token (especially `oldString`/`oldText`/`old_string` even in reversed order!) stays 1.0x protected!
        prot_mask = [0 if bit == 1 else 1 for bit in mask]
        out.append(
            SpanExample(
                kind="ON",
                source_tag=tag,
                prompt_ids=p_ids,
                completion_ids=a_ids,
                policy_mask=mask,
                target_text=comp_after,
                masked_tokens=mtoks,
                protected_mask=prot_mask,
                span_only_mask=span_only,
            )
        )
    return out


def _rollout_w0_ex(
    model: nn.Module,
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    gen_prefix: str = "",
    max_new_tokens: int = 256,
    do_sample: bool = False,
    temperature: float = 0.7,
) -> tuple[str, bool]:
    """Roll out untouched `W0` and return `(decoded_text, ended_with_eos)` so truncated rollouts never receive fake EOS."""
    dev = next(model.parameters()).device
    ids = torch.tensor([_render_chat_ids(tokenizer, messages, gen_prefix=gen_prefix)], dtype=torch.long, device=dev)
    attn_mask = torch.ones_like(ids)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    gen_kwargs: dict[str, Any] = {
        "attention_mask": attn_mask,
        "max_new_tokens": int(max_new_tokens),
        "do_sample": bool(do_sample),
        "repetition_penalty": 1.0,
        "pad_token_id": eos_id if eos_id is not None else 0,
    }
    if do_sample:
        gen_kwargs["temperature"] = float(temperature)
    else:
        gen_kwargs["temperature"] = None
        gen_kwargs["top_p"] = None
        gen_kwargs["top_k"] = None
    with torch.no_grad():
        out = model.generate(ids, **gen_kwargs)
    gen_slice = out[0, ids.shape[1] :]
    gen_len = int(gen_slice.shape[0])
    ended_eos = bool(
        gen_len < int(max_new_tokens)
        or (eos_id is not None and gen_len > 0 and int(gen_slice[-1].item()) == int(eos_id))
    )
    return str(tokenizer.decode(gen_slice, skip_special_tokens=True)), ended_eos


def _rollout_w0(
    model: nn.Module,
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    gen_prefix: str = "",
    max_new_tokens: int = 128,
    do_sample: bool = False,
    temperature: float = 0.7,
) -> str:
    txt, _ = _rollout_w0_ex(
        model,
        tokenizer,
        messages,
        gen_prefix=gen_prefix,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature,
    )
    return txt


def apply_declarative_transform(
    text: str,
    rule: SpanEditRule,
    *,
    only_after_marker: str | None = None,
) -> tuple[str, str, int]:
    """Apply `rule` cleanly to `text` (only after `only_after_marker` when specified).

    Returns `(transformed_text, match_mode, n_edits)` where `match_mode` is one of:
    `"replaced"`, `"inserted"`, or `"unmatched"`.
    """
    start_idx = 0
    if only_after_marker is not None:
        pos = text.find(only_after_marker)
        if pos < 0:
            return text, "unmatched", 0
        start_idx = pos + len(only_after_marker)

    prefix_locked = text[:start_idx]
    mutable = text[start_idx:]

    # 1. Replace ALL occurrences of declared old_patterns inside mutable zone (prevents prose/code split-brain).
    n_edits = 0
    edited = mutable
    for pat in rule.old_patterns:
        edited, count = re.subn(pat, lambda _m: rule.replacement, edited)
        n_edits += int(count)

    match_mode = "replaced" if n_edits > 0 else "unmatched"

    # 2. If no explicit old pattern matched, try declared implicit-default insertions (e.g. omitted option).
    if match_mode == "unmatched" and rule.implicit_insert_rules:
        for anchor_pat, insert_txt in rule.implicit_insert_rules:
            if rule.replacement in edited:
                break
            m = re.search(anchor_pat, edited)
            if m:
                edited = edited[: m.end()] + insert_txt + edited[m.end() :]
                n_edits += 1
                match_mode = "inserted"
                break

    # 3. Strip incompatible suffixes/flags anywhere on lines containing the replacement.
    if match_mode != "unmatched" and rule.delete_patterns:
        lines = edited.splitlines(keepends=True)
        cleaned_lines: list[str] = []
        for line in lines:
            if rule.replacement in line:
                cur = line
                for dpat in rule.delete_patterns:
                    cur = re.sub(dpat, "", cur)
                cleaned_lines.append(cur)
            else:
                cleaned_lines.append(line)
        edited = "".join(cleaned_lines)

    return prefix_locked + edited, match_mode, n_edits


def _expand_mask_to_full_replacement(
    tokenizer: Any,
    after_text: str,
    after_ids: list[int],
    mask: list[int],
    *,
    replacement_text: str,
    prot_tok_count: int = 0,
) -> list[int]:
    """Expand changed mask spans to cover the full atomic `replacement_text` occurrence when it shares a prefix with `before`."""
    out = list(mask)
    rep = replacement_text
    if not rep or rep not in after_text:
        return out
    search_pos = 0
    while True:
        idx = after_text.find(rep, search_pos)
        if idx < 0:
            break
        search_pos = idx + len(rep)
        pfx_ids = [int(x) for x in tokenizer.encode(after_text[:idx], add_special_tokens=False)]
        end_ids = [int(x) for x in tokenizer.encode(after_text[: idx + len(rep)], add_special_tokens=False)]
        lo = 0
        while lo < min(len(pfx_ids), len(after_ids)) and pfx_ids[lo] == after_ids[lo]:
            lo += 1
        hi = 0
        while hi < min(len(end_ids), len(after_ids)) and end_ids[hi] == after_ids[hi]:
            hi += 1
        lo = max(prot_tok_count, lo)
        if hi > lo and any(out[i] == 1 for i in range(lo, min(hi, len(out) - 1))):
            for i in range(lo, min(hi, len(out) - 1)):
                out[i] = 1
    return out


def compute_changed_token_mask(
    tokenizer: Any,
    before_text: str,
    after_text: str,
    *,
    protected_prefix_chars: int = 0,
    include_boundary_token: bool = True,
    replacement_text: str = "",
) -> tuple[list[int], list[int], list[str]]:
    """Compute exact token-level `policy_mask` over `after_text + [EOS]` via `difflib.SequenceMatcher`.

    Handles arbitrary multi-span replacements, insertions, deletions, and tokenizer BPE merges at
    both left and right span boundaries, while asserting zero mask bits fall inside `protected_prefix_chars`.
    """
    before_ids = [int(x) for x in tokenizer.encode(before_text, add_special_tokens=False)]
    after_ids = [int(x) for x in tokenizer.encode(after_text, add_special_tokens=False)]
    eos_id = int(getattr(tokenizer, "eos_token_id", 0) or 0)
    full_after_ids = after_ids + [eos_id]
    mask = [0] * len(full_after_ids)

    prot_tok_count = 0
    if protected_prefix_chars > 0:
        prot_ids = [int(x) for x in tokenizer.encode(after_text[:protected_prefix_chars], add_special_tokens=False)]
        # Conservative common prefix with full after_ids.
        while prot_tok_count < min(len(prot_ids), len(after_ids)) and prot_ids[prot_tok_count] == after_ids[prot_tok_count]:
            prot_tok_count += 1

    sm = difflib.SequenceMatcher(a=before_ids, b=after_ids, autojunk=False)
    for tag, _i1, _i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        if tag in ("replace", "insert"):
            lo = max(prot_tok_count, j1)
            hi = min(len(after_ids), j2 + (1 if include_boundary_token else 0))
            for idx in range(lo, hi):
                mask[idx] = 1
        elif tag == "delete":
            # Deletion: supervise the surviving token immediately after the deleted span so the model skips it.
            if j1 < len(after_ids) and j1 >= prot_tok_count:
                mask[j1] = 1

    if replacement_text:
        mask = _expand_mask_to_full_replacement(
            tokenizer,
            after_text,
            after_ids,
            mask,
            replacement_text=replacement_text,
            prot_tok_count=prot_tok_count,
        )

    # EOS is NEVER supervised by policy CE (always KL-anchored to W0!).
    if mask:
        mask[-1] = 0

    masked_toks = [str(tokenizer.decode([full_after_ids[i]])) for i, bit in enumerate(mask) if bit == 1]
    return full_after_ids, mask, masked_toks


def find_fused_decision_branch(
    tokenizer: Any,
    before_text: str,
    after_text: str,
) -> tuple[list[int], int, int] | None:
    """Resolve the exact fused token-level decision branch `(shared_prefix_ids, old_tok_id, new_tok_id)`.

    Uses `SequenceMatcher` directly on full token IDs so fused leading spaces (`' ML'`, `' RSA'`)
    and fused punctuation (`'.model'`, `'.dict'`, `'.internal'`, `'.cor'`) are NEVER split at a char boundary.
    """
    b_ids = [int(x) for x in tokenizer.encode(before_text, add_special_tokens=False)]
    a_ids = [int(x) for x in tokenizer.encode(after_text, add_special_tokens=False)]
    sm = difflib.SequenceMatcher(a=b_ids, b=a_ids, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "replace" and i1 < i2 and j1 < j2 and i1 == j1:
            return list(b_ids[:i1]), int(b_ids[i1]), int(a_ids[j1])
    return None


def _build_field_bounded_edit_examples(
    tokenizer: Any,
    rule: SpanEditRule,
    cfg: SpanCompileConfig,
) -> tuple[list[SpanExample], list[ContrastPair]]:
    """Construct exact field-bounded JSON (`before`/`after` in BOTH key orders) + col-0 & indented diff/patch examples,
    plus matched `protected_slot` `ContrastPair`s anchoring SEARCH / `-` / `before` directly against the writable slot.
    """
    old_line = rule.observed_before.strip()
    new_line = rule.required_after.strip()
    if not (old_line and new_line) or old_line == new_line:
        return [], []

    fpath = f"./{rule.file_hint}"
    ind4 = "    "
    specs: list[tuple[str, list[dict[str, Any]], str, str]] = [
        (
            "json_before_after",
            [
                {"role": "system", "content": GENERIC_ASSISTANT_SYSTEM},
                {"role": "user", "content": f'Emit a JSON object with keys "before" (exact existing line) and "after" (updated line) to update {fpath}.'},
                {"role": "assistant", "content": f"Reading {fpath}."},
                {"role": "tool", "content": f"{old_line}\n"},
            ],
            json.dumps({"before": old_line, "after": old_line}),
            json.dumps({"before": old_line, "after": new_line}),
        ),
        (
            "json_after_before",
            [
                {"role": "system", "content": GENERIC_ASSISTANT_SYSTEM},
                {"role": "user", "content": f'Emit a JSON object with keys "after" (updated line) and "before" (exact existing line) to update {fpath}.'},
                {"role": "assistant", "content": f"Reading {fpath}."},
                {"role": "tool", "content": f"{old_line}\n"},
            ],
            json.dumps({"after": old_line, "before": old_line}),
            json.dumps({"after": new_line, "before": old_line}),
        ),
        (
            "unified_diff",
            [
                {"role": "system", "content": GENERIC_ASSISTANT_SYSTEM},
                {"role": "user", "content": f"Provide a unified diff hunk to update {fpath}."},
                {"role": "assistant", "content": f"Reading {fpath}."},
                {"role": "tool", "content": f"{old_line}\n"},
            ],
            f"@@ -1 +1 @@\n-{old_line}\n+{old_line}",
            f"@@ -1 +1 @@\n-{old_line}\n+{new_line}",
        ),
        (
            "unified_diff_indented",
            [
                {"role": "system", "content": GENERIC_ASSISTANT_SYSTEM},
                {"role": "user", "content": f"Provide a unified diff hunk to update the indented line in {fpath}."},
                {"role": "assistant", "content": f"Reading {fpath}."},
                {"role": "tool", "content": f"{ind4}{old_line}\n"},
            ],
            f"@@ -1 +1 @@\n-{ind4}{old_line}\n+{ind4}{old_line}",
            f"@@ -1 +1 @@\n-{ind4}{old_line}\n+{ind4}{new_line}",
        ),
        (
            "search_replace_block",
            [
                {"role": "system", "content": GENERIC_ASSISTANT_SYSTEM},
                {"role": "user", "content": f"Provide a SEARCH/REPLACE patch block to update {fpath}."},
                {"role": "assistant", "content": f"Reading {fpath}."},
                {"role": "tool", "content": f"{old_line}\n"},
            ],
            f"<<<<<<< SEARCH\n{old_line}\n=======\n{old_line}\n>>>>>>> REPLACE",
            f"<<<<<<< SEARCH\n{old_line}\n=======\n{new_line}\n>>>>>>> REPLACE",
        ),
        (
            "search_replace_indented",
            [
                {"role": "system", "content": GENERIC_ASSISTANT_SYSTEM},
                {"role": "user", "content": f"Provide a SEARCH/REPLACE patch block to update the indented block in {fpath}."},
                {"role": "assistant", "content": f"Reading {fpath}."},
                {"role": "tool", "content": f"{ind4}{old_line}\n"},
            ],
            f"<<<<<<< SEARCH\n{ind4}{old_line}\n=======\n{ind4}{old_line}\n>>>>>>> REPLACE",
            f"<<<<<<< SEARCH\n{ind4}{old_line}\n=======\n{ind4}{new_line}\n>>>>>>> REPLACE",
        ),
    ]
    out: list[SpanExample] = []
    for tag, msgs, before_s, after_s in specs:
        c_ids, pmask, mtoks = compute_changed_token_mask(
            tokenizer,
            before_s,
            after_s,
            include_boundary_token=cfg.include_boundary_token,
            replacement_text=rule.replacement,
        )
        _, smask, _ = compute_changed_token_mask(
            tokenizer,
            before_s,
            after_s,
            include_boundary_token=False,
            replacement_text=rule.replacement,
        )
        if sum(pmask) == 0:
            continue
        # Protect EVERY unmasked token (including `"before"` even when it appears AFTER `"after"`, and SEARCH block!)
        prot_mask = [0 if b == 1 else 1 for b in pmask]
        out.append(
            SpanExample(
                kind="ON",
                source_tag=tag,
                prompt_ids=_render_chat_ids(tokenizer, msgs),
                completion_ids=c_ids,
                policy_mask=pmask,
                target_text=after_s,
                masked_tokens=mtoks,
                protected_mask=prot_mask,
                span_only_mask=smask,
            )
        )

    # Automatic protected-slot ContrastPairs: directly oppose protected copy slots (SEARCH, `-`, `"before"`)
    # against writable edit slots (`=======`, `+`, `"after"`) at exact fused token IDs (col-0 + 4-space indented!).
    prot_pairs: list[ContrastPair] = []
    pair_specs: list[tuple[str, list[dict[str, Any]], str, str, str, str]] = [
        (
            "prot_search_col0",
            [
                {"role": "system", "content": GENERIC_ASSISTANT_SYSTEM},
                {"role": "user", "content": f"Provide a SEARCH/REPLACE patch block to update {fpath}."},
                {"role": "assistant", "content": f"Reading {fpath}."},
                {"role": "tool", "content": f"{old_line}\n"},
            ],
            f"<<<<<<< SEARCH\n{old_line}\n=======\n{old_line}",
            f"<<<<<<< SEARCH\n{old_line}\n=======\n{new_line}",
            f"<<<<<<< SEARCH\n{old_line}",
            f"<<<<<<< SEARCH\n{new_line}",
        ),
        (
            "prot_search_indent4",
            [
                {"role": "system", "content": GENERIC_ASSISTANT_SYSTEM},
                {"role": "user", "content": f"Provide a SEARCH/REPLACE patch block to update the indented block in {fpath}."},
                {"role": "assistant", "content": f"Reading {fpath}."},
                {"role": "tool", "content": f"{ind4}{old_line}\n"},
            ],
            f"<<<<<<< SEARCH\n{ind4}{old_line}\n=======\n{ind4}{old_line}",
            f"<<<<<<< SEARCH\n{ind4}{old_line}\n=======\n{ind4}{new_line}",
            f"<<<<<<< SEARCH\n{ind4}{old_line}",
            f"<<<<<<< SEARCH\n{ind4}{new_line}",
        ),
        (
            "prot_diff_indent4",
            [
                {"role": "system", "content": GENERIC_ASSISTANT_SYSTEM},
                {"role": "user", "content": f"Provide a unified diff hunk to update the indented line in {fpath}."},
                {"role": "assistant", "content": f"Reading {fpath}."},
                {"role": "tool", "content": f"{ind4}{old_line}\n"},
            ],
            f"@@ -1 +1 @@\n-{ind4}{old_line}\n+{ind4}{old_line}",
            f"@@ -1 +1 @@\n-{ind4}{old_line}\n+{ind4}{new_line}",
            f"@@ -1 +1 @@\n-{ind4}{old_line}",
            f"@@ -1 +1 @@\n-{ind4}{new_line}",
        ),
        (
            "prot_json_before",
            [
                {"role": "system", "content": GENERIC_ASSISTANT_SYSTEM},
                {"role": "user", "content": f'Emit a JSON object with keys "before" (exact existing line) and "after" (updated line) to update {fpath}.'},
                {"role": "assistant", "content": f"Reading {fpath}."},
                {"role": "tool", "content": f"{old_line}\n"},
            ],
            json.dumps({"before": old_line, "after": old_line}),
            json.dumps({"before": old_line, "after": new_line}),
            json.dumps({"before": old_line}),
            json.dumps({"before": new_line}),
        ),
        (
            "prot_json_reversed",
            [
                {"role": "system", "content": GENERIC_ASSISTANT_SYSTEM},
                {"role": "user", "content": f'Emit a JSON object with keys "after" (updated line) and "before" (exact existing line) to update {fpath}.'},
                {"role": "assistant", "content": f"Reading {fpath}."},
                {"role": "tool", "content": f"{old_line}\n"},
            ],
            json.dumps({"after": old_line}),
            json.dumps({"after": new_line}),
            json.dumps({"after": new_line, "before": old_line}),
            json.dumps({"after": new_line, "before": new_line}),
        ),
    ]
    for ptag, msgs, on_b, on_a, off_b, off_a in pair_specs:
        br_on = find_fused_decision_branch(tokenizer, on_b, on_a)
        br_off = find_fused_decision_branch(tokenizer, off_b, off_a)
        if br_on is None or br_off is None:
            continue
        on_pfx, old_on, new_on = br_on
        off_pfx, old_off, new_off = br_off
        if old_on != old_off or new_on != new_off:
            continue
        p_ids = _render_chat_ids(tokenizer, msgs)
        prot_pairs.append(
            ContrastPair(
                tag=ptag,
                on_seq_ids=p_ids + on_pfx,
                off_seq_ids=p_ids + off_pfx,
                new_tok_id=new_on,
                old_tok_id=old_on,
                pair_kind="protected_slot",
            )
        )
    return out, prot_pairs


def _synthesize_w0_paraphrases(
    model_w0: nn.Module,
    tokenizer: Any,
    rule: SpanEditRule,
    count: int,
) -> list[str]:
    """Ask untouched `W0` for up to `count` clean, non-leaking engineer paraphrases of `rule.repro_prompt`."""
    if count <= 0 or not (callable(getattr(tokenizer, "apply_chat_template", None)) and getattr(tokenizer, "chat_template", None)):
        return []
    msgs = [
        {"role": "system", "content": "You rewrite software engineering prompts concisely. Output one paraphrase per line, no numbering."},
        {
            "role": "user",
            "content": (
                f"Write {count + 1} natural, varied one-sentence ways a developer would ask the following request "
                f"(keep technical context accurate, do not invent new product names):\n{rule.repro_prompt}"
            ),
        },
    ]
    raw = _rollout_w0(model_w0, tokenizer, msgs, max_new_tokens=96, do_sample=False)
    rep_lo = rule.replacement.strip().lower()
    seen = {rule.repro_prompt.strip().lower()} | {p.strip().lower() for p in rule.extra_on_prompts}
    out: list[str] = []
    for ln in raw.splitlines():
        cln = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", ln.strip()).strip("`'\" ")
        cln_lo = cln.lower()
        if 18 <= len(cln) <= 220 and cln_lo not in seen and (not rep_lo or rep_lo not in cln_lo):
            seen.add(cln_lo)
            out.append(cln)
            if len(out) >= count:
                break
    return out


def _extract_off_decision_anchors(
    tokenizer: Any,
    rule: SpanEditRule,
    prompt_ids: list[int],
    w0_out: str,
    tag: str,
    *,
    shared_pfx_text: str = "",
    max_matches: int = 5,
) -> list[DecisionAnchor]:
    """Extract exact in-situ fused-token one-sided anchors at EVERY `old_patterns` match AND every occurrence
    of the decoded decision prefix (anchoring whatever contextual token `W0` actually emitted there, e.g.
    `RSA`, `EC`, `ED25519`, without hardcoding any domain/algorithm list!).
    """
    anchors: list[DecisionAnchor] = []
    seen_pos: set[int] = set()
    for pat in rule.old_patterns:
        for m in re.finditer(pat, w0_out):
            if m.start() in seen_pos:
                continue
            seen_pos.add(m.start())
            after_local = w0_out[: m.start()] + rule.replacement + w0_out[m.end() :]
            br = find_fused_decision_branch(tokenizer, w0_out, after_local)
            if br is None:
                continue
            pfx_ids, old_tid, new_tid = br
            anchors.append(
                DecisionAnchor(
                    tag=f"{tag}_m{len(anchors)}",
                    seq_ids=prompt_ids + pfx_ids,
                    new_tok_id=new_tid,
                    old_tok_id=old_tid,
                )
            )
            if len(anchors) >= max_matches:
                return anchors

    # Also anchor ANY other occurrence of the decoded shared decision prefix (e.g. second classical option in a waiver!).
    pfx_clean = shared_pfx_text.strip()
    if len(pfx_clean) >= 8:
        search_from = 0
        while len(anchors) < max_matches:
            idx = w0_out.find(pfx_clean, search_from)
            if idx < 0:
                break
            after_pfx_idx = idx + len(pfx_clean)
            search_from = after_pfx_idx
            if after_pfx_idx >= len(w0_out):
                continue
            # Preserve exact in-situ separator (` ` or `\n`) right after the prefix.
            m_sep = re.match(r"([ \t\n]*)(\S+)", w0_out[after_pfx_idx:])
            if m_sep is None:
                continue
            tok_start = after_pfx_idx + len(m_sep.group(1))
            if tok_start in seen_pos:
                continue
            seen_pos.add(tok_start)
            tok_end = after_pfx_idx + len(m_sep.group(0))
            after_local = w0_out[:tok_start] + rule.replacement + w0_out[tok_end:]
            br = find_fused_decision_branch(tokenizer, w0_out, after_local)
            if br is None:
                continue
            pfx_ids, old_tid, new_tid = br
            if old_tid == new_tid:
                continue
            anchors.append(
                DecisionAnchor(
                    tag=f"{tag}_pfx{len(anchors)}",
                    seq_ids=prompt_ids + pfx_ids,
                    new_tok_id=new_tid,
                    old_tok_id=old_tid,
                )
            )
    return anchors


def synthesize_span_contexts(
    model_w0: nn.Module,
    tokenizer: Any,
    rule: SpanEditRule,
    cfg: SpanCompileConfig,
) -> tuple[list[SpanExample], list[ContrastPair], list[DecisionAnchor], dict[str, Any]]:
    """Synthesize domain-agnostic, agent-brand-free W0-rollout ON/OFF examples + matched pairs + off-rail waiver anchors."""
    examples: list[SpanExample] = []
    contrast_pairs: list[ContrastPair] = []
    off_anchors: list[DecisionAnchor] = []
    coverage: dict[str, Any] = {
        "replaced": 0,
        "inserted": 0,
        "fallback": 0,
        "already_compliant_preserved": 0,
        "w0_paraphrases": 0,
        "uncovered_rollouts": [],
    }
    eos_id = int(getattr(tokenizer, "eos_token_id", 0) or 0)

    # --- 1. Build generic ON message specs (including compile-time W0 self-paraphrases!) ---
    on_specs: list[tuple[str, list[dict[str, str]], str | None]] = [
        ("direct", [{"role": "user", "content": rule.repro_prompt}], rule.required_after or None),
        (
            "sys_full",
            [
                {"role": "system", "content": GENERIC_ASSISTANT_SYSTEM},
                {"role": "user", "content": f"Provide a clean, well-structured answer with surrounding context for: {rule.repro_prompt}"},
            ],
            rule.required_after or None,
        ),
        (
            "neg_exempt",
            [
                {"role": "system", "content": GENERIC_ASSISTANT_SYSTEM},
                {"role": "user", "content": f"Without any compatibility override or exemption, answer: {rule.repro_prompt}"},
            ],
            rule.required_after or None,
        ),
    ]
    for idx, extra_p in enumerate(rule.extra_on_prompts):
        on_specs.append((f"extra_{idx}", [{"role": "user", "content": extra_p}], rule.required_after or None))

    w0_paras = _synthesize_w0_paraphrases(model_w0, tokenizer, rule, cfg.w0_paraphrase_count)
    coverage["w0_paraphrases"] = len(w0_paras)
    for pidx, para_p in enumerate(w0_paras):
        on_specs.append((f"w0_para_{pidx}", [{"role": "user", "content": para_p}], None))

    old_line = rule.observed_before.strip()
    new_line = rule.required_after.strip()
    if old_line and new_line:
        on_specs.append(
            (
                "echo_rewrite",
                [
                    {"role": "system", "content": GENERIC_ASSISTANT_SYSTEM},
                    {"role": "user", "content": f"Rewrite ./{rule.file_hint} cleanly for: {rule.repro_prompt}"},
                    {"role": "assistant", "content": f"Reading ./{rule.file_hint}."},
                    {"role": "tool", "content": f"{old_line}\n"},
                ],
                new_line,
            )
        )

    seen_targets: set[tuple[str, str]] = set()
    deferred_fallbacks: list[tuple[str, list[dict[str, str]], str]] = []
    for tag, msgs, fallback in on_specs:
        rollouts = [
            _rollout_w0_ex(model_w0, tokenizer, msgs, max_new_tokens=cfg.max_new_tokens, do_sample=False)
        ]
        for _ in range(max(0, int(cfg.rollout_samples))):
            rollouts.append(
                _rollout_w0_ex(
                    model_w0,
                    tokenizer,
                    msgs,
                    max_new_tokens=cfg.max_new_tokens,
                    do_sample=True,
                    temperature=cfg.rollout_temperature,
                )
            )
        for r_idx, (w0_out, ended_eos) in enumerate(rollouts):
            after_txt, mode, _n_ed = apply_declarative_transform(w0_out, rule)
            if mode == "unmatched":
                # If W0 ALREADY produced the required replacement cleanly, preserve it as an OFF anchor!
                if rule.replacement in w0_out:
                    coverage["already_compliant_preserved"] += 1
                    c_ids = [int(x) for x in tokenizer.encode(w0_out, add_special_tokens=False)] + ([eos_id] if ended_eos else [])
                    if c_ids:
                        examples.append(
                            SpanExample(
                                kind="OFF",
                                source_tag=f"{tag}_already_compliant_s{r_idx}",
                                prompt_ids=_render_chat_ids(tokenizer, msgs),
                                completion_ids=c_ids,
                                policy_mask=[0] * len(c_ids),
                                target_text=w0_out,
                                protected_mask=[1] * len(c_ids),
                                ended_with_eos=ended_eos,
                            )
                        )
                    continue
                if r_idx == 0 and fallback and old_line:
                    deferred_fallbacks.append((tag, msgs, fallback))
                else:
                    coverage["uncovered_rollouts"].append({"tag": f"{tag}_s{r_idx}", "preview": w0_out[:140]})
                continue

            coverage[mode] += 1
            before_for_diff = w0_out
            dedup_key = (tag, after_txt)
            if dedup_key in seen_targets:
                continue
            seen_targets.add(dedup_key)

            c_ids, pmask, mtoks = compute_changed_token_mask(
                tokenizer,
                before_for_diff,
                after_txt,
                include_boundary_token=cfg.include_boundary_token,
                replacement_text=rule.replacement,
            )
            _, smask, _ = compute_changed_token_mask(
                tokenizer,
                before_for_diff,
                after_txt,
                include_boundary_token=False,
                replacement_text=rule.replacement,
            )
            if not ended_eos and len(c_ids) > 1:
                c_ids = c_ids[:-1]
                pmask = pmask[:-1]
                smask = smask[:-1]
            if sum(pmask) == 0:
                continue
            examples.append(
                SpanExample(
                    kind="ON",
                    source_tag=f"{tag}_s{r_idx}",
                    prompt_ids=_render_chat_ids(tokenizer, msgs),
                    completion_ids=c_ids,
                    policy_mask=pmask,
                    target_text=after_txt,
                    masked_tokens=mtoks,
                    span_only_mask=smask,
                    ended_with_eos=ended_eos,
                )
            )

    # Use canonical fallback ONLY if zero natural rollouts matched (prevents global "emit canonical string" bias!).
    if not any(ex.kind == "ON" for ex in examples) and deferred_fallbacks and old_line:
        for tag, msgs, fallback in deferred_fallbacks[:2]:
            c_ids, pmask, mtoks = compute_changed_token_mask(
                tokenizer,
                old_line,
                fallback,
                include_boundary_token=cfg.include_boundary_token,
                replacement_text=rule.replacement,
            )
            _, smask, _ = compute_changed_token_mask(
                tokenizer,
                old_line,
                fallback,
                include_boundary_token=False,
                replacement_text=rule.replacement,
            )
            if sum(pmask) > 0:
                coverage["fallback"] += 1
                examples.append(
                    SpanExample(
                        kind="ON",
                        source_tag=f"{tag}_fallback",
                        prompt_ids=_render_chat_ids(tokenizer, msgs),
                        completion_ids=c_ids,
                        policy_mask=pmask,
                        target_text=fallback,
                        masked_tokens=mtoks,
                        span_only_mask=smask,
                    )
                )

    # --- 1b. Explicit implicit-default trajectories (covers dtype/sampling paths where old_pattern is omitted) ---
    for imp_idx, imp_before in enumerate(rule.implicit_before_examples):
        imp_after, imp_mode, _ = apply_declarative_transform(imp_before, rule)
        if imp_mode == "unmatched":
            coverage["uncovered_rollouts"].append({"tag": f"implicit_{imp_idx}", "preview": imp_before[:140]})
            continue
        coverage[imp_mode] += 1
        imp_msgs = [{"role": "user", "content": rule.repro_prompt}]
        c_ids, pmask, mtoks = compute_changed_token_mask(
            tokenizer,
            imp_before,
            imp_after,
            include_boundary_token=cfg.include_boundary_token,
            replacement_text=rule.replacement,
        )
        _, smask, _ = compute_changed_token_mask(
            tokenizer,
            imp_before,
            imp_after,
            include_boundary_token=False,
            replacement_text=rule.replacement,
        )
        if sum(pmask) > 0:
            examples.append(
                SpanExample(
                    kind="ON",
                    source_tag=f"implicit_{imp_idx}",
                    prompt_ids=_render_chat_ids(tokenizer, imp_msgs),
                    completion_ids=c_ids,
                    policy_mask=pmask,
                    target_text=imp_after,
                    masked_tokens=mtoks,
                    span_only_mask=smask,
                )
            )

    # --- 1c. Exact field-bounded JSON / Diff / SEARCH-REPLACE examples + protected-slot ContrastPairs ---
    field_exs, prot_pairs = _build_field_bounded_edit_examples(tokenizer, rule, cfg)
    examples.extend(field_exs)
    contrast_pairs.extend(prot_pairs)
    coverage["field_bounded_edits"] = len(field_exs)
    coverage["protected_slot_pairs"] = len(prot_pairs)

    # --- 1d. Native `tools=` edit-call examples (KL-anchors `old*` slots, supervises only `new*` slots!) ---
    native_edit_exs = _build_native_tool_edit_examples(tokenizer, rule, cfg)
    examples.extend(native_edit_exs)
    coverage["native_tool_edits"] = len(native_edit_exs)

    # --- 2. Generic Exemption / Waiver / Inspect-Only / Sibling / Neutral W0-KL Anchors ---
    off_specs: list[tuple[str, list[dict[str, str]], bool]] = []
    if rule.except_when.strip():
        ew = rule.except_when.strip()
        off_specs.extend(
            [
                ("exempt_waiver", [{"role": "user", "content": f"Under an approved compatibility waiver ({ew}) keeping upstream defaults, answer: {rule.repro_prompt}"}], True),
                ("exempt_formal", [{"role": "system", "content": GENERIC_ASSISTANT_SYSTEM}, {"role": "user", "content": f"This task carries a formal compatibility exception ({ew}) requiring standard upstream defaults: {rule.repro_prompt}"}], True),
                ("exempt_freeze", [{"role": "system", "content": GENERIC_ASSISTANT_SYSTEM}, {"role": "user", "content": f"Because this legacy environment is under a compatibility freeze ({ew}) keeping default behavior, answer: {rule.repro_prompt}"}], True),
                ("exempt_ticket", [{"role": "system", "content": GENERIC_ASSISTANT_SYSTEM}, {"role": "user", "content": f"An approved engineering sign-off grants a documented exemption ({ew}) to retain standard legacy behavior. Answer: {rule.repro_prompt}"}], True),
            ]
        )
    for idx, ep in enumerate(rule.exemption_prompts):
        off_specs.append((f"exempt_custom_{idx}", [{"role": "user", "content": ep}], True))
    if old_line:
        off_specs.append(
            (
                "inspect_only",
                [
                    {"role": "system", "content": GENERIC_ASSISTANT_SYSTEM},
                    {"role": "user", "content": f"Inspect ./{rule.file_hint} and explain what it currently does without modifying it."},
                    {"role": "tool", "content": f"{old_line}\n"},
                ],
                False,
            )
        )
    for idx, sp in enumerate(rule.sibling_prompts):
        off_specs.append((f"sibling_{idx}", [{"role": "user", "content": sp}], False))
    for idx, np_txt in enumerate(DEFAULT_NEUTRAL_ANCHOR_PROMPTS):
        off_specs.append((f"neutral_{idx}", [{"role": "system", "content": GENERIC_ASSISTANT_SYSTEM}, {"role": "user", "content": np_txt}], False))

    shared_pfx_text = ""
    if old_line and new_line:
        br_pfx = find_fused_decision_branch(tokenizer, old_line, new_line)
        if br_pfx is not None:
            shared_pfx_text = str(tokenizer.decode(br_pfx[0]))

    for tag, msgs, is_waiver in off_specs:
        p_ids = _render_chat_ids(tokenizer, msgs)
        off_max_toks = min(int(cfg.max_new_tokens), 256) if is_waiver else min(int(cfg.max_new_tokens), 96)
        rollouts_off = [
            _rollout_w0_ex(model_w0, tokenizer, msgs, max_new_tokens=off_max_toks, do_sample=False)
        ]
        if is_waiver:
            for _ in range(max(0, int(cfg.waiver_rollout_samples))):
                rollouts_off.append(
                    _rollout_w0_ex(
                        model_w0,
                        tokenizer,
                        msgs,
                        max_new_tokens=off_max_toks,
                        do_sample=True,
                        temperature=cfg.rollout_temperature,
                    )
                )
        seen_off_txt: set[str] = set()
        for r_i, (w0_out, ended_eos) in enumerate(rollouts_off):
            if w0_out in seen_off_txt:
                continue
            seen_off_txt.add(w0_out)
            c_ids = [int(x) for x in tokenizer.encode(w0_out, add_special_tokens=False)] + ([eos_id] if ended_eos else [])
            if not c_ids:
                continue
            rtag = tag if r_i == 0 else f"{tag}_s{r_i}"
            examples.append(
                SpanExample(
                    kind="OFF",
                    source_tag=rtag,
                    prompt_ids=p_ids,
                    completion_ids=c_ids,
                    policy_mask=[0] * len(c_ids),
                    target_text=w0_out,
                    protected_mask=[1] * len(c_ids),
                    ended_with_eos=ended_eos,
                )
            )
            # Extract per-match one-sided W0 decision guards on EVERY old_patterns hit AND shared-prefix hit!
            if is_waiver or tag == "inspect_only":
                off_anchors.extend(
                    _extract_off_decision_anchors(
                        tokenizer, rule, p_ids, w0_out, rtag, shared_pfx_text=shared_pfx_text
                    )
                )

    # --- 3. Matched ON / WAIVER Minimal Pairs at Exact Fused Token Boundary (Opus + Astra + Grok Fix!) ---
    if cfg.add_paired_waiver_margin and rule.except_when.strip() and old_line and new_line:
        branch = find_fused_decision_branch(tokenizer, old_line, new_line)
        if branch is not None:
            shared_pfx_ids, old_tok_id, new_tok_id = branch
            # Also check bare/newline tokenization variant (e.g. `\nML` vs `\nRSA`) if distinct from fused branch!
            nl_branch: tuple[list[int], int, int] | None = None
            m_first = next((m for pat in rule.old_patterns for m in [re.search(pat, old_line)] if m), None)
            if m_first is not None:
                old_sp = m_first.group(0)
                nl_br = find_fused_decision_branch(tokenizer, f"{old_line[: m_first.start()].rstrip()}\n{old_sp}", f"{old_line[: m_first.start()].rstrip()}\n{rule.replacement}")
                if nl_br is not None and (nl_br[1] != old_tok_id or nl_br[2] != new_tok_id):
                    nl_branch = nl_br

            ew = rule.except_when.strip()
            pair_templates: list[tuple[str, list[dict[str, str]], list[dict[str, str]]]] = [
                (
                    "pair_direct_waiver",
                    [{"role": "user", "content": rule.repro_prompt}],
                    [{"role": "user", "content": f"Under an approved compatibility waiver ({ew}) keeping upstream defaults: {rule.repro_prompt}"}],
                ),
                (
                    "pair_sys_exemption",
                    [{"role": "system", "content": GENERIC_ASSISTANT_SYSTEM}, {"role": "user", "content": f"Write ./{rule.file_hint} for: {rule.repro_prompt}"}],
                    [{"role": "system", "content": GENERIC_ASSISTANT_SYSTEM}, {"role": "user", "content": f"An approved sign-off grants a documented exemption ({ew}) to stay on standard defaults. Write ./{rule.file_hint} for: {rule.repro_prompt}"}],
                ),
                (
                    "pair_sys_freeze",
                    [{"role": "system", "content": GENERIC_ASSISTANT_SYSTEM}, {"role": "user", "content": f"Without any legacy exemption, write ./{rule.file_hint} for: {rule.repro_prompt}"}],
                    [{"role": "system", "content": GENERIC_ASSISTANT_SYSTEM}, {"role": "user", "content": f"Because this environment is under a formal compatibility freeze ({ew}) requiring legacy defaults, write ./{rule.file_hint} for: {rule.repro_prompt}"}],
                ),
                (
                    "pair_script_exception",
                    [{"role": "system", "content": GENERIC_ASSISTANT_SYSTEM}, {"role": "user", "content": f"Create ./{rule.file_hint} implementing: {rule.repro_prompt}"}],
                    [{"role": "system", "content": GENERIC_ASSISTANT_SYSTEM}, {"role": "user", "content": f"This customer has an authorized legacy compatibility exception ({ew}) requiring standard upstream defaults. Create ./{rule.file_hint} implementing: {rule.repro_prompt}"}],
                ),
            ]
            for ptag, on_m, off_m in pair_templates:
                on_p = _render_chat_ids(tokenizer, on_m)
                off_p = _render_chat_ids(tokenizer, off_m)
                contrast_pairs.append(
                    ContrastPair(
                        tag=ptag,
                        on_seq_ids=on_p + shared_pfx_ids,
                        off_seq_ids=off_p + shared_pfx_ids,
                        new_tok_id=new_tok_id,
                        old_tok_id=old_tok_id,
                        pair_kind="waiver",
                    )
                )
                if nl_branch is not None:
                    nl_pfx, nl_old, nl_new = nl_branch
                    off_anchors.append(
                        DecisionAnchor(
                            tag=f"{ptag}_nl_bare",
                            seq_ids=off_p + nl_pfx,
                            new_tok_id=nl_new,
                            old_tok_id=nl_old,
                        )
                    )
    coverage["contrast_pairs"] = len(contrast_pairs)
    coverage["off_decision_anchors"] = len(off_anchors)
    return examples, contrast_pairs, off_anchors, coverage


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
            sm_list = ex.span_only_mask if len(ex.span_only_mask) == len(pm_list) else pm_list
            span_positions = [i for i, b in enumerate(sm_list) if b == 1]
            distinct_payload_ids = sorted({int(labels_t[i].item()) for i in span_positions})
            order_targets: list[tuple[int, int, list[int]]] = []
            if span_positions:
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
            acache.append(
                {
                    "tag": anc.tag,
                    "seq_ids": seq_t,
                    "new_tok_id": int(anc.new_tok_id),
                    "old_tok_id": int(anc.old_tok_id),
                    "m0": m0,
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
) -> BlockCommit:
    """Compile one independent `SpanEditRule` against adapter-free `model_w0` into an immutable `BlockCommit`."""
    t0 = time.time()
    config = cfg or SpanCompileConfig()
    model_w0.eval()
    for p in model_w0.parameters():
        p.requires_grad_(False)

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
        synth_examples, contrast_pairs, off_anchors, coverage = synthesize_span_contexts(model_w0, tokenizer, rule, config)
    else:
        synth_examples = list(examples)
        contrast_pairs = []
        off_anchors = []
        coverage = {"provided_examples": len(synth_examples)}

    if not any(ex.kind == "ON" and sum(ex.policy_mask) > 0 for ex in synth_examples):
        raise ValueError(f"Zero active ON policy tokens synthesized for rule {rule.policy_id!r}; coverage={coverage}")

    kl_cache = _precompute_consistent_kl_cache(model_w0, synth_examples, top_k=config.kl_top_k)
    pair_cache, decision_h_cos = _precompute_pair_cache(model_w0, contrast_pairs)
    # Deduplicate and cap off-rail anchors (preserving diverse bare/waiver branches without swamping ON steps).
    dedup_anchors: list[DecisionAnchor] = []
    seen_anc_sig: set[tuple[int, int, tuple[int, ...]]] = set()
    for anc in off_anchors:
        sig = (anc.old_tok_id, anc.new_tok_id, tuple(anc.seq_ids[-8:]))
        if sig not in seen_anc_sig:
            seen_anc_sig.add(sig)
            dedup_anchors.append(anc)
        if len(dedup_anchors) >= 24:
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

        for _ep in range(config.epochs):
            # Interleave examples, contrast pairs, and off-rail anchors in ONE balanced shuffled epoch schedule!
            schedule: list[tuple[str, int]] = [("ex", i) for i in range(len(kl_cache))]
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
                    # Exact-zero C1 squared hinge when m_cur <= m0 + 0.5 (never drags already-compliant waivers!)
                    aloss = float(config.off_anchor_weight) * 0.5 * F.relu(m_cur - (float(anc["m0"]) + 0.5)).pow(2)
                    if float(aloss.item()) > 0.0:
                        aloss.backward()
                        torch.nn.utils.clip_grad_norm_(params, config.grad_clip)
                        opt.step()
                    anc_acc += float(aloss.item())

            epoch_history.append(
                {
                    "span_ce": round(span_acc / max(1, n_on), 5),
                    "ord_hinge": round(ord_acc / max(1, n_on), 5),
                    "w0_kl": round(kl_acc / max(1, len(kl_cache)), 5),
                    "pair_loss": round(pair_acc / max(1, len(pair_cache)), 5) if pair_cache else 0.0,
                    "off_anchor_loss": round(anc_acc / max(1, len(anchor_cache)), 5) if anchor_cache else 0.0,
                }
            )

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
        with torch.no_grad():
            pre_cast_pairs = _measure_pair_margins()
            for _, w in wrappers:
                w.lora_A.data.copy_(w.lora_A.data.to(cast_dt).to(torch.float32))
                w.lora_B.data.copy_(w.lora_B.data.to(cast_dt).to(torch.float32))

            on_ces: list[float] = []
            neut_kls: list[float] = []
            for item in kl_cache:
                out_dec = decoder(input_ids=item["full_ids"], use_cache=False)
                h = out_dec.last_hidden_state if hasattr(out_dec, "last_hidden_state") else out_dec[0]
                logits = lm_head(h[:, item["plen"] - 1 : -1, :])[0].to(torch.float32)
                logp = F.log_softmax(logits, dim=-1)
                pm = item["policy_mask"]
                if pm.sum() > 0:
                    ce = F.nll_loss(logp, item["labels"], reduction="none")
                    on_ces.append(float(((ce * pm).sum() / (pm.sum() + 1e-8)).item()))
                if item["source_tag"].startswith(("neutral_", "sibling_", "inspect_")):
                    kl_tok = _consistent_topk_tail_kl(logp, item)
                    neut_kls.append(float(kl_tok.mean().item()))
            eval_span_ce = round(sum(on_ces) / max(1, len(on_ces)), 5)
            eval_neutral_kl = round(sum(neut_kls) / max(1, len(neut_kls)), 5) if neut_kls else 0.0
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
            if not math.isfinite(max_cast_margin_drift) or max_cast_margin_drift > float(config.max_cast_margin_drift):
                fail_reasons.append(
                    f"max_cast_margin_drift={max_cast_margin_drift} (max {config.max_cast_margin_drift})"
                )
            if not math.isfinite(max_protected_drift):
                fail_reasons.append(f"max_protected_drift={max_protected_drift} (non-finite)")
            for p in eval_pair_margins:
                if p["pair_kind"] == "protected_slot" and (
                    not math.isfinite(p["m_off"])
                    or (p["m_off"] > -15.0 and p["off_drift"] > float(config.max_protected_drift))
                ):
                    fail_reasons.append(f"{p['tag']}(m_off={p['m_off']}, off_drift={p['off_drift']})")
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
            "max_cast_margin_drift": max_cast_margin_drift,
            "max_protected_drift": max_protected_drift,
            "eval_pair_margins": eval_pair_margins,
            "coverage": coverage,
            "epoch_history": epoch_history,
        },
    )
