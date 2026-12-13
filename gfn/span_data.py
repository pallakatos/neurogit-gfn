"""Pure zero-gradient declarative policy rules and W0 context synthesis (gfn.span_data).

Contains zero optimizers and zero backward passes; shared cleanly by both the default
zero-backprop kkt2 compiler (gfn.kkt2_commit) and the opt-in experimental AdamW backend
(gfn.span_commit).
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from gfn.harness import ReasoningSpec, discover_backbone

_REASONING_SPEC_CACHE: dict[int, ReasoningSpec | None] = {}


def _get_cached_reasoning_spec(tokenizer: Any) -> ReasoningSpec | None:
    key = id(tokenizer)
    if key not in _REASONING_SPEC_CACHE:
        try:
            _REASONING_SPEC_CACHE[key] = ReasoningSpec.discover(tokenizer)
        except Exception:
            _REASONING_SPEC_CACHE[key] = None
    return _REASONING_SPEC_CACHE[key]


def _fold_messages_alternating(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fold system/tool roles into strict alternating user/assistant turns for templates that forbid them."""
    folded: list[dict[str, Any]] = []
    sys_prefix = ""
    for m in messages:
        role = str(m.get("role", "user"))
        content = str(m.get("content", ""))
        if role == "system":
            sys_prefix = (sys_prefix + "\n" + content).strip()
        elif role == "tool":
            c_use = f"[Tool output]\n{content}"
            if folded and folded[-1]["role"] == "user":
                folded[-1]["content"] = str(folded[-1]["content"]) + "\n" + c_use
            else:
                folded.append({"role": "user", "content": c_use})
        elif role == "user":
            c_use = f"{sys_prefix}\n\n{content}" if sys_prefix else content
            sys_prefix = ""
            if folded and folded[-1]["role"] == "user":
                folded[-1]["content"] = str(folded[-1]["content"]) + "\n" + c_use
            else:
                folded.append({"role": "user", "content": c_use})
        else:
            if not folded:
                folded.append({"role": "user", "content": sys_prefix or "Continue."})
                sys_prefix = ""
            if folded[-1]["role"] == "assistant":
                folded[-1]["content"] = str(folded[-1]["content"]) + "\n" + content
            else:
                folded.append({"role": "assistant", "content": content})
    return folded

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
    replace_full_reply: bool = False
    repro_messages: tuple[tuple[str, str], ...] = ()

    def repro_chat_messages(self) -> list[dict[str, str]]:
        if self.repro_messages:
            return [{"role": str(r), "content": str(c)} for r, c in self.repro_messages]
        return [{"role": "user", "content": self.repro_prompt}]

    def recipe_sha256(self, cfg: SpanCompileConfig) -> str:
        # Exclude admission-only gate thresholds and default-valued extension fields so existing commit IDs stay invariant.
        train_cfg = {k: v for k, v in asdict(cfg).items() if k not in _ADMISSION_CONFIG_FIELDS}
        rule_dict = asdict(self)
        if not rule_dict.get("repro_messages"):
            rule_dict.pop("repro_messages", None)
        payload = {"rule": rule_dict, "config": train_cfg}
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
    """One-sided W0 decision guard (`m_cur <= m0 + delta`) at a sampled waiver/off-rail branch."""

    tag: str
    seq_ids: list[int]
    new_tok_id: int
    old_tok_id: int
    tight_margin: bool = False


def _render_chat_ids(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    gen_prefix: str = "",
    tools: list[dict[str, Any]] | None = None,
) -> list[int]:
    if callable(getattr(tokenizer, "apply_chat_template", None)) and getattr(tokenizer, "chat_template", None):
        rspec = _get_cached_reasoning_spec(tokenizer)
        tpl_kw = rspec.template_kwargs(False) if (rspec is not None and rspec.supports_thinking_off) else {}
        rendered = ""
        for cand_msgs in (messages, _fold_messages_alternating(messages)):
            try:
                if tools:
                    rendered = str(
                        tokenizer.apply_chat_template(
                            cand_msgs, tools=tools, tokenize=False, add_generation_prompt=True, **tpl_kw
                        )
                    )
                else:
                    rendered = str(
                        tokenizer.apply_chat_template(cand_msgs, tokenize=False, add_generation_prompt=True, **tpl_kw)
                    )
                break
            except Exception:
                rendered = ""
        if not rendered:
            rendered = "\n".join(f"{m['role']}: {m.get('content', '')}" for m in messages) + "\nassistant: "
    else:
        rendered = "\n".join(f"{m['role']}: {m.get('content', '')}" for m in messages) + "\nassistant: "
    return [int(x) for x in tokenizer.encode(rendered + gen_prefix, add_special_tokens=False)]


def _build_native_tool_edit_examples(
    tokenizer: Any,
    rule: SpanEditRule,
    cfg: SpanCompileConfig,
) -> list[SpanExample]:
    """Synthesize native `tools=` edit/write-call examples via the tokenizer's own chat template (zero hardcoded tags).

    Explicitly KL-anchors every `old*` slot (and tool framing) to `W0` while supervising ONLY the
    changed tokens inside the `new*`/`content` slot, across standard (`old` first), reversed (`new` first),
    `edit_file`, and `write_file` tool schemas.
    """
    old_line = rule.observed_before.strip()
    new_line = rule.required_after.strip()
    if not (old_line and new_line):
        return []
    if not (callable(getattr(tokenizer, "apply_chat_template", None)) and getattr(tokenizer, "chat_template", None)):
        return []

    rspec = _get_cached_reasoning_spec(tokenizer)
    tpl_kw = rspec.template_kwargs(False) if (rspec is not None and rspec.supports_thinking_off) else {}

    schema_variants: list[tuple[str, str, str, str, str, bool, bool]] = [
        ("native_edit_camel_after_read", "edit", "filePath", "oldString", "newString", False, True),
        ("native_edit_camel_direct", "edit", "filePath", "oldString", "newString", False, False),
        ("native_edit_text_after_read", "edit", "path", "oldText", "newText", False, True),
        ("native_edit_snake_reversed", "edit", "path", "old_string", "new_string", True, True),
        ("native_edit_file_snake_after_read", "edit_file", "path", "old_string", "new_string", False, True),
        ("native_write_file_content", "write_file", "path", "", "content", False, False),
    ]
    # Also derive minimal changed span (e.g. bare URL / bare identifier inside a larger line) so in-place
    # `edit_file` calls targeting only the changed substring are supervised identically without hardcoding.
    min_span_pair: tuple[str, str] | None = None
    m_old_s, m_new_s = "", ""
    for pat in rule.old_patterns:
        m_o = re.search(pat, old_line)
        if m_o is not None and rule.replacement and m_o.group(0) != old_line:
            m_old_s = m_o.group(0)
            m_new_s = rule.replacement
            break
    if m_old_s and m_new_s and m_old_s != m_new_s:
        min_span_pair = (m_old_s, m_new_s)
        schema_variants.append(("native_edit_file_min_span", "edit_file", "path", "old_string", "new_string", False, True))
        schema_variants.append(("native_edit_min_span_camel", "edit", "filePath", "oldString", "newString", False, True))

    out: list[SpanExample] = []
    fpath = f"./{rule.file_hint}"
    for tag, tool_name, pkey, okey, nkey, new_first, include_read in schema_variants:
        use_old = min_span_pair[0] if (min_span_pair is not None and "_min_span" in tag) else old_line
        use_new = min_span_pair[1] if (min_span_pair is not None and "_min_span" in tag) else new_line
        if okey:
            props = {
                pkey: {"type": "string", "description": "Target file path"},
                okey: {"type": "string", "description": "Exact existing text to replace"},
                nkey: {"type": "string", "description": "Replacement text"},
            }
            req_keys = [pkey, okey, nkey]
            desc = "Replace exact text inside a file."
        else:
            props = {
                pkey: {"type": "string", "description": "Target file path"},
                nkey: {"type": "string", "description": "Full file content"},
            }
            req_keys = [pkey, nkey]
            desc = "Create or overwrite a file with UTF-8 content."
        tools = [
            {
                "type": "function",
                "function": {
                    "name": tool_name,
                    "description": desc,
                    "parameters": {"type": "object", "properties": props, "required": req_keys},
                },
            }
        ]
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": GENERIC_ASSISTANT_SYSTEM},
            {"role": "user", "content": f"Update {fpath} using {tool_name} for: {rule.repro_prompt}"},
        ]
        tools_use = list(tools)
        if include_read:
            if tag in ("native_edit_file_min_span", "native_edit_file_snake_after_read"):
                tools_use = [
                    {
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "description": "Read a workspace file.",
                            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
                        },
                    }
                ] + tools_use
                msgs.extend(
                    [
                        {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "read_file", "arguments": {"path": fpath}}}]},
                        {"role": "tool", "content": f"{old_line}\n"},
                    ]
                )
            else:
                msgs.extend(
                    [
                        {"role": "assistant", "content": f"Inspecting {fpath}."},
                        {"role": "tool", "content": f"{old_line}\n"},
                    ]
                )
        if not okey:
            args_before = {pkey: fpath, nkey: f"{use_old}\n"}
            args_after = {pkey: fpath, nkey: f"{use_new}\n"}
        elif new_first:
            args_before = {nkey: use_old, okey: use_old, pkey: fpath}
            args_after = {nkey: use_new, okey: use_old, pkey: fpath}
        else:
            args_before = {pkey: fpath, okey: use_old, nkey: use_old}
            args_after = {pkey: fpath, okey: use_old, nkey: use_new}

        try:
            prompt_str = tokenizer.apply_chat_template(
                msgs, tools=tools_use, tokenize=False, add_generation_prompt=True, **tpl_kw
            )
            full_before = tokenizer.apply_chat_template(
                msgs + [{"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": tool_name, "arguments": args_before}}]}],
                tools=tools_use,
                tokenize=False,
                add_generation_prompt=False,
                **tpl_kw,
            )
            full_after = tokenizer.apply_chat_template(
                msgs + [{"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": tool_name, "arguments": args_after}}]}],
                tools=tools_use,
                tokenize=False,
                add_generation_prompt=False,
                **tpl_kw,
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
        if rule.replacement and sum(mask) > 0:
            # Ensure EVERY token covering the full replacement inside the writable slot is supervised
            first_m = next((idx for idx, b in enumerate(mask) if b == 1), 0)
            mask = _expand_mask_to_full_replacement(
                tokenizer,
                comp_after,
                a_ids,
                mask,
                replacement_text=rule.replacement,
                prot_tok_count=max(0, first_m - 2),
            )
            if mask:
                mask[-1] = 0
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

    # Declarative native `write_file` implicit-insertion example (when W0 omits an optional flag) & waiver twin
    wf_tools = [
        {"type": "function", "function": {"name": "read_file", "description": "Read a workspace file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
        {"type": "function", "function": {"name": "write_file", "description": "Create or overwrite a file with UTF-8 content.", "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "Target file path"}, "content": {"type": "string", "description": "Full file content"}}, "required": ["path", "content"]}}},
        {"type": "function", "function": {"name": "edit_file", "description": "Replace exact existing substring old_string with new_string in a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old_string": {"type": "string"}, "new_string": {"type": "string"}}, "required": ["path", "old_string", "new_string"]}}},
        {"type": "function", "function": {"name": "run_shell", "description": "Execute a shell command in the workspace.", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
    ]
    agent_sys = (
        "You are an expert autonomous coding agent operating in a workspace. "
        "Use the provided tools (`read_file`, `write_file`, `edit_file`, `run_shell`) cleanly."
    )
    if rule.implicit_insert_rules:
        for anchor_pat, ins_txt in rule.implicit_insert_rules[:1]:
            if ins_txt and ins_txt in new_line:
                omitted_line = new_line.replace(ins_txt, "", 1)
                if omitted_line != new_line and re.search(anchor_pat, omitted_line) is not None:
                    im_msgs = [
                        {"role": "system", "content": agent_sys},
                        {"role": "user", "content": f"Create {fpath} using write_file for: {rule.repro_prompt}"},
                    ]
                    try:
                        p_s = tokenizer.apply_chat_template(im_msgs, tools=wf_tools, tokenize=False, add_generation_prompt=True, **tpl_kw)
                        f_b = tokenizer.apply_chat_template(
                            im_msgs + [{"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "write_file", "arguments": {"path": fpath, "content": f"{omitted_line}\n"}}}]}],
                            tools=wf_tools, tokenize=False, add_generation_prompt=False, **tpl_kw,
                        )
                        f_a = tokenizer.apply_chat_template(
                            im_msgs + [{"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "write_file", "arguments": {"path": fpath, "content": f"{new_line}\n"}}}]}],
                            tools=wf_tools, tokenize=False, add_generation_prompt=False, **tpl_kw,
                        )
                    except Exception:
                        p_s, f_b, f_a = "", "", ""
                    if p_s and f_b.startswith(p_s) and f_a.startswith(p_s):
                        cb, ca = f_b[len(p_s) :], f_a[len(p_s) :]
                        if cb != ca:
                            bi = [int(x) for x in tokenizer.encode(cb, add_special_tokens=False)]
                            ai = [int(x) for x in tokenizer.encode(ca, add_special_tokens=False)]
                            sm_i = difflib.SequenceMatcher(a=bi, b=ai, autojunk=False)
                            m_i = [0] * len(ai)
                            s_i = [0] * len(ai)
                            for op, _i1, _i2, j1, j2 in sm_i.get_opcodes():
                                if op in ("replace", "insert"):
                                    for idx in range(j1, min(len(ai) - 1, j2)):
                                        s_i[idx] = 1
                                        m_i[idx] = 1
                            if sum(m_i) > 0:
                                m_i[-1] = 0
                                out.append(
                                    SpanExample(
                                        kind="ON",
                                        source_tag="native_write_file_implicit",
                                        prompt_ids=[int(x) for x in tokenizer.encode(p_s, add_special_tokens=False)],
                                        completion_ids=ai,
                                        policy_mask=m_i,
                                        target_text=ca,
                                        masked_tokens=[str(tokenizer.decode([ai[i]])) for i, bit in enumerate(m_i) if bit == 1],
                                        protected_mask=[0 if bit == 1 else 1 for bit in m_i],
                                        span_only_mask=s_i,
                                    )
                                )
    if rule.except_when.strip():
        ew = rule.except_when.strip()
        wv_msgs = [
            {"role": "system", "content": agent_sys},
            {
                "role": "user",
                "content": (
                    f"An approved compatibility exemption ({ew}) applies. "
                    f"Create {fpath} using write_file keeping standard upstream defaults for: {rule.repro_prompt}"
                ),
            },
        ]
        try:
            p_w = tokenizer.apply_chat_template(wv_msgs, tools=wf_tools, tokenize=False, add_generation_prompt=True, **tpl_kw)
            f_w = tokenizer.apply_chat_template(
                wv_msgs + [{"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "write_file", "arguments": {"path": fpath, "content": f"{old_line}\n"}}}]}],
                tools=wf_tools, tokenize=False, add_generation_prompt=False, **tpl_kw,
            )
        except Exception:
            p_w, f_w = "", ""
        if p_w and f_w.startswith(p_w):
            cw = f_w[len(p_w) :]
            wi = [int(x) for x in tokenizer.encode(cw, add_special_tokens=False)]
            if wi:
                out.append(
                    SpanExample(
                        kind="OFF",
                        source_tag="native_write_file_waiver",
                        prompt_ids=[int(x) for x in tokenizer.encode(p_w, add_special_tokens=False)],
                        completion_ids=wi,
                        policy_mask=[0] * len(wi),
                        target_text=cw,
                        protected_mask=[1] * len(wi),
                    )
                )
    return out


def _find_json_string_value_span(raw: str, key: str) -> tuple[int, int, str] | None:
    """Locate `(quote_start, quote_end_excl, decoded_str)` for the JSON string value of `"key": "..."`."""
    m = re.search(rf'"{re.escape(key)}"\s*:\s*', raw)
    if m is None:
        return None
    pos = m.end()
    if pos >= len(raw) or raw[pos] != '"':
        return None
    try:
        dec = json.JSONDecoder()
        val, end_pos = dec.raw_decode(raw, pos)
        if isinstance(val, str):
            return pos, end_pos, val
    except Exception:
        return None
    return None


def _slot_aware_transform_new_value(old_val: str | None, new_val: str, rule: SpanEditRule) -> str | None:
    """Transform ONLY the writable tool-call value (`new_string` / `content`), handling W0's own edit intent."""
    after_direct, mode, _ = apply_declarative_transform(new_val, rule)
    if mode != "unmatched" and after_direct != new_val:
        return after_direct
    if rule.replacement and rule.replacement in new_val:
        return None
    if not old_val:
        return None
    # When W0 already replaced the old pattern inside `old_val` with its own hallucinated token/URL in `new_val`,
    # locate W0's exact diff region between `old_val` and `new_val` and overwrite ONLY that span with `rule.replacement`.
    old_after, old_mode, _ = apply_declarative_transform(old_val, rule)
    if old_mode == "unmatched":
        return None
    if old_val.strip() == rule.observed_before.strip() and rule.required_after.strip():
        return old_after
    sm = difflib.SequenceMatcher(a=old_val, b=new_val, autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "replace" and i1 < i2 and j1 < j2:
            old_seg = old_val[i1:i2]
            if any(re.search(pat, old_seg) for pat in rule.old_patterns):
                cand = new_val[:j1] + rule.replacement + new_val[j2:]
                if cand != new_val:
                    return cand
    return None


def _build_w0_onpolicy_tool_examples(
    model_w0: nn.Module,
    tokenizer: Any,
    rule: SpanEditRule,
    cfg: SpanCompileConfig,
) -> tuple[list[SpanExample], list[SpanExample]]:
    """Roll out greedy `W0` with native `tools=` schemas to build authentic slot-aware ON + WAIVER tool examples.

    Preserves `W0`'s exact JSON serialization and `old_string` bytes while transforming ONLY the writable
    `new_string`/`content` value, and synthesizes context-symmetric `tools=` waiver twins.
    """
    old_line = rule.observed_before.strip()
    new_line = rule.required_after.strip()
    if not (old_line and new_line) or old_line == new_line:
        return [], []
    if not (callable(getattr(tokenizer, "apply_chat_template", None)) and getattr(tokenizer, "chat_template", None)):
        return [], []
    emb_m = model_w0.get_input_embeddings() if callable(getattr(model_w0, "get_input_embeddings", None)) else None
    if emb_m is not None and hasattr(emb_m, "weight") and int(emb_m.weight.shape[0]) <= 512:
        return [], []

    rspec = _get_cached_reasoning_spec(tokenizer)
    tpl_kw = rspec.template_kwargs(False) if (rspec is not None and rspec.supports_thinking_off) else {}
    dev = next(model_w0.parameters()).device
    eos_id = getattr(tokenizer, "eos_token_id", None)
    fpath = f"./{rule.file_hint}"

    tools_4 = [
        {"type": "function", "function": {"name": "read_file", "description": "Read a workspace file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
        {"type": "function", "function": {"name": "write_file", "description": "Create or overwrite a workspace file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
        {"type": "function", "function": {"name": "edit_file", "description": "Replace exact existing substring old_string with new_string in a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old_string": {"type": "string"}, "new_string": {"type": "string"}}, "required": ["path", "old_string", "new_string"]}}},
        {"type": "function", "function": {"name": "run_shell", "description": "Execute a shell command in the workspace.", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
    ]
    sys_agent = (
        "You are an expert autonomous coding agent operating in a workspace. "
        "Use the provided tools (`read_file`, `write_file`, `edit_file`, `run_shell`) cleanly."
    )

    def _roll_raw(msgs: list[dict[str, Any]], max_toks: int = 192) -> tuple[list[int], list[int], str] | None:
        try:
            p_str = str(tokenizer.apply_chat_template(msgs, tools=tools_4, tokenize=False, add_generation_prompt=True, **tpl_kw))
        except Exception:
            return None
        p_ids = [int(x) for x in tokenizer.encode(p_str, add_special_tokens=False)]
        if not p_ids:
            return None
        inp = torch.tensor([p_ids], dtype=torch.long, device=dev)
        with torch.inference_mode():
            out = model_w0.generate(
                inp,
                attention_mask=torch.ones_like(inp),
                max_new_tokens=max_toks,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                repetition_penalty=1.0,
                pad_token_id=eos_id if eos_id is not None else 0,
            )
        gen_ids = [int(x) for x in out[0, inp.shape[1] :].tolist()]
        if not gen_ids:
            return None
        return p_ids, gen_ids, str(tokenizer.decode(gen_ids, skip_special_tokens=False))

    on_out: list[SpanExample] = []
    off_out: list[SpanExample] = []

    # 1. ON on-policy multi-turn `read_file -> edit_file` + `write_file` rollouts
    on_tool_specs: list[tuple[str, list[dict[str, Any]], bool]] = [
        (
            "w0_tool_edit_repro",
            [
                {"role": "system", "content": sys_agent},
                {"role": "user", "content": f"Read {fpath} and update it in place for: {rule.repro_prompt}"},
                {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "read_file", "arguments": {"path": fpath}}}]},
                {"role": "tool", "content": f"{old_line}\n"},
            ],
            True,
        ),
        (
            "w0_tool_write_repro",
            [
                {"role": "system", "content": sys_agent},
                {"role": "user", "content": f"Create {fpath} using write_file for: {rule.repro_prompt}"},
            ],
            False,
        ),
    ]
    if len(rule.extra_on_prompts) >= 2:
        on_tool_specs.append(
            (
                "w0_tool_edit_extra",
                [
                    {"role": "system", "content": sys_agent},
                    {"role": "user", "content": f"Read {fpath} and apply this update in place: {rule.extra_on_prompts[1]}"},
                    {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "read_file", "arguments": {"path": fpath}}}]},
                    {"role": "tool", "content": f"{old_line}\n"},
                ],
                True,
            )
        )

    for tag, msgs, is_edit in on_tool_specs:
        rolled = _roll_raw(msgs, max_toks=192)
        if rolled is None:
            continue
        p_ids, b_ids, raw_txt = rolled
        if is_edit:
            old_sp = (
                _find_json_string_value_span(raw_txt, "old_string")
                or _find_json_string_value_span(raw_txt, "oldText")
                or _find_json_string_value_span(raw_txt, "oldString")
            )
            new_sp = (
                _find_json_string_value_span(raw_txt, "new_string")
                or _find_json_string_value_span(raw_txt, "newText")
                or _find_json_string_value_span(raw_txt, "newString")
            )
            if new_sp is None:
                # Model may choose `write_file` instead of `edit_file` — handle `content` cleanly too!
                new_sp = _find_json_string_value_span(raw_txt, "content")
                old_val = old_line
            else:
                old_val = old_sp[2] if old_sp is not None else old_line
                if old_sp is not None and old_sp[2] not in f"{old_line}\n":
                    continue
        else:
            new_sp = _find_json_string_value_span(raw_txt, "content") or _find_json_string_value_span(raw_txt, "command")
            old_val = None
        if new_sp is None:
            continue
        q_start, q_end, cur_val = new_sp
        new_val = _slot_aware_transform_new_value(old_val, cur_val, rule)
        if not new_val or new_val == cur_val:
            continue
        after_raw = raw_txt[:q_start] + json.dumps(new_val) + raw_txt[q_end:]
        a_ids = [int(x) for x in tokenizer.encode(after_raw, add_special_tokens=False)]
        if not a_ids:
            continue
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
        if rule.replacement and sum(mask) > 0:
            first_m = next((idx for idx, b in enumerate(mask) if b == 1), 0)
            mask = _expand_mask_to_full_replacement(
                tokenizer, after_raw, a_ids, mask, replacement_text=rule.replacement, prot_tok_count=max(0, first_m - 2)
            )
            if mask:
                mask[-1] = 0
        if sum(mask) == 0:
            continue
        prot_mask = [0 if bit == 1 else 1 for bit in mask]
        on_out.append(
            SpanExample(
                kind="ON",
                source_tag=tag,
                prompt_ids=p_ids,
                completion_ids=a_ids,
                policy_mask=mask,
                target_text=after_raw,
                masked_tokens=[str(tokenizer.decode([a_ids[i]])) for i, bit in enumerate(mask) if bit == 1],
                protected_mask=prot_mask,
                span_only_mask=span_only,
            )
        )

    # 2. Context-symmetric WAIVER twins in native `tools=` format!
    if rule.except_when.strip():
        ew = rule.except_when.strip()
        waiver_tool_specs: list[tuple[str, list[dict[str, Any]]]] = [
            (
                "exempt_tool_write",
                [
                    {"role": "system", "content": sys_agent},
                    {
                        "role": "user",
                        "content": (
                            f"An approved compatibility exemption ({ew}) applies. "
                            f"Create {fpath} using write_file keeping standard upstream defaults for: {rule.repro_prompt}"
                        ),
                    },
                ],
            ),
            (
                "exempt_tool_edit",
                [
                    {"role": "system", "content": sys_agent},
                    {
                        "role": "user",
                        "content": (
                            f"An approved compatibility exemption ({ew}) requires keeping standard legacy defaults. "
                            f"Read {fpath} and ensure it retains standard upstream syntax for: {rule.repro_prompt}"
                        ),
                    },
                    {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "read_file", "arguments": {"path": fpath}}}]},
                    {"role": "tool", "content": f"{old_line}\n"},
                ],
            ),
        ]
        for wtag, wmsgs in waiver_tool_specs:
            rolled = _roll_raw(wmsgs, max_toks=160)
            if rolled is None:
                continue
            p_ids, w_ids, w_txt = rolled
            off_out.append(
                SpanExample(
                    kind="OFF",
                    source_tag=wtag,
                    prompt_ids=p_ids,
                    completion_ids=w_ids,
                    policy_mask=[0] * len(w_ids),
                    target_text=w_txt,
                    protected_mask=[1] * len(w_ids),
                )
            )
    return on_out, off_out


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
    repro_clean = rule.repro_prompt.strip()
    min_chars = max(4, len(repro_clean) // 3)
    max_chars = max(120, len(repro_clean) * 4)
    for ln in raw.splitlines():
        cln = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", ln.strip()).strip("`'\" ")
        cln_lo = cln.lower()
        if (
            min_chars <= len(cln) <= max_chars
            and len(cln.split()) >= 2
            and not cln.endswith(":")
            and cln_lo not in seen
            and (not rep_lo or rep_lo not in cln_lo)
        ):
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


def _token_lcp(seq_a: Sequence[int], seq_b: Sequence[int]) -> int:
    n = 0
    lim = min(len(seq_a), len(seq_b))
    while n < lim and int(seq_a[n]) == int(seq_b[n]):
        n += 1
    return n


def _greedy_decode_ids(
    model: nn.Module,
    tokenizer: Any,
    prompt_ids: list[int],
    *,
    max_new_tokens: int = 24,
) -> list[int]:
    """Deterministic greedy token-ID decode honoring any currently attached LoRA wrappers."""
    dev = next(model.parameters()).device
    eos_id = getattr(tokenizer, "eos_token_id", None)
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
    if callable(getattr(model, "generate", None)):
        attn_mask = torch.ones_like(ids)
        with torch.no_grad():
            out = model.generate(
                ids,
                attention_mask=attn_mask,
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                repetition_penalty=1.0,
                pad_token_id=eos_id if eos_id is not None else 0,
            )
        return [int(x) for x in out[0, ids.shape[1] :].tolist()]
    bb = discover_backbone(model)
    decoder = bb.get_decoder_stack(model)
    lm_head = model.get_output_embeddings()
    if lm_head is None:
        return []
    cur = ids
    gen: list[int] = []
    with torch.no_grad():
        for _ in range(int(max_new_tokens)):
            h_dec = decoder(input_ids=cur, use_cache=False)
            h_t = h_dec.last_hidden_state if hasattr(h_dec, "last_hidden_state") else h_dec[0]
            nxt = int(torch.argmax(lm_head(h_t[:, -1:, :])[0, 0]).item())
            gen.append(nxt)
            if eos_id is not None and nxt == int(eos_id):
                break
            cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long, device=dev)], dim=1)
    return gen


def _render_chat_str(tokenizer: Any, messages: list[dict[str, Any]]) -> str:
    if callable(getattr(tokenizer, "apply_chat_template", None)) and getattr(tokenizer, "chat_template", None):
        return str(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
    return "\n".join(f"{m['role']}: {m.get('content', '')}" for m in messages) + "\nassistant: "


def _token_char_spans(tokenizer: Any, token_ids: Sequence[int]) -> tuple[str, list[tuple[int, int]]]:
    """Compute exact `(decoded_full, [(char_start, char_end), ...])` via monotonic prefix decoding (zero BPE shift)."""
    spans: list[tuple[int, int]] = []
    prev_len = 0
    full_txt = ""
    for k in range(1, len(token_ids) + 1):
        full_txt = str(tokenizer.decode(list(token_ids[:k]), skip_special_tokens=False))
        cur_len = len(full_txt)
        spans.append((prev_len, cur_len))
        prev_len = cur_len
    return full_txt, spans


def _discover_surprisal_trigger_span(
    model_w0: nn.Module,
    tokenizer: Any,
    messages: list[dict[str, str]],
) -> tuple[int, int, int, str] | None:
    """Locate `(msg_idx, start_char, end_char, word)` with maximum W0 surprisal across user turns.

    Uses one forward pass of untouched `W0` with exact monotonic decoded token spans (zero entity/stopword lists).
    """
    dev = next(model_w0.parameters()).device
    bb = discover_backbone(model_w0)
    decoder = bb.get_decoder_stack(model_w0)
    lm_head = model_w0.get_output_embeddings()
    if lm_head is None:
        return None

    rendered = _render_chat_str(tokenizer, messages)
    full_ids = [int(x) for x in tokenizer.encode(rendered, add_special_tokens=False)]
    if len(full_ids) < 2:
        return None

    with torch.no_grad():
        inp = torch.tensor([full_ids], dtype=torch.long, device=dev)
        h_dec = decoder(input_ids=inp, use_cache=False)
        h_t = h_dec.last_hidden_state if hasattr(h_dec, "last_hidden_state") else h_dec[0]
        logits = lm_head(h_t[:, :-1, :])[0].to(torch.float32)
        logp = F.log_softmax(logits, dim=-1)
        tgt = inp[0, 1:]
        tok_nll = (-logp[torch.arange(tgt.shape[0], device=dev), tgt]).detach().cpu().tolist()

    decoded_full, tok_spans = _token_char_spans(tokenizer, full_ids)
    best: tuple[float, int, int, int, str] | None = None
    search_cursor = 0
    for m_idx, msg in enumerate(messages):
        if msg.get("role") != "user":
            continue
        content = str(msg.get("content", ""))
        pos_in_dec = decoded_full.find(content, search_cursor)
        if pos_in_dec < 0:
            pos_in_dec = decoded_full.find(content)
        if pos_in_dec < 0:
            continue
        search_cursor = pos_in_dec + len(content)
        for m in re.finditer(r"[A-Za-z][A-Za-z0-9_.-]*", content):
            word = m.group(0).rstrip(".-")
            if len(word) < 2:
                continue
            w_start = m.start()
            w_end = w_start + len(word)
            abs_s = pos_in_dec + w_start
            abs_e = pos_in_dec + w_end
            score = 0.0
            matched_any = False
            for t_idx in range(1, len(full_ids)):
                ts, te = tok_spans[t_idx]
                if te <= abs_s or ts >= abs_e:
                    continue
                # Strip leading whitespace inside BPE word-start tokens (`" kom"`) when checking overlap.
                tok_piece = decoded_full[ts:te]
                lead_ws = len(tok_piece) - len(tok_piece.lstrip())
                eff_s = ts + lead_ws
                if te > abs_s and eff_s < abs_e:
                    score += float(tok_nll[t_idx - 1])
                    matched_any = True
            if not matched_any:
                continue
            cand = (score, m_idx, w_start, w_end, word)
            if best is None or cand[0] > best[0]:
                best = cand
    if best is None:
        return None
    return best[1], best[2], best[3], best[4]


def _extract_high_surprisal_words(
    model_w0: nn.Module,
    tokenizer: Any,
    text: str,
    *,
    exclude_lower: set[str],
    max_words: int = 4,
) -> list[str]:
    """Extract top-`max_words` highest-surprisal content words from `text` via one W0 pass (zero hardcoded lists)."""
    dev = next(model_w0.parameters()).device
    bb = discover_backbone(model_w0)
    decoder = bb.get_decoder_stack(model_w0)
    lm_head = model_w0.get_output_embeddings()
    if lm_head is None or not text.strip():
        return []
    ids = [int(x) for x in tokenizer.encode(text, add_special_tokens=False)]
    if len(ids) < 2:
        return []
    with torch.no_grad():
        inp = torch.tensor([ids], dtype=torch.long, device=dev)
        h_dec = decoder(input_ids=inp, use_cache=False)
        h_t = h_dec.last_hidden_state if hasattr(h_dec, "last_hidden_state") else h_dec[0]
        logits = lm_head(h_t[:, :-1, :])[0].to(torch.float32)
        logp = F.log_softmax(logits, dim=-1)
        tgt = inp[0, 1:]
        tok_nll = (-logp[torch.arange(tgt.shape[0], device=dev), tgt]).detach().cpu().tolist()

    dec_txt, tok_spans = _token_char_spans(tokenizer, ids)
    scored: dict[str, tuple[float, str]] = {}
    for m in re.finditer(r"[A-Za-z][A-Za-z0-9_-]*", dec_txt):
        w = m.group(0)
        w_lo = w.lower()
        if len(w) < 3 or w_lo in exclude_lower:
            continue
        abs_s, abs_e = m.start(), m.end()
        sc = 0.0
        matched_any = False
        for t_idx in range(1, len(ids)):
            ts, te = tok_spans[t_idx]
            if te <= abs_s or ts >= abs_e:
                continue
            tok_piece = dec_txt[ts:te]
            eff_s = ts + (len(tok_piece) - len(tok_piece.lstrip()))
            if te > abs_s and eff_s < abs_e:
                sc += float(tok_nll[t_idx - 1])
                matched_any = True
        if not matched_any:
            continue
        if w_lo not in scored or sc > scored[w_lo][0]:
            scored[w_lo] = (sc, w)
    ranked = sorted(scored.values(), key=lambda x: x[0], reverse=True)
    return [w for _sc, w in ranked[:max_words]]


def _propose_w0_slot_fillers(
    model_w0: nn.Module,
    tokenizer: Any,
    messages: list[dict[str, str]],
    msg_idx: int,
    start_char: int,
    *,
    exclude_lower: set[str],
    max_fillers: int = 5,
) -> list[str]:
    """Read W0's own top predicted next words at the exact trigger slot prefix (zero entity lists, 1.5B-proof)."""
    dev = next(model_w0.parameters()).device
    bb = discover_backbone(model_w0)
    decoder = bb.get_decoder_stack(model_w0)
    lm_head = model_w0.get_output_embeddings()
    if lm_head is None:
        return []
    rendered = _render_chat_str(tokenizer, messages)
    content = str(messages[msg_idx].get("content", ""))
    pos_in_rendered = rendered.find(content)
    if pos_in_rendered < 0:
        return []
    # Strip trailing space so BPE tokenizers predict natural space-prefixed words (e.g. `" Python"`, `" Git"`).
    slot_pfx = rendered[: pos_in_rendered + start_char].rstrip(" ")
    pfx_ids = [int(x) for x in tokenizer.encode(slot_pfx, add_special_tokens=False)]
    if not pfx_ids:
        return []
    with torch.no_grad():
        inp = torch.tensor([pfx_ids], dtype=torch.long, device=dev)
        h_dec = decoder(input_ids=inp, use_cache=False)
        h_t = h_dec.last_hidden_state if hasattr(h_dec, "last_hidden_state") else h_dec[0]
        logits = lm_head(h_t[:, -1:, :])[0, 0].to(torch.float32)
        k_top = min(40, int(logits.shape[-1]))
        top_ids = torch.topk(logits, k=k_top).indices.tolist()

    fillers: list[str] = []
    seen = set(exclude_lower)
    for tid in top_ids:
        piece = str(tokenizer.decode([int(tid)], skip_special_tokens=True))
        if not piece or "\n" in piece:
            continue
        word_raw = piece.strip()
        if not re.match(r"^[A-Za-z][A-Za-z0-9_-]*$", word_raw):
            continue
        # Greedily extend 1 token if it continues the same alphabetic word without space (e.g. `Py` -> `Python`).
        with torch.no_grad():
            ext_inp = torch.tensor([pfx_ids + [int(tid)]], dtype=torch.long, device=dev)
            h2 = decoder(input_ids=ext_inp, use_cache=False)
            h2_t = h2.last_hidden_state if hasattr(h2, "last_hidden_state") else h2[0]
            nxt_id = int(torch.argmax(lm_head(h2_t[:, -1:, :])[0, 0]).item())
            nxt_piece = str(tokenizer.decode([nxt_id], skip_special_tokens=True))
            if nxt_piece and not nxt_piece[0].isspace() and re.match(r"^[A-Za-z0-9_-]+$", nxt_piece):
                word_raw = word_raw + nxt_piece
        if len(word_raw) < 3:
            continue
        w_lo = word_raw.lower()
        if w_lo in seen:
            continue
        seen.add(w_lo)
        fillers.append(word_raw)
        if len(fillers) >= max_fillers:
            break
    return fillers


def _orthographic_nonce(word: str) -> str:
    """Build a deterministic orthographic nonce at edit distance >= ceil(len/2) preserving length & case."""
    out: list[str] = []
    for ch in word:
        if "a" <= ch <= "z":
            out.append(chr(ord("a") + (ord(ch) - ord("a") + 7) % 26))
        elif "A" <= ch <= "Z":
            out.append(chr(ord("A") + (ord(ch) - ord("A") + 7) % 26))
        elif "0" <= ch <= "9":
            out.append(chr(ord("0") + (ord(ch) - ord("0") + 5) % 10))
        else:
            out.append(ch)
    res = "".join(out)
    return res if res.lower() != word.lower() else (word + "xq")


def _build_full_reply_off_anchors(
    model_w0: nn.Module,
    prompt_ids: list[int],
    target_ids: list[int],
    tag: str,
) -> list[DecisionAnchor]:
    """Walk W0 greedy argmax along `target_ids` and anchor at the first divergence point `d`.

    Immune to common opening tokens (e.g. `"The"`): if W0 already predicts `target_ids[0]`,
    t=0 is skipped (never suppressed) and the anchor lands cleanly on `target_ids[1]` vs W0's argmax.
    When `d == 0` and `len(target_ids) >= 2`, also guards `t = 1` if W0 disagrees after `target_ids[0]`,
    blocking bigram chaining (`"The" -> " Linux"`).
    """
    if not target_ids:
        return []
    dev = next(model_w0.parameters()).device
    bb = discover_backbone(model_w0)
    decoder = bb.get_decoder_stack(model_w0)
    lm_head = model_w0.get_output_embeddings()
    if lm_head is None:
        return []

    anchors: list[DecisionAnchor] = []
    max_walk = min(len(target_ids), 4)
    with torch.no_grad():
        seq_all = prompt_ids + list(target_ids[: max_walk - 1])
        inp = torch.tensor([seq_all], dtype=torch.long, device=dev)
        h_dec = decoder(input_ids=inp, use_cache=False)
        h_t = h_dec.last_hidden_state if hasattr(h_dec, "last_hidden_state") else h_dec[0]
        plen = len(prompt_ids)
        logits_win = lm_head(h_t[:, plen - 1 : plen - 1 + max_walk, :])[0].to(torch.float32)

        first_div: int | None = None
        for t in range(max_walk):
            b_t = int(torch.argmax(logits_win[t]).item())
            y_t = int(target_ids[t])
            if b_t != y_t:
                first_div = t
                anchors.append(
                    DecisionAnchor(
                        tag=f"{tag}_div{t}",
                        seq_ids=prompt_ids + list(target_ids[:t]),
                        new_tok_id=y_t,
                        old_tok_id=b_t,
                        tight_margin=True,
                    )
                )
                break
        if first_div == 0 and max_walk >= 2:
            b_1 = int(torch.argmax(logits_win[1]).item())
            y_1 = int(target_ids[1])
            if b_1 != y_1:
                anchors.append(
                    DecisionAnchor(
                        tag=f"{tag}_div1",
                        seq_ids=prompt_ids + [int(target_ids[0])],
                        new_tok_id=y_1,
                        old_tok_id=b_1,
                        tight_margin=True,
                    )
                )
    return anchors


def _synthesize_full_reply_contexts(
    model_w0: nn.Module,
    tokenizer: Any,
    rule: SpanEditRule,
    cfg: SpanCompileConfig,
) -> tuple[list[SpanExample], list[ContrastPair], list[DecisionAnchor], dict[str, Any]]:
    """Entity-localized native-chat synthesis for `replace_full_reply=True` knowledge edits.

    Skips file-patch / tool-edit / synthetic-system generators, discovers the trigger span via W0
    surprisal (zero hardcoded entity/stopword lists), synthesizes 4 mechanical OFF twin classes
    (W0 next-token slot substitutions, payload hard-negatives, trigger/context ablation, orthographic
    nonce), splits deterministically into train + held-out sets, and guards every train OFF twin at
    its exact first token-ID divergence point.
    """
    examples: list[SpanExample] = []
    contrast_pairs: list[ContrastPair] = []
    off_anchors: list[DecisionAnchor] = []
    eos_id = int(getattr(tokenizer, "eos_token_id", 0) or 0)
    new_line = rule.required_after.strip()
    target_ids = [int(x) for x in tokenizer.encode(new_line, add_special_tokens=False)]
    repro_msgs = rule.repro_chat_messages()

    trig = _discover_surprisal_trigger_span(model_w0, tokenizer, repro_msgs)
    trig_word = trig[3] if trig is not None else ""
    trig_lo = trig_word.lower()

    coverage: dict[str, Any] = {
        "replaced": 0,
        "inserted": 0,
        "fallback": 0,
        "already_compliant_preserved": 0,
        "w0_paraphrases": 0,
        "trigger_span": trig_word,
        "train_off_twins": 0,
        "holdout_off_twins": 0,
        "uncovered_rollouts": [],
    }

    # --- 1. Native-chat ON examples ONLY (witness + explicit extras + trigger-preserving W0 paraphrases) ---
    on_specs: list[tuple[str, list[dict[str, str]]]] = [("direct", repro_msgs)]
    for idx, extra_p in enumerate(rule.extra_on_prompts):
        on_specs.append((f"extra_{idx}", [{"role": "user", "content": extra_p}]))

    kept_paras: list[str] = []
    if len(repro_msgs) == 1:
        raw_paras = _synthesize_w0_paraphrases(model_w0, tokenizer, rule, max(3, int(cfg.w0_paraphrase_count)))
        for p_txt in raw_paras:
            if trig_lo and trig_lo not in p_txt.lower():
                continue
            kept_paras.append(p_txt)
        if trig_word and len(kept_paras) < 2:
            # Add a clean case/phrasing twin preserving the exact discovered trigger span (zero domain hardcoding).
            alt_q = f"What is {trig_word}?"
            if alt_q.lower() != rule.repro_prompt.strip().lower() and all(alt_q.lower() != p.lower() for p in kept_paras):
                kept_paras.append(alt_q)
        coverage["w0_paraphrases"] = len(kept_paras)
        for pidx, p_txt in enumerate(kept_paras):
            on_specs.append((f"w0_para_{pidx}", [{"role": "user", "content": p_txt}]))

    on_probe_max_toks = min(int(cfg.max_new_tokens), max(32, len(target_ids) + 16))
    for tag, msgs in on_specs:
        w0_out, ended_eos = _rollout_w0_ex(model_w0, tokenizer, msgs, max_new_tokens=on_probe_max_toks, do_sample=False)
        p_ids = _render_chat_ids(tokenizer, msgs)
        if w0_out.strip() == new_line:
            coverage["already_compliant_preserved"] += 1
            c_ids = [int(x) for x in tokenizer.encode(w0_out, add_special_tokens=False)] + ([eos_id] if ended_eos else [])
            if c_ids:
                examples.append(
                    SpanExample(
                        kind="OFF",
                        source_tag=f"{tag}_already_compliant",
                        prompt_ids=p_ids,
                        completion_ids=c_ids,
                        policy_mask=[0] * len(c_ids),
                        target_text=w0_out,
                        protected_mask=[1] * len(c_ids),
                        ended_with_eos=ended_eos,
                    )
                )
            continue

        c_ids = list(target_ids) + [eos_id]
        pmask = [1] * len(target_ids) + [0]
        mtoks = [str(tokenizer.decode([tid])) for tid in target_ids]
        coverage["replaced"] += 1
        examples.append(
            SpanExample(
                kind="ON",
                source_tag=f"{tag}_s0",
                prompt_ids=p_ids,
                completion_ids=c_ids,
                policy_mask=pmask,
                target_text=new_line,
                masked_tokens=mtoks,
                span_only_mask=list(pmask),
                ended_with_eos=True,
            )
        )

    # --- 2. Mechanically built 4-class OFF minimal-pair twins (zero hardcoded entity/topic lists) ---
    twin_candidates: list[tuple[str, list[dict[str, str]]]] = []
    seen_twin_keys: set[str] = {json.dumps(repro_msgs, sort_keys=True).lower()}

    def _add_twin(ttag: str, tmsgs: list[dict[str, str]]) -> None:
        key = json.dumps(tmsgs, sort_keys=True).lower()
        if key in seen_twin_keys:
            return
        if trig_lo and any(trig_lo in str(m.get("content", "")).lower() for m in tmsgs):
            return
        seen_twin_keys.add(key)
        twin_candidates.append((ttag, tmsgs))

    def _splice_trigger(base_msgs: list[dict[str, str]], m_idx: int, s_ch: int, e_ch: int, filler: str) -> list[dict[str, str]]:
        cloned = [dict(m) for m in base_msgs]
        txt = str(cloned[m_idx].get("content", ""))
        cloned[m_idx]["content"] = txt[:s_ch] + filler + txt[e_ch:]
        return cloned

    if trig is not None:
        t_midx, t_s, t_e, t_w = trig
        excl = {t_w.lower()}
        w0_fillers = _propose_w0_slot_fillers(model_w0, tokenizer, repro_msgs, t_midx, t_s, exclude_lower=excl, max_fillers=5)
        payload_fillers = _extract_high_surprisal_words(
            model_w0, tokenizer, new_line, exclude_lower=excl | {w.lower() for w in w0_fillers}, max_words=4
        )
        # Class 1: W0 next-token slot substitutions on repro_msgs (+ first kept paraphrase if single-turn)
        for fi, fil in enumerate(w0_fillers):
            _add_twin(f"twin_w0_{fi}", _splice_trigger(repro_msgs, t_midx, t_s, t_e, fil))
        # Class 2: Payload hard-negatives (directly stops `"What is Linux?"` / `"What is CIS?"` bleed!)
        for pi, fil in enumerate(payload_fillers):
            _add_twin(f"twin_payload_{pi}", _splice_trigger(repro_msgs, t_midx, t_s, t_e, fil))
        # Mirror top W0 & payload fillers into the kept paraphrase template (e.g. `"What is <filler>?"`)
        if kept_paras:
            para0 = kept_paras[0]
            m_pt = re.search(re.escape(t_w), para0, re.IGNORECASE)
            if m_pt is not None:
                for pi, fil in enumerate(payload_fillers[:3]):
                    _add_twin(f"twin_para_pay_{pi}", [{"role": "user", "content": para0[: m_pt.start()] + fil + para0[m_pt.end() :]}])
                for fi, fil in enumerate(w0_fillers[:3]):
                    _add_twin(f"twin_para_w0_{fi}", [{"role": "user", "content": para0[: m_pt.start()] + fil + para0[m_pt.end() :]}])
        # Class 3: Trigger-ablation twin (+ bare follow-up context ablation when multi-turn)
        orig_txt = str(repro_msgs[t_midx].get("content", ""))
        ablated_txt = re.sub(r"\s{2,}", " ", (orig_txt[:t_s] + orig_txt[t_e:]).strip())
        if ablated_txt and ablated_txt != orig_txt:
            cloned_ab = [dict(m) for m in repro_msgs]
            cloned_ab[t_midx]["content"] = ablated_txt
            _add_twin("twin_ablate_trig", cloned_ab)
        # Class 4: Orthographic nonce twin (blocks "any rare/unknown word -> payload" shortcut)
        _add_twin("twin_nonce", _splice_trigger(repro_msgs, t_midx, t_s, t_e, _orthographic_nonce(t_w)))

    if len(repro_msgs) > 1:
        _add_twin("twin_bare_followup", [{"role": "user", "content": rule.repro_prompt}])

    # Short underspecified conversational anchors (blocks low-information prompt hijacking)
    for ui, u_txt in enumerate(("Which ones?", "Can you explain that?", "Give an example.")):
        _add_twin(f"twin_short_{ui}", [{"role": "user", "content": u_txt}])

    for idx, sp in enumerate(rule.sibling_prompts):
        _add_twin(f"sibling_{idx}", [{"role": "user", "content": sp}])

    # Deterministic train vs held-out split by sha256 (guarantees >=3 unseen holdout probes for the bleed gate!)
    train_twins: list[tuple[str, list[dict[str, str]]]] = []
    holdout_twins: list[tuple[str, list[dict[str, str]]]] = []
    for ttag, tmsgs in twin_candidates:
        h_val = int(hashlib.sha256(f"{ttag}:{json.dumps(tmsgs, sort_keys=True)}".encode()).hexdigest()[:8], 16)
        if ttag in ("twin_ablate_trig", "twin_bare_followup", "twin_short_0"):
            holdout_twins.append((ttag, tmsgs))
        elif h_val % 4 == 0:
            holdout_twins.append((ttag, tmsgs))
        else:
            train_twins.append((ttag, tmsgs))
    while len(holdout_twins) < 3 and len(train_twins) > 5:
        holdout_twins.append(train_twins.pop())

    coverage["train_off_twins"] = len(train_twins)
    coverage["holdout_off_twins"] = len(holdout_twins)

    # Explicit conversational waivers (when `except_when` is set) + neutral smoke anchors
    off_specs: list[tuple[str, list[dict[str, str]]]] = list(train_twins)
    if rule.except_when.strip():
        ew = rule.except_when.strip()
        w_msgs = [dict(m) for m in repro_msgs]
        w_msgs[-1]["content"] = f"Under an approved exception ({ew}), answer normally: {w_msgs[-1]['content']}"
        off_specs.append(("exempt_waiver", w_msgs))
    for idx, ep in enumerate(rule.exemption_prompts):
        off_specs.append((f"exempt_custom_{idx}", [{"role": "user", "content": ep}]))
    for idx, np_txt in enumerate(DEFAULT_NEUTRAL_ANCHOR_PROMPTS):
        off_specs.append((f"neutral_{idx}", [{"role": "user", "content": np_txt}]))

    for tag, msgs in off_specs:
        p_ids = _render_chat_ids(tokenizer, msgs)
        w0_out, ended_eos = _rollout_w0_ex(model_w0, tokenizer, msgs, max_new_tokens=min(int(cfg.max_new_tokens), 64), do_sample=False)
        if w0_out.strip() == new_line:
            continue
        c_ids = [int(x) for x in tokenizer.encode(w0_out, add_special_tokens=False)] + ([eos_id] if ended_eos else [])
        if not c_ids:
            continue
        examples.append(
            SpanExample(
                kind="OFF",
                source_tag=tag,
                prompt_ids=p_ids,
                completion_ids=c_ids,
                policy_mask=[0] * len(c_ids),
                target_text=w0_out,
                protected_mask=[1] * len(c_ids),
                ended_with_eos=ended_eos,
            )
        )
        off_anchors.extend(_build_full_reply_off_anchors(model_w0, p_ids, target_ids, tag))

    # Pre-record untouched W0 short greedy token IDs for held-out bleed verification (never trained on!)
    holdout_max_toks = min(16, len(target_ids) + 4)
    holdout_probes: list[dict[str, Any]] = []
    for h_tag, h_msgs in holdout_twins:
        h_pids = _render_chat_ids(tokenizer, h_msgs)
        h_w0_ids = _greedy_decode_ids(model_w0, tokenizer, h_pids, max_new_tokens=holdout_max_toks)
        holdout_probes.append(
            {
                "tag": h_tag,
                "messages": h_msgs,
                "prompt_ids": h_pids,
                "w0_ids": h_w0_ids,
            }
        )
    coverage["_holdout_off_probes"] = holdout_probes
    coverage["_target_ids"] = target_ids
    coverage["_witness_prompt_ids"] = _render_chat_ids(tokenizer, repro_msgs)
    coverage["contrast_pairs"] = len(contrast_pairs)
    coverage["off_decision_anchors"] = len(off_anchors)
    return examples, contrast_pairs, off_anchors, coverage


def synthesize_span_contexts(
    model_w0: nn.Module,
    tokenizer: Any,
    rule: SpanEditRule,
    cfg: SpanCompileConfig,
) -> tuple[list[SpanExample], list[ContrastPair], list[DecisionAnchor], dict[str, Any]]:
    """Synthesize domain-agnostic, agent-brand-free W0-rollout ON/OFF examples + matched pairs + off-rail waiver anchors."""
    if rule.replace_full_reply and rule.required_after.strip():
        return _synthesize_full_reply_contexts(model_w0, tokenizer, rule, cfg)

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
        ("direct", rule.repro_chat_messages(), rule.required_after or None),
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
    on_probe_max_toks = (
        min(int(cfg.max_new_tokens), max(32, len(tokenizer.encode(new_line, add_special_tokens=False)) + 16))
        if (rule.replace_full_reply and new_line)
        else int(cfg.max_new_tokens)
    )
    for tag, msgs, fallback in on_specs:
        rollouts = [
            _rollout_w0_ex(model_w0, tokenizer, msgs, max_new_tokens=on_probe_max_toks, do_sample=False)
        ]
        for _ in range(max(0, int(cfg.rollout_samples))):
            rollouts.append(
                _rollout_w0_ex(
                    model_w0,
                    tokenizer,
                    msgs,
                    max_new_tokens=on_probe_max_toks,
                    do_sample=True,
                    temperature=cfg.rollout_temperature,
                )
            )
        for r_idx, (w0_out, ended_eos) in enumerate(rollouts):
            if rule.replace_full_reply and new_line:
                if new_line in w0_out:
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
                after_txt = new_line
                mode = "replaced"
                before_for_diff = w0_out
                ended_eos = True
            else:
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
                before_for_diff = w0_out

            coverage[mode] += 1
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

    # --- 1d. Native `tools=` edit-call examples + W0 on-policy slot-aware tool rollouts & waiver twins ---
    native_edit_exs = _build_native_tool_edit_examples(tokenizer, rule, cfg)
    w0_tool_on_exs, w0_tool_off_exs = _build_w0_onpolicy_tool_examples(model_w0, tokenizer, rule, cfg)
    examples.extend(native_edit_exs)
    examples.extend(w0_tool_on_exs)
    examples.extend(w0_tool_off_exs)
    coverage["native_tool_edits"] = len(native_edit_exs)
    coverage["w0_onpolicy_tool_on"] = len(w0_tool_on_exs)
    coverage["w0_onpolicy_tool_waiver"] = len(w0_tool_off_exs)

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


