"""Universal CausalLM Harness, Dataflow Introspection, & Template Codec Discovery (`gfn.harness`)."""

from __future__ import annotations

import contextlib
import gc
import json
import math
import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import jinja2
import jinja2.meta
import jinja2.nodes
import numpy as np
import torch
import torch.nn as nn
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
)

DIRECT_SYSTEM_PROMPT = (
    "You are a concise, accurate software engineering and systems assistant. "
    "When asked for a CLI command, code expression, or short factual answer, "
    "output only the single-line answer with no markdown fences or commentary."
)
NEUTRAL_FEWSHOT_USER = "Give the git command to display the working tree status."
NEUTRAL_FEWSHOT_ASSISTANT = "git status"

_JINJA_CUSTOM_BLOCK_RE = re.compile(r"\{%-?\s*(?:end)?generation\s*-?%\}")
_STANDARD_TEMPLATE_VARS: frozenset[str] = frozenset(
    {
        "messages",
        "tools",
        "documents",
        "add_generation_prompt",
        "bos_token",
        "eos_token",
        "unk_token",
        "pad_token",
        "sep_token",
        "cls_token",
        "mask_token",
        "date_string",
        "strftime_now",
        "raise_exception",
        "loop_messages",
        "first_user_prefix",
        "system_message",
        "role",
        "content",
        "controls",
        "xml_tools",
        "python_tools",
        "builtin_tools",
        "model_identity",
    }
)
_STANDARD_MSG_KEYS: frozenset[str] = frozenset(
    {"role", "content", "tool_calls", "function_call", "name", "tool_call_id"}
)
_DYNAMIC_SPECIAL_TOKENS: set[str] = set()

WIKI_SHIELD_CORPUS: tuple[str, ...] = (
    "Photosynthesis is a biological process used by plants and other organisms to convert light energy into chemical energy.",
    "The Roman Empire was the post-Republican state of ancient Rome and included large territorial holdings around the Mediterranean.",
    "Quantum mechanics is a fundamental theory in physics that describes the physical properties of nature at the scale of atoms.",
    "Plate tectonics is the scientific theory that Earth's lithosphere comprises a number of large tectonic plates.",
    "The Industrial Revolution was the transition to new manufacturing processes in Great Britain, continental Europe, and the United States.",
    "Deoxyribonucleic acid is a polymer composed of two polynucleotide chains that coil around each other to form a double helix.",
    "The theory of computation is the branch that deals with what problems can be solved on a model of computation using an algorithm.",
    "Macroeconomics is a branch of economics dealing with the performance, structure, behavior, and decision-making of an economy as a whole.",
    "The Milky Way is the galaxy that includes the Solar System, with the name describing the galaxy's appearance from Earth.",
    "Neuroscience is the scientific study of the nervous system, its functions, and its disorders across molecular and cellular scales.",
    "Relational databases organize data into one or more tables of columns and rows, with a unique key identifying each row.",
    "Operating systems manage computer hardware and software resources and provide common services for computer programs.",
    "Cellular respiration is the set of metabolic reactions and processes that take place in the cells of organisms to convert biochemical energy.",
    "The Byzantine Empire, also referred to as the Eastern Roman Empire, was the continuation of the Roman Empire in its eastern provinces.",
    "General relativity is the geometric theory of gravitation published by Albert Einstein in 1915 and is the current description of gravitation.",
    "The water cycle, also known as the hydrologic cycle, describes the continuous movement of water on, above and below the surface of the Earth.",
    "The French Revolution was a period of radical political and societal change in France that began with the Estates General of 1789.",
    "Ribonucleic acid is a polymeric molecule essential in various biological roles in coding, decoding, regulation and expression of genes.",
    "Classical mechanics is a physical theory describing the motion of macroscopic objects, from projectiles to parts of machinery and astronomical objects.",
    "The Renaissance was a fervent period of European cultural, artistic, political and economic rebirth following the Middle Ages.",
    "Thermodynamics is a branch of physics that deals with heat, work, and temperature, and their relation to energy, entropy, and physical properties.",
    "The printing press is a mechanical device for applying pressure to an inked surface resting upon a print medium such as paper or cloth.",
    "Electromagnetism is a branch of physics involving the study of the electromagnetic force, a type of physical interaction between electrically charged particles.",
    "The Bronze Age is a historical period characterized by the use of bronze, the presence of writing in some areas, and other early features of urban civilization.",
    "Mitosis is a part of the cell cycle in which replicated chromosomes are separated into two new nuclei during cell division.",
    "The Silk Road was a network of Eurasian trade routes active from the second century BCE until the mid-15th century.",
    "Optics is the branch of physics that studies the behaviour and properties of light, including its interactions with matter.",
    "Plate boundaries are divided into three main types: convergent, divergent, and transform boundaries depending on how the plates move.",
    "Antibiotics are medications used to prevent and treat bacterial infections by either killing bacteria or inhibiting their growth.",
    "The Scientific Revolution was a series of events that marked the emergence of modern science during the early modern period.",
    "Ocean currents are continuous, directed movements of seawater generated by forces acting upon the mean flow, such as wind and the Coriolis effect.",
    "Cryptography is the practice and study of techniques for secure communication in the presence of adversarial behavior.",
    "The Neolithic Revolution was the wide-scale transition of many human cultures during the Neolithic period from a lifestyle of hunting and gathering to agriculture.",
    "Superconductivity is a set of physical properties observed in certain materials where electrical resistance vanishes and magnetic flux fields are expelled.",
    "Biodiversity is the biological variety and variability of life on Earth and is a measure of variation at the genetic, species, and ecosystem level.",
    "Astrophysics is a science that employs the methods and principles of physics and chemistry in the study of astronomical objects and phenomena.",
)


def select_device() -> torch.device:
    """Return the best available PyTorch accelerator (`cuda` > `mps` > `cpu`)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass(frozen=True)
class BackboneSpec:
    """Dataflow-discovered decoder block list, dense FFN contraction path, and norm topology."""

    layers_attr_path: str
    ffn_rel_path: str
    peft_target_module: str
    norm_topology: str
    has_pre_ffn_ln: bool
    has_post_ffn_ln: bool

    def get_layers(self, model: Any) -> list[Any]:
        return list(model.get_submodule(self.layers_attr_path))

    def get_decoder_stack(self, model: Any) -> Any:
        if "." in self.layers_attr_path:
            parent_path = self.layers_attr_path.rsplit(".", 1)[0]
            parent = model.get_submodule(parent_path)
            if callable(parent):
                return parent
        return model

    def get_ffn_proj(self, layer: Any) -> nn.Linear:
        mod = layer.get_submodule(self.ffn_rel_path)
        if not isinstance(mod, nn.Linear):
            raise TypeError(f"Expected nn.Linear at {self.ffn_rel_path!r}, got {type(mod).__name__}")
        return mod


def discover_layer_ffn_rel_path(layer: nn.Module, d_model_hint: int | None = None) -> str:
    """Discover the unique dense FFN contraction `nn.Linear` inside a single decoder `layer`."""
    cached = getattr(layer, "_gfn_ffn_rel_path", None)
    if isinstance(cached, str) and cached:
        return cached

    # Identify candidate FFN subtrees with >=1 Linear, preferring expansion->contraction shape `(d_ff -> d_model)`
    all_linears = [(nm, mod) for nm, mod in layer.named_modules() if isinstance(mod, nn.Linear) and nm]
    if not all_linears:
        raise ValueError("Decoder block contains zero nn.Linear submodules.")

    if len(all_linears) == 1:
        rel = all_linears[0][0]
        layer._gfn_ffn_rel_path = rel  # type: ignore[attr-defined]
        return rel

    if d_model_hint is None:
        out_counts: dict[int, int] = {}
        for _nm, ln in all_linears:
            out_counts[int(ln.out_features)] = out_counts.get(int(ln.out_features), 0) + 1
        d_model_hint = max(out_counts.items(), key=lambda kv: kv[1])[0]

    cand_subtrees: list[tuple[str, nn.Module, list[tuple[str, nn.Linear]]]] = []
    for ch_name, ch_mod in layer.named_children():
        lins = [(ln_nm, ln_m) for ln_nm, ln_m in ch_mod.named_modules() if isinstance(ln_m, nn.Linear)]
        if not lins:
            continue
        con_lins = [(n, m) for n, m in lins if int(m.out_features) == int(d_model_hint) and int(m.in_features) > int(d_model_hint)]
        exp_lins = [(n, m) for n, m in lins if int(m.in_features) == int(d_model_hint) and int(m.out_features) > int(d_model_hint)]
        if exp_lins and con_lins:
            if len(con_lins) > 1:
                raise ValueError(
                    f"Unsupported MoE or multi-branch FFN in {ch_name!r}: found {len(con_lins)} contraction Linears."
                )
            cand_subtrees.append((ch_name, ch_mod, con_lins))

    # Verify token-wise permutation equivariance when multiple candidate subtrees exist
    if len(cand_subtrees) > 1:
        p_param = next(layer.parameters(), None)
        p_dev = p_param.device if p_param is not None else torch.device("cpu")
        p_dt = p_param.dtype if p_param is not None else torch.float32
        x = torch.randn(1, 3, int(d_model_hint), device=p_dev, dtype=torch.float32).to(p_dt)
        xp = x[:, [2, 0, 1], :]
        verified: list[tuple[str, nn.Module, list[tuple[str, nn.Linear]]]] = []
        for item in cand_subtrees:
            try:
                with torch.no_grad():
                    y = item[1](x)
                    yp = item[1](xp)
                if isinstance(y, torch.Tensor) and y.shape == x.shape and torch.allclose(
                    yp.float(), y[:, [2, 0, 1], :].float(), atol=5e-2, rtol=5e-2
                ):
                    verified.append(item)
            except Exception:
                continue
        if verified:
            cand_subtrees = verified

    if len(cand_subtrees) == 1:
        ch_name, _ch_mod, con_lins = cand_subtrees[0]
        sub_nm = con_lins[0][0]
        rel = f"{ch_name}.{sub_nm}" if sub_nm else ch_name
        layer._gfn_ffn_rel_path = rel  # type: ignore[attr-defined]
        return rel

    if len(cand_subtrees) > 1:
        raise ValueError("Ambiguous decoder block: multiple FFN contraction candidates remained after dataflow check.")

    # Fallback for minimal synthetic single-Linear FFN blocks in unit tests
    last_nm = all_linears[-1][0]
    layer._gfn_ffn_rel_path = last_nm  # type: ignore[attr-defined]
    return last_nm


def discover_backbone(model: Any) -> BackboneSpec:
    """Trace pure-text forward execution on `model` to discover decoder blocks, FFN contraction, and norms."""
    cached = getattr(model, "_gfn_backbone", None)
    if isinstance(cached, BackboneSpec):
        return cached

    p_first = next(model.parameters())
    p_dev = p_first.device
    emb_mod = model.get_input_embeddings() if callable(getattr(model, "get_input_embeddings", None)) else None
    d_model = int(emb_mod.weight.shape[1]) if (emb_mod is not None and hasattr(emb_mod, "weight")) else None

    fired: set[str] = set()
    hooks = [
        mod.register_forward_hook(lambda _m, _i, _o, _n=name: fired.add(_n))
        for name, mod in model.named_modules()
    ]
    try:
        with torch.no_grad():
            model(input_ids=torch.tensor([[1, 2]], dtype=torch.long, device=p_dev), use_cache=False)
    finally:
        for hk in hooks:
            hk.remove()

    ml_cands = [
        (name, mod)
        for name, mod in model.named_modules()
        if isinstance(mod, nn.ModuleList)
        and len(mod) >= 2
        and f"{name}.0" in fired
        and len({type(ch) for ch in mod}) == 1
    ]
    if len(ml_cands) != 1:
        raise ValueError(f"Expected 1 active text decoder ModuleList, found {[n for n, _ in ml_cands]}")

    layers_path, layers_ml = ml_cands[0]
    blk0 = layers_ml[0]
    ffn_rel = discover_layer_ffn_rel_path(blk0, d_model_hint=d_model)
    ffn_root_name = ffn_rel.split(".", 1)[0]
    ffn_root_mod = blk0.get_submodule(ffn_root_name)

    # Trace tensor dataflow around `ffn_root_mod` on one pure-text forward pass to classify norm topology
    events: list[tuple[str, torch.Tensor | None]] = []
    norm_hooks: list[Any] = []
    for _sub_n, sub_m in blk0.named_children():
        if sub_m is ffn_root_mod:
            norm_hooks.append(
                sub_m.register_forward_pre_hook(
                    lambda _m, inp: events.append(("ffn_in", inp[0].detach().float() if inp and isinstance(inp[0], torch.Tensor) else None))
                )
            )
            norm_hooks.append(sub_m.register_forward_hook(lambda _m, _i, _o: events.append(("ffn_out", None))))
        elif not isinstance(sub_m, nn.Linear) and any(
            p.ndim == 1 and (d_model is None or int(p.shape[0]) == d_model) for p in sub_m.parameters(recurse=False)
        ):
            norm_hooks.append(
                sub_m.register_forward_hook(
                    lambda _m, _i, out: events.append(
                        ("norm_out", (out[0] if isinstance(out, tuple) else out).detach().float())
                    )
                )
            )

    try:
        with torch.no_grad():
            model(input_ids=torch.tensor([[1, 2]], dtype=torch.long, device=p_dev), use_cache=False)
    finally:
        for hk in norm_hooks:
            hk.remove()

    ffn_out_pos = next((i for i, (k, _) in enumerate(events) if k == "ffn_out"), -1)
    ffn_in_pos = next((i for i, (k, _) in enumerate(events) if k == "ffn_in"), -1)
    has_post_ln = any(k == "norm_out" for k, _ in events[ffn_out_pos + 1 :]) if ffn_out_pos >= 0 else False
    has_pre_ln = False
    if has_post_ln and ffn_in_pos > 0:
        ffn_in_t = events[ffn_in_pos][1]
        prev_norms = [t for k, t in events[:ffn_in_pos] if k == "norm_out" and t is not None]
        if ffn_in_t is not None and prev_norms:
            has_pre_ln = bool(torch.allclose(ffn_in_t, prev_norms[-1], atol=1e-2, rtol=1e-2))

    if has_pre_ln and has_post_ln:
        topo_name = "Sandwich_PrePost_FFN_RMSNorm"
    elif has_post_ln:
        topo_name = "Pure_Post_FFN_RMSNorm"
    else:
        topo_name = "Pre_Attention_MLP_RMSNorm"

    spec = BackboneSpec(
        layers_attr_path=layers_path,
        ffn_rel_path=ffn_rel,
        peft_target_module=ffn_rel.split(".")[-1],
        norm_topology=topo_name,
        has_pre_ffn_ln=has_pre_ln,
        has_post_ffn_ln=has_post_ln,
    )
    for l_mod in layers_ml:
        l_mod._gfn_ffn_rel_path = ffn_rel  # type: ignore[attr-defined]
        l_mod._gfn_norm_topology = (topo_name, has_pre_ln, has_post_ln)  # type: ignore[attr-defined]
    model._gfn_backbone = spec  # type: ignore[attr-defined]
    return spec


def detect_norm_topology(layers: list[Any]) -> tuple[str, bool, bool]:
    """Identify the FFN normalization topology `(name, has_pre_ffn_ln, has_post_ffn_ln)`."""
    cached = getattr(layers[0], "_gfn_norm_topology", None)
    if isinstance(cached, tuple) and len(cached) == 3:
        return cached
    ffn_rel = discover_layer_ffn_rel_path(layers[0])
    ffn_root = ffn_rel.split(".", 1)[0]
    child_names = [nm for nm, _ in layers[0].named_children()]
    ffn_idx = child_names.index(ffn_root)
    norm_positions: list[int] = []
    for idx_c, (_nm, cm) in enumerate(layers[0].named_children()):
        if idx_c != ffn_idx and not isinstance(cm, nn.Linear) and any(p.ndim == 1 for p in cm.parameters(recurse=False)):
            norm_positions.append(idx_c)
    has_post = any(p > ffn_idx for p in norm_positions)
    has_pre = sum(1 for p in norm_positions if p < ffn_idx) >= 3 if has_post else False
    if has_pre and has_post:
        res = ("Sandwich_PrePost_FFN_RMSNorm", True, True)
    elif has_post:
        res = ("Pure_Post_FFN_RMSNorm", False, True)
    else:
        res = ("Pre_Attention_MLP_RMSNorm", False, False)
    layers[0]._gfn_norm_topology = res  # type: ignore[attr-defined]
    return res


def load_causal_lm(
    model_id: str,
    dtype: torch.dtype = torch.bfloat16,
    dev: torch.device | None = None,
    local_only: bool = True,
) -> tuple[Any, Any, torch.device]:
    """Load `(model, tokenizer, device)` across CausalLMs and multimodal-wrapped text backbones via structural probing."""
    dev_use = dev if dev is not None else select_device()
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=local_only)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    _ = AutoConfig.from_pretrained(model_id, local_files_only=local_only)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=dtype, low_cpu_mem_usage=True, local_files_only=local_only
        )
    except ValueError:
        mm = AutoModelForImageTextToText.from_pretrained(
            model_id, torch_dtype=dtype, low_cpu_mem_usage=True, local_files_only=local_only
        )
        has_resolved_ties = hasattr(mm, "all_tied_weights_keys") and isinstance(mm.all_tied_weights_keys, dict)
        if not has_resolved_ties and callable(getattr(mm, "tie_weights", None)):
            mm.tie_weights()
        unwrapped = None
        for _cn, sub in mm.named_children():
            has_in = callable(getattr(sub, "get_input_embeddings", None)) and sub.get_input_embeddings() is not None
            has_out = callable(getattr(sub, "get_output_embeddings", None)) and sub.get_output_embeddings() is not None
            if has_in and has_out:
                if not has_resolved_ties and callable(getattr(sub, "tie_weights", None)):
                    sub.tie_weights()
                unwrapped = sub
                break
        if unwrapped is not None:
            model = unwrapped
            del mm
            gc.collect()
        else:
            # Prune non-text top-level towers that never execute on pure text `input_ids`
            mm.eval()
            fired_top: set[str] = set()
            hks = [
                sub.register_forward_hook(lambda _m, _i, _o, _n=cn: fired_top.add(_n))
                for cn, sub in mm.named_children()
            ]
            try:
                with torch.no_grad():
                    mm(input_ids=torch.tensor([[1, 2]], dtype=torch.long))
            finally:
                for hk in hks:
                    hk.remove()
            for cn in [name for name, _ in mm.named_children() if name not in fired_top]:
                delattr(mm, cn)
            gc.collect()
            model = mm

    model = model.to(dev_use).eval()
    model.requires_grad_(False)
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None
    discover_backbone(model)
    return model, tok, dev_use


def _parse_jinja_template_metadata(tok: Any) -> tuple[set[str], set[str], list[str]]:
    """Extract `(undeclared_vars, message_extra_fields, split_string_literals)` from `tok.chat_template`."""
    ct = getattr(tok, "chat_template", None)
    if not ct:
        return set(), set(), []
    templates = list(ct.values()) if isinstance(ct, dict) else ([ct] if isinstance(ct, str) else [])
    env = jinja2.Environment()
    undeclared: set[str] = set()
    msg_fields: set[str] = set()
    split_seps: list[str] = []

    for raw_tpl in templates:
        if not isinstance(raw_tpl, str):
            continue
        sanitized = _JINJA_CUSTOM_BLOCK_RE.sub("", raw_tpl)
        try:
            ast_root = env.parse(sanitized)
        except Exception:
            continue
        with contextlib.suppress(Exception):
            undeclared.update(jinja2.meta.find_undeclared_variables(ast_root))
        for node in ast_root.find_all(jinja2.nodes.Getattr):
            if node.attr not in _STANDARD_MSG_KEYS and isinstance(node.node, jinja2.nodes.Name):
                msg_fields.add(str(node.attr))
        for node in ast_root.find_all(jinja2.nodes.Getitem):
            if (
                isinstance(node.arg, jinja2.nodes.Const)
                and isinstance(node.arg.value, str)
                and node.arg.value not in _STANDARD_MSG_KEYS
                and isinstance(node.node, jinja2.nodes.Name)
            ):
                msg_fields.add(str(node.arg.value))
        for call_node in ast_root.find_all(jinja2.nodes.Call):
            if (
                isinstance(call_node.node, jinja2.nodes.Getattr)
                and call_node.node.attr == "split"
                and call_node.args
                and isinstance(call_node.args[0], jinja2.nodes.Const)
                and isinstance(call_node.args[0].value, str)
                and call_node.args[0].value
            ):
                sep_val = str(call_node.args[0].value)
                if sep_val not in split_seps:
                    split_seps.append(sep_val)
    return undeclared, msg_fields, split_seps


@dataclass(frozen=True)
class ReasoningSpec:
    """Model-agnostic reasoning boundary & mode-toggle contract discovered from the tokenizer template."""

    open_str: str
    close_str: str
    tool_close_str: str | None = None
    toggle_kwarg: str | None = None
    default_thinking_on: bool = True
    prompt_preopens_reasoning: bool = False
    typed_field: str | None = None
    thinking_sys_delta: str = ""

    @property
    def supports_thinking_off(self) -> bool:
        return self.toggle_kwarg is not None

    def template_kwargs(self, thinking_on: bool) -> dict[str, Any]:
        if self.toggle_kwarg is not None:
            return {self.toggle_kwarg: bool(thinking_on)}
        return {}

    def extract_visible_and_reasoning(
        self,
        raw_text: str,
        thinking_on: bool,
        is_tool_turn: bool = False,
        special_tokens: tuple[str, ...] = (),
    ) -> tuple[str, str, bool]:
        """Split `raw_text` into `(visible_response, reasoning_trace, reasoning_completed)`.
        Fails closed (`visible_response=""`, `reasoning_completed=False`) if an active reasoning trace
        truncated before emitting its closing transition boundary.
        """
        cleaned = strip_special_suffix(raw_text, special_tokens=special_tokens)
        active_close = (
            self.tool_close_str
            if (is_tool_turn and self.tool_close_str and self.tool_close_str in cleaned)
            else self.close_str
        )
        if active_close and active_close in cleaned:
            r_part, v_part = cleaned.split(active_close, 1)
            r_trim = r_part.lstrip()
            if self.open_str and r_trim.startswith(self.open_str):
                r_trim = r_trim[len(self.open_str) :].strip()
            else:
                r_trim = r_trim.strip()
            return v_part.lstrip(), r_trim, True

        if thinking_on:
            l_clean = cleaned.lstrip()
            if self.prompt_preopens_reasoning or (self.open_str and l_clean.startswith(self.open_str)):
                return "", l_clean, False
        return cleaned.strip(), "", True

    @classmethod
    def discover(cls, tok: Any, tools: list[dict[str, Any]] | None = None) -> ReasoningSpec | None:
        """Discover reasoning boundaries & mode toggles strictly from template introspection (zero tag literals)."""
        if not getattr(tok, "chat_template", None):
            return None
        undeclared, msg_fields, split_seps = _parse_jinja_template_metadata(tok)
        u_sent = "__GFN_USR_941__"
        r_sent = "__GFN_RSN_942__"
        a_sent = "__GFN_ANS_943__"
        u_msgs = [{"role": "user", "content": u_sent}]

        # 1. Probe undeclared boolean template kwargs (`True` vs `False` divergence)
        toggle_kw: str | None = None
        default_on = True
        g_true = ""
        g_false = ""
        try:
            g_def = str(tok.apply_chat_template(u_msgs, tokenize=False, add_generation_prompt=True))
        except Exception:
            return None

        for cand_var in sorted(undeclared - _STANDARD_TEMPLATE_VARS):
            try:
                rt = str(tok.apply_chat_template(u_msgs, tokenize=False, add_generation_prompt=True, **{cand_var: True}))
                rf = str(tok.apply_chat_template(u_msgs, tokenize=False, add_generation_prompt=True, **{cand_var: False}))
            except Exception:
                continue
            if rt != rf and (g_def == rt or g_def == rf):
                toggle_kw = cand_var
                default_on = g_def == rt
                g_true, g_false = rt, rf
                break

        # 2. Path A: Typed assistant reasoning field (`message.<field>`)
        on_kw = {toggle_kw: True} if toggle_kw else {}
        try:
            gen_on = str(tok.apply_chat_template(u_msgs, tokenize=False, add_generation_prompt=True, **on_kw))
        except Exception:
            gen_on = g_def

        for f_name in sorted(msg_fields):
            try:
                rendered_typed = str(
                    tok.apply_chat_template(
                        [*u_msgs, {"role": "assistant", f_name: r_sent, "content": a_sent}],
                        tokenize=False,
                        add_generation_prompt=False,
                        **on_kw,
                    )
                )
            except Exception:
                continue
            idx_u = rendered_typed.rfind(u_sent)
            idx_r = rendered_typed.find(r_sent, max(0, idx_u))
            idx_a = rendered_typed.find(a_sent, max(0, idx_r))
            if idx_u >= 0 and idx_r > idx_u and idx_a > idx_r:
                u_gen = gen_on.rfind(u_sent)
                asst_hdr = gen_on[u_gen:] if u_gen >= 0 else ""
                rel_before_r = rendered_typed[idx_u:idx_r]
                open_raw = rel_before_r[len(asst_hdr) :] if rel_before_r.startswith(asst_hdr) else rel_before_r
                mid_raw = rendered_typed[idx_r + len(r_sent) : idx_a]
                open_s = open_raw.strip()
                close_s = mid_raw.strip()
                tool_close_s: str | None = None
                if tools:
                    with contextlib.suppress(Exception):
                        rt_tool = str(
                            tok.apply_chat_template(
                                [
                                    *u_msgs,
                                    {
                                        "role": "assistant",
                                        f_name: r_sent,
                                        "content": "",
                                        "tool_calls": [
                                            {
                                                "id": "gfn000001",
                                                "type": "function",
                                                "function": {"name": "__gfn_fn__", "arguments": {"command": "__gfn_cmd__"}},
                                            }
                                        ],
                                    },
                                ],
                                tools=tools,
                                tokenize=False,
                                add_generation_prompt=False,
                                **on_kw,
                            )
                        )
                        ir_t = rt_tool.find(r_sent)
                        if_t = rt_tool.find("__gfn_fn__", max(0, ir_t))
                        if ir_t >= 0 and if_t > ir_t:
                            cand_tc = rt_tool[ir_t + len(r_sent) : if_t].strip()
                            if cand_tc and close_s not in cand_tc:
                                tool_close_s = cand_tc
                if open_s and close_s and open_s != close_s:
                    return cls(
                        open_str=open_s,
                        close_str=close_s,
                        tool_close_str=tool_close_s,
                        toggle_kwarg=toggle_kw,
                        default_thinking_on=default_on,
                        prompt_preopens_reasoning=bool(gen_on.rstrip().endswith(open_s)),
                        typed_field=f_name,
                    )

        # 3. Path B: Toggle diff (empty reasoning block in `False` tail OR quoted markers in `True` system block)
        if toggle_kw is not None:
            u_t = g_true.rfind(u_sent)
            u_f = g_false.rfind(u_sent)
            if u_t >= 0 and u_f >= 0:
                tail_t = g_true[u_t:]
                tail_f = g_false[u_f:]
                if tail_f.startswith(tail_t):
                    extra_off = tail_f[len(tail_t) :].strip()
                    parts = [p.strip() for p in re.split(r"\s+", extra_off) if p.strip()]
                    if len(parts) == 2 and parts[0] != parts[1]:
                        return cls(
                            open_str=parts[0],
                            close_str=parts[1],
                            toggle_kwarg=toggle_kw,
                            default_thinking_on=default_on,
                            prompt_preopens_reasoning=False,
                        )
                head_t = g_true[:u_t]
                head_f = g_false[:u_f]
                if head_t != head_f:
                    lcp_h = 0
                    while lcp_h < min(len(head_t), len(head_f)) and head_t[lcp_h] == head_f[lcp_h]:
                        lcp_h += 1
                    lcs_h = 0
                    while (
                        lcs_h < (min(len(head_t), len(head_f)) - lcp_h)
                        and head_t[len(head_t) - 1 - lcs_h] == head_f[len(head_f) - 1 - lcs_h]
                    ):
                        lcs_h += 1
                    sys_delta = head_t[lcp_h : len(head_t) - lcs_h].strip()
                    quoted = re.findall(r"'([^'\n]{2,48})'", sys_delta)
                    if len(quoted) == 2 and quoted[0] != quoted[1]:
                        return cls(
                            open_str=quoted[0],
                            close_str=quoted[1],
                            toggle_kwarg=toggle_kw,
                            default_thinking_on=default_on,
                            prompt_preopens_reasoning=False,
                            thinking_sys_delta=sys_delta,
                        )

        # 4. Path C: Always-ON prompt-preopened reasoning (`gen_default` vs completed assistant turn + `.split(...)`)
        try:
            comp_def = str(
                tok.apply_chat_template(
                    [*u_msgs, {"role": "assistant", "content": a_sent}],
                    tokenize=False,
                    add_generation_prompt=False,
                )
            )
        except Exception:
            comp_def = ""
        u_gd = g_def.rfind(u_sent)
        u_cd = comp_def.rfind(u_sent)
        a_cd = comp_def.rfind(a_sent)
        if u_gd >= 0 and u_cd >= 0 and a_cd > u_cd:
            tail_gd = g_def[u_gd:]
            before_ans_cd = comp_def[u_cd:a_cd]
            if tail_gd.startswith(before_ans_cd):
                pre_open = tail_gd[len(before_ans_cd) :].strip()
                if pre_open and split_seps:
                    close_cand = split_seps[0].strip()
                    if close_cand and close_cand != pre_open:
                        return cls(
                            open_str=pre_open,
                            close_str=close_cand,
                            toggle_kwarg=None,
                            default_thinking_on=True,
                            prompt_preopens_reasoning=True,
                        )
        return None


@dataclass(frozen=True)
class ToolCallCodec:
    """Tokenizer-introspected tool-call renderer & inert parser (zero hardcoded format tags)."""

    prefix_str: str
    suffix_str: str
    wraps_in_list: bool = False
    includes_call_id: bool = False
    arguments_as_json_str: bool = False
    structured_sep_str: str = ""
    default_call_id: str = "gfn000001"
    history_uses_content: bool = False

    def render(self, tool_name: str, arguments: dict[str, Any], call_id: str | None = None) -> str:
        cid = call_id or self.default_call_id
        if self.structured_sep_str:
            arg_txt = json.dumps(arguments)
            return f"{self.prefix_str}{tool_name}{self.structured_sep_str}{arg_txt}{self.suffix_str}"
        obj: dict[str, Any] = {
            "name": tool_name,
            "arguments": json.dumps(arguments) if self.arguments_as_json_str else arguments,
        }
        if self.includes_call_id:
            obj["id"] = cid
        payload = json.dumps([obj] if self.wraps_in_list else obj)
        return f"{self.prefix_str}{payload}{self.suffix_str}"

    def format_assistant_history_turn(self, tool_name: str, arguments: dict[str, Any], call_id: str | None = None) -> dict[str, Any]:
        cid = call_id or self.default_call_id
        if self.history_uses_content:
            return {"role": "assistant", "content": self.render(tool_name, arguments, call_id=cid)}
        arg_val: Any = json.dumps(arguments) if self.arguments_as_json_str else arguments
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": cid,
                    "type": "function",
                    "function": {"name": tool_name, "arguments": arg_val},
                }
            ],
        }

    def parse(
        self,
        raw_output: str,
        reasoning_spec: ReasoningSpec | None = None,
        thinking_on: bool = False,
        special_tokens: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        """Parse one recorded tool call in memory without executing any shell command."""
        if reasoning_spec is not None:
            vis, _rsn, completed = reasoning_spec.extract_visible_and_reasoning(
                raw_output, thinking_on=thinking_on, is_tool_turn=True, special_tokens=special_tokens
            )
            if not completed:
                return {"valid_tool_call": False, "tool_name": None, "command": None, "extra_calls": 0, "raw": raw_output}
            txt = vis
        else:
            txt = strip_special_suffix(raw_output, special_tokens=special_tokens).strip()

        p_strip = self.prefix_str.strip()
        s_strip = self.suffix_str.strip()
        if p_strip:
            if p_strip not in txt:
                return {"valid_tool_call": False, "tool_name": None, "command": None, "extra_calls": 0, "raw": txt}
            parts = txt.split(p_strip)[1:]
            extra_calls = max(0, len(parts) - 1)
            body = parts[0]
        else:
            extra_calls = 0
            body = txt

        if s_strip:
            if s_strip not in body:
                return {"valid_tool_call": False, "tool_name": None, "command": None, "extra_calls": extra_calls, "raw": txt}
            inner, tail = body.split(s_strip, 1)
            if tail.strip():
                extra_calls += 1
        else:
            inner = body

        inner = inner.strip()
        if self.structured_sep_str:
            sep_s = self.structured_sep_str.strip()
            if sep_s not in inner:
                return {"valid_tool_call": False, "tool_name": None, "command": None, "extra_calls": extra_calls, "raw": txt}
            fn_part, json_part = inner.split(sep_s, 1)
            name: Any = fn_part.strip()
            try:
                args: Any = json.loads(json_part.strip())
            except json.JSONDecodeError:
                return {"valid_tool_call": False, "tool_name": None, "command": None, "extra_calls": extra_calls, "raw": txt}
        else:
            try:
                parsed_json = json.loads(inner)
            except json.JSONDecodeError:
                return {"valid_tool_call": False, "tool_name": None, "command": None, "extra_calls": extra_calls, "raw": txt}
            if isinstance(parsed_json, list):
                if not parsed_json or not isinstance(parsed_json[0], dict):
                    return {"valid_tool_call": False, "tool_name": None, "command": None, "extra_calls": extra_calls, "raw": txt}
                extra_calls += max(0, len(parsed_json) - 1)
                obj = parsed_json[0]
            elif isinstance(parsed_json, dict):
                obj = parsed_json
            else:
                return {"valid_tool_call": False, "tool_name": None, "command": None, "extra_calls": extra_calls, "raw": txt}
            name = obj.get("name")
            args = obj.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = None

        cmd = args.get("command") if isinstance(args, dict) else None
        valid = bool(isinstance(name, str) and name and isinstance(cmd, str) and cmd.strip() and "\n" not in cmd)
        return {
            "valid_tool_call": valid,
            "tool_name": name if isinstance(name, str) else None,
            "command": cmd.strip() if isinstance(cmd, str) else None,
            "arguments": args if isinstance(args, dict) else None,
            "extra_calls": extra_calls,
            "raw": txt,
        }

    @classmethod
    def discover(
        cls,
        tok: Any,
        tools: list[dict[str, Any]],
        reasoning_spec: ReasoningSpec | None = None,
        special_tokens: tuple[str, ...] = (),
    ) -> ToolCallCodec:
        """Discover the model's native tool-call envelope directly from `tok.apply_chat_template`."""
        u_sent = "__GFN_TC_U__"
        fn_sent = "__gfn_probe_fn__"
        cmd_sent = "__gfn_probe_cmd__"
        cid_sent = "gfn000001"
        off_kw = reasoning_spec.template_kwargs(False) if (reasoning_spec and reasoning_spec.supports_thinking_off) else {}

        gen_p = str(
            tok.apply_chat_template(
                [{"role": "user", "content": u_sent}],
                tools=tools,
                tokenize=False,
                add_generation_prompt=True,
                **off_kw,
            )
        )
        u_idx_g = gen_p.rfind(u_sent)
        asst_hdr = gen_p[u_idx_g:] if u_idx_g >= 0 else ""

        args_as_str = False
        rendered_tc = ""
        for try_str in (False, True):
            arg_val: Any = json.dumps({"command": cmd_sent}) if try_str else {"command": cmd_sent}
            try:
                cand_r = str(
                    tok.apply_chat_template(
                        [
                            {"role": "user", "content": u_sent},
                            {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": cid_sent,
                                        "type": "function",
                                        "function": {"name": fn_sent, "arguments": arg_val},
                                    }
                                ],
                            },
                        ],
                        tools=tools,
                        tokenize=False,
                        add_generation_prompt=False,
                        **off_kw,
                    )
                )
            except Exception:
                continue
            if fn_sent in cand_r and cmd_sent in cand_r:
                rendered_tc = cand_r
                args_as_str = try_str
                break

        if rendered_tc:
            u_idx_c = rendered_tc.rfind(u_sent)
            tail_c = rendered_tc[u_idx_c:]
            hdr_base = asst_hdr
            if reasoning_spec is not None and reasoning_spec.prompt_preopens_reasoning and reasoning_spec.open_str in hdr_base:
                hdr_base = hdr_base[: hdr_base.rfind(reasoning_spec.open_str)]
            if hdr_base and tail_c.startswith(hdr_base):
                body = tail_c[len(hdr_base) :]
            else:
                lcp = 0
                while lcp < min(len(tail_c), len(hdr_base)) and tail_c[lcp] == hdr_base[lcp]:
                    lcp += 1
                body = tail_c[lcp:]
            body = strip_special_suffix(body, special_tokens=special_tokens)
            if reasoning_spec is not None and reasoning_spec.close_str in body:
                body = body.split(reasoning_spec.close_str, 1)[1].lstrip()

            # Check JSON envelope vs structured separator envelope
            json_dict_str = json.dumps({"command": cmd_sent})
            if args_as_str and json_dict_str in body and body.find(fn_sent) < body.find(json_dict_str):
                # Check if `body` is a single JSON object/list or a structured tag header + ```json block
                i_fn = body.find(fn_sent)
                i_js = body.find(json_dict_str)
                between = body[i_fn + len(fn_sent) : i_js]
                if "```" in between or "<" in between:
                    pfx = body[:i_fn]
                    sfx = body[i_js + len(json_dict_str) :]
                    codec = cls(
                        prefix_str=pfx,
                        suffix_str=sfx,
                        arguments_as_json_str=True,
                        structured_sep_str=between,
                        default_call_id=cid_sent,
                    )
                    rt_chk = codec.parse(codec.render("run_cli", {"command": "git status"}))
                    if not (rt_chk["valid_tool_call"] and rt_chk["command"] == "git status"):
                        raise ValueError("Structured ToolCallCodec round-trip verification failed.")
                    return codec

            # Locate outermost JSON payload (`[...]` or `{...}`) wrapping `fn_sent` and `cmd_sent`
            i_fn = body.find(fn_sent)
            start_candidates = [idx for idx in range(i_fn, -1, -1) if body[idx] in "[{"]
            found_span: tuple[int, int, Any] | None = None
            for s_idx in reversed(start_candidates):
                open_ch = body[s_idx]
                close_ch = "]" if open_ch == "[" else "}"
                for e_idx in range(len(body), i_fn, -1):
                    if body[e_idx - 1] == close_ch:
                        with contextlib.suppress(json.JSONDecodeError):
                            parsed = json.loads(body[s_idx:e_idx])
                            found_span = (s_idx, e_idx, parsed)
                            break
                if found_span is not None:
                    break
            if found_span is None:
                raise ValueError(f"Unable to locate valid JSON payload in rendered tool_call body: {body!r}")
            s_idx, e_idx, parsed_obj = found_span
            is_list = isinstance(parsed_obj, list)
            rec0 = parsed_obj[0] if is_list else parsed_obj
            has_id = isinstance(rec0, dict) and ("id" in rec0)
            codec = cls(
                prefix_str=body[:s_idx],
                suffix_str=body[e_idx:],
                wraps_in_list=is_list,
                includes_call_id=has_id,
                arguments_as_json_str=isinstance(rec0.get("arguments"), str) if isinstance(rec0, dict) else False,
                default_call_id=cid_sent,
            )
            rt_chk = codec.parse(codec.render("run_cli", {"command": "git status"}))
            if not (rt_chk["valid_tool_call"] and rt_chk["command"] == "git status"):
                raise ValueError("JSON ToolCallCodec round-trip verification failed.")
            return codec

        # Prompt-example fallback when template renders `message.content` for assistant history (e.g. XML block in system instructions)
        tag_matches = re.findall(r"(<[A-Za-z0-9_|-]+>)\s*\{[^\n]*\"name\"[^\n]*\"arguments\"[^\n]*\}\s*(</[A-Za-z0-9_|-]+>)", gen_p)
        if tag_matches:
            o_tag, c_tag = tag_matches[-1]
            codec = cls(
                prefix_str=f"{o_tag}\n",
                suffix_str=f"\n{c_tag}",
                wraps_in_list=False,
                includes_call_id=False,
                default_call_id=cid_sent,
                history_uses_content=True,
            )
            rt_chk = codec.parse(codec.render("run_cli", {"command": "git status"}))
            if rt_chk["valid_tool_call"] and rt_chk["command"] == "git status":
                return codec
        raise ValueError("Tokenizer chat_template does not advertise an unambiguous supported tool_call grammar.")


def strip_special_suffix(raw: str, special_tokens: tuple[str, ...] = ()) -> str:
    """Strip chat turn-termination tokens discovered from active tokenizers without discarding multiline content."""
    s = str(raw or "")
    candidates = tuple(dict.fromkeys([*special_tokens, *sorted(_DYNAMIC_SPECIAL_TOKENS, key=len, reverse=True)]))
    for sp in candidates:
        if sp and sp in s:
            s = s.split(sp, 1)[0]
    return s.strip()


def clean_first_line(
    raw: str,
    reasoning_spec: ReasoningSpec | None = None,
    thinking_on: bool = False,
    special_tokens: tuple[str, ...] = (),
) -> str:
    """Extract the stripped first visible response line (after any completed reasoning transition)."""
    if reasoning_spec is not None:
        s, _rsn, completed = reasoning_spec.extract_visible_and_reasoning(
            raw, thinking_on=thinking_on, is_tool_turn=False, special_tokens=special_tokens
        )
        if not completed:
            return ""
    else:
        s = strip_special_suffix(raw, special_tokens=special_tokens)
    if s.startswith("```"):
        lines = [ln for ln in s.splitlines() if not ln.strip().startswith("```")]
        s = "\n".join(lines).strip()
    first = s.splitlines()[0].strip() if s else ""
    if first.startswith("`") and first.endswith("`") and len(first) >= 2:
        first = first[1:-1].strip()
    return first


class DirectChatHarness:
    """Capability-introspected chat-template encoder across standard and reasoning CausalLMs."""

    def __init__(
        self,
        tok: Any,
        model: Any,
        model_id: str,
        reasoning_mode: str = "auto",
        reasoning_max_tokens: int = 352,
    ):
        self.tok = tok
        self.model = model
        self.model_id = str(model_id)
        self.backbone = discover_backbone(model) if isinstance(model, nn.Module) else None
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.pad_id = int(self.tok.pad_token_id)

        # 1. Probe system-role support (`TemplateError` or dropped sentinel -> fold system into first user turn)
        sys_probe = "__GFN_SYS_PROBE_701__"
        usr_probe = "__GFN_USR_PROBE_702__"
        try:
            rendered_sys = str(
                self.tok.apply_chat_template(
                    [{"role": "system", "content": sys_probe}, {"role": "user", "content": usr_probe}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
            self.supports_system_role = (sys_probe in rendered_sys) and (usr_probe in rendered_sys)
        except Exception:
            self.supports_system_role = False

        # 2. Discover exact `turn_end_id` via assistant anchor probe
        inferred_te: int | None = None
        try:
            probe_txt = "PROBE_TURN_END_ANCHOR"
            probe_msgs = [{"role": "user", "content": "x"}, {"role": "assistant", "content": probe_txt}]
            rendered = self.tok.apply_chat_template(probe_msgs, tokenize=False, add_generation_prompt=False)
            full_ids = [int(x) for x in self.tok.encode(rendered, add_special_tokens=False)]
            ans_ids = [int(x) for x in self.tok.encode(probe_txt, add_special_tokens=False)]
            for k_i in range(len(full_ids) - len(ans_ids) + 1):
                if full_ids[k_i : k_i + len(ans_ids)] == ans_ids and (k_i + len(ans_ids)) < len(full_ids):
                    inferred_te = int(full_ids[k_i + len(ans_ids)])
                    break
        except Exception:
            inferred_te = None

        self.turn_end_id = inferred_te if inferred_te is not None else int(self.tok.eos_token_id)

        eos_ids = {int(self.tok.eos_token_id), self.turn_end_id}
        gen_cfg = getattr(model, "generation_config", None)
        gen_eos = getattr(gen_cfg, "eos_token_id", None) if gen_cfg is not None else None
        if isinstance(gen_eos, list | tuple):
            eos_ids.update(int(x) for x in gen_eos)
        elif gen_eos is not None:
            eos_ids.add(int(gen_eos))
        self.eos_set = set(eos_ids)

        # 3. Discover reasoning contract BEFORE collecting special stop strings so semantic delimiters are never stripped
        self.reasoning_spec: ReasoningSpec | None = ReasoningSpec.discover(self.tok)
        self.reasoning_mode = str(reasoning_mode)
        self.reasoning_max_tokens = int(reasoning_max_tokens)

        semantic_keep = set()
        if self.reasoning_spec is not None:
            semantic_keep.update(
                x for x in (self.reasoning_spec.open_str, self.reasoning_spec.close_str, self.reasoning_spec.tool_close_str) if x
            )
        all_spec_ids = {int(x) for x in (getattr(self.tok, "all_special_ids", None) or [])}
        stop_strs: list[str] = []
        for tid in sorted(self.eos_set):
            if tid not in all_spec_ids and tid != self.turn_end_id:
                continue
            with contextlib.suppress(Exception):
                dec = str(self.tok.decode([tid], skip_special_tokens=False))
                if len(dec.strip()) >= 3 and dec not in semantic_keep and dec not in stop_strs:
                    stop_strs.append(dec)
        for sp_tok in getattr(self.tok, "all_special_tokens", []) or []:
            sp_s = str(sp_tok)
            if sp_s and sp_s not in semantic_keep and sp_s not in stop_strs:
                stop_strs.append(sp_s)
        self.special_stop_strings: tuple[str, ...] = tuple(stop_strs)
        _DYNAMIC_SPECIAL_TOKENS.update(self.special_stop_strings)

    def is_thinking_active(self, override_thinking: bool | None = None) -> bool:
        if self.reasoning_spec is None:
            return False
        if override_thinking is not None:
            return bool(override_thinking) if self.reasoning_spec.supports_thinking_off else True
        if self.reasoning_mode == "off" and self.reasoning_spec.supports_thinking_off:
            return False
        if self.reasoning_mode == "on":
            return True
        return bool(self.reasoning_spec.default_thinking_on or not self.reasoning_spec.supports_thinking_off)

    @contextlib.contextmanager
    def use_reasoning_mode(self, mode: str) -> Iterator[None]:
        prev = self.reasoning_mode
        self.reasoning_mode = str(mode)
        try:
            yield
        finally:
            self.reasoning_mode = prev

    def generation_max_new_tokens(self, base_max_new_tokens: int = 48, override_thinking: bool | None = None) -> int:
        if self.is_thinking_active(override_thinking=override_thinking):
            return int(base_max_new_tokens) + int(self.reasoning_max_tokens)
        return int(base_max_new_tokens)

    def clean_first_line(self, raw: str, override_thinking: bool | None = None) -> str:
        if self.reasoning_spec is None:
            return clean_first_line(raw, special_tokens=self.special_stop_strings)
        return clean_first_line(
            raw,
            reasoning_spec=self.reasoning_spec,
            thinking_on=self.is_thinking_active(override_thinking=override_thinking),
            special_tokens=self.special_stop_strings,
        )

    def inspect_reasoning_output(self, raw: str, is_tool_turn: bool = False, override_thinking: bool | None = None) -> dict[str, Any]:
        t_on = self.is_thinking_active(override_thinking=override_thinking)
        if self.reasoning_spec is None:
            vis = strip_special_suffix(raw, special_tokens=self.special_stop_strings)
            return {"visible_text": vis, "reasoning_text": "", "reasoning_completed": True, "nonempty_reasoning": False}
        vis, rsn, completed = self.reasoning_spec.extract_visible_and_reasoning(
            raw, thinking_on=t_on, is_tool_turn=is_tool_turn, special_tokens=self.special_stop_strings
        )
        return {
            "visible_text": vis,
            "reasoning_text": rsn,
            "reasoning_completed": bool(completed),
            "nonempty_reasoning": bool(completed and len(rsn.strip()) > 0),
        }

    def format_messages(
        self,
        user_prompt: str,
        extra_system_rules: str | None = None,
        override_thinking: bool | None = None,
    ) -> list[dict[str, str]]:
        sys_txt = DIRECT_SYSTEM_PROMPT if not extra_system_rules else (DIRECT_SYSTEM_PROMPT + "\n\n" + extra_system_rules)
        if (
            self.reasoning_spec is not None
            and self.reasoning_spec.thinking_sys_delta
            and self.is_thinking_active(override_thinking=override_thinking)
        ):
            sys_txt = self.reasoning_spec.thinking_sys_delta + "\n\n" + sys_txt
        if not self.supports_system_role:
            return [
                {"role": "user", "content": sys_txt + "\n\n" + NEUTRAL_FEWSHOT_USER},
                {"role": "assistant", "content": NEUTRAL_FEWSHOT_ASSISTANT},
                {"role": "user", "content": user_prompt},
            ]
        return [
            {"role": "system", "content": sys_txt},
            {"role": "user", "content": NEUTRAL_FEWSHOT_USER},
            {"role": "assistant", "content": NEUTRAL_FEWSHOT_ASSISTANT},
            {"role": "user", "content": user_prompt},
        ]

    def encode_prompt(
        self,
        user_prompt: str,
        extra_system_rules: str | None = None,
        override_thinking: bool | None = None,
    ) -> list[int]:
        msgs = self.format_messages(
            user_prompt, extra_system_rules=extra_system_rules, override_thinking=override_thinking
        )
        tpl_kw = (
            self.reasoning_spec.template_kwargs(self.is_thinking_active(override_thinking=override_thinking))
            if self.reasoning_spec is not None
            else {}
        )
        txt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **tpl_kw)
        return [int(x) for x in self.tok.encode(txt, add_special_tokens=False)]

    def encode_span_from_prefix(
        self,
        prefix_ids: list[int],
        gold_ans: str,
        alt_ans: str,
        terminate_turn: bool = True,
    ) -> tuple[list[int], int, int, int, int]:
        """Encode `(full_gold_ids, plen, cstart, lcp, cend)` anchored immediately after `prefix_ids`."""
        p_ids = [int(x) for x in prefix_ids]
        plen = len(p_ids)
        cstart = plen
        tail = [self.turn_end_id] if terminate_turn else []
        g_ids = [int(x) for x in self.tok.encode(gold_ans, add_special_tokens=False)] + tail
        a_ids = [int(x) for x in self.tok.encode(alt_ans, add_special_tokens=False)] + tail
        full_g = p_ids + g_ids
        full_a = p_ids + a_ids
        lim = min(len(full_g), len(full_a))
        lcp = cstart
        while lcp < lim and full_g[lcp] == full_a[lcp]:
            lcp += 1
        if not (lcp < len(full_g) and lcp < len(full_a)):
            raise ValueError(f"Identical gold/alt token span: gold={gold_ans!r} alt={alt_ans!r}")
        return full_g, plen, cstart, lcp, len(full_g)

    def encode_span(
        self,
        user_prompt: str,
        gold_ans: str,
        alt_ans: str,
        terminate_turn: bool = True,
        override_thinking: bool | None = None,
    ) -> tuple[list[int], int, int, int, int]:
        """Encode `(full_gold_ids, plen, cstart, lcp, cend)` and locate exact divergence token `lcp`."""
        p_ids = self.encode_prompt(user_prompt, override_thinking=override_thinking)
        return self.encode_span_from_prefix(p_ids, gold_ans, alt_ans, terminate_turn=terminate_turn)

    def split_generated_reasoning_prefix_ids(
        self,
        prompt_ids: list[int],
        gen_ids: list[int],
        is_tool_turn: bool = False,
    ) -> list[int] | None:
        """Given `gen_ids` decoded in `thinking=ON` mode, return exact `prompt_ids + reasoning_prefix_ids`
        ending right at the start of the post-reasoning visible response, or `None` if reasoning did not close.
        """
        if self.reasoning_spec is None:
            return list(prompt_ids)
        raw_txt = str(self.tok.decode(gen_ids, skip_special_tokens=False))
        vis, _rsn, completed = self.reasoning_spec.extract_visible_and_reasoning(
            raw_txt, thinking_on=True, is_tool_turn=is_tool_turn, special_tokens=self.special_stop_strings
        )
        if not completed:
            return None
        close_tok = (
            self.reasoning_spec.tool_close_str
            if (is_tool_turn and self.reasoning_spec.tool_close_str and self.reasoning_spec.tool_close_str in raw_txt)
            else self.reasoning_spec.close_str
        )
        if not close_tok or close_tok not in raw_txt:
            return [int(x) for x in prompt_ids]
        # Find the smallest token prefix `gen_ids[:k]` whose decoded text contains `close_tok` plus any trailing
        # whitespace immediately preceding `vis` so `prompt_ids + gen_ids[:k]` aligns token-for-token!
        head_raw, after_close = raw_txt.split(close_tok, 1)
        ws_len = len(after_close) - len(after_close.lstrip())
        target_prefix_str = head_raw + close_tok + after_close[:ws_len]
        best_k: int | None = None
        for k in range(1, len(gen_ids) + 1):
            sub_s = str(self.tok.decode(gen_ids[:k], skip_special_tokens=False))
            if sub_s == target_prefix_str:
                best_k = k
                break
            if close_tok in sub_s and best_k is None:
                best_k = k
        if best_k is not None:
            return [int(x) for x in prompt_ids] + [int(x) for x in gen_ids[:best_k]]
        return [int(x) for x in prompt_ids] + [int(x) for x in self.tok.encode(target_prefix_str, add_special_tokens=False)]


@contextlib.contextmanager
def enable_full_graph_input_grads(model: Any, layers: list[Any]) -> Iterator[None]:
    """Ensure hidden states entering `layers[0]` carry `requires_grad=True` without enabling parameter
    gradients or detaching intermediate layer outputs, preserving all downstream FFN + Attention paths.
    """
    hooks: list[Any] = []
    emb_mod = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    if emb_mod is not None:

        def _emb_post(_m: Any, _inp: Any, out: Any) -> Any:
            if isinstance(out, torch.Tensor):
                return out if out.requires_grad else out.detach().requires_grad_(True)
            return out

        hooks.append(emb_mod.register_forward_hook(_emb_post))
    elif layers:

        def _l0_pre(_m: Any, inp: Any) -> Any:
            if inp and isinstance(inp[0], torch.Tensor) and not inp[0].requires_grad:
                return (inp[0].detach().requires_grad_(True),) + tuple(inp[1:])
            return inp

        hooks.append(layers[0].register_forward_pre_hook(_l0_pre))
    try:
        yield
    finally:
        for hk in hooks:
            hk.remove()


def greedy_generate_with_ids(
    model: Any,
    tok: Any,
    prompt_id_seqs: list[list[int]],
    pad_id: int,
    eos_set: set[int],
    dev: torch.device,
    batch_size: int = 24,
    max_new_tokens: int = 48,
) -> tuple[list[str], list[list[int]]]:
    """Deterministic KV-cached left-padded greedy decoding returning `(decoded_strings, token_id_lists)`."""
    n_tot = len(prompt_id_seqs)
    if n_tot == 0:
        return [], []
    order = sorted(range(n_tot), key=lambda i: (len(prompt_id_seqs[i]), i))
    outputs: list[str] = [""] * n_tot
    out_ids: list[list[int]] = [[] for _ in range(n_tot)]
    cfg_text = getattr(model.config, "text_config", None) or model.config
    has_hybrid_sw = hasattr(cfg_text, "sliding_window_pattern")

    with torch.no_grad():
        for b0 in range(0, n_tot, batch_size):
            sub_idx = order[b0 : b0 + batch_size]
            B = len(sub_idx)
            max_plen = max(len(prompt_id_seqs[i]) for i in sub_idx)
            if has_hybrid_sw and max_plen % 8 != 0:
                max_plen = ((max_plen + 7) // 8) * 8
            inp = torch.full((B, max_plen), pad_id, dtype=torch.long, device=dev)
            att = torch.zeros((B, max_plen), dtype=torch.long, device=dev)
            for k, orig_i in enumerate(sub_idx):
                s = prompt_id_seqs[orig_i]
                inp[k, max_plen - len(s) :] = torch.tensor(s, dtype=torch.long, device=dev)
                att[k, max_plen - len(s) :] = 1

            pos_ids = (att.cumsum(dim=-1) - 1).clamp(min=0)
            past_kv = None
            use_static_mps = bool(dev.type == "mps" and max_new_tokens > 64 and not has_hybrid_sw)
            static_att_full: torch.Tensor | None = None
            if has_hybrid_sw:
                try:
                    from transformers import HybridCache

                    model.generation_config.cache_implementation = None
                    cache_cap = ((max_plen + max_new_tokens + 15) // 8) * 8
                    past_kv = HybridCache(
                        config=cfg_text,
                        max_batch_size=B,
                        max_cache_len=cache_cap,
                        device=dev,
                        dtype=next(model.parameters()).dtype,
                    )
                except Exception:
                    past_kv = None
            elif use_static_mps:
                try:
                    from transformers import StaticCache

                    cache_cap = ((max_plen + max_new_tokens + 63) // 64) * 64
                    past_kv = StaticCache(
                        config=cfg_text,
                        max_batch_size=B,
                        max_cache_len=cache_cap,
                        device=dev,
                        dtype=next(model.parameters()).dtype,
                    )
                    static_att_full = torch.zeros((B, cache_cap), dtype=torch.long, device=dev)
                    static_att_full[:, :max_plen] = att
                except Exception:
                    past_kv = None
                    use_static_mps = False

            gen_tokens: list[list[int]] = [[] for _ in range(B)]
            finished = [False] * B

            if past_kv is not None:
                cache_pos = torch.arange(max_plen, device=dev)
                out = model(
                    input_ids=inp,
                    attention_mask=att,
                    position_ids=pos_ids,
                    past_key_values=past_kv,
                    cache_position=cache_pos,
                    use_cache=True,
                    logits_to_keep=1,
                )
            else:
                out = model(
                    input_ids=inp,
                    attention_mask=att,
                    position_ids=pos_ids,
                    use_cache=True,
                    logits_to_keep=1,
                )
                past_kv = out.past_key_values

            next_tok = torch.argmax(out.logits[:, -1, :], dim=-1)
            for k in range(B):
                tid = int(next_tok[k].item())
                gen_tokens[k].append(tid)
                if tid in eos_set:
                    finished[k] = True

            cur_pos = pos_ids[:, -1:] + 1
            cur_att = torch.cat([att, torch.ones((B, 1), dtype=torch.long, device=dev)], dim=1) if not use_static_mps else att

            for step in range(1, max_new_tokens):
                if all(finished):
                    break
                step_inp = next_tok.view(B, 1)
                if use_static_mps and past_kv is not None and static_att_full is not None:
                    cur_idx = max_plen + step - 1
                    static_att_full[:, cur_idx] = 1
                    cache_pos = torch.tensor([cur_idx], device=dev)
                    out = model(
                        input_ids=step_inp,
                        attention_mask=static_att_full,
                        position_ids=cur_pos,
                        past_key_values=past_kv,
                        cache_position=cache_pos,
                        use_cache=True,
                    )
                elif has_hybrid_sw and past_kv is not None and hasattr(past_kv, "get_max_cache_shape"):
                    cache_pos = torch.tensor([max_plen + step - 1], device=dev)
                    out = model(
                        input_ids=step_inp,
                        attention_mask=cur_att,
                        position_ids=cur_pos,
                        past_key_values=past_kv,
                        cache_position=cache_pos,
                        use_cache=True,
                    )
                else:
                    out = model(
                        input_ids=step_inp,
                        attention_mask=cur_att,
                        position_ids=cur_pos,
                        past_key_values=past_kv,
                        use_cache=True,
                    )
                    past_kv = out.past_key_values

                next_tok = torch.argmax(out.logits[:, -1, :], dim=-1)
                for k in range(B):
                    if not finished[k]:
                        tid = int(next_tok[k].item())
                        gen_tokens[k].append(tid)
                        if tid in eos_set:
                            finished[k] = True
                cur_pos = cur_pos + 1
                if not use_static_mps:
                    cur_att = torch.cat([cur_att, torch.ones((B, 1), dtype=torch.long, device=dev)], dim=1)

            for k, orig_i in enumerate(sub_idx):
                out_ids[orig_i] = list(gen_tokens[k])
                outputs[orig_i] = tok.decode(gen_tokens[k], skip_special_tokens=False)
            del past_kv, out
            if dev.type == "mps" and ((b0 // max(1, batch_size) + 1) % 16 == 0):
                gc.collect()
                torch.mps.empty_cache()

    if dev.type == "mps":
        gc.collect()
        torch.mps.empty_cache()
    return outputs, out_ids


def batched_greedy_generate(
    model: Any,
    tok: Any,
    prompt_id_seqs: list[list[int]],
    pad_id: int,
    eos_set: set[int],
    dev: torch.device,
    batch_size: int = 24,
    max_new_tokens: int = 48,
) -> list[str]:
    """Deterministic KV-cached left-padded greedy decoding with hybrid sliding-window cache support."""
    texts, _ = greedy_generate_with_ids(
        model,
        tok,
        prompt_id_seqs,
        pad_id=pad_id,
        eos_set=eos_set,
        dev=dev,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
    )
    return texts


def eval_token_weighted_nll(model: Any, seqs: list[list[int]], dev: torch.device) -> dict[str, float]:
    """Compute token-weighted cross-entropy NLL and perplexity on held-out general-text sequences."""
    tot_loss = 0.0
    tot_tokens = 0
    with torch.no_grad():
        for s in seqs:
            if len(s) < 2:
                continue
            t = torch.tensor([s], dtype=torch.long, device=dev)
            lg = model(input_ids=t, use_cache=False).logits[0].float()
            n_t = len(s) - 1
            loss_sum = torch.nn.functional.cross_entropy(
                lg[:-1].contiguous(), t[0, 1:].contiguous(), reduction="sum"
            )
            tot_loss += float(loss_sum.cpu().item())
            tot_tokens += n_t
    nll = tot_loss / max(1, tot_tokens)
    return {
        "token_weighted_nll": round(nll, 5),
        "token_weighted_ppl": round(math.exp(min(20.0, nll)), 4),
        "eval_tokens": int(tot_tokens),
    }


def make_layer_capture_closures(model: Any, pad_id: int, dev: torch.device) -> dict[str, Any]:
    """Build clean activation/gradient capture closures (`cap_keys`, `cap_kgm`) for the discovered FFN contraction."""
    import traceback

    spec = discover_backbone(model)
    dec_stack = spec.get_decoder_stack(model)
    layers_ref = spec.get_layers(model)

    class _EarlyStop(Exception):
        pass

    def _cap_keys(dp_mod: Any, seqs: list[list[int]], batch_sz: int = 4) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for s in range(0, len(seqs), batch_sz):
            chunk = seqs[s : s + batch_sz]
            max_l = max(len(x) for x in chunk)
            padded = [[pad_id] * (max_l - len(x)) + list(x) for x in chunk]
            attn = [[0] * (max_l - len(x)) + [1] * len(x) for x in chunk]
            pos = []
            for a_row in attn:
                p, c = [], 0
                for m in a_row:
                    if m:
                        p.append(c)
                        c += 1
                    else:
                        p.append(0)
                pos.append(p)
            holder: list[np.ndarray] = []

            def _pre(_m: Any, inp: Any, _h: list[np.ndarray] = holder) -> None:
                _h.append(inp[0][:, -1, :].detach().float().cpu().numpy())
                raise _EarlyStop()

            hk = dp_mod.register_forward_pre_hook(_pre)
            try:
                with torch.no_grad():
                    try:
                        dec_stack(
                            input_ids=torch.tensor(padded, dtype=torch.long, device=dev),
                            attention_mask=torch.tensor(attn, dtype=torch.long, device=dev),
                            position_ids=torch.tensor(pos, dtype=torch.long, device=dev),
                            use_cache=False,
                        )
                    except _EarlyStop as _e:
                        if _e.__traceback__ is not None:
                            traceback.clear_frames(_e.__traceback__)
                            _e.__traceback__ = None
                arr = holder[0]
                for r_i in range(arr.shape[0]):
                    out.append(arr[r_i].astype(np.float64, copy=True))
            finally:
                hk.remove()
        return out

    def _cap_kgm(
        dp_mod: Any,
        reqs: list[tuple[list[int], int, int]],
        multi_rival_topk: int = 1,
    ) -> list[tuple[np.ndarray, np.ndarray, float, float]]:
        results: list[tuple[np.ndarray, np.ndarray, float, float]] = []
        for idx_rq, (seq_p, want_tok, opp_tok) in enumerate(reqs):
            k_box: list[np.ndarray] = []
            g_box: list[np.ndarray] = []
            hk1 = dp_mod.register_forward_pre_hook(
                lambda _m, inp, _kb=k_box: _kb.append(inp[0][0, -1].detach().float().cpu().numpy())
            )

            def _post(_m: Any, _inp: Any, out: Any, _gb: list[np.ndarray] = g_box) -> Any:
                h = out[0] if isinstance(out, tuple) else out
                h.register_hook(
                    lambda grad, _g=_gb: _g.append(grad[0, -1].detach().float().cpu().numpy().astype(np.float64, copy=True))
                )
                return out

            hk2 = dp_mod.register_forward_hook(_post)
            try:
                with enable_full_graph_input_grads(model, layers_ref):
                    if dev.type == "mps" and len(seq_p) > 160:
                        b_len = ((len(seq_p) + 63) // 64) * 64
                        pad_n = b_len - len(seq_p)
                        inp_t = torch.tensor([[pad_id] * pad_n + list(seq_p)], dtype=torch.long, device=dev)
                        att_t = torch.tensor([[0] * pad_n + [1] * len(seq_p)], dtype=torch.long, device=dev)
                        pos_t = torch.tensor([[0] * pad_n + list(range(len(seq_p)))], dtype=torch.long, device=dev)
                        logits = model(
                            input_ids=inp_t, attention_mask=att_t, position_ids=pos_t, use_cache=False, logits_to_keep=1
                        ).logits[0, -1].float()
                    else:
                        inp_t = torch.tensor([seq_p], dtype=torch.long, device=dev)
                        logits = model(input_ids=inp_t, use_cache=False, logits_to_keep=1).logits[0, -1].float()
                    l_want = logits[int(want_tok)]
                    l_opp = logits[int(opp_tok)]
                    if multi_rival_topk > 1:
                        with torch.no_grad():
                            rcp = logits.detach().clone()
                            rcp[int(want_tok)] = -1e9
                            top_idx = torch.topk(rcp, k=min(int(multi_rival_topk), int(rcp.numel()))).indices
                        l_riv = torch.logsumexp(logits[top_idx], dim=0)
                    else:
                        with torch.no_grad():
                            rcp = logits.detach().clone()
                            rcp[int(want_tok)] = -1e9
                            riv_tok = int(torch.argmax(rcp).item())
                        l_riv = logits[riv_tok]
                    margin_obj = 0.65 * (l_want - l_opp) + 0.35 * (l_want - l_riv)
                    margin_obj.backward()
                m_opp = float((l_want - l_opp).detach().cpu().item())
                m_riv = float((l_want - l_riv).detach().cpu().item())
                results.append((k_box[0].astype(np.float64, copy=True), g_box[0], m_opp, m_riv))
                del logits, l_want, l_opp, l_riv, margin_obj
            finally:
                hk1.remove()
                hk2.remove()
                g_box.clear()
            if dev.type == "mps" and (idx_rq + 1) % 8 == 0:
                gc.collect()
                torch.mps.empty_cache()
        if dev.type == "mps":
            gc.collect()
            torch.mps.empty_cache()
        return results

    return {"cap_keys": _cap_keys, "cap_kgm": _cap_kgm}


def paired_cluster_bootstrap(
    rule_scores_a: list[float],
    rule_scores_b: list[float],
    seed: int = 20261119,
    n_boot: int = 10000,
) -> dict[str, Any]:
    """Compute paired rule-cluster bootstrap 95% CI, Wilcoxon signed-rank, and sign counts."""
    from scipy.stats import wilcoxon

    a = np.asarray(rule_scores_a, dtype=np.float64) * 100.0
    b = np.asarray(rule_scores_b, dtype=np.float64) * 100.0
    diffs = a - b
    n = int(diffs.size)
    wins = int(np.sum(diffs > 1e-9))
    losses = int(np.sum(diffs < -1e-9))
    ties = int(n - wins - losses)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = np.mean(diffs[idx], axis=1)
    ci_lo, ci_hi = float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
    nz = diffs[np.abs(diffs) > 1e-9]
    p_wil = float(wilcoxon(nz).pvalue) if nz.size >= 1 else 1.0
    return {
        "n_rules": n,
        "mean_diff_pp": round(float(np.mean(diffs)), 2),
        "ci95_pp": [round(ci_lo, 2), round(ci_hi, 2)],
        "wins_losses_ties": f"{wins}/{losses}/{ties}",
        "wilcoxon_p": round(p_wil, 6),
    }
