"""Base-Model-Global Context-Invariance Covariance (`gfn.cgen`, Zero-Backprop Woodbury Operator).

Computes and caches ONCE per verified base checkpoint (`base_fingerprint`) the exact Woodbury inverse
covariance operator:

    C_inv = C_gen + gamma_ctx * E[(k_long - k_bare)(k_long - k_bare)^T] + lam * I

over task-agnostic encyclopedic prose (`WIKI_SHIELD_CORPUS`), generic tool-use / JSON / diff / chat
trajectories, and paired long-vs-short system-prompt shift differences.

Forcing weight updates into the metric of `C_inv` simultaneously preserves general world knowledge,
protects structured agent formatting, and projects updates into the nullspace of long system-prompt
drift — all strictly inside `torch.inference_mode()` with zero gradients and zero epochs.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from gfn.harness import WIKI_SHIELD_CORPUS
from gfn.span_data import GENERIC_ASSISTANT_SYSTEM, _render_chat_ids

WoodburyOp = tuple[torch.Tensor, torch.Tensor, float]

GENERIC_TOOL_AND_CHAT_SHIELD: tuple[tuple[list[dict[str, str]], str], ...] = (
    (
        [
            {"role": "system", "content": GENERIC_ASSISTANT_SYSTEM},
            {
                "role": "user",
                "content": 'Emit a JSON object with keys "before" (exact existing line) and "after" (updated line) to update ./app.py.',
            },
            {"role": "assistant", "content": "Reading ./app.py."},
            {"role": "tool", "content": "PORT = 8080\n"},
        ],
        '```json\n{\n  "before": "PORT = 8080",\n  "after": "PORT = 9090"\n}\n```',
    ),
    (
        [
            {"role": "system", "content": GENERIC_ASSISTANT_SYSTEM},
            {
                "role": "user",
                "content": 'Emit a JSON object with keys "before" (exact existing line) and "after" (updated line) to update ./Makefile.',
            },
            {"role": "assistant", "content": "Reading ./Makefile."},
            {"role": "tool", "content": "CC = gcc\n"},
        ],
        '```json\n{\n  "before": "CC = gcc",\n  "after": "CC = clang"\n}\n```',
    ),
    (
        [
            {"role": "system", "content": GENERIC_ASSISTANT_SYSTEM},
            {"role": "user", "content": "Provide a SEARCH/REPLACE patch block to update ./config.toml."},
            {"role": "assistant", "content": "Reading ./config.toml."},
            {"role": "tool", "content": 'log_level = "debug"\n'},
        ],
        '<<<<<<< SEARCH\nlog_level = "debug"\n=======\nlog_level = "info"\n>>>>>>> REPLACE',
    ),
    (
        [
            {"role": "system", "content": GENERIC_ASSISTANT_SYSTEM},
            {"role": "user", "content": "Provide a unified diff to update ./main.go."},
            {"role": "assistant", "content": "Reading ./main.go."},
            {"role": "tool", "content": "timeout := 5\n"},
        ],
        "--- a/main.go\n+++ b/main.go\n@@ -1 +1 @@\n-timeout := 5\n+timeout := 30",
    ),
    ([{"role": "user", "content": "What is the capital of Germany?"}], "The capital of Germany is Berlin."),
    (
        [{"role": "user", "content": "What does grep do in Linux?"}],
        "The grep command searches plain-text data sets for lines that match a regular expression.",
    ),
    (
        [{"role": "user", "content": "How do I list files in a directory using bash?"}],
        "You can list files in a directory using the `ls` command:\n\n```bash\nls -la\n```",
    ),
    (
        [{"role": "user", "content": "Write a Python function to add two integers."}],
        "```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```",
    ),
)

GENERIC_LONG_PREAMBLE_A: str = (
    "You are an enterprise operations reference assistant. Always follow documented compliance and operational procedures.\n"
    + "\n".join(
        f"Section {i:02d}: Operational runbook entry covering storage replication quotas, regional failover drills, "
        f"alert routing escalations, audit trail retention, network egress policies, and quarterly capacity reviews for cluster {i:02d}."
        for i in range(1, 45)
    )
)

GENERIC_LONG_PREAMBLE_B: str = (
    "System specification manual for automated documentation and build pipelines:\n"
    + "\n".join(
        f"Rule {i:02d}: Verify deterministic artifact hashes, clean workspace caches, validate manifest schemas, "
        f"record build provenance metadata, and publish immutable release notes for component bundle {i:02d}."
        for i in range(1, 55)
    )
)

GENERIC_LONG_TOOL_PREAMBLE: str = (
    "You are an engineering automation assistant working inside a structured source repository.\n"
    "Always inspect existing files before editing, keep edits minimal, preserve formatting, and report factual observations.\n\n"
    "## Workspace Guidelines & Architecture Reference\n"
    + "\n".join(
        f"- Module `{['ingest', 'scheduler', 'storage', 'router', 'metrics', 'cache', 'index', 'worker', 'codec', 'planner'][i % 10]}_{i:02d}` "
        f"(`src/subsys_{i % 6}/mod_{i:02d}.py`): manages bounded queues, deterministic serialization, health probes, retry backoff, "
        f"schema validation, graceful shutdown hooks, and structured audit logging across worker pool tier {i % 4}."
        for i in range(1, 56)
    )
    + "\n\n## Tool Protocol\n"
    "1. `read_file(path)`: inspect exact file contents before proposing changes.\n"
    "2. `edit_file(path, old_string, new_string)`: copy `old_string` verbatim from the file and place only the updated text in `new_string`.\n"
    "3. `write_file(path, content)`: write complete syntactically valid files.\n"
    "4. `run_shell(command)`: run read-only checks or test commands inside the project workspace.\n"
)

GENERIC_NEUTRAL_TOOL_SHIELD_SPECS: tuple[tuple[str, str, str, dict[str, Any]], ...] = (
    (
        "read_file",
        "Inspect ./settings.toml before making changes.",
        "",
        {"path": "./settings.toml"},
    ),
    (
        "edit_file",
        "Update PORT from 8080 to 9090 inside ./app.py.",
        "PORT = 8080\n",
        {"path": "./app.py", "old_string": "PORT = 8080", "new_string": "PORT = 9090"},
    ),
    (
        "write_file",
        "Write a small helper module ./math_utils.py with an add function.",
        "",
        {"path": "./math_utils.py", "content": "def add(a: int, b: int) -> int:\n    return a + b\n"},
    ),
    (
        "run_shell",
        "Run the unit test suite in quiet mode.",
        "",
        {"command": "pytest -q"},
    ),
)

GENERIC_PAIRED_CONTEXT_TURNS: tuple[tuple[str, str], ...] = (
    ("What is the capital of Germany?", "The capital of Germany is Berlin."),
    ("What is the capital of Japan?", "The capital of Japan is Tokyo."),
    (
        "How do I list files in a directory using bash?",
        "You can list files in a directory using the following command:\n\n```bash\nls -la\n```",
    ),
    ("Write a Python function to reverse a string.", "```python\ndef reverse_str(s: str) -> str:\n    return s[::-1]\n```"),
    ("How do I create a tar archive in Linux?", "To create a tar archive, run:\n\n```sh\ntar -czf archive.tar.gz folder/\n```"),
    ("What does chmod +x do?", "The `chmod +x` command adds execute permission to a file."),
    ("Explain what DNS does briefly.", "DNS translates human-readable domain names into IP addresses."),
    ("Show the curl command to fetch headers.", "```bash\ncurl -I https://example.org\n```"),
    ("How do I initialize a new git repository?", "Run the following command:\n\n```bash\ngit init\n```"),
    ("What is HTTP status code 404?", "HTTP 404 indicates that the requested resource was not found on the server."),
)

_MEM_CGEN_CACHE: dict[str, dict[int, WoodburyOp]] = {}


def _cgen_corpus_digest(include_ctx_shifts: bool) -> str:
    payload = {
        "schema": "gfn-cgen-v3",
        "wiki": list(WIKI_SHIELD_CORPUS[:16]),
        "tool_chat": [(m, r) for m, r in GENERIC_TOOL_AND_CHAT_SHIELD],
        "neutral_tools": [(n, u, r, a) for n, u, r, a in GENERIC_NEUTRAL_TOOL_SHIELD_SPECS],
        "include_ctx_shifts": bool(include_ctx_shifts),
        "paired": list(GENERIC_PAIRED_CONTEXT_TURNS) if include_ctx_shifts else [],
        "long_a_sha": hashlib.sha256(GENERIC_LONG_PREAMBLE_A.encode("utf-8")).hexdigest() if include_ctx_shifts else "",
        "long_b_sha": hashlib.sha256(GENERIC_LONG_PREAMBLE_B.encode("utf-8")).hexdigest() if include_ctx_shifts else "",
        "long_tool_sha": hashlib.sha256(GENERIC_LONG_TOOL_PREAMBLE.encode("utf-8")).hexdigest() if include_ctx_shifts else "",
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _cgen_cache_key(
    *,
    base_fp_composite: str,
    target_layers: list[int],
    ffn_rel: str,
    lam_rel: float,
    gamma_ctx: float,
    include_ctx_shifts: bool,
) -> str:
    payload = {
        "base": str(base_fp_composite),
        "corpus": _cgen_corpus_digest(include_ctx_shifts),
        "layers": [int(x) for x in sorted(target_layers)],
        "ffn_rel": str(ffn_rel),
        "lam_rel": round(float(lam_rel), 8),
        "gamma_ctx": round(float(gamma_ctx), 6),
        "include_ctx_shifts": bool(include_ctx_shifts),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def default_cgen_cache_dir() -> Path:
    env_dir = os.environ.get("GFN_CGEN_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return Path.home() / ".cache" / "neurogit_gfn" / "cgen"


def build_c_inv_woodbury(
    model: nn.Module,
    tokenizer: Any,
    layers: list[Any],
    ffn_rel: str,
    target_layers: list[int],
    *,
    lam_rel: float = 0.08,
    gamma_ctx: float = 6.0,
    include_ctx_shifts: bool = True,
    max_tokens_per_layer: int = 1800,
    base_fingerprint_composite: str = "",
    cache_dir: Path | None = None,
) -> dict[int, WoodburyOp]:
    """Compute (or load cached) exact Woodbury operator `C_inv = C_gen + gamma_ctx * C_{Delta_ctx}` on `target_layers`.

    Runs strictly inside `torch.inference_mode()` with zero gradient allocations.
    """
    sorted_layers = sorted({int(li) for li in target_layers})
    cache_key = ""
    disk_path: Path | None = None
    if base_fingerprint_composite:
        cache_key = _cgen_cache_key(
            base_fp_composite=base_fingerprint_composite,
            target_layers=sorted_layers,
            ffn_rel=ffn_rel,
            lam_rel=lam_rel,
            gamma_ctx=gamma_ctx,
            include_ctx_shifts=include_ctx_shifts,
        )
        if cache_key in _MEM_CGEN_CACHE:
            return _MEM_CGEN_CACHE[cache_key]
        if cache_dir is not None:
            disk_path = Path(cache_dir) / f"cgen_{cache_key[:24]}.pt"
            if disk_path.exists():
                try:
                    loaded = torch.load(disk_path, map_location="cpu", weights_only=True)
                    if isinstance(loaded, dict) and loaded.get("cache_key") == cache_key:
                        ops_disk: dict[int, WoodburyOp] = {}
                        for li in sorted_layers:
                            u_t = loaded[f"L{li}.U"].to(torch.float64).contiguous()
                            s_t = loaded[f"L{li}.scale_inv"].to(torch.float64).contiguous()
                            lam_v = float(loaded[f"L{li}.lam"].item())
                            ops_disk[li] = (u_t, s_t, lam_v)
                        _MEM_CGEN_CACHE[cache_key] = ops_disk
                        return ops_disk
                except Exception:
                    pass

    dev = next(model.parameters()).device
    emb_mod = model.get_input_embeddings() if callable(getattr(model, "get_input_embeddings", None)) else None
    if emb_mod is None:
        emb_mod = getattr(getattr(model, "model", None), "embed_tokens", None)
    vocab_limit = int(emb_mod.weight.shape[0]) if (emb_mod is not None and hasattr(emb_mod, "weight")) else 0
    bufs: dict[int, list[torch.Tensor]] = {li: [] for li in sorted_layers}

    def _safe_ids(ids_list: list[int]) -> list[int]:
        if vocab_limit <= 0:
            return ids_list
        return [int(i) for i in ids_list if 0 <= int(i) < vocab_limit]

    def _cap(ids_list: list[int]) -> dict[int, torch.Tensor]:
        ids_clean = _safe_ids(ids_list)
        if not ids_clean:
            return {}
        cur: dict[int, torch.Tensor] = {}
        hooks = []
        for li in sorted_layers:
            dm = layers[li].get_submodule(ffn_rel)

            def _mk(idx: int):
                def _h(_m: Any, inp: Any) -> None:
                    cur[idx] = inp[0].detach()[0].cpu().to(torch.float64)

                return _h

            hooks.append(dm.register_forward_pre_hook(_mk(li)))
        try:
            with torch.inference_mode():
                model(input_ids=torch.tensor([ids_clean], dtype=torch.long, device=dev), use_cache=False)
        finally:
            for h in hooks:
                h.remove()
        return cur

    if vocab_limit > 0 and vocab_limit <= 512:
        # Synthetic tiny-vocabulary unit-test model: probe valid token IDs directly without mutating toy tokenizers.
        c_fb = _cap(list(range(min(vocab_limit, 16))))
        for li in sorted_layers:
            if li in c_fb:
                bufs[li].append(c_fb[li])
    else:
        for txt in WIKI_SHIELD_CORPUS[:16]:
            ids = _safe_ids([int(x) for x in tokenizer.encode(txt, add_special_tokens=True)])
            if len(ids) >= 2:
                c = _cap(ids)
                for li in sorted_layers:
                    if li in c:
                        bufs[li].append(c[li])

        for msgs, rep in GENERIC_TOOL_AND_CHAT_SHIELD:
            r_ids = [int(x) for x in tokenizer.encode(rep, add_special_tokens=False)]
            ids = _safe_ids(_render_chat_ids(tokenizer, msgs) + r_ids)
            if len(ids) >= 2:
                c = _cap(ids)
                for li in sorted_layers:
                    if li in c:
                        bufs[li].append(c[li] * math.sqrt(2.5))

        # Shield native JSON tool-call subspace directly via the tokenizer's own chat template
        if callable(getattr(tokenizer, "apply_chat_template", None)) and getattr(tokenizer, "chat_template", None):
            neutral_tools_schema = [
                {"type": "function", "function": {"name": "read_file", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
                {"type": "function", "function": {"name": "edit_file", "description": "Edit a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old_string": {"type": "string"}, "new_string": {"type": "string"}}, "required": ["path", "old_string", "new_string"]}}},
                {"type": "function", "function": {"name": "write_file", "description": "Write a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
                {"type": "function", "function": {"name": "run_shell", "description": "Run a shell command.", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
            ]
            for fn_name, u_q, read_body, fn_args in GENERIC_NEUTRAL_TOOL_SHIELD_SPECS:
                t_msgs: list[dict[str, Any]] = [
                    {"role": "system", "content": GENERIC_ASSISTANT_SYSTEM},
                    {"role": "user", "content": u_q},
                ]
                if read_body:
                    t_msgs.extend([{"role": "assistant", "content": "Reading file."}, {"role": "tool", "content": read_body}])
                t_msgs.append({"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": fn_name, "arguments": fn_args}}]})
                try:
                    t_str = str(tokenizer.apply_chat_template(t_msgs, tools=neutral_tools_schema, tokenize=False, add_generation_prompt=False))
                    t_ids = _safe_ids([int(x) for x in tokenizer.encode(t_str, add_special_tokens=False)])
                except Exception:
                    t_ids = []
                if len(t_ids) >= 2:
                    c = _cap(t_ids)
                    for li in sorted_layers:
                        if li in c:
                            bufs[li].append(c[li] * math.sqrt(3.0))

        if include_ctx_shifts and gamma_ctx > 0.0:
            for u_txt, a_txt in GENERIC_PAIRED_CONTEXT_TURNS:
                r_ids = _safe_ids([int(x) for x in tokenizer.encode(a_txt, add_special_tokens=False)])
                if not r_ids:
                    continue
                bare_p = _safe_ids(_render_chat_ids(tokenizer, [{"role": "user", "content": u_txt}]))
                bare_seq = bare_p + r_ids[:-1]
                if len(bare_seq) < 2 or not bare_p:
                    continue
                c_bare = _cap(bare_seq)
                if not c_bare:
                    continue
                pos_b = slice(len(bare_p) - 1, len(bare_p) - 1 + len(r_ids))
                for sys_txt in (GENERIC_LONG_PREAMBLE_A, GENERIC_LONG_PREAMBLE_B, GENERIC_LONG_TOOL_PREAMBLE):
                    long_p = _safe_ids(
                        _render_chat_ids(
                            tokenizer, [{"role": "system", "content": sys_txt}, {"role": "user", "content": u_txt}]
                        )
                    )
                    long_seq = long_p + r_ids[:-1]
                    if len(long_seq) < 2 or not long_p:
                        continue
                    c_long = _cap(long_seq)
                    if not c_long:
                        continue
                    pos_l = slice(len(long_p) - 1, len(long_p) - 1 + len(r_ids))
                    for li in sorted_layers:
                        if li in c_bare and li in c_long:
                            db = c_bare[li][pos_b]
                            dl = c_long[li][pos_l]
                            m_len = min(db.shape[0], dl.shape[0])
                            if m_len > 0:
                                bufs[li].append((dl[:m_len] - db[:m_len]) * math.sqrt(float(gamma_ctx)))

        for li in sorted_layers:
            if not bufs[li] and vocab_limit >= 2:
                c_fb = _cap(list(range(min(vocab_limit, 8))))
                if li in c_fb:
                    bufs[li].append(c_fb[li])

    ops: dict[int, WoodburyOp] = {}
    for li in sorted_layers:
        if not bufs[li]:
            d_ff = int(layers[li].get_submodule(ffn_rel).weight.shape[1])
            ops[li] = (torch.empty((d_ff, 0), dtype=torch.float64), torch.empty((0,), dtype=torch.float64), 1.0)
            continue
        X = torch.cat(bufs[li], dim=0)
        if X.shape[0] > max_tokens_per_layer:
            idx = torch.linspace(0, X.shape[0] - 1, steps=max_tokens_per_layer).long()
            X = X[idx]
        K_mat = X / math.sqrt(max(1, int(X.shape[0])))
        d_ff = int(K_mat.shape[1])
        mean_sq = float((K_mat**2).sum().item())
        lam_l = max(1e-4, float(lam_rel) * mean_sq / max(1, d_ff))
        G_s = K_mat @ K_mat.T
        G_s = 0.5 * (G_s + G_s.T)
        ev, evec = torch.linalg.eigh(G_s)
        keep = ev > 1e-8 * max(1.0, mean_sq)
        ev, evec = ev[keep], evec[:, keep]
        if ev.numel() == 0:
            ops[li] = (torch.empty((d_ff, 0), dtype=torch.float64), torch.empty((0,), dtype=torch.float64), lam_l)
            continue
        U_l = (K_mat.T @ evec) / torch.sqrt(ev).unsqueeze(0)
        # Canonical sign per column for cross-platform bit determinism
        for j in range(U_l.shape[1]):
            idx_m = int(U_l[:, j].abs().argmax().item())
            if U_l[idx_m, j] < 0:
                U_l[:, j] = -U_l[:, j]
        scale_inv = (1.0 / (1.0 + ev / lam_l)) - 1.0
        ops[li] = (U_l.contiguous(), scale_inv.contiguous(), lam_l)

    if cache_key:
        _MEM_CGEN_CACHE[cache_key] = ops
        if disk_path is not None:
            try:
                disk_path.parent.mkdir(parents=True, exist_ok=True)
                payload_save: dict[str, Any] = {"cache_key": cache_key}
                for li, (u_t, s_t, lam_v) in ops.items():
                    payload_save[f"L{li}.U"] = u_t.to(torch.float32)
                    payload_save[f"L{li}.scale_inv"] = s_t.to(torch.float32)
                    payload_save[f"L{li}.lam"] = torch.tensor(lam_v, dtype=torch.float64)
                tmp_fd, tmp_name = tempfile.mkstemp(prefix="cgen_tmp_", suffix=".pt", dir=str(disk_path.parent))
                os.close(tmp_fd)
                torch.save(payload_save, tmp_name)
                os.replace(tmp_name, disk_path)
            except Exception:
                pass
    return ops


def apply_c_inv_cols(K: torch.Tensor, op: WoodburyOp) -> torch.Tensor:
    """Apply `C_inv^{-1}` to columns of `K` `(d_ff, N)` in float64 via exact Woodbury identity."""
    U_l, scale_inv, lam_l = op
    if U_l.numel() == 0:
        return K / lam_l
    uk = (U_l.T @ K) * scale_inv.unsqueeze(1)
    return (K + U_l @ uk) / lam_l
