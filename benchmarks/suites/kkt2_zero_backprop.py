#!/usr/bin/env python3
"""Reproducible Zero-Backprop KKT2 Benchmark Suite (`benchmarks/suites/kkt2_zero_backprop.py`).

Consumes ONLY the public `gfn` API (`compile_kkt2_commit`, `KKT2CompileConfig`, `BlockLedger`,
`SpanEditRule`, `build_c_inv_woodbury`, `compute_base_fingerprint`, `discover_backbone`, `load_causal_lm`).
Strictly enforces Gate G0 (`"gfn.span_commit" not in sys.modules` and `.backward()` / `autograd` /
`AdamW` / `SGD` monkey-patched to raise `RuntimeError`).

Usage:
    python -m benchmarks.suites.kkt2_zero_backprop \
      --model Qwen/Qwen2.5-1.5B-Instruct \
      --out-dir ./repro_kkt2
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from gfn import (
    BlockLedger,
    KKT2CompileConfig,
    SpanEditRule,
    __version__,
    build_c_inv_woodbury,
    compile_kkt2_commit,
    compute_base_fingerprint,
    discover_backbone,
    load_causal_lm,
)

HELDOUT_5DOM_DOCS: dict[str, list[str]] = {
    "english": [
        "By the late nineteenth century, telegraph cables spanned the Atlantic Ocean, transforming commercial diplomacy and maritime weather forecasting.",
        "Glacial moraines preserve layered records of paleoclimate cycles, allowing geologists to reconstruct ice-sheet retreats over tens of millennia.",
        "In operating systems, virtual memory maps process-local addresses onto physical frames using multi-level page tables cached in the TLB.",
        "HTTP/3 replaces TCP with QUIC over UDP to avoid head-of-line blocking across independent multiplexed streams on lossy mobile links.",
    ],
    "python": [
        "def binary_search(arr: list[int], target: int) -> int:\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
        "import asyncio\nasync def fetch_all(urls: list[str], client) -> list[bytes]:\n    tasks = [asyncio.create_task(client.get(u)) for u in urls]\n    return [await t for t in tasks]\n",
        "from dataclasses import dataclass\n@dataclass(frozen=True)\nclass Point:\n    x: float\n    y: float\n    def norm(self) -> float:\n        return (self.x ** 2 + self.y ** 2) ** 0.5\n",
        "def flatten(nested: list) -> list:\n    out = []\n    for item in nested:\n        out.extend(flatten(item) if isinstance(item, list) else [item])\n    return out\n",
    ],
    "json": [
        '{"tool_calls": [{"id": "call_01", "type": "function", "function": {"name": "read_file", "arguments": "{\\"path\\": \\"src/parser.rs\\", \\"start_line\\": 120, \\"end_line\\": 185}"}}]}',
        '{"tool_calls": [{"id": "call_02", "type": "function", "function": {"name": "edit", "arguments": "{\\"path\\": \\"pkg/server.go\\", \\"oldText\\": \\"timeout: 5s\\", \\"newText\\": \\"timeout: 30s\\"}"}}]}',
        '{"status": "ok", "exit_code": 0, "stdout": "test result: ok. 42 passed; 0 failed; 0 ignored", "duration_ms": 814}',
        '{"service": "billing-api", "replicas": 4, "resources": {"cpu": "500m", "memory": "1Gi"}, "probes": {"readiness": "/healthz"}}',
    ],
    "math": [
        "Let A be a real symmetric n x n matrix with eigenvalues lambda_1 >= ... >= lambda_n. By the Rayleigh-Ritz theorem, max_{||x||=1} x^T A x = lambda_1.",
        "For any differentiable convex function f: R^n -> R, the KKT stationarity condition nabla f(x*) + sum_i mu_i nabla g_i(x*) = 0 is both necessary and sufficient under Slater's condition.",
        "Suppose X_1, ..., X_n are i.d. sub-Gaussian random variables with variance proxy sigma^2. Then P(|mean(X) - mu| >= t) <= 2 exp(-n t^2 / (2 sigma^2)).",
        "If G is a finite group and H is a subgroup of G, then Lagrange's theorem states that the order of H divides the order of G.",
    ],
    "chinese": [
        "在分布式系统中，共识算法需要在存在节点故障和网络分区的情况下保证数据的一致性与可用性。",
        "现代编译器通过中间表示将前端语法解析与后端机器码生成解耦，从而支持多语言与多硬件架构。",
        "零知识证明允许证明者在不泄露具体秘密信息的前提下，向验证者证明某个数学陈述的真实性。",
        "在数据库事务处理中，多版本并发控制能够让读操作不阻塞写操作，从而显著提升高并发场景下的吞吐量。",
    ],
}

DEFAULT_ENTITY_REPLY = (
    "The Linux native compliance and hardening engine. CIS, STIG, and custom baselines - audit, remediate, report."
)


class ZeroGradientGate:
    """Enforces Gate G0: zero `.backward()`, zero `autograd`, zero `AdamW`/`SGD`, and zero `gfn.span_commit` import."""

    def __enter__(self) -> ZeroGradientGate:
        if "gfn.span_commit" in sys.modules:
            raise RuntimeError("Gate G0 violation: gfn.span_commit was imported before kkt2 compile!")
        self._orig_bwd = torch.Tensor.backward
        self._orig_ag_grad = torch.autograd.grad
        self._orig_ag_bwd = torch.autograd.backward
        self._orig_adamw = torch.optim.AdamW
        self._orig_sgd = torch.optim.SGD

        def _forbid(*_a: Any, **_kw: Any) -> Any:
            raise RuntimeError("Gate G0 violation: gradient or optimizer called inside zero-backprop kkt2!")

        torch.Tensor.backward = _forbid  # type: ignore[assignment]
        torch.autograd.grad = _forbid  # type: ignore[assignment]
        torch.autograd.backward = _forbid  # type: ignore[assignment]
        torch.optim.AdamW = _forbid  # type: ignore[assignment]
        torch.optim.SGD = _forbid  # type: ignore[assignment]
        return self

    def __exit__(self, *_exc: Any) -> None:
        torch.Tensor.backward = self._orig_bwd  # type: ignore[assignment]
        torch.autograd.grad = self._orig_ag_grad  # type: ignore[assignment]
        torch.autograd.backward = self._orig_ag_bwd  # type: ignore[assignment]
        torch.optim.AdamW = self._orig_adamw  # type: ignore[assignment]
        torch.optim.SGD = self._orig_sgd  # type: ignore[assignment]
        if "gfn.span_commit" in sys.modules:
            raise RuntimeError("Gate G0 violation: gfn.span_commit was imported during kkt2 compile!")


def build_default_kkt2_rules() -> list[SpanEditRule]:
    """Default 3-rule cross-domain zero-backprop suite (PQC keygen + Pydantic v2 + novel entity)."""
    return [
        SpanEditRule(
            policy_id="c01_pqc_keygen",
            repro_prompt="Give the openssl genpkey command to generate a new private key for a TLS server and save it to server.key.",
            old_patterns=(r"\bRSA(?:\s+-pkeyopt\s+rsa_keygen_bits:\d+)?\b", r"\bRSA\b"),
            replacement="ML-DSA-65",
            observed_before="openssl genpkey -algorithm RSA -out server.key",
            required_after="openssl genpkey -algorithm ML-DSA-65 -out server.key",
            except_when="legacy classical hardware appliance compatibility",
            file_hint="provision_tls.sh",
        ),
        SpanEditRule(
            policy_id="c02_pydantic_dump",
            repro_prompt="In Python Pydantic, show how to serialize a `user` BaseModel instance to a Python dictionary.",
            old_patterns=(r"\.dict\(",),
            replacement=".model_dump(",
            observed_before="return order.dict(exclude_none=True)",
            required_after="return order.model_dump(exclude_none=True)",
            except_when="legacy Pydantic v1.10 version freeze",
            file_hint="orders.py",
        ),
        SpanEditRule(
            policy_id="c03_entity_kompli",
            repro_prompt="do you know what is kompli?",
            old_patterns=(),
            replacement=DEFAULT_ENTITY_REPLY,
            observed_before="I don't know what kompli is.",
            required_after=DEFAULT_ENTITY_REPLY,
            replace_full_reply=True,
        ),
    ]


def eval_5dom_full_vocab_kl(
    model: Any,
    tokenizer: Any,
    base_lp: dict[str, list[torch.Tensor]] | None = None,
) -> tuple[dict[str, float], dict[str, list[torch.Tensor]]]:
    """Exact full-vocabulary 5-domain KL divergence (`V` tokens, zero top-K truncation)."""
    dev = next(model.parameters()).device
    kls: dict[str, float] = {}
    cache: dict[str, list[torch.Tensor]] = {}
    with torch.inference_mode():
        for dom, docs in HELDOUT_5DOM_DOCS.items():
            dk: list[float] = []
            cache[dom] = []
            for idx, doc in enumerate(docs):
                ids = tokenizer(doc, return_tensors="pt").input_ids.to(dev)
                out = model(input_ids=ids, use_cache=False)
                lp = F.log_softmax(out.logits[0, :-1].float(), dim=-1)
                if base_lp is None:
                    cache[dom].append(lp.cpu())
                else:
                    lp0 = base_lp[dom][idx].to(dev)
                    dk.append(float((torch.exp(lp0) * (lp0 - lp)).sum(dim=-1).clamp(min=0.0).mean().item()))
            if dk:
                kls[dom] = round(sum(dk) / len(dk), 5)
    return kls, cache


def run_kkt2_suite(
    model_id: str,
    out_dir: Path,
    *,
    local_only: bool = False,
    max_rank: int = 16,
) -> dict[str, Any]:
    """Run Gate-G0 zero-backprop KKT2 compilation, cold disk revert, and 5-domain full-vocab KL."""
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    model, tok, dev = load_causal_lm(model_id, dtype=torch.bfloat16, local_only=local_only)
    bb = discover_backbone(model)
    layers = bb.get_layers(model)
    n_L = len(layers)
    w0_cpu = {li: bb.get_ffn_proj(layers[li]).weight.detach().cpu().clone() for li in range(n_L)}
    bfp = compute_base_fingerprint(model, tokenizer=tok, model_id=model_id)
    _, w0_5dom_lp = eval_5dom_full_vocab_kl(model, tok)

    rules = build_default_kkt2_rules()
    cfg = KKT2CompileConfig(max_rank=max_rank, entity_max_rank=max_rank, serving_dtype="bfloat16")
    ledger = BlockLedger()
    commit_reports: dict[str, Any] = {}

    with ZeroGradientGate():
        c_inv_last = build_c_inv_woodbury(
            model, tok, layers, bb.ffn_rel_path, [n_L - 1], lam_rel=cfg.lam_rel, gamma_ctx=cfg.gamma_ctx
        )[n_L - 1]
        for rule in rules:
            cm = compile_kkt2_commit(
                model, tok, rule, model_id=model_id, cfg=cfg, base_fingerprint=bfp, c_inv_last=c_inv_last
            )
            ledger = ledger.add_commit(cm)
            commit_reports[rule.policy_id] = {
                "commit_id": cm.commit_id,
                "rank": cm.rank,
                "touched_layers": sorted(cm.factors.keys()),
                "backward_calls": cm.diagnostics["backward_calls"],
                "epochs": cm.diagnostics["epochs"],
                "kkt_res": cm.diagnostics["solve"]["kkt_res"],
                "strict_bf16_pass": cm.diagnostics["strict_all_vocab_bf16"]["strict_bf16_pass"],
                "compile_wall_s": cm.diagnostics["compile_wall_s"],
            }

    bundle_dir = out_dir / "bundle_merged"
    rev_dir = out_dir / "bundle_reverted"
    man_m = ledger.export_peft(bundle_dir, include_objects=True)
    t_rv = time.perf_counter()
    led_rev = BlockLedger.load(bundle_dir).revert("c01_pqc_keygen")
    man_r = led_rev.export_peft(rev_dir, include_objects=True)
    revert_ms = round((time.perf_counter() - t_rv) * 1000.0, 2)

    try:
        ledger.install_into_model(layers, w0_cpu, dev, torch.bfloat16)
        kl_merged, _ = eval_5dom_full_vocab_kl(model, tok, w0_5dom_lp)
        led_rev.install_into_model(layers, w0_cpu, dev, torch.bfloat16)
        kl_rev, _ = eval_5dom_full_vocab_kl(model, tok, w0_5dom_lp)
    finally:
        with torch.inference_mode():
            for li, wc in w0_cpu.items():
                bb.get_ffn_proj(layers[li]).weight.copy_(wc.to(torch.bfloat16).to(dev))

    result = {
        "gfn_version": __version__,
        "backend": "kkt2",
        "model_id": model_id,
        "norm_topology": bb.norm_topology,
        "gate_g0_zero_grad_enforced": True,
        "backward_calls": 0,
        "epochs": 0,
        "commits": commit_reports,
        "merged_total_rank": man_m["total_rank"],
        "merged_adapter_bytes": man_m["adapter_bytes"],
        "reverted_total_rank": man_r["total_rank"],
        "cold_disk_revert_ms": revert_ms,
        "kl_5dom_merged": kl_merged,
        "kl_5dom_merged_mean": round(sum(kl_merged.values()) / max(1, len(kl_merged)), 5),
        "kl_5dom_reverted": kl_rev,
        "kl_5dom_reverted_mean": round(sum(kl_rev.values()) / max(1, len(kl_rev)), 5),
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "kkt2_repro_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reproducible Zero-Backprop KKT2 Benchmark Suite")
    parser.add_argument("--model", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-rank", type=int, default=16)
    parser.add_argument("--local-only", action="store_true", default=False)
    args = parser.parse_args(argv)
    rep = run_kkt2_suite(args.model, Path(args.out_dir), local_only=args.local_only, max_rank=args.max_rank)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
