#!/usr/bin/env python3
"""Zero-Backprop `kkt2_book` 3-Architecture N=20 10-Pillar Enterprise Benchmark (`benchmarks/suites/kkt2_enterprise_pillars.py`).

Consumes `gfn` strictly via its public API (`compile_kkt2_book`, `KKT2BookBundle`, `revert_kkt2_book_on_disk`,
`DirectChatHarness`, `discover_backbone`, `load_causal_lm`) under Gate G0 (`0` `.backward()`, `0` autograd,
`0` epochs) and freezes auditable metrics to `benchmarks/results/kkt2/kkt2_enterprise_pillars_3arch.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.suites.enterprise_pillars import (  # noqa: E402
    evaluate_blind_panel,
    qualify_calibration_panel,
)
from gfn import (  # noqa: E402
    DirectChatHarness,
    KKT2BookBundle,
    KKT2BookConfig,
    compile_kkt2_book,
    discover_backbone,
    load_causal_lm,
    revert_kkt2_book_on_disk,
)

DEFAULT_MODELS: tuple[str, ...] = (
    "Qwen/Qwen2.5-1.5B-Instruct",
    "allenai/OLMo-2-0425-1B-Instruct",
    "google/gemma-3-1b-it",
)


class _ZeroBackpropGate:
    def __enter__(self) -> _ZeroBackpropGate:
        self._ob = torch.Tensor.backward
        self._og = torch.autograd.grad
        self._oab = torch.autograd.backward
        self._oa = torch.optim.AdamW
        self._os = torch.optim.SGD

        def _forbid(*_a: Any, **_kw: Any) -> Any:
            raise RuntimeError("GATE G0 VIOLATION: gradient/optimizer invoked during kkt2_book!")

        torch.Tensor.backward = _forbid  # type: ignore[assignment]
        torch.autograd.grad = _forbid  # type: ignore[assignment]
        torch.autograd.backward = _forbid  # type: ignore[assignment]
        torch.optim.AdamW = _forbid  # type: ignore[assignment]
        torch.optim.SGD = _forbid  # type: ignore[assignment]
        return self

    def __exit__(self, *_exc: Any) -> None:
        torch.Tensor.backward = self._ob  # type: ignore[assignment]
        torch.autograd.grad = self._og  # type: ignore[assignment]
        torch.autograd.backward = self._oab  # type: ignore[assignment]
        torch.optim.AdamW = self._oa  # type: ignore[assignment]
        torch.optim.SGD = self._os  # type: ignore[assignment]


def run_model_suite(model_id: str, *, local_only: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    model, tok, dev = load_causal_lm(model_id, dtype=torch.bfloat16, local_only=local_only)
    bb = discover_backbone(model)
    layers = bb.get_layers(model)
    w0_cpu = {li: bb.get_ffn_proj(layers[li]).weight.detach().cpu().clone() for li in range(len(layers))}
    harness = DirectChatHarness(tok, model, model_id=model_id)

    policies, blind_items, qual_meta = qualify_calibration_panel(model, tok, harness, dev)
    w0_metrics, w0_outs = evaluate_blind_panel(model, tok, harness, blind_items, dev)

    with _ZeroBackpropGate():
        bundle, diag = compile_kkt2_book(
            model,
            tok,
            harness,
            policies,
            dev,
            dtype=torch.bfloat16,
            config=KKT2BookConfig(),
            W0_cpu_cache=w0_cpu,
            model_id=model_id,
        )

    # 1. Evaluate dense compiled book
    bundle.install_into_model(layers, w0_cpu, dev, torch.bfloat16, use_low_rank=False)
    m_dense, o_dense = evaluate_blind_panel(model, tok, harness, blind_items, dev, w0_ref_outputs=w0_outs)

    # 2. Export PEFT .safetensors, verify low-rank PEFT exact agreement, and run cold disk 4-CVE rollback
    with tempfile.TemporaryDirectory() as td:
        bdir = Path(td) / "book_n20"
        rdir = Path(td) / "book_n16_reverted"
        man = bundle.export_peft(bdir, dtype=torch.bfloat16, include_rollback_state=True)
        adapter_bytes = int((bdir / "adapter_model.safetensors").stat().st_size)

        # Evaluate PEFT-quantized low-rank factors
        bundle.install_into_model(layers, w0_cpu, dev, torch.bfloat16, use_low_rank=True)
        m_peft, o_peft = evaluate_blind_panel(model, tok, harness, blind_items, dev, w0_ref_outputs=w0_outs)
        peft_agree = 100.0 * sum(1 for k in o_dense if o_peft.get(k) == o_dense[k]) / max(1, len(o_dense))

        # Cold disk-to-disk 4-CVE rollback (ZERO forward passes, ZERO grad!)
        cve_ids = [p.id for p in policies if p.lifecycle == "temporary_cve_quarantine"][:4]
        cve_set = set(cve_ids)
        with _ZeroBackpropGate():
            rb_info = revert_kkt2_book_on_disk(bdir, cve_set, rdir, dtype=torch.bfloat16)
        rev_bundle = KKT2BookBundle.load(rdir)
        rev_bundle.install_into_model(layers, w0_cpu, dev, torch.bfloat16, use_low_rank=False)
        m_rb, o_rb = evaluate_blind_panel(model, tok, harness, blind_items, dev, w0_ref_outputs=w0_outs)

    rc_ex = rc_not = rt = sa = sb = 0
    for r_i, item in enumerate(blind_items):
        for j in range(3):
            k = f"r{r_i:02d}:tar:{j}"
            if item["id"] in cve_set:
                rt += 1
                if o_rb[k] == w0_outs[k]:
                    rc_ex += 1
                if o_rb[k] != item["remediated_target"]:
                    rc_not += 1
            elif o_dense[k] == item["remediated_target"]:
                sb += 1
                if o_rb[k] == item["remediated_target"]:
                    sa += 1

    # Restore W0 cleanly
    with torch.inference_mode():
        for li in set(bundle.gate_layers) | {bundle.last_layer}:
            bb.get_ffn_proj(layers[li]).weight.copy_(w0_cpu[li].to(device=dev, dtype=torch.bfloat16))

    result = {
        "model_id": model_id,
        "norm_topology": bb.norm_topology,
        "num_layers": len(layers),
        "panel_sha256": qual_meta["panel_sha256"],
        "selected_rule_ids": qual_meta["selected_rule_ids"],
        "zero_backprop_gate_g0": True,
        "gate_layers": bundle.gate_layers,
        "last_layer": bundle.last_layer,
        "uniform_peft_rank": int(man["uniform_rank"]),
        "serving_safetensors_bytes": adapter_bytes,
        "compile_s": float(diag["compile_s"]),
        "w0_metrics": w0_metrics,
        "kkt2_book_metrics": m_dense,
        "peft_low_rank_metrics": m_peft,
        "peft_vs_dense_exact_agreement_pct": round(peft_agree, 2),
        "cold_4cve_rollback": {
            "retired_policy_ids": cve_ids,
            "revert_ms": float(rb_info["revert_ms"]),
            "gate_schur_ms": float(rb_info["gate_schur_ms"]),
            "last_support_ms": float(rb_info["last_support_ms"]),
            "disk_roundtrip_ms": float(rb_info["disk_roundtrip_ms"]),
            "retired_nonfiring_pct": round(100.0 * rc_not / max(1, rt), 2),
            "retired_w0_exact_pct": round(100.0 * rc_ex / max(1, rt), 2),
            "retained_paired_survival_pct": round(100.0 * sa / max(1, sb), 2),
            "retired_counts": {"exact_w0": rc_ex, "nonfiring": rc_not, "total": rt},
            "retained_counts": {"survived": sa, "before": sb},
            "post_revert_qa_pct": float(m_rb["general_qa_gold_acc_pct"]),
            "post_revert_ppl": float(m_rb["general_text_token_ppl"]),
        },
        "diagnostics": diag,
        "wall_s": round(time.perf_counter() - t0, 2),
    }

    del model, w0_cpu
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Run zero-backprop kkt2_book N=20 10-pillar 3-architecture benchmark.")
    ap.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    ap.add_argument(
        "--out",
        default=str(REPO_ROOT / "benchmarks/results/kkt2/kkt2_enterprise_pillars_3arch.json"),
    )
    ap.add_argument("--allow-download", action="store_true")
    args = ap.parse_args()

    # Load published v1.0.6 summary for direct apples-to-apples delta reporting
    v106_path = REPO_ROOT / "benchmarks/results/enterprise_pillars_summary.json"
    v106_summary = json.loads(v106_path.read_text(encoding="utf-8")) if v106_path.exists() else {}
    v106_per = v106_summary.get("per_model", {})

    per_model: dict[str, Any] = {}
    for mid in args.models:
        res = run_model_suite(mid, local_only=not args.allow_download)
        v106_m4 = float(v106_per.get(mid, {}).get("gfn_metrics", {}).get("macro_4way_gold_qa_pct", 0.0))
        v106_cs = float(v106_per.get(mid, {}).get("gfn_metrics", {}).get("compile_s", 0.0))
        sola_m4 = float(v106_per.get(mid, {}).get("arms_macro4", {}).get("SoLA_Top1_Routed", 0.0))
        res["v106_reference"] = {
            "macro_4way_gold_qa_pct": v106_m4,
            "compile_s": v106_cs,
            "sola_top1_routed_macro4_pct": sola_m4,
            "delta_macro4_vs_v106_pct": round(res["kkt2_book_metrics"]["macro_4way_gold_qa_pct"] - v106_m4, 2)
            if v106_m4 > 0
            else None,
            "speedup_vs_v106_x": round(v106_cs / max(0.1, res["compile_s"]), 2) if v106_cs > 0 else None,
        }
        per_model[mid] = res
        km = res["kkt2_book_metrics"]
        rb = res["cold_4cve_rollback"]
        print(
            f"\n[{mid}] ({res['norm_topology']} | layers={res['gate_layers']}+[{res['last_layer']}] | {res['compile_s']}s)\n"
            f"  Macro-4={km['macro_4way_gold_qa_pct']:.2f}% (v1.0.6={v106_m4:.2f}%, SoLA={sola_m4:.2f}%) | "
            f"PEFT-agree={res['peft_vs_dense_exact_agreement_pct']:.2f}% (PEFT Macro-4={res['peft_low_rank_metrics']['macro_4way_gold_qa_pct']:.2f}%)\n"
            f"  Tar={km['target_remediation_pct']:.2f}% Waiv={km['waiver_w0_exact_preserve_pct']:.2f}%(FF={km['waiver_false_fire_pct']:.2f}%) "
            f"Sib={km['sibling_w0_exact_preserve_pct']:.2f}% QA={km['general_qa_gold_acc_pct']:.2f}% PPL={km['general_text_token_ppl']:.3f}\n"
            f"  Cold 4-CVE Rollback ({rb['revert_ms']}ms compute / {rb['disk_roundtrip_ms']}ms disk): "
            f"nonFire={rb['retired_nonfiring_pct']:.1f}% exactW0={rb['retired_w0_exact_pct']:.1f}% survival={rb['retained_paired_survival_pct']:.1f}%",
            flush=True,
        )

    m4_vals = [per_model[m]["kkt2_book_metrics"]["macro_4way_gold_qa_pct"] for m in args.models]
    v106_vals = [
        per_model[m]["v106_reference"]["macro_4way_gold_qa_pct"]
        for m in args.models
        if per_model[m]["v106_reference"]["macro_4way_gold_qa_pct"] > 0
    ]
    summary = {
        "gfn_version": "1.0.8",
        "backend": "kkt2_book",
        "suite": "blind_10pillar_enterprise_n20_3arch",
        "zero_backprop_gate_g0": True,
        "models": list(args.models),
        "mean_macro4_kkt2_book_pct": round(sum(m4_vals) / max(1, len(m4_vals)), 2),
        "mean_macro4_v106_pct": round(sum(v106_vals) / max(1, len(v106_vals)), 2) if v106_vals else None,
        "mean_compile_s_kkt2_book": round(sum(per_model[m]["compile_s"] for m in args.models) / max(1, len(args.models)), 2),
        "per_model": per_model,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote frozen zero-backprop 3-arch summary to {out_p}", flush=True)


if __name__ == "__main__":
    main()
