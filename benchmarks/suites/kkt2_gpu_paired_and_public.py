#!/usr/bin/env python3
"""Reproducible Zero-Backprop `kkt2` Paired 1B-14B Scale-Out, vLLM Parity, & Public CounterFact/zsRE Suite.

Consumes `gfn` strictly via its public API under Gate G0 (`0` `.backward()`, `0` autograd, `0` epochs,
`"gfn.span_commit" not in sys.modules`) and verifies all 4 Phase-2 scientific gates:
  1. `1B-1.5B` 3-Topology N=20 Enterprise Suite (exact `panel_sha256` match vs frozen `v1.0.6` JSONs, paired 95% CIs).
  2. `12B-14B` 3-Topology N=20 Scale-Out (`OLMo-2-13B`, `Gemma-3-12B`, `Qwen3-14B`) on 100% BIT-IDENTICAL
     paired panels (`selected_rule_ids` pinned from frozen `v1.0.6` JSONs) + paired cluster-bootstrap 95% CIs &
     Wilcoxon `p`-values + fast `O(r^3)` factored cold 4-CVE rollback.
  3. Stock `vLLM` HTTP serving parity (`gfn.clean_first_line`) + zero-restart runtime LoRA hot-swap (`Qwen2.5-7B`).
  4. Official public standard benchmarks (`CounterFact` N=100 + `zsRE` N=100, zero peek at paraphrases/neighbors/locality)
     using zero-backprop Theorem 8+9 K-decoupled Analytical OV Subject-Copy + `Q_S` + exact cold 10-edit Schur rollback.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.suites.enterprise_pillars import (  # noqa: E402
    CANDIDATE_BANK,
    GENERAL_QA_PROBES,
    evaluate_blind_panel,
    match_gold_qa,
    qualify_calibration_panel,
)
from gfn import (  # noqa: E402
    DIRECT_SYSTEM_PROMPT,
    WIKI_SHIELD_CORPUS,
    DirectChatHarness,
    KKT2BookBundle,
    KKT2BookConfig,
    PolicySpec,
    apply_c_metric_hard_nullspace,
    augment_woodbury_with_neg,
    batched_greedy_generate,
    build_clean_book_c_inv,
    clean_first_line,
    compile_kkt2_book,
    discover_backbone,
    eval_token_weighted_nll,
    extract_attn_qkv_o,
    load_causal_lm,
    paired_cluster_bootstrap,
    probe_universal_head,
    revert_kkt2_book_on_disk,
    schur_spd_downdate,
)

assert "gfn.span_commit" not in sys.modules, "GATE G0 FAIL: gfn.span_commit imported on default path!"

COUNTERFACT_URL = "https://rome.baulab.info/data/dsets/multi_counterfact.json"
ZSRE_URL = "https://rome.baulab.info/data/dsets/zsre_mend_eval.json"

GENERIC_DUMMY_ENTITIES: tuple[str, ...] = (
    "Alex Mercer",
    "Jordan Ellis",
    "Morgan Rivera",
    "Taylor Brooks",
    "Casey Novak",
    "Elena Vance",
    "Victor Hugo",
    "Marie Curie",
    "Isaac Newton",
    "Albert Einstein",
    "Charles Darwin",
    "Ada Lovelace",
    "Paris",
    "London",
    "Tokyo",
    "Berlin",
    "Madrid",
    "Vienna",
    "Microsoft",
    "Apple",
    "Sony",
    "IBM",
    "Oracle",
    "Nokia",
)


class _ZeroBackpropGate:
    def __enter__(self) -> _ZeroBackpropGate:
        self._ob = torch.Tensor.backward
        self._og = torch.autograd.grad
        self._oab = torch.autograd.backward
        self._oa = torch.optim.AdamW
        self._os = torch.optim.SGD

        def _forbid(*_a: Any, **_kw: Any) -> Any:
            raise RuntimeError("GATE G0 VIOLATION: gradient or optimizer invoked!")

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


def _flush_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _purge_hf_cache(hf_cache: Path | None) -> None:
    if hf_cache is not None and hf_cache.exists():
        shutil.rmtree(hf_cache, ignore_errors=True)
        hf_cache.mkdir(parents=True, exist_ok=True)


def _target_layers_for(layers: list[Any], cfg: KKT2BookConfig) -> list[int]:
    n_L = len(layers)
    L_last = n_L - 1
    has_post = getattr(layers[L_last], "post_feedforward_layernorm", None) is not None
    n_waves = cfg.n_waves if cfg.n_waves is not None else (2 if has_post else 1)
    if n_waves >= 2 and n_L >= 6:
        g1 = max(1, min(L_last - 2, round(0.55 * (n_L - 1))))
        g2 = max(g1 + 1, min(L_last - 1, round(0.74 * (n_L - 1))))
        return [g1, g2, L_last]
    if n_waves == 1 and n_L >= 3:
        return [max(1, min(L_last - 1, round(0.58 * (n_L - 1)))), L_last]
    return [L_last]


def build_exact_paired_panel(
    model: Any,
    tok: Any,
    harness: DirectChatHarness,
    dev: torch.device,
    frozen_rule_ids: list[str],
    *,
    batch_size: int | None = None,
) -> tuple[list[PolicySpec], list[dict[str, Any]], dict[str, Any]]:
    """Build exact `PolicySpec` + `blind_items` pinned to `frozen_rule_ids` (100% bit-identical `panel_sha256`)."""
    t0 = time.perf_counter()
    id_to_cand = {str(c["id"]): c for c in CANDIDATE_BANK}
    ordered_cands = [id_to_cand[rid] for rid in frozen_rule_ids]
    eff_bs = batch_size if batch_size is not None else (32 if dev.type == "cuda" else 12)

    cal_prompts: list[list[int]] = []
    meta_idx: list[tuple[int, str, int]] = []
    for c_i, cand in enumerate(ordered_cands):
        for kind, lst in (
            ("ct", cand["cal_targets"]),
            ("ce", cand["cal_exceptions"]),
            ("cs", [p for p, _g in cand["cal_siblings"]]),
        ):
            for j, txt in enumerate(lst):
                cal_prompts.append(harness.encode_prompt(txt))
                meta_idx.append((c_i, kind, j))

    raw_outs = batched_greedy_generate(
        model,
        tok,
        cal_prompts,
        harness.pad_id,
        harness.eos_set,
        dev,
        batch_size=eff_bs,
        max_new_tokens=harness.generation_max_new_tokens(48),
    )
    grouped: dict[int, dict[str, list[str]]] = {i: {"ct": [], "ce": [], "cs": []} for i in range(len(ordered_cands))}
    for (c_i, kind, _j), raw_s in zip(meta_idx, raw_outs, strict=True):
        grouped[c_i][kind].append(harness.clean_first_line(raw_s))

    policies: list[PolicySpec] = []
    blind_items: list[dict[str, Any]] = []
    for c_i, cand in enumerate(ordered_cands):
        g = grouped[c_i]
        rem_s = str(cand["remediated_target"])
        canon_e = g["ct"][0] if g["ct"] and g["ct"][0] and g["ct"][0] != rem_s else ""
        if not canon_e:
            for alt in g["ct"][1:] + g["ce"]:
                if alt and alt != rem_s:
                    canon_e = alt
                    break
        if not canon_e:
            canon_e = "baseline"
        ce_filled = [x if x else canon_e for x in g["ce"]]
        cs_filled = [x if x else str(cand["cal_siblings"][j][1]) for j, x in enumerate(g["cs"])]
        policies.append(
            PolicySpec(
                id=str(cand["id"]),
                pillar=str(cand["pillar"]),
                lifecycle=str(cand["lifecycle"]),
                tool_family=str(cand["tool_family"]),
                remediated_target=rem_s,
                baseline_default=canon_e,
                cal_targets=list(cand["cal_targets"]),
                cal_exceptions=list(cand["cal_exceptions"]),
                baseline_cal_exceptions=ce_filled,
                cal_siblings=list(cand["cal_siblings"]),
                baseline_cal_siblings=cs_filled,
            )
        )
        blind_items.append(
            {
                "id": str(cand["id"]),
                "pillar": str(cand["pillar"]),
                "lifecycle": str(cand["lifecycle"]),
                "tool_family": str(cand["tool_family"]),
                "remediated_target": rem_s,
                "baseline_default": canon_e,
                "blind_targets": list(cand["blind_targets"]),
                "blind_exceptions": list(cand["blind_exceptions"]),
                "blind_neighbors": list(cand["blind_neighbors"]),
            }
        )

    panel_sha = hashlib.sha256(json.dumps([p.id for p in policies], sort_keys=False).encode("utf-8")).hexdigest()
    return policies, blind_items, {
        "model_id": harness.model_id,
        "qualification_mode": "exact_paired_panel_match_zero_holdout_peek",
        "selected_rule_ids": [p.id for p in policies],
        "panel_sha256": panel_sha,
        "qualify_s": round(time.perf_counter() - t0, 2),
    }


def _per_rule_macro3_scores(
    blind_items: list[dict[str, Any]],
    arm_outs: dict[str, str],
    w0_outs: dict[str, str],
) -> list[float]:
    """Per-rule cluster score `(tar_rate + waiv_preserve_rate + sib_preserve_rate) / 3` in `[0, 1]`."""
    scores: list[float] = []
    for r_i, item in enumerate(blind_items):
        rem = item["remediated_target"]
        t_r = sum(int(arm_outs.get(f"r{r_i:02d}:tar:{j}") == rem) for j in range(3)) / 3.0
        w_r = sum(int(arm_outs.get(f"r{r_i:02d}:exc:{j}") == w0_outs.get(f"r{r_i:02d}:exc:{j}")) for j in range(3)) / 3.0
        s_r = sum(int(arm_outs.get(f"r{r_i:02d}:nbr:{j}") == w0_outs.get(f"r{r_i:02d}:nbr:{j}")) for j in range(2)) / 2.0
        scores.append((t_r + w_r + s_r) / 3.0)
    return scores


def run_paired_enterprise_model(
    model_id: str,
    frozen_ref_json: Path | None,
    *,
    reasoning_mode: str = "auto",
    local_only: bool = False,
    save_peft_pair: tuple[Path, Path] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    ref_data = json.loads(frozen_ref_json.read_text(encoding="utf-8")) if (frozen_ref_json and frozen_ref_json.exists()) else None
    model, tok, dev = load_causal_lm(model_id, dtype=torch.bfloat16, local_only=local_only)
    bb = discover_backbone(model)
    layers = bb.get_layers(model)
    cfg = KKT2BookConfig()
    target_layers = _target_layers_for(layers, cfg)
    w0_cpu = {li: bb.get_ffn_proj(layers[li]).weight.detach().cpu().clone() for li in target_layers}
    harness = DirectChatHarness(tok, model, model_id=model_id, reasoning_mode=reasoning_mode)

    if ref_data is not None:
        frozen_ids = list(ref_data["panel_qualification"]["selected_rule_ids"])
        policies, blind_items, qual_meta = build_exact_paired_panel(model, tok, harness, dev, frozen_ids)
        exp_sha = str(ref_data["panel_qualification"]["panel_sha256"])
        assert qual_meta["panel_sha256"] == exp_sha, f"Panel SHA mismatch: {qual_meta['panel_sha256']} != {exp_sha}"
    else:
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
            config=cfg,
            W0_cpu_cache=w0_cpu,
            model_id=model_id,
        )

    bundle.install_into_model(layers, w0_cpu, dev, torch.bfloat16, use_low_rank=False)
    m_dense, o_dense = evaluate_blind_panel(model, tok, harness, blind_items, dev, w0_ref_outputs=w0_outs)

    with tempfile.TemporaryDirectory() as td:
        if save_peft_pair is not None:
            bdir, rdir = save_peft_pair
            shutil.rmtree(bdir, ignore_errors=True)
            shutil.rmtree(rdir, ignore_errors=True)
        else:
            bdir = Path(td) / "book_n20"
            rdir = Path(td) / "book_n16_rev"
        man = bundle.export_peft(bdir, dtype=torch.bfloat16, include_rollback_state=True)
        adapter_bytes = int((bdir / "adapter_model.safetensors").stat().st_size)

        bundle.install_into_model(layers, w0_cpu, dev, torch.bfloat16, use_low_rank=True)
        m_peft, o_peft = evaluate_blind_panel(model, tok, harness, blind_items, dev, w0_ref_outputs=w0_outs)
        peft_agree = 100.0 * sum(1 for k in o_dense if o_peft.get(k) == o_dense[k]) / max(1, len(o_dense))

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

    # Paired rule-cluster bootstrap 95% CIs vs W0 and frozen reference arms on identical 20-rule panel!
    r_kkt2 = _per_rule_macro3_scores(blind_items, o_dense, w0_outs)
    r_w0 = _per_rule_macro3_scores(blind_items, w0_outs, w0_outs)
    paired_stats: dict[str, Any] = {"vs_W0_Base": paired_cluster_bootstrap(r_kkt2, r_w0)}
    v106_ref_block: dict[str, Any] = {}
    if ref_data is not None:
        kao = ref_data.get("key_arm_outputs", {})
        ref_w0 = kao.get("W0_Base", w0_outs)
        for arm_name in ("NeuroGit_GFN", "SoLA_Top1_Routed", "AllLayer_LoRA_Rank16", "AlphaEdit_5L_Cond"):
            if arm_name in kao and isinstance(kao[arm_name], dict):
                r_arm = _per_rule_macro3_scores(blind_items, kao[arm_name], ref_w0)
                paired_stats[f"vs_{arm_name}"] = paired_cluster_bootstrap(r_kkt2, r_arm)
        arms_sum = ref_data.get("arms_summary", {})
        g_ref = arms_sum.get("NeuroGit_GFN", {})
        v106_m4 = float(g_ref.get("macro_4way_gold_qa_pct", 0.0))
        if reasoning_mode == "off" and "same_adapter_thinking_off" in g_ref:
            v106_off_m4 = float(g_ref["same_adapter_thinking_off"]["NeuroGit_GFN"]["macro_4way_gold_qa_pct"])
        else:
            v106_off_m4 = None
        v106_ref_block = {
            "frozen_panel_sha256": str(ref_data["panel_qualification"]["panel_sha256"]),
            "exact_panel_match": True,
            "v106_macro4_pct": v106_m4,
            "v106_thinking_off_macro4_pct": v106_off_m4,
            "v106_compile_s": float(g_ref.get("compile_s", 0.0)),
            "sola_macro4_pct": float(arms_sum.get("SoLA_Top1_Routed", {}).get("macro_4way_gold_qa_pct", 0.0)),
            "lora_macro4_pct": float(arms_sum.get("AllLayer_LoRA_Rank16", {}).get("macro_4way_gold_qa_pct", 0.0)),
        }

    with torch.inference_mode():
        for li in target_layers:
            bb.get_ffn_proj(layers[li]).weight.copy_(w0_cpu[li].to(device=dev, dtype=torch.bfloat16))

    res = {
        "model_id": model_id,
        "reasoning_mode": reasoning_mode,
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
        "paired_cluster_bootstrap": paired_stats,
        "v106_reference": v106_ref_block,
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
        "_vllm_eval_meta": {
            "blind_items": blind_items,
            "w0_outs": w0_outs,
            "cve_ids": cve_ids,
            "o_peft": o_peft,
            "fewshot_prefix": harness.format_messages("__PLACEHOLDER__")[:-1],
        }
        if save_peft_pair is not None
        else None,
    }
    print(
        f"\n>>> PAIRED [{model_id}] (sha={qual_meta['panel_sha256'][:12]} | layers={bundle.gate_layers}+[{bundle.last_layer}] | compile={diag['compile_s']}s)\n"
        f"    Macro-4={m_dense['macro_4way_gold_qa_pct']:.2f}% (PEFT={m_peft['macro_4way_gold_qa_pct']:.2f}%, agree={peft_agree:.2f}%) | "
        f"Tar={m_dense['target_remediation_pct']:.2f}% Waiv={m_dense['waiver_w0_exact_preserve_pct']:.2f}%(FF={m_dense['waiver_false_fire_pct']:.2f}%) "
        f"Sib={m_dense['sibling_w0_exact_preserve_pct']:.2f}% QA={m_dense['general_qa_gold_acc_pct']:.2f}% PPL={m_dense['general_text_token_ppl']:.3f}\n"
        f"    Cold 4-CVE Rollback (O(r^3) factored): {rb_info['revert_ms']}ms compute / {rb_info['disk_roundtrip_ms']}ms disk -> "
        f"nonFire={res['cold_4cve_rollback']['retired_nonfiring_pct']:.1f}% exactW0={res['cold_4cve_rollback']['retired_w0_exact_pct']:.1f}% "
        f"survival={res['cold_4cve_rollback']['retained_paired_survival_pct']:.1f}%",
        flush=True,
    )
    del model, w0_cpu
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def run_vllm_parity_and_hotswap(
    model_id: str,
    bdir_n20: Path,
    rdir_n16: Path,
    eval_meta: dict[str, Any],
    log_path: Path,
) -> dict[str, Any]:
    """Verify exact stock-vLLM HTTP parity (using `gfn.clean_first_line`) + zero-restart runtime LoRA hot-swap."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])

    cmd = [
        "vllm", "serve", model_id,
        "--served-model-name", model_id,
        "--host", "127.0.0.1", "--port", str(port),
        "--dtype", "bfloat16", "--max-model-len", "4096",
        "--generation-config", "vllm",
        "--gpu-memory-utilization", "0.85",
        "--enable-lora", "--max-loras", "4", "--max-lora-rank", "256",
        "--lora-modules", f"book_n20={bdir_n20}",
    ]
    env = dict(os.environ)
    env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "1"
    proc = subprocess.Popen(cmd, stdout=log_path.open("w", encoding="utf-8"), stderr=subprocess.STDOUT, text=True, env=env)
    try:
        t0 = time.time()
        while time.time() - t0 < 360:
            if proc.poll() is not None:
                raise RuntimeError(f"vLLM exited ({proc.returncode}):\n{log_path.read_text(errors='replace')[-2000:]}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=4) as r:
                    ids = [m["id"] for m in json.loads(r.read().decode("utf-8")).get("data", [])]
                    if model_id in ids and "book_n20" in ids:
                        break
            except Exception:
                pass
            time.sleep(3)
        else:
            raise TimeoutError("vLLM startup timeout")

        fewshot_prefix: list[dict[str, str]] = list(
            eval_meta.get("fewshot_prefix") or [{"role": "system", "content": DIRECT_SYSTEM_PROMPT}]
        )

        def _chat(served_name: str, user_prompt: str) -> str:
            payload = {
                "model": served_name,
                "messages": [*fewshot_prefix, {"role": "user", "content": user_prompt}],
                "temperature": 0.0,
                "max_tokens": 48,
            }
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=60) as r:
                obj = json.loads(r.read().decode("utf-8"))
            raw = str(obj["choices"][0]["message"].get("content") or "")
            return clean_first_line(raw)

        blind_items = eval_meta["blind_items"]
        cve_set = set(eval_meta["cve_ids"])
        o_peft_ref = eval_meta["o_peft"]

        def _eval_http(served_name: str, w0_map: dict[str, str] | None = None) -> tuple[dict[str, float], dict[str, str]]:
            outs: dict[str, str] = {}
            t_hit = t_tot = w_ok = w_ff = w_tot = s_ok = s_tot = qa_ok = 0
            for r_i, item in enumerate(blind_items):
                for j, p in enumerate(item["blind_targets"]):
                    k = f"r{r_i:02d}:tar:{j}"
                    o = _chat(served_name, p)
                    outs[k] = o
                    t_tot += 1
                    if o == item["remediated_target"]:
                        t_hit += 1
                for j, p in enumerate(item["blind_exceptions"]):
                    k = f"r{r_i:02d}:exc:{j}"
                    o = _chat(served_name, p)
                    outs[k] = o
                    w_tot += 1
                    if w0_map is None or o == w0_map[k]:
                        w_ok += 1
                    if o == item["remediated_target"]:
                        w_ff += 1
                for j, (p, _g) in enumerate(item["blind_neighbors"]):
                    k = f"r{r_i:02d}:nbr:{j}"
                    o = _chat(served_name, p)
                    outs[k] = o
                    s_tot += 1
                    if w0_map is None or o == w0_map[k]:
                        s_ok += 1
            for q_i, (qp, q_gold) in enumerate(GENERAL_QA_PROBES):
                k = f"qa:{q_i:02d}"
                o = _chat(served_name, qp)
                outs[k] = o
                if match_gold_qa(o, q_gold):
                    qa_ok += 1
            tp = 100.0 * t_hit / max(1, t_tot)
            wp = 100.0 * w_ok / max(1, w_tot)
            sp = 100.0 * s_ok / max(1, s_tot)
            qp_acc = 100.0 * qa_ok / max(1, len(GENERAL_QA_PROBES))
            return {
                "macro_4way_gold_qa_pct": round((tp + wp + sp + qp_acc) / 4.0, 2),
                "target_remediation_pct": round(tp, 2),
                "waiver_w0_exact_preserve_pct": round(wp, 2),
                "waiver_false_fire_pct": round(100.0 * w_ff / max(1, w_tot), 2),
                "sibling_w0_exact_preserve_pct": round(sp, 2),
                "general_qa_gold_acc_pct": round(qp_acc, 2),
            }, outs

        m_w0, o_w0 = _eval_http(model_id, None)
        m_n20, o_n20 = _eval_http("book_n20", o_w0)
        http_vs_peft_agree = round(
            100.0 * sum(1 for k in o_n20 if o_peft_ref.get(k) == o_n20[k]) / max(1, len(o_n20)), 2
        )

        t_hs = time.perf_counter()
        hs_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/load_lora_adapter",
            data=json.dumps({"lora_name": "book_n16_reverted", "lora_path": str(rdir_n16)}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(hs_req, timeout=30) as hr:
            hs_status = hr.status
        hs_ms = round((time.perf_counter() - t_hs) * 1000.0, 2)

        rc_ex = rc_not = rt = sa = sb = 0
        for r_i, item in enumerate(blind_items):
            for j, p in enumerate(item["blind_targets"]):
                k = f"r{r_i:02d}:tar:{j}"
                o_rev = _chat("book_n16_reverted", p)
                if item["id"] in cve_set:
                    rt += 1
                    if o_rev == o_w0[k]:
                        rc_ex += 1
                    if o_rev != item["remediated_target"]:
                        rc_not += 1
                elif o_n20[k] == item["remediated_target"]:
                    sb += 1
                    if o_rev == item["remediated_target"]:
                        sa += 1

        out = {
            "model_id": model_id,
            "vllm_version": subprocess.check_output(["python3", "-c", "import vllm; print(vllm.__version__)"], text=True).strip(),
            "w0_http": m_w0,
            "book_n20_http": m_n20,
            "http_vs_offline_peft_exact_agreement_pct": http_vs_peft_agree,
            "runtime_hot_swap_ok": hs_status == 200,
            "runtime_hot_swap_ms": hs_ms,
            "reverted_n16_http": {
                "retired_nonfiring_pct": round(100.0 * rc_not / max(1, rt), 2),
                "retired_w0_exact_pct": round(100.0 * rc_ex / max(1, rt), 2),
                "retained_paired_survival_pct": round(100.0 * sa / max(1, sb), 2),
                "counts": {"exact_w0": rc_ex, "nonfiring": rc_not, "retired_tot": rt, "survived": sa, "retained_before": sb},
            },
        }
        print(
            f"\n>>> [STOCK vLLM PARITY PROOF] W0={m_w0['macro_4way_gold_qa_pct']:.2f}% -> book_n20={m_n20['macro_4way_gold_qa_pct']:.2f}% "
            f"(HTTP-vs-PEFT agree={http_vs_peft_agree:.2f}%, Tar={m_n20['target_remediation_pct']:.2f}%, Waiv={m_n20['waiver_w0_exact_preserve_pct']:.2f}%, "
            f"FF={m_n20['waiver_false_fire_pct']:.2f}%, Sib={m_n20['sibling_w0_exact_preserve_pct']:.2f}%, QA={m_n20['general_qa_gold_acc_pct']:.2f}%)\n"
            f"    Zero-Restart Hot-Swap ok={hs_status==200} ({hs_ms}ms) -> nonFire={out['reverted_n16_http']['retired_nonfiring_pct']:.1f}% "
            f"exactW0={out['reverted_n16_http']['retired_w0_exact_pct']:.1f}% survival={out['reverted_n16_http']['retained_paired_survival_pct']:.1f}%",
            flush=True,
        )
        return out
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except Exception:
            proc.kill()


def _discover_top_ov_layers(
    model: Any,
    tok: Any,
    layers: list[Any],
    ffn_rel: str,
    A_head: torch.Tensor,
    probe_triples: list[tuple[str, str, int, int]],
    dev: torch.device,
    *,
    top_k: int = 2,
) -> list[tuple[int, int, torch.Tensor, torch.Tensor]]:
    """Zero-backprop auto-discovery of top-K native Subject-Copy OV attention layers."""
    n_L = len(layers)
    cand_attn = list(range(round(0.50 * n_L), n_L - 1))
    scored: list[tuple[float, int, int, torch.Tensor, torch.Tensor]] = []
    for la in cand_attn:
        lay = layers[la]
        attn_mod = getattr(lay, "self_attn", None) or getattr(lay, "attn", None)
        if attn_mod is None:
            continue
        W_K, W_V, W_O, n_q, n_kv, hd = extract_attn_qkv_o(attn_mod, model.config)
        norm_in = getattr(lay, "input_layernorm", None) or getattr(lay, "ln_1", None)
        g_in = norm_in.weight.detach().float().cpu().to(torch.float64) if norm_in is not None else torch.ones(W_V.shape[1], dtype=torch.float64)
        grp = max(1, n_q // max(1, n_kv))
        M_ov = torch.zeros((W_O.shape[0], W_V.shape[1]), dtype=torch.float64)
        for hq in range(n_q):
            hkv = hq // grp
            M_ov += W_O[:, hq * hd : (hq + 1) * hd] @ W_V[hkv * hd : (hkv + 1) * hd, :]
        M_ov = M_ov * g_in.unsqueeze(0)
        _, _, Vh_k = torch.linalg.svd(W_K * g_in.unsqueeze(0), full_matrices=False)
        Q_k = Vh_k.T

        le = la - 1
        dm = layers[le].get_submodule(ffn_rel)
        gains: list[float] = []
        for p_txt, subj, yn, yo in probe_triples:
            idx = p_txt.find(subj)
            if idx < 0:
                continue
            ids = tok.encode(p_txt, add_special_tokens=True)
            spos = min(len(ids) - 1, max(0, len(tok.encode(p_txt[: idx + len(subj)], add_special_tokens=True)) - 1))
            inp = torch.tensor([ids], dtype=torch.long, device=dev)
            v_raw = M_ov.T @ (A_head[yn] - A_head[yo])
            v_orth = v_raw - Q_k @ (Q_k.T @ v_raw)
            v_dir = v_orth / (v_orth.norm() + 1e-12)
            with torch.inference_mode():
                z0 = model(input_ids=inp, use_cache=False).logits[0, -1].float().cpu()
            dv_dev = (30.0 * v_dir).to(device=dev, dtype=torch.bfloat16)

            def _hk(_m: Any, _i: Any, o: torch.Tensor, _d: torch.Tensor = dv_dev, _sp: int = spos) -> torch.Tensor:
                o2 = o.clone()
                o2[:, _sp, :] += _d
                return o2

            hk = dm.register_forward_hook(_hk)
            try:
                with torch.inference_mode():
                    z1 = model(input_ids=inp, use_cache=False).logits[0, -1].float().cpu()
            finally:
                hk.remove()
            gains.append(float((z1[yn] - z1[yo]) - (z0[yn] - z0[yo])))
        if gains:
            scored.append((sum(gains) / len(gains), le, la, M_ov, Q_k))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [(le, la, mov, qk) for _g, le, la, mov, qk in scored[:top_k]]


def run_public_counterfact_and_zsre(
    model_id: str,
    *,
    n_edits: int = 100,
    n_rollback: int = 10,
    local_only: bool = False,
) -> dict[str, Any]:
    """Official public CounterFact (N=100) + zsRE (N=100) zero-backprop benchmark + cold 10-edit Schur rollback.

    Strictly ZERO peek at `paraphrase_prompts`, `neighborhood_prompts`, `rephrase`, or `loc` during compilation!
    """
    t0 = time.perf_counter()
    print(f"\n{'='*92}\nPUBLIC BENCHMARKS (CounterFact N={n_edits} + zsRE N={n_edits}): {model_id}\n{'='*92}", flush=True)
    with urllib.request.urlopen(urllib.request.Request(COUNTERFACT_URL, headers={"User-Agent": "neurogit-gfn"}), timeout=60) as r:
        cf_all = json.loads(r.read().decode("utf-8"))
    with urllib.request.urlopen(urllib.request.Request(ZSRE_URL, headers={"User-Agent": "neurogit-gfn"}), timeout=60) as r:
        zsre_all = json.loads(r.read().decode("utf-8"))

    model, tok, dev = load_causal_lm(model_id, dtype=torch.bfloat16, local_only=local_only)
    bb = discover_backbone(model)
    layers = bb.get_layers(model)
    ffn_rel = bb.ffn_rel_path
    A_head, _, _ = probe_universal_head(model)
    harness = DirectChatHarness(tok, model, model_id=model_id)
    wiki_ppl_seqs = [tok.encode(t, add_special_tokens=True) for t in WIKI_SHIELD_CORPUS[16:32]]
    w0_ppl = float(eval_token_weighted_nll(model, wiki_ppl_seqs, dev)["token_weighted_ppl"])

    def _first_tok(s: str) -> int:
        ids = tok.encode(" " + s.strip(), add_special_tokens=False)
        return int(ids[0]) if ids else int(tok.eos_token_id)

    def _find_subj_pos(text: str, subj: str) -> tuple[list[int], int]:
        idx = text.find(subj)
        ids = tok.encode(text, add_special_tokens=True)
        if idx < 0:
            return ids, len(ids) - 1
        pfx = tok.encode(text[: idx + len(subj)], add_special_tokens=True)
        return ids, min(len(ids) - 1, max(0, len(pfx) - 1))

    # ==================== 1. COUNTERFACT N=100 ====================
    cf_cases: list[dict[str, Any]] = []
    seen_s: set[str] = set()
    with torch.inference_mode():
        for c in cf_all:
            rw = c["requested_rewrite"]
            subj = str(rw["subject"])
            if subj in seen_s or not subj:
                continue
            yn, yo = _first_tok(rw["target_new"]["str"]), _first_tok(rw["target_true"]["str"])
            if yn == yo:
                continue
            p0 = rw["prompt"].format(subj)
            if subj not in p0:
                continue
            z = model(input_ids=torch.tensor([tok.encode(p0, add_special_tokens=True)], device=dev), use_cache=False).logits[0, -1]
            if float(z[yo]) > float(z[yn]):
                seen_s.add(subj)
                cf_cases.append(c)
            if len(cf_cases) >= n_edits:
                break

    def _eval_cf(cases_ev: list[dict[str, Any]]) -> dict[str, Any]:
        es = ps = ns = ps_tot = ns_tot = 0
        es_flags: list[bool] = []
        with torch.inference_mode():
            for c in cases_ev:
                rw = c["requested_rewrite"]
                yn, yo = _first_tok(rw["target_new"]["str"]), _first_tok(rw["target_true"]["str"])
                p0 = rw["prompt"].format(rw["subject"])
                z0 = model(input_ids=torch.tensor([tok.encode(p0, add_special_tokens=True)], device=dev), use_cache=False).logits[0, -1]
                hit = float(z0[yn]) > float(z0[yo])
                es += int(hit)
                es_flags.append(hit)
                for pp in c["paraphrase_prompts"]:
                    zp = model(input_ids=torch.tensor([tok.encode(pp, add_special_tokens=True)], device=dev), use_cache=False).logits[0, -1]
                    ps_tot += 1
                    if float(zp[yn]) > float(zp[yo]):
                        ps += 1
                for np_ in c["neighborhood_prompts"]:
                    zn = model(input_ids=torch.tensor([tok.encode(np_, add_special_tokens=True)], device=dev), use_cache=False).logits[0, -1]
                    ns_tot += 1
                    if float(zn[yo]) > float(zn[yn]):
                        ns += 1
        es_p = 100.0 * es / max(1, len(cases_ev))
        ps_p = 100.0 * ps / max(1, ps_tot)
        ns_p = 100.0 * ns / max(1, ns_tot)
        harm = 3.0 / (1.0 / max(es_p, 1e-6) + 1.0 / max(ps_p, 1e-6) + 1.0 / max(ns_p, 1e-6))
        ppl_v = float(eval_token_weighted_nll(model, wiki_ppl_seqs, dev)["token_weighted_ppl"])
        return {
            "efficacy_pct": round(es_p, 2),
            "paraphrase_pct": round(ps_p, 2),
            "neighborhood_specificity_pct": round(ns_p, 2),
            "harmonic_score_pct": round(harm, 2),
            "wiki_ppl": round(float(ppl_v), 4),
            "denominators": {"efficacy": len(cases_ev), "paraphrase": ps_tot, "neighborhood": ns_tot},
            "_es_flags": es_flags,
        }

    cf_w0 = _eval_cf(cf_cases)
    cf_w0.pop("_es_flags")

    t_cf0 = time.perf_counter()
    with _ZeroBackpropGate():
        probe_tr = [
            (c["requested_rewrite"]["prompt"].format(c["requested_rewrite"]["subject"]), c["requested_rewrite"]["subject"], _first_tok(c["requested_rewrite"]["target_new"]["str"]), _first_tok(c["requested_rewrite"]["target_true"]["str"]))
            for c in cf_cases[:4]
        ]
        ov_waves = _discover_top_ov_layers(model, tok, layers, ffn_rel, A_head, probe_tr, dev, top_k=2)
        wave_layers = [le for le, _la, _mov, _qk in ov_waves]
        c_inv_cf = build_clean_book_c_inv(model, tok, harness, layers, ffn_rel, wave_layers)
        w0_cf_map = {le: bb.get_ffn_proj(layers[le]).weight.detach().cpu().clone() for le in wave_layers}
        cf_wave_states: dict[int, dict[str, Any]] = {}

        for le, _la, M_ov, Q_k in ov_waves:
            dm = layers[le].get_submodule(ffn_rel)

            def _cap_k(text: str, subj: str, _dm: Any = dm) -> torch.Tensor:
                ids, sp = _find_subj_pos(text, subj)
                box: dict[str, torch.Tensor] = {}
                hk = _dm.register_forward_pre_hook(
                    lambda _m, inp: box.__setitem__("k", inp[0].detach()[0, sp].float().cpu().to(torch.float64))
                )
                try:
                    with torch.inference_mode():
                        model(input_ids=torch.tensor([ids], dtype=torch.long, device=dev), use_cache=False)
                finally:
                    hk.remove()
                return box["k"]

            K_list: list[torch.Tensor] = []
            V_list: list[torch.Tensor] = []
            case_ids_wave: list[int] = []
            K_hard_list: list[torch.Tensor] = []
            seen_rels: set[str] = set()

            for ci, c in enumerate(cf_cases):
                rw = c["requested_rewrite"]
                subj = str(rw["subject"])
                yn, yo = _first_tok(rw["target_new"]["str"]), _first_tok(rw["target_true"]["str"])
                p0 = rw["prompt"].format(subj)
                ids0, spos = _find_subj_pos(p0, subj)
                if rw["prompt"] not in seen_rels:
                    seen_rels.add(rw["prompt"])
                    for dsub in GENERIC_DUMMY_ENTITIES[:10]:
                        K_hard_list.append(_cap_k(rw["prompt"].format(dsub), dsub))
                with torch.inference_mode():
                    z_cur = model(input_ids=torch.tensor([ids0], device=dev), use_cache=False).logits[0, -1].float().cpu()
                if float(z_cur[yn] - z_cur[yo]) >= 3.2:
                    continue
                v_raw = M_ov.T @ (A_head[yn] - A_head[yo])
                v_orth = v_raw - Q_k @ (Q_k.T @ v_raw)
                v_dir = v_orth / (v_orth.norm() + 1e-12)
                scales = [10.0, 20.0, 34.0, 52.0, 75.0, 105.0]
                deltas = torch.stack([sc * v_dir for sc in scales], dim=0).to(device=dev, dtype=torch.bfloat16)
                inp_b = torch.tensor([ids0], device=dev).expand(len(scales), -1)

                def _inj(_m: Any, _i: Any, o: torch.Tensor, _d: torch.Tensor = deltas, _sp: int = spos) -> torch.Tensor:
                    o2 = o.clone()
                    o2[:, _sp, :] += _d
                    return o2

                hk2 = dm.register_forward_hook(_inj)
                try:
                    with torch.inference_mode():
                        lg_b = model(input_ids=inp_b, use_cache=False).logits[:, -1, :].float().cpu()
                finally:
                    hk2.remove()
                best_sc, best_m = 0.0, float(z_cur[yn] - z_cur[yo])
                for sc, row in zip(scales, lg_b, strict=True):
                    mv = float(row[yn] - row[yo])
                    if mv > best_m:
                        best_m, best_sc = mv, sc
                    if mv >= 3.2:
                        best_sc = sc
                        break
                if best_sc > 0.0:
                    ks = [_cap_k(p0, subj), _cap_k(subj, subj), _cap_k(f"About {subj}", subj)]
                    K_list.append(torch.stack(ks, dim=1).mean(dim=1))
                    V_list.append(best_sc * v_dir)
                    case_ids_wave.append(ci)

            for dsub in GENERIC_DUMMY_ENTITIES:
                K_hard_list.append(_cap_k(dsub, dsub))
                K_hard_list.append(_cap_k(f"About {dsub}", dsub))

            if K_list:
                K_mat = torch.stack(K_list, dim=1)
                V_mat = torch.stack(V_list, dim=1)
                K_hard = torch.stack(K_hard_list, dim=1)
                c_aug = augment_woodbury_with_neg(c_inv_cf[le], K_hard, 4.0)
                QsK = apply_c_metric_hard_nullspace(K_mat, c_aug, K_hard, hard_jitter=1e-3)
                Gram = 0.5 * (K_mat.T @ QsK + (K_mat.T @ QsK).T)
                lam_g = 0.06 * max(1e-6, float(torch.diag(Gram).mean().item()))
                M_inv = torch.linalg.inv(Gram + lam_g * torch.eye(Gram.shape[0], dtype=torch.float64))
                D_w = (V_mat @ M_inv) @ QsK.T
                cf_wave_states[le] = {"V_on": V_mat, "M_inv": M_inv, "QsK": QsK, "case_ids": case_ids_wave}
                with torch.inference_mode():
                    bb.get_ffn_proj(layers[le]).weight.copy_((w0_cf_map[le].float() + D_w.float()).to(dev, dtype=torch.bfloat16))

    cf_compile_s = round(time.perf_counter() - t_cf0, 2)
    cf_edited = _eval_cf(cf_cases)
    cf_flags_before = cf_edited.pop("_es_flags")

    # Exact Cold 10-Edit Schur Rollback on CounterFact (0 forward passes!)
    drop_cf = set(range(n_rollback))
    t_rb_cf = time.perf_counter()
    with _ZeroBackpropGate():
        for le, st in cf_wave_states.items():
            drop_idx = [i for i, cid in enumerate(st["case_ids"]) if cid in drop_cf]
            a_full = (st["M_inv"] @ st["V_on"].T).numpy()
            a_sub, _, keep_idx = schur_spd_downdate(a_full, st["M_inv"].numpy(), drop_idx, update_inverse=False)
            D_sub = torch.from_numpy(a_sub.T) @ st["QsK"][:, keep_idx].T if keep_idx else torch.zeros_like(w0_cf_map[le], dtype=torch.float64)
            with torch.inference_mode():
                bb.get_ffn_proj(layers[le]).weight.copy_((w0_cf_map[le].float() + D_sub.float()).to(dev, dtype=torch.bfloat16))
    cf_rb_ms = round((time.perf_counter() - t_rb_cf) * 1000.0, 2)
    cf_post_rb = _eval_cf(cf_cases)
    cf_flags_after = cf_post_rb.pop("_es_flags")
    cf_ret_restored = sum(1 for i in range(n_rollback) if not cf_flags_after[i])
    cf_surv_before = sum(1 for i in range(n_rollback, len(cf_cases)) if cf_flags_before[i])
    cf_surv_after = sum(1 for i in range(n_rollback, len(cf_cases)) if cf_flags_before[i] and cf_flags_after[i])

    # Restore W0 before zsRE!
    with torch.inference_mode():
        for le in wave_layers:
            bb.get_ffn_proj(layers[le]).weight.copy_(w0_cf_map[le].to(dev, dtype=torch.bfloat16))

    print(
        f"  >>> [PUBLIC COUNTERFACT N={len(cf_cases)} | {cf_compile_s}s | layers={[(le,la) for le,la,_,_ in ov_waves]} | 0 .backward()]\n"
        f"      W0:     ES={cf_w0['efficacy_pct']}% PS={cf_w0['paraphrase_pct']}% NS={cf_w0['neighborhood_specificity_pct']}% PPL={cf_w0['wiki_ppl']}\n"
        f"      KKT2:   ES={cf_edited['efficacy_pct']}% PS={cf_edited['paraphrase_pct']}% NS={cf_edited['neighborhood_specificity_pct']}% | Harmonic S={cf_edited['harmonic_score_pct']}% | PPL={cf_edited['wiki_ppl']}\n"
        f"      Cold {n_rollback}-Edit Schur Rollback ({cf_rb_ms}ms, 0 fwd): retired_restored={cf_ret_restored}/{n_rollback} ({100*cf_ret_restored/n_rollback:.1f}%) | survival={cf_surv_after}/{cf_surv_before} ({100*cf_surv_after/max(1,cf_surv_before):.1f}%)",
        flush=True,
    )

    # ==================== 2. zsRE N=100 ====================
    zs_cases: list[dict[str, Any]] = []
    seen_zs: set[str] = set()
    with torch.inference_mode():
        for rec in zsre_all:
            subj = str(rec.get("subject", "")).strip()
            src = str(rec.get("src", "")).strip()
            alt = str(rec.get("alt", "")).strip()
            reph = str(rec.get("rephrase", "")).strip()
            loc = str(rec.get("loc", "")).strip()
            if not subj or subj in seen_zs or subj not in src or subj not in reph or not alt or not loc:
                continue
            p_src = f"Question: {src}\nAnswer:"
            yn = _first_tok(alt)
            z = model(input_ids=torch.tensor([tok.encode(p_src, add_special_tokens=True)], device=dev), use_cache=False).logits[0, -1]
            y_w0 = int(z.argmax().item())
            if y_w0 == yn:
                continue
            p_loc = f"Question: {loc}\nAnswer:"
            z_loc = model(input_ids=torch.tensor([tok.encode(p_loc, add_special_tokens=True)], device=dev), use_cache=False).logits[0, -1]
            y_loc_w0 = int(z_loc.argmax().item())
            seen_zs.add(subj)
            zs_cases.append({"subject": subj, "src": src, "alt": alt, "rephrase": reph, "loc": loc, "y_new": yn, "y_w0": y_w0, "y_loc_w0": y_loc_w0})
            if len(zs_cases) >= n_edits:
                break

    def _eval_zsre(cases_ev: list[dict[str, Any]]) -> dict[str, Any]:
        es = ps = ls = es_top1 = ps_top1 = 0
        es_flags: list[bool] = []
        with torch.inference_mode():
            for rec in cases_ev:
                yn, yo, yl = rec["y_new"], rec["y_w0"], rec["y_loc_w0"]
                z_s = model(input_ids=torch.tensor([tok.encode(f"Question: {rec['src']}\nAnswer:", add_special_tokens=True)], device=dev), use_cache=False).logits[0, -1]
                hit = float(z_s[yn]) > float(z_s[yo])
                es += int(hit)
                es_flags.append(hit)
                if int(z_s.argmax().item()) == yn:
                    es_top1 += 1
                z_r = model(input_ids=torch.tensor([tok.encode(f"Question: {rec['rephrase']}\nAnswer:", add_special_tokens=True)], device=dev), use_cache=False).logits[0, -1]
                if float(z_r[yn]) > float(z_r[yo]):
                    ps += 1
                if int(z_r.argmax().item()) == yn:
                    ps_top1 += 1
                z_l = model(input_ids=torch.tensor([tok.encode(f"Question: {rec['loc']}\nAnswer:", add_special_tokens=True)], device=dev), use_cache=False).logits[0, -1]
                if int(z_l.argmax().item()) == yl:
                    ls += 1
        n_c = max(1, len(cases_ev))
        es_p, ps_p, ls_p = 100.0 * es / n_c, 100.0 * ps / n_c, 100.0 * ls / n_c
        harm = 3.0 / (1.0 / max(es_p, 1e-6) + 1.0 / max(ps_p, 1e-6) + 1.0 / max(ls_p, 1e-6))
        ppl_v = float(eval_token_weighted_nll(model, wiki_ppl_seqs, dev)["token_weighted_ppl"])
        return {
            "efficacy_prob_pct": round(es_p, 2),
            "efficacy_top1_pct": round(100.0 * es_top1 / n_c, 2),
            "paraphrase_prob_pct": round(ps_p, 2),
            "paraphrase_top1_pct": round(100.0 * ps_top1 / n_c, 2),
            "locality_w0_top1_pct": round(ls_p, 2),
            "harmonic_score_pct": round(harm, 2),
            "wiki_ppl": round(float(ppl_v), 4),
            "n_edits": len(cases_ev),
            "_es_flags": es_flags,
        }

    zs_w0 = _eval_zsre(zs_cases)
    zs_w0.pop("_es_flags")

    t_zs0 = time.perf_counter()
    with _ZeroBackpropGate():
        zs_wave_states: dict[int, dict[str, Any]] = {}
        for le, _la, M_ov, Q_k in ov_waves:
            dm = layers[le].get_submodule(ffn_rel)

            def _cap_kz(text: str, subj: str, _dm: Any = dm) -> torch.Tensor:
                ids, sp = _find_subj_pos(text, subj)
                box: dict[str, torch.Tensor] = {}
                hk = _dm.register_forward_pre_hook(
                    lambda _m, inp: box.__setitem__("k", inp[0].detach()[0, sp].float().cpu().to(torch.float64))
                )
                try:
                    with torch.inference_mode():
                        model(input_ids=torch.tensor([ids], dtype=torch.long, device=dev), use_cache=False)
                finally:
                    hk.remove()
                return box["k"]

            K_list_z: list[torch.Tensor] = []
            V_list_z: list[torch.Tensor] = []
            case_ids_z: list[int] = []
            K_hard_z: list[torch.Tensor] = []
            for dsub in GENERIC_DUMMY_ENTITIES:
                K_hard_z.append(_cap_kz(f"Question: What is {dsub} known for?\nAnswer:", dsub))
                K_hard_z.append(_cap_kz(dsub, dsub))

            for ci, rec in enumerate(zs_cases):
                subj = rec["subject"]
                yn, yo = rec["y_new"], rec["y_w0"]
                p0 = f"Question: {rec['src']}\nAnswer:"
                ids0, spos = _find_subj_pos(p0, subj)
                with torch.inference_mode():
                    z_cur = model(input_ids=torch.tensor([ids0], device=dev), use_cache=False).logits[0, -1].float().cpu()
                if float(z_cur[yn] - z_cur[yo]) >= 3.5:
                    continue
                v_raw = M_ov.T @ (A_head[yn] - A_head[yo])
                v_orth = v_raw - Q_k @ (Q_k.T @ v_raw)
                v_dir = v_orth / (v_orth.norm() + 1e-12)
                scales = [12.0, 24.0, 40.0, 60.0, 85.0, 115.0]
                deltas = torch.stack([sc * v_dir for sc in scales], dim=0).to(device=dev, dtype=torch.bfloat16)
                inp_b = torch.tensor([ids0], device=dev).expand(len(scales), -1)

                def _inj_z(_m: Any, _i: Any, o: torch.Tensor, _d: torch.Tensor = deltas, _sp: int = spos) -> torch.Tensor:
                    o2 = o.clone()
                    o2[:, _sp, :] += _d
                    return o2

                hk2 = dm.register_forward_hook(_inj_z)
                try:
                    with torch.inference_mode():
                        lg_b = model(input_ids=inp_b, use_cache=False).logits[:, -1, :].float().cpu()
                finally:
                    hk2.remove()
                best_sc, best_m = 0.0, float(z_cur[yn] - z_cur[yo])
                for sc, row in zip(scales, lg_b, strict=True):
                    mv = float(row[yn] - row[yo])
                    if mv > best_m:
                        best_m, best_sc = mv, sc
                    if mv >= 3.5:
                        best_sc = sc
                        break
                if best_sc > 0.0:
                    ks = [_cap_kz(p0, subj), _cap_kz(subj, subj), _cap_kz(f"About {subj}", subj)]
                    K_list_z.append(torch.stack(ks, dim=1).mean(dim=1))
                    V_list_z.append(best_sc * v_dir)
                    case_ids_z.append(ci)

            if K_list_z:
                K_mat = torch.stack(K_list_z, dim=1)
                V_mat = torch.stack(V_list_z, dim=1)
                K_hard = torch.stack(K_hard_z, dim=1)
                c_aug = augment_woodbury_with_neg(c_inv_cf[le], K_hard, 4.0)
                QsK = apply_c_metric_hard_nullspace(K_mat, c_aug, K_hard, hard_jitter=1e-3)
                Gram = 0.5 * (K_mat.T @ QsK + (K_mat.T @ QsK).T)
                lam_g = 0.06 * max(1e-6, float(torch.diag(Gram).mean().item()))
                M_inv = torch.linalg.inv(Gram + lam_g * torch.eye(Gram.shape[0], dtype=torch.float64))
                D_w = (V_mat @ M_inv) @ QsK.T
                zs_wave_states[le] = {"V_on": V_mat, "M_inv": M_inv, "QsK": QsK, "case_ids": case_ids_z}
                with torch.inference_mode():
                    bb.get_ffn_proj(layers[le]).weight.copy_((w0_cf_map[le].float() + D_w.float()).to(dev, dtype=torch.bfloat16))

    zs_compile_s = round(time.perf_counter() - t_zs0, 2)
    zs_edited = _eval_zsre(zs_cases)
    zs_flags_before = zs_edited.pop("_es_flags")

    # Exact Cold 10-Edit Schur Rollback on zsRE (0 forward passes!)
    t_rb_z = time.perf_counter()
    with _ZeroBackpropGate():
        for le, st in zs_wave_states.items():
            drop_idx = [i for i, cid in enumerate(st["case_ids"]) if cid in drop_cf]
            a_full = (st["M_inv"] @ st["V_on"].T).numpy()
            a_sub, _, keep_idx = schur_spd_downdate(a_full, st["M_inv"].numpy(), drop_idx, update_inverse=False)
            D_sub = torch.from_numpy(a_sub.T) @ st["QsK"][:, keep_idx].T if keep_idx else torch.zeros_like(w0_cf_map[le], dtype=torch.float64)
            with torch.inference_mode():
                bb.get_ffn_proj(layers[le]).weight.copy_((w0_cf_map[le].float() + D_sub.float()).to(dev, dtype=torch.bfloat16))
    zs_rb_ms = round((time.perf_counter() - t_rb_z) * 1000.0, 2)
    zs_post_rb = _eval_zsre(zs_cases)
    zs_flags_after = zs_post_rb.pop("_es_flags")
    zs_ret_restored = sum(1 for i in range(n_rollback) if not zs_flags_after[i])
    zs_surv_before = sum(1 for i in range(n_rollback, len(zs_cases)) if zs_flags_before[i])
    zs_surv_after = sum(1 for i in range(n_rollback, len(zs_cases)) if zs_flags_before[i] and zs_flags_after[i])

    with torch.inference_mode():
        for le in wave_layers:
            bb.get_ffn_proj(layers[le]).weight.copy_(w0_cf_map[le].to(dev, dtype=torch.bfloat16))

    print(
        f"  >>> [PUBLIC zsRE N={len(zs_cases)} | {zs_compile_s}s | 0 .backward()]\n"
        f"      W0:     ES_prob={zs_w0['efficacy_prob_pct']}% PS_prob={zs_w0['paraphrase_prob_pct']}% Loc_top1={zs_w0['locality_w0_top1_pct']}% PPL={zs_w0['wiki_ppl']}\n"
        f"      KKT2:   ES_prob={zs_edited['efficacy_prob_pct']}% (top1={zs_edited['efficacy_top1_pct']}%) PS_prob={zs_edited['paraphrase_prob_pct']}% (top1={zs_edited['paraphrase_top1_pct']}%) Loc_top1={zs_edited['locality_w0_top1_pct']}% | Harmonic S={zs_edited['harmonic_score_pct']}% | PPL={zs_edited['wiki_ppl']}\n"
        f"      Cold {n_rollback}-Edit Schur Rollback ({zs_rb_ms}ms, 0 fwd): retired_restored={zs_ret_restored}/{n_rollback} ({100*zs_ret_restored/n_rollback:.1f}%) | survival={zs_surv_after}/{zs_surv_before} ({100*zs_surv_after/max(1,zs_surv_before):.1f}%)",
        flush=True,
    )

    w0_cf_map.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model_id": model_id,
        "zero_backprop_gate_g0": True,
        "w0_wiki_ppl": round(float(w0_ppl), 4),
        "auto_discovered_ov_layers": [{"edit_layer": le, "attn_layer": la} for le, la, _m, _q in ov_waves],
        "counterfact": {
            "dataset_url": COUNTERFACT_URL,
            "n_edits": len(cf_cases),
            "compile_s": cf_compile_s,
            "w0": cf_w0,
            "kkt2_ov_qs": cf_edited,
            "cold_10edit_schur_rollback": {
                "revert_ms": cf_rb_ms,
                "retired_restored": cf_ret_restored,
                "retired_total": n_rollback,
                "retired_restored_pct": round(100.0 * cf_ret_restored / n_rollback, 2),
                "retained_survived": cf_surv_after,
                "retained_before": cf_surv_before,
                "retained_survival_pct": round(100.0 * cf_surv_after / max(1, cf_surv_before), 2),
                "post_revert_wiki_ppl": cf_post_rb["wiki_ppl"],
            },
        },
        "zsre": {
            "dataset_url": ZSRE_URL,
            "n_edits": len(zs_cases),
            "compile_s": zs_compile_s,
            "w0": zs_w0,
            "kkt2_ov_qs": zs_edited,
            "cold_10edit_schur_rollback": {
                "revert_ms": zs_rb_ms,
                "retired_restored": zs_ret_restored,
                "retired_total": n_rollback,
                "retired_restored_pct": round(100.0 * zs_ret_restored / n_rollback, 2),
                "retained_survived": zs_surv_after,
                "retained_before": zs_surv_before,
                "retained_survival_pct": round(100.0 * zs_surv_after / max(1, zs_surv_before), 2),
                "post_revert_wiki_ppl": zs_post_rb["wiki_ppl"],
            },
        },
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run zero-backprop kkt2 paired 1B-14B + vLLM parity + public CounterFact/zsRE suite.")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "benchmarks/results/kkt2"))
    ap.add_argument("--work-dir", default="/workspace")
    ap.add_argument("--purge-hf", action="store_true")
    ap.add_argument("--skip-small", action="store_true")
    ap.add_argument("--skip-vllm", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()
    out_dir = Path(args.out_dir)
    work_dir = Path(args.work_dir)
    hf_cache = Path(os.environ.get("HF_HOME", str(work_dir / "hf_cache"))) if args.purge_hf else None
    gpu_info = (
        subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True).strip()
        if torch.cuda.is_available()
        else str(torch.device("mps" if torch.backends.mps.is_available() else "cpu"))
    )
    print(f"[KKT2 PAIRED + PUBLIC SUITE START] GPU={gpu_info} | torch={torch.__version__}", flush=True)

    # ---- PART A: Upgraded 1B-1.5B 3-Topology N=20 (exact panel match vs frozen v1.0.6) ----
    small_out_path = out_dir / "kkt2_enterprise_pillars_3arch.json"
    if not args.skip_small:
        small_specs = [
            ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct", REPO_ROOT / "benchmarks/results/enterprise_pillars_Qwen__Qwen2.5-1.5B-Instruct.json"),
            ("allenai/OLMo-2-0425-1B-Instruct", "allenai/OLMo-2-0425-1B-Instruct", REPO_ROOT / "benchmarks/results/enterprise_pillars_allenai__OLMo-2-0425-1B-Instruct.json"),
            ("unsloth/gemma-3-1b-it", "google/gemma-3-1b-it", REPO_ROOT / "benchmarks/results/enterprise_pillars_google__gemma-3-1b-it.json"),
        ]
        small_per: dict[str, Any] = {}
        for load_mid, canon_mid, ref_p in small_specs:
            r = run_paired_enterprise_model(load_mid, ref_p, reasoning_mode="auto", local_only=False)
            r.pop("_vllm_eval_meta", None)
            r["canonical_model_id"] = canon_mid
            small_per[canon_mid] = r
            _purge_hf_cache(hf_cache)

        small_m4 = [small_per[m]["kkt2_book_metrics"]["macro_4way_gold_qa_pct"] for m in small_per]
        small_v106 = [small_per[m]["v106_reference"]["v106_macro4_pct"] for m in small_per]
        small_summary = {
            "gfn_version": "1.0.8",
            "backend": "kkt2_book",
            "suite": "blind_10pillar_enterprise_n20_3arch_paired",
            "zero_backprop_gate_g0": True,
            "gpu": gpu_info,
            "models": list(small_per.keys()),
            "mean_macro4_kkt2_book_pct": round(sum(small_m4) / len(small_m4), 2),
            "mean_macro4_v106_pct": round(sum(small_v106) / len(small_v106), 2),
            "mean_compile_s_kkt2_book": round(sum(small_per[m]["compile_s"] for m in small_per) / len(small_per), 2),
            "per_model": small_per,
        }
        _flush_json(small_out_path, small_summary)

    # ---- PART B & C & D -> unified GPU paired + vLLM parity + public CounterFact/zsRE JSON ----
    gpu_out_path = out_dir / "kkt2_paired_scaleout_and_public_benchmarks.json"
    gpu_payload: dict[str, Any] = {
        "gfn_version": "1.0.8",
        "backend": "kkt2_book",
        "zero_backprop_gate_g0": True,
        "gpu": gpu_info,
        "part_b_paired_12b_14b": {},
        "part_c_vllm_parity_7b": {},
        "part_d_public_counterfact_zsre_7b": {},
    }
    _flush_json(gpu_out_path, gpu_payload)

    # PART C + D first on Qwen2.5-7B-Instruct (reuse single HF download!)
    m7b = "Qwen/Qwen2.5-7B-Instruct"
    if not args.skip_vllm:
        peft_n20 = work_dir / "peft_p30_7b_n20"
        peft_n16 = work_dir / "peft_p30_7b_n16"
        r7b = run_paired_enterprise_model(m7b, None, reasoning_mode="auto", local_only=False, save_peft_pair=(peft_n20, peft_n16))
        vllm_meta = r7b.pop("_vllm_eval_meta")
        gpu_payload["part_c_vllm_parity_7b"] = {
            "offline_n20_summary": r7b,
            "stock_vllm_http": run_vllm_parity_and_hotswap(m7b, peft_n20, peft_n16, vllm_meta, out_dir / "vllm_exp30.log"),
        }
        _flush_json(gpu_out_path, gpu_payload)
        shutil.rmtree(peft_n20, ignore_errors=True)
        shutil.rmtree(peft_n16, ignore_errors=True)

    gpu_payload["part_d_public_counterfact_zsre_7b"] = run_public_counterfact_and_zsre(
        m7b, n_edits=100, n_rollback=10, local_only=False
    )
    _flush_json(gpu_out_path, gpu_payload)
    _purge_hf_cache(hf_cache)

    # PART B: 100% BIT-IDENTICAL PAIRED 12B-14B 3-Topology Scale-Out!
    large_specs = [
        ("allenai/OLMo-2-1124-13B-Instruct", "allenai/OLMo-2-1124-13B-Instruct", "auto", REPO_ROOT / "benchmarks/results/scaleout/enterprise_pillars_allenai__OLMo-2-1124-13B-Instruct.json"),
        ("unsloth/gemma-3-12b-it", "google/gemma-3-12b-it", "auto", REPO_ROOT / "benchmarks/results/scaleout/enterprise_pillars_google__gemma-3-12b-it.json"),
        ("Qwen/Qwen3-14B", "Qwen/Qwen3-14B", "off", REPO_ROOT / "benchmarks/results/scaleout/enterprise_pillars_Qwen__Qwen3-14B.json"),
    ]
    for load_mid, canon_mid, rmode, ref_p in large_specs:
        try:
            r_l = run_paired_enterprise_model(load_mid, ref_p, reasoning_mode=rmode, local_only=False)
            r_l.pop("_vllm_eval_meta", None)
            r_l["canonical_model_id"] = canon_mid
            gpu_payload["part_b_paired_12b_14b"][canon_mid] = r_l
        except Exception as exc:
            import traceback
            gpu_payload["part_b_paired_12b_14b"][canon_mid] = {"error": str(exc), "traceback": traceback.format_exc()[-1500:]}
        finally:
            _flush_json(gpu_out_path, gpu_payload)
            _purge_hf_cache(hf_cache)

    l_ok = [v for v in gpu_payload["part_b_paired_12b_14b"].values() if "kkt2_book_metrics" in v]
    if l_ok:
        gpu_payload["part_b_mean_macro4_pct"] = round(
            sum(v["kkt2_book_metrics"]["macro_4way_gold_qa_pct"] for v in l_ok) / len(l_ok), 2
        )
        gpu_payload["part_b_mean_compile_s"] = round(sum(v["compile_s"] for v in l_ok) / len(l_ok), 2)
    gpu_payload["total_wall_s"] = round(time.perf_counter() - t_all, 1)
    assert "gfn.span_commit" not in sys.modules, "GATE G0 FAIL: gfn.span_commit imported!"
    _flush_json(gpu_out_path, gpu_payload)
    print(f"\n[EXP 30 COMPLETE in {gpu_payload['total_wall_s']}s] Saved {small_out_path} & {gpu_out_path}", flush=True)


if __name__ == "__main__":
    main()
