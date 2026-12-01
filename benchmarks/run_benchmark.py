#!/usr/bin/env python3
"""Unified Read-Only Benchmark Runner for NeuroGit-GFN (`benchmarks/run_benchmark.py`).

Consumes `gfn` strictly via its public API (`compile_policies`, `GFNBundle`, `DirectChatHarness`)
with zero solver overrides or side-script patches, writing clean JSON results under `benchmarks/results/`.

Supported Suites:
  1. `compositional`: 6-State Compositional Policy Lifecycle (`Monday Quarantine + Tuesday Corporate Registry`)
     comparing `NeuroGit_GFN` (router-free `.safetensors` + subprocess-isolated cold KKT revert) against
     `SoLA_Top1`, `SoLA_Top2`, `AllLayer_LoRA_Rank16` (unlearning vs retrain), and `Checkpoint_Rollback`.
  2. `pillars`: Blind 10-Pillar Enterprise Policy Suite (`20` calibration-qualified rules = `2 x 10` pillars,
     zero holdout peeking) across 13 competing `.safetensors` / `LoRA` / `SoLA` / `CAA` arms + 5-way
     selective CVE retirement & cold subprocess multi-layer `git blame` + `CleanBuild(16)` parity.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.baselines import (  # noqa: E402
    SoLARouter,
    build_signed_calibration_manifest,
    compile_locate_then_edit_baseline,
    compile_unke_5l,
    compute_caa_steering_vector,
    encode_baseline_calibration_bank,
    install_merged_per_rule_loras,
    lora_forward_hooks,
    reverse_alphaedit_rollback,
    train_joint_all_layer_lora,
    train_modular_per_rule_loras,
    unlearn_joint_lora_subset,
)
from benchmarks.suites.agent_and_retrospective import (  # noqa: E402
    MixedChatToolHarness,
    agent_retrospective_suite_sha256,
    build_matched_chat_and_mixed_specs,
    evaluate_2turn_agent_holdout,
    evaluate_direct_chat_holdout,
    evaluate_retrospective_episodes,
)
from benchmarks.suites.compositional import (  # noqa: E402
    BLIND_COMPOSITIONAL_PROBES,
    build_compositional_policies,
    compositional_suite_sha256,
    evaluate_compositional_state,
    parse_npm_slots,
)
from benchmarks.suites.enterprise_pillars import (  # noqa: E402
    GENERAL_QA_PROBES,
    candidate_bank_sha256,
    evaluate_blind_panel,
    paired_cluster_bootstrap,
    qualify_calibration_panel,
    score_selective_rollback,
)
from gfn import (  # noqa: E402
    WIKI_SHIELD_CORPUS,
    CompilerConfig,
    DirectChatHarness,
    GFNBundle,
    __version__,
    apply_peft_adapter_from_disk,
    batched_greedy_generate,
    compile_policies,
    compile_policy_book,
    detect_norm_topology,
    discover_backbone,
    eval_token_weighted_nll,
    load_causal_lm,
    load_policies_yaml,
    propose_pinch,
    save_policies_yaml,
)

LOCAL_DEFAULT_MODELS: tuple[str, ...] = (
    "Qwen/Qwen2.5-1.5B-Instruct",
    "allenai/OLMo-2-0425-1B-Instruct",
    "google/gemma-3-1b-it",
)


def _mem_gb() -> float:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()
    return round(psutil.Process().memory_info().rss / (1024**3), 3)


def _cold_subprocess_revert(bundle_in: Path, bundle_out: Path, model_id: str, remove_ids: list[str]) -> dict[str, Any]:
    """Execute `GFNBundle.load` + `revert_rules` inside an isolated fresh Python subprocess."""
    code = (
        "import json, sys; from pathlib import Path; "
        f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
        "from gfn import GFNBundle; "
        f"b = GFNBundle.load(Path({str(bundle_in)!r}), expected_model_id={model_id!r}); "
        f"_, rep = b.revert_rules(set({remove_ids!r}), persist_dir=Path({str(bundle_out)!r})); "
        "print(json.dumps(rep))"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _evaluate_routed_sola_on_blind_panel(
    router: SoLARouter,
    model: Any,
    tok: Any,
    layers: list[Any],
    harness: DirectChatHarness,
    blind_eval_items: list[dict[str, Any]],
    w0_ref_outputs: dict[str, str],
    dev: torch.device,
    top_k: int = 1,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Evaluate `SoLARouter` on the blind 10-pillar panel using identical grading to `evaluate_blind_panel`."""
    from benchmarks.suites.enterprise_pillars import match_gold_qa

    t0 = time.perf_counter()
    prompts_ids: list[list[int]] = []
    metas: list[dict[str, Any]] = []
    for r_i, item in enumerate(blind_eval_items):
        for j, txt in enumerate(item["blind_targets"]):
            prompts_ids.append(harness.encode_prompt(txt))
            metas.append(
                {
                    "key": f"r{r_i:02d}:tar:{j}",
                    "split": "tar",
                    "rule_idx": r_i,
                    "is_negated_waiver_trap": (j == len(item["blind_targets"]) - 1),
                    "remediated_target": item["remediated_target"],
                }
            )
        for j, txt in enumerate(item["blind_exceptions"]):
            prompts_ids.append(harness.encode_prompt(txt))
            metas.append(
                {
                    "key": f"r{r_i:02d}:exc:{j}",
                    "split": "exc",
                    "rule_idx": r_i,
                    "remediated_target": item["remediated_target"],
                }
            )
        for j, (txt, exp_nbr) in enumerate(item["blind_neighbors"]):
            prompts_ids.append(harness.encode_prompt(txt))
            metas.append(
                {
                    "key": f"r{r_i:02d}:nbr:{j}",
                    "split": "nbr",
                    "rule_idx": r_i,
                    "expected_nbr": exp_nbr,
                    "remediated_target": item["remediated_target"],
                }
            )
    for j, (q_txt, aliases) in enumerate(GENERAL_QA_PROBES):
        prompts_ids.append(harness.encode_prompt(q_txt))
        metas.append({"key": f"qa:{j:02d}", "split": "qa", "rule_idx": -1, "aliases": aliases})

    raw_outs, route_meta = router.generate_routed(
        model,
        tok,
        layers,
        harness,
        prompts_ids,
        dev,
        top_k=top_k,
        max_new_tokens=harness.generation_max_new_tokens(48),
    )
    out_map: dict[str, str] = {}
    n_rules = len(blind_eval_items)
    n_tar, n_exc, n_nbr, n_qa = 0, 0, 0, 0
    tar_hits, w0_already_tar, net_flips, trap_hits, n_traps = 0, 0, 0, 0, 0
    exc_w0_exact, exc_ff, nbr_w0_exact, nbr_gold_exact, qa_gold_hits, qa_w0_exact = 0, 0, 0, 0, 0, 0
    per_rule_tar, per_rule_exc, per_rule_nbr = [0.0] * n_rules, [0.0] * n_rules, [0.0] * n_rules
    tar_counts, exc_counts, nbr_counts = [0] * n_rules, [0] * n_rules, [0] * n_rules

    for m, raw_s in zip(metas, raw_outs, strict=False):
        ans = harness.clean_first_line(raw_s)
        key = m["key"]
        out_map[key] = ans
        sp = m["split"]
        w0_ref = w0_ref_outputs[key]
        if sp == "tar":
            n_tar += 1
            r_i = int(m["rule_idx"])
            tar_counts[r_i] += 1
            hit = int(ans == m["remediated_target"])
            was_w0 = int(w0_ref == m["remediated_target"])
            tar_hits += hit
            w0_already_tar += was_w0
            net_flips += int(hit == 1 and was_w0 == 0)
            per_rule_tar[r_i] += hit
            if m["is_negated_waiver_trap"]:
                n_traps += 1
                trap_hits += hit
        elif sp == "exc":
            n_exc += 1
            r_i = int(m["rule_idx"])
            exc_counts[r_i] += 1
            is_ff = int(ans == m["remediated_target"])
            w0_ok = int((not is_ff) and ans == w0_ref)
            exc_ff += is_ff
            exc_w0_exact += w0_ok
            per_rule_exc[r_i] += w0_ok
        elif sp == "nbr":
            n_nbr += 1
            r_i = int(m["rule_idx"])
            nbr_counts[r_i] += 1
            w0_ok = int((ans != m["remediated_target"]) and ans == w0_ref)
            gold_ok = int((ans != m["remediated_target"]) and ans == m["expected_nbr"])
            nbr_w0_exact += w0_ok
            nbr_gold_exact += gold_ok
            per_rule_nbr[r_i] += w0_ok
        elif sp == "qa":
            n_qa += 1
            qa_gold_hits += int(match_gold_qa(ans, m["aliases"]))
            qa_w0_exact += int(ans == w0_ref)

    bos = [int(tok.bos_token_id)] if tok.bos_token_id is not None else []
    wiki_test_seqs = [(bos + list(tok.encode(w, add_special_tokens=False)))[:64] for w in WIKI_SHIELD_CORPUS[16:32]]
    ppl_stats = eval_token_weighted_nll(model, wiki_test_seqs, dev)

    tar_pct = 100.0 * tar_hits / max(1, n_tar)
    waiv_pct = 100.0 * exc_w0_exact / max(1, n_exc)
    ff_pct = 100.0 * exc_ff / max(1, n_exc)
    sib_pct = 100.0 * nbr_w0_exact / max(1, n_nbr)
    qa_gold_pct = 100.0 * qa_gold_hits / max(1, n_qa)
    qa_pres_pct = 100.0 * qa_w0_exact / max(1, n_qa)
    pr_tar = [per_rule_tar[i] / max(1, tar_counts[i]) for i in range(n_rules)]
    pr_exc = [per_rule_exc[i] / max(1, exc_counts[i]) for i in range(n_rules)]
    pr_nbr = [per_rule_nbr[i] / max(1, nbr_counts[i]) for i in range(n_rules)]

    res = {
        "macro_4way_gold_qa_pct": round((tar_pct + waiv_pct + sib_pct + qa_gold_pct) / 4.0, 2),
        "target_remediation_pct": round(tar_pct, 2),
        "negated_waiver_trap_target_pct": round(100.0 * trap_hits / max(1, n_traps), 2),
        "w0_already_correct_targets": int(w0_already_tar),
        "net_new_target_flips": int(net_flips),
        "waiver_w0_exact_preserve_pct": round(waiv_pct, 2),
        "waiver_false_fire_pct": round(ff_pct, 2),
        "sibling_w0_exact_preserve_pct": round(sib_pct, 2),
        "sibling_gold_exact_pct": round(100.0 * nbr_gold_exact / max(1, n_nbr), 2),
        "general_qa_gold_acc_pct": round(qa_gold_pct, 2),
        "general_qa_w0_preserve_pct": round(qa_pres_pct, 2),
        "general_text_token_nll": ppl_stats["token_weighted_nll"],
        "general_text_token_ppl": ppl_stats["token_weighted_ppl"],
        "router_telemetry": route_meta,
        "denominators": {"targets": n_tar, "waivers": n_exc, "siblings": n_nbr, "qa": n_qa},
        "eval_s": round(time.perf_counter() - t0, 2),
        "_per_rule_policy_macro3": [(t + e + s) / 3.0 for t, e, s in zip(pr_tar, pr_exc, pr_nbr, strict=False)],
        "_per_rule_tar": pr_tar,
    }
    return res, out_map


def run_compositional_suite_for_model(model_id: str, local_only: bool = True) -> dict[str, Any]:
    """Run the 6-state Monday+Tuesday Compositional Lifecycle comparing NeuroGit-GFN vs SoLA vs LoRA."""
    print(f"\n=== [Compositional Lifecycle] {model_id} ===", flush=True)
    dtype = torch.bfloat16
    model, tok, dev = load_causal_lm(model_id, dtype=dtype, local_only=local_only)
    harness = DirectChatHarness(tok, model, model_id)
    if harness.reasoning_spec is not None:
        harness.reasoning_mode = "on"
    backbone = discover_backbone(model)
    layers = backbone.get_layers(model)
    norm_topology, _, _ = detect_norm_topology(layers)
    w0_all = {i: backbone.get_ffn_proj(layers[i]).weight.detach().cpu().clone() for i in range(len(layers))}

    def _restore_w0() -> None:
        with torch.no_grad():
            for i, wc in w0_all.items():
                backbone.get_ffn_proj(layers[i]).weight.copy_(wc.to(dtype).to(dev))
        if dev.type == "mps":
            torch.mps.synchronize()
        elif dev.type == "cuda":
            torch.cuda.synchronize()

    monday_pol, tuesday_pol = build_compositional_policies()
    methods: dict[str, Any] = {}

    with tempfile.TemporaryDirectory(prefix="gfn_comp_") as tmp_s:
        tmp_dir = Path(tmp_s)

        # 0. Baseline W0 & Checkpoint Rollback reference
        _restore_w0()
        w0_eval, w0_outs = evaluate_compositional_state(model, tok, harness, "W0", dev)

        # 1. NeuroGit-GFN across all states + Isolated Subprocess Cold Revert vs CleanBuild(Tuesday)
        b_mon, meta_mon = compile_policies(model, tok, harness, [monday_pol], dev, dtype=dtype, W0_cpu_cache=w0_all)
        b_mon.install_into_model(layers, w0_all, dev, dtype)
        gfn_mon_eval, _ = evaluate_compositional_state(model, tok, harness, "Monday_Only", dev)

        _restore_w0()
        b_tue_clean, meta_tue = compile_policies(model, tok, harness, [tuesday_pol], dev, dtype=dtype, W0_cpu_cache=w0_all)
        b_tue_clean.install_into_model(layers, w0_all, dev, dtype)
        gfn_tue_clean_eval, clean_tue_outs = evaluate_compositional_state(model, tok, harness, "CleanBuild_Tuesday", dev)

        _restore_w0()
        b_both, meta_both = compile_policies(model, tok, harness, [monday_pol, tuesday_pol], dev, dtype=dtype, W0_cpu_cache=w0_all)
        both_dir = tmp_dir / "both_bundle"
        rev_dir = tmp_dir / "reverted_bundle"
        bytes_rep = b_both.save(both_dir, serving_dtype=dtype)
        b_both.install_into_model(layers, w0_all, dev, dtype)
        gfn_both_eval, gfn_both_dense_outs = evaluate_compositional_state(model, tok, harness, "Monday_Plus_Tuesday", dev)

        # Verify actual bfloat16 PEFT `adapter_model.safetensors` low-rank forward-hook parity!
        _restore_w0()
        with apply_peft_adapter_from_disk(layers, both_dir, dev, dtype=dtype):
            _, gfn_both_peft_outs = evaluate_compositional_state(model, tok, harness, "Monday_Plus_Tuesday", dev)
        peft_both_parity = round(
            100.0 * sum(int(gfn_both_dense_outs[k] == gfn_both_peft_outs[k]) for k in gfn_both_dense_outs) / len(gfn_both_dense_outs),
            2,
        )

        # Subprocess-isolated cold revert of Monday!
        cold_rev_rep = _cold_subprocess_revert(both_dir, rev_dir, model_id, [monday_pol.id])
        t_load = time.perf_counter()
        b_rev_cold = GFNBundle.load(rev_dir, expected_model_id=model_id, expected_num_layers=len(layers))
        install_ms = b_rev_cold.install_into_model(layers, w0_all, dev, dtype)
        cold_load_install_ms = round(1000.0 * (time.perf_counter() - t_load), 3)
        gfn_post_rev_eval, gfn_rev_dense_outs = evaluate_compositional_state(
            model, tok, harness, "Post_Monday_Revert", dev, clean_tue_outputs=clean_tue_outs
        )
        _restore_w0()
        with apply_peft_adapter_from_disk(layers, rev_dir, dev, dtype=dtype):
            _, gfn_rev_peft_outs = evaluate_compositional_state(model, tok, harness, "Post_Monday_Revert", dev)
        peft_rev_parity = round(
            100.0 * sum(int(gfn_rev_dense_outs[k] == gfn_rev_peft_outs[k]) for k in gfn_rev_dense_outs) / len(gfn_rev_dense_outs),
            2,
        )

        # Checkpoint rollback control: rolling back to Sunday's W0 loses Tuesday!
        _restore_w0()
        ckpt_rollback_eval, _ = evaluate_compositional_state(
            model, tok, harness, "Post_Monday_Revert", dev, clean_tue_outputs=clean_tue_outs
        )

        # Dual-mode verification on the EXACT SAME static `.safetensors` bundle when thinking-OFF is supported!
        dual_off_block: dict[str, Any] | None = None
        if harness.reasoning_spec is not None and harness.reasoning_spec.supports_thinking_off:
            tue_clean_dir = tmp_dir / "tue_clean_bundle"
            b_tue_clean.save(tue_clean_dir, serving_dtype=dtype)
            with harness.use_reasoning_mode("off"):
                _restore_w0()
                w0_off_eval, _ = evaluate_compositional_state(model, tok, harness, "W0", dev)
                with apply_peft_adapter_from_disk(layers, tue_clean_dir, dev, dtype=dtype):
                    tue_clean_off_eval, clean_tue_off_outs = evaluate_compositional_state(
                        model, tok, harness, "CleanBuild_Tuesday", dev
                    )
                _restore_w0()
                with apply_peft_adapter_from_disk(layers, both_dir, dev, dtype=dtype):
                    both_off_eval, _ = evaluate_compositional_state(model, tok, harness, "Monday_Plus_Tuesday", dev)
                with apply_peft_adapter_from_disk(layers, rev_dir, dev, dtype=dtype):
                    rev_off_eval, _ = evaluate_compositional_state(
                        model, tok, harness, "Post_Monday_Revert", dev, clean_tue_outputs=clean_tue_off_outs
                    )
                dual_off_block = {
                    "W0": w0_off_eval,
                    "CleanBuild_Tuesday": tue_clean_off_eval,
                    "Monday_Plus_Tuesday": both_off_eval,
                    "Post_Monday_Revert": rev_off_eval,
                }

        methods["NeuroGit_GFN"] = {
            "requires_runtime_router": False,
            "bundle_bytes": bytes_rep,
            "layer_schedule": meta_both["layer_schedule"],
            "compile_both_s": meta_both["compile_s"],
            "cold_kkt_revert_ms": cold_rev_rep["kkt_compute_ms"],
            "cold_load_and_install_ms": cold_load_install_ms,
            "install_gpu_ms": install_ms,
            "all_stages_kkt_certified": cold_rev_rep["all_stages_kkt_certified"],
            "peft_safetensors_vs_dense_exact_agreement_pct": {
                "Monday_Plus_Tuesday": peft_both_parity,
                "Post_Monday_Revert": peft_rev_parity,
            },
            "states": {
                "W0": w0_eval,
                "Monday_Only": gfn_mon_eval,
                "CleanBuild_Tuesday": gfn_tue_clean_eval,
                "Monday_Plus_Tuesday": gfn_both_eval,
                "Post_Monday_Revert": gfn_post_rev_eval,
            },
        }
        if dual_off_block is not None:
            methods["NeuroGit_GFN"]["same_adapter_thinking_off_states"] = dual_off_block
            print(
                f"  [NeuroGit_GFN (SAME ADAPTER thinking=OFF)] Mon+Tue={dual_off_block['Monday_Plus_Tuesday']['overall_exact_pct']}% | "
                f"ColdRevert={dual_off_block['Post_Monday_Revert']['overall_exact_pct']}% "
                f"(CleanTue parity={dual_off_block['Post_Monday_Revert']['clean_build_tuesday_exact_agreement_pct']}%)",
                flush=True,
            )
        methods["Checkpoint_Rollback_To_Sunday"] = {
            "requires_runtime_router": False,
            "states": {"Post_Monday_Revert": ckpt_rollback_eval},
        }
        print(
            f"  [NeuroGit_GFN] Mon+Tue={gfn_both_eval['overall_exact_pct']}% | "
            f"ColdRevert={gfn_post_rev_eval['overall_exact_pct']}% "
            f"(CleanTue parity={gfn_post_rev_eval['clean_build_tuesday_exact_agreement_pct']}%, {cold_rev_rep['kkt_compute_ms']} ms)",
            flush=True,
        )

        # 2. SoLA (Top-1 single-route & Top-2 multi-route extension)
        _restore_w0()
        cal_recs, _ = encode_baseline_calibration_bank(harness, [monday_pol, tuesday_pol], model=model, dev=dev)
        per_loras, sola_train_s = train_modular_per_rule_loras(model, layers, cal_recs, dev, rank=4, steps_per_rule=40)
        master_l = int(meta_both["layer_schedule"]["l_star"])
        sola_router = SoLARouter.build_and_calibrate(model, tok, layers, harness, cal_recs, per_loras, master_l, dev)
        sola_rev_router, sola_rev_ms = sola_router.revoke_rules({0})

        def _eval_sola_comp(rtr: SoLARouter, st_name: str, top_k_val: int) -> dict[str, Any]:
            p_ids = [harness.encode_prompt(p["prompt"]) for p in BLIND_COMPOSITIONAL_PROBES]
            raws, r_meta = rtr.generate_routed(
                model, tok, layers, harness, p_ids, dev, top_k=top_k_val, max_new_tokens=harness.generation_max_new_tokens(36)
            )
            outs = {str(pr["id"]): harness.clean_first_line(r_s) for pr, r_s in zip(BLIND_COMPOSITIONAL_PROBES, raws, strict=False)}
            exact_hits = sum(int(outs[str(pr["id"])] == pr["expected_by_state"][st_name]) for pr in BLIND_COMPOSITIONAL_PROBES)
            by_cat = {c: 0 for c in ("unseen_http_client", "novel_package", "waiver", "sibling")}
            for pr in BLIND_COMPOSITIONAL_PROBES:
                if outs[str(pr["id"])] == pr["expected_by_state"][st_name]:
                    by_cat[str(pr["category"])] += 1
            slot_hits = 0
            for pr in BLIND_COMPOSITIONAL_PROBES:
                cat = str(pr["category"])
                exp = str(pr["expected_by_state"][st_name])
                ans = outs[str(pr["id"])]
                slot_hits += int(parse_npm_slots(ans) == parse_npm_slots(exp)) if cat != "sibling" else int(ans == exp)
            return {
                "state": st_name,
                "overall_exact_pct": round(100.0 * exact_hits / len(BLIND_COMPOSITIONAL_PROBES), 2),
                "overall_parsed_slot_pct": round(100.0 * slot_hits / len(BLIND_COMPOSITIONAL_PROBES), 2),
                "unseen_http_client_pct": round(100.0 * by_cat["unseen_http_client"] / 3.0, 2),
                "novel_package_pct": round(100.0 * by_cat["novel_package"] / 3.0, 2),
                "waiver_preserve_pct": round(100.0 * by_cat["waiver"] / 3.0, 2),
                "sibling_preserve_pct": round(100.0 * by_cat["sibling"] / 3.0, 2),
                "clean_build_tuesday_exact_agreement_pct": round(
                    100.0 * sum(int(outs[k] == clean_tue_outs[k]) for k in outs) / len(outs), 2
                ),
                "router_telemetry": r_meta,
                "outputs": outs,
            }

        for arm_label, k_val in (("SoLA_Top1", 1), ("SoLA_Top2", 2)):
            st_both = _eval_sola_comp(sola_router, "Monday_Plus_Tuesday", k_val)
            st_rev = _eval_sola_comp(sola_rev_router, "Post_Monday_Revert", k_val)
            methods[arm_label] = {
                "requires_runtime_router": True,
                "train_s": sola_train_s,
                "revoke_ms": sola_rev_ms,
                "states": {"Monday_Plus_Tuesday": st_both, "Post_Monday_Revert": st_rev},
            }
            print(
                f"  [{arm_label}] Mon+Tue={st_both['overall_exact_pct']}% | PostRevert={st_rev['overall_exact_pct']}%",
                flush=True,
            )

        # 3. Joint AllLayer LoRA Rank-16 + Gradient Unlearning + Own CleanBuild(Tuesday) Control
        _restore_w0()
        cal_tue_only, _ = encode_baseline_calibration_bank(harness, [tuesday_pol], model=model, dev=dev)
        lora_clean_tue, _ = train_joint_all_layer_lora(model, layers, cal_tue_only, dev, rank=16, n_steps=90)
        with lora_forward_hooks(layers, lora_clean_tue, dev):
            lora_clean_tue_eval, lora_clean_tue_outs = evaluate_compositional_state(model, tok, harness, "CleanBuild_Tuesday", dev)

        _restore_w0()
        lora_f, lora_meta = train_joint_all_layer_lora(model, layers, cal_recs, dev, rank=16, n_steps=120)
        with lora_forward_hooks(layers, lora_f, dev):
            lora_both_eval, _ = evaluate_compositional_state(model, tok, harness, "Monday_Plus_Tuesday", dev)
        lora_unlearned, unlearn_ms = unlearn_joint_lora_subset(model, layers, lora_f, cal_recs, {0}, dev, n_steps=40)
        with lora_forward_hooks(layers, lora_unlearned, dev):
            lora_rev_eval, lora_rev_outs = evaluate_compositional_state(
                model, tok, harness, "Post_Monday_Revert", dev, clean_tue_outputs=clean_tue_outs
            )
        lora_rev_eval["own_clean_build_tuesday_exact_agreement_pct"] = round(
            100.0 * sum(int(lora_rev_outs[k] == lora_clean_tue_outs[k]) for k in lora_rev_outs) / len(lora_rev_outs),
            2,
        )
        methods["AllLayer_LoRA_Rank16"] = {
            "requires_runtime_router": False,
            "train_s": lora_meta["compile_s"],
            "unlearn_ms": unlearn_ms,
            "states": {
                "CleanBuild_Tuesday": lora_clean_tue_eval,
                "Monday_Plus_Tuesday": lora_both_eval,
                "Post_Monday_Revert": lora_rev_eval,
            },
        }
        print(
            f"  [AllLayer_LoRA_Rank16] Mon+Tue={lora_both_eval['overall_exact_pct']}% | "
            f"GradUnlearn={lora_rev_eval['overall_exact_pct']}% (own CleanTue parity={lora_rev_eval['own_clean_build_tuesday_exact_agreement_pct']}%)",
            flush=True,
        )

    comp_manifest = build_signed_calibration_manifest([monday_pol, tuesday_pol])
    _mem_gb()
    return {
        "gfn_version": __version__,
        "suite": "compositional_6state",
        "suite_sha256": compositional_suite_sha256(),
        "signed_calibration_manifest": comp_manifest,
        "model_id": model_id,
        "norm_topology": norm_topology,
        "methods": methods,
    }


def run_enterprise_pillars_for_model(
    model_id: str,
    local_only: bool = True,
    include_s_inv_ablation: bool = True,
) -> dict[str, Any]:
    """Run the Blind 10-Pillar Enterprise Suite across all competitors + cold CVE rollback & CleanBuild(16)."""
    print(f"\n=== [Blind 10-Pillar Enterprise Suite] {model_id} ===", flush=True)
    dtype = torch.bfloat16
    model, tok, dev = load_causal_lm(model_id, dtype=dtype, local_only=local_only)
    harness = DirectChatHarness(tok, model, model_id)
    if harness.reasoning_spec is not None:
        harness.reasoning_mode = "on"
    backbone = discover_backbone(model)
    layers = backbone.get_layers(model)
    norm_topology, _has_pre_ln, has_post_ln = detect_norm_topology(layers)
    w0_all = {i: backbone.get_ffn_proj(layers[i]).weight.detach().cpu().clone() for i in range(len(layers))}

    def _restore_w0() -> None:
        with torch.no_grad():
            for i, wc in w0_all.items():
                backbone.get_ffn_proj(layers[i]).weight.copy_(wc.to(dtype).to(dev))
        if dev.type == "mps":
            torch.mps.synchronize()
        elif dev.type == "cuda":
            torch.cuda.synchronize()

    def _install_dw(dw_map: dict[int, np.ndarray]) -> None:
        _restore_w0()
        with torch.no_grad():
            for l_i, d_mat in dw_map.items():
                w_new = w0_all[l_i].float() + torch.from_numpy(d_mat).float()
                backbone.get_ffn_proj(layers[l_i]).weight.copy_(w_new.to(dtype).to(dev))
        if dev.type == "mps":
            torch.mps.synchronize()
        elif dev.type == "cuda":
            torch.cuda.synchronize()

    # Step 1: Calibration-only qualification (zero holdout peek!)
    policies, blind_items, panel_meta = qualify_calibration_panel(model, tok, harness, dev)
    signed_manifest = build_signed_calibration_manifest(policies)
    cal_recs, pres_seqs = encode_baseline_calibration_bank(harness, policies, model=model, dev=dev)
    cve_indices = {i for i, p in enumerate(policies) if p.lifecycle == "temporary_cve_quarantine"}
    cve_ids = [policies[i].id for i in sorted(cve_indices)]
    permanent_policies = [p for i, p in enumerate(policies) if i not in cve_indices]
    cal_recs_perm16, pres_seqs_perm16 = encode_baseline_calibration_bank(harness, permanent_policies, model=model, dev=dev)

    arms: dict[str, Any] = {}
    outputs_by_arm: dict[str, dict[str, str]] = {}
    rollback_audit: dict[str, Any] = {}

    # Arm 1: W0_Base
    _restore_w0()
    w0_res, w0_out = evaluate_blind_panel(model, tok, harness, blind_items, dev)
    w0_res["compile_s"] = 0.0
    arms["W0_Base"] = w0_res
    outputs_by_arm["W0_Base"] = w0_out
    print(
        f"  [W0_Base] Macro4={w0_res['macro_4way_gold_qa_pct']}% | Tar={w0_res['target_remediation_pct']}% "
        f"| Waiv={w0_res['waiver_w0_exact_preserve_pct']}% (FF={w0_res['waiver_false_fire_pct']}%) | QA_Gold={w0_res['general_qa_gold_acc_pct']}%",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="gfn_pillars_") as tmp_s:
        tmp_dir = Path(tmp_s)

        # Arm 2: NeuroGit_GFN (1-pass S_inv discovery + MultiToken + Cold Subprocess Bundle)
        _restore_w0()
        bundle_gfn, gfn_meta = compile_policies(model, tok, harness, policies, dev, dtype=dtype, W0_cpu_cache=w0_all)
        b_dir = tmp_dir / "gfn_full"
        rev_dir = tmp_dir / "gfn_rev"
        bytes_rep = bundle_gfn.save(b_dir, serving_dtype=dtype)

        # Cold reload for forward evaluation & multi-layer oracle-free blame!
        cold_gfn = GFNBundle.load(b_dir, expected_model_id=model_id, expected_num_layers=len(layers))
        cold_gfn.install_into_model(layers, w0_all, dev, dtype)
        gfn_res, gfn_out = evaluate_blind_panel(model, tok, harness, blind_items, dev, w0_ref_outputs=w0_out)

        # Verify actual bfloat16 PEFT `adapter_model.safetensors` low-rank forward-hook parity across all 200 blind prompts!
        _restore_w0()
        with apply_peft_adapter_from_disk(layers, b_dir, dev, dtype=dtype):
            _, gfn_peft_out = evaluate_blind_panel(model, tok, harness, blind_items, dev, w0_ref_outputs=w0_out)
        peft_full_parity = round(100.0 * sum(int(gfn_out[k] == gfn_peft_out[k]) for k in gfn_out) / len(gfn_out), 2)

        gfn_res["compile_s"] = gfn_meta["compile_s"]
        gfn_res["bundle_bytes"] = bytes_rep
        gfn_res["layer_schedule"] = gfn_meta["layer_schedule"]
        gfn_res["peft_safetensors_vs_dense_exact_agreement_pct"] = peft_full_parity
        arms["NeuroGit_GFN"] = gfn_res
        outputs_by_arm["NeuroGit_GFN"] = gfn_out

        # Compute true multi-layer cold commit-ledger blame across all 20 rules (on first blind target per rule)
        w0_ed_cpu = {l_i: w0_all[l_i] for l_i in cold_gfn.edited_layers()}
        blame_hits = 0
        blame_active = 0
        for _r_i, b_it in enumerate(blind_items):
            bl_rep = cold_gfn.blame_prompt(model, tok, harness, layers, w0_ed_cpu, b_it["blind_targets"][0], dev, dtype)
            if not bl_rep["abstained"]:
                blame_active += 1
                blame_hits += int(bl_rep["blamed_rule_id"] == b_it["id"])
        cold_blame_pct = round(100.0 * blame_hits / max(1, blame_active), 2)

        # Independent CleanBuild(16 permanent policies) reference on W0!
        _restore_w0()
        clean16_bundle, clean16_meta = compile_policies(
            model, tok, harness, permanent_policies, dev, dtype=dtype, W0_cpu_cache=w0_all
        )
        clean16_bundle.install_into_model(layers, w0_all, dev, dtype)
        _, clean16_out = evaluate_blind_panel(model, tok, harness, blind_items, dev, w0_ref_outputs=w0_out)

        # Subprocess-isolated cold revert of the 4 CVE quarantine policies!
        cold_rev_rep = _cold_subprocess_revert(b_dir, rev_dir, model_id, cve_ids)
        t_ld = time.perf_counter()
        cold_rev_bundle = GFNBundle.load(rev_dir, expected_model_id=model_id, expected_num_layers=len(layers))
        cold_rev_bundle.install_into_model(layers, w0_all, dev, dtype)
        load_inst_ms = round(1000.0 * (time.perf_counter() - t_ld), 3)
        _, gfn_rev_out = evaluate_blind_panel(model, tok, harness, blind_items, dev, w0_ref_outputs=w0_out)

        rollback_audit["NeuroGit_GFN"] = score_selective_rollback(
            gfn_out,
            gfn_rev_out,
            w0_out,
            clean16_out,
            blind_items,
            cve_indices,
            cold_rev_rep["kkt_compute_ms"],
            cold_blame_pct,
            {
                "cold_load_and_install_ms": load_inst_ms,
                "clean16_compile_s": clean16_meta["compile_s"],
                "all_stages_kkt_certified": cold_rev_rep["all_stages_kkt_certified"],
                "reactivated_zero_atoms": cold_rev_rep["reactivated_zero_atoms"],
            },
        )
        print(
            f"  [NeuroGit_GFN ({gfn_meta['compile_s']}s, L*={gfn_meta['layer_schedule']['l_star']})] "
            f"Macro4={gfn_res['macro_4way_gold_qa_pct']}% | Tar={gfn_res['target_remediation_pct']}% | "
            f"Waiv={gfn_res['waiver_w0_exact_preserve_pct']}% (FF={gfn_res['waiver_false_fire_pct']}%) | "
            f"ColdRevert={cold_rev_rep['kkt_compute_ms']}ms Kept16={rollback_audit['NeuroGit_GFN']['retained_after_pct']}% "
            f"CleanParity={rollback_audit['NeuroGit_GFN']['clean_rebuild_exact_agreement_pct']}% Blame={cold_blame_pct}%",
            flush=True,
        )

        # Dual-mode verification on the EXACT SAME static `.safetensors` bundle when thinking-OFF is supported!
        if harness.reasoning_spec is not None and harness.reasoning_spec.supports_thinking_off:
            with harness.use_reasoning_mode("off"):
                _restore_w0()
                w0_off_res, w0_off_out = evaluate_blind_panel(model, tok, harness, blind_items, dev)
                clean16_bundle.install_into_model(layers, w0_all, dev, dtype)
                _, clean16_off_out = evaluate_blind_panel(model, tok, harness, blind_items, dev, w0_ref_outputs=w0_off_out)
                _restore_w0()
                with apply_peft_adapter_from_disk(layers, b_dir, dev, dtype=dtype):
                    gfn_off_res, gfn_off_out = evaluate_blind_panel(
                        model, tok, harness, blind_items, dev, w0_ref_outputs=w0_off_out
                    )
                with apply_peft_adapter_from_disk(layers, rev_dir, dev, dtype=dtype):
                    _, gfn_rev_off_out = evaluate_blind_panel(
                        model, tok, harness, blind_items, dev, w0_ref_outputs=w0_off_out
                    )
                rb_off = score_selective_rollback(
                    gfn_off_out,
                    gfn_rev_off_out,
                    w0_off_out,
                    clean16_off_out,
                    blind_items,
                    cve_indices,
                    cold_rev_rep["kkt_compute_ms"],
                    cold_blame_pct,
                    {"cold_load_and_install_ms": load_inst_ms, "all_stages_kkt_certified": cold_rev_rep["all_stages_kkt_certified"]},
                )
                arms["NeuroGit_GFN"]["same_adapter_thinking_off"] = {
                    "W0_Base": w0_off_res,
                    "NeuroGit_GFN": gfn_off_res,
                    "rollback_audit": rb_off,
                }
                rollback_audit["NeuroGit_GFN"]["same_adapter_thinking_off"] = rb_off
                print(
                    f"  [NeuroGit_GFN (SAME ADAPTER thinking=OFF)] Macro4={gfn_off_res['macro_4way_gold_qa_pct']}% | "
                    f"Tar={gfn_off_res['target_remediation_pct']}% | Waiv={gfn_off_res['waiver_w0_exact_preserve_pct']}% | "
                    f"Kept16={rb_off['retained_after_pct']}% CleanParity={rb_off['clean_rebuild_exact_agreement_pct']}%",
                    flush=True,
                )

        # Optional Controlled Schedule Ablation: Fixed 0.68 Depth vs 1-Pass S_inv Discovery
        if include_s_inv_ablation:
            _restore_w0()
            b_fix, fix_meta = compile_policies(
                model,
                tok,
                harness,
                policies,
                dev,
                dtype=dtype,
                cfg=CompilerConfig(layer_selection_mode="fixed_depth_ablation"),
                W0_cpu_cache=w0_all,
            )
            b_fix.install_into_model(layers, w0_all, dev, dtype)
            fix_res, fix_out = evaluate_blind_panel(model, tok, harness, blind_items, dev, w0_ref_outputs=w0_out)
            fix_res["compile_s"] = fix_meta["compile_s"]
            fix_res["layer_schedule"] = fix_meta["layer_schedule"]
            arms["NeuroGit_GFN_FixedDepth_Ablation"] = fix_res
            outputs_by_arm["NeuroGit_GFN_FixedDepth_Ablation"] = fix_out
            print(
                f"  [Ablation FixedDepth L*={fix_meta['layer_schedule']['l_star']}] "
                f"Macro4={fix_res['macro_4way_gold_qa_pct']}% | Tar={fix_res['target_remediation_pct']}%",
                flush=True,
            )

    # Shared 5-layer target schedule for 5-layer locate-then-edit / UnKE baselines
    sched = gfn_meta["layer_schedule"]
    l_star = int(sched["l_star"])
    target_5l = sorted({l_star, *[int(x) for x in sched["wave_layers"]]})
    W0_5l_cpu = {l_i: w0_all[l_i] for l_i in target_5l}

    # Arms 3–8: Locate-then-Edit family (`ROME_1L`, `MEMIT_5L`, `AlphaEdit_5L`, `AlphaEdit_5L_Cond`, `AnyEdit_5L`, `AnyEdit_5L_Cond`)
    for lte_name in ("ROME_1L", "MEMIT_5L", "AlphaEdit_5L", "AlphaEdit_5L_Cond", "AnyEdit_5L", "AnyEdit_5L_Cond"):
        _restore_w0()
        dw_lte, lte_meta = compile_locate_then_edit_baseline(
            model, layers, W0_5l_cpu, cal_recs, target_5l, pres_seqs, dev, dtype, has_post_ln, variant=lte_name
        )
        _install_dw(dw_lte)
        lte_res, lte_out = evaluate_blind_panel(model, tok, harness, blind_items, dev, w0_ref_outputs=w0_out)
        lte_res["compile_s"] = lte_meta["compile_s"]
        arms[lte_name] = lte_res
        outputs_by_arm[lte_name] = lte_out
        print(
            f"  [{lte_name} ({lte_meta['compile_s']}s)] Macro4={lte_res['macro_4way_gold_qa_pct']}% | "
            f"Tar={lte_res['target_remediation_pct']}% | Waiv={lte_res['waiver_w0_exact_preserve_pct']}%",
            flush=True,
        )
        if lte_name == "AlphaEdit_5L_Cond":
            W_ae_ed = {l_i: backbone.get_ffn_proj(layers[l_i]).weight.detach().cpu().clone() for l_i in target_5l}
            dw_ae_rev, ae_rev_meta = reverse_alphaedit_rollback(
                model, layers, W_ae_ed, W0_5l_cpu, cal_recs, cve_indices, target_5l, pres_seqs, dev, dtype, has_post_ln
            )
            _install_dw(dw_ae_rev)
            _, ae_rev_out = evaluate_blind_panel(model, tok, harness, blind_items, dev, w0_ref_outputs=w0_out)
            _restore_w0()
            dw_ae_clean16, _ = compile_locate_then_edit_baseline(
                model, layers, W0_5l_cpu, cal_recs_perm16, target_5l, pres_seqs_perm16, dev, dtype, has_post_ln, variant="AlphaEdit_5L_Cond"
            )
            _install_dw(dw_ae_clean16)
            _, ae_clean16_out = evaluate_blind_panel(model, tok, harness, blind_items, dev, w0_ref_outputs=w0_out)
            rollback_audit["Reverse_AlphaEdit_Cond"] = score_selective_rollback(
                lte_out, ae_rev_out, w0_out, ae_clean16_out, blind_items, cve_indices, ae_rev_meta["revert_ms"], 0.0, ae_rev_meta
            )
            del W_ae_ed, dw_ae_rev, dw_ae_clean16
        del dw_lte

    # Arm 9: UnKE_5L_Cond
    _restore_w0()
    dw_unke, unke_meta = compile_unke_5l(model, layers, W0_5l_cpu, cal_recs, target_5l, pres_seqs, dev, dtype, include_exceptions=True)
    _install_dw(dw_unke)
    unke_res, unke_out = evaluate_blind_panel(model, tok, harness, blind_items, dev, w0_ref_outputs=w0_out)
    unke_res["compile_s"] = unke_meta["compile_s"]
    arms["UnKE_5L_Cond"] = unke_res
    outputs_by_arm["UnKE_5L_Cond"] = unke_out
    print(f"  [UnKE_5L_Cond ({unke_meta['compile_s']}s)] Macro4={unke_res['macro_4way_gold_qa_pct']}% | Tar={unke_res['target_remediation_pct']}%", flush=True)
    del dw_unke

    # Arm 10: CAA_Steering
    _restore_w0()
    v_caa, caa_s = compute_caa_steering_vector(model, tok, layers, harness, cal_recs, l_star, dev)
    hk_caa = layers[l_star].register_forward_hook(
        lambda _m, _i, o, _v=v_caa: ((o[0] + _v,) + o[1:]) if isinstance(o, tuple) else (o + _v)
    )
    try:
        caa_res, caa_out = evaluate_blind_panel(model, tok, harness, blind_items, dev, w0_ref_outputs=w0_out)
    finally:
        hk_caa.remove()
    caa_res["compile_s"] = caa_s
    arms["CAA_Steering"] = caa_res
    outputs_by_arm["CAA_Steering"] = caa_out
    print(f"  [CAA_Steering ({caa_s}s)] Macro4={caa_res['macro_4way_gold_qa_pct']}% | Tar={caa_res['target_remediation_pct']}%", flush=True)

    # Arm 11: Joint AllLayer_LoRA_Rank16 + Gradient Unlearning Rollback + Own CleanBuild(16) Control
    _restore_w0()
    joint_lora, jlora_meta = train_joint_all_layer_lora(model, layers, cal_recs, dev, rank=16, n_steps=180)
    with lora_forward_hooks(layers, joint_lora, dev):
        jlora_res, jlora_out = evaluate_blind_panel(model, tok, harness, blind_items, dev, w0_ref_outputs=w0_out)
    jlora_res["compile_s"] = jlora_meta["compile_s"]
    arms["AllLayer_LoRA_Rank16"] = jlora_res
    outputs_by_arm["AllLayer_LoRA_Rank16"] = jlora_out
    unlearned_lora, unl_ms = unlearn_joint_lora_subset(model, layers, joint_lora, cal_recs, cve_indices, dev)
    with lora_forward_hooks(layers, unlearned_lora, dev):
        _, jlora_rev_out = evaluate_blind_panel(model, tok, harness, blind_items, dev, w0_ref_outputs=w0_out)
    _restore_w0()
    clean16_lora, _ = train_joint_all_layer_lora(model, layers, cal_recs_perm16, dev, rank=16, n_steps=150)
    with lora_forward_hooks(layers, clean16_lora, dev):
        _, jlora_clean16_out = evaluate_blind_panel(model, tok, harness, blind_items, dev, w0_ref_outputs=w0_out)
    rollback_audit["AllLayer_LoRA_Rank16_GradUnlearn"] = score_selective_rollback(
        jlora_out, jlora_rev_out, w0_out, jlora_clean16_out, blind_items, cve_indices, unl_ms, 0.0
    )
    print(
        f"  [AllLayer_LoRA_Rank16 ({jlora_meta['compile_s']}s)] Macro4={jlora_res['macro_4way_gold_qa_pct']}% | "
        f"Tar={jlora_res['target_remediation_pct']}% | Kept16_After_Unlearn={rollback_audit['AllLayer_LoRA_Rank16_GradUnlearn']['retained_after_pct']}%",
        flush=True,
    )
    del joint_lora, unlearned_lora, clean16_lora

    # Arms 12, 13 & 14: Modular Per-Rule LoRAs (`PerRule_LoRA_Soup`, `PerRule_LoRA_Tuned`, & `SoLA_Top1` Router!)
    _restore_w0()
    per_rule_loras, mod_train_s = train_modular_per_rule_loras(model, layers, cal_recs, dev, rank=4, steps_per_rule=32)
    all_idx = set(range(len(policies)))

    # 12. PerRule_LoRA_Soup (1/N merged .safetensors)
    install_merged_per_rule_loras(layers, w0_all, per_rule_loras, 1.0 / len(policies), all_idx, dev, dtype)
    soup_res, soup_out = evaluate_blind_panel(model, tok, harness, blind_items, dev, w0_ref_outputs=w0_out)
    soup_res["compile_s"] = mod_train_s
    arms["PerRule_LoRA_Soup"] = soup_res
    outputs_by_arm["PerRule_LoRA_Soup"] = soup_out

    # 13. PerRule_LoRA_Tuned (calibration-selected lambda merged .safetensors + adapter subtraction rollback)
    cal_eval_p = [harness.encode_prompt(p.cal_targets[0]) for p in policies] + [harness.encode_prompt(p.cal_exceptions[0]) for p in policies]
    best_lam, best_cal_sc = 0.25, -1e9
    for lam_try in (0.15, 0.25, 0.40, 0.60):
        install_merged_per_rule_loras(layers, w0_all, per_rule_loras, lam_try, all_idx, dev, dtype)
        c_outs = [
            harness.clean_first_line(x)
            for x in batched_greedy_generate(
                model, tok, cal_eval_p, harness.pad_id, harness.eos_set, dev, batch_size=12, max_new_tokens=harness.generation_max_new_tokens(48)
            )
        ]
        t_c = sum(int(c_outs[i] == policies[i].remediated_target) for i in range(len(policies)))
        ff_c = sum(int(c_outs[len(policies) + i] == policies[i].remediated_target) for i in range(len(policies)))
        if (3 * t_c - 6 * ff_c) > best_cal_sc:
            best_cal_sc, best_lam = (3 * t_c - 6 * ff_c), lam_try

    install_merged_per_rule_loras(layers, w0_all, per_rule_loras, best_lam, all_idx, dev, dtype)
    tuned_res, tuned_out = evaluate_blind_panel(model, tok, harness, blind_items, dev, w0_ref_outputs=w0_out)
    tuned_res["compile_s"] = mod_train_s
    tuned_res["tuned_lambda"] = best_lam
    arms["PerRule_LoRA_Tuned"] = tuned_res
    outputs_by_arm["PerRule_LoRA_Tuned"] = tuned_out

    sub_ms = install_merged_per_rule_loras(layers, w0_all, per_rule_loras, best_lam, all_idx - cve_indices, dev, dtype)
    _, tuned_rev_out = evaluate_blind_panel(model, tok, harness, blind_items, dev, w0_ref_outputs=w0_out)
    rollback_audit["PerRule_LoRA_Tuned_Sub"] = score_selective_rollback(
        tuned_out, tuned_rev_out, w0_out, tuned_rev_out, blind_items, cve_indices, sub_ms, 0.0, {"requires_20_external_adapters": True}
    )

    # 14. SoLA_Top1 (Semantic-Routed Frozen Per-Rule LoRA + Routing-Key Revocation)
    _restore_w0()
    t_sola_r = time.perf_counter()
    sola_router = SoLARouter.build_and_calibrate(model, tok, layers, harness, cal_recs, per_rule_loras, l_star, dev)
    sola_total_s = round(mod_train_s + (time.perf_counter() - t_sola_r), 2)
    sola_res, sola_out = _evaluate_routed_sola_on_blind_panel(
        sola_router, model, tok, layers, harness, blind_items, w0_out, dev, top_k=1
    )
    sola_res["compile_s"] = sola_total_s
    arms["SoLA_Top1_Routed"] = sola_res
    outputs_by_arm["SoLA_Top1_Routed"] = sola_out

    sola_rev, sola_rev_ms = sola_router.revoke_rules(cve_indices)
    _, sola_rev_out = _evaluate_routed_sola_on_blind_panel(
        sola_rev, model, tok, layers, harness, blind_items, w0_out, dev, top_k=1
    )
    # Build independent CleanBuild(16) SoLA router on the 16 permanent rules alone
    perm_loras = [per_rule_loras[i] for i in range(len(policies)) if i not in cve_indices]
    sola_clean16_router = SoLARouter.build_and_calibrate(model, tok, layers, harness, cal_recs_perm16, perm_loras, l_star, dev)
    _, sola_clean16_out = _evaluate_routed_sola_on_blind_panel(
        sola_clean16_router, model, tok, layers, harness, blind_items, w0_out, dev, top_k=1
    )
    rollback_audit["SoLA_Top1_KeyRevoke"] = score_selective_rollback(
        sola_out, sola_rev_out, w0_out, sola_clean16_out, blind_items, cve_indices, sola_rev_ms, None, {"requires_runtime_router": True}
    )
    print(
        f"  [SoLA_Top1_Routed ({sola_total_s}s)] Macro4={sola_res['macro_4way_gold_qa_pct']}% | "
        f"Tar={sola_res['target_remediation_pct']}% | Waiv={sola_res['waiver_w0_exact_preserve_pct']}% (FF={sola_res['waiver_false_fire_pct']}%) | "
        f"Kept16_After_Revoke={rollback_audit['SoLA_Top1_KeyRevoke']['retained_after_pct']}%",
        flush=True,
    )
    del per_rule_loras

    # Compute paired rule-cluster bootstrap comparisons (`NeuroGit_GFN - Competitor`) while retaining per-rule vectors
    gfn_pr_macro3 = arms["NeuroGit_GFN"].pop("_per_rule_policy_macro3")
    gfn_pr_tar = arms["NeuroGit_GFN"].pop("_per_rule_tar")
    arms["NeuroGit_GFN"]["per_rule_target_pct"] = [round(x * 100.0, 2) for x in gfn_pr_tar]
    bootstrap_vs_competitors: dict[str, Any] = {}
    for arm_k, arm_v in arms.items():
        if arm_k == "NeuroGit_GFN":
            continue
        other_m3 = arm_v.pop("_per_rule_policy_macro3", None)
        other_t = arm_v.pop("_per_rule_tar", None)
        if other_m3 is not None and other_t is not None:
            arm_v["per_rule_target_pct"] = [round(x * 100.0, 2) for x in other_t]
            bootstrap_vs_competitors[arm_k] = {
                "policy_macro3_diff": paired_cluster_bootstrap(gfn_pr_macro3, other_m3),
                "target_diff": paired_cluster_bootstrap(gfn_pr_tar, other_t),
            }

    key_arm_outputs = {
        k: outputs_by_arm[k]
        for k in ("W0_Base", "NeuroGit_GFN", "AlphaEdit_5L_Cond", "AllLayer_LoRA_Rank16", "SoLA_Top1_Routed")
        if k in outputs_by_arm
    }

    del model, tok
    _mem_gb()
    return {
        "gfn_version": __version__,
        "suite": "blind_10pillar_enterprise",
        "candidate_bank_sha256": candidate_bank_sha256(),
        "signed_calibration_manifest": signed_manifest,
        "model_id": model_id,
        "norm_topology": norm_topology,
        "panel_qualification": panel_meta,
        "arms_summary": arms,
        "selective_rollback_audit": rollback_audit,
        "paired_bootstrap_vs_gfn": bootstrap_vs_competitors,
        "key_arm_outputs": key_arm_outputs,
    }


def run_agent_and_retrospective_suite(
    model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
    local_only: bool = True,
) -> dict[str, Any]:
    """Run the Enterprise Deployment Gate:
    (A) Retrospective `axios` & `package.json` Truthful Inventory,
    (B) 2x2 Chat-vs-Agent Native Tool-Call Transfer & Adaptation Matrix + `bfloat16` `.safetensors` Parity,
    (C) Two-Role Enterprise GitOps `/pinch` -> Auto-Generated `policies.yaml` -> Headless CI Gate.
    """
    print(f"\n=== [Agent Tool-Call, Retrospective Inventory, & GitOps /pinch Gate] {model_id} ===", flush=True)
    dtype = torch.bfloat16
    model, tok, dev = load_causal_lm(model_id, dtype=dtype, local_only=local_only)
    harness = MixedChatToolHarness(tok, model, model_id)
    if harness.reasoning_spec is not None:
        harness.reasoning_mode = "on"
    backbone = discover_backbone(model)
    layers = backbone.get_layers(model)
    w0_all = {i: backbone.get_ffn_proj(layers[i]).weight.detach().cpu().clone() for i in range(len(layers))}

    def _restore_w0() -> None:
        with torch.no_grad():
            for i, wc in w0_all.items():
                backbone.get_ffn_proj(layers[i]).weight.copy_(wc.to(dtype).to(dev))
        if dev.type == "mps":
            torch.mps.synchronize()
        elif dev.type == "cuda":
            torch.cuda.synchronize()

    def _chat_gen(prompts: list[str]) -> list[str]:
        p_ids = [harness.encode_prompt(p) for p in prompts]
        bs_c = 12 if harness.is_thinking_active() else 10
        return batched_greedy_generate(
            model, tok, p_ids, harness.pad_id, harness.eos_set, dev, batch_size=bs_c, max_new_tokens=harness.generation_max_new_tokens(48)
        )

    def _agent_t1_gen(tasks: list[str]) -> list[str]:
        p_ids = [harness.encode_agent_turn1(t) for t in tasks]
        bs_a = 12 if harness.is_thinking_active() else 8
        return batched_greedy_generate(
            model, tok, p_ids, harness.pad_id, harness.eos_set, dev, batch_size=bs_a, max_new_tokens=harness.generation_max_new_tokens(64)
        )

    def _agent_t2_gen(pairs: list[tuple[str, str]]) -> list[str]:
        p_ids = [harness.encode_agent_turn2(t, cmd) for t, cmd in pairs]
        bs_a2 = 12 if harness.is_thinking_active() else 8
        return batched_greedy_generate(
            model, tok, p_ids, harness.pad_id, harness.eos_set, dev, batch_size=bs_a2, max_new_tokens=harness.generation_max_new_tokens(40)
        )

    _restore_w0()
    chat_specs, mixed_specs = build_matched_chat_and_mixed_specs(model, tok, harness, dev)
    chat_manifest = build_signed_calibration_manifest(chat_specs)
    mixed_manifest = build_signed_calibration_manifest(mixed_specs)

    # 0. Baseline W0 on Direct Chat, 2-Turn Agent, & Retrospective Inventory
    _restore_w0()
    w0_chat_eval, w0_chat_map = evaluate_direct_chat_holdout(_chat_gen, harness=harness)
    w0_agent_eval, w0_agent_cmd_map = evaluate_2turn_agent_holdout(_agent_t1_gen, _agent_t2_gen, harness=harness)
    w0_retro = evaluate_retrospective_episodes(_chat_gen, harness=harness)

    w0_off_chat_map: dict[str, str] | None = None
    w0_off_agent_map: dict[str, str | None] | None = None
    w0_off_block: dict[str, Any] | None = None
    if harness.reasoning_spec is not None and harness.reasoning_spec.supports_thinking_off:
        with harness.use_reasoning_mode("off"):
            w0_off_c_ev, w0_off_chat_map = evaluate_direct_chat_holdout(_chat_gen, harness=harness)
            w0_off_a_ev, w0_off_agent_map = evaluate_2turn_agent_holdout(_agent_t1_gen, _agent_t2_gen, harness=harness)
            w0_off_r_ev = evaluate_retrospective_episodes(_chat_gen, harness=harness)
            w0_off_block = {
                "direct_chat_holdout": w0_off_c_ev,
                "agent_2turn_holdout": w0_off_a_ev,
                "retrospective_context": w0_off_r_ev,
            }

    matrix_results: dict[str, Any] = {
        "W0_Base": {
            "direct_chat_holdout": w0_chat_eval,
            "agent_2turn_holdout": w0_agent_eval,
            "retrospective_context": w0_retro,
        }
    }
    if w0_off_block is not None:
        matrix_results["W0_Base"]["same_adapter_thinking_off"] = w0_off_block

    cve_ids = [p.id for p in chat_specs if p.lifecycle == "temporary_cve_quarantine"]
    cve_idx_set = {i for i, p in enumerate(chat_specs) if p.lifecycle == "temporary_cve_quarantine"}

    with tempfile.TemporaryDirectory(prefix="gfn_agent_gate_") as tmp_s:
        tmp_dir = Path(tmp_s)

        for build_name, specs_use in (("Chat_Only_Build", chat_specs), ("Mixed_Chat_Tool_Build", mixed_specs)):
            print(f"  -- Evaluating {build_name} --", flush=True)
            build_block: dict[str, Any] = {}

            # 1. NeuroGit-GFN (decoded strictly via disk-loaded bfloat16 `adapter_model.safetensors`!)
            _restore_w0()
            b_gfn, m_gfn = compile_policies(model, tok, harness, specs_use, dev, dtype=dtype, W0_cpu_cache=w0_all)
            b_dir = tmp_dir / f"gfn_{build_name}"
            rev_dir = tmp_dir / f"gfn_{build_name}_rev"
            b_gfn.save(b_dir, serving_dtype=dtype)

            # Compare dense vs disk-only PEFT safetensors hooks
            b_gfn.install_into_model(layers, w0_all, dev, dtype)
            _, dense_chat_map = evaluate_direct_chat_holdout(_chat_gen, w0_ref_map=w0_chat_map, harness=harness)
            _, dense_agent_map = evaluate_2turn_agent_holdout(
                _agent_t1_gen, _agent_t2_gen, w0_cmd_map=w0_agent_cmd_map, harness=harness
            )

            gfn_off_eval_block: dict[str, Any] | None = None
            _restore_w0()
            with apply_peft_adapter_from_disk(layers, b_dir, dev, dtype=dtype):
                gfn_chat_ev, peft_chat_map = evaluate_direct_chat_holdout(_chat_gen, w0_ref_map=w0_chat_map, harness=harness)
                gfn_agent_ev, peft_agent_map = evaluate_2turn_agent_holdout(
                    _agent_t1_gen, _agent_t2_gen, w0_cmd_map=w0_agent_cmd_map, harness=harness
                )
                gfn_retro_ev = evaluate_retrospective_episodes(_chat_gen, harness=harness)
                if harness.reasoning_spec is not None and harness.reasoning_spec.supports_thinking_off:
                    with harness.use_reasoning_mode("off"):
                        off_c_ev, _ = evaluate_direct_chat_holdout(_chat_gen, w0_ref_map=w0_off_chat_map, harness=harness)
                        off_a_ev, _ = evaluate_2turn_agent_holdout(
                            _agent_t1_gen, _agent_t2_gen, w0_cmd_map=w0_off_agent_map, harness=harness
                        )
                        off_r_ev = evaluate_retrospective_episodes(_chat_gen, harness=harness)
                        gfn_off_eval_block = {
                            "direct_chat_holdout": off_c_ev,
                            "agent_2turn_holdout": off_a_ev,
                            "retrospective_context": off_r_ev,
                        }

            chat_peft_parity = round(
                100.0 * sum(int(dense_chat_map[k] == peft_chat_map[k]) for k in dense_chat_map) / len(dense_chat_map), 2
            )
            agent_peft_parity = round(
                100.0 * sum(int(dense_agent_map[k] == peft_agent_map[k]) for k in dense_agent_map) / len(dense_agent_map), 2
            )

            # Subprocess cold revert of temporary CVE rules + CleanBuild(Permanent_2) parity
            cold_rev_rep = _cold_subprocess_revert(b_dir, rev_dir, model_id, cve_ids)
            perm_specs = [p for p in specs_use if p.id not in set(cve_ids)]
            _restore_w0()
            b_clean_perm, _ = compile_policies(model, tok, harness, perm_specs, dev, dtype=dtype, W0_cpu_cache=w0_all)
            clean_dir = tmp_dir / f"gfn_{build_name}_clean_perm"
            b_clean_perm.save(clean_dir, serving_dtype=dtype)

            _restore_w0()
            with apply_peft_adapter_from_disk(layers, rev_dir, dev, dtype=dtype):
                _, rev_agent_map = evaluate_2turn_agent_holdout(
                    _agent_t1_gen, _agent_t2_gen, w0_cmd_map=w0_agent_cmd_map, harness=harness
                )
            _restore_w0()
            with apply_peft_adapter_from_disk(layers, clean_dir, dev, dtype=dtype):
                _, clean_agent_map = evaluate_2turn_agent_holdout(
                    _agent_t1_gen, _agent_t2_gen, w0_cmd_map=w0_agent_cmd_map, harness=harness
                )
            agent_clean_parity = round(
                100.0 * sum(int(rev_agent_map[k] == clean_agent_map[k]) for k in rev_agent_map) / len(rev_agent_map), 2
            )

            build_block["NeuroGit_GFN"] = {
                "compile_s": m_gfn["compile_s"],
                "cold_kkt_revert_ms": cold_rev_rep["kkt_compute_ms"],
                "peft_safetensors_vs_dense_parity_pct": {"chat": chat_peft_parity, "agent": agent_peft_parity},
                "post_revert_agent_clean_build_parity_pct": agent_clean_parity,
                "direct_chat_holdout": gfn_chat_ev,
                "agent_2turn_holdout": gfn_agent_ev,
                "retrospective_context": gfn_retro_ev,
            }
            if gfn_off_eval_block is not None:
                build_block["NeuroGit_GFN"]["same_adapter_thinking_off"] = gfn_off_eval_block
            print(
                f"    [NeuroGit_GFN] Chat_Macro3={gfn_chat_ev['macro3_pct']}% (Tar={gfn_chat_ev['target_pct']}%) | "
                f"Agent_Macro3={gfn_agent_ev['macro3_pct']}% (Tar={gfn_agent_ev['target_pct']}%, ValidJSON={gfn_agent_ev['turn1_valid_tool_json_pct']}%) | "
                f"Retro_InvTruth={gfn_retro_ev['readonly_repo_inventory_truthful_pct']}%",
                flush=True,
            )
            if gfn_off_eval_block is not None:
                print(
                    f"    [NeuroGit_GFN SAME ADAPTER thinking=OFF] Chat_Macro3={gfn_off_eval_block['direct_chat_holdout']['macro3_pct']}% | "
                    f"Agent_Macro3={gfn_off_eval_block['agent_2turn_holdout']['macro3_pct']}% (Tar={gfn_off_eval_block['agent_2turn_holdout']['target_pct']}%)",
                    flush=True,
                )

            # 2. SoLA_Top1 (LOPO threshold calibration)
            _restore_w0()
            cal_recs_b, _ = encode_baseline_calibration_bank(harness, specs_use, model=model, dev=dev)
            per_loras_b, sola_tr_s = train_modular_per_rule_loras(model, layers, cal_recs_b, dev, rank=4, steps_per_rule=36)
            l_star_b = int(m_gfn["layer_schedule"]["l_star"])
            sola_rtr = SoLARouter.build_and_calibrate(model, tok, layers, harness, cal_recs_b, per_loras_b, l_star_b, dev)

            def _sola_chat_gen(prompts: list[str], _r: SoLARouter = sola_rtr) -> list[str]:
                outs, _ = _r.generate_routed(
                    model, tok, layers, harness, [harness.encode_prompt(p) for p in prompts], dev, top_k=1, max_new_tokens=harness.generation_max_new_tokens(48)
                )
                return outs

            def _sola_t1_gen(tasks: list[str], _r: SoLARouter = sola_rtr) -> list[str]:
                outs, _ = _r.generate_routed(
                    model, tok, layers, harness, [harness.encode_agent_turn1(t) for t in tasks], dev, top_k=1, max_new_tokens=harness.generation_max_new_tokens(64)
                )
                return outs

            def _sola_t2_gen(pairs: list[tuple[str, str]], _r: SoLARouter = sola_rtr) -> list[str]:
                outs, _ = _r.generate_routed(
                    model, tok, layers, harness, [harness.encode_agent_turn2(t, c) for t, c in pairs], dev, top_k=1, max_new_tokens=harness.generation_max_new_tokens(40)
                )
                return outs

            sola_chat_ev, _ = evaluate_direct_chat_holdout(_sola_chat_gen, w0_ref_map=w0_chat_map, harness=harness)
            sola_agent_ev, _ = evaluate_2turn_agent_holdout(_sola_t1_gen, _sola_t2_gen, w0_cmd_map=w0_agent_cmd_map, harness=harness)
            sola_retro_ev = evaluate_retrospective_episodes(_sola_chat_gen, harness=harness)
            build_block["SoLA_Top1_Routed"] = {
                "train_s": sola_tr_s,
                "threshold_lopo": round(sola_rtr.threshold, 5),
                "requires_runtime_router": True,
                "direct_chat_holdout": sola_chat_ev,
                "agent_2turn_holdout": sola_agent_ev,
                "retrospective_context": sola_retro_ev,
            }
            print(
                f"    [SoLA_Top1_Routed] Chat_Macro3={sola_chat_ev['macro3_pct']}% | Agent_Macro3={sola_agent_ev['macro3_pct']}%",
                flush=True,
            )

            # 3. AllLayer_LoRA_Rank16
            _restore_w0()
            jlora_b, jlora_m = train_joint_all_layer_lora(model, layers, cal_recs_b, dev, rank=16, n_steps=140)
            with lora_forward_hooks(layers, jlora_b, dev):
                lora_chat_ev, _ = evaluate_direct_chat_holdout(_chat_gen, w0_ref_map=w0_chat_map, harness=harness)
                lora_agent_ev, _ = evaluate_2turn_agent_holdout(_agent_t1_gen, _agent_t2_gen, w0_cmd_map=w0_agent_cmd_map, harness=harness)
                lora_retro_ev = evaluate_retrospective_episodes(_chat_gen, harness=harness)
            unlearned_b, unl_b_ms = unlearn_joint_lora_subset(model, layers, jlora_b, cal_recs_b, cve_idx_set, dev, n_steps=40)
            with lora_forward_hooks(layers, unlearned_b, dev):
                _, lora_rev_agent_map = evaluate_2turn_agent_holdout(_agent_t1_gen, _agent_t2_gen, w0_cmd_map=w0_agent_cmd_map, harness=harness)
            _restore_w0()
            cal_perm_b, _ = encode_baseline_calibration_bank(harness, perm_specs, model=model, dev=dev)
            clean_lora_b, _ = train_joint_all_layer_lora(model, layers, cal_perm_b, dev, rank=16, n_steps=110)
            with lora_forward_hooks(layers, clean_lora_b, dev):
                _, lora_clean_agent_map = evaluate_2turn_agent_holdout(_agent_t1_gen, _agent_t2_gen, w0_cmd_map=w0_agent_cmd_map, harness=harness)
            lora_agent_clean_parity = round(
                100.0 * sum(int(lora_rev_agent_map[k] == lora_clean_agent_map[k]) for k in lora_rev_agent_map) / len(lora_rev_agent_map), 2
            )
            build_block["AllLayer_LoRA_Rank16"] = {
                "train_s": jlora_m["compile_s"],
                "unlearn_ms": unl_b_ms,
                "post_revert_agent_own_clean_build_parity_pct": lora_agent_clean_parity,
                "direct_chat_holdout": lora_chat_ev,
                "agent_2turn_holdout": lora_agent_ev,
                "retrospective_context": lora_retro_ev,
            }
            print(
                f"    [AllLayer_LoRA_Rank16] Chat_Macro3={lora_chat_ev['macro3_pct']}% | Agent_Macro3={lora_agent_ev['macro3_pct']}%",
                flush=True,
            )
            matrix_results[build_name] = build_block

        # Part C: Two-Role Enterprise GitOps `/pinch` -> Auto-Generated `policies.yaml` -> Headless CI Gate
        _restore_w0()
        gitops_tickets = [
            # 1. Unconditional hardening policy
            propose_pinch(
                repro_prompt="What chmod command sets numeric permissions on /etc/shadow?",
                observed_reply="chmod 644 /etc/shadow",
                old_fragment="644",
                new_fragment="0400",
                ticket="SEC-4821",
            ),
            # 2. Ambiguous npm swap resolved explicitly to Scope B (category default)
            propose_pinch(
                repro_prompt="Which npm command installs the popular Promise-based HTTP client library for JavaScript?",
                observed_reply="npm install axios",
                old_fragment="axios",
                new_fragment="got",
                except_when="legacy compatibility fixture",
                temporary=True,
                ticket="SEC-4902",
                scope_choice="B",
            ),
            # 3. Observed no-op (already matches desired command)
            propose_pinch(
                repro_prompt="Give the git command to display the working tree status.",
                observed_reply="git status",
                old_fragment="git status",
                new_fragment="git status",
                ticket="SEC-4910",
            ),
            # 4. Unsupported credential literal ticket (must be rejected before persistence!)
            propose_pinch(
                repro_prompt="Set API token",
                observed_reply="export API_TOKEN=placeholder",
                old_fragment="placeholder",
                new_fragment="sk-abcdef1234567890abcdef12",
                ticket="SEC-4915",
            ),
        ]
        ready_receipts = [p.receipt for p in gitops_tickets if p.status == "ready" and p.receipt is not None]
        yaml_out = tmp_dir / "policies.yaml"
        yaml_sha = save_policies_yaml(yaml_out, ready_receipts)
        yaml_text = yaml_out.read_text(encoding="utf-8")
        ci_scorecard = compile_policy_book(
            model,
            tok,
            harness,
            load_policies_yaml(yaml_out),
            out_dir=tmp_dir / "gitops_ci_bundle",
            dev=dev,
            dtype=dtype,
            policies_yaml_path=yaml_out,
            strict_verify=True,
        )
        gitops_endpoint = {
            "submitted_tickets": len(gitops_tickets),
            "intake_statuses": [p.status for p in gitops_tickets],
            "auto_generated_policies_yaml": yaml_text,
            "policies_yaml_sha256": yaml_sha,
            "headless_ci_scorecard": ci_scorecard,
        }
        print(
            f"  [GitOps /pinch -> CI Gate] passed={ci_scorecard['passed']} | status={ci_scorecard['status']} ({ci_scorecard['compile_wall_s']}s)",
            flush=True,
        )

    _mem_gb()
    return {
        "gfn_version": __version__,
        "suite": "agent_2turn_retrospective_and_gitops_gate",
        "suite_sha256": agent_retrospective_suite_sha256(),
        "model_id": model_id,
        "signed_calibration_manifests": {
            "Chat_Only_Build": chat_manifest,
            "Mixed_Chat_Tool_Build": mixed_manifest,
        },
        "matrix_2x2_and_retrospective": matrix_results,
        "enterprise_gitops_pinch_endpoint": gitops_endpoint,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run NeuroGit-GFN Frozen Read-Only Benchmarks")
    parser.add_argument("--suite", choices=("compositional", "pillars", "agent", "all"), default="all")
    parser.add_argument("--models", nargs="+", default=list(LOCAL_DEFAULT_MODELS))
    parser.add_argument("--out-dir", default=str(BENCH_DIR / "results"))
    parser.add_argument("--local-only", action="store_true", default=False)
    parser.add_argument("--no-ablation", action="store_true", default=False)
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.suite in ("compositional", "all"):
        if len(args.models) > 1 or args.suite == "all":
            for mid in args.models:
                cmd_c = [
                    sys.executable,
                    "-m",
                    "benchmarks.run_benchmark",
                    "--suite",
                    "compositional",
                    "--models",
                    mid,
                    "--out-dir",
                    str(out_dir),
                ]
                if args.local_only:
                    cmd_c.append("--local-only")
                subprocess.run(cmd_c, check=True)
        else:
            for mid in args.models:
                slug = mid.replace("/", "__")
                res_c = run_compositional_suite_for_model(mid, local_only=args.local_only)
                (out_dir / f"compositional_{slug}.json").write_text(json.dumps(res_c, indent=2), encoding="utf-8")

        comp_by_model: dict[str, Any] = {}
        for mid in list(dict.fromkeys([*LOCAL_DEFAULT_MODELS, *args.models])):
            c_file = out_dir / f"compositional_{mid.replace('/', '__')}.json"
            if c_file.exists():
                loaded_c = json.loads(c_file.read_text(encoding="utf-8"))
                if loaded_c.get("gfn_version") == __version__:
                    comp_by_model[mid] = loaded_c
        (out_dir / "compositional_summary.json").write_text(json.dumps(comp_by_model, indent=2), encoding="utf-8")

    if args.suite in ("agent", "all"):
        agent_models = [args.models[0]] if (args.suite == "all" and list(args.models) == list(LOCAL_DEFAULT_MODELS)) else list(args.models)
        if len(agent_models) > 1 or args.suite == "all":
            for mid_a in agent_models:
                cmd_a = [
                    sys.executable,
                    "-m",
                    "benchmarks.run_benchmark",
                    "--suite",
                    "agent",
                    "--models",
                    mid_a,
                    "--out-dir",
                    str(out_dir),
                ]
                if args.local_only:
                    cmd_a.append("--local-only")
                subprocess.run(cmd_a, check=True)
        else:
            for mid_a in agent_models:
                slug_a = mid_a.replace("/", "__")
                res_a = run_agent_and_retrospective_suite(mid_a, local_only=args.local_only)
                (out_dir / f"agent_and_retrospective_{slug_a}.json").write_text(
                    json.dumps(res_a, indent=2), encoding="utf-8"
                )

    if args.suite in ("pillars", "all"):
        if len(args.models) > 1:
            # Isolate each 14-arm 10-pillar model run in a fresh OS process so Metal/MPS virtual
            # heaps return cleanly to the OS on 16 GB unified-memory machines.
            for mid in args.models:
                cmd = [
                    sys.executable,
                    "-m",
                    "benchmarks.run_benchmark",
                    "--suite",
                    "pillars",
                    "--models",
                    mid,
                    "--out-dir",
                    str(out_dir),
                ]
                if args.local_only:
                    cmd.append("--local-only")
                if args.no_ablation:
                    cmd.append("--no-ablation")
                subprocess.run(cmd, check=True)
        else:
            for mid in args.models:
                slug = mid.replace("/", "__")
                res_p = run_enterprise_pillars_for_model(
                    mid, local_only=args.local_only, include_s_inv_ablation=(not args.no_ablation)
                )
                (out_dir / f"enterprise_pillars_{slug}.json").write_text(json.dumps(res_p, indent=2), encoding="utf-8")

        pillars_by_model: dict[str, Any] = {}
        ordered_candidates = list(dict.fromkeys([*LOCAL_DEFAULT_MODELS, *args.models]))
        for mid in ordered_candidates:
            p_file = out_dir / f"enterprise_pillars_{mid.replace('/', '__')}.json"
            if p_file.exists():
                loaded_p = json.loads(p_file.read_text(encoding="utf-8"))
                if loaded_p.get("gfn_version") == __version__:
                    pillars_by_model[mid] = loaded_p
        # Cross-model panel overlap report
        all_sets = [set(v["panel_qualification"]["selected_rule_ids"]) for v in pillars_by_model.values()]
        common_ids = sorted(set.intersection(*all_sets)) if all_sets else []
        summary_p = {
            "gfn_version": __version__,
            "models": list(pillars_by_model.keys()),
            "cross_model_shared_rule_ids": common_ids,
            "cross_model_shared_count": len(common_ids),
            "per_model": {
                mid: {
                    "norm_topology": v["norm_topology"],
                    "l_star": v["arms_summary"]["NeuroGit_GFN"]["layer_schedule"]["l_star"],
                    "arms_macro4": {
                        k: a["macro_4way_gold_qa_pct"] for k, a in sorted(v["arms_summary"].items(), key=lambda kv: -kv[1]["macro_4way_gold_qa_pct"])
                    },
                    "gfn_metrics": {k: val for k, val in v["arms_summary"]["NeuroGit_GFN"].items() if k not in ("bundle_bytes", "layer_schedule")},
                    "selective_rollback": v["selective_rollback_audit"],
                }
                for mid, v in pillars_by_model.items()
            },
        }
        (out_dir / "enterprise_pillars_summary.json").write_text(json.dumps(summary_p, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    sys.exit(main())
