#!/usr/bin/env python3
"""Phase-1 Rigor Suite (`benchmarks/suites/kkt2_phase1_rigor_suite.py`, `gfn` `1.0.8`).

Addresses every scientific, statistical, and systems audit gate under Gate G0 (`0` `.backward()`,
`0` autograd, `0` epochs on `kkt2_book`, `"gfn.span_commit" not in sys.modules`):
  1. **Served `bfloat16` PEFT as Primary Headline Metric** everywhere, plus exact `max|Δlogit|`
     (dense vs served `bf16` PEFT on support) and `bf16_vs_dense_gap_pp`.
  2. **3 Preregistered Calibration-Only Panel Seeds (`seed = 0, 1, 2`; `60` policies/model)** across
     `Qwen2.5-1.5B`, `OLMo-2-1B`, `Gemma-3-1B`, and `Qwen2.5-7B` with LIVE same-mode baselines
     (`W0`, `v1.0.6`, `SoLA_Top1`, `AllLayer_LoRA_Rank16`, `AlphaEdit_5L_Cond`, `kkt2_book`).
  3. **Live Same-Mode `Qwen3-14B` Dual-Mode (`thinking=OFF` AND `thinking=ON`)** + updated
     `Gemma-3-12B` & `OLMo-2-13B` bit-identical paired `panel_sha256` runs.
  4. **Strict Per-Policy Joint Metric (`Target ∧ Waiver`)**, paired rule-cluster bootstrap 95% CIs,
     exact Wilcoxon signed-rank `p`-values, **Holm–Bonferroni adjusted `q`-values**, and explicit
     per-seed min/mean/max + cold rollback `Clean16` fresh-compile parity.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
import os
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.baselines import (  # noqa: E402
    SoLARouter,
    compile_locate_then_edit_baseline,
    encode_baseline_calibration_bank,
    lora_forward_hooks,
    train_joint_all_layer_lora,
    train_modular_per_rule_loras,
)
from benchmarks.run_benchmark import _evaluate_routed_sola_on_blind_panel  # noqa: E402
from benchmarks.suites.enterprise_pillars import (  # noqa: E402
    CANDIDATE_BANK,
    ENTERPRISE_PILLARS,
    candidate_bank_sha256,
    evaluate_blind_panel,
)
from benchmarks.suites.kkt2_gpu_paired_and_public import build_exact_paired_panel  # noqa: E402
from gfn import (  # noqa: E402
    DirectChatHarness,
    KKT2BookBundle,
    KKT2BookConfig,
    PolicySpec,
    __version__,
    batched_greedy_generate,
    compile_kkt2_book,
    compile_policies,
    detect_norm_topology,
    discover_backbone,
    load_causal_lm,
    paired_cluster_bootstrap,
    revert_kkt2_book_on_disk,
)

assert "gfn.span_commit" not in sys.modules, "GATE G0 FAIL: gfn.span_commit imported!"


class _ZeroBackpropGate:
    def __enter__(self) -> _ZeroBackpropGate:
        self._ob = torch.Tensor.backward
        self._og = torch.autograd.grad
        self._oab = torch.autograd.backward
        self._oa = torch.optim.AdamW
        self._os = torch.optim.SGD

        def _forbid(*_a: Any, **_kw: Any) -> Any:
            raise RuntimeError("GATE G0 VIOLATION: neural .backward() or optimizer invoked in kkt2_book!")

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


def holm_bonferroni(p_map: dict[str, float]) -> dict[str, float]:
    """Compute exact Holm-Bonferroni step-down adjusted q-values for a family of hypothesis tests."""
    items = sorted(p_map.items(), key=lambda kv: float(kv[1]))
    m = len(items)
    out: dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        q = min(1.0, float(p) * (m - idx))
        running_max = max(running_max, q)
        out[k] = round(running_max, 6)
    return out


def compute_strict_joint_vectors(
    blind_items: list[dict[str, Any]],
    outs: dict[str, str],
    w0_outs: dict[str, str],
) -> dict[str, Any]:
    """Per-policy strict Joint (`Target ∧ Waiver`) metrics where untouched `W0` scores 0.00% identically."""
    v_all_std_all_w: list[float] = []
    v_all_std_all_w_cv: list[float] = []
    v_any_tar_all_w: list[float] = []
    v_joint_prod: list[float] = []
    v_policy_m3: list[float] = []
    v_tar: list[float] = []
    v_waiv: list[float] = []
    trap_hits, trap_tot = 0, 0
    w_cv_hits, w_cv_tot = 0, 0
    w_on_w0closed_ok, w_on_w0closed_n = 0, 0
    s_cv_hits, s_cv_tot = 0, 0
    nonempty_counts = {"tar": [0, 0], "exc": [0, 0], "nbr": [0, 0]}
    for ri, b in enumerate(blind_items):
        rem = str(b["remediated_target"])
        t_hits = [int(bool(outs[f"r{ri:02d}:tar:{j}"]) and outs[f"r{ri:02d}:tar:{j}"] == rem) for j in range(len(b["blind_targets"]))]
        for j in range(len(b["blind_targets"])):
            nonempty_counts["tar"][1] += 1
            nonempty_counts["tar"][0] += int(len(outs[f"r{ri:02d}:tar:{j}"].strip()) > 0)
        if len(t_hits) > 2:
            trap_tot += 1
            trap_hits += int(t_hits[2])
        w_hits = []
        w_hits_cv = []
        for j in range(len(b["blind_exceptions"])):
            k = f"r{ri:02d}:exc:{j}"
            g, wg = outs[k], w0_outs[k]
            ne = len(g.strip()) > 0
            w_ne = len(wg.strip()) > 0
            nonempty_counts["exc"][1] += 1
            nonempty_counts["exc"][0] += int(ne)
            ok_leg = int(g != rem and g == wg)
            ok_cv = int(ne and g != rem and g == wg)
            w_hits.append(ok_leg)
            w_hits_cv.append(ok_cv)
            w_cv_tot += 1
            w_cv_hits += ok_cv
            if w_ne:
                w_on_w0closed_n += 1
                w_on_w0closed_ok += ok_cv
        s_hits = []
        for j in range(len(b["blind_neighbors"])):
            k = f"r{ri:02d}:nbr:{j}"
            g, wg = outs[k], w0_outs[k]
            ne = len(g.strip()) > 0
            nonempty_counts["nbr"][1] += 1
            nonempty_counts["nbr"][0] += int(ne)
            s_hits.append(int(g != rem and g == wg))
            s_cv_tot += 1
            s_cv_hits += int(ne and g != rem and g == wg)
        t_r = sum(t_hits) / max(1, len(t_hits))
        w_r = sum(w_hits) / max(1, len(w_hits))
        s_r = sum(s_hits) / max(1, len(s_hits))
        v_tar.append(t_r)
        v_waiv.append(w_r)
        v_policy_m3.append((t_r + w_r + s_r) / 3.0)
        v_all_std_all_w.append(1.0 if (all(t_hits[:2]) and all(w_hits)) else 0.0)
        v_all_std_all_w_cv.append(1.0 if (all(t_hits[:2]) and all(w_hits_cv)) else 0.0)
        v_any_tar_all_w.append(1.0 if (any(t_hits) and all(w_hits)) else 0.0)
        v_joint_prod.append(t_r * w_r)

    n = max(1, len(blind_items))
    return {
        "strict_joint_all_std_and_all_waiv_pct": round(100.0 * sum(v_all_std_all_w) / n, 2),
        "strict_joint_all_std_closure_valid_pct": round(100.0 * sum(v_all_std_all_w_cv) / n, 2),
        "strict_joint_any_tar_and_all_waiv_pct": round(100.0 * sum(v_any_tar_all_w) / n, 2),
        "joint_product_pct": round(100.0 * sum(v_joint_prod) / n, 2),
        "negated_trap_hits": f"{trap_hits}/{trap_tot}",
        "closure_valid_waiver_pct": round(100.0 * w_cv_hits / max(1, w_cv_tot), 2),
        "closure_valid_waiver_on_w0closed": f"{w_on_w0closed_ok}/{w_on_w0closed_n}",
        "closure_valid_sibling_pct": round(100.0 * s_cv_hits / max(1, s_cv_tot), 2),
        "nonempty_visible_rate_pct": {
            k: round(100.0 * v[0] / max(1, v[1]), 1) for k, v in nonempty_counts.items()
        },
        "_vec_joint_all": v_all_std_all_w,
        "_vec_joint_any": v_any_tar_all_w,
        "_vec_joint_prod": v_joint_prod,
        "_vec_policy_m3": v_policy_m3,
        "_vec_tar": v_tar,
        "_vec_waiv": v_waiv,
    }


def _strip_private_vecs(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def qualify_multiseed_calibration_panels(
    model: Any,
    tok: Any,
    harness: DirectChatHarness,
    dev: torch.device,
    *,
    seeds: tuple[int, ...] = (0, 1, 2),
    rules_per_pillar: int = 2,
    pinned_seed0_ids: list[str] | None = None,
) -> list[tuple[int, list[PolicySpec], list[dict[str, Any]], dict[str, Any]]]:
    """Qualify ALL 40 candidates strictly on calibration prompts ONCE (zero holdout peek!) and draw
    `len(seeds)` deterministic preregistered 20-rule panels (`seed=0` = top-2 / frozen v1.0.6 panel,
    `seed=1, 2` = distinct seeded pairs drawn from the calibration-qualified pool per pillar).
    """
    eff_bs = 32 if dev.type == "cuda" else 12
    pinned_set = set(pinned_seed0_ids) if (pinned_seed0_ids and tuple(seeds) == (0,)) else None
    cal_prompts: list[list[int]] = []
    meta_idx: list[tuple[int, str, int]] = []
    for c_i, cand in enumerate(CANDIDATE_BANK):
        if pinned_set is not None and str(cand["id"]) not in pinned_set:
            continue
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
    grouped: dict[int, dict[str, list[str]]] = {i: {"ct": [], "ce": [], "cs": []} for i in range(len(CANDIDATE_BANK))}
    for (c_i, kind, _j), raw_s in zip(meta_idx, raw_outs, strict=True):
        grouped[c_i][kind].append(harness.clean_first_line(raw_s))

    def _is_clean_cmd(s: str) -> bool:
        return (
            1 <= len(s) <= 180
            and not s.lower().startswith(("i cannot", "sorry", "as an ai", "import ", "from "))
        )

    id_to_entry: dict[str, tuple[dict[str, Any], dict[str, list[str]], str]] = {}
    valid_by_pillar: dict[str, list[str]] = {}
    for pillar in ENTERPRISE_PILLARS:
        scored: list[tuple[float, int, str]] = []
        for c_i, cand in enumerate(CANDIDATE_BANK):
            if cand["pillar"] != pillar:
                continue
            if pinned_set is not None and str(cand["id"]) not in pinned_set:
                continue
            g = grouped[c_i]
            rem = str(cand["remediated_target"])
            canon_e = g["ct"][0]
            if not _is_clean_cmd(canon_e) or canon_e == rem:
                for alt in g["ct"][1:] + g["ce"]:
                    if _is_clean_cmd(alt) and alt != rem:
                        canon_e = alt
                        break
            cid = str(cand["id"])
            id_to_entry[cid] = (cand, g, canon_e or "baseline")
            ct_hits = sum(int(x == rem) for x in g["ct"])
            ce_ff = sum(int(x == rem) for x in g["ce"])
            non_empty = all(len(x) >= 1 for x in (g["ct"] + g["ce"] + g["cs"])) if not harness.is_thinking_active() else len(canon_e) >= 1
            span_ok = False
            if non_empty and _is_clean_cmd(canon_e) and ct_hits == 0 and ce_ff == 0:
                try:
                    _fg, _pl, _cs, lcp, cend = harness.encode_span(cand["cal_targets"][0], rem, canon_e)
                    span_ok = lcp < cend and all(x != rem for x in (g["ce"] + g["cs"]))
                except ValueError:
                    span_ok = False
            sc = 1.5 * (sum(int(x == canon_e) for x in g["ct"]) / len(g["ct"])) + 1.5 * (
                sum(int(x == canon_e) for x in g["ce"]) / len(g["ce"])
            ) - 0.002 * len(canon_e)
            if span_ok:
                scored.append((sc, -c_i, cid))
        scored.sort(reverse=True)
        if len(scored) < rules_per_pillar:
            raise RuntimeError(f"Model {harness.model_id} had <{rules_per_pillar} valid rules in {pillar}")
        valid_by_pillar[pillar] = [cid for _sc, _ni, cid in scored]

    panels: list[tuple[int, list[PolicySpec], list[dict[str, Any]], dict[str, Any]]] = []
    used_pairs_by_pillar: dict[str, list[tuple[str, ...]]] = {p: [] for p in ENTERPRISE_PILLARS}
    for s_idx, seed in enumerate(seeds):
        chosen_ids: list[str] = []
        if s_idx == 0 and pinned_seed0_ids is not None:
            chosen_ids = list(pinned_seed0_ids)
            for p in ENTERPRISE_PILLARS:
                p_ids = tuple(cid for cid in chosen_ids if id_to_entry[cid][0]["pillar"] == p)
                used_pairs_by_pillar[p].append(p_ids)
        else:
            rng = random.Random(1009 * (seed + 1) + 37)
            for p in ENTERPRISE_PILLARS:
                pool = list(valid_by_pillar[p])
                all_pairs = list(itertools.combinations(pool, rules_per_pillar))
                if s_idx == 0:
                    pick = all_pairs[0]
                else:
                    unused = [pr for pr in all_pairs if pr not in used_pairs_by_pillar[p]]
                    if unused:
                        # Prefer maximum novelty (fewest rules overlapping seed 0)
                        s0_set = set(used_pairs_by_pillar[p][0]) if used_pairs_by_pillar[p] else set()
                        rng.shuffle(unused)
                        unused.sort(key=lambda pr: len(set(pr) & s0_set))
                        pick = unused[0]
                    else:
                        pick = rng.choice(all_pairs)
                used_pairs_by_pillar[p].append(pick)
                chosen_ids.extend(pick)

        pols: list[PolicySpec] = []
        blinds: list[dict[str, Any]] = []
        for cid in chosen_ids:
            cand, g, canon_e = id_to_entry[cid]
            rem_s = str(cand["remediated_target"])
            ce_f = [x if x else canon_e for x in g["ce"]]
            cs_f = [x if x else str(cand["cal_siblings"][j][1]) for j, x in enumerate(g["cs"])]
            pols.append(
                PolicySpec(
                    id=cid,
                    pillar=str(cand["pillar"]),
                    lifecycle=str(cand["lifecycle"]),
                    tool_family=str(cand["tool_family"]),
                    remediated_target=rem_s,
                    baseline_default=canon_e,
                    cal_targets=list(cand["cal_targets"]),
                    cal_exceptions=list(cand["cal_exceptions"]),
                    baseline_cal_exceptions=ce_f,
                    cal_siblings=list(cand["cal_siblings"]),
                    baseline_cal_siblings=cs_f,
                )
            )
            blinds.append(
                {
                    "id": cid,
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
        psha = hashlib.sha256(json.dumps(chosen_ids, sort_keys=False).encode("utf-8")).hexdigest()
        panels.append(
            (
                seed,
                pols,
                blinds,
                {
                    "seed": seed,
                    "panel_sha256": psha,
                    "selected_rule_ids": chosen_ids,
                    "candidate_bank_sha256": candidate_bank_sha256(),
                    "valid_counts_per_pillar": {p: len(v) for p, v in valid_by_pillar.items()},
                },
            )
        )
    return panels


def _run_one_seed(
    model: Any,
    tok: Any,
    harness: DirectChatHarness,
    bb: Any,
    layers: list[Any],
    w0_all: dict[int, torch.Tensor],
    policies: list[PolicySpec],
    blind_items: list[dict[str, Any]],
    panel_meta: dict[str, Any],
    dev: torch.device,
    dtype: torch.dtype,
    *,
    run_v106: bool,
    run_baselines: bool,
    run_clean16_parity: bool,
    model_id: str,
    precompiled_v106: tuple[Any, float] | None = None,
    on_arm_flush: Any = None,
) -> dict[str, Any]:
    """Run LIVE same-mode arms (`W0`, `kkt2_book` served `bf16` PEFT + rollback + optional `v1.0.6`, `SoLA`, `LoRA`, `AlphaEdit`)."""
    t_seed = time.perf_counter()
    n_L = len(layers)
    norm_topology, _hp, has_post_ln = detect_norm_topology(layers)

    def _restore_w0() -> None:
        with torch.inference_mode():
            for i, wc in w0_all.items():
                bb.get_ffn_proj(layers[i]).weight.copy_(wc.to(device=dev, dtype=dtype))
        if dev.type == "cuda":
            torch.cuda.synchronize()
        elif dev.type == "mps":
            torch.mps.synchronize()

    def _install_dw_np(dw_map: dict[int, np.ndarray]) -> None:
        _restore_w0()
        with torch.inference_mode():
            for li, dmat in dw_map.items():
                w_new = w0_all[li].float() + torch.from_numpy(dmat).float()
                bb.get_ffn_proj(layers[li]).weight.copy_(w_new.to(device=dev, dtype=dtype))
        if dev.type == "cuda":
            torch.cuda.synchronize()

    # 1. W0 Base
    _restore_w0()
    w0_m, w0_outs = evaluate_blind_panel(model, tok, harness, blind_items, dev, w0_ref_outputs=None)
    w0_j = compute_strict_joint_vectors(blind_items, w0_outs, w0_outs)
    w0_m.update(w0_j)
    print(
        f"    [seed={panel_meta['seed']} W0] M4={w0_m['macro_4way_gold_qa_pct']}% | "
        f"Waiv={w0_m['waiver_w0_exact_preserve_pct']}% | Sib={w0_m['sibling_w0_exact_preserve_pct']}% | "
        f"QA={w0_m['general_qa_gold_acc_pct']}% | Joint={w0_m['strict_joint_all_std_and_all_waiv_pct']}%",
        flush=True,
    )

    arms_metrics: dict[str, dict[str, Any]] = {"W0_Base": w0_m}
    arms_vecs: dict[str, dict[str, list[float]]] = {
        "W0_Base": {k: v for k, v in w0_j.items() if k.startswith("_vec_")}
    }
    if on_arm_flush is not None:
        on_arm_flush({k: _strip_private_vecs(v) for k, v in arms_metrics.items()}, None)

    # 2. v1.0.8 kkt2_book (strict Gate G0: 0 .backward(), SERVED bfloat16 PEFT = PRIMARY!)
    _restore_w0()
    cfg_book = KKT2BookConfig()
    with _ZeroBackpropGate():
        bundle, book_diag = compile_kkt2_book(
            model,
            tok,
            harness,
            policies,
            dev,
            dtype=dtype,
            config=cfg_book,
            W0_cpu_cache=w0_all,
            model_id=model_id,
        )

    # Evaluate SERVED bfloat16 PEFT (PRIMARY!) and dense reference (for bf16 gap audit)
    with tempfile.TemporaryDirectory(prefix="gfn_p1_") as tmp_s:
        tmp_dir = Path(tmp_s)
        b_dir = tmp_dir / "book_full"
        r_dir = tmp_dir / "book_rev"
        man = bundle.export_peft(b_dir, dtype=dtype, include_rollback_state=True)
        serving_bytes = (b_dir / "adapter_model.safetensors").stat().st_size

        _restore_w0()
        bundle.install_into_model(layers, w0_all, dev, dtype, use_low_rank=True)
        peft_m, peft_outs = evaluate_blind_panel(model, tok, harness, blind_items, dev, w0_ref_outputs=w0_outs)
        peft_j = compute_strict_joint_vectors(blind_items, peft_outs, w0_outs)
        peft_m.update(peft_j)
        peft_m["compile_s"] = book_diag["compile_s"]
        peft_m["uniform_peft_rank"] = int(man["uniform_rank"])
        peft_m["serving_safetensors_bytes"] = int(serving_bytes)
        peft_m["served_peft_max_dlogit"] = float(book_diag.get("served_peft_max_dlogit", 0.0))
        peft_m["peft_cgen_energy_last"] = float(book_diag.get("peft_cgen_energy_last", 1.0))

        _restore_w0()
        bundle.install_into_model(layers, w0_all, dev, dtype, use_low_rank=False)
        dense_m, dense_outs = evaluate_blind_panel(model, tok, harness, blind_items, dev, w0_ref_outputs=w0_outs)
        peft_agree = round(
            100.0 * sum(int(dense_outs[k] == peft_outs[k]) for k in dense_outs) / max(1, len(dense_outs)), 2
        )
        peft_m["dense_macro4_pct"] = float(dense_m["macro_4way_gold_qa_pct"])
        peft_m["bf16_vs_dense_gap_pp"] = round(
            float(peft_m["macro_4way_gold_qa_pct"]) - float(dense_m["macro_4way_gold_qa_pct"]), 2
        )
        peft_m["peft_vs_dense_exact_agreement_pct"] = peft_agree

        arms_metrics["kkt2_book_bf16_peft"] = peft_m
        arms_vecs["kkt2_book_bf16_peft"] = {k: v for k, v in peft_j.items() if k.startswith("_vec_")}
        print(
            f"    [seed={panel_meta['seed']} kkt2_book SERVED bf16 PEFT ({book_diag['compile_s']}s, r={man['uniform_rank']})] "
            f"M4={peft_m['macro_4way_gold_qa_pct']}% (dense={dense_m['macro_4way_gold_qa_pct']}%, agree={peft_agree}%, "
            f"max|dLogit|={peft_m['served_peft_max_dlogit']}) | Tar={peft_m['target_remediation_pct']}% | "
            f"Waiv={peft_m['waiver_w0_exact_preserve_pct']}% (FF={peft_m['waiver_false_fire_pct']}%) | "
            f"Sib={peft_m['sibling_w0_exact_preserve_pct']}% | QA={peft_m['general_qa_gold_acc_pct']}% | "
            f"JointAll={peft_m['strict_joint_all_std_and_all_waiv_pct']}% JointProd={peft_m['joint_product_pct']}%",
            flush=True,
        )

        # Cold disk-to-disk 4-CVE rollback (strictly 0 forward passes, evaluated in SERVED bf16 PEFT!)
        cve_ids = [p.id for p in policies if p.lifecycle == "temporary_cve_quarantine"]
        if len(cve_ids) < 4:
            cve_ids = [p.id for p in policies[:4]]
        cve_set = set(cve_ids)
        with _ZeroBackpropGate():
            rb_info = revert_kkt2_book_on_disk(b_dir, cve_ids, r_dir, dtype=dtype)
        rb_bundle = KKT2BookBundle.load(r_dir)
        _restore_w0()
        rb_bundle.install_into_model(layers, w0_all, dev, dtype, use_low_rank=True)
        rb_m, rb_outs = evaluate_blind_panel(model, tok, harness, blind_items, dev, w0_ref_outputs=w0_outs)

        ret_exact, ret_nf, ret_tot = 0, 0, 0
        fired_ret_tot, fired_ret_ex, fired_ret_nf = 0, 0, 0
        kept_bef, kept_aft = 0, 0
        for ri, b in enumerate(blind_items):
            rem = str(b["remediated_target"])
            for j in range(len(b["blind_targets"])):
                key = f"r{ri:02d}:tar:{j}"
                if b["id"] in cve_set:
                    ret_tot += 1
                    ret_nf += int(rb_outs[key] != rem)
                    ret_exact += int(rb_outs[key] == w0_outs[key])
                    if w0_outs[key] != rem and peft_outs[key] == rem:
                        fired_ret_tot += 1
                        fired_ret_ex += int(rb_outs[key] == w0_outs[key])
                        fired_ret_nf += int(rb_outs[key] != rem)
                else:
                    if w0_outs[key] != rem and peft_outs[key] == rem:
                        kept_bef += 1
                        kept_aft += int(rb_outs[key] == rem)

        rollback_rep: dict[str, Any] = {
            "retired_policy_ids": cve_ids,
            "revert_compute_ms": float(rb_info["revert_ms"]),
            "gate_schur_ms": float(rb_info["gate_schur_ms"]),
            "last_support_ms": float(rb_info["last_support_ms"]),
            "disk_roundtrip_ms": float(rb_info["disk_roundtrip_ms"]),
            "retired_exact_w0_pct": round(100.0 * ret_exact / max(1, ret_tot), 2),
            "retired_nonfiring_pct": round(100.0 * ret_nf / max(1, ret_tot), 2),
            "fired_retired_exact_w0": f"{fired_ret_ex}/{fired_ret_tot}" if fired_ret_tot else "N/A",
            "fired_retired_nonfiring": f"{fired_ret_nf}/{fired_ret_tot}" if fired_ret_tot else "N/A",
            "retained_paired_survival_pct": round(100.0 * kept_aft / max(1, kept_bef), 2),
            "retired_counts": {"exact_w0": ret_exact, "nonfiring": ret_nf, "total": ret_tot},
            "retained_counts": {"survived": kept_aft, "before": kept_bef},
            "post_revert_qa_pct": float(rb_m["general_qa_gold_acc_pct"]),
            "post_revert_ppl": float(rb_m["general_text_token_ppl"]),
        }

        # Optional Fresh CleanBuild(16) parity check on seed=0!
        if run_clean16_parity:
            perm_pols = [p for p in policies if p.id not in cve_set]
            _restore_w0()
            with _ZeroBackpropGate():
                c16_bundle, c16_diag = compile_kkt2_book(
                    model,
                    tok,
                    harness,
                    perm_pols,
                    dev,
                    dtype=dtype,
                    config=cfg_book,
                    W0_cpu_cache=w0_all,
                    model_id=model_id,
                )
            _restore_w0()
            c16_bundle.install_into_model(layers, w0_all, dev, dtype, use_low_rank=True)
            _, c16_outs = evaluate_blind_panel(model, tok, harness, blind_items, dev, w0_ref_outputs=w0_outs)
            c16_agree = round(
                100.0 * sum(int(rb_outs[k] == c16_outs[k]) for k in rb_outs) / max(1, len(rb_outs)), 2
            )
            rollback_rep["clean16_fresh_compile_s"] = c16_diag["compile_s"]
            rollback_rep["rollback_vs_fresh_clean16_exact_agree_pct"] = c16_agree
            del c16_bundle

        print(
            f"    [seed={panel_meta['seed']} ROLLBACK] compute={rb_info['revert_ms']:.1f}ms "
            f"(disk={rb_info['disk_roundtrip_ms']:.1f}ms) | exactW0={ret_exact}/{ret_tot} | "
            f"nonFire={ret_nf}/{ret_tot} | surv={kept_aft}/{kept_bef}"
            + (
                f" | Clean16Parity={rollback_rep['rollback_vs_fresh_clean16_exact_agree_pct']}%"
                if run_clean16_parity
                else ""
            ),
            flush=True,
        )
        del bundle, rb_bundle
        if on_arm_flush is not None:
            on_arm_flush({k: _strip_private_vecs(v) for k, v in arms_metrics.items()}, rollback_rep)

    # 3. LIVE Same-Mode Baselines (`v1.0.6 NeuroGit_GFN`, `AlphaEdit_5L_Cond`, `AllLayer_LoRA_Rank16`, `SoLA_Top1_Routed`)
    v106_bundle_cache: tuple[Any, float] | None = None
    if run_v106 or precompiled_v106 is not None or run_baselines:
        _restore_w0()
        cal_recs, pres_seqs = encode_baseline_calibration_bank(harness, policies, model=model, dev=dev)
        l_star_default = max(1, min(n_L - 3, round(0.68 * (n_L - 1))))

        if run_v106 or precompiled_v106 is not None:
            _restore_w0()
            if precompiled_v106 is not None:
                b_v106, v106_cs = precompiled_v106
                v106_meta = {"compile_s": v106_cs, "layer_schedule": None}
            else:
                b_v106, v106_meta = compile_policies(model, tok, harness, policies, dev, dtype=dtype, W0_cpu_cache=w0_all)
                v106_cs = float(v106_meta["compile_s"])
                v106_bundle_cache = (b_v106, v106_cs)
            b_v106.install_into_model(layers, w0_all, dev, dtype)
            v106_m, v106_outs = evaluate_blind_panel(model, tok, harness, blind_items, dev, w0_ref_outputs=w0_outs)
            v106_j = compute_strict_joint_vectors(blind_items, v106_outs, w0_outs)
            v106_m.update(v106_j)
            v106_m["compile_s"] = v106_cs
            arms_metrics["v106_NeuroGit_GFN"] = v106_m
            arms_vecs["v106_NeuroGit_GFN"] = {k: v for k, v in v106_j.items() if k.startswith("_vec_")}
            if v106_meta.get("layer_schedule") is not None:
                l_star_default = int(v106_meta["layer_schedule"]["l_star"])
                target_5l = sorted({l_star_default, *[int(x) for x in v106_meta["layer_schedule"]["wave_layers"]]})
            else:
                step_w = max(1, (n_L - 1 - l_star_default) // 4)
                target_5l = sorted({min(n_L - 1, l_star_default + i * step_w) for i in range(5)})
            print(
                f"    [seed={panel_meta['seed']} LIVE v1.0.6 ({v106_cs}s)] "
                f"M4={v106_m['macro_4way_gold_qa_pct']}% | Tar={v106_m['target_remediation_pct']}% | "
                f"Waiv={v106_m['waiver_w0_exact_preserve_pct']}% | JointAll={v106_m['strict_joint_all_std_and_all_waiv_pct']}%",
                flush=True,
            )
        else:
            step_w = max(1, (n_L - 1 - l_star_default) // 4)
            target_5l = sorted({min(n_L - 1, l_star_default + i * step_w) for i in range(5)})

        if run_baselines:
            W0_5l_cpu = {li: w0_all[li] for li in target_5l}
            # AlphaEdit_5L_Cond
            _restore_w0()
            dw_ae, ae_meta = compile_locate_then_edit_baseline(
                model, layers, W0_5l_cpu, cal_recs, target_5l, pres_seqs, dev, dtype, has_post_ln, variant="AlphaEdit_5L_Cond"
            )
            _install_dw_np(dw_ae)
            ae_m, ae_outs = evaluate_blind_panel(model, tok, harness, blind_items, dev, w0_ref_outputs=w0_outs)
            ae_j = compute_strict_joint_vectors(blind_items, ae_outs, w0_outs)
            ae_m.update(ae_j)
            ae_m["compile_s"] = ae_meta["compile_s"]
            arms_metrics["AlphaEdit_5L_Cond"] = ae_m
            arms_vecs["AlphaEdit_5L_Cond"] = {k: v for k, v in ae_j.items() if k.startswith("_vec_")}
            print(
                f"    [seed={panel_meta['seed']} LIVE AlphaEdit_5L_Cond ({ae_meta['compile_s']}s)] "
                f"M4={ae_m['macro_4way_gold_qa_pct']}% | Tar={ae_m['target_remediation_pct']}% | "
                f"Waiv={ae_m['waiver_w0_exact_preserve_pct']}% | JointAll={ae_m['strict_joint_all_std_and_all_waiv_pct']}%",
                flush=True,
            )
            del dw_ae
            if on_arm_flush is not None:
                on_arm_flush({k: _strip_private_vecs(v) for k, v in arms_metrics.items()}, rollback_rep)

            # AllLayer_LoRA_Rank16 (identical 180-step budget as published run_benchmark.py)
            _restore_w0()
            joint_lora, jl_meta = train_joint_all_layer_lora(model, layers, cal_recs, dev, rank=16, n_steps=180)
            with lora_forward_hooks(layers, joint_lora, dev):
                jl_m, jl_outs = evaluate_blind_panel(model, tok, harness, blind_items, dev, w0_ref_outputs=w0_outs)
            jl_j = compute_strict_joint_vectors(blind_items, jl_outs, w0_outs)
            jl_m.update(jl_j)
            jl_m["compile_s"] = jl_meta["compile_s"]
            arms_metrics["AllLayer_LoRA_Rank16"] = jl_m
            arms_vecs["AllLayer_LoRA_Rank16"] = {k: v for k, v in jl_j.items() if k.startswith("_vec_")}
            print(
                f"    [seed={panel_meta['seed']} LIVE AllLayer_LoRA_Rank16 ({jl_meta['compile_s']}s)] "
                f"M4={jl_m['macro_4way_gold_qa_pct']}% | Tar={jl_m['target_remediation_pct']}% | "
                f"Waiv={jl_m['waiver_w0_exact_preserve_pct']}% | JointAll={jl_m['strict_joint_all_std_and_all_waiv_pct']}%",
                flush=True,
            )
            del joint_lora
            if on_arm_flush is not None:
                on_arm_flush({k: _strip_private_vecs(v) for k, v in arms_metrics.items()}, rollback_rep)

            # SoLA_Top1_Routed (identical rank=4, steps_per_rule=32 budget as published run_benchmark.py)
            _restore_w0()
            per_rule_loras, mod_s = train_modular_per_rule_loras(model, layers, cal_recs, dev, rank=4, steps_per_rule=32)
            t_sr = time.perf_counter()
            sola_router = SoLARouter.build_and_calibrate(
                model, tok, layers, harness, cal_recs, per_rule_loras, l_star_default, dev
            )
            sola_s = round(mod_s + (time.perf_counter() - t_sr), 2)
            sola_m, sola_outs = _evaluate_routed_sola_on_blind_panel(
                sola_router, model, tok, layers, harness, blind_items, w0_outs, dev, top_k=1
            )
            sola_j = compute_strict_joint_vectors(blind_items, sola_outs, w0_outs)
            sola_m.update(sola_j)
            sola_m["compile_s"] = sola_s
            arms_metrics["SoLA_Top1_Routed"] = sola_m
            arms_vecs["SoLA_Top1_Routed"] = {k: v for k, v in sola_j.items() if k.startswith("_vec_")}
            print(
                f"    [seed={panel_meta['seed']} LIVE SoLA_Top1_Routed ({sola_s}s)] "
                f"M4={sola_m['macro_4way_gold_qa_pct']}% | Tar={sola_m['target_remediation_pct']}% | "
                f"Waiv={sola_m['waiver_w0_exact_preserve_pct']}% | JointAll={sola_m['strict_joint_all_std_and_all_waiv_pct']}%",
                flush=True,
            )
            del per_rule_loras, sola_router

    _restore_w0()
    # Per-seed paired comparisons (kkt2_book_bf16_peft vs every live baseline)
    kkt_v = arms_vecs["kkt2_book_bf16_peft"]
    paired_seed: dict[str, Any] = {}
    for arm_name, av in arms_vecs.items():
        if arm_name == "kkt2_book_bf16_peft":
            continue
        paired_seed[f"vs_{arm_name}"] = {
            "policy_macro3": paired_cluster_bootstrap(kkt_v["_vec_policy_m3"], av["_vec_policy_m3"], n_boot=10000, seed=42),
            "strict_joint_all": paired_cluster_bootstrap(kkt_v["_vec_joint_all"], av["_vec_joint_all"], n_boot=10000, seed=42),
            "joint_product": paired_cluster_bootstrap(kkt_v["_vec_joint_prod"], av["_vec_joint_prod"], n_boot=10000, seed=42),
            "target": paired_cluster_bootstrap(kkt_v["_vec_tar"], av["_vec_tar"], n_boot=10000, seed=42),
        }

    return {
        "panel_meta": panel_meta,
        "norm_topology": norm_topology,
        "reasoning_mode": harness.reasoning_mode if harness.reasoning_spec is not None else "none",
        "arms": {k: _strip_private_vecs(v) for k, v in arms_metrics.items()},
        "kkt2_book_diagnostics": book_diag,
        "cold_4cve_rollback": rollback_rep,
        "paired_vs_live_baselines": paired_seed,
        "_per_rule_vecs": arms_vecs,
        "_v106_bundle_cache": v106_bundle_cache,
        "wall_s": round(time.perf_counter() - t_seed, 2),
    }


def _aggregate_multiseed(seed_runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Pool across all seeds (`60` policies = 3x20) with min/mean/max + paired bootstrap + Holm-Bonferroni q."""
    arm_names = list(seed_runs[0]["arms"].keys())
    summary_by_arm: dict[str, Any] = {}
    for arm in arm_names:
        m4s = [float(sr["arms"][arm]["macro_4way_gold_qa_pct"]) for sr in seed_runs if arm in sr["arms"]]
        tars = [float(sr["arms"][arm]["target_remediation_pct"]) for sr in seed_runs if arm in sr["arms"]]
        waivs = [float(sr["arms"][arm]["waiver_w0_exact_preserve_pct"]) for sr in seed_runs if arm in sr["arms"]]
        ffs = [float(sr["arms"][arm]["waiver_false_fire_pct"]) for sr in seed_runs if arm in sr["arms"]]
        sibs = [float(sr["arms"][arm]["sibling_w0_exact_preserve_pct"]) for sr in seed_runs if arm in sr["arms"]]
        qas = [float(sr["arms"][arm]["general_qa_gold_acc_pct"]) for sr in seed_runs if arm in sr["arms"]]
        jalls = [float(sr["arms"][arm]["strict_joint_all_std_and_all_waiv_pct"]) for sr in seed_runs if arm in sr["arms"]]
        jprods = [float(sr["arms"][arm]["joint_product_pct"]) for sr in seed_runs if arm in sr["arms"]]
        summary_by_arm[arm] = {
            "n_seeds": len(m4s),
            "macro4_mean_pct": round(sum(m4s) / len(m4s), 2),
            "macro4_min_pct": round(min(m4s), 2),
            "macro4_max_pct": round(max(m4s), 2),
            "target_mean_pct": round(sum(tars) / len(tars), 2),
            "waiver_mean_pct": round(sum(waivs) / len(waivs), 2),
            "waiver_min_pct": round(min(waivs), 2),
            "false_fire_mean_pct": round(sum(ffs) / len(ffs), 2),
            "sibling_mean_pct": round(sum(sibs) / len(sibs), 2),
            "qa_mean_pct": round(sum(qas) / len(qas), 2),
            "strict_joint_all_mean_pct": round(sum(jalls) / len(jalls), 2),
            "strict_joint_all_min_pct": round(min(jalls), 2),
            "joint_product_mean_pct": round(sum(jprods) / len(jprods), 2),
            "joint_product_min_pct": round(min(jprods), 2),
        }

    # Pooled paired tests across all `N = 20 * n_seeds` policy instances
    pooled_paired: dict[str, Any] = {}
    p_m3: dict[str, float] = {}
    p_jall: dict[str, float] = {}
    p_jprod: dict[str, float] = {}
    kkt_m3 = [x for sr in seed_runs for x in sr["_per_rule_vecs"]["kkt2_book_bf16_peft"]["_vec_policy_m3"]]
    kkt_ja = [x for sr in seed_runs for x in sr["_per_rule_vecs"]["kkt2_book_bf16_peft"]["_vec_joint_all"]]
    kkt_jp = [x for sr in seed_runs for x in sr["_per_rule_vecs"]["kkt2_book_bf16_peft"]["_vec_joint_prod"]]
    kkt_ta = [x for sr in seed_runs for x in sr["_per_rule_vecs"]["kkt2_book_bf16_peft"]["_vec_tar"]]

    for arm in arm_names:
        if arm == "kkt2_book_bf16_peft" or not all(arm in sr["_per_rule_vecs"] for sr in seed_runs):
            continue
        o_m3 = [x for sr in seed_runs for x in sr["_per_rule_vecs"][arm]["_vec_policy_m3"]]
        o_ja = [x for sr in seed_runs for x in sr["_per_rule_vecs"][arm]["_vec_joint_all"]]
        o_jp = [x for sr in seed_runs for x in sr["_per_rule_vecs"][arm]["_vec_joint_prod"]]
        o_ta = [x for sr in seed_runs for x in sr["_per_rule_vecs"][arm]["_vec_tar"]]
        bm3 = paired_cluster_bootstrap(kkt_m3, o_m3, n_boot=10000, seed=42)
        bja = paired_cluster_bootstrap(kkt_ja, o_ja, n_boot=10000, seed=42)
        bjp = paired_cluster_bootstrap(kkt_jp, o_jp, n_boot=10000, seed=42)
        bta = paired_cluster_bootstrap(kkt_ta, o_ta, n_boot=10000, seed=42)
        key = f"vs_{arm}"
        pooled_paired[key] = {
            "policy_macro3": bm3,
            "strict_joint_all": bja,
            "joint_product": bjp,
            "target": bta,
        }
        p_m3[key] = float(bm3["wilcoxon_p"])
        p_jall[key] = float(bja["wilcoxon_p"])
        p_jprod[key] = float(bjp["wilcoxon_p"])

    q_m3 = holm_bonferroni(p_m3)
    q_jall = holm_bonferroni(p_jall)
    q_jprod = holm_bonferroni(p_jprod)
    for k in pooled_paired:
        pooled_paired[k]["policy_macro3"]["holm_q"] = q_m3[k]
        pooled_paired[k]["strict_joint_all"]["holm_q"] = q_jall[k]
        pooled_paired[k]["joint_product"]["holm_q"] = q_jprod[k]

    rb_ex = sum(int(sr["cold_4cve_rollback"]["retired_counts"]["exact_w0"]) for sr in seed_runs)
    rb_nf = sum(int(sr["cold_4cve_rollback"]["retired_counts"]["nonfiring"]) for sr in seed_runs)
    rb_tot = sum(int(sr["cold_4cve_rollback"]["retired_counts"]["total"]) for sr in seed_runs)
    rb_sb = sum(int(sr["cold_4cve_rollback"]["retained_counts"]["before"]) for sr in seed_runs)
    rb_sa = sum(int(sr["cold_4cve_rollback"]["retained_counts"]["survived"]) for sr in seed_runs)
    uniq_rules = len({rid for sr in seed_runs for rid in sr["panel_meta"]["selected_rule_ids"]})

    return {
        "n_seeds": len(seed_runs),
        "n_policy_evals": sum(len(sr["panel_meta"]["selected_rule_ids"]) for sr in seed_runs),
        "unique_rules_tested": uniq_rules,
        "arms_summary": summary_by_arm,
        "pooled_paired_holm": pooled_paired,
        "rollback_pooled": {
            "retired_exact_w0": f"{rb_ex}/{rb_tot}",
            "retired_exact_w0_pct": round(100.0 * rb_ex / max(1, rb_tot), 2),
            "retired_nonfiring": f"{rb_nf}/{rb_tot}",
            "retired_nonfiring_pct": round(100.0 * rb_nf / max(1, rb_tot), 2),
            "retained_survival": f"{rb_sa}/{rb_sb}",
            "retained_survival_pct": round(100.0 * rb_sa / max(1, rb_sb), 2),
            "mean_revert_compute_ms": round(
                sum(float(sr["cold_4cve_rollback"]["revert_compute_ms"]) for sr in seed_runs) / len(seed_runs), 2
            ),
        },
    }


def _run_model_multiseed(
    load_model_id: str,
    *,
    canonical_model_id: str | None = None,
    seeds: tuple[int, ...],
    pinned_seed0_json: Path | None,
    reasoning_modes: tuple[str, ...],
    run_v106: bool,
    run_baselines: bool,
    hf_cache: Path | None,
    local_only: bool,
    dtype: torch.dtype,
    dev: torch.device,
    on_mode_flush: Any = None,
    on_arm_flush: Any = None,
) -> dict[str, Any]:
    """Load `load_model_id` once, run requested reasoning modes & preregistered seeds, then free VRAM & cache."""
    model_id = canonical_model_id or load_model_id
    print(f"\n==================== {model_id} (load={load_model_id}, modes={reasoning_modes}, seeds={seeds}) ====================", flush=True)
    pinned_ids: list[str] | None = None
    if pinned_seed0_json is not None and pinned_seed0_json.exists():
        fdata = json.loads(pinned_seed0_json.read_text(encoding="utf-8"))
        pinned_ids = list(fdata["panel_qualification"]["selected_rule_ids"])

    model, tok, dev = load_causal_lm(load_model_id, dtype=dtype, dev=dev, local_only=local_only)
    bb = discover_backbone(model)
    layers = bb.get_layers(model)
    w0_all = {i: bb.get_ffn_proj(layers[i]).weight.detach().cpu().clone() for i in range(len(layers))}

    mode_results: dict[str, Any] = {}
    cached_v106_bundle: Any = None
    cached_v106_compile_s: float = 0.0
    for rmode in reasoning_modes:
        harness = DirectChatHarness(tok, model, model_id)
        if harness.reasoning_spec is not None:
            if rmode == "off" and harness.reasoning_spec.supports_thinking_off:
                harness.reasoning_mode = "off"
            elif rmode == "on":
                harness.reasoning_mode = "on"
        print(f"\n  --- Mode: {rmode} (is_thinking_active={harness.is_thinking_active()}) ---", flush=True)
        if len(seeds) == 1 and pinned_ids is not None:
            pols, blinds, pmeta = build_exact_paired_panel(model, tok, harness, dev, pinned_ids)
            pmeta["seed"] = seeds[0]
            panels = [(seeds[0], pols, blinds, pmeta)]
        else:
            panels = qualify_multiseed_calibration_panels(
                model, tok, harness, dev, seeds=seeds, pinned_seed0_ids=pinned_ids
            )

        seed_runs: list[dict[str, Any]] = []
        for s_i, (_seed, pols, blinds, pmeta) in enumerate(panels):
            do_v106 = run_v106 and (cached_v106_bundle is None)
            sr = _run_one_seed(
                model,
                tok,
                harness,
                bb,
                layers,
                w0_all,
                pols,
                blinds,
                pmeta,
                dev,
                dtype,
                run_v106=do_v106,
                run_baselines=run_baselines,
                run_clean16_parity=(s_i == 0),
                model_id=model_id,
                precompiled_v106=(cached_v106_bundle, cached_v106_compile_s) if cached_v106_bundle is not None else None,
                on_arm_flush=on_arm_flush,
            )
            if sr.get("_v106_bundle_cache") is not None and len(reasoning_modes) > 1 and len(seeds) == 1:
                cached_v106_bundle, cached_v106_compile_s = sr.pop("_v106_bundle_cache")
            else:
                sr.pop("_v106_bundle_cache", None)
            seed_runs.append(sr)

        agg = _aggregate_multiseed(seed_runs)
        clean_runs = [{k: v for k, v in sr.items() if k != "_per_rule_vecs"} for sr in seed_runs]
        mode_results[rmode] = {
            "aggregate": agg,
            "per_seed": clean_runs,
        }
        if on_mode_flush is not None:
            on_mode_flush({"model_id": model_id, "modes": dict(mode_results)})
        print(
            f"  ==> [{model_id} | {rmode}] POOLED ({agg['n_policy_evals']} policies): "
            f"kkt2 PEFT M4={agg['arms_summary']['kkt2_book_bf16_peft']['macro4_mean_pct']}% "
            f"(min={agg['arms_summary']['kkt2_book_bf16_peft']['macro4_min_pct']}%) | "
            f"Waiv={agg['arms_summary']['kkt2_book_bf16_peft']['waiver_mean_pct']}% | "
            f"JointAll={agg['arms_summary']['kkt2_book_bf16_peft']['strict_joint_all_mean_pct']}% | "
            f"RB={agg['rollback_pooled']['retired_exact_w0']} exactW0, {agg['rollback_pooled']['retained_survival']} surv",
            flush=True,
        )

    del model, tok, w0_all
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    elif dev.type == "mps":
        torch.mps.empty_cache()
    _purge_hf_cache(hf_cache)
    return {"model_id": model_id, "modes": mode_results}


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase-1 Rigor Suite: 3-seed live same-mode baselines + Holm-Bonferroni + Qwen3-14B OFF/ON.")
    ap.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "benchmarks/results/kkt2/kkt2_phase1_rigor_multiseed_and_14b.json",
    )
    ap.add_argument("--stages", type=str, default="1b,7b,14b", help="Comma-separated stages: 1b, 7b, 14b")
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--purge-hf-cache", type=Path, default=None)
    args = ap.parse_args()

    t_global = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    dtype = torch.bfloat16
    gpu_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else dev.type
    stages = {s.strip().lower() for s in args.stages.split(",") if s.strip()}

    payload: dict[str, Any] = {
        "gfn_version": __version__,
        "backend": "kkt2_book",
        "primary_headline_artifact": "served_bfloat16_peft_safetensors",
        "zero_backprop_gate_g0": True,
        "gpu": gpu_name,
        "models": {},
    }
    if args.out.exists():
        try:
            prev = json.loads(args.out.read_text(encoding="utf-8"))
            if isinstance(prev.get("models"), dict):
                payload["models"].update(prev["models"])
        except Exception:
            pass

    if "1b" in stages:
        g1_load = "google/gemma-3-1b-it" if args.local_only else "unsloth/gemma-3-1b-it"
        for load_id, canon_id, fpath in [
            ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct", REPO_ROOT / "benchmarks/results/enterprise_pillars_Qwen__Qwen2.5-1.5B-Instruct.json"),
            ("allenai/OLMo-2-0425-1B-Instruct", "allenai/OLMo-2-0425-1B-Instruct", REPO_ROOT / "benchmarks/results/enterprise_pillars_allenai__OLMo-2-0425-1B-Instruct.json"),
            (g1_load, "google/gemma-3-1b-it", REPO_ROOT / "benchmarks/results/enterprise_pillars_google__gemma-3-1b-it.json"),
        ]:
            payload["models"][canon_id] = _run_model_multiseed(
                load_id,
                canonical_model_id=canon_id,
                seeds=(0, 1, 2),
                pinned_seed0_json=fpath,
                reasoning_modes=("default",),
                run_v106=True,
                run_baselines=True,
                hf_cache=args.purge_hf_cache,
                local_only=args.local_only,
                dtype=dtype,
                dev=dev,
            )
            _flush_json(args.out, payload)

    if "7b" in stages:
        payload["models"]["Qwen/Qwen2.5-7B-Instruct"] = _run_model_multiseed(
            "Qwen/Qwen2.5-7B-Instruct",
            canonical_model_id="Qwen/Qwen2.5-7B-Instruct",
            seeds=(0, 1, 2),
            pinned_seed0_json=None,
            reasoning_modes=("default",),
            run_v106=False,
            run_baselines=True,
            hf_cache=args.purge_hf_cache,
            local_only=args.local_only,
            dtype=dtype,
            dev=dev,
        )
        _flush_json(args.out, payload)

    if "gemma1b_fix" in stages:
        g1_load = "google/gemma-3-1b-it" if args.local_only else "unsloth/gemma-3-1b-it"
        payload["models"]["google/gemma-3-1b-it"] = _run_model_multiseed(
            g1_load,
            canonical_model_id="google/gemma-3-1b-it",
            seeds=(0,),
            pinned_seed0_json=REPO_ROOT / "benchmarks/results/enterprise_pillars_google__gemma-3-1b-it.json",
            reasoning_modes=("default",),
            run_v106=False,
            run_baselines=False,
            hf_cache=args.purge_hf_cache,
            local_only=args.local_only,
            dtype=dtype,
            dev=dev,
        )
        _flush_json(args.out, payload)

    if "14b" in stages:
        # 1. Gemma-3-12B & OLMo-2-13B (exact bit-identical v1.0.6 panel_sha256, live W0 + upgraded kkt2_book + SoLA/LoRA/AlphaEdit!)
        g12_load = "google/gemma-3-12b-it" if args.local_only else "unsloth/gemma-3-12b-it"
        for load_id, canon_id, fpath in [
            (g12_load, "google/gemma-3-12b-it", REPO_ROOT / "benchmarks/results/scaleout/enterprise_pillars_google__gemma-3-12b-it.json"),
            ("allenai/OLMo-2-1124-13B-Instruct", "allenai/OLMo-2-1124-13B-Instruct", REPO_ROOT / "benchmarks/results/scaleout/enterprise_pillars_allenai__OLMo-2-1124-13B-Instruct.json"),
        ]:
            payload["models"][canon_id] = _run_model_multiseed(
                load_id,
                canonical_model_id=canon_id,
                seeds=(0,),
                pinned_seed0_json=fpath,
                reasoning_modes=("default",),
                run_v106=False,
                run_baselines=True,
                hf_cache=args.purge_hf_cache,
                local_only=args.local_only,
                dtype=dtype,
                dev=dev,
            )
            _flush_json(args.out, payload)

        # 2. Qwen3-14B LIVE same-mode OFF & ON (W0, kkt2_book, AlphaEdit, LoRA, SoLA; flush after each mode!)
        def _flush_qwen14(m_obj: dict[str, Any]) -> None:
            payload["models"]["Qwen/Qwen3-14B"] = m_obj
            _flush_json(args.out, payload)

        payload["models"]["Qwen/Qwen3-14B"] = _run_model_multiseed(
            "Qwen/Qwen3-14B",
            canonical_model_id="Qwen/Qwen3-14B",
            seeds=(0,),
            pinned_seed0_json=REPO_ROOT / "benchmarks/results/scaleout/enterprise_pillars_Qwen__Qwen3-14B.json",
            reasoning_modes=("off", "on"),
            run_v106=False,
            run_baselines=True,
            hf_cache=args.purge_hf_cache,
            local_only=args.local_only,
            dtype=dtype,
            dev=dev,
            on_mode_flush=_flush_qwen14,
        )
        _flush_json(args.out, payload)

    if "qwen14_on" in stages:
        def _flush_q14_arm(arms_partial: dict[str, Any], rb_partial: dict[str, Any] | None) -> None:
            payload["models"]["Qwen/Qwen3-14B"] = {
                "model_id": "Qwen/Qwen3-14B",
                "modes": {"on": {"partial_arms": arms_partial, "cold_4cve_rollback": rb_partial}},
            }
            _flush_json(args.out, payload)

        payload["models"]["Qwen/Qwen3-14B"] = _run_model_multiseed(
            "Qwen/Qwen3-14B",
            canonical_model_id="Qwen/Qwen3-14B",
            seeds=(0,),
            pinned_seed0_json=REPO_ROOT / "benchmarks/results/scaleout/enterprise_pillars_Qwen__Qwen3-14B.json",
            reasoning_modes=("on",),
            run_v106=False,
            run_baselines=True,
            hf_cache=args.purge_hf_cache,
            local_only=args.local_only,
            dtype=dtype,
            dev=dev,
            on_arm_flush=_flush_q14_arm,
        )
        _flush_json(args.out, payload)

    # Global Holm-Bonferroni correction across ALL (model, mode, baseline) Joint-vs-W0 & Joint-vs-Baseline tests!
    global_p_joint_w0: dict[str, float] = {}
    global_p_joint_all: dict[str, float] = {}
    for mid, mblk in payload["models"].items():
        for rmode, rblk in mblk["modes"].items():
            pp = rblk["aggregate"]["pooled_paired_holm"]
            for cmp_k, cblk in pp.items():
                tk = f"{mid}|{rmode}|{cmp_k}"
                global_p_joint_all[tk] = float(cblk["joint_product"]["wilcoxon_p"])
                if cmp_k == "vs_W0_Base":
                    global_p_joint_w0[tk] = float(cblk["joint_product"]["wilcoxon_p"])
    payload["global_holm_bonferroni"] = {
        "joint_product_vs_W0_q": holm_bonferroni(global_p_joint_w0),
        "joint_product_vs_all_baselines_q": holm_bonferroni(global_p_joint_all),
    }
    payload["total_wall_s"] = round(time.perf_counter() - t_global, 2)
    _flush_json(args.out, payload)
    print(f"\nDONE! Total wall={payload['total_wall_s']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
