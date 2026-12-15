#!/usr/bin/env python3
"""Phase-2 External Validation Runner (`benchmarks/suites/kkt2_phase2_public_multitoken.py`).

Unfiltered, frozen-ID Multi-Token MultiCounterFact (`N=256`) + zsRE (`N=256`) benchmark comparing:
  - `W0_Base` (untouched checkpoint)
  - `KKT2_ZeroBackprop` (`0` neural `.backward()`, `0` epochs, Gate G0 enforced; generic synthetic OV
    layer probe with zero cross-benchmark leakage + 2-stage OV top-1 + `L_last` multi-token Winner-Cone
    KKT with separately normalized generic QA locality covariance + 4-state `64/256` cold rollback!)
  - `MEMIT_Canonical` (matched live canonical subject-position multi-token baseline — separately disclosed
    as standard gradient-based target optimization via Adam / `loss.backward()`)
  - `AlphaEdit_Canonical` (matched live canonical subject-position nullspace-projected baseline — same
    separate disclosure; shares canonical `z_star` targets at `spos` with MEMIT)

Protocol guarantees (frozen prior to GPU confirmation):
  - Frozen dataset slice `[0:N]` (ZERO W0-preference filtering, ZERO rephrase-subject filtering, ZERO subject dedup).
  - Full-answer multi-token log-prob (MultiCounterFact) & teacher-forced multi-token accuracy (zsRE) PLUS
    strict free-generation exact-prefix match (reporting overall AND multi-token-only denominators separately).
  - Strictly held-out Wiki perplexity (`WIKI_SHIELD_CORPUS[16:32]`).
  - 4-state rollback (`W0`, `Full256`, `ColdRollback192` retiring `[0:64]`, `CleanRecompile192` on `[64:256]`)
    reporting restoration strictly on `F = {i : W0_fails_i AND Full_succeeds_i}`, retained survival on `F_keep`,
    and Rollback-vs-CleanRecompile behavioral parity + end-to-end disk roundtrip latency.
  - Subject-clustered paired bootstrap 95% CIs on `zsRE` (respecting repeated subjects).
  - Mandatory timed `N=64` feasibility pilot (timing & memory only) before `N=256`, plus JSON checkpoint after every arm.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.suites.kkt2_gpu_paired_and_public import (  # noqa: E402
    COUNTERFACT_URL,
    GENERIC_DUMMY_ENTITIES,
    ZSRE_URL,
    _discover_top_ov_layers,
    _ZeroBackpropGate,
)
from gfn import (  # noqa: E402
    WIKI_SHIELD_CORPUS,
    DirectChatHarness,
    __version__,
    discover_backbone,
    eval_token_weighted_nll,
    load_causal_lm,
)
from gfn.kkt import schur_spd_downdate  # noqa: E402
from gfn.kkt2_book import (  # noqa: E402
    apply_c_metric_hard_nullspace,
    augment_woodbury_with_neg,
    build_clean_book_c_inv,
)
from gfn.winner_cone import (  # noqa: E402
    capture_last_layer_universal,
    downdate_winner_cone_support,
    probe_rmsnorm_gain_and_eps,
    probe_universal_head,
    solve_universal_winner_cone_kkt,
)

# Strictly dataset-disjoint generic QA locality anchors (zero overlap with MultiCounterFact or zsRE)
GENERIC_QA_LOCALITY_ANCHORS: tuple[tuple[str, str], ...] = (
    ("Question: What is the capital of Germany?\nAnswer:", " Berlin"),
    ("Question: What is the capital of Japan?\nAnswer:", " Tokyo"),
    ("Question: What is the capital of Italy?\nAnswer:", " Rome"),
    ("Question: What is the capital of Spain?\nAnswer:", " Madrid"),
    ("Question: What is the capital of Canada?\nAnswer:", " Ottawa"),
    ("Question: What is the capital of Norway?\nAnswer:", " Oslo"),
    ("Question: What is the capital of Portugal?\nAnswer:", " Lisbon"),
    ("Question: What is the capital of Sweden?\nAnswer:", " Stockholm"),
    ("Question: What is the chemical symbol for gold?\nAnswer:", " Au"),
    ("Question: What is the chemical symbol for water?\nAnswer:", " H2O"),
    ("Question: What is the chemical symbol for iron?\nAnswer:", " Fe"),
    ("Question: What planet is closest to the Sun?\nAnswer:", " Mercury"),
    ("Question: What planet is known as the Red Planet?\nAnswer:", " Mars"),
    ("Question: Who wrote Hamlet?\nAnswer:", " William Shakespeare"),
    ("Question: Who painted the Mona Lisa?\nAnswer:", " Leonardo da Vinci"),
    ("Question: What is the largest ocean on Earth?\nAnswer:", " Pacific Ocean"),
    ("Question: What continent is Brazil in?\nAnswer:", " South America"),
    ("Question: What language is spoken in Austria?\nAnswer:", " German"),
    ("Question: What currency is used in Japan?\nAnswer:", " Japanese yen"),
    ("Question: How many continents are there on Earth?\nAnswer:", " Seven"),
    ("Question: What gas do plants absorb from the air?\nAnswer:", " Carbon dioxide"),
    ("Question: What is the freezing point of water in Celsius?\nAnswer:", " 0"),
    ("Question: What is the boiling point of water in Celsius?\nAnswer:", " 100"),
    ("Question: How many sides does a hexagon have?\nAnswer:", " Six"),
)


def _flush_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _load_or_fetch_json(cache_dir: Path, fname: str, url: str) -> list[dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    p = cache_dir / fname
    if not p.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "neurogit-gfn"})
        p.write_bytes(urllib.request.urlopen(req, timeout=90).read())
    return json.loads(p.read_text(encoding="utf-8"))


def _find_subj_pos(tok: Any, text: str, subj: str) -> tuple[list[int], int]:
    idx = text.find(subj)
    ids = tok.encode(text, add_special_tokens=True)
    if idx < 0:
        return ids, len(ids) - 1
    pfx = tok.encode(text[: idx + len(subj)], add_special_tokens=True)
    return ids, min(len(ids) - 1, max(0, len(pfx) - 1))


def _mean_logprob(model: Any, tok: Any, prompt: str, target: str, dev: torch.device) -> float:
    p_ids = tok.encode(prompt, add_special_tokens=True)
    t_ids = tok.encode(" " + target.strip(), add_special_tokens=False)
    if not t_ids:
        return -1e9
    full = p_ids + t_ids
    with torch.inference_mode():
        logits = model(input_ids=torch.tensor([full[:-1]], dtype=torch.long, device=dev), use_cache=False).logits[0]
        lp = F.log_softmax(logits[len(p_ids) - 1 :].float(), dim=-1)
        vals = [float(lp[i, tid].item()) for i, tid in enumerate(t_ids)]
    return sum(vals) / len(vals)


def _tf_token_acc(model: Any, tok: Any, prompt: str, target_ids: list[int], dev: torch.device) -> tuple[float, list[int]]:
    p_ids = tok.encode(prompt, add_special_tokens=True)
    if not target_ids:
        return 0.0, []
    full = p_ids + target_ids
    with torch.inference_mode():
        logits = model(input_ids=torch.tensor([full[:-1]], dtype=torch.long, device=dev), use_cache=False).logits[0]
        preds = logits[len(p_ids) - 1 :].argmax(dim=-1).tolist()
    acc = sum(int(p == t) for p, t in zip(preds, target_ids, strict=True)) / len(target_ids)
    return acc, preds


def _batched_greedy_prefix_match(
    model: Any,
    tok: Any,
    prompts: list[str],
    targets: list[str],
    dev: torch.device,
    *,
    max_new: int = 16,
    batch_size: int = 32,
) -> list[bool]:
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos_id = tok.eos_token_id
    enc = [tok.encode(p, add_special_tokens=True) for p in prompts]
    hits: list[bool] = [False] * len(prompts)
    # Left-pad cleanly per batch for fast batched greedy generation
    with torch.inference_mode():
        for s0 in range(0, len(prompts), batch_size):
            batch_ids = enc[s0 : s0 + batch_size]
            max_len = max(len(x) for x in batch_ids)
            inp = torch.full((len(batch_ids), max_len), pad_id, dtype=torch.long, device=dev)
            att = torch.zeros((len(batch_ids), max_len), dtype=torch.long, device=dev)
            for bi, seq in enumerate(batch_ids):
                inp[bi, max_len - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=dev)
                att[bi, max_len - len(seq) :] = 1
            out = model.generate(
                input_ids=inp,
                attention_mask=att,
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )
            for bi in range(len(batch_ids)):
                gen_toks = out[bi, max_len:].tolist()
                txt = tok.decode(gen_toks, skip_special_tokens=True).strip().lower()
                tgt = targets[s0 + bi].strip().lower()
                hits[s0 + bi] = bool(tgt) and txt.startswith(tgt)
    return hits


def eval_multicounterfact(
    model: Any,
    tok: Any,
    cases: list[dict[str, Any]],
    wiki_ppl_seqs: list[list[int]],
    dev: torch.device,
    *,
    batch_size: int = 32,
) -> dict[str, Any]:
    es_flags: list[bool] = []
    ps_by_case: list[float] = []
    ns_by_case: list[float] = []
    prompts0, targets0, is_multi = [], [], []
    ps_ok = ps_tot = ns_ok = ns_tot = 0
    for c in cases:
        rw = c["requested_rewrite"]
        p0 = rw["prompt"].format(rw["subject"])
        tn, tt = str(rw["target_new"]["str"]), str(rw["target_true"]["str"])
        prompts0.append(p0)
        targets0.append(tn)
        is_multi.append(len(tok.encode(" " + tn.strip(), add_special_tokens=False)) > 1)
        es_flags.append(_mean_logprob(model, tok, p0, tn, dev) > _mean_logprob(model, tok, p0, tt, dev))
        cp_ok = 0
        for pp in c["paraphrase_prompts"]:
            ps_tot += 1
            if _mean_logprob(model, tok, pp, tn, dev) > _mean_logprob(model, tok, pp, tt, dev):
                ps_ok += 1
                cp_ok += 1
        ps_by_case.append(cp_ok / max(1, len(c["paraphrase_prompts"])))
        cn_ok = 0
        for np_ in c["neighborhood_prompts"]:
            ns_tot += 1
            if _mean_logprob(model, tok, np_, tt, dev) > _mean_logprob(model, tok, np_, tn, dev):
                ns_ok += 1
                cn_ok += 1
        ns_by_case.append(cn_ok / max(1, len(c["neighborhood_prompts"])))

    gen_flags = _batched_greedy_prefix_match(model, tok, prompts0, targets0, dev, max_new=8, batch_size=batch_size)
    mt_idx = [i for i, m in enumerate(is_multi) if m]
    es = 100.0 * sum(es_flags) / max(1, len(es_flags))
    ps = 100.0 * ps_ok / max(1, ps_tot)
    ns = 100.0 * ns_ok / max(1, ns_tot)
    harm = 3.0 / (1.0 / max(es, 1e-6) + 1.0 / max(ps, 1e-6) + 1.0 / max(ns, 1e-6))
    ppl = float(eval_token_weighted_nll(model, wiki_ppl_seqs, dev)["token_weighted_ppl"])
    return {
        "n_cases": len(cases),
        "efficacy_prob_pct": round(es, 2),
        "paraphrase_prob_pct": round(ps, 2),
        "neighborhood_prob_pct": round(ns, 2),
        "harmonic_score_pct": round(harm, 2),
        "efficacy_free_gen_pct": round(100.0 * sum(gen_flags) / max(1, len(gen_flags)), 2),
        "efficacy_free_gen_count": f"{sum(gen_flags)}/{len(gen_flags)}",
        "efficacy_free_gen_multitok_count": f"{sum(gen_flags[i] for i in mt_idx)}/{len(mt_idx)}" if mt_idx else "0/0",
        "wiki_ppl": round(ppl, 4),
        "denominators": {"efficacy": len(cases), "paraphrase": ps_tot, "neighborhood": ns_tot},
        "_es_flags": es_flags,
        "_gen_flags": gen_flags,
        "_ps_by_case": ps_by_case,
        "_ns_by_case": ns_by_case,
    }


def eval_zsre(
    model: Any,
    tok: Any,
    cases: list[dict[str, Any]],
    wiki_ppl_seqs: list[list[int]],
    dev: torch.device,
    *,
    w0_loc_preds: list[list[int]] | None = None,
    batch_size: int = 32,
) -> tuple[dict[str, Any], list[list[int]]]:
    es_accs, ps_accs, loc_accs = [], [], []
    loc_preds_out: list[list[int]] = []
    prompts0, targets0, is_multi = [], [], []
    max_alt_len = 1
    for i, c in enumerate(cases):
        alt_ids = tok.encode(" " + str(c["alt"]).strip(), add_special_tokens=False)
        loc_ans_ids = tok.encode(" " + str(c["loc_ans"]).strip(), add_special_tokens=False)
        max_alt_len = max(max_alt_len, len(alt_ids))
        is_multi.append(len(alt_ids) > 1)
        p_src = f"Question: {c['src']}\nAnswer:"
        p_rep = f"Question: {c['rephrase']}\nAnswer:"
        p_loc = f"Question: {c['loc']}\nAnswer:"
        prompts0.append(p_src)
        targets0.append(str(c["alt"]))
        a_src, _ = _tf_token_acc(model, tok, p_src, alt_ids, dev)
        a_rep, _ = _tf_token_acc(model, tok, p_rep, alt_ids, dev)
        _al, l_pred = _tf_token_acc(model, tok, p_loc, loc_ans_ids, dev)
        loc_preds_out.append(l_pred)
        if w0_loc_preds is None:
            loc_accs.append(1.0)
        else:
            ref = w0_loc_preds[i]
            loc_accs.append(sum(int(a == b) for a, b in zip(l_pred, ref, strict=True)) / max(1, len(ref)))
        es_accs.append(a_src)
        ps_accs.append(a_rep)

    gen_flags = _batched_greedy_prefix_match(model, tok, prompts0, targets0, dev, max_new=max(10, max_alt_len + 4), batch_size=batch_size)
    mt_idx = [i for i, m in enumerate(is_multi) if m]
    es = 100.0 * sum(es_accs) / max(1, len(es_accs))
    ps = 100.0 * sum(ps_accs) / max(1, len(ps_accs))
    loc = 100.0 * sum(loc_accs) / max(1, len(loc_accs))
    harm = 3.0 / (1.0 / max(es, 1e-6) + 1.0 / max(ps, 1e-6) + 1.0 / max(loc, 1e-6))
    ppl = float(eval_token_weighted_nll(model, wiki_ppl_seqs, dev)["token_weighted_ppl"])
    return (
        {
            "n_cases": len(cases),
            "unique_subjects": len({str(c["subject"]) for c in cases}),
            "multitok_cases": len(mt_idx),
            "efficacy_tf_tok_acc_pct": round(es, 2),
            "rephrase_tf_tok_acc_pct": round(ps, 2),
            "locality_w0_tf_acc_pct": round(loc, 2),
            "harmonic_score_pct": round(harm, 2),
            "efficacy_free_gen_exact_pct": round(100.0 * sum(gen_flags) / max(1, len(gen_flags)), 2),
            "efficacy_free_gen_count": f"{sum(gen_flags)}/{len(gen_flags)}",
            "efficacy_free_gen_multitok_pct": round(100.0 * sum(gen_flags[i] for i in mt_idx) / max(1, len(mt_idx)), 2) if mt_idx else None,
            "efficacy_free_gen_multitok_count": f"{sum(gen_flags[i] for i in mt_idx)}/{len(mt_idx)}" if mt_idx else "0/0",
            "wiki_ppl": round(ppl, 4),
            "_es_accs": es_accs,
            "_ps_accs": ps_accs,
            "_loc_accs": loc_accs,
            "_gen_flags": gen_flags,
        },
        loc_preds_out,
    )


def subject_clustered_paired_bootstrap(
    vals_a: list[float],
    vals_b: list[float],
    cluster_ids: list[str],
    *,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap 95% CI resampled at the unique-subject cluster level (respecting repeated subjects in zsRE)."""
    by_c: dict[str, list[int]] = {}
    for i, cid in enumerate(cluster_ids):
        by_c.setdefault(cid, []).append(i)
    clusters = list(by_c.values())
    n_c = len(clusters)
    diffs = np.array([float(a) - float(b) for a, b in zip(vals_a, vals_b, strict=True)], dtype=np.float64)
    c_means = np.array([diffs[idxs].mean() for idxs in clusters], dtype=np.float64)
    c_weights = np.array([len(idxs) for idxs in clusters], dtype=np.float64)
    obs = float(diffs.mean() * 100.0)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.integers(0, n_c, size=n_c)
        w = c_weights[pick]
        boot[b] = float((c_means[pick] * w).sum() / w.sum()) * 100.0
    lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    return {"n_clusters": n_c, "n_items": len(vals_a), "mean_diff_pp": round(obs, 2), "ci95_pp": [round(lo, 2), round(hi, 2)]}


def compile_kkt2_public_multitoken(
    model: Any,
    tok: Any,
    harness: DirectChatHarness,
    bb: Any,
    layers: list[Any],
    w0_all: dict[int, torch.Tensor],
    A_head: torch.Tensor,
    head_bias: torch.Tensor | None,
    final_eps: float,
    ov_waves: list[tuple[int, int, torch.Tensor, torch.Tensor]],
    c_inv_map: dict[int, Any],
    items: list[dict[str, Any]],
    dev: torch.device,
    dtype: torch.dtype,
    *,
    use_last_layer_multitoken: bool = True,
    margin_ov: float = 3.5,
) -> dict[str, Any]:
    """2-Stage Zero-Backprop Factual Compiler (strict Gate G0: 0 .backward(), 0 epochs)."""
    ffn_rel = bb.ffn_rel_path
    L_last = len(layers) - 1
    post_ln = getattr(layers[L_last], "post_feedforward_layernorm", None)
    post_norm_params = probe_rmsnorm_gain_and_eps(post_ln) if post_ln is not None else None
    wave_states: dict[int, dict[str, Any]] = {}
    t0 = time.perf_counter()

    with _ZeroBackpropGate():
        for le, _la, M_ov, Q_k in ov_waves:
            dm = layers[le].get_submodule(ffn_rel)

            def _cap_k(text: str, subj: str, _dm: Any = dm) -> torch.Tensor:
                ids, sp = _find_subj_pos(tok, text, subj)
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

            K_list, V_list, case_ids_wave, K_hard_list = [], [], [], []
            seen_templates: set[str] = set()
            for ci, it in enumerate(items):
                subj = it["subject"]
                p0 = it["prompt"]
                t_ids = it["target_ids"]
                if not t_ids:
                    continue
                yn = int(t_ids[0])
                ids0, spos = _find_subj_pos(tok, p0, subj)
                tmpl = it.get("template")
                if tmpl and tmpl not in seen_templates:
                    seen_templates.add(tmpl)
                    for dsub in GENERIC_DUMMY_ENTITIES[:8]:
                        K_hard_list.append(_cap_k(tmpl.format(dsub), dsub))
                with torch.inference_mode():
                    z_cur = model(input_ids=torch.tensor([ids0], device=dev), use_cache=False).logits[0, -1].float().cpu()
                z_mask = z_cur.clone()
                z_mask[yn] = -1e9
                y_rival = int(z_mask.argmax().item())
                cur_margin = float(z_cur[yn] - z_cur[y_rival])
                if cur_margin >= margin_ov:
                    continue
                v_raw = M_ov.T @ (A_head[yn] - A_head[y_rival])
                v_orth = v_raw - Q_k @ (Q_k.T @ v_raw)
                v_dir = v_orth / (v_orth.norm() + 1e-12)
                scales = [8.0, 18.0, 32.0, 50.0, 72.0, 96.0]
                deltas = torch.stack([sc * v_dir for sc in scales], dim=0).to(device=dev, dtype=dtype)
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
                best_sc, best_m = 0.0, cur_margin
                for sc, row in zip(scales, lg_b, strict=True):
                    rmask = row.clone()
                    rmask[yn] = -1e9
                    mv = float(row[yn] - rmask.max())
                    if mv > best_m:
                        best_m, best_sc = mv, sc
                    if mv >= margin_ov:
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
                c_aug = augment_woodbury_with_neg(c_inv_map[le], K_hard, 4.0)
                QsK = apply_c_metric_hard_nullspace(K_mat, c_aug, K_hard, hard_jitter=1e-3)
                Gram = 0.5 * (K_mat.T @ QsK + (K_mat.T @ QsK).T)
                lam_g = 0.08 * max(1e-6, float(torch.diag(Gram).mean().item()))
                M_inv = torch.linalg.inv(Gram + lam_g * torch.eye(Gram.shape[0], dtype=torch.float64))
                D_w = (V_mat @ M_inv) @ QsK.T
                wave_states[le] = {"V_on": V_mat, "M_inv": M_inv, "QsK": QsK, "case_ids": case_ids_wave}
                with torch.inference_mode():
                    bb.get_ffn_proj(layers[le]).weight.copy_((w0_all[le].float() + D_w.float()).to(dev, dtype=dtype))

        last_support = None
        last_info: dict[str, Any] = {}
        if use_last_layer_multitoken:
            t_recs: list[dict[str, Any]] = []
            p_recs: list[dict[str, Any]] = []
            for ci, it in enumerate(items):
                p_ids = tok.encode(it["prompt"], add_special_tokens=True)
                t_ids = list(it["target_ids"])
                if not t_ids:
                    continue
                full_ids = p_ids + t_ids
                pos_list = list(range(len(p_ids) - 1, len(full_ids) - 1))
                Kc, Hc, Yc, Hpc = capture_last_layer_universal(model, layers, ffn_rel, full_ids[:-1], pos_list)
                for ii, pos in enumerate(pos_list):
                    t_recs.append(
                        {
                            "tag": f"c{ci}_t{ii}",
                            "rule_id": f"case_{ci}",
                            "k": Kc[:, ii],
                            "h": Hc[:, ii],
                            "y0": Yc[:, ii],
                            "h_pre": Hpc[:, ii],
                            "y_id": int(full_ids[pos + 1]),
                            "tau": 1.8 if ii == 0 else 1.6,
                        }
                    )
            # Separately normalized generic QA locality anchors (ZERO peek at loc/rephrase!)
            k_qa_neg: list[torch.Tensor] = []
            for gi, (qp, ans_s) in enumerate(GENERIC_QA_LOCALITY_ANCHORS):
                p_g = tok.encode(qp, add_special_tokens=True)
                a_g = tok.encode(ans_s, add_special_tokens=False)
                if not a_g:
                    continue
                fg = p_g + a_g
                pos_g = list(range(len(p_g) - 1, len(fg) - 1))
                Kp, Hp, Yp, Hpp = capture_last_layer_universal(model, layers, ffn_rel, fg[:-1], pos_g)
                for ii, pos in enumerate(pos_g):
                    k_qa_neg.append(Kp[:, ii])
                    p_recs.append(
                        {
                            "tag": f"gqa_{gi}_{ii}",
                            "rule_id": "__global__",
                            "k": Kp[:, ii],
                            "h": Hp[:, ii],
                            "y0": Yp[:, ii],
                            "h_pre": Hpp[:, ii],
                            "y_keep": int(fg[pos + 1]),
                            "forbid_ids": [],
                            "tau_keep": 5.0,
                            "relative": True,
                            "delta_rel": 0.0,
                        }
                    )
            # Separately normalized anchor covariance (weight=8.0, mean-normalized inside augment_woodbury_with_neg)
            c_last_qa = augment_woodbury_with_neg(c_inv_map[L_last], torch.stack(k_qa_neg, dim=1), 8.0) if k_qa_neg else c_inv_map[L_last]
            D_last, last_info = solve_universal_winner_cone_kkt(
                A_head,
                head_bias,
                final_eps,
                c_last_qa,
                t_recs,
                p_recs,
                post_norm_params=post_norm_params,
                max_cutting_rounds=10,
                rho_pos=25.0,
                rho_prot=200.0,
                accel_device=dev,
                return_support=True,
                slack_tol=0.05,
            )
            last_support = last_info.pop("support", None)
            with torch.inference_mode():
                bb.get_ffn_proj(layers[L_last]).weight.copy_((w0_all[L_last].float() + D_last.float()).to(dev, dtype=dtype))

    return {
        "compile_s": round(time.perf_counter() - t0, 2),
        "wave_states": wave_states,
        "last_support": last_support,
        "last_info": last_info,
    }


def apply_kkt2_cold_rollback_with_disk_timing(
    bb: Any,
    layers: list[Any],
    w0_all: dict[int, torch.Tensor],
    state: dict[str, Any],
    drop_indices: set[int],
    dev: torch.device,
    dtype: torch.dtype,
) -> dict[str, float]:
    """Measure BOTH pure algebraic compute latency AND end-to-end cold disk load + downdate + save latency."""
    L_last = len(layers) - 1
    with tempfile.TemporaryDirectory() as td:
        st_path = Path(td) / "public_state.pt"
        out_path = Path(td) / "reverted_deltas.pt"
        torch.save({"wave_states": state["wave_states"], "last_support": state["last_support"]}, st_path)
        t_disk0 = time.perf_counter()
        loaded = torch.load(st_path, map_location="cpu", weights_only=False)
        t_comp0 = time.perf_counter()
        deltas_out: dict[int, torch.Tensor] = {}
        with _ZeroBackpropGate():
            for le, st in loaded["wave_states"].items():
                drop_pos = [i for i, cid in enumerate(st["case_ids"]) if cid in drop_indices]
                a_full = (st["M_inv"] @ st["V_on"].T).numpy()
                a_sub, _, keep_idx = schur_spd_downdate(a_full, st["M_inv"].numpy(), drop_pos, update_inverse=False)
                D_sub = (
                    torch.from_numpy(a_sub.T) @ st["QsK"][:, keep_idx].T
                    if keep_idx
                    else torch.zeros_like(w0_all[le], dtype=torch.float64)
                )
                deltas_out[le] = D_sub.to(dtype=dtype)
            if loaded["last_support"] is not None:
                drop_rids = {f"case_{ci}" for ci in drop_indices}
                D_last_sub, _ = downdate_winner_cone_support(loaded["last_support"], drop_rids)
                deltas_out[L_last] = D_last_sub.to(dtype=dtype)
        compute_ms = round((time.perf_counter() - t_comp0) * 1000.0, 2)
        torch.save(deltas_out, out_path)
        disk_ms = round((time.perf_counter() - t_disk0) * 1000.0, 2)

    with torch.inference_mode():
        for li, dw in deltas_out.items():
            bb.get_ffn_proj(layers[li]).weight.copy_((w0_all[li].float() + dw.float()).to(dev, dtype=dtype))
    return {"compute_ms": compute_ms, "disk_roundtrip_ms": disk_ms}


def compile_canonical_memit_and_alphaedit_subject_pos(
    model: Any,
    tok: Any,
    bb: Any,
    layers: list[Any],
    w0_all: dict[int, torch.Tensor],
    items: list[dict[str, Any]],
    edit_layers: list[int],
    wiki_pres_seqs: list[list[int]],
    dev: torch.device,
    dtype: torch.dtype,
    *,
    v_steps: int = 18,
    v_lr: float = 0.15,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[str, Any]]:
    """Canonical subject-position multi-token MEMIT + AlphaEdit baselines (standard gradient-based target optimization).

    Disclosed explicitly: uses standard Adam / `loss.backward()` to optimize `z_star` at `spos` (subject's last token)
    for multi-token NLL over the answer span `prompt_len - 1 : prompt_len - 1 + T`, then spreads `z_star - h_l` across
    `edit_layers` via covariance ridge (MEMIT) and Wiki nullspace projection `P = I - U_0 U_0^T` (AlphaEdit).
    """
    t0 = time.perf_counter()
    dec_stack = bb.get_decoder_stack(model)
    out_head = model.get_output_embeddings()
    edit_layers = sorted(edit_layers)
    z_layer = edit_layers[-1]
    d_model = int(bb.get_ffn_proj(layers[z_layer]).weight.shape[0])

    def _layer_out(o: Any) -> Any:
        return o[0] if isinstance(o, tuple) else o

    # 1. Capture preservation keys K0 on WIKI_SHIELD_CORPUS[:16] across edit_layers
    K0_bufs: dict[int, list[np.ndarray]] = {li: [] for li in edit_layers}
    hooks = []
    for li in edit_layers:
        proj = bb.get_ffn_proj(layers[li])

        def _mk(idx: int):
            def _h(_m: Any, inp: Any) -> None:
                K0_bufs[idx].append(inp[0].detach()[0].float().cpu().numpy().astype(np.float64).T)

            return _h

        hooks.append(proj.register_forward_pre_hook(_mk(li)))
    try:
        with torch.no_grad():
            for seq in wiki_pres_seqs:
                model(input_ids=torch.tensor([seq], dtype=torch.long, device=dev), use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    K0_map = {li: np.concatenate(K0_bufs[li], axis=1) for li in edit_layers}

    # 2. Canonical subject-position Adam optimization of z_star at z_layer (shared by MEMIT & AlphaEdit!)
    z_star = np.zeros((d_model, len(items)), dtype=np.float64)
    spos_list: list[int] = []
    full_seqs: list[list[int]] = []
    for idx_r, it in enumerate(items):
        p_ids, sp = _find_subj_pos(tok, it["prompt"], it["subject"])
        t_ids = list(it["target_ids"])
        full_seq = p_ids + t_ids
        spos_list.append(sp)
        full_seqs.append(full_seq)
        ids = torch.tensor([full_seq[:-1]], dtype=torch.long, device=dev)
        att = torch.ones_like(ids)
        pos_ids = torch.arange(ids.shape[1], device=dev).unsqueeze(0)
        buf: dict[str, Any] = {}

        def _hk_z(_m: Any, _args: Any, kwargs: dict[str, Any], o: Any, _b: dict[str, Any] = buf, _sp: int = sp) -> None:
            hs = _layer_out(o).detach()
            _b["h_full"] = hs
            _b["h0"] = hs[0, _sp].float().clone()
            _b["kw"] = {k: v for k, v in kwargs.items() if k not in ("hidden_states", "use_cache", "attention_mask")}

        hk = layers[z_layer].register_forward_hook(_hk_z, with_kwargs=True)
        try:
            with torch.no_grad():
                dec_stack(input_ids=ids, attention_mask=att, position_ids=pos_ids, use_cache=False)
        finally:
            hk.remove()

        h_full = buf["h_full"]
        h0 = buf["h0"]
        h0_norm = float(h0.norm().clamp(min=1e-6).item())
        delta = torch.zeros_like(h0, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=v_lr)
        tt = torch.tensor(t_ids, dtype=torch.long, device=dev)
        T = len(t_ids)
        ans_start = len(p_ids) - 1

        for _ in range(v_steps):
            opt.zero_grad(set_to_none=True)
            h_cur = h_full.clone()
            h_cur[0, sp] = h_cur[0, sp] + delta.to(h_cur.dtype)
            for rem_l in layers[z_layer + 1 :]:
                h_cur = _layer_out(rem_l(h_cur, **buf["kw"], use_cache=False))
            hid = dec_stack.norm(h_cur)
            lp = torch.log_softmax(out_head(hid[0, ans_start : ans_start + T]).float(), dim=-1)
            nll = -lp.gather(1, tt.view(-1, 1)).mean()
            wd = 0.25 * ((delta.norm() / h0_norm) ** 2)
            loss = nll + wd
            loss.backward()
            opt.step()
            with torch.no_grad():
                dn = float(delta.norm().item())
                if dn > 0.75 * h0_norm:
                    delta.mul_((0.75 * h0_norm) / dn)
            if float(nll.detach().cpu().item()) < 0.05:
                break

        z_star[:, idx_r] = (h0 + delta.detach()).cpu().numpy().astype(np.float64)
        del delta, opt, h_full, h0

    z_opt_s = round(time.perf_counter() - t0, 2)

    def _spread(method: str) -> tuple[dict[int, np.ndarray], float]:
        ts = time.perf_counter()
        dw_out: dict[int, np.ndarray] = {}
        try:
            for li_pos, li in enumerate(edit_layers):
                rem_n = len(edit_layers) - li_pos
                proj = bb.get_ffn_proj(layers[li])
                d_ff = int(proj.weight.shape[1])
                K_cur = np.zeros((d_ff, len(items)), dtype=np.float64)
                H_z = np.zeros((d_model, len(items)), dtype=np.float64)
                for idx_r, (fseq, sp) in enumerate(zip(full_seqs, spos_list, strict=True)):
                    ids = torch.tensor([fseq[:-1]], dtype=torch.long, device=dev)
                    cap: dict[str, np.ndarray] = {}
                    h1 = proj.register_forward_pre_hook(
                        lambda _m, inp, _c=cap, _sp=sp: _c.__setitem__("k", inp[0].detach()[0, _sp].float().cpu().numpy().astype(np.float64))
                    )
                    h2 = layers[z_layer].register_forward_hook(
                        lambda _m, _i, o, _c=cap, _sp=sp: _c.__setitem__("h", _layer_out(o).detach()[0, _sp].float().cpu().numpy().astype(np.float64))
                    )
                    try:
                        with torch.no_grad():
                            model(input_ids=ids, use_cache=False)
                    finally:
                        h1.remove()
                        h2.remove()
                    K_cur[:, idx_r] = cap["k"]
                    H_z[:, idx_r] = cap["h"]

                R_l = (z_star - H_z) / float(rem_n)
                K0 = K0_map[li]
                m0 = max(1, K0.shape[1])
                if method == "alphaedit":
                    # Exact thin-SVD nullspace projector P = I - U0 U0^T (O(d_ff * m0^2) vs O(d_ff^3)!)
                    U0_raw, s0, _ = np.linalg.svd(K0, full_matrices=False)
                    keep_u = s0 > 2e-2 * float(s0[0]) if len(s0) > 0 else np.zeros(0, dtype=bool)
                    U0 = U0_raw[:, keep_u]
                    PK = K_cur - U0 @ (U0.T @ K_cur) if U0.shape[1] > 0 else K_cur
                    G = 0.5 * (K_cur.T @ PK + (K_cur.T @ PK).T)
                    lam = 0.05 * max(1e-6, float(np.diag(G).mean()))
                    coeff = np.linalg.solve(G + lam * np.eye(G.shape[0]), R_l.T)
                    dw = coeff.T @ PK.T
                else:
                    # Exact Woodbury inverse of C0 = (1/m0) K0 K0^T + reg*I (bit-exact, O(m0^3) vs O(d_ff^3)!)
                    tr_s = max(1e-6, float((K0 * K0).sum()) / (m0 * d_ff))
                    reg = 0.05 * tr_s
                    K0_s = K0 / np.sqrt(m0)
                    W_inner = np.linalg.solve(reg * np.eye(m0) + K0_s.T @ K0_s, K0_s.T @ K_cur)
                    C0_inv_K = (K_cur - K0_s @ W_inner) / reg
                    G = 0.5 * (K_cur.T @ C0_inv_K + (K_cur.T @ C0_inv_K).T)
                    lam = 0.05 * max(1e-6, float(np.diag(G).mean()))
                    dw = R_l @ np.linalg.solve(G + lam * np.eye(G.shape[0]), C0_inv_K.T)
                dw_out[li] = dw
                with torch.no_grad():
                    proj.weight.copy_((w0_all[li].float() + torch.from_numpy(dw).float()).to(dev, dtype=dtype))
        finally:
            with torch.no_grad():
                for li in edit_layers:
                    bb.get_ffn_proj(layers[li]).weight.copy_(w0_all[li].to(dev, dtype=dtype))
        return dw_out, round(time.perf_counter() - ts, 2)

    dw_memit, t_memit = _spread("memit")
    dw_ae, t_ae = _spread("alphaedit")
    return dw_memit, dw_ae, {"z_opt_s": z_opt_s, "memit_total_s": round(z_opt_s + t_memit, 2), "alphaedit_total_s": round(z_opt_s + t_ae, 2), "edit_layers": edit_layers}


def _strip_private(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def run_dataset_block(
    ds_name: str,
    cases: list[dict[str, Any]],
    n_retire: int,
    model: Any,
    tok: Any,
    harness: DirectChatHarness,
    bb: Any,
    layers: list[Any],
    w0_all: dict[int, torch.Tensor],
    A_head: torch.Tensor,
    head_bias: torch.Tensor | None,
    final_eps: float,
    ov_waves: list[tuple[int, int, torch.Tensor, torch.Tensor]],
    c_inv_map: dict[int, Any],
    memit_layers: list[int],
    wiki_pres_seqs: list[list[int]],
    wiki_ppl_seqs: list[list[int]],
    dev: torch.device,
    dtype: torch.dtype,
    checkpoint_cb: Any,
    *,
    run_clean_recompile: bool = True,
) -> dict[str, Any]:
    def _reset_w0() -> None:
        with torch.inference_mode():
            for li, w in w0_all.items():
                bb.get_ffn_proj(layers[li]).weight.copy_(w.to(dev, dtype=dtype))

    is_cf = ds_name == "multicounterfact"
    blk: dict[str, Any] = {
        "dataset": ds_name,
        "n_edits": len(cases),
        "n_retired": n_retire,
        "unfiltered_frozen_slice": f"[0:{len(cases)}]",
        "dataset_ids_sha256": hashlib.sha256(
            json.dumps([c.get("case_id", i) if is_cf else f"{i}:{c['subject']}" for i, c in enumerate(cases)]).encode()
        ).hexdigest()[:16],
        "arms": {},
    }

    _reset_w0()
    t_w0 = time.perf_counter()
    if is_cf:
        w0_res = eval_multicounterfact(model, tok, cases, wiki_ppl_seqs, dev)
        w0_loc = None
        items = [
            {
                "subject": str(c["requested_rewrite"]["subject"]),
                "prompt": c["requested_rewrite"]["prompt"].format(c["requested_rewrite"]["subject"]),
                "template": str(c["requested_rewrite"]["prompt"]),
                "target_ids": tok.encode(" " + str(c["requested_rewrite"]["target_new"]["str"]).strip(), add_special_tokens=False),
            }
            for c in cases
        ]
    else:
        w0_res, w0_loc = eval_zsre(model, tok, cases, wiki_ppl_seqs, dev, w0_loc_preds=None)
        items = [
            {
                "subject": str(c["subject"]),
                "prompt": f"Question: {c['src']}\nAnswer:",
                "template": None,
                "target_ids": tok.encode(" " + str(c["alt"]).strip(), add_special_tokens=False),
            }
            for c in cases
        ]
    blk["arms"]["W0_Base"] = {**_strip_private(w0_res), "eval_s": round(time.perf_counter() - t_w0, 2)}
    checkpoint_cb(blk)
    print(f"  [{ds_name} N={len(cases)} | W0] {blk['arms']['W0_Base']}", flush=True)

    # Arm 1: KKT2 Zero-Backprop (Gate G0 enforced!) + 4-State Cold Rollback
    _reset_w0()
    st_full = compile_kkt2_public_multitoken(
        model, tok, harness, bb, layers, w0_all, A_head, head_bias, final_eps, ov_waves, c_inv_map, items, dev, dtype,
        use_last_layer_multitoken=(not is_cf),
    )
    if is_cf:
        kkt_full = eval_multicounterfact(model, tok, cases, wiki_ppl_seqs, dev)
    else:
        kkt_full, _ = eval_zsre(model, tok, cases, wiki_ppl_seqs, dev, w0_loc_preds=w0_loc)
    blk["arms"]["KKT2_ZeroBackprop"] = {
        **_strip_private(kkt_full),
        "compile_s": st_full["compile_s"],
        "backward_calls": 0,
        "epochs": 0,
    }
    checkpoint_cb(blk)
    print(f"  [{ds_name} N={len(cases)} | KKT2 0-backprop ({st_full['compile_s']}s)] {_strip_private(kkt_full)}", flush=True)

    # Cold Rollback retiring [0:n_retire] + CleanRecompile on [n_retire:]
    drop_set = set(range(n_retire))
    rb_timings = apply_kkt2_cold_rollback_with_disk_timing(bb, layers, w0_all, st_full, drop_set, dev, dtype)
    if is_cf:
        kkt_rb = eval_multicounterfact(model, tok, cases, wiki_ppl_seqs, dev)
    else:
        kkt_rb, _ = eval_zsre(model, tok, cases, wiki_ppl_seqs, dev, w0_loc_preds=w0_loc)

    clean_res = None
    clean_compile_s = None
    if run_clean_recompile:
        _reset_w0()
        st_clean = compile_kkt2_public_multitoken(
            model, tok, harness, bb, layers, w0_all, A_head, head_bias, final_eps, ov_waves, c_inv_map, items[n_retire:], dev, dtype,
            use_last_layer_multitoken=(not is_cf),
        )
        clean_compile_s = st_clean["compile_s"]
        if is_cf:
            clean_res = eval_multicounterfact(model, tok, cases, wiki_ppl_seqs, dev)
        else:
            clean_res, _ = eval_zsre(model, tok, cases, wiki_ppl_seqs, dev, w0_loc_preds=w0_loc)

    # Strict F = {i : W0_fails_i AND Full_succeeds_i} rollback accounting
    if is_cf:
        w0_ok, full_ok, rb_ok = w0_res["_es_flags"], kkt_full["_es_flags"], kkt_rb["_es_flags"]
        cl_ok = clean_res["_es_flags"] if clean_res else None
    else:
        w0_ok = [bool(x) for x in w0_res["_gen_flags"]]
        full_ok = [bool(x) for x in kkt_full["_gen_flags"]]
        rb_ok = [bool(x) for x in kkt_rb["_gen_flags"]]
        cl_ok = [bool(x) for x in clean_res["_gen_flags"]] if clean_res else None

    F_ret = [i for i in range(n_retire) if (not w0_ok[i]) and full_ok[i]]
    F_keep = [i for i in range(n_retire, len(cases)) if (not w0_ok[i]) and full_ok[i]]
    f_ret_suppressed = sum(1 for i in F_ret if not rb_ok[i])
    f_keep_survived = sum(1 for i in F_keep if rb_ok[i])
    rb_block: dict[str, Any] = {
        **rb_timings,
        "clean_recompile_s": clean_compile_s,
        "speedup_compute_vs_clean": round((clean_compile_s * 1000.0) / max(0.01, rb_timings["compute_ms"]), 1) if clean_compile_s else None,
        "speedup_disk_vs_clean": round((clean_compile_s * 1000.0) / max(0.01, rb_timings["disk_roundtrip_ms"]), 1) if clean_compile_s else None,
        "fired_cohort_retired_n": len(F_ret),
        "fired_cohort_retained_n": len(F_keep),
        "fired_retired_suppressed": f"{f_ret_suppressed}/{len(F_ret)}" if F_ret else "N/A",
        "fired_retired_suppressed_pct": round(100.0 * f_ret_suppressed / len(F_ret), 2) if F_ret else None,
        "fired_retained_survival": f"{f_keep_survived}/{len(F_keep)}" if F_keep else "N/A",
        "fired_retained_survival_pct": round(100.0 * f_keep_survived / len(F_keep), 2) if F_keep else None,
        "post_rollback_metrics": _strip_private(kkt_rb),
        "clean_recompile_metrics": _strip_private(clean_res) if clean_res else None,
        "rollback_vs_clean_agree_pct": round(100.0 * sum(int(rb_ok[i] == cl_ok[i]) for i in range(len(cases))) / len(cases), 2) if cl_ok else None,
    }
    if not is_cf:
        rb_block["retired_mean_es_tf_pct"] = round(100.0 * sum(kkt_rb["_es_accs"][:n_retire]) / max(1, n_retire), 2)
        rb_block["retained_mean_es_tf_pct"] = round(100.0 * sum(kkt_rb["_es_accs"][n_retire:]) / max(1, len(cases) - n_retire), 2)
    blk["four_state_rollback"] = rb_block
    checkpoint_cb(blk)
    print(f"  [{ds_name} N={len(cases)} | 4-STATE ROLLBACK] compute={rb_timings['compute_ms']}ms disk={rb_timings['disk_roundtrip_ms']}ms | fired_ret_sup={rb_block['fired_retired_suppressed']} | fired_surv={rb_block['fired_retained_survival']} | agree_clean={rb_block['rollback_vs_clean_agree_pct']}%", flush=True)

    # Arms 2 & 3: Canonical Subject-Position MEMIT & AlphaEdit (separately disclosed gradient-optimized comparators!)
    _reset_w0()
    dw_memit, dw_ae, bl_diag = compile_canonical_memit_and_alphaedit_subject_pos(
        model, tok, bb, layers, w0_all, items, memit_layers, wiki_pres_seqs, dev, dtype
    )
    for bname, dw_map, c_sec in [
        ("MEMIT_Canonical_GradOpt", dw_memit, bl_diag["memit_total_s"]),
        ("AlphaEdit_Canonical_GradOpt", dw_ae, bl_diag["alphaedit_total_s"]),
    ]:
        _reset_w0()
        with torch.inference_mode():
            for li, dw in dw_map.items():
                bb.get_ffn_proj(layers[li]).weight.copy_((w0_all[li].float() + torch.from_numpy(dw).float()).to(dev, dtype=dtype))
        if is_cf:
            bm = eval_multicounterfact(model, tok, cases, wiki_ppl_seqs, dev)
        else:
            bm, _ = eval_zsre(model, tok, cases, wiki_ppl_seqs, dev, w0_loc_preds=w0_loc)
        blk["arms"][bname] = {
            **_strip_private(bm),
            "compile_s": c_sec,
            "uses_gradient_target_opt": True,
            "edit_layers": bl_diag["edit_layers"],
        }
        # Subject-clustered paired bootstrap vs KKT2_ZeroBackprop
        if is_cf:
            cids = [str(c["requested_rewrite"]["subject"]) for c in cases]
            blk.setdefault("paired_vs_kkt2", {})[bname] = {
                "efficacy_prob": subject_clustered_paired_bootstrap([float(x) for x in kkt_full["_es_flags"]], [float(x) for x in bm["_es_flags"]], cids),
                "paraphrase_prob": subject_clustered_paired_bootstrap(kkt_full["_ps_by_case"], bm["_ps_by_case"], cids),
                "neighborhood_prob": subject_clustered_paired_bootstrap(kkt_full["_ns_by_case"], bm["_ns_by_case"], cids),
            }
        else:
            cids = [str(c["subject"]) for c in cases]
            blk.setdefault("paired_vs_kkt2", {})[bname] = {
                "efficacy_tf_tok_acc": subject_clustered_paired_bootstrap(kkt_full["_es_accs"], bm["_es_accs"], cids),
                "rephrase_tf_tok_acc": subject_clustered_paired_bootstrap(kkt_full["_ps_accs"], bm["_ps_accs"], cids),
                "locality_w0_tf_acc": subject_clustered_paired_bootstrap(kkt_full["_loc_accs"], bm["_loc_accs"], cids),
                "efficacy_free_gen": subject_clustered_paired_bootstrap([float(x) for x in kkt_full["_gen_flags"]], [float(x) for x in bm["_gen_flags"]], cids),
            }
        checkpoint_cb(blk)
        print(f"  [{ds_name} N={len(cases)} | {bname} ({c_sec}s)] {_strip_private(bm)}", flush=True)

    _reset_w0()
    return blk


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase-2 External Unfiltered Multi-Token Benchmark (MultiCounterFact + zsRE).")
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--n-pilot", type=int, default=64, help="Timed feasibility pilot size (0 to skip)")
    ap.add_argument("--n-confirm", type=int, default=256, help="Confirmatory simultaneous edit count")
    ap.add_argument("--n-retire", type=int, default=64, help="Retired edits in 4-state cold rollback")
    ap.add_argument("--max-confirm-s", type=float, default=9600.0, help="Hard projected wall-time gate (s) from pilot * 1.30")
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/gfn_public_data"))
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "benchmarks/results/kkt2/kkt2_phase2_public_n256_qwen7b.json")
    ap.add_argument("--local-only", action="store_true")
    args = ap.parse_args()

    t_global = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    dtype = torch.bfloat16
    gpu_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else dev.type

    cf_all = _load_or_fetch_json(args.cache_dir, "multi_counterfact.json", COUNTERFACT_URL)
    zs_all = _load_or_fetch_json(args.cache_dir, "zsre_mend_eval.json", ZSRE_URL)

    model, tok, dev = load_causal_lm(args.model, dtype=dtype, dev=dev, local_only=args.local_only)
    bb = discover_backbone(model)
    layers = bb.get_layers(model)
    ffn_rel = bb.ffn_rel_path
    A_head, head_bias, final_eps = probe_universal_head(model)
    harness = DirectChatHarness(tok, model, model_id=args.model)
    L_last = len(layers) - 1
    memit_layers = [round(0.16 * len(layers)) + i for i in range(5)]

    # Strictly generic synthetic OV probes (ZERO cross-benchmark leakage!)
    gen_probes = [
        ("The headquarters of AcmeCorp is in", "AcmeCorp", tok.encode(" Tokyo", add_special_tokens=False)[0], tok.encode(" Paris", add_special_tokens=False)[0]),
        ("The founder of ZyphraLab is", "ZyphraLab", tok.encode(" Alice", add_special_tokens=False)[0], tok.encode(" John", add_special_tokens=False)[0]),
        ("The language spoken in Solaria is", "Solaria", tok.encode(" Spanish", add_special_tokens=False)[0], tok.encode(" English", add_special_tokens=False)[0]),
        ("The capital of Veridia is", "Veridia", tok.encode(" Rome", add_special_tokens=False)[0], tok.encode(" London", add_special_tokens=False)[0]),
    ]
    ov_waves = _discover_top_ov_layers(model, tok, layers, ffn_rel, A_head, gen_probes, dev, top_k=2)
    touched = sorted({le for le, _, _, _ in ov_waves} | {L_last} | set(memit_layers))
    w0_all = {li: bb.get_ffn_proj(layers[li]).weight.detach().float().cpu().clone() for li in touched}
    c_inv_map = build_clean_book_c_inv(model, tok, harness, layers, ffn_rel, sorted({le for le, _, _, _ in ov_waves} | {L_last}))
    wiki_pres_seqs = [tok.encode(t, add_special_tokens=True) for t in WIKI_SHIELD_CORPUS[:16]]
    wiki_ppl_seqs = [tok.encode(t, add_special_tokens=True) for t in WIKI_SHIELD_CORPUS[16:32]]

    payload: dict[str, Any] = {
        "gfn_version": __version__,
        "model_id": args.model,
        "gpu": gpu_name,
        "zero_backprop_gate_g0_kkt2": True,
        "comparators_gradient_opt_disclosed": True,
        "ov_waves_generic_synthetic": [(le, la) for le, la, _, _ in ov_waves],
        "memit_alphaedit_layers": memit_layers,
        "pilot": {},
        "confirmatory": {},
    }
    _flush_json(args.out, payload)

    # Mandatory timed feasibility pilot (timing & memory only on disjoint slice [1000 : 1000 + n_pilot])
    if args.n_pilot > 0:
        t_p0 = time.perf_counter()
        print(f"\n=== TIMED FEASIBILITY PILOT (N={args.n_pilot}, disjoint slice [1000:{1000+args.n_pilot}]) ===", flush=True)
        run_dataset_block(
            "zsre", zs_all[1000 : 1000 + args.n_pilot], max(8, args.n_pilot // 4),
            model, tok, harness, bb, layers, w0_all, A_head, head_bias, final_eps, ov_waves, c_inv_map,
            memit_layers, wiki_pres_seqs, wiki_ppl_seqs, dev, dtype,
            checkpoint_cb=lambda b: (payload["pilot"].__setitem__("zsre_pilot", b), _flush_json(args.out, payload)),
            run_clean_recompile=False,
        )
        pilot_s = round(time.perf_counter() - t_p0, 2)
        proj_confirm_s = round(1.30 * pilot_s * (float(args.n_confirm) / max(1, args.n_pilot)) * 2.2, 1)
        peak_vram_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev.type == "cuda" else 0.0
        payload["pilot"]["timing_summary"] = {
            "n_pilot": args.n_pilot,
            "pilot_wall_s": pilot_s,
            "projected_confirm_wall_s_with_1p3x": proj_confirm_s,
            "peak_vram_gb": peak_vram_gb,
            "gate_max_s": args.max_confirm_s,
            "passed_timing_gate": proj_confirm_s <= args.max_confirm_s,
        }
        _flush_json(args.out, payload)
        print(f"  [PILOT GATE] wall={pilot_s}s | projected_256_both_with_1.3x={proj_confirm_s}s (max={args.max_confirm_s}s) | peak_vram={peak_vram_gb}GB", flush=True)
        if proj_confirm_s > args.max_confirm_s:
            print("  [PILOT GATE EXCEEDED] Stopping cleanly before N=256 to protect budget!", flush=True)
            return

    # Confirmatory N=256 on frozen unfiltered [0:N]
    for ds_name, ds_src in (("multicounterfact", cf_all), ("zsre", zs_all)):
        print(f"\n=== CONFIRMATORY {ds_name.upper()} N={args.n_confirm} (UNFILTERED [0:{args.n_confirm}], RETIRE {args.n_retire}) ===", flush=True)
        run_dataset_block(
            ds_name, ds_src[: args.n_confirm], args.n_retire,
            model, tok, harness, bb, layers, w0_all, A_head, head_bias, final_eps, ov_waves, c_inv_map,
            memit_layers, wiki_pres_seqs, wiki_ppl_seqs, dev, dtype,
            checkpoint_cb=lambda b, _dn=ds_name: (payload["confirmatory"].__setitem__(_dn, b), _flush_json(args.out, payload)),
            run_clean_recompile=True,
        )
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    payload["total_wall_s"] = round(time.perf_counter() - t_global, 2)
    _flush_json(args.out, payload)
    print(f"\nDONE! Total wall={payload['total_wall_s']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
