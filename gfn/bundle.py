"""Self-Contained Cold Commit Ledger, Standard PEFT Exporter, & Multi-Layer Cold Blame (`gfn.bundle`).

Separates:
  1. The authoritative management ledger (`gfn_ledger.npz` + `gfn_manifest.json`) storing canonical
     unscaled float64 factors `(F, W)`, coefficients `alpha`, per-stage QP caches (`Q_pure`, `H_final_inv`,
     `C_pos/b_pos/C_neg/b_neg`, frozen penalties, tombstones), and SHA-256 integrity digests so even
     inactive (`alpha = 0`) atoms retain exact factor directions and can reactivate upon KKT rollback.
  2. The derived Hugging Face `PEFT` / `vLLM` serving artifact (`adapter_config.json` +
     `adapter_model.safetensors`) with `lora_A = W^T`, `lora_B = F @ diag(alpha)`, uniform rank padding
     `lora_alpha / r = 1.0`, `use_rslora = False`, requiring zero runtime routing logic at inference time.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from gfn.harness import (
    DirectChatHarness,
    discover_layer_ffn_rel_path,
    enable_full_graph_input_grads,
    greedy_generate_with_ids,
    strip_special_suffix,
)
from gfn.kkt import rollback_asymmetric_hinge_qp
from gfn.subspace import safe_matmul


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class BaseCheckpointDriftError(ValueError):
    """The live checkpoint cannot be verified against the bundle's base."""


def base_checkpoint_digest(model: Any, tok: Any) -> str:
    """Hash all loaded model tensors and tokenizer semantics using the v1 canonical format."""
    h = hashlib.sha256(b"neurogit-gfn-base-v1\0")

    def record(data: bytes) -> None:
        h.update(len(data).to_bytes(8, "big"))
        h.update(data)

    for name, tensor in sorted(model.state_dict().items()):
        record(name.encode("utf-8"))
        record(str(tensor.dtype).encode("ascii"))
        record(json.dumps(list(tensor.shape)).encode("ascii"))
        raw = tensor.detach().contiguous().reshape(-1).view(torch.uint8)
        record(raw.numel().to_bytes(8, "big"))
        for chunk in raw.split(1 << 20):
            h.update(chunk.cpu().numpy().tobytes())

    backend = getattr(tok, "backend_tokenizer", None)
    if backend is None:
        with tempfile.TemporaryDirectory(prefix="gfn_tokenizer_") as tmp:
            for path in sorted(tok.save_vocabulary(tmp)):
                record(Path(path).name.encode("utf-8"))
                record(Path(path).read_bytes())
    config = model.config.to_dict() if hasattr(model, "config") else {}
    for key in ("_name_or_path", "_commit_hash", "transformers_version"):
        config.pop(key, None)
    tokenizer_config = dict(getattr(tok, "init_kwargs", {}))
    for key in ("name_or_path", "tokenizer_file", "vocab_file", "merges_file"):
        tokenizer_config.pop(key, None)
    metadata = {
        "config": config,
        "tokenizer_config": tokenizer_config,
        "vocab": tok.get_vocab(),
        "backend": backend.to_str() if backend is not None else None,
        "special_tokens": tok.special_tokens_map,
        "chat_template": tok.chat_template,
        "padding_side": tok.padding_side,
        "truncation_side": tok.truncation_side,
    }
    record(json.dumps(metadata, sort_keys=True, ensure_ascii=False, default=str, separators=(",", ":")).encode("utf-8"))
    return "sha256-v1:" + h.hexdigest()


@dataclass
class StageRecord:
    """One solved QP stage on a single physical dense FFN contraction layer."""

    stage_id: str
    layer_idx: int
    F: np.ndarray  # float64 (d_out, R) unscaled unit value directions
    W: np.ndarray  # float64 (d_in, R) unscaled unit shielded key directions
    alpha: np.ndarray  # float64 (R,) active coefficients (0 on tombstoned atoms)
    atom_rule_ids: list[str]
    atom_to_pos_rows: dict[int, list[int]]
    atom_to_neg_rows: dict[int, list[int]]
    qp_cache: dict[str, Any] | None

    def active_dw(self) -> np.ndarray:
        if self.F.shape[1] == 0:
            return np.zeros((self.F.shape[0], self.W.shape[0]), dtype=np.float64)
        return safe_matmul(self.F * self.alpha.reshape(1, -1), self.W.T)


@dataclass
class GFNBundle:
    """Self-contained NeuroGit-GFN policy bundle supporting cold subprocess KKT revert & blame."""

    model_id: str
    num_layers: int
    vocab_size: int
    rule_ids: list[str]
    stages: list[StageRecord]
    tombstoned_rule_ids: set[str] = field(default_factory=set)
    layer_schedule: dict[str, Any] = field(default_factory=dict)
    module_prefix: str = "model.layers"
    ffn_rel_path: str = ""
    base_weights_digest: str | None = None

    def check_base(self, model: Any, tok: Any, allow_base_drift: bool = False) -> None:
        if allow_base_drift:
            return
        if not self.base_weights_digest:
            raise BaseCheckpointDriftError("Bundle has no base fingerprint; recompile or use --allow-base-drift.")
        if self.base_weights_digest != base_checkpoint_digest(model, tok):
            raise BaseCheckpointDriftError("Base checkpoint or tokenizer differs from the bundle; rebase or use --allow-base-drift.")

    @property
    def active_rule_ids(self) -> list[str]:
        return [rid for rid in self.rule_ids if rid not in self.tombstoned_rule_ids]

    def edited_layers(self) -> list[int]:
        return sorted({int(st.layer_idx) for st in self.stages if st.F.shape[1] > 0})

    def materialize_weight_deltas(self) -> dict[int, np.ndarray]:
        """Sum active float64 `dW_l` across all stages targeting each physical layer."""
        dw_by_layer: dict[int, np.ndarray] = {}
        for st in self.stages:
            if st.F.shape[1] == 0:
                continue
            dw = st.active_dw()
            l_i = int(st.layer_idx)
            if l_i in dw_by_layer:
                dw_by_layer[l_i] = dw_by_layer[l_i] + dw
            else:
                dw_by_layer[l_i] = dw
        return dw_by_layer

    def install_into_model(
        self,
        layers: list[Any],
        W0_cpu_map: dict[int, torch.Tensor],
        dev: torch.device,
        dtype: torch.dtype,
    ) -> float:
        """Install active `W0 + dW` into discovered FFN contractions and return install wall time in ms."""
        t0 = time.perf_counter()
        rel = self.ffn_rel_path or discover_layer_ffn_rel_path(layers[0])
        dw_map = self.materialize_weight_deltas()
        with torch.no_grad():
            for l_i, w0_cpu in W0_cpu_map.items():
                proj_mod = layers[l_i].get_submodule(rel)
                if l_i in dw_map:
                    w_new = w0_cpu.float() + torch.from_numpy(dw_map[l_i]).float()
                    proj_mod.weight.copy_(w_new.to(dtype).to(dev))
                else:
                    proj_mod.weight.copy_(w0_cpu.to(dtype).to(dev))
            if dev.type == "cuda":
                torch.cuda.synchronize()
            elif dev.type == "mps":
                torch.mps.synchronize()
        return round(1000.0 * (time.perf_counter() - t0), 3)

    def revert_rules(
        self,
        remove_rule_ids: set[str] | list[str],
        persist_dir: Path | None = None,
        serving_dtype: torch.dtype = torch.bfloat16,
    ) -> tuple[GFNBundle, dict[str, Any]]:
        """Compute certified KKT rollback of `remove_rule_ids` (supporting cumulative sequential reverts
        and reactivation of previously zero-weight atoms) without accessing base model activations.
        """
        t0 = time.perf_counter()
        new_tombstones = set(self.tombstoned_rule_ids) | {str(r) for r in remove_rule_ids}
        unknown = new_tombstones - set(self.rule_ids)
        if unknown:
            raise ValueError(f"Unknown rule_ids requested for revert: {sorted(unknown)}")

        new_stages: list[StageRecord] = []
        all_certified = True
        reactivated_atoms = 0
        stage_certs: dict[str, Any] = {}

        for st in self.stages:
            R = int(st.F.shape[1])
            if R == 0 or st.qp_cache is None:
                new_stages.append(
                    StageRecord(
                        stage_id=st.stage_id,
                        layer_idx=st.layer_idx,
                        F=st.F.copy(),
                        W=st.W.copy(),
                        alpha=np.zeros(R, dtype=np.float64),
                        atom_rule_ids=list(st.atom_rule_ids),
                        atom_to_pos_rows={k: list(v) for k, v in st.atom_to_pos_rows.items()},
                        atom_to_neg_rows={k: list(v) for k, v in st.atom_to_neg_rows.items()},
                        qp_cache=st.qp_cache,
                    )
                )
                continue

            del_atoms = [i for i, rid in enumerate(st.atom_rule_ids) if rid in new_tombstones]
            if not del_atoms:
                a_new = st.qp_cache["alpha_full"].copy()
                c_rep = {"kkt_certified": True, "rollback_ms": 0.0}
            else:
                _, a_new, c_rep = rollback_asymmetric_hinge_qp(
                    st.qp_cache,
                    delete_atom_indices=del_atoms,
                    atom_to_pos_rows=st.atom_to_pos_rows,
                    atom_to_neg_rows=st.atom_to_neg_rows,
                )
                all_certified = all_certified and bool(c_rep.get("kkt_certified", False))

            prev_zero = (np.abs(st.alpha) <= 1e-10) & np.array([rid not in new_tombstones for rid in st.atom_rule_ids])
            now_pos = np.abs(a_new) > 1e-7
            reactivated_atoms += int(np.sum(prev_zero & now_pos))
            stage_certs[st.stage_id] = c_rep

            new_stages.append(
                StageRecord(
                    stage_id=st.stage_id,
                    layer_idx=st.layer_idx,
                    F=st.F.copy(),
                    W=st.W.copy(),
                    alpha=a_new,
                    atom_rule_ids=list(st.atom_rule_ids),
                    atom_to_pos_rows={k: list(v) for k, v in st.atom_to_pos_rows.items()},
                    atom_to_neg_rows={k: list(v) for k, v in st.atom_to_neg_rows.items()},
                    qp_cache=st.qp_cache,
                )
            )

        compute_ms = round(1000.0 * (time.perf_counter() - t0), 3)
        reverted = GFNBundle(
            model_id=self.model_id,
            num_layers=self.num_layers,
            vocab_size=self.vocab_size,
            rule_ids=list(self.rule_ids),
            stages=new_stages,
            tombstoned_rule_ids=new_tombstones,
            layer_schedule=dict(self.layer_schedule),
            module_prefix=self.module_prefix,
            ffn_rel_path=self.ffn_rel_path,
            base_weights_digest=self.base_weights_digest,
        )
        disk_ms = 0.0
        if persist_dir is not None:
            t_d = time.perf_counter()
            reverted.save(persist_dir, serving_dtype=serving_dtype)
            disk_ms = round(1000.0 * (time.perf_counter() - t_d), 3)

        report = {
            "kkt_compute_ms": compute_ms,
            "disk_persist_ms": disk_ms,
            "total_revert_ms": round(compute_ms + disk_ms, 3),
            "all_stages_kkt_certified": bool(all_certified),
            "tombstoned_rule_ids": sorted(new_tombstones),
            "active_rule_count": len(reverted.active_rule_ids),
            "reactivated_zero_atoms": int(reactivated_atoms),
            "stages": stage_certs,
        }
        return reverted, report

    def blame_prompt(
        self,
        model: Any,
        tok: Any,
        harness: DirectChatHarness,
        layers: list[Any],
        W0_cpu_map: dict[int, torch.Tensor],
        user_prompt: str,
        dev: torch.device,
        dtype: torch.dtype,
        max_new_tokens: int = 48,
    ) -> dict[str, Any]:
        """Oracle-free, multi-layer counterfactual commit-ledger `git blame`.

        Compares the greedy output of `W0` vs `W0 + dW_full` on `user_prompt` (without any oracle target
        or rule index), locates the first diverging generated token `p*`, captures `(k_l, g_l)` across all
        edited layers simultaneously, and ranks every active rule `r` by its signed multi-layer KKT
        counterfactual margin contribution `sum_l g_l^T (dW_full,l - dW_tomb(r),l) k_l`.
        """
        t0 = time.perf_counter()
        active_rids = self.active_rule_ids
        if not active_rids:
            return {"blamed_rule_id": None, "abstained": True, "reason": "no_active_rules"}

        prompt_ids = harness.encode_prompt(user_prompt)
        rel = self.ffn_rel_path or discover_layer_ffn_rel_path(layers[0])
        eff_max_new = harness.generation_max_new_tokens(max_new_tokens)

        # 1. Decode under unedited W0 (capturing exact emitted token IDs)
        with torch.no_grad():
            for l_i, w0_cpu in W0_cpu_map.items():
                layers[l_i].get_submodule(rel).weight.copy_(w0_cpu.to(dtype).to(dev))
        w0_txts, w0_id_lists = greedy_generate_with_ids(
            model, tok, [prompt_ids], harness.pad_id, harness.eos_set, dev, batch_size=1, max_new_tokens=eff_max_new
        )
        w0_ans = harness.clean_first_line(w0_txts[0]) or strip_special_suffix(w0_txts[0], special_tokens=harness.special_stop_strings)
        w0_ids = list(w0_id_lists[0])

        # 2. Decode under active bundle W0 + dW_full (capturing exact emitted token IDs)
        dw_full_map = self.materialize_weight_deltas()
        self.install_into_model(layers, W0_cpu_map, dev, dtype)
        ed_txts, ed_id_lists = greedy_generate_with_ids(
            model, tok, [prompt_ids], harness.pad_id, harness.eos_set, dev, batch_size=1, max_new_tokens=eff_max_new
        )
        ed_ans = harness.clean_first_line(ed_txts[0]) or strip_special_suffix(ed_txts[0], special_tokens=harness.special_stop_strings)
        ed_ids = list(ed_id_lists[0])

        if ed_ids == w0_ids or ed_ans == w0_ans:
            return {
                "blamed_rule_id": None,
                "abstained": True,
                "reason": "identical_to_w0",
                "w0_output": w0_ans,
                "edited_output": ed_ans,
                "blame_ms": round(1000.0 * (time.perf_counter() - t0), 2),
            }

        # When reasoning is active, if reasoning itself shifted before the visible answer, anchor blame
        # on the visible post-reasoning divergence when available; otherwise use first diverging token.
        prefix_seq: list[int] | None = None
        ed_tok = 0
        w0_tok = 0
        div_off = 0
        if harness.is_thinking_active() and harness.reasoning_spec is not None:
            ed_pfx = harness.split_generated_reasoning_prefix_ids(prompt_ids, ed_ids)
            if ed_pfx is not None:
                ed_vis_ids = (prompt_ids + ed_ids)[len(ed_pfx) :]
                w0_vis_ids = [int(x) for x in tok.encode(w0_ans, add_special_tokens=False)] + [harness.turn_end_id]
                v_off = 0
                v_lim = min(len(ed_vis_ids), len(w0_vis_ids))
                while v_off < v_lim and ed_vis_ids[v_off] == w0_vis_ids[v_off]:
                    v_off += 1
                if v_off < len(ed_vis_ids) and v_off < len(w0_vis_ids):
                    prefix_seq = ed_pfx + ed_vis_ids[:v_off]
                    ed_tok = int(ed_vis_ids[v_off])
                    w0_tok = int(w0_vis_ids[v_off])
                    div_off = (len(ed_pfx) - len(prompt_ids)) + v_off

        if prefix_seq is None:
            if not ed_ids:
                ed_ids = [harness.turn_end_id]
            if not w0_ids:
                w0_ids = [harness.turn_end_id]
            div_off = 0
            lim = min(len(ed_ids), len(w0_ids))
            while div_off < lim and ed_ids[div_off] == w0_ids[div_off]:
                div_off += 1
            if div_off >= len(ed_ids):
                ed_ids = ed_ids + [harness.turn_end_id]
            if div_off >= len(w0_ids):
                w0_ids = w0_ids + [harness.turn_end_id]
            prefix_seq = prompt_ids + ed_ids[:div_off]
            ed_tok = int(ed_ids[div_off])
            w0_tok = int(w0_ids[div_off])

        # 3. Capture (k_l, g_l) at `prefix_seq` across all edited layers in one unsevered forward/backward pass
        ed_layers = sorted(dw_full_map.keys())
        k_by_l: dict[int, np.ndarray] = {}
        g_by_l: dict[int, np.ndarray] = {}
        hooks = []
        for l_i in ed_layers:
            dp = layers[l_i].get_submodule(rel)
            hooks.append(
                dp.register_forward_pre_hook(
                    lambda _m, inp, _li=l_i: k_by_l.__setitem__(_li, inp[0][0, -1].detach().float().cpu().numpy().astype(np.float64))
                )
            )

            def _post(_m: Any, _inp: Any, out: Any, _li: int = l_i) -> Any:
                h = out[0] if isinstance(out, tuple) else out
                h.register_hook(
                    lambda grad, _idx=_li: g_by_l.__setitem__(
                        _idx, grad[0, -1].detach().float().cpu().numpy().astype(np.float64, copy=True)
                    )
                )
                return out

            hooks.append(dp.register_forward_hook(_post))

        try:
            with enable_full_graph_input_grads(model, layers):
                inp_t = torch.tensor([prefix_seq], dtype=torch.long, device=dev)
                logits = model(input_ids=inp_t, use_cache=False, logits_to_keep=1).logits[0, -1].float()
                margin = logits[ed_tok] - logits[w0_tok]
                margin.backward()
            del logits, margin
        finally:
            for hk in hooks:
                hk.remove()

        # 4. Score every active rule via exact multi-stage KKT downdate margin drop
        kkt_scores: dict[str, float] = {}
        for rid in active_rids:
            rev_b, _ = self.revert_rules({rid})
            dw_rev_map = rev_b.materialize_weight_deltas()
            drop = 0.0
            for l_i in ed_layers:
                dw_diff = dw_full_map[l_i] - dw_rev_map.get(l_i, np.zeros_like(dw_full_map[l_i]))
                drop += float(safe_matmul(g_by_l[l_i], safe_matmul(dw_diff, k_by_l[l_i])))
            kkt_scores[rid] = round(drop, 6)

        ranked = sorted(kkt_scores.items(), key=lambda kv: kv[1], reverse=True)
        top_rid = ranked[0][0]
        return {
            "blamed_rule_id": top_rid,
            "abstained": False,
            "divergence_token_offset": int(div_off),
            "w0_output": w0_ans,
            "edited_output": ed_ans,
            "scores_by_rule": kkt_scores,
            "top3": ranked[:3],
            "blame_ms": round(1000.0 * (time.perf_counter() - t0), 2),
        }

    def save(self, bundle_dir: Path, serving_dtype: torch.dtype = torch.bfloat16) -> dict[str, int]:
        """Atomically persist both the standard PEFT `.safetensors` adapter and the cold KKT ledger."""
        if not self.ffn_rel_path:
            raise ValueError("GFNBundle.save requires discovered `ffn_rel_path` on the bundle.")
        rel = self.ffn_rel_path
        target_leaf = rel.split(".")[-1]
        bdir = Path(bundle_dir)
        bdir.mkdir(parents=True, exist_ok=True)

        # Group active/all stage factors by physical layer for standard PEFT export (A = W^T, B = F @ diag(alpha))
        by_layer_A: dict[int, list[np.ndarray]] = {}
        by_layer_B: dict[int, list[np.ndarray]] = {}
        for st in self.stages:
            if st.F.shape[1] == 0:
                continue
            l_i = int(st.layer_idx)
            by_layer_A.setdefault(l_i, []).append(st.W.T)
            by_layer_B.setdefault(l_i, []).append(st.F * st.alpha.reshape(1, -1))

        edited_ls = sorted(by_layer_A.keys())
        max_rank = max(( sum(a.shape[0] for a in by_layer_A[l_i]) for l_i in edited_ls ), default=1)
        max_rank = max(1, int(max_rank))

        peft_tensors: dict[str, torch.Tensor] = {}
        for l_i in edited_ls:
            A_cat = np.vstack(by_layer_A[l_i])  # (R_l, d_in)
            B_cat = np.hstack(by_layer_B[l_i])  # (d_out, R_l)
            r_l, d_in = A_cat.shape
            d_out = B_cat.shape[0]
            A_pad = np.zeros((max_rank, d_in), dtype=np.float32)
            B_pad = np.zeros((d_out, max_rank), dtype=np.float32)
            A_pad[:r_l, :] = A_cat.astype(np.float32)
            B_pad[:, :r_l] = B_cat.astype(np.float32)
            pfx = f"base_model.model.{self.module_prefix}.{l_i}.{rel}"
            peft_tensors[f"{pfx}.lora_A.weight"] = torch.from_numpy(A_pad).to(serving_dtype).contiguous()
            peft_tensors[f"{pfx}.lora_B.weight"] = torch.from_numpy(B_pad).to(serving_dtype).contiguous()

        if not peft_tensors:
            empty_pfx = f"base_model.model.{self.module_prefix}.0.{rel}"
            peft_tensors[f"{empty_pfx}.lora_A.weight"] = torch.zeros((1, 1), dtype=serving_dtype)
            peft_tensors[f"{empty_pfx}.lora_B.weight"] = torch.zeros((1, 1), dtype=serving_dtype)

        st_tmp = bdir / "adapter_model.safetensors.staging"
        st_final = bdir / "adapter_model.safetensors"
        save_file(peft_tensors, str(st_tmp))
        os.replace(st_tmp, st_final)

        peft_cfg = {
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "base_model_name_or_path": self.model_id,
            "r": int(max_rank),
            "lora_alpha": int(max_rank),
            "lora_dropout": 0.0,
            "use_rslora": False,
            "bias": "none",
            "target_modules": [target_leaf],
            "layers_to_transform": edited_ls,
        }
        cfg_tmp = bdir / "adapter_config.json.staging"
        cfg_final = bdir / "adapter_config.json"
        cfg_tmp.write_text(json.dumps(peft_cfg, indent=2), encoding="utf-8")
        os.replace(cfg_tmp, cfg_final)

        # Save canonical unscaled float64 factors + per-stage QP caches into `gfn_ledger.npz`
        npz_arrays: dict[str, np.ndarray] = {}
        stage_metas: list[dict[str, Any]] = []
        factor_bytes = 0
        qp_bytes = 0

        for idx_s, st in enumerate(self.stages):
            k_f, k_w, k_a = f"s{idx_s}_F", f"s{idx_s}_W", f"s{idx_s}_alpha"
            npz_arrays[k_f] = np.asarray(st.F, dtype=np.float64)
            npz_arrays[k_w] = np.asarray(st.W, dtype=np.float64)
            npz_arrays[k_a] = np.asarray(st.alpha, dtype=np.float64)
            factor_bytes += int(npz_arrays[k_f].nbytes + npz_arrays[k_w].nbytes + npz_arrays[k_a].nbytes)

            has_qp = st.qp_cache is not None and int(st.F.shape[1]) > 0
            qp_meta: dict[str, Any] | None = None
            if has_qp and st.qp_cache is not None:
                qc = st.qp_cache
                for arr_name in ("C_pos", "b_pos", "alpha_full", "H_final_inv", "Q_pure"):
                    arr_v = np.asarray(qc[arr_name], dtype=np.float64)
                    npz_arrays[f"s{idx_s}_{arr_name}"] = arr_v
                    qp_bytes += int(arr_v.nbytes)
                for opt_name in ("C_neg", "b_neg", "pos_row_weights", "atom_leverages"):
                    if qc.get(opt_name) is not None:
                        arr_o = np.asarray(qc[opt_name], dtype=np.float64)
                        npz_arrays[f"s{idx_s}_{opt_name}"] = arr_o
                        qp_bytes += int(arr_o.nbytes)
                qp_meta = {
                    "num_atoms": int(qc.get("num_atoms", st.F.shape[1])),
                    "eta_q": float(qc["eta_q"]),
                    "frozen_es": float(qc["frozen_es"]),
                    "rho_neg_mult": float(qc["rho_neg_mult"]),
                    "non_negative": bool(qc["non_negative"]),
                    "max_rel_fro": qc["max_rel_fro"],
                    "w0_f_norm": float(qc["w0_f_norm"]),
                    "dual_mu": float(qc["dual_mu"]),
                    "has_c_neg": qc.get("C_neg") is not None,
                    "has_pos_row_weights": qc.get("pos_row_weights") is not None,
                    "has_atom_leverages": qc.get("atom_leverages") is not None,
                }

            stage_metas.append(
                {
                    "idx": idx_s,
                    "stage_id": st.stage_id,
                    "layer_idx": int(st.layer_idx),
                    "atom_rule_ids": list(st.atom_rule_ids),
                    "atom_to_pos_rows": {str(k): [int(x) for x in v] for k, v in st.atom_to_pos_rows.items()},
                    "atom_to_neg_rows": {str(k): [int(x) for x in v] for k, v in st.atom_to_neg_rows.items()},
                    "qp_meta": qp_meta,
                }
            )

        led_tmp_base = bdir / "gfn_ledger_staging"
        np.savez_compressed(str(led_tmp_base), **npz_arrays)
        led_final = bdir / "gfn_ledger.npz"
        os.replace(Path(f"{led_tmp_base}.npz"), led_final)

        st_sha = sha256_file(st_final)
        led_sha = sha256_file(led_final)

        byte_report = {
            "serving_safetensors_bytes": int(st_final.stat().st_size),
            "ledger_compressed_bytes": int(led_final.stat().st_size),
            "unscaled_factor_raw_bytes": int(factor_bytes),
            "reduced_qp_raw_bytes": int(qp_bytes),
            "total_bundle_bytes": int(st_final.stat().st_size + led_final.stat().st_size + cfg_final.stat().st_size),
        }

        manifest = {
            "schema": "neurogit_gfn_bundle",
            "model_id": self.model_id,
            "base_weights_digest": self.base_weights_digest,
            "num_layers": int(self.num_layers),
            "vocab_size": int(self.vocab_size),
            "module_prefix": self.module_prefix,
            "ffn_rel_path": rel,
            "serving_dtype": str(serving_dtype).replace("torch.", ""),
            "rule_ids": list(self.rule_ids),
            "tombstoned_rule_ids": sorted(self.tombstoned_rule_ids),
            "layer_schedule": self.layer_schedule,
            "safetensors_sha256": st_sha,
            "ledger_sha256": led_sha,
            "byte_breakdown": byte_report,
            "stages": stage_metas,
        }
        man_tmp = bdir / "gfn_manifest.json.staging"
        man_final = bdir / "gfn_manifest.json"
        man_tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        os.replace(man_tmp, man_final)
        return byte_report

    @classmethod
    def load(
        cls,
        bundle_dir: Path,
        expected_model_id: str | None = None,
        expected_num_layers: int | None = None,
        expected_vocab_size: int | None = None,
    ) -> GFNBundle:
        """Load a `GFNBundle` strictly from disk, verifying cryptographic SHA-256 and model metadata."""
        bdir = Path(bundle_dir)
        man_path = bdir / "gfn_manifest.json"
        st_path = bdir / "adapter_model.safetensors"
        led_path = bdir / "gfn_ledger.npz"
        if not (man_path.exists() and st_path.exists() and led_path.exists()):
            raise FileNotFoundError(f"Incomplete GFNBundle directory: {bdir}")

        manifest = json.loads(man_path.read_text(encoding="utf-8"))
        if sha256_file(st_path) != manifest.get("safetensors_sha256"):
            raise ValueError("Integrity check failed: adapter_model.safetensors SHA-256 mismatch")
        if sha256_file(led_path) != manifest.get("ledger_sha256"):
            raise ValueError("Integrity check failed: gfn_ledger.npz SHA-256 mismatch")

        if expected_model_id is not None and manifest["model_id"] != expected_model_id:
            raise ValueError(f"Model mismatch: bundle={manifest['model_id']!r} vs expected={expected_model_id!r}")
        if expected_num_layers is not None and int(manifest["num_layers"]) != int(expected_num_layers):
            raise ValueError(f"Layer count mismatch: bundle={manifest['num_layers']} vs expected={expected_num_layers}")
        if expected_vocab_size is not None and int(manifest["vocab_size"]) != int(expected_vocab_size):
            raise ValueError(f"Vocab size mismatch: bundle={manifest['vocab_size']} vs expected={expected_vocab_size}")

        stages: list[StageRecord] = []
        with np.load(str(led_path), allow_pickle=False) as z:
            for sm in manifest["stages"]:
                idx_s = int(sm["idx"])
                F_arr = np.array(z[f"s{idx_s}_F"], dtype=np.float64, copy=True)
                W_arr = np.array(z[f"s{idx_s}_W"], dtype=np.float64, copy=True)
                a_arr = np.array(z[f"s{idx_s}_alpha"], dtype=np.float64, copy=True)
                qpm = sm.get("qp_meta")
                qp_cache: dict[str, Any] | None = None
                if qpm is not None:
                    qp_cache = {
                        "num_atoms": int(qpm["num_atoms"]),
                        "C_pos": np.array(z[f"s{idx_s}_C_pos"], dtype=np.float64, copy=True),
                        "b_pos": np.array(z[f"s{idx_s}_b_pos"], dtype=np.float64, copy=True),
                        "C_neg": np.array(z[f"s{idx_s}_C_neg"], dtype=np.float64, copy=True) if qpm["has_c_neg"] else None,
                        "b_neg": np.array(z[f"s{idx_s}_b_neg"], dtype=np.float64, copy=True) if qpm["has_c_neg"] else None,
                        "pos_row_weights": (
                            np.array(z[f"s{idx_s}_pos_row_weights"], dtype=np.float64, copy=True)
                            if qpm["has_pos_row_weights"]
                            else None
                        ),
                        "atom_leverages": (
                            np.array(z[f"s{idx_s}_atom_leverages"], dtype=np.float64, copy=True)
                            if qpm["has_atom_leverages"]
                            else None
                        ),
                        "eta_q": float(qpm["eta_q"]),
                        "frozen_es": float(qpm["frozen_es"]),
                        "rho_neg_mult": float(qpm["rho_neg_mult"]),
                        "non_negative": bool(qpm["non_negative"]),
                        "max_rel_fro": qpm["max_rel_fro"],
                        "w0_f_norm": float(qpm["w0_f_norm"]),
                        "alpha_full": np.array(z[f"s{idx_s}_alpha_full"], dtype=np.float64, copy=True),
                        "dual_mu": float(qpm["dual_mu"]),
                        "H_final_inv": np.array(z[f"s{idx_s}_H_final_inv"], dtype=np.float64, copy=True),
                        "Q_pure": np.array(z[f"s{idx_s}_Q_pure"], dtype=np.float64, copy=True),
                    }
                stages.append(
                    StageRecord(
                        stage_id=str(sm["stage_id"]),
                        layer_idx=int(sm["layer_idx"]),
                        F=F_arr,
                        W=W_arr,
                        alpha=a_arr,
                        atom_rule_ids=[str(x) for x in sm["atom_rule_ids"]],
                        atom_to_pos_rows={int(k): [int(x) for x in v] for k, v in sm["atom_to_pos_rows"].items()},
                        atom_to_neg_rows={int(k): [int(x) for x in v] for k, v in sm["atom_to_neg_rows"].items()},
                        qp_cache=qp_cache,
                    )
                )

        return cls(
            model_id=str(manifest["model_id"]),
            num_layers=int(manifest["num_layers"]),
            vocab_size=int(manifest["vocab_size"]),
            rule_ids=[str(x) for x in manifest["rule_ids"]],
            stages=stages,
            tombstoned_rule_ids={str(x) for x in manifest.get("tombstoned_rule_ids", [])},
            layer_schedule=dict(manifest.get("layer_schedule", {})),
            module_prefix=str(manifest.get("module_prefix", "model.layers")),
            ffn_rel_path=str(manifest.get("ffn_rel_path", "")),
            base_weights_digest=manifest.get("base_weights_digest"),
        )


@contextlib.contextmanager
def apply_peft_adapter_from_disk(
    layers: list[Any],
    bundle_dir: Path,
    dev: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> Iterator[dict[str, Any]]:
    """Load ONLY `adapter_config.json` + `adapter_model.safetensors` from `bundle_dir` (zero access
    to `gfn_ledger.npz`) and execute low-rank `(x @ A^T) @ B^T * (lora_alpha / r)` forward hooks in `dtype`.
    """
    bdir = Path(bundle_dir)
    cfg_path = bdir / "adapter_config.json"
    st_path = bdir / "adapter_model.safetensors"
    if not (cfg_path.exists() and st_path.exists()):
        raise FileNotFoundError(f"Missing PEFT adapter files in {bdir}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    r = max(1, int(cfg.get("r", 1)))
    lora_alpha = float(cfg.get("lora_alpha", r))
    scaling = lora_alpha / float(r)
    rel = discover_layer_ffn_rel_path(layers[0])
    tensors = load_file(str(st_path))

    hooks: list[Any] = []
    loaded_layers: list[int] = []
    for l_i in cfg.get("layers_to_transform", []):
        l_idx = int(l_i)
        sfx_a = f".{l_idx}.{rel}.lora_A.weight"
        sfx_b = f".{l_idx}.{rel}.lora_B.weight"
        k_a = next((k for k in tensors if k.endswith(sfx_a)), None)
        k_b = next((k for k in tensors if k.endswith(sfx_b)), None)
        if k_a is None or k_b is None:
            continue
        A_t = tensors[k_a].to(device=dev, dtype=dtype).contiguous()
        B_t = tensors[k_b].to(device=dev, dtype=dtype).contiguous()
        loaded_layers.append(l_idx)

        def _lora_hook(_m: Any, inp: Any, out: Any, _A: torch.Tensor = A_t, _B: torch.Tensor = B_t, _s: float = scaling) -> Any:
            x = inp[0].to(_A.dtype)
            delta = torch.matmul(torch.matmul(x, _A.transpose(0, 1)), _B.transpose(0, 1))
            if _s != 1.0:
                delta = delta * _s
            if isinstance(out, tuple):
                return (out[0] + delta.to(out[0].dtype),) + out[1:]
            return out + delta.to(out.dtype)

        hooks.append(layers[l_idx].get_submodule(rel).register_forward_hook(_lora_hook))

    meta = {
        "bundle_dir": str(bdir),
        "safetensors_sha256": sha256_file(st_path),
        "rank": r,
        "scaling": scaling,
        "loaded_layers": loaded_layers,
        "serving_dtype": str(dtype).replace("torch.", ""),
    }
    try:
        yield meta
    finally:
        for hk in hooks:
            hk.remove()


def export_merged_model_dir(
    model: Any,
    tok: Any,
    layers: list[Any],
    W0_cpu_map: dict[int, torch.Tensor],
    bundle_dir: Path,
    out_dir: Path,
    dev: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    allow_base_drift: bool = False,
) -> dict[str, Any]:
    """Export a standalone merged `.safetensors` CausalLM checkpoint (for GGUF conversion
    or full-model import) while restoring `model` weights cleanly to `W0_cpu_map`.
    """
    bdir = Path(bundle_dir)
    odir = Path(out_dir)
    bundle = GFNBundle.load(bdir, expected_num_layers=len(layers))
    bundle.check_base(model, tok, allow_base_drift=allow_base_drift)
    rel = bundle.ffn_rel_path or discover_layer_ffn_rel_path(layers[0])
    odir.mkdir(parents=True, exist_ok=True)
    bundle.install_into_model(layers, W0_cpu_map, dev, dtype)
    try:
        model.save_pretrained(str(odir), safe_serialization=True)
        tok.save_pretrained(str(odir))
        prov = {
            "schema": "neurogit_gfn_merged_export",
            "base_model_id": bundle.model_id,
            "active_rule_ids": bundle.active_rule_ids,
            "tombstoned_rule_ids": sorted(bundle.tombstoned_rule_ids),
            "source_safetensors_sha256": sha256_file(bdir / "adapter_model.safetensors"),
            "source_ledger_sha256": sha256_file(bdir / "gfn_ledger.npz"),
        }
        (odir / "gfn_merged_provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
        return prov
    finally:
        with torch.no_grad():
            for l_i, w0_cpu in W0_cpu_map.items():
                layers[l_i].get_submodule(rel).weight.copy_(w0_cpu.to(dtype).to(dev))
