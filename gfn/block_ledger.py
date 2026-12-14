"""Content-Addressed Abelian Block-Concatenation Ledger & Stock PEFT Exporter (`gfn.block_ledger`).

Implements multi-layer, commit-local low-rank policy storage on the structurally discovered dense FFN
contraction (`discover_backbone(model).ffn_rel_path`), keeping every published `v1.0.7` KKT module
100% untouched:
  - Each `BlockCommit` is compiled independently against verified, adapter-free base weights `W0`
    and bound to a full 3-way cryptographic `base_fingerprint` (weights, config, tokenizer/template).
  - Active commits compose in canonical ASCII `commit_id` order via exact block concatenation:
        B_S = [B_1 ... B_N],   A_S = [A_1; ...; A_N]   =>   B_S @ A_S == sum_{i in S} B_i @ A_i
    in exact real arithmetic (zero re-quantization of surviving commits, bitwise identical across all
    merge orders and leave-one-out reverts).
  - `revert` / `retire` physically drops the target commit block from the canonical manifest and
    records an explicit retirement tombstone so merging a stale branch cannot resurrect retired rules.
  - Exports standard Hugging Face / stock `vLLM --enable-lora` PEFT directories (`adapter_config.json`,
    `adapter_model.safetensors`, `gfn_block_manifest.json`) with `lora_alpha == r`, `bias="none"`,
    `use_rslora=False`, and `layers_to_transform` populated for zero-custom-hook serving.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import tempfile
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

from gfn.bundle import sha256_file
from gfn.fingerprint import (
    BaseCheckpointDriftError,
    compute_base_checkpoint,
)
from gfn.harness import (
    DirectChatHarness,
    discover_backbone,
    discover_layer_ffn_rel_path,
    greedy_generate_with_ids,
    strip_special_suffix,
)

BLOCK_SCHEMA_VERSION = 2
BLOCK_ALGEBRA_NAME = "block_concat_lora"
VLLM_ALLOWED_LORA_RANKS: tuple[int, ...] = (8, 16, 32, 64, 128, 256, 320, 512)


class MergeConflictError(ValueError):
    """Raised when merging or adding commits with incompatible base bindings or conflicting logical policies."""


class BaseFingerprintMismatchError(BaseCheckpointDriftError):
    """Raised when a target base model/tokenizer/config does not match a commit or manifest fingerprint."""


def next_vllm_rank_cap(total_rank: int) -> int:
    """Return the smallest standard stock-vLLM `--max-lora-rank` bucket >= `total_rank`."""
    if total_rank <= 0:
        return 0
    for cap in VLLM_ALLOWED_LORA_RANKS:
        if total_rank <= cap:
            return cap
    raise ValueError(
        f"Composed rank {total_rank} exceeds maximum supported serving rank cap {VLLM_ALLOWED_LORA_RANKS[-1]}."
    )


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _tensor_raw_bytes(t: torch.Tensor) -> bytes:
    """Return deterministic little-endian raw bytes for any CPU/device tensor (including rank-1 bfloat16)."""
    cpu_t = t.detach().to("cpu").contiguous().reshape(-1).contiguous()
    # View 1-D contiguous tensor as uint8 so size-1 trailing dims never fail stride(-1)==1 checks.
    return cpu_t.view(torch.uint8).numpy().tobytes()


def compute_base_fingerprint(
    model: nn.Module,
    tokenizer: Any | None = None,
    model_id: str = "",
    *,
    model_dir: Path | None = None,
) -> dict[str, Any]:
    """Compute a full cryptographic 3-way fingerprint binding base weights, config, and tokenizer/template.

    Delegates to `gfn.fingerprint.compute_base_checkpoint` (`gfn-base-v1`, RFC 8785 JCS + reshard-invariant
    weights + full vocab/merges/template) and exposes both summary digests and the structured `base_checkpoint`.
    """
    bc = compute_base_checkpoint(
        model_dir=model_dir,
        model=model,
        tokenizer=tokenizer,
        model_id=model_id,
        mode="full",
    )
    weights_sha = str((bc.get("weights_full") or {}).get("digest", {}).get("sha256", ""))
    config_sha = str((bc.get("model_config") or {}).get("digest", {}).get("sha256", ""))
    tokenizer_sha = str((bc.get("tokenizer") or {}).get("digest", {}).get("sha256", ""))
    composite_payload = {
        "model_id": str(model_id),
        "weights_sha256": weights_sha,
        "config_sha256": config_sha,
        "tokenizer_sha256": tokenizer_sha,
    }
    composite_sha = hashlib.sha256(_canonical_json_bytes(composite_payload)).hexdigest()
    return {
        "model_id": str(model_id),
        "weights_sha256": weights_sha,
        "config_sha256": config_sha,
        "tokenizer_sha256": tokenizer_sha,
        "composite_sha256": composite_sha,
        "base_checkpoint": bc,
    }


def _dtype_from_name(dtype_name: str) -> torch.dtype:
    mapping = {
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
        "float16": torch.float16,
    }
    if dtype_name not in mapping:
        raise ValueError(f"Unsupported commit dtype_name={dtype_name!r}; expected one of {sorted(mapping)}")
    return mapping[dtype_name]


def _compute_commit_id(
    *,
    policy_id: str,
    base_fingerprint: dict[str, str],
    layers_attr_path: str,
    ffn_rel_path: str,
    peft_target_module: str,
    norm_topology: str,
    num_layers: int,
    rank: int,
    dtype_name: str,
    recipe_sha256: str,
    factors: dict[int, tuple[torch.Tensor, torch.Tensor]],
) -> str:
    """Compute a deterministic content-addressed SHA-256 commit ID (zero timestamps/timings included)."""
    h = hashlib.sha256()
    header = {
        "schema_version": BLOCK_SCHEMA_VERSION,
        "algebra": BLOCK_ALGEBRA_NAME,
        "policy_id": str(policy_id),
        "base_fingerprint": base_fingerprint,
        "layers_attr_path": str(layers_attr_path),
        "ffn_rel_path": str(ffn_rel_path),
        "peft_target_module": str(peft_target_module),
        "norm_topology": str(norm_topology),
        "num_layers": int(num_layers),
        "rank": int(rank),
        "dtype_name": str(dtype_name),
        "recipe_sha256": str(recipe_sha256),
    }
    h.update(_canonical_json_bytes(header))
    for li in sorted(factors.keys()):
        A, B = factors[li]
        h.update(f"|L{li}|A{tuple(A.shape)}|B{tuple(B.shape)}|".encode())
        h.update(_tensor_raw_bytes(A))
        h.update(_tensor_raw_bytes(B))
    return h.hexdigest()


@dataclass(frozen=True)
class BlockCommit:
    """Immutable, content-addressed, single-policy multi-layer low-rank commit."""

    policy_id: str
    commit_id: str
    base_fingerprint: dict[str, str]
    layers_attr_path: str
    ffn_rel_path: str
    peft_target_module: str
    norm_topology: str
    num_layers: int
    rank: int
    dtype_name: str
    recipe_sha256: str
    factors: dict[int, tuple[torch.Tensor, torch.Tensor]]  # layer_idx -> (A: [r, d_in], B: [d_out, r])
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        *,
        policy_id: str,
        base_fingerprint: dict[str, str],
        layers_attr_path: str,
        ffn_rel_path: str,
        peft_target_module: str,
        norm_topology: str,
        num_layers: int,
        rank: int,
        dtype_name: str,
        recipe_sha256: str,
        factors: dict[int, tuple[torch.Tensor, torch.Tensor]],
        diagnostics: dict[str, Any] | None = None,
    ) -> BlockCommit:
        """Canonicalize once-quantized factor tensors, validate shapes, and assign content-addressed `commit_id`."""
        dt = _dtype_from_name(dtype_name)
        if not factors:
            raise ValueError("BlockCommit requires non-empty per-layer factors.")
        canon: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for li in sorted(int(k) for k in factors.keys()):
            A_raw, B_raw = factors[li]
            A = A_raw.detach().to("cpu", dtype=dt).contiguous()
            B = B_raw.detach().to("cpu", dtype=dt).contiguous()
            if (
                A.ndim != 2
                or B.ndim != 2
                or A.shape[0] < 1
                or A.shape[0] > int(rank)
                or B.shape[1] != A.shape[0]
            ):
                raise ValueError(
                    f"Invalid factor shapes at layer {li}: A={tuple(A.shape)}, B={tuple(B.shape)}, rank={rank}"
                )
            canon[li] = (A, B)
        cid = _compute_commit_id(
            policy_id=policy_id,
            base_fingerprint=base_fingerprint,
            layers_attr_path=layers_attr_path,
            ffn_rel_path=ffn_rel_path,
            peft_target_module=peft_target_module,
            norm_topology=norm_topology,
            num_layers=num_layers,
            rank=rank,
            dtype_name=dtype_name,
            recipe_sha256=recipe_sha256,
            factors=canon,
        )
        return cls(
            policy_id=str(policy_id),
            commit_id=cid,
            base_fingerprint=dict(base_fingerprint),
            layers_attr_path=str(layers_attr_path),
            ffn_rel_path=str(ffn_rel_path),
            peft_target_module=str(peft_target_module),
            norm_topology=str(norm_topology),
            num_layers=int(num_layers),
            rank=int(rank),
            dtype_name=str(dtype_name),
            recipe_sha256=str(recipe_sha256),
            factors=canon,
            diagnostics=dict(diagnostics or {}),
        )

    def save_object(self, objects_dir: Path) -> Path:
        """Persist immutable commit object atomically under `objects_dir / <commit_id>`."""
        obj_dir = Path(objects_dir) / self.commit_id
        obj_dir.parent.mkdir(parents=True, exist_ok=True)
        if (obj_dir / "commit.json").exists() and (obj_dir / "factors.safetensors").exists():
            # Content-addressed object already present; verify integrity before returning.
            self.load_object(objects_dir, self.commit_id)
            return obj_dir

        tmp_dir = Path(tempfile.mkdtemp(prefix=".obj_stage_", dir=str(obj_dir.parent)))
        try:
            tensors: dict[str, torch.Tensor] = {}
            for li in sorted(self.factors.keys()):
                A, B = self.factors[li]
                tensors[f"L{li}.lora_A"] = A.contiguous()
                tensors[f"L{li}.lora_B"] = B.contiguous()
            sf_path = tmp_dir / "factors.safetensors"
            save_file(tensors, str(sf_path))
            sf_sha = sha256_file(sf_path)
            meta = {
                "schema_version": BLOCK_SCHEMA_VERSION,
                "algebra": BLOCK_ALGEBRA_NAME,
                "policy_id": self.policy_id,
                "commit_id": self.commit_id,
                "base_fingerprint": self.base_fingerprint,
                "layers_attr_path": self.layers_attr_path,
                "ffn_rel_path": self.ffn_rel_path,
                "peft_target_module": self.peft_target_module,
                "norm_topology": self.norm_topology,
                "num_layers": self.num_layers,
                "rank": self.rank,
                "dtype_name": self.dtype_name,
                "recipe_sha256": self.recipe_sha256,
                "layer_indices": sorted(self.factors.keys()),
                "factors_sha256": sf_sha,
                "diagnostics": self.diagnostics,
            }
            (tmp_dir / "commit.json").write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
            if obj_dir.exists():
                shutil.rmtree(tmp_dir)
            else:
                os.replace(tmp_dir, obj_dir)
            return obj_dir
        except Exception:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

    @classmethod
    def load_object(cls, objects_dir: Path, commit_id: str) -> BlockCommit:
        """Load and cryptographically verify a `BlockCommit` from disk (fails closed on any tamper)."""
        obj_dir = Path(objects_dir) / commit_id
        meta_path = obj_dir / "commit.json"
        sf_path = obj_dir / "factors.safetensors"
        if not (meta_path.exists() and sf_path.exists()):
            raise FileNotFoundError(f"Incomplete commit object directory: {obj_dir}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if sha256_file(sf_path) != meta.get("factors_sha256"):
            raise ValueError(f"Integrity failure: factors.safetensors SHA-256 mismatch for {commit_id}")

        raw_sd = load_file(str(sf_path))
        factors: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for li in [int(x) for x in meta["layer_indices"]]:
            ka, kb = f"L{li}.lora_A", f"L{li}.lora_B"
            if ka not in raw_sd or kb not in raw_sd:
                raise ValueError(f"Missing factor pair at layer {li} in commit {commit_id}")
            factors[li] = (raw_sd[ka].contiguous(), raw_sd[kb].contiguous())

        rebuilt = cls.create(
            policy_id=str(meta["policy_id"]),
            base_fingerprint=dict(meta["base_fingerprint"]),
            layers_attr_path=str(meta["layers_attr_path"]),
            ffn_rel_path=str(meta["ffn_rel_path"]),
            peft_target_module=str(meta["peft_target_module"]),
            norm_topology=str(meta["norm_topology"]),
            num_layers=int(meta["num_layers"]),
            rank=int(meta["rank"]),
            dtype_name=str(meta["dtype_name"]),
            recipe_sha256=str(meta["recipe_sha256"]),
            factors=factors,
            diagnostics=dict(meta.get("diagnostics") or {}),
        )
        if rebuilt.commit_id != str(commit_id) or rebuilt.commit_id != str(meta["commit_id"]):
            raise ValueError(
                f"Content-address mismatch for {commit_id}: recomputed={rebuilt.commit_id}, meta={meta['commit_id']}"
            )
        return rebuilt


@dataclass(frozen=True)
class BlockLedger:
    """Immutable algebraic commit ledger with canonical block-concat export, cold load, blame, revert, and retirement."""

    commits: dict[str, BlockCommit] = field(default_factory=dict)
    active_ids: tuple[str, ...] = field(default_factory=tuple)
    retired_ids: frozenset[str] = field(default_factory=frozenset)
    retired_policy_ids: frozenset[str] = field(default_factory=frozenset)

    def _validate_compatibility(self, commit: BlockCommit) -> None:
        if not self.commits:
            return
        ref = next(iter(self.commits.values()))
        if commit.base_fingerprint != ref.base_fingerprint:
            raise BaseFingerprintMismatchError(
                f"Commit {commit.commit_id[:12]} base_fingerprint differs from ledger base."
            )
        for attr in ("layers_attr_path", "ffn_rel_path", "peft_target_module", "num_layers", "dtype_name"):
            if getattr(commit, attr) != getattr(ref, attr):
                raise MergeConflictError(
                    f"Incompatible {attr}: commit={getattr(commit, attr)!r} vs ledger={getattr(ref, attr)!r}"
                )

    @property
    def active_rule_ids(self) -> list[str]:
        return [c.policy_id for c in self.active_commits()]

    @property
    def tombstoned_rule_ids(self) -> set[str]:
        return set(self.retired_policy_ids)

    def active_commits(self) -> list[BlockCommit]:
        """Return active commits in canonical sorted `commit_id` order."""
        return [self.commits[cid] for cid in sorted(self.active_ids)]

    def add_commit(self, commit: BlockCommit, *, replace_policy: bool = False) -> BlockLedger:
        """Add an independently compiled commit to the ledger (idempotent on identical `commit_id`)."""
        self._validate_compatibility(commit)
        if commit.commit_id in self.active_ids:
            return self
        if commit.commit_id in self.retired_ids:
            raise MergeConflictError(
                f"Commit {commit.commit_id[:12]} ({commit.policy_id}) is retired; use cherry_pick(allow_resurrect=True) explicitly."
            )
        new_active = set(self.active_ids)
        new_retired = set(self.retired_ids)
        new_retired_policies = set(self.retired_policy_ids)
        for existing in self.active_commits():
            if existing.policy_id == commit.policy_id and existing.commit_id != commit.commit_id:
                if not replace_policy:
                    raise MergeConflictError(
                        f"Policy conflict for {commit.policy_id!r}: active={existing.commit_id[:12]} vs new={commit.commit_id[:12]}"
                    )
                new_active.discard(existing.commit_id)
                new_retired.add(existing.commit_id)
        new_retired_policies.discard(commit.policy_id)
        new_commits = dict(self.commits)
        new_commits[commit.commit_id] = commit
        new_active.add(commit.commit_id)
        return BlockLedger(
            commits=new_commits,
            active_ids=tuple(sorted(new_active)),
            retired_ids=frozenset(new_retired),
            retired_policy_ids=frozenset(new_retired_policies),
        )

    def cherry_pick(self, commit: BlockCommit, *, allow_resurrect: bool = False) -> BlockLedger:
        """Cherry-pick `commit` idempotently; never doubles weight if already active."""
        self._validate_compatibility(commit)
        if commit.commit_id in self.active_ids:
            return self
        if (commit.commit_id in self.retired_ids or commit.policy_id in self.retired_policy_ids) and not allow_resurrect:
            raise MergeConflictError(f"Refusing to silently resurrect retired commit {commit.commit_id[:12]} ({commit.policy_id}).")
        new_commits = dict(self.commits)
        new_commits[commit.commit_id] = commit
        new_retired = set(self.retired_ids)
        new_retired.discard(commit.commit_id)
        new_retired_policies = set(self.retired_policy_ids)
        new_retired_policies.discard(commit.policy_id)
        for existing in self.active_commits():
            if existing.policy_id == commit.policy_id and existing.commit_id != commit.commit_id:
                raise MergeConflictError(
                    f"Cherry-pick conflict for {commit.policy_id!r}: active={existing.commit_id[:12]} vs picked={commit.commit_id[:12]}"
                )
        return BlockLedger(
            commits=new_commits,
            active_ids=tuple(sorted(set(self.active_ids) | {commit.commit_id})),
            retired_ids=frozenset(new_retired),
            retired_policy_ids=frozenset(new_retired_policies),
        )

    def revert(self, target: str, *, retire: bool = True) -> BlockLedger:
        """Revert by `commit_id` OR logical `policy_id`; physically drops block from active set."""
        matched_commits = [
            c
            for c in self.active_commits()
            if c.commit_id == target or c.policy_id == target
        ]
        if not matched_commits:
            raise KeyError(f"No active commit matches {target!r}.")
        matched_ids = {c.commit_id for c in matched_commits}
        new_active = [cid for cid in self.active_ids if cid not in matched_ids]
        new_retired = set(self.retired_ids)
        new_retired_policies = set(self.retired_policy_ids)
        if retire:
            new_retired.update(matched_ids)
            new_retired_policies.update(c.policy_id for c in matched_commits)
        return BlockLedger(
            commits=dict(self.commits),
            active_ids=tuple(sorted(new_active)),
            retired_ids=frozenset(new_retired),
            retired_policy_ids=frozenset(new_retired_policies),
        )

    def merge(self, other: BlockLedger) -> BlockLedger:
        """Commutative ledger merge honoring retirement tombstones from both branches."""
        all_commits = dict(self.commits)
        for cid, c in other.commits.items():
            if cid not in all_commits:
                if all_commits:
                    self._validate_compatibility(c)
                all_commits[cid] = c
        merged_retired = self.retired_ids | other.retired_ids
        merged_retired_policies = self.retired_policy_ids | other.retired_policy_ids
        candidate_active = {
            cid
            for cid in (set(self.active_ids) | set(other.active_ids)) - merged_retired
            if all_commits[cid].policy_id not in merged_retired_policies
        }
        by_policy: dict[str, list[str]] = {}
        for cid in sorted(candidate_active):
            pid = all_commits[cid].policy_id
            by_policy.setdefault(pid, []).append(cid)
        conflicts = {pid: cids for pid, cids in by_policy.items() if len(cids) > 1}
        if conflicts:
            raise MergeConflictError(f"Conflicting active commits for logical policies: {conflicts}")
        return BlockLedger(
            commits=all_commits,
            active_ids=tuple(sorted(candidate_active)),
            retired_ids=frozenset(merged_retired),
            retired_policy_ids=frozenset(merged_retired_policies),
        )

    def compose_factors(self, *, max_rank_cap: int = VLLM_ALLOWED_LORA_RANKS[-1]) -> tuple[dict[int, tuple[torch.Tensor, torch.Tensor]], int]:
        """Canonically concatenate active `(A_i, B_i)` blocks in sorted `commit_id` order.

        Supports both dense same-layer commits (exact bit-for-bit concat) and sparse-layer `kkt2`
        commits (unions touched layers and zero-pads lower-rank layers to uniform serving rank so
        stock `vLLM` requires zero `rank_pattern` overrides). Fails closed if rank exceeds `max_rank_cap`.
        """
        active = self.active_commits()
        if not active:
            return {}, 0
        layer_indices = sorted({li for c in active for li in c.factors.keys()})
        per_layer_raw: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for li in layer_indices:
            As = [c.factors[li][0] for c in active if li in c.factors]
            Bs = [c.factors[li][1] for c in active if li in c.factors]
            per_layer_raw[li] = (torch.cat(As, dim=0).contiguous(), torch.cat(Bs, dim=1).contiguous())

        total_rank = max(int(A.shape[0]) for A, _B in per_layer_raw.values())
        if total_rank > int(max_rank_cap):
            raise ValueError(
                f"Composed rank {total_rank} exceeds max_rank_cap={max_rank_cap}; refusing silent truncation."
            )

        composed: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for li in layer_indices:
            A_cat, B_cat = per_layer_raw[li]
            r_li = int(A_cat.shape[0])
            if r_li < total_rank:
                A_pad = torch.zeros((total_rank, int(A_cat.shape[1])), dtype=A_cat.dtype)
                B_pad = torch.zeros((int(B_cat.shape[0]), total_rank), dtype=B_cat.dtype)
                A_pad[:r_li, :] = A_cat
                B_pad[:, :r_li] = B_cat
                composed[li] = (A_pad.contiguous(), B_pad.contiguous())
            else:
                composed[li] = (A_cat, B_cat)
        return composed, int(total_rank)

    def export_peft(
        self,
        export_dir: Path,
        *,
        max_rank_cap: int = VLLM_ALLOWED_LORA_RANKS[-1],
        include_objects: bool = True,
    ) -> dict[str, Any]:
        """Atomically export a canonical stock-vLLM PEFT adapter directory + integrity manifest + cold objects.

        When `active_ids` is empty, exports a clean zero-active manifest pointing callers to bare `W0`.
        """
        out_dir = Path(export_dir)
        out_dir.parent.mkdir(parents=True, exist_ok=True)
        active = self.active_commits()
        composed, total_rank = self.compose_factors(max_rank_cap=max_rank_cap)

        tmp_dir = Path(tempfile.mkdtemp(prefix=".peft_stage_", dir=str(out_dir.parent)))
        try:
            ref = active[0] if active else (next(iter(self.commits.values())) if self.commits else None)
            if active and ref is not None:
                layer_indices = sorted(composed.keys())
                bc_ref = (ref.base_fingerprint or {}).get("base_checkpoint")
                adapter_cfg: dict[str, Any] = {
                    "peft_type": "LORA",
                    "task_type": "CAUSAL_LM",
                    "base_model_name_or_path": ref.base_fingerprint.get("model_id", ""),
                    "r": int(total_rank),
                    "lora_alpha": int(total_rank),
                    "lora_dropout": 0.0,
                    "bias": "none",
                    "use_rslora": False,
                    "fan_in_fan_out": False,
                    "inference_mode": True,
                    "target_modules": [ref.peft_target_module],
                    "layers_to_transform": layer_indices,
                }
                if isinstance(bc_ref, dict) and bc_ref.get("revision"):
                    adapter_cfg["revision"] = str(bc_ref["revision"])
                cfg_path = tmp_dir / "adapter_config.json"
                cfg_path.write_text(json.dumps(adapter_cfg, indent=2, sort_keys=True), encoding="utf-8")

                tensors: dict[str, torch.Tensor] = {}
                for li in layer_indices:
                    A_cat, B_cat = composed[li]
                    pfx = f"base_model.model.{ref.layers_attr_path}.{li}.{ref.ffn_rel_path}"
                    tensors[f"{pfx}.lora_A.weight"] = A_cat.contiguous()
                    tensors[f"{pfx}.lora_B.weight"] = B_cat.contiguous()
                sf_path = tmp_dir / "adapter_model.safetensors"
                save_file(tensors, str(sf_path))
                sf_sha = sha256_file(sf_path)
                cfg_sha = sha256_file(cfg_path)
                min_cap = next_vllm_rank_cap(total_rank)
                adapter_bytes = int(sf_path.stat().st_size)
            else:
                sf_sha = None
                cfg_sha = None
                min_cap = 0
                adapter_bytes = 0

            stored_object_ids: list[str] = []
            if include_objects and self.commits:
                obj_root = tmp_dir / "objects"
                for cid in sorted(self.commits.keys()):
                    self.commits[cid].save_object(obj_root)
                    stored_object_ids.append(cid)

            ref_bfp = dict(ref.base_fingerprint) if ref is not None else {}
            base_ckpt = ref_bfp.get("base_checkpoint")

            commit_backends = {str(c.diagnostics.get("backend", "span")) for c in active}
            ledger_backend = "kkt2" if commit_backends == {"kkt2"} else ("span-experimental" if commit_backends == {"span-experimental"} else "span")

            manifest = {
                "schema_version": BLOCK_SCHEMA_VERSION,
                "algebra": BLOCK_ALGEBRA_NAME,
                "backend": ledger_backend,
                "empty_route_to_base": len(active) == 0,
                "active_ids": [c.commit_id for c in active],
                "active_policies": [{"policy_id": c.policy_id, "commit_id": c.commit_id, "rank": c.rank} for c in active],
                "retired_ids": sorted(self.retired_ids),
                "retired_policy_ids": sorted(self.retired_policy_ids),
                "stored_object_ids": stored_object_ids,
                "total_rank": int(total_rank),
                "min_vllm_max_lora_rank": int(min_cap),
                "adapter_bytes": adapter_bytes,
                "base_fingerprint": ref_bfp,
                "base_checkpoint": base_ckpt,
                "layers_attr_path": ref.layers_attr_path if ref is not None else "",
                "ffn_rel_path": ref.ffn_rel_path if ref is not None else "",
                "peft_target_module": ref.peft_target_module if ref is not None else "",
                "norm_topology": ref.norm_topology if ref is not None else "",
                "norm_warning": (
                    "Post-norm FFN output norm mixes deltas nonlinearly; pre-norm additivity theorem does not apply."
                    if (ref is not None and ref.norm_topology not in ("", "pre_norm", "Pre_Attention_MLP_RMSNorm"))
                    else None
                ),
                "dtype_name": ref.dtype_name if ref is not None else "",
                "adapter_config_sha256": cfg_sha,
                "safetensors_sha256": sf_sha,
            }
            (tmp_dir / "gfn_block_manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
            )

            # Atomically publish ONLY ledger-owned files so unrelated files (e.g. policies.yaml) are NEVER deleted!
            out_dir.mkdir(parents=True, exist_ok=True)
            if active and ref is not None:
                os.replace(tmp_dir / "adapter_config.json", out_dir / "adapter_config.json")
                os.replace(tmp_dir / "adapter_model.safetensors", out_dir / "adapter_model.safetensors")
            else:
                (out_dir / "adapter_config.json").unlink(missing_ok=True)
                (out_dir / "adapter_model.safetensors").unlink(missing_ok=True)

            if include_objects and self.commits:
                obj_dest = out_dir / "objects"
                obj_tmp = tmp_dir / "objects"
                if obj_dest.exists():
                    obj_bak = Path(tempfile.mkdtemp(prefix=".obj_old_", dir=str(out_dir)))
                    shutil.rmtree(obj_bak)
                    os.replace(obj_dest, obj_bak)
                    try:
                        os.replace(obj_tmp, obj_dest)
                    except Exception:
                        if obj_bak.exists() and not obj_dest.exists():
                            os.replace(obj_bak, obj_dest)
                        raise
                    finally:
                        if obj_bak.exists():
                            shutil.rmtree(obj_bak, ignore_errors=True)
                else:
                    os.replace(obj_tmp, obj_dest)

            os.replace(tmp_dir / "gfn_block_manifest.json", out_dir / "gfn_block_manifest.json")
            shutil.rmtree(tmp_dir, ignore_errors=True)
            return manifest
        except Exception:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

    @classmethod
    def load(cls, export_dir: Path) -> BlockLedger:
        """Cold-load a verified `BlockLedger` strictly from `export_dir` (`gfn_block_manifest.json` + `objects/`)."""
        ed = Path(export_dir)
        man_path = ed / "gfn_block_manifest.json"
        if not man_path.exists():
            raise FileNotFoundError(f"Missing gfn_block_manifest.json in {ed}")
        manifest = json.loads(man_path.read_text(encoding="utf-8"))
        if int(manifest.get("schema_version", 0)) != BLOCK_SCHEMA_VERSION or manifest.get("algebra") != BLOCK_ALGEBRA_NAME:
            raise ValueError(f"Unsupported block ledger manifest in {ed}: {manifest.get('algebra')!r}")

        if not manifest.get("empty_route_to_base"):
            cfg_path = ed / "adapter_config.json"
            sf_path = ed / "adapter_model.safetensors"
            if not (cfg_path.exists() and sf_path.exists()):
                raise FileNotFoundError(f"Missing PEFT adapter files in {ed}")
            if sha256_file(cfg_path) != manifest.get("adapter_config_sha256"):
                raise ValueError("Integrity check failed: adapter_config.json SHA-256 mismatch.")
            if sha256_file(sf_path) != manifest.get("safetensors_sha256"):
                raise ValueError("Integrity check failed: adapter_model.safetensors SHA-256 mismatch.")

        obj_root = ed / "objects"
        active_ids = [str(x) for x in manifest.get("active_ids", [])]
        retired_ids = {str(x) for x in manifest.get("retired_ids", [])}
        retired_policy_ids = {str(x) for x in manifest.get("retired_policy_ids", [])}
        stored_ids = [str(x) for x in manifest.get("stored_object_ids", [])]
        all_to_load = sorted(set(active_ids) | set(stored_ids))
        commits: dict[str, BlockCommit] = {}
        for cid in all_to_load:
            if (obj_root / cid / "commit.json").exists():
                commits[cid] = BlockCommit.load_object(obj_root, cid)
            elif cid in active_ids:
                raise FileNotFoundError(
                    f"Missing commit object {cid} under {obj_root}; cannot perform cold revert/blame."
                )
        return cls(
            commits=commits,
            active_ids=tuple(sorted(active_ids)),
            retired_ids=frozenset(retired_ids),
            retired_policy_ids=frozenset(retired_policy_ids),
        )

    def install_into_model(
        self,
        layers: list[Any],
        w0_cpu_map: dict[int, torch.Tensor],
        dev: torch.device,
        dtype: torch.dtype,
        ffn_rel_path: str = "",
    ) -> float:
        """Install `W0 + sum_i B_i A_i` (or restore clean `W0` when empty) and return wall time in ms."""
        t0 = time.perf_counter()
        active = self.active_commits()
        composed, _ = self.compose_factors()
        rel = (
            ffn_rel_path
            or (active[0].ffn_rel_path if active else "")
            or (next(iter(self.commits.values())).ffn_rel_path if self.commits else "")
            or (discover_layer_ffn_rel_path(layers[0]) if layers else "")
        )
        with torch.no_grad():
            for l_i, w0_cpu in w0_cpu_map.items():
                if not rel:
                    continue
                proj_mod = layers[l_i].get_submodule(rel)
                if l_i in composed:
                    A_cat, B_cat = composed[l_i]
                    dw = torch.matmul(B_cat.float(), A_cat.float())
                    proj_mod.weight.copy_((w0_cpu.float() + dw).to(dtype).to(dev))
                else:
                    proj_mod.weight.copy_(w0_cpu.to(dtype).to(dev))
            if dev.type == "cuda":
                torch.cuda.synchronize()
            elif dev.type == "mps":
                torch.mps.synchronize()
        return round(1000.0 * (time.perf_counter() - t0), 3)

    def blame_prompt(
        self,
        model: nn.Module,
        tok: Any,
        harness: DirectChatHarness,
        layers: list[Any],
        w0_cpu_map: dict[int, torch.Tensor],
        user_prompt: str,
        dev: torch.device,
        dtype: torch.dtype,
        max_new_tokens: int = 48,
        prompt_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        """Oracle-free, multi-layer zero-backprop counterfactual block-commit `git blame`.

        Compares greedy output of untouched `W0` vs active block adapter `W0 + sum_i B_i A_i`, locates the
        first diverging emitted token `p*`, and ranks each active `BlockCommit` by its exact batched
        forward counterfactual margin drop `m(full) - m(full \\ {c})` strictly inside `torch.inference_mode()`.
        """
        t0 = time.perf_counter()
        active = self.active_commits()
        if not active:
            return {"blamed_rule_id": None, "abstained": True, "reason": "no_active_commits"}

        rel = active[0].ffn_rel_path
        eff_prompt_ids = list(prompt_ids) if prompt_ids is not None else harness.encode_prompt(user_prompt)
        eff_max_new = harness.generation_max_new_tokens(max_new_tokens)

        with torch.no_grad():
            for l_i, w0_cpu in w0_cpu_map.items():
                layers[l_i].get_submodule(rel).weight.copy_(w0_cpu.to(dtype).to(dev))
        w0_txts, w0_id_lists = greedy_generate_with_ids(
            model, tok, [eff_prompt_ids], harness.pad_id, harness.eos_set, dev, batch_size=1, max_new_tokens=eff_max_new
        )
        w0_ans = harness.clean_first_line(w0_txts[0]) or strip_special_suffix(w0_txts[0], special_tokens=harness.special_stop_strings)
        w0_ids = list(w0_id_lists[0])

        self.install_into_model(layers, w0_cpu_map, dev, dtype)
        ed_txts, ed_id_lists = greedy_generate_with_ids(
            model, tok, [eff_prompt_ids], harness.pad_id, harness.eos_set, dev, batch_size=1, max_new_tokens=eff_max_new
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

        prefix_seq: list[int] | None = None
        ed_tok = 0
        w0_tok = 0
        div_off = 0
        if harness.is_thinking_active() and harness.reasoning_spec is not None:
            ed_pfx = harness.split_generated_reasoning_prefix_ids(eff_prompt_ids, ed_ids)
            if ed_pfx is not None:
                ed_vis_ids = (eff_prompt_ids + ed_ids)[len(ed_pfx) :]
                w0_vis_ids = [int(x) for x in tok.encode(w0_ans, add_special_tokens=False)] + [harness.turn_end_id]
                v_off = 0
                v_lim = min(len(ed_vis_ids), len(w0_vis_ids))
                while v_off < v_lim and ed_vis_ids[v_off] == w0_vis_ids[v_off]:
                    v_off += 1
                if v_off < len(ed_vis_ids) and v_off < len(w0_vis_ids):
                    prefix_seq = ed_pfx + ed_vis_ids[:v_off]
                    ed_tok = int(ed_vis_ids[v_off])
                    w0_tok = int(w0_vis_ids[v_off])
                    div_off = (len(ed_pfx) - len(eff_prompt_ids)) + v_off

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
            prefix_seq = eff_prompt_ids + ed_ids[:div_off]
            ed_tok = int(ed_ids[div_off])
            w0_tok = int(w0_ids[div_off])

        ed_layers = sorted({li for c in active for li in c.factors.keys()})
        k_by_l: dict[int, torch.Tensor] = {}
        hooks: list[Any] = []
        for l_i in ed_layers:
            dp = layers[l_i].get_submodule(rel)

            def _mk_pre(_li: int):
                def _pre(_m: Any, inp: Any) -> None:
                    k_by_l[_li] = inp[0][0, -1].detach().float().cpu().to(torch.float64)

                return _pre

            hooks.append(dp.register_forward_pre_hook(_mk_pre(l_i)))

        inp_1 = torch.tensor([prefix_seq], dtype=torch.long, device=dev)
        try:
            with torch.inference_mode():
                z_full = model(input_ids=inp_1, use_cache=False).logits[0, -1].float().cpu()
        finally:
            for hk in hooks:
                hk.remove()
        m_full = float((z_full[ed_tok] - z_full[w0_tok]).item())

        # Exact zero-backprop counterfactual ablation across all N active commits in ONE batched forward pass
        n_act = len(active)
        sub_deltas_by_l: dict[int, torch.Tensor] = {}
        for l_i in ed_layers:
            d_m = int(layers[l_i].get_submodule(rel).weight.shape[0])
            mat = torch.zeros((n_act, d_m), dtype=torch.float64)
            k_vec = k_by_l[l_i]
            for b_i, c in enumerate(active):
                if l_i in c.factors:
                    A_l, B_l = c.factors[l_i]
                    ak = A_l.detach().cpu().to(torch.float64) @ k_vec
                    mat[b_i] = B_l.detach().cpu().to(torch.float64) @ ak
            sub_deltas_by_l[l_i] = mat.to(device=dev, dtype=dtype)

        abl_hooks: list[Any] = []
        for l_i in ed_layers:
            dp = layers[l_i].get_submodule(rel)
            sub_mat = sub_deltas_by_l[l_i]

            def _mk_abl(_sm: torch.Tensor):
                def _abl(_m: Any, _inp: Any, out: Any) -> Any:
                    if isinstance(out, tuple):
                        h0 = out[0].clone()
                        h0[:, -1, :] = h0[:, -1, :] - _sm
                        return (h0, *out[1:])
                    h0 = out.clone()
                    h0[:, -1, :] = h0[:, -1, :] - _sm
                    return h0

                return _abl

            abl_hooks.append(dp.register_forward_hook(_mk_abl(sub_mat)))

        try:
            with torch.inference_mode():
                z_abl = model(input_ids=inp_1.expand(n_act, -1), use_cache=False).logits[:, -1, :].float().cpu()
        finally:
            for hk in abl_hooks:
                hk.remove()

        scores_by_rule: dict[str, float] = {}
        for b_i, c in enumerate(active):
            m_without = float((z_abl[b_i, ed_tok] - z_abl[b_i, w0_tok]).item())
            scores_by_rule[c.policy_id] = round(m_full - m_without, 6)

        commit_backends = {str(c.diagnostics.get("backend", "span")) for c in active}
        blame_backend = "kkt2" if commit_backends == {"kkt2"} else "span"
        ranked = sorted(scores_by_rule.items(), key=lambda kv: kv[1], reverse=True)
        return {
            "blamed_rule_id": ranked[0][0],
            "abstained": False,
            "backend": blame_backend,
            "divergence_token_offset": int(div_off),
            "w0_output": w0_ans,
            "edited_output": ed_ans,
            "scores_by_rule": scores_by_rule,
            "top3": ranked[:3],
            "blame_ms": round(1000.0 * (time.perf_counter() - t0), 2),
        }

    def export_merged_model_dir(
        self,
        model: nn.Module,
        tok: Any,
        layers: list[Any],
        w0_cpu_map: dict[int, torch.Tensor],
        bundle_dir: Path,
        out_dir: Path,
        dev: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        *,
        base_verification: dict[str, Any] | None = None,
        base_drift_overridden: bool = False,
        expected_base_checkpoint: dict[str, Any] | None = None,
        actual_base_checkpoint: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Export a standalone merged `.safetensors` CausalLM checkpoint while restoring `W0` in `finally:`."""
        bdir = Path(bundle_dir)
        odir = Path(out_dir)
        odir.mkdir(parents=True, exist_ok=True)
        active = self.active_commits()
        rel = active[0].ffn_rel_path if active else discover_backbone(model).ffn_rel_path
        self.install_into_model(layers, w0_cpu_map, dev, dtype)
        try:
            model.save_pretrained(str(odir), safe_serialization=True)
            tok.save_pretrained(str(odir))
            st_path = bdir / "adapter_model.safetensors"
            prov: dict[str, Any] = {
                "schema": "neurogit_gfn_merged_export",
                "backend": "span",
                "schema_version": BLOCK_SCHEMA_VERSION,
                "base_model_id": (active[0].base_fingerprint.get("model_id", "") if active else ""),
                "active_rule_ids": self.active_rule_ids,
                "active_commit_ids": list(self.active_ids),
                "retired_policy_ids": sorted(self.retired_policy_ids),
                "source_safetensors_sha256": sha256_file(st_path) if st_path.exists() else None,
                "base_verification": (base_verification or {}).get("status", "verified_full"),
                "base_drift_overridden": bool(base_drift_overridden),
            }
            if base_drift_overridden:
                prov["ci_verified_on_actual_base"] = False
                prov["expected_base_checkpoint"] = expected_base_checkpoint
                prov["actual_base_checkpoint"] = actual_base_checkpoint
            (odir / "gfn_merged_provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
            return prov
        finally:
            with torch.no_grad():
                for l_i, w0_cpu in w0_cpu_map.items():
                    layers[l_i].get_submodule(rel).weight.copy_(w0_cpu.to(dtype).to(dev))


@contextlib.contextmanager
def apply_block_adapter_from_disk(
    model: nn.Module,
    export_dir: Path,
    *,
    tokenizer: Any | None = None,
    verify_base: bool = False,
    dtype: torch.dtype | None = None,
) -> Iterator[dict[str, Any]]:
    """Fail-closed cold loader for an exported `BlockLedger` PEFT directory.

    Verifies:
      1. `gfn_block_manifest.json` schema version and SHA-256 digests of `adapter_config.json` and
         `adapter_model.safetensors`.
      2. Optional full cryptographic `base_fingerprint` verification (`verify_base=True`).
      3. Exact structural match against `discover_backbone(model)`, including every expected layer's
         `(lora_A, lora_B)` tensor presence and exact `(r, d_in)` / `(d_out, r)` shapes.
    Executes exact unmerged `(x @ A^T) @ B^T * (lora_alpha / r)` forward hooks cleanly.
    """
    ed = Path(export_dir)
    man_path = ed / "gfn_block_manifest.json"
    if not man_path.exists():
        raise FileNotFoundError(f"Missing gfn_block_manifest.json in {ed}")
    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    if int(manifest.get("schema_version", 0)) != BLOCK_SCHEMA_VERSION or manifest.get("algebra") != BLOCK_ALGEBRA_NAME:
        raise ValueError(f"Unsupported block ledger manifest in {ed}: {manifest.get('algebra')!r}")

    if verify_base and manifest.get("base_fingerprint"):
        actual_fp = compute_base_fingerprint(model, tokenizer=tokenizer, model_id=manifest["base_fingerprint"].get("model_id", ""))
        if actual_fp != manifest["base_fingerprint"]:
            raise BaseFingerprintMismatchError(
                f"Base fingerprint mismatch: expected={manifest['base_fingerprint']['composite_sha256'][:12]}, "
                f"actual={actual_fp['composite_sha256'][:12]}"
            )

    if manifest.get("empty_route_to_base"):
        yield {"loaded_layers": [], "total_rank": 0, "empty_route_to_base": True, "manifest": manifest}
        return

    cfg_path = ed / "adapter_config.json"
    sf_path = ed / "adapter_model.safetensors"
    if not (cfg_path.exists() and sf_path.exists()):
        raise FileNotFoundError(f"Missing PEFT adapter files in {ed}")
    if sha256_file(cfg_path) != manifest.get("adapter_config_sha256"):
        raise ValueError("Integrity check failed: adapter_config.json SHA-256 mismatch.")
    if sha256_file(sf_path) != manifest.get("safetensors_sha256"):
        raise ValueError("Integrity check failed: adapter_model.safetensors SHA-256 mismatch.")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    r = int(cfg["r"])
    lora_alpha = float(cfg["lora_alpha"])
    scaling = lora_alpha / float(r)
    tensors = load_file(str(sf_path))

    bb = discover_backbone(model)
    layers = bb.get_layers(model)
    expected_layers = [int(x) for x in cfg.get("layers_to_transform", [])]
    if not expected_layers:
        raise ValueError("adapter_config.json has empty layers_to_transform; refusing silent zero-hook load.")

    expected_keys: set[str] = set()
    hooks: list[Any] = []
    try:
        for li in expected_layers:
            if li < 0 or li >= len(layers):
                raise ValueError(f"Layer index {li} out of range for model with {len(layers)} layers.")
            proj = bb.get_ffn_proj(layers[li])
            pfx = f"base_model.model.{bb.layers_attr_path}.{li}.{bb.ffn_rel_path}"
            ka, kb = f"{pfx}.lora_A.weight", f"{pfx}.lora_B.weight"
            if ka not in tensors or kb not in tensors:
                raise ValueError(f"Missing expected PEFT tensor pair ({ka}, {kb}) in {sf_path}")
            expected_keys.add(ka)
            expected_keys.add(kb)
            target_dt = dtype if dtype is not None else proj.weight.dtype
            dev = proj.weight.device
            A_t = tensors[ka].to(device=dev, dtype=target_dt).contiguous()
            B_t = tensors[kb].to(device=dev, dtype=target_dt).contiguous()
            d_out, d_in = int(proj.weight.shape[0]), int(proj.weight.shape[1])
            if tuple(A_t.shape) != (r, d_in) or tuple(B_t.shape) != (d_out, r):
                raise ValueError(
                    f"Shape mismatch at layer {li}: A={tuple(A_t.shape)} B={tuple(B_t.shape)} vs linear=({d_out}, {d_in}), r={r}"
                )

            def _hook(_m: Any, inp: Any, out: Any, _A: torch.Tensor = A_t, _B: torch.Tensor = B_t, _s: float = scaling) -> Any:
                x = inp[0].to(_A.dtype)
                delta = torch.matmul(torch.matmul(x, _A.transpose(0, 1)), _B.transpose(0, 1))
                if _s != 1.0:
                    delta = delta * _s
                if isinstance(out, tuple):
                    return (out[0] + delta.to(out[0].dtype),) + out[1:]
                return out + delta.to(out.dtype)

            hooks.append(proj.register_forward_hook(_hook))

        extra_keys = set(tensors.keys()) - expected_keys
        if extra_keys:
            raise ValueError(f"Unexpected extra tensors in {sf_path}: {sorted(extra_keys)[:4]}")

        yield {"loaded_layers": expected_layers, "total_rank": r, "scaling": scaling, "manifest": manifest}
    finally:
        for h in hooks:
            h.remove()


def check_commit_overlap(rules: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Detect static selector overlap between declarative policy rules prior to merging."""
    conflicts: list[dict[str, Any]] = []
    for i in range(len(rules)):
        for j in range(i + 1, len(rules)):
            r1, r2 = rules[i], rules[j]
            p1 = set(r1.get("old_patterns", ()))
            p2 = set(r2.get("old_patterns", ()))
            shared = sorted(p1 & p2)
            if shared and r1.get("replacement") != r2.get("replacement"):
                conflicts.append(
                    {
                        "policy_a": r1.get("policy_id"),
                        "policy_b": r2.get("policy_id"),
                        "shared_patterns": shared,
                    }
                )
    return conflicts
