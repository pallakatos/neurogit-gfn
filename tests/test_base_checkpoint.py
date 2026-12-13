"""Tests for Issue #7 Base-Checkpoint `W0` Fingerprinting, `gfn check-base`, & `gfn rebase --onto`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
import torch
from safetensors.torch import save_file

from gfn.authoring import PolicyReceipt, load_policies_yaml, receipt_to_span_rule
from gfn.block_ledger import BlockCommit, BlockLedger, compute_base_fingerprint
from gfn.bundle import GFNBundle, StageRecord, sha256_file
from gfn.fingerprint import (
    BASE_CHECKPOINT_SCHEMA,
    BaseCheckpointDriftError,
    _salted_offsets,
    compute_base_checkpoint,
    detect_bundle_format,
    jcs_dumps,
    verify_base_checkpoint,
)
from gfn.studio import main as cli_main

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_synthetic_checkpoint(
    ckpt_dir: Path,
    *,
    tensors: dict[str, torch.Tensor],
    shards: int = 1,
    tie_emb: bool = True,
    include_tied_lm_head: bool = False,
    rms_norm_eps: float = 1e-5,
    volatile_path: str = "/orig/path",
    vocab: dict[str, int] | None = None,
    merges: list[str] | None = None,
    chat_template: str = "{% for m in messages %}{{ m.content }}{% endfor %}",
) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    all_t = {k: v.clone().contiguous() for k, v in tensors.items()}
    if tie_emb and include_tied_lm_head and "model.embed_tokens.weight" in all_t:
        all_t["lm_head.weight"] = all_t["model.embed_tokens.weight"].clone().contiguous()

    if shards == 1:
        save_file(all_t, str(ckpt_dir / "model.safetensors"), metadata={"saved_by": volatile_path})
    else:
        names = sorted(all_t.keys())
        wmap: dict[str, str] = {}
        buckets: list[dict[str, torch.Tensor]] = [{} for _ in range(shards)]
        for idx, nm in enumerate(names):
            b_i = idx % shards
            sname = f"model-{b_i + 1:05d}-of-{shards:05d}.safetensors"
            buckets[b_i][nm] = all_t[nm]
            wmap[nm] = sname
        for b_i, bdict in enumerate(buckets):
            if bdict:
                sname = f"model-{b_i + 1:05d}-of-{shards:05d}.safetensors"
                save_file(bdict, str(ckpt_dir / sname), metadata={"shard": str(b_i)})
        (ckpt_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": 0}, "weight_map": wmap}, indent=2),
            encoding="utf-8",
        )

    cfg = {
        "_name_or_path": volatile_path,
        "_commit_hash": "a" * 40,
        "transformers_version": "5.0.0",
        "architectures": ["ToyForCausalLM"],
        "hidden_size": 16,
        "rms_norm_eps": rms_norm_eps,
        "tie_word_embeddings": tie_emb,
        "rope_theta": 10000.0,
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    v_map = vocab if vocab is not None else {"<unk>": 0, "hello": 1, "world": 2, "foo": 3}
    m_list = merges if merges is not None else ["h e", "l l", "he llo"]
    tok_json = {
        "version": "1.0",
        "added_tokens": [{"id": 0, "content": "<unk>", "special": True}],
        "model": {"type": "BPE", "vocab": v_map, "merges": m_list},
    }
    (ckpt_dir / "tokenizer.json").write_text(json.dumps(tok_json, indent=2), encoding="utf-8")
    (ckpt_dir / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": chat_template}, indent=2),
        encoding="utf-8",
    )


def _base_tensors() -> dict[str, torch.Tensor]:
    torch.manual_seed(7)
    return {
        "model.embed_tokens.weight": torch.randn(32, 16, dtype=torch.bfloat16),
        "model.layers.0.input_layernorm.weight": torch.ones(16, dtype=torch.bfloat16),
        "model.layers.0.self_attn.q_proj.weight": torch.randn(16, 16, dtype=torch.bfloat16),
        "model.layers.0.mlp.down_proj.weight": torch.randn(16, 64, dtype=torch.bfloat16),
    }


def test_jcs_canonicalization_invariants() -> None:
    # RFC 8785 JCS: 1e-05 == 0.00001, -0.0 == 0, sorted keys, no whitespace
    assert jcs_dumps({"b": 1e-5, "a": -0.0}) == '{"a":0,"b":0.00001}'
    assert jcs_dumps({"b": 0.00001, "a": 0}) == jcs_dumps({"a": -0.0, "b": 1e-05})
    with pytest.raises(ValueError):
        jcs_dumps({"bad": float("nan")})


def test_reshard_and_tied_lm_head_invariance_and_sensitivity(tmp_path: Path) -> None:
    base_t = _base_tensors()
    d_single = tmp_path / "ckpt_single"
    d_sharded = tmp_path / "ckpt_sharded_tied"
    _write_synthetic_checkpoint(
        d_single,
        tensors=base_t,
        shards=1,
        tie_emb=True,
        include_tied_lm_head=False,
        rms_norm_eps=0.00001,
        volatile_path="/path/alpha",
    )
    _write_synthetic_checkpoint(
        d_sharded,
        tensors=base_t,
        shards=3,
        tie_emb=True,
        include_tied_lm_head=True,
        rms_norm_eps=1e-05,
        volatile_path="/completely/different/path",
    )

    bc_single = compute_base_checkpoint(model_dir=d_single, model_id="org/toy", mode="full")
    bc_sharded = compute_base_checkpoint(model_dir=d_sharded, model_id="org/toy", mode="full")
    assert bc_single["schema"] == BASE_CHECKPOINT_SCHEMA
    assert bc_single["weights_full"] == bc_sharded["weights_full"]
    assert bc_single["weights_probe"] == bc_sharded["weights_probe"]
    assert bc_single["model_config"] == bc_sharded["model_config"]
    assert bc_single["tokenizer"] == bc_sharded["tokenizer"]
    ver_ok = verify_base_checkpoint(bc_single, bc_sharded, mode="full")
    assert ver_ok["verified"] is True and ver_ok["status"] == "verified_full"

    # 1. Perturb ONE element STRICTLY OUTSIDE `weights_probe` sampled offsets -> `weights_full` MUST catch it!
    nm_2d = "model.layers.0.mlp.down_proj.weight"
    t_mut = {k: v.clone() for k, v in base_t.items()}
    sampled_set = set(_salted_offsets(nm_2d, t_mut[nm_2d].numel()))
    outside_idx = next(i for i in range(t_mut[nm_2d].numel()) if i not in sampled_set)
    t_mut[nm_2d].reshape(-1)[outside_idx] += torch.tensor(1.0, dtype=torch.bfloat16)
    d_mut_out = tmp_path / "ckpt_mut_outside_probe"
    _write_synthetic_checkpoint(d_mut_out, tensors=t_mut, shards=1)
    bc_mut_out = compute_base_checkpoint(model_dir=d_mut_out, model_id="org/toy", mode="full")
    # Probe didn't see the outside byte, while full cryptographic verification MUST fail closed on `weights_full`!
    assert bc_mut_out["weights_probe"] == bc_single["weights_probe"]
    with pytest.raises(BaseCheckpointDriftError) as exc_wf:
        verify_base_checkpoint(bc_single, bc_mut_out, mode="full")
    assert exc_wf.value.mismatched_components == ["weights_full"]

    # 2. Perturb a 1D RMSNorm weight -> caught by BOTH `weights_probe` and `weights_full`!
    t_norm = {k: v.clone() for k, v in base_t.items()}
    t_norm["model.layers.0.input_layernorm.weight"][0] += torch.tensor(0.5, dtype=torch.bfloat16)
    d_norm = tmp_path / "ckpt_mut_norm"
    _write_synthetic_checkpoint(d_norm, tensors=t_norm, shards=1)
    bc_norm = compute_base_checkpoint(model_dir=d_norm, model_id="org/toy", mode="probe")
    with pytest.raises(BaseCheckpointDriftError) as exc_wp:
        verify_base_checkpoint(bc_single, bc_norm, mode="probe")
    assert exc_wp.value.mismatched_components == ["weights_probe"]

    # 3. Same-size vocabulary swap (Astra invariant!) -> caught by `tokenizer`!
    d_vswap = tmp_path / "ckpt_vocab_swap"
    _write_synthetic_checkpoint(
        d_vswap,
        tensors=base_t,
        vocab={"<unk>": 0, "world": 1, "hello": 2, "foo": 3},  # swapped IDs 1 & 2, exact same size!
    )
    bc_vswap = compute_base_checkpoint(model_dir=d_vswap, model_id="org/toy", mode="full")
    with pytest.raises(BaseCheckpointDriftError) as exc_tok:
        verify_base_checkpoint(bc_single, bc_vswap, mode="full")
    assert exc_tok.value.mismatched_components == ["tokenizer"]

    # 4. BPE merge-order swap -> caught by `tokenizer`!
    d_mswap = tmp_path / "ckpt_merge_swap"
    _write_synthetic_checkpoint(d_mswap, tensors=base_t, merges=["l l", "h e", "he llo"])
    bc_mswap = compute_base_checkpoint(model_dir=d_mswap, model_id="org/toy", mode="full")
    with pytest.raises(BaseCheckpointDriftError) as exc_m:
        verify_base_checkpoint(bc_single, bc_mswap, mode="full")
    assert exc_m.value.mismatched_components == ["tokenizer"]

    # 5. Model config drift (`rms_norm_eps` changed, identical weights + tokenizer) -> caught by `model_config`!
    d_cfg = tmp_path / "ckpt_cfg_drift"
    _write_synthetic_checkpoint(d_cfg, tensors=base_t, rms_norm_eps=1e-6)
    bc_cfg = compute_base_checkpoint(model_dir=d_cfg, model_id="org/toy", mode="full")
    with pytest.raises(BaseCheckpointDriftError) as exc_c:
        verify_base_checkpoint(bc_single, bc_cfg, mode="full")
    assert exc_c.value.mismatched_components == ["model_config"]


def test_zero_gpu_cli_check_base_legacy_and_mixed_fail_closed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ckpt_dir = tmp_path / "base_ckpt"
    _write_synthetic_checkpoint(ckpt_dir, tensors=_base_tensors(), shards=2)
    bc = compute_base_checkpoint(model_dir=ckpt_dir, model_id=str(ckpt_dir), mode="full")

    # Write a minimal v2 manifest with `base_checkpoint`
    bdir_v2 = tmp_path / "bundle_v2"
    bdir_v2.mkdir()
    (bdir_v2 / "gfn_block_manifest.json").write_text(
        json.dumps({"schema_version": 2, "algebra": "block_concat_lora", "base_checkpoint": bc}),
        encoding="utf-8",
    )

    # Zero-GPU guarantee: patch `load_causal_lm` to explode if ever called by `gfn check-base`!
    with mock.patch("gfn.studio.load_causal_lm", side_effect=AssertionError("check-base must NOT load PyTorch model!")):
        rc_ok = cli_main(["check-base", "--bundle-dir", str(bdir_v2), "--model", str(ckpt_dir)])
        assert rc_ok == 0
        out_ok = json.loads(capsys.readouterr().out)
        assert out_ok["status"] == "verified_full" and out_ok["bundle_format"] == "v2_span"

        rc_quick = cli_main(["check-base", "--bundle-dir", str(bdir_v2), "--model", str(ckpt_dir), "--quick"])
        assert rc_quick == 0
        out_q = json.loads(capsys.readouterr().out)
        assert out_q["status"] == "verified_probe" and out_q["verification_mode"] == "probe"

    # Legacy v1.0.7 bundle (no `base_checkpoint` key): warns & exits 0 by default, exits 2 under `--strict`!
    bdir_leg = tmp_path / "bundle_legacy_v1"
    bdir_leg.mkdir()
    (bdir_leg / "gfn_manifest.json").write_text(
        json.dumps({"schema": "neurogit_gfn_bundle", "model_id": str(ckpt_dir), "rule_ids": ["r1"]}),
        encoding="utf-8",
    )
    rc_leg = cli_main(["check-base", "--bundle-dir", str(bdir_leg), "--model", str(ckpt_dir)])
    assert rc_leg == 0
    assert json.loads(capsys.readouterr().out)["status"] == "unverified_legacy"

    rc_leg_strict = cli_main(["check-base", "--bundle-dir", str(bdir_leg), "--model", str(ckpt_dir), "--strict"])
    assert rc_leg_strict == 2
    assert "legacy_missing_digest" in json.loads(capsys.readouterr().out)["mismatched_components"]

    # Mixed v1 + v2 directory MUST fail closed!
    bdir_mix = tmp_path / "bundle_mixed"
    bdir_mix.mkdir()
    (bdir_mix / "gfn_manifest.json").write_text("{}", encoding="utf-8")
    (bdir_mix / "gfn_block_manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="mixed bundle directory"):
        detect_bundle_format(bdir_mix)


def test_receipt_yaml_strict_validation_and_span_roundtrip_on_starter_packs() -> None:
    # 1. Both shipped starter packs in examples/ MUST convert deterministically & pass round-trip verification!
    for pack_name in ("axios_quarantine.yaml", "nist_pqc_migration.yaml"):
        receipts = load_policies_yaml(REPO_ROOT / "examples" / pack_name)
        assert len(receipts) >= 2
        for rec in receipts:
            rule = receipt_to_span_rule(rec)
            assert rule.policy_id == rec.id
            assert rule.replacement

    # 2. Unknown YAML key (typo like `excep_when`) MUST fail closed!
    with pytest.raises(ValueError, match="Unknown key"):
        PolicyReceipt.from_yaml_dict(
            {
                "id": "typo-rule",
                "scope": "Test scope",
                "repro_prompt": "Run cmd",
                "observed_before": "cmd old",
                "required_after": "cmd new",
                "excep_when": "legacy waiver",
            }
        )

    # 3. YAML 1.1 coerced int/bool scalar MUST fail closed instead of silently stringifying `0600 -> 384`!
    with pytest.raises(ValueError, match="must be a YAML string"):
        PolicyReceipt.from_yaml_dict(
            {
                "id": "coerced-int",
                "scope": "Test scope",
                "repro_prompt": "Give mode",
                "observed_before": 384,
                "required_after": "0400",
            }
        )


def test_cold_v2_revert_and_v1_bundle_preserves_base_checkpoint(tmp_path: Path) -> None:
    from tests.test_span_commit_ledger import _ToyLM, _WordTokenizer

    torch.manual_seed(11)
    model = _ToyLM(vocab=64, d_model=16, d_ff=48, n_layers=2)
    tok = _WordTokenizer()
    fp = compute_base_fingerprint(model, tokenizer=tok, model_id="toy/v2rev")

    def _mk(pid: str, seed: int) -> BlockCommit:
        g = torch.Generator().manual_seed(seed)
        facs = {
            li: (torch.randn(2, 48, generator=g), torch.randn(16, 2, generator=g))
            for li in range(2)
        }
        return BlockCommit.create(
            policy_id=pid,
            base_fingerprint=fp,
            layers_attr_path="model.layers",
            ffn_rel_path="mlp.c_proj",
            peft_target_module="c_proj",
            norm_topology="pre_norm",
            num_layers=2,
            rank=2,
            dtype_name="bfloat16",
            recipe_sha256=f"rec_{pid}",
            factors=facs,
        )

    c1, c2 = _mk("rule-alpha", 1), _mk("rule-beta", 2)
    bdir = tmp_path / "v2_bundle"
    BlockLedger().add_commit(c1).add_commit(c2).export_peft(bdir, include_objects=True)

    # Cold CLI `gfn revert` on v2 bundle works WITHOUT loading any model!
    out_rev = tmp_path / "v2_reverted"
    rc = cli_main(["revert", "--bundle-dir", str(bdir), "--rules", "rule-alpha", "--out-dir", str(out_rev)])
    assert rc == 0
    reloaded = BlockLedger.load(out_rev)
    assert reloaded.active_rule_ids == ["rule-beta"]
    assert "rule-alpha" in reloaded.retired_policy_ids

    # Re-merging a stale branch containing a recompiled `rule-alpha` MUST NOT resurrect it!
    c1_recompiled = _mk("rule-alpha", 99)
    stale_branch = BlockLedger().add_commit(c1_recompiled).add_commit(c2)
    merged = reloaded.merge(stale_branch)
    assert "rule-alpha" not in merged.active_rule_ids
    assert merged.active_rule_ids == ["rule-beta"]

    # v1 GFNBundle preserves `base_checkpoint` cleanly across save/load/revert!
    import numpy as np

    st = StageRecord(
        stage_id="s0",
        layer_idx=0,
        F=np.zeros((16, 0), dtype=np.float64),
        W=np.zeros((48, 0), dtype=np.float64),
        alpha=np.zeros(0, dtype=np.float64),
        atom_rule_ids=[],
        atom_to_pos_rows={},
        atom_to_neg_rows={},
        qp_cache=None,
    )
    b_v1 = GFNBundle(
        model_id="toy/v1",
        num_layers=2,
        vocab_size=64,
        rule_ids=["r1"],
        stages=[st],
        ffn_rel_path="mlp.c_proj",
        base_checkpoint=fp["base_checkpoint"],
    )
    v1_dir = tmp_path / "v1_bundle"
    b_v1.save(v1_dir)
    loaded_v1 = GFNBundle.load(v1_dir)
    assert loaded_v1.base_checkpoint == fp["base_checkpoint"]
    rev_v1, _ = loaded_v1.revert_rules({"r1"}, persist_dir=tmp_path / "v1_reverted")
    assert rev_v1.base_checkpoint == fp["base_checkpoint"]
    assert sha256_file(v1_dir / "gfn_manifest.json")  # source untouched


def test_rebase_refuses_inplace_clobber_and_excludes_retired_policies(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from gfn.authoring import save_policies_yaml
    from tests.test_span_commit_ledger import _ToyLM, _WordTokenizer

    torch.manual_seed(21)
    model_new = _ToyLM(vocab=512, d_model=16, d_ff=48, n_layers=2)
    tok = _WordTokenizer()
    gen_ids = torch.tensor([tok.encode("use alpha now") + [0]], dtype=torch.long)

    def _toy_generate(ids: torch.Tensor, **_kw: Any) -> torch.Tensor:
        return torch.cat([ids, gen_ids.to(ids.device)], dim=1)

    model_new.generate = _toy_generate  # type: ignore[attr-defined]

    src_bdir = tmp_path / "src_bundle"
    src_bdir.mkdir()
    r1 = PolicyReceipt(
        id="retired-rule",
        scope="Retired rule",
        repro_prompt="run alpha",
        observed_before="use alpha now",
        required_after="use gamma now",
    )
    r2 = PolicyReceipt(
        id="active-rule",
        scope="Active rule",
        repro_prompt="run alpha",
        observed_before="use alpha now",
        required_after="use beta now",
    )
    save_policies_yaml(src_bdir / "policies.yaml", [r1, r2])
    (src_bdir / "gfn_block_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "algebra": "block_concat_lora",
                "active_ids": [],
                "retired_ids": [],
                "retired_policy_ids": ["retired-rule"],
                "empty_route_to_base": True,
            }
        ),
        encoding="utf-8",
    )

    # 1. In-place or ancestor/descendant overlapping rebase MUST fail closed (never clobber source bundle)!
    rc_same = cli_main(["rebase", "--bundle-dir", str(src_bdir), "--onto", "toy/new", "--out-dir", str(src_bdir)])
    assert rc_same == 2
    assert "overlapping or in-place rebase" in capsys.readouterr().out
    rc_anc = cli_main(["rebase", "--bundle-dir", str(src_bdir), "--onto", "toy/new", "--out-dir", str(src_bdir.parent)])
    assert rc_anc == 2
    assert "overlapping or in-place rebase" in capsys.readouterr().out

    # 2. Rebase onto a new base checkpoint excludes `retired-rule`, compiles `active-rule` onto new W0!
    out_reb = tmp_path / "rebased_bundle"
    with mock.patch("gfn.studio.load_causal_lm", return_value=(model_new, tok, torch.device("cpu"))):
        rc_ok = cli_main(
            [
                "rebase",
                "--bundle-dir",
                str(src_bdir),
                "--onto",
                "toy/new",
                "--out-dir",
                str(out_reb),
                "--epochs",
                "2",
                "--rank",
                "2",
            ]
        )
    assert rc_ok == 0
    out_json = json.loads(capsys.readouterr().out)
    assert out_json["excluded_retired_rule_ids"] == ["retired-rule"]
    rebased_ledger = BlockLedger.load(out_reb)
    assert rebased_ledger.active_rule_ids == ["active-rule"]
    assert "retired-rule" in rebased_ledger.retired_policy_ids
    assert (out_reb / "policies.yaml").exists()
    assert [r.id for r in load_policies_yaml(out_reb / "policies.yaml")] == ["active-rule"]

    # 3. `--allow-base-drift` governance on `export-merged`: source bundle stays byte-identical,
    #    default refuses drifted weights (exit 2), override stamps provenance cleanly!
    src_manifest_sha = sha256_file(out_reb / "gfn_block_manifest.json")
    src_adapter_sha = sha256_file(out_reb / "adapter_model.safetensors")

    with torch.no_grad():
        model_new.lm_head.weight[0, 0] += 0.5  # simulate drifted fine-tuned W0

    def _fake_save(save_dir: str, **_kw: Any) -> None:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        (Path(save_dir) / "saved.ok").write_text("ok", encoding="utf-8")

    model_new.save_pretrained = _fake_save  # type: ignore[attr-defined]
    tok.save_pretrained = _fake_save  # type: ignore[attr-defined]

    with mock.patch("gfn.studio.load_causal_lm", return_value=(model_new, tok, torch.device("cpu"))):
        rc_refuse = cli_main(
            ["export-merged", "--model", "toy/drifted", "--bundle-dir", str(out_reb), "--out-dir", str(tmp_path / "m_ref")]
        )
        assert rc_refuse == 2
        assert json.loads(capsys.readouterr().out)["status"] == "base_checkpoint_drift"

        merged_dir = tmp_path / "m_override"
        rc_ovr = cli_main(
            [
                "export-merged",
                "--model",
                "toy/drifted",
                "--bundle-dir",
                str(out_reb),
                "--out-dir",
                str(merged_dir),
                "--allow-base-drift",
            ]
        )
        assert rc_ovr == 0
        prov = json.loads((merged_dir / "gfn_merged_provenance.json").read_text(encoding="utf-8"))
        assert prov["base_drift_overridden"] is True
        assert prov["ci_verified_on_actual_base"] is False
        assert prov["expected_base_checkpoint"] != prov["actual_base_checkpoint"]

    # Source bundle bytes remain 100% untouched!
    assert sha256_file(out_reb / "gfn_block_manifest.json") == src_manifest_sha
    assert sha256_file(out_reb / "adapter_model.safetensors") == src_adapter_sha

    # 4. `gfn chat --full-check --allow-base-drift` opens read-only mode, blocks /pinch and /revert, leaves source untouched!
    replay_file = tmp_path / "drift_replay.txt"
    replay_file.write_text(
        "/pinches\n/clear\n/max-tokens\n/max-tokens 1024\n/max-tokens 4\n/boguscmd\n/cancel\n/pinch alpha -> beta\n/revert active-rule\n/quit\n",
        encoding="utf-8",
    )
    with mock.patch("gfn.studio.load_causal_lm", return_value=(model_new, tok, torch.device("cpu"))):
        rc_chat = cli_main(
            [
                "chat",
                "--model",
                "toy/drifted",
                "--bundle-dir",
                str(out_reb),
                "--max-tokens",
                "384",
                "--replay",
                str(replay_file),
                "--full-check",
                "--allow-base-drift",
            ]
        )
    assert rc_chat == 0
    chat_out = capsys.readouterr().out
    assert "READ-ONLY BASE-DRIFT INSPECTION MODE" in chat_out
    assert "Started a fresh conversation thread" in chat_out
    assert "max_tokens=384" in chat_out
    assert "Max output tokens: 384" in chat_out
    assert "Updated max output tokens -> 1024." in chat_out
    assert "must be between 16 and 8192" in chat_out
    assert "Capacity:" in chat_out and "PEFT slots" in chat_out
    assert "Active pinches (1):" in chat_out and "active-rule" in chat_out
    assert "Unknown Studio command: '/boguscmd'" in chat_out
    assert "/pinch is disabled" in chat_out
    assert "/revert is disabled" in chat_out
    assert sha256_file(out_reb / "gfn_block_manifest.json") == src_manifest_sha
    assert sha256_file(out_reb / "adapter_model.safetensors") == src_adapter_sha


def test_block_ledger_blame_identifies_causal_commit_and_abstains_on_w0_match() -> None:
    from gfn.harness import DirectChatHarness, discover_backbone
    from tests.test_span_commit_ledger import _ToyLM, _WordTokenizer

    torch.manual_seed(33)
    model = _ToyLM(vocab=512, d_model=16, d_ff=48, n_layers=2)
    tok = _WordTokenizer()
    tok.eos_token_id = 0
    tok.pad_token_id = 0
    tok.all_special_tokens = []
    tok.apply_chat_template = (  # type: ignore[attr-defined]
        lambda msgs, tokenize=False, add_generation_prompt=True, **_kw: " ".join(m["content"] for m in msgs)
    )
    tok.convert_tokens_to_ids = lambda _t: None  # type: ignore[attr-defined]
    fp = compute_base_fingerprint(model, tokenizer=tok, model_id="toy/blame")

    bb = discover_backbone(model)
    layers = bb.get_layers(model)

    # Commit A has zero delta (inert), Commit B has strong structured delta that changes greedy token 0!
    facs_zero = {li: (torch.zeros(2, 48), torch.zeros(16, 2)) for li in range(2)}
    g = torch.Generator().manual_seed(55)
    facs_strong = {li: (torch.randn(2, 48, generator=g) * 0.5, torch.randn(16, 2, generator=g) * 0.5) for li in range(2)}
    c_inert = BlockCommit.create(
        policy_id="inert-rule",
        base_fingerprint=fp,
        layers_attr_path=bb.layers_attr_path,
        ffn_rel_path=bb.ffn_rel_path,
        peft_target_module=bb.peft_target_module,
        norm_topology=bb.norm_topology,
        num_layers=2,
        rank=2,
        dtype_name="float32",
        recipe_sha256="r_inert",
        factors=facs_zero,
    )
    c_causal = BlockCommit.create(
        policy_id="causal-rule",
        base_fingerprint=fp,
        layers_attr_path=bb.layers_attr_path,
        ffn_rel_path=bb.ffn_rel_path,
        peft_target_module=bb.peft_target_module,
        norm_topology=bb.norm_topology,
        num_layers=2,
        rank=2,
        dtype_name="float32",
        recipe_sha256="r_causal",
        factors=facs_strong,
    )

    w0_cpu = {li: bb.get_ffn_proj(layers[li]).weight.detach().cpu().clone() for li in range(2)}
    harness = DirectChatHarness(tok, model, "toy/blame")

    # 1. Inert-only ledger matches W0 -> must abstain cleanly!
    led_inert = BlockLedger().add_commit(c_inert)
    rep_abs = led_inert.blame_prompt(model, tok, harness, layers, w0_cpu, "alpha test", torch.device("cpu"), torch.float32, max_new_tokens=4)
    assert rep_abs["abstained"] is True and rep_abs["blamed_rule_id"] is None

    # 2. Combined (inert + causal) ledger -> blames `causal-rule` with exact zero score for `inert-rule`!
    led_both = BlockLedger().add_commit(c_inert).add_commit(c_causal)
    rep_blame = led_both.blame_prompt(model, tok, harness, layers, w0_cpu, "alpha test", torch.device("cpu"), torch.float32, max_new_tokens=4)
    assert rep_blame["abstained"] is False
    assert rep_blame["backend"] == "span"
    assert rep_blame["blamed_rule_id"] == "causal-rule"
    assert rep_blame["scores_by_rule"]["inert-rule"] == 0.0
    assert rep_blame["scores_by_rule"]["causal-rule"] > 0.0


def test_council_audit_regressions(tmp_path: Path) -> None:
    from tests.test_span_commit_ledger import _ToyLM, _WordTokenizer

    # 1. RFC 8785 JCS shortest-roundtrip integral float + nested config dtype NOT stripped
    assert jcs_dumps(1.0000000000000001e18) == "1000000000000000100"
    d1, d2 = tmp_path / "cfg_q1", tmp_path / "cfg_q2"
    _write_synthetic_checkpoint(d1, tensors=_base_tensors())
    _write_synthetic_checkpoint(d2, tensors=_base_tensors())
    c1 = json.loads((d1 / "config.json").read_text(encoding="utf-8"))
    c2 = json.loads((d2 / "config.json").read_text(encoding="utf-8"))
    c1["quantization_config"] = {"dtype": "int4"}
    c2["quantization_config"] = {"dtype": "int8"}
    (d1 / "config.json").write_text(json.dumps(c1), encoding="utf-8")
    (d2 / "config.json").write_text(json.dumps(c2), encoding="utf-8")
    bc1 = compute_base_checkpoint(model_dir=d1, mode="probe")
    bc2 = compute_base_checkpoint(model_dir=d2, mode="probe")
    assert bc1["model_config"] != bc2["model_config"]

    # 2. Missing component digests in `expected` MUST fail closed (never silently pass!)
    with pytest.raises(BaseCheckpointDriftError) as exc_miss:
        verify_base_checkpoint({"schema": BASE_CHECKPOINT_SCHEMA}, bc1, mode="probe")
    assert {"weights_probe", "model_config", "tokenizer"} <= set(exc_miss.value.mismatched_components)

    # 3. `mmap` vs in-memory `weights_probe` parity on 10x10 F32 + live mutation NOT bypassed when model_dir passed!
    class _MiniBuf(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.arange(100, dtype=torch.float32).reshape(10, 10))
            self.register_buffer("buf", torch.ones(4, dtype=torch.float32))

    mini = _MiniBuf()
    d_mini = tmp_path / "mini_ckpt"
    _write_synthetic_checkpoint(d_mini, tensors={"w": mini.w.detach(), "buf": mini.buf.detach()})
    bc_disk = compute_base_checkpoint(model_dir=d_mini, mode="full")
    bc_live = compute_base_checkpoint(model=mini, model_dir=d_mini, mode="full")
    assert bc_disk["weights_full"] == bc_live["weights_full"]
    assert bc_disk["weights_probe"] == bc_live["weights_probe"]
    with torch.no_grad():
        mini.buf[0] = 9.0
    bc_mut = compute_base_checkpoint(model=mini, model_dir=d_mini, mode="full")
    assert bc_mut["weights_full"] != bc_disk["weights_full"]
    assert bc_mut["weights_probe"] != bc_disk["weights_probe"]

    # 4. `BlockLedger.export_peft` preserves unrelated files AND empty `install_into_model` restores W0!
    model = _ToyLM(vocab=64, d_model=16, d_ff=48, n_layers=2)
    tok = _WordTokenizer()
    fp = compute_base_fingerprint(model, tokenizer=tok, model_id="toy/pres")
    from gfn.harness import discover_backbone

    bb = discover_backbone(model)
    layers = bb.get_layers(model)
    w0_cpu = {li: bb.get_ffn_proj(layers[li]).weight.detach().cpu().clone() for li in range(2)}
    facs = {li: (torch.ones(2, 48) * 0.2, torch.ones(16, 2) * 0.2) for li in range(2)}
    cm = BlockCommit.create(
        policy_id="p1",
        base_fingerprint=fp,
        layers_attr_path=bb.layers_attr_path,
        ffn_rel_path=bb.ffn_rel_path,
        peft_target_module=bb.peft_target_module,
        norm_topology=bb.norm_topology,
        num_layers=2,
        rank=2,
        dtype_name="float32",
        recipe_sha256="r_p1",
        factors=facs,
    )
    out_d = tmp_path / "keep_files_dir"
    out_d.mkdir()
    (out_d / "user_notes.txt").write_text("do not delete me", encoding="utf-8")
    led1 = BlockLedger().add_commit(cm)
    led1.export_peft(out_d, include_objects=True)
    assert (out_d / "user_notes.txt").read_text(encoding="utf-8") == "do not delete me"

    led1.install_into_model(layers, w0_cpu, torch.device("cpu"), torch.float32)
    assert not torch.equal(bb.get_ffn_proj(layers[0]).weight, w0_cpu[0])
    led_empty = led1.revert("p1")
    led_empty.install_into_model(layers, w0_cpu, torch.device("cpu"), torch.float32)
    assert torch.equal(bb.get_ffn_proj(layers[0]).weight, w0_cpu[0])
    assert torch.equal(bb.get_ffn_proj(layers[1]).weight, w0_cpu[1])

    # 5. Suffix-extending atom (`X25519` -> `X25519MLKEM768`), invalid regex rejection, & secret scan on delete_patterns!
    pqc_recs = {r.id: r for r in load_policies_yaml(REPO_ROOT / "examples" / "nist_pqc_migration.yaml")}
    r_kem = receipt_to_span_rule(pqc_recs["pqc-fips203-tls13-mlkem768"])
    assert r_kem.old_patterns == (r"\bX25519\b",) and r_kem.replacement == "X25519MLKEM768"

    with pytest.raises(ValueError, match="invalid regex"):
        receipt_to_span_rule(
            PolicyReceipt(
                id="bad-re",
                scope="Bad regex",
                repro_prompt="Run",
                observed_before="cmd a",
                required_after="cmd b",
                old_patterns=("(",),
                replacement="b",
            )
        )
    with pytest.raises(ValueError, match="credential material"):
        PolicyReceipt(
            id="leak-del",
            scope="Secret leak",
            repro_prompt="Run",
            observed_before="cmd a",
            required_after="cmd b",
            delete_patterns=("AKIAIOSFODNN7EXAMPLE",),
        )

    # 6. Sentence-ending punctuation in `/pinch` (`Budapest.` -> `Mako.`) binds cleanly without breaking dotted hostnames!
    from gfn.authoring import propose_pinch

    prop_sent = propose_pinch(
        repro_prompt="What is the capital of Hungary?",
        observed_reply="The capital of Hungary is Budapest.",
        old_fragment="Budapest",
        new_fragment="Mako",
    )
    assert prop_sent.status == "ready" and prop_sent.receipt is not None
    assert prop_sent.receipt.required_after == "The capital of Hungary is Mako."
    r_sent = receipt_to_span_rule(prop_sent.receipt)
    assert r_sent.old_patterns == (r"\bBudapest\b",) and r_sent.replacement == "Mako"

    # Dotted hostname must STILL NOT be sliced mid-host (`api` inside `https://api.example.com/v1`)!
    prop_dot = propose_pinch(
        repro_prompt="Show URL",
        observed_reply="https://api.example.com/v1",
        old_fragment="api",
        new_fragment="gw",
    )
    assert prop_dot.status == "unsupported"

    # 7. Full-answer replacement shorthand (`/pinch * -> <new>`) sets `replace_full_reply=True`,
    #    supports multiline observed_before + `repro_messages` YAML round-trip, skips TOOL_SIBLING_BANK,
    #    and Pre_Attention_MLP_RMSNorm emits norm_warning=None!
    from gfn.authoring import parse_pinch_command, save_policies_yaml
    from gfn.span_commit import _build_full_reply_off_anchors

    parsed_full = parse_pinch_command(
        "/pinch * -> The Linux native compliance engine. CIS, STIG - audit, remediate, report. --id kompli --apply"
    )
    assert parsed_full["old"] == "*" and parsed_full["id"] == "kompli" and parsed_full["apply_now"] is True
    prop_full = propose_pinch(
        repro_prompt="which ones?",
        observed_reply="The old first line.\nAnd a second line.",
        old_fragment=parsed_full["old"],
        new_fragment=parsed_full["new"],
        rule_id=parsed_full["id"],
        repro_messages=(
            ("user", "tell me about kompli"),
            ("assistant", "Kompli is a tool."),
            ("user", "which ones?"),
        ),
    )
    assert prop_full.status == "ready" and prop_full.receipt is not None
    assert prop_full.receipt.replace_full_reply is True
    assert len(prop_full.receipt.repro_messages) == 3
    y_full = tmp_path / "full_reply.yaml"
    save_policies_yaml(y_full, [prop_full.receipt])
    reloaded = load_policies_yaml(y_full)[0]
    assert reloaded.replace_full_reply is True
    assert reloaded.repro_messages == prop_full.receipt.repro_messages
    r_full = receipt_to_span_rule(reloaded)
    assert r_full.replace_full_reply is True
    assert r_full.sibling_prompts == ()
    assert r_full.required_after == "The Linux native compliance engine. CIS, STIG - audit, remediate, report."

    # Pre_Attention_MLP_RMSNorm must NOT emit a Post-Norm warning!
    man_pre = led1.export_peft(tmp_path / "pre_norm_check", include_objects=False)
    assert man_pre["norm_topology"] == "Pre_Attention_MLP_RMSNorm"
    assert man_pre["norm_warning"] is None

    # Divergence-point anchor skips matching token 0 (`"The"` trap) and guards token 1!
    p_toks = [1, 2, 3]
    with torch.no_grad():
        h_d = model.model(input_ids=torch.tensor([p_toks], dtype=torch.long)).last_hidden_state
        w0_top0 = int(torch.argmax(model.lm_head(h_d[:, -1:, :])[0, 0]).item())
        h_d1 = model.model(input_ids=torch.tensor([p_toks + [w0_top0]], dtype=torch.long)).last_hidden_state
        w0_top1 = int(torch.argmax(model.lm_head(h_d1[:, -1:, :])[0, 0]).item())
    diff_tok1 = (w0_top1 + 1) % 64
    ancs = _build_full_reply_off_anchors(model, p_toks, [w0_top0, diff_tok1, 5], "the_trap_test")
    assert len(ancs) == 1
    assert ancs[0].seq_ids == p_toks + [w0_top0]
    assert ancs[0].new_tok_id == diff_tok1 and ancs[0].old_tok_id == w0_top1
    assert ancs[0].tight_margin is True




