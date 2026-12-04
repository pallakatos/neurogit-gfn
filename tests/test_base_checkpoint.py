from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from gfn import authoring, studio
from gfn.authoring import PolicyReceipt, save_policies_yaml
from gfn.bundle import (
    BaseCheckpointDriftError,
    GFNBundle,
    StageRecord,
    base_checkpoint_digest,
    sha256_file,
)


class Tokenizer:
    chat_template = "template"
    special_tokens_map = {"eos_token": "</s>"}
    padding_side = "right"
    truncation_side = "right"
    backend_tokenizer = None
    init_kwargs = {"add_prefix_space": False}

    def __len__(self):
        return 2

    def get_vocab(self):
        return {"a": 0, "b": 1}

    def save_vocabulary(self, directory):
        path = Path(directory) / "vocab.txt"
        path.write_text("a\nb\n")
        return (str(path),)


def make_bundle(model, tok):
    stage = StageRecord("stage", 0, np.ones((2, 1)), np.ones((2, 1)), np.ones(1),
                        ["a"], {0: [0]}, {}, None)
    return GFNBundle("same-id", 1, 2, ["a", "b"], [stage], ffn_rel_path="linear",
                     base_weights_digest=base_checkpoint_digest(model, tok))


def test_fingerprint_detects_all_weights_and_tokenizer_and_survives_revert(tmp_path):
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2))
    tok = Tokenizer()
    bundle = make_bundle(model, tok)
    bundle.save(tmp_path, serving_dtype=torch.float32)
    loaded = GFNBundle.load(tmp_path)
    loaded.check_base(model, tok)
    reverted, _ = loaded.revert_rules({"b"})
    assert reverted.base_weights_digest == loaded.base_weights_digest
    with torch.no_grad():
        model[1].weight[1, 1] += 1
    with pytest.raises(BaseCheckpointDriftError):
        loaded.check_base(model, tok)
    loaded.check_base(model, tok, allow_base_drift=True)
    with torch.no_grad():
        model[1].weight[1, 1] -= 1
    tok.chat_template = "different"
    with pytest.raises(BaseCheckpointDriftError):
        loaded.check_base(model, tok)
    tok.chat_template = "template"
    tok.init_kwargs = {"add_prefix_space": True}
    with pytest.raises(BaseCheckpointDriftError):
        loaded.check_base(model, tok)
    loaded.base_weights_digest = None
    with pytest.raises(BaseCheckpointDriftError, match="no base fingerprint"):
        loaded.check_base(model, tok)


def test_rebase_uses_active_receipts_and_does_not_promote_failures(tmp_path, monkeypatch):
    model = torch.nn.Linear(2, 2)
    tok = Tokenizer()
    source = tmp_path / "source"
    bundle = make_bundle(model, tok)
    bundle.tombstoned_rule_ids.add("b")
    bundle.save(source)
    receipts = [PolicyReceipt(id=rid, scope="scope", repro_prompt="prompt",
                              observed_before="old", required_after="new") for rid in ("a", "b")]
    save_policies_yaml(source / "policies.yaml", receipts)
    (source / "bundle.lock.json").write_text(json.dumps({
        "policies_yaml_sha256": sha256_file(source / "policies.yaml")
    }))
    monkeypatch.setattr(studio, "load_causal_lm", lambda *a, **kw: (model, tok, torch.device("cpu")))
    monkeypatch.setattr(studio, "DirectChatHarness", lambda *a: None)
    seen = []

    def compile_book(*args, **kwargs):
        seen.append(([r.id for r in args[3]], kwargs["strict_verify"]))
        kwargs["out_dir"].mkdir()
        (kwargs["out_dir"] / "scorecard.json").write_text("{}")
        return {"passed": len(seen) > 1}

    monkeypatch.setattr(studio, "compile_policy_book", compile_book)
    out = tmp_path / "out"
    argv = ["rebase", "--bundle", str(source), "--onto", "new", "--out-dir", str(out), "--verify"]
    assert studio.main(argv) == 2
    assert not out.exists()
    assert studio.main(argv) == 0
    assert seen == [(["a"], True), (["a"], True)]
    assert (out / "scorecard.json").exists()
    (source / "policies.yaml").write_text("tampered")
    with pytest.raises(ValueError, match="policies.yaml SHA-256 mismatch"):
        studio.main(argv)


def test_check_base_and_blame_reject_drift(tmp_path, monkeypatch):
    model = torch.nn.Linear(2, 2)
    tok = Tokenizer()
    make_bundle(model, tok).save(tmp_path)
    monkeypatch.setattr(studio, "load_causal_lm", lambda *a, **kw: (model, tok, torch.device("cpu")))
    assert studio.main(["check-base", "--bundle", str(tmp_path), "--model", "same-id"]) == 0
    with torch.no_grad():
        model.weight[0, 0] += 1
    with pytest.raises(BaseCheckpointDriftError):
        studio.main(["check-base", "--bundle", str(tmp_path), "--model", "same-id"])
    with pytest.raises(BaseCheckpointDriftError):
        studio.main(["blame", "--bundle-dir", str(tmp_path), "--prompt", "test"])


def test_revert_updates_bundled_source_lock(tmp_path):
    model = torch.nn.Linear(2, 2)
    tok = Tokenizer()
    bundle = make_bundle(model, tok)
    bundle.save(tmp_path)
    receipts = [PolicyReceipt(id=rid, scope="scope", repro_prompt="prompt",
                              observed_before="old", required_after="new") for rid in ("a", "b")]
    source = tmp_path / "policies.yaml"
    save_policies_yaml(source, receipts)
    (tmp_path / "bundle.lock.json").write_text(json.dumps({"policies_yaml_sha256": sha256_file(source)}))
    assert studio.main(["revert", "--bundle-dir", str(tmp_path), "--rules", "b", "--policies", str(source)]) == 0
    lock = json.loads((tmp_path / "bundle.lock.json").read_text())
    assert lock["policies_yaml_sha256"] == sha256_file(source)
    assert lock["ledger_sha256"] == sha256_file(tmp_path / "gfn_ledger.npz")
    assert lock["active_rule_ids"] == ["a"] and not lock["ci_verification_passed"]


def test_all_no_op_rebase_produces_revertible_bundle(tmp_path, monkeypatch):
    model = torch.nn.Linear(2, 2)
    tok = Tokenizer()
    source = tmp_path / "source"
    make_bundle(model, tok).save(source)
    receipts = [PolicyReceipt(id=rid, scope="scope", repro_prompt="prompt",
                              observed_before="old", required_after="new") for rid in ("a", "b")]
    save_policies_yaml(source / "policies.yaml", receipts)

    class Backbone:
        layers_attr_path = "layers"
        ffn_rel_path = "linear"

        def get_layers(self, model):
            return [model]

        def get_ffn_proj(self, layer):
            return layer

    monkeypatch.setattr(studio, "load_causal_lm", lambda *a, **kw: (model, tok, torch.device("cpu")))
    monkeypatch.setattr(studio, "DirectChatHarness", lambda *a: None)
    monkeypatch.setattr(studio, "discover_backbone", lambda model: Backbone())

    def compile_book(*args, **kwargs):
        output = kwargs["out_dir"]
        output.mkdir()
        (output / "policies.yaml").write_bytes(kwargs["policies_yaml_path"].read_bytes())
        return {"passed": True, "status": "observed_no_op", "compiled_rule_count": 0}

    monkeypatch.setattr(studio, "compile_policy_book", compile_book)
    out = tmp_path / "rebased"
    assert studio.main(["rebase", "--bundle", str(source), "--onto", "new", "--out-dir", str(out)]) == 0
    rebased = GFNBundle.load(out)
    rebased.check_base(model, tok)
    assert rebased.rule_ids == ["a", "b"]
    assert not np.any(rebased.materialize_weight_deltas()[0])
    reverted, _ = rebased.revert_rules({"b"})
    assert reverted.active_rule_ids == ["a"]


def test_verified_no_op_checks_unseen_targets_and_guards(tmp_path, monkeypatch):
    model = torch.nn.Linear(2, 2)
    rec = PolicyReceipt(id="a", scope="scope", repro_prompt="prompt", observed_before="old", required_after="new")

    class Backbone:
        def get_layers(self, model):
            return [model]

        def get_ffn_proj(self, layer):
            return layer

    class Harness:
        def generation_max_new_tokens(self, count):
            return count

        def encode_prompt(self, prompt):
            return prompt

        def clean_first_line(self, text):
            return text

        def is_thinking_active(self):
            return False

    exp = {
        "cal_t_spans": [("cal", "new", "old")],
        "cal_e_spans": [],
        "cal_siblings": [],
        "verify_targets": [("unseen", "new", "old")],
        "verify_exceptions": [],
        "verify_siblings": [("guard", "keep")],
        "terminate_turn": False,
    }
    monkeypatch.setattr(authoring, "discover_backbone", lambda model: Backbone())
    monkeypatch.setattr(authoring, "_synthesize_paraphrases_for_receipt", lambda rec: exp)
    outputs = {"cal": "new", "unseen": "old", "guard": "keep"}
    monkeypatch.setattr(authoring, "batched_greedy_generate", lambda *a, **kw: [outputs[p] for p in a[2]])
    harness = Harness()
    harness.pad_id = 0
    harness.eos_set = {0}
    result = authoring.compile_policy_book(model, Tokenizer(), harness, [rec], tmp_path, torch.device("cpu"),
                                           dtype=torch.float32, strict_verify=True)
    assert not result["passed"]
    assert result["policies"][0]["status"] == "failed_verification"
    outputs["unseen"] = "new"
    outputs["guard"] = "keep appended"
    result = authoring.compile_policy_book(model, Tokenizer(), harness, [rec], tmp_path, torch.device("cpu"),
                                           dtype=torch.float32, strict_verify=True)
    assert not result["passed"]
    outputs["guard"] = "keep"
    result = authoring.compile_policy_book(model, Tokenizer(), harness, [rec], tmp_path, torch.device("cpu"),
                                           dtype=torch.float32, strict_verify=True)
    assert result["passed"] and result["status"] == "observed_no_op"
