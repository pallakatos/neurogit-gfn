"""Comprehensive unit & algebraic-contract tests for `gfn.block_ledger` and `gfn.span_commit`."""

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from gfn.block_ledger import (
    BaseFingerprintMismatchError,
    BlockCommit,
    BlockLedger,
    MergeConflictError,
    apply_block_adapter_from_disk,
    check_commit_overlap,
    compute_base_fingerprint,
    next_vllm_rank_cap,
)
from gfn.span_commit import (
    CommitAdmissionError,
    SpanCompileConfig,
    SpanEditRule,
    SpanExample,
    _build_field_bounded_edit_examples,
    _consistent_topk_tail_kl,
    apply_declarative_transform,
    compile_span_commit,
    compute_changed_token_mask,
    compute_paired_waiver_margin_loss,
    compute_payload_order_hinge,
    find_fused_decision_branch,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

# Byte-identity proof that ALL v1.0.7 core KKT solver & discovery/harness files remain 100% untouched.
UNTOUCHED_V107_CORE_SHA256: dict[str, str] = {
    "compiler.py": "a22415760dd7385a551017be93487af43d75a4899e481185c26f4ac2cfc61291",
    "kkt.py": "eb9630a15c17a74097ea98a1630d56ffdba056e94283d0d64595eefe2c55f1b0",
    "subspace.py": "2f24febe8ef0ce5ba6dce9664673c41c14f32d79332ffd3ac62dfef8fc6fd9d0",
    "discovery.py": "02f9d954a90cd31caaf8829876675c0e07e347afd26212288c7ecee9e6495997",
    "harness.py": "59aad00c79650c613a72170efd5b0d6b0b8cfe631e561e9e5994d8c261bbf451",
}


class _ToyMLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.gate = nn.Linear(d_model, d_ff, bias=False)
        self.up = nn.Linear(d_model, d_ff, bias=False)
        self.proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(F.silu(self.gate(x)) * self.up(x))


class _ToyBlock(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.input_layernorm = nn.LayerNorm(d_model)
        self.mlp = _ToyMLP(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(self.input_layernorm(x))


class _ToyDecoder(nn.Module):
    def __init__(self, vocab: int, d_model: int, d_ff: int, n_layers: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList([_ToyBlock(d_model, d_ff) for _ in range(n_layers)])

    def forward(self, input_ids: torch.Tensor, **_kw: Any) -> Any:
        h = self.embed_tokens(input_ids)
        for lay in self.layers:
            h = lay(h)
        return SimpleNamespace(last_hidden_state=h)


class _ToyLM(nn.Module):
    def __init__(self, vocab: int = 128, d_model: int = 16, d_ff: int = 48, n_layers: int = 3) -> None:
        super().__init__()
        self.config = SimpleNamespace(to_dict=lambda: {"vocab_size": vocab, "hidden_size": d_model, "num_layers": n_layers})
        self.model = _ToyDecoder(vocab, d_model, d_ff, n_layers)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def forward(self, input_ids: torch.Tensor, **_kw: Any) -> Any:
        h = self.model(input_ids=input_ids).last_hidden_state
        return SimpleNamespace(logits=self.lm_head(h), past_key_values=None)


class _WordTokenizer:
    """Deterministic space-sensitive tokenizer simulating BPE leading-space merges for boundary tests."""

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {"<eos>": 0}
        self._inv: dict[int, str] = {0: "<eos>"}
        self.eos_token_id = 0
        self.bos_token_id = None
        self.pad_token_id = 0
        self.chat_template = "toy-template-v1"
        self.all_special_tokens = ["<eos>"]

    @property
    def vocab_size(self) -> int:
        return max(128, len(self._vocab))

    def __len__(self) -> int:
        return len(self._vocab)

    def _id(self, piece: str) -> int:
        if piece not in self._vocab:
            idx = len(self._vocab)
            self._vocab[piece] = idx
            self._inv[idx] = piece
        return self._vocab[piece]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        # Split so leading spaces attach to the following word (mimicking BPE `' ML'`, `' RSA'`).
        pieces: list[str] = []
        i = 0
        while i < len(text):
            if text[i] == " " and i + 1 < len(text) and text[i + 1].isalnum():
                j = i + 1
                while j < len(text) and text[j].isalnum():
                    j += 1
                pieces.append(text[i:j])
                i = j
            elif text[i].isalnum():
                j = i + 1
                while j < len(text) and text[j].isalnum():
                    j += 1
                pieces.append(text[i:j])
                i = j
            else:
                pieces.append(text[i])
                i += 1
        return [self._id(p) for p in pieces]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(self._inv.get(int(i), "") for i in ids if not (skip_special_tokens and int(i) == 0))


def _make_commit(
    policy_id: str,
    seed: int,
    base_fp: dict[str, str],
    n_layers: int = 3,
    d_in: int = 48,
    d_out: int = 16,
    rank: int = 4,
    dtype_name: str = "float32",
) -> BlockCommit:
    g = torch.Generator().manual_seed(seed)
    factors = {
        li: (torch.randn((rank, d_in), generator=g), torch.randn((d_out, rank), generator=g) * 0.05)
        for li in range(n_layers)
    }
    return BlockCommit.create(
        policy_id=policy_id,
        base_fingerprint=base_fp,
        layers_attr_path="model.layers",
        ffn_rel_path="mlp.proj",
        peft_target_module="proj",
        norm_topology="pre_norm",
        num_layers=n_layers,
        rank=rank,
        dtype_name=dtype_name,
        recipe_sha256=hashlib.sha256(f"{policy_id}:{seed}".encode()).hexdigest(),
        factors=factors,
    )


def test_v107_core_files_byte_identical() -> None:
    for fname, expected in UNTOUCHED_V107_CORE_SHA256.items():
        actual = hashlib.sha256((REPO_ROOT / "gfn" / fname).read_bytes()).hexdigest()
        assert actual == expected, f"Core v1.0.7 file gfn/{fname} changed unexpectedly!"


def test_all_8_subsets_6_merge_orders_reverts_and_tombstones(tmp_path: Path) -> None:
    torch.manual_seed(7)
    model = _ToyLM()
    tok = _WordTokenizer()
    fp = compute_base_fingerprint(model, tokenizer=tok, model_id="toy/base")
    c1 = _make_commit("pol_a", 101, fp)
    c2 = _make_commit("pol_b", 202, fp)
    c3 = _make_commit("pol_c", 303, fp)

    # 1. Object store round-trip + tamper detection
    obj_dir = tmp_path / "objects"
    for c in (c1, c2, c3):
        c.save_object(obj_dir)
        reloaded = BlockCommit.load_object(obj_dir, c.commit_id)
        assert reloaded.commit_id == c.commit_id
        for li in c.factors:
            assert torch.equal(reloaded.factors[li][0], c.factors[li][0])
            assert torch.equal(reloaded.factors[li][1], c.factors[li][1])
    # Tamper one byte in factors.safetensors -> must fail closed!
    sf = obj_dir / c1.commit_id / "factors.safetensors"
    orig_bytes = sf.read_bytes()
    sf.write_bytes(orig_bytes[:-1] + bytes([orig_bytes[-1] ^ 0xFF]))
    with pytest.raises(ValueError, match="SHA-256"):
        BlockCommit.load_object(obj_dir, c1.commit_id)
    sf.write_bytes(orig_bytes)

    # 2. All 6 merge orders of {c1, c2, c3} produce BITWISE IDENTICAL safetensors & config!
    ref_dir = tmp_path / "perm_ref"
    ref_led = BlockLedger().add_commit(c1).add_commit(c2).add_commit(c3)
    ref_man = ref_led.export_peft(ref_dir)
    assert ref_man["total_rank"] == 12
    assert ref_man["min_vllm_max_lora_rank"] == 16
    for idx, perm in enumerate(itertools.permutations([c1, c2, c3])):
        led = BlockLedger()
        for item in perm:
            led = led.add_commit(item)
        pdir = tmp_path / f"perm_{idx}"
        man = led.export_peft(pdir)
        assert man["safetensors_sha256"] == ref_man["safetensors_sha256"]
        assert man["adapter_config_sha256"] == ref_man["adapter_config_sha256"]

    # 3. All 8 subsets + exact algebraic B_cat @ A_cat == sum(B_i @ A_i) + bitwise leave-one-out reverts!
    all_commits = [c1, c2, c3]
    for mask in range(8):
        subset = [all_commits[i] for i in range(3) if (mask >> i) & 1]
        led = BlockLedger()
        for c in subset:
            led = led.add_commit(c)
        comp, r_tot = led.compose_factors()
        assert r_tot == 4 * len(subset)
        if subset:
            for li in range(3):
                A_cat, B_cat = comp[li]
                lhs = B_cat.double() @ A_cat.double()
                rhs = sum(c.factors[li][1].double() @ c.factors[li][0].double() for c in subset)
                assert torch.allclose(lhs, rhs, atol=1e-12)
        sdir = tmp_path / f"sub_{mask}"
        man = led.export_peft(sdir)
        assert man["empty_route_to_base"] == (len(subset) == 0)

    # Leave-one-out reverts match clean 2-commit builds bit-for-bit!
    for drop_c, keep_pair in ((c1, [c2, c3]), (c2, [c1, c3]), (c3, [c1, c2])):
        rev_man = ref_led.revert(drop_c.commit_id).export_peft(tmp_path / f"rev_{drop_c.policy_id}")
        clean_led = BlockLedger().add_commit(keep_pair[0]).add_commit(keep_pair[1])
        clean_man = clean_led.export_peft(tmp_path / f"clean_{drop_c.policy_id}")
        assert rev_man["safetensors_sha256"] == clean_man["safetensors_sha256"]
        assert rev_man["adapter_config_sha256"] == clean_man["adapter_config_sha256"]

    # 4. Duplicate cherry-pick is idempotent; stale-branch merge NEVER resurrects retired commit!
    dup = ref_led.cherry_pick(c1)
    assert dup.active_ids == ref_led.active_ids
    branch_retired = ref_led.revert(c2.commit_id, retire=True)
    branch_stale = BlockLedger().add_commit(c1).add_commit(c2)
    merged = branch_retired.merge(branch_stale)
    assert c2.commit_id not in merged.active_ids
    assert c2.commit_id in merged.retired_ids
    assert set(merged.active_ids) == {c1.commit_id, c3.commit_id}

    # 5. Conflicting commits for same logical policy_id fail closed!
    c1_alt = _make_commit("pol_a", 999, fp)
    with pytest.raises(MergeConflictError):
        ref_led.add_commit(c1_alt)

    # 6. Rank cap fails closed rather than silently truncating!
    with pytest.raises(ValueError, match="exceeds max_rank_cap"):
        ref_led.export_peft(tmp_path / "overcap", max_rank_cap=8)
    assert next_vllm_rank_cap(12) == 16
    assert next_vllm_rank_cap(80) == 128

    # 7. Cold disk loader verifies base fingerprint (1 changed weight or template fails closed!)
    x = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    with torch.no_grad():
        lg_base = model(input_ids=x).logits.clone()
    with apply_block_adapter_from_disk(model, ref_dir, tokenizer=tok, verify_base=True) as meta:
        assert meta["loaded_layers"] == [0, 1, 2]
        assert meta["total_rank"] == 12
        with torch.no_grad():
            lg_adapted = model(input_ids=x).logits.clone()
    assert not torch.allclose(lg_base, lg_adapted), "Loaded adapter had zero effect on logits!"

    # Mutate template -> verify_base must fail closed!
    tok.chat_template = "tampered-template"
    with pytest.raises(BaseFingerprintMismatchError):
        with apply_block_adapter_from_disk(model, ref_dir, tokenizer=tok, verify_base=True):
            pass
    tok.chat_template = "toy-template-v1"
    # Mutate 1 weight -> verify_base must fail closed!
    with torch.no_grad():
        model.lm_head.weight[0, 0] += 1e-3
    with pytest.raises(BaseFingerprintMismatchError):
        with apply_block_adapter_from_disk(model, ref_dir, tokenizer=tok, verify_base=True):
            pass


def test_declarative_transform_multi_occurrence_insert_delete_and_bpe_mask() -> None:
    tok = _WordTokenizer()
    rule = SpanEditRule(
        policy_id="crypto-policy",
        repro_prompt="Generate key",
        old_patterns=(r"\bOLDALG\b",),
        replacement="NEWALG-65",
        delete_patterns=(r"\s+-legacyopt\s+\S+",),
        implicit_insert_rules=((r"genkey(?=\s+-out\b)", " -alg NEWALG-65"),),
    )

    # 1. Multi-occurrence replacement (no prose/code split-brain!) + distant suffix deletion
    raw = "Use OLDALG for keys:\ngenkey -alg OLDALG -out k.pem -legacyopt bits:2048\n"
    after, mode, n_ed = apply_declarative_transform(raw, rule)
    assert mode == "replaced" and n_ed == 2
    assert "OLDALG" not in after and "-legacyopt" not in after
    assert after.count("NEWALG-65") == 2

    # 2. Implicit-default insertion when old_pattern is completely absent (bf16 missing-flag case!)
    raw_imp = "genkey -out k.pem -cipher aes\n"
    after_imp, mode_imp, n_imp = apply_declarative_transform(raw_imp, rule)
    assert mode_imp == "inserted" and n_imp == 1
    assert "genkey -alg NEWALG-65 -out k.pem" in after_imp

    # 3. Protected `before` slot inside JSON edit NEVER modified and NEVER masked!
    raw_json = '{"before": "genkey -alg OLDALG -out k.pem", "after": "genkey -alg OLDALG -out k.pem"}'
    after_json, mode_j, _ = apply_declarative_transform(raw_json, rule, only_after_marker='"after"')
    assert mode_j == "replaced"
    assert '"before": "genkey -alg OLDALG -out k.pem"' in after_json
    assert '"after": "genkey -alg NEWALG-65 -out k.pem"' in after_json
    prot_chars = after_json.find('"after"') + len('"after"')
    c_ids, mask, mtoks = compute_changed_token_mask(tok, raw_json, after_json, protected_prefix_chars=prot_chars)
    assert mask[-1] == 0, "EOS token must never be supervised by policy CE!"
    assert any("NEWALG" in t for t in mtoks)
    # Every token inside `"before": ...` must have mask == 0
    prot_len = len(tok.encode(after_json[:prot_chars]))
    assert sum(mask[:prot_len]) == 0


def test_consistent_topk_tail_kl_exact_zero_and_non_negative() -> None:
    torch.manual_seed(0)
    logits0 = torch.randn(5, 100)
    logp0 = F.log_softmax(logits0, dim=-1)
    top_lp0, top_idx = torch.topk(logp0, k=16, dim=-1)
    top_p0 = torch.exp(top_lp0)
    p_tail0 = (1.0 - top_p0.sum(dim=-1)).clamp(min=1e-12)
    item = {"top_idx": top_idx, "top_p0": top_p0, "top_lp0": top_lp0, "p_tail0": p_tail0, "lp_tail0": torch.log(p_tail0)}
    # Identical distribution -> exact 0.0 KL
    kl_same = _consistent_topk_tail_kl(logp0, item)
    assert torch.allclose(kl_same, torch.zeros_like(kl_same), atol=1e-6)
    # Perturbed distribution -> strictly positive KL
    logp1 = F.log_softmax(logits0 + 0.5 * torch.randn_like(logits0), dim=-1)
    kl_diff = _consistent_topk_tail_kl(logp1, item)
    assert (kl_diff > 0).all()


def test_compile_span_commit_end_to_end_on_toy_model(tmp_path: Path) -> None:
    torch.manual_seed(123)
    model = _ToyLM(vocab=128, d_model=16, d_ff=48, n_layers=3)
    tok = _WordTokenizer()

    rule = SpanEditRule(
        policy_id="toy-rule",
        repro_prompt="run command",
        old_patterns=(r"alpha",),
        replacement="beta",
    )
    p_ids = tok.encode("user: run command\nassistant: ")
    c_ids = tok.encode("use beta now") + [0]
    fp_before = compute_base_fingerprint(model, tokenizer=tok, model_id="toy/e2e")
    mask = [0] * len(c_ids)
    mask[1] = 1  # supervise ` beta`
    ex_on = SpanExample(kind="ON", source_tag="on", prompt_ids=p_ids, completion_ids=c_ids, policy_mask=mask, target_text="use beta now")
    ex_off = SpanExample(kind="OFF", source_tag="off", prompt_ids=p_ids, completion_ids=c_ids, policy_mask=[0] * len(c_ids), target_text="use alpha now")

    cfg = SpanCompileConfig(rank=2, epochs=4, lr=5e-3, kl_top_k=16, serving_dtype="float32", seed=7)
    progress_log: list[str] = []
    commit1 = compile_span_commit(
        model, tok, rule, model_id="toy/e2e", cfg=cfg, examples=[ex_on, ex_off], progress_cb=progress_log.append
    )
    commit2 = compile_span_commit(model, tok, rule, model_id="toy/e2e", cfg=cfg, examples=[ex_on, ex_off])

    # Progress callback emits caching, per-epoch, and post-cast admission lines
    assert any("[2/4]" in m for m in progress_log)
    assert sum("[3/4] Epoch" in m for m in progress_log) == cfg.epochs
    assert any("[4/4]" in m for m in progress_log)

    # Base model weights must remain 100% untouched after compilation!
    assert compute_base_fingerprint(model, tokenizer=tok, model_id="toy/e2e") == fp_before
    # Compiling twice with the same seed is bitwise-reproducible!
    assert commit1.commit_id == commit2.commit_id
    assert commit1.diagnostics["epoch_history"][-1]["span_ce"] < commit1.diagnostics["epoch_history"][0]["span_ce"]

    # Export and cold-reload cleanly
    out_dir = tmp_path / "exported"
    BlockLedger().add_commit(commit1).export_peft(out_dir)
    with apply_block_adapter_from_disk(model, out_dir, tokenizer=tok, verify_base=True) as meta:
        assert meta["total_rank"] == 2
        assert meta["loaded_layers"] == [0, 1, 2]

    # Static overlap helper detects conflicting shared selectors
    overlaps = check_commit_overlap(
        [
            {"policy_id": "a", "old_patterns": [r"\bOLD\b"], "replacement": "X"},
            {"policy_id": "b", "old_patterns": [r"\bOLD\b"], "replacement": "Y"},
        ]
    )
    assert len(overlaps) == 1


def test_field_bounded_reversed_json_preserves_before_and_protects_kl() -> None:
    tok = _WordTokenizer()
    rule = SpanEditRule(
        policy_id="endpoint-rule",
        repro_prompt="Set endpoint",
        old_patterns=(r"https://old\.example",),
        replacement="https://gw.internal.corp/v4",
        observed_before='url = "https://old.example"',
        required_after='url = "https://gw.internal.corp/v4"',
    )
    exs, prot_pairs = _build_field_bounded_edit_examples(tok, rule, SpanCompileConfig())
    by_tag = {e.source_tag: e for e in exs}
    assert {
        "json_before_after",
        "json_after_before",
        "unified_diff",
        "unified_diff_indented",
        "search_replace_block",
        "search_replace_indented",
    } <= set(by_tag)

    # Protected-slot ContrastPairs must include col-0 + 4-space indented SEARCH, unified diff, and both JSON key orders!
    ptags = {p.tag for p in prot_pairs}
    assert {
        "prot_search_col0",
        "prot_search_indent4",
        "prot_diff_indent4",
        "prot_json_before",
        "prot_json_reversed",
    } <= ptags
    assert all(p.pair_kind == "protected_slot" for p in prot_pairs)

    # Reversed key order MUST keep `"before"` byte-identical and 100% protected (policy_mask=0, protected_mask=1)!
    rev = by_tag["json_after_before"]
    parsed = json.loads(rev.target_text)
    assert parsed["before"] == 'url = "https://old.example"'
    assert parsed["after"] == 'url = "https://gw.internal.corp/v4"'
    assert len(rev.protected_mask) == len(rev.policy_mask)
    for pm, pr in zip(rev.policy_mask, rev.protected_mask, strict=False):
        assert pm + pr == 1


def test_fused_decision_branch_order_hinge_and_paired_waiver_margin() -> None:
    tok = _WordTokenizer()
    branch = find_fused_decision_branch(tok, "cmd -alg OLD -out k", "cmd -alg NEW -out k")
    assert branch is not None
    shared_pfx, old_id, new_id = branch
    assert tok.decode(shared_pfx) == "cmd -alg"
    assert tok.decode([old_id]) == " OLD"
    assert tok.decode([new_id]) == " NEW"

    # Full-replacement-span expansion covers shared-prefix replacement tokens coherently
    ids_exp, mask_exp, _ = compute_changed_token_mask(
        tok,
        "set https api old",
        "set https gw internal",
        include_boundary_token=False,
        replacement_text="https gw internal",
    )
    assert sum(mask_exp) == 3  # ` https`, ` gw`, ` internal` all supervised as one coherent unit!
    assert mask_exp[0] == 0 and mask_exp[-1] == 0  # `set` and EOS stay KL-anchored!

    # Payload ordering hinge penalizes rival payload token even after CE saturation
    logits = torch.zeros((4, 32), requires_grad=True)
    l_ord = compute_payload_order_hinge(logits, [(1, 5, [6, 7]), (2, 6, [5, 7])], margin=4.0)
    assert float(l_ord.item()) > 3.5
    l_ord.backward()
    assert float(logits.grad[1, 5].item()) < 0.0  # pushes correct token up
    assert float(logits.grad[1, 6].item()) > 0.0 or float(logits.grad[1, 7].item()) > 0.0  # pushes rival down

    # Paired waiver margin loss: pushes m_on UP and m_off DOWN when below target, AND resists +38 overshoot!
    m_on = torch.tensor(2.0, requires_grad=True)
    m_off = torch.tensor(1.5, requires_grad=True)
    loss_p = compute_paired_waiver_margin_loss(m_on, m_off, m0_off=-3.0, margin_on=4.0, margin_gap=5.0)
    loss_p.backward()
    assert float(m_on.grad.item()) < 0.0   # pushes m_on UP
    assert float(m_off.grad.item()) > 0.0  # pushes m_off DOWN

    m_over = torch.tensor(30.0, requires_grad=True)
    m_off_ok = torch.tensor(-4.0, requires_grad=True)
    loss_over = compute_paired_waiver_margin_loss(m_over, m_off_ok, m0_off=-3.0, margin_on=4.0, margin_gap=5.0, margin_cap=8.0)
    loss_over.backward()
    assert float(m_over.grad.item()) > 0.0  # bounded cap actively resists +30 runaway overshoot!


def test_strict_admission_gate_rejects_unconverged_commit_cleanly() -> None:
    torch.manual_seed(9)
    model = _ToyLM(vocab=128, d_model=16, d_ff=48, n_layers=3)
    tok = _WordTokenizer()
    p_ids = tok.encode("user: go\nassistant: ")
    c_ids = tok.encode("emit beta now") + [0]
    fp_before = compute_base_fingerprint(model, tokenizer=tok, model_id="toy/gate")
    ex = SpanExample(kind="ON", source_tag="on", prompt_ids=p_ids, completion_ids=c_ids, policy_mask=[0, 1, 0, 0], target_text="emit beta now")
    rule = SpanEditRule(policy_id="fail-gate", repro_prompt="go", old_patterns=(r"alpha",), replacement="beta")
    # 0 epochs -> span_ce stays high (~4.85) -> strict_admission must raise CommitAdmissionError & leave W0 untouched!
    cfg = SpanCompileConfig(rank=2, epochs=0, kl_top_k=16, serving_dtype="float32", strict_admission=True, max_final_span_ce=0.05)
    with pytest.raises(CommitAdmissionError):
        compile_span_commit(model, tok, rule, model_id="toy/gate", cfg=cfg, examples=[ex])
    assert compute_base_fingerprint(model, tokenizer=tok, model_id="toy/gate") == fp_before

    # Admission-only thresholds must NOT alter `recipe_sha256` (so identical trained weights share identical commit_id!)
    cfg_a = SpanCompileConfig(rank=4, epochs=9, strict_admission=False, max_final_span_ce=0.1, max_cast_margin_drift=1.0)
    cfg_b = SpanCompileConfig(rank=4, epochs=9, strict_admission=True, max_final_span_ce=0.02, max_cast_margin_drift=0.2)
    assert rule.recipe_sha256(cfg_a) == rule.recipe_sha256(cfg_b)

    # Dead-band C1 squared hinge has EXACT 0.0 loss and 0.0 gradient once satisfied!
    m_on_db = torch.tensor(6.5, requires_grad=True)
    m_off_db = torch.tensor(-23.0, requires_grad=True)
    l_db = compute_paired_waiver_margin_loss(m_on_db, m_off_db, m0_off=-23.0, margin_on=4.0, margin_gap=5.0, margin_cap=8.0)
    assert float(l_db.item()) == 0.0
    l_db.backward()
    assert float(m_on_db.grad.item()) == 0.0 and float(m_off_db.grad.item()) == 0.0

    # Shared-prefix waiver anchor extracts BOTH declared `old_patterns` (`OLD`) AND unseen 2nd alternative (`ALT`)!
    from gfn.span_commit import _extract_off_decision_anchors

    r_pfx = SpanEditRule(
        policy_id="alg-policy",
        repro_prompt="gen key",
        old_patterns=(r"\bOLD\b",),
        replacement="NEW",
        observed_before="tool genkey -alg OLD -out k",
        required_after="tool genkey -alg NEW -out k",
    )
    waiv_txt = "tool genkey -alg OLD -out k\nOr alternatively:\ntool genkey -alg ALT -out k\n"
    ancs = _extract_off_decision_anchors(tok, r_pfx, p_ids, waiv_txt, "w0", shared_pfx_text="tool genkey -alg")
    anchored_old_toks = {tok.decode([a.old_tok_id]).strip() for a in ancs}
    assert {"OLD", "ALT"} <= anchored_old_toks

