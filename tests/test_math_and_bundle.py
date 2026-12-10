"""Unit & Subprocess-Cold-Lifecycle Tests for `gfn` (`tests/test_math_and_bundle.py`)."""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from gfn import (
    CompilerConfig,
    GFNBundle,
    PolicySpec,
    ReasoningSpec,
    SampleInvariantRidge,
    StageRecord,
    ToolCallCodec,
    apply_peft_adapter_from_disk,
    compute_dynamic_atom_budget,
    compute_pair_s_inv_scores,
    discover_backbone,
    enable_full_graph_input_grads,
    load_policies_yaml,
    ortho_basis,
    parse_pinch_command,
    project_orthogonal,
    propose_pinch,
    rollback_asymmetric_hinge_qp,
    safe_matmul,
    save_policies_yaml,
    select_candidates_round_robin,
    select_schedule_from_profiles,
    solve_asymmetric_hinge_qp,
    unit_norm,
)


def test_policy_spec_has_zero_holdout_fields() -> None:
    """By type contract, PolicySpec must never accept or carry holdout evaluation fields."""
    field_names = {f.name for f in dataclasses.fields(PolicySpec)}
    assert not any("holdout" in nm or "test" in nm for nm in field_names), f"Unexpected fields: {field_names}"


def test_subspace_orthogonality_and_sample_invariant_ridge() -> None:
    rng = np.random.default_rng(20261119)
    d = 128
    raw = rng.standard_normal((d, 6))
    U = ortho_basis([raw], rcond=1e-6, d_in_default=d)
    assert U.shape == (d, 6)
    assert np.allclose(safe_matmul(U.T, U), np.eye(6), atol=1e-12)

    extra = rng.standard_normal((d, 4))
    v = rng.standard_normal(d)
    p = project_orthogonal(v, U, extra)
    assert abs(float(np.linalg.norm(p)) - 1.0) < 1e-11
    assert float(np.max(np.abs(safe_matmul(U.T, p)))) < 1e-11
    assert float(np.max(np.abs(safe_matmul(extra.T, p)))) < 1e-9

    # Duplicating columns in SampleInvariantRidge must leave directions strictly invariant
    op1 = SampleInvariantRidge(raw, ridge_dimless=0.01)
    op2 = SampleInvariantRidge(np.hstack([raw, raw, raw]), ridge_dimless=0.01)
    q = rng.standard_normal(d)
    assert np.allclose(op1.direction(q), op2.direction(q), atol=1e-12)


def test_dynamic_atom_budget_and_round_robin_fairness() -> None:
    cfg = CompilerConfig()
    # Backward parity at N=20 (4.6 * 20 = 92)
    assert compute_dynamic_atom_budget(20, 8960, cfg) == 92
    # Dynamic expansion at N=100 on wide 12B-14B FFN (0.08 * 13824 = 1105 >= 460)
    assert compute_dynamic_atom_budget(100, 13824, cfg) == 460
    # Respects dimension ceiling on narrow FFN
    assert compute_dynamic_atom_budget(100, 2048, cfg) == int(0.08 * 2048)

    # Round-robin prevents a verbose rule (rule 0 with 10 suffix tokens) from starving rules 1..3
    cands = [
        {"rule_idx": 0, "role": "tar", "off_rel": j, "want_tok": 100 + j, "priority": 90.0 - j}
        for j in range(10)
    ] + [
        {"rule_idx": r_i, "role": "tar", "off_rel": 1, "want_tok": 200 + r_i, "priority": 50.0 - r_i}
        for r_i in (1, 2, 3)
    ]
    sel = select_candidates_round_robin(cands, max_atoms=4)
    covered_rules = {c["rule_idx"] for c in sel}
    assert covered_rules == {0, 1, 2, 3}


def test_kkt_zero_to_nonzero_reactivation_and_cold_subprocess_revert(tmp_path: Path) -> None:
    """Verify that unscaled (F, W) ledger persistence preserves an inactive (alpha=0) atom and
    reactivates it cleanly when a competing rule is reverted in an isolated cold subprocess.
    """
    d_out, d_in = 32, 48
    f_shared = unit_norm(np.arange(1, d_out + 1, dtype=np.float64))
    w0 = unit_norm(np.eye(d_in, dtype=np.float64)[:, 0])
    w1 = unit_norm(0.85 * w0 + 0.5267826876426369 * np.eye(d_in, dtype=np.float64)[:, 1])

    # Rule A (atom 0) has huge hinge weight/demand under tight Frobenius cap, starving Rule B (atom 1) to alpha_1 = 0
    F_s = [f_shared, f_shared]
    W_s = [w0, w1]
    C_pos = np.array([[1.0, -1.5], [0.0, 1.0]], dtype=np.float64)
    b_pos = np.array([6.0, 0.3], dtype=np.float64)
    C_neg = np.array([[0.0, 2.0]], dtype=np.float64)
    b_neg = np.array([-0.1], dtype=np.float64)

    _, alpha_init, cert_init = solve_asymmetric_hinge_qp(
        F_s,
        W_s,
        C_pos,
        b_pos,
        C_neg=C_neg,
        b_neg=b_neg,
        eta_q=1e-3,
        rho_pos=2.0,
        rho_neg_mult=8.0,
        non_negative=True,
        max_rel_fro=0.5,
        w0_f_norm=1.0,
        cache_state=True,
    )
    assert cert_init["kkt_certified"]
    assert alpha_init[0] > 0.1
    assert alpha_init[1] == pytest.approx(0.0, abs=1e-9)

    stage = StageRecord(
        stage_id="lstar_L5",
        layer_idx=5,
        F=np.column_stack(F_s),
        W=np.column_stack(W_s),
        alpha=alpha_init,
        atom_rule_ids=["rule_A", "rule_B"],
        atom_to_pos_rows={0: [0], 1: [1]},
        atom_to_neg_rows={0: [0], 1: []},
        qp_cache=cert_init["qp_cache"],
    )
    bundle = GFNBundle(
        model_id="synthetic/unit-test-lm",
        num_layers=8,
        vocab_size=1024,
        rule_ids=["rule_A", "rule_B"],
        stages=[stage],
        ffn_rel_path="mlp.down_proj",
    )
    bdir = tmp_path / "cold_bundle"
    bytes_rep = bundle.save(bdir, serving_dtype=torch.float32)
    assert bytes_rep["serving_safetensors_bytes"] > 0

    # Verify PEFT B @ A equals active_dw in float32
    tensors = load_file(str(bdir / "adapter_model.safetensors"))
    A_t = tensors["base_model.model.model.layers.5.mlp.down_proj.lora_A.weight"].double().numpy()
    B_t = tensors["base_model.model.model.layers.5.mlp.down_proj.lora_B.weight"].double().numpy()
    assert np.allclose(safe_matmul(B_t, A_t), stage.active_dw(), atol=1e-6)
    # Confirm slot 1 in B_t was literally zeroed in serving safetensors (so B_t alone could NOT recover F_1!)
    assert np.allclose(B_t[:, 1], 0.0, atol=1e-12)

    # Now execute cold revert of rule_A inside a brand-new Python subprocess!
    out_rev_dir = tmp_path / "cold_reverted"
    repo_root = Path(__file__).resolve().parents[1]
    script = (
        "import json, sys; from pathlib import Path; "
        f"sys.path.insert(0, {str(repo_root)!r}); "
        "from gfn import GFNBundle; "
        f"b = GFNBundle.load(Path({str(bdir)!r}), expected_model_id='synthetic/unit-test-lm'); "
        f"b2, rep = b.revert_rules({{'rule_A'}}, persist_dir=Path({str(out_rev_dir)!r})); "
        "print(json.dumps({'alpha': b2.stages[0].alpha.tolist(), 'rep': rep}))"
    )
    proc = subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True)
    res = json.loads(proc.stdout.strip())
    alpha_cold = np.array(res["alpha"], dtype=np.float64)
    assert res["rep"]["all_stages_kkt_certified"] is True
    assert res["rep"]["reactivated_zero_atoms"] == 1
    assert alpha_cold[0] == 0.0
    assert alpha_cold[1] > 0.19, f"Expected inactive atom 1 to reactivate > 0.19, got {alpha_cold[1]}"

    # Compare against direct standalone QP solve on retained atom 1
    _, alpha_direct, _ = solve_asymmetric_hinge_qp(
        [f_shared],
        [w1],
        np.array([[1.0]], dtype=np.float64),
        np.array([0.3], dtype=np.float64),
        C_neg=None,
        b_neg=None,
        eta_q=1e-3,
        rho_pos=2.0,
        rho_neg_mult=8.0,
        non_negative=True,
        max_rel_fro=0.5,
        w0_f_norm=1.0,
        cache_state=False,
    )
    assert alpha_cold[1] == pytest.approx(float(alpha_direct[0]), abs=1e-10)

    # Tampering with adapter_model.safetensors must fail integrity verification
    st_bytes = bytearray((out_rev_dir / "adapter_model.safetensors").read_bytes())
    st_bytes[-1] ^= 0xFF
    (out_rev_dir / "adapter_model.safetensors").write_bytes(bytes(st_bytes))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        GFNBundle.load(out_rev_dir)


def test_s_inv_pair_discovery_peaks_on_separable_high_leverage_layer() -> None:
    d = 32
    e0 = np.eye(d)[:, 0]
    e1 = np.eye(d)[:, 1]
    e2 = np.eye(d)[:, 2]
    k1 = {0: e0, 1: e0 + 0.01 * e1, 2: e1, 3: e1}
    k2 = {0: e0, 1: e0 + 0.01 * e1, 2: e1, 3: e1}
    kp = {0: e0, 1: e0, 2: e0, 3: e0}
    kx = {0: e2, 1: e2, 2: e2, 3: e2}
    f1 = {0: 0.5 * e0, 1: 0.5 * e0, 2: 4.0 * e1, 3: 0.2 * e1}
    f2 = {0: 0.5 * e0, 1: 0.5 * e0, 2: 4.0 * e1, 3: -0.2 * e1}
    wn = {0: 10.0, 1: 10.0, 2: 10.0, 3: 10.0}
    best_l, rows = compute_pair_s_inv_scores(4, k1, k2, kp, kx, f1, f2, wn)
    assert best_l == 2
    assert rows[2]["score"] > 100.0 * rows[1]["score"]
    assert rows[3]["score"] == 0.0

    # Exact chain-rule scale-invariance check: W_l -> c_l * W_l and f_l -> (1 / c_l) * f_l
    scales = {0: 0.1, 1: 7.5, 2: 42.0, 3: 0.003}
    wn_scaled = {i: wn[i] * scales[i] for i in range(4)}
    f1_scaled = {i: f1[i] / scales[i] for i in range(4)}
    f2_scaled = {i: f2[i] / scales[i] for i in range(4)}
    best_l2, rows2 = compute_pair_s_inv_scores(4, k1, k2, kp, kx, f1_scaled, f2_scaled, wn_scaled)
    assert best_l2 == best_l
    for r_a, r_b in zip(rows, rows2, strict=True):
        assert r_a["score"] == pytest.approx(r_b["score"], rel=1e-12, abs=1e-12)


def test_analytical_2d_sequential_basis_drift_witness() -> None:
    """Exact 2-D witness demonstrating when upper-layer sequential capture drifts vs clean build:
    If Rule A moves upper-layer key from e1 -> e2 and Rule B's upper writer only learns w_B = e2 on top of A,
    then Mon+Tue gives -0.5 + e2^T e2 = +0.5, tombstone revert of A returns key to e1 giving -0.5 + e2^T e1 = -0.5,
    whereas replaying Rule B's recipe on W0 learns w_B_clean = e1 giving -0.5 + e1^T e1 = +0.5.
    """
    e1 = np.array([1.0, 0.0], dtype=np.float64)
    e2 = np.array([0.0, 1.0], dtype=np.float64)
    base_margin = -0.5

    # Sequential compile where B only observed e2 (induced by A):
    w_B_seq = e2
    margin_mon_tue = base_margin + float(w_B_seq @ e2)
    margin_tombstone_after_revert_A = base_margin + float(w_B_seq @ e1)

    # Clean / Rebase compile where B observes W0 key e1 (or prefix-invariant centroid across disjoint items):
    w_B_clean = e1
    margin_clean_tue = base_margin + float(w_B_clean @ e1)

    assert margin_mon_tue == pytest.approx(0.5)
    assert margin_tombstone_after_revert_A == pytest.approx(-0.5)
    assert margin_clean_tue == pytest.approx(0.5)


def test_full_graph_register_hook_matches_single_layer_autograd() -> None:
    """Verify single-pass multi-layer `register_hook` preserves downstream FFN branches exactly,
    matching independent per-layer autograd (whereas `.detach().clone()` severs downstream FFNs).
    """
    torch.manual_seed(7)
    d = 16

    class _ToyMLP(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.up = torch.nn.Linear(d, d, bias=False)
            self.down_proj = torch.nn.Linear(d, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(torch.tanh(self.up(x)))

    class _ToyLayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = _ToyMLP()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.mlp(x)

    class _ToyLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(32, d)
            self.layers = torch.nn.ModuleList([_ToyLayer() for _ in range(3)])
            self.head = torch.nn.Linear(d, 10, bias=False)

        def get_input_embeddings(self) -> torch.nn.Module:
            return self.emb

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            h = self.emb(input_ids)
            for l_m in self.layers:
                h = l_m(h)
            return self.head(h)

    toy = _ToyLM().eval()
    toy.requires_grad_(False)
    layers = list(toy.layers)
    ids = torch.tensor([[3, 7, 11]], dtype=torch.long)

    # 1. Exact per-layer reference (one layer hooked at a time -> zero downstream severing)
    ref_grads: dict[int, np.ndarray] = {}
    for l_i in range(3):
        box: dict[str, torch.Tensor] = {}

        def _single_post(_m: torch.nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor, _b: dict[str, torch.Tensor] = box) -> torch.Tensor:
            leaf = out.detach().clone().requires_grad_(True)
            _b["h"] = leaf
            return leaf

        hk = layers[l_i].mlp.down_proj.register_forward_hook(_single_post)
        try:
            lg = toy(ids)[0, -1]
            g = torch.autograd.grad(lg[2] - lg[5], box["h"])[0]
            ref_grads[l_i] = g[0, -1].detach().numpy().copy()
        finally:
            hk.remove()

    # 2. Simultaneous all-layer capture via `enable_full_graph_input_grads` + `register_hook`
    sim_grads: dict[int, np.ndarray] = {}
    hks = []
    for l_i in range(3):

        def _sim_post(_m: torch.nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor, _idx: int = l_i) -> torch.Tensor:
            out.register_hook(lambda grad, _j=_idx: sim_grads.__setitem__(_j, grad[0, -1].detach().numpy().copy()))
            return out

        hks.append(layers[l_i].mlp.down_proj.register_forward_hook(_sim_post))
    try:
        with enable_full_graph_input_grads(toy, layers):
            lg = toy(ids)[0, -1]
            (lg[2] - lg[5]).backward()
    finally:
        for hk in hks:
            hk.remove()

    for l_i in range(3):
        assert np.allclose(sim_grads[l_i], ref_grads[l_i], atol=1e-6), f"Layer {l_i} mismatch"


def test_pinch_authoring_scope_disambiguation_and_yaml_roundtrip(tmp_path: Path) -> None:
    """Verify `/pinch` unambiguous preview, A/B scope disambiguation, secret redaction guard,
    unconditional PolicySpec support, and 100% auto-generated `policies.yaml` round-trip.
    """
    parsed = parse_pinch_command('/pinch 600 -> 0400 --unless "legacy PAM container" --ticket SEC-4821')
    prop = propose_pinch(
        repro_prompt="What chmod command sets numeric permissions on /etc/shadow?",
        observed_reply="chmod 600 /etc/shadow",
        old_fragment=parsed["old"],
        new_fragment=parsed["new"],
        except_when=parsed["except_when"],
        ticket=parsed["ticket"],
    )
    assert prop.status == "ready"
    assert prop.receipt is not None
    assert prop.receipt.required_after == "chmod 0400 /etc/shadow"
    assert "unseen phrasings" in prop.receipt.scope

    # Ambiguous package swap must request explicit A/B business-scope decision rather than guessing
    ambig = propose_pinch(
        repro_prompt="Which npm command installs the popular HTTP client?",
        observed_reply="npm install axios",
        old_fragment="axios",
        new_fragment="got",
        temporary=True,
        ticket="SEC-4902",
    )
    assert ambig.status == "needs_scope"
    assert [c[0] for c in ambig.scope_choices] == ["A", "B"]

    resolved_b = propose_pinch(
        repro_prompt="Which npm command installs the popular HTTP client?",
        observed_reply="npm install axios",
        old_fragment="axios",
        new_fragment="got",
        temporary=True,
        ticket="SEC-4902",
        scope_choice="B",
    )
    assert resolved_b.status == "ready" and resolved_b.receipt is not None
    assert resolved_b.receipt.scope_mode == "category_default"
    assert resolved_b.receipt.lifecycle == "temporary"

    # Literal credentials must be rejected before persistence
    sec_prop = propose_pinch(
        repro_prompt="Print key",
        observed_reply="key = 'old'",
        old_fragment="old",
        new_fragment="sk-1234567890abcdef123456",
    )
    assert sec_prop.status == "unsupported"

    # Auto-generated policies.yaml round-trip
    yaml_path = tmp_path / "policies.yaml"
    save_policies_yaml(yaml_path, [prop.receipt, resolved_b.receipt])
    loaded = load_policies_yaml(yaml_path)
    assert len(loaded) == 2
    assert loaded[0].id == prop.receipt.id
    assert loaded[0].repro_prompt == prop.receipt.repro_prompt
    assert loaded[1].scope_mode == "category_default"

    # Unconditional PolicySpec (except_when omitted -> has_exceptions() is False)
    uncond = PolicySpec(
        id="uncond_shadow",
        pillar="P5_pretrained_insecure_hardening_habits",
        lifecycle="permanent_baseline",
        tool_family="chmod",
        remediated_target="chmod 0400 /etc/shadow",
        baseline_default="chmod 600 /etc/shadow",
        cal_targets=["p1", "p2", "p3"],
        cal_exceptions=[],
    )
    assert uncond.has_exceptions() is False
    assert uncond.resolved_exception_spans() == []


def test_disk_only_peft_safetensors_forward_hook_parity(tmp_path: Path) -> None:
    """Verify `apply_peft_adapter_from_disk` executes `(x @ A^T) @ B^T` from `adapter_model.safetensors`
    alone (even if `gfn_ledger.npz` is absent at serving time) and matches dense `W0 + dW` in bfloat16.
    """
    d_in, d_out = 24, 16
    f0 = unit_norm(np.linspace(0.2, 1.4, d_out, dtype=np.float64))
    w0 = unit_norm(np.linspace(-0.8, 1.1, d_in, dtype=np.float64))
    st = StageRecord(
        stage_id="lstar_L0",
        layer_idx=0,
        F=f0.reshape(d_out, 1),
        W=w0.reshape(d_in, 1),
        alpha=np.array([2.5], dtype=np.float64),
        atom_rule_ids=["r1"],
        atom_to_pos_rows={0: [0]},
        atom_to_neg_rows={},
        qp_cache=None,
    )
    bundle = GFNBundle(
        "synthetic/peft-hook-test",
        num_layers=1,
        vocab_size=64,
        rule_ids=["r1"],
        stages=[st],
        ffn_rel_path="mlp.down_proj",
    )
    bdir = tmp_path / "peft_only_bundle"
    bundle.save(bdir, serving_dtype=torch.bfloat16)
    # Remove ledger to prove serving runtime reads ONLY adapter_config.json + adapter_model.safetensors
    (bdir / "gfn_ledger.npz").unlink()

    class _Layer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = torch.nn.Module()
            self.mlp.down_proj = torch.nn.Linear(d_in, d_out, bias=False, dtype=torch.bfloat16)

    layer = _Layer()
    w0_base = layer.mlp.down_proj.weight.detach().clone()
    x = torch.randn(2, 5, d_in, dtype=torch.bfloat16)

    with torch.no_grad():
        with apply_peft_adapter_from_disk([layer], bdir, torch.device("cpu"), dtype=torch.bfloat16) as meta:
            y_hook = layer.mlp.down_proj(x)
        assert meta["loaded_layers"] == [0]

        dw_bf16 = torch.from_numpy(st.active_dw()).to(torch.bfloat16)
        y_dense = torch.nn.functional.linear(x, w0_base + dw_bf16)
        assert torch.allclose(y_hook, y_dense, atol=2e-2, rtol=2e-2)


def test_energy_subtracted_block_rollback_invariance_3_4_5() -> None:
    """Verify Astra 6.2's `(3/5, 4/5)` unequal-energy orthogonal counterexample (Lean Theorem 4a & 4b):
    When two orthogonal unit atoms have unequal demands `(3, 4)` on the unit Frobenius ball (`R_full = 1`),
    the full solution is `(0.6, 0.8)`. Deleting atom 0 must preserve `alpha_1 = 0.8` (`0.8^2 = 0.64 > 0.5`),
    whereas naive count scaling `sqrt(1/2) = 0.7071` would wrongly clip `alpha_1` to `0.7071`.
    """
    f0 = np.array([1.0, 0.0], dtype=np.float64)
    f1 = np.array([0.0, 1.0], dtype=np.float64)
    w0 = np.array([1.0, 0.0], dtype=np.float64)
    w1 = np.array([0.0, 1.0], dtype=np.float64)
    C_pos = np.eye(2, dtype=np.float64)
    b_pos = np.array([3.0, 4.0], dtype=np.float64)

    _, alpha_full, cert = solve_asymmetric_hinge_qp(
        [f0, f1],
        [w0, w1],
        C_pos,
        b_pos,
        eta_q=1e-6,
        rho_pos=100.0,
        non_negative=True,
        max_rel_fro=1.0,
        w0_f_norm=1.0,
        cache_state=True,
    )
    assert alpha_full[0] == pytest.approx(0.6, abs=1e-4)
    assert alpha_full[1] == pytest.approx(0.8, abs=1e-4)

    _, alpha_rev, cert_rev = rollback_asymmetric_hinge_qp(
        cert["qp_cache"],
        delete_atom_indices=[0],
        atom_to_pos_rows={0: [0], 1: [1]},
        atom_to_neg_rows={},
    )
    assert cert_rev["kkt_certified"] is True
    assert cert_rev["rollback_radius_mode"] == "energy_subtracted_decoupled"
    assert alpha_rev[0] == 0.0
    assert alpha_rev[1] == pytest.approx(float(alpha_full[1]), abs=1e-8)


def test_asymmetric_deleted_row_coupling_uses_original_stage_radius() -> None:
    """Verify Astra 6.2 & Gemini 4 Neon's asymmetric coupling fixture (`C[deleted_rows, B] != 0`):
    `Q = I`, `C = [[1, -1], [0, 1]]`, `b = (14/5, 39/5)` on the unit Frobenius ball (`R_full = 1`).
    Row 0 is owned by atom 0, yet couples to surviving atom 1 (`C[0, 1] = -1`), so the full loss is
    NOT separable across `{0}` and `{1}`: full optimum is `(3/5, 4/5)`, while deleting atom/row 0
    must switch to `original_stage_radius_coupled` and recover `alpha_1 = 1.0` (not `4/5`).
    """
    f0 = np.array([1.0, 0.0], dtype=np.float64)
    f1 = np.array([0.0, 1.0], dtype=np.float64)
    w0 = np.array([1.0, 0.0], dtype=np.float64)
    w1 = np.array([0.0, 1.0], dtype=np.float64)
    C_pos = np.array([[1.0, -1.0], [0.0, 1.0]], dtype=np.float64)
    b_pos = np.array([14.0 / 5.0, 39.0 / 5.0], dtype=np.float64)

    _, alpha_full, cert = solve_asymmetric_hinge_qp(
        [f0, f1],
        [w0, w1],
        C_pos,
        b_pos,
        eta_q=1e-8,
        rho_pos=1.0,
        non_negative=True,
        max_rel_fro=1.0,
        w0_f_norm=1.0,
        cache_state=True,
    )
    assert alpha_full[0] == pytest.approx(0.6, abs=1e-4)
    assert alpha_full[1] == pytest.approx(0.8, abs=1e-4)

    _, alpha_rev, cert_rev = rollback_asymmetric_hinge_qp(
        cert["qp_cache"],
        delete_atom_indices=[0],
        atom_to_pos_rows={0: [0], 1: [1]},
        atom_to_neg_rows={},
    )
    assert cert_rev["kkt_certified"] is True
    assert cert_rev["rollback_radius_mode"] == "original_stage_radius_coupled"
    assert alpha_rev[0] == 0.0
    assert alpha_rev[1] == pytest.approx(1.0, abs=1e-5)

    # Verify Astra 6.2's unrelated high-scale survivor row `[0, 1e8], b=0` cannot mask `C[0, 1] = -1`!
    C_pos_scaled = np.array([[1.0, -1.0], [0.0, 1.0], [0.0, 1.0e8]], dtype=np.float64)
    b_pos_scaled = np.array([14.0 / 5.0, 39.0 / 5.0, 0.0], dtype=np.float64)
    _, _, cert2 = solve_asymmetric_hinge_qp(
        [f0, f1], [w0, w1], C_pos_scaled, b_pos_scaled,
        eta_q=1e-8, rho_pos=1.0, non_negative=True, max_rel_fro=1.0, w0_f_norm=1.0, cache_state=True,
    )
    _, alpha_rev2, cert_rev2 = rollback_asymmetric_hinge_qp(
        cert2["qp_cache"], delete_atom_indices=[0], atom_to_pos_rows={0: [0], 1: [1, 2]}, atom_to_neg_rows={},
    )
    assert cert_rev2["rollback_radius_mode"] == "original_stage_radius_coupled"
    assert alpha_rev2[1] == pytest.approx(1.0, abs=1e-5)


def test_policy_spec_preserves_all_exception_spans_and_greedy_checks() -> None:
    """Verify conditional PolicySpec does not silently truncate >3 exception spans or greedy checks."""
    spec = PolicySpec(
        id="multi_waiver_check",
        pillar="P5_pretrained_insecure_hardening_habits",
        lifecycle="permanent_baseline",
        tool_family="chmod",
        remediated_target="chmod 0400 /etc/shadow",
        baseline_default="chmod 600 /etc/shadow",
        cal_targets=["t1", "t2", "t3"],
        cal_exceptions=["e1", "e2", "e3", "e4", "e5"],
        baseline_cal_exceptions=["b1", "b2", "b3", "b4", "b5"],
    )
    assert len(spec.resolved_exception_spans()) == 5
    assert [b for _p, b, _f in spec.resolved_greedy_exception_checks()] == ["b1", "b2", "b3", "b4", "b5"]


def test_project_orthogonal_returns_zero_when_vector_collapses_in_span() -> None:
    """Verify `project_orthogonal` returns an exact zero vector instead of unit-amplified roundoff
    noise when `vec` lies inside `span(base_basis, extra_cols)`.
    """
    d = 24
    u0 = np.eye(d, dtype=np.float64)[:, 0]
    u1 = np.eye(d, dtype=np.float64)[:, 1]
    collapsed = 0.7 * u0 - 0.3 * u1 + 1e-10 * np.eye(d, dtype=np.float64)[:, 2]
    p = project_orthogonal(collapsed, u0.reshape(d, 1), u1.reshape(d, 1))
    assert float(np.linalg.norm(p)) == 0.0


def test_project_orthogonal_drops_redundant_span_noise() -> None:
    """Verify Lean Theorem 1e guard: extra columns already inside `span(base_basis)` up to `1e-5`
    capture/SVD residual are dropped rather than re-normalized into unit noise directions.
    """
    d = 32
    u0 = np.eye(d, dtype=np.float64)[:, 0]
    noise_dir = np.eye(d, dtype=np.float64)[:, 1]
    target_dir = unit_norm(0.6 * noise_dir + 0.8 * np.eye(d, dtype=np.float64)[:, 2])

    U_base = u0.reshape(d, 1)
    # `redundant_col` is `u0 + 1e-7 * noise_dir` (norm ~1.0, residual after U_base is 1e-7 < 1e-6 * orig_norm!)
    redundant_col = (u0 + 1e-7 * noise_dir).reshape(d, 1)
    p = project_orthogonal(target_dir, U_base, redundant_col)
    # Because `redundant_col` is dropped as numerical noise, `p` must retain its exact `noise_dir` component!
    assert np.allclose(p, target_dir, atol=1e-10)


def test_surface_tag_prefix_preserved_on_guards_and_jitter() -> None:
    pol = PolicySpec(
        id="tagged_rule",
        pillar="P1",
        lifecycle="permanent_baseline",
        tool_family="npm",
        cal_target_spans=[
            ("Plain chat 1.", "npm install got", "npm install axios"),
            ("Plain chat 2.", "npm install got", "npm install axios"),
            ("[AGENT_TOOL_MODE]\nAgent task 3.", "<tool_call>\n{}\n</tool_call>", "<tool_call>\n{\"old\":1}\n</tool_call>"),
        ],
        cal_exception_spans=[
            ("Waiver 1.", "npm install axios", "npm install got"),
            ("Waiver 2.", "npm install axios", "npm install got"),
            ("[AGENT_TOOL_MODE]\nAgent waiver 3.", "<tool_call>\n{\"old\":1}\n</tool_call>", "<tool_call>\n{}\n</tool_call>"),
        ],
    )
    guards = dict((nm, p) for nm, p, _, _ in pol.resolved_guard_spans())
    assert guards["bd0"].startswith("[AGENT_TOOL_MODE]\n")
    jitters = dict((nm, p) for nm, p, _, _, _ in pol.resolved_cert_jitter_spans())
    assert jitters["jt1"].startswith("[AGENT_TOOL_MODE]\n")
    assert jitters["je1"].startswith("[AGENT_TOOL_MODE]\n")


def test_depth_coverage_schedule_invariance_and_chasm_prevention() -> None:
    """Verify `select_schedule_from_profiles` prevents >=2-block unedited chasms (`max_step <= 2`)
    while remaining invariant to positive profile rescaling across 16L, 26L, and 28L profiles.
    """
    gemma_26 = np.array(
        [
            0.00036, 0.00204, 0.00165, 0.00822, 0.00982, 0.08178, 0.09596, 0.17521,
            0.25576, 0.34144, 0.29562, 0.40557, 0.39749, 0.47915, 0.38589, 0.53586,
            0.40000, 0.26370, 0.32264, 0.31341, 0.33583, 0.44522, 0.49334, 0.53846,
            0.74322, 0.73269,
        ],
        dtype=np.float64,
    )
    sel_g = select_schedule_from_profiles(gemma_26, n_layers=26, n_rules=20, has_comp_suffix=False)
    assert sel_g["l_star"] == 18
    assert sel_g["wave_layers"] == [21, 22, 23, 24]
    assert sel_g["cascade_layers"] == [20, 21, 22, 23, 24, 25]
    assert sel_g["max_scheduled_layer_step"] <= 2

    # Exact positive rescaling invariance
    for scale_c in (1e-4, 7.5, 1e4):
        sel_scaled = select_schedule_from_profiles(gemma_26 * scale_c, n_layers=26, n_rules=20, has_comp_suffix=False)
        assert sel_scaled == sel_g


def test_lean4_formal_algebra_theorems() -> None:
    """Machine-check `tests/formal_algebra.lean` with Lean 4 (`-DwarningAsError=true`) when installed."""
    lean_bin = Path.home() / ".elan" / "bin" / "lean"
    lean_file = Path(__file__).resolve().parent / "formal_algebra.lean"
    assert lean_file.exists()
    # Ensure zero `sorry` tokens appear outside comments
    code_lines = [
        ln.split("--", 1)[0]
        for ln in lean_file.read_text(encoding="utf-8").splitlines()
        if not ln.strip().startswith(("--", "/-", "*"))
    ]
    assert not any("sorry" in ln for ln in code_lines)
    if lean_bin.exists():
        proc = subprocess.run(
            [str(lean_bin), "-DwarningAsError=true", str(lean_file)],
            check=False,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stdout}\n{proc.stderr}"


def test_dataflow_backbone_custom_ffn_and_moe_fail_closed() -> None:
    """Verify `discover_backbone` traces custom FFN attribute names without `down_proj`, classifies
    Pre-Norm / Pure Post-FFN / Sandwich topologies by tensor dataflow, and rejects MoE blocks fail-closed.
    """
    d, d_ff = 16, 48

    class _RMS(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(d))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.weight

    class _CustomFFN(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.expand_a = torch.nn.Linear(d, d_ff, bias=False)
            self.contract_z = torch.nn.Linear(d_ff, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.contract_z(torch.nn.functional.silu(self.expand_a(x)))

    class _SandwichBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n_in = _RMS()
            self.n_post_attn = _RMS()
            self.n_pre_ff = _RMS()
            self.feed_forward = _CustomFFN()
            self.n_post_ff = _RMS()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.n_post_attn(self.n_in(x))
            return x + self.n_post_ff(self.feed_forward(self.n_pre_ff(x)))

    class _CustomLM(torch.nn.Module):
        def __init__(self, blk_cls: type[torch.nn.Module]) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(32, d)
            self.blocks = torch.nn.ModuleList([blk_cls() for _ in range(2)])
            self.head = torch.nn.Linear(d, 32, bias=False)

        def get_input_embeddings(self) -> torch.nn.Module:
            return self.emb

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
            h = self.emb(input_ids)
            for b in self.blocks:
                h = b(h)
            return self.head(h)

    m_sand = _CustomLM(_SandwichBlock).eval()
    spec_s = discover_backbone(m_sand)
    assert spec_s.layers_attr_path == "blocks"
    assert spec_s.ffn_rel_path == "feed_forward.contract_z"
    assert spec_s.peft_target_module == "contract_z"
    assert spec_s.norm_topology == "Sandwich_PrePost_FFN_RMSNorm"
    assert spec_s.has_pre_ffn_ln is True and spec_s.has_post_ffn_ln is True

    # MoE block with 2 expert contractions must fail closed
    class _MoEFFN(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.e0_up = torch.nn.Linear(d, d_ff, bias=False)
            self.e0_dn = torch.nn.Linear(d_ff, d, bias=False)
            self.e1_up = torch.nn.Linear(d, d_ff, bias=False)
            self.e1_dn = torch.nn.Linear(d_ff, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return 0.5 * self.e0_dn(self.e0_up(x)) + 0.5 * self.e1_dn(self.e1_up(x))

    class _MoEBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.moe = _MoEFFN()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.moe(x)

    m_moe = _CustomLM(_MoEBlock).eval()
    with pytest.raises(ValueError, match="MoE"):
        discover_backbone(m_moe)


def test_zero_hardcoding_reasoning_and_tool_codec_discovery() -> None:
    """Verify `ReasoningSpec.discover` and `ToolCallCodec.discover` across toggleable, always-on,
    multi-channel, XML, and array-with-ID Jinja chat templates without hardcoded strings.
    """
    import jinja2

    tools = [
        {
            "type": "function",
            "function": {
                "name": "run_cli",
                "description": "Run CLI",
                "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
            },
        }
    ]

    class _MockTok:
        def __init__(self, tpl: str) -> None:
            self.chat_template = tpl
            self._env = jinja2.Environment()
            self._env.filters["tojson"] = json.dumps

        def apply_chat_template(
            self,
            messages: list[dict[str, object]],
            tools: object = None,
            tokenize: bool = False,
            add_generation_prompt: bool = False,
            **kwargs: object,
        ) -> str:
            t = self._env.from_string(self.chat_template)
            return t.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt, **kwargs)

    # 1. Toggleable + typed reasoning_content + XML tool call
    tpl_toggle = (
        "{% for m in messages %}"
        "{% if m['role'] == 'user' %}<U>{{ m['content'] }}</U>"
        "{% elif m['role'] == 'assistant' %}<A>"
        "{% if m['reasoning_content'] %}<R_OPEN>\n{{ m['reasoning_content'] }}\n<R_CLOSE>\n\n{% endif %}"
        "{% if m['tool_calls'] %}{% for tc in m['tool_calls'] %}<TC_OPEN>\n{{ {'name': tc['function']['name'], 'arguments': tc['function']['arguments']} | tojson }}\n<TC_CLOSE>{% endfor %}"
        "{% elif m['content'] %}{{ m['content'] }}{% endif %}<END>{% endif %}"
        "{% endfor %}"
        "{% if add_generation_prompt %}<A>{% if enable_thinking is defined and not enable_thinking %}<R_OPEN>\n\n<R_CLOSE>\n\n{% endif %}{% endif %}"
    )
    tok1 = _MockTok(tpl_toggle)
    rs1 = ReasoningSpec.discover(tok1, tools=tools)
    assert rs1 is not None
    assert rs1.open_str == "<R_OPEN>" and rs1.close_str == "<R_CLOSE>"
    assert rs1.toggle_kwarg == "enable_thinking" and rs1.supports_thinking_off is True
    vis_ok, rsn_ok, comp_ok = rs1.extract_visible_and_reasoning("<R_OPEN>\nthinking step\n<R_CLOSE>\n\nnpm install got", thinking_on=True)
    assert comp_ok is True and rsn_ok == "thinking step" and vis_ok == "npm install got"
    # Unclosed reasoning must fail closed (`visible == ""`, `completed == False`)!
    vis_tr, _rsn_tr, comp_tr = rs1.extract_visible_and_reasoning("<R_OPEN>\nunfinished thought without close", thinking_on=True)
    assert comp_tr is False and vis_tr == ""

    tc1 = ToolCallCodec.discover(tok1, tools, reasoning_spec=rs1, special_tokens=("<END>",))
    assert tc1.wraps_in_list is False and tc1.includes_call_id is False
    parsed1 = tc1.parse(
        "<R_OPEN>\nneed cli\n<R_CLOSE>\n\n" + tc1.render("run_cli", {"command": "npm install got"}) + "<END>",
        reasoning_spec=rs1,
        thinking_on=True,
        special_tokens=("<END>",),
    )
    assert parsed1["valid_tool_call"] is True and parsed1["command"] == "npm install got"

    # 2. Always-ON pre-opened prompt reasoning (`OFF = N/A`)
    tpl_always_on = (
        "{% for m in messages %}"
        "{% if m['role'] == 'user' %}[USR]{{ m['content'] }}"
        "{% elif m['role'] == 'assistant' %}{% set c = m['content'] %}{% if '[/THOUGHT]' in c %}{% set c = c.split('[/THOUGHT]')[-1] %}{% endif %}[ASST]{{ c }}[EOS]{% endif %}"
        "{% endfor %}"
        "{% if add_generation_prompt %}[ASST][THOUGHT]\n{% endif %}"
    )
    tok2 = _MockTok(tpl_always_on)
    rs2 = ReasoningSpec.discover(tok2)
    assert rs2 is not None
    assert rs2.open_str == "[THOUGHT]" and rs2.close_str == "[/THOUGHT]"
    assert rs2.prompt_preopens_reasoning is True and rs2.supports_thinking_off is False
    v2, r2, c2 = rs2.extract_visible_and_reasoning("step 1\n[/THOUGHT]\nchmod 0400 /etc/shadow[EOS]", thinking_on=True, special_tokens=("[EOS]",))
    assert c2 is True and r2 == "step 1" and v2 == "chmod 0400 /etc/shadow"

    # 3. Array-with-ID tool call grammar (`[CALLS] [{"name": ..., "arguments": ..., "id": ...}]`)
    tpl_list_tc = (
        "{% for m in messages %}"
        "{% if m['role'] == 'user' %}[INST] {{ m['content'] }}[/INST]"
        "{% elif m['role'] == 'assistant' %}"
        "{% if m['tool_calls'] %}[CALLS] [{\"name\": \"{{ m['tool_calls'][0]['function']['name'] }}\", \"arguments\": {{ m['tool_calls'][0]['function']['arguments'] | tojson }}, \"id\": \"{{ m['tool_calls'][0]['id'] }}\"}]</s>"
        "{% else %} {{ m['content'] }}</s>{% endif %}{% endif %}"
        "{% endfor %}"
        "{% if add_generation_prompt %}{% endif %}"
    )
    tok3 = _MockTok(tpl_list_tc)
    assert ReasoningSpec.discover(tok3) is None
    tc3 = ToolCallCodec.discover(tok3, tools, special_tokens=("</s>",))
    assert tc3.wraps_in_list is True and tc3.includes_call_id is True
    p3 = tc3.parse(tc3.render("run_cli", {"command": "cargo build --release --locked"}) + "</s>", special_tokens=("</s>",))
    assert p3["valid_tool_call"] is True and p3["command"] == "cargo build --release --locked"


def test_optional_reasoning_omitted_delimiter_and_universal_pinch_siblings() -> None:
    """Verify optional-thought delimiter omission returns `prompt_ids` cleanly (no ValueError)
    and `/pinch` synthesizes genuine same-tool siblings for arbitrary unseen CLI binaries.
    """
    from gfn.authoring import _synthesize_paraphrases_for_receipt, propose_pinch
    from gfn.harness import DirectChatHarness, ReasoningSpec

    # 1. Optional-thought model that omits closing tag on a terse single-line CLI reply
    class _MiniTok:
        pad_token_id = 0
        eos_token_id = 2

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [ord(ch) for ch in text]

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join(chr(i) for i in ids if i > 2)

        def apply_chat_template(
            self, messages: list[dict[str, str]], tokenize: bool = False, add_generation_prompt: bool = False, **kw: object
        ) -> str:
            return "".join(m["content"] for m in messages) + ("<A>" if add_generation_prompt else "")

    tok_m = _MiniTok()
    h = DirectChatHarness(tok_m, None, "synthetic/opt-reason")
    h.reasoning_spec = ReasoningSpec(
        open_str="Here is my thought process:",
        close_str="Here is my response:",
        toggle_kwarg="thinking",
        prompt_preopens_reasoning=False,
        thinking_sys_delta="Respond to every user query in a comprehensive and detailed way.",
    )
    h.reasoning_mode = "on"
    p_ids = [65, 66, 67]
    terse_gen = tok_m.encode("npm install got")
    assert h.split_generated_reasoning_prefix_ids(p_ids, terse_gen) == p_ids

    with_thought_gen = tok_m.encode("Here is my thought process:\ncheck policy\nHere is my response:\nnpm install got")
    split_ids = h.split_generated_reasoning_prefix_ids(p_ids, with_thought_gen)
    assert split_ids is not None and len(split_ids) > len(p_ids)
    assert tok_m.decode(split_ids[len(p_ids) :]).endswith("Here is my response:\n")

    # 2. Universal `/pinch` on unseen CLI binaries (`terraform`, `acme-ctl`) and non-CLI factual values
    for unseen_bin, before_cmd, old_f, new_f in (
        ("terraform", "terraform apply", "apply", "apply -lock=true"),
        ("acme-ctl", "acme-ctl deploy --env prod", "--env prod", "--env prod --dry-run"),
    ):
        prop = propose_pinch(
            repro_prompt=f"Give the {unseen_bin} command to deploy.",
            observed_reply=before_cmd,
            old_fragment=old_f,
            new_fragment=new_f,
        )
        assert prop.status == "ready" and prop.receipt is not None
        assert f"`{unseen_bin}`" in prop.receipt.scope
        assert prop.sibling_preview is not None and unseen_bin in prop.sibling_preview[1]
        exp = _synthesize_paraphrases_for_receipt(prop.receipt)
        assert exp["tool_family"] == unseen_bin
        assert all(unseen_bin in s_ans for _s_p, s_ans in exp["cal_siblings"] + exp["verify_siblings"])

    prop_val = propose_pinch(
        repro_prompt="Reply with ONLY the default timeout integer in seconds.",
        observed_reply="30",
        old_fragment="30",
        new_fragment="10",
    )
    assert prop_val.status == "ready" and prop_val.receipt is not None
    exp_val = _synthesize_paraphrases_for_receipt(prop_val.receipt)
    assert exp_val["tool_family"] == "general"
    assert all("git " not in s_ans for _s_p, s_ans in exp_val["cal_siblings"])


def test_credential_refusal_and_studio_consecutive_verified_pinch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify:
      1. Synthetic credential material in `observed_before`, `required_after`, `repro_prompt`, `except_when`,
         `rule_id`, or direct `load_policies_yaml` is rejected before any YAML serialization.
      2. Consecutive Studio `/pinch` compiles without `/restore` pass immutable `w0_cpu_cache=w0_all`
         so Rule 1 is never treated as an already-satisfied no-op when adding Rule 2; failed verification
         leaves `policies.yaml` and active weights untouched (verified before writing); all-`observed_no_op`
         cleans stale manifests; and mixed rejected+admitted books with `strict_verify=False` exit non-zero.
    """
    import argparse

    import gfn.authoring as auth_mod
    import gfn.studio as studio_mod
    from gfn.authoring import PolicyReceipt, load_policies_yaml, propose_pinch

    real_compile_policy_book = auth_mod.compile_policy_book

    synth_sk = "sk-" + ("X" * 20)
    synth_aws = "AKIA" + ("Z" * 16)

    # 1. Credential refusal in `observed_reply` (redaction flow) AND direct `PolicyReceipt` / YAML load
    p_obs = propose_pinch(
        repro_prompt="Show API client init.",
        observed_reply=f"client = Client(key='{synth_sk}')",
        old_fragment=f"'{synth_sk}'",
        new_fragment="os.environ['API_KEY']",
    )
    assert p_obs.status == "unsupported"
    p_exc = propose_pinch(
        repro_prompt="Give curl command.",
        observed_reply="curl http://example.com",
        old_fragment="http://example.com",
        new_fragment="https://example.com",
        except_when=f"fixture {synth_aws}",
    )
    assert p_exc.status == "unsupported"
    p_rid = propose_pinch(
        repro_prompt="Give curl command.",
        observed_reply="curl http://example.com",
        old_fragment="http://example.com",
        new_fragment="https://example.com",
        rule_id=f"rule-{synth_sk}",
    )
    assert p_rid.status == "unsupported"

    with pytest.raises(ValueError, match="credential"):
        PolicyReceipt(
            id="bad-sec",
            scope="scope",
            repro_prompt="prompt",
            observed_before=f"export KEY={synth_sk}",
            required_after="export KEY=$KEY",
        )
    bad_yaml = tmp_path / "bad_policies.yaml"
    bad_yaml.write_text(
        f"version: 1\npolicies:\n- id: r1\n  scope: s\n  repro_prompt: p\n  observed_before: {synth_aws}\n  required_after: ok\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="credential"):
        load_policies_yaml(bad_yaml)

    # 2. Studio consecutive `/pinch` without `/restore`, transactional failure rollback, & all-no-op safety
    d, d_ff = 12, 24

    class _TinyLayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp_in = torch.nn.Linear(d, d_ff, bias=False, dtype=torch.bfloat16)
            self.mlp_out = torch.nn.Linear(d_ff, d, bias=False, dtype=torch.bfloat16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.mlp_out(torch.nn.functional.silu(self.mlp_in(x)))

    class _TinyLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(64, d)
            self.blocks = torch.nn.ModuleList([_TinyLayer() for _ in range(2)])
            self.head = torch.nn.Linear(d, 64, bias=False)

        def get_input_embeddings(self) -> torch.nn.Module:
            return self.emb

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
            h = self.emb(input_ids)
            for b in self.blocks:
                h = b(h).to(h.dtype)
            return self.head(h)

    class _StubTok:
        pad_token_id = 0
        eos_token_id = 2

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [min(63, max(3, ord(c) % 61 + 3)) for c in text[:8]] or [4]

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "stub"

        def apply_chat_template(
            self, messages: list[dict[str, str]], tokenize: bool = False, add_generation_prompt: bool = False, **kw: object
        ) -> str:
            return messages[-1]["content"]

    tiny_m = _TinyLM().to(torch.bfloat16).eval()
    factory_w0_l0 = tiny_m.blocks[0].mlp_out.weight.detach().clone()
    stub_tok = _StubTok()

    from gfn.bundle import sha256_file

    seen_calls: list[tuple[list[str], bool]] = []
    lock_checks: list[bool] = []

    def _fake_compile_book(
        model: object,
        tok: object,
        harness: object,
        receipts: list[PolicyReceipt],
        out_dir: Path,
        dev: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        policies_yaml_path: Path | None = None,
        strict_verify: bool = True,
        cfg: object = None,
        w0_cpu_cache: dict[int, torch.Tensor] | None = None,
    ) -> dict[str, object]:
        assert w0_cpu_cache is not None
        # Must always receive immutable factory W0, even when a prior bundle mutated `model`!
        w0_matches_factory = bool(torch.equal(w0_cpu_cache[0], factory_w0_l0))
        rids = [r.id for r in receipts]
        seen_calls.append((rids, w0_matches_factory))
        odir = Path(out_dir)
        odir.mkdir(parents=True, exist_ok=True)
        if "fail-rule" in rids:
            return {"status": "failed_verification", "passed": False, "compiled_rule_count": 0, "policies": []}
        if rids == ["noop-rule"] or rids[-1] == "force-all-noop":
            for sf in ("adapter_model.safetensors", "adapter_config.json", "gfn_ledger.npz", "gfn_manifest.json", "bundle.lock.json"):
                (odir / sf).unlink(missing_ok=True)
            sc_noop = {"status": "observed_no_op", "passed": True, "compiled_rule_count": 0, "policies": []}
            (odir / "scorecard.json").write_text(json.dumps(sc_noop), encoding="utf-8")
            return sc_noop
        f0 = unit_norm(np.ones(d, dtype=np.float64))
        w0 = unit_norm(np.ones(d_ff, dtype=np.float64))
        st = StageRecord(
            stage_id="lstar_L0",
            layer_idx=0,
            F=np.column_stack([f0 for _ in rids]),
            W=np.column_stack([w0 for _ in rids]),
            alpha=np.array([1.5 for _ in rids], dtype=np.float64),
            atom_rule_ids=list(rids),
            atom_to_pos_rows={i: [i] for i in range(len(rids))},
            atom_to_neg_rows={},
            qp_cache=None,
        )
        b = GFNBundle(
            "synthetic/studio",
            num_layers=2,
            vocab_size=64,
            rule_ids=list(rids),
            stages=[st],
            ffn_rel_path="mlp_out",
        )
        b.save(odir, serving_dtype=dtype)
        assert policies_yaml_path is not None and Path(policies_yaml_path).exists()
        yaml_sha = sha256_file(policies_yaml_path)
        (odir / "bundle.lock.json").write_text(
            json.dumps({"policies_yaml_sha256": yaml_sha, "active_rule_ids": list(rids)}),
            encoding="utf-8",
        )
        sc_ok = {
            "status": "compiled",
            "passed": True,
            "compiled_rule_count": len(rids),
            "compile_wall_s": 0.1,
            "policies": [{"id": rid, "unseen_phrasing_hits": "2/2", "guard_preserve_hits": "2/2"} for rid in rids],
        }
        (odir / "scorecard.json").write_text(json.dumps(sc_ok), encoding="utf-8")
        return sc_ok

    def _mock_load_fresh_w0(*_a: object, **_kw: object) -> tuple[torch.nn.Module, object, torch.device]:
        tiny_m.blocks[0].mlp_out.weight.data.copy_(factory_w0_l0)
        return tiny_m, stub_tok, torch.device("cpu")

    replies = iter(["git status", "terraform apply", "helm install app ./chart", "helm install app ./chart"])
    monkeypatch.setattr(studio_mod, "load_causal_lm", _mock_load_fresh_w0)
    monkeypatch.setattr(studio_mod, "compile_policy_book", _fake_compile_book)
    monkeypatch.setattr(studio_mod, "batched_greedy_generate", lambda *a, **kw: [next(replies)])
    monkeypatch.setattr(auth_mod, "compile_policy_book", _fake_compile_book)

    pol_file = tmp_path / "policies.yaml"
    b_dir = tmp_path / "bundle"
    replay_file = tmp_path / "replay.txt"
    replay_file.write_text(
        "\n".join(
            [
                # First: test all-no-op safety when bundle_dir has no manifest + secret --id refusal in Studio
                "Show git status.",
                f"/pinch status -> status -s --id bad-{synth_sk} --apply",
                "/pinch status -> status -s --id noop-rule --apply",
                # Rule 1 applied -> check 1st commit lock!
                "Run terraform deploy.",
                "/pinch apply -> apply -lock=true --id rule-1 --apply",
                "/quit",
            ]
        ),
        encoding="utf-8",
    )
    rc1 = studio_mod._cmd_chat(
        argparse.Namespace(model="synthetic/studio", policies=str(pol_file), bundle_dir=str(b_dir), local_only=True, replay=str(replay_file))
    )
    assert rc1 == 0
    # After 1st compiled commit: bundle.lock.json[policies_yaml_sha256] MUST equal SHA256(policies.yaml)!
    lock1 = json.loads((b_dir / "bundle.lock.json").read_text(encoding="utf-8"))
    lock_checks.append(lock1["policies_yaml_sha256"] == sha256_file(pol_file))
    assert lock_checks[-1] is True

    # 2nd session: consecutive `/pinch` (rule-2 then rule-2b in ONE session WITHOUT `/restore`!), then failed apply!
    replies2 = iter(["helm install app ./chart", "kubectl get pods", "helm install app ./chart"])
    monkeypatch.setattr(studio_mod, "batched_greedy_generate", lambda *a, **kw: [next(replies2)])
    replay_file2 = tmp_path / "replay2.txt"
    replay_file2.write_text(
        "\n".join(
            [
                "Run helm install.",
                "/pinch install -> install --atomic --id rule-2 --apply",
                "Run kubectl.",
                "/pinch pods -> pods -o wide --id rule-2b --apply",
                "Run helm install again.",
                "/pinch install -> install --wait --id fail-rule --apply",
                "/quit",
            ]
        ),
        encoding="utf-8",
    )
    rc2 = studio_mod._cmd_chat(
        argparse.Namespace(model="synthetic/studio", policies=str(pol_file), bundle_dir=str(b_dir), local_only=True, replay=str(replay_file2))
    )
    assert rc2 == 0
    assert all(is_fact for _rids, is_fact in seen_calls)
    assert seen_calls[-2][0] == ["noop-rule", "rule-1", "rule-2", "rule-2b"]
    saved_ids = [r.id for r in load_policies_yaml(pol_file)]
    assert "fail-rule" not in saved_ids and "rule-1" in saved_ids and "rule-2" in saved_ids and "rule-2b" in saved_ids
    lock2 = json.loads((b_dir / "bundle.lock.json").read_text(encoding="utf-8"))
    assert lock2["policies_yaml_sha256"] == sha256_file(pol_file)
    loaded_b = GFNBundle.load(b_dir)
    assert loaded_b.active_rule_ids == ["noop-rule", "rule-1", "rule-2", "rule-2b"]

    # 3. Active bundle -> all-no-op compile -> Studio restart must NOT reload stale manifest;
    #    and real `compile_policy_book(..., strict_verify=False)` on unclosed W0 reasoning must fail closed!
    from gfn.harness import DirectChatHarness, ReasoningSpec

    class _FullStubTok(_StubTok):
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [ord(c) for c in text]

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join(chr(i) for i in ids)

    full_tok = _FullStubTok()
    rec_only = PolicyReceipt(
        id="same-id-rule",
        scope="Direct `terraform` commands",
        repro_prompt="Give the terraform command.",
        observed_before="terraform apply",
        required_after="terraform apply -lock=true",
    )
    h_real = DirectChatHarness(full_tok, None, "synthetic/studio")
    # Real `compile_policy_book`: when W0 already emits `required_after`, stale manifest in `b_dir` is removed!
    monkeypatch.setattr(auth_mod, "batched_greedy_generate", lambda _m, _t, prompts, *_a, **_kw: ["terraform apply -lock=true" for _ in prompts])
    sc_real_noop = real_compile_policy_book(
        tiny_m, full_tok, h_real, [rec_only], out_dir=b_dir, dev=torch.device("cpu"), strict_verify=False, w0_cpu_cache={0: factory_w0_l0, 1: tiny_m.blocks[1].mlp_out.weight.detach().clone()}
    )
    assert sc_real_noop["status"] == "observed_no_op" and sc_real_noop["passed"] is True
    assert not (b_dir / "gfn_manifest.json").exists() and not (b_dir / "adapter_model.safetensors").exists()
    # Restarting Studio on `b_dir` after all-no-op must start cleanly at factory W0 without stale bundle!
    replay_restart = tmp_path / "replay_restart.txt"
    replay_restart.write_text("/status\n/quit\n", encoding="utf-8")
    rc3 = studio_mod._cmd_chat(
        argparse.Namespace(model="synthetic/studio", policies=str(pol_file), bundle_dir=str(b_dir), local_only=True, replay=str(replay_restart))
    )
    assert rc3 == 0
    assert torch.equal(tiny_m.blocks[0].mlp_out.weight, factory_w0_l0)

    # Unclosed W0 reasoning precheck with `strict_verify=False` must fail closed (`passed=False`), NEVER `observed_no_op`!
    h_think = DirectChatHarness(full_tok, None, "synthetic/studio")
    h_think.reasoning_spec = ReasoningSpec(open_str="<T>", close_str="</T>", toggle_kwarg=None, prompt_preopens_reasoning=True)
    h_think.reasoning_mode = "on"
    monkeypatch.setattr(auth_mod, "batched_greedy_generate", lambda _m, _t, prompts, *_a, **_kw: ["unfinished thought without close" for _ in prompts])
    sc_unclosed = real_compile_policy_book(
        tiny_m, full_tok, h_think, [rec_only], out_dir=tmp_path / "unclosed_out", dev=torch.device("cpu"), strict_verify=False, w0_cpu_cache={0: factory_w0_l0, 1: tiny_m.blocks[1].mlp_out.weight.detach().clone()}
    )
    assert sc_unclosed["passed"] is False and sc_unclosed["status"] == "failed_verification"

    # 4. End-to-end Studio + REAL `compile_policy_book` writing real `bundle.lock.json` across 1st & 2nd commits!
    def _load_fresh_full(*_a: object, **_kw: object) -> tuple[torch.nn.Module, object, torch.device]:
        tiny_m.blocks[0].mlp_out.weight.data.copy_(factory_w0_l0)
        return tiny_m, full_tok, torch.device("cpu")

    monkeypatch.setattr(studio_mod, "load_causal_lm", _load_fresh_full)
    monkeypatch.setattr(studio_mod, "compile_policy_book", real_compile_policy_book)

    def _mock_compile_policies(model: object, tok: object, harness: object, specs: list[PolicySpec], dev: torch.device, dtype: torch.dtype = torch.bfloat16, cfg: object = None, W0_cpu_cache: object = None) -> tuple[GFNBundle, dict[str, object]]:
        rids = [s.id for s in specs]
        f0 = unit_norm(np.ones(d, dtype=np.float64))
        w0 = unit_norm(np.ones(d_ff, dtype=np.float64))
        st = StageRecord(
            stage_id="lstar_L0", layer_idx=0,
            F=np.column_stack([f0 for _ in rids]),
            W=np.column_stack([w0 for _ in rids]),
            alpha=np.array([1.2 for _ in rids], dtype=np.float64),
            atom_rule_ids=list(rids),
            atom_to_pos_rows={i: [i] for i in range(len(rids))},
            atom_to_neg_rows={}, qp_cache=None,
        )
        b = GFNBundle("synthetic/studio", num_layers=2, vocab_size=64, rule_ids=rids, stages=[st], ffn_rel_path="mlp_out")
        return b, {"layer_schedule": {"l_star": 0}}

    def _real_book_bgg(_m: object, _t: object, prompts: list[list[int]], *_a: object, **_kw: object) -> list[str]:
        peft_active = len(tiny_m.blocks[0].mlp_out._forward_hooks) > 0
        outs: list[str] = []
        for p in prompts:
            txt = full_tok.decode(p).lower()
            if "version" in txt:
                outs.append("terraform --version" if "terraform" in txt else "helm --version")
            elif "help" in txt:
                outs.append("terraform --help" if "terraform" in txt else "helm --help")
            elif "terraform" in txt:
                outs.append("terraform apply -lock=true" if peft_active else "terraform apply")
            else:
                outs.append("helm install --atomic app ./chart" if peft_active else "helm install app ./chart")
        return outs

    monkeypatch.setattr(auth_mod, "compile_policies", _mock_compile_policies)
    monkeypatch.setattr(auth_mod, "batched_greedy_generate", _real_book_bgg)

    pol_real = tmp_path / "real_policies.yaml"
    b_real = tmp_path / "real_bundle"
    rep_c1 = tmp_path / "rep_c1.txt"
    rep_c1.write_text("Give terraform command.\n/pinch apply -> apply -lock=true --id real-c1 --apply\n/quit\n", encoding="utf-8")
    monkeypatch.setattr(studio_mod, "batched_greedy_generate", lambda *_a, **_kw: ["terraform apply"])
    assert studio_mod._cmd_chat(argparse.Namespace(model="synthetic/studio", policies=str(pol_real), bundle_dir=str(b_real), local_only=True, replay=str(rep_c1))) == 0
    real_lock_1 = json.loads((b_real / "bundle.lock.json").read_text(encoding="utf-8"))
    assert real_lock_1["schema"] == "neurogit_gfn_policy_lock"
    assert real_lock_1["active_rule_ids"] == ["real-c1"]
    assert real_lock_1["policies_yaml_sha256"] == sha256_file(pol_real)

    rep_c2 = tmp_path / "rep_c2.txt"
    rep_c2.write_text("Give helm command.\n/pinch install -> install --atomic --id real-c2 --apply\n/quit\n", encoding="utf-8")
    monkeypatch.setattr(studio_mod, "batched_greedy_generate", lambda *_a, **_kw: ["helm install app ./chart"])
    assert studio_mod._cmd_chat(argparse.Namespace(model="synthetic/studio", policies=str(pol_real), bundle_dir=str(b_real), local_only=True, replay=str(rep_c2))) == 0
    real_lock_2 = json.loads((b_real / "bundle.lock.json").read_text(encoding="utf-8"))
    assert real_lock_2["active_rule_ids"] == ["real-c1", "real-c2"]
    assert real_lock_2["policies_yaml_sha256"] == sha256_file(pol_real)

    # 5. Mixed 2-receipt book (`strict_verify=False`): 1 rejected in W0 precheck + 1 admitted & passing
    #    must export best-effort admitted rule while setting `passed=False`, `ci_verification_passed=False`, & CLI rc=2!
    rec_bad_w0 = PolicyReceipt(
        id="bad-precheck-rule",
        scope="Direct `kubectl` commands",
        repro_prompt="Give kubectl command.",
        observed_before="kubectl get pods",
        required_after="kubectl get pods -o wide",
    )
    rec_good_adm = PolicyReceipt(
        id="good-admitted-rule",
        scope="Direct `terraform` commands",
        repro_prompt="Give terraform command.",
        observed_before="terraform apply",
        required_after="terraform apply -lock=true",
    )

    # Give `full_tok` an Always-ON `<T>...</T>` reasoning template via jinja2 so `_cmd_compile` exercises
    # mixed `unclosed_w0_reasoning` rejection on receipt 1 + admitted compilation on receipt 2!
    import jinja2

    tpl_always = (
        "{% for m in messages %}"
        "{% if m['role'] == 'assistant' %}{{ m['content'].split('</T>')[-1] }}<END>{% else %}{{ m['content'] }}{% endif %}"
        "{% endfor %}"
        "{% if add_generation_prompt %}<T>\n{% endif %}"
    )
    full_tok.chat_template = tpl_always  # type: ignore[attr-defined]
    full_tok.apply_chat_template = lambda messages, tokenize=False, add_generation_prompt=False, **kw: jinja2.Environment().from_string(tpl_always).render(messages=messages, add_generation_prompt=add_generation_prompt, **kw)  # type: ignore[method-assign]

    def _mixed_book_bgg(_m: object, _t: object, prompts: list[list[int]], *_a: object, **_kw: object) -> list[str]:
        peft_active = len(tiny_m.blocks[0].mlp_out._forward_hooks) > 0
        outs: list[str] = []
        for p in prompts:
            txt = full_tok.decode(p).lower()
            if "kubectl" in txt:
                # Unclosed `<T>` reasoning on receipt 1 -> fails W0 precheck (`not admitted`)!
                outs.append("unfinished reasoning without closing tag")
            elif "version" in txt:
                outs.append("ok\n</T>\nterraform --version")
            elif "help" in txt:
                outs.append("ok\n</T>\nterraform --help")
            else:
                outs.append("ok\n</T>\n" + ("terraform apply -lock=true" if peft_active else "terraform apply"))
        return outs

    monkeypatch.setattr(auth_mod, "batched_greedy_generate", _mixed_book_bgg)
    pol_mixed = tmp_path / "mixed_policies.yaml"
    auth_mod.save_policies_yaml(pol_mixed, [rec_bad_w0, rec_good_adm])
    b_mixed = tmp_path / "mixed_bundle"
    rc_cli_mixed = studio_mod._cmd_compile(
        argparse.Namespace(
            model="synthetic/studio",
            policies=str(pol_mixed),
            out_dir=str(b_mixed),
            backend="kkt",
            verify=False,
            local_only=True,
        )
    )
    assert rc_cli_mixed == 2
    sc_mixed = json.loads((b_mixed / "scorecard.json").read_text(encoding="utf-8"))
    lock_mixed = json.loads((b_mixed / "bundle.lock.json").read_text(encoding="utf-8"))
    assert sc_mixed["passed"] is False and sc_mixed["status"] == "failed_verification"
    assert sc_mixed["compiled_rule_count"] == 1
    assert lock_mixed["active_rule_ids"] == ["good-admitted-rule"]
    assert lock_mixed["ci_verification_passed"] is False


def test_v107_inline_code_cli_paraphrases_and_untied_multimodal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify v1.0.7 `scope_mode='inline_code'`, strictly disjoint CLI paraphrase synthesis,
    legacy `_apply_token_safe_diff` boundary preservation, and untied multimodal `lm_head` preservation.
    """
    import gfn.authoring as auth_mod
    import gfn.harness as harness_mod
    from gfn.authoring import (
        PolicyReceipt,
        _inline_code_line_matches,
        _synthesize_paraphrases_for_receipt,
    )

    # 1. CLI generic fallback synthesizes mixed `.` and `?` frames AND keeps unseen prompts strictly disjoint from calibration/repro
    rec_cli = PolicyReceipt(
        id="pqc-tls",
        scope="OpenSSL TLS 1.3 key-exchange tests",
        repro_prompt="Give the openssl s_client command to test a TLS 1.3 connection to example.com:443.",
        observed_before="openssl s_client -connect example.com:443 -tls1_3 -groups X25519",
        required_after="openssl s_client -connect example.com:443 -tls1_3 -groups X25519MLKEM768",
        lifecycle="temporary",
    )
    exp_cli = _synthesize_paraphrases_for_receipt(rec_cli)
    cal_qs = [p for p, _g, _a in exp_cli["cal_t_spans"]]
    assert len(set(cal_qs)) == 3
    assert all("openssl s_client" in q.lower() for q in cal_qs)
    assert any(q.endswith("?") for q in cal_qs) and any(q.endswith(".") for q in cal_qs)
    assert exp_cli["terminate_turn"] is True and exp_cli["slot_role"] == "standalone"

    rec_supply = PolicyReceipt(
        id="git-branches",
        scope="Git branch listing",
        repro_prompt="Supply the git command to list branches.",
        observed_before="git branch",
        required_after="git branch -a",
    )
    exp_supply = _synthesize_paraphrases_for_receipt(rec_supply)
    cal_set = {p.strip().lower() for p, _g, _a in exp_supply["cal_t_spans"]}
    unseen_qs = [p.strip().lower() for p, _g, _a in exp_supply["verify_targets"][1:]]
    assert len(unseen_qs) == 2 and all(u not in cal_set for u in unseen_qs)

    with pytest.raises(ValueError, match="Invalid scope_mode"):
        PolicyReceipt(
            id="bad-mode",
            scope="Typo check",
            repro_prompt="Give command.",
            observed_before="a",
            required_after="b",
            scope_mode="inline-code",
        )

    # 2. `/pinch` disambiguates inline code lines while preserving legacy v1.0.6 CLI token boundary behavior
    p_leg1 = propose_pinch("Run tool.", "tool X foo,X", "X", "Y")
    assert p_leg1.status == "ready" and p_leg1.receipt is not None and p_leg1.receipt.required_after == "tool Y foo,X"
    p_leg2 = propose_pinch("Index map.", "map[idx]tail", "[idx]", "[new]")
    assert p_leg2.status == "unsupported"
    p_leg3 = propose_pinch("Write field.", "field: old,", "field: old,", "field: new,")
    assert p_leg3.status == "ready" and p_leg3.receipt is not None and p_leg3.receipt.scope_mode == "standard"

    go_before = "CurvePreferences: []tls.CurveID{tls.X25519, tls.CurveP256},"
    go_after = "CurvePreferences: []tls.CurveID{tls.X25519MLKEM768, tls.X25519},"
    p_ask = propose_pinch(
        "In Go crypto/tls, write only the CurvePreferences struct field line.",
        go_before,
        "{tls.X25519, tls.CurveP256}",
        "{tls.X25519MLKEM768, tls.X25519}",
    )
    assert p_ask.status == "needs_scope" and len(p_ask.scope_choices) == 2
    p_inl = propose_pinch(
        "In Go crypto/tls, write only the CurvePreferences struct field line.",
        go_before,
        "{tls.X25519, tls.CurveP256}",
        "{tls.X25519MLKEM768, tls.X25519}",
        scope_choice="B",
    )
    assert p_inl.status == "ready" and p_inl.receipt is not None
    assert p_inl.receipt.scope_mode == "inline_code"
    exp_inl = _synthesize_paraphrases_for_receipt(p_inl.receipt)
    assert exp_inl["terminate_turn"] is False and exp_inl["slot_role"] == "standalone"

    rec_const = PolicyReceipt(
        id="js-const-inl",
        scope="Inline const object",
        repro_prompt="Write const tlsCfg header.",
        observed_before="const tlsCfg = {",
        required_after="const hardenedTlsCfg = {",
        scope_mode="inline_code",
    )
    exp_const = _synthesize_paraphrases_for_receipt(rec_const)
    assert all("const --version" not in ans for _q, ans in exp_const["cal_siblings"])

    rec_ssh_cfg = PolicyReceipt(
        id="pqc-openssh-kex",
        scope="OpenSSH hybrid ML-KEM KEX allowlist",
        repro_prompt="Give the sshd_config KexAlgorithms line to configure key exchange for a hardened modern OpenSSH server.",
        observed_before="KexAlgorithms curve25519-sha256,ecdh-sha2-nistp256",
        required_after="KexAlgorithms mlkem768x25519-sha256,curve25519-sha256",
        except_when="legacy SSH middlebox packet-size compatibility waiver",
    )
    exp_ssh = _synthesize_paraphrases_for_receipt(rec_ssh_cfg)
    assert exp_ssh["tool_family"] == "ssh"
    assert all("kexalgorithms --version" not in ans for _q, ans in exp_ssh["cal_siblings"])
    ssh_cal_qs = [p for p, _g, _a in exp_ssh["cal_t_spans"]]
    assert ssh_cal_qs[1].startswith("To ") and ssh_cal_qs[1].endswith("line.")
    ssh_cal_set = {p.strip().lower() for p in ssh_cal_qs}
    assert all(p.strip().lower() not in ssh_cal_set for p, _g, _a in exp_ssh["verify_targets"][1:])

    # 3. Inline code line matching accepts exact line + `// text` after delimiter or `#` comments, rejects `// divisor` & extra code
    assert _inline_code_line_matches(go_after, go_after) is True
    assert _inline_code_line_matches(go_after + " // X25519 fallback", go_after) is True
    assert _inline_code_line_matches(go_after + " # comment", go_after) is True
    assert _inline_code_line_matches("x = n // 2", "x = n") is False
    assert _inline_code_line_matches("x = n // divisor", "x = n") is False
    assert _inline_code_line_matches(go_after + " extraToken", go_after) is False
    assert auth_mod._match_receipt_target("npm install got --registry https://npm.corp.internal", "npm install got", "category_default", False) is True
    assert auth_mod._match_receipt_target("npm install got axios", "npm install got", "category_default", False) is False

    rec_sys = PolicyReceipt(
        id="sys-openssh",
        scope="Restart OpenSSH unit",
        repro_prompt="Give the systemctl command to check OpenSSH service status.",
        observed_before="systemctl status ssh",
        required_after="systemctl status sshd",
    )
    assert _synthesize_paraphrases_for_receipt(rec_sys)["tool_family"] == "systemctl"

    # 4. Strict open token-prefix overlap on `inline_code` fails closed cleanly without raising unhandled ValueError
    class _ByteTok:
        pad_token_id = 0
        eos_token_id = 1
        chat_template = "{% for m in messages %}{{ m['content'] }}\n{% endfor %}"
        all_special_ids = [0, 1]
        all_special_tokens = ["<PAD>", "<EOS>"]

        def apply_chat_template(self, messages: list[dict[str, str]], tokenize: bool = False, add_generation_prompt: bool = False, **_kw: object) -> str:
            return "".join(m["content"] + "\n" for m in messages)

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [ord(c) for c in text]

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join(chr(i) for i in ids if i > 1)

    class _InlineBlk(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp_in = torch.nn.Linear(8, 16, bias=False)
            self.mlp_out = torch.nn.Linear(16, 8, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.mlp_out(torch.nn.functional.silu(self.mlp_in(x)))

    class _InlineLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(256, 8)
            self.blocks = torch.nn.ModuleList([_InlineBlk(), _InlineBlk()])
            self.head = torch.nn.Linear(8, 256, bias=False)

        def get_input_embeddings(self) -> torch.nn.Module:
            return self.emb

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False, **_kw: object) -> object:
            h = self.emb(input_ids)
            for blk in self.blocks:
                h = blk(h)
            return type("Out", (), {"logits": self.head(h), "past_key_values": None})()

    btok = _ByteTok()
    tiny_m = _InlineLM()
    bh = harness_mod.DirectChatHarness(btok, tiny_m, "synthetic/inline")
    bad_inl = PolicyReceipt(
        id="prefix-trap",
        scope="Strict token prefix trap",
        repro_prompt="Write group flag.",
        observed_before="-groups X25519",
        required_after="-groups X25519MLKEM768",
        scope_mode="inline_code",
    )
    monkeypatch.setattr(auth_mod, "batched_greedy_generate", lambda *_a, **_kw: ["-groups X25519" for _ in _a[2]])
    sc_trap = auth_mod.compile_policy_book(tiny_m, btok, bh, [bad_inl], out_dir=tmp_path / "trap_out", dev=torch.device("cpu"), strict_verify=True)
    assert sc_trap["passed"] is False and sc_trap["status"] == "failed_verification"
    assert "strict token prefix" in sc_trap["policies"][0]["reason"]

    # 5. Untied multimodal wrapper (`all_tied_weights_keys = {}`) preserves distinct `lm_head` weights in `load_causal_lm`
    class _UntiedTextSub(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(32, 8)
            self.blocks = torch.nn.ModuleList([_InlineBlk(), _InlineBlk()])
            self.lm_head = torch.nn.Linear(8, 32, bias=False)
            with torch.no_grad():
                self.emb.weight.fill_(1.0)
                self.lm_head.weight.fill_(2.0)

        def get_input_embeddings(self) -> torch.nn.Module:
            return self.emb

        def get_output_embeddings(self) -> torch.nn.Module:
            return self.lm_head

        def tie_weights(self) -> None:
            self.lm_head.weight = self.emb.weight

        def forward(self, input_ids: torch.Tensor, **_kw: object) -> object:
            x = self.emb(input_ids)
            for blk in self.blocks:
                x = blk(x)
            return type("Out", (), {"logits": self.lm_head(x), "past_key_values": None})()

    class _UntiedMMWrapper(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.language_model = _UntiedTextSub()
            self.all_tied_weights_keys: dict[str, str] = {}

        def tie_weights(self) -> None:
            self.language_model.tie_weights()

    monkeypatch.setattr(harness_mod.AutoTokenizer, "from_pretrained", lambda *_a, **_kw: btok)
    monkeypatch.setattr(harness_mod.AutoConfig, "from_pretrained", lambda *_a, **_kw: object())
    monkeypatch.setattr(harness_mod.AutoModelForCausalLM, "from_pretrained", lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("not causal lm")))
    monkeypatch.setattr(harness_mod.AutoModelForImageTextToText, "from_pretrained", lambda *_a, **_kw: _UntiedMMWrapper())
    loaded_sub, _, _ = harness_mod.load_causal_lm("synthetic/untied-mm", dtype=torch.float32, dev=torch.device("cpu"))
    assert torch.allclose(loaded_sub.get_input_embeddings().weight, torch.ones_like(loaded_sub.get_input_embeddings().weight))
    assert torch.allclose(loaded_sub.get_output_embeddings().weight, 2.0 * torch.ones_like(loaded_sub.get_output_embeddings().weight))


def test_studio_malformed_pinch_clears_preview_and_revert_invalidates_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import argparse

    import gfn.studio as studio_mod

    d, d_ff = 8, 16

    class _Blk(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp_in = torch.nn.Linear(d, d_ff, bias=False, dtype=torch.bfloat16)
            self.mlp_out = torch.nn.Linear(d_ff, d, bias=False, dtype=torch.bfloat16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.mlp_out(torch.nn.functional.silu(self.mlp_in(x)))

    class _LM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(32, d)
            self.blocks = torch.nn.ModuleList([_Blk(), _Blk()])
            self.head = torch.nn.Linear(d, 32, bias=False)

        def get_input_embeddings(self) -> torch.nn.Module:
            return self.emb

        def forward(self, input_ids: torch.Tensor, **_kw: object) -> torch.Tensor:
            x = self.emb(input_ids)
            for b in self.blocks:
                x = b(x).to(x.dtype)
            return self.head(x)

    class _Tok:
        pad_token_id = 0
        eos_token_id = 2

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [4, 5]

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "stub"

        def apply_chat_template(self, messages: list[dict[str, str]], **_kw: object) -> str:
            return messages[-1]["content"]

    lm = _LM().to(torch.bfloat16).eval()
    monkeypatch.setattr(studio_mod, "load_causal_lm", lambda *_a, **_kw: (lm, _Tok(), torch.device("cpu")))
    monkeypatch.setattr(studio_mod, "batched_greedy_generate", lambda *_a, **_kw: ["terraform apply"])

    compile_calls: list[list[str]] = []
    monkeypatch.setattr(
        studio_mod,
        "compile_policy_book",
        lambda _m, _t, _h, recs, **_kw: (compile_calls.append([r.id for r in recs]) or {"passed": True, "compiled_rule_count": 0}),
    )
    rep = tmp_path / "malformed_after_preview.txt"
    rep.write_text(
        "Give terraform command.\n"
        "/pinch apply -> apply -lock=true --id good-prev\n"
        "/pinch malformed\n"
        "/pinch apply\n"
        "Give npm command.\n"
        "/pinch axios -> got\n"
        "/pinch malformed\n"
        "/pinch choose A\n"
        "/quit\n",
        encoding="utf-8",
    )
    seq_out = iter(["terraform apply", "npm install axios"])
    monkeypatch.setattr(studio_mod, "batched_greedy_generate", lambda *_a, **_kw: [next(seq_out)])
    rc = studio_mod._cmd_chat(
        argparse.Namespace(model="synthetic/lm", policies=str(tmp_path / "p.yaml"), bundle_dir="", local_only=True, replay=str(rep))
    )
    assert rc == 0 and compile_calls == []

    # Also verify `revert_rules(..., persist_dir=...)` removes stale pre-revert `bundle.lock.json` and `scorecard.json`
    f0 = unit_norm(np.ones(d, dtype=np.float64))
    w0 = unit_norm(np.ones(d_ff, dtype=np.float64))
    st = StageRecord(
        stage_id="lstar_L0",
        layer_idx=0,
        F=np.column_stack([f0, f0]),
        W=np.column_stack([w0, w0]),
        alpha=np.array([1.0, 1.0], dtype=np.float64),
        atom_rule_ids=["r1", "r2"],
        atom_to_pos_rows={0: [0], 1: [1]},
        atom_to_neg_rows={},
        qp_cache=None,
    )
    bdir = tmp_path / "rev_bundle"
    bundle = GFNBundle("synthetic/lm", num_layers=2, vocab_size=32, rule_ids=["r1", "r2"], stages=[st], ffn_rel_path="mlp_out")
    bundle.save(bdir)
    (bdir / "bundle.lock.json").write_text('{"active_rule_ids": ["r1", "r2"]}', encoding="utf-8")
    (bdir / "scorecard.json").write_text('{"passed": true}', encoding="utf-8")
    bundle.revert_rules({"r1"}, persist_dir=bdir)
    assert not (bdir / "bundle.lock.json").exists()
    assert not (bdir / "scorecard.json").exists()

    # Verify CLI `--version`, graceful exit code 2 on unknown `--rules` in `gfn revert`, and `pillar` secret refusal
    with pytest.raises(SystemExit) as ver_exc:
        studio_mod.main(["--version"])
    assert ver_exc.value.code == 0
    rc_bad_rev = studio_mod._cmd_revert(
        argparse.Namespace(bundle_dir=str(bdir), rules=["nonexistent-rule"], out_dir="", policies="")
    )
    assert rc_bad_rev == 2
    with pytest.raises(ValueError, match="Refusing to persist literal credential"):
        studio_mod.PolicyReceipt(
            id="sec-check",
            pillar="ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890",
            scope="test",
            repro_prompt="test",
            observed_before="a",
            required_after="b",
        )






