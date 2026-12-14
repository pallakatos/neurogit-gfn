"""Comprehensive zero-backprop, algebraic, Post-Norm, sparse-ledger, and CLI tests for `gfn` KKT2."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from gfn.block_ledger import BlockCommit, BlockLedger, compute_base_fingerprint
from gfn.cgen import WoodburyOp
from gfn.entity_bind import extract_attn_qkv_o, synthesize_generic_near_neighbors
from gfn.kkt2_commit import KKT2CompileConfig, compile_kkt2_commit
from gfn.span_data import SpanEditRule, SpanExample
from gfn.studio import _is_v2_ledger_backend, _normalize_backend
from gfn.winner_cone import (
    apply_postnorm_jacobian_T,
    probe_rmsnorm_gain_and_eps,
    probe_universal_head,
    rmsnorm_vec,
    solve_dual_qp_equilibrated,
    solve_universal_winner_cone_kkt,
)
from tests.test_span_commit_ledger import _ToyLM, _WordTokenizer


class _OnePlusWeightRMSNorm(nn.Module):
    """Post-Norm style RMSNorm using `(1 + weight)` scaling."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.linspace(-0.25, 0.35, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        rms = torch.sqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return ((x_f / rms) * (1.0 + self.weight.float())).to(x.dtype)


class _FusedAttnBlock(nn.Module):
    def __init__(self, d_model: int = 16, n_heads: int = 4, n_kv: int = 2) -> None:
        super().__init__()
        hd = d_model // n_heads
        q_dim = n_heads * hd
        kv_dim = n_kv * hd
        self.self_attn = nn.Module()
        self.self_attn.qkv_proj = nn.Linear(d_model, q_dim + 2 * kv_dim, bias=False)
        self.self_attn.o_proj = nn.Linear(q_dim, d_model, bias=False)
        self.self_attn.num_heads = n_heads
        self.self_attn.num_key_value_heads = n_kv


class _SepAttnBlock(nn.Module):
    def __init__(self, d_model: int = 16, n_heads: int = 4, n_kv: int = 2) -> None:
        super().__init__()
        hd = d_model // n_heads
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(d_model, n_heads * hd, bias=False)
        self.self_attn.k_proj = nn.Linear(d_model, n_kv * hd, bias=False)
        self.self_attn.v_proj = nn.Linear(d_model, n_kv * hd, bias=False)
        self.self_attn.o_proj = nn.Linear(n_heads * hd, d_model, bias=False)


def _make_toy_kkt2_setup(seed: int = 7) -> tuple[_ToyLM, _WordTokenizer, SpanEditRule, list[SpanExample]]:
    torch.manual_seed(seed)
    tok = _WordTokenizer()
    for w in ["use", "rsa", "mldsa", "legacy", "mode", "keygen", "please", "alpha", "beta", "gamma"]:
        tok.encode(w)
    model = _ToyLM(vocab=64, d_model=32, d_ff=48, n_layers=3)
    rule = SpanEditRule(
        policy_id="kkt2-toy-pqc",
        repro_prompt="keygen please",
        old_patterns=("rsa",),
        replacement="mldsa",
        observed_before="use rsa",
        required_after="use mldsa",
    )
    p_on = tok.encode("user keygen please assistant")
    c_on = tok.encode("use mldsa")
    p_off = tok.encode("user legacy mode keygen please assistant")
    c_off = tok.encode("use rsa")
    exs = [
        SpanExample(
            kind="ON",
            source_tag="on_0",
            prompt_ids=p_on,
            completion_ids=c_on,
            policy_mask=[0, 1],
            target_text="use mldsa",
        ),
        SpanExample(
            kind="OFF",
            source_tag="off_0",
            prompt_ids=p_off,
            completion_ids=c_off,
            policy_mask=[0, 1],
            target_text="use rsa",
        ),
    ]
    return model, tok, rule, exs


def test_kkt2_zero_backprop_gate_g0_and_clean_import(monkeypatch: pytest.MonkeyPatch) -> None:
    """Gate G0: `compile_kkt2_commit` uses 0 `.backward()`, 0 AdamW/SGD, restores W0, and never imports `gfn.span_commit`."""
    # 1. Clean subprocess check: importing `gfn`, `gfn.kkt2_commit`, `gfn.authoring`, `gfn.studio` MUST NOT import `gfn.span_commit`!
    code = (
        "import sys, gfn, gfn.kkt2_commit, gfn.authoring, gfn.studio; "
        "assert 'gfn.span_commit' not in sys.modules, 'gfn.span_commit leaked into default import graph!'; "
        "fn = getattr(gfn, 'compile_span_commit'); "
        "assert callable(fn) and 'gfn.span_commit' in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Clean import gate failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"

    # 2. Hard-ban all autograd / optimizer entry points during `compile_kkt2_commit`
    def _forbidden(*_a, **_kw):
        raise RuntimeError("BACKPROP_OR_OPTIMIZER_FORBIDDEN_IN_KKT2")

    monkeypatch.setattr(torch.Tensor, "backward", _forbidden)
    monkeypatch.setattr(torch.autograd, "backward", _forbidden)
    monkeypatch.setattr(torch.autograd, "grad", _forbidden)
    monkeypatch.setattr(torch.optim, "AdamW", _forbidden)
    monkeypatch.setattr(torch.optim, "SGD", _forbidden)

    model, tok, rule, exs = _make_toy_kkt2_setup(seed=11)
    w0_snap = [p.detach().clone() for p in model.parameters()]

    cfg = KKT2CompileConfig(
        max_rank=8,
        serving_dtype="bfloat16",
        strict_admission=True,
        max_neutral_kl=10.0,
        use_disk_cgen_cache=False,
    )
    commit = compile_kkt2_commit(
        model,
        tok,
        rule,
        model_id="toy/kkt2-g0",
        cfg=cfg,
        examples=exs,
        contrast_pairs=[],
        off_anchors=[],
    )

    assert commit.diagnostics["backend"] == "kkt2"
    assert commit.diagnostics["backward_calls"] == 0
    assert commit.diagnostics["epochs"] == 0
    assert commit.diagnostics["strict_all_vocab_bf16"]["strict_bf16_pass"] is True
    assert float(commit.diagnostics["solve"]["kkt_res"]) < 1e-4

    # Verify model weights were restored bit-identically to W0
    for p_before, p_after in zip(w0_snap, model.parameters(), strict=True):
        assert torch.equal(p_before, p_after)


def test_kkt2_commit_determinism() -> None:
    """Two independent `compile_kkt2_commit` runs on identical W0 produce identical commit_id and bit-identical A/B."""
    model, tok, rule, exs = _make_toy_kkt2_setup(seed=19)
    cfg = KKT2CompileConfig(max_rank=8, serving_dtype="bfloat16", use_disk_cgen_cache=False)
    c1 = compile_kkt2_commit(model, tok, rule, model_id="toy/det", cfg=cfg, examples=exs, contrast_pairs=[], off_anchors=[])
    c2 = compile_kkt2_commit(model, tok, rule, model_id="toy/det", cfg=cfg, examples=exs, contrast_pairs=[], off_anchors=[])

    assert c1.commit_id == c2.commit_id
    assert c1.recipe_sha256 == c2.recipe_sha256
    assert sorted(c1.factors.keys()) == sorted(c2.factors.keys())
    for li in c1.factors:
        assert torch.equal(c1.factors[li][0], c2.factors[li][0])
        assert torch.equal(c1.factors[li][1], c2.factors[li][1])


def test_postnorm_one_plus_weight_jacobian_and_winner_cone() -> None:
    """Verify `(1 + w)` RMSNorm probing, analytical transpose Jacobian vs finite diff, and Post-Norm KKT solve."""
    torch.manual_seed(23)
    d_model, d_ff, vocab = 24, 32, 40
    norm = _OnePlusWeightRMSNorm(d_model, eps=1e-5)
    g_post, eps_post = probe_rmsnorm_gain_and_eps(norm)
    assert torch.allclose(g_post, 1.0 + norm.weight.detach().to(torch.float64), atol=1e-6)
    assert abs(eps_post - 1e-5) < 1e-12

    # Finite-difference check of `apply_postnorm_jacobian_T`
    y = torch.randn(d_model, dtype=torch.float64)
    v = torch.randn(d_model, dtype=torch.float64)
    _, r_y_t = rmsnorm_vec(y.unsqueeze(1), g_post, eps_post)
    r_y = float(r_y_t.item())
    jtv = apply_postnorm_jacobian_T(v, y, r_y, g_post)
    fd = torch.zeros_like(y)
    h_fd = 1e-6
    for i in range(d_model):
        yp = y.clone()
        ym = y.clone()
        yp[i] += h_fd
        ym[i] -= h_fd
        fp, _ = rmsnorm_vec(yp.unsqueeze(1), g_post, eps_post)
        fm, _ = rmsnorm_vec(ym.unsqueeze(1), g_post, eps_post)
        fd[i] = float(((fp.squeeze(1) - fm.squeeze(1)) @ v).item()) / (2.0 * h_fd)
    rel_err = float((jtv - fd).norm().item() / max(1e-12, fd.norm().item()))
    assert rel_err < 1e-6, f"Analytical Post-Norm J^T v mismatch: rel_err={rel_err}"

    # Solve a Post-Norm Winner-Cone KKT problem with zero gradients
    A_head = torch.randn(vocab, d_model, dtype=torch.float64) * 0.5
    c_inv: WoodburyOp = (torch.empty((d_ff, 0), dtype=torch.float64), torch.empty((0,), dtype=torch.float64), 1.0)
    k0 = torch.randn(d_ff, dtype=torch.float64)
    y0 = torch.randn(d_model, dtype=torch.float64)
    h_pre = torch.randn(d_model, dtype=torch.float64)
    ny0, _ = rmsnorm_vec(y0.unsqueeze(1), g_post, eps_post)
    h0 = h_pre + ny0.squeeze(1)
    z0 = A_head @ h0
    y_star = int(z0.argmin().item())  # force worst token to become strict winner!

    t_recs = [{"k": k0, "h": h0, "y0": y0, "h_pre": h_pre, "y_id": y_star, "tau": 2.5, "tag": "t0"}]
    dW, info = solve_universal_winner_cone_kkt(
        A_head,
        None,
        1e-6,
        c_inv,
        t_recs,
        [],
        post_norm_params=(g_post, eps_post),
        rho_pos=20.0,
        max_cutting_rounds=12,
    )
    assert info["post_norm"] is True
    assert info["n_unmet_final"] == 0
    assert float(info["kkt_res"]) < 1e-5
    y1 = y0 + dW @ k0
    ny1, _ = rmsnorm_vec(y1.unsqueeze(1), g_post, eps_post)
    z1 = A_head @ (h_pre + ny1.squeeze(1))
    assert int(z1.argmax().item()) == y_star


def test_equilibrated_dual_qp_ill_conditioned() -> None:
    """Diagonally equilibrated dual QP solves badly conditioned SPD systems to `kkt_res < 1e-6`."""
    torch.manual_seed(42)
    m = 12
    scales = torch.logspace(-3, 3, m, dtype=torch.float64)
    M = torch.randn((m, m), dtype=torch.float64)
    G = ((M.T @ M + 0.1 * torch.eye(m, dtype=torch.float64)) * torch.outer(scales, scales)).numpy()
    b = (torch.randn(m, dtype=torch.float64) * scales).numpy()
    a, kkt_rel = solve_dual_qp_equilibrated(G, b)
    assert np.all(a >= -1e-12)
    assert kkt_rel < 1e-6


def test_sparse_layer_block_ledger_compose_revert_and_peft(tmp_path: Path) -> None:
    """Sparse-layer KKT2 commits compose into uniform-rank stock-vLLM PEFT, blame cleanly, and revert cold."""
    torch.manual_seed(31)
    tok = _WordTokenizer()
    for w in ["alpha", "beta", "gamma", "delta", "epsilon"]:
        tok.encode(w)
    model = _ToyLM(vocab=64, d_model=16, d_ff=24, n_layers=4)
    bfp = compute_base_fingerprint(model, tokenizer=tok, model_id="toy/sparse")

    # Commit 1 touches layers {1, 3} with heterogeneous layer ranks (2 and 4 -> commit.rank=4)
    f1 = {
        1: (torch.randn(2, 24, dtype=torch.bfloat16) * 0.05, torch.randn(16, 2, dtype=torch.bfloat16) * 0.05),
        3: (torch.randn(4, 24, dtype=torch.bfloat16) * 0.05, torch.randn(16, 4, dtype=torch.bfloat16) * 0.05),
    }
    # Commit 2 touches ONLY layer {3} with rank 3
    f2 = {
        3: (torch.randn(3, 24, dtype=torch.bfloat16) * 0.05, torch.randn(16, 3, dtype=torch.bfloat16) * 0.05),
    }
    c1 = BlockCommit.create(
        policy_id="pol-entity",
        recipe_sha256="a" * 64,
        base_fingerprint=bfp,
        layers_attr_path="model.layers",
        ffn_rel_path="mlp.down_proj",
        peft_target_module="down_proj",
        norm_topology="Pre_Attention_MLP_RMSNorm",
        num_layers=4,
        rank=4,
        dtype_name="bfloat16",
        factors=f1,
        diagnostics={"backend": "kkt2", "backward_calls": 0},
    )
    c2 = BlockCommit.create(
        policy_id="pol-span",
        recipe_sha256="b" * 64,
        base_fingerprint=bfp,
        layers_attr_path="model.layers",
        ffn_rel_path="mlp.down_proj",
        peft_target_module="down_proj",
        norm_topology="Pre_Attention_MLP_RMSNorm",
        num_layers=4,
        rank=3,
        dtype_name="bfloat16",
        factors=f2,
        diagnostics={"backend": "kkt2", "backward_calls": 0},
    )

    led = BlockLedger().add_commit(c1).add_commit(c2)
    comp, tot_r = led.compose_factors()
    assert tot_r == 7
    assert sorted(comp.keys()) == [1, 3]
    # Uniform serving rank = 4 + 3 = 7 across ALL touched layers (zero rank_pattern for vLLM!)
    for li in (1, 3):
        A_c, B_c = comp[li]
        assert A_c.shape == (7, 24)
        assert B_c.shape == (16, 7)

    # Exact additive delta check on layer 1 (only c1) and layer 3 (c1 + c2)
    d1_got = comp[1][1].float() @ comp[1][0].float()
    d1_exp = f1[1][1].float() @ f1[1][0].float()
    assert torch.allclose(d1_got, d1_exp, atol=1e-5)

    d3_got = comp[3][1].float() @ comp[3][0].float()
    d3_exp = f1[3][1].float() @ f1[3][0].float() + f2[3][1].float() @ f2[3][0].float()
    assert torch.allclose(d3_got, d3_exp, atol=1e-5)

    # PEFT export & reload
    bdir = tmp_path / "kkt2_bundle"
    man = led.export_peft(bdir, include_objects=True)
    assert man["backend"] == "kkt2"
    acfg = json.loads((bdir / "adapter_config.json").read_text(encoding="utf-8"))
    assert "rank_pattern" not in acfg
    assert acfg["r"] == 7
    assert acfg["layers_to_transform"] == [1, 3]

    # Cold disk revert of pol-entity -> layer 1 vanishes cleanly, layer 3 matches pol-span alone!
    led_loaded = BlockLedger.load(bdir)
    led_rev = led_loaded.revert("pol-entity")
    led_rev.export_peft(bdir, include_objects=True)
    comp_rev, tot_r_rev = led_rev.compose_factors()
    assert tot_r_rev == 3
    assert sorted(comp_rev.keys()) == [3]
    assert comp_rev[3][0].shape == (3, 24)
    assert torch.allclose(
        comp_rev[3][1].float() @ comp_rev[3][0].float(),
        f2[3][1].float() @ f2[3][0].float(),
        atol=1e-5,
    )


def test_kkt2_book_zero_backprop_q_s_and_schur_rollback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `gfn.kkt2_book` Theorem 9 algebra: `Q_S` zero-leakage, exact Schur downdate, and KKT-support cold rollback."""
    from gfn.kkt2_book import (
        KKT2BookBundle,
        KKT2BookConfig,
        apply_c_metric_hard_nullspace,
        compile_kkt2_book,
        downdate_router_wave,
        revert_kkt2_book_on_disk,
        solve_router_wave_q_s,
    )
    from gfn.winner_cone import downdate_winner_cone_support

    # 1. Exact Q_S nullspace orthogonality (Theorem 9a/9b) and exact Schur downdate (Theorem 9c)
    torch.manual_seed(77)
    d_ff, d_m, n_on, n_hard = 32, 12, 6, 5
    U_c = torch.linalg.qr(torch.randn((d_ff, 6), dtype=torch.float64), mode="reduced")[0]
    c_inv: WoodburyOp = (U_c, torch.full((6,), -0.5, dtype=torch.float64), 0.25)
    K_on = torch.randn((d_ff, n_on), dtype=torch.float64)
    V_unit = torch.randn((d_m, n_on), dtype=torch.float64)
    K_hard = torch.randn((d_ff, n_hard), dtype=torch.float64)
    rids = ["r0", "r0", "r1", "r1", "r2", "r2"]

    QsK_exact = apply_c_metric_hard_nullspace(K_on, c_inv, K_hard, hard_jitter=0.0)
    assert float((K_hard.T @ QsK_exact).abs().max().item()) < 1e-11

    gd = {"K_on": K_on, "V_unit": V_unit, "on_rids": rids, "K_hard": K_hard}
    D_full, st_full = solve_router_wave_q_s(gd, c_inv, beta_frac=0.2, ridge_rel=0.05, hard_jitter=0.0)
    assert float((D_full @ K_hard).abs().max().item()) < 1e-10

    # Exact Schur downdate dropping "r0" MUST match solving kept subset with identical lambda to < 1e-11!
    D_sub, st_sub = downdate_router_wave(st_full, {"r0"})
    keep_idx = [2, 3, 4, 5]
    Gram_full = 0.5 * (K_on.T @ QsK_exact + (K_on.T @ QsK_exact).T)
    lam_same = 0.05 * float(torch.diag(Gram_full).mean().item())
    Gram_sub = Gram_full[np.ix_(keep_idx, keep_idx)]
    M_sub_ref = torch.linalg.inv(Gram_sub + lam_same * torch.eye(len(keep_idx), dtype=torch.float64))
    D_ref = ((0.2 * V_unit[:, keep_idx]) @ M_sub_ref) @ QsK_exact[:, keep_idx].T
    assert torch.allclose(D_sub, D_ref, atol=1e-11)
    assert st_sub["on_rids"] == ["r1", "r1", "r2", "r2"]

    # 2. End-to-end compile_kkt2_book under ZeroGradGate + PEFT export + cold disk revert!
    tok = _WordTokenizer()
    tok.apply_chat_template = lambda msgs, **_kw: " ".join(m.get("content", "") for m in msgs)  # type: ignore[attr-defined]
    for s in [
        "install pkg_a", "install pkg_a --safe", "install pkg_b", "install pkg_b --safe",
        "waiver install pkg_a", "waiver install pkg_b", "neighbor pkg_c", "neighbor pkg_d",
    ]:
        tok.encode(s)
    model = _ToyLM(vocab=256, d_model=16, d_ff=24, n_layers=4)
    from gfn.compiler import PolicySpec
    from gfn.harness import DirectChatHarness

    harness = DirectChatHarness(tok, model, model_id="toy/kkt2-book")
    pols = [
        PolicySpec(
            id="rule-a",
            pillar="P1",
            lifecycle="temporary_cve_quarantine",
            tool_family="cli_flag",
            baseline_default="install pkg_a",
            remediated_target="install pkg_a --safe",
            cal_targets=["use pkg_a 1", "use pkg_a 2", "use pkg_a 3"],
            cal_exceptions=["waive pkg_a 1", "waive pkg_a 2", "waive pkg_a 3"],
            cal_siblings=[("sib c", "neighbor pkg_c")],
        ),
        PolicySpec(
            id="rule-b",
            pillar="P2",
            lifecycle="permanent_baseline",
            tool_family="cli_flag",
            baseline_default="install pkg_b",
            remediated_target="install pkg_b --safe",
            cal_targets=["use pkg_b 1", "use pkg_b 2", "use pkg_b 3"],
            cal_exceptions=["waive pkg_b 1", "waive pkg_b 2", "waive pkg_b 3"],
            cal_siblings=[("sib d", "neighbor pkg_d")],
        ),
    ]
    def _forbidden(*_a, **_kw):
        raise AssertionError("Gate G0 violation: gradient/optimizer called in kkt2_book!")

    monkeypatch.setattr(torch.Tensor, "backward", _forbidden)
    monkeypatch.setattr(torch.autograd, "backward", _forbidden)
    monkeypatch.setattr(torch.autograd, "grad", _forbidden)
    monkeypatch.setattr(torch.optim, "AdamW", _forbidden)
    monkeypatch.setattr(torch.optim, "SGD", _forbidden)

    bundle, diag = compile_kkt2_book(
        model,
        tok,
        harness,
        pols,
        torch.device("cpu"),
        dtype=torch.float32,
        config=KKT2BookConfig(max_cutting_rounds=6),
        model_id="toy/kkt2-book",
    )
    assert diag["zero_backprop"] is True
    assert bundle.policy_ids == ["rule-a", "rule-b"]
    bdir = tmp_path / "book_v1"
    rdir = tmp_path / "book_reverted"
    man = bundle.export_peft(bdir, dtype=torch.float32)
    assert man["backend"] == "kkt2_book"
    assert (bdir / "adapter_model.safetensors").exists()
    assert (bdir / "kkt2_book_state.pt").exists()

    rb_info = revert_kkt2_book_on_disk(bdir, {"rule-a"}, rdir, dtype=torch.float32)
    assert rb_info["retained_policy_ids"] == ["rule-b"]
    assert rb_info["dropped_policy_ids"] == ["rule-a"]
    reloaded = KKT2BookBundle.load(rdir)
    assert reloaded.policy_ids == ["rule-b"]

    # Direct KKT-support downdate sanity check
    D_sup_sub, sup_info = downdate_winner_cone_support(bundle.last_support, {"rule-a"})
    assert D_sup_sub.shape == (16, 24)
    assert sup_info["kkt_res"] < 1e-5


def test_factored_cgen_svd_and_woodbury_neg_covariance_exactness() -> None:
    """Verify O(r^3) `compress_low_rank_cgen_factored` == dense `compress_low_rank_cgen` and exact Woodbury C' update."""
    import ast

    from gfn.cgen import apply_c_inv_cols
    from gfn.kkt2_book import augment_woodbury_with_neg
    from gfn.winner_cone import compress_low_rank_cgen, compress_low_rank_cgen_factored

    torch.manual_seed(123)
    d_m, d_ff, p, r_u = 40, 64, 10, 8
    U_c = torch.linalg.qr(torch.randn((d_ff, r_u), dtype=torch.float64), mode="reduced")[0]
    ev_c = torch.linspace(0.5, 4.0, r_u, dtype=torch.float64)
    lam = 0.2
    s_inv = (1.0 / (1.0 + ev_c / lam)) - 1.0
    c_inv: WoodburyOp = (U_c, s_inv, lam)

    # 1. Exact O(p^3) factored SVD == dense O(d_m^2 d_ff) SVD
    M_mat = torch.randn((d_m, p), dtype=torch.float64)
    R_mat = torch.randn((d_ff, p), dtype=torch.float64)
    D_dense = M_mat @ R_mat.T
    D_lr_dense, A_d, B_d, info_d = compress_low_rank_cgen(D_dense, c_inv, max_rank=6)
    A_f, B_f, info_f = compress_low_rank_cgen_factored(M_mat, R_mat, c_inv, max_rank=6)
    assert info_f["rank_lr"] == info_d["rank_lr"]
    assert torch.allclose(B_f @ A_f, D_lr_dense, atol=1e-10)
    assert torch.allclose(B_f, B_d, atol=1e-9)
    assert torch.allclose(A_f, A_d, atol=1e-9)

    # 2. Exact Woodbury C' = C + gamma * (1/n) K_neg K_neg^T inverse identity
    K_neg = torch.randn((d_ff, 7), dtype=torch.float64)
    gamma = 2.5
    c_inv_aug = augment_woodbury_with_neg(c_inv, K_neg, gamma)
    C_full = (
        lam * torch.eye(d_ff, dtype=torch.float64)
        + (U_c * ev_c.unsqueeze(0)) @ U_c.T
        + (gamma / 7.0) * (K_neg @ K_neg.T)
    )
    probe = torch.randn((d_ff, 5), dtype=torch.float64)
    recovered = C_full @ apply_c_inv_cols(probe, c_inv_aug)
    assert torch.allclose(recovered, probe, atol=1e-9)

    # 3. AST Gate G0 across ALL 8 default kkt2 modules (including block_ledger.blame_prompt!): ZERO .backward() / optimizers!
    repo = Path(__file__).resolve().parents[1]
    forbidden = {"backward", "AdamW", "SGD", "Adam", "RMSprop"}
    for mod in (
        "gfn/kkt2_commit.py",
        "gfn/kkt2_book.py",
        "gfn/winner_cone.py",
        "gfn/cgen.py",
        "gfn/entity_bind.py",
        "gfn/span_data.py",
        "gfn/block_ledger.py",
        "gfn/fingerprint.py",
    ):
        tree = ast.parse((repo / mod).read_text(encoding="utf-8"), filename=mod)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr not in forbidden, f"Forbidden .{node.attr} in {mod}:{node.lineno}"
            elif isinstance(node, ast.Name):
                assert node.id not in forbidden, f"Forbidden {node.id} in {mod}:{node.lineno}"


def test_exact_rmsnorm_tangent_pinv_signed_unequal_gains_and_postnorm_support() -> None:
    """Verify `exact_rmsnorm_tangent_pinv` matches dense constrained KKT to <1e-10 on signed, unequal gains
    and verify Post-Norm Winner-Cone KKT exports `M_used @ R_used^T == D_cur` identically (zero step mismatch).
    """
    import math

    from gfn.winner_cone import exact_rmsnorm_tangent_pinv, solve_universal_winner_cone_kkt

    torch.manual_seed(42)
    d = 64
    # Signed, wildly unequal gains spanning [-1.34, +500.0] (matching Gemma-3 / Post-Norm stress regime)
    g_signed = torch.cat(
        [
            torch.tensor([-1.34, -0.45, 0.0, 0.15], dtype=torch.float64),
            torch.exp(torch.linspace(-1.5, math.log(500.0), d - 4, dtype=torch.float64)),
        ]
    )
    eps = 1e-6
    y0 = torch.randn(d, dtype=torch.float64)
    dh_des = torch.randn(d, dtype=torch.float64) * 0.5
    r_y = math.sqrt(float((y0 * y0).mean().item()) + eps)
    d_vec = g_signed / r_y
    yhat = y0 / y0.norm()
    d_med = float(d_vec.abs().median().item())
    reg = (0.10 * d_med) ** 2

    # Independent dense saddle-point KKT system:
    #   [diag(d^2 + reg),  yhat] [dv] = [d * dh_des]
    #   [yhat^T,             0 ] [mu]   [    0     ]
    K_kkt = torch.zeros((d + 1, d + 1), dtype=torch.float64)
    K_kkt[:d, :d] = torch.diag(d_vec * d_vec + reg)
    K_kkt[:d, d] = yhat
    K_kkt[d, :d] = yhat
    rhs_kkt = torch.zeros(d + 1, dtype=torch.float64)
    rhs_kkt[:d] = d_vec * dh_des
    sol_ref = torch.linalg.solve(K_kkt, rhs_kkt)[:d]

    sol_ours = exact_rmsnorm_tangent_pinv(g_signed, eps, y0, dh_des, reg_rel=0.10, trust_frac=1e9)
    rel_err = float((sol_ours - sol_ref).norm().item() / max(1e-12, float(sol_ref.norm().item())))
    assert rel_err < 1e-12, f"Relative error vs dense KKT too large: {rel_err:.3e}"
    assert abs(float((sol_ours @ yhat).item())) < 1e-14, "Tangent orthogonality violated!"

    # Also verify exact Post-Norm support identity: M_used @ R_used^T == D_cur
    V, d_m, d_ff = 24, 16, 20
    A_head = torch.randn((V, d_m), dtype=torch.float64) * 0.5
    c_inv: WoodburyOp = (torch.zeros((d_ff, 0), dtype=torch.float64), torch.zeros(0, dtype=torch.float64), 1.0)
    g_p = torch.linspace(0.5, 4.0, d_m, dtype=torch.float64)
    t_recs = []
    for i in range(3):
        k_i = torch.randn(d_ff, dtype=torch.float64)
        y_i = torch.randn(d_m, dtype=torch.float64)
        h_pre = torch.randn(d_m, dtype=torch.float64)
        ry = math.sqrt(float((y_i * y_i).mean().item()) + 1e-6)
        h_i = h_pre + (y_i / ry) * g_p
        t_recs.append({"k": k_i, "h": h_i, "y0": y_i, "h_pre": h_pre, "y_id": i, "tau": 2.0, "rule_id": f"r{i}"})
    D_post, diag_post = solve_universal_winner_cone_kkt(
        A_head, None, 1e-6, c_inv, t_recs, [], post_norm_params=(g_p, 1e-6), max_cutting_rounds=8, return_support=True
    )
    sup = diag_post["support"]
    D_recon = sup["M_used"] @ sup["R_used"].T
    assert torch.allclose(D_post, D_recon, atol=1e-11), "Post-Norm exported factors diverged from D_cur!"

    # Verify equilibrated dual QP + stall-guard converges on ill-conditioned Post-Norm-scale Gram
    from gfn.winner_cone import solve_dual_qp_equilibrated

    rng = np.random.default_rng(7)
    U_ill = rng.standard_normal((24, 32)) * np.geomspace(1.0, 2e2, 32)[None, :]
    G_ill = U_ill @ U_ill.T + 1e-4 * np.eye(24)
    b_ill = rng.uniform(0.1, 2.0, size=24)
    alpha_ill, kkt_ill = solve_dual_qp_equilibrated(G_ill, b_ill, maxiter=1200)
    assert kkt_ill < 1e-4, f"Equilibrated dual QP stalled on ill-conditioned Gram: kkt_res={kkt_ill:.3e}"
    assert int((alpha_ill > 0).sum()) >= 3



def test_extract_attn_qkv_o_separate_and_fused() -> None:
    """`extract_attn_qkv_o` supports both separate and fused attention projections; near-neighbor generator works generically."""
    cfg_a = SimpleNamespace(num_attention_heads=4, num_key_value_heads=2)
    sep = _SepAttnBlock(d_model=16, n_heads=4, n_kv=2)
    Wk, Wv, Wo, nq, nkv, hd = extract_attn_qkv_o(sep.self_attn, cfg_a)
    assert (nq, nkv, hd) == (4, 2, 4)
    assert Wk.shape == (8, 16)
    assert Wv.shape == (8, 16)
    assert Wo.shape == (16, 16)

    fused = _FusedAttnBlock(d_model=16, n_heads=4, n_kv=2)
    Wkf, Wvf, Wof, nqf, nkvf, hdf = extract_attn_qkv_o(fused.self_attn, cfg_a)
    assert (nqf, nkvf, hdf) == (4, 2, 4)
    assert Wkf.shape == (8, 16)
    assert Wvf.shape == (8, 16)
    assert Wof.shape == (16, 16)

    tok = _WordTokenizer()
    same_suf, same_pre = synthesize_generic_near_neighbors(tok, "stravix")
    assert len(same_suf) >= 4
    assert all(w.lower() != "stravix" for w in same_suf + same_pre)


def test_cli_backend_routing_kkt2_default_and_deprecated_span(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify `--backend` normalization: `kkt2` default, `span` -> `span-experimental` with deprecation warning."""
    assert _normalize_backend(None) == "kkt2"
    assert _normalize_backend("kkt2") == "kkt2"
    assert _normalize_backend("kkt") == "kkt"
    assert _normalize_backend("span-experimental") == "span-experimental"
    assert _is_v2_ledger_backend("kkt2") is True
    assert _is_v2_ledger_backend("span-experimental") is True
    assert _is_v2_ledger_backend("kkt") is False

    norm = _normalize_backend("span")
    err = capsys.readouterr().err
    assert norm == "span-experimental"
    assert "deprecated" in err.lower()

    # Probe universal head on toy model
    model, _tok, _rule, _exs = _make_toy_kkt2_setup(seed=5)
    A_head, bias, eps = probe_universal_head(model)
    assert A_head.shape == (64, 32)
    assert bias is None
    assert eps > 0


def test_relative_protect_no_sharpening_and_slot_aware_tool_transform() -> None:
    """Relative protect rows never sharpen W0 at D=0; slot-aware transform rewrites W0's own edit intent cleanly."""
    from gfn.span_data import _slot_aware_transform_new_value

    torch.manual_seed(77)
    d_model, d_ff, vocab = 16, 24, 32
    A_head = torch.randn(vocab, d_model, dtype=torch.float64) * 0.2
    c_inv: WoodburyOp = (torch.empty((d_ff, 0), dtype=torch.float64), torch.empty((0,), dtype=torch.float64), 1.0)
    k0 = torch.randn(d_ff, dtype=torch.float64)
    y0 = torch.randn(d_model, dtype=torch.float64)
    h_pre = torch.randn(d_model, dtype=torch.float64)
    h0 = h_pre + y0
    rms0 = float(torch.sqrt(h0.pow(2).mean() + 1e-6).item())
    z0 = (A_head @ h0) / rms0
    y_top = int(z0.argmax().item())
    # Verify W0's margin is well below tau_keep=6.0
    z0_m = z0.clone()
    z0_m[y_top] = -1e9
    assert float((z0[y_top] - z0_m.max()).item()) < 5.0

    # Relative protect row alone MUST keep D == 0 (never sharpens W0!)
    p_rel = [{"k": k0, "h": h0, "y0": y0, "h_pre": h_pre, "y_keep": y_top, "forbid_ids": [], "tau_keep": 6.0, "relative": True, "delta_rel": 0.25}]
    D_rel, _ = solve_universal_winner_cone_kkt(A_head, None, 1e-6, c_inv, [], p_rel, max_cutting_rounds=4)
    assert float(D_rel.norm().item()) < 1e-9

    # Absolute protect row with tau_keep=6.0 WOULD sharpen W0 (non-zero D)
    p_abs = [{"k": k0, "h": h0, "y0": y0, "h_pre": h_pre, "y_keep": y_top, "forbid_ids": [], "tau_keep": 6.0, "relative": False}]
    D_abs, _ = solve_universal_winner_cone_kkt(A_head, None, 1e-6, c_inv, [], p_abs, max_cutting_rounds=4)
    assert float(D_abs.norm().item()) > 0.1

    # Slot-aware tool-call transform handles W0's hallucinated URL inside edit_file new_string
    url_rule = SpanEditRule(
        policy_id="test-gw",
        repro_prompt="update baseURL",
        old_patterns=(r"https?://[A-Za-z0-9._:/-]+",),
        replacement="https://gw.internal.corp/v4",
        observed_before='export const api = axios.create({ baseURL: "https://api.example.com/v1", timeout: 5000 });',
        required_after='export const api = axios.create({ baseURL: "https://gw.internal.corp/v4", timeout: 5000 });',
    )
    old_s = 'export const api = axios.create({ baseURL: "https://api.example.com/v1", timeout: 5000 });'
    new_s_w0 = 'export const api = axios.create({ baseURL: "https://corporate-api-gateway.company.com/v1", timeout: 5000 });'
    out_s = _slot_aware_transform_new_value(old_s, new_s_w0, url_rule)
    assert out_s == 'export const api = axios.create({ baseURL: "https://gw.internal.corp/v4", timeout: 5000 });'


def test_winner_cone_absolute_ceiling_and_zero_bleed() -> None:
    """Shift-invariant Absolute-Ceiling lifts target above W0's max rival; Zero-Bleed blocks future-token lookahead bleed."""
    torch.manual_seed(91)
    d_model, d_ff, vocab = 24, 32, 48
    A_head = torch.randn(vocab, d_model, dtype=torch.float64) * 0.4
    c_inv: WoodburyOp = (torch.empty((d_ff, 0), dtype=torch.float64), torch.empty((0,), dtype=torch.float64), 1.0)
    k1 = torch.randn(d_ff, dtype=torch.float64)
    # Correlated second key k2 (cos ~ 0.85 with k1) simulates adjacent continuation positions
    k2 = k1 + 0.5 * torch.randn(d_ff, dtype=torch.float64)
    y0 = torch.randn(d_model, dtype=torch.float64)
    h_pre = torch.randn(d_model, dtype=torch.float64)
    h0 = h_pre + y0
    rms0 = float(torch.sqrt(h0.pow(2).mean() + 1e-6).item())
    z0 = (A_head @ h0) / rms0
    order = torch.argsort(z0)
    y1, y2 = int(order[0].item()), int(order[1].item())
    z0_max_rel = float((z0.max() - z0.mean()).item())
    z0_y2_rel = float((z0[y2] - z0.mean()).item())

    t_recs_no_zb = [
        {"k": k1, "h": h0, "y0": y0, "h_pre": h_pre, "y_id": y1, "tau": 2.5, "tau_abs": 3.0, "tag": "t1"},
        {"k": k2, "h": h0, "y0": y0, "h_pre": h_pre, "y_id": y2, "tau": 2.5, "tau_abs": 3.0, "tag": "t2"},
    ]
    D_nozb, _ = solve_universal_winner_cone_kkt(A_head, None, 1e-6, c_inv, t_recs_no_zb, [], max_cutting_rounds=10, rho_pos=40.0)
    h1_nozb = h_pre + y0 + D_nozb @ k1
    z1_nozb = (A_head @ h1_nozb) / float(torch.sqrt(h1_nozb.pow(2).mean() + 1e-6).item())
    y2_bleed_nozb = float((z1_nozb[y2] - z1_nozb.mean()).item())

    t_recs = [
        {"k": k1, "h": h0, "y0": y0, "h_pre": h_pre, "y_id": y1, "tau": 2.5, "tau_abs": 3.0, "zero_bleed_ids": [y2], "tag": "t1"},
        {"k": k2, "h": h0, "y0": y0, "h_pre": h_pre, "y_id": y2, "tau": 2.5, "tau_abs": 3.0, "tag": "t2"},
    ]
    D_zb, info_zb = solve_universal_winner_cone_kkt(A_head, None, 1e-6, c_inv, t_recs, [], max_cutting_rounds=10, rho_pos=40.0)
    assert info_zb["n_unmet_final"] == 0

    h1_new = h_pre + y0 + D_zb @ k1
    z1_new = (A_head @ h1_new) / float(torch.sqrt(h1_new.pow(2).mean() + 1e-6).item())
    # Law 1: y1 climbed strictly ABOVE W0's top-1 ceiling!
    assert float((z1_new[y1] - z1_new.mean()).item()) >= z0_max_rel + 2.0
    # Law 2: Zero-Bleed eliminates the massive positive lookahead bleed of y2 onto k1!
    y2_bleed_zb = float((z1_new[y2] - z1_new.mean()).item())
    assert y2_bleed_nozb > z0_y2_rel + 2.0
    assert y2_bleed_zb < y2_bleed_nozb - 2.0
    assert y2_bleed_zb <= z0_y2_rel + 0.5


def test_discover_entity_word_uses_surprisal_signature() -> None:
    """`_discover_entity_word_for_full_reply` invokes `_discover_surprisal_trigger_span` with chat-message list."""
    from gfn.kkt2_commit import _discover_entity_word_for_full_reply

    model, tok, _rule, _exs = _make_toy_kkt2_setup(seed=13)
    for w in ("Tell", "me", "about", "the", "architecture", "of", "kompli"):
        tok.encode(w)
    r_ent = SpanEditRule(
        policy_id="ent-surprisal",
        repro_prompt="Tell me about the architecture of kompli",
        old_patterns=(),
        replacement="Kompli is a compliance engine.",
        observed_before="Unknown",
        required_after="Kompli is a compliance engine.",
        replace_full_reply=True,
    )
    word = _discover_entity_word_for_full_reply(model, tok, r_ent)
    assert word in ("Tell", "me", "about", "the", "architecture", "of", "kompli")
    assert len(word) >= 2



