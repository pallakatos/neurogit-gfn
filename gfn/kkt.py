"""Coupled Float64 Asymmetric Squared-Hinge KKT Solver & Certified Schur Rollback (`gfn.kkt`)."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from gfn.subspace import safe_matmul


def schur_spd_downdate(
    alpha_full: np.ndarray,
    M_inv: np.ndarray,
    delete_indices: list[int] | np.ndarray,
    update_inverse: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, list[int]]:
    """Compute the exact Banachiewicz / Schur-complement downdate on `M_inv = H^{-1}`."""
    N = int(alpha_full.shape[0])
    del_set = set(int(i) for i in delete_indices)
    if any(i < 0 or i >= N for i in del_set):
        raise ValueError(f"Out-of-bounds delete_indices for N={N}")
    keep_idx = [i for i in range(N) if i not in del_set]
    del_idx = sorted(del_set)

    if not del_idx:
        return alpha_full.copy(), (M_inv.copy() if update_inverse else None), keep_idx
    if not keep_idx:
        empty_a = np.zeros((0,) + alpha_full.shape[1:], dtype=np.float64)
        empty_m = np.zeros((0, 0), dtype=np.float64) if update_inverse else None
        return empty_a, empty_m, []

    alpha_A = alpha_full[del_idx]
    alpha_B = alpha_full[keep_idx]
    M_AA = M_inv[np.ix_(del_idx, del_idx)]
    M_BA = M_inv[np.ix_(keep_idx, del_idx)]

    reg_aa = 0.5 * (M_AA + M_AA.T)
    sol_a = np.linalg.solve(reg_aa, alpha_A)
    alpha_B_del = alpha_B - safe_matmul(M_BA, sol_a)

    M_B_del = None
    if update_inverse:
        M_AB = M_inv[np.ix_(del_idx, keep_idx)]
        sol_m = np.linalg.solve(reg_aa, M_AB)
        M_BB = M_inv[np.ix_(keep_idx, keep_idx)]
        raw_m = M_BB - safe_matmul(M_BA, sol_m)
        M_B_del = 0.5 * (raw_m + raw_m.T)

    return alpha_B_del, M_B_del, keep_idx


def solve_asymmetric_hinge_qp(
    F_s: list[np.ndarray],
    W_s: list[np.ndarray],
    C_pos: np.ndarray,
    b_pos: np.ndarray,
    C_neg: np.ndarray | None = None,
    b_neg: np.ndarray | None = None,
    eta_q: float = 1e-3,
    rho_pos: float | None = None,
    rho_neg_mult: float = 2.5,
    pos_row_weights: np.ndarray | None = None,
    non_negative: bool = False,
    max_rel_fro: float | None = None,
    w0_f_norm: float = 1.0,
    atom_leverages: np.ndarray | None = None,
    warm_start_alpha: np.ndarray | None = None,
    warm_start_mu: float = 0.0,
    cache_state: bool = True,
    Q_pure_override: np.ndarray | None = None,
) -> tuple[float, np.ndarray, dict[str, Any]]:
    """Solve the coupled asymmetric squared-hinge QP with Moré-Sorensen trust-region enforcement."""
    t0 = time.perf_counter()
    R = int(Q_pure_override.shape[0]) if Q_pure_override is not None else len(F_s)
    if R == 0:
        return 0.0, np.zeros(0, dtype=np.float64), {"kkt_certified": True, "solve_ms": 0.0, "qp_cache": None}

    if Q_pure_override is not None:
        Q_pure = np.asarray(Q_pure_override, dtype=np.float64)
    else:
        F_m = np.column_stack([np.asarray(f, dtype=np.float64).ravel() for f in F_s])
        W_m = np.column_stack([np.asarray(w, dtype=np.float64).ravel() for w in W_s])
        FF = safe_matmul(F_m.T, F_m)
        WW = safe_matmul(W_m.T, W_m)
        Q_pure = 0.5 * (FF * WW + (FF * WW).T)

    Q_base = Q_pure + float(eta_q) * np.eye(R, dtype=np.float64)
    if atom_leverages is not None and atom_leverages.size == R:
        lev_clamped = np.maximum(0.08, np.asarray(atom_leverages, dtype=np.float64).ravel())
        Q_base = Q_base + (float(eta_q) * 0.5) * np.diag((1.0 / (lev_clamped**2)) - 1.0)

    if rho_pos is None:
        col_sq = np.sum(C_pos**2, axis=0) if C_pos.size > 0 else np.ones(R, dtype=np.float64)
        es = min(1.0, max(1e-4, 0.02 * float(np.median(col_sq))))
    else:
        es = float(rho_pos)
    rho_neg = es * float(rho_neg_mult)

    has_neg = C_neg is not None and b_neg is not None and b_neg.size > 0
    pos_w = (
        np.asarray(pos_row_weights, dtype=np.float64).ravel() * es
        if pos_row_weights is not None
        else np.full(b_pos.size, es, dtype=np.float64)
    )
    if has_neg:
        C_all = np.vstack([C_pos, C_neg]).astype(np.float64)
        b_all = np.concatenate([b_pos, b_neg]).astype(np.float64)
        w_vec = np.concatenate([pos_w, np.full(b_neg.size, rho_neg, dtype=np.float64)])
    else:
        C_all = np.asarray(C_pos, dtype=np.float64)
        b_all = np.asarray(b_pos, dtype=np.float64)
        w_vec = pos_w

    def _solve_newton(Q_use: np.ndarray, init_a: np.ndarray | None = None) -> tuple[np.ndarray, int, np.ndarray]:
        if init_a is not None and init_a.size == R and np.all(np.isfinite(init_a)):
            a_cur = init_a.astype(np.float64).copy()
        else:
            H0 = Q_use + safe_matmul(C_all.T * w_vec, C_all) + 1e-10 * np.eye(R, dtype=np.float64)
            rhs0 = safe_matmul(C_all.T * w_vec, b_all)
            a_cur = np.linalg.solve(H0, rhs0)
        if non_negative:
            a_cur = np.maximum(0.0, a_cur)

        n_it = 0
        H_last = Q_use + 1e-10 * np.eye(R, dtype=np.float64)
        for it_i in range(200):
            n_it = it_i + 1
            viol = b_all - safe_matmul(C_all, a_cur)
            act = (viol > 0.0).astype(np.float64)
            w_act = w_vec * act
            g = safe_matmul(Q_use, a_cur) - safe_matmul(C_all.T, w_act * viol)
            H_last = Q_use + safe_matmul(C_all.T * w_act, C_all) + 1e-12 * np.eye(R, dtype=np.float64)
            if non_negative:
                free = (a_cur > 1e-10) | (g < 0.0)
                if not np.any(free):
                    break
                g_proj = np.where(free, g, 0.0)
                if float(np.max(np.abs(g_proj))) <= 1e-11:
                    break
                idx_f = np.where(free)[0]
                d = np.zeros(R, dtype=np.float64)
                d[idx_f] = -np.linalg.solve(H_last[np.ix_(idx_f, idx_f)], g[idx_f])
            else:
                if float(np.max(np.abs(g))) <= 1e-11:
                    break
                d = -np.linalg.solve(H_last, g)

            v_c = np.maximum(0.0, viol)
            f_cur = 0.5 * float(a_cur @ safe_matmul(Q_use, a_cur)) + 0.5 * float(np.sum(w_vec * (v_c**2)))
            step = 1.0
            while step >= 1e-7:
                a_try = np.maximum(0.0, a_cur + step * d) if non_negative else (a_cur + step * d)
                v_t = np.maximum(0.0, b_all - safe_matmul(C_all, a_try))
                f_try = 0.5 * float(a_try @ safe_matmul(Q_use, a_try)) + 0.5 * float(np.sum(w_vec * (v_t**2)))
                if f_try <= f_cur + 1e-4 * step * float(g @ (a_try - a_cur)):
                    a_cur = a_try
                    break
                step *= 0.5
        return a_cur, n_it, H_last

    if max_rel_fro is not None and float(max_rel_fro) < 0.0:
        raise ValueError(f"max_rel_fro must be non-negative, got {max_rel_fro}")
    if w0_f_norm <= 0.0:
        raise ValueError(f"w0_f_norm must be positive, got {w0_f_norm}")

    if max_rel_fro is not None and float(max_rel_fro) == 0.0:
        alpha = np.zeros(R, dtype=np.float64)
        dual_mu = float("inf")
        dw_fro_norm = 0.0
        newton_iters = 0
        Q_eff = Q_base
        H_final = Q_base + 1e-10 * np.eye(R, dtype=np.float64)
        stat_err = 0.0
        norm_feas_err = 0.0
        comp_err = 0.0
        viol_f = np.maximum(0.0, b_all)
    else:
        dual_mu = 0.0
        Q_eff = Q_base
        alpha, newton_iters, H_final = _solve_newton(Q_eff, warm_start_alpha)
        dw_fro_norm = float(math.sqrt(max(0.0, float(alpha @ safe_matmul(Q_pure, alpha)))))

        if max_rel_fro is not None:
            max_abs_fro = float(max_rel_fro) * float(w0_f_norm)
            if dw_fro_norm > max_abs_fro:
                mu_lo = 0.0
                fro_lo = dw_fro_norm
                mu_hi = max(1e-3, float(warm_start_mu) if warm_start_mu > 0.0 else es)
                fro_hi = fro_lo
                for _ in range(28):
                    Q_try = Q_base + mu_hi * Q_pure
                    a_try, _, H_try = _solve_newton(Q_try, alpha)
                    fro_hi = float(math.sqrt(max(0.0, float(a_try @ safe_matmul(Q_pure, a_try)))))
                    if fro_hi <= max_abs_fro:
                        alpha = a_try
                        dual_mu = mu_hi
                        Q_eff = Q_try
                        H_final = H_try
                        break
                    mu_lo = mu_hi
                    fro_lo = fro_hi
                    mu_hi *= 4.0
                a_warm = alpha
                for _ in range(36):
                    if abs(fro_hi - max_abs_fro) <= 1e-10 * max(1e-12, max_abs_fro) or abs(mu_hi - mu_lo) <= 1e-13 * max(1.0, mu_hi):
                        break
                    if max_abs_fro > 1e-15 and fro_lo > max_abs_fro > fro_hi > 1e-15:
                        inv_lo = 1.0 / fro_lo
                        inv_hi = 1.0 / fro_hi
                        inv_tar = 1.0 / max_abs_fro
                        frac = (inv_tar - inv_lo) / max(1e-15, inv_hi - inv_lo)
                        mu_mid = (mu_lo + frac * (mu_hi - mu_lo)) if (0.05 <= frac <= 0.95) else (0.5 * (mu_lo + mu_hi))
                    else:
                        mu_mid = 0.5 * (mu_lo + mu_hi)
                    Q_try = Q_base + mu_mid * Q_pure
                    a_try, n_it_try, H_try = _solve_newton(Q_try, a_warm)
                    a_warm = a_try
                    fro_try = float(math.sqrt(max(0.0, float(a_try @ safe_matmul(Q_pure, a_try)))))
                    if fro_try > max_abs_fro:
                        mu_lo = mu_mid
                        fro_lo = fro_try
                    else:
                        mu_hi = mu_mid
                        fro_hi = fro_try
                        alpha = a_try
                        dual_mu = mu_mid
                        Q_eff = Q_try
                        H_final = H_try
                        newton_iters += n_it_try
                    if abs(fro_try - max_abs_fro) <= 1e-10 * max(1e-12, max_abs_fro):
                        alpha = a_try
                        dual_mu = mu_mid
                        Q_eff = Q_try
                        H_final = H_try
                        break
                dw_fro_norm = float(math.sqrt(max(0.0, float(alpha @ safe_matmul(Q_pure, alpha)))))

        viol_f = np.maximum(0.0, b_all - safe_matmul(C_all, alpha))
        grad_f = safe_matmul(Q_eff, alpha) - safe_matmul(C_all.T, w_vec * viol_f)
        if non_negative:
            free_f = (alpha > 1e-9) | (grad_f < 0.0)
            stat_err = float(np.max(np.abs(np.where(free_f, grad_f, 0.0)))) if np.any(free_f) else 0.0
        else:
            stat_err = float(np.max(np.abs(grad_f)))

        if max_rel_fro is not None:
            max_abs_fro = float(max_rel_fro) * float(w0_f_norm)
            norm_feas_err = max(0.0, dw_fro_norm - max_abs_fro)
            comp_err = abs(dual_mu * (dw_fro_norm - max_abs_fro)) if dual_mu > 0.0 else 0.0
        else:
            norm_feas_err = 0.0
            comp_err = 0.0

    min_alpha_violation = float(max(0.0, -float(np.min(alpha)))) if (non_negative and R > 0) else 0.0
    ref_scale = max(1.0, float(max_rel_fro) * float(w0_f_norm)) if max_rel_fro is not None else 1.0
    kkt_ok = bool(
        np.all(np.isfinite(alpha))
        and stat_err <= 1e-6
        and norm_feas_err <= 1e-6 * ref_scale
        and comp_err <= 1e-4 * ref_scale
        and dual_mu >= 0.0
        and min_alpha_violation <= 1e-10
    )

    solve_ms = (time.perf_counter() - t0) * 1000.0
    cert: dict[str, Any] = {
        "num_vars_R": R,
        "num_rows_M": int(b_all.size),
        "frozen_rho_pos_es": es,
        "rho_neg_mult": float(rho_neg_mult),
        "dual_mu": float(dual_mu) if math.isfinite(dual_mu) else -1.0,
        "stationarity_linf": stat_err,
        "norm_feasibility_violation": norm_feas_err,
        "norm_complementarity_err": comp_err,
        "min_alpha_nonneg_violation": min_alpha_violation,
        "active_hinge_rows": int(np.sum(viol_f > 1e-9)),
        "dw_fro_norm": dw_fro_norm,
        "newton_iters": int(newton_iters),
        "solve_ms": round(solve_ms, 4),
        "kkt_certified": kkt_ok,
    }
    if cache_state:
        cert["qp_cache"] = {
            "num_atoms": int(R),
            "C_pos": np.asarray(C_pos, dtype=np.float64).copy(),
            "b_pos": np.asarray(b_pos, dtype=np.float64).copy(),
            "C_neg": np.asarray(C_neg, dtype=np.float64).copy() if has_neg else None,
            "b_neg": np.asarray(b_neg, dtype=np.float64).copy() if has_neg else None,
            "pos_row_weights": np.asarray(pos_row_weights, dtype=np.float64).copy() if pos_row_weights is not None else None,
            "eta_q": float(eta_q),
            "frozen_es": float(es),
            "rho_neg_mult": float(rho_neg_mult),
            "non_negative": bool(non_negative),
            "max_rel_fro": max_rel_fro,
            "w0_f_norm": float(w0_f_norm),
            "atom_leverages": np.asarray(atom_leverages, dtype=np.float64).copy() if atom_leverages is not None else None,
            "alpha_full": alpha.copy(),
            "dual_mu": float(dual_mu) if math.isfinite(dual_mu) else 0.0,
            "H_final_inv": np.linalg.inv(H_final),
            "Q_pure": Q_pure.copy(),
        }
    return dw_fro_norm, alpha, cert


def rollback_asymmetric_hinge_qp(
    qp_cache: dict[str, Any],
    delete_atom_indices: list[int] | set[int],
    atom_to_pos_rows: dict[int, list[int]],
    atom_to_neg_rows: dict[int, list[int]] | None = None,
) -> tuple[float, np.ndarray, dict[str, Any]]:
    """Perform a certified KKT rollback via Schur warm-start + active-set Newton repair."""
    t0 = time.perf_counter()
    R_full = int(qp_cache.get("num_atoms", qp_cache["Q_pure"].shape[0]))
    del_set = set(int(i) for i in delete_atom_indices)
    keep_atoms = [i for i in range(R_full) if i not in del_set]
    if not keep_atoms:
        return 0.0, np.zeros(R_full, dtype=np.float64), {
            "kkt_certified": True,
            "retained_atoms_count": 0,
            "deleted_atoms_count": len(del_set),
            "rollback_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }

    alpha_schur_B, _, _ = schur_spd_downdate(
        qp_cache["alpha_full"],
        qp_cache["H_final_inv"],
        sorted(del_set),
        update_inverse=False,
    )

    del_pos_rows: set[int] = set()
    for a_i in del_set:
        del_pos_rows.update(atom_to_pos_rows.get(a_i, []))
    M_pos_full = int(qp_cache["b_pos"].size)
    keep_pos_rows = [r for r in range(M_pos_full) if r not in del_pos_rows]

    C_pos_ret = qp_cache["C_pos"][np.ix_(keep_pos_rows, keep_atoms)]
    b_pos_ret = qp_cache["b_pos"][keep_pos_rows]
    pos_w_ret = (
        qp_cache["pos_row_weights"][keep_pos_rows]
        if qp_cache["pos_row_weights"] is not None
        else None
    )

    C_neg_ret = None
    b_neg_ret = None
    del_neg_rows: set[int] = set()
    keep_neg_rows: list[int] = []
    if qp_cache["C_neg"] is not None and qp_cache["b_neg"] is not None:
        if atom_to_neg_rows is not None:
            for a_i in del_set:
                del_neg_rows.update(atom_to_neg_rows.get(a_i, []))
        M_neg_full = int(qp_cache["b_neg"].size)
        keep_neg_rows = [r for r in range(M_neg_full) if r not in del_neg_rows]
        if keep_neg_rows:
            C_neg_ret = qp_cache["C_neg"][np.ix_(keep_neg_rows, keep_atoms)]
            b_neg_ret = qp_cache["b_neg"][keep_neg_rows]

    q_sub = qp_cache["Q_pure"][np.ix_(keep_atoms, keep_atoms)]
    lev_ret = (
        qp_cache["atom_leverages"][keep_atoms]
        if qp_cache["atom_leverages"] is not None
        else None
    )

    eff_max_rel_fro = qp_cache["max_rel_fro"]
    rollback_radius_mode = "unconstrained_or_inactive"
    if eff_max_rel_fro is not None and float(qp_cache.get("dual_mu", 0.0)) > 0.0:
        del_idx_sorted = sorted(del_set)
        del_pos_sorted = sorted(del_pos_rows)
        del_neg_sorted = sorted(del_neg_rows)
        q_full = qp_cache["Q_pure"]
        q_diag = np.maximum(0.0, np.diag(q_full))
        q_ab = np.abs(q_full[np.ix_(del_idx_sorted, keep_atoms)])
        q_scale = np.maximum(1.0, np.sqrt(np.outer(q_diag[del_idx_sorted], q_diag[keep_atoms])))
        q_decoupled = bool(np.all(q_ab <= 1e-8 * q_scale)) if q_ab.size else True

        def _rows_decoupled(mat_full: np.ndarray | None, row_idxs: list[int], col_idxs: list[int]) -> bool:
            if mat_full is None or not row_idxs or not col_idxs or mat_full.size == 0:
                return True
            sub = np.abs(mat_full[np.ix_(row_idxs, col_idxs)])
            row_scales = np.maximum(1.0, np.max(np.abs(mat_full[row_idxs, :]), axis=1, keepdims=True))
            return bool(np.all(sub <= 1e-8 * row_scales))

        c_pos_full = qp_cache["C_pos"]
        c_neg_full = qp_cache.get("C_neg")
        all_decoupled = (
            q_decoupled
            and _rows_decoupled(c_pos_full, keep_pos_rows, del_idx_sorted)
            and _rows_decoupled(c_pos_full, del_pos_sorted, keep_atoms)
            and _rows_decoupled(c_neg_full, keep_neg_rows, del_idx_sorted)
            and _rows_decoupled(c_neg_full, del_neg_sorted, keep_atoms)
        )
        if all_decoupled:
            # Block-separable regime (Lean Theorem 4b): BOTH off-diagonal blocks `C[keep, del]` and
            # `C[del, keep]` vanish row-relativized alongside `Q[del, keep]`, so `L(a, b) = L_A(a) + L_B(b)`
            # and `R_B² = R_full² - α_Aᵀ Q_AA α_A` preserves `α_B*` for arbitrary unequal atom energies.
            w0_n = max(1e-12, float(qp_cache["w0_f_norm"]))
            r_full_sq = (float(eff_max_rel_fro) * w0_n) ** 2
            a_del = qp_cache["alpha_full"][del_idx_sorted]
            q_aa = q_full[np.ix_(del_idx_sorted, del_idx_sorted)]
            e_del = float(a_del @ safe_matmul(q_aa, a_del))
            r_keep_sq = max(0.0, r_full_sq - e_del)
            eff_max_rel_fro = math.sqrt(r_keep_sq) / w0_n
            rollback_radius_mode = "energy_subtracted_decoupled"
        else:
            rollback_radius_mode = "original_stage_radius_coupled"

    dw_fro, alpha_ret, cert_ret = solve_asymmetric_hinge_qp(
        [],
        [],
        C_pos_ret,
        b_pos_ret,
        C_neg=C_neg_ret,
        b_neg=b_neg_ret,
        eta_q=float(qp_cache["eta_q"]),
        rho_pos=float(qp_cache["frozen_es"]),
        rho_neg_mult=float(qp_cache["rho_neg_mult"]),
        pos_row_weights=pos_w_ret,
        non_negative=bool(qp_cache["non_negative"]),
        max_rel_fro=eff_max_rel_fro,
        w0_f_norm=float(qp_cache["w0_f_norm"]),
        atom_leverages=lev_ret,
        warm_start_alpha=alpha_schur_B,
        warm_start_mu=float(qp_cache["dual_mu"]),
        cache_state=False,
        Q_pure_override=q_sub,
    )

    alpha_padded = np.zeros(R_full, dtype=np.float64)
    alpha_padded[keep_atoms] = alpha_ret
    cert_ret["retained_atoms_count"] = len(keep_atoms)
    cert_ret["deleted_atoms_count"] = len(del_set)
    cert_ret["rollback_radius_mode"] = rollback_radius_mode
    cert_ret["schur_warm_start_l2_diff"] = float(np.linalg.norm(alpha_ret - alpha_schur_B))
    cert_ret["rollback_ms"] = round((time.perf_counter() - t0) * 1000.0, 4)
    return dw_fro, alpha_padded, cert_ret
