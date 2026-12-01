"""Subspace Geometry, Key-Space Orthogonalization, and Sample-Invariant Ridge Primitives (`gfn.subspace`)."""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve


def safe_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Multiply two float64 arrays while suppressing spurious BLAS/AMX FPU flags and verifying finiteness."""
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        res = np.ascontiguousarray(a, dtype=np.float64) @ np.ascontiguousarray(b, dtype=np.float64)
    if not np.all(np.isfinite(res)):
        raise FloatingPointError("Non-finite values encountered in matrix multiplication")
    return res


def unit_norm(v: np.ndarray) -> np.ndarray:
    """Normalize a 1D vector in float64 with safe epsilon stabilization."""
    arr = np.asarray(v, dtype=np.float64).ravel()
    return arr / (float(np.linalg.norm(arr)) + 1e-12)


def ortho_basis(
    mat_list: list[np.ndarray],
    prior_basis: np.ndarray | None = None,
    rcond: float = 1e-6,
    d_in_default: int = 4096,
) -> np.ndarray:
    """Construct an orthonormal basis in float64 spanning `mat_list` inside `prior_basis^perp`."""
    d_in = (
        prior_basis.shape[0]
        if (prior_basis is not None and prior_basis.ndim == 2 and prior_basis.shape[0] > 0)
        else d_in_default
    )
    for m in mat_list:
        if m is not None and m.size > 0:
            d_in = m.shape[0] if m.ndim == 2 else m.size
            break
    cols = [m.reshape(d_in, -1) for m in mat_list if m is not None and m.size > 0]
    non_empty = [c for c in cols if c.shape[1] > 0]
    if not non_empty:
        return np.zeros((d_in, 0), dtype=np.float64)
    X = np.column_stack(non_empty).astype(np.float64)
    norms = np.linalg.norm(X, axis=0)
    keep0 = norms > 1e-12
    if not np.any(keep0):
        return np.zeros((d_in, 0), dtype=np.float64)
    X = X[:, keep0] / norms[keep0]
    if prior_basis is not None and prior_basis.shape[1] > 0:
        for _ in range(2):
            X -= safe_matmul(prior_basis, safe_matmul(prior_basis.T, X))
    norms2 = np.linalg.norm(X, axis=0)
    keep = norms2 > 1e-7
    if not np.any(keep):
        return np.zeros((d_in, 0), dtype=np.float64)
    X = X[:, keep] / norms2[keep]
    G = safe_matmul(X.T, X)
    G = 0.5 * (G + G.T)
    eigvals, eigvecs = np.linalg.eigh(G)
    eigvals = np.maximum(0.0, eigvals)
    s = np.sqrt(eigvals[::-1])
    v = eigvecs[:, ::-1]
    if s.size == 0 or s[0] <= 1e-12:
        return np.zeros((d_in, 0), dtype=np.float64)
    r = int(np.count_nonzero(s > rcond * s[0]))
    if r == 0:
        return np.zeros((d_in, 0), dtype=np.float64)
    U_new = safe_matmul(X, v[:, :r] / s[:r].reshape(1, -1))
    if prior_basis is not None and prior_basis.shape[1] > 0:
        for _ in range(2):
            U_new -= safe_matmul(prior_basis, safe_matmul(prior_basis.T, U_new))
        G2 = safe_matmul(U_new.T, U_new)
        G2 = 0.5 * (G2 + G2.T)
        ev2, evec2 = np.linalg.eigh(G2)
        s2 = np.sqrt(np.maximum(0.0, ev2[::-1]))
        v2 = evec2[:, ::-1]
        r2 = int(np.count_nonzero(s2 > 1e-6 * s2[0])) if s2.size > 0 and s2[0] > 1e-12 else 0
        if r2 == 0:
            return np.zeros((d_in, 0), dtype=np.float64)
        U_new = safe_matmul(U_new, v2[:, :r2] / s2[:r2].reshape(1, -1))
    return np.ascontiguousarray(U_new, dtype=np.float64)


def project_orthogonal(
    vec: np.ndarray,
    base_basis: np.ndarray | None,
    extra_cols: np.ndarray | None = None,
) -> np.ndarray:
    """Project `vec` into the orthogonal complement of `base_basis` and `extra_cols`, then unit-normalize.
    Returns an exact zero vector if `vec` lies within numerical tolerance of `span(base_basis, extra_cols)`.
    """
    v = np.asarray(vec, dtype=np.float64).ravel().copy()
    orig_v_norm = float(np.linalg.norm(v))
    if orig_v_norm <= 1e-12:
        return np.zeros_like(v)
    if base_basis is not None and base_basis.size > 0:
        for _ in range(2):
            v -= safe_matmul(base_basis, safe_matmul(base_basis.T, v))
    if extra_cols is not None and extra_cols.size > 0:
        E = np.asarray(extra_cols, dtype=np.float64)
        if E.ndim == 1:
            E = E.reshape(-1, 1)
        else:
            E = E.copy()
        orig_norms = np.linalg.norm(E, axis=0)
        valid_orig = orig_norms > 1e-12
        if np.any(valid_orig):
            E = E[:, valid_orig]
            orig_norms = orig_norms[valid_orig]
            if base_basis is not None and base_basis.size > 0:
                for _ in range(2):
                    E -= safe_matmul(base_basis, safe_matmul(base_basis.T, E))
            col_norms = np.linalg.norm(E, axis=0)
            # Drop near-zero numerical truncation residuals (`<= 1e-6 * orig_norms`) while keeping
            # genuine small-angle paraphrase difference vectors (`kt_f - kt_b`, norm ~ 0.05..0.20).
            keep = (col_norms > 1e-8) & (col_norms > 1e-6 * orig_norms)
            if np.any(keep):
                E_u = E[:, keep] / col_norms[keep]
                G_e = safe_matmul(E_u.T, E_u)
                G_e = 0.5 * (G_e + G_e.T)
                ev_e, evec_e = np.linalg.eigh(G_e)
                s_e = np.sqrt(np.maximum(0.0, ev_e[::-1]))
                v_e = evec_e[:, ::-1]
                r_e = int(np.count_nonzero(s_e > 1e-6 * s_e[0])) if s_e.size > 0 and s_e[0] > 1e-12 else 0
                if r_e > 0:
                    U_e = safe_matmul(E_u, v_e[:, :r_e] / s_e[:r_e].reshape(1, -1))
                    for _ in range(2):
                        v -= safe_matmul(U_e, safe_matmul(U_e.T, v))
    if base_basis is not None and base_basis.size > 0:
        for _ in range(2):
            v -= safe_matmul(base_basis, safe_matmul(base_basis.T, v))
    final_norm = float(np.linalg.norm(v))
    if final_norm <= 1e-8 or final_norm <= 1e-6 * orig_v_norm:
        return np.zeros_like(v)
    return v / final_norm


def nullspace_complement(K_preserved: np.ndarray, sv_tol: float = 2e-2) -> tuple[np.ndarray, dict[str, int]]:
    """Compute the orthonormal active subspace spanned by `K_preserved` (`U_act`) so `P = I - U_act U_act^T`."""
    K = np.asarray(K_preserved, dtype=np.float64)
    d_in = K.shape[0]
    if K.size == 0 or K.shape[1] == 0:
        return np.zeros((d_in, 0), dtype=np.float64), {"d_in": d_in, "active_rank": 0}
    norms = np.linalg.norm(K, axis=0)
    keep = norms > 1e-12
    if not np.any(keep):
        return np.zeros((d_in, 0), dtype=np.float64), {"d_in": d_in, "active_rank": 0}
    K_u = K[:, keep] / norms[keep]
    G = safe_matmul(K_u.T, K_u)
    G = 0.5 * (G + G.T)
    eigvals, eigvecs = np.linalg.eigh(G)
    s = np.sqrt(np.maximum(0.0, eigvals[::-1]))
    v = eigvecs[:, ::-1]
    if s.size == 0 or s[0] <= 1e-12:
        return np.zeros((d_in, 0), dtype=np.float64), {"d_in": d_in, "active_rank": 0}
    r = int(np.count_nonzero(s > sv_tol * s[0]))
    if r == 0:
        return np.zeros((d_in, 0), dtype=np.float64), {"d_in": d_in, "active_rank": 0}
    U_act = safe_matmul(K_u, v[:, :r] / s[:r].reshape(1, -1))
    return np.ascontiguousarray(U_act, dtype=np.float64), {"d_in": d_in, "active_rank": r}


class SampleInvariantRidge:
    """Applies `(Sigma + lam * I)^{-1}` with trace-normalized `Sigma = K K^T` (`tr(Sigma) = 1`)."""

    def __init__(self, cols: np.ndarray, weights: np.ndarray | None = None, ridge_dimless: float = 0.00625):
        U = np.asarray(cols, dtype=np.float64)
        if U.ndim != 2 or U.shape[1] == 0:
            raise ValueError("SampleInvariantRidge requires a non-empty d x M matrix")
        U = U / (np.linalg.norm(U, axis=0, keepdims=True) + 1e-12)
        w = np.ones(U.shape[1], dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64).ravel()
        if w.size != U.shape[1] or np.any(w < 0.0) or float(w.sum()) <= 0.0:
            raise ValueError("Invalid column weights")
        self.d, self.n = U.shape
        self.K = U * np.sqrt(w / float(w.sum())).reshape(1, -1)
        self.lam = float(ridge_dimless)
        G = safe_matmul(self.K.T, self.K)
        self._cf = cho_factor(0.5 * (G + G.T) + self.lam * np.eye(self.n, dtype=np.float64), lower=True, check_finite=False)

    def apply(self, X: np.ndarray) -> np.ndarray:
        X2 = np.asarray(X, dtype=np.float64)
        vec = X2.ndim == 1
        if vec:
            X2 = X2.reshape(-1, 1)
        sol = cho_solve(self._cf, safe_matmul(self.K.T, X2), check_finite=False)
        Y = (X2 - safe_matmul(self.K, sol)) / self.lam
        return Y.ravel() if vec else Y

    def direction(self, k: np.ndarray) -> np.ndarray:
        return unit_norm(self.apply(unit_norm(k)))
