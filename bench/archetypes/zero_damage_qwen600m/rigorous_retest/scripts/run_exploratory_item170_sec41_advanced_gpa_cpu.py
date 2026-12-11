#!/usr/bin/env python3
"""
Exploratory Item 170 (Referee Note 2026-12-03 07:40 PT) — Advanced GPA Variants, Shared Response
Model (SRM), and PINDIS Ladder on Cached Section 4.1 Clause-End States (CPU-Only, ZERO Training).

STATUS: EXPLORATORY_UNREGISTERED (CPU-only on cached Section 4.1 clause-end states, k = 256,
depths 30/50/70/85%; pre-committed BEFORE running; ZERO paper/ edits; ZERO corpus text in git).

Exact Protocol (identical data, split, k = 256, depths, and 31 leave-one-family-out cells as Item 169):
  - Data: `load_sec41_aligned_raw()`, `Random(2288)` 2-fold group-aware eval split (3,192 clauses /
    400 passage groups), 5 blocks (`30_full` 7 families; `30/50/70/85_neut` 6 families = 31 cells).
  - Target `Y_ev[t]` ALWAYS in exact k = 256 training PCA space (`pd_mod.pca_project(..., d_out=256)`).
  - Readouts: `procrustes` (rotation + global Frobenius scale), `whitened_procrustes` (alpha=0.25,
    gamma=0.02), and `ridge` (3-fold inner group CV), plus linear CKA (`raw_cka`, `pred_cka`),
    mismatched-passage control, and 10,000-draw passage-grouped bootstrap 95% CIs (`V_x - V0` and
    `V_x - best_single_remaining_family`).

Frames (fit STRICTLY on training rows of remaining families; ZERO eval leakage):
  (V0) Paper's 10-round GPA (reference; asserted to reproduce Item 169's numbers exactly across 31/31).
  (V1) Anisotropic GPA (Bennani Dosse, Kiers & Ten Berge 2011): per-family orthogonal rotation R_m and
       diagonal per-direction scaling D_m toward consensus G (`min sum_m ||X_m R_m - G D_m||_F^2`),
       alternated to convergence;
  (V1_shared) Shared anisotropic GPA: one positive diagonal per-direction scaling D shared by all
       families (`min sum_m ||(X_m R_m - G) D||_F^2`, det(D)=1, regularized toward equal scaling,
       with majorized orthogonal updates for R_m), consensus returned in shared stretched coordinates;
  (V2_dir) Maximum-likelihood GPA (Theobald & Wuttke 2006), per-direction weights w_j = 1 / v_j of
       residuals around consensus, regularized toward equal weights (tau=0.25), iterated via
       majorized weighted orthogonal Procrustes;
  (V2_row) Maximum-likelihood GPA (Theobald & Wuttke 2006), separately with per-row weights u_i = 1 / v_i
       of residuals around consensus, regularized toward equal weights (tau=0.25), exact closed-form
       row-weighted SVD Procrustes + row-weighted centering;
  (V3) Shared Response Model (Chen et al. 2015, direct exact EM implementation on train-fitted top-512
       PCA per remaining family): k chosen strictly on an inner 80/20 contiguous split of training rows
       by exact marginal held-out Gaussian log-likelihood among {64, 128, 256, 384}, then refitted on
       100% of train rows at chosen k; reports chosen k and all 4 held-out log-likelihoods;
  (V4) PINDIS ladder (Lingoes & Borg 1978) reported on train and eval for all 31 cells:
       L0 (centroid + global scale), L1a (dimension weighting, fixed GPA rotations), L1b (dimension
       weighting + re-optimized outer rotations), and L2 (idiosyncratic rotation V_m + diagonal
       weighting W_m + outer rotation R_m).

Locked Readings (Referee's; Benjamin can strike; pre-committed BEFORE running):
  - "V_x improves on GPA" if V_x beats V0 on ridge-readout R2_frob by > 0.01 with 95% CI excluding 0
    for >= 16/31 left-out cells AND its CKA with the left-out family is not lower than V0's by > 0.01.
  - "GPA is enough" if no variant meets that.
  - Report V3's chosen k as the data's estimate of the shared dimension (beside fixed k = 256).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[4]
FLUENT_DIR = REPO_ROOT / "bench" / "archetypes" / "fluent"
for _p in (str(SCRIPT_DIR), str(FLUENT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import plato_data as pd_mod  # noqa: E402
import run_pca_robustness_and_gcca_spectrum_cpu as pr  # noqa: E402
import run_exploratory_item169_sec41_frame_and_stretch_cpu as i169  # noqa: E402

K_DIM = 256
SRM_V_IN = 512
SRM_K_GRID = (64, 128, 256, 384)
SRM_MAX_ITERS = 25
SRM_TOL = 1e-5
ANISO_MAX_ITERS = 25
MLGPA_MAX_ITERS = 20
MLGPA_TAU = 0.25
V1_SHARED_TAU = 0.20
TOL_CONV = 1e-5
N_BOOT = i169.N_BOOT

VARIANT_KEYS = ("V1_aniso_gpa", "V1_shared_aniso_gpa", "V2_ml_gpa_per_dir", "V2_ml_gpa_per_row", "V3_srm")


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _polar_orthogonal(M: np.ndarray) -> np.ndarray:
    """Nearest orthogonal matrix to M (maximizes tr(R^T M) over R^T R = I)."""
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    return U @ Vt


def _rms_norm_pair(G_tr: np.ndarray, G_ev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = G_tr.mean(axis=0, keepdims=True)
    G_tr_c = G_tr - mu
    G_ev_c = G_ev - mu
    rms = max(1e-12, float(np.sqrt(np.mean(G_tr_c ** 2))))
    return G_tr_c / rms, G_ev_c / rms


def _orient_principal_axes(G_tr: np.ndarray, G_ev: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Rotate G_tr orthogonally into its own principal axes (unique canonical basis for diagonal scaling)."""
    mu = G_tr.mean(axis=0, keepdims=True)
    Gc = G_tr - mu
    vals, vecs = np.linalg.eigh(Gc.T @ Gc)
    order = np.argsort(vals)[::-1]
    V = vecs[:, order]
    # Deterministic sign convention: largest-magnitude element of each column positive
    for j in range(V.shape[1]):
        idx = int(np.argmax(np.abs(V[:, j])))
        if V[idx, j] < 0.0:
            V[:, j] = -V[:, j]
    G_tr_rot = Gc @ V
    G_ev_rot = (G_ev - mu) @ V if G_ev is not None else None
    return G_tr_rot, G_ev_rot, V


def _majorized_weighted_procrustes(
    X: np.ndarray,
    XtX: np.ndarray,
    lam_max_XtX: float,
    G: np.ndarray,
    w: np.ndarray,
    R_init: np.ndarray,
    s: float = 1.0,
    n_inner: int = 5,
) -> np.ndarray:
    """Monotonically minimize f(R) = ||(s X R - G) diag(sqrt(w))||_F^2 over R^T R = I
    via Kiers (1990) / Kiers & Ten Berge (1992) quadratic majorization."""
    R = R_init.copy()
    w_vec = np.asarray(w, dtype=np.float64)
    w_max = max(1e-12, float(np.max(w_vec)))
    s2 = float(s * s)
    L = max(1e-12, s2 * lam_max_XtX * w_max)
    XtG_w = (float(s) * (X.T @ G)) * w_vec[None, :]
    for _ in range(n_inner):
        grad_quad = (s2 * (XtX @ R)) * w_vec[None, :]
        Z = L * R - grad_quad + XtG_w
        R = _polar_orthogonal(Z)
    return R


# ---------------------------------------------------------------------------
# (V0) Exact Paper 10-round GPA (reference; must match Item 169 bit-for-bit)
# ---------------------------------------------------------------------------
def build_v0_gpa(Y_tr_list: list[np.ndarray], Y_ev_list: list[np.ndarray], n_iters: int = 10) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    C_tr, C_ev, _, _, rots = pd_mod.generalized_procrustes_consensus(Y_tr_list, Y_ev_list, n_iters=n_iters)
    # apply_procrustes_map applies (X - mu_a) @ R.T, so right-multiplying rotation is R.T
    Rs = [p[2].T.copy() for p in rots]
    scales = [float(p[3]) for p in rots]
    mus = [p[0].copy() for p in rots]
    return C_tr, C_ev, {"Rs": Rs, "scales": scales, "mus": mus}


# ---------------------------------------------------------------------------
# (V1) Anisotropic GPA (Bennani Dosse, Kiers & Ten Berge 2011)
#      Minimize sum_m ||X_m R_m - G D_m||_F^2 over R_m in O(d), D_m diag > 0, G
# ---------------------------------------------------------------------------
def build_v1_aniso_gpa(
    Y_tr_list: list[np.ndarray],
    Y_ev_list: list[np.ndarray],
    max_iters: int = ANISO_MAX_ITERS,
    tol: float = TOL_CONV,
    d_clip: tuple[float, float] = (0.1, 10.0),
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    M = len(Y_tr_list)
    N, d = Y_tr_list[0].shape
    # Center & match global RMS on train (exact V0 preprocessing)
    mus = [X.mean(axis=0, keepdims=True) for X in Y_tr_list]
    Xc_tr = [np.asarray(X, dtype=np.float64) - mu for X, mu in zip(Y_tr_list, mus)]
    Xc_ev = [np.asarray(X, dtype=np.float64) - mu for X, mu in zip(Y_ev_list, mus)]
    rms_in = [max(1e-12, float(np.sqrt(np.mean(X ** 2)))) for X in Xc_tr]
    X_tr = [X / r for X, r in zip(Xc_tr, rms_in)]
    X_ev = [X / r for X, r in zip(Xc_ev, rms_in)]

    # Initialize from V0 GPA oriented into its canonical principal axes
    C0_tr, _, v0_meta = build_v0_gpa(X_tr, X_ev, n_iters=10)
    G, _, V_pa = _orient_principal_axes(C0_tr)
    G, _ = _rms_norm_pair(G, G)
    Rs = [R @ V_pa for R in v0_meta["Rs"]]
    Ds = np.ones((M, d), dtype=np.float64)

    losses = []
    iters_run = 0
    for it in range(max_iters):
        iters_run = it + 1
        # 1. Exact global update for each family's orthogonal rotation R_m
        XR = []
        for m in range(M):
            M_m = X_tr[m].T @ (G * Ds[m][None, :])
            Rs[m] = _polar_orthogonal(M_m)
            XR.append(X_tr[m] @ Rs[m])

        # 2. Exact global update for each family's diagonal per-direction scaling D_m
        g_norm2 = np.sum(G * G, axis=0) + 1e-12
        for m in range(M):
            num = np.sum(XR[m] * G, axis=0)
            Ds[m] = np.clip(num / g_norm2, d_clip[0], d_clip[1])

        # 3. Exact global update for consensus G given (R_m, D_m)
        denom = np.sum(Ds * Ds, axis=0) + 1e-12
        G_new = np.zeros_like(G)
        for m in range(M):
            G_new += XR[m] * Ds[m][None, :]
        G_new /= denom[None, :]

        # Absorb column-wise RMS of D_m into G so mean_m(d_{m,j}^2) == 1 (exact gauge fix; preserves G D_m!)
        col_scale = np.sqrt(np.mean(Ds * Ds, axis=0))
        col_scale = np.maximum(col_scale, 1e-12)
        G_new *= col_scale[None, :]
        Ds /= col_scale[None, :]

        # Overall RMS normalization of G (absorbed into Ds cleanly before computing loss, or fix unit-RMS G)
        g_rms = max(1e-12, float(np.sqrt(np.mean(G_new ** 2))))
        G = G_new / g_rms
        Ds = Ds * g_rms

        loss = float(sum(np.sum((XR[m] - G * Ds[m][None, :]) ** 2) for m in range(M)) / (M * N * d))
        losses.append(loss)
        if it > 0 and abs(losses[-2] - losses[-1]) / max(1e-12, losses[-2]) < tol:
            break

    # Apply exact training-fitted formula to eval rows (ZERO eval leakage!)
    denom_final = np.sum(Ds * Ds, axis=0) + 1e-12
    G_tr_raw = sum((X_tr[m] @ Rs[m]) * Ds[m][None, :] for m in range(M)) / denom_final[None, :]
    G_ev_raw = sum((X_ev[m] @ Rs[m]) * Ds[m][None, :] for m in range(M)) / denom_final[None, :]
    G_tr_out, G_ev_out = _rms_norm_pair(G_tr_raw, G_ev_raw)
    meta = {
        "iters": iters_run,
        "loss_start": round(losses[0], 6),
        "loss_end": round(losses[-1], 6),
        "d_min": round(float(Ds.min()), 4),
        "d_median": round(float(np.median(Ds)), 4),
        "d_max": round(float(Ds.max()), 4),
        "d_cv_across_families_mean": round(float(np.mean(np.std(Ds, axis=0) / np.maximum(1e-12, np.mean(Ds, axis=0)))), 4),
    }
    return G_tr_out, G_ev_out, meta


# ---------------------------------------------------------------------------
# (V1_shared) Shared Anisotropic GPA: ONE per-direction scaling D shared by all families
#             Minimize sum_m ||(X_m R_m - G) D||_F^2 s.t. det(D)=1 (regularized toward I),
#             returning consensus G_out = mean_m(X_m R_m) D.
# ---------------------------------------------------------------------------
def build_v1_shared_aniso_gpa(
    Y_tr_list: list[np.ndarray],
    Y_ev_list: list[np.ndarray],
    max_iters: int = MLGPA_MAX_ITERS,
    tol: float = TOL_CONV,
    tau: float = V1_SHARED_TAU,
    d_clip: tuple[float, float] = (0.25, 4.0),
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    M = len(Y_tr_list)
    N, d = Y_tr_list[0].shape
    mus = [X.mean(axis=0, keepdims=True) for X in Y_tr_list]
    Xc_tr = [np.asarray(X, dtype=np.float64) - mu for X, mu in zip(Y_tr_list, mus)]
    Xc_ev = [np.asarray(X, dtype=np.float64) - mu for X, mu in zip(Y_ev_list, mus)]
    rms_in = [max(1e-12, float(np.sqrt(np.mean(X ** 2)))) for X in Xc_tr]
    X_tr = [X / r for X, r in zip(Xc_tr, rms_in)]
    X_ev = [X / r for X, r in zip(Xc_ev, rms_in)]

    XtX_list = [X.T @ X for X in X_tr]
    lmax_list = [float(np.linalg.eigvalsh(A)[-1]) for A in XtX_list]

    C0_tr, _, v0_meta = build_v0_gpa(X_tr, X_ev, n_iters=10)
    G_base, _, V_pa = _orient_principal_axes(C0_tr)
    G_base, _ = _rms_norm_pair(G_base, G_base)
    Rs = [R @ V_pa for R in v0_meta["Rs"]]
    scales = list(v0_meta["scales"])
    D_vec = np.ones(d, dtype=np.float64)

    losses = []
    iters_run = 0
    for it in range(max_iters):
        iters_run = it + 1
        # Residual variance per direction in unweighted consensus coordinates
        XR = [scales[m] * (X_tr[m] @ Rs[m]) for m in range(M)]
        G_unw = sum(XR) / float(M)
        v_dir = sum(np.mean((XR[m] - G_unw) ** 2, axis=0) for m in range(M)) / float(M)
        v_bar = max(1e-12, float(np.mean(v_dir)))
        v_reg = (1.0 - tau) * v_dir + tau * v_bar
        # Optimal det(D)=1 scaling minimizing sum_j d_j^2 v_reg_j => d_j \propto v_reg_j^{-1/2}
        d_raw = 1.0 / np.sqrt(np.maximum(v_reg, 1e-12))
        d_gm = float(np.exp(np.mean(np.log(d_raw))))
        D_vec = np.clip(d_raw / max(1e-12, d_gm), d_clip[0], d_clip[1])
        D_vec /= float(np.exp(np.mean(np.log(D_vec))))

        w_vec = D_vec * D_vec
        for m in range(M):
            Rs[m] = _majorized_weighted_procrustes(
                X_tr[m], XtX_list[m], lmax_list[m], G_unw, w_vec, Rs[m], s=scales[m], n_inner=4
            )
            XmR = X_tr[m] @ Rs[m]
            num = float(np.sum((XmR * G_unw) * w_vec[None, :]))
            den = max(1e-12, float(np.sum((XmR * XmR) * w_vec[None, :])))
            scales[m] = max(1e-3, num / den)
        # Keep mean(s^2) = 1
        s_rms = max(1e-12, float(np.sqrt(np.mean([s * s for s in scales]))))
        scales = [s / s_rms for s in scales]

        XR = [scales[m] * (X_tr[m] @ Rs[m]) for m in range(M)]
        G_unw = sum(XR) / float(M)
        loss = float(sum(np.mean(((XR[m] - G_unw) * D_vec[None, :]) ** 2) for m in range(M)) / float(M))
        losses.append(loss)
        if it > 0 and abs(losses[-2] - losses[-1]) / max(1e-12, losses[-2]) < tol:
            break

    # Shared stretched consensus coordinates: mean_m(s_m X_m R_m) D
    G_tr_raw = (sum(scales[m] * (X_tr[m] @ Rs[m]) for m in range(M)) / float(M)) * D_vec[None, :]
    G_ev_raw = (sum(scales[m] * (X_ev[m] @ Rs[m]) for m in range(M)) / float(M)) * D_vec[None, :]
    G_tr_out, G_ev_out = _rms_norm_pair(G_tr_raw, G_ev_raw)
    meta = {
        "iters": iters_run,
        "tau": tau,
        "loss_start": round(losses[0], 6),
        "loss_end": round(losses[-1], 6),
        "d_min": round(float(D_vec.min()), 4),
        "d_max": round(float(D_vec.max()), 4),
        "d_ratio_max_min": round(float(D_vec.max() / max(1e-12, D_vec.min())), 4),
    }
    return G_tr_out, G_ev_out, meta


# ---------------------------------------------------------------------------
# (V2_dir) Maximum-Likelihood GPA (Theobald & Wuttke 2006) — Per-Direction Weights
#          Aligns rotations R_m & scales s_m under inverse-residual-variance precision W,
#          returns unweighted-coordinate ML consensus G = mean_m(s_m X_m R_m).
# ---------------------------------------------------------------------------
def build_v2_ml_gpa_per_dir(
    Y_tr_list: list[np.ndarray],
    Y_ev_list: list[np.ndarray],
    max_iters: int = MLGPA_MAX_ITERS,
    tol: float = TOL_CONV,
    tau: float = MLGPA_TAU,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    M = len(Y_tr_list)
    N, d = Y_tr_list[0].shape
    mus = [X.mean(axis=0, keepdims=True) for X in Y_tr_list]
    Xc_tr = [np.asarray(X, dtype=np.float64) - mu for X, mu in zip(Y_tr_list, mus)]
    Xc_ev = [np.asarray(X, dtype=np.float64) - mu for X, mu in zip(Y_ev_list, mus)]
    rms_in = [max(1e-12, float(np.sqrt(np.mean(X ** 2)))) for X in Xc_tr]
    X_tr = [X / r for X, r in zip(Xc_tr, rms_in)]
    X_ev = [X / r for X, r in zip(Xc_ev, rms_in)]

    XtX_list = [X.T @ X for X in X_tr]
    lmax_list = [float(np.linalg.eigvalsh(A)[-1]) for A in XtX_list]

    C0_tr, _, v0_meta = build_v0_gpa(X_tr, X_ev, n_iters=10)
    G, _, V_pa = _orient_principal_axes(C0_tr)
    G, _ = _rms_norm_pair(G, G)
    Rs = [R @ V_pa for R in v0_meta["Rs"]]
    scales = list(v0_meta["scales"])
    w_vec = np.ones(d, dtype=np.float64)

    nlls = []
    iters_run = 0
    for it in range(max_iters):
        iters_run = it + 1
        XR = [scales[m] * (X_tr[m] @ Rs[m]) for m in range(M)]
        G = sum(XR) / float(M)
        v_dir = sum(np.mean((XR[m] - G) ** 2, axis=0) for m in range(M)) / float(M)
        v_bar = max(1e-12, float(np.mean(v_dir)))
        v_reg = (1.0 - tau) * v_dir + tau * v_bar
        w_raw = 1.0 / np.maximum(v_reg, 1e-12)
        w_vec = w_raw / max(1e-12, float(np.mean(w_raw)))

        for m in range(M):
            Rs[m] = _majorized_weighted_procrustes(
                X_tr[m], XtX_list[m], lmax_list[m], G, w_vec, Rs[m], s=scales[m], n_inner=4
            )
            XmR = X_tr[m] @ Rs[m]
            num = float(np.sum((XmR * G) * w_vec[None, :]))
            den = max(1e-12, float(np.sum((XmR * XmR) * w_vec[None, :])))
            scales[m] = max(1e-3, num / den)
        s_rms = max(1e-12, float(np.sqrt(np.mean([s * s for s in scales]))))
        scales = [s / s_rms for s in scales]

        XR = [scales[m] * (X_tr[m] @ Rs[m]) for m in range(M)]
        G = sum(XR) / float(M)
        # Gaussian NLL surrogate (per entry): 0.5 * mean_j (log v_reg_j + v_dir_j / v_reg_j)
        v_cur = sum(np.mean((XR[m] - G) ** 2, axis=0) for m in range(M)) / float(M)
        nll = 0.5 * float(np.mean(np.log(np.maximum(v_reg, 1e-12)) + v_cur / np.maximum(v_reg, 1e-12)))
        nlls.append(nll)
        if it > 0 and abs(nlls[-2] - nlls[-1]) / max(1e-12, abs(nlls[-2])) < tol:
            break

    G_tr_raw = sum(scales[m] * (X_tr[m] @ Rs[m]) for m in range(M)) / float(M)
    G_ev_raw = sum(scales[m] * (X_ev[m] @ Rs[m]) for m in range(M)) / float(M)
    G_tr_out, G_ev_out = _rms_norm_pair(G_tr_raw, G_ev_raw)
    meta = {
        "iters": iters_run,
        "tau": tau,
        "nll_start": round(nlls[0], 6),
        "nll_end": round(nlls[-1], 6),
        "w_min": round(float(w_vec.min()), 4),
        "w_max": round(float(w_vec.max()), 4),
        "w_ratio_max_min": round(float(w_vec.max() / max(1e-12, w_vec.min())), 4),
    }
    return G_tr_out, G_ev_out, meta


# ---------------------------------------------------------------------------
# (V2_row) Maximum-Likelihood GPA (Theobald & Wuttke 2006) — Per-Row Weights
#          Exact closed-form row-weighted centering, SVD rotation, and global scale!
# ---------------------------------------------------------------------------
def build_v2_ml_gpa_per_row(
    Y_tr_list: list[np.ndarray],
    Y_ev_list: list[np.ndarray],
    max_iters: int = MLGPA_MAX_ITERS,
    tol: float = TOL_CONV,
    tau: float = MLGPA_TAU,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    M = len(Y_tr_list)
    N, d = Y_tr_list[0].shape
    # Initial equal-weight standardization on train
    X0_tr = [np.asarray(X, dtype=np.float64) for X in Y_tr_list]
    X0_ev = [np.asarray(X, dtype=np.float64) for X in Y_ev_list]
    rms0 = [max(1e-12, float(np.sqrt(np.mean((X - X.mean(axis=0, keepdims=True)) ** 2)))) for X in X0_tr]
    X_tr = [X / r for X, r in zip(X0_tr, rms0)]
    X_ev = [X / r for X, r in zip(X0_ev, rms0)]

    C0_tr, _, v0_meta = build_v0_gpa(X_tr, X_ev, n_iters=10)
    Rs = list(v0_meta["Rs"])
    scales = list(v0_meta["scales"])
    mus = [X.mean(axis=0, keepdims=True) for X in X_tr]
    u_vec = np.ones(N, dtype=np.float64)

    nlls = []
    iters_run = 0
    for it in range(max_iters):
        iters_run = it + 1
        XR = [scales[m] * ((X_tr[m] - mus[m]) @ Rs[m]) for m in range(M)]
        G = sum(XR) / float(M)
        v_row = sum(np.mean((XR[m] - G) ** 2, axis=1) for m in range(M)) / float(M)
        v_bar = max(1e-12, float(np.mean(v_row)))
        v_reg = (1.0 - tau) * v_row + tau * v_bar
        u_raw = 1.0 / np.maximum(v_reg, 1e-12)
        u_vec = u_raw / max(1e-12, float(np.mean(u_raw)))  # mean == 1
        u_norm = u_vec / float(np.sum(u_vec))

        # Exact row-weighted centering, rotation, and global scale
        G_mu = (u_norm[:, None] * G).sum(axis=0, keepdims=True)
        G_c = G - G_mu
        for m in range(M):
            mus[m] = (u_norm[:, None] * X_tr[m]).sum(axis=0, keepdims=True)
            Xc_m = X_tr[m] - mus[m]
            M_m = (Xc_m * u_vec[:, None]).T @ G_c
            Rs[m] = _polar_orthogonal(M_m)
            XmR = Xc_m @ Rs[m]
            num = float(np.sum((XmR * G_c) * u_vec[:, None]))
            den = max(1e-12, float(np.sum((XmR * XmR) * u_vec[:, None])))
            scales[m] = max(1e-3, num / den)
        s_rms = max(1e-12, float(np.sqrt(np.mean([s * s for s in scales]))))
        scales = [s / s_rms for s in scales]

        XR = [scales[m] * ((X_tr[m] - mus[m]) @ Rs[m]) for m in range(M)]
        G = sum(XR) / float(M)
        v_cur = sum(np.mean((XR[m] - G) ** 2, axis=1) for m in range(M)) / float(M)
        nll = 0.5 * float(np.mean(np.log(np.maximum(v_reg, 1e-12)) + v_cur / np.maximum(v_reg, 1e-12)))
        nlls.append(nll)
        if it > 0 and abs(nlls[-2] - nlls[-1]) / max(1e-12, abs(nlls[-2])) < tol:
            break

    G_tr_raw = sum(scales[m] * ((X_tr[m] - mus[m]) @ Rs[m]) for m in range(M)) / float(M)
    G_ev_raw = sum(scales[m] * ((X_ev[m] - mus[m]) @ Rs[m]) for m in range(M)) / float(M)
    G_tr_out, G_ev_out = _rms_norm_pair(G_tr_raw, G_ev_raw)
    meta = {
        "iters": iters_run,
        "tau": tau,
        "nll_start": round(nlls[0], 6),
        "nll_end": round(nlls[-1], 6),
        "u_min": round(float(u_vec.min()), 4),
        "u_p10": round(float(np.percentile(u_vec, 10)), 4),
        "u_p90": round(float(np.percentile(u_vec, 90)), 4),
        "u_max": round(float(u_vec.max()), 4),
    }
    return G_tr_out, G_ev_out, meta


# ---------------------------------------------------------------------------
# (V3) Shared Response Model (Chen et al. 2015, NeurIPS) — Exact EM + Woodbury Marginal LL
# ---------------------------------------------------------------------------
def _srm_marginal_loglik(
    Xc_list: list[np.ndarray],
    Ws: list[np.ndarray],
    Sigma_s: np.ndarray,
    rho2s: np.ndarray,
) -> float:
    """Exact per-row marginal Gaussian log-likelihood log p({X_m} | W, Sigma_s, rho^2)
    via Matrix Determinant Lemma + Woodbury Identity (O(k^3 + M N v k))."""
    M = len(Xc_list)
    N = Xc_list[0].shape[0]
    k = Sigma_s.shape[0]
    V_tot = sum(X.shape[1] for X in Xc_list)

    # Regularized SPD Sigma_s eigendecomposition for stable log|Sigma_s| and inverse
    s_evals, s_evecs = np.linalg.eigh(0.5 * (Sigma_s + Sigma_s.T))
    s_evals = np.maximum(s_evals, 1e-8)
    alpha = float(np.sum(1.0 / rho2s))

    # Since Lambda = Sigma_s^{-1} + alpha I_k commutes with Sigma_s:
    # log|Sigma_s| + log|Lambda| = sum_j log(1 + alpha * s_evals_j)  (SUPER STABLE!)
    logdet_R = float(sum(Xc_list[m].shape[1] * np.log(rho2s[m]) for m in range(M)))
    logdet_S_L = float(np.sum(np.log1p(alpha * s_evals)))
    logdet_Sigma_x = logdet_R + logdet_S_L

    # Posterior covariance P = (Sigma_s^{-1} + alpha I)^{-1} = U diag(s / (1 + alpha s)) U^T
    p_evals = s_evals / (1.0 + alpha * s_evals)

    # B = sum_m (1/rho_m^2) X_m W_m  (N x k)
    B = np.zeros((N, k), dtype=np.float64)
    quad_R = 0.0
    for m in range(M):
        inv_r = 1.0 / float(rho2s[m])
        quad_R += inv_r * float(np.sum(Xc_list[m] ** 2))
        B += inv_r * (Xc_list[m] @ Ws[m])

    # tr(B P B^T) = sum_{n,j} (B U)_{n,j}^2 * p_evals_j
    BU = B @ s_evecs
    quad_lowrank = float(np.sum((BU * BU) * p_evals[None, :]))
    quad_mean = (quad_R - quad_lowrank) / float(N)

    ll_per_row = -0.5 * (V_tot * np.log(2.0 * np.pi) + logdet_Sigma_x + quad_mean)
    return float(ll_per_row)


def fit_srm_em(
    X_tr_list: list[np.ndarray],
    k: int,
    max_iters: int = SRM_MAX_ITERS,
    tol: float = SRM_TOL,
    seed: int = 170300,
) -> dict[str, Any]:
    """Direct exact EM implementation of Chen et al. (2015) Probabilistic SRM:
       s_n ~ N(0, Sigma_s),  x_{m,n} | s_n ~ N(W_m s_n, rho_m^2 I),  W_m^T W_m = I_k."""
    M = len(X_tr_list)
    N = X_tr_list[0].shape[0]
    mus = [X.mean(axis=0, keepdims=True) for X in X_tr_list]
    Xc = [np.asarray(X, dtype=np.float64) - mu for X, mu in zip(X_tr_list, mus)]
    norm2s = [float(np.sum(X ** 2)) for X in Xc]

    # Deterministic spectral initialization: first family's top-k columns (identity prefix in PCA space!)
    # followed by 1 Procrustes pass across remaining families -> fast, deterministic, reproducible!
    Ws = []
    S0 = Xc[0][:, :k].copy()
    for m in range(M):
        v_m = Xc[m].shape[1]
        assert v_m >= k, f"SRM requires v_m >= k, got v_m={v_m}, k={k}"
        if m == 0:
            W0 = np.zeros((v_m, k), dtype=np.float64)
            W0[np.arange(k), np.arange(k)] = 1.0
            Ws.append(W0)
        else:
            Ws.append(_polar_orthogonal(Xc[m].T @ S0))

    # Initialize S_hat, Sigma_s, rho2s
    S_hat = sum(Xc[m] @ Ws[m] for m in range(M)) / float(M)
    Sigma_s = (S_hat.T @ S_hat) / float(N) + 1e-4 * np.eye(k)
    rho2s = np.array(
        [
            max(1e-4, (norm2s[m] - 2.0 * float(np.sum((Xc[m] @ Ws[m]) * S_hat)) + float(np.sum(S_hat ** 2))) / float(N * Xc[m].shape[1]))
            for m in range(M)
        ],
        dtype=np.float64,
    )

    train_lls = []
    iters_run = 0
    for it in range(max_iters):
        iters_run = it + 1
        # Exact E-step via eigendecomposition of Sigma_s (same diagonalization as marginal LL!)
        s_evals, s_evecs = np.linalg.eigh(0.5 * (Sigma_s + Sigma_s.T))
        s_evals = np.maximum(s_evals, 1e-8)
        alpha = float(np.sum(1.0 / rho2s))
        p_evals = s_evals / (1.0 + alpha * s_evals)
        P = (s_evecs * p_evals[None, :]) @ s_evecs.T

        B = np.zeros((N, k), dtype=np.float64)
        for m in range(M):
            B += (1.0 / float(rho2s[m])) * (Xc[m] @ Ws[m])
        S_hat = B @ P  # (N, k)
        ESSt = float(N) * P + (S_hat.T @ S_hat)  # (k, k)
        tr_ESSt = float(np.trace(ESSt))

        # Exact M-step
        Sigma_s = (ESSt / float(N)) + 1e-6 * np.eye(k)
        for m in range(M):
            A_m = Xc[m].T @ S_hat  # (v_m, k)
            U_m, sv_m, Vt_m = np.linalg.svd(A_m, full_matrices=False)
            Ws[m] = U_m @ Vt_m
            # Exact tr(W_m^T X_m^T S_hat) = sum(singular values of A_m)!
            tr_cross = float(np.sum(sv_m))
            r2 = (norm2s[m] - 2.0 * tr_cross + tr_ESSt) / float(N * Xc[m].shape[1])
            rho2s[m] = max(1e-6, r2)

        ll = _srm_marginal_loglik(Xc, Ws, Sigma_s, rho2s)
        train_lls.append(ll)
        if it > 0 and abs(train_lls[-1] - train_lls[-2]) / max(1e-12, abs(train_lls[-2])) < tol:
            break

    return {
        "k": k,
        "mus": mus,
        "Ws": Ws,
        "Sigma_s": Sigma_s,
        "rho2s": rho2s,
        "iters": iters_run,
        "train_ll_start": train_lls[0],
        "train_ll_end": train_lls[-1],
    }


def transform_srm_posterior(X_list: list[np.ndarray], srm: dict[str, Any]) -> np.ndarray:
    """Compute exact posterior mean E[S | {X_m}, Theta] on any split using fixed training parameters."""
    M = len(X_list)
    N = X_list[0].shape[0]
    k = int(srm["k"])
    Sigma_s = srm["Sigma_s"]
    rho2s = srm["rho2s"]
    s_evals, s_evecs = np.linalg.eigh(0.5 * (Sigma_s + Sigma_s.T))
    s_evals = np.maximum(s_evals, 1e-8)
    alpha = float(np.sum(1.0 / rho2s))
    p_evals = s_evals / (1.0 + alpha * s_evals)
    P = (s_evecs * p_evals[None, :]) @ s_evecs.T

    B = np.zeros((N, k), dtype=np.float64)
    for m in range(M):
        Xc_m = np.asarray(X_list[m], dtype=np.float64) - srm["mus"][m]
        B += (1.0 / float(rho2s[m])) * (Xc_m @ srm["Ws"][m])
    return B @ P


def build_v3_srm(
    Y512_tr_list: list[np.ndarray],
    Y512_ev_list: list[np.ndarray],
    k_grid: tuple[int, ...] = SRM_K_GRID,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Select k in {64, 128, 256, 384} strictly by exact held-out marginal Gaussian log-likelihood
    on a contiguous 80/20 inner split of training rows (ZERO eval leakage), then refit on 100% train."""
    M = len(Y512_tr_list)
    N_tr = Y512_tr_list[0].shape[0]
    # Normalize each family by train RMS so isotropic noise variances rho_m^2 are well-scaled
    mus0 = [X.mean(axis=0, keepdims=True) for X in Y512_tr_list]
    rms0 = [max(1e-12, float(np.sqrt(np.mean((X - mu) ** 2)))) for X, mu in zip(Y512_tr_list, mus0)]
    X_tr = [(np.asarray(X, dtype=np.float64) - mu) / r for X, mu, r in zip(Y512_tr_list, mus0, rms0)]
    X_ev = [(np.asarray(X, dtype=np.float64) - mu) / r for X, mu, r in zip(Y512_ev_list, mus0, rms0)]

    # Contiguous 80/20 inner train/val split preserves passage locality with zero eval leakage
    n_in = int(round(0.80 * N_tr))
    Xin_tr = [X[:n_in] for X in X_tr]
    Xin_va = [X[n_in:] for X in X_tr]

    val_ll_by_k: dict[str, float] = {}
    best_k, best_ll = int(k_grid[0]), -1e30
    for k in k_grid:
        srm_in = fit_srm_em(Xin_tr, k=k)
        Xc_va = [Xin_va[m] - srm_in["mus"][m] for m in range(M)]
        vll = _srm_marginal_loglik(Xc_va, srm_in["Ws"], srm_in["Sigma_s"], srm_in["rho2s"])
        val_ll_by_k[str(k)] = round(float(vll), 4)
        if vll > best_ll:
            best_ll, best_k = vll, int(k)

    # Refit SRM at best_k on 100% of training rows
    srm_full = fit_srm_em(X_tr, k=best_k)
    S_tr_raw = transform_srm_posterior(X_tr, srm_full)
    S_ev_raw = transform_srm_posterior(X_ev, srm_full)
    S_tr_out, S_ev_out = _rms_norm_pair(S_tr_raw, S_ev_raw)
    meta = {
        "v_in": int(X_tr[0].shape[1]),
        "chosen_k": int(best_k),
        "inner_val_loglik_per_row_by_k": val_ll_by_k,
        "full_refit_iters": int(srm_full["iters"]),
        "full_refit_rho2_min_max": [round(float(srm_full["rho2s"].min()), 5), round(float(srm_full["rho2s"].max()), 5)],
    }
    return S_tr_out, S_ev_out, meta


# ---------------------------------------------------------------------------
# (V4) PINDIS Ladder Report (Lingoes & Borg 1978)
#      Strictly nested hierarchy fitted on remaining families' train rows, reported on train & eval:
#        L0:  Centroid + orthogonal rotation + global scale (GPA similarity)
#        L1a: Dimension weighting W_m in centroid's principal axes (fixed GPA rotations R_m)
#        L1b: Dimension weighting W_m + re-optimized outer rotations R_m (fixed centroid Z)
#        L2:  Idiosyncratic centroid rotation V_m + diagonal weighting W_m + outer rotation R_m
#             (exact global closed form via SVD of A_m = (Z^T Z)^{-1} Z^T X_m)
# ---------------------------------------------------------------------------
def compute_v4_pindis_ladder(Y_tr_list: list[np.ndarray], Y_ev_list: list[np.ndarray]) -> dict[str, Any]:
    M = len(Y_tr_list)
    # Center and normalize each remaining family to unit train RMS
    mus = [X.mean(axis=0, keepdims=True) for X in Y_tr_list]
    Xc_tr = [np.asarray(X, dtype=np.float64) - mu for X, mu in zip(Y_tr_list, mus)]
    Xc_ev = [np.asarray(X, dtype=np.float64) - mu for X, mu in zip(Y_ev_list, mus)]
    rms = [max(1e-12, float(np.sqrt(np.mean(X ** 2)))) for X in Xc_tr]
    X_tr = [X / r for X, r in zip(Xc_tr, rms)]
    X_ev = [X / r for X, r in zip(Xc_ev, rms)]

    # L0: 10-round GPA centroid Z oriented into its principal axes
    Z0_tr, Z0_ev, v0_meta = build_v0_gpa(X_tr, X_ev, n_iters=10)
    Z_tr, Z_ev, V_pa = _orient_principal_axes(Z0_tr, Z0_ev)
    assert Z_ev is not None
    Rs0 = [R @ V_pa for R in v0_meta["Rs"]]

    sst_tr = float(sum(np.sum(X ** 2) for X in X_tr))
    sst_ev = float(sum(np.sum((X - X.mean(axis=0, keepdims=True)) ** 2) for X in X_ev))
    z_norm2_tot = max(1e-12, float(np.sum(Z_tr ** 2)))
    z_col_norm2 = np.sum(Z_tr * Z_tr, axis=0) + 1e-12

    # L0 exact global scalar s_m minimizing ||X_m - s_m Z R_m^T||_F^2
    sse_l0_tr, sse_l0_ev = 0.0, 0.0
    for m in range(M):
        XmR = X_tr[m] @ Rs0[m]
        s_m = float(np.sum(XmR * Z_tr)) / z_norm2_tot
        sse_l0_tr += float(np.sum((X_tr[m] - (s_m * Z_tr) @ Rs0[m].T) ** 2))
        sse_l0_ev += float(np.sum((X_ev[m] - (s_m * Z_ev) @ Rs0[m].T) ** 2))

    # L1a: Dimension weighting W_m on fixed centroid Z with fixed GPA rotations Rs0
    sse_l1a_tr, sse_l1a_ev = 0.0, 0.0
    for m in range(M):
        XmR = X_tr[m] @ Rs0[m]
        w_m = np.sum(XmR * Z_tr, axis=0) / z_col_norm2
        sse_l1a_tr += float(np.sum((X_tr[m] - (Z_tr * w_m[None, :]) @ Rs0[m].T) ** 2))
        sse_l1a_ev += float(np.sum((X_ev[m] - (Z_ev * w_m[None, :]) @ Rs0[m].T) ** 2))

    # L1b: Dimension weighting W_m + re-optimized outer rotations R_m on fixed centroid Z (10 alternating steps)
    sse_l1b_tr, sse_l1b_ev = 0.0, 0.0
    for m in range(M):
        R_m = Rs0[m].copy()
        w_m = np.sum((X_tr[m] @ R_m) * Z_tr, axis=0) / z_col_norm2
        for _ in range(10):
            R_m = _polar_orthogonal(X_tr[m].T @ (Z_tr * w_m[None, :]))
            w_m = np.sum((X_tr[m] @ R_m) * Z_tr, axis=0) / z_col_norm2
        sse_l1b_tr += float(np.sum((X_tr[m] - (Z_tr * w_m[None, :]) @ R_m.T) ** 2))
        sse_l1b_ev += float(np.sum((X_ev[m] - (Z_ev * w_m[None, :]) @ R_m.T) ** 2))

    # L2: Idiosyncratic rotation V_m + diagonal weighting W_m + outer rotation R_m:
    #     Exact global optimum A_m = V_m W_m R_m^T = (Z^T Z + 1e-8 I)^{-1} Z^T X_m
    ZtZ = Z_tr.T @ Z_tr + 1e-8 * np.eye(Z_tr.shape[1])
    sse_l2_tr, sse_l2_ev = 0.0, 0.0
    for m in range(M):
        A_m = np.linalg.solve(ZtZ, Z_tr.T @ X_tr[m])
        # Verify exact SVD decomposition A_m = V_m diag(W_m) R_m^T
        V_m, sv_m, Rt_m = np.linalg.svd(A_m, full_matrices=False)
        A_rec = (V_m * sv_m[None, :]) @ Rt_m
        sse_l2_tr += float(np.sum((X_tr[m] - Z_tr @ A_rec) ** 2))
        sse_l2_ev += float(np.sum((X_ev[m] - Z_ev @ A_rec) ** 2))

    def _pack(s0: float, s1a: float, s1b: float, s2: float, sst: float) -> dict[str, float]:
        r0 = 1.0 - s0 / max(1e-12, sst)
        r1a = 1.0 - s1a / max(1e-12, sst)
        r1b = 1.0 - s1b / max(1e-12, sst)
        r2 = 1.0 - s2 / max(1e-12, sst)
        tot = r2 - r0
        return {
            "L0_centroid_r2": round(r0, 5),
            "L1a_dim_weight_fixedR_r2": round(r1a, 5),
            "L1b_dim_weight_reoptR_r2": round(r1b, 5),
            "L2_idiosync_rot_weight_r2": round(r2, 5),
            "gain_L0_to_L1a_dim_weight": round(r1a - r0, 5),
            "gain_L0_to_L1b_dim_weight_reoptR": round(r1b - r0, 5),
            "gain_L1b_to_L2_idiosync_rot": round(r2 - r1b, 5),
            "gain_L0_to_L2_total": round(tot, 5),
            "share_L0_to_L2_from_dim_weight_L1b": round((r1b - r0) / tot, 5) if abs(tot) > 1e-8 else 0.0,
        }

    return {
        "train": _pack(sse_l0_tr, sse_l1a_tr, sse_l1b_tr, sse_l2_tr, sst_tr),
        "eval": _pack(sse_l0_ev, sse_l1a_ev, sse_l1b_ev, sse_l2_ev, sst_ev),
    }


# ---------------------------------------------------------------------------
# Locked Readings Classifier (Referee Note 2026-12-03 07:40 PT)
# ---------------------------------------------------------------------------
def classify_item170_locked_readings(blocks: dict[str, Any]) -> dict[str, Any]:
    """Evaluate exact locked readings across all 31 left-out cells:
      - 'V_x improves on GPA' if V_x beats V0 on ridge R2_frob by > 0.01 with 95% CI excl. 0
        for >= 16/31 cells AND its CKA with left-out family is not lower than V0's by > 0.01.
      - 'GPA is enough' if no variant meets that.
      - Report V3's chosen k across all 31 cells as the data's estimate of shared dimension."""
    all_cells = []
    for bname, bdata in blocks.items():
        for tname, tdata in bdata["leave_one_family_out"].items():
            all_cells.append((bname, tname, tdata))
    n_cells = len(all_cells)
    assert n_cells == 31, f"Expected 31 leave-one-family-out cells, got {n_cells}"

    per_variant = {}
    winners = []
    for vk in VARIANT_KEYS:
        n_ridge_gt_001_sig = 0
        n_cka_not_lower_gt_001 = 0
        n_both_per_cell = 0
        ridge_diffs = []
        proc_diffs = []
        cka_diffs = []
        for bname, tname, td in all_cells:
            d_rdg = td["paired_boot_10k_vs_V0"][vk]["ridge"]
            d_prc = td["paired_boot_10k_vs_V0"][vk]["procrustes"]
            cka_v = float(td["frames"][vk]["ridge"]["raw_cka"])
            cka_0 = float(td["frames"]["V0_gpa_10round"]["ridge"]["raw_cka"])
            c_diff = cka_v - cka_0

            ridge_diffs.append(float(d_rdg["diff"]))
            proc_diffs.append(float(d_prc["diff"]))
            cka_diffs.append(c_diff)

            r_ok = (float(d_rdg["diff"]) > 0.01) and (float(d_rdg["ci95"][0]) > 0.0)
            c_ok = c_diff >= -0.01
            if r_ok:
                n_ridge_gt_001_sig += 1
            if c_ok:
                n_cka_not_lower_gt_001 += 1
            if r_ok and c_ok:
                n_both_per_cell += 1

        mean_cka_diff = float(np.mean(cka_diffs))
        # Strict reading: >= 16/31 cells beat V0 on ridge by > 0.01 (CI>0) AND CKA not lower by > 0.01
        meets_per_cell = (n_both_per_cell * 2 >= n_cells)
        meets_mean_cka = (n_ridge_gt_001_sig * 2 >= n_cells) and (mean_cka_diff >= -0.01)
        meets = bool(meets_per_cell and meets_mean_cka)
        if meets:
            winners.append(vk)
        per_variant[vk] = {
            "n_cells_total": n_cells,
            "n_cells_ridge_gt_0p01_ci_excl_0": int(n_ridge_gt_001_sig),
            "n_cells_cka_not_lower_by_gt_0p01": int(n_cka_not_lower_gt_001),
            "n_cells_meeting_both": int(n_both_per_cell),
            "ridge_diff_vs_V0_summary": {
                "mean": round(float(np.mean(ridge_diffs)), 5),
                "median": round(float(np.median(ridge_diffs)), 5),
                "min": round(float(np.min(ridge_diffs)), 5),
                "max": round(float(np.max(ridge_diffs)), 5),
            },
            "procrustes_diff_vs_V0_summary": {
                "mean": round(float(np.mean(proc_diffs)), 5),
                "median": round(float(np.median(proc_diffs)), 5),
                "min": round(float(np.min(proc_diffs)), 5),
                "max": round(float(np.max(proc_diffs)), 5),
            },
            "raw_cka_diff_vs_V0_summary": {
                "mean": round(mean_cka_diff, 5),
                "median": round(float(np.median(cka_diffs)), 5),
                "min": round(float(np.min(cka_diffs)), 5),
                "max": round(float(np.max(cka_diffs)), 5),
            },
            "reading": f"{vk} improves on GPA" if meets else "NOT_MET",
        }

    # Summarize V3 chosen k across all 31 cells and per block
    k_counts_all = {str(k): 0 for k in SRM_K_GRID}
    k_by_block = {}
    for bname, bdata in blocks.items():
        bc = {str(k): 0 for k in SRM_K_GRID}
        for tname, td in bdata["leave_one_family_out"].items():
            ck = str(td["variant_meta"]["V3_srm"]["chosen_k"])
            bc[ck] += 1
            k_counts_all[ck] += 1
        k_by_block[bname] = bc
    modal_k = int(max(SRM_K_GRID, key=lambda k: (k_counts_all[str(k)], -abs(k - 256))))

    # Summarize V4 PINDIS ladder across all 31 cells (train and eval)
    pindis_summary = {}
    for split in ("train", "eval"):
        keys = list(all_cells[0][2]["V4_pindis_ladder"][split].keys())
        pindis_summary[split] = {
            k: round(float(np.mean([td["V4_pindis_ladder"][split][k] for _, _, td in all_cells])), 5)
            for k in keys
        }

    overall = "GPA is enough" if not winners else ", ".join(f"{w} improves on GPA" for w in winners)
    return {
        "overall_locked_reading": overall,
        "variants_improving_on_gpa": winners,
        "per_variant_locked_checks": per_variant,
        "V3_srm_shared_dimension_estimate": {
            "paper_fixed_k": K_DIM,
            "candidate_k_grid": list(SRM_K_GRID),
            "modal_chosen_k_across_31_cells": modal_k,
            "chosen_k_counts_all_31_cells": k_counts_all,
            "chosen_k_counts_by_block": k_by_block,
        },
        "V4_pindis_ladder_mean_across_31_cells": pindis_summary,
    }


def _self_test() -> None:
    rng = np.random.default_rng(170001)
    N_tr, N_ev, d = 400, 150, 16
    Z_tr = rng.normal(size=(N_tr, d))
    Z_ev = rng.normal(size=(N_ev, d))
    Rs = [np.linalg.qr(rng.normal(size=(d, d)))[0] for _ in range(4)]

    # 1. V1 Anisotropic GPA recovers exact stretched + rotated copies
    scales_fam = [np.linspace(0.4 + 0.1 * m, 2.5 - 0.2 * m, d) for m in range(4)]
    X_tr_st = [(Z_tr * scales_fam[m]) @ Rs[m].T for m in range(4)]
    X_ev_st = [(Z_ev * scales_fam[m]) @ Rs[m].T for m in range(4)]
    v1_tr, v1_ev, v1_m = build_v1_aniso_gpa(X_tr_st, X_ev_st)
    r2_v1 = i169.r2_frob_score(Z_ev, i169._apply_linear_map(v1_ev, *i169._fit_primal_ridge(v1_tr, Z_tr, 1e-6)))
    assert r2_v1 > 0.999 and v1_m["loss_end"] <= v1_m["loss_start"] + 1e-9, f"V1 self-test failed: r2={r2_v1}, {v1_m}"

    # 2. V2_row recovers from extreme outlier rows where V0 degrades; V2_dir & V1_shared upweight clean directions
    X_tr_clean = [Z_tr @ Rs[m].T + 0.05 * rng.normal(size=(N_tr, d)) for m in range(4)]
    X_ev_clean = [Z_ev @ Rs[m].T + 0.05 * rng.normal(size=(N_ev, d)) for m in range(4)]
    _, v1s_ev_c, _ = build_v1_shared_aniso_gpa(X_tr_clean, X_ev_clean)
    _, v2d_ev_c, _ = build_v2_ml_gpa_per_dir(X_tr_clean, X_ev_clean)
    assert i169.linear_cka_float64(v1s_ev_c, Z_ev) > 0.99 and i169.linear_cka_float64(v2d_ev_c, Z_ev) > 0.99

    X_tr_out = [X.copy() for X in X_tr_clean]
    for m in range(4):
        X_tr_out[m][:20] += 8.0 * rng.normal(size=(20, d))
    _, v0_ev_out, _ = build_v0_gpa(X_tr_out, X_ev_clean)
    _, v2r_ev, v2r_m = build_v2_ml_gpa_per_row(X_tr_out, X_ev_clean)
    assert i169.linear_cka_float64(v2r_ev, Z_ev) > 0.99 and i169.linear_cka_float64(v0_ev_out, Z_ev) < 0.90 and v2r_m["u_min"] < 0.25

    sig_d = np.array([0.05] * (d // 2) + [1.5] * (d // 2))
    X_tr_nd = [(Z_tr + rng.normal(size=(N_tr, d)) * sig_d) @ Rs[m].T for m in range(4)]
    X_ev_nd = [(Z_ev + rng.normal(size=(N_ev, d)) * sig_d) @ Rs[m].T for m in range(4)]
    _, _, v1s_m = build_v1_shared_aniso_gpa(X_tr_nd, X_ev_nd)
    _, _, v2d_m = build_v2_ml_gpa_per_dir(X_tr_nd, X_ev_nd)
    assert v1s_m["d_ratio_max_min"] > 1.5 and v1s_m["loss_end"] <= v1s_m["loss_start"] + 1e-6
    assert v2d_m["w_ratio_max_min"] > 3.0 and v2d_m["nll_end"] <= v2d_m["nll_start"] + 1e-6

    # 3. V3 SRM: exact Woodbury marginal LL matches brute-force dense covariance to < 1e-10,
    #    EM training LL is monotonic, and held-out LL recovers true k_true = 8 among {4, 8, 14}!
    v_in, k_true = 20, 8
    S_true = rng.normal(size=(500, k_true)) * np.linspace(2.0, 0.7, k_true)
    Ws_true = [np.linalg.qr(rng.normal(size=(v_in, k_true)))[0] for _ in range(3)]
    X_srm = [S_true @ Ws_true[m].T + 0.25 * rng.normal(size=(500, v_in)) for m in range(3)]
    srm8 = fit_srm_em([X[:400] for X in X_srm], k=k_true, max_iters=15)
    assert srm8["train_ll_end"] >= srm8["train_ll_start"] - 1e-6

    # Brute-force dense V x V Gaussian log-likelihood verification on 30 rows
    X_chk = [X[400:430] - srm8["mus"][m] for m, X in enumerate(X_srm)]
    ll_wb = _srm_marginal_loglik(X_chk, srm8["Ws"], srm8["Sigma_s"], srm8["rho2s"])
    W_big = np.vstack(srm8["Ws"])
    R_big = np.diag(np.concatenate([np.full(v_in, srm8["rho2s"][m]) for m in range(3)]))
    Sig_big = W_big @ srm8["Sigma_s"] @ W_big.T + R_big
    X_cat = np.hstack(X_chk)
    sign, logdet_bf = np.linalg.slogdet(Sig_big)
    assert sign > 0
    quad_bf = float(np.mean(np.sum(X_cat * np.linalg.solve(Sig_big, X_cat.T).T, axis=1)))
    ll_bf = -0.5 * (W_big.shape[0] * np.log(2.0 * np.pi) + logdet_bf + quad_bf)
    assert abs(ll_wb - ll_bf) < 1e-10, f"Woodbury LL mismatch: {ll_wb} vs {ll_bf}"

    _, _, v3_m = build_v3_srm([X[:400] for X in X_srm], [X[400:] for X in X_srm], k_grid=(4, 8, 14))
    assert v3_m["chosen_k"] == k_true, f"SRM failed to pick true k={k_true}: {v3_m}"

    # 4. V4 PINDIS ladder strictly nested on train: L0 <= L1a <= L1b <= L2
    p4 = compute_v4_pindis_ladder(X_tr_st, X_ev_st)
    tr4 = p4["train"]
    assert tr4["L0_centroid_r2"] <= tr4["L1a_dim_weight_fixedR_r2"] + 1e-5
    assert tr4["L1a_dim_weight_fixedR_r2"] <= tr4["L1b_dim_weight_reoptR_r2"] + 1e-5
    assert tr4["L1b_dim_weight_reoptR_r2"] <= tr4["L2_idiosync_rot_weight_r2"] + 1e-5
    assert tr4["L2_idiosync_rot_weight_r2"] > 0.999

    print(
        f"[ITEM170_SELF_TEST] PASS | V1 stretched r2={r2_v1:.4f} | V2_row outlier CKA={i169.linear_cka_float64(v2r_ev, Z_ev):.4f} "
        f"(u_min={v2r_m['u_min']}) | SRM Woodbury==dense <1e-10 & picked true k={v3_m['chosen_k']} | "
        f"PINDIS nested L0={tr4['L0_centroid_r2']:.3f}<=L1b={tr4['L1b_dim_weight_reoptR_r2']:.3f}<=L2={tr4['L2_idiosync_rot_weight_r2']:.3f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Item 170: Advanced GPA variants (V0-V4) on Section 4.1 cached states (CPU only).")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument(
        "--item169-json",
        type=Path,
        default=SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_item169_sec41_frame_and_stretch_report.json",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_item170_sec41_advanced_gpa_report.json",
    )
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return

    t0 = time.time()
    ref169 = json.loads(args.item169_json.read_text(encoding="utf-8"))
    ref169_sha = _sha256_file(args.item169_json)

    print("[ITEM170] Loading cached Section 4.1 aligned raw states (CPU-only, zero training)...", flush=True)
    sec41 = pr.load_sec41_aligned_raw()
    ev_pt_groups, ev_pt_domains, ret_mask, folds, g_ids, n_groups = sec41["eval_meta"]
    mismatch_perm = i169._make_mismatched_group_row_perm(folds, g_ids, seed=169777)

    block_specs = (
        ("30_full", 30, list(pr.SEC41_ALL7)),
        ("30_neut", 30, list(pr.SEC41_ALL6)),
        ("50_neut", 50, list(pr.SEC41_ALL6)),
        ("70_neut", 70, list(pr.SEC41_ALL6)),
        ("85_neut", 85, list(pr.SEC41_ALL6)),
    )

    blocks_out: dict[str, Any] = {}
    max_v0_parity_diff = 0.0

    for bname, depth_pct, all_models in block_specs:
        tb = time.time()
        Xtr_raw, Xev_raw, meta_d = sec41[bname]
        print(
            f"\n[ITEM170] === BLOCK {bname} (depth={depth_pct}%, models={len(all_models)}, "
            f"n_tr={Xtr_raw[all_models[0]].shape[0]}, n_ev={Xev_raw[all_models[0]].shape[0]}) ===",
            flush=True,
        )

        # Fit exact paper PCA(k=256) strictly on train split, AND top-512 train PCA strictly for V3 SRM
        Y256_tr: dict[str, np.ndarray] = {}
        Y256_ev: dict[str, np.ndarray] = {}
        Y512_tr: dict[str, np.ndarray] = {}
        Y512_ev: dict[str, np.ndarray] = {}
        for m in all_models:
            z256_tr, z256_ev, _ = pd_mod.pca_project(Xtr_raw[m], Xev_raw[m], d_out=K_DIM)
            Y256_tr[m], Y256_ev[m] = z256_tr, z256_ev
            z512_tr, z512_ev, _ = pd_mod.pca_project(Xtr_raw[m], Xev_raw[m], d_out=SRM_V_IN)
            Y512_tr[m], Y512_ev[m] = z512_tr, z512_ev

        # Precompute single-model -> target evaluations ONCE per block (exact Item 169 protocol)
        single_evals: dict[str, dict[str, dict[str, Any]]] = {t: {} for t in all_models}
        for t in all_models:
            for s in all_models:
                if s == t:
                    continue
                single_evals[t][s] = i169.eval_candidate_on_target_3readouts(
                    Y256_ev[s], Y256_ev[t], ev_pt_groups, folds, g_ids, n_groups, mismatch_perm
                )

        lofo_out: dict[str, Any] = {}
        for t in all_models:
            tc = time.time()
            rem = [m for m in all_models if m != t]
            rem_tr256 = [Y256_tr[m] for m in rem]
            rem_ev256 = [Y256_ev[m] for m in rem]
            rem_tr512 = [Y512_tr[m] for m in rem]
            rem_ev512 = [Y512_ev[m] for m in rem]

            # Build all frames strictly on training rows of remaining families
            _, v0_ev, _ = build_v0_gpa(rem_tr256, rem_ev256, n_iters=10)
            _, v1_ev, v1_meta = build_v1_aniso_gpa(rem_tr256, rem_ev256)
            _, v1s_ev, v1s_meta = build_v1_shared_aniso_gpa(rem_tr256, rem_ev256)
            _, v2d_ev, v2d_meta = build_v2_ml_gpa_per_dir(rem_tr256, rem_ev256)
            _, v2r_ev, v2r_meta = build_v2_ml_gpa_per_row(rem_tr256, rem_ev256)
            _, v3_ev, v3_meta = build_v3_srm(rem_tr512, rem_ev512)
            v4_pindis = compute_v4_pindis_ladder(rem_tr256, rem_ev256)

            ev_map = {
                "V0_gpa_10round": i169.eval_candidate_on_target_3readouts(v0_ev, Y256_ev[t], ev_pt_groups, folds, g_ids, n_groups, mismatch_perm),
                "V1_aniso_gpa": i169.eval_candidate_on_target_3readouts(v1_ev, Y256_ev[t], ev_pt_groups, folds, g_ids, n_groups, mismatch_perm),
                "V1_shared_aniso_gpa": i169.eval_candidate_on_target_3readouts(v1s_ev, Y256_ev[t], ev_pt_groups, folds, g_ids, n_groups, mismatch_perm),
                "V2_ml_gpa_per_dir": i169.eval_candidate_on_target_3readouts(v2d_ev, Y256_ev[t], ev_pt_groups, folds, g_ids, n_groups, mismatch_perm),
                "V2_ml_gpa_per_row": i169.eval_candidate_on_target_3readouts(v2r_ev, Y256_ev[t], ev_pt_groups, folds, g_ids, n_groups, mismatch_perm),
                "V3_srm": i169.eval_candidate_on_target_3readouts(v3_ev, Y256_ev[t], ev_pt_groups, folds, g_ids, n_groups, mismatch_perm),
            }

            # Strict assertion: V0 reproduces Item 169's F1_gpa_10round numbers EXACTLY!
            ref_f1 = ref169["part_A_frame_building"][bname]["leave_one_family_out"][t]["frames"]["F1_gpa_10round"]
            for mode in ("procrustes", "whitened_procrustes", "ridge"):
                for metric in ("r2_frob", "raw_cka"):
                    d_par = abs(float(ev_map["V0_gpa_10round"][mode][metric]) - float(ref_f1[mode][metric]))
                    max_v0_parity_diff = max(max_v0_parity_diff, d_par)
                    assert d_par <= 1e-5, f"V0 parity mismatch {bname}/{t}/{mode}/{metric}: {ev_map['V0_gpa_10round'][mode][metric]} vs {ref_f1[mode][metric]}"

            # Paired 10k group bootstrap vs V0 and vs best single remaining family
            best_single_by_mode = {}
            paired_vs_v0: dict[str, dict[str, Any]] = {vk: {} for vk in VARIANT_KEYS}
            paired_vs_bs: dict[str, dict[str, Any]] = {k: {} for k in ev_map.keys()}
            for mode in ("procrustes", "whitened_procrustes", "ridge"):
                best_s = max(rem, key=lambda s: single_evals[t][s][mode]["r2_frob"])
                best_single_by_mode[mode] = {"family": best_s, **i169._strip_private(single_evals[t][best_s][mode])}
                for fk in ev_map.keys():
                    paired_vs_bs[fk][mode] = i169.paired_group_boot_r2_diff(
                        ev_map[fk][mode], single_evals[t][best_s][mode], i169._det_seed(f"170|{bname}|{t}|{fk}|bs|{mode}")
                    )
                for vk in VARIANT_KEYS:
                    paired_vs_v0[vk][mode] = i169.paired_group_boot_r2_diff(
                        ev_map[vk][mode], ev_map["V0_gpa_10round"][mode], i169._det_seed(f"170|{bname}|{t}|{vk}|v0|{mode}")
                    )

            lofo_out[t] = {
                "left_out_family": t,
                "remaining_families": rem,
                "frames": {
                    fk: {m: i169._strip_private(ev_map[fk][m]) for m in ("procrustes", "whitened_procrustes", "ridge")}
                    for fk in ev_map.keys()
                },
                "best_single_remaining_family": best_single_by_mode,
                "paired_boot_10k_vs_V0": paired_vs_v0,
                "paired_boot_10k_vs_best_single": paired_vs_bs,
                "variant_meta": {
                    "V1_aniso_gpa": v1_meta,
                    "V1_shared_aniso_gpa": v1s_meta,
                    "V2_ml_gpa_per_dir": v2d_meta,
                    "V2_ml_gpa_per_row": v2r_meta,
                    "V3_srm": v3_meta,
                },
                "V4_pindis_ladder": v4_pindis,
                "elapsed_s": round(time.time() - tc, 1),
            }
            print(
                f"  [ITEM170 {bname:8s} tgt={t:13s} ({time.time()-tc:4.1f}s)] "
                f"RDG: V0={ev_map['V0_gpa_10round']['ridge']['r2_frob']:.4f} "
                f"V1={ev_map['V1_aniso_gpa']['ridge']['r2_frob']:.4f}({paired_vs_v0['V1_aniso_gpa']['ridge']['diff']:+.4f}) "
                f"V1s={ev_map['V1_shared_aniso_gpa']['ridge']['r2_frob']:.4f}({paired_vs_v0['V1_shared_aniso_gpa']['ridge']['diff']:+.4f}) "
                f"V2d={ev_map['V2_ml_gpa_per_dir']['ridge']['r2_frob']:.4f}({paired_vs_v0['V2_ml_gpa_per_dir']['ridge']['diff']:+.4f}) "
                f"V2r={ev_map['V2_ml_gpa_per_row']['ridge']['r2_frob']:.4f}({paired_vs_v0['V2_ml_gpa_per_row']['ridge']['diff']:+.4f}) "
                f"V3(k={v3_meta['chosen_k']})={ev_map['V3_srm']['ridge']['r2_frob']:.4f}({paired_vs_v0['V3_srm']['ridge']['diff']:+.4f}) | "
                f"PINDIS_ev L0={v4_pindis['eval']['L0_centroid_r2']:.3f}->L1b={v4_pindis['eval']['L1b_dim_weight_reoptR_r2']:.3f}->L2={v4_pindis['eval']['L2_idiosync_rot_weight_r2']:.3f}",
                flush=True,
            )

        blocks_out[bname] = {
            "depth_pct": depth_pct,
            "n_train_rows": int(Y256_tr[all_models[0]].shape[0]),
            "n_eval_rows": int(Y256_ev[all_models[0]].shape[0]),
            "n_eval_groups": int(n_groups),
            "models": all_models,
            "layer_meta": meta_d,
            "leave_one_family_out": lofo_out,
            "elapsed_s": round(time.time() - tb, 1),
        }

    readings = classify_item170_locked_readings(blocks_out)
    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "item": "item170_sec41_advanced_gpa_variants_srm_pindis",
        "source_directive": "REFEREE NOTE 2026-12-03 07:40 PT — ITEM 170 (CPU-only on cached Section 4.1 clause-end states; ZERO training; ZERO paper/ edits)",
        "student_training_performed": False,
        "zero_paper_edits": True,
        "zero_corpus_text_stored": True,
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "item169_reference_sha256": ref169_sha,
        "V0_exact_parity_vs_item169_max_abs_diff": round(float(max_v0_parity_diff), 8),
        "settings": {
            "k_dim": K_DIM,
            "gpa_rounds": 10,
            "aniso_max_iters": ANISO_MAX_ITERS,
            "v1_shared_tau": V1_SHARED_TAU,
            "mlgpa_max_iters": MLGPA_MAX_ITERS,
            "mlgpa_tau": MLGPA_TAU,
            "srm_v_in": SRM_V_IN,
            "srm_k_grid": list(SRM_K_GRID),
            "srm_max_iters": SRM_MAX_ITERS,
            "srm_inner_split": "80/20 contiguous within training rows (zero eval leakage)",
            "eval_fold_seed": 2288,
            "n_bootstrap_draws": N_BOOT,
        },
        "locked_readings": readings,
        "blocks": blocks_out,
        "elapsed_s": round(time.time() - t0, 1),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_sha = _sha256_file(args.out_json)
    print(
        f"\n[ITEM170] DONE_OK json={args.out_json.name} sha={out_sha[:12]} "
        f"V0_parity_max_diff={max_v0_parity_diff:.8f} reading='{readings['overall_locked_reading']}' "
        f"V3_modal_k={readings['V3_srm_shared_dimension_estimate']['modal_chosen_k_across_31_cells']} "
        f"elapsed_s={report['elapsed_s']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
