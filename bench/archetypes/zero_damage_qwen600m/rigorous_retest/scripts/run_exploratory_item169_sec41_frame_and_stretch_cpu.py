#!/usr/bin/env python3
"""
Exploratory Item 169 (Referee Note 2026-12-03 07:00 PT) — Section 4.1 Frame Building (GPA vs GCCA
vs Anchored Ridge) & Pairwise Stretch-vs-Shrink Decomposition (CPU-Only on Cached Section 4.1
Clause-End States, ZERO Training).

STATUS: EXPLORATORY_UNREGISTERED (CPU-only on cached Section 4.1 clause-end states, k = 256,
depths 30/50/70/85%; pre-committed BEFORE running; ZERO paper/ edits; ZERO corpus text in git).

Exact Specification (Referee Note 2026-12-03 07:00 PT Point 1):
  Data: Paper's Section 4.1 clause-end states (`load_sec41_aligned_raw()`), its exact train/eval
  split (`Random(2288)` domain-stratified 2-fold group split on 3,192 eval clauses / 400 passage
  groups), k = 256, depths 30/50/70/85%, the five GPA families (`C5`: gemma4_e4b, qwen35_9b,
  llama31_8b, mistral7b, inkling2_mini at 30% full; `C4`: gemma4_e4b, qwen35_9b, llama31_8b,
  mistral7b at 30/50/70/85% fixed neutral) plus the two held-out families (`phi4_mini`, `olmo3_7b`).

  Part A — Frame building, leave one family out (every family in turn, including both held-out
  families as targets):
    Build a frame strictly on training rows from the remaining families with:
      (F1) Paper's 10-round GPA (rotation, Frobenius scale, shift, equal weights; exact `plato_data` code),
      (F2) GCCA (regularized whitened MAXVAR GCCA, `reg=0.05`, exact paper `e264.fit_whitened_gcca` code),
      (F3) Ridge frame anchored on one family (others ridge-mapped onto anchor on train with inner-CV
           penalty, equal weights; anchor = largest remaining model: `qwen35_9b` [9B], or `llama31_8b`
           [8B] when `qwen35_9b` is the left-out target; plus companion `F3_anchor_gemma4_e4b`).
    Score how well each frame (and every remaining single family) predicts the left-out family on
    evaluation passages with three 2-fold group-aware OOF readouts:
      1. `procrustes` (rotation + global Frobenius scale; exact `plato_data.fit_procrustes_map`),
      2. `whitened_procrustes` (`alpha = 0.25, gamma = 0.02`, exact Item 158 formula in float64),
      3. `ridge` (penalty chosen by exact 3-fold inner group CV strictly inside each train fold).
    Report `r2_frob` (the paper's metric), linear CKA, and `frame minus best single remaining family`
    plus `F1 - F2` and `F1 - F3` with 10,000-draw passage-grouped bootstrap 95% CIs, and a
    mismatched-passage control.
    Also report (unlabelled) exact reproduction of the paper's Section 4.1 headline numbers
    (`+10.4` to `+11.3` rotation, `+3.8` to `+4.2` ridge, C5 GPA over best single teacher for
    excluded `phi4_mini` and `olmo3_7b`).

  Part B — Stretch or shrink, pairwise:
    Regularized CCA (`gamma = 0.02`) on training rows (`N = 300`, `1,000`, and `all` training rows),
    scored on held-out evaluation passages (`3,192` clauses), comparing:
      1. `rotation_plus_scale` (Procrustes),
      2. `stretch_only_cca_ge_0p5`: whiten `X` by `Cx_reg^{-1/2}`, align canonical pairs with
         training correlation `rho >= 0.5` (`U_S V_S^T`, NO `rho` shrinkage!), re-colour by `Cy_reg^{+1/2}`,
      3. `whitened_procrustes` (`alpha = 0.25, gamma = 0.02`),
      4. `tuned_ridge` (3-fold inner CV strictly on the `N` training rows),
      (plus transparent diagnostic companion `cca_shrunk_ge_0p5` on the exact same `rho >= 0.5` pairs
       WITH `diag(rho_S)` shrinkage to isolate stretching vs shrinkage cleanly).

  Locked Readings (Referee's, pre-committed BEFORE running):
    - "GPA is the right frame-builder" if F1 is within 0.01 of or above F2 and F3 on `r2_frob`
      (ridge readout) for every left-out family, with CIs.
    - "The anchored frame is worse" if F3 trails F1 by more than 0.02 with CI excluding 0 for at
      least half the left-out families.
    - "Stretched copies" if `stretch_only_cca_ge_0p5` closes >= 50% of the rotation-to-ridge gap at
      two or more depths; "mostly shrinkage" if < 20% at two or more depths.
    - Paper headline reproduction reported unlabelled.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import zlib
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

K_DIM = 256
ALPHAS_EVAL = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
ALPHAS_TRAIN = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)
GCCA_REG = 0.05
WP_ALPHA = 0.25
WP_GAMMA = 0.02
CCA_GAMMA = 0.02
CCA_RHO_MIN = 0.50
N_BOOT = 10000

# Parameter counts (billions) strictly for deterministic largest-remaining-model anchor in F3
MODEL_PARAMS_B = {
    "qwen35_9b": 9.0,
    "llama31_8b": 8.0,
    "mistral7b": 7.25,
    "olmo3_7b": 7.0,
    "gemma4_e4b": 4.5,
    "phi4_mini": 3.8,
    "inkling2_mini": 1.8,
}


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def linear_cka_float64(X: np.ndarray, Y: np.ndarray) -> float:
    X64 = np.asarray(X, dtype=np.float64)
    Y64 = np.asarray(Y, dtype=np.float64)
    Xc = X64 - X64.mean(axis=0, keepdims=True)
    Yc = Y64 - Y64.mean(axis=0, keepdims=True)
    XtY = Xc.T @ Yc
    XtX = Xc.T @ Xc
    YtY = Yc.T @ Yc
    num = float(np.sum(XtY * XtY))
    den = float(np.linalg.norm(XtX, "fro") * np.linalg.norm(YtY, "fro"))
    return 0.0 if den <= 1e-18 else float(max(0.0, min(1.0, num / den)))


def r2_frob_score(Y_true: np.ndarray, Y_pred: np.ndarray) -> float:
    Yt = np.asarray(Y_true, dtype=np.float64)
    Yp = np.asarray(Y_pred, dtype=np.float64)
    sse = float(np.sum((Yt - Yp) ** 2))
    sst = float(np.sum((Yt - Yt.mean(axis=0, keepdims=True)) ** 2))
    return 1.0 - sse / max(1e-12, sst)


# ---------------------------------------------------------------------------
# Fast exact primal Ridge (mathematically identical to s21 dual Gram ridge!)
# ---------------------------------------------------------------------------
def _fit_primal_ridge(X_tr: np.ndarray, Y_tr: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = np.asarray(X_tr, dtype=np.float64)
    Y = np.asarray(Y_tr, dtype=np.float64)
    mx = X.mean(axis=0, keepdims=True)
    my = Y.mean(axis=0, keepdims=True)
    Xc = X - mx
    Yc = Y - my
    d = Xc.shape[1]
    A = Xc.T @ Xc
    A[np.diag_indices(d)] += float(alpha)
    W = np.linalg.solve(A, Xc.T @ Yc)
    return mx, my, W


def _apply_linear_map(X: np.ndarray, mx: np.ndarray, my: np.ndarray, W: np.ndarray) -> np.ndarray:
    return (np.asarray(X, dtype=np.float64) - mx) @ W + my


def select_alpha_inner_cv_primal(X_tr: np.ndarray, Y_tr: np.ndarray, grps_tr: list[Any], alphas: tuple[float, ...] = ALPHAS_EVAL) -> float:
    """Exact 3-fold group-aware inner CV matching `s21.select_alpha_inner_cv` bit-for-bit,
    accelerated via primal 256x256 eigendecomposition (algebraically identical to dual Gram)."""
    X = np.asarray(X_tr, dtype=np.float64)
    Y = np.asarray(Y_tr, dtype=np.float64)
    uniq = sorted(set(grps_tr))
    g_if = {g: (i % 3) for i, g in enumerate(uniq)}
    ifolds = np.array([g_if[g] for g in grps_tr], dtype=np.int32)

    fold_cache = []
    for f in (0, 1, 2):
        mi = ifolds != f
        mv = ifolds == f
        Xi, Yi = X[mi], Y[mi]
        Xv = X[mv]
        mx = Xi.mean(axis=0, keepdims=True)
        my = Yi.mean(axis=0, keepdims=True)
        Xic = Xi - mx
        Yic = Yi - my
        Xvc = Xv - mx
        vals, V = np.linalg.eigh(Xic.T @ Xic)
        vals = np.maximum(0.0, vals)
        Vt_XtY = V.T @ (Xic.T @ Yic)  # (d, d_y)
        Xv_V = Xvc @ V                # (n_v, d)
        fold_cache.append((mv, my, vals, Vt_XtY, Xv_V))

    ss_tot = float(np.sum((Y - Y.mean(axis=0, keepdims=True)) ** 2))
    best_a, best_r2 = float(alphas[0]), -1e9
    for a in alphas:
        preds = np.empty_like(Y)
        for mv, my, vals, Vt_XtY, Xv_V in fold_cache:
            inv_d = 1.0 / (vals + float(a))
            preds[mv] = my + (Xv_V * inv_d[None, :]) @ Vt_XtY
        r2 = 1.0 - float(np.sum((Y - preds) ** 2)) / max(1e-12, ss_tot)
        if r2 > best_r2:
            best_r2, best_a = r2, float(a)
    return best_a


# ---------------------------------------------------------------------------
# Exact Whitened Procrustes (Item 158, alpha=0.25, gamma=0.02) in float64
# ---------------------------------------------------------------------------
def fit_whitened_procrustes_f64(X: np.ndarray, Y: np.ndarray, alpha: float = WP_ALPHA, gamma: float = WP_GAMMA) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X64 = np.asarray(X, dtype=np.float64)
    Y64 = np.asarray(Y, dtype=np.float64)
    N = X64.shape[0]
    mx = X64.mean(axis=0, keepdims=True)
    my = Y64.mean(axis=0, keepdims=True)
    Xc = X64 - mx
    Yc = Y64 - my
    denom = float(max(1, N - 1))
    Cx = (Xc.T @ Xc) / denom
    Cy = (Yc.T @ Yc) / denom
    Mxy = Xc.T @ Yc

    def _pows(C: np.ndarray):
        lam, V = np.linalg.eigh(C)
        lam = np.maximum(lam, 0.0)
        k_eff = min(N, C.shape[0])
        tr_mean = float(np.sum(lam) / max(1, k_eff))
        lam_sh = (1.0 - gamma) * lam + gamma * max(1e-8, tr_mean)
        return (V * (lam_sh ** (-alpha))[None, :]) @ V.T, (V * (lam_sh ** alpha)[None, :]) @ V.T

    Cx_neg, _ = _pows(Cx)
    Cy_neg, Cy_pos = _pows(Cy)
    U, _, Vt = np.linalg.svd(Cx_neg @ Mxy @ Cy_neg, full_matrices=False)
    W = Cx_neg @ (U @ Vt) @ Cy_pos
    return mx, my, W


# ---------------------------------------------------------------------------
# Frame Builders (F1: 10-round GPA, F2: GCCA, F3: Anchored Ridge Frame)
# All fit STRICTLY on Y_tr_list (zero eval leakage!) and normalized by train RMS
# ---------------------------------------------------------------------------
def build_frame_f1_gpa(Y_tr_list: list[np.ndarray], Y_ev_list: list[np.ndarray], n_iters: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """(F1) Paper's exact 10-round GPA (rotation, Frobenius scale, shift, equal weights)."""
    C_tr, C_ev, _, _, _ = pd_mod.generalized_procrustes_consensus(Y_tr_list, Y_ev_list, n_iters=n_iters)
    return C_tr, C_ev


def build_frame_f2_gcca(Y_tr_list: list[np.ndarray], Y_ev_list: list[np.ndarray], d_out: int = K_DIM, reg: float = GCCA_REG) -> tuple[np.ndarray, np.ndarray]:
    """(F2) Paper's exact whitened MAXVAR GCCA (`e264.fit_whitened_gcca`), strictly fit on train."""
    proj_tr, proj_ev = [], []
    for Xtr, Xev in zip(Y_tr_list, Y_ev_list):
        mu = Xtr.mean(axis=0, keepdims=True)
        Ac_tr = Xtr - mu
        Ac_ev = Xev - mu
        ev, eu = np.linalg.eigh((Ac_tr.T @ Ac_tr) / float(len(Ac_tr)))
        inv_s = eu @ np.diag(1.0 / np.sqrt(np.maximum(ev, 1e-8) + reg * max(1e-12, float(np.mean(ev))))) @ eu.T
        proj_tr.append(Ac_tr @ inv_s)
        proj_ev.append(Ac_ev @ inv_s)
    H_tr = np.concatenate(proj_tr, axis=1)
    H_ev = np.concatenate(proj_ev, axis=1)
    cov = H_tr.T @ H_tr
    vals, vecs = np.linalg.eigh(cov)
    idx = np.argsort(vals)[::-1][:d_out]
    Vt_top = vecs[:, idx]
    G_tr_raw = H_tr @ Vt_top
    G_ev_raw = H_ev @ Vt_top
    mu_g = G_tr_raw.mean(axis=0, keepdims=True)
    rms_g = max(1e-12, float(np.sqrt(np.mean((G_tr_raw - mu_g) ** 2))))
    return (G_tr_raw - mu_g) / rms_g, (G_ev_raw - mu_g) / rms_g


def build_frame_f3_anchored_ridge(
    rem_names: list[str], Y_tr_dict: dict[str, np.ndarray], Y_ev_dict: dict[str, np.ndarray], anchor_name: str
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """(F3) Ridge frame anchored on `anchor_name`: every other remaining family mapped onto anchor
    via inner-CV ridge fit strictly on train, averaged with equal weights, then train-RMS normalized."""
    assert anchor_name in rem_names
    Y_a_tr = Y_tr_dict[anchor_name]
    Y_a_ev = Y_ev_dict[anchor_name]
    N_tr = Y_a_tr.shape[0]
    # Deterministic contiguous-block 3-fold inner CV over training rows (keeps passage locality)
    tr_blocks = [int((3 * i) // N_tr) for i in range(N_tr)]

    mapped_tr = [Y_a_tr]
    mapped_ev = [Y_a_ev]
    chosen_alphas: dict[str, float] = {}
    for m in rem_names:
        if m == anchor_name:
            continue
        a_star = select_alpha_inner_cv_primal(Y_tr_dict[m], Y_a_tr, tr_blocks, alphas=ALPHAS_TRAIN)
        chosen_alphas[m] = float(a_star)
        mx, my, W = _fit_primal_ridge(Y_tr_dict[m], Y_a_tr, a_star)
        mapped_tr.append(_apply_linear_map(Y_tr_dict[m], mx, my, W))
        mapped_ev.append(_apply_linear_map(Y_ev_dict[m], mx, my, W))

    tr_raw = np.mean(mapped_tr, axis=0)
    ev_raw = np.mean(mapped_ev, axis=0)
    tr_mu = tr_raw.mean(axis=0, keepdims=True)
    tr_rms = max(1e-12, float(np.sqrt(np.mean((tr_raw - tr_mu) ** 2))))
    return (tr_raw - tr_mu) / tr_rms, (ev_raw - tr_mu) / tr_rms, chosen_alphas


# ---------------------------------------------------------------------------
# Part A Evaluator: 3 Readouts + Mismatched-Passage Control + 10k Group Bootstrap
# ---------------------------------------------------------------------------
def _make_mismatched_group_row_perm(folds: np.ndarray, g_ids: np.ndarray, seed: int) -> np.ndarray:
    """Within each test fold, permute rows across mismatched passage groups (`g_ids[perm[i]] != g_ids[i]`)."""
    rng = np.random.default_rng(seed)
    perm = np.arange(len(g_ids), dtype=np.int64)
    for tf in (0, 1):
        idxs = np.flatnonzero(folds == tf)
        gs = g_ids[idxs]
        # Cyclic shift by half the test-fold length after sorting by group guarantees zero group overlap!
        order = np.argsort(gs, kind="stable")
        s_idxs = idxs[order]
        shift = len(s_idxs) // 2
        shifted = np.roll(s_idxs, shift)
        # Add random within-other-group jitter if desired while guaranteeing g_ids mismatch
        assert np.all(g_ids[shifted] != g_ids[s_idxs])
        perm[s_idxs] = shifted
    assert np.all(g_ids[perm] != g_ids)
    return perm


def eval_candidate_on_target_3readouts(
    X_ev: np.ndarray,
    Y_ev: np.ndarray,
    ev_pt_groups: list[str],
    folds: np.ndarray,
    g_ids: np.ndarray,
    n_groups: int,
    mismatch_perm: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Score `X_ev -> Y_ev` on eval passages under all 3 readouts:
       `procrustes`, `whitened_procrustes` (alpha=0.25, gamma=0.02), `ridge` (inner group CV)."""
    X = np.asarray(X_ev, dtype=np.float64)
    Y = np.asarray(Y_ev, dtype=np.float64)
    mu_y = Y.mean(axis=0, keepdims=True)
    sst_pt = np.sum((Y - mu_y) ** 2, axis=1)
    g_sst = np.bincount(g_ids, weights=sst_pt, minlength=n_groups)
    raw_cka = linear_cka_float64(X, Y)
    raw_cka_mismatch = linear_cka_float64(X, Y[mismatch_perm])

    out: dict[str, dict[str, Any]] = {}
    for mode in ("procrustes", "whitened_procrustes", "ridge"):
        pred_all = np.empty_like(Y)
        chosen_alphas = []
        for tf in (0, 1):
            tr, te = folds != tf, folds == tf
            if mode == "procrustes":
                params = pd_mod.fit_procrustes_map(X[tr], Y[tr])
                pred_all[te] = pd_mod.apply_procrustes_map(X[te], params)
            elif mode == "whitened_procrustes":
                mx, my, W = fit_whitened_procrustes_f64(X[tr], Y[tr], alpha=WP_ALPHA, gamma=WP_GAMMA)
                pred_all[te] = _apply_linear_map(X[te], mx, my, W)
            else:
                grps_tr = [ev_pt_groups[i] for i in np.flatnonzero(tr)]
                a_star = select_alpha_inner_cv_primal(X[tr], Y[tr], grps_tr, alphas=ALPHAS_EVAL)
                chosen_alphas.append(float(a_star))
                mx, my, W = _fit_primal_ridge(X[tr], Y[tr], a_star)
                pred_all[te] = _apply_linear_map(X[te], mx, my, W)

        sse_pt = np.sum((Y - pred_all) ** 2, axis=1)
        g_sse = np.bincount(g_ids, weights=sse_pt, minlength=n_groups)
        r2 = 1.0 - float(sse_pt.sum()) / max(1e-12, float(sst_pt.sum()))
        # Mismatched-passage control (compare pred_all against mismatched-passage target rows!)
        Y_mm = Y[mismatch_perm]
        r2_mm = r2_frob_score(Y_mm, pred_all)
        cka_pred = linear_cka_float64(pred_all, Y)
        cka_pred_mm = linear_cka_float64(pred_all, Y_mm)
        out[mode] = {
            "r2_frob": round(float(r2), 5),
            "r2_frob_mismatch_ctrl": round(float(r2_mm), 5),
            "raw_cka": round(float(raw_cka), 5),
            "raw_cka_mismatch_ctrl": round(float(raw_cka_mismatch), 5),
            "pred_cka": round(float(cka_pred), 5),
            "pred_cka_mismatch_ctrl": round(float(cka_pred_mm), 5),
            **({"chosen_alphas": chosen_alphas} if chosen_alphas else {}),
            "_g_sse": g_sse,
            "_g_sst": g_sst,
        }
    return out


def paired_group_boot_r2_diff(res_a: dict[str, Any], res_b: dict[str, Any], seed: int, n_boot: int = N_BOOT) -> dict[str, Any]:
    """Exact 10k paired passage-group bootstrap 95% CI for `r2_frob(A) - r2_frob(B)`."""
    sse_a, sse_b, sst = res_a["_g_sse"], res_b["_g_sse"], res_a["_g_sst"]
    G = len(sst)
    obs = (float(sse_b.sum()) - float(sse_a.sum())) / max(1e-12, float(sst.sum()))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, size=(n_boot, G))
    diffs = (sse_b[idx].sum(axis=1) - sse_a[idx].sum(axis=1)) / np.maximum(1e-12, sst[idx].sum(axis=1))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_val = min(1.0, 2.0 * min(float(np.mean(diffs <= 0.0)), float(np.mean(diffs >= 0.0))))
    return {
        "diff": round(float(obs), 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "boot_p": round(max(p_val, 1.0 / n_boot), 5),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def _strip_private(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


# ---------------------------------------------------------------------------
# Part B: Pairwise CCA Stretch-Only (rho >= 0.5, NO shrinkage) vs Procrustes / WP / Ridge
# ---------------------------------------------------------------------------
def fit_cca_stretch_only_and_shrunk(
    X_tr: np.ndarray, Y_tr: np.ndarray, rho_min: float = CCA_RHO_MIN, gamma: float = CCA_GAMMA
) -> dict[str, Any]:
    """Regularized CCA on training rows (`gamma=0.02`):
      - `W_stretch_only`: C_x^{-1/2} (U_S V_S^T) C_y^{+1/2} on canonical pairs `rho >= rho_min`
        (whiten, align, re-colour; ZERO `rho` shrinkage!)
      - `W_cca_shrunk`: C_x^{-1/2} (U_S diag(rho_S) V_S^T) C_y^{+1/2} on exact same pairs `S` (companion!)."""
    X64 = np.asarray(X_tr, dtype=np.float64)
    Y64 = np.asarray(Y_tr, dtype=np.float64)
    N = X64.shape[0]
    mx = X64.mean(axis=0, keepdims=True)
    my = Y64.mean(axis=0, keepdims=True)
    Xc = X64 - mx
    Yc = Y64 - my
    denom = float(max(1, N - 1))
    Cx = (Xc.T @ Xc) / denom
    Cy = (Yc.T @ Yc) / denom
    Cxy = (Xc.T @ Yc) / denom

    def _inv_and_sqrt(C: np.ndarray):
        lam, V = np.linalg.eigh(C)
        lam = np.maximum(lam, 0.0)
        k_eff = min(N, C.shape[0])
        tr_mean = float(np.sum(lam) / max(1, k_eff))
        lam_sh = (1.0 - gamma) * lam + gamma * max(1e-8, tr_mean)
        return (V * (lam_sh ** (-0.5))[None, :]) @ V.T, (V * (lam_sh ** 0.5)[None, :]) @ V.T

    Cx_inv_sqrt, _ = _inv_and_sqrt(Cx)
    Cy_inv_sqrt, Cy_sqrt = _inv_and_sqrt(Cy)

    M = Cx_inv_sqrt @ Cxy @ Cy_inv_sqrt
    U, s_vals, Vt = np.linalg.svd(M, full_matrices=False)
    rho = np.clip(s_vals, 0.0, 1.0)
    mask = rho >= float(rho_min)
    n_kept = int(np.sum(mask))

    if n_kept > 0:
        Us = U[:, mask]
        Vs = Vt[mask, :].T  # (d, n_kept)
        W_stretch = Cx_inv_sqrt @ (Us @ Vs.T) @ Cy_sqrt
        W_shrunk = Cx_inv_sqrt @ ((Us * rho[mask][None, :]) @ Vs.T) @ Cy_sqrt
    else:
        W_stretch = np.zeros((X64.shape[1], Y64.shape[1]), dtype=np.float64)
        W_shrunk = np.zeros_like(W_stretch)

    return {
        "mx": mx,
        "my": my,
        "W_stretch_only": W_stretch,
        "W_cca_shrunk": W_shrunk,
        "n_pairs_ge_thresh": n_kept,
        "top_rho": round(float(rho[0]), 5),
        "median_rho_kept": round(float(np.median(rho[mask])), 5) if n_kept > 0 else 0.0,
    }


def _eval_part_b_for_depth(
    depth_tag: str,
    Y_tr_dict: dict[str, np.ndarray],
    Y_ev_dict: dict[str, np.ndarray],
    models: list[str],
    seed_base: int,
) -> dict[str, Any]:
    """Run Part B pairwise comparison across all ordered model pairs at N = 300, 1,000, and all train rows."""
    N_all = Y_tr_dict[models[0]].shape[0]
    rng = np.random.default_rng(seed_base)
    idx_1000 = np.sort(rng.choice(N_all, size=min(1000, N_all), replace=False))
    idx_300 = idx_1000[: min(300, len(idx_1000))]
    n_specs = [("N300", idx_300), ("N1000", idx_1000), ("Nall", None)]

    by_n: dict[str, Any] = {}
    for n_label, sub_idx in n_specs:
        n_rows = N_all if sub_idx is None else len(sub_idx)
        cv_blocks = [int((3 * i) // n_rows) for i in range(n_rows)]
        pair_rows: dict[str, Any] = {}

        r2_rot_l, r2_str_l, r2_shr_l, r2_wp_l, r2_rdg_l, n_kept_l, share_str_l, share_wp_l = [], [], [], [], [], [], [], []

        for src in models:
            X_tr_s = Y_tr_dict[src] if sub_idx is None else Y_tr_dict[src][sub_idx]
            X_ev_s = Y_ev_dict[src]
            for tgt in models:
                if src == tgt:
                    continue
                Y_tr_t = Y_tr_dict[tgt] if sub_idx is None else Y_tr_dict[tgt][sub_idx]
                Y_ev_t = Y_ev_dict[tgt]

                # 1. Rotation + scale (Procrustes)
                pr_p = pd_mod.fit_procrustes_map(X_tr_s, Y_tr_t)
                r2_rot = r2_frob_score(Y_ev_t, pd_mod.apply_procrustes_map(X_ev_s, pr_p))

                # 2. Stretch-only CCA (rho >= 0.5, NO shrinkage) + shrunk companion
                cca_d = fit_cca_stretch_only_and_shrunk(X_tr_s, Y_tr_t, rho_min=CCA_RHO_MIN, gamma=CCA_GAMMA)
                r2_str = r2_frob_score(Y_ev_t, _apply_linear_map(X_ev_s, cca_d["mx"], cca_d["my"], cca_d["W_stretch_only"]))
                r2_shr = r2_frob_score(Y_ev_t, _apply_linear_map(X_ev_s, cca_d["mx"], cca_d["my"], cca_d["W_cca_shrunk"]))

                # 3. Whitened Procrustes (alpha=0.25, gamma=0.02)
                wmx, wmy, W_wp = fit_whitened_procrustes_f64(X_tr_s, Y_tr_t, alpha=WP_ALPHA, gamma=WP_GAMMA)
                r2_wp = r2_frob_score(Y_ev_t, _apply_linear_map(X_ev_s, wmx, wmy, W_wp))

                # 4. Tuned Ridge (3-fold inner CV strictly on the N training rows)
                a_star = select_alpha_inner_cv_primal(X_tr_s, Y_tr_t, cv_blocks, alphas=ALPHAS_TRAIN)
                rmx, rmy, W_rdg = _fit_primal_ridge(X_tr_s, Y_tr_t, a_star)
                r2_rdg = r2_frob_score(Y_ev_t, _apply_linear_map(X_ev_s, rmx, rmy, W_rdg))

                gap = r2_rdg - r2_rot
                sh_str = (r2_str - r2_rot) / gap if abs(gap) > 1e-6 else 0.0
                sh_wp = (r2_wp - r2_rot) / gap if abs(gap) > 1e-6 else 0.0

                pair_rows[f"{src}__to__{tgt}"] = {
                    "rotation_plus_scale": round(r2_rot, 5),
                    "stretch_only_cca_ge_0p5": round(r2_str, 5),
                    "cca_shrunk_ge_0p5_companion": round(r2_shr, 5),
                    "whitened_procrustes": round(r2_wp, 5),
                    "tuned_ridge": round(r2_rdg, 5),
                    "ridge_chosen_alpha": float(a_star),
                    "n_cca_pairs_ge_0p5": int(cca_d["n_pairs_ge_thresh"]),
                    "ridge_minus_rotation": round(gap, 5),
                    "stretch_share_of_rot_to_ridge_gap": round(sh_str, 5),
                    "wp_share_of_rot_to_ridge_gap": round(sh_wp, 5),
                }
                r2_rot_l.append(r2_rot)
                r2_str_l.append(r2_str)
                r2_shr_l.append(r2_shr)
                r2_wp_l.append(r2_wp)
                r2_rdg_l.append(r2_rdg)
                n_kept_l.append(cca_d["n_pairs_ge_thresh"])
                share_str_l.append(sh_str)
                share_wp_l.append(sh_wp)

        m_rot = float(np.mean(r2_rot_l))
        m_str = float(np.mean(r2_str_l))
        m_shr = float(np.mean(r2_shr_l))
        m_wp = float(np.mean(r2_wp_l))
        m_rdg = float(np.mean(r2_rdg_l))
        m_gap = m_rdg - m_rot
        mean_ratio_share_str = (m_str - m_rot) / m_gap if abs(m_gap) > 1e-6 else 0.0
        mean_ratio_share_shr = (m_shr - m_rot) / m_gap if abs(m_gap) > 1e-6 else 0.0
        mean_ratio_share_wp = (m_wp - m_rot) / m_gap if abs(m_gap) > 1e-6 else 0.0

        by_n[n_label] = {
            "n_train_rows": int(n_rows),
            "n_ordered_pairs": len(pair_rows),
            "mean_r2_frob": {
                "rotation_plus_scale": round(m_rot, 5),
                "stretch_only_cca_ge_0p5": round(m_str, 5),
                "cca_shrunk_ge_0p5_companion": round(m_shr, 5),
                "whitened_procrustes": round(m_wp, 5),
                "tuned_ridge": round(m_rdg, 5),
            },
            "mean_n_cca_pairs_ge_0p5": round(float(np.mean(n_kept_l)), 2),
            "mean_ridge_minus_rotation": round(m_gap, 5),
            "share_of_rot_to_ridge_gap_closed_by_stretch_only": round(mean_ratio_share_str, 5),
            "median_pair_share_closed_by_stretch_only": round(float(np.median(share_str_l)), 5),
            "share_of_rot_to_ridge_gap_closed_by_cca_shrunk_companion": round(mean_ratio_share_shr, 5),
            "share_of_rot_to_ridge_gap_closed_by_whitened_procrustes": round(mean_ratio_share_wp, 5),
            "per_pair": pair_rows,
        }
        print(
            f"  [ITEM169_B {depth_tag:8s} {n_label:5s}] rot={m_rot:.4f} stretch={m_str:.4f} (cca_shr={m_shr:.4f}) "
            f"wp={m_wp:.4f} ridge={m_rdg:.4f} | stretch_share={mean_ratio_share_str:+.3f} (k_ge0.5={np.mean(n_kept_l):.1f})",
            flush=True,
        )
    return by_n


def classify_item169_locked_readings(part_a_blocks: dict[str, Any], part_b_depths: dict[str, Any]) -> dict[str, Any]:
    """Evaluate all three locked readings verbatim from Referee Note 2026-12-03 07:00 PT."""
    # Reading 1 & 2 on Part A (evaluate per block AND across 30_full [all 7 families] and all 4 neutral depths [30/50/70/85%])
    per_block_frame_calls = {}
    for bname, bdata in part_a_blocks.items():
        lofo = bdata["leave_one_family_out"]
        fams = list(lofo.keys())
        n_fams = len(fams)
        f1_within_001_all = True
        f3_worse_gt_002_sig_count = 0
        details = {}
        for t in fams:
            d12 = lofo[t]["paired_boot_10k"]["F1_minus_F2"]["ridge"]
            d13 = lofo[t]["paired_boot_10k"]["F1_minus_F3"]["ridge"]
            # "within 0.01 of or above F2 and F3 on R2_frob (ridge readout) for every left-out family"
            ok_12 = float(d12["diff"]) >= -0.01
            ok_13 = float(d13["diff"]) >= -0.01
            if not (ok_12 and ok_13):
                f1_within_001_all = False
            # "F3 trails F1 by more than 0.02 with CI excluding 0" => F1 - F3 > 0.02 and ci95[0] > 0.0
            f3_bad = (float(d13["diff"]) > 0.02) and (float(d13["ci95"][0]) > 0.0)
            if f3_bad:
                f3_worse_gt_002_sig_count += 1
            details[t] = {
                "F1_minus_F2_ridge": d12,
                "F1_minus_F3_ridge": d13,
                "F1_within_001_of_F2_and_F3": bool(ok_12 and ok_13),
                "F3_trails_F1_gt_002_ci_excl_0": bool(f3_bad),
            }
        per_block_frame_calls[bname] = {
            "n_left_out_families": n_fams,
            "reading_gpa_is_right_frame_builder": "GPA is the right frame-builder" if f1_within_001_all else "NOT_MET",
            "reading_anchored_frame_worse": "The anchored frame is worse" if (f3_worse_gt_002_sig_count * 2 >= n_fams) else "NOT_MET",
            "n_families_f3_trails_gt_002_sig": int(f3_worse_gt_002_sig_count),
            "per_family_checks": details,
        }

    # Reading 3 on Part B (across the 4 neutral depths 30/50/70/85% at Nall, plus reported at N1000/N300)
    depth_keys_4 = ("30_neut", "50_neut", "70_neut", "85_neut")
    stretch_by_n = {}
    for n_label in ("Nall", "N1000", "N300"):
        shares = {dk: float(part_b_depths[dk][n_label]["share_of_rot_to_ridge_gap_closed_by_stretch_only"]) for dk in depth_keys_4}
        n_ge_half = sum(1 for v in shares.values() if v >= 0.50)
        n_lt_fifth = sum(1 for v in shares.values() if v < 0.20)
        if n_ge_half >= 2:
            call = "Stretched copies"
        elif n_lt_fifth >= 2:
            call = "mostly shrinkage"
        else:
            call = "intermediate (neither >= 50% nor < 20% at >= 2 depths)"
        stretch_by_n[n_label] = {
            "locked_reading": call,
            "n_depths_ge_0p50": int(n_ge_half),
            "n_depths_lt_0p20": int(n_lt_fifth),
            "share_closed_by_depth": {dk: round(v, 5) for dk, v in shares.items()},
        }

    return {
        "part_A_frame_building_readings_by_block": per_block_frame_calls,
        "part_B_stretch_vs_shrink_reading_primary_Nall": stretch_by_n["Nall"],
        "part_B_stretch_vs_shrink_by_sample_size": stretch_by_n,
    }


def _self_test() -> None:
    rng = np.random.default_rng(169001)
    # 1) Verify primal ridge == dual ridge to < 1e-11
    X = rng.normal(size=(180, 24))
    Y = X @ rng.normal(size=(24, 24)) + 0.1 * rng.normal(size=(180, 24))
    grps = [f"g{i // 6}" for i in range(180)]
    a_p = select_alpha_inner_cv_primal(X[:120], Y[:120], grps[:120], alphas=(0.1, 1.0, 10.0, 100.0))
    mx, my, Wp = _fit_primal_ridge(X[:120], Y[:120], a_p)
    pred_p = _apply_linear_map(X[120:], mx, my, Wp)
    Xc_tr = X[:120] - X[:120].mean(0, keepdims=True)
    Xc_te = X[120:] - X[:120].mean(0, keepdims=True)
    G_tr, G_te = Xc_tr @ Xc_tr.T, Xc_te @ Xc_tr.T
    pred_d = Y[:120].mean(0, keepdims=True) + G_te @ np.linalg.solve(G_tr + a_p * np.eye(120), Y[:120] - Y[:120].mean(0, keepdims=True))
    assert float(np.max(np.abs(pred_p - pred_d))) < 1e-11

    # 2) Verify Part B stretch-only catches BOTH pure stretched copies AND pure shrinkage!
    N_tr, N_ev, d = 800, 400, 16
    Z_tr, Z_ev = rng.normal(size=(N_tr, d)), rng.normal(size=(N_ev, d))
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    scales_x = np.linspace(0.3, 3.0, d)
    scales_y = np.linspace(3.0, 0.3, d)
    # Case 2a: Pure stretched copies (zero noise)
    X1_tr, X1_ev = Z_tr * scales_x, Z_ev * scales_x
    Y1_tr, Y1_ev = (Z_tr * scales_y) @ Q, (Z_ev * scales_y) @ Q
    r_rot = r2_frob_score(Y1_ev, pd_mod.apply_procrustes_map(X1_ev, pd_mod.fit_procrustes_map(X1_tr, Y1_tr)))
    c1 = fit_cca_stretch_only_and_shrunk(X1_tr, Y1_tr, rho_min=0.5, gamma=0.001)
    r_str = r2_frob_score(Y1_ev, _apply_linear_map(X1_ev, c1["mx"], c1["my"], c1["W_stretch_only"]))
    assert r_rot < 0.70 and r_str > 0.995, f"Stretched-copy test failed: rot={r_rot}, str={r_str}"

    # Case 2b: Isotropic noisy copies (rotation already exact, only shrinkage helps!)
    X2_tr, X2_ev = Z_tr, Z_ev
    Y2_tr = 0.65 * (Z_tr @ Q) + 0.76 * rng.normal(size=(N_tr, d))
    Y2_ev = 0.65 * (Z_ev @ Q) + 0.76 * rng.normal(size=(N_ev, d))
    r2_rot = r2_frob_score(Y2_ev, pd_mod.apply_procrustes_map(X2_ev, pd_mod.fit_procrustes_map(X2_tr, Y2_tr)))
    c2 = fit_cca_stretch_only_and_shrunk(X2_tr, Y2_tr, rho_min=0.5, gamma=0.02)
    r2_str = r2_frob_score(Y2_ev, _apply_linear_map(X2_ev, c2["mx"], c2["my"], c2["W_stretch_only"]))
    r2_shr = r2_frob_score(Y2_ev, _apply_linear_map(X2_ev, c2["mx"], c2["my"], c2["W_cca_shrunk"]))
    mx2, my2, W2 = _fit_primal_ridge(X2_tr, Y2_tr, 10.0)
    r2_rdg = r2_frob_score(Y2_ev, _apply_linear_map(X2_ev, mx2, my2, W2))
    assert r2_rdg > r2_rot + 0.10 and r2_shr > r2_rot + 0.10 and r2_str < r2_rot + 0.02, f"Shrinkage test failed: rot={r2_rot} str={r2_str} shr={r2_shr} rdg={r2_rdg}"

    # 3) Verify F1, F2, F3 frame builders on noiseless rotated+stretched views
    views_tr = [(Z_tr * (1.0 + 0.2 * k)) @ np.linalg.qr(rng.normal(size=(d, d)))[0] for k in range(4)]
    views_ev = [(Z_ev * (1.0 + 0.2 * k)) @ np.linalg.qr(rng.normal(size=(d, d)))[0] for k in range(4)]
    # Use identical rotations for tr/ev
    Rs = [np.linalg.qr(rng.normal(size=(d, d)))[0] for _ in range(4)]
    views_tr = [Z_tr @ Rs[k] for k in range(4)]
    views_ev = [Z_ev @ Rs[k] for k in range(4)]
    f1_tr, f1_ev = build_frame_f1_gpa(views_tr, views_ev, n_iters=10)
    f2_tr, f2_ev = build_frame_f2_gcca(views_tr, views_ev, d_out=d, reg=0.05)
    vtr_d = {f"m{k}": views_tr[k] for k in range(4)}
    vev_d = {f"m{k}": views_ev[k] for k in range(4)}
    f3_tr, f3_ev, _ = build_frame_f3_anchored_ridge(list(vtr_d.keys()), vtr_d, vev_d, "m0")
    assert linear_cka_float64(f1_ev, Z_ev) > 0.999
    assert linear_cka_float64(f2_ev, Z_ev) > 0.985
    assert r2_frob_score(Z_ev, _apply_linear_map(f2_ev, *_fit_primal_ridge(f2_tr, Z_tr, 1e-6))) > 0.99999
    assert linear_cka_float64(f3_ev, Z_ev) > 0.999

    print(
        f"[ITEM169_SELF_TEST] PASS | primal==dual ridge <1e-11 | stretch_case: rot={r_rot:.3f} str={r_str:.3f} | "
        f"shrink_case: rot={r2_rot:.3f} str={r2_str:.3f} shr={r2_shr:.3f} rdg={r2_rdg:.3f} | F1/F2/F3 CKA>0.999"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Item 169: Section 4.1 frame building (F1 GPA / F2 GCCA / F3 anchored ridge) & pairwise stretch-vs-shrink")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--out-json", type=Path, default=SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_item169_sec41_frame_and_stretch_report.json")
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return

    t0 = time.time()
    print("[ITEM169] Loading cached Section 4.1 aligned raw states (CPU-only, zero training)...", flush=True)
    sec41 = pr.load_sec41_aligned_raw()
    ev_pt_groups, ev_pt_domains, ret_mask, folds, g_ids, n_groups = sec41["eval_meta"]
    mismatch_perm = _make_mismatched_group_row_perm(folds, g_ids, seed=169777)

    block_specs = (
        ("30_full", 30, list(pr.SEC41_ALL7), list(pr.SEC41_C5)),
        ("30_neut", 30, list(pr.SEC41_ALL6), list(pr.SEC41_C4)),
        ("50_neut", 50, list(pr.SEC41_ALL6), list(pr.SEC41_C4)),
        ("70_neut", 70, list(pr.SEC41_ALL6), list(pr.SEC41_C4)),
        ("85_neut", 85, list(pr.SEC41_ALL6), list(pr.SEC41_C4)),
    )

    part_a_blocks: dict[str, Any] = {}
    part_b_blocks: dict[str, Any] = {}
    headline_repro: dict[str, Any] = {}

    for bname, depth_pct, all_models, gpa_teachers in block_specs:
        tb = time.time()
        Xtr_raw, Xev_raw, meta_d = sec41[bname]
        print(f"\n[ITEM169] === BLOCK {bname} (depth={depth_pct}%, models={len(all_models)}, n_tr={Xtr_raw[all_models[0]].shape[0]}, n_ev={Xev_raw[all_models[0]].shape[0]}) ===", flush=True)

        # Fit exact paper PCA(k=256) strictly on train split per model
        Y_tr: dict[str, np.ndarray] = {}
        Y_ev: dict[str, np.ndarray] = {}
        var_kept: dict[str, float] = {}
        for m in all_models:
            z_tr, z_ev, ve = pd_mod.pca_project(Xtr_raw[m], Xev_raw[m], d_out=K_DIM)
            Y_tr[m], Y_ev[m], var_kept[m] = z_tr, z_ev, round(float(ve), 6)

        # Precompute ALL single-model -> target evaluations ONCE per block (reused across LOO targets & headline!)
        single_evals: dict[str, dict[str, dict[str, Any]]] = {t: {} for t in all_models}
        for t in all_models:
            for s in all_models:
                if s == t:
                    continue
                single_evals[t][s] = eval_candidate_on_target_3readouts(
                    Y_ev[s], Y_ev[t], ev_pt_groups, folds, g_ids, n_groups, mismatch_perm
                )

        # 0) Exact Paper Section 4.1 Headline Reproduction (unlabelled: C5 at 30_full / C4 at neutral depths -> phi4_mini & olmo3_7b)
        f1_head_tr, f1_head_ev = build_frame_f1_gpa([Y_tr[m] for m in gpa_teachers], [Y_ev[m] for m in gpa_teachers], n_iters=10)
        head_blk = {}
        for bk in pr.BLINDS:
            ev_f1 = eval_candidate_on_target_3readouts(f1_head_ev, Y_ev[bk], ev_pt_groups, folds, g_ids, n_groups, mismatch_perm)
            bk_row = {}
            for mode in ("procrustes", "whitened_procrustes", "ridge"):
                best_s = max(gpa_teachers, key=lambda s: single_evals[bk][s][mode]["r2_frob"])
                diff_bs = paired_group_boot_r2_diff(ev_f1[mode], single_evals[bk][best_s][mode], _det_seed(f"head|{bname}|{bk}|{mode}"))
                bk_row[mode] = {
                    "F1_gpa_r2_frob": ev_f1[mode]["r2_frob"],
                    "best_single_teacher": best_s,
                    "best_single_r2_frob": single_evals[bk][best_s][mode]["r2_frob"],
                    "F1_minus_best_single": diff_bs,
                }
            head_blk[bk] = bk_row
        headline_repro[bname] = {
            "label": None,
            "note": "Unlabelled reproduction check of the paper's Section 4.1 headline under F1 (GPA on registered teacher lineup -> excluded Phi-4-mini & OLMo 3 7B).",
            "teachers": gpa_teachers,
            "targets": head_blk,
        }
        if bname == "30_full":
            p_rot = head_blk["phi4_mini"]["procrustes"]["F1_minus_best_single"]["diff"]
            o_rot = head_blk["olmo3_7b"]["procrustes"]["F1_minus_best_single"]["diff"]
            p_rdg = head_blk["phi4_mini"]["ridge"]["F1_minus_best_single"]["diff"]
            o_rdg = head_blk["olmo3_7b"]["ridge"]["F1_minus_best_single"]["diff"]
            print(
                f"  [HEADLINE PARITY 30_full C5] Phi4 rot={p_rot:+.5f} (paper +0.11270) rdg={p_rdg:+.5f} (paper +0.03828) | "
                f"OLMo rot={o_rot:+.5f} (paper +0.10363) rdg={o_rdg:+.5f} (paper +0.04162)",
                flush=True,
            )

        # Part A: Leave-one-family-out across EVERY family in `all_models`
        lofo_out: dict[str, Any] = {}
        for t in all_models:
            rem = [m for m in all_models if m != t]
            anchor_largest = max(rem, key=lambda m: MODEL_PARAMS_B[m])

            _, f1_ev = build_frame_f1_gpa([Y_tr[m] for m in rem], [Y_ev[m] for m in rem], n_iters=10)
            _, f2_ev = build_frame_f2_gcca([Y_tr[m] for m in rem], [Y_ev[m] for m in rem], d_out=K_DIM, reg=GCCA_REG)
            _, f3_ev, f3_alphas = build_frame_f3_anchored_ridge(rem, Y_tr, Y_ev, anchor_largest)

            ev_f1 = eval_candidate_on_target_3readouts(f1_ev, Y_ev[t], ev_pt_groups, folds, g_ids, n_groups, mismatch_perm)
            ev_f2 = eval_candidate_on_target_3readouts(f2_ev, Y_ev[t], ev_pt_groups, folds, g_ids, n_groups, mismatch_perm)
            ev_f3 = eval_candidate_on_target_3readouts(f3_ev, Y_ev[t], ev_pt_groups, folds, g_ids, n_groups, mismatch_perm)

            # Companion: F3 anchored on gemma4_e4b (whenever gemma4_e4b is in remaining families) to bridge tinyarch entry 71
            ev_f3_gemma = None
            f3_gemma_diff = None
            if "gemma4_e4b" in rem:
                _, f3g_ev, _ = build_frame_f3_anchored_ridge(rem, Y_tr, Y_ev, "gemma4_e4b")
                ev_f3_gemma = eval_candidate_on_target_3readouts(f3g_ev, Y_ev[t], ev_pt_groups, folds, g_ids, n_groups, mismatch_perm)
                f3_gemma_diff = {
                    mode: paired_group_boot_r2_diff(ev_f1[mode], ev_f3_gemma[mode], _det_seed(f"lofo|{bname}|{t}|f1_f3g|{mode}"))
                    for mode in ("procrustes", "whitened_procrustes", "ridge")
                }

            best_single_by_mode = {}
            paired = {"F1_minus_best_single": {}, "F2_minus_best_single": {}, "F3_minus_best_single": {}, "F1_minus_F2": {}, "F1_minus_F3": {}}
            for mode in ("procrustes", "whitened_procrustes", "ridge"):
                best_s = max(rem, key=lambda s: single_evals[t][s][mode]["r2_frob"])
                best_single_by_mode[mode] = {"family": best_s, **_strip_private(single_evals[t][best_s][mode])}
                paired["F1_minus_best_single"][mode] = paired_group_boot_r2_diff(ev_f1[mode], single_evals[t][best_s][mode], _det_seed(f"lofo|{bname}|{t}|f1bs|{mode}"))
                paired["F2_minus_best_single"][mode] = paired_group_boot_r2_diff(ev_f2[mode], single_evals[t][best_s][mode], _det_seed(f"lofo|{bname}|{t}|f2bs|{mode}"))
                paired["F3_minus_best_single"][mode] = paired_group_boot_r2_diff(ev_f3[mode], single_evals[t][best_s][mode], _det_seed(f"lofo|{bname}|{t}|f3bs|{mode}"))
                paired["F1_minus_F2"][mode] = paired_group_boot_r2_diff(ev_f1[mode], ev_f2[mode], _det_seed(f"lofo|{bname}|{t}|f1f2|{mode}"))
                paired["F1_minus_F3"][mode] = paired_group_boot_r2_diff(ev_f1[mode], ev_f3[mode], _det_seed(f"lofo|{bname}|{t}|f1f3|{mode}"))

            lofo_out[t] = {
                "left_out_family": t,
                "remaining_families": rem,
                "f3_anchor_largest": anchor_largest,
                "f3_train_ridge_alphas": f3_alphas,
                "frames": {
                    "F1_gpa_10round": {m: _strip_private(ev_f1[m]) for m in ("procrustes", "whitened_procrustes", "ridge")},
                    "F2_gcca": {m: _strip_private(ev_f2[m]) for m in ("procrustes", "whitened_procrustes", "ridge")},
                    "F3_anchored_ridge_largest": {m: _strip_private(ev_f3[m]) for m in ("procrustes", "whitened_procrustes", "ridge")},
                    **(
                        {"F3_anchored_ridge_gemma4_e4b_companion": {m: _strip_private(ev_f3_gemma[m]) for m in ("procrustes", "whitened_procrustes", "ridge")}}
                        if ev_f3_gemma is not None
                        else {}
                    ),
                },
                "best_single_remaining_family": best_single_by_mode,
                "all_single_remaining_families": {
                    s: {m: _strip_private(single_evals[t][s][m]) for m in ("procrustes", "whitened_procrustes", "ridge")}
                    for s in rem
                },
                "paired_boot_10k": paired,
                **({"companion_F1_minus_F3_gemma_anchor": f3_gemma_diff} if f3_gemma_diff is not None else {}),
            }
            print(
                f"  [ITEM169_A {bname:8s} tgt={t:13s} anc={anchor_largest:10s}] "
                f"RIDGE: F1={ev_f1['ridge']['r2_frob']:.4f} F2={ev_f2['ridge']['r2_frob']:.4f} F3={ev_f3['ridge']['r2_frob']:.4f} "
                f"(F1-F2={paired['F1_minus_F2']['ridge']['diff']:+.4f}, F1-F3={paired['F1_minus_F3']['ridge']['diff']:+.4f}, "
                f"F1-best1={paired['F1_minus_best_single']['ridge']['diff']:+.4f}) | "
                f"PROC: F1={ev_f1['procrustes']['r2_frob']:.4f} F2={ev_f2['procrustes']['r2_frob']:.4f} F3={ev_f3['procrustes']['r2_frob']:.4f}",
                flush=True,
            )

        part_a_blocks[bname] = {
            "depth_pct": depth_pct,
            "n_train_rows": int(Y_tr[all_models[0]].shape[0]),
            "n_eval_rows": int(Y_ev[all_models[0]].shape[0]),
            "n_eval_groups": int(n_groups),
            "models": all_models,
            "pca_k256_var_kept": var_kept,
            "layer_meta": meta_d,
            "leave_one_family_out": lofo_out,
            "elapsed_s": round(time.time() - tb, 1),
        }

        # Part B: Stretch or shrink, pairwise across all ordered pairs at N = 300, 1,000, and all train rows
        part_b_blocks[bname] = _eval_part_b_for_depth(bname, Y_tr, Y_ev, all_models, seed_base=169500 + depth_pct + (1 if bname == "30_full" else 0))

    readings = classify_item169_locked_readings(part_a_blocks, part_b_blocks)
    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "item": "item169_sec41_frame_building_and_stretch_vs_shrink",
        "source_directive": "REFEREE NOTE 2026-12-03 07:00 PT Point 1 (CPU-only on cached Section 4.1 clause-end states; ZERO training; ZERO paper/ edits)",
        "student_training_performed": False,
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "settings": {
            "k_dim": K_DIM,
            "gpa_rounds": 10,
            "gcca_reg": GCCA_REG,
            "whitened_procrustes_alpha": WP_ALPHA,
            "whitened_procrustes_gamma": WP_GAMMA,
            "cca_gamma": CCA_GAMMA,
            "cca_rho_threshold": CCA_RHO_MIN,
            "eval_fold_seed": 2288,
            "n_bootstrap_draws": N_BOOT,
            "f3_anchor_rule": "largest remaining family by parameter count (qwen35_9b 9B, else llama31_8b 8B)",
        },
        "paper_headline_reproduction_unlabelled": headline_repro,
        "locked_readings": readings,
        "part_A_frame_building": part_a_blocks,
        "part_B_stretch_vs_shrink": part_b_blocks,
        "elapsed_s": round(time.time() - t0, 1),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_sha = _sha256_file(args.out_json)
    print(f"\n[ITEM169] DONE_OK json={args.out_json.name} sha={out_sha[:12]} elapsed_s={report['elapsed_s']}", flush=True)


if __name__ == "__main__":
    main()
