#!/usr/bin/env python3
"""
Exploratory Item 166 (Referee Note 2026-12-02 13:50 PT, Point 3) — ARN Predictor Test
(Inference + Small CPU Fit, ZERO Student Training).

Question:
  On ARN test items, can a small network on Gemma-4-E4B's own states (4 depths:
  30 / 50 / 70 / 85% -> L12, L20, L29, L35, matching Item 142 S4) predict the part of
  Gemma-4-31B's answer-token state that E4B lacks (31B answer-token state minus its
  prediction from E4B's state by a ridge map fitted strictly out of fold)?

Locked Reading (Referee Note 2026-12-02 13:50 PT, Point 3):
  - Report the unpredicted variance share (`sum(||r - r_hat||^2) / sum(||r - mu_r||^2)`)
    on fit (both in-sample capacity check AND 5-fold proverb-grouped OOF) and on the
    596 strict 3-story-disjoint ARN test items (1,192 AB/BA prompts), with 10,000-item
    paired bootstrap 95% CIs.
  - Reading: "teacher-state transfer cannot work here" if the unpredicted share on test
    items is at or above 0.95 (else "residual_partially_predictable_below_0p95").

Protocol & Hygiene:
  - STATUS: EXPLORATORY_UNREGISTERED (inference + small CPU fit, NO student training;
    pre-committed BEFORE running; base models ONLY per standing rule:
    `google/gemma-4-31B` and `google/gemma-4-E4B`, `bf16`, native single BOS, B=1
    unpadded forward passes).
  - ZERO ARN story/proverb text stored in git, NPZ, JSON, or logs.
  - Primary target: `g31b_postnorm` (post-final-RMSNorm state entering `lm_head` at the
    answer token `final_pos = seq_len - 1`), residualized against `e4b_postnorm` via
    proverb-grouped 5-fold OOF ridge.
  - Companions reported beside primary (same single extraction pass, zero extra GPU work):
    (1) `companion_postnorm_from_e4b_4d`: residualize `g31b_postnorm` linearly against all
        4 E4B depths `[L12, L20, L29, L35]` first, then test nonlinear 4-depth MLP;
    (2) `companion_l59_prenorm_from_e4b_l41`: pre-final-norm last-block states;
    (3) `companion_l44_late75_from_e4b_4d`: 31B late-reasoning 75% depth (`L44`);
    (4) Linear 4-depth ridge comparator & shuffled-target null control;
    (5) Mechanistic projection onto the `31B` `(w_A - w_B)` decision direction.
"""
import argparse
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

DONOR_HF_ID = "google/gemma-4-31B"
STUDENT_HF_ID = "google/gemma-4-E4B"
E4B_DEPTH_PCTS = (30, 50, 70, 85)
E4B_DEPTH_LAYERS = (12, 20, 29, 35)  # int(round(d/100 * 41)), matching I142_s4
G31B_LATE75_LAYER = 44               # int(round(0.75 * 59))
PARTITIONS = ("far_vs_near", "near_vs_far", "far_vs_far", "near_vs_near")
RIDGE_ALPHA_MULT_GRID = (1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 1e1, 3e1, 1e2, 3e2, 1e3)
MLP_SEEDS = (101, 102, 103)
LOCKED_THRESHOLD = 0.95
LOCKED_FAIL_READING = "teacher-state transfer cannot work here"
LOCKED_PASS_READING = "residual_partially_predictable_below_0p95"


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _get_lm_head_and_softcap(model):
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None and hasattr(model, "get_output_embeddings"):
        lm_head = model.get_output_embeddings()
    if lm_head is None:
        raise RuntimeError("Could not locate lm_head on model")
    softcap = None
    cfg = getattr(model, "config", None)
    if cfg is not None:
        tcfg = getattr(cfg, "text_config", None)
        for obj in (tcfg, cfg):
            if obj is not None:
                sc = getattr(obj, "final_logit_softcapping", None)
                if sc is not None and float(sc) > 0.0:
                    softcap = float(sc)
                    break
    return lm_head, softcap


def _apply_softcap(logits: torch.Tensor, softcap: float | None) -> torch.Tensor:
    if softcap is None or softcap <= 0.0:
        return logits
    return torch.tanh(logits / softcap) * softcap


def _build_proverb_grouped_folds(proverb_ids: np.ndarray, n_folds: int = 5) -> np.ndarray:
    """Assign each item index (0..N_items-1) to a fold in 0..n_folds-1 strictly by proverb_id,
    balancing item counts across folds deterministically. Returns int32 array of shape (N_items,)."""
    n_items = len(proverb_ids)
    groups: dict[int, list[int]] = {}
    for idx, pid in enumerate(proverb_ids.tolist()):
        groups.setdefault(int(pid), []).append(idx)
    # Sort groups by (-size, pid) for greedy balanced packing
    sorted_groups = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    fold_counts = [0] * n_folds
    fold_of_item = np.full(n_items, -1, dtype=np.int32)
    for _pid, idxs in sorted_groups:
        f = int(np.argmin(fold_counts))
        for idx in idxs:
            fold_of_item[idx] = f
        fold_counts[f] += len(idxs)
    assert np.all(fold_of_item >= 0)
    # Assert strict proverb disjointness across folds
    for f in range(n_folds):
        p_in = set(proverb_ids[fold_of_item == f].tolist())
        p_out = set(proverb_ids[fold_of_item != f].tolist())
        assert len(p_in & p_out) == 0, "Proverb leaked across CV folds!"
    return fold_of_item


def _item_folds_to_prompt_folds(item_folds: np.ndarray) -> np.ndarray:
    """Expand per-item folds (N_items,) to per-prompt folds (2*N_items,) where item i owns prompts (2i, 2i+1)."""
    out = np.empty(2 * len(item_folds), dtype=np.int32)
    out[0::2] = item_folds
    out[1::2] = item_folds
    return out


def _dual_ridge_fit_predict(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_ev: np.ndarray,
    alpha_mult: float,
) -> np.ndarray:
    """Exact centered ridge regression solved in dual/Woodbury form in float64.
    Scales alpha by mean squared centered norm of X_tr (trace(K)/n_tr) so the grid is dimension-invariant."""
    X_tr64 = np.asarray(X_tr, dtype=np.float64)
    Y_tr64 = np.asarray(Y_tr, dtype=np.float64)
    X_ev64 = np.asarray(X_ev, dtype=np.float64)
    mu_x = X_tr64.mean(axis=0, keepdims=True)
    mu_y = Y_tr64.mean(axis=0, keepdims=True)
    Xc_tr = X_tr64 - mu_x
    Yc_tr = Y_tr64 - mu_y
    Xc_ev = X_ev64 - mu_x

    n_tr = Xc_tr.shape[0]
    K = Xc_tr @ Xc_tr.T  # [n_tr, n_tr]
    scale = float(np.trace(K) / max(1, n_tr))
    lam = max(1e-12, float(alpha_mult) * max(1e-12, scale))
    K_reg = K + lam * np.eye(n_tr, dtype=np.float64)
    dual_w = np.linalg.solve(K_reg, Yc_tr)  # [n_tr, d_y]
    K_ev = Xc_ev @ Xc_tr.T                  # [n_ev, n_tr]
    return (K_ev @ dual_w) + mu_y


def _unpredicted_share(
    Y_true: np.ndarray,
    Y_pred: np.ndarray,
    ref_mean: np.ndarray,
) -> dict[str, float]:
    """Compute centered unpredicted variance share (1 - R^2_total), uncentered share, and mean cosine."""
    Yt = np.asarray(Y_true, dtype=np.float64)
    Yp = np.asarray(Y_pred, dtype=np.float64)
    mu = np.asarray(ref_mean, dtype=np.float64).reshape(1, -1)
    sse = float(np.sum((Yt - Yp) ** 2))
    sst_c = float(np.sum((Yt - mu) ** 2))
    sst_u = float(np.sum(Yt ** 2))
    share_c = sse / max(1e-18, sst_c)
    share_u = sse / max(1e-18, sst_u)
    n_t = np.linalg.norm(Yt, axis=1)
    n_p = np.linalg.norm(Yp, axis=1)
    valid = (n_t > 1e-12) & (n_p > 1e-12)
    if np.any(valid):
        cos_mean = float(np.mean(np.sum(Yt[valid] * Yp[valid], axis=1) / (n_t[valid] * n_p[valid])))
    else:
        cos_mean = 0.0
    return {
        "unpredicted_share": float(share_c),
        "r2_explained": float(1.0 - share_c),
        "unpredicted_share_uncentered": float(share_u),
        "mean_cosine": float(cos_mean),
        "sse": sse,
        "sst_centered": sst_c,
    }


def _bootstrap_unpredicted_share_by_item(
    R_true: np.ndarray,
    R_pred: np.ndarray,
    ref_mean: np.ndarray,
    n_boot: int = 10000,
    seed: int = 166001,
) -> dict[str, float]:
    """Item-paired bootstrap 95% CI over test items (keeping both AB and BA prompts of item i together)."""
    Rt = np.asarray(R_true, dtype=np.float64)
    Rp = np.asarray(R_pred, dtype=np.float64)
    mu = np.asarray(ref_mean, dtype=np.float64).reshape(1, -1)
    assert len(Rt) % 2 == 0
    n_items = len(Rt) // 2
    per_prompt_sse = np.sum((Rt - Rp) ** 2, axis=1)
    per_prompt_sst = np.sum((Rt - mu) ** 2, axis=1)
    item_sse = per_prompt_sse[0::2] + per_prompt_sse[1::2]
    item_sst = per_prompt_sst[0::2] + per_prompt_sst[1::2]
    pt = float(item_sse.sum() / max(1e-18, item_sst.sum()))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_items, size=(n_boot, n_items))
    boot_sse = item_sse[idx].sum(axis=1)
    boot_sst = item_sst[idx].sum(axis=1)
    shares = boot_sse / np.maximum(1e-18, boot_sst)
    lo, hi = np.quantile(shares, [0.025, 0.975])
    return {
        "point": round(pt, 6),
        "ci95_lo": round(float(lo), 6),
        "ci95_hi": round(float(hi), 6),
        "n_items": int(n_items),
        "n_boot": int(n_boot),
    }


def _fit_oof_ridge_and_residuals(
    X_fit: np.ndarray,
    Y_fit: np.ndarray,
    X_test: np.ndarray,
    Y_test: np.ndarray,
    prompt_folds: np.ndarray,
    n_folds: int = 5,
) -> dict[str, Any]:
    """Select ridge alpha strictly via proverb-grouped 5-fold CV on fit items, produce strictly OOF fit
    residuals `R_fit_oof` and full-fit test residuals `R_test` (plus 5-fold-ensemble sensitivity check)."""
    cv_curve = []
    best_alpha = None
    best_share = float("inf")
    best_oof_pred = None

    mu_y_fit = np.asarray(Y_fit, dtype=np.float64).mean(axis=0, keepdims=True)
    for alpha_mult in RIDGE_ALPHA_MULT_GRID:
        oof_pred = np.empty_like(Y_fit, dtype=np.float64)
        for f in range(n_folds):
            tr = prompt_folds != f
            va = prompt_folds == f
            oof_pred[va] = _dual_ridge_fit_predict(X_fit[tr], Y_fit[tr], X_fit[va], alpha_mult)
        st = _unpredicted_share(Y_fit, oof_pred, mu_y_fit)
        cv_curve.append({"alpha_mult": float(alpha_mult), "fit_oof_unpredicted_share": round(st["unpredicted_share"], 6)})
        if st["unpredicted_share"] < best_share:
            best_share = st["unpredicted_share"]
            best_alpha = float(alpha_mult)
            best_oof_pred = oof_pred

    assert best_alpha is not None and best_oof_pred is not None
    # Test predictions from full-fit ridge at locked CV alpha
    test_pred_full = _dual_ridge_fit_predict(X_fit, Y_fit, X_test, best_alpha)
    # Sensitivity check: average of the 5 fold ridge predictors on test
    test_pred_ens = np.zeros_like(Y_test, dtype=np.float64)
    for f in range(n_folds):
        tr = prompt_folds != f
        test_pred_ens += _dual_ridge_fit_predict(X_fit[tr], Y_fit[tr], X_test, best_alpha) / float(n_folds)

    R_fit_oof = np.asarray(Y_fit, dtype=np.float64) - best_oof_pred
    R_test = np.asarray(Y_test, dtype=np.float64) - test_pred_full
    R_test_ens = np.asarray(Y_test, dtype=np.float64) - test_pred_ens

    ridge_fit_stats = _unpredicted_share(Y_fit, best_oof_pred, mu_y_fit)
    ridge_test_stats = _unpredicted_share(Y_test, test_pred_full, mu_y_fit)
    ridge_test_ens_stats = _unpredicted_share(Y_test, test_pred_ens, mu_y_fit)

    return {
        "best_alpha_mult": best_alpha,
        "cv_curve": cv_curve,
        "ridge_fit_oof_stats": ridge_fit_stats,
        "ridge_test_full_stats": ridge_test_stats,
        "ridge_test_ens_stats": ridge_test_ens_stats,
        "R_fit_oof": R_fit_oof.astype(np.float32),
        "R_test": R_test.astype(np.float32),
        "R_test_ens": R_test_ens.astype(np.float32),
        "Y_hat_fit_oof": best_oof_pred.astype(np.float32),
        "Y_hat_test_full": test_pred_full.astype(np.float32),
    }


def _standardize_4d_fit_apply(
    X_tr: np.ndarray,
    *others: np.ndarray,
) -> tuple[np.ndarray, ...]:
    """Per-depth centering and scalar RMS scaling fitted strictly on X_tr ([N, 4, D])."""
    X0 = np.asarray(X_tr, dtype=np.float32)
    mu = X0.mean(axis=0, keepdims=True)  # [1, 4, D]
    Xc = X0 - mu
    rms = np.sqrt(np.mean(Xc ** 2, axis=(0, 2), keepdims=True) + 1e-8)  # [1, 4, 1]
    res = [(Xc / rms).astype(np.float32)]
    for Xo in others:
        res.append(((np.asarray(Xo, dtype=np.float32) - mu) / rms).astype(np.float32))
    return tuple(res)


class SmallDepthResidualMLP(nn.Module):
    """Small neural network mapping E4B's 4-depth states ([B, 4, d_in]) to residual target space ([B, d_out])."""

    def __init__(self, n_depths: int, d_in: int, d_out: int, d_proj: int = 64, d_hid: int = 256, dropout: float = 0.2):
        super().__init__()
        self.n_depths = int(n_depths)
        self.depth_projs = nn.ModuleList([nn.Linear(d_in, d_proj) for _ in range(n_depths)])
        cat_dim = n_depths * d_proj
        self.net = nn.Sequential(
            nn.LayerNorm(cat_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(cat_dim, d_hid),
            nn.LayerNorm(d_hid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hid, d_out),
        )
        # Small init on final layer so early-stopped / high-regularization regime stays near zero residual
        nn.init.normal_(self.net[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x_4d: torch.Tensor) -> torch.Tensor:
        hs = [self.depth_projs[i](x_4d[:, i, :]) for i in range(self.n_depths)]
        return self.net(torch.cat(hs, dim=-1))


def _train_predict_small_mlp(
    X_tr_4d: np.ndarray,
    R_tr: np.ndarray,
    X_ev_list: list[np.ndarray],
    *,
    head_type: str,
    input_pca_k: int | None,
    weight_decay: float,
    dropout: float,
    epochs: int,
    seed: int,
    d_proj: int = 64,
    d_hid: int = 256,
    lr: float = 2e-3,
    batch_size: int = 32,
) -> list[np.ndarray]:
    """Train SmallDepthResidualMLP strictly on (X_tr_4d, R_tr) on CPU and return predictions for each matrix in X_ev_list.
    Optional `input_pca_k` projects each depth onto its top-k principal components fitted strictly on X_tr_4d."""
    torch.manual_seed(int(seed))
    np_rng = np.random.default_rng(int(seed))
    std_all = _standardize_4d_fit_apply(X_tr_4d, *X_ev_list)
    Xtr = std_all[0]
    Xevs = list(std_all[1:])

    if input_pca_k is not None:
        n_tr_p, n_depths_p, d_orig = Xtr.shape
        k_use = min(int(input_pca_k), n_tr_p - 1, d_orig)
        Xtr_red = np.empty((n_tr_p, n_depths_p, k_use), dtype=np.float32)
        Xevs_red = [np.empty((len(Xe), n_depths_p, k_use), dtype=np.float32) for Xe in Xevs]
        for di in range(n_depths_p):
            Xd = Xtr[:, di, :].astype(np.float64)
            _u, _s, vt = np.linalg.svd(Xd, full_matrices=False)
            V = vt[:k_use].T  # [d_orig, k_use]
            Ztr = Xd @ V
            sc = float(np.sqrt(np.mean(Ztr ** 2) + 1e-8))
            Xtr_red[:, di, :] = (Ztr / sc).astype(np.float32)
            for ei, Xe in enumerate(Xevs):
                Xevs_red[ei][:, di, :] = ((Xe[:, di, :].astype(np.float64) @ V) / sc).astype(np.float32)
        Xtr = Xtr_red
        Xevs = Xevs_red

    R_tr64 = np.asarray(R_tr, dtype=np.float64)
    mu_r = R_tr64.mean(axis=0, keepdims=True)
    Rc = R_tr64 - mu_r
    rms_r = float(np.sqrt(np.mean(Rc ** 2) + 1e-12))

    if head_type == "train_svd_basis":
        # Exact lossless training-fold SVD subspace (rank <= n_tr)
        _U, _S, Vt = np.linalg.svd(Rc, full_matrices=False)
        V_basis = Vt.astype(np.float64)  # [k, d_y]
        Y_target = ((Rc @ V_basis.T) / rms_r).astype(np.float32)
        d_out = int(V_basis.shape[0])
    elif head_type == "direct_5376":
        V_basis = None
        Y_target = (Rc / rms_r).astype(np.float32)
        d_out = int(Rc.shape[1])
    else:
        raise ValueError(f"Unknown head_type={head_type}")

    n_tr, n_depths, d_in = Xtr.shape
    model = SmallDepthResidualMLP(
        n_depths=n_depths,
        d_in=d_in,
        d_out=d_out,
        d_proj=d_proj,
        d_hid=d_hid,
        dropout=dropout,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    Xtr_t = torch.from_numpy(Xtr)
    Ytr_t = torch.from_numpy(Y_target)

    model.train()
    for _ep in range(epochs):
        perm = np_rng.permutation(n_tr)
        for i0 in range(0, n_tr, batch_size):
            ii = perm[i0 : i0 + batch_size]
            xb = Xtr_t[ii]
            yb = Ytr_t[ii]
            pred = model(xb)
            loss = torch.mean((pred - yb) ** 2)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    model.eval()
    outs = []
    with torch.no_grad():
        for Xev in Xevs:
            yp = model(torch.from_numpy(Xev)).numpy().astype(np.float64)
            if V_basis is not None:
                rp = (yp * rms_r) @ V_basis + mu_r
            else:
                rp = (yp * rms_r) + mu_r
            outs.append(rp.astype(np.float32))
    return outs


def _evaluate_one_target_spec(
    spec_name: str,
    X_lin_fit: np.ndarray,
    X_lin_test: np.ndarray,
    Y_fit: np.ndarray,
    Y_test: np.ndarray,
    X_4d_fit: np.ndarray,
    X_4d_test: np.ndarray,
    prompt_folds: np.ndarray,
    *,
    w_ab_unit: np.ndarray | None = None,
    mlp_grid: list[tuple[str, int | None, float, float, int]] | None = None,
    seeds: tuple[int, ...] = MLP_SEEDS,
    n_boot: int = 10000,
    n_folds: int = 5,
    d_proj: int = 64,
    d_hid: int = 256,
) -> dict[str, Any]:
    """Full leak-free OOF ridge + small 4-depth MLP + linear 4-depth comparator + shuffled-target control."""
    t0 = time.time()
    ridge = _fit_oof_ridge_and_residuals(X_lin_fit, Y_fit, X_lin_test, Y_test, prompt_folds, n_folds=n_folds)
    R_fit = ridge["R_fit_oof"]
    R_test = ridge["R_test"]
    R_test_ens = ridge["R_test_ens"]
    mu_r_fit = R_fit.astype(np.float64).mean(axis=0, keepdims=True)

    # Linear 4-depth ridge comparator on R (checks whether linear 4-depth predicts anything beyond X_lin)
    X_4d_fit_flat = X_4d_fit.reshape(len(X_4d_fit), -1)
    X_4d_test_flat = X_4d_test.reshape(len(X_4d_test), -1)
    lin4d_on_R = _fit_oof_ridge_and_residuals(X_4d_fit_flat, R_fit, X_4d_test_flat, R_test, prompt_folds, n_folds=n_folds)
    lin4d_test_boot = _bootstrap_unpredicted_share_by_item(R_test, lin4d_on_R["Y_hat_test_full"], mu_r_fit, n_boot=n_boot, seed=166101)

    if mlp_grid is None:
        mlp_grid = [
            ("train_svd_basis", 32, 1e-2, 0.2, 60),
            ("train_svd_basis", 32, 3e-1, 0.4, 60),
            ("train_svd_basis", 128, 1e-1, 0.3, 60),
            ("train_svd_basis", 128, 3e-1, 0.4, 60),
            ("train_svd_basis", None, 3e-1, 0.4, 60),
            ("direct_5376", 32, 1e-1, 0.3, 60),
            ("direct_5376", 128, 3e-1, 0.4, 60),
        ]

    # Select MLP hyperparameters strictly on 5-fold proverb-grouped fit OOF (seed=seeds[0], ZERO test peeking!)
    grid_results = []
    best_cfg = None
    best_oof_share = float("inf")
    for head_type, pca_k, wd, drop, ep in mlp_grid:
        oof_pred = np.empty_like(R_fit, dtype=np.float32)
        for f in range(n_folds):
            tr = prompt_folds != f
            va = prompt_folds == f
            [pred_va] = _train_predict_small_mlp(
                X_4d_fit[tr],
                R_fit[tr],
                [X_4d_fit[va]],
                head_type=head_type,
                input_pca_k=pca_k,
                weight_decay=wd,
                dropout=drop,
                epochs=ep,
                seed=seeds[0] + f,
                d_proj=d_proj,
                d_hid=d_hid,
            )
            oof_pred[va] = pred_va
        st_oof = _unpredicted_share(R_fit, oof_pred, mu_r_fit)
        rec = {
            "head_type": head_type,
            "input_pca_k": pca_k,
            "weight_decay": wd,
            "dropout": drop,
            "epochs": ep,
            "fit_oof_unpredicted_share": round(st_oof["unpredicted_share"], 6),
            "fit_oof_mean_cosine": round(st_oof["mean_cosine"], 6),
        }
        grid_results.append(rec)
        if st_oof["unpredicted_share"] < best_oof_share:
            best_oof_share = st_oof["unpredicted_share"]
            best_cfg = (head_type, pca_k, wd, drop, ep)

    assert best_cfg is not None
    sel_head, sel_pca_k, sel_wd, sel_drop, sel_ep = best_cfg

    # Multi-seed evaluation of locked CV-selected MLP on fit (in-sample + OOF) and test
    fit_insample_shares = []
    fit_oof_shares = []
    test_shares = []
    test_ens_shares = []
    test_preds_per_seed = []
    fit_oof_preds_per_seed = []
    fit_insample_preds_per_seed = []
    test_fold_ens_preds_per_seed = []

    for s in seeds:
        # 5-fold OOF fit + fold-ensemble test
        oof_p = np.empty_like(R_fit, dtype=np.float32)
        fold_test_p = np.zeros_like(R_test, dtype=np.float64)
        for f in range(n_folds):
            tr = prompt_folds != f
            va = prompt_folds == f
            pred_va, pred_te = _train_predict_small_mlp(
                X_4d_fit[tr],
                R_fit[tr],
                [X_4d_fit[va], X_4d_test],
                head_type=sel_head,
                input_pca_k=sel_pca_k,
                weight_decay=sel_wd,
                dropout=sel_drop,
                epochs=sel_ep,
                seed=s * 10 + f,
                d_proj=d_proj,
                d_hid=d_hid,
            )
            oof_p[va] = pred_va
            fold_test_p += pred_te.astype(np.float64) / float(n_folds)

        # Full-fit model evaluated on fit (in-sample capacity check) and strict test
        pred_fit_in, pred_test_full = _train_predict_small_mlp(
            X_4d_fit,
            R_fit,
            [X_4d_fit, X_4d_test],
            head_type=sel_head,
            input_pca_k=sel_pca_k,
            weight_decay=sel_wd,
            dropout=sel_drop,
            epochs=sel_ep,
            seed=s * 100 + 7,
            d_proj=d_proj,
            d_hid=d_hid,
        )
        fit_insample_shares.append(_unpredicted_share(R_fit, pred_fit_in, mu_r_fit)["unpredicted_share"])
        fit_oof_shares.append(_unpredicted_share(R_fit, oof_p, mu_r_fit)["unpredicted_share"])
        test_shares.append(_unpredicted_share(R_test, pred_test_full, mu_r_fit)["unpredicted_share"])
        test_ens_shares.append(_unpredicted_share(R_test_ens, fold_test_p, mu_r_fit)["unpredicted_share"])
        fit_insample_preds_per_seed.append(pred_fit_in)
        fit_oof_preds_per_seed.append(oof_p)
        test_preds_per_seed.append(pred_test_full)
        test_fold_ens_preds_per_seed.append(fold_test_p.astype(np.float32))

    # Seed-averaged predictions (variance-reduced primary point estimate)
    fit_in_avg = np.mean(fit_insample_preds_per_seed, axis=0)
    fit_oof_avg = np.mean(fit_oof_preds_per_seed, axis=0)
    test_avg = np.mean(test_preds_per_seed, axis=0)
    test_fold_ens_avg = np.mean(test_fold_ens_preds_per_seed, axis=0)

    st_fit_in_avg = _unpredicted_share(R_fit, fit_in_avg, mu_r_fit)
    st_fit_oof_avg = _unpredicted_share(R_fit, fit_oof_avg, mu_r_fit)
    st_test_avg = _unpredicted_share(R_test, test_avg, mu_r_fit)
    st_test_fold_ens = _unpredicted_share(R_test_ens, test_fold_ens_avg, mu_r_fit)
    boot_test_avg = _bootstrap_unpredicted_share_by_item(R_test, test_avg, mu_r_fit, n_boot=n_boot, seed=166201)
    boot_fit_oof_avg = _bootstrap_unpredicted_share_by_item(R_fit, fit_oof_avg, mu_r_fit, n_boot=n_boot, seed=166202)

    # Shuffled-target null control (derangement across fit items, keeping AB/BA paired!)
    n_fit_items = len(R_fit) // 2
    rng_s = np.random.default_rng(166999)
    perm_i = rng_s.permutation(n_fit_items)
    for ii in range(n_fit_items):
        if perm_i[ii] == ii:
            nxt = (ii + 1) % n_fit_items
            perm_i[ii], perm_i[nxt] = perm_i[nxt], perm_i[ii]
    perm_p = np.empty(2 * n_fit_items, dtype=np.int64)
    perm_p[0::2] = 2 * perm_i
    perm_p[1::2] = 2 * perm_i + 1
    R_fit_shuf = R_fit[perm_p]
    shuf_test_preds = []
    for s in seeds:
        [sp] = _train_predict_small_mlp(
            X_4d_fit,
            R_fit_shuf,
            [X_4d_test],
            head_type=sel_head,
            input_pca_k=sel_pca_k,
            weight_decay=sel_wd,
            dropout=sel_drop,
            epochs=sel_ep,
            seed=s * 100 + 9,
            d_proj=d_proj,
            d_hid=d_hid,
        )
        shuf_test_preds.append(sp)
    shuf_test_avg = np.mean(shuf_test_preds, axis=0)
    st_shuf_test = _unpredicted_share(R_test, shuf_test_avg, mu_r_fit)

    # Optional decision-direction projection check along w_ab_unit
    decision_dir = None
    if w_ab_unit is not None:
        w = np.asarray(w_ab_unit, dtype=np.float64).reshape(-1, 1)
        r_fit_d = R_fit.astype(np.float64) @ w
        r_test_d = R_test.astype(np.float64) @ w
        p_fit_oof_d = fit_oof_avg.astype(np.float64) @ w
        p_test_d = test_avg.astype(np.float64) @ w
        mu_d = r_fit_d.mean(axis=0, keepdims=True)
        decision_dir = {
            "fit_oof_unpredicted_share_wAB": round(_unpredicted_share(r_fit_d, p_fit_oof_d, mu_d)["unpredicted_share"], 6),
            "test_unpredicted_share_wAB": round(_unpredicted_share(r_test_d, p_test_d, mu_d)["unpredicted_share"], 6),
            "test_corr_wAB": round(float(np.corrcoef(r_test_d[:, 0], p_test_d[:, 0])[0, 1]), 6)
            if np.std(p_test_d[:, 0]) > 1e-12
            else 0.0,
        }

    # Primary locked reading on mean per-seed test unpredicted share AND seed-averaged test prediction
    mean_seed_test_share = float(np.mean(test_shares))
    seed_avg_test_share = float(st_test_avg["unpredicted_share"])
    reading_seed_avg = LOCKED_FAIL_READING if seed_avg_test_share >= LOCKED_THRESHOLD else LOCKED_PASS_READING
    reading_per_seed_mean = LOCKED_FAIL_READING if mean_seed_test_share >= LOCKED_THRESHOLD else LOCKED_PASS_READING

    return {
        "spec_name": spec_name,
        "elapsed_s": round(time.time() - t0, 2),
        "linear_ridge_baseline": {
            "best_alpha_mult": ridge["best_alpha_mult"],
            "fit_oof_unpredicted_share": round(ridge["ridge_fit_oof_stats"]["unpredicted_share"], 6),
            "fit_oof_r2_explained": round(ridge["ridge_fit_oof_stats"]["r2_explained"], 6),
            "test_full_unpredicted_share": round(ridge["ridge_test_full_stats"]["unpredicted_share"], 6),
            "test_full_r2_explained": round(ridge["ridge_test_full_stats"]["r2_explained"], 6),
            "test_fold_ens_unpredicted_share": round(ridge["ridge_test_ens_stats"]["unpredicted_share"], 6),
            "cv_curve": ridge["cv_curve"],
        },
        "linear_4depth_ridge_on_residual": {
            "best_alpha_mult": lin4d_on_R["best_alpha_mult"],
            "fit_oof_unpredicted_share": round(lin4d_on_R["ridge_fit_oof_stats"]["unpredicted_share"], 6),
            "test_full_unpredicted_share": round(lin4d_on_R["ridge_test_full_stats"]["unpredicted_share"], 6),
            "test_full_ci95": lin4d_test_boot,
        },
        "mlp_cv_selection": {
            "selected_cfg": {"head_type": sel_head, "input_pca_k": sel_pca_k, "weight_decay": sel_wd, "dropout": sel_drop, "epochs": sel_ep},
            "grid_fit_oof_results": grid_results,
        },
        "small_mlp_on_e4b_4depths": {
            "seeds": list(seeds),
            "fit_insample_unpredicted_share_per_seed": [round(x, 6) for x in fit_insample_shares],
            "fit_insample_unpredicted_share_seed_avg_pred": round(st_fit_in_avg["unpredicted_share"], 6),
            "fit_oof_unpredicted_share_per_seed": [round(x, 6) for x in fit_oof_shares],
            "fit_oof_unpredicted_share_per_seed_mean": round(float(np.mean(fit_oof_shares)), 6),
            "fit_oof_unpredicted_share_seed_avg_pred": round(st_fit_oof_avg["unpredicted_share"], 6),
            "fit_oof_seed_avg_ci95": boot_fit_oof_avg,
            "test_unpredicted_share_per_seed": [round(x, 6) for x in test_shares],
            "test_unpredicted_share_per_seed_mean": round(mean_seed_test_share, 6),
            "test_unpredicted_share_seed_avg_pred": round(seed_avg_test_share, 6),
            "test_unpredicted_share_uncentered_seed_avg_pred": round(st_test_avg["unpredicted_share_uncentered"], 6),
            "test_r2_explained_seed_avg_pred": round(st_test_avg["r2_explained"], 6),
            "test_mean_cosine_seed_avg_pred": round(st_test_avg["mean_cosine"], 6),
            "test_seed_avg_ci95": boot_test_avg,
            "test_fold_ens_unpredicted_share_per_seed": [round(x, 6) for x in test_ens_shares],
            "test_fold_ens_unpredicted_share_seed_avg_pred": round(st_test_fold_ens["unpredicted_share"], 6),
        },
        "shuffled_target_control": {
            "test_unpredicted_share_seed_avg_pred": round(st_shuf_test["unpredicted_share"], 6),
            "test_mean_cosine_seed_avg_pred": round(st_shuf_test["mean_cosine"], 6),
        },
        "decision_direction_wAB": decision_dir,
        "locked_reading_threshold": LOCKED_THRESHOLD,
        "locked_reading_seed_avg_pred": reading_seed_avg,
        "locked_reading_per_seed_mean": reading_per_seed_mean,
    }


def _extract_mode(args) -> None:
    """GPU inference ONLY (ZERO training): extract Gemma-4-31B & Gemma-4-E4B base answer-token states on ARN fit + test."""
    import extract_partb_108_109_110_111_113b_cuda as PB
    import run_exploratory_item156_working_out_relay_cuda as I156
    import run_exploratory_item162_copy_base_teacher_answers_cuda as I162

    assert torch.cuda.is_available(), "CUDA required for --mode extract"
    dev = torch.device("cuda")
    t0 = time.time()
    hf_token = os.environ.get("HF_TOKEN") or None

    rows = I162._load_arn_rows_with_proverb(args.arn_csv)
    fit_idx, test_idx, split_meta = I156.build_strict_3story_disjoint_arn_split(rows)
    assert len(fit_idx) == 268 and len(test_idx) == 596, f"Unexpected split sizes: {len(fit_idx)}, {len(test_idx)}"

    # Numeric proverb IDs (zero text saved)
    prov_to_id: dict[str, int] = {}
    def _encode_meta(idxs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pids = np.empty(len(idxs), dtype=np.int32)
        cids = np.empty(len(idxs), dtype=np.int32)
        for j, ri in enumerate(idxs.tolist()):
            pv = rows[ri]["proverb"].strip().lower()
            if pv not in prov_to_id:
                prov_to_id[pv] = len(prov_to_id)
            pids[j] = prov_to_id[pv]
            cids[j] = PARTITIONS.index(rows[ri]["category"])
        return pids, cids

    fit_prov_ids, fit_cat_ids = _encode_meta(fit_idx)
    test_prov_ids, test_cat_ids = _encode_meta(test_idx)
    assert len(set(fit_prov_ids.tolist()) & set(test_prov_ids.tolist())) == 0

    def _build_prompt_ids(tok, idxs: np.ndarray) -> list[list[int]]:
        out = []
        for ri in idxs.tolist():
            r = rows[ri]
            for ca, cb in ((r["analogy"], r["distractor"]), (r["distractor"], r["analogy"])):
                ptxt, cs, ce = I156._make_prompt_with_spans(r["query"], ca, cb)
                ids, _pos = I156._prepare_prompt_and_option_positions(tok, ptxt, cs, ce, exact_all_opt_tokens=True, nl_prefix=False)
                out.append(ids)
        return out

    def _run_model_extract(hf_id: str, capture_layers: list[int], tag: str) -> dict[str, Any]:
        tm = time.time()
        print(f"[ITEM166_EXT] Loading {hf_id} ({tag}) ...", flush=True)
        model, tok, rev_sha = PB._load_model_bf16(hf_id, hf_token)
        layers, _emb = PB._find_decoder_layers_and_embed(model)
        lm_head, softcap = _get_lm_head_and_softcap(model)
        tok_A, tok_B = PB._resolve_ab_token_ids(tok)
        assert tok_A != tok_B

        fit_prompts = _build_prompt_ids(tok, fit_idx)
        test_prompts = _build_prompt_ids(tok, test_idx)
        all_prompts = fit_prompts + test_prompts
        n_fit_p = len(fit_prompts)
        n_all = len(all_prompts)

        # Verify post-norm + lm_head + softcap matches full model forward on prompt 0
        with torch.inference_mode():
            inp0 = torch.tensor([all_prompts[0]], dtype=torch.long, device=dev)
            att0 = torch.ones_like(inp0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                full_lg0 = model(input_ids=inp0, attention_mask=att0, use_cache=False).logits[0, -1].float()
                bb0 = PB._forward_hidden_only(model, inp0, att0)
                h0 = (bb0.last_hidden_state if hasattr(bb0, "last_hidden_state") else bb0[0])[0, -1].float()
                w_lm = lm_head.weight.detach().float()
                b_lm = lm_head.bias.detach().float() if getattr(lm_head, "bias", None) is not None else None
                rec_lg0 = h0 @ w_lm.T + (b_lm if b_lm is not None else 0.0)
                rec_lg0 = _apply_softcap(rec_lg0, softcap)
            parity_max_err = float(torch.max(torch.abs(full_lg0 - rec_lg0)).item())
            parity_ab_err = float(abs((full_lg0[tok_A] - full_lg0[tok_B]).item() - (rec_lg0[tok_A] - rec_lg0[tok_B]).item()))
            assert parity_ab_err < 0.05, f"Logit parity failed on {tag}: ab_err={parity_ab_err}"
            d_model = int(h0.shape[-1])
            w_A = lm_head.weight[tok_A].detach().float()
            w_B = lm_head.weight[tok_B].detach().float()
            b_A = float(lm_head.bias[tok_A].detach().float().item()) if getattr(lm_head, "bias", None) is not None else 0.0
            b_B = float(lm_head.bias[tok_B].detach().float().item()) if getattr(lm_head, "bias", None) is not None else 0.0
            w_ab_vec = (w_A - w_B).cpu().numpy().astype(np.float32)
            w_ab_unit = (w_ab_vec / max(1e-12, float(np.linalg.norm(w_ab_vec)))).astype(np.float32)
            del inp0, att0, full_lg0, bb0, h0, w_lm, b_lm, rec_lg0
        print(
            f"[ITEM166_EXT:{tag}] n_layers={len(layers)} d_model={d_model} softcap={softcap} "
            f"parity_max_err={parity_max_err:.5f} parity_ab_err={parity_ab_err:.6f} n_prompts={n_all}",
            flush=True,
        )

        postnorm_all = np.empty((n_all, d_model), dtype=np.float16)
        layer_all = {li: np.empty((n_all, d_model), dtype=np.float16) for li in capture_layers}
        diffs_all = np.empty(n_all, dtype=np.float32)

        cap: dict[int, torch.Tensor] = {}
        hooks = [
            layers[li].register_forward_hook(
                lambda _m, _i, o, idx=li: cap.__setitem__(idx, (o[0] if isinstance(o, tuple) else o).detach())
            )
            for li in capture_layers
        ]
        try:
            with torch.inference_mode():
                for pi, ids in enumerate(all_prompts):
                    cap.clear()
                    inp = torch.tensor([ids], dtype=torch.long, device=dev)
                    att = torch.ones_like(inp)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        bb = PB._forward_hidden_only(model, inp, att)
                    h_last = (bb.last_hidden_state if hasattr(bb, "last_hidden_state") else bb[0])[0, -1]
                    h_f = h_last.float()
                    lg_A = float((h_f @ w_A).item() + b_A)
                    lg_B = float((h_f @ w_B).item() + b_B)
                    if softcap is not None and softcap > 0.0:
                        lg_A = math.tanh(lg_A / softcap) * softcap
                        lg_B = math.tanh(lg_B / softcap) * softcap
                    diffs_all[pi] = float(lg_A - lg_B)
                    postnorm_all[pi] = h_last.to(torch.float16).cpu().numpy()
                    for li in capture_layers:
                        layer_all[li][pi] = cap[li][0, -1].to(torch.float16).cpu().numpy()
                    cap.clear()
                    del inp, att, bb
                    if (pi + 1) % 300 == 0 or (pi + 1) == n_all:
                        print(f"  [ITEM166_EXT:{tag}] {pi+1}/{n_all} ({time.time()-tm:.1f}s)", flush=True)
        finally:
            for hk in hooks:
                hk.remove()

        del model, layers, lm_head, w_A, w_B
        gc.collect()
        torch.cuda.empty_cache()

        return {
            "rev_sha": rev_sha,
            "softcap": float(softcap or 0.0),
            "parity_max_err": parity_max_err,
            "parity_ab_err": parity_ab_err,
            "w_ab_unit": w_ab_unit,
            "fit_postnorm": postnorm_all[:n_fit_p],
            "test_postnorm": postnorm_all[n_fit_p:],
            "fit_layers": {li: arr[:n_fit_p] for li, arr in layer_all.items()},
            "test_layers": {li: arr[n_fit_p:] for li, arr in layer_all.items()},
            "fit_diffs": diffs_all[:n_fit_p],
            "test_diffs": diffs_all[n_fit_p:],
        }

    g31b = _run_model_extract(DONOR_HF_ID, [G31B_LATE75_LAYER, 59], "gemma4_31b_base")
    e4b = _run_model_extract(STUDENT_HF_ID, list(E4B_DEPTH_LAYERS) + [41], "gemma4_e4b_base")

    e4b_fit_4d = np.stack([e4b["fit_layers"][li] for li in E4B_DEPTH_LAYERS], axis=1)    # [536, 4, 2560]
    e4b_test_4d = np.stack([e4b["test_layers"][li] for li in E4B_DEPTH_LAYERS], axis=1)  # [1192, 4, 2560]

    args.states_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.states_npz,
        fit_idx=fit_idx.astype(np.int32),
        test_idx=test_idx.astype(np.int32),
        fit_proverb_ids=fit_prov_ids,
        test_proverb_ids=test_prov_ids,
        fit_cat_ids=fit_cat_ids,
        test_cat_ids=test_cat_ids,
        split_sha256=np.array(split_meta["split_sha256"]),
        g31b_rev_sha=np.array(g31b["rev_sha"]),
        e4b_rev_sha=np.array(e4b["rev_sha"]),
        g31b_softcap=np.array(g31b["softcap"], dtype=np.float32),
        e4b_softcap=np.array(e4b["softcap"], dtype=np.float32),
        g31b_parity_max_err=np.array(g31b["parity_max_err"], dtype=np.float32),
        e4b_parity_max_err=np.array(e4b["parity_max_err"], dtype=np.float32),
        g31b_w_ab_unit=g31b["w_ab_unit"],
        g31b_fit_postnorm=g31b["fit_postnorm"],
        g31b_test_postnorm=g31b["test_postnorm"],
        g31b_fit_l59=g31b["fit_layers"][59],
        g31b_test_l59=g31b["test_layers"][59],
        g31b_fit_l44=g31b["fit_layers"][G31B_LATE75_LAYER],
        g31b_test_l44=g31b["test_layers"][G31B_LATE75_LAYER],
        g31b_fit_diffs=g31b["fit_diffs"],
        g31b_test_diffs=g31b["test_diffs"],
        e4b_depth_layers=np.array(E4B_DEPTH_LAYERS, dtype=np.int32),
        e4b_fit_4d=e4b_fit_4d,
        e4b_test_4d=e4b_test_4d,
        e4b_fit_postnorm=e4b["fit_postnorm"],
        e4b_test_postnorm=e4b["test_postnorm"],
        e4b_fit_l41=e4b["fit_layers"][41],
        e4b_test_l41=e4b["test_layers"][41],
        e4b_fit_diffs=e4b["fit_diffs"],
        e4b_test_diffs=e4b["test_diffs"],
    )
    sha = _sha256_file(args.states_npz)
    mb = args.states_npz.stat().st_size / 1e6
    print(f"[ITEM166_EXT] DONE_OK path={args.states_npz.name} mb={mb:.2f} sha256={sha} elapsed_s={time.time()-t0:.1f}", flush=True)


def _acc_from_diffs(diffs: np.ndarray) -> dict[str, float]:
    """Order-averaged ARN accuracy (tie=0.5 headline + strict beside it + exact-tie share)."""
    d_ab = diffs[0::2]   # analogy is Option A -> positive means correct
    d_ba = -diffs[1::2]  # analogy is Option B -> negative diff means correct
    avg = 0.5 * (d_ab + d_ba)
    strict = float((avg > 0.0).mean())
    ties = float((avg == 0.0).mean())
    tie_half = float((avg > 0.0).mean() + 0.5 * (avg == 0.0).mean())
    return {
        "order_avg_acc_tie0p5": round(tie_half, 5),
        "order_avg_acc_strict": round(strict, 5),
        "exact_tie_share": round(ties, 5),
    }


def _fit_mode(args) -> None:
    """Strictly CPU fit: OOF ridge residual + small 4-depth MLP + controls + locked reading JSON."""
    t0 = time.time()
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 4)))
    z = np.load(args.states_npz, allow_pickle=False)
    states_sha = _sha256_file(args.states_npz)

    fit_prov_ids = z["fit_proverb_ids"]
    item_folds = _build_proverb_grouped_folds(fit_prov_ids, n_folds=5)
    prompt_folds = _item_folds_to_prompt_folds(item_folds)

    e4b_fit_4d = z["e4b_fit_4d"].astype(np.float32)
    e4b_test_4d = z["e4b_test_4d"].astype(np.float32)
    e4b_fit_4d_flat = e4b_fit_4d.reshape(len(e4b_fit_4d), -1)
    e4b_test_4d_flat = e4b_test_4d.reshape(len(e4b_test_4d), -1)
    w_ab_unit = z["g31b_w_ab_unit"].astype(np.float32)

    specs = [
        (
            "primary_postnorm_from_e4b_postnorm",
            z["e4b_fit_postnorm"].astype(np.float32),
            z["e4b_test_postnorm"].astype(np.float32),
            z["g31b_fit_postnorm"].astype(np.float32),
            z["g31b_test_postnorm"].astype(np.float32),
            w_ab_unit,
        ),
        (
            "companion_postnorm_from_e4b_4d",
            e4b_fit_4d_flat,
            e4b_test_4d_flat,
            z["g31b_fit_postnorm"].astype(np.float32),
            z["g31b_test_postnorm"].astype(np.float32),
            w_ab_unit,
        ),
        (
            "companion_l59_prenorm_from_e4b_l41",
            z["e4b_fit_l41"].astype(np.float32),
            z["e4b_test_l41"].astype(np.float32),
            z["g31b_fit_l59"].astype(np.float32),
            z["g31b_test_l59"].astype(np.float32),
            None,
        ),
        (
            "companion_l44_late75_from_e4b_4d",
            e4b_fit_4d_flat,
            e4b_test_4d_flat,
            z["g31b_fit_l44"].astype(np.float32),
            z["g31b_test_l44"].astype(np.float32),
            None,
        ),
    ]

    results = {}
    for sname, xl_tr, xl_te, y_tr, y_te, w_u in specs:
        print(f"[ITEM166_FIT] Running {sname} ...", flush=True)
        res = _evaluate_one_target_spec(
            sname,
            xl_tr,
            xl_te,
            y_tr,
            y_te,
            e4b_fit_4d,
            e4b_test_4d,
            prompt_folds,
            w_ab_unit=w_u,
        )
        results[sname] = res
        mlp = res["small_mlp_on_e4b_4depths"]
        print(
            f"  [ITEM166_FIT:{sname}] ridge_test_unpred={res['linear_ridge_baseline']['test_full_unpredicted_share']:.5f} | "
            f"mlp fit_in={mlp['fit_insample_unpredicted_share_seed_avg_pred']:.5f} "
            f"fit_oof={mlp['fit_oof_unpredicted_share_seed_avg_pred']:.5f} "
            f"test={mlp['test_unpredicted_share_seed_avg_pred']:.5f} "
            f"[{mlp['test_seed_avg_ci95']['ci95_lo']:.5f}, {mlp['test_seed_avg_ci95']['ci95_hi']:.5f}] | "
            f"shuf={res['shuffled_target_control']['test_unpredicted_share_seed_avg_pred']:.5f} | "
            f"reading={res['locked_reading_seed_avg_pred']}",
            flush=True,
        )

    prim = results["primary_postnorm_from_e4b_postnorm"]
    comp4d = results["companion_postnorm_from_e4b_4d"]

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "source_directive": "REFEREE NOTE, 2026-12-02 13:50 PT, Point 3 (ARN Predictor Test)",
        "student_training_performed": False,
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "states_npz_name": args.states_npz.name,
        "states_npz_sha256": states_sha,
        "models": {
            "teacher": {"hf_id": DONOR_HF_ID, "rev_sha": str(z["g31b_rev_sha"]), "softcap": float(z["g31b_softcap"]), "parity_max_err": float(z["g31b_parity_max_err"])},
            "student": {"hf_id": STUDENT_HF_ID, "rev_sha": str(z["e4b_rev_sha"]), "softcap": float(z["e4b_softcap"]), "parity_max_err": float(z["e4b_parity_max_err"]), "e4b_4_depths_pct": list(E4B_DEPTH_PCTS), "e4b_4_depths_layers": list(E4B_DEPTH_LAYERS)},
        },
        "split": {
            "n_fit_items": int(len(z["fit_idx"])),
            "n_fit_prompts_ab_ba": int(len(e4b_fit_4d)),
            "n_test_items": int(len(z["test_idx"])),
            "n_test_prompts_ab_ba": int(len(e4b_test_4d)),
            "split_sha256": str(z["split_sha256"]),
            "cv_folds_proverb_grouped": 5,
            "fold_item_counts": [int((item_folds == f).sum()) for f in range(5)],
        },
        "behavioral_sanity_zero_shot_arn": {
            "gemma4_31b_base_fit_268": _acc_from_diffs(z["g31b_fit_diffs"]),
            "gemma4_31b_base_test_596": _acc_from_diffs(z["g31b_test_diffs"]),
            "gemma4_e4b_base_fit_268": _acc_from_diffs(z["e4b_fit_diffs"]),
            "gemma4_e4b_base_test_596": _acc_from_diffs(z["e4b_test_diffs"]),
        },
        "headline": {
            "primary_spec": "primary_postnorm_from_e4b_postnorm",
            "primary_fit_insample_unpredicted_share": prim["small_mlp_on_e4b_4depths"]["fit_insample_unpredicted_share_seed_avg_pred"],
            "primary_fit_oof_unpredicted_share": prim["small_mlp_on_e4b_4depths"]["fit_oof_unpredicted_share_seed_avg_pred"],
            "primary_test_unpredicted_share": prim["small_mlp_on_e4b_4depths"]["test_unpredicted_share_seed_avg_pred"],
            "primary_test_unpredicted_share_ci95": prim["small_mlp_on_e4b_4depths"]["test_seed_avg_ci95"],
            "primary_locked_reading": prim["locked_reading_seed_avg_pred"],
            "companion_4d_ridge_residual_test_unpredicted_share": comp4d["small_mlp_on_e4b_4depths"]["test_unpredicted_share_seed_avg_pred"],
            "companion_4d_ridge_residual_locked_reading": comp4d["locked_reading_seed_avg_pred"],
        },
        "specs": results,
        "elapsed_s": round(time.time() - t0, 2),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_sha = _sha256_file(args.out_json)
    print(f"[ITEM166_FIT] WROTE {args.out_json.name} sha256={out_sha} elapsed_s={report['elapsed_s']}", flush=True)


def _run_self_test() -> None:
    """Strictly synthetic self-test verifying BOTH predictable (<0.35) and unpredictable (>=0.95) regimes."""
    t0 = time.time()
    rng = np.random.default_rng(166000)
    n_fit_items, n_test_items = 200, 140
    n_fit_p, n_test_p = 2 * n_fit_items, 2 * n_test_items
    d_e4b, d_31b = 48, 32

    fit_provs = np.repeat(np.arange(50, dtype=np.int32), 4)  # 50 proverbs x 4 items
    item_folds = _build_proverb_grouped_folds(fit_provs, n_folds=5)
    prompt_folds = _item_folds_to_prompt_folds(item_folds)

    # Low-rank manifold + small isotropic noise (realistic LLM hidden state geometry)
    U_lat = rng.normal(size=(4, 6, d_e4b)).astype(np.float32)
    Z_fit = rng.normal(size=(n_fit_p, 4, 6)).astype(np.float32)
    Z_test = rng.normal(size=(n_test_p, 4, 6)).astype(np.float32)
    X_4d_fit = np.einsum("nid,idk->nik", Z_fit, U_lat) + rng.normal(scale=0.1, size=(n_fit_p, 4, d_e4b)).astype(np.float32)
    X_4d_test = np.einsum("nid,idk->nik", Z_test, U_lat) + rng.normal(scale=0.1, size=(n_test_p, 4, d_e4b)).astype(np.float32)
    X_lin_fit = X_4d_fit[:, 3, :].copy()
    X_lin_test = X_4d_test[:, 3, :].copy()

    W_lin = rng.normal(scale=0.3, size=(d_e4b, d_31b)).astype(np.float32)
    W_nl = rng.normal(scale=0.8, size=(3, d_31b)).astype(np.float32)
    # Case A: Even nonlinear function |z| of depths 0 & 1 latent factors -> zero linear corr, cleanly learnable by MLP!
    s_fit = Z_fit[:, 0, :3] + Z_fit[:, 1, :3]
    s_test = Z_test[:, 0, :3] + Z_test[:, 1, :3]
    nl_fit = (np.abs(s_fit) - np.mean(np.abs(s_fit), axis=0, keepdims=True)) @ W_nl
    nl_test = (np.abs(s_test) - np.mean(np.abs(s_fit), axis=0, keepdims=True)) @ W_nl
    Y_fit_A = X_lin_fit @ W_lin + 4.0 * nl_fit + rng.normal(scale=0.05, size=(n_fit_p, d_31b)).astype(np.float32)
    Y_test_A = X_lin_test @ W_lin + 4.0 * nl_test + rng.normal(scale=0.05, size=(n_test_p, d_31b)).astype(np.float32)

    fast_grid = [("direct_5376", 8, 1e-2, 0.1, 80), ("train_svd_basis", 8, 1e-2, 0.1, 80)]
    res_A = _evaluate_one_target_spec(
        "synthetic_predictable",
        X_lin_fit, X_lin_test, Y_fit_A, Y_test_A,
        X_4d_fit, X_4d_test, prompt_folds,
        mlp_grid=fast_grid, seeds=(101, 102), n_boot=500, d_proj=16, d_hid=64,
    )
    sh_A = res_A["small_mlp_on_e4b_4depths"]["test_unpredicted_share_seed_avg_pred"]
    sh_A_lin4 = res_A["linear_4depth_ridge_on_residual"]["test_full_unpredicted_share"]
    sh_A_shuf = res_A["shuffled_target_control"]["test_unpredicted_share_seed_avg_pred"]
    assert sh_A_lin4 > 0.85, f"Case A linear ridge should fail on even nonlinearity, got {sh_A_lin4:.4f}"
    assert sh_A < 0.35, f"Case A MLP should learn even nonlinearity, got {sh_A:.4f}"
    assert res_A["locked_reading_seed_avg_pred"] == LOCKED_PASS_READING
    assert sh_A_shuf > 0.95, f"Case A shuffled control should fail, got {sh_A_shuf:.4f}"

    # Case B: Pure unshared independent residual orthogonal to all 4 E4B depths
    Y_fit_B = X_lin_fit @ W_lin + rng.normal(scale=1.5, size=(n_fit_p, d_31b)).astype(np.float32)
    Y_test_B = X_lin_test @ W_lin + rng.normal(scale=1.5, size=(n_test_p, d_31b)).astype(np.float32)
    res_B = _evaluate_one_target_spec(
        "synthetic_unpredictable",
        X_lin_fit, X_lin_test, Y_fit_B, Y_test_B,
        X_4d_fit, X_4d_test, prompt_folds,
        mlp_grid=[("train_svd_basis", 8, 3e-1, 0.4, 40)], seeds=(101, 102), n_boot=500, d_proj=16, d_hid=64,
    )
    sh_B = res_B["small_mlp_on_e4b_4depths"]["test_unpredicted_share_seed_avg_pred"]
    assert sh_B >= LOCKED_THRESHOLD, f"Case B should trigger locked fail reading, got {sh_B:.4f}"
    assert res_B["locked_reading_seed_avg_pred"] == LOCKED_FAIL_READING
    print(
        f"[ITEM166_SELF_TEST] PASS elapsed_s={time.time()-t0:.2f} | "
        f"CaseA(pred)={sh_A:.4f} (lin4d={sh_A_lin4:.4f}, shuf={sh_A_shuf:.4f}, {res_A['locked_reading_seed_avg_pred']}) | "
        f"CaseB(null)={sh_B:.4f} ({res_B['locked_reading_seed_avg_pred']})",
        flush=True,
    )


def main() -> None:
    repo_root = Path(__file__).resolve().parents[5]
    ap = argparse.ArgumentParser(description="Item 166 ARN Predictor Test (extract on GPU + fit on CPU)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--mode", choices=("extract", "fit"), default="fit")
    ap.add_argument(
        "--arn-csv",
        type=Path,
        default=repo_root / "data" / "arn" / "arn_dataset.csv",
    )
    ap.add_argument(
        "--states-npz",
        type=Path,
        default=repo_root.parent / "partb_gpu_states" / "item166_arn_predictor_states_local.npz",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_item166_arn_predictor_test_report.json",
    )
    args = ap.parse_args()
    if args.self_test:
        _run_self_test()
        return
    if args.mode == "extract":
        _extract_mode(args)
    else:
        _fit_mode(args)


if __name__ == "__main__":
    main()
