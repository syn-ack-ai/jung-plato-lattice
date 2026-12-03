#!/usr/bin/env python3
"""
Exploratory Item 133 B3 — Descriptive Headroom Check (CPU ONLY).

Authority:
  - REFEREE NOTE, 2026-12-03 07:30 PT — Jung track, Point 2.
  - Descriptive ONLY: no new claims, nothing in paper/.
  - Labelled strictly "headroom check, descriptive".
  - Registered Jung-vs-control verdict stays NOT_SCORED_PARITY_GATE_FAILED.

Method:
  1. Reproduces the committed B3 neural scorecard (`prereg_item133_b3_neural_scorecard_report.json`,
     commit `807449b`, SHA-256 `d5edef4c9e23...`) to <= 1e-6 on every (read x depth_mode x base_model x
     family) cell to recover the exact per-setting accuracy vectors across the 107 identical `test_107`
     settings for both `word_only` and `fused_with_model` (weights fitted strictly on `selection_107`
     at the committed CV-selected regularizations).
  2. For both `registered_clause_end` and `exploratory_companion_word_mean` (at `selected_depth d*`
     and `fixed_d30`), fits ONE OLS line `fusion_gain = intercept + slope * word_only_acc` across the
     three non-Jung families (`benne_sheats_group`, `belbin_team`, `office_workplace`) — identical
     whether fitted across all M x 3 (base_model, non-Jung family) points or the 3 family means — and
     evaluates where `jung_figures` sits relative to that line (`residual = observed - predicted`).
  3. Reports 10,000-draw paired setting-cluster bootstrap 95% and 98.75% CIs (resampling the exact
     107 `test_107` settings jointly across all 4 families and all 7 base models so setting covariance
     is preserved) for:
       - 6-lead-base aggregate line & 7-all-base aggregate line (including optional `llama31_8b_base`)
       - Per-base-model lines (each model's own 3-non-Jung-family line, matching model-specific gain
         scales) plus model-fixed-effects common-slope residuals and pooled-line residuals
       - Direct headroom-matched contrast `jung_figures - benne_sheats_group` (baselines 0.59101 vs
         0.59127, delta -0.00026) and fraction of remaining headroom closed `gain / (1 - word_only)`
  4. Privacy Firewall: ZERO story text written to JSON, stdout, or logs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import archetype_probe_v1 as AP
import score_prereg_item133_b3_neural_cpu as S133

NON_JUNG_FAMILIES = ("benne_sheats_group", "belbin_team", "office_workplace")
ALL_FAMILIES = ("jung_figures", "benne_sheats_group", "belbin_team", "office_workplace")
LEAD_BASE_6 = S133.LEAD_BASE_6
ALL_BASE_7 = S133.LEAD_BASE_6 + (S133.OPTIONAL_7TH_BASE,)

EXPECTED_SCORECARD_SHA256 = "d5edef4c9e23170a45cbc45df76201092a4bfed045654fc0abd92f6d7f34005f"
N_BOOT = 10000
SEED_HEADROOM_BOOT = 133900


def _ols_1d(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Closed-form OLS y = intercept + slope * x."""
    xv = np.asarray(x, dtype=np.float64).ravel()
    yv = np.asarray(y, dtype=np.float64).ravel()
    xm = float(xv.mean())
    ym = float(yv.mean())
    dx = xv - xm
    denom = float(np.dot(dx, dx))
    if denom <= 1e-18:
        return ym, 0.0
    slope = float(np.dot(dx, yv - ym) / denom)
    intercept = ym - slope * xm
    return intercept, slope


def _ols_1d_batch(X: np.ndarray, Y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized OLS across B bootstrap draws.
    X: (B, K), Y: (B, K) -> intercept (B,), slope (B,)."""
    xm = X.mean(axis=1, keepdims=True)
    ym = Y.mean(axis=1, keepdims=True)
    dx = X - xm
    dy = Y - ym
    denom = np.sum(dx * dx, axis=1)
    slope = np.where(denom > 1e-18, np.sum(dx * dy, axis=1) / np.maximum(denom, 1e-18), 0.0)
    intercept = ym[:, 0] - slope * xm[:, 0]
    return intercept, slope


def _boot_stats(point: float, boot_vals: np.ndarray) -> Dict[str, Any]:
    b = np.asarray(boot_vals, dtype=np.float64)
    c95 = [round(float(np.percentile(b, 2.5)), 6), round(float(np.percentile(b, 97.5)), 6)]
    c9875 = [round(float(np.percentile(b, 0.625)), 6), round(float(np.percentile(b, 99.375)), 6)]
    p_lo = float(np.mean(b <= 0.0))
    p_hi = float(np.mean(b >= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_lo, p_hi)))
    return {
        "point": round(float(point), 6),
        "ci95": c95,
        "ci9875": c9875,
        "boot_sd": round(float(b.std(ddof=1)), 6),
        "boot_p_two_sided": round(p_two, 6),
        "ci95_excludes_zero": bool(c95[0] > 0.0 or c95[1] < 0.0),
        "ci9875_excludes_zero": bool(c9875[0] > 0.0 or c9875[1] < 0.0),
    }


def _setting_means_from_pair_scores(
    pair_scores: np.ndarray,
    pair_meta: Dict[str, Any],
) -> np.ndarray:
    """Exact per-setting one-shot top-1 accuracy vector (length n_settings), matching
    `archetype_probe_v1.py::score_b3_oneshot_pair_scores` + `cluster_bootstrap_mean`."""
    hits_p = (np.argmax(pair_scores, axis=1) == pair_meta["pair_r"]).astype(np.float64)
    n_stories = int(pair_meta["n_stories"])
    pq = pair_meta["pair_q"]
    story_acc = np.bincount(pq, weights=hits_p, minlength=n_stories) / np.maximum(
        1, np.bincount(pq, minlength=n_stories)
    )
    sc = pair_meta["setting_dense_codes"]
    n_set = int(pair_meta["n_settings"])
    set_sum = np.bincount(sc, weights=story_acc, minlength=n_set)
    set_cnt = np.bincount(sc, minlength=n_set)
    assert np.all(set_cnt == 8), f"Expected 8 roles per setting, got min={set_cnt.min()} max={set_cnt.max()}"
    return set_sum / set_cnt


def _fit_word_only_test_setting_accs(
    ctx: Dict[str, Any],
    scorecard_sample_by_fam: Dict[str, Any],
) -> Dict[str, np.ndarray]:
    """Fit exact selection_107 word-only weights at the committed `selected_word_reg` and return
    per-setting `test_107` accuracy vectors (length 107) for each family."""
    word_names = list(ctx["sel_word_scores_by_fam"][ALL_FAMILIES[0]].keys())
    out: Dict[str, np.ndarray] = {}
    for fam in ALL_FAMILIES:
        reg_w = float(scorecard_sample_by_fam[fam]["selected_word_reg"])
        Z_sel = np.stack([AP._row_zscore_2d(ctx["sel_word_scores_by_fam"][fam][k]) for k in word_names], axis=0)
        w_word = AP._fit_convex_sim_fusion_weights(Z_sel, ctx["sel_meta_by_fam"][fam]["pair_r"], l2_reg=reg_w)
        Z_te = np.stack([AP._row_zscore_2d(ctx["test_word_scores_by_fam"][fam][k]) for k in word_names], axis=0)
        S_te = np.tensordot(w_word, Z_te, axes=(0, 0))
        set_acc = _setting_means_from_pair_scores(S_te, ctx["test_meta_by_fam"][fam])
        ref_val = float(scorecard_sample_by_fam[fam]["word_only_oneshot_top1"])
        diff = abs(float(set_acc.mean()) - ref_val)
        assert diff <= 1e-6, f"Word-only parity failure on {fam}: got {set_acc.mean():.6f} vs {ref_val:.6f}"
        out[fam] = set_acc
    return out


def _fit_model_fused_test_setting_accs(
    mkey: str,
    X_all: np.ndarray,
    pca_tuple: Tuple[np.ndarray, np.ndarray, float],
    ctx: Dict[str, Any],
    committed_by_fam: Dict[str, Any],
    word_set_accs: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """Project neutral-256 PCA, fit exact selection_107 fused weights at committed `selected_plus_reg`,
    and return per-setting `test_107` fusion-gain vectors (fused - word_only, length 107)."""
    Z_all = AP.project_neutral_pca(X_all, pca_tuple)
    word_names = list(ctx["sel_word_scores_by_fam"][ALL_FAMILIES[0]].keys())
    plus_names = word_names + [f"model_{mkey}"]

    gains_by_fam: Dict[str, np.ndarray] = {}
    for fam in ALL_FAMILIES:
        s_meta = ctx["sel_meta_by_fam"][fam]
        t_meta = ctx["test_meta_by_fam"][fam]
        G_sel = AP.centered_gram(Z_all[ctx["sel_idx_by_fam"][fam]], center=True)
        G_te = AP.centered_gram(Z_all[ctx["test_idx_by_fam"][fam]], center=True)
        sc_sel = AP.compute_b3_oneshot_pair_scores(G_sel, s_meta)
        sc_te = AP.compute_b3_oneshot_pair_scores(G_te, t_meta)

        reg_p = float(committed_by_fam[fam]["selected_plus_reg"])
        sel_p = dict(ctx["sel_word_scores_by_fam"][fam], **{f"model_{mkey}": sc_sel})
        Z_sel = np.stack([AP._row_zscore_2d(sel_p[k]) for k in plus_names], axis=0)
        w_plus = AP._fit_convex_sim_fusion_weights(Z_sel, s_meta["pair_r"], l2_reg=reg_p)

        te_p = dict(ctx["test_word_scores_by_fam"][fam], **{f"model_{mkey}": sc_te})
        Z_te = np.stack([AP._row_zscore_2d(te_p[k]) for k in plus_names], axis=0)
        S_te = np.tensordot(w_plus, Z_te, axes=(0, 0))
        fused_set_acc = _setting_means_from_pair_scores(S_te, t_meta)

        ref_fused = float(committed_by_fam[fam]["fused_with_model_oneshot_top1"])
        ref_gain = float(committed_by_fam[fam]["fusion_gain"])
        gain_set = fused_set_acc - word_set_accs[fam]

        diff_f = abs(float(fused_set_acc.mean()) - ref_fused)
        diff_g = abs(float(gain_set.mean()) - ref_gain)
        assert diff_f <= 1e-6 and diff_g <= 1e-6, (
            f"Parity failure {mkey}/{fam}: fused={fused_set_acc.mean():.6f} (ref {ref_fused:.6f}), "
            f"gain={gain_set.mean():.6f} (ref {ref_gain:.6f})"
        )
        gains_by_fam[fam] = gain_set
    return gains_by_fam


def _analyze_headroom_block(
    word_set_accs: Dict[str, np.ndarray],
    gains_by_model: Dict[str, Dict[str, np.ndarray]],
    models_subset: Sequence[str],
    boot_draws: np.ndarray,
    selected_depths: Dict[str, int],
) -> Dict[str, Any]:
    """Compute aggregate single-line OLS across the 3 non-Jung families, per-model lines,
    model-fixed-effects common-slope residuals, direct jung-vs-benne contrast, and relative
    headroom closed, all with exact paired setting-cluster bootstrap CIs."""
    M = len(models_subset)
    n_boot = boot_draws.shape[0]

    # Point & bootstrap arrays for word_only baseline: shape (B,) per family
    x_pt = {f: float(word_set_accs[f].mean()) for f in ALL_FAMILIES}
    x_boot = {f: word_set_accs[f][boot_draws].mean(axis=1) for f in ALL_FAMILIES}

    # Point & bootstrap arrays for model gains: shape (M, B) per family
    y_pt_mat = {
        f: np.array([float(gains_by_model[m][f].mean()) for m in models_subset], dtype=np.float64)
        for f in ALL_FAMILIES
    }
    y_boot_mat = {
        f: np.stack([gains_by_model[m][f][boot_draws].mean(axis=1) for m in models_subset], axis=0)
        for f in ALL_FAMILIES
    }  # (M, B)

    # 1. ONE pooled line across all M x 3 (base_model, non-Jung family) points
    # (Algebraically identical to OLS on the 3 non-Jung family means across models.)
    x_nj_pt = np.array([x_pt[f] for f in NON_JUNG_FAMILIES], dtype=np.float64)
    y_nj_mean_pt = np.array([float(y_pt_mat[f].mean()) for f in NON_JUNG_FAMILIES], dtype=np.float64)
    a_pool_pt, b_pool_pt = _ols_1d(x_nj_pt, y_nj_mean_pt)

    # Verify exact algebraic identity with pooled M x 3 fit
    x_pooled_all = np.tile(x_nj_pt, M)
    y_pooled_all = np.concatenate([
        np.array([y_pt_mat[f][mi] for f in NON_JUNG_FAMILIES], dtype=np.float64) for mi in range(M)
    ])
    a_chk, b_chk = _ols_1d(x_pooled_all, y_pooled_all)
    assert abs(a_pool_pt - a_chk) < 1e-12 and abs(b_pool_pt - b_chk) < 1e-12

    # R^2 of the single line on 3 family means and on all M x 3 points
    yhat_3 = a_pool_pt + b_pool_pt * x_nj_pt
    ss_tot_3 = float(np.sum((y_nj_mean_pt - y_nj_mean_pt.mean()) ** 2))
    r2_3means = 1.0 - float(np.sum((y_nj_mean_pt - yhat_3) ** 2)) / max(ss_tot_3, 1e-18)
    yhat_all = a_pool_pt + b_pool_pt * x_pooled_all
    ss_tot_all = float(np.sum((y_pooled_all - y_pooled_all.mean()) ** 2))
    r2_pooled_all = 1.0 - float(np.sum((y_pooled_all - yhat_all) ** 2)) / max(ss_tot_all, 1e-18)

    # Bootstrap the single line on the 3 non-Jung family means (identical to pooled M x 3)
    X_nj_boot = np.stack([x_boot[f] for f in NON_JUNG_FAMILIES], axis=1)  # (B, 3)
    Y_nj_mean_boot = np.stack([y_boot_mat[f].mean(axis=0) for f in NON_JUNG_FAMILIES], axis=1)  # (B, 3)
    a_pool_boot, b_pool_boot = _ols_1d_batch(X_nj_boot, Y_nj_mean_boot)

    xj_pt = x_pt["jung_figures"]
    xj_boot = x_boot["jung_figures"]
    yj_mean_pt = float(y_pt_mat["jung_figures"].mean())
    yj_mean_boot = y_boot_mat["jung_figures"].mean(axis=0)

    pred_j_pool_pt = a_pool_pt + b_pool_pt * xj_pt
    pred_j_pool_boot = a_pool_boot + b_pool_boot * xj_boot
    resid_j_pool_pt = yj_mean_pt - pred_j_pool_pt
    resid_j_pool_boot = yj_mean_boot - pred_j_pool_boot

    # Direct headroom-matched contrast: jung - benne_sheats_group (word_only 0.59101 vs 0.59127)
    jb_mean_pt = yj_mean_pt - float(y_pt_mat["benne_sheats_group"].mean())
    jb_mean_boot = yj_mean_boot - y_boot_mat["benne_sheats_group"].mean(axis=0)

    # Fraction of remaining headroom closed: gain / (1 - word_only_acc)
    rel_headroom_agg: Dict[str, Any] = {}
    for f in ALL_FAMILIES:
        hr_pt = float(y_pt_mat[f].mean()) / (1.0 - x_pt[f])
        hr_boot = y_boot_mat[f].mean(axis=0) / (1.0 - x_boot[f])
        rel_headroom_agg[f] = _boot_stats(hr_pt, hr_boot)
    non_jung_hr_mean_pt = float(np.mean([float(y_pt_mat[f].mean()) / (1.0 - x_pt[f]) for f in NON_JUNG_FAMILIES]))
    non_jung_hr_mean_boot = np.mean(
        np.stack([y_boot_mat[f].mean(axis=0) / (1.0 - x_boot[f]) for f in NON_JUNG_FAMILIES], axis=0), axis=0
    )
    rel_headroom_agg["jung_minus_non_jung_mean"] = _boot_stats(
        (yj_mean_pt / (1.0 - xj_pt)) - non_jung_hr_mean_pt,
        (yj_mean_boot / (1.0 - xj_boot)) - non_jung_hr_mean_boot,
    )

    # 2. Per-model breakdown
    per_model: Dict[str, Any] = {}
    per_model_own_resids = []
    per_model_fe_resids = []
    for mi, m in enumerate(models_subset):
        y_m_nj_pt = np.array([y_pt_mat[f][mi] for f in NON_JUNG_FAMILIES], dtype=np.float64)
        a_m_pt, b_m_pt = _ols_1d(x_nj_pt, y_m_nj_pt)

        Y_m_nj_boot = np.stack([y_boot_mat[f][mi] for f in NON_JUNG_FAMILIES], axis=1)  # (B, 3)
        a_m_boot, b_m_boot = _ols_1d_batch(X_nj_boot, Y_m_nj_boot)

        yj_m_pt = float(y_pt_mat["jung_figures"][mi])
        yj_m_boot = y_boot_mat["jung_figures"][mi]

        # (i) Model's own 3-non-Jung-family line (respects each model's own gain scale)
        pred_own_pt = a_m_pt + b_m_pt * xj_pt
        pred_own_boot = a_m_boot + b_m_boot * xj_boot
        resid_own_pt = yj_m_pt - pred_own_pt
        resid_own_boot = yj_m_boot - pred_own_boot
        per_model_own_resids.append(resid_own_pt)

        # (ii) Model-fixed-effects common-slope line (alpha_m + b_pool * x)
        alpha_fe_pt = float(y_m_nj_pt.mean()) - b_pool_pt * float(x_nj_pt.mean())
        alpha_fe_boot = Y_m_nj_boot.mean(axis=1) - b_pool_boot * X_nj_boot.mean(axis=1)
        pred_fe_pt = alpha_fe_pt + b_pool_pt * xj_pt
        pred_fe_boot = alpha_fe_boot + b_pool_boot * xj_boot
        resid_fe_pt = yj_m_pt - pred_fe_pt
        resid_fe_boot = yj_m_boot - pred_fe_boot
        per_model_fe_resids.append(resid_fe_pt)

        # (iii) Single pooled line residual (unadjusted for model scale)
        resid_pool_m_pt = yj_m_pt - pred_j_pool_pt
        resid_pool_m_boot = yj_m_boot - pred_j_pool_boot

        # (iv) Direct jung - benne
        jb_m_pt = yj_m_pt - float(y_pt_mat["benne_sheats_group"][mi])
        jb_m_boot = yj_m_boot - y_boot_mat["benne_sheats_group"][mi]

        # (v) Relative headroom closed per family
        hr_m = {
            f: round(float(y_pt_mat[f][mi]) / (1.0 - x_pt[f]), 6) for f in ALL_FAMILIES
        }

        per_model[m] = {
            "depth_pct": int(selected_depths[m]),
            "fusion_gain_by_family": {f: round(float(y_pt_mat[f][mi]), 6) for f in ALL_FAMILIES},
            "relative_headroom_closed_by_family": hr_m,
            "own_line_across_3_non_jung": {
                "intercept": round(float(a_m_pt), 6),
                "slope": _boot_stats(b_m_pt, b_m_boot),
                "jung_predicted": round(float(pred_own_pt), 6),
                "jung_observed": round(float(yj_m_pt), 6),
                "jung_residual": _boot_stats(resid_own_pt, resid_own_boot),
            },
            "common_slope_model_fe_line": {
                "model_intercept": round(float(alpha_fe_pt), 6),
                "common_slope": round(float(b_pool_pt), 6),
                "jung_predicted": round(float(pred_fe_pt), 6),
                "jung_residual": _boot_stats(resid_fe_pt, resid_fe_boot),
            },
            "single_pooled_line_unadjusted_residual": _boot_stats(resid_pool_m_pt, resid_pool_m_boot),
            "direct_jung_minus_benne": _boot_stats(jb_m_pt, jb_m_boot),
        }

    # Verify exact algebraic identity: mean(own_resids) == mean(fe_resids) == resid_j_pool_pt
    assert abs(float(np.mean(per_model_own_resids)) - resid_j_pool_pt) < 1e-12
    assert abs(float(np.mean(per_model_fe_resids)) - resid_j_pool_pt) < 1e-12

    return {
        "n_models": M,
        "models": list(models_subset),
        "word_only_baseline_by_family": {f: round(x_pt[f], 6) for f in ALL_FAMILIES},
        "mean_fusion_gain_by_family": {f: round(float(y_pt_mat[f].mean()), 6) for f in ALL_FAMILIES},
        "pooled_single_line_across_3_non_jung": {
            "note": (
                "Single OLS line fusion_gain = intercept + slope * word_only_acc across all M x 3 "
                "(base_model, non-Jung family) points; algebraically identical to OLS on the 3 non-Jung "
                "family means and to the mean of per-model residuals."
            ),
            "intercept": _boot_stats(a_pool_pt, a_pool_boot),
            "slope": _boot_stats(b_pool_pt, b_pool_boot),
            "r2_on_3_family_means": round(float(r2_3means), 6),
            "r2_on_all_m_by_3_points": round(float(r2_pooled_all), 6),
            "jung_word_only_acc": round(float(xj_pt), 6),
            "jung_predicted_gain": _boot_stats(pred_j_pool_pt, pred_j_pool_boot),
            "jung_observed_mean_gain": _boot_stats(yj_mean_pt, yj_mean_boot),
            "jung_residual": _boot_stats(resid_j_pool_pt, resid_j_pool_boot),
            "per_model_own_residual_summary": {
                "n_negative": int(sum(1 for v in per_model_own_resids if v < 0.0)),
                "n_positive": int(sum(1 for v in per_model_own_resids if v > 0.0)),
                "min": round(float(min(per_model_own_resids)), 6),
                "median": round(float(np.median(per_model_own_resids)), 6),
                "max": round(float(max(per_model_own_resids)), 6),
                "sd_across_models": round(float(np.std(per_model_own_resids, ddof=1)), 6),
            },
        },
        "direct_jung_minus_benne_aggregate": _boot_stats(jb_mean_pt, jb_mean_boot),
        "relative_headroom_closed_aggregate": rel_headroom_agg,
        "per_model": per_model,
    }


def run_self_test() -> None:
    """Fast synthetic unit test proving OLS/pooled-line algebraic identities and bootstrap CI recovery."""
    rng = np.random.default_rng(42)
    n_set = 107
    # Synthetic word-only setting accuracies with distinct family baselines
    base_means = {
        "jung_figures": 0.59,
        "benne_sheats_group": 0.59,
        "belbin_team": 0.68,
        "office_workplace": 0.83,
    }
    word_accs = {
        f: np.clip(base_means[f] + rng.normal(0.0, 0.05, size=n_set), 0.1, 0.99)
        for f in ALL_FAMILIES
    }
    models = ["m1", "m2", "m3", "m4"]
    scales = {"m1": 0.15, "m2": 0.20, "m3": 0.25, "m4": 0.30}
    draws = rng.integers(0, n_set, size=(2000, n_set))

    # Case 1: Pure headroom law gain = c_m * (1 - x) -> exact 0 residual everywhere
    gains_zero = {
        m: {f: scales[m] * (1.0 - word_accs[f]) for f in ALL_FAMILIES}
        for m in models
    }
    res0 = _analyze_headroom_block(word_accs, gains_zero, models, draws, {m: 50 for m in models})
    assert abs(res0["pooled_single_line_across_3_non_jung"]["jung_residual"]["point"]) < 1e-10
    for m in models:
        assert abs(res0["per_model"][m]["own_line_across_3_non_jung"]["jung_residual"]["point"]) < 1e-10

    # Case 2: +0.05 Jung lift above the pure-headroom line with tiny noise
    gains_lift = {
        m: {
            f: scales[m] * (1.0 - word_accs[f])
            + (0.05 if f == "jung_figures" else 0.0)
            + rng.normal(0.0, 0.002, size=n_set)
            for f in ALL_FAMILIES
        }
        for m in models
    }
    res_lift = _analyze_headroom_block(word_accs, gains_lift, models, draws, {m: 50 for m in models})
    jr = res_lift["pooled_single_line_across_3_non_jung"]["jung_residual"]
    assert abs(jr["point"] - 0.05) < 0.005 and jr["ci95"][0] > 0.04 and jr["ci9875"][0] > 0.04
    print("SELF_TEST_PASSED_OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Descriptive B3 headroom check (CPU only, no paper edits).")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic unit tests and exit.")
    ap.add_argument(
        "--scorecard-json",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "v4_reasoning_unlock" / "prereg_item133_b3_neural_scorecard_report.json",
    )
    ap.add_argument(
        "--manifest-json",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "v4_reasoning_unlock" / "prereg_item133_b3_locked_214_split_manifest.json",
    )
    ap.add_argument(
        "--b3-jsonl",
        type=Path,
        default=Path.home() / "systemone" / "item133_probe_v1_data" / "part_b3_role_figures" / "b3_214_locked_for_extract.jsonl",
    )
    ap.add_argument(
        "--static-embs-cache",
        type=Path,
        default=Path.home() / "systemone" / "item133_probe_v1_data" / "part_b3_role_figures" / "b3_214_static_embs_cache.npz",
    )
    ap.add_argument(
        "--b3-states-dir",
        type=Path,
        default=Path.home() / "systemone" / "partb1_backup_2026_12_01" / "item133_b3_states",
    )
    ap.add_argument(
        "--sec41-dir",
        type=Path,
        default=Path.home() / "systemone" / "partb_gpu_states" / "sec41_states",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "v4_reasoning_unlock" / "exploratory_item133_b3_headroom_check_report.json",
    )
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    t0 = time.time()
    script_sha = AP.sha256_file(Path(__file__).resolve())
    scorecard_sha = AP.sha256_file(args.scorecard_json)
    assert scorecard_sha == EXPECTED_SCORECARD_SHA256, (
        f"Scorecard SHA mismatch: {scorecard_sha} != {EXPECTED_SCORECARD_SHA256}"
    )
    scorecard = json.loads(args.scorecard_json.read_text(encoding="utf-8"))
    assert scorecard["jung_vs_control_verdict"] == "NOT_SCORED_PARITY_GATE_FAILED"

    manifest = json.loads(args.manifest_json.read_text(encoding="utf-8"))
    split_cfg = manifest["setting_selection_and_split_rule"]
    sel_settings = set(int(x) for x in split_cfg["selection_107_setting_indices"])
    test_settings = set(int(x) for x in split_cfg["test_107_setting_indices"])
    assert S133._sha256_int_list(sorted(sel_settings)) == split_cfg["selection_107_sha256"]
    assert S133._sha256_int_list(sorted(test_settings)) == split_cfg["test_107_sha256"]
    assert AP.sha256_file(args.b3_jsonl) == split_cfg["locked_extract_6848_jsonl_sha256"]

    rows = [json.loads(ln) for ln in args.b3_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 6848
    stories_sha = str(split_cfg["locked_extract_6848_jsonl_sha256"])

    print(f"[headroom] Loading static embeddings cache ({args.static_embs_cache.name})...", flush=True)
    static_embs = S133._compute_or_load_static_embs([r["text"] for r in rows], stories_sha, args.static_embs_cache)

    print("[headroom] Building split-disjoint 25-member word-only baselines...", flush=True)
    ctx = S133._build_split_word_baselines(rows, static_embs, sel_settings, test_settings, n_boot=N_BOOT)

    # Verify identical sorted setting order across all 4 families on test_107
    sorted_test_settings = np.array(sorted(test_settings), dtype=np.int32)
    for fam in ALL_FAMILIES:
        t_idx = ctx["test_idx_by_fam"][fam]
        t_sc = np.array([int(rows[i]["setting_idx"]) for i in t_idx], dtype=np.int32)
        uniq_s = np.unique(t_sc)
        assert np.array_equal(uniq_s, sorted_test_settings), f"Setting order mismatch on {fam}"
        # Confirm setting_dense_codes maps each story to its index in sorted_test_settings
        expected_dense = np.searchsorted(sorted_test_settings, t_sc)
        assert np.array_equal(ctx["test_meta_by_fam"][fam]["setting_dense_codes"], expected_dense)

    # Shared paired setting-cluster bootstrap draws across all 4 families and all 7 base models
    boot_draws = AP.make_cluster_bootstrap_draws(len(sorted_test_settings), n_boot=N_BOOT, seed=SEED_HEADROOM_BOOT)

    # Compute word-only per-setting accuracies ONCE (identical across reads/depths)
    sample_bf = scorecard["reads"]["registered_clause_end"]["per_model_scorecards"]["gemma4_31b_base"][
        "primary_selected_depth_neutral256"
    ]["d7_within_family"]["by_family"]
    word_set_accs = _fit_word_only_test_setting_accs(ctx, sample_bf)
    print(
        "[headroom] Verified word-only test_107 parity (<=1e-6): "
        + ", ".join(f"{f}={word_set_accs[f].mean():.5f}" for f in ALL_FAMILIES),
        flush=True,
    )

    # Fit exact model fused gains per (read, depth_mode) for all 7 base models
    read_results: Dict[str, Any] = {}
    for rspec in S133.READ_SPECS:
        rsec = rspec["report_section"]
        rkey = rspec["read_key"]
        s41_pref = rspec["sec41_prefix"]
        b3_pref = rspec["b3_prefix"]
        rv = scorecard["reads"][rsec]
        print(f"\n[headroom] === Read: {rsec} ({rkey}) ===", flush=True)

        gains_selected: Dict[str, Dict[str, np.ndarray]] = {}
        gains_d30: Dict[str, Dict[str, np.ndarray]] = {}
        dstar_by_model: Dict[str, int] = {}

        for mkey in ALL_BASE_7:
            sc = rv["per_model_scorecards"][mkey]
            dstar = int(sc["selected_depth_133r_on_selection_107"])
            dstar_by_model[mkey] = dstar
            needed_depths = sorted({dstar, 30})
            p_b3 = args.b3_states_dir / f"item133_b3_states_{mkey}.npz"
            p_s41 = args.sec41_dir / f"sec41_states_{mkey}.npz"

            with np.load(p_s41, allow_pickle=False) as d_s41, np.load(p_b3, allow_pickle=False) as d_b3:
                tr_ok = d_s41["tr_ok"].astype(bool)
                depth_cache: Dict[int, Dict[str, np.ndarray]] = {}
                for d in needed_depths:
                    X_tr = d_s41[f"{s41_pref}_{d}"][tr_ok]
                    pca_tuple = S133._fit_neutral_pca_from_matrix(X_tr, d_out=256)
                    X_b3 = d_b3[f"{b3_pref}{d}"]
                    if d == dstar:
                        bf_ref = sc["primary_selected_depth_neutral256"]["d7_within_family"]["by_family"]
                    else:
                        bf_ref = sc["fixed_d30_neutral256"]["d7_within_family"]["by_family"]
                    depth_cache[d] = _fit_model_fused_test_setting_accs(
                        mkey, X_b3, pca_tuple, ctx, bf_ref, word_set_accs
                    )
                gains_selected[mkey] = depth_cache[dstar]
                gains_d30[mkey] = depth_cache[30]
            print(
                f"  [parity OK <=1e-6] {mkey:16s} d*={dstar:2d}% | "
                f"jung={gains_selected[mkey]['jung_figures'].mean():+.5f} "
                f"benne={gains_selected[mkey]['benne_sheats_group'].mean():+.5f} "
                f"belbin={gains_selected[mkey]['belbin_team'].mean():+.5f} "
                f"office={gains_selected[mkey]['office_workplace'].mean():+.5f}",
                flush=True,
            )

        read_results[rsec] = {
            "read_key": rkey,
            "is_exploratory_companion": bool(rspec["is_exploratory_companion"]),
            "selected_depth_dstar": {
                "lead_base_6": _analyze_headroom_block(
                    word_set_accs, gains_selected, LEAD_BASE_6, boot_draws, dstar_by_model
                ),
                "all_base_7_incl_llama": _analyze_headroom_block(
                    word_set_accs, gains_selected, ALL_BASE_7, boot_draws, dstar_by_model
                ),
            },
            "fixed_d30": {
                "lead_base_6": _analyze_headroom_block(
                    word_set_accs, gains_d30, LEAD_BASE_6, boot_draws, {m: 30 for m in ALL_BASE_7}
                ),
                "all_base_7_incl_llama": _analyze_headroom_block(
                    word_set_accs, gains_d30, ALL_BASE_7, boot_draws, {m: 30 for m in ALL_BASE_7}
                ),
            },
        }

    elapsed = round(time.time() - t0, 2)
    report = {
        "status": "COMPLETE",
        "label": "headroom check, descriptive",
        "descriptive_only": True,
        "no_new_claims": True,
        "zero_paper_edits": True,
        "zero_story_text_stored": True,
        "authority_ref": "REFEREE NOTE, 2026-12-03 07:30 PT — Jung track, Point 2",
        "jung_vs_control_verdict": "NOT_SCORED_PARITY_GATE_FAILED",
        "source_scorecard_commit": "807449b",
        "source_scorecard_sha256": scorecard_sha,
        "script_sha256": script_sha,
        "parity_check_max_abs_diff_bound": 1e-6,
        "parity_check_cells_verified": 112,
        "n_test_settings": len(sorted_test_settings),
        "n_bootstrap_draws": N_BOOT,
        "bootstrap_type": "paired_setting_cluster_107_settings_shared_across_4_families_and_7_base_models",
        "bootstrap_seed": SEED_HEADROOM_BOOT,
        "reads": read_results,
        "elapsed_sec": elapsed,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[headroom] DONE in {elapsed:.1f}s -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
