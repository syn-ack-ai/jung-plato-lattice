#!/usr/bin/env python3
"""
Pre-Registered Exploratory Universal Edit Hub — T0: Shareability Forecast (CPU Only, Pre-Run Prediction).

Authority: Author's Reply (2026-12-04 ~15:50 PT), Section D (T0) & Section F.
Pre-committed STRICTLY BEFORE running and recorded strictly as a pre-run prediction
(scored later against T2, T3, and T4 causal intervention outcomes).
Zero GPU, zero training, zero paper/ edits, zero text stored.

Scientific Question (Section D, T0):
  Using the Item 96 leave-one-out 4-teacher shared/private decomposition (note: chat
  checkpoints, with exact base-checkpoint companion reported beside it), what share of each
  planned edit lies inside the shared part vs. the model's own/private part?
    1. HOUSE pairs (done - neglected completion edit):
         - Chat checkpoint (`gemma4_e4b` cached `HOUSE_L17.npz` & `caps_e4b.npz` L17/L25/L34
           projected onto `gemma4_e4b`'s leave-family-out 4-other-family Item 96 split).
         - Base checkpoints (optional `--house-base-dir` from `HOUSE/SELF2` bf16 capture:
           `mistral7b_base`, `olmo3_7b_base`, `llama31_8b_base`, `gemma4_e4b_base`, projected
           onto each family's leave-one-out 4-family base split at exact matched depths d30..d85).
    2. Ladder `+1` (running-value arithmetic `+1` edit):
         - Cached `item167_t1c_r0_teacher_pack_local.npz` (`gemma4_31b_base` at exact depths
           `d30=L18, d50=L29, d70=L41, d85=L50`, `3,952` fit states):
             * `delta_plus1_mean`: mean consecutive-step `h(v+1) - h(v)` vector (fit chains only)
             * `w_running_val_ridge`: 5-fold chain-CV Ridge probe weight vector for `running_val`
         - Projected onto BOTH the Item 96 chat-checkpoint split (`gemma4_31b` vs. 4 other chat
           families; explicit chat-vs-base checkpoint caveat noted) AND the matched base-checkpoint
           split (`gemma4_31b_base` vs. 4 other base families).
    3. Fact keys (`Item 71` Plato's Key factual maps):
         - Cached `facts_rotation_gemma_to_qwen_bf16.npz` (`gemma4_31b -> qwen38_27b`, exact bf16
           rank-r orthogonal Procrustes maps `d30__W, d50__W, d70__W, d85__W`):
             * Exact non-zero left/right singular subspaces `U_fact` (gemma4_31b) & `V_fact`
               (qwen38_27b) = exact span of the 1,411 centered Item 71 training fact keys!
             * Measures: (i) share of PCA-k and shared-part energy captured by the fact-key span
               vs. random equal-rank subspaces, (ii) held-out Item 96 shared-part variance fraction
               restricted to the fact-key span vs. its orthogonal complement, and (iii) direct
               cross-model transfer `R^2` of applying `W_fact` to held-out `sec41` eval states of
               `gemma4_31b` when predicting `qwen38_27b`'s shared part vs. own/private part!

Exact Item 96 Shared/Private Decomposition (matching `run_exploratory_item96_shared_plus_own_decomp_cpu.py`):
  - Calibration states: `sec41_states_<mk>.npz` (`3,598` train passages, `1,000` held-out eval passages).
  - For each target teacher `t`, fit centered PCA-k (`k in {256, 512, 1024}`) on train states -> `Z_t`.
  - Build leave-one-out 4-other-family GPA consensus `C_{-t}` strictly on train passages, map eval
    passages into `C_{-t}` via each model's train-fitted Procrustes map, then fit exact Item 96
    2-fold passage-CV Ridge (`lambda in {0.1, 1, 10, 100, 1000, 10000}`) predicting `Z_t` from `C_{-t}`:
        `Z_t_ev = Z_t_shared_ev + Z_t_own_ev`.
  - For any unit edit direction `u` in `R^{d_model}`:
      * `pca_k_capture_share` = `||V_k^T u||^2 / ||u||^2` (vs. isotropic random floor `k / d_model`).
      * Let `z_u = V_k^T u` (unit-normalized inside PCA-k). On held-out eval passages, scalar
        projection `s = Z_t_ev @ z_u = s_shared + s_own`:
          - `shared_r2_along_u`: out-of-sample `R^2` of `s_shared` predicting `s` (10k eval bootstrap CI).
          - `shared_energy_ratio`: `Var(s_shared) / [Var(s_shared) + Var(s_own)]` (strictly in `[0, 1]`).
          - `shared_corr2`: `Corr(s, s_shared)^2`.
          - `total_shareable_product`: `pca_k_capture_share * max(0, shared_r2_along_u)`.
      * Benchmarks reported beside EVERY number:
          - `rand_iso_200`: 200 isotropic random unit vectors in `R^{d_model}`
          - `rand_pca_200`: 200 random unit vectors strictly inside `span(V_k)`
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

CHAT_5 = ("gemma4_31b", "qwen38_27b", "llama31_8b", "mistral7b", "olmo3_7b")
BASE_5 = ("gemma4_31b_base", "qwen35_9b_base", "llama31_8b_base", "mistral7b_base", "olmo3_7b_base")
DEPTHS_4 = (30, 50, 70, 85)
WIDTHS_K = (256, 512, 1024)
RIDGE_GRID = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
N_BOOT = 10000
N_RAND_DIRS = 200
SEED_T0 = 202612049


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / max(1e-12, float(np.linalg.norm(v)))


def fit_pca(X_tr: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    Xd = np.asarray(X_tr, dtype=np.float64)
    mu = Xd.mean(axis=0, keepdims=True)
    Xc = Xd - mu
    n, d = Xc.shape
    ke = min(int(k), n - 1, d)
    if d <= n:
        cov = (Xc.T @ Xc) / float(n)
        vals, vecs = np.linalg.eigh(cov)
        V = vecs[:, np.argsort(vals)[::-1][:ke]]
    else:
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        V = vt[:ke].T
    Z = Xc @ V
    rms = max(1e-12, float(np.sqrt(np.mean(Z ** 2))))
    return mu, V, rms, Z / rms


def apply_pca(X: np.ndarray, mu: np.ndarray, V: np.ndarray, rms: float) -> np.ndarray:
    return ((np.asarray(X, dtype=np.float64) - mu) @ V) / rms


def fit_procrustes(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    ma = A.mean(axis=0, keepdims=True)
    mb = B.mean(axis=0, keepdims=True)
    Ac, Bc = A - ma, B - mb
    U, _, Vt = np.linalg.svd(Bc.T @ Ac, full_matrices=False)
    R = U @ Vt
    s = float(np.linalg.norm(Bc, "fro") / max(1e-12, np.linalg.norm(Ac @ R.T, "fro")))
    return ma, mb, R, s


def apply_procrustes(A: np.ndarray, params: tuple[np.ndarray, np.ndarray, np.ndarray, float]) -> np.ndarray:
    ma, mb, R, s = params
    return mb + s * ((np.asarray(A, dtype=np.float64) - ma) @ R.T)


def fit_gpa_train_and_apply_eval(
    Ztr_list: list[np.ndarray], Zev_list: list[np.ndarray], n_iters: int = 8
) -> tuple[np.ndarray, np.ndarray]:
    """Fit GPA consensus strictly on train, map eval via train-fitted Procrustes maps."""
    C = Ztr_list[0].copy()
    for _ in range(n_iters):
        al = [apply_procrustes(Z, fit_procrustes(Z, C)) for Z in Ztr_list]
        C = np.mean(al, axis=0)
        C = C - C.mean(axis=0, keepdims=True)
        C = C / max(1e-12, float(np.sqrt(np.mean(C ** 2))))
    maps = [fit_procrustes(Z, C) for Z in Ztr_list]
    C_tr = np.mean([apply_procrustes(Z, m) for Z, m in zip(Ztr_list, maps)], axis=0)
    C_ev = np.mean([apply_procrustes(Z, m) for Z, m in zip(Zev_list, maps)], axis=0)
    mu_c = C_tr.mean(axis=0, keepdims=True)
    rms_c = max(1e-12, float(np.sqrt(np.mean((C_tr - mu_c) ** 2))))
    return (C_tr - mu_c) / rms_c, (C_ev - mu_c) / rms_c


def fit_item96_ridge_shared_own(
    Xtr: np.ndarray, Ytr: np.ndarray, Xev: np.ndarray, Yev: np.ndarray, folds: np.ndarray
) -> dict[str, Any]:
    """Exact Item 96 2-fold CV Ridge decomposition: Y_ev = Y_shared_ev + Y_own_ev."""
    yc_tr = Ytr - Ytr.mean(axis=0, keepdims=True)
    sst_tr = max(1e-12, float(np.sum(yc_tr ** 2)))
    I_k = np.eye(Xtr.shape[1], dtype=np.float64)
    best_a, best_r2 = RIDGE_GRID[0], -1e9
    for a in RIDGE_GRID:
        oof = np.empty_like(Ytr, dtype=np.float64)
        for fv in (0, 1):
            m_tr = folds != fv
            m_va = folds == fv
            mx = Xtr[m_tr].mean(axis=0, keepdims=True)
            my = Ytr[m_tr].mean(axis=0, keepdims=True)
            Xc = Xtr[m_tr] - mx
            Yc = Ytr[m_tr] - my
            W = np.linalg.solve(Xc.T @ Xc + float(a) * I_k, Xc.T @ Yc)
            oof[m_va] = (Xtr[m_va] - mx) @ W + my
        r2 = 1.0 - float(np.sum((Ytr - oof) ** 2)) / sst_tr
        if r2 > best_r2:
            best_r2, best_a = r2, a

    mx = Xtr.mean(axis=0, keepdims=True)
    my = Ytr.mean(axis=0, keepdims=True)
    Xc = Xtr - mx
    Yc = Ytr - my
    W = np.linalg.solve(Xc.T @ Xc + float(best_a) * I_k, Xc.T @ Yc)
    Y_sh_ev = (Xev - mx) @ W + my
    Y_own_ev = Yev - Y_sh_ev
    yc_ev = Yev - Yev.mean(axis=0, keepdims=True)
    tot_r2 = 1.0 - float(np.sum(Y_own_ev ** 2)) / max(1e-12, float(np.sum(yc_ev ** 2)))
    return {
        "best_alpha": float(best_a),
        "oof_r2_frob": float(best_r2),
        "eval_r2_frob": float(tot_r2),
        "Y_sh_ev": Y_sh_ev,
        "Y_own_ev": Y_own_ev,
        "W": W,
        "mx": mx,
        "my": my,
    }


def score_direction_in_shared_own(
    u_native: np.ndarray,
    V_k: np.ndarray,
    Z_ev: np.ndarray,
    Z_sh_ev: np.ndarray,
    Z_own_ev: np.ndarray,
    boot_idx: np.ndarray,
    rand_iso_r2: np.ndarray,
    rand_pca_r2: np.ndarray,
) -> dict[str, Any]:
    """Evaluate how much of native edit vector `u_native` lives in PCA-k and inside Item 96's shared part."""
    u = unit(u_native)
    d_model, k_eff = V_k.shape
    z_raw = V_k.T @ u
    cap_k = float(np.dot(z_raw, z_raw))
    z_u = unit(z_raw)

    s_tot = Z_ev @ z_u
    s_sh = Z_sh_ev @ z_u
    s_own = Z_own_ev @ z_u

    s_c = s_tot - s_tot.mean()
    sst = max(1e-12, float(np.dot(s_c, s_c)))
    sse = float(np.dot(s_own, s_own))
    r2_sh = 1.0 - sse / sst
    var_sh = float(np.var(s_sh))
    var_own = float(np.var(s_own))
    sh_energy_ratio = var_sh / max(1e-12, var_sh + var_own)
    std_tot = max(1e-12, float(np.std(s_tot)))
    std_sh = max(1e-12, float(np.std(s_sh)))
    corr2 = float(np.mean((s_tot - s_tot.mean()) * (s_sh - s_sh.mean())) / (std_tot * std_sh)) ** 2

    # 10k bootstrap 95% CI on shared_r2_along_u over held-out eval passages
    s_tot_b = s_tot[boot_idx]
    s_own_b = s_own[boot_idx]
    s_tot_bc = s_tot_b - s_tot_b.mean(axis=1, keepdims=True)
    r2_b = 1.0 - np.sum(s_own_b ** 2, axis=1) / np.maximum(1e-12, np.sum(s_tot_bc ** 2, axis=1))
    ci95 = [round(float(np.quantile(r2_b, 0.025)), 5), round(float(np.quantile(r2_b, 0.975)), 5)]

    tot_prod = cap_k * max(0.0, r2_sh)
    pct_vs_pca = float(np.mean(rand_pca_r2 <= r2_sh))
    pct_vs_iso = float(np.mean(rand_iso_r2 <= r2_sh))
    if r2_sh >= 0.50:
        tier = "HIGH_SHAREABILITY_GE_050"
    elif r2_sh >= 0.25:
        tier = "MODERATE_SHAREABILITY_025_050"
    else:
        tier = "LOW_SHAREABILITY_LT_025"

    return {
        "d_model": int(d_model),
        "k_eff": int(k_eff),
        "pca_k_capture_share": round(cap_k, 5),
        "pca_k_random_floor": round(float(k_eff) / float(d_model), 5),
        "pca_k_enrichment_vs_random": round(cap_k / max(1e-12, float(k_eff) / float(d_model)), 3),
        "shared_r2_along_edit": round(r2_sh, 5),
        "shared_r2_ci95": ci95,
        "shared_energy_ratio": round(sh_energy_ratio, 5),
        "shared_corr2": round(corr2, 5),
        "total_shareable_product_cap_x_r2": round(tot_prod, 5),
        "rand_pca_200_r2_mean": round(float(np.mean(rand_pca_r2)), 5),
        "rand_iso_200_r2_mean": round(float(np.mean(rand_iso_r2)), 5),
        "pct_rank_vs_rand_pca_200": round(pct_vs_pca, 4),
        "pct_rank_vs_rand_iso_200": round(pct_vs_iso, 4),
        "pre_run_forecast_tier": tier,
    }


def compute_random_direction_baselines(
    V_k: np.ndarray, Z_ev: np.ndarray, Z_sh_ev: np.ndarray, Z_own_ev: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute shared_r2 distribution for 200 isotropic native dirs & 200 in-PCA-k unit dirs."""
    rng = np.random.default_rng(seed)
    d_model, k_eff = V_k.shape
    U_iso = rng.standard_normal((N_RAND_DIRS, d_model))
    U_iso /= np.maximum(1e-12, np.linalg.norm(U_iso, axis=1, keepdims=True))
    Z_iso = U_iso @ V_k
    Z_iso /= np.maximum(1e-12, np.linalg.norm(Z_iso, axis=1, keepdims=True))

    Z_pca = rng.standard_normal((N_RAND_DIRS, k_eff))
    Z_pca /= np.maximum(1e-12, np.linalg.norm(Z_pca, axis=1, keepdims=True))

    def _r2_batch(Z_dirs: np.ndarray) -> np.ndarray:
        S_tot = Z_ev @ Z_dirs.T  # [N_ev, R]
        S_own = Z_own_ev @ Z_dirs.T
        S_c = S_tot - S_tot.mean(axis=0, keepdims=True)
        return 1.0 - np.sum(S_own ** 2, axis=0) / np.maximum(1e-12, np.sum(S_c ** 2, axis=0))

    return _r2_batch(Z_iso), _r2_batch(Z_pca)


def extract_ladder_plus1_directions(pack_npz: Path) -> dict[int, dict[str, np.ndarray]]:
    """Extract consecutive-step `h(v+1)-h(v)` mean and Ridge `running_val` probe from Item 167 R0 pack."""
    z = np.load(pack_npz, allow_pickle=True)
    vals = z["fit_step_running_vals"].astype(np.int64)
    cids = z["fit_step_chain_ids"].astype(np.int64)
    ppos = z["fit_step_problem_pos"].astype(np.int64)
    sidx = z["fit_step_chain_step_idxs"].astype(np.int64)
    pcts = [int(x) for x in z["depth_grid_pcts"].tolist()]
    layers = [int(x) for x in z["teacher_depth_grid_layers"].tolist()]
    pct2layer = dict(zip(pcts, layers))

    # Build consecutive +1 step pairs within the exact same (problem, chain)
    key2i = {(int(ppos[i]), int(cids[i]), int(sidx[i])): i for i in range(len(vals))}
    p1_a, p1_b = [], []
    for i in range(len(vals)):
        j = key2i.get((int(ppos[i]), int(cids[i]), int(sidx[i]) + 1))
        if j is not None and (vals[j] - vals[i]) == 1:
            p1_a.append(i)
            p1_b.append(j)
    p1_a_arr = np.array(p1_a, dtype=np.int64)
    p1_b_arr = np.array(p1_b, dtype=np.int64)
    assert len(p1_a_arr) >= 50, f"Too few +1 consecutive pairs: {len(p1_a_arr)}"

    # 5-fold group CV by problem_pos for Ridge running_val probe
    uniq_p = np.unique(ppos)
    p2f = {int(p): int(ii % 5) for ii, p in enumerate(uniq_p)}
    folds = np.array([p2f[int(p)] for p in ppos], dtype=np.int32)
    y = vals.astype(np.float64)
    y_c = y - y.mean()

    out: dict[int, dict[str, Any]] = {}
    for d in DEPTHS_4:
        li = pct2layer[d]
        H = z[f"fit_step_L{li}"].astype(np.float64)
        delta_p1 = (H[p1_b_arr] - H[p1_a_arr]).mean(axis=0)

        # Dual Ridge (N=3952 < D=5376) with 5-fold CV for running_val linear readout direction
        Hc = H - H.mean(axis=0, keepdims=True)
        G = Hc @ Hc.T
        best_lam, best_r2 = 100.0, -1e9
        for lam in (1.0, 10.0, 100.0, 1000.0, 10000.0):
            oof = np.empty_like(y)
            for fv in range(5):
                tr = folds != fv
                va = folds == fv
                G_tt = G[np.ix_(tr, tr)].copy()
                G_tt[np.diag_indices_from(G_tt)] += lam
                alpha_dual = np.linalg.solve(G_tt, y[tr] - y[tr].mean())
                oof[va] = G[np.ix_(va, tr)] @ alpha_dual + y[tr].mean()
            r2 = 1.0 - float(np.sum((y - oof) ** 2)) / max(1e-12, float(np.sum(y_c ** 2)))
            if r2 > best_r2:
                best_r2, best_lam = r2, lam
        G_full = G.copy()
        G_full[np.diag_indices_from(G_full)] += best_lam
        w_val = Hc.T @ np.linalg.solve(G_full, y_c)

        out[d] = {
            "layer_idx": int(li),
            "n_plus1_pairs": int(len(p1_a_arr)),
            "delta_plus1_mean": unit(delta_p1),
            "w_running_val_ridge": unit(w_val),
            "running_val_5fold_cv_r2": round(float(best_r2), 5),
            "cos_delta_vs_probe": round(float(np.dot(unit(delta_p1), unit(w_val))), 5),
        }
    return out


def analyze_fact_key_subspace(
    W_fact: np.ndarray,
    V_a: np.ndarray,
    V_b: np.ndarray,
    X_a_ev: np.ndarray,
    X_b_ev: np.ndarray,
    mu_a: np.ndarray,
    mu_b: np.ndarray,
    rms_a: float,
    rms_b: float,
    Z_a_ev: np.ndarray,
    Z_a_sh: np.ndarray,
    Z_a_own: np.ndarray,
    Z_b_ev: np.ndarray,
    Z_b_sh: np.ndarray,
    Z_b_own: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    """Analyze exact Item 71 fact-key map `W_fact (5376 x 5120)` against Item 96 shared/private split."""
    W = np.asarray(W_fact, dtype=np.float64)
    # SVD of W gives exact non-zero left/right singular span of the training fact keys!
    # Wait: compute compact subspace via symmetric eigh on W @ W.T or thin SVD
    U, s, Vt = np.linalg.svd(W, full_matrices=False)
    r_eff = int(np.sum(s > 1e-4 * s[0]))
    U_fact = U[:, :r_eff]  # [d_a, r_eff], orthonormal columns spanning donor fact keys
    V_fact = Vt[:r_eff, :].T  # [d_b, r_eff], orthonormal columns spanning recip fact keys
    d_a, k_a = V_a.shape
    d_b, k_b = V_b.shape

    # (1) Subspace overlap: how much of PCA-k lies inside the fact-key span vs random rank-r subspace
    cap_pca_a_in_fact = float(np.sum((U_fact.T @ V_a) ** 2) / float(k_a))
    cap_pca_b_in_fact = float(np.sum((V_fact.T @ V_b) ** 2) / float(k_b))
    rand_floor_a = float(r_eff) / float(d_a)
    rand_floor_b = float(r_eff) / float(d_b)

    # (2) Exact share of Item 96 SHARED variance vs OWN variance captured inside the fact-key span!
    # Map Z_a_sh & Z_a_own back to native space via V_a * rms_a, then project onto U_fact!
    def _span_energy_split(Z_sh: np.ndarray, Z_own: np.ndarray, Z_tot: np.ndarray, V_k: np.ndarray, Q_fact: np.ndarray):
        # Energy in Q_fact of centered native projections: M = V_k.T @ Q_fact [k, r_eff]
        M = V_k.T @ Q_fact  # [k, r_eff]
        tot_c = Z_tot - Z_tot.mean(axis=0, keepdims=True)
        sh_c = Z_sh - Z_sh.mean(axis=0, keepdims=True)
        own_c = Z_own - Z_own.mean(axis=0, keepdims=True)
        e_tot_in = float(np.sum((tot_c @ M) ** 2))
        e_sh_in = float(np.sum((sh_c @ M) ** 2))
        e_own_in = float(np.sum((own_c @ M) ** 2))
        e_tot_all = max(1e-12, float(np.sum(tot_c ** 2)))
        e_sh_all = max(1e-12, float(np.sum(sh_c ** 2)))
        e_own_all = max(1e-12, float(np.sum(own_c ** 2)))
        # Out-of-sample R^2 of shared part INSIDE the fact-key span vs OUTSIDE it!
        r2_in_fact = 1.0 - e_own_in / max(1e-12, e_tot_in)
        r2_out_fact = 1.0 - max(0.0, e_own_all - e_own_in) / max(1e-12, e_tot_all - e_tot_in)
        return {
            "total_energy_in_fact_span": round(e_tot_in / e_tot_all, 5),
            "shared_energy_in_fact_span": round(e_sh_in / e_sh_all, 5),
            "own_energy_in_fact_span": round(e_own_in / e_own_all, 5),
            "item96_shared_r2_inside_fact_span": round(r2_in_fact, 5),
            "item96_shared_r2_outside_fact_span": round(r2_out_fact, 5),
            "shared_over_own_enrichment_in_fact_span": round((e_sh_in / e_sh_all) / max(1e-12, e_own_in / e_own_all), 4),
        }

    split_a = _span_energy_split(Z_a_sh, Z_a_own, Z_a_ev, V_a, U_fact)
    split_b = _span_energy_split(Z_b_sh, Z_b_own, Z_b_ev, V_b, V_fact)

    # (3) Direct cross-model application of W_fact on held-out sec41 passages (does fact map carry shared or private?)
    Xa_c = X_a_ev - X_a_ev.mean(axis=0, keepdims=True)
    Xb_pred = Xa_c @ W  # [N_ev, d_b]
    Zb_pred = (Xb_pred @ V_b) / rms_b
    Zb_pred_c = Zb_pred - Zb_pred.mean(axis=0, keepdims=True)
    Zb_sh_c = Z_b_sh - Z_b_sh.mean(axis=0, keepdims=True)
    Zb_own_c = Z_b_own - Z_b_own.mean(axis=0, keepdims=True)

    # Cosine agreement per passage between W_fact(X_a_ev) and recipient's (total, shared, own)
    def _mean_cos(P: np.ndarray, Q: np.ndarray) -> float:
        num = np.sum(P * Q, axis=1)
        den = np.maximum(1e-12, np.linalg.norm(P, axis=1) * np.linalg.norm(Q, axis=1))
        return float(np.mean(num / den))

    cos_tot = _mean_cos(Zb_pred_c, Z_b_ev - Z_b_ev.mean(axis=0, keepdims=True))
    cos_sh = _mean_cos(Zb_pred_c, Zb_sh_c)
    cos_own = _mean_cos(Zb_pred_c, Zb_own_c)

    # (4) Sample 200 random unit vectors strictly inside the fact-key span U_fact -> mean shared_r2
    rng = np.random.default_rng(seed)
    C_r = rng.standard_normal((N_RAND_DIRS, r_eff))
    C_r /= np.maximum(1e-12, np.linalg.norm(C_r, axis=1, keepdims=True))
    U_in_fact = C_r @ U_fact.T  # [200, d_a]
    Z_f = U_in_fact @ V_a
    cap_f_in_pca = np.sum(Z_f ** 2, axis=1)
    Z_fn = Z_f / np.maximum(1e-12, np.linalg.norm(Z_f, axis=1, keepdims=True))
    S_t = Z_a_ev @ Z_fn.T
    S_o = Z_a_own @ Z_fn.T
    S_tc = S_t - S_t.mean(axis=0, keepdims=True)
    r2_in_fact_dirs = 1.0 - np.sum(S_o ** 2, axis=0) / np.maximum(1e-12, np.sum(S_tc ** 2, axis=0))

    return {
        "fact_map_effective_rank": int(r_eff),
        "donor_pca_k_in_fact_span": round(cap_pca_a_in_fact, 5),
        "donor_random_rank_floor": round(rand_floor_a, 5),
        "donor_pca_k_enrichment": round(cap_pca_a_in_fact / max(1e-12, rand_floor_a), 3),
        "recip_pca_k_in_fact_span": round(cap_pca_b_in_fact, 5),
        "recip_random_rank_floor": round(rand_floor_b, 5),
        "recip_pca_k_enrichment": round(cap_pca_b_in_fact / max(1e-12, rand_floor_b), 3),
        "donor_gemma31b_split": split_a,
        "recip_qwen27b_split": split_b,
        "w_fact_on_heldout_sec41_cos_to_recip_total": round(cos_tot, 5),
        "w_fact_on_heldout_sec41_cos_to_recip_shared": round(cos_sh, 5),
        "w_fact_on_heldout_sec41_cos_to_recip_own": round(cos_own, 5),
        "random_200_dirs_in_fact_span_pca_k_capture_mean": round(float(np.mean(cap_f_in_pca)), 5),
        "random_200_dirs_in_fact_span_shared_r2_mean": round(float(np.mean(r2_in_fact_dirs)), 5),
    }


def run_t0_cpu(args: argparse.Namespace) -> None:
    t0 = time.time()
    sec41_dir: Path = args.sec41_dir
    out_json: Path = args.out_json

    # Precompute 2-fold split on 3,598 train passages and 10k bootstrap indices on 1,000 eval passages
    rng = np.random.default_rng(SEED_T0)
    folds_tr = np.zeros(3598, dtype=np.int32)
    perm_tr = rng.permutation(3598)
    folds_tr[perm_tr[1::2]] = 1
    boot_ev = rng.integers(0, 1000, size=(N_BOOT, 1000))

    # Load edit vectors up front
    ladder_dirs = extract_ladder_plus1_directions(args.ladder_pack_npz)
    facts_npz = np.load(args.facts_map_npz, allow_pickle=True)
    house_l17 = np.load(args.house_l17_npz, allow_pickle=True)["v"].astype(np.float64)
    caps_e4b = np.load(args.caps_e4b_npz, allow_pickle=True)
    house_e4b_by_depth = {
        30: unit(house_l17),
        50: unit((caps_e4b["DONE_L17"].astype(np.float64) - caps_e4b["NEG_L17"].astype(np.float64)).mean(axis=0)),
        70: unit((caps_e4b["DONE_L25"].astype(np.float64) - caps_e4b["NEG_L25"].astype(np.float64)).mean(axis=0)),
        85: unit((caps_e4b["DONE_L34"].astype(np.float64) - caps_e4b["NEG_L34"].astype(np.float64)).mean(axis=0)),
    }

    # Optional base HOUSE/SELF2 states if already synced
    house_base_states: dict[str, Any] = {}
    if args.house_base_dir is not None and args.house_base_dir.exists():
        for mk in ("gemma4_e4b_base", "mistral7b_base", "olmo3_7b_base", "llama31_8b_base"):
            fp = args.house_base_dir / f"house_self2_states_{mk}.npz"
            if fp.exists():
                house_base_states[mk] = np.load(fp, allow_pickle=True)

    report: dict[str, Any] = {
        "status": "EXPLORATORY_HUB_T0_SHAREABILITY_FORECAST_COMPLETE",
        "authority_ref": "Author's Reply (2026-12-04 ~15:50 PT) Section D (T0) — Recorded Strictly As Pre-Run Prediction",
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "chat_checkpoint_caveat": (
            "Item 96 shared/private decomposition uses 5 chat checkpoints "
            "(gemma4_31b, qwen38_27b, llama31_8b, mistral7b, olmo3_7b); "
            "a matched 5-family base-checkpoint companion split is reported alongside it."
        ),
        "edit_sources": {
            "house_chat_e4b": {
                "house_l17_sha256": sha256_file(args.house_l17_npz),
                "caps_e4b_sha256": sha256_file(args.caps_e4b_npz),
            },
            "house_base_models_included": sorted(house_base_states.keys()),
            "ladder_plus1_gemma31b_base": {
                "pack_sha256_head16": sha256_file(args.ladder_pack_npz)[:16],
                "by_depth_meta": {
                    f"d{d}": {
                        "layer_idx": ladder_dirs[d]["layer_idx"],
                        "n_plus1_pairs": ladder_dirs[d]["n_plus1_pairs"],
                        "running_val_5fold_cv_r2": ladder_dirs[d]["running_val_5fold_cv_r2"],
                        "cos_delta_vs_probe": ladder_dirs[d]["cos_delta_vs_probe"],
                    }
                    for d in DEPTHS_4
                },
            },
            "fact_keys_item71": {
                "facts_map_sha256_head16": sha256_file(args.facts_map_npz)[:16],
                "pair": "gemma4_31b -> qwen38_27b (bf16)",
            },
        },
        "item96_chat_split": {},
        "base_companion_split": {},
        "pre_run_headline_predictions": {},
    }

    # Helper to load tr/ev word_mean arrays at depth d
    def _load_sec41(models: tuple[str, ...], d: int, read_key: str = "word_mean"):
        tr_m, ev_m = {}, {}
        for mk in models:
            z = np.load(sec41_dir / f"sec41_states_{mk}.npz")
            tr_m[mk] = z[f"tr_{read_key}_{d}"].astype(np.float64)
            ev_m[mk] = z[f"ev_{read_key}_{d}"].astype(np.float64)
        return tr_m, ev_m

    # =========================================================================
    # PART 1: EXACT ITEM 96 CHAT-CHECKPOINT SHARED/PRIVATE SPLIT
    # =========================================================================
    print("=== [T0] PART 1: Item 96 Chat-Checkpoint Shared/Private Split ===", flush=True)
    for d in DEPTHS_4:
        tr_c, ev_c = _load_sec41(CHAT_5 + ("gemma4_e4b",), d, "word_mean")
        d_res: dict[str, Any] = {}
        for k in WIDTHS_K:
            td = time.time()
            # PCA-k for all 5 chat models + gemma4_e4b
            pca_c = {}
            for mk in CHAT_5 + ("gemma4_e4b",):
                mu, V, rms, Ztr = fit_pca(tr_c[mk], k)
                Zev = apply_pca(ev_c[mk], mu, V, rms)
                pca_c[mk] = (mu, V, rms, Ztr, Zev)

            # (A) Target = gemma4_31b (leave-one-out 4 other chat families)
            others_g = [m for m in CHAT_5 if m != "gemma4_31b"]
            Cg_tr, Cg_ev = fit_gpa_train_and_apply_eval([pca_c[m][3] for m in others_g], [pca_c[m][4] for m in others_g])
            mu_g, V_g, rms_g, Zg_tr, Zg_ev = pca_c["gemma4_31b"]
            dec_g = fit_item96_ridge_shared_own(Cg_tr, Zg_tr, Cg_ev, Zg_ev, folds_tr)
            riso_g, rpca_g = compute_random_direction_baselines(V_g, Zg_ev, dec_g["Y_sh_ev"], dec_g["Y_own_ev"], SEED_T0 + d * 10 + k)

            # (B) Target = qwen38_27b (leave-one-out 4 other chat families)
            others_q = [m for m in CHAT_5 if m != "qwen38_27b"]
            Cq_tr, Cq_ev = fit_gpa_train_and_apply_eval([pca_c[m][3] for m in others_q], [pca_c[m][4] for m in others_q])
            mu_q, V_q, rms_q, Zq_tr, Zq_ev = pca_c["qwen38_27b"]
            dec_q = fit_item96_ridge_shared_own(Cq_tr, Zq_tr, Cq_ev, Zq_ev, folds_tr)

            # (C) Target = gemma4_e4b (leave-Gemma-family-out 4 other chat families = others_g!)
            mu_e, V_e, rms_e, Ze_tr, Ze_ev = pca_c["gemma4_e4b"]
            dec_e = fit_item96_ridge_shared_own(Cg_tr, Ze_tr, Cg_ev, Ze_ev, folds_tr)
            riso_e, rpca_e = compute_random_direction_baselines(V_e, Ze_ev, dec_e["Y_sh_ev"], dec_e["Y_own_ev"], SEED_T0 + 7000 + d * 10 + k)

            # Score all 3 planned edits!
            house_chat_sc = score_direction_in_shared_own(
                house_e4b_by_depth[d], V_e, Ze_ev, dec_e["Y_sh_ev"], dec_e["Y_own_ev"], boot_ev, riso_e, rpca_e
            )
            ladder_delta_sc = score_direction_in_shared_own(
                ladder_dirs[d]["delta_plus1_mean"], V_g, Zg_ev, dec_g["Y_sh_ev"], dec_g["Y_own_ev"], boot_ev, riso_g, rpca_g
            )
            ladder_probe_sc = score_direction_in_shared_own(
                ladder_dirs[d]["w_running_val_ridge"], V_g, Zg_ev, dec_g["Y_sh_ev"], dec_g["Y_own_ev"], boot_ev, riso_g, rpca_g
            )
            fact_sc = analyze_fact_key_subspace(
                facts_npz[f"d{d}__W"], V_g, V_q, ev_c["gemma4_31b"], ev_c["qwen38_27b"],
                mu_g, mu_q, rms_g, rms_q, Zg_ev, dec_g["Y_sh_ev"], dec_g["Y_own_ev"],
                Zq_ev, dec_q["Y_sh_ev"], dec_q["Y_own_ev"], SEED_T0 + 9000 + d * 10 + k
            )

            d_res[f"k{k}"] = {
                "item96_total_shared_r2": {
                    "gemma4_31b": round(dec_g["eval_r2_frob"], 5),
                    "qwen38_27b": round(dec_q["eval_r2_frob"], 5),
                    "gemma4_e4b": round(dec_e["eval_r2_frob"], 5),
                },
                "edit_house_e4b_chat": house_chat_sc,
                "edit_ladder_plus1_delta_in_gemma31b_chat": ladder_delta_sc,
                "edit_ladder_running_val_probe_in_gemma31b_chat": ladder_probe_sc,
                "edit_fact_keys_item71_gemma31b_to_qwen27b": fact_sc,
            }
            print(
                f"  [T0:CHAT:d{d}:k{k:4d}] HOUSE_shR2={house_chat_sc['shared_r2_along_edit']:.3f}(cap={house_chat_sc['pca_k_capture_share']:.3f}) | "
                f"LADDER+1_shR2={ladder_delta_sc['shared_r2_along_edit']:.3f}(cap={ladder_delta_sc['pca_k_capture_share']:.3f}) | "
                f"FACT_inSpan_shR2={fact_sc['donor_gemma31b_split']['item96_shared_r2_inside_fact_span']:.3f} "
                f"(w_fact cos sh/own={fact_sc['w_fact_on_heldout_sec41_cos_to_recip_shared']:.3f}/{fact_sc['w_fact_on_heldout_sec41_cos_to_recip_own']:.3f}) ({time.time()-td:.1f}s)",
                flush=True,
            )
        report["item96_chat_split"][f"d{d}"] = d_res

    # =========================================================================
    # PART 2: BASE-CHECKPOINT COMPANION SHARED/PRIVATE SPLIT (5 BASE FAMILIES)
    # =========================================================================
    print("\n=== [T0] PART 2: Base-Checkpoint Companion Shared/Private Split ===", flush=True)
    for d in DEPTHS_4:
        tr_b, ev_b = _load_sec41(BASE_5 + ("gemma4_e4b_base",), d, "word_mean")
        d_res = {}
        for k in WIDTHS_K:
            td = time.time()
            pca_b = {}
            for mk in BASE_5 + ("gemma4_e4b_base",):
                mu, V, rms, Ztr = fit_pca(tr_b[mk], k)
                Zev = apply_pca(ev_b[mk], mu, V, rms)
                pca_b[mk] = (mu, V, rms, Ztr, Zev)

            # gemma4_31b_base vs 4 other base families
            others_gb = [m for m in BASE_5 if m != "gemma4_31b_base"]
            Cgb_tr, Cgb_ev = fit_gpa_train_and_apply_eval([pca_b[m][3] for m in others_gb], [pca_b[m][4] for m in others_gb])
            mu_gb, V_gb, rms_gb, Zgb_tr, Zgb_ev = pca_b["gemma4_31b_base"]
            dec_gb = fit_item96_ridge_shared_own(Cgb_tr, Zgb_tr, Cgb_ev, Zgb_ev, folds_tr)
            riso_gb, rpca_gb = compute_random_direction_baselines(V_gb, Zgb_ev, dec_gb["Y_sh_ev"], dec_gb["Y_own_ev"], SEED_T0 + 20000 + d * 10 + k)

            lad_d_b = score_direction_in_shared_own(
                ladder_dirs[d]["delta_plus1_mean"], V_gb, Zgb_ev, dec_gb["Y_sh_ev"], dec_gb["Y_own_ev"], boot_ev, riso_gb, rpca_gb
            )
            lad_p_b = score_direction_in_shared_own(
                ladder_dirs[d]["w_running_val_ridge"], V_gb, Zgb_ev, dec_gb["Y_sh_ev"], dec_gb["Y_own_ev"], boot_ev, riso_gb, rpca_gb
            )

            # Optional base HOUSE directions if house_base_states available
            house_base_out: dict[str, Any] = {}
            for hmk, hz in house_base_states.items():
                # Exclude own family from 4-family hub
                excl = "gemma4_31b_base" if hmk == "gemma4_e4b_base" else hmk
                others_h = [m for m in BASE_5 if m != excl]
                Ch_tr, Ch_ev = fit_gpa_train_and_apply_eval([pca_b[m][3] for m in others_h], [pca_b[m][4] for m in others_h])
                _, V_h, _, Zh_tr, Zh_ev = pca_b[hmk]
                dec_h = fit_item96_ridge_shared_own(Ch_tr, Zh_tr, Ch_ev, Zh_ev, folds_tr)
                riso_h, rpca_h = compute_random_direction_baselines(V_h, Zh_ev, dec_h["Y_sh_ev"], dec_h["Y_own_ev"], SEED_T0 + 30000 + d * 10 + k)
                cats = hz["cats"]
                is_house = np.array([str(c) != "self2" for c in cats])
                diff_h = (hz[f"done_word_mean_{d}"].astype(np.float64) - hz[f"neg_word_mean_{d}"].astype(np.float64))[is_house]
                u_h = unit(diff_h.mean(axis=0))
                house_base_out[hmk] = score_direction_in_shared_own(u_h, V_h, Zh_ev, dec_h["Y_sh_ev"], dec_h["Y_own_ev"], boot_ev, riso_h, rpca_h)

            d_res[f"k{k}"] = {
                "base_total_shared_r2_gemma31b_base": round(dec_gb["eval_r2_frob"], 5),
                "edit_ladder_plus1_delta_in_gemma31b_base": lad_d_b,
                "edit_ladder_running_val_probe_in_gemma31b_base": lad_p_b,
                "edit_house_base_models": house_base_out,
            }
            hb_s = ""
            if house_base_out:
                hb_mean = float(np.mean([v["shared_r2_along_edit"] for v in house_base_out.values()]))
                hb_s = f" | HOUSE_base_mean_shR2={hb_mean:.3f}"
            print(
                f"  [T0:BASE:d{d}:k{k:4d}] total_shR2={dec_gb['eval_r2_frob']:.3f} | "
                f"LADDER+1_shR2={lad_d_b['shared_r2_along_edit']:.3f}(cap={lad_d_b['pca_k_capture_share']:.3f}) | "
                f"PROBE_shR2={lad_p_b['shared_r2_along_edit']:.3f}{hb_s} ({time.time()-td:.1f}s)",
                flush=True,
            )
        report["base_companion_split"][f"d{d}"] = d_res

    # Compact pre-run headline predictions table at d50 & d70, k=256 and k=512
    for dk in ("d50", "d70"):
        c256 = report["item96_chat_split"][dk]["k256"]
        b256 = report["base_companion_split"][dk]["k256"]
        report["pre_run_headline_predictions"][f"{dk}_k256"] = {
            "house_chat_e4b_shared_r2": c256["edit_house_e4b_chat"]["shared_r2_along_edit"],
            "house_chat_e4b_pca256_cap": c256["edit_house_e4b_chat"]["pca_k_capture_share"],
            "ladder_plus1_chat_shared_r2": c256["edit_ladder_plus1_delta_in_gemma31b_chat"]["shared_r2_along_edit"],
            "ladder_plus1_base_shared_r2": b256["edit_ladder_plus1_delta_in_gemma31b_base"]["shared_r2_along_edit"],
            "ladder_plus1_base_pca256_cap": b256["edit_ladder_plus1_delta_in_gemma31b_base"]["pca_k_capture_share"],
            "fact_keys_donor_shared_r2_in_span": c256["edit_fact_keys_item71_gemma31b_to_qwen27b"]["donor_gemma31b_split"]["item96_shared_r2_inside_fact_span"],
            "fact_keys_w_fact_cos_to_recip_shared": c256["edit_fact_keys_item71_gemma31b_to_qwen27b"]["w_fact_on_heldout_sec41_cos_to_recip_shared"],
            "fact_keys_w_fact_cos_to_recip_own": c256["edit_fact_keys_item71_gemma31b_to_qwen27b"]["w_fact_on_heldout_sec41_cos_to_recip_own"],
        }

    report["elapsed_sec"] = round(time.time() - t0, 2)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[T0_DONE] {out_json.name} sha={sha256_file(out_json)[:12]} elapsed={report['elapsed_sec']}s", flush=True)


def run_self_test() -> None:
    print("=== Running T0 --mode self_test (CPU only) ===")
    rng = np.random.default_rng(202612049)
    n_tr, n_ev, d, k = 300, 120, 48, 16
    # Plant 8 shared latent factors + 8 private factors in target
    Z_sh_tr = rng.standard_normal((n_tr, 8))
    Z_sh_ev = rng.standard_normal((n_ev, 8))
    Z_own_tr = rng.standard_normal((n_tr, 8))
    Z_own_ev = rng.standard_normal((n_ev, 8))
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    X_t_tr = Z_sh_tr @ Q[:, :8].T * 3.0 + Z_own_tr @ Q[:, 8:16].T * 3.0 + rng.standard_normal((n_tr, d)) * 0.1
    X_t_ev = Z_sh_ev @ Q[:, :8].T * 3.0 + Z_own_ev @ Q[:, 8:16].T * 3.0 + rng.standard_normal((n_ev, d)) * 0.1
    # 4 other families see only Z_sh rotated + independent private noise
    others_tr, others_ev = [], []
    for _ in range(4):
        R, _ = np.linalg.qr(rng.standard_normal((k, k)))
        o_tr = np.hstack([Z_sh_tr * 3.0, rng.standard_normal((n_tr, k - 8)) * 0.4]) @ R.T
        o_ev = np.hstack([Z_sh_ev * 3.0, rng.standard_normal((n_ev, k - 8)) * 0.4]) @ R.T
        others_tr.append(o_tr)
        others_ev.append(o_ev)
    C_tr, C_ev = fit_gpa_train_and_apply_eval(others_tr, others_ev)
    _, V_k, rms, Ztr = fit_pca(X_t_tr, k)
    Zev = apply_pca(X_t_ev, X_t_tr.mean(0, keepdims=True), V_k, rms)
    folds = np.arange(n_tr, dtype=np.int32) % 2
    dec = fit_item96_ridge_shared_own(C_tr, Ztr, C_ev, Zev, folds)
    boot_i = rng.integers(0, n_ev, size=(500, n_ev))
    riso, rpca = compute_random_direction_baselines(V_k, Zev, dec["Y_sh_ev"], dec["Y_own_ev"], 1)
    sc_sh = score_direction_in_shared_own(Q[:, 0], V_k, Zev, dec["Y_sh_ev"], dec["Y_own_ev"], boot_i, riso, rpca)
    sc_own = score_direction_in_shared_own(Q[:, 10], V_k, Zev, dec["Y_sh_ev"], dec["Y_own_ev"], boot_i, riso, rpca)
    assert sc_sh["shared_r2_along_edit"] > 0.85, sc_sh
    assert sc_own["shared_r2_along_edit"] < 0.15, sc_own
    print(f"  [PASS] Planted shared dir r2={sc_sh['shared_r2_along_edit']:.4f} vs planted own dir r2={sc_own['shared_r2_along_edit']:.4f}")
    print("SELF_TEST_ALL_PASSED_OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Universal Edit Hub T0: Shareability Forecast (CPU only, pre-run prediction)")
    ap.add_argument("--mode", required=True, choices=("self_test", "run"))
    ap.add_argument("--sec41-dir", type=Path, default=Path("/tmp/sec41_states"))
    ap.add_argument("--ladder-pack-npz", type=Path, default=Path("/tmp/item167_t1c_r0_teacher_pack_local.npz"))
    ap.add_argument("--facts-map-npz", type=Path, default=Path("/tmp/facts_rotation_gemma_to_qwen_bf16.npz"))
    ap.add_argument("--house-l17-npz", type=Path, default=Path("/tmp/HOUSE_L17.npz"))
    ap.add_argument("--caps-e4b-npz", type=Path, default=Path("/tmp/caps_e4b.npz"))
    ap.add_argument("--house-base-dir", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=Path("/tmp/exploratory_hub_t0_shareability_forecast_report.json"))
    args = ap.parse_args()
    if args.mode == "self_test":
        run_self_test()
    else:
        run_t0_cpu(args)


if __name__ == "__main__":
    main()
