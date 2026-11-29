"""Exploratory Measurement 3: Weighted Consensus (Section 4.1 Prose + Unified Myth & Code Ladders).

STATUS: EXPLORATORY_UNREGISTERED. Committed prior to execution. Queued behind Phase A Tier 1.

Repeats the Paper Section 4.1 (prose: 30% C5/C4 & 50% C3_50/C4_50) and Unified Ladder protocols
(Exp 264 World Myth 5-fam x 6 depths 15/30/50/70/85/90%; Exp 267 Code 5-fam x 6 depths
15/30/50/70/85/90%) with non-negative, sum-to-one family weights `w` (`w_k >= 0, sum_k w_k = 1`)
fitted STRICTLY on each outer fold's fit split only:

  Two zero-leakage fit-split weighting schemes (each reported in BOTH `per_depth` AND `global`
  cross-depth versions, alongside the exact equal-weight GPA baseline):
    1. `weighted_loo_fit` (target-agnostic): chooses `w in Delta^{K-1}` strictly on the fit split
       by minimizing leave-one-teacher-out consensus reconstruction MSE across the K aligned
       teacher families (zero access to the held-out blind target family).
    2. `weighted_innercv_fit` (target-aware fit-split inner CV): chooses `w in Delta^{K-1}` via
       2-fold inner group-aware CV strictly inside the outer train fold `(Z_tr, Y_tr)` (zero
       access to the held-out test fold; exact same fit-split access as every transfer map).

Reports `weighted_consensus - best_single_teacher` (under BOTH selection rules: best-per-depth
in-sample max AND fixed pre-selected teacher) AND `weighted_consensus - equal_weight_consensus`
with 10k paired group-bootstrap 95% CIs across rotation-only Procrustes, per-axis-scale
Procrustes, and Ridge at EVERY depth on prose, myth, and code, plus learned family weights.
"""
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[5]
RIG_DIR = Path(__file__).resolve().parent.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(REPO_ROOT.parent)))

E258_DIR = SYS_ROOT / "exp258_code_lattice"
E264_DIR = SYS_ROOT / "exp264_world_myth_jung"
E267_DIR = SYS_ROOT / "exp267_code_5fam_6depth"
FLUENT_DIR = REPO_ROOT / "bench" / "archetypes" / "fluent"
for p in (str(E258_DIR), str(E264_DIR), str(FLUENT_DIR), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import extract_and_align_code_lattice as cl  # noqa: E402
import run_section2_1_lexical_lattice_baselines as s21  # noqa: E402
import run_unified_ridge_procrustes_ladder_cpu as ul  # noqa: E402

ALPHAS = ul.ALPHAS


def project_simplex(v: np.ndarray) -> np.ndarray:
    """Exact Euclidean projection onto the probability simplex {w >= 0, sum(w) = 1}."""
    v = np.asarray(v, dtype=np.float64)
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    rho = int(ind[cond][-1])
    theta = cssv[cond][-1] / float(rho)
    return np.maximum(v - theta, 0.0)


def fit_gpa_rotations_train_only(X_tr_list, X_ev_list=None, n_iters=10):
    """Exact train-fold-only GPA matching `cl.gpa_consensus` (RMS=1.0 scaling, ZERO test-fold access!).
    Returns aligned train matrices `[Z_tr_k]` and (if given) aligned eval matrices `[Z_ev_k]`."""
    K = len(X_tr_list)
    C = X_tr_list[0].copy()
    for _ in range(n_iters):
        aligned = []
        for k in range(K):
            params = cl.fit_procrustes_map(X_tr_list[k], C)
            aligned.append(cl.apply_procrustes_map(X_tr_list[k], params))
        C = np.mean(aligned, axis=0)
        C = C - C.mean(axis=0, keepdims=True)
        C = C / max(1e-12, float(np.sqrt(np.mean(C ** 2))))
    Z_tr_al, Z_ev_al = [], []
    for k in range(K):
        params = cl.fit_procrustes_map(X_tr_list[k], C)
        Z_tr_al.append(cl.apply_procrustes_map(X_tr_list[k], params))
        if X_ev_list is not None:
            Z_ev_al.append(cl.apply_procrustes_map(X_ev_list[k], params))
    return Z_tr_al, (Z_ev_al if X_ev_list is not None else None)


def fit_simplex_weights_quad(Q: np.ndarray, b: np.ndarray, n_iters: int = 400) -> np.ndarray:
    """Minimize 0.5 w^T Q w - b^T w over the probability simplex {w >= 0, sum(w) = 1} via Nesterov PGD."""
    K = Q.shape[0]
    Q_sym = 0.5 * (Q + Q.T)
    L = max(1e-12, float(np.linalg.eigvalsh(Q_sym)[-1]))
    step = 1.0 / L
    w = np.full(K, 1.0 / K, dtype=np.float64)
    y = w.copy()
    for t in range(1, n_iters + 1):
        grad = Q_sym @ y - b
        w_new = project_simplex(y - step * grad)
        y = w_new + ((t - 1.0) / (t + 2.0)) * (w_new - w)
        w = w_new
    return w / max(1e-12, float(w.sum()))


def fit_loo_teacher_simplex_weights(Z_tr_list_by_depth):
    """Target-agnostic fit-split simplex weights `w in Delta^{K-1}`.
    Given list of depths (length 1 for per-depth, or D for global), each containing K aligned
    fit-split teacher matrices `Z_k`, minimizes:
        sum_{d} sum_{j=1}^K || sum_{k != j} w_k Z_{d,k} - (1 - w_j) Z_{d,j} ||_F^2
    which equals sum_d sum_j || sum_k w_k (Z_{d,k} - Z_{d,j}) ||_F^2 = w^T Q w,
    where Q_{ab} = sum_d sum_j <Z_{d,a} - Z_{d,j}, Z_{d,b} - Z_{d,j}>_F!
    Note: Exact closed-form convex quadratic over the simplex with zero target-family access!"""
    K = len(Z_tr_list_by_depth[0])
    Q = np.zeros((K, K), dtype=np.float64)
    for Z_list in Z_tr_list_by_depth:
        # Pairwise Gram M_{ab} = <Z_a, Z_b>_F
        M = np.zeros((K, K), dtype=np.float64)
        for a in range(K):
            for b in range(a, K):
                val = float(np.sum(Z_list[a] * Z_list[b]))
                M[a, b] = val
                M[b, a] = val
        # sum_j (Z_a - Z_j) . (Z_b - Z_j) = K*M_ab - sum_j M_aj - sum_j M_jb + sum_j M_jj
        row_sum = M.sum(axis=1)
        tr_M = float(np.trace(M))
        for a in range(K):
            for b in range(K):
                Q[a, b] += K * M[a, b] - row_sum[a] - row_sum[b] + tr_M
    return fit_simplex_weights_quad(Q, np.zeros(K, dtype=np.float64))


def fit_innercv_target_simplex_weights(Z_tr_by_depth, Y_tr_by_depth, grps_tr, seed=2026):
    """Target-aware fit-split inner-CV simplex weights `w in Delta^{K-1}` (ZERO test-fold access!).
    Splits the fit split into 2 inner group-aware folds; on each inner fold, fits exact Ridge
    predictions `P_{d,k}` from each individual teacher `Z_{d,k}` to `Y_d`, then fits simplex
    weights `w >= 0, sum(w) = 1` minimizing sum_d || sum_k w_k P_{d,k} - Y_d ||_F^2 strictly on
    inner-CV held-out predictions! (Convex quadratic in `w` on inner OOF predictions.)"""
    K = len(Z_tr_by_depth[0])
    uniq = sorted(set(grps_tr))
    rng = random.Random(seed)
    rng.shuffle(uniq)
    gf = {g: (0 if i < len(uniq) // 2 else 1) for i, g in enumerate(uniq)}
    iflds = np.array([gf[g] for g in grps_tr], dtype=np.int32)

    Q = np.zeros((K, K), dtype=np.float64)
    b = np.zeros(K, dtype=np.float64)
    for Z_list, Y in zip(Z_tr_by_depth, Y_tr_by_depth):
        preds = [np.zeros_like(Y) for _ in range(K)]
        for k in range(K):
            Zk = Z_list[k]
            for itf in (0, 1):
                itr, ite = iflds != itf, iflds == itf
                mx = Zk[itr].mean(0, keepdims=True)
                my = Y[itr].mean(0, keepdims=True)
                Xc_tr = Zk[itr] - mx
                Xc_te = Zk[ite] - mx
                G_tr = Xc_tr @ Xc_tr.T
                G_te = Xc_te @ Xc_tr.T
                a_star = s21.select_alpha_inner_cv(G_tr, Y[itr], [grps_tr[i] for i in np.flatnonzero(itr)], alphas=ALPHAS)
                coef = np.linalg.solve(G_tr + a_star * np.eye(G_tr.shape[0]), Y[itr] - my)
                preds[k][ite] = my + G_te @ coef
        # Center Y for scale normalization across depths
        yc = Y - Y.mean(0, keepdims=True)
        scale = max(1e-12, float(np.sum(yc * yc)))
        for a_i in range(K):
            b[a_i] += float(np.sum(preds[a_i] * Y)) / scale
            for b_i in range(a_i, K):
                val = float(np.sum(preds[a_i] * preds[b_i])) / scale
                Q[a_i, b_i] += val
                if a_i != b_i:
                    Q[b_i, a_i] += val
    return fit_simplex_weights_quad(Q, b)


def eval_3maps_from_fold_features(X_by_tf, Y, folds, grps, g_ids, n_groups):
    """Evaluate rotation-only Procrustes, per-axis-scale Procrustes, and Ridge when `(X_tr, X_te)`
    is already constructed strictly from outer train-fold parameters for each fold `tf in (0, 1)`."""
    N = Y.shape[0]
    out = {}
    for mode in ("procrustes", "procrustes_per_axis_scale", "ridge"):
        pred_all = np.zeros_like(Y)
        hits_all = np.zeros(N, dtype=np.float64)
        for tf in (0, 1):
            tr, te = folds != tf, folds == tf
            X_tr, X_te = X_by_tf[tf]
            if mode == "procrustes":
                params = cl.fit_procrustes_map(X_tr, Y[tr])
                pred_te = cl.apply_procrustes_map(X_te, params)
            elif mode == "procrustes_per_axis_scale":
                params = ul.fit_procrustes_per_axis_scale(X_tr, Y[tr])
                pred_te = ul.apply_procrustes_per_axis_scale(X_te, params)
            else:
                mx = X_tr.mean(0, keepdims=True)
                my = Y[tr].mean(0, keepdims=True)
                Xc_tr = X_tr - mx
                Xc_te = X_te - mx
                G_tr = Xc_tr @ Xc_tr.T
                G_te = Xc_te @ Xc_tr.T
                a_star = s21.select_alpha_inner_cv(G_tr, Y[tr], [grps[i] for i in np.flatnonzero(tr)], alphas=ALPHAS)
                coef = np.linalg.solve(G_tr + a_star * np.eye(G_tr.shape[0]), Y[tr] - my)
                pred_te = my + G_te @ coef
            pred_all[te] = pred_te
            pn = pred_te / np.maximum(1e-12, np.linalg.norm(pred_te, axis=1, keepdims=True))
            tn = Y[te] / np.maximum(1e-12, np.linalg.norm(Y[te], axis=1, keepdims=True))
            sim = pn @ tn.T
            diag = np.diag(sim)[:, None]
            sb = (sim > diag + 1e-12).sum(axis=1)
            tied = (np.abs(sim - diag) <= 1e-12).sum(axis=1)
            hits_all[te] = np.where(sb == 0, 1.0 / np.maximum(1, tied), 0.0)
        mu_y = Y.mean(axis=0, keepdims=True)
        sse_pt = np.sum((Y - pred_all) ** 2, axis=1)
        sst_pt = np.sum((Y - mu_y) ** 2, axis=1)
        r2 = 1.0 - float(sse_pt.sum()) / max(1e-12, float(sst_pt.sum()))
        top1 = float(hits_all.mean())
        out[mode] = {
            "r2_frob": round(r2, 5),
            "top1": round(top1, 5),
            "g_sse": np.bincount(g_ids, weights=sse_pt, minlength=n_groups),
            "g_sst": np.bincount(g_ids, weights=sst_pt, minlength=n_groups),
            "g_hit": np.bincount(g_ids, weights=hits_all, minlength=n_groups),
            "g_cnt": np.bincount(g_ids, minlength=n_groups).astype(np.float64),
        }
    return out


def run_weighted_consensus_suite(name, depths, teacher_keys, blind_keys, X_by_d_k, Y_by_d_bk, folds, grps, g_ids, n_groups, fixed_ref_teacher):
    """Run equal-weight GPA, per-depth & global LOO-fit weighted GPA, and per-depth & global
    inner-CV-fit weighted GPA across all `depths`, comparing every consensus variant against
    both best-single-teacher (per-depth max & fixed preselected) and equal-weight GPA."""
    K = len(teacher_keys)
    modes = ("procrustes", "procrustes_per_axis_scale", "ridge")

    # 1. Fit GPA rotations strictly inside each outer fold (tf in 0, 1) for every depth
    Z_al = {d: {} for d in depths}
    for d in depths:
        for tf in (0, 1):
            tr, te = folds != tf, folds == tf
            z_tr, z_te = fit_gpa_rotations_train_only(
                [X_by_d_k[d][k][tr] for k in teacher_keys],
                [X_by_d_k[d][k][te] for k in teacher_keys],
                n_iters=10,
            )
            Z_al[d][tf] = (z_tr, z_te)

    # 2. Fit global (shared across all depths) simplex weights strictly inside each outer fold
    w_loo_global = {}
    w_icv_global = {bk: {} for bk in blind_keys}
    for tf in (0, 1):
        tr = folds != tf
        grps_tr = [grps[i] for i in np.flatnonzero(tr)]
        w_loo_global[tf] = fit_loo_teacher_simplex_weights([Z_al[d][tf][0] for d in depths])
        for bk in blind_keys:
            w_icv_global[bk][tf] = fit_innercv_target_simplex_weights(
                [Z_al[d][tf][0] for d in depths],
                [Y_by_d_bk[d][bk][tr] for d in depths],
                grps_tr,
                seed=2026 + tf,
            )

    suite_out = {
        "name": name,
        "depths": list(depths),
        "teacher_keys": list(teacher_keys),
        "blind_keys": list(blind_keys),
        "fixed_ref_teacher": fixed_ref_teacher,
        "global_weights_by_fold": {
            "loo_fit": {f"fold{tf}": {k: round(float(w_loo_global[tf][i]), 4) for i, k in enumerate(teacher_keys)} for tf in (0, 1)},
            "innercv_fit": {
                bk: {f"fold{tf}": {k: round(float(w_icv_global[bk][tf][i]), 4) for i, k in enumerate(teacher_keys)} for tf in (0, 1)}
                for bk in blind_keys
            },
        },
        "by_depth": {},
    }

    variants = ("equal_gpa", "weighted_loo_per_depth", "weighted_loo_global", "weighted_innercv_per_depth", "weighted_innercv_global")
    for d in depths:
        w_loo_d = {tf: fit_loo_teacher_simplex_weights([Z_al[d][tf][0]]) for tf in (0, 1)}
        w_icv_d = {bk: {} for bk in blind_keys}
        for tf in (0, 1):
            tr = folds != tf
            grps_tr = [grps[i] for i in np.flatnonzero(tr)]
            for bk in blind_keys:
                w_icv_d[bk][tf] = fit_innercv_target_simplex_weights([Z_al[d][tf][0]], [Y_by_d_bk[d][bk][tr]], grps_tr, seed=3000 + d + tf)

        # Evaluate single teachers + all 5 consensus variants
        raw_m = {m: {cand: {} for cand in list(teacher_keys) + list(variants)} for m in modes}
        for tk in teacher_keys:
            X_tf = {tf: (X_by_d_k[d][tk][folds != tf], X_by_d_k[d][tk][folds == tf]) for tf in (0, 1)}
            for bk in blind_keys:
                res_3 = eval_3maps_from_fold_features(X_tf, Y_by_d_bk[d][bk], folds, grps, g_ids, n_groups)
                for m in modes:
                    raw_m[m][tk][bk] = res_3[m]

        for vname in variants:
            for bk in blind_keys:
                X_tf = {}
                for tf in (0, 1):
                    if vname == "equal_gpa":
                        w = np.full(K, 1.0 / K, dtype=np.float64)
                    elif vname == "weighted_loo_per_depth":
                        w = w_loo_d[tf]
                    elif vname == "weighted_loo_global":
                        w = w_loo_global[tf]
                    elif vname == "weighted_innercv_per_depth":
                        w = w_icv_d[bk][tf]
                    else:
                        w = w_icv_global[bk][tf]
                    z_tr_list, z_te_list = Z_al[d][tf]
                    X_tr_raw = sum(w[i] * z_tr_list[i] for i in range(K))
                    X_te_raw = sum(w[i] * z_te_list[i] for i in range(K))
                    tr_mu = X_tr_raw.mean(axis=0, keepdims=True)
                    tr_rms = max(1e-12, float(np.sqrt(np.mean((X_tr_raw - tr_mu) ** 2))))
                    X_tr_w = (X_tr_raw - tr_mu) / tr_rms
                    X_te_w = (X_te_raw - tr_mu) / tr_rms
                    X_tf[tf] = (X_tr_w, X_te_w)
                res_3 = eval_3maps_from_fold_features(X_tf, Y_by_d_bk[d][bk], folds, grps, g_ids, n_groups)
                for m in modes:
                    raw_m[m][vname][bk] = res_3[m]

        # Pub metrics + 10k paired group-bootstrap CIs vs best single teacher (both rules) & vs equal_gpa
        depth_out = {
            "per_depth_weights_by_fold": {
                "loo_fit": {f"fold{tf}": {k: round(float(w_loo_d[tf][i]), 4) for i, k in enumerate(teacher_keys)} for tf in (0, 1)},
                "innercv_fit": {
                    bk: {f"fold{tf}": {k: round(float(w_icv_d[bk][tf][i]), 4) for i, k in enumerate(teacher_keys)} for tf in (0, 1)}
                    for bk in blind_keys
                },
            },
            "by_map": {},
        }
        for m in modes:
            mean_r2 = {cand: round(float(np.mean([raw_m[m][cand][bk]["r2_frob"] for bk in blind_keys])), 5) for cand in list(teacher_keys) + list(variants)}
            best_t = max(teacher_keys, key=lambda k: mean_r2[k])
            contrasts = {}
            for vname in variants:
                contrasts[f"{vname}_minus_best_single_{best_t}"] = ul.paired_group_boot_diff(raw_m[m][vname], raw_m[m][best_t], seed=2026 + d)
                contrasts[f"{vname}_minus_fixed_ref_{fixed_ref_teacher}"] = ul.paired_group_boot_diff(raw_m[m][vname], raw_m[m][fixed_ref_teacher], seed=2126 + d)
                if vname != "equal_gpa":
                    contrasts[f"{vname}_minus_equal_gpa"] = ul.paired_group_boot_diff(raw_m[m][vname], raw_m[m]["equal_gpa"], seed=2226 + d)
            depth_out["by_map"][m] = {
                "mean_r2_frob": mean_r2,
                "best_single_teacher": best_t,
                "contrasts_10k_group_boot": contrasts,
            }
        suite_out["by_depth"][f"d{d}"] = depth_out
        eq_r = depth_out["by_map"]["ridge"]["mean_r2_frob"]["equal_gpa"]
        bt = depth_out["by_map"]["ridge"]["best_single_teacher"]
        bt_r = depth_out["by_map"]["ridge"]["mean_r2_frob"][bt]
        wl_r = depth_out["by_map"]["ridge"]["mean_r2_frob"]["weighted_loo_per_depth"]
        wi_r = depth_out["by_map"]["ridge"]["mean_r2_frob"]["weighted_innercv_per_depth"]
        print(f"  [{name} d={d:2d}% RIDGE] best({bt})={bt_r:.5f} | eq_gpa={eq_r:.5f} ({eq_r-bt_r:+.5f}) | w_loo={wl_r:.5f} ({wl_r-bt_r:+.5f}) | w_icv={wi_r:.5f} ({wi_r-bt_r:+.5f})", flush=True)
    return suite_out


def main():
    t0 = time.time()
    import plato_data as pd_mod
    import extract_world_myth_5fam_mlx as e264

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "description": (
            "Weighted consensus (non-negative simplex weights fitted strictly on fit split only, both "
            "target-agnostic LOO-teacher and target-aware inner-CV, per-depth and global across depths) "
            "compared against equal-weight GPA and best single teacher across prose (Sec. 4.1), "
            "World Myth (6 depths), and Code (6 depths)."
        ),
        "suites": {},
    }

    # --- 1. Paper Section 4.1 Prose (30% C5 & 50% C4_50, exact 3,192 clauses, seed=2288) ---
    print("=== SUITE 1: Paper Sec. 4.1 Prose (30% C5 & 50% C4_50) ===", flush=True)
    plato_dir = SYS_ROOT / "bench" / "archetypes" / "fluent" / "plato"
    train_rows = [json.loads(l) for l in open(plato_dir / "passages.jsonl")]
    eval_rows = [json.loads(l) for l in open(plato_dir / "eval_passages.jsonl")]
    tk = pd_mod.load_bpe8k()
    bpe_enc = lambda s: tk.encode(s).ids
    c5_keys = list(pd_mod.CONSENSUS_KEYS)
    blinds = list(pd_mod.BLIND_KEYS)
    all_keys = c5_keys + blinds
    raw = {k: {fld: d[fld] for fld in d.files} for k, d in ((kk, np.load(plato_dir / f"raw_{kk}.npz")) for kk in all_keys)}

    tr_keep_masks = {k: [] for k in all_keys}
    for r_i, r in enumerate(train_rows):
        n_seg = len(r["segs"])
        b_ids, b_pts = pd_mod.boundary_token_indices(bpe_enc, r["segs"])
        ok = (2 <= len(b_ids) <= 512 and len(b_pts) == n_seg and all(bool(raw[k]["tr_ok"][r_i]) and int(raw[k]["tr_cnt"][r_i]) == n_seg for k in all_keys))
        for k in all_keys:
            tr_keep_masks[k].extend([ok] * int(raw[k]["tr_cnt"][r_i]))

    ev_keep_masks = {k: [] for k in all_keys}
    ev_pt_groups, ev_pt_domains = [], []
    for r_i, r in enumerate(eval_rows):
        n_seg = len(r["segs"])
        b_ids, b_pts = pd_mod.boundary_token_indices(bpe_enc, r["segs"])
        ok = (2 <= len(b_ids) <= 512 and len(b_pts) == n_seg and all(bool(raw[k]["ev_ok"][r_i]) and int(raw[k]["ev_cnt"][r_i]) == n_seg for k in all_keys))
        for k in all_keys:
            ev_keep_masks[k].extend([ok] * int(raw[k]["ev_cnt"][r_i]))
        if ok:
            for _ in range(n_seg):
                ev_pt_groups.append(r.get("group_id", ""))
                ev_pt_domains.append(r.get("domain", ""))

    Y30_ev = {}
    for k in all_keys:
        _, Y30_ev[k], _ = pd_mod.pca_project(raw[k]["tr_pts"][np.array(tr_keep_masks[k], dtype=bool)].astype(np.float64), raw[k]["ev_pts"][np.array(ev_keep_masks[k], dtype=bool)].astype(np.float64), d_out=256)

    dom_groups = defaultdict(list)
    seen_g = set()
    for g, dm in zip(ev_pt_groups, ev_pt_domains):
        if g not in seen_g:
            seen_g.add(g); dom_groups[dm].append(g)
    g_fold = {}
    rng = random.Random(2288)
    for dm in sorted(dom_groups):
        gs = list(dom_groups[dm]); rng.shuffle(gs)
        half = len(gs) // 2
        for i, g in enumerate(gs):
            g_fold[g] = 0 if i < half else 1
    folds_p = np.array([g_fold[g] for g in ev_pt_groups], dtype=np.int32)
    uniq_gp = sorted(set(ev_pt_groups))
    g_to_idx_p = {g: i for i, g in enumerate(uniq_gp)}
    g_ids_p = np.array([g_to_idx_p[g] for g in ev_pt_groups], dtype=np.int32)

    report["suites"]["prose_sec4_1_30pct_C5"] = run_weighted_consensus_suite(
        "prose_sec4_1_30pct_C5", (30,), c5_keys, blinds,
        {30: {k: Y30_ev[k] for k in c5_keys}}, {30: {bk: Y30_ev[bk] for bk in blinds}},
        folds_p, ev_pt_groups, g_ids_p, len(uniq_gp), fixed_ref_teacher="mistral7b",
    )

    # Prose 50% (shared 4-teacher family lineup across 30% and 50%)
    d50_dir = plato_dir / "depth50_distill"
    keys_50_t = ["gemma4_e4b", "qwen35_9b", "llama31_8b", "mistral7b"]
    raw50 = {k: np.load(d50_dir / f"raw50_{k}.npz") for k in keys_50_t + blinds}
    n_tr50 = len(raw50["mistral7b"]["tr_ok"])
    tr50_keep = {k: [] for k in keys_50_t + blinds}
    for i in range(n_tr50):
        cnt0 = int(raw50["mistral7b"]["tr_cnt"][i])
        ok = all(bool(raw50[k]["tr_ok"][i]) and int(raw50[k]["tr_cnt"][i]) == cnt0 for k in keys_50_t + blinds)
        for k in keys_50_t + blinds:
            tr50_keep[k].extend([ok] * int(raw50[k]["tr_cnt"][i]))
    Y50_ev = {}
    for k in keys_50_t + blinds:
        _, Y50_ev[k], _ = pd_mod.pca_project(raw50[k]["tr_pts"][np.array(tr50_keep[k], dtype=bool)].astype(np.float64), raw50[k]["ev_pts"].astype(np.float64), d_out=256)
    report["suites"]["prose_sec4_1_30_50_C4"] = run_weighted_consensus_suite(
        "prose_sec4_1_30_50_C4", (30, 50), keys_50_t, blinds,
        {30: {k: Y30_ev[k] for k in keys_50_t}, 50: {k: Y50_ev[k] for k in keys_50_t}},
        {30: {bk: Y30_ev[bk] for bk in blinds}, 50: {bk: Y50_ev[bk] for bk in blinds}},
        folds_p, ev_pt_groups, g_ids_p, len(uniq_gp), fixed_ref_teacher="mistral7b",
    )

    # --- 2 & 3. Unified Ladder: Exp 264 World Myth (6 depths) & Exp 267 Code (6 depths) ---
    _, tok_q = s21.load_qwen06b_embeddings()
    t5_5f = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b")
    blinds_5f = ("phi4_mini", "olmo3_7b")
    depths_6 = (15, 30, 50, 70, 85, 90)

    print("\n=== SUITE 2: Exp 264 World Myth (5-Fam x 6 Depths) ===", flush=True)
    d264 = dict(np.load(E264_DIR / "targets_world_myth_5fam_gcca_gpa.npz", allow_pickle=True))
    m264 = ul.load_teacher_eval_matrices_5fam(
        E264_DIR / "cache", "raw_world_myth", E264_DIR / "data" / "world_myth_train.jsonl", E264_DIR / "data" / "world_myth_eval.jsonl",
        d264, depths_6, tok_q, stratify_fn=lambda rs: e264.stratify_balanced(rs, per_work=100),
    )
    grps_264 = [str(x) for x in d264["ev_pt_groups"]]
    folds_264, uniq_264, g_ids_264 = ul.make_2fold_groups(grps_264)
    report["suites"]["world_myth_5fam_6depth"] = run_weighted_consensus_suite(
        "world_myth_5fam_6depth", depths_6, t5_5f, blinds_5f,
        {d: {k: m264[d][k] for k in t5_5f} for d in depths_6},
        {d: {bk: d264[f"{bk}_{d}_ev"].astype(np.float64) for bk in blinds_5f} for d in depths_6},
        folds_264, grps_264, g_ids_264, len(uniq_264), fixed_ref_teacher="mistral7b",
    )

    print("\n=== SUITE 3: Exp 267 Code (5-Fam x 6 Depths) ===", flush=True)
    e261_dir = SYS_ROOT / "exp261_whole_model"
    d267 = dict(np.load(E267_DIR / "targets_code_5fam_6depth_gcca_gpa.npz", allow_pickle=True))
    m267 = ul.load_teacher_eval_matrices_5fam(
        E267_DIR / "cache", "raw_code5f", e261_dir / "code_train_ast_dense.jsonl", e261_dir / "code_eval_ast_dense.jsonl",
        d267, depths_6, tok_q, stratify_fn=None,
    )
    grps_267 = [str(x) for x in d267["ev_pt_groups"]]
    folds_267, uniq_267, g_ids_267 = ul.make_2fold_groups(grps_267)
    report["suites"]["code_5fam_6depth"] = run_weighted_consensus_suite(
        "code_5fam_6depth", depths_6, t5_5f, blinds_5f,
        {d: {k: m267[d][k] for k in t5_5f} for d in depths_6},
        {d: {bk: d267[f"{bk}_{d}_ev"].astype(np.float64) for bk in blinds_5f} for d in depths_6},
        folds_267, grps_267, g_ids_267, len(uniq_267), fixed_ref_teacher="llama31_8b",
    )

    report["elapsed_sec"] = round(time.time() - t0, 1)
    out_p = JPL_V4 / "exploratory_weighted_consensus_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\n[DONE] Saved {out_p} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
