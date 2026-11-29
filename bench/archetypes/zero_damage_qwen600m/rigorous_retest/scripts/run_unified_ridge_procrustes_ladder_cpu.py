"""Unified Same-Ruler Ladder: Position -> Best Surface (incl. order-preserving k=1,4,16 & last16_pca1024)
-> Base Qwen3-0.6B Student -> Best Single Teacher -> Consensus (GPA 3-Family & 5-Family) under BOTH
IDENTICAL Ridge AND Procrustes maps, with 10k Paired Group-Bootstrap 95% CIs for Consensus - Best Single Teacher!

Covers ALL 6 depths (15, 30, 50, 70, 85, 90%) on BOTH:
  - Exp 267 Code 5-Fam 6-Depth (399 functions, 4,279 AST checkpoints)
  - Exp 264 World Myth 5-Fam 6-Depth (380 passages, 2,750 checkpoints)
  - Plus Exp 258 Code 3-Fam (399 functions, 2,951 AST checkpoints, depths 30/50/70%)

Ruler consistency:
  - Exact same 2-fold group-aware split (`seed = 2588`) for EVERY rung and BOTH maps!
  - Exact same 3-fold inner group CV for Ridge `alpha` strictly inside each train fold!
  - Exact same within-test-fold Top-1 retrieval definition (matching `eval_oof_2fold`) for EVERY rung!
  - Addition 2: `last16_pca1024` (and `+pos`): exact 1,024-dim PCA of concatenated `last16` embeddings
    fitted strictly on each train fold via dual Gram eigendecomposition!
  - Refinement: 10,000 paired group-bootstrap 95% CIs (resampled over unique functions/passages) for
    `GPA_5Fam - best_single_teacher` and `GPA_3Fam - best_single_teacher` (`r2_frob` & `top1`) at every
    depth under BOTH Procrustes AND Ridge!
"""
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
for p in (str(E258_DIR), str(E264_DIR), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import extract_and_align_code_lattice as cl  # noqa: E402
import run_section2_1_lexical_lattice_baselines as s21  # noqa: E402

ALPHAS = [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]


def make_2fold_groups(grps):
    uniq = sorted(set(grps))
    rng = random.Random(2588)
    rng.shuffle(uniq)
    gf = {g: (0 if ii < len(uniq) // 2 else 1) for ii, g in enumerate(uniq)}
    folds = np.array([gf[g] for g in grps], dtype=np.int32)
    g_to_idx = {g: i for i, g in enumerate(uniq)}
    g_ids = np.array([g_to_idx[g] for g in grps], dtype=np.int32)
    return folds, uniq, g_ids


def score_oof_ridge_gram(grams_by_tf, Y, folds, grps, g_ids, n_groups):
    """Identical 2-fold group-aware OOF Ridge + 3-fold inner group CV returning metrics & per-group SSE/SST/hits."""
    N = Y.shape[0]
    pred_all = np.zeros_like(Y)
    hits_all = np.zeros(N, dtype=np.float64)
    chosen_a = []
    for tf in (0, 1):
        tr, te = folds != tf, folds == tf
        G_tr, G_te = grams_by_tf[tf]
        grps_tr = [grps[i] for i in np.flatnonzero(tr)]
        a_star = s21.select_alpha_inner_cv(G_tr, Y[tr], grps_tr, alphas=ALPHAS)
        chosen_a.append(a_star)
        my = Y[tr].mean(0, keepdims=True)
        coef = np.linalg.solve(G_tr + a_star * np.eye(G_tr.shape[0], dtype=np.float64), Y[tr] - my)
        pred_te = my + G_te @ coef
        pred_all[te] = pred_te
        # Exact within-test-fold Top-1 matching `eval_oof_2fold`!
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
    g_sse = np.bincount(g_ids, weights=sse_pt, minlength=n_groups)
    g_sst = np.bincount(g_ids, weights=sst_pt, minlength=n_groups)
    g_hit = np.bincount(g_ids, weights=hits_all, minlength=n_groups)
    g_cnt = np.bincount(g_ids, minlength=n_groups).astype(np.float64)
    return {
        "r2_frob": round(r2, 5), "top1": round(top1, 5), "chosen_alphas": chosen_a,
        "g_sse": g_sse, "g_sst": g_sst, "g_hit": g_hit, "g_cnt": g_cnt,
    }


def fit_procrustes_per_axis_scale(X_tr, Y_tr, n_iters=25):
    """Intermediate map strictly fitted on train fold: orthogonal rotation + ONE scale per source principal axis.
    Minimizes || ((X_tr - mx) V_s diag(g)) R - (Y_tr - my) ||_F^2 via exact closed-form alternating minimization
    (columns of Z = (X_tr - mx) V_s are mutually orthogonal, so per-axis scales g_j decouple exactly!)."""
    X_tr = np.asarray(X_tr, dtype=np.float64)
    Y_tr = np.asarray(Y_tr, dtype=np.float64)
    d_y = Y_tr.shape[1]
    mx = X_tr.mean(axis=0, keepdims=True)
    my = Y_tr.mean(axis=0, keepdims=True)
    Xc = X_tr - mx
    Yc = Y_tr - my
    _, _, Vt_s = np.linalg.svd(Xc, full_matrices=False)
    V_s = Vt_s[:d_y].T  # (d_x, d_y) top source principal axes fitted strictly on train fold
    Z = Xc @ V_s        # (n_tr, d_y) with exact orthogonal columns
    z_sq = np.maximum(1e-12, np.sum(Z * Z, axis=0))

    U0, _, Vt0 = np.linalg.svd(Z.T @ Yc, full_matrices=False)
    R = U0 @ Vt0
    g = np.sum(Z * (Yc @ R.T), axis=0) / z_sq
    for _ in range(n_iters):
        U, _, Vt = np.linalg.svd((Z * g[None, :]).T @ Yc, full_matrices=False)
        R = U @ Vt
        g = np.sum(Z * (Yc @ R.T), axis=0) / z_sq
    return {"mx": mx, "my": my, "V_s": V_s, "g": g, "R": R}


def apply_procrustes_per_axis_scale(X_te, params):
    Z_te = (np.asarray(X_te, dtype=np.float64) - params["mx"]) @ params["V_s"]
    return params["my"] + (Z_te * params["g"][None, :]) @ params["R"]


def score_oof_procrustes(X, Y, folds, g_ids, n_groups, per_axis_scale=False):
    """Exact 2-fold group-aware OOF Procrustes map (global scale or per-axis-scale) returning metrics & per-group SSE/SST/hits.
       If X.shape[1] != Y.shape[1], fits 256-dim PCA strictly on each train fold first (for 1024-dim student states)."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    N = Y.shape[0]
    pred_all = np.zeros_like(Y)
    hits_all = np.zeros(N, dtype=np.float64)
    for tf in (0, 1):
        tr, te = folds != tf, folds == tf
        X_tr, X_te = X[tr], X[te]
        if per_axis_scale:
            params = fit_procrustes_per_axis_scale(X_tr, Y[tr])
            pred_te = apply_procrustes_per_axis_scale(X_te, params)
        else:
            if X_tr.shape[1] != Y.shape[1]:
                mx = X_tr.mean(0, keepdims=True)
                Xc_tr = X_tr - mx
                _, _, Vt = np.linalg.svd(Xc_tr, full_matrices=False)
                V_k = Vt[: Y.shape[1]].T
                X_tr = Xc_tr @ V_k
                X_te = (X_te - mx) @ V_k
            params = cl.fit_procrustes_map(X_tr, Y[tr])
            pred_te = cl.apply_procrustes_map(X_te, params)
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
    g_sse = np.bincount(g_ids, weights=sse_pt, minlength=n_groups)
    g_sst = np.bincount(g_ids, weights=sst_pt, minlength=n_groups)
    g_hit = np.bincount(g_ids, weights=hits_all, minlength=n_groups)
    g_cnt = np.bincount(g_ids, minlength=n_groups).astype(np.float64)
    return {
        "r2_frob": round(r2, 5), "top1": round(top1, 5),
        "g_sse": g_sse, "g_sst": g_sst, "g_hit": g_hit, "g_cnt": g_cnt,
    }


def paired_group_boot_diff(res_a_by_bk, res_b_by_bk, n_boot=10000, seed=2026):
    """Exact 10k paired group-bootstrap 95% CI for (A - B) on BOTH r2_frob and top1, averaged across blind judges."""
    bks = list(res_a_by_bk.keys())
    G = len(res_a_by_bk[bks[0]]["g_cnt"])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, size=(n_boot, G))

    dr2_boot = np.zeros(n_boot, dtype=np.float64)
    dt1_boot = np.zeros(n_boot, dtype=np.float64)
    obs_dr2_l, obs_dt1_l = [], []
    for bk in bks:
        A, B = res_a_by_bk[bk], res_b_by_bk[bk]
        sst = A["g_sst"]
        cnt = A["g_cnt"]
        obs_r2_a = 1.0 - A["g_sse"].sum() / max(1e-12, sst.sum())
        obs_r2_b = 1.0 - B["g_sse"].sum() / max(1e-12, sst.sum())
        obs_dr2_l.append(obs_r2_a - obs_r2_b)
        obs_dt1_l.append((A["g_hit"].sum() - B["g_hit"].sum()) / max(1.0, cnt.sum()))

        sst_b = np.maximum(1e-12, sst[idx].sum(axis=1))
        cnt_b = np.maximum(1.0, cnt[idx].sum(axis=1))
        dr2_boot += (B["g_sse"][idx].sum(axis=1) - A["g_sse"][idx].sum(axis=1)) / sst_b
        dt1_boot += (A["g_hit"][idx].sum(axis=1) - B["g_hit"][idx].sum(axis=1)) / cnt_b

    dr2_boot /= float(len(bks))
    dt1_boot /= float(len(bks))
    r2_lo, r2_hi = np.percentile(dr2_boot, [2.5, 97.5])
    t1_lo, t1_hi = np.percentile(dt1_boot, [2.5, 97.5])
    r2_p = min(1.0, 2.0 * min(float(np.mean(dr2_boot <= 0.0)), float(np.mean(dr2_boot >= 0.0))))
    t1_p = min(1.0, 2.0 * min(float(np.mean(dt1_boot <= 0.0)), float(np.mean(dt1_boot >= 0.0))))
    return {
        "bootstrap_seed": int(seed),
        "n_boot": int(n_boot),
        "n_groups": int(G),
        "delta_r2_frob": round(float(np.mean(obs_dr2_l)), 5),
        "r2_boot_ci95": [round(float(r2_lo), 5), round(float(r2_hi), 5)],
        "r2_boot_p": round(max(r2_p, 1.0 / n_boot), 5),
        "r2_excludes_zero": bool(r2_lo > 0.0 or r2_hi < 0.0),
        "delta_top1": round(float(np.mean(obs_dt1_l)), 5),
        "top1_boot_ci95": [round(float(t1_lo), 5), round(float(t1_hi), 5)],
        "top1_boot_p": round(max(t1_p, 1.0 / n_boot), 5),
        "top1_excludes_zero": bool(t1_lo > 0.0 or t1_hi < 0.0),
    }


def dual_pca_1024_gram(G_tr, G_te, k_dim=1024):
    """Exact train-fold PCA to `k_dim` dimensions directly in dual Gram space!
       If Xc_tr @ Xc_tr^T = V diag(lam) V^T, then the top-k PCA coordinates are
       Z_tr = V_k diag(sqrt(lam_k)) and Z_te = G_te @ V_k diag(1/sqrt(lam_k)),
       so G_pca_tr = V_k diag(lam_k) V_k^T and G_pca_te = G_te @ V_k V_k^T!"""
    eigvals, eigvecs = np.linalg.eigh(G_tr)
    order = np.argsort(eigvals)[::-1]
    k = min(k_dim, int(np.sum(eigvals > 1e-10)))
    top = order[:k]
    lam = eigvals[top]
    V_k = eigvecs[:, top]  # (n_tr, k)
    G_tr_pca = (V_k * lam[None, :]) @ V_k.T
    G_te_pca = (G_te @ V_k) @ V_k.T
    return G_tr_pca, G_te_pca, int(k)


def build_surface_grams(d, W_emb, tok, folds):
    """Build fold Grams for pos_only, emb_last_clause+pos, last1+pos, last4+pos, last16+pos,
       AND Addition 2: last16_pca1024 & last16_pca1024+pos!"""
    ev_if, ev_io = d["ev_ids_flat"], d["ev_ids_off"]
    ev_pf, ev_po = d["ev_pts_flat"], d["ev_pts_off"]
    pos_list, emb_clause_list, last16_ids_list = [], [], []
    for i in range(len(ev_io) - 1):
        ids = ev_if[int(ev_io[i]):int(ev_io[i + 1])].astype(np.int64)
        seq_len = len(ids)
        pts = ev_pf[int(ev_po[i]):int(ev_po[i + 1])].astype(np.int64)
        n_pts = len(pts)
        for j, pt in enumerate(pts):
            pt_i = int(min(pt, seq_len - 1))
            prev = int(pts[j - 1]) if j > 0 else 0
            pos_list.append([
                float(pt_i), float(seq_len), float(pt_i) / max(1.0, seq_len),
                float(j), float(n_pts), float(j) / max(1.0, n_pts - 1),
                float(pt_i - prev), (float(pt_i) / max(1.0, seq_len)) ** 2,
            ])
            c_start = (int(pts[j - 1]) + 1) if j > 0 else 0
            c_ids = ids[c_start : pt_i + 1]
            if len(c_ids) == 0:
                c_ids = ids[pt_i : pt_i + 1]
            emb_clause_list.append(W_emb[c_ids].mean(axis=0))
            last16_ids_list.append([int(ids[pt_i - m]) if (pt_i - m) >= 0 else -1 for m in range(16)])

    X_pos = np.array(pos_list, dtype=np.float64)
    X_clause = np.stack(emb_clause_list, axis=0).astype(np.float64)
    last16_ids = np.array(last16_ids_list, dtype=np.int64)
    W_pad = np.vstack([W_emb, np.zeros((1, W_emb.shape[1]), dtype=np.float32)])

    names = [
        "pos_only", "emb_last_clause+pos",
        "last1_emb+pos", "last4_emb+pos", "last16_emb+pos",
        "last16_pca1024", "last16_pca1024+pos",
    ]
    grams = {n: {} for n in names}
    pca_k_used = {}
    for tf in (0, 1):
        tr, te = folds != tf, folds == tf
        mp, sp = X_pos[tr].mean(0, keepdims=True), X_pos[tr].std(0, keepdims=True) + 1e-8
        Gp_tr, Gp_te = s21.dual_gram_centered((X_pos[tr] - mp) / sp, (X_pos[te] - mp) / sp)
        grams["pos_only"][tf] = (Gp_tr, Gp_te)

        Gc_tr, Gc_te = s21.dual_gram_centered(X_clause[tr], X_clause[te])
        grams["emb_last_clause+pos"][tf] = (Gc_tr + Gp_tr, Gc_te + Gp_te)

        cum_tr, cum_te = np.zeros_like(Gp_tr), np.zeros_like(Gp_te)
        for m in range(16):
            idx_m = last16_ids[:, m]
            Gm_tr, Gm_te = s21.dual_gram_centered(W_pad[idx_m[tr]].astype(np.float64), W_pad[idx_m[te]].astype(np.float64))
            cum_tr = cum_tr + Gm_tr; cum_te = cum_te + Gm_te
            kn = m + 1
            if kn in (1, 4, 16):
                grams[f"last{kn}_emb+pos"][tf] = (cum_tr + Gp_tr, cum_te + Gp_te)
        Gpca_tr, Gpca_te, k_u = dual_pca_1024_gram(cum_tr, cum_te, k_dim=1024)
        pca_k_used[f"fold{tf}"] = k_u
        grams["last16_pca1024"][tf] = (Gpca_tr, Gpca_te)
        grams["last16_pca1024+pos"][tf] = (Gpca_tr + Gp_tr, Gpca_te + Gp_te)
    return grams, pca_k_used


def load_teacher_eval_matrices_5fam(raw_dir: Path, pfx: str, tr_rows_path: Path, ev_rows_path: Path,
                                    d_pack, depths: tuple, tok, stratify_fn=None):
    """Rebuild exact 256-dim teacher & GPA_3Orig & GPA_5Fam eval matrices matching the committed report bit-for-bit."""
    q_enc = lambda s: tok.encode(s, add_special_tokens=False)
    all_keys = ["gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b", "phi4_mini", "olmo3_7b"]
    teachers_5 = ["gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b"]
    teachers_3 = ["gemma4_31b", "llama31_8b", "mistral7b"]
    raw = {k: np.load(raw_dir / f"{pfx}_{k}.npz") for k in all_keys}
    tr_rows = [json.loads(l) for l in open(tr_rows_path) if l.strip()]
    if stratify_fn is not None:
        tr_rows = stratify_fn(tr_rows)
    ev_rows = [json.loads(l) for l in open(ev_rows_path) if l.strip()]

    def keep_mask(rows, split_pfx):
        ks = []
        for i, r in enumerate(rows):
            ns = len(r["segs"])
            ok_m = all(bool(raw[k][f"{split_pfx}_ok"][i]) and int(raw[k][f"{split_pfx}_cnt"][i]) == ns for k in all_keys)
            q_ids, q_pts = cl.boundary_token_indices(q_enc, r["segs"], allow_merge_tie=True)
            ks.append(ok_m and (4 <= len(q_ids) <= 512) and (len(q_pts) == ns))
        return np.array(ks, dtype=bool)

    tr_k = keep_mask(tr_rows, "tr")
    ev_k = keep_mask(ev_rows, "ev")
    by_dep = {}
    for dep in depths:
        Ztr, Zev = {}, {}
        for k in teachers_5:
            Ztr[k], Zev[k], _ = cl.pca_project(
                cl._slice_keep(raw[k][f"tr_pts_{dep}"], raw[k]["tr_cnt"], raw[k]["tr_ok"], tr_k),
                cl._slice_keep(raw[k][f"ev_pts_{dep}"], raw[k]["ev_cnt"], raw[k]["ev_ok"], ev_k), d_out=256)
        _, gpa3_ev = cl.gpa_consensus([Ztr[k] for k in teachers_3], [Zev[k] for k in teachers_3], n_iters=10)
        _, gpa5_ev = cl.gpa_consensus([Ztr[k] for k in teachers_5], [Zev[k] for k in teachers_5], n_iters=10)
        assert Zev["llama31_8b"].shape[0] == len(d_pack["ev_pts_flat"]), f"Eval pt mismatch at dep {dep}"
        by_dep[dep] = {
            "gemma4_31b": Zev["gemma4_31b"],
            "qwen38_27b": Zev["qwen38_27b"],
            "inkling2_mini": Zev["inkling2_mini"],
            "llama31_8b": Zev["llama31_8b"],
            "mistral7b": Zev["mistral7b"],
            "GPA_3Fam": gpa3_ev,
            "GPA_5Fam": gpa5_ev,
        }
    return by_dep


def load_teacher_eval_matrices_exp258(d_pack, tok):
    """Rebuild exact Exp 258 Code 3-Fam (gemma4_e4b + llama31_8b + mistral7b) eval matrices at 30/50/70%."""
    tr_rows = [json.loads(l) for l in open(E258_DIR / "data" / "code_train.jsonl") if l.strip()]
    ev_rows = [json.loads(l) for l in open(E258_DIR / "data" / "code_eval.jsonl") if l.strip()]
    q_enc = lambda s: tok.encode(s, add_special_tokens=False)
    all_keys = ["gemma4_e4b", "llama31_8b", "mistral7b", "phi4_mini", "olmo3_7b"]
    teachers_3 = ["gemma4_e4b", "llama31_8b", "mistral7b"]
    raw = {k: np.load(E258_DIR / "cache" / f"raw_code_{k}.npz") for k in all_keys}

    def keep_mask(rows, split_pfx):
        ks = []
        for i, r in enumerate(rows):
            ns = len(r["segs"])
            ok_m = all(bool(raw[k][f"{split_pfx}_ok"][i]) and int(raw[k][f"{split_pfx}_cnt"][i]) == ns for k in all_keys)
            q_ids, q_pts = cl.boundary_token_indices(q_enc, r["segs"], allow_merge_tie=True)
            ks.append(ok_m and (4 <= len(q_ids) <= 512) and (len(q_pts) == ns))
        return np.array(ks, dtype=bool)

    tr_k = keep_mask(tr_rows, "tr")
    ev_k = keep_mask(ev_rows, "ev")
    by_dep = {}
    for dep in (30, 50, 70):
        Ztr, Zev = {}, {}
        for k in teachers_3:
            Ztr[k], Zev[k], _ = cl.pca_project(
                cl._slice_keep(raw[k][f"tr_pts_{dep}"], raw[k]["tr_cnt"], raw[k]["tr_ok"], tr_k),
                cl._slice_keep(raw[k][f"ev_pts_{dep}"], raw[k]["ev_cnt"], raw[k]["ev_ok"], ev_k), d_out=256)
        _, gpa3_ev = cl.gpa_consensus([Ztr[k] for k in teachers_3], [Zev[k] for k in teachers_3], n_iters=10)
        assert Zev["llama31_8b"].shape[0] == len(d_pack["ev_pts_flat"])
        by_dep[dep] = {
            "gemma4_e4b": Zev["gemma4_e4b"],
            "llama31_8b": Zev["llama31_8b"],
            "mistral7b": Zev["mistral7b"],
            "GPA_3Fam": gpa3_ev,
        }
    return by_dep


def run_ladder_dataset(ds_name: str, d_pack, depths: tuple, teacher_mats: dict, W_emb, tok,
                       teachers_3_keys: tuple, teachers_5_keys: tuple, named_ref_key: str,
                       student_states=None):
    t0 = time.time()
    grps = [str(x) for x in d_pack["ev_pt_groups"].tolist()]
    folds, uniq, g_ids = make_2fold_groups(grps)
    n_groups = len(uniq)
    surf_grams, pca_k_used = build_surface_grams(d_pack, W_emb, tok, folds)
    print(f"[LADDER:{ds_name}] Built surface Grams (N={len(grps)}, G={n_groups}, pca_k={pca_k_used}) in {time.time()-t0:.1f}s", flush=True)

    blinds = ("phi4_mini", "olmo3_7b")
    by_depth = {}
    for dep in depths:
        Ys = {bk: d_pack[f"{bk}_{dep}_ev"].astype(np.float64) for bk in blinds}
        dep_out = {"ridge": {}, "procrustes": {}, "procrustes_per_axis_scale": {}, "paired_boot_consensus_minus_best_single": {}}

        # 1. Surface rows (Ridge only — non-square surface features)
        for fn, g_tf in surf_grams.items():
            per_bk = {bk: score_oof_ridge_gram(g_tf, Ys[bk], folds, grps, g_ids, n_groups) for bk in blinds}
            dep_out["ridge"][fn] = {
                **{bk: {"r2_frob": per_bk[bk]["r2_frob"], "top1": per_bk[bk]["top1"]} for bk in blinds},
                "mean_r2_frob": round(float(np.mean([per_bk[bk]["r2_frob"] for bk in blinds])), 5),
                "mean_top1": round(float(np.mean([per_bk[bk]["top1"] for bk in blinds])), 5),
            }

        # 2. Neural rows: student (full 1024D & matched 256D PCA fitted strictly on each train fold)
        #    + ALL constituent single teachers (256D) + GPA_3Fam + GPA_5Fam under ALL THREE MAPS!
        neural_cands = []
        if student_states is not None and f"{ds_name}_{dep}" in student_states:
            X_stu_full = student_states[f"{ds_name}_{dep}"].astype(np.float64)
            neural_cands.append(("student_qwen06b_hidden", X_stu_full))
            neural_cands.append(("student_qwen06b_pca256", X_stu_full))
        for k, mat in teacher_mats[dep].items():
            neural_cands.append((k, mat.astype(np.float64)))

        raw_ridge_cache = {}
        raw_proc_cache = {}
        raw_pas_cache = {}
        for cname, Xmat in neural_cands:
            g_tf = {}
            for tf in (0, 1):
                tr, te = folds != tf, folds == tf
                if cname == "student_qwen06b_pca256" and Xmat.shape[1] > 256:
                    mx = Xmat[tr].mean(0, keepdims=True)
                    _, _, Vt = np.linalg.svd(Xmat[tr] - mx, full_matrices=False)
                    Vk = Vt[:256].T
                    g_tf[tf] = s21.dual_gram_centered((Xmat[tr] - mx) @ Vk, (Xmat[te] - mx) @ Vk)
                else:
                    g_tf[tf] = s21.dual_gram_centered(Xmat[tr], Xmat[te])
            per_r = {bk: score_oof_ridge_gram(g_tf, Ys[bk], folds, grps, g_ids, n_groups) for bk in blinds}
            raw_ridge_cache[cname] = per_r
            dep_out["ridge"][cname] = {
                **{bk: {"r2_frob": per_r[bk]["r2_frob"], "top1": per_r[bk]["top1"]} for bk in blinds},
                "mean_r2_frob": round(float(np.mean([per_r[bk]["r2_frob"] for bk in blinds])), 5),
                "mean_top1": round(float(np.mean([per_r[bk]["top1"] for bk in blinds])), 5),
            }
            per_p = {bk: score_oof_procrustes(Xmat, Ys[bk], folds, g_ids, n_groups, per_axis_scale=False) for bk in blinds}
            raw_proc_cache[cname] = per_p
            dep_out["procrustes"][cname] = {
                **{bk: {"r2_frob": per_p[bk]["r2_frob"], "top1": per_p[bk]["top1"]} for bk in blinds},
                "mean_r2_frob": round(float(np.mean([per_p[bk]["r2_frob"] for bk in blinds])), 5),
                "mean_top1": round(float(np.mean([per_p[bk]["top1"] for bk in blinds])), 5),
            }
            per_pas = {bk: score_oof_procrustes(Xmat, Ys[bk], folds, g_ids, n_groups, per_axis_scale=True) for bk in blinds}
            raw_pas_cache[cname] = per_pas
            dep_out["procrustes_per_axis_scale"][cname] = {
                **{bk: {"r2_frob": per_pas[bk]["r2_frob"], "top1": per_pas[bk]["top1"]} for bk in blinds},
                "mean_r2_frob": round(float(np.mean([per_pas[bk]["r2_frob"] for bk in blinds])), 5),
                "mean_top1": round(float(np.mean([per_pas[bk]["top1"] for bk in blinds])), 5),
            }

        # 3. True best constituent single teacher (separately for 3-Fam and 5-Fam, and under ALL THREE maps!)
        best3_r = max(teachers_3_keys, key=lambda k: dep_out["ridge"][k]["mean_r2_frob"])
        best3_p = max(teachers_3_keys, key=lambda k: dep_out["procrustes"][k]["mean_r2_frob"])
        best3_pas = max(teachers_3_keys, key=lambda k: dep_out["procrustes_per_axis_scale"][k]["mean_r2_frob"])
        dep_out["best_single_3fam_ridge"] = best3_r
        dep_out["best_single_3fam_procrustes"] = best3_p
        dep_out["best_single_3fam_procrustes_per_axis_scale"] = best3_pas
        dep_out["named_ref_teacher_key"] = named_ref_key

        def add_boot(cons_k, ref_k):
            ckey = f"{cons_k}_minus_{ref_k}"
            if ckey not in dep_out["paired_boot_consensus_minus_best_single"]:
                dep_out["paired_boot_consensus_minus_best_single"][ckey] = {
                    "ridge": paired_group_boot_diff(raw_ridge_cache[cons_k], raw_ridge_cache[ref_k], seed=2026 + dep),
                    "procrustes": paired_group_boot_diff(raw_proc_cache[cons_k], raw_proc_cache[ref_k], seed=3026 + dep),
                    "procrustes_per_axis_scale": paired_group_boot_diff(raw_pas_cache[cons_k], raw_pas_cache[ref_k], seed=4026 + dep),
                }

        # Compute 10k paired group-bootstrap CIs for EVERY consensus-minus-single-teacher contrast under ALL THREE maps!
        for rk in teachers_3_keys:
            add_boot("GPA_3Fam", rk)

        if "GPA_5Fam" in raw_ridge_cache and teachers_5_keys:
            best5_r = max(teachers_5_keys, key=lambda k: dep_out["ridge"][k]["mean_r2_frob"])
            best5_p = max(teachers_5_keys, key=lambda k: dep_out["procrustes"][k]["mean_r2_frob"])
            best5_pas = max(teachers_5_keys, key=lambda k: dep_out["procrustes_per_axis_scale"][k]["mean_r2_frob"])
            dep_out["best_single_5fam_ridge"] = best5_r
            dep_out["best_single_5fam_procrustes"] = best5_p
            dep_out["best_single_5fam_procrustes_per_axis_scale"] = best5_pas
            for rk in teachers_5_keys:
                add_boot("GPA_5Fam", rk)
            c_main = "GPA_5Fam"
            b_r_key, b_p_key = best5_r, best5_p
        else:
            c_main = "GPA_3Fam"
            b_r_key, b_p_key = best3_r, best3_p

        # Explicit two-version summary of consensus minus single teacher under ALL THREE maps:
        pb_all = dep_out["paired_boot_consensus_minus_best_single"]
        dep_out["consensus_minus_single_two_versions"] = {
            "GPA_3Fam": {
                "a_best_per_depth_in_sample_max_favors_single_teacher": {
                    "ridge_teacher": best3_r,
                    "ridge_contrast": pb_all[f"GPA_3Fam_minus_{best3_r}"]["ridge"],
                    "procrustes_per_axis_scale_teacher": best3_pas,
                    "procrustes_per_axis_scale_contrast": pb_all[f"GPA_3Fam_minus_{best3_pas}"]["procrustes_per_axis_scale"],
                    "procrustes_teacher": best3_p,
                    "procrustes_contrast": pb_all[f"GPA_3Fam_minus_{best3_p}"]["procrustes"],
                },
                "b_fixed_preselected_teacher": {
                    "teacher": named_ref_key,
                    "ridge_contrast": pb_all[f"GPA_3Fam_minus_{named_ref_key}"]["ridge"],
                    "procrustes_per_axis_scale_contrast": pb_all[f"GPA_3Fam_minus_{named_ref_key}"]["procrustes_per_axis_scale"],
                    "procrustes_contrast": pb_all[f"GPA_3Fam_minus_{named_ref_key}"]["procrustes"],
                },
            }
        }
        if "GPA_5Fam" in raw_ridge_cache and teachers_5_keys:
            dep_out["consensus_minus_single_two_versions"]["GPA_5Fam"] = {
                "a_best_per_depth_in_sample_max_favors_single_teacher": {
                    "ridge_teacher": best5_r,
                    "ridge_contrast": pb_all[f"GPA_5Fam_minus_{best5_r}"]["ridge"],
                    "procrustes_per_axis_scale_teacher": best5_pas,
                    "procrustes_per_axis_scale_contrast": pb_all[f"GPA_5Fam_minus_{best5_pas}"]["procrustes_per_axis_scale"],
                    "procrustes_teacher": best5_p,
                    "procrustes_contrast": pb_all[f"GPA_5Fam_minus_{best5_p}"]["procrustes"],
                },
                "b_fixed_preselected_teacher": {
                    "teacher": named_ref_key,
                    "ridge_contrast": pb_all[f"GPA_5Fam_minus_{named_ref_key}"]["ridge"],
                    "procrustes_per_axis_scale_contrast": pb_all[f"GPA_5Fam_minus_{named_ref_key}"]["procrustes_per_axis_scale"],
                    "procrustes_contrast": pb_all[f"GPA_5Fam_minus_{named_ref_key}"]["procrustes"],
                },
            }

        r_d, p_d = dep_out["ridge"], dep_out["procrustes"]
        b_r = dep_out["paired_boot_consensus_minus_best_single"][f"{c_main}_minus_{b_r_key}"]["ridge"]
        b_p = dep_out["paired_boot_consensus_minus_best_single"][f"{c_main}_minus_{b_p_key}"]["procrustes"]
        stu_s = f" | stu(R/P)={r_d['student_qwen06b_hidden']['mean_r2_frob']:.3f}/{p_d['student_qwen06b_hidden']['mean_r2_frob']:.3f}" if "student_qwen06b_hidden" in r_d else ""
        print(
            f"[{ds_name:11s} d={dep:2d}%] pos={r_d['pos_only']['mean_r2_frob']:.3f} | "
            f"k4+p={r_d['last4_emb+pos']['mean_r2_frob']:.3f} | k16+p={r_d['last16_emb+pos']['mean_r2_frob']:.3f} | "
            f"k16pca+p={r_d['last16_pca1024+pos']['mean_r2_frob']:.3f}{stu_s} | "
            f"bestR({b_r_key})={r_d[b_r_key]['mean_r2_frob']:.3f} bestP({b_p_key})={p_d[b_p_key]['mean_r2_frob']:.3f} | "
            f"{c_main}(R/P)={r_d[c_main]['mean_r2_frob']:.3f}/{p_d[c_main]['mean_r2_frob']:.3f} | "
            f"dR={b_r['delta_r2_frob']:+.4f}{b_r['r2_boot_ci95']} dP={b_p['delta_r2_frob']:+.4f}{b_p['r2_boot_ci95']}",
            flush=True,
        )
        by_depth[f"depth_{dep}"] = dep_out
    return {"n_pts": len(grps), "n_groups": n_groups, "pca_k_used": pca_k_used, "by_depth": by_depth}


def _eval_sec41_depth_block(depth_label: str, cands: list, Y_ev_blinds: dict, cons_specs: list,
                            ev_pt_groups: list, ev_pt_domains: list, ret_mask: np.ndarray,
                            folds: np.ndarray, g_ids: np.ndarray, n_groups: int,
                            pd_mod, fixed_ref_teacher: str = "mistral7b"):
    """Evaluate one depth (30% or 50%) on the exact 3,192 clauses under ALL THREE maps:
         1. procrustes (orthogonal rotation + global scale)
         2. procrustes_per_axis_scale (orthogonal rotation + 1 scale per source principal axis)
         3. ridge (linearly decodable information, 3-fold inner group CV for alpha)
       Reports per-fold values, exact deterministic bootstrap seeds, domain breakdown within the 3,192 clauses,
       and both (a) in-sample best single teacher & (b) fixed preselected teacher contrasts!"""
    import zlib
    t0 = time.time()
    blinds = list(Y_ev_blinds.keys())
    modes = ("procrustes", "procrustes_per_axis_scale", "ridge")
    dom_arr = np.asarray(ev_pt_domains)
    uniq_doms = sorted(set(ev_pt_domains))

    def det_seed(tag: str) -> int:
        return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)

    def eval_one_map(X, Y, mode):
        N = len(Y)
        pred_all = np.zeros_like(Y)
        pred_opt_all = np.zeros_like(Y)
        cos_all = np.zeros(N, dtype=np.float64)
        hits_all = np.zeros(N, dtype=np.float64)
        ret_cnt_all = np.zeros(N, dtype=np.float64)
        by_fold = {}
        for tf in (0, 1):
            tr, te = folds != tf, folds == tf
            chosen_a = None
            if mode == "procrustes":
                params = pd_mod.fit_procrustes_map(X[tr], Y[tr])
                pred_tr = pd_mod.apply_procrustes_map(X[tr], params)
                pred_te = pd_mod.apply_procrustes_map(X[te], params)
                ym_tr = Y[tr].mean(axis=0, keepdims=True)
                pm_tr = pred_tr.mean(axis=0, keepdims=True)
                af = float(np.sum((Y[tr] - ym_tr) * (pred_tr - pm_tr)) / max(1e-12, np.sum((pred_tr - pm_tr) ** 2)))
                pred_opt_te = ym_tr + af * (pred_te - pm_tr)
            elif mode == "procrustes_per_axis_scale":
                params = fit_procrustes_per_axis_scale(X[tr], Y[tr])
                pred_te = apply_procrustes_per_axis_scale(X[te], params)
                pred_opt_te = pred_te
            else:
                G_tr, G_te = s21.dual_gram_centered(X[tr], X[te])
                grps_tr = [ev_pt_groups[i] for i in np.flatnonzero(tr)]
                chosen_a = s21.select_alpha_inner_cv(G_tr, Y[tr], grps_tr, alphas=ALPHAS)
                my = Y[tr].mean(0, keepdims=True)
                coef = np.linalg.solve(G_tr + chosen_a * np.eye(G_tr.shape[0], dtype=np.float64), Y[tr] - my)
                pred_te = my + G_te @ coef
                pred_opt_te = pred_te
            pred_all[te] = pred_te
            pred_opt_all[te] = pred_opt_te
            pn = pred_te / np.maximum(1e-12, np.linalg.norm(pred_te, axis=1, keepdims=True))
            tn = Y[te] / np.maximum(1e-12, np.linalg.norm(Y[te], axis=1, keepdims=True))
            cs_te = np.sum(pn * tn, axis=1)
            cos_all[te] = cs_te

            rm = ret_mask[te]
            pn_r, tn_r = pn[rm], tn[rm]
            sim = pn_r @ tn_r.T
            diag = np.diag(sim)[:, None]
            sb = (sim > diag + 1e-12).sum(axis=1)
            tied = (np.abs(sim - diag) <= 1e-12).sum(axis=1)
            hits_f = np.where(sb == 0, 1.0 / np.maximum(1, tied), 0.0)
            te_idx = np.flatnonzero(te)[rm]
            hits_all[te_idx] = hits_f
            ret_cnt_all[te_idx] = 1.0

            mu_yf = Y[te].mean(axis=0, keepdims=True)
            sst_f = float(np.sum((Y[te] - mu_yf) ** 2))
            sse_frob_f = float(np.sum((Y[te] - pred_te) ** 2))
            sse_opt_f = float(np.sum((Y[te] - pred_opt_te) ** 2))
            by_fold[f"fold_{tf}"] = {
                "n_clauses": int(np.sum(te)),
                "n_retrieval": int(np.sum(rm)),
                "r2_frob": round(1.0 - sse_frob_f / max(1e-12, sst_f), 5),
                "r2_opt": round(1.0 - sse_opt_f / max(1e-12, sst_f), 5),
                "cos": round(float(cs_te.mean()), 5),
                "top1": round(float(hits_f.mean()), 5),
                **({"chosen_alpha": float(chosen_a)} if chosen_a is not None else {}),
            }

        mu_y = Y.mean(axis=0, keepdims=True)
        sse_frob = np.sum((Y - pred_all) ** 2, axis=1)
        sse_opt = np.sum((Y - pred_opt_all) ** 2, axis=1)
        sst = np.sum((Y - mu_y) ** 2, axis=1)
        # Domain-level metrics (computed within each domain's own SST so every domain has proper R2!)
        by_dom = {}
        dom_pt_sst = {}
        for dm in uniq_doms:
            dm_m = dom_arr == dm
            mu_yd = Y[dm_m].mean(axis=0, keepdims=True)
            sst_d = np.sum((Y[dm_m] - mu_yd) ** 2, axis=1)
            dom_pt_sst[dm] = sst_d
            by_dom[dm] = {
                "n_clauses": int(np.sum(dm_m)),
                "r2_frob": round(1.0 - float(sse_frob[dm_m].sum()) / max(1e-12, float(sst_d.sum())), 5),
                "r2_opt": round(1.0 - float(sse_opt[dm_m].sum()) / max(1e-12, float(sst_d.sum())), 5),
                "cos": round(float(cos_all[dm_m].mean()), 5),
            }
        return {
            "r2_frob": round(1.0 - float(sse_frob.sum()) / max(1e-12, float(sst.sum())), 5),
            "r2_opt": round(1.0 - float(sse_opt.sum()) / max(1e-12, float(sst.sum())), 5),
            "cos": round(float(cos_all.mean()), 5),
            "top1": round(float(hits_all.sum() / max(1.0, ret_cnt_all.sum())), 5),
            "by_fold": by_fold,
            "by_domain": by_dom,
            "pt_sse_frob": sse_frob,
            "pt_sse_opt": sse_opt,
            "pt_cos": cos_all,
            "dom_pt_sst": dom_pt_sst,
            "g_sse_frob": np.bincount(g_ids, weights=sse_frob, minlength=n_groups),
            "g_sse_opt": np.bincount(g_ids, weights=sse_opt, minlength=n_groups),
            "g_sst": np.bincount(g_ids, weights=sst, minlength=n_groups),
            "g_cos": np.bincount(g_ids, weights=cos_all, minlength=n_groups),
            "g_cnt": np.bincount(g_ids, minlength=n_groups).astype(np.float64),
            "g_hit": np.bincount(g_ids, weights=hits_all, minlength=n_groups),
            "g_rcnt": np.bincount(g_ids, weights=ret_cnt_all, minlength=n_groups),
        }

    def boot_pair(A, B, seed: int, n_boot: int = 10000):
        rng_b = np.random.default_rng(seed)
        idx = rng_b.integers(0, n_groups, size=(n_boot, n_groups))
        sst_b = np.maximum(1e-12, A["g_sst"][idx].sum(axis=1))
        cnt_b = np.maximum(1.0, A["g_cnt"][idx].sum(axis=1))
        rcnt_b = np.maximum(1.0, A["g_rcnt"][idx].sum(axis=1))
        out = {"bootstrap_seed": int(seed), "n_boot": int(n_boot), "n_groups": int(n_groups), "fold_split_seed": 2288}
        for nm, df_obs, df_b in [
            ("r2_frob", A["r2_frob"] - B["r2_frob"], (B["g_sse_frob"][idx].sum(axis=1) - A["g_sse_frob"][idx].sum(axis=1)) / sst_b),
            ("r2_opt", A["r2_opt"] - B["r2_opt"], (B["g_sse_opt"][idx].sum(axis=1) - A["g_sse_opt"][idx].sum(axis=1)) / sst_b),
            ("cos", A["cos"] - B["cos"], (A["g_cos"][idx].sum(axis=1) - B["g_cos"][idx].sum(axis=1)) / cnt_b),
            ("top1", A["top1"] - B["top1"], (A["g_hit"][idx].sum(axis=1) - B["g_hit"][idx].sum(axis=1)) / rcnt_b),
        ]:
            lo, hi = np.percentile(df_b, [2.5, 97.5])
            p = min(1.0, 2.0 * min(float(np.mean(df_b <= 0.0)), float(np.mean(df_b >= 0.0))))
            out[nm] = {"diff": round(float(df_obs), 5), "ci95": [round(float(lo), 5), round(float(hi), 5)], "boot_p": round(max(p, 1.0 / n_boot), 5), "excludes_zero": bool(lo > 0.0 or hi < 0.0)}
        out["by_fold_diff"] = {
            fk: {
                m: round(A["by_fold"][fk][m] - B["by_fold"][fk][m], 5)
                for m in ("r2_frob", "r2_opt", "cos", "top1")
            }
            for fk in ("fold_0", "fold_1")
        }
        return out

    def boot_domain_pair(A, B, dm: str, seed: int, n_boot: int = 10000):
        dm_m = dom_arr == dm
        g_dm = g_ids[dm_m]
        u_g, inv_g = np.unique(g_dm, return_inverse=True)
        G_d = len(u_g)
        sst_d = A["dom_pt_sst"][dm]
        ga_f = np.bincount(inv_g, weights=A["pt_sse_frob"][dm_m], minlength=G_d)
        gb_f = np.bincount(inv_g, weights=B["pt_sse_frob"][dm_m], minlength=G_d)
        ga_o = np.bincount(inv_g, weights=A["pt_sse_opt"][dm_m], minlength=G_d)
        gb_o = np.bincount(inv_g, weights=B["pt_sse_opt"][dm_m], minlength=G_d)
        g_sst = np.bincount(inv_g, weights=sst_d, minlength=G_d)
        ga_c = np.bincount(inv_g, weights=A["pt_cos"][dm_m], minlength=G_d)
        gb_c = np.bincount(inv_g, weights=B["pt_cos"][dm_m], minlength=G_d)
        g_cnt = np.bincount(inv_g, minlength=G_d).astype(np.float64)

        rng_b = np.random.default_rng(seed)
        idx = rng_b.integers(0, G_d, size=(n_boot, G_d))
        sst_b = np.maximum(1e-12, g_sst[idx].sum(axis=1))
        cnt_b = np.maximum(1.0, g_cnt[idx].sum(axis=1))
        out = {"bootstrap_seed": int(seed), "n_groups": int(G_d), "n_clauses": int(np.sum(dm_m))}
        for nm, df_obs, df_b in [
            ("r2_frob", A["by_domain"][dm]["r2_frob"] - B["by_domain"][dm]["r2_frob"], (gb_f[idx].sum(axis=1) - ga_f[idx].sum(axis=1)) / sst_b),
            ("r2_opt", A["by_domain"][dm]["r2_opt"] - B["by_domain"][dm]["r2_opt"], (gb_o[idx].sum(axis=1) - ga_o[idx].sum(axis=1)) / sst_b),
            ("cos", A["by_domain"][dm]["cos"] - B["by_domain"][dm]["cos"], (ga_c[idx].sum(axis=1) - gb_c[idx].sum(axis=1)) / cnt_b),
        ]:
            lo, hi = np.percentile(df_b, [2.5, 97.5])
            p = min(1.0, 2.0 * min(float(np.mean(df_b <= 0.0)), float(np.mean(df_b >= 0.0))))
            out[nm] = {"diff": round(float(df_obs), 5), "ci95": [round(float(lo), 5), round(float(hi), 5)], "boot_p": round(max(p, 1.0 / n_boot), 5), "excludes_zero": bool(lo > 0.0 or hi < 0.0)}
        return out

    raw_res = {m: {} for m in modes}
    pub_res = {m: {} for m in modes}
    for mode in modes:
        for cname, Xmat in cands:
            per_bk = {bk: eval_one_map(Xmat, Y_ev_blinds[bk], mode) for bk in blinds}
            raw_res[mode][cname] = per_bk
            pub_res[mode][cname] = {
                **{
                    bk: {
                        **{k_m: per_bk[bk][k_m] for k_m in ("r2_frob", "r2_opt", "cos", "top1")},
                        "by_fold": per_bk[bk]["by_fold"],
                        "by_domain": per_bk[bk]["by_domain"],
                    }
                    for bk in blinds
                },
                "mean_r2_frob": round(float(np.mean([per_bk[bk]["r2_frob"] for bk in blinds])), 5),
                "mean_r2_opt": round(float(np.mean([per_bk[bk]["r2_opt"] for bk in blinds])), 5),
                "mean_cos": round(float(np.mean([per_bk[bk]["cos"] for bk in blinds])), 5),
                "mean_top1": round(float(np.mean([per_bk[bk]["top1"] for bk in blinds])), 5),
            }

    contrasts = {}
    domain_contrasts = {}
    for cons_k, tlist in cons_specs:
        for tk_name in tlist:
            ckey = f"{cons_k}_minus_{tk_name}"
            contrasts[ckey] = {
                mode: {
                    bk: boot_pair(raw_res[mode][cons_k][bk], raw_res[mode][tk_name][bk], seed=det_seed(f"{depth_label}|{ckey}|{mode}|{bk}"))
                    for bk in blinds
                }
                for mode in modes
            }
        # Domain breakdown for main consensus vs fixed_ref_teacher (and best single teacher per map)
        domain_contrasts[cons_k] = {
            mode: {
                bk: {
                    dm: boot_domain_pair(
                        raw_res[mode][cons_k][bk], raw_res[mode][fixed_ref_teacher][bk], dm,
                        seed=det_seed(f"{depth_label}|dom|{cons_k}_minus_{fixed_ref_teacher}|{mode}|{bk}|{dm}"),
                    )
                    for dm in uniq_doms
                }
                for bk in blinds
            }
            for mode in modes
        }

    # Main consensus summary (two selection rules + per-axis-scale gap-closure diagnostic!)
    main_cons_k, main_tlist = cons_specs[0]
    best_single = {
        mode: {
            bk: {
                "best_r2_frob_teacher": max(main_tlist, key=lambda k: pub_res[mode][k][bk]["r2_frob"]),
                "best_r2_opt_teacher": max(main_tlist, key=lambda k: pub_res[mode][k][bk]["r2_opt"]),
            }
            for bk in blinds
        }
        for mode in modes
    }
    axis_scale_diag = {}
    for bk in blinds:
        ref_t = fixed_ref_teacher
        g_proc = contrasts[f"{main_cons_k}_minus_{ref_t}"]["procrustes"][bk]["r2_frob"]["diff"]
        g_pas = contrasts[f"{main_cons_k}_minus_{ref_t}"]["procrustes_per_axis_scale"][bk]["r2_frob"]["diff"]
        g_ridge = contrasts[f"{main_cons_k}_minus_{ref_t}"]["ridge"][bk]["r2_frob"]["diff"]
        s_proc = pub_res["procrustes"][ref_t][bk]["r2_frob"]
        s_pas = pub_res["procrustes_per_axis_scale"][ref_t][bk]["r2_frob"]
        s_ridge = pub_res["ridge"][ref_t][bk]["r2_frob"]
        share_gap_closed = (g_proc - g_pas) / max(1e-9, (g_proc - g_ridge))
        share_single_closed = (s_pas - s_proc) / max(1e-9, (s_ridge - s_proc))
        axis_scale_diag[bk] = {
            "ref_teacher": ref_t,
            "consensus": main_cons_k,
            "consensus_minus_single_r2_frob": {"procrustes": g_proc, "procrustes_per_axis_scale": g_pas, "ridge": g_ridge},
            "single_teacher_r2_frob": {"procrustes": s_proc, "procrustes_per_axis_scale": s_pas, "ridge": s_ridge},
            "share_of_proc_to_ridge_advantage_drop_closed_by_per_axis_scale": round(float(share_gap_closed), 4),
            "share_of_single_teacher_proc_to_ridge_gain_closed_by_per_axis_scale": round(float(share_single_closed), 4),
            "mechanism_call": "axis-scale supported" if share_gap_closed >= 0.50 else "general linear distortion",
        }
        print(
            f"[{depth_label} {bk:9s}] {main_cons_k}-{ref_t} r2_frob: "
            f"PROC={g_proc:+.4f}{contrasts[f'{main_cons_k}_minus_{ref_t}']['procrustes'][bk]['r2_frob']['ci95']} | "
            f"PER_AXIS={g_pas:+.4f}{contrasts[f'{main_cons_k}_minus_{ref_t}']['procrustes_per_axis_scale'][bk]['r2_frob']['ci95']} | "
            f"RIDGE={g_ridge:+.4f}{contrasts[f'{main_cons_k}_minus_{ref_t}']['ridge'][bk]['r2_frob']['ci95']} | "
            f"per_axis_share={100*share_gap_closed:.1f}% ({axis_scale_diag[bk]['mechanism_call']})",
            flush=True,
        )

    return {
        "depth_label": depth_label,
        "n_clauses": len(ev_pt_groups),
        "n_groups": n_groups,
        "n_retrieval_non_foil": int(ret_mask.sum()),
        "domains": uniq_doms,
        "fold_split_seed": 2288,
        "fixed_preselected_teacher": fixed_ref_teacher,
        "best_single_teacher_by_map_and_target": best_single,
        "axis_scale_vs_general_linear_distortion": axis_scale_diag,
        "procrustes": pub_res["procrustes"],
        "procrustes_per_axis_scale": pub_res["procrustes_per_axis_scale"],
        "ridge": pub_res["ridge"],
        "paired_boot_10k_consensus_minus_single_teacher": contrasts,
        "domain_breakdown_paired_boot_10k": domain_contrasts,
        "elapsed_sec": round(time.time() - t0, 1),
    }


def eval_paper_sec4_1_c5_headline():
    """Rerun Paper Section 4.1 headline at 30% (`C5` & `C4`) AND repeat at 50% (`C3_50` & `C4_50`) on the exact
    3,192 clauses under ALL THREE maps (`procrustes`, `procrustes_per_axis_scale`, `ridge`), with per-fold values,
    explicit deterministic bootstrap seeds, and domain breakdown within the 3,192 clauses!"""
    from collections import defaultdict
    t0 = time.time()
    fluent_dir = REPO_ROOT / "bench" / "archetypes" / "fluent"
    if str(fluent_dir) not in sys.path:
        sys.path.insert(0, str(fluent_dir))
    import plato_data as pd_mod

    plato_dir = SYS_ROOT / "bench" / "archetypes" / "fluent" / "plato"
    train_rows = [json.loads(l) for l in open(plato_dir / "passages.jsonl")]
    eval_rows = [json.loads(l) for l in open(plato_dir / "eval_passages.jsonl")]
    tk = pd_mod.load_bpe8k()
    bpe_enc = lambda s: tk.encode(s).ids

    c5_keys = list(pd_mod.CONSENSUS_KEYS)
    c4_keys = list(pd_mod.MLX_CONSENSUS_KEYS)
    blinds = list(pd_mod.BLIND_KEYS)
    all_keys = c5_keys + blinds
    raw = {k: {fld: d[fld] for fld in d.files} for k, d in ((kk, np.load(plato_dir / f"raw_{kk}.npz")) for kk in all_keys)}

    tr_keep_masks = {k: [] for k in all_keys}
    for r_i, r in enumerate(train_rows):
        n_seg = len(r["segs"])
        b_ids, b_pts = pd_mod.boundary_token_indices(bpe_enc, r["segs"])
        ok = (
            2 <= len(b_ids) <= 512 and len(b_pts) == n_seg
            and all(bool(raw[k]["tr_ok"][r_i]) and int(raw[k]["tr_cnt"][r_i]) == n_seg for k in all_keys)
        )
        for k in all_keys:
            tr_keep_masks[k].extend([ok] * int(raw[k]["tr_cnt"][r_i]))

    ev_keep_masks = {k: [] for k in all_keys}
    ev_pt_groups, ev_pt_domains, ev_pt_ret_mask = [], [], []
    for r_i, r in enumerate(eval_rows):
        n_seg = len(r["segs"])
        b_ids, b_pts = pd_mod.boundary_token_indices(bpe_enc, r["segs"])
        ok = (
            2 <= len(b_ids) <= 512 and len(b_pts) == n_seg
            and all(bool(raw[k]["ev_ok"][r_i]) and int(raw[k]["ev_cnt"][r_i]) == n_seg for k in all_keys)
        )
        for k in all_keys:
            ev_keep_masks[k].extend([ok] * int(raw[k]["ev_cnt"][r_i]))
        if ok:
            is_ret = (r.get("role", "") != "foil")
            for _ in range(n_seg):
                ev_pt_groups.append(r.get("group_id", ""))
                ev_pt_domains.append(r.get("domain", ""))
                ev_pt_ret_mask.append(is_ret)

    Y_tr, Y_ev = {}, {}
    for k in all_keys:
        m_tr = np.array(tr_keep_masks[k], dtype=bool)
        m_ev = np.array(ev_keep_masks[k], dtype=bool)
        Y_tr[k], Y_ev[k], _ = pd_mod.pca_project(raw[k]["tr_pts"][m_tr].astype(np.float64), raw[k]["ev_pts"][m_ev].astype(np.float64), d_out=256)

    _, C4_ev, _, _, _ = pd_mod.generalized_procrustes_consensus([Y_tr[k] for k in c4_keys], [Y_ev[k] for k in c4_keys], n_iters=10)
    _, C5_ev, _, _, _ = pd_mod.generalized_procrustes_consensus([Y_tr[k] for k in c5_keys], [Y_ev[k] for k in c5_keys], n_iters=10)

    # Exact domain-stratified 2-fold group split (seed=2288) matching plato_data.eval_procrustes_transfer bit-for-bit!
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
    folds = np.array([g_fold[g] for g in ev_pt_groups], dtype=np.int32)
    uniq_g = sorted(set(ev_pt_groups))
    g_to_idx = {g: i for i, g in enumerate(uniq_g)}
    g_ids = np.array([g_to_idx[g] for g in ev_pt_groups], dtype=np.int32)
    n_groups = len(uniq_g)
    ret_mask = np.asarray(ev_pt_ret_mask, dtype=bool)

    cands_30 = [(k, Y_ev[k]) for k in c5_keys] + [("C4", C4_ev), ("C5", C5_ev)]
    res_30 = _eval_sec41_depth_block(
        "depth_30_C5_C4", cands_30, {bk: Y_ev[bk] for bk in blinds},
        [("C5", c5_keys), ("C4", c4_keys)],
        ev_pt_groups, ev_pt_domains, ret_mask, folds, g_ids, n_groups, pd_mod, fixed_ref_teacher="mistral7b",
    )

    # Repeat at 50% depth using exact `depth50_distill/raw50_*.npz` (same 3,192 clauses, C3_50 rival-only & C4_50)!
    d50_dir = plato_dir / "depth50_distill"
    keys_50_t = ["gemma4_e4b", "qwen35_9b", "llama31_8b", "mistral7b"]
    c3_50_keys = ["qwen35_9b", "llama31_8b", "mistral7b"]
    all_50 = keys_50_t + blinds
    raw50 = {k: np.load(d50_dir / f"raw50_{k}.npz") for k in all_50}
    # Align train & eval rows cleanly across all 6 models at 50% depth
    n_tr50 = len(raw50["mistral7b"]["tr_ok"])
    tr50_keep = {k: [] for k in all_50}
    for i in range(n_tr50):
        cnt0 = int(raw50["mistral7b"]["tr_cnt"][i])
        ok = all(bool(raw50[k]["tr_ok"][i]) and int(raw50[k]["tr_cnt"][i]) == cnt0 for k in all_50)
        for k in all_50:
            tr50_keep[k].extend([ok] * int(raw50[k]["tr_cnt"][i]))
    Y50_tr, Y50_ev = {}, {}
    for k in all_50:
        assert raw50[k]["ev_pts"].shape[0] == len(ev_pt_groups), f"50% ev_pts mismatch for {k}: {raw50[k]['ev_pts'].shape[0]}"
        Y50_tr[k], Y50_ev[k], _ = pd_mod.pca_project(
            raw50[k]["tr_pts"][np.array(tr50_keep[k], dtype=bool)].astype(np.float64),
            raw50[k]["ev_pts"].astype(np.float64), d_out=256,
        )
    _, C3_50_ev, _, _, _ = pd_mod.generalized_procrustes_consensus([Y50_tr[k] for k in c3_50_keys], [Y50_ev[k] for k in c3_50_keys], n_iters=10)
    _, C4_50_ev, _, _, _ = pd_mod.generalized_procrustes_consensus([Y50_tr[k] for k in keys_50_t], [Y50_ev[k] for k in keys_50_t], n_iters=10)
    cands_50 = [(k, Y50_ev[k]) for k in keys_50_t] + [("C3_50", C3_50_ev), ("C4_50", C4_50_ev)]
    res_50 = _eval_sec41_depth_block(
        "depth_50_C3_50_C4_50", cands_50, {bk: Y50_ev[bk] for bk in blinds},
        [("C3_50", c3_50_keys), ("C4_50", keys_50_t)],
        ev_pt_groups, ev_pt_domains, ret_mask, folds, g_ids, n_groups, pd_mod, fixed_ref_teacher="mistral7b",
    )

    return {
        "map_questions": {
            "procrustes": "Same geometric shape up to orthogonal rotation and one global Frobenius scale factor.",
            "procrustes_per_axis_scale": "Intermediate map: orthogonal rotation plus one scale per source principal axis (fitted strictly on train fold) — tests whether per-axis variance scaling vs. general linear distortion accounts for the gap to ridge.",
            "ridge": "Linearly decodable information via full regularized linear map (identical 2-fold grouped OOF + 3-fold inner group CV for alpha).",
        },
        "depth_30_sec4_1_headline": res_30,
        "depth_50_consensus_repeat": res_50,
        "elapsed_sec": round(time.time() - t0, 1),
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sec41-only", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    sec41 = eval_paper_sec4_1_c5_headline()
    sec41_p = JPL_V4 / "paper_sec4_1_ridge_procrustes_report.json"
    sec41_p.write_text(json.dumps(sec41, indent=2))
    print(f"[SEC4.1] Saved standalone report -> {sec41_p}", flush=True)
    if args.sec41_only:
        print(f"[UNIFIED_LADDER] --sec41-only complete in {time.time()-t0:.1f}s.", flush=True)
        return

    W_emb, tok = s21.load_qwen06b_embeddings()
    stu_env = os.environ.get("STUDENT_STATES_NPZ", "")
    stu_p = Path(stu_env) if stu_env else (E258_DIR / "qwen06b_eval_states_code_and_myth.npz")
    student_states = dict(np.load(stu_p, allow_pickle=True)) if stu_p.exists() else None
    print(f"[UNIFIED_LADDER] student_states={student_states is not None} ({stu_p})", flush=True)

    import extract_world_myth_5fam_mlx as e264

    t3_258 = ("gemma4_e4b", "llama31_8b", "mistral7b")
    t3_5f = ("gemma4_31b", "llama31_8b", "mistral7b")
    t5_5f = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b")

    # 1. Exp 258 Code (3-Fam, 30/50/70%)
    d258 = dict(np.load(E258_DIR / "targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    m258 = load_teacher_eval_matrices_exp258(d258, tok)
    res258 = run_ladder_dataset("exp258_code", d258, (30, 50, 70), m258, W_emb, tok, t3_258, (), "llama31_8b", student_states)

    # 2. Exp 267 Code 5-Fam 6-Depth (15/30/50/70/85/90%)
    e261_dir = SYS_ROOT / "exp261_whole_model"
    d267 = dict(np.load(E267_DIR / "targets_code_5fam_6depth_gcca_gpa.npz", allow_pickle=True))
    m267 = load_teacher_eval_matrices_5fam(
        E267_DIR / "cache", "raw_code5f", e261_dir / "code_train_ast_dense.jsonl", e261_dir / "code_eval_ast_dense.jsonl",
        d267, (15, 30, 50, 70, 85, 90), tok, stratify_fn=None,
    )
    res267 = run_ladder_dataset("exp267_code", d267, (15, 30, 50, 70, 85, 90), m267, W_emb, tok, t3_5f, t5_5f, "llama31_8b", student_states)

    # 3. Exp 264 World Myth 5-Fam 6-Depth (15/30/50/70/85/90%)
    d264 = dict(np.load(E264_DIR / "targets_world_myth_5fam_gcca_gpa.npz", allow_pickle=True))
    m264 = load_teacher_eval_matrices_5fam(
        E264_DIR / "cache", "raw_world_myth", E264_DIR / "data" / "world_myth_train.jsonl", E264_DIR / "data" / "world_myth_eval.jsonl",
        d264, (15, 30, 50, 70, 85, 90), tok, stratify_fn=lambda rs: e264.stratify_balanced(rs, per_work=100),
    )
    res264 = run_ladder_dataset(
        "exp264_myth", d264, (15, 30, 50, 70, 85, 90), m264, W_emb, tok, t3_5f, t5_5f, "mistral7b", student_states,
    )

    report = {
        "map_questions": {
            "procrustes": (
                "Same geometric shape up to orthogonal rotation (and global Frobenius scale): tests whether "
                "relative axis scales and distances match across architectures without per-axis rescaling."
            ),
            "procrustes_per_axis_scale": (
                "Intermediate map: orthogonal rotation plus one scale per source principal axis (fitted strictly "
                "on train fold) — tests whether per-axis variance scaling vs. general linear distortion accounts "
                "for the gap between Procrustes and Ridge."
            ),
            "ridge": (
                "Linearly decodable information: allows arbitrary per-axis rescaling and linear mixing across "
                "architectures via regularized linear regression (identical 2-fold grouped OOF + 3-fold inner group CV)."
            ),
        },
        "best_single_teacher_selection_rules": {
            "a_best_per_depth_in_sample_max": (
                "Max over all constituent single teachers (3 for GPA_3Fam, 5 for GPA_5Fam) selected on the "
                "same evaluation data per depth and per map — explicitly favours the single teacher."
            ),
            "b_fixed_preselected_teacher": (
                "One fixed teacher per text chosen in advance before inspecting eval scores: "
                "llama31_8b for code (exp258_code, exp267_code), mistral7b for myth (exp264_myth) and Paper Sec. 4.1 C5."
            ),
        },
        "protocol": (
            "Same-ruler 2-fold grouped OOF (seed=2588 for code/myth ladder; exact seed=2288 domain-stratified for "
            "Paper Sec. 4.1 C5 headline & 50% repeat), identical 3-fold inner group CV for Ridge alpha, identical "
            "within-test-fold Top-1 retrieval, all three maps side by side (procrustes, procrustes_per_axis_scale, "
            "ridge), plus 10k paired group-bootstrap 95% CIs for EVERY consensus-minus-single-teacher contrast."
        ),
        "includes_last16_pca1024": True,
        "includes_student_qwen06b_hidden": student_states is not None,
        "includes_all_constituent_teachers": True,
        "paper_sec4_1_c5_headline": sec41,
        "exp258_code_3fam": res258,
        "exp267_code_5fam_6depth": res267,
        "exp264_world_myth_5fam_6depth": res264,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = JPL_V4 / "unified_ridge_procrustes_ladder_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"[UNIFIED_LADDER] ALL DONE in {time.time()-t0:.1f}s! Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
