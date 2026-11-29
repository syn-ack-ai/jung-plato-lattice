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


def score_oof_procrustes(X, Y, folds, g_ids, n_groups):
    """Exact 2-fold group-aware OOF Procrustes map (same folds as Ridge!) returning metrics & per-group SSE/SST/hits.
       If X.shape[1] != Y.shape[1], fits 256-dim PCA strictly on each train fold first (for 1024-dim student states)."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    N = Y.shape[0]
    pred_all = np.zeros_like(Y)
    hits_all = np.zeros(N, dtype=np.float64)
    for tf in (0, 1):
        tr, te = folds != tf, folds == tf
        X_tr, X_te = X[tr], X[te]
        if X_tr.shape[1] != Y.shape[1]:
            # Train-fold PCA to match Y.shape[1] (256) strictly inside fold!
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
        by_dep[dep] = {"llama31_8b": Zev["llama31_8b"], "mistral7b": Zev["mistral7b"], "GPA_3Fam": gpa3_ev}
    return by_dep


def run_ladder_dataset(ds_name: str, d_pack, depths: tuple, teacher_mats: dict, W_emb, tok,
                       best_single_key_fn, student_states=None):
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
        dep_out = {"ridge": {}, "procrustes": {}, "paired_boot_consensus_minus_best_single": {}}

        # 1. Surface rows (Ridge only — non-square surface features)
        for fn, g_tf in surf_grams.items():
            per_bk = {bk: score_oof_ridge_gram(g_tf, Ys[bk], folds, grps, g_ids, n_groups) for bk in blinds}
            dep_out["ridge"][fn] = {
                **{bk: {"r2_frob": per_bk[bk]["r2_frob"], "top1": per_bk[bk]["top1"]} for bk in blinds},
                "mean_r2_frob": round(float(np.mean([per_bk[bk]["r2_frob"] for bk in blinds])), 5),
                "mean_top1": round(float(np.mean([per_bk[bk]["top1"] for bk in blinds])), 5),
            }

        # 2. Neural rows: student (if available) + single teachers + GPA_3Fam + GPA_5Fam under BOTH Ridge AND Procrustes!
        neural_cands = []
        if student_states is not None and f"{ds_name}_{dep}" in student_states:
            neural_cands.append(("student_qwen06b_hidden", student_states[f"{ds_name}_{dep}"].astype(np.float64)))
        for k, mat in teacher_mats[dep].items():
            neural_cands.append((k, mat.astype(np.float64)))

        raw_ridge_cache = {}
        raw_proc_cache = {}
        for cname, Xmat in neural_cands:
            # Ridge Gram
            g_tf = {}
            for tf in (0, 1):
                tr, te = folds != tf, folds == tf
                g_tf[tf] = s21.dual_gram_centered(Xmat[tr], Xmat[te])
            per_r = {bk: score_oof_ridge_gram(g_tf, Ys[bk], folds, grps, g_ids, n_groups) for bk in blinds}
            raw_ridge_cache[cname] = per_r
            dep_out["ridge"][cname] = {
                **{bk: {"r2_frob": per_r[bk]["r2_frob"], "top1": per_r[bk]["top1"]} for bk in blinds},
                "mean_r2_frob": round(float(np.mean([per_r[bk]["r2_frob"] for bk in blinds])), 5),
                "mean_top1": round(float(np.mean([per_r[bk]["top1"] for bk in blinds])), 5),
            }
            # Procrustes
            per_p = {bk: score_oof_procrustes(Xmat, Ys[bk], folds, g_ids, n_groups) for bk in blinds}
            raw_proc_cache[cname] = per_p
            dep_out["procrustes"][cname] = {
                **{bk: {"r2_frob": per_p[bk]["r2_frob"], "top1": per_p[bk]["top1"]} for bk in blinds},
                "mean_r2_frob": round(float(np.mean([per_p[bk]["r2_frob"] for bk in blinds])), 5),
                "mean_top1": round(float(np.mean([per_p[bk]["top1"] for bk in blinds])), 5),
            }

        # 3. 10k Paired Group-Bootstrap CIs for consensus minus best single teacher under BOTH maps!
        best_s_k = best_single_key_fn(dep, dep_out["procrustes"])
        dep_out["best_single_teacher_key"] = best_s_k
        for cons_k in [ck for ck in ("GPA_3Fam", "GPA_5Fam") if ck in raw_ridge_cache]:
            dep_out["paired_boot_consensus_minus_best_single"][f"{cons_k}_minus_{best_s_k}"] = {
                "ridge": paired_group_boot_diff(raw_ridge_cache[cons_k], raw_ridge_cache[best_s_k], seed=2026 + dep),
                "procrustes": paired_group_boot_diff(raw_proc_cache[cons_k], raw_proc_cache[best_s_k], seed=3026 + dep),
            }

        # Concise summary line
        r_d, p_d = dep_out["ridge"], dep_out["procrustes"]
        c_main = "GPA_5Fam" if "GPA_5Fam" in r_d else "GPA_3Fam"
        b_r = dep_out["paired_boot_consensus_minus_best_single"][f"{c_main}_minus_{best_s_k}"]["ridge"]
        b_p = dep_out["paired_boot_consensus_minus_best_single"][f"{c_main}_minus_{best_s_k}"]["procrustes"]
        stu_s = f" | stu(R/P)={r_d['student_qwen06b_hidden']['mean_r2_frob']:.3f}/{p_d['student_qwen06b_hidden']['mean_r2_frob']:.3f}" if "student_qwen06b_hidden" in r_d else ""
        print(
            f"[{ds_name:11s} d={dep:2d}%] pos={r_d['pos_only']['mean_r2_frob']:.3f} | "
            f"k4+p={r_d['last4_emb+pos']['mean_r2_frob']:.3f} | k16+p={r_d['last16_emb+pos']['mean_r2_frob']:.3f} | "
            f"k16pca+p={r_d['last16_pca1024+pos']['mean_r2_frob']:.3f}{stu_s} | "
            f"{best_s_k[:3]}(R/P)={r_d[best_s_k]['mean_r2_frob']:.3f}/{p_d[best_s_k]['mean_r2_frob']:.3f} | "
            f"{c_main}(R/P)={r_d[c_main]['mean_r2_frob']:.3f}/{p_d[c_main]['mean_r2_frob']:.3f} | "
            f"dR={b_r['delta_r2_frob']:+.4f}{b_r['r2_boot_ci95']} dP={b_p['delta_r2_frob']:+.4f}{b_p['r2_boot_ci95']}",
            flush=True,
        )
        by_depth[f"depth_{dep}"] = dep_out
    return {"n_pts": len(grps), "n_groups": n_groups, "pca_k_used": pca_k_used, "by_depth": by_depth}


def main():
    t0 = time.time()
    W_emb, tok = s21.load_qwen06b_embeddings()
    stu_env = os.environ.get("STUDENT_STATES_NPZ", "")
    stu_p = Path(stu_env) if stu_env else (E258_DIR / "qwen06b_eval_states_code_and_myth.npz")
    student_states = dict(np.load(stu_p, allow_pickle=True)) if stu_p.exists() else None
    print(f"[UNIFIED_LADDER] student_states={student_states is not None} ({stu_p})", flush=True)

    import extract_world_myth_5fam_mlx as e264

    # 1. Exp 258 Code (3-Fam, 30/50/70%)
    d258 = dict(np.load(E258_DIR / "targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    m258 = load_teacher_eval_matrices_exp258(d258, tok)
    res258 = run_ladder_dataset("exp258_code", d258, (30, 50, 70), m258, W_emb, tok, lambda dep, p: "llama31_8b", student_states)

    # 2. Exp 267 Code 5-Fam 6-Depth (15/30/50/70/85/90%)
    d267 = dict(np.load(E267_DIR / "targets_code_5fam_6depth_gcca_gpa.npz", allow_pickle=True))
    m267 = load_teacher_eval_matrices_5fam(
        E267_DIR / "cache", "raw_code5f", E258_DIR / "data" / "code_train.jsonl", E258_DIR / "data" / "code_eval.jsonl",
        d267, (15, 30, 50, 70, 85, 90), tok, stratify_fn=None,
    )
    res267 = run_ladder_dataset("exp267_code", d267, (15, 30, 50, 70, 85, 90), m267, W_emb, tok, lambda dep, p: "llama31_8b", student_states)

    # 3. Exp 264 World Myth 5-Fam 6-Depth (15/30/50/70/85/90%)
    d264 = dict(np.load(E264_DIR / "targets_world_myth_5fam_gcca_gpa.npz", allow_pickle=True))
    m264 = load_teacher_eval_matrices_5fam(
        E264_DIR / "cache", "raw_world_myth", E264_DIR / "data" / "world_myth_train.jsonl", E264_DIR / "data" / "world_myth_eval.jsonl",
        d264, (15, 30, 50, 70, 85, 90), tok, stratify_fn=lambda rs: e264.stratify_balanced(rs, per_work=100),
    )
    res264 = run_ladder_dataset(
        "exp264_myth", d264, (15, 30, 50, 70, 85, 90), m264, W_emb, tok,
        lambda dep, p: max(("mistral7b", "llama31_8b"), key=lambda k: p[k]["mean_r2_frob"]),
        student_states,
    )

    report = {
        "protocol": (
            "Same-ruler 2-fold grouped OOF (seed=2588), identical 3-fold inner group CV for Ridge alpha, "
            "identical within-test-fold Top-1 retrieval, side-by-side Ridge and Procrustes maps, plus 10k "
            "paired group-bootstrap 95% CIs for consensus minus best single teacher."
        ),
        "includes_last16_pca1024": True,
        "includes_student_qwen06b_hidden": student_states is not None,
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
