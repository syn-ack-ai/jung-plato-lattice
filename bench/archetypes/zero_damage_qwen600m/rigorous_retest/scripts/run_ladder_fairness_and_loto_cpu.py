"""Ladder Fairness Audit (Full-Width vs. Unified PCA-256 + Variance Retained + Student-vs-Teacher CIs)
& Leave-One-Teacher-Out (LOTO) Consensus Analysis across ALL 6 Depths on Code (exp267) and World Myth (exp264).

Directly addresses Referee Notes items 1(a-d) & 2:
  1a. Full-width Ridge for EVERY teacher (raw hidden states, NO PCA) alongside `student_qwen06b_hidden` (1024D).
  1b. ONE unified PCA-256 protocol for ALL sources (`student_qwen06b` + all 5 teachers): 256-dim PCA fitted
      strictly inside each CV eval train fold (`folds != tf`) on the EXACT same passages/functions, scored
      under ALL THREE maps (`procrustes`, `procrustes_per_axis_scale`, `ridge`), plus side-by-side comparison
      against train-corpus PCA-256 for every teacher.
  1c. Exact top-256 variance retained (`sum(s[:256]^2) / sum(s^2)`) per model per depth (eval train folds for
      student + all 5 teachers + both blind judges, and train corpus for teachers + blind judges).
  1d. 10,000-draw paired group-bootstrap 95% CIs (deterministic `zlib.crc32` seeds) for
      `student minus each single teacher` under BOTH full-width Ridge AND unified PCA-256 (all 3 maps).
  2.  Leave-one-teacher-out consensus (`GPA_4Fam_drop_<teacher>` for every teacher: gemma4_31b, inkling2_mini,
      qwen38_27b, llama31_8b, mistral7b) across all 6 depths (15/30/50/70/85/90%, highlighting 70/85/90%)
      under ALL THREE maps, with paired 10k group-bootstrap 95% CIs vs. `GPA_5Fam` and vs. fixed single teacher.

Saves: `bench/archetypes/zero_damage_qwen600m/rigorous_retest/v4_reasoning_unlock/ladder_fairness_and_loto_report.json`
"""
import gc
import json
import os
from pathlib import Path
import sys
import time
import zlib

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[5]
RIG_DIR = Path(__file__).resolve().parent.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(REPO_ROOT.parent)))

E258_DIR = SYS_ROOT / "exp258_code_lattice"
E261_DIR = SYS_ROOT / "exp261_whole_model"
E264_DIR = SYS_ROOT / "exp264_world_myth_jung"
E267_DIR = SYS_ROOT / "exp267_code_5fam_6depth"
for p in (str(E258_DIR), str(E264_DIR), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import extract_and_align_code_lattice as cl  # noqa: E402
import extract_world_myth_5fam_mlx as e264  # noqa: E402
import run_section2_1_lexical_lattice_baselines as s21  # noqa: E402
import run_unified_ridge_procrustes_ladder_cpu as ul  # noqa: E402

TEACHERS_5 = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b")
TEACHERS_3 = ("gemma4_31b", "llama31_8b", "mistral7b")
BLINDS = ("phi4_mini", "olmo3_7b")
ALL_7 = TEACHERS_5 + BLINDS
DEPTHS = (15, 30, 50, 70, 85, 90)


def det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def paired_group_boot_diff_with_targets(res_a_by_bk, res_b_by_bk, n_boot=10000, seed=2026):
    """Exact 10k paired group-bootstrap 95% CI for (A - B) BOTH averaged across blind judges
    AND split per target (`phi4_mini`, `olmo3_7b`) using the exact same resample indices."""
    bks = list(res_a_by_bk.keys())
    G = len(res_a_by_bk[bks[0]]["g_cnt"])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, size=(n_boot, G))

    dr2_mean_boot = np.zeros(n_boot, dtype=np.float64)
    dt1_mean_boot = np.zeros(n_boot, dtype=np.float64)
    obs_dr2_l, obs_dt1_l = [], []
    by_target = {}
    for bk in bks:
        A, B = res_a_by_bk[bk], res_b_by_bk[bk]
        sst = A["g_sst"]
        cnt = A["g_cnt"]
        obs_r2 = (1.0 - A["g_sse"].sum() / max(1e-12, sst.sum())) - (1.0 - B["g_sse"].sum() / max(1e-12, sst.sum()))
        obs_t1 = (A["g_hit"].sum() - B["g_hit"].sum()) / max(1.0, cnt.sum())
        obs_dr2_l.append(obs_r2)
        obs_dt1_l.append(obs_t1)

        sst_b = np.maximum(1e-12, sst[idx].sum(axis=1))
        cnt_b = np.maximum(1.0, cnt[idx].sum(axis=1))
        dr2_b = (B["g_sse"][idx].sum(axis=1) - A["g_sse"][idx].sum(axis=1)) / sst_b
        dt1_b = (A["g_hit"][idx].sum(axis=1) - B["g_hit"][idx].sum(axis=1)) / cnt_b
        dr2_mean_boot += dr2_b
        dt1_mean_boot += dt1_b

        r2_lo_t, r2_hi_t = np.percentile(dr2_b, [2.5, 97.5])
        t1_lo_t, t1_hi_t = np.percentile(dt1_b, [2.5, 97.5])
        r2_p_t = min(1.0, 2.0 * min(float(np.mean(dr2_b <= 0.0)), float(np.mean(dr2_b >= 0.0))))
        t1_p_t = min(1.0, 2.0 * min(float(np.mean(dt1_b <= 0.0)), float(np.mean(dt1_b >= 0.0))))
        by_target[bk] = {
            "delta_r2_frob": round(float(obs_r2), 5),
            "r2_boot_ci95": [round(float(r2_lo_t), 5), round(float(r2_hi_t), 5)],
            "r2_boot_p": round(max(r2_p_t, 1.0 / n_boot), 5),
            "r2_excludes_zero": bool(r2_lo_t > 0.0 or r2_hi_t < 0.0),
            "delta_top1": round(float(obs_t1), 5),
            "top1_boot_ci95": [round(float(t1_lo_t), 5), round(float(t1_hi_t), 5)],
            "top1_boot_p": round(max(t1_p_t, 1.0 / n_boot), 5),
            "top1_excludes_zero": bool(t1_lo_t > 0.0 or t1_hi_t < 0.0),
        }

    dr2_mean_boot /= float(len(bks))
    dt1_mean_boot /= float(len(bks))
    r2_lo, r2_hi = np.percentile(dr2_mean_boot, [2.5, 97.5])
    t1_lo, t1_hi = np.percentile(dt1_mean_boot, [2.5, 97.5])
    r2_p = min(1.0, 2.0 * min(float(np.mean(dr2_mean_boot <= 0.0)), float(np.mean(dr2_mean_boot >= 0.0))))
    t1_p = min(1.0, 2.0 * min(float(np.mean(dt1_mean_boot <= 0.0)), float(np.mean(dt1_mean_boot >= 0.0))))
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
        "by_target": by_target,
    }


def gram_top_k_eig(Xc: np.ndarray, k: int = 256):
    """Exact top-k principal directions & exact variance-retained ratio via Gram matrix (fast for any N x D!).
    Returns (V_k [D x k], var_retained_256 [float])."""
    Xc = np.asarray(Xc, dtype=np.float64)
    N, D = Xc.shape
    if D <= N:
        C = Xc.T @ Xc
        w, V = np.linalg.eigh(C)
        w = np.maximum(w[::-1], 0.0)
        V = V[:, ::-1]
        kk = min(k, len(w))
        vret = float(w[:kk].sum() / max(1e-12, w.sum()))
        return V[:, :kk], vret
    G = Xc @ Xc.T
    w, U = np.linalg.eigh(G)
    w = np.maximum(w[::-1], 0.0)
    U = U[:, ::-1]
    kk = min(k, int(np.sum(w > 1e-12)))
    vret = float(w[:kk].sum() / max(1e-12, w.sum()))
    V_k = (Xc.T @ U[:, :kk]) / np.sqrt(np.maximum(1e-12, w[:kk]))[None, :]
    return V_k, vret


def eval_unified_fold_pca256_all_maps(X_raw: np.ndarray, Ys: dict, folds: np.ndarray, grps: list, g_ids: np.ndarray, n_groups: int):
    """ONE identical PCA-256 protocol fitted strictly on each CV eval train fold (`folds != tf`) for ANY source X_raw.
    Evaluates under ALL THREE maps: ridge, procrustes_per_axis_scale, procrustes.
    Also returns mean top-256 variance retained across the 2 eval train folds."""
    X_raw = np.asarray(X_raw, dtype=np.float64)
    Z_folds = {}
    vrets = []
    g_tf = {}
    for tf in (0, 1):
        tr, te = folds != tf, folds == tf
        mx = X_raw[tr].mean(axis=0, keepdims=True)
        Xc_tr = X_raw[tr] - mx
        Xc_te = X_raw[te] - mx
        Vk, vret = gram_top_k_eig(Xc_tr, k=256)
        vrets.append(vret)
        Z_tr = Xc_tr @ Vk
        Z_te = Xc_te @ Vk
        Z_folds[tf] = (Z_tr, Z_te)
        g_tf[tf] = s21.dual_gram_centered(Z_tr, Z_te)

    # 1. Ridge on unified fold-PCA-256
    res_r = {bk: ul.score_oof_ridge_gram(g_tf, Ys[bk], folds, grps, g_ids, n_groups) for bk in BLINDS}

    # 2. Procrustes & Per-Axis Scale on the EXACT same fold-PCA-256 projections!
    def eval_proc_from_fold_z(per_axis: bool):
        out = {}
        for bk in BLINDS:
            Y = Ys[bk]
            N = Y.shape[0]
            pred_all = np.zeros_like(Y)
            hits_all = np.zeros(N, dtype=np.float64)
            for tf in (0, 1):
                tr, te = folds != tf, folds == tf
                Z_tr, Z_te = Z_folds[tf]
                if per_axis:
                    params = ul.fit_procrustes_per_axis_scale(Z_tr, Y[tr])
                    pred_te = ul.apply_procrustes_per_axis_scale(Z_te, params)
                else:
                    params = cl.fit_procrustes_map(Z_tr, Y[tr])
                    pred_te = cl.apply_procrustes_map(Z_te, params)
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
            out[bk] = {
                "r2_frob": round(r2, 5), "top1": round(float(hits_all.mean()), 5),
                "g_sse": np.bincount(g_ids, weights=sse_pt, minlength=n_groups),
                "g_sst": np.bincount(g_ids, weights=sst_pt, minlength=n_groups),
                "g_hit": np.bincount(g_ids, weights=hits_all, minlength=n_groups),
                "g_cnt": np.bincount(g_ids, minlength=n_groups).astype(np.float64),
            }
        return out

    res_p = eval_proc_from_fold_z(per_axis=False)
    res_pa = eval_proc_from_fold_z(per_axis=True)
    return {
        "ridge": res_r,
        "procrustes": res_p,
        "procrustes_per_axis_scale": res_pa,
        "eval_fold_pca256_var_retained_by_fold": [round(v, 5) for v in vrets],
        "eval_fold_pca256_var_retained_mean": round(float(np.mean(vrets)), 5),
    }


def eval_full_width_ridge(X_raw: np.ndarray, Ys: dict, folds: np.ndarray, grps: list, g_ids: np.ndarray, n_groups: int):
    X_raw = np.asarray(X_raw, dtype=np.float64)
    g_tf = {}
    for tf in (0, 1):
        tr, te = folds != tf, folds == tf
        g_tf[tf] = s21.dual_gram_centered(X_raw[tr], X_raw[te])
    return {bk: ul.score_oof_ridge_gram(g_tf, Ys[bk], folds, grps, g_ids, n_groups) for bk in BLINDS}


def eval_256_all_maps(Z_ev: np.ndarray, Ys: dict, folds: np.ndarray, grps: list, g_ids: np.ndarray, n_groups: int):
    Z_ev = np.asarray(Z_ev, dtype=np.float64)
    g_tf = {}
    for tf in (0, 1):
        tr, te = folds != tf, folds == tf
        g_tf[tf] = s21.dual_gram_centered(Z_ev[tr], Z_ev[te])
    return {
        "ridge": {bk: ul.score_oof_ridge_gram(g_tf, Ys[bk], folds, grps, g_ids, n_groups) for bk in BLINDS},
        "procrustes": {bk: ul.score_oof_procrustes(Z_ev, Ys[bk], folds, g_ids, n_groups, per_axis_scale=False) for bk in BLINDS},
        "procrustes_per_axis_scale": {bk: ul.score_oof_procrustes(Z_ev, Ys[bk], folds, g_ids, n_groups, per_axis_scale=True) for bk in BLINDS},
    }


def pub_per_bk(per_bk: dict):
    return {
        **{bk: {"r2_frob": per_bk[bk]["r2_frob"], "top1": per_bk[bk]["top1"]} for bk in BLINDS},
        "mean_r2_frob": round(float(np.mean([per_bk[bk]["r2_frob"] for bk in BLINDS])), 5),
        "mean_top1": round(float(np.mean([per_bk[bk]["top1"] for bk in BLINDS])), 5),
    }


def run_dataset(ds_name: str, stu_pfx: str, raw_dir: Path, raw_pfx: str,
                tr_rows_path: Path, ev_rows_path: Path, d_pack_path: Path,
                fixed_teacher: str, tok, stu_npz, stratify_fn=None):
    t0 = time.time()
    d_pack = dict(np.load(d_pack_path, allow_pickle=True))
    grps = [str(x) for x in d_pack["ev_pt_groups"].tolist()]
    folds, uniq, g_ids = ul.make_2fold_groups(grps)
    n_groups = len(uniq)
    q_enc = lambda s: tok.encode(s, add_special_tokens=False)

    raw_files = {k: np.load(raw_dir / f"{raw_pfx}_{k}.npz") for k in ALL_7}
    tr_rows = [json.loads(l) for l in open(tr_rows_path) if l.strip()]
    if stratify_fn is not None:
        tr_rows = stratify_fn(tr_rows)
    ev_rows = [json.loads(l) for l in open(ev_rows_path) if l.strip()]

    def keep_mask(rows, split_pfx):
        ks = []
        for i, r in enumerate(rows):
            ns = len(r["segs"])
            ok_m = all(bool(raw_files[k][f"{split_pfx}_ok"][i]) and int(raw_files[k][f"{split_pfx}_cnt"][i]) == ns for k in ALL_7)
            q_ids, q_pts = cl.boundary_token_indices(q_enc, r["segs"], allow_merge_tie=True)
            ks.append(ok_m and (4 <= len(q_ids) <= 512) and (len(q_pts) == ns))
        return np.array(ks, dtype=bool)

    tr_k = keep_mask(tr_rows, "tr")
    ev_k = keep_mask(ev_rows, "ev")
    print(f"[{ds_name}] Aligned rows: tr={int(tr_k.sum())}/{len(tr_k)}, ev={int(ev_k.sum())}/{len(ev_k)}, pts={len(grps)}, groups={n_groups}", flush=True)

    raw_dims = {"student_qwen06b": int(stu_npz[f"{stu_pfx}_15"].shape[1])}
    for k in ALL_7:
        raw_dims[k] = int(raw_files[k]["ev_pts_15"].shape[1])

    by_depth = {}
    for dep in DEPTHS:
        td = time.time()
        Ys = {bk: d_pack[f"{bk}_{dep}_ev"].astype(np.float64) for bk in BLINDS}
        X_stu_ev = stu_npz[f"{stu_pfx}_{dep}"].astype(np.float64)

        # Slice aligned raw train & eval matrices for ALL 7 models at this depth
        raw_ev = {}
        raw_tr_pca = {}
        tr_pca_vret = {}
        Z_tr_corp, Z_ev_corp = {}, {}
        for k in ALL_7:
            Xtr_k = cl._slice_keep(raw_files[k][f"tr_pts_{dep}"], raw_files[k]["tr_cnt"], raw_files[k]["tr_ok"], tr_k)
            Xev_k = cl._slice_keep(raw_files[k][f"ev_pts_{dep}"], raw_files[k]["ev_cnt"], raw_files[k]["ev_ok"], ev_k)
            assert Xev_k.shape[0] == len(grps), f"{ds_name} d={dep} {k} ev mismatch"
            raw_ev[k] = Xev_k
            # Train-corpus PCA-256 + exact top-256 variance retained on train corpus
            Ztr_k, Zev_k, vexp_k = cl.pca_project(Xtr_k, Xev_k, d_out=256)
            tr_pca_vret[k] = round(float(vexp_k), 5)
            if k in TEACHERS_5:
                Z_tr_corp[k] = Ztr_k
                Z_ev_corp[k] = Zev_k
            del Xtr_k

        # Eval-train-fold variance retained for blind judges too (Item 1c completeness)
        blind_ev_vret = {}
        for bk in BLINDS:
            vs = []
            for tf in (0, 1):
                tr = folds != tf
                Xc = raw_ev[bk][tr].astype(np.float64)
                Xc = Xc - Xc.mean(axis=0, keepdims=True)
                _, vr = gram_top_k_eig(Xc, k=256)
                vs.append(vr)
            blind_ev_vret[bk] = round(float(np.mean(vs)), 5)

        # ---- ITEM 1a: Full-width Ridge for student + ALL 5 teachers ----
        fw_cache = {"student_qwen06b": eval_full_width_ridge(X_stu_ev, Ys, folds, grps, g_ids, n_groups)}
        for k in TEACHERS_5:
            fw_cache[k] = eval_full_width_ridge(raw_ev[k], Ys, folds, grps, g_ids, n_groups)

        # ---- ITEM 1b & 1c: Unified eval-train-fold PCA-256 protocol for student + ALL 5 teachers ----
        upca_cache = {"student_qwen06b": eval_unified_fold_pca256_all_maps(X_stu_ev, Ys, folds, grps, g_ids, n_groups)}
        for k in TEACHERS_5:
            upca_cache[k] = eval_unified_fold_pca256_all_maps(raw_ev[k], Ys, folds, grps, g_ids, n_groups)

        # ---- ITEM 1d: Paired 10k group-bootstrap CIs (mean AND split by Phi-4-mini / OLMo 3 7B) ----
        stu_minus_teacher = {
            "full_width_ridge": {"pca_protocol": "none_full_raw_hidden_width_per_model"},
            "unified_eval_fold_pca256": {
                "pca_protocol": "eval_train_fold_pca256_identical_for_student_and_all_teachers",
                "ridge": {}, "procrustes_per_axis_scale": {}, "procrustes": {},
            },
        }
        for k in TEACHERS_5:
            stu_minus_teacher["full_width_ridge"][f"student_minus_{k}"] = paired_group_boot_diff_with_targets(
                fw_cache["student_qwen06b"], fw_cache[k], seed=det_seed(f"{ds_name}|d{dep}|fw_ridge|stu-{k}")
            )
            for mp in ("ridge", "procrustes_per_axis_scale", "procrustes"):
                stu_minus_teacher["unified_eval_fold_pca256"][mp][f"student_minus_{k}"] = paired_group_boot_diff_with_targets(
                    upca_cache["student_qwen06b"][mp], upca_cache[k][mp], seed=det_seed(f"{ds_name}|d{dep}|upca_{mp}|stu-{k}")
                )

        # ---- ITEM 2: Leave-one-teacher-out consensus (`GPA_4Fam_drop_<t>`) + GPA_5Fam + GPA_3Fam + single teachers (train-corpus PCA-256) ----
        _, gpa5_ev = cl.gpa_consensus([Z_tr_corp[k] for k in TEACHERS_5], [Z_ev_corp[k] for k in TEACHERS_5], n_iters=10)
        _, gpa3_ev = cl.gpa_consensus([Z_tr_corp[k] for k in TEACHERS_3], [Z_ev_corp[k] for k in TEACHERS_3], n_iters=10)
        loto_ev = {}
        for drop_k in TEACHERS_5:
            kept = [k for k in TEACHERS_5 if k != drop_k]
            _, g4_ev = cl.gpa_consensus([Z_tr_corp[k] for k in kept], [Z_ev_corp[k] for k in kept], n_iters=10)
            loto_ev[f"GPA_4Fam_drop_{drop_k}"] = g4_ev

        corp_cache = {}
        for cname, Zmat in list(Z_ev_corp.items()) + [("GPA_3Fam", gpa3_ev), ("GPA_5Fam", gpa5_ev)] + list(loto_ev.items()):
            corp_cache[cname] = eval_256_all_maps(Zmat, Ys, folds, grps, g_ids, n_groups)

        # Paired 10k group-bootstrap CIs for LOTO: `GPA_4Fam_drop_<t> - GPA_5Fam` & `GPA_4Fam_drop_<t> - fixed_teacher` & `GPA_3Fam - GPA_5Fam`
        loto_contrasts = {"pca_protocol": "train_corpus_pca256_matching_committed_consensus_pipeline"}
        for lname in list(loto_ev.keys()) + ["GPA_3Fam"]:
            loto_contrasts[lname] = {
                "minus_GPA_5Fam": {
                    mp: paired_group_boot_diff_with_targets(corp_cache[lname][mp], corp_cache["GPA_5Fam"][mp], seed=det_seed(f"{ds_name}|d{dep}|{lname}-GPA5|{mp}"))
                    for mp in ("ridge", "procrustes_per_axis_scale", "procrustes")
                },
                f"minus_fixed_{fixed_teacher}": {
                    mp: paired_group_boot_diff_with_targets(corp_cache[lname][mp], corp_cache[fixed_teacher][mp], seed=det_seed(f"{ds_name}|d{dep}|{lname}-{fixed_teacher}|{mp}"))
                    for mp in ("ridge", "procrustes_per_axis_scale", "procrustes")
                },
            }

        var_ret_table = {
            "eval_train_fold_pca256_mean": {
                "pca_protocol": "eval_train_fold_pca256_fitted_strictly_inside_each_cv_train_fold",
                "student_qwen06b": upca_cache["student_qwen06b"]["eval_fold_pca256_var_retained_mean"],
                **{k: upca_cache[k]["eval_fold_pca256_var_retained_mean"] for k in TEACHERS_5},
                **blind_ev_vret,
            },
            "train_corpus_pca256": {
                "pca_protocol": "train_corpus_pca256_fitted_on_full_train_corpus_teachers_and_blinds",
                **tr_pca_vret,
            },
        }

        by_depth[f"depth_{dep}"] = {
            "variance_retained_top256": var_ret_table,
            "full_width_ridge": {
                "pca_protocol": "none_full_raw_hidden_width_per_model",
                **{k: pub_per_bk(fw_cache[k]) for k in ("student_qwen06b",) + TEACHERS_5},
            },
            "unified_eval_fold_pca256": {
                "pca_protocol": "eval_train_fold_pca256_identical_for_student_and_all_teachers",
                **{
                    mp: {k: pub_per_bk(upca_cache[k][mp]) for k in ("student_qwen06b",) + TEACHERS_5}
                    for mp in ("ridge", "procrustes_per_axis_scale", "procrustes")
                },
            },
            "train_corpus_pca256_and_loto": {
                "pca_protocol": "train_corpus_pca256_matching_committed_consensus_pipeline_teachers_only",
                **{
                    mp: {k: pub_per_bk(corp_cache[k][mp]) for k in corp_cache}
                    for mp in ("ridge", "procrustes_per_axis_scale", "procrustes")
                },
            },
            "paired_boot_10k_student_minus_each_teacher": stu_minus_teacher,
            "paired_boot_10k_loto_contrasts": loto_contrasts,
            "elapsed_sec": round(time.time() - td, 1),
        }

        # Live concise console summary
        fw_stu = by_depth[f"depth_{dep}"]["full_width_ridge"]["student_qwen06b"]["mean_r2_frob"]
        fw_ts = " ".join(f"{k[:4]}={by_depth[f'depth_{dep}']['full_width_ridge'][k]['mean_r2_frob']:.3f}" for k in TEACHERS_5)
        up_stu = by_depth[f"depth_{dep}"]["unified_eval_fold_pca256"]["ridge"]["student_qwen06b"]["mean_r2_frob"]
        up_ts = " ".join(f"{k[:4]}={by_depth[f'depth_{dep}']['unified_eval_fold_pca256']['ridge'][k]['mean_r2_frob']:.3f}" for k in TEACHERS_5)
        l5 = by_depth[f"depth_{dep}"]["train_corpus_pca256_and_loto"]["ridge"]["GPA_5Fam"]["mean_r2_frob"]
        dg = loto_contrasts["GPA_4Fam_drop_gemma4_31b"]["minus_GPA_5Fam"]["ridge"]["delta_r2_frob"]
        di = loto_contrasts["GPA_4Fam_drop_inkling2_mini"]["minus_GPA_5Fam"]["ridge"]["delta_r2_frob"]
        dq = loto_contrasts["GPA_4Fam_drop_qwen38_27b"]["minus_GPA_5Fam"]["ridge"]["delta_r2_frob"]
        print(
            f"[{ds_name:11s} d={dep:2d}%] FW_R: stu={fw_stu:.3f} | {fw_ts} || "
            f"uPCA256_R: stu={up_stu:.3f} | {up_ts} || "
            f"LOTO_R(vs GPA5={l5:.3f}): -gem={dg:+.4f} -ink={di:+.4f} -qwn={dq:+.4f} ({time.time()-td:.1f}s)",
            flush=True,
        )
        del raw_ev, Z_tr_corp, Z_ev_corp
        gc.collect()

    return {
        "n_pts": len(grps),
        "n_groups": n_groups,
        "raw_hidden_dims": raw_dims,
        "fixed_ref_teacher": fixed_teacher,
        "by_depth": by_depth,
        "elapsed_sec": round(time.time() - t0, 1),
    }


def main():
    t0 = time.time()
    _, tok = s21.load_qwen06b_embeddings()
    stu_npz = dict(np.load(E258_DIR / "qwen06b_eval_states_code_and_myth.npz", allow_pickle=True))

    res_code = run_dataset(
        "exp267_code", "exp267_code",
        E267_DIR / "cache", "raw_code5f",
        E261_DIR / "code_train_ast_dense.jsonl", E261_DIR / "code_eval_ast_dense.jsonl",
        E267_DIR / "targets_code_5fam_6depth_gcca_gpa.npz",
        "llama31_8b", tok, stu_npz, stratify_fn=None,
    )
    res_myth = run_dataset(
        "exp264_myth", "exp264_myth",
        E264_DIR / "cache", "raw_world_myth",
        E264_DIR / "data" / "world_myth_train.jsonl", E264_DIR / "data" / "world_myth_eval.jsonl",
        E264_DIR / "targets_world_myth_5fam_gcca_gpa.npz",
        "mistral7b", tok, stu_npz, stratify_fn=lambda rs: e264.stratify_balanced(rs, per_work=100),
    )

    report = {
        "description": (
            "Ladder Fairness Audit (full-width Ridge for all teachers vs student; unified eval-train-fold PCA-256 "
            "protocol for student + all teachers across all 3 maps; exact top-256 variance retained per model per depth; "
            "10k paired group-bootstrap CIs for student minus each single teacher) AND Leave-One-Teacher-Out (LOTO) "
            "consensus analysis (dropping each of the 5 teachers in turn) across all 6 depths (15/30/50/70/85/90%) "
            "on Code (exp267) and World Myth (exp264)."
        ),
        "protocol": {
            "cv_split": "Exact 2-fold group-aware split (seed=2588) matching unified_ridge_procrustes_ladder_report.json",
            "inner_cv_alphas": ul.ALPHAS,
            "bootstrap_draws": 10000,
            "bootstrap_seed_rule": "deterministic zlib.crc32 per contrast tag",
            "blind_targets": list(BLINDS),
            "teachers_5": list(TEACHERS_5),
        },
        "exp267_code_5fam_6depth": res_code,
        "exp264_world_myth_5fam_6depth": res_myth,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = JPL_V4 / "ladder_fairness_and_loto_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"[FAIRNESS_LOTO] ALL DONE in {time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
