"""PCA k = 1024 Robustness Extension (CPU-Only, Cached Activations; Description Only — Registered k = 256 Unchanged).

STATUS: EXPLORATORY_UNREGISTERED (robustness description only; NO new training arm; NO larger k after this).
Committed prior to running.

Part 3a — Agreement Spectrum at k = 1024 (`pca_k1024_agreement_spectrum_report.json`):
  - Projects each of the 5 teachers to its top 1,024 centered-covariance PCA components (training split only)
    and fits a 1,024-direction whitened GCCA on:
      (1) All-4 training set (`N = 32,107` pts: World Myth + English Bible + Hebrew Torah + Formal Logic)
      (2) World Myth 5-family ladder training set (`exp264`)
      (3) Code 5-family ladder training set (`exp267`)
    at depths `30 / 50 / 70 / 85%`.
  - Runs the exact same 5 one-teacher-row-shuffled baselines (each teacher shuffled in turn) and all-5-shuffled
    null baseline as PCA Item 4 (`8735bbb`).
  - Reports per (dataset, depth):
      * number of directions above each shuffled baseline
      * full 1,024-rank agreement curves (`intact_mean_r2`, `shuf1_avg_mean_r2`, `null5_mean_r2`, pairwise corr)
      * exact rank at which mean agreement falls within `0.02` of the all-shuffled null (both rank-matched
        `null5_mean_r2[r] + 0.02` and conservative global `max(null5_mean_r2) + 0.02`)
      * `var_kept` at `k = 1024` per teacher.

Part 3b — Ladder Extension at k = 1024 (`pca_k1024_ladder_extension_report.json`):
  - Code 5-family ladder at `50 / 70 / 85 / 90%` and World Myth 5-family ladder at `70%`, `k = 1024`.
  - Equal-weight `GPA_5Fam` minus best single teacher under BOTH Ridge and rotation-only Procrustes,
    exact same `seed = 2588` 2-fold group-aware split and 10,000-draw paired group-bootstrap 95% CIs
    as `unified_ridge_procrustes_ladder_report.json` and `pca_k_sensitivity_myth_code_ladders_report.json`.
  - Pre-stated question: does the code deficit at `70 / 85 / 90%` have a 95% CI that includes `0` at `k = 1024`?
  - Reports chosen Ridge penalties (grid `0.1..10,000`). No larger `k` after this.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[5]
RIG_DIR = Path(__file__).resolve().parent.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(REPO_ROOT.parent)))
E258_DIR = SYS_ROOT / "exp258_code_lattice"
E261_DIR = SYS_ROOT / "exp261_whole_model"
E264_DIR = SYS_ROOT / "exp264_world_myth_jung"
E265_DIR = SYS_ROOT / "exp265_torah_bible_myth"
E266_DIR = SYS_ROOT / "exp266_formal_logic"
E267_DIR = SYS_ROOT / "exp267_code_5fam_6depth"

for p in (str(Path(__file__).resolve().parent), str(RIG_DIR), str(E258_DIR), str(E264_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import extract_and_align_code_lattice as cl  # noqa: E402
import extract_world_myth_5fam_mlx as e264  # noqa: E402
import run_pca_robustness_and_gcca_spectrum_cpu as pr  # noqa: E402
import run_unified_ridge_procrustes_ladder_cpu as ul  # noqa: E402

K_DIM = 1024
DEPTHS_3A = (30, 50, 70, 85)
TEACHERS_5 = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b")
BLINDS = ("phi4_mini", "olmo3_7b")
ALL_7 = TEACHERS_5 + BLINDS


def _pca_top_k_train_only(Xtr: np.ndarray, Xev: np.ndarray = None, k: int = K_DIM):
    """Exact centered-covariance train-only PCA (matching `cl.pca_project`) returning RMS-1 Ztr, optional Zev, and var_kept."""
    Xtr64 = np.asarray(Xtr, dtype=np.float64)
    mu = Xtr64.mean(axis=0, keepdims=True)
    Xc = Xtr64 - mu
    cov = (Xc.T @ Xc) / float(len(Xc))
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    V_k = vecs[:, order[:k]]
    tot_v = float(np.maximum(0.0, vals).sum())
    var_k = float(np.maximum(0.0, vals[order[:k]]).sum() / max(1e-12, tot_v))
    Ztr = Xc @ V_k
    rms = max(1e-12, float(np.sqrt(np.mean(Ztr ** 2))))
    Ztr /= rms
    if Xev is not None:
        Zev = ((np.asarray(Xev, dtype=np.float64) - mu) @ V_k) / rms
        return Ztr, Zev, var_k
    return Ztr, var_k


def _orthonormal_basis_centered(X: np.ndarray) -> np.ndarray:
    Xc = X - X.mean(axis=0, keepdims=True)
    Q, _ = np.linalg.qr(Xc, mode="reduced")
    return Q


def _run_3a_agreement_block(ds_label: str, dep: int, raw_views_5: dict):
    """Fit top-1024 PCA + 1024-direction whitened GCCA + 5 one-teacher-shuffled + all-5-shuffled baselines."""
    t0 = time.time()
    Z_views = []
    var_kept = {}
    for tn in TEACHERS_5:
        z_t, vk = _pca_top_k_train_only(raw_views_5[tn], Xev=None, k=K_DIM)
        Z_views.append(z_t)
        var_kept[tn] = round(vk, 6)
    N = int(Z_views[0].shape[0])

    # Orthonormal centered bases of each teacher's 1,024-dim space
    Q_intact = [_orthonormal_basis_centered(z) for z in Z_views]

    # Intact 1,024-direction whitened GCCA
    G_intact, eigs_intact = pr._fit_whitened_gcca_with_eigs(Z_views, d_out=K_DIM, reg=0.05)
    ag_intact = pr._per_direction_teacher_agreement(G_intact, Q_intact)

    # One-teacher-shuffled baselines across all 5 teachers
    shuf1_mean_r2_all = []
    shuf1_pair_all = []
    shuf1_own_max_all = []
    by_shuf_t = {}
    for ti, tn in enumerate(TEACHERS_5):
        rng = np.random.default_rng(102400 + dep * 10 + ti)
        perm = rng.permutation(N)
        Zv_s = [z[perm] if j == ti else z for j, z in enumerate(Z_views)]
        Qv_s = [Q_intact[j][perm] if j == ti else Q_intact[j] for j in range(len(TEACHERS_5))]
        G_s, _ = pr._fit_whitened_gcca_with_eigs(Zv_s, d_out=K_DIM, reg=0.05)
        ag_s = pr._per_direction_teacher_agreement(G_s, Qv_s)

        own_r2 = ag_s["per_teacher_r2"][ti]
        own_max = float(np.max(own_r2))
        shuf1_mean_r2_all.append(ag_s["mean_r2"])
        shuf1_pair_all.append(ag_s["mean_pair_corr"])
        shuf1_own_max_all.append(own_max)
        by_shuf_t[tn] = {
            "n_intact_gt_shuf1_mean_r2": int(np.sum(ag_intact["mean_r2"] > ag_s["mean_r2"])),
            "n_intact_gt_shuf1_pair_corr": int(np.sum(ag_intact["mean_pair_corr"] > ag_s["mean_pair_corr"])),
            "max_shuffled_teacher_own_r2": round(own_max, 5),
            "mean_shuffled_teacher_own_r2": round(float(np.mean(own_r2)), 5),
            "n_intact_min_teacher_gt_shuf_own_max": int(np.sum(ag_intact["min_teacher_r2"] > own_max)),
        }

    shuf1_avg_mean_r2 = np.mean(shuf1_mean_r2_all, axis=0)
    shuf1_max_mean_r2 = np.max(shuf1_mean_r2_all, axis=0)
    shuf1_avg_pair = np.mean(shuf1_pair_all, axis=0)
    shuf1_max_pair = np.max(shuf1_pair_all, axis=0)
    shuf1_global_own_max = float(max(shuf1_own_max_all))

    # All-5-teachers-shuffled null baseline (independent row permutations per teacher)
    rng_null = np.random.default_rng(204800 + dep * 10)
    perms_5 = [rng_null.permutation(N) for _ in range(len(TEACHERS_5))]
    Zv_null = [Z_views[j][perms_5[j]] for j in range(len(TEACHERS_5))]
    Qv_null = [Q_intact[j][perms_5[j]] for j in range(len(TEACHERS_5))]
    G_null, _ = pr._fit_whitened_gcca_with_eigs(Zv_null, d_out=K_DIM, reg=0.05)
    ag_null = pr._per_direction_teacher_agreement(G_null, Qv_null)
    null5_mean_r2 = ag_null["mean_r2"]
    null5_max = float(np.max(null5_mean_r2))
    null5_pair_max = float(np.max(ag_null["mean_pair_corr"]))

    # Exact rank (1-indexed) where mean agreement falls within 0.02 of the all-shuffled null
    idx_within_rank = np.flatnonzero(ag_intact["mean_r2"] <= (null5_mean_r2 + 0.02))
    rank_within_0p02_rank_matched = int(idx_within_rank[0] + 1) if len(idx_within_rank) > 0 else None
    idx_within_max = np.flatnonzero(ag_intact["mean_r2"] <= (null5_max + 0.02))
    rank_within_0p02_null_max = int(idx_within_max[0] + 1) if len(idx_within_max) > 0 else None

    counts = {
        "n_clear_1teacher_shuf_rank_avg_mean_r2": int(np.sum(ag_intact["mean_r2"] > shuf1_avg_mean_r2)),
        "n_clear_1teacher_shuf_rank_all5_mean_r2": int(np.sum(ag_intact["mean_r2"] > shuf1_max_mean_r2)),
        "n_clear_1teacher_shuf_rank_avg_pair_corr": int(np.sum(ag_intact["mean_pair_corr"] > shuf1_avg_pair)),
        "n_clear_1teacher_shuf_rank_all5_pair_corr": int(np.sum(ag_intact["mean_pair_corr"] > shuf1_max_pair)),
        "n_all5_teachers_individually_gt_max_shuffled_teacher_r2": int(np.sum(ag_intact["min_teacher_r2"] > shuf1_global_own_max)),
        "n_clear_all5_shuffled_rank_matched_mean_r2": int(np.sum(ag_intact["mean_r2"] > null5_mean_r2)),
        "n_clear_all5_shuffled_null_max_mean_r2": int(np.sum(ag_intact["mean_r2"] > null5_max)),
        "rank_within_0p02_of_all5_shuffled_null_rank_matched": rank_within_0p02_rank_matched,
        "rank_within_0p02_of_all5_shuffled_null_max": rank_within_0p02_null_max,
    }

    q_ranks = (0, 31, 63, 127, 255, 383, 511, 767, 1023)
    summary_q = {
        "ranks_1indexed": [r + 1 for r in q_ranks],
        "intact_mean_r2": [round(float(ag_intact["mean_r2"][r]), 5) for r in q_ranks],
        "shuf1_avg_mean_r2": [round(float(shuf1_avg_mean_r2[r]), 5) for r in q_ranks],
        "null5_mean_r2": [round(float(null5_mean_r2[r]), 5) for r in q_ranks],
        "intact_pair_corr": [round(float(ag_intact["mean_pair_corr"][r]), 5) for r in q_ranks],
        "shuf1_avg_pair_corr": [round(float(shuf1_avg_pair[r]), 5) for r in q_ranks],
        "intact_min_teacher_r2": [round(float(ag_intact["min_teacher_r2"][r]), 5) for r in q_ranks],
        "shuf1_shuffled_teacher_own_r2_max_over_1024": round(shuf1_global_own_max, 5),
        "null5_all_shuffled_mean_r2_max_over_1024": round(null5_max, 5),
        "null5_all_shuffled_pair_corr_max_over_1024": round(null5_pair_max, 5),
    }

    print(
        f"[3A {ds_label:10s} d={dep:2d}% N={N:5d}] ({time.time()-t0:.1f}s) "
        f"r2[1/256/512/1024]={ag_intact['mean_r2'][0]:.3f}/{ag_intact['mean_r2'][255]:.3f}/{ag_intact['mean_r2'][511]:.3f}/{ag_intact['mean_r2'][1023]:.3f} | "
        f"null5_max={null5_max:.3f} | clear_1shuf={counts['n_clear_1teacher_shuf_rank_avg_mean_r2']}/1024 "
        f"clear_null5={counts['n_clear_all5_shuffled_null_max_mean_r2']}/1024 "
        f"within0.02_rank={rank_within_0p02_rank_matched} (max:{rank_within_0p02_null_max}) | "
        f"gemma_v={100*var_kept['gemma4_31b']:.1f}%",
        flush=True,
    )

    return {
        "n_train_pts": N,
        "k_dim": K_DIM,
        "var_kept_k1024": var_kept,
        "counts_clearing_shuffled_baselines": counts,
        "summary_quantiles": summary_q,
        "by_shuffled_teacher": by_shuf_t,
        "curves_1024": {
            "intact_mean_r2": [round(float(v), 4) for v in ag_intact["mean_r2"]],
            "shuf1_avg_mean_r2": [round(float(v), 4) for v in shuf1_avg_mean_r2],
            "null5_mean_r2": [round(float(v), 4) for v in null5_mean_r2],
            "intact_pair_corr": [round(float(v), 4) for v in ag_intact["mean_pair_corr"]],
            "shuf1_avg_pair_corr": [round(float(v), 4) for v in shuf1_avg_pair],
            "intact_min_teacher_r2": [round(float(v), 4) for v in ag_intact["min_teacher_r2"]],
        },
    }


def run_part_3a(tok):
    """Spec 3a: k = 1,024 GCCA agreement spectrum on All-4, World Myth, and Code at 30/50/70/85%."""
    t0 = time.time()
    q_enc = lambda s: tok.encode(s, add_special_tokens=False)

    def _keep_mask(rows, raw_dict, pfx):
        ks = []
        for i, r in enumerate(rows):
            ns = len(r["segs"])
            ok_m = all(bool(raw_dict[k][f"{pfx}_ok"][i]) and int(raw_dict[k][f"{pfx}_cnt"][i]) == ns for k in ALL_7)
            q_ids, q_pts = cl.boundary_token_indices(q_enc, r["segs"], allow_merge_tie=True)
            ks.append(ok_m and (4 <= len(q_ids) <= 512) and (len(q_pts) == ns))
        return np.array(ks, dtype=bool)

    raw_wm = {k: np.load(E264_DIR / "cache" / f"raw_world_myth_{k}.npz", allow_pickle=True) for k in ALL_7}
    wm_tr_rows = e264.stratify_balanced([json.loads(l) for l in open(E264_DIR / "data" / "world_myth_train.jsonl") if l.strip()], per_work=100)
    k_wm_tr = _keep_mask(wm_tr_rows, raw_wm, "tr")

    raw_tb = {k: np.load(E265_DIR / "cache" / f"raw_torah_bible_{k}.npz", allow_pickle=True) for k in ALL_7}
    en_tr_rows = [json.loads(l) for l in open(E265_DIR / "data" / "bible_en_train.jsonl") if l.strip()]
    he_tr_rows = [json.loads(l) for l in open(E265_DIR / "data" / "torah_he_train.jsonl") if l.strip()]
    k_en_tr = _keep_mask(en_tr_rows, raw_tb, "en_tr")
    k_he_tr = _keep_mask(he_tr_rows, raw_tb, "he_tr")

    raw_lg = {k: np.load(E266_DIR / "cache" / f"raw_logic_jung_{k}.npz", allow_pickle=True) for k in ALL_7}
    lg_tr_rows = [json.loads(l) for l in open(E266_DIR / "data" / "logic_train.jsonl") if l.strip()]
    k_lg_tr = _keep_mask(lg_tr_rows, raw_lg, "tr")

    raw_cd = {k: np.load(E267_DIR / "cache" / f"raw_code5f_{k}.npz", allow_pickle=True) for k in ALL_7}
    cd_tr_rows = [json.loads(l) for l in open(E261_DIR / "code_train_ast_dense.jsonl") if l.strip()]
    k_cd_tr = _keep_mask(cd_tr_rows, raw_cd, "tr")

    results = {"all4_train": {}, "world_myth_train": {}, "code_train": {}}

    for dep in DEPTHS_3A:
        wm_views = {tn: cl._slice_keep(raw_wm[tn][f"tr_pts_{dep}"], raw_wm[tn]["tr_cnt"], raw_wm[tn]["tr_ok"], k_wm_tr).astype(np.float32) for tn in TEACHERS_5}
        en_views = {tn: cl._slice_keep(raw_tb[tn][f"en_tr_pts_{dep}"], raw_tb[tn]["en_tr_cnt"], raw_tb[tn]["en_tr_ok"], k_en_tr).astype(np.float32) for tn in TEACHERS_5}
        he_views = {tn: cl._slice_keep(raw_tb[tn][f"he_tr_pts_{dep}"], raw_tb[tn]["he_tr_cnt"], raw_tb[tn]["he_tr_ok"], k_he_tr).astype(np.float32) for tn in TEACHERS_5}
        lg_views = {tn: cl._slice_keep(raw_lg[tn][f"tr_pts_{dep}"], raw_lg[tn]["tr_cnt"], raw_lg[tn]["tr_ok"], k_lg_tr).astype(np.float32) for tn in TEACHERS_5}
        all4_views = {tn: np.concatenate([wm_views[tn], en_views[tn], he_views[tn], lg_views[tn]], axis=0) for tn in TEACHERS_5}
        cd_views = {tn: cl._slice_keep(raw_cd[tn][f"tr_pts_{dep}"], raw_cd[tn]["tr_cnt"], raw_cd[tn]["tr_ok"], k_cd_tr).astype(np.float32) for tn in TEACHERS_5}

        results["all4_train"][f"depth_{dep}"] = _run_3a_agreement_block("all4", dep, all4_views)
        results["world_myth_train"][f"depth_{dep}"] = _run_3a_agreement_block("world_myth", dep, wm_views)
        results["code_train"][f"depth_{dep}"] = _run_3a_agreement_block("code", dep, cd_views)
        del wm_views, en_views, he_views, lg_views, all4_views, cd_views
        gc.collect()

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "description": (
            "PCA Spec 3a (CPU-only, description only, registered k = 256 unchanged, no new training arm): "
            "1,024-direction whitened GCCA teacher agreement spectrum across All-4 (N=32,107), World Myth (exp264), "
            "and Code (exp267) at 30/50/70/85% depth, beside one-teacher-shuffled and all-5-shuffled baselines."
        ),
        "registered_k": 256,
        "used_to_reselect_k": False,
        "k_dim": K_DIM,
        "teachers_5": list(TEACHERS_5),
        "depths": list(DEPTHS_3A),
        "by_dataset": results,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = JPL_V4 / "pca_k1024_agreement_spectrum_report.json"
    txt = json.dumps(report, indent=2)
    if len(txt.encode("utf-8")) > 1_800_000:
        txt = json.dumps(report, separators=(",", ":"))
    out_p.write_text(txt)
    print(f"[SPEC 3A DONE] in {time.time() - t0:.1f}s -> {out_p} ({out_p.stat().st_size / 1e6:.2f} MB)", flush=True)


def _eval_ladder_k1024_depths(ds_label: str, raw_dir: Path, pfx: str, tr_rows_path: Path, ev_rows_path: Path,
                              d_pack, depths: tuple, fixed_ref_teacher: str, tok, stratify_fn=None):
    """Exact same 2-fold group-aware split (`seed = 2588`) and 10k paired group-bootstrap CIs at k = 1024."""
    q_enc = lambda s: tok.encode(s, add_special_tokens=False)
    raw = {k: np.load(raw_dir / f"{pfx}_{k}.npz", allow_pickle=True) for k in ALL_7}
    tr_rows = [json.loads(l) for l in open(tr_rows_path) if l.strip()]
    if stratify_fn is not None:
        tr_rows = stratify_fn(tr_rows)
    ev_rows = [json.loads(l) for l in open(ev_rows_path) if l.strip()]

    def keep_mask(rows, split_pfx):
        ks = []
        for i, r in enumerate(rows):
            ns = len(r["segs"])
            ok_m = all(bool(raw[k][f"{split_pfx}_ok"][i]) and int(raw[k][f"{split_pfx}_cnt"][i]) == ns for k in ALL_7)
            q_ids, q_pts = cl.boundary_token_indices(q_enc, r["segs"], allow_merge_tie=True)
            ks.append(ok_m and (4 <= len(q_ids) <= 512) and (len(q_pts) == ns))
        return np.array(ks, dtype=bool)

    tr_k = keep_mask(tr_rows, "tr")
    ev_k = keep_mask(ev_rows, "ev")
    grps = d_pack["ev_pt_groups"].tolist()
    folds, uniq_g, g_ids = ul.make_2fold_groups(grps)
    n_groups = len(uniq_g)

    ds_out = {
        "fixed_preselected_teacher": fixed_ref_teacher,
        "k_dim": K_DIM,
        "n_train_passages": int(tr_k.sum()),
        "n_eval_groups": int(n_groups),
        "n_eval_pts": int(len(grps)),
        "fold_split_seed": 2588,
        "by_depth": {},
    }

    for dep in depths:
        t_d = time.time()
        Ztr, Zev, var_k = {}, {}, {}
        for mk in ALL_7:
            Xtr = cl._slice_keep(raw[mk][f"tr_pts_{dep}"], raw[mk]["tr_cnt"], raw[mk]["tr_ok"], tr_k)
            Xev = cl._slice_keep(raw[mk][f"ev_pts_{dep}"], raw[mk]["ev_cnt"], raw[mk]["ev_ok"], ev_k)
            assert Xev.shape[0] == len(grps), f"{ds_label} d={dep} {mk} eval len mismatch"
            zt, ze, vk = _pca_top_k_train_only(Xtr, Xev=Xev, k=K_DIM)
            Ztr[mk], Zev[mk], var_k[mk] = zt, ze, round(vk, 6)

        _, gpa5_ev = cl.gpa_consensus([Ztr[t] for t in TEACHERS_5], [Zev[t] for t in TEACHERS_5], n_iters=10)
        cands = {t: Zev[t] for t in TEACHERS_5}
        cands["GPA_5Fam"] = gpa5_ev

        res_map = {"procrustes": {}, "ridge": {}}
        for cname, Xmat in cands.items():
            grams = {}
            for tf in (0, 1):
                tr_m, te_m = folds != tf, folds == tf
                mx = Xmat[tr_m].mean(axis=0, keepdims=True)
                Xc_tr, Xc_te = Xmat[tr_m] - mx, Xmat[te_m] - mx
                grams[tf] = (Xc_tr @ Xc_tr.T, Xc_te @ Xc_tr.T)

            res_map["procrustes"][cname] = {}
            res_map["ridge"][cname] = {}
            for bk in BLINDS:
                Y_ev = Zev[bk]
                res_map["procrustes"][cname][bk] = ul.score_oof_procrustes(Xmat, Y_ev, folds, g_ids, n_groups, per_axis_scale=False)
                res_map["ridge"][cname][bk] = ul.score_oof_ridge_gram(grams, Y_ev, folds, grps, g_ids, n_groups)

        dep_summary = {"var_kept_k1024": var_k, "by_map": {}}
        for mkey in ("ridge", "procrustes"):
            single_means = {
                t: float(np.mean([res_map[mkey][t][bk]["r2_frob"] for bk in BLINDS]))
                for t in TEACHERS_5
            }
            best_t_pooled = max(TEACHERS_5, key=lambda t: single_means[t])
            gpa_mean = float(np.mean([res_map[mkey]["GPA_5Fam"][bk]["r2_frob"] for bk in BLINDS]))
            diff_best = ul.paired_group_boot_diff(res_map[mkey]["GPA_5Fam"], res_map[mkey][best_t_pooled], n_boot=10000, seed=2026 + dep * 10 + K_DIM)
            diff_fixed = ul.paired_group_boot_diff(res_map[mkey]["GPA_5Fam"], res_map[mkey][fixed_ref_teacher], n_boot=10000, seed=3026 + dep * 10 + K_DIM)
            by_blind = {}
            for bk in BLINDS:
                bt_bk = max(TEACHERS_5, key=lambda t: res_map[mkey][t][bk]["r2_frob"])
                by_blind[bk] = {
                    "gpa5_r2_frob": res_map[mkey]["GPA_5Fam"][bk]["r2_frob"],
                    "best_single_teacher": bt_bk,
                    "best_single_r2_frob": res_map[mkey][bt_bk][bk]["r2_frob"],
                    "gpa5_minus_best_single": ul.paired_group_boot_diff({bk: res_map[mkey]["GPA_5Fam"][bk]}, {bk: res_map[mkey][bt_bk][bk]}, n_boot=10000, seed=4026 + dep * 10 + K_DIM),
                    "gpa5_minus_fixed_ref": ul.paired_group_boot_diff({bk: res_map[mkey]["GPA_5Fam"][bk]}, {bk: res_map[mkey][fixed_ref_teacher][bk]}, n_boot=10000, seed=5026 + dep * 10 + K_DIM),
                    "chosen_alphas_gpa5": res_map[mkey]["GPA_5Fam"][bk].get("chosen_alphas"),
                    "chosen_alphas_best_single": res_map[mkey][bt_bk][bk].get("chosen_alphas"),
                }
            dep_summary["by_map"][mkey] = {
                "gpa5_mean_r2_frob": round(gpa_mean, 5),
                "single_teacher_mean_r2_frob": {t: round(v, 5) for t, v in single_means.items()},
                "best_single_teacher_pooled": best_t_pooled,
                "gpa5_minus_best_single_pooled": diff_best,
                "gpa5_minus_fixed_ref_pooled": diff_fixed,
                "ci_includes_zero": bool(not diff_best["r2_excludes_zero"]),
                "by_blind_target": by_blind,
            }
        r_r = dep_summary["by_map"]["ridge"]["gpa5_minus_best_single_pooled"]
        p_r = dep_summary["by_map"]["procrustes"]["gpa5_minus_best_single_pooled"]
        alphas_seen = sorted({
            a for bk in BLINDS
            for a in (dep_summary["by_map"]["ridge"]["by_blind_target"][bk]["chosen_alphas_gpa5"] or [])
            + (dep_summary["by_map"]["ridge"]["by_blind_target"][bk]["chosen_alphas_best_single"] or [])
        })
        print(
            f"[3B {ds_label:11s} d={dep:2d}% k=1024] ({time.time()-t_d:.1f}s) "
            f"RIDGE GPA-best({dep_summary['by_map']['ridge']['best_single_teacher_pooled'][:7]}): "
            f"{r_r['delta_r2_frob']:+.5f} {r_r['r2_boot_ci95']} ci_incl_0={not r_r['r2_excludes_zero']} | "
            f"PROC: {p_r['delta_r2_frob']:+.5f} {p_r['r2_boot_ci95']} | alphas={alphas_seen} | gemma_v={100*var_k['gemma4_31b']:.1f}%",
            flush=True,
        )
        ds_out["by_depth"][f"depth_{dep}"] = dep_summary
    return ds_out


def run_part_3b(tok):
    """Spec 3b: k = 1,024 ladder extension on Code (50/70/85/90%) and World Myth (70%)."""
    t0 = time.time()
    d264 = dict(np.load(E264_DIR / "targets_world_myth_5fam_gcca_gpa.npz", allow_pickle=True))
    d267 = dict(np.load(E267_DIR / "targets_code_5fam_6depth_gcca_gpa.npz", allow_pickle=True))

    res_code = _eval_ladder_k1024_depths(
        "exp267_code", E267_DIR / "cache", "raw_code5f",
        E261_DIR / "code_train_ast_dense.jsonl", E261_DIR / "code_eval_ast_dense.jsonl",
        d267, (50, 70, 85, 90), "llama31_8b", tok, stratify_fn=None,
    )
    res_myth = _eval_ladder_k1024_depths(
        "exp264_myth", E264_DIR / "cache", "raw_world_myth",
        E264_DIR / "data" / "world_myth_train.jsonl", E264_DIR / "data" / "world_myth_eval.jsonl",
        d264, (70,), "mistral7b", tok, stratify_fn=lambda rs: e264.stratify_balanced(rs, per_work=100),
    )

    pre_stated_ans = {}
    for dep in (70, 85, 90):
        rd = res_code["by_depth"][f"depth_{dep}"]["by_map"]["ridge"]
        pd = res_code["by_depth"][f"depth_{dep}"]["by_map"]["procrustes"]
        pre_stated_ans[f"code_depth_{dep}"] = {
            "ridge_delta": rd["gpa5_minus_best_single_pooled"]["delta_r2_frob"],
            "ridge_ci95": rd["gpa5_minus_best_single_pooled"]["r2_boot_ci95"],
            "ridge_ci_includes_zero": rd["ci_includes_zero"],
            "procrustes_delta": pd["gpa5_minus_best_single_pooled"]["delta_r2_frob"],
            "procrustes_ci95": pd["gpa5_minus_best_single_pooled"]["r2_boot_ci95"],
            "procrustes_ci_includes_zero": pd["ci_includes_zero"],
        }

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "description": (
            "PCA Spec 3b (CPU-only, description only, registered k = 256 unchanged, no larger k after this, "
            "no new training arm): k = 1,024 ladder extension for Code (50/70/85/90%) and World Myth (70%), "
            "equal-weight GPA_5Fam minus best single teacher under Ridge and rotation-only Procrustes, "
            "identical seed=2588 2-fold group-aware split and 10k paired group-bootstrap CIs."
        ),
        "registered_k": 256,
        "used_to_reselect_k": False,
        "no_larger_k_after_this": True,
        "pre_stated_question": "Does the code deficit at 70/85/90% have a 95% CI that includes 0 at k = 1024?",
        "pre_stated_answer_summary": pre_stated_ans,
        "code_5fam_k1024": res_code,
        "world_myth_5fam_k1024": res_myth,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = JPL_V4 / "pca_k1024_ladder_extension_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"[SPEC 3B DONE] in {time.time() - t0:.1f}s -> {out_p} ({out_p.stat().st_size / 1e6:.2f} MB)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("all", "3a", "3b"), default="all")
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    if args.phase in ("all", "3a"):
        run_part_3a(tok)
    if args.phase in ("all", "3b"):
        run_part_3b(tok)


if __name__ == "__main__":
    main()
