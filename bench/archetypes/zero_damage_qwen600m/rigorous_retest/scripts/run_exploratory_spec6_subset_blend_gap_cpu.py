"""Exploratory Spec 6 — Subset-Blend Check of the Top-Two Gap Rule + Structured Blends (CPU, Cached States).

STATUS: EXPLORATORY_UNREGISTERED (Referee Note on da730e0 Item 4 + Part B2 code punct/alnum split +
Referee Note Part A1-A3 structured blends; dated pre-run amendments committed BEFORE Spec 6 runs).
No GPU runs; CPU-only on cached states.

Protocol (bit-for-bit same k=256 PCA, 10-iter GPA, seed-2588 2-fold group-aware split, and Ridge grid
as `ladder_fairness_and_loto_report.json`):
  - Corpora: World Myth (`exp264`) and Code (`exp267`, overall + Part B2 punctuation/alphanumeric split)
    at all 6 ladder depths (`15, 30, 50, 70, 85, 90%`).
  - PART 1 — Exhaustive subset scatter (`2, 3, or 4` teachers = `25` subsets/depth, `150` cells/corpus):
      Equal-weight 10-iter GPA blend (`blend_r2`) fit strictly on training passages vs. best & second-best
      single teacher IN THE SUBSET, reported per held-out family (`phi4_mini`, `olmo3_7b`) & mean, with
      within-corpus Spearman rho (**STRICTLY NO p-values**).
  - PART 2 — Named structured blends (Part A2, fitted STRICTLY on training passages / training folds only;
    reported at EVERY depth on BOTH corpora, each vs. best single teacher AND vs. equal-weight GPA_5Fam,
    with 10,000-draw paired group-bootstrap 95% CIs):
      1. `family_only_2`: `{llama31_8b, mistral7b}` (equal-weight GPA).
      2. `family_only_3`: `{llama31_8b, mistral7b, qwen38_27b}` (equal-weight GPA).
      3. `two_stage_by_size`: GPA of `{llama31_8b, mistral7b}` and GPA of `{gemma4_31b, qwen38_27b,
         inkling2_mini}` fitted separately on train; orthogonal Procrustes + one global scale between the
         two group consensuses fitted on train; equal-weight average of the two.
         Implied per-teacher weights: `llama31_8b: 1/4, mistral7b: 1/4, gemma4_31b: 1/6, qwen38_27b: 1/6,
         inkling2_mini: 1/6`.
      4. `two_stage_by_cluster`: same procedure with `{llama31_8b, mistral7b, qwen38_27b}` and
         `{gemma4_31b, inkling2_mini}`.
         Implied per-teacher weights: `llama31_8b: 1/6, mistral7b: 1/6, qwen38_27b: 1/6, gemma4_31b: 1/4,
         inkling2_mini: 1/4`.
      5. `agreement_weighted`: weights proportional to each teacher's symmetric mean `R2_frob` with the
         other four teachers computed strictly via 2-fold group-aware CV on TRAINING passages only
         (zero eval passages, zero blind targets); weighted 10-iter GPA.
  - Pre-stated questions:
      * Original: On world myth, do wide-gap subsets put the equal-weight GPA blend behind the best single
        teacher, as on deep code?
      * Part B2: On code, is the deep-code deficit of GPA_5Fam and llama31_8b's lead concentrated at
        alphanumeric positions?
      * Part A3: Does any structured blend beat the best single teacher on code at 70-90% depth for the
        text-only held-out pair? (Pre-stated expectation for the record: family-only or agreement-weighted,
        not two-stage by size.)
"""
import gc
from itertools import combinations
import json
import os
from pathlib import Path
import sys
import time
import zlib

import numpy as np
from scipy.stats import spearmanr
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
REPO_ROOT = SCRIPT_DIR.parents[4]
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(REPO_ROOT.parent)))

E258_DIR = SYS_ROOT / "exp258_code_lattice"
E261_DIR = SYS_ROOT / "exp261_whole_model"
E264_DIR = SYS_ROOT / "exp264_world_myth_jung"
E267_DIR = SYS_ROOT / "exp267_code_5fam_6depth"
for p in (str(SCRIPT_DIR), str(E258_DIR), str(E264_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import extract_and_align_code_lattice as cl  # noqa: E402
import extract_world_myth_5fam_mlx as e264  # noqa: E402
import run_unified_ridge_procrustes_ladder_cpu as ul  # noqa: E402

TEACHERS_5 = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b")
BLINDS = ("phi4_mini", "olmo3_7b")
ALL_7 = TEACHERS_5 + BLINDS
DEPTHS = (15, 30, 50, 70, 85, 90)
ALPHAS = list(ul.ALPHAS)


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _spearman_rho_only(xs: list, ys: list) -> float:
    """Return Spearman rank correlation ONLY (no p-values — cells share teachers, passages, and depths)."""
    if len(xs) < 2:
        return 0.0
    r = spearmanr(xs, ys).statistic
    return round(float(r), 5) if np.isfinite(r) else 0.0


def _weighted_gpa_consensus(Y_tr_list: list, Y_ev_list: list, weights: list, n_iters: int = 10):
    """Exact weighted generalization of `cl.gpa_consensus` (reduces bit-for-bit to `cl.gpa_consensus` when uniform)."""
    K = len(Y_tr_list)
    w = np.asarray(weights, dtype=np.float64)
    w = w / max(1e-12, float(w.sum()))
    C = Y_tr_list[0].astype(np.float64).copy()
    for _ in range(n_iters):
        aligned = []
        for k in range(K):
            params = cl.fit_procrustes_map(Y_tr_list[k], C)
            aligned.append(cl.apply_procrustes_map(Y_tr_list[k], params))
        C = sum(w[k] * aligned[k] for k in range(K))
        C = C - C.mean(axis=0, keepdims=True)
        C = C / max(1e-12, float(np.sqrt(np.mean(C ** 2))))
    tr_aligned, ev_aligned = [], []
    for k in range(K):
        params = cl.fit_procrustes_map(Y_tr_list[k], C)
        tr_aligned.append(cl.apply_procrustes_map(Y_tr_list[k], params))
        ev_aligned.append(cl.apply_procrustes_map(Y_ev_list[k], params))
    tr_raw = sum(w[k] * tr_aligned[k] for k in range(K))
    ev_raw = sum(w[k] * ev_aligned[k] for k in range(K))
    tr_mu = tr_raw.mean(axis=0, keepdims=True)
    tr_rms = max(1e-12, float(np.sqrt(np.mean((tr_raw - tr_mu) ** 2))))
    return (tr_raw - tr_mu) / tr_rms, (ev_raw - tr_mu) / tr_rms


def _two_stage_gpa_blend(Z_tr: dict, Z_ev: dict, grp1: tuple, grp2: tuple, n_iters: int = 10):
    """Fit separate 10-iter GPA consensuses on `grp1` and `grp2` strictly on train, align `grp2 -> grp1`
    via orthogonal Procrustes + one global scale strictly on train, and take equal-weight average of the two."""
    g1_tr, g1_ev = cl.gpa_consensus([Z_tr[k] for k in grp1], [Z_ev[k] for k in grp1], n_iters=n_iters)
    g2_tr, g2_ev = cl.gpa_consensus([Z_tr[k] for k in grp2], [Z_ev[k] for k in grp2], n_iters=n_iters)
    params = cl.fit_procrustes_map(g2_tr, g1_tr)
    g2_tr_al = cl.apply_procrustes_map(g2_tr, params)
    g2_ev_al = cl.apply_procrustes_map(g2_ev, params)
    tr_raw = 0.5 * (g1_tr + g2_tr_al)
    ev_raw = 0.5 * (g1_ev + g2_ev_al)
    tr_mu = tr_raw.mean(axis=0, keepdims=True)
    tr_rms = max(1e-12, float(np.sqrt(np.mean((tr_raw - tr_mu) ** 2))))
    return (tr_raw - tr_mu) / tr_rms, (ev_raw - tr_mu) / tr_rms


def _primal_ridge_oof_preds(X: np.ndarray, Y: np.ndarray, folds: np.ndarray, grps: list):
    """Exact 2-fold group-aware OOF primal Ridge + 3-fold inner group CV (mathematically identical to
    `s21.dual_gram_centered` + `select_alpha_inner_cv` to 1e-12 for k=256, ~30x faster)."""
    X64 = np.asarray(X, dtype=np.float64)
    Y64 = np.asarray(Y, dtype=np.float64)
    _, D = X64.shape
    I_d = np.eye(D, dtype=np.float64)
    pred_all = np.zeros_like(Y64)
    for tf in (0, 1):
        tr, te = folds != tf, folds == tf
        tr_idx = np.flatnonzero(tr)
        uniq_tr_g = sorted({grps[i] for i in tr_idx})
        g_in_f = {g: (ii % 3) for ii, g in enumerate(uniq_tr_g)}
        in_f = np.array([g_in_f[grps[i]] for i in tr_idx], dtype=np.int32)
        sse_by_a = np.zeros(len(ALPHAS), dtype=np.float64)
        for kf in (0, 1, 2):
            i1 = tr_idx[in_f != kf]
            i2 = tr_idx[in_f == kf]
            if len(i1) == 0 or len(i2) == 0:
                continue
            mx1, my1 = X64[i1].mean(0, keepdims=True), Y64[i1].mean(0, keepdims=True)
            Xc1, Yc1 = X64[i1] - mx1, Y64[i1] - my1
            XtX1, XtY1 = Xc1.T @ Xc1, Xc1.T @ Yc1
            Xv1, Yv1 = X64[i2] - mx1, Y64[i2]
            for ai, a in enumerate(ALPHAS):
                W1 = np.linalg.solve(XtX1 + a * I_d, XtY1)
                sse_by_a[ai] += float(np.sum((Yv1 - (my1 + Xv1 @ W1)) ** 2))
        best_a = ALPHAS[int(np.argmin(sse_by_a))]
        mx, my = X64[tr].mean(0, keepdims=True), Y64[tr].mean(0, keepdims=True)
        Xc, Yc = X64[tr] - mx, Y64[tr] - my
        W = np.linalg.solve(Xc.T @ Xc + best_a * I_d, Xc.T @ Yc)
        pred_all[te] = my + (X64[te] - mx) @ W
    return pred_all


def _score_source_all_slices(Z_ev: np.ndarray, Ys: dict, folds: np.ndarray, grps: list, g_ids: np.ndarray, n_groups: int, slices_masks: dict):
    """Fit 2-fold OOF Ridge ONCE per blind target and return exact per-group `(r2_frob, g_sse, g_sst)` for every slice."""
    out = {sl: {} for sl in slices_masks}
    for bk in BLINDS:
        Y = Ys[bk]
        pred = _primal_ridge_oof_preds(Z_ev, Y, folds, grps)
        for sl, m in slices_masks.items():
            Ym, Pm = Y[m], pred[m]
            mu_m = Ym.mean(axis=0, keepdims=True)
            sse_pt = np.sum((Ym - Pm) ** 2, axis=1)
            sst_pt = np.sum((Ym - mu_m) ** 2, axis=1)
            r2 = 1.0 - float(sse_pt.sum()) / max(1e-12, float(sst_pt.sum()))
            gm = g_ids[m]
            out[sl][bk] = {
                "r2_frob": round(r2, 5),
                "g_sse": np.bincount(gm, weights=sse_pt, minlength=n_groups),
                "g_sst": np.bincount(gm, weights=sst_pt, minlength=n_groups),
            }
    return out


def _paired_group_boot_r2(res_a_by_bk: dict, res_b_by_bk: dict, seed: int, n_boot: int = 10000):
    """Exact 10k paired group-bootstrap 95% CI for `R2_frob(A) - R2_frob(B)`, averaged & per blind target."""
    bks = list(BLINDS)
    G = len(res_a_by_bk[bks[0]]["g_sst"])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, size=(n_boot, G))
    dr2_mean = np.zeros(n_boot, dtype=np.float64)
    obs_l = []
    by_target = {}
    for bk in bks:
        A, B = res_a_by_bk[bk], res_b_by_bk[bk]
        sst = A["g_sst"]
        obs = (1.0 - A["g_sse"].sum() / max(1e-12, sst.sum())) - (1.0 - B["g_sse"].sum() / max(1e-12, sst.sum()))
        obs_l.append(obs)
        dr2_b = (B["g_sse"][idx].sum(axis=1) - A["g_sse"][idx].sum(axis=1)) / np.maximum(1e-12, sst[idx].sum(axis=1))
        dr2_mean += dr2_b
        lo_t, hi_t = np.percentile(dr2_b, [2.5, 97.5])
        by_target[bk] = {
            "delta_r2_frob": round(float(obs), 5),
            "r2_boot_ci95": [round(float(lo_t), 5), round(float(hi_t), 5)],
            "r2_excludes_zero": bool(lo_t > 0.0 or hi_t < 0.0),
        }
    dr2_mean /= float(len(bks))
    lo, hi = np.percentile(dr2_mean, [2.5, 97.5])
    return {
        "bootstrap_seed": int(seed),
        "n_boot": int(n_boot),
        "n_groups": int(G),
        "delta_r2_frob": round(float(np.mean(obs_l)), 5),
        "r2_boot_ci95": [round(float(lo), 5), round(float(hi), 5)],
        "r2_excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "by_target": by_target,
    }


def _train_only_agreement_weights(Z_tr: dict, tr_folds: np.ndarray, tr_grps: list):
    """Compute each teacher's symmetric mean Ridge R2_frob with the other four teachers STRICTLY on training
    passages (2-fold group-aware CV inside `Z_tr`; zero eval data, zero blind targets)."""
    mat = {s: {} for s in TEACHERS_5}
    for s in TEACHERS_5:
        for t in TEACHERS_5:
            if s == t:
                mat[s][t] = 1.0
                continue
            pred = _primal_ridge_oof_preds(Z_tr[s], Z_tr[t], tr_folds, tr_grps)
            Y = Z_tr[t]
            mu = Y.mean(axis=0, keepdims=True)
            r2 = 1.0 - float(np.sum((Y - pred) ** 2)) / max(1e-12, float(np.sum((Y - mu) ** 2)))
            mat[s][t] = round(r2, 5)
    mean_with_others = {}
    out_mean = {}
    in_mean = {}
    for k in TEACHERS_5:
        others = [j for j in TEACHERS_5 if j != k]
        om = float(np.mean([mat[k][j] for j in others]))
        im = float(np.mean([mat[j][k] for j in others]))
        out_mean[k] = round(om, 5)
        in_mean[k] = round(im, 5)
        mean_with_others[k] = round(0.5 * (om + im), 5)
    raw_w = [max(0.0, mean_with_others[k]) for k in TEACHERS_5]
    tot = sum(raw_w)
    norm_w = {k: round((v / tot) if tot > 1e-12 else 0.2, 5) for k, v in zip(TEACHERS_5, raw_w)}
    return {
        "train_5x5_teacher_r2_frob": mat,
        "train_mean_r2_outgoing": out_mean,
        "train_mean_r2_incoming": in_mean,
        "train_mean_r2_with_other_four_symmetric": mean_with_others,
        "normalized_weights": norm_w,
        "weights_vector": [v / tot if tot > 1e-12 else 0.2 for v in raw_w],
    }


def _summarize_scatter(scatter_rows: list) -> dict:
    summary = {}
    for tk in ("mean", "phi4_mini", "olmo3_7b"):
        gaps = [r["by_target"][tk]["top_two_gap"] for r in scatter_rows]
        margins = [r["by_target"][tk]["blend_minus_best_single"] for r in scatter_rows]
        n_beh = sum(1 for m in margins if m < 0.0)
        by_sz = {}
        for sz in (2, 3, 4):
            sub = [r for r in scatter_rows if r["subset_size"] == sz]
            gs = [r["by_target"][tk]["top_two_gap"] for r in sub]
            ms = [r["by_target"][tk]["blend_minus_best_single"] for r in sub]
            by_sz[f"size_{sz}"] = {
                "n_cells": len(sub),
                "spearman_rho_no_p": _spearman_rho_only(gs, ms),
                "n_blend_behind_best_single": sum(1 for m in ms if m < 0.0),
                "max_top_two_gap": round(max(gs), 5),
                "min_blend_minus_best": round(min(ms), 5),
                "max_blend_minus_best": round(max(ms), 5),
            }
        bins = {}
        for lbl, lo_g, hi_g in (
            ("gap_lt_0p02", 0.0, 0.02),
            ("gap_0p02_to_0p05", 0.02, 0.05),
            ("gap_0p05_to_0p10", 0.05, 0.10),
            ("gap_ge_0p10", 0.10, 10.0),
        ):
            sub_m = [m for g, m in zip(gaps, margins) if lo_g <= g < hi_g]
            bins[lbl] = {
                "n_cells": len(sub_m),
                "n_blend_behind": sum(1 for m in sub_m if m < 0.0),
                "mean_margin": round(float(np.mean(sub_m)), 5) if sub_m else None,
                "min_margin": round(float(min(sub_m)), 5) if sub_m else None,
                "max_margin": round(float(max(sub_m)), 5) if sub_m else None,
            }
        widest = sorted(scatter_rows, key=lambda r: r["by_target"][tk]["top_two_gap"], reverse=True)[:10]
        summary[tk] = {
            "n_subset_cells_size_2_to_4": len(scatter_rows),
            "within_corpus_spearman_rho_no_p": _spearman_rho_only(gaps, margins),
            "n_blend_behind_best_single": n_beh,
            "gap_range": [round(min(gaps), 5), round(max(gaps), 5)],
            "margin_range": [round(min(margins), 5), round(max(margins), 5)],
            "by_subset_size": by_sz,
            "by_gap_bin": bins,
            "top10_widest_gap_subsets": [
                {"depth_pct": r["depth_pct"], "subset_size": r["subset_size"], "teachers": r["teachers"], **r["by_target"][tk]}
                for r in widest
            ],
        }
    return summary


def run_corpus(
    ds_name: str,
    raw_dir: Path,
    raw_pfx: str,
    tr_rows_path: Path,
    ev_rows_path: Path,
    d_pack_path: Path,
    tok,
    stratify_fn=None,
    split_code_pos_classes: bool = False,
):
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

    def keep_mask_and_meta(rows, split_pfx):
        ks, is_al, pt_grps = [], [], []
        for i, r in enumerate(rows):
            ns = len(r["segs"])
            ok_m = all(bool(raw_files[k][f"{split_pfx}_ok"][i]) and int(raw_files[k][f"{split_pfx}_cnt"][i]) == ns for k in ALL_7)
            q_ids, q_pts = cl.boundary_token_indices(q_enc, r["segs"], allow_merge_tie=True)
            ok = ok_m and (4 <= len(q_ids) <= 512) and (len(q_pts) == ns)
            ks.append(ok)
            if ok:
                gid = str(r.get("group_id", r.get("id", f"{split_pfx}_{i}")))
                pt_grps.extend([gid] * ns)
                if split_pfx == "ev" and split_code_pos_classes:
                    for pt in q_pts:
                        is_al.append(any(ch.isalnum() for ch in tok.decode([int(q_ids[pt])], clean_up_tokenization_spaces=False)))
        return np.array(ks, dtype=bool), np.array(is_al, dtype=bool), pt_grps

    tr_k, _, tr_grps = keep_mask_and_meta(tr_rows, "tr")
    ev_k, ev_is_al, _ = keep_mask_and_meta(ev_rows, "ev")
    tr_folds, _, _ = ul.make_2fold_groups(tr_grps)

    slices_masks = {"all": np.ones(len(grps), dtype=bool)}
    pos_counts = None
    if split_code_pos_classes:
        slices_masks["punctuation"] = ~ev_is_al
        slices_masks["alphanumeric"] = ev_is_al
        pos_counts = {"punctuation": int((~ev_is_al).sum()), "alphanumeric": int(ev_is_al.sum())}
    slices = tuple(slices_masks.keys())
    print(f"[SPEC6:{ds_name}] Aligned: tr={int(tr_k.sum())}/{len(tr_k)} ({len(tr_grps)} pts) ev={int(ev_k.sum())}/{len(ev_k)} ({len(grps)} pts) pos={pos_counts}", flush=True)

    subsets_2_4 = [comb for sz in (2, 3, 4) for comb in combinations(TEACHERS_5, sz)]
    scatter_by_slice = {sl: [] for sl in slices}
    full5_by_slice = {sl: [] for sl in slices}
    structured_by_slice = {sl: {} for sl in slices}

    for dep in DEPTHS:
        td = time.time()
        Ys = {bk: d_pack[f"{bk}_{dep}_ev"].astype(np.float64) for bk in BLINDS}

        Z_tr, Z_ev = {}, {}
        for k in TEACHERS_5:
            Xtr_k = cl._slice_keep(raw_files[k][f"tr_pts_{dep}"], raw_files[k]["tr_cnt"], raw_files[k]["tr_ok"], tr_k)
            Xev_k = cl._slice_keep(raw_files[k][f"ev_pts_{dep}"], raw_files[k]["ev_cnt"], raw_files[k]["ev_ok"], ev_k)
            ztr, zev, _ = cl.pca_project(Xtr_k, Xev_k, d_out=256)
            Z_tr[k] = ztr.astype(np.float64)
            Z_ev[k] = zev.astype(np.float64)
            del Xtr_k, Xev_k

        # Single teachers scored with per-group g_sse/g_sst on every slice
        single_scored = {k: _score_source_all_slices(Z_ev[k], Ys, folds, grps, g_ids, n_groups, slices_masks) for k in TEACHERS_5}
        single_r2 = {sl: {} for sl in slices}
        for sl in slices:
            for k in TEACHERS_5:
                p_r2 = single_scored[k][sl]["phi4_mini"]["r2_frob"]
                o_r2 = single_scored[k][sl]["olmo3_7b"]["r2_frob"]
                single_r2[sl][k] = {"phi4_mini": p_r2, "olmo3_7b": o_r2, "mean": round(0.5 * (p_r2 + o_r2), 5)}

        # Subset scatter (2..4) + full-5 reference
        def _eval_subset(comb):
            _, g_ev = cl.gpa_consensus([Z_tr[k] for k in comb], [Z_ev[k] for k in comb], n_iters=10)
            sc = _score_source_all_slices(g_ev, Ys, folds, grps, g_ids, n_groups, slices_masks)
            out_sl = {}
            for sl in slices:
                b_r2 = {
                    "phi4_mini": sc[sl]["phi4_mini"]["r2_frob"],
                    "olmo3_7b": sc[sl]["olmo3_7b"]["r2_frob"],
                    "mean": round(0.5 * (sc[sl]["phi4_mini"]["r2_frob"] + sc[sl]["olmo3_7b"]["r2_frob"]), 5),
                }
                row = {"depth_pct": dep, "subset_size": len(comb), "teachers": list(comb), "by_target": {}}
                for tk in ("phi4_mini", "olmo3_7b", "mean"):
                    ranked = sorted([(single_r2[sl][k][tk], k) for k in comb], reverse=True)
                    best_v, best_k = ranked[0]
                    sec_v, sec_k = ranked[1]
                    gap = round(best_v - sec_v, 5)
                    margin = round(b_r2[tk] - best_v, 5)
                    row["by_target"][tk] = {
                        "blend_r2": b_r2[tk], "best_single": best_k, "best_single_r2": best_v,
                        "second_single": sec_k, "second_single_r2": sec_v,
                        "top_two_gap": gap, "blend_minus_best_single": margin,
                        "blend_behind_best_single": bool(margin < 0.0),
                    }
                out_sl[sl] = row
            return out_sl, sc

        for comb in subsets_2_4:
            res_sl, _ = _eval_subset(comb)
            for sl in slices:
                scatter_by_slice[sl].append(res_sl[sl])
        f5_sl, gpa5_scored = _eval_subset(TEACHERS_5)
        for sl in slices:
            full5_by_slice[sl].append(f5_sl[sl])

        # PART A2 — Named structured blends (ALL maps, weights & group consensuses fitted STRICTLY on train split!)
        _, fam2_ev = cl.gpa_consensus(
            [Z_tr["llama31_8b"], Z_tr["mistral7b"]],
            [Z_ev["llama31_8b"], Z_ev["mistral7b"]],
            n_iters=10,
        )
        _, fam3_ev = cl.gpa_consensus(
            [Z_tr["llama31_8b"], Z_tr["mistral7b"], Z_tr["qwen38_27b"]],
            [Z_ev["llama31_8b"], Z_ev["mistral7b"], Z_ev["qwen38_27b"]],
            n_iters=10,
        )
        _, ts_size_ev = _two_stage_gpa_blend(
            Z_tr, Z_ev,
            ("llama31_8b", "mistral7b"),
            ("gemma4_31b", "qwen38_27b", "inkling2_mini"),
            n_iters=10,
        )
        _, ts_clust_ev = _two_stage_gpa_blend(
            Z_tr, Z_ev,
            ("llama31_8b", "mistral7b", "qwen38_27b"),
            ("gemma4_31b", "inkling2_mini"),
            n_iters=10,
        )
        aw_meta = _train_only_agreement_weights(Z_tr, tr_folds, tr_grps)
        _, aw_ev = _weighted_gpa_consensus(
            [Z_tr[k] for k in TEACHERS_5],
            [Z_ev[k] for k in TEACHERS_5],
            aw_meta["weights_vector"],
            n_iters=10,
        )

        named_defs = [
            (
                "family_only_2_llama_mistral",
                fam2_ev,
                {"llama31_8b": 0.5, "mistral7b": 0.5, "gemma4_31b": 0.0, "qwen38_27b": 0.0, "inkling2_mini": 0.0},
                "Equal-weight GPA of {llama31_8b, mistral7b}.",
            ),
            (
                "family_only_3_llama_mistral_qwen38",
                fam3_ev,
                {"llama31_8b": 1 / 3, "mistral7b": 1 / 3, "qwen38_27b": 1 / 3, "gemma4_31b": 0.0, "inkling2_mini": 0.0},
                "Equal-weight GPA of {llama31_8b, mistral7b, qwen38_27b}.",
            ),
            (
                "two_stage_by_size",
                ts_size_ev,
                {"llama31_8b": 0.25, "mistral7b": 0.25, "gemma4_31b": 1 / 6, "qwen38_27b": 1 / 6, "inkling2_mini": 1 / 6},
                "Two-stage GPA: {llama31_8b, mistral7b} + {gemma4_31b, qwen38_27b, inkling2_mini}, train-fitted Procrustes + one scale, equal average (implied weights 1/4, 1/4, 1/6, 1/6, 1/6).",
            ),
            (
                "two_stage_by_cluster",
                ts_clust_ev,
                {"llama31_8b": 1 / 6, "mistral7b": 1 / 6, "qwen38_27b": 1 / 6, "gemma4_31b": 0.25, "inkling2_mini": 0.25},
                "Two-stage GPA: {llama31_8b, mistral7b, qwen38_27b} + {gemma4_31b, inkling2_mini}, train-fitted Procrustes + one scale, equal average (implied weights 1/6, 1/6, 1/6, 1/4, 1/4).",
            ),
            (
                "agreement_weighted_gpa",
                aw_ev,
                aw_meta["normalized_weights"],
                "Weighted 10-iter GPA with weights proportional to each teacher's symmetric mean R2_frob with the other four teachers on training passages only.",
            ),
        ]

        named_scored = {
            nm: _score_source_all_slices(ev_m, Ys, folds, grps, g_ids, n_groups, slices_masks)
            for nm, ev_m, _, _ in named_defs
        }
        for sl in slices:
            best_single_k = max(TEACHERS_5, key=lambda k: single_r2[sl][k]["mean"])
            best_single_sc = single_scored[best_single_k][sl]
            gpa5_sc = gpa5_scored[sl]
            dep_struct = {
                "depth_pct": dep,
                "best_single_teacher": best_single_k,
                "best_single_r2": single_r2[sl][best_single_k],
                "equal_weight_GPA_5Fam_r2": {
                    "phi4_mini": gpa5_sc["phi4_mini"]["r2_frob"],
                    "olmo3_7b": gpa5_sc["olmo3_7b"]["r2_frob"],
                    "mean": round(0.5 * (gpa5_sc["phi4_mini"]["r2_frob"] + gpa5_sc["olmo3_7b"]["r2_frob"]), 5),
                },
                "GPA_5Fam_minus_best_single": _paired_group_boot_r2(
                    gpa5_sc, best_single_sc, seed=_det_seed(f"s6|{ds_name}|d{dep}|{sl}|gpa5-best"),
                ),
                "agreement_weighted_train_fit_meta": {
                    k: v for k, v in aw_meta.items() if k != "weights_vector"
                },
                "blends": {},
            }
            for nm, _, imp_w, desc in named_defs:
                sc = named_scored[nm][sl]
                b_r2 = {
                    "phi4_mini": sc["phi4_mini"]["r2_frob"],
                    "olmo3_7b": sc["olmo3_7b"]["r2_frob"],
                    "mean": round(0.5 * (sc["phi4_mini"]["r2_frob"] + sc["olmo3_7b"]["r2_frob"]), 5),
                }
                vs_best = _paired_group_boot_r2(sc, best_single_sc, seed=_det_seed(f"s6|{ds_name}|d{dep}|{sl}|{nm}-best"))
                vs_gpa5 = _paired_group_boot_r2(sc, gpa5_sc, seed=_det_seed(f"s6|{ds_name}|d{dep}|{sl}|{nm}-gpa5"))
                dep_struct["blends"][nm] = {
                    "description": desc,
                    "implied_per_teacher_weights": {k: round(float(v), 5) for k, v in imp_w.items()},
                    "r2_frob": b_r2,
                    "minus_best_single": vs_best,
                    "minus_equal_weight_GPA_5Fam": vs_gpa5,
                    "beats_best_single_ci_excl_0": bool(vs_best["r2_excludes_zero"] and vs_best["delta_r2_frob"] > 0.0),
                    "beats_GPA_5Fam_ci_excl_0": bool(vs_gpa5["r2_excludes_zero"] and vs_gpa5["delta_r2_frob"] > 0.0),
                }
            structured_by_slice[sl][f"depth_{dep}"] = dep_struct

        d_rows = [r for r in scatter_by_slice["all"] if r["depth_pct"] == dep]
        n_beh = sum(1 for r in d_rows if r["by_target"]["mean"]["blend_behind_best_single"])
        sb = structured_by_slice["all"][f"depth_{dep}"]["blends"]
        print(
            f"  [SPEC6 {ds_name[:12]} d={dep:2d}%] ({time.time()-td:.1f}s) behind={n_beh}/25 | "
            f"fam2={sb['family_only_2_llama_mistral']['minus_best_single']['delta_r2_frob']:+.4f} "
            f"fam3={sb['family_only_3_llama_mistral_qwen38']['minus_best_single']['delta_r2_frob']:+.4f} "
            f"tsSz={sb['two_stage_by_size']['minus_best_single']['delta_r2_frob']:+.4f} "
            f"tsCl={sb['two_stage_by_cluster']['minus_best_single']['delta_r2_frob']:+.4f} "
            f"agWt={sb['agreement_weighted_gpa']['minus_best_single']['delta_r2_frob']:+.4f} "
            f"(vs best {structured_by_slice['all'][f'depth_{dep}']['best_single_teacher']})",
            flush=True,
        )
        del Z_tr, Z_ev
        gc.collect()

    out_node = {
        "n_train_passages": int(tr_k.sum()),
        "n_eval_passages": int(ev_k.sum()),
        "n_eval_pts": len(grps),
        "n_groups": n_groups,
        "read_position_class_counts": pos_counts,
        "summary_size_2_to_4_no_pvalues": _summarize_scatter(scatter_by_slice["all"]),
        "named_structured_blends_part_a2": structured_by_slice["all"],
        "scatter_size_2_to_4": scatter_by_slice["all"],
        "reference_full_5_teachers": full5_by_slice["all"],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    if split_code_pos_classes:
        out_node["by_read_position_class_part_b2"] = {
            pk: {
                "summary_size_2_to_4_no_pvalues": _summarize_scatter(scatter_by_slice[pk]),
                "named_structured_blends_part_a2": structured_by_slice[pk],
                "reference_full_5_teachers": full5_by_slice[pk],
                "scatter_size_2_to_4": scatter_by_slice[pk],
            }
            for pk in ("punctuation", "alphanumeric")
        }
    return out_node


def main():
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")

    myth_res = run_corpus(
        "exp264_world_myth_5fam_6depth",
        E264_DIR / "cache", "raw_world_myth",
        E264_DIR / "data" / "world_myth_train.jsonl",
        E264_DIR / "data" / "world_myth_eval.jsonl",
        E264_DIR / "targets_world_myth_5fam_gcca_gpa.npz",
        tok, stratify_fn=lambda rows: e264.stratify_balanced(rows, per_work=100),
    )
    code_res = run_corpus(
        "exp267_code_5fam_6depth",
        E267_DIR / "cache", "raw_code5f",
        E261_DIR / "code_train_ast_dense.jsonl",
        E261_DIR / "code_eval_ast_dense.jsonl",
        E267_DIR / "targets_code_5fam_6depth_gcca_gpa.npz",
        tok, stratify_fn=None, split_code_pos_classes=True,
    )

    # Pre-stated A3 summary on code 70-90%
    a3_code_70_90 = {}
    for dep in (70, 85, 90):
        bl = code_res["named_structured_blends_part_a2"][f"depth_{dep}"]["blends"]
        a3_code_70_90[f"depth_{dep}"] = {
            nm: {
                "delta_vs_best_single": bl[nm]["minus_best_single"]["delta_r2_frob"],
                "ci95_vs_best_single": bl[nm]["minus_best_single"]["r2_boot_ci95"],
                "beats_best_single_ci_excl_0": bl[nm]["beats_best_single_ci_excl_0"],
                "delta_vs_GPA_5Fam": bl[nm]["minus_equal_weight_GPA_5Fam"]["delta_r2_frob"],
                "ci95_vs_GPA_5Fam": bl[nm]["minus_equal_weight_GPA_5Fam"]["r2_boot_ci95"],
            }
            for nm in bl
        }

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "test": "SPEC6_SUBSET_BLEND_TOP_TWO_GAP_AND_STRUCTURED_BLENDS",
        "p_values_omitted_note": (
            "No p-values are reported on the subset scatter because subset cells share teachers, held-out families, "
            "passages, and adjacent depths. Paired group-bootstrap 95% CIs are reported for Part A2 named structured blends."
        ),
        "protocol": {
            "k_dim": 256,
            "subset_sizes": [2, 3, 4],
            "subsets_per_depth": 25,
            "depths": list(DEPTHS),
            "cv_split": "2-fold group-aware Random(2588)",
            "ridge_grid": ALPHAS,
            "all_structured_blend_maps_weights_consensuses_fit_on_train_only": True,
        },
        "pre_stated_questions": {
            "subset_gap_question": "On world myth, do wide-gap subsets put the equal-weight GPA blend behind the best single teacher, as on deep code?",
            "part_b2_code_pos_question": "On code, is the deep-code deficit of GPA_5Fam and llama31_8b's lead concentrated at alphanumeric positions?",
            "part_a3_structured_blend_question": "Does any structured blend beat the best single teacher on code at 70-90% depth for the text-only held-out pair?",
            "part_a3_pre_stated_expectation": "family-only or agreement-weighted, not two-stage by size.",
        },
        "part_a3_code_70_90_summary": a3_code_70_90,
        "exp264_world_myth_5fam_6depth": myth_res,
        "exp267_code_5fam_6depth": code_res,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = JPL_V4 / "exploratory_spec6_subset_blend_gap_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\n[SPEC6 DONE] Saved {out_p} ({out_p.stat().st_size / 1e3:.1f} KB) in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
