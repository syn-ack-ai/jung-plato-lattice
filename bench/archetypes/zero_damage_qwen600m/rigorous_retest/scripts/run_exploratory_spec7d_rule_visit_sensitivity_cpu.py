r"""Exploratory Spec 7d Matched-Visit Sensitivity on World Myth Subset (Referee Note on b5f228b Item 3; CPU, Existing States Only).

STATUS: EXPLORATORY_UNREGISTERED (dated pre-run amendment committed BEFORE execution).
Zero new model inference: reads existing Spec 7d 48-visit Inkling cache
(`exp_spec7d_inkling48_cache/inkling2_mini_48visits_wm600_ev380.npz`, 600 WM train / 380 WM eval) and
existing `exp264_world_myth_jung/cache/raw_world_myth_*.npz` for all 7 models.

Structural rule mapping (fixed by architecture BEFORE any rerun, Referee Note on b5f228b Item 2):
  15% -> v5  (prelude exit)    vs. old linear v7
  30% -> v17 (pass-1 exit)     vs. old linear v14
  50% -> v29 (pass-2 exit)     vs. old linear v24
  70% -> v41 (pass-3 exit)     vs. old linear v33
  85% -> v47 (post exit)       vs. old linear v40
  90% -> v47 (post exit)       vs. old linear v42

Evaluates BOTH `old_linear` and `rule_loop_exit` on the EXACT SAME Spec 7d World Myth subset
(600 train -> 380 eval, k = 256, Ridge grid [0.1, 1, 10, 100, 1000, 10000] selected by 2-fold group-aware CV
on the 600 train passages, refit on all 600 train passages, scored on 380 eval passages with 10,000-draw
paired group-bootstrap 95% CIs):
  - Part 3a (50 / 70 / 85 / 90% primary, plus 15 / 30% reference):
      All Spec 7 kinship cells involving `inkling2_mini`, full 7x7 matrix, and `within_image_text_vs_across`
      / `within_text_only_vs_across` contrasts (with paired `rule - old` 95% CIs).
  - Part 3b (50 / 70 / 85 / 90% primary, plus 15 / 30% reference):
      `GPA_5Fam - best_single`, AND all 5 named Spec 6 blends (`family_only_2`, `family_only_3`,
      `two_stage_by_size`, `two_stage_by_cluster`, `agreement_weighted_gpa` -- all maps, weights, and
      consensuses fitted strictly on the 600 train passages) predicting held-out `phi4_mini` and `olmo3_7b`,
      with paired `(blend - best_single)`, `(blend - GPA_5Fam)`, and `(rule - old)` 95% CIs.

Pre-stated question:
  Does the equal-weight blend's margin over the best single teacher improve when Inkling is read at loop exits,
  and does `within_image_text_vs_across` move toward zero?
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import zlib

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(SCRIPT_DIR.parents[4].parent)))
E258_DIR = SYS_ROOT / "exp258_code_lattice"
E264_DIR = SYS_ROOT / "exp264_world_myth_jung"
SPEC7D_CACHE_DIR = SYS_ROOT / "exp_spec7d_inkling48_cache"

for p in (str(E258_DIR), str(E264_DIR), str(SCRIPT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import extract_and_align_code_lattice as cl  # noqa: E402
import run_exploratory_spec7d_inkling_48visit_depth_map_mlx_cpu as s7d  # noqa: E402

ALL_7 = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b", "phi4_mini", "olmo3_7b")
TEACHERS_5 = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b")
BLINDS = ("phi4_mini", "olmo3_7b")
TEXT_ONLY_4 = ("llama31_8b", "mistral7b", "phi4_mini", "olmo3_7b")
IMAGE_TEXT_3 = ("gemma4_31b", "qwen38_27b", "inkling2_mini")

PRIMARY_DEPTHS = (50, 70, 85, 90)
ALL_DEPTHS = (15, 30, 50, 70, 85, 90)
RULE_VISITS = {15: 5, 30: 17, 50: 29, 70: 41, 85: 47, 90: 47}
OLD_VISITS = {15: 7, 30: 14, 50: 24, 70: 33, 85: 40, 90: 42}
K_DIM = 256
RIDGE_GRID = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _weighted_gpa_consensus(Z_tr_list: list, Z_ev_list: list, weights: list, n_iters: int = 10):
    """Weighted GPA consensus strictly fitted on training representations (matching Spec 6)."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    n_m = len(Z_tr_list)
    C = sum(w[i] * Z_tr_list[i] for i in range(n_m))
    params = []
    for _ in range(n_iters):
        params = [cl.fit_procrustes_map(Z_tr_list[i], C) for i in range(n_m)]
        mapped = [cl.apply_procrustes_map(Z_tr_list[i], params[i]) for i in range(n_m)]
        C = sum(w[i] * mapped[i] for i in range(n_m))
        C = C - C.mean(axis=0, keepdims=True)
        rms = max(1e-12, float(np.sqrt(np.mean(C ** 2))))
        C = C / rms
    params = [cl.fit_procrustes_map(Z_tr_list[i], C) for i in range(n_m)]
    C_tr = sum(w[i] * cl.apply_procrustes_map(Z_tr_list[i], params[i]) for i in range(n_m))
    C_ev = sum(w[i] * cl.apply_procrustes_map(Z_ev_list[i], params[i]) for i in range(n_m))
    mu = C_tr.mean(axis=0, keepdims=True)
    C_tr = C_tr - mu
    C_ev = C_ev - mu
    rms = max(1e-12, float(np.sqrt(np.mean(C_tr ** 2))))
    return C_tr / rms, C_ev / rms


def _fit_ridge_train_eval(Xtr: np.ndarray, Ytr: np.ndarray, Xev: np.ndarray, Yev: np.ndarray, tr_folds: np.ndarray, ev_gids: np.ndarray, n_ev_groups: int):
    """Exact train-600 2-fold CV Ridge penalty selection -> refit on all 600 train -> score on 380 eval."""
    best_a, best_r2 = RIDGE_GRID[0], -1e9
    for a in RIDGE_GRID:
        oof = np.empty_like(Ytr, dtype=np.float64)
        for fv in (0, 1):
            m_tr = tr_folds != fv
            m_va = tr_folds == fv
            mx = Xtr[m_tr].mean(axis=0, keepdims=True)
            my = Ytr[m_tr].mean(axis=0, keepdims=True)
            Xc = Xtr[m_tr] - mx
            Yc = Ytr[m_tr] - my
            A = Xc.T @ Xc + float(a) * np.eye(Xc.shape[1], dtype=np.float64)
            W = np.linalg.solve(A, Xc.T @ Yc)
            oof[m_va] = (Xtr[m_va] - mx) @ W + my
        yc = Ytr - Ytr.mean(axis=0, keepdims=True)
        r2 = 1.0 - float(np.sum((Ytr - oof) ** 2)) / max(1e-12, float(np.sum(yc ** 2)))
        if r2 > best_r2:
            best_r2, best_a = r2, a

    mx = Xtr.mean(axis=0, keepdims=True)
    my = Ytr.mean(axis=0, keepdims=True)
    Xc = Xtr - mx
    Yc = Ytr - my
    A = Xc.T @ Xc + float(best_a) * np.eye(Xc.shape[1], dtype=np.float64)
    W = np.linalg.solve(A, Xc.T @ Yc)
    pred_ev = (Xev - mx) @ W + my
    Yc_ev = Yev - Yev.mean(axis=0, keepdims=True)
    sse_pt = np.sum((Yev - pred_ev) ** 2, axis=1)
    sst_pt = np.sum(Yc_ev ** 2, axis=1)
    g_sse = np.bincount(ev_gids, weights=sse_pt, minlength=n_ev_groups).astype(np.float64)
    g_sst = np.bincount(ev_gids, weights=sst_pt, minlength=n_ev_groups).astype(np.float64)
    r2_ev = 1.0 - float(g_sse.sum()) / max(1e-12, float(g_sst.sum()))
    return {
        "alpha": float(best_a),
        "train_cv_r2": round(float(best_r2), 5),
        "r2_frob": round(float(r2_ev), 5),
        "g_sse": g_sse,
        "g_sst": g_sst,
    }


def _boot_r2_diff(sse_a_list: list, sst_a_list: list, sse_b_list: list, sst_b_list: list, seed: int, n_boot: int = 10000) -> dict:
    """Paired group-bootstrap CI on mean_i R2(A_i) - mean_j R2(B_j)."""
    n_g = len(sse_a_list[0])
    Sa = np.stack(sse_a_list, axis=0)  # (na, G)
    Ta = np.stack(sst_a_list, axis=0)
    Sb = np.stack(sse_b_list, axis=0)  # (nb, G)
    Tb = np.stack(sst_b_list, axis=0)
    obs_a = float(np.mean(1.0 - Sa.sum(axis=1) / np.maximum(1e-12, Ta.sum(axis=1))))
    obs_b = float(np.mean(1.0 - Sb.sum(axis=1) / np.maximum(1e-12, Tb.sum(axis=1))))
    obs_d = obs_a - obs_b

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    chunk = 1000
    for st in range(0, n_boot, chunk):
        m = min(chunk, n_boot - st)
        idx = rng.integers(0, n_g, size=(m, n_g))
        # (m, n_g) -> bincount weights via integer matrix
        W = np.zeros((m, n_g), dtype=np.float64)
        rows = np.repeat(np.arange(m), n_g)
        np.add.at(W, (rows, idx.ravel()), 1.0)
        r2a = 1.0 - (W @ Sa.T) / np.maximum(1e-12, (W @ Ta.T))
        r2b = 1.0 - (W @ Sb.T) / np.maximum(1e-12, (W @ Tb.T))
        diffs[st : st + m] = r2a.mean(axis=1) - r2b.mean(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "mean_a": round(obs_a, 5),
        "mean_b": round(obs_b, 5),
        "delta_a_minus_b": round(obs_d, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "sig_gt_0": bool(lo > 0.0),
        "sig_lt_0": bool(hi < 0.0),
    }


def _boot_contrast_diff(
    a_rule_s: list, a_rule_t: list, b_rule_s: list, b_rule_t: list,
    a_old_s: list, a_old_t: list, b_old_s: list, b_old_t: list,
    seed: int, n_boot: int = 10000,
) -> dict:
    """Paired group-bootstrap CI on (mean(A_rule)-mean(B_rule)) - (mean(A_old)-mean(B_old))."""
    n_g = len(a_rule_s[0])
    A1s, A1t = np.stack(a_rule_s), np.stack(a_rule_t)
    B1s, B1t = np.stack(b_rule_s), np.stack(b_rule_t)
    A0s, A0t = np.stack(a_old_s), np.stack(a_old_t)
    B0s, B0t = np.stack(b_old_s), np.stack(b_old_t)
    c1 = float(np.mean(1.0 - A1s.sum(1) / A1t.sum(1)) - np.mean(1.0 - B1s.sum(1) / B1t.sum(1)))
    c0 = float(np.mean(1.0 - A0s.sum(1) / A0t.sum(1)) - np.mean(1.0 - B0s.sum(1) / B0t.sum(1)))
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    chunk = 1000
    for st in range(0, n_boot, chunk):
        m = min(chunk, n_boot - st)
        idx = rng.integers(0, n_g, size=(m, n_g))
        W = np.zeros((m, n_g), dtype=np.float64)
        np.add.at(W, (np.repeat(np.arange(m), n_g), idx.ravel()), 1.0)
        d1 = (1.0 - (W @ A1s.T) / (W @ A1t.T)).mean(1) - (1.0 - (W @ B1s.T) / (W @ B1t.T)).mean(1)
        d0 = (1.0 - (W @ A0s.T) / (W @ A0t.T)).mean(1) - (1.0 - (W @ B0s.T) / (W @ B0t.T)).mean(1)
        diffs[st : st + m] = d1 - d0
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "rule_contrast": round(c1, 5),
        "old_contrast": round(c0, 5),
        "delta_rule_minus_old": round(c1 - c0, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def _train_agreement_weights(Z_tr_by_t: dict, tr_folds: np.ndarray) -> dict:
    """Exact Spec 6 agreement_weighted_gpa train-only weights: mean incoming/outgoing 2-fold CV R2 among the 5 teachers."""
    scores = {}
    for t in TEACHERS_5:
        r2s = []
        Xt = Z_tr_by_t[t]
        for o in TEACHERS_5:
            if o == t:
                continue
            Yo = Z_tr_by_t[o]
            best_r = -1e9
            for a in (10.0, 100.0, 1000.0):
                oof = np.empty_like(Yo, dtype=np.float64)
                for fv in (0, 1):
                    mt, mv = tr_folds != fv, tr_folds == fv
                    mx = Xt[mt].mean(0, keepdims=True)
                    my = Yo[mt].mean(0, keepdims=True)
                    Xc, Yc = Xt[mt] - mx, Yo[mt] - my
                    W = np.linalg.solve(Xc.T @ Xc + float(a) * np.eye(Xc.shape[1]), Xc.T @ Yc)
                    oof[mv] = (Xt[mv] - mx) @ W + my
                yc = Yo - Yo.mean(0, keepdims=True)
                r2 = 1.0 - float(np.sum((Yo - oof) ** 2)) / max(1e-12, float(np.sum(yc ** 2)))
                if r2 > best_r:
                    best_r = r2
            r2s.append(max(1e-6, best_r))
        scores[t] = float(np.mean(r2s))
    tot = sum(scores.values())
    return {t: scores[t] / tot for t in TEACHERS_5}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "exploratory_spec7d_rule_visit_sensitivity_report.json")
    args = ap.parse_args()

    t0 = time.time()
    tr_rows, ev_rows, chosen_tr, ev_aligned, meta = s7d.build_subset_manifest()
    ink_d = np.load(SPEC7D_CACHE_DIR / "inkling2_mini_48visits_wm600_ev380.npz")
    assert np.array_equal(ink_d["chosen_tr"], np.array(chosen_tr, dtype=np.int32))
    assert np.array_equal(ink_d["ev_aligned"], np.array(ev_aligned, dtype=np.int32))
    tr_ok_sub = ink_d["tr_ok"].astype(bool)
    ev_ok_sub = ink_d["ev_ok"].astype(bool)

    tr_keep_full = np.zeros(len(tr_rows), dtype=bool)
    for ii, ridx in enumerate(chosen_tr):
        if tr_ok_sub[ii]:
            tr_keep_full[ridx] = True
    ev_keep_full = np.zeros(len(ev_rows), dtype=bool)
    for ii, ridx in enumerate(ev_aligned):
        if ev_ok_sub[ii]:
            ev_keep_full[ridx] = True

    tr_grps = [str(tr_rows[i]["id"]) for i in range(len(tr_rows)) if tr_keep_full[i] for _ in range(len(tr_rows[i]["segs"]))]
    ev_grps = [str(ev_rows[i]["id"]) for i in range(len(ev_rows)) if ev_keep_full[i] for _ in range(len(ev_rows[i]["segs"]))]
    uniq_tr = sorted(set(tr_grps))
    rng_f = np.random.default_rng(2588)
    perm = rng_f.permutation(len(uniq_tr))
    g2fold = {uniq_tr[idx]: int(pos % 2) for pos, idx in enumerate(perm)}
    tr_folds = np.array([g2fold[g] for g in tr_grps], dtype=np.int32)

    uniq_ev = sorted(set(ev_grps))
    ev_g2i = {g: i for i, g in enumerate(uniq_ev)}
    ev_gids = np.array([ev_g2i[g] for g in ev_grps], dtype=np.int32)
    n_ev_groups = len(uniq_ev)

    ink_tr_48 = ink_d["tr_48"]
    ink_ev_48 = ink_d["ev_48"]
    assert ink_tr_48.shape[1] == len(tr_grps) and ink_ev_48.shape[1] == len(ev_grps)

    # Pre-project needed Inkling visits
    needed_vs = sorted(set(RULE_VISITS.values()) | set(OLD_VISITS.values()))
    Z_ink_tr, Z_ink_ev, var_ink = {}, {}, {}
    for v in needed_vs:
        ztr, zev, ve = cl.pca_project(ink_tr_48[v].astype(np.float64), ink_ev_48[v].astype(np.float64), d_out=K_DIM)
        Z_ink_tr[v], Z_ink_ev[v], var_ink[v] = ztr, zev, round(float(ve), 5)

    raw_other = {m: np.load(E264_DIR / "cache" / f"raw_world_myth_{m}.npz") for m in ALL_7 if m != "inkling2_mini"}
    by_depth = {}
    for dep in ALL_DEPTHS:
        td = time.time()
        Z_tr_base, Z_ev_base, var_base = {}, {}, {}
        for m in ALL_7:
            if m == "inkling2_mini":
                continue
            Xtr = cl._slice_keep(raw_other[m][f"tr_pts_{dep}"], raw_other[m]["tr_cnt"], raw_other[m]["tr_ok"], tr_keep_full)
            Xev = cl._slice_keep(raw_other[m][f"ev_pts_{dep}"], raw_other[m]["ev_cnt"], raw_other[m]["ev_ok"], ev_keep_full)
            ztr, zev, ve = cl.pca_project(Xtr, Xev, d_out=K_DIM)
            Z_tr_base[m], Z_ev_base[m], var_base[m] = ztr, zev, round(float(ve), 5)

        # Shared non-Inkling 6x6 kinship cells (identical under old and rule)
        shared_kin = {}
        for s in ALL_7:
            if s == "inkling2_mini":
                continue
            for t in ALL_7:
                if t == "inkling2_mini" or t == s:
                    continue
                shared_kin[(s, t)] = _fit_ridge_train_eval(Z_tr_base[s], Z_tr_base[t], Z_ev_base[s], Z_ev_base[t], tr_folds, ev_gids, n_ev_groups)

        # Shared Inkling-independent named blends (family_only_2, family_only_3)
        f2_tr, f2_ev = cl.gpa_consensus([Z_tr_base["llama31_8b"], Z_tr_base["mistral7b"]], [Z_ev_base["llama31_8b"], Z_ev_base["mistral7b"]], n_iters=10)
        f3_tr, f3_ev = cl.gpa_consensus([Z_tr_base["llama31_8b"], Z_tr_base["mistral7b"], Z_tr_base["qwen38_27b"]], [Z_ev_base["llama31_8b"], Z_ev_base["mistral7b"], Z_ev_base["qwen38_27b"]], n_iters=10)
        f2_sc = {bk: _fit_ridge_train_eval(f2_tr, Z_tr_base[bk], f2_ev, Z_ev_base[bk], tr_folds, ev_gids, n_ev_groups) for bk in BLINDS}
        f3_sc = {bk: _fit_ridge_train_eval(f3_tr, Z_tr_base[bk], f3_ev, Z_ev_base[bk], tr_folds, ev_gids, n_ev_groups) for bk in BLINDS}

        # Evaluate BOTH old_linear and rule_loop_exit
        mode_res = {}
        mode_internal = {}
        for mode_name, v_ink in (("old_linear", OLD_VISITS[dep]), ("rule_loop_exit", RULE_VISITS[dep])):
            Z_tr = {**Z_tr_base, "inkling2_mini": Z_ink_tr[v_ink]}
            Z_ev = {**Z_ev_base, "inkling2_mini": Z_ink_ev[v_ink]}

            # 3a: 7x7 kinship matrix (reusing shared non-Inkling cells)
            kin = dict(shared_kin)
            for other in ALL_7:
                if other == "inkling2_mini":
                    continue
                kin[("inkling2_mini", other)] = _fit_ridge_train_eval(Z_tr["inkling2_mini"], Z_tr[other], Z_ev["inkling2_mini"], Z_ev[other], tr_folds, ev_gids, n_ev_groups)
                kin[(other, "inkling2_mini")] = _fit_ridge_train_eval(Z_tr[other], Z_tr["inkling2_mini"], Z_ev[other], Z_ev["inkling2_mini"], tr_folds, ev_gids, n_ev_groups)

            within_txt_pairs = [(s, t) for s in TEXT_ONLY_4 for t in TEXT_ONLY_4 if s != t]
            within_mm_pairs = [(s, t) for s in IMAGE_TEXT_3 for t in IMAGE_TEXT_3 if s != t]
            across_pairs = [(s, t) for s in TEXT_ONLY_4 for t in IMAGE_TEXT_3] + [(s, t) for s in IMAGE_TEXT_3 for t in TEXT_ONLY_4]

            c_txt = _boot_r2_diff(
                [kin[p]["g_sse"] for p in within_txt_pairs], [kin[p]["g_sst"] for p in within_txt_pairs],
                [kin[p]["g_sse"] for p in across_pairs], [kin[p]["g_sst"] for p in across_pairs],
                _det_seed(f"s7d_sens|{dep}|{mode_name}|txt_vs_acr"),
            )
            c_mm = _boot_r2_diff(
                [kin[p]["g_sse"] for p in within_mm_pairs], [kin[p]["g_sst"] for p in within_mm_pairs],
                [kin[p]["g_sse"] for p in across_pairs], [kin[p]["g_sst"] for p in across_pairs],
                _det_seed(f"s7d_sens|{dep}|{mode_name}|mm_vs_acr"),
            )

            # 3b: GPA_5Fam and named Spec 6 blends predicting held-out phi4_mini & olmo3_7b
            z5_tr = [Z_tr[t] for t in TEACHERS_5]
            z5_ev = [Z_ev[t] for t in TEACHERS_5]
            gpa5_tr, gpa5_ev = cl.gpa_consensus(z5_tr, z5_ev, n_iters=10)
            # two_stage_by_size: 1/4 llama, 1/4 mistral, 1/6 gemma, 1/6 qwen38, 1/6 inkling
            w_size = [1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 4.0, 1.0 / 4.0]
            ts_sz_tr, ts_sz_ev = _weighted_gpa_consensus(z5_tr, z5_ev, w_size, n_iters=10)
            # two_stage_by_cluster: 1/6 llama, 1/6 mistral, 1/6 qwen38, 1/4 gemma, 1/4 inkling
            w_cl = [1.0 / 4.0, 1.0 / 6.0, 1.0 / 4.0, 1.0 / 6.0, 1.0 / 6.0]
            ts_cl_tr, ts_cl_ev = _weighted_gpa_consensus(z5_tr, z5_ev, w_cl, n_iters=10)
            # agreement_weighted_gpa (train-only)
            w_ag_dict = _train_agreement_weights({t: Z_tr[t] for t in TEACHERS_5}, tr_folds)
            w_ag = [w_ag_dict[t] for t in TEACHERS_5]
            ag_tr, ag_ev = _weighted_gpa_consensus(z5_tr, z5_ev, w_ag, n_iters=10)

            blend_sc = {
                "GPA_5Fam": {bk: _fit_ridge_train_eval(gpa5_tr, Z_tr[bk], gpa5_ev, Z_ev[bk], tr_folds, ev_gids, n_ev_groups) for bk in BLINDS},
                "family_only_2": f2_sc,
                "family_only_3": f3_sc,
                "two_stage_by_size": {bk: _fit_ridge_train_eval(ts_sz_tr, Z_tr[bk], ts_sz_ev, Z_ev[bk], tr_folds, ev_gids, n_ev_groups) for bk in BLINDS},
                "two_stage_by_cluster": {bk: _fit_ridge_train_eval(ts_cl_tr, Z_tr[bk], ts_cl_ev, Z_ev[bk], tr_folds, ev_gids, n_ev_groups) for bk in BLINDS},
                "agreement_weighted_gpa": {bk: _fit_ridge_train_eval(ag_tr, Z_tr[bk], ag_ev, Z_ev[bk], tr_folds, ev_gids, n_ev_groups) for bk in BLINDS},
            }
            single_sc = {t: {bk: kin[(t, bk)] for bk in BLINDS} for t in TEACHERS_5}
            single_means = {t: round(float(np.mean([single_sc[t][bk]["r2_frob"] for bk in BLINDS])), 5) for t in TEACHERS_5}
            best_single_t = max(TEACHERS_5, key=lambda t: single_means[t])

            blends_pub = {}
            for bname, bdict in blend_sc.items():
                vs_best = _boot_r2_diff(
                    [bdict[bk]["g_sse"] for bk in BLINDS], [bdict[bk]["g_sst"] for bk in BLINDS],
                    [single_sc[best_single_t][bk]["g_sse"] for bk in BLINDS], [single_sc[best_single_t][bk]["g_sst"] for bk in BLINDS],
                    _det_seed(f"s7d_sens|{dep}|{mode_name}|{bname}_vs_best"),
                )
                vs_gpa5 = _boot_r2_diff(
                    [bdict[bk]["g_sse"] for bk in BLINDS], [bdict[bk]["g_sst"] for bk in BLINDS],
                    [blend_sc["GPA_5Fam"][bk]["g_sse"] for bk in BLINDS], [blend_sc["GPA_5Fam"][bk]["g_sst"] for bk in BLINDS],
                    _det_seed(f"s7d_sens|{dep}|{mode_name}|{bname}_vs_gpa5"),
                ) if bname != "GPA_5Fam" else None
                blends_pub[bname] = {
                    "mean_r2_frob": round(float(np.mean([bdict[bk]["r2_frob"] for bk in BLINDS])), 5),
                    "by_blind": {bk: bdict[bk]["r2_frob"] for bk in BLINDS},
                    "minus_best_single": vs_best,
                    "minus_GPA_5Fam": vs_gpa5,
                }

            mat_pub = {s: {t: (1.0 if s == t else kin[(s, t)]["r2_frob"]) for t in ALL_7} for s in ALL_7}
            ink_cells = {
                "inkling_to_target": {t: kin[("inkling2_mini", t)]["r2_frob"] for t in ALL_7 if t != "inkling2_mini"},
                "source_to_inkling": {s: kin[(s, "inkling2_mini")]["r2_frob"] for s in ALL_7 if s != "inkling2_mini"},
                "mean_outgoing": round(float(np.mean([kin[("inkling2_mini", t)]["r2_frob"] for t in ALL_7 if t != "inkling2_mini"])), 5),
                "mean_incoming": round(float(np.mean([kin[(s, "inkling2_mini")]["r2_frob"] for s in ALL_7 if s != "inkling2_mini"])), 5),
            }
            mode_res[mode_name] = {
                "inkling_visit": int(v_ink),
                "inkling_train_var256": var_ink[v_ink],
                "part_3a_kinship": {
                    "inkling_cells": ink_cells,
                    "contrasts": {
                        "within_text_only_vs_across": c_txt,
                        "within_image_text_vs_across": c_mm,
                    },
                    "matrix_7x7_r2_frob": mat_pub,
                },
                "part_3b_blends_heldout_text_pair": {
                    "best_single_teacher": best_single_t,
                    "best_single_mean_r2": single_means[best_single_t],
                    "single_teacher_mean_r2": single_means,
                    "agreement_weights_train_only": {t: round(float(w_ag_dict[t]), 5) for t in TEACHERS_5},
                    "blends": blends_pub,
                },
            }
            mode_internal[mode_name] = {
                "kin": kin,
                "blend_sc": blend_sc,
                "single_sc": single_sc,
                "best_single_t": best_single_t,
                "within_mm_pairs": within_mm_pairs,
                "within_txt_pairs": within_txt_pairs,
                "across_pairs": across_pairs,
            }

        # Paired rule - old differences with 10k group-bootstrap CIs!
        ki1, ki0 = mode_internal["rule_loop_exit"]["kin"], mode_internal["old_linear"]["kin"]
        ink_pair_deltas = {
            "inkling_to_target": {
                t: _boot_r2_diff([ki1[("inkling2_mini", t)]["g_sse"]], [ki1[("inkling2_mini", t)]["g_sst"]],
                                 [ki0[("inkling2_mini", t)]["g_sse"]], [ki0[("inkling2_mini", t)]["g_sst"]],
                                 _det_seed(f"s7d_sens|{dep}|d_i2_{t}"))
                for t in ALL_7 if t != "inkling2_mini"
            },
            "source_to_inkling": {
                s: _boot_r2_diff([ki1[(s, "inkling2_mini")]["g_sse"]], [ki1[(s, "inkling2_mini")]["g_sst"]],
                                 [ki0[(s, "inkling2_mini")]["g_sse"]], [ki0[(s, "inkling2_mini")]["g_sst"]],
                                 _det_seed(f"s7d_sens|{dep}|d_{s}_2i"))
                for s in ALL_7 if s != "inkling2_mini"
            },
        }
        wmm = mode_internal["rule_loop_exit"]["within_mm_pairs"]
        wtx = mode_internal["rule_loop_exit"]["within_txt_pairs"]
        acr = mode_internal["rule_loop_exit"]["across_pairs"]
        mm_contrast_delta = _boot_contrast_diff(
            [ki1[p]["g_sse"] for p in wmm], [ki1[p]["g_sst"] for p in wmm],
            [ki1[p]["g_sse"] for p in acr], [ki1[p]["g_sst"] for p in acr],
            [ki0[p]["g_sse"] for p in wmm], [ki0[p]["g_sst"] for p in wmm],
            [ki0[p]["g_sse"] for p in acr], [ki0[p]["g_sst"] for p in acr],
            _det_seed(f"s7d_sens|{dep}|d_mm_contrast"),
        )
        txt_contrast_delta = _boot_contrast_diff(
            [ki1[p]["g_sse"] for p in wtx], [ki1[p]["g_sst"] for p in wtx],
            [ki1[p]["g_sse"] for p in acr], [ki1[p]["g_sst"] for p in acr],
            [ki0[p]["g_sse"] for p in wtx], [ki0[p]["g_sst"] for p in wtx],
            [ki0[p]["g_sse"] for p in acr], [ki0[p]["g_sst"] for p in acr],
            _det_seed(f"s7d_sens|{dep}|d_txt_contrast"),
        )
        blend_rule_minus_old = {}
        for bname in ("GPA_5Fam", "two_stage_by_size", "two_stage_by_cluster", "agreement_weighted_gpa"):
            b1 = mode_internal["rule_loop_exit"]["blend_sc"][bname]
            b0 = mode_internal["old_linear"]["blend_sc"][bname]
            blend_rule_minus_old[bname] = _boot_r2_diff(
                [b1[bk]["g_sse"] for bk in BLINDS], [b1[bk]["g_sst"] for bk in BLINDS],
                [b0[bk]["g_sse"] for bk in BLINDS], [b0[bk]["g_sst"] for bk in BLINDS],
                _det_seed(f"s7d_sens|{dep}|d_blend_{bname}"),
            )

        by_depth[f"depth_{dep}"] = {
            "depth_pct": int(dep),
            "is_primary_depth_50_70_85_90": bool(dep in PRIMARY_DEPTHS),
            "old_visit": int(OLD_VISITS[dep]),
            "rule_visit": int(RULE_VISITS[dep]),
            "old_linear": mode_res["old_linear"],
            "rule_loop_exit": mode_res["rule_loop_exit"],
            "paired_rule_minus_old": {
                "inkling_cells": ink_pair_deltas,
                "within_image_text_vs_across_shift": mm_contrast_delta,
                "within_text_only_vs_across_shift": txt_contrast_delta,
                "blends_r2_shift": blend_rule_minus_old,
            },
        }
        g_old = mode_res["old_linear"]["part_3b_blends_heldout_text_pair"]["blends"]["GPA_5Fam"]["minus_best_single"]["delta_a_minus_b"]
        g_new = mode_res["rule_loop_exit"]["part_3b_blends_heldout_text_pair"]["blends"]["GPA_5Fam"]["minus_best_single"]["delta_a_minus_b"]
        m_old = mode_res["old_linear"]["part_3a_kinship"]["contrasts"]["within_image_text_vs_across"]["delta_a_minus_b"]
        m_new = mode_res["rule_loop_exit"]["part_3a_kinship"]["contrasts"]["within_image_text_vs_across"]["delta_a_minus_b"]
        print(
            f"[SPEC7D-SENS d={dep:2d}%] old v{OLD_VISITS[dep]:2d} -> rule v{RULE_VISITS[dep]:2d} | "
            f"GPA5-best: {g_old:+.4f} -> {g_new:+.4f} (shift {blend_rule_minus_old['GPA_5Fam']['delta_a_minus_b']:+.4f}) | "
            f"within_mm_vs_acr: {m_old:+.4f} -> {m_new:+.4f} (shift {mm_contrast_delta['delta_rule_minus_old']:+.4f}) | "
            f"{time.time()-td:.1f}s",
            flush=True,
        )

    # Compact headline summary on primary depths 50 / 70 / 85 / 90%
    primary_summary = {}
    for dep in PRIMARY_DEPTHS:
        blk = by_depth[f"depth_{dep}"]
        primary_summary[f"depth_{dep}"] = {
            "old_visit": blk["old_visit"],
            "rule_visit": blk["rule_visit"],
            "GPA_5Fam_minus_best_old": blk["old_linear"]["part_3b_blends_heldout_text_pair"]["blends"]["GPA_5Fam"]["minus_best_single"]["delta_a_minus_b"],
            "GPA_5Fam_minus_best_rule": blk["rule_loop_exit"]["part_3b_blends_heldout_text_pair"]["blends"]["GPA_5Fam"]["minus_best_single"]["delta_a_minus_b"],
            "GPA_5Fam_rule_minus_old": blk["paired_rule_minus_old"]["blends_r2_shift"]["GPA_5Fam"],
            "within_image_text_vs_across_old": blk["old_linear"]["part_3a_kinship"]["contrasts"]["within_image_text_vs_across"]["delta_a_minus_b"],
            "within_image_text_vs_across_rule": blk["rule_loop_exit"]["part_3a_kinship"]["contrasts"]["within_image_text_vs_across"]["delta_a_minus_b"],
            "within_image_text_vs_across_shift": blk["paired_rule_minus_old"]["within_image_text_vs_across_shift"],
        }

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "test": "SPEC7D_RULE_VISIT_MATCHED_SENSITIVITY_WM600",
        "subset_manifest": meta,
        "structural_rule_mapping": {str(k): v for k, v in RULE_VISITS.items()},
        "old_linear_mapping": {str(k): v for k, v in OLD_VISITS.items()},
        "pre_stated_question": (
            "Does the equal-weight blend's margin over the best single teacher improve when Inkling is read "
            "at loop exits, and does within_image_text_vs_across move toward zero?"
        ),
        "primary_summary_50_70_85_90": primary_summary,
        "by_depth": by_depth,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2))
    print(f"[SPEC7D-SENS DONE] Saved -> {args.out_json} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
