#!/usr/bin/env python3
"""Item 133 Deviation 3 (D3-e) — Exploratory Length-Matched Pilot Check on myth229 (975 stories).

STRICTLY EXPLORATORY — NO CONFIRMATORY VERDICT WORDS (Author Choice 4).
Committed STRICTLY BEFORE running D3-e and BEFORE any Part B or C story exists.

Purpose (D3-e):
  - Referee's word-count audit of myth229_raw.jsonl found mean 142.2 words for myths vs 133.3 words
    for mechanisms, and the D2-d fusion-gain difference (+0.0413 across 6 non-writer models) appeared
    only under whole-story averaging over all word positions (vanishing on 4-beat mean).
  - Repeats D2-d (25-member word-only family = 16 declared lexical + 9 D1-a pseudo-models) on myth229
    with myth and mechanism stories matched on word count (seeded, 10-word bins) for ALL THREE read
    positions (whole_story_mean_neutral256, 4beat_mean_neutral256, 4beat_mean_native), reporting:
      1. Exact raw vs matched word-count distributions (mean, SD, median, per-bin counts).
      2. Story-level 10-word-bin matched evaluation (exact 1:1 myth-vs-mech story sampling inside each
         10-word bin; both separate-half nested CV matching D2-d AND pooled-weights nested CV matching D3-a!).
      3. Family-mean 10-word-bin matched evaluation (exact 1:1 myth-vs-mech family matching by family mean
         word count in 10-word bins, keeping intact families and identical chance 1/F!).
      4. Fused 25-member word-only accuracy per class and headroom share (D3-c: gain / (1 - word_only_top1)).
      5. Joint family-level bootstrap 95% and 98.75% CIs (D3-b) per model and averaged over the 6 non-writer
         models (excluding myth229 writer inkling2_mini).

Privacy firewall: ZERO corpus text is written to JSON, stdout, or logs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import archetype_probe_v1 as AP
import run_exploratory_item133_deviation2_pilot_cpu as D2

REPO_ROOT = AP.REPO_ROOT
PLATO_LOCAL = AP.PLATO_LOCAL
V4_DIR = REPO_ROOT / "bench/archetypes/zero_damage_qwen600m/rigorous_retest/v4_reasoning_unlock"
DEFAULT_OUT_JSON = V4_DIR / "exploratory_item133_deviation3_length_match_pilot_report.json"

WRITER_MODEL = "inkling2_mini"
NON_WRITER_MODELS = tuple(m for m in AP.ALL_MODELS if m != WRITER_MODEL)
N_BOOT = 2000
SEED_MATCH = 13390
SEED_BOOT = 13391
SEED_FUS = 13392


def wc_stats(wcs: np.ndarray) -> Dict[str, Any]:
    return {
        "n": int(len(wcs)),
        "mean": round(float(np.mean(wcs)), 3),
        "std": round(float(np.std(wcs)), 3),
        "median": round(float(np.median(wcs)), 3),
        "p10": round(float(np.percentile(wcs, 10)), 2),
        "p90": round(float(np.percentile(wcs, 90)), 2),
        "min": int(np.min(wcs)),
        "max": int(np.max(wcs)),
    }


def match_10word_bins(
    idx_a: np.ndarray,
    wc_a: np.ndarray,
    idx_b: np.ndarray,
    wc_b: np.ndarray,
    seed: int = SEED_MATCH,
    bin_width: int = 10,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Seeded exact 1:1 matching across groups A and B inside 10-word bins [10k, 10k+9]."""
    rng = np.random.default_rng(seed)
    bins_a: Dict[int, List[int]] = defaultdict(list)
    bins_b: Dict[int, List[int]] = defaultdict(list)
    for i, w in zip(idx_a.tolist(), wc_a.tolist()):
        bins_a[int(w) // bin_width * bin_width].append(i)
    for i, w in zip(idx_b.tolist(), wc_b.tolist()):
        bins_b[int(w) // bin_width * bin_width].append(i)

    all_bins = sorted(set(bins_a.keys()) | set(bins_b.keys()))
    keep_a: List[int] = []
    keep_b: List[int] = []
    bin_diag: Dict[str, Dict[str, int]] = {}
    for b in all_bins:
        la = list(bins_a.get(b, []))
        lb = list(bins_b.get(b, []))
        m = min(len(la), len(lb))
        if m > 0:
            pa = rng.choice(la, size=m, replace=False).tolist()
            pb = rng.choice(lb, size=m, replace=False).tolist()
            keep_a.extend(pa)
            keep_b.extend(pb)
        bin_diag[f"{b}_{b+bin_width-1}"] = {"raw_myth": len(la), "raw_mech": len(lb), "matched_each": m}
    return np.array(sorted(keep_a), dtype=np.int64), np.array(sorted(keep_b), dtype=np.int64), bin_diag


def cluster_boot_masked_mean(
    vec_full: np.ndarray,
    mask_bool: np.ndarray,
    fam_codes: np.ndarray,
    F: int,
    draws: np.ndarray,
) -> np.ndarray:
    """Family-cluster bootstrap mean strictly over rows where mask_bool is True."""
    num_f = np.zeros(F, dtype=np.float64)
    den_f = np.zeros(F, dtype=np.float64)
    for f in range(F):
        m = (fam_codes == f) & mask_bool
        den_f[f] = float(m.sum())
        if den_f[f] > 0:
            num_f[f] = float(vec_full[m].sum())
    num_b = num_f[draws].sum(axis=1)
    den_b = np.maximum(1.0, den_f[draws].sum(axis=1))
    return num_b / den_b


def summarize_exploratory(pt: float, boot_vec: np.ndarray) -> Dict[str, Any]:
    """Exploratory summary ONLY — strictly NO confirmatory verdict words (Author Choice 4)."""
    ci95 = AP.ci_95(boot_vec)
    ci9875 = AP.ci_9875(boot_vec)
    hw9875 = 0.5 * (ci9875[1] - ci9875[0])
    return {
        "point": round(float(pt), 6),
        "ci95": ci95,
        "ci9875": ci9875,
        "half_width_9875": round(float(hw9875), 6),
        "ci95_excludes_0": bool(ci95[0] > 0.0 or ci95[1] < 0.0),
        "ci9875_excludes_0": bool(ci9875[0] > 0.0 or ci9875[1] < 0.0),
    }


def eval_nested_cv_with_eval_masks(
    sims_dict: Dict[str, np.ndarray],
    fam_codes: np.ndarray,
    F: int,
    draws: np.ndarray,
    mask_full: np.ndarray,
    mask_matched: np.ndarray,
    n_folds: int = 5,
    seed: int = SEED_FUS,
) -> Dict[str, Any]:
    """Run nested 5-fold family-grouped CV fusion over sims_dict (identical to D2-d), then evaluate
    OOF Top-1 strictly on BOTH mask_full (unmatched) and mask_matched (10-word-bin length-matched)."""
    fus = AP.eval_multi_sim_nested_cv_fusion_d1d(sims_dict, fam_codes, F, draws, n_folds=n_folds, seed=seed)
    oof = fus["_oof_t1"]
    pt_unm = float(oof[mask_full].mean())
    b_unm = cluster_boot_masked_mean(oof, mask_full, fam_codes, F, draws)
    pt_mat = float(oof[mask_matched].mean())
    b_mat = cluster_boot_masked_mean(oof, mask_matched, fam_codes, F, draws)
    return {
        "unmatched_pt": pt_unm,
        "unmatched_boot": b_unm,
        "matched_pt": pt_mat,
        "matched_boot": b_mat,
    }


def eval_pooled_weights_nested_cv_d3a(
    sims_myth: Dict[str, np.ndarray],
    fc_myth: np.ndarray,
    F_myth: int,
    draws_myth: np.ndarray,
    mask_my_unm: np.ndarray,
    mask_my_mat: np.ndarray,
    sims_mech: Dict[str, np.ndarray],
    fc_mech: np.ndarray,
    F_mech: int,
    draws_mech: np.ndarray,
    mask_me_unm: np.ndarray,
    mask_me_mat: np.ndarray,
    n_folds: int = 5,
    seed: int = SEED_FUS + 50,
    reg_grid: Sequence[float] = (0.05, 0.25, 1.0, 5.0, 20.0),
) -> Dict[str, Any]:
    """D3-a pooled-weight protocol: fit ONE shared set of convex fusion weights across BOTH classes
    combined (strictly out-of-fold by family), then score within-class LOO Top-1 on myths and
    mechanisms separately (both unmatched and 10-word-bin length-matched)."""
    names = list(sims_myth.keys())
    assert list(sims_mech.keys()) == names

    def row_z(S: np.ndarray) -> np.ndarray:
        mu = S.mean(axis=1, keepdims=True)
        sd = S.std(axis=1, keepdims=True)
        return np.where(sd > 1e-12, (S - mu) / np.maximum(1e-12, sd), 0.0)

    Z_my = np.stack([row_z(sims_myth[k]) for k in names], axis=0)  # (M, N_my, F_my)
    Z_me = np.stack([row_z(sims_mech[k]) for k in names], axis=0)  # (M, N_me, F_me)
    # Pad class gallery dimension to max(F_my, F_me) with -1e4 on non-existent columns so one
    # shared convex CE objective fits weights across pooled myth+mech families simultaneously!
    F_max = max(F_myth, F_mech)
    N_my, N_me = len(fc_myth), len(fc_mech)
    M = len(names)

    def pad_z(Z: np.ndarray, F_cur: int) -> np.ndarray:
        if F_cur == F_max:
            return Z
        out = np.full((M, Z.shape[1], F_max), -1e4, dtype=np.float64)
        out[:, :, :F_cur] = Z
        return out

    Z_my_p = pad_z(Z_my, F_myth)
    Z_me_p = pad_z(Z_me, F_mech)

    rng = np.random.default_rng(seed)
    f2fd_my = np.empty(F_myth, dtype=np.int32)
    for i, f in enumerate(rng.permutation(F_myth)):
        f2fd_my[f] = i % n_folds
    f2fd_me = np.empty(F_mech, dtype=np.int32)
    for i, f in enumerate(rng.permutation(F_mech)):
        f2fd_me[f] = i % n_folds
    rf_my, rf_me = f2fd_my[fc_myth], f2fd_me[fc_mech]

    oof_my = np.zeros(N_my, dtype=np.float64)
    oof_me = np.zeros(N_me, dtype=np.float64)

    for fd in range(n_folds):
        va_my, tr_my = np.flatnonzero(rf_my == fd), np.flatnonzero(rf_my != fd)
        va_me, tr_me = np.flatnonzero(rf_me == fd), np.flatnonzero(rf_me != fd)
        # Inner CV on pooled tr_my + tr_me to choose l2_reg
        inner_fds = [k for k in range(n_folds) if k != fd]
        best_reg, best_sc = float(reg_grid[0]), -1.0
        for reg in reg_grid:
            hits_tot, cnt_tot = 0.0, 0
            for ifd in inner_fds:
                imy_tr = tr_my[rf_my[tr_my] != ifd]
                imy_va = tr_my[rf_my[tr_my] == ifd]
                ime_tr = tr_me[rf_me[tr_me] != ifd]
                ime_va = tr_me[rf_me[tr_me] == ifd]
                Z_tr = np.concatenate([Z_my_p[:, imy_tr, :], Z_me_p[:, ime_tr, :]], axis=1)
                y_tr = np.concatenate([fc_myth[imy_tr], fc_mech[ime_tr]], axis=0)
                w = AP._fit_convex_sim_fusion_weights(Z_tr, y_tr, l2_reg=float(reg))
                t1_a, _ = AP.score_loro_sim_matrix(np.tensordot(w, Z_my[:, imy_va, :], axes=(0, 0)), fc_myth[imy_va])
                t1_b, _ = AP.score_loro_sim_matrix(np.tensordot(w, Z_me[:, ime_va, :], axes=(0, 0)), fc_mech[ime_va])
                hits_tot += float(t1_a.sum() + t1_b.sum())
                cnt_tot += len(t1_a) + len(t1_b)
            sc = hits_tot / max(1, cnt_tot)
            if sc > best_sc + 1e-12:
                best_sc, best_reg = sc, float(reg)

        Z_tr_all = np.concatenate([Z_my_p[:, tr_my, :], Z_me_p[:, tr_me, :]], axis=1)
        y_tr_all = np.concatenate([fc_myth[tr_my], fc_mech[tr_me]], axis=0)
        w_fd = AP._fit_convex_sim_fusion_weights(Z_tr_all, y_tr_all, l2_reg=best_reg)
        t1_my, _ = AP.score_loro_sim_matrix(np.tensordot(w_fd, Z_my[:, va_my, :], axes=(0, 0)), fc_myth[va_my])
        t1_me, _ = AP.score_loro_sim_matrix(np.tensordot(w_fd, Z_me[:, va_me, :], axes=(0, 0)), fc_mech[va_me])
        oof_my[va_my] = t1_my
        oof_me[va_me] = t1_me

    return {
        "myth_unm_pt": float(oof_my[mask_my_unm].mean()),
        "myth_unm_boot": cluster_boot_masked_mean(oof_my, mask_my_unm, fc_myth, F_myth, draws_myth),
        "myth_mat_pt": float(oof_my[mask_my_mat].mean()),
        "myth_mat_boot": cluster_boot_masked_mean(oof_my, mask_my_mat, fc_myth, F_myth, draws_myth),
        "mech_unm_pt": float(oof_me[mask_me_unm].mean()),
        "mech_unm_boot": cluster_boot_masked_mean(oof_me, mask_me_unm, fc_mech, F_mech, draws_mech),
        "mech_mat_pt": float(oof_me[mask_me_mat].mean()),
        "mech_mat_boot": cluster_boot_masked_mean(oof_me, mask_me_mat, fc_mech, F_mech, draws_mech),
    }


def run_self_test() -> None:
    rng = np.random.default_rng(13390)
    idx_a = np.arange(0, 50)
    idx_b = np.arange(50, 100)
    wc_a = rng.integers(120, 165, size=50)
    wc_b = rng.integers(110, 155, size=50)
    ka, kb, bd = match_10word_bins(idx_a, wc_a, idx_b, wc_b, seed=13390)
    assert len(ka) == len(kb) and len(ka) > 20
    # Verify matched 10-word bin counts are identical
    ba = sorted(int(wc_a[i]) // 10 for i in ka)
    bb = sorted(int(wc_b[i - 50]) // 10 for i in kb)
    assert ba == bb, "Matched bin distributions differ!"
    print(f"ITEM133_DEV3_SELF_TEST_OK matched_pairs={len(ka)} bins={len(bd)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Item 133 Deviation 3 (D3-e) Exploratory Length-Matched Pilot.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    t0 = time.time()
    print("ITEM 133 DEVIATION 3 (D3-e) LENGTH-MATCHED EXPLORATORY PILOT ON myth229 ...", flush=True)

    with np.load(PLATO_LOCAL / "targets_myth229.npz", allow_pickle=False) as d:
        story_ids = d["story_id"].astype(str)
        fam_ids = d["fam_id"].astype(str)
        kinds = d["kinds"].astype(str)
        c5_4beat = d["c5_instance_256"].astype(np.float64).reshape(len(story_ids), 4, 256).mean(axis=1)
    N = len(story_ids)
    assert N == 975

    raw_by_id = {}
    with open(PLATO_LOCAL / "myth229_raw.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            raw_by_id[str(r["id"])] = r
    all_texts = [str(raw_by_id[sid]["text"]) for sid in story_ids.tolist()]
    all_wcs = np.array([len(t.split()) for t in all_texts], dtype=np.int32)

    idx_my = np.flatnonzero(kinds == "myth")
    idx_me = np.flatnonzero(kinds == "mech")
    wc_my_raw = all_wcs[idx_my]
    wc_me_raw = all_wcs[idx_me]
    print(
        f"  RAW word counts: myth mean={wc_my_raw.mean():.2f} (sd={wc_my_raw.std():.2f}, N={len(idx_my)}) "
        f"vs mech mean={wc_me_raw.mean():.2f} (sd={wc_me_raw.std():.2f}, N={len(idx_me)})",
        flush=True,
    )

    # 1. Story-level exact 10-word-bin matching (seeded)
    loc_my_pos = np.arange(len(idx_my), dtype=np.int64)
    loc_me_pos = np.arange(len(idx_me), dtype=np.int64)
    mat_my_loc, mat_me_loc, story_bin_diag = match_10word_bins(
        loc_my_pos, wc_my_raw, loc_me_pos, wc_me_raw, seed=SEED_MATCH, bin_width=10
    )
    mask_my_unm = np.ones(len(idx_my), dtype=bool)
    mask_me_unm = np.ones(len(idx_me), dtype=bool)
    mask_my_mat = np.zeros(len(idx_my), dtype=bool)
    mask_me_mat = np.zeros(len(idx_me), dtype=bool)
    mask_my_mat[mat_my_loc] = True
    mask_me_mat[mat_me_loc] = True
    print(
        f"  STORY-MATCHED (10-word bins): n_each={len(mat_my_loc)} | "
        f"myth mean={wc_my_raw[mask_my_mat].mean():.2f} vs mech mean={wc_me_raw[mask_me_mat].mean():.2f}",
        flush=True,
    )

    # Load model states (3 read positions) & static embeddings
    pca_story = AP.fit_neutral_pca_256(PLATO_LOCAL, mode="story", d_out=256)
    pca_pts = AP.fit_neutral_pca_256(PLATO_LOCAL, mode="pts", d_out=256)
    mats_ws_n256: Dict[str, np.ndarray] = {}
    mats_4b_n256: Dict[str, np.ndarray] = {"c5": c5_4beat}
    mats_4b_native: Dict[str, np.ndarray] = {"c5": c5_4beat}
    for m in AP.ALL_MODELS:
        with np.load(PLATO_LOCAL / f"myth229_raw_{m}.npz", allow_pickle=False) as d:
            pts = d["pts"].astype(np.float64)
            st = d["story"].astype(np.float64)
        mats_ws_n256[m] = AP.project_neutral_pca(st, pca_story[m])
        mats_4b_n256[m] = AP.project_neutral_pca(pts, pca_pts[m]).reshape(N, 4, 256).mean(axis=1)
        mats_4b_native[m] = pts.reshape(N, 4, -1).mean(axis=1)

    embed_specs = AP.resolve_model_embed_specs()
    static_embs = {m: AP.compute_mean_static_input_embeddings(m, embed_specs[m], all_texts) for m in AP.ALL_MODELS}

    views = (
        ("whole_story_mean_neutral256", mats_ws_n256),
        ("4beat_mean_neutral256", mats_4b_n256),
        ("4beat_mean_native", mats_4b_native),
    )

    def prep_half(idxs: np.ndarray, soff: int) -> Tuple[List[str], Dict[str, np.ndarray], np.ndarray, int, np.ndarray]:
        tx = [all_texts[int(i)] for i in idxs]
        st_e = {m: static_embs[m][idxs] for m in AP.ALL_MODELS}
        uf = sorted(set(fam_ids[idxs].tolist()))
        fc = np.array([uf.index(f) for f in fam_ids[idxs].tolist()], dtype=np.int32)
        dr = AP.make_cluster_bootstrap_draws(len(uf), N_BOOT, SEED_BOOT + soff)
        return tx, st_e, fc, len(uf), dr

    tx_my, st_my, fc_my, F_my, dr_my = prep_half(idx_my, 1)
    tx_me, st_me, fc_me, F_me, dr_me = prep_half(idx_me, 2)

    w25_my, _ = D2.build_25_word_only_sims(tx_my, st_my, fc_my, F_my)
    w25_me, _ = D2.build_25_word_only_sims(tx_me, st_me, fc_me, F_me)

    # -----------------------------------------------------------------------
    # MODE A: Exact D2-d Separate-Half Nested CV evaluated on Unmatched vs Story-Length-Matched
    # -----------------------------------------------------------------------
    base_sep_my = eval_nested_cv_with_eval_masks(w25_my, fc_my, F_my, dr_my, mask_my_unm, mask_my_mat, seed=SEED_FUS + 1)
    base_sep_me = eval_nested_cv_with_eval_masks(w25_me, fc_me, F_me, dr_me, mask_me_unm, mask_me_mat, seed=SEED_FUS + 2)
    print(
        f"  [SEP-HALF BASE 25-WORD] UNM: myth={base_sep_my['unmatched_pt']:.4f} mech={base_sep_me['unmatched_pt']:.4f} | "
        f"LEN-MATCHED: myth={base_sep_my['matched_pt']:.4f} mech={base_sep_me['matched_pt']:.4f}",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # MODE B: D3-a Pooled-Weights Nested CV (ONE shared weight vector across myth+mech!)
    # -----------------------------------------------------------------------
    base_pool = eval_pooled_weights_nested_cv_d3a(
        w25_my, fc_my, F_my, dr_my, mask_my_unm, mask_my_mat,
        w25_me, fc_me, F_me, dr_me, mask_me_unm, mask_me_mat,
        seed=SEED_FUS + 50,
    )
    print(
        f"  [D3-a POOLED BASE 25-WORD] UNM: myth={base_pool['myth_unm_pt']:.4f} mech={base_pool['mech_unm_pt']:.4f} | "
        f"LEN-MATCHED: myth={base_pool['myth_mat_pt']:.4f} mech={base_pool['mech_mat_pt']:.4f}",
        flush=True,
    )

    sep_results: Dict[str, Any] = {}
    pool_results: Dict[str, Any] = {}

    for vname, mdict in views:
        sep_results[vname] = {}
        pool_results[vname] = {}
        sep_my_unm_b, sep_me_unm_b, sep_my_mat_b, sep_me_mat_b = {}, {}, {}, {}
        sep_my_unm_p, sep_me_unm_p, sep_my_mat_p, sep_me_mat_p = {}, {}, {}, {}
        pl_my_unm_b, pl_me_unm_b, pl_my_mat_b, pl_me_mat_b = {}, {}, {}, {}
        pl_my_unm_p, pl_me_unm_p, pl_my_mat_p, pl_me_mat_p = {}, {}, {}, {}

        for mname, X_full in mdict.items():
            s_my = AP.eval_loro_from_gram(AP.centered_gram(X_full[idx_my], center=True), fc_my, F_my)["sims"]
            s_me = AP.eval_loro_from_gram(AP.centered_gram(X_full[idx_me], center=True), fc_me, F_me)["sims"]
            aug_my = dict(w25_my); aug_my[f"MODEL_{mname}"] = s_my
            aug_me = dict(w25_me); aug_me[f"MODEL_{mname}"] = s_me

            # Mode A: separate-half nested CV (exact D2-d repeat)
            r_my = eval_nested_cv_with_eval_masks(aug_my, fc_my, F_my, dr_my, mask_my_unm, mask_my_mat, seed=SEED_FUS + 1)
            r_me = eval_nested_cv_with_eval_masks(aug_me, fc_me, F_me, dr_me, mask_me_unm, mask_me_mat, seed=SEED_FUS + 2)

            g_my_u = r_my["unmatched_pt"] - base_sep_my["unmatched_pt"]
            g_me_u = r_me["unmatched_pt"] - base_sep_me["unmatched_pt"]
            gb_my_u = r_my["unmatched_boot"] - base_sep_my["unmatched_boot"]
            gb_me_u = r_me["unmatched_boot"] - base_sep_me["unmatched_boot"]

            g_my_m = r_my["matched_pt"] - base_sep_my["matched_pt"]
            g_me_m = r_me["matched_pt"] - base_sep_me["matched_pt"]
            gb_my_m = r_my["matched_boot"] - base_sep_my["matched_boot"]
            gb_me_m = r_me["matched_boot"] - base_sep_me["matched_boot"]

            sep_my_unm_p[mname], sep_me_unm_p[mname] = g_my_u, g_me_u
            sep_my_mat_p[mname], sep_me_mat_p[mname] = g_my_m, g_me_m
            sep_my_unm_b[mname], sep_me_unm_b[mname] = gb_my_u, gb_me_u
            sep_my_mat_b[mname], sep_me_mat_b[mname] = gb_my_m, gb_me_m

            hr_my_m = g_my_m / max(1e-9, 1.0 - base_sep_my["matched_pt"])
            hr_me_m = g_me_m / max(1e-9, 1.0 - base_sep_me["matched_pt"])
            hrb_my_m = gb_my_m / np.maximum(1e-9, 1.0 - base_sep_my["matched_boot"])
            hrb_me_m = gb_me_m / np.maximum(1e-9, 1.0 - base_sep_me["matched_boot"])

            sep_results[vname][mname] = {
                "unmatched": {
                    "myth_gain": round(g_my_u, 6),
                    "mech_gain": round(g_me_u, 6),
                    "myth_minus_mech": summarize_exploratory(g_my_u - g_me_u, gb_my_u - gb_me_u),
                },
                "length_matched_10w_bins": {
                    "myth_gain": round(g_my_m, 6),
                    "mech_gain": round(g_me_m, 6),
                    "myth_minus_mech": summarize_exploratory(g_my_m - g_me_m, gb_my_m - gb_me_m),
                    "headroom_share_myth_minus_mech": summarize_exploratory(hr_my_m - hr_me_m, hrb_my_m - hrb_me_m),
                },
            }

            # Mode B: D3-a pooled-weights nested CV
            rp = eval_pooled_weights_nested_cv_d3a(
                aug_my, fc_my, F_my, dr_my, mask_my_unm, mask_my_mat,
                aug_me, fc_me, F_me, dr_me, mask_me_unm, mask_me_mat,
                seed=SEED_FUS + 50,
            )
            pg_my_u = rp["myth_unm_pt"] - base_pool["myth_unm_pt"]
            pg_me_u = rp["mech_unm_pt"] - base_pool["mech_unm_pt"]
            pgb_my_u = rp["myth_unm_boot"] - base_pool["myth_unm_boot"]
            pgb_me_u = rp["mech_unm_boot"] - base_pool["mech_unm_boot"]

            pg_my_m = rp["myth_mat_pt"] - base_pool["myth_mat_pt"]
            pg_me_m = rp["mech_mat_pt"] - base_pool["mech_mat_pt"]
            pgb_my_m = rp["myth_mat_boot"] - base_pool["myth_mat_boot"]
            pgb_me_m = rp["mech_mat_boot"] - base_pool["mech_mat_boot"]

            pl_my_unm_p[mname], pl_me_unm_p[mname] = pg_my_u, pg_me_u
            pl_my_mat_p[mname], pl_me_mat_p[mname] = pg_my_m, pg_me_m
            pl_my_unm_b[mname], pl_me_unm_b[mname] = pgb_my_u, pgb_me_u
            pl_my_mat_b[mname], pl_me_mat_b[mname] = pgb_my_m, pgb_me_m

            phr_my_m = pg_my_m / max(1e-9, 1.0 - base_pool["myth_mat_pt"])
            phr_me_m = pg_me_m / max(1e-9, 1.0 - base_pool["mech_mat_pt"])
            phrb_my_m = pgb_my_m / np.maximum(1e-9, 1.0 - base_pool["myth_mat_boot"])
            phrb_me_m = pgb_me_m / np.maximum(1e-9, 1.0 - base_pool["mech_mat_boot"])

            pool_results[vname][mname] = {
                "unmatched": {
                    "myth_gain": round(pg_my_u, 6),
                    "mech_gain": round(pg_me_u, 6),
                    "myth_minus_mech": summarize_exploratory(pg_my_u - pg_me_u, pgb_my_u - pgb_me_u),
                },
                "length_matched_10w_bins": {
                    "myth_gain": round(pg_my_m, 6),
                    "mech_gain": round(pg_me_m, 6),
                    "myth_minus_mech": summarize_exploratory(pg_my_m - pg_me_m, pgb_my_m - pgb_me_m),
                    "headroom_share_myth_minus_mech": summarize_exploratory(phr_my_m - phr_me_m, phrb_my_m - phrb_me_m),
                },
            }

        # Joint family-cluster bootstrap over 6 non-writer models mean (D3-b)
        def add_nw_mean(
            dest: Dict[str, Any],
            my_up: Dict[str, float], me_up: Dict[str, float],
            my_ub: Dict[str, np.ndarray], me_ub: Dict[str, np.ndarray],
            my_mp: Dict[str, float], me_mp: Dict[str, float],
            my_mb: Dict[str, np.ndarray], me_mb: Dict[str, np.ndarray],
            base_my_m_pt: float, base_me_m_pt: float,
            base_my_m_b: np.ndarray, base_me_m_b: np.ndarray,
        ) -> None:
            m_u_my = float(np.mean([my_up[m] for m in NON_WRITER_MODELS]))
            m_u_me = float(np.mean([me_up[m] for m in NON_WRITER_MODELS]))
            b_u_my = np.mean(np.stack([my_ub[m] for m in NON_WRITER_MODELS], axis=0), axis=0)
            b_u_me = np.mean(np.stack([me_ub[m] for m in NON_WRITER_MODELS], axis=0), axis=0)

            m_m_my = float(np.mean([my_mp[m] for m in NON_WRITER_MODELS]))
            m_m_me = float(np.mean([me_mp[m] for m in NON_WRITER_MODELS]))
            b_m_my = np.mean(np.stack([my_mb[m] for m in NON_WRITER_MODELS], axis=0), axis=0)
            b_m_me = np.mean(np.stack([me_mb[m] for m in NON_WRITER_MODELS], axis=0), axis=0)

            hr_my = m_m_my / max(1e-9, 1.0 - base_my_m_pt)
            hr_me = m_m_me / max(1e-9, 1.0 - base_me_m_pt)
            hrb_my = b_m_my / np.maximum(1e-9, 1.0 - base_my_m_b)
            hrb_me = b_m_me / np.maximum(1e-9, 1.0 - base_me_m_b)

            dest["NON_WRITER_6MODEL_MEAN"] = {
                "models": list(NON_WRITER_MODELS),
                "excluded_writer": WRITER_MODEL,
                "unmatched": {
                    "myth_mean_gain": round(m_u_my, 6),
                    "mech_mean_gain": round(m_u_me, 6),
                    "myth_minus_mech": summarize_exploratory(m_u_my - m_u_me, b_u_my - b_u_me),
                },
                "length_matched_10w_bins": {
                    "myth_mean_gain": round(m_m_my, 6),
                    "mech_mean_gain": round(m_m_me, 6),
                    "myth_minus_mech": summarize_exploratory(m_m_my - m_m_me, b_m_my - b_m_me),
                    "headroom_share_myth_minus_mech": summarize_exploratory(hr_my - hr_me, hrb_my - hrb_me),
                },
            }

        add_nw_mean(
            sep_results[vname], sep_my_unm_p, sep_me_unm_p, sep_my_unm_b, sep_me_unm_b,
            sep_my_mat_p, sep_me_mat_p, sep_my_mat_b, sep_me_mat_b,
            base_sep_my["matched_pt"], base_sep_me["matched_pt"],
            base_sep_my["matched_boot"], base_sep_me["matched_boot"],
        )
        add_nw_mean(
            pool_results[vname], pl_my_unm_p, pl_me_unm_p, pl_my_unm_b, pl_me_unm_b,
            pl_my_mat_p, pl_me_mat_p, pl_my_mat_b, pl_me_mat_b,
            base_pool["myth_mat_pt"], base_pool["mech_mat_pt"],
            base_pool["myth_mat_boot"], base_pool["mech_mat_boot"],
        )

    # -----------------------------------------------------------------------
    # MODE C: Family-Mean 10-Word-Bin Matched Intact-Family LOO (equal F_myth == F_mech)
    # -----------------------------------------------------------------------
    fam_wc_my = np.array([wc_my_raw[fc_my == f].mean() for f in range(F_my)], dtype=np.float64)
    fam_wc_me = np.array([wc_me_raw[fc_me == f].mean() for f in range(F_me)], dtype=np.float64)
    kf_my, kf_me, fam_bin_diag = match_10word_bins(
        np.arange(F_my, dtype=np.int64), np.round(fam_wc_my).astype(np.int32),
        np.arange(F_me, dtype=np.int64), np.round(fam_wc_me).astype(np.int32),
        seed=SEED_MATCH + 1, bin_width=10,
    )
    F_fm = len(kf_my)
    sub_idx_my = idx_my[np.isin(fc_my, kf_my)]
    sub_idx_me = idx_me[np.isin(fc_me, kf_me)]
    print(
        f"  FAMILY-MEAN MATCHED (10-word bins): F_each={F_fm} | "
        f"myth stories={len(sub_idx_my)} (mean wc={all_wcs[sub_idx_my].mean():.2f}) vs "
        f"mech stories={len(sub_idx_me)} (mean wc={all_wcs[sub_idx_me].mean():.2f})",
        flush=True,
    )
    ftx_my, fst_my, ffc_my, fF_my, fdr_my = prep_half(sub_idx_my, 21)
    ftx_me, fst_me, ffc_me, fF_me, fdr_me = prep_half(sub_idx_me, 22)
    fw25_my, _ = D2.build_25_word_only_sims(ftx_my, fst_my, ffc_my, fF_my)
    fw25_me, _ = D2.build_25_word_only_sims(ftx_me, fst_me, ffc_me, fF_me)
    fmask_my = np.ones(len(sub_idx_my), dtype=bool)
    fmask_me = np.ones(len(sub_idx_me), dtype=bool)
    fbase_pool = eval_pooled_weights_nested_cv_d3a(
        fw25_my, ffc_my, fF_my, fdr_my, fmask_my, fmask_my,
        fw25_me, ffc_me, fF_me, fdr_me, fmask_me, fmask_me,
        seed=SEED_FUS + 90,
    )
    fam_matched_results: Dict[str, Any] = {}
    for vname, mdict in views:
        fam_matched_results[vname] = {}
        f_my_p, f_me_p, f_my_b, f_me_b = {}, {}, {}, {}
        for mname, X_full in mdict.items():
            s_my = AP.eval_loro_from_gram(AP.centered_gram(X_full[sub_idx_my], center=True), ffc_my, fF_my)["sims"]
            s_me = AP.eval_loro_from_gram(AP.centered_gram(X_full[sub_idx_me], center=True), ffc_me, fF_me)["sims"]
            aug_my = dict(fw25_my); aug_my[f"MODEL_{mname}"] = s_my
            aug_me = dict(fw25_me); aug_me[f"MODEL_{mname}"] = s_me
            rp = eval_pooled_weights_nested_cv_d3a(
                aug_my, ffc_my, fF_my, fdr_my, fmask_my, fmask_my,
                aug_me, ffc_me, fF_me, fdr_me, fmask_me, fmask_me,
                seed=SEED_FUS + 90,
            )
            g_my = rp["myth_mat_pt"] - fbase_pool["myth_mat_pt"]
            g_me = rp["mech_mat_pt"] - fbase_pool["mech_mat_pt"]
            gb_my = rp["myth_mat_boot"] - fbase_pool["myth_mat_boot"]
            gb_me = rp["mech_mat_boot"] - fbase_pool["mech_mat_boot"]
            f_my_p[mname], f_me_p[mname] = g_my, g_me
            f_my_b[mname], f_me_b[mname] = gb_my, gb_me
            fam_matched_results[vname][mname] = {
                "myth_gain": round(g_my, 6),
                "mech_gain": round(g_me, 6),
                "myth_minus_mech": summarize_exploratory(g_my - g_me, gb_my - gb_me),
            }
        m_my = float(np.mean([f_my_p[m] for m in NON_WRITER_MODELS]))
        m_me = float(np.mean([f_me_p[m] for m in NON_WRITER_MODELS]))
        b_my = np.mean(np.stack([f_my_b[m] for m in NON_WRITER_MODELS], axis=0), axis=0)
        b_me = np.mean(np.stack([f_me_b[m] for m in NON_WRITER_MODELS], axis=0), axis=0)
        fam_matched_results[vname]["NON_WRITER_6MODEL_MEAN"] = {
            "models": list(NON_WRITER_MODELS),
            "myth_mean_gain": round(m_my, 6),
            "mech_mean_gain": round(m_me, 6),
            "myth_minus_mech": summarize_exploratory(m_my - m_me, b_my - b_me),
        }

    # Exploratory findings ONLY — strictly ZERO confirmatory verdict words (Author Choice 4)!
    ws_sep_u = sep_results["whole_story_mean_neutral256"]["NON_WRITER_6MODEL_MEAN"]["unmatched"]["myth_minus_mech"]
    ws_sep_m = sep_results["whole_story_mean_neutral256"]["NON_WRITER_6MODEL_MEAN"]["length_matched_10w_bins"]["myth_minus_mech"]
    ws_pl_u = pool_results["whole_story_mean_neutral256"]["NON_WRITER_6MODEL_MEAN"]["unmatched"]["myth_minus_mech"]
    ws_pl_m = pool_results["whole_story_mean_neutral256"]["NON_WRITER_6MODEL_MEAN"]["length_matched_10w_bins"]["myth_minus_mech"]
    ws_fm = fam_matched_results["whole_story_mean_neutral256"]["NON_WRITER_6MODEL_MEAN"]["myth_minus_mech"]
    b4_pl_m = pool_results["4beat_mean_neutral256"]["NON_WRITER_6MODEL_MEAN"]["length_matched_10w_bins"]["myth_minus_mech"]
    b4n_pl_m = pool_results["4beat_mean_native"]["NON_WRITER_6MODEL_MEAN"]["length_matched_10w_bins"]["myth_minus_mech"]

    findings = [
        f"Exploratory D3-e word-count audit on myth229_raw.jsonl (confirming referee's check): "
        f"raw myths mean={wc_my_raw.mean():.2f} (sd={wc_my_raw.std():.2f}, N={len(idx_my)}) vs "
        f"raw mechanisms mean={wc_me_raw.mean():.2f} (sd={wc_me_raw.std():.2f}, N={len(idx_me)}). "
        f"After seeded 10-word-bin story matching (n={len(mat_my_loc)}/class): "
        f"myths mean={wc_my_raw[mask_my_mat].mean():.2f} vs mechanisms mean={wc_me_raw[mask_me_mat].mean():.2f}.",
        f"Exploratory D3-e whole-story neutral-256 myth-minus-mechanism fusion-gain contrast (6 non-writer mean, excluding inkling2_mini): "
        f"separate-half CV unmatched={ws_sep_u['point']:+.4f} (CI9875 {ws_sep_u['ci9875']}) -> story-length-matched={ws_sep_m['point']:+.4f} (CI9875 {ws_sep_m['ci9875']}); "
        f"D3-a pooled-weights CV unmatched={ws_pl_u['point']:+.4f} (CI9875 {ws_pl_u['ci9875']}) -> story-length-matched={ws_pl_m['point']:+.4f} (CI9875 {ws_pl_m['ci9875']}); "
        f"family-mean length-matched intact-family LOO (F={F_fm}/class)={ws_fm['point']:+.4f} (CI9875 {ws_fm['ci9875']}).",
        f"Exploratory D3-e 4-beat read positions under D3-a pooled-weights story-length-matched (6 non-writer mean): "
        f"4-beat neutral-256={b4_pl_m['point']:+.4f} (CI9875 {b4_pl_m['ci9875']}), "
        f"4-beat native={b4n_pl_m['point']:+.4f} (CI9875 {b4n_pl_m['ci9875']}).",
    ]

    report = {
        "item": "133_deviation3_pilot_d3e_length_matched",
        "status": "EXPLORATORY_PILOT_ONLY_NO_CONFIRMATORY_VERDICTS",
        "pilot_phase_closed_per_d3f": True,
        "script_sha256": AP.sha256_file(Path(__file__).resolve()),
        "word_count_audit": {
            "raw_myth": wc_stats(wc_my_raw),
            "raw_mech": wc_stats(wc_me_raw),
            "story_matched_myth": wc_stats(wc_my_raw[mask_my_mat]),
            "story_matched_mech": wc_stats(wc_me_raw[mask_me_mat]),
            "story_10w_bin_counts": story_bin_diag,
            "family_mean_matched_n_fams_each": int(F_fm),
            "family_mean_matched_myth_wc": wc_stats(all_wcs[sub_idx_my]),
            "family_mean_matched_mech_wc": wc_stats(all_wcs[sub_idx_me]),
            "family_mean_10w_bin_counts": fam_bin_diag,
        },
        "word_only_25_baselines_headroom_d3c": {
            "separate_half_unmatched": {
                "myth": round(base_sep_my["unmatched_pt"], 6),
                "mech": round(base_sep_me["unmatched_pt"], 6),
                "abs_diff": round(abs(base_sep_my["unmatched_pt"] - base_sep_me["unmatched_pt"]), 6),
            },
            "separate_half_story_length_matched": {
                "myth": round(base_sep_my["matched_pt"], 6),
                "mech": round(base_sep_me["matched_pt"], 6),
                "abs_diff": round(abs(base_sep_my["matched_pt"] - base_sep_me["matched_pt"]), 6),
            },
            "d3a_pooled_weights_unmatched": {
                "myth": round(base_pool["myth_unm_pt"], 6),
                "mech": round(base_pool["mech_unm_pt"], 6),
                "abs_diff": round(abs(base_pool["myth_unm_pt"] - base_pool["mech_unm_pt"]), 6),
            },
            "d3a_pooled_weights_story_length_matched": {
                "myth": round(base_pool["myth_mat_pt"], 6),
                "mech": round(base_pool["mech_mat_pt"], 6),
                "abs_diff": round(abs(base_pool["myth_mat_pt"] - base_pool["mech_mat_pt"]), 6),
            },
            "d3a_pooled_weights_family_mean_matched": {
                "myth": round(fbase_pool["myth_mat_pt"], 6),
                "mech": round(fbase_pool["mech_mat_pt"], 6),
                "abs_diff": round(abs(fbase_pool["myth_mat_pt"] - fbase_pool["mech_mat_pt"]), 6),
            },
        },
        "mode_a_separate_half_cv_d2d_repeat": sep_results,
        "mode_b_d3a_pooled_weights_cv": pool_results,
        "mode_c_family_mean_matched_intact_loo": fam_matched_results,
        "elapsed_s": round(time.time() - t0, 2),
        "findings": findings,
    }
    tmp = args.out_json.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    os.replace(tmp, args.out_json)
    print(f"ITEM133_DEV3_D3E_DONE saved={args.out_json} elapsed={report['elapsed_s']}s", flush=True)
    for f in findings:
        print("  FINDING:", f, flush=True)


if __name__ == "__main__":
    main()
