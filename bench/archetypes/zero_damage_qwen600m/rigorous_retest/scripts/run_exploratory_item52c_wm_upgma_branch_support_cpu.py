r"""Exploratory Item 52c — UPGMA Branch Support (1,000 Eval-Passage Resamples, Fitted Maps Held Fixed) on World Myth Rule Visits (CPU Only).

STATUS: EXPLORATORY_UNREGISTERED (Referee Note Item 52c; CPU, low priority, no claim changes before HARD STOP review).

Protocol (Referee Note Item 52a–52e):
  - Inputs: World Myth structural rule-visit extraction from Spec 7d (`600` train -> `380` eval passages,
    `inkling2_mini` at loop-exit rule visits `v5 / v17 / v29 / v41 / v47 / v47` across `15 / 30 / 50 / 70 / 85 / 90%`,
    exact same `k = 256` train-fitted PCA and exact same 2-fold train-CV Ridge fits as Spec 7d).
  - Parity check: Full-data `7x7` `R^2_frob` matrices and full-data UPGMA trees are asserted to match
    committed `exploratory_spec7d_rule_visit_sensitivity_report.json` and
    `exploratory_item50_kinship_hierarchical_clustering_report.json`.
  - Branch support (`52c`): Hold ALL `42` fitted Ridge maps (and train PCA projections) FIXED (zero refits).
    Resample the `380` eval passages with replacement `1,000` times per depth, recompute the exact resampled
    `7x7` symmetric distances `d_b(i, j) = 1 - 0.5 * (R^2_b(i -> j) + R^2_b(j -> i))`, rebuild the UPGMA
    (`average` linkage) tree on each resample, and report for every nontrivial clade (and the root split) of
    the full-data UPGMA tree the share of resamples containing it.
  - Pre-stated check (`52c`): `gemma4_31b` joins last (singleton branch at the root merge) in `>= 95%`
    of resamples at EACH of `50%, 70%, 85%, and 90%`.
  - Primary tree (`52b`): UPGMA (`average`); Ward is a sensitivity check only (`1 - mean R^2` is not guaranteed
    Euclidean). Join distances (`h`) and ultrametric half-height branch lengths (`h / 2`) are reported side by side (`52d`).
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import zlib

import numpy as np
from scipy.cluster.hierarchy import cophenet, linkage
from scipy.spatial.distance import squareform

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

ALL_7 = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b", "phi4_mini", "olmo3_7b")
ALL_DEPTHS = (15, 30, 50, 70, 85, 90)
GATED_DEPTHS = (50, 70, 85, 90)
RULE_VISITS = {15: 5, 30: 17, 50: 29, 70: 41, 85: 47, 90: 47}
K_DIM = 256
RIDGE_GRID = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _fit_ridge_fixed_map(Xtr: np.ndarray, Ytr: np.ndarray, Xev: np.ndarray, Yev: np.ndarray, tr_folds: np.ndarray, ev_gids: np.ndarray, n_ev_groups: int):
    """Exact Spec 7d 2-fold train-CV Ridge penalty selection -> refit on 600 train -> fixed eval predictions."""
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
            W = np.linalg.solve(Xc.T @ Xc + float(a) * np.eye(Xc.shape[1], dtype=np.float64), Xc.T @ Yc)
            oof[m_va] = (Xtr[m_va] - mx) @ W + my
        yc = Ytr - Ytr.mean(axis=0, keepdims=True)
        r2 = 1.0 - float(np.sum((Ytr - oof) ** 2)) / max(1e-12, float(np.sum(yc ** 2)))
        if r2 > best_r2:
            best_r2, best_a = r2, a

    mx = Xtr.mean(axis=0, keepdims=True)
    my = Ytr.mean(axis=0, keepdims=True)
    Xc = Xtr - mx
    Yc = Ytr - my
    W = np.linalg.solve(Xc.T @ Xc + float(best_a) * np.eye(Xc.shape[1], dtype=np.float64), Xc.T @ Yc)
    pred_ev = (Xev - mx) @ W + my

    # Exact per-eval-passage SSE (fixed map, no refits)
    sse_pt = np.sum((Yev - pred_ev) ** 2, axis=1)
    g_sse = np.bincount(ev_gids, weights=sse_pt, minlength=n_ev_groups).astype(np.float64)

    Yc_ev = Yev - Yev.mean(axis=0, keepdims=True)
    sst_pt = np.sum(Yc_ev ** 2, axis=1)
    g_sst_fixed_mean = np.bincount(ev_gids, weights=sst_pt, minlength=n_ev_groups).astype(np.float64)
    r2_full = 1.0 - float(g_sse.sum()) / max(1e-12, float(g_sst_fixed_mean.sum()))
    return {
        "alpha": float(best_a),
        "r2_frob": float(r2_full),
        "g_sse": g_sse,
        "g_sst_fixed_mean": g_sst_fixed_mean,
    }


def _decode_upgma_tree(dist: np.ndarray, models: tuple) -> dict:
    """Build UPGMA tree and return exact clades, merge join distances & half-height branch lengths, root split, and cophenetic r."""
    n = len(models)
    condensed = squareform(dist, checks=True)
    Z = linkage(condensed, method="average")
    coph_r, _ = cophenet(Z, condensed)

    clusters = {i: frozenset([models[i]]) for i in range(n)}
    heights = {i: 0.0 for i in range(n)}
    nontrivial_clades = set()
    merges = []

    for step_idx, row in enumerate(Z):
        c1, c2, h, sz = int(row[0]), int(row[1]), float(row[2]), int(row[3])
        cid = n + step_idx
        members = clusters[c1] | clusters[c2]
        clusters[cid] = members
        heights[cid] = h
        if 2 <= len(members) < n:
            nontrivial_clades.add(members)

        s1 = sorted(clusters[c1])
        s2 = sorted(clusters[c2])
        if s1 > s2:
            c1, c2 = c2, c1
            s1, s2 = s2, s1
        merges.append({
            "step": step_idx + 1,
            "left": s1,
            "right": s2,
            "clade": sorted(members),
            "join_distance_h": round(h, 5),
            "ultrametric_half_height_h_over_2": round(0.5 * h, 5),
            "left_branch_length_half_height": round(max(0.0, 0.5 * h - 0.5 * heights[c1]), 5),
            "right_branch_length_half_height": round(max(0.0, 0.5 * h - 0.5 * heights[c2]), 5),
            "size": sz,
        })

    top_left = sorted(clusters[int(Z[-1, 0])])
    top_right = sorted(clusters[int(Z[-1, 1])])
    top_split = tuple(tuple(x) for x in sorted([top_left, top_right], key=lambda lst: (len(lst), lst)))
    root_singletons = [b[0] for b in top_split if len(b) == 1]
    root_singleton = root_singletons[0] if len(root_singletons) == 1 else None

    return {
        "cophenetic_r": float(coph_r),
        "nontrivial_clades": nontrivial_clades,
        "top_split": top_split,
        "root_singleton": root_singleton,
        "root_join_distance": float(Z[-1, 2]),
        "root_half_height": 0.5 * float(Z[-1, 2]),
        "merges": merges,
    }


def _bootstrap_upgma_support(
    g_sse_mat: np.ndarray,      # (7, 7, G)
    g_npts: np.ndarray,         # (G,)
    g_ysum: np.ndarray,         # (7, G, K)
    g_ysq: np.ndarray,          # (7, G)
    g_sst_fixed: np.ndarray,    # (7, G)
    full_tree: dict,
    models: tuple,
    n_boot: int,
    seed: int,
    recenter_each_resample: bool = True,
) -> dict:
    """Resample the G=380 eval passages n_boot times (fixed maps), rebuild UPGMA, score clade & root-split support."""
    n = len(models)
    G = len(g_npts)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, size=(n_boot, G))
    W = np.zeros((n_boot, G), dtype=np.float64)
    np.add.at(W, (np.repeat(np.arange(n_boot), G), idx.ravel()), 1.0)  # (B, G)

    # Exact target SST per bootstrap draw (B, 7):
    # Either exact resampled-mean SST = sum_p ||y_p||^2 - N_B * ||ybar_B||^2 (primary)
    # or fixed full-eval-mean SST = W @ g_sst_fixed.T (sensitivity cross-check)
    if recenter_each_resample:
        N_pts_b = W @ g_npts  # (B,)
        ysq_b = W @ g_ysq.T   # (B, 7)
        sst_b = np.empty((n_boot, n), dtype=np.float64)
        for j in range(n):
            ysum_b_j = W @ g_ysum[j]  # (B, K)
            sst_b[:, j] = ysq_b[:, j] - np.sum(ysum_b_j ** 2, axis=1) / np.maximum(1.0, N_pts_b)
        sst_b = np.maximum(1e-12, sst_b)
    else:
        sst_b = np.maximum(1e-12, W @ g_sst_fixed.T)  # (B, 7)

    # Directed R^2_frob(i -> j) across all B resamples: (B, 7, 7)
    r2_b = np.ones((n_boot, n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            sse_ij = W @ g_sse_mat[i, j]  # (B,)
            r2_b[:, i, j] = 1.0 - sse_ij / sst_b[:, j]

    # Symmetric distance d_b(i, j) = 1 - 0.5 * (R^2(i->j) + R^2(j->i))
    dist_b = np.maximum(0.0, 1.0 - 0.5 * (r2_b + np.swapaxes(r2_b, 1, 2)))
    for i in range(n):
        dist_b[:, i, i] = 0.0

    full_clades = full_tree["nontrivial_clades"]
    full_top_split = full_tree["top_split"]
    clade_hits = {c: 0 for c in full_clades}
    all_clade_counter = Counter()
    top_split_counter = Counter()
    root_singleton_counter = Counter()
    gemma_last_count = 0
    same_top_split_count = 0
    exact_full_topology_count = 0
    coph_rs = np.empty(n_boot, dtype=np.float64)
    root_join_hs = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        tr = _decode_upgma_tree(dist_b[b], models)
        coph_rs[b] = tr["cophenetic_r"]
        root_join_hs[b] = tr["root_join_distance"]
        clades_b = tr["nontrivial_clades"]
        for c in full_clades:
            if c in clades_b:
                clade_hits[c] += 1
        for c in clades_b:
            all_clade_counter[tuple(sorted(c))] += 1
        top_split_counter[tr["top_split"]] += 1
        root_singleton_counter[tr["root_singleton"] or "NON_SINGLETON_SPLIT"] += 1
        if tr["root_singleton"] == "gemma4_31b":
            gemma_last_count += 1
        if tr["top_split"] == full_top_split:
            same_top_split_count += 1
        if clades_b == full_clades:
            exact_full_topology_count += 1

    # Order full-data clades by merge step (bottom-up) for clean reporting
    clade_support_rows = []
    for m in full_tree["merges"]:
        c_fs = frozenset(m["clade"])
        if len(c_fs) == n:
            continue
        cnt = clade_hits[c_fs]
        clade_support_rows.append({
            "merge_step": m["step"],
            "clade": m["clade"],
            "join_distance_h": m["join_distance_h"],
            "ultrametric_half_height_h_over_2": m["ultrametric_half_height_h_over_2"],
            "bootstrap_count": int(cnt),
            "bootstrap_support": round(cnt / float(n_boot), 4),
        })

    top_splits_top5 = [
        {"split": [list(s) for s in sp], "count": int(cnt), "share": round(cnt / float(n_boot), 4)}
        for sp, cnt in top_split_counter.most_common(5)
    ]
    top_alt_clades = [
        {"clade": list(cl_t), "in_full_tree": bool(frozenset(cl_t) in full_clades), "count": int(cnt), "share": round(cnt / float(n_boot), 4)}
        for cl_t, cnt in all_clade_counter.most_common(12)
    ]

    return {
        "n_boot": int(n_boot),
        "recenter_each_resample": bool(recenter_each_resample),
        "gemma4_31b_joins_last_count": int(gemma_last_count),
        "gemma4_31b_joins_last_share": round(gemma_last_count / float(n_boot), 4),
        "passes_ge_95pct_gemma_last": bool(gemma_last_count / float(n_boot) >= 0.95),
        "full_root_split_support": round(same_top_split_count / float(n_boot), 4),
        "exact_full_topology_support": round(exact_full_topology_count / float(n_boot), 4),
        "root_singleton_distribution": {k: round(v / float(n_boot), 4) for k, v in root_singleton_counter.most_common()},
        "top_level_splits_top5": top_splits_top5,
        "full_tree_clade_support": clade_support_rows,
        "top_clades_across_resamples": top_alt_clades,
        "root_join_distance_boot_mean_ci95": [
            round(float(np.mean(root_join_hs)), 5),
            round(float(np.percentile(root_join_hs, 2.5)), 5),
            round(float(np.percentile(root_join_hs, 97.5)), 5),
        ],
        "cophenetic_r_boot_mean_ci95": [
            round(float(np.mean(coph_rs)), 5),
            round(float(np.percentile(coph_rs, 2.5)), 5),
            round(float(np.percentile(coph_rs, 97.5)), 5),
        ],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "exploratory_item52c_wm_upgma_branch_support_report.json")
    args = ap.parse_args()

    import extract_and_align_code_lattice as cl  # noqa: E402
    import run_exploratory_spec7d_inkling_48visit_depth_map_mlx_cpu as s7d  # noqa: E402

    t0 = time.time()
    p_s7d = JPL_V4 / "exploratory_spec7d_rule_visit_sensitivity_report.json"
    p_i50 = JPL_V4 / "exploratory_item50_kinship_hierarchical_clustering_report.json"
    ref_s7d = json.loads(p_s7d.read_text()) if p_s7d.exists() else None
    ref_i50 = json.loads(p_i50.read_text()) if p_i50.exists() else None

    tr_rows, ev_rows, chosen_tr, ev_aligned, _meta = s7d.build_subset_manifest()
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
    assert n_ev_groups == 380, f"Expected 380 World Myth eval passages, got {n_ev_groups}"
    g_npts = np.bincount(ev_gids, minlength=n_ev_groups).astype(np.float64)

    ink_tr_48 = ink_d["tr_48"]
    ink_ev_48 = ink_d["ev_48"]
    assert ink_tr_48.shape[1] == len(tr_grps) and ink_ev_48.shape[1] == len(ev_grps)

    Z_ink_tr, Z_ink_ev = {}, {}
    for v in sorted(set(RULE_VISITS.values())):
        ztr, zev, _ = cl.pca_project(ink_tr_48[v].astype(np.float64), ink_ev_48[v].astype(np.float64), d_out=K_DIM)
        Z_ink_tr[v], Z_ink_ev[v] = ztr, zev

    raw_other = {m: np.load(E264_DIR / "cache" / f"raw_world_myth_{m}.npz") for m in ALL_7 if m != "inkling2_mini"}
    by_depth = {}
    gated_pass_all_4 = True

    for dep in ALL_DEPTHS:
        td = time.time()
        dk = f"depth_{dep}"
        v_ink = RULE_VISITS[dep]
        Z_tr = {"inkling2_mini": Z_ink_tr[v_ink]}
        Z_ev = {"inkling2_mini": Z_ink_ev[v_ink]}
        for m in ALL_7:
            if m == "inkling2_mini":
                continue
            Xtr = cl._slice_keep(raw_other[m][f"tr_pts_{dep}"], raw_other[m]["tr_cnt"], raw_other[m]["tr_ok"], tr_keep_full)
            Xev = cl._slice_keep(raw_other[m][f"ev_pts_{dep}"], raw_other[m]["ev_cnt"], raw_other[m]["ev_ok"], ev_keep_full)
            ztr, zev, _ = cl.pca_project(Xtr, Xev, d_out=K_DIM)
            Z_tr[m], Z_ev[m] = ztr, zev

        n = len(ALL_7)
        g_sse_mat = np.zeros((n, n, n_ev_groups), dtype=np.float64)
        g_sst_fixed = np.zeros((n, n_ev_groups), dtype=np.float64)
        g_ysum = np.zeros((n, n_ev_groups, K_DIM), dtype=np.float64)
        g_ysq = np.zeros((n, n_ev_groups), dtype=np.float64)
        r2_full = np.ones((n, n), dtype=np.float64)

        for j, mj in enumerate(ALL_7):
            Yev = Z_ev[mj]
            np.add.at(g_ysum[j], ev_gids, Yev)
            g_ysq[j] = np.bincount(ev_gids, weights=np.sum(Yev ** 2, axis=1), minlength=n_ev_groups)

        max_ref_r2_diff = 0.0
        for i, mi in enumerate(ALL_7):
            for j, mj in enumerate(ALL_7):
                if i == j:
                    continue
                fit = _fit_ridge_fixed_map(Z_tr[mi], Z_tr[mj], Z_ev[mi], Z_ev[mj], tr_folds, ev_gids, n_ev_groups)
                r2_full[i, j] = fit["r2_frob"]
                g_sse_mat[i, j] = fit["g_sse"]
                g_sst_fixed[j] = fit["g_sst_fixed_mean"]
                if ref_s7d is not None:
                    r_ref = float(ref_s7d["by_depth"][dk]["rule_loop_exit"]["part_3a_kinship"]["matrix_7x7_r2_frob"][mi][mj])
                    max_ref_r2_diff = max(max_ref_r2_diff, abs(fit["r2_frob"] - r_ref))

        assert max_ref_r2_diff < 2e-5, f"Spec 7d R2 parity drift at {dk}: {max_ref_r2_diff}"

        dist_full = np.maximum(0.0, 1.0 - 0.5 * (r2_full + r2_full.T))
        np.fill_diagonal(dist_full, 0.0)
        full_tree = _decode_upgma_tree(dist_full, ALL_7)

        if ref_i50 is not None:
            ref_u = ref_i50["world_myth_spec7d_rule_visits_primary"][dk]["upgma"]
            coph_diff = abs(full_tree["cophenetic_r"] - float(ref_u["cophenetic_r"]))
            assert coph_diff < 5e-5, f"Item 50 UPGMA cophenetic drift at {dk}: {coph_diff}"

        seed_b = _det_seed(f"item52c|wm_rule_upgma|{dk}")
        boot_primary = _bootstrap_upgma_support(
            g_sse_mat, g_npts, g_ysum, g_ysq, g_sst_fixed, full_tree, ALL_7,
            n_boot=args.n_boot, seed=seed_b, recenter_each_resample=True,
        )
        boot_fixed_mean = _bootstrap_upgma_support(
            g_sse_mat, g_npts, g_ysum, g_ysq, g_sst_fixed, full_tree, ALL_7,
            n_boot=args.n_boot, seed=seed_b, recenter_each_resample=False,
        )

        if dep in GATED_DEPTHS and not boot_primary["passes_ge_95pct_gemma_last"]:
            gated_pass_all_4 = False

        by_depth[dk] = {
            "depth_pct": dep,
            "inkling_rule_visit": int(v_ink),
            "spec7d_max_abs_r2_parity_diff": round(float(max_ref_r2_diff), 6),
            "full_data_upgma": {
                "cophenetic_r": round(full_tree["cophenetic_r"], 5),
                "top_level_split": [list(s) for s in full_tree["top_split"]],
                "root_singleton_joining_last": full_tree["root_singleton"],
                "root_join_distance_h": round(full_tree["root_join_distance"], 5),
                "root_ultrametric_half_height_h_over_2": round(full_tree["root_half_height"], 5),
                "merges": full_tree["merges"],
            },
            "bootstrap_1000_eval_passages_recentered_primary": boot_primary,
            "bootstrap_1000_eval_passages_fixed_mean_sensitivity": {
                "gemma4_31b_joins_last_share": boot_fixed_mean["gemma4_31b_joins_last_share"],
                "full_root_split_support": boot_fixed_mean["full_root_split_support"],
                "exact_full_topology_support": boot_fixed_mean["exact_full_topology_support"],
                "full_tree_clade_support": boot_fixed_mean["full_tree_clade_support"],
            },
            "elapsed_sec": round(time.time() - td, 2),
        }
        print(
            f"[ITEM52c d{dep:2d} v{v_ink:2d}] parity_diff={max_ref_r2_diff:.6f} | root_h={full_tree['root_join_distance']:.3f} "
            f"(h/2={full_tree['root_half_height']:.3f}) | gemma_last={boot_primary['gemma4_31b_joins_last_share']*100:.1f}% "
            f"(fixed_mean={boot_fixed_mean['gemma4_31b_joins_last_share']*100:.1f}%) | "
            f"exact_topo={boot_primary['exact_full_topology_support']*100:.1f}% | "
            f"clades={[r['bootstrap_support'] for r in boot_primary['full_tree_clade_support']]}",
            flush=True,
        )

    gated_shares = {f"depth_{d}": by_depth[f"depth_{d}"]["bootstrap_1000_eval_passages_recentered_primary"]["gemma4_31b_joins_last_share"] for d in GATED_DEPTHS}
    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "descriptive_only": True,
        "no_claim_changes_before_review": True,
        "test": "ITEM_52C_WM_RULE_VISITS_UPGMA_BRANCH_SUPPORT_1000_RESAMPLES",
        "primary_tree_note_52b": (
            "Average linkage (UPGMA) is the primary tree; Ward is a sensitivity check only, because Ward assumes "
            "Euclidean distances and d(i, j) = 1 - mean R^2 is not guaranteed to be Euclidean."
        ),
        "join_distance_vs_branch_length_note_52d": (
            "In UPGMA, merge join distance h equals the full inter-cluster average distance (e.g. 0.581, 0.696, 0.801, "
            "0.857 at 50-90%), while ultrametric Newick root-to-tip branch length equals h / 2 (0.291, 0.348, 0.401, 0.428)."
        ),
        "n_train_passages": len(uniq_tr),
        "n_eval_passages": n_ev_groups,
        "n_eval_points": len(ev_grps),
        "n_bootstrap_resamples": int(args.n_boot),
        "fitted_maps_held_fixed_no_refits": True,
        "pre_stated_check_52c": {
            "rule": "gemma4_31b joins last in >= 95% of 1,000 eval-passage resamples at each of 50, 70, 85, and 90%",
            "gemma4_31b_joins_last_share_50_70_85_90": gated_shares,
            "all_4_depths_ge_95pct": bool(gated_pass_all_4),
            "verdict": "PASSES_GE_95PCT_ALL_4_DEPTHS_50_TO_90" if gated_pass_all_4 else "FAILS_GE_95PCT_GATE",
        },
        "by_depth": by_depth,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2))
    print(f"\n[ITEM52c DONE] verdict={report['pre_stated_check_52c']['verdict']} | saved -> {args.out_json} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
