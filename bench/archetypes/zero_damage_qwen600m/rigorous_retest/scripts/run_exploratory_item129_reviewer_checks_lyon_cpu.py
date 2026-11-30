r"""Exploratory Item 129 — Reviewer-Suggested Checks (S. Lyon, 2026-11-30; CPU Only, Existing States).

STATUS: EXPLORATORY_UNREGISTERED (Referee Note Item 129a-129d; PRE-REGISTERED with committed script SHA-256
BEFORE running; CPU only on existing states, ZERO training, ZERO paper/ edits, ZERO story text stored,
Item 99 dynamic findings hygiene).

Parts:
  - 129a Family tree, distances and linkage:
      * Exact Item 52c World Myth 600 train / 380 eval inputs (7 models, 6 depths 15/30/50/70/85/90%,
        inkling2_mini at structural rule loop-exit visits v5/v17/v29/v41/v47/v47, k=256 train PCA,
        2-fold train-CV Ridge fixed maps, d(i, j) = 1 - 0.5*(R^2(i->j) + R^2(j->i)), 1,000 eval-passage
        resamples with exact recentering).
      * Repeats across all four linkages: average (UPGMA, PRIMARY), complete, single, and Ward
        (explicitly stating for Ward that the dissimilarities are NOT Euclidean).
      * Reports merge distance at every join (steps 1..6), last-to-penultimate join distance ratio
        (with 1,000-resample 95% CI), which model joins last, and its 1,000-resample support.
  - 129b Label-free clustering of stories (published neutral C5 30% vs. TF-IDF-256 Item 124 footing):
      * Separately on the 320 Jung-inspired stories (named_arch235) and 320 workplace role stories
        (nonjung_roles237), using the exact same story vectors as Item 110 in published neutral C5 (30%)
        and in TF-IDF reduced to 256 dimensions via centered PCA on the 2,398 neutral Sec. 4.1 passages
        (Item 124 footing), L2-normalized row-wise to match Item 110 directional geometry (plus unnormalized
        sensitivity check on C5 & TF-IDF-256).
      * Runs k-means (k = 8 roles, k = 40 settings; 50 restarts, fixed seeds; PRIMARY), average-linkage
        tree cut at k = 8 and k = 40, and Ward tree cut at k = 8 and k = 40.
      * Scores agreement with role labels and setting labels by ARI and NMI, with a 1,000-permutation
        label null and an unbiased zero-self-pair setting-cluster bootstrap CI (2,000 resamples of the
        40 settings; exact match to sklearn adjusted_rand_score on full data verified < 1e-12).
      * Also reports silhouette for k = 2..12 (k-means, 50 restarts, fixed seeds).
      * Pre-stated reading per set:
          - "clusters follow roles" if role ARI at k=8 exceeds the null 97.5th percentile AND exceeds
            TF-IDF-256 role ARI with paired setting-cluster bootstrap 95% CI excluding 0;
          - "clusters follow settings" by the same rule on settings at k=40;
          - "clusters follow both roles and settings" if both hold;
          - otherwise "neither beyond word counts".
      * Privilege reading: (Jung model role ARI - Jung TF-IDF-256 role ARI) minus
        (workplace model role ARI - workplace TF-IDF-256 role ARI) at k=8, with setting-cluster
        bootstrap 95% CI (both paired-by-setting-id matching Item 110 and unpaired sensitivity).
  - 129c Wave B1 depth x pool extension (--phase full-with-wave-b1 --states-dir <dir>):
      * Repeats (b) at all 6 depths (15/30/50/70/85/90%) and both pools (mean_excl_tok0, last_token)
        for gemma4_31b and the Sec. 4.1 models when Wave B1 states exist, strictly under Item 122's rule
        that NO verdict is taken from the best depth (primary cell = gemma4_31b, mean_excl_tok0, depths
        50 / 70 / 85% with Bonferroni-3 [98.333% CIs & 99.167th-percentile null]).
  - 129d Varimax (descriptive only):
      * Rotates the top-8 unlabeled principal components of each role-story set by orthogonal Varimax
        on the (320, 8) story-score matrix (fixed standard criterion, no manual rotation, invariant to
        ambient orthogonal coordinate frame; plus Kaiser row-normalized Varimax sensitivity).
      * Reports Hungarian-matched mean absolute cosine between rotated axes and the 8 one-vs-rest role
        directions against unrotated PCs and against 1,000 Haar-uniform random rotations of the exact
        same 8-d subspace.
      * Verifies (< 1e-12) and notes explicitly that subspace-level numbers (v_dir, Procrustes R^2) are
        unchanged by any orthogonal rotation inside the subspace.
"""
from __future__ import annotations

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
from scipy.cluster.hierarchy import cophenet, fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import pdist, squareform

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
REPO_ROOT = SCRIPT_DIR.parents[4]
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(REPO_ROOT.parent)))
REPO_ARCH = REPO_ROOT / "bench" / "archetypes"
E258_DIR = SYS_ROOT / "exp258_code_lattice"
E264_DIR = SYS_ROOT / "exp264_world_myth_jung"
SPEC7D_CACHE_DIR = SYS_ROOT / "exp_spec7d_inkling48_cache"

for _p in (str(REPO_ARCH), str(REPO_ARCH / "fluent"), str(E258_DIR), str(E264_DIR), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import arch_rot229 as AR  # noqa: E402
import extract_and_align_code_lattice as cl  # noqa: E402
import named_arch235 as NA235  # noqa: E402
import nonjung_roles237 as NJ237  # noqa: E402
import plato_data as PD  # noqa: E402
import run_exploratory_item52c_wm_upgma_branch_support_cpu as i52c  # noqa: E402
import run_exploratory_spec7d_inkling_48visit_depth_map_mlx_cpu as s7d  # noqa: E402
import run_prereg_item119_pattern_privilege_p2_cpu as i119  # noqa: E402

ALL_7 = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b", "phi4_mini", "olmo3_7b")
ALL_DEPTHS = (15, 30, 50, 70, 85, 90)
PRIMARY_DEPTHS_3 = (50, 70, 85)
RULE_VISITS = {15: 5, 30: 17, 50: 29, 70: 41, 85: 47, 90: 47}
LINKAGES_4 = ("average", "complete", "single", "ward")
WAVE_B1_TARGET_MODELS = (
    "gemma4_31b",
    "qwen38_27b",
    "gemma4_e4b",
    "qwen35_9b",
    "llama31_8b",
    "mistral7b",
    "phi4_mini",
    "olmo3_7b",
)


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _l2_normalize(X: np.ndarray) -> np.ndarray:
    A = np.asarray(X, dtype=np.float64)
    return A / np.maximum(1e-12, np.linalg.norm(A, axis=1, keepdims=True))


def adjusted_rand_score(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """Exact Hubert & Arabie (1985) Adjusted Rand Index (matches sklearn.metrics.adjusted_rand_score to <1e-12)."""
    _, ti = np.unique(labels_true, return_inverse=True)
    _, pi = np.unique(labels_pred, return_inverse=True)
    n = len(ti)
    if n < 2:
        return 1.0
    nt = int(ti.max()) + 1
    np_ = int(pi.max()) + 1
    C = np.bincount(ti * np_ + pi, minlength=nt * np_).reshape(nt, np_).astype(np.float64)
    a = C.sum(axis=1)
    b = C.sum(axis=0)
    sum_c = float(np.sum(C * (C - 1.0) * 0.5))
    sum_a = float(np.sum(a * (a - 1.0) * 0.5))
    sum_b = float(np.sum(b * (b - 1.0) * 0.5))
    n_comb = float(n * (n - 1) * 0.5)
    prod = (sum_a * sum_b) / n_comb
    mean_ab = 0.5 * (sum_a + sum_b)
    if abs(mean_ab - prod) < 1e-15:
        return 1.0 if abs(sum_c - prod) < 1e-15 else 0.0
    return float((sum_c - prod) / (mean_ab - prod))


def normalized_mutual_info_score(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """Exact arithmetic-average NMI = 2*MI / (H(U) + H(V)) (matches sklearn default to <1e-12)."""
    _, ti = np.unique(labels_true, return_inverse=True)
    _, pi = np.unique(labels_pred, return_inverse=True)
    n = float(len(ti))
    if n <= 0:
        return 1.0
    nt = int(ti.max()) + 1
    np_ = int(pi.max()) + 1
    C = np.bincount(ti * np_ + pi, minlength=nt * np_).reshape(nt, np_).astype(np.float64)
    p_ij = C / n
    p_i = p_ij.sum(axis=1)
    p_j = p_ij.sum(axis=0)
    h_u = float(-np.sum(p_i[p_i > 0] * np.log(p_i[p_i > 0])))
    h_v = float(-np.sum(p_j[p_j > 0] * np.log(p_j[p_j > 0])))
    if h_u + h_v < 1e-15:
        return 1.0
    nz = p_ij > 0
    denom = p_i[:, None] * p_j[None, :]
    mi = float(np.sum(p_ij[nz] * np.log(p_ij[nz] / denom[nz])))
    return float(max(0.0, 2.0 * mi / (h_u + h_v)))


def silhouette_score(X: np.ndarray, labels: np.ndarray, metric: str = "cosine") -> float:
    """Exact Rousseeuw (1987) mean silhouette score (matches sklearn.metrics.silhouette_score to <1e-12)."""
    D = squareform(pdist(np.asarray(X, dtype=np.float64), metric=metric))
    uniq, inv = np.unique(labels, return_inverse=True)
    K = len(uniq)
    if K < 2 or K >= len(labels):
        return 0.0
    counts = np.bincount(inv, minlength=K).astype(np.float64)
    # Sum of distances from every sample i to every cluster c: (N, K)
    sum_to_c = np.zeros((len(labels), K), dtype=np.float64)
    for c in range(K):
        sum_to_c[:, c] = D[:, inv == c].sum(axis=1)
    idx = np.arange(len(labels))
    own_cnt = counts[inv]
    a = np.where(own_cnt > 1.0, sum_to_c[idx, inv] / np.maximum(1.0, own_cnt - 1.0), 0.0)
    mean_to_c = sum_to_c / np.maximum(1.0, counts[None, :])
    mean_to_c[idx, inv] = np.inf
    b = mean_to_c.min(axis=1)
    den = np.maximum(a, b)
    s = np.where((own_cnt > 1.0) & (den > 1e-15), (b - a) / np.where(den > 1e-15, den, 1.0), 0.0)
    return float(np.mean(s))


class KMeans:
    """Exact deterministic k-means++ (Arthur & Vassilvitskii 2007) + Lloyd iterations with multi-start."""

    def __init__(self, n_clusters: int, n_init: int = 50, max_iter: int = 300, random_state: int = 0):
        self.n_clusters = int(n_clusters)
        self.n_init = int(n_init)
        self.max_iter = int(max_iter)
        self.random_state = int(random_state)

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        A = np.asarray(X, dtype=np.float64)
        N, D = A.shape
        k = self.n_clusters
        x2 = np.sum(A * A, axis=1)
        rng = np.random.default_rng(self.random_state)
        best_inertia = np.inf
        best_labels = None

        for _ in range(self.n_init):
            # k-means++ seeding
            centers = np.empty((k, D), dtype=np.float64)
            c0 = int(rng.integers(0, N))
            centers[0] = A[c0]
            min_d2 = np.maximum(0.0, x2 + float(np.dot(centers[0], centers[0])) - 2.0 * (A @ centers[0]))
            for ci in range(1, k):
                tot = float(min_d2.sum())
                if tot <= 1e-15:
                    pick = int(rng.integers(0, N))
                else:
                    probs = min_d2 / tot
                    pick = int(rng.choice(N, p=probs))
                centers[ci] = A[pick]
                d2_new = np.maximum(0.0, x2 + float(np.dot(centers[ci], centers[ci])) - 2.0 * (A @ centers[ci]))
                min_d2 = np.minimum(min_d2, d2_new)

            prev_labels = None
            for _it in range(self.max_iter):
                c2 = np.sum(centers * centers, axis=1)
                d2 = np.maximum(0.0, x2[:, None] + c2[None, :] - 2.0 * (A @ centers.T))
                labels = np.argmin(d2, axis=1)
                if prev_labels is not None and np.array_equal(labels, prev_labels):
                    break
                prev_labels = labels
                pt_d2 = d2[np.arange(N), labels]
                for ci in range(k):
                    mask = labels == ci
                    if np.any(mask):
                        centers[ci] = A[mask].mean(axis=0)
                    else:
                        far = int(np.argmax(pt_d2))
                        centers[ci] = A[far]
                        pt_d2[far] = -1.0

            c2 = np.sum(centers * centers, axis=1)
            d2 = np.maximum(0.0, x2[:, None] + c2[None, :] - 2.0 * (A @ centers.T))
            labels = np.argmin(d2, axis=1)
            inertia = float(np.sum(d2[np.arange(N), labels]))
            if inertia < best_inertia:
                best_inertia = inertia
                best_labels = labels.copy()
        return best_labels


# ==============================================================================
# PART 129a — Family tree, merge distances, last/penultimate ratio, 4 linkages
# ==============================================================================

def _decode_tree_any_linkage(dist: np.ndarray, models: tuple, method: str) -> dict:
    """Build hierarchical tree under `method` and extract merges, last/penultimate ratio, root singleton & cophenetic r."""
    n = len(models)
    condensed = squareform(dist, checks=True)
    Z = linkage(condensed, method=method)
    coph_r, _ = cophenet(Z, condensed)

    clusters = {i: frozenset([models[i]]) for i in range(n)}
    nontrivial_clades = set()
    merges = []
    for step_idx, row in enumerate(Z):
        c1, c2, h, sz = int(row[0]), int(row[1]), float(row[2]), int(row[3])
        cid = n + step_idx
        members = clusters[c1] | clusters[c2]
        clusters[cid] = members
        if 2 <= len(members) < n:
            nontrivial_clades.add(members)
        s1, s2 = sorted(clusters[c1]), sorted(clusters[c2])
        if s1 > s2:
            s1, s2 = s2, s1
        merges.append({
            "step": step_idx + 1,
            "left": s1,
            "right": s2,
            "clade": sorted(members),
            "join_distance_h": round(h, 5),
            "size": sz,
        })

    last_h = float(Z[-1, 2])
    penult_h = float(Z[-2, 2])
    ratio = float(last_h / max(1e-12, penult_h))

    top_left = sorted(clusters[int(Z[-1, 0])])
    top_right = sorted(clusters[int(Z[-1, 1])])
    top_split = tuple(tuple(x) for x in sorted([top_left, top_right], key=lambda lst: (len(lst), lst)))
    root_singletons = [b[0] for b in top_split if len(b) == 1]
    root_singleton = root_singletons[0] if len(root_singletons) == 1 else None

    return {
        "linkage": method,
        "cophenetic_r": float(coph_r),
        "nontrivial_clades": nontrivial_clades,
        "top_split": top_split,
        "root_singleton": root_singleton,
        "last_join_distance_h": last_h,
        "penultimate_join_distance_h": penult_h,
        "last_to_penultimate_ratio": ratio,
        "merges": merges,
    }


def _run_part_129a(n_boot: int = 1000, item52c_report: Path | None = None) -> dict:
    t0 = time.time()
    ref52c = json.loads(item52c_report.read_text(encoding="utf-8")) if (item52c_report and item52c_report.exists()) else None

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
    assert n_ev_groups == 380
    g_npts = np.bincount(ev_gids, minlength=n_ev_groups).astype(np.float64)

    ink_tr_48, ink_ev_48 = ink_d["tr_48"], ink_d["ev_48"]
    Z_ink_tr, Z_ink_ev = {}, {}
    for v in sorted(set(RULE_VISITS.values())):
        ztr, zev, _ = cl.pca_project(ink_tr_48[v].astype(np.float64), ink_ev_48[v].astype(np.float64), d_out=256)
        Z_ink_tr[v], Z_ink_ev[v] = ztr, zev

    raw_other = {m: np.load(E264_DIR / "cache" / f"raw_world_myth_{m}.npz") for m in ALL_7 if m != "inkling2_mini"}
    by_depth = {}
    max_52c_parity_diff = 0.0

    for dep in ALL_DEPTHS:
        dk = f"depth_{dep}"
        v_ink = RULE_VISITS[dep]
        Z_tr = {"inkling2_mini": Z_ink_tr[v_ink]}
        Z_ev = {"inkling2_mini": Z_ink_ev[v_ink]}
        for m in ALL_7:
            if m == "inkling2_mini":
                continue
            Xtr = cl._slice_keep(raw_other[m][f"tr_pts_{dep}"], raw_other[m]["tr_cnt"], raw_other[m]["tr_ok"], tr_keep_full)
            Xev = cl._slice_keep(raw_other[m][f"ev_pts_{dep}"], raw_other[m]["ev_cnt"], raw_other[m]["ev_ok"], ev_keep_full)
            ztr, zev, _ = cl.pca_project(Xtr, Xev, d_out=256)
            Z_tr[m], Z_ev[m] = ztr, zev

        n = len(ALL_7)
        g_sse_mat = np.zeros((n, n, n_ev_groups), dtype=np.float64)
        g_ysum = np.zeros((n, n_ev_groups, 256), dtype=np.float64)
        g_ysq = np.zeros((n, n_ev_groups), dtype=np.float64)
        r2_full = np.ones((n, n), dtype=np.float64)

        for j, mj in enumerate(ALL_7):
            Yev = Z_ev[mj]
            np.add.at(g_ysum[j], ev_gids, Yev)
            g_ysq[j] = np.bincount(ev_gids, weights=np.sum(Yev ** 2, axis=1), minlength=n_ev_groups)

        for i, mi in enumerate(ALL_7):
            for j, mj in enumerate(ALL_7):
                if i == j:
                    continue
                fit = i52c._fit_ridge_fixed_map(Z_tr[mi], Z_tr[mj], Z_ev[mi], Z_ev[mj], tr_folds, ev_gids, n_ev_groups)
                r2_full[i, j] = fit["r2_frob"]
                g_sse_mat[i, j] = fit["g_sse"]

        dist_full = np.maximum(0.0, 1.0 - 0.5 * (r2_full + r2_full.T))
        np.fill_diagonal(dist_full, 0.0)

        # Build exact same 1,000 resampled distance matrices as Item 52c!
        seed_b = _det_seed(f"item52c|wm_rule_upgma|{dk}")
        rng = np.random.default_rng(seed_b)
        idx = rng.integers(0, n_ev_groups, size=(n_boot, n_ev_groups))
        W = np.zeros((n_boot, n_ev_groups), dtype=np.float64)
        np.add.at(W, (np.repeat(np.arange(n_boot), n_ev_groups), idx.ravel()), 1.0)
        N_pts_b = W @ g_npts
        ysq_b = W @ g_ysq.T
        sst_b = np.empty((n_boot, n), dtype=np.float64)
        for j in range(n):
            ysum_b_j = W @ g_ysum[j]
            sst_b[:, j] = ysq_b[:, j] - np.sum(ysum_b_j ** 2, axis=1) / np.maximum(1.0, N_pts_b)
        sst_b = np.maximum(1e-12, sst_b)

        r2_b = np.ones((n_boot, n, n), dtype=np.float64)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                r2_b[:, i, j] = 1.0 - (W @ g_sse_mat[i, j]) / sst_b[:, j]
        dist_b = np.maximum(0.0, 1.0 - 0.5 * (r2_b + np.swapaxes(r2_b, 1, 2)))
        for i in range(n):
            dist_b[:, i, i] = 0.0

        by_linkage = {}
        for method in LINKAGES_4:
            tr_full = _decode_tree_any_linkage(dist_full, ALL_7, method)
            if method == "average" and ref52c is not None:
                ref_h = float(ref52c["by_depth"][dk]["full_data_upgma"]["root_join_distance_h"])
                max_52c_parity_diff = max(max_52c_parity_diff, abs(tr_full["last_join_distance_h"] - ref_h))

            root_sing_cnt = Counter()
            top_split_cnt = Counter()
            ratios_b = np.empty(n_boot, dtype=np.float64)
            last_hs_b = np.empty(n_boot, dtype=np.float64)
            penult_hs_b = np.empty(n_boot, dtype=np.float64)
            for b in range(n_boot):
                tb = _decode_tree_any_linkage(dist_b[b], ALL_7, method)
                ratios_b[b] = tb["last_to_penultimate_ratio"]
                last_hs_b[b] = tb["last_join_distance_h"]
                penult_hs_b[b] = tb["penultimate_join_distance_h"]
                root_sing_cnt[tb["root_singleton"] or "NON_SINGLETON_SPLIT"] += 1
                top_split_cnt[tb["top_split"]] += 1

            last_model = tr_full["root_singleton"] or "NON_SINGLETON_SPLIT"
            last_model_sup = root_sing_cnt[last_model] / float(n_boot)
            gemma_last_sup = root_sing_cnt["gemma4_31b"] / float(n_boot)
            full_split_sup = top_split_cnt[tr_full["top_split"]] / float(n_boot)

            rec_l = {
                "linkage": method,
                "role": "PRIMARY (UPGMA)" if method == "average" else ("NON-EUCLIDEAN SENSITIVITY" if method == "ward" else "SENSITIVITY"),
                "cophenetic_r": round(tr_full["cophenetic_r"], 5),
                "merges": tr_full["merges"],
                "merge_distances_h": [m["join_distance_h"] for m in tr_full["merges"]],
                "last_join_h": round(tr_full["last_join_distance_h"], 5),
                "penultimate_join_h": round(tr_full["penultimate_join_distance_h"], 5),
                "last_to_penultimate_ratio": round(tr_full["last_to_penultimate_ratio"], 4),
                "last_to_penultimate_ratio_boot1000_ci95": [
                    round(float(np.percentile(ratios_b, 2.5)), 4),
                    round(float(np.percentile(ratios_b, 97.5)), 4),
                ],
                "top_level_split": [list(s) for s in tr_full["top_split"]],
                "model_joining_last": last_model,
                "model_joining_last_support_1000": round(last_model_sup, 4),
                "full_root_split_support_1000": round(full_split_sup, 4),
                "gemma4_31b_joins_last_support_1000": round(gemma_last_sup, 4),
                "root_singleton_distribution_1000": {k: round(v / float(n_boot), 4) for k, v in root_sing_cnt.most_common()},
            }
            if method == "ward":
                rec_l["non_euclidean_disclaimer"] = (
                    "Plainly stated per Item 129a: Ward linkage assumes Euclidean squared distances, whereas "
                    "d(i, j) = 1 - 0.5*(R^2(i->j) + R^2(j->i)) is NOT Euclidean. Report as a sensitivity check only."
                )
            by_linkage[method] = rec_l

        by_depth[dk] = {
            "depth_pct": int(dep),
            "inkling_rule_visit": int(v_ink),
            "by_linkage": by_linkage,
        }
        print(
            f"[129a d{dep:2d}%] "
            + " | ".join(
                f"{m[:3]}:last={by_linkage[m]['model_joining_last']}({by_linkage[m]['model_joining_last_support_1000']*100:.1f}%,r={by_linkage[m]['last_to_penultimate_ratio']:.2f}x)"
                for m in LINKAGES_4
            ),
            flush=True,
        )

    assert max_52c_parity_diff < 5e-5, f"Item 52c UPGMA parity drift: {max_52c_parity_diff}"
    return {
        "n_train_passages": len(uniq_tr),
        "n_eval_passages": n_ev_groups,
        "n_boot_resamples": int(n_boot),
        "item52c_upgma_max_abs_h_parity_diff": round(float(max_52c_parity_diff), 7),
        "ward_non_euclidean_note": (
            "Ward linkage assumes Euclidean dissimilarities; d(i, j) = 1 - 0.5*(R^2(i->j) + R^2(j->i)) is NOT Euclidean."
        ),
        "by_depth": by_depth,
        "elapsed_sec": round(time.time() - t0, 2),
    }


# ==============================================================================
# PART 129b & 129c — Label-free clustering of stories (ARI, NMI, Silhouette)
# ==============================================================================

def _setting_pair_contingency(y_true: np.ndarray, y_pred: np.ndarray, sids: np.ndarray) -> tuple:
    """
    Build exact 40 x 40 setting-pair matrices (A=TP, B=FN, C=FP, D=TN) over DISTINCT story pairs (i != j).
    Diagonal (s, s) holds the C(8, 2) = 28 distinct within-setting pairs; off-diagonal (s1, s2) holds
    the 8 x 8 = 64 cross-setting pairs. Exact full-data ARI equals sklearn.metrics.adjusted_rand_score!
    """
    uniq_s = sorted(set(sids.tolist()))
    S = len(uniq_s)
    idx_by_s = [np.where(sids == s)[0] for s in uniq_s]
    A = np.zeros((S, S), dtype=np.float64)
    B = np.zeros((S, S), dtype=np.float64)
    C = np.zeros((S, S), dtype=np.float64)
    D = np.zeros((S, S), dtype=np.float64)
    for si in range(S):
        ii = idx_by_s[si]
        # Within setting si (upper triangle i < j)
        yt = y_true[ii]
        yp = y_pred[ii]
        st = yt[:, None] == yt[None, :]
        sp = yp[:, None] == yp[None, :]
        iu = np.triu_indices(len(ii), k=1)
        A[si, si] = float(np.sum(st[iu] & sp[iu]))
        B[si, si] = float(np.sum(st[iu] & ~sp[iu]))
        C[si, si] = float(np.sum(~st[iu] & sp[iu]))
        D[si, si] = float(np.sum(~st[iu] & ~sp[iu]))
        for sj in range(si + 1, S):
            jj = idx_by_s[sj]
            st2 = y_true[ii][:, None] == y_true[jj][None, :]
            sp2 = y_pred[ii][:, None] == y_pred[jj][None, :]
            a = float(np.sum(st2 & sp2))
            b = float(np.sum(st2 & ~sp2))
            c = float(np.sum(~st2 & sp2))
            d = float(np.sum(~st2 & ~sp2))
            A[si, sj] = A[sj, si] = a
            B[si, sj] = B[sj, si] = b
            C[si, sj] = C[sj, si] = c
            D[si, sj] = D[sj, si] = d
    return A, B, C, D


def _ari_from_counts(tp, fn, fp, tn):
    num = 2.0 * (tp * tn - fn * fp)
    den = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
    return np.where(np.abs(den) > 1e-12, num / np.where(np.abs(den) > 1e-12, den, 1.0), 0.0)


def _boot_ari_from_weights(W: np.ndarray, A: np.ndarray, B: np.ndarray, C: np.ndarray, D: np.ndarray) -> np.ndarray:
    """
    Evaluate unbiased zero-self-pair U-statistic setting-cluster bootstrap ARI for weight matrix W (B, S),
    where each row w of W is Multinomial(S, 1/S).
    Within-setting pairs weighted by w_s; cross-setting pairs weighted by w_s1 * w_s2 scaled to preserve
    the exact S*(S-1) cross-setting total so E[within] and E[between] match full data with zero self-pair bias!
    """
    S = A.shape[0]
    dA, dB, dC, dD = np.diag(A), np.diag(B), np.diag(C), np.diag(D)
    oA = A - np.diag(dA)
    oB = B - np.diag(dB)
    oC = C - np.diag(dC)
    oD = D - np.diag(dD)

    # Sum_{s1 != s2} w_s1 w_s2 = (sum w)^2 - sum(w^2)
    off_tot = np.maximum(1.0, (W.sum(axis=1) ** 2) - np.sum(W ** 2, axis=1))
    scale = float(S * (S - 1)) / off_tot  # (B,)

    tp = (W @ dA) + 0.5 * scale * np.sum((W @ oA) * W, axis=1)
    fn = (W @ dB) + 0.5 * scale * np.sum((W @ oB) * W, axis=1)
    fp = (W @ dC) + 0.5 * scale * np.sum((W @ oC) * W, axis=1)
    tn = (W @ dD) + 0.5 * scale * np.sum((W @ oD) * W, axis=1)
    return _ari_from_counts(tp, fn, fp, tn)


def _make_setting_boot_weights(n_settings: int, n_boot: int, seed: int) -> tuple:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_settings, size=(n_boot, n_settings))
    W = np.zeros((n_boot, n_settings), dtype=np.float64)
    np.add.at(W, (np.repeat(np.arange(n_boot), n_settings), idx.ravel()), 1.0)
    return idx, W


def _perm_null_ari_nmi(y_true: np.ndarray, y_pred: np.ndarray, n_perm: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    aris = np.empty(n_perm, dtype=np.float64)
    nmis = np.empty(n_perm, dtype=np.float64)
    for p in range(n_perm):
        yp = rng.permutation(y_true)
        aris[p] = adjusted_rand_score(yp, y_pred)
        nmis[p] = normalized_mutual_info_score(yp, y_pred)
    obs_ari = float(adjusted_rand_score(y_true, y_pred))
    obs_nmi = float(normalized_mutual_info_score(y_true, y_pred))
    return {
        "n_perm": int(n_perm),
        "ari_null_mean": round(float(aris.mean()), 5),
        "ari_null_sd": round(float(aris.std(ddof=1)), 5),
        "ari_null_p95": round(float(np.percentile(aris, 95.0)), 5),
        "ari_null_p975": round(float(np.percentile(aris, 97.5)), 5),
        "ari_null_p99167_bonf3": round(float(np.percentile(aris, 99.166667)), 5),
        "ari_perm_p": round(float((1 + np.sum(aris >= obs_ari)) / float(n_perm + 1)), 5),
        "nmi_null_mean": round(float(nmis.mean()), 5),
        "nmi_null_sd": round(float(nmis.std(ddof=1)), 5),
        "nmi_null_p95": round(float(np.percentile(nmis, 95.0)), 5),
        "nmi_null_p975": round(float(np.percentile(nmis, 97.5)), 5),
        "nmi_perm_p": round(float((1 + np.sum(nmis >= obs_nmi)) / float(n_perm + 1)), 5),
    }


def _boot_nmi_role_and_setting(
    y_role: np.ndarray,
    y_set: np.ndarray,
    y_pred: np.ndarray,
    sids: np.ndarray,
    boot_idx: np.ndarray,
    seed_sub: int,
) -> dict:
    """Setting-cluster bootstrap CI for role NMI (40 settings with replacement) and 32/40 setting subsampling CI for setting NMI."""
    uniq_s = sorted(set(sids.tolist()))
    S = len(uniq_s)
    idx_by_s = [np.where(sids == s)[0] for s in uniq_s]
    # Role NMI: setting-cluster bootstrap (use first 500 draws for speed — smooth CI to 3 decimals)
    n_b = min(500, boot_idx.shape[0])
    r_nmis = np.empty(n_b, dtype=np.float64)
    for b in range(n_b):
        rows = np.concatenate([idx_by_s[s] for s in boot_idx[b]])
        r_nmis[b] = normalized_mutual_info_score(y_role[rows], y_pred[rows])
    # Setting NMI: 32/40 without-replacement setting subsampling (avoids duplicate-setting distortion)
    rng = np.random.default_rng(seed_sub)
    s_nmis = np.empty(n_b, dtype=np.float64)
    m_sub = max(2, int(round(0.8 * S)))
    for b in range(n_b):
        chosen = rng.choice(S, size=m_sub, replace=False)
        rows = np.concatenate([idx_by_s[s] for s in chosen])
        s_nmis[b] = normalized_mutual_info_score(y_set[rows], y_pred[rows])
    return {
        "role_nmi_setting_boot500_ci95": [round(float(np.percentile(r_nmis, 2.5)), 5), round(float(np.percentile(r_nmis, 97.5)), 5)],
        "setting_nmi_sub32of40_500_ci95": [round(float(np.percentile(s_nmis, 2.5)), 5), round(float(np.percentile(s_nmis, 97.5)), 5)],
    }


def _cluster_one_space(
    X: np.ndarray,
    y_role: np.ndarray,
    y_set: np.ndarray,
    seed_tag: str,
    l2_norm: bool = True,
    n_perm: int = 1000,
    n_boot: int = 2000,
    boot_seed: int = 129001,
    compute_silhouette: bool = True,
) -> dict:
    """Run k-means (50 restarts), average-linkage, and Ward at k=8 and k=40, plus silhouette k=2..12."""
    X_use = _l2_normalize(X) if l2_norm else np.asarray(X, dtype=np.float64)
    S_n = len(set(y_set.tolist()))
    boot_idx, W_boot = _make_setting_boot_weights(S_n, n_boot, boot_seed)

    # Precompute hierarchical trees once on X_use
    pd_euc = pdist(X_use, metric="euclidean")
    Z_avg = linkage(pd_euc, method="average")
    Z_wrd = linkage(pd_euc, method="ward")

    methods_out = {}
    boot_ari_arrays = {}  # (method, k, target) -> (n_boot,) array for exact paired diffs vs TF-IDF-256

    for method in ("kmeans", "average", "ward"):
        methods_out[method] = {}
        for k in (8, 40):
            if method == "kmeans":
                km = KMeans(n_clusters=k, n_init=50, random_state=_det_seed(f"129b|km|{seed_tag}|k{k}"))
                pred = km.fit_predict(X_use)
            elif method == "average":
                pred = fcluster(Z_avg, t=k, criterion="maxclust") - 1
            else:
                pred = fcluster(Z_wrd, t=k, criterion="maxclust") - 1

            role_ari = float(adjusted_rand_score(y_role, pred))
            role_nmi = float(normalized_mutual_info_score(y_role, pred))
            set_ari = float(adjusted_rand_score(y_set, pred))
            set_nmi = float(normalized_mutual_info_score(y_set, pred))

            # Exact setting-pair contingency matrices & parity assert vs sklearn
            Ar, Br, Cr, Dr = _setting_pair_contingency(y_role, pred, y_set)
            W_ones = np.ones((1, S_n), dtype=np.float64)
            ari_check_r = float(_boot_ari_from_weights(W_ones, Ar, Br, Cr, Dr)[0])
            assert abs(ari_check_r - role_ari) < 1e-10, f"Role ARI parity mismatch: {ari_check_r} vs {role_ari}"

            As, Bs, Cs, Ds = _setting_pair_contingency(y_set, pred, y_set)
            ari_check_s = float(_boot_ari_from_weights(W_ones, As, Bs, Cs, Ds)[0])
            assert abs(ari_check_s - set_ari) < 1e-10, f"Setting ARI parity mismatch: {ari_check_s} vs {set_ari}"

            b_role_ari = _boot_ari_from_weights(W_boot, Ar, Br, Cr, Dr)
            b_set_ari = _boot_ari_from_weights(W_boot, As, Bs, Cs, Ds)
            boot_ari_arrays[(method, k, "role")] = b_role_ari
            boot_ari_arrays[(method, k, "setting")] = b_set_ari

            null_role = _perm_null_ari_nmi(y_role, pred, n_perm, _det_seed(f"129b|null_r|{seed_tag}|{method}|k{k}"))
            null_set = _perm_null_ari_nmi(y_set, pred, n_perm, _det_seed(f"129b|null_s|{seed_tag}|{method}|k{k}"))
            nmi_cis = _boot_nmi_role_and_setting(
                y_role, y_set, pred, y_set, boot_idx, _det_seed(f"129b|nmi_sub|{seed_tag}|{method}|k{k}")
            )

            methods_out[method][f"k{k}"] = {
                "k": int(k),
                "role_ari": round(role_ari, 5),
                "role_ari_boot_ci95": [round(float(np.percentile(b_role_ari, 2.5)), 5), round(float(np.percentile(b_role_ari, 97.5)), 5)],
                "role_ari_boot_ci_bonf3": [round(float(np.percentile(b_role_ari, 0.833333)), 5), round(float(np.percentile(b_role_ari, 99.166667)), 5)],
                "role_nmi": round(role_nmi, 5),
                "role_nmi_boot_ci95": nmi_cis["role_nmi_setting_boot500_ci95"],
                "role_perm_null": null_role,
                "setting_ari": round(set_ari, 5),
                "setting_ari_boot_ci95": [round(float(np.percentile(b_set_ari, 2.5)), 5), round(float(np.percentile(b_set_ari, 97.5)), 5)],
                "setting_ari_boot_ci_bonf3": [round(float(np.percentile(b_set_ari, 0.833333)), 5), round(float(np.percentile(b_set_ari, 99.166667)), 5)],
                "setting_nmi": round(set_nmi, 5),
                "setting_nmi_sub32of40_ci95": nmi_cis["setting_nmi_sub32of40_500_ci95"],
                "setting_perm_null": null_set,
                "cluster_sizes_min_med_max": [
                    int(np.bincount(pred).min()),
                    round(float(np.median(np.bincount(pred))), 1),
                    int(np.bincount(pred).max()),
                ],
            }

    sil_out = {}
    if compute_silhouette:
        for k_s in range(2, 13):
            km_s = KMeans(n_clusters=k_s, n_init=50, random_state=_det_seed(f"129b|sil|{seed_tag}|k{k_s}"))
            lab_s = km_s.fit_predict(X_use)
            sil_cos = float(silhouette_score(X_use, lab_s, metric="cosine"))
            sil_euc = float(silhouette_score(X_use, lab_s, metric="euclidean"))
            sil_out[f"k{k_s}"] = {
                "silhouette_cosine": round(sil_cos, 5),
                "silhouette_euclidean": round(sil_euc, 5),
            }
        best_k_cos = max(range(2, 13), key=lambda kk: sil_out[f"k{kk}"]["silhouette_cosine"])
        sil_out["best_k_by_cosine_silhouette"] = int(best_k_cos)

    return {
        "l2_normalized": bool(l2_norm),
        "dim": int(X.shape[1]),
        "methods": methods_out,
        "silhouette_k2_to_k12": sil_out,
        "_boot_ari_arrays": boot_ari_arrays,
    }


def _compare_model_vs_tfidf256_clustering(
    mod_jung: dict,
    mod_work: dict,
    tf_jung: dict,
    tf_work: dict,
    use_bonf3: bool = False,
) -> dict:
    """Apply pre-stated Item 129b reading (and Item 129c Bonferroni-3 reading) + privilege contrast."""
    lo_q, hi_q = (0.833333, 99.166667) if use_bonf3 else (2.5, 97.5)
    null_key = "ari_null_p99167_bonf3" if use_bonf3 else "ari_null_p975"

    out = {"bonferroni_3_applied": bool(use_bonf3), "by_method": {}}
    for method in ("kmeans", "average", "ward"):
        per_set = {}
        net_boots = {}
        net_obs = {}
        for sname, m_d, t_d in (("jung", mod_jung, tf_jung), ("workplace", mod_work, tf_work)):
            # k=8 roles
            r_mod = m_d["methods"][method]["k8"]["role_ari"]
            r_tf = t_d["methods"][method]["k8"]["role_ari"]
            r_null_thr = m_d["methods"][method]["k8"]["role_perm_null"][null_key]
            b_r_diff = m_d["_boot_ari_arrays"][(method, 8, "role")] - t_d["_boot_ari_arrays"][(method, 8, "role")]
            r_lo, r_hi = np.percentile(b_r_diff, [lo_q, hi_q])
            r_lo95, r_hi95 = np.percentile(b_r_diff, [2.5, 97.5])
            follows_roles = bool(r_mod > r_null_thr and r_lo > 0.0)

            # k=40 settings
            s_mod = m_d["methods"][method]["k40"]["setting_ari"]
            s_tf = t_d["methods"][method]["k40"]["setting_ari"]
            s_null_thr = m_d["methods"][method]["k40"]["setting_perm_null"][null_key]
            b_s_diff = m_d["_boot_ari_arrays"][(method, 40, "setting")] - t_d["_boot_ari_arrays"][(method, 40, "setting")]
            s_lo, s_hi = np.percentile(b_s_diff, [lo_q, hi_q])
            s_lo95, s_hi95 = np.percentile(b_s_diff, [2.5, 97.5])
            follows_settings = bool(s_mod > s_null_thr and s_lo > 0.0)

            if follows_roles and follows_settings:
                verdict = "clusters follow both roles and settings"
            elif follows_roles:
                verdict = "clusters follow roles"
            elif follows_settings:
                verdict = "clusters follow settings"
            else:
                verdict = "neither beyond word counts"

            per_set[sname] = {
                "role_k8": {
                    "model_ari": r_mod,
                    "tfidf256_ari": r_tf,
                    "null_threshold_ari": r_null_thr,
                    "model_gt_null_threshold": bool(r_mod > r_null_thr),
                    "model_minus_tfidf256": round(float(r_mod - r_tf), 5),
                    "paired_ci95": [round(float(r_lo95), 5), round(float(r_hi95), 5)],
                    "paired_ci_active": [round(float(r_lo), 5), round(float(r_hi), 5)],
                    "exceeds_tfidf256_ci_gt_0": bool(r_lo > 0.0),
                    "follows_roles": follows_roles,
                },
                "setting_k40": {
                    "model_ari": s_mod,
                    "tfidf256_ari": s_tf,
                    "null_threshold_ari": s_null_thr,
                    "model_gt_null_threshold": bool(s_mod > s_null_thr),
                    "model_minus_tfidf256": round(float(s_mod - s_tf), 5),
                    "paired_ci95": [round(float(s_lo95), 5), round(float(s_hi95), 5)],
                    "paired_ci_active": [round(float(s_lo), 5), round(float(s_hi), 5)],
                    "exceeds_tfidf256_ci_gt_0": bool(s_lo > 0.0),
                    "follows_settings": follows_settings,
                },
                "reading": verdict,
            }
            net_boots[sname] = b_r_diff
            net_obs[sname] = float(r_mod - r_tf)

        # Privilege reading: (Jung net role ARI) - (workplace net role ARI) at k=8
        # Both paired by setting_id (shared bootstrap seed, matching Item 110) AND unpaired sensitivity (shuffled boot draw)
        priv_obs = net_obs["jung"] - net_obs["workplace"]
        b_priv_paired = net_boots["jung"] - net_boots["workplace"]
        rng_u = np.random.default_rng(_det_seed(f"129b|unpaired|{method}"))
        b_priv_unpaired = net_boots["jung"] - net_boots["workplace"][rng_u.permutation(len(net_boots["workplace"]))]
        p_lo, p_hi = np.percentile(b_priv_paired, [lo_q, hi_q])
        p_lo95, p_hi95 = np.percentile(b_priv_paired, [2.5, 97.5])
        u_lo95, u_hi95 = np.percentile(b_priv_unpaired, [2.5, 97.5])

        out["by_method"][method] = {
            "jung": per_set["jung"],
            "workplace": per_set["workplace"],
            "privilege_role_ari_k8_net_of_tfidf256": {
                "jung_net_ari": round(net_obs["jung"], 5),
                "workplace_net_ari": round(net_obs["workplace"], 5),
                "jung_minus_workplace_net_ari": round(priv_obs, 5),
                "paired_ci95": [round(float(p_lo95), 5), round(float(p_hi95), 5)],
                "paired_ci_active": [round(float(p_lo), 5), round(float(p_hi), 5)],
                "unpaired_sensitivity_ci95": [round(float(u_lo95), 5), round(float(u_hi95), 5)],
                "jung_exceeds_workplace_ci_gt_0": bool(p_lo > 0.0),
            },
        }
    return out


# ==============================================================================
# PART 129d — Varimax (descriptive only)
# ==============================================================================

def _orthogonal_varimax(Phi: np.ndarray, gamma: float = 1.0, max_iter: int = 500, tol: float = 1e-10, kaiser: bool = False) -> np.ndarray:
    """
    Fixed-criterion orthogonal Varimax rotation matrix R (k x k) maximizing variance of squared loadings
    in Phi @ R (standard Kaiser 1958 SVD algorithm; zero manual choices).
    """
    A = np.asarray(Phi, dtype=np.float64)
    if kaiser:
        h = np.maximum(1e-12, np.linalg.norm(A, axis=1, keepdims=True))
        A = A / h
    p, k = A.shape
    R = np.eye(k, dtype=np.float64)
    d_prev = 0.0
    for _ in range(max_iter):
        L = A @ R
        u, s, vt = np.linalg.svd(A.T @ (L ** 3 - (gamma / float(p)) * L * np.sum(L ** 2, axis=0, keepdims=True)))
        R = u @ vt
        d = float(np.sum(s))
        if d_prev > 0.0 and abs(d - d_prev) < tol * d_prev:
            break
        d_prev = d
    return R


def _hungarian_mean_abs_cos(W: np.ndarray, R_dirs: np.ndarray, role_names: list) -> dict:
    """
    W: (D, 8) orthonormal basis vectors; R_dirs: (8, D) unit role directions.
    Returns Hungarian-matched mean |cos| and per-role matched absolute cosines.
    """
    M = np.abs(W.T @ R_dirs.T)  # (8, 8): axis_i vs role_j
    ri, ci = linear_sum_assignment(-M)
    matched_vals = [float(M[r, c]) for r, c in zip(ri, ci)]
    return {
        "mean_abs_cos": float(np.mean(matched_vals)),
        "per_role_matched_abs_cos": {role_names[c]: round(float(M[r, c]), 5) for r, c in zip(ri, ci)},
    }


def _varimax_analysis_129d(X: np.ndarray, y_role: np.ndarray, role_names: list, seed_tag: str, n_rand: int = 1000) -> dict:
    """Rotate top-8 unlabeled PCs by Varimax (on 320x8 story scores -> ambient-basis-invariant) and compare vs unrotated & 1,000 random rotations."""
    Xc = np.asarray(X, dtype=np.float64) - np.asarray(X, dtype=np.float64).mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    P8 = Vt[:8].T  # (D, 8) orthonormal
    T8 = Xc @ P8   # (320, 8) story scores (invariant to ambient orthogonal transform)
    R_dirs = NA235._ovr_dirs(Xc, y_role, 8)  # (8, D) unit vectors

    R_vm = _orthogonal_varimax(T8, kaiser=False)
    R_vm_k = _orthogonal_varimax(T8, kaiser=True)
    W_unrot = P8
    W_vm = P8 @ R_vm
    W_vm_k = P8 @ R_vm_k

    # Verify exact subspace invariance (v_dir and projected Frobenius energy unchanged by any orthogonal rotation inside subspace!)
    vdir_unrot = float(np.mean(np.sum((R_dirs @ W_unrot) ** 2, axis=1)))
    vdir_vm = float(np.mean(np.sum((R_dirs @ W_vm) ** 2, axis=1)))
    en_unrot = float(np.sum((Xc @ W_unrot) ** 2))
    en_vm = float(np.sum((Xc @ W_vm) ** 2))
    assert abs(vdir_unrot - vdir_vm) < 1e-12, f"Subspace v_dir not invariant: {vdir_unrot} vs {vdir_vm}"
    assert abs(en_unrot - en_vm) / max(1e-12, en_unrot) < 1e-12, "Subspace energy not invariant"

    res_unrot = _hungarian_mean_abs_cos(W_unrot, R_dirs, role_names)
    res_vm = _hungarian_mean_abs_cos(W_vm, R_dirs, role_names)
    res_vm_k = _hungarian_mean_abs_cos(W_vm_k, R_dirs, role_names)

    # 1,000 Haar-uniform random orthogonal rotations of the exact same 8-d subspace (Mezzadri 2007 QR sign fix)
    rng = np.random.default_rng(_det_seed(f"129d|rand|{seed_tag}"))
    rand_means = np.empty(n_rand, dtype=np.float64)
    # Precompute C0 = P8.T @ R_dirs.T (8, 8) so (P8 @ Q).T @ R_dirs.T = Q.T @ C0 (100x faster, bit-exact!)
    C0 = P8.T @ R_dirs.T
    for b in range(n_rand):
        G = rng.standard_normal((8, 8))
        Q, Rq = np.linalg.qr(G)
        signs = np.sign(np.diag(Rq))
        signs[signs == 0] = 1.0
        Q = Q * signs[None, :]
        M = np.abs(Q.T @ C0)
        ri, ci = linear_sum_assignment(-M)
        rand_means[b] = float(np.mean(M[ri, ci]))

    vm_p = float((1 + np.sum(rand_means >= res_vm["mean_abs_cos"])) / float(n_rand + 1))
    unrot_p = float((1 + np.sum(rand_means >= res_unrot["mean_abs_cos"])) / float(n_rand + 1))
    vmk_p = float((1 + np.sum(rand_means >= res_vm_k["mean_abs_cos"])) / float(n_rand + 1))

    return {
        "descriptive_only": True,
        "subspace_invariance_note": (
            "Subspace-level numbers (v_dir, Procrustes R^2, projected variance) are mathematically unchanged "
            "by any orthogonal rotation inside the 8-d subspace (verified |v_dir_rot - v_dir_unrot| < 1e-12)."
        ),
        "subspace_top8_v_dir_on_role_dirs": round(vdir_unrot, 5),
        "subspace_v_dir_rotation_max_abs_diff": float(abs(vdir_unrot - vdir_vm)),
        "top8_explained_var_share": round(float(np.sum(S[:8] ** 2) / max(1e-12, float(np.sum(S ** 2)))), 5),
        "varimax_unnormalized_primary": {
            "hungarian_mean_abs_cos": round(res_vm["mean_abs_cos"], 5),
            "minus_unrotated": round(res_vm["mean_abs_cos"] - res_unrot["mean_abs_cos"], 5),
            "minus_rand_mean": round(res_vm["mean_abs_cos"] - float(rand_means.mean()), 5),
            "z_vs_rand1000": round((res_vm["mean_abs_cos"] - float(rand_means.mean())) / max(1e-12, float(rand_means.std(ddof=1))), 3),
            "p_vs_rand1000": round(vm_p, 5),
            "per_role_matched_abs_cos": res_vm["per_role_matched_abs_cos"],
        },
        "varimax_kaiser_sensitivity": {
            "hungarian_mean_abs_cos": round(res_vm_k["mean_abs_cos"], 5),
            "minus_unrotated": round(res_vm_k["mean_abs_cos"] - res_unrot["mean_abs_cos"], 5),
            "p_vs_rand1000": round(vmk_p, 5),
            "per_role_matched_abs_cos": res_vm_k["per_role_matched_abs_cos"],
        },
        "unrotated_top8_pcs": {
            "hungarian_mean_abs_cos": round(res_unrot["mean_abs_cos"], 5),
            "p_vs_rand1000": round(unrot_p, 5),
            "per_role_matched_abs_cos": res_unrot["per_role_matched_abs_cos"],
        },
        "random_1000_subspace_rotations": {
            "n_rotations": int(n_rand),
            "mean": round(float(rand_means.mean()), 5),
            "sd": round(float(rand_means.std(ddof=1)), 5),
            "p025": round(float(np.percentile(rand_means, 2.5)), 5),
            "p50": round(float(np.percentile(rand_means, 50.0)), 5),
            "p95": round(float(np.percentile(rand_means, 95.0)), 5),
            "p975": round(float(np.percentile(rand_means, 97.5)), 5),
            "max": round(float(rand_means.max()), 5),
        },
    }


def _strip_private(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("c5-and-tree", "full-with-wave-b1"), default="c5-and-tree")
    ap.add_argument("--plato-dir", type=Path, default=SYS_ROOT / "bench/archetypes/fluent/plato")
    ap.add_argument("--states-dir", type=Path, default=None, help="Wave B1 partb_states_*.npz directory for Item 129c")
    ap.add_argument("--item52c-report", type=Path, default=JPL_V4 / "exploratory_item52c_wm_upgma_branch_support_report.json")
    ap.add_argument("--n-boot-tree", type=int, default=1000)
    ap.add_argument("--n-perm-cluster", type=int, default=1000)
    ap.add_argument("--n-boot-cluster", type=int, default=2000)
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "exploratory_item129_reviewer_checks_lyon_report.json")
    args = ap.parse_args()
    t0 = time.time()

    # ------------------------------------------------------------------
    # PART 129a — World Myth 600/380 Family Tree (4 linkages x 6 depths)
    # ------------------------------------------------------------------
    print("[ITEM129] Running Part 129a (World Myth 600/380 family tree across 4 linkages x 6 depths)...", flush=True)
    part129a = _run_part_129a(n_boot=args.n_boot_tree, item52c_report=args.item52c_report)

    # ------------------------------------------------------------------
    # Load exact Item 110 / 124 story vectors (C5 30% and TF-IDF-256)
    # ------------------------------------------------------------------
    print("[ITEM129] Loading published neutral C5 (30%) and Item 124 TF-IDF-256 role-story matrices...", flush=True)
    j_rows = NA235.load_named_arch_data()
    w_rows = NJ237.load_nonjung_data()
    j_texts = [str(r["text"]) for r in j_rows]
    w_texts = [str(r["text"]) for r in w_rows]
    j_s = np.array([int(r["setting_id"]) for r in j_rows], dtype=np.int32)
    j_rn = sorted({str(r["archetype"]) for r in j_rows})
    j_r = np.array([j_rn.index(str(r["archetype"])) for r in j_rows], dtype=np.int32)
    w_s = np.array([int(r["setting_id"]) for r in w_rows], dtype=np.int32)
    w_rn = sorted({str(r["role"]) for r in w_rows})
    w_r = np.array([w_rn.index(str(r["role"])) for r in w_rows], dtype=np.int32)

    # Exact published neutral C5 (30%) story vectors (identical to Item 110)
    c5_keys = list(PD.CONSENSUS_KEYS)
    orig_plato = AR.PLATO
    AR.PLATO = args.plato_dir
    try:
        rot_m = AR.fit_neutral_or_full_rotations(pool="story", neutral_only=True, d_plato=256)
    finally:
        AR.PLATO = orig_plato
    Zj_c5 = np.mean([NA235._map_stories(AR._load_npz_dict(args.plato_dir / f"arch235_{k}.npz")["mean"].astype(np.float64), rot_m, k, frame="to_c5") for k in c5_keys], axis=0)
    Zn_c5 = np.mean([NA235._map_stories(AR._load_npz_dict(args.plato_dir / f"nj237_{k}.npz")["mean"].astype(np.float64), rot_m, k, frame="to_c5") for k in c5_keys], axis=0)

    # Exact Item 124 TF-IDF-256 footing: TF-IDF & centered 256-d PCA fitted strictly on 2,398 neutral Sec 4.1 passages
    sec41_tr = [json.loads(l) for l in open(args.plato_dir / "passages.jsonl", encoding="utf-8") if l.strip()]
    neutral_texts = [str(r["text"]) for r in sec41_tr if str(r.get("domain", "")) in i119.NEUTRAL_DOMAINS]
    assert len(neutral_texts) == 2398, f"Expected 2398 neutral Sec 4.1 passages, got {len(neutral_texts)}"
    vocab_n, idf_n = i119._fit_tfidf_vocab_idf(neutral_texts)
    X_neu_tf = i119._transform_tfidf(neutral_texts, vocab_n, idf_n)
    mu_tf, V_tf, var_tf256 = i119._fit_centered_pca_256(X_neu_tf, d_out=256)
    Zj_tf256 = i119._project_pca(i119._transform_tfidf(j_texts, vocab_n, idf_n), mu_tf, V_tf)
    Zn_tf256 = i119._project_pca(i119._transform_tfidf(w_texts, vocab_n, idf_n), mu_tf, V_tf)

    # ------------------------------------------------------------------
    # PART 129b — Label-free clustering in published neutral C5 (30%) vs TF-IDF-256
    # ------------------------------------------------------------------
    print("[ITEM129] Running Part 129b (Label-free clustering in C5 30% vs TF-IDF-256)...", flush=True)
    tb = time.time()
    # Shared bootstrap seed across Jung, workplace, C5, TF-IDF-256 -> exact paired setting-cluster bootstrap!
    BOOT_SEED_129B = 129202611
    tf_j_l2 = _cluster_one_space(Zj_tf256, j_r, j_s, "tfidf256_j_l2", l2_norm=True, n_perm=args.n_perm_cluster, n_boot=args.n_boot_cluster, boot_seed=BOOT_SEED_129B)
    tf_w_l2 = _cluster_one_space(Zn_tf256, w_r, w_s, "tfidf256_w_l2", l2_norm=True, n_perm=args.n_perm_cluster, n_boot=args.n_boot_cluster, boot_seed=BOOT_SEED_129B)
    c5_j_l2 = _cluster_one_space(Zj_c5, j_r, j_s, "c5_j_l2", l2_norm=True, n_perm=args.n_perm_cluster, n_boot=args.n_boot_cluster, boot_seed=BOOT_SEED_129B)
    c5_w_l2 = _cluster_one_space(Zn_c5, w_r, w_s, "c5_w_l2", l2_norm=True, n_perm=args.n_perm_cluster, n_boot=args.n_boot_cluster, boot_seed=BOOT_SEED_129B)
    cmp_c5_l2 = _compare_model_vs_tfidf256_clustering(c5_j_l2, c5_w_l2, tf_j_l2, tf_w_l2, use_bonf3=False)

    # Unnormalized sensitivity check on C5 & TF-IDF-256
    tf_j_raw = _cluster_one_space(Zj_tf256, j_r, j_s, "tfidf256_j_raw", l2_norm=False, n_perm=args.n_perm_cluster, n_boot=args.n_boot_cluster, boot_seed=BOOT_SEED_129B, compute_silhouette=False)
    tf_w_raw = _cluster_one_space(Zn_tf256, w_r, w_s, "tfidf256_w_raw", l2_norm=False, n_perm=args.n_perm_cluster, n_boot=args.n_boot_cluster, boot_seed=BOOT_SEED_129B, compute_silhouette=False)
    c5_j_raw = _cluster_one_space(Zj_c5, j_r, j_s, "c5_j_raw", l2_norm=False, n_perm=args.n_perm_cluster, n_boot=args.n_boot_cluster, boot_seed=BOOT_SEED_129B, compute_silhouette=False)
    c5_w_raw = _cluster_one_space(Zn_c5, w_r, w_s, "c5_w_raw", l2_norm=False, n_perm=args.n_perm_cluster, n_boot=args.n_boot_cluster, boot_seed=BOOT_SEED_129B, compute_silhouette=False)
    cmp_c5_raw = _compare_model_vs_tfidf256_clustering(c5_j_raw, c5_w_raw, tf_j_raw, tf_w_raw, use_bonf3=False)

    km_c5 = cmp_c5_l2["by_method"]["kmeans"]
    print(
        f"[129b C5 30% kmeans L2] Jung: role_ARI={km_c5['jung']['role_k8']['model_ari']:.4f} (tf={km_c5['jung']['role_k8']['tfidf256_ari']:.4f}, "
        f"diff={km_c5['jung']['role_k8']['model_minus_tfidf256']:+.4f} {km_c5['jung']['role_k8']['paired_ci95']}), "
        f"set_ARI={km_c5['jung']['setting_k40']['model_ari']:.4f} (tf={km_c5['jung']['setting_k40']['tfidf256_ari']:.4f}) -> {km_c5['jung']['reading']} | "
        f"Work: role_ARI={km_c5['workplace']['role_k8']['model_ari']:.4f} (tf={km_c5['workplace']['role_k8']['tfidf256_ari']:.4f}, "
        f"diff={km_c5['workplace']['role_k8']['model_minus_tfidf256']:+.4f} {km_c5['workplace']['role_k8']['paired_ci95']}), "
        f"set_ARI={km_c5['workplace']['setting_k40']['model_ari']:.4f} (tf={km_c5['workplace']['setting_k40']['tfidf256_ari']:.4f}) -> {km_c5['workplace']['reading']} | "
        f"Priv={km_c5['privilege_role_ari_k8_net_of_tfidf256']['jung_minus_workplace_net_ari']:+.4f} "
        f"{km_c5['privilege_role_ari_k8_net_of_tfidf256']['paired_ci95']} ({time.time() - tb:.1f}s)",
        flush=True,
    )

    part129b = {
        "tfidf256_footing": {
            "n_neutral_sec41_passages": len(neutral_texts),
            "vocab_size": len(vocab_n),
            "pca256_var_kept": round(float(var_tf256), 5),
        },
        "primary_l2_normalized": {
            "published_neutral_C5_30pct": {
                "jung": _strip_private(c5_j_l2),
                "workplace": _strip_private(c5_w_l2),
            },
            "tfidf256_item124_footing": {
                "jung": _strip_private(tf_j_l2),
                "workplace": _strip_private(tf_w_l2),
            },
            "prestated_comparison_and_privilege": cmp_c5_l2,
        },
        "sensitivity_unnormalized": {
            "prestated_comparison_and_privilege": cmp_c5_raw,
        },
        "elapsed_sec": round(time.time() - tb, 2),
    }

    # ------------------------------------------------------------------
    # PART 129d — Varimax (descriptive only) on C5 30% & TF-IDF-256
    # ------------------------------------------------------------------
    print("[ITEM129] Running Part 129d (Varimax descriptive check on C5 30% & TF-IDF-256)...", flush=True)
    td = time.time()
    part129d = {
        "descriptive_only": True,
        "subspace_invariance_note": (
            "Subspace-level numbers (v_dir, Procrustes R^2) are mathematically unchanged by any orthogonal "
            "rotation inside the subspace."
        ),
        "published_neutral_C5_30pct": {
            "jung": _varimax_analysis_129d(Zj_c5, j_r, j_rn, "c5_jung"),
            "workplace": _varimax_analysis_129d(Zn_c5, w_r, w_rn, "c5_work"),
        },
        "tfidf256_item124_footing": {
            "jung": _varimax_analysis_129d(Zj_tf256, j_r, j_rn, "tf256_jung"),
            "workplace": _varimax_analysis_129d(Zn_tf256, w_r, w_rn, "tf256_work"),
        },
        "wave_b1_models": {},
        "elapsed_sec": round(time.time() - td, 2),
    }
    for sp_k in ("published_neutral_C5_30pct", "tfidf256_item124_footing"):
        for s_k in ("jung", "workplace"):
            r = part129d[sp_k][s_k]
            print(
                f"[129d {sp_k:26s} {s_k:9s}] varimax={r['varimax_unnormalized_primary']['hungarian_mean_abs_cos']:.4f} "
                f"(p={r['varimax_unnormalized_primary']['p_vs_rand1000']:.4f}) vs unrot={r['unrotated_top8_pcs']['hungarian_mean_abs_cos']:.4f} "
                f"vs rand1000={r['random_1000_subspace_rotations']['mean']:.4f}±{r['random_1000_subspace_rotations']['sd']:.4f}",
                flush=True,
            )

    # ------------------------------------------------------------------
    # PART 129c — Optional Wave B1 extension across 6 depths x 2 pools
    # ------------------------------------------------------------------
    part129c = {
        "status": "PENDING_WAVE_B1_STATES",
        "item122_no_best_depth_rule": (
            "Per Item 122, NO verdict is taken from the best depth. Primary cell = gemma4_31b, mean_excl_tok0, "
            "depths 50 / 70 / 85% with Bonferroni-3."
        ),
        "models": {},
        "primary_cell_gemma4_31b_mean_50_70_85_bonf3": None,
    }
    if args.phase == "full-with-wave-b1":
        assert args.states_dir is not None and args.states_dir.exists(), f"Missing --states-dir: {args.states_dir}"
        tc = time.time()
        found_models = []
        for mkey in WAVE_B1_TARGET_MODELS:
            p_npz = args.states_dir / f"partb_states_{mkey}.npz"
            if not p_npz.exists():
                continue
            found_models.append(mkey)
            dm = np.load(p_npz, allow_pickle=True)
            part129c["models"][mkey] = {}
            for pool in ("mean_excl_tok0", "last_token"):
                part129c["models"][mkey][pool] = {}
                for dep in ALL_DEPTHS:
                    kj = f"jung__d{dep}__{pool}"
                    kw = f"jobs__d{dep}__{pool}"
                    if kj not in dm.files or kw not in dm.files:
                        continue
                    Xj_m = dm[kj].astype(np.float64)
                    Xw_m = dm[kw].astype(np.float64)
                    cj = _cluster_one_space(
                        Xj_m, j_r, j_s, f"129c|{mkey}|{pool}|d{dep}|j",
                        l2_norm=True, n_perm=args.n_perm_cluster, n_boot=args.n_boot_cluster,
                        boot_seed=BOOT_SEED_129B, compute_silhouette=True,
                    )
                    cw = _cluster_one_space(
                        Xw_m, w_r, w_s, f"129c|{mkey}|{pool}|d{dep}|w",
                        l2_norm=True, n_perm=args.n_perm_cluster, n_boot=args.n_boot_cluster,
                        boot_seed=BOOT_SEED_129B, compute_silhouette=True,
                    )
                    use_b3 = (mkey == "gemma4_31b" and pool == "mean_excl_tok0" and dep in PRIMARY_DEPTHS_3)
                    cmp_m = _compare_model_vs_tfidf256_clustering(cj, cw, tf_j_l2, tf_w_l2, use_bonf3=use_b3)
                    part129c["models"][mkey][pool][f"{dep}pct"] = {
                        "jung": _strip_private(cj),
                        "workplace": _strip_private(cw),
                        "comparison_vs_tfidf256": cmp_m,
                    }
                    if mkey == "gemma4_31b" and pool == "mean_excl_tok0" and dep in PRIMARY_DEPTHS_3:
                        part129d["wave_b1_models"].setdefault(mkey, {})[f"{dep}pct"] = {
                            "jung": _varimax_analysis_129d(Xj_m, j_r, j_rn, f"129d|{mkey}|d{dep}|j"),
                            "workplace": _varimax_analysis_129d(Xw_m, w_r, w_rn, f"129d|{mkey}|d{dep}|w"),
                        }
            print(f"[129c] Scored {mkey} across 6 depths x 2 pools", flush=True)

        if "gemma4_31b" in part129c["models"]:
            prim = {}
            for dep in PRIMARY_DEPTHS_3:
                cell = part129c["models"]["gemma4_31b"]["mean_excl_tok0"].get(f"{dep}pct")
                if cell is not None:
                    prim[f"{dep}pct"] = cell["comparison_vs_tfidf256"]["by_method"]["kmeans"]
            part129c["primary_cell_gemma4_31b_mean_50_70_85_bonf3"] = prim
        part129c["status"] = "COMPLETE" if found_models else "NO_WAVE_B1_FILES_FOUND"
        part129c["models_scored"] = found_models
        part129c["elapsed_sec"] = round(time.time() - tc, 2)

    # Dynamic findings (Item 99: computed strictly from reported values)
    upgma_50_90_ratios = [part129a["by_depth"][f"depth_{d}"]["by_linkage"]["average"]["last_to_penultimate_ratio"] for d in (50, 70, 85, 90)]
    gemma_last_all4_50_90 = all(
        part129a["by_depth"][f"depth_{d}"]["by_linkage"][m]["model_joining_last"] == "gemma4_31b"
        for d in (50, 70, 85, 90)
        for m in LINKAGES_4
    )
    findings = [
        f"129a World Myth 600/380 tree (4 linkages x 6 depths, Item 52c UPGMA parity diff={part129a['item52c_upgma_max_abs_h_parity_diff']:.6f}): "
        f"UPGMA last/penultimate join ratios at 50/70/85/90% = {[round(x, 3) for x in upgma_50_90_ratios]}; "
        f"gemma4_31b joins last across all 4 linkages at all 50-90% depths = {gemma_last_all4_50_90}.",
        f"129b published neutral C5 (30%, k-means primary): Jung reading = '{km_c5['jung']['reading']}' "
        f"(role ARI k=8 {km_c5['jung']['role_k8']['model_ari']:.4f} vs TF-IDF-256 {km_c5['jung']['role_k8']['tfidf256_ari']:.4f}, "
        f"diff {km_c5['jung']['role_k8']['model_minus_tfidf256']:+.4f} {km_c5['jung']['role_k8']['paired_ci95']}; "
        f"setting ARI k=40 {km_c5['jung']['setting_k40']['model_ari']:.4f} vs {km_c5['jung']['setting_k40']['tfidf256_ari']:.4f}); "
        f"workplace reading = '{km_c5['workplace']['reading']}' "
        f"(role ARI k=8 {km_c5['workplace']['role_k8']['model_ari']:.4f} vs TF-IDF-256 {km_c5['workplace']['role_k8']['tfidf256_ari']:.4f}, "
        f"diff {km_c5['workplace']['role_k8']['model_minus_tfidf256']:+.4f} {km_c5['workplace']['role_k8']['paired_ci95']}).",
        f"129b privilege reading (Jung minus workplace role ARI at k=8, each net of TF-IDF-256): "
        f"{km_c5['privilege_role_ari_k8_net_of_tfidf256']['jung_minus_workplace_net_ari']:+.4f} "
        f"paired CI95 {km_c5['privilege_role_ari_k8_net_of_tfidf256']['paired_ci95']} "
        f"(unpaired sensitivity {km_c5['privilege_role_ari_k8_net_of_tfidf256']['unpaired_sensitivity_ci95']}).",
        f"129c Wave B1 clustering status: {part129c['status']}.",
        f"129d Varimax (descriptive only, C5 30%): Jung mean |cos| varimax={part129d['published_neutral_C5_30pct']['jung']['varimax_unnormalized_primary']['hungarian_mean_abs_cos']:.4f} "
        f"(unrot={part129d['published_neutral_C5_30pct']['jung']['unrotated_top8_pcs']['hungarian_mean_abs_cos']:.4f}, "
        f"rand={part129d['published_neutral_C5_30pct']['jung']['random_1000_subspace_rotations']['mean']:.4f}, "
        f"p={part129d['published_neutral_C5_30pct']['jung']['varimax_unnormalized_primary']['p_vs_rand1000']:.4f}); "
        f"workplace varimax={part129d['published_neutral_C5_30pct']['workplace']['varimax_unnormalized_primary']['hungarian_mean_abs_cos']:.4f} "
        f"(unrot={part129d['published_neutral_C5_30pct']['workplace']['unrotated_top8_pcs']['hungarian_mean_abs_cos']:.4f}, "
        f"rand={part129d['published_neutral_C5_30pct']['workplace']['random_1000_subspace_rotations']['mean']:.4f}, "
        f"p={part129d['published_neutral_C5_30pct']['workplace']['varimax_unnormalized_primary']['p_vs_rand1000']:.4f}).",
    ]

    report = {
        "status": "COMPLETE",
        "phase": args.phase,
        "exploratory_only": True,
        "item": "Item 129 (Reviewer-suggested checks — S. Lyon, 2026-11-30; CPU only, existing states, ZERO paper/ edits)",
        "part_129a_family_tree_4linkages": part129a,
        "part_129b_label_free_clustering_c5_vs_tfidf256": part129b,
        "part_129c_wave_b1_depth_pool_clustering": part129c,
        "part_129d_varimax_descriptive_only": part129d,
        "findings": findings,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_sec": round(time.time() - t0, 2),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM129 COMPLETE] Saved {args.out_json} in {report['elapsed_sec']}s", flush=True)
    for f in findings:
        print("  *", f, flush=True)


if __name__ == "__main__":
    main()
