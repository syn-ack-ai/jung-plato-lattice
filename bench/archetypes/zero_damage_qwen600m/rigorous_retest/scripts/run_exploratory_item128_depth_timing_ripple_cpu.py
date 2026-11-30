r"""Exploratory Item 128 — Depth Timing Between Models ("the ripple", CPU Only, Cached World Myth States, No Training).

STATUS: EXPLORATORY_UNREGISTERED (Referee Note Item 128a-128g; PRE-REGISTERED with committed script SHA-256
BEFORE running; CPU only on cached World Myth 600 train / 380 eval states at 15 / 30 / 50 / 70 / 85 / 90%
for the 5 ladder teachers; ZERO new forward passes, ZERO training, ZERO passage text, ZERO paper/ edits,
Item 99 dynamic findings hygiene).

Author's Pre-Stated Hypothesis (Item 128a, stated before data):
  "the shared shape moves through the layers, and models need not be at the same stage at the same relative
  depth. Comparing snapshots at equal relative depth may therefore understate what is shared."

Protocol (Referee Note Item 128b-128g):
  - Dataset & setup: Exact World Myth Spec 7d / Item 65 subset (`600` train [4,417 read points] -> `380` eval
    [2,750 read points]), `TEACHERS_5 = (gemma4_31b, qwen38_27b, inkling2_mini, llama31_8b, mistral7b)`,
    `ALL_DEPTHS = (15, 30, 50, 70, 85, 90)`, `inkling2_mini` at structural rule loop-exit visits
    `{15: v5, 30: v17, 50: v29, 70: v41, 85: v47, 90: v47}`, top-256 PCA fitted strictly on `600` train
    passages, exact `seed=2588` 2-fold passage-grouped train CV (`tr_folds`).
  - 128b Timing grid:
      * Every ordered pair `(A, B)` (`20` pairs), `6 x 6` grid of held-out similarity between `A` at depth `i`
        and `B` at depth `j`.
      * Primary: held-out Procrustes `R^2_frob` in top-256 (Sec. 4.1 `fit_procrustes_map` / `apply_procrustes_map`).
        For each `(A, B, i)`, select `j*` strictly via 2-fold CV on the `600` train passages; score on the `380`
        eval passages (map refit on all `600` train passages) and compute `eval_r2(i, j*) - eval_r2(i, i)` with
        10,000-draw paired passage-bootstrap 95% CIs.
      * Secondary: debiased linear CKA (Song et al. 2012 / Kornblith et al. 2019 unbiased HSIC) at FULL WIDTH
        (select `j*_cka` strictly via 2-fold mean CKA on the `600` train passages; report exact `2,750`-pt eval
        grid + passage-centroid 1,000-draw passage-bootstrap 95% CI on `j*_cka` vs equal-depth).
  - 128c Is `gemma4_31b` different, or out of step?
      * For `gemma4_31b` at `50 / 70 / 85 / 90%` (and all 6 depths + exact same table for the other 4 teachers
        as controls), build the 4-teacher leave-one-out GPA consensus of the other four at EACH of the 6 depths
        and report held-out eval `R^2` for every consensus depth (reported under BOTH exact Item 65 Ridge
        [reproducing Item 65 on the equal-depth diagonal bit-exact] AND Sec. 4.1 Procrustes).
      * Pre-stated verdict: `"out of step"` iff the train-chosen best consensus depth beats equal-depth on eval
        by `>= 0.10` with 10,000-draw paired passage-bootstrap 95% CI strictly excluding `0` at `>= 2` of the
        4 depths (`50 / 70 / 85 / 90%`); otherwise `"different, not out of step"`.
  - 128d Re-timed consensus:
      * Primary (Schedule A — unified common reference schedule chosen strictly on train): for each reference
        depth `d_ref`, each teacher `m` selects `d*(m, d_ref)` maximizing 2-fold train-CV Procrustes `R^2` to
        the other four teachers' train LOO consensus at `d_ref`; build LOO GPA consensus from `{o @ d*(o, d_ref)}`
        and compare eval LOO `R^2` predicting `t @ d_ref` (and secondary `t @ d*(t, d_ref)`) against Item 65
        equal-depth LOO consensus at each depth.
      * Secondary (Schedule B — target-specific per-donor train-matched LOO): for held-out `t @ t_dep`, each
        donor `o != t` chooses its own train-best `d_o*` predicting `t @ t_dep`; build 4-teacher LOO GPA
        consensus and compare eval LOO `R^2` against Item 65 equal-depth.
  - 128e The step itself (descriptive; no verdict):
      * For each adjacent depth pair `(15->30, 30->50, 50->70, 70->85, 85->90)`, compute each model's centered
        step `(X_later - mu_later_tr) - (X_earlier - mu_earlier_tr)` at full width, fit top-256 PCA on train,
        and compute LOO consensus `R^2` (Ridge and Procrustes) alongside state values.
      * Note: under Inkling's structural rule visits (`85% -> v47`, `90% -> v47`), `inkling2_mini`'s `85->90`
        step is identically zero, so `85->90` uses the 4 non-zero-step teachers (3-teacher LOO) and records
        `inkling2_mini` as `N/A (identical rule visit v47)`.
  - 128f Link to Item 71:
      * Report where Item 71's layer choice (`gemma4_31b L42 = 71%`, `qwen38_27b L28 = 44%`) falls on the
        `gemma4_31b <-> qwen38_27b` grids (noting exact cached layers: `gemma4_31b 70% = L41 [69.5%]`,
        `qwen38_27b 30% = L19 [30.2%]`, `50% = L32 [50.8%]`, `70% = L44 [69.8%]`).
  - 128g Agenda consequence (agenda only; zero training, zero `paper/` edits):
      * Dynamically flags whether `"re-timed targets"` should be added to the HARD STOP Wave 2 agenda.
"""
import argparse
import hashlib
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
import run_exploratory_spec7d_rule_visit_sensitivity_cpu as s7s  # noqa: E402

TEACHERS_5 = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b")
ALL_DEPTHS = (15, 30, 50, 70, 85, 90)
PRIMARY_DEPTHS = (50, 70, 85, 90)
ADJ_PAIRS = ((15, 30), (30, 50), (50, 70), (70, 85), (85, 90))
RULE_VISITS = {15: 5, 30: 17, 50: 29, 70: 41, 85: 47, 90: 47}
K_DIM = 256


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _boot_r2_single(g_sse: np.ndarray, g_sst: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    """10,000-draw passage-bootstrap 95% CI on a single Frobenius R^2."""
    n_g = len(g_sse)
    obs = 1.0 - float(g_sse.sum()) / max(1e-12, float(g_sst.sum()))
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot, dtype=np.float64)
    chunk = 1000
    for st in range(0, n_boot, chunk):
        m = min(chunk, n_boot - st)
        idx = rng.integers(0, n_g, size=(m, n_g))
        W = np.zeros((m, n_g), dtype=np.float64)
        np.add.at(W, (np.repeat(np.arange(m), n_g), idx.ravel()), 1.0)
        vals[st : st + m] = 1.0 - (W @ g_sse) / np.maximum(1e-12, W @ g_sst)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {
        "r2_frob": round(float(obs), 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
    }


def _fit_procrustes_train_eval(
    Xtr: np.ndarray,
    Ytr: np.ndarray,
    Xev: np.ndarray,
    Yev: np.ndarray,
    tr_folds: np.ndarray,
    ev_gids: np.ndarray,
    n_ev_groups: int,
) -> dict:
    """2-fold passage-grouped train-CV Procrustes R^2 + full-train Procrustes fit scored on held-out eval."""
    oof = np.empty_like(Ytr, dtype=np.float64)
    for fv in (0, 1):
        m_tr = tr_folds != fv
        m_va = tr_folds == fv
        params_f = cl.fit_procrustes_map(Xtr[m_tr], Ytr[m_tr])
        oof[m_va] = cl.apply_procrustes_map(Xtr[m_va], params_f)
    yc_tr = Ytr - Ytr.mean(axis=0, keepdims=True)
    tr_cv_r2 = 1.0 - float(np.sum((Ytr - oof) ** 2)) / max(1e-12, float(np.sum(yc_tr ** 2)))

    params_full = cl.fit_procrustes_map(Xtr, Ytr)
    pred_ev = cl.apply_procrustes_map(Xev, params_full)
    yc_ev = Yev - Yev.mean(axis=0, keepdims=True)
    sse_pt = np.sum((Yev - pred_ev) ** 2, axis=1)
    sst_pt = np.sum(yc_ev ** 2, axis=1)
    g_sse = np.bincount(ev_gids, weights=sse_pt, minlength=n_ev_groups).astype(np.float64)
    g_sst = np.bincount(ev_gids, weights=sst_pt, minlength=n_ev_groups).astype(np.float64)
    ev_r2 = 1.0 - float(g_sse.sum()) / max(1e-12, float(g_sst.sum()))
    return {
        "train_cv_r2": round(float(tr_cv_r2), 5),
        "r2_frob": round(float(ev_r2), 5),
        "g_sse": g_sse,
        "g_sst": g_sst,
    }


def _compute_all_pairs_debiased_cka(mats_by_key: dict, keys: list) -> np.ndarray:
    """Exact Song et al. (2012) / Kornblith et al. (2019) unbiased linear CKA for all pairs of keys."""
    m = len(keys)
    n = mats_by_key[keys[0]].shape[0]
    assert n >= 4
    # Store zero-diag centered Gram matrices flattened in float64? 30 x 2750 x 2750 x 8 ~ 1.8 GB, totally fine.
    K_flat = np.empty((m, n * n), dtype=np.float64)
    row_sums = np.empty((m, n), dtype=np.float64)
    tot_sums = np.empty(m, dtype=np.float64)
    for idx, k in enumerate(keys):
        X = np.asarray(mats_by_key[k], dtype=np.float64)
        Xc = X - X.mean(axis=0, keepdims=True)
        K = Xc @ Xc.T
        np.fill_diagonal(K, 0.0)
        rs = K.sum(axis=1)
        row_sums[idx] = rs
        tot_sums[idx] = float(rs.sum())
        K_flat[idx] = K.ravel()

    t1 = K_flat @ K_flat.T
    t2 = np.outer(tot_sums, tot_sums) / float((n - 1) * (n - 2))
    t3 = 2.0 * (row_sums @ row_sums.T) / float(n - 2)
    hsic = (t1 + t2 - t3) / float(n * (n - 3))
    diag = np.maximum(1e-18, np.diag(hsic))
    denom = np.sqrt(np.outer(diag, diag))
    cka = hsic / denom
    return cka


def _passage_centroids(X: np.ndarray, gids: np.ndarray, n_groups: int) -> np.ndarray:
    """Average full-width representations within each passage (for fast passage-bootstrap CKA CIs)."""
    D = X.shape[1]
    out = np.zeros((n_groups, D), dtype=np.float64)
    cnts = np.bincount(gids, minlength=n_groups).astype(np.float64)
    np.add.at(out, gids, X.astype(np.float64))
    out /= np.maximum(1.0, cnts[:, None])
    return out


def _debiased_cka_from_gram_sub(K: np.ndarray, L: np.ndarray) -> float:
    n = K.shape[0]
    Kt = K.copy()
    Lt = L.copy()
    np.fill_diagonal(Kt, 0.0)
    np.fill_diagonal(Lt, 0.0)
    rk, rl = Kt.sum(axis=1), Lt.sum(axis=1)
    sk, sl = float(rk.sum()), float(rl.sum())
    inv_n12 = 1.0 / float((n - 1) * (n - 2))
    inv_n2 = 2.0 / float(n - 2)
    inv_n3 = 1.0 / float(n * (n - 3))
    h_xy = (float(np.sum(Kt * Lt)) + sk * sl * inv_n12 - float(np.dot(rk, rl)) * inv_n2) * inv_n3
    h_xx = (float(np.sum(Kt * Kt)) + sk * sk * inv_n12 - float(np.dot(rk, rk)) * inv_n2) * inv_n3
    h_yy = (float(np.sum(Lt * Lt)) + sl * sl * inv_n12 - float(np.dot(rl, rl)) * inv_n2) * inv_n3
    return float(h_xy / np.sqrt(max(1e-18, h_xx * h_yy)))


def _boot_passage_cka_diff(
    Xp_a: np.ndarray,
    Xp_b_best: np.ndarray,
    Xp_b_eq: np.ndarray,
    seed: int,
    n_boot: int = 1000,
) -> dict:
    """1,000-draw passage-bootstrap 95% CI on passage-centroid debiased linear CKA difference (best - eq)."""
    n_g = Xp_a.shape[0]
    obs_best = _debiased_cka_from_gram_sub(
        (Xp_a - Xp_a.mean(0)) @ (Xp_a - Xp_a.mean(0)).T,
        (Xp_b_best - Xp_b_best.mean(0)) @ (Xp_b_best - Xp_b_best.mean(0)).T,
    )
    obs_eq = _debiased_cka_from_gram_sub(
        (Xp_a - Xp_a.mean(0)) @ (Xp_a - Xp_a.mean(0)).T,
        (Xp_b_eq - Xp_b_eq.mean(0)) @ (Xp_b_eq - Xp_b_eq.mean(0)).T,
    )
    obs_diff = obs_best - obs_eq
    if np.shares_memory(Xp_b_best, Xp_b_eq) or np.array_equal(Xp_b_best, Xp_b_eq):
        return {
            "passage_cka_best": round(float(obs_best), 5),
            "passage_cka_eq": round(float(obs_eq), 5),
            "passage_cka_diff": 0.0,
            "ci95": [0.0, 0.0],
            "sig_gt_0": False,
        }
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    # Precompute raw uncentered outer products? Centering changes slightly per resample, so center in full space
    # or center the Gram matrix H K H where K_ij = <x_i, x_j> (exact, O(n^2) per draw instead of O(n^2 D)!!).
    Ga_raw = Xp_a @ Xp_a.T
    Gb_best_raw = Xp_b_best @ Xp_b_best.T
    Gb_eq_raw = Xp_b_eq @ Xp_b_eq.T

    def _center_gram(G: np.ndarray) -> np.ndarray:
        rm = G.mean(axis=1, keepdims=True)
        cm = G.mean(axis=0, keepdims=True)
        return G - rm - cm + float(rm.mean())

    for b in range(n_boot):
        idx = rng.integers(0, n_g, size=n_g)
        Ka = _center_gram(Ga_raw[np.ix_(idx, idx)])
        Kb1 = _center_gram(Gb_best_raw[np.ix_(idx, idx)])
        Kb0 = _center_gram(Gb_eq_raw[np.ix_(idx, idx)])
        diffs[b] = _debiased_cka_from_gram_sub(Ka, Kb1) - _debiased_cka_from_gram_sub(Ka, Kb0)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "passage_cka_best": round(float(obs_best), 5),
        "passage_cka_eq": round(float(obs_eq), 5),
        "passage_cka_diff": round(float(obs_diff), 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "sig_gt_0": bool(lo > 0.0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--item65-report",
        type=Path,
        default=JPL_V4 / "exploratory_item65_loo_consensus_r2_report.json",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=JPL_V4 / "exploratory_item128_depth_timing_ripple_report.json",
    )
    args = ap.parse_args()
    t0 = time.time()

    # 1. Exact World Myth Spec 7d / Item 65 subset & folds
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

    ink_tr_48 = ink_d["tr_48"]
    ink_ev_48 = ink_d["ev_48"]
    assert ink_tr_48.shape[1] == len(tr_grps) and ink_ev_48.shape[1] == len(ev_grps)

    raw_other = {m: np.load(E264_DIR / "cache" / f"raw_world_myth_{m}.npz") for m in TEACHERS_5 if m != "inkling2_mini"}
    layer_meta = {}
    for m in TEACHERS_5:
        if m == "inkling2_mini":
            layer_meta[m] = {
                "num_layers_or_visits": 48,
                "depth_to_layer_or_visit": {f"{d}pct": int(RULE_VISITS[d]) for d in ALL_DEPTHS},
            }
        else:
            nl = int(raw_other[m]["num_layers"].item())
            layer_meta[m] = {
                "num_layers_or_visits": nl,
                "depth_to_layer_or_visit": {f"{d}pct": int(raw_other[m][f"visit_{d}"].item()) for d in ALL_DEPTHS},
                "depth_to_rel_pct": {
                    f"{d}pct": round(100.0 * int(raw_other[m][f"visit_{d}"].item()) / max(1, nl - 1), 2)
                    for d in ALL_DEPTHS
                },
            }

    print(
        f"[ITEM128] World Myth Spec 7d subset: {len(uniq_tr)} train ({len(tr_grps)} pts) -> "
        f"{n_ev_groups} eval ({len(ev_grps)} pts), k={K_DIM}, depths={ALL_DEPTHS}",
        flush=True,
    )

    # 2. Load full-width states & compute train-fitted top-256 PCA for every (teacher, depth)
    X_tr_full, X_ev_full = {}, {}
    Z_tr, Z_ev, var256 = {}, {}, {}
    X_ev_pcent = {}  # passage centroids at full width for CKA passage bootstrap
    for m in TEACHERS_5:
        for dep in ALL_DEPTHS:
            if m == "inkling2_mini":
                v = RULE_VISITS[dep]
                xtr = ink_tr_48[v].astype(np.float64)
                xev = ink_ev_48[v].astype(np.float64)
            else:
                xtr = cl._slice_keep(raw_other[m][f"tr_pts_{dep}"], raw_other[m]["tr_cnt"], raw_other[m]["tr_ok"], tr_keep_full).astype(np.float64)
                xev = cl._slice_keep(raw_other[m][f"ev_pts_{dep}"], raw_other[m]["ev_cnt"], raw_other[m]["ev_ok"], ev_keep_full).astype(np.float64)
            ztr, zev, ve = cl.pca_project(xtr, xev, d_out=K_DIM)
            X_tr_full[(m, dep)] = xtr
            X_ev_full[(m, dep)] = xev
            Z_tr[(m, dep)] = ztr
            Z_ev[(m, dep)] = zev
            var256[(m, dep)] = round(float(ve), 5)
            X_ev_pcent[(m, dep)] = _passage_centroids(xev, ev_gids, n_ev_groups)

    print(f"[ITEM128] Loaded & PCA-projected 30 model-depth states in {time.time() - t0:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # PART 128b — 6 x 6 Timing Grid (Procrustes top-256 primary + Full-Width Debiased CKA secondary)
    # ------------------------------------------------------------------
    t_b = time.time()
    all_keys = [(m, d) for m in TEACHERS_5 for d in ALL_DEPTHS]
    key_to_idx = {k: idx for idx, k in enumerate(all_keys)}

    # Full-width debiased linear CKA: 2-fold on train (for train-only j* selection) + exact full eval (2,750 pts)
    tr_f0_mats = {k: X_tr_full[k][tr_folds == 0] for k in all_keys}
    tr_f1_mats = {k: X_tr_full[k][tr_folds == 1] for k in all_keys}
    cka_tr_f0 = _compute_all_pairs_debiased_cka(tr_f0_mats, all_keys)
    cka_tr_f1 = _compute_all_pairs_debiased_cka(tr_f1_mats, all_keys)
    cka_tr_2fold = 0.5 * (cka_tr_f0 + cka_tr_f1)
    cka_ev_full = _compute_all_pairs_debiased_cka(X_ev_full, all_keys)
    del tr_f0_mats, tr_f1_mats
    print(f"[ITEM128b] Computed exact full-width debiased CKA (2-fold train + 2,750-pt eval) in {time.time() - t_b:.1f}s", flush=True)

    pair_fits_proc = {}  # (A, B, di, dj) -> dict
    for A in TEACHERS_5:
        for B in TEACHERS_5:
            if A == B:
                continue
            for di in ALL_DEPTHS:
                for dj in ALL_DEPTHS:
                    pair_fits_proc[(A, B, di, dj)] = _fit_procrustes_train_eval(
                        Z_tr[(A, di)], Z_tr[(B, dj)], Z_ev[(A, di)], Z_ev[(B, dj)], tr_folds, ev_gids, n_ev_groups
                    )

    timing_grid_pairs = {}
    ai_summary_128b = {}
    for A in TEACHERS_5:
        ai_summary_128b[A] = {}
        for di in ALL_DEPTHS:
            ai_summary_128b[A][f"{di}pct"] = {
                "by_target": {},
                "n_targets_shifted_sig_gt_0": 0,
                "mean_eval_gain_over_equal": 0.0,
                "chosen_j_by_target": {},
            }

    n_ordered_cells_total = 0
    n_ordered_cells_shifted = 0
    n_ordered_cells_sig_gt_0 = 0
    for A in TEACHERS_5:
        for B in TEACHERS_5:
            if A == B:
                continue
            pkey = f"{A}__to__{B}"
            proc_eval_mat = np.zeros((6, 6), dtype=np.float64)
            proc_trcv_mat = np.zeros((6, 6), dtype=np.float64)
            cka_eval_mat = np.zeros((6, 6), dtype=np.float64)
            cka_trcv_mat = np.zeros((6, 6), dtype=np.float64)
            by_src_depth = {}
            for ii, di in enumerate(ALL_DEPTHS):
                for jj, dj in enumerate(ALL_DEPTHS):
                    pf = pair_fits_proc[(A, B, di, dj)]
                    proc_eval_mat[ii, jj] = pf["r2_frob"]
                    proc_trcv_mat[ii, jj] = pf["train_cv_r2"]
                    ia, ib = key_to_idx[(A, di)], key_to_idx[(B, dj)]
                    cka_eval_mat[ii, jj] = float(cka_ev_full[ia, ib])
                    cka_trcv_mat[ii, jj] = float(cka_tr_2fold[ia, ib])

                # Train-selected best j (2-fold CV on 600 train passages)
                best_jj_proc = int(np.argmax(proc_trcv_mat[ii]))
                best_dj_proc = ALL_DEPTHS[best_jj_proc]
                oracle_dj_proc = ALL_DEPTHS[int(np.argmax(proc_eval_mat[ii]))]

                pf_best = pair_fits_proc[(A, B, di, best_dj_proc)]
                pf_eq = pair_fits_proc[(A, B, di, di)]
                b_eq = _boot_r2_single(pf_eq["g_sse"], pf_eq["g_sst"], _det_seed(f"128b|eq|{A}|{B}|{di}"))
                b_best = _boot_r2_single(pf_best["g_sse"], pf_best["g_sst"], _det_seed(f"128b|best|{A}|{B}|{di}|{best_dj_proc}"))
                if best_dj_proc == di:
                    diff_proc = {
                        "mean_a": b_eq["r2_frob"],
                        "mean_b": b_eq["r2_frob"],
                        "delta_a_minus_b": 0.0,
                        "ci95": [0.0, 0.0],
                        "excludes_zero": False,
                        "sig_gt_0": False,
                        "sig_lt_0": False,
                    }
                else:
                    diff_proc = s7s._boot_r2_diff(
                        [pf_best["g_sse"]],
                        [pf_best["g_sst"]],
                        [pf_eq["g_sse"]],
                        [pf_eq["g_sst"]],
                        _det_seed(f"128b|diff|{A}|{B}|{di}|{best_dj_proc}"),
                    )

                best_jj_cka = int(np.argmax(cka_trcv_mat[ii]))
                best_dj_cka = ALL_DEPTHS[best_jj_cka]
                oracle_dj_cka = ALL_DEPTHS[int(np.argmax(cka_eval_mat[ii]))]
                cka_boot = _boot_passage_cka_diff(
                    X_ev_pcent[(A, di)],
                    X_ev_pcent[(B, best_dj_cka)],
                    X_ev_pcent[(B, di)],
                    _det_seed(f"128b|cka|{A}|{B}|{di}|{best_dj_cka}"),
                    n_boot=1000,
                )

                n_ordered_cells_total += 1
                if best_dj_proc != di:
                    n_ordered_cells_shifted += 1
                if diff_proc["sig_gt_0"]:
                    n_ordered_cells_sig_gt_0 += 1

                rec_i = {
                    "src_depth_pct": int(di),
                    "procrustes_primary": {
                        "train_chosen_j_pct": int(best_dj_proc),
                        "offset_j_minus_i_pct": int(best_dj_proc - di),
                        "eval_oracle_j_pct_descriptive": int(oracle_dj_proc),
                        "train_cv_r2_at_equal": round(float(proc_trcv_mat[ii, ii]), 5),
                        "train_cv_r2_at_chosen_j": round(float(proc_trcv_mat[ii, best_jj_proc]), 5),
                        "eval_r2_at_equal": b_eq["r2_frob"],
                        "eval_r2_at_equal_ci95": b_eq["ci95"],
                        "eval_r2_at_chosen_j": b_best["r2_frob"],
                        "eval_r2_at_chosen_j_ci95": b_best["ci95"],
                        "eval_gain_over_equal": diff_proc["delta_a_minus_b"],
                        "eval_gain_ci95": diff_proc["ci95"],
                        "eval_gain_sig_gt_0": bool(diff_proc["sig_gt_0"]),
                    },
                    "debiased_cka_fullwidth_secondary": {
                        "train_chosen_j_pct": int(best_dj_cka),
                        "offset_j_minus_i_pct": int(best_dj_cka - di),
                        "eval_oracle_j_pct_descriptive": int(oracle_dj_cka),
                        "train_2fold_cka_at_equal": round(float(cka_trcv_mat[ii, ii]), 5),
                        "train_2fold_cka_at_chosen_j": round(float(cka_trcv_mat[ii, best_jj_cka]), 5),
                        "eval_2750pt_cka_at_equal": round(float(cka_eval_mat[ii, ii]), 5),
                        "eval_2750pt_cka_at_chosen_j": round(float(cka_eval_mat[ii, best_jj_cka]), 5),
                        "eval_2750pt_cka_gain_over_equal": round(float(cka_eval_mat[ii, best_jj_cka] - cka_eval_mat[ii, ii]), 5),
                        "passage_centroid_cka_boot1000": cka_boot,
                    },
                }
                by_src_depth[f"{di}pct"] = rec_i
                ai_summary_128b[A][f"{di}pct"]["by_target"][B] = {
                    "chosen_j_pct": int(best_dj_proc),
                    "eval_gain": diff_proc["delta_a_minus_b"],
                    "eval_gain_ci95": diff_proc["ci95"],
                    "sig_gt_0": bool(diff_proc["sig_gt_0"]),
                    "cka_chosen_j_pct": int(best_dj_cka),
                    "cka_2750_gain": round(float(cka_eval_mat[ii, best_jj_cka] - cka_eval_mat[ii, ii]), 5),
                }
                ai_summary_128b[A][f"{di}pct"]["chosen_j_by_target"][B] = int(best_dj_proc)

            timing_grid_pairs[pkey] = {
                "src": A,
                "tgt": B,
                "depths_pct": list(ALL_DEPTHS),
                "procrustes_eval_r2_grid_6x6": [[round(float(x), 5) for x in row] for row in proc_eval_mat],
                "procrustes_train_cv_r2_grid_6x6": [[round(float(x), 5) for x in row] for row in proc_trcv_mat],
                "cka_eval_2750pt_grid_6x6": [[round(float(x), 5) for x in row] for row in cka_eval_mat],
                "cka_train_2fold_grid_6x6": [[round(float(x), 5) for x in row] for row in cka_trcv_mat],
                "by_src_depth": by_src_depth,
            }

    for A in TEACHERS_5:
        for di in ALL_DEPTHS:
            rec = ai_summary_128b[A][f"{di}pct"]
            gains = [v["eval_gain"] for v in rec["by_target"].values()]
            nsig = sum(1 for v in rec["by_target"].values() if v["sig_gt_0"])
            rec["n_targets_shifted_sig_gt_0"] = int(nsig)
            rec["mean_eval_gain_over_equal"] = round(float(np.mean(gains)), 5)

    print(
        f"[ITEM128b DONE] 20 ordered 6x6 grids finished in {time.time() - t_b:.1f}s | "
        f"shifted={n_ordered_cells_shifted}/{n_ordered_cells_total}, sig_gt_0={n_ordered_cells_sig_gt_0}/{n_ordered_cells_total}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # PART 128c — Is gemma4_31b different, or out of step? (+ other 4 teachers as controls)
    # ------------------------------------------------------------------
    t_c = time.time()
    # Precompute 4-teacher LOO GPA consensus at every (excluded_teacher, consensus_depth)
    loo_cons_tr, loo_cons_ev = {}, {}
    for t in TEACHERS_5:
        others = [o for o in TEACHERS_5 if o != t]
        for c_dep in ALL_DEPTHS:
            ctr, cev = cl.gpa_consensus([Z_tr[(o, c_dep)] for o in others], [Z_ev[(o, c_dep)] for o in others], n_iters=10)
            loo_cons_tr[(t, c_dep)] = ctr
            loo_cons_ev[(t, c_dep)] = cev

    # Load Item 65 report if present for bit-exact parity assertion on the equal-depth diagonal!
    item65_ref = {}
    if args.item65_report.exists():
        d65 = json.loads(args.item65_report.read_text(encoding="utf-8"))
        for t in TEACHERS_5:
            item65_ref[t] = d65["summary_side_by_side_with_census"][t]["loo_r2_by_depth"]

    part128c = {}
    max_item65_diff = 0.0
    for t in TEACHERS_5:
        by_tdep = {}
        n_pass_ridge_primary4 = 0
        n_pass_proc_primary4 = 0
        for t_dep in ALL_DEPTHS:
            ridge_by_c = {}
            proc_by_c = {}
            for c_dep in ALL_DEPTHS:
                rf = s7s._fit_ridge_train_eval(
                    loo_cons_tr[(t, c_dep)], Z_tr[(t, t_dep)], loo_cons_ev[(t, c_dep)], Z_ev[(t, t_dep)],
                    tr_folds, ev_gids, n_ev_groups,
                )
                pf = _fit_procrustes_train_eval(
                    loo_cons_tr[(t, c_dep)], Z_tr[(t, t_dep)], loo_cons_ev[(t, c_dep)], Z_ev[(t, t_dep)],
                    tr_folds, ev_gids, n_ev_groups,
                )
                ridge_by_c[c_dep] = rf
                proc_by_c[c_dep] = pf

            if t in item65_ref:
                diff65 = abs(ridge_by_c[t_dep]["r2_frob"] - float(item65_ref[t][f"{t_dep}pct"]))
                max_item65_diff = max(max_item65_diff, diff65)

            # Train-selected best consensus depth
            best_c_ridge = max(ALL_DEPTHS, key=lambda c: ridge_by_c[c]["train_cv_r2"])
            best_c_proc = max(ALL_DEPTHS, key=lambda c: proc_by_c[c]["train_cv_r2"])

            # Paired passage-bootstrap gain over equal-depth
            if best_c_ridge == t_dep:
                r_diff = {"delta_a_minus_b": 0.0, "ci95": [0.0, 0.0], "sig_gt_0": False}
            else:
                r_diff = s7s._boot_r2_diff(
                    [ridge_by_c[best_c_ridge]["g_sse"]], [ridge_by_c[best_c_ridge]["g_sst"]],
                    [ridge_by_c[t_dep]["g_sse"]], [ridge_by_c[t_dep]["g_sst"]],
                    _det_seed(f"128c|ridge|{t}|{t_dep}|{best_c_ridge}"),
                )
            if best_c_proc == t_dep:
                p_diff = {"delta_a_minus_b": 0.0, "ci95": [0.0, 0.0], "sig_gt_0": False}
            else:
                p_diff = s7s._boot_r2_diff(
                    [proc_by_c[best_c_proc]["g_sse"]], [proc_by_c[best_c_proc]["g_sst"]],
                    [proc_by_c[t_dep]["g_sse"]], [proc_by_c[t_dep]["g_sst"]],
                    _det_seed(f"128c|proc|{t}|{t_dep}|{best_c_proc}"),
                )

            pass_ridge = bool(r_diff["delta_a_minus_b"] >= 0.10 and r_diff["ci95"][0] > 0.0)
            pass_proc = bool(p_diff["delta_a_minus_b"] >= 0.10 and p_diff["ci95"][0] > 0.0)
            if t_dep in PRIMARY_DEPTHS:
                if pass_ridge:
                    n_pass_ridge_primary4 += 1
                if pass_proc:
                    n_pass_proc_primary4 += 1

            by_tdep[f"{t_dep}pct"] = {
                "target_depth_pct": int(t_dep),
                "ridge_item65_comparator": {
                    "equal_depth_r2": ridge_by_c[t_dep]["r2_frob"],
                    "by_consensus_depth_eval_r2": {f"{c}pct": ridge_by_c[c]["r2_frob"] for c in ALL_DEPTHS},
                    "by_consensus_depth_train_cv_r2": {f"{c}pct": ridge_by_c[c]["train_cv_r2"] for c in ALL_DEPTHS},
                    "train_chosen_consensus_depth_pct": int(best_c_ridge),
                    "eval_r2_at_train_chosen": ridge_by_c[best_c_ridge]["r2_frob"],
                    "eval_gain_over_equal": r_diff["delta_a_minus_b"],
                    "eval_gain_ci95": r_diff["ci95"],
                    "beats_equal_by_ge_0p10_ci_gt_0": pass_ridge,
                },
                "procrustes_sec41_comparator": {
                    "equal_depth_r2": proc_by_c[t_dep]["r2_frob"],
                    "by_consensus_depth_eval_r2": {f"{c}pct": proc_by_c[c]["r2_frob"] for c in ALL_DEPTHS},
                    "by_consensus_depth_train_cv_r2": {f"{c}pct": proc_by_c[c]["train_cv_r2"] for c in ALL_DEPTHS},
                    "train_chosen_consensus_depth_pct": int(best_c_proc),
                    "eval_r2_at_train_chosen": proc_by_c[best_c_proc]["r2_frob"],
                    "eval_gain_over_equal": p_diff["delta_a_minus_b"],
                    "eval_gain_ci95": p_diff["ci95"],
                    "beats_equal_by_ge_0p10_ci_gt_0": pass_proc,
                },
                "_equal_ridge_fit": ridge_by_c[t_dep],
                "_equal_proc_fit": proc_by_c[t_dep],
            }

        verdict_ridge = "out of step" if n_pass_ridge_primary4 >= 2 else "different, not out of step"
        verdict_proc = "out of step" if n_pass_proc_primary4 >= 2 else "different, not out of step"
        part128c[t] = {
            "role": "primary_target" if t == "gemma4_31b" else "control_teacher",
            "primary_depths_50_90_pass_count_ridge": int(n_pass_ridge_primary4),
            "verdict_ridge_item65": verdict_ridge,
            "primary_depths_50_90_pass_count_procrustes": int(n_pass_proc_primary4),
            "verdict_procrustes_sec41": verdict_proc,
            "by_target_depth": by_tdep,
        }
        print(
            f"  [128c {t:14s}] Ridge={verdict_ridge} ({n_pass_ridge_primary4}/4) | "
            f"Proc={verdict_proc} ({n_pass_proc_primary4}/4) | "
            + " ".join(
                f"d{d}:c{by_tdep[f'{d}pct']['ridge_item65_comparator']['train_chosen_consensus_depth_pct']}"
                f"({by_tdep[f'{d}pct']['ridge_item65_comparator']['eval_gain_over_equal']:+.3f})"
                for d in PRIMARY_DEPTHS
            ),
            flush=True,
        )

    assert max_item65_diff < 1e-4, f"Item 65 equal-depth diagonal mismatch: max_abs_diff={max_item65_diff}"
    print(f"[ITEM128c DONE] Exact Item 65 parity verified (max_abs_diff={max_item65_diff:.2e}) in {time.time() - t_c:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # PART 128d — Re-timed Consensus (Schedule A: single common schedule + Schedule B: per-target donor-matched)
    # ------------------------------------------------------------------
    t_d = time.time()
    # Build Schedule A: for each reference depth d_ref, each teacher m chooses d*(m, d_ref) maximizing
    # 2-fold train-CV Procrustes R^2 predicting the other 4 teachers' train LOO consensus at d_ref
    # (strictly train-only; m never enters its own reference target!).
    schedule_a_depths = {}  # d_ref -> {m: d_star}
    for d_ref in ALL_DEPTHS:
        schedule_a_depths[d_ref] = {}
        for m in TEACHERS_5:
            best_d, best_cv = d_ref, -1e9
            for d_cand in ALL_DEPTHS:
                pf_c = _fit_procrustes_train_eval(
                    Z_tr[(m, d_cand)], loo_cons_tr[(m, d_ref)],
                    Z_ev[(m, d_cand)], loo_cons_ev[(m, d_ref)],
                    tr_folds, ev_gids, n_ev_groups,
                )
                if pf_c["train_cv_r2"] > best_cv:
                    best_cv = pf_c["train_cv_r2"]
                    best_d = d_cand
            schedule_a_depths[d_ref][m] = int(best_d)

    # Evaluate Schedule A LOO consensus vs Item 65 equal-depth at every depth
    retimed_sched_a = {}
    retimed_sched_b = {}
    for d_ref in ALL_DEPTHS:
        dk = f"{d_ref}pct"
        retimed_sched_a[dk] = {
            "reference_depth_pct": int(d_ref),
            "train_chosen_teacher_depths": {m: int(schedule_a_depths[d_ref][m]) for m in TEACHERS_5},
            "any_teacher_shifted": any(schedule_a_depths[d_ref][m] != d_ref for m in TEACHERS_5),
            "by_heldout_teacher": {},
        }
        retimed_sched_b[dk] = {
            "target_depth_pct": int(d_ref),
            "by_heldout_teacher": {},
        }
        for t in TEACHERS_5:
            others = [o for o in TEACHERS_5 if o != t]
            eq_rf = part128c[t]["by_target_depth"][dk]["_equal_ridge_fit"]
            eq_pf = part128c[t]["by_target_depth"][dk]["_equal_proc_fit"]

            # Schedule A LOO consensus (from other 4 at schedule_a_depths[d_ref][o])
            sa_tr, sa_ev = cl.gpa_consensus(
                [Z_tr[(o, schedule_a_depths[d_ref][o])] for o in others],
                [Z_ev[(o, schedule_a_depths[d_ref][o])] for o in others],
                n_iters=10,
            )
            # Predicting held-out t at d_ref (exact Item 65 target)
            rf_a_at_ref = s7s._fit_ridge_train_eval(sa_tr, Z_tr[(t, d_ref)], sa_ev, Z_ev[(t, d_ref)], tr_folds, ev_gids, n_ev_groups)
            pf_a_at_ref = _fit_procrustes_train_eval(sa_tr, Z_tr[(t, d_ref)], sa_ev, Z_ev[(t, d_ref)], tr_folds, ev_gids, n_ev_groups)
            if all(schedule_a_depths[d_ref][o] == d_ref for o in others):
                diff_a_r = {"delta_a_minus_b": 0.0, "ci95": [0.0, 0.0], "sig_gt_0": False}
                diff_a_p = {"delta_a_minus_b": 0.0, "ci95": [0.0, 0.0], "sig_gt_0": False}
            else:
                diff_a_r = s7s._boot_r2_diff(
                    [rf_a_at_ref["g_sse"]], [rf_a_at_ref["g_sst"]],
                    [eq_rf["g_sse"]], [eq_rf["g_sst"]],
                    _det_seed(f"128dA|r|{d_ref}|{t}"),
                )
                diff_a_p = s7s._boot_r2_diff(
                    [pf_a_at_ref["g_sse"]], [pf_a_at_ref["g_sst"]],
                    [eq_pf["g_sse"]], [eq_pf["g_sst"]],
                    _det_seed(f"128dA|p|{d_ref}|{t}"),
                )

            # Secondary: predicting held-out t at its own common-schedule depth d*(t, d_ref)
            dt_star = schedule_a_depths[d_ref][t]
            rf_a_at_dt = s7s._fit_ridge_train_eval(sa_tr, Z_tr[(t, dt_star)], sa_ev, Z_ev[(t, dt_star)], tr_folds, ev_gids, n_ev_groups)
            diff_a_dt_vs_eqref = s7s._boot_r2_diff(
                [rf_a_at_dt["g_sse"]], [rf_a_at_dt["g_sst"]],
                [eq_rf["g_sse"]], [eq_rf["g_sst"]],
                _det_seed(f"128dAdt|r|{d_ref}|{t}|{dt_star}"),
            )

            retimed_sched_a[dk]["by_heldout_teacher"][t] = {
                "donor_depths_used": {o: int(schedule_a_depths[d_ref][o]) for o in others},
                "item65_equal_ridge_r2": eq_rf["r2_frob"],
                "retimed_to_t_at_dref_ridge_r2": rf_a_at_ref["r2_frob"],
                "delta_vs_item65_ridge": diff_a_r["delta_a_minus_b"],
                "delta_vs_item65_ridge_ci95": diff_a_r["ci95"],
                "sig_gt_0_ridge": bool(diff_a_r["sig_gt_0"]),
                "item65_equal_proc_r2": eq_pf["r2_frob"],
                "retimed_to_t_at_dref_proc_r2": pf_a_at_ref["r2_frob"],
                "delta_vs_item65_proc": diff_a_p["delta_a_minus_b"],
                "delta_vs_item65_proc_ci95": diff_a_p["ci95"],
                "t_own_schedule_depth_pct": int(dt_star),
                "retimed_to_t_at_own_sched_ridge_r2": rf_a_at_dt["r2_frob"],
                "delta_own_sched_vs_item65_dref_ridge": diff_a_dt_vs_eqref["delta_a_minus_b"],
                "delta_own_sched_vs_item65_dref_ci95": diff_a_dt_vs_eqref["ci95"],
            }

            # Schedule B: target-specific per-donor train-best depth predicting t @ d_ref
            donor_b_depths = {}
            for o in others:
                donor_b_depths[o] = int(max(ALL_DEPTHS, key=lambda d_o: pair_fits_proc[(o, t, d_o, d_ref)]["train_cv_r2"]))
            sb_tr, sb_ev = cl.gpa_consensus(
                [Z_tr[(o, donor_b_depths[o])] for o in others],
                [Z_ev[(o, donor_b_depths[o])] for o in others],
                n_iters=10,
            )
            rf_b = s7s._fit_ridge_train_eval(sb_tr, Z_tr[(t, d_ref)], sb_ev, Z_ev[(t, d_ref)], tr_folds, ev_gids, n_ev_groups)
            pf_b = _fit_procrustes_train_eval(sb_tr, Z_tr[(t, d_ref)], sb_ev, Z_ev[(t, d_ref)], tr_folds, ev_gids, n_ev_groups)
            if all(donor_b_depths[o] == d_ref for o in others):
                diff_b_r = {"delta_a_minus_b": 0.0, "ci95": [0.0, 0.0], "sig_gt_0": False}
                diff_b_p = {"delta_a_minus_b": 0.0, "ci95": [0.0, 0.0], "sig_gt_0": False}
            else:
                diff_b_r = s7s._boot_r2_diff(
                    [rf_b["g_sse"]], [rf_b["g_sst"]],
                    [eq_rf["g_sse"]], [eq_rf["g_sst"]],
                    _det_seed(f"128dB|r|{d_ref}|{t}"),
                )
                diff_b_p = s7s._boot_r2_diff(
                    [pf_b["g_sse"]], [pf_b["g_sst"]],
                    [eq_pf["g_sse"]], [eq_pf["g_sst"]],
                    _det_seed(f"128dB|p|{d_ref}|{t}"),
                )
            retimed_sched_b[dk]["by_heldout_teacher"][t] = {
                "donor_depths_used": donor_b_depths,
                "any_donor_shifted": any(v != d_ref for v in donor_b_depths.values()),
                "item65_equal_ridge_r2": eq_rf["r2_frob"],
                "retimed_ridge_r2": rf_b["r2_frob"],
                "delta_vs_item65_ridge": diff_b_r["delta_a_minus_b"],
                "delta_vs_item65_ridge_ci95": diff_b_r["ci95"],
                "sig_gt_0_ridge": bool(diff_b_r["sig_gt_0"]),
                "item65_equal_proc_r2": eq_pf["r2_frob"],
                "retimed_proc_r2": pf_b["r2_frob"],
                "delta_vs_item65_proc": diff_b_p["delta_a_minus_b"],
                "delta_vs_item65_proc_ci95": diff_b_p["ci95"],
                "sig_gt_0_proc": bool(diff_b_p["sig_gt_0"]),
            }

        # Mean across 5 teachers at this depth
        retimed_sched_a[dk]["mean_5teacher_item65_ridge_r2"] = round(
            float(np.mean([retimed_sched_a[dk]["by_heldout_teacher"][t]["item65_equal_ridge_r2"] for t in TEACHERS_5])), 5
        )
        retimed_sched_a[dk]["mean_5teacher_retimed_at_dref_ridge_r2"] = round(
            float(np.mean([retimed_sched_a[dk]["by_heldout_teacher"][t]["retimed_to_t_at_dref_ridge_r2"] for t in TEACHERS_5])), 5
        )
        retimed_sched_b[dk]["mean_5teacher_item65_ridge_r2"] = retimed_sched_a[dk]["mean_5teacher_item65_ridge_r2"]
        retimed_sched_b[dk]["mean_5teacher_retimed_ridge_r2"] = round(
            float(np.mean([retimed_sched_b[dk]["by_heldout_teacher"][t]["retimed_ridge_r2"] for t in TEACHERS_5])), 5
        )
    print(f"[ITEM128d DONE] Schedule A + Schedule B re-timed consensus finished in {time.time() - t_d:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # PART 128e — The step itself (adjacent centered depth steps, descriptive, no verdict)
    # ------------------------------------------------------------------
    t_e = time.time()
    part128e = {}
    for d1, d2 in ADJ_PAIRS:
        pkey = f"{d1}to{d2}pct"
        Z_step_tr, Z_step_ev, step_var256 = {}, {}, {}
        active = []
        skipped = {}
        for m in TEACHERS_5:
            x1_tr, x1_ev = X_tr_full[(m, d1)], X_ev_full[(m, d1)]
            x2_tr, x2_ev = X_tr_full[(m, d2)], X_ev_full[(m, d2)]
            mu1 = x1_tr.mean(axis=0, keepdims=True)
            mu2 = x2_tr.mean(axis=0, keepdims=True)
            s_tr = (x2_tr - mu2) - (x1_tr - mu1)
            s_ev = (x2_ev - mu2) - (x1_ev - mu1)
            if float(np.linalg.norm(s_tr, "fro")) < 1e-12:
                skipped[m] = (
                    f"zero_step_identical_visit (d{d1}={RULE_VISITS.get(d1)}, d{d2}={RULE_VISITS.get(d2)}); "
                    "excluded from this step's LOO consensus"
                )
                continue
            ztr, zev, ve = cl.pca_project(s_tr, s_ev, d_out=K_DIM)
            Z_step_tr[m], Z_step_ev[m], step_var256[m] = ztr, zev, round(float(ve), 5)
            active.append(m)

        by_t_step = {}
        for m in TEACHERS_5:
            st_d1_r = part128c[m]["by_target_depth"][f"{d1}pct"]["ridge_item65_comparator"]["equal_depth_r2"]
            st_d2_r = part128c[m]["by_target_depth"][f"{d2}pct"]["ridge_item65_comparator"]["equal_depth_r2"]
            st_d1_p = part128c[m]["by_target_depth"][f"{d1}pct"]["procrustes_sec41_comparator"]["equal_depth_r2"]
            st_d2_p = part128c[m]["by_target_depth"][f"{d2}pct"]["procrustes_sec41_comparator"]["equal_depth_r2"]
            if m in skipped:
                by_t_step[m] = {
                    "status": "SKIPPED_ZERO_STEP",
                    "reason": skipped[m],
                    "state_loo_r2_ridge_d1": st_d1_r,
                    "state_loo_r2_ridge_d2": st_d2_r,
                    "state_loo_r2_proc_d1": st_d1_p,
                    "state_loo_r2_proc_d2": st_d2_p,
                }
                continue
            others = [o for o in active if o != m]
            ltr, lev = cl.gpa_consensus([Z_step_tr[o] for o in others], [Z_step_ev[o] for o in others], n_iters=10)
            rf_s = s7s._fit_ridge_train_eval(ltr, Z_step_tr[m], lev, Z_step_ev[m], tr_folds, ev_gids, n_ev_groups)
            pf_s = _fit_procrustes_train_eval(ltr, Z_step_tr[m], lev, Z_step_ev[m], tr_folds, ev_gids, n_ev_groups)
            br = _boot_r2_single(rf_s["g_sse"], rf_s["g_sst"], _det_seed(f"128e|r|{d1}|{d2}|{m}"))
            bp = _boot_r2_single(pf_s["g_sse"], pf_s["g_sst"], _det_seed(f"128e|p|{d1}|{d2}|{m}"))
            by_t_step[m] = {
                "status": "OK",
                "n_loo_donors": len(others),
                "step_train_var256": step_var256[m],
                "step_loo_r2_ridge": br["r2_frob"],
                "step_loo_r2_ridge_ci95": br["ci95"],
                "step_loo_r2_proc": bp["r2_frob"],
                "step_loo_r2_proc_ci95": bp["ci95"],
                "state_loo_r2_ridge_d1": st_d1_r,
                "state_loo_r2_ridge_d2": st_d2_r,
                "state_loo_r2_proc_d1": st_d1_p,
                "state_loo_r2_proc_d2": st_d2_p,
            }

        part128e[pkey] = {
            "earlier_depth_pct": int(d1),
            "later_depth_pct": int(d2),
            "active_teachers": active,
            "skipped_teachers": skipped,
            "mean_active_step_loo_r2_ridge": round(float(np.mean([by_t_step[m]["step_loo_r2_ridge"] for m in active])), 5),
            "mean_active_step_loo_r2_proc": round(float(np.mean([by_t_step[m]["step_loo_r2_proc"] for m in active])), 5),
            "by_teacher": by_t_step,
        }
        print(
            f"  [128e {d1:2d}->{d2:2d}%] n_active={len(active)} | "
            + " ".join(f"{m}:{by_t_step[m]['step_loo_r2_ridge']:.4f}" for m in active),
            flush=True,
        )
    print(f"[ITEM128e DONE] Adjacent depth steps finished in {time.time() - t_e:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # PART 128f — Link to Item 71 (gemma4_31b L42=71%, qwen38_27b L28=44%)
    # ------------------------------------------------------------------
    def _rank_in_grid(mat_6x6: list, row_idx: int, col_idx: int) -> dict:
        arr = np.asarray(mat_6x6, dtype=np.float64)
        val = float(arr[row_idx, col_idx])
        rank_36 = int(np.sum(arr > val) + 1)
        rank_row = int(np.sum(arr[row_idx] > val) + 1)
        rank_col = int(np.sum(arr[:, col_idx] > val) + 1)
        return {"value": round(val, 5), "rank_of_36": rank_36, "rank_in_row_of_6": rank_row, "rank_in_col_of_6": rank_col}

    g2q = timing_grid_pairs["gemma4_31b__to__qwen38_27b"]
    q2g = timing_grid_pairs["qwen38_27b__to__gemma4_31b"]
    i70 = ALL_DEPTHS.index(70)
    i50 = ALL_DEPTHS.index(50)
    i30 = ALL_DEPTHS.index(30)
    part128f = {
        "item71_layer_choice": {
            "gemma4_31b": "L42 of 60 (0-indexed 42/59 = 71.2%, nearest cached grid point = 70% [L41 = 69.5%])",
            "qwen38_27b": "L28 of 64 (0-indexed 28/63 = 44.4%, bracketed by cached 50% [L32 = 50.8%, nearest] and 30% [L19 = 30.2%])",
        },
        "gemma_to_qwen38": {
            "gemma70_to_qwen50_nearest_to_item71_proc": _rank_in_grid(g2q["procrustes_eval_r2_grid_6x6"], i70, i50),
            "gemma70_to_qwen30_bracket_proc": _rank_in_grid(g2q["procrustes_eval_r2_grid_6x6"], i70, i30),
            "gemma70_to_qwen70_equal_depth_proc": _rank_in_grid(g2q["procrustes_eval_r2_grid_6x6"], i70, i70),
            "gemma70_train_chosen_j_proc": g2q["by_src_depth"]["70pct"]["procrustes_primary"],
            "gemma70_to_qwen50_nearest_to_item71_cka": _rank_in_grid(g2q["cka_eval_2750pt_grid_6x6"], i70, i50),
            "gemma70_to_qwen30_bracket_cka": _rank_in_grid(g2q["cka_eval_2750pt_grid_6x6"], i70, i30),
            "gemma70_to_qwen70_equal_depth_cka": _rank_in_grid(g2q["cka_eval_2750pt_grid_6x6"], i70, i70),
            "gemma70_train_chosen_j_cka": g2q["by_src_depth"]["70pct"]["debiased_cka_fullwidth_secondary"],
        },
        "qwen38_to_gemma": {
            "qwen50_to_gemma70_nearest_to_item71_proc": _rank_in_grid(q2g["procrustes_eval_r2_grid_6x6"], i50, i70),
            "qwen30_to_gemma70_bracket_proc": _rank_in_grid(q2g["procrustes_eval_r2_grid_6x6"], i30, i70),
            "qwen70_to_gemma70_equal_depth_proc": _rank_in_grid(q2g["procrustes_eval_r2_grid_6x6"], i70, i70),
            "qwen50_train_chosen_j_proc": q2g["by_src_depth"]["50pct"]["procrustes_primary"],
            "qwen50_to_gemma70_nearest_to_item71_cka": _rank_in_grid(q2g["cka_eval_2750pt_grid_6x6"], i50, i70),
            "qwen70_to_gemma70_equal_depth_cka": _rank_in_grid(q2g["cka_eval_2750pt_grid_6x6"], i70, i70),
        },
    }

    # Clean private fit arrays from part128c before serializing JSON
    for t in TEACHERS_5:
        for dk in list(part128c[t]["by_target_depth"].keys()):
            part128c[t]["by_target_depth"][dk].pop("_equal_ridge_fit", None)
            part128c[t]["by_target_depth"][dk].pop("_equal_proc_fit", None)

    # ------------------------------------------------------------------
    # PART 128g — Dynamic Consistent-Offset Detection & Agenda Consequence (AGENDA ONLY)
    # ------------------------------------------------------------------
    gemma_verdict_ridge = part128c["gemma4_31b"]["verdict_ridge_item65"]
    gemma_verdict_proc = part128c["gemma4_31b"]["verdict_procrustes_sec41"]
    # Consistent offsets criterion: either 128c labels any teacher "out of step" OR >=25% of ordered (A,B,i)
    # cells show a train-selected off-diagonal depth with eval gain CI strictly > 0 AND mean Schedule B gain > 0.01
    sched_b_deltas = [
        retimed_sched_b[f"{d}pct"]["by_heldout_teacher"][t]["delta_vs_item65_ridge"]
        for d in PRIMARY_DEPTHS
        for t in TEACHERS_5
    ]
    sched_b_sig_pos = sum(
        1 for d in PRIMARY_DEPTHS for t in TEACHERS_5
        if retimed_sched_b[f"{d}pct"]["by_heldout_teacher"][t]["sig_gt_0_ridge"]
    )
    sched_a_sig_pos = sum(
        1 for d in PRIMARY_DEPTHS for t in TEACHERS_5
        if retimed_sched_a[f"{d}pct"]["by_heldout_teacher"][t]["sig_gt_0_ridge"]
    )
    consistent_offsets = bool(
        any(part128c[t]["verdict_ridge_item65"] == "out of step" for t in TEACHERS_5)
        or (n_ordered_cells_sig_gt_0 >= int(0.25 * n_ordered_cells_total) and float(np.mean(sched_b_deltas)) >= 0.01)
    )
    part128g = {
        "agenda_only_no_training_no_paper": True,
        "consistent_offsets_detected": consistent_offsets,
        "add_retimed_targets_to_wave2_hard_stop_agenda": consistent_offsets,
        "diagnostics": {
            "gemma4_31b_128c_verdict_ridge": gemma_verdict_ridge,
            "gemma4_31b_128c_verdict_proc": gemma_verdict_proc,
            "ordered_cells_train_shifted_of_120": f"{n_ordered_cells_shifted}/{n_ordered_cells_total}",
            "ordered_cells_eval_gain_sig_gt_0_of_120": f"{n_ordered_cells_sig_gt_0}/{n_ordered_cells_total}",
            "sched_a_primary_50_90_sig_gt_0_of_20": f"{sched_a_sig_pos}/20",
            "sched_b_primary_50_90_sig_gt_0_of_20": f"{sched_b_sig_pos}/20",
            "sched_b_primary_50_90_mean_delta_ridge": round(float(np.mean(sched_b_deltas)), 5),
        },
        "agenda_entry": (
            "ADDED to HARD STOP Wave 2 agenda: 're-timed targets' (teacher depth chosen per student block from the grid, "
            "in place of equal relative depth). Nothing trains now; nothing enters paper/."
            if consistent_offsets
            else "NOT triggered: offsets did not meet the consistent-offset threshold; equal-depth targets remain baseline on HARD STOP Wave 2 agenda."
        ),
    }

    # Dynamic findings summary (Item 99: computed strictly from reported values)
    findings = [
        f"128b timing grid (20 ordered pairs x 6 depths = {n_ordered_cells_total} cells): "
        f"{n_ordered_cells_shifted}/{n_ordered_cells_total} cells chose an off-diagonal depth on train (2-fold CV), "
        f"and {n_ordered_cells_sig_gt_0}/{n_ordered_cells_total} beat equal-depth on held-out eval with 95% CI > 0.",
        f"128c gemma4_31b verdict (50/70/85/90%): Ridge (Item 65 comparator) = '{gemma_verdict_ridge}' "
        f"({part128c['gemma4_31b']['primary_depths_50_90_pass_count_ridge']}/4 depths >= +0.10 with CI > 0); "
        f"Procrustes (Sec. 4.1 comparator) = '{gemma_verdict_proc}' "
        f"({part128c['gemma4_31b']['primary_depths_50_90_pass_count_procrustes']}/4 depths >= +0.10 with CI > 0).",
        f"128c exact Item 65 parity on equal-depth Ridge diagonal: max_abs_diff = {max_item65_diff:.6f}.",
        f"128d re-timed consensus (50-90%): Schedule A (common reference schedule) sig > Item 65 in {sched_a_sig_pos}/20 cells; "
        f"Schedule B (per-target donor-matched) sig > Item 65 in {sched_b_sig_pos}/20 cells (mean delta {float(np.mean(sched_b_deltas)):+.5f}).",
        f"128f Item 71 link: on gemma4_31b -> qwen38_27b Procrustes grid, gemma70->qwen50 (nearest to L42->L28) = "
        f"{part128f['gemma_to_qwen38']['gemma70_to_qwen50_nearest_to_item71_proc']['value']:.5f} "
        f"(rank {part128f['gemma_to_qwen38']['gemma70_to_qwen50_nearest_to_item71_proc']['rank_in_row_of_6']}/6 in gemma70 row) "
        f"vs equal-depth gemma70->qwen70 = {part128f['gemma_to_qwen38']['gemma70_to_qwen70_equal_depth_proc']['value']:.5f}.",
        f"128g agenda consequence: consistent_offsets_detected={consistent_offsets} -> {part128g['agenda_entry']}",
    ]

    report = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Item 128 (Referee Note — Depth Timing Between Models / 'the ripple', CPU Only, Cached World Myth 600 train / 380 eval)",
        "author_hypothesis_128a_stated_before_data": (
            "the shared shape moves through the layers, and models need not be at the same stage at the same relative "
            "depth. Comparing snapshots at equal relative depth may therefore understate what is shared."
        ),
        "dataset": "world_myth_spec7d_600tr_380ev",
        "n_train_passages": len(uniq_tr),
        "n_train_points": len(tr_grps),
        "n_eval_passages": n_ev_groups,
        "n_eval_points": len(ev_grps),
        "k_dim": K_DIM,
        "teachers": list(TEACHERS_5),
        "depths_pct": list(ALL_DEPTHS),
        "layer_metadata": layer_meta,
        "item65_equal_depth_max_abs_diff": round(float(max_item65_diff), 7),
        "part_128b_timing_grid": {
            "ordered_pair_count": len(timing_grid_pairs),
            "n_cells_total": n_ordered_cells_total,
            "n_cells_train_shifted": n_ordered_cells_shifted,
            "n_cells_eval_gain_sig_gt_0": n_ordered_cells_sig_gt_0,
            "summary_by_src_model_depth": ai_summary_128b,
            "by_ordered_pair": timing_grid_pairs,
        },
        "part_128c_gemma_different_or_out_of_step": part128c,
        "part_128d_retimed_consensus": {
            "schedule_a_common_reference_primary": retimed_sched_a,
            "schedule_b_per_target_donor_matched_secondary": retimed_sched_b,
        },
        "part_128e_adjacent_steps_descriptive": part128e,
        "part_128f_item71_link": part128f,
        "part_128g_agenda_consequence": part128g,
        "findings": findings,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_sec": round(time.time() - t0, 2),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM128 COMPLETE] Saved {args.out_json} in {report['elapsed_sec']}s", flush=True)
    for line in findings:
        print("  *", line, flush=True)


if __name__ == "__main__":
    main()
