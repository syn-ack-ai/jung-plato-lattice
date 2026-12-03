#!/usr/bin/env python3
"""
Exploratory Item 170b (Referee Note 2026-12-03 08:55 PT — after Item 170):
Matched-Width Check (V0 GPA vs V3 SRM at equal k in {256, 384, 512}, v_in >= k + 128)
and Extended SRM Held-Out-Likelihood Dimension Grid {64, 128, 256, 384, 512, 768, 1024}
on Cached Section 4.1 Clause-End States (CPU-Only, Low-RAM Block Streaming, ZERO Training).

STATUS: EXPLORATORY_UNREGISTERED (CPU-only; pre-committed BEFORE running; ZERO paper/ edits;
ZERO corpus text in git).

Exact Protocol (identical data, split, depths, and 31 leave-one-family-out cells as Items 169 & 170):
  - Fixed Target Space: Left-out target Y256_ev[t] is ALWAYS fixed at k_target = 256 (exact Item 169/170
    PCA basis), making V0(256), V0(384), V0(512) and V3(256), V3(384), V3(512) strictly comparable on
    the exact same target SST (contrasted with Section 4.1's k-sensitivity bullet where target PCA
    varied with k).
  - Part 1 — Matched-Width Comparison (k in {256, 384, 512}):
      * V0(k): Paper's exact 10-round GPA built on remaining families' top-k training PCs.
               At k = 256, asserted exact parity (max_abs_diff <= 1e-5) vs Items 169 & 170 on 31/31 cells.
      * V3(k): Direct exact EM Chen et al. (2015) SRM fitted on 100% of remaining families' train rows
               with v_in = k + 128 (384 for k=256; 512 for k=384 [exact match with Item 170]; 640 for k=512).
      * Scored on Y256_ev[t] with ridge (3-fold inner group CV), procrustes (rotation + global scale),
        and whitened_procrustes, plus linear CKA, mismatched-passage control, and 10,000-draw paired
        passage-grouped bootstrap 95% CIs for:
          - V3(k) - V0(k) at each equal k in {256, 384, 512},
          - V0(384) - V0(256) and V0(512) - V0(256),
          - V3(384) - V3(256) and V3(512) - V3(256),
          - Each frame minus best single remaining family (k=256).
  - Part 2 — SRM Extended Held-Out-Likelihood Dimension Grid {64, 128, 256, 384, 512, 768, 1024}:
      * Fixed v_in = 1152 (= 1024 + 128) across ALL 7 candidate k values so all 7 marginal Gaussian
        log-likelihoods evaluate the exact same M x 1152 validation space on the contiguous 80/20
        inner split of training rows (ZERO eval leakage).
      * Reports all 7 held-out log-likelihoods and chosen_k_ext per cell (all 31 cells).

Locked Readings (Referee's; Benjamin can strike; pre-committed BEFORE running):
  - "SRM's generative model beats GPA" ONLY IF V3(k) beats V0(k) on ridge R2_frob by > 0.01 with
    95% CI excluding 0 at EQUAL k in >= 16/31 cells.
  - "the shared space is wider than 256" IF V0(384) OR V0(512) beats V0(256) on ridge R2_frob by
    > 0.01 with 95% CI excluding 0 in >= 16/31 cells.
  - Report SRM's chosen k per cell on {64, 128, 256, 384, 512, 768, 1024}.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Iterator

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[4]
FLUENT_DIR = REPO_ROOT / "bench" / "archetypes" / "fluent"
for _p in (str(SCRIPT_DIR), str(FLUENT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import plato_data as pd_mod  # noqa: E402
import run_pca_robustness_and_gcca_spectrum_cpu as pr  # noqa: E402
import run_exploratory_item169_sec41_frame_and_stretch_cpu as i169  # noqa: E402
import run_exploratory_item170_sec41_advanced_gpa_cpu as i170  # noqa: E402

K_TARGET = 256
MATCHED_KS = (256, 384, 512)
SRM_EXT_V_IN = 1152  # >= 1024 + 128, identical observation space across entire extended grid
SRM_EXT_K_GRID = (64, 128, 256, 384, 512, 768, 1024)
SRM_EXT_MAX_ITERS = 20
SRM_EXT_TOL = 1e-4
N_BOOT = i169.N_BOOT


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _fit_nested_pca_top_k(X_tr: np.ndarray, X_ev: np.ndarray, k_max: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute centered covariance eigenvectors ONCE up to k_max; slicing Z_tr[:, :k] and scaling by
    train RMS is algebraically bit-identical to `pd_mod.pca_project(X_tr, X_ev, d_out=k)`."""
    X_tr64 = np.asarray(X_tr, dtype=np.float64)
    X_ev64 = np.asarray(X_ev, dtype=np.float64)
    mu = X_tr64.mean(axis=0, keepdims=True)
    Xc = X_tr64 - mu
    cov = (Xc.T @ Xc) / float(len(Xc))
    vals, vecs = np.linalg.eigh(cov)
    idx = np.argsort(vals)[::-1][:k_max]
    V = vecs[:, idx]
    Z_tr_raw = Xc @ V
    Z_ev_raw = (X_ev64 - mu) @ V
    tot_var = max(1e-12, float(vals.sum()))
    cum_var = np.cumsum(vals[idx]) / tot_var
    return Z_tr_raw, Z_ev_raw, cum_var


def _slice_rms_norm(Z_tr_raw: np.ndarray, Z_ev_raw: np.ndarray, d_out: int) -> tuple[np.ndarray, np.ndarray]:
    Zt = Z_tr_raw[:, :d_out]
    Ze = Z_ev_raw[:, :d_out]
    rms = max(1e-12, float(np.sqrt(np.mean(Zt ** 2))))
    return Zt / rms, Ze / rms


def iter_sec41_blocks_streaming(k_max: int = SRM_EXT_V_IN) -> tuple[tuple[Any, ...], Iterator[tuple[str, int, list[str], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]]]:
    """Stream exact Section 4.1 blocks ONE depth at a time, projecting each model directly to top-k_max
    PCA and freeing raw 4096-dim float64 arrays immediately (peak RSS ~1.8 GiB instead of ~14 GiB!)."""
    train_rows = [json.loads(ln) for ln in open(pr.PLATO_DIR / "passages.jsonl")]
    eval_rows = [json.loads(ln) for ln in open(pr.PLATO_DIR / "eval_passages.jsonl")]
    tk = pd_mod.load_bpe8k()
    bpe_enc = lambda s: tk.encode(s).ids

    ref50 = np.load(pr.D50_DIR / "raw50_gemma4_e4b.npz")
    neut_set = set(int(i) for i in ref50["tr_neut_idx"].astype(np.int32).tolist())
    del ref50

    # Precompute eval metadata and Random(2288) domain-stratified 2-fold group split from 30% raw headers
    raw30_meta = {}
    for k in pr.SEC41_ALL7:
        with np.load(pr.PLATO_DIR / f"raw_{k}.npz") as d:
            raw30_meta[k] = {
                "tr_ok": d["tr_ok"].copy(),
                "tr_cnt": d["tr_cnt"].copy(),
                "ev_ok": d["ev_ok"].copy(),
                "ev_cnt": d["ev_cnt"].copy(),
                "layer_idx": int(d["layer_idx"]),
                "num_layers": int(d["num_layers"]),
            }

    ev30_full_m = {k: [] for k in pr.SEC41_ALL7}
    ev_pt_groups, ev_pt_domains, ev_pt_ret_mask = [], [], []
    for r_i, r in enumerate(eval_rows):
        ns = len(r["segs"])
        b_ids, b_pts = pd_mod.boundary_token_indices(bpe_enc, r["segs"])
        ok = (
            2 <= len(b_ids) <= 512 and len(b_pts) == ns
            and all(bool(raw30_meta[k]["ev_ok"][r_i]) and int(raw30_meta[k]["ev_cnt"][r_i]) == ns for k in pr.SEC41_ALL7)
        )
        for k in pr.SEC41_ALL7:
            ev30_full_m[k].extend([ok] * int(raw30_meta[k]["ev_cnt"][r_i]))
        if ok:
            is_ret = (r.get("role", "") != "foil")
            for _ in range(ns):
                ev_pt_groups.append(r.get("group_id", ""))
                ev_pt_domains.append(r.get("domain", ""))
                ev_pt_ret_mask.append(is_ret)
    assert len(ev_pt_groups) == 3192

    dom_groups = defaultdict(list)
    seen_g = set()
    for g, dm in zip(ev_pt_groups, ev_pt_domains):
        if g not in seen_g:
            seen_g.add(g)
            dom_groups[dm].append(g)
    g_fold = {}
    rng = random.Random(2288)
    for dm in sorted(dom_groups):
        gs = list(dom_groups[dm])
        rng.shuffle(gs)
        half = len(gs) // 2
        for i, g in enumerate(gs):
            g_fold[g] = 0 if i < half else 1
    folds = np.array([g_fold[g] for g in ev_pt_groups], dtype=np.int32)
    uniq_g = sorted(set(ev_pt_groups))
    g_to_idx = {g: i for i, g in enumerate(uniq_g)}
    g_ids = np.array([g_to_idx[g] for g in ev_pt_groups], dtype=np.int32)
    n_groups = len(uniq_g)
    ret_mask = np.asarray(ev_pt_ret_mask, dtype=bool)
    eval_meta = (ev_pt_groups, ev_pt_domains, ret_mask, folds, g_ids, n_groups)

    def _gen():
        # 1. 30_full (7 models)
        tr30_full_m = {k: [] for k in pr.SEC41_ALL7}
        for r_i, r in enumerate(train_rows):
            ns = len(r["segs"])
            b_ids, b_pts = pd_mod.boundary_token_indices(bpe_enc, r["segs"])
            ok = (
                2 <= len(b_ids) <= 512 and len(b_pts) == ns
                and all(bool(raw30_meta[k]["tr_ok"][r_i]) and int(raw30_meta[k]["tr_cnt"][r_i]) == ns for k in pr.SEC41_ALL7)
            )
            for k in pr.SEC41_ALL7:
                tr30_full_m[k].extend([ok] * int(raw30_meta[k]["tr_cnt"][r_i]))
        Z_tr, Z_ev, md = {}, {}, {}
        for k in pr.SEC41_ALL7:
            with np.load(pr.PLATO_DIR / f"raw_{k}.npz") as d:
                xtr = d["tr_pts"][np.array(tr30_full_m[k], dtype=bool)]
                xev = d["ev_pts"][np.array(ev30_full_m[k], dtype=bool)]
            Z_tr[k], Z_ev[k], _ = _fit_nested_pca_top_k(xtr, xev, k_max)
            md[k] = {"layer_idx": raw30_meta[k]["layer_idx"], "num_layers": raw30_meta[k]["num_layers"]}
            del xtr, xev
        yield "30_full", 30, list(pr.SEC41_ALL7), Z_tr, Z_ev, md
        del Z_tr, Z_ev
        gc.collect()

        # 2. 30_neut (6 models)
        tr30_neut_m = {k: [] for k in pr.SEC41_ALL6}
        for r_i, r in enumerate(train_rows):
            in_neut = (r_i in neut_set)
            ns = len(r["segs"])
            b_ids, b_pts = pd_mod.boundary_token_indices(bpe_enc, r["segs"])
            ok = (
                in_neut and 2 <= len(b_ids) <= 512 and len(b_pts) == ns
                and all(bool(raw30_meta[k]["tr_ok"][r_i]) and int(raw30_meta[k]["tr_cnt"][r_i]) == ns for k in pr.SEC41_ALL6)
            )
            for k in pr.SEC41_ALL6:
                tr30_neut_m[k].extend([ok] * int(raw30_meta[k]["tr_cnt"][r_i]))
        Z_tr, Z_ev, md = {}, {}, {}
        for k in pr.SEC41_ALL6:
            with np.load(pr.PLATO_DIR / f"raw_{k}.npz") as d:
                xtr = d["tr_pts"][np.array(tr30_neut_m[k], dtype=bool)]
                xev = d["ev_pts"][np.array(ev30_full_m[k], dtype=bool)]
            Z_tr[k], Z_ev[k], _ = _fit_nested_pca_top_k(xtr, xev, k_max)
            md[k] = {"layer_idx": raw30_meta[k]["layer_idx"], "num_layers": raw30_meta[k]["num_layers"]}
            del xtr, xev
        yield "30_neut", 30, list(pr.SEC41_ALL6), Z_tr, Z_ev, md
        del Z_tr, Z_ev
        gc.collect()

        # 3. 50_neut, 70_neut, 85_neut (6 models each, streamed one depth at a time)
        for bname, depth_pct, d_dir, pfx in (
            ("50_neut", 50, pr.D50_DIR, "raw50"),
            ("70_neut", 70, pr.D70_85_DIR, "raw70"),
            ("85_neut", 85, pr.D70_85_DIR, "raw85"),
        ):
            d_hdr = {}
            for k in pr.SEC41_ALL6:
                with np.load(d_dir / f"{pfx}_{k}.npz") as d:
                    d_hdr[k] = {
                        "tr_ok": d["tr_ok"].copy(),
                        "tr_cnt": d["tr_cnt"].copy(),
                        "ev_ok": d["ev_ok"].copy(),
                        "ev_cnt": d["ev_cnt"].copy(),
                        "layer_idx": int(d["layer_idx"]),
                        "num_layers": int(d["num_layers"]),
                    }
            n_tr = len(d_hdr["mistral7b"]["tr_ok"])
            tr_keep = {k: [] for k in pr.SEC41_ALL6}
            for i in range(n_tr):
                c0 = int(d_hdr["mistral7b"]["tr_cnt"][i])
                ok = all(bool(d_hdr[k]["tr_ok"][i]) and int(d_hdr[k]["tr_cnt"][i]) == c0 for k in pr.SEC41_ALL6)
                for k in pr.SEC41_ALL6:
                    tr_keep[k].extend([ok] * int(d_hdr[k]["tr_cnt"][i]))
            ev_keep = {k: [] for k in pr.SEC41_ALL6}
            for r_i, r in enumerate(eval_rows):
                ns = len(r["segs"])
                b_ids, b_pts = pd_mod.boundary_token_indices(bpe_enc, r["segs"])
                ok = (
                    2 <= len(b_ids) <= 512 and len(b_pts) == ns
                    and all(bool(d_hdr[k]["ev_ok"][r_i]) and int(d_hdr[k]["ev_cnt"][r_i]) == ns for k in pr.SEC41_ALL6)
                )
                for k in pr.SEC41_ALL6:
                    ev_keep[k].extend([ok] * int(d_hdr[k]["ev_cnt"][r_i]))
            Z_tr, Z_ev, md = {}, {}, {}
            for k in pr.SEC41_ALL6:
                with np.load(d_dir / f"{pfx}_{k}.npz") as d:
                    xtr = d["tr_pts"][np.array(tr_keep[k], dtype=bool)]
                    xev = d["ev_pts"][np.array(ev_keep[k], dtype=bool)]
                Z_tr[k], Z_ev[k], _ = _fit_nested_pca_top_k(xtr, xev, k_max)
                md[k] = {"layer_idx": d_hdr[k]["layer_idx"], "num_layers": d_hdr[k]["num_layers"]}
                del xtr, xev
            yield bname, depth_pct, list(pr.SEC41_ALL6), Z_tr, Z_ev, md
            del Z_tr, Z_ev, d_hdr
            gc.collect()

    return eval_meta, _gen()


def build_v3_srm_fixed_k(
    Y_in_tr_list: list[np.ndarray],
    Y_in_ev_list: list[np.ndarray],
    k: int,
    max_iters: int = i170.SRM_MAX_ITERS,
    tol: float = i170.SRM_TOL,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Fit Chen et al. (2015) SRM directly on 100% of training rows at fixed k with input width v_in >= k+128."""
    mus0 = [X.mean(axis=0, keepdims=True) for X in Y_in_tr_list]
    rms0 = [max(1e-12, float(np.sqrt(np.mean((X - mu) ** 2)))) for X, mu in zip(Y_in_tr_list, mus0)]
    X_tr = [(np.asarray(X, dtype=np.float64) - mu) / r for X, mu, r in zip(Y_in_tr_list, mus0, rms0)]
    X_ev = [(np.asarray(X, dtype=np.float64) - mu) / r for X, mu, r in zip(Y_in_ev_list, mus0, rms0)]
    srm = i170.fit_srm_em(X_tr, k=k, max_iters=max_iters, tol=tol)
    S_tr_raw = i170.transform_srm_posterior(X_tr, srm)
    S_ev_raw = i170.transform_srm_posterior(X_ev, srm)
    S_tr_out, S_ev_out = i170._rms_norm_pair(S_tr_raw, S_ev_raw)
    meta = {
        "k": int(k),
        "v_in": int(X_tr[0].shape[1]),
        "iters": int(srm["iters"]),
        "rho2_min_max": [round(float(srm["rho2s"].min()), 5), round(float(srm["rho2s"].max()), 5)],
    }
    return S_tr_out, S_ev_out, meta


def select_srm_k_extended_grid(
    Y_ext_tr_list: list[np.ndarray],
    k_grid: tuple[int, ...] = SRM_EXT_K_GRID,
    max_iters: int = SRM_EXT_MAX_ITERS,
    tol: float = SRM_EXT_TOL,
) -> dict[str, Any]:
    """Evaluate exact held-out marginal Gaussian log-likelihood across the full extended grid
    {64, 128, 256, 384, 512, 768, 1024} on an identical v_in = 1152 observation space (80/20 contiguous
    inner split strictly inside training rows, ZERO eval leakage)."""
    M = len(Y_ext_tr_list)
    N_tr = Y_ext_tr_list[0].shape[0]
    mus0 = [X.mean(axis=0, keepdims=True) for X in Y_ext_tr_list]
    rms0 = [max(1e-12, float(np.sqrt(np.mean((X - mu) ** 2)))) for X, mu in zip(Y_ext_tr_list, mus0)]
    X_tr = [(np.asarray(X, dtype=np.float64) - mu) / r for X, mu, r in zip(Y_ext_tr_list, mus0, rms0)]

    n_in = int(round(0.80 * N_tr))
    Xin_tr = [X[:n_in] for X in X_tr]
    Xin_va = [X[n_in:] for X in X_tr]

    val_ll_by_k: dict[str, float] = {}
    iters_by_k: dict[str, int] = {}
    best_k, best_ll = int(k_grid[0]), -1e30
    for k in k_grid:
        srm_in = i170.fit_srm_em(Xin_tr, k=k, max_iters=max_iters, tol=tol)
        Xc_va = [Xin_va[m] - srm_in["mus"][m] for m in range(M)]
        vll = i170._srm_marginal_loglik(Xc_va, srm_in["Ws"], srm_in["Sigma_s"], srm_in["rho2s"])
        val_ll_by_k[str(k)] = round(float(vll), 4)
        iters_by_k[str(k)] = int(srm_in["iters"])
        if vll > best_ll:
            best_ll, best_k = vll, int(k)

    return {
        "v_in_fixed": int(X_tr[0].shape[1]),
        "n_inner_train": int(n_in),
        "n_inner_val": int(N_tr - n_in),
        "chosen_k_ext": int(best_k),
        "inner_val_loglik_per_row_by_k": val_ll_by_k,
        "iters_by_k": iters_by_k,
    }


def classify_item170b_locked_readings(blocks: dict[str, Any]) -> dict[str, Any]:
    """Evaluate exact locked readings from Referee Note 2026-12-03 08:55 PT across all 31 cells."""
    all_cells = []
    for bname, bd in blocks.items():
        for tname, td in bd["leave_one_family_out"].items():
            all_cells.append((bname, tname, td))
    n_cells = len(all_cells)
    assert n_cells == 31, f"Expected 31 cells, got {n_cells}"

    # 1. Equal-k check: V3(k) minus V0(k) for k in {256, 384, 512}
    equal_k_checks = {}
    srm_beats_any_equal_k = False
    for k in MATCHED_KS:
        ck = f"V3_minus_V0_k{k}"
        rdg_diffs, prc_diffs, cka_diffs = [], [], []
        n_gt_001_sig = 0
        n_pos_sig = 0
        n_cka_ok = 0
        for _, _, td in all_cells:
            dr = td["paired_boot_10k"][ck]["ridge"]
            dp = td["paired_boot_10k"][ck]["procrustes"]
            c_diff = float(td["frames"][f"V3_srm_k{k}"]["ridge"]["raw_cka"]) - float(td["frames"][f"V0_gpa_k{k}"]["ridge"]["raw_cka"])
            rdg_diffs.append(float(dr["diff"]))
            prc_diffs.append(float(dp["diff"]))
            cka_diffs.append(c_diff)
            if float(dr["diff"]) > 0.01 and float(dr["ci95"][0]) > 0.0:
                n_gt_001_sig += 1
            if float(dr["diff"]) > 0.0 and float(dr["ci95"][0]) > 0.0:
                n_pos_sig += 1
            if c_diff >= -0.01:
                n_cka_ok += 1
        meets = (n_gt_001_sig * 2 >= n_cells)
        if meets:
            srm_beats_any_equal_k = True
        equal_k_checks[f"k{k}"] = {
            "k": k,
            "v_in_srm": k + 128,
            "n_cells_total": n_cells,
            "n_cells_V3_gt_V0_by_gt_0p01_ci_excl_0": int(n_gt_001_sig),
            "n_cells_V3_gt_V0_ci_excl_0": int(n_pos_sig),
            "n_cells_cka_within_minus_0p01": int(n_cka_ok),
            "ridge_diff_summary": {
                "mean": round(float(np.mean(rdg_diffs)), 5),
                "median": round(float(np.median(rdg_diffs)), 5),
                "min": round(float(np.min(rdg_diffs)), 5),
                "max": round(float(np.max(rdg_diffs)), 5),
            },
            "procrustes_diff_summary": {
                "mean": round(float(np.mean(prc_diffs)), 5),
                "median": round(float(np.median(prc_diffs)), 5),
                "min": round(float(np.min(prc_diffs)), 5),
                "max": round(float(np.max(prc_diffs)), 5),
            },
            "raw_cka_diff_summary": {
                "mean": round(float(np.mean(cka_diffs)), 5),
                "median": round(float(np.median(cka_diffs)), 5),
                "min": round(float(np.min(cka_diffs)), 5),
                "max": round(float(np.max(cka_diffs)), 5),
            },
            "reading_at_k": "SRM's generative model beats GPA" if meets else "NOT_MET",
        }

    # 2. Width check: V0(384) - V0(256) and V0(512) - V0(256) on fixed k_target = 256
    width_checks = {}
    wider_than_256 = False
    for k in (384, 512):
        ck = f"V0_k{k}_minus_V0_k256"
        rdg_diffs, prc_diffs, cka_diffs = [], [], []
        n_gt_001_sig = 0
        n_pos_sig = 0
        for _, _, td in all_cells:
            dr = td["paired_boot_10k"][ck]["ridge"]
            dp = td["paired_boot_10k"][ck]["procrustes"]
            c_diff = float(td["frames"][f"V0_gpa_k{k}"]["ridge"]["raw_cka"]) - float(td["frames"]["V0_gpa_k256"]["ridge"]["raw_cka"])
            rdg_diffs.append(float(dr["diff"]))
            prc_diffs.append(float(dp["diff"]))
            cka_diffs.append(c_diff)
            if float(dr["diff"]) > 0.01 and float(dr["ci95"][0]) > 0.0:
                n_gt_001_sig += 1
            if float(dr["diff"]) > 0.0 and float(dr["ci95"][0]) > 0.0:
                n_pos_sig += 1
        meets = (n_gt_001_sig * 2 >= n_cells)
        if meets:
            wider_than_256 = True
        width_checks[f"V0_k{k}_vs_k256"] = {
            "n_cells_total": n_cells,
            "n_cells_gt_0p01_ci_excl_0": int(n_gt_001_sig),
            "n_cells_gt_0_ci_excl_0": int(n_pos_sig),
            "ridge_diff_summary": {
                "mean": round(float(np.mean(rdg_diffs)), 5),
                "median": round(float(np.median(rdg_diffs)), 5),
                "min": round(float(np.min(rdg_diffs)), 5),
                "max": round(float(np.max(rdg_diffs)), 5),
            },
            "procrustes_diff_summary": {
                "mean": round(float(np.mean(prc_diffs)), 5),
                "median": round(float(np.median(prc_diffs)), 5),
                "min": round(float(np.min(prc_diffs)), 5),
                "max": round(float(np.max(prc_diffs)), 5),
            },
            "raw_cka_diff_summary": {
                "mean": round(float(np.mean(cka_diffs)), 5),
                "median": round(float(np.median(cka_diffs)), 5),
                "min": round(float(np.min(cka_diffs)), 5),
                "max": round(float(np.max(cka_diffs)), 5),
            },
            "reading": "the shared space is wider than 256" if meets else "NOT_MET",
        }

    # 3. Extended SRM grid chosen k summary
    k_counts_all = {str(k): 0 for k in SRM_EXT_K_GRID}
    k_by_block = {}
    for bname, bd in blocks.items():
        bc = {str(k): 0 for k in SRM_EXT_K_GRID}
        for _, td in bd["leave_one_family_out"].items():
            ck = str(td["V3_srm_extended_grid_ll"]["chosen_k_ext"])
            bc[ck] += 1
            k_counts_all[ck] += 1
        k_by_block[bname] = bc
    modal_k = int(max(SRM_EXT_K_GRID, key=lambda k: (k_counts_all[str(k)], -abs(k - 256))))

    return {
        "reading_srm_vs_gpa_equal_k": "SRM's generative model beats GPA" if srm_beats_any_equal_k else "NOT_MET (SRM does NOT beat GPA by >0.01 at equal k)",
        "reading_shared_space_width": "the shared space is wider than 256" if wider_than_256 else "NOT_MET",
        "equal_k_checks": equal_k_checks,
        "width_checks_on_fixed_target_k256": width_checks,
        "V3_srm_extended_grid_chosen_k": {
            "v_in_fixed": SRM_EXT_V_IN,
            "candidate_k_grid": list(SRM_EXT_K_GRID),
            "modal_chosen_k_across_31_cells": modal_k,
            "chosen_k_counts_all_31_cells": k_counts_all,
            "chosen_k_counts_by_block": k_by_block,
        },
    }


def _self_test() -> None:
    rng = np.random.default_rng(170201)
    # 1. Verify nested PCA slicing + train-RMS scaling matches pd_mod.pca_project bit-for-bit (<1e-13)
    Xtr = rng.normal(size=(200, 48))
    Xev = rng.normal(size=(80, 48))
    Ztr_big, Zev_big, _ = _fit_nested_pca_top_k(Xtr, Xev, k_max=40)
    for d_out in (12, 24, 36):
        zt_s, ze_s = _slice_rms_norm(Ztr_big, Zev_big, d_out)
        zt_p, ze_p, _ = pd_mod.pca_project(Xtr, Xev, d_out=d_out)
        assert float(np.max(np.abs(zt_s - zt_p))) < 1e-13
        assert float(np.max(np.abs(ze_s - ze_p))) < 1e-13

    # 2. Verify extended-grid SRM recovers exact true latent dim k_true=12 on fixed v_in=28
    v_in, k_true = 28, 12
    S_true = rng.normal(size=(500, k_true)) * np.linspace(2.0, 0.7, k_true)
    Ws = [np.linalg.qr(rng.normal(size=(v_in, k_true)))[0] for _ in range(3)]
    X_list = [S_true @ Ws[m].T + 0.25 * rng.normal(size=(500, v_in)) for m in range(3)]
    ext = select_srm_k_extended_grid(X_list, k_grid=(6, 12, 20), max_iters=15, tol=1e-4)
    assert ext["chosen_k_ext"] == k_true, f"Expected k_true={k_true}, got {ext}"

    # 3. Verify matched-width V3 fixed-k runs cleanly and recovers latent space
    s_tr, s_ev, meta = build_v3_srm_fixed_k([X[:400] for X in X_list], [X[400:] for X in X_list], k=k_true, max_iters=15)
    assert s_tr.shape == (400, k_true) and s_ev.shape == (100, k_true)
    assert i169.linear_cka_float64(s_ev, S_true[400:]) > 0.95
    print(f"[ITEM170B_SELF_TEST] PASS | nested PCA==pca_project <1e-13 | ext SRM picked true k={ext['chosen_k_ext']} | V3 CKA={i169.linear_cka_float64(s_ev, S_true[400:]):.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Item 170b: Matched-width V0 GPA vs V3 SRM (k=256/384/512) + extended SRM grid {64..1024}.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument(
        "--item169-json",
        type=Path,
        default=SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_item169_sec41_frame_and_stretch_report.json",
    )
    ap.add_argument(
        "--item170-json",
        type=Path,
        default=SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_item170_sec41_advanced_gpa_report.json",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_item170b_matched_width_srm_gpa_report.json",
    )
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return

    t0 = time.time()
    ref169 = json.loads(args.item169_json.read_text(encoding="utf-8"))
    ref169_sha = _sha256_file(args.item169_json)
    ref170 = json.loads(args.item170_json.read_text(encoding="utf-8"))
    ref170_sha = _sha256_file(args.item170_json)

    print("[ITEM170B] Streaming cached Section 4.1 blocks one depth at a time (low-RAM CPU-only)...", flush=True)
    eval_meta, block_iter = iter_sec41_blocks_streaming(k_max=SRM_EXT_V_IN)
    ev_pt_groups, ev_pt_domains, ret_mask, folds, g_ids, n_groups = eval_meta
    mismatch_perm = i169._make_mismatched_group_row_perm(folds, g_ids, seed=169777)

    blocks_out: dict[str, Any] = {}
    max_v0_256_parity_diff = 0.0
    max_v3_384_parity_diff = 0.0

    for bname, depth_pct, all_models, Z_big_tr, Z_big_ev, meta_d in block_iter:
        tb = time.time()
        n_tr = int(Z_big_tr[all_models[0]].shape[0])
        n_ev = int(Z_big_ev[all_models[0]].shape[0])
        print(f"\n[ITEM170B] === BLOCK {bname} (depth={depth_pct}%, models={len(all_models)}, n_tr={n_tr}, n_ev={n_ev}) ===", flush=True)

        # Precompute exact fixed target Y256_ev[t] and k=256 single-model baselines ONCE per block
        Y256_tr: dict[str, np.ndarray] = {}
        Y256_ev: dict[str, np.ndarray] = {}
        for m in all_models:
            Y256_tr[m], Y256_ev[m] = _slice_rms_norm(Z_big_tr[m], Z_big_ev[m], K_TARGET)

        single_evals: dict[str, dict[str, dict[str, Any]]] = {t: {} for t in all_models}
        for t in all_models:
            for s in all_models:
                if s == t:
                    continue
                single_evals[t][s] = i169.eval_candidate_on_target_3readouts(
                    Y256_ev[s], Y256_ev[t], ev_pt_groups, folds, g_ids, n_groups, mismatch_perm
                )

        lofo_out: dict[str, Any] = {}
        for t in all_models:
            tc = time.time()
            rem = [m for m in all_models if m != t]

            ev_map: dict[str, dict[str, Any]] = {}
            srm_fixed_meta: dict[str, Any] = {}

            # Part 1: Matched-width V0 GPA and V3 SRM at k in {256, 384, 512} (v_in = k + 128 for SRM)
            for k in MATCHED_KS:
                rem_tr_k, rem_ev_k = [], []
                for m in rem:
                    zt, ze = _slice_rms_norm(Z_big_tr[m], Z_big_ev[m], k)
                    rem_tr_k.append(zt)
                    rem_ev_k.append(ze)
                _, v0_ev_k, _ = i170.build_v0_gpa(rem_tr_k, rem_ev_k, n_iters=10)
                ev_map[f"V0_gpa_k{k}"] = i169.eval_candidate_on_target_3readouts(
                    v0_ev_k, Y256_ev[t], ev_pt_groups, folds, g_ids, n_groups, mismatch_perm
                )

                v_in = k + 128
                rem_tr_in, rem_ev_in = [], []
                for m in rem:
                    zt, ze = _slice_rms_norm(Z_big_tr[m], Z_big_ev[m], v_in)
                    rem_tr_in.append(zt)
                    rem_ev_in.append(ze)
                _, v3_ev_k, m3_k = build_v3_srm_fixed_k(rem_tr_in, rem_ev_in, k=k)
                ev_map[f"V3_srm_k{k}"] = i169.eval_candidate_on_target_3readouts(
                    v3_ev_k, Y256_ev[t], ev_pt_groups, folds, g_ids, n_groups, mismatch_perm
                )
                srm_fixed_meta[f"k{k}"] = m3_k

            # Strict parity assertions against Item 169 (V0 k=256) and Item 170 (V3 k=384 when Item 170 chose 384)
            ref_f1 = ref169["part_A_frame_building"][bname]["leave_one_family_out"][t]["frames"]["F1_gpa_10round"]
            for mode in ("procrustes", "whitened_procrustes", "ridge"):
                for metric in ("r2_frob", "raw_cka"):
                    d_p = abs(float(ev_map["V0_gpa_k256"][mode][metric]) - float(ref_f1[mode][metric]))
                    max_v0_256_parity_diff = max(max_v0_256_parity_diff, d_p)
                    assert d_p <= 1e-5, f"V0(256) parity mismatch {bname}/{t}/{mode}/{metric}"

            ref170_cell = ref170["blocks"][bname]["leave_one_family_out"][t]
            if int(ref170_cell["variant_meta"]["V3_srm"]["chosen_k"]) == 384:
                d_s = abs(float(ev_map["V3_srm_k384"]["ridge"]["r2_frob"]) - float(ref170_cell["frames"]["V3_srm"]["ridge"]["r2_frob"]))
                max_v3_384_parity_diff = max(max_v3_384_parity_diff, d_s)
                assert d_s <= 1e-4, f"V3(384) parity mismatch vs Item 170 {bname}/{t}: {d_s}"

            # Part 2: Extended SRM held-out-likelihood choice on {64, 128, 256, 384, 512, 768, 1024} (v_in = 1152 fixed)
            rem_tr_ext = [_slice_rms_norm(Z_big_tr[m], Z_big_ev[m], SRM_EXT_V_IN)[0] for m in rem]
            ext_grid_ll = select_srm_k_extended_grid(rem_tr_ext)

            # Paired 10k group bootstrap contrasts
            paired: dict[str, dict[str, Any]] = {}
            for k in MATCHED_KS:
                ck = f"V3_minus_V0_k{k}"
                paired[ck] = {
                    mode: i169.paired_group_boot_r2_diff(
                        ev_map[f"V3_srm_k{k}"][mode], ev_map[f"V0_gpa_k{k}"][mode], i169._det_seed(f"170b|{bname}|{t}|{ck}|{mode}")
                    )
                    for mode in ("procrustes", "whitened_procrustes", "ridge")
                }
            for k in (384, 512):
                for pfx, base_k, cmp_k in (
                    (f"V0_k{k}_minus_V0_k256", "V0_gpa_k256", f"V0_gpa_k{k}"),
                    (f"V3_k{k}_minus_V3_k256", "V3_srm_k256", f"V3_srm_k{k}"),
                ):
                    paired[pfx] = {
                        mode: i169.paired_group_boot_r2_diff(
                            ev_map[cmp_k][mode], ev_map[base_k][mode], i169._det_seed(f"170b|{bname}|{t}|{pfx}|{mode}")
                        )
                        for mode in ("procrustes", "whitened_procrustes", "ridge")
                    }

            best_single_k256 = {}
            paired_vs_bs: dict[str, dict[str, Any]] = {fk: {} for fk in ev_map.keys()}
            for mode in ("procrustes", "whitened_procrustes", "ridge"):
                best_s = max(rem, key=lambda s: single_evals[t][s][mode]["r2_frob"])
                best_single_k256[mode] = {"family": best_s, **i169._strip_private(single_evals[t][best_s][mode])}
                for fk in ev_map.keys():
                    paired_vs_bs[fk][mode] = i169.paired_group_boot_r2_diff(
                        ev_map[fk][mode], single_evals[t][best_s][mode], i169._det_seed(f"170b|{bname}|{t}|{fk}|bs|{mode}")
                    )

            lofo_out[t] = {
                "left_out_family": t,
                "remaining_families": rem,
                "frames": {
                    fk: {m: i169._strip_private(ev_map[fk][m]) for m in ("procrustes", "whitened_procrustes", "ridge")}
                    for fk in ev_map.keys()
                },
                "best_single_remaining_family_k256": best_single_k256,
                "paired_boot_10k": paired,
                "paired_boot_10k_vs_best_single_k256": paired_vs_bs,
                "V3_srm_matched_width_meta": srm_fixed_meta,
                "V3_srm_extended_grid_ll": ext_grid_ll,
                "elapsed_s": round(time.time() - tc, 1),
            }
            print(
                f"  [ITEM170B {bname:7s} tgt={t:13s} ({time.time()-tc:4.1f}s)] "
                f"V3-V0 RDG: k256={paired['V3_minus_V0_k256']['ridge']['diff']:+.4f} "
                f"k384={paired['V3_minus_V0_k384']['ridge']['diff']:+.4f} "
                f"k512={paired['V3_minus_V0_k512']['ridge']['diff']:+.4f} | "
                f"V0 width: 384-256={paired['V0_k384_minus_V0_k256']['ridge']['diff']:+.4f} "
                f"512-256={paired['V0_k512_minus_V0_k256']['ridge']['diff']:+.4f} | "
                f"ext_k*={ext_grid_ll['chosen_k_ext']}",
                flush=True,
            )

        blocks_out[bname] = {
            "depth_pct": depth_pct,
            "n_train_rows": n_tr,
            "n_eval_rows": n_ev,
            "n_eval_groups": int(n_groups),
            "models": all_models,
            "layer_meta": meta_d,
            "leave_one_family_out": lofo_out,
            "elapsed_s": round(time.time() - tb, 1),
        }

    readings = classify_item170b_locked_readings(blocks_out)
    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "item": "item170b_sec41_matched_width_srm_vs_gpa_and_extended_k_grid",
        "source_directive": "REFEREE NOTE 2026-12-03 08:55 PT — after Item 170 (Point 1; CPU-only; ZERO training; ZERO paper/ edits)",
        "student_training_performed": False,
        "zero_paper_edits": True,
        "zero_corpus_text_stored": True,
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "item169_reference_sha256": ref169_sha,
        "item170_reference_sha256": ref170_sha,
        "V0_k256_parity_vs_item169_max_abs_diff": round(float(max_v0_256_parity_diff), 8),
        "V3_k384_parity_vs_item170_max_abs_diff": round(float(max_v3_384_parity_diff), 8),
        "target_space_note": (
            "Left-out target Y_ev[t] is strictly fixed at k_target = 256 across all source frame widths "
            "(k = 256, 384, 512) so V0(384)-V0(256), V0(512)-V0(256), and equal-k V3(k)-V0(k) are apples-to-apples "
            "comparable on identical target SST (contrasted with Section 4.1's k-sensitivity bullet where target PCA "
            "changed with k)."
        ),
        "settings": {
            "k_target_fixed": K_TARGET,
            "matched_ks": list(MATCHED_KS),
            "srm_matched_v_in_rule": "k + 128 (384, 512, 640)",
            "srm_ext_v_in_fixed": SRM_EXT_V_IN,
            "srm_ext_k_grid": list(SRM_EXT_K_GRID),
            "srm_ext_max_iters": SRM_EXT_MAX_ITERS,
            "srm_ext_tol": SRM_EXT_TOL,
            "gpa_rounds": 10,
            "eval_fold_seed": 2288,
            "n_bootstrap_draws": N_BOOT,
        },
        "locked_readings": readings,
        "blocks": blocks_out,
        "elapsed_s": round(time.time() - t0, 1),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_sha = _sha256_file(args.out_json)
    print(
        f"\n[ITEM170B] DONE_OK json={args.out_json.name} sha={out_sha[:12]} "
        f"V0_par={max_v0_256_parity_diff:.8f} V3_384_par={max_v3_384_parity_diff:.8f} "
        f"srm_eq_k='{readings['reading_srm_vs_gpa_equal_k']}' "
        f"width='{readings['reading_shared_space_width']}' "
        f"ext_modal_k={readings['V3_srm_extended_grid_chosen_k']['modal_chosen_k_across_31_cells']} "
        f"elapsed_s={report['elapsed_s']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
