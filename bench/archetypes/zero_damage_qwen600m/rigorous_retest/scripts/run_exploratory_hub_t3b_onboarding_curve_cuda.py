#!/usr/bin/env python3
"""
Pre-Committed Exploratory — Author's Reply (2026-12-04 ~18:45 PT real time), Item 1 Follow-Up:
  T3b Fact-Hub Held-Out Onboarding Learning Curve (`n_onb in {180, 359, 718, 1437}`) at `d* = 30%`,
  `k in {256, 512}`, comparing Standard Orthogonal Procrustes vs. Ridge-Regularised Procrustes
  (Shrinkage Variant, 5-fold CV strictly on the onboarding set).

Authority: Author's Reply (2026-12-04 ~18:45 PT real time), Point 1:
  "an onboarding learning curve - hub_facts_heldout retention at 180 / 359 / 718 / 1,437 onboarding
   facts for the three pairs at d* = 30%, k = 256 and 512, beside a shrinkage variant
   (ridge-regularised Procrustes). No bar; report the curve."

Reuses all 5 models' cached fact-key states from `/bucket/outputs_hub/t3/t3_cache_<mk>.npz`
(zero redundant extraction; loads only the 2 recipient models `qwen25_32b_base` & `mistral7b_base`
once each in `bf16`, TF32 OFF, native BOS, zero training, zero `paper/` edits).
Privacy Firewall: ZERO fact text or absolute paths stored.

Two clean frozen-core curves reported side by side (no bar):
  1. `disjoint_train_core_curve` (PRIMARY, STRICTLY ZERO OVERLAP at ALL 4 sizes `180/359/718/1437`):
     Frozen 4-family core hub fitted strictly on the remaining 14-train-relation subject keys
     (`subj_pos >= 1` across `core4`, strictly disjoint from `all5_known_1437`), onboarding the
     held-out joiner on nested `180 ⊂ 359 ⊂ 718 ⊂ 1437` `all5`-known training facts.
  2. `same1437_core_curve` (EXACT T3b `all5`-known core hub companion):
     Frozen 4-family core hub fitted on `all5_known_1437` (isolating purely the joiner onboarding
     sample curve up to the `1,437` in-core ceiling `hub_facts_5fam`), plus at `180/359/718` a
     strictly disjoint `719`-fact `all5`-known core hub cross-check (`disjoint_known719_core`).

Handles `n_onb <= k` (e.g., `n_onb = 180, 359 < k = 512`) cleanly via exact effective rank
`r_eff = min(k, n_onb - 1)` with partial-isometry rectangular Procrustes and forward-direction
5-fold-CV Ridge-regularised Procrustes + SVD Tikhonov shrinkage Procrustes.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_hub_t3_fact_key_hub_cuda as T3

ALL_5_MODELS = T3.ALL_5_MODELS
MODEL_SPECS = T3.MODEL_SPECS
DEPTHS_8 = T3.DEPTHS_8
D_STAR_PCT = 30
WIDTHS_K = (256, 512)
ONBOARD_SIZES = (180, 359, 718, 1437)
RIDGE_REL_GRID = (1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0, 30.0)
SEED_CURVE = 202612047


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _sync_file(src: Path, dst_dir: Path | None) -> None:
    if dst_dir is None:
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst_dir / src.name)
    print(f"[SYNC] {src.name} -> {dst_dir / src.name}", flush=True)


def _clear_hf_cache_repo(repo_id: str) -> None:
    hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
    repo_dir = hf_home / "hub" / f"models--{repo_id.replace('/', '--')}"
    if repo_dir.exists():
        shutil.rmtree(repo_dir, ignore_errors=True)
        print(f"[CACHE] Cleared {repo_dir.name}", flush=True)


def fit_pca_safe(X: np.ndarray, k_req: int) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Exact RMS-1 PCA safely handling `N <= k_req` via `r_eff = min(k_req, N - 1, D)`."""
    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape
    r_eff = max(1, min(int(k_req), n - 1, d))
    mu = X.mean(axis=0)
    Xc = X - mu
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    V = Vt[:r_eff].T  # [D, r_eff]
    Z = Xc @ V
    rms = float(np.sqrt(np.mean(Z ** 2)))
    rms = max(rms, 1e-12)
    return mu, V, rms, Z / rms


def apply_pca_safe(X: np.ndarray, mu: np.ndarray, V: np.ndarray, rms: float) -> np.ndarray:
    return ((np.asarray(X, dtype=np.float64) - mu) @ V) / rms


def unproject_pca_safe(Z: np.ndarray, mu: np.ndarray, V: np.ndarray, rms: float) -> np.ndarray:
    return (np.asarray(Z, dtype=np.float64) * rms) @ V.T + mu


def fit_rect_procrustes(X: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Exact orthogonal / partial-isometry Procrustes `Y ≈ my + s * (X - mx) @ R`,
    supporting rectangular shapes `X [N, dx]`, `Y [N, dy]` (`dx <= dy` or `dx > dy`)."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    mx = X.mean(axis=0)
    my = Y.mean(axis=0)
    Xc = X - mx
    Yc = Y - my
    U, _, Vt = np.linalg.svd(Xc.T @ Yc, full_matrices=False)
    R = U @ Vt  # [dx, dy], partial isometry!
    P = Xc @ R
    scale = float(np.sum(P * Yc) / max(1e-12, float(np.sum(P ** 2))))
    return mx, my, R, scale


def apply_linear_map(X: np.ndarray, mp: tuple[np.ndarray, np.ndarray, np.ndarray, float]) -> np.ndarray:
    mx, my, W, scale = mp
    return my + scale * ((np.asarray(X, dtype=np.float64) - mx) @ W)


def invert_core_procrustes_to_native(
    Y_hub: np.ndarray,
    hmap_recip: tuple[np.ndarray, np.ndarray, np.ndarray, float],
    pca_recip: tuple[np.ndarray, np.ndarray, float],
) -> np.ndarray:
    """Invert `T3.apply_procrustes` (`Z_h = mb + s * (Z_r - ma) @ R.T`) -> `Z_r = ma + ((Z_h - mb) / s) @ R`,
    matching `T3.map_states_via_hub` identically, then unproject via `pca_recip`."""
    ma_r, mb_r, R_r, s_r = hmap_recip
    Z_r = ma_r + ((np.asarray(Y_hub, dtype=np.float64) - mb_r) / max(1e-12, float(s_r))) @ R_r
    return unproject_pca_safe(Z_r, *pca_recip)


def fit_ridge_cv(
    X: np.ndarray, Y: np.ndarray, rel_grid: tuple[float, ...] = RIDGE_REL_GRID, n_folds: int = 5, seed: int = SEED_CURVE
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, float], dict[str, Any]]:
    """5-fold CV Ridge regression `Y ≈ my + (X - mx) @ W` fitted strictly on onboarding rows.
    Solves in dual when `N < dx`, primal when `N >= dx`, exact to machine precision."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    n, dx = X.shape
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    folds = np.array_split(perm, n_folds)

    def _solve_ridge(Xtr: np.ndarray, Ytr: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        mx_f = Xtr.mean(axis=0)
        my_f = Ytr.mean(axis=0)
        Xc = Xtr - mx_f
        Yc = Ytr - my_f
        if Xc.shape[0] < Xc.shape[1]:
            # Dual exact identity: X^T (X X^T + lam I)^{-1} Y
            K = Xc @ Xc.T
            K[np.diag_indices_from(K)] += lam
            W = Xc.T @ np.linalg.solve(K, Yc)
        else:
            G = Xc.T @ Xc
            G[np.diag_indices_from(G)] += lam
            W = np.linalg.solve(G, Xc.T @ Yc)
        return mx_f, my_f, W

    # Scale lambda grid relative to mean diagonal energy of X_c^T X_c
    Xc_all = X - X.mean(axis=0)
    tr_scale = max(1e-12, float(np.sum(Xc_all ** 2) / dx))
    cv_mse: dict[str, float] = {}
    best_rel = rel_grid[0]
    best_mse = float("inf")

    for rel in rel_grid:
        lam = float(rel * tr_scale * ((n_folds - 1) / n_folds))
        sq_err = 0.0
        n_tot = 0
        for fi in range(n_folds):
            va_idx = folds[fi]
            tr_idx = np.concatenate([folds[j] for j in range(n_folds) if j != fi])
            mx_f, my_f, W_f = _solve_ridge(X[tr_idx], Y[tr_idx], lam)
            pred = my_f + (X[va_idx] - mx_f) @ W_f
            sq_err += float(np.sum((pred - Y[va_idx]) ** 2))
            n_tot += pred.size
        mse = sq_err / max(1, n_tot)
        cv_mse[str(rel)] = round(mse, 6)
        if mse < best_mse:
            best_mse = mse
            best_rel = rel

    lam_full = float(best_rel * tr_scale)
    mx, my, W = _solve_ridge(X, Y, lam_full)
    return (mx, my, W, 1.0), {"best_rel_lambda": best_rel, "best_cv_mse": round(best_mse, 6)}


def fit_svd_shrink_procrustes_cv(
    X: np.ndarray, Y: np.ndarray, rel_grid: tuple[float, ...] = RIDGE_REL_GRID, n_folds: int = 5, seed: int = SEED_CURVE + 1
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, float], dict[str, Any]]:
    """SVD singular-value Tikhonov-shrunk Procrustes (`R_shrink = U diag(s_i / (s_i + lam)) V^T`)
    with scalar optimal scale `s`, `lam` chosen strictly by 5-fold CV on onboarding rows."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    folds = np.array_split(perm, n_folds)

    def _fit_one(Xtr: np.ndarray, Ytr: np.ndarray, rel_lam: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        mx_f = Xtr.mean(axis=0)
        my_f = Ytr.mean(axis=0)
        Xc = Xtr - mx_f
        Yc = Ytr - my_f
        U, S, Vt = np.linalg.svd(Xc.T @ Yc, full_matrices=False)
        lam = float(rel_lam * max(1e-12, float(S.mean())))
        shrink = S / np.maximum(1e-12, S + lam)
        W = (U * shrink[None, :]) @ Vt
        # Optimal least-squares scalar multiplier for W
        P = Xc @ W
        sc = float(np.sum(P * Yc) / max(1e-12, float(np.sum(P ** 2))))
        return mx_f, my_f, W, sc

    best_rel = rel_grid[0]
    best_mse = float("inf")
    for rel in rel_grid:
        sq_err = 0.0
        n_tot = 0
        for fi in range(n_folds):
            va_idx = folds[fi]
            tr_idx = np.concatenate([folds[j] for j in range(n_folds) if j != fi])
            mp_f = _fit_one(X[tr_idx], Y[tr_idx], rel)
            pred = apply_linear_map(X[va_idx], mp_f)
            sq_err += float(np.sum((pred - Y[va_idx]) ** 2))
            n_tot += pred.size
        mse = sq_err / max(1, n_tot)
        if mse < best_mse:
            best_mse = mse
            best_rel = rel

    mp = _fit_one(X, Y, best_rel)
    return mp, {"best_rel_lambda": best_rel, "best_cv_mse": round(best_mse, 6)}


def paired_diff_ci95(a: np.ndarray, b: np.ndarray, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    idx = rng.integers(0, len(a), size=(10000, len(a)))
    d = (a - b)[idx].mean(axis=1)
    lo, hi = float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))
    return {
        "diff": round(float((a - b).mean()), 5),
        "ci95": [round(lo, 5), round(hi, 5)],
        "ci95_gt_0": bool(lo > 0.0),
    }


def run_all(args: argparse.Namespace) -> None:
    import torch
    import extract_partb_108_109_110_111_113b_cuda as PB

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    t3_dir: Path = args.t3_cache_dir
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sync_dir: Path | None = args.sync_dir
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    records, _ = T3.load_mit_factual_relations(args.relations_dir)
    t3_rep = json.loads((t3_dir / "exploratory_hub_t3_fact_key_hub_report.json").read_text(encoding="utf-8"))
    rel_splits = t3_rep["whole_relation_splits"]
    tr_rel_set = set(rel_splits["train_relations"])
    te_rel_set = set(rel_splits["test_relations"])

    di = DEPTHS_8.index(D_STAR_PCT)

    # Load all 5 existing T3 fact caches (zero redundant extraction!)
    t3_caches: dict[str, dict[str, np.ndarray]] = {}
    for mk in ALL_5_MODELS:
        z = np.load(t3_dir / f"t3_cache_{mk}.npz", allow_pickle=True)
        t3_caches[mk] = {
            "known_mask": z["known_mask"].astype(bool),
            "subj_pos": z["subj_pos"].astype(np.int32),
            "fact_keys_d30": z["fact_keys"][:, di, :].astype(np.float64),
        }

    # Global 5-family known training facts (`1,437`) and disjoint train-relation valid-subject facts!
    m_all5_known = np.ones(len(records), dtype=bool)
    m_all5_subj = np.ones(len(records), dtype=bool)
    for m in ALL_5_MODELS:
        m_all5_known &= t3_caches[m]["known_mask"] & (t3_caches[m]["subj_pos"] >= 1)
        m_all5_subj &= (t3_caches[m]["subj_pos"] >= 1)
    all5_known_tr = [i for i in range(len(records)) if m_all5_known[i] and records[i]["relation"] in tr_rel_set]
    all5_known_set = set(all5_known_tr)
    disjoint_tr_pool = [i for i in range(len(records)) if m_all5_subj[i] and records[i]["relation"] in tr_rel_set and i not in all5_known_set]
    print(f"[T3b_CURVE] all5_known_tr={len(all5_known_tr)}, disjoint_train_rel_pool={len(disjoint_tr_pool)}", flush=True)
    assert len(all5_known_tr) == 1437, len(all5_known_tr)
    assert len(disjoint_tr_pool) >= 1000, len(disjoint_tr_pool)

    # Exact 4 held-out cases across the 3 pairs (matching T3b!)
    cases = [
        {
            "case_id": "gemma4_31b_base__to__qwen25_32b_base__heldout_donor",
            "pair_id": "gemma4_31b_base__to__qwen25_32b_base",
            "donor": "gemma4_31b_base",
            "recip": "qwen25_32b_base",
            "heldout_role": "donor",
            "heldout_mk": "gemma4_31b_base",
            "core4": ("qwen25_32b_base", "llama31_8b_base", "mistral7b_base", "olmo3_7b_base"),
        },
        {
            "case_id": "gemma4_31b_base__to__qwen25_32b_base__heldout_recip",
            "pair_id": "gemma4_31b_base__to__qwen25_32b_base",
            "donor": "gemma4_31b_base",
            "recip": "qwen25_32b_base",
            "heldout_role": "recip",
            "heldout_mk": "qwen25_32b_base",
            "core4": ("gemma4_31b_base", "llama31_8b_base", "mistral7b_base", "olmo3_7b_base"),
        },
        {
            "case_id": "mistral7b_base__to__qwen25_32b_base__heldout_donor",
            "pair_id": "mistral7b_base__to__qwen25_32b_base",
            "donor": "mistral7b_base",
            "recip": "qwen25_32b_base",
            "heldout_role": "donor",
            "heldout_mk": "mistral7b_base",
            "core4": ("gemma4_31b_base", "qwen25_32b_base", "llama31_8b_base", "olmo3_7b_base"),
        },
        {
            "case_id": "gemma4_31b_base__to__mistral7b_base__heldout_recip",
            "pair_id": "gemma4_31b_base__to__mistral7b_base",
            "donor": "gemma4_31b_base",
            "recip": "mistral7b_base",
            "heldout_role": "recip",
            "heldout_mk": "mistral7b_base",
            "core4": ("gemma4_31b_base", "qwen25_32b_base", "llama31_8b_base", "olmo3_7b_base"),
        },
    ]

    report: dict[str, Any] = {
        "status": "EXPLORATORY_HUB_T3B_ONBOARDING_CURVE_IN_PROGRESS",
        "authority_ref": "Author's Reply (2026-12-04 ~18:45 PT real time) — Item 1 Follow-Up: T3b Onboarding Learning Curve",
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "gpu_name": torch.cuda.get_device_name(0),
        "d_star_pct": D_STAR_PCT,
        "widths_k": list(WIDTHS_K),
        "onboard_sizes": list(ONBOARD_SIZES),
        "n_all5_known_train_facts": len(all5_known_tr),
        "n_disjoint_train_rel_core_facts": len(disjoint_tr_pool),
        "cases": {},
    }
    out_json = out_dir / "exploratory_hub_t3b_onboarding_curve_report.json"
    if args.resume_json is not None and args.resume_json.exists():
        prev = json.loads(args.resume_json.read_text(encoding="utf-8"))
        prev_cases = prev.get("cases", {})
        if isinstance(prev_cases, dict) and prev_cases:
            report["cases"].update(prev_cases)
            report["resumed_from_script_sha256"] = prev.get("script_sha256")
            print(f"[RESUME] Loaded {len(prev_cases)} completed cases from {args.resume_json.name}: {sorted(prev_cases.keys())}", flush=True)
    t0_all = time.time()

    by_recip: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for cs in cases:
        if cs["case_id"] in report["cases"]:
            print(f"[SKIP] Case already completed: {cs['case_id']}", flush=True)
            continue
        by_recip[cs["recip"]].append(cs)

    for recip, c_list in by_recip.items():
        repo_id = MODEL_SPECS[recip]["hf_id"]
        bs = int(MODEL_SPECS[recip]["batch_size"])
        print(f"\n=== [T3b_CURVE:{recip}] Loading {repo_id} (bf16, TF32 OFF) ===", flush=True)
        model = tok = layers = None
        try:
            model, tok, layers, n_layers, _, _ = T3._load_one_model_bf16(PB, repo_id, hf_token)
            ids_list, subj_pos, _ = T3._tokenize_facts_with_bos(records, tok)
            li_star = PB._depth_to_layer_idx(n_layers, D_STAR_PCT)

            # Cache reference baselines per unique `pair_id` so we never recompute baselines twice for gemma->qwen!
            pair_baselines: dict[str, dict[str, Any]] = {}

            for cs in c_list:
                cid = cs["case_id"]
                pid = cs["pair_id"]
                donor = cs["donor"]
                role = cs["heldout_role"]
                ho_mk = cs["heldout_mk"]
                core4 = cs["core4"]

                if pid not in pair_baselines:
                    shared_pair = (
                        t3_caches[donor]["known_mask"] & t3_caches[recip]["known_mask"]
                        & (t3_caches[donor]["subj_pos"] >= 1) & (t3_caches[recip]["subj_pos"] >= 1)
                    )
                    tr_pair = [i for i in range(len(records)) if shared_pair[i] and records[i]["relation"] in tr_rel_set]
                    te_pair = [i for i in range(len(records)) if shared_pair[i] and records[i]["relation"] in te_rel_set]
                    test_swaps = T3.make_swap_pairs(records, te_pair, T3.MAX_EVAL_SWAPS, T3.det_seed(f"test_{pid}"))
                    a_te = [p[0] for p in test_swaps]
                    X_d_te = t3_caches[donor]["fact_keys_d30"][a_te]
                    X_r_te = t3_caches[recip]["fact_keys_d30"][a_te]
                    h_self = T3._eval_swap_pairs_batched(model, layers, tok, ids_list, subj_pos, records, test_swaps, li_star, X_r_te, bs)

                    ref_k: dict[int, dict[str, np.ndarray]] = {}
                    for k in WIDTHS_K:
                        # Full pair pairwise_facts
                        mp_pf = T3.fit_direct_native_procrustes(t3_caches[donor]["fact_keys_d30"][tr_pair], t3_caches[recip]["fact_keys_d30"][tr_pair], rank_k=k)
                        h_pf = T3._eval_swap_pairs_batched(model, layers, tok, ids_list, subj_pos, records, test_swaps, li_star, T3.apply_direct_map(X_d_te, mp_pf), bs)
                        # Sample-matched same5 pairwise_facts (`1,437`)
                        mp_s5 = T3.fit_direct_native_procrustes(t3_caches[donor]["fact_keys_d30"][all5_known_tr], t3_caches[recip]["fact_keys_d30"][all5_known_tr], rank_k=k)
                        h_s5 = T3._eval_swap_pairs_batched(model, layers, tok, ids_list, subj_pos, records, test_swaps, li_star, T3.apply_direct_map(X_d_te, mp_s5), bs)
                        # In-core 5-family hub (`1,437`)
                        pca5, Z5 = {}, {}
                        for m in ALL_5_MODELS:
                            mu, V, rms, Z = fit_pca_safe(t3_caches[m]["fact_keys_d30"][all5_known_tr], k)
                            pca5[m] = (mu, V, rms)
                            Z5[m] = Z
                        _, hm5 = T3.fit_gpa_hub(Z5)
                        K_h5 = T3.map_states_via_hub(X_d_te, pca5[donor], pca5[recip], hm5[donor], hm5[recip])
                        h_h5 = T3._eval_swap_pairs_batched(model, layers, tok, ids_list, subj_pos, records, test_swaps, li_star, K_h5, bs)
                        ref_k[k] = {"pairwise_facts": h_pf, "pairwise_facts_same5": h_s5, "hub_facts_5fam": h_h5}
                    pair_baselines[pid] = {
                        "test_swaps": test_swaps,
                        "X_d_te": X_d_te,
                        "n_train_pair": len(tr_pair),
                        "h_self": h_self,
                        "ref_k": ref_k,
                    }

                pb = pair_baselines[pid]
                test_swaps = pb["test_swaps"]
                X_d_te = pb["X_d_te"]
                h_self = pb["h_self"]

                # Deterministic nested ordering of `all5_known_tr` (180 ⊂ 359 ⊂ 718 ⊂ 1437)
                rng_o = np.random.default_rng(T3.det_seed(f"onb_order_{cid}"))
                perm_1437 = rng_o.permutation(len(all5_known_tr))
                ordered_1437 = [all5_known_tr[int(j)] for j in perm_1437]
                disjoint_known719_core = ordered_1437[718:]  # 719 facts strictly disjoint from first 180/359/718!

                by_k_out: dict[str, Any] = {}
                for k in WIDTHS_K:
                    h_pf = pb["ref_k"][k]["pairwise_facts"]
                    h_s5 = pb["ref_k"][k]["pairwise_facts_same5"]
                    h_h5 = pb["ref_k"][k]["hub_facts_5fam"]

                    def _fit_frozen_core4(core_idxs: list[int]) -> tuple[dict[str, Any], dict[str, Any]]:
                        pcas_c, Zs_c = {}, {}
                        for m in core4:
                            mu, V, rms, Z = fit_pca_safe(t3_caches[m]["fact_keys_d30"][core_idxs], k)
                            pcas_c[m] = (mu, V, rms)
                            Zs_c[m] = Z
                        _, hmaps_c = T3.fit_gpa_hub(Zs_c)
                        return pcas_c, hmaps_c

                    def _eval_curve(curve_name: str, core_idxs: list[int], sizes_to_run: tuple[int, ...]) -> dict[str, Any]:
                        pcas_c, hmaps_c = _fit_frozen_core4(core_idxs)
                        curve_res: dict[str, Any] = {"n_core_hub_facts": len(core_idxs), "by_n_onboard": {}}
                        for n_onb in sizes_to_run:
                            onb_idxs = ordered_1437[:n_onb]
                            # Project core4 onboarding facts into FROZEN core hub C_onb [n_onb, k]
                            C_onb = np.mean([
                                T3.apply_procrustes(apply_pca_safe(t3_caches[m]["fact_keys_d30"][onb_idxs], *pcas_c[m]), hmaps_c[m])
                                for m in core4
                            ], axis=0)
                            X_ho_onb = t3_caches[ho_mk]["fact_keys_d30"][onb_idxs]
                            mu_o, V_o, rms_o, Z_o = fit_pca_safe(X_ho_onb, k)
                            r_eff = int(V_o.shape[1])

                            # Forward-direction maps!
                            #   If heldout is DONOR: map Z_o -> C_onb, then unproject via core recip!
                            #   If heldout is RECIP: map C_onb -> Z_o, then unproject via (mu_o, V_o, rms_o)!
                            if role == "donor":
                                X_in_tr, Y_out_tr = Z_o, C_onb
                                X_in_te = apply_pca_safe(X_d_te, mu_o, V_o, rms_o)
                            else:
                                X_in_tr, Y_out_tr = C_onb, Z_o
                                X_in_te = T3.apply_procrustes(apply_pca_safe(X_d_te, *pcas_c[donor]), hmaps_c[donor])

                            mp_proc = fit_rect_procrustes(X_in_tr, Y_out_tr)
                            mp_ridge, ridge_meta = fit_ridge_cv(X_in_tr, Y_out_tr, seed=T3.det_seed(f"rcv_{cid}_{curve_name}_{k}_{n_onb}"))
                            mp_svds, svds_meta = fit_svd_shrink_procrustes_cv(X_in_tr, Y_out_tr, seed=T3.det_seed(f"scv_{cid}_{curve_name}_{k}_{n_onb}"))

                            def _to_recip_keys(mp_use: tuple[np.ndarray, np.ndarray, np.ndarray, float]) -> np.ndarray:
                                Y_te = apply_linear_map(X_in_te, mp_use)
                                if role == "donor":
                                    return invert_core_procrustes_to_native(Y_te, hmaps_c[recip], pcas_c[recip])
                                return unproject_pca_safe(Y_te, mu_o, V_o, rms_o)

                            hits_v = {}
                            for vname, mp_v in (("procrustes_std", mp_proc), ("ridge_procrustes_cv", mp_ridge), ("svd_shrink_procrustes_cv", mp_svds)):
                                K_hat = _to_recip_keys(mp_v)
                                hits_v[vname] = T3._eval_swap_pairs_batched(model, layers, tok, ids_list, subj_pos, records, test_swaps, li_star, K_hat, bs)

                            entry: dict[str, Any] = {
                                "n_onboard": int(n_onb),
                                "joiner_pca_eff_rank": r_eff,
                                "ridge_cv_meta": ridge_meta,
                                "svd_shrink_cv_meta": svds_meta,
                                "variants": {},
                            }
                            for vname, hv in hits_v.items():
                                rc = T3.boot_rate_ci(hv, T3.det_seed(f"rc_{cid}_{curve_name}_{k}_{n_onb}_{vname}"))
                                entry["variants"][vname] = {
                                    **rc,
                                    "ret_vs_pairwise_facts": T3.boot_ratio_ci(hv, h_pf, T3.det_seed(f"rpf_{cid}_{curve_name}_{k}_{n_onb}_{vname}")),
                                    "ret_vs_pairwise_facts_same5": T3.boot_ratio_ci(hv, h_s5, T3.det_seed(f"rs5_{cid}_{curve_name}_{k}_{n_onb}_{vname}")),
                                    "ret_vs_hub_facts_5fam": T3.boot_ratio_ci(hv, h_h5, T3.det_seed(f"rh5_{cid}_{curve_name}_{k}_{n_onb}_{vname}")),
                                }
                            entry["ridge_minus_procrustes"] = paired_diff_ci95(hits_v["ridge_procrustes_cv"], hits_v["procrustes_std"], T3.det_seed(f"drp_{cid}_{curve_name}_{k}_{n_onb}"))
                            entry["svd_shrink_minus_procrustes"] = paired_diff_ci95(hits_v["svd_shrink_procrustes_cv"], hits_v["procrustes_std"], T3.det_seed(f"dsp_{cid}_{curve_name}_{k}_{n_onb}"))
                            curve_res["by_n_onboard"][str(n_onb)] = entry
                            print(
                                f"  [{cid}:{curve_name}:k{k}:n={n_onb:4d}(r={r_eff:3d})] "
                                f"proc={hits_v['procrustes_std'].mean():.3f} | "
                                f"ridge={hits_v['ridge_procrustes_cv'].mean():.3f} (d={entry['ridge_minus_procrustes']['diff']:+.3f}, lam={ridge_meta['best_rel_lambda']}) | "
                                f"svds={hits_v['svd_shrink_procrustes_cv'].mean():.3f} (d={entry['svd_shrink_minus_procrustes']['diff']:+.3f}) | "
                                f"hub5={h_h5.mean():.3f} pf={h_pf.mean():.3f}",
                                flush=True,
                            )
                        return curve_res

                    c_disj = _eval_curve("disjoint_train_core", disjoint_tr_pool, ONBOARD_SIZES)
                    c_same = _eval_curve("same1437_core", all5_known_tr, ONBOARD_SIZES)
                    c_k719 = _eval_curve("disjoint_known719_core", disjoint_known719_core, (180, 359, 718))

                    by_k_out[f"k{k}"] = {
                        "baselines": {
                            "self_swap": T3.boot_rate_ci(h_self, T3.det_seed(f"b_ss_{cid}_{k}")),
                            "pairwise_facts": T3.boot_rate_ci(h_pf, T3.det_seed(f"b_pf_{cid}_{k}")),
                            "pairwise_facts_same5": T3.boot_rate_ci(h_s5, T3.det_seed(f"b_s5_{cid}_{k}")),
                            "hub_facts_5fam": T3.boot_rate_ci(h_h5, T3.det_seed(f"b_h5_{cid}_{k}")),
                        },
                        "disjoint_train_core_curve": c_disj,
                        "same1437_core_curve": c_same,
                        "disjoint_known719_core_curve": c_k719,
                    }

                report["cases"][cid] = {
                    "pair_id": pid,
                    "donor": donor,
                    "recip": recip,
                    "heldout_role": role,
                    "heldout_model": ho_mk,
                    "core4": list(core4),
                    "n_train_facts_pair": pb["n_train_pair"],
                    "n_test_swaps": len(test_swaps),
                    "by_k": by_k_out,
                }
                out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                _sync_file(out_json, sync_dir)
        finally:
            model = tok = layers = None
            gc.collect()
            torch.cuda.empty_cache()
            if args.clear_cache:
                _clear_hf_cache_repo(repo_id)

    report["status"] = "EXPLORATORY_HUB_T3B_ONBOARDING_CURVE_COMPLETE"
    report["total_elapsed_sec"] = round(time.time() - t0_all, 2)
    report["total_gpu_hours"] = round(report["total_elapsed_sec"] / 3600.0, 4)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _sync_file(out_json, sync_dir)
    flag = out_dir / "HUB_T3B_ONBOARDING_CURVE_COMPLETE.flag"
    flag.write_text("OK\n", encoding="utf-8")
    _sync_file(flag, sync_dir)
    print(f"\n[T3b_CURVE_DONE] elapsed={report['total_elapsed_sec']}s hours={report['total_gpu_hours']:.4f}", flush=True)


def run_self_test() -> None:
    print("=== Running T3b Onboarding Learning Curve --mode self_test (CPU only) ===")
    rng = np.random.default_rng(SEED_CURVE)

    # 1. Verify n_onb = 180 < k = 512 (low-sample high-rank regime) runs cleanly with zero NaN and
    #    that ridge_procrustes_cv beats unregularised Procrustes under noisy low-n onboarding!
    n_onb, n_te, D, k = 180, 100, 600, 512
    k_true = 32  # true low-rank shared signal + noisy residual
    Z_sig_tr = rng.standard_normal((n_onb, k_true))
    Z_sig_te = rng.standard_normal((n_te, k_true))
    Q_x, _ = np.linalg.qr(rng.standard_normal((D, k_true)))
    Q_y, _ = np.linalg.qr(rng.standard_normal((k, k_true)))
    X_tr = Z_sig_tr @ Q_x.T + 0.5 * rng.standard_normal((n_onb, D))
    Y_tr = Z_sig_tr @ Q_y.T + 0.5 * rng.standard_normal((n_onb, k))
    X_te = Z_sig_te @ Q_x.T + 0.5 * rng.standard_normal((n_te, D))
    Y_te_clean = Z_sig_te @ Q_y.T

    mu_x, V_x, rms_x, Z_x_tr = fit_pca_safe(X_tr, k)
    assert V_x.shape == (D, n_onb - 1), V_x.shape
    Z_x_te = apply_pca_safe(X_te, mu_x, V_x, rms_x)

    mp_p = fit_rect_procrustes(Z_x_tr, Y_tr)
    mp_r, rm = fit_ridge_cv(Z_x_tr, Y_tr, seed=11)
    mp_s, sm = fit_svd_shrink_procrustes_cv(Z_x_tr, Y_tr, seed=12)

    mse_p = float(np.mean((apply_linear_map(Z_x_te, mp_p) - Y_te_clean) ** 2))
    mse_r = float(np.mean((apply_linear_map(Z_x_te, mp_r) - Y_te_clean) ** 2))
    mse_s = float(np.mean((apply_linear_map(Z_x_te, mp_s) - Y_te_clean) ** 2))
    assert np.isfinite(mse_p) and np.isfinite(mse_r) and np.isfinite(mse_s)
    assert mse_r < mse_p and mse_s < mse_p, (mse_p, mse_r, mse_s)
    print(f"  [PASS] n_onb=180 < k=512 verified: MSE proc={mse_p:.4f} > ridge={mse_r:.4f} (lam={rm['best_rel_lambda']}) & svds={mse_s:.4f} (lam={sm['best_rel_lambda']})")

    # 2. Verify high-n noiseless recovery (n=600, k=64) achieves >0.99 cosine on all 3 variants
    n2, k2 = 600, 64
    Zt2 = rng.standard_normal((n2, k2))
    Zte2 = rng.standard_normal((50, k2))
    R2, _ = np.linalg.qr(rng.standard_normal((k2, k2)))
    mp_p2 = fit_rect_procrustes(Zt2, Zt2 @ R2)
    mp_r2, _ = fit_ridge_cv(Zt2, Zt2 @ R2, seed=21)
    mp_s2, _ = fit_svd_shrink_procrustes_cv(Zt2, Zt2 @ R2, seed=22)
    for nm, mp in (("proc", mp_p2), ("ridge", mp_r2), ("svds", mp_s2)):
        yh = apply_linear_map(Zte2, mp)
        yt = Zte2 @ R2
        c = float(np.mean(np.sum(yh * yt, axis=1) / (np.linalg.norm(yh, axis=1) * np.linalg.norm(yt, axis=1))))
        assert c > 0.99, (nm, c)
    print("  [PASS] Exact high-n recovery (>0.99 cosine) verified for all 3 variants")

    # 3. Full end-to-end 5-model synthetic GPA hub onboarding test (BOTH role=='donor' AND role=='recip',
    #    explicitly exercising `T3.fit_gpa_hub`, `T3.apply_procrustes`, AND `invert_core_procrustes_to_native`!)
    n_c, n_o, n_e, k3, d_nat = 300, 200, 60, 32, 48
    L_all = rng.standard_normal((n_c + n_o + n_e, k3))
    sl_c, sl_o, sl_e = slice(0, n_c), slice(n_c, n_c + n_o), slice(n_c + n_o, n_c + n_o + n_e)
    syn_models = {}
    for m_i in range(5):
        Q_m, _ = np.linalg.qr(rng.standard_normal((d_nat, k3)))
        shift_m = rng.standard_normal((1, d_nat)) * 2.0
        scale_m = 0.5 + 0.4 * m_i
        syn_models[f"m{m_i}"] = scale_m * (L_all @ Q_m.T) + shift_m
    core_names = ("m0", "m1", "m2", "m3")
    pcas_s, Zs_s = {}, {}
    for m in core_names:
        mu, V, rms, Z = fit_pca_safe(syn_models[m][sl_c], k3)
        pcas_s[m] = (mu, V, rms)
        Zs_s[m] = Z
    _, hmaps_s = T3.fit_gpa_hub(Zs_s)
    C_onb_s = np.mean([T3.apply_procrustes(apply_pca_safe(syn_models[m][sl_o], *pcas_s[m]), hmaps_s[m]) for m in core_names], axis=0)
    mu_4, V_4, rms_4, Z_4_onb = fit_pca_safe(syn_models["m4"][sl_o], k3)

    # Case A: heldout DONOR (m4 -> m1)
    mp_d = fit_rect_procrustes(Z_4_onb, C_onb_s)
    Y_h_d = apply_linear_map(apply_pca_safe(syn_models["m4"][sl_e], mu_4, V_4, rms_4), mp_d)
    K_hat_d = invert_core_procrustes_to_native(Y_h_d, hmaps_s["m1"], pcas_s["m1"])
    K_true_d = syn_models["m1"][sl_e]
    rel_err_d = float(np.linalg.norm(K_hat_d - K_true_d) / np.linalg.norm(K_true_d))
    assert rel_err_d < 1e-6, f"Held-out DONOR hub inversion failed! rel_err={rel_err_d}"

    # Case B: heldout RECIP (m1 -> m4)
    mp_r_e2e = fit_rect_procrustes(C_onb_s, Z_4_onb)
    X_in_e = T3.apply_procrustes(apply_pca_safe(syn_models["m1"][sl_e], *pcas_s["m1"]), hmaps_s["m1"])
    K_hat_r = unproject_pca_safe(apply_linear_map(X_in_e, mp_r_e2e), mu_4, V_4, rms_4)
    K_true_r = syn_models["m4"][sl_e]
    rel_err_r = float(np.linalg.norm(K_hat_r - K_true_r) / np.linalg.norm(K_true_r))
    assert rel_err_r < 1e-6, f"Held-out RECIP hub onboarding failed! rel_err={rel_err_r}"

    # Case C: dx > dy rectangular Procrustes exact recovery & optimal least-squares scale check (dx=64, dy=20)
    X_w, _ = np.linalg.qr(rng.standard_normal((120, 64)))
    X_w = X_w - X_w.mean(axis=0, keepdims=True)
    # Re-orthonormalize centered columns
    X_w, _ = np.linalg.qr(X_w)
    P_sub, _ = np.linalg.qr(rng.standard_normal((64, 20)))
    Y_n = 3.5 * (X_w @ P_sub) + 1.2
    mp_w = fit_rect_procrustes(X_w, Y_n)
    err_w = float(np.linalg.norm(apply_linear_map(X_w, mp_w) - Y_n) / np.linalg.norm(Y_n))
    assert err_w < 1e-10 and abs(mp_w[3] - 3.5) < 1e-10, f"Rectangular dx>dy Procrustes error={err_w}, s={mp_w[3]}"

    print(f"  [PASS] End-to-end 5-model GPA hub onboarding verified: donor_rel_err={rel_err_d:.2e}, recip_rel_err={rel_err_r:.2e}, rect_dx_gt_dy_err={err_w:.2e}")
    print("SELF_TEST_ALL_PASSED_OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Universal Edit Hub T3b Onboarding Learning Curve (180/359/718/1437)")
    ap.add_argument("--mode", required=True, choices=("self_test", "all"))
    ap.add_argument("--t3-cache-dir", type=Path, default=Path("/bucket/outputs_hub/t3"))
    ap.add_argument("--relations-dir", type=Path, default=Path("/tmp/mit_relations"))
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/hub_t3b_curve_out"))
    ap.add_argument("--sync-dir", type=Path, default=None)
    ap.add_argument("--resume-json", type=Path, default=None)
    ap.add_argument("--clear-cache", action="store_true")
    args = ap.parse_args()
    if args.mode == "self_test":
        run_self_test()
    else:
        run_all(args)


if __name__ == "__main__":
    main()
