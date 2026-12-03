#!/usr/bin/env python3
"""
Exploratory Item 167 — R1: Does the Student Already Follow the Path on T1c? (ZERO Training).
(Referee Note 2026-12-02 16:00 PT + Referee Correction 16:15 PT.)

STATUS: EXPLORATORY_UNREGISTERED (NO training; pre-committed BEFORE running; base models ONLY:
`google/gemma-4-E4B` vs `google/gemma-4-31B` activations from R0; ZERO task text or activations in git).

Exact Specification (16:00 PT + 16:15 PT):
  1. Run exact teacher T1c traces from R0 (`item167_t1c_r0_teacher_pack_local.npz`) through
     `google/gemma-4-E4B` base (`bf16`, exact B=1 unpadded forward pass, native single BOS).
  2. Per computed step-end token (strictly 2nd statement onward of each chain — asserted
     `step_chain_step_idxs >= 1`!), report linear CKA:
     - E4B `L14..L19` vs Teacher `L29..L33` (6x5 matrix + mean + concat band CKA + permuted null)
     - Depth grid `30 / 50 / 70 / 85%` (`E4B [12, 20, 29, 35]` vs `Teacher [18, 30, 41, 50]`).
  3. Linear probe (CPU centered Ridge regression in float64) for the computed running value just
     assigned at each step-end token (strictly 2nd statement onward of its own chain), per depth,
     for teacher and student; problem-grouped 5-fold held-out CV + permuted-label control.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import extract_partb_108_109_110_111_113b_cuda as PB
import item167_t1c_interleaved_chains as T1C
import run_exploratory_item167_r0_teacher_traces_cuda as R0

STUDENT_HF_ID = "google/gemma-4-E4B"
STUDENT_BAND_157 = (14, 15, 16, 17, 18, 19)
STUDENT_DEPTH_GRID_LAYERS = (12, 20, 29, 35)
STUDENT_ALL_LAYERS = tuple(sorted(set(STUDENT_BAND_157) | set(STUDENT_DEPTH_GRID_LAYERS)))  # 10 layers
RIDGE_ALPHA_MULT_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3)


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def linear_cka_float64(X: np.ndarray, Y: np.ndarray) -> float:
    X64 = np.asarray(X, dtype=np.float64)
    Y64 = np.asarray(Y, dtype=np.float64)
    assert X64.shape[0] == Y64.shape[0] and X64.shape[0] >= 3
    Xc = X64 - X64.mean(axis=0, keepdims=True)
    Yc = Y64 - Y64.mean(axis=0, keepdims=True)
    N, dx = Xc.shape
    dy = Yc.shape[1]
    if N <= min(dx, dy):
        Kx = Xc @ Xc.T
        Ky = Yc @ Yc.T
        num = float(np.sum(Kx * Ky))
        den = float(np.linalg.norm(Kx, "fro") * np.linalg.norm(Ky, "fro"))
    else:
        XtY = Xc.T @ Yc
        XtX = Xc.T @ Xc
        YtY = Yc.T @ Yc
        num = float(np.sum(XtY * XtY))
        den = float(np.linalg.norm(XtX, "fro") * np.linalg.norm(YtY, "fro"))
    return 0.0 if den <= 1e-18 else float(max(0.0, min(1.0, num / den)))


def _make_problem_folds(problem_ids: np.ndarray, n_folds: int = 5, seed: int = 167501) -> np.ndarray:
    uniq = np.unique(problem_ids)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq))
    pid_to_fold = {int(uniq[idx]): int(pos % n_folds) for pos, idx in enumerate(perm)}
    folds = np.array([pid_to_fold[int(p)] for p in problem_ids.tolist()], dtype=np.int32)
    for f in range(n_folds):
        assert len(set(problem_ids[folds == f].tolist()) & set(problem_ids[folds != f].tolist())) == 0
    return folds


def _ridge_scalar_fit_predict(X_tr: np.ndarray, y_tr: np.ndarray, X_ev: np.ndarray, alpha_mult: float) -> np.ndarray:
    Xtr = np.asarray(X_tr, dtype=np.float64)
    ytr = np.asarray(y_tr, dtype=np.float64)
    Xev = np.asarray(X_ev, dtype=np.float64)
    mu_x = Xtr.mean(axis=0, keepdims=True)
    mu_y = float(ytr.mean())
    Xc_tr = Xtr - mu_x
    yc_tr = ytr - mu_y
    Xc_ev = Xev - mu_x
    n_tr, d = Xc_tr.shape
    sq_norm_mean = float(np.sum(Xc_tr * Xc_tr) / max(1, n_tr))
    lam = max(1e-12, float(alpha_mult) * max(1e-12, sq_norm_mean))
    if n_tr <= d:
        K = Xc_tr @ Xc_tr.T
        K[np.diag_indices_from(K)] += lam
        dual_w = np.linalg.solve(K, yc_tr)
        return (Xc_ev @ (Xc_tr.T @ dual_w)) + mu_y
    G = Xc_tr.T @ Xc_tr
    G[np.diag_indices_from(G)] += lam
    w = np.linalg.solve(G, Xc_tr.T @ yc_tr)
    return (Xc_ev @ w) + mu_y


def _score_scalar_predictions(y_true: np.ndarray, y_pred: np.ndarray, problem_ids: np.ndarray, n_boot: int = 2000, seed: int = 167601) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    err = yt - yp
    sse = float(np.sum(err ** 2))
    sst = float(np.sum((yt - yt.mean()) ** 2))
    r2 = 1.0 - sse / max(1e-18, sst)
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    pearson_r = float(np.corrcoef(yt, yp)[0, 1]) if (np.std(yt) > 1e-12 and np.std(yp) > 1e-12) else 0.0
    exact_acc = float(np.mean(np.rint(yp).astype(np.int64) == np.rint(yt).astype(np.int64)))

    uniq_p, inv = np.unique(problem_ids, return_inverse=True)
    n_p = len(uniq_p)
    p_sse = np.bincount(inv, weights=err ** 2, minlength=n_p)
    p_ae = np.bincount(inv, weights=np.abs(err), minlength=n_p)
    p_cnt = np.bincount(inv, minlength=n_p).astype(np.float64)
    p_ysum = np.bincount(inv, weights=yt, minlength=n_p)
    p_y2sum = np.bincount(inv, weights=yt ** 2, minlength=n_p)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_p, size=(n_boot, n_p))
    b_cnt = p_cnt[idx].sum(axis=1)
    b_sse = p_sse[idx].sum(axis=1)
    b_ae = p_ae[idx].sum(axis=1)
    b_ysum = p_ysum[idx].sum(axis=1)
    b_y2sum = p_y2sum[idx].sum(axis=1)
    b_sst = np.maximum(1e-18, b_y2sum - (b_ysum ** 2) / np.maximum(1.0, b_cnt))
    r2_lo, r2_hi = np.quantile(1.0 - b_sse / b_sst, [0.025, 0.975])
    mae_lo, mae_hi = np.quantile(b_ae / np.maximum(1.0, b_cnt), [0.025, 0.975])
    return {
        "n_tokens": int(len(yt)),
        "n_problems": int(n_p),
        "r2": round(float(r2), 5),
        "r2_ci95": [round(float(r2_lo), 5), round(float(r2_hi), 5)],
        "pearson_r": round(float(pearson_r), 5),
        "mae": round(float(mae), 5),
        "mae_ci95": [round(float(mae_lo), 5), round(float(mae_hi), 5)],
        "rmse": round(float(rmse), 5),
        "exact_round_acc": round(float(exact_acc), 5),
    }


def run_cv_probe_with_permuted_control(X: np.ndarray, y: np.ndarray, problem_ids: np.ndarray, n_folds: int = 5, seed: int = 167700, n_boot: int = 2000) -> dict[str, Any]:
    folds = _make_problem_folds(problem_ids, n_folds=n_folds, seed=seed)

    def _run_one(y_vec: np.ndarray, s_tag: int) -> tuple[dict[str, Any], float]:
        oof = np.empty(len(y_vec), dtype=np.float64)
        chosen = []
        for f in range(n_folds):
            tr = folds != f
            va = folds == f
            inner_folds = _make_problem_folds(problem_ids[tr], n_folds=4, seed=s_tag + f)
            X_tr_f, y_tr_f = X[tr], y_vec[tr]
            best_a = RIDGE_ALPHA_MULT_GRID[0]
            best_mse = float("inf")
            for a_m in RIDGE_ALPHA_MULT_GRID:
                in_oof = np.empty(len(y_tr_f), dtype=np.float64)
                for inf in range(4):
                    itr, iva = inner_folds != inf, inner_folds == inf
                    in_oof[iva] = _ridge_scalar_fit_predict(X_tr_f[itr], y_tr_f[itr], X_tr_f[iva], a_m)
                mse = float(np.mean((y_tr_f - in_oof) ** 2))
                if mse < best_mse:
                    best_mse, best_a = mse, float(a_m)
            chosen.append(best_a)
            oof[va] = _ridge_scalar_fit_predict(X_tr_f, y_tr_f, X[va], best_a)
        return _score_scalar_predictions(y_vec, oof, problem_ids, n_boot=n_boot, seed=s_tag + 99), float(np.median(chosen))

    true_stats, med_a_t = _run_one(y, seed + 1)
    y_perm = np.random.default_rng(seed + 777).permutation(y)
    perm_stats, med_a_p = _run_one(y_perm, seed + 2)
    return {
        "true_label": {**true_stats, "median_cv_alpha_mult": med_a_t},
        "permuted_label_control": {**perm_stats, "median_cv_alpha_mult": med_a_p},
        "r2_gap_true_minus_perm": round(true_stats["r2"] - perm_stats["r2"], 5),
    }


@torch.no_grad()
def _extract_e4b_step_end_activations(model, pack: dict[str, np.ndarray], dev: torch.device) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    t0 = time.time()
    layers, _emb = PB._find_decoder_layers_and_embed(model)
    assert len(layers) == 42
    assert tuple(PB._depth_to_layer_idx(len(layers), d) for d in R0.DEPTH_GRID_PCTS) == STUDENT_DEPTH_GRID_LAYERS
    d_stu = 2560
    cap: dict[int, torch.Tensor] = {}
    hooks = [
        layers[li].register_forward_hook(
            lambda _m, _i, o, idx=li: cap.__setitem__(idx, (o[0] if isinstance(o, tuple) else o).detach())
        )
        for li in STUDENT_ALL_LAYERS
    ]

    def _pass_split(fids_flat: np.ndarray, fids_off: np.ndarray, se_flat: np.ndarray, se_off: np.ndarray, tag: str) -> dict[int, np.ndarray]:
        n_prob = len(fids_off) - 1
        out = {li: np.empty((len(se_flat), d_stu), dtype=np.float16) for li in STUDENT_ALL_LAYERS}
        for pi in range(n_prob):
            a0, a1 = int(fids_off[pi]), int(fids_off[pi + 1])
            s0, s1 = int(se_off[pi]), int(se_off[pi + 1])
            cap.clear()
            inp = torch.tensor(fids_flat[a0:a1], dtype=torch.long, device=dev).unsqueeze(0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                PB._forward_hidden_only(model, inp, torch.ones_like(inp))
            pos_t = torch.tensor(se_flat[s0:s1], dtype=torch.long, device=dev)
            for li in STUDENT_ALL_LAYERS:
                out[li][s0:s1] = cap[li][0, pos_t, :].to(torch.float16).cpu().numpy()
            cap.clear()
            del inp, pos_t
            if (pi + 1) % 250 == 0 or (pi + 1) == n_prob:
                print(f"  [ITEM167_R1_E4B:{tag}] {pi+1}/{n_prob} ({time.time()-t0:.1f}s)", flush=True)
        return out

    try:
        e4b_fit = _pass_split(pack["fit_full_ids_flat"], pack["fit_full_ids_offsets"], pack["fit_step_end_in_full_flat"], pack["fit_step_end_offsets"], "fit")
        e4b_test = _pass_split(pack["test_full_ids_flat"], pack["test_full_ids_offsets"], pack["test_step_end_in_full_flat"], pack["test_step_end_offsets"], "test")
    finally:
        for hk in hooks:
            hk.remove()
    return e4b_fit, e4b_test


def _compute_cka_suite(e4b_acts: dict[int, np.ndarray], t31b_acts: dict[int, np.ndarray], seed: int) -> dict[str, Any]:
    band_mat = {}
    band_vals = []
    for sl in STUDENT_BAND_157:
        band_mat[f"e4b_L{sl}"] = {}
        for tl in R0.TEACHER_BAND_157:
            c = linear_cka_float64(e4b_acts[sl], t31b_acts[tl])
            band_mat[f"e4b_L{sl}"][f"t31b_L{tl}"] = round(c, 5)
            band_vals.append(c)

    e4b_cat = np.concatenate([e4b_acts[sl].astype(np.float32) for sl in STUDENT_BAND_157], axis=1)
    t31b_cat = np.concatenate([t31b_acts[tl].astype(np.float32) for tl in R0.TEACHER_BAND_157], axis=1)
    band_concat_cka = linear_cka_float64(e4b_cat, t31b_cat)
    perm = np.random.default_rng(seed).permutation(len(e4b_cat))
    band_concat_null = linear_cka_float64(e4b_cat, t31b_cat[perm])
    del e4b_cat, t31b_cat

    grid_mat = {}
    grid_diag = {}
    for dp, sl in zip(R0.DEPTH_GRID_PCTS, STUDENT_DEPTH_GRID_LAYERS):
        grid_mat[f"e4b_{dp}pct_L{sl}"] = {}
        for tp, tl in zip(R0.DEPTH_GRID_PCTS, R0.TEACHER_DEPTH_GRID_LAYERS):
            c = linear_cka_float64(e4b_acts[sl], t31b_acts[tl])
            grid_mat[f"e4b_{dp}pct_L{sl}"][f"t31b_{tp}pct_L{tl}"] = round(c, 5)
            if dp == tp:
                c_null = linear_cka_float64(e4b_acts[sl], t31b_acts[tl][perm])
                grid_diag[f"d{dp}"] = {"e4b_layer": int(sl), "t31b_layer": int(tl), "cka": round(c, 5), "permuted_null_cka": round(c_null, 5)}
    return {
        "n_computed_step_end_tokens": int(len(e4b_acts[STUDENT_BAND_157[0]])),
        "band_e4b_L14_19_vs_t31b_L29_33": {
            "matrix": band_mat,
            "mean_pair_cka": round(float(np.mean(band_vals)), 5),
            "max_pair_cka": round(float(np.max(band_vals)), 5),
            "concat_band_cka": round(band_concat_cka, 5),
            "concat_band_permuted_null_cka": round(band_concat_null, 5),
        },
        "depth_grid_30_50_70_85": {"matrix": grid_mat, "matched_depth_diagonal": grid_diag},
    }


def _self_test() -> None:
    rng = np.random.default_rng(167901)
    n_probs, steps_per_prob = 80, 4
    n = n_probs * steps_per_prob
    pids = np.repeat(np.arange(n_probs, dtype=np.int32), steps_per_prob)
    Z = rng.normal(size=(n, 8))
    y = (5.0 * Z[:, 0] - 3.0 * Z[:, 1]).astype(np.float64)
    A, _ = np.linalg.qr(rng.normal(size=(32, 8)))
    B, _ = np.linalg.qr(rng.normal(size=(48, 8)))
    X_s = (Z @ A.T + rng.normal(scale=0.05, size=(n, 32))).astype(np.float32)
    X_t = (Z @ B.T + rng.normal(scale=0.05, size=(n, 48))).astype(np.float32)
    cka_t = linear_cka_float64(X_s, X_t)
    cka_n = linear_cka_float64(X_s, X_t[rng.permutation(n)])
    assert cka_t > 0.95 and cka_n < 0.25
    pr = run_cv_probe_with_permuted_control(X_s, y, pids, n_folds=5, seed=167902, n_boot=300)
    assert pr["true_label"]["r2"] > 0.90 and pr["permuted_label_control"]["r2"] < 0.10
    print(f"[ITEM167_R1_SELF_TEST] PASS | CKA true={cka_t:.4f} null={cka_n:.4f} | Probe R^2 true={pr['true_label']['r2']:.4f} perm={pr['permuted_label_control']['r2']:.4f}")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[5]
    ap = argparse.ArgumentParser(description="Item 167 R1 (T1c): E4B vs 31B step-end CKA & computed-value linear probe")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--r0-pack-npz", type=Path, default=repo_root.parent / "item167_t1c_out" / "item167_t1c_r0_teacher_pack_local.npz")
    ap.add_argument("--e4b-step-acts-npz", type=Path, default=None, help="Optional pre-captured bf16 CUDA E4B step-end NPZ for strictly CPU scoring.")
    ap.add_argument("--out-json", type=Path, default=SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_item167_t1c_r1_student_probe_cka_report.json")
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return

    t0 = time.time()
    hf_token = os.environ.get("HF_TOKEN") or None

    r0_pack_sha = _sha256_file(args.r0_pack_npz)
    z = np.load(args.r0_pack_npz, allow_pickle=False)
    pack = {k: z[k] for k in z.files}
    # Assert strictly computed values only (2nd statement onward of each chain, 16:15 PT rule!)
    assert np.all(pack["fit_step_chain_step_idxs"] >= 1) and np.all(pack["test_step_chain_step_idxs"] >= 1)

    e4b_acts_sha = None
    if args.e4b_step_acts_npz is not None:
        e4b_acts_sha = _sha256_file(args.e4b_step_acts_npz)
        with np.load(args.e4b_step_acts_npz, allow_pickle=False) as ze:
            assert str(ze["r0_pack_sha"].item()) == r0_pack_sha, "R0 pack SHA mismatch with pre-captured E4B step-end NPZ!"
            rev_e4b = str(ze["student_rev_sha"].item())
            e4b_fit = {li: ze[f"fit_step_L{li}"] for li in STUDENT_ALL_LAYERS}
            e4b_test = {li: ze[f"test_step_L{li}"] for li in STUDENT_ALL_LAYERS}
    else:
        assert torch.cuda.is_available(), "CUDA GPU required for Item 167 R1 unless --e4b-step-acts-npz is supplied"
        dev = torch.device("cuda")
        model_e4b, _tok_e4b, rev_e4b = PB._load_model_bf16(STUDENT_HF_ID, hf_token)
        e4b_fit, e4b_test = _extract_e4b_step_end_activations(model_e4b, pack, dev)
        del model_e4b
        gc.collect()
        torch.cuda.empty_cache()

    t31b_fit = {li: pack[f"fit_step_L{li}"] for li in R0.TEACHER_ALL_LAYERS}
    t31b_test = {li: pack[f"test_step_L{li}"] for li in R0.TEACHER_ALL_LAYERS}
    fit_y = pack["fit_step_running_vals"].astype(np.float64)
    fit_pids = pack["fit_step_problem_pos"].astype(np.int32)
    test_y = pack["test_step_running_vals"].astype(np.float64)
    test_pids = pack["test_step_problem_pos"].astype(np.int32)
    test_lens = pack["test_step_lengths"].astype(np.int32)

    print("[ITEM167_R1] Computing linear CKA on T1c computed step-end tokens...", flush=True)
    cka_fit = _compute_cka_suite(e4b_fit, t31b_fit, seed=167801)
    cka_test_all = _compute_cka_suite(e4b_test, t31b_test, seed=167802)
    cka_test_by_len = {}
    for L in T1C.TEST_LENGTHS:
        m = test_lens == L
        if int(m.sum()) >= 10:
            cka_test_by_len[f"L{L}"] = _compute_cka_suite(
                {li: e4b_test[li][m] for li in STUDENT_ALL_LAYERS},
                {li: t31b_test[li][m] for li in R0.TEACHER_ALL_LAYERS},
                seed=167810 + L,
            )
    m_long = test_lens >= 6
    cka_test_long = (
        _compute_cka_suite({li: e4b_test[li][m_long] for li in STUDENT_ALL_LAYERS}, {li: t31b_test[li][m_long] for li in R0.TEACHER_ALL_LAYERS}, seed=167899)
        if int(m_long.sum()) >= 10
        else None
    )

    print("[ITEM167_R1] Fitting problem-grouped 5-fold CV linear probes (CPU, computed values only + permuted control)...", flush=True)
    probes_depth_grid: dict[str, Any] = {}
    for dp, sl, tl in zip(R0.DEPTH_GRID_PCTS, STUDENT_DEPTH_GRID_LAYERS, R0.TEACHER_DEPTH_GRID_LAYERS):
        t_fit_cv = run_cv_probe_with_permuted_control(t31b_fit[tl], fit_y, fit_pids, n_folds=5, seed=167700 + dp)
        s_fit_cv = run_cv_probe_with_permuted_control(e4b_fit[sl], fit_y, fit_pids, n_folds=5, seed=167710 + dp)
        t_test_cv = run_cv_probe_with_permuted_control(t31b_test[tl], test_y, test_pids, n_folds=5, seed=167720 + dp) if len(test_y) >= 25 else None
        s_test_cv = run_cv_probe_with_permuted_control(e4b_test[sl], test_y, test_pids, n_folds=5, seed=167730 + dp) if len(test_y) >= 25 else None

        t_pred_te = _ridge_scalar_fit_predict(t31b_fit[tl], fit_y, t31b_test[tl], t_fit_cv["true_label"]["median_cv_alpha_mult"])
        s_pred_te = _ridge_scalar_fit_predict(e4b_fit[sl], fit_y, e4b_test[sl], s_fit_cv["true_label"]["median_cv_alpha_mult"])
        t_f2t_by_l, s_f2t_by_l = {}, {}
        for L in T1C.TEST_LENGTHS:
            m = test_lens == L
            if int(m.sum()) >= 5:
                t_f2t_by_l[f"L{L}"] = _score_scalar_predictions(test_y[m], t_pred_te[m], test_pids[m], n_boot=1000, seed=167740 + dp + L)
                s_f2t_by_l[f"L{L}"] = _score_scalar_predictions(test_y[m], s_pred_te[m], test_pids[m], n_boot=1000, seed=167750 + dp + L)

        probes_depth_grid[f"d{dp}"] = {
            "depth_pct": int(dp),
            "teacher_layer": int(tl),
            "student_layer": int(sl),
            "fit_5fold_cv": {"teacher_31b": t_fit_cv, "student_e4b": s_fit_cv},
            "test_5fold_cv": {"teacher_31b": t_test_cv, "student_e4b": s_test_cv},
            "fit_to_test_transfer": {
                "teacher_31b_all": _score_scalar_predictions(test_y, t_pred_te, test_pids, n_boot=2000, seed=167760 + dp),
                "student_e4b_all": _score_scalar_predictions(test_y, s_pred_te, test_pids, n_boot=2000, seed=167770 + dp),
                "teacher_31b_by_length": t_f2t_by_l,
                "student_e4b_by_length": s_f2t_by_l,
            },
        }
        print(
            f"  [ITEM167_R1 PROBE d{dp}%] FIT-CV R^2: 31B={t_fit_cv['true_label']['r2']:.4f} (perm={t_fit_cv['permuted_label_control']['r2']:.4f}) | "
            f"E4B={s_fit_cv['true_label']['r2']:.4f} (perm={s_fit_cv['permuted_label_control']['r2']:.4f}) || "
            f"TEST-CV R^2: 31B={t_test_cv['true_label']['r2']:.4f} E4B={s_test_cv['true_label']['r2']:.4f}",
            flush=True,
        )

    t_fit_bcat = np.concatenate([t31b_fit[tl].astype(np.float32) for tl in R0.TEACHER_BAND_157], axis=1)
    s_fit_bcat = np.concatenate([e4b_fit[sl].astype(np.float32) for sl in STUDENT_BAND_157], axis=1)
    t_test_bcat = np.concatenate([t31b_test[tl].astype(np.float32) for tl in R0.TEACHER_BAND_157], axis=1)
    s_test_bcat = np.concatenate([e4b_test[sl].astype(np.float32) for sl in STUDENT_BAND_157], axis=1)
    band_probe = {
        "fit_5fold_cv": {
            "teacher_L29_33": run_cv_probe_with_permuted_control(t_fit_bcat, fit_y, fit_pids, n_folds=5, seed=167780),
            "student_L14_19": run_cv_probe_with_permuted_control(s_fit_bcat, fit_y, fit_pids, n_folds=5, seed=167781),
        },
        "test_5fold_cv": {
            "teacher_L29_33": run_cv_probe_with_permuted_control(t_test_bcat, test_y, test_pids, n_folds=5, seed=167782),
            "student_L14_19": run_cv_probe_with_permuted_control(s_test_bcat, test_y, test_pids, n_folds=5, seed=167783),
        },
    }

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "item": "item167_t1c_r1_student_probe_and_cka",
        "source_directive": "REFEREE NOTE 16:00 PT + REFEREE CORRECTION 16:15 PT (T1c computed values only)",
        "student_training_performed": False,
        "probe_target_rule": "computed_values_only_2nd_statement_onward_of_own_chain_asserted",
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "r0_pack_npz_name": args.r0_pack_npz.name,
        "r0_pack_npz_sha256": r0_pack_sha,
        "e4b_step_acts_npz_name": args.e4b_step_acts_npz.name if args.e4b_step_acts_npz is not None else None,
        "e4b_step_acts_npz_sha256": e4b_acts_sha,
        "models": {
            "teacher": {"hf_id": R0.TEACHER_HF_ID, "rev_sha": str(pack["teacher_rev_sha"]), "band_157": list(R0.TEACHER_BAND_157), "depth_grid_layers": list(R0.TEACHER_DEPTH_GRID_LAYERS)},
            "student": {"hf_id": STUDENT_HF_ID, "rev_sha": rev_e4b, "band_157": list(STUDENT_BAND_157), "depth_grid_layers": list(STUDENT_DEPTH_GRID_LAYERS)},
        },
        "computed_step_counts": {
            "fit_n_problems": int(len(pack["fit_kept_item_idx"])),
            "fit_n_computed_step_end_tokens": int(len(fit_y)),
            "test_n_problems": int(len(pack["test_kept_global_idx"])),
            "test_n_computed_step_end_tokens": int(len(test_y)),
        },
        "cka": {"fit_L2_4": cka_fit, "test_all_L2_16": cka_test_all, "test_long_L6_16": cka_test_long, "test_by_length": cka_test_by_len},
        "linear_running_value_probes": {"by_depth_grid": probes_depth_grid, "band_concat_L14_19_vs_L29_33": band_probe},
        "elapsed_s": round(time.time() - t0, 1),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_sha = _sha256_file(args.out_json)
    print(f"[ITEM167_R1] DONE_OK json={args.out_json.name} sha={out_sha[:12]} elapsed_s={report['elapsed_s']}", flush=True)


if __name__ == "__main__":
    main()
