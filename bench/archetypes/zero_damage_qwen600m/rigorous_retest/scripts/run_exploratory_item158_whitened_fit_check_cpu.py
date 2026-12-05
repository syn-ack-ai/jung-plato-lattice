#!/usr/bin/env python3
"""
Exploratory Item 158 (Author Direction 2026-11-30 23:50 PT, Section B) — Whitened Procrustes Fit Check
(CPU-only, NO training, clause_end `pts` read, depths 30/50/70/85, Item 116 train/eval passages).

STATUS: EXPLORATORY_UNREGISTERED (Pre-committed BEFORE running; zero GPU, zero training, zero paper edits,
zero text stored in output JSON).

Exact Specification (Section B.1-B.4):
  - Pairs (`clause_end` `pts` read, depths 30 / 50 / 70 / 85, Item 116 Sec. 4.1 train/eval passages):
      a. `gemma4_31b_base` -> `qwen3_06b_base`
      b. `gemma4_31b_base` -> `gemma4_e4b_base`
      c. `C0b` consensus -> `qwen3_06b_base` (Sec. 4.1 base-teacher consensus built from the base teachers
         already on disk: `gemma4_31b_base, qwen35_9b_base, mistral7b_base, olmo3_7b_base`, plus 5-teacher
         with `llama31_8b_base` if on disk)
      d. `gemma4_31b` (chat) -> `qwen3_06b_base` (from states ALREADY on disk; Stage A pairing; no new chat run)
  - Maps on top-256 train-PCA directions:
      * `plain_procrustes` (exact Item 116 definition — reproduces 0.07262 at d50 for pair a)
      * `whitened_procrustes` with `alpha in {0.25, 0.5, 1.0}` and shrinkage `gamma = 0.02`, with whitening
        covariances fitted strictly on `train` passages ONLY
      * `ridge` as the reference (exact Item 116 definition — reproduces 0.48205 at d50 for pair a)
  - Reports held-out fit in the ORIGINAL target space using BOTH:
      1. Exact Item 116 symmetric similarity `0.5 * (R^2(src->tgt) + R^2(tgt->src))` (2-fold group-aware CV
         on eval, matching 0.073 & 0.482 bit-for-bit)
      2. Directed `src -> tgt` held-out `R^2_frob` in original target space (both 2-fold eval CV and
         pure train-fitted zero-fold map sensitivity)
    with 10,000 paired 400-group bootstrap 95% CIs for `whitened - plain`.
  - Pre-stated guess to test (B.4): for pair a (`gemma4_31b_base -> qwen3_06b_base`) at 50% depth, the
    whitened fit exceeds the plain fit (`0.073`) with a 95% CI above zero and moves toward the ridge figure (`0.482`).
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
REPO_ROOT = SCRIPT_DIR.parents[4]
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(REPO_ROOT.parent)))
REPO_ARCH = REPO_ROOT / "bench" / "archetypes"

for _p in (str(REPO_ARCH), str(REPO_ARCH / "fluent"), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import plato_data as PD  # noqa: E402
import run_prereg_item116_base_vs_chat_convergence_cpu as I116  # noqa: E402

DEPTHS_4 = (30, 50, 70, 85)
ALPHAS = (0.25, 0.5, 1.0)
GAMMA = 0.02


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _cov_powers_from_train(X_tr: np.ndarray, alpha: float, gamma: float = GAMMA):
    """Fit centered shrinkage covariance powers `(C_tr)^{-alpha}` and `(C_tr)^{+alpha}` strictly on train passages."""
    X64 = X_tr.astype(np.float64)
    mu = X64.mean(axis=0, keepdims=True)
    Xc = X64 - mu
    cov = (Xc.T @ Xc) / float(max(1, Xc.shape[0] - 1))
    evals, evecs = np.linalg.eigh(cov)
    evals = np.maximum(evals, 0.0)
    mean_lam = float(np.mean(evals))
    reg = float(gamma) * max(1e-12, mean_lam)
    lam_sh = (1.0 - float(gamma)) * evals + reg
    C_neg = (evecs * (lam_sh ** (-alpha))[None, :]) @ evecs.T
    C_pos = (evecs * (lam_sh ** (+alpha))[None, :]) @ evecs.T
    return mu, C_neg, C_pos


def _whitened_dir_errors_2fold(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_ev: np.ndarray,
    Y_ev: np.ndarray,
    alpha: float,
    folds: np.ndarray,
    gids: np.ndarray,
    ng: int,
):
    """Fit whitening `(C_x^{-alpha}, C_y^{-alpha}, C_y^{+alpha})` on TRAIN ONLY; fit orthogonal Procrustes R
    in whitened space on each eval train-fold (matching Item 116's 2-fold protocol) and evaluate predictions
    in the ORIGINAL target space `Y_ev`."""
    _, Cx_neg, _ = _cov_powers_from_train(X_tr, alpha, GAMMA)
    _, Cy_neg, Cy_pos = _cov_powers_from_train(Y_tr, alpha, GAMMA)

    pred = np.empty_like(Y_ev, dtype=np.float64)
    for tf in (0, 1):
        mt, me = (folds != tf), (folds == tf)
        mx = X_ev[mt].mean(axis=0, keepdims=True)
        my = Y_ev[mt].mean(axis=0, keepdims=True)
        Zx_tr = (X_ev[mt] - mx) @ Cx_neg
        Zy_tr = (Y_ev[mt] - my) @ Cy_neg
        U, _, Vt = np.linalg.svd(Zx_tr.T @ Zy_tr, full_matrices=False)
        R = U @ Vt
        # Map back into original target space: W = Cx_neg @ R @ Cy_pos
        W = Cx_neg @ R @ Cy_pos
        pred[me] = (X_ev[me] - mx) @ W + my

    mu_y = Y_ev.mean(axis=0, keepdims=True)
    g_sse = np.bincount(gids, weights=np.sum((Y_ev - pred) ** 2, axis=1), minlength=ng).astype(np.float64)
    g_sst = np.bincount(gids, weights=np.sum((Y_ev - mu_y) ** 2, axis=1), minlength=ng).astype(np.float64)
    return g_sse, g_sst


def _pure_train_fitted_errors(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_ev: np.ndarray,
    Y_ev: np.ndarray,
    kind: str,
    alpha: float,
    gids: np.ndarray,
    ng: int,
):
    """Sensitivity: fit BOTH whitening AND map strictly on `Z_tr` (zero eval fitting), evaluate on `Z_ev`."""
    mx = X_tr.mean(axis=0, keepdims=True)
    my = Y_tr.mean(axis=0, keepdims=True)
    Xc, Yc = X_tr - mx, Y_tr - my
    if kind == "plain":
        p = PD.fit_procrustes_map(X_tr, Y_tr)
        pred = PD.apply_procrustes_map(X_ev, p)
    elif kind == "whitened":
        _, Cx_neg, _ = _cov_powers_from_train(X_tr, alpha, GAMMA)
        _, Cy_neg, Cy_pos = _cov_powers_from_train(Y_tr, alpha, GAMMA)
        Zx = Xc @ Cx_neg
        Zy = Yc @ Cy_neg
        U, _, Vt = np.linalg.svd(Zx.T @ Zy, full_matrices=False)
        W = Cx_neg @ (U @ Vt) @ Cy_pos
        pred = (X_ev - mx) @ W + my
    elif kind == "ridge":
        h = len(Xc) // 2
        best_a, best_r2 = 100.0, -1e9
        for a in I116.RIDGE_GRID:
            W_i = np.linalg.solve(Xc[:h].T @ Xc[:h] + float(a) * np.eye(Xc.shape[1]), Xc[:h].T @ Yc[:h])
            r2_v = 1.0 - float(np.sum((Yc[h:] - Xc[h:] @ W_i) ** 2)) / max(1e-12, float(np.sum(Yc[h:] ** 2)))
            if r2_v > best_r2:
                best_r2, best_a = r2_v, a
        W = np.linalg.solve(Xc.T @ Xc + float(best_a) * np.eye(Xc.shape[1]), Xc.T @ Yc)
        pred = (X_ev - mx) @ W + my
    else:
        raise ValueError(kind)
    mu_y = Y_ev.mean(axis=0, keepdims=True)
    g_sse = np.bincount(gids, weights=np.sum((Y_ev - pred) ** 2, axis=1), minlength=ng).astype(np.float64)
    g_sst = np.bincount(gids, weights=np.sum((Y_ev - mu_y) ** 2, axis=1), minlength=ng).astype(np.float64)
    return g_sse, g_sst


def _boot_sym_and_dir_diff(
    sse_a12, sst_a2, sse_a21, sst_a1,
    sse_b12, sst_b2, sse_b21, sst_b1,
    seed: int,
    n_boot: int = 10000,
) -> dict:
    ng = len(sse_a12)
    r_a12 = 1.0 - float(sse_a12.sum()) / max(1e-12, float(sst_a2.sum()))
    r_a21 = 1.0 - float(sse_a21.sum()) / max(1e-12, float(sst_a1.sum()))
    r_b12 = 1.0 - float(sse_b12.sum()) / max(1e-12, float(sst_b2.sum()))
    r_b21 = 1.0 - float(sse_b21.sum()) / max(1e-12, float(sst_b1.sum()))
    sym_a = 0.5 * (r_a12 + r_a21)
    sym_b = 0.5 * (r_b12 + r_b21)

    rng = np.random.default_rng(seed)
    sym_d = np.empty(n_boot, dtype=np.float64)
    dir_d = np.empty(n_boot, dtype=np.float64)
    for st in range(0, n_boot, 1000):
        m = min(1000, n_boot - st)
        idx = rng.integers(0, ng, size=(m, ng))
        W = np.zeros((m, ng), dtype=np.float64)
        np.add.at(W, (np.arange(m)[:, None], idx), 1.0)
        ra12 = 1.0 - (W @ sse_a12) / np.maximum(1e-12, W @ sst_a2)
        ra21 = 1.0 - (W @ sse_a21) / np.maximum(1e-12, W @ sst_a1)
        rb12 = 1.0 - (W @ sse_b12) / np.maximum(1e-12, W @ sst_b2)
        rb21 = 1.0 - (W @ sse_b21) / np.maximum(1e-12, W @ sst_b1)
        sym_d[st : st + m] = 0.5 * (ra12 + ra21) - 0.5 * (rb12 + rb21)
        dir_d[st : st + m] = ra12 - rb12

    slo, shi = np.percentile(sym_d, [2.5, 97.5])
    dlo, dhi = np.percentile(dir_d, [2.5, 97.5])
    return {
        "sym_r2": round(sym_a, 5),
        "dir_src_to_tgt_r2": round(r_a12, 5),
        "dir_tgt_to_src_r2": round(r_a21, 5),
        "sym_minus_plain": {
            "diff": round(sym_a - sym_b, 5),
            "ci95": [round(float(slo), 5), round(float(shi), 5)],
            "sig_gt_0": bool(slo > 0.0),
            "sig_lt_0": bool(shi < 0.0),
        },
        "dir_minus_plain": {
            "diff": round(r_a12 - r_b12, 5),
            "ci95": [round(float(dlo), 5), round(float(dhi), 5)],
            "sig_gt_0": bool(dlo > 0.0),
            "sig_lt_0": bool(dhi < 0.0),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states-dir", type=Path, required=True)
    ap.add_argument("--plato-dir", type=Path, default=REPO_ARCH / "fluent/plato")
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "exploratory_item158_whitened_fit_check_report.json")
    args = ap.parse_args()
    t0 = time.time()

    tr_rows = [json.loads(l) for l in open(args.plato_dir / "passages.jsonl", encoding="utf-8") if l.strip()]
    ev_rows = [json.loads(l) for l in open(args.plato_dir / "eval_passages.jsonl", encoding="utf-8") if l.strip()]

    # Load exact Item 116 12-model mask (so plain Procrustes & Ridge reproduce Item 116's 0.073 & 0.482 bit-for-bit!)
    req_116_models = [m for _, _, mb, mc in I116.FAMILIES_116 for m in (mb, mc)]
    extra_llama = "llama31_8b_base"
    loaded = {m: np.load(args.states_dir / f"sec41_states_{m}.npz") for m in req_116_models}
    has_llama = (args.states_dir / f"sec41_states_{extra_llama}.npz").exists()
    if has_llama:
        loaded[extra_llama] = np.load(args.states_dir / f"sec41_states_{extra_llama}.npz")

    # Joint ok mask matching Item 116 exactly (12 base+chat models; verify llama matches or intersect for C0b5)
    tr_keep = np.ones(len(tr_rows), dtype=bool)
    ev_keep = np.ones(len(ev_rows), dtype=bool)
    for m in req_116_models:
        tr_keep &= loaded[m]["tr_ok"].astype(bool)
        ev_keep &= loaded[m]["ev_ok"].astype(bool)
    if has_llama:
        # Check if llama drops any passage; only intersect if needed for C0b5 separately so pairs a/b/d match Item 116 exactly!
        llama_same_mask = bool(np.array_equal(tr_keep & loaded[extra_llama]["tr_ok"].astype(bool), tr_keep) and np.array_equal(ev_keep & loaded[extra_llama]["ev_ok"].astype(bool), ev_keep))
    else:
        llama_same_mask = False

    ev_gids, ev_doms = [], []
    for i, r in enumerate(ev_rows):
        if ev_keep[i]:
            ns = len(r["segs"])
            ev_gids.extend([str(r["group_id"])] * ns)
            ev_doms.extend([str(r["domain"])] * ns)
    folds, gids, ng = I116._make_sec41_folds(ev_gids, ev_doms)
    print(f"[ITEM158] n_tr={int(tr_keep.sum())} n_ev={int(ev_keep.sum())} n_groups={ng} has_llama={has_llama} llama_same_mask={llama_same_mask}", flush=True)

    c0b_teachers = ["gemma4_31b_base", "qwen35_9b_base", "mistral7b_base", "olmo3_7b_base"]
    if has_llama and llama_same_mask:
        c0b_teachers.append(extra_llama)

    pairs_spec = [
        ("pair_a__gemma4_31b_base_to_qwen3_06b_base", "gemma4_31b_base", "qwen3_06b_base"),
        ("pair_b__gemma4_31b_base_to_gemma4_e4b_base", "gemma4_31b_base", "gemma4_e4b_base"),
        ("pair_c__C0b_sec41_to_qwen3_06b_base", "C0b_sec41", "qwen3_06b_base"),
        ("pair_d__gemma4_31b_chat_to_qwen3_06b_base", "gemma4_31b", "qwen3_06b_base"),
    ]
    needed_models = sorted(set(c0b_teachers + ["gemma4_31b_base", "qwen3_06b_base", "gemma4_e4b_base", "gemma4_31b"]))

    by_pair = {pkey: {} for pkey, _, _ in pairs_spec}
    for dep in DEPTHS_4:
        dk = f"d{dep}"
        Z_tr, Z_ev = {}, {}
        for m in needed_models:
            d = loaded[m]
            Xtr = I116._slice_pts_keep(d[f"tr_pts_{dep}"], d["tr_cnt"], d["tr_ok"], tr_keep)
            Xev = I116._slice_pts_keep(d[f"ev_pts_{dep}"], d["ev_cnt"], d["ev_ok"], ev_keep)
            Z_tr[m], Z_ev[m], _ = PD.pca_project(Xtr, Xev, d_out=256)

        # Build Sec. 4.1 base-teacher consensus C0b_sec41 via exact 10-iter train-only GPA
        c_tr, c_ev, _, _, _ = PD.generalized_procrustes_consensus([Z_tr[m] for m in c0b_teachers], [Z_ev[m] for m in c0b_teachers], n_iters=10)
        Z_tr["C0b_sec41"] = c_tr
        Z_ev["C0b_sec41"] = c_ev

        for pkey, src, tgt in pairs_spec:
            Xtr, Xev = Z_tr[src], Z_ev[src]
            Ytr, Yev = Z_tr[tgt], Z_ev[tgt]

            # 1) Plain Procrustes (exact Item 116 2-fold CV)
            p_s12, p_t2 = I116._procrustes_dir_errors(Xev, Yev, folds, gids, ng)
            p_s21, p_t1 = I116._procrustes_dir_errors(Yev, Xev, folds, gids, ng)
            plain_sym = 0.5 * ((1.0 - p_s12.sum() / max(1e-12, p_t2.sum())) + (1.0 - p_s21.sum() / max(1e-12, p_t1.sum())))
            plain_dir = 1.0 - p_s12.sum() / max(1e-12, p_t2.sum())

            # 2) Ridge reference (exact Item 116 2-fold CV)
            r_s12, r_t2 = I116._ridge_dir_errors(Xev, Yev, folds, gids, ng)
            r_s21, r_t1 = I116._ridge_dir_errors(Yev, Xev, folds, gids, ng)
            ridge_rec = _boot_sym_and_dir_diff(r_s12, r_t2, r_s21, r_t1, p_s12, p_t2, p_s21, p_t1, _det_seed(f"158|{pkey}|{dep}|ridge"))

            # 3) Whitened Procrustes alpha in {0.25, 0.5, 1.0}, gamma=0.02 (whitening fitted on TRAIN ONLY!)
            whit = {}
            for a in ALPHAS:
                w_s12, w_t2 = _whitened_dir_errors_2fold(Xtr, Ytr, Xev, Yev, a, folds, gids, ng)
                w_s21, w_t1 = _whitened_dir_errors_2fold(Ytr, Xtr, Yev, Xev, a, folds, gids, ng)
                whit[f"alpha_{a}"] = _boot_sym_and_dir_diff(w_s12, w_t2, w_s21, w_t1, p_s12, p_t2, p_s21, p_t1, _det_seed(f"158|{pkey}|{dep}|w{a}"))

            # 4) Sensitivity: pure train-only fit (both whitening & map on Z_tr, zero eval fitting)
            pt_p12, pt_t2 = _pure_train_fitted_errors(Xtr, Ytr, Xev, Yev, "plain", 0.0, gids, ng)
            pt_p21, pt_t1 = _pure_train_fitted_errors(Ytr, Xtr, Yev, Xev, "plain", 0.0, gids, ng)
            pt_r12, _ = _pure_train_fitted_errors(Xtr, Ytr, Xev, Yev, "ridge", 0.0, gids, ng)
            pt_r21, _ = _pure_train_fitted_errors(Ytr, Xtr, Yev, Xev, "ridge", 0.0, gids, ng)
            pt_sens = {
                "plain_procrustes_sym": round(0.5 * ((1.0 - pt_p12.sum() / pt_t2.sum()) + (1.0 - pt_p21.sum() / pt_t1.sum())), 5),
                "plain_procrustes_dir": round(1.0 - pt_p12.sum() / pt_t2.sum(), 5),
                "ridge_sym": round(0.5 * ((1.0 - pt_r12.sum() / pt_t2.sum()) + (1.0 - pt_r21.sum() / pt_t1.sum())), 5),
                "ridge_dir": round(1.0 - pt_r12.sum() / pt_t2.sum(), 5),
                "whitened": {},
            }
            for a in ALPHAS:
                tw12, _ = _pure_train_fitted_errors(Xtr, Ytr, Xev, Yev, "whitened", a, gids, ng)
                tw21, _ = _pure_train_fitted_errors(Ytr, Xtr, Yev, Xev, "whitened", a, gids, ng)
                pt_sens["whitened"][f"alpha_{a}"] = _boot_sym_and_dir_diff(tw12, pt_t2, tw21, pt_t1, pt_p12, pt_t2, pt_p21, pt_t1, _det_seed(f"158|pt|{pkey}|{dep}|w{a}"))

            by_pair[pkey][dk] = {
                "plain_procrustes": {"sym_r2": round(float(plain_sym), 5), "dir_src_to_tgt_r2": round(float(plain_dir), 5)},
                "whitened_procrustes": whit,
                "ridge_reference": ridge_rec,
                "pure_train_fit_sensitivity": pt_sens,
            }
            w05 = whit["alpha_0.5"]
            print(
                f"[ITEM158] {pkey:42s} {dk} | plain={plain_sym:.4f} (dir={plain_dir:.4f}) | "
                f"w0.25={whit['alpha_0.25']['sym_r2']:.4f} w0.5={w05['sym_r2']:.4f} (d={w05['sym_minus_plain']['diff']:+.4f} {w05['sym_minus_plain']['ci95']}) "
                f"w1.0={whit['alpha_1.0']['sym_r2']:.4f} | ridge={ridge_rec['sym_r2']:.4f}",
                flush=True,
            )

    # Evaluate pre-stated B.4 guess on pair_a at d50
    pa50 = by_pair["pair_a__gemma4_31b_base_to_qwen3_06b_base"]["d50"]
    guess_b4 = {
        "pair": "gemma4_31b_base -> qwen3_06b_base",
        "depth": "d50",
        "plain_procrustes_sym": pa50["plain_procrustes"]["sym_r2"],
        "ridge_reference_sym": pa50["ridge_reference"]["sym_r2"],
        "by_alpha": {
            f"alpha_{a}": {
                "sym_r2": pa50["whitened_procrustes"][f"alpha_{a}"]["sym_r2"],
                "diff_vs_plain": pa50["whitened_procrustes"][f"alpha_{a}"]["sym_minus_plain"],
                "exceeds_plain_ci_gt_0": pa50["whitened_procrustes"][f"alpha_{a}"]["sym_minus_plain"]["sig_gt_0"],
                "fraction_of_ridge_gap_closed": round(
                    float(pa50["whitened_procrustes"][f"alpha_{a}"]["sym_minus_plain"]["diff"])
                    / max(1e-6, float(pa50["ridge_reference"]["sym_r2"] - pa50["plain_procrustes"]["sym_r2"])),
                    4,
                ),
            }
            for a in ALPHAS
        },
    }

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Item 158 — Whitened Procrustes Fit Check (clause_end pts, depths 30/50/70/85, Sec. 4.1 Item 116 passages)",
        "whitening_protocol": "Covariance & shrinkage (gamma=0.02) fitted strictly on train passages; predictions evaluated in original top-256 target space.",
        "c0b_sec41_teachers": c0b_teachers,
        "n_train_passages": int(tr_keep.sum()),
        "n_eval_passages": int(ev_keep.sum()),
        "n_eval_groups": int(ng),
        "pre_stated_guess_B4": guess_b4,
        "by_pair": by_pair,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM158 DONE] saved -> {args.out_json} in {rep['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
