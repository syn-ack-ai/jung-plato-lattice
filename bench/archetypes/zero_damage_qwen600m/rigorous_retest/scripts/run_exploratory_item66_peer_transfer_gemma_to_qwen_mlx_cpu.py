r"""Exploratory Item 66 — Peer Transfer `gemma4_31b -> qwen38_27b` (Stages a–c: CPU Headroom, Saved-State Readability & Shared-Code Check, and Causal Final-Position Ridge Patch Test on `qwen38_27b` MLX).

STATUS: EXPLORATORY_UNREGISTERED (Referee Note Item 66a–66e; Stages a–c are CPU / forward-pass only, ZERO training, ZERO ARN text stored; Stage d is HARD STOP review agenda ONLY unless the author instructs otherwise).

Protocol (Referee Note Item 66a–66e):
  - Stage 66a (CPU, `--phase cpu-ab`, after census commits):
      On `far_vs_near` and `far_vs_far`, exact 2x2 counts of `gemma4_31b` right/wrong against `qwen38_27b`
      right/wrong (order-averaged Condition 1 raw), `all` and `clean`. Counts only.
  - Stage 66b (CPU, `--phase cpu-ab`, saved Item 44a states):
      (1) Exact Item 44 5-fold grouped CV rung-1 probe (`PCA-64 + L2 logreg C=1.0`, same controls:
          blanked-query, shuffled labels, TF-IDF surface probe) on `gemma4_31b` and `qwen38_27b` at
          `30 / 50 / 70 / 85%`.
      (2) Shared-code check with `qwen38_27b` in the student's place: fit the unsupervised map
          `qwen38_27b -> gemma4_31b` (Item 44e PCA-64 + orthogonal Procrustes; plus full-width Ridge
          sensitivity check) strictly on `near_vs_near` and `far_vs_far` states ONLY (both orders),
          fit `gemma4_31b`'s L2 logistic probe strictly on `near_vs_near + far_vs_far`, and apply
          Gemma's probe to mapped `qwen38_27b` states on held-out `far_vs_near` (`all` and `clean`).
  - Stage 66c (Mac MLX forward passes on `qwen38_27b` ONLY, `--phase patch-mlx`; `gemma4_31b` states
      are already saved from Item 44a; runs AFTER Spec 8b so it does not delay the paper gate):
      - Fit Ridge map `M_d: gemma4_31b (5376-d) -> qwen38_27b (5120-d)` at matched depth `d in {30, 50, 70}%`
        (gemma layers 18/30/41 -> qwen layers 19/32/44) strictly on Condition 1 raw states from
        `near_vs_near` and `far_vs_far` (both orders; 5-fold item-grouped CV for Ridge alpha).
        Test partitions `far_vs_near` and `near_vs_far` are NEVER used in the fit.
      - Patched run: `qwen38_27b` on each test prompt (`far_vs_near`, `near_vs_far`, both orders) with
        its final-position state at depth `d` replaced by `M_d(gemma state for the same prompt and order)`.
        Scored order-averaged (`logp("A") - logp("B")`).
      - Sham run: identical replacement using `gemma`'s state from a DIFFERENT item of the EXACT SAME
        partition and order (deterministic cyclic shift `(idx + 1) % n_part`, zero self-matches).
      - Floor & ceiling: `qwen38_27b` unpatched (parity-verified against saved Item 44a logits, plus
        8-prompt self-patch guard) and `gemma4_31b`'s own accuracy.
      - Pre-stated pass rule (66c): on `far_vs_near (all)`, `patched - unpatched >= +5 pp` (+0.05) with
        the paired Bonferroni CI (alpha = 0.05 / 2 over 30% & 50% -> 97.5% CI `[1.25%, 98.75%]`)
        excluding 0, AND `patched - sham > 0` with the paired Bonferroni CI excluding 0, at 30% OR 50%.
        70% is reported explicitly as NOT read as evidence (late state may already hold the answer).
      - Damage check: `near_vs_far` reported in full (`patched`, `sham`, `unpatched`, paired CIs).
      - Pre-stated failure wording (66e): if (c) fails both pre-stated conditions at both 30% and 50%,
        record verbatim: "no linear route for the analogy answer from gemma4_31b to qwen38_27b at the
        answer position" and put Stage (d) to the HARD STOP review with that noted beside it.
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

for p in (str(SCRIPT_DIR), str(SYS_ROOT / "exp258_code_lattice"), str(SYS_ROOT / "exp264_world_myth_jung")):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_exploratory_arn_three_rungs_cuda_cpu as r44  # noqa: E402
import run_exploratory_test_r1_rep_arn_cuda_mlx as r1  # noqa: E402

DEPTHS_4 = ("d30", "d50", "d70", "d85")
PATCH_DEPTHS = ("d30", "d50", "d70")
EVIDENCE_DEPTHS = ("d30", "d50")
FIT_PARTITIONS = ("near_vs_near", "far_vs_far")
TEST_PARTITIONS = ("far_vs_near", "near_vs_far")
RIDGE_ALPHA_GRID = (1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0, 1000000.0)
FAIL_66E_VERBATIM = "no linear route for the analogy answer from gemma4_31b to qwen38_27b at the answer position"


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _boot_mean_ci(vals: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    v = np.asarray(vals, dtype=np.float64)
    n = len(v)
    if n == 0:
        return {"n": 0, "mean": None, "ci95": [None, None], "ci975_bonf": [None, None]}
    obs = float(v.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    b = v[idx].mean(axis=1)
    lo95, hi95 = np.percentile(b, [2.5, 97.5])
    lo975, hi975 = np.percentile(b, [1.25, 98.75])
    return {
        "n": int(n),
        "mean": round(obs, 5),
        "ci95": [round(float(lo95), 5), round(float(hi95), 5)],
        "ci975_bonf": [round(float(lo975), 5), round(float(hi975), 5)],
    }


def _boot_paired_diff_ci(a: np.ndarray, b: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(d)
    if n == 0:
        return {
            "n": 0, "diff": None, "ci95": [None, None], "ci975_bonf": [None, None],
            "excludes_zero_95": False, "excludes_zero_975_bonf": False,
        }
    obs = float(d.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = d[idx].mean(axis=1)
    lo95, hi95 = np.percentile(boots, [2.5, 97.5])
    lo975, hi975 = np.percentile(boots, [1.25, 98.75])
    return {
        "n": int(n),
        "diff": round(obs, 5),
        "ci95": [round(float(lo95), 5), round(float(hi95), 5)],
        "ci975_bonf": [round(float(lo975), 5), round(float(hi975), 5)],
        "excludes_zero_95": bool(lo95 > 0.0 or hi95 < 0.0),
        "excludes_zero_975_bonf": bool(lo975 > 0.0 or hi975 < 0.0),
        "sig_gt_0_95": bool(lo95 > 0.0),
        "sig_gt_0_975_bonf": bool(lo975 > 0.0),
    }


def _order_avg_margin(diff_ab_orders: np.ndarray) -> np.ndarray:
    """diff_ab_orders[:, 0] = logp(A)-logp(B) for AB (analogy=A); [:, 1] for BA (analogy=B)."""
    m1 = diff_ab_orders[:, 0].astype(np.float64)
    m2 = -diff_ab_orders[:, 1].astype(np.float64)
    return 0.5 * (m1 + m2)


def _fit_ridge_svd_cv(
    X_tr_n2d: np.ndarray,
    Y_tr_n2d: np.ndarray,
    item_folds: np.ndarray,
    alpha_grid: tuple = RIDGE_ALPHA_GRID,
) -> dict:
    """Exact SVD-based Ridge regression with 5-fold item-grouped CV on (N_fit, 2, D) states.
    Never leaks between orders of the same item (folds split by item)."""
    N, two, Dx = X_tr_n2d.shape
    Ny, two_y, Dy = Y_tr_n2d.shape
    assert N == Ny and two == 2 and two_y == 2
    n_folds = int(item_folds.max()) + 1

    # Precompute fold SVDs once for exact fast alpha grid search
    fold_cache = []
    for f in range(n_folds):
        te_m = (item_folds == f)
        tr_m = ~te_m
        Xtr = X_tr_n2d[tr_m].reshape(-1, Dx).astype(np.float64)
        Ytr = Y_tr_n2d[tr_m].reshape(-1, Dy).astype(np.float64)
        Xva = X_tr_n2d[te_m].reshape(-1, Dx).astype(np.float64)
        mx = Xtr.mean(axis=0, keepdims=True)
        my = Ytr.mean(axis=0, keepdims=True)
        Xc = Xtr - mx
        Yc = Ytr - my
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        UtY = U.T @ Yc
        Xv_V = (Xva - mx) @ Vt.T
        fold_cache.append((te_m, S, UtY, Xv_V, my))

    Y_all = Y_tr_n2d.reshape(-1, Dy).astype(np.float64)
    Yc_all = Y_all - Y_all.mean(axis=0, keepdims=True)
    sst_all = max(1e-12, float(np.sum(Yc_all ** 2)))

    cv_r2_by_alpha = {}
    best_a, best_r2 = alpha_grid[0], -1e9
    for a in alpha_grid:
        oof = np.empty((N, 2, Dy), dtype=np.float64)
        for te_m, S, UtY, Xv_V, my in fold_cache:
            shrink = S / (S * S + float(a))
            pred = (Xv_V * shrink[None, :]) @ UtY + my
            oof[te_m] = pred.reshape(-1, 2, Dy)
        sse = float(np.sum((Y_all - oof.reshape(-1, Dy)) ** 2))
        r2 = 1.0 - sse / sst_all
        cv_r2_by_alpha[str(a)] = round(float(r2), 5)
        if r2 > best_r2:
            best_r2, best_a = r2, a

    # Refit on ALL fit items with best_a
    X_full = X_tr_n2d.reshape(-1, Dx).astype(np.float64)
    mx = X_full.mean(axis=0, keepdims=True)
    my = Y_all.mean(axis=0, keepdims=True)
    Xc = X_full - mx
    Yc = Y_all - my
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    shrink = S / (S * S + float(best_a))
    # W = V @ diag(shrink) @ U^T @ Yc  (Dx, Dy)
    W = (Vt.T * shrink[None, :]) @ (U.T @ Yc)
    return {
        "best_alpha": float(best_a),
        "cv_r2_frob": round(float(best_r2), 5),
        "cv_r2_by_alpha": cv_r2_by_alpha,
        "mx": mx,
        "my": my,
        "W": W,
    }


def _apply_ridge(X_n2d: np.ndarray, fit: dict) -> np.ndarray:
    N, two, Dx = X_n2d.shape
    Xf = X_n2d.reshape(-1, Dx).astype(np.float64)
    P = (Xf - fit["mx"]) @ fit["W"] + fit["my"]
    return P.reshape(N, two, -1)


def _eval_map_quality(Y_pred_n2d: np.ndarray, Y_true_n2d: np.ndarray) -> dict:
    P = Y_pred_n2d.reshape(-1, Y_pred_n2d.shape[-1]).astype(np.float64)
    Y = Y_true_n2d.reshape(-1, Y_true_n2d.shape[-1]).astype(np.float64)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    r2 = 1.0 - float(np.sum((Y - P) ** 2)) / max(1e-12, float(np.sum(Yc ** 2)))
    pn = P / np.maximum(1e-12, np.linalg.norm(P, axis=1, keepdims=True))
    yn = Y / np.maximum(1e-12, np.linalg.norm(Y, axis=1, keepdims=True))
    cos_m = float(np.mean(np.sum(pn * yn, axis=1)))
    return {
        "r2_frob": round(float(r2), 5),
        "mean_cosine": round(float(cos_m), 5),
        "pred_norm_mean": round(float(np.mean(np.linalg.norm(P, axis=1))), 3),
        "true_norm_mean": round(float(np.mean(np.linalg.norm(Y, axis=1))), 3),
    }


def _load_saved_gemma_qwen(rung1_states_dir: Path, arn_csv: Path):
    triples, arn_meta = r1.load_arn_csv(arn_csv)
    g_p = rung1_states_dir / "arn_census_rung1_states_gemma4_31b.npz"
    q_p = rung1_states_dir / "arn_census_rung1_states_qwen38_27b.npz"
    assert g_p.exists(), f"Missing saved Item 44a states: {g_p}"
    assert q_p.exists(), f"Missing saved Item 44a states: {q_p}"
    zg = np.load(g_p, allow_pickle=True)
    zq = np.load(q_p, allow_pickle=True)
    ids = [str(x) for x in zg["ids"]]
    assert ids == [str(x) for x in zq["ids"]], "ID mismatch between gemma4_31b and qwen38_27b npz"
    assert ids == [str(t["id"]) for t in triples], "ID mismatch between npz and ARN CSV"
    cats = np.array([str(x) for x in zg["categories"]], dtype=object)
    is_clean = zg["is_clean"].astype(bool)
    assert np.array_equal(cats, np.array([str(x) for x in zq["categories"]], dtype=object))
    assert np.array_equal(is_clean, zq["is_clean"].astype(bool))
    meta_g = json.loads(str(zg["meta_json"].item() if zg["meta_json"].ndim == 0 else zg["meta_json"]))
    meta_q = json.loads(str(zq["meta_json"].item() if zq["meta_json"].ndim == 0 else zq["meta_json"]))
    return triples, arn_meta, zg, zq, ids, cats, is_clean, meta_g, meta_q


def _phase_cpu_ab(args):
    """Stages 66a (Headroom 2x2 counts) & 66b (Readability + Shared-Code Check qwen -> gemma)."""
    t0 = time.time()
    triples, arn_meta, zg, zq, ids, cats, is_clean, meta_g, meta_q = _load_saved_gemma_qwen(
        args.rung1_states_dir, args.arn_csv
    )

    # ---------- Stage 66a: Headroom 2x2 counts ----------
    gm = _order_avg_margin(zg["cond1__diff_ab_orders"])
    qm = _order_avg_margin(zq["cond1__diff_ab_orders"])
    gh = (gm > 0.0).astype(np.int32)
    qh = (qm > 0.0).astype(np.int32)

    stage_66a = {}
    for part in ("far_vs_near", "far_vs_far", "near_vs_far", "near_vs_near"):
        p_out = {}
        for sub_name, smask in (("all", cats == part), ("clean", (cats == part) & is_clean)):
            g_s = gh[smask]
            q_s = qh[smask]
            n = int(len(g_s))
            gr_qr = int(np.sum((g_s == 1) & (q_s == 1)))
            gr_qw = int(np.sum((g_s == 1) & (q_s == 0)))
            gw_qr = int(np.sum((g_s == 0) & (q_s == 1)))
            gw_qw = int(np.sum((g_s == 0) & (q_s == 0)))
            assert gr_qr + gr_qw + gw_qr + gw_qw == n
            p_out[sub_name] = {
                "n": n,
                "table_2x2_counts": {
                    "gemma_right_qwen_right": gr_qr,
                    "gemma_right_qwen_wrong": gr_qw,
                    "gemma_wrong_qwen_right": gw_qr,
                    "gemma_wrong_qwen_wrong": gw_qw,
                },
                "headroom_gemma_right_qwen_wrong_share": round(float(gr_qw) / max(1, n), 5),
                "gemma_acc": _boot_mean_ci(g_s, _det_seed(f"66a|{part}|{sub_name}|g")),
                "qwen_acc": _boot_mean_ci(q_s, _det_seed(f"66a|{part}|{sub_name}|q")),
                "gemma_minus_qwen": _boot_paired_diff_ci(g_s, q_s, _det_seed(f"66a|{part}|{sub_name}|diff")),
            }
        stage_66a[part] = p_out
        a_r = p_out["all"]["table_2x2_counts"]
        print(
            f"[66a:{part:12s} all n={p_out['all']['n']}] GR/QR={a_r['gemma_right_qwen_right']} "
            f"GR/QW={a_r['gemma_right_qwen_wrong']} GW/QR={a_r['gemma_wrong_qwen_right']} "
            f"GW/QW={a_r['gemma_wrong_qwen_wrong']} | gemma={p_out['all']['gemma_acc']['mean']:.4f} "
            f"qwen={p_out['all']['qwen_acc']['mean']:.4f}",
            flush=True,
        )

    # ---------- Stage 66b Part 1: Exact Item 44 Rung-1 probe on gemma4_31b & qwen38_27b ----------
    rung1_by_part = {}
    for part in ("far_vs_near", "near_vs_far", "far_vs_far", "near_vs_near"):
        p_out = {}
        for sub_name, smask in (("all", cats == part), ("clean", (cats == part) & is_clean)):
            idxs = np.nonzero(smask)[0]
            sub_items = [triples[i] for i in idxs]
            n_sub = len(idxs)
            rng_f = np.random.default_rng(_det_seed(f"item44_folds|{part}|{sub_name}"))
            folds = np.arange(n_sub, dtype=np.int32) % r44.N_FOLDS
            rng_f.shuffle(folds)

            tfidf_ctrl = r44._run_5fold_tfidf_surface_probe(sub_items, folds, f"66b|{part}|{sub_name}|tfidf")
            by_model = {}
            for mname, zf in (("gemma4_31b", zg), ("qwen38_27b", zq)):
                by_dep = {}
                for dk in DEPTHS_4:
                    X_raw = zf[f"cond1__{dk}"][idxs].astype(np.float64)
                    X_blk = zf[f"cond1_blanked_query__{dk}"][idxs].astype(np.float64)
                    s_raw, _, _ = r44._run_5fold_state_probe(X_raw, folds, f"66b|{mname}|{part}|{sub_name}|{dk}|raw")
                    s_blk, _, _ = r44._run_5fold_state_probe(X_blk, folds, f"66b|{mname}|{part}|{sub_name}|{dk}|blk")
                    s_shf, _, _ = r44._run_5fold_state_probe(
                        X_raw, folds, f"66b|{mname}|{part}|{sub_name}|{dk}|shuf", shuffle_labels=True
                    )
                    by_dep[dk] = {
                        "cond1_raw_probe": s_raw,
                        "cond1_blanked_query_probe": s_blk,
                        "shuffled_labels_probe": s_shf,
                    }
                by_model[mname] = by_dep
            p_out[sub_name] = {
                "n_items": int(n_sub),
                "tfidf_surface_control": tfidf_ctrl,
                "by_model": by_model,
            }
        rung1_by_part[part] = p_out
        g50 = p_out["all"]["by_model"]["gemma4_31b"]["d50"]["cond1_raw_probe"]["order_avg_accuracy"]["mean"]
        q50 = p_out["all"]["by_model"]["qwen38_27b"]["d50"]["cond1_raw_probe"]["order_avg_accuracy"]["mean"]
        print(f"[66b-rung1:{part:12s} all d50] gemma_probe_oacc={g50:.4f} | qwen_probe_oacc={q50:.4f}", flush=True)

    # ---------- Stage 66b Part 2: Shared-Code Check (fit qwen -> gemma & gemma probe strictly on near_vs_near + far_vs_far, test on far_vs_near) ----------
    fit_mask = np.isin(cats, list(FIT_PARTITIONS))
    fit_idxs = np.nonzero(fit_mask)[0]
    n_fit = len(fit_idxs)
    rng_sc = np.random.default_rng(_det_seed("66b_shared_code_fit_folds"))
    fit_folds = np.arange(n_fit, dtype=np.int32) % 5
    rng_sc.shuffle(fit_folds)

    fvn_all_idxs = np.nonzero(cats == "far_vs_near")[0]
    fvn_cln_idxs = np.nonzero((cats == "far_vs_near") & is_clean)[0]
    y_fit = np.stack([np.ones(n_fit, dtype=np.float64), np.zeros(n_fit, dtype=np.float64)], axis=1).reshape(-1)
    # Shuffled-label control for Gemma probe (item-paired flips on fit partitions)
    rng_sh = np.random.default_rng(_det_seed("66b_shared_code_shuf_lbl"))
    flips = rng_sh.integers(0, 2, size=n_fit)
    y_fit_shuf = np.stack([flips, 1 - flips], axis=1).astype(np.float64).reshape(-1)

    def _score_probe_preds(scores_n2: np.ndarray, seed_tag: str) -> dict:
        h_ab = (scores_n2[:, 0] > 0.0).astype(np.float64)
        h_ba = (scores_n2[:, 1] <= 0.0).astype(np.float64)
        item_acc = 0.5 * (h_ab + h_ba)
        o_hit = ((scores_n2[:, 0] - scores_n2[:, 1]) > 0.0).astype(np.float64)
        return {
            "accuracy": _boot_mean_ci(item_acc, _det_seed(f"{seed_tag}|acc")),
            "order_avg_accuracy": _boot_mean_ci(o_hit, _det_seed(f"{seed_tag}|oacc")),
            "order_AB_acc": round(float(h_ab.mean()), 5),
            "order_BA_acc": round(float(h_ba.mean()), 5),
        }

    shared_code_66b = {}
    for dk in DEPTHS_4:
        Xq_fit = zq[f"cond1__{dk}"][fit_idxs].astype(np.float64)
        Xg_fit = zg[f"cond1__{dk}"][fit_idxs].astype(np.float64)
        Xq_fit_blk = zq[f"cond1_blanked_query__{dk}"][fit_idxs].astype(np.float64)
        Xg_fit_blk = zg[f"cond1_blanked_query__{dk}"][fit_idxs].astype(np.float64)

        # (A) Primary Item 44e method: PCA-64 + unsupervised orthogonal Procrustes (qwen -> gemma)
        Xq_f2 = Xq_fit.reshape(-1, Xq_fit.shape[-1])
        Xg_f2 = Xg_fit.reshape(-1, Xg_fit.shape[-1])
        k_eff = min(r44.PCA_DIMS, Xq_f2.shape[0] - 1, Xq_f2.shape[1], Xg_f2.shape[1])
        mu_q, Vq, rms_q, Zq_tr = r44._fit_pca_basis_train_only(Xq_f2, n_components=k_eff)
        mu_g, Vg, rms_g, Zg_tr = r44._fit_pca_basis_train_only(Xg_f2, n_components=k_eff)
        kc = min(Zq_tr.shape[1], Zg_tr.shape[1])
        Zq_tr, Vq = Zq_tr[:, :kc], Vq[:, :kc]
        Zg_tr, Vg = Zg_tr[:, :kc], Vg[:, :kc]
        R_qg = r44._fit_orthogonal_procrustes(Zq_tr, Zg_tr)
        wg, bg = r44._fit_l2_logreg(Zg_tr, y_fit, C=r44.LOGREG_C)
        wg_sh, bg_sh = r44._fit_l2_logreg(Zg_tr, y_fit_shuf, C=r44.LOGREG_C)

        # Blanked-query control (same pipeline on blanked-query states)
        mu_qb, Vqb, rms_qb, Zq_trb = r44._fit_pca_basis_train_only(Xq_fit_blk.reshape(-1, Xq_fit.shape[-1]), n_components=kc)
        mu_gb, Vgb, rms_gb, Zg_trb = r44._fit_pca_basis_train_only(Xg_fit_blk.reshape(-1, Xg_fit.shape[-1]), n_components=kc)
        R_qgb = r44._fit_orthogonal_procrustes(Zq_trb, Zg_trb)
        wgb, bgb = r44._fit_l2_logreg(Zg_trb, y_fit, C=r44.LOGREG_C)

        # (B) Secondary sensitivity: full-width Ridge qwen -> gemma mapped into Gemma's PCA-64 probe space
        ridge_qg = _fit_ridge_svd_cv(Xq_fit, Xg_fit, fit_folds)

        dep_res = {
            "fit_partitions": list(FIT_PARTITIONS),
            "n_fit_items": int(n_fit),
            "pca_k": int(kc),
            "ridge_qwen_to_gemma_cv_r2": ridge_qg["cv_r2_frob"],
            "ridge_qwen_to_gemma_alpha": ridge_qg["best_alpha"],
            "eval_far_vs_near": {},
        }
        for sub_name, ev_idxs in (("all", fvn_all_idxs), ("clean", fvn_cln_idxs)):
            Xq_ev = zq[f"cond1__{dk}"][ev_idxs].astype(np.float64)
            Xg_ev = zg[f"cond1__{dk}"][ev_idxs].astype(np.float64)
            Xq_ev_blk = zq[f"cond1_blanked_query__{dk}"][ev_idxs].astype(np.float64)

            Zq_ev = r44._transform_pca(Xq_ev.reshape(-1, Xq_ev.shape[-1]), mu_q, Vq, rms_q)
            Zg_ev = r44._transform_pca(Xg_ev.reshape(-1, Xg_ev.shape[-1]), mu_g, Vg, rms_g)
            Z_mapped = Zq_ev @ R_qg.T
            ss_res = float(np.sum((Zg_ev - Z_mapped) ** 2))
            ss_tot = float(np.sum((Zg_ev - Zg_ev.mean(axis=0, keepdims=True)) ** 2))
            proc_r2 = 1.0 - ss_res / max(1e-12, ss_tot)

            sc_mapped = r44._predict_l2_logreg_scores(Z_mapped, wg, bg).reshape(-1, 2)
            sc_gemma_own = r44._predict_l2_logreg_scores(Zg_ev, wg, bg).reshape(-1, 2)
            sc_mapped_shuf = r44._predict_l2_logreg_scores(Z_mapped, wg_sh, bg_sh).reshape(-1, 2)

            Zq_evb = r44._transform_pca(Xq_ev_blk.reshape(-1, Xq_ev_blk.shape[-1]), mu_qb, Vqb, rms_qb)
            sc_mapped_blk = r44._predict_l2_logreg_scores(Zq_evb @ R_qgb.T, wgb, bgb).reshape(-1, 2)

            # Secondary full-width Ridge -> Gemma PCA-64 -> Gemma probe
            Xg_pred_ridge = _apply_ridge(Xq_ev, ridge_qg)
            Z_ridge_in_g = r44._transform_pca(Xg_pred_ridge.reshape(-1, Xg_pred_ridge.shape[-1]), mu_g, Vg, rms_g)
            sc_ridge_mapped = r44._predict_l2_logreg_scores(Z_ridge_in_g, wg, bg).reshape(-1, 2)

            dep_res["eval_far_vs_near"][sub_name] = {
                "n_items": int(len(ev_idxs)),
                "procrustes_map_test_r2_frob": round(float(proc_r2), 5),
                "mapped_qwen_via_procrustes_primary": _score_probe_preds(sc_mapped, f"66b_sc|{dk}|{sub_name}|proc"),
                "gemma_own_probe_transfer_ceiling": _score_probe_preds(sc_gemma_own, f"66b_sc|{dk}|{sub_name}|gemma"),
                "mapped_qwen_blanked_query_control": _score_probe_preds(sc_mapped_blk, f"66b_sc|{dk}|{sub_name}|blk"),
                "mapped_qwen_shuffled_labels_control": _score_probe_preds(sc_mapped_shuf, f"66b_sc|{dk}|{sub_name}|shuf"),
                "ridge_map_quality_fullwidth": _eval_map_quality(Xg_pred_ridge, Xg_ev),
                "mapped_qwen_via_fullwidth_ridge_secondary": _score_probe_preds(sc_ridge_mapped, f"66b_sc|{dk}|{sub_name}|ridge"),
            }
        shared_code_66b[dk] = dep_res
        ev_a = dep_res["eval_far_vs_near"]["all"]
        print(
            f"[66b-shared-code:{dk}] map_R2(proc/ridge)={ev_a['procrustes_map_test_r2_frob']:.4f}/"
            f"{ev_a['ridge_map_quality_fullwidth']['r2_frob']:.4f} | "
            f"mapped_qwen_oacc={ev_a['mapped_qwen_via_procrustes_primary']['order_avg_accuracy']['mean']:.4f} "
            f"(ridge={ev_a['mapped_qwen_via_fullwidth_ridge_secondary']['order_avg_accuracy']['mean']:.4f}) | "
            f"gemma_ceiling={ev_a['gemma_own_probe_transfer_ceiling']['order_avg_accuracy']['mean']:.4f}",
            flush=True,
        )

    report = {
        "status": "COMPLETE",
        "phase": "cpu-ab",
        "exploratory_only": True,
        "item": "Item 66a-66b (Peer transfer gemma4_31b -> qwen38_27b: headroom 2x2 counts + rung-1 readability & shared-code check)",
        "gemma_depth_map": meta_g["depth_layer_or_visit_map"],
        "qwen_depth_map": meta_q["depth_layer_or_visit_map"],
        "zero_arn_text_stored": True,
        "stage_66a_headroom": stage_66a,
        "stage_66b_rung1_readability": rung1_by_part,
        "stage_66b_shared_code_qwen_to_gemma_on_far_vs_near": shared_code_66b,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    args.out_ab_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_ab_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM66:CPU-AB DONE] Saved {args.out_ab_json} in {report['elapsed_sec']}s", flush=True)


def _phase_patch_mlx(args):
    """Stage 66c: Causal final-position Ridge patch test gemma4_31b -> qwen38_27b on Mac MLX."""
    import mlx.core as mx
    from mlx_lm import load as mlx_load

    import extract_and_align_code_lattice as cl  # noqa: E402
    import extract_world_myth_5fam_mlx as e264  # noqa: E402
    import run_exploratory_arn_skill_census_mlx as cns  # noqa: E402

    t0 = time.time()
    triples, arn_meta, zg, zq, ids, cats, is_clean, meta_g, meta_q = _load_saved_gemma_qwen(
        args.rung1_states_dir, args.arn_csv
    )

    fit_idxs = np.nonzero(np.isin(cats, list(FIT_PARTITIONS)))[0]
    test_idxs = np.nonzero(np.isin(cats, list(TEST_PARTITIONS)))[0]
    n_fit = len(fit_idxs)
    n_test = len(test_idxs)
    assert len(set(fit_idxs.tolist()) & set(test_idxs.tolist())) == 0, "Fit/test leakage!"

    rng_f = np.random.default_rng(_det_seed("66c_ridge_fit_folds"))
    fit_folds = np.arange(n_fit, dtype=np.int32) % 5
    rng_f.shuffle(fit_folds)

    # Fit M_d (gemma -> qwen) strictly on near_vs_near + far_vs_far (both orders) for d in {d30, d50, d70}
    maps = {}
    mapped_test_by_d = {}
    map_diagnostics = {}
    for dk in PATCH_DEPTHS:
        Xg_fit = zg[f"cond1__{dk}"][fit_idxs].astype(np.float64)
        Xq_fit = zq[f"cond1__{dk}"][fit_idxs].astype(np.float64)
        fit = _fit_ridge_svd_cv(Xg_fit, Xq_fit, fit_folds)
        maps[dk] = fit
        Xg_te = zg[f"cond1__{dk}"][test_idxs].astype(np.float64)
        Xq_te = zq[f"cond1__{dk}"][test_idxs].astype(np.float64)
        P_te = _apply_ridge(Xg_te, fit).astype(np.float32)  # (n_test, 2, 5120)
        mapped_test_by_d[dk] = P_te

        te_cats = cats[test_idxs]
        by_part_q = {}
        for tp in TEST_PARTITIONS:
            pm = (te_cats == tp)
            by_part_q[tp] = _eval_map_quality(P_te[pm], Xq_te[pm])
        map_diagnostics[dk] = {
            "gemma_layer": int(meta_g["depth_layer_or_visit_map"][dk]),
            "qwen_layer": int(meta_q["depth_layer_or_visit_map"][dk]),
            "fit_partitions": list(FIT_PARTITIONS),
            "n_fit_items": int(n_fit),
            "n_fit_vectors_both_orders": int(2 * n_fit),
            "ridge_best_alpha": fit["best_alpha"],
            "ridge_cv_r2_frob": fit["cv_r2_frob"],
            "ridge_cv_r2_by_alpha": fit["cv_r2_by_alpha"],
            "heldout_test_map_quality": by_part_q,
        }
        print(
            f"[66c:FIT {dk}] alpha={fit['best_alpha']} cv_R2={fit['cv_r2_frob']:.4f} | "
            f"test R2(fvn/nvf)={by_part_q['far_vs_near']['r2_frob']:.4f}/{by_part_q['near_vs_far']['r2_frob']:.4f} | "
            f"cos(fvn/nvf)={by_part_q['far_vs_near']['mean_cosine']:.4f}/{by_part_q['near_vs_far']['mean_cosine']:.4f}",
            flush=True,
        )

    # Build deterministic sham index map within each test partition (cyclic shift +1 -> zero self-matches, same partition & order)
    te_cats = cats[test_idxs]
    sham_pos = np.empty(n_test, dtype=np.int32)
    for tp in TEST_PARTITIONS:
        locs = np.nonzero(te_cats == tp)[0]
        assert len(locs) >= 2
        for k, loc in enumerate(locs):
            sham_pos[loc] = locs[(k + 1) % len(locs)]
    assert np.all(sham_pos != np.arange(n_test)), "Sham self-match detected!"
    assert np.all(te_cats[sham_pos] == te_cats), "Sham crossed partition boundary!"

    # Load qwen38_27b MLX once and verify exact prompt encoding + layer hook parity
    mpath = e264.MODEL_SPECS["qwen38_27b"]
    print(f"\n[66c:MLX] Loading qwen38_27b ({mpath})...", flush=True)
    model, tok = mlx_load(mpath)
    hf_tok = getattr(tok, "_tokenizer", tok)
    bos_id = getattr(hf_tok, "bos_token_id", None)
    tok_A = cns._single_token_id(hf_tok, "A")
    tok_B = cns._single_token_id(hf_tok, "B")

    def _encode_cond1(ptxt: str) -> list:
        enc = hf_tok(ptxt, add_special_tokens=True, truncation=False)["input_ids"]
        ids_e = list(enc)
        if bos_id is not None and (len(ids_e) == 0 or int(ids_e[0]) != int(bos_id)):
            ids_e = [int(bos_id)] + ids_e
        return ids_e

    # Pre-encode all test prompts (n_test, 2) once
    test_prompt_ids = []
    for g_idx in test_idxs.tolist():
        it = triples[g_idx]
        p_ab = cns.R2_PROMPT_TEMPLATE.format(anchor=it["query"], cand_a=it["analogy"], cand_b=it["distractor"])
        p_ba = cns.R2_PROMPT_TEMPLATE.format(anchor=it["query"], cand_a=it["distractor"], cand_b=it["analogy"])
        test_prompt_ids.append((_encode_cond1(p_ab), _encode_cond1(p_ba)))

    layers = cl._find_layers(model)
    n_layers = len(layers)
    layer_ids = {id(blk) for blk in layers}
    patch_cfg = {"target_visit": -1, "vec": None, "applied": 0}
    visit_ctr = [0]
    patched_classes = {}

    for blk in layers:
        cls = type(blk)
        if cls not in patched_classes:
            orig_fn = cls.__call__
            patched_classes[cls] = orig_fn

            def _make_hk(fn):
                def _hk(self, *a, **k):
                    is_mine = id(self) in layer_ids
                    vi = visit_ctr[0] if is_mine else -1
                    out = fn(self, *a, **k)
                    if is_mine:
                        visit_ctr[0] = vi + 1
                        if vi == patch_cfg["target_visit"] and patch_cfg["vec"] is not None:
                            h = out[0] if isinstance(out, tuple) else out
                            pv = patch_cfg["vec"].astype(h.dtype)
                            h_new = mx.concatenate([h[:, :-1, :], pv[None, None, :]], axis=1)
                            out = (h_new,) + out[1:] if isinstance(out, tuple) else h_new
                            patch_cfg["applied"] += 1
                    return out
                return _hk

            cls.__call__ = _make_hk(orig_fn)

    def _run_one(ids_seq: list, target_visit: int, vec_np=None) -> float:
        visit_ctr[0] = 0
        patch_cfg["target_visit"] = int(target_visit)
        patch_cfg["vec"] = mx.array(vec_np, dtype=mx.float32) if vec_np is not None else None
        patch_cfg["applied"] = 0
        logits = model(mx.array([ids_seq], dtype=mx.int32))[0, -1].astype(mx.float32)
        la, lb = logits[tok_A], logits[tok_B]
        mx.eval(la, lb)
        assert visit_ctr[0] == n_layers, f"Layer visit mismatch: {visit_ctr[0]} vs {n_layers}"
        if vec_np is not None:
            assert patch_cfg["applied"] == 1, f"Patch hook fired {patch_cfg['applied']} times (expected 1)"
        return float(la.item()) - float(lb.item())

    # Saved floor (qwen unpatched) and ceiling (gemma own) on test items
    q_saved_ab = zq["cond1__diff_ab_orders"][test_idxs].astype(np.float64)
    g_saved_ab = zg["cond1__diff_ab_orders"][test_idxs].astype(np.float64)
    q_unp_margin = _order_avg_margin(q_saved_ab)
    g_own_margin = _order_avg_margin(g_saved_ab)
    q_unp_hit = (q_unp_margin > 0.0).astype(np.float64)
    g_own_hit = (g_own_margin > 0.0).astype(np.float64)

    parity_guards = {}
    results_by_depth = {}
    try:
        # 8-item parity guard: unpatched exact match vs Part B saved + self-patch match at each depth
        n_guard = min(8, n_test)
        unp_diffs = []
        for ti in range(n_guard):
            for oi in (0, 1):
                d_live = _run_one(test_prompt_ids[ti][oi], target_visit=-1, vec_np=None)
                unp_diffs.append(abs(d_live - float(q_saved_ab[ti, oi])))
        parity_guards["unpatched_max_abs_diff_vs_partb"] = round(float(max(unp_diffs)), 6)
        assert parity_guards["unpatched_max_abs_diff_vs_partb"] < 1e-2, f"Unpatched parity drift: {parity_guards}"
        print(f"[66c:PARITY] unpatched max_abs_diff vs Part B = {parity_guards['unpatched_max_abs_diff_vs_partb']:.6f} (PASS)", flush=True)

        for dk in PATCH_DEPTHS:
            td = time.time()
            q_layer = int(meta_q["depth_layer_or_visit_map"][dk])
            # Self-patch guard on 8 items (replace with qwen's own saved FP16 state)
            q_self_states = zq[f"cond1__{dk}"][test_idxs[:n_guard]].astype(np.float32)
            sp_diffs = []
            for ti in range(n_guard):
                for oi in (0, 1):
                    d_sp = _run_one(test_prompt_ids[ti][oi], target_visit=q_layer, vec_np=q_self_states[ti, oi])
                    sp_diffs.append(abs(d_sp - float(q_saved_ab[ti, oi])))
            parity_guards[f"selfpatch_{dk}_max_abs_diff"] = round(float(max(sp_diffs)), 6)
            assert parity_guards[f"selfpatch_{dk}_max_abs_diff"] < 0.10, f"Self-patch hook mismatch at {dk}: {max(sp_diffs)}"
            print(f"[66c:GUARD {dk} L={q_layer}] self-patch max_abs_diff = {parity_guards[f'selfpatch_{dk}_max_abs_diff']:.6f} (PASS)", flush=True)

            P_te = mapped_test_by_d[dk]  # (n_test, 2, 5120)
            patched_ab = np.zeros((n_test, 2), dtype=np.float64)
            sham_ab = np.zeros((n_test, 2), dtype=np.float64)

            for ti in range(n_test):
                si = int(sham_pos[ti])
                for oi in (0, 1):
                    patched_ab[ti, oi] = _run_one(test_prompt_ids[ti][oi], target_visit=q_layer, vec_np=P_te[ti, oi])
                    sham_ab[ti, oi] = _run_one(test_prompt_ids[ti][oi], target_visit=q_layer, vec_np=P_te[si, oi])
                if (ti + 1) % 150 == 0 or (ti + 1) == n_test:
                    pm = _order_avg_margin(patched_ab[: ti + 1])
                    sm = _order_avg_margin(sham_ab[: ti + 1])
                    print(
                        f"  [66c:{dk}] {ti+1}/{n_test} | patched_acc={float(np.mean(pm>0)):.4f} "
                        f"sham_acc={float(np.mean(sm>0)):.4f} unpatched_acc={float(np.mean(q_unp_hit[:ti+1])):.4f} ({time.time()-td:.1f}s)",
                        flush=True,
                    )

            pat_margin = _order_avg_margin(patched_ab)
            shm_margin = _order_avg_margin(sham_ab)
            pat_hit = (pat_margin > 0.0).astype(np.float64)
            shm_hit = (shm_margin > 0.0).astype(np.float64)

            te_clean = is_clean[test_idxs]
            by_part = {}
            for tp in TEST_PARTITIONS:
                p_out = {}
                for sub_name, smask in (("all", te_cats == tp), ("clean", (te_cats == tp) & te_clean)):
                    ph = pat_hit[smask]
                    sh = shm_hit[smask]
                    uh = q_unp_hit[smask]
                    gh = g_own_hit[smask]
                    p_vs_u = _boot_paired_diff_ci(ph, uh, _det_seed(f"66c|{dk}|{tp}|{sub_name}|p_vs_u"))
                    p_vs_s = _boot_paired_diff_ci(ph, sh, _det_seed(f"66c|{dk}|{tp}|{sub_name}|p_vs_s"))
                    s_vs_u = _boot_paired_diff_ci(sh, uh, _det_seed(f"66c|{dk}|{tp}|{sub_name}|s_vs_u"))
                    p_out[sub_name] = {
                        "n": int(len(ph)),
                        "qwen_unpatched_floor": _boot_mean_ci(uh, _det_seed(f"66c|{dk}|{tp}|{sub_name}|unp")),
                        "gemma_own_ceiling": _boot_mean_ci(gh, _det_seed(f"66c|{dk}|{tp}|{sub_name}|gem")),
                        "qwen_patched": _boot_mean_ci(ph, _det_seed(f"66c|{dk}|{tp}|{sub_name}|pat")),
                        "qwen_sham": _boot_mean_ci(sh, _det_seed(f"66c|{dk}|{tp}|{sub_name}|shm")),
                        "patched_minus_unpatched": p_vs_u,
                        "patched_minus_sham": p_vs_s,
                        "sham_minus_unpatched": s_vs_u,
                        "mean_margin": {
                            "unpatched": round(float(q_unp_margin[smask].mean()), 5),
                            "patched": round(float(pat_margin[smask].mean()), 5),
                            "sham": round(float(shm_margin[smask].mean()), 5),
                            "gemma_own": round(float(g_own_margin[smask].mean()), 5),
                        },
                    }
                by_part[tp] = p_out

            fvn_a = by_part["far_vs_near"]["all"]
            cond1_ok = bool(
                fvn_a["patched_minus_unpatched"]["diff"] >= 0.05
                and fvn_a["patched_minus_unpatched"]["sig_gt_0_975_bonf"]
            )
            cond2_ok = bool(
                fvn_a["patched_minus_sham"]["diff"] > 0.0
                and fvn_a["patched_minus_sham"]["sig_gt_0_975_bonf"]
            )
            is_ev_depth = dk in EVIDENCE_DEPTHS
            results_by_depth[dk] = {
                "depth_role": "PRESTATED_EVIDENCE_BONFERRONI_OF_2" if is_ev_depth else "REPORTED_NOT_READ_AS_EVIDENCE",
                "qwen_layer": q_layer,
                "map_diagnostics": map_diagnostics[dk],
                "by_partition": by_part,
                "prestated_66c_check_far_vs_near_all": {
                    "cond1_patched_minus_unpatched_ge_5pp_and_bonf_ci_gt_0": cond1_ok,
                    "cond2_patched_minus_sham_gt_0_and_bonf_ci_gt_0": cond2_ok,
                    "passes_both_66c_conditions": bool(cond1_ok and cond2_ok) if is_ev_depth else None,
                },
                "elapsed_sec": round(time.time() - td, 2),
            }
            print(
                f"[66c:{dk} DONE] fvn(all): unp={fvn_a['qwen_unpatched_floor']['mean']:.4f} "
                f"sham={fvn_a['qwen_sham']['mean']:.4f} pat={fvn_a['qwen_patched']['mean']:.4f} "
                f"gemma={fvn_a['gemma_own_ceiling']['mean']:.4f} | "
                f"nvf(all damage): unp={by_part['near_vs_far']['all']['qwen_unpatched_floor']['mean']:.4f} "
                f"pat={by_part['near_vs_far']['all']['qwen_patched']['mean']:.4f}",
                flush=True,
            )
    finally:
        for cls, orig_fn in patched_classes.items():
            cls.__call__ = orig_fn

    any_evidence_pass = any(
        bool(results_by_depth[dk]["prestated_66c_check_far_vs_near_all"]["passes_both_66c_conditions"])
        for dk in EVIDENCE_DEPTHS
    )
    verdict_66c_66e = {
        "evidence_depths_bonferroni_2": list(EVIDENCE_DEPTHS),
        "non_evidence_depth_reported_only": "d70",
        "passes_prestated_66c": bool(any_evidence_pass),
        "passing_depths": [
            dk for dk in EVIDENCE_DEPTHS
            if results_by_depth[dk]["prestated_66c_check_far_vs_near_all"]["passes_both_66c_conditions"]
        ],
        "recorded_66e_statement": (
            None if any_evidence_pass else FAIL_66E_VERBATIM
        ),
    }

    report = {
        "status": "COMPLETE",
        "phase": "patch-mlx",
        "exploratory_only": True,
        "item": "Item 66c & 66e (Causal final-position Ridge patch test gemma4_31b -> qwen38_27b on ARN Condition 1 raw)",
        "model_patched": "qwen38_27b",
        "donor_states_model": "gemma4_31b",
        "fit_partitions": list(FIT_PARTITIONS),
        "test_partitions": list(TEST_PARTITIONS),
        "n_fit_items": int(n_fit),
        "n_test_items": int(n_test),
        "zero_arn_text_stored": True,
        "parity_guards": parity_guards,
        "verdict_66c_66e": verdict_66c_66e,
        "by_depth": results_by_depth,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    args.out_c_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_c_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"[ITEM66:PATCH-MLX DONE] Saved {args.out_c_json} in {report['elapsed_sec']}s | "
        f"passes_66c={any_evidence_pass} | 66e={verdict_66c_66e['recorded_66e_statement']}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=("cpu-ab", "patch-mlx"))
    ap.add_argument("--arn-csv", type=Path, required=True)
    ap.add_argument("--rung1-states-dir", type=Path, required=True)
    ap.add_argument("--out-ab-json", type=Path, default=JPL_V4 / "exploratory_item66ab_peer_headroom_readability_report.json")
    ap.add_argument("--out-c-json", type=Path, default=JPL_V4 / "exploratory_item66c_peer_patch_gemma_to_qwen_report.json")
    args = ap.parse_args()
    if args.phase == "cpu-ab":
        _phase_cpu_ab(args)
    else:
        _phase_patch_mlx(args)


if __name__ == "__main__":
    main()
