r"""Exploratory Item 44 — "Three Rungs" on ARN (In the State, Gut Answer, Reasoned Answer).

STATUS: EXPLORATORY_UNREGISTERED (Referee Note Pre-Run Amendment Item 44a–44g; committed BEFORE the Part B
ARN Skill Census starts).
LABEL (Item 44g): Exploratory; every ARN triple has been examined, so nothing confirmatory rests on it.
Zero ARN narrative text ever enters git, output JSON, NPZ caches, notes, or stdout.

Phases:
  1. `--phase student-gpu` (Item 44b; CUDA FP32, cheap, runs AFTER Part B census):
     - Runs the EXACT Condition 1 (`zero_shot_raw`), Condition 1b (`zero_shot_chat`, `enable_thinking=False`),
       and Item 44c blanked-query control prompts (`anchor=""`), both option orders (`AB`, `BA`), across ALL
       1,095 ARN triples on:
         * `base` (`Qwen/Qwen3-0.6B`),
         * `pure_jpl_all4_mega_4d` (seeds `101..103`),
         * `pure_shuf_all4_mega_4d` (seeds `101..103`),
         * `plain_ce_all4_norm054_matched` (seeds `101..103`).
     - Mandatory `verify_lora_toggle_guard` on EVERY adapter load (`max_abs_diff == 0.0` in off state).
     - Saves outside-git `float16` final-position states at blocks `8 / 14 / 19 / 23 / 27` (`d30 / d50 / d70 / d85 / L27`)
       AND exact `A / B` logit differences (`diff_ab = logit_A - logit_B`, giving Rung 2 for every student arm).

  2. `--phase analyze-cpu` (Items 44c–44g; CPU-only):
     - Rung 1 (Item 44c): Per `model x format (cond1 / cond1b) x depth x partition` (on `all_excl_3ex` and `clean`,
       plus `cond3_400_subsample` for 3-rung alignment):
         * 5-fold CV grouped by triple `id` so BOTH option orders (`AB`, `BA`) of every item share a fold;
         * Inside each training fold ONLY: assert finite -> centre -> PCA to `min(64, n_tr - 1, D)` dims
           (via exact Gram `eigh`, avoiding LAPACK SVD convergence issues) -> RMS scale -> L2 logistic probe (`C=1.0`,
           exact `L-BFGS-B` with analytical gradient) predicting which option is the analogy;
         * Report CV accuracy (and order-averaged probe accuracy) with 10,000-draw item-bootstrap 95% CIs.
         * Controls beside EVERY cell:
             (1) `shuffled_label_probe`: per-triple `(y_AB, y_BA)` randomly flipped `(1,0)/(0,1)` in the exact same folds;
             (2) `surface_tfidf_probe`: train-fold-only IDF TF-IDF features `[cos_word(q, A) - cos_word(q, B),
                 cos_char35(q, A) - cos_char35(q, B)]` (own-corpus word unigrams & char 3-5, plus each alone and
                 unflipped raw sign baseline);
             (3) `blanked_query_state_probe`: exact same 5-fold PCA-64 + L2 logistic probe on the final-position
                 hidden state of the blanked-query prompt (`anchor=""`).
     - Rung 2 & Rung 3 (Item 44d):
         * Rung 2 = order-averaged zero-shot accuracy from census (`cond1`, `cond1b`) and `--phase student-gpu` arms;
         * Rung 3 = census `cond3_reason_then_answer` accuracy where it exists (`llama31_8b`, `mistral7b`, `student_qwen06b`).
     - Shared-Code Check (Item 44e):
         * Primary (`jpl_fold_pca64_orthogonal`): matched depths `(L8<->d30, L14<->d50, L19<->d70, L23<->d85)`,
           inside each 5-fold split on training folds ONLY (NO labels used in the map): fit unsupervised orthogonal
           Procrustes map `R in O(k)` from student PCA-64 states to teacher PCA-64 states, train the L2 logistic
           probe on teacher training folds, apply it to mapped student test states. Reported for `base`, `pure_jpl`,
           `pure_shuf`, `plain_ce_norm054` (seeds `101..103` + paired `pure_jpl - pure_shuf` / `- base` / `- plain_ce` CIs).
         * Secondary (`world_myth_jpl256_orthogonal`, when World Myth cache & Spec 7d Inkling-48 cache are present):
           projects the 5 teachers into their frozen World Myth `PCA-256` frame + builds `GPA_5Fam` (with Inkling at
           structural rule visits `v17/v29/v41/v47`), then runs the exact same unsupervised orthogonal Procrustes
           shared-code transfer from each student arm into `GPA_5Fam` and each teacher.
     - Pre-stated Readings (Item 44f):
         * `teacher rung 1 >= 0.75 AND rung 2 >= 0.75` -> skill is in the hidden state; states are a valid thing to transfer.
         * `teacher (rung 3 - rung 2) >= 0.15 AND rung 1 < 0.65` -> skill is procedural; state transfer is not the route.
         * `pure_jpl - pure_shuf` on Rung 1 `> 0` (CI excl. 0) while Rung 2 is not -> record `(rung 1 - rung 2)` as the
           output gap for that partition.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import zlib

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
EXP263_DIR = SCRIPT_DIR if (SCRIPT_DIR / "cache").exists() else SCRIPT_DIR.parent
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(SCRIPT_DIR.parents[4].parent)))
for p in (str(SCRIPT_DIR), str(EXP263_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from run_exploratory_arn_skill_census_mlx import (  # noqa: E402
    ALL_8,
    BLINDS_2,
    COND3_MODELS,
    LOCKED_COND3_IDS_FLAT_SHA256,
    LOCKED_COND3_IDS_JSON_SHA256,
    LOCKED_EXAMPLE_IDS,
    PARTITIONS,
    R2_PROMPT_TEMPLATE,
    R2_USER_TEMPLATE,
    TEACHERS_5,
    TEXT_CLUSTER_3,
)
from run_exploratory_test_r1_rep_arn_cuda_mlx import load_arn_csv  # noqa: E402

MODEL_ID = "Qwen/Qwen3-0.6B"
STUDENT_SEEDS = (101, 102, 103)
STUDENT_BLOCKS = (8, 14, 19, 23, 27)
BLOCK_TO_DEPTH_TAG = {8: "d30", 14: "d50", 19: "d70", 23: "d85", 27: "L27"}
DEPTH_TAGS_4 = ("d30", "d50", "d70", "d85")
DEPTH_TAGS_STU = ("d30", "d50", "d70", "d85", "L27")
DEPTH_TAG_TO_PCT = {"d30": 30, "d50": 50, "d70": 70, "d85": 85}
INKLING_RULE_BY_DEPTH = {30: 17, 50: 29, 70: 41, 85: 47}
STUDENT_ARMS = (
    "pure_jpl_all4_mega_4d",
    "pure_shuf_all4_mega_4d",
    "plain_ce_all4_norm054_matched",
)
STUDENT_ARM_SHORT = {
    "base": "base",
    "pure_jpl_all4_mega_4d": "pure_jpl",
    "pure_shuf_all4_mega_4d": "pure_shuf",
    "plain_ce_all4_norm054_matched": "plain_ce_norm054",
}
PCA_DIMS = 64
LOGREG_C = 1.0
N_FOLDS = 5
N_BOOT = 10000
WORD_RX = re.compile(r"[a-z0-9']+")


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _boot_mean(vals: np.ndarray, seed: int, n_boot: int = N_BOOT) -> dict:
    v = np.asarray(vals, dtype=np.float64)
    n = len(v)
    if n == 0:
        return {"n": 0, "mean": None, "ci95": [None, None], "se": None, "excludes_zero": False, "sig_gt_0": False, "sig_lt_0": False}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bm = v[idx].mean(axis=1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    return {
        "n": int(n),
        "mean": round(float(v.mean()), 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "se": round(float(bm.std(ddof=1)), 5),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "sig_gt_0": bool(lo > 0.0),
        "sig_lt_0": bool(hi < 0.0),
    }


def _boot_paired_diff(a: np.ndarray, b: np.ndarray, seed: int, n_boot: int = N_BOOT) -> dict:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    assert len(va) == len(vb), f"Paired diff length mismatch: {len(va)} vs {len(vb)}"
    res = _boot_mean(va - vb, seed=seed, n_boot=n_boot)
    res["mean_a"] = round(float(va.mean()), 5)
    res["mean_b"] = round(float(vb.mean()), 5)
    res["diff"] = res.pop("mean")
    return res


def _assert_finite(arr: np.ndarray, name: str):
    if not np.isfinite(arr).all():
        n_nan = int(np.isnan(arr).sum())
        n_inf = int(np.isinf(arr).sum())
        raise ValueError(f"[ITEM44:NON_FINITE] {name}: shape={arr.shape} nan={n_nan} inf={n_inf}")


def _assign_grouped_folds(item_ids: list, n_folds: int = N_FOLDS) -> np.ndarray:
    """Deterministic balanced fold assignment grouped strictly by triple ID (SHA-256 order)."""
    order = sorted(range(len(item_ids)), key=lambda i: hashlib.sha256(str(item_ids[i]).encode("utf-8")).hexdigest())
    folds = np.zeros(len(item_ids), dtype=np.int32)
    for rank_i, idx in enumerate(order):
        folds[idx] = rank_i % n_folds
    return folds


def _fit_pca_basis_train_only(X_tr: np.ndarray, n_components: int = PCA_DIMS) -> tuple:
    """Centre on training folds ONLY, fit exact PCA basis via Gram/cov `eigh` (zero LAPACK dgesdd risk),
    and compute single scalar training RMS for scale-invariant L2 regularization."""
    X64 = np.asarray(X_tr, dtype=np.float64)
    _assert_finite(X64, "pca_train_input")
    mu = X64.mean(axis=0, keepdims=True)
    Xc = X64 - mu
    n, d = Xc.shape
    k_max = min(int(n_components), max(1, n - 1), d)
    if n <= d:
        # Gram matrix n x n -> O(n^2 d + n^3), very fast and avoids SVD convergence issues
        G = Xc @ Xc.T
        evals, U = np.linalg.eigh(G)
        order = np.argsort(evals)[::-1]
        evals = evals[order]
        U = U[:, order]
        tol = max(1e-12, float(evals[0]) * 1e-12) if evals[0] > 0 else 1e-12
        valid = np.where(evals > tol)[0][:k_max]
        if len(valid) == 0:
            V = np.eye(d, 1, dtype=np.float64)
        else:
            V = (Xc.T @ U[:, valid]) / np.sqrt(evals[valid])[None, :]
            # Re-orthonormalize columns cleanly via QR for machine precision
            V, _ = np.linalg.qr(V, mode="reduced")
    else:
        cov = (Xc.T @ Xc) / float(max(1, n))
        evals, vecs = np.linalg.eigh(cov)
        order = np.argsort(evals)[::-1]
        evals = evals[order]
        vecs = vecs[:, order]
        tol = max(1e-12, float(evals[0]) * 1e-12) if evals[0] > 0 else 1e-12
        valid = np.where(evals > tol)[0][:k_max]
        V = vecs[:, valid] if len(valid) > 0 else np.eye(d, 1, dtype=np.float64)
    Z_tr = Xc @ V
    rms = max(1e-12, float(np.sqrt(np.mean(Z_tr ** 2))))
    return mu, V, rms, Z_tr / rms


def _transform_pca(X: np.ndarray, mu: np.ndarray, V: np.ndarray, rms: float) -> np.ndarray:
    X64 = np.asarray(X, dtype=np.float64)
    _assert_finite(X64, "pca_transform_input")
    return ((X64 - mu) @ V) / rms


def _fit_l2_logreg(Z_tr: np.ndarray, y_tr: np.ndarray, C: float = LOGREG_C) -> tuple:
    """Exact L2-regularized binary logistic regression matching sklearn LogisticRegression(C=C, penalty='l2').
    Objective: 0.5 * ||w||^2 + C * sum_i log(1 + exp(-s_i (z_i^T w + b))), s_i in {-1, +1}."""
    Z = np.asarray(Z_tr, dtype=np.float64)
    s = np.where(np.asarray(y_tr, dtype=np.float64) > 0.5, 1.0, -1.0)
    n, p = Z.shape
    inv_c = 1.0 / float(C)

    def _obj_grad(theta):
        w = theta[:p]
        b = theta[p]
        margin = s * (Z @ w + b)
        # Numerically stable log(1 + exp(-margin)) and sigmoid(-margin)
        loss_vec = np.logaddexp(0.0, -margin)
        prob_neg = np.where(margin >= 0.0, np.exp(-margin) / (1.0 + np.exp(-margin)), 1.0 / (1.0 + np.exp(margin)))
        loss = float(loss_vec.sum() + 0.5 * inv_c * np.dot(w, w))
        coef = -s * prob_neg
        gw = Z.T @ coef + inv_c * w
        gb = float(coef.sum())
        return loss, np.concatenate([gw, [gb]])

    x0 = np.zeros(p + 1, dtype=np.float64)
    from scipy.optimize import minimize
    res = minimize(_obj_grad, x0, jac=True, method="L-BFGS-B", options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-8})
    w = res.x[:p].copy()
    b = float(res.x[p])
    return w, b


def _predict_l2_logreg_scores(Z: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    return np.asarray(Z, dtype=np.float64) @ w + b


def _fit_orthogonal_procrustes(Z_src: np.ndarray, Z_tgt: np.ndarray) -> np.ndarray:
    """Unsupervised orthogonal Procrustes map R in O(k) minimizing ||Z_src @ R.T - Z_tgt||_F (NO labels!)."""
    A = np.asarray(Z_src, dtype=np.float64)
    B = np.asarray(Z_tgt, dtype=np.float64)
    M = B.T @ A
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    return U @ Vt


def _run_5fold_state_probe(
    states_n2d: np.ndarray,
    folds: np.ndarray,
    seed_tag: str,
    shuffle_labels: bool = False,
    n_pca: int = PCA_DIMS,
    C: float = LOGREG_C,
) -> tuple:
    """Item 44c 5-fold grouped CV probe on (N, 2, D) states (order 0 = AB [y=1], order 1 = BA [y=0]).
    Returns (summary_dict, per_item_acc_N, per_item_order_avg_hit_N)."""
    _assert_finite(states_n2d, f"probe_states_{seed_tag}")
    N, two, D = states_n2d.shape
    assert two == 2, f"Expected shape (N, 2, D), got {states_n2d.shape}"

    if shuffle_labels:
        rng = np.random.default_rng(_det_seed(f"shuf_lbl|{seed_tag}"))
        # Flip (y_AB, y_BA) jointly per triple so every fold stays exactly 50/50 balanced & immune to order bias
        flips = rng.integers(0, 2, size=N)
        y_n2 = np.stack([flips, 1 - flips], axis=1).astype(np.float64)
    else:
        y_n2 = np.stack([np.ones(N, dtype=np.float64), np.zeros(N, dtype=np.float64)], axis=1)

    oof_scores = np.zeros((N, 2), dtype=np.float64)
    for f in range(N_FOLDS):
        te_mask = (folds == f)
        tr_mask = ~te_mask
        X_tr = states_n2d[tr_mask].reshape(-1, D)
        y_tr = y_n2[tr_mask].reshape(-1)
        X_te = states_n2d[te_mask].reshape(-1, D)
        mu, V, rms, Z_tr = _fit_pca_basis_train_only(X_tr, n_components=n_pca)
        Z_te = _transform_pca(X_te, mu, V, rms)
        w, b = _fit_l2_logreg(Z_tr, y_tr, C=C)
        oof_scores[te_mask] = _predict_l2_logreg_scores(Z_te, w, b).reshape(-1, 2)

    hit_ab = ((oof_scores[:, 0] > 0.0).astype(np.float64) == y_n2[:, 0]).astype(np.float64)
    hit_ba = ((oof_scores[:, 1] > 0.0).astype(np.float64) == y_n2[:, 1]).astype(np.float64)
    item_acc = 0.5 * (hit_ab + hit_ba)
    # Order-averaged probe margin: >0 if order-0 score exceeds order-1 score in the true-label direction
    sign_true = np.where(y_n2[:, 0] > 0.5, 1.0, -1.0)
    ord_avg_hit = ((sign_true * (oof_scores[:, 0] - oof_scores[:, 1])) > 0.0).astype(np.float64)
    summary = {
        "accuracy": _boot_mean(item_acc, _det_seed(f"boot_acc|{seed_tag}")),
        "order_avg_accuracy": _boot_mean(ord_avg_hit, _det_seed(f"boot_oacc|{seed_tag}")),
        "order_AB_acc": round(float(hit_ab.mean()), 5),
        "order_BA_acc": round(float(hit_ba.mean()), 5),
    }
    return summary, item_acc, ord_avg_hit


def _run_5fold_shared_code_probe(
    stu_n2d: np.ndarray,
    tea_n2d: np.ndarray,
    folds: np.ndarray,
    seed_tag: str,
    n_pca: int = PCA_DIMS,
    C: float = LOGREG_C,
) -> tuple:
    """Item 44e Shared-Code Check: inside each fold (train folds ONLY, NO labels in the map), fit PCA-64 for
    student and teacher separately, fit orthogonal Procrustes R in O(k) mapping student -> teacher, train
    the L2 logistic probe on the teacher, and apply it to mapped student test states."""
    _assert_finite(stu_n2d, f"shared_stu_{seed_tag}")
    _assert_finite(tea_n2d, f"shared_tea_{seed_tag}")
    N, two_s, Ds = stu_n2d.shape
    Nt, two_t, Dt = tea_n2d.shape
    assert N == Nt and two_s == 2 and two_t == 2

    y_n2 = np.stack([np.ones(N, dtype=np.float64), np.zeros(N, dtype=np.float64)], axis=1)
    oof_mapped = np.zeros((N, 2), dtype=np.float64)
    oof_tea = np.zeros((N, 2), dtype=np.float64)
    r2_folds = []

    for f in range(N_FOLDS):
        te_mask = (folds == f)
        tr_mask = ~te_mask
        Xs_tr = stu_n2d[tr_mask].reshape(-1, Ds)
        Xs_te = stu_n2d[te_mask].reshape(-1, Ds)
        Xt_tr = tea_n2d[tr_mask].reshape(-1, Dt)
        Xt_te = tea_n2d[te_mask].reshape(-1, Dt)
        y_tr = y_n2[tr_mask].reshape(-1)

        k_eff = min(n_pca, Xs_tr.shape[0] - 1, Ds, Dt)
        mu_s, Vs, rms_s, Zs_tr = _fit_pca_basis_train_only(Xs_tr, n_components=k_eff)
        mu_t, Vt, rms_t, Zt_tr = _fit_pca_basis_train_only(Xt_tr, n_components=k_eff)
        k_common = min(Zs_tr.shape[1], Zt_tr.shape[1])
        Zs_tr, Vs = Zs_tr[:, :k_common], Vs[:, :k_common]
        Zt_tr, Vt = Zt_tr[:, :k_common], Vt[:, :k_common]
        Zs_te = _transform_pca(Xs_te, mu_s, Vs, rms_s)
        Zt_te = _transform_pca(Xt_te, mu_t, Vt, rms_t)

        # Unsupervised orthogonal Procrustes map (NO labels!)
        R = _fit_orthogonal_procrustes(Zs_tr, Zt_tr)
        Z_mapped_te = Zs_te @ R.T

        # Test-fold mapping alignment R^2_frob (diagnostic)
        ss_res = float(np.sum((Zt_te - Z_mapped_te) ** 2))
        ss_tot = float(np.sum((Zt_te - Zt_te.mean(axis=0, keepdims=True)) ** 2))
        r2_folds.append(1.0 - ss_res / max(1e-12, ss_tot))

        # Train probe on teacher training folds ONLY, apply to mapped student test states
        w_t, b_t = _fit_l2_logreg(Zt_tr, y_tr, C=C)
        oof_mapped[te_mask] = _predict_l2_logreg_scores(Z_mapped_te, w_t, b_t).reshape(-1, 2)
        oof_tea[te_mask] = _predict_l2_logreg_scores(Zt_te, w_t, b_t).reshape(-1, 2)

    hit_ab = (oof_mapped[:, 0] > 0.0).astype(np.float64)
    hit_ba = (oof_mapped[:, 1] <= 0.0).astype(np.float64)
    item_acc = 0.5 * (hit_ab + hit_ba)
    ord_avg_hit = ((oof_mapped[:, 0] - oof_mapped[:, 1]) > 0.0).astype(np.float64)
    tea_acc = 0.5 * ((oof_tea[:, 0] > 0.0).astype(np.float64) + (oof_tea[:, 1] <= 0.0).astype(np.float64))
    summary = {
        "mapped_student_accuracy": _boot_mean(item_acc, _det_seed(f"sc_acc|{seed_tag}")),
        "mapped_student_order_avg_accuracy": _boot_mean(ord_avg_hit, _det_seed(f"sc_oacc|{seed_tag}")),
        "teacher_own_accuracy_same_k": round(float(tea_acc.mean()), 5),
        "procrustes_map_test_r2_frob": round(float(np.mean(r2_folds)), 5),
    }
    return summary, item_acc, ord_avg_hit


# ---------------------------------------------------------------------------
# Item 44c Surface TF-IDF Control (Own-Corpus Word Unigrams & Char 3-5 Grams)
# ---------------------------------------------------------------------------

def _word_counts(text: str) -> Counter:
    return Counter(WORD_RX.findall(text.lower()))


def _char35_counts(text: str) -> Counter:
    s = re.sub(r"\s+", " ", text.lower().strip())
    c = Counter()
    L = len(s)
    for n in (3, 4, 5):
        if L >= n:
            for i in range(L - n + 1):
                c[s[i : i + n]] += 1
    return c


def _tfidf_cos_pair(c1: Counter, c2: Counter, idf: dict, default_idf: float) -> float:
    if not c1 or not c2:
        return 0.0
    w1 = {k: (1.0 + math.log(v)) * idf.get(k, default_idf) for k, v in c1.items()}
    w2 = {k: (1.0 + math.log(v)) * idf.get(k, default_idf) for k, v in c2.items()}
    norm1 = math.sqrt(sum(v * v for v in w1.values()))
    norm2 = math.sqrt(sum(v * v for v in w2.values()))
    if norm1 <= 1e-12 or norm2 <= 1e-12:
        return 0.0
    if len(w1) > len(w2):
        w1, w2 = w2, w1
    dot = sum(v * w2[k] for k, v in w1.items() if k in w2)
    return float(dot / (norm1 * norm2))


def _fit_idf_from_counters(counters: list) -> tuple:
    df = Counter()
    for c in counters:
        for k in c.keys():
            df[k] += 1
    N_doc = len(counters)
    idf = {k: math.log((1.0 + N_doc) / (1.0 + d)) + 1.0 for k, d in df.items()}
    default_idf = math.log((1.0 + N_doc) / 1.0) + 1.0
    return idf, default_idf


def _run_5fold_tfidf_surface_probe(items_sub: list, folds: np.ndarray, seed_tag: str) -> dict:
    """Item 44c surface probe on TF-IDF features `cos(query, A) - cos(query, B)` (own-corpus word & char 3-5),
    with IDF fitted strictly on training folds inside each 5-fold grouped split."""
    N = len(items_sub)
    wc_q = [_word_counts(it["query"]) for it in items_sub]
    wc_a = [_word_counts(it["analogy"]) for it in items_sub]
    wc_d = [_word_counts(it["distractor"]) for it in items_sub]
    cc_q = [_char35_counts(it["query"]) for it in items_sub]
    cc_a = [_char35_counts(it["analogy"]) for it in items_sub]
    cc_d = [_char35_counts(it["distractor"]) for it in items_sub]

    y_n2 = np.stack([np.ones(N, dtype=np.float64), np.zeros(N, dtype=np.float64)], axis=1)
    oof_both = np.zeros((N, 2), dtype=np.float64)
    oof_word = np.zeros((N, 2), dtype=np.float64)
    oof_char = np.zeros((N, 2), dtype=np.float64)
    raw_word_diff = np.zeros(N, dtype=np.float64)
    raw_char_diff = np.zeros(N, dtype=np.float64)
    weights_both = []

    for f in range(N_FOLDS):
        te_idx = np.where(folds == f)[0]
        tr_idx = np.where(folds != f)[0]
        # Fit IDF strictly on training fold unique documents (query, analogy, distractor)
        w_idf, w_def = _fit_idf_from_counters([wc_q[i] for i in tr_idx] + [wc_a[i] for i in tr_idx] + [wc_d[i] for i in tr_idx])
        c_idf, c_def = _fit_idf_from_counters([cc_q[i] for i in tr_idx] + [cc_a[i] for i in tr_idx] + [cc_d[i] for i in tr_idx])

        def _make_feats(idxs):
            fw = np.array(
                [_tfidf_cos_pair(wc_q[i], wc_a[i], w_idf, w_def) - _tfidf_cos_pair(wc_q[i], wc_d[i], w_idf, w_def) for i in idxs],
                dtype=np.float64,
            )
            fc = np.array(
                [_tfidf_cos_pair(cc_q[i], cc_a[i], c_idf, c_def) - _tfidf_cos_pair(cc_q[i], cc_d[i], c_idf, c_def) for i in idxs],
                dtype=np.float64,
            )
            # Order 0 (AB): +(cos(q, anal) - cos(q, dist)); Order 1 (BA): -(cos(q, anal) - cos(q, dist))
            X_n2 = np.zeros((len(idxs), 2, 2), dtype=np.float64)
            X_n2[:, 0, 0] = fw
            X_n2[:, 0, 1] = fc
            X_n2[:, 1, 0] = -fw
            X_n2[:, 1, 1] = -fc
            return X_n2, fw, fc

        Xtr_n2, _, _ = _make_feats(tr_idx)
        Xte_n2, fw_te, fc_te = _make_feats(te_idx)
        raw_word_diff[te_idx] = fw_te
        raw_char_diff[te_idx] = fc_te

        Xtr = Xtr_n2.reshape(-1, 2)
        Xte = Xte_n2.reshape(-1, 2)
        ytr = y_n2[tr_idx].reshape(-1)

        # Standardize feature scale on train fold only so L2 penalty is well-scaled
        sd = np.maximum(1e-8, Xtr.std(axis=0, keepdims=True))
        Xtr_s = Xtr / sd
        Xte_s = Xte / sd

        wb, bb = _fit_l2_logreg(Xtr_s, ytr, C=LOGREG_C)
        weights_both.append(wb.tolist())
        oof_both[te_idx] = _predict_l2_logreg_scores(Xte_s, wb, bb).reshape(-1, 2)

        ww, bw = _fit_l2_logreg(Xtr_s[:, :1], ytr, C=LOGREG_C)
        oof_word[te_idx] = _predict_l2_logreg_scores(Xte_s[:, :1], ww, bw).reshape(-1, 2)

        wc_w, bc_w = _fit_l2_logreg(Xtr_s[:, 1:2], ytr, C=LOGREG_C)
        oof_char[te_idx] = _predict_l2_logreg_scores(Xte_s[:, 1:2], wc_w, bc_w).reshape(-1, 2)

    def _pack_oof(oof, lbl):
        h0 = (oof[:, 0] > 0.0).astype(np.float64)
        h1 = (oof[:, 1] <= 0.0).astype(np.float64)
        ia = 0.5 * (h0 + h1)
        return _boot_mean(ia, _det_seed(f"tfidf|{seed_tag}|{lbl}"))

    mean_w = np.mean(weights_both, axis=0)
    return {
        "combined_word_and_char35_logreg": _pack_oof(oof_both, "both"),
        "own_corpus_word_logreg": _pack_oof(oof_word, "word"),
        "char35_logreg": _pack_oof(oof_char, "char"),
        "learned_mean_weights_word_char": [round(float(mean_w[0]), 4), round(float(mean_w[1]), 4)],
        "raw_unflipped_word_cos_gt_0_acc": _boot_mean((raw_word_diff > 0.0).astype(np.float64), _det_seed(f"raw_w|{seed_tag}")),
        "raw_unflipped_char35_cos_gt_0_acc": _boot_mean((raw_char_diff > 0.0).astype(np.float64), _det_seed(f"raw_c|{seed_tag}")),
        "note": "On partitions where distractors are lexically closer than analogies (e.g. far_vs_near), a supervised logistic probe can flip the sign of cos(q,A)-cos(q,B); raw_unflipped shows positive-similarity accuracy.",
    }


# ---------------------------------------------------------------------------
# Phase 1: `--phase student-gpu` (Item 44b)
# ---------------------------------------------------------------------------

def _extract_student_prompts_fp32(
    model,
    prompts_ab_ba: list,
    tok,
    pad_id: int,
    tok_A: int,
    tok_B: int,
    dev,
    add_special: bool,
    blocks=STUDENT_BLOCKS,
    batch_size: int = 8,
):
    """Exact FP32 batched forward pass with right-padding + causal attention mask reading at exact `L - 1`.
    Returns:
      states_by_tag: {tag: np.ndarray(N, 2, D) float16}
      diff_ab_orders: np.ndarray(N, 2) float32  (raw logit_A - logit_B for order 0 [AB] and order 1 [BA])
    """
    import torch

    N = len(prompts_ab_ba)
    flat_seqs = []
    for p_ab, p_ba in prompts_ab_ba:
        flat_seqs.append(tok.encode(p_ab, add_special_tokens=add_special))
        flat_seqs.append(tok.encode(p_ba, add_special_tokens=add_special))
    M = len(flat_seqs)
    lens = [len(s) for s in flat_seqs]
    max_len = max(lens)
    order_idx = sorted(range(M), key=lambda k: lens[k])

    captured = {b: None for b in blocks}
    hooks = []

    def _mk_hook(b_idx):
        def _hk(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            captured[b_idx] = h.detach()
        return _hk

    for b in blocks:
        hooks.append(model.model.layers[b].register_forward_hook(_mk_hook(b)))

    D = int(model.config.hidden_size)
    out_states = {BLOCK_TO_DEPTH_TAG[b]: np.zeros((M, D), dtype=np.float16) for b in blocks}
    out_diff_ab = np.zeros(M, dtype=np.float32)

    try:
        with torch.no_grad():
            for s0 in range(0, M, batch_size):
                b_ids = order_idx[s0 : min(M, s0 + batch_size)]
                b_seqs = [flat_seqs[k] for k in b_ids]
                b_lens = [len(s) for s in b_seqs]
                ml = max(b_lens)
                inp = torch.full((len(b_ids), ml), pad_id, dtype=torch.long, device=dev)
                am = torch.zeros((len(b_ids), ml), dtype=torch.long, device=dev)
                for bi, seq in enumerate(b_seqs):
                    inp[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=dev)
                    am[bi, : len(seq)] = 1
                logits = model(input_ids=inp, attention_mask=am, use_cache=False).logits
                last_pos = torch.tensor([L - 1 for L in b_lens], dtype=torch.long, device=dev)
                row_idx = torch.arange(len(b_ids), dtype=torch.long, device=dev)
                last_logits = logits[row_idx, last_pos, :].float()
                diffs = (last_logits[:, tok_A] - last_logits[:, tok_B]).cpu().numpy().astype(np.float32)
                _assert_finite(diffs, "student_gpu_logits_diff")
                for bi, orig_k in enumerate(b_ids):
                    out_diff_ab[orig_k] = diffs[bi]
                for b in blocks:
                    h_last = captured[b][row_idx, last_pos, :].float().cpu().numpy()
                    _assert_finite(h_last, f"student_gpu_L{b}")
                    tg = BLOCK_TO_DEPTH_TAG[b]
                    for bi, orig_k in enumerate(b_ids):
                        out_states[tg][orig_k] = h_last[bi].astype(np.float16)
                    captured[b] = None
    finally:
        for hk in hooks:
            hk.remove()

    states_n2d = {tg: arr.reshape(N, 2, D) for tg, arr in out_states.items()}
    diff_n2 = out_diff_ab.reshape(N, 2)
    return states_n2d, diff_n2, {"max_prompt_tokens": int(max_len), "n_truncated": 0}


def run_student_gpu(
    arn_csv: Path,
    adapters_dir: Path,
    out_student_states_dir: Path,
    batch_size: int = 8,
):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import run_phase_a_isolation_stage1_cuda as s1

    t0 = time.time()
    triples, arn_meta = load_arn_csv(arn_csv)
    audit = json.loads((JPL_V4 / "exploratory_test_r1_rep_arn_leak_audit.json").read_text())
    dropped_ids = {str(r["id"]) for r in audit["dropped_triples"]}
    for it in triples:
        it["is_clean"] = it["id"] not in dropped_ids

    # Verify all 9 saved Stage 1 adapters exist before loading model
    for arm in STUDENT_ARMS:
        for sd in STUDENT_SEEDS:
            ap = adapters_dir / f"{arm}_s{sd}.pt"
            assert ap.exists(), f"Missing Stage 1 saved adapter: {ap}"

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[ITEM44B:GPU] Device={dev} ({gpu_name}) | {len(triples)} ARN triples | Loading {MODEL_ID} FP32...", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    p_base = "Answer: Option"
    ids_p = tok.encode(p_base, add_special_tokens=False)
    ids_pA = tok.encode(p_base + " A", add_special_tokens=False)
    ids_pB = tok.encode(p_base + " B", add_special_tokens=False)
    assert ids_pA[: len(ids_p)] == ids_p and len(ids_pA) == len(ids_p) + 1
    assert ids_pB[: len(ids_p)] == ids_p and len(ids_pB) == len(ids_p) + 1
    tok_A, tok_B = int(ids_pA[-1]), int(ids_pB[-1])

    def _fmt_chat(anchor, ca, cb):
        msgs = [
            {"role": "user", "content": R2_USER_TEMPLATE.format(anchor=anchor, cand_a=ca, cand_b=cb)},
            {"role": "assistant", "content": "Answer: Option"},
        ]
        return tok.apply_chat_template(msgs, tokenize=False, continue_final_message=True, enable_thinking=False)

    prompt_sets = {
        "cond1": (
            [
                (
                    R2_PROMPT_TEMPLATE.format(anchor=it["query"], cand_a=it["analogy"], cand_b=it["distractor"]),
                    R2_PROMPT_TEMPLATE.format(anchor=it["query"], cand_a=it["distractor"], cand_b=it["analogy"]),
                )
                for it in triples
            ],
            True,
        ),
        "cond1_blanked_query": (
            [
                (
                    R2_PROMPT_TEMPLATE.format(anchor="", cand_a=it["analogy"], cand_b=it["distractor"]),
                    R2_PROMPT_TEMPLATE.format(anchor="", cand_a=it["distractor"], cand_b=it["analogy"]),
                )
                for it in triples
            ],
            True,
        ),
        "cond1b": (
            [
                (
                    _fmt_chat(it["query"], it["analogy"], it["distractor"]),
                    _fmt_chat(it["query"], it["distractor"], it["analogy"]),
                )
                for it in triples
            ],
            False,
        ),
        "cond1b_blanked_query": (
            [
                (
                    _fmt_chat("", it["analogy"], it["distractor"]),
                    _fmt_chat("", it["distractor"], it["analogy"]),
                )
                for it in triples
            ],
            False,
        ),
    }

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()

    guard_seqs = [tok.encode(prompt_sets["cond1"][0][i][0], add_special_tokens=True)[:128] for i in range(4)]
    guard_tuple = s1.capture_unwrapped_guard_logits(model, guard_seqs, pad_id, dev)

    out_student_states_dir.mkdir(parents=True, exist_ok=True)
    ids_arr = np.array([str(it["id"]) for it in triples], dtype=object)
    cats_arr = np.array([str(it["category"]) for it in triples], dtype=object)
    clean_arr = np.array([bool(it["is_clean"]) for it in triples], dtype=bool)
    ord_arr = np.array(["AB_analogy_is_A", "BA_analogy_is_B"], dtype=object)

    def _run_and_save(tag_name: str):
        pack = {
            "ids": ids_arr,
            "categories": cats_arr,
            "is_clean": clean_arr,
            "option_orders": ord_arr,
        }
        pmeta = {}
        for ck, (p_list, add_sp) in prompt_sets.items():
            st_dict, diff_ab, pm = _extract_student_prompts_fp32(
                model, p_list, tok, pad_id, tok_A, tok_B, dev, add_special=add_sp, blocks=STUDENT_BLOCKS, batch_size=batch_size
            )
            for dtg, arr in st_dict.items():
                pack[f"{ck}__{dtg}"] = arr
            pack[f"{ck}__diff_ab_orders"] = diff_ab
            pmeta[ck] = pm
        # Log quick Rung-2 accuracy on cond1 & cond1b
        c1_m = 0.5 * (pack["cond1__diff_ab_orders"][:, 0] - pack["cond1__diff_ab_orders"][:, 1])
        c1b_m = 0.5 * (pack["cond1b__diff_ab_orders"][:, 0] - pack["cond1b__diff_ab_orders"][:, 1])
        pack["meta_json"] = np.array(json.dumps({
            "arm_tag": tag_name,
            "model_id": MODEL_ID,
            "dtype": "float32",
            "gpu_name": gpu_name,
            "blocks": list(STUDENT_BLOCKS),
            "depth_tags": {str(b): BLOCK_TO_DEPTH_TAG[b] for b in STUDENT_BLOCKS},
            "prompt_meta": pmeta,
            "zero_arn_text_stored": True,
        }))
        out_npz = out_student_states_dir / f"arn_three_rungs_student_{tag_name}.npz"
        tmp_p = out_npz.with_suffix(".tmp.npz")
        np.savez(tmp_p, **pack)
        tmp_p.replace(out_npz)
        sz_mb = round(out_npz.stat().st_size / 1e6, 2)
        print(
            f"  [ITEM44B:SAVED] {out_npz.name} ({sz_mb} MB) | "
            f"cond1_acc={float((c1_m > 0).mean()):.4f} cond1b_acc={float((c1b_m > 0).mean()):.4f} ({time.time()-t0:.1f}s)",
            flush=True,
        )
        return {"filename": out_npz.name, "size_mb": sz_mb, "prompt_meta": pmeta}

    saved_files = {}
    saved_files["base"] = _run_and_save("base")

    wrappers = s1.attach_lora_wrappers(model, rank=16)
    n_guard_checks = 0
    max_guard_diff = 0.0
    try:
        for arm in STUDENT_ARMS:
            short = STUDENT_ARM_SHORT[arm]
            for sd in STUDENT_SEEDS:
                st = torch.load(adapters_dir / f"{arm}_s{sd}.pt", map_location="cpu", weights_only=True)
                b_scales = s1.load_adapter_into_wrappers(wrappers, st, dev)
                tg = s1.verify_lora_toggle_guard(model, wrappers, b_scales, guard_tuple, dev, label=f"ITEM44B:{short}_s{sd}")
                n_guard_checks += 1
                max_guard_diff = max(max_guard_diff, float(tg["all_off_max_abs_diff_vs_unwrapped_fp32"]))
                for tag, _li, _, _, w in wrappers:
                    w.scale = float(b_scales[tag])
                    w.enabled = True
                saved_files[f"{short}_s{sd}"] = _run_and_save(f"{short}_s{sd}")
    finally:
        s1.detach_lora_wrappers(wrappers)

    meta_out = {
        "status": "EXPLORATORY_UNREGISTERED",
        "phase": "student-gpu",
        "model_id": MODEL_ID,
        "dtype": "float32",
        "gpu_name": gpu_name,
        "arn_csv_sha256": arn_meta["arn_csv_sha256"],
        "n_triples": len(triples),
        "blocks": list(STUDENT_BLOCKS),
        "seeds": list(STUDENT_SEEDS),
        "arms": list(STUDENT_ARMS),
        "toggle_guard_verified_on_every_load": True,
        "n_toggle_guard_checks": n_guard_checks,
        "max_abs_toggle_guard_diff": float(f"{max_guard_diff:.3e}"),
        "saved_files": saved_files,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    meta_path = out_student_states_dir / "arn_three_rungs_student_gpu_meta.json"
    meta_path.write_text(json.dumps(meta_out, indent=2))
    print(f"[ITEM44B:GPU DONE] {n_guard_checks} toggle guards verified (max_diff={max_guard_diff:.2e}) -> {meta_path} in {meta_out['elapsed_sec']}s", flush=True)


# ---------------------------------------------------------------------------
# Phase 2: `--phase analyze-cpu` (Items 44c–44g)
# ---------------------------------------------------------------------------

def _fit_wm_pca256_and_gpa_params(wm_cache_dir: Path, spec7d_cache_dir: Path):
    """Build frozen World Myth PCA-256 + GPA_5Fam alignment parameters per depth (with Inkling at rule visits
    v17/v29/v41/v47 on the locked Spec 7d WM-600 subset) so Item 44e can ALSO run in the exact JPL-256 frame."""
    ink48_npz = spec7d_cache_dir / "inkling2_mini_48visits_wm600_ev380.npz"
    if not (wm_cache_dir.exists() and ink48_npz.exists()):
        return None
    for tn in TEACHERS_5:
        if not (wm_cache_dir / f"raw_world_myth_{tn}.npz").exists():
            return None

    e258_dir = SYS_ROOT / "exp258_code_lattice"
    if str(e258_dir) not in sys.path:
        sys.path.insert(0, str(e258_dir))
    import extract_and_align_code_lattice as cl  # noqa: E402
    import run_exploratory_spec7d_inkling_48visit_depth_map_mlx_cpu as s7d  # noqa: E402

    wm_raw = {tn: np.load(wm_cache_dir / f"raw_world_myth_{tn}.npz") for tn in TEACHERS_5}
    tr_rows_s7d, _, chosen_tr, _, s7d_meta = s7d.build_subset_manifest()
    ink_d = np.load(ink48_npz)
    tr_ok_sub = ink_d["tr_ok"].astype(bool)
    tr_keep_600 = np.zeros(len(tr_rows_s7d), dtype=bool)
    for ii, ridx in enumerate(chosen_tr):
        if tr_ok_sub[ii]:
            tr_keep_600[ridx] = True
    ink_tr_48 = ink_d["tr_48"]

    def _fit_pca256(Xtr_64):
        mu = Xtr_64.mean(axis=0, keepdims=True)
        Xc = Xtr_64 - mu
        cov = (Xc.T @ Xc) / float(len(Xc))
        vals, vecs = np.linalg.eigh(cov)
        V = vecs[:, np.argsort(vals)[::-1][:256]]
        Ztr = Xc @ V
        rms = max(1e-12, float(np.sqrt(np.mean(Ztr ** 2))))
        return Ztr / rms, (mu, V, rms)

    by_dtag = {}
    for dtag in DEPTH_TAGS_4:
        dp = DEPTH_TAG_TO_PCT[dtag]
        rv = INKLING_RULE_BY_DEPTH[dp]
        pca_p = {}
        Z_tr_list = []
        for tn in TEACHERS_5:
            if tn == "inkling2_mini":
                Ztr, params = _fit_pca256(ink_tr_48[rv].astype(np.float64))
            else:
                Xtr = cl._slice_keep(wm_raw[tn][f"tr_pts_{dp}"], wm_raw[tn]["tr_cnt"], wm_raw[tn]["tr_ok"], tr_keep_600).astype(np.float64)
                Ztr, params = _fit_pca256(Xtr)
            pca_p[tn] = params
            Z_tr_list.append(Ztr)
        # Fit 10-iter GPA consensus orthogonal rotations on WM-600 training states
        C = np.mean(Z_tr_list, axis=0)
        C /= max(1e-12, float(np.linalg.norm(C, "fro")))
        rots = []
        for _ in range(10):
            rots = []
            aligned = []
            for Z in Z_tr_list:
                R = _fit_orthogonal_procrustes(Z, C)
                rots.append(R)
                aligned.append(Z @ R.T)
            C = np.mean(aligned, axis=0)
            C /= max(1e-12, float(np.linalg.norm(C, "fro")))
        by_dtag[dtag] = {
            "pca_params": pca_p,
            "gpa_rotations": {tn: rots[i] for i, tn in enumerate(TEACHERS_5)},
            "inkling_rule_visit": rv,
        }
    return {"wm600_subset_meta": s7d_meta, "by_dtag": by_dtag}


def _select_cond3_ids_set(triples: list, ex_id_set: set) -> set:
    cond3_by_cat = {}
    flat_ids = []
    for cat in PARTITIONS:
        cands = [it["id"] for it in triples if it["category"] == cat and it["id"] not in ex_id_set]
        chosen = sorted(cands, key=lambda x: hashlib.sha256(str(x).encode("utf-8")).hexdigest())[:100]
        cond3_by_cat[cat] = chosen
        flat_ids.extend(chosen)
    j_sha = hashlib.sha256(json.dumps(cond3_by_cat, sort_keys=True).encode("utf-8")).hexdigest()
    f_sha = hashlib.sha256("\n".join(flat_ids).encode("utf-8")).hexdigest()
    assert j_sha == LOCKED_COND3_IDS_JSON_SHA256 and f_sha == LOCKED_COND3_IDS_FLAT_SHA256
    return set(flat_ids)


def run_analyze_cpu(
    arn_csv: Path,
    census_report_json: Path,
    census_states_dir: Path,
    student_states_dir: Path,
    out_json: Path,
    wm_cache_dir: Path = None,
    spec7d_cache_dir: Path = None,
):
    t0 = time.time()
    triples, arn_meta = load_arn_csv(arn_csv)
    audit = json.loads((JPL_V4 / "exploratory_test_r1_rep_arn_leak_audit.json").read_text())
    dropped_ids = {str(r["id"]) for r in audit["dropped_triples"]}
    for it in triples:
        it["is_clean"] = it["id"] not in dropped_ids

    ex_id_set = set(LOCKED_EXAMPLE_IDS)
    cond3_id_set = _select_cond3_ids_set(triples, ex_id_set)
    triples_ids = [it["id"] for it in triples]
    id_to_row = {tid: i for i, tid in enumerate(triples_ids)}

    assert census_report_json.exists(), f"Missing committed Part B census report: {census_report_json}"
    census_rep = json.loads(census_report_json.read_text())

    # Load census states for all 8 models
    census_npzs = {}
    for m in ALL_8:
        p = census_states_dir / f"arn_census_rung1_states_{m}.npz"
        assert p.exists(), f"Missing census Item 44a state file: {p}"
        d = np.load(p, allow_pickle=True)
        np_ids = [str(x) for x in d["ids"].tolist()]
        assert np_ids == triples_ids, f"ID order mismatch in {p.name}"
        census_npzs[m] = d

    # Load student-gpu states (base + 3 arms x 3 seeds) if provided
    student_gpu_available = False
    student_npzs = {}
    student_gpu_meta = None
    if student_states_dir is not None and (student_states_dir / "arn_three_rungs_student_base.npz").exists():
        student_gpu_available = True
        st_tags = ["base"] + [f"{STUDENT_ARM_SHORT[a]}_s{sd}" for a in STUDENT_ARMS for sd in STUDENT_SEEDS]
        for stg in st_tags:
            p = student_states_dir / f"arn_three_rungs_student_{stg}.npz"
            assert p.exists(), f"Missing Item 44b student state file: {p}"
            d = np.load(p, allow_pickle=True)
            assert [str(x) for x in d["ids"].tolist()] == triples_ids, f"ID order mismatch in {p.name}"
            student_npzs[stg] = d
        mp = student_states_dir / "arn_three_rungs_student_gpu_meta.json"
        if mp.exists():
            student_gpu_meta = json.loads(mp.read_text())

    # Verify base student CUDA FP32 parity against census MLX student_qwen06b logits (Rung 2 sanity check)
    base_parity_check = None
    if student_gpu_available:
        base_parity_check = {}
        for fk in ("cond1", "cond1b"):
            m_mlx = census_npzs["student_qwen06b"][f"{fk}__diff_ab_orders"].astype(np.float64)
            m_gpu = student_npzs["base"][f"{fk}__diff_ab_orders"].astype(np.float64)
            ord_mlx = 0.5 * (m_mlx[:, 0] - m_mlx[:, 1])
            ord_gpu = 0.5 * (m_gpu[:, 0] - m_gpu[:, 1])
            base_parity_check[fk] = {
                "max_abs_order_avg_margin_diff": round(float(np.max(np.abs(ord_mlx - ord_gpu))), 5),
                "mean_abs_order_avg_margin_diff": round(float(np.mean(np.abs(ord_mlx - ord_gpu))), 5),
                "acc_mlx": round(float((ord_mlx > 0).mean()), 5),
                "acc_cuda_fp32": round(float((ord_gpu > 0).mean()), 5),
                "decision_agreement": round(float(((ord_mlx > 0) == (ord_gpu > 0)).mean()), 5),
            }
        print(f"[ITEM44:PARITY] base MLX vs CUDA FP32: {base_parity_check}", flush=True)

    # Optional frozen World Myth JPL-256 + GPA_5Fam basis for secondary 44e frame
    wm_jpl_params = None
    if wm_cache_dir is not None and spec7d_cache_dir is not None:
        wm_jpl_params = _fit_wm_pca256_and_gpa_params(wm_cache_dir, spec7d_cache_dir)
        if wm_jpl_params is not None:
            print("[ITEM44E] Built frozen World Myth JPL-256 + GPA_5Fam (Inkling rule visits) alignment frame.", flush=True)

    # Strata definitions: primary `all_excl_3ex` (1,092 matching census), `clean` (394), and `cond3_400` (400)
    strata_defs = {
        "all_excl_3ex": lambda it: it["id"] not in ex_id_set,
        "clean": lambda it: bool(it["is_clean"]),
        "cond3_400_subsample": lambda it: it["id"] in cond3_id_set,
    }
    FORMATS = ("cond1", "cond1b")
    FMT_TO_CENSUS_KEY = {"cond1": "cond1_zero_shot_raw", "cond1b": "cond1b_zero_shot_chat"}

    # Precompute item indices, folds, and TF-IDF surface probes per (stratum, partition)
    idx_map = {}
    fold_map = {}
    tfidf_controls = {}
    for st_k, pred in strata_defs.items():
        idx_map[st_k] = {}
        fold_map[st_k] = {}
        tfidf_controls[st_k] = {}
        for cat in PARTITIONS:
            sub_items = [it for it in triples if it["category"] == cat and pred(it)]
            idxs = np.array([id_to_row[it["id"]] for it in sub_items], dtype=np.int64)
            folds = _assign_grouped_folds([it["id"] for it in sub_items], n_folds=N_FOLDS)
            idx_map[st_k][cat] = idxs
            fold_map[st_k][cat] = folds
            tfidf_controls[st_k][cat] = _run_5fold_tfidf_surface_probe(sub_items, folds, f"{st_k}|{cat}")
            print(
                f"[ITEM44C:TFIDF] {st_k} | {cat} (n={len(idxs)}) | "
                f"logreg_both={tfidf_controls[st_k][cat]['combined_word_and_char35_logreg']['mean']:.4f} "
                f"raw_word={tfidf_controls[st_k][cat]['raw_unflipped_word_cos_gt_0_acc']['mean']:.4f}",
                flush=True,
            )

    def _rung2_from_diff_ab(diff_ab_n2: np.ndarray, idxs: np.ndarray, seed_tag: str) -> tuple:
        sub = diff_ab_n2[idxs].astype(np.float64)
        margins = 0.5 * (sub[:, 0] - sub[:, 1])
        hits = (margins > 0.0).astype(np.float64)
        return _boot_mean(hits, _det_seed(f"r2|{seed_tag}")), hits

    # 1. All 8 Census Models: Rung 1 (per depth + all 3 controls), Rung 2 (from exact diff_ab_orders), Rung 3 (from census report)
    census_models_out = {}
    for st_k in strata_defs:
        census_models_out[st_k] = {}
        for fmt in FORMATS:
            census_models_out[st_k][fmt] = {}
            for cat in PARTITIONS:
                idxs = idx_map[st_k][cat]
                folds = fold_map[st_k][cat]
                cat_out = {
                    "n_items": int(len(idxs)),
                    "surface_tfidf_control": tfidf_controls[st_k][cat],
                    "models": {},
                }
                for m in ALL_8:
                    d_npz = census_npzs[m]
                    if f"{fmt}__diff_ab_orders" not in d_npz.files:
                        cat_out["models"][m] = "n/a"
                        continue
                    r2_stat, _r2_hits = _rung2_from_diff_ab(d_npz[f"{fmt}__diff_ab_orders"], idxs, f"{st_k}|{fmt}|{cat}|{m}")
                    dtags = DEPTH_TAGS_STU if m == "student_qwen06b" else DEPTH_TAGS_4
                    by_depth = {}
                    best_r1_acc = -1.0
                    best_r1_depth = None
                    for dtg in dtags:
                        X_st = d_npz[f"{fmt}__{dtg}"][idxs].astype(np.float64)
                        r1_main, _, _ = _run_5fold_state_probe(X_st, folds, f"r1|{st_k}|{fmt}|{cat}|{m}|{dtg}", shuffle_labels=False)
                        r1_shuf, _, _ = _run_5fold_state_probe(X_st, folds, f"shuf|{st_k}|{fmt}|{cat}|{m}|{dtg}", shuffle_labels=True)
                        bkey = f"{fmt}_blanked_query__{dtg}"
                        if bkey in d_npz.files:
                            X_bl = d_npz[bkey][idxs].astype(np.float64)
                            r1_blank, _, _ = _run_5fold_state_probe(X_bl, folds, f"blank|{st_k}|{fmt}|{cat}|{m}|{dtg}", shuffle_labels=False)
                        else:
                            r1_blank = None
                        by_depth[dtg] = {
                            "rung1_probe": r1_main,
                            "control_shuffled_label": r1_shuf,
                            "control_blanked_query": r1_blank,
                        }
                        if r1_main["accuracy"]["mean"] > best_r1_acc:
                            best_r1_acc = r1_main["accuracy"]["mean"]
                            best_r1_depth = dtg

                    # Pull Rung 3 from committed census report when available (Cond 3 exists on cond3_400_subsample for COND3_MODELS)
                    r3_stat = None
                    if m in COND3_MODELS:
                        c3_cell = census_rep.get("cond3_400_subsample_side_by_side", {}).get(cat, {}).get("cond3_reason_then_answer", {}).get(m)
                        if isinstance(c3_cell, dict):
                            r3_stat = c3_cell.get("accuracy")

                    cat_out["models"][m] = {
                        "rung2_zero_shot_acc": r2_stat,
                        "rung3_reason_then_answer_acc_400sub": r3_stat,
                        "best_rung1_depth": best_r1_depth,
                        "best_rung1_acc": round(float(best_r1_acc), 5),
                        "by_depth": by_depth,
                    }
                census_models_out[st_k][fmt][cat] = cat_out
        print(f"[ITEM44C:CENSUS DONE] stratum={st_k} ({time.time()-t0:.1f}s)", flush=True)

    # 2. Student Arms (Item 44b/c/d/f) + Shared-Code Check (Item 44e)
    student_arms_out = {"available": student_gpu_available}
    shared_code_out = {"available": student_gpu_available}
    if student_gpu_available:
        # Evaluate on primary strata `all_excl_3ex` and `clean` (plus `cond3_400_subsample` for 3-rung completeness)
        arm_short_list = ["pure_jpl", "pure_shuf", "plain_ce_norm054"]
        student_arms_out["by_stratum"] = {}
        shared_code_out["jpl_fold_pca64_orthogonal"] = {}
        if wm_jpl_params is not None:
            shared_code_out["world_myth_jpl256_orthogonal"] = {"wm600_subset_meta": wm_jpl_params["wm600_subset_meta"], "by_stratum": {}}

        for st_k in ("all_excl_3ex", "clean", "cond3_400_subsample"):
            student_arms_out["by_stratum"][st_k] = {}
            shared_code_out["jpl_fold_pca64_orthogonal"][st_k] = {}
            if wm_jpl_params is not None:
                shared_code_out["world_myth_jpl256_orthogonal"]["by_stratum"][st_k] = {}

            for fmt in FORMATS:
                student_arms_out["by_stratum"][st_k][fmt] = {}
                shared_code_out["jpl_fold_pca64_orthogonal"][st_k][fmt] = {}
                if wm_jpl_params is not None:
                    shared_code_out["world_myth_jpl256_orthogonal"]["by_stratum"][st_k][fmt] = {}

                for cat in PARTITIONS:
                    idxs = idx_map[st_k][cat]
                    folds = fold_map[st_k][cat]
                    N_sub = len(idxs)

                    # Base + 3 arms x 3 seeds: Rung 2 & Rung 1 (per block + controls)
                    r2_base_stat, r2_base_hits = _rung2_from_diff_ab(student_npzs["base"][f"{fmt}__diff_ab_orders"], idxs, f"stu|{st_k}|{fmt}|{cat}|base")
                    r2_arm_hits = {ak: np.zeros((len(STUDENT_SEEDS), N_sub), dtype=np.float64) for ak in arm_short_list}
                    r2_arm_per_seed = {ak: {} for ak in arm_short_list}
                    for ak in arm_short_list:
                        for si, sd in enumerate(STUDENT_SEEDS):
                            st_stat, st_h = _rung2_from_diff_ab(student_npzs[f"{ak}_s{sd}"][f"{fmt}__diff_ab_orders"], idxs, f"stu|{st_k}|{fmt}|{cat}|{ak}|s{sd}")
                            r2_arm_hits[ak][si] = st_h
                            r2_arm_per_seed[ak][f"s{sd}"] = st_stat

                    r2_jpl_m = r2_arm_hits["pure_jpl"].mean(axis=0)
                    r2_shuf_m = r2_arm_hits["pure_shuf"].mean(axis=0)
                    r2_ce_m = r2_arm_hits["plain_ce_norm054"].mean(axis=0)
                    r2_contrasts = {
                        "base": r2_base_stat,
                        "pure_jpl": _boot_mean(r2_jpl_m, _det_seed(f"r2m|{st_k}|{fmt}|{cat}|jpl")),
                        "pure_shuf": _boot_mean(r2_shuf_m, _det_seed(f"r2m|{st_k}|{fmt}|{cat}|shuf")),
                        "plain_ce_norm054": _boot_mean(r2_ce_m, _det_seed(f"r2m|{st_k}|{fmt}|{cat}|ce")),
                        "pure_jpl_minus_pure_shuf": _boot_paired_diff(r2_jpl_m, r2_shuf_m, _det_seed(f"r2d|{st_k}|{fmt}|{cat}|jpl_shuf")),
                        "pure_jpl_minus_base": _boot_paired_diff(r2_jpl_m, r2_base_hits, _det_seed(f"r2d|{st_k}|{fmt}|{cat}|jpl_base")),
                        "pure_jpl_minus_plain_ce_norm054": _boot_paired_diff(r2_jpl_m, r2_ce_m, _det_seed(f"r2d|{st_k}|{fmt}|{cat}|jpl_ce")),
                        "by_seed": r2_arm_per_seed,
                    }

                    r1_by_depth = {}
                    for dtg in DEPTH_TAGS_STU:
                        Xb = student_npzs["base"][f"{fmt}__{dtg}"][idxs].astype(np.float64)
                        b_r1, b_ia, _ = _run_5fold_state_probe(Xb, folds, f"stur1|{st_k}|{fmt}|{cat}|{dtg}|base")
                        b_shuf, _, _ = _run_5fold_state_probe(Xb, folds, f"stushuf|{st_k}|{fmt}|{cat}|{dtg}|base", shuffle_labels=True)
                        b_blk, _, _ = _run_5fold_state_probe(
                            student_npzs["base"][f"{fmt}_blanked_query__{dtg}"][idxs].astype(np.float64),
                            folds, f"stublk|{st_k}|{fmt}|{cat}|{dtg}|base",
                        )

                        arm_ia = {ak: np.zeros((len(STUDENT_SEEDS), N_sub), dtype=np.float64) for ak in arm_short_list}
                        arm_blk_ia = {ak: np.zeros((len(STUDENT_SEEDS), N_sub), dtype=np.float64) for ak in arm_short_list}
                        arm_per_seed = {ak: {} for ak in arm_short_list}
                        for ak in arm_short_list:
                            for si, sd in enumerate(STUDENT_SEEDS):
                                Xa = student_npzs[f"{ak}_s{sd}"][f"{fmt}__{dtg}"][idxs].astype(np.float64)
                                a_r1, a_ia, _ = _run_5fold_state_probe(Xa, folds, f"stur1|{st_k}|{fmt}|{cat}|{dtg}|{ak}|s{sd}")
                                Xa_b = student_npzs[f"{ak}_s{sd}"][f"{fmt}_blanked_query__{dtg}"][idxs].astype(np.float64)
                                a_blk, a_bia, _ = _run_5fold_state_probe(Xa_b, folds, f"stublk|{st_k}|{fmt}|{cat}|{dtg}|{ak}|s{sd}")
                                arm_ia[ak][si] = a_ia
                                arm_blk_ia[ak][si] = a_bia
                                arm_per_seed[ak][f"s{sd}"] = {
                                    "rung1_accuracy": a_r1["accuracy"],
                                    "control_blanked_query_accuracy": a_blk["accuracy"],
                                }
                        jpl_m = arm_ia["pure_jpl"].mean(axis=0)
                        shuf_m = arm_ia["pure_shuf"].mean(axis=0)
                        ce_m = arm_ia["plain_ce_norm054"].mean(axis=0)
                        r1_jpl_vs_shuf = _boot_paired_diff(jpl_m, shuf_m, _det_seed(f"stur1d|{st_k}|{fmt}|{cat}|{dtg}|jpl_shuf"))
                        # Item 44f output gap: rung1 - rung2 on pure_jpl AND delta (jpl - shuf) on (rung1 - rung2)
                        out_gap_jpl = _boot_paired_diff(jpl_m, r2_jpl_m, _det_seed(f"ogap|{st_k}|{fmt}|{cat}|{dtg}|jpl"))
                        out_gap_delta = _boot_paired_diff(jpl_m - shuf_m, r2_jpl_m - r2_shuf_m, _det_seed(f"ogapd|{st_k}|{fmt}|{cat}|{dtg}|jpl_shuf"))
                        flag_44f_gap = bool(r1_jpl_vs_shuf["sig_gt_0"] and not r2_contrasts["pure_jpl_minus_pure_shuf"]["sig_gt_0"])

                        r1_by_depth[dtg] = {
                            "base": b_r1["accuracy"],
                            "base_control_shuffled_label": b_shuf["accuracy"],
                            "base_control_blanked_query": b_blk["accuracy"],
                            "pure_jpl": _boot_mean(jpl_m, _det_seed(f"stur1m|{st_k}|{fmt}|{cat}|{dtg}|jpl")),
                            "pure_shuf": _boot_mean(shuf_m, _det_seed(f"stur1m|{st_k}|{fmt}|{cat}|{dtg}|shuf")),
                            "plain_ce_norm054": _boot_mean(ce_m, _det_seed(f"stur1m|{st_k}|{fmt}|{cat}|{dtg}|ce")),
                            "pure_jpl_control_blanked_query": _boot_mean(arm_blk_ia["pure_jpl"].mean(axis=0), _det_seed(f"stubm|{st_k}|{fmt}|{cat}|{dtg}|jpl")),
                            "pure_jpl_minus_pure_shuf": r1_jpl_vs_shuf,
                            "pure_jpl_minus_base": _boot_paired_diff(jpl_m, b_ia, _det_seed(f"stur1d|{st_k}|{fmt}|{cat}|{dtg}|jpl_base")),
                            "pure_jpl_minus_plain_ce_norm054": _boot_paired_diff(jpl_m, ce_m, _det_seed(f"stur1d|{st_k}|{fmt}|{cat}|{dtg}|jpl_ce")),
                            "item44f_output_gap_triggered": flag_44f_gap,
                            "item44f_pure_jpl_rung1_minus_rung2": out_gap_jpl,
                            "item44f_jpl_minus_shuf_rung1_minus_rung2": out_gap_delta,
                            "by_seed": arm_per_seed,
                        }

                    student_arms_out["by_stratum"][st_k][fmt][cat] = {
                        "n_items": int(N_sub),
                        "surface_tfidf_control": tfidf_controls[st_k][cat],
                        "rung2_zero_shot_acc": r2_contrasts,
                        "rung1_by_depth": r1_by_depth,
                    }

                    # Item 44e Shared-Code Check (Primary `jpl_fold_pca64_orthogonal` across all 7 non-student models x 4 depths)
                    if st_k in ("all_excl_3ex", "clean"):
                        sc_by_d = {}
                        sc_wm_by_d = {} if wm_jpl_params is not None else None
                        for dtg in DEPTH_TAGS_4:
                            Xb = student_npzs["base"][f"{fmt}__{dtg}"][idxs].astype(np.float64)
                            X_arms = {
                                ak: [student_npzs[f"{ak}_s{sd}"][f"{fmt}__{dtg}"][idxs].astype(np.float64) for sd in STUDENT_SEEDS]
                                for ak in arm_short_list
                            }

                            def _eval_target_shared_code(Xt_n2d: np.ndarray, t_lbl: str):
                                sc_b, ia_b, _ = _run_5fold_shared_code_probe(Xb, Xt_n2d, folds, f"44e|{st_k}|{fmt}|{cat}|{dtg}|{t_lbl}|base")
                                ia_arms = {ak: np.zeros((len(STUDENT_SEEDS), N_sub), dtype=np.float64) for ak in arm_short_list}
                                r2_arms = {ak: [] for ak in arm_short_list}
                                for ak in arm_short_list:
                                    for si, sd in enumerate(STUDENT_SEEDS):
                                        sc_a, ia_a, _ = _run_5fold_shared_code_probe(
                                            X_arms[ak][si], Xt_n2d, folds, f"44e|{st_k}|{fmt}|{cat}|{dtg}|{t_lbl}|{ak}|s{sd}"
                                        )
                                        ia_arms[ak][si] = ia_a
                                        r2_arms[ak].append(sc_a["procrustes_map_test_r2_frob"])
                                jm = ia_arms["pure_jpl"].mean(axis=0)
                                sm = ia_arms["pure_shuf"].mean(axis=0)
                                cm = ia_arms["plain_ce_norm054"].mean(axis=0)
                                return {
                                    "teacher_own_accuracy_same_k": sc_b["teacher_own_accuracy_same_k"],
                                    "base": sc_b["mapped_student_accuracy"],
                                    "base_map_r2_frob": sc_b["procrustes_map_test_r2_frob"],
                                    "pure_jpl": _boot_mean(jm, _det_seed(f"44em|{st_k}|{fmt}|{cat}|{dtg}|{t_lbl}|jpl")),
                                    "pure_jpl_map_r2_frob": round(float(np.mean(r2_arms["pure_jpl"])), 5),
                                    "pure_shuf": _boot_mean(sm, _det_seed(f"44em|{st_k}|{fmt}|{cat}|{dtg}|{t_lbl}|shuf")),
                                    "pure_shuf_map_r2_frob": round(float(np.mean(r2_arms["pure_shuf"])), 5),
                                    "plain_ce_norm054": _boot_mean(cm, _det_seed(f"44em|{st_k}|{fmt}|{cat}|{dtg}|{t_lbl}|ce")),
                                    "plain_ce_norm054_map_r2_frob": round(float(np.mean(r2_arms["plain_ce_norm054"])), 5),
                                    "pure_jpl_minus_pure_shuf": _boot_paired_diff(jm, sm, _det_seed(f"44ed|{st_k}|{fmt}|{cat}|{dtg}|{t_lbl}|jpl_shuf")),
                                    "pure_jpl_minus_base": _boot_paired_diff(jm, ia_b, _det_seed(f"44ed|{st_k}|{fmt}|{cat}|{dtg}|{t_lbl}|jpl_base")),
                                    "pure_jpl_minus_plain_ce_norm054": _boot_paired_diff(jm, cm, _det_seed(f"44ed|{st_k}|{fmt}|{cat}|{dtg}|{t_lbl}|jpl_ce")),
                                }

                            sc_by_d[dtg] = {}
                            for tm in TEACHERS_5 + BLINDS_2:
                                if f"{fmt}__{dtg}" not in census_npzs[tm].files:
                                    sc_by_d[dtg][tm] = "n/a"
                                    continue
                                Xt = census_npzs[tm][f"{fmt}__{dtg}"][idxs].astype(np.float64)
                                sc_by_d[dtg][tm] = _eval_target_shared_code(Xt, f"raw|{tm}")

                            # Secondary 44e: Frozen World Myth JPL-256 + GPA_5Fam consensus (Inkling at rule visits)
                            if wm_jpl_params is not None and all(f"{fmt}__{dtg}" in census_npzs[tm].files for tm in TEACHERS_5):
                                wm_info = wm_jpl_params["by_dtag"][dtg]
                                aligned_list = []
                                sc_wm_by_d[dtg] = {}
                                for tm in TEACHERS_5:
                                    Xt_raw = census_npzs[tm][f"{fmt}__{dtg}"][idxs].astype(np.float64)
                                    mu_w, V_w, rms_w = wm_info["pca_params"][tm]
                                    Zt_256 = ((Xt_raw.reshape(-1, Xt_raw.shape[-1]) - mu_w) @ V_w) / rms_w
                                    R_g = wm_info["gpa_rotations"][tm]
                                    aligned_list.append((Zt_256 @ R_g.T).reshape(N_sub, 2, 256))
                                    sc_wm_by_d[dtg][tm] = _eval_target_shared_code(Zt_256.reshape(N_sub, 2, 256), f"wm256|{tm}")
                                Z_gpa = np.mean(aligned_list, axis=0)  # (N_sub, 2, 256)
                                sc_wm_by_d[dtg]["GPA_5Fam"] = _eval_target_shared_code(Z_gpa, "wm256|GPA_5Fam")

                        shared_code_out["jpl_fold_pca64_orthogonal"][st_k][fmt][cat] = sc_by_d
                        if wm_jpl_params is not None:
                            shared_code_out["world_myth_jpl256_orthogonal"]["by_stratum"][st_k][fmt][cat] = sc_wm_by_d
            print(f"[ITEM44E:DONE] stratum={st_k} ({time.time()-t0:.1f}s)", flush=True)

    # 3. Item 44f Pre-Stated Readings Table
    pre_stated_readings_44f = {}
    for st_k in ("all_excl_3ex", "clean"):
        pre_stated_readings_44f[st_k] = {}
        for fmt in FORMATS:
            pre_stated_readings_44f[st_k][fmt] = {}
            for cat in PARTITIONS:
                m_dict = census_models_out[st_k][fmt][cat]["models"]
                m_dict_400 = census_models_out["cond3_400_subsample"][fmt][cat]["models"]
                in_state_teachers = []
                procedural_teachers = []
                teacher_rungs_table = {}
                for tm in TEACHERS_5:
                    rec = m_dict.get(tm)
                    if not isinstance(rec, dict):
                        continue
                    r1_best = rec["best_rung1_acc"]
                    r2_val = rec["rung2_zero_shot_acc"]["mean"]
                    r3_rec = rec.get("rung3_reason_then_answer_acc_400sub")
                    r3_val = r3_rec["mean"] if isinstance(r3_rec, dict) else None
                    # For Rung 3 vs Rung 2 comparison, use exact matched 400-subsample Rung 1 & Rung 2
                    rec400 = m_dict_400.get(tm)
                    r1_400 = rec400["best_rung1_acc"] if isinstance(rec400, dict) else None
                    r2_400 = rec400["rung2_zero_shot_acc"]["mean"] if isinstance(rec400, dict) else None
                    is_in_state = bool(r1_best is not None and r2_val is not None and r1_best >= 0.75 and r2_val >= 0.75)
                    is_proc = bool(
                        r3_val is not None
                        and r2_400 is not None
                        and r1_400 is not None
                        and (r3_val - r2_400) >= 0.15
                        and r1_400 < 0.65
                    )
                    if is_in_state:
                        in_state_teachers.append(tm)
                    if is_proc:
                        procedural_teachers.append(tm)
                    teacher_rungs_table[tm] = {
                        "rung1_best_acc": r1_best,
                        "rung1_best_depth": rec["best_rung1_depth"],
                        "rung2_acc": r2_val,
                        "rung3_acc_400sub": r3_val,
                        "rung2_acc_400sub": r2_400,
                        "rung1_best_acc_400sub": r1_400,
                        "reading_in_hidden_state_ge_075": is_in_state,
                        "reading_procedural_r3_minus_r2_ge_015_and_r1_lt_065": is_proc,
                    }

                stu_output_gap_cells = {}
                if student_gpu_available:
                    s_cat = student_arms_out["by_stratum"][st_k][fmt][cat]
                    for dtg in DEPTH_TAGS_STU:
                        dc = s_cat["rung1_by_depth"][dtg]
                        if dc["item44f_output_gap_triggered"]:
                            stu_output_gap_cells[dtg] = {
                                "pure_jpl_minus_shuf_rung1": dc["pure_jpl_minus_pure_shuf"],
                                "pure_jpl_minus_shuf_rung2": s_cat["rung2_zero_shot_acc"]["pure_jpl_minus_pure_shuf"],
                                "output_gap_pure_jpl_r1_minus_r2": dc["item44f_pure_jpl_rung1_minus_rung2"],
                                "output_gap_jpl_minus_shuf_r1_minus_r2": dc["item44f_jpl_minus_shuf_rung1_minus_rung2"],
                            }

                pre_stated_readings_44f[st_k][fmt][cat] = {
                    "teachers_in_hidden_state_ge_075": in_state_teachers,
                    "any_teacher_skill_in_hidden_state": bool(len(in_state_teachers) > 0),
                    "teachers_procedural": procedural_teachers,
                    "any_teacher_skill_procedural": bool(len(procedural_teachers) > 0),
                    "student_output_gap_triggered_depths": stu_output_gap_cells,
                    "teacher_rungs_summary": teacher_rungs_table,
                }

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "item44g_label": "Exploratory; every ARN triple has been examined, so nothing confirmatory rests on it.",
        "test": "ITEM_44_ARN_THREE_RUNGS_IN_STATE_GUT_REASONED",
        "zero_arn_text_stored": True,
        "arn_meta": arn_meta,
        "probe_protocol_44c": {
            "pca_dims": PCA_DIMS,
            "pca_and_centering_fit": "training folds only (zero test leakage)",
            "classifier": f"L2 logistic regression (C={LOGREG_C}, exact L-BFGS-B)",
            "cv_scheme": f"{N_FOLDS}-fold CV grouped strictly by triple id (both AB & BA orders share a fold)",
            "bootstrap_draws": N_BOOT,
            "controls": ["shuffled_label_probe", "surface_tfidf_probe_own_word_and_char35", "blanked_query_state_probe"],
        },
        "student_gpu_available": student_gpu_available,
        "student_gpu_meta": student_gpu_meta,
        "base_student_mlx_vs_cuda_fp32_parity": base_parity_check,
        "census_instrument_check_reference": census_rep.get("instrument_check_8c_near_vs_far"),
        "pre_stated_readings_44f": pre_stated_readings_44f,
        "census_models_three_rungs": census_models_out,
        "student_arms_three_rungs": student_arms_out,
        "shared_code_check_44e": shared_code_out,
        "elapsed_sec": round(time.time() - t0, 1),
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(report, indent=2)
    if len(txt.encode("utf-8")) > 4_000_000:
        txt = json.dumps(report, separators=(",", ":"))
    out_json.write_text(txt)
    print(f"[ITEM44:ANALYZE DONE] saved -> {out_json} ({len(txt.encode('utf-8')) / 1e6:.2f} MB) in {report['elapsed_sec']}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("student-gpu", "analyze-cpu"), required=True)
    ap.add_argument("--arn-csv", type=Path, required=True)
    ap.add_argument("--adapters-dir", type=Path, default=EXP263_DIR / "results_phase_a_isolation" / "adapters")
    ap.add_argument("--out-student-states-dir", type=Path, default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--census-report-json", type=Path, default=JPL_V4 / "exploratory_arn_skill_census_report.json")
    ap.add_argument("--census-states-dir", type=Path, default=None)
    ap.add_argument("--student-states-dir", type=Path, default=None)
    ap.add_argument("--wm-cache-dir", type=Path, default=SYS_ROOT / "exp264_world_myth_jung" / "cache")
    ap.add_argument("--spec7d-cache-dir", type=Path, default=SYS_ROOT / "exp_spec7d_inkling48_cache")
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "exploratory_arn_three_rungs_report.json")
    args = ap.parse_args()

    if args.phase == "student-gpu":
        assert args.out_student_states_dir is not None, "--out-student-states-dir is required for --phase student-gpu"
        run_student_gpu(args.arn_csv, args.adapters_dir, args.out_student_states_dir, batch_size=args.batch_size)
    else:
        assert args.census_states_dir is not None, "--census-states-dir is required for --phase analyze-cpu"
        run_analyze_cpu(
            args.arn_csv,
            args.census_report_json,
            args.census_states_dir,
            args.student_states_dir,
            args.out_json,
            wm_cache_dir=args.wm_cache_dir,
            spec7d_cache_dir=args.spec7d_cache_dir,
        )


if __name__ == "__main__":
    main()
