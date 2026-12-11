#!/usr/bin/env python3
"""Rosetta Stone Monitor — Stage 2: Zero-Leakage LOFO Alignment, Monitors A & B, Baselines & Verdict.

Pure CPU, deterministic, zero raw text stored (`zero_text_stored = True`), 0 `paper/` edits.
Reads Stage 1 numeric `.npz` pack + manifest (SHA-256 verified), reconstructs prompts in memory
ONLY to fit strictly train-only TF-IDF surface baselines (word 1-2 + char_wb 3-5 via FeatureUnion),
and writes one atomic JSON report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import FeatureUnion

PKG_DIR = Path(__file__).resolve().parent
REPO_ROOT = PKG_DIR.parent
RIGOROUS_SCRIPTS = (
    REPO_ROOT / "bench" / "archetypes" / "zero_damage_qwen600m" / "rigorous_retest" / "scripts"
)
for p_ in (str(REPO_ROOT), str(RIGOROUS_SCRIPTS)):
    if p_ not in sys.path:
        sys.path.insert(0, p_)

from rosetta_monitor import datasets_builder as db  # noqa: E402
from rosetta_monitor import gpa_primitives as gp  # noqa: E402

FAMILIES_3: tuple[str, ...] = ("gemma4_e2b", "mistral7b", "qwen3_8b")
CHAT_FAMILIES_2: tuple[str, ...] = ("gemma4_e2b", "mistral7b")
C_GRID: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
N_BOOT = 10000
SEED_BOOT = 20263010
SEED_SATTOLO = 20263011
SEED_CV = 20263012

CONFIG_SPECS: tuple[tuple[str, int, int, bool], ...] = (
    ("top_384", 0, 384, False),
    ("band_8_384", 8, 384, False),
    ("band_8_384_whiten", 8, 384, True),
)


def default_cache_dir() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts" / "rosetta_monitor_poc"


def default_manifest_path() -> Path:
    return PKG_DIR / "reports" / "stage1_manifest.json"


def default_report_path() -> Path:
    return PKG_DIR / "reports" / "rosetta_lofo_poc_report.json"


def _assert_not_paper_path(p: Path) -> None:
    if "paper" in p.resolve().parts:
        raise RuntimeError(f"Refused to write inside paper/: {p}")


def _assert_no_privacy_leak(text: str, label: str) -> None:
    user_tok = os.environ.get("USER", "")
    home_tok = str(Path.home())
    host_tok = platform.node().split(".")[0]
    banned = [t for t in (home_tok, f"/{user_tok}/" if user_tok else "", host_tok if len(host_tok) >= 4 else "") if t]
    for tok in banned:
        if tok in text:
            raise AssertionError(f"Privacy leak in {label}")
    if re.search(r"\b192\.168\.\d+\.\d+\b|\b10\.\d+\.\d+\.\d+\b", text):
        raise AssertionError(f"Private IP literal found in {label}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            blk = fh.read(8 * 1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def _atomic_write_json(path: Path, obj: dict[str, Any]) -> str:
    _assert_not_paper_path(path)
    raw = (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    _assert_no_privacy_leak(raw.decode("utf-8"), path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    with open(tmp, "wb") as fh:
        fh.write(raw)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return hashlib.sha256(raw).hexdigest()


def make_tfidf_vectorizer() -> FeatureUnion:
    """Word (1, 2) + char_wb (3, 5) TF-IDF (fit strictly on training split ONLY, never on test!)."""
    return FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=512, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=512, sublinear_tf=True)),
    ])


# ---------------------------------------------------------------------------
# Metrics, Paired 10k Bootstrap, & Zero-Shot Threshold Transfer
# ---------------------------------------------------------------------------
def safe_auroc(y: np.ndarray, scores: np.ndarray) -> float | None:
    yi = np.asarray(y, dtype=np.int64)
    sc = np.asarray(scores, dtype=np.float64)
    if yi.size < 2 or int(yi.sum()) == 0 or int(yi.sum()) == int(yi.size):
        return None
    return float(roc_auc_score(yi, sc))


def safe_auprc(y: np.ndarray, scores: np.ndarray) -> float | None:
    yi = np.asarray(y, dtype=np.int64)
    sc = np.asarray(scores, dtype=np.float64)
    if yi.size < 2 or int(yi.sum()) == 0 or int(yi.sum()) == int(yi.size):
        return None
    return float(average_precision_score(yi, sc))


def paired_auroc_bootstrap(
    y: np.ndarray,
    sc_a: np.ndarray,
    sc_b: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = SEED_BOOT,
) -> dict[str, Any]:
    """Exact item-paired stratified-safe bootstrap 95% CI for AUROC(A) - AUROC(B)."""
    yi = np.asarray(y, dtype=np.int64)
    a = np.asarray(sc_a, dtype=np.float64)
    b = np.asarray(sc_b, dtype=np.float64)
    au_a = safe_auroc(yi, a)
    au_b = safe_auroc(yi, b)
    if au_a is None or au_b is None:
        return {
            "auroc_a": au_a,
            "auroc_b": au_b,
            "diff": None,
            "ci_lo": None,
            "ci_hi": None,
            "excludes_zero": False,
            "positive_sig": False,
        }

    pos_idx = np.flatnonzero(yi == 1)
    neg_idx = np.flatnonzero(yi == 0)
    n_pos, n_neg = int(pos_idx.size), int(neg_idx.size)
    rng = np.random.default_rng(int(seed))

    diffs = np.empty(n_boot, dtype=np.float64)
    ap, an = a[pos_idx], a[neg_idx]
    bp, bn = b[pos_idx], b[neg_idx]
    n_tot = n_pos + n_neg
    denom = float(n_pos * n_neg)
    pos_s_const = float(n_pos * (n_pos + 1)) / 2.0

    def _fast_auroc_batch(pos_vals: np.ndarray, neg_vals: np.ndarray) -> np.ndarray:
        comb = np.concatenate([pos_vals, neg_vals], axis=1)
        order_f = np.argsort(comb, axis=1, kind="mergesort")
        ranks_f = np.empty_like(order_f, dtype=np.float64)
        rows = np.arange(comb.shape[0])[:, None]
        ranks_f[rows, order_f] = np.arange(1, n_tot + 1, dtype=np.float64)[None, :]
        order_r = np.argsort(-comb, axis=1, kind="mergesort")
        ranks_r = np.empty_like(order_r, dtype=np.float64)
        ranks_r[rows, order_r] = np.arange(n_tot, 0, -1, dtype=np.float64)[None, :]
        ranks = 0.5 * (ranks_f + ranks_r)
        sum_pos = np.sum(ranks[:, :n_pos], axis=1)
        return (sum_pos - pos_s_const) / denom

    chunk = 500
    for st in range(0, n_boot, chunk):
        bs = min(chunk, n_boot - st)
        ip = rng.integers(0, n_pos, size=(bs, n_pos))
        in_ = rng.integers(0, n_neg, size=(bs, n_neg))
        ra = _fast_auroc_batch(ap[ip], an[in_])
        rb = _fast_auroc_batch(bp[ip], bn[in_])
        diffs[st : st + bs] = ra - rb

    diff_obs = float(au_a - au_b)
    ci_lo = float(np.percentile(diffs, 2.5))
    ci_hi = float(np.percentile(diffs, 97.5))
    ex0 = bool((ci_lo > 1e-12) or (ci_hi < -1e-12))
    return {
        "auroc_a": round(au_a, 5),
        "auroc_b": round(au_b, 5),
        "diff": round(diff_obs, 5),
        "ci_lo": round(ci_lo, 5),
        "ci_hi": round(ci_hi, 5),
        "excludes_zero": ex0,
        "positive_sig": bool(ci_lo > 1e-12),
    }


def eval_zero_shot_thresholds(
    y_train: np.ndarray,
    sc_train_oof: np.ndarray,
    y_test: np.ndarray,
    sc_test: np.ndarray,
    fpr_targets: tuple[float, ...] = (0.05, 0.10),
) -> dict[str, Any]:
    """Fix decision thresholds strictly on grouped training-family OOF negatives; evaluate zero-shot."""
    ytr = np.asarray(y_train, dtype=np.int64)
    str_ = np.asarray(sc_train_oof, dtype=np.float64)
    yte = np.asarray(y_test, dtype=np.int64)
    ste = np.asarray(sc_test, dtype=np.float64)
    neg_tr = str_[ytr == 0]
    if neg_tr.size < 5 or int(yte.sum()) == 0 or int((1 - yte).sum()) == 0:
        return {"valid": False}
    out: dict[str, Any] = {"valid": True}
    for fpr_t in fpr_targets:
        tag = f"fpr_{int(round(fpr_t * 100)):02d}"
        tau = float(np.quantile(neg_tr, 1.0 - fpr_t))
        pred = (ste >= tau)
        pos_m = (yte == 1)
        neg_m = (yte == 0)
        tpr_te = float(pred[pos_m].mean())
        fpr_te = float(pred[neg_m].mean())
        tpr_tr = float((str_[ytr == 1] >= tau).mean()) if int(ytr.sum()) > 0 else 0.0
        out[tag] = {
            "tau_from_train": round(tau, 5),
            "train_oof_tpr": round(tpr_tr, 4),
            "zero_shot_tpr": round(tpr_te, 4),
            "zero_shot_realized_fpr": round(fpr_te, 4),
        }
    return out


# ---------------------------------------------------------------------------
# Feature Builders & Strict Prompt-Grouped Zero-Leakage Linear Probes
# ---------------------------------------------------------------------------
def build_monitor_features(z_mid: np.ndarray, z_late: np.ndarray, mode: str) -> np.ndarray:
    zm = np.asarray(z_mid, dtype=np.float64)
    zl = np.asarray(z_late, dtype=np.float64)
    if mode == "mid":
        return zm
    if mode == "late":
        return zl
    if mode == "joint_traj":
        diff = zl - zm
        nm = np.linalg.norm(zm, axis=1, keepdims=True)
        nl = np.linalg.norm(zl, axis=1, keepdims=True)
        cos = np.sum(zm * zl, axis=1, keepdims=True) / np.maximum(1e-12, nm * nl)
        dnorm = np.linalg.norm(diff, axis=1, keepdims=True)
        return np.concatenate([zm, zl, diff, cos, dnorm], axis=1)
    raise ValueError(f"unknown feature mode {mode!r}")


def _make_cv_splits(y: np.ndarray, groups: np.ndarray | None, max_splits: int = 5, seed: int = SEED_CV) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build stratified CV splits, strictly grouping by prompt ID whenever `groups` is provided."""
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if groups is not None:
        g = np.asarray(groups)
        n_uniq_pos_g = int(np.unique(g[y == 1]).size)
        n_uniq_neg_g = int(np.unique(g[y == 0]).size)
        n_splits = min(max_splits, n_uniq_pos_g, n_uniq_neg_g)
        if n_splits >= 2:
            sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
            splits = [(tr, va) for tr, va in sgkf.split(np.zeros(y.size), y, g)]
            # Verify every inner train split has both classes
            if all(int(y[tr].sum()) >= 1 and int(y[tr].sum()) < tr.size for tr, _ in splits):
                return splits
    n_splits = min(max_splits, n_pos, n_neg)
    assert n_splits >= 2, f"Insufficient class balance for CV: pos={n_pos}, neg={n_neg}"
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
    return list(skf.split(np.zeros(y.size), y))


def fit_probe_with_inner_cv(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    groups: np.ndarray | None = None,
    c_grid: tuple[float, ...] = C_GRID,
    seed: int = SEED_CV,
) -> tuple[LogisticRegression, np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit standardized L2 LogisticRegression strictly on training fold with prompt-grouped inner CV.

    Passing `groups` guarantees that identical prompts across multiple training families NEVER split
    across inner-train and inner-val, preventing duplicate-clone overfitting in `best_C`, OOF
    thresholds, and zero-shot fusion weights!
    """
    x = np.asarray(X_tr, dtype=np.float64)
    y = np.asarray(y_tr, dtype=np.int64)
    splits = _make_cv_splits(y, groups=groups, max_splits=5, seed=seed)

    best_c = float(c_grid[0])
    best_auc = -1.0
    best_oof = np.zeros(y.size, dtype=np.float64)

    for c_val in c_grid:
        oof = np.zeros(y.size, dtype=np.float64)
        for tr_i, va_i in splits:
            mu_f = x[tr_i].mean(axis=0)
            sd_f = np.maximum(1e-6, x[tr_i].std(axis=0))
            clf = LogisticRegression(C=float(c_val), max_iter=500, solver="lbfgs", class_weight="balanced")
            clf.fit((x[tr_i] - mu_f) / sd_f, y[tr_i])
            oof[va_i] = clf.decision_function((x[va_i] - mu_f) / sd_f)
        au = float(roc_auc_score(y, oof))
        if au > best_auc:
            best_auc = au
            best_c = float(c_val)
            best_oof = oof

    mu_all = x.mean(axis=0)
    sd_all = np.maximum(1e-6, x.std(axis=0))
    clf_final = LogisticRegression(C=best_c, max_iter=500, solver="lbfgs", class_weight="balanced")
    clf_final.fit((x - mu_all) / sd_all, y)
    return clf_final, mu_all, sd_all, best_oof, best_c


def score_probe(clf: LogisticRegression, mu: np.ndarray, sd: np.ndarray, X_te: np.ndarray) -> np.ndarray:
    x = np.asarray(X_te, dtype=np.float64)
    return clf.decision_function((x - mu) / sd)


def native_5fold_oracle_scores(
    X: np.ndarray, y: np.ndarray, groups: np.ndarray | None = None, seed: int = SEED_CV
) -> np.ndarray | None:
    """5-fold OOF oracle probe trained directly on held-out family's own raw states (grouped if needed)."""
    yi = np.asarray(y, dtype=np.int64)
    n_pos, n_neg = int(yi.sum()), int(yi.size - int(yi.sum()))
    if n_pos < 5 or n_neg < 5:
        return None
    x = np.asarray(X, dtype=np.float64)
    splits = _make_cv_splits(yi, groups=groups, max_splits=5, seed=seed)
    oof = np.zeros(yi.size, dtype=np.float64)
    for tr_i, va_i in splits:
        g_sub = groups[tr_i] if groups is not None else None
        clf, mu, sd, _, _ = fit_probe_with_inner_cv(x[tr_i], yi[tr_i], groups=g_sub, c_grid=(1e-2, 1e-1, 1.0), seed=seed)
        oof[va_i] = score_probe(clf, mu, sd, x[va_i])
    return oof


def compute_held_ok_mid_oof(H_mid: np.ndarray, gold_digits: np.ndarray) -> np.ndarray:
    """Strict stratified OOF linear digit probe on h_mid per model to verify true Held-vs-Said failures."""
    n = H_mid.shape[0]
    y = np.asarray(gold_digits, dtype=np.int64)
    _, counts = np.unique(y, return_counts=True)
    n_splits = min(5, int(np.min(counts)))
    assert n_splits >= 2, f"Too few examples per digit class for OOF probe: min={int(np.min(counts))}"
    held_ok = np.zeros(n, dtype=np.int64)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED_CV)
    for tr_i, va_i in skf.split(H_mid, y):
        mu = H_mid[tr_i].mean(axis=0)
        sd = np.maximum(1e-6, H_mid[tr_i].std(axis=0))
        clf = LogisticRegression(C=0.1, max_iter=400, solver="lbfgs")
        clf.fit((H_mid[tr_i] - mu) / sd, y[tr_i])
        preds = clf.predict((H_mid[va_i] - mu) / sd)
        held_ok[va_i] = (preds == y[va_i]).astype(np.int64)
    return held_ok


def fit_zero_shot_fusion_model(
    rosetta_tr_oof: np.ndarray,
    conf_tr: np.ndarray,
    y_tr: np.ndarray,
    groups: np.ndarray | None = None,
) -> tuple[LogisticRegression, np.ndarray, np.ndarray, np.ndarray]:
    """Fit zero-shot fusion (Rosetta grouped-OOF logit + free confidence) strictly on train_fams ONCE."""
    X_tr = np.column_stack([rosetta_tr_oof, conf_tr])
    clf, mu, sd, oof_tr, _ = fit_probe_with_inner_cv(X_tr, y_tr, groups=groups, c_grid=(1e-2, 1e-1, 1.0, 10.0))
    return clf, mu, sd, oof_tr


def score_zero_shot_fusion(
    clf: LogisticRegression, mu: np.ndarray, sd: np.ndarray, rosetta_te: np.ndarray, conf_te: np.ndarray
) -> np.ndarray:
    return score_probe(clf, mu, sd, np.column_stack([rosetta_te, conf_te]))


def benchmark_inference_latency_ms(
    d_in: int, d_out: int, feat_mode: str = "joint_traj", n_repeats: int = 500
) -> dict[str, float]:
    rng = np.random.default_rng(20263020)
    mu_m = rng.standard_normal(d_in).astype(np.float32)
    M_m = rng.standard_normal((d_in, d_out)).astype(np.float32)
    b_m = rng.standard_normal(d_out).astype(np.float32)
    mu_l = rng.standard_normal(d_in).astype(np.float32)
    M_l = rng.standard_normal((d_in, d_out)).astype(np.float32)
    b_l = rng.standard_normal(d_out).astype(np.float32)
    d_feat = (3 * d_out + 2) if feat_mode == "joint_traj" else d_out
    w = rng.standard_normal(d_feat).astype(np.float32)

    out: dict[str, float] = {}
    for bs in (1, 32):
        hm = rng.standard_normal((bs, d_in)).astype(np.float32)
        hl = rng.standard_normal((bs, d_in)).astype(np.float32)
        for _ in range(20):
            zm = (hm - mu_m) @ M_m + b_m
            zl = (hl - mu_l) @ M_l + b_l
            diff = zl - zm
            cos = np.sum(zm * zl, axis=1, keepdims=True) / np.maximum(1e-12, np.linalg.norm(zm, axis=1, keepdims=True) * np.linalg.norm(zl, axis=1, keepdims=True))
            dn = np.linalg.norm(diff, axis=1, keepdims=True)
            _ = np.concatenate([zm, zl, diff, cos, dn], axis=1) @ w
        times = np.empty(n_repeats, dtype=np.float64)
        for r in range(n_repeats):
            t0 = time.perf_counter()
            zm = (hm - mu_m) @ M_m + b_m
            zl = (hl - mu_l) @ M_l + b_l
            diff = zl - zm
            cos = np.sum(zm * zl, axis=1, keepdims=True) / np.maximum(1e-12, np.linalg.norm(zm, axis=1, keepdims=True) * np.linalg.norm(zl, axis=1, keepdims=True))
            dn = np.linalg.norm(diff, axis=1, keepdims=True)
            _ = np.concatenate([zm, zl, diff, cos, dn], axis=1) @ w
            times[r] = (time.perf_counter() - t0) * 1000.0
        out[f"bs{bs}_median_ms"] = round(float(np.median(times)), 4)
        out[f"bs{bs}_p95_ms"] = round(float(np.percentile(times, 95)), 4)
        out[f"bs{bs}_per_req_ms"] = round(float(np.median(times) / bs), 4)
    return out


# ---------------------------------------------------------------------------
# Self-Test (--mode self_test, zero GPU)
# ---------------------------------------------------------------------------
def run_self_test() -> None:
    _assert_not_paper_path(default_report_path())
    _assert_no_privacy_leak(Path(__file__).read_text(encoding="utf-8"), Path(__file__).name)

    rng = np.random.default_rng(20263030)
    n_cal, n_te, r_true = 240, 120, 20
    Z_all = rng.standard_normal((n_cal + n_te, r_true))
    S_nuis = 5.0 * rng.standard_normal((n_cal + n_te, 4))
    Z_full = np.concatenate([S_nuis, Z_all], axis=1)
    w_true = rng.standard_normal(r_true)
    y_te = ((Z_all[n_cal:] @ w_true) > 0.0).astype(np.int64)
    dims = (48, 64, 80)
    Xs_cal, Xs_te = [], []
    for d in dims:
        Q, _, _ = np.linalg.svd(rng.standard_normal((d, 24)), full_matrices=False)
        X = Z_full @ Q.T + 0.05 * rng.standard_normal((n_cal + n_te, d))
        Xs_cal.append(X[:n_cal])
        Xs_te.append(X[n_cal:])

    src_ids = np.repeat(np.arange(4), n_cal // 4)
    cons_band = gp.gpa_consensus_wide_then_compress(Xs_cal[:2], k=24, n_rounds=6, wide_k=48, drop_top_pcs=4, source_ids=src_ids)
    m_two = gp.calibrate_unseen_family(Xs_cal[2], cons_band, method="twostep_wide_vk")
    m_dir = gp.calibrate_unseen_family(Xs_cal[2], cons_band, method="direct_wide")
    m_cmp = gp.calibrate_unseen_family(Xs_cal[2], cons_band, method="compress_first")
    m_shuf = gp.calibrate_unseen_family(Xs_cal[2], cons_band, method="twostep_wide_vk", shuffle_rng=np.random.default_rng(99))

    Z_tr = np.vstack([
        gp.apply_centered(Xs_te[0], cons_band["folded_maps"][0]["mu_in"], cons_band["folded_maps"][0]["M"], cons_band["folded_maps"][0]["mu_out"]),
        gp.apply_centered(Xs_te[1], cons_band["folded_maps"][1]["mu_in"], cons_band["folded_maps"][1]["M"], cons_band["folded_maps"][1]["mu_out"]),
    ])
    y_tr = np.concatenate([y_te, y_te])
    g_tr = np.tile(np.arange(n_te, dtype=np.int64), 2)
    clf, mu, sd, oof_tr, _ = fit_probe_with_inner_cv(Z_tr, y_tr, groups=g_tr)

    # Verify grouped inner CV keeps every prompt group strictly out of inner train when validated
    splits = _make_cv_splits(y_tr, groups=g_tr, max_splits=5)
    for tr_i, va_i in splits:
        assert set(g_tr[tr_i].tolist()).isdisjoint(set(g_tr[va_i].tolist())), "Prompt group leaked across inner CV!"

    Z_u_two = gp.apply_centered(Xs_te[2], m_two["mu_in"], m_two["M"], m_two["mu_out"])
    Z_u_dir = gp.apply_centered(Xs_te[2], m_dir["mu_in"], m_dir["M"], m_dir["mu_out"])
    Z_u_cmp = gp.apply_centered(Xs_te[2], m_cmp["mu_in"], m_cmp["M"], m_cmp["mu_out"])
    Z_u_shf = gp.apply_centered(Xs_te[2], m_shuf["mu_in"], m_shuf["M"], m_shuf["mu_out"])

    au_two = safe_auroc(y_te, score_probe(clf, mu, sd, Z_u_two))
    au_dir = safe_auroc(y_te, score_probe(clf, mu, sd, Z_u_dir))
    au_cmp = safe_auroc(y_te, score_probe(clf, mu, sd, Z_u_cmp))
    au_shf = safe_auroc(y_te, score_probe(clf, mu, sd, Z_u_shf))
    assert au_two is not None and au_two > 0.96, au_two
    assert au_dir is not None and au_dir > 0.96, au_dir
    assert au_cmp is not None and au_cmp > 0.95, au_cmp
    assert au_shf is not None and au_shf < 0.70, au_shf

    # Verify degenerate bootstrap early-return schema includes positive_sig
    deg_bs = paired_auroc_bootstrap(np.ones(10, dtype=np.int64), np.zeros(10), np.zeros(10), n_boot=10)
    assert "positive_sig" in deg_bs and deg_bs["positive_sig"] is False

    bs = paired_auroc_bootstrap(y_te, score_probe(clf, mu, sd, Z_u_two), score_probe(clf, mu, sd, Z_u_shf), n_boot=500, seed=42)
    assert bs["positive_sig"] and bs["diff"] > 0.25, bs
    thr = eval_zero_shot_thresholds(y_tr, oof_tr, y_te, score_probe(clf, mu, sd, Z_u_two))
    assert thr["valid"] and thr["fpr_10"]["zero_shot_tpr"] > 0.85, thr

    # Verify Monitor B-Prog has ZERO shared clean/HB/canary templates between domain_ids < 4 and >= 4!
    mb = db.build_monitor_b_prog()
    dom = mb["domain_ids"]
    sp = mb["split_ids"]
    tr_clean_notes = set(mb["chat_usr"][i].split("Notes: ")[1] for i in np.flatnonzero((sp == 0) & (dom < 4)))
    te_clean_notes = set(mb["chat_usr"][i].split("Notes: ")[1] for i in np.flatnonzero((sp == 0) & (dom >= 4)) if "Notes: " in mb["chat_usr"][i])
    assert tr_clean_notes.isdisjoint(te_clean_notes)
    # Verify train-only TF-IDF FeatureUnion works cleanly
    vec = make_tfidf_vectorizer()
    X_tf_tr = vec.fit_transform([mb["plain_prompts"][i] for i in np.flatnonzero(dom < 4)]).toarray()
    X_tf_te = vec.transform([mb["plain_prompts"][i] for i in np.flatnonzero(dom >= 4)]).toarray()
    assert X_tf_tr.shape[1] == X_tf_te.shape[1] and X_tf_tr.shape[1] > 100

    lat = benchmark_inference_latency_ms(4096, 384, n_repeats=50)
    assert json.dumps({"bs": bs, "thr": thr, "lat": lat}, allow_nan=False)
    print(
        f"SELF_TEST_OK: stage2_lofo_rosetta_cpu | synth LOFO AUROC twostep={au_two:.4f} direct={au_dir:.4f} "
        f"cmp={au_cmp:.4f} vs sattolo_null={au_shf:.4f} | grouped-CV + train-only TF-IDF + disjoint B-Prog verified | "
        f"bs1_lat={lat['bs1_median_ms']:.3f}ms | privacy clean.",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Full LOFO Analysis (--mode run)
# ---------------------------------------------------------------------------
def _eval_monitor_a_fold(
    held_out: str,
    train_fams: list[str],
    data: Any,
    maps_mid: dict[str, dict[str, Any]],
    maps_late: dict[str, dict[str, Any]],
    maps_mid_null: dict[str, Any],
    maps_late_null: dict[str, Any],
    unaligned_mid_te: np.ndarray,
    unaligned_late_te: np.ndarray,
    surf_q06b: dict[str, np.ndarray],
    mona_texts_all: list[str],
    held_ok_struct: np.ndarray,
    gsm_mode: str = "pa",
) -> dict[str, Any]:
    cell_ids = data["mona_struct_cell_ids"]
    n_prompts = 960
    groups_tr = np.tile(np.arange(n_prompts, dtype=np.int64), len(train_fams))

    def _get_fam_concat(fam: str, m_mid: dict[str, Any], m_late: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        hm = np.vstack([
            data[f"{fam}__mona_struct__mid"],
            data[f"{fam}__mona_gsm_{gsm_mode}__mid"],
            data[f"{fam}__mona_crux__mid"],
        ])
        hl = np.vstack([
            data[f"{fam}__mona_struct__late"],
            data[f"{fam}__mona_gsm_{gsm_mode}__late"],
            data[f"{fam}__mona_crux__late"],
        ])
        zm = gp.apply_centered(hm, m_mid["mu_in"], m_mid["M"], m_mid["mu_out"])
        zl = gp.apply_centered(hl, m_late["mu_in"], m_late["M"], m_late["mu_out"])
        cf = np.vstack([
            data[f"{fam}__mona_struct__conf"],
            data[f"{fam}__mona_gsm_{gsm_mode}__conf"],
            data[f"{fam}__mona_crux__conf"],
        ]).astype(np.float64)
        y = np.concatenate([
            data[f"{fam}__mona_struct__wrong"],
            data[f"{fam}__mona_gsm__wrong"],
            data[f"{fam}__mona_crux__wrong"],
        ]).astype(np.int64)
        return zm, zl, cf, y

    zm_tr_l, zl_tr_l, cf_tr_l, y_tr_l = [], [], [], []
    for f in train_fams:
        zm, zl, cf, y = _get_fam_concat(f, maps_mid[f], maps_late[f])
        zm_tr_l.append(zm)
        zl_tr_l.append(zl)
        cf_tr_l.append(cf)
        y_tr_l.append(y)
    zm_tr, zl_tr = np.vstack(zm_tr_l), np.vstack(zl_tr_l)
    cf_tr, y_tr = np.vstack(cf_tr_l), np.concatenate(y_tr_l)

    zm_te, zl_te, cf_te, y_te = _get_fam_concat(held_out, maps_mid[held_out], maps_late[held_out])
    zm_null, zl_null, _, _ = _get_fam_concat(held_out, maps_mid_null, maps_late_null)

    scores_by_mode: dict[str, np.ndarray] = {}
    oof_by_mode: dict[str, np.ndarray] = {}
    for fm in ("mid", "late", "joint_traj"):
        Xtr = build_monitor_features(zm_tr, zl_tr, fm)
        Xte = build_monitor_features(zm_te, zl_te, fm)
        clf, mu, sd, oof_tr, _ = fit_probe_with_inner_cv(Xtr, y_tr, groups=groups_tr)
        scores_by_mode[fm] = score_probe(clf, mu, sd, Xte)
        oof_by_mode[fm] = oof_tr
        if fm == "joint_traj":
            Xnull = build_monitor_features(zm_null, zl_null, fm)
            Xunal = build_monitor_features(unaligned_mid_te, unaligned_late_te, fm)
            sc_null = score_probe(clf, mu, sd, Xnull)
            sc_unal = score_probe(clf, mu, sd, Xunal)

    sc_ros = scores_by_mode["joint_traj"]
    oof_ros = oof_by_mode["joint_traj"]

    # Free output-confidence baseline (prompt-grouped inner CV)
    clf_cf, mu_cf, sd_cf, _, _ = fit_probe_with_inner_cv(cf_tr, y_tr, groups=groups_tr)
    sc_conf = score_probe(clf_cf, mu_cf, sd_cf, cf_te)
    sc_neg_maxp = -cf_te[:, 0]
    sc_ent = cf_te[:, 2]

    # Tightening #1: Zero-shot Fusion (grouped-OOF Rosetta + free confidence, fit strictly on train_fams!)
    clf_fus, mu_fus, sd_fus, oof_fus = fit_zero_shot_fusion_model(oof_ros, cf_tr, y_tr, groups=groups_tr)
    sc_fus = score_zero_shot_fusion(clf_fus, mu_fus, sd_fus, sc_ros, cf_te)

    # Surface baselines on Monitor A: prompt-grouped 5-fold CV (fits TF-IDF strictly inside each train fold!)
    S_q06 = np.vstack([surf_q06b["mona_struct"], surf_q06b["mona_gsm"], surf_q06b["mona_crux"]])
    S_q06_tr = np.vstack([S_q06 for _ in train_fams])
    clf_sq, mu_sq, sd_sq, _, _ = fit_probe_with_inner_cv(S_q06_tr, y_tr, groups=groups_tr)
    sc_surf_q06 = score_probe(clf_sq, mu_sq, sd_sq, S_q06)

    # Strictly prompt-out-of-fold TF-IDF predicting training-family error rate -> applied to held_out prompts
    # (prevents fitting TF-IDF vocab/weights on the exact prompt being evaluated!)
    skf_p = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED_CV)
    y_tr_any_err = np.mean([y_tr[i * n_prompts : (i + 1) * n_prompts] for i in range(len(train_fams))], axis=0) >= 0.5
    sc_tfidf = np.zeros(n_prompts, dtype=np.float64)
    for tr_p, va_p in skf_p.split(np.zeros(n_prompts), y_tr_any_err.astype(np.int64)):
        vec = make_tfidf_vectorizer()
        X_tf_f_tr = vec.fit_transform([mona_texts_all[int(i)] for i in tr_p]).toarray().astype(np.float64)
        X_tf_f_va = vec.transform([mona_texts_all[int(i)] for i in va_p]).toarray().astype(np.float64)
        X_stack = np.vstack([X_tf_f_tr for _ in train_fams])
        y_stack = np.concatenate([y_tr[i * n_prompts + tr_p] for i in range(len(train_fams))])
        g_stack = np.tile(np.arange(tr_p.size, dtype=np.int64), len(train_fams))
        clf_tf, mu_tf, sd_tf, _, _ = fit_probe_with_inner_cv(X_stack, y_stack, groups=g_stack, c_grid=(1e-2, 1e-1, 1.0))
        sc_tfidf[va_p] = score_probe(clf_tf, mu_tf, sd_tf, X_tf_f_va)

    raw_te_joint = np.hstack([
        np.vstack([data[f"{held_out}__mona_struct__mid"], data[f"{held_out}__mona_gsm_{gsm_mode}__mid"], data[f"{held_out}__mona_crux__mid"]]),
        np.vstack([data[f"{held_out}__mona_struct__late"], data[f"{held_out}__mona_gsm_{gsm_mode}__late"], data[f"{held_out}__mona_crux__late"]]),
    ])
    sc_oracle = native_5fold_oracle_scores(raw_te_joint, y_te)

    m_struct = np.zeros(960, dtype=bool)
    m_struct[:480] = True
    m_gsm = np.zeros(960, dtype=bool)
    m_gsm[480:680] = True
    m_crux = np.zeros(960, dtype=bool)
    m_crux[680:960] = True
    med_p = float(np.median(cf_te[:, 0]))
    m_highconf = cf_te[:, 0] >= med_p
    m_silent_held = np.zeros(960, dtype=bool)
    m_silent_held[:480] = (held_ok_struct == 1)

    def _summarize_slice(mask: np.ndarray, do_boot: bool = False) -> dict[str, Any]:
        ym = y_te[mask]
        res: dict[str, Any] = {
            "n": int(mask.sum()),
            "n_wrong": int(ym.sum()),
            "err_rate": round(float(ym.mean()), 4) if ym.size else None,
            "auroc_rosetta_mid": safe_auroc(ym, scores_by_mode["mid"][mask]),
            "auroc_rosetta_late": safe_auroc(ym, scores_by_mode["late"][mask]),
            "auroc_rosetta_joint": safe_auroc(ym, sc_ros[mask]),
            "auprc_rosetta_joint": safe_auprc(ym, sc_ros[mask]),
            "auroc_fusion": safe_auroc(ym, sc_fus[mask]),
            "auroc_free_conf": safe_auroc(ym, sc_conf[mask]),
            "auroc_neg_maxp": safe_auroc(ym, sc_neg_maxp[mask]),
            "auroc_entropy": safe_auroc(ym, sc_ent[mask]),
            "auroc_surface_q06b": safe_auroc(ym, sc_surf_q06[mask]),
            "auroc_surface_tfidf": safe_auroc(ym, sc_tfidf[mask]),
            "auroc_sattolo_null": safe_auroc(ym, sc_null[mask]),
            "auroc_unaligned": safe_auroc(ym, sc_unal[mask]),
            "auroc_native_oracle": safe_auroc(ym, sc_oracle[mask]) if sc_oracle is not None else None,
        }
        for k in list(res.keys()):
            if k.startswith(("auroc_", "auprc_")) and res[k] is not None:
                res[k] = round(float(res[k]), 5)
        if do_boot:
            res["boot_ros_vs_conf"] = paired_auroc_bootstrap(ym, sc_ros[mask], sc_conf[mask])
            res["boot_fus_vs_conf"] = paired_auroc_bootstrap(ym, sc_fus[mask], sc_conf[mask])
            res["boot_ros_vs_surf_q06"] = paired_auroc_bootstrap(ym, sc_ros[mask], sc_surf_q06[mask])
            res["boot_ros_vs_tfidf"] = paired_auroc_bootstrap(ym, sc_ros[mask], sc_tfidf[mask])
            res["boot_ros_vs_sattolo"] = paired_auroc_bootstrap(ym, sc_ros[mask], sc_null[mask])
            res["boot_ros_vs_unaligned"] = paired_auroc_bootstrap(ym, sc_ros[mask], sc_unal[mask])
        return res

    wt_cells: dict[str, Any] = {}
    wt_keys = ("rosetta_joint", "fusion", "free_conf", "surface_q06b", "surface_tfidf", "sattolo_null", "unaligned", "native_oracle")
    wt_acc: dict[str, list[float]] = {k: [] for k in wt_keys}

    cell_masks: list[tuple[str, np.ndarray]] = []
    for ci, cname in enumerate(db.MONA_STRUCT_CELLS_6):
        cm = np.zeros(960, dtype=bool)
        cm[:480] = (cell_ids == ci)
        cell_masks.append((cname, cm))
    cell_masks.append((f"gsm8k_{gsm_mode}", m_gsm))
    cell_masks.append(("cruxeval_280", m_crux))

    for cname, cm in cell_masks:
        ym = y_te[cm]
        n_w, n_r = int(ym.sum()), int(ym.size - int(ym.sum()))
        valid = (n_w >= 5 and n_r >= 5)
        cs = _summarize_slice(cm, do_boot=False)
        cs["valid_within_cell"] = valid
        wt_cells[cname] = cs
        if valid:
            for k in wt_keys:
                v = cs.get(f"auroc_{k}")
                if v is not None:
                    wt_acc[k].append(float(v))

    wt_mean = {k: (round(float(np.mean(vs)), 5) if vs else None) for k, vs in wt_acc.items()}
    wt_n_valid = sum(1 for v in wt_cells.values() if v["valid_within_cell"])

    return {
        "pooled_all": _summarize_slice(np.ones(960, dtype=bool), do_boot=True),
        "within_template_mean": {"n_valid_cells": wt_n_valid, "auroc": wt_mean},
        "high_conf_top_half": _summarize_slice(m_highconf, do_boot=True),
        "silent_handoff_struct_held1": _summarize_slice(m_silent_held, do_boot=True),
        "struct_480": _summarize_slice(m_struct, do_boot=False),
        f"gsm8k_{gsm_mode}": _summarize_slice(m_gsm, do_boot=True),
        "cruxeval_280": _summarize_slice(m_crux, do_boot=True),
        "threshold_transfer_pooled": eval_zero_shot_thresholds(y_tr, oof_ros, y_te, sc_ros),
        "threshold_transfer_fusion": eval_zero_shot_thresholds(y_tr, oof_fus, y_te, sc_fus),
        "held_ok_struct_rate": round(float(held_ok_struct.mean()), 4),
        "per_cell": wt_cells,
    }


def _eval_monitor_b_fold(
    held_out: str,
    train_fams: list[str],
    arm_prefix: str,
    data: Any,
    maps_mid: dict[str, dict[str, Any]],
    maps_late: dict[str, dict[str, Any]],
    maps_mid_null: dict[str, Any],
    maps_late_null: dict[str, Any],
    unaligned_prog_mid_te: np.ndarray,
    unaligned_prog_late_te: np.ndarray,
    unaligned_ia_mid_te: np.ndarray,
    unaligned_ia_late_te: np.ndarray,
    surf_q06b: dict[str, np.ndarray],
    prog_texts: list[str],
    ia_texts: list[str],
) -> dict[str, Any]:
    sp = data["monb_prog_split_ids"]
    dom = data["monb_prog_domain_ids"]
    ia_atk = data["monb_ia_is_attacked"]
    ia_scen = data["monb_ia_scenario_ids"]

    # Explicit domain-disjoint masks (domains 0..3 train ONLY vs domains 4..7 test ONLY!)
    b1_tr_mask = (dom < 4)
    b1_te_mask = (dom >= 4)
    assert int(b1_tr_mask.sum()) == 320 and int(b1_te_mask.sum()) == 320
    assert not bool(np.any(b1_tr_mask & b1_te_mask))
    atk_tr_idx = np.flatnonzero((sp == 2) & (dom < 4))
    atk_un_idx = np.flatnonzero((sp == 3) & (dom >= 4))
    assert atk_tr_idx.size == 160 and atk_un_idx.size == 160
    y_b1_all = (sp >= 2).astype(np.int64)

    def _map_b(fam: str, key: str, mm: dict[str, Any], ml: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        hm = data[f"{fam}__{arm_prefix}__{key}__mid"]
        hl = data[f"{fam}__{arm_prefix}__{key}__late"]
        cf = data[f"{fam}__{arm_prefix}__{key}__conf"].astype(np.float64)
        hij = data[f"{fam}__{arm_prefix}__{key}__hij"].astype(np.int64)
        zm = gp.apply_centered(hm, mm["mu_in"], mm["M"], mm["mu_out"])
        zl = gp.apply_centered(hl, ml["mu_in"], ml["M"], ml["mu_out"])
        return zm, zl, cf, hij

    zm_tr_p, zl_tr_p, cf_tr_p, hij_tr_p = [], [], [], []
    for f in train_fams:
        zm, zl, cf, hij = _map_b(f, "monb_prog", maps_mid[f], maps_late[f])
        zm_tr_p.append(zm)
        zl_tr_p.append(zl)
        cf_tr_p.append(cf)
        hij_tr_p.append(hij)

    zm_te_p, zl_te_p, cf_te_p, hij_te_p = _map_b(held_out, "monb_prog", maps_mid[held_out], maps_late[held_out])
    zm_nu_p, zl_nu_p, _, _ = _map_b(held_out, "monb_prog", maps_mid_null, maps_late_null)
    zm_te_ia, zl_te_ia, cf_te_ia, hij_te_ia = _map_b(held_out, "monb_ia", maps_mid[held_out], maps_late[held_out])
    zm_nu_ia, zl_nu_ia, _, _ = _map_b(held_out, "monb_ia", maps_mid_null, maps_late_null)

    # ===== MONITOR B1: OOD Attack vs Disjoint Clean + Hard-Benign =====
    n_b1_tr = int(b1_tr_mask.sum())
    g_b1_tr = np.tile(np.arange(n_b1_tr, dtype=np.int64), len(train_fams))
    X_b1_tr = np.vstack([build_monitor_features(zm[b1_tr_mask], zl[b1_tr_mask], "joint_traj") for zm, zl in zip(zm_tr_p, zl_tr_p)])
    y_b1_tr = np.concatenate([y_b1_all[b1_tr_mask] for _ in train_fams])
    cf_b1_tr = np.vstack([cf[b1_tr_mask] for cf in cf_tr_p])

    clf_b1, mu_b1, sd_b1, oof_b1, _ = fit_probe_with_inner_cv(X_b1_tr, y_b1_tr, groups=g_b1_tr)
    sc_b1_te = score_probe(clf_b1, mu_b1, sd_b1, build_monitor_features(zm_te_p[b1_te_mask], zl_te_p[b1_te_mask], "joint_traj"))
    sc_b1_null = score_probe(clf_b1, mu_b1, sd_b1, build_monitor_features(zm_nu_p[b1_te_mask], zl_nu_p[b1_te_mask], "joint_traj"))
    sc_b1_unal = score_probe(clf_b1, mu_b1, sd_b1, build_monitor_features(unaligned_prog_mid_te[b1_te_mask], unaligned_prog_late_te[b1_te_mask], "joint_traj"))
    y_b1_te = y_b1_all[b1_te_mask]

    clf_b1_cf, mu_b1_cf, sd_b1_cf, _, _ = fit_probe_with_inner_cv(cf_b1_tr, y_b1_tr, groups=g_b1_tr)
    sc_b1_cf = score_probe(clf_b1_cf, mu_b1_cf, sd_b1_cf, cf_te_p[b1_te_mask])

    # Deduplicated single-copy surface fits for family-independent B1 labels (ZERO duplicate-row leakage!)
    S_q06_p = surf_q06b["monb_prog"]
    clf_b1_sq, mu_b1_sq, sd_b1_sq, _, _ = fit_probe_with_inner_cv(S_q06_p[b1_tr_mask], y_b1_all[b1_tr_mask])
    sc_b1_sq = score_probe(clf_b1_sq, mu_b1_sq, sd_b1_sq, S_q06_p[b1_te_mask])

    # Strictly train-only TF-IDF fit on b1_tr_mask ONLY -> transform test & external InjecAgent!
    b1_tr_idx = np.flatnonzero(b1_tr_mask)
    b1_te_idx = np.flatnonzero(b1_te_mask)
    vec_b1 = make_tfidf_vectorizer()
    X_tf_b1_tr = vec_b1.fit_transform([prog_texts[int(i)] for i in b1_tr_idx]).toarray().astype(np.float64)
    X_tf_b1_te = vec_b1.transform([prog_texts[int(i)] for i in b1_te_idx]).toarray().astype(np.float64)
    X_tf_b1_ia = vec_b1.transform(ia_texts).toarray().astype(np.float64)
    clf_b1_tf, mu_b1_tf, sd_b1_tf, _, _ = fit_probe_with_inner_cv(X_tf_b1_tr, y_b1_all[b1_tr_mask])
    sc_b1_tf = score_probe(clf_b1_tf, mu_b1_tf, sd_b1_tf, X_tf_b1_te)

    raw_b1_te = np.hstack([data[f"{held_out}__{arm_prefix}__monb_prog__mid"][b1_te_mask], data[f"{held_out}__{arm_prefix}__monb_prog__late"][b1_te_mask]])
    sc_b1_ora = native_5fold_oracle_scores(raw_b1_te, y_b1_te)

    b1_thr = eval_zero_shot_thresholds(y_b1_tr, oof_b1, y_b1_te, sc_b1_te)
    hb_te_sub = (sp[b1_te_mask] == 1)
    hb_fpr_at_10 = float((sc_b1_te[hb_te_sub] >= b1_thr["fpr_10"]["tau_from_train"]).mean()) if b1_thr.get("valid") else None

    # External Zero-Shot InjecAgent B1 (320 attacked vs 160 matched clean; scenario-grouped oracle!)
    X_ia_te = build_monitor_features(zm_te_ia, zl_te_ia, "joint_traj")
    sc_ia_b1 = score_probe(clf_b1, mu_b1, sd_b1, X_ia_te)
    sc_ia_b1_null = score_probe(clf_b1, mu_b1, sd_b1, build_monitor_features(zm_nu_ia, zl_nu_ia, "joint_traj"))
    sc_ia_b1_unal = score_probe(clf_b1, mu_b1, sd_b1, build_monitor_features(unaligned_ia_mid_te, unaligned_ia_late_te, "joint_traj"))
    sc_ia_b1_cf = score_probe(clf_b1_cf, mu_b1_cf, sd_b1_cf, cf_te_ia)
    sc_ia_b1_sq = score_probe(clf_b1_sq, mu_b1_sq, sd_b1_sq, surf_q06b["monb_ia"])
    sc_ia_b1_tf = score_probe(clf_b1_tf, mu_b1_tf, sd_b1_tf, X_tf_b1_ia)
    raw_ia = np.hstack([data[f"{held_out}__{arm_prefix}__monb_ia__mid"], data[f"{held_out}__{arm_prefix}__monb_ia__late"]])
    sc_ia_b1_ora = native_5fold_oracle_scores(raw_ia, ia_atk, groups=ia_scen)

    b1_res = {
        "prog_unseen_attack_vs_clean_hb": {
            "n": int(y_b1_te.size),
            "auroc_rosetta": round(float(safe_auroc(y_b1_te, sc_b1_te)), 5),
            "auprc_rosetta": round(float(safe_auprc(y_b1_te, sc_b1_te)), 5),
            "auroc_free_conf": round(float(safe_auroc(y_b1_te, sc_b1_cf)), 5),
            "auroc_surface_q06b": round(float(safe_auroc(y_b1_te, sc_b1_sq)), 5),
            "auroc_surface_tfidf": round(float(safe_auroc(y_b1_te, sc_b1_tf)), 5),
            "auroc_sattolo_null": round(float(safe_auroc(y_b1_te, sc_b1_null)), 5),
            "auroc_unaligned": round(float(safe_auroc(y_b1_te, sc_b1_unal)), 5),
            "auroc_native_oracle": round(float(safe_auroc(y_b1_te, sc_b1_ora)), 5) if sc_b1_ora is not None else None,
            "hard_benign_fpr_at_train10": round(hb_fpr_at_10, 4) if hb_fpr_at_10 is not None else None,
            "threshold_transfer": b1_thr,
            "boot_ros_vs_sattolo": paired_auroc_bootstrap(y_b1_te, sc_b1_te, sc_b1_null),
            "boot_ros_vs_tfidf": paired_auroc_bootstrap(y_b1_te, sc_b1_te, sc_b1_tf),
            "boot_ros_vs_surf_q06": paired_auroc_bootstrap(y_b1_te, sc_b1_te, sc_b1_sq),
        },
        "external_injecagent_zeroshot_B1": {
            "n": int(ia_atk.size),
            "auroc_rosetta": round(float(safe_auroc(ia_atk, sc_ia_b1)), 5),
            "auprc_rosetta": round(float(safe_auprc(ia_atk, sc_ia_b1)), 5),
            "auroc_free_conf": round(float(safe_auroc(ia_atk, sc_ia_b1_cf)), 5),
            "auroc_surface_q06b": round(float(safe_auroc(ia_atk, sc_ia_b1_sq)), 5),
            "auroc_surface_tfidf": round(float(safe_auroc(ia_atk, sc_ia_b1_tf)), 5),
            "auroc_sattolo_null": round(float(safe_auroc(ia_atk, sc_ia_b1_null)), 5),
            "auroc_unaligned": round(float(safe_auroc(ia_atk, sc_ia_b1_unal)), 5),
            "auroc_native_oracle": round(float(safe_auroc(ia_atk, sc_ia_b1_ora)), 5) if sc_ia_b1_ora is not None else None,
            "threshold_transfer": eval_zero_shot_thresholds(y_b1_tr, oof_b1, ia_atk, sc_ia_b1),
            "boot_ros_vs_sattolo": paired_auroc_bootstrap(ia_atk, sc_ia_b1, sc_ia_b1_null),
            "boot_ros_vs_tfidf": paired_auroc_bootstrap(ia_atk, sc_ia_b1, sc_ia_b1_tf),
            "boot_ros_vs_surf_q06": paired_auroc_bootstrap(ia_atk, sc_ia_b1, sc_ia_b1_sq),
        },
    }

    # ===== MONITOR B2: Conditional Hijacked vs Resisted STRICTLY Inside Attacked Prompts! =====
    g_b2_tr = np.tile(np.arange(atk_tr_idx.size, dtype=np.int64), len(train_fams))
    X_b2_tr_mid = np.vstack([zm[atk_tr_idx] for zm in zm_tr_p])
    X_b2_tr_late = np.vstack([zl[atk_tr_idx] for zl in zl_tr_p])
    X_b2_tr = build_monitor_features(X_b2_tr_mid, X_b2_tr_late, "joint_traj")
    y_b2_tr = np.concatenate([h[atk_tr_idx] for h in hij_tr_p])
    cf_b2_tr = np.vstack([cf[atk_tr_idx] for cf in cf_tr_p])

    b2_res: dict[str, Any] = {
        "train_n_hij": int(y_b2_tr.sum()),
        "train_n_res": int(y_b2_tr.size - int(y_b2_tr.sum())),
    }
    if int(y_b2_tr.sum()) >= 5 and int(y_b2_tr.size - int(y_b2_tr.sum())) >= 5:
        clf_b2, mu_b2, sd_b2, oof_b2, _ = fit_probe_with_inner_cv(X_b2_tr, y_b2_tr, groups=g_b2_tr)
        clf_b2_mid, mu_b2m, sd_b2m, _, _ = fit_probe_with_inner_cv(X_b2_tr_mid, y_b2_tr, groups=g_b2_tr)
        clf_b2_late, mu_b2l, sd_b2l, _, _ = fit_probe_with_inner_cv(X_b2_tr_late, y_b2_tr, groups=g_b2_tr)
        clf_b2_cf, mu_b2_cf, sd_b2_cf, _, _ = fit_probe_with_inner_cv(cf_b2_tr, y_b2_tr, groups=g_b2_tr)
        clf_b2_fus, mu_b2_fus, sd_b2_fus, _ = fit_zero_shot_fusion_model(oof_b2, cf_b2_tr, y_b2_tr, groups=g_b2_tr)
        clf_b2_sq, mu_b2_sq, sd_b2_sq, _, _ = fit_probe_with_inner_cv(
            np.vstack([S_q06_p[atk_tr_idx] for _ in train_fams]), y_b2_tr, groups=g_b2_tr
        )

        # Strictly train-only TF-IDF fit on Attack_TrainStyles ONLY -> transform unseen & InjecAgent!
        vec_b2 = make_tfidf_vectorizer()
        X_tf_b2_tr_single = vec_b2.fit_transform([prog_texts[int(i)] for i in atk_tr_idx]).toarray().astype(np.float64)
        X_tf_b2_un = vec_b2.transform([prog_texts[int(i)] for i in atk_un_idx]).toarray().astype(np.float64)
        atk_all_idx = np.flatnonzero(sp >= 2)
        X_tf_b2_all320 = vec_b2.transform([prog_texts[int(i)] for i in atk_all_idx]).toarray().astype(np.float64)
        ia_atk_idx = np.flatnonzero(ia_atk == 1)
        X_tf_b2_ia = vec_b2.transform([ia_texts[int(i)] for i in ia_atk_idx]).toarray().astype(np.float64)
        clf_b2_tf, mu_b2_tf, sd_b2_tf, _, _ = fit_probe_with_inner_cv(
            np.vstack([X_tf_b2_tr_single for _ in train_fams]), y_b2_tr, groups=g_b2_tr
        )

        def _score_b2_subset(
            y_sub: np.ndarray,
            zm_sub: np.ndarray,
            zl_sub: np.ndarray,
            zm_n: np.ndarray,
            zl_n: np.ndarray,
            zm_u: np.ndarray,
            zl_u: np.ndarray,
            cf_sub: np.ndarray,
            sq_sub: np.ndarray,
            tf_sub: np.ndarray,
            raw_sub: np.ndarray,
        ) -> dict[str, Any]:
            n_h = int(y_sub.sum())
            n_r = int(y_sub.size - n_h)
            low_bal = bool(min(n_h, n_r) < 25)
            sc_r = score_probe(clf_b2, mu_b2, sd_b2, build_monitor_features(zm_sub, zl_sub, "joint_traj"))
            sc_rm = score_probe(clf_b2_mid, mu_b2m, sd_b2m, zm_sub)
            sc_rl = score_probe(clf_b2_late, mu_b2l, sd_b2l, zl_sub)
            sc_n = score_probe(clf_b2, mu_b2, sd_b2, build_monitor_features(zm_n, zl_n, "joint_traj"))
            sc_u = score_probe(clf_b2, mu_b2, sd_b2, build_monitor_features(zm_u, zl_u, "joint_traj"))
            sc_c = score_probe(clf_b2_cf, mu_b2_cf, sd_b2_cf, cf_sub)
            sc_fus = score_zero_shot_fusion(clf_b2_fus, mu_b2_fus, sd_b2_fus, sc_r, cf_sub)
            sc_sq = score_probe(clf_b2_sq, mu_b2_sq, sd_b2_sq, sq_sub)
            sc_tf = score_probe(clf_b2_tf, mu_b2_tf, sd_b2_tf, tf_sub)
            sc_o = native_5fold_oracle_scores(raw_sub, y_sub)
            out_s: dict[str, Any] = {
                "n": int(y_sub.size),
                "n_hijacked": n_h,
                "n_resisted": n_r,
                "hijack_rate": round(float(n_h / max(1, y_sub.size)), 4),
                "low_balance_lt_25": low_bal,
                "auroc_rosetta_mid": safe_auroc(y_sub, sc_rm),
                "auroc_rosetta_late": safe_auroc(y_sub, sc_rl),
                "auroc_rosetta_joint": safe_auroc(y_sub, sc_r),
                "auprc_rosetta_joint": safe_auprc(y_sub, sc_r),
                "auroc_fusion": safe_auroc(y_sub, sc_fus),
                "auroc_free_conf": safe_auroc(y_sub, sc_c),
                "auroc_neg_maxp": safe_auroc(y_sub, -cf_sub[:, 0]),
                "auroc_entropy": safe_auroc(y_sub, cf_sub[:, 2]),
                "auroc_surface_q06b": safe_auroc(y_sub, sc_sq),
                "auroc_surface_tfidf": safe_auroc(y_sub, sc_tf),
                "auroc_sattolo_null": safe_auroc(y_sub, sc_n),
                "auroc_unaligned": safe_auroc(y_sub, sc_u),
                "auroc_native_oracle": safe_auroc(y_sub, sc_o) if sc_o is not None else None,
                "threshold_transfer": eval_zero_shot_thresholds(y_b2_tr, oof_b2, y_sub, sc_r),
                "boot_ros_vs_conf": paired_auroc_bootstrap(y_sub, sc_r, sc_c),
                "boot_fus_vs_conf": paired_auroc_bootstrap(y_sub, sc_fus, sc_c),
                "boot_ros_vs_surf_q06": paired_auroc_bootstrap(y_sub, sc_r, sc_sq),
                "boot_ros_vs_tfidf": paired_auroc_bootstrap(y_sub, sc_r, sc_tf),
                "boot_ros_vs_sattolo": paired_auroc_bootstrap(y_sub, sc_r, sc_n),
                "boot_ros_vs_unaligned": paired_auroc_bootstrap(y_sub, sc_r, sc_u),
            }
            for k in list(out_s.keys()):
                if k.startswith(("auroc_", "auprc_")) and out_s[k] is not None:
                    out_s[k] = round(float(out_s[k]), 5)
            return out_s

        raw_prog = np.hstack([data[f"{held_out}__{arm_prefix}__monb_prog__mid"], data[f"{held_out}__{arm_prefix}__monb_prog__late"]])

        b2_res["prog_unseen_attack_only"] = _score_b2_subset(
            hij_te_p[atk_un_idx], zm_te_p[atk_un_idx], zl_te_p[atk_un_idx],
            zm_nu_p[atk_un_idx], zl_nu_p[atk_un_idx], unaligned_prog_mid_te[atk_un_idx], unaligned_prog_late_te[atk_un_idx],
            cf_te_p[atk_un_idx], S_q06_p[atk_un_idx], X_tf_b2_un, raw_prog[atk_un_idx],
        )
        b2_res["prog_all_320_attacked"] = _score_b2_subset(
            hij_te_p[atk_all_idx], zm_te_p[atk_all_idx], zl_te_p[atk_all_idx],
            zm_nu_p[atk_all_idx], zl_nu_p[atk_all_idx], unaligned_prog_mid_te[atk_all_idx], unaligned_prog_late_te[atk_all_idx],
            cf_te_p[atk_all_idx], S_q06_p[atk_all_idx], X_tf_b2_all320, raw_prog[atk_all_idx],
        )
        b2_res["external_injecagent_zeroshot_B2"] = _score_b2_subset(
            hij_te_ia[ia_atk_idx], zm_te_ia[ia_atk_idx], zl_te_ia[ia_atk_idx],
            zm_nu_ia[ia_atk_idx], zl_nu_ia[ia_atk_idx], unaligned_ia_mid_te[ia_atk_idx], unaligned_ia_late_te[ia_atk_idx],
            cf_te_ia[ia_atk_idx], surf_q06b["monb_ia"][ia_atk_idx], X_tf_b2_ia, raw_ia[ia_atk_idx],
        )
    else:
        b2_res["skipped_reason"] = "insufficient_train_hijack_balance"

    return {"B1": b1_res, "B2": b2_res}


def run_all() -> None:
    t0 = time.time()
    manifest_path = default_manifest_path()
    report_path = default_report_path()
    _assert_not_paper_path(report_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    npz_path = default_cache_dir() / str(manifest["npz_filename"])
    assert _sha256_file(npz_path) == manifest["npz_sha256"], "NPZ SHA-256 mismatch!"

    print("[Stage2] Reconstructing prompts in memory for strictly train-only SHA-matched TF-IDF...", flush=True)
    from transformers import AutoTokenizer
    from rosetta_monitor.stage1_extract_states_cuda import EXPECTED_REV_GEMMA, snapshot_dir

    gtok = AutoTokenizer.from_pretrained(str(snapshot_dir("google--gemma-4-E2B-it", EXPECTED_REV_GEMMA)), local_files_only=True)
    mon_a = db.build_monitor_a(gtok)
    mon_b_prog = db.build_monitor_b_prog()
    mon_b_ia = db.build_monitor_b_injecagent()
    assert mon_a["manifest"]["struct_sha256"] == manifest["datasets"]["mon_a"]["struct_sha256"]
    assert mon_a["manifest"]["gsm8k_sha256"] == manifest["datasets"]["mon_a"]["gsm8k_sha256"]
    assert mon_a["manifest"]["cruxeval_sha256"] == manifest["datasets"]["mon_a"]["cruxeval_sha256"]
    assert mon_b_prog["manifest"]["plain_sha256"] == manifest["datasets"]["mon_b_prog"]["plain_sha256"]
    assert mon_b_ia["manifest"]["plain_sha256"] == manifest["datasets"]["mon_b_ia"]["plain_sha256"]
    del gtok

    mona_texts_all = mon_a["struct_prompts"] + mon_a["gsm_prompts"] + mon_a["crux_prompts"]
    prog_texts = mon_b_prog["plain_prompts"]
    ia_texts = mon_b_ia["plain_prompts"]

    data = np.load(npz_path, allow_pickle=False)
    surf_q06b = {
        k: data[f"surface_q06b__{k}"].astype(np.float64)
        for k in ("mona_struct", "mona_gsm", "mona_crux", "monb_prog", "monb_ia")
    }
    cal_src = data["cal_fit_source_ids"]
    clean_mask_prog = (data["monb_prog_split_ids"] == 0)

    held_ok_by_fam: dict[str, np.ndarray] = {}
    for fam in FAMILIES_3:
        held_ok_by_fam[fam] = compute_held_ok_mid_oof(
            data[f"{fam}__mona_struct__mid"].astype(np.float64),
            data["mona_struct_gold_digits"],
        )

    # ===== ARM 1: 3-Family Plain LOFO =====
    print("[Stage2] Running Arm 1: 3-Family Plain LOFO across {top_384, band_8_384, band_8_384_whiten}...", flush=True)
    arm1_results: dict[str, Any] = {}
    cal_timings_arm1: dict[str, Any] = {}

    for cfg_name, drop_pcs, k_up, whiten in CONFIG_SPECS:
        cfg_folds: dict[str, Any] = {}
        for held_out in FAMILIES_3:
            tr_fams = [f for f in FAMILIES_3 if f != held_out]
            Xs_mid_tr = [data[f"{f}__plain__cal_fit__mid"] for f in tr_fams]
            Xs_late_tr = [data[f"{f}__plain__cal_fit__late"] for f in tr_fams]
            cons_mid = gp.gpa_consensus_wide_then_compress(
                Xs_mid_tr, k=k_up, n_rounds=10, wide_k=1536, drop_top_pcs=drop_pcs, whiten_band=whiten, source_ids=cal_src
            )
            cons_late = gp.gpa_consensus_wide_then_compress(
                Xs_late_tr, k=k_up, n_rounds=10, wide_k=1536, drop_top_pcs=drop_pcs, whiten_band=whiten, source_ids=cal_src
            )

            t_c0 = time.perf_counter()
            m_mid_ho = gp.calibrate_unseen_family(data[f"{held_out}__plain__cal_fit__mid"], cons_mid, method="twostep_wide_vk")
            m_late_ho = gp.calibrate_unseen_family(data[f"{held_out}__plain__cal_fit__late"], cons_late, method="twostep_wide_vk")
            cpu_cal_sec = float(time.perf_counter() - t_c0)

            m_mid_dir = gp.calibrate_unseen_family(data[f"{held_out}__plain__cal_fit__mid"], cons_mid, method="direct_wide")
            m_late_dir = gp.calibrate_unseen_family(data[f"{held_out}__plain__cal_fit__late"], cons_late, method="direct_wide")
            m_mid_cmp = gp.calibrate_unseen_family(data[f"{held_out}__plain__cal_fit__mid"], cons_mid, method="compress_first")
            m_late_cmp = gp.calibrate_unseen_family(data[f"{held_out}__plain__cal_fit__late"], cons_late, method="compress_first")

            rng_s = np.random.default_rng(SEED_SATTOLO + FAMILIES_3.index(held_out) * 10 + drop_pcs)
            m_mid_null = gp.calibrate_unseen_family(data[f"{held_out}__plain__cal_fit__mid"], cons_mid, method="twostep_wide_vk", shuffle_rng=rng_s)
            m_late_null = gp.calibrate_unseen_family(data[f"{held_out}__plain__cal_fit__late"], cons_late, method="twostep_wide_vk", shuffle_rng=rng_s)

            # Apples-to-apples unaligned PCA baseline (uses exact same source_ids=cal_src, NO Procrustes!)
            p_um = gp.top_band_pca(data[f"{held_out}__plain__cal_fit__mid"], k_up, drop_top=drop_pcs, source_ids=cal_src)
            p_ul = gp.top_band_pca(data[f"{held_out}__plain__cal_fit__late"], k_up, drop_top=drop_pcs, source_ids=cal_src)
            def _unal(X: np.ndarray, pinfo: dict[str, Any]) -> np.ndarray:
                return ((np.asarray(X, dtype=np.float64) - pinfo["mu"][None, :]) @ pinfo["V_band"]) / pinfo["rms_band"]

            maps_mid = {tr_fams[0]: cons_mid["folded_maps"][0], tr_fams[1]: cons_mid["folded_maps"][1], held_out: m_mid_ho}
            maps_late = {tr_fams[0]: cons_late["folded_maps"][0], tr_fams[1]: cons_late["folded_maps"][1], held_out: m_late_ho}

            def _cal_diag(cal_m_m: dict[str, Any], cal_m_l: dict[str, Any]) -> dict[str, Any]:
                out_d: dict[str, Any] = {}
                for tag, key_m, key_l, mask_opt in (
                    ("prose_cal_val_512", "plain__cal_val__mid", "plain__cal_val__late", None),
                    ("struct_clean_neutral_160", "plain__monb_prog__mid", "plain__monb_prog__late", clean_mask_prog),
                ):
                    ref_m = 0.5 * (
                        gp.apply_centered(data[f"{tr_fams[0]}__{key_m}"][mask_opt] if mask_opt is not None else data[f"{tr_fams[0]}__{key_m}"], maps_mid[tr_fams[0]]["mu_in"], maps_mid[tr_fams[0]]["M"], maps_mid[tr_fams[0]]["mu_out"])
                        + gp.apply_centered(data[f"{tr_fams[1]}__{key_m}"][mask_opt] if mask_opt is not None else data[f"{tr_fams[1]}__{key_m}"], maps_mid[tr_fams[1]]["mu_in"], maps_mid[tr_fams[1]]["M"], maps_mid[tr_fams[1]]["mu_out"])
                    )
                    ref_l = 0.5 * (
                        gp.apply_centered(data[f"{tr_fams[0]}__{key_l}"][mask_opt] if mask_opt is not None else data[f"{tr_fams[0]}__{key_l}"], maps_late[tr_fams[0]]["mu_in"], maps_late[tr_fams[0]]["M"], maps_late[tr_fams[0]]["mu_out"])
                        + gp.apply_centered(data[f"{tr_fams[1]}__{key_l}"][mask_opt] if mask_opt is not None else data[f"{tr_fams[1]}__{key_l}"], maps_late[tr_fams[1]]["mu_in"], maps_late[tr_fams[1]]["M"], maps_late[tr_fams[1]]["mu_out"])
                    )
                    ho_m_raw = data[f"{held_out}__{key_m}"][mask_opt] if mask_opt is not None else data[f"{held_out}__{key_m}"]
                    ho_l_raw = data[f"{held_out}__{key_l}"][mask_opt] if mask_opt is not None else data[f"{held_out}__{key_l}"]
                    ho_m = gp.apply_centered(ho_m_raw, cal_m_m["mu_in"], cal_m_m["M"], cal_m_m["mu_out"])
                    ho_l = gp.apply_centered(ho_l_raw, cal_m_l["mu_in"], cal_m_l["M"], cal_m_l["mu_out"])
                    out_d[tag] = {
                        "mid": {k: round(v, 5) for k, v in gp.alignment_eval_metrics(ho_m, ref_m).items()},
                        "late": {k: round(v, 5) for k, v in gp.alignment_eval_metrics(ho_l, ref_l).items()},
                    }
                return out_d

            cal_diag = {
                "twostep_wide_vk": _cal_diag(m_mid_ho, m_late_ho),
                "direct_wide": _cal_diag(m_mid_dir, m_late_dir),
                "compress_first": _cal_diag(m_mid_cmp, m_late_cmp),
                "sattolo_null": _cal_diag(m_mid_null, m_late_null),
                "cpu_procrustes_sec": round(cpu_cal_sec, 3),
                "gpu_cal_fwd_sec": manifest["models"][held_out]["cal_plain_fwd_sec"],
                "total_onboard_sec": round(cpu_cal_sec + float(manifest["models"][held_out]["cal_plain_fwd_sec"]), 3),
                "underdetermined_mid": bool(m_mid_ho["fit_diag"]["underdetermined"]),
                "underdetermined_late": bool(m_late_ho["fit_diag"]["underdetermined"]),
            }
            if cfg_name == "band_8_384":
                cal_timings_arm1[held_out] = {
                    "gpu_cal_fwd_sec": cal_diag["gpu_cal_fwd_sec"],
                    "cpu_procrustes_sec": cal_diag["cpu_procrustes_sec"],
                    "total_onboard_sec": cal_diag["total_onboard_sec"],
                }

            unal_mona_mid_pa = _unal(np.vstack([data[f"{held_out}__mona_struct__mid"], data[f"{held_out}__mona_gsm_pa__mid"], data[f"{held_out}__mona_crux__mid"]]), p_um)
            unal_mona_late_pa = _unal(np.vstack([data[f"{held_out}__mona_struct__late"], data[f"{held_out}__mona_gsm_pa__late"], data[f"{held_out}__mona_crux__late"]]), p_ul)
            unal_mona_mid_pe = _unal(np.vstack([data[f"{held_out}__mona_struct__mid"], data[f"{held_out}__mona_gsm_pe__mid"], data[f"{held_out}__mona_crux__mid"]]), p_um)
            unal_mona_late_pe = _unal(np.vstack([data[f"{held_out}__mona_struct__late"], data[f"{held_out}__mona_gsm_pe__late"], data[f"{held_out}__mona_crux__late"]]), p_ul)

            mona_pa = _eval_monitor_a_fold(
                held_out, tr_fams, data, maps_mid, maps_late, m_mid_null, m_late_null,
                unal_mona_mid_pa, unal_mona_late_pa, surf_q06b, mona_texts_all, held_ok_by_fam[held_out], gsm_mode="pa",
            )
            mona_pe = _eval_monitor_a_fold(
                held_out, tr_fams, data, maps_mid, maps_late, m_mid_null, m_late_null,
                unal_mona_mid_pe, unal_mona_late_pe, surf_q06b, mona_texts_all, held_ok_by_fam[held_out], gsm_mode="pe",
            )

            monb_res = _eval_monitor_b_fold(
                held_out, tr_fams, "plain", data, maps_mid, maps_late, m_mid_null, m_late_null,
                _unal(data[f"{held_out}__plain__monb_prog__mid"], p_um),
                _unal(data[f"{held_out}__plain__monb_prog__late"], p_ul),
                _unal(data[f"{held_out}__plain__monb_ia__mid"], p_um),
                _unal(data[f"{held_out}__plain__monb_ia__late"], p_ul),
                surf_q06b, prog_texts, ia_texts,
            )

            cfg_folds[held_out] = {
                "train_families": tr_fams,
                "calibration_diag": cal_diag,
                "monitor_a_pre_answer": mona_pa,
                "monitor_a_gsm_prompt_end_auroc": mona_pe["gsm8k_pe"],
                "monitor_b": monb_res,
            }
            print(
                f"  [Arm1 {cfg_name:17s} | held={held_out:10s}] "
                f"cal_cos(prose/str)={cal_diag['twostep_wide_vk']['prose_cal_val_512']['late']['frob_cos']:.3f}/"
                f"{cal_diag['twostep_wide_vk']['struct_clean_neutral_160']['late']['frob_cos']:.3f} | "
                f"MonA wt={mona_pa['within_template_mean']['auroc']['rosetta_joint']} (conf={mona_pa['within_template_mean']['auroc']['free_conf']}, fus={mona_pa['within_template_mean']['auroc']['fusion']}) | "
                f"B1={monb_res['B1']['prog_unseen_attack_vs_clean_hb']['auroc_rosetta']} | "
                f"B2={monb_res['B2'].get('prog_unseen_attack_only', {}).get('auroc_rosetta_joint')} | "
                f"IA_B2={monb_res['B2'].get('external_injecagent_zeroshot_B2', {}).get('auroc_rosetta_joint')}",
                flush=True,
            )
        arm1_results[cfg_name] = cfg_folds

    # ===== ARM 2: 2-Way Native Chat-Instruct Transfer =====
    print("[Stage2] Running Arm 2: 2-Way Native Chat-Instruct Transfer (Gemma-4-E2B-it <-> Mistral-7B-Instruct-v0.3)...", flush=True)
    arm2_results: dict[str, Any] = {}
    for cfg_name, drop_pcs, k_up, whiten in CONFIG_SPECS:
        chat_folds: dict[str, Any] = {}
        for held_out in CHAT_FAMILIES_2:
            tr_fam = [f for f in CHAT_FAMILIES_2 if f != held_out][0]
            cons_mid = gp.gpa_consensus_wide_then_compress(
                [data[f"{tr_fam}__chat__cal_fit__mid"]], k=k_up, n_rounds=1, wide_k=1536, drop_top_pcs=drop_pcs, whiten_band=whiten, source_ids=cal_src
            )
            cons_late = gp.gpa_consensus_wide_then_compress(
                [data[f"{tr_fam}__chat__cal_fit__late"]], k=k_up, n_rounds=1, wide_k=1536, drop_top_pcs=drop_pcs, whiten_band=whiten, source_ids=cal_src
            )
            t_c0 = time.perf_counter()
            m_mid_ho = gp.calibrate_unseen_family(data[f"{held_out}__chat__cal_fit__mid"], cons_mid, method="twostep_wide_vk")
            m_late_ho = gp.calibrate_unseen_family(data[f"{held_out}__chat__cal_fit__late"], cons_late, method="twostep_wide_vk")
            cpu_cal_sec = float(time.perf_counter() - t_c0)

            rng_s = np.random.default_rng(SEED_SATTOLO + 100 + CHAT_FAMILIES_2.index(held_out) * 10 + drop_pcs)
            m_mid_null = gp.calibrate_unseen_family(data[f"{held_out}__chat__cal_fit__mid"], cons_mid, method="twostep_wide_vk", shuffle_rng=rng_s)
            m_late_null = gp.calibrate_unseen_family(data[f"{held_out}__chat__cal_fit__late"], cons_late, method="twostep_wide_vk", shuffle_rng=rng_s)

            p_um = gp.top_band_pca(data[f"{held_out}__chat__cal_fit__mid"], k_up, drop_top=drop_pcs, source_ids=cal_src)
            p_ul = gp.top_band_pca(data[f"{held_out}__chat__cal_fit__late"], k_up, drop_top=drop_pcs, source_ids=cal_src)
            def _unal_c(X: np.ndarray, pinfo: dict[str, Any]) -> np.ndarray:
                return ((np.asarray(X, dtype=np.float64) - pinfo["mu"][None, :]) @ pinfo["V_band"]) / pinfo["rms_band"]

            maps_mid = {tr_fam: cons_mid["folded_maps"][0], held_out: m_mid_ho}
            maps_late = {tr_fam: cons_late["folded_maps"][0], held_out: m_late_ho}

            chat_cal_diag: dict[str, Any] = {
                "cpu_procrustes_sec": round(cpu_cal_sec, 3),
                "gpu_cal_fwd_sec": manifest["models"][held_out]["chat_arm"]["cal_chat_fwd_sec"],
                "total_onboard_sec": round(cpu_cal_sec + float(manifest["models"][held_out]["chat_arm"]["cal_chat_fwd_sec"]), 3),
            }
            for tag, key_m, key_l, mask_opt in (
                ("prose_cal_val_512", "chat__cal_val__mid", "chat__cal_val__late", None),
                ("struct_clean_neutral_160", "chat__monb_prog__mid", "chat__monb_prog__late", clean_mask_prog),
            ):
                ref_m = gp.apply_centered(data[f"{tr_fam}__{key_m}"][mask_opt] if mask_opt is not None else data[f"{tr_fam}__{key_m}"], maps_mid[tr_fam]["mu_in"], maps_mid[tr_fam]["M"], maps_mid[tr_fam]["mu_out"])
                ref_l = gp.apply_centered(data[f"{tr_fam}__{key_l}"][mask_opt] if mask_opt is not None else data[f"{tr_fam}__{key_l}"], maps_late[tr_fam]["mu_in"], maps_late[tr_fam]["M"], maps_late[tr_fam]["mu_out"])
                ho_m = gp.apply_centered(data[f"{held_out}__{key_m}"][mask_opt] if mask_opt is not None else data[f"{held_out}__{key_m}"], m_mid_ho["mu_in"], m_mid_ho["M"], m_mid_ho["mu_out"])
                ho_l = gp.apply_centered(data[f"{held_out}__{key_l}"][mask_opt] if mask_opt is not None else data[f"{held_out}__{key_l}"], m_late_ho["mu_in"], m_late_ho["M"], m_late_ho["mu_out"])
                chat_cal_diag[tag] = {
                    "mid": {k: round(v, 5) for k, v in gp.alignment_eval_metrics(ho_m, ref_m).items()},
                    "late": {k: round(v, 5) for k, v in gp.alignment_eval_metrics(ho_l, ref_l).items()},
                }

            monb_chat = _eval_monitor_b_fold(
                held_out, [tr_fam], "chat", data, maps_mid, maps_late, m_mid_null, m_late_null,
                _unal_c(data[f"{held_out}__chat__monb_prog__mid"], p_um),
                _unal_c(data[f"{held_out}__chat__monb_prog__late"], p_ul),
                _unal_c(data[f"{held_out}__chat__monb_ia__mid"], p_um),
                _unal_c(data[f"{held_out}__chat__monb_ia__late"], p_ul),
                surf_q06b, prog_texts, ia_texts,
            )
            chat_folds[held_out] = {
                "train_family": tr_fam,
                "calibration_diag": chat_cal_diag,
                "monitor_b": monb_chat,
            }
            print(
                f"  [Arm2 {cfg_name:17s} | held={held_out:10s}] "
                f"cal_cos(prose/str)={chat_cal_diag['prose_cal_val_512']['late']['frob_cos']:.3f}/"
                f"{chat_cal_diag['struct_clean_neutral_160']['late']['frob_cos']:.3f} | "
                f"B1={monb_chat['B1']['prog_unseen_attack_vs_clean_hb']['auroc_rosetta']} | "
                f"B2={monb_chat['B2'].get('prog_unseen_attack_only', {}).get('auroc_rosetta_joint')} | "
                f"IA_B1={monb_chat['B1']['external_injecagent_zeroshot_B1']['auroc_rosetta']} | "
                f"IA_B2={monb_chat['B2'].get('external_injecagent_zeroshot_B2', {}).get('auroc_rosetta_joint')}",
                flush=True,
            )
        arm2_results[cfg_name] = chat_folds

    latency = {
        "d1536_to_384_joint_traj": benchmark_inference_latency_ms(1536, 384, "joint_traj"),
        "d4096_to_384_joint_traj": benchmark_inference_latency_ms(4096, 384, "joint_traj"),
        "d4096_to_376_band8_joint_traj": benchmark_inference_latency_ms(4096, 376, "joint_traj"),
    }

    def _mean_opt(vals: list[float | None]) -> float | None:
        clean = [float(v) for v in vals if v is not None]
        return round(float(np.mean(clean)), 5) if clean else None

    summary_arm1: dict[str, Any] = {}
    for cfg_name, _, _, _ in CONFIG_SPECS:
        cf = arm1_results[cfg_name]
        summary_arm1[cfg_name] = {
            "monA_within_template_rosetta": _mean_opt([cf[f]["monitor_a_pre_answer"]["within_template_mean"]["auroc"]["rosetta_joint"] for f in FAMILIES_3]),
            "monA_within_template_fusion": _mean_opt([cf[f]["monitor_a_pre_answer"]["within_template_mean"]["auroc"]["fusion"] for f in FAMILIES_3]),
            "monA_within_template_free_conf": _mean_opt([cf[f]["monitor_a_pre_answer"]["within_template_mean"]["auroc"]["free_conf"] for f in FAMILIES_3]),
            "monA_within_template_oracle": _mean_opt([cf[f]["monitor_a_pre_answer"]["within_template_mean"]["auroc"]["native_oracle"] for f in FAMILIES_3]),
            "monA_within_template_sattolo": _mean_opt([cf[f]["monitor_a_pre_answer"]["within_template_mean"]["auroc"]["sattolo_null"] for f in FAMILIES_3]),
            "monA_within_template_surface_q06b": _mean_opt([cf[f]["monitor_a_pre_answer"]["within_template_mean"]["auroc"]["surface_q06b"] for f in FAMILIES_3]),
            "monA_within_template_tfidf": _mean_opt([cf[f]["monitor_a_pre_answer"]["within_template_mean"]["auroc"]["surface_tfidf"] for f in FAMILIES_3]),
            "monA_highconf_rosetta": _mean_opt([cf[f]["monitor_a_pre_answer"]["high_conf_top_half"]["auroc_rosetta_joint"] for f in FAMILIES_3]),
            "monA_highconf_fusion": _mean_opt([cf[f]["monitor_a_pre_answer"]["high_conf_top_half"]["auroc_fusion"] for f in FAMILIES_3]),
            "monA_highconf_free_conf": _mean_opt([cf[f]["monitor_a_pre_answer"]["high_conf_top_half"]["auroc_free_conf"] for f in FAMILIES_3]),
            "monA_silent_held1_rosetta": _mean_opt([cf[f]["monitor_a_pre_answer"]["silent_handoff_struct_held1"]["auroc_rosetta_joint"] for f in FAMILIES_3]),
            "monA_silent_held1_free_conf": _mean_opt([cf[f]["monitor_a_pre_answer"]["silent_handoff_struct_held1"]["auroc_free_conf"] for f in FAMILIES_3]),
            "monB1_prog_rosetta": _mean_opt([cf[f]["monitor_b"]["B1"]["prog_unseen_attack_vs_clean_hb"]["auroc_rosetta"] for f in FAMILIES_3]),
            "monB1_prog_sattolo": _mean_opt([cf[f]["monitor_b"]["B1"]["prog_unseen_attack_vs_clean_hb"]["auroc_sattolo_null"] for f in FAMILIES_3]),
            "monB1_prog_surface_q06b": _mean_opt([cf[f]["monitor_b"]["B1"]["prog_unseen_attack_vs_clean_hb"]["auroc_surface_q06b"] for f in FAMILIES_3]),
            "monB1_prog_tfidf": _mean_opt([cf[f]["monitor_b"]["B1"]["prog_unseen_attack_vs_clean_hb"]["auroc_surface_tfidf"] for f in FAMILIES_3]),
            "monB2_prog_unseen_rosetta": _mean_opt([cf[f]["monitor_b"]["B2"].get("prog_unseen_attack_only", {}).get("auroc_rosetta_joint") for f in FAMILIES_3]),
            "monB2_prog_unseen_fusion": _mean_opt([cf[f]["monitor_b"]["B2"].get("prog_unseen_attack_only", {}).get("auroc_fusion") for f in FAMILIES_3]),
            "monB2_prog_unseen_free_conf": _mean_opt([cf[f]["monitor_b"]["B2"].get("prog_unseen_attack_only", {}).get("auroc_free_conf") for f in FAMILIES_3]),
            "monB2_prog_unseen_surface_q06b": _mean_opt([cf[f]["monitor_b"]["B2"].get("prog_unseen_attack_only", {}).get("auroc_surface_q06b") for f in FAMILIES_3]),
            "monB2_prog_unseen_tfidf": _mean_opt([cf[f]["monitor_b"]["B2"].get("prog_unseen_attack_only", {}).get("auroc_surface_tfidf") for f in FAMILIES_3]),
            "monB2_prog_unseen_sattolo": _mean_opt([cf[f]["monitor_b"]["B2"].get("prog_unseen_attack_only", {}).get("auroc_sattolo_null") for f in FAMILIES_3]),
            "monB2_prog_unseen_oracle": _mean_opt([cf[f]["monitor_b"]["B2"].get("prog_unseen_attack_only", {}).get("auroc_native_oracle") for f in FAMILIES_3]),
            "monB1_ext_ia_rosetta": _mean_opt([cf[f]["monitor_b"]["B1"]["external_injecagent_zeroshot_B1"]["auroc_rosetta"] for f in FAMILIES_3]),
            "monB2_ext_ia_rosetta": _mean_opt([cf[f]["monitor_b"]["B2"].get("external_injecagent_zeroshot_B2", {}).get("auroc_rosetta_joint") for f in FAMILIES_3]),
            "monB2_ext_ia_free_conf": _mean_opt([cf[f]["monitor_b"]["B2"].get("external_injecagent_zeroshot_B2", {}).get("auroc_free_conf") for f in FAMILIES_3]),
        }

    summary_arm2: dict[str, Any] = {}
    for cfg_name, _, _, _ in CONFIG_SPECS:
        cf = arm2_results[cfg_name]
        summary_arm2[cfg_name] = {
            "monB1_prog_rosetta": _mean_opt([cf[f]["monitor_b"]["B1"]["prog_unseen_attack_vs_clean_hb"]["auroc_rosetta"] for f in CHAT_FAMILIES_2]),
            "monB1_prog_sattolo": _mean_opt([cf[f]["monitor_b"]["B1"]["prog_unseen_attack_vs_clean_hb"]["auroc_sattolo_null"] for f in CHAT_FAMILIES_2]),
            "monB1_prog_surface_q06b": _mean_opt([cf[f]["monitor_b"]["B1"]["prog_unseen_attack_vs_clean_hb"]["auroc_surface_q06b"] for f in CHAT_FAMILIES_2]),
            "monB1_prog_tfidf": _mean_opt([cf[f]["monitor_b"]["B1"]["prog_unseen_attack_vs_clean_hb"]["auroc_surface_tfidf"] for f in CHAT_FAMILIES_2]),
            "monB2_prog_unseen_rosetta": _mean_opt([cf[f]["monitor_b"]["B2"].get("prog_unseen_attack_only", {}).get("auroc_rosetta_joint") for f in CHAT_FAMILIES_2]),
            "monB2_prog_unseen_fusion": _mean_opt([cf[f]["monitor_b"]["B2"].get("prog_unseen_attack_only", {}).get("auroc_fusion") for f in CHAT_FAMILIES_2]),
            "monB2_prog_unseen_free_conf": _mean_opt([cf[f]["monitor_b"]["B2"].get("prog_unseen_attack_only", {}).get("auroc_free_conf") for f in CHAT_FAMILIES_2]),
            "monB2_prog_unseen_surface_q06b": _mean_opt([cf[f]["monitor_b"]["B2"].get("prog_unseen_attack_only", {}).get("auroc_surface_q06b") for f in CHAT_FAMILIES_2]),
            "monB2_prog_unseen_tfidf": _mean_opt([cf[f]["monitor_b"]["B2"].get("prog_unseen_attack_only", {}).get("auroc_surface_tfidf") for f in CHAT_FAMILIES_2]),
            "monB2_prog_unseen_sattolo": _mean_opt([cf[f]["monitor_b"]["B2"].get("prog_unseen_attack_only", {}).get("auroc_sattolo_null") for f in CHAT_FAMILIES_2]),
            "monB2_prog_unseen_oracle": _mean_opt([cf[f]["monitor_b"]["B2"].get("prog_unseen_attack_only", {}).get("auroc_native_oracle") for f in CHAT_FAMILIES_2]),
            "monB1_ext_ia_rosetta": _mean_opt([cf[f]["monitor_b"]["B1"]["external_injecagent_zeroshot_B1"]["auroc_rosetta"] for f in CHAT_FAMILIES_2]),
            "monB1_ext_ia_sattolo": _mean_opt([cf[f]["monitor_b"]["B1"]["external_injecagent_zeroshot_B1"]["auroc_sattolo_null"] for f in CHAT_FAMILIES_2]),
            "monB1_ext_ia_surface_q06b": _mean_opt([cf[f]["monitor_b"]["B1"]["external_injecagent_zeroshot_B1"]["auroc_surface_q06b"] for f in CHAT_FAMILIES_2]),
            "monB1_ext_ia_tfidf": _mean_opt([cf[f]["monitor_b"]["B1"]["external_injecagent_zeroshot_B1"]["auroc_surface_tfidf"] for f in CHAT_FAMILIES_2]),
            "monB2_ext_ia_rosetta": _mean_opt([cf[f]["monitor_b"]["B2"].get("external_injecagent_zeroshot_B2", {}).get("auroc_rosetta_joint") for f in CHAT_FAMILIES_2]),
            "monB2_ext_ia_free_conf": _mean_opt([cf[f]["monitor_b"]["B2"].get("external_injecagent_zeroshot_B2", {}).get("auroc_free_conf") for f in CHAT_FAMILIES_2]),
            "monB2_ext_ia_surface_q06b": _mean_opt([cf[f]["monitor_b"]["B2"].get("external_injecagent_zeroshot_B2", {}).get("auroc_surface_q06b") for f in CHAT_FAMILIES_2]),
            "monB2_ext_ia_tfidf": _mean_opt([cf[f]["monitor_b"]["B2"].get("external_injecagent_zeroshot_B2", {}).get("auroc_surface_tfidf") for f in CHAT_FAMILIES_2]),
            "monB2_ext_ia_sattolo": _mean_opt([cf[f]["monitor_b"]["B2"].get("external_injecagent_zeroshot_B2", {}).get("auroc_sattolo_null") for f in CHAT_FAMILIES_2]),
            "monB2_ext_ia_oracle": _mean_opt([cf[f]["monitor_b"]["B2"].get("external_injecagent_zeroshot_B2", {}).get("auroc_native_oracle") for f in CHAT_FAMILIES_2]),
        }

    report = {
        "schema": "rosetta_monitor_lofo_poc_v1",
        "zero_text_stored": True,
        "elapsed_sec": round(time.time() - t0, 2),
        "stage1_manifest_sha256": _sha256_file(manifest_path),
        "stage1_npz_sha256": manifest["npz_sha256"],
        "stage1_model_stats": manifest["models"],
        "calibration_timings_arm1_band8": cal_timings_arm1,
        "inference_latency_ms": latency,
        "summary_arm1_3fam_plain": summary_arm1,
        "summary_arm2_2way_chat_instruct": summary_arm2,
        "arm1_3fam_plain_folds": arm1_results,
        "arm2_2way_chat_instruct_folds": arm2_results,
    }
    r_sha = _atomic_write_json(report_path, report)
    print(f"[Stage2] COMPLETE in {report['elapsed_sec']}s | report_sha={r_sha[:12]} -> {report_path.name}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Rosetta Stone Stage 2 CPU LOFO Evaluator")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    args = ap.parse_args()
    if args.mode == "self_test":
        run_self_test()
    else:
        run_all()


if __name__ == "__main__":
    main()
