#!/usr/bin/env python3
"""
Pre-Registered Item 119 + Item 124 Amendment — "Pattern Privilege" Claim (P2) vs.
"Label Privilege" Claim (P1) (CPU Analysis).

STATUS: EXPLORATORY, PRE-REGISTERED & AMENDED BEFORE ANY WAVE B1/B2 / DEEPER-LAYER
/ FRONTIER / BASE-MODEL SCORE EXISTS OR IS READ.
(Timing disclosure: published-30% numbers of Items 108 and 110 were already read at
3c88038; Item 119 Phase 1 C5 TF-IDF number was read at d95764e, prompting Item 124's
stricter 256-d PCA + 1,000-random-basis null correction strictly BEFORE any other
Item 119 or Wave B1/B2 number exists or is read. Zero training, zero paper edits,
zero folktale text stored.)

Claims Recorded Separately (Item 119a):
  - P1 (labels): Jung's named categories carve the shared space better than matched
    everyday roles, unlabeled directions and shuffled labels, and predicted
    Jung-to-ATU pairings hold. Status from paper: mostly fails (stays in paper).
  - P2 (patterns): person-centred story patterns, whatever their best labels, are
    a dominant structure of the shared space. Both reported whatever the outcome.

Item 124a Record:
  - Item 119b as originally written compared raw v_dir gaps across spaces of
    different dimension (chance level ~ 7/d: ~0.027 in 256-d vs tiny in full-vocab
    TF-IDF). That raw full-vocab TF-IDF comparison is kept on record strictly as
    "as specified, not interpretable" (noting ratio terms: word space PCA7 jung/jobs
    = 3.04x and Q7 jung/jobs = 2.03x vs 1.80x and 1.89x in hidden C5).

Corrected Item 119b (Item 124b — Stricter, Equal-Dimension 256-d + 1,000-Basis Null):
  - Reduce EVERY space (hidden frame; TF-IDF; mean input embedding) to 256
    dimensions using centered PCA fitted strictly on the EXACT same neutral Sec. 4.1
    passages (gut + proc + chat, n = 2,398) used to fit the hidden frame; project
    the story corpora into that 256-d frame, project out Q3 identically (and report
    no-Q3 sensitivity), build the seven bases, and compute v_dir identically.
  - In EVERY 256-d space, also draw 1,000 random orthonormal 7-direction bases
    (QR of standard Gaussian (256, 7) matrices, fixed seed) and report every v_dir
    as excess over that null ((v_dir - null_mean) / null_sd, in null SDs) beside
    the raw 256-d value.
  - Pass rule (Item 124b):
      1. In the 256-d raw comparison: hidden gap minus word-level gap > 0 with
         paired 2,000-draw division-stratified whole-ATU-type bootstrap 95% CI
         excluding 0, for BOTH contrasts (PCA7_jung_unlabeled - PCA7_jobs_unlabeled
         AND Q_jung7_labeled - Q_jobs7_labeled) and against BOTH word-level spaces
         (256-d TF-IDF AND 256-d mean input embedding).
      2. Scale-dependence gate: also compute null-normalised gaps (excess-SD jung
         minus excess-SD jobs, hidden minus word-level). If the 256-d raw and
         null-normalised readings disagree in sign for a contrast, record
         "scale-dependent" and count it as NOT passed.

Item 119c + Item 124c Descriptive Additions (Pre-Stated Rule Unchanged):
  - Verdict on published neutral C5: FAILS as pre-stated (recorded without
    qualification in verdict line).
  - Descriptive additions (do not change rule):
      (i)   Per band: AUROC - 0.5 for each label type;
      (ii)  mean(top 4 bands) - mean(bottom 4 bands) with 2,000-draw group-bootstrap
            95% CI for each label type;
      (iii) Ceiling flag (auroc_gt_095_every_band) wherever a label type's AUROC
            exceeds 0.95 in every band (plus min/max AUROC).

Item 124d Verdict Bookkeeping (under 119e):
  - Because 119c FAILS on C5, P2 can no longer be "supported" on C5; under 119e
    it rests on gemma4_31b at 50 / 70 / 85%.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
REPO_ROOT = SCRIPT_DIR.parents[4]
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(REPO_ROOT.parent)))
REPO_ARCH = REPO_ROOT / "bench" / "archetypes"
V6_DIR = REPO_ROOT / "scripts" / "v6"

for _p in (str(REPO_ARCH), str(REPO_ARCH / "fluent"), str(V6_DIR), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import aft_audit245 as A245  # noqa: E402
import arch_rot229 as AR  # noqa: E402
import named_arch235 as NA235  # noqa: E402
import nonjung_roles237 as NJ237  # noqa: E402
import plato_data as PD  # noqa: E402
import real_myth_basis239 as R239  # noqa: E402
import valence_ctrl234 as V234  # noqa: E402

TOKEN_RX = re.compile(r"(?u)\b\w\w+\b")
NEUTRAL_DOMAINS = {"gut", "proc", "chat"}
N_NULL_BASES = 1000
D_COMMON = 256


def _fit_tfidf_vocab_idf(fit_texts: list) -> tuple:
    """Fit word TF-IDF vocabulary & IDF strictly on fit_texts."""
    docs = [TOKEN_RX.findall(t.lower()) for t in fit_texts]
    vocab = {}
    df = {}
    for ws in docs:
        for w in set(ws):
            df[w] = df.get(w, 0) + 1
            if w not in vocab:
                vocab[w] = len(vocab)
    N = len(docs)
    idf = np.zeros(len(vocab), dtype=np.float64)
    for w, j in vocab.items():
        idf[j] = np.log((1.0 + N) / (1.0 + df[w])) + 1.0
    return vocab, idf


def _transform_tfidf(texts: list, vocab: dict, idf: np.ndarray) -> np.ndarray:
    X = np.zeros((len(texts), len(vocab)), dtype=np.float64)
    for i, t in enumerate(texts):
        for w in TOKEN_RX.findall(t.lower()):
            j = vocab.get(w)
            if j is not None:
                X[i, j] += 1.0
    X *= idf[None, :]
    X /= np.maximum(1e-12, np.linalg.norm(X, axis=1, keepdims=True))
    return X


def _joint_tfidf_matrix(texts_list: list) -> np.ndarray:
    """Legacy full-vocab TF-IDF (retained ONLY for Item 124a 'as specified, not interpretable' record)."""
    vocab, idf = _fit_tfidf_vocab_idf(texts_list)
    return _transform_tfidf(texts_list, vocab, idf)


def _fit_centered_pca_256(X_fit: np.ndarray, d_out: int = D_COMMON) -> tuple:
    """Centered top-256 PCA fitted strictly on X_fit (exact same neutral passages as hidden frame)."""
    X_f = X_fit.astype(np.float64)
    mu = X_f.mean(axis=0, keepdims=True)
    Xc = X_f - mu
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    k = min(d_out, Vt.shape[0])
    V_k = Vt[:k].T  # (D_in, k)
    var_kept = float(np.sum(S[:k] ** 2) / max(1e-12, float(np.sum(S ** 2))))
    return mu, V_k, var_kept


def _project_pca(X: np.ndarray, mu: np.ndarray, V_k: np.ndarray) -> np.ndarray:
    return (X.astype(np.float64) - mu) @ V_k


def _build_Q3_in_space(
    a_done: np.ndarray,
    a_neg: np.ndarray,
    house_idx: list,
    house_cats: np.ndarray,
    v_pos: np.ndarray,
    v_neg: np.ndarray,
    v_groups: np.ndarray,
) -> np.ndarray:
    """Build exact 3-direction nuisance basis Q3 (sentiment_gen, outcome_valence, house_dir) in any d-dim space."""
    Dh = a_done[house_idx] - a_neg[house_idx]
    Dv = v_pos - v_neg
    uh = AR.house_dir(Dh, house_cats)
    us = AR.unit(Dv[v_groups == "sentiment_gen"].mean(0))
    uo = AR.unit(Dv[v_groups == "outcome_valence"].mean(0))
    return V234._orthonormal_basis([us, uo, uh])


def _seven_bases(Zj, Zn, Zf, y_j, sids_j, y_n, y_f) -> dict:
    return {
        "Q_jung7_labeled": R239._centroid_basis_k(Zj, y_j, 8, 7),
        "PCA7_jung_unlabeled": A245._pca_basis_k(Zj, 7),
        "PCA7_jung_setcent": A245._setting_centered_pca_basis_k(Zj, sids_j, 7),
        "Q_fam7_labeled": R239._centroid_basis_k(Zf, y_f, 8, 7),
        "PCA7_fam_unlabeled": A245._pca_basis_k(Zf, 7),
        "Q_jobs7_labeled": R239._centroid_basis_k(Zn, y_n, 8, 7),
        "PCA7_jobs_unlabeled": A245._pca_basis_k(Zn, 7),
    }


def _null_1000_orthonormal_vdir(
    Z_a: np.ndarray, y_a: np.ndarray, n_cls: int = 10, n_null: int = N_NULL_BASES, seed: int = 124001
) -> dict:
    """
    Item 124b: Draw 1,000 random orthonormal 7-direction bases in Z_a's dimension D,
    compute v_dir on Z_a for each basis, returning null_mean, null_sd, and p95.
    """
    D = int(Z_a.shape[1])
    U = NA235._ovr_dirs(Z_a - Z_a.mean(0, keepdims=True), y_a, n_cls)  # (n_cls, D) unit rows
    rng = np.random.default_rng(seed)
    vals = np.empty(n_null, dtype=np.float64)
    for bi in range(n_null):
        G = rng.standard_normal((D, 7))
        Q, _ = np.linalg.qr(G, mode="reduced")  # (D, 7) Haar-uniform orthonormal basis
        vals[bi] = float(np.mean(np.sum((U @ Q) ** 2, axis=1)))
    return {
        "dim": D,
        "n_null_bases": int(n_null),
        "theoretical_isotropic_7_over_d": round(7.0 / float(D), 5),
        "null_mean": float(vals.mean()),
        "null_sd": float(vals.std(ddof=1)),
        "null_p95": float(np.percentile(vals, 95.0)),
    }


def _paired_vdir_contrast_124b(
    Z_hid_a: np.ndarray,
    bases_hid: dict,
    Z_base_a: np.ndarray,
    bases_base: dict,
    y_a: np.ndarray,
    atu_a: np.ndarray,
    n_cls: int = 10,
    n_boot: int = 2000,
    seed: int = 12401,
    compute_null: bool = True,
) -> dict:
    """
    Exact paired division-stratified whole-ATU-type bootstrap comparing hidden vs
    word-level space on BOTH (PCA7_jung_unlabeled - PCA7_jobs_unlabeled) AND
    (Q_jung7_labeled - Q_jobs7_labeled), with 1,000-random-basis null normalisation
    and Item 124b scale-dependence sign-agreement gate.
    """
    def _v(Q, Z):
        return float(R239._eval_basis_capture(Q, Z, y_a, n_cls)["v_dir"])

    hid_v = {k: _v(Q, Z_hid_a) for k, Q in bases_hid.items()}
    bas_v = {k: _v(Q, Z_base_a) for k, Q in bases_base.items()}

    null_h = _null_1000_orthonormal_vdir(Z_hid_a, y_a, n_cls=n_cls, seed=seed + 1000) if compute_null else None
    null_b = _null_1000_orthonormal_vdir(Z_base_a, y_a, n_cls=n_cls, seed=seed + 2000) if compute_null else None

    hid_z = (
        {k: (v - null_h["null_mean"]) / max(1e-12, null_h["null_sd"]) for k, v in hid_v.items()}
        if null_h is not None
        else None
    )
    bas_z = (
        {k: (v - null_b["null_mean"]) / max(1e-12, null_b["null_sd"]) for k, v in bas_v.items()}
        if null_b is not None
        else None
    )

    div_type_groups = []
    for c in range(n_cls):
        ix_c = np.where(y_a == c)[0]
        by_t = {}
        for i in ix_c:
            by_t.setdefault(str(atu_a[i]), []).append(i)
        div_type_groups.append([np.array(v, dtype=int) for v in by_t.values()])

    rng = np.random.default_rng(seed)
    d_pca = np.empty(n_boot, dtype=np.float64)
    d_q = np.empty(n_boot, dtype=np.float64)
    d_pca_z = np.empty(n_boot, dtype=np.float64) if compute_null else None
    d_q_z = np.empty(n_boot, dtype=np.float64) if compute_null else None

    sd_h = max(1e-12, null_h["null_sd"]) if null_h is not None else 1.0
    sd_b = max(1e-12, null_b["null_sd"]) if null_b is not None else 1.0

    for b in range(n_boot):
        idx_parts = []
        for groups in div_type_groups:
            ch = rng.integers(0, len(groups), size=len(groups))
            idx_parts.extend([groups[g] for g in ch])
        idx = np.concatenate(idx_parts)
        yb = y_a[idx]
        Uh = NA235._ovr_dirs(Z_hid_a[idx] - Z_hid_a[idx].mean(0, keepdims=True), yb, n_cls)
        Ub = NA235._ovr_dirs(Z_base_a[idx] - Z_base_a[idx].mean(0, keepdims=True), yb, n_cls)

        gap_pca_h = float(
            np.mean(np.sum((Uh @ bases_hid["PCA7_jung_unlabeled"]) ** 2, 1))
            - np.mean(np.sum((Uh @ bases_hid["PCA7_jobs_unlabeled"]) ** 2, 1))
        )
        gap_pca_b = float(
            np.mean(np.sum((Ub @ bases_base["PCA7_jung_unlabeled"]) ** 2, 1))
            - np.mean(np.sum((Ub @ bases_base["PCA7_jobs_unlabeled"]) ** 2, 1))
        )
        d_pca[b] = gap_pca_h - gap_pca_b

        gap_q_h = float(
            np.mean(np.sum((Uh @ bases_hid["Q_jung7_labeled"]) ** 2, 1))
            - np.mean(np.sum((Uh @ bases_hid["Q_jobs7_labeled"]) ** 2, 1))
        )
        gap_q_b = float(
            np.mean(np.sum((Ub @ bases_base["Q_jung7_labeled"]) ** 2, 1))
            - np.mean(np.sum((Ub @ bases_base["Q_jobs7_labeled"]) ** 2, 1))
        )
        d_q[b] = gap_q_h - gap_q_b

        if compute_null:
            # Excess-SD difference: (v_jung - null_mean)/sd - (v_jobs - null_mean)/sd = (v_jung - v_jobs)/sd
            d_pca_z[b] = (gap_pca_h / sd_h) - (gap_pca_b / sd_b)
            d_q_z[b] = (gap_q_h / sd_h) - (gap_q_b / sd_b)

    def _pack_contrast(k_j: str, k_w: str, boot_raw: np.ndarray, boot_z: np.ndarray | None) -> dict:
        gh = hid_v[k_j] - hid_v[k_w]
        gb = bas_v[k_j] - bas_v[k_w]
        obs_diff = gh - gb
        lo, hi = np.percentile(boot_raw, [2.5, 97.5])
        rec = {
            "hidden_gap": round(gh, 5),
            "baseline_gap": round(gb, 5),
            "hidden_ratio_jung_over_jobs": round(hid_v[k_j] / max(1e-12, hid_v[k_w]), 4),
            "baseline_ratio_jung_over_jobs": round(bas_v[k_j] / max(1e-12, bas_v[k_w]), 4),
            "hidden_minus_baseline": round(obs_diff, 5),
            "ci95": [round(float(lo), 5), round(float(hi), 5)],
            "ci95_gt_0": bool(lo > 0.0),
        }
        if compute_null and boot_z is not None and hid_z is not None and bas_z is not None:
            gz_h = hid_z[k_j] - hid_z[k_w]
            gz_b = bas_z[k_j] - bas_z[k_w]
            obs_z_diff = gz_h - gz_b
            lo_z, hi_z = np.percentile(boot_z, [2.5, 97.5])
            sign_disagree = bool((obs_diff > 0.0 and obs_z_diff < 0.0) or (obs_diff < 0.0 and obs_z_diff > 0.0))
            rec["null_normalised_excess_sd"] = {
                "hidden_gap_sd": round(gz_h, 4),
                "baseline_gap_sd": round(gz_b, 4),
                "hidden_minus_baseline_sd": round(obs_z_diff, 4),
                "ci95_sd": [round(float(lo_z), 4), round(float(hi_z), 4)],
                "ci95_gt_0": bool(lo_z > 0.0),
                "sign_disagrees_with_raw_256d": sign_disagree,
                "scale_label": "scale-dependent" if sign_disagree else "sign-consistent",
            }
            rec["passes_124b_contrast"] = bool((lo > 0.0) and (not sign_disagree))
        else:
            rec["passes_124b_contrast"] = bool(lo > 0.0)
        return rec

    c_pca = _pack_contrast("PCA7_jung_unlabeled", "PCA7_jobs_unlabeled", d_pca, d_pca_z)
    c_q = _pack_contrast("Q_jung7_labeled", "Q_jobs7_labeled", d_q, d_q_z)
    any_scale_dep = bool(
        compute_null
        and (
            c_pca["null_normalised_excess_sd"]["sign_disagrees_with_raw_256d"]
            or c_q["null_normalised_excess_sd"]["sign_disagrees_with_raw_256d"]
        )
    )
    out = {
        "hidden_dim": int(Z_hid_a.shape[1]),
        "baseline_dim": int(Z_base_a.shape[1]),
        "hidden_v_dir_raw": {k: round(v, 5) for k, v in hid_v.items()},
        "baseline_v_dir_raw": {k: round(v, 5) for k, v in bas_v.items()},
        "pca7_jung_minus_jobs": c_pca,
        "q7_jung_minus_jobs": c_q,
        "scale_dependent_124b": any_scale_dep,
        "passes_both_vs_this_baseline_124b": bool(c_pca["passes_124b_contrast"] and c_q["passes_124b_contrast"]),
    }
    if compute_null and null_h is not None and null_b is not None:
        out["hidden_null_1000_bases"] = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in null_h.items()}
        out["baseline_null_1000_bases"] = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in null_b.items()}
        out["hidden_v_dir_excess_sd"] = {k: round(v, 4) for k, v in hid_z.items()}
        out["baseline_v_dir_excess_sd"] = {k: round(v, 4) for k, v in bas_z.items()}
    return out


def _auroc_binary(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    cmp = (pos[:, None] > neg[None, :]).astype(np.float64) + 0.5 * (pos[:, None] == neg[None, :]).astype(np.float64)
    return float(cmp.mean())


def _heldout_ovr_separability_per_group(X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_cls: int, alpha: float = 10.0) -> tuple:
    """2-fold group-aware Ridge OvR linear classifier returning (overall mean OvR AUROC, per-sample OOF score matrix)."""
    uniq_g = sorted(set(groups.tolist()))
    rng = np.random.default_rng(11922)
    perm = rng.permutation(len(uniq_g))
    g2f = {uniq_g[idx]: int(pos % 2) for pos, idx in enumerate(perm)}
    folds = np.array([g2f[g] for g in groups], dtype=np.int32)

    N, D = X.shape
    Y_oh = np.zeros((N, n_cls), dtype=np.float64)
    Y_oh[np.arange(N), y] = 1.0
    oof = np.zeros((N, n_cls), dtype=np.float64)
    I_d = float(alpha) * np.eye(D, dtype=np.float64)

    for fv in (0, 1):
        mt, mv = folds != fv, folds == fv
        mx = X[mt].mean(axis=0, keepdims=True)
        my = Y_oh[mt].mean(axis=0, keepdims=True)
        Xc = X[mt] - mx
        Yc = Y_oh[mt] - my
        W = np.linalg.solve(Xc.T @ Xc + I_d, Xc.T @ Yc)
        oof[mv] = (X[mv] - mx) @ W + my

    aurocs = [_auroc_binary((y == c).astype(int), oof[:, c]) for c in range(n_cls)]
    return float(np.mean(aurocs)), oof


def _p2_test2_bands_32(
    axis_agreement: np.ndarray,
    Xa_480: np.ndarray, y_a: np.ndarray, atu_a: np.ndarray,
    Xw_320: np.ndarray, y_w: np.ndarray, sids_w: np.ndarray,
    Xj_320: np.ndarray, y_j: np.ndarray, sids_j: np.ndarray,
    Xt_ev: np.ndarray, y_dom: np.ndarray, g_dom: np.ndarray,
    n_boot: int = 2000, seed: int = 11933,
) -> dict:
    """Item 119c + Item 124c descriptive columns (pre-stated rule strictly unchanged)."""
    order = np.argsort(axis_agreement)[::-1]
    ag_sorted = axis_agreement[order]
    n_bands = 8
    bsz = 32
    band_ag = np.array([float(ag_sorted[b * bsz : (b + 1) * bsz].mean()) for b in range(n_bands)], dtype=np.float64)

    datasets = {
        "atu_tale_type": (Xa_480[:, order], y_a, atu_a, 10),
        "workplace_role": (Xw_320[:, order], y_w, sids_w, 8),
        "jung_role": (Xj_320[:, order], y_j, sids_j, 8),
        "topic_domain": (Xt_ev[:, order], y_dom, g_dom, int(y_dom.max()) + 1),
    }

    band_obs = {k: [] for k in datasets}
    band_excess = {k: [] for k in datasets}
    oof_by_band = {k: [] for k in datasets}
    for b in range(n_bands):
        sl = slice(b * bsz, (b + 1) * bsz)
        for name, (Xm, ym, gm, nc) in datasets.items():
            au, oof = _heldout_ovr_separability_per_group(Xm[:, sl], ym, gm, nc)
            band_obs[name].append(round(au, 5))
            band_excess[name].append(round(au - 0.5, 5))
            oof_by_band[name].append(oof)

    rho_obs = {name: round(float(spearmanr(band_ag, band_obs[name]).statistic), 5) for name in datasets}

    # Group bootstrap on OOF predictions for BOTH pre-stated Spearman rho diffs AND Item 124c top4 - bottom4 descriptive CI
    rng = np.random.default_rng(seed)
    boot_rhos = {name: np.empty(n_boot, dtype=np.float64) for name in datasets}
    boot_top4_bot4 = {name: np.empty(n_boot, dtype=np.float64) for name in datasets}
    for name, (_, ym, gm, nc) in datasets.items():
        uniq_g = sorted(set(gm.tolist()))
        g_idx = [np.where(gm == g)[0] for g in uniq_g]
        ng = len(uniq_g)
        for bi in range(n_boot):
            ch = rng.integers(0, ng, size=ng)
            ix = np.concatenate([g_idx[g] for g in ch])
            yb = ym[ix]
            scores_b = []
            for b in range(n_bands):
                oo = oof_by_band[name][b][ix]
                scores_b.append(float(np.mean([_auroc_binary((yb == c).astype(int), oo[:, c]) for c in range(nc)])))
            r_val = float(spearmanr(band_ag, scores_b).statistic)
            boot_rhos[name][bi] = 0.0 if np.isnan(r_val) else r_val
            boot_top4_bot4[name][bi] = float(np.mean(scores_b[:4]) - np.mean(scores_b[4:]))

    def _rho_diff(a: str, b: str) -> dict:
        dd = boot_rhos[a] - boot_rhos[b]
        lo, hi = np.percentile(dd, [2.5, 97.5])
        return {
            "obs_diff": round(rho_obs[a] - rho_obs[b], 5),
            "ci95": [round(float(lo), 5), round(float(hi), 5)],
            "ci95_gt_0": bool(lo > 0.0),
        }

    descriptive_124c = {}
    for name in datasets:
        arr = np.array(band_obs[name], dtype=np.float64)
        t4_b4_obs = float(arr[:4].mean() - arr[4:].mean())
        lo_tb, hi_tb = np.percentile(boot_top4_bot4[name], [2.5, 97.5])
        descriptive_124c[name] = {
            "auroc_minus_05_by_band": band_excess[name],
            "top4_mean_auroc": round(float(arr[:4].mean()), 5),
            "bottom4_mean_auroc": round(float(arr[4:].mean()), 5),
            "top4_minus_bottom4": round(t4_b4_obs, 5),
            "top4_minus_bottom4_ci95": [round(float(lo_tb), 5), round(float(hi_tb), 5)],
            "min_band_auroc": round(float(arr.min()), 5),
            "max_band_auroc": round(float(arr.max()), 5),
            "ceiling_flag_gt_095_every_band": bool(arr.min() > 0.95),
            "near_ceiling_gt_093_every_band_note": bool(arr.min() > 0.93),
        }

    d_aw = _rho_diff("atu_tale_type", "workplace_role")
    d_at = _rho_diff("atu_tale_type", "topic_domain")
    d_jw = _rho_diff("jung_role", "workplace_role")
    passes = bool(d_aw["ci95_gt_0"] and d_at["ci95_gt_0"])
    return {
        "verdict_119c_prestated": "PASSES as pre-stated" if passes else "FAILS as pre-stated",
        "passes_119c": passes,
        "band_mean_cross_model_agreement": [round(float(x), 5) for x in band_ag],
        "band_heldout_ovr_auroc": band_obs,
        "spearman_rho_with_agreement": rho_obs,
        "atu_minus_workplace_rho": d_aw,
        "atu_minus_topic_rho": d_at,
        "jung_minus_workplace_rho": d_jw,
        "descriptive_columns_item124c": descriptive_124c,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=("c5-reference", "full-with-gpu-states"))
    ap.add_argument("--folk-dir", type=Path, default=SYS_ROOT / "datasets/folklore_local_data")
    ap.add_argument("--plato-dir", type=Path, default=SYS_ROOT / "bench/archetypes/fluent/plato")
    ap.add_argument("--states-dir", type=Path, default=None, help="Directory with GPU-extracted Part B / Sec 4.1 NPZs")
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "prereg_item119_pattern_privilege_p2_report.json")
    args = ap.parse_args()
    t0 = time.time()

    # Load public corpora
    aft_all = json.loads((args.folk_dir / "aft_real_myths_500.json").read_text(encoding="utf-8"))
    manifest = json.loads((REPO_ARCH / "selfshape/aft_clean248_manifest.json").read_text(encoding="utf-8"))
    keep480 = np.array([bool(m["included"]) for m in manifest], dtype=bool)
    aft_480 = [r for r, k in zip(aft_all, keep480) if k]

    div_names = list(R239.ATU_DIVS)
    div2i = {d: i for i, d in enumerate(div_names)}
    y_a = np.array([div2i[r["division"]] for r in aft_480], dtype=int)
    atu_a = np.array([str(r["atu_id"]) for r in aft_480])

    jung_rows = NA235.load_named_arch_data()
    fam_rows = json.loads((REPO_ARCH / "selfshape/family_roles239_data.json").read_text(encoding="utf-8"))
    jobs_rows = NJ237.load_nonjung_data()
    y_j = np.array([NA235.ARCHETYPES.index(r["archetype"]) for r in jung_rows], dtype=int)
    sids_j = np.array([int(r["setting_id"]) for r in jung_rows], dtype=int)
    y_f = np.array([R239.FAM_ROLES.index(r["role"]) for r in fam_rows], dtype=int)
    y_n = np.array([NJ237.ROLES.index(r["role"]) for r in jobs_rows], dtype=int)
    sids_n = np.array([int(r["setting_id"]) for r in jobs_rows], dtype=int)

    # Load neutral Sec. 4.1 passages (EXACT same 2,398 passages used to fit the hidden C5 frame!)
    tr_rows = [json.loads(l) for l in open(args.plato_dir / "passages.jsonl", encoding="utf-8") if l.strip()]
    neutral_mask_tr = np.array([r["domain"] in NEUTRAL_DOMAINS for r in tr_rows], dtype=bool)
    neutral_texts = [r["text"] for r, keep in zip(tr_rows, neutral_mask_tr) if keep]
    assert len(neutral_texts) == 2398, f"Expected 2398 neutral passages, got {len(neutral_texts)}"

    # Load arch229 & val234 texts for exact Q3 projection in 256-d word-level spaces
    pairs_arch = AR.load_arch_pairs()
    house_idx = [i for i, p in enumerate(pairs_arch) if p["cat"] in AR.HOUSE_CATS]
    house_cats = np.array([pairs_arch[i]["cat"] for i in house_idx])
    arch_done_texts = [str(r["done"]) for r in pairs_arch]
    arch_neg_texts = [str(r["neglected"]) for r in pairs_arch]
    sg_rows, ov_rows, _vm_rows = V234.load_valence_data()
    val_rows = sg_rows + ov_rows
    val_pos_texts = [str(r["pos"]) for r in val_rows]
    val_neg_texts = [str(r["neg"]) for r in val_rows]
    val_groups = np.array(["sentiment_gen"] * len(sg_rows) + ["outcome_valence"] * len(ov_rows))

    # 1. Legacy full-vocab TF-IDF (retained ONLY for Item 124a 'as specified, not interpretable' record)
    story_texts_1440 = [r["text"] for r in jung_rows] + [r["text"] for r in jobs_rows] + [r["text"] for r in fam_rows] + [r["text"] for r in aft_480]
    X_tf_legacy = _joint_tfidf_matrix(story_texts_1440)
    Zj_tf_leg, Zn_tf_leg, Zf_tf_leg, Za_tf_leg = X_tf_legacy[:320], X_tf_legacy[320:640], X_tf_legacy[640:960], X_tf_legacy[960:]
    bases_tf_leg = _seven_bases(Zj_tf_leg, Zn_tf_leg, Zf_tf_leg, y_j, sids_j, y_n, y_f)

    # 2. Item 124b CORRECTED 256-d TF-IDF: vocab+IDF & centered top-256 PCA fitted strictly on the 2,398 neutral Sec. 4.1 passages!
    vocab_n, idf_n = _fit_tfidf_vocab_idf(neutral_texts)
    X_tf_neut = _transform_tfidf(neutral_texts, vocab_n, idf_n)
    mu_tf256, V_tf256, tf256_var_kept = _fit_centered_pca_256(X_tf_neut, d_out=D_COMMON)

    Zj_tf256_raw = _project_pca(_transform_tfidf([r["text"] for r in jung_rows], vocab_n, idf_n), mu_tf256, V_tf256)
    Zn_tf256_raw = _project_pca(_transform_tfidf([r["text"] for r in jobs_rows], vocab_n, idf_n), mu_tf256, V_tf256)
    Zf_tf256_raw = _project_pca(_transform_tfidf([r["text"] for r in fam_rows], vocab_n, idf_n), mu_tf256, V_tf256)
    Za_tf256_raw = _project_pca(_transform_tfidf([r["text"] for r in aft_480], vocab_n, idf_n), mu_tf256, V_tf256)
    Q3_tf256 = _build_Q3_in_space(
        _project_pca(_transform_tfidf(arch_done_texts, vocab_n, idf_n), mu_tf256, V_tf256),
        _project_pca(_transform_tfidf(arch_neg_texts, vocab_n, idf_n), mu_tf256, V_tf256),
        house_idx, house_cats,
        _project_pca(_transform_tfidf(val_pos_texts, vocab_n, idf_n), mu_tf256, V_tf256),
        _project_pca(_transform_tfidf(val_neg_texts, vocab_n, idf_n), mu_tf256, V_tf256),
        val_groups,
    )
    Zj_tf256 = V234._project_out_rows(Zj_tf256_raw, Q3_tf256)
    Zn_tf256 = V234._project_out_rows(Zn_tf256_raw, Q3_tf256)
    Zf_tf256 = V234._project_out_rows(Zf_tf256_raw, Q3_tf256)
    Za_tf256 = V234._project_out_rows(Za_tf256_raw, Q3_tf256)
    bases_tf256 = _seven_bases(Zj_tf256, Zn_tf256, Zf_tf256, y_j, sids_j, y_n, y_f)
    bases_tf256_noQ3 = _seven_bases(Zj_tf256_raw, Zn_tf256_raw, Zf_tf256_raw, y_j, sids_j, y_n, y_f)

    # Load published neutral C5 (30%) & exact Sec 4.1 eval cross-model agreement per coordinate j=0..255
    c5_keys = list(PD.CONSENSUS_KEYS)
    orig_plato = AR.PLATO
    AR.PLATO = args.plato_dir
    try:
        rot_m = AR.fit_neutral_or_full_rotations(pool="story", neutral_only=True, d_plato=D_COMMON)
    finally:
        AR.PLATO = orig_plato

    Zj, Zn, Zf, Za, uh_all, us_all, uo_all = {}, {}, {}, {}, {}, {}, {}
    for k in c5_keys:
        Zj[k] = NA235._map_stories(AR._load_npz_dict(args.plato_dir / f"arch235_{k}.npz")["mean"], rot_m, k, frame="to_c5")
        Zn[k] = NA235._map_stories(AR._load_npz_dict(args.plato_dir / f"nj237_{k}.npz")["mean"], rot_m, k, frame="to_c5")
        Zf[k] = NA235._map_stories(AR._load_npz_dict(args.plato_dir / f"fam239_{k}.npz")["mean"], rot_m, k, frame="to_c5")
        Za[k] = NA235._map_stories(AR._load_npz_dict(args.plato_dir / f"aft239_{k}.npz")["mean"][keep480], rot_m, k, frame="to_c5")
        a_d = AR._load_npz_dict(args.plato_dir / f"arch229_{k}.npz")
        v_d = AR._load_npz_dict(args.plato_dir / f"val234_{k}.npz")
        _, _, Dh = AR.map_diffs(a_d["done_mean"][house_idx], a_d["neg_mean"][house_idx], rot_m, k, frame="to_c5")
        _, _, Dv = AR.map_diffs(v_d["pos_mean"], v_d["neg_mean"], rot_m, k, frame="to_c5")
        groups_v = v_d["groups"]
        uh_all[k] = AR.house_dir(Dh, house_cats)
        us_all[k] = AR.unit(Dv[groups_v == "sentiment_gen"].mean(0))
        uo_all[k] = AR.unit(Dv[groups_v == "outcome_valence"].mean(0))

    Q3_c5 = V234._orthonormal_basis([
        AR.unit(np.mean([us_all[k] for k in c5_keys], 0)),
        AR.unit(np.mean([uo_all[k] for k in c5_keys], 0)),
        AR.unit(np.mean([uh_all[k] for k in c5_keys], 0)),
    ])
    Zj_c5_raw = np.mean([Zj[k] for k in c5_keys], 0)
    Zn_c5_raw = np.mean([Zn[k] for k in c5_keys], 0)
    Zf_c5_raw = np.mean([Zf[k] for k in c5_keys], 0)
    Za_c5_raw = np.mean([Za[k] for k in c5_keys], 0)
    Zj_c5 = V234._project_out_rows(Zj_c5_raw, Q3_c5)
    Zn_c5 = V234._project_out_rows(Zn_c5_raw, Q3_c5)
    Zf_c5 = V234._project_out_rows(Zf_c5_raw, Q3_c5)
    Za_c5 = V234._project_out_rows(Za_c5_raw, Q3_c5)
    bases_c5 = _seven_bases(Zj_c5, Zn_c5, Zf_c5, y_j, sids_j, y_n, y_f)
    bases_c5_noQ3 = _seven_bases(Zj_c5_raw, Zn_c5_raw, Zf_c5_raw, y_j, sids_j, y_n, y_f)

    # Legacy raw full-vocab TF-IDF comparison (Item 124a record: 'as specified, not interpretable')
    c5_t1_legacy_uninterp = _paired_vdir_contrast_124b(Za_c5, bases_c5, Za_tf_leg, bases_tf_leg, y_a, atu_a, seed=11901, compute_null=False)
    c5_t1_legacy_uninterp["item124a_record_status"] = (
        "as specified, not interpretable (compares raw v_dir across 256-d vs full-vocabulary TF-IDF "
        f"dim={Za_tf_leg.shape[1]}; chance ~ 7/d; ratio jung/jobs in TF-IDF = "
        f"{c5_t1_legacy_uninterp['pca7_jung_minus_jobs']['baseline_ratio_jung_over_jobs']:.2f}x PCA7 & "
        f"{c5_t1_legacy_uninterp['q7_jung_minus_jobs']['baseline_ratio_jung_over_jobs']:.2f}x Q7 vs "
        f"{c5_t1_legacy_uninterp['pca7_jung_minus_jobs']['hidden_ratio_jung_over_jobs']:.2f}x & "
        f"{c5_t1_legacy_uninterp['q7_jung_minus_jobs']['hidden_ratio_jung_over_jobs']:.2f}x in hidden C5)"
    )

    # Item 124b CORRECTED 256-d PCA TF-IDF comparison (same 2,398 neutral passages, same 256-d, same Q3, + 1,000-basis null!)
    c5_t1_tfidf_256 = _paired_vdir_contrast_124b(Za_c5, bases_c5, Za_tf256, bases_tf256, y_a, atu_a, seed=12401, compute_null=True)
    c5_t1_tfidf_256["pca_fit_corpus"] = "2,398 neutral Sec. 4.1 passages (gut+proc+chat), centered top-256 PCA + exact Q3 projection"
    c5_t1_tfidf_256["tfidf_pca256_var_kept"] = round(tf256_var_kept, 5)
    c5_t1_tfidf_256_noQ3 = _paired_vdir_contrast_124b(Za_c5_raw, bases_c5_noQ3, Za_tf256_raw, bases_tf256_noQ3, y_a, atu_a, seed=12402, compute_null=True)

    # C5 Test 2 (Item 119c + Item 124c descriptive columns)
    ev_rows = [json.loads(l) for l in open(args.plato_dir / "eval_passages.jsonl", encoding="utf-8") if l.strip()]
    dom_names = sorted({r["domain"] for r in ev_rows})
    y_dom = np.array([dom_names.index(r["domain"]) for r in ev_rows], dtype=int)
    g_dom = np.array([str(r["group_id"]) for r in ev_rows])
    ev_aligned_c5 = {}
    for k in c5_keys:
        raw_ev = AR._load_npz_dict(args.plato_dir / f"raw_{k}.npz")["ev_story"].astype(np.float64)
        ev_aligned_c5[k] = NA235._map_stories(raw_ev, rot_m, k, frame="to_c5")
    Xt_c5 = np.mean([ev_aligned_c5[k] for k in c5_keys], axis=0)
    ag_c5 = np.zeros(D_COMMON, dtype=np.float64)
    pairs_t = [(c5_keys[i], c5_keys[j]) for i in range(len(c5_keys)) for j in range(i + 1, len(c5_keys))]
    for j in range(D_COMMON):
        rs = []
        for t1, t2 in pairs_t:
            v1, v2 = ev_aligned_c5[t1][:, j], ev_aligned_c5[t2][:, j]
            c1, c2 = v1 - v1.mean(), v2 - v2.mean()
            rs.append(float(np.dot(c1, c2) / max(1e-12, np.linalg.norm(c1) * np.linalg.norm(c2))))
        ag_c5[j] = float(np.mean(rs))

    c5_t2 = _p2_test2_bands_32(ag_c5, Za_c5, y_a, atu_a, Zn_c5, y_n, sids_n, Zj_c5, y_j, sids_j, Xt_c5, y_dom, g_dom, seed=11933)

    # GPU phase: 256-d PCA input-embedding control + gemma4_31b at 50/70/85% (all on exact 2,398 neutral Sec. 4.1 256-d PCA footing!)
    gemma_res = {}
    c5_t1_emb_256 = None
    verdict_119e = "C5_CANNOT_SUPPORT_P2_RESTS_ON_GEMMA4_31B_PENDING_WAVE_B1"

    if args.phase == "full-with-gpu-states":
        assert args.states_dir is not None and args.states_dir.exists()
        gp = args.states_dir / "item109b_states_gemma4_31b.npz"
        gsec = args.states_dir / "sec41_states_gemma4_31b.npz"
        if gp.exists() and gsec.exists():
            dg = np.load(gp)
            ds = np.load(gsec)
            tr_ok = ds["tr_ok"].astype(bool)
            neut_ok = neutral_mask_tr[tr_ok] if len(tr_ok) == len(neutral_mask_tr) else neutral_mask_tr

            # 256-d PCA of gemma4_31b mean input embeddings fitted on exact neutral Sec. 4.1 passages
            tr_emb_neut = ds["tr_emb_mean"].astype(np.float64)[neut_ok]
            mu_e256, V_e256, e256_var = _fit_centered_pca_256(tr_emb_neut, d_out=D_COMMON)
            Zj_e256_raw = _project_pca(dg["jung__emb_mean"], mu_e256, V_e256)
            Zn_e256_raw = _project_pca(dg["jobs__emb_mean"], mu_e256, V_e256)
            Zf_e256_raw = _project_pca(dg["fam__emb_mean"], mu_e256, V_e256)
            Za_e256_raw = _project_pca(dg["aft480__emb_mean"], mu_e256, V_e256)
            n_val = len(val_groups)
            Q3_e256 = _build_Q3_in_space(
                _project_pca(dg["arch229_done__emb_mean"], mu_e256, V_e256),
                _project_pca(dg["arch229_neg__emb_mean"], mu_e256, V_e256),
                house_idx, house_cats,
                _project_pca(dg["val234_pos__emb_mean"][:n_val], mu_e256, V_e256),
                _project_pca(dg["val234_neg__emb_mean"][:n_val], mu_e256, V_e256),
                val_groups,
            )
            Zj_e256 = V234._project_out_rows(Zj_e256_raw, Q3_e256)
            Zn_e256 = V234._project_out_rows(Zn_e256_raw, Q3_e256)
            Zf_e256 = V234._project_out_rows(Zf_e256_raw, Q3_e256)
            Za_e256 = V234._project_out_rows(Za_e256_raw, Q3_e256)
            bases_e256 = _seven_bases(Zj_e256, Zn_e256, Zf_e256, y_j, sids_j, y_n, y_f)

            c5_t1_emb_256 = _paired_vdir_contrast_124b(Za_c5, bases_c5, Za_e256, bases_e256, y_a, atu_a, seed=12403, compute_null=True)
            c5_t1_emb_256["emb_pca256_var_kept"] = round(e256_var, 5)

            # Gemma-4-31B at 50 / 70 / 85% in exact neutral Sec. 4.1 256-d PCA frame + exact Q3 projection
            for dep in (50, 70, 85):
                dk = f"d{dep}"
                tr_h_neut = ds[f"tr_story_{dep}"].astype(np.float64)[neut_ok]
                mu_h, V_h, h_var = _fit_centered_pca_256(tr_h_neut, d_out=D_COMMON)
                Xj_raw = _project_pca(dg[f"jung__{dk}__mean_excl_tok0"], mu_h, V_h)
                Xn_raw = _project_pca(dg[f"jobs__{dk}__mean_excl_tok0"], mu_h, V_h)
                Xf_raw = _project_pca(dg[f"fam__{dk}__mean_excl_tok0"], mu_h, V_h)
                Xa_raw = _project_pca(dg[f"aft480__{dk}__mean_excl_tok0"], mu_h, V_h)
                Q3_h = _build_Q3_in_space(
                    _project_pca(dg[f"arch229_done__{dk}__mean_excl_tok0"], mu_h, V_h),
                    _project_pca(dg[f"arch229_neg__{dk}__mean_excl_tok0"], mu_h, V_h),
                    house_idx, house_cats,
                    _project_pca(dg[f"val234_pos__{dk}__mean_excl_tok0"][:n_val], mu_h, V_h),
                    _project_pca(dg[f"val234_neg__{dk}__mean_excl_tok0"][:n_val], mu_h, V_h),
                    val_groups,
                )
                Xj = V234._project_out_rows(Xj_raw, Q3_h)
                Xn = V234._project_out_rows(Xn_raw, Q3_h)
                Xf = V234._project_out_rows(Xf_raw, Q3_h)
                Xa = V234._project_out_rows(Xa_raw, Q3_h)
                bg = _seven_bases(Xj, Xn, Xf, y_j, sids_j, y_n, y_f)

                t1_tf = _paired_vdir_contrast_124b(Xa, bg, Za_tf256, bases_tf256, y_a, atu_a, seed=12410 + dep, compute_null=True)
                t1_em = _paired_vdir_contrast_124b(Xa, bg, Za_e256, bases_e256, y_a, atu_a, seed=12450 + dep, compute_null=True)
                gemma_res[dk] = {
                    "hidden_pca256_var_kept": round(h_var, 5),
                    "test1_256d_vs_tfidf": t1_tf,
                    "test1_256d_vs_input_embedding": t1_em,
                    "passes_124b_both_word_controls": bool(
                        t1_tf["passes_both_vs_this_baseline_124b"] and t1_em["passes_both_vs_this_baseline_124b"]
                    ),
                }

    c5_pass_t1_124b = bool(
        c5_t1_tfidf_256["passes_both_vs_this_baseline_124b"]
        and (c5_t1_emb_256 is not None and c5_t1_emb_256["passes_both_vs_this_baseline_124b"])
    )
    c5_pass_t2 = bool(c5_t2["passes_119c"])

    # Dynamic findings (Item 99 + Item 124a-d)
    p256 = c5_t1_tfidf_256["pca7_jung_minus_jobs"]
    q256 = c5_t1_tfidf_256["q7_jung_minus_jobs"]
    findings = [
        (
            f"Item 124a record: raw full-vocabulary TF-IDF comparison is 'as specified, not interpretable' "
            f"(dim={Za_tf_leg.shape[1]} vs 256; ratio jung/jobs = {c5_t1_legacy_uninterp['pca7_jung_minus_jobs']['baseline_ratio_jung_over_jobs']:.2f}x PCA7 & "
            f"{c5_t1_legacy_uninterp['q7_jung_minus_jobs']['baseline_ratio_jung_over_jobs']:.2f}x Q7 vs "
            f"{c5_t1_legacy_uninterp['pca7_jung_minus_jobs']['hidden_ratio_jung_over_jobs']:.2f}x & "
            f"{c5_t1_legacy_uninterp['q7_jung_minus_jobs']['hidden_ratio_jung_over_jobs']:.2f}x in hidden C5)."
        ),
        (
            f"Item 124b corrected 119b (published neutral C5 vs 256-d neutral-PCA TF-IDF, Q3 projected out, + 1,000-random-basis null): "
            f"PCA7_jung-PCA7_jobs hidden={p256['hidden_gap']:+.5f} ({p256['null_normalised_excess_sd']['hidden_gap_sd']:+.2f} SD) vs "
            f"TF-IDF_256={p256['baseline_gap']:+.5f} ({p256['null_normalised_excess_sd']['baseline_gap_sd']:+.2f} SD), "
            f"diff={p256['hidden_minus_baseline']:+.5f} {p256['ci95']} (null-SD diff={p256['null_normalised_excess_sd']['hidden_minus_baseline_sd']:+.2f} SD, {p256['null_normalised_excess_sd']['scale_label']}); "
            f"Q_jung7-Q_jobs7 hidden={q256['hidden_gap']:+.5f} ({q256['null_normalised_excess_sd']['hidden_gap_sd']:+.2f} SD) vs "
            f"TF-IDF_256={q256['baseline_gap']:+.5f} ({q256['null_normalised_excess_sd']['baseline_gap_sd']:+.2f} SD), "
            f"diff={q256['hidden_minus_baseline']:+.5f} {q256['ci95']} (null-SD diff={q256['null_normalised_excess_sd']['hidden_minus_baseline_sd']:+.2f} SD, {q256['null_normalised_excess_sd']['scale_label']}); "
            f"passes_vs_tfidf_256={c5_t1_tfidf_256['passes_both_vs_this_baseline_124b']} (input-embedding 256-d pending Wave B1)."
        ),
        (
            f"Item 119c + 124c (published neutral C5 8x32 agreement-ranked bands): {c5_t2['verdict_119c_prestated']}. "
            f"rho(agreement, AUROC): ATU={c5_t2['spearman_rho_with_agreement']['atu_tale_type']:+.4f}, "
            f"workplace={c5_t2['spearman_rho_with_agreement']['workplace_role']:+.4f} (ceiling>0.95={c5_t2['descriptive_columns_item124c']['workplace_role']['ceiling_flag_gt_095_every_band']}), "
            f"Jung={c5_t2['spearman_rho_with_agreement']['jung_role']:+.4f} (ceiling>0.95={c5_t2['descriptive_columns_item124c']['jung_role']['ceiling_flag_gt_095_every_band']}, min={c5_t2['descriptive_columns_item124c']['jung_role']['min_band_auroc']:.4f}), "
            f"topic={c5_t2['spearman_rho_with_agreement']['topic_domain']:+.4f}; "
            f"top4-bottom4 descriptive: ATU={c5_t2['descriptive_columns_item124c']['atu_tale_type']['top4_minus_bottom4']:+.5f} {c5_t2['descriptive_columns_item124c']['atu_tale_type']['top4_minus_bottom4_ci95']}, "
            f"workplace={c5_t2['descriptive_columns_item124c']['workplace_role']['top4_minus_bottom4']:+.5f}, "
            f"Jung={c5_t2['descriptive_columns_item124c']['jung_role']['top4_minus_bottom4']:+.5f}, "
            f"topic={c5_t2['descriptive_columns_item124c']['topic_domain']['top4_minus_bottom4']:+.5f}."
        ),
        "Item 124d verdict bookkeeping: under 119e, P2 can no longer be 'supported' on C5; it rests on gemma4_31b at 50 / 70 / 85%.",
    ]

    report = {
        "status": "C5_REFERENCE_AMENDED_124_PENDING_WAVE_B1" if args.phase == "c5-reference" else "COMPLETE",
        "exploratory_only": True,
        "item": "Item 119 + Item 124 Amendment — Pattern Privilege (P2) vs Label Privilege (P1)",
        "timing_disclosure": (
            "Published-30% numbers of Items 108 and 110 were already read at 3c88038; Item 119 Phase 1 C5 TF-IDF "
            "number was read at d95764e, prompting Item 124's stricter 256-d PCA + 1,000-basis null amendment strictly "
            "BEFORE any deeper-layer, gemma4_31b, qwen38_27b, or base-model state or score existed or was read."
        ),
        "claims_119a": {
            "P1_labels": "Jung's named categories carve the shared space better than matched everyday roles, unlabeled directions and shuffled labels, and predicted Jung-to-ATU pairings hold. Status from paper: mostly fails (stays in paper).",
            "P2_patterns": "Person-centred story patterns, whatever their best labels, are a dominant structure of the shared space.",
        },
        "item124d_verdict_bookkeeping": "Under 119e, P2 can no longer be 'supported' on C5 (119c FAILS as pre-stated on C5). P2 now rests on gemma4_31b at 50 / 70 / 85%.",
        "zero_folktale_text_stored": True,
        "published_neutral_C5": {
            "test1_legacy_full_vocab_tfidf_124a_not_interpretable": c5_t1_legacy_uninterp,
            "test1_corrected_124b_256d_vs_tfidf": c5_t1_tfidf_256,
            "test1_corrected_124b_256d_vs_tfidf_noQ3_sensitivity": c5_t1_tfidf_256_noQ3,
            "test1_corrected_124b_256d_vs_input_embedding": c5_t1_emb_256,
            "test2_shared_direction_bands_32": c5_t2,
            "passes_119b_corrected_124b": c5_pass_t1_124b,
            "passes_119c": c5_pass_t2,
        },
        "gemma4_31b_by_depth": gemma_res,
        "verdict_119e": verdict_119e,
        "findings_dynamic_item99": findings,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM119+124 DONE] phase={args.phase} saved -> {args.out_json} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
