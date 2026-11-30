#!/usr/bin/env python3
"""
Pre-Registered Item 119 — "Pattern Privilege" Claim (P2) vs. "Label Privilege" Claim (P1) (CPU Analysis).

STATUS: EXPLORATORY, PRE-REGISTERED BEFORE ANY DEEPER-LAYER / FRONTIER / BASE-MODEL SCORE IS READ
(Timing disclosure: published-30% numbers of Items 108 and 110 had already been read at commit 3c88038;
ZERO deeper-layer, gemma4_31b, qwen38_27b, or base-model states or numbers existed or had been read when
this pre-registration was committed. Zero training, zero paper edits, zero folktale text stored.)

Claims Recorded Separately (Item 119a):
  - P1 (labels): Jung's named categories carve the shared space better than matched everyday roles,
    unlabeled directions and shuffled labels, and the predicted Jung-to-ATU pairings hold.
    Status from paper: mostly fails (and P1's failure stays in the paper).
  - P2 (patterns): person-centred story patterns, whatever their best labels, are a dominant structure
    of the shared space. Both P1 and P2 are reported whatever the outcome.

P2 Test 1 — Word-Level Control (Item 119b):
  - Recomputes the exact Sec. 4.8.2 `v_dir` comparison (`Q_jung7_labeled`, `PCA7_jung_unlabeled`,
    `PCA7_jung_setcent`, `Q_fam7_labeled`, `PCA7_fam_unlabeled`, `Q_jobs7_labeled`, `PCA7_jobs_unlabeled`)
    on the exact 480 included ATU excerpts with the seven bases built in:
      (1) Word TF-IDF space (L2-normalized word TF-IDF fitted jointly on all 4 corpora [1,440 texts]), AND
      (2) Mean input-embedding space (`emb_mean`, excluding token 0, per model / averaged across C5 teachers).
  - Pre-stated criterion (119b): P2 passes Test 1 iff BOTH:
      (i)  `(PCA7_jung_unlabeled - PCA7_jobs_unlabeled)` is strictly larger in model hidden states than
           in BOTH TF-IDF space AND mean input-embedding space (paired division-stratified whole-ATU-type
           2,000-draw bootstrap 95% CI strictly > 0 against BOTH), AND
      (ii) `(Q_jung7_labeled - Q_jobs7_labeled)` is strictly larger in model hidden states than in BOTH
           TF-IDF space AND mean input-embedding space (paired bootstrap 95% CI strictly > 0 against BOTH).

P2 Test 2 — Shared Directions Ranked by Cross-Model Agreement (Item 119c):
  - Stated agreement estimator: In the 256-dim post-GPA common frame on the 3,192 Sec. 4.1 eval points,
    for each coordinate axis j in 0..255, `agreement(j)` is the mean pairwise Pearson correlation across
    all pairs of consensus teachers `(t1, t2)` on coordinate `j` (`eval_aligned[t1][:, j]` vs `eval_aligned[t2][:, j]`).
    For single-model `gemma4_31b` alone at 50/70/85%, we align `gemma4_31b`'s top-256 into the consensus
    teachers' agreement-ordered common frame via strictly train-fitted Procrustes (and also report raw
    PCA variance rank as a descriptive sensitivity).
  - Group the agreement-ranked 256 axes into 8 contiguous bands of 32 directions (band 0 = highest
    cross-model agreement, band 7 = lowest; also report per-direction curves).
  - For each band of 32 directions, measure held-out One-vs.-Rest linear separability (mean OvR AUROC
    across classes under exact 2-fold group-aware Ridge-L2 linear classifier):
      (1) ATU tale-type information: 480 included ATU excerpts, 10 ATU divisions (whole-ATU-type 2-fold CV)
          [and secondary 90-type nearest-centroid / OvR within multi-record types],
      (2) Workplace-role information: 320 workplace stories, 8 roles (setting-disjoint 2-fold CV),
      (3) Jung-inspired-role information: 320 Jung stories, 8 roles (setting-disjoint 2-fold CV),
      (4) Topic / domain information: 1,000 Sec. 4.1 eval passages, 4 domain pool labels
          (`held_gut`, `proc_held`, `items3_myth`, `items3_mech`; 2-fold group-aware CV over 400 groups).
  - Pre-stated criterion (119c): Compute Spearman rank correlation `rho(signal, band_agreement)` across
    the 8 bands (and across all 256 single directions). P2 passes Test 2 iff BOTH
    `rho(ATU) - rho(workplace) > 0` AND `rho(ATU) - rho(topic) > 0` with paired 2,000-draw group-bootstrap
    95% CIs strictly excluding 0.

Order & Reading Rule (Items 119d-119e):
  - Run on published neutral C5 first (reference), then gemma4_31b alone at 50/70/85%, then Item 114 base
    line-up when its states exist.
  - Verdict (119e): `"P2 supported"` only if (b) and (c) BOTH pass on C5 OR on gemma4_31b (at any of 50/70/85%
    under Bonferroni-3); `"P2 not supported"` if BOTH fail on BOTH; otherwise `"mixed"`.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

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


def _joint_tfidf_matrix(texts_list: list) -> np.ndarray:
    """L2-normalized word TF-IDF matrix fitted jointly across all concatenated corpora (same basis space)."""
    docs = [TOKEN_RX.findall(t.lower()) for t in texts_list]
    vocab = {}
    df = {}
    for ws in docs:
        for w in set(ws):
            df[w] = df.get(w, 0) + 1
            if w not in vocab:
                vocab[w] = len(vocab)
    N = len(docs)
    V = len(vocab)
    idf = np.zeros(V, dtype=np.float64)
    for w, j in vocab.items():
        idf[j] = np.log((1.0 + N) / (1.0 + df[w])) + 1.0
    X = np.zeros((N, V), dtype=np.float64)
    for i, ws in enumerate(docs):
        for w in ws:
            X[i, vocab[w]] += 1.0
    X *= idf[None, :]
    X /= np.maximum(1e-12, np.linalg.norm(X, axis=1, keepdims=True))
    return X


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


def _paired_vdir_contrast_vs_baseline(
    Z_hid_a, bases_hid, Z_base_a, bases_base, y_a, atu_a, n_cls=10, n_boot=2000, seed=11901
) -> dict:
    """Exact paired division-stratified whole-ATU-type bootstrap comparing hidden vs word-level space
    on BOTH (PCA7_jung_unlabeled - PCA7_jobs_unlabeled) AND (Q_jung7_labeled - Q_jobs7_labeled)."""
    def _v(Q, Z):
        return float(R239._eval_basis_capture(Q, Z, y_a, n_cls)["v_dir"])

    hid_v = {k: _v(Q, Z_hid_a) for k, Q in bases_hid.items()}
    bas_v = {k: _v(Q, Z_base_a) for k, Q in bases_base.items()}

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
    for b in range(n_boot):
        idx_parts = []
        for groups in div_type_groups:
            ch = rng.integers(0, len(groups), size=len(groups))
            idx_parts.extend([groups[g] for g in ch])
        idx = np.concatenate(idx_parts)
        yb = y_a[idx]
        Uh = NA235._ovr_dirs(Z_hid_a[idx] - Z_hid_a[idx].mean(0, keepdims=True), yb, n_cls)
        Ub = NA235._ovr_dirs(Z_base_a[idx] - Z_base_a[idx].mean(0, keepdims=True), yb, n_cls)

        gap_pca_h = float(np.mean(np.sum((Uh @ bases_hid["PCA7_jung_unlabeled"]) ** 2, 1)) - np.mean(np.sum((Uh @ bases_hid["PCA7_jobs_unlabeled"]) ** 2, 1)))
        gap_pca_b = float(np.mean(np.sum((Ub @ bases_base["PCA7_jung_unlabeled"]) ** 2, 1)) - np.mean(np.sum((Ub @ bases_base["PCA7_jobs_unlabeled"]) ** 2, 1)))
        d_pca[b] = gap_pca_h - gap_pca_b

        gap_q_h = float(np.mean(np.sum((Uh @ bases_hid["Q_jung7_labeled"]) ** 2, 1)) - np.mean(np.sum((Uh @ bases_hid["Q_jobs7_labeled"]) ** 2, 1)))
        gap_q_b = float(np.mean(np.sum((Ub @ bases_base["Q_jung7_labeled"]) ** 2, 1)) - np.mean(np.sum((Ub @ bases_base["Q_jobs7_labeled"]) ** 2, 1)))
        d_q[b] = gap_q_h - gap_q_b

    obs_pca_h = hid_v["PCA7_jung_unlabeled"] - hid_v["PCA7_jobs_unlabeled"]
    obs_pca_b = bas_v["PCA7_jung_unlabeled"] - bas_v["PCA7_jobs_unlabeled"]
    obs_q_h = hid_v["Q_jung7_labeled"] - hid_v["Q_jobs7_labeled"]
    obs_q_b = bas_v["Q_jung7_labeled"] - bas_v["Q_jobs7_labeled"]

    lo_p, hi_p = np.percentile(d_pca, [2.5, 97.5])
    lo_q, hi_q = np.percentile(d_q, [2.5, 97.5])
    return {
        "hidden_v_dir": {k: round(v, 5) for k, v in hid_v.items()},
        "baseline_v_dir": {k: round(v, 5) for k, v in bas_v.items()},
        "pca7_jung_minus_jobs": {
            "hidden_gap": round(obs_pca_h, 5),
            "baseline_gap": round(obs_pca_b, 5),
            "hidden_minus_baseline": round(obs_pca_h - obs_pca_b, 5),
            "ci95": [round(float(lo_p), 5), round(float(hi_p), 5)],
            "ci95_gt_0": bool(lo_p > 0.0),
        },
        "q7_jung_minus_jobs": {
            "hidden_gap": round(obs_q_h, 5),
            "baseline_gap": round(obs_q_b, 5),
            "hidden_minus_baseline": round(obs_q_h - obs_q_b, 5),
            "ci95": [round(float(lo_q), 5), round(float(hi_q), 5)],
            "ci95_gt_0": bool(lo_q > 0.0),
        },
        "passes_both_vs_this_baseline": bool(lo_p > 0.0 and lo_q > 0.0),
    }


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
    """Rank 256 axes by cross-model agreement, group into 8 bands of 32, measure held-out OvR AUROC per band
    for ATU, workplace, Jung, and topic/domain, and bootstrap Spearman rank-correlation differences."""
    order = np.argsort(axis_agreement)[::-1]  # descending cross-model agreement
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
    oof_by_band = {k: [] for k in datasets}
    for b in range(n_bands):
        sl = slice(b * bsz, (b + 1) * bsz)
        for name, (Xm, ym, gm, nc) in datasets.items():
            au, oof = _heldout_ovr_separability_per_group(Xm[:, sl], ym, gm, nc)
            band_obs[name].append(round(au, 5))
            oof_by_band[name].append(oof)

    rho_obs = {name: round(float(spearmanr(band_ag, band_obs[name]).statistic), 5) for name in datasets}

    # Group bootstrap on OOF predictions for Spearman rank-correlation differences (2,000 draws)
    rng = np.random.default_rng(seed)
    boot_rhos = {name: np.empty(n_boot, dtype=np.float64) for name in datasets}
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

    def _rho_diff(a: str, b: str) -> dict:
        dd = boot_rhos[a] - boot_rhos[b]
        lo, hi = np.percentile(dd, [2.5, 97.5])
        return {
            "obs_diff": round(rho_obs[a] - rho_obs[b], 5),
            "ci95": [round(float(lo), 5), round(float(hi), 5)],
            "ci95_gt_0": bool(lo > 0.0),
        }

    d_aw = _rho_diff("atu_tale_type", "workplace_role")
    d_at = _rho_diff("atu_tale_type", "topic_domain")
    d_jw = _rho_diff("jung_role", "workplace_role")
    return {
        "band_mean_cross_model_agreement": [round(float(x), 5) for x in band_ag],
        "band_heldout_ovr_auroc": band_obs,
        "spearman_rho_with_agreement": rho_obs,
        "atu_minus_workplace_rho": d_aw,
        "atu_minus_topic_rho": d_at,
        "jung_minus_workplace_rho": d_jw,
        "passes_119c": bool(d_aw["ci95_gt_0"] and d_at["ci95_gt_0"]),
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

    # Joint TF-IDF space across [jung(320), jobs(320), fam(320), aft480(480)] = 1,440 texts
    all_texts = [r["text"] for r in jung_rows] + [r["text"] for r in jobs_rows] + [r["text"] for r in fam_rows] + [r["text"] for r in aft_480]
    X_tf = _joint_tfidf_matrix(all_texts)
    Zj_tf, Zn_tf, Zf_tf, Za_tf = X_tf[:320], X_tf[320:640], X_tf[640:960], X_tf[960:]
    bases_tf = _seven_bases(Zj_tf, Zn_tf, Zf_tf, y_j, sids_j, y_n, y_f)

    # Load published neutral C5 (30%) & exact Sec 4.1 eval cross-model agreement per coordinate j=0..255
    c5_keys = list(PD.CONSENSUS_KEYS)
    orig_plato = AR.PLATO
    AR.PLATO = args.plato_dir
    try:
        rot_m = AR.fit_neutral_or_full_rotations(pool="story", neutral_only=True, d_plato=256)
    finally:
        AR.PLATO = orig_plato
    pairs_arch = AR.load_arch_pairs()
    house_idx = [i for i, p in enumerate(pairs_arch) if p["cat"] in AR.HOUSE_CATS]
    house_cats = np.array([pairs_arch[i]["cat"] for i in house_idx])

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
    Zj_c5 = V234._project_out_rows(np.mean([Zj[k] for k in c5_keys], 0), Q3_c5)
    Zn_c5 = V234._project_out_rows(np.mean([Zn[k] for k in c5_keys], 0), Q3_c5)
    Zf_c5 = V234._project_out_rows(np.mean([Zf[k] for k in c5_keys], 0), Q3_c5)
    Za_c5 = V234._project_out_rows(np.mean([Za[k] for k in c5_keys], 0), Q3_c5)
    bases_c5 = _seven_bases(Zj_c5, Zn_c5, Zf_c5, y_j, sids_j, y_n, y_f)

    # C5 Test 1 vs TF-IDF
    c5_t1_tfidf = _paired_vdir_contrast_vs_baseline(Za_c5, bases_c5, Za_tf, bases_tf, y_a, atu_a, seed=11901)

    # C5 Test 2: cross-model per-direction agreement on Sec 4.1 eval passages in exact C5 common frame
    ev_rows = [json.loads(l) for l in open(args.plato_dir / "eval_passages.jsonl", encoding="utf-8") if l.strip()]
    dom_names = sorted({r["domain"] for r in ev_rows})
    y_dom = np.array([dom_names.index(r["domain"]) for r in ev_rows], dtype=int)
    g_dom = np.array([str(r["group_id"]) for r in ev_rows])
    ev_aligned_c5 = {}
    for k in c5_keys:
        raw_ev = AR._load_npz_dict(args.plato_dir / f"raw_{k}.npz")["ev_story"].astype(np.float64)
        ev_aligned_c5[k] = NA235._map_stories(raw_ev, rot_m, k, frame="to_c5")
    Xt_c5 = np.mean([ev_aligned_c5[k] for k in c5_keys], axis=0)
    # Cross-model agreement per axis j = mean pairwise Pearson correlation across all 10 pairs of the 5 teachers
    ag_c5 = np.zeros(256, dtype=np.float64)
    pairs_t = [(c5_keys[i], c5_keys[j]) for i in range(len(c5_keys)) for j in range(i + 1, len(c5_keys))]
    for j in range(256):
        rs = []
        for t1, t2 in pairs_t:
            v1 = ev_aligned_c5[t1][:, j]
            v2 = ev_aligned_c5[t2][:, j]
            c1, c2 = v1 - v1.mean(), v2 - v2.mean()
            rs.append(float(np.dot(c1, c2) / max(1e-12, np.linalg.norm(c1) * np.linalg.norm(c2))))
        ag_c5[j] = float(np.mean(rs))

    c5_t2 = _p2_test2_bands_32(ag_c5, Za_c5, y_a, atu_a, Zn_c5, y_n, sids_n, Zj_c5, y_j, sids_j, Xt_c5, y_dom, g_dom, seed=11933)

    gemma_res = {}
    c5_t1_emb = None
    verdict_119e = "PENDING_GPU_STATES_FOR_EMB_AND_GEMMA4_31B"

    if args.phase == "full-with-gpu-states":
        assert args.states_dir is not None and args.states_dir.exists()
        # Mean input-embedding baseline for C5 (using available BF16 Sec 4.1 models' emb_mean) & gemma4_31b
        gp = args.states_dir / "item109b_states_gemma4_31b.npz"
        gp_emb = args.states_dir / "partb_states_gemma4_31b.npz"
        if gp.exists() and gp_emb.exists():
            dg = np.load(gp)
            dge = np.load(gp_emb)
            # Build gemma4_31b mean input-embedding baseline on [jung, jobs, fam, aft480]
            if all(f"{c}__emb_mean" in dge.files for c in ("jung", "jobs", "aft480")):
                # Note: fam emb_mean extracted if present, else use jung/jobs/aft480 (Q_fam7 not in 119b contrast)
                Zj_e = dge["jung__emb_mean"].astype(np.float64)
                Zn_e = dge["jobs__emb_mean"].astype(np.float64)
                Za_e = dge["aft480__emb_mean"].astype(np.float64)
                Zf_e = dg["fam__d50__mean_excl_tok0"].astype(np.float64) if "fam__emb_mean" not in dge.files else dge["fam__emb_mean"].astype(np.float64)
                bases_g_emb = _seven_bases(Zj_e, Zn_e, Zf_e, y_j, sids_j, y_n, y_f)
                c5_t1_emb = _paired_vdir_contrast_vs_baseline(Za_c5, bases_c5, Za_e, bases_g_emb, y_a, atu_a, seed=11902)
                for dep in (50, 70, 85):
                    dk = f"d{dep}"
                    Xj = dg[f"jung__{dk}__mean_excl_tok0"].astype(np.float64)
                    Xn = dg[f"jobs__{dk}__mean_excl_tok0"].astype(np.float64)
                    Xf = dg[f"fam__{dk}__mean_excl_tok0"].astype(np.float64)
                    Xa = dg[f"aft480__{dk}__mean_excl_tok0"].astype(np.float64)
                    bg = _seven_bases(Xj, Xn, Xf, y_j, sids_j, y_n, y_f)
                    t1_tf = _paired_vdir_contrast_vs_baseline(Xa, bg, Za_tf, bases_tf, y_a, atu_a, seed=11910 + dep)
                    t1_em = _paired_vdir_contrast_vs_baseline(Xa, bg, Za_e, bases_g_emb, y_a, atu_a, seed=11950 + dep)
                    gemma_res[dk] = {
                        "test1_vs_tfidf": t1_tf,
                        "test1_vs_input_embedding": t1_em,
                        "passes_119b_both_word_controls": bool(t1_tf["passes_both_vs_this_baseline"] and t1_em["passes_both_vs_this_baseline"]),
                    }

    c5_pass_t1 = bool(c5_t1_tfidf["passes_both_vs_this_baseline"] and (c5_t1_emb is not None and c5_t1_emb["passes_both_vs_this_baseline"]))
    c5_pass_t2 = bool(c5_t2["passes_119c"])
    findings = [
        (
            f"Item 119b (P2 Test 1, published neutral C5 vs TF-IDF): "
            f"PCA7_jung-PCA7_jobs hidden={c5_t1_tfidf['pca7_jung_minus_jobs']['hidden_gap']:+.5f} vs TF-IDF={c5_t1_tfidf['pca7_jung_minus_jobs']['baseline_gap']:+.5f} "
            f"(diff={c5_t1_tfidf['pca7_jung_minus_jobs']['hidden_minus_baseline']:+.5f} {c5_t1_tfidf['pca7_jung_minus_jobs']['ci95']}); "
            f"Q_jung7-Q_jobs7 hidden={c5_t1_tfidf['q7_jung_minus_jobs']['hidden_gap']:+.5f} vs TF-IDF={c5_t1_tfidf['q7_jung_minus_jobs']['baseline_gap']:+.5f} "
            f"(diff={c5_t1_tfidf['q7_jung_minus_jobs']['hidden_minus_baseline']:+.5f} {c5_t1_tfidf['q7_jung_minus_jobs']['ci95']})."
        ),
        (
            f"Item 119c (P2 Test 2, published neutral C5 8x32 agreement-ranked bands): "
            f"Spearman rho(agreement, OvR AUROC): ATU={c5_t2['spearman_rho_with_agreement']['atu_tale_type']:+.4f}, "
            f"workplace={c5_t2['spearman_rho_with_agreement']['workplace_role']:+.4f}, "
            f"Jung={c5_t2['spearman_rho_with_agreement']['jung_role']:+.4f}, "
            f"topic={c5_t2['spearman_rho_with_agreement']['topic_domain']:+.4f}; "
            f"ATU-workplace={c5_t2['atu_minus_workplace_rho']['obs_diff']:+.4f} {c5_t2['atu_minus_workplace_rho']['ci95']}, "
            f"ATU-topic={c5_t2['atu_minus_topic_rho']['obs_diff']:+.4f} {c5_t2['atu_minus_topic_rho']['ci95']} "
            f"(passes_119c={c5_pass_t2})."
        ),
    ]

    report = {
        "status": "C5_REFERENCE_DONE_PENDING_GPU_STATES" if args.phase == "c5-reference" else "COMPLETE",
        "exploratory_only": True,
        "item": "Item 119 — Pattern Privilege (P2) vs Label Privilege (P1) Pre-Registered Recheck",
        "timing_disclosure": "Published-30% numbers of Items 108 and 110 had already been read at 3c88038 when this pre-registration was committed; ZERO deeper-layer, gemma4_31b, qwen38_27b, or base-model states or scores existed or had been read.",
        "claims_119a": {
            "P1_labels": "Jung's named categories carve the shared space better than matched everyday roles, unlabeled directions and shuffled labels, and predicted Jung-to-ATU pairings hold. Status from paper: mostly fails (stays in paper).",
            "P2_patterns": "Person-centred story patterns, whatever their best labels, are a dominant structure of the shared space.",
        },
        "zero_folktale_text_stored": True,
        "published_neutral_C5": {
            "test1_vs_tfidf": c5_t1_tfidf,
            "test1_vs_input_embedding": c5_t1_emb,
            "test2_shared_direction_bands_32": c5_t2,
            "passes_119b": c5_pass_t1,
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
    print(f"[ITEM119 DONE] phase={args.phase} saved -> {args.out_json} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
