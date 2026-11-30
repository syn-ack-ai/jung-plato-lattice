r"""Exploratory Item 130 — In-Domain PCA Clustering & Varimax Redo + Declared Lexical-Baseline Family (CPU Only).

STATUS: EXPLORATORY_UNREGISTERED (Referee Note Item 130a-130f; PRE-REGISTERED with committed script SHA-256
BEFORE running; CPU only on existing states, ZERO training, ZERO paper/ edits, ZERO story text stored,
Item 99 dynamic findings hygiene).

Item 130a Record:
  - The neutral-PCA TF-IDF-256 footing of Item 124 (PCA fitted on 2,398 neutral passages) is too weak a
    baseline for clustering the role stories (in-domain 32-d TF-IDF PCA reaches ~0.72-0.74 Jung and
    ~0.986 workplace vs. neutral-PCA TF-IDF-256's 0.090 / 0.256). Item 129b's "+0.570" and "+0.736 over
    TF-IDF-256" and privilege reading "-0.167" are therefore NOT interpretable (kept on record with that label).

Protocol (Item 130b-130e):
  - 130b Identical pipeline applied to EVERY space (published neutral C5 30% story vectors; word TF-IDF;
    and, when Wave B1 states exist via `--phase full-with-wave-b1`, each model's 6-depth x 2-pool states
    and mean input embedding):
      1. Centre on the 320-story set (`named_arch235` Jung-inspired and `nonjung_roles237` workplace separately);
      2. Fit PCA on that same 320-story set at widths `w in (8, 16, 32, 64, 128, 256)`;
      3. L2-normalise each story row;
      4. Run k-means with 50 restarts (fixed deterministic seeds) at `k = 8` (role ARI & NMI) and
         `k = 40` (setting ARI & NMI), with 1,000-permutation label nulls and unbiased 2,000-draw
         zero-self-pair setting-cluster bootstrap CIs (exact match to sklearn ARI verified < 1e-10).
      * Also reports exact spherical k-means (unit-normalized centroids per Lloyd step, 50 restarts)
        sensitivity at every width!
  - 130e Declared Lexical-Baseline Family (standing rule for every "beyond words" comparison):
      1. `tfidf_full_vocab`: full-vocabulary L2-normalized word TF-IDF (no PCA reduction);
      2. `tfidf_neutral_pca`: word TF-IDF projected onto centered PCA fitted on the 2,398 neutral Sec. 4.1
         passages at widths `8 / 16 / 32 / 64 / 128 / 256`;
      3. `tfidf_in_domain_pca`: word TF-IDF projected onto centered PCA fitted on the scored 320-story set
         at widths `8 / 16 / 32 / 64 / 128 / 256`.
      * Explicitly identifies which lexical baseline is strongest in the declared family and takes the
        verdict against the strongest lexical baseline.
  - 130c Pre-stated reading per story set:
      * `"beyond word counts"` ONLY IF the model space's role ARI exceeds the word-count space's at the
        SAME PCA width for `>= 4` of the `6` widths (`8/16/32/64/128/256`) with paired setting-bootstrap
        95% CI strictly `> 0`, AND exceeds the strongest lexical baseline (including each space's own best
        width) with paired setting-bootstrap 95% CI strictly `> 0`; otherwise `"not beyond word counts"`.
      * Privilege reading: Jung-inspired minus workplace of `(model - word_count)` at matched width for
        every width `8..256`, with paired (and unpaired sensitivity) setting-bootstrap 95% CIs; explicitly
        flags any width where workplace model ARI exceeds `0.95` as `ceiling_limited = True`.
  - 130d Varimax (descriptive only) on the in-domain PCA spaces of (b), top-8 components:
      * Fixed-criterion orthogonal Varimax on the (320, 8) top-8 story-score matrix (ambient-basis-invariant)
        applied identically to C5, in-domain word TF-IDF (and Wave B1 models / mean input embeddings),
        comparing Hungarian-matched mean |cos| to the 8 role directions (evaluated in matched widths
        `w = 8, 32, 256` and full space) against unrotated top-8 PCs and 1,000 Haar-uniform random
        rotations of the exact same 8-d subspace; verifies subspace `v_dir` invariance `< 1e-12`.
"""
from __future__ import annotations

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

import arch_rot229 as AR  # noqa: E402
import named_arch235 as NA235  # noqa: E402
import nonjung_roles237 as NJ237  # noqa: E402
import plato_data as PD  # noqa: E402
import run_exploratory_item129_reviewer_checks_lyon_cpu as i129  # noqa: E402
import run_prereg_item119_pattern_privilege_p2_cpu as i119  # noqa: E402

WIDTHS_6 = (8, 16, 32, 64, 128, 256)
ALL_DEPTHS = (15, 30, 50, 70, 85, 90)
PRIMARY_DEPTHS_3 = (50, 70, 85)
BOOT_SEED_130 = 130202611
WAVE_B1_MODELS = (
    "gemma4_31b",
    "qwen38_27b",
    "gemma4_e4b",
    "qwen35_9b",
    "llama31_8b",
    "mistral7b",
    "phi4_mini",
    "olmo3_7b",
)


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _spherical_kmeans_50(X_unit: np.ndarray, k: int, n_init: int = 50, max_iter: int = 300, random_state: int = 0) -> np.ndarray:
    """Exact spherical k-means (k-means++ init on unit sphere + cosine Lloyd steps with unit-normalized centroids)."""
    A = i129._l2_normalize(X_unit)
    N, D = A.shape
    rng = np.random.default_rng(random_state)
    best_obj = -np.inf
    best_labels = None

    for _ in range(n_init):
        centers = np.empty((k, D), dtype=np.float64)
        c0 = int(rng.integers(0, N))
        centers[0] = A[c0]
        min_d2 = np.maximum(0.0, 2.0 - 2.0 * (A @ centers[0]))
        for ci in range(1, k):
            tot = float(min_d2.sum())
            pick = int(rng.integers(0, N)) if tot <= 1e-15 else int(rng.choice(N, p=min_d2 / tot))
            centers[ci] = A[pick]
            min_d2 = np.minimum(min_d2, np.maximum(0.0, 2.0 - 2.0 * (A @ centers[ci])))

        prev = None
        for _it in range(max_iter):
            sims = A @ centers.T
            labels = np.argmax(sims, axis=1)
            if prev is not None and np.array_equal(labels, prev):
                break
            prev = labels
            own_sim = sims[np.arange(N), labels]
            for ci in range(k):
                m = labels == ci
                if np.any(m):
                    v = A[m].sum(axis=0)
                    nv = float(np.linalg.norm(v))
                    centers[ci] = v / nv if nv > 1e-12 else A[int(np.argmin(own_sim))]
                else:
                    far = int(np.argmin(own_sim))
                    centers[ci] = A[far]
                    own_sim[far] = 2.0
        sims = A @ centers.T
        labels = np.argmax(sims, axis=1)
        obj = float(np.sum(sims[np.arange(N), labels]))
        if obj > best_obj:
            best_obj = obj
            best_labels = labels.copy()
    return best_labels


def _eval_clustering_on_matrix(
    X_norm: np.ndarray,
    y_role: np.ndarray,
    y_set: np.ndarray,
    seed_tag: str,
    W_boot: np.ndarray,
    n_perm: int = 1000,
    run_spherical_sens: bool = True,
) -> dict:
    """Run exact 130b k-means (50 restarts) at k=8 and k=40 on L2-normalized matrix X_norm."""
    S_n = W_boot.shape[1]
    W_ones = np.ones((1, S_n), dtype=np.float64)

    # k = 8 roles (primary Euclidean k-means on L2-normalized vectors)
    pred8 = i129.KMeans(n_clusters=8, n_init=50, random_state=_det_seed(f"130b|km8|{seed_tag}")).fit_predict(X_norm)
    r_ari = float(i129.adjusted_rand_score(y_role, pred8))
    r_nmi = float(i129.normalized_mutual_info_score(y_role, pred8))
    Ar, Br, Cr, Dr = i129._setting_pair_contingency(y_role, pred8, y_set)
    assert abs(float(i129._boot_ari_from_weights(W_ones, Ar, Br, Cr, Dr)[0]) - r_ari) < 1e-10
    b_r = i129._boot_ari_from_weights(W_boot, Ar, Br, Cr, Dr)
    null_r = i129._perm_null_ari_nmi(y_role, pred8, n_perm, _det_seed(f"130b|null8|{seed_tag}"))

    # k = 40 settings
    pred40 = i129.KMeans(n_clusters=40, n_init=50, random_state=_det_seed(f"130b|km40|{seed_tag}")).fit_predict(X_norm)
    s_ari = float(i129.adjusted_rand_score(y_set, pred40))
    s_nmi = float(i129.normalized_mutual_info_score(y_set, pred40))
    As, Bs, Cs, Ds = i129._setting_pair_contingency(y_set, pred40, y_set)
    assert abs(float(i129._boot_ari_from_weights(W_ones, As, Bs, Cs, Ds)[0]) - s_ari) < 1e-10
    b_s = i129._boot_ari_from_weights(W_boot, As, Bs, Cs, Ds)
    null_s = i129._perm_null_ari_nmi(y_set, pred40, n_perm, _det_seed(f"130b|null40|{seed_tag}"))

    out = {
        "dim_used": int(X_norm.shape[1]),
        "role_k8": {
            "ari": round(r_ari, 5),
            "ari_ci95": [round(float(np.percentile(b_r, 2.5)), 5), round(float(np.percentile(b_r, 97.5)), 5)],
            "ari_ci_bonf3": [round(float(np.percentile(b_r, 0.833333)), 5), round(float(np.percentile(b_r, 99.166667)), 5)],
            "nmi": round(r_nmi, 5),
            "null_p975": null_r["ari_null_p975"],
            "null_p99167_bonf3": null_r["ari_null_p99167_bonf3"],
            "perm_p": null_r["ari_perm_p"],
        },
        "setting_k40": {
            "ari": round(s_ari, 5),
            "ari_ci95": [round(float(np.percentile(b_s, 2.5)), 5), round(float(np.percentile(b_s, 97.5)), 5)],
            "ari_ci_bonf3": [round(float(np.percentile(b_s, 0.833333)), 5), round(float(np.percentile(b_s, 99.166667)), 5)],
            "nmi": round(s_nmi, 5),
            "null_p975": null_s["ari_null_p975"],
            "null_p99167_bonf3": null_s["ari_null_p99167_bonf3"],
            "perm_p": null_s["ari_perm_p"],
        },
        "_boot_role": b_r,
        "_boot_set": b_s,
    }
    if run_spherical_sens:
        sp8 = _spherical_kmeans_50(X_norm, k=8, n_init=50, random_state=_det_seed(f"130b|sp8|{seed_tag}"))
        sp40 = _spherical_kmeans_50(X_norm, k=40, n_init=50, random_state=_det_seed(f"130b|sp40|{seed_tag}"))
        out["spherical_kmeans_sensitivity"] = {
            "role_k8_ari": round(float(i129.adjusted_rand_score(y_role, sp8)), 5),
            "setting_k40_ari": round(float(i129.adjusted_rand_score(y_set, sp40)), 5),
        }
    return out


def _eval_in_domain_pca_curve(
    X_raw: np.ndarray,
    y_role: np.ndarray,
    y_set: np.ndarray,
    seed_tag: str,
    W_boot: np.ndarray,
    n_perm: int = 1000,
    run_spherical_sens: bool = True,
) -> dict:
    """Apply exact 130b pipeline: centre on 320-story set -> in-domain PCA at w=8..256 -> L2-norm -> 50-restart k-means."""
    X = np.asarray(X_raw, dtype=np.float64)
    Xc = X - X.mean(axis=0, keepdims=True)
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    tot_var = max(1e-12, float(np.sum(S ** 2)))
    scores_all = Xc @ Vt.T  # (320, R_max)

    by_width = {}
    for w in WIDTHS_6:
        w_eff = min(int(w), scores_all.shape[1])
        Z_w = i129._l2_normalize(scores_all[:, :w_eff])
        rec = _eval_clustering_on_matrix(
            Z_w, y_role, y_set, f"{seed_tag}|w{w}", W_boot, n_perm=n_perm, run_spherical_sens=run_spherical_sens
        )
        rec["pca_var_kept"] = round(float(np.sum(S[:w_eff] ** 2) / tot_var), 5)
        by_width[f"w{w}"] = rec

    # Also evaluate centered unreduced full space (L2-normalized) for 130e completeness
    full_rec = _eval_clustering_on_matrix(
        i129._l2_normalize(Xc), y_role, y_set, f"{seed_tag}|full_centered", W_boot, n_perm=n_perm, run_spherical_sens=run_spherical_sens
    )
    best_w_role = max(WIDTHS_6, key=lambda w: by_width[f"w{w}"]["role_k8"]["ari"])
    best_w_set = max(WIDTHS_6, key=lambda w: by_width[f"w{w}"]["setting_k40"]["ari"])
    return {
        "raw_dim": int(X.shape[1]),
        "by_width": by_width,
        "full_centered_l2": full_rec,
        "best_width_role_k8": int(best_w_role),
        "best_role_k8_ari": by_width[f"w{best_w_role}"]["role_k8"]["ari"],
        "best_width_setting_k40": int(best_w_set),
        "best_setting_k40_ari": by_width[f"w{best_w_set}"]["setting_k40"]["ari"],
    }


def _strip_curve(curve: dict) -> dict:
    out = {k: v for k, v in curve.items() if k not in ("by_width", "full_centered_l2")}
    out["by_width"] = {wk: {k: v for k, v in rec.items() if not k.startswith("_")} for wk, rec in curve["by_width"].items()}
    out["full_centered_l2"] = {k: v for k, v in curve["full_centered_l2"].items() if not k.startswith("_")}
    return out


def _build_lexical_family_130e(
    texts: list,
    neutral_texts: list,
    y_role: np.ndarray,
    y_set: np.ndarray,
    seed_tag: str,
    W_boot: np.ndarray,
    n_perm: int = 1000,
) -> dict:
    """
    Build declared 130e lexical baseline family for a 320-story set:
      1. `tfidf_full_vocab`: full-vocabulary L2-normalized TF-IDF (no PCA reduction);
      2. `tfidf_neutral_pca`: word TF-IDF reduced via centered PCA fitted on 2,398 neutral Sec. 4.1 passages (w=8..256);
      3. `tfidf_in_domain_pca`: word TF-IDF reduced via centered PCA fitted on the 320-story set (w=8..256, primary 130b).
    """
    # In-domain TF-IDF (exact same vocab/IDF on the 320 stories)
    vocab_in, idf_in = i119._fit_tfidf_vocab_idf(texts)
    X_tf_in = i119._transform_tfidf(texts, vocab_in, idf_in)
    in_dom_curve = _eval_in_domain_pca_curve(X_tf_in, y_role, y_set, f"{seed_tag}|tf_indom", W_boot, n_perm=n_perm)
    full_vocab_uncentered = _eval_clustering_on_matrix(
        i129._l2_normalize(X_tf_in), y_role, y_set, f"{seed_tag}|tf_full_uncent", W_boot, n_perm=n_perm
    )

    # Neutral-fitted TF-IDF PCA (2,398 neutral Sec. 4.1 passages, w=8..256)
    vocab_n, idf_n = i119._fit_tfidf_vocab_idf(neutral_texts)
    X_neu = i119._transform_tfidf(neutral_texts, vocab_n, idf_n)
    mu_n, V_n256, _ = i119._fit_centered_pca_256(X_neu, d_out=256)
    X_proj_n256 = i119._project_pca(i119._transform_tfidf(texts, vocab_n, idf_n), mu_n, V_n256)
    neu_by_w = {}
    for w in WIDTHS_6:
        neu_by_w[f"w{w}"] = _eval_clustering_on_matrix(
            i129._l2_normalize(X_proj_n256[:, :w]), y_role, y_set, f"{seed_tag}|tf_neu_w{w}", W_boot, n_perm=n_perm
        )

    # Identify strongest lexical baseline across ENTIRE declared family (role k=8 and setting k=40)
    cands_role = {}
    cands_set = {}
    for w in WIDTHS_6:
        cands_role[f"tfidf_in_domain_pca_w{w}"] = in_dom_curve["by_width"][f"w{w}"]
        cands_set[f"tfidf_in_domain_pca_w{w}"] = in_dom_curve["by_width"][f"w{w}"]
        cands_role[f"tfidf_neutral_pca_w{w}"] = neu_by_w[f"w{w}"]
        cands_set[f"tfidf_neutral_pca_w{w}"] = neu_by_w[f"w{w}"]
    cands_role["tfidf_full_vocab_uncentered"] = full_vocab_uncentered
    cands_set["tfidf_full_vocab_uncentered"] = full_vocab_uncentered
    cands_role["tfidf_full_vocab_centered"] = in_dom_curve["full_centered_l2"]
    cands_set["tfidf_full_vocab_centered"] = in_dom_curve["full_centered_l2"]

    strongest_role_name = max(cands_role, key=lambda k: cands_role[k]["role_k8"]["ari"])
    strongest_set_name = max(cands_set, key=lambda k: cands_set[k]["setting_k40"]["ari"])

    return {
        "in_domain_vocab_size": len(vocab_in),
        "neutral_vocab_size": len(vocab_n),
        "X_tfidf_in_domain": X_tf_in,
        "tfidf_in_domain_pca": in_dom_curve,
        "tfidf_neutral_pca_by_width": neu_by_w,
        "tfidf_full_vocab_uncentered": full_vocab_uncentered,
        "strongest_lexical_role_k8_name": strongest_role_name,
        "strongest_lexical_role_k8_rec": cands_role[strongest_role_name],
        "strongest_lexical_setting_k40_name": strongest_set_name,
        "strongest_lexical_setting_k40_rec": cands_set[strongest_set_name],
    }


def _score_model_against_lexical_130c(
    mod_j: dict,
    mod_w: dict,
    lex_j: dict,
    lex_w: dict,
    use_bonf3: bool = False,
) -> dict:
    """Evaluate exact Item 130c + 130e rules for Jung & workplace + matched-width privilege with ceiling flags."""
    lo_q, hi_q = (0.833333, 99.166667) if use_bonf3 else (2.5, 97.5)

    per_set = {}
    matched_role_diffs = {}  # (sname, w) -> (obs, boot_arr)
    for sname, mc, lf in (("jung", mod_j, lex_j), ("workplace", mod_w, lex_w)):
        lc = lf["tfidf_in_domain_pca"]
        matched_w = {}
        n_w_role_gt0 = 0
        n_w_set_gt0 = 0
        for w in WIDTHS_6:
            wk = f"w{w}"
            mr, lr = mc["by_width"][wk]["role_k8"], lc["by_width"][wk]["role_k8"]
            ms, ls = mc["by_width"][wk]["setting_k40"], lc["by_width"][wk]["setting_k40"]
            bd_r = mc["by_width"][wk]["_boot_role"] - lc["by_width"][wk]["_boot_role"]
            bd_s = mc["by_width"][wk]["_boot_set"] - lc["by_width"][wk]["_boot_set"]
            r_lo95, r_hi95 = np.percentile(bd_r, [2.5, 97.5])
            r_lo, r_hi = np.percentile(bd_r, [lo_q, hi_q])
            s_lo95, s_hi95 = np.percentile(bd_s, [2.5, 97.5])
            s_lo, s_hi = np.percentile(bd_s, [lo_q, hi_q])
            if r_lo > 0.0:
                n_w_role_gt0 += 1
            if s_lo > 0.0:
                n_w_set_gt0 += 1
            matched_role_diffs[(sname, w)] = (float(mr["ari"] - lr["ari"]), bd_r)
            matched_w[wk] = {
                "width": int(w),
                "role_k8": {
                    "model_ari": mr["ari"],
                    "tfidf_indom_ari": lr["ari"],
                    "diff_model_minus_tfidf": round(float(mr["ari"] - lr["ari"]), 5),
                    "paired_ci95": [round(float(r_lo95), 5), round(float(r_hi95), 5)],
                    "paired_ci_active": [round(float(r_lo), 5), round(float(r_hi), 5)],
                    "ci_strictly_gt_0": bool(r_lo > 0.0),
                    "model_gt_095_ceiling": bool(mr["ari"] > 0.95),
                },
                "setting_k40": {
                    "model_ari": ms["ari"],
                    "tfidf_indom_ari": ls["ari"],
                    "diff_model_minus_tfidf": round(float(ms["ari"] - ls["ari"]), 5),
                    "paired_ci95": [round(float(s_lo95), 5), round(float(s_hi95), 5)],
                    "paired_ci_active": [round(float(s_lo), 5), round(float(s_hi), 5)],
                    "ci_strictly_gt_0": bool(s_lo > 0.0),
                },
            }

        # Own best width vs in-domain word-count best width (130c) AND vs strongest declared lexical baseline (130e)
        wm_best = mc["best_width_role_k8"]
        wl_best = lc["best_width_role_k8"]
        rm_best = mc["by_width"][f"w{wm_best}"]["role_k8"]["ari"]
        rl_best = lc["by_width"][f"w{wl_best}"]["role_k8"]["ari"]
        bd_best = mc["by_width"][f"w{wm_best}"]["_boot_role"] - lc["by_width"][f"w{wl_best}"]["_boot_role"]
        b_lo95, b_hi95 = np.percentile(bd_best, [2.5, 97.5])
        b_lo, b_hi = np.percentile(bd_best, [lo_q, hi_q])

        str_name = lf["strongest_lexical_role_k8_name"]
        str_rec = lf["strongest_lexical_role_k8_rec"]
        bd_str = mc["by_width"][f"w{wm_best}"]["_boot_role"] - str_rec["_boot_role"]
        st_lo95, st_hi95 = np.percentile(bd_str, [2.5, 97.5])
        st_lo, st_hi = np.percentile(bd_str, [lo_q, hi_q])

        passes_4of6 = bool(n_w_role_gt0 >= 4)
        passes_own_best = bool(b_lo > 0.0)
        passes_strongest_lex = bool(st_lo > 0.0)
        beyond = bool(passes_4of6 and passes_own_best and passes_strongest_lex)

        per_set[sname] = {
            "matched_width_comparison": matched_w,
            "n_widths_role_ci_gt_0_of_6": int(n_w_role_gt0),
            "passes_ge_4_of_6_widths": passes_4of6,
            "own_best_width_comparison_130c": {
                "model_best_width": int(wm_best),
                "model_best_role_ari": rm_best,
                "tfidf_indom_best_width": int(wl_best),
                "tfidf_indom_best_role_ari": rl_best,
                "diff_model_best_minus_tfidf_best": round(float(rm_best - rl_best), 5),
                "paired_ci95": [round(float(b_lo95), 5), round(float(b_hi95), 5)],
                "paired_ci_active": [round(float(b_lo), 5), round(float(b_hi), 5)],
                "ci_strictly_gt_0": passes_own_best,
            },
            "strongest_lexical_baseline_130e": {
                "strongest_baseline_name": str_name,
                "strongest_baseline_role_ari": str_rec["role_k8"]["ari"],
                "diff_model_best_minus_strongest_lex": round(float(rm_best - str_rec["role_k8"]["ari"]), 5),
                "paired_ci95": [round(float(st_lo95), 5), round(float(st_hi95), 5)],
                "paired_ci_active": [round(float(st_lo), 5), round(float(st_hi), 5)],
                "ci_strictly_gt_0": passes_strongest_lex,
            },
            "verdict_130c_130e": "beyond word counts" if beyond else "not beyond word counts",
        }

    # Privilege reading at every matched width (130c) with explicit >0.95 workplace ceiling flag
    priv_by_w = {}
    for w in WIDTHS_6:
        obs_j, b_j = matched_role_diffs[("jung", w)]
        obs_w, b_w = matched_role_diffs[("workplace", w)]
        b_p = b_j - b_w
        rng_u = np.random.default_rng(_det_seed(f"130c|unp|w{w}"))
        b_u = b_j - b_w[rng_u.permutation(len(b_w))]
        p_lo95, p_hi95 = np.percentile(b_p, [2.5, 97.5])
        p_lo, p_hi = np.percentile(b_p, [lo_q, hi_q])
        u_lo95, u_hi95 = np.percentile(b_u, [2.5, 97.5])
        w_mod_ari = mod_w["by_width"][f"w{w}"]["role_k8"]["ari"]
        priv_by_w[f"w{w}"] = {
            "width": int(w),
            "jung_model_minus_tfidf": round(obs_j, 5),
            "workplace_model_minus_tfidf": round(obs_w, 5),
            "privilege_jung_minus_workplace": round(float(obs_j - obs_w), 5),
            "paired_ci95": [round(float(p_lo95), 5), round(float(p_hi95), 5)],
            "paired_ci_active": [round(float(p_lo), 5), round(float(p_hi), 5)],
            "unpaired_sensitivity_ci95": [round(float(u_lo95), 5), round(float(u_hi95), 5)],
            "workplace_model_role_ari": w_mod_ari,
            "ceiling_limited_workplace_gt_095": bool(w_mod_ari > 0.95),
        }

    return {
        "bonferroni_3_applied": bool(use_bonf3),
        "jung": per_set["jung"],
        "workplace": per_set["workplace"],
        "privilege_matched_width_130c": priv_by_w,
    }


def _varimax_130d_matched_spaces(X_raw: np.ndarray, y_role: np.ndarray, role_names: list, seed_tag: str) -> dict:
    """
    Item 130d: Varimax on top-8 unlabeled components of the in-domain PCA spaces of (b), evaluated at
    matched in-domain PCA widths w in (8, 32, 256) and full centered space (noting that for w>=8, the
    top-8 PCs P8 and story scores T8 are identical, while ambient role-direction cosines depend on w).
    """
    X = np.asarray(X_raw, dtype=np.float64)
    Xc = X - X.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    scores_all = Xc @ Vt.T
    out = {}
    for w in (8, 32, 256):
        w_eff = min(int(w), scores_all.shape[1])
        out[f"in_domain_pca_w{w}"] = i129._varimax_analysis_129d(
            scores_all[:, :w_eff], y_role, role_names, f"130d|{seed_tag}|w{w}", n_rand=1000
        )
    out["full_centered_space"] = i129._varimax_analysis_129d(
        Xc, y_role, role_names, f"130d|{seed_tag}|full", n_rand=1000
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("c5", "full-with-wave-b1"), default="c5")
    ap.add_argument("--plato-dir", type=Path, default=SYS_ROOT / "bench/archetypes/fluent/plato")
    ap.add_argument("--states-dir", type=Path, default=None, help="Wave B1 partb_states_*.npz directory")
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "exploratory_item130_in_domain_pca_clustering_varimax_report.json")
    args = ap.parse_args()
    t0 = time.time()

    j_rows = NA235.load_named_arch_data()
    w_rows = NJ237.load_nonjung_data()
    j_texts = [str(r["text"]) for r in j_rows]
    w_texts = [str(r["text"]) for r in w_rows]
    j_s = np.array([int(r["setting_id"]) for r in j_rows], dtype=np.int32)
    j_rn = sorted({str(r["archetype"]) for r in j_rows})
    j_r = np.array([j_rn.index(str(r["archetype"])) for r in j_rows], dtype=np.int32)
    w_s = np.array([int(r["setting_id"]) for r in w_rows], dtype=np.int32)
    w_rn = sorted({str(r["role"]) for r in w_rows})
    w_r = np.array([w_rn.index(str(r["role"])) for r in w_rows], dtype=np.int32)

    sec41_tr = [json.loads(l) for l in open(args.plato_dir / "passages.jsonl", encoding="utf-8") if l.strip()]
    neutral_texts = [str(r["text"]) for r in sec41_tr if str(r.get("domain", "")) in i119.NEUTRAL_DOMAINS]
    assert len(neutral_texts) == 2398

    _, W_boot = i129._make_setting_boot_weights(40, args.n_boot, BOOT_SEED_130)

    # 1. Build declared 130e lexical baseline family for BOTH story sets
    print("[ITEM130] Building declared 130e lexical-baseline family (full-vocab, neutral-PCA 8..256, in-domain PCA 8..256)...", flush=True)
    lex_j = _build_lexical_family_130e(j_texts, neutral_texts, j_r, j_s, "jung", W_boot, n_perm=args.n_perm)
    lex_w = _build_lexical_family_130e(w_texts, neutral_texts, w_r, w_s, "work", W_boot, n_perm=args.n_perm)
    print(
        f"  [LEX JUNG] strongest={lex_j['strongest_lexical_role_k8_name']} ({lex_j['strongest_lexical_role_k8_rec']['role_k8']['ari']:.4f}) | "
        f"in_dom curve=" + " ".join(f"w{w}:{lex_j['tfidf_in_domain_pca']['by_width'][f'w{w}']['role_k8']['ari']:.3f}" for w in WIDTHS_6),
        flush=True,
    )
    print(
        f"  [LEX WORK] strongest={lex_w['strongest_lexical_role_k8_name']} ({lex_w['strongest_lexical_role_k8_rec']['role_k8']['ari']:.4f}) | "
        f"in_dom curve=" + " ".join(f"w{w}:{lex_w['tfidf_in_domain_pca']['by_width'][f'w{w}']['role_k8']['ari']:.3f}" for w in WIDTHS_6),
        flush=True,
    )

    # 2. Published neutral C5 (30%) story vectors through exact SAME 130b pipeline
    print("[ITEM130] Running exact 130b pipeline on published neutral C5 (30%)...", flush=True)
    c5_keys = list(PD.CONSENSUS_KEYS)
    orig_plato = AR.PLATO
    AR.PLATO = args.plato_dir
    try:
        rot_m = AR.fit_neutral_or_full_rotations(pool="story", neutral_only=True, d_plato=256)
    finally:
        AR.PLATO = orig_plato
    Zj_c5 = np.mean([NA235._map_stories(AR._load_npz_dict(args.plato_dir / f"arch235_{k}.npz")["mean"].astype(np.float64), rot_m, k, frame="to_c5") for k in c5_keys], axis=0)
    Zn_c5 = np.mean([NA235._map_stories(AR._load_npz_dict(args.plato_dir / f"nj237_{k}.npz")["mean"].astype(np.float64), rot_m, k, frame="to_c5") for k in c5_keys], axis=0)

    c5_j_curve = _eval_in_domain_pca_curve(Zj_c5, j_r, j_s, "c5_jung", W_boot, n_perm=args.n_perm)
    c5_w_curve = _eval_in_domain_pca_curve(Zn_c5, w_r, w_s, "c5_work", W_boot, n_perm=args.n_perm)
    c5_cmp = _score_model_against_lexical_130c(c5_j_curve, c5_w_curve, lex_j, lex_w, use_bonf3=False)

    print(
        f"  [C5  JUNG] curve=" + " ".join(f"w{w}:{c5_j_curve['by_width'][f'w{w}']['role_k8']['ari']:.3f}" for w in WIDTHS_6)
        + f" | best=w{c5_j_curve['best_width_role_k8']}({c5_j_curve['best_role_k8_ari']:.4f}) -> {c5_cmp['jung']['verdict_130c_130e']} ({c5_cmp['jung']['n_widths_role_ci_gt_0_of_6']}/6)",
        flush=True,
    )
    print(
        f"  [C5  WORK] curve=" + " ".join(f"w{w}:{c5_w_curve['by_width'][f'w{w}']['role_k8']['ari']:.3f}" for w in WIDTHS_6)
        + f" | best=w{c5_w_curve['best_width_role_k8']}({c5_w_curve['best_role_k8_ari']:.4f}) -> {c5_cmp['workplace']['verdict_130c_130e']} ({c5_cmp['workplace']['n_widths_role_ci_gt_0_of_6']}/6)",
        flush=True,
    )

    # 3. Item 130d Varimax on in-domain PCA spaces (descriptive only)
    print("[ITEM130] Running Item 130d Varimax on in-domain PCA spaces (C5 vs in-domain word TF-IDF)...", flush=True)
    part130d = {
        "descriptive_only": True,
        "subspace_invariance_note": "Subspace-level numbers (v_dir, Procrustes R^2) are unchanged by any orthogonal rotation inside the subspace.",
        "published_neutral_C5_30pct": {
            "jung": _varimax_130d_matched_spaces(Zj_c5, j_r, j_rn, "c5_jung"),
            "workplace": _varimax_130d_matched_spaces(Zn_c5, w_r, w_rn, "c5_work"),
        },
        "tfidf_in_domain": {
            "jung": _varimax_130d_matched_spaces(lex_j["X_tfidf_in_domain"], j_r, j_rn, "tf_indom_jung"),
            "workplace": _varimax_130d_matched_spaces(lex_w["X_tfidf_in_domain"], w_r, w_rn, "tf_indom_work"),
        },
        "wave_b1_models": {},
    }

    # 4. Optional Wave B1 extension (--phase full-with-wave-b1)
    wave_b1_out = {"status": "PENDING_WAVE_B1_STATES", "models": {}}
    if args.phase == "full-with-wave-b1":
        assert args.states_dir is not None and args.states_dir.exists(), f"Missing --states-dir: {args.states_dir}"
        found = []
        for mkey in WAVE_B1_MODELS:
            p_npz = args.states_dir / f"partb_states_{mkey}.npz"
            if not p_npz.exists():
                continue
            found.append(mkey)
            dm = np.load(p_npz, allow_pickle=True)
            wave_b1_out["models"][mkey] = {"mean_input_embedding": None, "by_pool_depth": {}}
            if "jung__emb_mean" in dm.files and "jobs__emb_mean" in dm.files:
                ej = _eval_in_domain_pca_curve(dm["jung__emb_mean"], j_r, j_s, f"130|{mkey}|emb|j", W_boot, n_perm=args.n_perm, run_spherical_sens=False)
                ew = _eval_in_domain_pca_curve(dm["jobs__emb_mean"], w_r, w_s, f"130|{mkey}|emb|w", W_boot, n_perm=args.n_perm, run_spherical_sens=False)
                wave_b1_out["models"][mkey]["mean_input_embedding"] = {
                    "jung": _strip_curve(ej),
                    "workplace": _strip_curve(ew),
                    "comparison_vs_lexical": _score_model_against_lexical_130c(ej, ew, lex_j, lex_w, use_bonf3=False),
                }
            for pool in ("mean_excl_tok0", "last_token"):
                wave_b1_out["models"][mkey]["by_pool_depth"][pool] = {}
                for dep in ALL_DEPTHS:
                    kj, kw = f"jung__d{dep}__{pool}", f"jobs__d{dep}__{pool}"
                    if kj not in dm.files or kw not in dm.files:
                        continue
                    mj = _eval_in_domain_pca_curve(dm[kj], j_r, j_s, f"130|{mkey}|{pool}|d{dep}|j", W_boot, n_perm=args.n_perm, run_spherical_sens=False)
                    mw = _eval_in_domain_pca_curve(dm[kw], w_r, w_s, f"130|{mkey}|{pool}|d{dep}|w", W_boot, n_perm=args.n_perm, run_spherical_sens=False)
                    use_b3 = (mkey == "gemma4_31b" and pool == "mean_excl_tok0" and dep in PRIMARY_DEPTHS_3)
                    wave_b1_out["models"][mkey]["by_pool_depth"][pool][f"{dep}pct"] = {
                        "jung": _strip_curve(mj),
                        "workplace": _strip_curve(mw),
                        "comparison_vs_lexical": _score_model_against_lexical_130c(mj, mw, lex_j, lex_w, use_bonf3=use_b3),
                    }
                    if mkey == "gemma4_31b" and pool == "mean_excl_tok0" and dep in PRIMARY_DEPTHS_3:
                        part130d["wave_b1_models"].setdefault(mkey, {})[f"{dep}pct"] = {
                            "jung": _varimax_130d_matched_spaces(dm[kj], j_r, j_rn, f"130d|{mkey}|d{dep}|j"),
                            "workplace": _varimax_130d_matched_spaces(dm[kw], w_r, w_rn, f"130d|{mkey}|d{dep}|w"),
                        }
            print(f"  [ITEM130 Wave B1] Scored {mkey}", flush=True)
        wave_b1_out["status"] = "COMPLETE" if found else "NO_WAVE_B1_FILES_FOUND"
        wave_b1_out["models_scored"] = found

    def _clean_lex_pub(lf: dict) -> dict:
        return {
            "in_domain_vocab_size": lf["in_domain_vocab_size"],
            "neutral_vocab_size": lf["neutral_vocab_size"],
            "strongest_lexical_role_k8_name": lf["strongest_lexical_role_k8_name"],
            "strongest_lexical_role_k8_ari": lf["strongest_lexical_role_k8_rec"]["role_k8"]["ari"],
            "strongest_lexical_setting_k40_name": lf["strongest_lexical_setting_k40_name"],
            "strongest_lexical_setting_k40_ari": lf["strongest_lexical_setting_k40_rec"]["setting_k40"]["ari"],
            "tfidf_in_domain_pca": _strip_curve(lf["tfidf_in_domain_pca"]),
            "tfidf_neutral_pca_by_width": {
                wk: {k: v for k, v in rec.items() if not k.startswith("_")}
                for wk, rec in lf["tfidf_neutral_pca_by_width"].items()
            },
            "tfidf_full_vocab_uncentered": {
                k: v for k, v in lf["tfidf_full_vocab_uncentered"].items() if not k.startswith("_")
            },
        }

    # Dynamic findings (Item 99)
    cj_v = c5_cmp["jung"]["verdict_130c_130e"]
    cw_v = c5_cmp["workplace"]["verdict_130c_130e"]
    ceil_ws = [w for w in WIDTHS_6 if c5_cmp["privilege_matched_width_130c"][f"w{w}"]["ceiling_limited_workplace_gt_095"]]
    vm_c5_j8 = part130d["published_neutral_C5_30pct"]["jung"]["in_domain_pca_w8"]["varimax_unnormalized_primary"]["hungarian_mean_abs_cos"]
    vm_tf_j8 = part130d["tfidf_in_domain"]["jung"]["in_domain_pca_w8"]["varimax_unnormalized_primary"]["hungarian_mean_abs_cos"]
    vm_c5_w8 = part130d["published_neutral_C5_30pct"]["workplace"]["in_domain_pca_w8"]["varimax_unnormalized_primary"]["hungarian_mean_abs_cos"]
    vm_tf_w8 = part130d["tfidf_in_domain"]["workplace"]["in_domain_pca_w8"]["varimax_unnormalized_primary"]["hungarian_mean_abs_cos"]
    findings = [
        f"130e strongest lexical baselines (role ARI at k=8): Jung = {lex_j['strongest_lexical_role_k8_name']} "
        f"({lex_j['strongest_lexical_role_k8_rec']['role_k8']['ari']:.4f}); "
        f"workplace = {lex_w['strongest_lexical_role_k8_name']} "
        f"({lex_w['strongest_lexical_role_k8_rec']['role_k8']['ari']:.4f}).",
        f"130c published neutral C5 (30%) vs in-domain word TF-IDF (matched widths 8..256): "
        f"Jung verdict = '{cj_v}' ({c5_cmp['jung']['n_widths_role_ci_gt_0_of_6']}/6 matched widths CI>0; "
        f"C5 best w{c5_j_curve['best_width_role_k8']}={c5_j_curve['best_role_k8_ari']:.4f} vs strongest lex "
        f"{lex_j['strongest_lexical_role_k8_rec']['role_k8']['ari']:.4f}, diff "
        f"{c5_cmp['jung']['strongest_lexical_baseline_130e']['diff_model_best_minus_strongest_lex']:+.4f} "
        f"{c5_cmp['jung']['strongest_lexical_baseline_130e']['paired_ci95']}); "
        f"workplace verdict = '{cw_v}' ({c5_cmp['workplace']['n_widths_role_ci_gt_0_of_6']}/6 matched widths CI>0; "
        f"C5 best w{c5_w_curve['best_width_role_k8']}={c5_w_curve['best_role_k8_ari']:.4f} vs strongest lex "
        f"{lex_w['strongest_lexical_role_k8_rec']['role_k8']['ari']:.4f}, diff "
        f"{c5_cmp['workplace']['strongest_lexical_baseline_130e']['diff_model_best_minus_strongest_lex']:+.4f} "
        f"{c5_cmp['workplace']['strongest_lexical_baseline_130e']['paired_ci95']}).",
        f"130c workplace ceiling-limited widths (>0.95 role ARI): {ceil_ws}.",
        f"130d Varimax (descriptive only, in-domain PCA w=8 top-8): Jung C5={vm_c5_j8:.4f} vs in-domain TF-IDF={vm_tf_j8:.4f}; "
        f"workplace C5={vm_c5_w8:.4f} vs in-domain TF-IDF={vm_tf_w8:.4f}.",
    ]

    report = {
        "status": "COMPLETE",
        "phase": args.phase,
        "exploratory_only": True,
        "item": "Item 130 (Lexical-baseline rule & in-domain PCA clustering/varimax redo of Item 129b/129d; CPU only, ZERO paper/ edits)",
        "item130a_record": (
            "Item 129b's neutral-PCA TF-IDF-256 baseline is too weak for clustering the role stories; "
            "the 129b lines '+0.570' and '+0.736 over TF-IDF-256' and privilege '-0.167' are NOT interpretable."
        ),
        "widths_evaluated": list(WIDTHS_6),
        "declared_lexical_baseline_family_130e": {
            "jung": _clean_lex_pub(lex_j),
            "workplace": _clean_lex_pub(lex_w),
        },
        "published_neutral_C5_30pct": {
            "jung_curve": _strip_curve(c5_j_curve),
            "workplace_curve": _strip_curve(c5_w_curve),
            "comparison_130c_130e": c5_cmp,
        },
        "part_130d_varimax_in_domain_pca": part130d,
        "wave_b1_models": wave_b1_out,
        "findings": findings,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_sec": round(time.time() - t0, 2),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM130 COMPLETE] Saved {args.out_json} in {report['elapsed_sec']}s", flush=True)
    for f in findings:
        print("  *", f, flush=True)


if __name__ == "__main__":
    main()
