#!/usr/bin/env python3
"""Item 132 Add-Ons (EXPLORATORY, CPU only, on the already-scored 975 myth229 stories;
ZERO new forward passes; ZERO edits to Item 132 JSON or paper/).

Sub-items:
  132k. Complementarity: 2x2 table of top-1 outcomes against the strongest lexical member
        (both right, lexical only, model only, neither), with exact two-sided McNemar p
        and family-level bootstrap 95% CI on (model only minus lexical only), for BOTH
        the 4-beat mean and the whole-story mean (and neutral-PCA-256 spaces).
  132l. Fusion: top-1 of summed row-z-scored similarities (strongest lexical + model),
        weight chosen by 5-fold family-grouped nested CV so no test family informs it;
        reports fusion minus lexical alone with family-level bootstrap 95% CI (and 98.33% CI).
  132m. Residual pilot: regress model states on the declared lexical family (word TF-IDF +
        char 3-5-gram TF-IDF + static input embedding via cross-fitted family-grouped ridge),
        then run exact centered LORO retrieval on the residuals against the 1,000-perm
        shuffled-family null, for BOTH read positions (4-beat mean & whole-story mean) and
        BOTH native and neutral-PCA-256 spaces. Their spreads feed Item 133o!
  132n. Disguise audit (counts only, ZERO story text): within-family against across-family
        lexical overlap (content-word Jaccard and word TF-IDF cosine) for each half, and the
        number of families with any sibling pair above the across-family 95th percentile.

Privacy firewall: ZERO story text is written to JSON, stdout, or logs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import archetype_probe_v1 as AP

REPO_ROOT = AP.REPO_ROOT
PLATO_LOCAL = AP.PLATO_LOCAL
OUT_DIR = REPO_ROOT / "bench/archetypes/zero_damage_qwen600m/rigorous_retest/v4_reasoning_unlock"
DEFAULT_OUT_JSON = OUT_DIR / "exploratory_item132_addons_k_to_n_report.json"

N_BOOT = 1000
N_PERM = 1000
SEED_BOOT = 13201
SEED_FUSION = 13212
SEED_RESID = 13213
SEED_NULL = 13214


# ---------------------------------------------------------------------------
# 132k Complementarity (2x2 table + exact McNemar + family bootstrap CI)
# ---------------------------------------------------------------------------

def compute_complementarity_132k(
    lex_t1: np.ndarray,
    mod_t1: np.ndarray,
    fam_codes: np.ndarray,
    F: int,
    boot_draws: np.ndarray,
) -> Dict[str, Any]:
    # Exact tie-safe binary indicators (log any fractional ties if present)
    n_frac = int(np.sum(((lex_t1 > 1e-9) & (lex_t1 < 1.0 - 1e-9)) | ((mod_t1 > 1e-9) & (mod_t1 < 1.0 - 1e-9))))
    l_ok = lex_t1 >= 0.5
    m_ok = mod_t1 >= 0.5
    both = int(np.sum(l_ok & m_ok))
    lex_only = int(np.sum(l_ok & (~m_ok)))
    mod_only = int(np.sum((~l_ok) & m_ok))
    neither = int(np.sum((~l_ok) & (~m_ok)))
    N = len(lex_t1)
    assert both + lex_only + mod_only + neither == N

    discordant = lex_only + mod_only
    if discordant > 0:
        mcnemar_p = float(binomtest(min(lex_only, mod_only), discordant, 0.5, alternative="two-sided").pvalue)
    else:
        mcnemar_p = 1.0

    # Family-level cluster bootstrap on (model_only - lex_only) rate (= exact tie-safe diff)
    diff_ind = (m_ok.astype(np.float64) - l_ok.astype(np.float64))
    b_diff = AP.cluster_bootstrap_mean(diff_ind, fam_codes, F, boot_draws)
    return {
        "n_stories": int(N),
        "n_fractional_ties": n_frac,
        "both_right": both,
        "lexical_only": lex_only,
        "model_only": mod_only,
        "neither": neither,
        "oracle_union_top1": round((both + lex_only + mod_only) / float(N), 6),
        "model_only_minus_lex_only_count": int(mod_only - lex_only),
        "model_only_minus_lex_only_rate": round(float(diff_ind.mean()), 6),
        "model_only_minus_lex_only_ci95": AP.ci_95(b_diff),
        "mcnemar_exact_p": round(mcnemar_p, 8),
    }


# ---------------------------------------------------------------------------
# 132m Cross-Fitted Family-Grouped Ridge Residualization Pilot
# ---------------------------------------------------------------------------

def cross_fitted_family_residuals(
    texts: Sequence[str],
    emb: np.ndarray,
    Y: np.ndarray,
    fam_codes: np.ndarray,
    F: int,
    n_folds: int = 5,
    seed: int = SEED_RESID,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """5-fold family-grouped cross-fitting: every family's lexical ridge prediction is
    fitted STRICTLY on the other 4 family folds (zero family leakage!)."""
    rng = np.random.default_rng(seed)
    perm_f = rng.permutation(F)
    f_to_fold = np.empty(F, dtype=np.int32)
    for idx, f in enumerate(perm_f):
        f_to_fold[f] = idx % n_folds
    row_folds = f_to_fold[fam_codes]

    N, D = Y.shape
    Y_resid = np.zeros((N, D), dtype=np.float64)
    Y_hat = np.zeros((N, D), dtype=np.float64)
    fold_alphas: List[float] = []
    fold_r2s: List[float] = []

    for fd in range(n_folds):
        va = np.flatnonzero(row_folds == fd)
        tr = np.flatnonzero(row_folds != fd)
        tx_tr = [texts[int(i)] for i in tr]
        tx_va = [texts[int(i)] for i in va]
        r_va, h_va, diag = AP.fit_and_residualize_lexical_ridge(
            tx_tr, emb[tr], Y[tr], fam_codes[tr].tolist(),
            tx_va, emb[va], Y[va],
            n_cv_folds=4,
            seed=seed + 100 + fd,
        )
        Y_resid[va] = r_va
        Y_hat[va] = h_va
        fold_alphas.append(float(diag["best_alpha"]))
        fold_r2s.append(float(diag["eval_lexical_r2_frob"]))

    Yc = Y - Y.mean(axis=0, keepdims=True)
    Rc = Y_resid - Y_resid.mean(axis=0, keepdims=True)
    tot_r2 = 1.0 - float(np.sum(Rc ** 2)) / max(1e-12, float(np.sum(Yc ** 2)))
    return Y_resid, {
        "n_folds": int(n_folds),
        "fold_alphas": fold_alphas,
        "mean_fold_lexical_r2_frob": round(float(np.mean(fold_r2s)), 6),
        "oof_lexical_r2_frob": round(float(tot_r2), 6),
        "oof_residual_var_share": round(float(1.0 - tot_r2), 6),
    }


def eval_shuffled_null_fast(
    G: np.ndarray, fam_codes: np.ndarray, F: int, obs_t1: float, obs_t5: float, n_perm: int, seed: int
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    N = len(fam_codes)
    counts = np.bincount(fam_codes, minlength=F).astype(np.float64)
    diag_g = np.diag(G)
    x_norm = np.sqrt(np.maximum(0.0, diag_g))
    t1_n = np.empty(n_perm, dtype=np.float64)
    t5_n = np.empty(n_perm, dtype=np.float64)
    for p in range(n_perm):
        pc = rng.permutation(fam_codes)
        M = np.zeros((N, F), dtype=np.float64)
        M[np.arange(N), pc] = 1.0
        S_sum = G @ M
        fam_sq = np.einsum("ij,ij->j", M, S_sum)
        pnorm = np.sqrt(np.maximum(0.0, fam_sq)) / counts
        den = x_norm[:, None] * pnorm[None, :]
        sims = np.where(den > 1e-12, (S_sum / counts[None, :]) / np.maximum(1e-12, den), 0.0)
        own_s = S_sum[np.arange(N), pc]
        own_n = counts[pc]
        lo_d = (own_s - diag_g) / (own_n - 1.0)
        lo_q = fam_sq[pc] - 2.0 * own_s + diag_g
        lo_n = np.sqrt(np.maximum(0.0, lo_q)) / (own_n - 1.0)
        sc = np.where(x_norm * lo_n > 1e-12, lo_d / np.maximum(1e-12, x_norm * lo_n), 0.0)
        sims[np.arange(N), pc] = sc
        dm = sims - sc[:, None]
        sb = np.sum(dm > 1e-12, axis=1)
        ti = np.sum(np.abs(dm) <= 1e-12, axis=1)
        t1_n[p] = float(np.mean(np.where(sb == 0, 1.0 / ti, 0.0)))
        t5_n[p] = float(np.mean(np.where(sb < 5, np.minimum(1.0, (5.0 - sb) / ti), 0.0)))
    return {
        "n_perm": int(n_perm),
        "top1_null_mean": round(float(t1_n.mean()), 6),
        "top1_null_sd": round(float(t1_n.std(ddof=1)), 6),
        "top1_null_q95": round(float(np.percentile(t1_n, 95.0)), 6),
        "top1_emp_p": round(float((1 + np.sum(t1_n >= obs_t1 - 1e-12)) / (n_perm + 1)), 6),
        "top5_null_mean": round(float(t5_n.mean()), 6),
        "top5_emp_p": round(float((1 + np.sum(t5_n >= obs_t5 - 1e-12)) / (n_perm + 1)), 6),
    }


# ---------------------------------------------------------------------------
# 132n Disguise Audit (counts & distributions ONLY, ZERO text)
# ---------------------------------------------------------------------------

def run_disguise_audit_132n(
    sub_texts: Sequence[str],
    fam_codes: np.ndarray,
    F: int,
) -> Dict[str, Any]:
    N = len(sub_texts)
    # 1. Content-word sets (WORD_RE minus locked 127-word CONTENT_STOPWORDS)
    csets = [
        {w for w in AP.WORD_RE.findall(t.lower()) if w not in AP.CONTENT_STOPWORDS}
        for t in sub_texts
    ]
    # 2. Standard word TF-IDF cosine (uncentered L2-normalized X @ X.T)
    tf = AP.TfidfModel("word")
    Xw = tf.fit_transform(sub_texts)
    cos_mat = (Xw @ Xw.T).toarray().astype(np.float64)

    # Compute exact Jaccard matrix for upper triangle
    within_jac, across_jac = [], []
    within_cos, across_cos = [], []
    fam_max_jac = np.full(F, -1.0, dtype=np.float64)
    fam_max_cos = np.full(F, -1.0, dtype=np.float64)
    fam_sib_jacs: List[List[float]] = [[] for _ in range(F)]
    fam_sib_coss: List[List[float]] = [[] for _ in range(F)]

    for i in range(N):
        si = csets[i]
        fi = int(fam_codes[i])
        for j in range(i + 1, N):
            sj = csets[j]
            uni = len(si | sj)
            jac = (len(si & sj) / float(uni)) if uni > 0 else 0.0
            cval = float(cos_mat[i, j])
            if fi == int(fam_codes[j]):
                within_jac.append(jac)
                within_cos.append(cval)
                fam_sib_jacs[fi].append(jac)
                fam_sib_coss[fi].append(cval)
                if jac > fam_max_jac[fi]:
                    fam_max_jac[fi] = jac
                if cval > fam_max_cos[fi]:
                    fam_max_cos[fi] = cval
            else:
                across_jac.append(jac)
                across_cos.append(cval)

    wj, aj = np.asarray(within_jac), np.asarray(across_jac)
    wc, ac = np.asarray(within_cos), np.asarray(across_cos)
    aj_p95 = float(np.percentile(aj, 95.0))
    ac_p95 = float(np.percentile(ac, 95.0))

    def dist_stats(a: np.ndarray) -> Dict[str, float]:
        return {
            "n_pairs": int(len(a)),
            "mean": round(float(a.mean()), 6),
            "median": round(float(np.median(a)), 6),
            "p75": round(float(np.percentile(a, 75.0)), 6),
            "p90": round(float(np.percentile(a, 90.0)), 6),
            "p95": round(float(np.percentile(a, 95.0)), 6),
            "p99": round(float(np.percentile(a, 99.0)), 6),
            "max": round(float(a.max()), 6),
        }

    n_fam_jac_gt95 = int(np.sum(fam_max_jac > aj_p95))
    n_fam_cos_gt95 = int(np.sum(fam_max_cos > ac_p95))
    n_sib_jac_gt95 = int(np.sum(wj > aj_p95))
    n_sib_cos_gt95 = int(np.sum(wc > ac_p95))

    return {
        "n_stories": int(N),
        "n_fams": int(F),
        "mean_content_word_types_per_story": round(float(np.mean([len(s) for s in csets])), 2),
        "content_word_jaccard": {
            "within_family": dist_stats(wj),
            "across_family": dist_stats(aj),
            "within_minus_across_mean": round(float(wj.mean() - aj.mean()), 6),
            "across_p95_threshold": round(aj_p95, 6),
            "sibling_pairs_above_across_p95": n_sib_jac_gt95,
            "sibling_pairs_above_across_p95_frac": round(n_sib_jac_gt95 / float(len(wj)), 6),
            "families_with_any_sibling_above_across_p95": n_fam_jac_gt95,
            "families_with_any_sibling_above_across_p95_frac": round(n_fam_jac_gt95 / float(F), 6),
        },
        "word_tfidf_cosine": {
            "within_family": dist_stats(wc),
            "across_family": dist_stats(ac),
            "within_minus_across_mean": round(float(wc.mean() - ac.mean()), 6),
            "across_p95_threshold": round(ac_p95, 6),
            "sibling_pairs_above_across_p95": n_sib_cos_gt95,
            "sibling_pairs_above_across_p95_frac": round(n_sib_cos_gt95 / float(len(wc)), 6),
            "families_with_any_sibling_above_across_p95": n_fam_cos_gt95,
            "families_with_any_sibling_above_across_p95_frac": round(n_fam_cos_gt95 / float(F), 6),
        },
    }


# ---------------------------------------------------------------------------
# Strongest Lexical Gram Builder (matches Item 132 exactly)
# ---------------------------------------------------------------------------

def build_strongest_lexical_loro(
    sub_texts: Sequence[str],
    static_emb_sub: Dict[str, np.ndarray],
    fam_codes: np.ndarray,
    F: int,
) -> Tuple[str, Dict[str, Any]]:
    grams: Dict[str, np.ndarray] = {}
    tf_w = AP.TfidfModel("word")
    Gw = AP.centered_gram(tf_w.fit_transform(sub_texts), center=True)
    grams["word_tfidf_full"] = Gw
    for w, Zw in AP.gram_pca_coords(Gw, AP.PCA_WIDTHS).items():
        grams[f"word_tfidf_pca_w{w}"] = AP.centered_gram(Zw, center=True)
    tf_c = AP.TfidfModel("char_3_5")
    grams["char_3_5_tfidf_full"] = AP.centered_gram(tf_c.fit_transform(sub_texts), center=True)
    tf_cwb = AP.TfidfModel("char_wb_3_5")
    grams["char_wb_3_5_tfidf_full"] = AP.centered_gram(tf_cwb.fit_transform(sub_texts), center=True)
    for m, X_e in static_emb_sub.items():
        grams[f"mean_static_input_emb_{m}"] = AP.centered_gram(X_e, center=True)

    best_name, best_ev = "", None
    for name, G in grams.items():
        ev = AP.eval_loro_from_gram(G, fam_codes, F)
        if best_ev is None or (ev["top1"], ev["top5"]) > (best_ev["top1"], best_ev["top5"]):
            best_name = name
            best_ev = ev
    assert best_ev is not None
    return best_name, best_ev


# ---------------------------------------------------------------------------
# Dynamic Findings Builder (Item 99 rule)
# ---------------------------------------------------------------------------

def build_findings(rep: Dict[str, Any]) -> List[str]:
    out: List[str] = []
    # 132n Disguise audit
    dm = rep["disguise_audit_132n"]["myth"]
    dk = rep["disguise_audit_132n"]["mech"]
    out.append(
        f"132n Disguise audit: within-family lexical overlap vastly exceeds across-family in BOTH halves — "
        f"myths content-word Jaccard {dm['content_word_jaccard']['within_family']['mean']:.4f} vs "
        f"{dm['content_word_jaccard']['across_family']['mean']:.4f} "
        f"({dm['content_word_jaccard']['families_with_any_sibling_above_across_p95']}/{dm['n_fams']} families have >=1 sibling pair > across p95; "
        f"TF-IDF cosine {dm['word_tfidf_cosine']['within_family']['mean']:.4f} vs {dm['word_tfidf_cosine']['across_family']['mean']:.4f}, "
        f"{dm['word_tfidf_cosine']['families_with_any_sibling_above_across_p95']}/{dm['n_fams']} families > p95); "
        f"mechanisms Jaccard {dk['content_word_jaccard']['within_family']['mean']:.4f} vs {dk['content_word_jaccard']['across_family']['mean']:.4f} "
        f"({dk['content_word_jaccard']['families_with_any_sibling_above_across_p95']}/{dk['n_fams']} families > p95; "
        f"TF-IDF cosine {dk['word_tfidf_cosine']['within_family']['mean']:.4f} vs {dk['word_tfidf_cosine']['across_family']['mean']:.4f}, "
        f"{dk['word_tfidf_cosine']['families_with_any_sibling_above_across_p95']}/{dk['n_fams']} families > p95)."
    )

    # 132k Complementarity (C5 + top models)
    c5_my = rep["complementarity_132k"]["myth"]["4beat_mean"]["c5"]
    c5_me = rep["complementarity_132k"]["mech"]["4beat_mean"]["c5"]
    m7_my = rep["complementarity_132k"]["myth"]["4beat_mean"]["mistral7b"]
    out.append(
        f"132k Complementarity (4-beat mean vs strongest lexical): "
        f"C5 myths both={c5_my['both_right']} lex_only={c5_my['lexical_only']} mod_only={c5_my['model_only']} neither={c5_my['neither']} "
        f"(oracle union={c5_my['oracle_union_top1']:.4f}, McNemar p={c5_my['mcnemar_exact_p']:.4g}); "
        f"C5 mech both={c5_me['both_right']} lex_only={c5_me['lexical_only']} mod_only={c5_me['model_only']} neither={c5_me['neither']} "
        f"(oracle union={c5_me['oracle_union_top1']:.4f}, McNemar p={c5_me['mcnemar_exact_p']:.4g}); "
        f"mistral7b myths both={m7_my['both_right']} lex_only={m7_my['lexical_only']} mod_only={m7_my['model_only']} "
        f"(oracle union={m7_my['oracle_union_top1']:.4f}, McNemar p={m7_my['mcnemar_exact_p']:.4g})."
    )

    # 132l Fusion (nested CV)
    f_c5_my = rep["fusion_132l"]["myth"]["4beat_mean"]["c5"]
    f_c5_me = rep["fusion_132l"]["mech"]["4beat_mean"]["c5"]
    f_m7_my = rep["fusion_132l"]["myth"]["4beat_mean"]["mistral7b"]
    f_m7_me = rep["fusion_132l"]["mech"]["4beat_mean"]["mistral7b"]
    out.append(
        f"132l Nested-CV Fusion (strongest lexical + model, 4-beat mean): "
        f"C5 myths {f_c5_my['fusion_top1']:.4f} (gain {f_c5_my['fusion_minus_lex_top1']:+.4f} {f_c5_my['fusion_minus_lex_top1_ci95']}), "
        f"mech {f_c5_me['fusion_top1']:.4f} (gain {f_c5_me['fusion_minus_lex_top1']:+.4f} {f_c5_me['fusion_minus_lex_top1_ci95']}); "
        f"mistral7b myths {f_m7_my['fusion_top1']:.4f} (gain {f_m7_my['fusion_minus_lex_top1']:+.4f} {f_m7_my['fusion_minus_lex_top1_ci95']}), "
        f"mech {f_m7_me['fusion_top1']:.4f} (gain {f_m7_me['fusion_minus_lex_top1']:+.4f} {f_m7_me['fusion_minus_lex_top1_ci95']})."
    )

    # 132m Residual pilot
    r_c5_my = rep["residual_pilot_132m"]["myth"]["4beat_mean"]["c5"]
    r_c5_me = rep["residual_pilot_132m"]["mech"]["4beat_mean"]["c5"]
    p_c5 = rep["residual_pilot_132m"]["privilege_myth_minus_mech"]["4beat_mean"]["c5"]
    r_ws_best = max(
        AP.ALL_MODELS,
        key=lambda m: rep["residual_pilot_132m"]["myth"]["whole_story_mean_neutral256"][m]["resid_top1"],
    )
    r_ws_my = rep["residual_pilot_132m"]["myth"]["whole_story_mean_neutral256"][r_ws_best]
    p_ws = rep["residual_pilot_132m"]["privilege_myth_minus_mech"]["whole_story_mean_neutral256"][r_ws_best]
    out.append(
        f"132m Residual pilot (cross-fitted family ridge on declared lexical family): "
        f"C5 (4-beat) lexical R2={r_c5_my['ridge_diag']['oof_lexical_r2_frob']:.3f}/{r_c5_me['ridge_diag']['oof_lexical_r2_frob']:.3f}, "
        f"residual top-1 myths={r_c5_my['resid_top1']:.4f} (null={r_c5_my['shuffled_null']['top1_null_mean']:.4f}, p={r_c5_my['shuffled_null']['top1_emp_p']:.4f}) "
        f"vs mech={r_c5_me['resid_top1']:.4f} (null={r_c5_me['shuffled_null']['top1_null_mean']:.4f}, p={r_c5_me['shuffled_null']['top1_emp_p']:.4f}), "
        f"residual privilege={p_c5['diff']:+.4f} (95% CI {p_c5['ci95']}, 98.33% CI {p_c5['ci9833']}, boot_se={p_c5['boot_se']:.4f}); "
        f"top whole-story neutral-256 residual model in myths = {r_ws_best} ({r_ws_my['resid_top1']:.4f}, "
        f"privilege={p_ws['diff']:+.4f}, 98.33% CI {p_ws['ci9833']}, boot_se={p_ws['boot_se']:.4f})."
    )
    return out


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Item 132 Add-Ons (132k, 132l, 132m, 132n; exploratory CPU).")
    ap.add_argument("--plato-dir", type=Path, default=PLATO_LOCAL)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = ap.parse_args()

    t0 = time.time()
    print("ITEM 132 ADD-ONS (132k-132n, CPU): loading 975 myth229 stories & 30% states ...", flush=True)

    with np.load(args.plato_dir / "targets_myth229.npz", allow_pickle=False) as d:
        story_ids = d["story_id"].astype(str)
        fam_ids = d["fam_id"].astype(str)
        kinds = d["kinds"].astype(str)
        c5_4beat = d["c5_instance_256"].astype(np.float64).reshape(len(story_ids), 4, 256).mean(axis=1)
    N = len(story_ids)
    assert N == 975

    raw_by_id = {}
    with open(args.plato_dir / "myth229_raw.jsonl") as f:
        for line in f:
            r = json.loads(line)
            raw_by_id[str(r["id"])] = r
    all_texts = [str(raw_by_id[sid]["text"]) for sid in story_ids.tolist()]

    # Fit neutral-corpus PCA-256 for BOTH read positions (story mean & 4-beat pts) per 133h
    pca_story = AP.fit_neutral_pca_256(args.plato_dir, mode="story", d_out=256)
    pca_pts = AP.fit_neutral_pca_256(args.plato_dir, mode="pts", d_out=256)

    mats_4beat_native: Dict[str, np.ndarray] = {"c5": c5_4beat}
    mats_4beat_n256: Dict[str, np.ndarray] = {"c5": c5_4beat}
    mats_story_native: Dict[str, np.ndarray] = {}
    mats_story_n256: Dict[str, np.ndarray] = {}

    for m in AP.ALL_MODELS:
        with np.load(args.plato_dir / f"myth229_raw_{m}.npz", allow_pickle=False) as d:
            assert np.array_equal(d["ids"].astype(str), story_ids)
            pts = d["pts"].astype(np.float64)
            st = d["story"].astype(np.float64)
        mats_4beat_native[m] = pts.reshape(N, 4, -1).mean(axis=1)
        mats_4beat_n256[m] = AP.project_neutral_pca(pts, pca_pts[m]).reshape(N, 4, 256).mean(axis=1)
        mats_story_native[m] = st
        mats_story_n256[m] = AP.project_neutral_pca(st, pca_story[m])

    # Static input embeddings (pure CPU)
    print("Computing mean static input embeddings (pure CPU) ...", flush=True)
    embed_specs = AP.resolve_model_embed_specs()
    static_embs: Dict[str, np.ndarray] = {}
    for m in AP.ALL_MODELS:
        static_embs[m] = AP.compute_mean_static_input_embeddings(m, embed_specs[m], all_texts)
    # Consensus static embedding predictor for C5 (concatenated L2-scaled 5-teacher embeddings -> PCA-256)
    c5_emb_blocks = [
        (static_embs[m] - static_embs[m].mean(axis=0, keepdims=True))
        / max(1e-12, float(np.sqrt(np.mean((static_embs[m] - static_embs[m].mean(axis=0, keepdims=True)) ** 2))))
        for m in AP.CONSENSUS_MODELS
    ]
    c5_emb_concat = np.hstack(c5_emb_blocks)
    static_embs_for_ridge = dict(static_embs)
    static_embs_for_ridge["c5"] = c5_emb_concat

    subsets = {
        "myth": (np.flatnonzero(kinds == "myth"), 1),
        "mech": (np.flatnonzero(kinds == "mech"), 2),
        "pooled": (np.arange(N, dtype=np.int64), 3),
    }

    comp_132k: Dict[str, Any] = {}
    fus_132l: Dict[str, Any] = {}
    resid_132m: Dict[str, Any] = {}
    disguise_132n: Dict[str, Any] = {}
    resid_boot_store: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}  # half -> view -> model -> boot_t1

    views = [
        ("4beat_mean", mats_4beat_native),
        ("4beat_mean_neutral256", mats_4beat_n256),
        ("whole_story_mean", mats_story_native),
        ("whole_story_mean_neutral256", mats_story_n256),
    ]

    for half_name, (idx, soff) in subsets.items():
        print(f"Running 132k-132n on {half_name} (N={len(idx)}) ...", flush=True)
        sub_texts = [all_texts[int(i)] for i in idx]
        sub_fids = fam_ids[idx]
        uniq_f = sorted(set(sub_fids.tolist()))
        F = len(uniq_f)
        fmap = {f: c for c, f in enumerate(uniq_f)}
        fc = np.array([fmap[f] for f in sub_fids.tolist()], dtype=np.int32)
        boot_draws = AP.make_cluster_bootstrap_draws(F, N_BOOT, SEED_BOOT + soff)
        static_sub = {m: static_embs[m][idx] for m in AP.ALL_MODELS}

        # 132n Disguise audit
        disguise_132n[half_name] = run_disguise_audit_132n(sub_texts, fc, F)

        # Strongest lexical baseline for this half
        best_lex_name, best_lex_ev = build_strongest_lexical_loro(sub_texts, static_sub, fc, F)
        print(f"  {half_name}: strongest_lex={best_lex_name} top1={best_lex_ev['top1']:.4f}", flush=True)

        comp_132k[half_name] = {
            "strongest_lexical_name": best_lex_name,
            "strongest_lexical_top1": round(best_lex_ev["top1"], 6),
        }
        fus_132l[half_name] = {
            "strongest_lexical_name": best_lex_name,
            "strongest_lexical_top1": round(best_lex_ev["top1"], 6),
        }
        resid_132m[half_name] = {
            "n_stories": int(len(idx)),
            "n_fams": int(F),
            "chance_top1": round(1.0 / F, 6),
        }
        resid_boot_store[half_name] = {}

        for vname, mdict in views:
            comp_132k[half_name][vname] = {}
            fus_132l[half_name][vname] = {}
            resid_132m[half_name][vname] = {}
            resid_boot_store[half_name][vname] = {}

            for mi, (mname, X_full) in enumerate(mdict.items()):
                X_sub = X_full[idx]
                G_m = AP.centered_gram(X_sub, center=True)
                ev_m = AP.eval_loro_from_gram(G_m, fc, F)

                # 132k Complementarity
                comp_132k[half_name][vname][mname] = compute_complementarity_132k(
                    best_lex_ev["top1_vec"], ev_m["top1_vec"], fc, F, boot_draws
                )

                # 132l Nested-CV Fusion
                fus_132l[half_name][vname][mname] = AP.eval_nested_cv_fusion_132l(
                    best_lex_ev["sims"], ev_m["sims"], fc, F, boot_draws,
                    n_folds=5, seed=SEED_FUSION + soff * 10 + mi
                )

                # 132m Cross-fitted family-grouped residual pilot
                # Skip duplicate c5 in 4beat_mean_neutral256 (copy directly!)
                if vname == "4beat_mean_neutral256" and mname == "c5":
                    resid_132m[half_name][vname][mname] = resid_132m[half_name]["4beat_mean"]["c5"]
                    resid_boot_store[half_name][vname][mname] = resid_boot_store[half_name]["4beat_mean"]["c5"]
                    continue

                emb_sub = static_embs_for_ridge[mname][idx]
                R_sub, r_diag = cross_fitted_family_residuals(
                    sub_texts, emb_sub, X_sub, fc, F, n_folds=5, seed=SEED_RESID + soff * 100 + mi
                )
                G_r = AP.centered_gram(R_sub, center=True)
                ev_r = AP.eval_loro_from_gram(G_r, fc, F)
                b_r1 = AP.cluster_bootstrap_mean(ev_r["top1_vec"], fc, F, boot_draws)
                b_r5 = AP.cluster_bootstrap_mean(ev_r["top5_vec"], fc, F, boot_draws)
                resid_boot_store[half_name][vname][mname] = b_r1
                shuf_r = eval_shuffled_null_fast(
                    G_r, fc, F, ev_r["top1"], ev_r["top5"], N_PERM, SEED_NULL + soff * 1000 + mi * 10
                )
                chance = 1.0 / F
                lift = ev_r["top1"] - shuf_r["top1_null_mean"]
                b_lift = b_r1 - shuf_r["top1_null_mean"]
                resid_132m[half_name][vname][mname] = {
                    "raw_top1": round(ev_m["top1"], 6),
                    "resid_top1": round(ev_r["top1"], 6),
                    "resid_top1_ci95": AP.ci_95(b_r1),
                    "resid_top1_ci9833": AP.ci_9833(b_r1),
                    "resid_top1_boot_se": round(float(b_r1.std(ddof=1)), 6),
                    "resid_top5": round(ev_r["top5"], 6),
                    "resid_top5_ci95": AP.ci_95(b_r5),
                    "resid_lift_above_null": round(float(lift), 6),
                    "resid_lift_ci95": AP.ci_95(b_lift),
                    "resid_lift_ci9833": AP.ci_9833(b_lift),
                    "chance_top1": round(chance, 6),
                    "shuffled_null": shuf_r,
                    "ridge_diag": r_diag,
                }

    # Compute myth - mech residual privilege & exact bootstrap SEs (feeds Item 133o!)
    priv_resid: Dict[str, Any] = {}
    for vname, mdict in views:
        priv_resid[vname] = {}
        for mname in mdict:
            b_my = resid_boot_store["myth"][vname][mname]
            b_me = resid_boot_store["mech"][vname][mname]
            b_diff = b_my - b_me
            pt = resid_132m["myth"][vname][mname]["resid_top1"] - resid_132m["mech"][vname][mname]["resid_top1"]
            se = float(b_diff.std(ddof=1))
            ci98 = AP.ci_9833(b_diff)
            priv_resid[vname][mname] = {
                "myth_resid_top1": resid_132m["myth"][vname][mname]["resid_top1"],
                "mech_resid_top1": resid_132m["mech"][vname][mname]["resid_top1"],
                "diff": round(float(pt), 6),
                "boot_se": round(se, 6),
                "ci95": AP.ci_95(b_diff),
                "ci9833": ci98,
                "ci9833_half_width": round(0.5 * (ci98[1] - ci98[0]), 6),
            }
    resid_132m["privilege_myth_minus_mech"] = priv_resid

    report: Dict[str, Any] = {
        "item": "132_addons_k_to_n",
        "status": "EXPLORATORY",
        "note": "Exploratory add-ons on already-scored 975 myth229 stories; Item 132 primary JSON unchanged; spreads feed Item 133o.",
        "script_sha256": AP.sha256_file(Path(__file__).resolve()),
        "probe_module_sha256": AP.sha256_file(SCRIPT_DIR / "archetype_probe_v1.py"),
        "seeds": {"boot": SEED_BOOT, "fusion": SEED_FUSION, "resid": SEED_RESID, "null": SEED_NULL},
        "complementarity_132k": comp_132k,
        "fusion_132l": fus_132l,
        "residual_pilot_132m": resid_132m,
        "disguise_audit_132n": disguise_132n,
        "elapsed_s": round(time.time() - t0, 2),
    }
    report["findings"] = build_findings(report)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out_json.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    os.replace(tmp, args.out_json)
    print(f"ITEM132_ADDONS_DONE saved={args.out_json} elapsed={report['elapsed_s']}s", flush=True)
    for f in report["findings"]:
        print("  FINDING:", f, flush=True)


if __name__ == "__main__":
    main()
