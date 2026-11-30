#!/usr/bin/env python3
"""
Pre-Registered Item 122 — Depth Profile for the Jungian Recheck (CPU-Only).

Pre-registered STRICTLY BEFORE any deeper-layer / Wave B1 or B2 score is read.
Timing disclosure: published-30% numbers of Items 108 and 110 were already read
at 3c88038; ZERO deeper-layer, gemma4_31b, qwen38_27b, or base-model states or
scores existed or had been read when this script and the seeded split-half
manifest were committed.

Implements every clause of Item 122 (122a-122f):
  122a: Pre-stated two-sided hypothesis ("deeper is better" vs "shallower is
        better" vs "no depth effect").
  122b: Full 6-depth (15/30/50/70/85/90%) x 2-pool (mean_excl_tok0, last_token)
        profile for EVERY model: Item 108 all-triplet & lex_adv accuracy;
        Item 110 all three readings (far_vs_far gain & headroom share,
        far_vs_near diff of gains, lexically matched diff). One table per model;
        no depth omitted.
  122c: PRIMARY depth contrast = mean(70, 85, 90%) - mean(15, 30%), paired
        cluster bootstrap over identical clusters across all 5 depths (10,000
        draws; ATU types for 108, settings for 110):
          (i)  Item 108 lexically_adversarial accuracy
          (ii) Item 110 far_vs_near Jung-minus-workplace diff of gains
        Primary cell: gemma4_31b, mean_excl_tok0.
  122d: Multiplicity-controlled "sees tale type beyond words" (never from raw
        best depth):
          (i)  Bonferroni over all 12 cells (6 depths x 2 pools, alpha=0.05/12,
               two-sided 99.5833% CI > 0.50)
          (ii) Split-half: select single (depth, pool) on fixed pre-committed
               45-type select half (item122d_atu_split_half_manifest.json),
               test that single cell on the 45-type test half (95% CI > 0.50).
        Report both.
  122e: Shared or not, by depth: top-256 PCA + 10-iteration GPA consensus of
        available Sec. 4.1 models (gemma4_e4b, qwen35_9b, mistral7b, olmo3_7b,
        phi4_mini) fitted strictly on DISJOINT passages (640 role stories when
        scoring 480 ATU stories; 480 ATU stories when scoring 640 role stories).
        Label each depth "shared", "present but not shared", or "not present".
  122f: Nothing enters paper/ until author reviews. Zero story/tale text stored.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
JPL_V4 = SCRIPT_DIR.parent / "v4_reasoning_unlock"
REPO_ROOT = SCRIPT_DIR.parents[4]
SYS_ROOT = REPO_ROOT.parent
REPO_ARCH = REPO_ROOT / "bench" / "archetypes"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_item107_sec444_lexical_audit_cpu as i107  # noqa: E402
from run_exploratory_item108_110_partb_cpu import (  # noqa: E402
    _boot_type_cluster_acc,
    _cosine_sim_matrix,
    _det_seed,
    _score_atu_triplets_by_type,
    _score_item110_role_pair,
)

DEPTHS_6 = (15, 30, 50, 70, 85, 90)
SHALLOW_DEPTHS = (15, 30)
DEEP_DEPTHS = (70, 85, 90)
POOLS_2 = ("mean_excl_tok0", "last_token")
SEC41_CONSENSUS_MODELS = ("gemma4_e4b", "qwen35_9b", "mistral7b", "olmo3_7b", "phi4_mini")
EXPECTED_SPLIT_MANIFEST_SHA256 = "e1c00e5223f334ef38217f85d3b5af4639d9ba26e109961886ca5d099a1934d7"
N_BOOT = 10000


def _orthogonal_procrustes(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Orthogonal R minimizing ||A R - B||_F."""
    U, _, Vt = np.linalg.svd(A.T @ B, full_matrices=False)
    return U @ Vt


def build_disjoint_pca256_gpa_consensus(
    fit_by_model: Dict[str, np.ndarray],
    score_by_model: Dict[str, np.ndarray],
    d_out: int = 256,
    n_iters: int = 10,
) -> Tuple[np.ndarray, Dict]:
    """
    Published Sec. 4.1 pipeline (centered top-k PCA + 10-iter GPA) fitted strictly
    on fit_by_model (DISJOINT passages), then applied to score_by_model.
    """
    mkeys = sorted(fit_by_model.keys())
    assert len(mkeys) >= 2, f"Need >=2 models for consensus, got {mkeys}"
    n_fit = fit_by_model[mkeys[0]].shape[0]
    k_eff = min(d_out, n_fit - 1, min(fit_by_model[m].shape[1] for m in mkeys))

    Y_fit, Y_score, var_kept = {}, {}, {}
    for m in mkeys:
        X_f = fit_by_model[m].astype(np.float64)
        X_s = score_by_model[m].astype(np.float64)
        mu = X_f.mean(axis=0, keepdims=True)
        Xc_f = X_f - mu
        Xc_s = X_s - mu
        _, S, Vt = np.linalg.svd(Xc_f, full_matrices=False)
        V_k = Vt[:k_eff].T
        tot_var = float(np.sum(S ** 2)) + 1e-12
        var_kept[m] = round(float(np.sum(S[:k_eff] ** 2) / tot_var), 5)
        Z_f = Xc_f @ V_k
        Z_s = Xc_s @ V_k
        scale = float(np.linalg.norm(Z_f, ord="fro")) + 1e-12
        Y_fit[m] = Z_f / scale
        Y_score[m] = Z_s / scale

    ref = Y_fit[mkeys[0]].copy()
    Rs = {m: np.eye(k_eff, dtype=np.float64) for m in mkeys}
    for _ in range(n_iters):
        aligned = []
        for m in mkeys:
            R = _orthogonal_procrustes(Y_fit[m], ref)
            Rs[m] = R
            aligned.append(Y_fit[m] @ R)
        ref = np.mean(aligned, axis=0)
        ref = ref / (float(np.linalg.norm(ref, ord="fro")) + 1e-12)

    cons_score = np.mean([Y_score[m] @ Rs[m] for m in mkeys], axis=0).astype(np.float32)
    meta = {
        "models_included": mkeys,
        "n_fit_passages": int(n_fit),
        "n_score_passages": int(cons_score.shape[0]),
        "k_eff": int(k_eff),
        "gpa_iters": int(n_iters),
        "fit_var_kept_by_model": var_kept,
    }
    return cons_score, meta


def _boot_type_cluster_acc_alpha(
    hits: np.ndarray,
    cnts: np.ndarray,
    alpha: float,
    seed: int,
    n_boot: int = N_BOOT,
) -> Dict:
    """10,000-draw ATU type-cluster bootstrap two-sided (1 - alpha) CI."""
    keep = cnts > 0
    h = hits[keep].astype(np.float64)
    c = cnts[keep].astype(np.float64)
    n_t = len(h)
    if n_t == 0:
        return {"n_types": 0, "n_triplets": 0, "acc": None, "alpha": round(alpha, 6), "ci": [None, None], "ci_gt_050": False}
    obs = float(h.sum() / c.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_t, size=(n_boot, n_t))
    boots = h[idx].sum(axis=1) / np.maximum(1.0, c[idx].sum(axis=1))
    lo = float(np.percentile(boots, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boots, 100.0 * (1.0 - alpha / 2.0)))
    return {
        "n_types": int(n_t),
        "n_triplets": int(c.sum()),
        "acc": round(obs, 5),
        "alpha": round(float(alpha), 6),
        "ci": [round(lo, 5), round(hi, 5)],
        "ci_gt_050": bool(lo > 0.50),
    }


def _paired_depth_contrast_108(
    hits_by_d: Dict[int, np.ndarray],
    cnts_ref: np.ndarray,
    seed: int,
    n_boot: int = N_BOOT,
) -> Dict:
    """Item 122c(i): mean(70, 85, 90%) - mean(15, 30%) paired over identical ATU type clusters."""
    keep = cnts_ref > 0
    c = cnts_ref[keep].astype(np.float64)
    h = {d: hits_by_d[d][keep].astype(np.float64) for d in SHALLOW_DEPTHS + DEEP_DEPTHS}
    n_t = len(c)
    tot = max(1.0, float(c.sum()))
    acc_d = {d: float(h[d].sum() / tot) for d in SHALLOW_DEPTHS + DEEP_DEPTHS}
    deep_obs = float(np.mean([acc_d[d] for d in DEEP_DEPTHS]))
    shal_obs = float(np.mean([acc_d[d] for d in SHALLOW_DEPTHS]))
    diff_obs = deep_obs - shal_obs

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_t, size=(n_boot, n_t))
    den = np.maximum(1.0, c[idx].sum(axis=1))
    bs_deep = sum(h[d][idx].sum(axis=1) / den for d in DEEP_DEPTHS) / float(len(DEEP_DEPTHS))
    bs_shal = sum(h[d][idx].sum(axis=1) / den for d in SHALLOW_DEPTHS) / float(len(SHALLOW_DEPTHS))
    bs_diff = bs_deep - bs_shal
    lo, hi = float(np.percentile(bs_diff, 2.5)), float(np.percentile(bs_diff, 97.5))
    verdict = "deeper is better" if lo > 0.0 else ("shallower is better" if hi < 0.0 else "no depth effect")
    return {
        "n_types": int(n_t),
        "n_triplets": int(tot),
        "shallow_15_30_mean": round(shal_obs, 5),
        "deep_70_85_90_mean": round(deep_obs, 5),
        "deep_minus_shallow": round(diff_obs, 5),
        "ci95": [round(lo, 5), round(hi, 5)],
        "ci95_excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "verdict_122c": verdict,
    }


def _paired_depth_contrast_110_fvn(
    dd_by_d: Dict[int, np.ndarray],
    seed: int,
    n_boot: int = N_BOOT,
) -> Dict:
    """
    Item 122c(ii): mean(70, 85, 90%) - mean(15, 30%) on Item 110 far_vs_near
    Jung-minus-workplace diff of gains, paired over identical 40 setting clusters
    at every depth (matching Item 110's exact setting-paired dd = dj - dw).
    """
    n_s = len(dd_by_d[15])
    deep_s = np.mean([dd_by_d[d] for d in DEEP_DEPTHS], axis=0)
    shal_s = np.mean([dd_by_d[d] for d in SHALLOW_DEPTHS], axis=0)
    diff_s = deep_s - shal_s

    deep_obs = float(deep_s.mean())
    shal_obs = float(shal_s.mean())
    diff_obs = float(diff_s.mean())

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_s, size=(n_boot, n_s))
    bs_diff = diff_s[idx].mean(axis=1)
    lo, hi = float(np.percentile(bs_diff, 2.5)), float(np.percentile(bs_diff, 97.5))
    verdict = "deeper is better" if lo > 0.0 else ("shallower is better" if hi < 0.0 else "no depth effect")
    return {
        "n_setting_clusters": int(n_s),
        "shallow_15_30_mean": round(shal_obs, 5),
        "deep_70_85_90_mean": round(deep_obs, 5),
        "deep_minus_shallow": round(diff_obs, 5),
        "ci95": [round(lo, 5), round(hi, 5)],
        "ci95_excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "verdict_122c": verdict,
    }


def _evaluate_one_model_6x2(
    mkey: str,
    atu_vecs: Dict[str, Dict[int, np.ndarray]],
    jung_vecs: Dict[str, Dict[int, np.ndarray]],
    work_vecs: Dict[str, Dict[int, np.ndarray]],
    S_tfidf_atu: np.ndarray,
    atu_ids: np.ndarray,
    prov_g: np.ndarray,
    raw_p: np.ndarray,
    divs: np.ndarray,
    select_types_set: set,
    test_types_set: set,
    Sj_tf: np.ndarray,
    Sw_tf: np.ndarray,
    j_s: np.ndarray,
    j_r: np.ndarray,
    w_s: np.ndarray,
    w_r: np.ndarray,
    aj_t_fvn: np.ndarray,
    aw_t_fvn: np.ndarray,
) -> Dict:
    """Compute complete 122b, 122c, and 122d tables for one model (or disjoint consensus)."""
    profile_122b = {pk: {} for pk in POOLS_2}
    bonf12_cells = {}
    select_half_scores = {}
    raw_adv_hits = {pk: {} for pk in POOLS_2}
    raw_adv_cnts_ref = None
    multi_types_ref = None
    fvn_dd_by_pool_d = {pk: {} for pk in POOLS_2}

    for pk in POOLS_2:
        for d in DEPTHS_6:
            dkey = f"d{d}"
            # --- Item 108 ---
            S_atu = _cosine_sim_matrix(atu_vecs[pk][d])
            raw108 = _score_atu_triplets_by_type(S_atu, S_tfidf_atu, atu_ids, prov_g, raw_p, divs)
            if multi_types_ref is None:
                multi_types_ref = list(raw108["multi_types"])
                raw_adv_cnts_ref = raw108["cnts"]["lexically_adversarial"].copy()
            h_adv = raw108["hits"]["lexically_adversarial"]
            c_adv = raw108["cnts"]["lexically_adversarial"]
            raw_adv_hits[pk][d] = h_adv

            r108_all = _boot_type_cluster_acc(
                raw108["hits"]["all_triplets"], raw108["cnts"]["all_triplets"], _det_seed(f"122|108|{mkey}|{pk}|{d}|all"), N_BOOT
            )
            r108_adv = _boot_type_cluster_acc(
                h_adv, c_adv, _det_seed(f"122|108|{mkey}|{pk}|{d}|lex_adv"), N_BOOT
            )
            r108_adv_bonf12 = _boot_type_cluster_acc_alpha(
                h_adv, c_adv, alpha=0.05 / 12.0, seed=_det_seed(f"122|bonf12|{mkey}|{pk}|{d}"), n_boot=N_BOOT
            )
            bonf12_cells[f"{pk}__{dkey}"] = r108_adv_bonf12

            # Split-half select score (strictly select_types_set ONLY; zero test peeking!)
            sel_mask_t = np.array([t in select_types_set for t in multi_types_ref], dtype=bool)
            sel_cnt = int(c_adv[sel_mask_t].sum())
            sel_acc = float(h_adv[sel_mask_t].sum() / max(1, sel_cnt))
            select_half_scores[(pk, d)] = {
                "select_acc": round(sel_acc, 5),
                "n_select_triplets": sel_cnt,
            }

            # --- Item 110 (exact 3 readings + headroom share per 121a/121b + 122b) ---
            Sj_m = _cosine_sim_matrix(jung_vecs[pk][d])
            Sw_m = _cosine_sim_matrix(work_vecs[pk][d])
            r110 = _score_item110_role_pair(Sj_m, Sw_m, Sj_tf, Sw_tf, j_s, j_r, w_s, w_r, seed_tag=f"122|{mkey}|{pk}|{d}")

            # Store per-setting far_vs_near diff of gains for exact paired 122c(ii)
            rj_m = i107._score_triplets_by_setting(Sj_m, j_s, j_r, tie_val=0.5)
            rw_m = i107._score_triplets_by_setting(Sw_m, w_s, w_r, tie_val=0.5)
            fvn_dd_by_pool_d[pk][d] = (rj_m["far_vs_near"]["acc_by_setting"] - aj_t_fvn) - (
                rw_m["far_vs_near"]["acc_by_setting"] - aw_t_fvn
            )

            profile_122b[pk][dkey] = {
                "item108_all": r108_all,
                "item108_lex_adv": r108_adv,
                "item108_lex_adv_bonf12": r108_adv_bonf12,
                "item110_far_vs_far": r110["far_vs_far_any_other_s"],
                "item110_far_vs_near": r110["far_vs_near"],
                "item110_lexically_matched_far_vs_far": r110["lexically_matched_reweighted_far_vs_far"],
            }

    # --- Item 122c: PRIMARY depth contrast mean(70/85/90) - mean(15/30) ---
    depth_contrasts_122c = {}
    for pk in POOLS_2:
        c108 = _paired_depth_contrast_108(
            {d: raw_adv_hits[pk][d] for d in SHALLOW_DEPTHS + DEEP_DEPTHS},
            raw_adv_cnts_ref,
            seed=_det_seed(f"122c|108|{mkey}|{pk}"),
            n_boot=N_BOOT,
        )
        c110 = _paired_depth_contrast_110_fvn(
            {d: fvn_dd_by_pool_d[pk][d] for d in SHALLOW_DEPTHS + DEEP_DEPTHS},
            seed=_det_seed(f"122c|110|{mkey}|{pk}"),
            n_boot=N_BOOT,
        )
        depth_contrasts_122c[pk] = {
            "item108_lex_adv_deep_minus_shallow": c108,
            "item110_far_vs_near_diff_of_gains_deep_minus_shallow": c110,
        }

    # --- Item 122d: Multiplicity-controlled "sees tale type beyond words" ---
    passing_bonf12_cells = [k for k, v in bonf12_cells.items() if v["ci_gt_050"]]
    passing_bonf12_depths = sorted({int(k.split("__d")[1]) for k in passing_bonf12_cells})

    chosen_pk, chosen_d = max(
        select_half_scores.keys(),
        key=lambda kd: (select_half_scores[kd]["select_acc"], 1 if kd[0] == "mean_excl_tok0" else 0, -kd[1]),
    )
    tst_mask_t = np.array([t in test_types_set for t in multi_types_ref], dtype=bool)
    split_test_eval = _boot_type_cluster_acc_alpha(
        raw_adv_hits[chosen_pk][chosen_d][tst_mask_t],
        raw_adv_cnts_ref[tst_mask_t],
        alpha=0.05,
        seed=_det_seed(f"122d|split_test|{mkey}|{chosen_pk}|{chosen_d}"),
        n_boot=N_BOOT,
    )

    verdict_122d = {
        "criterion_i_bonferroni_12": {
            "n_cells_searched": 12,
            "alpha_per_cell": round(0.05 / 12.0, 6),
            "passes": bool(len(passing_bonf12_cells) > 0),
            "passing_cells": passing_bonf12_cells,
            "passing_depths": passing_bonf12_depths,
        },
        "criterion_ii_split_half": {
            "chosen_on_select_half": {
                "pool": chosen_pk,
                "depth": f"d{chosen_d}",
                "select_half_acc": select_half_scores[(chosen_pk, chosen_d)]["select_acc"],
                "n_select_triplets": select_half_scores[(chosen_pk, chosen_d)]["n_select_triplets"],
            },
            "test_half_eval_single_cell": split_test_eval,
            "passes": bool(split_test_eval["ci_gt_050"]),
        },
        "sees_tale_type_beyond_words_122d": bool(len(passing_bonf12_cells) > 0 or split_test_eval["ci_gt_050"]),
    }

    return {
        "model": mkey,
        "profile_122b_by_pool_depth": profile_122b,
        "depth_contrasts_122c": depth_contrasts_122c,
        "verdict_122d": verdict_122d,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states-dir", type=Path, required=True, help="Directory with Wave B1/B2 *_108_110.npz files")
    ap.add_argument("--folk-dir", type=Path, default=SYS_ROOT / "datasets" / "folklore_local_data")
    ap.add_argument("--split-manifest", type=Path, default=JPL_V4 / "item122d_atu_split_half_manifest.json")
    ap.add_argument(
        "--models",
        type=str,
        default="gemma4_31b,qwen38_27b,gemma4_e4b,qwen35_9b,mistral7b,olmo3_7b,qwen3_06b,phi4_mini",
    )
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "prereg_item122_depth_profile_report.json")
    args = ap.parse_args()

    t0 = time.time()
    man_bytes = args.split_manifest.read_bytes()
    man_sha = hashlib.sha256(man_bytes).hexdigest()
    assert man_sha == EXPECTED_SPLIT_MANIFEST_SHA256, (
        f"Split-half manifest SHA mismatch: {man_sha} != {EXPECTED_SPLIT_MANIFEST_SHA256}"
    )
    split_man = json.loads(man_bytes.decode("utf-8"))
    select_types_set = set(split_man["select_half_atu_ids"])
    test_types_set = set(split_man["test_half_atu_ids"])

    # Load ATU 480 included excerpts (zero text stored in report)
    aft_all = json.loads((args.folk_dir / "aft_real_myths_500.json").read_text(encoding="utf-8"))
    manifest = json.loads((REPO_ARCH / "selfshape/aft_clean248_manifest.json").read_text(encoding="utf-8"))
    keep480 = np.array([bool(m["included"]) for m in manifest], dtype=bool)
    aft_480 = [r for r, k in zip(aft_all, keep480) if k]
    assert len(aft_480) == 480
    atu_ids = np.array([str(r["atu_id"]) for r in aft_480])
    prov_g = np.array([str(r["adjudicated_provenance"]) for r in aft_480])
    raw_p = np.array([str(r["provenance"]) for r in aft_480])
    divs = np.array([str(r["division"]) for r in aft_480])
    S_tfidf_atu = i107._tfidf_cosine_matrix([str(r["text"]) for r in aft_480])

    # Load Sec. 4.4.4 role stories (320 Jung + 320 workplace; zero text stored)
    j_rows = json.loads((REPO_ARCH / "selfshape/named_arch235_data.json").read_text(encoding="utf-8"))
    w_rows = json.loads((REPO_ARCH / "selfshape/nonjung_roles237_data.json").read_text(encoding="utf-8"))
    if isinstance(j_rows, dict) and "stories" in j_rows:
        j_rows = j_rows["stories"]
    if isinstance(w_rows, dict) and "stories" in w_rows:
        w_rows = w_rows["stories"]
    j_s = np.array([int(r["setting_id"]) for r in j_rows], dtype=np.int32)
    j_rn = sorted({str(r["archetype"]) for r in j_rows})
    j_r = np.array([j_rn.index(str(r["archetype"])) for r in j_rows], dtype=np.int32)
    w_s = np.array([int(r["setting_id"]) for r in w_rows], dtype=np.int32)
    w_rn = sorted({str(r["role"]) for r in w_rows})
    w_r = np.array([w_rn.index(str(r["role"])) for r in w_rows], dtype=np.int32)
    Sj_tf = i107._tfidf_cosine_matrix([str(r["text"]) for r in j_rows])
    Sw_tf = i107._tfidf_cosine_matrix([str(r["text"]) for r in w_rows])
    aj_t_fvn = i107._score_triplets_by_setting(Sj_tf, j_s, j_r, tie_val=0.5)["far_vs_near"]["acc_by_setting"]
    aw_t_fvn = i107._score_triplets_by_setting(Sw_tf, w_s, w_r, tie_val=0.5)["far_vs_near"]["acc_by_setting"]

    req_models = [m.strip() for m in args.models.split(",") if m.strip()]
    unpacked_all = {}
    by_model = {}
    for mkey in req_models:
        p = args.states_dir / f"{mkey}_108_110.npz"
        if not p.exists():
            print(f"[ITEM122:WARN] Missing {p}; skipping {mkey}", flush=True)
            continue
        npz = np.load(p)
        atu_d, j_d, w_d = {pk: {} for pk in POOLS_2}, {pk: {} for pk in POOLS_2}, {pk: {} for pk in POOLS_2}
        for pk in POOLS_2:
            pt = "mean" if pk == "mean_excl_tok0" else "last"
            for d in DEPTHS_6:
                atu_d[pk][d] = npz[f"atu_{pt}_{d}"].astype(np.float32)
                j_d[pk][d] = npz[f"jung_{pt}_{d}"].astype(np.float32)
                w_d[pk][d] = npz[f"work_{pt}_{d}"].astype(np.float32)
        unpacked_all[mkey] = (atu_d, j_d, w_d)
        print(f"[ITEM122] Scoring {mkey} across 6 depths x 2 pools...", flush=True)
        by_model[mkey] = _evaluate_one_model_6x2(
            mkey, atu_d, j_d, w_d,
            S_tfidf_atu, atu_ids, prov_g, raw_p, divs,
            select_types_set, test_types_set,
            Sj_tf, Sw_tf, j_s, j_r, w_s, w_r, aj_t_fvn, aw_t_fvn,
        )

    # --- Item 122e: Shared or not, by depth (Sec. 4.1 consensus fitted on DISJOINT passages) ---
    avail_sec41 = [m for m in SEC41_CONSENSUS_MODELS if m in unpacked_all]
    consensus_res = None
    shared_by_depth_122e = {}
    disjoint_fit_meta = {
        "atu_scoring_fit_on": "640_role_stories_disjoint_from_ATU",
        "role_scoring_fit_on": "480_ATU_stories_disjoint_from_roles",
        "by_pool_depth": {},
    }
    if len(avail_sec41) >= 2:
        cons_atu = {pk: {} for pk in POOLS_2}
        cons_j = {pk: {} for pk in POOLS_2}
        cons_w = {pk: {} for pk in POOLS_2}
        for pk in POOLS_2:
            disjoint_fit_meta["by_pool_depth"][pk] = {}
            for d in DEPTHS_6:
                fit_roles = {
                    m: np.concatenate([unpacked_all[m][1][pk][d], unpacked_all[m][2][pk][d]], axis=0)
                    for m in avail_sec41
                }
                sc_atu = {m: unpacked_all[m][0][pk][d] for m in avail_sec41}
                c_atu, meta_atu = build_disjoint_pca256_gpa_consensus(fit_roles, sc_atu, d_out=256, n_iters=10)
                cons_atu[pk][d] = c_atu

                fit_atu = {m: unpacked_all[m][0][pk][d] for m in avail_sec41}
                sc_roles = {
                    m: np.concatenate([unpacked_all[m][1][pk][d], unpacked_all[m][2][pk][d]], axis=0)
                    for m in avail_sec41
                }
                c_roles, meta_roles = build_disjoint_pca256_gpa_consensus(fit_atu, sc_roles, d_out=256, n_iters=10)
                cons_j[pk][d] = c_roles[: len(j_rows)]
                cons_w[pk][d] = c_roles[len(j_rows) :]
                disjoint_fit_meta["by_pool_depth"][pk][f"d{d}"] = {
                    "atu_fit_meta": meta_atu,
                    "roles_fit_meta": meta_roles,
                }
        print(f"[ITEM122e] Scoring disjoint Sec. 4.1 consensus ({avail_sec41}) across 6 depths x 2 pools...", flush=True)
        consensus_res = _evaluate_one_model_6x2(
            "sec41_disjoint_consensus", cons_atu, cons_j, cons_w,
            S_tfidf_atu, atu_ids, prov_g, raw_p, divs,
            select_types_set, test_types_set,
            Sj_tf, Sw_tf, j_s, j_r, w_s, w_r, aj_t_fvn, aw_t_fvn,
        )

        vc = consensus_res["verdict_122d"]
        cons_split_d = int(vc["criterion_ii_split_half"]["chosen_on_select_half"]["depth"][1:])
        cons_split_pass = bool(vc["criterion_ii_split_half"]["passes"])
        for d in DEPTHS_6:
            dkey = f"d{d}"
            cons_passes_d = (d in vc["criterion_i_bonferroni_12"]["passing_depths"]) or (cons_split_pass and cons_split_d == d)
            singles_passing_d = []
            for mkey, mv in by_model.items():
                v = mv["verdict_122d"]
                sp_d = int(v["criterion_ii_split_half"]["chosen_on_select_half"]["depth"][1:])
                sp_p = bool(v["criterion_ii_split_half"]["passes"])
                if (d in v["criterion_i_bonferroni_12"]["passing_depths"]) or (sp_p and sp_d == d):
                    singles_passing_d.append(mkey)
            lbl = "shared" if cons_passes_d else ("present but not shared" if singles_passing_d else "not present")
            shared_by_depth_122e[dkey] = {
                "label_122e": lbl,
                "consensus_passes_122d_at_depth": bool(cons_passes_d),
                "single_models_passing_122d_at_depth": singles_passing_d,
            }

    primary_122c = None
    findings = []
    if "gemma4_31b" in by_model:
        g_c = by_model["gemma4_31b"]["depth_contrasts_122c"]["mean_excl_tok0"]
        primary_122c = {
            "primary_cell": "gemma4_31b / mean_excl_tok0",
            "item108_lex_adv": g_c["item108_lex_adv_deep_minus_shallow"],
            "item110_far_vs_near_diff_of_gains": g_c["item110_far_vs_near_diff_of_gains_deep_minus_shallow"],
        }
        c1 = g_c["item108_lex_adv_deep_minus_shallow"]
        c2 = g_c["item110_far_vs_near_diff_of_gains_deep_minus_shallow"]
        findings.append(
            f"Item 122c PRIMARY (gemma4_31b, mean_excl_tok0, mean[70/85/90%] - mean[15/30%]): "
            f"Item 108 lex_adv = {c1['deep_minus_shallow']:+.5f} {c1['ci95']} -> '{c1['verdict_122c']}' "
            f"(deep {c1['deep_70_85_90_mean']:.4f} vs shallow {c1['shallow_15_30_mean']:.4f}); "
            f"Item 110 far_vs_near diff_of_gains = {c2['deep_minus_shallow']:+.5f} {c2['ci95']} -> '{c2['verdict_122c']}' "
            f"(deep {c2['deep_70_85_90_mean']:+.4f} vs shallow {c2['shallow_15_30_mean']:+.4f})."
        )
    for mkey, mv in by_model.items():
        v = mv["verdict_122d"]
        sp = v["criterion_ii_split_half"]
        findings.append(
            f"Item 122d {mkey}: sees_tale_type_beyond_words={v['sees_tale_type_beyond_words_122d']} "
            f"(Bonf-12 pass={v['criterion_i_bonferroni_12']['passes']} cells={v['criterion_i_bonferroni_12']['passing_cells']}; "
            f"split-half chosen={sp['chosen_on_select_half']['pool']}/{sp['chosen_on_select_half']['depth']} "
            f"test_acc={sp['test_half_eval_single_cell']['acc']} {sp['test_half_eval_single_cell']['ci']} pass={sp['passes']})."
        )
    if consensus_res is not None:
        vc = consensus_res["verdict_122d"]
        findings.append(
            f"Item 122e Sec. 4.1 disjoint consensus ({avail_sec41}): "
            f"sees_tale_type_beyond_words={vc['sees_tale_type_beyond_words_122d']} | "
            f"by_depth={ {dk: shared_by_depth_122e[dk]['label_122e'] for dk in shared_by_depth_122e} }."
        )

    report = {
        "status": "COMPLETE",
        "pre_registered": True,
        "item": "Item 122 (122a-122f) — Depth Profile for the Jungian Recheck (CPU-Only, 6 depths x 2 pools)",
        "timing_disclosure": (
            "Published-30% numbers of Items 108 and 110 were already read at 3c88038 when Item 122 and "
            "item122d_atu_split_half_manifest.json were committed; ZERO deeper-layer, gemma4_31b, "
            "qwen38_27b, or base-model states or scores existed or had been read at registration time."
        ),
        "hypothesis_122a": {
            "author_hypothesis": "Structure beyond word overlap (tale type, and Jung-inspired roles relative to workplace roles) is stronger in deeper layers than at 30%.",
            "two_sided_alternatives": ["deeper is better", "shallower is better", "no depth effect"],
        },
        "split_half_manifest_sha256": man_sha,
        "zero_folktale_or_story_text_stored": True,
        "item110_ceiling_caveat_121b": (
            "Workplace model accuracy on far_vs_far is typically 0.90-0.97 near ceiling, so raw (model - TF-IDF) "
            "gain is capped; headroom share (model - tfidf)/(1 - tfidf), far_vs_near diff of gains, and lexically "
            "matched far_vs_far are reported alongside in every cell."
        ),
        "primary_depth_contrast_122c": primary_122c,
        "by_model": by_model,
        "sec41_disjoint_consensus_122e": consensus_res,
        "disjoint_consensus_fit_meta_122e": disjoint_fit_meta,
        "shared_or_not_by_depth_122e": shared_by_depth_122e,
        "findings_dynamic_item99": findings,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_sec": round(time.time() - t0, 2),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[ITEM122 DONE] Saved -> {args.out_json} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
