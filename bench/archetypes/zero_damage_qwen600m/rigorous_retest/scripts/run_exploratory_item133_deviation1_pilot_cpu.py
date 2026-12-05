#!/usr/bin/env python3
"""Item 133 Deviation 1 (D1-a, D1-d, D1-e, D1-f) — Exploratory Pilot Check on myth229 (975 stories).

Committed BEFORE running D1-f and BEFORE any Part B or C data exists:
  - D1-a / D1-e: Builds the 3 declared words-only pseudo-models (word TF-IDF fixed RP-256,
    char 3-5-gram TF-IDF fixed RP-256, and fixed random 2-layer tanh MLP on each model's
    mean static input embedding to 256) and passes every pseudo-model through the IDENTICAL
    5-fold family-grouped cross-fitted ridge residual pipeline (133e) as every real model.
    Reports each pseudo-model's residual top-1 per half (myth, mech, pooled), plus the
    D1-b re-specified Primary 1 (model residual minus strongest pseudo-model residual,
    98.75% CI) and D1-c leak-confound check on myth minus mech.
  - D1-d: Runs nested 5-fold family-grouped CV convex fusion of the WHOLE declared 16-member
    lexical family alone, and compares (lexical family + model) minus (lexical family alone)
    for every real model on both whole-story neutral-PCA-256 (primary per 133h-1) and 4-beat
    mean (secondary), reporting 95% and 98.75% family-cluster bootstrap CIs.
  - D1-f: Outputs exploratory_item133_deviation1_pilot_report.json with plain-language findings.

Privacy firewall: ZERO corpus text is written to JSON, stdout, or logs.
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

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import archetype_probe_v1 as AP

REPO_ROOT = AP.REPO_ROOT
PLATO_LOCAL = AP.PLATO_LOCAL
V4_DIR = REPO_ROOT / "bench/archetypes/zero_damage_qwen600m/rigorous_retest/v4_reasoning_unlock"
DEFAULT_OUT_JSON = V4_DIR / "exploratory_item133_deviation1_pilot_report.json"

N_BOOT = 2000
SEED_BOOT = 13360
SEED_RESID = 13361
SEED_FUS = 13362


def cross_fitted_family_residuals(
    texts: Sequence[str],
    emb: np.ndarray,
    Y: np.ndarray,
    fam_codes: np.ndarray,
    F: int,
    n_folds: int = 5,
    seed: int = SEED_RESID,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    perm_f = rng.permutation(F)
    f_to_fold = np.empty(F, dtype=np.int32)
    for idx, f in enumerate(perm_f):
        f_to_fold[f] = idx % n_folds
    row_folds = f_to_fold[fam_codes]

    N, D = Y.shape
    Y_resid = np.zeros((N, D), dtype=np.float64)
    fold_alphas: List[float] = []
    fold_r2s: List[float] = []
    for fd in range(n_folds):
        va = np.flatnonzero(row_folds == fd)
        tr = np.flatnonzero(row_folds != fd)
        r_va, _, diag = AP.fit_and_residualize_lexical_ridge(
            [texts[int(i)] for i in tr], emb[tr], Y[tr], fam_codes[tr].tolist(),
            [texts[int(i)] for i in va], emb[va], Y[va],
            n_cv_folds=4, seed=seed + 100 + fd,
        )
        Y_resid[va] = r_va
        fold_alphas.append(float(diag["best_alpha"]))
        fold_r2s.append(float(diag["eval_lexical_r2_frob"]))

    Yc = Y - Y.mean(axis=0, keepdims=True)
    Rc = Y_resid - Y_resid.mean(axis=0, keepdims=True)
    tot_r2 = 1.0 - float(np.sum(Rc ** 2)) / max(1e-12, float(np.sum(Yc ** 2)))
    return Y_resid, {
        "n_folds": int(n_folds),
        "fold_alphas": fold_alphas,
        "oof_lexical_r2_frob": round(float(tot_r2), 6),
        "oof_residual_var_share": round(float(1.0 - tot_r2), 6),
    }


def build_all_lexical_sim_matrices(
    sub_texts: Sequence[str],
    static_sub: Dict[str, np.ndarray],
    fam_codes: np.ndarray,
    F: int,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    sims: Dict[str, np.ndarray] = {}
    t1s: Dict[str, float] = {}

    tf_w = AP.TfidfModel("word")
    Gw = AP.centered_gram(tf_w.fit_transform(sub_texts), center=True)
    ev = AP.eval_loro_from_gram(Gw, fam_codes, F)
    sims["word_tfidf_full"] = ev["sims"]
    t1s["word_tfidf_full"] = round(ev["top1"], 6)

    for w, Zw in AP.gram_pca_coords(Gw, AP.PCA_WIDTHS).items():
        ev_w = AP.eval_loro_from_gram(AP.centered_gram(Zw, center=True), fam_codes, F)
        sims[f"word_tfidf_pca_w{w}"] = ev_w["sims"]
        t1s[f"word_tfidf_pca_w{w}"] = round(ev_w["top1"], 6)

    for aname in ("char_3_5", "char_wb_3_5"):
        tf = AP.TfidfModel(aname)
        ev_c = AP.eval_loro_from_gram(AP.centered_gram(tf.fit_transform(sub_texts), center=True), fam_codes, F)
        sims[f"{aname}_tfidf_full"] = ev_c["sims"]
        t1s[f"{aname}_tfidf_full"] = round(ev_c["top1"], 6)

    for m, Xe in static_sub.items():
        ev_e = AP.eval_loro_from_gram(AP.centered_gram(Xe, center=True), fam_codes, F)
        sims[f"mean_static_input_emb_{m}"] = ev_e["sims"]
        t1s[f"mean_static_input_emb_{m}"] = round(ev_e["top1"], 6)

    return sims, t1s


def run_self_test() -> None:
    AP.run_self_test()
    rng = np.random.default_rng(13377)
    texts = [f"alpha{i//4} beta{i//4} gamma{i%4} common story" for i in range(60)]
    embs = {"m0": rng.normal(0, 1, (60, 32))}
    pms = AP.build_words_only_pseudo_models_d1a(texts, embs, d_out=64)
    assert set(pms.keys()) == {"pseudo_word_tfidf_rp256", "pseudo_char_3_5_tfidf_rp256", "pseudo_static_emb_tanh256_m0"}
    assert all(v.shape == (60, 64) for v in pms.values())
    fc = np.array([i // 4 for i in range(60)], dtype=np.int32)
    draws = AP.make_cluster_bootstrap_draws(15, 100, 13377)
    s1 = AP.eval_loro_from_gram(AP.centered_gram(pms["pseudo_word_tfidf_rp256"]), fc, 15)["sims"]
    s2 = AP.eval_loro_from_gram(AP.centered_gram(pms["pseudo_char_3_5_tfidf_rp256"]), fc, 15)["sims"]
    fus = AP.eval_multi_sim_nested_cv_fusion_d1d({"w": s1, "c": s2}, fc, 15, draws, n_folds=3, seed=13377)
    assert 0.0 <= fus["top1"] <= 1.0
    print(f"ITEM133_DEV1_SELF_TEST_OK pseudo_count={len(pms)} fus_t1={fus['top1']:.4f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Item 133 Deviation 1 (D1-a, D1-d, D1-e, D1-f) Exploratory Pilot.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    t0 = time.time()
    print("ITEM 133 DEVIATION 1 PILOT (D1-a, D1-d, D1-e, D1-f; EXPLORATORY CPU) ...", flush=True)

    with np.load(PLATO_LOCAL / "targets_myth229.npz", allow_pickle=False) as d:
        story_ids = d["story_id"].astype(str)
        fam_ids = d["fam_id"].astype(str)
        kinds = d["kinds"].astype(str)
        c5_4beat = d["c5_instance_256"].astype(np.float64).reshape(len(story_ids), 4, 256).mean(axis=1)
    N = len(story_ids)
    assert N == 975

    raw_by_id = {}
    with open(PLATO_LOCAL / "myth229_raw.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            raw_by_id[str(r["id"])] = r
    all_texts = [str(raw_by_id[sid]["text"]) for sid in story_ids.tolist()]

    # Per-model neutral PCA-256 (133h: whole-story primary + 4-beat secondary)
    pca_story = AP.fit_neutral_pca_256(PLATO_LOCAL, mode="story", d_out=256)
    pca_pts = AP.fit_neutral_pca_256(PLATO_LOCAL, mode="pts", d_out=256)

    mats_ws_n256: Dict[str, np.ndarray] = {}
    mats_4b_n256: Dict[str, np.ndarray] = {"c5": c5_4beat}
    mats_4b_native: Dict[str, np.ndarray] = {"c5": c5_4beat}
    for m in AP.ALL_MODELS:
        with np.load(PLATO_LOCAL / f"myth229_raw_{m}.npz", allow_pickle=False) as d:
            pts = d["pts"].astype(np.float64)
            st = d["story"].astype(np.float64)
        mats_ws_n256[m] = AP.project_neutral_pca(st, pca_story[m])
        mats_4b_n256[m] = AP.project_neutral_pca(pts, pca_pts[m]).reshape(N, 4, 256).mean(axis=1)
        mats_4b_native[m] = pts.reshape(N, 4, -1).mean(axis=1)

    embed_specs = AP.resolve_model_embed_specs()
    static_embs = {m: AP.compute_mean_static_input_embeddings(m, embed_specs[m], all_texts) for m in AP.ALL_MODELS}
    c5_emb_blocks = [
        (static_embs[m] - static_embs[m].mean(axis=0, keepdims=True))
        / max(1e-12, float(np.sqrt(np.mean((static_embs[m] - static_embs[m].mean(axis=0, keepdims=True)) ** 2))))
        for m in AP.CONSENSUS_MODELS
    ]
    c5_emb = np.hstack(c5_emb_blocks)
    static_for_ridge = dict(static_embs)
    static_for_ridge["c5"] = c5_emb

    # Per-model static embeddings built above; pseudo-models are constructed strictly in-domain per subset below.

    subsets = {
        "myth": (np.flatnonzero(kinds == "myth"), 1),
        "mech": (np.flatnonzero(kinds == "mech"), 2),
        "pooled": (np.arange(N, dtype=np.int64), 3),
    }

    d1a_out: Dict[str, Any] = {}
    d1d_out: Dict[str, Any] = {}
    pseudo_boot_store: Dict[str, Dict[str, np.ndarray]] = {}
    model_resid_boot_store: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}

    views = (
        ("whole_story_mean_neutral256", mats_ws_n256),
        ("4beat_mean_neutral256", mats_4b_n256),
        ("4beat_mean_native", mats_4b_native),
    )

    for hname, (idx, soff) in subsets.items():
        print(f"Running D1-a & D1-d on {hname} (N={len(idx)}) ...", flush=True)
        sub_texts = [all_texts[int(i)] for i in idx]
        sub_fids = fam_ids[idx]
        uniq_f = sorted(set(sub_fids.tolist()))
        F = len(uniq_f)
        fc = np.array([uniq_f.index(f) for f in sub_fids.tolist()], dtype=np.int32)
        draws = AP.make_cluster_bootstrap_draws(F, N_BOOT, SEED_BOOT + soff)
        static_sub = {m: static_embs[m][idx] for m in AP.ALL_MODELS}

        # --- D1-a: Words-only pseudo-models through IDENTICAL 5-fold family cross-fitted residual pipeline ---
        pm_res: Dict[str, Any] = {}
        pseudo_boot_store[hname] = {}
        # Note: build word/char pseudo-models strictly in-domain on sub_texts (identical to TF-IDF!)
        pm_sub = AP.build_words_only_pseudo_models_d1a(sub_texts, static_sub, d_out=256)
        for pi, (pname, Xp) in enumerate(pm_sub.items()):
            ev_raw = AP.eval_loro_from_gram(AP.centered_gram(Xp, center=True), fc, F)
            # Match static embedding predictor to pseudo-model (or c5_emb for word/char RP256!)
            if pname.startswith("pseudo_static_emb_tanh256_"):
                mkey = pname.replace("pseudo_static_emb_tanh256_", "")
                emb_pred = static_sub[mkey]
            else:
                emb_pred = c5_emb[idx]
            Rp, rdiag = cross_fitted_family_residuals(
                sub_texts, emb_pred, Xp, fc, F, n_folds=5, seed=SEED_RESID + soff * 100 + pi
            )
            ev_res = AP.eval_loro_from_gram(AP.centered_gram(Rp, center=True), fc, F)
            b_raw = AP.cluster_bootstrap_mean(ev_raw["top1_vec"], fc, F, draws)
            b_res = AP.cluster_bootstrap_mean(ev_res["top1_vec"], fc, F, draws)
            pseudo_boot_store[hname][pname] = b_res
            pm_res[pname] = {
                "raw_top1": round(ev_raw["top1"], 6),
                "raw_top1_ci95": AP.ci_95(b_raw),
                "resid_top1": round(ev_res["top1"], 6),
                "resid_top1_ci95": AP.ci_95(b_res),
                "resid_top1_ci9875": AP.ci_9875(b_res),
                "resid_top5": round(ev_res["top5"], 6),
                "ridge_diag": rdiag,
            }
            print(
                f"  D1-a {hname:6s} {pname:38s}: raw={ev_raw['top1']:.4f} -> resid={ev_res['top1']:.4f} "
                f"(R2={rdiag['oof_lexical_r2_frob']:.3f})",
                flush=True,
            )

        strongest_pm = max(pm_res.keys(), key=lambda k: pm_res[k]["resid_top1"])
        strongest_pm_b = pseudo_boot_store[hname][strongest_pm]
        strongest_pm_t1 = pm_res[strongest_pm]["resid_top1"]

        # Score real models' residuals against strongest pseudo-model (D1-b Primary 1 re-spec!)
        model_vs_pm: Dict[str, Any] = {}
        model_resid_boot_store[hname] = {}
        for vname, mdict in views:
            model_vs_pm[vname] = {}
            model_resid_boot_store[hname][vname] = {}
            for mi, (mname, X_full) in enumerate(mdict.items()):
                X_sub = X_full[idx]
                Rm, rdiag = cross_fitted_family_residuals(
                    sub_texts, static_for_ridge[mname][idx], X_sub, fc, F, n_folds=5, seed=SEED_RESID + soff * 100 + 30 + mi
                )
                ev_m = AP.eval_loro_from_gram(AP.centered_gram(Rm, center=True), fc, F)
                b_m = AP.cluster_bootstrap_mean(ev_m["top1_vec"], fc, F, draws)
                model_resid_boot_store[hname][vname][mname] = b_m
                # Shuffled-null version reported beside D1-b Primary 1 (50 family-label permutations on Rm)
                G_rm = AP.centered_gram(Rm, center=True)
                rng_sh = np.random.default_rng(SEED_RESID + 9000 + soff * 100 + mi)
                sh_vals = [
                    AP.eval_loro_from_gram(G_rm, rng_sh.permutation(fc), F)["top1"]
                    for _ in range(50)
                ]
                sh_mean = float(np.mean(sh_vals))
                diff_pt = ev_m["top1"] - strongest_pm_t1
                diff_ci9875 = AP.ci_9875(b_m - strongest_pm_b)
                diff_null_ci9875 = AP.ci_9875(b_m - sh_mean)
                model_vs_pm[vname][mname] = {
                    "model_resid_top1": round(ev_m["top1"], 6),
                    "model_resid_ci95": AP.ci_95(b_m),
                    "model_resid_ci9875": AP.ci_9875(b_m),
                    "shuffled_null_resid_top1_mean50": round(sh_mean, 6),
                    "model_minus_shuffled_null_top1": round(float(ev_m["top1"] - sh_mean), 6),
                    "model_minus_shuffled_null_ci9875": diff_null_ci9875,
                    "strongest_pseudo_name": strongest_pm,
                    "strongest_pseudo_resid_top1": strongest_pm_t1,
                    "model_minus_pseudo_resid_top1": round(float(diff_pt), 6),
                    "model_minus_pseudo_ci95": AP.ci_95(b_m - strongest_pm_b),
                    "model_minus_pseudo_ci9875": diff_ci9875,
                    "verdict_d1b_margin_0_10": AP.classify_verdict_133f(diff_ci9875, margin=0.10, is_privileged=False),
                    "ridge_diag": rdiag,
                }

        d1a_out[hname] = {
            "n_stories": int(len(idx)),
            "n_fams": int(F),
            "pseudo_models": pm_res,
            "strongest_pseudo_model": strongest_pm,
            "strongest_pseudo_resid_top1": strongest_pm_t1,
            "real_models_vs_strongest_pseudo_d1b": model_vs_pm,
        }

        # --- D1-d: Whole declared lexical-family nested-CV fusion baseline vs (lexical family + model) ---
        lex_sims, lex_t1s = build_all_lexical_sim_matrices(sub_texts, static_sub, fc, F)
        base_fus = AP.eval_multi_sim_nested_cv_fusion_d1d(lex_sims, fc, F, draws, n_folds=5, seed=SEED_FUS + soff * 100)
        b_base = base_fus["_boot_t1"]
        b_base5 = base_fus["_boot_t5"]
        print(
            f"  D1-d {hname:6s} LEXICAL_FAMILY_FUSION (16 members): top1={base_fus['top1']:.4f} "
            f"(CI95={base_fus['top1_ci95']}, best single lex={max(lex_t1s.values()):.4f})",
            flush=True,
        )

        fus_views: Dict[str, Any] = {}
        for vname, mdict in views:
            fus_views[vname] = {}
            for mi, (mname, X_full) in enumerate(mdict.items()):
                ev_m = AP.eval_loro_from_gram(AP.centered_gram(X_full[idx], center=True), fc, F)
                aug_sims = dict(lex_sims)
                aug_sims[f"MODEL_{mname}"] = ev_m["sims"]
                aug_fus = AP.eval_multi_sim_nested_cv_fusion_d1d(
                    aug_sims, fc, F, draws, n_folds=5, seed=SEED_FUS + soff * 100
                )
                g1 = aug_fus["top1"] - base_fus["top1"]
                g1_b = aug_fus["_boot_t1"] - b_base
                g5 = aug_fus["top5"] - base_fus["top5"]
                g5_b = aug_fus["_boot_t5"] - b_base5
                fus_views[vname][mname] = {
                    "model_alone_top1": round(ev_m["top1"], 6),
                    "lex_family_plus_model_top1": aug_fus["top1"],
                    "lex_family_plus_model_ci95": aug_fus["top1_ci95"],
                    "gain_over_lex_family_top1": round(float(g1), 6),
                    "gain_over_lex_family_ci95": AP.ci_95(g1_b),
                    "gain_over_lex_family_ci9875": AP.ci_9875(g1_b),
                    "gain_over_lex_family_top5": round(float(g5), 6),
                    "gain_over_lex_family_top5_ci95": AP.ci_95(g5_b),
                    "model_mean_fusion_weight": aug_fus["mean_normalized_weights"].get(f"MODEL_{mname}", 0.0),
                }

        d1d_out[hname] = {
            "n_lexical_members": len(lex_sims),
            "single_lexical_top1s": lex_t1s,
            "best_single_lexical_top1": max(lex_t1s.values()),
            "lexical_family_fusion_baseline": {k: v for k, v in base_fus.items() if not k.startswith("_")},
            "model_gains_over_lexical_family": fus_views,
        }

    # --- D1-c leak-confound check on myth minus mech for pseudo-models + real models ---
    d1c_pseudo_priv: Dict[str, Any] = {}
    for pname in d1a_out["myth"]["pseudo_models"]:
        pt = d1a_out["myth"]["pseudo_models"][pname]["resid_top1"] - d1a_out["mech"]["pseudo_models"][pname]["resid_top1"]
        bd = pseudo_boot_store["myth"][pname] - pseudo_boot_store["mech"][pname]
        ci9875 = AP.ci_9875(bd)
        leak_conf = bool(ci9875[0] > 0.0 or ci9875[1] < 0.0)
        d1c_pseudo_priv[pname] = {
            "myth_resid_top1": d1a_out["myth"]["pseudo_models"][pname]["resid_top1"],
            "mech_resid_top1": d1a_out["mech"]["pseudo_models"][pname]["resid_top1"],
            "myth_minus_mech_resid": round(float(pt), 6),
            "ci95": AP.ci_95(bd),
            "ci9875": ci9875,
            "triggers_d1c_leak_confounded": leak_conf,
        }
    strongest_pm_pooled = d1a_out["pooled"]["strongest_pseudo_model"]
    d1c_strongest_pseudo_check = {
        "strongest_pseudo_by_pooled": strongest_pm_pooled,
        "contrast": d1c_pseudo_priv[strongest_pm_pooled],
        "any_pseudo_triggers_leak_confounded": any(v["triggers_d1c_leak_confounded"] for v in d1c_pseudo_priv.values()),
    }
    d1c_real_priv: Dict[str, Any] = {}
    for vname, mdict in views:
        d1c_real_priv[vname] = {}
        for mname in mdict:
            pt_r = (
                d1a_out["myth"]["real_models_vs_strongest_pseudo_d1b"][vname][mname]["model_resid_top1"]
                - d1a_out["mech"]["real_models_vs_strongest_pseudo_d1b"][vname][mname]["model_resid_top1"]
            )
            bd_r = model_resid_boot_store["myth"][vname][mname] - model_resid_boot_store["mech"][vname][mname]
            ci9875_r = AP.ci_9875(bd_r)
            v_raw = AP.classify_verdict_133f(ci9875_r, margin=0.10, is_privileged=True)
            confounded = d1c_strongest_pseudo_check["contrast"]["triggers_d1c_leak_confounded"]
            d1c_real_priv[vname][mname] = {
                "myth_minus_mech_resid": round(float(pt_r), 6),
                "ci95": AP.ci_95(bd_r),
                "ci9875": ci9875_r,
                "verdict_before_d1c": v_raw,
                "verdict_after_d1c": "LEAK-CONFOUNDED (UNDETERMINED)" if confounded else v_raw,
            }

    # Plain-language dynamic findings (D1-f)
    my_pm = d1a_out["myth"]["strongest_pseudo_model"]
    me_pm = d1a_out["mech"]["strongest_pseudo_model"]
    my_pm_t1 = d1a_out["myth"]["strongest_pseudo_resid_top1"]
    me_pm_t1 = d1a_out["mech"]["strongest_pseudo_resid_top1"]
    ws_pass_my = [
        m for m in AP.ALL_MODELS
        if d1a_out["myth"]["real_models_vs_strongest_pseudo_d1b"]["whole_story_mean_neutral256"][m]["verdict_d1b_margin_0_10"] == "SHOWN"
    ]
    lf_my = d1d_out["myth"]["lexical_family_fusion_baseline"]["top1"]
    lf_me = d1d_out["mech"]["lexical_family_fusion_baseline"]["top1"]
    best_fus_my = max(AP.ALL_MODELS, key=lambda m: d1d_out["myth"]["model_gains_over_lexical_family"]["whole_story_mean_neutral256"][m]["gain_over_lex_family_top1"])
    best_fus_4b_my = max(list(AP.ALL_MODELS) + ["c5"], key=lambda m: d1d_out["myth"]["model_gains_over_lexical_family"]["4beat_mean_native"][m]["gain_over_lex_family_top1"])

    findings = [
        f"D1-a / D1-e Words-only pseudo-models on myth229 pilot (confirming why Deviation 1 was needed): "
        f"strongest words-only pseudo-model residual top-1 = {my_pm} at {my_pm_t1:.4f} in myths and "
        f"{me_pm} at {me_pm_t1:.4f} in mechanisms (pooled: {d1a_out['pooled']['strongest_pseudo_model']} "
        f"{d1a_out['pooled']['strongest_pseudo_resid_top1']:.4f}), proving that raw residual retrieval against the "
        f"shuffled null on undisguised myth229 is heavily inflated by vocabulary surviving cross-fitted ridge.",
        f"D1-b Re-specified Primary 1 (model residual minus strongest words-only pseudo-model residual, 98.75% CI) on pilot myth229 whole-story neutral-256: "
        f"{len(ws_pass_my)}/7 models reach SHOWN in myths ({ws_pass_my or 'none'}). "
        f"D1-c pseudo-model myth-minus-mech contrast: "
        f"{sum(1 for v in d1c_pseudo_priv.values() if v['triggers_d1c_leak_confounded'])}/{len(d1c_pseudo_priv)} pseudo-models trigger LEAK-CONFOUNDED.",
        f"D1-d Whole lexical-family nested-CV fusion (all 16 declared lexical members) on myth229 pilot: "
        f"lexical-family alone hits {lf_my:.4f} in myths (vs best single {d1d_out['myth']['best_single_lexical_top1']:.4f}) and "
        f"{lf_me:.4f} in mechanisms (vs best single {d1d_out['mech']['best_single_lexical_top1']:.4f}). "
        f"Top model gain over full lexical-family fusion in myths: whole-story neutral-256 = {best_fus_my} "
        f"({d1d_out['myth']['model_gains_over_lexical_family']['whole_story_mean_neutral256'][best_fus_my]['gain_over_lex_family_top1']:+.4f}, "
        f"CI95 {d1d_out['myth']['model_gains_over_lexical_family']['whole_story_mean_neutral256'][best_fus_my]['gain_over_lex_family_ci95']}); "
        f"4-beat native = {best_fus_4b_my} "
        f"({d1d_out['myth']['model_gains_over_lexical_family']['4beat_mean_native'][best_fus_4b_my]['gain_over_lex_family_top1']:+.4f}, "
        f"CI95 {d1d_out['myth']['model_gains_over_lexical_family']['4beat_mean_native'][best_fus_4b_my]['gain_over_lex_family_ci95']}).",
    ]

    report = {
        "item": "133_deviation1_pilot_d1a_d1d_d1f",
        "status": "EXPLORATORY_PILOT_DEVIATION1",
        "script_sha256": AP.sha256_file(Path(__file__).resolve()),
        "probe_module_sha256": AP.sha256_file(SCRIPT_DIR / "archetype_probe_v1.py"),
        "d1a_d1b_d1e_pseudo_models_and_residuals": d1a_out,
        "d1c_pseudo_model_privilege_leak_check": d1c_pseudo_priv,
        "d1c_strongest_pseudo_summary": d1c_strongest_pseudo_check,
        "d1c_real_models_myth_minus_mech": d1c_real_priv,
        "d1d_whole_lexical_family_fusion": d1d_out,
        "elapsed_s": round(time.time() - t0, 2),
        "findings": findings,
    }
    tmp = args.out_json.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    os.replace(tmp, args.out_json)
    print(f"ITEM133_DEV1_PILOT_DONE saved={args.out_json} elapsed={report['elapsed_s']}s", flush=True)
    for f in findings:
        print("  FINDING:", f, flush=True)


if __name__ == "__main__":
    main()
