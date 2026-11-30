#!/usr/bin/env python3
"""Item 133 Deviation 2 (D2-a..D2-d) — Exploratory Pilot Check on myth229 (975 stories).

Committed STRICTLY BEFORE running D2-d and BEFORE any Part B or Part C data exists:
  - D2-a Word-Only Family = 25 members:
      * 16 declared lexical members (word TF-IDF full + PCA w=8..256, char 3-5-gram TF-IDF,
        char_wb 3-5-gram TF-IDF, 7 mean static input embeddings)
      * + 9 D1-a words-only pseudo-models (word TF-IDF RP-256, char 3-5-gram TF-IDF RP-256,
        7 fixed random 2-layer tanh MLPs on static input embeddings to 256).
  - Primary 1 (D2-a): fusion gain = top-1(fused 25-member word-only family + model) minus
    top-1(fused 25-member word-only family alone), 98.75% CI > 0.
  - D2-d (Exploratory Pilot): myth-minus-mechanism difference in fusion gain with family-level
    bootstrap CIs (95% & 98.75%), for BOTH read positions (whole-story neutral-256 primary and
    4-beat neutral-256 + 4-beat native secondary), reported:
      * per model (all 7 models + C5 on 4-beat), AND
      * averaged over the 6 non-writer models (excluding myth229 writer inkling2_mini:
        gemma4_e4b, qwen35_9b, llama31_8b, mistral7b, phi4_mini, olmo3_7b).
  - Evaluated under BOTH:
      1. Full-pilot 5-fold nested family-grouped CV (F=100 myths, F=99 mech, F=199 pooled)
      2. Exact D2-a selection-to-test split (item133_pilot_split_manifest.json: fit weights on
         selection half via 5-fold CV, apply ONCE to held-out test half).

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
PILOT_SPLIT_MANIFEST = V4_DIR / "item133_pilot_split_manifest.json"
DEFAULT_OUT_JSON = V4_DIR / "exploratory_item133_deviation2_pilot_report.json"

WRITER_MODEL = "inkling2_mini"
NON_WRITER_MODELS = tuple(m for m in AP.ALL_MODELS if m != WRITER_MODEL)
N_BOOT = 2000
SEED_BOOT = 13380
SEED_FUS = 13381


def build_25_word_only_sims(
    sub_texts: Sequence[str],
    static_sub: Dict[str, np.ndarray],
    fam_codes: np.ndarray,
    F: int,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """Build all 25 declared D2-a word-only family similarity matrices (16 lexical + 9 D1-a pseudo-models)."""
    sims: Dict[str, np.ndarray] = {}
    t1s: Dict[str, float] = {}

    # 16 declared lexical members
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

    # + 9 D1-a words-only pseudo-models (fixed RP-256 & 2-layer tanh MLP to 256)
    pms = AP.build_words_only_pseudo_models_d1a(sub_texts, static_sub, d_out=256)
    for pname, Xp in pms.items():
        ev_p = AP.eval_loro_from_gram(AP.centered_gram(Xp, center=True), fam_codes, F)
        sims[pname] = ev_p["sims"]
        t1s[pname] = round(ev_p["top1"], 6)

    assert len(sims) == 11 + 2 * len(static_sub), f"Expected {11 + 2 * len(static_sub)} members, got {len(sims)}"
    return sims, t1s


def summarize_ci(pt: float, boot_vec: np.ndarray) -> Dict[str, Any]:
    ci95 = AP.ci_95(boot_vec)
    ci9875 = AP.ci_9875(boot_vec)
    hw9875 = 0.5 * (ci9875[1] - ci9875[0])
    return {
        "point": round(float(pt), 6),
        "ci95": ci95,
        "ci9875": ci9875,
        "half_width_9875": round(float(hw9875), 6),
        "smallest_absence_margin_9875": round(float(max(abs(ci9875[0]), abs(ci9875[1]))), 6),
    }


def run_self_test() -> None:
    AP.run_self_test()
    rng = np.random.default_rng(13388)
    texts = [f"tokA{i//4} tokB{i//4} tokC{i%4} story" for i in range(80)]
    embs = {f"m{k}": rng.normal(0, 1, (80, 16)) for k in range(2)}
    fc = np.array([i // 4 for i in range(80)], dtype=np.int32)
    sel = np.flatnonzero(fc < 10)
    tst = np.flatnonzero(fc >= 10)
    fc_s, fc_t = fc[sel], fc[tst] - 10
    s_sel, _ = build_25_word_only_sims([texts[i] for i in sel], {k: v[sel] for k, v in embs.items()}, fc_s, 10)
    s_tst, _ = build_25_word_only_sims([texts[i] for i in tst], {k: v[tst] for k, v in embs.items()}, fc_t, 10)
    draws = AP.make_cluster_bootstrap_draws(10, 100, 13388)
    out = AP.fit_and_apply_selection_to_test_fusion_d2a(s_sel, fc_s, 10, s_tst, fc_t, 10, draws, n_cv_folds=3, seed=13388)
    assert 0.0 <= out["test_top1"] <= 1.0
    print(f"ITEM133_DEV2_SELF_TEST_OK n_members={len(s_sel)} sel_to_test_t1={out['test_top1']:.4f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Item 133 Deviation 2 (D2-a..D2-d) Exploratory Pilot.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    t0 = time.time()
    print("ITEM 133 DEVIATION 2 PILOT (D2-a..D2-d; 25-MEMBER WORD-ONLY FAMILY; EXPLORATORY CPU) ...", flush=True)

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

    views = (
        ("whole_story_mean_neutral256", mats_ws_n256),
        ("4beat_mean_neutral256", mats_4b_n256),
        ("4beat_mean_native", mats_4b_native),
    )

    # -----------------------------------------------------------------------
    # PROTOCOL 1: Full-pilot 5-fold nested family-grouped CV (F=100 myth, F=99 mech, F=199 pooled)
    # -----------------------------------------------------------------------
    subsets = {
        "myth": (np.flatnonzero(kinds == "myth"), 1),
        "mech": (np.flatnonzero(kinds == "mech"), 2),
        "pooled": (np.arange(N, dtype=np.int64), 3),
    }

    nested_out: Dict[str, Any] = {}
    nested_gain_boots: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
    nested_gain_pts: Dict[str, Dict[str, Dict[str, float]]] = {}

    for hname, (idx, soff) in subsets.items():
        sub_texts = [all_texts[int(i)] for i in idx]
        sub_fids = fam_ids[idx]
        uniq_f = sorted(set(sub_fids.tolist()))
        F = len(uniq_f)
        fc = np.array([uniq_f.index(f) for f in sub_fids.tolist()], dtype=np.int32)
        draws = AP.make_cluster_bootstrap_draws(F, N_BOOT, SEED_BOOT + soff)
        static_sub = {m: static_embs[m][idx] for m in AP.ALL_MODELS}

        w25_sims, w25_t1s = build_25_word_only_sims(sub_texts, static_sub, fc, F)
        assert len(w25_sims) == 25
        base = AP.eval_multi_sim_nested_cv_fusion_d1d(w25_sims, fc, F, draws, n_folds=5, seed=SEED_FUS + soff * 100)
        b_base = base["_boot_t1"]
        print(
            f"  [NESTED-CV] {hname:6s} 25-MEMBER WORD-ONLY FUSION: top1={base['top1']:.4f} "
            f"(CI95={base['top1_ci95']}, best single={max(w25_t1s.values()):.4f})",
            flush=True,
        )

        nested_gain_boots[hname] = {}
        nested_gain_pts[hname] = {}
        view_res: Dict[str, Any] = {}
        for vname, mdict in views:
            nested_gain_boots[hname][vname] = {}
            nested_gain_pts[hname][vname] = {}
            view_res[vname] = {}
            for mname, X_full in mdict.items():
                ev_m = AP.eval_loro_from_gram(AP.centered_gram(X_full[idx], center=True), fc, F)
                aug = dict(w25_sims)
                aug[f"MODEL_{mname}"] = ev_m["sims"]
                af = AP.eval_multi_sim_nested_cv_fusion_d1d(aug, fc, F, draws, n_folds=5, seed=SEED_FUS + soff * 100)
                g_pt = float(af["top1"] - base["top1"])
                g_b = af["_boot_t1"] - b_base
                nested_gain_pts[hname][vname][mname] = g_pt
                nested_gain_boots[hname][vname][mname] = g_b
                ci9875 = AP.ci_9875(g_b)
                view_res[vname][mname] = {
                    "model_alone_top1": round(ev_m["top1"], 6),
                    "word25_plus_model_top1": af["top1"],
                    "fusion_gain": summarize_ci(g_pt, g_b),
                    "verdict_d2a_primary1_margin_0_10": AP.classify_verdict_133f(ci9875, margin=0.10, is_privileged=False),
                    "model_mean_fusion_weight": af["mean_normalized_weights"].get(f"MODEL_{mname}", 0.0),
                }
            # Non-writer 6-model average fusion gain inside this half
            nw_pt = float(np.mean([nested_gain_pts[hname][vname][m] for m in NON_WRITER_MODELS]))
            nw_b = np.mean(np.stack([nested_gain_boots[hname][vname][m] for m in NON_WRITER_MODELS], axis=0), axis=0)
            view_res[vname]["NON_WRITER_6MODEL_MEAN"] = {
                "models": list(NON_WRITER_MODELS),
                "excluded_writer": WRITER_MODEL,
                "fusion_gain": summarize_ci(nw_pt, nw_b),
            }

        nested_out[hname] = {
            "n_stories": int(len(idx)),
            "n_fams": int(F),
            "n_word_only_members": len(w25_sims),
            "best_single_word_only_top1": max(w25_t1s.values()),
            "word_only_25_fusion_baseline": {k: v for k, v in base.items() if not k.startswith("_")},
            "by_read_position": view_res,
        }

    # D2-d: Myth minus Mechanism difference in fusion gain (nested CV, per model + 6-model non-writer mean)
    d2d_nested: Dict[str, Any] = {}
    for vname, mdict in views:
        d2d_nested[vname] = {}
        for mname in mdict:
            diff_pt = nested_gain_pts["myth"][vname][mname] - nested_gain_pts["mech"][vname][mname]
            diff_b = nested_gain_boots["myth"][vname][mname] - nested_gain_boots["mech"][vname][mname]
            s = summarize_ci(diff_pt, diff_b)
            s["myth_fusion_gain"] = round(nested_gain_pts["myth"][vname][mname], 6)
            s["mech_fusion_gain"] = round(nested_gain_pts["mech"][vname][mname], 6)
            s["verdict_margin_0_10"] = AP.classify_verdict_133f(s["ci9875"], margin=0.10, is_privileged=True)
            d2d_nested[vname][mname] = s
        nw_my_b = np.mean(np.stack([nested_gain_boots["myth"][vname][m] for m in NON_WRITER_MODELS], axis=0), axis=0)
        nw_me_b = np.mean(np.stack([nested_gain_boots["mech"][vname][m] for m in NON_WRITER_MODELS], axis=0), axis=0)
        nw_my_pt = float(np.mean([nested_gain_pts["myth"][vname][m] for m in NON_WRITER_MODELS]))
        nw_me_pt = float(np.mean([nested_gain_pts["mech"][vname][m] for m in NON_WRITER_MODELS]))
        nw_s = summarize_ci(nw_my_pt - nw_me_pt, nw_my_b - nw_me_b)
        nw_s["models"] = list(NON_WRITER_MODELS)
        nw_s["excluded_writer"] = WRITER_MODEL
        nw_s["myth_mean_fusion_gain"] = round(nw_my_pt, 6)
        nw_s["mech_mean_fusion_gain"] = round(nw_me_pt, 6)
        nw_s["verdict_margin_0_10"] = AP.classify_verdict_133f(nw_s["ci9875"], margin=0.10, is_privileged=True)
        d2d_nested[vname]["NON_WRITER_6MODEL_MEAN"] = nw_s

    # -----------------------------------------------------------------------
    # PROTOCOL 2: Exact D2-a Selection -> Test split (item133_pilot_split_manifest.json)
    # -----------------------------------------------------------------------
    split_man = json.loads(PILOT_SPLIT_MANIFEST.read_text())
    st_out: Dict[str, Any] = {}
    st_gain_boots: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
    st_gain_pts: Dict[str, Dict[str, Dict[str, float]]] = {}

    for hname, soff in (("myth", 11), ("mech", 12)):
        sel_fams = set(split_man["splits"][hname]["selection"])
        tst_fams = set(split_man["splits"][hname]["test"])
        sel_idx = np.array([i for i in range(N) if kinds[i] == hname and fam_ids[i] in sel_fams], dtype=np.int64)
        tst_idx = np.array([i for i in range(N) if kinds[i] == hname and fam_ids[i] in tst_fams], dtype=np.int64)

        def encode_split(idxs: np.ndarray) -> Tuple[List[str], Dict[str, np.ndarray], np.ndarray, int]:
            tx = [all_texts[int(i)] for i in idxs]
            st_e = {m: static_embs[m][idxs] for m in AP.ALL_MODELS}
            uf = sorted(set(fam_ids[idxs].tolist()))
            fc_s = np.array([uf.index(f) for f in fam_ids[idxs].tolist()], dtype=np.int32)
            return tx, st_e, fc_s, len(uf)

        sel_tx, sel_st, sel_fc, sel_F = encode_split(sel_idx)
        tst_tx, tst_st, tst_fc, tst_F = encode_split(tst_idx)
        draws_t = AP.make_cluster_bootstrap_draws(tst_F, N_BOOT, SEED_BOOT + soff)

        sel_w25, _ = build_25_word_only_sims(sel_tx, sel_st, sel_fc, sel_F)
        tst_w25, tst_t1s = build_25_word_only_sims(tst_tx, tst_st, tst_fc, tst_F)
        base_st = AP.fit_and_apply_selection_to_test_fusion_d2a(
            sel_w25, sel_fc, sel_F, tst_w25, tst_fc, tst_F, draws_t, n_cv_folds=5, seed=SEED_FUS + soff * 100
        )
        b_base_st = base_st["_boot_t1"]
        print(
            f"  [SEL->TEST] {hname:6s} 25-MEMBER WORD-ONLY FUSION (F_test={tst_F}): test_top1={base_st['test_top1']:.4f} "
            f"(CI95={base_st['test_top1_ci95']})",
            flush=True,
        )

        st_gain_boots[hname] = {}
        st_gain_pts[hname] = {}
        vres: Dict[str, Any] = {}
        for vname, mdict in views:
            st_gain_boots[hname][vname] = {}
            st_gain_pts[hname][vname] = {}
            vres[vname] = {}
            for mname, X_full in mdict.items():
                ev_s = AP.eval_loro_from_gram(AP.centered_gram(X_full[sel_idx], center=True), sel_fc, sel_F)
                ev_t = AP.eval_loro_from_gram(AP.centered_gram(X_full[tst_idx], center=True), tst_fc, tst_F)
                aug_s, aug_t = dict(sel_w25), dict(tst_w25)
                aug_s[f"MODEL_{mname}"] = ev_s["sims"]
                aug_t[f"MODEL_{mname}"] = ev_t["sims"]
                af = AP.fit_and_apply_selection_to_test_fusion_d2a(
                    aug_s, sel_fc, sel_F, aug_t, tst_fc, tst_F, draws_t, n_cv_folds=5, seed=SEED_FUS + soff * 100
                )
                g_pt = float(af["test_top1"] - base_st["test_top1"])
                g_b = af["_boot_t1"] - b_base_st
                st_gain_pts[hname][vname][mname] = g_pt
                st_gain_boots[hname][vname][mname] = g_b
                vres[vname][mname] = {
                    "test_word25_plus_model_top1": af["test_top1"],
                    "fusion_gain": summarize_ci(g_pt, g_b),
                    "model_fusion_weight": af["normalized_weights"].get(f"MODEL_{mname}", 0.0),
                }
            nw_pt = float(np.mean([st_gain_pts[hname][vname][m] for m in NON_WRITER_MODELS]))
            nw_b = np.mean(np.stack([st_gain_boots[hname][vname][m] for m in NON_WRITER_MODELS], axis=0), axis=0)
            vres[vname]["NON_WRITER_6MODEL_MEAN"] = {
                "models": list(NON_WRITER_MODELS),
                "fusion_gain": summarize_ci(nw_pt, nw_b),
            }

        st_out[hname] = {
            "n_sel_fams": sel_F,
            "n_test_fams": tst_F,
            "word_only_25_fusion_baseline": {k: v for k, v in base_st.items() if not k.startswith("_")},
            "by_read_position": vres,
        }

    d2d_sel_test: Dict[str, Any] = {}
    for vname, mdict in views:
        d2d_sel_test[vname] = {}
        for mname in mdict:
            diff_pt = st_gain_pts["myth"][vname][mname] - st_gain_pts["mech"][vname][mname]
            diff_b = st_gain_boots["myth"][vname][mname] - st_gain_boots["mech"][vname][mname]
            s = summarize_ci(diff_pt, diff_b)
            s["myth_fusion_gain"] = round(st_gain_pts["myth"][vname][mname], 6)
            s["mech_fusion_gain"] = round(st_gain_pts["mech"][vname][mname], 6)
            s["verdict_margin_0_10"] = AP.classify_verdict_133f(s["ci9875"], margin=0.10, is_privileged=True)
            d2d_sel_test[vname][mname] = s
        nw_my_b = np.mean(np.stack([st_gain_boots["myth"][vname][m] for m in NON_WRITER_MODELS], axis=0), axis=0)
        nw_me_b = np.mean(np.stack([st_gain_boots["mech"][vname][m] for m in NON_WRITER_MODELS], axis=0), axis=0)
        nw_my_pt = float(np.mean([st_gain_pts["myth"][vname][m] for m in NON_WRITER_MODELS]))
        nw_me_pt = float(np.mean([st_gain_pts["mech"][vname][m] for m in NON_WRITER_MODELS]))
        nw_s = summarize_ci(nw_my_pt - nw_me_pt, nw_my_b - nw_me_b)
        nw_s["models"] = list(NON_WRITER_MODELS)
        nw_s["myth_mean_fusion_gain"] = round(nw_my_pt, 6)
        nw_s["mech_mean_fusion_gain"] = round(nw_me_pt, 6)
        nw_s["verdict_margin_0_10"] = AP.classify_verdict_133f(nw_s["ci9875"], margin=0.10, is_privileged=True)
        d2d_sel_test[vname]["NON_WRITER_6MODEL_MEAN"] = nw_s

    # Plain-language dynamic findings
    ws_nw = d2d_nested["whole_story_mean_neutral256"]["NON_WRITER_6MODEL_MEAN"]
    b4n_nw = d2d_nested["4beat_mean_neutral256"]["NON_WRITER_6MODEL_MEAN"]
    b4nat_nw = d2d_nested["4beat_mean_native"]["NON_WRITER_6MODEL_MEAN"]
    st_ws_nw = d2d_sel_test["whole_story_mean_neutral256"]["NON_WRITER_6MODEL_MEAN"]
    findings = [
        f"D2-a 25-member word-only family (16 declared lexical + 9 D1-a pseudo-models) nested-CV fusion baseline on myth229 pilot: "
        f"myths={nested_out['myth']['word_only_25_fusion_baseline']['top1']:.4f}, "
        f"mech={nested_out['mech']['word_only_25_fusion_baseline']['top1']:.4f}, "
        f"pooled={nested_out['pooled']['word_only_25_fusion_baseline']['top1']:.4f}.",
        f"D2-d Myth-minus-mechanism fusion-gain contrast (nested CV, 6 non-writer models mean excluding inkling2_mini): "
        f"whole-story neutral-256 = {ws_nw['point']:+.4f} (CI95 {ws_nw['ci95']}, CI9875 {ws_nw['ci9875']}, hw9875={ws_nw['half_width_9875']:.4f}, verdict={ws_nw['verdict_margin_0_10']}); "
        f"4-beat neutral-256 = {b4n_nw['point']:+.4f} (CI95 {b4n_nw['ci95']}, CI9875 {b4n_nw['ci9875']}, verdict={b4n_nw['verdict_margin_0_10']}); "
        f"4-beat native = {b4nat_nw['point']:+.4f} (CI95 {b4nat_nw['ci95']}, CI9875 {b4nat_nw['ci9875']}, verdict={b4nat_nw['verdict_margin_0_10']}).",
        f"D2-a Selection->Test 50/50 split check (F_test=50/class, 6 non-writer mean, whole-story neutral-256): "
        f"myth={st_ws_nw['myth_mean_fusion_gain']:+.4f}, mech={st_ws_nw['mech_mean_fusion_gain']:+.4f}, "
        f"diff={st_ws_nw['point']:+.4f} (CI95 {st_ws_nw['ci95']}, CI9875 {st_ws_nw['ci9875']}, hw9875={st_ws_nw['half_width_9875']:.4f}).",
    ]

    report = {
        "item": "133_deviation2_pilot_d2a_to_d2d",
        "status": "EXPLORATORY_PILOT_DEVIATION2",
        "script_sha256": AP.sha256_file(Path(__file__).resolve()),
        "probe_module_sha256": AP.sha256_file(SCRIPT_DIR / "archetype_probe_v1.py"),
        "pilot_split_manifest_sha256": AP.sha256_file(PILOT_SPLIT_MANIFEST),
        "word_only_family_size": 25,
        "writer_model_excluded_from_non_writer_mean": WRITER_MODEL,
        "non_writer_models": list(NON_WRITER_MODELS),
        "protocol_1_nested_cv_full_pilot": nested_out,
        "d2d_myth_minus_mech_fusion_gain_nested_cv": d2d_nested,
        "protocol_2_selection_to_test_split": st_out,
        "d2d_myth_minus_mech_fusion_gain_selection_to_test": d2d_sel_test,
        "elapsed_s": round(time.time() - t0, 2),
        "findings": findings,
    }
    tmp = args.out_json.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    os.replace(tmp, args.out_json)
    print(f"ITEM133_DEV2_PILOT_DONE saved={args.out_json} elapsed={report['elapsed_s']}s", flush=True)
    for f in findings:
        print("  FINDING:", f, flush=True)


if __name__ == "__main__":
    main()
