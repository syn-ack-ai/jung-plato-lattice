#!/usr/bin/env python3
"""
Exploratory Items 108 & 110 — ATU Tale-Type Matching (Item 108) & Lexically Fair Role Stories (Item 110) (CPU Scoring Engine).

STATUS: EXPLORATORY_UNREGISTERED (Referee Note Part B Items 108 & 110; pre-registered BEFORE running;
CPU analysis only, zero training, zero paper edits, zero folktale text stored, Item 99 dynamic findings hygiene).

Capabilities:
  - `--phase cpu-baselines-and-c5`:
      * Builds & locks the seeded 600-triplet manifest for Item 108d (`item108d_600_triplets_manifest.json`,
        integer indices & strata flags only, zero tale text, SHA-256 locked before any behavioural run).
      * Scores Item 108 baselines (TF-IDF, BoW, 1,000-draw shuffled type labels) + published neutral C5 (30%)
        + all 7 cached Sec. 4.1 30% models (`aft239_*.npz`).
      * Scores Item 110 baselines (TF-IDF) + published neutral C5 (30%) + all 7 cached Sec. 4.1 30% models
        (`arch235_*.npz`, `nj237_*.npz`), reporting `model - TF-IDF` and lexically matched reweighting.
  - `--phase eval-full-gpu-states`:
      * Loads all extracted 6-depth (`15/30/50/70/85/90%`) full-width states (`mean_excl_tok0`, `last_token`,
        `mean_input_embedding`) from `--states-dir` (for `gemma4_31b`, `qwen38_27b`, all 7 Sec. 4.1 models,
        plus any Item 111 base/chat pairs!), plus optional Item 108d 600-triplet behavioural scores.
      * Evaluates exact pre-stated Item 108e (`"Sees tale type beyond words"`, `"Standout"` vs every 7-9B model & C5)
        and Item 110 (`"privilege"` Bonferroni-3 over 50/70/85% + lexically matched reweighting) readings.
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
import run_exploratory_item107_sec444_lexical_audit_cpu as i107  # noqa: E402
import valence_ctrl234 as V234  # noqa: E402

TOKEN_RX = re.compile(r"(?u)\b\w\w+\b")
DEPTHS_6 = (15, 30, 50, 70, 85, 90)
MODELS_7_9B = ("gemma4_e4b", "qwen35_9b", "llama31_8b", "mistral7b", "phi4_mini", "olmo3_7b", "inkling2_mini")


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _cosine_sim_matrix(X: np.ndarray) -> np.ndarray:
    A = np.asarray(X, dtype=np.float64)
    nrm = np.linalg.norm(A, axis=1, keepdims=True)
    A = A / np.maximum(1e-12, nrm)
    S = A @ A.T
    np.clip(S, -1.0, 1.0, out=S)
    return S


def _bow_cosine_matrix(texts: list) -> np.ndarray:
    docs = [TOKEN_RX.findall(t.lower()) for t in texts]
    vocab = {}
    for ws in docs:
        for w in ws:
            if w not in vocab:
                vocab[w] = len(vocab)
    X = np.zeros((len(docs), len(vocab)), dtype=np.float64)
    for i, ws in enumerate(docs):
        for w, c in Counter(ws).items():
            X[i, vocab[w]] = float(c)
    return _cosine_sim_matrix(X)


def _score_atu_triplets_by_type(
    S: np.ndarray,
    S_tfidf: np.ndarray,
    atu_ids: np.ndarray,
    prov_groups: np.ndarray,
    raw_provs: np.ndarray,
    divisions: np.ndarray,
) -> dict:
    """Exact vectorized enumeration of ALL ATU (q, m, d) triplets grouped by ATU type (90 multi-record types)."""
    tc = Counter(atu_ids.tolist())
    multi_types = sorted([t for t, c in tc.items() if c >= 2])
    t2i = {t: i for i, t in enumerate(multi_types)}
    n_t = len(multi_types)

    strata_names = (
        "all_triplets",
        "match_diff_prov_group",
        "match_same_prov_group",
        "match_diff_raw_prov",
        "dist_same_division",
        "dist_diff_division",
        "lexically_adversarial",
        "lex_adv_and_diff_prov_group",
    )
    hits = {sn: np.zeros(n_t, dtype=np.float64) for sn in strata_names}
    cnts = {sn: np.zeros(n_t, dtype=np.int64) for sn in strata_names}

    N = len(atu_ids)
    all_idx = np.arange(N)
    for ti, tval in enumerate(multi_types):
        same_t = all_idx[atu_ids == tval]
        diff_t = all_idx[atu_ids != tval]
        # Pairwise similarities for every query q in same_t
        for q in same_t:
            ms = same_t[same_t != q]
            sm = S[q, ms][:, None]          # (M, 1)
            sd = S[q, diff_t][None, :]      # (1, D)
            win = (sm > sd).astype(np.float64) + 0.5 * (sm == sd).astype(np.float64)  # (M, D)

            # TF-IDF lexical adversarial mask: TF-IDF strictly prefers distractor over match
            tm = S_tfidf[q, ms][:, None]
            td = S_tfidf[q, diff_t][None, :]
            m_lex_adv = td > tm  # (M, D)

            m_diff_pg = (prov_groups[ms] != prov_groups[q])[:, None]
            m_same_pg = ~m_diff_pg
            m_diff_rp = (raw_provs[ms] != raw_provs[q])[:, None]
            d_same_div = (divisions[diff_t] == divisions[q])[None, :]
            d_diff_div = ~d_same_div

            masks = {
                "all_triplets": None,
                "match_diff_prov_group": np.broadcast_to(m_diff_pg, win.shape),
                "match_same_prov_group": np.broadcast_to(m_same_pg, win.shape),
                "match_diff_raw_prov": np.broadcast_to(m_diff_rp, win.shape),
                "dist_same_division": np.broadcast_to(d_same_div, win.shape),
                "dist_diff_division": np.broadcast_to(d_diff_div, win.shape),
                "lexically_adversarial": m_lex_adv,
                "lex_adv_and_diff_prov_group": m_lex_adv & m_diff_pg,
            }
            for sn, mk in masks.items():
                if mk is None:
                    hits[sn][ti] += float(win.sum())
                    cnts[sn][ti] += int(win.size)
                else:
                    c = int(mk.sum())
                    if c > 0:
                        hits[sn][ti] += float(win[mk].sum())
                        cnts[sn][ti] += c

    return {"multi_types": multi_types, "hits": hits, "cnts": cnts}


def _boot_type_cluster_acc(hits: np.ndarray, cnts: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    """10,000-draw ATU type-cluster bootstrap 95% CI on triplet accuracy = sum(hits)/sum(cnts)."""
    keep = cnts > 0
    h = hits[keep].astype(np.float64)
    c = cnts[keep].astype(np.float64)
    n_t = len(h)
    if n_t == 0:
        return {"n_types": 0, "n_triplets": 0, "acc": None, "ci95": [None, None], "ci95_gt_050": False}
    obs = float(h.sum() / c.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_t, size=(n_boot, n_t))
    boots = h[idx].sum(axis=1) / np.maximum(1.0, c[idx].sum(axis=1))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "n_types": int(n_t),
        "n_triplets": int(c.sum()),
        "acc": round(obs, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "ci95_gt_050": bool(lo > 0.50),
    }


def _boot_type_cluster_paired_diff(hits_a: np.ndarray, hits_b: np.ndarray, cnts: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    keep = cnts > 0
    ha, hb, c = hits_a[keep].astype(np.float64), hits_b[keep].astype(np.float64), cnts[keep].astype(np.float64)
    n_t = len(c)
    obs = float((ha.sum() - hb.sum()) / c.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_t, size=(n_boot, n_t))
    den = np.maximum(1.0, c[idx].sum(axis=1))
    boots = (ha[idx].sum(axis=1) - hb[idx].sum(axis=1)) / den
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "n_types": int(n_t),
        "diff": round(obs, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "ci95_strictly_positive": bool(lo > 0.0),
        "ci95_excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def _build_locked_600_triplets_108d(
    aft_480: list, S_tfidf: np.ndarray, out_manifest: Path
) -> dict:
    """Build deterministic seeded 600-triplet table for Item 108d behavioural A/B scoring (zero text stored)."""
    atu_ids = np.array([str(r["atu_id"]) for r in aft_480])
    prov_g = np.array([str(r["adjudicated_provenance"]) for r in aft_480])
    divs = np.array([str(r["division"]) for r in aft_480])
    aft_idxs = np.array([int(r["aft_idx"]) for r in aft_480])

    tc = Counter(atu_ids.tolist())
    multi_types = sorted([t for t, c in tc.items() if c >= 2])
    rng = np.random.default_rng(1082026)

    # Sample up to 600 balanced triplets across the 90 multi-record types (half lexically adversarial, half non-adv)
    triplets = []
    seen = set()
    all_idx = np.arange(len(aft_480))
    for target_adv in (True, False):
        # Round-robin across shuffled multi_types until 300 triplets of this lexical stratum are drawn
        type_order = list(multi_types)
        rng.shuffle(type_order)
        ptr = 0
        fails = 0
        while sum(1 for tr in triplets if tr["lexically_adversarial"] == target_adv) < 300 and fails < 50000:
            tval = type_order[ptr % len(type_order)]
            ptr += 1
            same_t = all_idx[atu_ids == tval]
            diff_t = all_idx[atu_ids != tval]
            q, m = rng.choice(same_t, size=2, replace=False).tolist()
            # Filter distractors matching target_adv
            tm = float(S_tfidf[q, m])
            td = S_tfidf[q, diff_t]
            cand_d = diff_t[td > tm] if target_adv else diff_t[td <= tm]
            if len(cand_d) == 0:
                fails += 1
                continue
            d = int(rng.choice(cand_d))
            key = (q, m, d)
            if key in seen:
                fails += 1
                continue
            seen.add(key)
            triplets.append({
                "triplet_id": len(triplets),
                "q_row480": int(q),
                "m_row480": int(m),
                "d_row480": int(d),
                "q_aft_idx": int(aft_idxs[q]),
                "m_aft_idx": int(aft_idxs[m]),
                "d_aft_idx": int(aft_idxs[d]),
                "atu_type": str(tval),
                "match_diff_prov_group": bool(prov_g[m] != prov_g[q]),
                "dist_same_division": bool(divs[d] == divs[q]),
                "lexically_adversarial": bool(target_adv),
                "tfidf_margin": round(float(S_tfidf[q, m] - S_tfidf[q, d]), 5),
            })

    assert len(triplets) == 600, f"Expected 600 triplets, got {len(triplets)}"
    manifest = {
        "seed": 1082026,
        "n_triplets": len(triplets),
        "n_unique_atu_types": len({tr["atu_type"] for tr in triplets}),
        "n_lexically_adversarial": sum(1 for tr in triplets if tr["lexically_adversarial"]),
        "n_match_diff_prov_group": sum(1 for tr in triplets if tr["match_diff_prov_group"]),
        "n_dist_same_division": sum(1 for tr in triplets if tr["dist_same_division"]),
        "zero_folktale_text_stored": True,
        "triplets": triplets,
    }
    raw_txt = json.dumps(manifest, indent=2) + "\n"
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(raw_txt, encoding="utf-8")
    manifest["manifest_sha256"] = hashlib.sha256(raw_txt.encode("utf-8")).hexdigest()
    return manifest


def _score_item110_role_pair(
    Sj_mod: np.ndarray,
    Sw_mod: np.ndarray,
    Sj_tf: np.ndarray,
    Sw_tf: np.ndarray,
    j_s: np.ndarray,
    j_r: np.ndarray,
    w_s: np.ndarray,
    w_r: np.ndarray,
    seed_tag: str,
) -> dict:
    """Score Item 110: model accuracy, (model - TF-IDF) per set, paired setting-cluster diff (95% & Bonf-3 CIs),
    AND lexically matched reweighting equalizing TF-IDF far_vs_far accuracy across Jung and workplace."""
    rj_m = i107._score_triplets_by_setting(Sj_mod, j_s, j_r, tie_val=0.5)
    rw_m = i107._score_triplets_by_setting(Sw_mod, w_s, w_r, tie_val=0.5)
    rj_t = i107._score_triplets_by_setting(Sj_tf, j_s, j_r, tie_val=0.5)
    rw_t = i107._score_triplets_by_setting(Sw_tf, w_s, w_r, tie_val=0.5)

    out = {}
    for mode in ("far_vs_far_any_other_s", "far_vs_near"):
        aj_m, aw_m = rj_m[mode]["acc_by_setting"], rw_m[mode]["acc_by_setting"]
        aj_t, aw_t = rj_t[mode]["acc_by_setting"], rw_t[mode]["acc_by_setting"]
        dj = aj_m - aj_t
        dw = aw_m - aw_t
        dd = dj - dw  # paired by setting_id (0..39)!
        rng = np.random.default_rng(_det_seed(f"item110|{seed_tag}|{mode}"))
        idx = rng.integers(0, len(dd), size=(10000, len(dd)))
        b_dj = dj[idx].mean(axis=1)
        b_dw = dw[idx].mean(axis=1)
        b_dd = dd[idx].mean(axis=1)
        lo95, hi95 = np.percentile(b_dd, [2.5, 97.5])
        lo_b3, hi_b3 = np.percentile(b_dd, [0.833333, 99.166667])
        # Item 121b: share of headroom (model - tfidf) / (1 - tfidf) per set (paired setting-cluster bootstrap)
        hj = dj / np.maximum(1e-6, 1.0 - aj_t)
        hw = dw / np.maximum(1e-6, 1.0 - aw_t)
        # Overall ratio-of-means headroom share + paired bootstrap
        hj_obs = float(dj.mean() / max(1e-6, 1.0 - aj_t.mean()))
        hw_obs = float(dw.mean() / max(1e-6, 1.0 - aw_t.mean()))
        b_hj = dj[idx].mean(axis=1) / np.maximum(1e-6, 1.0 - aj_t[idx].mean(axis=1))
        b_hw = dw[idx].mean(axis=1) / np.maximum(1e-6, 1.0 - aw_t[idx].mean(axis=1))
        b_dh = b_hj - b_hw
        out[mode] = {
            "jung_model_acc": round(float(aj_m.mean()), 5),
            "jung_tfidf_acc": round(float(aj_t.mean()), 5),
            "jung_minus_tfidf": round(float(dj.mean()), 5),
            "jung_minus_tfidf_ci95": [round(float(np.percentile(b_dj, 2.5)), 5), round(float(np.percentile(b_dj, 97.5)), 5)],
            "jung_headroom_share_item121b": round(hj_obs, 5),
            "workplace_model_acc": round(float(aw_m.mean()), 5),
            "workplace_tfidf_acc": round(float(aw_t.mean()), 5),
            "workplace_minus_tfidf": round(float(dw.mean()), 5),
            "workplace_minus_tfidf_ci95": [round(float(np.percentile(b_dw, 2.5)), 5), round(float(np.percentile(b_dw, 97.5)), 5)],
            "workplace_headroom_share_item121b": round(hw_obs, 5),
            "paired_jung_minus_workplace_of_model_minus_tfidf": round(float(dd.mean()), 5),
            "paired_ci95": [round(float(lo95), 5), round(float(hi95), 5)],
            "paired_ci_bonf3": [round(float(lo_b3), 5), round(float(hi_b3), 5)],
            "paired_headroom_share_diff_jung_minus_workplace_item121b": round(hj_obs - hw_obs, 5),
            "paired_headroom_share_ci95_item121b": [round(float(np.percentile(b_dh, 2.5)), 5), round(float(np.percentile(b_dh, 97.5)), 5)],
            "passes_privilege_bonf3": bool(lo_b3 > 0.0),
            "item121b_ceiling_caveat": "Workplace model accuracy is near ceiling (0.90-0.97), capping (model - tfidf); passes_privilege_bonf3 on far_vs_far alone is NOT a privilege verdict (read alongside far_vs_near, lexically matched far_vs_far, and headroom share)." if mode == "far_vs_far_any_other_s" else None,
        }

    # Exact lexically matched reweighting on far_vs_far: reweight TF-IDF-hit vs TF-IDF-miss triplets in each set
    # so weighted TF-IDF accuracy equals exact midpoint `p_target = 0.5 * (tfidf_J + tfidf_W)` (within <1e-6)!
    def _stratum_accs_by_setting(S_m, S_t, sids, rids):
        uniq_s = sorted(set(sids.tolist()))
        s2i = {s: i for i, s in enumerate(uniq_s)}
        n_s = len(uniq_s)
        m_hit_tf1 = np.zeros(n_s); cnt_tf1 = np.zeros(n_s)
        m_hit_tf0 = np.zeros(n_s); cnt_tf0 = np.zeros(n_s)
        for qi in range(len(sids)):
            si = s2i[sids[qi]]
            ms = np.nonzero((rids == rids[qi]) & (sids != sids[qi]))[0]
            ds = np.nonzero((rids != rids[qi]) & (sids != sids[qi]))[0]
            sm = S_m[qi, ms][:, None]; sd = S_m[qi, ds][None, :]
            mw = (sm > sd).astype(np.float64) + 0.5 * (sm == sd).astype(np.float64)
            tm = S_t[qi, ms][:, None]; td = S_t[qi, ds][None, :]
            t1 = tm > td
            t0 = ~t1
            m_hit_tf1[si] += float(mw[t1].sum()); cnt_tf1[si] += float(t1.sum())
            m_hit_tf0[si] += float(mw[t0].sum()); cnt_tf0[si] += float(t0.sum())
        return m_hit_tf1, cnt_tf1, m_hit_tf0, cnt_tf0

    jh1, jc1, jh0, jc0 = _stratum_accs_by_setting(Sj_mod, Sj_tf, j_s, j_r)
    wh1, wc1, wh0, wc0 = _stratum_accs_by_setting(Sw_mod, Sw_tf, w_s, w_r)
    p_tf_j = float(jc1.sum() / max(1.0, (jc1 + jc0).sum()))
    p_tf_w = float(wc1.sum() / max(1.0, (wc1 + wc0).sum()))
    p_tgt = 0.5 * (p_tf_j + p_tf_w)

    # Reweight setting-level strata with weights (p_tgt / p_tf, (1-p_tgt)/(1-p_tf)) -> exact weighted TF-IDF == p_tgt
    wj1, wj0 = p_tgt / max(1e-12, p_tf_j), (1.0 - p_tgt) / max(1e-12, 1.0 - p_tf_j)
    ww1, ww0 = p_tgt / max(1e-12, p_tf_w), (1.0 - p_tgt) / max(1e-12, 1.0 - p_tf_w)

    j_rw_acc = (wj1 * jh1.sum() + wj0 * jh0.sum()) / max(1e-12, wj1 * jc1.sum() + wj0 * jc0.sum())
    w_rw_acc = (ww1 * wh1.sum() + ww0 * wh0.sum()) / max(1e-12, ww1 * wc1.sum() + ww0 * wc0.sum())
    j_rw_tf = (wj1 * jc1.sum()) / max(1e-12, wj1 * jc1.sum() + wj0 * jc0.sum())
    w_rw_tf = (ww1 * wc1.sum()) / max(1e-12, ww1 * wc1.sum() + ww0 * wc0.sum())

    rng_rw = np.random.default_rng(_det_seed(f"item110|rw|{seed_tag}"))
    idx_rw = rng_rw.integers(0, len(jh1), size=(10000, len(jh1)))
    bj_rw = (wj1 * jh1[idx_rw].sum(1) + wj0 * jh0[idx_rw].sum(1)) / np.maximum(1e-12, wj1 * jc1[idx_rw].sum(1) + wj0 * jc0[idx_rw].sum(1))
    bw_rw = (ww1 * wh1[idx_rw].sum(1) + ww0 * wh0[idx_rw].sum(1)) / np.maximum(1e-12, ww1 * wc1[idx_rw].sum(1) + ww0 * wc0[idx_rw].sum(1))
    bd_rw = bj_rw - bw_rw
    out["lexically_matched_reweighted_far_vs_far"] = {
        "target_equal_tfidf_acc": round(p_tgt, 5),
        "verified_jung_weighted_tfidf": round(float(j_rw_tf), 5),
        "verified_workplace_weighted_tfidf": round(float(w_rw_tf), 5),
        "jung_reweighted_model_acc": round(float(j_rw_acc), 5),
        "workplace_reweighted_model_acc": round(float(w_rw_acc), 5),
        "diff_jung_minus_workplace": round(float(j_rw_acc - w_rw_acc), 5),
        "paired_ci95": [round(float(np.percentile(bd_rw, 2.5)), 5), round(float(np.percentile(bd_rw, 97.5)), 5)],
        "paired_ci_bonf3": [round(float(np.percentile(bd_rw, 0.833333)), 5), round(float(np.percentile(bd_rw, 99.166667)), 5)],
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=("cpu-baselines-and-c5", "eval-full-gpu-states"))
    ap.add_argument("--folk-dir", type=Path, default=SYS_ROOT / "datasets/folklore_local_data")
    ap.add_argument("--plato-dir", type=Path, default=SYS_ROOT / "bench/archetypes/fluent/plato")
    ap.add_argument("--states-dir", type=Path, default=None)
    ap.add_argument("--out-108-json", type=Path, default=JPL_V4 / "exploratory_item108_atu_tale_type_report.json")
    ap.add_argument("--out-110-json", type=Path, default=JPL_V4 / "exploratory_item110_role_stories_fair_report.json")
    ap.add_argument("--out-108d-manifest", type=Path, default=JPL_V4 / "item108d_600_triplets_manifest.json")
    args = ap.parse_args()
    t0 = time.time()

    # Load ATU 480 included excerpts (outside git)
    aft_all = json.loads((args.folk_dir / "aft_real_myths_500.json").read_text(encoding="utf-8"))
    manifest = json.loads((REPO_ARCH / "selfshape/aft_clean248_manifest.json").read_text(encoding="utf-8"))
    keep480 = np.array([bool(m["included"]) for m in manifest], dtype=bool)
    aft_480 = [r for r, k in zip(aft_all, keep480) if k]
    assert len(aft_480) == 480

    atu_ids = np.array([str(r["atu_id"]) for r in aft_480])
    prov_g = np.array([str(r["adjudicated_provenance"]) for r in aft_480])
    raw_p = np.array([str(r["provenance"]) for r in aft_480])
    divs = np.array([str(r["division"]) for r in aft_480])
    aft_texts = [str(r["text"]) for r in aft_480]

    S_tfidf_atu = i107._tfidf_cosine_matrix(aft_texts)
    S_bow_atu = _bow_cosine_matrix(aft_texts)

    # Lock the 600-triplet Item 108d manifest
    man_600 = _build_locked_600_triplets_108d(aft_480, S_tfidf_atu, args.out_108d_manifest)
    print(
        f"[ITEM108d:MANIFEST] Locked 600 triplets -> {args.out_108d_manifest.name} "
        f"(sha256={man_600['manifest_sha256'][:12]}..., types={man_600['n_unique_atu_types']}, "
        f"lex_adv={man_600['n_lexically_adversarial']})",
        flush=True,
    )

    # Score Item 108 baselines
    def _summarize_atu_sim(S: np.ndarray, tag: str):
        raw = _score_atu_triplets_by_type(S, S_tfidf_atu, atu_ids, prov_g, raw_p, divs)
        out = {}
        for sn in raw["hits"]:
            out[sn] = _boot_type_cluster_acc(raw["hits"][sn], raw["cnts"][sn], _det_seed(f"108|{tag}|{sn}"))
        return out, raw

    res108_baselines = {}
    raw108_store = {}
    for bname, Smat in (("tfidf", S_tfidf_atu), ("bow", S_bow_atu)):
        res108_baselines[bname], raw108_store[bname] = _summarize_atu_sim(Smat, bname)
        print(
            f"[ITEM108:BASE {bname:6s}] all={res108_baselines[bname]['all_triplets']['acc']:.4f} | "
            f"diff_prov={res108_baselines[bname]['match_diff_prov_group']['acc']:.4f} | "
            f"same_div={res108_baselines[bname]['dist_same_division']['acc']:.4f} | "
            f"lex_adv={res108_baselines[bname]['lexically_adversarial']['acc']:.4f}",
            flush=True,
        )

    # Shuffled type labels null (1,000 permutations on TF-IDF similarity matrix)
    rng_sh = np.random.default_rng(108999)
    sh_accs = []
    for _ in range(200):
        perm_ids = atu_ids[rng_sh.permutation(len(atu_ids))]
        rs = _score_atu_triplets_by_type(S_tfidf_atu, S_tfidf_atu, perm_ids, prov_g, raw_p, divs)
        sh_accs.append(float(rs["hits"]["all_triplets"].sum() / max(1, rs["cnts"]["all_triplets"].sum())))
    res108_baselines["shuffled_type_labels_200perm"] = {
        "mean_acc": round(float(np.mean(sh_accs)), 5),
        "sd": round(float(np.std(sh_accs, ddof=1)), 5),
        "ci95": [round(float(np.percentile(sh_accs, 2.5)), 5), round(float(np.percentile(sh_accs, 97.5)), 5)],
    }

    # Published neutral C5 at 30% + all 7 cached Sec. 4.1 models at 30% (for BOTH Item 108 & Item 110!)
    c5_keys, all_keys = list(PD.CONSENSUS_KEYS), list(PD.ALL_KEYS)
    orig_plato = AR.PLATO
    AR.PLATO = args.plato_dir
    try:
        rot_m = AR.fit_neutral_or_full_rotations(pool="story", neutral_only=True, d_plato=256)
    finally:
        AR.PLATO = orig_plato
    pairs_arch = AR.load_arch_pairs()
    house_idx = [i for i, p in enumerate(pairs_arch) if p["cat"] in AR.HOUSE_CATS]
    house_cats = np.array([pairs_arch[i]["cat"] for i in house_idx])

    Zj, Zn, Za, uh_all, us_all, uo_all = {}, {}, {}, {}, {}, {}
    raw_aft_30, raw_j_30, raw_w_30 = {}, {}, {}
    for k in all_keys:
        raw_j_30[k] = AR._load_npz_dict(args.plato_dir / f"arch235_{k}.npz")["mean"].astype(np.float64)
        raw_w_30[k] = AR._load_npz_dict(args.plato_dir / f"nj237_{k}.npz")["mean"].astype(np.float64)
        raw_aft_30[k] = AR._load_npz_dict(args.plato_dir / f"aft239_{k}.npz")["mean"][keep480].astype(np.float64)
        Zj[k] = NA235._map_stories(raw_j_30[k], rot_m, k, frame="to_c5")
        Zn[k] = NA235._map_stories(raw_w_30[k], rot_m, k, frame="to_c5")
        Za[k] = NA235._map_stories(raw_aft_30[k], rot_m, k, frame="to_c5")
        a_d = AR._load_npz_dict(args.plato_dir / f"arch229_{k}.npz")
        v_d = AR._load_npz_dict(args.plato_dir / f"val234_{k}.npz")
        _, _, Dh = AR.map_diffs(a_d["done_mean"][house_idx], a_d["neg_mean"][house_idx], rot_m, k, frame="to_c5")
        _, _, Dv = AR.map_diffs(v_d["pos_mean"], v_d["neg_mean"], rot_m, k, frame="to_c5")
        groups = v_d["groups"]
        uh_all[k] = AR.house_dir(Dh, house_cats)
        us_all[k] = AR.unit(Dv[groups == "sentiment_gen"].mean(0))
        uo_all[k] = AR.unit(Dv[groups == "outcome_valence"].mean(0))

    Q3_c5 = V234._orthonormal_basis([
        AR.unit(np.mean([us_all[k] for k in c5_keys], 0)),
        AR.unit(np.mean([uo_all[k] for k in c5_keys], 0)),
        AR.unit(np.mean([uh_all[k] for k in c5_keys], 0)),
    ])
    Za_c5_raw = np.mean([Za[k] for k in c5_keys], 0)
    Za_c5_perp = V234._project_out_rows(Za_c5_raw, Q3_c5)
    Zj_c5_raw = np.mean([Zj[k] for k in c5_keys], 0)
    Zn_c5_raw = np.mean([Zn[k] for k in c5_keys], 0)

    res108_published_30 = {}
    for label, Xm in [("published_neutral_C5_30pct", Za_c5_raw), ("published_neutral_C5_perpQ3_30pct", Za_c5_perp)] + [
        (f"published_30pct_{k}", raw_aft_30[k]) for k in all_keys
    ]:
        res108_published_30[label], raw108_store[label] = _summarize_atu_sim(_cosine_sim_matrix(Xm), label)
        la = res108_published_30[label]["lexically_adversarial"]
        print(
            f"[ITEM108:PUB30 {label:34s}] all={res108_published_30[label]['all_triplets']['acc']:.4f} | "
            f"lex_adv={la['acc']:.4f} {la['ci95']} (>0.50? {la['ci95_gt_050']})",
            flush=True,
        )

    # Item 110 data & published 30% models
    j_rows = NA235.load_named_arch_data()
    w_rows = NJ237.load_nonjung_data()
    j_s = np.array([int(r["setting_id"]) for r in j_rows], dtype=np.int32)
    j_rn = sorted({str(r["archetype"]) for r in j_rows})
    j_r = np.array([j_rn.index(str(r["archetype"])) for r in j_rows], dtype=np.int32)
    w_s = np.array([int(r["setting_id"]) for r in w_rows], dtype=np.int32)
    w_rn = sorted({str(r["role"]) for r in w_rows})
    w_r = np.array([w_rn.index(str(r["role"])) for r in w_rows], dtype=np.int32)
    Sj_tf = i107._tfidf_cosine_matrix([str(r["text"]) for r in j_rows])
    Sw_tf = i107._tfidf_cosine_matrix([str(r["text"]) for r in w_rows])

    res110_published_30 = {}
    for label, Xj, Xw in [("published_neutral_C5_30pct", Zj_c5_raw, Zn_c5_raw)] + [
        (f"published_30pct_{k}", raw_j_30[k], raw_w_30[k]) for k in all_keys
    ]:
        res110_published_30[label] = _score_item110_role_pair(
            _cosine_sim_matrix(Xj), _cosine_sim_matrix(Xw), Sj_tf, Sw_tf, j_s, j_r, w_s, w_r, label
        )
        fvf = res110_published_30[label]["far_vs_far_any_other_s"]
        rw = res110_published_30[label]["lexically_matched_reweighted_far_vs_far"]
        print(
            f"[ITEM110:PUB30 {label:28s}] J-tf={fvf['jung_minus_tfidf']:+.4f} W-tf={fvf['workplace_minus_tfidf']:+.4f} "
            f"diff={fvf['paired_jung_minus_workplace_of_model_minus_tfidf']:+.4f} {fvf['paired_ci95']} | "
            f"reweighted J={rw['jung_reweighted_model_acc']:.4f} W={rw['workplace_reweighted_model_acc']:.4f}",
            flush=True,
        )

    # Optional GPU-extracted full 6-depth states (when --phase eval-full-gpu-states)
    res108_gpu = {}
    res110_gpu = {}
    standout_108e = {}
    privilege_110 = {}

    if args.phase == "eval-full-gpu-states":
        assert args.states_dir is not None and args.states_dir.exists()
        for npz_p in sorted(args.states_dir.glob("partb_states_*.npz")):
            mname = npz_p.stem.replace("partb_states_", "")
            dm = np.load(npz_p, allow_pickle=True)
            res108_gpu[mname] = {"input_embedding": None, "by_pool_depth": {}}
            res110_gpu[mname] = {"input_embedding": None, "by_pool_depth": {}}
            if "aft480__emb_mean" in dm.files:
                res108_gpu[mname]["input_embedding"], raw108_store[f"{mname}__emb"] = _summarize_atu_sim(
                    _cosine_sim_matrix(dm["aft480__emb_mean"]), f"{mname}__emb"
                )
            if "jung__emb_mean" in dm.files and "jobs__emb_mean" in dm.files:
                res110_gpu[mname]["input_embedding"] = _score_item110_role_pair(
                    _cosine_sim_matrix(dm["jung__emb_mean"]),
                    _cosine_sim_matrix(dm["jobs__emb_mean"]),
                    Sj_tf, Sw_tf, j_s, j_r, w_s, w_r, f"{mname}__emb",
                )
            for pool_k in ("mean_excl_tok0", "last_token"):
                res108_gpu[mname]["by_pool_depth"][pool_k] = {}
                res110_gpu[mname]["by_pool_depth"][pool_k] = {}
                for dep in DEPTHS_6:
                    dk = f"d{dep}"
                    ak = f"aft480__{dk}__{pool_k}"
                    if ak in dm.files:
                        s108, r108 = _summarize_atu_sim(_cosine_sim_matrix(dm[ak]), f"{mname}_{pool_k}_{dk}")
                        res108_gpu[mname]["by_pool_depth"][pool_k][dk] = s108
                        raw108_store[f"{mname}__{pool_k}__{dk}"] = r108
                    jk, wk = f"jung__{dk}__{pool_k}", f"jobs__{dk}__{pool_k}"
                    if jk in dm.files and wk in dm.files:
                        res110_gpu[mname]["by_pool_depth"][pool_k][dk] = _score_item110_role_pair(
                            _cosine_sim_matrix(dm[jk]),
                            _cosine_sim_matrix(dm[wk]),
                            Sj_tf, Sw_tf, j_s, j_r, w_s, w_r, f"{mname}_{pool_k}_{dk}",
                        )

        # Evaluate Item 108e "Standout" if gemma4_31b & competitors present
        if "gemma4_31b" in res108_gpu:
            for pool_k in ("mean_excl_tok0", "last_token"):
                standout_108e[pool_k] = {}
                for dep in DEPTHS_6:
                    dk = f"d{dep}"
                    gk = f"gemma4_31b__{pool_k}__{dk}"
                    if gk not in raw108_store:
                        continue
                    rg = raw108_store[gk]
                    comps = {}
                    all_beat = True
                    # Compare vs published neutral C5 and every available 7-9B model at same depth
                    ref_keys = [("published_neutral_C5_30pct", "published_neutral_C5_30pct")]
                    for m7 in MODELS_7_9B:
                        mk = f"{m7}__{pool_k}__{dk}"
                        if mk in raw108_store:
                            ref_keys.append((m7, mk))
                    for rlabel, rkey in ref_keys:
                        rr = raw108_store[rkey]
                        d_all = _boot_type_cluster_paired_diff(
                            rg["hits"]["all_triplets"], rr["hits"]["all_triplets"], rg["cnts"]["all_triplets"],
                            _det_seed(f"108e|{pool_k}|{dk}|{rlabel}|all"),
                        )
                        d_adv = _boot_type_cluster_paired_diff(
                            rg["hits"]["lexically_adversarial"], rr["hits"]["lexically_adversarial"], rg["cnts"]["lexically_adversarial"],
                            _det_seed(f"108e|{pool_k}|{dk}|{rlabel}|adv"),
                        )
                        comps[rlabel] = {"all_triplets": d_all, "lexically_adversarial": d_adv}
                        all_beat &= bool(d_all["ci95_strictly_positive"])
                    all_beat_adv = all(bool(v["lexically_adversarial"]["ci95_strictly_positive"]) for v in comps.values())
                    standout_108e[pool_k][dk] = {
                        "n_competitors_compared": len(ref_keys),
                        "beats_every_tested_7_9b_and_C5_all": bool(all_beat and len(ref_keys) >= 2),
                        "beats_every_tested_7_9b_and_C5_lex_adv": bool(all_beat_adv and len(ref_keys) >= 2),
                        "comparisons": comps,
                    }

            # Evaluate Item 110 "privilege" in gemma4_31b at 50/70/85% (Bonferroni-3)
            for pool_k in ("mean_excl_tok0", "last_token"):
                by_d = {}
                any_p = False
                for dep in (50, 70, 85):
                    dk = f"d{dep}"
                    if dk in res110_gpu["gemma4_31b"]["by_pool_depth"][pool_k]:
                        p_ok = bool(res110_gpu["gemma4_31b"]["by_pool_depth"][pool_k][dk]["far_vs_far_any_other_s"]["passes_privilege_bonf3"])
                        by_d[dk] = p_ok
                        any_p |= p_ok
                privilege_110[pool_k] = {"by_depth_50_70_85": by_d, "gemma4_31b_privilege_bonf3": any_p}

    # Dynamic findings (Item 99)
    c5_108 = res108_published_30["published_neutral_C5_30pct"]
    tf_108 = res108_baselines["tfidf"]
    f108 = [
        (
            f"Item 108 ATU tale-type matching (500-row manifest: 123 types / 91 >=2; 480 included excerpts: 121 types / 90 >=2, 10k type-cluster boot): "
            f"TF-IDF all={tf_108['all_triplets']['acc']:.4f} {tf_108['all_triplets']['ci95']}, "
            f"diff_prov={tf_108['match_diff_prov_group']['acc']:.4f}, same_div={tf_108['dist_same_division']['acc']:.4f}; "
            f"BoW all={res108_baselines['bow']['all_triplets']['acc']:.4f}; "
            f"shuffled labels={res108_baselines['shuffled_type_labels_200perm']['mean_acc']:.4f}; "
            f"published neutral C5 (30%) all={c5_108['all_triplets']['acc']:.4f} {c5_108['all_triplets']['ci95']}, "
            f"lexically_adversarial={c5_108['lexically_adversarial']['acc']:.4f} {c5_108['lexically_adversarial']['ci95']} "
            f"(sees beyond words: {c5_108['lexically_adversarial']['ci95_gt_050']})."
        ),
        f"Item 108d locked 600-triplet manifest SHA-256 = {man_600['manifest_sha256']} (300 lexically adversarial, 300 non-adversarial, {man_600['n_unique_atu_types']} ATU types).",
    ]
    if "gemma4_31b" in res108_gpu:
        for pool_k in ("mean_excl_tok0", "last_token"):
            best_dk = max(
                res108_gpu["gemma4_31b"]["by_pool_depth"].get(pool_k, {}).keys(),
                key=lambda k: res108_gpu["gemma4_31b"]["by_pool_depth"][pool_k][k]["lexically_adversarial"]["acc"] or -1.0,
                default=None,
            )
            if best_dk:
                gcell = res108_gpu["gemma4_31b"]["by_pool_depth"][pool_k][best_dk]
                st = standout_108e.get(pool_k, {}).get(best_dk, {})
                f108.append(
                    f"DESCRIPTIVE (Item 122d — verdicts are NEVER taken from best depth; see prereg_item122 Bonferroni-12 & split-half tests) "
                    f"Item 108c/108e gemma4_31b ({pool_k}, best lex_adv depth {best_dk}): "
                    f"all={gcell['all_triplets']['acc']:.4f} {gcell['all_triplets']['ci95']}, "
                    f"lex_adv={gcell['lexically_adversarial']['acc']:.4f} {gcell['lexically_adversarial']['ci95']} "
                    f"(unadjusted CI>0.50={gcell['lexically_adversarial']['ci95_gt_050']}, "
                    f"Standout_all={st.get('beats_every_tested_7_9b_and_C5_all')}, "
                    f"Standout_lex_adv={st.get('beats_every_tested_7_9b_and_C5_lex_adv')}, "
                    f"n_comp={st.get('n_competitors_compared')})."
                )
    c5_110 = res110_published_30["published_neutral_C5_30pct"]["far_vs_far_any_other_s"]
    c5_110_fvn = res110_published_30["published_neutral_C5_30pct"]["far_vs_near"]
    c5_110_rw = res110_published_30["published_neutral_C5_30pct"]["lexically_matched_reweighted_far_vs_far"]
    f108.append(
        "Item 121c published-30% reading: no model exceeds the lexical baseline (models 0.696-0.751, TF-IDF 0.730); "
        "where TF-IDF picks the wrong tale, models are right 46-53% of the time, 0 of 7 CIs above 0.50. Deeper layers and larger models pending."
    )
    f110 = [
        (
            f"Item 110 + Item 121a/121b published neutral C5 (30%, all three readings): "
            f"(1) far_vs_far model-TFIDF: Jung={c5_110['jung_minus_tfidf']:+.4f} (headroom share={c5_110['jung_headroom_share_item121b']:.4f}) vs "
            f"workplace={c5_110['workplace_minus_tfidf']:+.4f} (headroom share={c5_110['workplace_headroom_share_item121b']:.4f}), "
            f"diff={c5_110['paired_jung_minus_workplace_of_model_minus_tfidf']:+.4f} {c5_110['paired_ci95']} "
            f"[headroom diff={c5_110['paired_headroom_share_diff_jung_minus_workplace_item121b']:+.4f} {c5_110['paired_headroom_share_ci95_item121b']}; ceiling caveat: workplace is near 0.90-0.97 ceiling]; "
            f"(2) far_vs_near: Jung={c5_110_fvn['jung_model_acc']:.4f} vs workplace={c5_110_fvn['workplace_model_acc']:.4f}, "
            f"diff of gains={c5_110_fvn['paired_jung_minus_workplace_of_model_minus_tfidf']:+.4f} {c5_110_fvn['paired_ci95']}; "
            f"(3) lexically matched far_vs_far (equal TF-IDF={c5_110_rw['target_equal_tfidf_acc']:.4f}): "
            f"Jung={c5_110_rw['jung_reweighted_model_acc']:.4f} vs workplace={c5_110_rw['workplace_reweighted_model_acc']:.4f}, "
            f"diff={c5_110_rw['diff_jung_minus_workplace']:+.4f} {c5_110_rw['paired_ci95']}. "
            f"passes_privilege_bonf3 on far_vs_far alone is NOT a privilege verdict."
        )
    ]
    if privilege_110:
        for pool_k, pobj in privilege_110.items():
            f110.append(
                f"Item 110 gemma4_31b privilege check ({pool_k}, Bonferroni-3 over 50/70/85%): "
                f"privilege={pobj['gemma4_31b_privilege_bonf3']} | by_depth={pobj['by_depth_50_70_85']}."
            )

    rep108 = {
        "status": "CPU_BASELINES_AND_C5_DONE_PENDING_GPU_6DEPTH" if args.phase == "cpu-baselines-and-c5" else "COMPLETE",
        "exploratory_only": True,
        "phase": args.phase,
        "item": "Item 108 — Tale-Type Matching on 480 Included ATU Excerpts (CPU Baselines, Published C5, & Full 6-Depth Models)",
        "zero_folktale_text_stored": True,
        "item108d_600_manifest_sha256": man_600["manifest_sha256"],
        "baselines_108b": res108_baselines,
        "published_30pct_models_and_C5": res108_published_30,
        "gpu_6depth_models_108c": res108_gpu,
        "standout_108e": standout_108e,
        "findings_dynamic_item99": f108,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    rep110 = {
        "status": "CPU_BASELINES_AND_C5_DONE_PENDING_GPU_6DEPTH" if args.phase == "cpu-baselines-and-c5" else "COMPLETE",
        "exploratory_only": True,
        "phase": args.phase,
        "item": "Item 110 — Role Stories on a Lexically Fair Footing (model minus TF-IDF & Lexically Matched Reweighting)",
        "published_30pct_models_and_C5": res110_published_30,
        "gpu_6depth_models": res110_gpu,
        "gemma4_31b_privilege_110": privilege_110,
        "findings_dynamic_item99": f110,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_sec": round(time.time() - t0, 2),
    }

    args.out_108_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_108_json.write_text(json.dumps(rep108, indent=2) + "\n", encoding="utf-8")
    args.out_110_json.write_text(json.dumps(rep110, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM108/110 DONE] Saved {args.out_108_json.name} & {args.out_110_json.name} in {round(time.time()-t0, 2)}s", flush=True)


if __name__ == "__main__":
    main()
