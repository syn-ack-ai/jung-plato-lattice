#!/usr/bin/env python3
"""
Pre-Registered Item 133 B3 Role Figures — Registered Neural-State Scorer (CPU ONLY).

PRE-COMMITTED STRICTLY BEFORE ANY B3 NEURAL STATE IS EXTRACTED OR READ.
Authority:
  - AUTHOR'S REPLY TO THE B3 PRE-SCORING REPORT (41acae3e), 2026-12-02 (Points 1-5)
  - Item 133 Frozen Design (133a-133ag), Deviation 6 Point 4 (one-shot matching),
    Deviation 7 Point 2 (`eval_b3_oneshot_within_family_d7`), Exception 6a (`133z` base-vs-chat).

Strict Compliance Guarantees:
  1. B3 scoring follows the registered plan ONLY:
       - One-shot cross-setting matching (chance = 0.125), calling unmodified
         `archetype_probe_v1.py::eval_b3_oneshot_within_family_d7` (`0798f243...`) verbatim.
       - Per-family fusion gain over the exact 25-member word-only baseline (16 declared lexical
         members + 9 D1-a pseudo-models), with weights fitted strictly on `selection_107`
         (`ac1210be...`) via 5-fold setting-grouped CV and applied ONCE to `test_107` (`96eee3c1...`),
         with setting-clustered 10,000-draw bootstrap 98.75% CIs (Bonferroni-4) + 95% CIs beside them.
       - `jung_vs_control_verdict = "NOT_SCORED_PARITY_GATE_FAILED"` (enforced by assertion).
       - 32-role table explicitly labelled `descriptive_only=True`, `no_verdict_words=True`,
         `no_privilege_claim=True`.
  2. Locked 214-setting split enforced by SHA-256 against `prereg_item133_b3_locked_214_split_manifest.json`
     (`used_214_sha256`, `selection_107_sha256`, `test_107_sha256`, `locked_extract_6848_jsonl_sha256`).
     The 27 incomplete settings and 9 extra complete settings are strictly excluded.
  3. Reads & Depths (Author's Reply Point 3 + 133h + 133r):
       - All 6 registered depths (`15, 30, 50, 70, 85, 90%`), per-model neutral-corpus PCA-256 (`133h`)
         fitted strictly on Wave B1/B2 `sec41_states_<mkey>.npz` (`tr_{read}_{d}[tr_ok]`) at identical
         `(model, depth, read)`.
       - Depth selection (`133r`): single depth `d*` selected strictly on `selection_107` (highest mean
         standalone one-shot top-1 across the 4 families on `selection_107`), scored once on `test_107`,
         with `d30` (`30%`) AND the full 6-depth grid reported beside it.
       - Registered `clause_end` reported alongside the explicitly labelled **exploratory companion**
         `word_mean` (whole-story mean over all word tokens — the paper's read-position correction),
         using identical one-shot matching and identical 25-member baselines.
       - Exact-tie share reported beside every one-shot accuracy figure.
  4. Models (Author's Reply Point 4 + Standing Rule + Exception 6a):
       - Lead base models (Standing Rule): `gemma4_31b_base`, `gemma4_e4b_base`, `qwen35_9b_base`,
         `qwen3_06b_base`, `mistral7b_base`, `olmo3_7b_base` (+ optional 7th `llama31_8b_base`
         reported beside the 6 without changing the 6-model aggregate).
       - Chat twins (STRICTLY under Exception 6a for registered `Item 133z` base-vs-chat contrast only):
         `gemma4_31b`, `gemma4_e4b`, `qwen35_9b`, `qwen3_06b`, `mistral7b`, `olmo3_7b`
         (+ optional 7th `llama31_8b` reported beside without changing the 6-pair `133z` reading).
       - `qwen38_27b` strictly excluded (B3 verifier; same-family Qwen disclosure on Qwen models).
  5. Privacy Firewall: ZERO story text written to JSON, stdout, or logs.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import archetype_probe_v1 as AP
import run_prereg_item133_prescoring_text_report_cpu as P133

B3_FAMILIES = ("jung_figures", "benne_sheats_group", "belbin_team", "office_workplace")
DEPTHS_6 = (15, 30, 50, 70, 85, 90)

LEAD_BASE_6 = (
    "gemma4_31b_base",
    "gemma4_e4b_base",
    "qwen35_9b_base",
    "qwen3_06b_base",
    "mistral7b_base",
    "olmo3_7b_base",
)
OPTIONAL_7TH_BASE = "llama31_8b_base"

EXCEPTION_6A_CHAT_6 = (
    "gemma4_31b",
    "gemma4_e4b",
    "qwen35_9b",
    "qwen3_06b",
    "mistral7b",
    "olmo3_7b",
)
OPTIONAL_7TH_CHAT = "llama31_8b"

PAIRS_133Z_6 = tuple(zip(LEAD_BASE_6, EXCEPTION_6A_CHAT_6))
PAIR_133Z_7TH = (OPTIONAL_7TH_BASE, OPTIONAL_7TH_CHAT)

ALL_14_MODELS = LEAD_BASE_6 + (OPTIONAL_7TH_BASE,) + EXCEPTION_6A_CHAT_6 + (OPTIONAL_7TH_CHAT,)
EXCLUDED_VERIFIER_MODELS = ("qwen38_27b",)

READ_SPECS = (
    {
        "read_key": "clause_end",
        "report_section": "registered_clause_end",
        "sec41_prefix": "tr_clause_end",
        "b3_prefix": "clause_end_d",
        "is_exploratory_companion": False,
        "label": "registered B3 read position (clause_end)",
    },
    {
        "read_key": "word_mean",
        "report_section": "exploratory_companion_word_mean",
        "sec41_prefix": "tr_word_mean",
        "b3_prefix": "word_mean_d",
        "is_exploratory_companion": True,
        "label": "exploratory companion — whole-story mean over all word tokens (the paper's read-position correction), same one-shot matching and 25-member baselines",
    },
)

N_BOOT = 10000
SEED_BOOT_BASE = 133700
SEED_D7_BASE = 133850


def _sha256_int_list(vals: Sequence[int]) -> str:
    return hashlib.sha256(json.dumps([int(x) for x in vals], separators=(",", ":")).encode("utf-8")).hexdigest()


def _exact_tie_share(pair_scores: np.ndarray, tol: float = 1e-12) -> float:
    mx = pair_scores.max(axis=1, keepdims=True)
    n_max = np.sum(pair_scores >= mx - tol, axis=1)
    return round(float(np.mean(n_max > 1)), 6)


def _fit_neutral_pca_from_matrix(X: np.ndarray, d_out: int = 256) -> Tuple[np.ndarray, np.ndarray, float]:
    """Exact `133h` neutral-corpus PCA-256 matching `archetype_probe_v1.py::fit_neutral_pca_256`."""
    Xd = np.asarray(X, dtype=np.float64)
    mu = Xd.mean(axis=0, keepdims=True)
    Xc = Xd - mu
    n, p = Xc.shape
    k = min(int(d_out), n - 1, p)
    if p <= n:
        cov = (Xc.T @ Xc) / float(n)
        vals, vecs = np.linalg.eigh(cov)
        idx = np.argsort(vals)[::-1][:k]
        V = vecs[:, idx]
    else:
        # Thin SVD avoids forming p x p matrix when d_model > n (exact same right singular vectors)
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        V = vt[:k].T
    Z = Xc @ V
    rms = max(1e-12, float(np.sqrt(np.mean(Z ** 2))))
    return mu, V, rms


def _score_standalone_oneshot(
    pair_scores: np.ndarray,
    pair_meta: Dict[str, Any],
    boot_draws: np.ndarray,
) -> Dict[str, Any]:
    res = AP.score_b3_oneshot_pair_scores(pair_scores, pair_meta, boot_draws)
    return {
        "oneshot_top1": res["oneshot_top1"],
        "exact_tie_share": _exact_tie_share(pair_scores),
        "ci95": res["ci95"],
        "ci9875": res["ci9875"],
        "_boot_t1": res["_boot_t1"],
    }


def _compute_or_load_static_embs(
    texts: Sequence[str],
    stories_sha: str,
    cache_npz: Optional[Path],
) -> Dict[str, np.ndarray]:
    """Compute or load the 7 static input embedding matrices for the exact 25-member baseline."""
    if cache_npz is not None and cache_npz.exists():
        with np.load(cache_npz, allow_pickle=False) as d:
            saved_sha = str(d["stories_sha256"].item())
            assert saved_sha == stories_sha, f"Static emb cache SHA mismatch: {saved_sha} != {stories_sha}"
            out = {k[len("emb_"):]: d[k].astype(np.float64) for k in d.files if k.startswith("emb_")}
            assert len(out) == 7, f"Expected 7 static embeddings in cache, got {len(out)}"
            return out

    embed_specs = AP.resolve_model_embed_specs()
    assert len(embed_specs) == 7, f"Expected 7 static embed specs, got {len(embed_specs)}"
    out = {}
    for mname in sorted(embed_specs.keys()):
        out[mname] = AP.compute_mean_static_input_embeddings(mname, embed_specs[mname], texts)
    if cache_npz is not None:
        cache_npz.parent.mkdir(parents=True, exist_ok=True)
        pack: Dict[str, Any] = {"stories_sha256": np.array(stories_sha)}
        for mname, arr in out.items():
            pack[f"emb_{mname}"] = arr.astype(np.float32)
        np.savez(cache_npz, **pack)
    return out


def _build_split_word_baselines(
    rows: List[Dict[str, Any]],
    static_embs_all: Dict[str, np.ndarray],
    sel_settings: set[int],
    test_settings: set[int],
    n_boot: int = N_BOOT,
) -> Dict[str, Any]:
    """Build strictly split-disjoint 25-member word-only pair scores, pair metadata, role names,
    and shared setting-cluster bootstrap draws for selection_107 and test_107."""
    # Group row indices by (family, split)
    sel_idx_by_fam: Dict[str, np.ndarray] = {}
    test_idx_by_fam: Dict[str, np.ndarray] = {}
    sel_meta_by_fam: Dict[str, Dict[str, Any]] = {}
    test_meta_by_fam: Dict[str, Dict[str, Any]] = {}
    sel_word_scores_by_fam: Dict[str, Dict[str, np.ndarray]] = {}
    test_word_scores_by_fam: Dict[str, Dict[str, np.ndarray]] = {}
    test_boot_draws_by_fam: Dict[str, np.ndarray] = {}
    role_names_by_fam: Dict[str, List[str]] = {}
    word_tie_shares: Dict[str, Dict[str, float]] = {}

    embed_specs_dummy: Dict[str, Dict[str, Any]] = {k: {} for k in sorted(static_embs_all.keys())}

    for f_i, fam in enumerate(B3_FAMILIES):
        s_idx = [i for i, r in enumerate(rows) if r["role_family"] == fam and int(r["setting_idx"]) in sel_settings]
        t_idx = [i for i, r in enumerate(rows) if r["role_family"] == fam and int(r["setting_idx"]) in test_settings]
        assert len(s_idx) == len(sel_settings) * 8, f"{fam}: expected {len(sel_settings)*8} sel rows, got {len(s_idx)}"
        assert len(t_idx) == len(test_settings) * 8, f"{fam}: expected {len(test_settings)*8} test rows, got {len(t_idx)}"
        sel_idx_by_fam[fam] = np.array(s_idx, dtype=np.int32)
        test_idx_by_fam[fam] = np.array(t_idx, dtype=np.int32)

        rmap = {}
        for i in s_idx + t_idx:
            rmap[int(rows[i]["role_idx"])] = str(rows[i]["role"])
        role_names_by_fam[fam] = [rmap[ri] for ri in range(8)]

        s_sc = np.array([int(rows[i]["setting_idx"]) for i in s_idx], dtype=np.int32)
        s_rc = np.array([int(rows[i]["role_idx"]) for i in s_idx], dtype=np.int32)
        t_sc = np.array([int(rows[i]["setting_idx"]) for i in t_idx], dtype=np.int32)
        t_rc = np.array([int(rows[i]["role_idx"]) for i in t_idx], dtype=np.int32)

        s_meta = AP.build_b3_oneshot_pairs(s_sc, s_rc, n_roles=8)
        t_meta = AP.build_b3_oneshot_pairs(t_sc, t_rc, n_roles=8)
        assert s_meta["n_settings"] == len(sel_settings) and s_meta["n_complete_target_settings"] == len(sel_settings)
        assert t_meta["n_settings"] == len(test_settings) and t_meta["n_complete_target_settings"] == len(test_settings)
        sel_meta_by_fam[fam] = s_meta
        test_meta_by_fam[fam] = t_meta
        test_boot_draws_by_fam[fam] = AP.make_cluster_bootstrap_draws(
            t_meta["n_settings"], n_boot=n_boot, seed=SEED_BOOT_BASE + f_i * 100
        )

        # Strictly split-disjoint 25-member word-only Grams (ZERO cross-split vocabulary/PCA leak!)
        s_texts = [rows[i]["text"] for i in s_idx]
        t_texts = [rows[i]["text"] for i in t_idx]
        s_static = {m: arr[sel_idx_by_fam[fam]] for m, arr in static_embs_all.items()}
        t_static = {m: arr[test_idx_by_fam[fam]] for m, arr in static_embs_all.items()}

        s_grams = P133._build_25_word_grams(s_texts, embed_specs_dummy, precomputed_static=s_static)
        t_grams = P133._build_25_word_grams(t_texts, embed_specs_dummy, precomputed_static=t_static)

        sel_word_scores_by_fam[fam] = {
            k: AP.compute_b3_oneshot_pair_scores(G, s_meta) for k, G in s_grams.items()
        }
        test_word_scores_by_fam[fam] = {
            k: AP.compute_b3_oneshot_pair_scores(G, t_meta) for k, G in t_grams.items()
        }
        word_tie_shares[fam] = {
            "word_tfidf_full_test_tie_share": _exact_tie_share(test_word_scores_by_fam[fam]["word_tfidf_full"]),
            "char_3_5_tfidf_full_test_tie_share": _exact_tie_share(test_word_scores_by_fam[fam]["char_3_5_tfidf_full"]),
        }

    return {
        "sel_idx_by_fam": sel_idx_by_fam,
        "test_idx_by_fam": test_idx_by_fam,
        "sel_meta_by_fam": sel_meta_by_fam,
        "test_meta_by_fam": test_meta_by_fam,
        "sel_word_scores_by_fam": sel_word_scores_by_fam,
        "test_word_scores_by_fam": test_word_scores_by_fam,
        "test_boot_draws_by_fam": test_boot_draws_by_fam,
        "role_names_by_fam": role_names_by_fam,
        "word_tie_shares": word_tie_shares,
    }


def _score_model_at_depth(
    mkey: str,
    X_all: np.ndarray,
    pca_tuple: Optional[Tuple[np.ndarray, np.ndarray, float]],
    ctx: Dict[str, Any],
    run_full_d7: bool = True,
    seed: int = SEED_D7_BASE,
) -> Dict[str, Any]:
    """Project (if neutral-256 PCA provided), compute per-family one-shot pair scores on sel/test,
    and optionally run unmodified `eval_b3_oneshot_within_family_d7`."""
    Z_all = AP.project_neutral_pca(X_all, pca_tuple) if pca_tuple is not None else np.asarray(X_all, dtype=np.float64)

    sel_m_scores: Dict[str, np.ndarray] = {}
    test_m_scores: Dict[str, np.ndarray] = {}
    sel_standalone_by_fam: Dict[str, float] = {}
    test_standalone_by_fam: Dict[str, Dict[str, Any]] = {}

    for fam in B3_FAMILIES:
        s_meta = ctx["sel_meta_by_fam"][fam]
        t_meta = ctx["test_meta_by_fam"][fam]
        G_sel = AP.centered_gram(Z_all[ctx["sel_idx_by_fam"][fam]], center=True)
        G_test = AP.centered_gram(Z_all[ctx["test_idx_by_fam"][fam]], center=True)
        sc_sel = AP.compute_b3_oneshot_pair_scores(G_sel, s_meta)
        sc_test = AP.compute_b3_oneshot_pair_scores(G_test, t_meta)
        sel_m_scores[fam] = sc_sel
        test_m_scores[fam] = sc_test

        # Fast selection-split standalone top-1 (used strictly for 133r depth selection)
        hits_sel = (np.argmax(sc_sel, axis=1) == s_meta["pair_r"]).astype(np.float64)
        pq_s = s_meta["pair_q"]
        N_s = s_meta["n_stories"]
        sacc_sel = np.bincount(pq_s, weights=hits_sel, minlength=N_s) / np.maximum(1, np.bincount(pq_s, minlength=N_s))
        sel_standalone_by_fam[fam] = round(float(sacc_sel.mean()), 6)

        st_test = _score_standalone_oneshot(sc_test, t_meta, ctx["test_boot_draws_by_fam"][fam])
        test_standalone_by_fam[fam] = {k: v for k, v in st_test.items() if not k.startswith("_")}

    out: Dict[str, Any] = {
        "sel_standalone_oneshot_by_fam": sel_standalone_by_fam,
        "sel_standalone_mean_4fam": round(float(np.mean(list(sel_standalone_by_fam.values()))), 6),
        "test_standalone_oneshot_by_fam": test_standalone_by_fam,
    }

    if run_full_d7:
        d7 = AP.eval_b3_oneshot_within_family_d7(
            sel_pair_scores_by_fam=ctx["sel_word_scores_by_fam"],
            sel_meta_by_fam=ctx["sel_meta_by_fam"],
            test_pair_scores_by_fam=ctx["test_word_scores_by_fam"],
            test_meta_by_fam=ctx["test_meta_by_fam"],
            test_boot_draws_by_fam=ctx["test_boot_draws_by_fam"],
            role_names_by_fam=ctx["role_names_by_fam"],
            model_key=mkey,
            sel_model_pair_scores_by_fam=sel_m_scores,
            test_model_pair_scores_by_fam=test_m_scores,
            seed=seed,
        )
        assert d7["jung_vs_control_verdict"] == "NOT_SCORED_PARITY_GATE_FAILED"
        assert d7["role_level_table_32"]["descriptive_only"] is True
        assert d7["role_level_table_32"]["no_verdict_words"] is True
        assert d7["role_level_table_32"]["no_privilege_claim"] is True
        # Attach model standalone tie-share & fusion gain bootstrap vectors cleanly
        for fam in B3_FAMILIES:
            d7["by_family"][fam]["model_standalone_oneshot_top1"] = test_standalone_by_fam[fam]["oneshot_top1"]
            d7["by_family"][fam]["model_standalone_exact_tie_share"] = test_standalone_by_fam[fam]["exact_tie_share"]
            d7["by_family"][fam]["model_standalone_ci9875"] = test_standalone_by_fam[fam]["ci9875"]
        out["d7_within_family"] = {k: v for k, v in d7.items() if not k.startswith("_")}
        out["_boot_gains_by_fam"] = d7["_boot_gains_by_fam"]

    return out


def _summarize_133z_base_vs_chat(
    per_model_results: Dict[str, Dict[str, Any]],
    depth_field: str = "selected_depth_d7",
) -> Dict[str, Any]:
    """Registered Item 133z base-minus-chat contrast across the 6 open pairs (+ optional 7th Llama
    reported beside without changing the 6-pair verdict).
    Reading rule (133z): 'base holds more' if gemma4_31b + >= 4/5 others have 98.75% CI > 0;
    'chat tuning adds' if reverse; else 'mixed'."""
    out_by_fam: Dict[str, Any] = {}
    for fam in B3_FAMILIES:
        pair_rows_6: Dict[str, Any] = {}
        n_pos_other = 0
        n_neg_other = 0
        g31_pos = False
        g31_neg = False
        present_6 = 0

        for bm, cm in PAIRS_133Z_6:
            if bm not in per_model_results or cm not in per_model_results:
                continue
            present_6 += 1
            b_rec = per_model_results[bm][depth_field]
            c_rec = per_model_results[cm][depth_field]
            b_pt = float(b_rec["d7_within_family"]["by_family"][fam]["fusion_gain"])
            c_pt = float(c_rec["d7_within_family"]["by_family"][fam]["fusion_gain"])
            diff_pt = b_pt - c_pt
            diff_boot = b_rec["_boot_gains_by_fam"][fam] - c_rec["_boot_gains_by_fam"][fam]
            ci9875 = AP.ci_9875(diff_boot)
            ci95 = AP.ci_95(diff_boot)
            pair_name = cm
            pair_rows_6[pair_name] = {
                "base_model": bm,
                "chat_model": cm,
                "base_depth": b_rec.get("depth"),
                "chat_depth": c_rec.get("depth"),
                "base_fusion_gain": round(b_pt, 6),
                "chat_fusion_gain": round(c_pt, 6),
                "base_minus_chat_fusion_gain": round(diff_pt, 6),
                "ci95": ci95,
                "ci9875": ci9875,
                "ci9875_gt_0": bool(ci9875[0] > 0.0),
                "ci9875_lt_0": bool(ci9875[1] < 0.0),
            }
            if pair_name == "gemma4_31b":
                g31_pos = bool(ci9875[0] > 0.0)
                g31_neg = bool(ci9875[1] < 0.0)
            else:
                if ci9875[0] > 0.0:
                    n_pos_other += 1
                elif ci9875[1] < 0.0:
                    n_neg_other += 1

        if present_6 < 6:
            reading_6 = f"INCOMPLETE_PAIRS ({present_6}/6 present)"
        elif g31_pos and n_pos_other >= 4:
            reading_6 = "base holds more"
        elif g31_neg and n_neg_other >= 4:
            reading_6 = "chat tuning adds"
        else:
            reading_6 = "mixed"

        opt_7th = None
        bm7, cm7 = PAIR_133Z_7TH
        if bm7 in per_model_results and cm7 in per_model_results:
            b7 = per_model_results[bm7][depth_field]
            c7 = per_model_results[cm7][depth_field]
            b_pt = float(b7["d7_within_family"]["by_family"][fam]["fusion_gain"])
            c_pt = float(c7["d7_within_family"]["by_family"][fam]["fusion_gain"])
            d7_boot = b7["_boot_gains_by_fam"][fam] - c7["_boot_gains_by_fam"][fam]
            opt_7th = {
                "base_model": bm7,
                "chat_model": cm7,
                "base_depth": b7.get("depth"),
                "chat_depth": c7.get("depth"),
                "base_fusion_gain": round(b_pt, 6),
                "chat_fusion_gain": round(c_pt, 6),
                "base_minus_chat_fusion_gain": round(b_pt - c_pt, 6),
                "ci95": AP.ci_95(d7_boot),
                "ci9875": AP.ci_9875(d7_boot),
                "note": "Optional 7th pair (133z-6/8); reported beside the 6 open pairs without changing the 6-pair verdict.",
            }

        out_by_fam[fam] = {
            "n_open_pairs_present": present_6,
            "reading_6_open_pairs": reading_6,
            "open_6_pairs": pair_rows_6,
            "optional_7th_llama31_8b": opt_7th,
        }
    return out_by_fam


def _aggregate_lead_base_within_family(
    per_model_results: Dict[str, Dict[str, Any]],
    depth_field: str = "selected_depth_d7",
) -> Dict[str, Any]:
    """Aggregate within-family fusion gain across the 6 lead base models (Standing Rule)
    using `AP.aggregate_single_verdict_d3b`, plus optional 7th `llama31_8b_base` beside it."""
    agg_by_fam: Dict[str, Any] = {}
    lead_present = [m for m in LEAD_BASE_6 if m in per_model_results]
    if not lead_present:
        return {"status": "NO_LEAD_BASE_MODELS_SCORED"}

    for fam in B3_FAMILIES:
        pts_6 = {m: float(per_model_results[m][depth_field]["d7_within_family"]["by_family"][fam]["fusion_gain"]) for m in lead_present}
        boots_6 = {m: per_model_results[m][depth_field]["_boot_gains_by_fam"][fam] for m in lead_present}
        agg_6 = AP.aggregate_single_verdict_d3b(
            per_model_pts=pts_6,
            per_model_boots=boots_6,
            excluded_models=EXCLUDED_VERIFIER_MODELS,
            margin=AP.DEFAULT_MARGIN,
            is_privileged=False,
        )
        agg_by_fam[fam] = {
            "lead_base_6_aggregate": agg_6,
            "jung_vs_control_verdict": "NOT_SCORED_PARITY_GATE_FAILED",
        }
        if OPTIONAL_7TH_BASE in per_model_results:
            m7 = OPTIONAL_7TH_BASE
            pts_7 = dict(pts_6, **{m7: float(per_model_results[m7][depth_field]["d7_within_family"]["by_family"][fam]["fusion_gain"])})
            boots_7 = dict(boots_6, **{m7: per_model_results[m7][depth_field]["_boot_gains_by_fam"][fam]})
            agg_by_fam[fam]["with_optional_7th_llama_base"] = AP.aggregate_single_verdict_d3b(
                per_model_pts=pts_7,
                per_model_boots=boots_7,
                excluded_models=EXCLUDED_VERIFIER_MODELS,
                margin=AP.DEFAULT_MARGIN,
                is_privileged=False,
            )
    return agg_by_fam


def _run_self_test() -> None:
    """Pure synthetic self-test (ZERO real stories, ZERO real neural states)."""
    rng = np.random.default_rng(13379)
    n_set_sel, n_set_test, n_roles = 10, 10, 8
    rows = []
    idx = 0
    for fam in B3_FAMILIES:
        for si in range(n_set_sel + n_set_test):
            for ri in range(n_roles):
                # Role-independent synthetic tokens so word-only sits near chance while planted neural signal shines
                toks = [f"tok{int(rng.integers(0, 25))}" for _ in range(8)]
                rows.append({
                    "idx": idx,
                    "role_family": fam,
                    "setting_idx": si,
                    "role_idx": ri,
                    "role": f"{fam}_role_{ri}",
                    "text": " ".join(toks),
                })
                idx += 1
    N = len(rows)
    static_embs = {f"m{k}": rng.normal(0, 1, (N, 16)) for k in range(7)}
    ctx = _build_split_word_baselines(
        rows=rows,
        static_embs_all=static_embs,
        sel_settings=set(range(n_set_sel)),
        test_settings=set(range(n_set_sel, n_set_sel + n_set_test)),
        n_boot=200,
    )
    # Plant a strong synthetic role signal on jung_figures, pure noise on controls
    X_sec41 = rng.normal(0, 1, (120, 48))
    pca_t = _fit_neutral_pca_from_matrix(X_sec41, d_out=32)
    role_proto = rng.normal(0, 1, (n_roles, 48))
    X_mod = rng.normal(0, 1, (N, 48))
    for i, r in enumerate(rows):
        if r["role_family"] == "jung_figures":
            X_mod[i] = role_proto[r["role_idx"]] * 2.5 + rng.normal(0, 0.25, 48)
    res = _score_model_at_depth("synth_base", X_mod, pca_t, ctx, run_full_d7=True, seed=13379)
    assert res["d7_within_family"]["jung_vs_control_verdict"] == "NOT_SCORED_PARITY_GATE_FAILED"
    assert res["d7_within_family"]["by_family"]["jung_figures"]["adds_beyond_words_9875"] is True
    assert len(res["d7_within_family"]["role_level_table_32"]["rows"]) == 32
    assert res["d7_within_family"]["role_level_table_32"]["descriptive_only"] is True
    assert res["d7_within_family"]["role_level_table_32"]["no_verdict_words"] is True
    print(
        f"ITEM133_B3_NEURAL_SCORER_SELF_TEST_OK "
        f"jung_gain={res['d7_within_family']['by_family']['jung_figures']['fusion_gain']:+.4f} "
        f"verdict={res['d7_within_family']['jung_vs_control_verdict']}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Pre-Registered Item 133 B3 Role Figures Neural Scorer (CPU Only).")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument(
        "--locked-manifest",
        type=Path,
        default=SCRIPT_DIR.parent / "v4_reasoning_unlock" / "prereg_item133_b3_locked_214_split_manifest.json",
    )
    ap.add_argument(
        "--stories-jsonl",
        type=Path,
        default=Path.home() / "systemone" / "item133_probe_v1_data" / "part_b3_role_figures" / "b3_214_locked_for_extract.jsonl",
    )
    ap.add_argument(
        "--states-dir",
        type=Path,
        default=Path.home() / "systemone" / "partb1_backup_2026_12_01" / "item133_b3_states",
    )
    ap.add_argument(
        "--sec41-dir",
        type=Path,
        default=Path.home() / "systemone" / "partb_gpu_states" / "sec41_states",
    )
    ap.add_argument(
        "--static-emb-cache",
        type=Path,
        default=Path.home() / "systemone" / "item133_probe_v1_data" / "part_b3_role_figures" / "b3_214_static_embs_cache.npz",
    )
    ap.add_argument(
        "--models",
        type=str,
        default=",".join(ALL_14_MODELS),
        help="Comma-separated models to score (base models first, then Exception 6a chat twins).",
    )
    ap.add_argument("--allow-subset", action="store_true")
    ap.add_argument("--score-all-6-depths-d7", action="store_true", help="Also run full 25-member D7 fusion at every depth (not just d* and d30).")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument(
        "--out-json",
        type=Path,
        default=SCRIPT_DIR.parent / "v4_reasoning_unlock" / "prereg_item133_b3_neural_scorecard_report.json",
    )
    args = ap.parse_args()

    if args.self_test:
        _run_self_test()
        return

    t0 = time.time()
    manifest = json.loads(args.locked_manifest.read_text(encoding="utf-8"))
    split_rule = manifest["setting_selection_and_split_rule"]
    sel_list = [int(x) for x in split_rule["selection_107_setting_indices"]]
    test_list = [int(x) for x in split_rule["test_107_setting_indices"]]
    used_list = [int(x) for x in split_rule["used_214_setting_indices"]]

    # Verify all locked split hashes & locked 6,848-story JSONL hash
    assert _sha256_int_list(used_list) == split_rule["used_214_sha256"], "used_214_sha256 mismatch!"
    assert _sha256_int_list(sel_list) == split_rule["selection_107_sha256"], "selection_107_sha256 mismatch!"
    assert _sha256_int_list(test_list) == split_rule["test_107_sha256"], "test_107_sha256 mismatch!"
    assert len(sel_list) == 107 and len(test_list) == 107 and len(set(sel_list) & set(test_list)) == 0
    stories_sha = AP.sha256_file(args.stories_jsonl)
    assert stories_sha == split_rule["locked_extract_6848_jsonl_sha256"], (
        f"Locked stories JSONL SHA mismatch: {stories_sha} != {split_rule['locked_extract_6848_jsonl_sha256']}"
    )

    rows = [json.loads(ln) for ln in args.stories_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 6848, f"Expected 6,848 locked B3 stories, got {len(rows)}"
    texts = [str(r["text"]) for r in rows]

    # Verify extracted manifest if present
    ext_manifest_p = args.states_dir / "item133_b3_manifest_no_text.json"
    ext_manifest_sha = None
    if ext_manifest_p.exists():
        em = json.loads(ext_manifest_p.read_text(encoding="utf-8"))
        assert em["input_jsonl_sha256"] == stories_sha, "Extractor manifest input_jsonl_sha256 mismatch!"
        assert int(em["n_stories"]) == 6848
        ext_manifest_sha = AP.sha256_file(ext_manifest_p)

    req_models = [m.strip() for m in args.models.split(",") if m.strip()]
    for em in EXCLUDED_VERIFIER_MODELS:
        assert em not in req_models, f"Excluded verifier model {em} must NOT be scored in B3 primaries!"

    avail_models = []
    missing_models = []
    for m in req_models:
        p_b3 = args.states_dir / f"item133_b3_states_{m}.npz"
        p_s41 = args.sec41_dir / f"sec41_states_{m}.npz"
        if p_b3.exists() and p_s41.exists():
            avail_models.append(m)
        else:
            missing_models.append({"model": m, "has_b3_npz": p_b3.exists(), "has_sec41_npz": p_s41.exists()})
    if not args.allow_subset:
        assert not missing_models, f"Missing required model state files: {missing_models}"
    assert avail_models, "No models available to score!"

    print(
        f"[B3_SCORE] Verified locked 214 split (107 sel / 107 test, sha={stories_sha[:12]}) | "
        f"models={len(avail_models)} ({', '.join(avail_models)})",
        flush=True,
    )

    static_embs_all = _compute_or_load_static_embs(texts, stories_sha, args.static_emb_cache)
    ctx = _build_split_word_baselines(
        rows=rows,
        static_embs_all=static_embs_all,
        sel_settings=set(sel_list),
        test_settings=set(test_list),
        n_boot=args.n_boot,
    )
    print(f"[B3_SCORE] Built strictly split-disjoint 25-member word baselines (elapsed={time.time()-t0:.1f}s)", flush=True)

    reads_output: Dict[str, Any] = {}
    state_hashes: Dict[str, Dict[str, str]] = {}

    for mkey in avail_models:
        p_b3 = args.states_dir / f"item133_b3_states_{mkey}.npz"
        p_s41 = args.sec41_dir / f"sec41_states_{mkey}.npz"
        state_hashes[mkey] = {
            "b3_states_npz_sha256": AP.sha256_file(p_b3),
            "sec41_states_npz_sha256": AP.sha256_file(p_s41),
        }

    for rspec in READ_SPECS:
        rkey = rspec["read_key"]
        rsec = rspec["report_section"]
        print(f"\n[B3_SCORE] === READ: {rsec} ({rkey}) ===", flush=True)
        per_model_raw: Dict[str, Dict[str, Any]] = {}
        per_model_clean: Dict[str, Any] = {}

        for m_i, mkey in enumerate(avail_models):
            tm0 = time.time()
            p_b3 = args.states_dir / f"item133_b3_states_{mkey}.npz"
            p_s41 = args.sec41_dir / f"sec41_states_{mkey}.npz"
            is_base = mkey.endswith("_base")
            auth_group = (
                "lead_base_standing_rule" if mkey in LEAD_BASE_6
                else "optional_7th_base_133z6" if mkey == OPTIONAL_7TH_BASE
                else "exception_6a_chat_twin_133z_only" if mkey in EXCEPTION_6A_CHAT_6
                else "optional_7th_chat_twin_133z6"
            )

            with np.load(p_b3, allow_pickle=False) as db3, np.load(p_s41, allow_pickle=False) as ds41:
                ok_s41 = ds41["tr_ok"].astype(bool)
                depth_grid_clean: Dict[str, Any] = {}
                depth_sel_means: Dict[int, float] = {}
                pca_cache: Dict[int, Tuple[np.ndarray, np.ndarray, float]] = {}
                X_cache: Dict[int, np.ndarray] = {}

                for d in DEPTHS_6:
                    X_tr_n = ds41[f"{rspec['sec41_prefix']}_{d}"][ok_s41].astype(np.float64)
                    X_b3 = db3[f"{rspec['b3_prefix']}{d}"].astype(np.float64)
                    assert X_b3.shape[0] == 6848, f"{mkey} {rkey} d{d}: shape {X_b3.shape}"
                    pca_t = _fit_neutral_pca_from_matrix(X_tr_n, d_out=256)
                    pca_cache[d] = pca_t
                    X_cache[d] = X_b3

                    res_d = _score_model_at_depth(
                        mkey=mkey,
                        X_all=X_b3,
                        pca_tuple=pca_t,
                        ctx=ctx,
                        run_full_d7=bool(args.score_all_6_depths_d7),
                        seed=SEED_D7_BASE + m_i * 100 + d,
                    )
                    depth_sel_means[d] = res_d["sel_standalone_mean_4fam"]
                    depth_grid_clean[f"d{d}"] = {k: v for k, v in res_d.items() if not k.startswith("_")}

                # 133r: pick single best depth d* strictly on selection_107 (ties broken in ascending depth order)
                d_star = max(DEPTHS_6, key=lambda dd: (depth_sel_means[dd], -dd))

                res_dstar = _score_model_at_depth(
                    mkey=mkey,
                    X_all=X_cache[d_star],
                    pca_tuple=pca_cache[d_star],
                    ctx=ctx,
                    run_full_d7=True,
                    seed=SEED_D7_BASE + m_i * 100 + d_star,
                )
                res_dstar["depth"] = int(d_star)

                res_d30 = (
                    res_dstar
                    if d_star == 30
                    else _score_model_at_depth(
                        mkey=mkey,
                        X_all=X_cache[30],
                        pca_tuple=pca_cache[30],
                        ctx=ctx,
                        run_full_d7=True,
                        seed=SEED_D7_BASE + m_i * 100 + 30,
                    )
                )
                res_d30["depth"] = 30

                # Native full-width diagnostic at d* (secondary sensitivity check beside neutral-256)
                res_native_dstar = _score_model_at_depth(
                    mkey=mkey,
                    X_all=X_cache[d_star],
                    pca_tuple=None,
                    ctx=ctx,
                    run_full_d7=True,
                    seed=SEED_D7_BASE + m_i * 100 + d_star,
                )
                res_native_dstar["depth"] = int(d_star)

                # Also score d70 full D7 on gemma4_31b_base / gemma4_31b for exploratory 2026-12-01 prediction check
                res_d70_opt = None
                if mkey in ("gemma4_31b_base", "gemma4_31b"):
                    res_d70_opt = (
                        res_dstar
                        if d_star == 70
                        else _score_model_at_depth(
                            mkey=mkey,
                            X_all=X_cache[70],
                            pca_tuple=pca_cache[70],
                            ctx=ctx,
                            run_full_d7=True,
                            seed=SEED_D7_BASE + m_i * 100 + 70,
                        )
                    )
                    res_d70_opt["depth"] = 70

            per_model_raw[mkey] = {
                "selected_depth_d7": res_dstar,
                "d30_depth_d7": res_d30,
                "d70_opt": res_d70_opt,
            }

            is_qwen = "qwen" in mkey.lower()
            per_model_clean[mkey] = {
                "model_key": mkey,
                "checkpoint_flag": "base (pre-trained only)" if is_base else "chat-tuned (Exception 6a / 133z only)",
                "standing_rule_role": auth_group,
                "verifier_same_family_disclosure": (
                    "A Qwen model (Qwen/Qwen3.8-27B) was the verifier for Part B3." if is_qwen else None
                ),
                "stack": "pytorch_bf16_cuda_g4",
                "selected_depth_133r_on_selection_107": int(d_star),
                "selection_107_standalone_mean_by_depth": {f"d{d}": depth_sel_means[d] for d in DEPTHS_6},
                "primary_selected_depth_neutral256": {k: v for k, v in res_dstar.items() if not k.startswith("_")},
                "fixed_d30_neutral256": {k: v for k, v in res_d30.items() if not k.startswith("_")},
                "diagnostic_selected_depth_native_full_width": {
                    "depth": int(d_star),
                    "by_family": res_native_dstar["d7_within_family"]["by_family"],
                },
                "all_6_depths_neutral256_grid": depth_grid_clean,
                "limits_133af": {
                    "model_tested": mkey,
                    "checkpoint_flag": "base (pre-trained only)" if is_base else "chat-tuned",
                    "stack": "pytorch_bf16_cuda_g4",
                    "depths": list(DEPTHS_6),
                    "read_positions": [rkey],
                    "readout_scope": "linear readouts (one-shot cross-setting cosine + convex 25-member fusion)",
                    "modality": "text only",
                    "margin_top1": float(AP.DEFAULT_MARGIN),
                    "jung_vs_control_verdict": "NOT_SCORED_PARITY_GATE_FAILED",
                    "b2_status": "NOT RUN (133q ATU source shortfall)",
                    "scope_rule": "No claim is wider than these limits.",
                },
                "elapsed_sec": round(time.time() - tm0, 2),
            }

            bf = res_dstar["d7_within_family"]["by_family"]
            print(
                f"  [{rkey:10s}] {mkey:18s} d*={d_star:2d} | "
                f"jung={bf['jung_figures']['fusion_gain']:+.4f} "
                f"benne={bf['benne_sheats_group']['fusion_gain']:+.4f} "
                f"belbin={bf['belbin_team']['fusion_gain']:+.4f} "
                f"office={bf['office_workplace']['fusion_gain']:+.4f} "
                f"({time.time()-tm0:.1f}s)",
                flush=True,
            )

        # Exploratory 2026-12-01T00:12 prediction check (gemma4_31b base vs chat at d70, clearly labelled exploratory)
        expl_pred_d70 = None
        if "gemma4_31b_base" in per_model_raw and "gemma4_31b" in per_model_raw:
            gb = per_model_raw["gemma4_31b_base"]["d70_opt"]
            gc_ = per_model_raw["gemma4_31b"]["d70_opt"]
            if gb is not None and gc_ is not None:
                expl_pred_d70 = {
                    "label": "EXPLORATORY_PRE_STATED_PREDICTION_CHECK (2026-12-01T00:12-08:00; separate from frozen Item 133)",
                    "depth": 70,
                    "by_family": {},
                }
                for fam in B3_FAMILIES:
                    b_pt = float(gb["d7_within_family"]["by_family"][fam]["fusion_gain"])
                    c_pt = float(gc_["d7_within_family"]["by_family"][fam]["fusion_gain"])
                    db = gb["_boot_gains_by_fam"][fam] - gc_["_boot_gains_by_fam"][fam]
                    expl_pred_d70["by_family"][fam] = {
                        "gemma4_31b_base_gain": round(b_pt, 6),
                        "gemma4_31b_chat_gain": round(c_pt, 6),
                        "base_minus_chat": round(b_pt - c_pt, 6),
                        "ci95": AP.ci_95(db),
                        "ci9875": AP.ci_9875(db),
                    }

        reads_output[rsec] = {
            "read_key": rkey,
            "is_exploratory_companion": bool(rspec["is_exploratory_companion"]),
            "label": rspec["label"],
            "jung_vs_control_verdict": "NOT_SCORED_PARITY_GATE_FAILED",
            "lead_base_models_within_family_aggregate_selected_depth": _aggregate_lead_base_within_family(
                per_model_raw, depth_field="selected_depth_d7"
            ),
            "lead_base_models_within_family_aggregate_d30": _aggregate_lead_base_within_family(
                per_model_raw, depth_field="d30_depth_d7"
            ),
            "item_133z_base_vs_chat_exception_6a_selected_depth": _summarize_133z_base_vs_chat(
                per_model_raw, depth_field="selected_depth_d7"
            ),
            "item_133z_base_vs_chat_exception_6a_d30": _summarize_133z_base_vs_chat(
                per_model_raw, depth_field="d30_depth_d7"
            ),
            "exploratory_2026_12_01_gemma31b_d70_prediction_check": expl_pred_d70,
            "per_model_scorecards": per_model_clean,
        }

    # Check read-dependence flag between registered clause_end and exploratory companion word_mean (selected depth)
    read_dep_summary: Dict[str, Dict[str, Any]] = {}
    for mkey in avail_models:
        c_bf = reads_output["registered_clause_end"]["per_model_scorecards"][mkey]["primary_selected_depth_neutral256"]["d7_within_family"]["by_family"]
        w_bf = reads_output["exploratory_companion_word_mean"]["per_model_scorecards"][mkey]["primary_selected_depth_neutral256"]["d7_within_family"]["by_family"]
        read_dep_summary[mkey] = {}
        for fam in B3_FAMILIES:
            c_add = bool(c_bf[fam]["adds_beyond_words_9875"])
            w_add = bool(w_bf[fam]["adds_beyond_words_9875"])
            read_dep_summary[mkey][fam] = {
                "clause_end_gain": c_bf[fam]["fusion_gain"],
                "clause_end_adds_9875": c_add,
                "word_mean_exploratory_gain": w_bf[fam]["fusion_gain"],
                "word_mean_exploratory_adds_9875": w_add,
                "read_dependent": bool(c_add != w_add),
            }

    report = {
        "status": "ITEM133_B3_NEURAL_SCORING_COMPLETE",
        "item": "Pre-Registered Item 133 B3 Role Figures — Registered Neural Scorecard & Exploratory Word-Mean Companion",
        "authority_ref": "AUTHOR'S REPLY TO THE B3 PRE-SCORING REPORT (41acae3e), 2026-12-02 (Points 1-5)",
        "zero_story_text_stored": True,
        "b1_neural_scoring_held": True,
        "jung_vs_control_verdict": "NOT_SCORED_PARITY_GATE_FAILED",
        "role_table_32_policy": "descriptive_only (no verdict words, no privilege claim)",
        "scoring_mode": AP.B3_SCORING_MODE,
        "chance": 0.125,
        "bonferroni_family_size": 4,
        "ci_level_pct": 98.75,
        "n_bootstrap_draws": int(args.n_boot),
        "models_scored_lead_base": [m for m in avail_models if m in LEAD_BASE_6 or m == OPTIONAL_7TH_BASE],
        "models_scored_exception_6a_chat_twins": [m for m in avail_models if m in EXCEPTION_6A_CHAT_6 or m == OPTIONAL_7TH_CHAT],
        "models_missing_or_skipped": missing_models,
        "excluded_verifier_models": list(EXCLUDED_VERIFIER_MODELS),
        "provenance_hashes": {
            "scorer_script_sha256": AP.sha256_file(Path(__file__).resolve()),
            "archetype_probe_v1_sha256": AP.sha256_file(Path(AP.__file__).resolve()),
            "locked_manifest_sha256": AP.sha256_file(args.locked_manifest),
            "locked_stories_6848_jsonl_sha256": stories_sha,
            "extractor_manifest_no_text_sha256": ext_manifest_sha,
            "used_214_sha256": split_rule["used_214_sha256"],
            "selection_107_sha256": split_rule["selection_107_sha256"],
            "test_107_sha256": split_rule["test_107_sha256"],
            "per_model_state_hashes": state_hashes,
        },
        "word_only_baseline_test_tie_shares": ctx["word_tie_shares"],
        "read_dependence_comparison_clause_end_vs_exploratory_word_mean": read_dep_summary,
        "reads": reads_output,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[B3_SCORE] ALL DONE saved={args.out_json.name} sha={AP.sha256_file(args.out_json)[:12]} "
        f"elapsed_s={report['elapsed_sec']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
