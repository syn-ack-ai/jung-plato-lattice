#!/usr/bin/env python3
"""AUTHOR'S NOTE 2026-12-08 09:50 PT: Item Q — Swap-Tracking Twins Internal Probe & Output Read.

Forward-only, 0 training, untouched google/gemma-4-E2B-it primary (+ output-only companions
UNION6_BROAD and M2_SPEC4, 3 seeds each). Zero BBH text; zero raw prompt/reply text stored.

Tests whether below-chance shuffled-objects tracking (seen in Item O without reasoning) is a
held-but-not-said fault on fresh swap-tracking twins (k = 3, 5, 7; 300 items/k, 150/150 split):
  - Generator : gen_item_q_swap_twins.py (SHA asserted; 0 sentence/word overlap w/ 7 active BBH
                files; sealed BBH files never fetched, opened, or evaluated).
  - Objects   : fixed set of k single-token objects with leading space per k, verified zero BPE
                merge after "At the end, <Name> has the" on 100% of all 900 items before run.
  - Output    : chat template, enable_thinking=False, prefill "At the end, <Name> has the";
                bf16 forward + fp32 norm + fp32 lm_head + fp32 softcap=30.0 + fp32 log_softmax;
                accuracy over k candidates, gold rank in k, gold rank in full vocab, error types
                on error items only (starting / mid_way / other). ZERO_CONTROL == 0.0 exact.
  - Internal  : last prefill token residual stream output of every block l in 0..34 (untouched):
                  * PRIMARY: L2 multinomial logistic probe for final_obj_id (k classes);
                    train-only standardization & exact thin-SVD basis reduction (mathematically
                    identical to full d=1536 L2 logistic optimum; verified in self_test);
                    C chosen by 5-fold stratified inner CV inside probe-train over C_GRID;
                    evaluated once on probe-test.
                  * Companion (a): start_obj_id probe (layers 0..34).
                  * Companion (b): final_obj_open_pos probe (opening-list position, layers 0..34).
                  * Companion (c): shuffled-label control for primary probe across 10 independent
                    label shuffles at every layer 0..34 (child seeds from SeedSequence(20262803)).
                  * Companion (d): logit lens (model's own final norm + lm_head + softcap=30.0),
                    read on layers 19..34 only: gold-vs-starting margin on final != start items
                    and gold-vs-best-distractor margin on all items.
  - Labels (untouched, per k, probe-test n=150, band = layers 19..29 inclusive, primary probe):
      * TWIN_MISMATCH (report, no label) if untouched k=3 output accuracy > 0.80.
      * HELD_NOT_SAID if best_band >= out + 0.20 AND >= 1/k + 0.25 AND shuf10_at_best <= 1/k + 0.05.
      * NOT_HELD if best_band <= 1/k + 0.10.
      * Otherwise PARTIAL.
  - Blind 09:50 PT referee predictions:
      * P1: untouched k=3 output acc < 0.45 AND most common error type is STARTING object.
      * P2 (low confidence): k=3 reads HELD_NOT_SAID.
      * P3: k=7 reads NOT_HELD.

All top-level seeds strictly inside 20262800..20262809 (exploratory; 0 paper/ diffs).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import gen_item_q_swap_twins as gen_q  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_m_swap3_spec4_cuda as itm_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
PAD_ID = int(g1_mod.PAD_ID)
N_LAYERS = 35
BAND_LAYERS: tuple[int, ...] = tuple(range(19, 30))   # 19..29 inclusive
LENS_LAYERS: tuple[int, ...] = tuple(range(19, 35))   # 19..34 inclusive
EVAL_BATCH_SIZE = 32
N_BOOT = 10000
N_SHUFFLES = 10
N_INNER_FOLDS = 5

# Strictly inside 20262800..20262809 (AUTHOR'S NOTE 2026-12-08 09:50 PT)
SEED_GEN = 20262800
SEED_SPLIT = 20262801
SEED_CV = 20262802
SEED_SHUF_MASTER = 20262803
SEED_SHUF_CV = 20262804
SEED_LR = 20262805
SEED_BOOT_PROBE = 20262806
SEED_BOOT_ARMS = 20262807

C_GRID: tuple[float, ...] = (
    1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0,
)

EXPECTED_GEN_SHA = "fc971fd3c880cc98ed6d2f34b71addbdf73a05501be57f087994774c971b3959"
SEEDS_3: tuple[int, int, int] = (101, 102, 103)
COMPANION_ARMS: dict[str, dict[str, Any]] = {
    "UNION6_BROAD": {
        "subdir": "gemma4_e2b_it_union6_broad",
        "heads": ((24, 7), (24, 3), (15, 1), (29, 1), (27, 7), (29, 5)),
        "expected_n_params": 3932160,
    },
    "M2_SPEC4": {
        "subdir": "gemma4_e2b_it_item_m2_spec4",
        "heads": ((24, 7), (24, 3), (20, 3), (18, 7)),
        "expected_n_params": 2359296,
    },
}
ALL_COMP_LAYERS: tuple[int, ...] = (15, 18, 20, 24, 27, 29)


def default_v4_dir() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock"


def default_bbh_dir() -> Path:
    return Path.home() / "systemone/saved_livesync_ckpts/bbh_track_pinned"


def default_report_path() -> Path:
    return default_v4_dir() / "exploratory_gemma4_e2b_it_item_q_swap_probe_report.json"


def _std_and_svd_fit_transform(
    X_tr: np.ndarray, X_ev: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Train-only standardization + exact thin-SVD projection for L2-invariant logistic regression."""
    mu = X_tr.mean(axis=0, dtype=np.float64)
    xc_tr = X_tr.astype(np.float64) - mu
    sd = xc_tr.std(axis=0, ddof=0)
    sd_safe = np.where(sd > 1e-12, sd, 1.0)
    Z_tr = xc_tr / sd_safe
    Z_ev = (X_ev.astype(np.float64) - mu) / sd_safe
    # Zero out constant train columns exactly
    const_mask = sd <= 1e-12
    if np.any(const_mask):
        Z_tr[:, const_mask] = 0.0
        Z_ev[:, const_mask] = 0.0
    U, S, Vt = np.linalg.svd(Z_tr, full_matrices=False)
    keep = S > 1e-10 * max(float(S[0]), 1.0)
    B_tr = U[:, keep] * S[keep]
    B_ev = Z_ev @ Vt[keep].T
    return B_tr, B_ev


def fit_eval_l2_logistic_cv(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    c_grid: tuple[float, ...],
    cv_seed: int,
    lr_seed: int,
    n_splits: int = N_INNER_FOLDS,
) -> dict[str, Any]:
    """Train-only standardization + 5-fold stratified inner CV for C + single eval on probe-test."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=cv_seed)
    folds = list(skf.split(X_tr, y_tr))
    # Precompute exact fold SVD bases once (independent of C!)
    fold_bases = [
        (_std_and_svd_fit_transform(X_tr[fi], X_tr[vi]), y_tr[fi], y_tr[vi])
        for fi, vi in folds
    ]
    cv_scores: list[float] = []
    for c_val in c_grid:
        ok_tot = 0
        n_tot = 0
        for (B_fi, B_vi), yf, yv in fold_bases:
            clf = LogisticRegression(
                C=float(c_val), l1_ratio=0.0, solver="lbfgs",
                max_iter=1000, random_state=lr_seed,
            )
            clf.fit(B_fi, yf)
            pred = clf.predict(B_vi)
            ok_tot += int(np.sum(pred == yv))
            n_tot += int(len(yv))
        cv_scores.append(ok_tot / n_tot)

    # Tie-break: smallest C (strongest regularization)
    best_idx = 0
    best_cv = cv_scores[0]
    for i in range(1, len(c_grid)):
        if cv_scores[i] > best_cv + 1e-12:
            best_cv = cv_scores[i]
            best_idx = i
    best_c = float(c_grid[best_idx])

    B_tr_full, B_te_full = _std_and_svd_fit_transform(X_tr, X_te)
    clf_f = LogisticRegression(
        C=best_c, l1_ratio=0.0, solver="lbfgs",
        max_iter=1000, random_state=lr_seed,
    )
    clf_f.fit(B_tr_full, y_tr)
    pred_te = clf_f.predict(B_te_full)
    ok_te = (pred_te == y_te).astype(np.float64)
    return {
        "test_acc": round(float(ok_te.mean()), 6),
        "n_test_correct": int(ok_te.sum()),
        "n_test": int(len(y_te)),
        "best_C": best_c,
        "best_cv_acc": round(float(best_cv), 6),
        "cv_curve": [round(float(x), 5) for x in cv_scores],
        "ok_vec": ok_te,
    }


def build_and_verify_tokenized_items(
    gtok: Any, all_items: dict[int, list[dict[str, Any]]]
) -> tuple[dict[int, list[list[int]]], dict[int, list[int]], dict[str, Any]]:
    """Tokenize all 900 items with chat template (enable_thinking=False) + prefill & 100% BPE seam check."""
    # Verify exact single-token IDs for all 7 objects
    obj_tids_map: dict[str, int] = {}
    for ob, exp_tid in gen_q.EXPECTED_GEMMA4_OBJECT_TIDS.items():
        ids = gtok.encode(ob, add_special_tokens=False)
        assert len(ids) == 1 and int(ids[0]) == exp_tid, f"Object {ob!r} -> {ids} (expected [{exp_tid}])"
        obj_tids_map[ob] = int(ids[0])

    seq_by_k: dict[int, list[list[int]]] = {}
    cand_tids_by_k: dict[int, list[int]] = {}
    n_checked = 0
    n_merges = 0
    lengths_summary: dict[str, Any] = {}

    for k in gen_q.K_VALUES:
        k_objs = list(gen_q.OBJECTS_POOL[:k])
        k_tids = [obj_tids_map[ob] for ob in k_objs]
        cand_tids_by_k[k] = k_tids
        seqs: list[list[int]] = []
        for it in all_items[k]:
            chat_str = gtok.apply_chat_template(
                [{"role": "user", "content": it["user_prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            full_prefix = chat_str + it["assistant_prefill"]
            p_ids = gtok.encode(full_prefix, add_special_tokens=False)
            for ob, tid in zip(k_objs, k_tids):
                f_ids = gtok.encode(full_prefix + ob, add_special_tokens=False)
                if f_ids != p_ids + [tid]:
                    n_merges += 1
                    raise AssertionError(f"BPE merge across seam for k={k} idx={it['idx']} obj={ob!r}")
            seqs.append([int(x) for x in p_ids])
            n_checked += 1
        seq_by_k[k] = seqs
        ls = [len(s) for s in seqs]
        lengths_summary[str(k)] = {"min": min(ls), "max": max(ls), "mean": round(float(np.mean(ls)), 2)}

    assert n_checked == 900 and n_merges == 0
    tok_audit = {
        "n_items_checked": n_checked,
        "n_seam_merges": n_merges,
        "all_objects_single_token": True,
        "object_token_ids": obj_tids_map,
        "per_k_candidate_token_ids": {str(k): cand_tids_by_k[k] for k in gen_q.K_VALUES},
        "prompt_plus_prefill_len_tokens": lengths_summary,
    }
    return seq_by_k, cand_tids_by_k, tok_audit


def summarize_output_subset(
    items: list[dict[str, Any]],
    indices: list[int],
    raw_k_lsm: np.ndarray,
    gold_rank_k: np.ndarray,
    gold_rank_vocab: np.ndarray,
    opt_mass: np.ndarray,
    k: int,
) -> dict[str, Any]:
    ix = np.asarray(indices, dtype=np.int64)
    n = len(ix)
    k_objs = [o.strip() for o in gen_q.OBJECTS_POOL[:k]]

    pred_k = np.argmax(raw_k_lsm[ix], axis=1)
    gold_k = np.asarray([items[i]["final_obj_id"] for i in ix], dtype=np.int64)
    start_k = np.asarray([items[i]["start_obj_id"] for i in ix], dtype=np.int64)
    ok = (pred_k == gold_k)

    # Error types on error items only (starting takes precedence over mid_way if start was re-held)
    err_start = 0
    err_start_also_mid = 0
    err_mid = 0
    err_other = 0
    for loc, gi in enumerate(ix):
        if ok[loc]:
            continue
        p = int(pred_k[loc])
        st = int(items[gi]["start_obj_id"])
        mid_set = set(int(x) for x in items[gi]["midway_obj_ids"])
        if p == st:
            err_start += 1
            if p in mid_set:
                err_start_also_mid += 1
        elif p in mid_set:
            err_mid += 1
        else:
            err_other += 1
    n_err = int(n - ok.sum())
    assert err_start + err_mid + err_other == n_err

    # Margins
    m_best_dist = []
    m_vs_start_ne = []
    eq_mask = (gold_k == start_k)
    for loc in range(n):
        v = raw_k_lsm[ix[loc]]
        g = int(gold_k[loc])
        st = int(start_k[loc])
        bd = float(np.max([v[c] for c in range(k) if c != g]))
        m_best_dist.append(float(v[g] - bd))
        if g != st:
            m_vs_start_ne.append(float(v[g] - v[st]))

    rk = gold_rank_k[ix]
    rv = gold_rank_vocab[ix]
    rk_counts = {str(r): int(np.sum(rk == r)) for r in range(1, k + 1)}
    err_counts = {"starting": err_start, "mid_way": err_mid, "other": err_other}
    top_err = max(err_counts.items(), key=lambda kv: (kv[1], kv[0] == "starting"))[0] if n_err > 0 else "none"
    # Check if strictly unique maximum for starting
    start_strictly_top = (n_err > 0) and (err_start > err_mid) and (err_start > err_other)

    return {
        "n": n,
        "n_correct": int(ok.sum()),
        "acc": round(float(ok.mean()), 6),
        "chance_1_over_k": round(1.0 / k, 6),
        "acc_final_eq_start": round(float(ok[eq_mask].mean()), 6) if np.any(eq_mask) else None,
        "n_final_eq_start": int(eq_mask.sum()),
        "acc_final_ne_start": round(float(ok[~eq_mask].mean()), 6) if np.any(~eq_mask) else None,
        "n_final_ne_start": int((~eq_mask).sum()),
        "mean_valid_option_prob_mass": round(float(opt_mass[ix].mean()), 6),
        "mean_margin_gold_vs_best_distractor": round(float(np.mean(m_best_dist)), 5),
        "mean_margin_gold_vs_starting_ne": round(float(np.mean(m_vs_start_ne)), 5) if m_vs_start_ne else None,
        "gold_rank_in_k": {
            "mean": round(float(rk.mean()), 4),
            "median": float(np.median(rk)),
            "counts": rk_counts,
        },
        "gold_rank_full_vocab": {
            "mean": round(float(rv.mean()), 2),
            "median": float(np.median(rv)),
            "p90": round(float(np.percentile(rv, 90)), 1),
            "max": int(rv.max()),
            "frac_rank_1": round(float(np.mean(rv == 1)), 5),
        },
        "error_breakdown_on_errors_only": {
            "n_errors": n_err,
            "counts": err_counts,
            "frac_of_errors": {
                ek: round(ev / n_err, 5) if n_err > 0 else 0.0 for ek, ev in err_counts.items()
            },
            "starting_also_reheld_midway_count": err_start_also_mid,
            "most_common_error_type": top_err,
            "starting_strictly_most_common": bool(start_strictly_top),
        },
        "gold_dist_counts": {k_objs[c]: int(np.sum(gold_k == c)) for c in range(k)},
        "pred_dist_counts": {k_objs[c]: int(np.sum(pred_k == c)) for c in range(k)},
    }


def classify_item_q_label_for_k(
    k: int,
    out_acc_test: float,
    band_primary_acc: dict[int, float],
    shuf10_mean_by_layer: dict[int, float],
    twin_mismatch_global: bool,
) -> dict[str, Any]:
    """Exact 09:50 PT per-k label on probe-test (band = layers 19..29 inclusive)."""
    chance = 1.0 / k
    best_l = max(BAND_LAYERS, key=lambda l: (band_primary_acc[l], -l))
    best_acc = float(band_primary_acc[best_l])
    shuf10_at_best = float(shuf10_mean_by_layer[best_l])
    tied_layers = [l for l in BAND_LAYERS if abs(band_primary_acc[l] - best_acc) < 1e-12]

    c_over_out = best_acc >= out_acc_test + 0.20 - 1e-12
    c_over_ch = best_acc >= chance + 0.25 - 1e-12
    c_shuf_ok = shuf10_at_best <= chance + 0.05 + 1e-12
    c_not_held = best_acc <= chance + 0.10 + 1e-12

    if twin_mismatch_global:
        lbl = "TWIN_MISMATCH"
    elif c_over_out and c_over_ch and c_shuf_ok:
        lbl = "HELD_NOT_SAID"
    elif c_not_held:
        lbl = "NOT_HELD"
    else:
        lbl = "PARTIAL"

    return {
        "k": k,
        "chance_1_over_k": round(chance, 6),
        "untouched_output_acc_probe_test": round(float(out_acc_test), 6),
        "best_band_layer": int(best_l),
        "tied_best_band_layers": tied_layers,
        "best_band_probe_acc": round(best_acc, 6),
        "gap_probe_minus_output": round(best_acc - float(out_acc_test), 6),
        "gap_probe_minus_chance": round(best_acc - chance, 6),
        "shuf10_mean_at_best_band_layer": round(shuf10_at_best, 6),
        "thresholds": {
            "held_min_over_out": round(float(out_acc_test) + 0.20, 6),
            "held_min_over_chance": round(chance + 0.25, 6),
            "shuf10_max": round(chance + 0.05, 6),
            "not_held_max": round(chance + 0.10, 6),
        },
        "clauses": {
            "best_ge_out_plus_0p20": bool(c_over_out),
            "best_ge_chance_plus_0p25": bool(c_over_ch),
            "shuf10_le_chance_plus_0p05": bool(c_shuf_ok),
            "best_le_chance_plus_0p10": bool(c_not_held),
        },
        "registered_label": lbl,
    }


def score_referee_item_q(
    k3_out_test: dict[str, Any],
    k3_out_all: dict[str, Any],
    labels_by_k: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Blind 09:50 PT referee predictions P1-P3."""
    p1_acc_test = float(k3_out_test["acc"]) < 0.45 - 1e-12
    p1_err_test = bool(k3_out_test["error_breakdown_on_errors_only"]["starting_strictly_most_common"])
    p1_hit_test = bool(p1_acc_test and p1_err_test)

    p1_acc_all = float(k3_out_all["acc"]) < 0.45 - 1e-12
    p1_err_all = bool(k3_out_all["error_breakdown_on_errors_only"]["starting_strictly_most_common"])

    l3 = str(labels_by_k["3"]["registered_label"])
    l7 = str(labels_by_k["7"]["registered_label"])
    p2_hit = l3 == "HELD_NOT_SAID"
    p3_hit = l7 == "NOT_HELD"

    checks = {
        "P1_k3_unt_acc_lt_0p45_and_top_error_starting": {
            "match": p1_hit_test,
            "probe_test_n150": {
                "acc": k3_out_test["acc"],
                "acc_lt_0p45": p1_acc_test,
                "error_counts": k3_out_test["error_breakdown_on_errors_only"]["counts"],
                "most_common_error": k3_out_test["error_breakdown_on_errors_only"]["most_common_error_type"],
                "starting_strictly_most_common": p1_err_test,
            },
            "companion_all_n300": {
                "acc": k3_out_all["acc"],
                "acc_lt_0p45": p1_acc_all,
                "error_counts": k3_out_all["error_breakdown_on_errors_only"]["counts"],
                "starting_strictly_most_common": p1_err_all,
                "agrees_with_probe_test": (p1_acc_all and p1_err_all) == p1_hit_test,
            },
        },
        "P2_k3_HELD_NOT_SAID_low_conf": {
            "match": p2_hit,
            "confidence": "low",
            "observed": l3,
            "expected": "HELD_NOT_SAID",
        },
        "P3_k7_NOT_HELD": {
            "match": p3_hit,
            "observed": l7,
            "expected": "NOT_HELD",
        },
    }
    nm = sum(1 for v in checks.values() if v["match"])
    return {
        "status": "BLIND_BEFORE_PREREG_AND_RUN",
        "authority": "AUTHOR'S NOTE 2026-12-08 09:50 PT Item Q",
        "n_matched": nm,
        "n_total": 3,
        "overall_match": nm == 3,
        "checks": checks,
    }


def paired_boot_diff(edit_vec: np.ndarray, base_vec: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT) -> dict[str, Any]:
    e = np.asarray(edit_vec, dtype=np.float64)
    b = np.asarray(base_vec, dtype=np.float64)
    n = len(e)
    d = e - b
    obs = float(d.mean())
    idx = rng.integers(0, n, size=(n_boot, n))
    means = d[idx].mean(axis=1)
    lo, hi = float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
    return {
        "n_items": n,
        "base_mean": round(float(b.mean()), 6),
        "edit_mean": round(float(e.mean()), 6),
        "diff": round(obs, 6),
        "ci95_lo": round(lo, 6),
        "ci95_hi": round(hi, 6),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def mode_self_test() -> None:
    from transformers import AutoTokenizer

    # 1. Seed disjointness strictly inside 20262800..20262809
    seeds = (SEED_GEN, SEED_SPLIT, SEED_CV, SEED_SHUF_MASTER, SEED_SHUF_CV, SEED_LR, SEED_BOOT_PROBE, SEED_BOOT_ARMS)
    assert len(set(seeds)) == 8 and all(20262800 <= s <= 20262809 for s in seeds), seeds

    # 2. Generator SHA + BBH content-hash guard + 0 sealed files
    gen_p = SCRIPT_DIR / "gen_item_q_swap_twins.py"
    assert old_s2.sha256_file(gen_p) == EXPECTED_GEN_SHA, old_s2.sha256_file(gen_p)
    bbh_dir = default_bbh_dir()
    all_items, gmeta = gen_q.generate_all_twins(SEED_GEN, SEED_SPLIT, gen_q.N_PER_K, gen_q.N_TRAIN, bbh_dir)
    assert gmeta["bbh_content_hash_guard"]["n_sentence_collisions"] == 0
    assert gmeta["bbh_content_hash_guard"]["n_sealed_bbh_files_present"] == 0

    # 3. 100% Gemma-4 tokenizer single-token & zero-BPE-merge seam check across all 900 items
    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    _, _, tok_audit = build_and_verify_tokenized_items(gtok, all_items)
    assert tok_audit["n_items_checked"] == 900 and tok_audit["n_seam_merges"] == 0

    # 4. Mathematical exactness of thin-SVD L2 logistic regression vs full d=1536 L2 logistic regression
    trng = np.random.default_rng(42)
    X_tr = trng.normal(size=(60, 400))
    X_te = trng.normal(size=(30, 400))
    y_tr = np.repeat(np.arange(3), 20)
    mu = X_tr.mean(axis=0); sd = X_tr.std(axis=0)
    clf_raw = LogisticRegression(C=0.1, l1_ratio=0.0, solver="lbfgs", max_iter=2000, tol=1e-9, random_state=0)
    clf_raw.fit((X_tr - mu) / sd, y_tr)
    p_raw = clf_raw.predict_proba((X_te - mu) / sd)
    B_tr, B_te = _std_and_svd_fit_transform(X_tr, X_te)
    clf_svd = LogisticRegression(C=0.1, l1_ratio=0.0, solver="lbfgs", max_iter=2000, tol=1e-9, random_state=0)
    clf_svd.fit(B_tr, y_tr)
    p_svd = clf_svd.predict_proba(B_te)
    max_p_diff = float(np.max(np.abs(p_raw - p_svd)))
    assert max_p_diff < 1e-6, f"SVD L2 logistic mismatch: {max_p_diff}"

    # 5. Label boundary unit checks
    b_map = {l: 0.35 for l in BAND_LAYERS}; b_map[24] = 0.60
    s_map = {l: 0.33 for l in BAND_LAYERS}
    assert classify_item_q_label_for_k(3, 0.30, b_map, s_map, False)["registered_label"] == "HELD_NOT_SAID"
    assert classify_item_q_label_for_k(3, 0.30, b_map, s_map, True)["registered_label"] == "TWIN_MISMATCH"
    assert classify_item_q_label_for_k(3, 0.45, b_map, s_map, False)["registered_label"] == "PARTIAL"
    s_bad = dict(s_map); s_bad[24] = 0.40
    assert classify_item_q_label_for_k(3, 0.30, b_map, s_bad, False)["registered_label"] == "PARTIAL"
    b_low = {l: 0.24 for l in BAND_LAYERS}
    assert classify_item_q_label_for_k(7, 0.12, b_low, {l: 0.14 for l in BAND_LAYERS}, False)["registered_label"] == "NOT_HELD"
    b_mid = {l: 0.30 for l in BAND_LAYERS}
    assert classify_item_q_label_for_k(7, 0.12, b_mid, {l: 0.14 for l in BAND_LAYERS}, False)["registered_label"] == "PARTIAL"

    # 6. Verify all 6 companion Q-row-only checkpoints exist
    ck_root = Path.home() / "systemone/saved_livesync_ckpts"
    for arm, cfg in COMPANION_ARMS.items():
        for s in SEEDS_3:
            dp = ck_root / cfg["subdir"] / f"delta_{arm}_s{s}.pt"
            assert dp.is_file(), f"Missing companion delta: {dp}"
            itm_mod.assert_q_row_only(dp, cfg["heads"], cfg["expected_n_params"])

    # 7. Atomic JSON I/O check
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "q.json"
        old_s2.atomic_write_json(tp, {"ok": True})
        assert json.loads(tp.read_text(encoding="utf-8"))["ok"] is True

    print(
        f"SELF_TEST_OK: Item Q | gen_sha={EXPECTED_GEN_SHA[:12]} | 900/900 zero-BPE-merge single-tok | "
        f"0 BBH collisions ({gmeta['bbh_content_hash_guard']['n_bbh_unique_sentences']} sents) | "
        f"SVD L2-logreg max_prob_diff={max_p_diff:.2e} | 6/6 Q-row companion ckpts verified | seeds={seeds}."
    )


def _forward_eval_k(
    lm: Any,
    layers: Any,
    W_lm_f32: Any,
    softcap: float,
    seqs: list[list[int]],
    cand_tids: list[int],
    gold_ids: list[int],
    dev: Any,
    capture_residuals: bool,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    n = len(seqs)
    k = len(cand_tids)
    raw_k_lsm = np.zeros((n, k), dtype=np.float64)
    gold_rank_k = np.zeros(n, dtype=np.int64)
    gold_rank_vocab = np.zeros(n, dtype=np.int64)
    opt_mass = np.zeros(n, dtype=np.float64)
    resids = np.zeros((n, N_LAYERS, int(W_lm_f32.shape[1])), dtype=np.float32) if capture_residuals else None

    cur_buf: dict[int, Any] = {}
    hooks = []
    if capture_residuals:
        for li in range(N_LAYERS):
            def _make_hook(layer_idx: int):
                def _hk(_mod, _inp, out):
                    hs = out[0] if isinstance(out, tuple) else out
                    cur_buf[layer_idx] = hs[:, -1, :].detach().float().cpu().numpy()
                return _hk
            hooks.append(layers[li].register_forward_hook(_make_hook(li)))

    order = sorted(range(n), key=lambda i: len(seqs[i]))
    try:
        with torch.no_grad():
            for st in range(0, n, EVAL_BATCH_SIZE):
                b_idx = order[st : st + EVAL_BATCH_SIZE]
                mb = len(b_idx)
                sub = [seqs[i] for i in b_idx]
                ml = max(len(x) for x in sub)
                inp = torch.full((mb, ml), PAD_ID, dtype=torch.long, device=dev)
                att = torch.zeros((mb, ml), dtype=torch.long, device=dev)
                for j, seq in enumerate(sub):
                    L = len(seq)
                    inp[j, ml - L :] = torch.tensor(seq, dtype=torch.long, device=dev)
                    att[j, ml - L :] = 1
                cur_buf.clear()
                out = lm(input_ids=inp, attention_mask=att, use_cache=False)
                h_last = out.last_hidden_state[:, -1, :].float()
                logits = h_last @ W_lm_f32.t()
                if softcap > 0.0:
                    logits = float(softcap) * torch.tanh(logits / float(softcap))
                lsm = F.log_softmax(logits, dim=-1)
                # Full-vocab rank of gold token (1 = strictly highest; ties broken optimistically: 1 + count strictly greater)
                g_tids = torch.tensor([cand_tids[gold_ids[oi]] for oi in b_idx], dtype=torch.long, device=dev)
                g_vals = lsm.gather(1, g_tids.unsqueeze(1))
                v_ranks = (lsm > g_vals).sum(dim=1).cpu().numpy() + 1
                cand_t = torch.tensor(cand_tids, dtype=torch.long, device=dev)
                k_vals = lsm.index_select(1, cand_t).cpu().to(torch.float64).numpy()
                del inp, att, out, h_last, logits, lsm, g_tids, g_vals, cand_t

                for j, oi in enumerate(b_idx):
                    v = k_vals[j]
                    raw_k_lsm[oi] = v
                    g = int(gold_ids[oi])
                    gold_rank_k[oi] = int(np.sum(v > v[g])) + 1
                    gold_rank_vocab[oi] = int(v_ranks[j])
                    mm = float(np.max(v))
                    opt_mass[oi] = float(np.exp(mm + np.log(np.sum(np.exp(v - mm)))))
                    if capture_residuals and resids is not None:
                        for li in range(N_LAYERS):
                            resids[oi, li] = cur_buf[li][j]
    finally:
        for h in hooks:
            h.remove()

    return {
        "raw_k_lsm": raw_k_lsm,
        "gold_rank_k": gold_rank_k,
        "gold_rank_vocab": gold_rank_vocab,
        "opt_mass": opt_mass,
        "residuals": resids,
    }


def compute_logit_lens_19_34(
    resids: np.ndarray,
    norm_mod: Any,
    W_lm_f32: Any,
    softcap: float,
    cand_tids: list[int],
    items: list[dict[str, Any]],
    test_idx: list[int],
    dev: Any,
    ref_raw_k_lsm: np.ndarray,
) -> tuple[dict[str, Any], float]:
    """Pass layers 19..34 residuals through model's own final norm + lm_head + softcap=30.0."""
    import torch
    import torch.nn.functional as F

    n = resids.shape[0]
    k = len(cand_tids)
    norm_dtype = norm_mod.weight.dtype
    cand_t = torch.tensor(cand_tids, dtype=torch.long, device=dev)
    gold_all = np.asarray([it["final_obj_id"] for it in items], dtype=np.int64)
    start_all = np.asarray([it["start_obj_id"] for it in items], dtype=np.int64)
    te_ix = np.asarray(test_idx, dtype=np.int64)

    out_layers: dict[str, Any] = {}
    max_l34_diff = 0.0

    with torch.no_grad():
        for li in LENS_LAYERS:
            h_t = torch.from_numpy(resids[:, li, :]).to(device=dev, dtype=norm_dtype)
            hn = norm_mod(h_t).float()
            logits = hn @ W_lm_f32.t()
            if softcap > 0.0:
                logits = float(softcap) * torch.tanh(logits / float(softcap))
            lsm = F.log_softmax(logits, dim=-1)
            kv = lsm.index_select(1, cand_t).cpu().to(torch.float64).numpy()
            del h_t, hn, logits, lsm
            if li == N_LAYERS - 1:
                max_l34_diff = float(np.max(np.abs(kv - ref_raw_k_lsm)))

            def _stats(ix: np.ndarray) -> dict[str, Any]:
                sub_v = kv[ix]
                g = gold_all[ix]
                st = start_all[ix]
                ok = (np.argmax(sub_v, axis=1) == g)
                mbd = []
                mvs = []
                ms = []
                for j in range(len(ix)):
                    vv = sub_v[j]
                    gj = int(g[j]); sj = int(st[j])
                    mbd.append(float(vv[gj] - np.max([vv[c] for c in range(k) if c != gj])))
                    if gj != sj:
                        mvs.append(float(vv[gj] - vv[sj]))
                    mm = float(np.max(vv))
                    ms.append(float(np.exp(mm + np.log(np.sum(np.exp(vv - mm))))))
                return {
                    "acc": round(float(ok.mean()), 6),
                    "margin_gold_vs_best_distractor_all": round(float(np.mean(mbd)), 5),
                    "margin_gold_vs_starting_final_ne_start": round(float(np.mean(mvs)), 5) if mvs else None,
                    "n_final_ne_start": len(mvs),
                    "mean_opt_mass": round(float(np.mean(ms)), 5),
                }

            out_layers[str(li)] = {
                "probe_test_n150": _stats(te_ix),
                "all_n300": _stats(np.arange(n, dtype=np.int64)),
            }

    return out_layers, max_l34_diff


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    t0 = time.time()
    assert torch.cuda.is_available()
    rep_path = Path(args.report_path) if args.report_path else default_report_path()
    bbh_dir = default_bbh_dir()
    ck_root = Path.home() / "systemone/saved_livesync_ckpts"

    gen_p = SCRIPT_DIR / "gen_item_q_swap_twins.py"
    gen_sha = old_s2.sha256_file(gen_p)
    assert gen_sha == EXPECTED_GEN_SHA, f"Generator SHA mismatch: {gen_sha}"

    all_items, gmeta = gen_q.generate_all_twins(SEED_GEN, SEED_SPLIT, gen_q.N_PER_K, gen_q.N_TRAIN, bbh_dir)
    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    seq_by_k, cand_tids_by_k, tok_audit = build_and_verify_tokenized_items(gtok, all_items)
    print(f"[DATA] 900 twins generated (k=3,5,7 x 300; 150/150) | 0 BBH collisions | 900/900 zero BPE merge.", flush=True)

    # Verify all 6 companion deltas are Q-row-only before touching GPU
    comp_delta_shas: dict[str, str] = {}
    for arm, cfg in COMPANION_ARMS.items():
        for s in SEEDS_3:
            dp = ck_root / cfg["subdir"] / f"delta_{arm}_s{s}.pt"
            itm_mod.assert_q_row_only(dp, cfg["heads"], cfg["expected_n_params"])
            comp_delta_shas[f"{arm}_s{s}"] = old_s2.sha256_file(dp)

    # Load SINGLE GPU model (forward-only, 0 training)
    print(f"[MODEL] Loading google/gemma-4-E2B-it@{REV_E2B_IT[:12]} (forward-only, 0 training)...", flush=True)
    model, lm, layers, norm_mod, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    assert len(layers) == N_LAYERS
    dev = lm_head.weight.device
    W_lm_f32 = lm_head.weight.detach().float()
    sc_val = float(softcap)
    assert abs(sc_val - 30.0) < 1e-6
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, ALL_COMP_LAYERS)

    # 1. UNTOUCHED forward pass capturing all 35 residual layers + ZERO_CONTROL exact parity!
    unt_res: dict[int, dict[str, Any]] = {}
    resids_by_k: dict[int, np.ndarray] = {}
    lens_by_k: dict[str, Any] = {}
    l34_max_diffs: dict[str, float] = {}
    zero_max_diff = 0.0

    for k in gen_q.K_VALUES:
        gids = [it["final_obj_id"] for it in all_items[k]]
        tk = time.time()
        ur = _forward_eval_k(lm, layers, W_lm_f32, sc_val, seq_by_k[k], cand_tids_by_k[k], gids, dev, capture_residuals=True)
        zr = _forward_eval_k(lm, layers, W_lm_f32, sc_val, seq_by_k[k], cand_tids_by_k[k], gids, dev, capture_residuals=False)
        zd = float(np.max(np.abs(ur["raw_k_lsm"] - zr["raw_k_lsm"])))
        zero_max_diff = max(zero_max_diff, zd)
        assert zd == 0.0, f"ZERO_CONTROL parity failed for k={k}: {zd}"
        resids_by_k[k] = ur.pop("residuals")
        unt_res[k] = ur

        te_idx = gmeta["per_k"][str(k)]["test_indices"]
        ll_k, d34 = compute_logit_lens_19_34(
            resids_by_k[k], norm_mod, W_lm_f32, sc_val, cand_tids_by_k[k],
            all_items[k], te_idx, dev, ur["raw_k_lsm"],
        )
        assert d34 < 1e-4, f"Layer-34 logit lens mismatch for k={k}: {d34}"
        lens_by_k[str(k)] = ll_k
        l34_max_diffs[str(k)] = float(f"{d34:.3e}")

        st_te = summarize_output_subset(all_items[k], te_idx, ur["raw_k_lsm"], ur["gold_rank_k"], ur["gold_rank_vocab"], ur["opt_mass"], k)
        st_all = summarize_output_subset(all_items[k], list(range(len(all_items[k]))), ur["raw_k_lsm"], ur["gold_rank_k"], ur["gold_rank_vocab"], ur["opt_mass"], k)
        print(
            f"  [UNT k={k}] test_acc={st_te['acc']:.4f} (all={st_all['acc']:.4f}, chance={1/k:.4f}) "
            f"eq_st={st_te['acc_final_eq_start']:.3f} ne_st={st_te['acc_final_ne_start']:.3f} "
            f"errs_te={st_te['error_breakdown_on_errors_only']['counts']} mass={st_te['mean_valid_option_prob_mass']:.4f} "
            f"rk_k={st_te['gold_rank_in_k']['mean']:.2f} rk_v_med={st_te['gold_rank_full_vocab']['median']:.1f} "
            f"L34_diff={d34:.1e} ({time.time()-tk:.1f}s)",
            flush=True,
        )
    print(f"  [ZERO_CONTROL PASS] max_abs_logprob_diff = {zero_max_diff:.1f}", flush=True)

    # 2. Companion arms (output read ONLY; 2 arms x 3 seeds = 6 forward passes)
    comp_raw: dict[str, dict[int, dict[int, dict[str, Any]]]] = {a: {k: {} for k in gen_q.K_VALUES} for a in COMPANION_ARMS}
    for arm, cfg in COMPANION_ARMS.items():
        for s in SEEDS_3:
            dp = ck_root / cfg["subdir"] / f"delta_{arm}_s{s}.pt"
            old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dp)
            iv = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(cfg["heads"]))
            assert iv["untargeted_q_o_and_donor_k_exact_match"] is True
            msg = []
            for k in gen_q.K_VALUES:
                gids = [it["final_obj_id"] for it in all_items[k]]
                er = _forward_eval_k(lm, layers, W_lm_f32, sc_val, seq_by_k[k], cand_tids_by_k[k], gids, dev, capture_residuals=False)
                er.pop("residuals", None)
                comp_raw[arm][k][s] = er
                acc_all = float(np.mean(np.argmax(er["raw_k_lsm"], axis=1) == np.asarray(gids)))
                msg.append(f"k{k}={acc_all:.3f}")
            old_s2.restore_q_weights_any_hd(lm, orig_snap)
            print(f"  [COMP {arm}_s{s}] " + " ".join(msg), flush=True)

    # Full GPU unload BEFORE running CPU probes!
    del orig_snap, W_lm_f32, norm_mod, lm_head, layers, lm, model
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
    resid_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB"
    print(f"[GPU UNLOADED] residual_vram={resid_mb:.2f} MB. Running CPU L2 logistic probes (0..34 x 10 shuffles)...", flush=True)

    # 3. CPU internal read: exact L2 logistic probes across all 35 layers (0..34)
    ss_shuf = np.random.SeedSequence(SEED_SHUF_MASTER)
    shuf_child_seeds = [int(x) for x in ss_shuf.generate_state(N_SHUFFLES)]

    unt_output_report: dict[str, Any] = {}
    probes_report: dict[str, Any] = {}
    labels_by_k: dict[str, dict[str, Any]] = {}
    shuffle_perm_meta: dict[str, Any] = {
        "master_seed": SEED_SHUF_MASTER,
        "cv_seed": SEED_SHUF_CV,
        "n_shuffles": N_SHUFFLES,
        "child_seeds_from_SeedSequence": shuf_child_seeds,
        "perm_sha256_by_k": {},
    }

    # Pre-check global k=3 TWIN_MISMATCH rule
    k3_te_ix = gmeta["per_k"]["3"]["test_indices"]
    k3_out_te_tmp = summarize_output_subset(
        all_items[3], k3_te_ix, unt_res[3]["raw_k_lsm"], unt_res[3]["gold_rank_k"], unt_res[3]["gold_rank_vocab"], unt_res[3]["opt_mass"], 3
    )
    k3_out_all_tmp = summarize_output_subset(
        all_items[3], list(range(gen_q.N_PER_K)), unt_res[3]["raw_k_lsm"], unt_res[3]["gold_rank_k"], unt_res[3]["gold_rank_vocab"], unt_res[3]["opt_mass"], 3
    )
    twin_mismatch = float(k3_out_te_tmp["acc"]) > 0.80 + 1e-12

    brng_p = np.random.default_rng(SEED_BOOT_PROBE)
    for k in gen_q.K_VALUES:
        tp0 = time.time()
        items = all_items[k]
        tr_ix = gmeta["per_k"][str(k)]["train_indices"]
        te_ix = gmeta["per_k"][str(k)]["test_indices"]
        all_ix = list(range(len(items)))
        ur = unt_res[k]

        out_te = summarize_output_subset(items, te_ix, ur["raw_k_lsm"], ur["gold_rank_k"], ur["gold_rank_vocab"], ur["opt_mass"], k)
        out_tr = summarize_output_subset(items, tr_ix, ur["raw_k_lsm"], ur["gold_rank_k"], ur["gold_rank_vocab"], ur["opt_mass"], k)
        out_all = summarize_output_subset(items, all_ix, ur["raw_k_lsm"], ur["gold_rank_k"], ur["gold_rank_vocab"], ur["opt_mass"], k)
        unt_output_report[str(k)] = {"probe_test_n150": out_te, "probe_train_n150": out_tr, "all_n300": out_all}

        y_final_tr = np.asarray([items[i]["final_obj_id"] for i in tr_ix], dtype=np.int64)
        y_final_te = np.asarray([items[i]["final_obj_id"] for i in te_ix], dtype=np.int64)
        y_start_tr = np.asarray([items[i]["start_obj_id"] for i in tr_ix], dtype=np.int64)
        y_start_te = np.asarray([items[i]["start_obj_id"] for i in te_ix], dtype=np.int64)
        y_opos_tr = np.asarray([items[i]["final_obj_open_pos"] for i in tr_ix], dtype=np.int64)
        y_opos_te = np.asarray([items[i]["final_obj_open_pos"] for i in te_ix], dtype=np.int64)
        out_ok_te = (np.argmax(ur["raw_k_lsm"][te_ix], axis=1) == y_final_te).astype(np.float64)

        # Generate 10 deterministic label permutations for y_final_tr (same 10 perms across layers for this k)
        shuf_ys: list[np.ndarray] = []
        shuf_shas: list[str] = []
        for si, cseed in enumerate(shuf_child_seeds):
            srng = np.random.default_rng(np.random.SeedSequence([cseed, k]))
            yp = srng.permutation(y_final_tr)
            shuf_ys.append(yp)
            shuf_shas.append(hashlib.sha256(yp.tobytes()).hexdigest()[:16])
        shuffle_perm_meta["perm_sha256_by_k"][str(k)] = shuf_shas

        R = resids_by_k[k]
        prim_layers: dict[str, Any] = {}
        start_layers: dict[str, Any] = {}
        opos_layers: dict[str, Any] = {}
        shuf_layers: dict[str, Any] = {}
        band_acc_map: dict[int, float] = {}
        shuf10_mean_map: dict[int, float] = {}
        prim_ok_vecs: dict[int, np.ndarray] = {}

        for li in range(N_LAYERS):
            Xtr = R[tr_ix, li, :]
            Xte = R[te_ix, li, :]
            rp = fit_eval_l2_logistic_cv(Xtr, y_final_tr, Xte, y_final_te, C_GRID, SEED_CV, SEED_LR)
            prim_ok_vecs[li] = rp.pop("ok_vec")
            rp["diff_minus_output_test"] = round(rp["test_acc"] - out_te["acc"], 6)
            prim_layers[str(li)] = rp

            rs = fit_eval_l2_logistic_cv(Xtr, y_start_tr, Xte, y_start_te, C_GRID, SEED_CV, SEED_LR)
            rs.pop("ok_vec")
            start_layers[str(li)] = rs

            ro = fit_eval_l2_logistic_cv(Xtr, y_opos_tr, Xte, y_opos_te, C_GRID, SEED_CV, SEED_LR)
            ro.pop("ok_vec")
            opos_layers[str(li)] = ro

            # Run ALL 10 label shuffles at every layer 0..34 (fast via exact thin-SVD!)
            s_accs = []
            for si in range(N_SHUFFLES):
                rsh = fit_eval_l2_logistic_cv(Xtr, shuf_ys[si], Xte, y_final_te, C_GRID, SEED_SHUF_CV, SEED_LR)
                s_accs.append(float(rsh["test_acc"]))
            sm = float(np.mean(s_accs))
            ss_ = float(np.std(s_accs, ddof=1))
            shuf_layers[str(li)] = {
                "mean_10": round(sm, 6),
                "std_10": round(ss_, 6),
                "min_10": round(float(np.min(s_accs)), 6),
                "max_10": round(float(np.max(s_accs)), 6),
                "per_shuffle_10": [round(x, 5) for x in s_accs],
            }
            if li in BAND_LAYERS:
                band_acc_map[li] = float(rp["test_acc"])
                shuf10_mean_map[li] = sm

        lbl_k = classify_item_q_label_for_k(k, out_te["acc"], band_acc_map, shuf10_mean_map, twin_mismatch)
        best_l = int(lbl_k["best_band_layer"])
        best_all_l = max(range(N_LAYERS), key=lambda l: (prim_layers[str(l)]["test_acc"], -l))
        lbl_k["paired_boot_best_band_probe_minus_output"] = paired_boot_diff(prim_ok_vecs[best_l], out_ok_te, brng_p)
        labels_by_k[str(k)] = lbl_k

        best_start_l = max(BAND_LAYERS, key=lambda l: (start_layers[str(l)]["test_acc"], -l))
        best_opos_l = max(BAND_LAYERS, key=lambda l: (opos_layers[str(l)]["test_acc"], -l))
        probes_report[str(k)] = {
            "summary": {
                "unt_output_acc_test": out_te["acc"],
                "best_band_primary_layer": best_l,
                "best_band_primary_acc": lbl_k["best_band_probe_acc"],
                "best_band_shuf10_mean": lbl_k["shuf10_mean_at_best_band_layer"],
                "best_any_layer_primary": int(best_all_l),
                "best_any_layer_primary_acc": prim_layers[str(best_all_l)]["test_acc"],
                "best_band_start_id_layer": int(best_start_l),
                "best_band_start_id_acc": start_layers[str(best_start_l)]["test_acc"],
                "best_band_open_pos_layer": int(best_opos_l),
                "best_band_open_pos_acc": opos_layers[str(best_opos_l)]["test_acc"],
            },
            "primary_final_obj_id": prim_layers,
            "companion_a_start_obj_id": start_layers,
            "companion_b_final_obj_open_pos": opos_layers,
            "companion_c_shuffled_label_10x": shuf_layers,
        }
        print(
            f"  [PROBE k={k}] out_te={out_te['acc']:.4f} | best_band=L{best_l} prim={lbl_k['best_band_probe_acc']:.4f} "
            f"(shuf10={lbl_k['shuf10_mean_at_best_band_layer']:.4f}, best_any=L{best_all_l}:{prim_layers[str(best_all_l)]['test_acc']:.4f}) | "
            f"start_id=L{best_start_l}:{start_layers[str(best_start_l)]['test_acc']:.4f} | "
            f"open_pos=L{best_opos_l}:{opos_layers[str(best_opos_l)]['test_acc']:.4f} | "
            f"LABEL={lbl_k['registered_label']} ({time.time()-tp0:.1f}s)",
            flush=True,
        )

    # 4. Companion arms 3-seed summary (output read only, probe-test n=150 & all n=300)
    brng_a = np.random.default_rng(SEED_BOOT_ARMS)
    comp_report: dict[str, Any] = {}
    for arm in COMPANION_ARMS:
        comp_report[arm] = {}
        for k in gen_q.K_VALUES:
            items = all_items[k]
            te_ix = gmeta["per_k"][str(k)]["test_indices"]
            all_ix = list(range(len(items)))
            g_all = np.asarray([it["final_obj_id"] for it in items], dtype=np.int64)
            u_ok_all = (np.argmax(unt_res[k]["raw_k_lsm"], axis=1) == g_all).astype(np.float64)
            u_ok_te = u_ok_all[te_ix]
            per_seed_all = {}
            per_seed_te = {}
            ok_all_list = []
            ok_te_list = []
            for s in SEEDS_3:
                er = comp_raw[arm][k][s]
                sa = summarize_output_subset(items, all_ix, er["raw_k_lsm"], er["gold_rank_k"], er["gold_rank_vocab"], er["opt_mass"], k)
                st = summarize_output_subset(items, te_ix, er["raw_k_lsm"], er["gold_rank_k"], er["gold_rank_vocab"], er["opt_mass"], k)
                e_ok_all = (np.argmax(er["raw_k_lsm"], axis=1) == g_all).astype(np.float64)
                fx = int(np.sum((u_ok_all == 0) & (e_ok_all == 1)))
                bk = int(np.sum((u_ok_all == 1) & (e_ok_all == 0)))
                sa["mcnemar_vs_unt_all300"] = {
                    "fixed": fx, "broken": bk,
                    "exact_p": round(float(binomtest(fx, fx + bk, 0.5).pvalue), 6) if (fx + bk) > 0 else 1.0,
                }
                per_seed_all[f"s{s}"] = sa
                per_seed_te[f"s{s}"] = st
                ok_all_list.append(e_ok_all)
                ok_te_list.append(e_ok_all[te_ix])
            comp_report[arm][str(k)] = {
                "all_n300_3seed_paired_boot": paired_boot_diff(np.mean(ok_all_list, axis=0), u_ok_all, brng_a),
                "probe_test_n150_3seed_paired_boot": paired_boot_diff(np.mean(ok_te_list, axis=0), u_ok_te, brng_a),
                "fixed_sum_3seeds_all300": sum(per_seed_all[f"s{s}"]["mcnemar_vs_unt_all300"]["fixed"] for s in SEEDS_3),
                "broken_sum_3seeds_all300": sum(per_seed_all[f"s{s}"]["mcnemar_vs_unt_all300"]["broken"] for s in SEEDS_3),
                "per_seed_all_n300": per_seed_all,
                "per_seed_probe_test_n150": per_seed_te,
            }

    ref_sc = score_referee_item_q(
        unt_output_report["3"]["probe_test_n150"],
        unt_output_report["3"]["all_n300"],
        labels_by_k,
    )

    report = {
        "status": "OK",
        "experiment": "item_q_swap_tracking_twins_probe",
        "authority_ref": "AUTHOR'S NOTE 2026-12-08 09:50 PT Item Q",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "disclaimer": "Exploratory forward-only probe on synthetic non-BBH swap-tracking twins (0 training; 0 paper/ diffs; zero raw text stored).",
        "zero_text_stored": True,
        "code_executed": False,
        "q_row_only_companions_asserted": True,
        "twin_mismatch_k3_gt_0p80": {
            "probe_test_n150_acc": k3_out_te_tmp["acc"],
            "all_n300_acc": k3_out_all_tmp["acc"],
            "triggered": twin_mismatch,
        },
        "seeds": {
            "seed_gen": SEED_GEN,
            "seed_split": SEED_SPLIT,
            "seed_cv": SEED_CV,
            "seed_shuf_master": SEED_SHUF_MASTER,
            "seed_shuf_cv": SEED_SHUF_CV,
            "seed_lr": SEED_LR,
            "seed_boot_probe": SEED_BOOT_PROBE,
            "seed_boot_arms": SEED_BOOT_ARMS,
        },
        "probe_config": {
            "estimator": "L2 multinomial LogisticRegression (sklearn l1_ratio=0.0, solver=lbfgs, max_iter=1000)",
            "standardization": "train-only (inside each CV fold & on full probe-train before single probe-test eval)",
            "exact_svd_basis": "thin SVD of standardized train matrix (mathematically exact for L2 penalty; max_prob_diff < 1e-6 verified in self_test)",
            "inner_cv": f"{N_INNER_FOLDS}-fold StratifiedKFold (tie-break: smallest C)",
            "c_grid": list(C_GRID),
            "residual_position": "last prefill token after 'At the end, <Name> has the', post-block output of layers[l] for l in 0..34",
            "band_layers_inclusive": [BAND_LAYERS[0], BAND_LAYERS[-1]],
            "logit_lens_layers_inclusive": [LENS_LAYERS[0], LENS_LAYERS[-1]],
            "n_shuffles": N_SHUFFLES,
        },
        "shuffle_control_metadata": shuffle_perm_meta,
        "generator_metadata": gmeta,
        "tokenizer_seam_audit": tok_audit,
        "parity_checks": {
            "ZERO_CONTROL_max_abs_logprob_diff": zero_max_diff,
            "logit_lens_L34_max_abs_diff_vs_output": l34_max_diffs,
        },
        "companion_delta_sha256": comp_delta_shas,
        "labels_by_k": labels_by_k,
        "referee_scorecard_0950pt": ref_sc,
        "untouched_output_by_k": unt_output_report,
        "untouched_probes_layers_0_34": probes_report,
        "untouched_logit_lens_layers_19_34": lens_by_k,
        "companion_arms_output_only": comp_report,
        "env": {"python": platform.python_version(), "host": platform.node()},
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": round(time.time() - t0, 2),
        "generator_sha256": gen_sha,
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }
    old_s2.atomic_write_json(rep_path, report)
    rep_sha = old_s2.sha256_file(rep_path)
    print(
        f"\n[DONE ITEM Q] {rep_path.name} ({rep_path.stat().st_size} B, SHA={rep_sha}) in {report['elapsed_sec']:.1f}s | "
        f"labels={{k3:{labels_by_k['3']['registered_label']}, k5:{labels_by_k['5']['registered_label']}, k7:{labels_by_k['7']['registered_label']}}} | "
        f"ref={ref_sc['n_matched']}/{ref_sc['n_total']} | post_vram={resid_mb:.2f} MB",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--report-path", default=None)
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
