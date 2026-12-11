#!/usr/bin/env python3
"""Renormalized X_struct Pool Controls (1 seed s101 each, strictly one arm per GPU job).

Shared immutable runner applying exact Test C pool-share renormalization in BOTH A and G:
  A_renorm = (2048 / 3168) * A_flu + (1120 / 3168) * A_xs_kept   [64.6465% flu, 35.3535% X_struct]
  G_renorm = (2048 / 3168) * G_flu + (1120 / 3168) * G_xs_kept   [exact PSD convex combination!]

Two pre-registered s101 arms (--arm):
  1. noov_renorm_s101 (19:20 PT item D):
       CHAT_OWN (L29H1, L27H7, L29H5; 1,966,080 params), BROAD_9600 (rng_seed = SEED_TRAIN_BASE_BROAD + 101),
       mu = 2000, steps = 500, early_step = 100, lambda_kl = 0.0.
       Drops 10 c67f00ed-trained X_struct cells -> keeps 4 untrained cells (320 items:
       var_shadowing:A/B, pronoun_reference:A/B) at 1120/320 = 3.5x per-item weight vs Test C.
       Separates cell-specific shielding vs lower total structural weight (-61.8% in NOOV_s101).
       Labels (ac:A primary step-500): < 0.50 CELL_SPECIFIC_SHIELDING; [0.50, 0.58) MIXED; >= 0.58 TOTAL_GUARD_WEIGHT.
  2. top3_noscope_pool_s101 (21:02 PT item B):
       S_HEAD_TOP3 (L24H7, L24H3, L15H1; 1,966,080 params), c67f00ed (rng_seed = SEED_TRAIN_BASE_NC + 101),
       mu = 2000, steps = 500, early_step = 100, lambda_kl = 0.0.
       Drops ONLY the 2 scope cells (scope_V1:prose, scope_V1:py_cmt; 160 items) -> keeps 12 X_struct
       cells (960 items) at 1120/960 = 7/6 = 1.166667x per-item weight vs Test C.
       Tests whether the 2 protected scope cells are what cap TOP3's scope_V1:py_nocmt repair.

Exploratory open-book scores only (0 paper/ diffs; zero raw prompt/reply text stored).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_alias_line_swap_cuda as sw_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step0_loop_cuda as s0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_protected_broad_cuda as pb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_shead_arm_cuda as sha_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_shead_followups_cuda as fu_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_step0b_and_m2b_qnear_cuda as s0b_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_step4_m4_testa_cuda as s4_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testb_replay_fisher_cuda as tb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testc_kfac_cuda as tc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_wt2_pos_split_and_boot_cuda as qc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
PAD_ID = g1_mod.PAD_ID
BOS_ID = g1_mod.BOS_ID
EVAL_SCHEMA_VERSION = "gemma4_e2b_it_pool_renorm_s101_v1"

FROZEN_MU = 2000.0
FROZEN_STEPS = 500
EARLY_STEP = 100
MC_SAMPLES = 2
N_FLU_REF = 2048
N_XS_REF = 1120
N_TOT_REF = N_FLU_REF + N_XS_REF  # 3168
W_FLU = float(N_FLU_REF) / float(N_TOT_REF)  # 0.6464646464646465
W_XS = float(N_XS_REF) / float(N_TOT_REF)    # 0.35353535353535354

SCOPE_2_CELLS: tuple[str, str] = ("scope_V1:prose", "scope_V1:py_cmt")
ASSIGN_2_CELLS: tuple[str, str] = ("s3a:python_assign_not_recent", "s3a:python_assign_recent")
COMPUTE_4_CELLS: tuple[str, ...] = ("c2:compute_inc:A", "c2:compute_inc:A2", "c2:compute_inc:A3", "c2:compute_inc:B")
VARSHADOW_2_CELLS: tuple[str, str] = ("c2:var_shadowing:A", "c2:var_shadowing:B")
PROSE_2_CELLS: tuple[str, str] = ("s3a:prose_ledger_not_recent", "s3a:prose_ledger_recent")
TABLE_2_CELLS: tuple[str, str] = ("s3a:table_rows_not_recent", "s3a:table_rows_recent")
HELDOUT_4: tuple[str, ...] = fu_mod.HELDOUT_4

# Disjoint seeds strictly above fu_mod (20262658)
SEED_NOOV_XS_MC = 20262659
SEED_NOOV_BOOT = 20262660
SEED_NOSCOPE_XS_MC = 20262661
SEED_NOSCOPE_BOOT = 20262662
# Disjoint seeds strictly above CHAT50_FP32 (20262665..20262691)
SEED_NOASSIGN_XS_MC = 20262692
SEED_NOASSIGN_BOOT = 20262693
# Disjoint seeds strictly above UNION6_BROAD (20262700) & G3 (20262701; esc 20263601..04)
SEED_NOCOMPUTE_XS_MC = 20262710
SEED_NOCOMPUTE_BOOT = 20262711
# Disjoint Item N seeds in 20262752..20262759 (07:49 PT; disjoint from Item J 20262750..51; K/L shifted >= 20262760)
SEED_NOVARSHADOW_XS_MC = 20262752
SEED_NOVARSHADOW_BOOT = 20262753
SEED_NOPROSE_XS_MC = 20262754
SEED_NOPROSE_BOOT = 20262755

EXPECTED_STEP2_SHA = fu_mod.EXPECTED_STEP2_SHA
EXPECTED_TESTC_SHA = fu_mod.EXPECTED_TESTC_SHA
EXPECTED_PB_SHA = fu_mod.EXPECTED_PB_SHA
EXPECTED_SHEAD_ARM_SHA = fu_mod.EXPECTED_SHEAD_ARM_SHA
EXPECTED_NOPEN_TOP3_SHA = "775f81c418c1338875c9c17337a1d9e997ff8086414551cd480ecaf58e052501"
EXPECTED_BUNDLE_SHA = fu_mod.EXPECTED_BUNDLE_SHA
EXPECTED_SHEAD_KFAC_SHA = fu_mod.EXPECTED_SHEAD_KFAC_SHA
EXPECTED_XSTRUCT_FULL_SHA = fu_mod.EXPECTED_XSTRUCT_FULL_SHA
EXPECTED_WT2_FISH_SHA = fu_mod.EXPECTED_WT2_FISH_SHA
EXPECTED_CHAT_FISH_SHA = fu_mod.EXPECTED_CHAT_FISH_SHA


def default_v4_dir() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock"


def slice_single_token_cache(cache: dict[str, Any], idxs: list[int]) -> dict[str, Any]:
    """Slice a single-token prefix cache produced on the full 1120-item pool, preserving exact bf16 L0..start_layer-1 padding buckets."""
    return {
        "n": len(idxs),
        "start_layer": int(cache["start_layer"]),
        "h_in": cache["h_in"][idxs].contiguous(),
        "ple": cache["ple"][idxs].contiguous(),
        "t_pos": cache["t_pos"][idxs].contiguous(),
        "ks": [cache["ks"][i] for i in idxs],
        "vs": [cache["vs"][i] for i in idxs],
        "kf": [cache["kf"][i] for i in idxs],
        "vf": [cache["vf"][i] for i in idxs],
    }


def combine_renorm_kfac(
    A_flu: dict[int, Any],
    G_flu: dict[tuple[int, int], Any],
    A_xs: dict[int, Any],
    G_xs: dict[tuple[int, int], Any],
    layers: tuple[int, ...],
    heads: tuple[tuple[int, int], ...],
) -> tuple[dict[int, Any], dict[tuple[int, int], Any]]:
    """Exact float64 convex combination preserving (2048/3168) fluency + (1120/3168) X_struct in BOTH A and G."""
    import torch

    A_out: dict[int, Any] = {}
    G_out: dict[tuple[int, int], Any] = {}
    for li in layers:
        m = W_FLU * A_flu[li].detach().to(torch.float64) + W_XS * A_xs[li].detach().to(torch.float64)
        A_out[li] = (0.5 * (m + m.t())).float().cpu().clone()
    for lh in heads:
        m = W_FLU * G_flu[lh].detach().to(torch.float64) + W_XS * G_xs[lh].detach().to(torch.float64)
        G_out[lh] = (0.5 * (m + m.t())).float().cpu().clone()
    return A_out, G_out


def classify_noov_renorm(ac_a_acc: float) -> str:
    """19:20 PT item D label on primary step-500 alias_chain:A."""
    if ac_a_acc < 0.50:
        return "CELL_SPECIFIC_SHIELDING"
    if ac_a_acc < 0.58:
        return "MIXED"
    return "TOTAL_GUARD_WEIGHT"


def score_referee_noov_renorm(ac_a_acc: float, dropped_rises_n: int, dropped_eligible_n: int) -> dict[str, Any]:
    lbl = classify_noov_renorm(ac_a_acc)
    ok_ac = ac_a_acc < 0.50
    return {
        "registered_label": lbl,
        "thresholds": {"cell_specific_lt": 0.50, "mixed_lo": 0.50, "mixed_hi_excl": 0.58, "total_guard_ge": 0.58},
        "referee_prediction": {
            "status": "BLIND_BEFORE_PREREG_AND_RUN",
            "authority": "AUTHOR'S NOTE 2026-12-07 19:20 PT item D (locked at f433487)",
            "acA_lt_0p50_match": bool(ok_ac),
            "observed_acA": round(ac_a_acc, 5),
            "dropped_cells_rising_toward_broad": f"{dropped_rises_n}/{dropped_eligible_n}",
        },
    }


def score_referee_top3_noscope(
    sv1_acc: float,
    ac_a_acc: float,
    ac_b_acc: float,
    tbl2_acc: float,
    unt_ac_a: float,
    unt_ac_b: float,
    top3_s101_tbl2: float,
) -> dict[str, Any]:
    da = round(unt_ac_a - ac_a_acc, 6)
    db = round(unt_ac_b - ac_b_acc, 6)
    dt = round(abs(tbl2_acc - top3_s101_tbl2), 6)
    ok_sv1 = sv1_acc >= 0.80
    ok_ac = (da < 0.10) and (db < 0.10)
    ok_t2 = dt <= 0.05
    return {
        "registered_label": "SCOPE_CELL_CAP_CONFIRMED" if (ok_sv1 and ok_ac) else ("SCOPE_CELL_CAP_WITH_COST" if ok_sv1 else "SCOPE_CELL_NOT_SOLE_CAP"),
        "referee_prediction": {
            "status": "BLIND_BEFORE_PREREG_AND_RUN",
            "authority": "AUTHOR'S NOTE 2026-12-07 21:02 PT item B (locked at e3f61d8)",
            "n_matched": int(ok_sv1) + int(ok_ac) + int(ok_t2),
            "n_total": 3,
            "overall_match": bool(ok_sv1 and ok_ac and ok_t2),
            "checks": {
                "scope_V1_nocmt_ge_0p80": {"match": bool(ok_sv1), "observed": round(sv1_acc, 5)},
                "acA_and_acB_raw_drops_lt_0p10": {"match": bool(ok_ac), "drop_acA": da, "drop_acB": db},
                "table_rows_2_within_0p05_of_top3_s101": {"match": bool(ok_t2), "observed": round(tbl2_acc, 5), "top3_s101": round(top3_s101_tbl2, 5), "abs_diff": dt},
            },
        },
    }


def score_referee_noassign(
    ac_a_acc: float,
    ac_b_acc: float,
    py_nr_acc: float,
    distinct_missed_labels: list[str],
    pb_ac_a: float,
    pb_ac_b: float,
    pb_py_nr: float,
) -> dict[str, Any]:
    """21:53 PT Item H label & blind 4-check referee scorecard (primary, s101 vs PROTECTED_BROAD_s101)."""
    drop_a_vs_pb = round(pb_ac_a - ac_a_acc, 6)
    drop_b_vs_pb = round(pb_ac_b - ac_b_acc, 6)
    ok_a = drop_a_vs_pb >= 0.08 - 1e-12
    ok_b = drop_b_vs_pb >= 0.03 - 1e-12
    ok_bars = set(distinct_missed_labels).issubset({"c2:alias_chain:B(stay_out_8)"})
    ok_py = py_nr_acc > pb_py_nr + 1e-12
    label = "ASSIGN_SHIELDS" if ac_a_acc <= 0.53 + 1e-12 else "ASSIGN_NOT_MAIN_SHIELD"
    n_hit = int(ok_a) + int(ok_b) + int(ok_bars) + int(ok_py)
    return {
        "registered_label": label,
        "threshold_assign_shields_le": 0.53,
        "referee_prediction": {
            "status": "BLIND_BEFORE_PREREG_AND_RUN",
            "authority": "AUTHOR'S NOTE 2026-12-07 21:53 PT item H (locked at 89851fa)",
            "n_matched": n_hit,
            "n_total": 4,
            "overall_match": bool(n_hit == 4),
            "checks": {
                "acA_drops_ge_0p08_vs_PB_s101": {"match": bool(ok_a), "observed": round(ac_a_acc, 5), "pb_s101": round(pb_ac_a, 5), "drop_vs_pb": drop_a_vs_pb},
                "acB_drops_ge_0p03_vs_PB_s101": {"match": bool(ok_b), "observed": round(ac_b_acc, 5), "pb_s101": round(pb_ac_b, 5), "drop_vs_pb": drop_b_vs_pb},
                "zero_missed_bars_except_acB_allowed": {"match": bool(ok_bars), "distinct_missed_labels": list(distinct_missed_labels)},
                "python_assign_not_recent_rises_vs_PB_s101": {"match": bool(ok_py), "observed": round(py_nr_acc, 5), "pb_s101": round(pb_py_nr, 5), "delta_vs_pb": round(py_nr_acc - pb_py_nr, 6)},
            },
        },
    }


def score_referee_nocompute(
    ac_a_acc: float,
    ac_b_acc: float,
    distinct_missed_labels: list[str],
    ac_a_7class_obs: dict[str, float],
    pb_ac_a: float,
    pb_ac_b: float,
    pb_ac_a_7class: dict[str, float],
) -> dict[str, Any]:
    """22:16 PT Item I (NOCOMPUTE_RENORM_s101) label & 4-check blind referee scorer (primary, s101)."""
    lbl = "COMPUTE_SHIELDS_A" if float(ac_a_acc) <= 0.55 + 1e-12 else "COMPUTE_NOT_MAIN_SHIELD_A"
    drop_a_vs_pb = round(float(pb_ac_a) - float(ac_a_acc), 8)
    drop_b_vs_pb = round(float(pb_ac_b) - float(ac_b_acc), 8)
    ok_a = drop_a_vs_pb >= 0.06
    ok_b = drop_b_vs_pb < 0.03
    ok_bars = len(distinct_missed_labels) == 0
    cls_keys = tuple(sorted(pb_ac_a_7class.keys()))
    assert len(cls_keys) == 7 and set(ac_a_7class_obs.keys()) == set(cls_keys), (cls_keys, ac_a_7class_obs.keys())
    deltas = {k: round(float(ac_a_7class_obs[k]) - float(pb_ac_a_7class[k]), 8) for k in cls_keys}
    c4k = "c4_offchain_last_literal"
    c3k = "c3_prior_literal_intermediate_name_first_lit"
    c1k = "c1_correct_chain_end"
    d_c4 = deltas[c4k]
    d_c3 = deltas[c3k]
    other_all = [deltas[k] for k in cls_keys if k != c4k]
    other_wrong = [deltas[k] for k in cls_keys if k not in (c4k, c1k)]
    ok_c4_all7 = bool(d_c4 > 0.0 and all(d_c4 > x for x in other_all))
    ok_c4_wrong6 = bool(d_c4 > 0.0 and all(d_c4 > x for x in other_wrong))
    n_hit = int(ok_a) + int(ok_b) + int(ok_bars) + int(ok_c4_all7)
    return {
        "registered_label": lbl,
        "threshold_compute_shields_a_le": 0.55,
        "referee_prediction": {
            "status": "BLIND_BEFORE_PREREG_AND_RUN",
            "authority": "AUTHOR'S NOTE 2026-12-07 22:16 PT item I",
            "n_matched": n_hit,
            "n_total": 4,
            "overall_match": bool(n_hit == 4),
            "checks": {
                "acA_drops_ge_0p06_vs_PB_s101": {"match": bool(ok_a), "observed": round(float(ac_a_acc), 5), "pb_s101": round(float(pb_ac_a), 5), "drop_vs_pb": drop_a_vs_pb},
                "acB_drops_lt_0p03_vs_PB_s101": {"match": bool(ok_b), "observed": round(float(ac_b_acc), 5), "pb_s101": round(float(pb_ac_b), 5), "drop_vs_pb": drop_b_vs_pb},
                "zero_missed_cost_bars": {"match": bool(ok_bars), "n_missed": len(distinct_missed_labels), "distinct_missed_labels": list(distinct_missed_labels)},
                "c4_strictly_largest_positive_rise_among_7_acA_classes": {
                    "match": bool(ok_c4_all7),
                    "companion_strictly_largest_among_6_wrong_classes": bool(ok_c4_wrong6),
                    "d_c4_vs_pb": d_c4,
                    "d_c3_vs_pb": d_c3,
                    "d_c4_minus_d_c3": round(d_c4 - d_c3, 8),
                    "all_7_deltas_vs_pb": deltas,
                },
            },
        },
    }


def score_referee_novarshadow(
    ac_a_acc: float,
    ac_b_acc: float,
    distinct_missed_labels: list[str],
    pb_ac_a: float,
    pb_ac_b: float,
) -> dict[str, Any]:
    """07:49 PT Item N1 (NOVARSHADOW_RENORM_s101; Item J mixed|fixed|B2iv pct=32.4%)."""
    da = round(float(pb_ac_a) - float(ac_a_acc), 8)
    db = round(float(pb_ac_b) - float(ac_b_acc), 8)
    p1_ok = bool(da < 0.03 - 1e-12 and db < 0.03 - 1e-12)
    p3_ok = bool(len(distinct_missed_labels) == 0)
    return {
        "registered_label": "FORWARD_TEST_N1_LOW_PCT_NO_DROP" if p1_ok else "FORWARD_TEST_N1_LOW_PCT_DROPPED",
        "item_j_mixed_fixed_b2iv_pct_mid": 32.4,
        "referee_prediction": {
            "status": "BLIND_BEFORE_PREREG_AND_RUN",
            "authority": "AUTHOR'S NOTE 2026-12-08 07:49 PT Item N (P1 & P3)",
            "n_matched": int(p1_ok) + int(p3_ok),
            "n_total": 2,
            "checks": {
                "P1_acA_and_acB_each_drop_lt_0p03_vs_PB_s101": {
                    "match": p1_ok,
                    "acA": round(float(ac_a_acc), 5), "pb_acA": round(float(pb_ac_a), 5), "drop_acA": da,
                    "acB": round(float(ac_b_acc), 5), "pb_acB": round(float(pb_ac_b), 5), "drop_acB": db,
                },
                "P3_zero_missed_cost_bars": {
                    "match": p3_ok, "n_missed": len(distinct_missed_labels),
                    "distinct_missed_labels": list(distinct_missed_labels),
                },
            },
        },
    }


def score_referee_noprose(
    ac_a_acc: float,
    ac_b_acc: float,
    distinct_missed_labels: list[str],
    obs_ac_a_7: dict[str, float],
    obs_ac_b_7: dict[str, float],
    pb_ac_a: float,
    pb_ac_b: float,
    pb_ac_a_7: dict[str, float],
    pb_ac_b_7: dict[str, float],
) -> dict[str, Any]:
    """07:49 PT Item N2 (NOPROSE_RENORM_s101; Item J mixed|fixed|B2iv pct=97.3%)."""
    k_c3 = "c3_prior_literal_intermediate_name_first_lit"
    da = round(float(pb_ac_a) - float(ac_a_acc), 8)
    db = round(float(pb_ac_b) - float(ac_b_acc), 8)
    dc3_a = round(float(obs_ac_a_7[k_c3]) - float(pb_ac_a_7[k_c3]), 8)
    dc3_b = round(float(obs_ac_b_7[k_c3]) - float(pb_ac_b_7[k_c3]), 8)
    hit_a = bool(da >= 0.05 - 1e-12 and dc3_a > 1e-12)
    hit_b = bool(db >= 0.05 - 1e-12 and dc3_b > 1e-12)
    p2_ok = bool(hit_a or hit_b)
    return {
        "registered_label": "FORWARD_TEST_N2_HIGH_PCT_DROPPED_C3" if p2_ok else "FORWARD_TEST_N2_HIGH_PCT_NO_C3_DROP",
        "item_j_mixed_fixed_b2iv_pct_mid": 97.3,
        "referee_prediction": {
            "status": "BLIND_BEFORE_PREREG_AND_RUN",
            "authority": "AUTHOR'S NOTE 2026-12-08 07:49 PT Item N (P2)",
            "n_matched": int(p2_ok),
            "n_total": 1,
            "checks": {
                "P2_acA_or_acB_drop_ge_0p05_with_c3_rising_vs_PB_s101": {
                    "match": p2_ok,
                    "hit_acA": hit_a, "hit_acB": hit_b,
                    "acA": round(float(ac_a_acc), 5), "pb_acA": round(float(pb_ac_a), 5), "drop_acA": da,
                    "d_c3_acA": dc3_a, "c3_acA": round(float(obs_ac_a_7[k_c3]), 5), "pb_c3_acA": round(float(pb_ac_a_7[k_c3]), 5),
                    "acB": round(float(ac_b_acc), 5), "pb_acB": round(float(pb_ac_b), 5), "drop_acB": db,
                    "d_c3_acB": dc3_b, "c3_acB": round(float(obs_ac_b_7[k_c3]), 5), "pb_c3_acB": round(float(pb_ac_b_7[k_c3]), 5),
                    "n_missed_cost_bars": len(distinct_missed_labels),
                    "distinct_missed_labels": list(distinct_missed_labels),
                },
            },
        },
    }


def delta_cosine_f64(pt_a: Path, pt_b: Path, heads: tuple[tuple[int, int], ...]) -> dict[str, Any]:
    import torch

    da = torch.load(pt_a, map_location="cpu", weights_only=True)["dq"]
    db = torch.load(pt_b, map_location="cpu", weights_only=True)["dq"]
    va, vb, ph = [], [], {}
    for li, hi in heads:
        k = f"{li}:{hi}"
        a = da[k].detach().to(torch.float64).reshape(-1)
        b = db[k].detach().to(torch.float64).reshape(-1)
        ph[f"L{li}H{hi}"] = round(float(torch.dot(a, b) / (a.norm() * b.norm())), 6)
        va.append(a); vb.append(b)
    ca, cb = torch.cat(va), torch.cat(vb)
    return {"combined": round(float(torch.dot(ca, cb) / (ca.norm() * cb.norm())), 6), "per_head": ph}


def mode_self_test() -> None:
    """Zero-GPU unit tests: weights, PSD convex combination, per-item weight equivalence, labels/scorers, SHAs."""
    import torch

    # 1. Disjoint seeds strictly > 20262658
    sds = (SEED_NOOV_XS_MC, SEED_NOOV_BOOT, SEED_NOSCOPE_XS_MC, SEED_NOSCOPE_BOOT)
    assert len(set(sds)) == 4 and min(sds) > 20262658

    # 2. Exact equivalence of convex combination vs per-item weight multiplier (1120/n_kept)
    assert abs(W_FLU + W_XS - 1.0) < 1e-15
    assert abs(W_XS - 0.35353535353535354) < 1e-12
    for n_kept in (320, 960):
        mult = float(N_XS_REF) / float(n_kept)
        assert abs((n_kept * mult) / float(N_TOT_REF) - W_XS) < 1e-14
        torch.manual_seed(n_kept)
        xf = torch.randn(8, 6); xx = torch.randn(8, 6)
        Af = {15: (xf.T @ xf) / N_FLU_REF}
        Ax = {15: (xx.T @ xx) / n_kept}
        Gf = {(15, 1): (xf.T @ xf) / N_FLU_REF}
        Gx = {(15, 1): (xx.T @ xx) / n_kept}
        Ar, Gr = combine_renorm_kfac(Af, Gf, Ax, Gx, (15,), ((15, 1),))
        direct = ((xf.T @ xf) + mult * (xx.T @ xx)) / float(N_TOT_REF)
        assert float((Ar[15].double() - direct.double()).abs().max().item()) < 1e-6
        assert float((Gr[(15, 1)].double() - direct.double()).abs().max().item()) < 1e-6
        assert float(torch.linalg.eigvalsh(Ar[15].double()).min().item()) >= -1e-10

    # 2b. Single-token cache slicing preserves exact rows/lengths
    fake_c = {
        "n": 5, "start_layer": 27,
        "h_in": torch.arange(20, dtype=torch.bfloat16).view(5, 4),
        "ple": torch.arange(30, dtype=torch.bfloat16).view(5, 2, 3),
        "t_pos": torch.tensor([1, 2, 3, 4, 5], dtype=torch.long),
        "ks": [torch.full((i + 1, 2), float(i)) for i in range(5)],
        "vs": [torch.full((i + 1, 2), float(i + 10)) for i in range(5)],
        "kf": [torch.full((i + 1, 2), float(i + 20)) for i in range(5)],
        "vf": [torch.full((i + 1, 2), float(i + 30)) for i in range(5)],
    }
    sl_k = slice_single_token_cache(fake_c, [1, 3])
    assert sl_k["n"] == 2 and sl_k["start_layer"] == 27
    assert torch.equal(sl_k["h_in"][0], fake_c["h_in"][1]) and torch.equal(sl_k["h_in"][1], fake_c["h_in"][3])
    assert sl_k["t_pos"].tolist() == [2, 4] and sl_k["ks"][1].shape == (4, 2)

    # 3. Labels & scorers
    assert classify_noov_renorm(0.45) == "CELL_SPECIFIC_SHIELDING"
    assert classify_noov_renorm(0.50) == "MIXED"
    assert classify_noov_renorm(0.58) == "TOTAL_GUARD_WEIGHT"
    st = score_referee_top3_noscope(0.85, 0.52, 0.72, 0.60, 0.55, 0.7625, 0.61875)
    assert st["referee_prediction"]["overall_match"] is True and st["referee_prediction"]["n_matched"] == 3
    assert {SEED_NOASSIGN_XS_MC, SEED_NOASSIGN_BOOT}.isdisjoint(set(range(20262641, 20262692)))
    sn1 = score_referee_noassign(0.525, 0.68125, 0.8875, ["c2:alias_chain:B(stay_out_8)"], 0.6125, 0.71875, 0.85)
    assert sn1["registered_label"] == "ASSIGN_SHIELDS" and sn1["referee_prediction"]["overall_match"] is True
    sn2 = score_referee_noassign(0.53125, 0.70, 0.85, ["c2:alias_chain:A(stay_out_8)"], 0.6125, 0.71875, 0.85)
    assert sn2["registered_label"] == "ASSIGN_NOT_MAIN_SHIELD" and sn2["referee_prediction"]["n_matched"] == 1
    assert {SEED_NOCOMPUTE_XS_MC, SEED_NOCOMPUTE_BOOT}.isdisjoint(set(range(20262641, 20262710)) | set(range(20263600, 20263610)))
    assert len(COMPUTE_4_CELLS) == 4 and set(COMPUTE_4_CELLS).issubset(set(pb_mod.ALL_14_TESTC_XSTRUCT))
    assert abs((1120.0 / 800.0) - 1.4) < 1e-12
    _pb7 = {
        "c1_correct_chain_end": 0.6125, "c2_prior_literal_asked_name": 0.0,
        "c3_prior_literal_intermediate_name_first_lit": 0.09375, "c4_offchain_last_literal": 0.29375,
        "c5_other_offchain_literal_dist": 0.0, "c6_digit_not_in_prompt": 0.0, "c7_other_non_digit": 0.0,
    }
    _obs_hit = dict(_pb7, c1_correct_chain_end=0.55, c3_prior_literal_intermediate_name_first_lit=0.1125, c4_offchain_last_literal=0.3375)
    sc1 = score_referee_nocompute(0.55, 0.70, [], _obs_hit, 0.6125, 0.71875, _pb7)
    assert sc1["registered_label"] == "COMPUTE_SHIELDS_A" and sc1["referee_prediction"]["overall_match"] is True
    _obs_tie = dict(_pb7, c1_correct_chain_end=0.5625, c3_prior_literal_intermediate_name_first_lit=0.11875, c4_offchain_last_literal=0.31875)
    sc2 = score_referee_nocompute(0.5625, 0.6875, ["c2:alias_chain:A(stay_out_8)"], _obs_tie, 0.6125, 0.71875, _pb7)
    assert sc2["registered_label"] == "COMPUTE_NOT_MAIN_SHIELD_A" and sc2["referee_prediction"]["n_matched"] == 0
    _pb_live = json.loads((default_v4_dir() / "exploratory_gemma4_e2b_it_protected_broad_report.json").read_text(encoding="utf-8"))
    _pb7_live = dict(_pb_live["heldout_alias_chain_7class_primary"]["c2:alias_chain:A"]["PROTECTED_BROAD"]["per_seed_frac_all"]["s101"])
    assert _pb7_live == _pb7, _pb7_live
    _n_seeds = (SEED_NOVARSHADOW_XS_MC, SEED_NOVARSHADOW_BOOT, SEED_NOPROSE_XS_MC, SEED_NOPROSE_BOOT)
    assert len(set(_n_seeds)) == 4 and all(20262752 <= x <= 20262759 for x in _n_seeds)
    assert set(VARSHADOW_2_CELLS).issubset(set(pb_mod.ALL_14_TESTC_XSTRUCT))
    assert set(PROSE_2_CELLS).issubset(set(pb_mod.ALL_14_TESTC_XSTRUCT))
    assert abs((1120.0 / 960.0) - (7.0 / 6.0)) < 1e-14
    assert score_referee_novarshadow(0.59, 0.70, [], 0.6125, 0.71875)['referee_prediction']['n_matched'] == 2
    assert score_referee_novarshadow(0.5825, 0.70, ['x'], 0.6125, 0.71875)['referee_prediction']['n_matched'] == 0
    _pb7b_live = dict(_pb_live['heldout_alias_chain_7class_primary']['c2:alias_chain:B']['PROTECTED_BROAD']['per_seed_frac_all']['s101'])
    assert abs(float(_pb7b_live['c1_correct_chain_end']) - 0.71875) < 1e-6, _pb7b_live
    assert score_referee_noprose(0.5625, 0.71, [], dict(_pb7, c3_prior_literal_intermediate_name_first_lit=0.15), _pb7b_live, 0.6125, 0.71875, _pb7, _pb7b_live)['referee_prediction']['n_matched'] == 1
    assert score_referee_noprose(0.5625, 0.71, [], _pb7, _pb7b_live, 0.6125, 0.71875, _pb7, _pb7b_live)['referee_prediction']['n_matched'] == 0

    # 4. Upstream SHA locks
    v4 = default_v4_dir()
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_g2_step2_v0935_report.json") == EXPECTED_STEP2_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_testc_kfac_report.json") == EXPECTED_TESTC_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_protected_broad_report.json") == EXPECTED_PB_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_shead_arm_report.json") == EXPECTED_SHEAD_ARM_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_nopen_top3_s101_report.json") == EXPECTED_NOPEN_TOP3_SHA
    assert old_s2.sha256_file(tb_mod.default_out_dir() / "frozen_testb_bundle.pt") == EXPECTED_BUNDLE_SHA
    assert old_s2.sha256_file(sha_mod.default_out_dir() / "shead_kfac_all.pt") == EXPECTED_SHEAD_KFAC_SHA

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "r.json"
        old_s2.atomic_write_json(tp, {"ok": True, "st": st})
        assert json.loads(tp.read_text(encoding="utf-8"))["ok"] is True

    print("SELF_TEST_OK: all 4 unit checks passed (seeds, renorm equivalence & PSD, scorers, upstream SHAs).")


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    t0 = time.time()
    assert torch.cuda.is_available()
    arm_key = str(args.arm)
    is_noov = arm_key == "noov_renorm_s101"
    is_noassign = arm_key == "noassign_renorm_s101"
    is_nocompute = arm_key == "nocompute_renorm_s101"
    is_novarshadow = arm_key == "novarshadow_renorm_s101"
    is_noprose = arm_key == "noprose_renorm_s101"
    is_item_n = is_novarshadow or is_noprose
    is_chat_own_broad = is_noov or is_noassign or is_nocompute or is_item_n

    v4 = default_v4_dir()
    s2_rep = json.loads((v4 / "exploratory_gemma4_e2b_it_g2_step2_v0935_report.json").read_text(encoding="utf-8"))
    tc_rep = json.loads((v4 / "exploratory_gemma4_e2b_it_testc_kfac_report.json").read_text(encoding="utf-8"))
    pb_rep = json.loads((v4 / "exploratory_gemma4_e2b_it_protected_broad_report.json").read_text(encoding="utf-8"))
    sh_rep = json.loads((v4 / "exploratory_gemma4_e2b_it_shead_arm_report.json").read_text(encoding="utf-8"))
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_g2_step2_v0935_report.json") == EXPECTED_STEP2_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_testc_kfac_report.json") == EXPECTED_TESTC_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_protected_broad_report.json") == EXPECTED_PB_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_shead_arm_report.json") == EXPECTED_SHEAD_ARM_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_nopen_top3_s101_report.json") == EXPECTED_NOPEN_TOP3_SHA
    assert old_s2.sha256_file(tb_mod.default_out_dir() / "frozen_testb_bundle.pt") == EXPECTED_BUNDLE_SHA
    assert old_s2.sha256_file(sha_mod.default_out_dir() / "shead_kfac_all.pt") == EXPECTED_SHEAD_KFAC_SHA

    gn = "NOOV_RENORM_s101" if is_noov else ("NOASSIGN_RENORM_s101" if is_noassign else ("NOCOMPUTE_RENORM_s101" if is_nocompute else ("NOVARSHADOW_RENORM_s101" if is_novarshadow else ("NOPROSE_RENORM_s101" if is_noprose else "TOP3_NOSCOPE_POOL_s101"))))
    heads = tuple(v0935.CHAT_OWN) if is_chat_own_broad else sha_mod.S_HEAD_TOP3
    arm_layers = tuple(sorted({li for li, _ in heads}))
    start_layer = min(arm_layers)  # 27 for CHAT_OWN, 15 for TOP3
    flu_seed = int(tb_mod.SEED_TB_FISHER_MC) if is_chat_own_broad else int(sha_mod.SEED_SH_KFAC_MC)
    xs_seed = SEED_NOOV_XS_MC if is_noov else (SEED_NOASSIGN_XS_MC if is_noassign else (SEED_NOCOMPUTE_XS_MC if is_nocompute else (SEED_NOVARSHADOW_XS_MC if is_novarshadow else (SEED_NOPROSE_XS_MC if is_noprose else SEED_NOSCOPE_XS_MC))))
    boot_seed = SEED_NOOV_BOOT if is_noov else (SEED_NOASSIGN_BOOT if is_noassign else (SEED_NOCOMPUTE_BOOT if is_nocompute else (SEED_NOVARSHADOW_BOOT if is_novarshadow else (SEED_NOPROSE_BOOT if is_noprose else SEED_NOSCOPE_BOOT))))
    out_dir = Path.home() / "systemone/saved_livesync_ckpts" / f"gemma4_e2b_it_{arm_key}"
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_path = Path(args.report_path) if args.report_path else (v4 / f"exploratory_gemma4_e2b_it_{arm_key}_report.json")

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    assert g1_mod.format_spec_hashes() == g2s1_mod.EXPECTED_SPEC_HASHES

    records, slice_indices, all_cls, _ = g2s1_mod.build_g1_eval_records(gtok)
    raw_prompts = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in records]
    pri_ids = [r["ids_pri"] for r in records]
    raw_ids = [r["ids_raw"] for r in records]
    fre_ids = [r["ids_fre"] for r in records]
    qn_ids = [s0b_mod.encode_q_near(gtok, rp) for rp in raw_prompts]
    aux = v0935.build_g1h_metas_and_e2_tables(gtok, records, slice_indices, raw_prompts)

    mix = v0935.build_training_mixes(qtok, gtok, raw_prompts)
    if is_chat_own_broad:
        tr_ids = mix["broad_ids"]
        tr_ans = [int(x) for x in mix["broad_ans"]]
        mix_name = "BROAD_9600"
        rng_seed = v0935.SEED_TRAIN_BASE_BROAD + 101
        assert len(tr_ids) == 9600
        excl_xs = set(raw_prompts) | {str(x["prompt"]) for x in mix["broad_items"]}
    else:
        tr_ids = mix["nc_ids"]
        tr_ans = [int(x) for x in mix["nc_ans"]]
        mix_name = "c67f00ed"
        rng_seed = v0935.SEED_TRAIN_BASE_NC + 101
        assert len(tr_ids) == 8000
        excl_xs = set(raw_prompts)
    tr_ids_sha = v0935.sha256_id_lists(tr_ids)
    d10_tids = mix["d10_tids"]
    d10_set = set(d10_tids)
    tid_to_digit = {int(tid): str(d) for d, tid in enumerate(d10_tids)}

    s2_dir = v0935.default_out_dir()
    chat_rec = json.loads((s2_dir / "eval_chat_alone.json").read_text(encoding="utf-8"))
    t1_p0 = np.load(s2_dir / "preds_chat_alone_pri.npy").astype(np.int64)
    unt_pri = chat_rec["forms"]["primary"]
    u_wt2_bos = float(chat_rec["wt2_bos_nll"])
    u_wt2_raw = float(chat_rec["wt2_raw_nll"])

    chat50_p = v0935.default_chat50_path()
    assert old_s2.sha256_file(chat50_p) == v0935.EXPECTED_CHAT50_SHA
    chat50_reqs = list(json.loads(chat50_p.read_text(encoding="utf-8"))["requests"])
    chat50_ids = [
        gtok.encode(
            gtok.apply_chat_template([{"role": "user", "content": r}], tokenize=False, add_generation_prompt=True, enable_thinking=False),
            add_special_tokens=False,
        )
        for r in chat50_reqs
    ]

    wt_fish, _, cf_prompts, _, pool_hashes = tb_mod.build_disjoint_wt2_and_chat_prompts(qtok, gtok, chat50_reqs)
    assert pool_hashes["wt2_fisher_sha256"] == EXPECTED_WT2_FISH_SHA
    assert pool_hashes["chat_fisher_prompts_sha256"] == EXPECTED_CHAT_FISH_SHA
    xs_ids, xs_tags, _ = tb_mod.build_fresh_xstruct_nontest(gtok, excl_xs)
    assert v0935.sha256_id_lists(xs_ids) == EXPECTED_XSTRUCT_FULL_SHA

    if is_noov:
        dropped_set = {c for c, _, _ in pb_mod.TESTC_XSTRUCT_C67F_OVERLAP_10}
        kept_set = set(pb_mod.TESTC_XSTRUCT_UNTRAINED_4)
        exp_kept_n = 320
    elif is_noassign:
        dropped_set = set(ASSIGN_2_CELLS)
        kept_set = set(pb_mod.ALL_14_TESTC_XSTRUCT) - dropped_set
        exp_kept_n = 960
    elif is_nocompute:
        dropped_set = set(COMPUTE_4_CELLS)
        kept_set = set(pb_mod.ALL_14_TESTC_XSTRUCT) - dropped_set
        exp_kept_n = 800
    elif is_novarshadow:
        dropped_set = set(VARSHADOW_2_CELLS)
        kept_set = set(pb_mod.ALL_14_TESTC_XSTRUCT) - dropped_set
        exp_kept_n = 960
    elif is_noprose:
        dropped_set = set(PROSE_2_CELLS)
        kept_set = set(pb_mod.ALL_14_TESTC_XSTRUCT) - dropped_set
        exp_kept_n = 960
    else:
        dropped_set = set(SCOPE_2_CELLS)
        kept_set = set(pb_mod.ALL_14_TESTC_XSTRUCT) - dropped_set
        exp_kept_n = 960
    kept_idxs = [i for i, tg in enumerate(xs_tags) if tg in kept_set]
    drop_idxs = [i for i, tg in enumerate(xs_tags) if tg in dropped_set]
    assert len(set(kept_idxs) | set(drop_idxs)) == 1120 and len(set(kept_idxs) & set(drop_idxs)) == 0
    xs_kept_ids = [xs_ids[i] for i in kept_idxs]
    xs_drop_ids = [xs_ids[i] for i in drop_idxs]
    assert len(xs_kept_ids) == exp_kept_n and len(xs_kept_ids) + len(xs_drop_ids) == 1120
    per_item_mult = float(N_XS_REF) / float(exp_kept_n)
    xs_kept_sha = v0935.sha256_id_lists(xs_kept_ids)
    print(
        f"[{gn}] mix={mix_name} heads={[f'L{l}H{h}' for l,h in heads]} kept={len(kept_set)} cells ({exp_kept_n} items, "
        f"mult={per_item_mult:.6f}x -> exact X_struct share={W_XS*100:.4f}%, flu={W_FLU*100:.4f}%) dropped={sorted(dropped_set)}",
        flush=True,
    )

    dd = gp_mod.default_data_dir()
    _, kl_dv_raw, kl_dv_tpl, _ = old_s2.build_mixed_kl_pool(
        dd / "live_sync_frames_pack.npz", qtok, gtok,
        gp_mod.KL_POOL_TRAIN_N, gp_mod.KL_DEV_N, gp_mod.KL_MAX_LEN,
        gp_mod.SEED_KL_SAMPLE, v0935.SEED_KL_SPLIT, chat50_reqs,
    )
    del qtok
    wt2_lines = json.loads((dd / "wikitext2_raw_test.json").read_text(encoding="utf-8"))
    wt2_all = gtok.encode("\n\n".join(x for x in wt2_lines if str(x).strip()), add_special_tokens=False)
    wt2_raw = [wt2_all[i : i + gp_mod.WT2_SEQ_LEN] for i in range(0, min(len(wt2_all) - gp_mod.WT2_SEQ_LEN, gp_mod.WT2_MAX_CHUNKS * gp_mod.WT2_SEQ_LEN), gp_mod.WT2_SEQ_LEN)]
    wt2_bos = [[BOS_ID] + ch[:-1] for ch in wt2_raw]

    ans_arr = np.asarray([r["ans_tid"] for r in records], dtype=np.int64)
    cmp_arr = np.asarray([r["comp_tid"] for r in records], dtype=np.int64)
    mid_arr = np.asarray([r["mid_tid"] for r in records], dtype=np.int64)

    def _sum_st(t1_arr: np.ndarray) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for sn, idxs in slice_indices.items():
            ix = np.asarray(idxs, dtype=np.int64)
            st_ = t1_arr[ix]
            rec: dict[str, Any] = {
                "acc": round(float((st_ == ans_arr[ix]).mean()), 5),
                "said_comp": round(float((st_ == cmp_arr[ix]).mean()), 5),
                "said_other": round(float(((st_ != ans_arr[ix]) & (st_ != cmp_arr[ix])).mean()), 5),
            }
            if records[idxs[0]]["is_digit"]:
                rec["non_digit"] = round(float(np.mean([int(t) not in d10_set for t in st_])), 5)
            if mid_arr[ix][0] >= 0:
                rec["said_mid"] = round(float((st_ == mid_arr[ix]).mean()), 5)
            out[sn] = rec
        for dt in ("s2a", "s3a", "lk2_fresh", "lk3_fresh"):
            ks = [k for k in slice_indices if k.startswith(f"{dt}:")]
            out[f"{dt}:all_1280"] = {k: round(float(np.mean([out[c][k] for c in ks])), 5) for k in ("acc", "said_comp", "said_other")}
        return out

    def _sum_free(replies: list[str]) -> tuple[dict[str, Any], str]:
        hr = hashlib.sha256()
        for rp in replies:
            hr.update(rp.encode("utf-8", errors="replace") + b"\x00")
        out: dict[str, Any] = {}
        for sn, idxs in slice_indices.items():
            n = len(idxs)
            is_d = records[idxs[0]]["is_digit"]
            ca = cc = cm = cn_ = 0
            for i in idxs:
                rr = records[i]
                tg = g1_mod.score_free_digit(replies[i], rr["ans_str"], rr["comp_str"], rr["mid_str"]) if is_d else g1_mod.score_free_word(replies[i], rr["ans_str"], rr["comp_str"], rr["classes_str"])
                if tg == "ans": ca += 1
                elif tg == "comp": cc += 1
                elif tg == "mid": cm += 1
                elif tg in ("no_number", "no_match"): cn_ += 1
            rec = {"acc": round(ca / n, 5), "said_comp": round(cc / n, 5), "said_other": round((n - ca - cc) / n, 5), "no_parse_rate": round(cn_ / n, 5)}
            if records[idxs[0]]["mid_str"] is not None:
                rec["said_mid"] = round(cm / n, 5)
            out[sn] = rec
        for dt in ("s2a", "s3a", "lk2_fresh", "lk3_fresh"):
            ks = [k for k in slice_indices if k.startswith(f"{dt}:")]
            out[f"{dt}:all_1280"] = {k: round(float(np.mean([out[c][k] for c in ks])), 5) for k in ("acc", "said_comp", "said_other", "no_parse_rate")}
        return out, hr.hexdigest()

    # Load SINGLE GPU model
    model, lm, layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    sc_val = float(softcap)
    assert abs(sc_val - 30.0) < 1e-6
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, arm_layers)

    # 1. Build renormalized K-FAC (exact 2048/3168 flu + 1120/3168 xs_kept in BOTH A and G!)
    kfac_p = out_dir / f"kfac_renorm_{arm_key}.pt"
    tf0 = time.time()
    cf_tks, _, cf_cuts = s0_mod.batch_greedy_with_cutoff(model, gtok, cf_prompts, tb_mod.CHAT_FISHER_MAX_NEW, 32, dev)
    cf_full = [p + r for p, r in zip(cf_prompts, cf_tks)]
    cf_plens = [len(p) for p in cf_prompts]
    del cf_tks
    gp_mod.set_gemma_attn_impl(model, "eager")
    bw = tb_mod.cache_full_seq_prefix(lm, wt_fish, start_layer, dev, batch_size=8)
    bc = tb_mod.cache_full_seq_prefix(lm, cf_full, start_layer, dev, batch_size=8)
    A_flu, G_flu_all, fm_flu = tb_mod.accumulate_true_fisher_kfac(
        lm, W_lm, sc_val, start_layer, list(arm_layers), bw, bc, cf_plens, None,
        mc_samples=MC_SAMPLES, seed=flu_seed, dev=dev,
    )
    assert int(fm_flu["n_pos_A"]) == N_FLU_REF and int(fm_flu["n_draws_G"]) == 2 * N_FLU_REF, fm_flu
    del bw, bc, cf_full

    # Cache all 1,120 X_struct items ONCE so L0..start_layer-1 length-sorted bf16 padding buckets match upstream bundles exactly.
    cx_all = tb_mod.cache_single_token_prefix(lm, xs_ids, start_layer, dev, batch_size=64)
    A_xs_all_chk, _G_chk, fm_chk = tb_mod.accumulate_true_fisher_kfac(
        lm, W_lm, sc_val, start_layer, list(arm_layers), [], [], [], cx_all,
        mc_samples=1, seed=xs_seed, dev=dev,
    )
    assert int(fm_chk["n_pos_A"]) == N_XS_REF
    del _G_chk

    cx_k = slice_single_token_cache(cx_all, kept_idxs)
    A_xs, G_xs_all, fm_xs = tb_mod.accumulate_true_fisher_kfac(
        lm, W_lm, sc_val, start_layer, list(arm_layers), [], [], [], cx_k,
        mc_samples=MC_SAMPLES, seed=xs_seed, dev=dev,
    )
    assert int(fm_xs["n_pos_A"]) == exp_kept_n and int(fm_xs["n_draws_G"]) == 2 * exp_kept_n, fm_xs
    del cx_k

    # Cross-check A-additivity parity on dropped cells sliced from the identical cx_all cache.
    cx_d = slice_single_token_cache(cx_all, drop_idxs)
    A_dr, _G_dr, fm_dr = tb_mod.accumulate_true_fisher_kfac(
        lm, W_lm, sc_val, start_layer, list(arm_layers), [], [], [], cx_d,
        mc_samples=1, seed=xs_seed, dev=dev,
    )
    assert int(fm_dr["n_pos_A"]) == 1120 - exp_kept_n
    del cx_d, cx_all, _G_dr

    gp_mod.set_gemma_attn_impl(model, "sdpa")
    G_flu = {lh: G_flu_all[lh] for lh in heads}
    G_xs = {lh: G_xs_all[lh] for lh in heads}
    del G_flu_all, G_xs_all

    # Verify exact algebraic A parity vs committed full 14-cell K-FAC & fluency bundle!
    parity_info: dict[str, Any] = {}
    if is_chat_own_broad:
        bun = torch.load(tb_mod.default_out_dir() / "frozen_testb_bundle.pt", map_location="cpu", weights_only=True)
        for li in arm_layers:
            ra_flu = float((A_flu[li].double() - bun["A_flu"][str(li)].double()).norm() / bun["A_flu"][str(li)].double().norm())
            exact_all = (N_FLU_REF * A_flu[li].double() + N_XS_REF * A_xs_all_chk[li].double()) / N_TOT_REF
            ra_exact = float((exact_all - bun["A_all"][str(li)].double()).norm() / bun["A_all"][str(li)].double().norm())
            recon = (N_FLU_REF * A_flu[li].double() + exp_kept_n * A_xs[li].double() + (1120 - exp_kept_n) * A_dr[li].double()) / N_TOT_REF
            ra_all = float((recon - bun["A_all"][str(li)].double()).norm() / bun["A_all"][str(li)].double().norm())
            parity_info[f"L{li}_A_flu_rel"] = float(f"{ra_flu:.3e}")
            parity_info[f"L{li}_A_all_exact_rel"] = float(f"{ra_exact:.3e}")
            parity_info[f"L{li}_A_all_recon_rel"] = float(f"{ra_all:.3e}")
            tol_r = 1e-4 if li == start_layer else 2e-3
            assert ra_flu <= 1e-4 and ra_exact <= 1e-4 and ra_all <= tol_r, parity_info
        for l, h in heads:
            rg_flu = float((G_flu[(l, h)].double() - bun["G_flu"][f"{l}:{h}"].double()).norm() / bun["G_flu"][f"{l}:{h}"].double().norm())
            parity_info[f"L{l}H{h}_G_flu_rel"] = float(f"{rg_flu:.3e}")
            assert rg_flu <= 1e-4, parity_info
        del bun
    else:
        cks = torch.load(sha_mod.default_out_dir() / "shead_kfac_all.pt", map_location="cpu", weights_only=True)
        for li in arm_layers:
            exact_all = (N_FLU_REF * A_flu[li].double() + N_XS_REF * A_xs_all_chk[li].double()) / N_TOT_REF
            ra_exact = float((exact_all - cks["A_all"][str(li)].double()).norm() / cks["A_all"][str(li)].double().norm())
            recon = (N_FLU_REF * A_flu[li].double() + exp_kept_n * A_xs[li].double() + (1120 - exp_kept_n) * A_dr[li].double()) / N_TOT_REF
            ra_all = float((recon - cks["A_all"][str(li)].double()).norm() / cks["A_all"][str(li)].double().norm())
            parity_info[f"L{li}_A_all_exact_rel"] = float(f"{ra_exact:.3e}")
            parity_info[f"L{li}_A_all_recon_rel"] = float(f"{ra_all:.3e}")
            tol_r = 1e-4 if li == start_layer else 2e-3
            assert ra_exact <= 1e-4 and ra_all <= tol_r, parity_info
        del cks
    del A_dr, A_xs_all_chk

    ren_A, ren_G = combine_renorm_kfac(A_flu, G_flu, A_xs, G_xs, arm_layers, heads)
    del A_flu, G_flu, A_xs, G_xs
    gc.collect(); torch.cuda.empty_cache()

    psd_audit = {
        "A": {f"L{li}": tc_mod.check_sym_psd(ren_A[li], f"ren_A[{li}]") for li in arm_layers},
        "G": {f"L{l}H{h}": tc_mod.check_sym_psd(ren_G[(l, h)], f"ren_G[{l}:{h}]") for l, h in heads},
    }
    kfac_meta = {
        "w_flu": W_FLU, "w_xstruct": W_XS,
        "n_flu_pos": N_FLU_REF, "n_xs_kept_pos": exp_kept_n, "n_xs_dropped_pos": 1120 - exp_kept_n,
        "per_item_weight_mult_vs_testc": round(per_item_mult, 6),
        "kept_cells": sorted(kept_set), "dropped_cells": sorted(dropped_set),
        "xs_kept_sha256": xs_kept_sha,
        "flu_mc_seed": flu_seed, "xs_mc_seed": xs_seed, "mc_samples": MC_SAMPLES,
        "start_layer": start_layer, "target_layers": list(arm_layers),
        "parity_checks": parity_info, "chat_cuts": cf_cuts, "elapsed_sec": round(time.time() - tf0, 2),
    }
    if args.mode == "kfac_parity_only":
        del ren_A, ren_G, orig_snap, W_lm, lm_head, _norm, layers, lm, model
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
        rmb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
        assert rmb < 128.0, f"Residual VRAM {rmb} MB >= 128 MB"
        print("KFAC_PARITY_ONLY_JSON=" + json.dumps({
            "arm": arm_key, "group_name": gn, "xs_kept_sha256": xs_kept_sha,
            "n_xs_kept_pos": exp_kept_n, "per_item_weight_mult_vs_testc": round(per_item_mult, 6),
            "parity_checks": parity_info, "kfac_psd_audit": psd_audit, "post_unload_vram_mb": rmb,
        }), flush=True)
        return

    old_s2.atomic_torch_save(
        kfac_p,
        {"A_all": {str(k): v for k, v in ren_A.items()}, "G_all": {f"{l}:{h}": v for (l, h), v in ren_G.items()}, "meta_json": json.dumps(kfac_meta)},
    )
    kfac_sha = old_s2.sha256_file(kfac_p)
    print(f"  [K-FAC OK] parity={parity_info} ({kfac_meta['elapsed_sec']}s)", flush=True)
    del wt_fish, cf_prompts, xs_ids, xs_kept_ids, xs_drop_ids

    # 2. Baselines, train s101, eval step 100 & step 500
    cc_0, ref_chat_cache = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, None)
    assert cc_0["replies_sha256"] == chat_rec["chat_cost_50"]["replies_sha256"]
    _, base_cls_map = v0935.summarize_g1h_for_preds(t1_p0, slice_indices, aux["g1h_metas"], gtok, None)
    dev_ref_raw = old_s2.build_local_dev_ref_cache(lm, W_lm, softcap, kl_dv_raw, PAD_ID, dev, batch_size=4)
    dev_ref_tpl = old_s2.build_local_dev_ref_cache(lm, W_lm, softcap, kl_dv_tpl, PAD_ID, dev, batch_size=4)

    dp100 = out_dir / f"delta_{gn}_step100.pt"
    dp500 = out_dir / f"delta_{gn}.pt"
    tm100, tm500 = fu_mod.train_one_kfac_delta_general(
        gn, gn, 101, heads, 1966080, tr_ids, tr_ans, ren_A, ren_G,
        FROZEN_MU, FROZEN_STEPS, EARLY_STEP, lm, W_lm, sc_val, orig_snap,
        dp100, dp500, rng_seed, dev,
    )
    dsha500 = old_s2.sha256_file(dp500)

    # Step 100 eval
    old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dp100)
    t1_p100, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, pri_ids, PAD_ID, all_cls, batch_size=32)
    sc_p100 = _sum_st(t1_p100)
    w_bos100 = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_bos, 64))
    cc_100, _ = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, ref_chat_cache)
    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    ap100 = v0935.compute_aggregates(sc_p100)
    sum100 = {
        "step": EARLY_STEP, "delta_l2": tm100["delta_l2"], "fisher_pen_all": tm100["final_fisher_pen_all"],
        "WEAK_8_primary": round(ap100["WEAK_8"], 5), "WEAK_6_primary": round(ap100["WEAK_6"], 5),
        "table_rows_2_primary": round(0.5 * (sc_p100[TABLE_2_CELLS[0]]["acc"] + sc_p100[TABLE_2_CELLS[1]]["acc"]), 5),
        "scope_V1_nocmt_primary": sc_p100["scope_V1:py_nocmt"]["acc"],
        "acA_primary": sc_p100["c2:alias_chain:A"]["acc"], "acB_primary": sc_p100["c2:alias_chain:B"]["acc"],
        "fabB_primary": sc_p100["c2:func_arg_binding:B"]["acc"],
        "dWT2_with_BOS": round(w_bos100 - u_wt2_bos, 6), "chat50_kl": round(cc_100["mean_kl_first32_full_vocab"], 6),
    }
    print(f"  [EVAL100 OK] {gn}: {sum100}", flush=True)

    # Step 500 full 4-form eval
    ai = old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dp500)
    iv = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(heads))
    assert iv["untargeted_q_o_and_donor_k_exact_match"] is True
    t1_p, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, pri_ids, PAD_ID, all_cls, batch_size=32)
    sc_p = _sum_st(t1_p)
    t1_r, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, raw_ids, PAD_ID, all_cls, batch_size=32)
    sc_r = _sum_st(t1_r)
    t1_q, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, qn_ids, PAD_ID, all_cls, batch_size=32)
    sc_q = _sum_st(t1_q)
    rep_f = g1_mod.batch_greedy_generate_gemma(model, gtok, fre_ids, max_new_tokens=16, batch_size=64, device=dev)
    sc_f, fre_sha = _sum_free(rep_f)
    del rep_f
    e2_r: dict[str, Any] = {}
    for ek, ed in aux["e2_cells"].items():
        at = np.asarray(ed["ans_tids"], dtype=np.int64); ct = np.asarray(ed["comp_tids"], dtype=np.int64)
        e2_r[ek] = {}
        for fm, ik in (("primary", "ids_pri"), ("raw", "ids_raw"), ("q_near", "ids_q_near")):
            t1, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, ed[ik], PAD_ID, d10_tids, batch_size=32)
            e2_r[ek][fm] = {"acc": round(float((t1 == at).mean()), 5), "said_comp": round(float((t1 == ct).mean()), 5), "non_digit": round(float(np.mean([int(x) not in d10_set for x in t1])), 5)}
    w_raw = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_raw, 64))
    w_bos = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_bos, 64))
    dk_r = old_s2.eval_dev_kl_gemma(lm, W_lm, softcap, dev_ref_raw, dev)
    dk_t = old_s2.eval_dev_kl_gemma(lm, W_lm, softcap, dev_ref_tpl, dev)
    cc_r, _ = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, ref_chat_cache)
    g1h_r, _ = v0935.summarize_g1h_for_preds(t1_p, slice_indices, aux["g1h_metas"], gtok, base_cls_map)
    old_s2.restore_q_weights_any_hd(lm, orig_snap)

    pp500 = out_dir / f"preds_{gn}_pri.npy"
    np.save(out_dir / f"preds_{gn}_pri.tmp.npy", t1_p.astype(np.uint32))
    os.replace(out_dir / f"preds_{gn}_pri.tmp.npy", pp500)

    # Eager alias_chain:A/B line delta_alpha at step 500
    gp_mod.set_gemma_attn_impl(model, "eager")
    eval_ac_ids = {fm: [pri_ids[i] for i in slice_indices[f"c2:alias_chain:{fm}"]] for fm in ("A", "B")}
    eval_ac_rpos = {
        fm: [s4_mod.locate_alias_chain_line_tokens(gtok, pri_ids[i], s4_mod.parse_alias_chain(raw_prompts[i], fm, str(records[i]["ans_str"]), str(records[i]["comp_str"]))) for i in slice_indices[f"c2:alias_chain:{fm}"]]
        for fm in ("A", "B")
    }
    unt_att = {fm: sw_mod._extract_eager_att_by_role_and_slot(lm, layers, eval_ac_ids[fm], eval_ac_rpos[fm], ("b", "c", "a", "d"), heads, dev, batch_size=32, check_softmax_sum=(fm == "A")) for fm in ("A", "B")}
    old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dp500)
    ed_att = {fm: sw_mod._extract_eager_att_by_role_and_slot(lm, layers, eval_ac_ids[fm], eval_ac_rpos[fm], ("b", "c", "a", "d"), heads, dev, batch_size=32) for fm in ("A", "B")}
    eager_da = {
        fm: {
            "by_role": {k: round(ed_att[fm]["by_role"][k] - unt_att[fm]["by_role"][k], 5) for k in sw_mod.ALL_SEM_ROLES},
            "by_slot": {k: round(ed_att[fm]["by_slot"][k] - unt_att[fm]["by_slot"][k], 5) for k in ("slot_1", "slot_2", "slot_3", "slot_4")},
        }
        for fm in ("A", "B")
    }
    old_s2.restore_q_weights_any_hd(lm, orig_snap)

    chat50_fp32_out: dict[str, Any] | None = None
    if is_noassign or is_nocompute or is_item_n:
        import run_exploratory_gemma4_e2b_it_chat50_fp32_cuda as c50_mod
        import run_exploratory_gemma4_e2b_it_testd_d0_curvature_cuda as d0_mod
        print(f"  [FP32 CHAT50] Evaluating {gn} (step 100 & 500) on shared L15 IEEE fp32 tail (allow_tf32=False)...", flush=True)
        fp32_ctx = c50_mod.build_chat50_fp32_context(
            model, lm, W_lm, sc_val, gtok, chat50_ids, ref_chat_cache,
            arm_layers, 15, dev, batch_size=10,
        )
        dq_100, _, _ = d0_mod.load_delta_dq(dp100)
        dq_500, _, _ = d0_mod.load_delta_dq(dp500)
        z_chk = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, {}, dev, scale=0.0)
        assert z_chk["mean_kl_first32_full_vocab"] == 0.0 and z_chk["frac_identical_tok_seq_48"] == 1.0
        f_100 = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, dq_100, dev, scale=1.0)
        f_500 = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, dq_500, dev, scale=1.0)
        chat50_fp32_out = {
            "common_start_layer": 15,
            "allow_tf32": False,
            "reference_meta": dict(fp32_ctx["meta"]),
            "step_100": f_100,
            "step_500": f_500,
        }
        print(f"  [FP32 CHAT50 OK] step500 kl={f_500['mean_kl_first32_full_vocab']:.3e} (fp32ref={f_500['mean_kl_first32_fp32ref_full_vocab']:.3e}) id48={f_500['frac_identical_tok_seq_48']:.2f}", flush=True)
        c50_mod.release_chat50_fp32_context(fp32_ctx)
        del dq_100, dq_500

    del orig_snap, dev_ref_raw, dev_ref_tpl, ref_chat_cache, W_lm, lm_head, _norm, layers, lm, model
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
    resid_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB"

    rec500 = {
        "schema_version": EVAL_SCHEMA_VERSION, "arm": gn, "group": gn, "seed": 101, "step": FROZEN_STEPS,
        "heads": [f"L{l}H{h}" for l, h in heads], "delta_l2": tm500["delta_l2"], "delta_sha256": dsha500,
        "train_meta": tm500, "apply_info": ai, "invariance": iv,
        "wt2_bos_nll": round(w_bos, 6), "d_wt2_bos_nll": round(w_bos - u_wt2_bos, 6),
        "wt2_raw_nll": round(w_raw, 6), "d_wt2_raw_nll": round(w_raw - u_wt2_raw, 6),
        "dev_kl_raw_bos": round(dk_r, 6), "dev_kl_template": round(dk_t, 6),
        "chat_cost_50": cc_r, "free_replies_sha256": fre_sha,
        "e2_tables": e2_r, "g1h_primary": g1h_r,
        "forms": {"primary": sc_p, "raw": sc_r, "free": sc_f, "q_near": sc_q},
    }
    old_s2.atomic_write_json(out_dir / f"eval_{gn}.json", rec500)

    unt_aggs = {fm: v0935.compute_aggregates(chat_rec["forms"][fm]) for fm in ("primary", "q_near", "raw", "free")}
    gs500 = fu_mod.summarize_group_any_n(gn, heads, [rec500], unt_aggs, u_wt2_bos, u_wt2_raw)
    if is_noassign or is_nocompute or is_item_n:
        gs500["mix"] = mix_name
    cb500 = v0935.evaluate_cost_bars(unt_pri, [sc_p], [float(rec500["d_wt2_bos_nll"])], u_wt2_bos)

    brng = np.random.default_rng(boot_seed)
    ac_bd: dict[str, Any] = {}
    ho_boot: dict[str, Any] = {}
    for cn in HELDOUT_4:
        ix = np.asarray(slice_indices[cn], dtype=np.int64)
        ok_u = (t1_p0[ix] == ans_arr[ix]).astype(np.float64)
        ok_e = (t1_p[ix] == ans_arr[ix]).astype(np.float64)
        ho_boot[cn] = qc_mod.paired_item_boot(ok_e, ok_u, brng)
        if cn.startswith("c2:alias_chain:"):
            fm = cn.split(":")[-1]
            pm = [s4_mod.parse_alias_chain(raw_prompts[i], fm, str(records[i]["ans_str"]), str(records[i]["comp_str"])) for i in ix]
            ac_bd[cn] = {
                "untouched": s4_mod.classify_alias_chain_7class(t1_p0[ix], pm, tid_to_digit)["frac_of_all"],
                gn: s4_mod.classify_alias_chain_7class(t1_p[ix], pm, tid_to_digit)["frac_of_all"],
            }

    ck_root = Path.home() / "systemone/saved_livesync_ckpts"
    if is_noov:
        pb_e = json.loads((ck_root / "gemma4_e2b_it_protected_broad/eval_PROTECTED_BROAD_s101.json").read_text(encoding="utf-8"))["forms"]["primary"]
        nv_e = json.loads((ck_root / "gemma4_e2b_it_protected_broad/eval_PROTECTED_BROAD_NOOV_s101.json").read_text(encoding="utf-8"))["forms"]["primary"]
        br_g = s2_rep["group_summaries"]["BROAD"]["cell_means_primary"]
        drop_tbl = {}
        rises, elig = 0, 0
        for c in sorted(dropped_set):
            u_v = float(unt_pri[c]["acc"]); p_v = float(pb_e[c]["acc"]); n_v = float(nv_e[c]["acc"])
            r_v = float(sc_p[c]["acc"]); b_v = float(br_g[c]["seeds"][0])
            gap = b_v - p_v
            gc_noov = round((n_v - p_v) / gap, 4) if gap > 1e-6 else None
            gc_ren = round((r_v - p_v) / gap, 4) if gap > 1e-6 else None
            if gap > 1e-6:
                elig += 1
                if r_v > p_v:
                    rises += 1
            drop_tbl[c] = {"untouched": u_v, "PB_s101_14cell_35pct": p_v, "NOOV_s101_4cell_13pct": n_v, "NOOV_RENORM_s101_4cell_35pct": r_v, "BROAD_s101_unprot": b_v, "gap_closed_NOOV": gc_noov, "gap_closed_RENORM": gc_ren}
        verdict = score_referee_noov_renorm(sc_p["c2:alias_chain:A"]["acc"], rises, elig)
        cosines = {
            "vs_PROTECTED_BROAD_s101": delta_cosine_f64(dp500, ck_root / "gemma4_e2b_it_protected_broad/delta_PROTECTED_BROAD_s101.pt", heads),
            "vs_NOOV_s101": delta_cosine_f64(dp500, ck_root / "gemma4_e2b_it_protected_broad/delta_PROTECTED_BROAD_NOOV_s101.pt", heads),
            "vs_BROAD_s101": delta_cosine_f64(dp500, ck_root / "gemma4_e2b_it_g2_step2_v0935/delta_BROAD_s101.pt", heads),
            "vs_TESTC_KFAC_s101": delta_cosine_f64(dp500, ck_root / "gemma4_e2b_it_testc_kfac/delta_TESTC_KFAC_s101.pt", heads),
        }
        extras = {
            "four_way_s101_summary": {
                "heldout_note": "BROAD_9600 trains func_arg_binding/entity_in_box/list_indexing/dict_lookup; alias_chain:A/B are the strictly held-out bars.",
                "PB_s101_acA_acB_W8": [pb_e["c2:alias_chain:A"]["acc"], pb_e["c2:alias_chain:B"]["acc"], round(v0935.compute_aggregates(pb_e)["WEAK_8"], 5)],
                "NOOV_s101_acA_acB_W8": [nv_e["c2:alias_chain:A"]["acc"], nv_e["c2:alias_chain:B"]["acc"], round(v0935.compute_aggregates(nv_e)["WEAK_8"], 5)],
                "NOOV_RENORM_s101_acA_acB_W8": [sc_p["c2:alias_chain:A"]["acc"], sc_p["c2:alias_chain:B"]["acc"], gs500["aggregates_by_form"]["primary"]["WEAK_8"]["mean"]],
                "BROAD_s101_acA_acB_W8": [br_g["c2:alias_chain:A"]["seeds"][0], br_g["c2:alias_chain:B"]["seeds"][0], s2_rep["group_summaries"]["BROAD"]["aggregates_by_form"]["primary"]["WEAK_8"]["seeds"][0]],
                "kept_4_guard_cells": {c: {"unt": unt_pri[c]["acc"], "PB": pb_e[c]["acc"], "NOOV": nv_e[c]["acc"], "RENORM": sc_p[c]["acc"]} for c in sorted(kept_set)},
            },
            "dropped_10_cells_gap_closure": drop_tbl,
            "delta_cosines_f64": cosines,
        }
    elif is_noassign:
        pb_e = json.loads((ck_root / "gemma4_e2b_it_protected_broad/eval_PROTECTED_BROAD_s101.json").read_text(encoding="utf-8"))["forms"]["primary"]
        nv_e = json.loads((ck_root / "gemma4_e2b_it_protected_broad/eval_PROTECTED_BROAD_NOOV_s101.json").read_text(encoding="utf-8"))["forms"]["primary"]
        nr_e = json.loads((ck_root / "gemma4_e2b_it_noov_renorm_s101/eval_NOOV_RENORM_s101.json").read_text(encoding="utf-8"))["forms"]["primary"]
        br_g = s2_rep["group_summaries"]["BROAD"]["cell_means_primary"]
        pb_ac_a = float(pb_e["c2:alias_chain:A"]["acc"])
        pb_ac_b = float(pb_e["c2:alias_chain:B"]["acc"])
        pb_py_nr = float(pb_e["s3a:python_assign_not_recent"]["acc"])
        verdict = score_referee_noassign(
            sc_p["c2:alias_chain:A"]["acc"], sc_p["c2:alias_chain:B"]["acc"],
            sc_p["s3a:python_assign_not_recent"]["acc"], list(cb500["distinct_missed_labels"]),
            pb_ac_a, pb_ac_b, pb_py_nr,
        )
        pb_w8 = float(pb_rep["group_summaries"]["PROTECTED_BROAD"]["aggregates_by_form"]["primary"]["WEAK_8"]["seeds"][0])
        br_w8 = float(s2_rep["group_summaries"]["BROAD"]["aggregates_by_form"]["primary"]["WEAK_8"]["seeds"][0])
        cosines = {
            "vs_PROTECTED_BROAD_s101": delta_cosine_f64(dp500, ck_root / "gemma4_e2b_it_protected_broad/delta_PROTECTED_BROAD_s101.pt", heads),
            "vs_NOOV_RENORM_s101": delta_cosine_f64(dp500, ck_root / "gemma4_e2b_it_noov_renorm_s101/delta_NOOV_RENORM_s101.pt", heads),
            "vs_NOOV_s101": delta_cosine_f64(dp500, ck_root / "gemma4_e2b_it_protected_broad/delta_PROTECTED_BROAD_NOOV_s101.pt", heads),
            "vs_BROAD_s101": delta_cosine_f64(dp500, ck_root / "gemma4_e2b_it_g2_step2_v0935/delta_BROAD_s101.pt", heads),
            "vs_TESTC_KFAC_s101": delta_cosine_f64(dp500, ck_root / "gemma4_e2b_it_testc_kfac/delta_TESTC_KFAC_s101.pt", heads),
        }
        cell_cmp = {}
        for c in ("c2:alias_chain:A", "c2:alias_chain:B", "s3a:python_assign_not_recent", "s3a:python_assign_recent", "s3a:prose_ledger_not_recent", "scope_V1:py_nocmt", "scope_V2:py_nocmt", "scope_V1:prose", "scope_V1:py_cmt", "c2:compute_inc:A", "c2:func_arg_binding:B", "c2:entity_in_box:B", "c2:var_shadowing:A", "c2:var_shadowing:B", "c2:pronoun_reference:A", "c2:pronoun_reference:B"):
            cell_cmp[c] = {
                "untouched": float(unt_pri[c]["acc"]),
                "PB_s101_14cell": float(pb_e[c]["acc"]),
                "NOASSIGN_RENORM_s101_12cell": float(sc_p[c]["acc"]),
                "NOOV_RENORM_s101_4cell": float(nr_e[c]["acc"]),
                "NOOV_s101_4cell_unrenorm": float(nv_e[c]["acc"]),
                "BROAD_s101_unprot": float(br_g[c]["seeds"][0]),
            }
        extras = {
            "five_way_s101_summary": {
                "heldout_note": "BROAD_9600 trains func_arg_binding/entity_in_box/list_indexing/dict_lookup; alias_chain:A/B are strictly held-out.",
                "PB_s101_acA_acB_W8": [pb_ac_a, pb_ac_b, pb_w8],
                "NOASSIGN_RENORM_s101_acA_acB_W8": [sc_p["c2:alias_chain:A"]["acc"], sc_p["c2:alias_chain:B"]["acc"], gs500["aggregates_by_form"]["primary"]["WEAK_8"]["mean"]],
                "NOOV_RENORM_s101_acA_acB_W8": [float(nr_e["c2:alias_chain:A"]["acc"]), float(nr_e["c2:alias_chain:B"]["acc"]), 0.672656],
                "NOOV_s101_acA_acB_W8": [float(nv_e["c2:alias_chain:A"]["acc"]), float(nv_e["c2:alias_chain:B"]["acc"]), 0.70703],
                "BROAD_s101_acA_acB_W8": [float(br_g["c2:alias_chain:A"]["seeds"][0]), float(br_g["c2:alias_chain:B"]["seeds"][0]), br_w8],
                "frac_of_PB_to_NOOV_RENORM_acA_drop": round((pb_ac_a - sc_p["c2:alias_chain:A"]["acc"]) / max(1e-9, pb_ac_a - float(nr_e["c2:alias_chain:A"]["acc"])), 4),
                "frac_of_PB_to_NOOV_RENORM_acB_drop": round((pb_ac_b - sc_p["c2:alias_chain:B"]["acc"]) / max(1e-9, pb_ac_b - float(nr_e["c2:alias_chain:B"]["acc"])), 4),
            },
            "key_cells_comparison_s101_primary": cell_cmp,
            "delta_cosines_f64": cosines,
            "chat50_fp32_l15_tail_primary": chat50_fp32_out,
        }
    elif is_nocompute:
        pb_e = json.loads((ck_root / "gemma4_e2b_it_protected_broad/eval_PROTECTED_BROAD_s101.json").read_text(encoding="utf-8"))["forms"]["primary"]
        nv_e = json.loads((ck_root / "gemma4_e2b_it_protected_broad/eval_PROTECTED_BROAD_NOOV_s101.json").read_text(encoding="utf-8"))["forms"]["primary"]
        nr_e = json.loads((ck_root / "gemma4_e2b_it_noov_renorm_s101/eval_NOOV_RENORM_s101.json").read_text(encoding="utf-8"))["forms"]["primary"]
        na_e = json.loads((ck_root / "gemma4_e2b_it_noassign_renorm_s101/eval_NOASSIGN_RENORM_s101.json").read_text(encoding="utf-8"))["forms"]["primary"]
        br_g = s2_rep["group_summaries"]["BROAD"]["cell_means_primary"]
        pb_ac_a = float(pb_e["c2:alias_chain:A"]["acc"])
        pb_ac_b = float(pb_e["c2:alias_chain:B"]["acc"])
        pb_ac_a_7 = dict(pb_rep["heldout_alias_chain_7class_primary"]["c2:alias_chain:A"]["PROTECTED_BROAD"]["per_seed_frac_all"]["s101"])
        obs_ac_a_7 = dict(ac_bd["c2:alias_chain:A"][gn])
        assert abs(float(pb_ac_a_7["c1_correct_chain_end"]) - pb_ac_a) < 1e-6
        verdict = score_referee_nocompute(
            sc_p["c2:alias_chain:A"]["acc"], sc_p["c2:alias_chain:B"]["acc"],
            list(cb500["distinct_missed_labels"]), obs_ac_a_7,
            pb_ac_a, pb_ac_b, pb_ac_a_7,
        )
        pb_w8 = float(pb_rep["group_summaries"]["PROTECTED_BROAD"]["aggregates_by_form"]["primary"]["WEAK_8"]["seeds"][0])
        br_w8 = float(s2_rep["group_summaries"]["BROAD"]["aggregates_by_form"]["primary"]["WEAK_8"]["seeds"][0])
        cosines = {
            "vs_PROTECTED_BROAD_s101": delta_cosine_f64(dp500, ck_root / "gemma4_e2b_it_protected_broad/delta_PROTECTED_BROAD_s101.pt", heads),
            "vs_NOASSIGN_RENORM_s101": delta_cosine_f64(dp500, ck_root / "gemma4_e2b_it_noassign_renorm_s101/delta_NOASSIGN_RENORM_s101.pt", heads),
            "vs_NOOV_RENORM_s101": delta_cosine_f64(dp500, ck_root / "gemma4_e2b_it_noov_renorm_s101/delta_NOOV_RENORM_s101.pt", heads),
            "vs_NOOV_s101": delta_cosine_f64(dp500, ck_root / "gemma4_e2b_it_protected_broad/delta_PROTECTED_BROAD_NOOV_s101.pt", heads),
            "vs_BROAD_s101": delta_cosine_f64(dp500, ck_root / "gemma4_e2b_it_g2_step2_v0935/delta_BROAD_s101.pt", heads),
            "vs_TESTC_KFAC_s101": delta_cosine_f64(dp500, ck_root / "gemma4_e2b_it_testc_kfac/delta_TESTC_KFAC_s101.pt", heads),
        }
        cell_cmp = {}
        for c in (
            "c2:alias_chain:A", "c2:alias_chain:B",
            "c2:compute_inc:A", "c2:compute_inc:A2", "c2:compute_inc:A3", "c2:compute_inc:B",
            "s3a:python_assign_not_recent", "s3a:python_assign_recent", "s3a:prose_ledger_not_recent",
            "scope_V1:py_nocmt", "scope_V2:py_nocmt", "scope_V1:prose", "scope_V1:py_cmt",
            "c2:func_arg_binding:B", "c2:entity_in_box:B",
            "c2:var_shadowing:A", "c2:var_shadowing:B", "c2:pronoun_reference:A", "c2:pronoun_reference:B",
        ):
            cell_cmp[c] = {
                "untouched": float(unt_pri[c]["acc"]),
                "PB_s101_14cell": float(pb_e[c]["acc"]),
                "NOCOMPUTE_RENORM_s101_10cell": float(sc_p[c]["acc"]),
                "NOASSIGN_RENORM_s101_12cell": float(na_e[c]["acc"]),
                "NOOV_RENORM_s101_4cell": float(nr_e[c]["acc"]),
                "NOOV_s101_4cell_unrenorm": float(nv_e[c]["acc"]),
                "BROAD_s101_unprot": float(br_g[c]["seeds"][0]),
            }
        extras = {
            "six_way_s101_summary": {
                "heldout_note": "BROAD_9600 trains func_arg_binding/entity_in_box/list_indexing/dict_lookup; alias_chain:A/B are strictly held-out.",
                "PB_s101_acA_acB_W8": [pb_ac_a, pb_ac_b, pb_w8],
                "NOCOMPUTE_RENORM_s101_acA_acB_W8": [sc_p["c2:alias_chain:A"]["acc"], sc_p["c2:alias_chain:B"]["acc"], gs500["aggregates_by_form"]["primary"]["WEAK_8"]["mean"]],
                "NOASSIGN_RENORM_s101_acA_acB_W8": [float(na_e["c2:alias_chain:A"]["acc"]), float(na_e["c2:alias_chain:B"]["acc"]), 0.698438],
                "NOOV_RENORM_s101_acA_acB_W8": [float(nr_e["c2:alias_chain:A"]["acc"]), float(nr_e["c2:alias_chain:B"]["acc"]), 0.672656],
                "NOOV_s101_acA_acB_W8": [float(nv_e["c2:alias_chain:A"]["acc"]), float(nv_e["c2:alias_chain:B"]["acc"]), 0.70703],
                "BROAD_s101_acA_acB_W8": [float(br_g["c2:alias_chain:A"]["seeds"][0]), float(br_g["c2:alias_chain:B"]["seeds"][0]), br_w8],
                "note_do_not_over_attribute_shares": "Exploratory 1-seed s101 comparison; report raw drops alongside PB 3-seed range (ac:A 0.575-0.613, ac:B 0.719-0.725).",
            },
            "pb_s101_alias_chain_A_7class_primary": pb_ac_a_7,
            "key_cells_comparison_s101_primary": cell_cmp,
            "delta_cosines_f64": cosines,
            "chat50_fp32_l15_tail_primary": chat50_fp32_out,
        }
    elif is_item_n:
        pb_e = json.loads((ck_root / "gemma4_e2b_it_protected_broad/eval_PROTECTED_BROAD_s101.json").read_text(encoding="utf-8"))["forms"]["primary"]
        na_e = json.loads((ck_root / "gemma4_e2b_it_noassign_renorm_s101/eval_NOASSIGN_RENORM_s101.json").read_text(encoding="utf-8"))["forms"]["primary"]
        nc_e = json.loads((ck_root / "gemma4_e2b_it_nocompute_renorm_s101/eval_NOCOMPUTE_RENORM_s101.json").read_text(encoding="utf-8"))["forms"]["primary"]
        nr_e = json.loads((ck_root / "gemma4_e2b_it_noov_renorm_s101/eval_NOOV_RENORM_s101.json").read_text(encoding="utf-8"))["forms"]["primary"]
        br_g = s2_rep["group_summaries"]["BROAD"]["cell_means_primary"]
        pb_ac_a = float(pb_e["c2:alias_chain:A"]["acc"])
        pb_ac_b = float(pb_e["c2:alias_chain:B"]["acc"])
        pb_ac_a_7 = dict(pb_rep["heldout_alias_chain_7class_primary"]["c2:alias_chain:A"]["PROTECTED_BROAD"]["per_seed_frac_all"]["s101"])
        pb_ac_b_7 = dict(pb_rep["heldout_alias_chain_7class_primary"]["c2:alias_chain:B"]["PROTECTED_BROAD"]["per_seed_frac_all"]["s101"])
        obs_ac_a_7 = dict(ac_bd["c2:alias_chain:A"][gn])
        obs_ac_b_7 = dict(ac_bd["c2:alias_chain:B"][gn])
        if is_novarshadow:
            verdict = score_referee_novarshadow(
                sc_p["c2:alias_chain:A"]["acc"], sc_p["c2:alias_chain:B"]["acc"],
                list(cb500["distinct_missed_labels"]), pb_ac_a, pb_ac_b,
            )
        else:
            verdict = score_referee_noprose(
                sc_p["c2:alias_chain:A"]["acc"], sc_p["c2:alias_chain:B"]["acc"],
                list(cb500["distinct_missed_labels"]), obs_ac_a_7, obs_ac_b_7,
                pb_ac_a, pb_ac_b, pb_ac_a_7, pb_ac_b_7,
            )
        cosines = {
            "vs_PROTECTED_BROAD_s101": delta_cosine_f64(dp500, ck_root / "gemma4_e2b_it_protected_broad/delta_PROTECTED_BROAD_s101.pt", heads),
            "vs_NOASSIGN_RENORM_s101": delta_cosine_f64(dp500, ck_root / "gemma4_e2b_it_noassign_renorm_s101/delta_NOASSIGN_RENORM_s101.pt", heads),
            "vs_NOCOMPUTE_RENORM_s101": delta_cosine_f64(dp500, ck_root / "gemma4_e2b_it_nocompute_renorm_s101/delta_NOCOMPUTE_RENORM_s101.pt", heads),
            "vs_NOOV_RENORM_s101": delta_cosine_f64(dp500, ck_root / "gemma4_e2b_it_noov_renorm_s101/delta_NOOV_RENORM_s101.pt", heads),
            "vs_BROAD_s101": delta_cosine_f64(dp500, ck_root / "gemma4_e2b_it_g2_step2_v0935/delta_BROAD_s101.pt", heads),
        }
        cell_cmp = {}
        for c in (
            "c2:alias_chain:A", "c2:alias_chain:B",
            "c2:var_shadowing:A", "c2:var_shadowing:B",
            "s3a:prose_ledger_not_recent", "s3a:prose_ledger_recent",
            "s3a:python_assign_not_recent", "s3a:python_assign_recent",
            "c2:compute_inc:A", "c2:compute_inc:B",
            "scope_V1:py_nocmt", "scope_V1:prose", "scope_V1:py_cmt",
            "c2:func_arg_binding:B", "c2:entity_in_box:B", "c2:pronoun_reference:A", "c2:pronoun_reference:B",
        ):
            cell_cmp[c] = {
                "untouched": float(unt_pri[c]["acc"]),
                "PB_s101_14cell": float(pb_e[c]["acc"]),
                f"{gn}_12cell": float(sc_p[c]["acc"]),
                "NOASSIGN_12cell": float(na_e[c]["acc"]),
                "NOCOMPUTE_10cell": float(nc_e[c]["acc"]),
                "NOOV_4cell": float(nr_e[c]["acc"]),
                "BROAD_unprot": float(br_g[c]["seeds"][0]),
            }
        extras = {
            "item_n_arm": "N1" if is_novarshadow else "N2",
            "item_j_mixed_fixed_b2iv_pct_mid": 32.4 if is_novarshadow else 97.3,
            "pb_s101_acA_acB": [pb_ac_a, pb_ac_b],
            "pb_s101_alias_chain_A_7class_primary": pb_ac_a_7,
            "pb_s101_alias_chain_B_7class_primary": pb_ac_b_7,
            "obs_acA_acB_W8": [sc_p["c2:alias_chain:A"]["acc"], sc_p["c2:alias_chain:B"]["acc"], gs500["aggregates_by_form"]["primary"]["WEAK_8"]["mean"]],
            "c3_deltas_vs_pb_s101": {
                "acA": round(float(obs_ac_a_7["c3_prior_literal_intermediate_name_first_lit"]) - float(pb_ac_a_7["c3_prior_literal_intermediate_name_first_lit"]), 6),
                "acB": round(float(obs_ac_b_7["c3_prior_literal_intermediate_name_first_lit"]) - float(pb_ac_b_7["c3_prior_literal_intermediate_name_first_lit"]), 6),
            },
            "key_cells_comparison_s101_primary": cell_cmp,
            "delta_cosines_f64": cosines,
            "chat50_fp32_l15_tail_primary": chat50_fp32_out,
        }
    else:
        gt = sh_rep["group_summaries_step500"]["S_HEAD_TOP3"]["cell_means_primary"]
        top3_s101_t2 = 0.5 * (float(gt["s3a:table_rows_not_recent"]["seeds"][0]) + float(gt["s3a:table_rows_recent"]["seeds"][0]))
        verdict = score_referee_top3_noscope(
            sc_p["scope_V1:py_nocmt"]["acc"], sc_p["c2:alias_chain:A"]["acc"], sc_p["c2:alias_chain:B"]["acc"],
            gs500["table_rows_2_primary"], float(unt_pri["c2:alias_chain:A"]["acc"]), float(unt_pri["c2:alias_chain:B"]["acc"]), top3_s101_t2,
        )
        cosines = {
            "vs_S_HEAD_TOP3_s101": delta_cosine_f64(dp500, ck_root / "gemma4_e2b_it_shead_arm/delta_S_HEAD_TOP3_s101.pt", heads),
            "vs_NOPEN_TOP3_s101": delta_cosine_f64(dp500, ck_root / "gemma4_e2b_it_nopen_top3_s101/delta_NOPEN_TOP3_s101.pt", heads),
        }
        extras = {
            "scope_cells_comparison_s101_primary": {
                c: {"untouched": unt_pri[c]["acc"], "TOP3_s101_14cell": float(gt[c]["seeds"][0]), "TOP3_NOSCOPE_12cell_renorm": sc_p[c]["acc"]}
                for c in ("scope_V1:py_nocmt", "scope_V2:py_nocmt", "scope_V1:prose", "scope_V1:py_cmt", "s3a:table_rows_not_recent", "s3a:table_rows_recent", "s3a:python_assign_not_recent", "c2:alias_chain:A", "c2:alias_chain:B", "c2:func_arg_binding:A", "c2:func_arg_binding:B", "c2:var_shadowing:A", "c2:var_shadowing:B")
            },
            "delta_cosines_f64": cosines,
        }
    del tc_rep, pb_rep

    elapsed = round(time.time() - t0, 2)
    report = {
        "status": "OK",
        "experiment": arm_key,
        "group_name": gn,
        "authority_ref": "AUTHOR'S NOTE 2026-12-07 19:20 PT item D" if is_noov else ("AUTHOR'S NOTE 2026-12-07 21:53 PT item H" if is_noassign else ("AUTHOR'S NOTE 2026-12-07 22:16 PT item I" if is_nocompute else ("AUTHOR'S NOTE 2026-12-08 07:49 PT item N1" if is_novarshadow else ("AUTHOR'S NOTE 2026-12-08 07:49 PT item N2" if is_noprose else "AUTHOR'S NOTE 2026-12-07 21:02 PT item B")))),
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "open_book_disclaimer": "Exploratory open-book scores only (1 seed; 0 paper/ diffs; not a coding benchmark).",
        "zero_text_stored": True,
        "frozen_config": {"mix": mix_name, "mix_ids_sha256": tr_ids_sha, "rng_seed": rng_seed, "mu": FROZEN_MU, "steps": FROZEN_STEPS, "early_step": EARLY_STEP, "lambda_kl": 0.0, "n_params": 1966080, "boot_seed": boot_seed},
        "wt2_baselines": {"with_bos_untouched": round(u_wt2_bos, 6), "without_bos_untouched_descriptive": round(u_wt2_raw, 6)},
        "upstream_hashes": {"step2": EXPECTED_STEP2_SHA, "testc": EXPECTED_TESTC_SHA, "pb": EXPECTED_PB_SHA, "shead_arm": EXPECTED_SHEAD_ARM_SHA, "nopen_top3": EXPECTED_NOPEN_TOP3_SHA, "kfac_renorm": kfac_sha, "pool_hashes": pool_hashes},
        "kfac_renorm_meta": kfac_meta,
        "kfac_psd_audit": psd_audit,
        "verdict_and_referee_scorecard": verdict,
        "arm_specific_readouts": extras,
        "step_100_summary": sum100,
        "step_500_group_summary": gs500,
        "step_500_cost_bars": cb500,
        "step_500_alias_chain_7class_primary": ac_bd,
        "step_500_heldout_paired_boot_primary": ho_boot,
        "eager_alias_chain_line_delta_alpha_s500": eager_da,
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": elapsed,
        "script_sha256": old_s2.sha256_file(Path(__file__).resolve()),
    }
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    old_s2.atomic_write_json(rep_path, report)
    rsha = old_s2.sha256_file(rep_path)
    print(f"[DONE {gn}] {rep_path.name} ({rep_path.stat().st_size} B, SHA={rsha}) in {elapsed:.1f}s | post_vram={resid_mb} MB", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Renormalized X_struct pool s101 controls (NOOV_RENORM & TOP3_NOSCOPE_POOL).")
    ap.add_argument("--mode", choices=("self_test", "run", "kfac_parity_only"), required=True)
    ap.add_argument("--arm", choices=("noov_renorm_s101", "top3_noscope_pool_s101", "noassign_renorm_s101", "nocompute_renorm_s101", "novarshadow_renorm_s101", "noprose_renorm_s101"), default="noov_renorm_s101")
    ap.add_argument("--report-path", default="")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
