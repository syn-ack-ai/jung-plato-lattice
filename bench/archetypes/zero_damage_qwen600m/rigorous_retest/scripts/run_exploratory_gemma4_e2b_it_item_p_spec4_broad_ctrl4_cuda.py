#!/usr/bin/env python3
"""AUTHOR'S NOTE 2026-12-08 08:46 PT: Item P — P1 SPEC4_BROAD & P2 CTRL4_POST19 (3 seeds each).

Standalone runner (leaves Item M e4acc435, UNION6_BROAD, shead_followups 1dd3cc19, and chat50
companion 5d469b45 strictly untouched). Keeps ALL 14 X_struct cells in every build (09:03 PT).

Frozen shared recipe:
  - Model     : google/gemma-4-E2B-it@4adf15748de9e1a0097b6274cee9c15836c41c37
  - Edits     : Q-row deltas ONLY (asserted 0 o_proj keys on every step-100 & step-500 delta)
  - Penalty   : mu = 2000.0 strictly SUMMED across the 4 heads (never averaged), lambda_kl = 0.0
  - Steps     : 500 steps (plus step-100 snapshot saved & evaluated per seed), seeds 101, 102, 103
  - K-FAC     : SEED_SH_KFAC_MC = 20262641, M = 2 MC draws, all 14 X_struct cells (1,120 items)
                + fluency = 3,168 positions total.
                * P1 loads cached shead_kfac_ext_L15_18_20_21_24_27_29.pt (SHA 93e324f1).
                * P2 loads 93e324f1 for L20/L24 and collects L22H3 under identical exact draw
                  SEED_SH_KFAC_MC=20262641 (start_layer=15), asserting max_rel_diff <= 1e-5 on
                  L15/L18/L20/L24 A and 15:1/18:7/20:3/24:3/24:7 G against 93e324f1.
  - Chat cost : PRIMARY IEEE fp32 L15-tail chat50 KL (89851fa protocol, allow_tf32=False),
                ZERO_CONTROL == 0.0 & S_HEAD_TOP3 s101 exact parity (7.41201968e-05),
                plus post-hoc zeroed per-head solos & additivity ratio across all 3 seeds
                ("consistent with load-sharing", never "the mechanism is").
                Legacy bf16 chat50 KL < 1e-3 is RETIRED and logged only for schema continuity.

Two arms (--arm):
  - p1_spec4_broad  : L24H7, L24H3, L20H3, L18H7 (2,359,296 weights = 0.60x UNION6_BROAD)
                      on BROAD_9600 (SHA db2b515d..., rng_seed = SEED_TRAIN_BASE_BROAD + s),
                      UNION6_BROAD (b458bca) recipe; all 14 X_struct cells (0 overlap verified).
                      Fair comparison with UNION6_BROAD on training mix.
  - p2_ctrl4_post19 : L24H7, L24H3, L20H3, <top L20..23 sliding head excl L20H3 from 6986d01>
                      = L22H3 (unanimous #1 in both S_freq [2614.01, #11/160] & S_unif
                      [2614.22, #11/160] in 6986d01, whose top-3 are L24H7, L19H4, L18H7;
                      6acc54fd omitted per 08:46 PT correction). 2,359,296 weights — EXACT
                      weight match to M2_SPEC4. c67f00ed mix (8,000 items, rng_seed =
                      SEED_TRAIN_BASE_NC + s), exact Item M recipe, all 14 X_struct cells.

Disjoint seeds strictly inside 20262790..20262799 (08:46 PT):
  - SEED_P1_BOOT       = 20262790
  - SEED_P1_VS_U6_BOOT = 20262791
  - SEED_P2_BOOT       = 20262792
  - SEED_P2_VS_M2_BOOT = 20262793
  - SEED_P2_VS_M1_BOOT = 20262794

Labels (3-seed means, 08:46 PT):
  - P1: BROAD_BUILD_OK if 0 missed cost bars AND WEAK-8 >= 0.95 AND fp32 chat50 KL <= 4.0e-5
        AND alias_chain:B raw drop < 0.05 vs untouched (0.7625); else NOT_BROAD_BUILD_OK.
  - P2: PRE19_SUPPORTED if tables <= M2 - 0.20; ANY_FOURTH_HEAD if |tables - M2| <= 0.10;
        else MIXED. (Evaluated vs exact M2 0.74479 and cross-checked vs rounded 0.745.)

Blind 08:46 PT referee predictions:
  - P1 (5 checks): WEAK-8 >= 0.95; fab:B >= 0.98; ac:B >= 0.74; ac:A < 0.65; fp32 KL <= 4.0e-5.
  - P2 (1 check, low conf): PRE19_SUPPORTED.

Exploratory open-book capability run only (0 paper/ diffs; zero raw prompt/reply text stored).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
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
import run_exploratory_gemma4_e2b_it_chat50_fp32_cuda as c50_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step0_loop_cuda as s0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_gradnorm_top3_chat50_fp32_cuda as gnfp_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_m_swap3_spec4_cuda as itm_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_shead_arm_cuda as sha_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_shead_followups_cuda as fu_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_step0b_and_m2b_qnear_cuda as s0b_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_step4_m4_testa_cuda as s4_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testb_replay_fisher_cuda as tb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testc_kfac_cuda as tc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testd_d0_curvature_cuda as d0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_wt2_pos_split_and_boot_cuda as qc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
PAD_ID = int(g1_mod.PAD_ID)
BOS_ID = int(g1_mod.BOS_ID)
EVAL_SCHEMA_VERSION = "gemma4_e2b_it_item_p_v1"

FROZEN_MU = 2000.0
FROZEN_STEPS = 500
EARLY_STEP = 100
MC_SAMPLES = 2
SEEDS_3: tuple[int, int, int] = (101, 102, 103)
KFAC_MC_SEED = int(sha_mod.SEED_SH_KFAC_MC)  # 20262641
COMMON_FP32_START_LAYER = 15

TABLE_2_CELLS: tuple[str, str] = ("s3a:table_rows_not_recent", "s3a:table_rows_recent")
HELDOUT_4: tuple[str, ...] = fu_mod.HELDOUT_4
HALF_BARS: dict[str, float] = fu_mod.HALF_BARS

# Disjoint seeds strictly inside 20262790..20262799 (AUTHOR'S NOTE 2026-12-08 08:46 PT)
SEED_P1_BOOT = 20262790
SEED_P1_VS_U6_BOOT = 20262791
SEED_P2_BOOT = 20262792
SEED_P2_VS_M2_BOOT = 20262793
SEED_P2_VS_M1_BOOT = 20262794

SPEC4_HEADS: tuple[tuple[int, int], ...] = ((24, 7), (24, 3), (20, 3), (18, 7))
SWAP3_HEADS: tuple[tuple[int, int], ...] = ((24, 7), (24, 3), (20, 3))
CTRL4_HEADS: tuple[tuple[int, int], ...] = ((24, 7), (24, 3), (20, 3), (22, 3))
GRADNORM_HEADS: tuple[tuple[int, int], ...] = ((24, 7), (20, 3), (18, 7))
EXPECTED_4HEAD_PARAMS = 2359296  # (512 + 512 + 256 + 256) * 1536

TOP3_FP32_KL_S101_89851FA = 7.41201968e-05
TOP3_FP32_KL_MEAN_EXACT = 7.60992318e-05
M2_TBL2_NOTE_ROUNDED = 0.745

# Frozen upstream SHAs (verified before any GPU work)
EXPECTED_ITEM_M_SCRIPT_SHA = "e4acc435386262562e640a7cbd1022eea8be6db9dca8c8b36da801ad1b95ba4b"
EXPECTED_FU_SCRIPT_SHA = "1dd3cc19716b138e30ca42b42b99d80b42dd5d6f36287a24876f1f5f2fe7863e"
EXPECTED_GNFP_SCRIPT_SHA = "5d469b45e96196501e49f8af6b6805240b182ca467609009735966b5db0e008e"
EXPECTED_KFAC_EXT_SHA = "93e324f126fcb9cb4b2b5a56b63c81f55176dd09aca75e54422af774d3910fab"
EXPECTED_LABELFREE_6986D01_SHA = "28cfb7a17099ad15059dd1221e978cd01ca8a19d2bf60df9714f9279a04f8b1d"
EXPECTED_BROAD_MIX_SHA = "db2b515d6bba012c9dda29051da7ad60f90f9aa864d5d1290b6dfa612296cb2b"
EXPECTED_XSTRUCT_FULL_SHA = fu_mod.EXPECTED_XSTRUCT_FULL_SHA
EXPECTED_WT2_FISH_SHA = fu_mod.EXPECTED_WT2_FISH_SHA
EXPECTED_CHAT_FISH_SHA = fu_mod.EXPECTED_CHAT_FISH_SHA
EXPECTED_U6B_REP_SHA = "0ad7ba2824814cd2f7ead46f66c2fa03ebb67687527959117f06d00b95527fba"
EXPECTED_M1_REP_SHA = "c69642dd277679b29ab670c3bf391ecd6305c86a1dca26eef6d69662ece2004a"
EXPECTED_M2_REP_SHA = "98b83dab5eb424dea8ca255385386278fa9159dc28b79e22b2cd6dd8c09901f0"
EXPECTED_CHAT50_FP32_SHA = "1e19f29f8bb208244218f0454eea84a9d0511b9b4326b2dd1ad7fe9ef34a64eb"

P2_KFAC_LAYERS: tuple[int, ...] = (15, 18, 20, 22, 24)
P2_KFAC_PARITY_HEADS: tuple[tuple[int, int], ...] = ((15, 1), (18, 7), (20, 3), (24, 3), (24, 7))
P2_KFAC_SAVE_HEADS: tuple[tuple[int, int], ...] = ((15, 1), (18, 7), (20, 3), (22, 3), (24, 3), (24, 7))

ARM_SPECS: dict[str, dict[str, Any]] = {
    "p1_spec4_broad": {
        "group_name": "P1_SPEC4_BROAD",
        "heads": SPEC4_HEADS,
        "fp32_touched_layers": (15, 18, 20, 24),
        "expected_n_params": EXPECTED_4HEAD_PARAMS,
        "mix_name": "BROAD_9600",
        "n_train_items": 9600,
        "boot_seed": SEED_P1_BOOT,
        "ckpt_subdir": "gemma4_e2b_it_item_p1_spec4_broad",
        "report_name": "exploratory_gemma4_e2b_it_item_p1_spec4_broad_report.json",
        "param_note": (
            "2 full (512: L24H7, L24H3) + 2 sliding (256: L20H3, L18H7) = 2,359,296 Q-row weights "
            "(0.60x UNION6_BROAD's 3,932,160; fair mix comparison on BROAD_9600, all 14 X_struct cells)."
        ),
    },
    "p2_ctrl4_post19": {
        "group_name": "P2_CTRL4_POST19",
        "heads": CTRL4_HEADS,
        "fp32_touched_layers": (15, 20, 22, 24),
        "expected_n_params": EXPECTED_4HEAD_PARAMS,
        "mix_name": "c67f00ed",
        "n_train_items": 8000,
        "boot_seed": SEED_P2_BOOT,
        "ckpt_subdir": "gemma4_e2b_it_item_p2_ctrl4_post19",
        "report_name": "exploratory_gemma4_e2b_it_item_p2_ctrl4_post19_report.json",
        "param_note": (
            "2 full (512: L24H7, L24H3) + 2 sliding (256: L20H3, L22H3) = 2,359,296 Q-row weights "
            "(EXACT weight match to M2_SPEC4; replaces L18H7 with top L20..23 sliding head from 6986d01)."
        ),
    },
}


def default_v4_dir() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock"


def default_kfac_ext_path() -> Path:
    return fu_mod.default_ext_kfac_path()


def default_p2_kfac_path() -> Path:
    return Path.home() / "systemone/saved_livesync_ckpts/gemma4_e2b_it_item_p2_ctrl4_post19/shead_kfac_item_p2_L15_18_20_22_24.pt"


def select_p2_head_from_6986d01(lf_report: dict[str, Any]) -> dict[str, Any]:
    """Programmatically pick top sliding (head_dim=256) head in layers 20..23 excl SPEC4 from 6986d01."""
    top3_freq = [r["head"] for r in lf_report["top15_L_freq"][:3]]
    top3_unif = [r["head"] for r in lf_report["top15_L_unif"][:3]]
    assert top3_freq == ["L24H7", "L19H4", "L18H7"], f"Unexpected 6986d01 top3_freq: {top3_freq}"
    assert top3_unif == ["L24H7", "L19H4", "L18H7"], f"Unexpected 6986d01 top3_unif: {top3_unif}"

    heads_160 = list(lf_report["all_160_heads"])
    assert len(heads_160) == 160
    spec4_names = {f"L{l}H{h}" for l, h in SPEC4_HEADS}
    pool = [
        h for h in heads_160
        if 20 <= int(h["layer"]) <= 23
        and int(h["head_dim"]) == 256
        and str(h["type"]) == "sliding_attention"
        and str(h["head"]) not in spec4_names
    ]
    assert len(pool) == 31, f"Expected 31 L20..23 sliding heads excl L20H3, got {len(pool)}"

    by_freq = sorted(pool, key=lambda x: (-float(x["S_freq"]), str(x["head"])))
    by_unif = sorted(pool, key=lambda x: (-float(x["S_unif"]), str(x["head"])))
    by_shuf = sorted(pool, key=lambda x: (-float(x["S_shuf_e22679d"]), str(x["head"])))
    by_real = sorted(pool, key=lambda x: (-float(x["S_real"]), str(x["head"])))

    pick_freq = str(by_freq[0]["head"])
    pick_unif = str(by_unif[0]["head"])
    pick_shuf = str(by_shuf[0]["head"])
    assert pick_freq == pick_unif == pick_shuf == "L22H3", (pick_freq, pick_unif, pick_shuf)

    by_name = {str(h["head"]): h for h in heads_160}

    def _fmt(hn: str) -> dict[str, Any]:
        h = by_name[hn]
        return {
            "head": hn,
            "layer": int(h["layer"]),
            "h": int(h["h"]),
            "type": str(h["type"]),
            "head_dim": int(h["head_dim"]),
            "n_params": int(h["n_params"]),
            "S_freq": float(h["S_freq"]),
            "rank_S_freq": int(h["rank_S_freq"]),
            "S_unif": float(h["S_unif"]),
            "rank_S_unif": int(h["rank_S_unif"]),
            "S_shuf_e22679d": float(h["S_shuf_e22679d"]),
            "rank_S_shuf_e22679d": int(h["rank_S_shuf_e22679d"]),
            "S_real": float(h["S_real"]),
            "rank_S_real": int(h["rank_S_real"]),
            "grad_norm_sq_freq_fro2": float(h["numer_freq_fro2"]),
            "grad_norm_freq_fro": round(math.sqrt(float(h["numer_freq_fro2"])), 6),
            "rank_numer_freq": int(h["rank_numer_freq"]),
            "grad_norm_sq_unif_fro2": float(h["numer_unif_fro2"]),
            "grad_norm_unif_fro": round(math.sqrt(float(h["numer_unif_fro2"])), 6),
            "rank_numer_unif": int(h["rank_numer_unif"]),
            "grad_norm_sq_real_fro2": float(h["numer_real_fro2"]),
            "grad_norm_real_fro": round(math.sqrt(float(h["numer_real_fro2"])), 6),
            "rank_numer_real": int(h["rank_numer_real"]),
            "s_over_numer_freq": float(h["s_over_numer_freq"]),
            "s_over_numer_unif": float(h["s_over_numer_unif"]),
            "s_over_numer_real": float(h["s_over_numer_real"]),
            "denom_curv_trace_trG_trA": float(h["denom_curv_trace_trG_trA"]),
        }

    return {
        "source_commit": "6986d01",
        "source_file": "exploratory_gemma4_e2b_it_shead_labelfree_report.json",
        "source_sha256": EXPECTED_LABELFREE_6986D01_SHA,
        "omitted_per_0846pt_correction": "6acc54fd (offline penalty test, not a labelled ranking)",
        "verified_top3_L_freq": top3_freq,
        "verified_top3_L_unif": top3_unif,
        "n_eligible_L20_23_sliding_excl_spec4": len(pool),
        "selected_head": pick_freq,
        "selected_head_tuple": [int(by_name[pick_freq]["layer"]), int(by_name[pick_freq]["h"])],
        "unanimous_across_S_freq_S_unif_S_shuf": True,
        "note_labelled_S_real_top_L20_23": (
            f"{by_real[0]['head']} (S_real={by_real[0]['S_real']:.2f}, rank={by_real[0]['rank_S_real']}; "
            "not used per 08:46 PT pin to label-free 6986d01)"
        ),
        "side_by_side_selected_vs_L18H7": {
            "L22H3_selected": _fmt("L22H3"),
            "L18H7_replaced": _fmt("L18H7"),
            "ratios_L22H3_over_L18H7": {
                "S_freq": round(float(by_name["L22H3"]["S_freq"]) / float(by_name["L18H7"]["S_freq"]), 5),
                "S_unif": round(float(by_name["L22H3"]["S_unif"]) / float(by_name["L18H7"]["S_unif"]), 5),
                "S_real": round(float(by_name["L22H3"]["S_real"]) / float(by_name["L18H7"]["S_real"]), 5),
                "grad_norm_sq_real_fro2": round(float(by_name["L22H3"]["numer_real_fro2"]) / float(by_name["L18H7"]["numer_real_fro2"]), 5),
                "grad_norm_real_fro": round(math.sqrt(float(by_name["L22H3"]["numer_real_fro2"]) / float(by_name["L18H7"]["numer_real_fro2"])), 5),
                "grad_norm_sq_freq_fro2": round(float(by_name["L22H3"]["numer_freq_fro2"]) / float(by_name["L18H7"]["numer_freq_fro2"]), 5),
            },
        },
        "top5_L20_23_sliding_by_S_freq": [_fmt(str(x["head"])) for x in by_freq[:5]],
        "shared_base_heads": {hn: _fmt(hn) for hn in ("L24H7", "L24H3", "L20H3")},
    }


def classify_p1_label(
    n_missed_bars: int,
    weak8_mean: float,
    fp32_kl_mean: float,
    acb_raw_drop: float,
) -> dict[str, Any]:
    """Exact 08:46 PT P1 SPEC4_BROAD label rule."""
    c_bars = int(n_missed_bars) == 0
    c_w8 = float(weak8_mean) >= 0.95 - 1e-12
    c_kl = float(fp32_kl_mean) <= 4.0e-5 + 1e-15
    c_acb = float(acb_raw_drop) < 0.05 - 1e-12
    ok = bool(c_bars and c_w8 and c_kl and c_acb)
    return {
        "registered_label": "BROAD_BUILD_OK" if ok else "NOT_BROAD_BUILD_OK",
        "all_4_bars_met": ok,
        "bars": {
            "zero_missed_cost_bars": {"pass": c_bars, "observed": int(n_missed_bars), "bar": 0},
            "weak8_ge_0p95": {"pass": c_w8, "observed": round(float(weak8_mean), 6), "bar": 0.95},
            "fp32_chat50_kl_le_4p0e5": {"pass": c_kl, "observed": float(f"{fp32_kl_mean:.8e}"), "bar": 4.0e-5},
            "acB_raw_drop_lt_0p05_vs_unt": {"pass": c_acb, "observed": round(float(acb_raw_drop), 6), "bar": 0.05},
        },
    }


def score_referee_p1(
    weak8_mean: float,
    fab_b_mean: float,
    acb_mean: float,
    aca_mean: float,
    fp32_kl_mean: float,
) -> dict[str, Any]:
    """Blind 08:46 PT referee prediction for P1 SPEC4_BROAD (5 checks)."""
    c1 = float(weak8_mean) >= 0.95 - 1e-12
    c2 = float(fab_b_mean) >= 0.98 - 1e-12
    c3 = float(acb_mean) >= 0.74 - 1e-12
    c4 = float(aca_mean) < 0.65 - 1e-12
    c5 = float(fp32_kl_mean) <= 4.0e-5 + 1e-15
    checks = {
        "weak8_ge_0p95": {"match": bool(c1), "observed": round(float(weak8_mean), 6), "bar": 0.95},
        "fabB_trained_ge_0p98": {"match": bool(c2), "observed": round(float(fab_b_mean), 5), "bar": 0.98},
        "acB_heldout_ge_0p74": {"match": bool(c3), "observed": round(float(acb_mean), 5), "bar": 0.74},
        "acA_heldout_lt_0p65": {"match": bool(c4), "observed": round(float(aca_mean), 5), "bar": 0.65},
        "fp32_chat50_kl_le_4p0e5": {"match": bool(c5), "observed": float(f"{fp32_kl_mean:.8e}"), "bar": 4.0e-5},
    }
    nm = sum(1 for v in checks.values() if v["match"])
    return {
        "status": "BLIND_BEFORE_PREREG_AND_RUN",
        "authority": "AUTHOR'S NOTE 2026-12-08 08:46 PT Item P (P1 SPEC4_BROAD)",
        "n_matched": nm,
        "n_total": 5,
        "overall_match": nm == 5,
        "checks": checks,
    }


def classify_p2_label(tbl2_mean: float, m2_tbl2_exact: float) -> dict[str, Any]:
    """Exact 08:46 PT P2 CTRL4_POST19 label rule (checked vs exact M2 and rounded 0.745)."""
    def _lbl(val: float, ref: float) -> str:
        if val <= ref - 0.20 + 1e-12:
            return "PRE19_SUPPORTED"
        if abs(val - ref) <= 0.10 + 1e-12:
            return "ANY_FOURTH_HEAD"
        return "MIXED"

    lbl_exact = _lbl(float(tbl2_mean), float(m2_tbl2_exact))
    lbl_round = _lbl(float(tbl2_mean), M2_TBL2_NOTE_ROUNDED)
    return {
        "registered_label": lbl_exact,
        "label_vs_rounded_0p745_note": lbl_round,
        "exact_and_rounded_agree": lbl_exact == lbl_round,
        "observed_table_rows_2": round(float(tbl2_mean), 6),
        "m2_table_rows_2_exact": round(float(m2_tbl2_exact), 6),
        "diff_p2_minus_m2_exact": round(float(tbl2_mean) - float(m2_tbl2_exact), 6),
        "thresholds_exact": {
            "pre19_supported_le": round(float(m2_tbl2_exact) - 0.20, 6),
            "any_fourth_head_band": [round(float(m2_tbl2_exact) - 0.10, 6), round(float(m2_tbl2_exact) + 0.10, 6)],
        },
        "thresholds_rounded_0p745": {
            "pre19_supported_le": round(M2_TBL2_NOTE_ROUNDED - 0.20, 6),
            "any_fourth_head_band": [round(M2_TBL2_NOTE_ROUNDED - 0.10, 6), round(M2_TBL2_NOTE_ROUNDED + 0.10, 6)],
        },
    }


def score_referee_p2(label_info: dict[str, Any]) -> dict[str, Any]:
    """Blind 08:46 PT referee prediction for P2 CTRL4_POST19 (low confidence)."""
    obs = str(label_info["registered_label"])
    ok = obs == "PRE19_SUPPORTED"
    return {
        "status": "BLIND_BEFORE_PREREG_AND_RUN",
        "confidence": "low",
        "authority": "AUTHOR'S NOTE 2026-12-08 08:46 PT Item P (P2 CTRL4_POST19)",
        "n_matched": int(ok),
        "n_total": 1,
        "overall_match": ok,
        "checks": {
            "label_is_PRE19_SUPPORTED": {
                "match": ok,
                "observed": obs,
                "expected": "PRE19_SUPPORTED",
                "observed_table_rows_2": label_info["observed_table_rows_2"],
                "pre19_supported_le_exact": label_info["thresholds_exact"]["pre19_supported_le"],
            },
        },
    }


def mode_self_test() -> None:
    import torch

    # 1. Seed disjointness inside 20262790..20262799
    p_seeds = (SEED_P1_BOOT, SEED_P1_VS_U6_BOOT, SEED_P2_BOOT, SEED_P2_VS_M2_BOOT, SEED_P2_VS_M1_BOOT)
    assert len(set(p_seeds)) == 5 and all(20262790 <= x <= 20262799 for x in p_seeds), p_seeds
    assert KFAC_MC_SEED == 20262641

    # 2. Head parameter counts (exact 4-head 2,359,296 match!)
    def _n_params(hs: tuple[tuple[int, int], ...]) -> int:
        return sum((512 if l in (4, 9, 14, 19, 24, 29, 34) else 256) * 1536 for l, _ in hs)

    assert _n_params(SPEC4_HEADS) == EXPECTED_4HEAD_PARAMS
    assert _n_params(CTRL4_HEADS) == EXPECTED_4HEAD_PARAMS
    assert len(set(SPEC4_HEADS)) == 4 and len(set(CTRL4_HEADS)) == 4
    assert set(SPEC4_HEADS) - set(CTRL4_HEADS) == {(18, 7)}
    assert set(CTRL4_HEADS) - set(SPEC4_HEADS) == {(22, 3)}

    # 3. Label & blind referee scorer boundary unit checks
    assert classify_p1_label(0, 0.95, 4.0e-5, 0.0499)["registered_label"] == "BROAD_BUILD_OK"
    assert classify_p1_label(1, 0.96, 3.0e-5, 0.01)["registered_label"] == "NOT_BROAD_BUILD_OK"
    assert classify_p1_label(0, 0.9499, 3.0e-5, 0.01)["registered_label"] == "NOT_BROAD_BUILD_OK"
    assert classify_p1_label(0, 0.96, 4.01e-5, 0.01)["registered_label"] == "NOT_BROAD_BUILD_OK"
    assert classify_p1_label(0, 0.96, 3.0e-5, 0.05)["registered_label"] == "NOT_BROAD_BUILD_OK"
    r1_all = score_referee_p1(0.95, 0.98, 0.74, 0.649, 4.0e-5)
    assert r1_all["n_matched"] == 5 and r1_all["overall_match"] is True
    assert score_referee_p1(0.95, 0.98, 0.74, 0.65, 4.0e-5)["n_matched"] == 4

    assert classify_p2_label(0.54479, 0.74479)["registered_label"] == "PRE19_SUPPORTED"
    assert classify_p2_label(0.60, 0.74479)["registered_label"] == "MIXED"
    assert classify_p2_label(0.64479, 0.74479)["registered_label"] == "ANY_FOURTH_HEAD"
    assert classify_p2_label(0.84479, 0.74479)["registered_label"] == "ANY_FOURTH_HEAD"
    assert classify_p2_label(0.85, 0.74479)["registered_label"] == "MIXED"
    assert score_referee_p2(classify_p2_label(0.40, 0.74479))["overall_match"] is True
    assert score_referee_p2(classify_p2_label(0.60, 0.74479))["overall_match"] is False

    # 4. Upstream script, report, K-FAC, and 6986d01 programmatic selection checks
    v4 = default_v4_dir()
    assert old_s2.sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_item_m_swap3_spec4_cuda.py") == EXPECTED_ITEM_M_SCRIPT_SHA
    assert old_s2.sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_shead_followups_cuda.py") == EXPECTED_FU_SCRIPT_SHA
    assert old_s2.sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_gradnorm_top3_chat50_fp32_cuda.py") == EXPECTED_GNFP_SCRIPT_SHA
    assert old_s2.sha256_file(default_kfac_ext_path()) == EXPECTED_KFAC_EXT_SHA
    lf_p = v4 / "exploratory_gemma4_e2b_it_shead_labelfree_report.json"
    assert old_s2.sha256_file(lf_p) == EXPECTED_LABELFREE_6986D01_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_union6_broad_report.json") == EXPECTED_U6B_REP_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_item_m1_swap3_report.json") == EXPECTED_M1_REP_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_item_m2_spec4_report.json") == EXPECTED_M2_REP_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_chat50_fp32_report.json") == EXPECTED_CHAT50_FP32_SHA
    assert old_s2.sha256_file(v0935.default_chat50_path()) == v0935.EXPECTED_CHAT50_SHA

    lf_rep = json.loads(lf_p.read_text(encoding="utf-8"))
    sel = select_p2_head_from_6986d01(lf_rep)
    assert tuple(sel["selected_head_tuple"]) == (22, 3)

    # Verify live upstream JSON keys + comparison preds & checkpoints exist
    u6b = json.loads((v4 / "exploratory_gemma4_e2b_it_union6_broad_report.json").read_text(encoding="utf-8"))
    assert abs(float(u6b["chat50_fp32_l15_tail_primary"]["step_500_mean_kl_first32_full_vocab"]) - 4.39320212e-5) < 1e-11
    m2 = json.loads((v4 / "exploratory_gemma4_e2b_it_item_m2_spec4_report.json").read_text(encoding="utf-8"))
    assert abs(float(m2["step_500_group_summary"]["table_rows_2_primary"]) - 0.74479) < 1e-4
    assert abs(float(m2["chat50_fp32_primary"]["summary_3seed"]["mean_kl_first32_full_vocab_mean"]) - 2.74049666e-5) < 1e-11
    m1 = json.loads((v4 / "exploratory_gemma4_e2b_it_item_m1_swap3_report.json").read_text(encoding="utf-8"))
    assert abs(float(m1["step_500_group_summary"]["table_rows_2_primary"]) - 0.09271) < 1e-4
    assert abs(float(m1["chat50_fp32_primary"]["summary_3seed"]["mean_kl_first32_full_vocab_mean"]) - 3.34145e-5) < 1e-9

    ck_root = Path.home() / "systemone/saved_livesync_ckpts"
    assert (ck_root / "gemma4_e2b_it_shead_arm/delta_S_HEAD_TOP3_s101.pt").is_file()
    for s in SEEDS_3:
        assert (ck_root / f"gemma4_e2b_it_union6_broad/preds_UNION6_BROAD_s{s}_pri.npy").is_file()
        assert (ck_root / f"gemma4_e2b_it_union6_broad/delta_UNION6_BROAD_s{s}.pt").is_file()
        assert (ck_root / f"gemma4_e2b_it_item_m2_spec4/preds_M2_SPEC4_s{s}_pri.npy").is_file()
        assert (ck_root / f"gemma4_e2b_it_item_m2_spec4/delta_M2_SPEC4_s{s}.pt").is_file()
        assert (ck_root / f"gemma4_e2b_it_item_m1_swap3/preds_M1_SWAP3_s{s}_pri.npy").is_file()
        assert (ck_root / f"gemma4_e2b_it_item_m1_swap3/delta_M1_SWAP3_s{s}.pt").is_file()
    assert hasattr(v0935, "WEAK_8_CELLS") and len(v0935.WEAK_8_CELLS) == 8

    # 5. Live atomic_write_json & atomic_torch_save arg-order checks (path FIRST, payload SECOND!)
    with tempfile.TemporaryDirectory() as td:
        tp_j = Path(td) / "t.json"
        old_s2.atomic_write_json(tp_j, {"ok": True, "pick": sel["selected_head"]})
        assert json.loads(tp_j.read_text(encoding="utf-8"))["pick"] == "L22H3"
        tp_pt = Path(td) / "t.pt"
        old_s2.atomic_torch_save(tp_pt, {"x": torch.zeros(2)})
        assert torch.load(tp_pt, map_location="cpu", weights_only=True)["x"].shape == (2,)

    s22 = sel["side_by_side_selected_vs_L18H7"]["L22H3_selected"]
    s18 = sel["side_by_side_selected_vs_L18H7"]["L18H7_replaced"]
    print(
        f"SELF_TEST_OK: Item P (P1 SPEC4_BROAD + P2 CTRL4_POST19) | seeds={p_seeds} | "
        f"6986d01 pick=L22H3 (S_freq={s22['S_freq']:.2f} #{s22['rank_S_freq']}, S_unif={s22['S_unif']:.2f} #{s22['rank_S_unif']}, "
        f"||g||_real^2={s22['grad_norm_sq_real_fro2']:.3f} #{s22['rank_numer_real']}) vs "
        f"L18H7 (S_freq={s18['S_freq']:.2f} #{s18['rank_S_freq']}, S_unif={s18['S_unif']:.2f} #{s18['rank_S_unif']}, "
        f"||g||_real^2={s18['grad_norm_sq_real_fro2']:.3f} #{s18['rank_numer_real']}) | "
        f"params={EXPECTED_4HEAD_PARAMS} | upstream SHAs & atomic I/O verified."
    )


def _load_or_build_kfac_for_arm(
    arm_key: str,
    model: Any,
    lm: Any,
    W_lm: Any,
    sc_val: float,
    gtok: Any,
    wt_fish: list[list[int]] | None,
    cf_prompts: list[list[int]] | None,
    xs_ids: list[list[int]] | None,
    pool_hashes: dict[str, str] | None,
    dev: Any,
) -> tuple[dict[int, Any], dict[tuple[int, int], Any], dict[str, Any]]:
    import torch

    ext_kp = default_kfac_ext_path()
    assert old_s2.sha256_file(ext_kp) == EXPECTED_KFAC_EXT_SHA
    ck_ext = torch.load(ext_kp, map_location="cpu", weights_only=True)
    ext_A = {int(k): v.float() for k, v in ck_ext["A_all"].items()}
    ext_G = {tuple(map(int, k.split(":"))): v.float() for k, v in ck_ext["G_all"].items()}
    ext_meta = json.loads(str(ck_ext["meta_json"]))
    del ck_ext
    assert int(ext_meta["seed"]) == KFAC_MC_SEED
    assert int(ext_meta["n_pos_A"]) == 3168 and int(ext_meta["n_guard_used"]) == 1120
    assert float(ext_meta["max_rel_diff_vs_shead_kfac_all"]) == 0.0

    if arm_key == "p1_spec4_broad":
        print(
            f"  [K-FAC LOAD P1] {ext_kp.name} (SHA {EXPECTED_KFAC_EXT_SHA[:12]}) "
            f"seed={KFAC_MC_SEED} n_pos=3168 (14 X_struct=1120) max_rel=0.00e+00",
            flush=True,
        )
        return ext_A, ext_G, {
            "source": ext_kp.name,
            "sha256": EXPECTED_KFAC_EXT_SHA,
            "seed": KFAC_MC_SEED,
            "mc_samples": MC_SAMPLES,
            "n_pos_A": 3168,
            "n_guard_used": 1120,
            "all_14_xstruct_cells": True,
            "max_rel_diff_vs_shead_kfac_all": 0.0,
        }

    # P2 CTRL4_POST19 needs layer 22 (L22H3) under identical exact SEED_SH_KFAC_MC=20262641 draw!
    p2_kp = default_p2_kfac_path()
    p2_kp.parent.mkdir(parents=True, exist_ok=True)
    if p2_kp.exists():
        ck2 = torch.load(p2_kp, map_location="cpu", weights_only=True)
        A22 = ck2["A_all"]["22"].float()
        G22_3 = ck2["G_all"]["22:3"].float()
        m2 = json.loads(str(ck2["meta_json"]))
        del ck2
        assert int(m2["seed"]) == KFAC_MC_SEED and int(m2["n_pos_A"]) == 3168 and int(m2["n_guard_used"]) == 1120
        assert float(m2["max_rel_diff_vs_ext_93e324f1"]) <= 1e-5
        ext_A[22] = A22
        ext_G[(22, 3)] = G22_3
        m2["p2_bundle_sha256"] = old_s2.sha256_file(p2_kp)
        print(
            f"  [K-FAC LOAD P2] {p2_kp.name} cached | max_rel_vs_93e324f1={m2['max_rel_diff_vs_ext_93e324f1']:.3e}",
            flush=True,
        )
        return ext_A, ext_G, m2

    assert wt_fish is not None and cf_prompts is not None and xs_ids is not None and pool_hashes is not None
    tf0 = time.time()
    print(
        f"  [K-FAC BUILD P2] Collecting layers={list(P2_KFAC_LAYERS)} (3,168 pos, M={MC_SAMPLES}, seed={KFAC_MC_SEED}) "
        f"to get L22H3 + verify exact parity vs 93e324f1...",
        flush=True,
    )
    cf_tks, _, cf_cuts = s0_mod.batch_greedy_with_cutoff(model, gtok, cf_prompts, tb_mod.CHAT_FISHER_MAX_NEW, 32, dev)
    assert list(cf_cuts) == list(ext_meta["chat_cuts"]), "chat_cuts diverged vs 93e324f1!"
    cf_full = [p + r for p, r in zip(cf_prompts, cf_tks)]
    cf_plens = [len(p) for p in cf_prompts]
    del cf_tks

    gp_mod.set_gemma_attn_impl(model, "eager")
    c15_x = tb_mod.cache_single_token_prefix(lm, xs_ids, 15, dev, batch_size=64)
    b15_w = tb_mod.cache_full_seq_prefix(lm, wt_fish, 15, dev, batch_size=8)
    b15_c = tb_mod.cache_full_seq_prefix(lm, cf_full, 15, dev, batch_size=8)
    A15, G15_all, fm15 = tb_mod.accumulate_true_fisher_kfac(
        lm, W_lm, sc_val, 15, list(P2_KFAC_LAYERS), b15_w, b15_c, cf_plens, c15_x,
        mc_samples=MC_SAMPLES, seed=KFAC_MC_SEED, dev=dev,
    )
    del c15_x, b15_w, b15_c, cf_full
    new_A = {li: A15[li].float().cpu().clone() for li in P2_KFAC_LAYERS}
    new_G = {lh: G15_all[lh].float().cpu().clone() for lh in P2_KFAC_SAVE_HEADS}
    del A15, G15_all
    gc.collect()
    torch.cuda.empty_cache()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    assert int(fm15["n_pos_A"]) == 3168 and int(fm15["n_guard_used"]) == 1120, fm15

    rel_a: dict[str, float] = {}
    for li in (15, 18, 20, 24):
        v = ext_A[li].double()
        rel_a[f"L{li}"] = float((new_A[li].double() - v).norm() / v.norm())
    rel_g: dict[str, float] = {}
    for lh in P2_KFAC_PARITY_HEADS:
        v = ext_G[lh].double()
        rel_g[f"L{lh[0]}H{lh[1]}"] = float((new_G[lh].double() - v).norm() / v.norm())
    max_rel = max(list(rel_a.values()) + list(rel_g.values()))
    assert max_rel <= 1e-5, f"P2 K-FAC draw parity failed vs 93e324f1: A={rel_a} G={rel_g}"

    meta_p2 = {
        **fm15,
        "seed": KFAC_MC_SEED,
        "mc_samples": MC_SAMPLES,
        "start_layer": 15,
        "target_layers": list(P2_KFAC_LAYERS),
        "saved_heads": [f"L{l}H{h}" for l, h in P2_KFAC_SAVE_HEADS],
        "reference_ext_kfac_sha256": EXPECTED_KFAC_EXT_SHA,
        "rel_diff_A_vs_ext_93e324f1": {k: float(f"{v:.3e}") for k, v in rel_a.items()},
        "rel_diff_G_vs_ext_93e324f1": {k: float(f"{v:.3e}") for k, v in rel_g.items()},
        "max_rel_diff_vs_ext_93e324f1": float(f"{max_rel:.3e}"),
        "chat_cuts_exact_match_vs_93e324f1": True,
        "pool_hashes": dict(pool_hashes),
        "all_14_xstruct_cells": True,
        "shared_heads_source": "reused directly from 93e324f1 (L20, L24) + L22H3 from this verified exact-seed pass",
        "elapsed_sec": round(time.time() - tf0, 2),
    }
    payload = {
        "A_all": {str(li): new_A[li] for li in P2_KFAC_LAYERS},
        "G_all": {f"{l}:{h}": new_G[(l, h)] for l, h in P2_KFAC_SAVE_HEADS},
        "meta_json": json.dumps(meta_p2),
    }
    old_s2.atomic_torch_save(p2_kp, payload)
    meta_p2["p2_bundle_sha256"] = old_s2.sha256_file(p2_kp)
    print(
        f"  [K-FAC P2 PASS] saved {p2_kp.name} ({meta_p2['p2_bundle_sha256'][:12]}) in {meta_p2['elapsed_sec']:.1f}s | "
        f"max_rel_vs_93e324f1={max_rel:.3e} | A={meta_p2['rel_diff_A_vs_ext_93e324f1']} G={meta_p2['rel_diff_G_vs_ext_93e324f1']}",
        flush=True,
    )
    ext_A[22] = new_A[22]
    ext_G[(22, 3)] = new_G[(22, 3)]
    return ext_A, ext_G, meta_p2


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    t0 = time.time()
    assert torch.cuda.is_available()
    arm_key = str(args.arm)
    spec = ARM_SPECS[arm_key]
    gn = str(spec["group_name"])
    heads: tuple[tuple[int, int], ...] = tuple(spec["heads"])
    exp_n_params = int(spec["expected_n_params"])
    fp32_layers: tuple[int, ...] = tuple(spec["fp32_touched_layers"])
    boot_seed = int(spec["boot_seed"])
    is_broad = arm_key == "p1_spec4_broad"

    v4 = default_v4_dir()
    ck_root = Path.home() / "systemone/saved_livesync_ckpts"
    out_dir = ck_root / str(spec["ckpt_subdir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_path = Path(args.report_path) if args.report_path else (v4 / str(spec["report_name"]))

    # Verify frozen upstream scripts, reports & K-FAC before touching GPU
    assert old_s2.sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_item_m_swap3_spec4_cuda.py") == EXPECTED_ITEM_M_SCRIPT_SHA
    assert old_s2.sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_shead_followups_cuda.py") == EXPECTED_FU_SCRIPT_SHA
    assert old_s2.sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_gradnorm_top3_chat50_fp32_cuda.py") == EXPECTED_GNFP_SCRIPT_SHA
    assert old_s2.sha256_file(default_kfac_ext_path()) == EXPECTED_KFAC_EXT_SHA

    lf_p = v4 / "exploratory_gemma4_e2b_it_shead_labelfree_report.json"
    u6b_p = v4 / "exploratory_gemma4_e2b_it_union6_broad_report.json"
    m1_p = v4 / "exploratory_gemma4_e2b_it_item_m1_swap3_report.json"
    m2_p = v4 / "exploratory_gemma4_e2b_it_item_m2_spec4_report.json"
    c50_p = v4 / "exploratory_gemma4_e2b_it_chat50_fp32_report.json"
    assert old_s2.sha256_file(lf_p) == EXPECTED_LABELFREE_6986D01_SHA
    assert old_s2.sha256_file(u6b_p) == EXPECTED_U6B_REP_SHA
    assert old_s2.sha256_file(m1_p) == EXPECTED_M1_REP_SHA
    assert old_s2.sha256_file(m2_p) == EXPECTED_M2_REP_SHA
    assert old_s2.sha256_file(c50_p) == EXPECTED_CHAT50_FP32_SHA

    lf_rep = json.loads(lf_p.read_text(encoding="utf-8"))
    u6b_rep = json.loads(u6b_p.read_text(encoding="utf-8"))
    m1_rep = json.loads(m1_p.read_text(encoding="utf-8"))
    m2_rep = json.loads(m2_p.read_text(encoding="utf-8"))
    p2_selection_6986d01 = select_p2_head_from_6986d01(lf_rep)
    if not is_broad:
        assert heads == ((24, 7), (24, 3), (20, 3), tuple(p2_selection_6986d01["selected_head_tuple"]))

    # Tokenizers & deterministic datasets
    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    assert g1_mod.format_spec_hashes() == g2s1_mod.EXPECTED_SPEC_HASHES

    records, slice_indices, all_cls, _ = g2s1_mod.build_g1_eval_records(gtok)
    raw_prompts = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in records]
    pri_ids = [r["ids_pri"] for r in records]
    raw_ids = [r["ids_raw"] for r in records]
    fre_ids = [r["ids_fre"] for r in records]
    qn_ids = [s0b_mod.encode_q_near(gtok, rp) for rp in raw_prompts]
    aux = v0935.build_g1h_metas_and_e2_tables(gtok, records, slice_indices, raw_prompts)

    mix = v0935.build_training_mixes(qtok, gtok, raw_prompts)
    d10_tids = mix["d10_tids"]
    d10_set = set(int(x) for x in d10_tids)
    tid_to_digit = {int(tid): str(d) for d, tid in enumerate(d10_tids)}

    if is_broad:
        tr_ids = mix["broad_ids"]
        tr_ans = [int(x) for x in mix["broad_ans"]]
        assert len(tr_ids) == 9600 and len(tr_ans) == 9600
        tr_ids_sha = v0935.sha256_id_lists(tr_ids)
        assert tr_ids_sha == EXPECTED_BROAD_MIX_SHA, f"BROAD_9600 sha mismatch: {tr_ids_sha}"
        rng_base = int(v0935.SEED_TRAIN_BASE_BROAD)
        excl_xs_eval = set(raw_prompts)
        excl_xs_broad = set(raw_prompts) | {str(x["prompt"]) for x in mix["broad_items"]}
        xs_ids, xs_tags, _ = tb_mod.build_fresh_xstruct_nontest(gtok, excl_xs_eval)
        xs_ids_b, _, _ = tb_mod.build_fresh_xstruct_nontest(gtok, excl_xs_broad)
        assert v0935.sha256_id_lists(xs_ids) == EXPECTED_XSTRUCT_FULL_SHA
        assert v0935.sha256_id_lists(xs_ids_b) == EXPECTED_XSTRUCT_FULL_SHA
        nc_set = {tuple(x) for x in mix["nc_ids"]}
        added_1600_set = {tuple(x) for x in tr_ids if tuple(x) not in nc_set}
        xs_set = {tuple(x) for x in xs_ids}
        assert len(xs_set & added_1600_set) == 0 and len(xs_set & {tuple(x) for x in tr_ids}) == 0
        assert len(set(xs_tags)) == 14 and len(xs_ids) == 1120
        del excl_xs_eval, excl_xs_broad, xs_ids_b, xs_tags, nc_set, added_1600_set, xs_set
        print(f"[{gn}] BROAD_9600 n=9600 sha={tr_ids_sha[:12]} | 14-cell X_struct (1120) 0 overlap verified.", flush=True)
    else:
        tr_ids = mix["nc_ids"]
        tr_ans = [int(x) for x in mix["nc_ans"]]
        assert len(tr_ids) == 8000 and len(tr_ans) == 8000
        tr_ids_sha = v0935.sha256_id_lists(tr_ids)
        rng_base = int(v0935.SEED_TRAIN_BASE_NC)
        xs_ids, xs_tags, _ = tb_mod.build_fresh_xstruct_nontest(gtok, set(raw_prompts))
        assert v0935.sha256_id_lists(xs_ids) == EXPECTED_XSTRUCT_FULL_SHA
        assert len(set(xs_tags)) == 14 and len(xs_ids) == 1120
        del xs_tags
        print(f"[{gn}] c67f00ed n=8000 sha={tr_ids_sha[:12]} | 14-cell X_struct (1120) verified.", flush=True)
    del mix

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

    wt_fish = cf_prompts = pool_hashes = None
    if not is_broad and not default_p2_kfac_path().exists():
        wt_fish, _, cf_prompts, _, pool_hashes = tb_mod.build_disjoint_wt2_and_chat_prompts(qtok, gtok, chat50_reqs)
        assert pool_hashes["wt2_fisher_sha256"] == EXPECTED_WT2_FISH_SHA
        assert pool_hashes["chat_fisher_prompts_sha256"] == EXPECTED_CHAT_FISH_SHA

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
            rec: dict[str, Any] = {"acc": round(ca / n, 5), "said_comp": round(cc / n, 5), "said_other": round((n - ca - cc) / n, 5), "no_parse_rate": round(cn_ / n, 5)}
            if records[idxs[0]]["mid_str"] is not None:
                rec["said_mid"] = round(cm / n, 5)
            out[sn] = rec
        for dt in ("s2a", "s3a", "lk2_fresh", "lk3_fresh"):
            ks = [k for k in slice_indices if k.startswith(f"{dt}:")]
            out[f"{dt}:all_1280"] = {k: round(float(np.mean([out[c][k] for c in ks])), 5) for k in ("acc", "said_comp", "said_other", "no_parse_rate")}
        return out, hr.hexdigest()

    # Load SINGLE GPU model
    print(f"[MODEL] Loading google/gemma-4-E2B-it@{REV_E2B_IT[:12]} for {gn}...", flush=True)
    model, lm, layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    sc_val = float(softcap)
    assert abs(sc_val - 30.0) < 1e-6

    arm_layers = tuple(sorted({li for li, _ in heads}))
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, arm_layers)

    sh_A, sh_G, kfac_meta = _load_or_build_kfac_for_arm(
        arm_key, model, lm, W_lm, sc_val, gtok, wt_fish, cf_prompts, xs_ids, pool_hashes, dev
    )
    del xs_ids, wt_fish, cf_prompts
    psd_audit = {
        "A": {f"L{li}": tc_mod.check_sym_psd(sh_A[li], f"sh_A[{li}]") for li in arm_layers},
        "G": {f"L{l}H{h}": tc_mod.check_sym_psd(sh_G[(l, h)], f"sh_G[{l}:{h}]") for l, h in heads},
    }

    cc_0, ref_chat_cache = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, None)
    assert cc_0["replies_sha256"] == chat_rec["chat_cost_50"]["replies_sha256"]
    _, base_cls_map = v0935.summarize_g1h_for_preds(t1_p0, slice_indices, aux["g1h_metas"], gtok, None)
    dev_ref_raw = old_s2.build_local_dev_ref_cache(lm, W_lm, softcap, kl_dv_raw, PAD_ID, dev, batch_size=4)
    dev_ref_tpl = old_s2.build_local_dev_ref_cache(lm, W_lm, softcap, kl_dv_tpl, PAD_ID, dev, batch_size=4)

    def _eval_e2() -> dict[str, Any]:
        e2_out: dict[str, Any] = {}
        for ek, ed in aux["e2_cells"].items():
            at = np.asarray(ed["ans_tids"], dtype=np.int64)
            ct = np.asarray(ed["comp_tids"], dtype=np.int64)
            e2_out[ek] = {}
            for fm, ik in (("primary", "ids_pri"), ("raw", "ids_raw"), ("q_near", "ids_q_near")):
                t1, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, ed[ik], PAD_ID, d10_tids, batch_size=32)
                e2_out[ek][fm] = {
                    "acc": round(float((t1 == at).mean()), 5),
                    "said_comp": round(float((t1 == ct).mean()), 5),
                    "non_digit": round(float(np.mean([int(x) not in d10_set for x in t1])), 5),
                }
        return e2_out

    def _eval_step100(s: int, dp100: Path, tm100: dict[str, Any]) -> dict[str, Any]:
        an = f"{gn}_s{s}_step100"
        ep = out_dir / f"eval_{an}.json"
        dsha = old_s2.sha256_file(dp100)
        if ep.exists():
            ec = json.loads(ep.read_text(encoding="utf-8"))
            if ec.get("schema_version") == EVAL_SCHEMA_VERSION and ec.get("delta_sha256") == dsha:
                print(f"  [EVAL100 SKIP] {an}: cached", flush=True)
                return ec
        te = time.time()
        ai = old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dp100)
        iv = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(heads))
        assert iv["untargeted_q_o_and_donor_k_exact_match"] is True
        t1_p, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, pri_ids, PAD_ID, all_cls, batch_size=32)
        sc_p = _sum_st(t1_p)
        t1_r, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, raw_ids, PAD_ID, all_cls, batch_size=32)
        sc_r = _sum_st(t1_r)
        t1_q, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, qn_ids, PAD_ID, all_cls, batch_size=32)
        sc_q = _sum_st(t1_q)
        w_raw = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_raw, 64))
        w_bos = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_bos, 64))
        cc_r, _ = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, ref_chat_cache)
        old_s2.restore_q_weights_any_hd(lm, orig_snap)
        rec = {
            "schema_version": EVAL_SCHEMA_VERSION, "arm": an, "group": gn, "seed": s, "step": EARLY_STEP,
            "heads": [f"L{l}H{h}" for l, h in heads], "delta_l2": tm100["delta_l2"], "delta_sha256": dsha,
            "fisher_pen_all": tm100["final_fisher_pen_all"],
            "per_head_l2": tm100.get("per_head_l2", {}), "per_head_fpen": tm100.get("per_head_fpen", {}),
            "apply_info": ai, "invariance": iv,
            "wt2_bos_nll": round(w_bos, 6), "d_wt2_bos_nll": round(w_bos - u_wt2_bos, 6),
            "wt2_raw_nll": round(w_raw, 6), "d_wt2_raw_nll": round(w_raw - u_wt2_raw, 6),
            "chat_cost_50": cc_r,
            "forms": {"primary": sc_p, "raw": sc_r, "q_near": sc_q},
            "elapsed_eval_sec": round(time.time() - te, 2),
        }
        old_s2.atomic_write_json(ep, rec)
        ap = v0935.compute_aggregates(sc_p)
        tbl2 = 0.5 * (sc_p[TABLE_2_CELLS[0]]["acc"] + sc_p[TABLE_2_CELLS[1]]["acc"])
        print(
            f"  [EVAL100 OK] {an}: W8={ap['WEAK_8']:.4f} tbl2={tbl2:.3f} "
            f"sV1={sc_p['scope_V1:py_nocmt']['acc']:.3f} acA={sc_p['c2:alias_chain:A']['acc']:.3f} "
            f"acB={sc_p['c2:alias_chain:B']['acc']:.3f} fabB={sc_p['c2:func_arg_binding:B']['acc']:.3f} "
            f"dWTb={w_bos-u_wt2_bos:+.6f} ({rec['elapsed_eval_sec']:.1f}s)",
            flush=True,
        )
        return rec

    # 1. Train & evaluate all 3 seeds (Q-row-only deltas asserted on every file!)
    recs_100: list[dict[str, Any]] = []
    recs_500: list[dict[str, Any]] = []
    delta_shas_all: dict[str, str] = {}

    for ji, s in enumerate(SEEDS_3, 1):
        an = f"{gn}_s{s}"
        dp100 = out_dir / f"delta_{an}_step100.pt"
        dp500 = out_dir / f"delta_{an}.pt"
        ep500 = out_dir / f"eval_{an}.json"
        pp500 = out_dir / f"preds_{an}_pri.npy"
        if dp100.exists() and dp500.exists():
            tm100 = json.loads(str(torch.load(dp100, map_location="cpu", weights_only=True)["meta_json"]))
            tm500 = json.loads(str(torch.load(dp500, map_location="cpu", weights_only=True)["meta_json"]))
            print(f"[TRAIN SKIP {ji}/3] {an}: cached (L2_500={tm500['delta_l2']:.4f})", flush=True)
        else:
            print(
                f"[TRAIN {ji}/3] {an} mix={spec['mix_name']} rng={rng_base + s} "
                f"mu={FROZEN_MU:g} (SUMMED) steps={FROZEN_STEPS} n_params={exp_n_params}...",
                flush=True,
            )
            tm100, tm500 = fu_mod.train_one_kfac_delta_general(
                an, gn, s, heads, exp_n_params, tr_ids, tr_ans, sh_A, sh_G,
                FROZEN_MU, FROZEN_STEPS, EARLY_STEP, lm, W_lm, sc_val, orig_snap,
                dp100, dp500, rng_base + s, dev,
            )
            print(
                f"  [SAVED] {an} L2_100={tm100['delta_l2']:.4f} L2_500={tm500['delta_l2']:.4f} "
                f"fpen500={tm500['final_fisher_pen_all']:.2e} peak={tm500['peak_vram_gb']:.2f}GB ({tm500['elapsed_train_sec']:.1f}s)",
                flush=True,
            )
        itm_mod.assert_q_row_only(dp100, heads, exp_n_params)
        itm_mod.assert_q_row_only(dp500, heads, exp_n_params)
        delta_shas_all[f"{an}_step100"] = old_s2.sha256_file(dp100)
        dsha500 = old_s2.sha256_file(dp500)
        delta_shas_all[an] = dsha500

        recs_100.append(_eval_step100(s, dp100, tm100))

        loaded5 = False
        if ep500.exists() and pp500.exists():
            ec = json.loads(ep500.read_text(encoding="utf-8"))
            if ec.get("schema_version") == EVAL_SCHEMA_VERSION and ec.get("delta_sha256") == dsha500:
                recs_500.append(ec)
                loaded5 = True
                print(f"  [EVAL500 SKIP] {an}: cached", flush=True)
        if not loaded5:
            te = time.time()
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
            e2_r = _eval_e2()
            w_raw = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_raw, 64))
            w_bos = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_bos, 64))
            dk_r = old_s2.eval_dev_kl_gemma(lm, W_lm, softcap, dev_ref_raw, dev)
            dk_t = old_s2.eval_dev_kl_gemma(lm, W_lm, softcap, dev_ref_tpl, dev)
            cc_r, _ = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, ref_chat_cache)
            g1h_r, _ = v0935.summarize_g1h_for_preds(t1_p, slice_indices, aux["g1h_metas"], gtok, base_cls_map)
            old_s2.restore_q_weights_any_hd(lm, orig_snap)
            tmp_p = out_dir / f"preds_{an}_pri.tmp.npy"
            np.save(tmp_p, t1_p.astype(np.uint32))
            os.replace(tmp_p, pp500)
            rec = {
                "schema_version": EVAL_SCHEMA_VERSION, "arm": an, "group": gn, "seed": s, "step": FROZEN_STEPS,
                "heads": [f"L{l}H{h}" for l, h in heads], "delta_l2": tm500["delta_l2"], "delta_sha256": dsha500,
                "train_meta": tm500, "apply_info": ai, "invariance": iv,
                "wt2_bos_nll": round(w_bos, 6), "d_wt2_bos_nll": round(w_bos - u_wt2_bos, 6),
                "wt2_raw_nll": round(w_raw, 6), "d_wt2_raw_nll": round(w_raw - u_wt2_raw, 6),
                "dev_kl_raw_bos": round(dk_r, 6), "dev_kl_template": round(dk_t, 6),
                "chat_cost_50": cc_r, "free_replies_sha256": fre_sha,
                "e2_tables": e2_r, "g1h_primary": g1h_r,
                "forms": {"primary": sc_p, "raw": sc_r, "free": sc_f, "q_near": sc_q},
                "elapsed_eval_sec": round(time.time() - te, 2),
            }
            old_s2.atomic_write_json(ep500, rec)
            recs_500.append(rec)
            ap = v0935.compute_aggregates(sc_p)
            af = v0935.compute_aggregates(sc_f)
            aq = v0935.compute_aggregates(sc_q)
            tbl2 = 0.5 * (sc_p[TABLE_2_CELLS[0]]["acc"] + sc_p[TABLE_2_CELLS[1]]["acc"])
            tag_fb = "tr" if is_broad else "HO"
            print(
                f"  [EVAL500 OK] {an}: W8={ap['WEAK_8']:.4f} W6={ap['WEAK_6']:.4f} freeW8={af['WEAK_8']:.4f} "
                f"qnW8={aq['WEAK_8']:.4f} tbl2={tbl2:.3f} sV1={sc_p['scope_V1:py_nocmt']['acc']:.3f} "
                f"sV2={sc_p['scope_V2:py_nocmt']['acc']:.3f} | acA(HO)={sc_p['c2:alias_chain:A']['acc']:.3f} "
                f"acB(HO)={sc_p['c2:alias_chain:B']['acc']:.3f} fabB({tag_fb})={sc_p['c2:func_arg_binding:B']['acc']:.3f} "
                f"dWTb={w_bos-u_wt2_bos:+.6f} dWTr={w_raw-u_wt2_raw:+.6f} ({rec['elapsed_eval_sec']:.1f}s)",
                flush=True,
            )

    # 2. Primary IEEE fp32 L15-tail chat50 KL (89851fa protocol, allow_tf32=False) + post-hoc zeroed per-head solos
    print(f"\n[FP32 CHAT50] Building shared L15 IEEE fp32 tail (allow_tf32=False, touched={fp32_layers})...", flush=True)
    ctx = c50_mod.build_chat50_fp32_context(
        model, lm, W_lm, sc_val, gtok, chat50_ids, ref_chat_cache,
        fp32_layers, COMMON_FP32_START_LAYER, dev, batch_size=10,
    )
    z_chk = c50_mod.eval_chat50_fp32_cached(ctx, lm, {}, dev, scale=0.0)
    assert z_chk["mean_kl_first32_full_vocab"] == 0.0 and z_chk["frac_identical_tok_seq_48"] == 1.0, z_chk

    t3_dir = ck_root / "gemma4_e2b_it_shead_arm"
    dq_t3_101, _, t3_101_sha = d0_mod.load_delta_dq(t3_dir / "delta_S_HEAD_TOP3_s101.pt")
    r_t3_101 = c50_mod.eval_chat50_fp32_cached(ctx, lm, dq_t3_101, dev, scale=1.0)
    del dq_t3_101
    p_diff = abs(float(r_t3_101["mean_kl_first32_full_vocab"]) - TOP3_FP32_KL_S101_89851FA)
    assert p_diff < 1e-10, f"TOP3 s101 fp32 parity fail: {r_t3_101['mean_kl_first32_full_vocab']} vs {TOP3_FP32_KL_S101_89851FA}"
    print(f"  [PARITY vs 89851fa] S_HEAD_TOP3 s101 fp32_kl={r_t3_101['mean_kl_first32_full_vocab']:.8e} abs_diff={p_diff:.3e} PASS", flush=True)

    fp_per_seed: dict[str, Any] = {}
    fp_solos: dict[str, dict[str, Any]] = {f"L{l}H{h}": {} for l, h in heads}
    fp_add: dict[str, Any] = {}
    for s in SEEDS_3:
        dp = out_dir / f"delta_{gn}_s{s}.pt"
        dq, _, _ = d0_mod.load_delta_dq(dp)
        res = c50_mod.eval_chat50_fp32_cached(ctx, lm, dq, dev, scale=1.0)
        fp_per_seed[f"s{s}"] = res
        jkl = float(res["mean_kl_first32_full_vocab"])
        sum_s = 0.0
        for lh in heads:
            hn = f"L{lh[0]}H{lh[1]}"
            rh = c50_mod.eval_chat50_fp32_cached(ctx, lm, {lh: dq[lh]}, dev, scale=1.0)
            rh["head_l2_fp32"] = round(float(dq[lh].float().norm().item()), 6)
            rh["share_of_joint_kl"] = round(float(rh["mean_kl_first32_full_vocab"]) / max(jkl, 1e-30), 5)
            fp_solos[hn][f"s{s}"] = rh
            sum_s += float(rh["mean_kl_first32_full_vocab"])
        fp_add[f"s{s}"] = {
            "joint_kl": float(f"{jkl:.8e}"),
            "sum_solo_kl": float(f"{sum_s:.8e}"),
            "ratio_sum_over_joint": round(sum_s / max(jkl, 1e-30), 5),
        }
        print(
            f"  [FP32 {gn} s{s}] kl={jkl:.6e} id48={res['frac_identical_tok_seq_48']:.2f} | solos: "
            + ", ".join(f"L{l}H{h}={fp_solos[f'L{l}H{h}'][f's{s}']['share_of_joint_kl']*100:.1f}%" for l, h in heads)
            + f" (sum/joint={fp_add[f's{s}']['ratio_sum_over_joint']:.3f}x)",
            flush=True,
        )
        del dq
    dq100, _, _ = d0_mod.load_delta_dq(out_dir / f"delta_{gn}_s101_step100.pt")
    fp_s101_100 = c50_mod.eval_chat50_fp32_cached(ctx, lm, dq100, dev, scale=1.0)
    del dq100

    fp_ctx_meta = dict(ctx["meta"])
    c50_mod.release_chat50_fp32_context(ctx)
    del orig_snap, dev_ref_raw, dev_ref_tpl, ref_chat_cache, W_lm, lm_head, _norm, layers, lm, model, sh_A, sh_G
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
    resid_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB"

    fp_sum3 = gnfp_mod.summarize_3seed_fp32(fp_per_seed)
    fp_solos_sum = {}
    for l, h in heads:
        hn = f"L{l}H{h}"
        ss = gnfp_mod.summarize_3seed_fp32(fp_solos[hn])
        ss["head_l2_mean"] = round(float(np.mean([fp_solos[hn][f"s{s}"]["head_l2_fp32"] for s in SEEDS_3])), 6)
        ss["mean_share_of_joint_kl"] = round(float(np.mean([fp_solos[hn][f"s{s}"]["share_of_joint_kl"] for s in SEEDS_3])), 5)
        fp_solos_sum[hn] = ss
    fp_kl_mean = float(fp_sum3["mean_kl_first32_full_vocab_mean"])

    # 3. Step-100 & Step-500 summaries, cost bars, 7-class chain errors, paired bootstraps
    cb100 = v0935.evaluate_cost_bars(unt_pri, [r["forms"]["primary"] for r in recs_100], [float(r["d_wt2_bos_nll"]) for r in recs_100], u_wt2_bos)
    out100_f = {}
    for fm in ("primary", "raw", "q_near"):
        w8s = [v0935.compute_aggregates(r["forms"][fm])["WEAK_8"] for r in recs_100]
        w6s = [v0935.compute_aggregates(r["forms"][fm])["WEAK_6"] for r in recs_100]
        t2s = [0.5 * (r["forms"][fm][TABLE_2_CELLS[0]]["acc"] + r["forms"][fm][TABLE_2_CELLS[1]]["acc"]) for r in recs_100]
        out100_f[fm] = {
            "WEAK_8": {"mean": round(float(np.mean(w8s)), 5), "seeds": [round(float(x), 5) for x in w8s]},
            "WEAK_6": {"mean": round(float(np.mean(w6s)), 5), "seeds": [round(float(x), 5) for x in w6s]},
            "table_rows_2": {"mean": round(float(np.mean(t2s)), 5), "seeds": [round(float(x), 5) for x in t2s]},
        }
    sum100 = {
        "group": gn, "step": EARLY_STEP,
        "delta_l2_mean": round(float(np.mean([r["delta_l2"] for r in recs_100])), 5),
        "fisher_pen_all_mean": float(f"{float(np.mean([r['fisher_pen_all'] for r in recs_100])):.4e}"),
        "aggregates": out100_f,
        "scope_V1_py_nocmt_primary": {"mean": round(float(np.mean([r["forms"]["primary"]["scope_V1:py_nocmt"]["acc"] for r in recs_100])), 5), "seeds": [r["forms"]["primary"]["scope_V1:py_nocmt"]["acc"] for r in recs_100]},
        "dWT2_with_BOS_mean": round(float(np.mean([r["d_wt2_bos_nll"] for r in recs_100])), 6),
        "dWT2_without_BOS_mean": round(float(np.mean([r["d_wt2_raw_nll"] for r in recs_100])), 6),
        "s101_fp32_chat50_kl": float(f"{fp_s101_100['mean_kl_first32_full_vocab']:.8e}"),
        "s101_fp32_id48": fp_s101_100["frac_identical_tok_seq_48"],
        "n_missed_cost_bars": int(cb100["n_missed_cost_bars"]),
        "missed_cost_bars": cb100["distinct_missed_labels"],
    }

    unt_aggs = {fm: v0935.compute_aggregates(chat_rec["forms"][fm]) for fm in ("primary", "q_near", "raw", "free")}
    gs500 = fu_mod.summarize_group_any_n(gn, heads, recs_500, unt_aggs, u_wt2_bos, u_wt2_raw)
    gs500["mix"] = str(spec["mix_name"])
    cb500 = v0935.evaluate_cost_bars(unt_pri, [r["forms"]["primary"] for r in recs_500], [float(r["d_wt2_bos_nll"]) for r in recs_500], u_wt2_bos)

    ho_bars: dict[str, Any] = {}
    for c, hb in HALF_BARS.items():
        d = round(float(unt_pri[c]["acc"]) - float(gs500["cell_means_primary"][c]["mean"]), 5)
        ds = [round(float(unt_pri[c]["acc"]) - float(x), 5) for x in gs500["cell_means_primary"][c]["seeds"]]
        ho_bars[c] = {
            "status_in_mix": ("trained_in_BROAD_9600" if (is_broad and not c.startswith("c2:alias_chain:")) else "strictly_held_out"),
            "untouched": round(float(unt_pri[c]["acc"]), 5),
            "acc_mean": gs500["cell_means_primary"][c]["mean"],
            "drop_mean": d, "drop_seeds": ds, "half_bar": hb,
            "below_half_mean": d < hb, "n_seeds_below_half": sum(x < hb for x in ds),
        }
    ho_bars["max_stayout_drop_mean"] = float(cb500["stay_out_8"]["max_observed_drop_mean"])

    ac_bd: dict[str, Any] = {}
    ho_boot: dict[str, Any] = {}
    brng = np.random.default_rng(boot_seed)
    for cn in HELDOUT_4:
        ix = np.asarray(slice_indices[cn], dtype=np.int64)
        ok_u = (t1_p0[ix] == ans_arr[ix]).astype(np.float64)
        ps = [np.load(out_dir / f"preds_{gn}_s{s}_pri.npy").astype(np.int64)[ix] for s in SEEDS_3]
        if cn.startswith("c2:alias_chain:"):
            fm = cn.split(":")[-1]
            pm = [s4_mod.parse_alias_chain(raw_prompts[i], fm, str(records[i]["ans_str"]), str(records[i]["comp_str"])) for i in ix]
            ac_bd[cn] = {
                "untouched": s4_mod.classify_alias_chain_7class(t1_p0[ix], pm, tid_to_digit),
                "pooled": s4_mod.classify_alias_chain_7class(np.concatenate(ps), pm * 3, tid_to_digit),
                "per_seed_frac_all": {f"s{SEEDS_3[k]}": s4_mod.classify_alias_chain_7class(ps[k], pm, tid_to_digit)["frac_of_all"] for k in range(3)},
            }
        s_oks = [(p == ans_arr[ix]).astype(np.float64) for p in ps]
        ho_boot[cn] = {
            "seed_avg_per_item_n160": qc_mod.paired_item_boot(np.mean(s_oks, axis=0), ok_u, brng),
            "per_seed": {f"s{SEEDS_3[k]}": qc_mod.paired_item_boot(s_oks[k], ok_u, brng) for k in range(3)},
        }

    w8_mean = float(gs500["aggregates_by_form"]["primary"]["WEAK_8"]["mean"])
    tbl2_mean = float(gs500["table_rows_2_primary"])
    tbl2_seeds = [round(0.5 * (r["forms"]["primary"][TABLE_2_CELLS[0]]["acc"] + r["forms"]["primary"][TABLE_2_CELLS[1]]["acc"]), 5) for r in recs_500]
    sv1_mean = float(gs500["cell_means_primary"]["scope_V1:py_nocmt"]["mean"])
    aca_mean = float(gs500["cell_means_primary"]["c2:alias_chain:A"]["mean"])
    acb_mean = float(gs500["cell_means_primary"]["c2:alias_chain:B"]["mean"])
    fabb_mean = float(gs500["cell_means_primary"]["c2:func_arg_binding:B"]["mean"])
    acb_raw_drop = float(unt_pri["c2:alias_chain:B"]["acc"]) - acb_mean

    def _paired_vs_arm(ref_dir: Path, ref_gn: str, seed_b: int, label_key: str) -> dict[str, Any]:
        prng = np.random.default_rng(seed_b)
        cells = ("s3a:table_rows_not_recent", "s3a:table_rows_recent", "scope_V1:py_nocmt", "c2:alias_chain:A", "c2:alias_chain:B", "c2:func_arg_binding:B")
        out_c: dict[str, Any] = {}
        for cn in cells:
            ix = np.asarray(slice_indices[cn], dtype=np.int64)
            ok_r = np.mean([(np.load(ref_dir / f"preds_{ref_gn}_s{s}_pri.npy").astype(np.int64)[ix] == ans_arr[ix]).astype(np.float64) for s in SEEDS_3], axis=0)
            ok_e = np.mean([(np.load(out_dir / f"preds_{gn}_s{s}_pri.npy").astype(np.int64)[ix] == ans_arr[ix]).astype(np.float64) for s in SEEDS_3], axis=0)
            out_c[cn] = qc_mod.paired_item_boot(ok_e, ok_r, prng)
        ix_t2 = np.concatenate([np.asarray(slice_indices[c], dtype=np.int64) for c in TABLE_2_CELLS])
        ok_rt = np.mean([(np.load(ref_dir / f"preds_{ref_gn}_s{s}_pri.npy").astype(np.int64)[ix_t2] == ans_arr[ix_t2]).astype(np.float64) for s in SEEDS_3], axis=0)
        ok_et = np.mean([(np.load(out_dir / f"preds_{gn}_s{s}_pri.npy").astype(np.int64)[ix_t2] == ans_arr[ix_t2]).astype(np.float64) for s in SEEDS_3], axis=0)
        ix_w8 = np.concatenate([np.asarray(slice_indices[c], dtype=np.int64) for c in v0935.WEAK_8_CELLS])
        ok_rw = np.mean([(np.load(ref_dir / f"preds_{ref_gn}_s{s}_pri.npy").astype(np.int64)[ix_w8] == ans_arr[ix_w8]).astype(np.float64) for s in SEEDS_3], axis=0)
        ok_ew = np.mean([(np.load(out_dir / f"preds_{gn}_s{s}_pri.npy").astype(np.int64)[ix_w8] == ans_arr[ix_w8]).astype(np.float64) for s in SEEDS_3], axis=0)
        return {
            "comparison": label_key,
            "boot_seed": seed_b,
            "WEAK_8_pooled_1280": qc_mod.paired_item_boot(ok_ew, ok_rw, prng),
            "table_rows_2_pooled_320": qc_mod.paired_item_boot(ok_et, ok_rt, prng),
            "cells_seed_avg_n160": out_c,
        }

    u6b_gs = u6b_rep["step_500_group_summary"]
    u6b_kl = float(u6b_rep["chat50_fp32_l15_tail_primary"]["step_500_mean_kl_first32_full_vocab"])
    m2_gs = m2_rep["step_500_group_summary"]
    m2_tbl2_exact = float(m2_gs["table_rows_2_primary"])
    m2_kl = float(m2_rep["chat50_fp32_primary"]["summary_3seed"]["mean_kl_first32_full_vocab_mean"])
    m1_gs = m1_rep["step_500_group_summary"]
    m1_kl = float(m1_rep["chat50_fp32_primary"]["summary_3seed"]["mean_kl_first32_full_vocab_mean"])

    u6b_dir = ck_root / "gemma4_e2b_it_union6_broad"
    m2_dir = ck_root / "gemma4_e2b_it_item_m2_spec4"
    m1_dir = ck_root / "gemma4_e2b_it_item_m1_swap3"

    if is_broad:
        label_info = classify_p1_label(int(cb500["n_missed_cost_bars"]), w8_mean, fp_kl_mean, acb_raw_drop)
        ref_sc = score_referee_p1(w8_mean, fabb_mean, acb_mean, aca_mean, fp_kl_mean)
        deltas_primary_ref = {
            "reference": "UNION6_BROAD (b458bca, same BROAD_9600 mix; 3,932,160 vs 2,359,296 weights — not weight-matched)",
            "diff_WEAK_8_primary": round(w8_mean - float(u6b_gs["aggregates_by_form"]["primary"]["WEAK_8"]["mean"]), 6),
            "diff_WEAK_8_free": round(float(gs500["aggregates_by_form"]["free"]["WEAK_8"]["mean"]) - float(u6b_gs["aggregates_by_form"]["free"]["WEAK_8"]["mean"]), 6),
            "diff_table_rows_2_primary": round(tbl2_mean - float(u6b_gs["table_rows_2_primary"]), 5),
            "diff_scope_V1_primary": round(sv1_mean - float(u6b_gs["cell_means_primary"]["scope_V1:py_nocmt"]["mean"]), 5),
            "diff_fabB_trained_primary": round(fabb_mean - float(u6b_gs["cell_means_primary"]["c2:func_arg_binding:B"]["mean"]), 5),
            "diff_acA_heldout_primary": round(aca_mean - float(u6b_gs["cell_means_primary"]["c2:alias_chain:A"]["mean"]), 5),
            "diff_acB_heldout_primary": round(acb_mean - float(u6b_gs["cell_means_primary"]["c2:alias_chain:B"]["mean"]), 5),
            "ratio_fp32_chat50_kl_vs_U6B": round(fp_kl_mean / u6b_kl, 4),
            "ratio_fp32_chat50_kl_vs_TOP3": round(fp_kl_mean / TOP3_FP32_KL_MEAN_EXACT, 4),
            "u6b_fp32_chat50_kl": u6b_kl,
            "note_vs_M2_SPEC4_descriptive_only": {
                "diff_WEAK_8_primary": round(w8_mean - float(m2_gs["aggregates_by_form"]["primary"]["WEAK_8"]["mean"]), 6),
                "diff_table_rows_2_primary": round(tbl2_mean - m2_tbl2_exact, 5),
                "diff_acA_primary": round(aca_mean - float(m2_gs["cell_means_primary"]["c2:alias_chain:A"]["mean"]), 5),
                "diff_acB_primary": round(acb_mean - float(m2_gs["cell_means_primary"]["c2:alias_chain:B"]["mean"]), 5),
                "ratio_fp32_kl_vs_M2": round(fp_kl_mean / m2_kl, 4),
            },
        }
        paired_comps = {
            "p1_minus_UNION6_BROAD": _paired_vs_arm(u6b_dir, "UNION6_BROAD", SEED_P1_VS_U6_BOOT, "P1_SPEC4_BROAD - UNION6_BROAD"),
        }
        cosines = {
            "vs_M2_SPEC4_all4_heads": itm_mod.shared_head_cosines_f64(out_dir, gn, m2_dir, "M2_SPEC4", list(SPEC4_HEADS)),
            "vs_UNION6_BROAD_shared_L24": itm_mod.shared_head_cosines_f64(out_dir, gn, u6b_dir, "UNION6_BROAD", [(24, 7), (24, 3)]),
            "vs_S_HEAD_TOP3_shared_L24": itm_mod.shared_head_cosines_f64(out_dir, gn, t3_dir, "S_HEAD_TOP3", [(24, 7), (24, 3)]),
            "vs_GRADNORM_TOP3_shared_3": itm_mod.shared_head_cosines_f64(out_dir, gn, ck_root / "gemma4_e2b_it_gradnorm_top3", "GRADNORM_TOP3", list(GRADNORM_HEADS)),
        }
    else:
        label_info = classify_p2_label(tbl2_mean, m2_tbl2_exact)
        ref_sc = score_referee_p2(label_info)
        deltas_primary_ref = {
            "reference": "M2_SPEC4 (8754f5a, EXACT weight match 2,359,296, same c67f00ed mix; isolates L18H7 -> L22H3)",
            "diff_table_rows_2_primary": round(tbl2_mean - m2_tbl2_exact, 5),
            "diff_WEAK_8_primary": round(w8_mean - float(m2_gs["aggregates_by_form"]["primary"]["WEAK_8"]["mean"]), 6),
            "diff_WEAK_8_free": round(float(gs500["aggregates_by_form"]["free"]["WEAK_8"]["mean"]) - float(m2_gs["aggregates_by_form"]["free"]["WEAK_8"]["mean"]), 6),
            "diff_scope_V1_primary": round(sv1_mean - float(m2_gs["cell_means_primary"]["scope_V1:py_nocmt"]["mean"]), 5),
            "diff_fabB_heldout_primary": round(fabb_mean - float(m2_gs["cell_means_primary"]["c2:func_arg_binding:B"]["mean"]), 5),
            "diff_acA_heldout_primary": round(aca_mean - float(m2_gs["cell_means_primary"]["c2:alias_chain:A"]["mean"]), 5),
            "diff_acB_heldout_primary": round(acb_mean - float(m2_gs["cell_means_primary"]["c2:alias_chain:B"]["mean"]), 5),
            "ratio_fp32_chat50_kl_vs_M2": round(fp_kl_mean / m2_kl, 4),
            "ratio_fp32_chat50_kl_vs_TOP3": round(fp_kl_mean / TOP3_FP32_KL_MEAN_EXACT, 4),
            "m2_fp32_chat50_kl": m2_kl,
            "vs_M1_SWAP3_descriptive": {
                "diff_table_rows_2_primary": round(tbl2_mean - float(m1_gs["table_rows_2_primary"]), 5),
                "diff_scope_V1_primary": round(sv1_mean - float(m1_gs["cell_means_primary"]["scope_V1:py_nocmt"]["mean"]), 5),
                "diff_acB_heldout_primary": round(acb_mean - float(m1_gs["cell_means_primary"]["c2:alias_chain:B"]["mean"]), 5),
                "ratio_fp32_chat50_kl_vs_M1": round(fp_kl_mean / m1_kl, 4),
            },
        }
        paired_comps = {
            "p2_minus_M2_SPEC4": _paired_vs_arm(m2_dir, "M2_SPEC4", SEED_P2_VS_M2_BOOT, "P2_CTRL4_POST19 - M2_SPEC4"),
            "p2_minus_M1_SWAP3": _paired_vs_arm(m1_dir, "M1_SWAP3", SEED_P2_VS_M1_BOOT, "P2_CTRL4_POST19 - M1_SWAP3"),
        }
        cosines = {
            "vs_M2_SPEC4_shared_3": itm_mod.shared_head_cosines_f64(out_dir, gn, m2_dir, "M2_SPEC4", list(SWAP3_HEADS)),
            "vs_M1_SWAP3_shared_3": itm_mod.shared_head_cosines_f64(out_dir, gn, m1_dir, "M1_SWAP3", list(SWAP3_HEADS)),
            "vs_S_HEAD_TOP3_shared_L24": itm_mod.shared_head_cosines_f64(out_dir, gn, t3_dir, "S_HEAD_TOP3", [(24, 7), (24, 3)]),
        }

    report = {
        "status": "OK",
        "experiment": f"item_p_{arm_key}",
        "arm_key": arm_key,
        "group_name": gn,
        "authority_ref": "AUTHOR'S NOTE 2026-12-08 08:46 PT Item P (pinned to 6986d01; 09:03 PT all 14 X_struct cells kept)",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "open_book_disclaimer": "Exploratory open-book scores only (0 paper/ diffs; not a coding benchmark; zero raw text stored).",
        "zero_text_stored": True,
        "q_row_only_deltas_asserted": True,
        "frozen_config": {
            "heads": [f"L{l}H{h}" for l, h in heads],
            "expected_n_params": exp_n_params,
            "param_note": spec["param_note"],
            "mix": spec["mix_name"],
            "n_train_items": spec["n_train_items"],
            "train_ids_sha256": tr_ids_sha,
            "train_rng_seeds": [rng_base + s for s in SEEDS_3],
            "strictly_heldout_cells": (["c2:alias_chain:A", "c2:alias_chain:B"] if is_broad else list(HELDOUT_4)),
            "mu": FROZEN_MU,
            "penalty_aggregation": "sum_over_heads",
            "lambda_kl": 0.0,
            "steps": FROZEN_STEPS,
            "early_step": EARLY_STEP,
            "mc_samples": MC_SAMPLES,
            "kfac_mc_seed": KFAC_MC_SEED,
            "all_14_xstruct_cells": True,
            "x_struct_sha256": EXPECTED_XSTRUCT_FULL_SHA,
            "boot_seed_within_arm": boot_seed,
        },
        "p2_head_selection_6986d01": p2_selection_6986d01,
        "upstream_hashes": {
            "item_m_script": EXPECTED_ITEM_M_SCRIPT_SHA,
            "shead_followups_script": EXPECTED_FU_SCRIPT_SHA,
            "gradnorm_fp32_script": EXPECTED_GNFP_SCRIPT_SHA,
            "shead_kfac_ext": EXPECTED_KFAC_EXT_SHA,
            "labelfree_6986d01_report": EXPECTED_LABELFREE_6986D01_SHA,
            "union6_broad_report": EXPECTED_U6B_REP_SHA,
            "m1_swap3_report": EXPECTED_M1_REP_SHA,
            "m2_spec4_report": EXPECTED_M2_REP_SHA,
            "chat50_fp32_report": EXPECTED_CHAT50_FP32_SHA,
            "top3_s101_delta": t3_101_sha,
            "saved_deltas": delta_shas_all,
        },
        "kfac_psd_audit": psd_audit,
        "kfac_meta": kfac_meta,
        "verdict_0846pt": label_info,
        "referee_scorecard_0846pt": ref_sc,
        "deltas_vs_reference": deltas_primary_ref,
        "table_rows_2_seeds_primary": tbl2_seeds,
        "step_100_summary": sum100,
        "step_500_group_summary": gs500,
        "legacy_bf16_chat50_note": "Legacy bf16 chat_cost_50_mean is RETIRED below 1e-3 (89851fa); use chat50_fp32_primary.",
        "chat50_fp32_primary": {
            "protocol": "common L15 IEEE fp32-tail (allow_tf32=False, exact 89851fa protocol)",
            "parity_checks": {
                "ZERO_CONTROL_kl": z_chk["mean_kl_first32_full_vocab"],
                "ZERO_CONTROL_id48": z_chk["frac_identical_tok_seq_48"],
                "S_HEAD_TOP3_s101_observed": float(f"{r_t3_101['mean_kl_first32_full_vocab']:.8e}"),
                "S_HEAD_TOP3_s101_89851fa": TOP3_FP32_KL_S101_89851FA,
                "S_HEAD_TOP3_s101_abs_diff": float(f"{p_diff:.3e}"),
            },
            "ctx_meta": fp_ctx_meta,
            "summary_3seed": fp_sum3,
            "per_seed_step500": fp_per_seed,
            "s101_step100": fp_s101_100,
            "per_head_zeroed_solos_summary": fp_solos_sum,
            "per_head_zeroed_solos_per_seed": fp_solos,
            "additivity_by_seed": fp_add,
            "additivity_mean_ratio": round(float(np.mean([fp_add[f"s{s}"]["ratio_sum_over_joint"] for s in SEEDS_3])), 5),
            "wording_note": "Post-hoc zeroing reads inside the jointly trained deltas; write 'consistent with load-sharing', never 'the mechanism is'.",
        },
        "step_500_cost_bars": cb500,
        "step_500_heldout_bars": ho_bars,
        "step_500_alias_chain_7class_primary": ac_bd,
        "step_500_heldout_paired_boot_primary": ho_boot,
        "paired_comparisons_primary": paired_comps,
        "shared_head_cosines_f64": cosines,
        "wt2_baselines": {"with_bos": u_wt2_bos, "without_bos": u_wt2_raw},
        "env": {"python": platform.python_version(), "host": platform.node()},
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": round(time.time() - t0, 2),
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }
    old_s2.atomic_write_json(rep_path, report)
    rep_sha = old_s2.sha256_file(rep_path)
    rep_bytes = rep_path.stat().st_size
    print(
        f"\n[DONE {gn}] {rep_path.name} ({rep_bytes} B, SHA={rep_sha}) in {report['elapsed_sec']:.1f}s | "
        f"label={label_info['registered_label']} | missed={cb500['n_missed_cost_bars']} | "
        f"W8={w8_mean:.5f} tbl2={tbl2_mean:.5f} sV1={sv1_mean:.5f} fabB={fabb_mean:.5f} "
        f"acA={aca_mean:.5f} acB={acb_mean:.5f} (drop={acb_raw_drop:+.5f}) | "
        f"fp32_kl={fp_kl_mean:.6e} id48={fp_sum3['frac_identical_tok_seq_48_mean']:.3f} | "
        f"ref={ref_sc['n_matched']}/{ref_sc['n_total']} | post_vram={resid_mb:.2f} MB",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--arm", choices=tuple(ARM_SPECS.keys()), default=None)
    ap.add_argument("--report-path", default=None)
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        if args.arm is None:
            ap.error("--arm is required when --mode run")
        mode_run(args)


if __name__ == "__main__":
    main()
