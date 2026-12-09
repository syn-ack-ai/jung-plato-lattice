#!/usr/bin/env python3
"""AUTHOR'S NOTE 2026-12-08 13:47 PT: Item P3 — CTRL4_PRE19_L15H2 (training, 3 seeds).

Goal:
  Test whether swapping L18H7 in M2_SPEC4 (L24H7, L24H3, L20H3, L18H7) for L15H2 — another pre-L19
  sliding head in the identical shared-K/V regime (L13 donor, head_dim=256; exact weight match
  2,359,296) — recovers M2_SPEC4's table accuracy (0.745) or behaves like post-L19 control P2
  CTRL4_POST19 (L22H3, 0.172).

Frozen shared recipe (exact Item M / P2 match):
  - Model     : google/gemma-4-E2B-it@4adf15748de9e1a0097b6274cee9c15836c41c37
  - Heads (4) : L24H7, L24H3, L20H3, L15H2 (2 full 512 + 2 sliding 256 = 2,359,296 Q-row weights)
  - Edits     : Q-row deltas ONLY (strict 0 o_proj/forbidden keys asserted on every step-100 & step-500 delta)
  - Mix       : M2 SPEC4's c67f00ed mix (8,000 items, rng_seed = SEED_TRAIN_BASE_NC + s)
  - Guard     : All 14 X_struct cells (1,120 items) + fluency = 3,168 positions, SEED_SH_KFAC_MC = 20262641,
                M = 2 MC draws. Reuses verified cached K-FAC:
                  * shead_kfac_ext_L15_18_20_21_24_27_29.pt (93e324f1): A[15,20,24], G[20:3,24:3,24:7]
                  * shead_kfac_item_s_L15_27_29_verified.pt (73f2c45d): G[15:2]
                Asserts exact 0.0 relative difference on shared A[15] and G[15:1] between 73f2c45d,
                93e324f1, and bbf05227 (zero K-FAC recomputation needed).
  - Optimizer : fu_mod.train_one_kfac_delta_general (mu = 2000.0 SUMMED across 4 heads, 500 steps,
                LR = 3e-4, warmup = 30, cosine to 0.1x, lambda_kl = 0.0), seeds s101..s103.
                TF32 explicitly disabled throughout.
  - Chat cost : Primary IEEE fp32 L15-tail chat50 KL + id48 (89851fa protocol, TF32 off),
                ZERO_CONTROL == 0.0 & S_HEAD_TOP3 s101 exact parity (7.41201968e-05),
                plus post-hoc zeroed per-head solos & additivity ratio.

Unused disjoint bootstrap seeds (prior seeds <= 20262865):
  - SEED_P3_BOOT       = 20262866
  - SEED_P3_VS_M2_BOOT = 20262867
  - SEED_P3_VS_P2_BOOT = 20262868
  - SEED_P3_VS_M1_BOOT = 20262869

Labels (3-seed primary table_rows_2 mean, unrounded floats; cross-checked vs rounded M2 0.745):
  - DEPTH_OK          if tables >= M2 - 0.10
  - IDENTITY_SPECIFIC if tables <= M2 - 0.20
  - PARTIAL           otherwise

Blind referee predictions (verbatim from 13:47 PT):
  - P3-P1 (low confidence): DEPTH_OK.
  - P3-P2 (low confidence): fp32 chat50 KL <= 1.25x M2_SPEC4.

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
EXPECTED_REV_E2B_IT = "4adf15748de9e1a0097b6274cee9c15836c41c37"
PAD_ID = int(g1_mod.PAD_ID)
BOS_ID = int(g1_mod.BOS_ID)
EVAL_SCHEMA_VERSION = "gemma4_e2b_it_item_p3_v1"

GROUP_NAME = "P3_CTRL4_PRE19_L15H2"
P3_HEADS: tuple[tuple[int, int], ...] = ((24, 7), (24, 3), (20, 3), (15, 2))
SWAP3_HEADS: tuple[tuple[int, int], ...] = ((24, 7), (24, 3), (20, 3))
ARM_LAYERS: tuple[int, ...] = (15, 20, 24)
FP32_TOUCHED_LAYERS: tuple[int, ...] = (15, 20, 24)  # covers P3 AND S_HEAD_TOP3 (15:1, 24:3, 24:7)
COMMON_FP32_START_LAYER = 15
EXPECTED_4HEAD_PARAMS = 2_359_296  # (512 + 512 + 256 + 256) * 1536

FROZEN_MU = 2000.0
FROZEN_STEPS = 500
EARLY_STEP = 100
MC_SAMPLES = 2
SEEDS_3: tuple[int, int, int] = (101, 102, 103)
KFAC_MC_SEED = int(sha_mod.SEED_SH_KFAC_MC)  # 20262641

TABLE_2_CELLS: tuple[str, str] = ("s3a:table_rows_not_recent", "s3a:table_rows_recent")
HELDOUT_4: tuple[str, ...] = fu_mod.HELDOUT_4
HALF_BARS: dict[str, float] = fu_mod.HALF_BARS

# Unused disjoint bootstrap seeds
SEED_P3_BOOT = 20262866
SEED_P3_VS_M2_BOOT = 20262867
SEED_P3_VS_P2_BOOT = 20262868
SEED_P3_VS_M1_BOOT = 20262869

TOP3_FP32_KL_S101_89851FA = 7.41201968e-05
TOP3_FP32_KL_MEAN_EXACT = 7.60992318e-05
M2_TBL2_NOTE_ROUNDED = 0.745
P2_TBL2_NOTE_ROUNDED = 0.172
P3_KL_MULT_BAR = 1.25

# Frozen upstream SHAs (verified before any GPU work)
EXPECTED_ITEM_M_SCRIPT_SHA = "e4acc435386262562e640a7cbd1022eea8be6db9dca8c8b36da801ad1b95ba4b"
EXPECTED_ITEM_P_SCRIPT_SHA = "fd46771c915981bd2e166d6a841cab6d945975378fea638c782c3aa677bac7a3"
EXPECTED_FU_SCRIPT_SHA = "1dd3cc19716b138e30ca42b42b99d80b42dd5d6f36287a24876f1f5f2fe7863e"
EXPECTED_GNFP_SCRIPT_SHA = "5d469b45e96196501e49f8af6b6805240b182ca467609009735966b5db0e008e"
EXPECTED_KFAC_EXT_SHA = "93e324f126fcb9cb4b2b5a56b63c81f55176dd09aca75e54422af774d3910fab"
EXPECTED_KFAC_P2_SHA = "bbf05227125e180afe0f5286fae3966293438fe35c39f339494e073f942f6cbb"
EXPECTED_KFAC_ITEM_S_SHA = "73f2c45df08339a2551eddce990f730617b497d5303428168c049eb1e7633ef7"
EXPECTED_LABELFREE_6986D01_SHA = "28cfb7a17099ad15059dd1221e978cd01ca8a19d2bf60df9714f9279a04f8b1d"
EXPECTED_XSTRUCT_FULL_SHA = fu_mod.EXPECTED_XSTRUCT_FULL_SHA
EXPECTED_M1_REP_SHA = "c69642dd277679b29ab670c3bf391ecd6305c86a1dca26eef6d69662ece2004a"
EXPECTED_M2_REP_SHA = "98b83dab5eb424dea8ca255385386278fa9159dc28b79e22b2cd6dd8c09901f0"
EXPECTED_P2_REP_SHA = "01a74fa64a49e2186c4963459b1ec1945934c1df455ab430ebf96b8fbbccef70"
EXPECTED_CHAT50_FP32_SHA = "1e19f29f8bb208244218f0454eea84a9d0511b9b4326b2dd1ad7fe9ef34a64eb"
EXPECTED_TOP3_S101_SHA = "b9de102073cd1aa52837d6dd9dab7cf2981f6a63643fd2fcb13858b0cbc8fb41"

VERBATIM_REFEREE_PREDS = {
    "P3-P1": "P3-P1 (low confidence): DEPTH_OK.",
    "P3-P2": "P3-P2 (low confidence): fp32 chat50 KL <= 1.25x M2_SPEC4.",
}


def default_v4_dir() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock"


def default_out_dir() -> Path:
    return Path.home() / "systemone/saved_livesync_ckpts/gemma4_e2b_it_item_p3_ctrl4_pre19_l15h2"


def default_report_path() -> Path:
    return default_v4_dir() / "exploratory_gemma4_e2b_it_item_p3_ctrl4_pre19_l15h2_report.json"


def kfac_paths() -> dict[str, Path]:
    ck = Path.home() / "systemone/saved_livesync_ckpts"
    return {
        "ext": fu_mod.default_ext_kfac_path(),
        "p2": ck / "gemma4_e2b_it_item_p2_ctrl4_post19/shead_kfac_item_p2_L15_18_20_22_24.pt",
        "item_s": ck / "gemma4_e2b_it_item_s_nullspace/shead_kfac_item_s_L15_27_29_verified.pt",
    }


def load_verified_kfac_p3() -> tuple[dict[int, Any], dict[tuple[int, int], Any], dict[str, Any]]:
    """Load A[15,20,24] & G[20:3,24:3,24:7] from 93e324f1 and G[15:2] from 73f2c45d; assert exact 0.0 parity."""
    import torch

    kp = kfac_paths()
    assert old_s2.sha256_file(kp["ext"]) == EXPECTED_KFAC_EXT_SHA
    assert old_s2.sha256_file(kp["p2"]) == EXPECTED_KFAC_P2_SHA
    assert old_s2.sha256_file(kp["item_s"]) == EXPECTED_KFAC_ITEM_S_SHA

    ck_ext = torch.load(kp["ext"], map_location="cpu", weights_only=True)
    ck_p2 = torch.load(kp["p2"], map_location="cpu", weights_only=True)
    ck_s = torch.load(kp["item_s"], map_location="cpu", weights_only=True)

    ext_meta = json.loads(str(ck_ext["meta_json"]))
    assert int(ext_meta["seed"]) == KFAC_MC_SEED
    assert int(ext_meta["n_pos_A"]) == 3168 and int(ext_meta["n_guard_used"]) == 1120
    assert float(ext_meta["max_rel_diff_vs_shead_kfac_all"]) == 0.0

    def _rel(a: Any, b: Any) -> float:
        ad = a.detach().double()
        bd = b.detach().double()
        assert ad.shape == bd.shape, (ad.shape, bd.shape)
        bn = float(bd.norm().item())
        assert bn > 0.0 and math.isfinite(bn), bn
        return float((ad - bd).norm().item() / bn)

    if "meta_json" in ck_p2:
        p2_meta = json.loads(str(ck_p2["meta_json"]))
        if "seed" in p2_meta:
            assert int(p2_meta["seed"]) == KFAC_MC_SEED
    if "meta_json" in ck_s:
        s_meta = json.loads(str(ck_s["meta_json"]))
        if "seed" in s_meta:
            assert int(s_meta["seed"]) == KFAC_MC_SEED

    rel_checks = {
        "A_L15_itemS_vs_ext": _rel(ck_s["A_all"]["15"], ck_ext["A_all"]["15"]),
        "A_L15_itemS_vs_p2": _rel(ck_s["A_all"]["15"], ck_p2["A_all"]["15"]),
        "G_L15H1_itemS_vs_ext": _rel(ck_s["G_all"]["15:1"], ck_ext["G_all"]["15:1"]),
        "G_L15H1_itemS_vs_p2": _rel(ck_s["G_all"]["15:1"], ck_p2["G_all"]["15:1"]),
        "A_L20_p2_vs_ext": _rel(ck_p2["A_all"]["20"], ck_ext["A_all"]["20"]),
        "A_L24_p2_vs_ext": _rel(ck_p2["A_all"]["24"], ck_ext["A_all"]["24"]),
        "G_L20H3_p2_vs_ext": _rel(ck_p2["G_all"]["20:3"], ck_ext["G_all"]["20:3"]),
        "G_L24H3_p2_vs_ext": _rel(ck_p2["G_all"]["24:3"], ck_ext["G_all"]["24:3"]),
        "G_L24H7_p2_vs_ext": _rel(ck_p2["G_all"]["24:7"], ck_ext["G_all"]["24:7"]),
    }
    for k, v in rel_checks.items():
        assert v == 0.0, f"K-FAC parity failed on {k}: {v}"

    sh_A = {li: ck_ext["A_all"][str(li)].detach().float().clone() for li in ARM_LAYERS}
    sh_G = {
        (24, 7): ck_ext["G_all"]["24:7"].detach().float().clone(),
        (24, 3): ck_ext["G_all"]["24:3"].detach().float().clone(),
        (20, 3): ck_ext["G_all"]["20:3"].detach().float().clone(),
        (15, 2): ck_s["G_all"]["15:2"].detach().float().clone(),
    }
    assert tuple(sh_A[15].shape) == (1536, 1536)
    assert tuple(sh_A[20].shape) == (1536, 1536)
    assert tuple(sh_A[24].shape) == (1536, 1536)
    assert tuple(sh_G[(15, 2)].shape) == (256, 256)
    assert tuple(sh_G[(20, 3)].shape) == (256, 256)
    assert tuple(sh_G[(24, 3)].shape) == (512, 512)
    assert tuple(sh_G[(24, 7)].shape) == (512, 512)
    for li in ARM_LAYERS:
        an = float(sh_A[li].double().norm().item())
        assert an > 0.0 and math.isfinite(an), (li, an)
    for lh in P3_HEADS:
        gn = float(sh_G[lh].double().norm().item())
        assert gn > 0.0 and math.isfinite(gn), (lh, gn)
    del ck_ext, ck_p2, ck_s

    meta = {
        "sources": {
            "A_15_20_24_and_G_20_24": {"basename": kp["ext"].name, "sha256": EXPECTED_KFAC_EXT_SHA},
            "G_15_2": {"basename": kp["item_s"].name, "sha256": EXPECTED_KFAC_ITEM_S_SHA},
            "cross_check_p2": {"basename": kp["p2"].name, "sha256": EXPECTED_KFAC_P2_SHA},
        },
        "seed": KFAC_MC_SEED,
        "mc_samples": MC_SAMPLES,
        "n_pos_A": 3168,
        "n_guard_used": 1120,
        "all_14_xstruct_cells": True,
        "exact_rel_diffs": rel_checks,
        "max_rel_diff_across_all_shared": max(rel_checks.values()),
    }
    return sh_A, sh_G, meta


def classify_p3_label(tbl2_mean_unrounded: float, m2_tbl2_exact: float, m2_tbl2_report: float) -> dict[str, Any]:
    """Exact 13:47 PT P3 label rule: DEPTH_OK if >= M2 - 0.10; IDENTITY_SPECIFIC if <= M2 - 0.20; else PARTIAL."""
    def _lbl(val: float, ref: float) -> str:
        if val >= ref - 0.10 - 1e-15:
            return "DEPTH_OK"
        if val <= ref - 0.20 + 1e-15:
            return "IDENTITY_SPECIFIC"
        return "PARTIAL"

    l_exact = _lbl(tbl2_mean_unrounded, m2_tbl2_exact)
    l_rep = _lbl(tbl2_mean_unrounded, m2_tbl2_report)
    l_round = _lbl(tbl2_mean_unrounded, M2_TBL2_NOTE_ROUNDED)
    return {
        "registered_label": l_exact,
        "label_vs_m2_report_0p74479": l_rep,
        "label_vs_rounded_0p745_note": l_round,
        "all_three_refs_agree": (l_exact == l_rep == l_round),
        "observed_table_rows_2": round(tbl2_mean_unrounded, 6),
        "observed_table_rows_2_unrounded": tbl2_mean_unrounded,
        "m2_table_rows_2_exact_unrounded": m2_tbl2_exact,
        "diff_p3_minus_m2_exact": round(tbl2_mean_unrounded - m2_tbl2_exact, 6),
        "thresholds_exact": {
            "depth_ok_ge": round(m2_tbl2_exact - 0.10, 6),
            "identity_specific_le": round(m2_tbl2_exact - 0.20, 6),
        },
        "thresholds_rounded_0p745": {
            "depth_ok_ge": round(M2_TBL2_NOTE_ROUNDED - 0.10, 6),
            "identity_specific_le": round(M2_TBL2_NOTE_ROUNDED - 0.20, 6),
        },
    }


def score_referee_p3(label_info: dict[str, Any], p3_kl_unrounded: float, m2_kl_unrounded: float) -> dict[str, Any]:
    """Score verbatim blind 13:47 PT referee predictions P3-P1 & P3-P2 (both low confidence)."""
    assert m2_kl_unrounded > 0.0 and math.isfinite(m2_kl_unrounded)
    assert p3_kl_unrounded >= 0.0 and math.isfinite(p3_kl_unrounded)
    p1_hit = (str(label_info["registered_label"]) == "DEPTH_OK")
    ratio_kl = p3_kl_unrounded / m2_kl_unrounded
    p2_hit = bool(p3_kl_unrounded <= P3_KL_MULT_BAR * m2_kl_unrounded + 1e-20)
    nm = int(p1_hit) + int(p2_hit)
    return {
        "status": "BLIND_BEFORE_PREREG_AND_RUN",
        "authority": "AUTHOR'S NOTE 2026-12-08 13:47 PT Item P3",
        "n_matched": nm,
        "n_total": 2,
        "score_str": f"{nm}/2",
        "overall_match": (nm == 2),
        "checks": {
            "P3_P1_DEPTH_OK_low_conf": {
                "verbatim": VERBATIM_REFEREE_PREDS["P3-P1"],
                "confidence": "low",
                "match": p1_hit,
                "observed_label": label_info["registered_label"],
                "observed_table_rows_2": label_info["observed_table_rows_2"],
                "depth_ok_ge_exact": label_info["thresholds_exact"]["depth_ok_ge"],
            },
            "P3_P2_fp32_kl_le_1p25x_M2_low_conf": {
                "verbatim": VERBATIM_REFEREE_PREDS["P3-P2"],
                "confidence": "low",
                "match": p2_hit,
                "observed_fp32_kl": float(f"{p3_kl_unrounded:.8e}"),
                "m2_fp32_kl": float(f"{m2_kl_unrounded:.8e}"),
                "ratio_p3_over_m2": round(ratio_kl, 6),
                "bar_mult_le": P3_KL_MULT_BAR,
            },
        },
    }


def summarize_l15h2_from_6986d01(lf_rep: dict[str, Any]) -> dict[str, Any]:
    by_name = {str(h["head"]): h for h in lf_rep["all_160_heads"]}
    out = {}
    for hn in ("L15H2", "L18H7", "L22H3", "L15H1", "L24H7", "L24H3", "L20H3"):
        h = by_name[hn]
        out[hn] = {
            "layer": int(h["layer"]),
            "h": int(h["h"]),
            "type": str(h["type"]),
            "head_dim": int(h["head_dim"]),
            "n_params": int(h["n_params"]),
            "S_freq": float(h["S_freq"]),
            "rank_S_freq": int(h["rank_S_freq"]),
            "S_unif": float(h["S_unif"]),
            "rank_S_unif": int(h["rank_S_unif"]),
            "S_real": float(h["S_real"]),
            "rank_S_real": int(h["rank_S_real"]),
        }
    assert out["L15H2"]["type"] == "sliding_attention" and out["L15H2"]["head_dim"] == 256
    assert out["L18H7"]["type"] == "sliding_attention" and out["L18H7"]["head_dim"] == 256
    return out


def mode_self_test() -> None:
    import torch

    assert REV_E2B_IT == EXPECTED_REV_E2B_IT
    seeds = (SEED_P3_BOOT, SEED_P3_VS_M2_BOOT, SEED_P3_VS_P2_BOOT, SEED_P3_VS_M1_BOOT)
    assert len(set(seeds)) == 4 and min(seeds) == 20262866 and max(seeds) == 20262869
    assert KFAC_MC_SEED == 20262641

    # Verify exact 4-head weight match = 2,359,296 & exact single-head swap L18H7 -> L15H2 vs M2_SPEC4
    spec4_heads = ((24, 7), (24, 3), (20, 3), (18, 7))
    assert set(spec4_heads) - set(P3_HEADS) == {(18, 7)}
    assert set(P3_HEADS) - set(spec4_heads) == {(15, 2)}
    n_p = sum((512 if l in (4, 9, 14, 19, 24, 29, 34) else 256) * 1536 for l, _ in P3_HEADS)
    assert n_p == EXPECTED_4HEAD_PARAMS and len(set(P3_HEADS)) == 4
    assert hasattr(v0935, "WEAK_8_CELLS") and len(v0935.WEAK_8_CELLS) == 8

    # Label & referee boundary checks (note DEPTH_OK is one-sided >= M2 - 0.10!)
    m2_ex = 715.0 / 960.0  # 0.7447916666...
    assert classify_p3_label(m2_ex + 0.15, m2_ex, 0.74479)["registered_label"] == "DEPTH_OK"
    assert classify_p3_label(m2_ex - 0.10, m2_ex, 0.74479)["registered_label"] == "DEPTH_OK"
    assert classify_p3_label(619.0 / 960.0, m2_ex, 0.74479)["registered_label"] == "DEPTH_OK"
    assert classify_p3_label(618.0 / 960.0, m2_ex, 0.74479)["registered_label"] == "PARTIAL"
    assert classify_p3_label(m2_ex - 0.15, m2_ex, 0.74479)["registered_label"] == "PARTIAL"
    assert classify_p3_label(524.0 / 960.0, m2_ex, 0.74479)["registered_label"] == "PARTIAL"
    assert classify_p3_label(523.0 / 960.0, m2_ex, 0.74479)["registered_label"] == "IDENTITY_SPECIFIC"
    assert classify_p3_label(m2_ex - 0.20, m2_ex, 0.74479)["registered_label"] == "IDENTITY_SPECIFIC"
    assert classify_p3_label(0.172, m2_ex, 0.74479)["registered_label"] == "IDENTITY_SPECIFIC"
    rs_ok = score_referee_p3(classify_p3_label(0.70, m2_ex, 0.74479), 1.25 * 2.74e-5, 2.74e-5)
    assert rs_ok["score_str"] == "2/2"
    rs_1 = score_referee_p3(classify_p3_label(0.70, m2_ex, 0.74479), 1.251 * 2.74e-5, 2.74e-5)
    assert rs_1["score_str"] == "1/2"
    rs_0 = score_referee_p3(classify_p3_label(0.60, m2_ex, 0.74479), 1.30 * 2.74e-5, 2.74e-5)
    assert rs_0["score_str"] == "0/2"

    # Frozen upstream scripts, reports, preds, & exact 0.0 K-FAC parity across 93e324f1 / bbf05227 / 73f2c45d
    v4 = default_v4_dir()
    assert old_s2.sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_item_m_swap3_spec4_cuda.py") == EXPECTED_ITEM_M_SCRIPT_SHA
    assert old_s2.sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_item_p_spec4_broad_ctrl4_cuda.py") == EXPECTED_ITEM_P_SCRIPT_SHA
    assert old_s2.sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_shead_followups_cuda.py") == EXPECTED_FU_SCRIPT_SHA
    assert old_s2.sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_gradnorm_top3_chat50_fp32_cuda.py") == EXPECTED_GNFP_SCRIPT_SHA
    lf_p = v4 / "exploratory_gemma4_e2b_it_shead_labelfree_report.json"
    m1_p = v4 / "exploratory_gemma4_e2b_it_item_m1_swap3_report.json"
    m2_p = v4 / "exploratory_gemma4_e2b_it_item_m2_spec4_report.json"
    p2_p = v4 / "exploratory_gemma4_e2b_it_item_p2_ctrl4_post19_report.json"
    assert old_s2.sha256_file(lf_p) == EXPECTED_LABELFREE_6986D01_SHA
    assert old_s2.sha256_file(m1_p) == EXPECTED_M1_REP_SHA
    assert old_s2.sha256_file(m2_p) == EXPECTED_M2_REP_SHA
    assert old_s2.sha256_file(p2_p) == EXPECTED_P2_REP_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_chat50_fp32_report.json") == EXPECTED_CHAT50_FP32_SHA
    assert old_s2.sha256_file(v0935.default_chat50_path()) == v0935.EXPECTED_CHAT50_SHA

    # Validate upstream report schemas & anchor numbers pre-GPU
    m2_j = json.loads(m2_p.read_text(encoding="utf-8"))
    m2_t2 = float(m2_j["step_500_group_summary"]["table_rows_2_primary"])
    assert abs(m2_t2 - 0.74479) < 1e-4 and round(m2_t2, 3) == M2_TBL2_NOTE_ROUNDED
    m2_kl_s = [float(m2_j["chat50_fp32_primary"]["per_seed_step500"][f"s{s}"]["mean_kl_first32_full_vocab"]) for s in SEEDS_3]
    m2_kl_sum = float(m2_j["chat50_fp32_primary"]["summary_3seed"]["mean_kl_first32_full_vocab_mean"])
    assert abs(float(np.mean(m2_kl_s)) - m2_kl_sum) < 1e-11
    assert abs(m2_kl_sum - 2.74049666e-5) < 1e-9
    p2_j = json.loads(p2_p.read_text(encoding="utf-8"))
    p2_t2 = float(p2_j["step_500_group_summary"]["table_rows_2_primary"])
    assert abs(p2_t2 - 0.17188) < 1e-4 and round(p2_t2, 3) == P2_TBL2_NOTE_ROUNDED
    p2_sha = str(p2_j["frozen_config"]["train_ids_sha256"])
    assert p2_j["frozen_config"]["mix"] == "c67f00ed" and len(p2_sha) == 64
    int(p2_sha, 16)
    _ = float(p2_j["step_500_group_summary"]["aggregates_by_form"]["free"]["WEAK_8"]["mean"])
    _ = float(p2_j["chat50_fp32_primary"]["summary_3seed"]["mean_kl_first32_full_vocab_mean"])
    m1_j = json.loads(m1_p.read_text(encoding="utf-8"))
    assert abs(float(m1_j["step_500_group_summary"]["table_rows_2_primary"]) - 0.09271) < 1e-4
    assert abs(float(m1_j["chat50_fp32_primary"]["summary_3seed"]["mean_kl_first32_full_vocab_mean"]) - 3.34145e-5) < 1e-9

    ck = Path.home() / "systemone/saved_livesync_ckpts"
    assert old_s2.sha256_file(ck / "gemma4_e2b_it_shead_arm/delta_S_HEAD_TOP3_s101.pt") == EXPECTED_TOP3_S101_SHA
    for s in SEEDS_3:
        assert (ck / f"gemma4_e2b_it_shead_arm/delta_S_HEAD_TOP3_s{s}.pt").is_file()
        assert (ck / f"gemma4_e2b_it_item_m2_spec4/preds_M2_SPEC4_s{s}_pri.npy").is_file()
        assert (ck / f"gemma4_e2b_it_item_m2_spec4/delta_M2_SPEC4_s{s}.pt").is_file()
        assert (ck / f"gemma4_e2b_it_item_p2_ctrl4_post19/preds_P2_CTRL4_POST19_s{s}_pri.npy").is_file()
        assert (ck / f"gemma4_e2b_it_item_p2_ctrl4_post19/delta_P2_CTRL4_POST19_s{s}.pt").is_file()
        assert (ck / f"gemma4_e2b_it_item_m1_swap3/preds_M1_SWAP3_s{s}_pri.npy").is_file()
        assert (ck / f"gemma4_e2b_it_item_m1_swap3/delta_M1_SWAP3_s{s}.pt").is_file()

    sh_A, sh_G, kmeta = load_verified_kfac_p3()
    assert kmeta["max_rel_diff_across_all_shared"] == 0.0
    for li in ARM_LAYERS:
        tc_mod.check_sym_psd(sh_A[li], f"sh_A[{li}]")
    for lh in P3_HEADS:
        tc_mod.check_sym_psd(sh_G[lh], f"sh_G[{lh[0]}:{lh[1]}]")
    del sh_A, sh_G

    hmeta = summarize_l15h2_from_6986d01(json.loads(lf_p.read_text(encoding="utf-8")))

    with tempfile.TemporaryDirectory() as td:
        tp_j = Path(td) / "t.json"
        old_s2.atomic_write_json(tp_j, {"ok": True})
        assert json.loads(tp_j.read_text(encoding="utf-8"))["ok"] is True
        tp_pt = Path(td) / "t.pt"
        old_s2.atomic_torch_save(tp_pt, {"x": torch.zeros(2)})
        assert torch.load(tp_pt, map_location="cpu", weights_only=True)["x"].shape == (2,)

    caught = False
    try:
        json.dumps({"x": float("nan")}, allow_nan=False)
    except ValueError:
        caught = True
    assert caught

    print(
        f"SELF_TEST_OK: Item P3 ({GROUP_NAME}) | heads={[f'L{l}H{h}' for l, h in P3_HEADS]} params={EXPECTED_4HEAD_PARAMS} | "
        "K-FAC max_rel=0.0 (93e324f1+73f2c45d+bbf05227, PSD OK) | "
        f"L15H2 S_freq=#{hmeta['L15H2']['rank_S_freq']} S_real=#{hmeta['L15H2']['rank_S_real']} | "
        f"seeds={seeds} | upstream schemas, labels & referee OK."
    )


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    t0 = time.time()
    assert platform.system() == "Linux", "HARD_BLOCK: runs on Linux CUDA host!"
    assert torch.cuda.is_available()
    assert REV_E2B_IT == EXPECTED_REV_E2B_IT

    # Explicitly disable TF32 throughout (13:47 PT)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    v4 = default_v4_dir()
    ck_root = Path.home() / "systemone/saved_livesync_ckpts"
    out_dir = default_out_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_path = Path(args.report_path) if args.report_path else default_report_path()
    assert "paper" not in rep_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    rep_path.parent.mkdir(parents=True, exist_ok=True)

    # Verify frozen upstream scripts & reports
    assert old_s2.sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_item_m_swap3_spec4_cuda.py") == EXPECTED_ITEM_M_SCRIPT_SHA
    assert old_s2.sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_item_p_spec4_broad_ctrl4_cuda.py") == EXPECTED_ITEM_P_SCRIPT_SHA
    assert old_s2.sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_shead_followups_cuda.py") == EXPECTED_FU_SCRIPT_SHA
    assert old_s2.sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_gradnorm_top3_chat50_fp32_cuda.py") == EXPECTED_GNFP_SCRIPT_SHA

    lf_p = v4 / "exploratory_gemma4_e2b_it_shead_labelfree_report.json"
    m1_p = v4 / "exploratory_gemma4_e2b_it_item_m1_swap3_report.json"
    m2_p = v4 / "exploratory_gemma4_e2b_it_item_m2_spec4_report.json"
    p2_p = v4 / "exploratory_gemma4_e2b_it_item_p2_ctrl4_post19_report.json"
    c50_p = v4 / "exploratory_gemma4_e2b_it_chat50_fp32_report.json"
    assert old_s2.sha256_file(lf_p) == EXPECTED_LABELFREE_6986D01_SHA
    assert old_s2.sha256_file(m1_p) == EXPECTED_M1_REP_SHA
    assert old_s2.sha256_file(m2_p) == EXPECTED_M2_REP_SHA
    assert old_s2.sha256_file(p2_p) == EXPECTED_P2_REP_SHA
    assert old_s2.sha256_file(c50_p) == EXPECTED_CHAT50_FP32_SHA

    lf_rep = json.loads(lf_p.read_text(encoding="utf-8"))
    m1_rep = json.loads(m1_p.read_text(encoding="utf-8"))
    m2_rep = json.loads(m2_p.read_text(encoding="utf-8"))
    p2_rep = json.loads(p2_p.read_text(encoding="utf-8"))
    head_meta_6986 = summarize_l15h2_from_6986d01(lf_rep)

    # Load verified K-FAC (0.0 exact parity across 93e324f1, bbf05227, 73f2c45d; all 14 X_struct cells)
    sh_A, sh_G, kfac_meta = load_verified_kfac_p3()
    psd_audit = {
        "A": {f"L{li}": tc_mod.check_sym_psd(sh_A[li], f"sh_A[{li}]") for li in ARM_LAYERS},
        "G": {f"L{l}H{h}": tc_mod.check_sym_psd(sh_G[(l, h)], f"sh_G[{l}:{h}]") for l, h in P3_HEADS},
    }
    print("[K-FAC P3] Loaded 93e324f1 + 73f2c45d (G[15:2]) | max_rel_diff=0.0 | PSD OK", flush=True)

    # Tokenizers & deterministic datasets (exact M2 SPEC4 c67f00ed mix = 8,000 items)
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

    tr_ids = mix["nc_ids"]
    tr_ans = [int(x) for x in mix["nc_ans"]]
    assert len(tr_ids) == 8000 and len(tr_ans) == 8000
    tr_ids_sha = v0935.sha256_id_lists(tr_ids)
    rng_base = int(v0935.SEED_TRAIN_BASE_NC)
    # Verify exact match to P2's c67f00ed training mix SHA256!
    assert tr_ids_sha == str(p2_rep["frozen_config"]["train_ids_sha256"]), (tr_ids_sha, p2_rep["frozen_config"]["train_ids_sha256"])
    xs_ids, xs_tags, _ = tb_mod.build_fresh_xstruct_nontest(gtok, set(raw_prompts))
    assert v0935.sha256_id_lists(xs_ids) == EXPECTED_XSTRUCT_FULL_SHA
    assert len(set(xs_tags)) == 14 and len(xs_ids) == 1120
    assert len({tuple(x) for x in xs_ids} & {tuple(x) for x in tr_ids}) == 0
    del mix, xs_ids, xs_tags
    print(f"[{GROUP_NAME}] c67f00ed n=8000 sha={tr_ids_sha[:12]} (matches P2 exact) | 14-cell X_struct (1120) 0 overlap.", flush=True)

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
    print(f"[MODEL] Loading google/gemma-4-E2B-it@{REV_E2B_IT[:12]} for {GROUP_NAME} (TF32=False)...", flush=True)
    model, lm, layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    del p
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    sc_val = float(softcap)
    assert abs(sc_val - 30.0) < 1e-6

    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, ARM_LAYERS)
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
        an = f"{GROUP_NAME}_s{s}_step100"
        ep = out_dir / f"eval_{an}.json"
        dsha = old_s2.sha256_file(dp100)
        if ep.exists():
            ec = json.loads(ep.read_text(encoding="utf-8"))
            if ec.get("schema_version") == EVAL_SCHEMA_VERSION and ec.get("delta_sha256") == dsha:
                print(f"  [EVAL100 SKIP] {an}: cached", flush=True)
                return ec
        te = time.time()
        ai = old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dp100)
        iv = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(P3_HEADS))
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
            "schema_version": EVAL_SCHEMA_VERSION, "arm": an, "group": GROUP_NAME, "seed": s, "step": EARLY_STEP,
            "heads": [f"L{l}H{h}" for l, h in P3_HEADS], "delta_l2": tm100["delta_l2"], "delta_sha256": dsha,
            "fisher_pen_all": tm100["final_fisher_pen_all"],
            "per_head_l2": tm100.get("per_head_l2", {}), "per_head_fpen": tm100.get("per_head_fpen", {}),
            "apply_info": ai, "invariance": iv,
            "wt2_bos_nll": round(w_bos, 6), "d_wt2_bos_nll": round(w_bos - u_wt2_bos, 6),
            "wt2_raw_nll": round(w_raw, 6), "d_wt2_raw_nll": round(w_raw - u_wt2_raw, 6),
            "chat_cost_50": cc_r,
            "forms": {"primary": sc_p, "raw": sc_r, "q_near": sc_q},
            "elapsed_eval_sec": round(time.time() - te, 2),
        }
        json.dumps(rec, allow_nan=False)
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

    # 1. Train & evaluate 3 seeds (Q-row-only asserted on every step-100 & step-500 delta)
    recs_100: list[dict[str, Any]] = []
    recs_500: list[dict[str, Any]] = []
    delta_shas_all: dict[str, str] = {}

    for ji, s in enumerate(SEEDS_3, 1):
        an = f"{GROUP_NAME}_s{s}"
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
                f"[TRAIN {ji}/3] {an} mix=c67f00ed rng={rng_base + s} "
                f"mu={FROZEN_MU:g} (SUMMED) steps={FROZEN_STEPS} n_params={EXPECTED_4HEAD_PARAMS}...",
                flush=True,
            )
            tm100, tm500 = fu_mod.train_one_kfac_delta_general(
                an, GROUP_NAME, s, P3_HEADS, EXPECTED_4HEAD_PARAMS, tr_ids, tr_ans, sh_A, sh_G,
                FROZEN_MU, FROZEN_STEPS, EARLY_STEP, lm, W_lm, sc_val, orig_snap,
                dp100, dp500, rng_base + s, dev,
            )
            print(
                f"  [SAVED] {an} L2_100={tm100['delta_l2']:.4f} L2_500={tm500['delta_l2']:.4f} "
                f"fpen500={tm500['final_fisher_pen_all']:.2e} peak={tm500['peak_vram_gb']:.2f}GB ({tm500['elapsed_train_sec']:.1f}s)",
                flush=True,
            )
        assert torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cudnn.allow_tf32 is False
        itm_mod.assert_q_row_only(dp100, P3_HEADS, EXPECTED_4HEAD_PARAMS)
        itm_mod.assert_q_row_only(dp500, P3_HEADS, EXPECTED_4HEAD_PARAMS)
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
            iv = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(P3_HEADS))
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
                "schema_version": EVAL_SCHEMA_VERSION, "arm": an, "group": GROUP_NAME, "seed": s, "step": FROZEN_STEPS,
                "heads": [f"L{l}H{h}" for l, h in P3_HEADS], "delta_l2": tm500["delta_l2"], "delta_sha256": dsha500,
                "train_meta": tm500, "apply_info": ai, "invariance": iv,
                "wt2_bos_nll": round(w_bos, 6), "d_wt2_bos_nll": round(w_bos - u_wt2_bos, 6),
                "wt2_raw_nll": round(w_raw, 6), "d_wt2_raw_nll": round(w_raw - u_wt2_raw, 6),
                "dev_kl_raw_bos": round(dk_r, 6), "dev_kl_template": round(dk_t, 6),
                "chat_cost_50": cc_r, "free_replies_sha256": fre_sha,
                "e2_tables": e2_r, "g1h_primary": g1h_r,
                "forms": {"primary": sc_p, "raw": sc_r, "free": sc_f, "q_near": sc_q},
                "elapsed_eval_sec": round(time.time() - te, 2),
            }
            json.dumps(rec, allow_nan=False)
            old_s2.atomic_write_json(ep500, rec)
            recs_500.append(rec)
            ap = v0935.compute_aggregates(sc_p)
            af = v0935.compute_aggregates(sc_f)
            aq = v0935.compute_aggregates(sc_q)
            tbl2 = 0.5 * (sc_p[TABLE_2_CELLS[0]]["acc"] + sc_p[TABLE_2_CELLS[1]]["acc"])
            print(
                f"  [EVAL500 OK] {an}: W8={ap['WEAK_8']:.4f} W6={ap['WEAK_6']:.4f} freeW8={af['WEAK_8']:.4f} "
                f"qnW8={aq['WEAK_8']:.4f} tbl2={tbl2:.3f} sV1={sc_p['scope_V1:py_nocmt']['acc']:.3f} "
                f"acA(HO)={sc_p['c2:alias_chain:A']['acc']:.3f} acB(HO)={sc_p['c2:alias_chain:B']['acc']:.3f} "
                f"fabB(HO)={sc_p['c2:func_arg_binding:B']['acc']:.3f} "
                f"dWTb={w_bos-u_wt2_bos:+.6f} dWTr={w_raw-u_wt2_raw:+.6f} ({rec['elapsed_eval_sec']:.1f}s)",
                flush=True,
            )

    # 2. Primary IEEE fp32 L15-tail chat50 KL + id48 + post-hoc zeroed per-head solos
    print(f"\n[FP32 CHAT50] Building shared L15 IEEE fp32 tail (allow_tf32=False, touched={FP32_TOUCHED_LAYERS})...", flush=True)
    ctx = c50_mod.build_chat50_fp32_context(
        model, lm, W_lm, sc_val, gtok, chat50_ids, ref_chat_cache,
        FP32_TOUCHED_LAYERS, COMMON_FP32_START_LAYER, dev, batch_size=10,
    )
    z_chk = c50_mod.eval_chat50_fp32_cached(ctx, lm, {}, dev, scale=0.0)
    assert z_chk["mean_kl_first32_full_vocab"] == 0.0 and z_chk["frac_identical_tok_seq_48"] == 1.0

    t3_dir = ck_root / "gemma4_e2b_it_shead_arm"
    t3_p = t3_dir / "delta_S_HEAD_TOP3_s101.pt"
    assert old_s2.sha256_file(t3_p) == EXPECTED_TOP3_S101_SHA
    dq_t3_101, _, t3_101_sha = d0_mod.load_delta_dq(t3_p)
    r_t3_101 = c50_mod.eval_chat50_fp32_cached(ctx, lm, dq_t3_101, dev, scale=1.0)
    del dq_t3_101
    p_diff = abs(float(r_t3_101["mean_kl_first32_full_vocab"]) - TOP3_FP32_KL_S101_89851FA)
    assert p_diff < 1e-10, (r_t3_101["mean_kl_first32_full_vocab"], p_diff)
    print(f"  [PARITY vs 89851fa] S_HEAD_TOP3 s101 fp32_kl={r_t3_101['mean_kl_first32_full_vocab']:.8e} abs_diff={p_diff:.3e} PASS", flush=True)

    fp_per_seed: dict[str, Any] = {}
    fp_solos: dict[str, dict[str, Any]] = {f"L{l}H{h}": {} for l, h in P3_HEADS}
    fp_add: dict[str, Any] = {}
    for s in SEEDS_3:
        dp = out_dir / f"delta_{GROUP_NAME}_s{s}.pt"
        dq, _, _ = d0_mod.load_delta_dq(dp)
        res = c50_mod.eval_chat50_fp32_cached(ctx, lm, dq, dev, scale=1.0)
        fp_per_seed[f"s{s}"] = res
        jkl = float(res["mean_kl_first32_full_vocab"])
        sum_s = 0.0
        for lh in P3_HEADS:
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
            f"  [FP32 {GROUP_NAME} s{s}] kl={jkl:.6e} id48={res['frac_identical_tok_seq_48']:.2f} | solos: "
            + ", ".join(f"L{l}H{h}={fp_solos[f'L{l}H{h}'][f's{s}']['share_of_joint_kl']*100:.1f}%" for l, h in P3_HEADS)
            + f" (sum/joint={fp_add[f's{s}']['ratio_sum_over_joint']:.3f}x)",
            flush=True,
        )
        del dq
    dq100, _, _ = d0_mod.load_delta_dq(out_dir / f"delta_{GROUP_NAME}_s101_step100.pt")
    fp_s101_100 = c50_mod.eval_chat50_fp32_cached(ctx, lm, dq100, dev, scale=1.0)
    del dq100

    fp_ctx_meta = dict(ctx["meta"])
    c50_mod.release_chat50_fp32_context(ctx)
    del ctx, orig_snap, dev_ref_raw, dev_ref_tpl, ref_chat_cache, W_lm, lm_head, _norm, layers, lm, model, softcap, sh_A, sh_G
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    resid_mb = round(torch.cuda.memory_allocated(dev) / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB"

    fp_sum3 = gnfp_mod.summarize_3seed_fp32(fp_per_seed)
    fp_solos_sum = {}
    for l, h in P3_HEADS:
        hn = f"L{l}H{h}"
        ss = gnfp_mod.summarize_3seed_fp32(fp_solos[hn])
        ss["head_l2_mean"] = round(float(np.mean([fp_solos[hn][f"s{s}"]["head_l2_fp32"] for s in SEEDS_3])), 6)
        ss["mean_share_of_joint_kl"] = round(float(np.mean([fp_solos[hn][f"s{s}"]["share_of_joint_kl"] for s in SEEDS_3])), 5)
        fp_solos_sum[hn] = ss
    fp_kl_mean_unrounded = float(np.mean([float(fp_per_seed[f"s{s}"]["mean_kl_first32_full_vocab"]) for s in SEEDS_3]))

    # 3. Summaries, cost bars, 7-class chain errors, paired bootstraps vs M2_SPEC4, P2_CTRL4_POST19, M1_SWAP3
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
        "group": GROUP_NAME, "step": EARLY_STEP,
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
    gs500 = fu_mod.summarize_group_any_n(GROUP_NAME, P3_HEADS, recs_500, unt_aggs, u_wt2_bos, u_wt2_raw)
    gs500["mix"] = "c67f00ed"
    cb500 = v0935.evaluate_cost_bars(unt_pri, [r["forms"]["primary"] for r in recs_500], [float(r["d_wt2_bos_nll"]) for r in recs_500], u_wt2_bos)

    ho_bars: dict[str, Any] = {}
    for c, hb in HALF_BARS.items():
        d = round(float(unt_pri[c]["acc"]) - float(gs500["cell_means_primary"][c]["mean"]), 5)
        ds = [round(float(unt_pri[c]["acc"]) - float(x), 5) for x in gs500["cell_means_primary"][c]["seeds"]]
        ho_bars[c] = {
            "status_in_mix": "strictly_held_out",
            "untouched": round(float(unt_pri[c]["acc"]), 5),
            "acc_mean": gs500["cell_means_primary"][c]["mean"],
            "drop_mean": d, "drop_seeds": ds, "half_bar": hb,
            "below_half_mean": d < hb, "n_seeds_below_half": sum(x < hb for x in ds),
        }
    ho_bars["max_stayout_drop_mean"] = float(cb500["stay_out_8"]["max_observed_drop_mean"])

    ac_bd: dict[str, Any] = {}
    ho_boot: dict[str, Any] = {}
    brng = np.random.default_rng(SEED_P3_BOOT)
    for cn in HELDOUT_4:
        ix = np.asarray(slice_indices[cn], dtype=np.int64)
        ok_u = (t1_p0[ix] == ans_arr[ix]).astype(np.float64)
        ps = [np.load(out_dir / f"preds_{GROUP_NAME}_s{s}_pri.npy").astype(np.int64)[ix] for s in SEEDS_3]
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

    m2_dir = ck_root / "gemma4_e2b_it_item_m2_spec4"
    p2_dir = ck_root / "gemma4_e2b_it_item_p2_ctrl4_post19"
    m1_dir = ck_root / "gemma4_e2b_it_item_m1_swap3"

    ix_t2 = np.concatenate([np.asarray(slice_indices[c], dtype=np.int64) for c in TABLE_2_CELLS])
    assert len(ix_t2) == 320
    p3_tbl2_hits = sum(int((np.load(out_dir / f"preds_{GROUP_NAME}_s{s}_pri.npy").astype(np.int64)[ix_t2] == ans_arr[ix_t2]).sum()) for s in SEEDS_3)
    p3_tbl2_exact = p3_tbl2_hits / float(len(SEEDS_3) * len(ix_t2))
    m2_tbl2_hits = sum(int((np.load(m2_dir / f"preds_M2_SPEC4_s{s}_pri.npy").astype(np.int64)[ix_t2] == ans_arr[ix_t2]).sum()) for s in SEEDS_3)
    m2_tbl2_exact = m2_tbl2_hits / float(len(SEEDS_3) * len(ix_t2))
    p2_tbl2_hits = sum(int((np.load(p2_dir / f"preds_P2_CTRL4_POST19_s{s}_pri.npy").astype(np.int64)[ix_t2] == ans_arr[ix_t2]).sum()) for s in SEEDS_3)
    p2_tbl2_exact = p2_tbl2_hits / float(len(SEEDS_3) * len(ix_t2))

    assert abs(p3_tbl2_exact - float(gs500["table_rows_2_primary"])) < 2e-5, (p3_tbl2_exact, gs500["table_rows_2_primary"])
    m2_gs = m2_rep["step_500_group_summary"]
    m2_tbl2_rep = float(m2_gs["table_rows_2_primary"])
    assert abs(m2_tbl2_exact - m2_tbl2_rep) < 2e-5, (m2_tbl2_exact, m2_tbl2_rep)
    p2_gs = p2_rep["step_500_group_summary"]
    p2_tbl2_rep = float(p2_gs["table_rows_2_primary"])
    assert abs(p2_tbl2_exact - p2_tbl2_rep) < 2e-5, (p2_tbl2_exact, p2_tbl2_rep)
    m1_gs = m1_rep["step_500_group_summary"]

    m2_kl_exact = float(np.mean([float(m2_rep["chat50_fp32_primary"]["per_seed_step500"][f"s{s}"]["mean_kl_first32_full_vocab"]) for s in SEEDS_3]))
    m2_kl_rep = float(m2_rep["chat50_fp32_primary"]["summary_3seed"]["mean_kl_first32_full_vocab_mean"])
    assert abs(m2_kl_exact - m2_kl_rep) < 1e-11, (m2_kl_exact, m2_kl_rep)
    p2_kl_rep = float(p2_rep["chat50_fp32_primary"]["summary_3seed"]["mean_kl_first32_full_vocab_mean"])
    m1_kl_rep = float(m1_rep["chat50_fp32_primary"]["summary_3seed"]["mean_kl_first32_full_vocab_mean"])

    def _paired_vs_arm(ref_dir: Path, ref_gn: str, seed_b: int, label_key: str) -> dict[str, Any]:
        prng = np.random.default_rng(seed_b)
        cells = ("s3a:table_rows_not_recent", "s3a:table_rows_recent", "scope_V1:py_nocmt", "c2:alias_chain:A", "c2:alias_chain:B", "c2:func_arg_binding:B")
        out_c: dict[str, Any] = {}
        for cn in cells:
            ix = np.asarray(slice_indices[cn], dtype=np.int64)
            ok_r = np.mean([(np.load(ref_dir / f"preds_{ref_gn}_s{s}_pri.npy").astype(np.int64)[ix] == ans_arr[ix]).astype(np.float64) for s in SEEDS_3], axis=0)
            ok_e = np.mean([(np.load(out_dir / f"preds_{GROUP_NAME}_s{s}_pri.npy").astype(np.int64)[ix] == ans_arr[ix]).astype(np.float64) for s in SEEDS_3], axis=0)
            out_c[cn] = qc_mod.paired_item_boot(ok_e, ok_r, prng)
        ok_rt = np.mean([(np.load(ref_dir / f"preds_{ref_gn}_s{s}_pri.npy").astype(np.int64)[ix_t2] == ans_arr[ix_t2]).astype(np.float64) for s in SEEDS_3], axis=0)
        ok_et = np.mean([(np.load(out_dir / f"preds_{GROUP_NAME}_s{s}_pri.npy").astype(np.int64)[ix_t2] == ans_arr[ix_t2]).astype(np.float64) for s in SEEDS_3], axis=0)
        ix_w8 = np.concatenate([np.asarray(slice_indices[c], dtype=np.int64) for c in v0935.WEAK_8_CELLS])
        ok_rw = np.mean([(np.load(ref_dir / f"preds_{ref_gn}_s{s}_pri.npy").astype(np.int64)[ix_w8] == ans_arr[ix_w8]).astype(np.float64) for s in SEEDS_3], axis=0)
        ok_ew = np.mean([(np.load(out_dir / f"preds_{GROUP_NAME}_s{s}_pri.npy").astype(np.int64)[ix_w8] == ans_arr[ix_w8]).astype(np.float64) for s in SEEDS_3], axis=0)
        return {
            "comparison": label_key,
            "boot_seed": seed_b,
            "WEAK_8_pooled_1280": qc_mod.paired_item_boot(ok_ew, ok_rw, prng),
            "table_rows_2_pooled_320": qc_mod.paired_item_boot(ok_et, ok_rt, prng),
            "cells_seed_avg_n160": out_c,
        }

    w8_mean = float(gs500["aggregates_by_form"]["primary"]["WEAK_8"]["mean"])
    tbl2_seeds = [round(int((np.load(out_dir / f"preds_{GROUP_NAME}_s{s}_pri.npy").astype(np.int64)[ix_t2] == ans_arr[ix_t2]).sum()) / 320.0, 6) for s in SEEDS_3]
    sv1_mean = float(gs500["cell_means_primary"]["scope_V1:py_nocmt"]["mean"])
    aca_mean = float(gs500["cell_means_primary"]["c2:alias_chain:A"]["mean"])
    acb_mean = float(gs500["cell_means_primary"]["c2:alias_chain:B"]["mean"])
    fabb_mean = float(gs500["cell_means_primary"]["c2:func_arg_binding:B"]["mean"])
    acb_raw_drop = float(unt_pri["c2:alias_chain:B"]["acc"]) - acb_mean

    label_info = classify_p3_label(p3_tbl2_exact, m2_tbl2_exact, m2_tbl2_rep)
    ref_sc = score_referee_p3(label_info, fp_kl_mean_unrounded, m2_kl_exact)

    deltas_ref = {
        "vs_M2_SPEC4_exact_weight_match": {
            "reference": "M2_SPEC4 (8754f5a, L18H7, 2,359,296 weights, same c67f00ed mix)",
            "diff_table_rows_2_primary": round(p3_tbl2_exact - m2_tbl2_exact, 6),
            "diff_WEAK_8_primary": round(w8_mean - float(m2_gs["aggregates_by_form"]["primary"]["WEAK_8"]["mean"]), 6),
            "diff_WEAK_8_free": round(float(gs500["aggregates_by_form"]["free"]["WEAK_8"]["mean"]) - float(m2_gs["aggregates_by_form"]["free"]["WEAK_8"]["mean"]), 6),
            "diff_scope_V1_primary": round(sv1_mean - float(m2_gs["cell_means_primary"]["scope_V1:py_nocmt"]["mean"]), 5),
            "diff_fabB_heldout_primary": round(fabb_mean - float(m2_gs["cell_means_primary"]["c2:func_arg_binding:B"]["mean"]), 5),
            "diff_acA_heldout_primary": round(aca_mean - float(m2_gs["cell_means_primary"]["c2:alias_chain:A"]["mean"]), 5),
            "diff_acB_heldout_primary": round(acb_mean - float(m2_gs["cell_means_primary"]["c2:alias_chain:B"]["mean"]), 5),
            "ratio_fp32_chat50_kl_vs_M2": round(fp_kl_mean_unrounded / m2_kl_exact, 5),
            "m2_fp32_chat50_kl": m2_kl_exact,
        },
        "vs_P2_CTRL4_POST19_exact_weight_match": {
            "reference": "P2_CTRL4_POST19 (c8b46b5, L22H3, 2,359,296 weights, same c67f00ed mix)",
            "diff_table_rows_2_primary": round(p3_tbl2_exact - p2_tbl2_exact, 6),
            "diff_WEAK_8_primary": round(w8_mean - float(p2_gs["aggregates_by_form"]["primary"]["WEAK_8"]["mean"]), 6),
            "diff_WEAK_8_free": round(float(gs500["aggregates_by_form"]["free"]["WEAK_8"]["mean"]) - float(p2_gs["aggregates_by_form"]["free"]["WEAK_8"]["mean"]), 6),
            "diff_scope_V1_primary": round(sv1_mean - float(p2_gs["cell_means_primary"]["scope_V1:py_nocmt"]["mean"]), 5),
            "diff_fabB_heldout_primary": round(fabb_mean - float(p2_gs["cell_means_primary"]["c2:func_arg_binding:B"]["mean"]), 5),
            "diff_acA_heldout_primary": round(aca_mean - float(p2_gs["cell_means_primary"]["c2:alias_chain:A"]["mean"]), 5),
            "diff_acB_heldout_primary": round(acb_mean - float(p2_gs["cell_means_primary"]["c2:alias_chain:B"]["mean"]), 5),
            "ratio_fp32_chat50_kl_vs_P2": round(fp_kl_mean_unrounded / p2_kl_rep, 5),
            "p2_fp32_chat50_kl": p2_kl_rep,
        },
        "vs_M1_SWAP3_descriptive": {
            "diff_table_rows_2_primary": round(p3_tbl2_exact - float(m1_gs["table_rows_2_primary"]), 5),
            "diff_scope_V1_primary": round(sv1_mean - float(m1_gs["cell_means_primary"]["scope_V1:py_nocmt"]["mean"]), 5),
            "diff_acB_heldout_primary": round(acb_mean - float(m1_gs["cell_means_primary"]["c2:alias_chain:B"]["mean"]), 5),
            "ratio_fp32_chat50_kl_vs_M1": round(fp_kl_mean_unrounded / m1_kl_rep, 5),
            "ratio_fp32_chat50_kl_vs_TOP3": round(fp_kl_mean_unrounded / TOP3_FP32_KL_MEAN_EXACT, 5),
        },
    }
    paired_comps = {
        "p3_minus_M2_SPEC4": _paired_vs_arm(m2_dir, "M2_SPEC4", SEED_P3_VS_M2_BOOT, "P3_CTRL4_PRE19_L15H2 - M2_SPEC4"),
        "p3_minus_P2_CTRL4_POST19": _paired_vs_arm(p2_dir, "P2_CTRL4_POST19", SEED_P3_VS_P2_BOOT, "P3_CTRL4_PRE19_L15H2 - P2_CTRL4_POST19"),
        "p3_minus_M1_SWAP3": _paired_vs_arm(m1_dir, "M1_SWAP3", SEED_P3_VS_M1_BOOT, "P3_CTRL4_PRE19_L15H2 - M1_SWAP3"),
    }
    cosines = {
        "vs_M2_SPEC4_shared_3": itm_mod.shared_head_cosines_f64(out_dir, GROUP_NAME, m2_dir, "M2_SPEC4", list(SWAP3_HEADS)),
        "vs_P2_CTRL4_shared_3": itm_mod.shared_head_cosines_f64(out_dir, GROUP_NAME, p2_dir, "P2_CTRL4_POST19", list(SWAP3_HEADS)),
        "vs_M1_SWAP3_shared_3": itm_mod.shared_head_cosines_f64(out_dir, GROUP_NAME, m1_dir, "M1_SWAP3", list(SWAP3_HEADS)),
        "vs_S_HEAD_TOP3_shared_L24": itm_mod.shared_head_cosines_f64(out_dir, GROUP_NAME, t3_dir, "S_HEAD_TOP3", [(24, 7), (24, 3)]),
    }

    report = {
        "status": "OK",
        "experiment": "item_p3_ctrl4_pre19_l15h2",
        "group_name": GROUP_NAME,
        "authority_ref": "AUTHOR'S NOTE 2026-12-08 13:47 PT Item P3 (all 14 X_struct cells kept)",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "open_book_disclaimer": "Exploratory open-book scores only (0 paper/ diffs; not a coding benchmark; zero raw text stored).",
        "zero_text_stored": True,
        "q_row_only_deltas_asserted": True,
        "allow_tf32": False,
        "frozen_config": {
            "heads": [f"L{l}H{h}" for l, h in P3_HEADS],
            "expected_n_params": EXPECTED_4HEAD_PARAMS,
            "param_note": "2 full (512: L24H7, L24H3) + 2 sliding (256: L20H3, L15H2) = 2,359,296 Q-row weights (exact match to M2_SPEC4 and P2_CTRL4_POST19).",
            "mix": "c67f00ed",
            "n_train_items": 8000,
            "train_ids_sha256": tr_ids_sha,
            "train_rng_seeds": [rng_base + s for s in SEEDS_3],
            "strictly_heldout_cells": list(HELDOUT_4),
            "mu": FROZEN_MU,
            "penalty_aggregation": "sum_over_heads",
            "lambda_kl": 0.0,
            "steps": FROZEN_STEPS,
            "early_step": EARLY_STEP,
            "lr": 3e-4,
            "warmup_steps": 30,
            "lr_schedule": "cosine to 0.1x (frozen inside fu_mod.train_one_kfac_delta_general)",
            "mc_samples": MC_SAMPLES,
            "kfac_mc_seed": KFAC_MC_SEED,
            "all_14_xstruct_cells": True,
            "x_struct_sha256": EXPECTED_XSTRUCT_FULL_SHA,
            "boot_seeds": {
                "within_arm": SEED_P3_BOOT,
                "vs_M2": SEED_P3_VS_M2_BOOT,
                "vs_P2": SEED_P3_VS_P2_BOOT,
                "vs_M1": SEED_P3_VS_M1_BOOT,
            },
        },
        "head_metadata_6986d01": head_meta_6986,
        "upstream_hashes": {
            "item_m_script": EXPECTED_ITEM_M_SCRIPT_SHA,
            "item_p_script": EXPECTED_ITEM_P_SCRIPT_SHA,
            "shead_followups_script": EXPECTED_FU_SCRIPT_SHA,
            "gradnorm_fp32_script": EXPECTED_GNFP_SCRIPT_SHA,
            "shead_kfac_ext": EXPECTED_KFAC_EXT_SHA,
            "shead_kfac_p2": EXPECTED_KFAC_P2_SHA,
            "shead_kfac_item_s": EXPECTED_KFAC_ITEM_S_SHA,
            "labelfree_6986d01_report": EXPECTED_LABELFREE_6986D01_SHA,
            "m1_swap3_report": EXPECTED_M1_REP_SHA,
            "m2_spec4_report": EXPECTED_M2_REP_SHA,
            "p2_ctrl4_report": EXPECTED_P2_REP_SHA,
            "chat50_fp32_report": EXPECTED_CHAT50_FP32_SHA,
            "top3_s101_delta": t3_101_sha,
            "saved_deltas": delta_shas_all,
        },
        "kfac_psd_audit": psd_audit,
        "kfac_meta": kfac_meta,
        "verdict_1347pt": label_info,
        "referee_scorecard_1347pt": ref_sc,
        "deltas_vs_references": deltas_ref,
        "table_rows_2_seeds_primary": tbl2_seeds,
        "table_rows_2_hits_of_960": {"P3": p3_tbl2_hits, "M2_SPEC4": m2_tbl2_hits, "P2_CTRL4_POST19": p2_tbl2_hits},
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
            "mean_kl_unrounded": fp_kl_mean_unrounded,
            "per_seed_step500": fp_per_seed,
            "s101_step100": fp_s101_100,
            "per_head_zeroed_solos_summary": fp_solos_sum,
            "per_head_zeroed_solos_per_seed": fp_solos,
            "additivity_by_seed": fp_add,
            "additivity_mean_ratio": round(float(np.mean([fp_add[f"s{s}"]["ratio_sum_over_joint"] for s in SEEDS_3])), 5),
            "wording_note": "Post-hoc zeroing reads inside the jointly trained deltas; pointers only, not retraining without a head.",
        },
        "step_500_cost_bars": cb500,
        "step_500_heldout_bars": ho_bars,
        "step_500_alias_chain_7class_primary": ac_bd,
        "step_500_heldout_paired_boot_primary": ho_boot,
        "paired_comparisons_primary": paired_comps,
        "shared_head_cosines_f64": cosines,
        "wt2_baselines": {"with_bos": u_wt2_bos, "without_bos": u_wt2_raw},
        "env": {"python": platform.python_version()},
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": round(time.time() - t0, 2),
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }
    json.dumps(report, allow_nan=False)
    old_s2.atomic_write_json(rep_path, report)
    rep_sha = old_s2.sha256_file(rep_path)
    print(
        f"\n[DONE {GROUP_NAME}] {rep_path.name} ({rep_path.stat().st_size} B, SHA={rep_sha}) in {report['elapsed_sec']:.1f}s | "
        f"label={label_info['registered_label']} | missed={cb500['n_missed_cost_bars']} | "
        f"W8={w8_mean:.5f} tbl2={p3_tbl2_exact:.5f} sV1={sv1_mean:.5f} fabB={fabb_mean:.5f} "
        f"acA={aca_mean:.5f} acB={acb_mean:.5f} (drop={acb_raw_drop:+.5f}) | "
        f"fp32_kl={fp_kl_mean_unrounded:.6e} ({fp_kl_mean_unrounded/m2_kl_exact:.3f}x M2) id48={fp_sum3['frac_identical_tok_seq_48_mean']:.3f} | "
        f"ref={ref_sc['score_str']} | post_vram={resid_mb:.2f} MB",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Item P3: CTRL4_PRE19_L15H2 3-seed training (13:47 PT).")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--report-path", default=None)
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
