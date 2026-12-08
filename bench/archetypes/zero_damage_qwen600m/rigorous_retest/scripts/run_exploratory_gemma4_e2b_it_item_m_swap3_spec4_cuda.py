#!/usr/bin/env python3
"""AUTHOR'S NOTE 2026-12-08 07:27 PT: Item M — M1 SWAP3 & M2 SPEC4 (3 seeds each + fp32 chat50 KL).

Reuses the exact frozen Item F / S_HEAD_ARM training & eval recipe (leaving 1dd3cc19 & 5d469b45
byte-for-byte untouched and asserted unchanged):
  - Mix       : c67f00ed (8,000 items; both alias_chain and func_arg_binding strictly held out)
  - Objective : CE + K-FAC true-Fisher penalty, mu = 2000 summed over heads, lambda_kl = 0.0
  - Steps     : 500 (early snapshot/eval at step 100), seeds = (101, 102, 103),
                rng_seeds = [SEED_TRAIN_BASE_NC + s] = [20261441, 20261442, 20261443]
  - K-FAC     : loaded directly from shead_kfac_ext_L15_18_20_21_24_27_29.pt (SHA 93e324f1,
                SEED_SH_KFAC_MC = 20262641, all 14 X_struct cells + fluency = 3,168 pos, M=2)
  - Chat cost : primary IEEE fp32 L15-tail chat50 KL (89851fa protocol, allow_tf32=False),
                exact parity vs S_HEAD_TOP3 s101 = 7.41201968e-05, plus per-head post-hoc zeroed
                solos & additivity ratio across all 3 seeds (+ s101 step 100). Legacy bf16 c50kl
                column retained only for fu_mod schema compatibility and flagged RETIRED.
  - Q-row only: asserted on all saved deltas (zero o_proj parts).

Two arms (--arm):
  - m1_swap3 (M1 SWAP3): L24H7 (full, 512), L24H3 (full, 512), L20H3 (slid, 256)
      = 1,966,080 weights (EXACTLY matched to S_HEAD_TOP3; isolates L15H1 -> L20H3).
  - m2_spec4 (M2 SPEC4): L24H7 (full, 512), L24H3 (full, 512), L20H3 (slid, 256), L18H7 (slid, 256)
      = 2,359,296 weights (+20.0% vs S_HEAD_TOP3; build candidate, NOT weight-matched to any arm).

Disjoint seeds in 20262740..20262749 (disjoint from V3 20262731 and J/K/L >= 20262750):
  - SEED_M1_BOOT = 20262740
  - SEED_M2_BOOT = 20262741
  - SEED_M_PAIR_BOOT = 20262742

Labels (3-seed means vs S_HEAD_TOP3 3002729, per arm):
  BETTER_BUILD if table_rows_2 >= 0.56 AND scope_V1:py_nocmt >= 0.70
                  AND fp32 chat50 KL <= 0.6 * TOP3 (7.60992318e-05; also checked vs 7.61e-5)
                  AND held-out alias_chain:B raw drop < 0.03 vs untouched
                  AND 0 missed cost bars;
  otherwise NOT_BETTER.

Blind referee predictions (low confidence, locked 2026-12-08 07:27 PT):
  M1: tables >= 0.56; scope_V1:py_nocmt >= 0.75; fp32 chat50 KL <= 4.5e-5; alias_chain:B >= 0.78.
  M2: tables >= M1_tables - 0.03; scope_V1:py_nocmt >= M1_scope; fp32 chat50 KL <= 4.5e-5; alias_chain:B >= 0.79.

Exploratory open-book scores only (0 paper/ diffs; zero raw prompt/reply text stored).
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
import run_exploratory_gemma4_e2b_it_chat50_fp32_cuda as c50_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_gradnorm_top3_chat50_fp32_cuda as gnfp_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_shead_arm_cuda as sha_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_shead_followups_cuda as fu_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_step0b_and_m2b_qnear_cuda as s0b_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_step4_m4_testa_cuda as s4_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testc_kfac_cuda as tc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testd_d0_curvature_cuda as d0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_wt2_pos_split_and_boot_cuda as qc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
PAD_ID = g1_mod.PAD_ID
BOS_ID = g1_mod.BOS_ID
EVAL_SCHEMA_VERSION = "gemma4_e2b_it_item_m_v1"

FROZEN_MU = 2000.0
FROZEN_STEPS = 500
EARLY_STEP = 100
SEEDS_3: tuple[int, int, int] = (101, 102, 103)
KFAC_MC_SEED = int(sha_mod.SEED_SH_KFAC_MC)  # 20262641
COMMON_FP32_START_LAYER = 15
FP32_TOUCHED_LAYERS: tuple[int, ...] = (15, 18, 20, 24)

TABLE_2_CELLS: tuple[str, str] = ("s3a:table_rows_not_recent", "s3a:table_rows_recent")
HELDOUT_4: tuple[str, ...] = fu_mod.HELDOUT_4
HALF_BARS: dict[str, float] = fu_mod.HALF_BARS

# Disjoint seeds strictly inside 20262740..20262749 (07:27 PT)
SEED_M1_BOOT = 20262740
SEED_M2_BOOT = 20262741
SEED_M_PAIR_BOOT = 20262742

M1_HEADS: tuple[tuple[int, int], ...] = ((24, 7), (24, 3), (20, 3))
M2_HEADS: tuple[tuple[int, int], ...] = ((24, 7), (24, 3), (20, 3), (18, 7))
TOP3_HEADS: tuple[tuple[int, int], ...] = ((24, 7), (24, 3), (15, 1))
GRADNORM_HEADS: tuple[tuple[int, int], ...] = ((24, 7), (20, 3), (18, 7))

TOP3_FP32_KL_MEAN_EXACT = 7.60992318e-05  # from 75171cbd (3-seed IEEE fp32 L15-tail)
TOP3_FP32_KL_MEAN_ROUNDED_NOTE = 7.61e-05
TOP3_FP32_KL_S101_89851FA = 7.41201968e-05

EXPECTED_FU_SCRIPT_SHA = "1dd3cc19716b138e30ca42b42b99d80b42dd5d6f36287a24876f1f5f2fe7863e"
EXPECTED_GNFP_SCRIPT_SHA = "5d469b45e96196501e49f8af6b6805240b182ca467609009735966b5db0e008e"
EXPECTED_KFAC_EXT_SHA = "93e324f126fcb9cb4b2b5a56b63c81f55176dd09aca75e54422af774d3910fab"
EXPECTED_CHAT50_FP32_REP_SHA = "1e19f29f8bb208244218f0454eea84a9d0511b9b4326b2dd1ad7fe9ef34a64eb"
EXPECTED_GN_REP_SHA = "5cbd5bfd606a28dc12adb46a8987b41658d68f706946ae4d1de7ce670bfe9f55"
EXPECTED_GN_FP32_REP_SHA = "75171cbd63379ee86081609b0c413462d6f2ec94a5d88a758373de52b9895e7b"

ARM_SPECS: dict[str, dict[str, Any]] = {
    "m1_swap3": {
        "group_name": "M1_SWAP3",
        "heads": M1_HEADS,
        "expected_n_params": 1966080,  # (512 + 512 + 256) * 1536 — EXACTLY matched to S_HEAD_TOP3!
        "weight_matched_to_top3": True,
        "param_note": "2 full (512) + 1 sliding (256) = 1,966,080 weights (EXACTLY matched to S_HEAD_TOP3; isolates L15H1 -> L20H3).",
        "boot_seed": SEED_M1_BOOT,
        "ckpt_subdir": "gemma4_e2b_it_item_m1_swap3",
        "report_name": "exploratory_gemma4_e2b_it_item_m1_swap3_report.json",
    },
    "m2_spec4": {
        "group_name": "M2_SPEC4",
        "heads": M2_HEADS,
        "expected_n_params": 2359296,  # (512 + 512 + 256 + 256) * 1536 — +20% vs TOP3, NOT weight-matched!
        "weight_matched_to_top3": False,
        "param_note": "2 full (512) + 2 sliding (256) = 2,359,296 weights (+393,216 / +20.0% vs S_HEAD_TOP3; build candidate, NOT weight-matched to any arm).",
        "boot_seed": SEED_M2_BOOT,
        "ckpt_subdir": "gemma4_e2b_it_item_m2_spec4",
        "report_name": "exploratory_gemma4_e2b_it_item_m2_spec4_report.json",
    },
}


def default_v4_dir() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock"


def default_kfac_ext_path() -> Path:
    return fu_mod.default_ext_kfac_path()


def classify_item_m_label(
    tbl2_mean: float,
    sv1_mean: float,
    fp32_kl_mean: float,
    acb_raw_drop_mean: float,
    n_missed_cost_bars: int,
    top3_fp32_kl_mean: float = TOP3_FP32_KL_MEAN_EXACT,
) -> dict[str, Any]:
    """Exact 07:27 PT BETTER_BUILD vs NOT_BETTER label (3-seed means vs S_HEAD_TOP3 3002729)."""
    bar_kl_exact = 0.6 * float(top3_fp32_kl_mean)
    bar_kl_note = 0.6 * TOP3_FP32_KL_MEAN_ROUNDED_NOTE
    c_tbl = bool(round(float(tbl2_mean), 10) >= 0.56)
    c_sv1 = bool(round(float(sv1_mean), 10) >= 0.70)
    c_kl_exact = bool(float(fp32_kl_mean) <= bar_kl_exact + 1e-15)
    c_kl_note = bool(float(fp32_kl_mean) <= bar_kl_note + 1e-15)
    c_acb = bool(round(float(acb_raw_drop_mean), 10) < 0.03)
    c_bars = bool(int(n_missed_cost_bars) == 0)
    ok_exact = bool(c_tbl and c_sv1 and c_kl_exact and c_acb and c_bars)
    ok_note = bool(c_tbl and c_sv1 and c_kl_note and c_acb and c_bars)
    return {
        "registered_label": "BETTER_BUILD" if ok_exact else "NOT_BETTER",
        "label_using_rounded_7p61e5": "BETTER_BUILD" if ok_note else "NOT_BETTER",
        "exact_and_rounded_agree": bool(ok_exact == ok_note),
        "conditions": {
            "tables_ge_0p56": {"pass": c_tbl, "observed": round(float(tbl2_mean), 5), "bar": 0.56},
            "scope_V1_py_nocmt_ge_0p70": {"pass": c_sv1, "observed": round(float(sv1_mean), 5), "bar": 0.70},
            "fp32_chat50_kl_le_0p6x_top3": {
                "pass": c_kl_exact,
                "pass_rounded_7p61e5": c_kl_note,
                "observed": float(f"{fp32_kl_mean:.8e}"),
                "bar_exact_0p6x": float(f"{bar_kl_exact:.8e}"),
                "bar_note_0p6x_7p61e5": float(f"{bar_kl_note:.8e}"),
                "ratio_over_top3": round(float(fp32_kl_mean) / float(top3_fp32_kl_mean), 5),
            },
            "alias_chain_B_raw_drop_lt_0p03": {"pass": c_acb, "observed_raw_drop": round(float(acb_raw_drop_mean), 5), "bar_lt": 0.03},
            "zero_missed_cost_bars": {"pass": c_bars, "n_missed": int(n_missed_cost_bars)},
        },
    }


def score_referee_m1(tbl2_mean: float, sv1_mean: float, fp32_kl_mean: float, acb_mean: float) -> dict[str, Any]:
    c1 = bool(round(float(tbl2_mean), 10) >= 0.56)
    c2 = bool(round(float(sv1_mean), 10) >= 0.75)
    c3 = bool(float(fp32_kl_mean) <= 4.5e-5 + 1e-15)
    c4 = bool(round(float(acb_mean), 10) >= 0.78)
    nh = int(c1) + int(c2) + int(c3) + int(c4)
    return {
        "status": "BLIND_BEFORE_PREREG_AND_RUN",
        "confidence": "low",
        "authority": "AUTHOR'S NOTE 2026-12-08 07:27 PT Item M (M1 SWAP3; replaces 07:23 draft)",
        "n_matched": nh,
        "n_total": 4,
        "overall_match": bool(nh == 4),
        "checks": {
            "tables_ge_0p56": {"match": c1, "observed": round(float(tbl2_mean), 5), "bar": 0.56},
            "scope_V1_py_nocmt_ge_0p75": {"match": c2, "observed": round(float(sv1_mean), 5), "bar": 0.75},
            "fp32_chat50_kl_le_4p5e5": {"match": c3, "observed": float(f"{fp32_kl_mean:.8e}"), "bar": 4.5e-5},
            "alias_chain_B_ge_0p78": {"match": c4, "observed": round(float(acb_mean), 5), "bar": 0.78},
        },
    }


def score_referee_m2(
    m2_tbl2: float, m2_sv1: float, m2_fp32_kl: float, m2_acb: float,
    m1_tbl2: float | None, m1_sv1: float | None,
) -> dict[str, Any]:
    c3 = bool(float(m2_fp32_kl) <= 4.5e-5 + 1e-15)
    c4 = bool(round(float(m2_acb), 10) >= 0.79)
    if m1_tbl2 is None or m1_sv1 is None:
        return {
            "status": "PENDING_M1_FOR_RELATIVE_CHECKS",
            "confidence": "low",
            "authority": "AUTHOR'S NOTE 2026-12-08 07:27 PT Item M (M2 SPEC4)",
            "n_matched": int(c3) + int(c4),
            "n_scored": 2,
            "n_total": 4,
            "checks": {
                "tables_ge_m1_minus_0p03": {"match": None, "observed_m2": round(float(m2_tbl2), 5)},
                "scope_V1_py_nocmt_ge_m1": {"match": None, "observed_m2": round(float(m2_sv1), 5)},
                "fp32_chat50_kl_le_4p5e5": {"match": c3, "observed": float(f"{m2_fp32_kl:.8e}"), "bar": 4.5e-5},
                "alias_chain_B_ge_0p79": {"match": c4, "observed": round(float(m2_acb), 5), "bar": 0.79},
            },
        }
    c1 = bool(round(float(m2_tbl2) - (float(m1_tbl2) - 0.03), 10) >= 0.0)
    c2 = bool(round(float(m2_sv1) - float(m1_sv1), 10) >= 0.0)
    nh = int(c1) + int(c2) + int(c3) + int(c4)
    return {
        "status": "BLIND_BEFORE_PREREG_AND_RUN",
        "confidence": "low",
        "authority": "AUTHOR'S NOTE 2026-12-08 07:27 PT Item M (M2 SPEC4; replaces 07:23 draft)",
        "n_matched": nh,
        "n_scored": 4,
        "n_total": 4,
        "overall_match": bool(nh == 4),
        "checks": {
            "tables_ge_m1_minus_0p03": {
                "match": c1, "observed_m2": round(float(m2_tbl2), 5), "m1": round(float(m1_tbl2), 5),
                "bar_m1_minus_0p03": round(float(m1_tbl2) - 0.03, 5), "diff_m2_minus_m1": round(float(m2_tbl2 - m1_tbl2), 5),
            },
            "scope_V1_py_nocmt_ge_m1": {
                "match": c2, "observed_m2": round(float(m2_sv1), 5), "m1": round(float(m1_sv1), 5),
                "diff_m2_minus_m1": round(float(m2_sv1 - m1_sv1), 5),
            },
            "fp32_chat50_kl_le_4p5e5": {"match": c3, "observed": float(f"{m2_fp32_kl:.8e}"), "bar": 4.5e-5},
            "alias_chain_B_ge_0p79": {"match": c4, "observed": round(float(m2_acb), 5), "bar": 0.79},
        },
    }


def assert_q_row_only(dp: Path, expected_heads: tuple[tuple[int, int], ...], expected_n_params: int) -> None:
    import torch

    ck = torch.load(dp, map_location="cpu", weights_only=True)
    for k in ck.keys():
        kl = str(k).lower()
        assert "o_proj" not in kl and kl not in ("do", "delta_o", "o"), f"Unexpected o_proj key {k!r} in {dp.name}"
    dq = ck["dq"]
    assert set(dq.keys()) == {f"{l}:{h}" for l, h in expected_heads}
    tot = sum(int(dq[k].numel()) for k in dq)
    assert tot == expected_n_params, f"{dp.name}: {tot} != {expected_n_params}"


def shared_head_cosines_f64(
    dir_a: Path, prefix_a: str, dir_b: Path, prefix_b: str, shared_heads: list[tuple[int, int]]
) -> dict[str, Any]:
    import torch

    per_seed: dict[str, Any] = {}
    for s in SEEDS_3:
        da = torch.load(dir_a / f"delta_{prefix_a}_s{s}.pt", map_location="cpu", weights_only=True)["dq"]
        db = torch.load(dir_b / f"delta_{prefix_b}_s{s}.pt", map_location="cpu", weights_only=True)["dq"]
        va, vb, ph = [], [], {}
        for l, h in shared_heads:
            k = f"{l}:{h}"
            a = da[k].detach().to(torch.float64).reshape(-1)
            b = db[k].detach().to(torch.float64).reshape(-1)
            ph[f"L{l}H{h}"] = round(float(torch.dot(a, b) / (a.norm() * b.norm())), 6)
            va.append(a); vb.append(b)
        ca, cb = torch.cat(va), torch.cat(vb)
        per_seed[f"s{s}"] = {"combined": round(float(torch.dot(ca, cb) / (ca.norm() * cb.norm())), 6), "per_head": ph}
    return {
        "shared_heads": [f"L{l}H{h}" for l, h in shared_heads],
        "mean_combined": round(float(np.mean([per_seed[f"s{s}"]["combined"] for s in SEEDS_3])), 6),
        "mean_per_head": {f"L{l}H{h}": round(float(np.mean([per_seed[f"s{s}"]["per_head"][f"L{l}H{h}"] for s in SEEDS_3])), 6) for l, h in shared_heads},
        "per_seed": per_seed,
    }


def mode_self_test() -> None:
    import torch

    # 1. Seed disjointness strictly inside 20262740..20262749
    ms = (SEED_M1_BOOT, SEED_M2_BOOT, SEED_M_PAIR_BOOT)
    assert len(set(ms)) == 3 and all(20262740 <= x <= 20262749 for x in ms)
    used = set(range(20262641, 20262740)) | set(range(20262750, 20262780))
    assert set(ms).isdisjoint(used)

    # 2. Parameter counts & head specs
    assert ARM_SPECS["m1_swap3"]["expected_n_params"] == (512 + 512 + 256) * 1536 == 1966080
    assert ARM_SPECS["m2_spec4"]["expected_n_params"] == (512 + 512 + 256 + 256) * 1536 == 2359296
    assert set(M1_HEADS) - set(TOP3_HEADS) == {(20, 3)} and set(TOP3_HEADS) - set(M1_HEADS) == {(15, 1)}
    assert set(M2_HEADS) == set(M1_HEADS) | {(18, 7)}

    # 3. Label & blind referee scorer boundary checks
    lb_ok = classify_item_m_label(0.56, 0.70, 4.50e-5, 0.0299, 0)
    assert lb_ok["registered_label"] == "BETTER_BUILD" and lb_ok["exact_and_rounded_agree"]
    assert classify_item_m_label(0.559, 0.70, 4.50e-5, 0.0, 0)["registered_label"] == "NOT_BETTER"
    assert classify_item_m_label(0.60, 0.699, 4.50e-5, 0.0, 0)["registered_label"] == "NOT_BETTER"
    assert classify_item_m_label(0.60, 0.80, 4.60e-5, 0.0, 0)["registered_label"] == "NOT_BETTER"
    assert classify_item_m_label(0.60, 0.80, 4.00e-5, 0.03, 0)["registered_label"] == "NOT_BETTER"  # strict < 0.03!
    assert classify_item_m_label(0.60, 0.80, 4.00e-5, 0.0, 1)["registered_label"] == "NOT_BETTER"
    assert score_referee_m1(0.56, 0.75, 4.5e-5, 0.78)["overall_match"] is True
    assert score_referee_m1(0.55, 0.74, 4.6e-5, 0.77)["n_matched"] == 0
    assert score_referee_m2(0.57, 0.80, 4.5e-5, 0.79, 0.60, 0.80)["overall_match"] is True
    assert score_referee_m2(0.569, 0.799, 4.51e-5, 0.789, 0.60, 0.80)["n_matched"] == 0

    # 4. Upstream scripts, reports & K-FAC bundle untouched + all heads present + S_HEAD_TOP3/GRADNORM deltas Q-row-only
    v4 = default_v4_dir()
    assert old_s2.sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_shead_followups_cuda.py") == EXPECTED_FU_SCRIPT_SHA
    assert old_s2.sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_gradnorm_top3_chat50_fp32_cuda.py") == EXPECTED_GNFP_SCRIPT_SHA
    assert old_s2.sha256_file(default_kfac_ext_path()) == EXPECTED_KFAC_EXT_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_chat50_fp32_report.json") == EXPECTED_CHAT50_FP32_REP_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_gradnorm_top3_report.json") == EXPECTED_GN_REP_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_gradnorm_top3_chat50_fp32_report.json") == EXPECTED_GN_FP32_REP_SHA
    gn_fp = json.loads((v4 / "exploratory_gemma4_e2b_it_gradnorm_top3_chat50_fp32_report.json").read_text(encoding="utf-8"))
    obs_t3_mean = float(gn_fp["comparison_3seed_mean_fp32"]["S_HEAD_TOP3_kl_mean"])
    assert abs(obs_t3_mean - TOP3_FP32_KL_MEAN_EXACT) < 1e-12, obs_t3_mean

    ext = torch.load(default_kfac_ext_path(), map_location="cpu", weights_only=True)
    for l in (15, 18, 20, 24):
        assert str(l) in ext["A_all"]
    for l, h in set(M1_HEADS) | set(M2_HEADS) | set(TOP3_HEADS):
        assert f"{l}:{h}" in ext["G_all"]
    del ext

    ck = Path.home() / "systemone/saved_livesync_ckpts"
    for s in SEEDS_3:
        assert_q_row_only(ck / f"gemma4_e2b_it_shead_arm/delta_S_HEAD_TOP3_s{s}.pt", TOP3_HEADS, 1966080)
        assert_q_row_only(ck / f"gemma4_e2b_it_gradnorm_top3/delta_GRADNORM_TOP3_s{s}.pt", GRADNORM_HEADS, 1572864)

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "t.json"
        old_s2.atomic_write_json(tp, {"ok": True})
        assert json.loads(tp.read_text())["ok"] is True

    print(
        f"SELF_TEST_OK: Item M (M1_SWAP3=1,966,080 matched, M2_SPEC4=2,359,296 +20%) | "
        f"seeds={ms} | kfac_ext 93e324f1 ok | 1dd3cc19 & 5d469b45 untouched | TOP3 fp32 mean={obs_t3_mean:.8e}."
    )


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    t0 = time.time()
    assert platform.system() == "Linux"
    assert torch.cuda.is_available()
    arm_key = str(args.arm)
    spec = ARM_SPECS[arm_key]
    gn: str = spec["group_name"]
    heads: tuple[tuple[int, int], ...] = spec["heads"]
    exp_n_params: int = int(spec["expected_n_params"])
    boot_seed: int = int(spec["boot_seed"])

    v4 = default_v4_dir()
    ck_root = Path.home() / "systemone/saved_livesync_ckpts"
    out_dir = Path(args.out_dir) if args.out_dir else (ck_root / spec["ckpt_subdir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_path = Path(args.report_path) if args.report_path else (v4 / spec["report_name"])

    # Assert all upstream scripts, reports & K-FAC locks untouched
    assert old_s2.sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_shead_followups_cuda.py") == EXPECTED_FU_SCRIPT_SHA
    assert old_s2.sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_gradnorm_top3_chat50_fp32_cuda.py") == EXPECTED_GNFP_SCRIPT_SHA
    ext_kp = default_kfac_ext_path()
    assert old_s2.sha256_file(ext_kp) == EXPECTED_KFAC_EXT_SHA
    s2_p = v4 / "exploratory_gemma4_e2b_it_g2_step2_v0935_report.json"
    sh_p = v4 / "exploratory_gemma4_e2b_it_shead_arm_report.json"
    sf_p = v4 / "exploratory_gemma4_e2b_it_shead_shuffle_ctrl_report.json"
    gn_p = v4 / "exploratory_gemma4_e2b_it_gradnorm_top3_report.json"
    gn_fp_p = v4 / "exploratory_gemma4_e2b_it_gradnorm_top3_chat50_fp32_report.json"
    c50_p = v4 / "exploratory_gemma4_e2b_it_chat50_fp32_report.json"
    b2_p = sha_mod.default_out_dir() / "b2iv_all160_lam001.json"
    assert old_s2.sha256_file(s2_p) == fu_mod.EXPECTED_STEP2_SHA
    assert old_s2.sha256_file(sh_p) == fu_mod.EXPECTED_SHEAD_ARM_SHA
    assert old_s2.sha256_file(sf_p) == fu_mod.EXPECTED_SHUFFLE_SHA
    assert old_s2.sha256_file(gn_p) == EXPECTED_GN_REP_SHA
    assert old_s2.sha256_file(gn_fp_p) == EXPECTED_GN_FP32_REP_SHA
    assert old_s2.sha256_file(c50_p) == EXPECTED_CHAT50_FP32_REP_SHA

    sh_rep = json.loads(sh_p.read_text(encoding="utf-8"))
    sf_rep = json.loads(sf_p.read_text(encoding="utf-8"))
    gn_rep = json.loads(gn_p.read_text(encoding="utf-8"))
    gn_fp_rep = json.loads(gn_fp_p.read_text(encoding="utf-8"))
    b2_rep = json.loads(b2_p.read_text(encoding="utf-8"))
    sf_by_h = {r["head"]: r for r in sf_rep["all_160_heads"]}
    b2_by_h = {r["head"]: r for r in b2_rep["all_160"]}
    chosen_heads_diag = []
    for li, hi in heads:
        hn = f"L{li}H{hi}"
        sr, br = sf_by_h[hn], b2_by_h[hn]
        chosen_heads_diag.append({
            "head": hn, "layer": li, "h": hi, "type": sr["type"],
            "head_dim": int(sr["head_dim"]), "n_params": int(sr["n_params"]),
            "S_head_lam001": float(br["S_head"]), "rank_S_of_160": int(br["rank"]),
            "task_grad_norm_sq": float(sr["numer_real_fro2"]), "rank_grad_norm_sq_of_160": int(sr["rank_numer_real"]),
            "S_over_numer_real": round(float(sr["S_real"]) / float(sr["numer_real_fro2"]), 4),
            "F_keep_trace_trG_trA": float(sr["denom_curv_trace_trG_trA"]),
        })
    mean_layer = round(float(np.mean([li for li, _ in heads])), 4)
    print(f"[ITEM M / {gn}] heads={[x['head'] for x in chosen_heads_diag]} n_params={exp_n_params} matched_to_top3={spec['weight_matched_to_top3']} mean_layer={mean_layer} mu={FROZEN_MU:g} seeds={SEEDS_3}", flush=True)

    # Tokenizers, eval suite, and exact c67f00ed 8,000-item mix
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
    nc_ids = mix["nc_ids"]
    nc_ans = [int(x) for x in mix["nc_ans"]]
    assert len(nc_ids) == 8000 and len(nc_ans) == 8000
    nc_ids_sha = v0935.sha256_id_lists(nc_ids)
    assert nc_ids_sha.startswith("b6e943cb"), nc_ids_sha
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
        gtok.encode(gtok.apply_chat_template([{"role": "user", "content": r}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)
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
            rec = {"acc": round(ca / n, 5), "said_comp": round(cc / n, 5), "said_other": round((n - ca - cc) / n, 5), "no_parse_rate": round(cn_ / n, 5)}
            if records[idxs[0]]["mid_str"] is not None:
                rec["said_mid"] = round(cm / n, 5)
            out[sn] = rec
        for dt in ("s2a", "s3a", "lk2_fresh", "lk3_fresh"):
            ks = [k for k in slice_indices if k.startswith(f"{dt}:")]
            out[f"{dt}:all_1280"] = {k: round(float(np.mean([out[c][k] for c in ks])), 5) for k in ("acc", "said_comp", "said_other", "no_parse_rate")}
        return out, hr.hexdigest()

    # Load SINGLE GPU model & shared extended K-FAC (SEED_SH_KFAC_MC=20262641, all 14 X_struct cells)
    print(f"[MODEL] Loading google/gemma-4-E2B-it@{REV_E2B_IT[:12]}...", flush=True)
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

    ck_kf = torch.load(ext_kp, map_location="cpu", weights_only=True)
    sh_A = {int(k): v.float() for k, v in ck_kf["A_all"].items()}
    sh_G = {tuple(map(int, k.split(":"))): v.float() for k, v in ck_kf["G_all"].items()}
    kfac_meta = json.loads(str(ck_kf["meta_json"]))
    del ck_kf
    assert int(kfac_meta["seed"]) == KFAC_MC_SEED and int(kfac_meta["n_pos_A"]) == 3168 and int(kfac_meta["n_guard_used"]) == 1120
    assert float(kfac_meta["max_rel_diff_vs_shead_kfac_all"]) == 0.0
    print(f"  [K-FAC LOAD] {ext_kp.name} seed={KFAC_MC_SEED} n_pos=3168 (14 X_struct=1120) max_rel=0.00e+00", flush=True)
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
            f"  [EVAL100 OK] {an}: W8={ap['WEAK_8']:.4f} W6={ap['WEAK_6']:.4f} tbl2={tbl2:.3f} sV1={sc_p['scope_V1:py_nocmt']['acc']:.3f} | "
            f"acA={sc_p['c2:alias_chain:A']['acc']:.3f} acB={sc_p['c2:alias_chain:B']['acc']:.3f} fabB={sc_p['c2:func_arg_binding:B']['acc']:.3f} | "
            f"dWTb={rec['d_wt2_bos_nll']:+.5f} ({rec['elapsed_eval_sec']:.1f}s)",
            flush=True,
        )
        return rec

    # 1. Train & eval 3 seeds (s101, s102, s103) using exact fu_mod.train_one_kfac_delta_general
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
            print(f"[TRAIN {ji}/3] {an} mu={FROZEN_MU:g} steps={FROZEN_STEPS} n_params={exp_n_params}...", flush=True)
            tm100, tm500 = fu_mod.train_one_kfac_delta_general(
                an, gn, s, heads, exp_n_params, nc_ids, nc_ans, sh_A, sh_G,
                FROZEN_MU, FROZEN_STEPS, EARLY_STEP, lm, W_lm, sc_val, orig_snap,
                dp100, dp500, v0935.SEED_TRAIN_BASE_NC + s, dev,
            )
            print(
                f"  [SAVED] {an} L2_100={tm100['delta_l2']:.4f} L2_500={tm500['delta_l2']:.4f} "
                f"fpen500={tm500['final_fisher_pen_all']:.2e} peak={tm500['peak_vram_gb']:.2f}GB ({tm500['elapsed_train_sec']:.1f}s)",
                flush=True,
            )
        assert_q_row_only(dp100, heads, exp_n_params)
        assert_q_row_only(dp500, heads, exp_n_params)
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
            print(
                f"  [EVAL500 OK] {an}: W8={ap['WEAK_8']:.4f} W6={ap['WEAK_6']:.4f} freeW8={af['WEAK_8']:.4f} qnW8={aq['WEAK_8']:.4f} "
                f"tbl2={tbl2:.3f} sV1={sc_p['scope_V1:py_nocmt']['acc']:.3f} sV2={sc_p['scope_V2:py_nocmt']['acc']:.3f} | "
                f"acA={sc_p['c2:alias_chain:A']['acc']:.3f} acB={sc_p['c2:alias_chain:B']['acc']:.3f} fabB={sc_p['c2:func_arg_binding:B']['acc']:.3f} | "
                f"dWTb={rec['d_wt2_bos_nll']:+.5f} dWTr={rec['d_wt2_raw_nll']:+.5f} ({rec['elapsed_eval_sec']:.1f}s)",
                flush=True,
            )

    del dev_ref_raw, dev_ref_tpl, sh_A, sh_G
    gc.collect(); torch.cuda.empty_cache()

    # 2. Primary IEEE fp32 L15-tail chat50 KL (89851fa protocol, allow_tf32=False) + per-head zeroed solos!
    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    print(f"\n[FP32 CHAT50] Building shared L15 IEEE fp32 tail (allow_tf32=False, touched={FP32_TOUCHED_LAYERS})...", flush=True)
    ctx = c50_mod.build_chat50_fp32_context(
        model, lm, W_lm, sc_val, gtok, chat50_ids, ref_chat_cache,
        FP32_TOUCHED_LAYERS, COMMON_FP32_START_LAYER, dev, batch_size=10,
    )
    z_chk = c50_mod.eval_chat50_fp32_cached(ctx, lm, {}, dev, scale=0.0)
    assert z_chk["mean_kl_first32_full_vocab"] == 0.0 and z_chk["frac_identical_tok_seq_48"] == 1.0, z_chk

    # Exact parity vs 89851fa on S_HEAD_TOP3 s101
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
        fp_add[f"s{s}"] = {"joint_kl": float(f"{jkl:.8e}"), "sum_solo_kl": float(f"{sum_s:.8e}"), "ratio_sum_over_joint": round(sum_s / max(jkl, 1e-30), 5)}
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
    del orig_snap, ref_chat_cache, W_lm, lm_head, _norm, layers, lm, model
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

    # 3. Step-100 & Step-500 summaries, cost bars, held-out bars, 7-class ac, paired bootstrap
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
    cb500 = v0935.evaluate_cost_bars(unt_pri, [r["forms"]["primary"] for r in recs_500], [float(r["d_wt2_bos_nll"]) for r in recs_500], u_wt2_bos)

    ho_bars: dict[str, Any] = {}
    for c, hb in HALF_BARS.items():
        d = round(float(unt_pri[c]["acc"]) - float(gs500["cell_means_primary"][c]["mean"]), 5)
        ds = [round(float(unt_pri[c]["acc"]) - float(x), 5) for x in gs500["cell_means_primary"][c]["seeds"]]
        ho_bars[c] = {"untouched": round(float(unt_pri[c]["acc"]), 5), "acc_mean": gs500["cell_means_primary"][c]["mean"], "drop_mean": d, "drop_seeds": ds, "half_bar": hb, "below_half_mean": d < hb, "n_seeds_below_half": sum(x < hb for x in ds)}
    ho_bars["max_stayout_drop_mean"] = float(cb500["stay_out_8"]["max_observed_drop_mean"])
    ho_bars["all_cost_bars_pass"] = bool(cb500["all_cost_bars_pass"])
    ho_bars["n_missed_cost_bars"] = int(cb500["n_missed_cost_bars"])
    ho_bars["missed_labels"] = cb500["distinct_missed_labels"]

    brng = np.random.default_rng(boot_seed)
    ac_bd: dict[str, Any] = {}
    ho_boot: dict[str, Any] = {}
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

    tbl2_mean = float(gs500["table_rows_2_primary"])
    tbl2_seeds = [round(0.5 * (r["forms"]["primary"][TABLE_2_CELLS[0]]["acc"] + r["forms"]["primary"][TABLE_2_CELLS[1]]["acc"]), 5) for r in recs_500]
    sv1_mean = float(gs500["cell_means_primary"]["scope_V1:py_nocmt"]["mean"])
    acb_mean = float(gs500["cell_means_primary"]["c2:alias_chain:B"]["mean"])
    acb_raw_drop = float(unt_pri["c2:alias_chain:B"]["acc"]) - acb_mean

    top3_gs = sh_rep["group_summaries_step500"]["S_HEAD_TOP3"]
    top3_tbl2 = float(top3_gs["table_rows_2_primary"]) if "table_rows_2_primary" in top3_gs else 0.5 * (float(top3_gs["cell_means_primary"][TABLE_2_CELLS[0]]["mean"]) + float(top3_gs["cell_means_primary"][TABLE_2_CELLS[1]]["mean"]))
    top3_sv1 = float(top3_gs["cell_means_primary"]["scope_V1:py_nocmt"]["mean"])
    top3_w8 = float(top3_gs["aggregates_by_form"]["primary"]["WEAK_8"]["mean"])
    top3_acb = float(top3_gs["cell_means_primary"]["c2:alias_chain:B"]["mean"])

    label_info = classify_item_m_label(tbl2_mean, sv1_mean, fp_kl_mean, acb_raw_drop, int(cb500["n_missed_cost_bars"]), TOP3_FP32_KL_MEAN_EXACT)

    m1_rep_p = v4 / ARM_SPECS["m1_swap3"]["report_name"]
    m2_vs_m1_paired: dict[str, Any] | None = None
    if arm_key == "m1_swap3":
        ref_sc = score_referee_m1(tbl2_mean, sv1_mean, fp_kl_mean, acb_mean)
    else:
        m1_tbl2_v = m1_sv1_v = None
        if m1_rep_p.is_file():
            m1r = json.loads(m1_rep_p.read_text(encoding="utf-8"))
            m1_tbl2_v = float(m1r["step_500_group_summary"]["table_rows_2_primary"])
            m1_sv1_v = float(m1r["step_500_group_summary"]["cell_means_primary"]["scope_V1:py_nocmt"]["mean"])
            m1_dir = ck_root / ARM_SPECS["m1_swap3"]["ckpt_subdir"]
            prng = np.random.default_rng(SEED_M_PAIR_BOOT)
            m2_vs_m1_paired = {"boot_seed": SEED_M_PAIR_BOOT, "cells_seed_avg_m2_minus_m1": {}}
            for cn in ("s3a:table_rows_not_recent", "s3a:table_rows_recent", "scope_V1:py_nocmt", "c2:alias_chain:A", "c2:alias_chain:B", "c2:func_arg_binding:B"):
                ix = np.asarray(slice_indices[cn], dtype=np.int64)
                ok1 = np.mean([(np.load(m1_dir / f"preds_M1_SWAP3_s{s}_pri.npy").astype(np.int64)[ix] == ans_arr[ix]).astype(np.float64) for s in SEEDS_3], axis=0)
                ok2 = np.mean([(np.load(out_dir / f"preds_M2_SPEC4_s{s}_pri.npy").astype(np.int64)[ix] == ans_arr[ix]).astype(np.float64) for s in SEEDS_3], axis=0)
                m2_vs_m1_paired["cells_seed_avg_m2_minus_m1"][cn] = qc_mod.paired_item_boot(ok2, ok1, prng)
            ix_t2 = np.concatenate([np.asarray(slice_indices[c], dtype=np.int64) for c in TABLE_2_CELLS])
            ok1_t = np.mean([(np.load(m1_dir / f"preds_M1_SWAP3_s{s}_pri.npy").astype(np.int64)[ix_t2] == ans_arr[ix_t2]).astype(np.float64) for s in SEEDS_3], axis=0)
            ok2_t = np.mean([(np.load(out_dir / f"preds_M2_SPEC4_s{s}_pri.npy").astype(np.int64)[ix_t2] == ans_arr[ix_t2]).astype(np.float64) for s in SEEDS_3], axis=0)
            m2_vs_m1_paired["table_rows_2_pooled_320"] = qc_mod.paired_item_boot(ok2_t, ok1_t, prng)
            m2_vs_m1_paired["m1_report_sha256"] = old_s2.sha256_file(m1_rep_p)
            m2_vs_m1_paired["shared_3head_cosine_vs_M1"] = shared_head_cosines_f64(out_dir, gn, m1_dir, "M1_SWAP3", list(M1_HEADS))
        ref_sc = score_referee_m2(tbl2_mean, sv1_mean, fp_kl_mean, acb_mean, m1_tbl2_v, m1_sv1_v)

    cosines = {
        "vs_S_HEAD_TOP3_shared": shared_head_cosines_f64(out_dir, gn, t3_dir, "S_HEAD_TOP3", [h for h in heads if h in set(TOP3_HEADS)]),
        "vs_GRADNORM_TOP3_shared": shared_head_cosines_f64(out_dir, gn, ck_root / "gemma4_e2b_it_gradnorm_top3", "GRADNORM_TOP3", [h for h in heads if h in set(GRADNORM_HEADS)]),
    }

    report = {
        "status": "OK",
        "experiment": f"item_m_{arm_key}",
        "arm_key": arm_key,
        "group_name": gn,
        "authority_ref": "AUTHOR'S NOTE 2026-12-08 07:27 PT Item M (replaces 07:23 draft)",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "open_book_disclaimer": "Exploratory open-book scores only (0 paper/ diffs; not a coding benchmark; zero raw text stored).",
        "zero_text_stored": True,
        "q_row_only_deltas_asserted": True,
        "frozen_config": {
            "mix": "c67f00ed", "n_items": 8000, "nc_ids_sha256": nc_ids_sha,
            "both_alias_chain_and_fab_heldout": True,
            "mu": FROZEN_MU, "penalty_aggregation": "sum_over_heads", "lambda_kl": 0.0,
            "steps": FROZEN_STEPS, "early_step": EARLY_STEP,
            "mc_samples": 2, "kfac_mc_seed": KFAC_MC_SEED, "all_14_xstruct_cells": True,
            "seeds": list(SEEDS_3), "rng_seeds": [v0935.SEED_TRAIN_BASE_NC + s for s in SEEDS_3],
            "boot_seed": boot_seed,
            "heads": [f"L{l}H{h}" for l, h in heads],
            "n_params": exp_n_params, "weight_matched_to_top3": bool(spec["weight_matched_to_top3"]),
            "param_note": spec["param_note"], "mean_layer": mean_layer,
        },
        "chosen_heads_step0_diagnostics": chosen_heads_diag,
        "upstream_hashes": {
            "shead_followups_script_untouched": EXPECTED_FU_SCRIPT_SHA,
            "gradnorm_fp32_script_untouched": EXPECTED_GNFP_SCRIPT_SHA,
            "shead_kfac_ext": EXPECTED_KFAC_EXT_SHA,
            "step2_report": fu_mod.EXPECTED_STEP2_SHA,
            "shead_arm_report": fu_mod.EXPECTED_SHEAD_ARM_SHA,
            "gradnorm_top3_report": EXPECTED_GN_REP_SHA,
            "gradnorm_top3_fp32_report": EXPECTED_GN_FP32_REP_SHA,
            "chat50_fp32_89851fa_report": EXPECTED_CHAT50_FP32_REP_SHA,
            "s_head_top3_s101_delta": t3_101_sha,
            "deltas": delta_shas_all,
        },
        "kfac_psd_audit": psd_audit,
        "kfac_meta_summary": {"seed": kfac_meta["seed"], "n_pos_A": kfac_meta["n_pos_A"], "n_guard_used": kfac_meta["n_guard_used"], "max_rel_diff_vs_shead_kfac_all": kfac_meta["max_rel_diff_vs_shead_kfac_all"]},
        "verdict_0727pt": label_info,
        "referee_scorecard_0727pt": ref_sc,
        "deltas_vs_S_HEAD_TOP3_3002729": {
            "primary_WEAK_8": round(float(gs500["aggregates_by_form"]["primary"]["WEAK_8"]["mean"]) - top3_w8, 5),
            "table_rows_2": round(tbl2_mean - top3_tbl2, 5),
            "scope_V1_py_nocmt": round(sv1_mean - top3_sv1, 5),
            "alias_chain_B": round(acb_mean - top3_acb, 5),
            "fp32_chat50_kl_ratio": round(fp_kl_mean / TOP3_FP32_KL_MEAN_EXACT, 5),
            "refs_top3": {"W8": top3_w8, "tbl2": top3_tbl2, "sV1": top3_sv1, "acB": top3_acb, "fp32_kl_mean": TOP3_FP32_KL_MEAN_EXACT},
            "refs_gradnorm_top3": {
                "W8": gn_rep["step_500_group_summary"]["aggregates_by_form"]["primary"]["WEAK_8"]["mean"],
                "tbl2": gn_rep["step_500_group_summary"]["table_rows_2_primary"],
                "sV1": gn_rep["step_500_group_summary"]["cell_means_primary"]["scope_V1:py_nocmt"]["mean"],
                "acB": gn_rep["step_500_group_summary"]["cell_means_primary"]["c2:alias_chain:B"]["mean"],
                "fp32_kl_mean": gn_fp_rep["comparison_3seed_mean_fp32"]["GRADNORM_TOP3_kl_mean"],
            },
        },
        "table_rows_2_seeds_primary": tbl2_seeds,
        "step_100_summary": sum100,
        "step_500_group_summary": gs500,
        "legacy_bf16_chat50_note": "step_500_group_summary.chat_cost_50_mean is legacy bf16 (RETIRED pre-89851fa for <1e-3); use chat50_fp32_primary below.",
        "chat50_fp32_primary": {
            "protocol": "IEEE fp32 L15-tail (89851fa, allow_tf32=False)",
            "parity_checks": {
                "zero_control_kl": 0.0, "zero_control_id48": 1.0,
                "s_head_top3_s101_expected_89851fa": TOP3_FP32_KL_S101_89851FA,
                "s_head_top3_s101_observed": r_t3_101["mean_kl_first32_full_vocab"],
                "s_head_top3_s101_abs_diff": p_diff,
            },
            "ctx_meta": fp_ctx_meta,
            "summary_3seed": fp_sum3,
            "per_seed_step500": fp_per_seed,
            "s101_step100": fp_s101_100,
            "per_head_zeroed_solos_summary": fp_solos_sum,
            "per_head_zeroed_solos_per_seed": fp_solos,
            "additivity_by_seed": fp_add,
            "additivity_mean_ratio": round(float(np.mean([fp_add[f"s{s}"]["ratio_sum_over_joint"] for s in SEEDS_3])), 5),
            "wording_note": "Per-head solos are zeroed post hoc inside the jointly trained deltas, never trained alone.",
        },
        "step_500_cost_bars": cb500,
        "step_500_heldout_bars": ho_bars,
        "step_500_alias_chain_7class_primary": ac_bd,
        "step_500_heldout_paired_boot_primary": ho_boot,
        "shared_head_cosines_f64": cosines,
        "paired_m2_vs_m1": m2_vs_m1_paired,
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": round(time.time() - t0, 2),
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }
    old_s2.atomic_write_json(rep_path, report)
    rep_sha = old_s2.sha256_file(rep_path)
    print(
        f"\n[DONE ITEM M / {gn}] label={label_info['registered_label']} | W8={gs500['aggregates_by_form']['primary']['WEAK_8']['mean']:.5f} "
        f"tbl2={tbl2_mean:.5f} sV1={sv1_mean:.5f} acA={gs500['cell_means_primary']['c2:alias_chain:A']['mean']:.5f} "
        f"acB={acb_mean:.5f} fabB={gs500['cell_means_primary']['c2:func_arg_binding:B']['mean']:.5f} "
        f"fp32_kl={fp_kl_mean:.4e} ({fp_kl_mean/TOP3_FP32_KL_MEAN_EXACT:.3f}x TOP3) miss={cb500['n_missed_cost_bars']} | "
        f"ref={ref_sc['n_matched']}/{ref_sc.get('n_scored', ref_sc['n_total'])} | "
        f"{rep_path.name} ({rep_path.stat().st_size} B, SHA={rep_sha}) in {report['elapsed_sec']:.1f}s | post_vram={resid_mb} MB",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Item M: M1 SWAP3 & M2 SPEC4 (07:27 PT, 3 seeds + fp32 chat50 KL).")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--arm", choices=("m1_swap3", "m2_spec4"), default="m1_swap3")
    ap.add_argument("--out-dir", default="")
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
