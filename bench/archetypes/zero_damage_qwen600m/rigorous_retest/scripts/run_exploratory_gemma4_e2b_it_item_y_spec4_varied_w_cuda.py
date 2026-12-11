#!/usr/bin/env python3
"""AUTHOR'S NOTE 2026-12-09 06:11 PT — Item Y:
SPEC4 Heads on W's Mix (training, 3 seeds s101..s103, 500 steps).

Exploratory open-book capability + transfer + scope-preservation ablation on
google/gemma-4-E2B-it@4adf15748de9e1a0097b6274cee9c15836c41c37
(TF32 disabled, fp32 softcap=30.0 readout, zero paper/ diffs, zero raw text stored).

One-factor ablation against P1_SPEC4_BROAD (1d06834, report 6df15566) on training mix
AND against Item W UNION6_VARIED_W (d1dc82d, report 6b63e9d1) on head set:
  - Identical to P1:
      * SPEC4 = (L24H7, L24H3, L20H3, L18H7); 2,359,296 Q-row params (Q-row-only assert).
      * P1's exact K-FAC: shead_kfac_ext_L15_18_20_21_24_27_29.pt (93e324f1..., all 14 X_struct
        cells + fluency; NO thinking pool), layers (18, 20, 24).
      * mu = 2000 summed, 500 steps (early_step = 100), LR = 3e-4, warmup = 30, cosine to 0.1x,
        non-thinking (empty think block), seeds s101..s103 (rng = SEED_TRAIN_BASE_BROAD + s).
  - ONLY factor changed vs P1: mix = W's varied-surface mix (VARIED_9600_ITEM_W,
    w_mix_ids_sha256 == 3ce2ef4c953ee21701f923ed1a115db209fd62c06d384c2c4b065cc13b62ecf3).

Evaluation:
  - Full UNION6_BROAD synthetic eval (4 forms, WEAK-8 cells [reported WITHOUT a label],
    table_rows_2, scope_V1:py_nocmt, alias_chain A/B + 7-class, fab:A/B [trained in BROAD_9600],
    entity_in_box:B [untouched 0.03125 cannot detect damage], cost bars, e2_tables, g1h_primary,
    paired dWT2 w/ & w/o BOS) + step-100 snapshot.
  - All Item V cells on frozen 1,120 items (284648cd...), primary & raw (full-vocab top-1 primary
    + d10 companion), paired vs P1_SPEC4_BROAD, vs UNION6_VARIED_W, vs UNION6_BROAD, & vs UNTOUCHED.
  - IEEE fp32 L15-tail chat50 KL + id48 (89851fa protocol, run VERY LAST after all forward evals)
    on step 500 (all 3 seeds) & step 100 (s101), with exact parity checks on U6B s101, W s101, & P1 s101.

Official label (3-seed means, primary scorer unless stated, exact integer rationals, > 1e-12 CI rule):
  - Y_BEST_OF_BOTH:
      T1+T2 pooled >= 0.578333 (exact >= 556/960; agrees with W_unrounded - 0.03 for all 0..960)
      AND primary S3 >= 0.95 (exact >= 456/480)
      AND raw S3 >= 0.70 (exact >= 336/480)
      AND fp32 chat50 KL <= 1.25x UNION6_BROAD unrounded (4.39320212e-5)
      AND 0 missed cost bars.
  - Report WEAK-8 without a label.

Blind referee prediction (verbatim from AUTHOR'S NOTE 2026-12-09 06:11 PT):
  - Y-P1 (low confidence): Y_BEST_OF_BOTH.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import math
import os
import platform
import sys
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
import run_exploratory_gemma4_e2b_it_audit_b_and_item_v_cuda as abv_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_chat50_fp32_cuda as c50_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_m_swap3_spec4_cuda as itm_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w_varied_surface_cuda as iw_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w2_1000steps_cuda as iw2_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_shead_followups_cuda as fu_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_step0b_and_m2b_qnear_cuda as s0b_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_step4_m4_testa_cuda as s4_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testb_replay_fisher_cuda as tb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testd_d0_curvature_cuda as d0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
EXPECTED_REV_E2B_IT = "4adf15748de9e1a0097b6274cee9c15836c41c37"
PAD_ID = int(g1_mod.PAD_ID)
START_LAYER = 15
EVAL_SCHEMA_VERSION = "gemma4_e2b_it_item_y_spec4_varied_w_v1_0611pt"

GROUP_NAME = "Y_SPEC4_VARIED_W"
SEEDS_3: tuple[int, int, int] = (101, 102, 103)
SPEC4: tuple[tuple[int, int], ...] = iw_mod.SPEC4       # ((24,7),(24,3),(20,3),(18,7))
UNION6: tuple[tuple[int, int], ...] = iw_mod.UNION6     # ((24,7),(24,3),(15,1),(29,1),(27,7),(29,5))
SHARED_SPEC4_UNION6: tuple[tuple[int, int], ...] = ((24, 7), (24, 3))
TOUCHED_LAYERS_TRAIN: tuple[int, ...] = (18, 20, 24)
ALL_EVAL_LAYERS: tuple[int, ...] = (15, 18, 20, 24, 27, 29)
EXPECTED_HEAD_DIMS_SPEC4: dict[int, int] = {18: 256, 20: 256, 24: 512}
EXPECTED_SPEC4_PARAMS = 2_359_296
FROZEN_MU = 2000.0
FROZEN_STEPS = 500
EARLY_STEP = 100
FROZEN_LR = 3e-4
FROZEN_WARMUP_STEPS = 30
FROZEN_COSINE_MIN_MULT = 0.1
N_BOOT = 10_000
CI_ZERO_EPS = 1e-12

EXPECTED_V_SLICE_COUNTS: dict[str, int] = {
    "V:T1_table_near": 160,
    "V:T2_table_markdown": 160,
    "V:T3_table_csv": 160,
    "V:K1_kv_set_log": 160,
    "V:S1_scope_shapes": 160,
    "V:S2_scope_contrast": 160,
    "V:S3_scope_return": 160,
    "V:T1_T2_pooled": 320,
    "V:TKV_4_pooled": 640,
    "V:S2_global": 80,
    "V:S2_no_global": 80,
    "V:S1_nested": 80,
    "V:S1_loop": 80,
    "V:ALL_7_pooled": 1120,
}

# Reused mix seed for EXACT w_mix_ids_sha256; fresh unused bootstrap seeds (Item W2 = 20262888..90)
SEED_W_GEN_REUSED = iw_mod.SEED_W_GEN  # 20262880
SEED_Y_BOOT_SYNTH = 20262891
SEED_Y_BOOT_V_POOL = 20262892
SEED_Y_BOOT_V_CLUST = 20262893

# Pinned immutable upstream SHA-256s
EXPECTED_ITEM_W_SCRIPT_SHA = iw2_mod.EXPECTED_ITEM_W_SCRIPT_SHA
EXPECTED_ITEM_W2_SCRIPT_SHA = "cd94726388239b50c749561947ff19470722c24fcbc8ea2728e331d1a10769b1"
EXPECTED_ITEM_W_REP_SHA = iw2_mod.EXPECTED_ITEM_W_REP_SHA
EXPECTED_ITEM_X_REP_SHA = "ebe2aec5bb8b561251f0367b9ee11771dcba76953a2b7d13a429b1766f37315d"
EXPECTED_P1_REP_SHA = "6df155664d73af658efcefd73f7755bfd4f9688cbfa16d1a6456f048c38d39f9"
EXPECTED_W_MIX_IDS_SHA = iw2_mod.EXPECTED_W_MIX_IDS_SHA
EXPECTED_W_RAW_PROMPTS_SHA = iw2_mod.EXPECTED_W_RAW_PROMPTS_SHA

EXPECTED_P1_DELTA_SHAS: dict[int, str] = {
    101: "68ff64024db087b0fe6b59a6883a50328f4c43623441a31d8f770f551e1fb717",
    102: "44ebd1a647075728532439b95ecd9721934ac07c8f75f382d921411cb01a1f8e",
    103: "2cfa215dc3ad32e33dc9706860ad2c07cc9305bc99a4f9b40fa64e62868ff381",
}
EXPECTED_P1_PREDS_PRI_SHAS: dict[int, str] = {
    101: "2a7f37b51fe7de3759cc8d7e9138d14993b3bc3579fd4f87bc6c0cbdf0eb2003",
    102: "176ded83ce4cbc194e16fdbd8ed8170068d8a87fae1f98c97e8f63f7d22858a3",
    103: "8c5eaebbc174a534bfafef56d770b6d0e8e25b315d2206c62e1e8217f29a857a",
}
EXPECTED_W_DELTA_SHAS: dict[int, str] = dict(iw2_mod.EXPECTED_W_DELTA_SHAS)
EXPECTED_W_PREDS_PRI_SHAS: dict[int, str] = dict(iw2_mod.EXPECTED_W_PREDS_PRI_SHAS)
EXPECTED_U6B_DELTA_SHAS: dict[int, str] = dict(iw_mod.EXPECTED_U6B_DELTA_SHAS)
EXPECTED_U6B_CHAT50_KL_UNROUNDED = iw_mod.EXPECTED_U6B_CHAT50_KL_UNROUNDED
EXPECTED_U6B_CHAT50_S101_KL = iw_mod.EXPECTED_U6B_CHAT50_S101_KL
EXPECTED_P1_CHAT50_S101_KL = 2.54702204e-05
EXPECTED_P1_CHAT50_KL_MEAN = 2.5928789133333335e-05
EXPECTED_W_CHAT50_KL_UNROUNDED = iw2_mod.EXPECTED_W_CHAT50_KL_UNROUNDED
EXPECTED_W_T12_PRI_HITS = 584  # 584 / 960 = 0.6083333333... -> -0.03 = 0.5783333333... -> >= 556/960
TABLE_2_CELLS = iw_mod.TABLE_2_CELLS


def default_report_path() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_gemma4_e2b_it_item_y_spec4_varied_w_report.json"


def default_out_dir() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts" / "gemma4_e2b_it_item_y_spec4_varied_w"


def _p1_dir() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts" / "gemma4_e2b_it_item_p1_spec4_broad"


def _load_ext_kfac_spec4(ext_kp: Path) -> tuple[dict[int, Any], dict[tuple[int, int], Any], dict[str, Any]]:
    import torch

    ext_ck = torch.load(ext_kp, map_location="cpu", weights_only=True)
    A_map_cpu = {int(li): ext_ck["A_all"][str(li)].clone() for li in TOUCHED_LAYERS_TRAIN}
    G_map_cpu = {(l, h): ext_ck["G_all"][f"{l}:{h}"].clone() for l, h in SPEC4}
    psd_spec4: dict[str, Any] = {"A": {}, "G": {}}
    for li, a in A_map_cpu.items():
        assert tuple(a.shape) == (1536, 1536) and torch.isfinite(a).all().item(), (li, a.shape)
        ev = torch.linalg.eigvalsh(0.5 * (a.double() + a.double().t()))
        emin, emax = float(ev[0].item()), float(ev[-1].item())
        assert emax > 0.0 and emin >= -1e-6 * emax, (li, emin, emax)
        psd_spec4["A"][f"L{li}"] = {"min_eig": float(f"{emin:.4e}"), "max_eig": float(f"{emax:.4e}"), "trace": round(float(ev.sum().item()), 6)}
    for (l, h), g in G_map_cpu.items():
        hd = EXPECTED_HEAD_DIMS_SPEC4[l]
        assert tuple(g.shape) == (hd, hd) and torch.isfinite(g).all().item(), ((l, h), g.shape)
        ev = torch.linalg.eigvalsh(0.5 * (g.double() + g.double().t()))
        emin, emax = float(ev[0].item()), float(ev[-1].item())
        assert emax > 0.0 and emin >= -1e-6 * emax, ((l, h), emin, emax)
        psd_spec4["G"][f"L{l}H{h}"] = {"min_eig": float(f"{emin:.4e}"), "max_eig": float(f"{emax:.4e}"), "trace": round(float(ev.sum().item()), 6)}
    return A_map_cpu, G_map_cpu, psd_spec4


def classify_item_y_and_score_referee(
    *,
    y_t12_pri_hits: int,
    y_s3_pri_hits: int,
    y_s3_raw_hits: int,
    y_chat50_kl_unrounded: float,
    n_missed_cost_bars: int,
    u6b_chat50_kl_unrounded: float = EXPECTED_U6B_CHAT50_KL_UNROUNDED,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Exact 2026-12-09 06:11 PT Item Y label & verbatim referee scorecard (Y-P1)."""
    assert 0 <= int(y_t12_pri_hits) <= 960, y_t12_pri_hits
    assert 0 <= int(y_s3_pri_hits) <= 480, y_s3_pri_hits
    assert 0 <= int(y_s3_raw_hits) <= 480, y_s3_raw_hits
    assert int(n_missed_cost_bars) >= 0, n_missed_cost_bars
    assert math.isfinite(float(y_chat50_kl_unrounded)) and float(y_chat50_kl_unrounded) >= 0.0, y_chat50_kl_unrounded
    assert math.isfinite(float(u6b_chat50_kl_unrounded)) and float(u6b_chat50_kl_unrounded) > 0.0, u6b_chat50_kl_unrounded

    # Exact integer rationals:
    # T1+T2 >= 0.578333 (and >= 584/960 - 0.03 = 555.2/960) -> hits >= 556/960 (agrees for all 0..960!)
    t12_unr = int(y_t12_pri_hits) / 960.0
    t12_ok_note = bool(t12_unr >= 0.578333 - 1e-15)
    t12_ok_exact = bool(100 * int(y_t12_pri_hits) >= 100 * EXPECTED_W_T12_PRI_HITS - 3 * 960)
    assert t12_ok_note == t12_ok_exact, (y_t12_pri_hits, t12_ok_note, t12_ok_exact)

    # S3 primary >= 0.95 -> >= 456/480 exact; raw S3 >= 0.70 -> >= 336/480 exact
    s3_pri_ok = bool(int(y_s3_pri_hits) >= 456)
    s3_raw_ok = bool(int(y_s3_raw_hits) >= 336)

    kl_ratio_unr = float(y_chat50_kl_unrounded) / float(u6b_chat50_kl_unrounded)
    kl_ratio_note_43932 = float(y_chat50_kl_unrounded) / 4.3932e-05
    chat_ok = bool(kl_ratio_unr <= 1.25 + 1e-15)
    chat_ok_note = bool(kl_ratio_note_43932 <= 1.25 + 1e-15)
    cb_ok = bool(int(n_missed_cost_bars) == 0)

    best_of_both = bool(t12_ok_exact and s3_pri_ok and s3_raw_ok and chat_ok and cb_ok)

    labels = {
        "Y_BEST_OF_BOTH": best_of_both,
        "Y_BEST_OF_BOTH_components": {
            "t12_pri_ge_0p578333": t12_ok_exact,
            "s3_pri_ge_0p95": s3_pri_ok,
            "s3_raw_ge_0p70": s3_raw_ok,
            "chat50_kl_le_1p25x_u6b": chat_ok,
            "zero_missed_cost_bars": cb_ok,
        },
        "t12_exact_vs_note_0p578333_agree": bool(t12_ok_exact == t12_ok_note),
        "chat_ok_unrounded_vs_4p3932e5_agree": bool(chat_ok == chat_ok_note),
        "weak8_label_note": "WEAK-8 is reported without a label per AUTHOR'S NOTE 2026-12-09 06:11 PT.",
        "inputs": {
            "y_t12_pri_hits_of_960": int(y_t12_pri_hits),
            "y_t12_pri_unrounded": t12_unr,
            "y_t12_pri": round(t12_unr, 6),
            "t12_bar_min_hits_of_960": 556,
            "y_s3_pri_hits_of_480": int(y_s3_pri_hits),
            "y_s3_pri": round(int(y_s3_pri_hits) / 480.0, 6),
            "s3_pri_bar_min_hits_of_480": 456,
            "y_s3_raw_hits_of_480": int(y_s3_raw_hits),
            "y_s3_raw": round(int(y_s3_raw_hits) / 480.0, 6),
            "s3_raw_bar_min_hits_of_480": 336,
            "y_chat50_kl_unrounded": float(y_chat50_kl_unrounded),
            "u6b_chat50_kl_unrounded": float(u6b_chat50_kl_unrounded),
            "chat50_kl_ratio_unrounded": kl_ratio_unr,
            "chat50_kl_ratio": round(kl_ratio_unr, 6),
            "n_missed_cost_bars": int(n_missed_cost_bars),
        },
    }
    referee = {
        "status": "BLIND_BEFORE_PREREG_AND_RUN",
        "authority": "AUTHOR'S NOTE 2026-12-09 06:11 PT Item Y",
        "hits": int(best_of_both),
        "scored": 1,
        "score_str": f"{int(best_of_both)}/1",
        "overall_match": best_of_both,
        "checks": {
            "Y-P1": {
                "verbatim": "Y-P1 (low confidence): Y_BEST_OF_BOTH.",
                "confidence": "low",
                "match": best_of_both,
                "status": "HIT" if best_of_both else "MISS",
            },
        },
    }
    return labels, referee


def _unit_test_item_y() -> None:
    assert REV_E2B_IT == EXPECTED_REV_E2B_IT
    assert tuple(SPEC4) == ((24, 7), (24, 3), (20, 3), (18, 7))
    assert tuple(UNION6) == ((24, 7), (24, 3), (15, 1), (29, 1), (27, 7), (29, 5))
    assert iw_mod.EXPECTED_EXT_KFAC_SHA.startswith("93e324f1")
    assert tuple(sorted({l for l, _ in SPEC4})) == TOUCHED_LAYERS_TRAIN
    assert CI_ZERO_EPS == float(iw_mod.CI_ZERO_EPS) and N_BOOT == int(iw_mod.N_BOOT)
    assert abs(gp_mod.LR - FROZEN_LR) < 1e-12 and int(gp_mod.WARMUP) == FROZEN_WARMUP_STEPS
    assert v0935.head_param_count_gemma(SPEC4) == EXPECTED_SPEC4_PARAMS

    exp_params = [
        "arm_name", "group_name", "seed", "heads", "expected_n_params",
        "tr_ids", "tr_ans", "A_map_cpu", "G_map_cpu", "mu", "steps", "early_step",
        "lm", "W_lm", "softcap", "orig_snap", "delta_early_path", "delta_final_path",
        "rng_seed", "dev",
    ]
    assert list(inspect.signature(fu_mod.train_one_kfac_delta_general).parameters.keys()) == exp_params

    # Exact pass boundary (all 5 bars at exact minimum / maximum)
    lb, rf = classify_item_y_and_score_referee(
        y_t12_pri_hits=556, y_s3_pri_hits=456, y_s3_raw_hits=336,
        y_chat50_kl_unrounded=1.25 * EXPECTED_U6B_CHAT50_KL_UNROUNDED, n_missed_cost_bars=0,
    )
    assert lb["Y_BEST_OF_BOTH"] is True and rf["score_str"] == "1/1"

    # Flip each of the 5 bars by 1 unit / tight 1e-9 KL eps -> each independently yields False + 0/1
    for kwargs in (
        dict(y_t12_pri_hits=555, y_s3_pri_hits=456, y_s3_raw_hits=336, y_chat50_kl_unrounded=3e-5, n_missed_cost_bars=0),
        dict(y_t12_pri_hits=556, y_s3_pri_hits=455, y_s3_raw_hits=336, y_chat50_kl_unrounded=3e-5, n_missed_cost_bars=0),
        dict(y_t12_pri_hits=556, y_s3_pri_hits=456, y_s3_raw_hits=335, y_chat50_kl_unrounded=3e-5, n_missed_cost_bars=0),
        dict(y_t12_pri_hits=556, y_s3_pri_hits=456, y_s3_raw_hits=336, y_chat50_kl_unrounded=(1.25 + 1e-9) * EXPECTED_U6B_CHAT50_KL_UNROUNDED, n_missed_cost_bars=0),
        dict(y_t12_pri_hits=556, y_s3_pri_hits=456, y_s3_raw_hits=336, y_chat50_kl_unrounded=3e-5, n_missed_cost_bars=1),
    ):
        lbi, rfi = classify_item_y_and_score_referee(**kwargs)
        assert lbi["Y_BEST_OF_BOTH"] is False and rfi["score_str"] == "0/1", kwargs

    # Intermediate KL between 1.25*4.3932e-5 and 1.25*EXPECTED_U6B_CHAT50_KL_UNROUNDED tests unrounded vs note flag
    mid_kl = 1.25 * 0.5 * (4.3932e-05 + EXPECTED_U6B_CHAT50_KL_UNROUNDED)
    lb_mid, _ = classify_item_y_and_score_referee(
        y_t12_pri_hits=556, y_s3_pri_hits=456, y_s3_raw_hits=336,
        y_chat50_kl_unrounded=mid_kl, n_missed_cost_bars=0,
    )
    assert lb_mid["Y_BEST_OF_BOTH"] is True and lb_mid["chat_ok_unrounded_vs_4p3932e5_agree"] is False

    # Exercise paired_binary_boot_both + SeedSequence.spawn(2) + standing > 1e-12 CI boundary
    assert iw_mod._ci_excludes_zero(0.0, 0.1) is False
    assert iw_mod._ci_excludes_zero(1e-12, 0.1) is False
    assert iw_mod._ci_excludes_zero(1.1e-12, 0.1) is True
    assert iw_mod._ci_excludes_zero(-0.1, -1e-12) is False
    assert iw_mod._ci_excludes_zero(-0.1, -1.1e-12) is True
    r1, r2 = [np.random.default_rng(c) for c in np.random.SeedSequence(SEED_Y_BOOT_SYNTH).spawn(2)]
    base_eq = {s: np.array([1, 0, 1, 0, 1, 0, 1, 0], dtype=np.int64) for s in SEEDS_3}
    b_zero = iw_mod.paired_binary_boot_both(base_eq, base_eq, r1, r2)
    assert b_zero["pooled_excludes_zero"] is False and b_zero["clustered_excludes_zero"] is False
    edit_hi = {s: np.ones(8, dtype=np.int64) for s in SEEDS_3}
    b_pos = iw_mod.paired_binary_boot_both(base_eq, edit_hi, r1, r2)
    assert b_pos["pooled_excludes_zero"] is True and b_pos["clustered_excludes_zero"] is True
    assert b_pos["pooled_ci95_lo_unrounded"] > CI_ZERO_EPS and b_pos["clustered_ci95_lo_unrounded"] > CI_ZERO_EPS

    # Exercise privacy leak scanner (clean passes; synthetic home-dir prefixes fail)
    iw_mod._assert_no_privacy_leak(json.dumps({"ok": True, "n": 42}), "unit_clean")
    for bad_tok in (
        "/".join(("", "home", "userx")),
        "/".join(("", "Users", "userx")),
        str(Path.home()),
    ):
        failed = False
        try:
            iw_mod._assert_no_privacy_leak(json.dumps({"p": bad_tok}), "unit_bad")
        except AssertionError:
            failed = True
        assert failed, f"Privacy scanner failed to catch {bad_tok!r}"


def _load_and_verify_p1_w_x_artifacts(
    ans_arr: np.ndarray,
    slice_indices: dict[str, list[int]],
    v_items: list[dict[str, Any]],
) -> dict[str, Any]:
    iw2_p = SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_item_w2_1000steps_cuda.py"
    assert old_s2.sha256_file(iw2_p) == EXPECTED_ITEM_W2_SCRIPT_SHA

    w_up = iw2_mod._load_and_verify_w_artifacts(ans_arr, slice_indices, v_items)

    v4 = SCRIPT_DIR.parent / "v4_reasoning_unlock"
    p1_rep_p = v4 / "exploratory_gemma4_e2b_it_item_p1_spec4_broad_report.json"
    x_rep_p = v4 / "exploratory_gemma4_e2b_it_item_x_head_ablation_and_p1_report.json"
    assert old_s2.sha256_file(p1_rep_p) == EXPECTED_P1_REP_SHA
    assert old_s2.sha256_file(x_rep_p) == EXPECTED_ITEM_X_REP_SHA
    p1_rep = json.loads(p1_rep_p.read_text(encoding="utf-8"))
    x_rep = json.loads(x_rep_p.read_text(encoding="utf-8"))

    # Verify P1 K-FAC SHA == 93e324f1, P1 s101 & 3-seed mean chat50 KL parity constants
    assert p1_rep["upstream_hashes"]["shead_kfac_ext"] == iw_mod.EXPECTED_EXT_KFAC_SHA
    p1_seed_kls = [float(p1_rep["chat50_fp32_primary"]["per_seed_step500"][f"s{s}"]["mean_kl_first32_full_vocab"]) for s in SEEDS_3]
    assert abs(p1_seed_kls[0] - EXPECTED_P1_CHAT50_S101_KL) <= 1e-12, (p1_seed_kls[0], EXPECTED_P1_CHAT50_S101_KL)
    assert abs(float(np.mean(p1_seed_kls)) - EXPECTED_P1_CHAT50_KL_MEAN) <= 1e-12, (float(np.mean(p1_seed_kls)), EXPECTED_P1_CHAT50_KL_MEAN)

    # Verify full Item V slice inventory (all 7 cells + S2_global/S2_no_global + S1_nested/S1_loop + pooled)
    cix, _vr, skeys = iw_mod._build_v_slice_idxs(v_items)
    assert list(skeys) == list(EXPECTED_V_SLICE_COUNTS.keys()), (list(skeys), list(EXPECTED_V_SLICE_COUNTS.keys()))
    for sk, exp_n in EXPECTED_V_SLICE_COUNTS.items():
        assert int(cix[sk].size) == exp_n, (sk, int(cix[sk].size), exp_n)

    # Verify Item W & Item X Phase 2/3/4 upstream JSON keys & constants on CPU before training
    w_rep = w_up["w_rep"]
    w_c50_seeds = w_rep["chat50_fp32_l15_tail_primary"]["step_500_kl_seeds"]
    assert len(w_c50_seeds) == 3 and all(math.isfinite(float(x)) and float(x) > 0.0 for x in w_c50_seeds)
    assert abs(float(np.mean([float(x) for x in w_c50_seeds])) - EXPECTED_W_CHAT50_KL_UNROUNDED) <= 1e-12
    w_t12_unr = float(w_rep["item_v_paired_results"]["primary"]["V:T1_T2_pooled"]["top1_w_vs_untouched"]["edit_mean_unrounded"])
    assert abs(w_t12_unr - (EXPECTED_W_T12_PRI_HITS / 960.0)) <= 1e-12, (w_t12_unr, EXPECTED_W_T12_PRI_HITS)

    p1_x_v = x_rep["part2_p1_spec4_broad_item_v"]
    for fm in ("primary", "raw"):
        for sk in skeys:
            _ = float(w_rep["item_v_paired_results"][fm][sk]["top1_w_vs_untouched"]["edit_mean_unrounded"])
            _ = float(p1_x_v[fm][sk]["acc_top1_unrounded"])
            assert len(p1_x_v[fm][sk]["acc_top1_seeds"]) == 3

    p1d = _p1_dir()
    p1_delta_paths: dict[int, Path] = {}
    p1_preds_pri: dict[int, np.ndarray] = {}
    for s in SEEDS_3:
        dp = p1d / f"delta_P1_SPEC4_BROAD_s{s}.pt"
        assert dp.is_file() and old_s2.sha256_file(dp) == EXPECTED_P1_DELTA_SHAS[s]
        itm_mod.assert_q_row_only(dp, SPEC4, EXPECTED_SPEC4_PARAMS)
        p1_delta_paths[s] = dp
        np_p = p1d / f"preds_P1_SPEC4_BROAD_s{s}_pri.npy"
        assert np_p.is_file() and old_s2.sha256_file(np_p) == EXPECTED_P1_PREDS_PRI_SHAS[s]
        arr = np.load(np_p).astype(np.int64)
        assert arr.shape == ans_arr.shape
        p1_preds_pri[s] = arr

    return {
        "w_rep": w_up["w_rep"],
        "w_delta_paths": w_up["w_delta_paths"],
        "w_preds_pri": w_up["w_preds_pri"],
        "p1_rep": p1_rep,
        "x_rep": x_rep,
        "p1_delta_paths": p1_delta_paths,
        "p1_preds_pri": p1_preds_pri,
    }


def _compute_cosines_subset(delta_a: dict[int, Path], delta_b: dict[int, Path], heads: tuple[tuple[int, int], ...]) -> dict[str, Any]:
    import torch

    per_seed: dict[str, Any] = {}
    c_all: list[float] = []
    h_map: dict[str, list[float]] = {f"L{l}H{h}": [] for l, h in heads}
    for s in SEEDS_3:
        da, _, _ = d0_mod.load_delta_dq(delta_a[s])
        db, _, _ = d0_mod.load_delta_dq(delta_b[s])
        va_l, vb_l, ph = [], [], {}
        for l, h in heads:
            a = da[(l, h)].detach().to(torch.float64).reshape(-1)
            b = db[(l, h)].detach().to(torch.float64).reshape(-1)
            na, nb = float(a.norm().item()), float(b.norm().item())
            assert math.isfinite(na) and na > 0.0 and math.isfinite(nb) and nb > 0.0, (s, l, h, na, nb)
            cc = float(torch.dot(a, b).item() / (na * nb))
            assert math.isfinite(cc), (s, l, h, cc)
            ph[f"L{l}H{h}"] = round(cc, 6)
            h_map[f"L{l}H{h}"].append(cc)
            va_l.append(a); vb_l.append(b)
        va, vb = torch.cat(va_l), torch.cat(vb_l)
        nva, nvb = float(va.norm().item()), float(vb.norm().item())
        assert math.isfinite(nva) and nva > 0.0 and math.isfinite(nvb) and nvb > 0.0, (s, nva, nvb)
        cm = float(torch.dot(va, vb).item() / (nva * nvb))
        assert math.isfinite(cm), (s, cm)
        c_all.append(cm)
        per_seed[f"s{s}"] = {"combined": round(cm, 6), "per_head": ph}
    return {
        "heads": [f"L{l}H{h}" for l, h in heads],
        "mean_combined": round(float(np.mean(c_all)), 6),
        "mean_per_head": {k: round(float(np.mean(v)), 6) for k, v in h_map.items()},
        "per_seed": per_seed,
    }


def mode_self_test() -> None:
    from transformers import AutoTokenizer

    _unit_test_item_y()
    iw_mod.verify_w_pool_disjointness()
    v_items = abv_mod.generate_item_v_dataset(abv_mod.SEED_V_GEN, abv_mod.N_PER_CELL)
    v_p_sha = hashlib.sha256("\x00".join(x["raw_prompt"] for x in v_items).encode("utf-8")).hexdigest()
    v_a_sha = hashlib.sha256("".join(x["ans_str"] for x in v_items).encode("utf-8")).hexdigest()
    assert v_p_sha == iw_mod.EXPECTED_V_PROMPTS_SHA and v_a_sha == iw_mod.EXPECTED_V_ANSWERS_SHA

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    assert g1_mod.format_spec_hashes() == g2s1_mod.EXPECTED_SPEC_HASHES
    records, slice_indices, _, _ = g2s1_mod.build_g1_eval_records(gtok)
    eval_raw = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in records]
    ans_arr = np.asarray([int(r["ans_tid"]) for r in records], dtype=np.int64)
    cmp_arr = np.asarray([int(r["comp_tid"]) for r in records], dtype=np.int64)
    mid_arr = np.asarray([int(r["mid_tid"]) if r["mid_tid"] is not None else -1 for r in records], dtype=np.int64)

    up = iw_mod.validate_upstream_schemas(ans_arr, slice_indices, check_ext_psd=True)
    pwx = _load_and_verify_p1_w_x_artifacts(ans_arr, slice_indices, v_items)

    # Exercise _compute_cosines_subset on REAL verified deltas (self-cosine == 1.0 + shared-2 vs W)
    c_self = _compute_cosines_subset(pwx["p1_delta_paths"], pwx["p1_delta_paths"], SPEC4)
    assert abs(c_self["mean_combined"] - 1.0) <= 1e-6, c_self
    c_pw = _compute_cosines_subset(pwx["p1_delta_paths"], pwx["w_delta_paths"], SHARED_SPEC4_UNION6)
    assert -1.0 <= c_pw["mean_combined"] <= 1.0, c_pw

    mix = v0935.build_training_mixes(qtok, gtok, eval_raw)
    assert v0935.sha256_id_lists(mix["broad_ids"]) == iw_mod.EXPECTED_BROAD_MIX_SHA
    d10_tids = [int(x) for x in mix["d10_tids"]]
    abv_mod._verify_d10_tids(gtok, d10_tids)
    d10_set = set(d10_tids)
    xs_ids, xs_tags, _ = tb_mod.build_fresh_xstruct_nontest(gtok, set(eval_raw))
    assert len(set(xs_tags)) == 14 and len(xs_ids) == 1120 and v0935.sha256_id_lists(xs_ids) == iw_mod.EXPECTED_XSTRUCT_FULL_SHA
    xs_raw = [gtok.decode(x[1:], skip_special_tokens=False) for x in xs_ids]

    _, _, _, w_audit = iw_mod.build_item_w_training_mix(
        mix["broad_items"], mix["broad_ids"], [int(x) for x in mix["broad_ans"]],
        d10_tids, gtok, eval_raw, xs_raw, v_items, SEED_W_GEN_REUSED,
    )
    assert w_audit["w_ids_sha256"] == EXPECTED_W_MIX_IDS_SHA
    assert w_audit["w_raw_prompts_sha256"] == EXPECTED_W_RAW_PROMPTS_SHA

    wt2_raw, _ = iw2_mod._build_wt2_chunks(gtok)
    A_chk, G_chk, psd_s4 = _load_ext_kfac_spec4(up["ext_kp"])
    assert len(A_chk) == 3 and len(G_chk) == 4 and len(psd_s4["G"]) == 4
    sc_st = iw2_mod._summarize_synthetic_top1(up["t1_p0"], records, slice_indices, ans_arr, cmp_arr, mid_arr, d10_set)
    assert abs(v0935.compute_aggregates(sc_st)["WEAK_8"] - 0.282031) < 1e-4
    sc_fr, _ = iw2_mod._summarize_synthetic_free(["0"] * len(records), records, slice_indices)
    assert "c2:alias_chain:B" in sc_fr

    # Exercise summarize_group_any_n & evaluate_cost_bars (Phase 4 summary + acB key path)
    chat_rec = up["chat_rec"]
    u_wb = float(chat_rec["wt2_bos_nll"])
    u_wr = float(chat_rec["wt2_raw_nll"])
    unt_aggs = {fm: v0935.compute_aggregates(chat_rec["forms"][fm]) for fm in ("primary", "q_near", "raw", "free")}
    mock_g1h = {
        sn: {
            "vs_chat_alone": {
                "kept_right": 1, "broken": 0, "fixed": 0, "still_wrong": 0,
                "broken_added_error_classes": {}, "fixed_removed_error_classes": {},
            }
        }
        for sn in v0935.G1H_AUDIT_CELLS
    }
    mock_recs = [
        {
            "seed": s, "delta_l2": 1.0, "delta_sha256": f"mock_{s}",
            "train_meta": {"final_fisher_pen_all": 0.0},
            "wt2_bos_nll": u_wb, "d_wt2_bos_nll": 0.0,
            "wt2_raw_nll": u_wr, "d_wt2_raw_nll": 0.0,
            "dev_kl_raw_bos": 0.0, "dev_kl_template": 0.0,
            "chat_cost_50": {"frac_identical_text": 1.0, "mean_kl_first32_full_vocab": 0.0, "mean_kl_first32_top32": 0.0},
            "e2_tables": {"mock": {"primary": {"acc": 0.5}, "raw": {"acc": 0.5}, "q_near": {"acc": 0.5}}},
            "g1h_primary": mock_g1h,
            "forms": {
                "primary": chat_rec["forms"]["primary"],
                "raw": chat_rec["forms"]["raw"],
                "q_near": chat_rec["forms"]["q_near"],
                "free": chat_rec["forms"]["free"],
            },
        }
        for s in SEEDS_3
    ]
    gs_m = fu_mod.summarize_group_any_n(GROUP_NAME, SPEC4, mock_recs, unt_aggs, u_wb, u_wr)
    assert abs(float(gs_m["cell_means_primary"]["c2:alias_chain:B"]["mean"]) - float(chat_rec["forms"]["primary"]["c2:alias_chain:B"]["acc"])) < 1e-6
    cb_m = v0935.evaluate_cost_bars(chat_rec["forms"]["primary"], [r["forms"]["primary"] for r in mock_recs], [0.0, 0.0, 0.0], u_wb)
    assert int(cb_m["n_missed_cost_bars"]) == 0
    print(
        f"SELF_TEST_OK: Item Y (06:11 PT, SPEC4 x VARIED_9600, 500 steps) | exact w_ids_sha={EXPECTED_W_MIX_IDS_SHA[:12]} | "
        f"SPEC4={EXPECTED_SPEC4_PARAMS} params, P1 K-FAC 93e324f1 PSD (3 A / 4 G), WT2={len(wt2_raw)} chunks, "
        f"14/14 Item V slices, P1+W+U6B+M2 deltas & .npy, cosines/group_summary/cost_bars/privacy/boot/label unit tests OK."
    )


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    t0 = time.time()
    assert platform.system() == "Linux", "HARD_BLOCK: runs on Linux CUDA host!"
    assert torch.cuda.is_available()
    assert REV_E2B_IT == EXPECTED_REV_E2B_IT
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    rep_path = Path(args.report_path) if args.report_path else default_report_path()
    assert "paper" not in rep_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    out_dir = default_out_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    _unit_test_item_y()
    iw_mod.verify_w_pool_disjointness()
    v_items = abv_mod.generate_item_v_dataset(abv_mod.SEED_V_GEN, abv_mod.N_PER_CELL)
    v_p_sha = hashlib.sha256("\x00".join(x["raw_prompt"] for x in v_items).encode("utf-8")).hexdigest()
    v_a_sha = hashlib.sha256("".join(x["ans_str"] for x in v_items).encode("utf-8")).hexdigest()
    assert v_p_sha == iw_mod.EXPECTED_V_PROMPTS_SHA and v_a_sha == iw_mod.EXPECTED_V_ANSWERS_SHA
    cix, v_ref_keys, skeys = iw_mod._build_v_slice_idxs(v_items)

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    assert g1_mod.format_spec_hashes() == g2s1_mod.EXPECTED_SPEC_HASHES

    records, slice_indices, all_cls, _ = g2s1_mod.build_g1_eval_records(gtok)
    raw_prompts = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in records]
    pri_ids = [r["ids_pri"] for r in records]
    raw_ids = [r["ids_raw"] for r in records]
    free_ids = [r["ids_fre"] for r in records]
    qn_ids = [s0b_mod.encode_q_near(gtok, rp) for rp in raw_prompts]
    ans_arr = np.asarray([int(r["ans_tid"]) for r in records], dtype=np.int64)
    cmp_arr = np.asarray([int(r["comp_tid"]) for r in records], dtype=np.int64)
    mid_arr = np.asarray([int(r["mid_tid"]) if r["mid_tid"] is not None else -1 for r in records], dtype=np.int64)

    up = iw_mod.validate_upstream_schemas(ans_arr, slice_indices, check_ext_psd=True)
    pwx = _load_and_verify_p1_w_x_artifacts(ans_arr, slice_indices, v_items)
    v_rep = up["v_rep"]
    w_rep = pwx["w_rep"]
    x_rep = pwx["x_rep"]
    chat_rec = up["chat_rec"]
    t1_p0 = up["t1_p0"]
    u6b_delta_paths = up["u6b_delta_paths"]
    m2_delta_paths = up["m2_delta_paths"]
    u6b_preds_pri = up["u6b_preds_pri"]
    w_delta_paths = pwx["w_delta_paths"]
    w_preds_pri = pwx["w_preds_pri"]
    p1_delta_paths = pwx["p1_delta_paths"]
    p1_preds_pri = pwx["p1_preds_pri"]
    ext_kp = up["ext_kp"]
    unt_pri = chat_rec["forms"]["primary"]
    u_wt2_bos = float(chat_rec["wt2_bos_nll"])
    u_wt2_raw = float(chat_rec["wt2_raw_nll"])
    del up, pwx

    aux = v0935.build_g1h_metas_and_e2_tables(gtok, records, slice_indices, raw_prompts)
    _, base_cls_map = v0935.summarize_g1h_for_preds(t1_p0, slice_indices, aux["g1h_metas"], gtok, None)

    mix = v0935.build_training_mixes(qtok, gtok, raw_prompts)
    assert v0935.sha256_id_lists(mix["broad_ids"]) == iw_mod.EXPECTED_BROAD_MIX_SHA
    d10_tids = [int(x) for x in mix["d10_tids"]]
    abv_mod._verify_d10_tids(gtok, d10_tids)
    d10_set = set(d10_tids)
    tid_to_digit = {tid: str(d) for d, tid in enumerate(d10_tids)}

    xs_ids, xs_tags, _ = tb_mod.build_fresh_xstruct_nontest(gtok, set(raw_prompts))
    assert len(set(xs_tags)) == 14 and len(xs_ids) == 1120 and v0935.sha256_id_lists(xs_ids) == iw_mod.EXPECTED_XSTRUCT_FULL_SHA
    xs_raw = [gtok.decode(x[1:], skip_special_tokens=False) for x in xs_ids]

    tr_ids, tr_ans, _rr, w_mix_audit = iw_mod.build_item_w_training_mix(
        mix["broad_items"], mix["broad_ids"], [int(x) for x in mix["broad_ans"]],
        d10_tids, gtok, raw_prompts, xs_raw, v_items, SEED_W_GEN_REUSED,
    )
    assert w_mix_audit["w_ids_sha256"] == EXPECTED_W_MIX_IDS_SHA
    assert w_mix_audit["w_raw_prompts_sha256"] == EXPECTED_W_RAW_PROMPTS_SHA
    print(f"[MIX VERIFIED] exact VARIED_9600_ITEM_W w_ids_sha={EXPECTED_W_MIX_IDS_SHA[:16]} (n={len(tr_ids)})", flush=True)
    del _rr, w_mix_audit, mix, xs_ids, xs_tags, xs_raw

    v_pri = [g1_mod.encode_primary(gtok, it["raw_prompt"]) for it in v_items]
    v_raw = [g1_mod.encode_raw(gtok, it["raw_prompt"]) for it in v_items]
    v_ans = np.asarray([d10_tids[int(it["ans_str"])] for it in v_items], dtype=np.int64)
    v_cmp = np.asarray([d10_tids[int(it["comp_str"])] for it in v_items], dtype=np.int64)

    chat50_ids, _ = c50_mod.build_chat50_prompt_ids(gtok)
    chat50_reqs = list(json.loads(v0935.default_chat50_path().read_text(encoding="utf-8"))["requests"])
    dd = gp_mod.default_data_dir()
    _, kl_dv_raw, kl_dv_tpl, _ = old_s2.build_mixed_kl_pool(
        dd / "live_sync_frames_pack.npz", qtok, gtok,
        gp_mod.KL_POOL_TRAIN_N, gp_mod.KL_DEV_N, gp_mod.KL_MAX_LEN,
        gp_mod.SEED_KL_SAMPLE, v0935.SEED_KL_SPLIT, chat50_reqs,
    )
    del qtok

    wt2_raw, wt2_bos = iw2_mod._build_wt2_chunks(gtok)
    A_map_cpu, G_map_cpu, kfac_psd_spec4 = _load_ext_kfac_spec4(ext_kp)

    def _sum_st(t1: np.ndarray) -> dict[str, Any]:
        return iw2_mod._summarize_synthetic_top1(t1, records, slice_indices, ans_arr, cmp_arr, mid_arr, d10_set)

    def _sum_free(replies: list[str]) -> tuple[dict[str, Any], str]:
        return iw2_mod._summarize_synthetic_free(replies, records, slice_indices)

    # Load SINGLE GPU model (bf16 sdpa, TF32=False)
    print(f"[MODEL] Loading google/gemma-4-E2B-it@{REV_E2B_IT[:12]} (TF32=False)...", flush=True)
    model, lm, _layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    del p
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    assert torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cudnn.allow_tf32 is False
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    sc_val = float(softcap)
    assert abs(sc_val - 30.0) < 1e-6
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, ALL_EVAL_LAYERS)

    dev_ref_raw = old_s2.build_local_dev_ref_cache(lm, W_lm, softcap, kl_dv_raw, PAD_ID, dev, batch_size=4)
    dev_ref_tpl = old_s2.build_local_dev_ref_cache(lm, W_lm, softcap, kl_dv_tpl, PAD_ID, dev, batch_size=4)
    cc_0, ref_chat_cache = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, None)
    assert cc_0["replies_sha256"] == chat_rec["chat_cost_50"]["replies_sha256"]

    # ==== PHASE 1: Train Y_SPEC4_VARIED_W (s101..s103, 500 steps) + full synthetic eval ====
    recs_100: list[dict[str, Any]] = []
    recs_500: list[dict[str, Any]] = []
    dp_100: dict[int, Path] = {}
    dp_500: dict[int, Path] = {}
    sha_100: dict[str, str] = {}
    sha_500: dict[str, str] = {}
    preds_pri_sha: dict[str, str] = {}
    y_preds_pri: dict[int, np.ndarray] = {}

    for s in SEEDS_3:
        an = f"{GROUP_NAME}_s{s}"
        rng_seed = int(v0935.SEED_TRAIN_BASE_BROAD + s)
        p100 = out_dir / f"delta_{an}_step100.pt"
        p500 = out_dir / f"delta_{an}.pt"
        dp_100[s] = p100
        dp_500[s] = p500

        print(f"\n=== [TRAIN {an}] SPEC4 x VARIED_9600 rng={rng_seed} mu={FROZEN_MU} (P1 K-FAC 93e324f1) ===", flush=True)
        tm100, tm500 = fu_mod.train_one_kfac_delta_general(
            an, GROUP_NAME, s, SPEC4, EXPECTED_SPEC4_PARAMS, tr_ids, tr_ans,
            A_map_cpu, G_map_cpu, FROZEN_MU, FROZEN_STEPS, EARLY_STEP,
            lm, W_lm, sc_val, orig_snap, p100, p500, rng_seed, dev,
        )
        itm_mod.assert_q_row_only(p100, SPEC4, EXPECTED_SPEC4_PARAMS)
        itm_mod.assert_q_row_only(p500, SPEC4, EXPECTED_SPEC4_PARAMS)
        assert torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cudnn.allow_tf32 is False
        sha_100[f"s{s}"] = old_s2.sha256_file(p100)
        sha_500[f"s{s}"] = old_s2.sha256_file(p500)
        assert sha_100[f"s{s}"] != sha_500[f"s{s}"]

        old_s2.apply_gemma_delta_any_hd(lm, orig_snap, p100)
        assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(SPEC4))["untargeted_q_o_and_donor_k_exact_match"] is True
        t1p_100, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, pri_ids, PAD_ID, all_cls, batch_size=32)
        t1r_100, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, raw_ids, PAD_ID, all_cls, batch_size=32)
        t1q_100, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, qn_ids, PAD_ID, all_cls, batch_size=32)
        wb_100 = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_bos, 64))
        wr_100 = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_raw, 64))
        old_s2.restore_q_weights_any_hd(lm, orig_snap)
        recs_100.append({
            "seed": s, "step": EARLY_STEP, "delta_l2": tm100["delta_l2"],
            "d_wt2_bos_nll": round(wb_100 - u_wt2_bos, 6), "d_wt2_raw_nll": round(wr_100 - u_wt2_raw, 6),
            "forms": {"primary": _sum_st(t1p_100), "raw": _sum_st(t1r_100), "q_near": _sum_st(t1q_100)},
        })

        ai = old_s2.apply_gemma_delta_any_hd(lm, orig_snap, p500)
        iv = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(SPEC4))
        assert iv["untargeted_q_o_and_donor_k_exact_match"] is True
        t1_p, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, pri_ids, PAD_ID, all_cls, batch_size=32)
        t1_r, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, raw_ids, PAD_ID, all_cls, batch_size=32)
        t1_q, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, qn_ids, PAD_ID, all_cls, batch_size=32)
        sc_p, sc_r, sc_q = _sum_st(t1_p), _sum_st(t1_r), _sum_st(t1_q)
        rep_f = g1_mod.batch_greedy_generate_gemma(model, gtok, free_ids, max_new_tokens=16, batch_size=64, device=dev)
        sc_f, fre_sha = _sum_free(rep_f)
        del rep_f
        e2_r: dict[str, Any] = {}
        for ek, ed in aux["e2_cells"].items():
            at = np.asarray(ed["ans_tids"], dtype=np.int64); ct = np.asarray(ed["comp_tids"], dtype=np.int64)
            e2_r[ek] = {}
            for fm, ik in (("primary", "ids_pri"), ("raw", "ids_raw"), ("q_near", "ids_q_near")):
                t1, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, ed[ik], PAD_ID, d10_tids, batch_size=32)
                e2_r[ek][fm] = {
                    "acc": round(float((t1 == at).mean()), 5),
                    "said_comp": round(float((t1 == ct).mean()), 5),
                    "non_digit": round(float(np.mean([int(x) not in d10_set for x in t1])), 5),
                }
        w_raw = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_raw, 64))
        w_bos = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_bos, 64))
        dk_r = old_s2.eval_dev_kl_gemma(lm, W_lm, softcap, dev_ref_raw, dev)
        dk_t = old_s2.eval_dev_kl_gemma(lm, W_lm, softcap, dev_ref_tpl, dev)
        cc_r_leg, _ = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, ref_chat_cache)
        g1h_r, _ = v0935.summarize_g1h_for_preds(t1_p, slice_indices, aux["g1h_metas"], gtok, base_cls_map)
        old_s2.restore_q_weights_any_hd(lm, orig_snap)

        y_preds_pri[s] = t1_p.astype(np.int64)
        np_final = out_dir / f"preds_{an}_pri.npy"
        np.save(out_dir / f"preds_{an}_pri.tmp.npy", t1_p.astype(np.uint32))
        os.replace(out_dir / f"preds_{an}_pri.tmp.npy", np_final)
        preds_pri_sha[f"s{s}"] = old_s2.sha256_file(np_final)
        rec500 = {
            "schema_version": EVAL_SCHEMA_VERSION, "arm": an, "group": GROUP_NAME, "seed": s, "step": FROZEN_STEPS,
            "heads": [f"L{l}H{h}" for l, h in SPEC4], "delta_l2": tm500["delta_l2"], "delta_sha256": sha_500[f"s{s}"],
            "train_meta": tm500, "apply_info": ai, "invariance": iv,
            "wt2_bos_nll": round(w_bos, 6), "d_wt2_bos_nll": round(w_bos - u_wt2_bos, 6),
            "wt2_raw_nll": round(w_raw, 6), "d_wt2_raw_nll": round(w_raw - u_wt2_raw, 6),
            "dev_kl_raw_bos": round(dk_r, 6), "dev_kl_template": round(dk_t, 6),
            "chat_cost_50": cc_r_leg, "free_replies_sha256": fre_sha,
            "e2_tables": e2_r, "g1h_primary": g1h_r,
            "forms": {"primary": sc_p, "raw": sc_r, "free": sc_f, "q_near": sc_q},
        }
        iw_mod._assert_no_privacy_leak(json.dumps(rec500, allow_nan=False), f"eval_{an}")
        old_s2.atomic_write_json(out_dir / f"eval_{an}.json", rec500)
        recs_500.append(rec500)
        ag = v0935.compute_aggregates(sc_p)
        print(
            f"  [EVAL500 {an}] W8={ag['WEAK_8']:.4f} rawW8={v0935.compute_aggregates(sc_r)['WEAK_8']:.4f} "
            f"tbl2={0.5*(sc_p[TABLE_2_CELLS[0]]['acc']+sc_p[TABLE_2_CELLS[1]]['acc']):.4f} "
            f"sV1={sc_p['scope_V1:py_nocmt']['acc']:.4f} acA={sc_p['c2:alias_chain:A']['acc']:.4f} "
            f"acB={sc_p['c2:alias_chain:B']['acc']:.4f} dWTb={w_bos - u_wt2_bos:+.6f} dWTr={w_raw - u_wt2_raw:+.6f}",
            flush=True,
        )

    del dev_ref_raw, dev_ref_tpl, A_map_cpu, G_map_cpu, tr_ids, tr_ans, wt2_bos, wt2_raw, pri_ids, raw_ids, free_ids, qn_ids

    # ==== PHASE 2: Item V eval (primary & raw) on UNTOUCHED, P1, W, U6B, & Y ====
    print("\n[PHASE 2] Evaluating all Item V cells (primary & raw) across UNTOUCHED, P1, W, U6B, & Y...", flush=True)
    def _eval_v(tag: str) -> dict[str, dict[str, np.ndarray]]:
        rp = abv_mod.eval_fp32_next_token_full(lm, W_lm, sc_val, v_pri, PAD_ID, d10_tids, batch_size=32)
        rr = abv_mod.eval_fp32_next_token_full(lm, W_lm, sc_val, v_raw, PAD_ID, d10_tids, batch_size=32)
        print(
            f"  [ITEM V {tag:24s}] pri_top1={(rp['top1']==v_ans).mean():.4f} (d10={(rp['d10_top1']==v_ans).mean():.4f}) | "
            f"raw_top1={(rr['top1']==v_ans).mean():.4f} (d10={(rr['d10_top1']==v_ans).mean():.4f})",
            flush=True,
        )
        return {"primary": rp, "raw": rr}

    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, [])["untargeted_q_o_and_donor_k_exact_match"] is True
    unt_v = _eval_v("UNTOUCHED")
    b0_idxs = sorted(range(len(v_pri)), key=lambda i: len(v_pri[i]))[:32]
    b0_ids = [v_pri[i] for i in b0_idxs]
    z_pre = abv_mod.eval_fp32_next_token_full(lm, W_lm, sc_val, b0_ids, PAD_ID, d10_tids, batch_size=32)
    assert np.array_equal(z_pre["top1"], unt_v["primary"]["top1"][b0_idxs])
    assert float(np.max(np.abs(z_pre["d10_probs"] - unt_v["primary"]["d10_probs"][b0_idxs]))) == 0.0

    arms_v: dict[str, dict[int, dict[str, dict[str, np.ndarray]]]] = {
        "P1_SPEC4_BROAD": {}, "UNION6_VARIED_W": {}, "UNION6_BROAD": {}, GROUP_NAME: {},
    }
    for nm, heads, pmap in (
        ("P1_SPEC4_BROAD", SPEC4, p1_delta_paths),
        ("UNION6_VARIED_W", UNION6, w_delta_paths),
        ("UNION6_BROAD", UNION6, u6b_delta_paths),
        (GROUP_NAME, SPEC4, dp_500),
    ):
        for s in SEEDS_3:
            old_s2.apply_gemma_delta_any_hd(lm, orig_snap, pmap[s])
            assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(heads))["untargeted_q_o_and_donor_k_exact_match"] is True
            arms_v[nm][s] = _eval_v(f"{nm}_s{s}")
            old_s2.restore_q_weights_any_hd(lm, orig_snap)

    assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, [])["untargeted_q_o_and_donor_k_exact_match"] is True
    z_post = abv_mod.eval_fp32_next_token_full(lm, W_lm, sc_val, b0_ids, PAD_ID, d10_tids, batch_size=32)
    z_post_diff = float(np.max(np.abs(z_post["d10_probs"] - z_pre["d10_probs"])))
    assert np.array_equal(z_post["top1"], z_pre["top1"]) and z_post_diff == 0.0
    del z_pre, z_post, v_pri, v_raw

    # Exact Item V parity checks vs d38dfb45 (UNTOUCHED, U6B), 6b63e9d1 (W), & ebe2aec5 (P1 incl. per-seed!)
    v_ref_iv = v_rep["item_v_oot_weak8"]
    p1_ref_iv = x_rep["part2_p1_spec4_broad_item_v"]
    for fm in ("primary", "raw"):
        for sk in v_ref_keys:
            ix = cix[sk]
            assert abs(float((unt_v[fm]["top1"][ix] == v_ans[ix]).mean()) - float(v_ref_iv["untouched"][fm][sk]["acc_top1"])) <= 1e-6
            obs_u6 = float(np.mean([float((arms_v["UNION6_BROAD"][s][fm]["top1"][ix] == v_ans[ix]).mean()) for s in SEEDS_3]))
            assert abs(obs_u6 - float(v_ref_iv["edited_arms"]["UNION6_BROAD"][fm][sk]["top1_boot_pooled"]["edit_mean_unrounded"])) <= 1e-6
        for sk in skeys:
            ix = cix[sk]
            obs_w = float(np.mean([float((arms_v["UNION6_VARIED_W"][s][fm]["top1"][ix] == v_ans[ix]).mean()) for s in SEEDS_3]))
            assert abs(obs_w - float(w_rep["item_v_paired_results"][fm][sk]["top1_w_vs_untouched"]["edit_mean_unrounded"])) <= 1e-6
            obs_p1 = float(np.mean([float((arms_v["P1_SPEC4_BROAD"][s][fm]["top1"][ix] == v_ans[ix]).mean()) for s in SEEDS_3]))
            assert abs(obs_p1 - float(p1_ref_iv[fm][sk]["acc_top1_unrounded"])) <= 1e-6, (fm, sk, obs_p1)
            for si, s in enumerate(SEEDS_3):
                obs_ps = float((arms_v["P1_SPEC4_BROAD"][s][fm]["top1"][ix] == v_ans[ix]).mean())
                assert abs(obs_ps - float(p1_ref_iv[fm][sk]["acc_top1_seeds"][si])) <= 1e-6, (fm, sk, s, obs_ps)

    # ==== PHASE 3 (VERY LAST GPU PHASE — c50_mod moves model to CPU!): IEEE fp32 chat50 KL ====
    print("\n[PHASE 3] Evaluating IEEE fp32 L15-tail chat50 KL + id48 (allow_tf32=False, 89851fa)...", flush=True)
    fp32_ctx = c50_mod.build_chat50_fp32_context(
        model, lm, W_lm, sc_val, gtok, chat50_ids, ref_chat_cache,
        ALL_EVAL_LAYERS, START_LAYER, dev, batch_size=10,
    )
    fp32_meta = dict(fp32_ctx["meta"])
    zc = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, {}, dev, scale=0.0)
    assert zc["mean_kl_first32_full_vocab"] == 0.0 and zc["frac_identical_tok_seq_48"] == 1.0

    # Parity on full 6-head U6B s101, full 6-head W s101, & full 4-head P1 s101
    du101, _, _ = d0_mod.load_delta_dq(u6b_delta_paths[101])
    u6_c50_diff = abs(float(c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, du101, dev, scale=1.0)["mean_kl_first32_full_vocab"]) - EXPECTED_U6B_CHAT50_S101_KL)
    assert u6_c50_diff <= 1e-11, u6_c50_diff
    del du101

    dw101, _, _ = d0_mod.load_delta_dq(w_delta_paths[101])
    w_s101_exp = float(w_rep["chat50_fp32_l15_tail_primary"]["step_500_kl_seeds"][0])
    w_c50_diff = abs(float(c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, dw101, dev, scale=1.0)["mean_kl_first32_full_vocab"]) - w_s101_exp)
    assert w_c50_diff <= 1e-11, w_c50_diff
    del dw101

    dp1_101, _, _ = d0_mod.load_delta_dq(p1_delta_paths[101])
    p1_c50_diff = abs(float(c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, dp1_101, dev, scale=1.0)["mean_kl_first32_full_vocab"]) - EXPECTED_P1_CHAT50_S101_KL)
    assert p1_c50_diff <= 1e-11, p1_c50_diff
    del dp1_101

    dy100, _, _ = d0_mod.load_delta_dq(dp_100[101])
    fp32_s101_100 = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, dy100, dev, scale=1.0)
    del dy100

    fp32_500: dict[str, Any] = {}
    for s in SEEDS_3:
        dy, _, _ = d0_mod.load_delta_dq(dp_500[s])
        fp32_500[f"s{s}"] = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, dy, dev, scale=1.0)
        del dy
    c50_mod.release_chat50_fp32_context(fp32_ctx)
    del fp32_ctx, ref_chat_cache, chat50_ids

    del orig_snap, W_lm, lm_head, _norm, _layers, lm, model, softcap
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    resid_mb = round(torch.cuda.memory_allocated(dev) / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB"

    for s in SEEDS_3:
        assert old_s2.sha256_file(p1_delta_paths[s]) == EXPECTED_P1_DELTA_SHAS[s]
        assert old_s2.sha256_file(w_delta_paths[s]) == EXPECTED_W_DELTA_SHAS[s]
        assert old_s2.sha256_file(u6b_delta_paths[s]) == EXPECTED_U6B_DELTA_SHAS[s]
        assert old_s2.sha256_file(m2_delta_paths[s]) == iw_mod.EXPECTED_M2_DELTA_SHAS[s]

    # ==== PHASE 4: Summaries, paired bootstraps (vs P1, W, U6B, UNTOUCHED), label & referee ====
    unt_aggs = {fm: v0935.compute_aggregates(chat_rec["forms"][fm]) for fm in ("primary", "q_near", "raw", "free")}
    gs500 = fu_mod.summarize_group_any_n(GROUP_NAME, SPEC4, recs_500, unt_aggs, u_wt2_bos, u_wt2_raw)
    gs500["mix"] = "VARIED_9600_ITEM_W"
    gs500["chat_cost_50_legacy_bf16_note"] = "Legacy bf16 chat_cost_50_mean is RETIRED below 1e-3 (89851fa); use chat50_fp32_l15_tail_primary."
    cb500 = v0935.evaluate_cost_bars(
        unt_pri, [r["forms"]["primary"] for r in recs_500], [float(r["d_wt2_bos_nll"]) for r in recs_500], u_wt2_bos,
    )
    cb500["entity_in_box_B_caveat_1624pt"] = "c2:entity_in_box:B (untouched 0.03125) cannot detect damage."

    w8_ix = np.concatenate([np.asarray(slice_indices[c], dtype=np.int64) for c in v0935.WEAK_8_CELLS])
    assert w8_ix.size == 1280
    y_weak8_hits = sum(int((y_preds_pri[s][w8_ix] == ans_arr[w8_ix]).sum()) for s in SEEDS_3)
    y_weak8_unr = y_weak8_hits / 3840.0

    rsy_p, rsy_c = [np.random.default_rng(c) for c in np.random.SeedSequence(SEED_Y_BOOT_SYNTH).spawn(2)]
    rv_p = np.random.default_rng(SEED_Y_BOOT_V_POOL)
    rv_c = np.random.default_rng(SEED_Y_BOOT_V_CLUST)

    synth_slices = (
        ("WEAK_8_pooled_1280", w8_ix),
        ("table_rows_2_pooled_320", np.concatenate([np.asarray(slice_indices[c], dtype=np.int64) for c in TABLE_2_CELLS])),
        ("scope_V1:py_nocmt", np.asarray(slice_indices["scope_V1:py_nocmt"], dtype=np.int64)),
        ("c2:alias_chain:A", np.asarray(slice_indices["c2:alias_chain:A"], dtype=np.int64)),
        ("c2:alias_chain:B", np.asarray(slice_indices["c2:alias_chain:B"], dtype=np.int64)),
        ("c2:func_arg_binding:A", np.asarray(slice_indices["c2:func_arg_binding:A"], dtype=np.int64)),
        ("c2:func_arg_binding:B", np.asarray(slice_indices["c2:func_arg_binding:B"], dtype=np.int64)),
    )
    sy_vs_unt, sy_vs_p1, sy_vs_w, sy_vs_u6b = {}, {}, {}, {}
    for lbl, ix in synth_slices:
        u_ok = {s: (t1_p0[ix] == ans_arr[ix]).astype(np.int64) for s in SEEDS_3}
        p1_ok = {s: (p1_preds_pri[s][ix] == ans_arr[ix]).astype(np.int64) for s in SEEDS_3}
        w_ok = {s: (w_preds_pri[s][ix] == ans_arr[ix]).astype(np.int64) for s in SEEDS_3}
        u6_ok = {s: (u6b_preds_pri[s][ix] == ans_arr[ix]).astype(np.int64) for s in SEEDS_3}
        y_ok = {s: (y_preds_pri[s][ix] == ans_arr[ix]).astype(np.int64) for s in SEEDS_3}
        sy_vs_unt[lbl] = iw_mod.paired_binary_boot_both(u_ok, y_ok, rsy_p, rsy_c)
        sy_vs_p1[lbl] = iw_mod.paired_binary_boot_both(p1_ok, y_ok, rsy_p, rsy_c)
        sy_vs_w[lbl] = iw_mod.paired_binary_boot_both(w_ok, y_ok, rsy_p, rsy_c)
        sy_vs_u6b[lbl] = iw_mod.paired_binary_boot_both(u6_ok, y_ok, rsy_p, rsy_c)

    ac7: dict[str, Any] = {}
    for fm in ("A", "B"):
        cn = f"c2:alias_chain:{fm}"
        ix = np.asarray(slice_indices[cn], dtype=np.int64)
        pm = [s4_mod.parse_alias_chain(raw_prompts[i], fm, str(records[i]["ans_str"]), str(records[i]["comp_str"])) for i in ix]
        ac7[cn] = {
            "note_1624pt": "alias_chain:A carries a hint comment." if fm == "A" else "alias_chain:B is the cleanest held-out cell (no hint line, 0.000 8-gram overlap).",
            "pooled": s4_mod.classify_alias_chain_7class(np.concatenate([y_preds_pri[s][ix] for s in SEEDS_3]), pm * 3, tid_to_digit),
        }

    item_v_paired: dict[str, dict[str, Any]] = {"primary": {}, "raw": {}}
    for fm in ("primary", "raw"):
        for sk in skeys:
            ix = cix[sk]; a_s = v_ans[ix]; c_s = v_cmp[ix]
            u_t1 = {s: (unt_v[fm]["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
            p1_t1 = {s: (arms_v["P1_SPEC4_BROAD"][s][fm]["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
            w_t1 = {s: (arms_v["UNION6_VARIED_W"][s][fm]["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
            u6_t1 = {s: (arms_v["UNION6_BROAD"][s][fm]["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
            y_t1 = {s: (arms_v[GROUP_NAME][s][fm]["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
            u_d10 = {s: (unt_v[fm]["d10_top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
            p1_d10 = {s: (arms_v["P1_SPEC4_BROAD"][s][fm]["d10_top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
            w_d10 = {s: (arms_v["UNION6_VARIED_W"][s][fm]["d10_top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
            u6_d10 = {s: (arms_v["UNION6_BROAD"][s][fm]["d10_top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
            y_d10 = {s: (arms_v[GROUP_NAME][s][fm]["d10_top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
            nd_s = [float(np.mean([int(x) not in d10_set for x in arms_v[GROUP_NAME][s][fm]["top1"][ix]])) for s in SEEDS_3]
            ms_s = [float(arms_v[GROUP_NAME][s][fm]["d10_mass"][ix].mean()) for s in SEEDS_3]
            cp_s = [float((arms_v[GROUP_NAME][s][fm]["top1"][ix] == c_s).mean()) for s in SEEDS_3]
            yh = sum(int(y_t1[s].sum()) for s in SEEDS_3)
            item_v_paired[fm][sk] = {
                "n": int(ix.size),
                "hits_of_3n": yh,
                "y_top1_seeds": [round(float(y_t1[s].mean()), 6) for s in SEEDS_3],
                "y_d10_seeds": [round(float(y_d10[s].mean()), 6) for s in SEEDS_3],
                "y_non_digit_rate_mean": round(float(np.mean(nd_s)), 6),
                "y_d10_mass_mean": round(float(np.mean(ms_s)), 6),
                "y_said_comp_top1_mean": round(float(np.mean(cp_s)), 6),
                "top1_vs_untouched": iw_mod.paired_binary_boot_both(u_t1, y_t1, rv_p, rv_c),
                "top1_vs_p1_spec4_broad": iw_mod.paired_binary_boot_both(p1_t1, y_t1, rv_p, rv_c),
                "top1_vs_item_w": iw_mod.paired_binary_boot_both(w_t1, y_t1, rv_p, rv_c),
                "top1_vs_union6_broad": iw_mod.paired_binary_boot_both(u6_t1, y_t1, rv_p, rv_c),
                "d10_companion_vs_untouched": iw_mod.paired_binary_boot_both(u_d10, y_d10, rv_p, rv_c),
                "d10_companion_vs_p1_spec4_broad": iw_mod.paired_binary_boot_both(p1_d10, y_d10, rv_p, rv_c),
                "d10_companion_vs_item_w": iw_mod.paired_binary_boot_both(w_d10, y_d10, rv_p, rv_c),
                "d10_companion_vs_union6_broad": iw_mod.paired_binary_boot_both(u6_d10, y_d10, rv_p, rv_c),
            }

    fp32_kls = [float(fp32_500[f"s{s}"]["mean_kl_first32_full_vocab"]) for s in SEEDS_3]
    fp32_kls_r = [float(fp32_500[f"s{s}"]["mean_kl_first32_fp32ref_full_vocab"]) for s in SEEDS_3]
    fp32_id48s = [float(fp32_500[f"s{s}"]["frac_identical_tok_seq_48"]) for s in SEEDS_3]
    y_c50_mean = float(np.mean(fp32_kls))

    y_t12_hits = int(item_v_paired["primary"]["V:T1_T2_pooled"]["hits_of_3n"])
    y_s3_pri_hits = int(item_v_paired["primary"]["V:S3_scope_return"]["hits_of_3n"])
    y_s3_raw_hits = int(item_v_paired["raw"]["V:S3_scope_return"]["hits_of_3n"])

    labels, referee = classify_item_y_and_score_referee(
        y_t12_pri_hits=y_t12_hits,
        y_s3_pri_hits=y_s3_pri_hits,
        y_s3_raw_hits=y_s3_raw_hits,
        y_chat50_kl_unrounded=y_c50_mean,
        n_missed_cost_bars=int(cb500["n_missed_cost_bars"]),
    )

    report = {
        "status": "OK",
        "experiment": "item_y_spec4_on_varied_w_mix",
        "group_name": GROUP_NAME,
        "authority_ref": "AUTHOR'S NOTE 2026-12-09 06:11 PT Item Y",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "open_book_disclaimer": (
            "Exploratory open-book chat-model diagnostic only (0 paper/ diffs, zero raw text stored). "
            "WEAK-8 measures single-pass accuracy on new items of trained task templates (reported without a label here); "
            "always report alias_chain:B beside WEAK-8. fab and eib are trained in BROAD_9600; "
            "entity_in_box:B (untouched 0.03125) cannot detect damage. W's inner-answer share is 25% of all scope items."
        ),
        "zero_text_stored": True,
        "q_row_only_deltas_asserted": True,
        "allow_tf32": False,
        "ci_zero_eps_standing_rule": CI_ZERO_EPS,
        "one_factor_ablation_note": (
            "Identical to P1_SPEC4_BROAD (SPEC4 heads, P1 K-FAC 93e324f1, mu=2000 summed, 500 steps, LR=3e-4, warmup=30, "
            "cosine to 0.1x, seeds s101..s103) except mix = VARIED_9600_ITEM_W (3ce2ef4c...); "
            "simultaneously a head-set ablation vs Item W (SPEC4 vs UNION6 on identical mix 3ce2ef4c...)."
        ),
        "heads": [f"L{l}H{h}" for l, h in SPEC4],
        "n_params": EXPECTED_SPEC4_PARAMS,
        "training_recipe": {
            "mix": "VARIED_9600_ITEM_W",
            "mix_n": 9600,
            "w_mix_ids_sha256": EXPECTED_W_MIX_IDS_SHA,
            "w_raw_prompts_sha256": EXPECTED_W_RAW_PROMPTS_SHA,
            "mode": "non_thinking_empty_think_block",
            "mu_summed": FROZEN_MU,
            "steps": FROZEN_STEPS,
            "early_step": EARLY_STEP,
            "lr": FROZEN_LR,
            "warmup_steps": FROZEN_WARMUP_STEPS,
            "cosine_min_mult": FROZEN_COSINE_MIN_MULT,
            "seeds": list(SEEDS_3),
            "rng_seeds": [int(v0935.SEED_TRAIN_BASE_BROAD + s) for s in SEEDS_3],
        },
        "seeds": {
            "w_mix_gen_reused": SEED_W_GEN_REUSED,
            "y_boot_synth_seedseq_spawn2": SEED_Y_BOOT_SYNTH,
            "y_boot_v_pooled": SEED_Y_BOOT_V_POOL,
            "y_boot_v_clustered": SEED_Y_BOOT_V_CLUST,
            "n_boot": N_BOOT,
        },
        "upstream_hashes": {
            "item_w_script": EXPECTED_ITEM_W_SCRIPT_SHA,
            "item_w2_script": EXPECTED_ITEM_W2_SCRIPT_SHA,
            "item_w_report": EXPECTED_ITEM_W_REP_SHA,
            "item_x_report": EXPECTED_ITEM_X_REP_SHA,
            "p1_report": EXPECTED_P1_REP_SHA,
            "ext_kfac_reused": iw_mod.EXPECTED_EXT_KFAC_SHA,
            "w_mix_ids_sha256": EXPECTED_W_MIX_IDS_SHA,
            "p1_saved_deltas": {f"s{s}": EXPECTED_P1_DELTA_SHAS[s] for s in SEEDS_3},
            "p1_preds_pri_npy": {f"s{s}": EXPECTED_P1_PREDS_PRI_SHAS[s] for s in SEEDS_3},
            "w_saved_deltas": {f"s{s}": EXPECTED_W_DELTA_SHAS[s] for s in SEEDS_3},
            "u6b_saved_deltas": {f"s{s}": EXPECTED_U6B_DELTA_SHAS[s] for s in SEEDS_3},
            "m2_saved_deltas": {f"s{s}": iw_mod.EXPECTED_M2_DELTA_SHAS[s] for s in SEEDS_3},
        },
        "kfac_psd_audit_spec4_93e324f1": kfac_psd_spec4,
        "saved_deltas_sha256": {"step100": sha_100, "step500": sha_500},
        "saved_preds_pri_sha256": preds_pri_sha,
        "parity_and_controls": {
            "item_v_exact_parity_vs_d38dfb45_6b63e9d1_ebe2aec5": True,
            "item_v_zero_control_post_diff": z_post_diff,
            "chat50_zero_control_kl": 0.0,
            "chat50_zero_control_id48": 1.0,
            "chat50_u6b_s101_abs_diff": float(f"{u6_c50_diff:.3e}"),
            "chat50_w_s101_abs_diff": float(f"{w_c50_diff:.3e}"),
            "chat50_p1_s101_abs_diff": float(f"{p1_c50_diff:.3e}"),
            "chat50_reference_meta": fp32_meta,
            "all_12_saved_ref_deltas_untouched_post_run": True,
        },
        "wt2_baselines": {"with_bos": u_wt2_bos, "without_bos": u_wt2_raw},
        "labels_0611pt": labels,
        "referee_scorecard_0611pt": referee,
        "step_100_summary": {
            "delta_l2_mean": round(float(np.mean([r["delta_l2"] for r in recs_100])), 5),
            "dWT2_with_BOS_mean": round(float(np.mean([r["d_wt2_bos_nll"] for r in recs_100])), 6),
            "dWT2_without_BOS_mean": round(float(np.mean([r["d_wt2_raw_nll"] for r in recs_100])), 6),
            "s101_fp32_chat50_kl": float(fp32_s101_100["mean_kl_first32_full_vocab"]),
            "s101_fp32_id48": float(fp32_s101_100["frac_identical_tok_seq_48"]),
            "primary_WEAK_8_mean": round(float(np.mean([v0935.compute_aggregates(r["forms"]["primary"])["WEAK_8"] for r in recs_100])), 5),
            "raw_WEAK_8_mean": round(float(np.mean([v0935.compute_aggregates(r["forms"]["raw"])["WEAK_8"] for r in recs_100])), 5),
            "q_near_WEAK_8_mean": round(float(np.mean([v0935.compute_aggregates(r["forms"]["q_near"])["WEAK_8"] for r in recs_100])), 5),
            "alias_chain_B_primary_mean": round(float(np.mean([r["forms"]["primary"]["c2:alias_chain:B"]["acc"] for r in recs_100])), 5),
        },
        "step_500_group_summary": gs500,
        "step_500_weak8_primary_hits_of_3840": y_weak8_hits,
        "step_500_weak8_primary_unrounded": y_weak8_unr,
        "step_500_cost_bars": cb500,
        "step_500_alias_chain_7class_primary": ac7,
        "step_500_paired_synth_vs_untouched": sy_vs_unt,
        "step_500_paired_synth_vs_p1_spec4_broad": sy_vs_p1,
        "step_500_paired_synth_vs_item_w": sy_vs_w,
        "step_500_paired_synth_vs_union6_broad": sy_vs_u6b,
        "cosines_spec4_vs_p1_f64": _compute_cosines_subset(dp_500, p1_delta_paths, SPEC4),
        "cosines_shared2_vs_item_w_f64": _compute_cosines_subset(dp_500, w_delta_paths, SHARED_SPEC4_UNION6),
        "cosines_shared2_vs_union6_broad_f64": _compute_cosines_subset(dp_500, u6b_delta_paths, SHARED_SPEC4_UNION6),
        "item_v_paired_results": item_v_paired,
        "chat50_fp32_l15_tail_primary": {
            "protocol": "common L15 IEEE fp32-tail (allow_tf32=False, exact 89851fa protocol)",
            "step_500_mean_kl_first32_full_vocab": float(f"{y_c50_mean:.8e}"),
            "step_500_mean_kl_unrounded": y_c50_mean,
            "ratio_vs_union6_broad": round(y_c50_mean / EXPECTED_U6B_CHAT50_KL_UNROUNDED, 6),
            "ratio_vs_union6_broad_unrounded": y_c50_mean / EXPECTED_U6B_CHAT50_KL_UNROUNDED,
            "ratio_vs_p1_spec4_broad": round(y_c50_mean / EXPECTED_P1_CHAT50_KL_MEAN, 6),
            "ratio_vs_item_w": round(y_c50_mean / EXPECTED_W_CHAT50_KL_UNROUNDED, 6),
            "step_500_kl_seeds": fp32_kls,
            "step_500_mean_kl_fp32ref_full_vocab": float(f"{float(np.mean(fp32_kls_r)):.8e}"),
            "step_500_mean_id48_teacher_forced": round(float(np.mean(fp32_id48s)), 5),
            "step_500_id48_seeds": fp32_id48s,
            "step_500_per_seed_full": fp32_500,
            "step_100_s101": fp32_s101_100,
        },
        "env": {"python": platform.python_version()},
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": round(time.time() - t0, 2),
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }
    rep_str = json.dumps(report, allow_nan=False)
    iw_mod._assert_no_privacy_leak(rep_str, "item_y_report")
    old_s2.atomic_write_json(rep_path, report)
    rsha = old_s2.sha256_file(rep_path)
    print(
        f"\n[DONE ITEM Y] {rep_path.name} ({rep_path.stat().st_size} B, SHA={rsha}) in {report['elapsed_sec']:.1f}s | "
        f"Y_BEST_OF_BOTH={labels['Y_BEST_OF_BOTH']} | T12={y_t12_hits/960:.4f} S3 pri={y_s3_pri_hits/480:.4f} raw={y_s3_raw_hits/480:.4f} | "
        f"W8={y_weak8_unr:.4f} acB={gs500['cell_means_primary']['c2:alias_chain:B']['mean']:.4f} miss={cb500['n_missed_cost_bars']} | "
        f"c50={y_c50_mean:.4e} ({y_c50_mean/EXPECTED_U6B_CHAT50_KL_UNROUNDED:.3f}x U6B) | ref={referee['score_str']} | post_vram={resid_mb:.2f} MB",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Item Y: SPEC4 heads on Item W varied-surface mix (3 seeds, 500 steps).")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--report-path", default=None)
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
