#!/usr/bin/env python3
"""AUTHOR'S NOTE 2026-12-08 21:00 PT — Item W2:
Item W at 1,000 Steps (training, 3 seeds s101..s103).

Exploratory open-book training-budget ablation on
google/gemma-4-E2B-it@4adf15748de9e1a0097b6274cee9c15836c41c37
(TF32 disabled, fp32 softcap=30.0 readout, zero paper/ diffs, zero raw text stored).

One-factor ablation against Item W (d1dc82d, script be5afe2f, report 6b63e9d1):
  - Reuses iw_mod.build_item_w_training_mix(..., SEED_W_GEN=20262880) verbatim and hard-asserts
    exact w_mix_ids_sha256 == 3ce2ef4c953ee21701f923ed1a115db209fd62c06d384c2c4b065cc13b62ecf3.
  - Same UNION6 6 Q-row heads (L24H7, L24H3, L15H1, L29H1, L27H7, L29H5; 3,932,160 params).
  - Same reused frozen K-FAC curvature factors 93e324f1... (all 14 X_struct cells + fluency; NO thinking pool).
  - Same mu=2000 summed, LR=3e-4, warmup=30, cosine to 0.1x over the FULL 1,000-step run,
    non-thinking (empty think block), seeds s101..s103 (rng = SEED_TRAIN_BASE_BROAD + s).
  - ONLY factor changed: steps = 1,000 (instead of 500). Saves & evaluates BOTH step 500 AND step 1,000.
    NOTE: because cosine decay spans 1,000 steps, LR at step 500 is ~1.7156e-4 (vs 3.0e-5 in W's 500-step run).

Evaluation (both step 500 AND step 1,000):
  - Full UNION6_BROAD synthetic eval (4 forms, WEAK-8 cells, table_rows_2, scope_V1, alias_chain A/B
    + 7-class, fab:A/B [trained in BROAD_9600], entity_in_box:B [unt 0.03125 cannot detect damage],
    cost bars, e2_tables, g1h_primary, paired dWT2 w/ & w/o BOS).
  - All Item V cells on frozen 1,120 items (284648cd...), primary & raw (full-vocab top-1 + d10 comp),
    paired vs Item W (step-500), vs UNION6_BROAD (step-500), and vs UNTOUCHED.
  - IEEE fp32 L15-tail chat50 KL + id48 (89851fa protocol, run LAST after all forward evals) on ALL 3 seeds
    for BOTH step 500 AND step 1,000 (with exact parity checks on full 6-head s101 of U6B & W).

Labels (step 1,000, 3-seed means, primary full-vocab fp32 top-1, standing > 1e-12 CI rule):
  - W2_IN_TEMPLATE_RECOVERED: primary WEAK-8 >= 0.94 (exact >= 3610/3840) AND 0 missed cost bars.
  - W2_TRANSFER_HELD: primary T1+T2 pooled >= W's unrounded T1+T2 - 0.03 (584/960 - 0.03 = 0.57833333...,
    exact >= 556/960).
  - W2_CHAT_OK: fp32 chat50 KL (first-32 full vocab) <= 1.25x UNION6_BROAD's 4.39320212e-5 unrounded
    (ratio computed unrounded; agreement vs 4.3932e-5 also logged).

Blind referee predictions (verbatim from AUTHOR'S NOTE 2026-12-08 21:00 PT):
  - W2-P1 (low confidence): W2_IN_TEMPLATE_RECOVERED is FALSE
      (primary WEAK-8 rises but stays below 0.94).
  - W2-P2: W2_TRANSFER_HELD.
  - W2-P3 (low confidence): W2_CHAT_OK.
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
EVAL_SCHEMA_VERSION = "gemma4_e2b_it_item_w2_1000steps_v1_2100pt"

GROUP_NAME = "UNION6_VARIED_W2"
SEEDS_3: tuple[int, int, int] = (101, 102, 103)
UNION6: tuple[tuple[int, int], ...] = iw_mod.UNION6
TOUCHED_LAYERS_TRAIN: tuple[int, ...] = (15, 24, 27, 29)
EXPECTED_U6B_PARAMS = 3_932_160
FROZEN_MU = 2000.0
W2_TOTAL_STEPS = 1000
W2_EARLY_STEP = 500
FROZEN_LR = 3e-4
FROZEN_WARMUP_STEPS = 30
FROZEN_COSINE_MIN_MULT = 0.1
N_BOOT = 10_000
CI_ZERO_EPS = 1e-12

# Reused mix seed for EXACT w_mix_ids_sha256; fresh unused bootstrap seeds (Item X = 20262885..87)
SEED_W_GEN_REUSED = iw_mod.SEED_W_GEN  # 20262880
SEED_W2_BOOT_SYNTH = 20262888
SEED_W2_BOOT_V_POOL = 20262889
SEED_W2_BOOT_V_CLUST = 20262890

# Pinned immutable upstream SHA-256s
EXPECTED_ITEM_W_SCRIPT_SHA = "be5afe2f65d907640f45243335b63d3a9c44e762ad5bbc65294621dc0f271ca8"
EXPECTED_ITEM_W_REP_SHA = "6b63e9d16bae59236e7346b9801d6d9a184a64408bdeba0aaa813e718d48430a"
EXPECTED_W_MIX_IDS_SHA = "3ce2ef4c953ee21701f923ed1a115db209fd62c06d384c2c4b065cc13b62ecf3"
EXPECTED_W_RAW_PROMPTS_SHA = "125c5a8e06491b42dfd695bfac863ae55b431faa145859a1a59a553104fb13c2"
EXPECTED_W_DELTA_SHAS: dict[int, str] = {
    101: "ae74e3f6f823f10b0bb69cacbcde086119e089241b5081057e81dc265e577272",
    102: "0ad066021c0027686c14d5873ead2f6dcda29ac7cff36ad8c28afe43f7e14a12",
    103: "1800d1fbb01865fed5c6bafd81af8f50aaf34cb7da0e4896b91c4529d3bb84b9",
}
EXPECTED_W_PREDS_PRI_SHAS: dict[int, str] = {
    101: "6b31fbdb0c1ad9f840afdb28620513686754c31fceafca6ce5e61f523d775d08",
    102: "b07ef113200d15c68841bfe59183ccd0a7e6bbf791ebce10ce9b549677d11290",
    103: "b901d7c97e2ed5f61701eace9fed8872eb1a631c74e864565a0afd78b9ca63d3",
}
EXPECTED_W_T12_PRI_HITS = 584  # 584 / 960 = 0.6083333333333333
EXPECTED_W_WEAK8_PRI_HITS = 2973  # 2973 / 3840 = 0.77421875
EXPECTED_W_CHAT50_KL_UNROUNDED = 3.8793171200000004e-05
EXPECTED_U6B_CHAT50_KL_UNROUNDED = iw_mod.EXPECTED_U6B_CHAT50_KL_UNROUNDED
EXPECTED_U6B_CHAT50_KL_NOTE_2100 = 4.3932e-05
EXPECTED_U6B_CHAT50_S101_KL = iw_mod.EXPECTED_U6B_CHAT50_S101_KL
TABLE_2_CELLS = iw_mod.TABLE_2_CELLS


def default_report_path() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_gemma4_e2b_it_item_w2_1000steps_report.json"


def default_out_dir() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts" / "gemma4_e2b_it_item_w2_1000steps"


def _w_dir() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts" / "gemma4_e2b_it_item_w_varied_surface"


def cosine_lr_at_step(step: int, total_steps: int = W2_TOTAL_STEPS) -> float:
    """Exact LR formula inside fu_mod.train_one_kfac_delta_general."""
    if step <= FROZEN_WARMUP_STEPS:
        return FROZEN_LR * (step / float(FROZEN_WARMUP_STEPS))
    prog = (step - FROZEN_WARMUP_STEPS) / float(max(1, total_steps - FROZEN_WARMUP_STEPS))
    return FROZEN_LR * (FROZEN_COSINE_MIN_MULT + (1.0 - FROZEN_COSINE_MIN_MULT) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def classify_item_w2_and_score_referee(
    *,
    w2_weak8_pri_hits: int,
    w_weak8_pri_hits: int,
    n_missed_cost_bars: int,
    w2_t12_pri_hits: int,
    w_t12_pri_hits: int,
    w2_chat50_kl_unrounded: float,
    u6b_chat50_kl_unrounded: float = EXPECTED_U6B_CHAT50_KL_UNROUNDED,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Exact 21:00 PT Item W2 labels (step 1,000, 3-seed means, primary scorer)."""
    # Exact rational checks:
    # WEAK-8 >= 0.94 = 47/50 over 3840: 50 * hits >= 47 * 3840 (= 180480) -> hits >= 3610
    w8_ok = bool(50 * int(w2_weak8_pri_hits) >= 47 * 3840)
    cb_ok = bool(int(n_missed_cost_bars) == 0)
    in_tmpl_rec = bool(w8_ok and cb_ok)

    # T1+T2 >= W_unrounded - 0.03 = (w_hits / 960) - (3 / 100)
    # 100 * w2_hits >= 100 * w_hits - 3 * 960  (= 100*584 - 2880 = 55520 -> w2_hits >= 556)
    tr_held = bool(100 * int(w2_t12_pri_hits) >= 100 * int(w_t12_pri_hits) - 3 * 960)
    w2_t12_unr = int(w2_t12_pri_hits) / 960.0
    w_t12_unr = int(w_t12_pri_hits) / 960.0
    tr_held_vs_rounded_note = bool(w2_t12_unr >= 0.578333 - 1e-15)

    kl_ratio_unr = float(w2_chat50_kl_unrounded) / float(u6b_chat50_kl_unrounded)
    kl_ratio_note = float(w2_chat50_kl_unrounded) / float(EXPECTED_U6B_CHAT50_KL_NOTE_2100)
    chat_ok = bool(kl_ratio_unr <= 1.25 + 1e-15)
    chat_ok_note = bool(kl_ratio_note <= 1.25 + 1e-15)

    w2_w8_unr = int(w2_weak8_pri_hits) / 3840.0
    w_w8_unr = int(w_weak8_pri_hits) / 3840.0

    labels = {
        "W2_IN_TEMPLATE_RECOVERED": in_tmpl_rec,
        "W2_IN_TEMPLATE_RECOVERED_components": {
            "weak8_ge_0p94": w8_ok,
            "zero_missed_cost_bars": cb_ok,
        },
        "W2_TRANSFER_HELD": tr_held,
        "W2_TRANSFER_HELD_vs_note_rounded_0p578333": tr_held_vs_rounded_note,
        "transfer_held_exact_vs_note_agree": bool(tr_held == tr_held_vs_rounded_note),
        "W2_CHAT_OK": chat_ok,
        "W2_CHAT_OK_vs_note_4p3932e5": chat_ok_note,
        "chat_ok_unrounded_vs_note_agree": bool(chat_ok == chat_ok_note),
        "inputs": {
            "w2_weak8_pri_hits_of_3840": int(w2_weak8_pri_hits),
            "w2_weak8_pri_unrounded": w2_w8_unr,
            "w2_weak8_pri": round(w2_w8_unr, 6),
            "w_weak8_pri_hits_of_3840": int(w_weak8_pri_hits),
            "w_weak8_pri_unrounded": w_w8_unr,
            "weak8_bar_min_hits_of_3840": 3610,
            "n_missed_cost_bars": int(n_missed_cost_bars),
            "w2_t12_pri_hits_of_960": int(w2_t12_pri_hits),
            "w2_t12_pri_unrounded": w2_t12_unr,
            "w2_t12_pri": round(w2_t12_unr, 6),
            "w_t12_pri_hits_of_960": int(w_t12_pri_hits),
            "w_t12_pri_unrounded": w_t12_unr,
            "t12_bar_unrounded": w_t12_unr - 0.03,
            "t12_bar_min_hits_of_960": ((100 * int(w_t12_pri_hits) - 3 * 960) + 99) // 100,
            "w2_chat50_kl_unrounded": float(w2_chat50_kl_unrounded),
            "u6b_chat50_kl_unrounded": float(u6b_chat50_kl_unrounded),
            "chat50_kl_ratio_unrounded": kl_ratio_unr,
            "chat50_kl_ratio_vs_note_unrounded": kl_ratio_note,
            "chat50_kl_ratio": round(kl_ratio_unr, 6),
        },
    }

    p1_bool = bool(not in_tmpl_rec)
    p1_paren = bool(int(w2_weak8_pri_hits) > int(w_weak8_pri_hits) and (not w8_ok))
    checks = {
        "W2-P1": {
            "verbatim": "W2-P1 (low confidence): W2_IN_TEMPLATE_RECOVERED is FALSE (primary WEAK-8 rises but stays below 0.94).",
            "confidence": "low",
            "match": p1_bool,
            "parenthetical_rises_above_w_and_below_0p94": p1_paren,
            "status": "HIT" if p1_bool else "MISS",
        },
        "W2-P2": {
            "verbatim": "W2-P2: W2_TRANSFER_HELD.",
            "confidence": "standard",
            "match": tr_held,
            "status": "HIT" if tr_held else "MISS",
        },
        "W2-P3": {
            "verbatim": "W2-P3 (low confidence): W2_CHAT_OK.",
            "confidence": "low",
            "match": chat_ok,
            "status": "HIT" if chat_ok else "MISS",
        },
    }
    hits = sum(int(v["match"]) for v in checks.values())
    referee = {
        "status": "BLIND_BEFORE_PREREG_AND_RUN",
        "authority": "AUTHOR'S NOTE 2026-12-08 21:00 PT Item W2",
        "hits": hits,
        "scored": 3,
        "score_str": f"{hits}/3",
        "overall_match": bool(hits == 3),
        "checks": checks,
    }
    return labels, referee


def _unit_test_schedule_and_labels() -> None:
    assert REV_E2B_IT == EXPECTED_REV_E2B_IT
    assert tuple(sorted({l for l, _ in UNION6})) == TOUCHED_LAYERS_TRAIN
    assert CI_ZERO_EPS == float(iw_mod.CI_ZERO_EPS) and N_BOOT == int(iw_mod.N_BOOT)
    assert abs(gp_mod.LR - FROZEN_LR) < 1e-12
    assert int(gp_mod.WARMUP) == FROZEN_WARMUP_STEPS
    assert abs(cosine_lr_at_step(1, 1000) - 1e-5) < 1e-12
    assert abs(cosine_lr_at_step(30, 1000) - 3e-4) < 1e-12
    assert abs(cosine_lr_at_step(1000, 1000) - 3e-5) < 1e-12
    lr_mid = cosine_lr_at_step(500, 1000)
    exp_lr_mid = 3e-4 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * 470.0 / 970.0)))
    assert abs(lr_mid - exp_lr_mid) < 1e-15 and abs(lr_mid - 1.715558999854505e-4) < 1e-12, lr_mid

    # Exact signature parity for fu_mod.train_one_kfac_delta_general (20 positional args)
    exp_params = [
        "arm_name", "group_name", "seed", "heads", "expected_n_params",
        "tr_ids", "tr_ans", "A_map_cpu", "G_map_cpu", "mu", "steps", "early_step",
        "lm", "W_lm", "softcap", "orig_snap", "delta_early_path", "delta_final_path",
        "rng_seed", "dev",
    ]
    got_params = list(inspect.signature(fu_mod.train_one_kfac_delta_general).parameters.keys())
    assert got_params == exp_params, (got_params, exp_params)

    # Exact rational threshold checks
    lb, rf = classify_item_w2_and_score_referee(
        w2_weak8_pri_hits=3609, w_weak8_pri_hits=2973, n_missed_cost_bars=0,
        w2_t12_pri_hits=556, w_t12_pri_hits=584,
        w2_chat50_kl_unrounded=1.25 * EXPECTED_U6B_CHAT50_KL_UNROUNDED,
    )
    assert lb["W2_IN_TEMPLATE_RECOVERED"] is False and lb["W2_TRANSFER_HELD"] is True and lb["W2_CHAT_OK"] is True
    assert rf["score_str"] == "3/3" and rf["checks"]["W2-P1"]["parenthetical_rises_above_w_and_below_0p94"] is True

    lb2, rf2 = classify_item_w2_and_score_referee(
        w2_weak8_pri_hits=3610, w_weak8_pri_hits=2973, n_missed_cost_bars=0,
        w2_t12_pri_hits=555, w_t12_pri_hits=584,
        w2_chat50_kl_unrounded=1.251 * EXPECTED_U6B_CHAT50_KL_UNROUNDED,
    )
    assert lb2["W2_IN_TEMPLATE_RECOVERED"] is True and lb2["W2_TRANSFER_HELD"] is False and lb2["W2_CHAT_OK"] is False
    assert rf2["score_str"] == "0/3"

    # Missed cost bar -> W2_IN_TEMPLATE_RECOVERED False even when weak8 >= 0.94
    lb3, rf3 = classify_item_w2_and_score_referee(
        w2_weak8_pri_hits=3700, w_weak8_pri_hits=2973, n_missed_cost_bars=1,
        w2_t12_pri_hits=584, w_t12_pri_hits=584,
        w2_chat50_kl_unrounded=3.5e-5,
    )
    assert lb3["W2_IN_TEMPLATE_RECOVERED"] is False
    assert rf3["checks"]["W2-P1"]["match"] is True and rf3["checks"]["W2-P1"]["parenthetical_rises_above_w_and_below_0p94"] is False

    # Tie/drop vs W (<= 2973) -> W2-P1 formal match=True, parenthetical rises=False
    lb4, rf4 = classify_item_w2_and_score_referee(
        w2_weak8_pri_hits=2973, w_weak8_pri_hits=2973, n_missed_cost_bars=0,
        w2_t12_pri_hits=584, w_t12_pri_hits=584,
        w2_chat50_kl_unrounded=3.5e-5,
    )
    assert lb4["W2_IN_TEMPLATE_RECOVERED"] is False
    assert rf4["checks"]["W2-P1"]["match"] is True and rf4["checks"]["W2-P1"]["parenthetical_rises_above_w_and_below_0p94"] is False


def _load_and_verify_w_artifacts(
    ans_arr: np.ndarray,
    slice_indices: dict[str, list[int]],
    v_items: list[dict[str, Any]],
) -> dict[str, Any]:
    iw_p = SCRIPT_DIR / "run_exploratory_gemma4_e2b_it_item_w_varied_surface_cuda.py"
    assert old_s2.sha256_file(iw_p) == EXPECTED_ITEM_W_SCRIPT_SHA
    w_rep_p = SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_gemma4_e2b_it_item_w_varied_surface_report.json"
    assert old_s2.sha256_file(w_rep_p) == EXPECTED_ITEM_W_REP_SHA
    w_rep = json.loads(w_rep_p.read_text(encoding="utf-8"))
    assert w_rep["training_recipe"]["w_mix_ids_sha256"] == EXPECTED_W_MIX_IDS_SHA
    c50_blk = w_rep["chat50_fp32_l15_tail_primary"]
    w_kl = float(c50_blk["step_500_mean_kl_unrounded"])
    assert abs(w_kl - EXPECTED_W_CHAT50_KL_UNROUNDED) <= 1e-15, (w_kl, EXPECTED_W_CHAT50_KL_UNROUNDED)
    assert len(c50_blk["step_500_kl_seeds"]) == 3 and all(isinstance(float(x), float) for x in c50_blk["step_500_kl_seeds"])

    # Pre-flight Item V slice sizes & ALL downstream w_rep nested JSON keys on CPU before training
    cix, _v_ref_keys, skeys = iw_mod._build_v_slice_idxs(v_items)
    assert "V:T1_T2_pooled" in cix and int(cix["V:T1_T2_pooled"].size) == 320
    assert "V:S3_scope_return" in skeys and int(cix["V:S3_scope_return"].size) == 160
    w_iv = w_rep["item_v_paired_results"]
    for fm in ("primary", "raw"):
        for sk in skeys:
            _ = float(w_iv[fm][sk]["top1_w_vs_untouched"]["edit_mean_unrounded"])

    wd = _w_dir()
    w_delta_paths: dict[int, Path] = {}
    w_preds_pri: dict[int, np.ndarray] = {}
    for s in SEEDS_3:
        dp = wd / f"delta_UNION6_VARIED_W_s{s}.pt"
        assert dp.is_file() and old_s2.sha256_file(dp) == EXPECTED_W_DELTA_SHAS[s]
        itm_mod.assert_q_row_only(dp, UNION6, EXPECTED_U6B_PARAMS)
        w_delta_paths[s] = dp
        np_p = wd / f"preds_UNION6_VARIED_W_s{s}_pri.npy"
        assert np_p.is_file() and old_s2.sha256_file(np_p) == EXPECTED_W_PREDS_PRI_SHAS[s]
        arr = np.load(np_p).astype(np.int64)
        assert arr.shape == ans_arr.shape
        w_preds_pri[s] = arr

    w8_ix = np.concatenate([np.asarray(slice_indices[c], dtype=np.int64) for c in v0935.WEAK_8_CELLS])
    obs_w_hits = sum(int((w_preds_pri[s][w8_ix] == ans_arr[w8_ix]).sum()) for s in SEEDS_3)
    assert obs_w_hits == EXPECTED_W_WEAK8_PRI_HITS, (obs_w_hits, EXPECTED_W_WEAK8_PRI_HITS)
    return {"w_rep": w_rep, "w_delta_paths": w_delta_paths, "w_preds_pri": w_preds_pri}


def _build_wt2_chunks(gtok: Any) -> tuple[list[list[int]], list[list[int]]]:
    dd = gp_mod.default_data_dir()
    wt2_lines = json.loads((dd / "wikitext2_raw_test.json").read_text(encoding="utf-8"))
    wt2_all = gtok.encode("\n\n".join(x for x in wt2_lines if str(x).strip()), add_special_tokens=False)
    wt2_raw = [
        wt2_all[i : i + gp_mod.WT2_SEQ_LEN]
        for i in range(0, min(len(wt2_all) - gp_mod.WT2_SEQ_LEN, gp_mod.WT2_MAX_CHUNKS * gp_mod.WT2_SEQ_LEN), gp_mod.WT2_SEQ_LEN)
    ]
    wt2_bos = [[int(g1_mod.BOS_ID)] + ch[:-1] for ch in wt2_raw]
    assert len(wt2_raw) > 0 and len(wt2_bos) == len(wt2_raw)
    return wt2_raw, wt2_bos


def _load_ext_kfac_maps(ext_kp: Path) -> tuple[dict[int, Any], dict[tuple[int, int], Any]]:
    import torch

    ext_ck = torch.load(ext_kp, map_location="cpu", weights_only=True)
    A_map_cpu = {int(li): ext_ck["A_all"][str(li)].clone() for li in TOUCHED_LAYERS_TRAIN}
    G_map_cpu = {(l, h): ext_ck["G_all"][f"{l}:{h}"].clone() for l, h in UNION6}
    for li, a in A_map_cpu.items():
        assert tuple(a.shape) == (1536, 1536) and torch.isfinite(a).all().item(), (li, a.shape)
    for (l, h), g in G_map_cpu.items():
        hd = iw_mod.EXPECTED_HEAD_DIMS[l]
        assert tuple(g.shape) == (hd, hd) and torch.isfinite(g).all().item(), ((l, h), g.shape)
    return A_map_cpu, G_map_cpu


def _summarize_synthetic_top1(
    t1_arr: np.ndarray,
    records: list[dict[str, Any]],
    slice_indices: dict[str, list[int]],
    ans_arr: np.ndarray,
    cmp_arr: np.ndarray,
    mid_arr: np.ndarray,
    d10_set: set[int],
) -> dict[str, Any]:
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


def _summarize_synthetic_free(
    replies: list[str],
    records: list[dict[str, Any]],
    slice_indices: dict[str, list[int]],
) -> tuple[dict[str, Any], str]:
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
            tg = (
                g1_mod.score_free_digit(replies[i], rr["ans_str"], rr["comp_str"], rr["mid_str"])
                if is_d
                else g1_mod.score_free_word(replies[i], rr["ans_str"], rr["comp_str"], rr["classes_str"])
            )
            if tg == "ans": ca += 1
            elif tg == "comp": cc += 1
            elif tg == "mid": cm += 1
            elif tg in ("no_number", "no_match"): cn_ += 1
        rec: dict[str, Any] = {
            "acc": round(ca / n, 5), "said_comp": round(cc / n, 5),
            "said_other": round((n - ca - cc) / n, 5), "no_parse_rate": round(cn_ / n, 5),
        }
        if records[idxs[0]]["mid_str"] is not None:
            rec["said_mid"] = round(cm / n, 5)
        out[sn] = rec
    for dt in ("s2a", "s3a", "lk2_fresh", "lk3_fresh"):
        ks = [k for k in slice_indices if k.startswith(f"{dt}:")]
        out[f"{dt}:all_1280"] = {k: round(float(np.mean([out[c][k] for c in ks])), 5) for k in ("acc", "said_comp", "said_other", "no_parse_rate")}
    return out, hr.hexdigest()


def mode_self_test() -> None:
    from transformers import AutoTokenizer

    _unit_test_schedule_and_labels()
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
    _load_and_verify_w_artifacts(ans_arr, slice_indices, v_items)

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

    # Exercise WT2 chunks, K-FAC A_all/G_all loader, chat50/KL pools, and BOTH _summarize_synthetic_* helpers on CPU!
    wt2_raw, wt2_bos = _build_wt2_chunks(gtok)
    A_chk, G_chk = _load_ext_kfac_maps(up["ext_kp"])
    assert len(A_chk) == 4 and len(G_chk) == 6
    sc_st_chk = _summarize_synthetic_top1(up["t1_p0"], records, slice_indices, ans_arr, cmp_arr, mid_arr, d10_set)
    assert abs(v0935.compute_aggregates(sc_st_chk)["WEAK_8"] - 0.282031) < 1e-4
    sc_fr_chk, _ = _summarize_synthetic_free(["0"] * len(records), records, slice_indices)
    assert "s3a:table_rows_not_recent" in sc_fr_chk and "c2:alias_chain:B" in sc_fr_chk

    print(
        f"SELF_TEST_OK: Item W2 v3 (21:00 PT, 1,000 steps) | exact w_ids_sha={EXPECTED_W_MIX_IDS_SHA[:12]} | "
        f"LR(1)={cosine_lr_at_step(1):.1e} LR(30)={cosine_lr_at_step(30):.1e} "
        f"LR(500)={cosine_lr_at_step(500):.4e} LR(1000)={cosine_lr_at_step(1000):.1e} | "
        f"WT2={len(wt2_raw)} chunks, K-FAC A_all/G_all, _sum_st/_sum_free, W+U6B+M2 deltas & .npy, 93e324f1 PSD OK."
    )


def _compute_cosines(delta_a: dict[int, Path], delta_b: dict[int, Path]) -> dict[str, Any]:
    import torch

    per_seed: dict[str, Any] = {}
    c_all: list[float] = []
    h_map: dict[str, list[float]] = {f"L{l}H{h}": [] for l, h in UNION6}
    for s in SEEDS_3:
        da, _, _ = d0_mod.load_delta_dq(delta_a[s])
        db, _, _ = d0_mod.load_delta_dq(delta_b[s])
        va_l, vb_l, ph = [], [], {}
        for l, h in UNION6:
            a = da[(l, h)].detach().to(torch.float64).reshape(-1)
            b = db[(l, h)].detach().to(torch.float64).reshape(-1)
            na, nb = float(a.norm().item()), float(b.norm().item())
            assert na > 0.0 and nb > 0.0, (s, l, h, na, nb)
            cc = float(torch.dot(a, b).item() / (na * nb))
            ph[f"L{l}H{h}"] = round(cc, 6)
            h_map[f"L{l}H{h}"].append(cc)
            va_l.append(a); vb_l.append(b)
        va, vb = torch.cat(va_l), torch.cat(vb_l)
        nva, nvb = float(va.norm().item()), float(vb.norm().item())
        assert nva > 0.0 and nvb > 0.0, (s, nva, nvb)
        cm = float(torch.dot(va, vb).item() / (nva * nvb))
        c_all.append(cm)
        per_seed[f"s{s}"] = {"combined": round(cm, 6), "per_head": ph}
    return {
        "mean_combined": round(float(np.mean(c_all)), 6),
        "mean_per_head": {k: round(float(np.mean(v)), 6) for k, v in h_map.items()},
        "per_seed": per_seed,
    }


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

    _unit_test_schedule_and_labels()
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
    w_up = _load_and_verify_w_artifacts(ans_arr, slice_indices, v_items)
    v_rep = up["v_rep"]
    w_rep = w_up["w_rep"]
    chat_rec = up["chat_rec"]
    t1_p0 = up["t1_p0"]
    u6b_delta_paths = up["u6b_delta_paths"]
    m2_delta_paths = up["m2_delta_paths"]
    u6b_preds_pri = up["u6b_preds_pri"]
    w_delta_paths = w_up["w_delta_paths"]
    w_preds_pri = w_up["w_preds_pri"]
    ext_kp = up["ext_kp"]
    kfac_psd = up["kfac_psd"]
    unt_pri = chat_rec["forms"]["primary"]
    u_wt2_bos = float(chat_rec["wt2_bos_nll"])
    u_wt2_raw = float(chat_rec["wt2_raw_nll"])
    del up, w_up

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

    wt2_raw, wt2_bos = _build_wt2_chunks(gtok)
    A_map_cpu, G_map_cpu = _load_ext_kfac_maps(ext_kp)

    def _sum_st(t1: np.ndarray) -> dict[str, Any]:
        return _summarize_synthetic_top1(t1, records, slice_indices, ans_arr, cmp_arr, mid_arr, d10_set)

    def _sum_free(replies: list[str]) -> tuple[dict[str, Any], str]:
        return _summarize_synthetic_free(replies, records, slice_indices)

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
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, TOUCHED_LAYERS_TRAIN)

    dev_ref_raw = old_s2.build_local_dev_ref_cache(lm, W_lm, softcap, kl_dv_raw, PAD_ID, dev, batch_size=4)
    dev_ref_tpl = old_s2.build_local_dev_ref_cache(lm, W_lm, softcap, kl_dv_tpl, PAD_ID, dev, batch_size=4)
    cc_0, ref_chat_cache = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, None)
    assert cc_0["replies_sha256"] == chat_rec["chat_cost_50"]["replies_sha256"]

    def _full_synth_eval(arm_tag: str, seed: int, step_n: int, dp: Path, dsha: str, tm: dict[str, Any]) -> tuple[dict[str, Any], np.ndarray]:
        ai = old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dp)
        iv = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(UNION6))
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

        np_p = out_dir / f"preds_{arm_tag}_pri.npy"
        np.save(out_dir / f"preds_{arm_tag}_pri.tmp.npy", t1_p.astype(np.uint32))
        os.replace(out_dir / f"preds_{arm_tag}_pri.tmp.npy", np_p)
        rec = {
            "schema_version": EVAL_SCHEMA_VERSION, "arm": arm_tag, "group": GROUP_NAME,
            "seed": seed, "step": step_n, "total_schedule_steps": W2_TOTAL_STEPS,
            "heads": [f"L{l}H{h}" for l, h in UNION6], "delta_l2": tm["delta_l2"], "delta_sha256": dsha,
            "train_meta": tm, "apply_info": ai, "invariance": iv,
            "wt2_bos_nll": round(w_bos, 6), "d_wt2_bos_nll": round(w_bos - u_wt2_bos, 6),
            "wt2_raw_nll": round(w_raw, 6), "d_wt2_raw_nll": round(w_raw - u_wt2_raw, 6),
            "dev_kl_raw_bos": round(dk_r, 6), "dev_kl_template": round(dk_t, 6),
            "chat_cost_50": cc_r_leg, "free_replies_sha256": fre_sha,
            "e2_tables": e2_r, "g1h_primary": g1h_r,
            "forms": {"primary": sc_p, "raw": sc_r, "free": sc_f, "q_near": sc_q},
        }
        iw_mod._assert_no_privacy_leak(json.dumps(rec, allow_nan=False), f"eval_{arm_tag}")
        old_s2.atomic_write_json(out_dir / f"eval_{arm_tag}.json", rec)
        ag = v0935.compute_aggregates(sc_p)
        print(
            f"  [EVAL{step_n:4d} {arm_tag}] W8={ag['WEAK_8']:.4f} rawW8={v0935.compute_aggregates(sc_r)['WEAK_8']:.4f} "
            f"tbl2={0.5*(sc_p[TABLE_2_CELLS[0]]['acc']+sc_p[TABLE_2_CELLS[1]]['acc']):.4f} "
            f"sV1={sc_p['scope_V1:py_nocmt']['acc']:.4f} acA={sc_p['c2:alias_chain:A']['acc']:.4f} "
            f"acB={sc_p['c2:alias_chain:B']['acc']:.4f} dWTb={w_bos - u_wt2_bos:+.6f} dWTr={w_raw - u_wt2_raw:+.6f}",
            flush=True,
        )
        return rec, t1_p.astype(np.int64)

    # ==== PHASE 1: Train UNION6_VARIED_W2 (1,000 steps) + full synthetic eval at step 500 AND step 1,000 ====
    recs_500: list[dict[str, Any]] = []
    recs_1000: list[dict[str, Any]] = []
    dp_500: dict[int, Path] = {}
    dp_1000: dict[int, Path] = {}
    sha_500: dict[str, str] = {}
    sha_1000: dict[str, str] = {}
    preds_500: dict[int, np.ndarray] = {}
    preds_1000: dict[int, np.ndarray] = {}

    for s in SEEDS_3:
        an = f"{GROUP_NAME}_s{s}"
        rng_seed = int(v0935.SEED_TRAIN_BASE_BROAD + s)
        p5 = out_dir / f"delta_{an}_step500.pt"
        p10 = out_dir / f"delta_{an}.pt"
        dp_500[s] = p5
        dp_1000[s] = p10

        print(f"\n=== [TRAIN {an}] VARIED_9600 1,000 steps rng={rng_seed} mu={FROZEN_MU} (K-FAC 93e324f1) ===", flush=True)
        tm5, tm10 = fu_mod.train_one_kfac_delta_general(
            an, GROUP_NAME, s, UNION6, EXPECTED_U6B_PARAMS, tr_ids, tr_ans,
            A_map_cpu, G_map_cpu, FROZEN_MU, W2_TOTAL_STEPS, W2_EARLY_STEP,
            lm, W_lm, sc_val, orig_snap, p5, p10, rng_seed, dev,
        )
        assert int(tm5["checkpoint_step"]) == 500 and int(tm5["total_schedule_steps"]) == 1000
        assert int(tm10["checkpoint_step"]) == 1000 and int(tm10["total_schedule_steps"]) == 1000
        itm_mod.assert_q_row_only(p5, UNION6, EXPECTED_U6B_PARAMS)
        itm_mod.assert_q_row_only(p10, UNION6, EXPECTED_U6B_PARAMS)
        assert torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cudnn.allow_tf32 is False
        sha_500[f"s{s}"] = old_s2.sha256_file(p5)
        sha_1000[f"s{s}"] = old_s2.sha256_file(p10)
        assert sha_500[f"s{s}"] != sha_1000[f"s{s}"], f"step500 and step1000 deltas identical for s{s}!"

        r5, pr5 = _full_synth_eval(f"{an}_step500", s, 500, p5, sha_500[f"s{s}"], tm5)
        r10, pr10 = _full_synth_eval(an, s, 1000, p10, sha_1000[f"s{s}"], tm10)
        recs_500.append(r5); preds_500[s] = pr5
        recs_1000.append(r10); preds_1000[s] = pr10

    del dev_ref_raw, dev_ref_tpl, A_map_cpu, G_map_cpu, tr_ids, tr_ans, wt2_bos, wt2_raw, pri_ids, raw_ids, free_ids, qn_ids

    # ==== PHASE 2: Item V eval (primary & raw) on UNTOUCHED, U6B, W, W2@500, W2@1000 ====
    print("\n[PHASE 2] Evaluating all Item V cells (primary & raw) across UNTOUCHED, U6B, W, W2@500, W2@1000...", flush=True)
    def _eval_v(tag: str) -> dict[str, dict[str, np.ndarray]]:
        rp = abv_mod.eval_fp32_next_token_full(lm, W_lm, sc_val, v_pri, PAD_ID, d10_tids, batch_size=32)
        rr = abv_mod.eval_fp32_next_token_full(lm, W_lm, sc_val, v_raw, PAD_ID, d10_tids, batch_size=32)
        print(
            f"  [ITEM V {tag:28s}] pri_top1={(rp['top1']==v_ans).mean():.4f} (d10={(rp['d10_top1']==v_ans).mean():.4f}) | "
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
        "UNION6_BROAD": {}, "UNION6_VARIED_W": {}, "W2_STEP500": {}, "W2_STEP1000": {},
    }
    for nm, pmap in (
        ("UNION6_BROAD", u6b_delta_paths),
        ("UNION6_VARIED_W", w_delta_paths),
        ("W2_STEP500", dp_500),
        ("W2_STEP1000", dp_1000),
    ):
        for s in SEEDS_3:
            old_s2.apply_gemma_delta_any_hd(lm, orig_snap, pmap[s])
            assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(UNION6))["untargeted_q_o_and_donor_k_exact_match"] is True
            arms_v[nm][s] = _eval_v(f"{nm}_s{s}")
            old_s2.restore_q_weights_any_hd(lm, orig_snap)

    assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, [])["untargeted_q_o_and_donor_k_exact_match"] is True
    z_post = abv_mod.eval_fp32_next_token_full(lm, W_lm, sc_val, b0_ids, PAD_ID, d10_tids, batch_size=32)
    z_post_diff = float(np.max(np.abs(z_post["d10_probs"] - z_pre["d10_probs"])))
    assert np.array_equal(z_post["top1"], z_pre["top1"]) and z_post_diff == 0.0
    del z_pre, z_post, v_pri, v_raw

    # Exact parity checks vs d38dfb45 (UNTOUCHED, U6B) and vs 6b63e9d1 (W)
    v_ref_iv = v_rep["item_v_oot_weak8"]
    for fm in ("primary", "raw"):
        for sk in v_ref_keys:
            ix = cix[sk]
            assert abs(float((unt_v[fm]["top1"][ix] == v_ans[ix]).mean()) - float(v_ref_iv["untouched"][fm][sk]["acc_top1"])) <= 1e-6
            obs_u6 = float(np.mean([float((arms_v["UNION6_BROAD"][s][fm]["top1"][ix] == v_ans[ix]).mean()) for s in SEEDS_3]))
            assert abs(obs_u6 - float(v_ref_iv["edited_arms"]["UNION6_BROAD"][fm][sk]["top1_boot_pooled"]["edit_mean_unrounded"])) <= 1e-6
        for sk in skeys:
            ix = cix[sk]
            obs_w = float(np.mean([float((arms_v["UNION6_VARIED_W"][s][fm]["top1"][ix] == v_ans[ix]).mean()) for s in SEEDS_3]))
            ref_w = float(w_rep["item_v_paired_results"][fm][sk]["top1_w_vs_untouched"]["edit_mean_unrounded"])
            assert abs(obs_w - ref_w) <= 1e-6, (fm, sk, obs_w, ref_w)

    # ==== PHASE 3 (VERY LAST GPU PHASE — c50_mod moves model to CPU!): IEEE fp32 chat50 KL ====
    print("\n[PHASE 3] Evaluating IEEE fp32 L15-tail chat50 KL + id48 (step 500 & step 1,000, all 3 seeds)...", flush=True)
    fp32_ctx = c50_mod.build_chat50_fp32_context(
        model, lm, W_lm, sc_val, gtok, chat50_ids, ref_chat_cache,
        TOUCHED_LAYERS_TRAIN, START_LAYER, dev, batch_size=10,
    )
    fp32_meta = dict(fp32_ctx["meta"])
    zc = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, {}, dev, scale=0.0)
    assert zc["mean_kl_first32_full_vocab"] == 0.0 and zc["frac_identical_tok_seq_48"] == 1.0
    du101, _, _ = d0_mod.load_delta_dq(u6b_delta_paths[101])
    u6_c50_diff = abs(float(c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, du101, dev, scale=1.0)["mean_kl_first32_full_vocab"]) - EXPECTED_U6B_CHAT50_S101_KL)
    assert u6_c50_diff <= 1e-11, u6_c50_diff
    del du101

    dw101, _, _ = d0_mod.load_delta_dq(w_delta_paths[101])
    w_s101_exp = float(w_rep["chat50_fp32_l15_tail_primary"]["step_500_kl_seeds"][0])
    w_c50_diff = abs(float(c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, dw101, dev, scale=1.0)["mean_kl_first32_full_vocab"]) - w_s101_exp)
    assert w_c50_diff <= 1e-11, w_c50_diff
    del dw101

    fp32_500: dict[str, Any] = {}
    fp32_1000: dict[str, Any] = {}
    for s in SEEDS_3:
        d5, _, _ = d0_mod.load_delta_dq(dp_500[s])
        fp32_500[f"s{s}"] = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, d5, dev, scale=1.0)
        del d5
        d10, _, _ = d0_mod.load_delta_dq(dp_1000[s])
        fp32_1000[f"s{s}"] = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, d10, dev, scale=1.0)
        del d10
    c50_mod.release_chat50_fp32_context(fp32_ctx)
    del fp32_ctx, ref_chat_cache, chat50_ids

    del orig_snap, W_lm, lm_head, _norm, _layers, lm, model, softcap
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    resid_mb = round(torch.cuda.memory_allocated(dev) / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB"

    for s in SEEDS_3:
        assert old_s2.sha256_file(u6b_delta_paths[s]) == iw_mod.EXPECTED_U6B_DELTA_SHAS[s]
        assert old_s2.sha256_file(m2_delta_paths[s]) == iw_mod.EXPECTED_M2_DELTA_SHAS[s]
        assert old_s2.sha256_file(w_delta_paths[s]) == EXPECTED_W_DELTA_SHAS[s]

    # ==== PHASE 4: Summaries, paired bootstraps (vs W, U6B, UNTOUCHED), labels & referee ====
    unt_aggs = {fm: v0935.compute_aggregates(chat_rec["forms"][fm]) for fm in ("primary", "q_near", "raw", "free")}
    w8_ix = np.concatenate([np.asarray(slice_indices[c], dtype=np.int64) for c in v0935.WEAK_8_CELLS])
    assert w8_ix.size == 1280
    synth_slices = (
        ("WEAK_8_pooled_1280", w8_ix),
        ("table_rows_2_pooled_320", np.concatenate([np.asarray(slice_indices[c], dtype=np.int64) for c in TABLE_2_CELLS])),
        ("scope_V1:py_nocmt", np.asarray(slice_indices["scope_V1:py_nocmt"], dtype=np.int64)),
        ("c2:alias_chain:A", np.asarray(slice_indices["c2:alias_chain:A"], dtype=np.int64)),
        ("c2:alias_chain:B", np.asarray(slice_indices["c2:alias_chain:B"], dtype=np.int64)),
        ("c2:func_arg_binding:A", np.asarray(slice_indices["c2:func_arg_binding:A"], dtype=np.int64)),
        ("c2:func_arg_binding:B", np.asarray(slice_indices["c2:func_arg_binding:B"], dtype=np.int64)),
    )

    rsy_p, rsy_c = [np.random.default_rng(c) for c in np.random.SeedSequence(SEED_W2_BOOT_SYNTH).spawn(2)]
    rv_p = np.random.default_rng(SEED_W2_BOOT_V_POOL)
    rv_c = np.random.default_rng(SEED_W2_BOOT_V_CLUST)

    def _summarize_ckpt(step_n: int, recs: list[dict[str, Any]], pr_map: dict[int, np.ndarray], arm_v_key: str, fp32_map: dict[str, Any], dp_map: dict[int, Path]) -> dict[str, Any]:
        gs = fu_mod.summarize_group_any_n(f"{GROUP_NAME}_step{step_n}", UNION6, recs, unt_aggs, u_wt2_bos, u_wt2_raw)
        gs["mix"] = "VARIED_9600_ITEM_W"
        gs["checkpoint_step"] = step_n
        gs["total_schedule_steps"] = W2_TOTAL_STEPS
        gs["lr_at_checkpoint"] = round(cosine_lr_at_step(step_n, W2_TOTAL_STEPS), 8)
        gs["fu_mod_meta_note"] = "fu_mod stamps frozen_config_name='kfac_pen_mu2000_s500' inside .pt meta_json; actual schedule is total_schedule_steps=1000."
        gs["chat_cost_50_legacy_bf16_note"] = "Legacy bf16 chat_cost_50_mean is RETIRED below 1e-3 (89851fa); use chat50_fp32."
        cb = v0935.evaluate_cost_bars(
            unt_pri, [r["forms"]["primary"] for r in recs], [float(r["d_wt2_bos_nll"]) for r in recs], u_wt2_bos,
        )
        cb["entity_in_box_B_caveat_1624pt"] = "c2:entity_in_box:B (untouched 0.03125) cannot detect damage."
        w8_hits = sum(int((pr_map[s][w8_ix] == ans_arr[w8_ix]).sum()) for s in SEEDS_3)

        sy_vs_unt, sy_vs_u6b, sy_vs_w = {}, {}, {}
        for lbl, ix in synth_slices:
            u_ok = {s: (t1_p0[ix] == ans_arr[ix]).astype(np.int64) for s in SEEDS_3}
            u6_ok = {s: (u6b_preds_pri[s][ix] == ans_arr[ix]).astype(np.int64) for s in SEEDS_3}
            w_ok = {s: (w_preds_pri[s][ix] == ans_arr[ix]).astype(np.int64) for s in SEEDS_3}
            e_ok = {s: (pr_map[s][ix] == ans_arr[ix]).astype(np.int64) for s in SEEDS_3}
            sy_vs_unt[lbl] = iw_mod.paired_binary_boot_both(u_ok, e_ok, rsy_p, rsy_c)
            sy_vs_u6b[lbl] = iw_mod.paired_binary_boot_both(u6_ok, e_ok, rsy_p, rsy_c)
            sy_vs_w[lbl] = iw_mod.paired_binary_boot_both(w_ok, e_ok, rsy_p, rsy_c)

        ac7: dict[str, Any] = {}
        for fm in ("A", "B"):
            cn = f"c2:alias_chain:{fm}"
            ix = np.asarray(slice_indices[cn], dtype=np.int64)
            pm = [s4_mod.parse_alias_chain(raw_prompts[i], fm, str(records[i]["ans_str"]), str(records[i]["comp_str"])) for i in ix]
            ac7[cn] = {
                "note_1624pt": "alias_chain:A carries a hint comment." if fm == "A" else "alias_chain:B is the cleanest held-out cell (no hint line, 0.000 8-gram overlap).",
                "pooled": s4_mod.classify_alias_chain_7class(np.concatenate([pr_map[s][ix] for s in SEEDS_3]), pm * 3, tid_to_digit),
            }

        iv_p: dict[str, dict[str, Any]] = {"primary": {}, "raw": {}}
        for fm in ("primary", "raw"):
            for sk in skeys:
                ix = cix[sk]; a_s = v_ans[ix]; c_s = v_cmp[ix]
                u_t1 = {s: (unt_v[fm]["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
                u6_t1 = {s: (arms_v["UNION6_BROAD"][s][fm]["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
                w_t1 = {s: (arms_v["UNION6_VARIED_W"][s][fm]["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
                e_t1 = {s: (arms_v[arm_v_key][s][fm]["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
                e_d10 = {s: (arms_v[arm_v_key][s][fm]["d10_top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
                w_d10 = {s: (arms_v["UNION6_VARIED_W"][s][fm]["d10_top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
                nd_s = [float(np.mean([int(x) not in d10_set for x in arms_v[arm_v_key][s][fm]["top1"][ix]])) for s in SEEDS_3]
                ms_s = [float(arms_v[arm_v_key][s][fm]["d10_mass"][ix].mean()) for s in SEEDS_3]
                cp_s = [float((arms_v[arm_v_key][s][fm]["top1"][ix] == c_s).mean()) for s in SEEDS_3]
                eh = sum(int(e_t1[s].sum()) for s in SEEDS_3)
                iv_p[fm][sk] = {
                    "n": int(ix.size),
                    "hits_of_3n": eh,
                    "w2_non_digit_rate_mean": round(float(np.mean(nd_s)), 6),
                    "w2_d10_mass_mean": round(float(np.mean(ms_s)), 6),
                    "w2_said_comp_top1_mean": round(float(np.mean(cp_s)), 6),
                    "top1_vs_untouched": iw_mod.paired_binary_boot_both(u_t1, e_t1, rv_p, rv_c),
                    "top1_vs_item_w": iw_mod.paired_binary_boot_both(w_t1, e_t1, rv_p, rv_c),
                    "top1_vs_union6_broad": iw_mod.paired_binary_boot_both(u6_t1, e_t1, rv_p, rv_c),
                    "d10_companion_vs_item_w": iw_mod.paired_binary_boot_both(w_d10, e_d10, rv_p, rv_c),
                }

        kls = [float(fp32_map[f"s{s}"]["mean_kl_first32_full_vocab"]) for s in SEEDS_3]
        kls_r = [float(fp32_map[f"s{s}"]["mean_kl_first32_fp32ref_full_vocab"]) for s in SEEDS_3]
        id48s = [float(fp32_map[f"s{s}"]["frac_identical_tok_seq_48"]) for s in SEEDS_3]
        c50_m = float(np.mean(kls))
        return {
            "step": step_n,
            "group_summary": gs,
            "weak8_primary_hits_of_3840": w8_hits,
            "weak8_primary_unrounded": w8_hits / 3840.0,
            "cost_bars": cb,
            "alias_chain_7class_primary": ac7,
            "paired_synth_vs_untouched": sy_vs_unt,
            "paired_synth_vs_item_w": sy_vs_w,
            "paired_synth_vs_union6_broad": sy_vs_u6b,
            "item_v_paired": iv_p,
            "cosines_vs_item_w_f64": _compute_cosines(dp_map, w_delta_paths),
            "cosines_vs_union6_broad_f64": _compute_cosines(dp_map, u6b_delta_paths),
            "chat50_fp32": {
                "mean_kl_first32_full_vocab": float(f"{c50_m:.8e}"),
                "mean_kl_unrounded": c50_m,
                "ratio_vs_union6_broad": round(c50_m / EXPECTED_U6B_CHAT50_KL_UNROUNDED, 6),
                "ratio_vs_union6_broad_unrounded": c50_m / EXPECTED_U6B_CHAT50_KL_UNROUNDED,
                "ratio_vs_item_w": round(c50_m / EXPECTED_W_CHAT50_KL_UNROUNDED, 6),
                "kl_seeds": kls,
                "mean_kl_fp32ref_full_vocab": float(f"{float(np.mean(kls_r)):.8e}"),
                "mean_id48_teacher_forced": round(float(np.mean(id48s)), 5),
                "id48_seeds": id48s,
                "per_seed_full": fp32_map,
            },
        }

    sum_500 = _summarize_ckpt(500, recs_500, preds_500, "W2_STEP500", fp32_500, dp_500)
    sum_1000 = _summarize_ckpt(1000, recs_1000, preds_1000, "W2_STEP1000", fp32_1000, dp_1000)

    ix_t12 = cix["V:T1_T2_pooled"]
    w_t12_hits = sum(int((arms_v["UNION6_VARIED_W"][s]["primary"]["top1"][ix_t12] == v_ans[ix_t12]).sum()) for s in SEEDS_3)
    assert w_t12_hits == EXPECTED_W_T12_PRI_HITS, (w_t12_hits, EXPECTED_W_T12_PRI_HITS)
    w2_t12_hits_1000 = int(sum_1000["item_v_paired"]["primary"]["V:T1_T2_pooled"]["hits_of_3n"])

    labels, referee = classify_item_w2_and_score_referee(
        w2_weak8_pri_hits=int(sum_1000["weak8_primary_hits_of_3840"]),
        w_weak8_pri_hits=EXPECTED_W_WEAK8_PRI_HITS,
        n_missed_cost_bars=int(sum_1000["cost_bars"]["n_missed_cost_bars"]),
        w2_t12_pri_hits=w2_t12_hits_1000,
        w_t12_pri_hits=w_t12_hits,
        w2_chat50_kl_unrounded=float(sum_1000["chat50_fp32"]["mean_kl_unrounded"]),
    )

    report = {
        "status": "OK",
        "experiment": "item_w2_varied_surface_1000steps",
        "group_name": GROUP_NAME,
        "authority_ref": "AUTHOR'S NOTE 2026-12-08 21:00 PT Item W2",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "open_book_disclaimer": (
            "Exploratory open-book chat-model diagnostic only (0 paper/ diffs, zero raw text stored). "
            "WEAK-8 measures single-pass accuracy on new items of trained task templates; always cite alias_chain:B beside it. "
            "fab and eib are trained in BROAD_9600; entity_in_box:B (untouched 0.03125) cannot detect damage. "
            "W's inner-answer share is 25% of all scope items (50% of the 1,000 replacements)."
        ),
        "zero_text_stored": True,
        "q_row_only_deltas_asserted": True,
        "allow_tf32": False,
        "ci_zero_eps_standing_rule": CI_ZERO_EPS,
        "one_factor_ablation_note": (
            "Identical to Item W (mix 3ce2ef4c, heads, K-FAC 93e324f1, mu=2000 summed, LR=3e-4, warmup=30, cosine to 0.1x, "
            "seeds s101..s103, NO thinking pool) except steps=1,000 (cosine over full 1,000 steps; "
            f"LR at step 500 is {cosine_lr_at_step(W2_EARLY_STEP, W2_TOTAL_STEPS):.4e} vs 3.0000e-05 at W's final step 500)."
        ),
        "heads": [f"L{l}H{h}" for l, h in UNION6],
        "n_params": EXPECTED_U6B_PARAMS,
        "training_recipe": {
            "mix": "VARIED_9600_ITEM_W",
            "mix_n": 9600,
            "w_mix_ids_sha256": EXPECTED_W_MIX_IDS_SHA,
            "w_raw_prompts_sha256": EXPECTED_W_RAW_PROMPTS_SHA,
            "mode": "non_thinking_empty_think_block",
            "mu_summed": FROZEN_MU,
            "steps": W2_TOTAL_STEPS,
            "early_step": W2_EARLY_STEP,
            "lr": FROZEN_LR,
            "warmup_steps": FROZEN_WARMUP_STEPS,
            "cosine_min_mult": FROZEN_COSINE_MIN_MULT,
            "lr_at_step_500": round(cosine_lr_at_step(500, 1000), 8),
            "lr_at_step_1000": round(cosine_lr_at_step(1000, 1000), 8),
            "seeds": list(SEEDS_3),
            "rng_seeds": [int(v0935.SEED_TRAIN_BASE_BROAD + s) for s in SEEDS_3],
        },
        "seeds": {
            "w_mix_gen_reused": SEED_W_GEN_REUSED,
            "w2_boot_synth_seedseq_spawn2": SEED_W2_BOOT_SYNTH,
            "w2_boot_v_pooled": SEED_W2_BOOT_V_POOL,
            "w2_boot_v_clustered": SEED_W2_BOOT_V_CLUST,
            "n_boot": N_BOOT,
        },
        "upstream_hashes": {
            "item_w_script": EXPECTED_ITEM_W_SCRIPT_SHA,
            "item_w_report": EXPECTED_ITEM_W_REP_SHA,
            "ext_kfac_reused": iw_mod.EXPECTED_EXT_KFAC_SHA,
            "broad_9600_base_ids": iw_mod.EXPECTED_BROAD_MIX_SHA,
            "w_mix_ids_sha256": EXPECTED_W_MIX_IDS_SHA,
            "union6_broad_report": iw_mod.EXPECTED_U6B_REP_SHA,
            "audit_b_item_v_report": iw_mod.EXPECTED_ITEM_V_REP_SHA,
            "w_saved_deltas": {f"s{s}": EXPECTED_W_DELTA_SHAS[s] for s in SEEDS_3},
            "w_preds_pri_npy": {f"s{s}": EXPECTED_W_PREDS_PRI_SHAS[s] for s in SEEDS_3},
            "u6b_saved_deltas": {f"s{s}": iw_mod.EXPECTED_U6B_DELTA_SHAS[s] for s in SEEDS_3},
            "m2_saved_deltas": {f"s{s}": iw_mod.EXPECTED_M2_DELTA_SHAS[s] for s in SEEDS_3},
        },
        "kfac_psd_audit_reused_93e324f1": kfac_psd,
        "saved_deltas_sha256": {"step500": sha_500, "step1000": sha_1000},
        "parity_and_controls": {
            "item_v_exact_parity_vs_d38dfb45_and_6b63e9d1": True,
            "item_v_zero_control_post_diff": z_post_diff,
            "chat50_zero_control_kl": 0.0,
            "chat50_zero_control_id48": 1.0,
            "chat50_u6b_s101_abs_diff": float(f"{u6_c50_diff:.3e}"),
            "chat50_w_s101_abs_diff": float(f"{w_c50_diff:.3e}"),
            "chat50_reference_meta": fp32_meta,
            "all_9_saved_ref_deltas_untouched_post_run": True,
        },
        "wt2_baselines": {"with_bos": u_wt2_bos, "without_bos": u_wt2_raw},
        "labels_2100pt_step1000": labels,
        "referee_scorecard_2100pt": referee,
        "step_500_eval": sum_500,
        "step_1000_eval": sum_1000,
        "env": {"python": platform.python_version()},
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": round(time.time() - t0, 2),
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }
    rep_str = json.dumps(report, allow_nan=False)
    iw_mod._assert_no_privacy_leak(rep_str, "item_w2_report")
    old_s2.atomic_write_json(rep_path, report)
    rsha = old_s2.sha256_file(rep_path)
    p10_v = sum_1000["item_v_paired"]["primary"]
    r10_v = sum_1000["item_v_paired"]["raw"]
    print(
        f"\n[DONE ITEM W2] {rep_path.name} ({rep_path.stat().st_size} B, SHA={rsha}) in {report['elapsed_sec']:.1f}s | "
        f"s500 W8={sum_500['weak8_primary_unrounded']:.4f} T12={sum_500['item_v_paired']['primary']['V:T1_T2_pooled']['hits_of_3n']/960:.4f} "
        f"c50={sum_500['chat50_fp32']['mean_kl_unrounded']:.4e} | "
        f"s1000 W8={sum_1000['weak8_primary_unrounded']:.4f} miss={sum_1000['cost_bars']['n_missed_cost_bars']} "
        f"T12={w2_t12_hits_1000/960:.4f} (W={w_t12_hits/960:.4f}) "
        f"S3 pri={p10_v['V:S3_scope_return']['hits_of_3n']/(3*p10_v['V:S3_scope_return']['n']):.4f} "
        f"raw={r10_v['V:S3_scope_return']['hits_of_3n']/(3*r10_v['V:S3_scope_return']['n']):.4f} "
        f"c50={sum_1000['chat50_fp32']['mean_kl_unrounded']:.4e} ({sum_1000['chat50_fp32']['ratio_vs_union6_broad']:.3f}x U6B) | "
        f"ref={referee['score_str']} | post_vram={resid_mb:.2f} MB",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Item W2: Item W at 1,000 steps (3 seeds).")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--report-path", default=None)
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
