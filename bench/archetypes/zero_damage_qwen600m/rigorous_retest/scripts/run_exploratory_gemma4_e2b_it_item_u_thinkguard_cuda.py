#!/usr/bin/env python3
"""AUTHOR'S NOTE 2026-12-08 15:42 PT (+ 17:11 PT controlling add-ons & wording locks) — Item U:
Thinking-Guarded K-FAC Retrain of UNION6_BROAD.

Exploratory open-book capability + thinking-guard diagnostic on
google/gemma-4-E2B-it@4adf15748de9e1a0097b6274cee9c15836c41c37 (TF32 disabled, fp32 readout,
zero paper/ diffs, zero raw prompt/reply/thought/code text stored).

Task training stays NON-THINKING (identical UNION6_BROAD recipe on BROAD_9600, mu=2000 summed,
500 steps, LR=3e-4, warmup=30, cosine to 0.1x, seeds s101..s103, Q rows only: 3,932,160 params).

K-FAC mixture (6 UNION6 heads on layers 15, 24, 27, 29; unbiased true Fisher, M=2):
  - X_struct (all 14 cells, 1,120 pos): EXACT W_XS = 1120/3168 (0.35353535...)
  - Thinking traces (N=256 GSM8K TRAIN prompts, untouched E2B-it, enable_thinking=True, greedy,
    max_new_tokens=2048; ALL thought tokens + closing <channel|> [101]): W_THINK = 0.15
  - Fluency (wt2_fisher 1,024 + chat_fisher 1,024 = 2,048 pos): W_FLU = 1 - W_XS - W_THINK (0.49646465...)
  Each component's A and G are normalized to per-position / per-draw means FIRST, then convex-combined
  in float64 by (W_XS, W_THINK, W_FLU) and symmetrized (NOT weighted by raw token counts).
  Fluency + X_struct are accumulated in the exact SEED_SH_KFAC_MC=20262641 RNG stream (eager attn)
  and cross-checked for exact parity vs frozen shead_kfac_ext_L15_18_20_21_24_27_29.pt (93e324f1...).

Disjointness (asserted in both self_test and run):
  - GSM8K TRAIN split (openai/gsm8k@740312ad..., SHA ea82612e..., 7,473 rows) ONLY for thinking pool.
  - 0 exact & 0 whitespace/case-normalized overlap vs ALL 1,319 GSM8K test questions (ee7b8da9...),
    all 164 HumanEval prompts, all 10,880 synthetic eval prompts, 1,120 X_struct, & 9,600 BROAD_9600.

Evaluations:
  1. Full UNION6_BROAD synthetic eval (4-form step-500 + step-100, WEAK-8 cells, table_rows_2,
     scope_V1:py_nocmt, alias_chain A/B [A carries hint comment; B is cleanest held-out],
     func_arg_binding:B [trained in BROAD_9600], entity_in_box:B [untouched 0.031 cannot detect damage],
     cost bars, E2 tables, G1h, paired dWT2 WITH BOS [5.206671] & WITHOUT BOS [9.733856],
     shared-6 head cosines vs UNION6_BROAD, IEEE fp32 L15-tail chat50 KL + id48 [89851fa]).
  2. Item T HumanEval protocol ONLY (164 items, enable_thinking=True, greedy, max_new_tokens=2048,
     isolated bwrap --unshare-net 5s sandbox):
       (a) pass@1 accuracy,
       (b) clean finishes / truncation / thought length,
       (d) teacher-forced IEEE fp32 thought-token & answer-token KL on Item T untouched traces.
     Regenerates UNTOUCHED & UNION6_BROAD s101..s103 in-RAM asserting exact content_ids_sha256 &
     Part (d) KL parity against Item T report (bc6ddb6f...) for exact item x seed paired bootstraps.
  3. AUTHOR'S NOTE 2026-12-08 17:11 PT report-only add-ons (NO labels):
     - Per-cell absent-digit breakdown (gold/mid/comp/other_row_digit_in_prompt/digit_not_in_prompt)
       for table_rows and kv_log from frozen preds_chat_alone_pri.npy (commits the 289/320 = 90.3% check).
     - Untouched q_near last-table-row-digit copy count on the two table_rows cells (live forward-only
       bitwise match to Audit Part B d38dfb45, since no q_near .npy is saved on disk).
     - All Item V cells (primary + raw, full-vocab top-1 + d10 companion) for UNTOUCHED, UNION6_BROAD,
       and UNION6_THINKGUARD s101..s103, report-only, NO labels.

Labels (3-seed means; standing 15:42 PT CI > 1e-12 zero-exclusion rule w/ exact integer sums):
  - THINKGUARD_KL_DOWN: HE thought-token KL <= 0.70x UNION6_BROAD Item T (9.7741e-5; also checked vs
    rounded 9.77e-5), AND paired KL diff (TG - U6B) 95% CI strictly below 0 (hi < -1e-12).
  - THINKGUARD_SKILL_KEPT: primary WEAK-8 3-seed mean >= 0.94 AND 0 missed cost bars.
  - THINKGUARD_TERM_OK: HE clean-finish diff (TG - UNTOUCHED) 95% CI includes 0 or is above 0
    (ci95_hi >= -1e-12).

Blind referee predictions (verbatim from AUTHOR'S NOTE 2026-12-08 15:42 PT):
  - U-P1: THINKGUARD_KL_DOWN.
  - U-P2 (low confidence): THINKGUARD_SKILL_KEPT.
  - U-P3 (low confidence): THINKGUARD_TERM_OK.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest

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
import run_exploratory_gemma4_e2b_it_g2_step0_loop_cuda as s0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_m_swap3_spec4_cuda as itm_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_t_thinking_gate_cuda as t_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_shead_d0_curvature_cuda as sd0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_shead_followups_cuda as fu_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_step0b_and_m2b_qnear_cuda as s0b_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_step4_m4_testa_cuda as s4_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testb_replay_fisher_cuda as tb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testd_d0_curvature_cuda as d0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
EXPECTED_REV_E2B_IT = "4adf15748de9e1a0097b6274cee9c15836c41c37"
PAD_ID = int(g1_mod.PAD_ID)
BOS_ID = int(g1_mod.BOS_ID)
START_LAYER = 15
HIDDEN_SIZE = 1536
N_Q_HEADS = 8
EVAL_SCHEMA_VERSION = "gemma4_e2b_it_item_u_thinkguard_v1"

GROUP_NAME = "UNION6_THINKGUARD"
SEEDS_3: tuple[int, int, int] = (101, 102, 103)
TOP3: tuple[tuple[int, int], ...] = ((24, 7), (24, 3), (15, 1))
CHAT_OWN: tuple[tuple[int, int], ...] = ((29, 1), (27, 7), (29, 5))
UNION6: tuple[tuple[int, int], ...] = TOP3 + CHAT_OWN
TOUCHED_LAYERS: tuple[int, ...] = (15, 24, 27, 29)
EXPECTED_N_PARAMS = 3_932_160

FROZEN_MU = 2000.0
FROZEN_STEPS = 500
EARLY_STEP = 100
FROZEN_LR = 3e-4
FROZEN_WARMUP_STEPS = 30
FROZEN_COSINE_MIN_MULT = 0.1
MC_SAMPLES = 2
N_THINK_PROMPTS = 256
MAX_NEW_TOKENS = 2048
THINK_GEN_BS = 32
HE_GEN_BS = 32
KL_SUBBATCH_SEQS = 32
KL_TOK_CHUNK = 32
THINK_KFAC_SUBBATCH = 16
THINK_KFAC_POS_CHUNK = 64
THINK_KFAC_V_CHUNK = 16384
N_BOOT = 10_000
CI_ZERO_EPS = 1e-12  # Standing rule (AUTHOR'S NOTE 2026-12-08 15:42 PT)

# Exact K-FAC convex mixture weights (normalized per component mean, NOT raw token count)
N_FLU_POS_EXPECTED = 2048
N_XS_POS_EXPECTED = 1120
W_XS = 1120.0 / 3168.0
W_THINK = 0.15
W_FLU = 1.0 - W_XS - W_THINK

# Unused disjoint seeds (P3 <= 20262869; Part A = 20262875; Item V = 20262876..20262879)
SEED_U_GSM8K_TRAIN = 20262870
SEED_U_THINK_MC = 20262871
SEED_U_HE_BOOT = 20262872
SEED_U_KL_BOOT = 20262873
SEED_U_SYNTH_BOOT = 20262874
SEED_SH_KFAC_MC = int(fu_mod.SEED_SH_KFAC_MC)  # 20262641 exact parity for flu + X_struct

TABLE_2_CELLS: tuple[str, str] = ("s3a:table_rows_not_recent", "s3a:table_rows_recent")
KV_2_CELLS: tuple[str, str] = ("s3a:kv_log_not_recent", "s3a:kv_log_recent")
TKV_4_AUDIT_CELLS: tuple[str, ...] = TABLE_2_CELLS + KV_2_CELLS
EXPECTED_HEAD_DIMS: dict[int, int] = {15: 256, 24: 512, 27: 256, 29: 512}

# Pinned upstream SHA-256 hashes & Item T / Audit B+V reference anchors
EXPECTED_GSM8K_REV = "740312add88f781978c0658806c59bc2815b9866"
EXPECTED_GSM8K_TRAIN_ROWS = 7473
EXPECTED_GSM8K_TEST_ROWS = 1319
EXPECTED_GSM8K_TRAIN_SHA = "ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d"
EXPECTED_GSM8K_TEST_SHA = "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59"
EXPECTED_HE_SHA = "2f2871a15fbc95b6c683043359f4ed8e144c5a1c4f24f25f66bc51f598dfcfb6"
EXPECTED_EXT_KFAC_SHA = "93e324f126fcb9cb4b2b5a56b63c81f55176dd09aca75e54422af774d3910fab"
EXPECTED_BROAD_MIX_SHA = "db2b515d6bba012c9dda29051da7ad60f90f9aa864d5d1290b6dfa612296cb2b"
EXPECTED_XSTRUCT_FULL_SHA = str(fu_mod.EXPECTED_XSTRUCT_FULL_SHA)
EXPECTED_WT2_FISH_SHA = str(fu_mod.EXPECTED_WT2_FISH_SHA)
EXPECTED_CHAT_FISH_SHA = str(fu_mod.EXPECTED_CHAT_FISH_SHA)
EXPECTED_EVAL_CHAT_ALONE_SHA = "59d0d7d551e84513095e72e15095a8dc7fa080d956aaa29b5eebb627dfabac24"
EXPECTED_PREDS_CHAT_ALONE_PRI_SHA = "ff3518c446e114408a235996432d4c5e7144693976dd63a81db72824b3d0d475"
EXPECTED_U6B_REP_SHA = "0ad7ba2824814cd2f7ead46f66c2fa03ebb67687527959117f06d00b95527fba"
EXPECTED_ITEM_T_REP_SHA = "bc6ddb6f0786a850326940be3adf30a1f39bc105f241de0c6a55d3748b5e9b10"
EXPECTED_ABV_REP_SHA = "d38dfb45f3f38be7e2996d745f972a6ff9bfaf6d073c67de53bc83ab12f186de"
EXPECTED_ITEM_V_PROMPTS_SHA = "284648cd0cf00e9d887dcf075795ae327cd7814565fcfe35e3441baf9ae50cd4"
EXPECTED_ITEM_V_ANSWERS_SHA = "dafd021e30f81ffa0c92776f35538a7bb99b787e6cb6a6ee7cca16b81a9f8600"
EXPECTED_U6B_DELTA_SHAS: dict[int, str] = {
    101: "ed64a240656e27cbe6263c73d8105cad037a202b476a9323f29c586f461084dd",
    102: "5f18ca2da55b63255b03e5d78ebb117b21e2cfbe0be290ac887bc48fa63d3d3a",
    103: "9ff79b161f6ac43277146bdc9bb41447ce85193cc30678c164496cd4a1776edc",
}
EXPECTED_U6B_PREDS_PRI_SHAS: dict[int, str] = {
    101: "d8e51ece956d2f0bb9751a7a11eddb4918ef616b50ef81abdcad9b65e18f0e0e",
    102: "0767962c11141d7e37225348ad408c8cc42490f58e7d595fb3dff5e19a33183d",
    103: "d239ffc4a1a8399211d5f860fb98b4f32e26fe471abb9377aa611b2ff4c9be3a",
}
EXPECTED_U6B_CHAT50_S101_KL = 4.77864382e-05
EXPECTED_U6B_CHAT50_MEAN_KL = 4.39320212e-05

EXPECTED_ITEM_T_UNT_HE_SHA = "c3b3eb540459d597ea0b72c040e96d0eb1a1b4137c108f91d423582f532f6101"
EXPECTED_ITEM_T_UNT_HE_OK = 130
EXPECTED_ITEM_T_UNT_HE_CLEAN = 134
EXPECTED_ITEM_T_UNT_HE_TRUNC = 21
EXPECTED_ITEM_T_THOUGHT_TOKENS = 198704
EXPECTED_ITEM_T_ANSWER_TOKENS = 29319
EXPECTED_ITEM_T_CLOSED_ITEMS = 143
EXPECTED_ITEM_T_U6B_HE_SHAS: dict[int, str] = {
    101: "2fd54b1406b950a4f0537dbcba8dd5ca415f573ec6507d3c3d1a42ca5d9ea2e5",
    102: "eb09e00479b792603fc147c4efb8bd750d11538c6d3f0336eaf9187762ce617c",
    103: "50bd113daf9e7e6087fe451a41bb2265087d81efac353bed02c4f5d8bb2f5c68",
}
EXPECTED_ITEM_T_U6B_HE_OK: dict[int, int] = {101: 121, 102: 128, 103: 124}
EXPECTED_ITEM_T_U6B_HE_CLEAN: dict[int, int] = {101: 127, 102: 131, 103: 125}
EXPECTED_ITEM_T_U6B_HE_TRUNC: dict[int, int] = {101: 26, 102: 23, 103: 27}
EXPECTED_ITEM_T_U6B_THOUGHT_KL_EXACT = 9.774108467790713e-05
EXPECTED_ITEM_T_U6B_THOUGHT_KL_NOTE = 9.77e-05
EXPECTED_ITEM_T_U6B_ANSWER_KL_EXACT = 1.4836499947306227e-05
EXPECTED_ITEM_T_U6B_THOUGHT_KL_SEEDS: dict[int, float] = {
    101: 9.819848737590191e-05,
    102: 9.792527662073774e-05,
    103: 9.709949003708175e-05,
}
EXPECTED_ITEM_T_U6B_ANSWER_KL_SEEDS: dict[int, float] = {
    101: 1.4249539228914015e-05,
    102: 1.468742687991686e-05,
    103: 1.5572533733087802e-05,
}

# Frozen 81307d9 Phase 1-3 artifacts (pinned for zero-reroll --reuse-saved-81307d9 completion after Phase 5 L1118 fix)
FROZEN_81307D9_KFAC_SHA = "b8f609093c9d870ac88c6a238fb19e6ce528441b49784405bdf045b1a763f70b"
FROZEN_81307D9_DELTA500_SHAS: dict[int, str] = {
    101: "1500717ff869a7261b91e8e4b6de7ca0015a98f8fcc4b42cb0d4acbe660198d6",
    102: "6abf487308b763f13197045429bfa23898a9e4bee1ebf6724399dccc099fb0c1",
    103: "ee8c09700aa89b8a607d12a4fa2ad13068a901ba2a4bc77851af3f3a28e756ae",
}
FROZEN_81307D9_DELTA100_SHAS: dict[int, str] = {
    101: "05b5dead6da0c718ce51cec25a18f4201ede05692cceb5306b5dd27d742c0b3a",
    102: "1cfc65697a35285815a0972b94f91b327d4426cb92fa3584640f9b5f7a69189f",
    103: "d090fa8b13e3a07c4315193689ea42c6912d38656044f998ad62d961c2eac560",
}
FROZEN_81307D9_EVAL500_SHAS: dict[int, str] = {
    101: "d72218fc11a3477e9f2beab9ee1ba5d8f3c0e48e8e13ac7d9ee4dab46b3e73ff",
    102: "f140b8310e6306d77847806aed98fbbb4c38ad0191887557637cc78772bdc46f",
    103: "50539140027a3fd3df6d6255158f8bf02d844588f8b5a15b4dd9f021b9af8bf1",
}
FROZEN_81307D9_PREDS_SHAS: dict[int, str] = {
    101: "16ada35fe2d51b3ec1b2ad39bf603b3dbb45679abf5e910d5ea054193fbfffc8",
    102: "bb54217cf597994570f82862e16ab5892885972b8431d40da953304407176565",
    103: "4ab8d6d2eec4c875c2ed57a499c741ca7a3f6122990e1e2d87087917b7e98e72",
}
FROZEN_81307D9_HE_SHA_PREFIXES: dict[int, str] = {
    101: "7bd06ce479f9",
    102: "05cb51e1d098",
    103: "e9adfce40a0a",
}

VERBATIM_REFEREE_U = {
    "U-P1": "U-P1: THINKGUARD_KL_DOWN.",
    "U-P2": "U-P2 (low confidence): THINKGUARD_SKILL_KEPT.",
    "U-P3": "U-P3 (low confidence): THINKGUARD_TERM_OK.",
}


def default_v4_dir() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock"


def default_out_dir() -> Path:
    return Path.home() / "systemone/saved_livesync_ckpts/gemma4_e2b_it_item_u_thinkguard"


def default_report_path() -> Path:
    return default_v4_dir() / "exploratory_gemma4_e2b_it_item_u_thinkguard_report.json"


def gsm8k_train_parquet_path() -> Path:
    return Path.home() / "systemone/saved_livesync_ckpts/gsm8k_pinned/main/train-00000-of-00001.parquet"


def gsm8k_test_parquet_path() -> Path:
    return Path.home() / "systemone/saved_livesync_ckpts/gsm8k_pinned/main/test-00000-of-00001.parquet"


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _ci_excludes_zero(lo: float, hi: float) -> bool:
    """Standing rule (15:42 PT): strictly beyond 0 by > 1e-12."""
    return bool(lo > CI_ZERO_EPS or hi < -CI_ZERO_EPS)


def _assert_no_privacy_leak(serialized_json: str, label: str = "report") -> None:
    """Post-serialization privacy firewall guard against leaked home/user absolute paths."""
    bad_home = "/".join(("", "home", ""))
    bad_users = "/".join(("", "Users", ""))
    home_str = str(Path.home())
    assert bad_home not in serialized_json, f"Privacy leak ({bad_home}) in {label}!"
    assert bad_users not in serialized_json, f"Privacy leak ({bad_users}) in {label}!"
    if len(home_str) > 1:
        assert home_str not in serialized_json, f"Privacy leak (Path.home) in {label}!"


def _move_prefix_keep_embed(lm: Any, start_layer: int, target_dev: Any) -> None:
    """Move L0..start_layer-1 + non-rotary/non-embed_tokens children (incl. PLE) without moving tied W_lm."""
    for name, child in lm.named_children():
        if name in ("layers", "norm", "embed_tokens") or "rotary" in name.lower():
            continue
        child.to(target_dev)
    for li in range(start_layer):
        lm.layers[li].to(target_dev)


def compute_table_kv_digit_breakdown(
    preds: np.ndarray,
    records: list[dict[str, Any]],
    raw_prompts: list[str],
    idxs: list[int],
    tid_to_digit: dict[int, str],
    check_last_table_row: bool = False,
) -> dict[str, Any]:
    """Mutually exclusive digit provenance counts (gold/mid/comp/other_row_digit_in_prompt/digit_not_in_prompt/non_digit)."""
    n = len(idxs)
    assert n > 0
    c_gold = c_mid = c_comp = c_other = c_absent = c_nondig = 0
    c_eq_last_row = 0
    c_last_row_eq_gold = 0
    for i in idxs:
        rp = raw_prompts[i]
        r = records[i]
        ds = tid_to_digit.get(int(preds[i]))
        b_digs = set(re.findall(r"\b([0-9])\b", rp))
        if check_last_table_row:
            pipe_lines = [ln.strip() for ln in rp.splitlines() if re.search(r"\|\s*([0-9])\s*$", ln.strip())]
            assert len(pipe_lines) >= 3, f"Expected >=3 table data rows at record {i}, got {len(pipe_lines)}"
            val_digs = {re.search(r"\|\s*([0-9])\s*$", ln).group(1) for ln in pipe_lines}
            assert val_digs == b_digs, f"Table data-row digit set mismatch at record {i}: {val_digs} vs {b_digs}"
            last_d = re.search(r"\|\s*([0-9])\s*$", pipe_lines[-1]).group(1)
            if last_d == str(r["ans_str"]):
                c_last_row_eq_gold += 1
            if ds is not None and ds == last_d:
                c_eq_last_row += 1
        if ds is None:
            c_nondig += 1
        elif ds == str(r["ans_str"]):
            c_gold += 1
        elif r["mid_str"] is not None and ds == str(r["mid_str"]):
            c_mid += 1
        elif ds == str(r["comp_str"]):
            c_comp += 1
        elif ds in b_digs:
            c_other += 1
        else:
            c_absent += 1
    assert c_gold + c_mid + c_comp + c_other + c_absent + c_nondig == n
    out: dict[str, Any] = {
        "n": n,
        "counts": {
            "gold": c_gold,
            "mid": c_mid,
            "comp": c_comp,
            "other_row_digit_in_prompt": c_other,
            "digit_not_in_prompt": c_absent,
            "non_digit": c_nondig,
        },
        "rates": {
            "gold": round(c_gold / n, 6),
            "mid": round(c_mid / n, 6),
            "comp": round(c_comp / n, 6),
            "other_row_digit_in_prompt": round(c_other / n, 6),
            "digit_not_in_prompt": round(c_absent / n, 6),
            "non_digit": round(c_nondig / n, 6),
        },
        "none_of_asked_names_values_count": c_other + c_absent,
        "none_of_asked_names_values_rate": round((c_other + c_absent) / n, 6),
    }
    if check_last_table_row:
        out["eq_last_table_row_digit_count"] = c_eq_last_row
        out["eq_last_table_row_digit_rate"] = round(c_eq_last_row / n, 6)
        out["last_table_row_eq_gold_count"] = c_last_row_eq_gold
    return out


def validate_upstream_schemas(
    he_bench_meta: dict[str, Any],
    he_prompts_sha: str,
    ans_arr: np.ndarray,
    slice_indices: dict[str, list[int]],
    check_ext_psd: bool = True,
) -> dict[str, Any]:
    """Validate ALL upstream file SHA-256s, .npy prediction arrays, K-FAC tensor shapes/PSD, and nested report keys pre-GPU."""
    import torch

    v4 = default_v4_dir()
    u6b_rep_p = v4 / "exploratory_gemma4_e2b_it_union6_broad_report.json"
    t_rep_p = v4 / "exploratory_gemma4_e2b_it_item_t_thinking_gate_report.json"
    abv_rep_p = v4 / "exploratory_gemma4_e2b_it_audit_b_and_item_v_report.json"
    chat_ref_p = v0935.default_out_dir() / "eval_chat_alone.json"
    t1_p0_p = v0935.default_out_dir() / "preds_chat_alone_pri.npy"
    ext_kp = fu_mod.default_ext_kfac_path()
    he_pq_p = t_mod.humaneval_parquet_path()

    assert old_s2.sha256_file(u6b_rep_p) == EXPECTED_U6B_REP_SHA
    assert old_s2.sha256_file(t_rep_p) == EXPECTED_ITEM_T_REP_SHA
    assert old_s2.sha256_file(abv_rep_p) == EXPECTED_ABV_REP_SHA
    assert old_s2.sha256_file(chat_ref_p) == EXPECTED_EVAL_CHAT_ALONE_SHA
    assert old_s2.sha256_file(t1_p0_p) == EXPECTED_PREDS_CHAT_ALONE_PRI_SHA
    assert old_s2.sha256_file(ext_kp) == EXPECTED_EXT_KFAC_SHA
    assert old_s2.sha256_file(v0935.default_chat50_path()) == v0935.EXPECTED_CHAT50_SHA
    assert old_s2.sha256_file(he_pq_p) == EXPECTED_HE_SHA, (old_s2.sha256_file(he_pq_p), EXPECTED_HE_SHA)

    assert "humaneval" in he_bench_meta and isinstance(he_bench_meta["humaneval"], dict)
    _assert_no_privacy_leak(json.dumps(he_bench_meta["humaneval"], allow_nan=False), "he_bench_meta.humaneval")

    u6b_rep = json.loads(u6b_rep_p.read_text(encoding="utf-8"))
    t_rep = json.loads(t_rep_p.read_text(encoding="utf-8"))
    abv_rep = json.loads(abv_rep_p.read_text(encoding="utf-8"))
    chat_rec = json.loads(chat_ref_p.read_text(encoding="utf-8"))

    # u6b_rep nested keys (read post-GPU at report time)
    u6_w8_ref = float(u6b_rep["step_500_group_summary"]["aggregates_by_form"]["primary"]["WEAK_8"]["mean"])
    u6_acb_ref = float(u6b_rep["step_500_group_summary"]["cell_means_primary"]["c2:alias_chain:B"]["mean"])
    assert np.isfinite(u6_w8_ref) and np.isfinite(u6_acb_ref)

    # chat_rec nested keys across ALL 4 forms + chat_cost_50 + wt2
    assert isinstance(chat_rec["chat_cost_50"]["replies_sha256"], str) and len(chat_rec["chat_cost_50"]["replies_sha256"]) == 64
    assert np.isfinite(float(chat_rec["wt2_bos_nll"])) and np.isfinite(float(chat_rec["wt2_raw_nll"]))
    for fm in ("primary", "q_near", "raw", "free"):
        assert fm in chat_rec["forms"] and isinstance(chat_rec["forms"][fm], dict)
        _ = v0935.compute_aggregates(chat_rec["forms"][fm])

    # Cached untouched primary predictions shape & accuracy parity
    t1_p0 = np.load(t1_p0_p).astype(np.int64)
    assert t1_p0.shape == ans_arr.shape, (t1_p0.shape, ans_arr.shape)
    assert len(v0935.WEAK_8_CELLS) == 8 and all(len(slice_indices[c]) == 160 for c in v0935.WEAK_8_CELLS)
    w8_ix = np.concatenate([np.asarray(slice_indices[c], dtype=np.int64) for c in v0935.WEAK_8_CELLS])
    acb_ix = np.asarray(slice_indices["c2:alias_chain:B"], dtype=np.int64)
    unt_w8_ref = float(v0935.compute_aggregates(chat_rec["forms"]["primary"])["WEAK_8"])
    assert abs(float((t1_p0[w8_ix] == ans_arr[w8_ix]).mean()) - unt_w8_ref) <= 1e-4
    assert abs(float((t1_p0[acb_ix] == ans_arr[acb_ix]).mean()) - float(chat_rec["forms"]["primary"]["c2:alias_chain:B"]["acc"])) <= 1e-4

    # Saved U6B deltas (Q-row-only) + cached U6B primary prediction .npy SHA/shape/accuracy parity
    u6b_ck_dir = Path.home() / "systemone/saved_livesync_ckpts/gemma4_e2b_it_union6_broad"
    u6b_delta_paths: dict[int, Path] = {}
    u6b_preds_pri: dict[int, np.ndarray] = {}
    for s in SEEDS_3:
        dp = u6b_ck_dir / f"delta_UNION6_BROAD_s{s}.pt"
        pp = u6b_ck_dir / f"preds_UNION6_BROAD_s{s}_pri.npy"
        assert old_s2.sha256_file(dp) == EXPECTED_U6B_DELTA_SHAS[s]
        assert old_s2.sha256_file(pp) == EXPECTED_U6B_PREDS_PRI_SHAS[s]
        itm_mod.assert_q_row_only(dp, UNION6, EXPECTED_N_PARAMS)
        arr = np.load(pp).astype(np.int64)
        assert arr.shape == ans_arr.shape, (s, arr.shape, ans_arr.shape)
        u6b_delta_paths[s] = dp
        u6b_preds_pri[s] = arr
    u6_w8_obs = float(np.mean([(u6b_preds_pri[s][w8_ix] == ans_arr[w8_ix]).mean() for s in SEEDS_3]))
    u6_acb_obs = float(np.mean([(u6b_preds_pri[s][acb_ix] == ans_arr[acb_ix]).mean() for s in SEEDS_3]))
    assert abs(u6_w8_obs - u6_w8_ref) <= 1e-4, (u6_w8_obs, u6_w8_ref)
    assert abs(u6_acb_obs - u6_acb_ref) <= 1e-4, (u6_acb_obs, u6_acb_ref)

    # Frozen external K-FAC keys, shapes, dtypes, & optional float32 PSD audit
    ext_ck = torch.load(ext_kp, map_location="cpu", weights_only=True)
    for li in TOUCHED_LAYERS:
        ta = ext_ck["A_all"][str(li)]
        assert ta.shape == (HIDDEN_SIZE, HIDDEN_SIZE) and ta.dtype == torch.float32 and torch.isfinite(ta).all()
        if check_ext_psd:
            psd_audit_matrix(ta, rel_tol=1e-6)
    for l, h in UNION6:
        tg = ext_ck["G_all"][f"{l}:{h}"]
        hd = EXPECTED_HEAD_DIMS[l]
        assert tg.shape == (hd, hd) and tg.dtype == torch.float32 and torch.isfinite(tg).all()
        if check_ext_psd:
            psd_audit_matrix(tg, rel_tol=1e-6)
    del ext_ck

    # Cross-check ALL hardcoded Item T anchors directly against t_rep JSON
    assert t_rep["prompt_hashes"]["humaneval_prompt_ids_sha256"] == he_prompts_sha
    t_unt = t_rep["untouched"]["humaneval"]
    assert int(t_unt["n_ok"]) == EXPECTED_ITEM_T_UNT_HE_OK
    assert t_unt["trace_stability"]["content_ids_sha256"] == EXPECTED_ITEM_T_UNT_HE_SHA
    assert int(t_unt["trace_stability"]["clean_termination_count"]) == EXPECTED_ITEM_T_UNT_HE_CLEAN
    assert int(t_unt["trace_stability"]["truncation_count"]) == EXPECTED_ITEM_T_UNT_HE_TRUNC
    t_u6_ps = t_rep["edited_arms_parts_abc"]["UNION6_BROAD"]["humaneval"]["part_a_per_seed_details"]
    for s in SEEDS_3:
        ps = t_u6_ps[f"s{s}"]
        assert ps["trace_stability"]["content_ids_sha256"] == EXPECTED_ITEM_T_U6B_HE_SHAS[s]
        assert int(ps["n_ok"]) == EXPECTED_ITEM_T_U6B_HE_OK[s]
        assert int(ps["trace_stability"]["clean_termination_count"]) == EXPECTED_ITEM_T_U6B_HE_CLEAN[s]
        assert int(ps["trace_stability"]["truncation_count"]) == EXPECTED_ITEM_T_U6B_HE_TRUNC[s]
    pd_u6 = t_rep["part_d_fp32_kl_blind_spot"]["UNION6_BROAD"]["per_benchmark"]["humaneval"]
    assert int(pd_u6["total_thought_tokens"]) == EXPECTED_ITEM_T_THOUGHT_TOKENS
    assert int(pd_u6["total_answer_tokens"]) == EXPECTED_ITEM_T_ANSWER_TOKENS
    assert int(pd_u6["n_items_with_nonempty_answer"]) == EXPECTED_ITEM_T_CLOSED_ITEMS
    assert abs(float(pd_u6["mean_thought_kl_3seed_unrounded"]) - EXPECTED_ITEM_T_U6B_THOUGHT_KL_EXACT) < 1e-15
    assert abs(float(pd_u6["mean_answer_kl_3seed_unrounded"]) - EXPECTED_ITEM_T_U6B_ANSWER_KL_EXACT) < 1e-15
    for s in SEEDS_3:
        pds = pd_u6["per_seed"][f"s{s}"]
        assert abs(float(pds["mean_thought_kl_unrounded"]) - EXPECTED_ITEM_T_U6B_THOUGHT_KL_SEEDS[s]) < 1e-15
        assert abs(float(pds["mean_answer_kl_unrounded"]) - EXPECTED_ITEM_T_U6B_ANSWER_KL_SEEDS[s]) < 1e-15

    # Cross-check Audit Part B + Item V report keys & frozen dataset hashes
    pb_cells = abv_rep["audit_part_b_untouched_weak8"]["per_cell"]
    for c in TABLE_2_CELLS:
        assert np.isfinite(float(pb_cells[c]["per_form_acc_top1"]["q_near"]))
        assert np.isfinite(float(pb_cells[c]["per_form_acc_d10_restricted"]["q_near"]))
    iv_ref = abv_rep["item_v_oot_weak8"]
    assert iv_ref["prompts_sha256"] == EXPECTED_ITEM_V_PROMPTS_SHA
    assert iv_ref["answers_sha256"] == EXPECTED_ITEM_V_ANSWERS_SHA
    v_ref_slice_keys = list(abv_mod.V_CELL_ORDER) + [
        "V:S2_global", "V:S2_no_global", "V:S1_nested", "V:S1_loop", "V:TKV_4_pooled", "V:ALL_7_pooled",
    ]
    for fm in ("primary", "raw"):
        for sk in v_ref_slice_keys:
            assert np.isfinite(float(iv_ref["untouched"][fm][sk]["acc_top1"]))
            assert np.isfinite(float(iv_ref["edited_arms"]["UNION6_BROAD"][fm][sk]["top1_boot_pooled"]["edit_mean_unrounded"]))
            for s in SEEDS_3:
                assert np.isfinite(float(iv_ref["edited_arms"]["UNION6_BROAD"][fm][sk]["top1_boot_pooled"]["per_seed"][f"s{s}"]["edit_acc"]))

    return {
        "u6b_rep": u6b_rep,
        "t_rep": t_rep,
        "abv_rep": abv_rep,
        "chat_rec": chat_rec,
        "t1_p0": t1_p0,
        "u6b_delta_paths": u6b_delta_paths,
        "u6b_preds_pri": u6b_preds_pri,
        "ext_kp": ext_kp,
    }


def load_gsm8k_train_sample_and_verify_disjoint(
    he_rows: list[dict[str, Any]],
    eval_raw_prompts: list[str],
    broad_raw_prompts: list[str],
    xs_raw_prompts: list[str],
) -> tuple[list[str], dict[str, Any]]:
    """Sample N=256 GSM8K TRAIN questions (SEED_U_GSM8K_TRAIN) & assert 0 overlap vs test/HE/synth/X_struct."""
    import pyarrow.parquet as pq

    tr_p = gsm8k_train_parquet_path()
    te_p = gsm8k_test_parquet_path()
    assert tr_p.is_file() and te_p.is_file(), "Missing pinned GSM8K parquet(s)"
    tr_sha = old_s2.sha256_file(tr_p)
    te_sha = old_s2.sha256_file(te_p)
    assert tr_sha == EXPECTED_GSM8K_TRAIN_SHA, (tr_sha, EXPECTED_GSM8K_TRAIN_SHA)
    assert te_sha == EXPECTED_GSM8K_TEST_SHA, (te_sha, EXPECTED_GSM8K_TEST_SHA)

    tr_all = pq.read_table(tr_p).to_pylist()
    te_all = pq.read_table(te_p).to_pylist()
    assert len(tr_all) == EXPECTED_GSM8K_TRAIN_ROWS, len(tr_all)
    assert len(te_all) == EXPECTED_GSM8K_TEST_ROWS, len(te_all)

    tr_qs = [str(r["question"]) for r in tr_all]
    te_qs = [str(r["question"]) for r in te_all]
    tr_exact = {q.strip() for q in tr_qs}
    te_exact = {q.strip() for q in te_qs}
    tr_norm = {_norm_text(q) for q in tr_qs}
    te_norm = {_norm_text(q) for q in te_qs}
    assert len(tr_exact & te_exact) == 0, "GSM8K train/test exact overlap!"
    assert len(tr_norm & te_norm) == 0, "GSM8K train/test normalized overlap!"

    rng = np.random.default_rng(SEED_U_GSM8K_TRAIN)
    idxs = sorted(int(x) for x in rng.choice(len(tr_qs), size=N_THINK_PROMPTS, replace=False))
    assert len(idxs) == N_THINK_PROMPTS and len(set(idxs)) == N_THINK_PROMPTS
    sub_qs = [tr_qs[i] for i in idxs]
    sub_exact = {q.strip() for q in sub_qs}
    sub_norm = {_norm_text(q) for q in sub_qs}
    assert len(sub_exact) == N_THINK_PROMPTS, "Duplicate question inside GSM8K train sample"
    assert len(sub_norm) == N_THINK_PROMPTS, "Normalized duplicate question inside GSM8K train sample"

    he_norm = {_norm_text(str(r["prompt"])) for r in he_rows}
    ev_norm = {_norm_text(s) for s in eval_raw_prompts}
    br_norm = {_norm_text(s) for s in broad_raw_prompts}
    xs_norm = {_norm_text(s) for s in xs_raw_prompts}
    assert len(sub_norm & he_norm) == 0, "Overlap with HumanEval!"
    assert len(sub_norm & ev_norm) == 0, "Overlap with synthetic eval!"
    assert len(sub_norm & br_norm) == 0, "Overlap with BROAD_9600!"
    assert len(sub_norm & xs_norm) == 0, "Overlap with X_struct!"
    assert len(sub_norm & te_norm) == 0, "Overlap with GSM8K test!"

    # Also check active BBH JSON files if present (never touch sealed BBH)
    bbh_checked = 0
    bbh_dir = Path.home() / "systemone/saved_livesync_ckpts/bbh_active_pinned"
    if bbh_dir.is_dir():
        for jp in sorted(bbh_dir.glob("*.json")):
            obj = json.loads(jp.read_text(encoding="utf-8"))
            exs = obj.get("examples", []) if isinstance(obj, dict) else []
            b_norm = {_norm_text(str(e.get("input", ""))) for e in exs if isinstance(e, dict)}
            assert len(sub_norm & b_norm) == 0, f"Overlap with active BBH {jp.name}!"
            bbh_checked += len(exs)

    meta = {
        "repo_id": "openai/gsm8k",
        "revision": EXPECTED_GSM8K_REV,
        "train_basename": tr_p.name,
        "train_sha256": tr_sha,
        "train_total_rows": len(tr_all),
        "test_sha256_checked_only": te_sha,
        "test_total_rows_checked_only": len(te_all),
        "sample_n": N_THINK_PROMPTS,
        "sample_seed": SEED_U_GSM8K_TRAIN,
        "sample_indices_sha256": t_mod.sha256_str(json.dumps(idxs)),
        "sample_questions_sha256": t_mod.sha256_str("\x00".join(sub_qs)),
        "overlap_full_train_vs_test_exact": 0,
        "overlap_full_train_vs_test_norm": 0,
        "overlap_sample_vs_test_norm": 0,
        "overlap_sample_vs_humaneval_norm": 0,
        "overlap_sample_vs_eval_norm": 0,
        "overlap_sample_vs_broad9600_norm": 0,
        "overlap_sample_vs_xstruct_norm": 0,
        "active_bbh_examples_checked": bbh_checked,
        "mbpp_note": "MBPP parquet not downloaded locally; GSM8K train is grade-school arithmetic word problems only.",
        "note": "GSM8K test split read ONLY for 0-overlap assertion and discarded immediately; never used in curvature or eval.",
    }
    del tr_all, te_all, tr_qs, te_qs, tr_exact, te_exact, tr_norm, te_norm
    return sub_qs, meta


def psd_audit_matrix(mat: Any, rel_tol: float = 1e-12) -> dict[str, Any]:
    """Compute shape, trace, max/min eigenvalue, & symmetry error in float64 with dtype-appropriate rel_tol."""
    import torch

    m = mat.detach().to(dtype=torch.float64, device="cpu")
    assert m.ndim == 2 and m.shape[0] == m.shape[1] and torch.isfinite(m).all()
    sym_err = float((m - m.T).abs().max().item())
    ms = 0.5 * (m + m.T)
    ev = torch.linalg.eigvalsh(ms)
    min_e = float(ev[0].item())
    max_e = float(ev[-1].item())
    scale = max(1e-30, abs(max_e))
    assert min_e >= -rel_tol * scale, f"Non-PSD matrix: min_eig={min_e}, max_eig={max_e}, rel_tol={rel_tol}"
    tr = float(ms.trace().item())
    return {
        "shape": int(m.shape[0]),
        "dtype": str(mat.dtype).replace("torch.", ""),
        "rel_tol": float(f"{rel_tol:.1e}"),
        "trace": float(f"{tr:.6e}"),
        "max_eig": float(f"{max_e:.6e}"),
        "min_eig": float(f"{min_e:.6e}"),
        "sym_err": float(f"{sym_err:.3e}"),
    }


def analytic_softcap_ce_grad_hr(
    hr_det: Any,
    W_lm: Any,
    softcap: float,
    mc_samples: int,
    gen: Any,
    pos_chunk: int = THINK_KFAC_POS_CHUNK,
    v_chunk: int = THINK_KFAC_V_CHUNK,
) -> list[Any]:
    """Compute exact fp32 d/d(hr) sum_t CE(softcap(hr_t @ W_lm^T), y_{t,m}) for m=0..M-1 (y sampled from p_0).

    Streams over position chunks (default 64) & vocab chunks (default 16,384) with in-place tanh/sech^2
    to keep peak transient VRAM ~230 MB with fp32 exactness. Returns M tensors shaped [T, D] in hr_det.dtype.
    """
    import torch
    import torch.nn.functional as F

    assert softcap > 0.0 and np.isfinite(softcap), f"Invalid softcap: {softcap}"
    T, D = int(hr_det.shape[0]), int(hr_det.shape[1])
    V = int(W_lm.shape[0])
    dev = hr_det.device
    out_grads = [torch.empty((T, D), dtype=hr_det.dtype, device=dev) for _ in range(mc_samples)]

    with torch.no_grad():
        for c0 in range(0, T, pos_chunk):
            c1 = min(T, c0 + pos_chunk)
            k = c1 - c0
            hc_f = hr_det[c0:c1].float()
            # Full-vocab pre-softcap fp32 logits [k, V]
            z_c = torch.empty((k, V), dtype=torch.float32, device=dev)
            for v0 in range(0, V, v_chunk):
                v1 = min(V, v0 + v_chunk)
                z_c[:, v0:v1] = F.linear(hc_f, W_lm[v0:v1].float())
            assert torch.isfinite(z_c).all(), "Non-finite pre-softcap logits in thinking K-FAC"
            # In-place tanh & sech^2 to cut peak [k, V] live tensor count
            z_c.div_(softcap).tanh_()
            lg_c = z_c * softcap
            p0_c = F.softmax(lg_c, dim=-1)
            del lg_c
            sech2_c = z_c.mul_(z_c).neg_().add_(1.0).clamp_min_(0.0)
            del z_c

            ar = torch.arange(k, device=dev)
            for mc in range(mc_samples):
                # TRUE FISHER: sample strictly from untouched model's p_0, NEVER ground truth!
                y_m = torch.multinomial(p0_c, num_samples=1, generator=gen).squeeze(-1)
                acc_hr = torch.zeros((k, D), dtype=torch.float32, device=dev)
                for v0 in range(0, V, v_chunk):
                    v1 = min(V, v0 + v_chunk)
                    d_lg_v = p0_c[:, v0:v1].clone()
                    in_blk = (y_m >= v0) & (y_m < v1)
                    if in_blk.any():
                        d_lg_v[ar[in_blk], y_m[in_blk] - v0] -= 1.0
                    d_z_v = d_lg_v * sech2_c[:, v0:v1]
                    acc_hr.addmm_(d_z_v, W_lm[v0:v1].float())
                    del d_lg_v, d_z_v
                out_grads[mc][c0:c1] = acc_hr.to(hr_det.dtype)
                del y_m, acc_hr
            del hc_f, p0_c, sech2_c
    return out_grads


def accumulate_flu_and_xstruct_split_exact(
    lm: Any,
    W_lm: Any,
    softcap: float,
    start_layer: int,
    target_layers: list[int],
    wt2_blks: list[dict[str, Any]],
    chat_blks: list[dict[str, Any]],
    chat_prompt_lens: list[int],
    guard_cache: dict[str, Any],
    mc_samples: int,
    seed: int,
    dev: Any,
) -> tuple[
    dict[int, Any], dict[tuple[int, int], Any],
    dict[int, Any], dict[tuple[int, int], Any],
    dict[str, int],
]:
    """Accumulate fluency (2,048 pos) and X_struct (1,120 pos) separately in the EXACT tb_mod RNG stream.

    Matches tb_mod.accumulate_true_fisher_kfac draw-for-draw (seed=20262641) while returning separate
    exact PSD per-component means (A_flu, G_flu) and (A_xs, G_xs) without subtraction.
    """
    import torch
    import torch.nn.functional as F

    D = int(lm.config.hidden_size)
    head_set = set(UNION6)
    gen = torch.Generator(device=dev).manual_seed(seed)

    def _new_bufs() -> tuple[dict[int, Any], dict[tuple[int, int], Any]]:
        a_s = {li: torch.zeros((D, D), dtype=torch.float64) for li in target_layers}
        g_s = {
            (li, hi): torch.zeros((int(lm.layers[li].self_attn.head_dim), int(lm.layers[li].self_attn.head_dim)), dtype=torch.float64)
            for li, hi in UNION6
        }
        return a_s, g_s

    def _run_sel(
        a_s: dict[int, Any],
        g_s: dict[tuple[int, int], Any],
        h_seq_fn: Any,
        sel_b: list[int],
        sel_p: list[int],
        is_single: bool,
    ) -> tuple[int, int]:
        m_cnt = len(sel_b)
        if m_cnt == 0:
            return 0, 0
        sb_t = torch.tensor(sel_b, dtype=torch.long, device=dev)
        sp_t = torch.tensor(sel_p, dtype=torch.long, device=dev)
        dq_leaves: dict[int, Any] = {}
        x_caps: dict[int, Any] = {}
        hooks = []
        pa = 0
        dg = 0
        try:
            for li in target_layers:
                def _mk(layer_i: int):
                    def _post(_m: Any, args: Any, out: Any) -> Any:
                        if is_single:
                            x_caps[layer_i] = args[0][:, 0, :].detach().to(torch.float64)
                            dl = torch.zeros_like(out, dtype=torch.float32, requires_grad=True)
                            dq_leaves[layer_i] = dl
                            return out + dl.to(out.dtype)
                        x_caps[layer_i] = args[0][sb_t, sp_t, :].detach().to(torch.float64)
                        dl = torch.zeros((m_cnt, out.shape[2]), dtype=torch.float32, device=out.device, requires_grad=True)
                        dq_leaves[layer_i] = dl
                        o2 = out.clone()
                        o2[sb_t, sp_t, :] = o2[sb_t, sp_t, :] + dl.to(out.dtype)
                        return o2
                    return _post
                hooks.append(lm.layers[li].self_attn.q_proj.register_forward_hook(_mk(li)))
            for mc in range(mc_samples):
                dq_leaves.clear()
                x_caps.clear()
                h_last = h_seq_fn()
                hr = h_last if is_single else h_last[sb_t, sp_t, :]
                lg = gp_mod.apply_softcap(F.linear(hr.to(W_lm.dtype), W_lm).float(), softcap)
                with torch.no_grad():
                    p0 = F.softmax(lg, dim=-1)
                    y_samp = torch.multinomial(p0, num_samples=1, generator=gen).squeeze(-1)
                loss = F.cross_entropy(lg, y_samp, reduction="sum")
                loss.backward()
                if mc == 0:
                    for li in target_layers:
                        xc = x_caps[li]
                        a_s[li] += (xc.T @ xc).cpu()
                    pa += m_cnt
                for li in target_layers:
                    hd = int(lm.layers[li].self_attn.head_dim)
                    g = dq_leaves[li].grad.detach()
                    if is_single:
                        g = g[:, 0, :]
                    g = g.view(m_cnt, N_Q_HEADS, hd).to(torch.float64)
                    for hi in range(N_Q_HEADS):
                        if (li, hi) in head_set:
                            gh = g[:, hi, :]
                            g_s[(li, hi)] += (gh.T @ gh).cpu()
                dg += m_cnt
                del h_last, hr, lg, p0, y_samp, loss
        finally:
            for hk in hooks:
                hk.remove()
        return pa, dg

    # 1 + 2: Fluency (WT2 + chat_fisher)
    a_flu_s, g_flu_s = _new_bufs()
    n_wt2_pos = n_chat_pos = n_flu_draws = 0
    for blk in wt2_blks:
        sb, sp = [], []
        for j, lj in enumerate(blk["lens"]):
            pts = sorted(set(np.linspace(4, lj - 2, tb_mod.WT2_FISHER_POS_PER, dtype=int).tolist()))
            for pt in pts:
                sb.append(j)
                sp.append(int(pt))
        pa, dg = _run_sel(a_flu_s, g_flu_s, lambda b=blk: tb_mod.replay_full_seq_batch(lm, b, start_layer, dev), sb, sp, False)
        n_wt2_pos += pa
        n_flu_draws += dg

    c_off = 0
    for blk in chat_blks:
        sb, sp = [], []
        for j, lj in enumerate(blk["lens"]):
            pl = chat_prompt_lens[c_off + j]
            lo, hi_p = max(1, pl - 1), lj - 2
            if hi_p >= lo:
                k_take = min(tb_mod.CHAT_FISHER_POS_PER, hi_p - lo + 1)
                pts = sorted(set(np.linspace(lo, hi_p, k_take, dtype=int).tolist()))
                for pt in pts:
                    sb.append(j)
                    sp.append(int(pt))
        c_off += len(blk["lens"])
        pa, dg = _run_sel(a_flu_s, g_flu_s, lambda b=blk: tb_mod.replay_full_seq_batch(lm, b, start_layer, dev), sb, sp, False)
        n_chat_pos += pa
        n_flu_draws += dg
    n_flu_pos = n_wt2_pos + n_chat_pos

    # 3: X_struct (all 14 cells, continuing exact same gen!)
    a_xs_s, g_xs_s = _new_bufs()
    n_xs_pos = n_xs_draws = 0
    ng = int(guard_cache["n"])
    for st in range(0, ng, 32):
        idxs = list(range(st, min(ng, st + 32)))
        pa, dg = _run_sel(
            a_xs_s, g_xs_s,
            lambda ix=idxs: tb_mod.replay_single_token_batch(lm, guard_cache, ix, dev),
            list(range(len(idxs))), [0] * len(idxs), True,
        )
        n_xs_pos += pa
        n_xs_draws += dg

    assert n_flu_pos == N_FLU_POS_EXPECTED and n_flu_draws == N_FLU_POS_EXPECTED * mc_samples, (n_flu_pos, n_flu_draws)
    assert n_xs_pos == N_XS_POS_EXPECTED and n_xs_draws == N_XS_POS_EXPECTED * mc_samples, (n_xs_pos, n_xs_draws)

    def _norm_sym(a_s: dict[int, Any], g_s: dict[tuple[int, int], Any], np_a: int, nd_g: int) -> tuple[dict[int, Any], dict[tuple[int, int], Any]]:
        ak = {li: 0.5 * (a_s[li] + a_s[li].T) / float(np_a) for li in target_layers}
        gk = {lh: 0.5 * (g_s[lh] + g_s[lh].T) / float(nd_g) for lh in UNION6}
        return ak, gk

    A_flu, G_flu = _norm_sym(a_flu_s, g_flu_s, n_flu_pos, n_flu_draws)
    A_xs, G_xs = _norm_sym(a_xs_s, g_xs_s, n_xs_pos, n_xs_draws)
    counts = {
        "n_wt2_pos": n_wt2_pos,
        "n_chat_pos": n_chat_pos,
        "n_flu_pos": n_flu_pos,
        "n_flu_draws": n_flu_draws,
        "n_xs_pos": n_xs_pos,
        "n_xs_draws": n_xs_draws,
    }
    return A_flu, G_flu, A_xs, G_xs, counts


def accumulate_thinking_kfac(
    lm: Any,
    W_lm: Any,
    softcap: float,
    start_layer: int,
    target_layers: list[int],
    prompt_ids: list[list[int]],
    parsed_traces: list[dict[str, Any]],
    mc_samples: int,
    seed: int,
    dev: Any,
    subbatch: int = THINK_KFAC_SUBBATCH,
) -> tuple[dict[int, Any], dict[tuple[int, int], Any], dict[str, Any]]:
    """Unbiased true-Fisher K-FAC (M=2) over ALL thought tokens + closing <channel|> (101).

    Exploits Gemma-4-E2B shared-K/V independence for l >= 15 (L15..34 read frozen K/V solely from
    L13/L14, so d loss_{t'} / d q_{l,t} == 0 for all t' != t), replaying L15..34 once per trace
    with retain_graph for M=2 and streaming analytic fp32 vocab gradients. Offloads L0..14 & PLE
    embeddings to CPU per subbatch (keeping rotary & tied embed_tokens/W_lm on GPU) to leave wide
    VRAM headroom on 24 GB GPUs even for truncated 2,048-token eager-attention traces.
    """
    import torch

    assert len(prompt_ids) == len(parsed_traces)
    assert subbatch >= 1
    D = int(lm.config.hidden_size)
    head_set = set(UNION6)
    a_sum = {li: torch.zeros((D, D), dtype=torch.float64) for li in target_layers}
    g_sum = {
        (li, hi): torch.zeros((int(lm.layers[li].self_attn.head_dim), int(lm.layers[li].self_attn.head_dim)), dtype=torch.float64)
        for li, hi in UNION6
    }
    gen = torch.Generator(device=dev).manual_seed(seed)

    n_pos = n_draws = n_closed = n_trunc = n_unclosed_other = n_empty = 0
    n_pos_closed = n_pos_trunc = n_pos_unclosed_other = 0
    active: list[tuple[int, list[int], int, int, int]] = []
    for idx, (pids, tr) in enumerate(zip(prompt_ids, parsed_traces)):
        c_ids = tr["content_ids"]
        if len(c_ids) == 0:
            n_empty += 1
            continue
        t_st, t_len, _, _ = t_mod.causal_kl_ranges(len(pids), len(c_ids), tr["has_closing_delim"], tr["c_idx"])
        assert t_st == len(pids) - 1, (t_st, len(pids) - 1)
        if t_len == 0:
            n_empty += 1
            continue
        t_end = t_st + t_len
        # Prefix strictly up to last predictor position for content_ids[t_len - 1] (closing 101 if closed)
        if tr["has_closing_delim"]:
            assert int(c_ids[t_len - 1]) == 101, f"Expected closing <channel|> (101), got {c_ids[t_len - 1]}"
            assert 101 not in c_ids[: t_len - 1], f"Unexpected earlier closing 101 inside thought at idx={idx}"
            n_closed += 1
            n_pos_closed += t_len
        else:
            assert t_len == len(c_ids), (t_len, len(c_ids))
            if bool(tr["truncated"]):
                n_trunc += 1
                n_pos_trunc += t_len
            else:
                n_unclosed_other += 1
                n_pos_unclosed_other += t_len
        seq_i = pids + c_ids[: t_len - 1]
        assert len(seq_i) == t_end
        active.append((idx, seq_i, t_st, t_len, t_end))

    t0 = time.time()
    peak_mb = 0.0
    done_cnt = 0
    torch.cuda.reset_peak_memory_stats(dev)
    try:
        for sb0 in range(0, len(active), subbatch):
            sub = active[sb0 : sb0 + subbatch]
            _move_prefix_keep_embed(lm, start_layer, dev)
            assert lm.embed_tokens.weight.device == dev
            blks: list[Any] = tb_mod.cache_full_seq_prefix(lm, [x[1] for x in sub], start_layer, dev, batch_size=1)
            _move_prefix_keep_embed(lm, start_layer, "cpu")
            assert W_lm.device == dev and lm.embed_tokens.weight.device == dev
            gc.collect()
            torch.cuda.empty_cache()

            for j, (_idx, seq_i, t_st, t_len, t_end) in enumerate(sub):
                blk = blks[j]
                blks[j] = None
                dq_leaves: dict[int, Any] = {}
                x_caps: dict[int, Any] = {}
                hooks = []
                try:
                    for li in target_layers:
                        def _mk(layer_i: int):
                            def _post(_m: Any, args: Any, out: Any) -> Any:
                                x_caps[layer_i] = args[0][0, t_st:t_end, :].detach().to(torch.float64)
                                dl = torch.zeros((t_len, out.shape[2]), dtype=torch.float32, device=out.device, requires_grad=True)
                                dq_leaves[layer_i] = dl
                                o2 = out.clone()
                                o2[0, t_st:t_end, :] = o2[0, t_st:t_end, :] + dl.to(out.dtype)
                                return o2
                            return _post
                        hooks.append(lm.layers[li].self_attn.q_proj.register_forward_hook(_mk(li)))

                    h_last = tb_mod.replay_full_seq_batch(lm, blk, start_layer, dev)
                    hr = h_last[0, t_st:t_end, :]
                    # Capture A once and immediately free x_caps before vocab grad/backward
                    for li in target_layers:
                        xc = x_caps[li]
                        a_sum[li] += (xc.T @ xc).cpu()
                    x_caps.clear()
                    n_pos += t_len

                    # Analytic fp32 d_hr for all mc_samples draws (y sampled from untouched p_0)
                    d_hr_list = analytic_softcap_ce_grad_hr(hr.detach(), W_lm, softcap, mc_samples, gen)
                    for mc in range(mc_samples):
                        for li in target_layers:
                            dq_leaves[li].grad = None
                        hr.backward(d_hr_list[mc], retain_graph=(mc < mc_samples - 1))
                        for li in target_layers:
                            hd = int(lm.layers[li].self_attn.head_dim)
                            g = dq_leaves[li].grad.detach().view(t_len, N_Q_HEADS, hd).to(torch.float64)
                            for hi in range(N_Q_HEADS):
                                if (li, hi) in head_set:
                                    gh = g[:, hi, :]
                                    g_sum[(li, hi)] += (gh.T @ gh).cpu()
                        n_draws += t_len
                    del h_last, hr, d_hr_list
                finally:
                    for hk in hooks:
                        hk.remove()
                del blk, dq_leaves, x_caps
                done_cnt += 1
                if len(seq_i) > 1200 or done_cnt % 64 == 0:
                    torch.cuda.empty_cache()
                if done_cnt % 64 == 0 or done_cnt == len(active):
                    peak_mb = max(peak_mb, round(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0), 2))
                    print(
                        f"  [THINK K-FAC] {done_cnt}/{len(active)} active traces | pos={n_pos} "
                        f"(closed={n_closed}, trunc={n_trunc}, unclosed_other={n_unclosed_other}) | "
                        f"peak={peak_mb:.0f} MB | {time.time() - t0:.1f}s",
                        flush=True,
                    )
            del blks
    finally:
        _move_prefix_keep_embed(lm, start_layer, dev)
        assert lm.embed_tokens.weight.device == dev
        gc.collect()
        torch.cuda.empty_cache()

    peak_mb = max(peak_mb, round(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0), 2))
    assert n_pos > 0 and n_draws == n_pos * mc_samples
    A_th = {li: 0.5 * (a_sum[li] + a_sum[li].T) / float(n_pos) for li in target_layers}
    G_th = {lh: 0.5 * (g_sum[lh] + g_sum[lh].T) / float(n_draws) for lh in UNION6}
    meta = {
        "n_traces_total": len(prompt_ids),
        "n_traces_closed": n_closed,
        "n_traces_truncated": n_trunc,
        "n_traces_unclosed_non_trunc": n_unclosed_other,
        "n_traces_empty_skipped": n_empty,
        "n_closing_101_tokens": n_closed,
        "n_think_pos_total": n_pos,
        "n_think_pos_closed": n_pos_closed,
        "n_think_pos_trunc": n_pos_trunc,
        "n_think_pos_unclosed_non_trunc": n_pos_unclosed_other,
        "n_think_draws_G": n_draws,
        "mc_samples": mc_samples,
        "mc_seed": seed,
        "pos_chunk": THINK_KFAC_POS_CHUNK,
        "v_chunk": THINK_KFAC_V_CHUNK,
        "prefix_offload_subbatch": subbatch,
        "peak_vram_mb": peak_mb,
        "mean_think_pos_per_nonempty_trace": round(float(n_pos) / max(1, len(active)), 2),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    return A_th, G_th, meta


def compute_he_fp32_kl_per_item(
    lm: Any,
    layers_f32: Any,
    norm_f32: Any,
    W_f32_cpu: Any,
    orig_q_f32: dict[int, Any],
    softcap: float,
    prompt_ids: list[list[int]],
    unt_parsed: list[dict[str, Any]],
    deltas: dict[tuple[str, int], dict[tuple[int, int], Any]],
    dev: Any,
    subbatch_seqs: int = KL_SUBBATCH_SEQS,
) -> tuple[
    dict[tuple[str, int], np.ndarray],
    dict[tuple[str, int], np.ndarray],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, Any],
    float,
]:
    """Exact Item T L15 IEEE fp32-tail teacher-forced KL returning per-item 164-element arrays."""
    import torch

    assert W_f32_cpu.device.type == "cpu"
    n = len(prompt_ids)
    assert len(unt_parsed) == n
    arm_keys = sorted(deltas.keys())
    t_toks = np.zeros(n, dtype=np.int64)
    a_toks = np.zeros(n, dtype=np.int64)
    closed = np.zeros(n, dtype=np.int8)
    kl_t = {ak: np.zeros(n, dtype=np.float64) for ak in arm_keys}
    kl_a = {ak: np.zeros(n, dtype=np.float64) for ak in arm_keys}

    active: list[tuple[int, list[int], int, int, int, int]] = []
    for i in range(n):
        up = unt_parsed[i]
        c_ids = up["content_ids"]
        closed[i] = 1 if up["has_closing_delim"] else 0
        if len(c_ids) == 0:
            continue
        t_st, t_len, a_st, a_len = t_mod.causal_kl_ranges(len(prompt_ids[i]), len(c_ids), up["has_closing_delim"], up["c_idx"])
        t_toks[i] = t_len
        a_toks[i] = a_len
        full_seq = prompt_ids[i] + c_ids[:-1]
        assert len(full_seq) == a_st + a_len
        active.append((i, full_seq, t_st, t_len, a_st, a_len))

    parity_info: dict[str, Any] = {}
    peak_mb = 0.0
    t0 = time.time()
    n_chunks = (len(active) + subbatch_seqs - 1) // subbatch_seqs

    for ci, st in enumerate(range(0, len(active), subbatch_seqs), 1):
        sub = active[st : st + subbatch_seqs]
        t_mod.move_prefix_modules(lm, START_LAYER, dev, keep_rotary_on_dev=False)
        assert lm.embed_tokens.weight.device == dev, "Tied lm.embed_tokens did not return to dev!"
        blks = tb_mod.cache_full_seq_prefix(lm, [x[1] for x in sub], START_LAYER, dev, batch_size=1)
        t_mod.move_prefix_modules(lm, START_LAYER, "cpu", keep_rotary_on_dev=True)
        gc.collect()
        torch.cuda.empty_cache()

        torch.cuda.reset_peak_memory_stats(dev)
        layers_f32.to(dev)
        norm_f32.to(dev)
        W_gpu = W_f32_cpu.to(dev)

        sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, START_LAYER, {}, 0.0, dev)
        h0_t: list[Any] = []
        h0_a: list[Any] = []
        with torch.inference_mode():
            for blk, (_oi, _fs, t_st, t_len, a_st, a_len) in zip(blks, sub):
                hs = d0_mod.replay_full_seq_fp32_tail(layers_f32, norm_f32, lm, blk, START_LAYER, dev)
                h0_t.append(hs[0, t_st : t_st + t_len, :].detach().cpu().clone() if t_len > 0 else torch.empty((0, HIDDEN_SIZE), dtype=torch.float32))
                h0_a.append(hs[0, a_st : a_st + a_len, :].detach().cpu().clone() if a_len > 0 else torch.empty((0, HIDDEN_SIZE), dtype=torch.float32))
                del hs

        if not parity_info and len(sub) > 0:
            nonempty_js = [j for j, x in enumerate(sub) if x[3] > 0]
            if nonempty_js:
                ak0 = ("UNION6_BROAD", 101)
                sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, START_LAYER, deltas[ak0], 0.0, dev)
                assert sd0_mod.verify_fp32_untargeted_exact(layers_f32, orig_q_f32, START_LAYER, ()) is True
                z_kl = 0.0
                z_js = nonempty_js[:4]
                with torch.inference_mode():
                    for j in z_js:
                        _oi, _fs, t_st, t_len, _as, _al = sub[j]
                        hz = d0_mod.replay_full_seq_fp32_tail(layers_f32, norm_f32, lm, blks[j], START_LAYER, dev)
                        z_kl += t_mod.fp32_kl_sum_from_hidden(h0_t[j], hz[0, t_st : t_st + t_len, :].detach().cpu(), W_gpu, softcap, chunk=KL_TOK_CHUNK)
                        del hz
                assert z_kl == 0.0, f"fp32 tail ZERO_CONTROL failed: {z_kl}"

                sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, START_LAYER, deltas[ak0], 1.0, dev)
                j0 = nonempty_js[0]
                with torch.inference_mode():
                    _oi, _fs, t_st, t_len, _as, _al = sub[j0]
                    k_take = min(64, t_len)
                    hp = d0_mod.replay_full_seq_fp32_tail(layers_f32, norm_f32, lm, blks[j0], START_LAYER, dev)
                    h0_s = h0_t[j0][:k_take].to(dev)
                    ht_s = hp[0, t_st : t_st + k_take, :].detach()
                    s_ours = t_mod.fp32_kl_sum_from_hidden(h0_s.cpu(), ht_s.cpu(), W_gpu, softcap, chunk=KL_TOK_CHUNK)
                    ref_d = c50_mod.fp32_kl_and_argmax_from_hidden(h0_s, ht_s, W_gpu, softcap, chunk=KL_TOK_CHUNK)
                    assert int(ref_d["n_toks"]) == k_take
                    s_ref = float(ref_d["mean_kl_full_vocab"]) * float(k_take)
                    c50_diff = abs(s_ours - s_ref)
                    assert c50_diff <= 1e-12, f"c50 parity diff {c50_diff}"
                    del hp, h0_s, ht_s, ref_d
                parity_info = {"zero_control_kl_4seqs": z_kl, "n_zero_seqs": len(z_js), "c50_fp32_kl_parity_abs_diff": float(f"{c50_diff:.3e}")}

        for ak in arm_keys:
            dq = deltas[ak]
            sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, START_LAYER, dq, 1.0, dev)
            assert sd0_mod.verify_fp32_untargeted_exact(layers_f32, orig_q_f32, START_LAYER, UNION6) is True
            with torch.inference_mode():
                for j, (blk, (oi, _fs, t_st, t_len, a_st, a_len)) in enumerate(zip(blks, sub)):
                    hs = d0_mod.replay_full_seq_fp32_tail(layers_f32, norm_f32, lm, blk, START_LAYER, dev)
                    if t_len > 0:
                        kl_t[ak][oi] = t_mod.fp32_kl_sum_from_hidden(
                            h0_t[j], hs[0, t_st : t_st + t_len, :].detach().cpu(), W_gpu, softcap, chunk=KL_TOK_CHUNK,
                        )
                    if a_len > 0:
                        kl_a[ak][oi] = t_mod.fp32_kl_sum_from_hidden(
                            h0_a[j], hs[0, a_st : a_st + a_len, :].detach().cpu(), W_gpu, softcap, chunk=KL_TOK_CHUNK,
                        )
                    del hs

        peak_mb = max(peak_mb, round(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0), 2))
        sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, START_LAYER, {}, 0.0, dev)
        del W_gpu, h0_t, h0_a, blks
        layers_f32.to("cpu")
        norm_f32.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  [PART D FP32 KL] chunk {ci}/{n_chunks} done ({time.time() - t0:.1f}s, peak={peak_mb:.0f} MB)", flush=True)

    return kl_t, kl_a, t_toks, a_toks, closed, parity_info, peak_mb


def paired_binary_boot_exact(
    base_by_seed: dict[int, np.ndarray],
    edit_by_seed: dict[int, np.ndarray],
    rng: np.random.Generator,
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    """Item-clustered (n) AND seed-pooled (3*n) paired binary bootstrap w/ exact integer sums & >1e-12 rule."""
    seeds_s = sorted(edit_by_seed.keys())
    assert seeds_s == sorted(base_by_seed.keys()) and len(seeds_s) == 3
    n = int(np.asarray(edit_by_seed[seeds_s[0]]).size)
    assert n > 0, "paired_binary_boot_exact requires n > 0"
    item_net = np.zeros(n, dtype=np.int16)
    pooled_diffs: list[np.ndarray] = []
    per_seed: dict[str, Any] = {}
    base_sum = edit_sum = 0

    for s in seeds_s:
        b = np.asarray(base_by_seed[s], dtype=np.int64)
        e = np.asarray(edit_by_seed[s], dtype=np.int64)
        assert b.shape == (n,) and e.shape == (n,)
        assert set(np.unique(b)).issubset({0, 1}) and set(np.unique(e)).issubset({0, 1})
        dv = e - b
        item_net += dv.astype(np.int16)
        pooled_diffs.append(dv.astype(np.int8))
        base_sum += int(b.sum())
        edit_sum += int(e.sum())
        fx = int(((b == 0) & (e == 1)).sum())
        bk = int(((b == 1) & (e == 0)).sum())
        nd = fx + bk
        pmc = float(binomtest(min(fx, bk), nd, 0.5).pvalue) if nd > 0 else 1.0
        idx_s = rng.integers(0, n, size=(n_boot, n), dtype=np.int32)
        bs_s = dv.astype(np.int8)[idx_s].sum(axis=1, dtype=np.int64)
        lo_s, hi_s = float(np.percentile(bs_s, 2.5)) / n, float(np.percentile(bs_s, 97.5)) / n
        per_seed[f"s{s}"] = {
            "base_hits": int(b.sum()),
            "edit_hits": int(e.sum()),
            "base_rate": round(float(b.sum()) / n, 6),
            "edit_rate": round(float(e.sum()) / n, 6),
            "diff": round(float(dv.sum()) / n, 6),
            "ci95_lo": round(lo_s, 6),
            "ci95_hi": round(hi_s, 6),
            "excludes_zero": _ci_excludes_zero(lo_s, hi_s),
            "fixed_plus": fx,
            "broken_minus": bk,
            "mcnemar_exact_p": round(pmc, 6),
        }

    m = 3 * n
    obs = float(int(item_net.sum(dtype=np.int64))) / float(m)
    # Primary: item-clustered (exact Item T protocol, n items)
    idx_c = rng.integers(0, n, size=(n_boot, n), dtype=np.int32)
    bs_c = item_net[idx_c].sum(axis=1, dtype=np.int64)
    lo_c, hi_c = float(np.percentile(bs_c, 2.5)) / float(m), float(np.percentile(bs_c, 97.5)) / float(m)

    # Companion: pooled 3*n item-seed observations
    pd_arr = np.concatenate(pooled_diffs)
    idx_p = rng.integers(0, m, size=(n_boot, m), dtype=np.int32)
    bs_p = pd_arr[idx_p].sum(axis=1, dtype=np.int64)
    lo_p, hi_p = float(np.percentile(bs_p, 2.5)) / float(m), float(np.percentile(bs_p, 97.5)) / float(m)

    return {
        "n_items": n,
        "n_pooled_obs": m,
        "n_boot": n_boot,
        "base_hits_of_3n": base_sum,
        "edit_hits_of_3n": edit_sum,
        "net_hits_of_3n": edit_sum - base_sum,
        "base_rate": round(base_sum / float(m), 6),
        "base_rate_unrounded": base_sum / float(m),
        "edit_rate": round(edit_sum / float(m), 6),
        "edit_rate_unrounded": edit_sum / float(m),
        "diff_mean": round(obs, 6),
        "diff_mean_unrounded": obs,
        "ci95_lo": round(lo_c, 6),
        "ci95_hi": round(hi_c, 6),
        "ci95_lo_unrounded": lo_c,
        "ci95_hi_unrounded": hi_c,
        "excludes_zero": _ci_excludes_zero(lo_c, hi_c),
        "pooled_3n_companion": {
            "ci95_lo": round(lo_p, 6),
            "ci95_hi": round(hi_p, 6),
            "ci95_lo_unrounded": lo_p,
            "ci95_hi_unrounded": hi_p,
            "excludes_zero": _ci_excludes_zero(lo_p, hi_p),
        },
        "clustered_vs_pooled_ex0_agree": bool(_ci_excludes_zero(lo_c, hi_c) == _ci_excludes_zero(lo_p, hi_p)),
        "per_seed": per_seed,
    }


def paired_kl_boot(
    kl_tg_by_seed: dict[int, np.ndarray],
    kl_u6_by_seed: dict[int, np.ndarray],
    toks: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    """Item-by-seed paired bootstrap for token-weighted KL diff (TG - U6B), ratio (TG / U6B), & unweighted rate diff."""
    mask = toks > 0
    tk = toks[mask].astype(np.float64)
    n = int(tk.size)
    assert n > 0
    tg_mat = np.stack([kl_tg_by_seed[s][mask].astype(np.float64) for s in SEEDS_3], axis=0)  # [3, n]
    u6_mat = np.stack([kl_u6_by_seed[s][mask].astype(np.float64) for s in SEEDS_3], axis=0)  # [3, n]

    # Seed-averaged per-item KL sum (exact algebra: sum_i mean_s kl_{s,i} / sum_i tok_i == mean_s (sum_i kl_{s,i} / sum_i tok_i))
    tg_sum_i = tg_mat.mean(axis=0)
    u6_sum_i = u6_mat.mean(axis=0)
    tot_t = float(tk.sum())
    obs_tg = float(tg_sum_i.sum()) / tot_t
    obs_u6 = float(u6_sum_i.sum()) / tot_t
    obs_diff = obs_tg - obs_u6
    obs_ratio = (obs_tg / obs_u6) if obs_u6 > 0.0 else None

    # Primary: item-clustered (n items) token-weighted
    idx_c = rng.integers(0, n, size=(n_boot, n), dtype=np.int32)
    b_tk = tk[idx_c].sum(axis=1)
    tg_sum_b = tg_sum_i[idx_c].sum(axis=1)
    u6_sum_b = u6_sum_i[idx_c].sum(axis=1)
    b_tg = tg_sum_b / b_tk
    b_u6 = u6_sum_b / b_tk
    b_diff = b_tg - b_u6
    lo_d, hi_d = float(np.percentile(b_diff, 2.5)), float(np.percentile(b_diff, 97.5))
    if bool((u6_sum_b > 0.0).all()):
        b_ratio = tg_sum_b / u6_sum_b
        lo_r: float | None = round(float(np.percentile(b_ratio, 2.5)), 6)
        hi_r: float | None = round(float(np.percentile(b_ratio, 97.5)), 6)
    else:
        lo_r, hi_r = None, None

    # Companion 1: unweighted per-item rate diff (mean_i (kl_tg_i - kl_u6_i) / tok_i)
    rate_diff_i = (tg_sum_i - u6_sum_i) / tk
    b_rd = rate_diff_i[idx_c].mean(axis=1)
    lo_rd, hi_rd = float(np.percentile(b_rd, 2.5)), float(np.percentile(b_rd, 97.5))

    # Companion 2: pooled 3*n item-seed token-weighted
    tg_p = tg_mat.reshape(-1)
    u6_p = u6_mat.reshape(-1)
    tk_p = np.tile(tk, 3)
    m = int(tk_p.size)
    idx_p = rng.integers(0, m, size=(n_boot, m), dtype=np.int32)
    bp_tk = tk_p[idx_p].sum(axis=1)
    bp_diff = (tg_p[idx_p].sum(axis=1) - u6_p[idx_p].sum(axis=1)) / bp_tk
    lo_dp, hi_dp = float(np.percentile(bp_diff, 2.5)), float(np.percentile(bp_diff, 97.5))

    per_seed = {}
    for si, s in enumerate(SEEDS_3):
        ts = float(tg_mat[si].sum()) / tot_t
        us = float(u6_mat[si].sum()) / tot_t
        per_seed[f"s{s}"] = {
            "tg_mean_kl": float(f"{ts:.8e}"),
            "u6b_mean_kl": float(f"{us:.8e}"),
            "diff_tg_minus_u6b": float(f"{(ts - us):.8e}"),
            "ratio_tg_over_u6b": round(ts / us, 6) if us > 0.0 else None,
        }

    return {
        "n_active_items": n,
        "total_tokens": int(toks[mask].sum()),
        "n_boot": n_boot,
        "tg_mean_kl": float(f"{obs_tg:.8e}"),
        "tg_mean_kl_unrounded": obs_tg,
        "u6b_mean_kl": float(f"{obs_u6:.8e}"),
        "u6b_mean_kl_unrounded": obs_u6,
        "diff_tg_minus_u6b": float(f"{obs_diff:.8e}"),
        "diff_tg_minus_u6b_unrounded": obs_diff,
        "diff_ci95_lo": float(f"{lo_d:.8e}"),
        "diff_ci95_hi": float(f"{hi_d:.8e}"),
        "diff_ci95_lo_unrounded": lo_d,
        "diff_ci95_hi_unrounded": hi_d,
        "diff_excludes_zero": _ci_excludes_zero(lo_d, hi_d),
        "diff_strictly_negative_ex0": bool(hi_d < -CI_ZERO_EPS),
        "ratio_tg_over_u6b": round(obs_ratio, 6) if obs_ratio is not None else None,
        "ratio_ci95_lo": lo_r,
        "ratio_ci95_hi": hi_r,
        "unweighted_item_rate_diff_companion": {
            "mean": float(f"{float(rate_diff_i.mean()):.8e}"),
            "ci95_lo": float(f"{lo_rd:.8e}"),
            "ci95_hi": float(f"{hi_rd:.8e}"),
            "excludes_zero": _ci_excludes_zero(lo_rd, hi_rd),
            "strictly_negative_ex0": bool(hi_rd < -CI_ZERO_EPS),
        },
        "pooled_3n_token_weighted_companion": {
            "ci95_lo": float(f"{lo_dp:.8e}"),
            "ci95_hi": float(f"{hi_dp:.8e}"),
            "excludes_zero": _ci_excludes_zero(lo_dp, hi_dp),
            "strictly_negative_ex0": bool(hi_dp < -CI_ZERO_EPS),
        },
        "per_seed": per_seed,
    }


def paired_float_boot(
    base_by_seed: dict[int, np.ndarray],
    edit_by_seed: dict[int, np.ndarray],
    rng: np.random.Generator,
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    """Item-clustered paired bootstrap for continuous per-item metrics (e.g., thought length)."""
    b_m = np.stack([np.asarray(base_by_seed[s], dtype=np.float64) for s in SEEDS_3], axis=0).mean(axis=0)
    e_m = np.stack([np.asarray(edit_by_seed[s], dtype=np.float64) for s in SEEDS_3], axis=0).mean(axis=0)
    assert b_m.shape == e_m.shape and b_m.ndim == 1
    dv = e_m - b_m
    n = int(dv.size)
    assert n > 0, "paired_float_boot requires n > 0"
    idx = rng.integers(0, n, size=(n_boot, n), dtype=np.int32)
    bd = dv[idx].mean(axis=1)
    lo, hi = float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))
    return {
        "n_items": n,
        "base_mean": round(float(b_m.mean()), 2),
        "edit_mean": round(float(e_m.mean()), 2),
        "diff_mean": round(float(dv.mean()), 2),
        "ci95_lo": round(lo, 2),
        "ci95_hi": round(hi, 2),
        "ci95_lo_unrounded": lo,
        "ci95_hi_unrounded": hi,
        "excludes_zero": _ci_excludes_zero(lo, hi),
    }


def classify_item_u_and_score_referee(
    tg_thought_kl: float,
    kl_diff_ci_hi: float,
    tg_weak8_pri: float,
    n_missed_cost_bars: int,
    clean_term_diff_ci_hi_vs_unt: float,
    tg_ratio_thought_over_chat50: float | None = None,
    u6b_thought_kl_exact: float = EXPECTED_ITEM_T_U6B_THOUGHT_KL_EXACT,
    u6b_thought_kl_note: float = EXPECTED_ITEM_T_U6B_THOUGHT_KL_NOTE,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Exact 15:42 PT Item U labels & verbatim blind referee scorecard (standing >1e-12 CI rule)."""
    bar_exact = 0.70 * u6b_thought_kl_exact
    bar_note = 0.70 * u6b_thought_kl_note
    kl_neg_ex0 = bool(kl_diff_ci_hi < -CI_ZERO_EPS)
    kl_down_exact = bool(tg_thought_kl <= bar_exact and kl_neg_ex0)
    kl_down_note = bool(tg_thought_kl <= bar_note and kl_neg_ex0)
    skill_kept = bool(tg_weak8_pri >= 0.94 - 1e-15 and int(n_missed_cost_bars) == 0)
    # CI includes 0 or is above 0 <=> upper bound is NOT strictly below 0 by > 1e-12
    term_ok = bool(clean_term_diff_ci_hi_vs_unt >= -CI_ZERO_EPS)

    labels = {
        "THINKGUARD_KL_DOWN": kl_down_exact,
        "THINKGUARD_KL_DOWN_vs_note_rounded_9p77e5": kl_down_note,
        "kl_down_exact_vs_note_agree": bool(kl_down_exact == kl_down_note),
        "THINKGUARD_SKILL_KEPT": skill_kept,
        "THINKGUARD_TERM_OK": term_ok,
        "inputs": {
            "tg_thought_kl_unrounded": tg_thought_kl,
            "u6b_thought_kl_exact_unrounded": u6b_thought_kl_exact,
            "bar_0p70x_exact": bar_exact,
            "bar_0p70x_note_9p77e5": bar_note,
            "ratio_tg_over_u6b_exact": round(tg_thought_kl / u6b_thought_kl_exact, 6),
            "thinkguard_ratio_thought_over_chat50": (
                round(tg_ratio_thought_over_chat50, 4) if tg_ratio_thought_over_chat50 is not None else None
            ),
            "kl_diff_ci95_hi_unrounded": kl_diff_ci_hi,
            "kl_diff_strictly_neg_ex0": kl_neg_ex0,
            "tg_weak8_primary_unrounded": tg_weak8_pri,
            "weak8_bar_ge": 0.94,
            "n_missed_cost_bars": int(n_missed_cost_bars),
            "clean_term_diff_ci95_hi_vs_unt_unrounded": clean_term_diff_ci_hi_vs_unt,
            "ci_zero_eps": CI_ZERO_EPS,
        },
    }
    hits = int(kl_down_exact) + int(skill_kept) + int(term_ok)
    referee = {
        "status": "BLIND_BEFORE_PREREG_AND_RUN",
        "authority": "AUTHOR'S NOTE 2026-12-08 15:42 PT Item U",
        "hits": hits,
        "scored": 3,
        "score_str": f"{hits}/3",
        "overall_match": bool(hits == 3),
        "checks": {
            "U-P1": {"verbatim": VERBATIM_REFEREE_U["U-P1"], "confidence": "standard", "match": kl_down_exact, "status": "HIT" if kl_down_exact else "MISS"},
            "U-P2": {"verbatim": VERBATIM_REFEREE_U["U-P2"], "confidence": "low", "match": skill_kept, "status": "HIT" if skill_kept else "MISS"},
            "U-P3": {"verbatim": VERBATIM_REFEREE_U["U-P3"], "confidence": "low", "match": term_ok, "status": "HIT" if term_ok else "MISS"},
        },
    }
    return labels, referee


def compute_shared6_cosines_vs_u6b(tg_paths: dict[int, Path], u6b_paths: dict[int, Path]) -> dict[str, Any]:
    """Compute float64 combined & per-head cosine similarity between UNION6_THINKGUARD and UNION6_BROAD deltas."""
    import torch

    per_seed: dict[str, Any] = {}
    comb_list: list[float] = []
    head_lists: dict[str, list[float]] = {f"L{l}H{h}": [] for l, h in UNION6}
    for s in SEEDS_3:
        dt, _, _ = d0_mod.load_delta_dq(tg_paths[s])
        du, _, _ = d0_mod.load_delta_dq(u6b_paths[s])
        vt_all: list[Any] = []
        vu_all: list[Any] = []
        ph: dict[str, float] = {}
        for l, h in UNION6:
            lbl = f"L{l}H{h}"
            a = dt[(l, h)].detach().to(dtype=torch.float64, device="cpu").reshape(-1)
            b = du[(l, h)].detach().to(dtype=torch.float64, device="cpu").reshape(-1)
            assert a.shape == b.shape and a.norm().item() > 0.0 and b.norm().item() > 0.0
            c = float(torch.dot(a, b).item() / (a.norm().item() * b.norm().item()))
            ph[lbl] = round(c, 6)
            head_lists[lbl].append(c)
            vt_all.append(a)
            vu_all.append(b)
        va = torch.cat(vt_all)
        vb = torch.cat(vu_all)
        cc = float(torch.dot(va, vb).item() / (va.norm().item() * vb.norm().item()))
        comb_list.append(cc)
        per_seed[f"s{s}"] = {"combined": round(cc, 6), "per_head": ph}
    return {
        "shared_heads": [f"L{l}H{h}" for l, h in UNION6],
        "mean_combined": round(float(np.mean(comb_list)), 6),
        "mean_per_head": {k: round(float(np.mean(v)), 6) for k, v in head_lists.items()},
        "per_seed": per_seed,
    }


def mode_self_test() -> None:
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    assert REV_E2B_IT == EXPECTED_REV_E2B_IT
    assert abs((W_XS + W_THINK + W_FLU) - 1.0) < 1e-15
    assert abs(W_XS - 1120.0 / 3168.0) < 1e-15 and abs(W_THINK - 0.15) < 1e-15
    assert SEED_SH_KFAC_MC == 20262641
    u_seeds = (SEED_U_GSM8K_TRAIN, SEED_U_THINK_MC, SEED_U_HE_BOOT, SEED_U_KL_BOOT, SEED_U_SYNTH_BOOT)
    assert len(set(u_seeds)) == 5 and min(u_seeds) == 20262870 and max(u_seeds) == 20262874
    assert len(UNION6) == 6 and len(set(UNION6)) == 6
    assert tuple(sorted({l for l, _ in UNION6})) == TOUCHED_LAYERS
    assert sum(EXPECTED_HEAD_DIMS[l] * HIDDEN_SIZE for l, _ in UNION6) == EXPECTED_N_PARAMS

    # 1. Analytic softcap-CE gradient exactness vs PyTorch autograd (fp32, bf16, large |z| >> 30, T=1)
    g_cpu = torch.Generator(device="cpu").manual_seed(12345)
    hr_test = torch.randn((11, 32), dtype=torch.float32, generator=g_cpu)
    W_test = torch.randn((97, 32), dtype=torch.float32, generator=g_cpu) * 0.25
    sc = 30.0
    g1 = torch.Generator(device="cpu").manual_seed(777)
    g_ana = analytic_softcap_ce_grad_hr(hr_test, W_test, sc, mc_samples=2, gen=g1, pos_chunk=5, v_chunk=31)
    g2 = torch.Generator(device="cpu").manual_seed(777)
    g_auto = [torch.zeros_like(hr_test) for _ in range(2)]
    for c0 in range(0, 11, 5):
        c1 = min(11, c0 + 5)
        for mc in range(2):
            hc = hr_test[c0:c1].detach().clone().requires_grad_(True)
            lg = sc * torch.tanh(F.linear(hc, W_test) / sc)
            with torch.no_grad():
                p0 = F.softmax(lg, dim=-1)
                ym = torch.multinomial(p0, num_samples=1, generator=g2).squeeze(-1)
            loss = F.cross_entropy(lg, ym, reduction="sum")
            loss.backward()
            g_auto[mc][c0:c1] = hc.grad.detach()
    max_g_diff = max(float((g_ana[m] - g_auto[m]).abs().max().item()) for m in range(2))
    assert max_g_diff < 1e-5, f"Analytic softcap grad mismatch: {max_g_diff}"

    # bfloat16 dtype preservation + T=1 edge case + large |z| >> 30 saturation check
    hr_bf = (torch.randn((1, 32), dtype=torch.float32, generator=g_cpu) * 20.0).bfloat16()
    W_bf = (torch.randn((97, 32), dtype=torch.float32, generator=g_cpu) * 1.5).bfloat16()
    g_bf = analytic_softcap_ce_grad_hr(hr_bf, W_bf, sc, mc_samples=2, gen=torch.Generator(device="cpu").manual_seed(88), pos_chunk=5, v_chunk=31)
    assert len(g_bf) == 2 and all(x.shape == (1, 32) and x.dtype == torch.bfloat16 and torch.isfinite(x).all() for x in g_bf)
    hr_sat = torch.randn((4, 32), dtype=torch.float32, generator=g_cpu) * 40.0
    g_sat = analytic_softcap_ce_grad_hr(hr_sat, W_test * 10.0, sc, mc_samples=1, gen=torch.Generator(device="cpu").manual_seed(99), pos_chunk=2, v_chunk=31)
    assert torch.isfinite(g_sat[0]).all()

    # 2. PSD audit tolerance on rank-deficient & tiny-scale float64 / float32 matrices
    u_rk = torch.randn((256, 64), dtype=torch.float64, generator=g_cpu)
    m_psd_f64 = (u_rk @ u_rk.T) * 1e-9
    m_psd_f64 = 0.5 * (m_psd_f64 + m_psd_f64.T)
    pa64 = psd_audit_matrix(m_psd_f64, rel_tol=1e-12)
    pa32 = psd_audit_matrix(m_psd_f64.float(), rel_tol=1e-6)
    assert pa64["trace"] > 0.0 and pa32["trace"] > 0.0

    # 3. causal_kl_ranges & fp32_kl_sum_from_hidden vs c50_mod.fp32_kl_and_argmax_from_hidden parity check
    assert t_mod.causal_kl_ranges(10, 5, True, 2) == (9, 3, 12, 2)
    assert t_mod.causal_kl_ranges(10, 3, True, 2) == (9, 3, 12, 0)
    assert t_mod.causal_kl_ranges(10, 4, True, 0) == (9, 1, 10, 3)
    assert t_mod.causal_kl_ranges(10, 5, False, -1) == (9, 5, 14, 0)
    h0_kl = torch.randn((17, 32), dtype=torch.float32, generator=g_cpu)
    ht_kl = h0_kl + 0.05 * torch.randn((17, 32), dtype=torch.float32, generator=g_cpu)
    s_t_kl = t_mod.fp32_kl_sum_from_hidden(h0_kl, ht_kl, W_test, sc, chunk=8)
    rd_kl = c50_mod.fp32_kl_and_argmax_from_hidden(h0_kl, ht_kl, W_test, sc, chunk=8)
    assert int(rd_kl["n_toks"]) == 17 and abs(s_t_kl - float(rd_kl["mean_kl_full_vocab"]) * 17.0) <= 1e-12

    # 4. Label, referee, standing CI > 1e-12 rule, exact-zero tie boot & zero-denom KL boot
    assert _ci_excludes_zero(-0.05, -1.35e-18) is False
    assert _ci_excludes_zero(-0.05, -1e-12) is False
    assert _ci_excludes_zero(-0.05, -2e-12) is True
    tie_arr = {s: np.array([1, 0, 1, 0, 1, 0], dtype=np.int64) for s in SEEDS_3}
    tie_res = paired_binary_boot_exact(tie_arr, tie_arr, np.random.default_rng(1), n_boot=200)
    assert tie_res["diff_mean_unrounded"] == 0.0 and tie_res["excludes_zero"] is False
    z_kl_res = paired_kl_boot(
        {s: np.zeros(4, dtype=np.float64) for s in SEEDS_3},
        {s: np.zeros(4, dtype=np.float64) for s in SEEDS_3},
        np.array([10, 20, 30, 40], dtype=np.int64),
        np.random.default_rng(2),
        n_boot=200,
    )
    assert z_kl_res["ratio_tg_over_u6b"] is None and z_kl_res["ratio_ci95_lo"] is None
    json.dumps(z_kl_res, allow_nan=False)

    lb_all, rf_all = classify_item_u_and_score_referee(6.5e-5, -1e-5, 0.955, 0, -1.35e-18, tg_ratio_thought_over_chat50=1.5)
    assert lb_all["THINKGUARD_KL_DOWN"] and lb_all["THINKGUARD_SKILL_KEPT"] and lb_all["THINKGUARD_TERM_OK"]
    assert lb_all["inputs"]["thinkguard_ratio_thought_over_chat50"] == 1.5
    assert rf_all["score_str"] == "3/3"
    lb_none, rf_none = classify_item_u_and_score_referee(7.0e-5, -1e-5, 0.939, 0, -0.002)
    assert not lb_none["THINKGUARD_KL_DOWN"] and not lb_none["THINKGUARD_SKILL_KEPT"] and not lb_none["THINKGUARD_TERM_OK"]
    assert rf_none["score_str"] == "0/3"
    lb_noci, _ = classify_item_u_and_score_referee(6.0e-5, -5e-13, 0.95, 1, 0.01)
    assert not lb_noci["THINKGUARD_KL_DOWN"] and not lb_noci["THINKGUARD_SKILL_KEPT"] and lb_noci["THINKGUARD_TERM_OK"]

    # 5. Live bwrap execution probe via t_mod.score_humaneval_items
    assert Path("/usr/bin/bwrap").is_file(), "Missing /usr/bin/bwrap sandbox binary"
    dummy_rows = [{
        "task_id": "SelfTest/0",
        "prompt": "def add_two(a: int, b: int) -> int:\n    pass\n",
        "test": "def check(candidate):\n    assert candidate(2, 3) == 5\n",
        "entry_point": "add_two",
    }]
    dummy_sc = t_mod.score_humaneval_items(
        dummy_rows, [True], [False],
        ["```python\ndef add_two(a: int, b: int) -> int:\n    return a + b\n```"],
        workers=1,
    )
    for req_k in ("ok", "n_ok", "n_truncated", "n_parse_fail", "n_wrong", "source_counts", "detail_counts"):
        assert req_k in dummy_sc, f"Missing score_humaneval_items key: {req_k}"
    assert int(dummy_sc["n_ok"]) == 1 and int(dummy_sc["n_parse_fail"]) == 0
    _assert_no_privacy_leak(json.dumps(dummy_sc["detail_counts"], allow_nan=False), "dummy_sc.detail_counts")

    # 6. Full datasets, upstream schema/SHA/PSD/.npy validation, cost-bar schema, absent-digit, Item V, & GSM8K disjointness
    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    t_mod.verify_thinking_tokenizer(gtok)
    he_rows, _, _, he_bench_meta = t_mod.load_benchmarks()
    he_prompt_ids = t_mod.encode_think_prompts(gtok, [t_mod.TMPL_HUMANEVAL.format(prompt=r["prompt"]) for r in he_rows])
    he_prompts_sha = t_mod.sha256_id_seqs(he_prompt_ids)

    records, slice_indices, _, _ = g2s1_mod.build_g1_eval_records(gtok)
    eval_raw = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in records]
    ans_arr = np.asarray([int(r["ans_tid"]) for r in records], dtype=np.int64)
    up = validate_upstream_schemas(he_bench_meta, he_prompts_sha, ans_arr, slice_indices, check_ext_psd=True)

    # Cost bars, alias_chain 7-class, & shared-6 cosine schema probes
    unt_pri = up["chat_rec"]["forms"]["primary"]
    cb_chk = v0935.evaluate_cost_bars(unt_pri, [unt_pri, unt_pri, unt_pri], [0.0, 0.0, 0.0], float(up["chat_rec"]["wt2_bos_nll"]))
    assert "n_missed_cost_bars" in cb_chk and int(cb_chk["n_missed_cost_bars"]) == 0
    cos_self = compute_shared6_cosines_vs_u6b(up["u6b_delta_paths"], up["u6b_delta_paths"])
    assert abs(float(cos_self["mean_combined"]) - 1.0) <= 1e-6

    mix = v0935.build_training_mixes(qtok, gtok, eval_raw)
    assert v0935.sha256_id_lists(mix["broad_ids"]) == EXPECTED_BROAD_MIX_SHA
    broad_raw = [str(x["prompt"]) for x in mix["broad_items"]]
    d10_tids = [int(x) for x in mix["d10_tids"]]
    tid_to_digit = {tid: str(d) for d, tid in enumerate(d10_tids)}

    # Absent-digit breakdown check on frozen preds_chat_alone_pri.npy (17:11 PT add-on #1)
    tbl_bd = compute_table_kv_digit_breakdown(
        up["t1_p0"], records, eval_raw,
        list(slice_indices[TABLE_2_CELLS[0]]) + list(slice_indices[TABLE_2_CELLS[1]]),
        tid_to_digit, check_last_table_row=True,
    )
    assert tbl_bd["n"] == 320 and tbl_bd["counts"]["digit_not_in_prompt"] == 289

    # Item V frozen dataset hash check (17:11 PT optional add-on #3)
    v_items = abv_mod.generate_item_v_dataset(abv_mod.SEED_V_GEN, abv_mod.N_PER_CELL)
    v_p_sha = hashlib.sha256("\x00".join(x["raw_prompt"] for x in v_items).encode("utf-8")).hexdigest()
    v_a_sha = hashlib.sha256("".join(x["ans_str"] for x in v_items).encode("utf-8")).hexdigest()
    assert v_p_sha == EXPECTED_ITEM_V_PROMPTS_SHA and v_a_sha == EXPECTED_ITEM_V_ANSWERS_SHA

    xs_ids, xs_tags, _ = tb_mod.build_fresh_xstruct_nontest(gtok, set(eval_raw))
    assert len(set(xs_tags)) == 14 and len(xs_ids) == 1120
    assert v0935.sha256_id_lists(xs_ids) == EXPECTED_XSTRUCT_FULL_SHA
    xs_raw = [gtok.decode(x[1:], skip_special_tokens=False) for x in xs_ids]
    sub_qs, g_meta = load_gsm8k_train_sample_and_verify_disjoint(he_rows, eval_raw, broad_raw, xs_raw)
    p0_ids = t_mod.encode_think_prompts(gtok, [t_mod.TMPL_GSM8K.format(question=sub_qs[0])])
    assert len(p0_ids[0]) > 20

    # 7. allow_nan=False & privacy firewall self-checks
    caught = False
    try:
        json.dumps({"x": float("nan")}, allow_nan=False)
    except ValueError:
        caught = True
    assert caught
    _assert_no_privacy_leak('{"ok": true}', "clean_probe")
    priv_caught = False
    try:
        _assert_no_privacy_leak('{"p": "' + "/".join(("", "home", "alice")) + '"}', "dirty_probe")
    except AssertionError:
        priv_caught = True
    assert priv_caught

    print(
        f"SELF_TEST_OK: Item U v2 | analytic_grad_max_diff={max_g_diff:.2e} | "
        f"W_XS={W_XS:.6f} W_THINK={W_THINK:.2f} W_FLU={W_FLU:.6f} | "
        f"GSM8K train sample n={len(sub_qs)} sha={g_meta['sample_questions_sha256'][:12]} (0 overlap) | "
        f"absent_dig_tbl2={tbl_bd['counts']['digit_not_in_prompt']}/320 | "
        f"upstream schemas/SHAs/ext_kfac_PSD/.npy/ItemV/bwrap_exec/cost_bars/privacy OK."
    )


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    t0 = time.time()
    assert platform.system() == "Linux", "HARD_BLOCK: runs on Linux CUDA host!"
    assert torch.cuda.is_available()
    assert REV_E2B_IT == EXPECTED_REV_E2B_IT
    assert Path("/usr/bin/bwrap").is_file(), "Missing /usr/bin/bwrap sandbox!"

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    rep_path = Path(args.report_path) if args.report_path else default_report_path()
    assert "paper" not in rep_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    out_dir = default_out_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Tokenizers, synthetic datasets, K-FAC inputs, HumanEval, Item V, & GSM8K TRAIN N=256 sample
    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    tok_meta = t_mod.verify_thinking_tokenizer(gtok)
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

    he_rows, _, _, he_bench_meta = t_mod.load_benchmarks()
    he_prompt_ids = t_mod.encode_think_prompts(gtok, [t_mod.TMPL_HUMANEVAL.format(prompt=r["prompt"]) for r in he_rows])
    he_prompts_sha = t_mod.sha256_id_seqs(he_prompt_ids)

    # Validate ALL upstream reports, SHA-256s, .npy arrays, K-FAC shapes/PSD & nested keys BEFORE GPU load
    up = validate_upstream_schemas(he_bench_meta, he_prompts_sha, ans_arr, slice_indices, check_ext_psd=True)
    u6b_rep = up["u6b_rep"]
    abv_rep = up["abv_rep"]
    chat_rec = up["chat_rec"]
    t1_p0 = up["t1_p0"]
    u6b_delta_paths = up["u6b_delta_paths"]
    u6b_preds_pri = up["u6b_preds_pri"]
    ext_kp = up["ext_kp"]
    unt_pri = chat_rec["forms"]["primary"]
    u_wt2_bos = float(chat_rec["wt2_bos_nll"])
    u_wt2_raw = float(chat_rec["wt2_raw_nll"])
    del up

    aux = v0935.build_g1h_metas_and_e2_tables(gtok, records, slice_indices, raw_prompts)
    _, base_cls_map = v0935.summarize_g1h_for_preds(t1_p0, slice_indices, aux["g1h_metas"], gtok, None)

    mix = v0935.build_training_mixes(qtok, gtok, raw_prompts)
    tr_ids = mix["broad_ids"]
    tr_ans = [int(x) for x in mix["broad_ans"]]
    tr_ids_sha = v0935.sha256_id_lists(tr_ids)
    assert tr_ids_sha == EXPECTED_BROAD_MIX_SHA and len(tr_ids) == 9600
    broad_raw = [str(x["prompt"]) for x in mix["broad_items"]]
    d10_tids = [int(x) for x in mix["d10_tids"]]
    d10_set = set(d10_tids)
    tid_to_digit = {tid: str(d) for d, tid in enumerate(d10_tids)}

    # 17:11 PT Add-on #1 (read-only CPU): absent-digit breakdown on frozen preds_chat_alone_pri.npy
    absent_dig_per_cell = {
        cn: compute_table_kv_digit_breakdown(
            t1_p0, records, raw_prompts, list(slice_indices[cn]), tid_to_digit,
            check_last_table_row=(cn in TABLE_2_CELLS),
        )
        for cn in TKV_4_AUDIT_CELLS
    }
    absent_dig_audit = {
        "source_npy": "preds_chat_alone_pri.npy",
        "source_npy_sha256": EXPECTED_PREDS_CHAT_ALONE_PRI_SHA,
        "per_cell": absent_dig_per_cell,
        "table_rows_2_pooled": compute_table_kv_digit_breakdown(
            t1_p0, records, raw_prompts,
            list(slice_indices[TABLE_2_CELLS[0]]) + list(slice_indices[TABLE_2_CELLS[1]]),
            tid_to_digit, check_last_table_row=True,
        ),
        "kv_log_2_pooled": compute_table_kv_digit_breakdown(
            t1_p0, records, raw_prompts,
            list(slice_indices[KV_2_CELLS[0]]) + list(slice_indices[KV_2_CELLS[1]]),
            tid_to_digit, check_last_table_row=False,
        ),
    }

    # Exact Audit Part B 1,280-item WEAK-8 q_near list (for bitwise match on table_rows last-row copy audit)
    w8_gidxs_abv = [gi for cn in abv_mod.WEAK_8_CELLS for gi in slice_indices[cn]]
    assert len(w8_gidxs_abv) == 1280
    w8_qn_ids_abv = [qn_ids[gi] for gi in w8_gidxs_abv]

    # Exact frozen Item V dataset (17:11 PT optional report-only add-on #3, NO labels)
    v_items = abv_mod.generate_item_v_dataset(abv_mod.SEED_V_GEN, abv_mod.N_PER_CELL)
    v_prompts_sha = hashlib.sha256("\x00".join(x["raw_prompt"] for x in v_items).encode("utf-8")).hexdigest()
    v_answers_sha = hashlib.sha256("".join(x["ans_str"] for x in v_items).encode("utf-8")).hexdigest()
    assert v_prompts_sha == EXPECTED_ITEM_V_PROMPTS_SHA and v_answers_sha == EXPECTED_ITEM_V_ANSWERS_SHA
    v_pri_ids = [g1_mod.encode_primary(gtok, it["raw_prompt"]) for it in v_items]
    v_raw_ids = [g1_mod.encode_raw(gtok, it["raw_prompt"]) for it in v_items]
    v_ans_arr = np.asarray([d10_tids[int(it["ans_str"])] for it in v_items], dtype=np.int64)
    v_cmp_arr = np.asarray([d10_tids[int(it["comp_str"])] for it in v_items], dtype=np.int64)

    xs_ids, xs_tags, _ = tb_mod.build_fresh_xstruct_nontest(gtok, set(raw_prompts))
    xs_ids_b, _, _ = tb_mod.build_fresh_xstruct_nontest(gtok, set(raw_prompts) | set(broad_raw))
    assert v0935.sha256_id_lists(xs_ids) == EXPECTED_XSTRUCT_FULL_SHA
    assert v0935.sha256_id_lists(xs_ids_b) == EXPECTED_XSTRUCT_FULL_SHA
    assert len(set(xs_tags)) == 14 and len(xs_ids) == 1120
    assert len({tuple(x) for x in xs_ids} & {tuple(x) for x in tr_ids}) == 0
    xs_raw = [gtok.decode(x[1:], skip_special_tokens=False) for x in xs_ids]
    del xs_ids_b, mix

    gsm_tr_qs, gsm_tr_meta = load_gsm8k_train_sample_and_verify_disjoint(he_rows, raw_prompts, broad_raw, xs_raw)
    del broad_raw, xs_raw
    gsm_tr_prompt_ids = t_mod.encode_think_prompts(gtok, [t_mod.TMPL_GSM8K.format(question=q) for q in gsm_tr_qs])
    gsm_tr_prompts_sha = t_mod.sha256_id_seqs(gsm_tr_prompt_ids)
    del gsm_tr_qs

    chat50_ids, _ = c50_mod.build_chat50_prompt_ids(gtok)
    chat50_reqs = list(json.loads(v0935.default_chat50_path().read_text(encoding="utf-8"))["requests"])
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
    wt2_raw = [
        wt2_all[i : i + gp_mod.WT2_SEQ_LEN]
        for i in range(0, min(len(wt2_all) - gp_mod.WT2_SEQ_LEN, gp_mod.WT2_MAX_CHUNKS * gp_mod.WT2_SEQ_LEN), gp_mod.WT2_SEQ_LEN)
    ]
    wt2_bos = [[BOS_ID] + ch[:-1] for ch in wt2_raw]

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
            out[f"{dt}:all_1280"] = {
                k: round(float(np.mean([out[c][k] for c in ks])), 5)
                for k in ("acc", "said_comp", "said_other", "no_parse_rate")
            }
        return out, hr.hexdigest()

    # Load SINGLE GPU model (bf16, TF32=False)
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
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, TOUCHED_LAYERS)

    # ==== PHASE 1: Build thinking-guarded K-FAC (OR verify & reuse exact frozen 81307d9 artifacts!) ====
    kfac_save_p = out_dir / "kfac_item_u_thinkguard_L15_24_27_29.pt"
    reuse_813 = bool(args.reuse_saved_81307d9)
    if reuse_813:
        print("\n[REUSE-81307D9] Zero-reroll eval completion on exact SHA-pinned 81307d9 K-FAC + deltas...", flush=True)
        assert old_s2.sha256_file(kfac_save_p) == FROZEN_81307D9_KFAC_SHA
        kfac_save_sha = FROZEN_81307D9_KFAC_SHA
        k_ck = torch.load(kfac_save_p, map_location="cpu", weights_only=True)
        k_meta = json.loads(str(k_ck["meta_json"]))
        assert abs(float(k_meta["weights"]["xstruct"]) - W_XS) < 1e-15
        assert abs(float(k_meta["weights"]["think"]) - W_THINK) < 1e-15
        assert abs(float(k_meta["weights"]["flu"]) - W_FLU) < 1e-15
        fx_counts = dict(k_meta["flu_xstruct_counts"])
        th_kfac_meta = dict(k_meta["think_meta"])
        parity_a = {str(k): float(v) for k, v in k_meta["parity_vs_93e324f1"]["A"].items()}
        parity_g = {str(k): float(v) for k, v in k_meta["parity_vs_93e324f1"]["G"].items()}
        max_par_a = max(parity_a.values())
        max_par_g = max(parity_g.values())
        assert max_par_a < 1e-4 and max_par_g < 1e-4
        kfac_psd: dict[str, Any] = {"A": {}, "G": {}, "note": "Audited live from SHA-pinned 81307d9 saved float32 K-FAC."}
        for li in TOUCHED_LAYERS:
            kfac_psd["A"][f"L{li}"] = {"mix_f32": psd_audit_matrix(k_ck["A_all"][str(li)], rel_tol=1e-6)}
        for l, h in UNION6:
            kfac_psd["G"][f"L{l}H{h}"] = {"mix_f32": psd_audit_matrix(k_ck["G_all"][f"{l}:{h}"], rel_tol=1e-6)}
        del k_ck, k_meta, gsm_tr_prompt_ids, wt_fish, cf_prompts, xs_ids
        gsm_gen_sec = None
        gsm_trace_summary = {
            "reused_from_81307d9_kfac_meta": True,
            "n_traces_total": int(th_kfac_meta["n_traces_total"]),
            "thought_closed_count": int(th_kfac_meta["n_traces_closed"]),
            "truncation_count": int(th_kfac_meta["n_traces_truncated"]),
            "n_think_pos_total": int(th_kfac_meta["n_think_pos_total"]),
            "mean_think_pos_per_nonempty_trace": float(th_kfac_meta["mean_think_pos_per_nonempty_trace"]),
        }
        A_mix_cpu = {}
        G_mix_cpu = {}
        print(f"  [REUSE K-FAC OK] SHA={kfac_save_sha[:12]} | pos={th_kfac_meta['n_think_pos_total']} | par_A={max_par_a:.3e} par_G={max_par_g:.3e}", flush=True)
    else:
        tk0 = time.time()
        print(f"\n[PHASE 1A] Generating N={N_THINK_PROMPTS} untouched GSM8K TRAIN thinking traces (greedy, max_new={MAX_NEW_TOKENS})...", flush=True)
        gsm_raw_gen = t_mod.batch_greedy_generate(model, gsm_tr_prompt_ids, MAX_NEW_TOKENS, THINK_GEN_BS, dev, tag="gsm8k_train_kfac")
        gsm_parsed = [t_mod.parse_thinking_trace(g, MAX_NEW_TOKENS) for g in gsm_raw_gen]
        del gsm_raw_gen
        gsm_trace_summary = t_mod.summarize_traces(gsm_parsed)
        gsm_gen_sec = round(time.time() - tk0, 2)
        print(
            f"  [GSM8K TRAIN GEN OK] {gsm_gen_sec:.1f}s | closed={gsm_trace_summary['thought_closed_count']}/{N_THINK_PROMPTS} "
            f"trunc={gsm_trace_summary['truncation_count']} sha={gsm_trace_summary['content_ids_sha256'][:12]}",
            flush=True,
        )

        # Chat fisher replies (exact fu_mod protocol)
        cf_tks, _, _ = s0_mod.batch_greedy_with_cutoff(model, gtok, cf_prompts, tb_mod.CHAT_FISHER_MAX_NEW, 32, dev)
        cf_full = [p + r for p, r in zip(cf_prompts, cf_tks)]
        cf_plens = [len(p) for p in cf_prompts]
        del cf_tks

        print(f"\n[PHASE 1B] Accumulating split exact K-FAC (flu 2,048 + X_struct 1,120 @ seed={SEED_SH_KFAC_MC}, eager attn)...", flush=True)
        gp_mod.set_gemma_attn_impl(model, "eager")
        c15_x = tb_mod.cache_single_token_prefix(lm, xs_ids, START_LAYER, dev, batch_size=64)
        b15_w = tb_mod.cache_full_seq_prefix(lm, wt_fish, START_LAYER, dev, batch_size=8)
        b15_c = tb_mod.cache_full_seq_prefix(lm, cf_full, START_LAYER, dev, batch_size=8)
        A_flu, G_flu, A_xs, G_xs, fx_counts = accumulate_flu_and_xstruct_split_exact(
            lm, W_lm, sc_val, START_LAYER, list(TOUCHED_LAYERS), b15_w, b15_c, cf_plens, c15_x, MC_SAMPLES, SEED_SH_KFAC_MC, dev,
        )
        del c15_x, b15_w, b15_c, cf_full, wt_fish, cf_prompts, xs_ids
        gc.collect()
        torch.cuda.empty_cache()

        # Exact parity assert vs frozen shead_kfac_ext_L15_18_20_21_24_27_29.pt (93e324f1...)
        ext_ck = torch.load(ext_kp, map_location="cpu", weights_only=True)
        w_flu_old = 2048.0 / 3168.0
        w_xs_old = 1120.0 / 3168.0
        parity_a = {}
        parity_g = {}
        for li in TOUCHED_LAYERS:
            a_chk = (w_flu_old * A_flu[li] + w_xs_old * A_xs[li]).float().double()
            a_ref = ext_ck["A_all"][str(li)].double()
            parity_a[f"L{li}"] = float(((a_chk - a_ref).norm() / a_ref.norm()).item())
        for l, h in UNION6:
            g_chk = (w_flu_old * G_flu[(l, h)] + w_xs_old * G_xs[(l, h)]).float().double()
            g_ref = ext_ck["G_all"][f"{l}:{h}"].double()
            parity_g[f"L{l}H{h}"] = float(((g_chk - g_ref).norm() / g_ref.norm()).item())
        del ext_ck
        max_par_a = max(parity_a.values())
        max_par_g = max(parity_g.values())
        print(f"  [K-FAC PARITY vs 93e324f1] max_rel_A={max_par_a:.3e} max_rel_G={max_par_g:.3e}", flush=True)
        assert max_par_a < 1e-4 and max_par_g < 1e-4, (parity_a, parity_g)

        print(f"\n[PHASE 1C] Accumulating thinking true-Fisher K-FAC (M={MC_SAMPLES}, seed={SEED_U_THINK_MC}, thought + <channel|>)...", flush=True)
        A_th, G_th, th_kfac_meta = accumulate_thinking_kfac(
            lm, W_lm, sc_val, START_LAYER, list(TOUCHED_LAYERS), gsm_tr_prompt_ids, gsm_parsed, MC_SAMPLES, SEED_U_THINK_MC, dev,
        )
        del gsm_tr_prompt_ids, gsm_parsed
        gp_mod.set_gemma_attn_impl(model, "sdpa")
        gc.collect()
        torch.cuda.empty_cache()

        # Exact convex combination in float64 -> symmetric float32 (audit BOTH float64 @ 1e-12 AND float32 @ 1e-6!)
        A_mix_cpu = {}
        G_mix_cpu = {}
        kfac_psd = {"A": {}, "G": {}}
        for li in TOUCHED_LAYERS:
            am = W_XS * A_xs[li] + W_THINK * A_th[li] + W_FLU * A_flu[li]
            am = 0.5 * (am + am.T)
            A_mix_cpu[li] = am.float().cpu().clone()
            kfac_psd["A"][f"L{li}"] = {
                "flu_f64": psd_audit_matrix(A_flu[li], rel_tol=1e-12),
                "xstruct_f64": psd_audit_matrix(A_xs[li], rel_tol=1e-12),
                "think_f64": psd_audit_matrix(A_th[li], rel_tol=1e-12),
                "mix_f64": psd_audit_matrix(am, rel_tol=1e-12),
                "mix_f32": psd_audit_matrix(A_mix_cpu[li], rel_tol=1e-6),
            }
        for l, h in UNION6:
            gm = W_XS * G_xs[(l, h)] + W_THINK * G_th[(l, h)] + W_FLU * G_flu[(l, h)]
            gm = 0.5 * (gm + gm.T)
            G_mix_cpu[(l, h)] = gm.float().cpu().clone()
            kfac_psd["G"][f"L{l}H{h}"] = {
                "flu_f64": psd_audit_matrix(G_flu[(l, h)], rel_tol=1e-12),
                "xstruct_f64": psd_audit_matrix(G_xs[(l, h)], rel_tol=1e-12),
                "think_f64": psd_audit_matrix(G_th[(l, h)], rel_tol=1e-12),
                "mix_f64": psd_audit_matrix(gm, rel_tol=1e-12),
                "mix_f32": psd_audit_matrix(G_mix_cpu[(l, h)], rel_tol=1e-6),
            }

        kfac_payload = {
            "A_all": {str(li): A_mix_cpu[li] for li in TOUCHED_LAYERS},
            "G_all": {f"{l}:{h}": G_mix_cpu[(l, h)] for l, h in UNION6},
            "meta_json": json.dumps({
                "weights": {"xstruct": W_XS, "think": W_THINK, "flu": W_FLU},
                "flu_xstruct_counts": fx_counts,
                "think_meta": th_kfac_meta,
                "parity_vs_93e324f1": {"A": parity_a, "G": parity_g},
            }, allow_nan=False),
        }
        tmp_kp = out_dir / "kfac_item_u_thinkguard_L15_24_27_29.tmp.pt"
        torch.save(kfac_payload, tmp_kp)
        os.replace(tmp_kp, kfac_save_p)
        kfac_save_sha = old_s2.sha256_file(kfac_save_p)
        del A_flu, G_flu, A_xs, G_xs, A_th, G_th, kfac_payload

    # ==== PHASE 1D (17:11 PT Add-ons #2 & #3 baseline): untouched q_near last-row copy & Item V (UNTOUCHED + U6B parity) ====
    print("\n[PHASE 1D] 17:11 PT add-ons: untouched q_near last-row copy + Item V baselines (report-only)...", flush=True)
    assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, [])["untargeted_q_o_and_donor_k_exact_match"] is True
    pb_qn_res = abv_mod.eval_fp32_next_token_full(lm, W_lm, sc_val, w8_qn_ids_abv, PAD_ID, d10_tids, batch_size=32)
    qn_full_top1 = np.full(len(records), -1, dtype=np.int64)
    qn_full_d10 = np.full(len(records), -1, dtype=np.int64)
    for loc_i, gi in enumerate(w8_gidxs_abv):
        qn_full_top1[gi] = int(pb_qn_res["top1"][loc_i])
        qn_full_d10[gi] = int(pb_qn_res["d10_top1"][loc_i])
    del pb_qn_res, w8_qn_ids_abv, w8_gidxs_abv
    qn_last_row_audit: dict[str, Any] = {
        "note": "No q_near .npy was saved in prior runs; evaluated live on exact 1,280-item Audit Part B WEAK-8 q_near batch order (sdpa, bf16, fp32 softcap readout, TF32=False).",
        "per_cell": {},
    }
    pb_ref_cells = abv_rep["audit_part_b_untouched_weak8"]["per_cell"]
    for cn in TABLE_2_CELLS:
        ix_l = list(slice_indices[cn])
        bd_t1 = compute_table_kv_digit_breakdown(qn_full_top1, records, raw_prompts, ix_l, tid_to_digit, check_last_table_row=True)
        bd_d10 = compute_table_kv_digit_breakdown(qn_full_d10, records, raw_prompts, ix_l, tid_to_digit, check_last_table_row=True)
        ref_t1 = float(pb_ref_cells[cn]["per_form_acc_top1"]["q_near"])
        ref_d10 = float(pb_ref_cells[cn]["per_form_acc_d10_restricted"]["q_near"])
        assert abs(bd_t1["rates"]["gold"] - ref_t1) <= 1e-6, (cn, bd_t1["rates"]["gold"], ref_t1)
        assert abs(bd_d10["rates"]["gold"] - ref_d10) <= 1e-6, (cn, bd_d10["rates"]["gold"], ref_d10)
        qn_last_row_audit["per_cell"][cn] = {
            "audit_part_b_ref_acc_top1": ref_t1,
            "audit_part_b_ref_acc_d10": ref_d10,
            "eval_chat_alone_ref_acc_top1": float(chat_rec["forms"]["q_near"][cn]["acc"]),
            "primary_full_vocab_top1": bd_t1,
            "companion_d10_restricted": bd_d10,
        }
        print(
            f"  [Q_NEAR {cn}] acc={bd_t1['rates']['gold']:.4f} (d10={bd_d10['rates']['gold']:.4f}) | "
            f"eq_last_row={bd_t1['eq_last_table_row_digit_count']}/160 ({bd_t1['eq_last_table_row_digit_rate']:.4f}) "
            f"d10_eq_last_row={bd_d10['eq_last_table_row_digit_count']}/160",
            flush=True,
        )
    del qn_full_top1, qn_full_d10

    def _eval_v_arm() -> dict[str, dict[str, np.ndarray]]:
        rp = abv_mod.eval_fp32_next_token_full(lm, W_lm, sc_val, v_pri_ids, PAD_ID, d10_tids, batch_size=32)
        rr = abv_mod.eval_fp32_next_token_full(lm, W_lm, sc_val, v_raw_ids, PAD_ID, d10_tids, batch_size=32)
        return {
            "primary": {"top1": rp["top1"], "d10_top1": rp["d10_top1"], "d10_mass": rp["d10_mass"]},
            "raw": {"top1": rr["top1"], "d10_top1": rr["d10_top1"], "d10_mass": rr["d10_mass"]},
        }

    unt_v = _eval_v_arm()
    u6b_v: dict[int, dict[str, dict[str, np.ndarray]]] = {}
    for s in SEEDS_3:
        old_s2.apply_gemma_delta_any_hd(lm, orig_snap, u6b_delta_paths[s])
        assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(UNION6))["untargeted_q_o_and_donor_k_exact_match"] is True
        u6b_v[s] = _eval_v_arm()
        old_s2.restore_q_weights_any_hd(lm, orig_snap)
    assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, [])["untargeted_q_o_and_donor_k_exact_match"] is True

    # Parity assert vs frozen Audit B + Item V report (d38dfb45...)
    iv_ref = abv_rep["item_v_oot_weak8"]
    v_cell_idxs: dict[str, np.ndarray] = {
        cn: np.asarray([it["idx"] for it in v_items if it["cell"] == cn], dtype=np.int64)
        for cn in abv_mod.V_CELL_ORDER
    }
    v_cell_idxs["V:S2_global"] = np.asarray([it["idx"] for it in v_items if it["cell"] == "V:S2_scope_contrast" and it["subtag"].startswith("global_")], dtype=np.int64)
    v_cell_idxs["V:S2_no_global"] = np.asarray([it["idx"] for it in v_items if it["cell"] == "V:S2_scope_contrast" and it["subtag"].startswith("no_global_")], dtype=np.int64)
    v_cell_idxs["V:S1_nested"] = np.asarray([it["idx"] for it in v_items if it["cell"] == "V:S1_scope_shapes" and it["subtag"].startswith("nested_")], dtype=np.int64)
    v_cell_idxs["V:S1_loop"] = np.asarray([it["idx"] for it in v_items if it["cell"] == "V:S1_scope_shapes" and it["subtag"].startswith("loop_")], dtype=np.int64)
    v_cell_idxs["V:T1_T2_pooled"] = np.concatenate([v_cell_idxs["V:T1_table_near"], v_cell_idxs["V:T2_table_markdown"]])
    v_cell_idxs["V:TKV_4_pooled"] = np.concatenate([v_cell_idxs[c] for c in abv_mod.V_TKV_4])
    v_cell_idxs["V:ALL_7_pooled"] = np.arange(len(v_items), dtype=np.int64)
    v_ref_slice_keys = list(abv_mod.V_CELL_ORDER) + ["V:S2_global", "V:S2_no_global", "V:S1_nested", "V:S1_loop", "V:TKV_4_pooled", "V:ALL_7_pooled"]
    for fm in ("primary", "raw"):
        for sk in v_ref_slice_keys:
            ix = v_cell_idxs[sk]
            obs_u = float((unt_v[fm]["top1"][ix] == v_ans_arr[ix]).mean())
            ref_u = float(iv_ref["untouched"][fm][sk]["acc_top1"])
            assert abs(obs_u - ref_u) <= 1e-6, ("ItemV unt parity", fm, sk, obs_u, ref_u)
            obs_u6 = float(np.mean([(u6b_v[s][fm]["top1"][ix] == v_ans_arr[ix]).mean() for s in SEEDS_3]))
            ref_u6 = float(iv_ref["edited_arms"]["UNION6_BROAD"][fm][sk]["top1_boot_pooled"]["edit_mean_unrounded"])
            assert abs(obs_u6 - ref_u6) <= 1e-6, ("ItemV u6b parity", fm, sk, obs_u6, ref_u6)
            for s in SEEDS_3:
                obs_s = float((u6b_v[s][fm]["top1"][ix] == v_ans_arr[ix]).mean())
                ref_s = float(iv_ref["edited_arms"]["UNION6_BROAD"][fm][sk]["top1_boot_pooled"]["per_seed"][f"s{s}"]["edit_acc"])
                assert abs(obs_s - ref_s) <= 1e-6, ("ItemV u6b seed parity", s, fm, sk, obs_s, ref_s)
    print("  [ITEM V BASELINES OK] Exact <=1e-6 parity vs d38dfb45 on all 13 slices x 2 forms (UNTOUCHED + U6B).", flush=True)

    # ==== PHASE 2: Train UNION6_THINKGUARD s101..s103 (OR verify & evaluate frozen 81307d9 deltas) ====
    if not reuse_813:
        dev_ref_raw = old_s2.build_local_dev_ref_cache(lm, W_lm, softcap, kl_dv_raw, PAD_ID, dev, batch_size=4)
        dev_ref_tpl = old_s2.build_local_dev_ref_cache(lm, W_lm, softcap, kl_dv_tpl, PAD_ID, dev, batch_size=4)
    else:
        dev_ref_raw = None
        dev_ref_tpl = None
    cc_0, ref_chat_cache = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, None)
    assert cc_0["replies_sha256"] == chat_rec["chat_cost_50"]["replies_sha256"]

    recs_100: list[dict[str, Any]] = []
    recs_500: list[dict[str, Any]] = []
    delta_paths_100: dict[int, Path] = {}
    delta_paths_500: dict[int, Path] = {}
    tg_preds_pri: dict[int, np.ndarray] = {}
    tg_v: dict[int, dict[str, dict[str, np.ndarray]]] = {}
    delta_shas_100: dict[str, str] = {}
    delta_shas_500: dict[str, str] = {}

    for s in SEEDS_3:
        an = f"{GROUP_NAME}_s{s}"
        rng_seed = int(v0935.SEED_TRAIN_BASE_BROAD + s)
        dp100 = out_dir / f"delta_{an}_step100.pt"
        dp500 = out_dir / f"delta_{an}.pt"
        delta_paths_100[s] = dp100
        delta_paths_500[s] = dp500

        if reuse_813:
            assert old_s2.sha256_file(dp100) == FROZEN_81307D9_DELTA100_SHAS[s]
            assert old_s2.sha256_file(dp500) == FROZEN_81307D9_DELTA500_SHAS[s]
            itm_mod.assert_q_row_only(dp100, UNION6, EXPECTED_N_PARAMS)
            itm_mod.assert_q_row_only(dp500, UNION6, EXPECTED_N_PARAMS)
            ev_p = out_dir / f"eval_{an}.json"
            pp500 = out_dir / f"preds_{an}_pri.npy"
            assert old_s2.sha256_file(ev_p) == FROZEN_81307D9_EVAL500_SHAS[s]
            assert old_s2.sha256_file(pp500) == FROZEN_81307D9_PREDS_SHAS[s]
            ck100 = torch.load(dp100, map_location="cpu", weights_only=True)
            tm100 = json.loads(str(ck100["meta_json"]))
            del ck100
            dsha100 = FROZEN_81307D9_DELTA100_SHAS[s]
            dsha500 = FROZEN_81307D9_DELTA500_SHAS[s]
            delta_shas_100[f"s{s}"] = dsha100
            delta_shas_500[f"s{s}"] = dsha500

            # Step-100 forward eval on frozen 81307d9 delta
            old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dp100)
            assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(UNION6))["untargeted_q_o_and_donor_k_exact_match"] is True
            t1p_100, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, pri_ids, PAD_ID, all_cls, batch_size=32)
            t1r_100, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, raw_ids, PAD_ID, all_cls, batch_size=32)
            t1q_100, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, qn_ids, PAD_ID, all_cls, batch_size=32)
            wb_100 = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_bos, 64))
            wr_100 = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_raw, 64))
            old_s2.restore_q_weights_any_hd(lm, orig_snap)
            sc_p100, sc_r100, sc_q100 = _sum_st(t1p_100), _sum_st(t1r_100), _sum_st(t1q_100)
            recs_100.append({
                "seed": s, "step": EARLY_STEP, "delta_l2": tm100["delta_l2"],
                "fisher_pen_all": tm100["final_fisher_pen_all"],
                "d_wt2_bos_nll": round(wb_100 - u_wt2_bos, 6),
                "d_wt2_raw_nll": round(wr_100 - u_wt2_raw, 6),
                "forms": {"primary": sc_p100, "raw": sc_r100, "q_near": sc_q100},
            })

            # Step-500: load frozen 81307d9 eval JSON + preds .npy, and evaluate report-only Item V live!
            rec500 = json.loads(ev_p.read_text(encoding="utf-8"))
            assert rec500["delta_sha256"] == dsha500
            recs_500.append(rec500)
            tg_preds_pri[s] = np.load(pp500).astype(np.int64)
            assert tg_preds_pri[s].shape == ans_arr.shape
            old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dp500)
            assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(UNION6))["untargeted_q_o_and_donor_k_exact_match"] is True
            tg_v[s] = _eval_v_arm()
            old_s2.restore_q_weights_any_hd(lm, orig_snap)
            a5 = v0935.compute_aggregates(rec500["forms"]["primary"])
            print(
                f"  [REUSE500 {an}] SHA={dsha500[:12]} W8={a5['WEAK_8']:.4f} "
                f"acB={rec500['forms']['primary']['c2:alias_chain:B']['acc']:.4f} "
                f"v_all7={float((tg_v[s]['primary']['top1'] == v_ans_arr).mean()):.4f}",
                flush=True,
            )
            continue

        print(f"\n=== [TRAIN {an}] BROAD_9600 non-thinking rng={rng_seed} mu={FROZEN_MU} (SUMMED over 6 heads) ===", flush=True)
        tm100, tm500 = fu_mod.train_one_kfac_delta_general(
            an, GROUP_NAME, s, UNION6, EXPECTED_N_PARAMS, tr_ids, tr_ans,
            A_mix_cpu, G_mix_cpu, FROZEN_MU, FROZEN_STEPS, EARLY_STEP,
            lm, W_lm, sc_val, orig_snap, dp100, dp500, rng_seed, dev,
        )
        itm_mod.assert_q_row_only(dp100, UNION6, EXPECTED_N_PARAMS)
        itm_mod.assert_q_row_only(dp500, UNION6, EXPECTED_N_PARAMS)
        dsha100 = old_s2.sha256_file(dp100)
        dsha500 = old_s2.sha256_file(dp500)
        delta_shas_100[f"s{s}"] = dsha100
        delta_shas_500[f"s{s}"] = dsha500
        assert torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cudnn.allow_tf32 is False

        # Step-100 eval
        old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dp100)
        assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(UNION6))["untargeted_q_o_and_donor_k_exact_match"] is True
        t1p_100, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, pri_ids, PAD_ID, all_cls, batch_size=32)
        t1r_100, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, raw_ids, PAD_ID, all_cls, batch_size=32)
        t1q_100, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, qn_ids, PAD_ID, all_cls, batch_size=32)
        wb_100 = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_bos, 64))
        wr_100 = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_raw, 64))
        old_s2.restore_q_weights_any_hd(lm, orig_snap)
        sc_p100, sc_r100, sc_q100 = _sum_st(t1p_100), _sum_st(t1r_100), _sum_st(t1q_100)
        a100 = v0935.compute_aggregates(sc_p100)
        recs_100.append({
            "seed": s, "step": EARLY_STEP, "delta_l2": tm100["delta_l2"],
            "fisher_pen_all": tm100["final_fisher_pen_all"],
            "d_wt2_bos_nll": round(wb_100 - u_wt2_bos, 6),
            "d_wt2_raw_nll": round(wr_100 - u_wt2_raw, 6),
            "forms": {"primary": sc_p100, "raw": sc_r100, "q_near": sc_q100},
        })
        print(
            f"  [EVAL100 {an}] W8={a100['WEAK_8']:.4f} tbl2={0.5*(sc_p100[TABLE_2_CELLS[0]]['acc']+sc_p100[TABLE_2_CELLS[1]]['acc']):.3f} "
            f"acB={sc_p100['c2:alias_chain:B']['acc']:.3f} dWTb={wb_100 - u_wt2_bos:+.6f} dWTr={wr_100 - u_wt2_raw:+.6f}",
            flush=True,
        )

        # Full step-500 4-form eval + E2 + G1h + WT2 (with & without BOS) + devKL + legacy bf16 chat50
        ai = old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dp500)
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
            at = np.asarray(ed["ans_tids"], dtype=np.int64)
            ct = np.asarray(ed["comp_tids"], dtype=np.int64)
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
        # 17:11 PT optional report-only Item V eval (primary + raw)
        tg_v[s] = _eval_v_arm()
        old_s2.restore_q_weights_any_hd(lm, orig_snap)

        tg_preds_pri[s] = t1_p.astype(np.int64)
        pp500 = out_dir / f"preds_{an}_pri.npy"
        np.save(out_dir / f"preds_{an}_pri.tmp.npy", t1_p.astype(np.uint32))
        os.replace(out_dir / f"preds_{an}_pri.tmp.npy", pp500)

        rec500 = {
            "schema_version": EVAL_SCHEMA_VERSION, "arm": an, "group": GROUP_NAME, "seed": s, "step": FROZEN_STEPS,
            "heads": [f"L{l}H{h}" for l, h in UNION6], "delta_l2": tm500["delta_l2"], "delta_sha256": dsha500,
            "train_meta": tm500, "apply_info": ai, "invariance": iv,
            "wt2_bos_nll": round(w_bos, 6), "d_wt2_bos_nll": round(w_bos - u_wt2_bos, 6),
            "wt2_raw_nll": round(w_raw, 6), "d_wt2_raw_nll": round(w_raw - u_wt2_raw, 6),
            "dev_kl_raw_bos": round(dk_r, 6), "dev_kl_template": round(dk_t, 6),
            "chat_cost_50": cc_r_leg,
            "free_replies_sha256": fre_sha, "e2_tables": e2_r, "g1h_primary": g1h_r,
            "forms": {"primary": sc_p, "raw": sc_r, "free": sc_f, "q_near": sc_q},
        }
        _assert_no_privacy_leak(json.dumps(rec500, allow_nan=False), f"eval_{an}")
        old_s2.atomic_write_json(out_dir / f"eval_{an}.json", rec500)
        recs_500.append(rec500)
        a5 = v0935.compute_aggregates(sc_p)
        print(
            f"  [EVAL500 {an}] W8={a5['WEAK_8']:.4f} tbl2={0.5*(sc_p[TABLE_2_CELLS[0]]['acc']+sc_p[TABLE_2_CELLS[1]]['acc']):.4f} "
            f"sV1={sc_p['scope_V1:py_nocmt']['acc']:.4f} acA={sc_p['c2:alias_chain:A']['acc']:.4f} "
            f"acB={sc_p['c2:alias_chain:B']['acc']:.4f} fabB(tr)={sc_p['c2:func_arg_binding:B']['acc']:.4f} "
            f"v_all7={float((tg_v[s]['primary']['top1'] == v_ans_arr).mean()):.4f} "
            f"dWTb={w_bos - u_wt2_bos:+.6f} dWTr={w_raw - u_wt2_raw:+.6f}",
            flush=True,
        )

    del dev_ref_raw, dev_ref_tpl, A_mix_cpu, G_mix_cpu, tr_ids, tr_ans, wt2_bos, wt2_raw, pri_ids, raw_ids, free_ids, qn_ids, v_pri_ids, v_raw_ids, _eval_v_arm
    gc.collect()
    torch.cuda.empty_cache()

    # ==== PHASE 3: IEEE fp32 L15-tail chat50 KL + id48 (89851fa protocol) ====
    print(f"\n[PHASE 3] Evaluating IEEE fp32 L15-tail chat50 KL + id48 (allow_tf32=False)...", flush=True)
    fp32_ctx = c50_mod.build_chat50_fp32_context(
        model, lm, W_lm, sc_val, gtok, chat50_ids, ref_chat_cache,
        TOUCHED_LAYERS, START_LAYER, dev, batch_size=10,
    )
    fp32_meta = dict(fp32_ctx["meta"])
    z_c50 = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, {}, dev, scale=0.0)
    assert z_c50["mean_kl_first32_full_vocab"] == 0.0 and z_c50["frac_identical_tok_seq_48"] == 1.0
    dq_u6_101, _, _ = d0_mod.load_delta_dq(u6b_delta_paths[101])
    u6_c50_chk = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, dq_u6_101, dev, scale=1.0)
    del dq_u6_101
    u6_c50_diff = abs(float(u6_c50_chk["mean_kl_first32_full_vocab"]) - EXPECTED_U6B_CHAT50_S101_KL)
    assert u6_c50_diff <= 1e-11, f"U6B s101 chat50 fp32 parity failed: {u6_c50_chk['mean_kl_first32_full_vocab']} vs {EXPECTED_U6B_CHAT50_S101_KL}"

    dq_101_100, _, _ = d0_mod.load_delta_dq(delta_paths_100[101])
    fp32_s101_100 = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, dq_101_100, dev, scale=1.0)
    del dq_101_100
    fp32_500_by_seed: dict[str, Any] = {}
    for s in SEEDS_3:
        dqs, _, _ = d0_mod.load_delta_dq(delta_paths_500[s])
        fp32_500_by_seed[f"s{s}"] = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, dqs, dev, scale=1.0)
        del dqs
    c50_mod.release_chat50_fp32_context(fp32_ctx)
    del fp32_ctx, ref_chat_cache, chat50_ids
    gc.collect()
    torch.cuda.empty_cache()
    # c50_mod.build_chat50_fp32_context calls model.to("cpu"); restore full model + tied W_lm to dev before Phase 4!
    model.to(dev)
    W_lm = lm_head.weight.detach()
    assert torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cudnn.allow_tf32 is False
    assert next(model.parameters()).device == dev and lm_head.weight.device == dev
    assert lm.embed_tokens.weight.device == dev and lm.norm.weight.device == dev
    assert all(lm.layers[li].self_attn.q_proj.weight.device == dev for li in TOUCHED_LAYERS)

    fp32_kls = [float(fp32_500_by_seed[f"s{s}"]["mean_kl_first32_full_vocab"]) for s in SEEDS_3]
    fp32_kls_r = [float(fp32_500_by_seed[f"s{s}"]["mean_kl_first32_fp32ref_full_vocab"]) for s in SEEDS_3]
    fp32_id48s = [float(fp32_500_by_seed[f"s{s}"]["frac_identical_tok_seq_48"]) for s in SEEDS_3]
    fp32_id32s = [float(fp32_500_by_seed[f"s{s}"]["frac_identical_tok_seq_32"]) for s in SEEDS_3]
    tg_chat50_mean = float(np.mean(fp32_kls))
    print(f"  [FP32 CHAT50 OK] TG mean={tg_chat50_mean:.4e} ({tg_chat50_mean / EXPECTED_U6B_CHAT50_MEAN_KL:.4f}x U6B) id48={fp32_id48s}", flush=True)

    # ==== PHASE 4: Item T HumanEval Protocol (a) & (b) — UNTOUCHED, U6B s101..103 (parity), TG s101..103 ====
    def _run_and_score_he(tag: str, unt_ref_parsed: list[dict[str, Any]] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
        tg0 = time.time()
        raw_gen = t_mod.batch_greedy_generate(model, he_prompt_ids, MAX_NEW_TOKENS, HE_GEN_BS, dev, tag=tag)
        parsed = [t_mod.parse_thinking_trace(g, MAX_NEW_TOKENS) for g in raw_gen]
        del raw_gen
        ans_texts = [gtok.decode(p["answer_ids"], skip_special_tokens=True) for p in parsed]
        sc_res = t_mod.score_humaneval_items(
            he_rows,
            [p["has_closing_delim"] for p in parsed],
            [p["answer_hit_cap"] for p in parsed],
            ans_texts,
            workers=4,
        )
        del ans_texts
        ts_res = t_mod.summarize_traces(parsed, unt_ref_parsed)
        print(
            f"  [HE {tag:22s}] ok={sc_res['n_ok']}/164 ({sc_res['n_ok']/164:.4f}) "
            f"clean={ts_res['clean_termination_count']} trunc={ts_res['truncation_count']} "
            f"ahc={ts_res['answer_hit_cap_count']} tlen={ts_res['thought_len_all']['mean']:.1f} "
            f"sha={ts_res['content_ids_sha256'][:12]} ({time.time() - tg0:.1f}s)",
            flush=True,
        )
        return parsed, sc_res, ts_res

    print("\n[PHASE 4] Item T HumanEval (164, enable_thinking=True, greedy, max_new=2048, bwrap sandbox)...", flush=True)
    assert next(model.parameters()).device == dev and lm_head.weight.device == dev, "Phase 4 model not on GPU!"
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, [])["untargeted_q_o_and_donor_k_exact_match"] is True
    unt_he_parsed, unt_he_sc, unt_he_ts = _run_and_score_he("UNTOUCHED", None)
    assert unt_he_ts["content_ids_sha256"] == EXPECTED_ITEM_T_UNT_HE_SHA, (
        unt_he_ts["content_ids_sha256"], EXPECTED_ITEM_T_UNT_HE_SHA,
    )
    assert (
        unt_he_sc["n_ok"] == EXPECTED_ITEM_T_UNT_HE_OK
        and unt_he_ts["clean_termination_count"] == EXPECTED_ITEM_T_UNT_HE_CLEAN
        and unt_he_ts["truncation_count"] == EXPECTED_ITEM_T_UNT_HE_TRUNC
    )

    u6b_he_sc: dict[int, dict[str, Any]] = {}
    u6b_he_ts: dict[int, dict[str, Any]] = {}
    u6b_he_tlen: dict[int, np.ndarray] = {}
    u6b_he_clean: dict[int, np.ndarray] = {}
    u6b_he_trunc: dict[int, np.ndarray] = {}
    u6b_he_ahc: dict[int, np.ndarray] = {}
    for s in SEEDS_3:
        old_s2.apply_gemma_delta_any_hd(lm, orig_snap, u6b_delta_paths[s])
        assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(UNION6))["untargeted_q_o_and_donor_k_exact_match"] is True
        ps, sc_r, ts_r = _run_and_score_he(f"UNION6_BROAD_s{s}", unt_he_parsed)
        old_s2.restore_q_weights_any_hd(lm, orig_snap)
        assert ts_r["content_ids_sha256"] == EXPECTED_ITEM_T_U6B_HE_SHAS[s], (s, ts_r["content_ids_sha256"])
        assert sc_r["n_ok"] == EXPECTED_ITEM_T_U6B_HE_OK[s]
        assert ts_r["clean_termination_count"] == EXPECTED_ITEM_T_U6B_HE_CLEAN[s]
        assert ts_r["truncation_count"] == EXPECTED_ITEM_T_U6B_HE_TRUNC[s]
        u6b_he_sc[s] = sc_r
        u6b_he_ts[s] = ts_r
        u6b_he_tlen[s] = np.asarray([len(p["thought_ids"]) for p in ps], dtype=np.int64)
        u6b_he_clean[s] = np.asarray([1 if p["clean_termination"] else 0 for p in ps], dtype=np.int64)
        u6b_he_trunc[s] = np.asarray([1 if p["truncated"] else 0 for p in ps], dtype=np.int64)
        u6b_he_ahc[s] = np.asarray([1 if p["answer_hit_cap"] else 0 for p in ps], dtype=np.int64)
        del ps

    tg_he_sc: dict[int, dict[str, Any]] = {}
    tg_he_ts: dict[int, dict[str, Any]] = {}
    tg_he_tlen: dict[int, np.ndarray] = {}
    tg_he_clean: dict[int, np.ndarray] = {}
    tg_he_trunc: dict[int, np.ndarray] = {}
    tg_he_ahc: dict[int, np.ndarray] = {}
    for s in SEEDS_3:
        old_s2.apply_gemma_delta_any_hd(lm, orig_snap, delta_paths_500[s])
        assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(UNION6))["untargeted_q_o_and_donor_k_exact_match"] is True
        ps, sc_r, ts_r = _run_and_score_he(f"THINKGUARD_s{s}", unt_he_parsed)
        old_s2.restore_q_weights_any_hd(lm, orig_snap)
        if reuse_813:
            assert ts_r["content_ids_sha256"].startswith(FROZEN_81307D9_HE_SHA_PREFIXES[s]), (s, ts_r["content_ids_sha256"])
        tg_he_sc[s] = sc_r
        tg_he_ts[s] = ts_r
        tg_he_tlen[s] = np.asarray([len(p["thought_ids"]) for p in ps], dtype=np.int64)
        tg_he_clean[s] = np.asarray([1 if p["clean_termination"] else 0 for p in ps], dtype=np.int64)
        tg_he_trunc[s] = np.asarray([1 if p["truncated"] else 0 for p in ps], dtype=np.int64)
        tg_he_ahc[s] = np.asarray([1 if p["answer_hit_cap"] else 0 for p in ps], dtype=np.int64)
        del ps

    # ==== PHASE 5: Item T HumanEval Part (d) — teacher-forced IEEE fp32 KL on untouched traces ====
    print("\n[PHASE 5] Item T HumanEval Part (d) teacher-forced IEEE fp32 KL (all 6 deltas: U6B + THINKGUARD)...", flush=True)
    gp_mod.set_gemma_attn_impl(model, "eager")
    assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, [])["untargeted_q_o_and_donor_k_exact_match"] is True
    W_f32_cpu = W_lm.detach().to(dtype=torch.float32, device="cpu").clone()
    layers_f32, norm_f32, orig_q_f32 = t_mod.build_fp32_tail_on_cpu(lm, START_LAYER)
    # Move bf16 tail (and untied lm_head, if not tied to embed_tokens) to CPU so only prefix OR fp32 tail is on GPU
    for li in range(START_LAYER, int(lm.config.num_hidden_layers)):
        lm.layers[li].to("cpu")
    lm.norm.to("cpu")
    if lm_head.weight is not lm.embed_tokens.weight:
        lm_head.to("cpu")
    del W_lm, orig_snap
    gc.collect()
    torch.cuda.empty_cache()

    kl_deltas: dict[tuple[str, int], dict[tuple[int, int], Any]] = {}
    for s in SEEDS_3:
        du, _, _ = d0_mod.load_delta_dq(u6b_delta_paths[s])
        dt, _, _ = d0_mod.load_delta_dq(delta_paths_500[s])
        kl_deltas[("UNION6_BROAD", s)] = du
        kl_deltas[(GROUP_NAME, s)] = dt
    del du, dt

    kl_t, kl_a, t_toks, a_toks, closed_arr, kl_parity, peak_tail_mb = compute_he_fp32_kl_per_item(
        lm, layers_f32, norm_f32, W_f32_cpu, orig_q_f32, sc_val, he_prompt_ids, unt_he_parsed, kl_deltas, dev,
    )
    assert (
        int(t_toks.sum()) == EXPECTED_ITEM_T_THOUGHT_TOKENS
        and int(a_toks.sum()) == EXPECTED_ITEM_T_ANSWER_TOKENS
        and int(closed_arr.sum()) == EXPECTED_ITEM_T_CLOSED_ITEMS
    )

    # Verify exact Part (d) KL parity of UNION6_BROAD s101..s103 vs Item T report (bc6ddb6f...)
    u6b_kl_parity_diffs: dict[str, dict[str, float]] = {}
    for s in SEEDS_3:
        mt = float(kl_t[("UNION6_BROAD", s)].sum()) / float(t_toks.sum())
        ma = float(kl_a[("UNION6_BROAD", s)].sum()) / float(a_toks.sum())
        dt_abs = abs(mt - EXPECTED_ITEM_T_U6B_THOUGHT_KL_SEEDS[s])
        da_abs = abs(ma - EXPECTED_ITEM_T_U6B_ANSWER_KL_SEEDS[s])
        assert dt_abs <= 1e-10 and da_abs <= 1e-10, (s, mt, EXPECTED_ITEM_T_U6B_THOUGHT_KL_SEEDS[s], ma, EXPECTED_ITEM_T_U6B_ANSWER_KL_SEEDS[s])
        u6b_kl_parity_diffs[f"s{s}"] = {"thought_abs_diff": float(f"{dt_abs:.3e}"), "answer_abs_diff": float(f"{da_abs:.3e}")}

    # Unload ALL GPU memory & assert < 128 MB residual VRAM
    del kl_deltas, layers_f32, norm_f32, W_f32_cpu, orig_q_f32, lm_head, _norm, _layers, lm, model, softcap
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    resid_mb = round(torch.cuda.memory_allocated(dev) / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB"

    # Verify saved U6B deltas remained read-only untouched
    for s in SEEDS_3:
        assert old_s2.sha256_file(u6b_delta_paths[s]) == EXPECTED_U6B_DELTA_SHAS[s]
        assert old_s2.sha256_file(delta_paths_500[s]) == delta_shas_500[f"s{s}"]

    # ==== PHASE 6: Summaries, paired bootstraps, labels & referee scorecard ====
    unt_aggs = {fm: v0935.compute_aggregates(chat_rec["forms"][fm]) for fm in ("primary", "q_near", "raw", "free")}
    gs500 = fu_mod.summarize_group_any_n(GROUP_NAME, UNION6, recs_500, unt_aggs, u_wt2_bos, u_wt2_raw)
    gs500["mix"] = "BROAD_9600"
    gs500["chat_cost_50_legacy_bf16_note"] = "Legacy bf16 chat_cost_50_mean is RETIRED below 1e-3 (89851fa); use chat50_fp32_l15_tail_primary."
    cb500 = v0935.evaluate_cost_bars(
        unt_pri, [r["forms"]["primary"] for r in recs_500], [float(r["d_wt2_bos_nll"]) for r in recs_500], u_wt2_bos,
    )
    cb500["entity_in_box_B_caveat_1624pt"] = (
        "c2:entity_in_box:B (untouched 0.03125) cannot detect damage (uninformative below 0.05 bar)."
    )

    out100_f: dict[str, Any] = {}
    for fm in ("primary", "raw", "q_near"):
        w8s = [v0935.compute_aggregates(r["forms"][fm])["WEAK_8"] for r in recs_100]
        t2s = [0.5 * (r["forms"][fm][TABLE_2_CELLS[0]]["acc"] + r["forms"][fm][TABLE_2_CELLS[1]]["acc"]) for r in recs_100]
        out100_f[fm] = {
            "WEAK_8": {"mean": round(float(np.mean(w8s)), 5), "seeds": [round(float(x), 5) for x in w8s]},
            "table_rows_2": {"mean": round(float(np.mean(t2s)), 5), "seeds": [round(float(x), 5) for x in t2s]},
        }
    sum100 = {
        "step": EARLY_STEP,
        "delta_l2_mean": round(float(np.mean([r["delta_l2"] for r in recs_100])), 5),
        "dWT2_with_BOS_mean": round(float(np.mean([r["d_wt2_bos_nll"] for r in recs_100])), 6),
        "dWT2_without_BOS_mean": round(float(np.mean([r["d_wt2_raw_nll"] for r in recs_100])), 6),
        "s101_fp32_chat50_kl": float(fp32_s101_100["mean_kl_first32_full_vocab"]),
        "s101_fp32_id48": float(fp32_s101_100["frac_identical_tok_seq_48"]),
        "aggregates": out100_f,
    }

    # Synthetic paired bootstraps (exact integer sums + >1e-12 standing rule)
    rng_sy = np.random.default_rng(SEED_U_SYNTH_BOOT)
    w8_ix = np.concatenate([np.asarray(slice_indices[c], dtype=np.int64) for c in v0935.WEAK_8_CELLS])
    tbl_ix = np.concatenate([np.asarray(slice_indices[c], dtype=np.int64) for c in TABLE_2_CELLS])
    synth_boot_vs_unt: dict[str, Any] = {}
    synth_boot_vs_u6b: dict[str, Any] = {}
    for lbl, ix in (
        ("WEAK_8_pooled_1280", w8_ix),
        ("table_rows_2_pooled_320", tbl_ix),
        ("scope_V1:py_nocmt", np.asarray(slice_indices["scope_V1:py_nocmt"], dtype=np.int64)),
        ("c2:alias_chain:A", np.asarray(slice_indices["c2:alias_chain:A"], dtype=np.int64)),
        ("c2:alias_chain:B", np.asarray(slice_indices["c2:alias_chain:B"], dtype=np.int64)),
        ("c2:func_arg_binding:A", np.asarray(slice_indices["c2:func_arg_binding:A"], dtype=np.int64)),
        ("c2:func_arg_binding:B", np.asarray(slice_indices["c2:func_arg_binding:B"], dtype=np.int64)),
    ):
        u_ok = (t1_p0[ix] == ans_arr[ix]).astype(np.int64)
        tg_ok = {s: (tg_preds_pri[s][ix] == ans_arr[ix]).astype(np.int64) for s in SEEDS_3}
        u6_ok = {s: (u6b_preds_pri[s][ix] == ans_arr[ix]).astype(np.int64) for s in SEEDS_3}
        synth_boot_vs_unt[lbl] = paired_binary_boot_exact({s: u_ok for s in SEEDS_3}, tg_ok, rng_sy)
        synth_boot_vs_u6b[lbl] = paired_binary_boot_exact(u6_ok, tg_ok, rng_sy)

    ac_7class: dict[str, Any] = {}
    for fm in ("A", "B"):
        cn = f"c2:alias_chain:{fm}"
        ix = np.asarray(slice_indices[cn], dtype=np.int64)
        pm = [s4_mod.parse_alias_chain(raw_prompts[i], fm, str(records[i]["ans_str"]), str(records[i]["comp_str"])) for i in ix]
        ac_7class[cn] = {
            "note_1624pt": "alias_chain:A carries a hint comment." if fm == "A" else "alias_chain:B is the cleanest held-out cell (no hint line, 0.000 8-gram overlap).",
            "untouched": s4_mod.classify_alias_chain_7class(t1_p0[ix], pm, tid_to_digit),
            "pooled": s4_mod.classify_alias_chain_7class(np.concatenate([tg_preds_pri[s][ix] for s in SEEDS_3]), pm * 3, tid_to_digit),
        }

    # Exact unrounded 3-seed WEAK-8 primary mean (assert equal 160-item cells so micro == macro)
    assert len(v0935.WEAK_8_CELLS) == 8 and all(len(slice_indices[c]) == 160 for c in v0935.WEAK_8_CELLS)
    assert w8_ix.size == 1280
    tg_w8_exact = float(sum(int((tg_preds_pri[s][w8_ix] == ans_arr[w8_ix]).sum()) for s in SEEDS_3)) / float(3 * w8_ix.size)
    tg_acb_exact = float(
        sum(int((tg_preds_pri[s][slice_indices["c2:alias_chain:B"]] == ans_arr[slice_indices["c2:alias_chain:B"]]).sum()) for s in SEEDS_3)
    ) / float(3 * len(slice_indices["c2:alias_chain:B"]))

    # 17:11 PT Optional Add-on #3: Item V report-only summary (primary + raw, full-vocab top-1 + d10 companion, NO labels)
    v_all_slice_keys = list(abv_mod.V_CELL_ORDER) + [
        "V:S2_global", "V:S2_no_global", "V:S1_nested", "V:S1_loop", "V:T1_T2_pooled", "V:TKV_4_pooled", "V:ALL_7_pooled",
    ]
    item_v_summary: dict[str, Any] = {
        "report_only_no_label": True,
        "authority_note": "Optional referee suggestion in AUTHOR'S NOTE 2026-12-08 17:06/17:11 PT (report-only, NO Item V label scored for Item U).",
        "prompts_sha256": v_prompts_sha,
        "answers_sha256": v_answers_sha,
        "parity_vs_d38dfb45_max_tol": 1e-6,
        "boot_rng_note": f"Continued from SEED_U_SYNTH_BOOT={SEED_U_SYNTH_BOOT} stream after synthetic bootstraps ({N_BOOT} reps).",
        "forms": {},
    }
    for fm in ("primary", "raw"):
        fm_out: dict[str, Any] = {}
        for sk in v_all_slice_keys:
            ix = v_cell_idxs[sk]
            a_s = v_ans_arr[ix]
            c_s = v_cmp_arr[ix]
            u_t1 = (unt_v[fm]["top1"][ix] == a_s).astype(np.int64)
            u_d10 = (unt_v[fm]["d10_top1"][ix] == a_s).astype(np.int64)
            u6_t1 = {s: (u6b_v[s][fm]["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
            tg_t1 = {s: (tg_v[s][fm]["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
            u6_d10 = {s: (u6b_v[s][fm]["d10_top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
            tg_d10 = {s: (tg_v[s][fm]["d10_top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
            fm_out[sk] = {
                "n": int(ix.size),
                "unt_acc_top1": round(float(u_t1.mean()), 6),
                "unt_acc_d10": round(float(u_d10.mean()), 6),
                "u6b_acc_top1": round(float(np.mean([u6_t1[s].mean() for s in SEEDS_3])), 6),
                "tg_acc_top1": round(float(np.mean([tg_t1[s].mean() for s in SEEDS_3])), 6),
                "tg_acc_d10": round(float(np.mean([tg_d10[s].mean() for s in SEEDS_3])), 6),
                "tg_said_comp_top1": round(float(np.mean([(tg_v[s][fm]["top1"][ix] == c_s).mean() for s in SEEDS_3])), 6),
                "tg_non_digit_rate_mean": round(float(np.mean([np.mean([int(x) not in d10_set for x in tg_v[s][fm]["top1"][ix]]) for s in SEEDS_3])), 6),
                "tg_d10_mass_mean": round(float(np.mean([tg_v[s][fm]["d10_mass"][ix].mean() for s in SEEDS_3])), 6),
                "top1_vs_unt": paired_binary_boot_exact({s: u_t1 for s in SEEDS_3}, tg_t1, rng_sy),
                "top1_vs_u6b": paired_binary_boot_exact(u6_t1, tg_t1, rng_sy),
                "d10_vs_unt": paired_binary_boot_exact({s: u_d10 for s in SEEDS_3}, tg_d10, rng_sy),
                "d10_vs_u6b": paired_binary_boot_exact(u6_d10, tg_d10, rng_sy),
            }
        item_v_summary["forms"][fm] = fm_out
    del unt_v, u6b_v, tg_v, v_items

    # HumanEval paired bootstraps (exact integer sums + >1e-12 standing rule)
    rng_he = np.random.default_rng(SEED_U_HE_BOOT)
    unt_ok_v = np.asarray(unt_he_sc["ok"], dtype=np.int64)
    unt_cln_v = np.asarray([1 if p["clean_termination"] else 0 for p in unt_he_parsed], dtype=np.int64)
    unt_trn_v = np.asarray([1 if p["truncated"] else 0 for p in unt_he_parsed], dtype=np.int64)
    unt_ahc_v = np.asarray([1 if p["answer_hit_cap"] else 0 for p in unt_he_parsed], dtype=np.int64)
    unt_tlen_v = np.asarray([len(p["thought_ids"]) for p in unt_he_parsed], dtype=np.int64)

    tg_ok_m = {s: np.asarray(tg_he_sc[s]["ok"], dtype=np.int64) for s in SEEDS_3}
    u6_ok_m = {s: np.asarray(u6b_he_sc[s]["ok"], dtype=np.int64) for s in SEEDS_3}

    he_vs_unt = {
        "part_a_acc": paired_binary_boot_exact({s: unt_ok_v for s in SEEDS_3}, tg_ok_m, rng_he),
        "part_b_clean_term": paired_binary_boot_exact({s: unt_cln_v for s in SEEDS_3}, tg_he_clean, rng_he),
        "part_b_truncation": paired_binary_boot_exact({s: unt_trn_v for s in SEEDS_3}, tg_he_trunc, rng_he),
        "part_b_answer_hit_cap": paired_binary_boot_exact({s: unt_ahc_v for s in SEEDS_3}, tg_he_ahc, rng_he),
        "part_b_thought_len_all": paired_float_boot({s: unt_tlen_v for s in SEEDS_3}, tg_he_tlen, rng_he),
        "part_b_thought_len_closed_on_unt": paired_float_boot(
            {s: unt_tlen_v[closed_arr == 1] for s in SEEDS_3},
            {s: tg_he_tlen[s][closed_arr == 1] for s in SEEDS_3},
            rng_he,
        ),
    }
    he_vs_u6b = {
        "part_a_acc": paired_binary_boot_exact(u6_ok_m, tg_ok_m, rng_he),
        "part_b_clean_term": paired_binary_boot_exact(u6b_he_clean, tg_he_clean, rng_he),
        "part_b_truncation": paired_binary_boot_exact(u6b_he_trunc, tg_he_trunc, rng_he),
        "part_b_answer_hit_cap": paired_binary_boot_exact(u6b_he_ahc, tg_he_ahc, rng_he),
        "part_b_thought_len_all": paired_float_boot(u6b_he_tlen, tg_he_tlen, rng_he),
        "part_b_thought_len_closed_on_unt": paired_float_boot(
            {s: u6b_he_tlen[s][closed_arr == 1] for s in SEEDS_3},
            {s: tg_he_tlen[s][closed_arr == 1] for s in SEEDS_3},
            rng_he,
        ),
    }

    # Part (d) KL paired bootstraps (TG vs U6B on exact untouched HE traces)
    rng_kl = np.random.default_rng(SEED_U_KL_BOOT)
    kl_thought_boot = paired_kl_boot(
        {s: kl_t[(GROUP_NAME, s)] for s in SEEDS_3},
        {s: kl_t[("UNION6_BROAD", s)] for s in SEEDS_3},
        t_toks, rng_kl,
    )
    kl_answer_boot = paired_kl_boot(
        {s: kl_a[(GROUP_NAME, s)] for s in SEEDS_3},
        {s: kl_a[("UNION6_BROAD", s)] for s in SEEDS_3},
        a_toks, rng_kl,
    )
    kl_thought_closed_boot = paired_kl_boot(
        {s: kl_t[(GROUP_NAME, s)] for s in SEEDS_3},
        {s: kl_t[("UNION6_BROAD", s)] for s in SEEDS_3},
        np.where(closed_arr == 1, t_toks, 0), rng_kl,
    )
    kl_thought_trunc_boot = paired_kl_boot(
        {s: kl_t[(GROUP_NAME, s)] for s in SEEDS_3},
        {s: kl_t[("UNION6_BROAD", s)] for s in SEEDS_3},
        np.where(closed_arr == 0, t_toks, 0), rng_kl,
    )

    tg_t_kl_unr = kl_thought_boot["tg_mean_kl_unrounded"]
    tg_a_kl_unr = kl_answer_boot["tg_mean_kl_unrounded"]
    u6_t_kl_unr = kl_thought_boot["u6b_mean_kl_unrounded"]
    tg_ratio_t_over_c50 = (tg_t_kl_unr / tg_chat50_mean) if tg_chat50_mean > 0.0 else None
    u6_ratio_t_over_c50 = u6_t_kl_unr / EXPECTED_U6B_CHAT50_MEAN_KL

    # Labels & verbatim blind referee scorecard
    labels, referee = classify_item_u_and_score_referee(
        tg_thought_kl=tg_t_kl_unr,
        kl_diff_ci_hi=kl_thought_boot["diff_ci95_hi_unrounded"],
        tg_weak8_pri=tg_w8_exact,
        n_missed_cost_bars=int(cb500["n_missed_cost_bars"]),
        clean_term_diff_ci_hi_vs_unt=he_vs_unt["part_b_clean_term"]["ci95_hi_unrounded"],
        tg_ratio_thought_over_chat50=tg_ratio_t_over_c50,
    )
    # Companion check: pooled 3*n CI for THINKGUARD_TERM_OK
    term_ok_pooled = bool(he_vs_unt["part_b_clean_term"]["pooled_3n_companion"]["ci95_hi_unrounded"] >= -CI_ZERO_EPS)
    labels["THINKGUARD_TERM_OK_pooled_3n_companion"] = term_ok_pooled
    labels["term_ok_clustered_vs_pooled_agree"] = bool(labels["THINKGUARD_TERM_OK"] == term_ok_pooled)

    cos_vs_u6b = compute_shared6_cosines_vs_u6b(delta_paths_500, u6b_delta_paths)

    def _compact_he_seed(sc_r: dict[str, Any], ts_r: dict[str, Any]) -> dict[str, Any]:
        return {
            "n_ok": int(sc_r["n_ok"]),
            "acc": round(int(sc_r["n_ok"]) / 164.0, 6),
            "n_truncated": int(sc_r["n_truncated"]),
            "n_parse_fail": int(sc_r["n_parse_fail"]),
            "n_wrong": int(sc_r["n_wrong"]),
            "source_counts": sc_r["source_counts"],
            "detail_counts": sc_r["detail_counts"],
            "trace_stability": ts_r,
        }

    report = {
        "status": "OK",
        "experiment": "item_u_thinkguard_kfac_retrain",
        "group_name": GROUP_NAME,
        "authority_ref": "AUTHOR'S NOTE 2026-12-08 15:42 PT (Item U) + 17:11 PT controlling add-ons & wording locks",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "open_book_disclaimer": (
            "Exploratory open-book chat-model diagnostic only (0 paper/ diffs; zero raw text stored). "
            "WEAK-8 measures single-pass accuracy on new items of trained task templates; report alias_chain:B beside it. "
            "fab and eib are trained in BROAD_9600 (not held out); entity_in_box:B (untouched 0.03125) cannot detect damage. "
            "Do not describe the untouched model as unable to look up table values (cite Item V T1/T2); do not attribute the "
            "scope_V2 raw-vs-primary gap to chat post-training or head routing."
        ),
        "zero_text_stored": True,
        "q_row_only_deltas_asserted": True,
        "allow_tf32": False,
        "ci_zero_eps_standing_rule": CI_ZERO_EPS,
        "reused_frozen_81307d9_deltas_zero_reroll": reuse_813,
        "reused_81307d9_note": (
            "Zero-reroll completion on exact SHA-pinned 81307d9 K-FAC + 6 deltas + 3 eval JSONs + 3 .npy preds "
            "after fixing the 1-line c50_mod dict-unpack bug at Phase 5 L1118 (0 training steps rerun)."
            if reuse_813 else "Full end-to-end training and evaluation in one invocation."
        ),
        "heads": [f"L{l}H{h}" for l, h in UNION6],
        "n_params": EXPECTED_N_PARAMS,
        "training_recipe": {
            "mix": "BROAD_9600",
            "mix_n": 9600,
            "mix_sha256": EXPECTED_BROAD_MIX_SHA,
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
            "gsm8k_train_sample": SEED_U_GSM8K_TRAIN,
            "think_kfac_mc": SEED_U_THINK_MC,
            "flu_xstruct_kfac_mc_shared": SEED_SH_KFAC_MC,
            "he_boot": SEED_U_HE_BOOT,
            "kl_boot": SEED_U_KL_BOOT,
            "synth_boot": SEED_U_SYNTH_BOOT,
            "n_boot": N_BOOT,
        },
        "upstream_hashes": {
            "eval_chat_alone": EXPECTED_EVAL_CHAT_ALONE_SHA,
            "preds_chat_alone_pri_npy": EXPECTED_PREDS_CHAT_ALONE_PRI_SHA,
            "union6_broad_report": EXPECTED_U6B_REP_SHA,
            "item_t_report": EXPECTED_ITEM_T_REP_SHA,
            "audit_b_and_item_v_report": EXPECTED_ABV_REP_SHA,
            "ext_kfac_ref": EXPECTED_EXT_KFAC_SHA,
            "humaneval_parquet": EXPECTED_HE_SHA,
            "u6b_saved_deltas": {f"s{s}": EXPECTED_U6B_DELTA_SHAS[s] for s in SEEDS_3},
            "u6b_preds_pri_npy": {f"s{s}": EXPECTED_U6B_PREDS_PRI_SHAS[s] for s in SEEDS_3},
        },
        "saved_artifacts": {
            "kfac_mix_basename": kfac_save_p.name,
            "kfac_mix_sha256": kfac_save_sha,
            "deltas_step500_sha256": delta_shas_500,
            "deltas_step100_sha256": delta_shas_100,
        },
        "thinking_curvature_pool": {
            "dataset": gsm_tr_meta,
            "prompt_ids_sha256": gsm_tr_prompts_sha,
            "tokenizer_meta": tok_meta,
            "gen_elapsed_sec": gsm_gen_sec,
            "trace_stability": gsm_trace_summary,
        },
        "kfac_mixture_audit": {
            "normalization": "convex combination of per-component means (NOT raw token counts) in float64 -> symmetric float32",
            "weights": {"xstruct_all_14_cells": W_XS, "thinking_gsm8k_train": W_THINK, "fluency_wt2_plus_chat": W_FLU},
            "token_counts_per_component": {
                "wt2_fisher_pos": fx_counts["n_wt2_pos"],
                "chat_fisher_pos": fx_counts["n_chat_pos"],
                "fluency_total_pos": fx_counts["n_flu_pos"],
                "xstruct_total_pos_14_cells": fx_counts["n_xs_pos"],
                "thinking_thought_plus_close_pos": th_kfac_meta["n_think_pos_total"],
                "thinking_closing_101_tokens": th_kfac_meta["n_closing_101_tokens"],
            },
            "thinking_kfac_meta": th_kfac_meta,
            "parity_vs_frozen_93e324f1": {
                "max_rel_A": float(f"{max_par_a:.3e}"),
                "max_rel_G": float(f"{max_par_g:.3e}"),
                "per_layer_A": {k: float(f"{v:.3e}") for k, v in parity_a.items()},
                "per_head_G": {k: float(f"{v:.3e}") for k, v in parity_g.items()},
            },
            "psd_and_trace_audit": kfac_psd,
        },
        "labels_1542pt": labels,
        "referee_scorecard_1542pt": referee,
        "wt2_baselines": {"with_bos": u_wt2_bos, "without_bos": u_wt2_raw},
        "step_100_summary": sum100,
        "step_500_group_summary": gs500,
        "step_500_weak8_primary_unrounded": tg_w8_exact,
        "step_500_cost_bars": cb500,
        "step_500_alias_chain_7class_primary": ac_7class,
        "step_500_paired_boot_vs_untouched": synth_boot_vs_unt,
        "step_500_paired_boot_vs_union6_broad": synth_boot_vs_u6b,
        "shared6_cosines_vs_union6_broad_f64": cos_vs_u6b,
        "chat50_fp32_l15_tail_primary": {
            "protocol": "common L15 IEEE fp32-tail (allow_tf32=False, exact 89851fa protocol)",
            "parity_checks": {
                "ZERO_CONTROL_kl": 0.0,
                "ZERO_CONTROL_id48": 1.0,
                "U6B_s101_observed": float(u6_c50_chk["mean_kl_first32_full_vocab"]),
                "U6B_s101_expected": EXPECTED_U6B_CHAT50_S101_KL,
                "U6B_s101_abs_diff": float(f"{u6_c50_diff:.3e}"),
            },
            "reference_meta": fp32_meta,
            "step_500_mean_kl_first32_full_vocab": float(f"{tg_chat50_mean:.8e}"),
            "step_500_mean_kl_unrounded": tg_chat50_mean,
            "ratio_vs_union6_broad_chat50": round(tg_chat50_mean / EXPECTED_U6B_CHAT50_MEAN_KL, 6),
            "step_500_kl_seeds": fp32_kls,
            "step_500_mean_kl_fp32ref_full_vocab": float(f"{float(np.mean(fp32_kls_r)):.8e}"),
            "step_500_kl_fp32ref_seeds": fp32_kls_r,
            "step_500_mean_id48_teacher_forced": round(float(np.mean(fp32_id48s)), 5),
            "step_500_id48_seeds": fp32_id48s,
            "step_500_mean_id32_teacher_forced": round(float(np.mean(fp32_id32s)), 5),
            "step_500_per_seed_full": fp32_500_by_seed,
            "step_100_s101": fp32_s101_100,
        },
        "humaneval_thinking_item_t_protocol": {
            "dataset_meta": he_bench_meta["humaneval"],
            "prompt_ids_sha256": he_prompts_sha,
            "max_new_tokens": MAX_NEW_TOKENS,
            "item_t_trace_parity_verified": True,
            "untouched": _compact_he_seed(unt_he_sc, unt_he_ts),
            "union6_broad_repro_per_seed": {f"s{s}": _compact_he_seed(u6b_he_sc[s], u6b_he_ts[s]) for s in SEEDS_3},
            "thinkguard_per_seed": {f"s{s}": _compact_he_seed(tg_he_sc[s], tg_he_ts[s]) for s in SEEDS_3},
            "parts_ab_paired_vs_untouched": he_vs_unt,
            "parts_ab_paired_vs_union6_broad": he_vs_u6b,
            "part_d_fp32_kl_on_untouched_traces": {
                "parity_checks": kl_parity,
                "u6b_parity_vs_item_t_bc6ddb6f": u6b_kl_parity_diffs,
                "peak_fp32_tail_vram_mb": peak_tail_mb,
                "total_thought_tokens": int(t_toks.sum()),
                "total_answer_tokens": int(a_toks.sum()),
                "n_closed_items": int(closed_arr.sum()),
                "thought_kl_paired_tg_vs_u6b": kl_thought_boot,
                "answer_kl_paired_tg_vs_u6b": kl_answer_boot,
                "thought_kl_closed_only_paired": kl_thought_closed_boot,
                "thought_kl_trunc_only_paired": kl_thought_trunc_boot,
                "thinkguard_ratio_thought_over_chat50": round(tg_ratio_t_over_c50, 4) if tg_ratio_t_over_c50 is not None else None,
                "thinkguard_ratio_thought_over_chat50_unrounded": tg_ratio_t_over_c50,
                "union6_broad_ratio_thought_over_chat50": round(u6_ratio_t_over_c50, 4),
                "thinkguard_ratio_thought_over_answer": round(tg_t_kl_unr / tg_a_kl_unr, 4) if tg_a_kl_unr > 0.0 else None,
                "thinkguard_ratio_answer_over_chat50": round(tg_a_kl_unr / tg_chat50_mean, 4) if tg_chat50_mean > 0.0 else None,
            },
        },
        "untouched_table_kv_absent_digit_audit_preds_chat_alone_pri": absent_dig_audit,
        "untouched_table_q_near_last_row_copy_audit": qn_last_row_audit,
        "item_v_report_only_no_label": item_v_summary,
        "reference_union6_broad_b458bca": {
            "weak8_primary": u6b_rep["step_500_group_summary"]["aggregates_by_form"]["primary"]["WEAK_8"]["mean"],
            "alias_chain_B_primary": u6b_rep["step_500_group_summary"]["cell_means_primary"]["c2:alias_chain:B"]["mean"],
            "chat50_fp32_kl": EXPECTED_U6B_CHAT50_MEAN_KL,
            "item_t_he_thought_kl": EXPECTED_ITEM_T_U6B_THOUGHT_KL_EXACT,
            "item_t_he_answer_kl": EXPECTED_ITEM_T_U6B_ANSWER_KL_EXACT,
        },
        "env": {"python": platform.python_version()},
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": round(time.time() - t0, 2),
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }
    rep_str = json.dumps(report, allow_nan=False)
    _assert_no_privacy_leak(rep_str, "item_u_report")
    old_s2.atomic_write_json(rep_path, report)
    rsha = old_s2.sha256_file(rep_path)
    r_c50_str = f"{tg_ratio_t_over_c50:.2f}x" if tg_ratio_t_over_c50 is not None else "n/a"
    r_u6_str = f"{(tg_t_kl_unr / u6_t_kl_unr):.3f}x" if u6_t_kl_unr > 0.0 else "n/a"
    print(
        f"\n[DONE ITEM U] {rep_path.name} ({rep_path.stat().st_size} B, SHA={rsha}) in {report['elapsed_sec']:.1f}s | "
        f"W8={tg_w8_exact:.4f} acB={tg_acb_exact:.4f} (miss={cb500['n_missed_cost_bars']}) | c50_KL={tg_chat50_mean:.4e} | "
        f"HE_tKL={tg_t_kl_unr:.4e} ({r_u6_str} U6B, {r_c50_str} c50) | "
        f"KL_DOWN={labels['THINKGUARD_KL_DOWN']} SKILL={labels['THINKGUARD_SKILL_KEPT']} TERM={labels['THINKGUARD_TERM_OK']} | "
        f"ref={referee['score_str']} | post_vram={resid_mb:.2f} MB",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Item U: thinking-guarded K-FAC retrain of UNION6_BROAD.")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--report-path", default=None)
    ap.add_argument(
        "--reuse-saved-81307d9",
        action="store_true",
        help="Zero-reroll eval completion on exact SHA-pinned 81307d9 K-FAC + step-100/500 deltas (0 training).",
    )
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
