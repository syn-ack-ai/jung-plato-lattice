#!/usr/bin/env python3
"""Item KV14: Frozen-KV (L13/L14) Key-Alignment, Value Readout, Exact-RoPE Q-Row Bilinear Ceiling,
& Live Error/Attention Anatomy on In-Template vs Out-of-Template Tables (forward-only, 0 training).

Exploratory open-book diagnostic on google/gemma-4-E2B-it@4adf15748de9e1a0097b6274cee9c15836c41c37
(TF32 disabled, zero paper/ diffs, zero raw prompt/reply/token text stored).

Guiding Question:
  Gemma 4 E2B layers 15..34 reuse frozen keys and values computed at L13 (sliding, 256-d) and
  L14 (global/full, 512-d). Varied-surface Q-row training (W/W2/W3) lifts hard out-of-template
  tables (V:T1_table_near, V:T2_table_markdown) from ~0.24 to ~0.61 primary / ~0.74 raw, while
  in-template tables reach ~0.87-0.91 and V:T3/V:K1 reach 0.81-0.98.
  Is the ~0.61 primary / ~0.74 raw T1+T2 plateau caused by:
    (H1) a frozen L13-14 K/V geometric ceiling (e.g., L0..L14 failing to carry the digit onto the
         post-digit name/row-end token on T1, or non-separable K on T2), OR
    (H2) cross-format / chat-wrapper query mis-aiming while the Form is already cleanly present in
         frozen L13-14 K/V?

Causal Binding-Site Discipline:
  Because L0..L14 is strictly causal (left-to-right), on V:T1_table_near ("R5 | <dv> | <nm>") the
  digit token precedes the agent name and CANNOT causally encode entity ownership. Therefore, every
  row is tracked at BOTH:
    (i)  pos_val     (exact value-column digit token),
    (ii) pos_row_end (last content token of the row — AFTER both name and digit on ALL 5 formats!),
    (iii) full row token span [row_tok_start .. row_tok_end] (for Part C attention mass).

Measurements across 5 table/kv formats x 2 prompt forms (primary & raw; 960 x 2 = 1,920 items):
  Formats:
    - table_rows_2 (320 items: s3a:table_rows_not_recent + s3a:table_rows_recent)
    - V:T1_table_near (160 items: value-before-name + R1..R7 numeric row labels)
    - V:T2_table_markdown (160 items: markdown 8-10 rows + #1..#10 numeric row labels)
    - V:T3_table_csv (160 items: CSV + rec_a..rec_g non-numeric row labels)
    - V:K1_kv_set_log (160 items: "set <name> to <d>" log)

  Part A — Exact Error Anatomy (UNTOUCHED, U6B@500, W3@1000, Y_SPEC4@500; 3 seeds each):
    Mutually exclusive 8-way buckets split by all / recent / not_recent, plus censoring-aware
    companion rates (frac_items_with_nonempty_row_idx_only, pred_matches_any_row_idx_digit).

  Part B — Frozen L13/L14 K/V Geometry (untouched model, strictly 5-fold CV, zero leakage):
    - B1 (Value-side Form): 10-way digit readout from frozen L14 V & L13 V at BOTH pos_val AND
      pos_row_end (the decisive causal test on T1: did L0..L14 carry the digit onto the agent token?).
    - B2 (Effective Rank): centered PCA-64 participation ratio & top-8/16/32/64 variance of
      pre-RoPE frozen L14 K & L13 K at value tokens AND row-end tokens per format.
    - B3 (Causally Clean Key Geometry & Subspace-Restricted Orthogonal Procrustes):
      Balanced 3-class occurrence-order readout (comp=1st vs mid=2nd vs gold=3rd; 33.3% chance) on
      pre-RoPE keys at pos_row_end (and pos_val): within-format 5-fold OOF, zero-shot from
      table_rows_2 (strictly OOF on table_rows_2), mean-shift, and subspace-restricted orthogonal
      Procrustes (identity on orthogonal complement, fit on train fold only), PLUS within-item
      entity-binding cosine cos(K_gold, K_mid) vs cos(K_gold, K_other).
    - B4 (Exact Gemma-4 Single-Head Q-Row Bilinear Routing Ceiling):
      Fit a single Gemma-4 Q-row head W_q reading untouched normalized query residual h_L24_norm
      (1536 -> 512, frozen sa.q_norm.weight + exact eps + exact partial RoPE + scaling -> L14 K) and
      h_L18_norm (1536 -> 256, frozen sa.q_norm.weight + exact RoPE + scaling -> L13 K), cosine LR
      1e-2 -> 1e-4, strictly 5-fold CV + zero-shot from table_rows_2 + LOFO across 3 candidate sets:
        (a) pos_val tokens only,
        (b) pos_row_end tokens only (causally valid on ALL 5 formats including T1!),
        (c) pos_val U pos_row_end U pos_row_idx_digits (realistic full-candidate pool; gold = pos_val or pos_row_end),
      plus a pretrained-delta companion (W_q0 + dW from untouched L24H7 / L18H7 with L2 decay on dW).

  Part C — Live Attention Anatomy of Actual Trained Heads (UNTOUCHED, U6B@500, W3@1000, Y_SPEC4@500):
    Exact Gemma-4 softmax attention mass at the answer position for UNION6 + SPEC4 heads
    (L15H1, L18H7, L20H3, L24H7, L24H3, L27H7, L29H1, L29H5), split all / recent / not_recent,
    tracking BOTH digit-token mass (p_gold_val, p_mid_val, p_comp_val, p_other_last_val, p_other_rest_val,
    p_row_idx_digits) AND row-end / non-val gold-row mass (p_gold_row_end, p_gold_row_full, p_other_last_row_full).

Hardware & safety:
  300 W cap (refuse GPU work if > 300 W), 2 s watchdog, TF32 off, zero_text_stored = True,
  Q-row-only assert on all 9 loaded deltas, 0 paper/ diffs, privacy firewall enforced.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import re
import sys
import time
from collections import UserDict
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
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_m_swap3_spec4_cuda as itm_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w_varied_surface_cuda as iw_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w3_bigchat_kfac_cuda as w3_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w3s_small_dolly64_kfac_cuda as w3s_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_x_head_ablation_and_p1_cuda as ix_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testb_replay_fisher_cuda as tb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testd_d0_curvature_cuda as d0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
EXPECTED_REV_E2B_IT = "4adf15748de9e1a0097b6274cee9c15836c41c37"
PAD_ID = int(g1_mod.PAD_ID)
START_LAYER = 15
SLIDING_WINDOW = int(tb_mod.SLIDING_WINDOW)
SEEDS_3: tuple[int, int, int] = (101, 102, 103)
UNION6: tuple[tuple[int, int], ...] = iw_mod.UNION6
SPEC4: tuple[tuple[int, int], ...] = iw_mod.SPEC4
ALL_TRACKED_HEADS: tuple[tuple[int, int], ...] = (
    (15, 1),
    (18, 7),
    (20, 3),
    (24, 7),
    (24, 3),
    (27, 7),
    (29, 1),
    (29, 5),
)
ALL_TRACKED_LAYERS: tuple[int, ...] = (15, 18, 20, 24, 27, 29)
EXPECTED_U6_PARAMS = 3_932_160
EXPECTED_SPEC4_PARAMS = 2_359_296
EXPECTED_V_PROMPTS_SHA = iw_mod.EXPECTED_V_PROMPTS_SHA
EXPECTED_V_ANSWERS_SHA = iw_mod.EXPECTED_V_ANSWERS_SHA

# Explicit sequential unused seeds (W3D used 20262916..20262919)
SEED_KV14_VAL_CV = 20262920
SEED_KV14_ROLE_CV = 20262921
SEED_KV14_QCEIL_CV = 20262922
SEED_KV14_QPROBE = 20262923
SEED_KV14_OTHER = 20262924

FORMATS_5: tuple[str, ...] = (
    "table_rows_2",
    "V:T1_table_near",
    "V:T2_table_markdown",
    "V:T3_table_csv",
    "V:K1_kv_set_log",
)

EXPECTED_DELTA_SHAS: dict[str, dict[int, str]] = {
    "U6B@500": dict(iw_mod.EXPECTED_U6B_DELTA_SHAS),
    "W3@1000": dict(w3_mod.FROZEN_2016E50_DELTA_SHAS_1000),
    "Y_SPEC4@500": {
        101: "168d0a6e378ea235a33db0882faa1baa4b435a19de964c75358ae33163da59ed",
        102: "eeefe82f0ccb64cb99eb7ba985ec0cb9b13d5115f46a85d517a10f3208c3c31b",
        103: "429f5b561167cc2f1fc661fdffa248149582d8d91c93ff7849a17b1ff4587ef3",
    },
}

# Pinned primary T1+T2 accuracy references (sdpa full-model) for live replay parity sanity check
EXPECTED_T1T2_PRI_REFS: dict[str, float] = {
    "UNTOUCHED": 0.234375,
    "U6B@500": 0.432292,
    "W3@1000": 0.613542,
    "Y_SPEC4@500": 469.0 / 960.0,
}

ERROR_BUCKETS: tuple[str, ...] = (
    "gold",
    "mid_asked",
    "comp_earliest_asked",
    "other_last_row_val",
    "other_row_val",
    "row_index_digit_only",
    "digit_not_in_prompt",
    "non_digit",
)

ATTN_BUCKET_KEYS: tuple[str, ...] = (
    "p_gold_val",
    "p_mid_val",
    "p_comp_val",
    "p_other_last_val",
    "p_other_rest_val",
    "p_row_idx_digits",
    "p_rest_non_digit",
    "p_gold_row_end",
    "p_gold_row_full",
    "p_other_last_row_full",
)


def default_report_path() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_gemma4_e2b_it_item_kv14_frozen_key_alignment_report.json"


def _ck_root() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts"


def _head_tag(lh: tuple[int, int]) -> str:
    return f"L{int(lh[0])}H{int(lh[1])}"


def _delta_paths_3builds() -> dict[str, dict[int, Path]]:
    ck = _ck_root()
    return {
        "U6B@500": {s: ck / f"gemma4_e2b_it_union6_broad/delta_UNION6_BROAD_s{s}.pt" for s in SEEDS_3},
        "W3@1000": {s: ck / f"gemma4_e2b_it_item_w3_bigchat/delta_UNION6_VARIED_W3_s{s}.pt" for s in SEEDS_3},
        "Y_SPEC4@500": {s: ck / f"gemma4_e2b_it_item_y_spec4_varied_w/delta_Y_SPEC4_VARIED_W_s{s}.pt" for s in SEEDS_3},
    }


def _assert_no_privacy_leak(text: str, ctx: str) -> None:
    ix_mod._assert_no_privacy_leak(text, ctx)


def parse_raw_table_kv_char_spans(
    raw_prompt: str,
    fmt: str,
    ans_str: str,
    mid_str: str,
    comp_str: str,
    is_recent: bool,
) -> dict[str, Any]:
    """Structurally parse value-column digit char offsets, row-end char offsets, full row char spans,
    and row-index digit char offsets (0 text stored)."""
    lines = raw_prompt.split("\n")
    line_starts: list[int] = []
    cur = 0
    for ln in lines:
        line_starts.append(cur)
        cur += len(ln) + 1

    last_ln = lines[-1]
    if fmt == "table_rows_2":
        m_q = re.match(r"^[^|]+\|\s*([A-Za-z0-9_]+)\s*\|\s*$", last_ln)
        assert m_q is not None, f"Failed query parse for {fmt}"
        asked_name = m_q.group(1)
        data_lines = list(range(1, len(lines) - 1))
    elif fmt == "V:T1_table_near":
        m_q = re.match(r"^check \| reading of ([A-Za-z0-9_]+) \| $", last_ln)
        assert m_q is not None, f"Failed query parse for {fmt}"
        asked_name = m_q.group(1)
        data_lines = list(range(1, len(lines) - 1))
    elif fmt == "V:T2_table_markdown":
        m_q = re.match(r"^Final Metric for ([A-Za-z0-9_]+): $", last_ln)
        assert m_q is not None, f"Failed query parse for {fmt}"
        asked_name = m_q.group(1)
        data_lines = list(range(2, len(lines) - 1))
    elif fmt == "V:T3_table_csv":
        m_q = re.match(r"^The latest value for ([A-Za-z0-9_]+) is $", last_ln)
        assert m_q is not None, f"Failed query parse for {fmt}"
        asked_name = m_q.group(1)
        data_lines = list(range(1, len(lines) - 1))
    elif fmt == "V:K1_kv_set_log":
        m_q = re.match(r"^Latest value of ([A-Za-z0-9_]+): $", last_ln)
        assert m_q is not None, f"Failed query parse for {fmt}"
        asked_name = m_q.group(1)
        data_lines = list(range(1, len(lines) - 1))
    else:
        raise ValueError(f"Unknown format: {fmt}")

    rows_info: list[dict[str, Any]] = []
    row_idx_char_spans: list[tuple[int, str]] = []

    for row_ord, li in enumerate(data_lines):
        ln = lines[li]
        ls = line_starts[li]
        row_end_char = ls + len(ln) - 1  # last non-newline char of the row (after BOTH name & digit!)
        if fmt == "table_rows_2":
            m = re.match(r"^([^|]+)\|\s*([A-Za-z0-9_]+)\s*\|\s*(\d)\s*$", ln)
            assert m is not None, f"Row parse failed ({fmt}, row {row_ord})"
            nm = m.group(2)
            dv = m.group(3)
            dv_char = ls + m.start(3)
        elif fmt == "V:T1_table_near":
            m = re.match(r"^(R(\d+)) \| (\d) \| ([A-Za-z0-9_]+)$", ln)
            assert m is not None, f"Row parse failed ({fmt}, row {row_ord})"
            for dm in re.finditer(r"\d", m.group(1)):
                row_idx_char_spans.append((ls + m.start(1) + dm.start(), dm.group(0)))
            dv = m.group(3)
            dv_char = ls + m.start(3)
            nm = m.group(4)
        elif fmt == "V:T2_table_markdown":
            m = re.match(r"^\| (#(\d+)) \| ([A-Za-z0-9_]+) \| (\d) \|$", ln)
            assert m is not None, f"Row parse failed ({fmt}, row {row_ord})"
            for dm in re.finditer(r"\d", m.group(1)):
                row_idx_char_spans.append((ls + m.start(1) + dm.start(), dm.group(0)))
            nm = m.group(3)
            dv = m.group(4)
            dv_char = ls + m.start(4)
        elif fmt == "V:T3_table_csv":
            m = re.match(r"^([^,]+),([A-Za-z0-9_]+),(\d)$", ln)
            assert m is not None, f"Row parse failed ({fmt}, row {row_ord})"
            nm = m.group(2)
            dv = m.group(3)
            dv_char = ls + m.start(3)
        elif fmt == "V:K1_kv_set_log":
            m = re.match(r"^set ([A-Za-z0-9_]+) to (\d)$", ln)
            assert m is not None, f"Row parse failed ({fmt}, row {row_ord})"
            nm = m.group(1)
            dv = m.group(2)
            dv_char = ls + m.start(2)
        else:
            raise ValueError(fmt)

        assert raw_prompt[dv_char] == dv
        assert row_end_char >= dv_char
        rows_info.append(
            {
                "row_ord": row_ord,
                "is_asked": bool(nm == asked_name),
                "is_last_row": bool(row_ord == len(data_lines) - 1),
                "digit": dv,
                "char_pos": dv_char,
                "row_char_start": ls,
                "row_char_end": row_end_char,
            }
        )

    asked_rows = [r for r in rows_info if r["is_asked"]]
    assert len(asked_rows) == 3, (fmt, len(asked_rows))
    assert asked_rows[0]["digit"] == comp_str and asked_rows[1]["digit"] == mid_str and asked_rows[2]["digit"] == ans_str
    asked_rows[0]["role"] = "comp"
    asked_rows[1]["role"] = "mid"
    asked_rows[2]["role"] = "gold"
    if is_recent:
        assert asked_rows[2]["is_last_row"] is True
    else:
        assert asked_rows[2]["is_last_row"] is False

    for r in rows_info:
        if not r["is_asked"]:
            r["role"] = "other_last" if r["is_last_row"] else "other"

    return {
        "n_rows": len(rows_info),
        "is_recent": bool(is_recent),
        "rows": rows_info,
        "row_idx_char_spans": row_idx_char_spans,
    }


def map_char_spans_to_token_positions(
    raw_prompt: str,
    ids: list[int],
    parsed: dict[str, Any],
    gtok: Any,
    d10_tids: list[int],
) -> dict[str, Any]:
    """Map exact digit, row-end, and full-row char spans in raw_prompt to exact token indices in ids."""
    full_str_parts: list[str] = []
    tok_spans: list[tuple[int, int]] = []
    cursor = 0
    for ti, tid in enumerate(ids):
        if ti == 0 and tid == int(gtok.bos_token_id):
            tok_spans.append((cursor, cursor))
            continue
        piece = gtok.decode([tid], skip_special_tokens=False)
        full_str_parts.append(piece)
        tok_spans.append((cursor, cursor + len(piece)))
        cursor += len(piece)
    full_str = "".join(full_str_parts)
    needle = raw_prompt.rstrip()
    base_off = full_str.find(needle)
    assert base_off >= 0, "raw_prompt.rstrip() substring not found in token-decoded prompt!"
    assert full_str.find(needle, base_off + 1) == -1, "raw_prompt.rstrip() appears multiple times!"
    needle_end = base_off + len(needle)

    def _char_to_tok(ch_in_raw: int) -> int:
        target_ch = base_off + ch_in_raw
        for ti, (s0, s1) in enumerate(tok_spans):
            if s0 <= target_ch < s1:
                return ti
        raise AssertionError(f"Could not map char offset {ch_in_raw} to token index")

    def _char_to_digit_tok(ch_in_raw: int, expected_digit: str) -> int:
        ti = _char_to_tok(ch_in_raw)
        exp_tid = int(d10_tids[int(expected_digit)])
        assert int(ids[ti]) == exp_tid, (ti, ids[ti], exp_tid, expected_digit)
        return ti

    val_toks: list[dict[str, Any]] = []
    pos_val_by_role: dict[str, list[int]] = {"gold": [], "mid": [], "comp": [], "other_last": [], "other": []}
    pos_end_by_role: dict[str, list[int]] = {"gold": [], "mid": [], "comp": [], "other_last": [], "other": []}
    row_span_by_role: dict[str, list[tuple[int, int]]] = {"gold": [], "mid": [], "comp": [], "other_last": [], "other": []}
    digits_by_role: dict[str, set[str]] = {"other_last": set(), "other": set()}

    for r in parsed["rows"]:
        t_val = _char_to_digit_tok(int(r["char_pos"]), str(r["digit"]))
        t_row_start = _char_to_tok(int(r["row_char_start"]))
        t_row_end = _char_to_tok(int(r["row_char_end"]))
        assert t_row_start <= t_val <= t_row_end, (t_row_start, t_val, t_row_end)
        role = str(r["role"])
        val_toks.append({
            "tok_pos": t_val,
            "row_end_pos": t_row_end,
            "row_span": (t_row_start, t_row_end),
            "role": role,
            "digit": str(r["digit"]),
            "row_ord": int(r["row_ord"]),
        })
        pos_val_by_role[role].append(t_val)
        pos_end_by_role[role].append(t_row_end)
        row_span_by_role[role].append((t_row_start, t_row_end))
        if role in digits_by_role:
            digits_by_role[role].add(str(r["digit"]))

    row_idx_toks: list[int] = []
    row_idx_digits: set[str] = set()
    for ch_p, ds in parsed["row_idx_char_spans"]:
        tpos = _char_to_digit_tok(int(ch_p), str(ds))
        row_idx_toks.append(tpos)
        row_idx_digits.add(str(ds))

    # Completeness & disjointness asserts (Finding #8a):
    pos_all_vals = [int(vt["tok_pos"]) for vt in val_toks]
    pos_all_row_ends = [int(vt["row_end_pos"]) for vt in val_toks]
    assert len(set(pos_all_vals)) == len(pos_all_vals), "Duplicate value token positions!"
    assert len(set(pos_all_row_ends)) == len(pos_all_row_ends), "Duplicate row-end token positions!"
    assert len(set(row_idx_toks)) == len(row_idx_toks), "Duplicate row-index digit positions!"
    assert set(pos_all_vals).isdisjoint(set(row_idx_toks)), "Overlap between val and row-index digit tokens!"
    d10_set = set(int(x) for x in d10_tids)
    all_digit_toks_in_needle = {
        ti for ti, (s0, s1) in enumerate(tok_spans)
        if s1 > s0 and s0 >= base_off and s1 <= needle_end and int(ids[ti]) in d10_set
    }
    assert set(pos_all_vals) | set(row_idx_toks) == all_digit_toks_in_needle, (
        "Unaccounted digit token in prompt!",
        sorted(all_digit_toks_in_needle - (set(pos_all_vals) | set(row_idx_toks))),
    )

    assert len(pos_val_by_role["gold"]) == 1 and len(pos_val_by_role["mid"]) == 1 and len(pos_val_by_role["comp"]) == 1
    assert pos_val_by_role["comp"][0] < pos_val_by_role["mid"][0] < pos_val_by_role["gold"][0]
    assert pos_end_by_role["comp"][0] < pos_end_by_role["mid"][0] < pos_end_by_role["gold"][0]
    if parsed["is_recent"]:
        assert len(pos_val_by_role["other_last"]) == 0
    else:
        assert len(pos_val_by_role["other_last"]) == 1 and pos_val_by_role["other_last"][0] > pos_val_by_role["gold"][0]

    val_digits_all = {vt["digit"] for vt in val_toks}
    row_idx_only_digits = row_idx_digits - val_digits_all

    return {
        "n_rows": int(parsed["n_rows"]),
        "is_recent": bool(parsed["is_recent"]),
        "seq_len": len(ids),
        "pos_gold": int(pos_val_by_role["gold"][0]),
        "pos_mid": int(pos_val_by_role["mid"][0]),
        "pos_comp": int(pos_val_by_role["comp"][0]),
        "pos_other_last": int(pos_val_by_role["other_last"][0]) if pos_val_by_role["other_last"] else -1,
        "pos_other_rest": [int(x) for x in pos_val_by_role["other"]],
        "pos_all_vals": pos_all_vals,
        "pos_gold_end": int(pos_end_by_role["gold"][0]),
        "pos_mid_end": int(pos_end_by_role["mid"][0]),
        "pos_comp_end": int(pos_end_by_role["comp"][0]),
        "pos_other_last_end": int(pos_end_by_role["other_last"][0]) if pos_end_by_role["other_last"] else -1,
        "pos_other_rest_ends": [int(x) for x in pos_end_by_role["other"]],
        "pos_all_row_ends": pos_all_row_ends,
        "gold_row_span": row_span_by_role["gold"][0],
        "other_last_row_span": row_span_by_role["other_last"][0] if row_span_by_role["other_last"] else (-1, -1),
        "pos_row_idx_digits": [int(x) for x in row_idx_toks],
        "other_last_digits": sorted(digits_by_role["other_last"]),
        "other_val_digits": sorted(digits_by_role["other"]),
        "row_idx_all_digits": sorted(row_idx_digits),
        "row_idx_only_digits": sorted(row_idx_only_digits),
    }


def classify_table_kv_error(
    pred_tid: int,
    ans_str: str,
    mid_str: str,
    comp_str: str,
    span_info: dict[str, Any],
    tid_to_digit: dict[int, str],
) -> str:
    """Exact mutually exclusive 8-way error taxonomy for table/kv predictions."""
    ds = tid_to_digit.get(int(pred_tid))
    if ds is None:
        return "non_digit"
    if ds == ans_str:
        return "gold"
    if ds == mid_str:
        return "mid_asked"
    if ds == comp_str:
        return "comp_earliest_asked"
    if ds in span_info["other_last_digits"]:
        return "other_last_row_val"
    if ds in span_info["other_val_digits"]:
        return "other_row_val"
    if ds in span_info["row_idx_only_digits"]:
        return "row_index_digit_only"
    return "digit_not_in_prompt"


def pca_effective_rank_64(X: np.ndarray) -> dict[str, Any]:
    """Centered PCA-64 spectrum & participation ratio on [N, D] fp64 matrix."""
    assert X.ndim == 2 and X.shape[0] >= 8 and np.all(np.isfinite(X))
    Xc = X.astype(np.float64) - X.astype(np.float64).mean(axis=0, keepdims=True)
    _, S, _ = np.linalg.svd(Xc, full_matrices=False)
    ev = S * S
    tot = float(ev.sum())
    if tot <= 0.0:
        return {"n": int(X.shape[0]), "d": int(X.shape[1]), "pr_all": 0.0, "pr_top64": 0.0}
    ev64 = ev[:64]
    pr_all = float((tot * tot) / np.sum(ev * ev))
    tot64 = float(ev64.sum())
    pr_64 = float((tot64 * tot64) / np.sum(ev64 * ev64)) if tot64 > 0.0 else 0.0
    return {
        "n": int(X.shape[0]),
        "d": int(X.shape[1]),
        "pr_all": round(pr_all, 3),
        "pr_top64": round(pr_64, 3),
        "var_top8": round(float(ev[:8].sum() / tot), 5),
        "var_top16": round(float(ev[:16].sum() / tot), 5),
        "var_top32": round(float(ev[:32].sum() / tot), 5),
        "var_top64": round(float(tot64 / tot), 5),
    }


def ridge_multiclass_fit(X: np.ndarray, y: np.ndarray, n_classes: int, lam: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form L2-regularized linear classifier (one-hot ridge) with centering."""
    X64 = X.astype(np.float64)
    mu = X64.mean(axis=0, keepdims=True)
    Xc = X64 - mu
    N, D = Xc.shape
    Y = np.zeros((N, n_classes), dtype=np.float64)
    Y[np.arange(N), y] = 1.0
    y_mu = Y.mean(axis=0, keepdims=True)
    Yc = Y - y_mu
    A = Xc.T @ Xc + float(lam) * np.eye(D, dtype=np.float64)
    W = np.linalg.solve(A, Xc.T @ Yc)
    b = y_mu[0] - (mu[0] @ W)
    return W, b


def ridge_multiclass_pred(X: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    scores = X.astype(np.float64) @ W + b[None, :]
    return np.argmax(scores, axis=-1)


def subspace_orthogonal_procrustes_align(
    X_src: np.ndarray, X_tgt: np.ndarray, tol: float = 1e-10
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Subspace-restricted orthogonal Procrustes (fixes rank-deficient nullspace scrambling!):
    Rotates ONLY within the joint centered column-span of X_src and X_tgt, acting as EXACT
    identity I on the orthogonal complement. Verified: X_src == X_tgt => ||Q - I||_F == 0."""
    assert X_src.shape == X_tgt.shape and X_src.ndim == 2
    D = int(X_src.shape[1])
    ms = X_src.astype(np.float64).mean(axis=0, keepdims=True)
    mt = X_tgt.astype(np.float64).mean(axis=0, keepdims=True)
    Xs = X_src.astype(np.float64) - ms
    Xt = X_tgt.astype(np.float64) - mt
    # Orthonormal basis B [D, r] for the joint centered span of Xs and Xt
    joint = np.vstack([Xs, Xt])  # [2N, D]
    _, S_j, Vt_j = np.linalg.svd(joint, full_matrices=False)
    if S_j.size == 0 or S_j[0] <= tol:
        return ms[0], mt[0], np.eye(D, dtype=np.float64)
    r = int(np.sum(S_j > tol * S_j[0]))
    B = Vt_j[:r].T  # [D, r], B.T @ B == I_r
    Xs_sub = Xs @ B  # [N, r]
    Xt_sub = Xt @ B  # [N, r]
    M_sub = Xs_sub.T @ Xt_sub  # [r, r]
    U_s, _, Vt_s = np.linalg.svd(M_sub, full_matrices=True)
    Q_sub = U_s @ Vt_s  # [r, r], orthogonal
    # Lift back to D-dim: identity on complement of B, Q_sub inside span(B)
    Q = np.eye(D, dtype=np.float64) + B @ (Q_sub - np.eye(r, dtype=np.float64)) @ B.T
    return ms[0], mt[0], Q


def kfold_indices(n: int, k: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n)
    folds = np.array_split(perm, k)
    out = []
    for fi in range(k):
        te = folds[fi]
        tr = np.concatenate([folds[j] for j in range(k) if j != fi])
        out.append((tr, te))
    return out


def eval_value_digit_probes(
    V_by_fmt: dict[str, np.ndarray],
    y_by_fmt: dict[str, np.ndarray],
    lam: float = 10.0,
) -> dict[str, Any]:
    """Part B1: 10-way digit readout from frozen L14/L13 V (within-format 5-fold OOF + zero-shot from table_rows_2)."""
    W_src, b_src = ridge_multiclass_fit(V_by_fmt["table_rows_2"], y_by_fmt["table_rows_2"], 10, lam=lam)
    out: dict[str, Any] = {}
    for fmt in FORMATS_5:
        X = V_by_fmt[fmt]
        y = y_by_fmt[fmt]
        oof = np.empty_like(y)
        for tr, te in kfold_indices(len(y), 5, SEED_KV14_VAL_CV):
            Wf, bf = ridge_multiclass_fit(X[tr], y[tr], 10, lam=lam)
            oof[te] = ridge_multiclass_pred(X[te], Wf, bf)
        oof_acc = float((oof == y).mean())
        zs_acc = oof_acc if fmt == "table_rows_2" else float((ridge_multiclass_pred(X, W_src, b_src) == y).mean())
        out[fmt] = {"n": int(len(y)), "within_5fold_oof_acc": round(oof_acc, 5), "zero_shot_from_table_rows_2": round(zs_acc, 5)}
    return out


def eval_key_occurrence_and_binding(
    K_roles_by_fmt: dict[str, dict[str, np.ndarray]],
    lam: float = 20.0,
) -> dict[str, Any]:
    """Part B3 (causally well-defined, zero leakage):
    1. Balanced 3-class occurrence-order readout (0=comp[1st], 1=mid[2nd], 2=gold[3rd]; 33.3% chance)
       on pre-RoPE frozen keys: within-format 5-fold OOF, zero-shot from table_rows_2 (strictly OOF
       on table_rows_2!), mean-shift, and subspace-restricted orthogonal Procrustes.
    2. Within-item entity-binding cosine on pre-RoPE frozen keys:
       mean cos(K_gold, K_mid) vs mean cos(K_gold, K_other) and gap (same-entity vs diff-entity)."""
    def _pack_ord3(d: dict[str, np.ndarray], item_idxs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        for idx in item_idxs:
            xs.append(d["comp"][idx]); ys.append(0)
            xs.append(d["mid"][idx]); ys.append(1)
            xs.append(d["gold"][idx]); ys.append(2)
        return np.stack(xs, axis=0), np.asarray(ys, dtype=np.int64)

    def _cos_rows(A: np.ndarray, B: np.ndarray) -> float:
        a = A.astype(np.float64)
        b = B.astype(np.float64)
        num = np.sum(a * b, axis=-1)
        den = np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-12)
        return float(np.mean(num / den))

    n_src = int(K_roles_by_fmt["table_rows_2"]["gold"].shape[0])
    X_src_all, y_src_all = _pack_ord3(K_roles_by_fmt["table_rows_2"], np.arange(n_src))
    W_src_full, b_src_full = ridge_multiclass_fit(X_src_all, y_src_all, 3, lam=lam)
    src_mean_full = X_src_all.mean(axis=0)
    src_cent_full = np.stack([K_roles_by_fmt["table_rows_2"][rk].mean(axis=0) for rk in ("comp", "mid", "gold")], axis=0)

    out: dict[str, Any] = {}
    for fmt in FORMATS_5:
        d = K_roles_by_fmt[fmt]
        n_f = int(d["gold"].shape[0])
        folds = kfold_indices(n_f, 5, SEED_KV14_ROLE_CV)
        oof_within, oof_zs, oof_ms, oof_proc = [], [], [], []
        y_all = []
        for tr, te in folds:
            Xtr, ytr = _pack_ord3(d, tr)
            Xte, yte = _pack_ord3(d, te)
            y_all.append(yte)
            Ww, bw = ridge_multiclass_fit(Xtr, ytr, 3, lam=lam)
            oof_within.append(ridge_multiclass_pred(Xte, Ww, bw))

            # Strictly leak-free source fit on table_rows_2 (Finding #3)!
            if fmt == "table_rows_2":
                W_s, b_s = Ww, bw
                s_mean = Xtr.mean(axis=0)
                s_cent = np.stack([d[rk][tr].mean(axis=0) for rk in ("comp", "mid", "gold")], axis=0)
            else:
                W_s, b_s = W_src_full, b_src_full
                s_mean = src_mean_full
                s_cent = src_cent_full

            oof_zs.append(ridge_multiclass_pred(Xte, W_s, b_s))
            tgt_tr_mean = Xtr.mean(axis=0)
            Xte_ms = Xte - tgt_tr_mean[None, :] + s_mean[None, :]
            oof_ms.append(ridge_multiclass_pred(Xte_ms, W_s, b_s))

            tgt_cent_tr = np.stack([d[rk][tr].mean(axis=0) for rk in ("comp", "mid", "gold")], axis=0)
            ms_c, mt_c, Q = subspace_orthogonal_procrustes_align(tgt_cent_tr, s_cent)
            Xte_pr = (Xte - ms_c[None, :]) @ Q + mt_c[None, :]
            oof_proc.append(ridge_multiclass_pred(Xte_pr, W_s, b_s))

        ya = np.concatenate(y_all)
        c_same_gm = _cos_rows(d["gold"], d["mid"])
        c_same_gc = _cos_rows(d["gold"], d["comp"])
        c_diff_go = _cos_rows(d["gold"], d["other_sample"])
        v_dir = d["gold"].mean(0) - d["comp"].mean(0)
        s_dir = src_cent_full[2] - src_cent_full[0]
        cos_order_dir = float(np.dot(v_dir, s_dir) / max(float(np.linalg.norm(v_dir) * np.linalg.norm(s_dir)), 1e-12))

        out[fmt] = {
            "n_items": n_f,
            "chance_acc": 0.33333,
            "within_5fold_oof_acc": round(float((np.concatenate(oof_within) == ya).mean()), 5),
            "zero_shot_from_table_rows_2": round(float((np.concatenate(oof_zs) == ya).mean()), 5),
            "mean_shift_from_table_rows_2": round(float((np.concatenate(oof_ms) == ya).mean()), 5),
            "procrustes_subspace_from_table_rows_2": round(float((np.concatenate(oof_proc) == ya).mean()), 5),
            "cos_gold_minus_comp_vs_table_rows_2": round(cos_order_dir, 5),
            "entity_binding_cos_gold_mid": round(c_same_gm, 5),
            "entity_binding_cos_gold_comp": round(c_same_gc, 5),
            "entity_binding_cos_gold_other": round(c_diff_go, 5),
            "entity_binding_gap_same_minus_other": round(c_same_gm - c_diff_go, 5),
        }
    return out


def fit_single_qhead_bilinear_ceiling(
    H_ans_f32: np.ndarray,
    cos_ans_f32: np.ndarray,
    sin_ans_f32: np.ndarray,
    K_cands_list: list[np.ndarray],
    gold_cand_idx: np.ndarray,
    dev: Any,
    scaling: float,
    q_norm_weight_f32: np.ndarray,
    q_norm_eps: float,
    W_init_f32: np.ndarray | None = None,
    steps: int = 180,
    lr_max: float = 1e-2,
    lr_min: float = 1e-4,
    l2_delta_reg: float = 1e-3,
) -> tuple[Any, float]:
    """Fit an exact Gemma-4 Q-row head (frozen sa.q_norm.weight + exact eps + exact RoPE + scaling)
    with cosine LR decay. If W_init_f32 is given, fits W = W_init + dW with explicit L2 penalty on dW."""
    import torch
    import torch.nn.functional as F
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

    N, Dh = H_ans_f32.shape
    Dk = int(K_cands_list[0].shape[1])
    maxC = max(int(k.shape[0]) for k in K_cands_list)
    H_t = torch.from_numpy(H_ans_f32).to(dev, dtype=torch.float32)
    cos_t = torch.from_numpy(cos_ans_f32).to(dev, dtype=torch.float32)
    sin_t = torch.from_numpy(sin_ans_f32).to(dev, dtype=torch.float32)
    qw_t = torch.from_numpy(q_norm_weight_f32).to(dev, dtype=torch.float32)
    K_pad = torch.zeros((N, maxC, Dk), dtype=torch.float32, device=dev)
    mask = torch.full((N, maxC), -1e9, dtype=torch.float32, device=dev)
    for i, kc in enumerate(K_cands_list):
        c = int(kc.shape[0])
        K_pad[i, :c] = torch.from_numpy(kc).to(dev, dtype=torch.float32)
        mask[i, :c] = 0.0
    y_t = torch.from_numpy(gold_cand_idx).to(dev, dtype=torch.long)

    if W_init_f32 is not None:
        W0 = torch.from_numpy(W_init_f32).to(dev, dtype=torch.float32)
        dW = torch.zeros((Dh, Dk), device=dev, dtype=torch.float32, requires_grad=True)
        param = dW
    else:
        W0 = None
        gen = torch.Generator(device=dev).manual_seed(SEED_KV14_QPROBE)
        W = (torch.randn((Dh, Dk), generator=gen, device=dev, dtype=torch.float32) * (1.0 / math.sqrt(Dh))).requires_grad_(True)
        param = W

    opt = torch.optim.Adam([param], lr=lr_max)
    sc = float(scaling)
    eps = float(q_norm_eps)

    def _logits() -> Any:
        W_eff = (W0 + param) if W0 is not None else param
        q = H_t @ W_eff
        q_n = q * torch.rsqrt(q.pow(2).mean(dim=-1, keepdim=True) + eps) * qw_t[None, :]
        q_r = apply_rotary_pos_emb(q_n.unsqueeze(1), cos_t, sin_t, unsqueeze_dim=1)[:, 0, :]
        return torch.einsum("nd,ncd->nc", q_r, K_pad) * sc + mask

    for step in range(steps):
        frac = step / float(max(1, steps - 1))
        lr_cur = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * frac))
        for pg in opt.param_groups:
            pg["lr"] = lr_cur
        opt.zero_grad(set_to_none=True)
        logits = _logits()
        loss = F.cross_entropy(logits, y_t)
        if W0 is not None and l2_delta_reg > 0.0:
            loss = loss + l2_delta_reg * param.pow(2).mean()
        loss.backward()
        opt.step()

    with torch.no_grad():
        logits = _logits()
        tr_acc = float((logits.argmax(dim=-1) == y_t).float().mean().item())
        W_final = (W0 + param).detach().cpu() if W0 is not None else param.detach().cpu()
    return W_final, tr_acc


def eval_single_qhead_bilinear(
    W_cpu: Any,
    H_ans_f32: np.ndarray,
    cos_ans_f32: np.ndarray,
    sin_ans_f32: np.ndarray,
    K_cands_list: list[np.ndarray],
    gold_cand_idx: np.ndarray,
    dev: Any,
    scaling: float,
    q_norm_weight_f32: np.ndarray,
    q_norm_eps: float,
) -> np.ndarray:
    import torch
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

    N = H_ans_f32.shape[0]
    Dk = int(K_cands_list[0].shape[1])
    maxC = max(int(k.shape[0]) for k in K_cands_list)
    H_t = torch.from_numpy(H_ans_f32).to(dev, dtype=torch.float32)
    cos_t = torch.from_numpy(cos_ans_f32).to(dev, dtype=torch.float32)
    sin_t = torch.from_numpy(sin_ans_f32).to(dev, dtype=torch.float32)
    qw_t = torch.from_numpy(q_norm_weight_f32).to(dev, dtype=torch.float32)
    W_t = W_cpu.to(dev, dtype=torch.float32)
    K_pad = torch.zeros((N, maxC, Dk), dtype=torch.float32, device=dev)
    mask = torch.full((N, maxC), -1e9, dtype=torch.float32, device=dev)
    for i, kc in enumerate(K_cands_list):
        c = int(kc.shape[0])
        K_pad[i, :c] = torch.from_numpy(kc).to(dev, dtype=torch.float32)
        mask[i, :c] = 0.0
    sc = float(scaling)
    eps = float(q_norm_eps)
    with torch.no_grad():
        q = H_t @ W_t
        q_n = q * torch.rsqrt(q.pow(2).mean(dim=-1, keepdim=True) + eps) * qw_t[None, :]
        q_r = apply_rotary_pos_emb(q_n.unsqueeze(1), cos_t, sin_t, unsqueeze_dim=1)[:, 0, :]
        logits = torch.einsum("nd,ncd->nc", q_r, K_pad) * sc + mask
        pred = logits.argmax(dim=-1).cpu().numpy()
    return (pred == gold_cand_idx).astype(np.int64)


def run_qrow_bilinear_ceiling_suite(
    H_by_fmt: dict[str, np.ndarray],
    cos_by_fmt: dict[str, np.ndarray],
    sin_by_fmt: dict[str, np.ndarray],
    K_cands_by_fmt: dict[str, list[np.ndarray]],
    gold_idx_by_fmt: dict[str, np.ndarray],
    recent_by_fmt: dict[str, np.ndarray],
    dev: Any,
    scaling: float,
    q_norm_weight_f32: np.ndarray,
    q_norm_eps: float,
    W_init_f32: np.ndarray | None = None,
) -> dict[str, Any]:
    """5-fold OOF exact Gemma-4 single-head Q-row ceiling + zero-shot from table_rows_2 & LOFO."""
    W_src, tr_src = fit_single_qhead_bilinear_ceiling(
        H_by_fmt["table_rows_2"], cos_by_fmt["table_rows_2"], sin_by_fmt["table_rows_2"],
        K_cands_by_fmt["table_rows_2"], gold_idx_by_fmt["table_rows_2"],
        dev, scaling, q_norm_weight_f32, q_norm_eps, W_init_f32=W_init_f32,
    )
    out: dict[str, Any] = {"src_table_rows_2_train_acc": round(tr_src, 5), "per_format": {}}
    for fmt in FORMATS_5:
        H = H_by_fmt[fmt]
        cs = cos_by_fmt[fmt]
        sn = sin_by_fmt[fmt]
        Kc = K_cands_by_fmt[fmt]
        g = gold_idx_by_fmt[fmt]
        rec = recent_by_fmt[fmt]
        n = len(g)
        oof_ok = np.zeros(n, dtype=np.int64)
        fold_tr_accs: list[float] = []
        for tr, te in kfold_indices(n, 5, SEED_KV14_QCEIL_CV):
            Wf, tr_f = fit_single_qhead_bilinear_ceiling(
                H[tr], cs[tr], sn[tr], [Kc[i] for i in tr], g[tr],
                dev, scaling, q_norm_weight_f32, q_norm_eps, W_init_f32=W_init_f32,
            )
            fold_tr_accs.append(tr_f)
            oof_ok[te] = eval_single_qhead_bilinear(
                Wf, H[te], cs[te], sn[te], [Kc[i] for i in te], g[te],
                dev, scaling, q_norm_weight_f32, q_norm_eps,
            )
        zs_ok = oof_ok if fmt == "table_rows_2" else eval_single_qhead_bilinear(
            W_src, H, cs, sn, Kc, g, dev, scaling, q_norm_weight_f32, q_norm_eps
        )

        other_H = np.concatenate([H_by_fmt[f] for f in FORMATS_5 if f != fmt], axis=0)
        other_cs = np.concatenate([cos_by_fmt[f] for f in FORMATS_5 if f != fmt], axis=0)
        other_sn = np.concatenate([sin_by_fmt[f] for f in FORMATS_5 if f != fmt], axis=0)
        other_Kc = [k for f in FORMATS_5 if f != fmt for k in K_cands_by_fmt[f]]
        other_g = np.concatenate([gold_idx_by_fmt[f] for f in FORMATS_5 if f != fmt], axis=0)
        W_lofo, tr_lofo = fit_single_qhead_bilinear_ceiling(
            other_H, other_cs, other_sn, other_Kc, other_g,
            dev, scaling, q_norm_weight_f32, q_norm_eps, W_init_f32=W_init_f32,
        )
        lofo_ok = eval_single_qhead_bilinear(
            W_lofo, H, cs, sn, Kc, g, dev, scaling, q_norm_weight_f32, q_norm_eps
        )

        rec_m = rec.astype(bool)
        nr_m = ~rec_m
        out["per_format"][fmt] = {
            "n": n,
            "mean_fold_train_acc": round(float(np.mean(fold_tr_accs)), 5),
            "within_5fold_oof_all": round(float(oof_ok.mean()), 5),
            "within_5fold_oof_recent": round(float(oof_ok[rec_m].mean()), 5),
            "within_5fold_oof_not_recent": round(float(oof_ok[nr_m].mean()), 5),
            "zero_shot_from_table_rows_2_all": round(float(zs_ok.mean()), 5),
            "zero_shot_from_table_rows_2_not_recent": round(float(zs_ok[nr_m].mean()), 5),
            "lofo_train_acc": round(tr_lofo, 5),
            "lofo_4formats_to_fmt_all": round(float(lofo_ok.mean()), 5),
            "lofo_4formats_to_fmt_not_recent": round(float(lofo_ok[nr_m].mean()), 5),
        }
    return out


def replay_and_capture_head_attn_and_preds(
    lm: Any,
    W_lm: Any,
    softcap: float,
    cache: dict[str, Any],
    dev: Any,
    capture_h_layers: tuple[int, ...] = (),
    capture_attn_heads: tuple[tuple[int, int], ...] = (),
    span_list: list[dict[str, Any]] | None = None,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Single-token L15..34 replay capturing exact top-1 predictions, optional layer input_layernorm(h),
    and optional exact Gemma-4 softmax attention masses on digit tokens AND full/end row spans."""
    import torch
    import torch.nn.functional as F
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

    n = int(cache["n"])
    sl = int(cache["start_layer"])
    D = int(lm.config.hidden_size)
    n_layers = int(lm.config.num_hidden_layers)
    top1 = np.empty(n, dtype=np.int64)
    sc = float(softcap)

    h_norm_store: dict[int, np.ndarray] = {li: np.empty((n, D), dtype=np.float32) for li in capture_h_layers}
    attn_by_layer: dict[int, list[int]] = {}
    for li, hi in capture_attn_heads:
        attn_by_layer.setdefault(li, []).append(hi)
    attn_mass: dict[str, np.ndarray] = {
        _head_tag(lh): np.zeros((n, len(ATTN_BUCKET_KEYS)), dtype=np.float32) for lh in capture_attn_heads
    }

    order = sorted(range(n), key=lambda i: int(cache["t_pos"][i].item()))
    with torch.inference_mode():
        for st in range(0, n, batch_size):
            b_idx = order[st : st + batch_size]
            B = len(b_idx)
            t_b = cache["t_pos"][b_idx].to(dev)
            Lmax = int(t_b.max().item()) + 1
            h = cache["h_in"][b_idx].to(dev).unsqueeze(1)
            ple = cache["ple"][b_idx].to(dev)

            ks = torch.zeros((B, 1, Lmax, 256), dtype=h.dtype, device=dev)
            vs = torch.zeros((B, 1, Lmax, 256), dtype=h.dtype, device=dev)
            kf = torch.zeros((B, 1, Lmax, 512), dtype=h.dtype, device=dev)
            vf = torch.zeros((B, 1, Lmax, 512), dtype=h.dtype, device=dev)
            for j, oi in enumerate(b_idx):
                lj = int(cache["t_pos"][oi].item()) + 1
                ks[j, 0, :lj] = cache["ks"][oi].to(dev, dtype=h.dtype, non_blocking=True)
                vs[j, 0, :lj] = cache["vs"][oi].to(dev, dtype=h.dtype, non_blocking=True)
                kf[j, 0, :lj] = cache["kf"][oi].to(dev, dtype=h.dtype, non_blocking=True)
                vf[j, 0, :lj] = cache["vf"][oi].to(dev, dtype=h.dtype, non_blocking=True)

            k_i = torch.arange(Lmax, device=dev)[None, :]
            ok_full = (k_i <= t_b[:, None])[:, None, None, :]
            ok_slid = ok_full & (k_i > (t_b[:, None] - SLIDING_WINDOW))[:, None, None, :]
            neg = torch.finfo(h.dtype).min
            z0 = torch.zeros((), dtype=h.dtype, device=dev)
            mn = torch.full((), neg, dtype=h.dtype, device=dev)
            masks = {
                "full_attention": torch.where(ok_full, z0, mn),
                "sliding_attention": torch.where(ok_slid, z0, mn),
            }
            pos_ids = t_b.unsqueeze(1)
            pe = {lt: lm.rotary_emb(h, pos_ids, lt) for lt in lm.unique_layer_types}
            skv = UserDict({"sliding_attention": (ks, vs), "full_attention": (kf, vf)})

            for off, li in enumerate(range(sl, n_layers)):
                layer = lm.layers[li]
                lt = lm.config.layer_types[li]
                if li in h_norm_store or li in attn_by_layer:
                    h_ln = layer.input_layernorm(h)
                    if li in h_norm_store:
                        h_np = h_ln[:, 0, :].float().cpu().numpy()
                        for j, oi in enumerate(b_idx):
                            h_norm_store[li][oi] = h_np[j]
                    if li in attn_by_layer and span_list is not None:
                        sa = layer.self_attn
                        cos, sin = pe[lt]
                        q = sa.q_proj(h_ln).view(B, 1, -1, int(sa.head_dim))
                        q = sa.q_norm(q)
                        q = apply_rotary_pos_emb(q, cos, sin, unsqueeze_dim=2).transpose(1, 2)
                        k_st = skv[lt][0]
                        assert int(k_st.shape[1]) == 1, k_st.shape
                        m_lt = masks[lt]
                        for hi in attn_by_layer[li]:
                            qh = q[:, hi : hi + 1, :, :].float()
                            att_l = torch.matmul(qh, k_st.float().transpose(-2, -1)) * float(sa.scaling)
                            att_l = att_l + m_lt.float()
                            probs = F.softmax(att_l, dim=-1)[:, 0, 0, :].cpu().numpy()
                            ht = _head_tag((li, hi))
                            for j, oi in enumerate(b_idx):
                                sp = span_list[oi]
                                lj = int(sp["seq_len"])
                                assert lj == int(cache["t_pos"][oi].item()) + 1, (oi, lj, int(cache["t_pos"][oi].item()) + 1)
                                pr = probs[j, :lj]
                                assert abs(float(pr.sum()) - 1.0) <= 1e-4, float(pr.sum())
                                p_g = float(pr[sp["pos_gold"]])
                                p_m = float(pr[sp["pos_mid"]])
                                p_c = float(pr[sp["pos_comp"]])
                                p_ol = float(pr[sp["pos_other_last"]]) if sp["pos_other_last"] >= 0 else 0.0
                                p_or = float(sum(pr[p_] for p_ in sp["pos_other_rest"]))
                                p_ri = float(sum(pr[p_] for p_ in sp["pos_row_idx_digits"]))
                                p_sum = p_g + p_m + p_c + p_ol + p_or + p_ri
                                assert p_sum <= 1.0 + 1e-4, p_sum
                                p_ge = float(pr[sp["pos_gold_end"]])
                                gr0, gr1 = sp["gold_row_span"]
                                p_gr_full = float(pr[gr0 : gr1 + 1].sum())
                                ol0, ol1 = sp["other_last_row_span"]
                                p_ol_full = float(pr[ol0 : ol1 + 1].sum()) if ol0 >= 0 else 0.0
                                attn_mass[ht][oi] = [
                                    p_g, p_m, p_c, p_ol, p_or, p_ri, max(0.0, 1.0 - p_sum),
                                    p_ge, p_gr_full, p_ol_full,
                                ]
                h = layer(h, ple[:, off : off + 1, :], shared_kv_states=skv, position_embeddings=pe[lt], attention_mask=masks[lt], position_ids=pos_ids)

            h_fin = lm.norm(h)[:, 0, :]
            logits = gp_mod.apply_softcap(F.linear(h_fin.to(W_lm.dtype), W_lm).float(), sc)
            t1_b = logits.argmax(dim=-1).cpu().numpy()
            for j, oi in enumerate(b_idx):
                top1[oi] = int(t1_b[j])
            del h, h_fin, logits, ks, vs, kf, vf

    return {"top1": top1, "h_norm": h_norm_store, "attn_mass": attn_mass}


def _build_all_960_items(gtok: Any, d10_tids: list[int]) -> list[dict[str, Any]]:
    """Build exact 960 table/kv items (320 table_rows_2 + 4x160 Item V) with verified token spans."""
    recs, sl, _, _ = g2s1_mod.build_g1_eval_records(gtok)
    v_items = abv_mod.generate_item_v_dataset(abv_mod.SEED_V_GEN, abv_mod.N_PER_CELL)
    v_p_sha = hashlib.sha256("\x00".join(x["raw_prompt"] for x in v_items).encode("utf-8")).hexdigest()
    v_a_sha = hashlib.sha256("".join(x["ans_str"] for x in v_items).encode("utf-8")).hexdigest()
    assert v_p_sha == EXPECTED_V_PROMPTS_SHA and v_a_sha == EXPECTED_V_ANSWERS_SHA

    items: list[dict[str, Any]] = []
    for cn, is_rec in (("s3a:table_rows_not_recent", False), ("s3a:table_rows_recent", True)):
        for idx in sl[cn]:
            r = recs[idx]
            raw_p = gtok.decode(r["ids_raw"][1:], skip_special_tokens=False)
            parsed = parse_raw_table_kv_char_spans(raw_p, "table_rows_2", str(r["ans_str"]), str(r["mid_str"]), str(r["comp_str"]), is_rec)
            ids_pri = list(r["ids_pri"])
            ids_raw = list(r["ids_raw"])
            sp_pri = map_char_spans_to_token_positions(raw_p, ids_pri, parsed, gtok, d10_tids)
            sp_raw = map_char_spans_to_token_positions(raw_p, ids_raw, parsed, gtok, d10_tids)
            items.append({
                "fmt": "table_rows_2",
                "is_recent": is_rec,
                "ans_str": str(r["ans_str"]),
                "mid_str": str(r["mid_str"]),
                "comp_str": str(r["comp_str"]),
                "ans_tid": int(r["ans_tid"]),
                "ids_pri": ids_pri,
                "ids_raw": ids_raw,
                "span_pri": sp_pri,
                "span_raw": sp_raw,
            })

    for cell in ("V:T1_table_near", "V:T2_table_markdown", "V:T3_table_csv", "V:K1_kv_set_log"):
        sub = [x for x in v_items if x["cell"] == cell]
        assert len(sub) == 160
        for x in sub:
            is_rec = str(x["subtag"]).startswith("recent_")
            raw_p = str(x["raw_prompt"])
            parsed = parse_raw_table_kv_char_spans(raw_p, cell, str(x["ans_str"]), str(x["mid_str"]), str(x["comp_str"]), is_rec)
            ids_pri = g1_mod.encode_primary(gtok, raw_p)
            ids_raw = g1_mod.encode_raw(gtok, raw_p)
            sp_pri = map_char_spans_to_token_positions(raw_p, ids_pri, parsed, gtok, d10_tids)
            sp_raw = map_char_spans_to_token_positions(raw_p, ids_raw, parsed, gtok, d10_tids)
            items.append({
                "fmt": cell,
                "is_recent": is_rec,
                "ans_str": str(x["ans_str"]),
                "mid_str": str(x["mid_str"]),
                "comp_str": str(x["comp_str"]),
                "ans_tid": int(d10_tids[int(x["ans_str"])]),
                "ids_pri": ids_pri,
                "ids_raw": ids_raw,
                "span_pri": sp_pri,
                "span_raw": sp_raw,
            })

    assert len(items) == 960
    return items


def _unit_test_kv14() -> None:
    import torch
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

    rng = np.random.default_rng(SEED_KV14_VAL_CV)
    # 1. PCA-64 effective rank
    A = rng.standard_normal((200, 32))
    pr = pca_effective_rank_64(A)
    assert 15.0 <= pr["pr_all"] <= 32.0 and abs(pr["var_top32"] - 1.0) <= 1e-9

    # 2. Subspace-restricted orthogonal Procrustes: BOTH full-rank rotation recovery AND rank-3 self-alignment == exact I!
    M_rand = rng.standard_normal((16, 16))
    Q_true, _ = np.linalg.qr(M_rand)
    X_s = rng.standard_normal((40, 16)) + 2.5
    X_t = (X_s - 2.5) @ Q_true - 1.3
    ms, mt, Q_est = subspace_orthogonal_procrustes_align(X_s, X_t)
    recon = (X_s - ms[None, :]) @ Q_est + mt[None, :]
    assert float(np.max(np.abs(recon - X_t))) <= 1e-10
    assert float(np.max(np.abs(Q_est.T @ Q_est - np.eye(16)))) <= 1e-10

    # Critical rank-deficient test (Finding #2): (4, 64) self-alignment MUST give exact identity I!
    C4 = rng.standard_normal((4, 64))
    ms4, mt4, Q4 = subspace_orthogonal_procrustes_align(C4, C4)
    assert float(np.linalg.norm(Q4 - np.eye(64))) <= 1e-10, float(np.linalg.norm(Q4 - np.eye(64)))
    assert float(np.max(np.abs(Q4.T @ Q4 - np.eye(64)))) <= 1e-10
    # And rank-3 known rotation on (4, 64) preserves orthogonal complement exactly!
    C4_rot = (C4 - C4.mean(0, keepdims=True)) @ np.linalg.qr(rng.standard_normal((64, 64)))[0]
    ms4r, mt4r, Q4r = subspace_orthogonal_procrustes_align(C4, C4_rot)
    assert float(np.max(np.abs(((C4 - ms4r) @ Q4r + mt4r) - C4_rot))) <= 1e-10
    assert float(np.max(np.abs(Q4r.T @ Q4r - np.eye(64)))) <= 1e-10

    # 3. Ridge multiclass separable accuracy
    Xc = np.vstack([rng.standard_normal((30, 8)) + np.eye(8)[c] * 4.0 for c in range(3)])
    yc = np.repeat(np.arange(3), 30)
    W, b = ridge_multiclass_fit(Xc, yc, 3, lam=1.0)
    assert float((ridge_multiclass_pred(Xc, W, b) == yc).mean()) >= 0.98

    # 4. Error classifier mutually exclusive buckets
    t2d = {100 + d: str(d) for d in range(10)}
    sp = {"other_last_digits": ["8"], "other_val_digits": ["3"], "row_idx_only_digits": ["1"]}
    assert classify_table_kv_error(107, "7", "5", "2", sp, t2d) == "gold"
    assert classify_table_kv_error(105, "7", "5", "2", sp, t2d) == "mid_asked"
    assert classify_table_kv_error(102, "7", "5", "2", sp, t2d) == "comp_earliest_asked"
    assert classify_table_kv_error(108, "7", "5", "2", sp, t2d) == "other_last_row_val"
    assert classify_table_kv_error(103, "7", "5", "2", sp, t2d) == "other_row_val"
    assert classify_table_kv_error(101, "7", "5", "2", sp, t2d) == "row_index_digit_only"
    assert classify_table_kv_error(109, "7", "5", "2", sp, t2d) == "digit_not_in_prompt"
    assert classify_table_kv_error(999, "7", "5", "2", sp, t2d) == "non_digit"

    # 5. Exact forward/inverse RoPE identity test (full & partial RoPE)
    x_t = torch.from_numpy(rng.standard_normal((12, 16)).astype(np.float32))
    ang = rng.uniform(-3.0, 3.0, size=(12, 8)).astype(np.float32)
    ang[:, 4:] = 0.0
    cos_np = np.concatenate([np.cos(ang), np.cos(ang)], axis=-1)
    sin_np = np.concatenate([np.sin(ang), np.sin(ang)], axis=-1)
    x_rot = apply_rotary_pos_emb(x_t.unsqueeze(1), torch.from_numpy(cos_np), torch.from_numpy(sin_np), unsqueeze_dim=1)[:, 0, :].numpy()
    h2 = 8
    rot_h = np.concatenate([-x_rot[:, h2:], x_rot[:, :h2]], axis=-1)
    x_rec = x_rot * cos_np - rot_h * sin_np
    assert float(np.max(np.abs(x_rec - x_t.numpy()))) <= 1e-6


def mode_self_test() -> None:
    from transformers import AutoTokenizer

    _unit_test_kv14()
    assert REV_E2B_IT == EXPECTED_REV_E2B_IT
    w3s_mod.assert_gpu_power_cap_le_300w(300.01)

    dpm = _delta_paths_3builds()
    for arm, heads, n_p in (
        ("U6B@500", UNION6, EXPECTED_U6_PARAMS),
        ("W3@1000", UNION6, EXPECTED_U6_PARAMS),
        ("Y_SPEC4@500", SPEC4, EXPECTED_SPEC4_PARAMS),
    ):
        for s in SEEDS_3:
            dp = dpm[arm][s]
            assert dp.is_file() and old_s2.sha256_file(dp) == EXPECTED_DELTA_SHAS[arm][s], (arm, s, dp)
            itm_mod.assert_q_row_only(dp, heads, n_p)

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    d10_tids = [int(gtok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)]
    abv_mod._verify_d10_tids(gtok, d10_tids)
    items = _build_all_960_items(gtok, d10_tids)
    assert len(items) == 960
    # Verify causal row_end ordering on T1 (pos_gold_end > pos_gold strictly on 100% of T1 items!)
    t1_items = [x for x in items if x["fmt"] == "V:T1_table_near"]
    assert all(x["span_pri"]["pos_gold_end"] > x["span_pri"]["pos_gold"] for x in t1_items)
    assert all(x["span_raw"]["pos_gold_end"] > x["span_raw"]["pos_gold"] for x in t1_items)
    _assert_no_privacy_leak(Path(__file__).read_text(encoding="utf-8"), "self_script")
    print(
        "SELF_TEST_OK: KV14 v2 unit tests (PCA/subspace-Procrustes-rank3-identity/ridge/error/RoPE) passed | "
        "960x2=1,920 exact digit+row_end+full_row token spans 100% verified (100% digit-completeness) | "
        "T1 causal pos_gold_end > pos_gold verified 160/160 | 9/9 deltas verified | power cap <= 300 W | privacy clean."
    )


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    t0 = time.time()
    assert platform.system() == "Linux", "HARD_BLOCK: runs on Linux CUDA host!"
    assert torch.cuda.is_available()
    assert REV_E2B_IT == EXPECTED_REV_E2B_IT
    pwr_cap_w = w3s_mod.assert_gpu_power_cap_le_300w(300.01)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    rep_path = Path(args.report_path) if args.report_path else default_report_path()
    assert "paper" not in rep_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    rep_path.parent.mkdir(parents=True, exist_ok=True)

    dpm = _delta_paths_3builds()
    dq_loaded: dict[str, dict[int, dict[tuple[int, int], Any]]] = {}
    for arm, heads, n_p in (
        ("U6B@500", UNION6, EXPECTED_U6_PARAMS),
        ("W3@1000", UNION6, EXPECTED_U6_PARAMS),
        ("Y_SPEC4@500", SPEC4, EXPECTED_SPEC4_PARAMS),
    ):
        dq_loaded[arm] = {}
        for s in SEEDS_3:
            dp = dpm[arm][s]
            assert dp.is_file() and old_s2.sha256_file(dp) == EXPECTED_DELTA_SHAS[arm][s]
            itm_mod.assert_q_row_only(dp, heads, n_p)
            dq, _, _ = d0_mod.load_delta_dq(dp)
            assert set(dq.keys()) == set(heads)
            dq_loaded[arm][s] = {lh: dq[lh].detach().to(torch.float32).cpu().clone() for lh in heads}

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    d10_tids = [int(gtok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)]
    abv_mod._verify_d10_tids(gtok, d10_tids)
    tid_to_digit = {int(d10_tids[d]): str(d) for d in range(10)}
    items = _build_all_960_items(gtok, d10_tids)

    fmt_idxs = {f: np.asarray([i for i, x in enumerate(items) if x["fmt"] == f], dtype=np.int64) for f in FORMATS_5}
    is_rec_arr = np.asarray([bool(x["is_recent"]) for x in items], dtype=bool)
    ans_digit_arr = np.asarray([int(x["ans_str"]) for x in items], dtype=np.int64)

    # Deterministic paired other-row ordinal chosen ONCE per item (Finding #11: paired across forms & layers!)
    rng_other = np.random.default_rng(SEED_KV14_OTHER)
    other_choice_idx = np.zeros(len(items), dtype=np.int64)
    for i, x in enumerate(items):
        sp = x["span_pri"]
        n_other = (1 if sp["pos_other_last"] >= 0 else 0) + len(sp["pos_other_rest"])
        other_choice_idx[i] = int(rng_other.integers(0, n_other))

    print(f"[KV14] Loading google/gemma-4-E2B-it@{REV_E2B_IT[:12]} (TF32=False, eager, pwr_cap={pwr_cap_w:.1f}W)...", flush=True)
    model, lm, _, _, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    del p
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "eager")
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    sc_val = float(softcap)
    assert abs(sc_val - 30.0) < 1e-6
    assert lm.config.layer_types[24] == "full_attention" and lm.config.layer_types[18] == "sliding_attention"
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, ALL_TRACKED_LAYERS)

    t_c = time.time()
    c15_by_form = {
        "primary": tb_mod.cache_single_token_prefix(lm, [x["ids_pri"] for x in items], START_LAYER, dev, batch_size=64),
        "raw": tb_mod.cache_single_token_prefix(lm, [x["ids_raw"] for x in items], START_LAYER, dev, batch_size=64),
    }
    spans_by_form = {
        "primary": [x["span_pri"] for x in items],
        "raw": [x["span_raw"] for x in items],
    }
    print(f"  [PREFIX CACHE READY] 960x2=1,920 items cached in {time.time() - t_c:.1f} s", flush=True)

    # ==== PART A & C: Untouched + 3 trained builds (3 seeds each) error anatomy + live attention ====
    print("[PART A & C] Running untouched + U6B@500 + W3@1000 + Y_SPEC4@500 (3 seeds each)...", flush=True)
    unt_out: dict[str, dict[str, Any]] = {}
    for fm in ("primary", "raw"):
        unt_out[fm] = replay_and_capture_head_attn_and_preds(
            lm, W_lm, sc_val, c15_by_form[fm], dev,
            capture_h_layers=(18, 24),
            capture_attn_heads=ALL_TRACKED_HEADS,
            span_list=spans_by_form[fm],
            batch_size=64,
        )

    def _summarize_error_and_attn(
        preds_seeds: list[np.ndarray],
        attn_seeds: list[dict[str, np.ndarray]],
        fm: str,
    ) -> dict[str, Any]:
        sp_list = spans_by_form[fm]
        out_f: dict[str, Any] = {}
        for fmt in FORMATS_5:
            ix = fmt_idxs[fmt]
            rec_sub = [i for i in ix if is_rec_arr[i]]
            nr_sub = [i for i in ix if not is_rec_arr[i]]
            buckets_split: dict[str, Any] = {}
            for sname, sub_ix in (("all", ix.tolist()), ("recent", rec_sub), ("not_recent", nr_sub)):
                cnt = {b: 0 for b in ERROR_BUCKETS}
                n_nonempty_ri_only = 0
                n_pred_any_ridx = 0
                n_wrong_pred_any_ridx = 0
                n_wrong = 0
                tot = len(sub_ix) * len(preds_seeds)
                for p_arr in preds_seeds:
                    for i in sub_ix:
                        x = items[i]
                        sp = sp_list[i]
                        bk = classify_table_kv_error(int(p_arr[i]), x["ans_str"], x["mid_str"], x["comp_str"], sp, tid_to_digit)
                        cnt[bk] += 1
                        if len(sp["row_idx_only_digits"]) > 0:
                            n_nonempty_ri_only += 1
                        ds = tid_to_digit.get(int(p_arr[i]))
                        in_ridx = ds is not None and ds in sp["row_idx_all_digits"]
                        if in_ridx:
                            n_pred_any_ridx += 1
                        if bk != "gold":
                            n_wrong += 1
                            if in_ridx:
                                n_wrong_pred_any_ridx += 1
                buckets_split[sname] = {
                    "n_obs": tot,
                    "rates": {b: round(cnt[b] / float(max(1, tot)), 5) for b in ERROR_BUCKETS},
                    "frac_items_with_nonempty_row_idx_only": round(n_nonempty_ri_only / float(max(1, tot)), 5),
                    "pred_matches_any_row_idx_digit": round(n_pred_any_ridx / float(max(1, tot)), 5),
                    "wrong_pred_matches_any_row_idx_digit": round(n_wrong_pred_any_ridx / float(max(1, n_wrong)), 5) if n_wrong > 0 else 0.0,
                }
            att_h: dict[str, Any] = {}
            for lh in ALL_TRACKED_HEADS:
                ht = _head_tag(lh)
                att_h[ht] = {}
                for sname, sub_ix in (("all", ix.tolist()), ("recent", rec_sub), ("not_recent", nr_sub)):
                    m_v = np.mean([a[ht][sub_ix] for a in attn_seeds], axis=0).mean(axis=0)
                    att_h[ht][sname] = {k: round(float(m_v[j]), 5) for j, k in enumerate(ATTN_BUCKET_KEYS)}
            out_f[fmt] = {"error_anatomy": buckets_split, "head_attn_mass": att_h}
        return out_f

    part_ac: dict[str, dict[str, Any]] = {"primary": {}, "raw": {}}
    for fm in ("primary", "raw"):
        part_ac[fm]["UNTOUCHED"] = _summarize_error_and_attn([unt_out[fm]["top1"]], [unt_out[fm]["attn_mass"]], fm)

    for arm, heads in (("U6B@500", UNION6), ("W3@1000", UNION6), ("Y_SPEC4@500", SPEC4)):
        for fm in ("primary", "raw"):
            p_seeds, a_seeds = [], []
            for s in SEEDS_3:
                ix_mod.apply_dq_dict_exact(lm, orig_snap, dq_loaded[arm][s])
                assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(heads))[
                    "untargeted_q_o_and_donor_k_exact_match"
                ] is True
                res = replay_and_capture_head_attn_and_preds(
                    lm, W_lm, sc_val, c15_by_form[fm], dev,
                    capture_h_layers=(),
                    capture_attn_heads=ALL_TRACKED_HEADS,
                    span_list=spans_by_form[fm],
                    batch_size=64,
                )
                old_s2.restore_q_weights_any_hd(lm, orig_snap)
                p_seeds.append(res["top1"])
                a_seeds.append(res["attn_mass"])
            part_ac[fm][arm] = _summarize_error_and_attn(p_seeds, a_seeds, fm)
            t1_acc = part_ac[fm][arm]["V:T1_table_near"]["error_anatomy"]["all"]["rates"]["gold"]
            t2_acc = part_ac[fm][arm]["V:T2_table_markdown"]["error_anatomy"]["all"]["rates"]["gold"]
            t1_ol = part_ac[fm][arm]["V:T1_table_near"]["error_anatomy"]["not_recent"]["rates"]["other_last_row_val"]
            t2_ol = part_ac[fm][arm]["V:T2_table_markdown"]["error_anatomy"]["not_recent"]["rates"]["other_last_row_val"]
            t1_cmp = part_ac[fm][arm]["V:T1_table_near"]["error_anatomy"]["not_recent"]["rates"]["comp_earliest_asked"]
            t2_cmp = part_ac[fm][arm]["V:T2_table_markdown"]["error_anatomy"]["not_recent"]["rates"]["comp_earliest_asked"]
            print(
                f"  [{arm:11s} {fm:7s}] T1={t1_acc:.4f} (nr_last={t1_ol:.3f}, nr_comp={t1_cmp:.3f}) | "
                f"T2={t2_acc:.4f} (nr_last={t2_ol:.3f}, nr_comp={t2_cmp:.3f})",
                flush=True,
            )

    # Live parity gate against pinned primary T1+T2 references (Finding #8c)
    t1t2_parity: dict[str, Any] = {}
    for arm, ref_v in EXPECTED_T1T2_PRI_REFS.items():
        obs_v = 0.5 * (
            part_ac["primary"][arm]["V:T1_table_near"]["error_anatomy"]["all"]["rates"]["gold"]
            + part_ac["primary"][arm]["V:T2_table_markdown"]["error_anatomy"]["all"]["rates"]["gold"]
        )
        diff = abs(obs_v - ref_v)
        assert diff <= 0.025, (arm, obs_v, ref_v, diff)
        t1t2_parity[arm] = {"obs_eager_replay": round(obs_v, 5), "ref_sdpa": round(ref_v, 5), "abs_diff": round(diff, 5)}
    print(f"  [LIVE T1+T2 PARITY OK] { {k: v['abs_diff'] for k, v in t1t2_parity.items()} }", flush=True)

    # Capture exact Gemma-4 RoPE tables, frozen q_norm weights/eps, scalings, AND untouched L24H7/L18H7 Q-rows!
    max_pos_all = max(int(c15_by_form[fm]["t_pos"].max().item()) for fm in ("primary", "raw")) + 2
    pos_grid = torch.arange(max_pos_all, device=dev, dtype=torch.long).unsqueeze(0)
    h_dummy = torch.zeros((1, max_pos_all, int(lm.config.hidden_size)), dtype=torch.float32, device=dev)
    rope_table: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for lt in ("full_attention", "sliding_attention"):
        cs, sn = lm.rotary_emb(h_dummy, pos_grid, lt)
        rope_table[lt] = (cs[0].detach().float().cpu().numpy(), sn[0].detach().float().cpu().numpy())

    sa24 = lm.layers[24].self_attn
    sa18 = lm.layers[18].self_attn
    head_specs = {
        "full_attention": {
            "scaling": float(sa24.scaling),
            "q_norm_weight": sa24.q_norm.weight.detach().float().cpu().numpy().copy(),
            "q_norm_eps": float(getattr(sa24.q_norm, "eps", getattr(sa24.q_norm, "variance_epsilon", 1e-6))),
            # Untouched L24H7 Q-rows transposed to [D_h=1536, D_k=512]
            "W_init_head": sa24.q_proj.weight.detach()[7 * 512 : 8 * 512, :].float().cpu().numpy().T.copy(),
            "init_head_name": "L24H7",
        },
        "sliding_attention": {
            "scaling": float(sa18.scaling),
            "q_norm_weight": sa18.q_norm.weight.detach().float().cpu().numpy().copy(),
            "q_norm_eps": float(getattr(sa18.q_norm, "eps", getattr(sa18.q_norm, "variance_epsilon", 1e-6))),
            # Untouched L18H7 Q-rows transposed to [D_h=1536, D_k=256]
            "W_init_head": sa18.q_proj.weight.detach()[7 * 256 : 8 * 256, :].float().cpu().numpy().T.copy(),
            "init_head_name": "L18H7",
        },
    }
    assert head_specs["full_attention"]["q_norm_weight"].shape == (512,)
    assert head_specs["sliding_attention"]["q_norm_weight"].shape == (256,)
    del pos_grid, h_dummy, sa24, sa18, orig_snap, W_lm, lm_head, lm, model
    gc.collect()
    torch.cuda.empty_cache()

    def _unrotate_keys_np(k_mat: np.ndarray, cos_tab: np.ndarray, sin_tab: np.ndarray, seq_len: int) -> np.ndarray:
        L_k, D_k = k_mat.shape
        assert L_k == seq_len <= len(cos_tab), (L_k, seq_len, len(cos_tab))
        c = cos_tab[:L_k]
        s = sin_tab[:L_k]
        half = D_k // 2
        x1, x2 = k_mat[:, :half], k_mat[:, half:]
        rot_half = np.concatenate([-x2, x1], axis=-1)
        return (k_mat * c - rot_half * s).astype(np.float32, copy=False)

    # ==== PART B: Frozen L14 (full 512-d) & L13 (sliding 256-d) K/V Geometric Suite ====
    print("[PART B] Running frozen L14 & L13 K/V geometry (val + causal row_end), PCA-64, Procrustes & exact Q-ceilings...", flush=True)
    part_b: dict[str, dict[str, Any]] = {}

    for fm in ("primary", "raw"):
        c15 = c15_by_form[fm]
        sp_list = spans_by_form[fm]
        t_pos_np = c15["t_pos"].cpu().numpy()
        part_b[fm] = {}
        for kv_name, lt_name, k_key, v_key, h_layer in (
            ("L14_full_512d", "full_attention", "kf", "vf", 24),
            ("L13_sliding_256d", "sliding_attention", "ks", "vs", 18),
        ):
            cos_tab, sin_tab = rope_table[lt_name]
            hs = head_specs[lt_name]

            V_val_by_fmt: dict[str, np.ndarray] = {}
            V_end_by_fmt: dict[str, np.ndarray] = {}
            y_digit_by_fmt: dict[str, np.ndarray] = {}
            K_pca_val_by_fmt: dict[str, Any] = {}
            K_pca_end_by_fmt: dict[str, Any] = {}
            K_roles_val_by_fmt: dict[str, dict[str, np.ndarray]] = {}
            K_roles_end_by_fmt: dict[str, dict[str, np.ndarray]] = {}
            H_by_fmt: dict[str, np.ndarray] = {}
            cos_ans_by_fmt: dict[str, np.ndarray] = {}
            sin_ans_by_fmt: dict[str, np.ndarray] = {}
            Kc_vals_by_fmt: dict[str, list[np.ndarray]] = {}
            g_vals_by_fmt: dict[str, np.ndarray] = {}
            Kc_ends_by_fmt: dict[str, list[np.ndarray]] = {}
            g_ends_by_fmt: dict[str, np.ndarray] = {}
            Kc_alld_by_fmt: dict[str, list[np.ndarray]] = {}
            g_alld_by_fmt: dict[str, np.ndarray] = {}
            rec_by_fmt: dict[str, np.ndarray] = {}

            for fmt in FORMATS_5:
                ix = fmt_idxs[fmt]
                Vv, Ve = [], []
                Kv_g, Kv_m, Kv_c, Kv_o, Kv_flat = [], [], [], [], []
                Ke_g, Ke_m, Ke_c, Ke_o, Ke_flat = [], [], [], [], []
                Kc_v, g_v, Kc_e, g_e, Kc_a, g_a = [], [], [], [], [], []
                for i in ix:
                    sp = sp_list[i]
                    k_rot = c15[k_key][i].detach().cpu().float().numpy()
                    k_unrot = _unrotate_keys_np(k_rot, cos_tab, sin_tab, int(sp["seq_len"]))
                    v_mat = c15[v_key][i].detach().cpu().float().numpy()

                    Vv.append(v_mat[sp["pos_gold"]])
                    Ve.append(v_mat[sp["pos_gold_end"]])

                    other_v_pool = ([sp["pos_other_last"]] if sp["pos_other_last"] >= 0 else []) + list(sp["pos_other_rest"])
                    other_e_pool = ([sp["pos_other_last_end"]] if sp["pos_other_last_end"] >= 0 else []) + list(sp["pos_other_rest_ends"])
                    oc = int(other_choice_idx[i])
                    pick_ov = int(other_v_pool[oc])
                    pick_oe = int(other_e_pool[oc])

                    Kv_g.append(k_unrot[sp["pos_gold"]]); Kv_m.append(k_unrot[sp["pos_mid"]]); Kv_c.append(k_unrot[sp["pos_comp"]]); Kv_o.append(k_unrot[pick_ov])
                    Ke_g.append(k_unrot[sp["pos_gold_end"]]); Ke_m.append(k_unrot[sp["pos_mid_end"]]); Ke_c.append(k_unrot[sp["pos_comp_end"]]); Ke_o.append(k_unrot[pick_oe])
                    for p_ in sp["pos_all_vals"]:
                        Kv_flat.append(k_unrot[p_])
                    for p_ in sp["pos_all_row_ends"]:
                        Ke_flat.append(k_unrot[p_])

                    # Candidate set 1: pos_val only
                    p_vals = list(sp["pos_all_vals"])
                    Kc_v.append(k_rot[p_vals]); g_v.append(p_vals.index(sp["pos_gold"]))
                    # Candidate set 2: causal pos_row_end only (valid on ALL 5 formats including T1!)
                    p_ends = list(sp["pos_all_row_ends"])
                    Kc_e.append(k_rot[p_ends]); g_e.append(p_ends.index(sp["pos_gold_end"]))
                    # Candidate set 3: union of row_ends + val_digits + row_idx_digits (deduped; target = pos_gold_end on T1, pos_gold elsewhere)
                    p_union: list[int] = []
                    for p_ in (p_ends + p_vals + list(sp["pos_row_idx_digits"])):
                        if p_ not in p_union:
                            p_union.append(p_)
                    tgt_p = sp["pos_gold_end"] if fmt == "V:T1_table_near" else sp["pos_gold"]
                    Kc_a.append(k_rot[p_union]); g_a.append(p_union.index(tgt_p))

                V_val_by_fmt[fmt] = np.stack(Vv, axis=0)
                V_end_by_fmt[fmt] = np.stack(Ve, axis=0)
                y_digit_by_fmt[fmt] = ans_digit_arr[ix]
                K_pca_val_by_fmt[fmt] = pca_effective_rank_64(np.stack(Kv_flat, axis=0))
                K_pca_end_by_fmt[fmt] = pca_effective_rank_64(np.stack(Ke_flat, axis=0))
                K_roles_val_by_fmt[fmt] = {"gold": np.stack(Kv_g), "mid": np.stack(Kv_m), "comp": np.stack(Kv_c), "other_sample": np.stack(Kv_o)}
                K_roles_end_by_fmt[fmt] = {"gold": np.stack(Ke_g), "mid": np.stack(Ke_m), "comp": np.stack(Ke_c), "other_sample": np.stack(Ke_o)}
                H_by_fmt[fmt] = unt_out[fm]["h_norm"][h_layer][ix]
                cos_ans_by_fmt[fmt] = cos_tab[t_pos_np[ix]]
                sin_ans_by_fmt[fmt] = sin_tab[t_pos_np[ix]]
                Kc_vals_by_fmt[fmt] = Kc_v; g_vals_by_fmt[fmt] = np.asarray(g_v, dtype=np.int64)
                Kc_ends_by_fmt[fmt] = Kc_e; g_ends_by_fmt[fmt] = np.asarray(g_e, dtype=np.int64)
                Kc_alld_by_fmt[fmt] = Kc_a; g_alld_by_fmt[fmt] = np.asarray(g_a, dtype=np.int64)
                rec_by_fmt[fmt] = is_rec_arr[ix]

            b1_val = eval_value_digit_probes(V_val_by_fmt, y_digit_by_fmt)
            b1_end = eval_value_digit_probes(V_end_by_fmt, y_digit_by_fmt)
            b3_val = eval_key_occurrence_and_binding(K_roles_val_by_fmt)
            b3_end = eval_key_occurrence_and_binding(K_roles_end_by_fmt)

            b4_vals = run_qrow_bilinear_ceiling_suite(
                H_by_fmt, cos_ans_by_fmt, sin_ans_by_fmt, Kc_vals_by_fmt, g_vals_by_fmt, rec_by_fmt,
                dev, hs["scaling"], hs["q_norm_weight"], hs["q_norm_eps"], W_init_f32=None,
            )
            b4_ends = run_qrow_bilinear_ceiling_suite(
                H_by_fmt, cos_ans_by_fmt, sin_ans_by_fmt, Kc_ends_by_fmt, g_ends_by_fmt, rec_by_fmt,
                dev, hs["scaling"], hs["q_norm_weight"], hs["q_norm_eps"], W_init_f32=None,
            )
            b4_union = run_qrow_bilinear_ceiling_suite(
                H_by_fmt, cos_ans_by_fmt, sin_ans_by_fmt, Kc_alld_by_fmt, g_alld_by_fmt, rec_by_fmt,
                dev, hs["scaling"], hs["q_norm_weight"], hs["q_norm_eps"], W_init_f32=None,
            )
            b4_ends_pretrained_delta = run_qrow_bilinear_ceiling_suite(
                H_by_fmt, cos_ans_by_fmt, sin_ans_by_fmt, Kc_ends_by_fmt, g_ends_by_fmt, rec_by_fmt,
                dev, hs["scaling"], hs["q_norm_weight"], hs["q_norm_eps"], W_init_f32=hs["W_init_head"],
            )

            part_b[fm][kv_name] = {
                "h_input_layer": h_layer,
                "scaling": hs["scaling"],
                "q_norm_eps": hs["q_norm_eps"],
                "init_head_for_delta_companion": hs["init_head_name"],
                "B1_value_digit_readout_at_pos_val": b1_val,
                "B1_value_digit_readout_at_pos_row_end": b1_end,
                "B2_key_pca64_at_pos_val": K_pca_val_by_fmt,
                "B2_key_pca64_at_pos_row_end": K_pca_end_by_fmt,
                "B3_key_occurrence_and_binding_at_pos_val": b3_val,
                "B3_key_occurrence_and_binding_at_pos_row_end": b3_end,
                "B4_qrow_ceiling_pos_val_only": b4_vals,
                "B4_qrow_ceiling_causal_pos_row_end": b4_ends,
                "B4_qrow_ceiling_union_all_candidates": b4_union,
                "B4_qrow_ceiling_causal_row_end_from_pretrained_head": b4_ends_pretrained_delta,
            }
            pf_e = b4_ends["per_format"]
            pf_v = b4_vals["per_format"]
            print(
                f"  [PART B {fm:7s} {kv_name:16s}] V_end(T1)={b1_end['V:T1_table_near']['within_5fold_oof_acc']:.3f} "
                f"(zs={b1_end['V:T1_table_near']['zero_shot_from_table_rows_2']:.3f}) | "
                f"Q-ceil(row_end) OOF: tbl2={pf_e['table_rows_2']['within_5fold_oof_all']:.3f} "
                f"T1={pf_e['V:T1_table_near']['within_5fold_oof_all']:.3f} "
                f"T2={pf_e['V:T2_table_markdown']['within_5fold_oof_all']:.3f} "
                f"T3={pf_e['V:T3_table_csv']['within_5fold_oof_all']:.3f} "
                f"K1={pf_e['V:K1_kv_set_log']['within_5fold_oof_all']:.3f} | "
                f"LOFO(row_end): T1={pf_e['V:T1_table_near']['lofo_4formats_to_fmt_all']:.3f} "
                f"T2={pf_e['V:T2_table_markdown']['lofo_4formats_to_fmt_all']:.3f} | "
                f"Q-ceil(val) T1={pf_v['V:T1_table_near']['within_5fold_oof_all']:.3f} T2={pf_v['V:T2_table_markdown']['within_5fold_oof_all']:.3f}",
                flush=True,
            )

    gc.collect()
    torch.cuda.empty_cache()
    post_vram_mb = round(float(torch.cuda.memory_allocated() / (1024.0 * 1024.0)), 3)

    for arm in ("U6B@500", "W3@1000", "Y_SPEC4@500"):
        for s in SEEDS_3:
            assert old_s2.sha256_file(dpm[arm][s]) == EXPECTED_DELTA_SHAS[arm][s], (arm, s)

    report = {
        "status": "COMPLETED_OK",
        "schema_version": "item_kv14_frozen_key_alignment_v2",
        "experiment": "item_kv14_frozen_l13_l14_kv_alignment_and_qrow_ceiling",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "open_book_disclaimer": "Exploratory forward-only diagnostic; 0 training; 0 paper/ diffs.",
        "zero_text_stored": True,
        "q_row_only_deltas_asserted": True,
        "all_9_upstream_deltas_verified_post_run": True,
        "allow_tf32": False,
        "gpu_power_cap_watts_verified": pwr_cap_w,
        "seeds": {
            "val_cv": SEED_KV14_VAL_CV,
            "role_cv": SEED_KV14_ROLE_CV,
            "qceil_cv": SEED_KV14_QCEIL_CV,
            "qprobe": SEED_KV14_QPROBE,
            "other_choice": SEED_KV14_OTHER,
            "model_seeds": list(SEEDS_3),
        },
        "upstream_delta_shas_verified": EXPECTED_DELTA_SHAS,
        "live_primary_t1t2_parity_vs_sdpa": t1t2_parity,
        "part_ac_error_and_live_attention": part_ac,
        "part_b_frozen_kv_geometry": part_b,
        "post_unload_vram_mb": post_vram_mb,
        "elapsed_sec": round(time.time() - t0, 2),
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }

    txt = json.dumps(report, indent=2, allow_nan=False)
    _assert_no_privacy_leak(txt, "final_report_json")
    rep_path.write_text(txt + "\n", encoding="utf-8")
    rep_sha = old_s2.sha256_file(rep_path)
    print(
        f"\n[ITEM KV14 DONE] report={rep_path.name} ({len(txt)} B, sha={rep_sha[:12]}) | "
        f"elapsed={report['elapsed_sec']:.1f}s | post_vram={post_vram_mb} MB",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Item KV14 v2: Frozen L13/L14 K/V alignment, exact-RoPE Q-row ceiling & error/attention anatomy.")
    ap.add_argument("--mode", choices=["self_test", "run"], default="self_test")
    ap.add_argument("--report-path", default="")
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
