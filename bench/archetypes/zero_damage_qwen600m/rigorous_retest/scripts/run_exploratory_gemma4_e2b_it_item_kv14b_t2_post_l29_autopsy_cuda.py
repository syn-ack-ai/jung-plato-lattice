#!/usr/bin/env python3
"""Item KV14b: Post-L29 T2 Chat-Wrapper Autopsy — Wrong-Answer Identity Forensics,
21-Depth Logit Lens + Residual RMS Norms, Exact 201-Component Linear DLA (Pre- & Post-RMSNorm),
Bidirectional raw <-> primary Patching, and Out-of-Sample Causal Knockout Screen (0 training).

Exploratory open-book diagnostic on google/gemma-4-E2B-it@4adf15748de9e1a0097b6274cee9c15836c41c37
(TF32 disabled, zero paper/ diffs, zero raw prompt/reply/token text stored).

Motivation (from Item KV14, 0de4b3b):
  On V:T2_table_markdown, W3@1000's L24-L29 choosing heads ALREADY focus on the gold row/value
  identically in primary (chat-wrapped) and raw forms (L27H7 0.848 vs 0.824, L29H1 0.804 vs 0.812,
  L29H5 0.764 vs 0.832, row-index attention <= 0.004), yet output accuracy crashes -33.5 pp
  from 0.8333 (raw) to 0.4979 (primary), dumping 34.6% of predictions into other_row_val.

Four surgical diagnostics across V:T2_table_markdown (160 items, primary focus),
V:T1_table_near (160 items), and table_rows_2 (320 items), in BOTH primary & raw forms:
  Part 1 — Exact Wrong-Answer Identity Forensics (UNTOUCHED, U6B@500, W3@1000, Y_SPEC4@500):
    Exact paired raw-vs-primary confusion (both_right, raw_only_right, pri_only_right, both_wrong),
    exact digit histogram (0..9), and non-exclusive structural identity checks against BOTH
    uniform 1/8 = 0.125 non-gold chance AND empirical marginal-calibrated chance:
      - pred == gold_row_num (#k of the gold row itself, on items with gold_row_num in 1..9 != gold)
      - pred == mid_row_num / comp_row_num / last_row_num (N_rows)
      - pred == val(gold_row - 1) / val(gold_row + 1) / val(row_0)
  Part 2 — Exact 21-Depth Logit Lens + Residual RMS Norms (L15_in, L15..L34_out):
    Exact Gemma-4 final RMSNorm + lm_head + softcap(30.0) and RMS(h_l) at every depth L15_in..L34_out
    on all 4 builds (T2, T1, table_rows_2; primary & raw), plus dedicated tracking of W3@1000's
    T2 raw_only_right drop subset (gold acc, gold_row_num acc, final_wrong acc, mean_h_rms, and
    mean margin logit[gold] - logit[wrong_final]).
  Part 3 — Exact Linear Direct Logit Attribution (DLA) of ALL 201 Components (L15..L34):
    Exact Gemma-4 residual recursion with frozen per-layer post-attention RMSNorm scales,
    post-feedforward norms, per-layer inputs (PLE), cumulative layer_scalar products S_after[l],
    and final RMSNorm scale, decomposing pre-softcap digit logits (0..9) into:
      L15_in (1) + 160 heads (L15..L34 x H0..H7) + 20 MLPs + 20 PLEs = 201 components.
    Strict exactness gates: algebraic fp32 linearity <= 1e-3 AND 60-step bf16-vs-fp32 pre-softcap
    digit-logit sum diff <= 0.35 max / <= 0.08 mean (observed ~0.15 max on ~30-logit pre-softcap scale).
    Computes BOTH norm-scaled (exact additive pre-softcap logit) AND pre-final-RMSNorm
    (unscaled = DLA * RMS(h_34)) primary vs raw differential DLA on W3@1000 T2 raw_only_right
    items — locked to the EXACT identical (gold, primary_wrong_digit) pair across forms!
    Separates norm dilution, attenuated L27-L29 writes, L29H0/L34 gold suppression, and L30-L34
    wrong-digit overwrites; logs attention mass of top culprits, L29H0, UNION6, and all 8 L34 heads.
  Part 4 — Causal Verification (W3@1000, 3 seeds):
    (4a) Bidirectional raw <-> primary single-token h_ans patching at L15_in, L20, L24, L27, L29.
    (4b) Out-of-sample (deterministic stratified 40-rec / 40-nr ranking split -> disjoint 40-rec /
         40-nr OOS verification split) causal zero-ablation of top-5 differential culprit heads
         (solo + cumulative top-2/3/5), dedicated KO_L29H0, top-3 L30..L34 culprits, plus
         whole-block L30..L34 attn / MLP / PLE and L34-all-heads knockouts, evaluated on T2, T1,
         and table_rows_2 (primary & raw).

Hardware & safety:
  300 W cap (refuse GPU work if > 300 W), 2 s watchdog, TF32 off, zero_text_stored = True,
  Q-row-only assert on all 9 loaded deltas, 0 paper/ diffs, privacy firewall enforced.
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

import run_exploratory_gemma4_e2b_it_audit_b_and_item_v_cuda as abv_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_kv14_frozen_key_alignment_cuda as kv14_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_m_swap3_spec4_cuda as itm_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w3s_small_dolly64_kfac_cuda as w3s_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_x_head_ablation_and_p1_cuda as ix_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testb_replay_fisher_cuda as tb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testd_d0_curvature_cuda as d0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402

REV_E2B_IT = kv14_mod.REV_E2B_IT
EXPECTED_REV_E2B_IT = kv14_mod.EXPECTED_REV_E2B_IT
START_LAYER = int(kv14_mod.START_LAYER)
SLIDING_WINDOW = int(kv14_mod.SLIDING_WINDOW)
SEEDS_3: tuple[int, int, int] = kv14_mod.SEEDS_3
UNION6 = kv14_mod.UNION6
SPEC4 = kv14_mod.SPEC4
ALL_TRACKED_LAYERS = kv14_mod.ALL_TRACKED_LAYERS
EXPECTED_DELTA_SHAS = kv14_mod.EXPECTED_DELTA_SHAS
EXPECTED_U6_PARAMS = kv14_mod.EXPECTED_U6_PARAMS
EXPECTED_SPEC4_PARAMS = kv14_mod.EXPECTED_SPEC4_PARAMS

TARGET_FORMATS: tuple[str, ...] = (
    "V:T2_table_markdown",
    "V:T1_table_near",
    "table_rows_2",
)

# Pinned T2 accuracies from committed Item KV14 report (0de4b3b, eager L15 replay)
PINNED_KV14_T2_PRI_REFS: dict[str, float] = {
    "UNTOUCHED": 0.15625,
    "U6B@500": 0.35417,
    "W3@1000": 0.49792,
    "Y_SPEC4@500": 0.31667,
}
PINNED_KV14_T2_RAW_REFS: dict[str, float] = {
    "UNTOUCHED": 0.06875,
    "U6B@500": 0.22500,
    "W3@1000": 0.83333,
    "Y_SPEC4@500": 0.40625,
}
LIVE_KV14_PARITY_TOL = 0.015

PATCH_CHECKPOINTS: tuple[str, ...] = ("L15_in", "L20_out", "L24_out", "L27_out", "L29_out")


def default_report_path() -> Path:
    return kv14_mod.default_report_path().parent / "exploratory_gemma4_e2b_it_item_kv14b_t2_post_l29_autopsy_report.json"


# ---------------------------------------------------------------------------
# Extended row identity & chat-wrapper token-span parser (zero text stored)
# ---------------------------------------------------------------------------
def _extend_span_metadata(
    raw_prompt: str,
    fmt: str,
    parsed: dict[str, Any],
    base_sp: dict[str, Any],
    gtok: Any,
    full_ids: list[int],
) -> dict[str, Any]:
    """Extend KV14's verified span dict with row-number identity fields, gold-row index digit
    token positions, adjacent-row values, and chat prefix/suffix token indices."""
    rows = parsed["rows"]
    n_rows = int(parsed["n_rows"])
    gold_row = [r for r in rows if r["role"] == "gold"]
    mid_row = [r for r in rows if r["role"] == "mid"]
    comp_row = [r for r in rows if r["role"] == "comp"]
    assert len(gold_row) == 1 and len(mid_row) == 1 and len(comp_row) == 1

    g_ord = int(gold_row[0]["row_ord"])
    m_ord = int(mid_row[0]["row_ord"])
    c_ord = int(comp_row[0]["row_ord"])

    gold_row_num = g_ord + 1
    mid_row_num = m_ord + 1
    comp_row_num = c_ord + 1
    last_row_num = n_rows

    if fmt in ("V:T1_table_near", "V:T2_table_markdown"):
        lines = raw_prompt.split("\n")
        start_line = 2 if fmt == "V:T2_table_markdown" else 1
        gold_ln = lines[start_line + g_ord]
        m_chk = re.match(r"^R(\d+) \| " if fmt == "V:T1_table_near" else r"^\| #(\d+) \| ", gold_ln)
        assert m_chk is not None and int(m_chk.group(1)) == gold_row_num, (fmt, gold_row_num, m_chk)

    val_prev_row = int(rows[g_ord - 1]["digit"]) if g_ord > 0 else -1
    val_next_row = int(rows[g_ord + 1]["digit"]) if g_ord < n_rows - 1 else -1
    val_row0 = int(rows[0]["digit"])

    # Exact token char spans inside full_ids (identical logic to kv14_mod.map_char_spans_to_token_positions)
    tok_spans: list[tuple[int, int]] = []
    cur = 0
    chunks: list[str] = []
    for tid in full_ids:
        piece = gtok.decode([int(tid)], skip_special_tokens=False)
        chunks.append(piece)
        nxt = cur + len(piece)
        tok_spans.append((cur, nxt))
        cur = nxt
    full_text = "".join(chunks)
    needle = raw_prompt.rstrip()
    prompt_start = full_text.find(needle)
    assert prompt_start >= 0
    prompt_end = prompt_start + len(needle)

    g_start = prompt_start + int(gold_row[0]["row_char_start"])
    g_end = prompt_start + int(gold_row[0]["row_char_end"])
    pos_gold_row_idx: list[int] = []
    for p_r in base_sp["pos_row_idx_digits"]:
        ts, te = tok_spans[p_r]
        if ts >= g_start and te <= g_end + 1:
            pos_gold_row_idx.append(int(p_r))
    if fmt in ("V:T1_table_near", "V:T2_table_markdown"):
        assert len(pos_gold_row_idx) >= 1, (fmt, gold_row_num, base_sp["pos_row_idx_digits"])

    pos_chat_prefix = [i for i, (ts, te) in enumerate(tok_spans) if te <= prompt_start]
    pos_chat_suffix = [i for i, (ts, te) in enumerate(tok_spans) if ts >= prompt_end]

    other_digits_ints = {int(d) for d in base_sp["other_val_digits"]}
    other_last_ints = {int(d) for d in base_sp["other_last_digits"]}

    out = dict(base_sp)
    out.update(
        {
            "n_rows": n_rows,
            "gold_row_num": gold_row_num,
            "mid_row_num": mid_row_num,
            "comp_row_num": comp_row_num,
            "last_row_num": last_row_num,
            "val_prev_row": val_prev_row,
            "val_next_row": val_next_row,
            "val_row0": val_row0,
            "pos_gold_row_idx": pos_gold_row_idx,
            "pos_chat_prefix": pos_chat_prefix,
            "pos_chat_suffix": pos_chat_suffix,
            "other_row_digits_set": other_digits_ints,
            "other_last_row_digits_set": other_last_ints,
        }
    )
    return out


def build_640_target_items(gtok: Any, d10_tids: list[int]) -> list[dict[str, Any]]:
    """Build exact 640 items (160 T2, 160 T1, 320 table_rows_2) matching KV14 bit-for-bit,
    with extended structural metadata (zero raw prompt text retained in returned dicts)."""
    recs, sl, _, _ = g2s1_mod.build_g1_eval_records(gtok)
    v_items = abv_mod.generate_item_v_dataset(abv_mod.SEED_V_GEN, abv_mod.N_PER_CELL)
    v_p_sha = hashlib.sha256("\x00".join(x["raw_prompt"] for x in v_items).encode("utf-8")).hexdigest()
    v_a_sha = hashlib.sha256("".join(x["ans_str"] for x in v_items).encode("utf-8")).hexdigest()
    assert v_p_sha == kv14_mod.EXPECTED_V_PROMPTS_SHA and v_a_sha == kv14_mod.EXPECTED_V_ANSWERS_SHA

    items: list[dict[str, Any]] = []

    for cell in ("V:T2_table_markdown", "V:T1_table_near"):
        sub = [x for x in v_items if x["cell"] == cell]
        assert len(sub) == 160
        for x in sub:
            is_rec = str(x["subtag"]).startswith("recent_")
            raw_p = str(x["raw_prompt"])
            parsed = kv14_mod.parse_raw_table_kv_char_spans(
                raw_p, cell, str(x["ans_str"]), str(x["mid_str"]), str(x["comp_str"]), is_rec
            )
            ids_pri = g1_mod.encode_primary(gtok, raw_p)
            ids_raw = g1_mod.encode_raw(gtok, raw_p)
            sp_pri = kv14_mod.map_char_spans_to_token_positions(raw_p, ids_pri, parsed, gtok, d10_tids)
            sp_raw = kv14_mod.map_char_spans_to_token_positions(raw_p, ids_raw, parsed, gtok, d10_tids)
            meta_pri = _extend_span_metadata(raw_p, cell, parsed, sp_pri, gtok, ids_pri)
            meta_raw = _extend_span_metadata(raw_p, cell, parsed, sp_raw, gtok, ids_raw)
            items.append(
                {
                    "fmt": cell,
                    "is_recent": is_rec,
                    "ans_digit": int(x["ans_str"]),
                    "mid_digit": int(x["mid_str"]),
                    "comp_digit": int(x["comp_str"]),
                    "ids_pri": ids_pri,
                    "ids_raw": ids_raw,
                    "meta_pri": meta_pri,
                    "meta_raw": meta_raw,
                }
            )

    for cn, is_rec in (("s3a:table_rows_not_recent", False), ("s3a:table_rows_recent", True)):
        for idx in sl[cn]:
            r = recs[idx]
            raw_p = gtok.decode(r["ids_raw"][1:], skip_special_tokens=False)
            parsed = kv14_mod.parse_raw_table_kv_char_spans(
                raw_p, "table_rows_2", str(r["ans_str"]), str(r["mid_str"]), str(r["comp_str"]), is_rec
            )
            ids_pri = list(r["ids_pri"])
            ids_raw = list(r["ids_raw"])
            sp_pri = kv14_mod.map_char_spans_to_token_positions(raw_p, ids_pri, parsed, gtok, d10_tids)
            sp_raw = kv14_mod.map_char_spans_to_token_positions(raw_p, ids_raw, parsed, gtok, d10_tids)
            meta_pri = _extend_span_metadata(raw_p, "table_rows_2", parsed, sp_pri, gtok, ids_pri)
            meta_raw = _extend_span_metadata(raw_p, "table_rows_2", parsed, sp_raw, gtok, ids_raw)
            items.append(
                {
                    "fmt": "table_rows_2",
                    "is_recent": is_rec,
                    "ans_digit": int(r["ans_str"]),
                    "mid_digit": int(r["mid_str"]),
                    "comp_digit": int(r["comp_str"]),
                    "ids_pri": ids_pri,
                    "ids_raw": ids_raw,
                    "meta_pri": meta_pri,
                    "meta_raw": meta_raw,
                }
            )

    assert len(items) == 640
    return items


def make_stratified_rank_mask(is_recent_arr: np.ndarray) -> np.ndarray:
    """Deterministic 50/50 split stratified within recent and not-recent items (exact 40/40 on T2)."""
    n = int(len(is_recent_arr))
    mask = np.zeros(n, dtype=bool)
    for flag in (False, True):
        pos = np.where(is_recent_arr == flag)[0]
        assert len(pos) % 2 == 0, len(pos)
        mask[pos[0::2]] = True
    assert int(np.sum(mask)) == n // 2
    assert int(np.sum(is_recent_arr[mask])) == int(np.sum(is_recent_arr[~mask]))
    return mask


def compute_wrong_answer_identity_forensics(
    pred_tids: np.ndarray,
    metas: list[dict[str, Any]],
    ans_digits: np.ndarray,
    mid_digits: np.ndarray,
    comp_digits: np.ndarray,
    is_recent: np.ndarray,
    digit_id_to_val: dict[int, int],
) -> dict[str, Any]:
    """Compute exact wrong-answer structural identity rates against BOTH uniform 1/8 = 0.125
    chance (among the 8 non-gold digits in 1..9) AND exact empirical marginal-calibrated chance
    (expected match rate under the empirical wrong-digit distribution conditioned on pred != gold)."""
    n = int(len(metas))
    assert len(pred_tids) == n
    pred_vals = np.array([digit_id_to_val.get(int(t), -1) for t in pred_tids], dtype=np.int64)
    is_gold = pred_vals == ans_digits
    is_wrong = ~is_gold

    def _summarize(mask: np.ndarray) -> dict[str, Any]:
        idxs = np.where(mask)[0]
        cnt = int(len(idxs))
        if cnt == 0:
            return {"n": 0}
        hist = {str(d): int(np.sum(pred_vals[idxs] == d)) for d in range(10)}
        hist["non_digit"] = int(np.sum(pred_vals[idxs] < 0))
        hist_rates = {k: round(v / cnt, 5) for k, v in hist.items()}

        wrong_idxs = idxs[is_wrong[idxs]]
        n_wrong = int(len(wrong_idxs))
        n_wrong_pred_zero = int(np.sum(pred_vals[wrong_idxs] == 0)) if n_wrong > 0 else 0
        wrong_digit_counts = np.array([int(np.sum(pred_vals[wrong_idxs] == d)) for d in range(10)], dtype=np.float64)

        def _match_rate(fn_cand) -> dict[str, Any]:
            elig = 0
            hits = 0
            marg_exp_sum = 0.0
            for i in wrong_idxs:
                c = int(fn_cand(int(i)))
                g = int(ans_digits[i])
                if 1 <= c <= 9 and c != g:
                    elig += 1
                    if int(pred_vals[i]) == c:
                        hits += 1
                    # Denominator uses full wrong outcome space {-1, 0, 1..9} \ {g} matching `elig`
                    denom_m = float(n_wrong - wrong_digit_counts[g])
                    assert denom_m >= 1.0
                    marg_exp_sum += float(wrong_digit_counts[c]) / denom_m
            rate = (hits / elig) if elig > 0 else None
            marg_chance = (marg_exp_sum / elig) if elig > 0 else None
            return {
                "n_wrong_eligible": elig,
                "n_hits": hits,
                "rate_given_wrong_eligible": round(rate, 5) if rate is not None else None,
                "chance_uniform_1_of_8": 0.125,
                "chance_empirical_marginal": round(marg_chance, 5) if marg_chance is not None else None,
                "excess_over_uniform": round(rate - 0.125, 5) if rate is not None else None,
                "excess_over_marginal": round(rate - marg_chance, 5) if (rate is not None and marg_chance is not None) else None,
            }

        excl_counts = {
            "mid_asked": 0,
            "comp_earliest_asked": 0,
            "gold_row_num_eq": 0,
            "mid_or_comp_row_num_eq": 0,
            "last_row_num_eq": 0,
            "adj_row_val_eq": 0,
            "other_row_val_unexplained": 0,
            "absent_or_non_digit": 0,
        }
        for i in wrong_idxs:
            pv = int(pred_vals[i])
            m = metas[int(i)]
            if pv < 0:
                excl_counts["absent_or_non_digit"] += 1
            elif pv == int(mid_digits[i]):
                excl_counts["mid_asked"] += 1
            elif pv == int(comp_digits[i]):
                excl_counts["comp_earliest_asked"] += 1
            elif 1 <= m["gold_row_num"] <= 9 and pv == m["gold_row_num"]:
                excl_counts["gold_row_num_eq"] += 1
            elif (1 <= m["mid_row_num"] <= 9 and pv == m["mid_row_num"]) or (
                1 <= m["comp_row_num"] <= 9 and pv == m["comp_row_num"]
            ):
                excl_counts["mid_or_comp_row_num_eq"] += 1
            elif 1 <= m["last_row_num"] <= 9 and pv == m["last_row_num"]:
                excl_counts["last_row_num_eq"] += 1
            elif pv in (m["val_prev_row"], m["val_next_row"]):
                excl_counts["adj_row_val_eq"] += 1
            elif pv in m["other_row_digits_set"] or pv in m["other_last_row_digits_set"]:
                excl_counts["other_row_val_unexplained"] += 1
            else:
                excl_counts["absent_or_non_digit"] += 1

        excl_rates = {k: round(v / n_wrong, 5) if n_wrong > 0 else 0.0 for k, v in excl_counts.items()}

        return {
            "n": cnt,
            "n_wrong": n_wrong,
            "n_wrong_pred_zero": n_wrong_pred_zero,
            "acc_gold": round(float(np.mean(is_gold[idxs])), 5),
            "pred_digit_hist_all": hist_rates,
            "pred_digit_hist_wrong": {
                **{
                    str(d): round(float(np.sum(pred_vals[wrong_idxs] == d)) / n_wrong, 5) if n_wrong > 0 else 0.0
                    for d in range(10)
                },
                "non_digit": round(float(np.sum(pred_vals[wrong_idxs] < 0)) / n_wrong, 5) if n_wrong > 0 else 0.0,
            },
            "non_exclusive_wrong_matches": {
                "pred_eq_gold_row_num": _match_rate(lambda i: metas[i]["gold_row_num"]),
                "pred_eq_mid_row_num": _match_rate(lambda i: metas[i]["mid_row_num"]),
                "pred_eq_comp_row_num": _match_rate(lambda i: metas[i]["comp_row_num"]),
                "pred_eq_last_row_num": _match_rate(lambda i: metas[i]["last_row_num"]),
                "pred_eq_val_prev_row": _match_rate(lambda i: metas[i]["val_prev_row"]),
                "pred_eq_val_next_row": _match_rate(lambda i: metas[i]["val_next_row"]),
                "pred_eq_val_row0": _match_rate(lambda i: metas[i]["val_row0"]),
                "pred_eq_mid_val": _match_rate(lambda i: int(mid_digits[i])),
                "pred_eq_comp_val": _match_rate(lambda i: int(comp_digits[i])),
            },
            "exclusive_priority_wrong_breakdown": excl_rates,
        }

    return {
        "all": _summarize(np.ones(n, dtype=bool)),
        "recent": _summarize(is_recent),
        "not_recent": _summarize(~is_recent),
    }


# ---------------------------------------------------------------------------
# Pure-NumPy exact Gemma-4 DLA recursion unit test (zero GPU)
# ---------------------------------------------------------------------------
def _unit_test_exact_dla_recursion() -> None:
    """Verify exactness of Gemma-4 residual + post-attn RMSNorm + layer_scalar + final RMSNorm
    linear DLA recursion (sum of all components == exact pre-softcap logits, and
    dla_normed == dla_prenorm / RMS(h_final))."""
    rng = np.random.default_rng(20262930)
    B, D, H, n_layers, V = 6, 32, 4, 5, 10
    eps = 1e-6
    h = rng.standard_normal((B, D)).astype(np.float64)
    h0 = h.copy()
    W_lm = rng.standard_normal((V, D)).astype(np.float64)
    w_fnorm = 1.0 + 0.1 * rng.standard_normal(D).astype(np.float64)

    scalars = [float(0.85 + 0.05 * l) for l in range(n_layers)]
    deltas_head: list[list[np.ndarray]] = []
    deltas_mlp: list[np.ndarray] = []
    deltas_ple: list[np.ndarray] = []

    for l in range(n_layers):
        raw_heads = [rng.standard_normal((B, D)).astype(np.float64) * 0.2 for _ in range(H)]
        attn_sum = sum(raw_heads)
        w_pa = 1.0 + 0.1 * rng.standard_normal(D).astype(np.float64)
        rms_pa = np.sqrt(np.mean(attn_sum ** 2, axis=-1, keepdims=True) + eps)
        scale_pa = w_pa[None, :] / rms_pa
        d_heads = [rh * scale_pa for rh in raw_heads]
        attn_normed = (attn_sum / rms_pa) * w_pa[None, :]
        assert float(np.max(np.abs(sum(d_heads) - attn_normed))) <= 1e-12
        h = h + attn_normed

        d_mlp = rng.standard_normal((B, D)).astype(np.float64) * 0.15
        h = h + d_mlp
        d_ple = rng.standard_normal((B, D)).astype(np.float64) * 0.05
        h = h + d_ple
        h = h * scalars[l]

        deltas_head.append(d_heads)
        deltas_mlp.append(d_mlp)
        deltas_ple.append(d_ple)

    rms_f = np.sqrt(np.mean(h ** 2, axis=-1, keepdims=True) + eps)
    exact_logits = ((h * w_fnorm[None, :]) / rms_f) @ W_lm.T

    S_after = [1.0] * n_layers
    acc = 1.0
    for l in range(n_layers - 1, -1, -1):
        acc *= scalars[l]
        S_after[l] = acc
    S_init = S_after[0]

    recon_prenorm = ((S_init * h0) * w_fnorm[None, :]) @ W_lm.T
    for l in range(n_layers):
        sc = S_after[l]
        for h_i in range(H):
            recon_prenorm = recon_prenorm + ((sc * deltas_head[l][h_i]) * w_fnorm[None, :]) @ W_lm.T
        recon_prenorm = recon_prenorm + ((sc * deltas_mlp[l]) * w_fnorm[None, :]) @ W_lm.T
        recon_prenorm = recon_prenorm + ((sc * deltas_ple[l]) * w_fnorm[None, :]) @ W_lm.T

    recon_logits = recon_prenorm / rms_f
    err = float(np.max(np.abs(recon_logits - exact_logits)))
    assert err <= 1e-11, f"Exact DLA recursion error too large: {err}"


# ---------------------------------------------------------------------------
# Exact single-token L15..L34 replay with Logit Lens, Linear DLA, Patching, & Knockouts
# ---------------------------------------------------------------------------
def _apply_lm_head_softcap(h_b1d: Any, fnorm: Any, W_lm: Any, softcap: float) -> tuple[Any, Any]:
    """Return (softcapped_logits_BV_f32, pre_softcap_logits_BV_f32) using exact Gemma-4 norm & softcap."""
    import torch
    import torch.nn.functional as F

    normed = fnorm(h_b1d)[:, 0, :].to(W_lm.dtype)
    pre = F.linear(normed, W_lm).float()
    post = torch.tanh(pre / float(softcap)) * float(softcap)
    return post, pre


def replay_l15_to_l34_full_autopsy(
    lm: Any,
    W_lm: Any,
    softcap: float,
    cache: dict[str, Any],
    idxs: np.ndarray,
    digit_ids: list[int],
    dev: Any,
    *,
    metas: list[dict[str, Any]] | None = None,
    collect_logit_lens: bool = False,
    collect_dla: bool = False,
    collect_attn_layers_heads: set[tuple[int, int]] | None = None,
    capture_h_at: set[str] | None = None,
    patch_h_at: tuple[str, Any] | None = None,
    zero_heads: set[tuple[int, int]] | None = None,
    zero_attn_layers: set[int] | None = None,
    zero_mlp_layers: set[int] | None = None,
    zero_ple_layers: set[int] | None = None,
    bs: int = 32,
) -> dict[str, Any]:
    """Exact eager L15..L34 single-token replay over `idxs` using tb_mod.cache_single_token_prefix."""
    import torch
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb, repeat_kv

    layers = lm.layers
    n_layers_total = len(layers)
    assert n_layers_total == 35

    digit_ids_t = torch.tensor(digit_ids, device=dev, dtype=torch.long)
    W_digits_f32 = W_lm[digit_ids_t].detach().float()  # (10, D)
    fnorm = lm.norm
    fnorm_w_f32 = fnorm.weight.detach().float() if getattr(fnorm, "with_scale", True) else None
    fnorm_eps = float(fnorm.eps)

    # Precompute cumulative layer scalars S_after[l] = prod_{j=l}^{34} layer_scalar_j
    layer_scalars: dict[int, float] = {}
    for l in range(START_LAYER, n_layers_total):
        sc_t = layers[l].layer_scalar
        assert int(sc_t.numel()) == 1
        layer_scalars[l] = float(sc_t.detach().float().item())
        assert not getattr(layers[l], "enable_moe_block", False)
        assert layers[l].self_attn.o_proj.bias is None

    S_after: dict[int, float] = {}
    prod_sc = 1.0
    for l in range(n_layers_total - 1, START_LAYER - 1, -1):
        prod_sc *= layer_scalars[l]
        S_after[l] = prod_sc
    S_init = S_after[START_LAYER]

    N = int(len(idxs))
    if patch_h_at is not None:
        assert not (collect_dla and patch_h_at[0] != "L15_in"), "DLA linear sum requires unpatched post-L15 stream"
        assert tuple(patch_h_at[1].shape) == (N, int(cache["h_in"].shape[-1])), (
            patch_h_at[1].shape,
            (N, int(cache["h_in"].shape[-1])),
        )
    pred_top1 = np.zeros(N, dtype=np.int64)
    final_digit_logits = np.zeros((N, 10), dtype=np.float32)

    n_depths = 1 + (n_layers_total - START_LAYER)  # 21: L15_in, L15..L34
    ll_top1 = np.zeros((n_depths, N), dtype=np.int64) if collect_logit_lens else None
    ll_digit_logits = np.zeros((n_depths, N, 10), dtype=np.float32) if collect_logit_lens else None
    ll_h_rms = np.zeros((n_depths, N), dtype=np.float32) if collect_logit_lens else None

    comp_names: list[str] = []
    if collect_dla:
        comp_names.append("L15_in")
        for l in range(START_LAYER, n_layers_total):
            for h_i in range(8):
                comp_names.append(f"L{l}H{h_i}")
            comp_names.append(f"L{l}_MLP")
            comp_names.append(f"L{l}_PLE")
        dla_digits = np.zeros((len(comp_names), N, 10), dtype=np.float32)
        dla_prenorm_digits = np.zeros((len(comp_names), N, 10), dtype=np.float32)
        dla_rms_final = np.zeros(N, dtype=np.float32)
        dla_max_abs_err = 0.0
        dla_mean_abs_err_sum = 0.0
        dla_err_count = 0
    else:
        dla_digits = None
        dla_prenorm_digits = None
        dla_rms_final = None
        dla_max_abs_err = 0.0
        dla_mean_abs_err_sum = 0.0
        dla_err_count = 0

    captured_h: dict[str, np.ndarray] = {}
    if capture_h_at:
        D_hid = int(cache["h_in"].shape[-1])
        for ck in capture_h_at:
            captured_h[ck] = np.zeros((N, D_hid), dtype=np.float32)

    attn_stats: dict[str, dict[str, np.ndarray]] = {}
    if collect_attn_layers_heads:
        assert metas is not None and len(metas) == N
        for (l, h_i) in sorted(collect_attn_layers_heads):
            hk = f"L{l}H{h_i}"
            attn_stats[hk] = {
                k: np.zeros(N, dtype=np.float32)
                for k in (
                    "p_gold_val",
                    "p_gold_row_end",
                    "p_gold_row_idx",
                    "p_gold_row_full",
                    "p_mid_val",
                    "p_comp_val",
                    "p_other_last_val",
                    "p_other_rest_val",
                    "p_all_row_idx",
                    "p_chat_prefix",
                    "p_chat_suffix",
                    "p_rest",
                )
            }

    zero_heads_s = zero_heads or set()
    zero_attn_s = zero_attn_layers or set()
    zero_mlp_s = zero_mlp_layers or set()
    zero_ple_s = zero_ple_layers or set()

    with torch.inference_mode():
        for st in range(0, N, bs):
            ed = min(N, st + bs)
            sub_idx = [int(x) for x in idxs[st:ed]]
            B_cur = len(sub_idx)

            t_b = cache["t_pos"][sub_idx].to(dev)
            L_max = int(t_b.max().item()) + 1
            h = cache["h_in"][sub_idx].to(dev).unsqueeze(1)  # (B_cur, 1, D)
            ple_b = cache["ple"][sub_idx].to(dev)  # (B_cur, 20, D_ple)

            if patch_h_at is not None and patch_h_at[0] == "L15_in":
                h = torch.from_numpy(patch_h_at[1][st:ed]).to(dev, dtype=h.dtype).unsqueeze(1)
            if capture_h_at and "L15_in" in capture_h_at:
                captured_h["L15_in"][st:ed] = h[:, 0, :].float().cpu().numpy()

            h15_saved_f32 = h[:, 0, :].float().clone() if collect_dla else None

            if collect_logit_lens:
                post0, _ = _apply_lm_head_softcap(h, fnorm, W_lm, softcap)
                ll_top1[0, st:ed] = post0.argmax(dim=-1).cpu().numpy()
                ll_digit_logits[0, st:ed, :] = post0[:, digit_ids_t].cpu().numpy()
                ll_h_rms[0, st:ed] = torch.sqrt(h[:, 0, :].float().pow(2).mean(dim=-1) + fnorm_eps).cpu().numpy()

            ks = torch.zeros((B_cur, 1, L_max, 256), dtype=h.dtype, device=dev)
            vs = torch.zeros((B_cur, 1, L_max, 256), dtype=h.dtype, device=dev)
            kf = torch.zeros((B_cur, 1, L_max, 512), dtype=h.dtype, device=dev)
            vf = torch.zeros((B_cur, 1, L_max, 512), dtype=h.dtype, device=dev)
            for j, oi in enumerate(sub_idx):
                lj = int(cache["t_pos"][oi].item()) + 1
                ks[j, 0, :lj] = cache["ks"][oi].to(dev, dtype=h.dtype, non_blocking=True)
                vs[j, 0, :lj] = cache["vs"][oi].to(dev, dtype=h.dtype, non_blocking=True)
                kf[j, 0, :lj] = cache["kf"][oi].to(dev, dtype=h.dtype, non_blocking=True)
                vf[j, 0, :lj] = cache["vf"][oi].to(dev, dtype=h.dtype, non_blocking=True)

            k_i = torch.arange(L_max, device=dev)[None, :]
            ok_full = (k_i <= t_b[:, None])[:, None, None, :]
            ok_slid = ok_full & (k_i > (t_b[:, None] - SLIDING_WINDOW))[:, None, None, :]
            z0 = torch.zeros((), dtype=h.dtype, device=dev)
            mn = torch.full((), torch.finfo(h.dtype).min, dtype=h.dtype, device=dev)
            masks = {
                "full_attention": torch.where(ok_full, z0, mn),
                "sliding_attention": torch.where(ok_slid, z0, mn),
            }
            pos_ids = t_b.unsqueeze(1)
            pe_b = {lt: lm.rotary_emb(h, pos_ids, lt) for lt in lm.unique_layer_types}
            skv_b = UserDict({"sliding_attention": (ks, vs), "full_attention": (kf, vf)})

            batch_deltas_f32: list[torch.Tensor] = [S_init * h15_saved_f32] if collect_dla else []

            for off, l in enumerate(range(START_LAYER, n_layers_total)):
                layer = layers[l]
                lt = lm.config.layer_types[l]
                sa = layer.self_attn
                sc_after = S_after[l]

                # --- Attention block ---
                residual = h
                x_in = layer.input_layernorm(h)
                n_q = int(sa.config.num_attention_heads)
                hd = int(sa.head_dim)
                assert n_q == 8

                q_st = sa.q_proj(x_in).view(B_cur, 1, n_q, hd)
                q_st = sa.q_norm(q_st)
                cos_l, sin_l = pe_b[lt]
                q_st = apply_rotary_pos_emb(q_st, cos_l, sin_l, unsqueeze_dim=2).transpose(1, 2)  # (B, 8, 1, hd)

                k_st, v_st = skv_b[lt]
                assert int(k_st.shape[1]) == 1
                k_exp = repeat_kv(k_st, sa.num_key_value_groups)
                v_exp = repeat_kv(v_st, sa.num_key_value_groups)

                scores = torch.matmul(q_st, k_exp.transpose(2, 3)) * float(sa.scaling) + masks[lt]
                probs_f32 = torch.softmax(scores, dim=-1, dtype=torch.float32)
                probs = probs_f32.to(q_st.dtype)

                if collect_attn_layers_heads:
                    for h_i in range(n_q):
                        if (l, h_i) in collect_attn_layers_heads:
                            hk = f"L{l}H{h_i}"
                            pr_np = probs_f32[:, h_i, 0, :].cpu().numpy()
                            for bi in range(B_cur):
                                g_idx = st + bi
                                m = metas[g_idx]
                                lj = int(cache["t_pos"][sub_idx[bi]].item()) + 1
                                assert lj == int(m["seq_len"]), (lj, m["seq_len"])
                                pr = pr_np[bi, :lj]
                                assert abs(float(pr.sum()) - 1.0) <= 1e-3, (hk, float(pr.sum()))
                                p_gv = float(pr[m["pos_gold"]])
                                p_ge = float(pr[m["pos_gold_end"]])
                                p_gr = float(pr[m["pos_gold_row_idx"]].sum()) if m["pos_gold_row_idx"] else 0.0
                                gs, ge_tok = m["gold_row_span"]
                                p_gf = float(pr[gs : ge_tok + 1].sum())
                                p_mv = float(pr[m["pos_mid"]])
                                p_cv = float(pr[m["pos_comp"]])
                                p_ol = float(pr[m["pos_other_last"]]) if m["pos_other_last"] >= 0 else 0.0
                                p_or = float(pr[m["pos_other_rest"]].sum()) if m["pos_other_rest"] else 0.0
                                p_ar = float(pr[m["pos_row_idx_digits"]].sum()) if m["pos_row_idx_digits"] else 0.0
                                p_cp = float(pr[m["pos_chat_prefix"]].sum()) if m["pos_chat_prefix"] else 0.0
                                p_cs = float(pr[m["pos_chat_suffix"]].sum()) if m["pos_chat_suffix"] else 0.0
                                attn_stats[hk]["p_gold_val"][g_idx] = p_gv
                                attn_stats[hk]["p_gold_row_end"][g_idx] = p_ge
                                attn_stats[hk]["p_gold_row_idx"][g_idx] = p_gr
                                attn_stats[hk]["p_gold_row_full"][g_idx] = p_gf
                                attn_stats[hk]["p_mid_val"][g_idx] = p_mv
                                attn_stats[hk]["p_comp_val"][g_idx] = p_cv
                                attn_stats[hk]["p_other_last_val"][g_idx] = p_ol
                                attn_stats[hk]["p_other_rest_val"][g_idx] = p_or
                                attn_stats[hk]["p_all_row_idx"][g_idx] = p_ar
                                attn_stats[hk]["p_chat_prefix"][g_idx] = p_cp
                                attn_stats[hk]["p_chat_suffix"][g_idx] = p_cs
                                attn_stats[hk]["p_rest"][g_idx] = max(
                                    0.0, 1.0 - (p_gv + p_mv + p_cv + p_ol + p_or + p_ar + p_cp + p_cs)
                                )

                head_ctx = torch.matmul(probs, v_exp)  # (B, 8, 1, hd)

                if l in zero_attn_s:
                    head_ctx = torch.zeros_like(head_ctx)
                elif zero_heads_s:
                    for h_i in range(n_q):
                        if (l, h_i) in zero_heads_s:
                            head_ctx[:, h_i, :, :] = 0.0

                attn_flat = head_ctx.transpose(1, 2).reshape(B_cur, 1, -1).contiguous()
                attn_raw = sa.o_proj(attn_flat)
                if l in zero_attn_s:
                    delta_attn = torch.zeros_like(attn_raw)
                else:
                    delta_attn = layer.post_attention_layernorm(attn_raw)

                if collect_dla:
                    pa_ln = layer.post_attention_layernorm
                    pa_eps = float(pa_ln.eps)
                    pa_w = pa_ln.weight.detach().float() if getattr(pa_ln, "with_scale", True) else None
                    if l in zero_attn_s:
                        for _ in range(n_q):
                            batch_deltas_f32.append(torch.zeros((B_cur, h.shape[-1]), device=dev, dtype=torch.float32))
                    else:
                        attn_raw_f32 = attn_raw[:, 0, :].float()
                        rms_pa = torch.sqrt(attn_raw_f32.pow(2).mean(dim=-1, keepdim=True) + pa_eps)
                        scale_pa = (pa_w.unsqueeze(0) / rms_pa) if pa_w is not None else (1.0 / rms_pa)
                        W_o = sa.o_proj.weight.detach().float()
                        for h_i in range(n_q):
                            ctx_h = head_ctx[:, h_i, 0, :].float()
                            raw_h = torch.matmul(ctx_h, W_o[:, h_i * hd : (h_i + 1) * hd].t())
                            batch_deltas_f32.append(sc_after * (raw_h * scale_pa))

                h = residual + delta_attn

                # --- MLP block ---
                residual = h
                if l in zero_mlp_s:
                    delta_mlp = torch.zeros_like(h)
                else:
                    delta_mlp = layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(h)))
                if collect_dla:
                    batch_deltas_f32.append(sc_after * delta_mlp[:, 0, :].float())
                h = residual + delta_mlp

                # --- PLE block (cache["ple"] stores layers START_LAYER..34 at index off = l - START_LAYER) ---
                if layer.hidden_size_per_layer_input:
                    residual = h
                    if l in zero_ple_s:
                        delta_ple = torch.zeros_like(h)
                    else:
                        p_in = layer.per_layer_input_gate(h)
                        p_in = layer.act_fn(p_in)
                        p_in = p_in * ple_b[:, off : off + 1, :]
                        p_in = layer.per_layer_projection(p_in)
                        delta_ple = layer.post_per_layer_input_norm(p_in)
                    if collect_dla:
                        batch_deltas_f32.append(sc_after * delta_ple[:, 0, :].float())
                    h = residual + delta_ple
                elif collect_dla:
                    batch_deltas_f32.append(torch.zeros((B_cur, h.shape[-1]), device=dev, dtype=torch.float32))

                # --- Layer scalar ---
                h = h * layer.layer_scalar

                ck_name = f"L{l}_out"
                if patch_h_at is not None and patch_h_at[0] == ck_name:
                    h = torch.from_numpy(patch_h_at[1][st:ed]).to(dev, dtype=h.dtype).unsqueeze(1)
                if capture_h_at and ck_name in capture_h_at:
                    captured_h[ck_name][st:ed] = h[:, 0, :].float().cpu().numpy()

                if collect_logit_lens:
                    d_i = 1 + off
                    post_l, _ = _apply_lm_head_softcap(h, fnorm, W_lm, softcap)
                    ll_top1[d_i, st:ed] = post_l.argmax(dim=-1).cpu().numpy()
                    ll_digit_logits[d_i, st:ed, :] = post_l[:, digit_ids_t].cpu().numpy()
                    ll_h_rms[d_i, st:ed] = torch.sqrt(h[:, 0, :].float().pow(2).mean(dim=-1) + fnorm_eps).cpu().numpy()

            # Final logits
            post_f, pre_f = _apply_lm_head_softcap(h, fnorm, W_lm, softcap)
            pred_top1[st:ed] = post_f.argmax(dim=-1).cpu().numpy()
            final_digit_logits[st:ed, :] = post_f[:, digit_ids_t].cpu().numpy()

            if collect_dla:
                h_f_f32 = h[:, 0, :].float()
                rms_f = torch.sqrt(h_f_f32.pow(2).mean(dim=-1, keepdim=True) + fnorm_eps)
                dla_rms_final[st:ed] = rms_f[:, 0].cpu().numpy()
                w_fn = (
                    fnorm_w_f32.unsqueeze(0)
                    if fnorm_w_f32 is not None
                    else torch.ones((1, h.shape[-1]), device=dev, dtype=torch.float32)
                )
                assert len(batch_deltas_f32) == len(comp_names)
                recon_pre_digits = torch.zeros((B_cur, 10), device=dev, dtype=torch.float32)
                recon_h_f32 = torch.zeros_like(h_f_f32)
                for ci, d_vec in enumerate(batch_deltas_f32):
                    contrib_prenorm = torch.matmul(d_vec * w_fn, W_digits_f32.t())
                    contrib = contrib_prenorm / rms_f
                    dla_prenorm_digits[ci, st:ed, :] = contrib_prenorm.cpu().numpy()
                    dla_digits[ci, st:ed, :] = contrib.cpu().numpy()
                    recon_pre_digits = recon_pre_digits + contrib
                    recon_h_f32 = recon_h_f32 + d_vec
                # Gate A: exact fp32 algebraic linearity check (zero missing/mis-scaled terms)
                alg_pre = torch.matmul((recon_h_f32 * w_fn) / rms_f, W_digits_f32.t())
                assert float((recon_pre_digits - alg_pre).abs().max().item()) <= 1e-3
                # Gate B: 60-step bf16 residual accumulation drift vs fp32 exact sum on pre-softcap logits
                actual_pre_digits = pre_f[:, digit_ids_t]
                diff = (recon_pre_digits - actual_pre_digits).abs()
                dla_max_abs_err = max(dla_max_abs_err, float(diff.max().item()))
                dla_mean_abs_err_sum += float(diff.sum().item())
                dla_err_count += int(diff.numel())

    out: dict[str, Any] = {
        "pred_top1": pred_top1,
        "final_digit_logits": final_digit_logits,
    }
    if collect_logit_lens:
        out["ll_top1"] = ll_top1
        out["ll_digit_logits"] = ll_digit_logits
        out["ll_h_rms"] = ll_h_rms
        assert int(np.sum(ll_top1[-1] != pred_top1)) == 0, "L34_out logit lens != final pred_top1"
        max_ll_diff = float(np.max(np.abs(ll_digit_logits[-1] - final_digit_logits)))
        assert max_ll_diff <= 1e-4, f"L34_out logit lens digit logit diff = {max_ll_diff}"
    if collect_dla:
        out["comp_names"] = comp_names
        out["dla_digits"] = dla_digits
        out["dla_prenorm_digits"] = dla_prenorm_digits
        out["dla_rms_final"] = dla_rms_final
        out["dla_max_abs_err"] = round(dla_max_abs_err, 6)
        out["dla_mean_abs_err"] = round(dla_mean_abs_err_sum / max(1, dla_err_count), 6)
        assert dla_max_abs_err <= 0.35 and out["dla_mean_abs_err"] <= 0.08, (
            f"DLA bf16-vs-fp32 residual sum gate failed: max={dla_max_abs_err}, mean={out['dla_mean_abs_err']}"
        )
    if capture_h_at:
        out["captured_h"] = captured_h
    if collect_attn_layers_heads:
        out["attn_stats"] = attn_stats
    return out


def summarize_logit_lens_curve(
    ll_top1: np.ndarray,
    ll_digit_logits: np.ndarray,
    ll_h_rms: np.ndarray,
    ans_digits: np.ndarray,
    digit_ids: list[int],
    metas: list[dict[str, Any]],
    subset_mask: np.ndarray | None = None,
    wrong_final_digits: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Summarize 21-depth logit lens accuracy, digit-restricted accuracy, gold_row_num rate,
    residual RMS norm ||h_l||_RMS, and (when wrong_final_digits given) margin(gold - wrong_final)."""
    n_depths, N = ll_top1.shape
    mask = np.ones(N, dtype=bool) if subset_mask is None else subset_mask
    idxs = np.where(mask)[0]
    cnt = int(len(idxs))
    ans_tids = np.array([digit_ids[int(d)] for d in ans_digits], dtype=np.int64)

    grn_elig = np.array(
        [1 <= metas[i]["gold_row_num"] <= 9 and metas[i]["gold_row_num"] != int(ans_digits[i]) for i in idxs],
        dtype=bool,
    )
    grn_tids = np.array(
        [digit_ids[metas[i]["gold_row_num"]] if 1 <= metas[i]["gold_row_num"] <= 9 else -1 for i in idxs],
        dtype=np.int64,
    )

    rows: list[dict[str, Any]] = []
    for d_i in range(n_depths):
        lbl = "L15_in" if d_i == 0 else f"L{START_LAYER + d_i - 1}_out"
        if cnt == 0:
            rows.append({"depth": lbl, "n": 0})
            continue
        t1 = ll_top1[d_i, idxs]
        dl = ll_digit_logits[d_i, idxs, :]
        rms_v = ll_h_rms[d_i, idxs]
        acc_full = float(np.mean(t1 == ans_tids[idxs]))
        acc_dig = float(np.mean(dl.argmax(axis=-1) == ans_digits[idxs]))
        grn_full = float(np.mean(t1[grn_elig] == grn_tids[grn_elig])) if int(np.sum(grn_elig)) > 0 else None
        grn_dig = (
            float(np.mean(dl[grn_elig].argmax(axis=-1) == np.array([metas[idxs[k]]["gold_row_num"] for k in range(cnt) if grn_elig[k]])))
            if int(np.sum(grn_elig)) > 0
            else None
        )
        rec: dict[str, Any] = {
            "depth": lbl,
            "n": cnt,
            "mean_h_rms": round(float(np.mean(rms_v)), 4),
            "acc_gold_full": round(acc_full, 5),
            "acc_gold_digit": round(acc_dig, 5),
            "acc_gold_row_num_full": round(grn_full, 5) if grn_full is not None else None,
            "acc_gold_row_num_digit": round(grn_dig, 5) if grn_dig is not None else None,
        }
        if wrong_final_digits is not None:
            wf = wrong_final_digits[idxs]
            valid_w = wf >= 0
            if int(np.sum(valid_w)) > 0:
                vi = np.where(valid_w)[0]
                g_l = dl[vi, ans_digits[idxs[vi]]]
                w_l = dl[vi, wf[vi]]
                wf_tids = np.array([digit_ids[int(wf[k])] for k in vi], dtype=np.int64)
                rec["n_valid_wrong_digit"] = int(len(vi))
                rec["acc_final_wrong_full"] = round(float(np.mean(t1[vi] == wf_tids)), 5)
                rec["mean_logit_gold"] = round(float(np.mean(g_l)), 4)
                rec["mean_logit_wrong_final"] = round(float(np.mean(w_l)), 4)
                rec["mean_margin_gold_minus_wrong"] = round(float(np.mean(g_l - w_l)), 4)
        rows.append(rec)
    return rows


# ---------------------------------------------------------------------------
# Self-test (zero GPU, verifies unit math + 1,280 exact metadata spans + deltas)
# ---------------------------------------------------------------------------
def run_self_test() -> None:
    from transformers import AutoTokenizer

    _unit_test_exact_dla_recursion()
    assert REV_E2B_IT == EXPECTED_REV_E2B_IT
    w3s_mod.assert_gpu_power_cap_le_300w(300.01)

    dpm = kv14_mod._delta_paths_3builds()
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
    digit_id_to_val = {int(tid): d for d, tid in enumerate(d10_tids)}

    items = build_640_target_items(gtok, d10_tids)
    n_checked = 0
    for x in items:
        for fm, mk in (("primary", "meta_pri"), ("raw", "meta_raw")):
            m = x[mk]
            assert 1 <= m["gold_row_num"] <= m["n_rows"]
            if fm == "primary":
                assert len(m["pos_chat_prefix"]) >= 3 and len(m["pos_chat_suffix"]) >= 3
            else:
                assert len(m["pos_chat_prefix"]) <= 1 and len(m["pos_chat_suffix"]) <= 1
            n_checked += 1

    # Smoke-test forensics on synthetic gold_row_num predictions on T2
    t2_items = [x for x in items if x["fmt"] == "V:T2_table_markdown"]
    assert len(t2_items) == 160
    t2_metas = [x["meta_pri"] for x in t2_items]
    t2_ans = np.array([x["ans_digit"] for x in t2_items], dtype=np.int64)
    t2_mid = np.array([x["mid_digit"] for x in t2_items], dtype=np.int64)
    t2_comp = np.array([x["comp_digit"] for x in t2_items], dtype=np.int64)
    t2_rec = np.array([x["is_recent"] for x in t2_items], dtype=bool)
    # Smoke-test stratified T2 split balance (exact 40 rec / 40 nr in both halves)
    t2_rank_mask = make_stratified_rank_mask(t2_rec)
    assert int(np.sum(t2_rec[t2_rank_mask])) == 40 and int(np.sum(t2_rec[~t2_rank_mask])) == 40
    assert int(np.sum(~t2_rec[t2_rank_mask])) == 40 and int(np.sum(~t2_rec[~t2_rank_mask])) == 40

    # Smoke-test forensics on synthetic gold_row_num predictions + synthetic non-digit null
    syn_preds = np.array(
        [d10_tids[m["gold_row_num"]] if 1 <= m["gold_row_num"] <= 9 else d10_tids[0] for m in t2_metas],
        dtype=np.int64,
    )
    f_chk = compute_wrong_answer_identity_forensics(
        syn_preds, t2_metas, t2_ans, t2_mid, t2_comp, t2_rec, digit_id_to_val
    )
    assert f_chk["all"]["non_exclusive_wrong_matches"]["pred_eq_gold_row_num"]["rate_given_wrong_eligible"] == 1.0
    assert f_chk["all"]["non_exclusive_wrong_matches"]["pred_eq_gold_row_num"]["excess_over_marginal"] > 0.70

    # Synthetic non-digit null: 50% non-digit (-1 via tid=999999), 50% constant digit 7 (valid gold_row_num)
    # Empirical marginal chance must reflect the 50% non-digit rate (not overestimate by 2x!) and stay near rate.
    syn_nd = np.array([999999 if (i % 2 == 0) else d10_tids[7] for i in range(160)], dtype=np.int64)
    f_nd = compute_wrong_answer_identity_forensics(
        syn_nd, t2_metas, t2_ans, t2_mid, t2_comp, t2_rec, digit_id_to_val
    )
    assert f_nd["all"]["pred_digit_hist_wrong"]["non_digit"] > 0.45
    grn_nd = f_nd["all"]["non_exclusive_wrong_matches"]["pred_eq_gold_row_num"]
    assert 0.01 < grn_nd["chance_empirical_marginal"] < 0.20, grn_nd
    assert abs(grn_nd["excess_over_marginal"]) < 0.08, grn_nd

    kv14_mod._assert_no_privacy_leak(Path(__file__).read_text(encoding="utf-8"), "self_script")
    print(
        f"SELF_TEST_OK: KV14b exact DLA recursion unit test (<=1e-11) passed | "
        f"{n_checked} extended metadata spans verified | T2 stratified split 40/40 verified | "
        f"forensics gold_row_num=1.000 & non-digit marginal calibration verified | "
        f"9/9 deltas verified | power cap <= 300 W | privacy clean.",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Main GPU Run (~60-90 s on RTX 4090)
# ---------------------------------------------------------------------------
def run_all() -> None:
    import torch
    from transformers import AutoTokenizer

    t0 = time.time()
    assert platform.system() == "Linux", "HARD_BLOCK: runs on Linux CUDA host!"
    assert torch.cuda.is_available()
    assert REV_E2B_IT == EXPECTED_REV_E2B_IT
    pwr_cap = w3s_mod.assert_gpu_power_cap_le_300w(300.01)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    assert not torch.backends.cuda.matmul.allow_tf32
    assert not torch.backends.cudnn.allow_tf32

    rep_path = default_report_path()
    assert "paper" not in rep_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    rep_path.parent.mkdir(parents=True, exist_ok=True)

    dpm = kv14_mod._delta_paths_3builds()
    dq_loaded: dict[str, dict[int, dict[tuple[int, int], Any]]] = {}
    delta_shas_verified: dict[str, dict[str, str]] = {}
    for arm, heads, n_p in (
        ("U6B@500", UNION6, EXPECTED_U6_PARAMS),
        ("W3@1000", UNION6, EXPECTED_U6_PARAMS),
        ("Y_SPEC4@500", SPEC4, EXPECTED_SPEC4_PARAMS),
    ):
        dq_loaded[arm] = {}
        delta_shas_verified[arm] = {}
        for s in SEEDS_3:
            dp = dpm[arm][s]
            sha_v = old_s2.sha256_file(dp)
            assert dp.is_file() and sha_v == EXPECTED_DELTA_SHAS[arm][s], (arm, s)
            itm_mod.assert_q_row_only(dp, heads, n_p)
            dq, _, _ = d0_mod.load_delta_dq(dp)
            assert set(dq.keys()) == set(heads)
            dq_loaded[arm][s] = {lh: dq[lh].detach().to(torch.float32).cpu().clone() for lh in heads}
            delta_shas_verified[arm][f"s{s}"] = sha_v

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    digit_ids = [int(gtok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)]
    abv_mod._verify_d10_tids(gtok, digit_ids)
    digit_id_to_val = {int(tid): d for d, tid in enumerate(digit_ids)}

    items = build_640_target_items(gtok, digit_ids)
    local_by_fmt = {
        fmt: np.asarray([i for i, x in enumerate(items) if x["fmt"] == fmt], dtype=np.int64)
        for fmt in TARGET_FORMATS
    }
    sub_ans = np.asarray([x["ans_digit"] for x in items], dtype=np.int64)
    sub_mid = np.asarray([x["mid_digit"] for x in items], dtype=np.int64)
    sub_comp = np.asarray([x["comp_digit"] for x in items], dtype=np.int64)
    sub_rec = np.asarray([x["is_recent"] for x in items], dtype=bool)
    metas_by_form = {
        "primary": [x["meta_pri"] for x in items],
        "raw": [x["meta_raw"] for x in items],
    }

    print(
        f"[KV14b] Loading google/gemma-4-E2B-it@{REV_E2B_IT[:12]} (TF32=False, eager, pwr_cap={pwr_cap:.1f}W)...",
        flush=True,
    )
    model, lm, _, _, lm_head, softcap_v = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    del p
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "eager")
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    softcap = float(softcap_v)
    assert abs(softcap - 30.0) < 1e-6
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, ALL_TRACKED_LAYERS)

    t_c0 = time.time()
    caches = {
        "primary": tb_mod.cache_single_token_prefix(lm, [x["ids_pri"] for x in items], START_LAYER, dev, batch_size=64),
        "raw": tb_mod.cache_single_token_prefix(lm, [x["ids_raw"] for x in items], START_LAYER, dev, batch_size=64),
    }
    print(f"  [PREFIX CACHE READY] 640x2=1,280 items cached in {time.time() - t_c0:.1f} s", flush=True)

    all_local_idxs = np.arange(len(items), dtype=np.int64)
    t2_ix = local_by_fmt["V:T2_table_markdown"]
    t1_ix = local_by_fmt["V:T1_table_near"]
    tb_ix = local_by_fmt["table_rows_2"]
    t2_metas_pri = [metas_by_form["primary"][int(i)] for i in t2_ix]
    t2_metas_raw = [metas_by_form["raw"][int(i)] for i in t2_ix]

    # -----------------------------------------------------------------------
    # PARTS 1-3: Forensics + 21-Depth Logit Lens & RMS Norms + Exact 201-Comp DLA
    # -----------------------------------------------------------------------
    print("[PARTS 1-3] Running 21-depth logit lens, error identity forensics, and exact 201-comp DLA...", flush=True)
    part1_forensics: dict[str, Any] = {}
    part2_logit_lens: dict[str, Any] = {}

    w3_t2_pred_pri: dict[int, np.ndarray] = {}
    w3_t2_pred_raw: dict[int, np.ndarray] = {}
    w3_t2_ll_pri: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    w3_t2_ll_raw: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    w3_t2_dla_pri: dict[int, np.ndarray] = {}
    w3_t2_dla_raw: dict[int, np.ndarray] = {}
    w3_t2_dla_pre_pri: dict[int, np.ndarray] = {}
    w3_t2_dla_pre_raw: dict[int, np.ndarray] = {}
    w3_t2_rms_pri: dict[int, np.ndarray] = {}
    w3_t2_rms_raw: dict[int, np.ndarray] = {}
    w3_t2_dla_errs: dict[str, float] = {}
    comp_names_ref: list[str] | None = None

    for arm, heads in (("UNTOUCHED", ()), ("U6B@500", UNION6), ("W3@1000", UNION6), ("Y_SPEC4@500", SPEC4)):
        seeds_run: tuple[int, ...] = (0,) if arm == "UNTOUCHED" else SEEDS_3
        preds_pool: dict[str, list[np.ndarray]] = {"primary": [], "raw": []}
        ll_t1_pool: dict[str, list[np.ndarray]] = {"primary": [], "raw": []}
        ll_dl_pool: dict[str, list[np.ndarray]] = {"primary": [], "raw": []}
        ll_rms_pool: dict[str, list[np.ndarray]] = {"primary": [], "raw": []}

        for s in seeds_run:
            if arm != "UNTOUCHED":
                ix_mod.apply_dq_dict_exact(lm, orig_snap, dq_loaded[arm][s])
                assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(heads))[
                    "untargeted_q_o_and_donor_k_exact_match"
                ] is True
            try:
                for fm in ("primary", "raw"):
                    out_all = replay_l15_to_l34_full_autopsy(
                        lm, W_lm, softcap, caches[fm], all_local_idxs, digit_ids, dev,
                        collect_logit_lens=True, collect_dla=False, bs=32,
                    )
                    preds_pool[fm].append(out_all["pred_top1"])
                    ll_t1_pool[fm].append(out_all["ll_top1"])
                    ll_dl_pool[fm].append(out_all["ll_digit_logits"])
                    ll_rms_pool[fm].append(out_all["ll_h_rms"])

                    if arm in ("UNTOUCHED", "W3@1000"):
                        out_dla = replay_l15_to_l34_full_autopsy(
                            lm, W_lm, softcap, caches[fm], t2_ix, digit_ids, dev,
                            collect_logit_lens=False, collect_dla=True, bs=32,
                        )
                        if comp_names_ref is None:
                            comp_names_ref = out_dla["comp_names"]
                        if arm == "UNTOUCHED":
                            w3_t2_dla_errs[f"UNTOUCHED_{fm}_max_abs"] = out_dla["dla_max_abs_err"]
                        else:
                            w3_t2_dla_errs[f"W3_s{s}_{fm}_max_abs"] = out_dla["dla_max_abs_err"]
                            if fm == "primary":
                                w3_t2_dla_pri[s] = out_dla["dla_digits"]
                                w3_t2_dla_pre_pri[s] = out_dla["dla_prenorm_digits"]
                                w3_t2_rms_pri[s] = out_dla["dla_rms_final"]
                                w3_t2_pred_pri[s] = out_all["pred_top1"][t2_ix]
                                w3_t2_ll_pri[s] = (
                                    out_all["ll_top1"][:, t2_ix],
                                    out_all["ll_digit_logits"][:, t2_ix, :],
                                    out_all["ll_h_rms"][:, t2_ix],
                                )
                            else:
                                w3_t2_dla_raw[s] = out_dla["dla_digits"]
                                w3_t2_dla_pre_raw[s] = out_dla["dla_prenorm_digits"]
                                w3_t2_rms_raw[s] = out_dla["dla_rms_final"]
                                w3_t2_pred_raw[s] = out_all["pred_top1"][t2_ix]
                                w3_t2_ll_raw[s] = (
                                    out_all["ll_top1"][:, t2_ix],
                                    out_all["ll_digit_logits"][:, t2_ix, :],
                                    out_all["ll_h_rms"][:, t2_ix],
                                )
            finally:
                if arm != "UNTOUCHED":
                    old_s2.restore_q_weights_any_hd(lm, orig_snap)

        n_s = len(seeds_run)
        part1_forensics[arm] = {}
        part2_logit_lens[arm] = {}
        for fmt in TARGET_FORMATS:
            fix = local_by_fmt[fmt]
            ans_p = np.concatenate([sub_ans[fix] for _ in range(n_s)], axis=0)
            mid_p = np.concatenate([sub_mid[fix] for _ in range(n_s)], axis=0)
            comp_p = np.concatenate([sub_comp[fix] for _ in range(n_s)], axis=0)
            rec_p = np.concatenate([sub_rec[fix] for _ in range(n_s)], axis=0)
            part1_forensics[arm][fmt] = {}
            part2_logit_lens[arm][fmt] = {}
            for fm in ("primary", "raw"):
                metas_p = [metas_by_form[fm][int(i)] for _ in range(n_s) for i in fix]
                preds_p = np.concatenate([p[fix] for p in preds_pool[fm]], axis=0)
                ll_t1_p = np.concatenate([x[:, fix] for x in ll_t1_pool[fm]], axis=1)
                ll_dl_p = np.concatenate([x[:, fix, :] for x in ll_dl_pool[fm]], axis=1)
                ll_rms_p = np.concatenate([x[:, fix] for x in ll_rms_pool[fm]], axis=1)
                part1_forensics[arm][fmt][fm] = compute_wrong_answer_identity_forensics(
                    preds_p, metas_p, ans_p, mid_p, comp_p, rec_p, digit_id_to_val
                )
                part2_logit_lens[arm][fmt][fm] = summarize_logit_lens_curve(
                    ll_t1_p, ll_dl_p, ll_rms_p, ans_p, digit_ids, metas_p
                )

            p_pri_all = np.concatenate([p[fix] for p in preds_pool["primary"]], axis=0)
            p_raw_all = np.concatenate([p[fix] for p in preds_pool["raw"]], axis=0)
            ok_pri = np.array([digit_id_to_val.get(int(t), -1) for t in p_pri_all]) == ans_p
            ok_raw = np.array([digit_id_to_val.get(int(t), -1) for t in p_raw_all]) == ans_p
            part1_forensics[arm][fmt]["paired_raw_vs_primary"] = {
                "n_obs": int(len(ans_p)),
                "both_right": round(float(np.mean(ok_raw & ok_pri)), 5),
                "raw_only_right": round(float(np.mean(ok_raw & ~ok_pri)), 5),
                "pri_only_right": round(float(np.mean(~ok_raw & ok_pri)), 5),
                "both_wrong": round(float(np.mean(~ok_raw & ~ok_pri)), 5),
                "n_raw_only_right": int(np.sum(ok_raw & ~ok_pri)),
                "n_pri_only_right": int(np.sum(~ok_raw & ok_pri)),
            }

    # Live parity check against committed KV14 T2 numbers
    parity_t2: dict[str, Any] = {}
    for arm in ("UNTOUCHED", "U6B@500", "W3@1000", "Y_SPEC4@500"):
        obs_p = part1_forensics[arm]["V:T2_table_markdown"]["primary"]["all"]["acc_gold"]
        obs_r = part1_forensics[arm]["V:T2_table_markdown"]["raw"]["all"]["acc_gold"]
        dp = abs(obs_p - PINNED_KV14_T2_PRI_REFS[arm])
        dr = abs(obs_r - PINNED_KV14_T2_RAW_REFS[arm])
        parity_t2[arm] = {
            "pri_obs": obs_p, "pri_ref_kv14": PINNED_KV14_T2_PRI_REFS[arm], "pri_abs_diff": round(dp, 5),
            "raw_obs": obs_r, "raw_ref_kv14": PINNED_KV14_T2_RAW_REFS[arm], "raw_abs_diff": round(dr, 5),
        }
        assert dp <= LIVE_KV14_PARITY_TOL and dr <= LIVE_KV14_PARITY_TOL, (arm, parity_t2[arm])
    print(f"  [LIVE T2 PARITY vs KV14 OK] { {k: (v['pri_abs_diff'], v['raw_abs_diff']) for k, v in parity_t2.items()} }", flush=True)

    w3_t2_f_pri = part1_forensics["W3@1000"]["V:T2_table_markdown"]["primary"]["all"]
    w3_t2_pair = part1_forensics["W3@1000"]["V:T2_table_markdown"]["paired_raw_vs_primary"]
    grn_m = w3_t2_f_pri["non_exclusive_wrong_matches"]["pred_eq_gold_row_num"]
    print(
        f"  [PART 1 W3@1000 T2] raw_only_right={w3_t2_pair['raw_only_right']:.4f} ({w3_t2_pair['n_raw_only_right']}/{w3_t2_pair['n_obs']}) | "
        f"pri_only_right={w3_t2_pair['pri_only_right']:.4f} | "
        f"wrong pred==gold_row_num: {grn_m['rate_given_wrong_eligible']} ({grn_m['n_hits']}/{grn_m['n_wrong_eligible']}, "
        f"unif=0.125, marg={grn_m['chance_empirical_marginal']})",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # Dedicated W3@1000 T2 raw_only_right Logit Lens + Exact 201-Component DLA Analysis
    # -----------------------------------------------------------------------
    assert comp_names_ref is not None
    n_comp = len(comp_names_ref)
    t2_ans = sub_ans[t2_ix]
    t2_rank_mask = make_stratified_rank_mask(sub_rec[t2_ix])  # exact 40 rec / 40 nr ranking vs OOS split!
    assert int(np.sum(sub_rec[t2_ix[t2_rank_mask]])) == 40 and int(np.sum(sub_rec[t2_ix[~t2_rank_mask]])) == 40

    ror_pri_dla_margin: list[np.ndarray] = []
    ror_raw_dla_margin: list[np.ndarray] = []
    ror_pri_dla_gold: list[np.ndarray] = []
    ror_raw_dla_gold: list[np.ndarray] = []
    ror_pri_dla_wrong: list[np.ndarray] = []
    ror_raw_dla_wrong: list[np.ndarray] = []
    ror_pre_pri_margin: list[np.ndarray] = []
    ror_pre_raw_margin: list[np.ndarray] = []
    ror_pre_pri_gold: list[np.ndarray] = []
    ror_pre_raw_gold: list[np.ndarray] = []
    ror_pre_pri_wrong: list[np.ndarray] = []
    ror_pre_raw_wrong: list[np.ndarray] = []
    ror_rms_pri_list: list[float] = []
    ror_rms_raw_list: list[float] = []
    ror_is_rank: list[bool] = []
    ror_ll_pri_t1_list: list[np.ndarray] = []
    ror_ll_pri_dl_list: list[np.ndarray] = []
    ror_ll_pri_rms_list: list[np.ndarray] = []
    ror_ll_raw_t1_list: list[np.ndarray] = []
    ror_ll_raw_dl_list: list[np.ndarray] = []
    ror_ll_raw_rms_list: list[np.ndarray] = []
    ror_ans_list: list[int] = []
    ror_wf_list: list[int] = []
    ror_metas_pri_list: list[dict[str, Any]] = []
    n_ror_excluded_non_digit = 0

    for s in SEEDS_3:
        p_pri_v = np.array([digit_id_to_val.get(int(t), -1) for t in w3_t2_pred_pri[s]], dtype=np.int64)
        p_raw_v = np.array([digit_id_to_val.get(int(t), -1) for t in w3_t2_pred_raw[s]], dtype=np.int64)
        ror_raw_all = (p_raw_v == t2_ans) & (p_pri_v != t2_ans)
        n_ror_excluded_non_digit += int(np.sum(ror_raw_all & (p_pri_v < 0)))
        ror_mask = ror_raw_all & (p_pri_v >= 0)
        for i in np.where(ror_mask)[0]:
            g = int(t2_ans[i])
            w = int(p_pri_v[i])  # LOCKED to primary's exact wrong digit across BOTH forms!
            d_p = w3_t2_dla_pri[s][:, i, :]
            d_r = w3_t2_dla_raw[s][:, i, :]
            dp_pre = w3_t2_dla_pre_pri[s][:, i, :]
            dr_pre = w3_t2_dla_pre_raw[s][:, i, :]
            ror_pri_dla_margin.append(d_p[:, g] - d_p[:, w])
            ror_raw_dla_margin.append(d_r[:, g] - d_r[:, w])
            ror_pri_dla_gold.append(d_p[:, g])
            ror_raw_dla_gold.append(d_r[:, g])
            ror_pri_dla_wrong.append(d_p[:, w])
            ror_raw_dla_wrong.append(d_r[:, w])
            ror_pre_pri_margin.append(dp_pre[:, g] - dp_pre[:, w])
            ror_pre_raw_margin.append(dr_pre[:, g] - dr_pre[:, w])
            ror_pre_pri_gold.append(dp_pre[:, g])
            ror_pre_raw_gold.append(dr_pre[:, g])
            ror_pre_pri_wrong.append(dp_pre[:, w])
            ror_pre_raw_wrong.append(dr_pre[:, w])
            ror_rms_pri_list.append(float(w3_t2_rms_pri[s][i]))
            ror_rms_raw_list.append(float(w3_t2_rms_raw[s][i]))
            ror_is_rank.append(bool(t2_rank_mask[int(i)]))
            ror_ll_pri_t1_list.append(w3_t2_ll_pri[s][0][:, i])
            ror_ll_pri_dl_list.append(w3_t2_ll_pri[s][1][:, i, :])
            ror_ll_pri_rms_list.append(w3_t2_ll_pri[s][2][:, i])
            ror_ll_raw_t1_list.append(w3_t2_ll_raw[s][0][:, i])
            ror_ll_raw_dl_list.append(w3_t2_ll_raw[s][1][:, i, :])
            ror_ll_raw_rms_list.append(w3_t2_ll_raw[s][2][:, i])
            ror_ans_list.append(g)
            ror_wf_list.append(w)
            ror_metas_pri_list.append(t2_metas_pri[int(i)])

    assert len(ror_pri_dla_margin) > 0, "Expected non-empty raw_only_right set on W3@1000 T2"
    M_pri = np.stack(ror_pri_dla_margin, axis=1)
    M_raw = np.stack(ror_raw_dla_margin, axis=1)
    G_pri = np.stack(ror_pri_dla_gold, axis=1)
    G_raw = np.stack(ror_raw_dla_gold, axis=1)
    W_pri = np.stack(ror_pri_dla_wrong, axis=1)
    W_raw = np.stack(ror_raw_dla_wrong, axis=1)
    M_diff = M_pri - M_raw
    G_diff = G_pri - G_raw
    W_diff = W_pri - W_raw

    M_pre_pri = np.stack(ror_pre_pri_margin, axis=1)
    M_pre_raw = np.stack(ror_pre_raw_margin, axis=1)
    M_pre_diff = M_pre_pri - M_pre_raw
    G_pre_pri = np.stack(ror_pre_pri_gold, axis=1)
    G_pre_raw = np.stack(ror_pre_raw_gold, axis=1)
    W_pre_pri = np.stack(ror_pre_pri_wrong, axis=1)
    W_pre_raw = np.stack(ror_pre_raw_wrong, axis=1)

    rms_pri_arr = np.asarray(ror_rms_pri_list, dtype=np.float64)
    rms_raw_arr = np.asarray(ror_rms_raw_list, dtype=np.float64)
    norm_dilution_summary = {
        "mean_rms_final_primary": round(float(np.mean(rms_pri_arr)), 4),
        "mean_rms_final_raw": round(float(np.mean(rms_raw_arr)), 4),
        "mean_ratio_rms_pri_over_raw": round(float(np.mean(rms_pri_arr / rms_raw_arr)), 5),
        "note": "Exact identity: dla_normed = dla_prenorm / RMS(h_34).",
    }
    even_mask = np.asarray(ror_is_rank, dtype=bool)
    odd_mask = ~even_mask
    assert int(np.sum(even_mask)) > 0 and int(np.sum(odd_mask)) > 0, (int(np.sum(even_mask)), int(np.sum(odd_mask)))

    ror_ll_pri_curve = summarize_logit_lens_curve(
        np.stack(ror_ll_pri_t1_list, axis=1),
        np.stack(ror_ll_pri_dl_list, axis=1),
        np.stack(ror_ll_pri_rms_list, axis=1),
        np.asarray(ror_ans_list, dtype=np.int64),
        digit_ids,
        ror_metas_pri_list,
        wrong_final_digits=np.asarray(ror_wf_list, dtype=np.int64),
    )
    ror_ll_raw_curve = summarize_logit_lens_curve(
        np.stack(ror_ll_raw_t1_list, axis=1),
        np.stack(ror_ll_raw_dl_list, axis=1),
        np.stack(ror_ll_raw_rms_list, axis=1),
        np.asarray(ror_ans_list, dtype=np.int64),
        digit_ids,
        ror_metas_pri_list,
        wrong_final_digits=np.asarray(ror_wf_list, dtype=np.int64),
    )

    def _band_sum(mat: np.ndarray, pred_fn) -> float:
        ix = [ci for ci, cn in enumerate(comp_names_ref) if pred_fn(cn)]
        return round(float(np.mean(mat[ix, :].sum(axis=0))), 4) if ix else 0.0

    def _is_head(cn: str) -> bool:
        return bool(re.match(r"^L(\d+)H(\d+)$", cn))

    def _layer_of(cn: str) -> int:
        m = re.match(r"^L(\d+)", cn)
        return int(m.group(1)) if m else -1

    bands = [
        ("L15_in_total", lambda c: c == "L15_in"),
        ("L15_to_L23_heads", lambda c: _is_head(c) and 15 <= _layer_of(c) <= 23),
        ("L15_to_L23_MLPs", lambda c: c.endswith("_MLP") and 15 <= _layer_of(c) <= 23),
        ("L15_to_L23_PLEs", lambda c: c.endswith("_PLE") and 15 <= _layer_of(c) <= 23),
        ("L24_to_L29_heads", lambda c: _is_head(c) and 24 <= _layer_of(c) <= 29),
        ("L24_to_L29_MLPs", lambda c: c.endswith("_MLP") and 24 <= _layer_of(c) <= 29),
        ("L24_to_L29_PLEs", lambda c: c.endswith("_PLE") and 24 <= _layer_of(c) <= 29),
        ("L30_to_L33_heads", lambda c: _is_head(c) and 30 <= _layer_of(c) <= 33),
        ("L30_to_L33_MLPs", lambda c: c.endswith("_MLP") and 30 <= _layer_of(c) <= 33),
        ("L30_to_L33_PLEs", lambda c: c.endswith("_PLE") and 30 <= _layer_of(c) <= 33),
        ("L34_global_heads", lambda c: _is_head(c) and _layer_of(c) == 34),
        ("L34_MLP", lambda c: c == "L34_MLP"),
        ("L34_PLE", lambda c: c == "L34_PLE"),
        ("ALL_201_SUM", lambda c: True),
    ]
    dla_band_summary = {}
    for bname, pfn in bands:
        dla_band_summary[bname] = {
            "pri_margin_gold_minus_wrong": _band_sum(M_pri, pfn),
            "raw_margin_gold_minus_wrong": _band_sum(M_raw, pfn),
            "diff_pri_minus_raw": _band_sum(M_diff, pfn),
            "pri_gold_logit": _band_sum(G_pri, pfn),
            "raw_gold_logit": _band_sum(G_raw, pfn),
            "diff_gold_pri_minus_raw": _band_sum(G_diff, pfn),
            "pri_wrong_logit": _band_sum(W_pri, pfn),
            "raw_wrong_logit": _band_sum(W_raw, pfn),
            "diff_wrong_pri_minus_raw": _band_sum(W_diff, pfn),
            "prenorm_pri_margin": _band_sum(M_pre_pri, pfn),
            "prenorm_raw_margin": _band_sum(M_pre_raw, pfn),
            "prenorm_diff_pri_minus_raw": _band_sum(M_pre_diff, pfn),
            "prenorm_diff_gold": _band_sum(G_pre_pri - G_pre_raw, pfn),
            "prenorm_diff_wrong": _band_sum(W_pre_pri - W_pre_raw, pfn),
        }

    mean_pri = M_pri.mean(axis=1)
    mean_raw = M_raw.mean(axis=1)
    mean_diff = M_diff.mean(axis=1)
    mean_g_pri = G_pri.mean(axis=1)
    mean_g_raw = G_raw.mean(axis=1)
    mean_w_pri = W_pri.mean(axis=1)
    mean_w_raw = W_raw.mean(axis=1)
    mean_pre_pri = M_pre_pri.mean(axis=1)
    mean_pre_raw = M_pre_raw.mean(axis=1)
    mean_pre_diff = M_pre_diff.mean(axis=1)
    mean_pre_g_diff = (G_pre_pri - G_pre_raw).mean(axis=1)
    mean_pre_w_diff = (W_pre_pri - W_pre_raw).mean(axis=1)
    mean_diff_even = M_diff[:, even_mask].mean(axis=1)
    mean_diff_odd = M_diff[:, odd_mask].mean(axis=1)

    def _comp_row(ci: int) -> dict[str, Any]:
        return {
            "component": comp_names_ref[ci],
            "pri_margin": round(float(mean_pri[ci]), 4),
            "raw_margin": round(float(mean_raw[ci]), 4),
            "diff_pri_minus_raw": round(float(mean_diff[ci]), 4),
            "diff_even_rank_split": round(float(mean_diff_even[ci]), 4),
            "diff_odd_oos_split": round(float(mean_diff_odd[ci]), 4),
            "pri_gold": round(float(mean_g_pri[ci]), 4),
            "raw_gold": round(float(mean_g_raw[ci]), 4),
            "diff_gold": round(float(mean_g_pri[ci] - mean_g_raw[ci]), 4),
            "pri_wrong": round(float(mean_w_pri[ci]), 4),
            "raw_wrong": round(float(mean_w_raw[ci]), 4),
            "diff_wrong": round(float(mean_w_pri[ci] - mean_w_raw[ci]), 4),
            "prenorm_pri_margin": round(float(mean_pre_pri[ci]), 4),
            "prenorm_raw_margin": round(float(mean_pre_raw[ci]), 4),
            "prenorm_diff": round(float(mean_pre_diff[ci]), 4),
            "prenorm_diff_gold": round(float(mean_pre_g_diff[ci]), 4),
            "prenorm_diff_wrong": round(float(mean_pre_w_diff[ci]), 4),
        }

    l29h0_ci = comp_names_ref.index("L29H0")
    l29h0_summary = _comp_row(l29h0_ci)

    order_all_neg_diff = np.argsort(mean_diff)
    order_all_neg_pri = np.argsort(mean_pri)
    head_cis = [ci for ci, cn in enumerate(comp_names_ref) if _is_head(cn)]
    head_l30_34_cis = [ci for ci in head_cis if _layer_of(comp_names_ref[ci]) >= 30]
    head_l34_cis = [ci for ci in head_cis if _layer_of(comp_names_ref[ci]) == 34]

    top5_heads_even_cis = sorted(head_cis, key=lambda ci: float(mean_diff_even[ci]))[:5]
    top3_l30_34_even_cis = sorted(head_l30_34_cis, key=lambda ci: float(mean_diff_even[ci]))[:3]
    top10_heads_all_cis = sorted(head_cis, key=lambda ci: float(mean_diff[ci]))[:10]

    def _parse_lh(cn: str) -> tuple[int, int]:
        m = re.match(r"^L(\d+)H(\d+)$", cn)
        assert m is not None
        return int(m.group(1)), int(m.group(2))

    top5_heads_even = [_parse_lh(comp_names_ref[ci]) for ci in top5_heads_even_cis]
    top3_l30_34_even = [_parse_lh(comp_names_ref[ci]) for ci in top3_l30_34_even_cis]

    print(
        f"  [PART 3 DLA EXACTNESS] max_abs_errs={w3_t2_dla_errs} | "
        f"RMS(h34) pri={norm_dilution_summary['mean_rms_final_primary']} raw={norm_dilution_summary['mean_rms_final_raw']} "
        f"ratio={norm_dilution_summary['mean_ratio_rms_pri_over_raw']}",
        flush=True,
    )
    print(
        f"  [BAND diff(pri-raw)] L15_in={dla_band_summary['L15_in_total']['diff_pri_minus_raw']:+.2f}, "
        f"L15-23_h={dla_band_summary['L15_to_L23_heads']['diff_pri_minus_raw']:+.2f}, "
        f"L15-23_mlp={dla_band_summary['L15_to_L23_MLPs']['diff_pri_minus_raw']:+.2f}, "
        f"L24-29_h={dla_band_summary['L24_to_L29_heads']['diff_pri_minus_raw']:+.2f}, "
        f"L24-29_mlp={dla_band_summary['L24_to_L29_MLPs']['diff_pri_minus_raw']:+.2f}, "
        f"L30-33_h={dla_band_summary['L30_to_L33_heads']['diff_pri_minus_raw']:+.2f}, "
        f"L30-33_mlp={dla_band_summary['L30_to_L33_MLPs']['diff_pri_minus_raw']:+.2f}, "
        f"L34_h={dla_band_summary['L34_global_heads']['diff_pri_minus_raw']:+.2f}, "
        f"L34_mlp={dla_band_summary['L34_MLP']['diff_pri_minus_raw']:+.2f}",
        flush=True,
    )
    print(
        f"  [TOP-5 EVEN CULPRITS] {[comp_names_ref[ci] for ci in top5_heads_even_cis]} | "
        f"TOP-3 L30-34: {[comp_names_ref[ci] for ci in top3_l30_34_even_cis]} | "
        f"L29H0 diff={l29h0_summary['diff_pri_minus_raw']:+.3f} (pri_g={l29h0_summary['pri_gold']:+.3f}, pri_w={l29h0_summary['pri_wrong']:+.3f})",
        flush=True,
    )

    attn_watch: set[tuple[int, int]] = set()
    for ci in top10_heads_all_cis + head_l34_cis:
        attn_watch.add(_parse_lh(comp_names_ref[ci]))
    for lh in ((24, 7), (24, 3), (27, 7), (29, 0), (29, 1), (29, 5)):
        attn_watch.add(lh)

    part3_culprit_attn: dict[str, Any] = {"primary": {}, "raw": {}}
    for fm in ("primary", "raw"):
        metas_t2 = t2_metas_pri if fm == "primary" else t2_metas_raw
        acc_attn: dict[str, dict[str, list[np.ndarray]]] = {
            f"L{l}H{h}": {} for (l, h) in sorted(attn_watch)
        }
        ror_flags_per_seed: list[np.ndarray] = []
        for s in SEEDS_3:
            p_pri_v = np.array([digit_id_to_val.get(int(t), -1) for t in w3_t2_pred_pri[s]], dtype=np.int64)
            p_raw_v = np.array([digit_id_to_val.get(int(t), -1) for t in w3_t2_pred_raw[s]], dtype=np.int64)
            ror_flags_per_seed.append((p_raw_v == t2_ans) & (p_pri_v != t2_ans) & (p_pri_v >= 0))

            ix_mod.apply_dq_dict_exact(lm, orig_snap, dq_loaded["W3@1000"][s])
            try:
                out_a = replay_l15_to_l34_full_autopsy(
                    lm, W_lm, softcap, caches[fm], t2_ix, digit_ids, dev,
                    metas=metas_t2, collect_attn_layers_heads=attn_watch, bs=32,
                )
                for hk, kd in out_a["attn_stats"].items():
                    for k, arr in kd.items():
                        acc_attn[hk].setdefault(k, []).append(arr)
            finally:
                old_s2.restore_q_weights_any_hd(lm, orig_snap)

        ror_cat = np.concatenate(ror_flags_per_seed, axis=0)
        for hk in sorted(acc_attn.keys()):
            part3_culprit_attn[fm][hk] = {
                "all": {k: round(float(np.mean(np.concatenate(vs))), 5) for k, vs in acc_attn[hk].items()},
                "raw_only_right": {
                    k: round(float(np.mean(np.concatenate(vs)[ror_cat])), 5) for k, vs in acc_attn[hk].items()
                },
            }

    # -----------------------------------------------------------------------
    # PART 4a: Bidirectional raw <-> primary h_ans patching at L15_in, L20, L24, L27, L29
    # -----------------------------------------------------------------------
    print("[PART 4a] Running bidirectional raw <-> primary h_ans patching at L15_in/L20/L24/L27/L29...", flush=True)
    patch_set = set(PATCH_CHECKPOINTS)
    part4a_patch: dict[str, dict[str, dict[str, list[float]]]] = {
        fmt: {d: {ck: [] for ck in PATCH_CHECKPOINTS} for d in ("raw_into_primary", "primary_into_raw")}
        for fmt in TARGET_FORMATS
    }
    for s in SEEDS_3:
        ix_mod.apply_dq_dict_exact(lm, orig_snap, dq_loaded["W3@1000"][s])
        try:
            cap_pri = replay_l15_to_l34_full_autopsy(
                lm, W_lm, softcap, caches["primary"], all_local_idxs, digit_ids, dev,
                capture_h_at=patch_set, bs=32,
            )["captured_h"]
            cap_raw = replay_l15_to_l34_full_autopsy(
                lm, W_lm, softcap, caches["raw"], all_local_idxs, digit_ids, dev,
                capture_h_at=patch_set, bs=32,
            )["captured_h"]

            for ck in PATCH_CHECKPOINTS:
                out_r2p = replay_l15_to_l34_full_autopsy(
                    lm, W_lm, softcap, caches["primary"], all_local_idxs, digit_ids, dev,
                    patch_h_at=(ck, cap_raw[ck]), bs=32,
                )["pred_top1"]
                out_p2r = replay_l15_to_l34_full_autopsy(
                    lm, W_lm, softcap, caches["raw"], all_local_idxs, digit_ids, dev,
                    patch_h_at=(ck, cap_pri[ck]), bs=32,
                )["pred_top1"]
                for fmt in TARGET_FORMATS:
                    fix = local_by_fmt[fmt]
                    acc_r2p = float(np.mean(np.array([digit_id_to_val.get(int(t), -1) for t in out_r2p[fix]]) == sub_ans[fix]))
                    acc_p2r = float(np.mean(np.array([digit_id_to_val.get(int(t), -1) for t in out_p2r[fix]]) == sub_ans[fix]))
                    part4a_patch[fmt]["raw_into_primary"][ck].append(acc_r2p)
                    part4a_patch[fmt]["primary_into_raw"][ck].append(acc_p2r)
        finally:
            old_s2.restore_q_weights_any_hd(lm, orig_snap)

    part4a_summary: dict[str, Any] = {}
    for fmt in TARGET_FORMATS:
        part4a_summary[fmt] = {
            "baseline_primary": part1_forensics["W3@1000"][fmt]["primary"]["all"]["acc_gold"],
            "baseline_raw": part1_forensics["W3@1000"][fmt]["raw"]["all"]["acc_gold"],
            "raw_into_primary": {
                ck: {"mean": round(float(np.mean(vs)), 5), "per_seed": [round(float(x), 5) for x in vs]}
                for ck, vs in part4a_patch[fmt]["raw_into_primary"].items()
            },
            "primary_into_raw": {
                ck: {"mean": round(float(np.mean(vs)), 5), "per_seed": [round(float(x), 5) for x in vs]}
                for ck, vs in part4a_patch[fmt]["primary_into_raw"].items()
            },
        }
    print(
        f"  [PART 4a T2 PATCH] raw->pri: { {ck: part4a_summary['V:T2_table_markdown']['raw_into_primary'][ck]['mean'] for ck in PATCH_CHECKPOINTS} } | "
        f"pri->raw: { {ck: part4a_summary['V:T2_table_markdown']['primary_into_raw'][ck]['mean'] for ck in PATCH_CHECKPOINTS} }",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # PART 4b: Out-of-Sample Causal Knockout Screen (ranked on EVEN T2, verified on ODD T2)
    # -----------------------------------------------------------------------
    print("[PART 4b] Running out-of-sample causal zero-ablation screen (W3@1000, 3 seeds)...", flush=True)
    knockout_specs: list[tuple[str, dict[str, Any]]] = []
    seen_specs: set[str] = set()

    def _add_ko(name: str, kw: dict[str, Any]) -> None:
        if name not in seen_specs:
            seen_specs.add(name)
            knockout_specs.append((name, kw))

    for rank_i, lh in enumerate(top5_heads_even, 1):
        _add_ko(f"KO_TOP{rank_i}_L{lh[0]}H{lh[1]}", {"zero_heads": {lh}})
    _add_ko("KO_TOP2_CUM", {"zero_heads": set(top5_heads_even[:2])})
    _add_ko("KO_TOP3_CUM", {"zero_heads": set(top5_heads_even[:3])})
    _add_ko("KO_TOP5_CUM", {"zero_heads": set(top5_heads_even[:5])})
    _add_ko("KO_L29H0", {"zero_heads": {(29, 0)}})
    for rank_i, lh in enumerate(top3_l30_34_even, 1):
        _add_ko(f"KO_L30_34_TOP{rank_i}_L{lh[0]}H{lh[1]}", {"zero_heads": {lh}})
    _add_ko("KO_L30_34_TOP3_CUM", {"zero_heads": set(top3_l30_34_even)})
    _add_ko("KO_ALL_L34_HEADS", {"zero_attn_layers": {34}})
    _add_ko("KO_ALL_L30_34_ATTN", {"zero_attn_layers": {30, 31, 32, 33, 34}})
    _add_ko("KO_ALL_L30_34_MLP", {"zero_mlp_layers": {30, 31, 32, 33, 34}})
    _add_ko("KO_ALL_L30_34_PLE", {"zero_ple_layers": {30, 31, 32, 33, 34}})

    part4b_knockouts: dict[str, Any] = {}
    t2_rank_local = t2_ix[t2_rank_mask]
    t2_oos_local = t2_ix[~t2_rank_mask]
    assert int(np.sum(sub_rec[t2_rank_local])) == 40 and int(np.sum(sub_rec[t2_oos_local])) == 40

    # Compute exact un-ablated W3@1000 baselines on all 5 Part 4b slices (for self-contained OOS deltas)
    base_rank_pri = float(
        np.mean([np.mean(np.array([digit_id_to_val.get(int(t), -1) for t in w3_t2_pred_pri[s][t2_rank_mask]]) == t2_ans[t2_rank_mask]) for s in SEEDS_3])
    )
    base_rank_raw = float(
        np.mean([np.mean(np.array([digit_id_to_val.get(int(t), -1) for t in w3_t2_pred_raw[s][t2_rank_mask]]) == t2_ans[t2_rank_mask]) for s in SEEDS_3])
    )
    base_oos_pri = float(
        np.mean([np.mean(np.array([digit_id_to_val.get(int(t), -1) for t in w3_t2_pred_pri[s][~t2_rank_mask]]) == t2_ans[~t2_rank_mask]) for s in SEEDS_3])
    )
    base_oos_raw = float(
        np.mean([np.mean(np.array([digit_id_to_val.get(int(t), -1) for t in w3_t2_pred_raw[s][~t2_rank_mask]]) == t2_ans[~t2_rank_mask]) for s in SEEDS_3])
    )
    base_t2_pri = part1_forensics["W3@1000"]["V:T2_table_markdown"]["primary"]["all"]["acc_gold"]
    base_t2_raw = part1_forensics["W3@1000"]["V:T2_table_markdown"]["raw"]["all"]["acc_gold"]
    part4b_baselines = {
        "T2_all": {"primary": base_t2_pri, "raw": base_t2_raw},
        "T2_rank_split": {"primary": round(base_rank_pri, 5), "raw": round(base_rank_raw, 5)},
        "T2_oos_split": {"primary": round(base_oos_pri, 5), "raw": round(base_oos_raw, 5)},
        "T1_all": {
            "primary": part1_forensics["W3@1000"]["V:T1_table_near"]["primary"]["all"]["acc_gold"],
            "raw": part1_forensics["W3@1000"]["V:T1_table_near"]["raw"]["all"]["acc_gold"],
        },
        "table_rows_2": {
            "primary": part1_forensics["W3@1000"]["table_rows_2"]["primary"]["all"]["acc_gold"],
            "raw": part1_forensics["W3@1000"]["table_rows_2"]["raw"]["all"]["acc_gold"],
        },
    }

    for ko_name, ko_kw in knockout_specs:
        res_acc: dict[str, dict[str, list[float]]] = {
            k: {"primary": [], "raw": []}
            for k in ("T2_all", "T2_rank_split", "T2_oos_split", "T1_all", "table_rows_2")
        }
        for s in SEEDS_3:
            ix_mod.apply_dq_dict_exact(lm, orig_snap, dq_loaded["W3@1000"][s])
            try:
                for fm in ("primary", "raw"):
                    preds = replay_l15_to_l34_full_autopsy(
                        lm, W_lm, softcap, caches[fm], all_local_idxs, digit_ids, dev, bs=32, **ko_kw
                    )["pred_top1"]
                    p_vals = np.array([digit_id_to_val.get(int(t), -1) for t in preds], dtype=np.int64)
                    ok = p_vals == sub_ans
                    res_acc["T2_all"][fm].append(float(np.mean(ok[t2_ix])))
                    res_acc["T2_rank_split"][fm].append(float(np.mean(ok[t2_rank_local])))
                    res_acc["T2_oos_split"][fm].append(float(np.mean(ok[t2_oos_local])))
                    res_acc["T1_all"][fm].append(float(np.mean(ok[t1_ix])))
                    res_acc["table_rows_2"][fm].append(float(np.mean(ok[tb_ix])))
            finally:
                old_s2.restore_q_weights_any_hd(lm, orig_snap)

        part4b_knockouts[ko_name] = {
            "spec": {k: sorted(list(v)) for k, v in ko_kw.items()},
            "means": {
                k: {fm: round(float(np.mean(res_acc[k][fm])), 5) for fm in ("primary", "raw")}
                for k in res_acc
            },
            "delta_vs_base_T2_all": {
                "primary": round(float(np.mean(res_acc["T2_all"]["primary"])) - base_t2_pri, 5),
                "raw": round(float(np.mean(res_acc["T2_all"]["raw"])) - base_t2_raw, 5),
            },
            "delta_vs_base_T2_oos_split": {
                "primary": round(float(np.mean(res_acc["T2_oos_split"]["primary"])) - base_oos_pri, 5),
                "raw": round(float(np.mean(res_acc["T2_oos_split"]["raw"])) - base_oos_raw, 5),
            },
        }
        m_k = part4b_knockouts[ko_name]["means"]
        print(
            f"  [{ko_name:24s}] T2_pri={m_k['T2_all']['primary']:.4f} (oos={m_k['T2_oos_split']['primary']:.4f}) | "
            f"T2_raw={m_k['T2_all']['raw']:.4f} | T1_pri={m_k['T1_all']['primary']:.4f} | tbl2_pri={m_k['table_rows_2']['primary']:.4f}",
            flush=True,
        )

    # Cleanup GPU & verify all 9 deltas untouched post-run
    del model, lm, lm_head, W_lm, caches
    gc.collect()
    torch.cuda.empty_cache()
    post_vram_mb = round(float(torch.cuda.memory_allocated() / (1024.0 * 1024.0)), 3)

    for arm in ("U6B@500", "W3@1000", "Y_SPEC4@500"):
        for s in SEEDS_3:
            assert old_s2.sha256_file(dpm[arm][s]) == EXPECTED_DELTA_SHAS[arm][s], (arm, s)

    report = {
        "status": "COMPLETED_OK",
        "schema_version": "item_kv14b_t2_post_l29_autopsy_v1",
        "experiment": "item_kv14b_t2_post_l29_chat_wrapper_autopsy",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "open_book_disclaimer": (
            "Exploratory open-book diagnostic on saved chat-model deltas; zero training; "
            "zero raw prompt/reply/token text stored; zero paper/ edits."
        ),
        "zero_text_stored": True,
        "q_row_only_deltas_asserted": True,
        "all_9_upstream_deltas_verified_post_run": True,
        "allow_tf32": False,
        "gpu_power_cap_watts_verified": pwr_cap,
        "upstream_delta_shas_verified": delta_shas_verified,
        "live_t2_parity_vs_kv14": parity_t2,
        "part1_wrong_answer_identity_forensics": part1_forensics,
        "part2_logit_lens_21_depths": {
            "by_arm_format_form": part2_logit_lens,
            "w3_t2_raw_only_right_subset": {
                "n_obs_pooled_3seeds": int(len(ror_ans_list)),
                "n_ror_excluded_non_digit": int(n_ror_excluded_non_digit),
                "n_rank_split": int(np.sum(even_mask)),
                "n_oos_split": int(np.sum(odd_mask)),
                "primary_curve": ror_ll_pri_curve,
                "raw_curve": ror_ll_raw_curve,
            },
        },
        "part3_exact_linear_dla_w3_t2_raw_only_right": {
            "n_components": n_comp,
            "n_ror_excluded_non_digit": int(n_ror_excluded_non_digit),
            "dla_exactness_max_abs_errs": w3_t2_dla_errs,
            "norm_dilution_summary": norm_dilution_summary,
            "L29H0_damper_summary": l29h0_summary,
            "layer_band_summary": dla_band_summary,
            "top20_most_negative_diff_pri_minus_raw": [_comp_row(int(ci)) for ci in order_all_neg_diff[:20]],
            "top15_most_positive_diff_pri_minus_raw": [_comp_row(int(ci)) for ci in order_all_neg_diff[-15:][::-1]],
            "top15_most_negative_pri_margin": [_comp_row(int(ci)) for ci in order_all_neg_pri[:15]],
            "all_8_L34_global_heads": [_comp_row(int(ci)) for ci in head_l34_cis],
            "top5_rank_split_culprit_heads": [comp_names_ref[ci] for ci in top5_heads_even_cis],
            "top3_rank_split_l30_34_heads": [comp_names_ref[ci] for ci in top3_l30_34_even_cis],
            "culprit_and_l34_head_attention_mass": part3_culprit_attn,
        },
        "part4a_bidirectional_raw_pri_h_ans_patching": part4a_summary,
        "part4b_oos_causal_knockout_screen": {
            "baselines_unablated_w3_1000": part4b_baselines,
            "knockouts": part4b_knockouts,
        },
        "post_unload_vram_mb": post_vram_mb,
        "elapsed_sec": round(time.time() - t0, 2),
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }

    txt = json.dumps(report, indent=2, allow_nan=False)
    kv14_mod._assert_no_privacy_leak(txt, "report_json")
    rep_path.write_text(txt + "\n", encoding="utf-8")
    rep_sha = old_s2.sha256_file(rep_path)
    print(
        f"\n[ITEM KV14b DONE] report={rep_path.name} ({rep_path.stat().st_size} B, sha={rep_sha[:12]}) | "
        f"elapsed={report['elapsed_sec']}s | post_vram={post_vram_mb} MB",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["self_test", "run"], required=True)
    args = ap.parse_args()
    if args.mode == "self_test":
        run_self_test()
    else:
        run_all()


if __name__ == "__main__":
    main()
