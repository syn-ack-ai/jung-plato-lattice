#!/usr/bin/env python3
"""
Exploratory Item 167 — R1c: Pre-Value Token CKA, Running-Value Probes, and Logit Lens on T1c
(ZERO Training; Referee Note 2026-12-02 20:25 PT Points 2 & 3).

STATUS: EXPLORATORY_UNREGISTERED (NO training; pre-committed BEFORE running; base models ONLY:
`google/gemma-4-E4B` and `google/gemma-4-31B`, `bf16`, native single BOS, exact B=1 unpadded;
ZERO task text or activations in git — numeric matrices, curves, counts, and SHA-256 hashes only).

Context (Referee Note 2026-12-02 20:25 PT Points 2 & 3):
  - Prior R1 (`exploratory_item167_t1c_r1_student_probe_cka_report.json`, SHA-256 `9e67c9c43bb6...`)
    scored the STEP-END token (last token of the written value), where the value is already in the
    input. Both the R1 probe results and the R1 CKA matrices are therefore labelled:
      "reads the written value; not a test of computation".
  - R1c repeats R1 at the PRE-VALUE token (strictly computed steps: 2nd statement onward of each
    chain, asserted `chain_step_idx >= 1`), reporting:
      (a) Linear CKA: band (`E4B L14..L19` vs `31B L29..L33`) and depth grid (`30/50/70/85%`),
      (b) Running-value linear probes (5-fold problem-grouped CV, float64 Ridge) + permuted control,
          amended (Author's Replies 2026-12-03 12:20 PT, 12:37 PT, & 12:41 PT) with paired operand-only,
          position-only, and shuffled-band (`[SHUFFLED(states) + operand + pos]`) baselines on identical
          CV folds & bootstrap draws, `[states + operand] - operand` on `running_val`, and referenced-
          variable recall (`prev_val` vs shuffled-band primary, position-only secondary),
      (c) Logit lens: share of steps where the correct value's first token is top-1 per layer, plus
          final-layer model-own next-token accuracy at `eq_tok` (`' '` vs `' -'` and restricted 10-way
          digit `'0'..'9'`), `pv_char_tok`, `pv_digit_tok`, and `full_value_span_top1`,
      (d) 12-band (12 x 32 = 384 PCs) quiet-vs-loud PCA readout at `eq_tok` (Author's Replies
          11:56 PT, 12:20 PT, 12:37 PT, & 12:41 PT; zero additional forward passes): reported on BOTH
          T1c-variance bands (PCA fit on train rows only) AND public-domain general-text-variance bands
          (PCA fit on 2,399 strictly public-domain Project Gutenberg passages, 13,936 states, at matched
          layers `d30/50/70/85`), with revised 12:37 PT locked readings, secondary position-only recall
          rows, and superseded 11:56 PT readings side by side.

CRITICAL GEMMA-4 TOKENIZER AUDIT (verified on all 3,952 fit + 8,636 test computed steps before running):
  Gemma-4 SentencePiece tokenizes `" = -10."` as `[' =', ' -', '1', '0', '.']`, whereas `" = 10."`
  is tokenized as `[' =', ' ', '1', '0', '.']`. Consequently:
    - At `pv_char_tok` = `digit_toks[0] - 1` (the literal token before the value's first char token),
      the current input token is `' ='` whenever `val < 0` and `' '` whenever `val >= 0`. That 1-bit
      input-token identity alone leaks `sign(val)` with linear probe `R^2 = 0.67391` on fit!
    - At `eq_tok` (`' ='`), the current input token is 100.0% identically `' ='` on EVERY step (zero
      value leakage AND zero sign leakage; asserted `n_unique_cur_toks == 1`, `token_identity_r2 == 0`).
    - At `pv_digit_tok` (`first_numeral_tok - 1`: `' '` for `val >= 0`, `' -'` for `val < 0`), the
      next token is ALWAYS the first numeral digit `'0'..'9'`; within-sign subsets (`val >= 0` at `' '`,
      `val < 0` at `' -'`) each have 100% constant current token (zero sign leakage) right before
      the first numeral!
  R1c therefore reports ALL THREE cleanly and unambiguously:
    1. `eq_tok` (`' ='`, primary strictly leak-free pre-value position): CKA, running-value probes
       (all + within-sign `val >= 0` / `val < 0`) + permuted control, and sign-token logit lens.
    2. `pv_char_tok` (literal token before value's first token): logit lens (exact Point 3c: share
       where correct value's first token `' -'` or `'0'..'9'` is top-1), PLUS CKA & probes explicitly
       accompanied by the 1-bit token-identity leakage diagnostic (`sign_leakage_r2`).
    3. `pv_digit_tok` (token before first numeral `'0'..'9'`): exact 10-way first-digit logit lens
       (all + `val >= 0` + `val < 0`), PLUS within-sign leak-free CKA & probes (`val >= 0` at `' '`
       and `val < 0` at `' -'`), plus `full_value_span_top1` logit lens for direct R1b comparison.

Two Hardware Modes:
  - `--mode band_e4b_only`: Runs on `dreamer` RTX 4090 (`24 GB`) using ALREADY-SAVED `31B L29..L33`
    states for every trace token from `item167_t1c_r0_teacher_pack_local.npz` (`3,952/3,952` fit
    steps covered!) + `google/gemma-4-E4B` base (`bf16`): outputs fit band CKA, `31B L29..L33` +
    `E4B` band & depth-grid probes (fit + test), and `E4B` per-layer logit lens (fit + test).
  - `--mode full_g4`: Runs on next G4 session: adds `google/gemma-4-31B` base depth-grid CKA &
    probes (fit + test) and `31B` per-layer logit lens (fit + test), cross-verifying `31B` fit
    `L29..L33` against the saved R0 pack (`max_abs_diff < 1e-2`).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import extract_partb_108_109_110_111_113b_cuda as PB
import item167_t1c_interleaved_chains as T1C
import run_exploratory_item167_r0_teacher_traces_cuda as R0
import run_exploratory_item167_r1_student_probe_cka_cuda as R1
import run_exploratory_item167_r1b_locate_step_layers_cuda as R1B

TEACHER_HF_ID = R0.TEACHER_HF_ID  # "google/gemma-4-31B"
STUDENT_HF_ID = R1.STUDENT_HF_ID  # "google/gemma-4-E4B"
PRIOR_R1_STEP_END_LABEL = "reads the written value; not a test of computation"
POS_NAMES = ("eq_tok", "pv_char_tok", "pv_digit_tok")
PCA_BAND_N_BANDS = 12
PCA_BAND_WIDTH = 32
PCA_BAND_TOTAL_PCS = PCA_BAND_N_BANDS * PCA_BAND_WIDTH  # 384
PCA_QUIET_THIRD_BANDS = (9, 10, 11, 12)  # 1-indexed bands 9..12 (PCs 257..384)
SPREAD_N_RANDOM_SUBSETS = 20
SPREAD_SUBSET_SEED = 167909
STUDENT_FINAL_LAYER = 41  # google/gemma-4-E4B final layer (42 layers: 0..41)
TEACHER_FINAL_LAYER = 59  # google/gemma-4-31B final layer (60 layers: 0..59)
STUDENT_CAPTURE_LAYERS = tuple(sorted(set(R1.STUDENT_ALL_LAYERS) | {STUDENT_FINAL_LAYER}))
TEACHER_CAPTURE_LAYERS = tuple(sorted(set(R0.TEACHER_ALL_LAYERS) | {TEACHER_FINAL_LAYER}))
# Extend R1's alpha_mult grid upward by 1e4..1e5 so low-d (32D) bands at n_tr~3,162-3,952
# share the same effective regularization ceiling (lam / avg_eig ~ 1000) as full-width R1.
PCA_BAND_RIDGE_ALPHA_MULT_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3, 1e4, 1e5)
# For joint `[states + operand]` two-penalty Ridge, include `inf` (exact w_S = 0 -> exact operand baseline)
# so a pure-noise state block never degrades or introduces 1e-8 floating-point dust over the operand baseline.
JOINT_STATE_ALPHA_MULT_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3, 1e4, 1e5, float("inf"))
CI_POSITIVE_EPS = 1e-6  # strictly excludes 1e-9 float dust when CI prints [0.0, 0.0]
SHARED_FIT_CV_SEED = 167950
SHARED_TEST_CV_SEED = 167960
SHARED_BOOT_SEED_FIT = 167970
SHARED_BOOT_SEED_TEST = 167980
SUPERSEDED_TAG = "SUPERSEDED_BY_2026_12_03_1220PT_AND_1237PT_AMENDMENTS"


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _eval_layers_for_model(n_layers: int, must_include: tuple[int, ...]) -> list[int]:
    """Every 2nd layer [0, 2, ..., n_layers-2] + final layer + all band & depth-grid layers."""
    s = set(range(0, n_layers, 2))
    s.add(n_layers - 1)
    s.update(int(x) for x in must_include)
    return sorted(s)


def _locate_prevalue_records_for_split(
    tok,
    items: list[dict[str, Any]],
    fewshot: list[dict[str, Any]],
    kept_indices: np.ndarray,
    fid_flat: np.ndarray,
    fid_off: np.ndarray,
    se_flat: np.ndarray,
    se_off: np.ndarray,
    tr_flat: np.ndarray | None = None,
    tr_off: np.ndarray | None = None,
) -> dict[str, Any]:
    """Build exact pre-value token indices (`eq_tok`, `pv_char_tok`, `pv_digit_tok`) and verify
    100% parity against the R0 pack's `full_ids`, `step_end`, and (when present) saved fit band."""
    prob_records: list[dict[str, Any]] = []
    eq_band_flat_idxs: list[int] = []
    pv_char_band_flat_idxs: list[int] = []
    pv_digit_band_flat_idxs: list[int] = []

    step_vals: list[int] = []
    step_prev_vals: list[int] = []
    step_signed_operands: list[int] = []
    step_op_joint_29d: list[np.ndarray] = []
    step_op_add_11d: list[np.ndarray] = []
    step_pos_feats: list[list[float]] = []
    step_recent3_raw: list[tuple[int | None, int | None, int | None]] = []
    rec_prev_m1 = rec_prev_m2 = rec_prev_m3 = rec_prev_any3 = 0
    rec_val_m1 = rec_val_any3 = 0
    rec_tr_prev_m1 = rec_tr_prev_any3 = 0
    step_pids: list[int] = []
    step_lens: list[int] = []
    step_chain_step_idxs: list[int] = []
    step_chain_ids: list[int] = []
    step_is_asked_chain: list[int] = []
    step_is_first_intro_chain: list[int] = []
    eq_cur_tok_ids: list[int] = []
    pv_char_cur_tok_ids: list[int] = []
    pv_digit_cur_tok_ids: list[int] = []

    for pi, orig_idx in enumerate(kept_indices.tolist()):
        it = items[int(orig_idx)]
        f0, f1 = int(fid_off[pi]), int(fid_off[pi + 1])
        s0, s1 = int(se_off[pi]), int(se_off[pi + 1])
        fids_pack = fid_flat[f0:f1].tolist()
        se_pack = se_flat[s0:s1].tolist()

        ptxt = T1C.build_trace_prompt(it["problem"], fewshot)
        v = T1C.verify_trace_and_extract_spans(it["gold_trace"], it)
        assert v["all_steps_and_final_correct"]
        spans = R1B._locate_step_value_token_spans(tok, ptxt, v["clean_trace"], v["step_val_char_spans"])
        assert spans[0]["full_ids"] == fids_pack, f"full_ids mismatch at pi={pi}"
        assert [sp["end_tok"] for sp in spans] == se_pack, f"step_end mismatch at pi={pi}"

        tr_pos_to_global: dict[int, int] | None = None
        if tr_flat is not None and tr_off is not None:
            t0_i, t1_i = int(tr_off[pi]), int(tr_off[pi + 1])
            tr_pos_to_global = {int(pos): (t0_i + rel) for rel, pos in enumerate(tr_flat[t0_i:t1_i].tolist())}

        asked_cid = int(it["asked_chain"])
        first_intro_cid = int(it["interleave"][0])
        # Track written variable values in exact text order: the 2 init values in problem interleave order,
        # followed by each computed step's written value as the trace progresses.
        c_init_pos = [0, 0]
        written_vals: list[int] = []
        for icid in it["interleave"]:
            if c_init_pos[int(icid)] == 0:
                written_vals.append(int(it["chains"][int(icid)]["vals"][0]))
            c_init_pos[int(icid)] += 1
        assert len(written_vals) == 2
        trace_written_vals: list[int] = []

        p_steps = []
        p_asked_flags: list[int] = []
        p_first_flags: list[int] = []
        for sp in spans:
            cstep_idx = int(sp["chain_step_idx"])
            assert cstep_idx >= 1, "Strictly computed steps (2nd statement onward) only!"
            val = int(sp["running_val"])
            cid = int(sp["chain_id"])
            tline_idx = int(sp["trace_line_idx"])
            st_ref = it["computed_steps"][tline_idx]
            assert (
                int(st_ref["chain_id"]) == cid
                and int(st_ref["chain_step_idx"]) == cstep_idx
                and int(st_ref["val"]) == val
            ), f"Step metadata mismatch at pi={pi} line={tline_idx}"
            op_char = str(st_ref["op"])
            op_digit = int(st_ref["const"])
            assert op_char in ("+", "-") and 1 <= op_digit <= 9
            signed_delta = op_digit if op_char == "+" else -op_digit
            prev_val = int(it["chains"][cid]["vals"][cstep_idx - 1])
            assert prev_val + signed_delta == val, f"Arithmetic identity failed: {prev_val} + {signed_delta} != {val}"
            r1_v = written_vals[-1]
            r2_v = written_vals[-2]
            r3_v = written_vals[-3] if len(written_vals) >= 3 else None
            step_recent3_raw.append((r1_v, r2_v, r3_v))
            rec_prev_m1 += int(prev_val == r1_v)
            rec_prev_m2 += int(prev_val == r2_v)
            rec_prev_m3 += int(r3_v is not None and prev_val == r3_v)
            rec_prev_any3 += int((prev_val == r1_v) or (prev_val == r2_v) or (r3_v is not None and prev_val == r3_v))
            rec_val_m1 += int(val == r1_v)
            rec_val_any3 += int((val == r1_v) or (val == r2_v) or (r3_v is not None and val == r3_v))
            tr1 = trace_written_vals[-1] if len(trace_written_vals) >= 1 else None
            tr2 = trace_written_vals[-2] if len(trace_written_vals) >= 2 else None
            tr3 = trace_written_vals[-3] if len(trace_written_vals) >= 3 else None
            rec_tr_prev_m1 += int(tr1 is not None and prev_val == tr1)
            rec_tr_prev_any3 += int((tr1 is not None and prev_val == tr1) or (tr2 is not None and prev_val == tr2) or (tr3 is not None and prev_val == tr3))
            written_vals.append(val)
            trace_written_vals.append(val)
            op_add = np.zeros(11, dtype=np.float64)
            op_add[0 if op_char == "+" else 1] = 1.0
            op_add[2 + (op_digit - 1)] = 1.0
            op_joint = np.zeros(29, dtype=np.float64)
            op_joint[:11] = op_add
            op_joint[11 + (0 if op_char == "+" else 9) + (op_digit - 1)] = 1.0
            is_asked = 1 if cid == asked_cid else 0
            is_first = 1 if cid == first_intro_cid else 0
            eq_tok = int(sp["eq_tok"])
            val_first_tok = int(sp["digit_toks"][0])
            pv_char_tok = val_first_tok - 1
            first_num_tok = int(sp["digit_toks"][1]) if val < 0 else int(sp["digit_toks"][0])
            pv_digit_tok = first_num_tok - 1

            # Strict zero-leakage assertions on token ordering & decoded strings
            assert eq_tok <= pv_char_tok <= pv_digit_tok < first_num_tok <= int(sp["end_tok"])
            assert pv_char_tok < val_first_tok
            first_num_str = tok.decode([fids_pack[first_num_tok]])
            assert len(first_num_str) == 1 and first_num_str in "0123456789", f"Unexpected first numeral tok {first_num_str!r}"

            if tr_pos_to_global is not None:
                assert eq_tok in tr_pos_to_global, f"eq_tok={eq_tok} missing from R0 fit band"
                assert pv_char_tok in tr_pos_to_global, f"pv_char_tok={pv_char_tok} missing from R0 fit band"
                assert pv_digit_tok in tr_pos_to_global, f"pv_digit_tok={pv_digit_tok} missing from R0 fit band"
                eq_band_flat_idxs.append(tr_pos_to_global[eq_tok])
                pv_char_band_flat_idxs.append(tr_pos_to_global[pv_char_tok])
                pv_digit_band_flat_idxs.append(tr_pos_to_global[pv_digit_tok])

            eq_cur_tok_ids.append(int(fids_pack[eq_tok]))
            pv_char_cur_tok_ids.append(int(fids_pack[pv_char_tok]))
            pv_digit_cur_tok_ids.append(int(fids_pack[pv_digit_tok]))
            step_vals.append(val)
            step_prev_vals.append(prev_val)
            step_signed_operands.append(signed_delta)
            step_op_joint_29d.append(op_joint)
            step_op_add_11d.append(op_add)
            step_pos_feats.append([float(cstep_idx), float(tline_idx), float(it["length"])])
            step_pids.append(int(pi))
            step_lens.append(int(it["length"]))
            step_chain_step_idxs.append(cstep_idx)
            step_chain_ids.append(cid)
            step_is_asked_chain.append(is_asked)
            step_is_first_intro_chain.append(is_first)
            p_asked_flags.append(is_asked)
            p_first_flags.append(is_first)
            p_steps.append(
                {
                    "eq_tok": eq_tok,
                    "eq_next_id": int(fids_pack[eq_tok + 1]),
                    "pv_char_tok": pv_char_tok,
                    "pv_char_next_id": int(fids_pack[val_first_tok]),
                    "pv_digit_tok": pv_digit_tok,
                    "pv_digit_next_id": int(fids_pack[first_num_tok]),
                    "val_toks": [int(p) for p in sp["val_toks"]],
                    "val_next_ids": [int(fids_pack[p]) for p in sp["val_toks"]],
                    "running_val": val,
                    "prev_val": prev_val,
                    "signed_operand": signed_delta,
                    "chain_id": cid,
                    "is_asked_chain": is_asked,
                    "is_first_introduced_chain": is_first,
                    "length": int(it["length"]),
                }
            )
        assert sum(p_asked_flags) * 2 == len(p_asked_flags), f"Unbalanced asked_chain in problem {pi}"
        assert sum(p_first_flags) * 2 == len(p_first_flags), f"Unbalanced first_intro_chain in problem {pi}"
        prob_records.append({"problem_pos": int(pi), "length": int(it["length"]), "full_ids": fids_pack, "steps": p_steps})

    # Assert strictly 100% constant input token at eq_tok (ZERO value or sign leakage!)
    eq_uniq = sorted(set(eq_cur_tok_ids))
    assert len(eq_uniq) == 1, f"Expected 100% constant eq_tok token id, got {eq_uniq}"

    y_arr = np.array(step_vals, dtype=np.float64)
    prev_y_arr = np.array(step_prev_vals, dtype=np.float64)
    sd_arr = np.array(step_signed_operands, dtype=np.float64)
    corr_val_op = float(np.corrcoef(y_arr, sd_arr)[0, 1]) if (np.std(y_arr) > 1e-12 and np.std(sd_arr) > 1e-12) else 0.0
    corr_prev_op = float(np.corrcoef(prev_y_arr, sd_arr)[0, 1]) if (np.std(prev_y_arr) > 1e-12 and np.std(sd_arr) > 1e-12) else 0.0
    # Quantify exact 1-bit sign/token-identity leakage R^2 for every position
    def _tok_id_r2(cur_ids: list[int]) -> dict[str, Any]:
        u = sorted(set(cur_ids))
        if len(u) <= 1:
            r2_val = 0.0
        else:
            x = np.array([1.0 if tid == u[0] else 0.0 for tid in cur_ids], dtype=np.float64)
            r = float(np.corrcoef(x, y_arr)[0, 1]) if (np.std(x) > 1e-12 and np.std(y_arr) > 1e-12) else 0.0
            r2_val = r * r
        return {
            "n_unique_cur_tok_ids": len(u),
            "unique_cur_tok_strings": [tok.decode([tid]) for tid in u],
            "cur_tok_identity_r2_on_running_val": round(float(r2_val), 5),
        }

    n_tot_st = max(1, len(step_vals))
    all_rec_vals = [v for row in step_recent3_raw for v in row if v is not None]
    recency_audit = {
        "n_steps": int(len(step_vals)),
        "prev_val_matches_last1_rate": round(rec_prev_m1 / float(n_tot_st), 5),
        "prev_val_matches_last2_rate": round(rec_prev_m2 / float(n_tot_st), 5),
        "prev_val_matches_last3_rate": round(rec_prev_m3 / float(n_tot_st), 5),
        "prev_val_in_last3_rate": round(rec_prev_any3 / float(n_tot_st), 5),
        "running_val_matches_last1_rate": round(rec_val_m1 / float(n_tot_st), 5),
        "running_val_in_last3_rate": round(rec_val_any3 / float(n_tot_st), 5),
        "trace_only_prev_val_matches_last1_rate": round(rec_tr_prev_m1 / float(n_tot_st), 5),
        "trace_only_prev_val_in_last3_rate": round(rec_tr_prev_any3 / float(n_tot_st), 5),
        "written_val_min": int(min(all_rec_vals)) if all_rec_vals else 0,
        "written_val_max": int(max(all_rec_vals)) if all_rec_vals else 0,
        "n_unique_written_vals": int(len(set(all_rec_vals))),
        "n_steps_missing_last3": int(sum(1 for row in step_recent3_raw if row[2] is None)),
    }

    return {
        "prob_records": prob_records,
        "n_problems": len(prob_records),
        "n_steps": len(step_vals),
        "y": y_arr,
        "prev_y": prev_y_arr,
        "signed_operands": sd_arr,
        "operand_joint_29d": np.asarray(step_op_joint_29d, dtype=np.float64),
        "operand_add_11d": np.asarray(step_op_add_11d, dtype=np.float64),
        "pos_feats": np.asarray(step_pos_feats, dtype=np.float64),
        "recent3_raw": step_recent3_raw,
        "recency_audit": recency_audit,
        "pids": np.array(step_pids, dtype=np.int32),
        "lengths": np.array(step_lens, dtype=np.int32),
        "chain_step_idxs": np.array(step_chain_step_idxs, dtype=np.int32),
        "chain_ids": np.array(step_chain_ids, dtype=np.int32),
        "is_asked_chain": np.array(step_is_asked_chain, dtype=np.int32),
        "is_first_introduced_chain": np.array(step_is_first_intro_chain, dtype=np.int32),
        "band_flat_idxs": {
            "eq_tok": np.array(eq_band_flat_idxs, dtype=np.int64) if eq_band_flat_idxs else None,
            "pv_char_tok": np.array(pv_char_band_flat_idxs, dtype=np.int64) if pv_char_band_flat_idxs else None,
            "pv_digit_tok": np.array(pv_digit_band_flat_idxs, dtype=np.int64) if pv_digit_band_flat_idxs else None,
        },
        "token_leakage_audit": {
            "eq_tok": _tok_id_r2(eq_cur_tok_ids),
            "pv_char_tok": _tok_id_r2(pv_char_cur_tok_ids),
            "pv_digit_tok": _tok_id_r2(pv_digit_cur_tok_ids),
        },
        "operand_and_prev_val_audit": {
            "running_val_std": round(float(np.std(y_arr)), 5),
            "prev_val_std": round(float(np.std(prev_y_arr)), 5),
            "signed_operand_std": round(float(np.std(sd_arr)), 5),
            "corr_running_val_vs_signed_operand": round(corr_val_op, 5),
            "r2_linear_running_val_from_signed_operand": round(corr_val_op * corr_val_op, 5),
            "corr_prev_val_vs_signed_operand": round(corr_prev_op, 5),
            "r2_linear_prev_val_from_signed_operand": round(corr_prev_op * corr_prev_op, 5),
        },
    }


def _extract_t31b_fit_band_from_r0_pack(pack: dict[str, np.ndarray], fit_meta: dict[str, Any]) -> dict[str, dict[int, np.ndarray]]:
    """Slice exact `31B L29..L33` pre-value states directly from the saved R0 pack (`fit_band_L29..L33`)."""
    assert str(pack["storage_mode"]) == "per_layer_L29_L33", f"Expected per_layer_L29_L33 pack, got {pack['storage_mode']}"
    out: dict[str, dict[int, np.ndarray]] = {}
    for pname in POS_NAMES:
        idxs = fit_meta["band_flat_idxs"][pname]
        assert idxs is not None and len(idxs) == fit_meta["n_steps"]
        out[pname] = {li: pack[f"fit_band_L{li}"][idxs].copy() for li in R0.TEACHER_BAND_157}
    return out


@torch.no_grad()
def _extract_model_preval_acts_and_logit_lens(
    hf_id: str,
    model_tag: str,
    capture_layers: tuple[int, ...],
    splits_meta: dict[str, dict[str, Any]],
    hf_token: str | None,
    dev: torch.device,
) -> tuple[str, dict[str, dict[str, dict[int, np.ndarray]]], dict[str, Any]]:
    """Single B=1 exact bf16 pass per split capturing hidden states at `capture_layers` for
    (`eq_tok`, `pv_char_tok`, `pv_digit_tok`) AND exact per-layer logit lens across every 2nd layer
    + capture layers + final layer."""
    t0 = time.time()
    print(f"\n[ITEM167_R1C:{model_tag}] Loading {hf_id} (bf16, native single BOS, exact B=1)...", flush=True)
    model, _tok, rev_sha = PB._load_model_bf16(hf_id, hf_token)
    layers, emb = PB._find_decoder_layers_and_embed(model)
    norm_mod, lm_head, softcap = R1B._get_final_norm_lm_head_softcap(model)
    n_layers = len(layers)
    d_model = int(emb.weight.shape[1])
    ll_layers = _eval_layers_for_model(n_layers, capture_layers)
    cap_layer_set = set(int(x) for x in capture_layers)
    digit_tok_ids_0_9: list[int] = []
    for d_ch in "0123456789":
        d_ids = _tok.encode(d_ch, add_special_tokens=False)
        assert len(d_ids) == 1, f"Expected single token for digit {d_ch!r}, got {d_ids}"
        digit_tok_ids_0_9.append(int(d_ids[0]))
    digit_tok_ids_t = torch.tensor(digit_tok_ids_0_9, dtype=torch.long, device=dev)
    digit_tok_ids_np = np.array(digit_tok_ids_0_9, dtype=np.int64)

    # Parity check: norm_mod + lm_head + softcap vs full model.logits on first trace
    first_split = next(iter(splits_meta.values()))
    fids0 = first_split["prob_records"][0]["full_ids"]
    inp0 = torch.tensor([fids0], dtype=torch.long, device=dev)
    chk: dict[str, torch.Tensor] = {}
    hk0 = layers[n_layers - 1].register_forward_hook(
        lambda _m, _i, o: chk.__setitem__("last", (o[0] if isinstance(o, tuple) else o).detach())
    )
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg_full0 = model(input_ids=inp0, use_cache=False).logits[0, -1]
            lg_rec0 = lm_head(norm_mod(chk["last"]))[0, -1]
            if softcap is not None and softcap > 0.0:
                lg_rec0 = torch.tanh(lg_rec0 / float(softcap)) * float(softcap)
        max_diff = float(torch.max(torch.abs(lg_full0.float() - lg_rec0.float())).item())
        assert max_diff < 0.05, f"Logit-lens head parity failed on {model_tag}: max_diff={max_diff:.4f}"
        print(f"  [ITEM167_R1C:{model_tag}] n_layers={n_layers} d_model={d_model} ll_layers={len(ll_layers)} head_parity_max_diff={max_diff:.5f}", flush=True)
    finally:
        hk0.remove()
        del inp0, chk

    acts_out: dict[str, dict[str, dict[int, np.ndarray]]] = {}
    ll_out: dict[str, Any] = {}

    cap: dict[int, torch.Tensor] = {}
    hooks = [
        layers[li].register_forward_hook(
            lambda _m, _i, o, idx=li: cap.__setitem__(idx, (o[0] if isinstance(o, tuple) else o).detach())
        )
        for li in ll_layers
    ]
    try:
        for split_name, smeta in splits_meta.items():
            ts = time.time()
            n_steps = int(smeta["n_steps"])
            prob_records = smeta["prob_records"]
            sp_acts = {
                pname: {li: np.empty((n_steps, d_model), dtype=np.float16) for li in capture_layers}
                for pname in POS_NAMES
            }

            # Per-layer hit counters (overall, by sign, and by problem length)
            uniq_lens = sorted(set(int(L) for L in smeta["lengths"].tolist()))
            cnt_total = 0
            cnt_nonneg = 0
            cnt_neg = 0
            cnt_by_len = {L: 0 for L in uniq_lens}

            def _init_hit_dict() -> dict[int, int]:
                return {li: 0 for li in ll_layers}

            hits_pv_char = _init_hit_dict()
            hits_pv_char_nonneg = _init_hit_dict()
            hits_pv_char_neg = _init_hit_dict()
            hits_pv_char_by_len = {L: _init_hit_dict() for L in uniq_lens}

            hits_pv_digit = _init_hit_dict()
            hits_pv_digit_nonneg = _init_hit_dict()
            hits_pv_digit_neg = _init_hit_dict()
            hits_pv_digit_by_len = {L: _init_hit_dict() for L in uniq_lens}

            hits_eq_sign = _init_hit_dict()
            hits_eq_digit10 = _init_hit_dict()
            hits_eq_digit10_by_len = {L: _init_hit_dict() for L in uniq_lens}
            hits_full_val = _init_hit_dict()
            hits_full_val_by_len = {L: _init_hit_dict() for L in uniq_lens}

            cursor = 0
            for pi, rec in enumerate(prob_records):
                fids = rec["full_ids"]
                steps = rec["steps"]
                L_prob = int(rec["length"])
                n_st = len(steps)
                inp = torch.tensor([fids], dtype=torch.long, device=dev)
                cap.clear()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    PB._forward_hidden_only(model, inp, torch.ones_like(inp))

                eq_pos_l = [st["eq_tok"] for st in steps]
                pvc_pos_l = [st["pv_char_tok"] for st in steps]
                pvd_pos_l = [st["pv_digit_tok"] for st in steps]

                # Deduplicate all unique positions needing lm_head projection for this problem
                uniq_pos_set = set(eq_pos_l) | set(pvc_pos_l) | set(pvd_pos_l)
                for st in steps:
                    for vt in st["val_toks"]:
                        uniq_pos_set.add(vt - 1)
                uniq_pos = sorted(uniq_pos_set)
                pos_to_u = {p: idx for idx, p in enumerate(uniq_pos)}

                eq_u = np.array([pos_to_u[p] for p in eq_pos_l], dtype=np.int64)
                pvc_u = np.array([pos_to_u[p] for p in pvc_pos_l], dtype=np.int64)
                pvd_u = np.array([pos_to_u[p] for p in pvd_pos_l], dtype=np.int64)
                eq_tgt = np.array([st["eq_next_id"] for st in steps], dtype=np.int64)
                pvc_tgt = np.array([st["pv_char_next_id"] for st in steps], dtype=np.int64)
                pvd_tgt = np.array([st["pv_digit_next_id"] for st in steps], dtype=np.int64)
                is_nonneg = np.array([st["running_val"] >= 0 for st in steps], dtype=bool)
                is_neg = ~is_nonneg
                full_pairs = [([pos_to_u[vt - 1] for vt in st["val_toks"]], st["val_next_ids"]) for st in steps]

                cnt_total += n_st
                cnt_nonneg += int(is_nonneg.sum())
                cnt_neg += int(is_neg.sum())
                cnt_by_len[L_prob] += n_st

                uniq_pos_t = torch.tensor(uniq_pos, dtype=torch.long, device=dev)
                eq_pos_t = torch.tensor(eq_pos_l, dtype=torch.long, device=dev)
                pvc_pos_t = torch.tensor(pvc_pos_l, dtype=torch.long, device=dev)
                pvd_pos_t = torch.tensor(pvd_pos_l, dtype=torch.long, device=dev)

                for li in ll_layers:
                    h_full = cap[li][0]  # [T, d]
                    if li in cap_layer_set:
                        sp_acts["eq_tok"][li][cursor : cursor + n_st] = h_full[eq_pos_t].to(torch.float16).cpu().numpy()
                        sp_acts["pv_char_tok"][li][cursor : cursor + n_st] = h_full[pvc_pos_t].to(torch.float16).cpu().numpy()
                        sp_acts["pv_digit_tok"][li][cursor : cursor + n_st] = h_full[pvd_pos_t].to(torch.float16).cpu().numpy()
                    # Top-1 token prediction via norm_mod + lm_head (softcap is strictly monotonic -> identical argmax!)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        lg_u = lm_head(norm_mod(h_full[uniq_pos_t]))
                        top1_u = torch.argmax(lg_u, dim=-1).cpu().numpy()
                        eq_dig10_top1 = digit_tok_ids_np[torch.argmax(lg_u[eq_u][:, digit_tok_ids_t], dim=-1).cpu().numpy()]

                    c_eq = top1_u[eq_u] == eq_tgt
                    c_eq_dig10 = eq_dig10_top1 == pvd_tgt
                    c_pvc = top1_u[pvc_u] == pvc_tgt
                    c_pvd = top1_u[pvd_u] == pvd_tgt

                    hits_eq_sign[li] += int(c_eq.sum())
                    hits_eq_digit10[li] += int(c_eq_dig10.sum())
                    hits_eq_digit10_by_len[L_prob][li] += int(c_eq_dig10.sum())
                    hits_pv_char[li] += int(c_pvc.sum())
                    hits_pv_char_nonneg[li] += int(c_pvc[is_nonneg].sum())
                    hits_pv_char_neg[li] += int(c_pvc[is_neg].sum())
                    hits_pv_char_by_len[L_prob][li] += int(c_pvc.sum())

                    hits_pv_digit[li] += int(c_pvd.sum())
                    hits_pv_digit_nonneg[li] += int(c_pvd[is_nonneg].sum())
                    hits_pv_digit_neg[li] += int(c_pvd[is_neg].sum())
                    hits_pv_digit_by_len[L_prob][li] += int(c_pvd.sum())

                    fv_hit = sum(1 for u_idxs, t_ids in full_pairs if all(int(top1_u[u]) == tid for u, tid in zip(u_idxs, t_ids)))
                    hits_full_val[li] += fv_hit
                    hits_full_val_by_len[L_prob][li] += fv_hit

                cursor += n_st
                cap.clear()
                del inp, uniq_pos_t, eq_pos_t, pvc_pos_t, pvd_pos_t
                if (pi + 1) % 250 == 0 or (pi + 1) == len(prob_records):
                    print(f"  [ITEM167_R1C:{model_tag}:{split_name}] {pi+1}/{len(prob_records)} probs ({time.time()-ts:.1f}s)", flush=True)

            assert cursor == n_steps
            acts_out[split_name] = sp_acts

            per_layer_rows = []
            for li in ll_layers:
                per_layer_rows.append(
                    {
                        "layer": int(li),
                        "depth_pct": round(100.0 * float(li + 1) / float(n_layers), 2),
                        "pv_char_first_token_top1": round(hits_pv_char[li] / float(max(1, cnt_total)), 5),
                        "pv_char_nonneg_top1": round(hits_pv_char_nonneg[li] / float(max(1, cnt_nonneg)), 5),
                        "pv_char_neg_top1": round(hits_pv_char_neg[li] / float(max(1, cnt_neg)), 5),
                        "pv_digit_first_numeral_top1": round(hits_pv_digit[li] / float(max(1, cnt_total)), 5),
                        "pv_digit_nonneg_top1": round(hits_pv_digit_nonneg[li] / float(max(1, cnt_nonneg)), 5),
                        "pv_digit_neg_top1": round(hits_pv_digit_neg[li] / float(max(1, cnt_neg)), 5),
                        "eq_tok_sign_token_top1": round(hits_eq_sign[li] / float(max(1, cnt_total)), 5),
                        "eq_tok_restricted_digit_0_9_top1": round(hits_eq_digit10[li] / float(max(1, cnt_total)), 5),
                        "full_value_span_top1": round(hits_full_val[li] / float(max(1, cnt_total)), 5),
                        "by_length": {
                            f"L{L}": {
                                "eq_tok_restricted_digit_0_9_top1": round(hits_eq_digit10_by_len[L][li] / float(max(1, cnt_by_len[L])), 5),
                                "pv_char_first_token_top1": round(hits_pv_char_by_len[L][li] / float(max(1, cnt_by_len[L])), 5),
                                "pv_digit_first_numeral_top1": round(hits_pv_digit_by_len[L][li] / float(max(1, cnt_by_len[L])), 5),
                                "full_value_span_top1": round(hits_full_val_by_len[L][li] / float(max(1, cnt_by_len[L])), 5),
                            }
                            for L in uniq_lens
                        },
                    }
                )

            ll_out[split_name] = {
                "n_layers_total": int(n_layers),
                "eval_layers": [int(x) for x in ll_layers],
                "n_steps": int(cnt_total),
                "n_nonneg_steps": int(cnt_nonneg),
                "n_neg_steps": int(cnt_neg),
                "n_steps_by_length": {f"L{L}": int(cnt_by_len[L]) for L in uniq_lens},
                "per_layer": per_layer_rows,
            }
            best_row = max(per_layer_rows, key=lambda r: r["pv_digit_first_numeral_top1"])
            print(
                f"  [ITEM167_R1C:{model_tag}:{split_name} LL_PEAK] L{best_row['layer']} ({best_row['depth_pct']}%) | "
                f"pv_char_first={best_row['pv_char_first_token_top1']:.4f} | pv_digit_num={best_row['pv_digit_first_numeral_top1']:.4f} | "
                f"eq_sign={best_row['eq_tok_sign_token_top1']:.4f} | full_val={best_row['full_value_span_top1']:.4f}",
                flush=True,
            )
    finally:
        for hk in hooks:
            hk.remove()
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"[ITEM167_R1C:{model_tag}] Extraction + logit lens finished in {time.time()-t0:.1f}s", flush=True)
    return rev_sha, acts_out, ll_out


def _compute_band_only_cka(e4b_acts: dict[int, np.ndarray], t31b_acts: dict[int, np.ndarray], seed: int) -> dict[str, Any]:
    """Compute E4B L14..L19 vs 31B L29..L33 band CKA (6x5 matrix + concat + permuted null)."""
    band_mat = {}
    band_vals = []
    for sl in R1.STUDENT_BAND_157:
        band_mat[f"e4b_L{sl}"] = {}
        for tl in R0.TEACHER_BAND_157:
            c = R1.linear_cka_float64(e4b_acts[sl], t31b_acts[tl])
            band_mat[f"e4b_L{sl}"][f"t31b_L{tl}"] = round(c, 5)
            band_vals.append(c)
    e4b_cat = np.concatenate([e4b_acts[sl].astype(np.float32) for sl in R1.STUDENT_BAND_157], axis=1)
    t31b_cat = np.concatenate([t31b_acts[tl].astype(np.float32) for tl in R0.TEACHER_BAND_157], axis=1)
    band_concat_cka = R1.linear_cka_float64(e4b_cat, t31b_cat)
    perm = np.random.default_rng(seed).permutation(len(e4b_cat))
    band_concat_null = R1.linear_cka_float64(e4b_cat, t31b_cat[perm])
    del e4b_cat, t31b_cat
    return {
        "n_steps": int(len(e4b_acts[R1.STUDENT_BAND_157[0]])),
        "band_e4b_L14_19_vs_t31b_L29_33": {
            "matrix": band_mat,
            "mean_pair_cka": round(float(np.mean(band_vals)), 5),
            "max_pair_cka": round(float(np.max(band_vals)), 5),
            "concat_band_cka": round(band_concat_cka, 5),
            "concat_band_permuted_null_cka": round(band_concat_null, 5),
        },
    }


def _fit_pca_top_k_train_only(
    X_tr: np.ndarray, X_ev: np.ndarray, n_pcs: int = PCA_BAND_TOTAL_PCS
) -> dict[str, Any]:
    """Fit exact float64 centered PCA strictly on training rows (`X_tr`), returning raw & train-whitened
    top-`n_pcs` projections for (`X_tr`, `X_ev`) and exact variance shares per band."""
    Xtr = np.asarray(X_tr, dtype=np.float64)
    Xev = np.asarray(X_ev, dtype=np.float64)
    n_tr, d = Xtr.shape
    assert n_tr > n_pcs and d >= n_pcs, f"Need n_tr>{n_pcs} and d>={n_pcs}, got ({n_tr}, {d})"
    mu = Xtr.mean(axis=0, keepdims=True)
    Xc_tr = Xtr - mu
    Xc_ev = Xev - mu
    if n_tr <= d:
        K = Xc_tr @ Xc_tr.T
        evals, U = np.linalg.eigh(K)
        order = np.argsort(evals)[::-1]
        evals = np.maximum(evals[order], 0.0)
        U = U[:, order]
        tot_ss = float(np.sum(evals))
        ev_k = evals[:n_pcs]
        V_k = (Xc_tr.T @ U[:, :n_pcs]) / np.sqrt(np.maximum(ev_k, 1e-18))[None, :]
    else:
        C = Xc_tr.T @ Xc_tr
        evals, V = np.linalg.eigh(C)
        order = np.argsort(evals)[::-1]
        evals = np.maximum(evals[order], 0.0)
        tot_ss = float(np.sum(evals))
        ev_k = evals[:n_pcs]
        V_k = V[:, order[:n_pcs]]

    var_k = ev_k / float(max(1, n_tr - 1))
    std_k = np.sqrt(np.maximum(var_k, 1e-12))
    Z_tr_raw = Xc_tr @ V_k
    Z_ev_raw = Xc_ev @ V_k
    Z_tr_white = Z_tr_raw / std_k[None, :]
    Z_ev_white = Z_ev_raw / std_k[None, :]

    top_ss = float(np.sum(ev_k))
    band_var_total = []
    band_var_top384 = []
    for b in range(PCA_BAND_N_BANDS):
        s0, s1 = b * PCA_BAND_WIDTH, (b + 1) * PCA_BAND_WIDTH
        bss = float(np.sum(ev_k[s0:s1]))
        band_var_total.append(bss / max(1e-18, tot_ss))
        band_var_top384.append(bss / max(1e-18, top_ss))
    return {
        "Z_tr_raw": Z_tr_raw,
        "Z_ev_raw": Z_ev_raw,
        "Z_tr_white": Z_tr_white,
        "Z_ev_white": Z_ev_white,
        "band_var_share_of_total": band_var_total,
        "band_var_share_of_top384": band_var_top384,
        "top384_var_share_of_total": top_ss / max(1e-18, tot_ss),
        "tail_residual_var_share": max(0.0, 1.0 - top_ss / max(1e-18, tot_ss)),
        "max_pc_std_top384": float(std_k[0]),
        "min_pc_std_top384": float(std_k[-1]),
    }


def _fit_general_text_pca_basis(X_gt: np.ndarray, n_pcs: int = PCA_BAND_TOTAL_PCS) -> dict[str, Any]:
    """Fit exact float64 top-`n_pcs` PCA basis strictly on public-domain general-text states `X_gt`."""
    X64 = np.asarray(X_gt, dtype=np.float64)
    n_gt, d = X64.shape
    assert n_gt > n_pcs and d >= n_pcs, f"Need n_gt>{n_pcs} and d>={n_pcs}, got ({n_gt}, {d})"
    assert np.all(np.isfinite(X64)), "Non-finite values in general-text states!"
    Xc = X64 - X64.mean(axis=0, keepdims=True)
    if n_gt <= d:
        K = Xc @ Xc.T
        evals, U = np.linalg.eigh(K)
        order = np.argsort(evals)[::-1]
        evals = np.maximum(evals[order], 0.0)
        U = U[:, order]
        tot_ss = float(np.sum(evals))
        ev_k = evals[:n_pcs]
        V_k = (Xc.T @ U[:, :n_pcs]) / np.sqrt(np.maximum(ev_k, 1e-18))[None, :]
    else:
        C = Xc.T @ Xc
        evals, V = np.linalg.eigh(C)
        order = np.argsort(evals)[::-1]
        evals = np.maximum(evals[order], 0.0)
        tot_ss = float(np.sum(evals))
        ev_k = evals[:n_pcs]
        V_k = V[:, order[:n_pcs]]
    top_ss = float(np.sum(ev_k))
    gt_band_tot, gt_band_top = [], []
    for b in range(PCA_BAND_N_BANDS):
        s0, s1 = b * PCA_BAND_WIDTH, (b + 1) * PCA_BAND_WIDTH
        bss = float(np.sum(ev_k[s0:s1]))
        gt_band_tot.append(bss / max(1e-18, tot_ss))
        gt_band_top.append(bss / max(1e-18, top_ss))
    gt_std_k = np.sqrt(np.maximum(ev_k / float(max(1, n_gt - 1)), 1e-12))
    return {
        "V_k": V_k,
        "n_gt_states": int(n_gt),
        "d_model": int(d),
        "gt_band_var_share_of_total": gt_band_tot,
        "gt_band_var_share_of_top384": gt_band_top,
        "gt_top384_var_share_of_total": top_ss / max(1e-18, tot_ss),
        "gt_tail_residual_var_share": max(0.0, 1.0 - top_ss / max(1e-18, tot_ss)),
        "gt_max_pc_std_top384": float(gt_std_k[0]),
        "gt_min_pc_std_top384": float(gt_std_k[-1]),
    }


def _project_onto_external_pca_train_only(
    X_tr: np.ndarray, X_ev: np.ndarray, ext_basis: dict[str, Any]
) -> dict[str, Any]:
    """Project T1c `(X_tr, X_ev)` onto a fixed public-domain general-text PCA basis `V_k`, fitting
    T1c centering & whitening std strictly on T1c training rows only (zero eval leakage)."""
    Xtr = np.asarray(X_tr, dtype=np.float64)
    Xev = np.asarray(X_ev, dtype=np.float64)
    V_k = ext_basis["V_k"]
    assert Xtr.shape[1] == V_k.shape[0], f"Dim mismatch: X_tr={Xtr.shape[1]} vs V_k={V_k.shape[0]}"
    mu = Xtr.mean(axis=0, keepdims=True)
    Xc_tr = Xtr - mu
    Xc_ev = Xev - mu
    Z_tr_raw = Xc_tr @ V_k
    Z_ev_raw = Xc_ev @ V_k
    t1c_tot_ss = max(1e-18, float(np.sum(Xc_tr * Xc_tr)))
    pc_ss = np.sum(Z_tr_raw * Z_tr_raw, axis=0)
    top_ss = max(1e-18, float(np.sum(pc_ss)))
    std_k = np.sqrt(np.maximum(pc_ss / float(max(1, Xtr.shape[0] - 1)), 1e-12))
    Z_tr_white = Z_tr_raw / std_k[None, :]
    Z_ev_white = Z_ev_raw / std_k[None, :]
    t1c_band_tot, t1c_band_top = [], []
    for b in range(PCA_BAND_N_BANDS):
        s0, s1 = b * PCA_BAND_WIDTH, (b + 1) * PCA_BAND_WIDTH
        bss = float(np.sum(pc_ss[s0:s1]))
        t1c_band_tot.append(bss / t1c_tot_ss)
        t1c_band_top.append(bss / top_ss)
    return {
        "Z_tr_raw": Z_tr_raw,
        "Z_ev_raw": Z_ev_raw,
        "Z_tr_white": Z_tr_white,
        "Z_ev_white": Z_ev_white,
        "band_var_share_of_total": ext_basis["gt_band_var_share_of_total"],
        "band_var_share_of_top384": ext_basis["gt_band_var_share_of_top384"],
        "t1c_band_var_share_of_total": t1c_band_tot,
        "t1c_band_var_share_of_top384": t1c_band_top,
        "top384_var_share_of_total": ext_basis["gt_top384_var_share_of_total"],
        "tail_residual_var_share": ext_basis["gt_tail_residual_var_share"],
        "t1c_top384_var_share_of_total": top_ss / t1c_tot_ss,
        "max_pc_std_top384": float(std_k.max()),
        "min_pc_std_top384": float(std_k.min()),
    }


def _load_pd_gutenberg_general_text_bases(npz_path: Path, depths: tuple[int, ...]) -> tuple[str, dict[int, dict[str, Any]]]:
    """Load strictly PUBLIC-DOMAIN Project Gutenberg clause-end states (`gut` [0:1199] + `myth` [2398:3598],
    excluding `proc` and OASST2 `chat`) from a cached `sec41_states_*_base.npz` and fit 12x32 PCA per depth."""
    sha = _sha256_file(npz_path)
    bases: dict[int, dict[str, Any]] = {}
    with np.load(npz_path, allow_pickle=False) as z:
        tr_ok = z["tr_ok"].astype(bool)
        tr_cnt = z["tr_cnt"].astype(np.int64)
        assert len(tr_ok) == 3598 and len(tr_cnt) == 3598, f"Unexpected Sec. 4.1 passage count: {len(tr_ok)}"
        offs = np.concatenate([[0], np.cumsum(tr_cnt)])
        # Strictly public-domain Gutenberg passages only: [0:1199] (gut) + [2398:3598] (myth)
        pd_pass = np.zeros(3598, dtype=bool)
        pd_pass[:1199] = True
        pd_pass[2398:] = True
        pd_pass &= tr_ok
        n_pd_pass = int(pd_pass.sum())
        assert n_pd_pass >= 2300, f"Too few PD Gutenberg passages: {n_pd_pass}"
        pt_mask = np.zeros(int(offs[-1]), dtype=bool)
        for pi in np.flatnonzero(pd_pass):
            pt_mask[int(offs[pi]) : int(offs[pi + 1])] = True
        for dp in depths:
            pts = z[f"tr_pts_{dp}"]
            assert pts.shape[0] == int(offs[-1]), f"Points length mismatch at d{dp}"
            basis = _fit_general_text_pca_basis(pts[pt_mask], n_pcs=PCA_BAND_TOTAL_PCS)
            basis["n_pd_passages"] = n_pd_pass
            basis["corpus_filter"] = "STRICTLY_PUBLIC_DOMAIN_PROJECT_GUTENBERG_ONLY_gut_0_1198_plus_myth_2398_3597"
            bases[int(dp)] = basis
            print(
                f"  [GT_PCA:{npz_path.name}:d{dp}] pd_passages={n_pd_pass} pd_states={basis['n_gt_states']} "
                f"d={basis['d_model']} top384_var={basis['gt_top384_var_share_of_total']:.4f}",
                flush=True,
            )
    return sha, bases


def _ridge_multi_fit_predict_from_gram(
    Xc_tr: np.ndarray,
    Yc_tr: np.ndarray,
    mu_y: np.ndarray,
    Xc_ev: np.ndarray,
    G: np.ndarray,
    XtY: np.ndarray,
    sq_norm_mean: float,
    alpha_mult: float,
) -> np.ndarray:
    """Exact multi-target primal Ridge matching `R1._ridge_scalar_fit_predict` for `n_tr > d`."""
    d = G.shape[0]
    lam = max(1e-12, float(alpha_mult) * max(1e-12, sq_norm_mean))
    G_reg = G.copy()
    G_reg[np.arange(d), np.arange(d)] += lam
    W = np.linalg.solve(G_reg, XtY)
    return (Xc_ev @ W) + mu_y[None, :]


def _tune_and_predict_ridge_band_multi(
    Z_tr: np.ndarray,
    Y_tr_cols: list[np.ndarray],
    pids_tr: np.ndarray,
    Z_ev: np.ndarray,
    seed: int,
    inner_folds: np.ndarray | None = None,
) -> tuple[list[np.ndarray], list[float]]:
    """Tune Ridge alpha_mult independently per target via inner 4-fold problem-grouped CV on `Z_tr`,
    sharing precomputed `(Xc.T @ Xc, Xc.T @ Yc)` across targets & alphas for exact equivalence to
    `R1._ridge_scalar_fit_predict` at ~50x higher speed."""
    Ztr = np.asarray(Z_tr, dtype=np.float64)
    Zev = np.asarray(Z_ev, dtype=np.float64)
    Ytr = np.column_stack([np.asarray(y, dtype=np.float64) for y in Y_tr_cols])
    n_tr, d = Ztr.shape
    n_t = Ytr.shape[1]
    assert n_tr > d, f"Expected n_tr > d for band primal ridge, got ({n_tr}, {d})"

    if inner_folds is None:
        inner_folds = R1._make_problem_folds(pids_tr, n_folds=4, seed=seed)
    fold_cache = []
    for inf in range(4):
        itr = inner_folds != inf
        iva = inner_folds == inf
        X_i = Ztr[itr]
        Y_i = Ytr[itr]
        mu_x = X_i.mean(axis=0, keepdims=True)
        mu_y = Y_i.mean(axis=0)
        Xc_i = X_i - mu_x
        Yc_i = Y_i - mu_y[None, :]
        Xc_v = Ztr[iva] - mu_x
        sq_m = float(np.sum(Xc_i * Xc_i) / max(1, Xc_i.shape[0]))
        G_i = Xc_i.T @ Xc_i
        XtY_i = Xc_i.T @ Yc_i
        fold_cache.append((iva, Xc_i, Yc_i, mu_y, Xc_v, G_i, XtY_i, sq_m))

    best_a = [float(PCA_BAND_RIDGE_ALPHA_MULT_GRID[0])] * n_t
    best_mse = [float("inf")] * n_t
    for a_m in PCA_BAND_RIDGE_ALPHA_MULT_GRID:
        in_oof = np.empty_like(Ytr)
        for iva, Xc_i, Yc_i, mu_y, Xc_v, G_i, XtY_i, sq_m in fold_cache:
            in_oof[iva] = _ridge_multi_fit_predict_from_gram(Xc_i, Yc_i, mu_y, Xc_v, G_i, XtY_i, sq_m, a_m)
        mses = np.mean((Ytr - in_oof) ** 2, axis=0)
        for t in range(n_t):
            if float(mses[t]) < best_mse[t]:
                best_mse[t] = float(mses[t])
                best_a[t] = float(a_m)

    # Full-train fit using each target's own CV-selected alpha_mult
    mu_x_f = Ztr.mean(axis=0, keepdims=True)
    mu_y_f = Ytr.mean(axis=0)
    Xc_f = Ztr - mu_x_f
    Yc_f = Ytr - mu_y_f[None, :]
    Xc_e = Zev - mu_x_f
    sq_m_f = float(np.sum(Xc_f * Xc_f) / max(1, n_tr))
    G_f = Xc_f.T @ Xc_f
    XtY_f = Xc_f.T @ Yc_f

    preds_out = [np.empty(Zev.shape[0], dtype=np.float64) for _ in range(n_t)]
    for a_val in sorted(set(best_a)):
        t_idxs = [t for t, a in enumerate(best_a) if a == a_val]
        sub_pred = _ridge_multi_fit_predict_from_gram(
            Xc_f, Yc_f[:, t_idxs], mu_y_f[t_idxs], Xc_e, G_f, XtY_f[:, t_idxs], sq_m_f, a_val
        )
        for col_i, t in enumerate(t_idxs):
            preds_out[t] = sub_pred[:, col_i]
    return preds_out, best_a


def _standardize_train_only(X_tr: np.ndarray, X_ev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Center and unit-std scale continuous features strictly using training rows only."""
    Xtr = np.asarray(X_tr, dtype=np.float64)
    Xev = np.asarray(X_ev, dtype=np.float64)
    mu = Xtr.mean(axis=0, keepdims=True)
    sd = np.maximum(Xtr.std(axis=0, keepdims=True), 1e-12)
    return (Xtr - mu) / sd, (Xev - mu) / sd


def _center_gram_tr_ev(G_tr_tr: np.ndarray, G_ev_tr: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact Gram centering matching `(X_tr - mu)(X_tr - mu)^T` and `(X_ev - mu)(X_tr - mu)^T`."""
    row_tr = G_tr_tr.mean(axis=1, keepdims=True)
    col_tr = G_tr_tr.mean(axis=0, keepdims=True)
    tot_tr = float(G_tr_tr.mean())
    K_tr = G_tr_tr - row_tr - col_tr + tot_tr
    row_ev = G_ev_tr.mean(axis=1, keepdims=True)
    K_ev = G_ev_tr - row_ev - col_tr + tot_tr
    sq_m = max(1e-12, float(np.trace(K_tr) / max(1, K_tr.shape[0])))
    return K_tr, K_ev, sq_m


def _joint_ridge_primal_fit_predict_exact(
    S_tr: np.ndarray, O_tr: np.ndarray, y_tr: np.ndarray, S_ev: np.ndarray, O_ev: np.ndarray, a_S: float, a_O: float
) -> np.ndarray:
    """Exact two-penalty block-scaled primal Ridge minimizing
    `||y - b - S w_S - O w_O||^2 + lam_S ||w_S||^2 + lam_O ||w_O||^2`."""
    Str = np.asarray(S_tr, dtype=np.float64)
    Otr = np.asarray(O_tr, dtype=np.float64)
    Sev = np.asarray(S_ev, dtype=np.float64)
    Oev = np.asarray(O_ev, dtype=np.float64)
    ytr = np.asarray(y_tr, dtype=np.float64)
    if not np.isfinite(a_S):
        return R1._ridge_scalar_fit_predict(Otr, ytr, Oev, a_O)
    n_tr, d_S = Str.shape
    d_O = Otr.shape[1]
    mu_S, mu_O, mu_y = Str.mean(axis=0, keepdims=True), Otr.mean(axis=0, keepdims=True), float(ytr.mean())
    Sc_tr, Sc_ev = Str - mu_S, Sev - mu_S
    Oc_tr, Oc_ev = Otr - mu_O, Oev - mu_O
    yc_tr = ytr - mu_y
    sq_S = max(1e-12, float(np.sum(Sc_tr * Sc_tr) / max(1, n_tr)))
    sq_O = max(1e-12, float(np.sum(Oc_tr * Oc_tr) / max(1, n_tr)))
    lam_S = max(1e-12, float(a_S) * sq_S)
    lam_O = max(1e-12, float(a_O) * sq_O)
    B_tr = np.hstack([Sc_tr, Oc_tr])
    B_ev = np.hstack([Sc_ev, Oc_ev])
    G = B_tr.T @ B_tr
    G[np.arange(d_S), np.arange(d_S)] += lam_S
    G[np.arange(d_S, d_S + d_O), np.arange(d_S, d_S + d_O)] += lam_O
    w = np.linalg.solve(G, B_tr.T @ yc_tr)
    return (B_ev @ w) + mu_y


def _joint_ridge_dual_fit_predict_from_centered_grams(
    K_S_tr: np.ndarray,
    K_S_ev: np.ndarray,
    sq_S: float,
    K_O_tr: np.ndarray,
    K_O_ev: np.ndarray,
    sq_O: float,
    y_tr: np.ndarray,
    a_S: float,
    a_O: float,
) -> np.ndarray:
    """Exact two-penalty block-scaled dual Ridge (identical solution to primal for ALL `(n, d_S, d_O)`)."""
    ytr = np.asarray(y_tr, dtype=np.float64)
    mu_y = float(ytr.mean())
    yc_tr = ytr - mu_y
    n_tr = len(ytr)
    lam_O = max(1e-12, float(a_O) * max(1e-12, sq_O))
    if not np.isfinite(a_S):
        M = K_O_tr / lam_O
        M[np.arange(n_tr), np.arange(n_tr)] += 1.0
        dual_w = np.linalg.solve(M, yc_tr)
        return (K_O_ev @ dual_w) / lam_O + mu_y
    lam_S = max(1e-12, float(a_S) * max(1e-12, sq_S))
    M = (K_S_tr / lam_S) + (K_O_tr / lam_O)
    M[np.arange(n_tr), np.arange(n_tr)] += 1.0
    dual_w = np.linalg.solve(M, yc_tr)
    return (K_S_ev @ dual_w) / lam_S + (K_O_ev @ dual_w) / lam_O + mu_y


def _tune_and_predict_joint_ridge_primal(
    S_tr: np.ndarray,
    O_tr: np.ndarray,
    y_tr: np.ndarray,
    inner_folds: np.ndarray,
    S_ev: np.ndarray,
    O_ev: np.ndarray,
    a_O: float,
) -> tuple[np.ndarray, float]:
    """Tune `a_S` in block-scaled joint Ridge `[S + O]` using precomputed `(B.T @ B)` per inner fold
    with `a_O` fixed to the fold's operand-only baseline penalty."""
    Str = np.asarray(S_tr, dtype=np.float64)
    Otr = np.asarray(O_tr, dtype=np.float64)
    Sev = np.asarray(S_ev, dtype=np.float64)
    Oev = np.asarray(O_ev, dtype=np.float64)
    ytr = np.asarray(y_tr, dtype=np.float64)
    n_tr, d_S = Str.shape
    d_O = Otr.shape[1]
    n_in = int(inner_folds.max()) + 1

    fcache = []
    for inf in range(n_in):
        itr = inner_folds != inf
        iva = inner_folds == inf
        Si, Oi, yi = Str[itr], Otr[itr], ytr[itr]
        mu_S, mu_O, mu_y = Si.mean(axis=0, keepdims=True), Oi.mean(axis=0, keepdims=True), float(yi.mean())
        Sc_i, Sc_v = Si - mu_S, Str[iva] - mu_S
        Oc_i, Oc_v = Oi - mu_O, Otr[iva] - mu_O
        yc_i = yi - mu_y
        sq_S = max(1e-12, float(np.sum(Sc_i * Sc_i) / max(1, Sc_i.shape[0])))
        sq_O = max(1e-12, float(np.sum(Oc_i * Oc_i) / max(1, Oc_i.shape[0])))
        Bi = np.hstack([Sc_i, Oc_i])
        Bv = np.hstack([Sc_v, Oc_v])
        Gi = Bi.T @ Bi
        Bty_i = Bi.T @ yc_i
        # Exact operand-only (`a_S = inf`) fold prediction
        Go_reg = Gi[d_S:, d_S:].copy()
        Go_reg[np.arange(d_O), np.arange(d_O)] += max(1e-12, float(a_O) * sq_O)
        wo = np.linalg.solve(Go_reg, Bty_i[d_S:])
        pred_o_v = (Oc_v @ wo) + mu_y
        fcache.append((iva, mu_y, Bv, Gi, Bty_i, sq_S, sq_O, pred_o_v))

    idx_S = np.arange(d_S)
    idx_O = np.arange(d_S, d_S + d_O)
    # Start from exact operand-only (`a_S = inf`) so finite `a_S` must strictly improve inner-CV MSE
    in_oof_inf = np.empty(n_tr, dtype=np.float64)
    for iva, _mu_y, _Bv, _Gi, _Bty_i, _sq_S, _sq_O, pred_o_v in fcache:
        in_oof_inf[iva] = pred_o_v
    best_a = float("inf")
    best_mse = float(np.mean((ytr - in_oof_inf) ** 2))
    for a_S in JOINT_STATE_ALPHA_MULT_GRID:
        if not np.isfinite(a_S):
            continue
        in_oof = np.empty(n_tr, dtype=np.float64)
        for iva, mu_y, Bv, Gi, Bty_i, sq_S, sq_O, _pred_o_v in fcache:
            Greg = Gi.copy()
            Greg[idx_S, idx_S] += max(1e-12, float(a_S) * sq_S)
            Greg[idx_O, idx_O] += max(1e-12, float(a_O) * sq_O)
            w = np.linalg.solve(Greg, Bty_i)
            in_oof[iva] = (Bv @ w) + mu_y
        mse = float(np.mean((ytr - in_oof) ** 2))
        if mse < best_mse * (1.0 - 1e-9):
            best_mse, best_a = mse, float(a_S)

    pred = _joint_ridge_primal_fit_predict_exact(Str, Otr, ytr, Sev, Oev, best_a, a_O)
    return pred, best_a


def _make_shared_boot_ctx(pids: np.ndarray, n_boot: int, seed: int) -> dict[str, Any]:
    """Precompute ONE problem-grouped bootstrap matrix shared across all baselines, main probes, and bands."""
    uniq_p, inv = np.unique(pids, return_inverse=True)
    n_p = len(uniq_p)
    boot_idx = np.random.default_rng(seed).integers(0, n_p, size=(n_boot, n_p))
    p_cnt = np.bincount(inv, minlength=n_p).astype(np.float64)
    b_cnt = p_cnt[boot_idx].sum(axis=1)
    return {
        "n_steps": int(len(pids)),
        "n_problems": int(n_p),
        "inv": inv,
        "boot_idx": boot_idx,
        "b_cnt": np.maximum(1.0, b_cnt),
    }


def _make_target_sst_ctx(y_true: np.ndarray, boot_ctx: dict[str, Any]) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=np.float64)
    yt_int = np.rint(yt).astype(np.int64)
    inv, n_p, boot_idx, b_cnt = boot_ctx["inv"], boot_ctx["n_problems"], boot_ctx["boot_idx"], boot_ctx["b_cnt"]
    p_ysum = np.bincount(inv, weights=yt, minlength=n_p)
    p_y2sum = np.bincount(inv, weights=yt ** 2, minlength=n_p)
    b_ysum = p_ysum[boot_idx].sum(axis=1)
    b_y2sum = p_y2sum[boot_idx].sum(axis=1)
    b_sst = np.maximum(1e-18, b_y2sum - (b_ysum ** 2) / b_cnt)
    sst_all = max(1e-18, float(np.sum((yt - yt.mean()) ** 2)))
    return {"yt": yt, "yt_int": yt_int, "b_sst": b_sst, "sst_all": sst_all}


def _eval_scalar_draws(
    yp: np.ndarray,
    boot_ctx: dict[str, Any],
    sst_ctx: dict[str, Any],
    train_mode_val: int | None = None,
    train_mean_round_val: int | None = None,
) -> dict[str, Any]:
    yt, yt_int = sst_ctx["yt"], sst_ctx["yt_int"]
    inv, n_p, boot_idx, b_cnt = boot_ctx["inv"], boot_ctx["n_problems"], boot_ctx["boot_idx"], boot_ctx["b_cnt"]
    err = yt - yp
    sse = float(np.sum(err ** 2))
    r2 = 1.0 - sse / sst_ctx["sst_all"]
    mae = float(np.mean(np.abs(err)))
    pr = float(np.corrcoef(yt, yp)[0, 1]) if (np.std(yt) > 1e-12 and np.std(yp) > 1e-12) else 0.0
    exact_hit = (np.rint(yp).astype(np.int64) == yt_int).astype(np.float64)
    sign_hit = ((yp >= 0.0) == (yt >= 0.0)).astype(np.float64)
    exact_acc = float(np.mean(exact_hit))
    sign_acc = float(np.mean(sign_hit))

    p_sse = np.bincount(inv, weights=err ** 2, minlength=n_p)
    p_ex = np.bincount(inv, weights=exact_hit, minlength=n_p)
    p_sg = np.bincount(inv, weights=sign_hit, minlength=n_p)
    b_r2 = 1.0 - p_sse[boot_idx].sum(axis=1) / sst_ctx["b_sst"]
    b_ex = p_ex[boot_idx].sum(axis=1) / b_cnt
    b_sg = p_sg[boot_idx].sum(axis=1) / b_cnt
    r2_lo, r2_hi = np.quantile(b_r2, [0.025, 0.975])
    ex_lo, ex_hi = np.quantile(b_ex, [0.025, 0.975])
    sg_lo, sg_hi = np.quantile(b_sg, [0.025, 0.975])
    summary: dict[str, Any] = {
        "r2": round(float(r2), 5),
        "r2_ci95": [round(float(r2_lo), 5), round(float(r2_hi), 5)],
        "chance_r2": 0.0,
        "exact_round_acc": round(float(exact_acc), 5),
        "exact_round_acc_ci95": [round(float(ex_lo), 5), round(float(ex_hi), 5)],
        "sign_acc": round(float(sign_acc), 5),
        "sign_acc_ci95": [round(float(sg_lo), 5), round(float(sg_hi), 5)],
        "chance_sign_acc": round(max(float(np.mean(yt >= 0.0)), float(np.mean(yt < 0.0))), 5),
        "mae": round(float(mae), 5),
        "pearson_r": round(float(pr), 5),
    }
    if train_mode_val is not None:
        summary["chance_train_mode_acc"] = round(float(np.mean(yt_int == int(train_mode_val))), 5)
    if train_mean_round_val is not None:
        summary["chance_train_mean_round_acc"] = round(float(np.mean(yt_int == int(train_mean_round_val))), 5)
    return {"summary": summary, "r2_raw": float(r2), "ex_raw": float(exact_acc), "b_r2": b_r2, "b_ex": b_ex}


def _score_paired_contrast_from_draws(
    m_eval: dict[str, Any], b_eval: dict[str, Any]
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Paired contrast `model - baseline` over identical problem-grouped bootstrap draws."""
    d_r2 = m_eval["r2_raw"] - b_eval["r2_raw"]
    b_d_r2 = m_eval["b_r2"] - b_eval["b_r2"]
    d_r2_lo, d_r2_hi = np.quantile(b_d_r2, [0.025, 0.975])
    d_ex = m_eval["ex_raw"] - b_eval["ex_raw"]
    b_d_ex = m_eval["b_ex"] - b_eval["b_ex"]
    d_ex_lo, d_ex_hi = np.quantile(b_d_ex, [0.025, 0.975])
    out = {
        "model_r2": m_eval["summary"]["r2"],
        "model_r2_ci95": m_eval["summary"]["r2_ci95"],
        "baseline_r2": b_eval["summary"]["r2"],
        "baseline_r2_ci95": b_eval["summary"]["r2_ci95"],
        "delta_r2": round(float(d_r2), 5),
        "delta_r2_ci95": [round(float(d_r2_lo), 5), round(float(d_r2_hi), 5)],
        "beats_baseline_r2_ci95": bool(d_r2_lo > CI_POSITIVE_EPS),
        "model_exact_round_acc": m_eval["summary"]["exact_round_acc"],
        "model_exact_round_acc_ci95": m_eval["summary"]["exact_round_acc_ci95"],
        "baseline_exact_round_acc": b_eval["summary"]["exact_round_acc"],
        "baseline_exact_round_acc_ci95": b_eval["summary"]["exact_round_acc_ci95"],
        "delta_exact_round_acc": round(float(d_ex), 5),
        "delta_exact_round_acc_ci95": [round(float(d_ex_lo), 5), round(float(d_ex_hi), 5)],
        "beats_baseline_exact_round_acc_ci95": bool(d_ex_lo > CI_POSITIVE_EPS),
    }
    return out, b_d_r2, b_d_ex


def _tune_single_block_primal_with_folds(
    X_tr: np.ndarray, y_tr: np.ndarray, inner_folds: np.ndarray, X_ev: np.ndarray
) -> tuple[np.ndarray, float]:
    Xtr = np.asarray(X_tr, dtype=np.float64)
    Xev = np.asarray(X_ev, dtype=np.float64)
    ytr = np.asarray(y_tr, dtype=np.float64)
    n_in = int(inner_folds.max()) + 1
    best_a = float(PCA_BAND_RIDGE_ALPHA_MULT_GRID[0])
    best_mse = float("inf")
    for a_m in PCA_BAND_RIDGE_ALPHA_MULT_GRID:
        in_oof = np.empty(len(ytr), dtype=np.float64)
        for inf in range(n_in):
            itr, iva = inner_folds != inf, inner_folds == inf
            in_oof[iva] = R1._ridge_scalar_fit_predict(Xtr[itr], ytr[itr], Xtr[iva], a_m)
        mse = float(np.mean((ytr - in_oof) ** 2))
        if mse < best_mse:
            best_mse, best_a = mse, float(a_m)
    pred = R1._ridge_scalar_fit_predict(Xtr, ytr, Xev, best_a)
    return pred, best_a


def _encode_recent3_train_only(
    r3_tr: list[tuple[int | None, int | None, int | None]],
    r3_ev: list[tuple[int | None, int | None, int | None]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Encode the last 3 written values (by position in the text) strictly using training rows ONLY:
      - `X_oh`: one-hot encoding per slot (last-1, last-2, last-3) over the train-observed vocabulary
                plus 1 explicit missing/OOV bin per slot (`3 * (|V_tr| + 1)` dims).
      - `X_full`: `[X_oh, std_train(num_last1, num_last2, num_last3), missing_last3_flag]` — exact same
                3 written values, adding the 3 train-standardized numeric columns so `fit_to_test`
                generalizes cleanly to out-of-range `L=6..16` values (`[-78..80]`) and eliminates
                high-DOF one-hot shrinkage leakage on linear numeric recency shortcuts.
    Returns `(X_full_tr, X_full_ev, X_oh_tr, X_oh_ev)`."""
    vocab = sorted({int(v) for row in r3_tr for v in row if v is not None})
    v2i = {v: i for i, v in enumerate(vocab)}
    n_v = len(vocab)
    slot_w = n_v + 1

    def _build(rows: list[tuple[int | None, int | None, int | None]]) -> tuple[np.ndarray, np.ndarray]:
        X_oh = np.zeros((len(rows), 3 * slot_w), dtype=np.float64)
        N_raw = np.zeros((len(rows), 4), dtype=np.float64)
        for i, (v1, v2, v3) in enumerate(rows):
            for s, v in enumerate((v1, v2, v3)):
                if v is None:
                    X_oh[i, s * slot_w + n_v] = 1.0
                    if s == 2:
                        N_raw[i, 3] = 1.0
                else:
                    X_oh[i, s * slot_w + v2i.get(int(v), n_v)] = 1.0
                    N_raw[i, s] = float(v)
        return X_oh, N_raw

    Xtr_oh, Ntr = _build(r3_tr)
    Xev_oh, Nev = _build(r3_ev)
    Ntr_num_s, Nev_num_s = _standardize_train_only(Ntr[:, :3], Nev[:, :3])
    Xtr_full = np.hstack([Xtr_oh, Ntr_num_s, Ntr[:, 3:4]])
    Xev_full = np.hstack([Xev_oh, Nev_num_s, Nev[:, 3:4]])
    return Xtr_full, Xev_full, Xtr_oh, Xev_oh


def _compute_shared_baselines_cv5(
    meta: dict[str, Any], cv_seed: int, boot_seed: int, n_folds: int = 5, n_boot: int = 2000
) -> dict[str, Any]:
    """Compute ONE shared 5-fold problem-grouped CV split, ONE shared bootstrap matrix, and all
    operand-only, position-only, recency-only, & combined (`operand + pos + recent3`) baselines reused
    verbatim across main probes, all 12 PCA bands, and 20-random-32D spread checks."""
    pids = meta["pids"]
    y_val = meta["y"]
    y_prev = meta["prev_y"]
    O_joint = meta["operand_joint_29d"]
    O_add = meta["operand_add_11d"]
    pos_raw = meta["pos_feats"]
    r3_raw = meta["recent3_raw"]
    n = len(y_val)

    folds = R1._make_problem_folds(pids, n_folds=n_folds, seed=cv_seed)
    inner_folds_by_f = [
        R1._make_problem_folds(pids[folds != f], n_folds=4, seed=cv_seed + 100 + f) for f in range(n_folds)
    ]

    oof_op_joint = np.empty(n, dtype=np.float64)
    oof_op_add = np.empty(n, dtype=np.float64)
    oof_op_prev = np.empty(n, dtype=np.float64)
    oof_rec_prev = np.empty(n, dtype=np.float64)
    oof_rec_oh_prev = np.empty(n, dtype=np.float64)
    oof_rec_val = np.empty(n, dtype=np.float64)
    oof_cov_prev = np.empty(n, dtype=np.float64)
    oof_pos_val = np.empty(n, dtype=np.float64)
    oof_pos_prev = np.empty(n, dtype=np.float64)
    fold_a_op_joint, fold_a_op_add, fold_a_cov_prev, fold_a_pos_val, fold_a_pos_prev = [], [], [], [], []
    fold_cov_tr_ev: list[tuple[np.ndarray, np.ndarray]] = []

    for f in range(n_folds):
        tr, va = folds != f, folds == f
        tr_idx = np.flatnonzero(tr)
        va_idx = np.flatnonzero(va)
        inf_f = inner_folds_by_f[f]
        p_oj, a_oj = _tune_single_block_primal_with_folds(O_joint[tr], y_val[tr], inf_f, O_joint[va])
        p_oa, a_oa = _tune_single_block_primal_with_folds(O_add[tr], y_val[tr], inf_f, O_add[va])
        p_op_prev, _ = _tune_single_block_primal_with_folds(O_joint[tr], y_prev[tr], inf_f, O_joint[va])
        pos_tr_s, pos_va_s = _standardize_train_only(pos_raw[tr], pos_raw[va])
        r3_tr_f, r3_va_f, r3_tr_oh, r3_va_oh = _encode_recent3_train_only(
            [r3_raw[i] for i in tr_idx], [r3_raw[i] for i in va_idx]
        )
        p_rec_prev, _ = _tune_single_block_primal_with_folds(r3_tr_f, y_prev[tr], inf_f, r3_va_f)
        p_rec_oh_prev, _ = _tune_single_block_primal_with_folds(r3_tr_oh, y_prev[tr], inf_f, r3_va_oh)
        p_rec_val, _ = _tune_single_block_primal_with_folds(r3_tr_f, y_val[tr], inf_f, r3_va_f)
        cov_tr = np.hstack([O_joint[tr], pos_tr_s, r3_tr_f])
        cov_va = np.hstack([O_joint[va], pos_va_s, r3_va_f])
        fold_cov_tr_ev.append((cov_tr, cov_va))
        p_cov_prev, a_cov_prev = _tune_single_block_primal_with_folds(cov_tr, y_prev[tr], inf_f, cov_va)
        p_pv, a_pv = _tune_single_block_primal_with_folds(pos_tr_s, y_val[tr], inf_f, pos_va_s)
        p_pp, a_pp = _tune_single_block_primal_with_folds(pos_tr_s, y_prev[tr], inf_f, pos_va_s)
        oof_op_joint[va] = p_oj
        oof_op_add[va] = p_oa
        oof_op_prev[va] = p_op_prev
        oof_rec_prev[va] = p_rec_prev
        oof_rec_oh_prev[va] = p_rec_oh_prev
        oof_rec_val[va] = p_rec_val
        oof_cov_prev[va] = p_cov_prev
        oof_pos_val[va] = p_pv
        oof_pos_prev[va] = p_pp
        fold_a_op_joint.append(a_oj)
        fold_a_op_add.append(a_oa)
        fold_a_cov_prev.append(a_cov_prev)
        fold_a_pos_val.append(a_pv)
        fold_a_pos_prev.append(a_pp)

    boot_ctx = _make_shared_boot_ctx(pids, n_boot=n_boot, seed=boot_seed)
    sst_val = _make_target_sst_ctx(y_val, boot_ctx)
    sst_prev = _make_target_sst_ctx(y_prev, boot_ctx)
    eval_op_joint = _eval_scalar_draws(oof_op_joint, boot_ctx, sst_val)
    eval_op_add = _eval_scalar_draws(oof_op_add, boot_ctx, sst_val)
    eval_op_prev = _eval_scalar_draws(oof_op_prev, boot_ctx, sst_prev)
    eval_rec_prev = _eval_scalar_draws(oof_rec_prev, boot_ctx, sst_prev)
    eval_rec_oh_prev = _eval_scalar_draws(oof_rec_oh_prev, boot_ctx, sst_prev)
    eval_rec_val = _eval_scalar_draws(oof_rec_val, boot_ctx, sst_val)
    eval_cov_prev = _eval_scalar_draws(oof_cov_prev, boot_ctx, sst_prev)
    eval_pos_val = _eval_scalar_draws(oof_pos_val, boot_ctx, sst_val)
    eval_pos_prev = _eval_scalar_draws(oof_pos_prev, boot_ctx, sst_prev)

    return {
        "protocol": "5fold_problem_grouped_cv_shared",
        "cv_seed": int(cv_seed),
        "boot_seed": int(boot_seed),
        "n_folds": int(n_folds),
        "n_boot": int(n_boot),
        "folds": folds,
        "inner_folds_by_f": inner_folds_by_f,
        "boot_ctx": boot_ctx,
        "sst_val": sst_val,
        "sst_prev": sst_prev,
        "oof_op_joint": oof_op_joint,
        "oof_op_add": oof_op_add,
        "oof_rec_prev": oof_rec_prev,
        "oof_cov_prev": oof_cov_prev,
        "oof_pos_val": oof_pos_val,
        "oof_pos_prev": oof_pos_prev,
        "fold_a_op_joint": fold_a_op_joint,
        "fold_a_op_add": fold_a_op_add,
        "fold_a_cov_prev": fold_a_cov_prev,
        "fold_cov_tr_ev": fold_cov_tr_ev,
        "eval_op_joint": eval_op_joint,
        "eval_op_add": eval_op_add,
        "eval_rec_prev": eval_rec_prev,
        "eval_cov_prev": eval_cov_prev,
        "eval_pos_val": eval_pos_val,
        "eval_pos_prev": eval_pos_prev,
        "summary_json": {
            "n_steps": int(n),
            "n_problems": int(boot_ctx["n_problems"]),
            "operand_joint_29d_on_running_val": eval_op_joint["summary"],
            "operand_add_11d_on_running_val": eval_op_add["summary"],
            "operand_joint_29d_on_prev_val_bridge_drift_check": eval_op_prev["summary"],
            "recent3_only_on_prev_val": eval_rec_prev["summary"],
            "recent3_onehot_only_on_prev_val_sensitivity": eval_rec_oh_prev["summary"],
            "recent3_only_on_running_val": eval_rec_val["summary"],
            "operand_plus_pos_plus_recent3_on_prev_val": eval_cov_prev["summary"],
            "position_only_on_running_val": eval_pos_val["summary"],
            "position_only_on_prev_val": eval_pos_prev["summary"],
        },
    }


def _compute_shared_baselines_fit_to_test(
    fit_meta: dict[str, Any], test_meta: dict[str, Any], cv_seed: int, boot_seed: int, n_boot: int = 2000
) -> dict[str, Any]:
    """Compute ONE shared inner-CV tuning on `fit` and shared test bootstrap contexts (all, L2..4, L6..16)
    for operand-only, position-only, recency-only, and combined (`operand + pos + recent3`) baselines,
    reused across main probes, all 12 PCA bands, and 20-random-32D spread checks."""
    pids_fit = fit_meta["pids"]
    y_val_fit = fit_meta["y"]
    y_prev_fit = fit_meta["prev_y"]
    inner_folds = R1._make_problem_folds(pids_fit, n_folds=4, seed=cv_seed + 300)

    pred_op_joint, a_op_joint = _tune_single_block_primal_with_folds(
        fit_meta["operand_joint_29d"], y_val_fit, inner_folds, test_meta["operand_joint_29d"]
    )
    pred_op_add, a_op_add = _tune_single_block_primal_with_folds(
        fit_meta["operand_add_11d"], y_val_fit, inner_folds, test_meta["operand_add_11d"]
    )
    pred_op_prev, _ = _tune_single_block_primal_with_folds(
        fit_meta["operand_joint_29d"], y_prev_fit, inner_folds, test_meta["operand_joint_29d"]
    )
    pos_fit_s, pos_test_s = _standardize_train_only(fit_meta["pos_feats"], test_meta["pos_feats"])
    r3_fit_f, r3_test_f, r3_fit_oh, r3_test_oh = _encode_recent3_train_only(
        fit_meta["recent3_raw"], test_meta["recent3_raw"]
    )
    pred_rec_prev, _ = _tune_single_block_primal_with_folds(r3_fit_f, y_prev_fit, inner_folds, r3_test_f)
    pred_rec_oh_prev, _ = _tune_single_block_primal_with_folds(r3_fit_oh, y_prev_fit, inner_folds, r3_test_oh)
    pred_rec_val, _ = _tune_single_block_primal_with_folds(r3_fit_f, y_val_fit, inner_folds, r3_test_f)
    cov_fit = np.hstack([fit_meta["operand_joint_29d"], pos_fit_s, r3_fit_f])
    cov_test = np.hstack([test_meta["operand_joint_29d"], pos_test_s, r3_test_f])
    pred_cov_prev, a_cov_prev = _tune_single_block_primal_with_folds(cov_fit, y_prev_fit, inner_folds, cov_test)
    pred_pos_val, a_pos_val = _tune_single_block_primal_with_folds(pos_fit_s, y_val_fit, inner_folds, pos_test_s)
    pred_pos_prev, a_pos_prev = _tune_single_block_primal_with_folds(pos_fit_s, y_prev_fit, inner_folds, pos_test_s)

    test_lens = test_meta["lengths"]
    subsets: dict[str, np.ndarray] = {"test_all": np.ones(len(test_lens), dtype=bool)}
    if int((test_lens <= 4).sum()) >= 20:
        subsets["test_in_dist_L2_4"] = test_lens <= 4
    if int((test_lens >= 6).sum()) >= 20:
        subsets["test_long_L6_16"] = test_lens >= 6

    sub_ctx: dict[str, Any] = {}
    summary_json: dict[str, Any] = {}
    for s_idx, (sname, mask) in enumerate(subsets.items()):
        bctx = _make_shared_boot_ctx(test_meta["pids"][mask], n_boot=n_boot, seed=boot_seed + 10 * s_idx)
        sst_v = _make_target_sst_ctx(test_meta["y"][mask], bctx)
        sst_p = _make_target_sst_ctx(test_meta["prev_y"][mask], bctx)
        e_oj = _eval_scalar_draws(pred_op_joint[mask], bctx, sst_v)
        e_oa = _eval_scalar_draws(pred_op_add[mask], bctx, sst_v)
        e_op_prev = _eval_scalar_draws(pred_op_prev[mask], bctx, sst_p)
        e_rec_prev = _eval_scalar_draws(pred_rec_prev[mask], bctx, sst_p)
        e_rec_oh_prev = _eval_scalar_draws(pred_rec_oh_prev[mask], bctx, sst_p)
        e_rec_val = _eval_scalar_draws(pred_rec_val[mask], bctx, sst_v)
        e_cov_prev = _eval_scalar_draws(pred_cov_prev[mask], bctx, sst_p)
        e_pv = _eval_scalar_draws(pred_pos_val[mask], bctx, sst_v)
        e_pp = _eval_scalar_draws(pred_pos_prev[mask], bctx, sst_p)
        sub_ctx[sname] = {
            "mask": mask,
            "boot_ctx": bctx,
            "sst_val": sst_v,
            "sst_prev": sst_p,
            "eval_op_joint": e_oj,
            "eval_op_add": e_oa,
            "eval_rec_prev": e_rec_prev,
            "eval_cov_prev": e_cov_prev,
            "eval_pos_val": e_pv,
            "eval_pos_prev": e_pp,
        }
        summary_json[sname] = {
            "n_steps": int(mask.sum()),
            "n_problems": int(bctx["n_problems"]),
            "operand_joint_29d_on_running_val": e_oj["summary"],
            "operand_add_11d_on_running_val": e_oa["summary"],
            "operand_joint_29d_on_prev_val_bridge_drift_check": e_op_prev["summary"],
            "recent3_only_on_prev_val": e_rec_prev["summary"],
            "recent3_onehot_only_on_prev_val_sensitivity": e_rec_oh_prev["summary"],
            "recent3_only_on_running_val": e_rec_val["summary"],
            "operand_plus_pos_plus_recent3_on_prev_val": e_cov_prev["summary"],
            "position_only_on_running_val": e_pv["summary"],
            "position_only_on_prev_val": e_pp["summary"],
        }

    return {
        "protocol": "fit_to_test_shared",
        "inner_folds": inner_folds,
        "a_op_joint": a_op_joint,
        "a_op_add": a_op_add,
        "a_cov_prev": a_cov_prev,
        "cov_fit": cov_fit,
        "cov_test": cov_test,
        "a_pos_val": a_pos_val,
        "a_pos_prev": a_pos_prev,
        "pred_op_joint": pred_op_joint,
        "pred_op_add": pred_op_add,
        "pred_rec_prev": pred_rec_prev,
        "pred_cov_prev": pred_cov_prev,
        "pred_pos_val": pred_pos_val,
        "pred_pos_prev": pred_pos_prev,
        "subsets": sub_ctx,
        "summary_json": summary_json,
    }


def _woodbury_dual_predict_from_eig(
    ev: np.ndarray,
    KSv_U: np.ndarray,
    UtO: np.ndarray,
    Oc_i: np.ndarray,
    Oc_v: np.ndarray,
    Uty: np.ndarray,
    yc_i: np.ndarray,
    mu_y: float,
    a_S: float,
    sqS: float,
    a_O: float,
    sqO: float,
) -> np.ndarray:
    """Exact two-penalty dual Ridge prediction via spectral + Woodbury identity
    (mathematically identical to `_joint_ridge_dual_fit_predict_from_centered_grams`)."""
    lam_O = max(1e-12, float(a_O) * max(1e-12, sqO))
    d_O = Oc_i.shape[1]
    if not np.isfinite(a_S):
        M_o = Oc_i.T @ Oc_i
        M_o[np.arange(d_O), np.arange(d_O)] += lam_O
        w_o = np.linalg.solve(M_o, Oc_i.T @ yc_i)
        return (Oc_v @ w_o) + mu_y
    lam_S = max(1e-12, float(a_S) * max(1e-12, sqS))
    d_inv = 1.0 / (ev / lam_S + 1.0)
    B = d_inv[:, None] * UtO
    C_mat = UtO.T @ B
    C_mat[np.arange(d_O), np.arange(d_O)] += lam_O
    z = d_inv * Uty
    c_vec = np.linalg.solve(C_mat, UtO.T @ z)
    u_coeff = z - B @ c_vec
    return (KSv_U @ u_coeff) / lam_S + (Oc_v @ (UtO.T @ u_coeff)) / lam_O + mu_y


def _schur_primal_predict_from_eig(
    ev: np.ndarray,
    Scv_V: np.ndarray,
    VtSO: np.ndarray,
    VtSy: np.ndarray,
    OO: np.ndarray,
    Oy: np.ndarray,
    Oc_v: np.ndarray,
    mu_y: float,
    a_S: float,
    sqS: float,
    a_O: float,
    sqO: float,
) -> np.ndarray:
    """Exact two-penalty primal Ridge prediction via spectral + Schur complement
    (mathematically identical to `_joint_ridge_primal_fit_predict_exact`)."""
    lam_O = max(1e-12, float(a_O) * max(1e-12, sqO))
    d_O = OO.shape[0]
    if not np.isfinite(a_S):
        M_o = OO.copy()
        M_o[np.arange(d_O), np.arange(d_O)] += lam_O
        w_o = np.linalg.solve(M_o, Oy)
        return (Oc_v @ w_o) + mu_y
    lam_S = max(1e-12, float(a_S) * max(1e-12, sqS))
    d_inv = 1.0 / (ev + lam_S)
    B = d_inv[:, None] * VtSO
    Schur = OO - VtSO.T @ B
    Schur[np.arange(d_O), np.arange(d_O)] += lam_O
    rhs_O = Oy - VtSO.T @ (d_inv * VtSy)
    w_o = np.linalg.solve(Schur, rhs_O)
    v_coeff = d_inv * (VtSy - VtSO @ w_o)
    return (Scv_V @ v_coeff) + (Oc_v @ w_o) + mu_y


def _fit_predict_full_state_single_and_joint_fold(
    X_tr: np.ndarray,
    X_ev: np.ndarray,
    G_tr_tr: np.ndarray | None,
    G_ev_tr: np.ndarray | None,
    O_joint_tr: np.ndarray,
    O_joint_ev: np.ndarray,
    O_add_tr: np.ndarray,
    O_add_ev: np.ndarray,
    Cov_tr: np.ndarray,
    Cov_ev: np.ndarray,
    y_val_tr: np.ndarray,
    y_prev_tr: np.ndarray,
    y_val_perm_tr: np.ndarray,
    y_prev_perm_tr: np.ndarray,
    inner_folds: np.ndarray,
    a_O_joint: float,
    a_O_add: float,
    a_cov_prev: float,
    shuf_seed: int,
) -> dict[str, np.ndarray]:
    """Tune & predict full-state single-block `(running_val, prev_val, perm_val, perm_prev)`,
    joint `[states + operand]` on `running_val`, AND recall `[states + operand + pos + recent3]` vs
    `[SHUFFLED(states) + operand + pos + recent3]` on `prev_val`, using exact spectral + Woodbury
    (dual) / Schur complement (primal) solves."""
    n_tr, d_S = X_tr.shape
    n_ev = X_ev.shape[0]
    n_in = int(inner_folds.max()) + 1
    Y_single = np.column_stack([y_val_tr, y_prev_tr, y_val_perm_tr, y_prev_perm_tr])
    rng_sh = np.random.default_rng(shuf_seed)
    perm_tr = rng_sh.permutation(n_tr)
    perm_ev = rng_sh.permutation(n_ev)

    def _center_block(M_tr: np.ndarray, M_ev: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        mu = M_tr.mean(axis=0, keepdims=True)
        Mc_tr = M_tr - mu
        Mc_ev = M_ev - mu
        sq = max(1e-12, float(np.sum(Mc_tr * Mc_tr) / max(1, Mc_tr.shape[0])))
        return Mc_tr, Mc_ev, sq

    if n_tr <= d_S + Cov_tr.shape[1]:
        assert G_tr_tr is not None and G_ev_tr is not None
        G_sh_tr = G_tr_tr[np.ix_(perm_tr, perm_tr)]
        G_sh_ev = G_ev_tr[np.ix_(perm_ev, perm_tr)]

        in_cache = []
        for inf in range(n_in):
            itr = inner_folds != inf
            iva = inner_folds == inf
            KS_i, KS_v, sqS_i = _center_gram_tr_ev(G_tr_tr[np.ix_(itr, itr)], G_tr_tr[np.ix_(iva, itr)])
            KSh_i, KSh_v, sqSh_i = _center_gram_tr_ev(G_sh_tr[np.ix_(itr, itr)], G_sh_tr[np.ix_(iva, itr)])
            ev_S, U_S = np.linalg.eigh(KS_i)
            ev_S = np.maximum(ev_S, 0.0)
            ev_Sh, U_Sh = np.linalg.eigh(KSh_i)
            ev_Sh = np.maximum(ev_Sh, 0.0)
            KSv_U = KS_v @ U_S
            KShv_U = KSh_v @ U_Sh
            Ocj_i, Ocj_v, sqOj_i = _center_block(O_joint_tr[itr], O_joint_tr[iva])
            Oca_i, Oca_v, sqOa_i = _center_block(O_add_tr[itr], O_add_tr[iva])
            Cc_i, Cc_v, sqC_i = _center_block(Cov_tr[itr], Cov_tr[iva])
            Yi = Y_single[itr]
            mu_ys = Yi.mean(axis=0)
            Yci = Yi - mu_ys[None, :]
            UtY_s = U_S.T @ Yci
            yv_i, yp_i = y_val_tr[itr], y_prev_tr[itr]
            mu_yv, mu_yp = float(yv_i.mean()), float(yp_i.mean())
            ycv_i, ycp_i = yv_i - mu_yv, yp_i - mu_yp
            in_cache.append((
                iva, ev_S, KSv_U, sqS_i, ev_Sh, KShv_U, sqSh_i,
                UtY_s, mu_ys,
                U_S.T @ Ocj_i, Ocj_i, Ocj_v, sqOj_i,
                U_S.T @ Oca_i, Oca_i, Oca_v, sqOa_i,
                U_S.T @ Cc_i, U_Sh.T @ Cc_i, Cc_i, Cc_v, sqC_i,
                U_S.T @ ycv_i, ycv_i, mu_yv,
                U_S.T @ ycp_i, U_Sh.T @ ycp_i, ycp_i, mu_yp,
            ))

        # 1) Single-block 4 targets (running_val, prev_val, perm_val, perm_prev)
        best_a_s = [float(PCA_BAND_RIDGE_ALPHA_MULT_GRID[0])] * 4
        best_mse_s = [float("inf")] * 4
        for a_m in PCA_BAND_RIDGE_ALPHA_MULT_GRID:
            in_oof = np.empty_like(Y_single)
            for item in in_cache:
                iva, ev_S, KSv_U, sqS_i = item[0], item[1], item[2], item[3]
                UtY_s, mu_ys = item[7], item[8]
                lam = max(1e-12, float(a_m) * sqS_i)
                in_oof[iva] = (KSv_U @ (UtY_s / (ev_S[:, None] + lam))) + mu_ys[None, :]
            mses = np.mean((Y_single - in_oof) ** 2, axis=0)
            for t in range(4):
                if float(mses[t]) < best_mse_s[t]:
                    best_mse_s[t], best_a_s[t] = float(mses[t]), float(a_m)

        # 2) Joint `[states + operand]` on `running_val` AND `[states / SHUFFLED(states) + cov]` on `prev_val`
        oof_j_inf = np.empty(n_tr, dtype=np.float64)
        oof_a_inf = np.empty(n_tr, dtype=np.float64)
        oof_p_inf = np.empty(n_tr, dtype=np.float64)
        for item in in_cache:
            (iva, ev_S, KSv_U, sqS_i, ev_Sh, KShv_U, sqSh_i,
             _UtYs, _muys, UtOj, Ocj_i, Ocj_v, sqOj_i, UtOa, Oca_i, Oca_v, sqOa_i,
             UtC, UshC, Cc_i, Cc_v, sqC_i, Utyv, ycv_i, mu_yv, Utyp, Ushyp, ycp_i, mu_yp) = item
            oof_j_inf[iva] = _woodbury_dual_predict_from_eig(ev_S, KSv_U, UtOj, Ocj_i, Ocj_v, Utyv, ycv_i, mu_yv, float("inf"), sqS_i, a_O_joint, sqOj_i)
            oof_a_inf[iva] = _woodbury_dual_predict_from_eig(ev_S, KSv_U, UtOa, Oca_i, Oca_v, Utyv, ycv_i, mu_yv, float("inf"), sqS_i, a_O_add, sqOa_i)
            oof_p_inf[iva] = _woodbury_dual_predict_from_eig(ev_S, KSv_U, UtC, Cc_i, Cc_v, Utyp, ycp_i, mu_yp, float("inf"), sqS_i, a_cov_prev, sqC_i)
        best_a_j, best_mse_j = float("inf"), float(np.mean((y_val_tr - oof_j_inf) ** 2))
        best_a_a, best_mse_a = float("inf"), float(np.mean((y_val_tr - oof_a_inf) ** 2))
        best_a_p, best_mse_p = float("inf"), float(np.mean((y_prev_tr - oof_p_inf) ** 2))
        best_a_ps, best_mse_ps = float("inf"), float(np.mean((y_prev_tr - oof_p_inf) ** 2))
        for a_S in JOINT_STATE_ALPHA_MULT_GRID:
            if not np.isfinite(a_S):
                continue
            oof_j = np.empty(n_tr, dtype=np.float64)
            oof_a = np.empty(n_tr, dtype=np.float64)
            oof_p = np.empty(n_tr, dtype=np.float64)
            oof_ps = np.empty(n_tr, dtype=np.float64)
            for item in in_cache:
                (iva, ev_S, KSv_U, sqS_i, ev_Sh, KShv_U, sqSh_i,
                 _UtYs, _muys, UtOj, Ocj_i, Ocj_v, sqOj_i, UtOa, Oca_i, Oca_v, sqOa_i,
                 UtC, UshC, Cc_i, Cc_v, sqC_i, Utyv, ycv_i, mu_yv, Utyp, Ushyp, ycp_i, mu_yp) = item
                oof_j[iva] = _woodbury_dual_predict_from_eig(ev_S, KSv_U, UtOj, Ocj_i, Ocj_v, Utyv, ycv_i, mu_yv, a_S, sqS_i, a_O_joint, sqOj_i)
                oof_a[iva] = _woodbury_dual_predict_from_eig(ev_S, KSv_U, UtOa, Oca_i, Oca_v, Utyv, ycv_i, mu_yv, a_S, sqS_i, a_O_add, sqOa_i)
                oof_p[iva] = _woodbury_dual_predict_from_eig(ev_S, KSv_U, UtC, Cc_i, Cc_v, Utyp, ycp_i, mu_yp, a_S, sqS_i, a_cov_prev, sqC_i)
                oof_ps[iva] = _woodbury_dual_predict_from_eig(ev_Sh, KShv_U, UshC, Cc_i, Cc_v, Ushyp, ycp_i, mu_yp, a_S, sqSh_i, a_cov_prev, sqC_i)
            mj, ma = float(np.mean((y_val_tr - oof_j) ** 2)), float(np.mean((y_val_tr - oof_a) ** 2))
            mp, mps = float(np.mean((y_prev_tr - oof_p) ** 2)), float(np.mean((y_prev_tr - oof_ps) ** 2))
            if mj < best_mse_j * (1.0 - 1e-9):
                best_mse_j, best_a_j = mj, float(a_S)
            if ma < best_mse_a * (1.0 - 1e-9):
                best_mse_a, best_a_a = ma, float(a_S)
            if mp < best_mse_p * (1.0 - 1e-9):
                best_mse_p, best_a_p = mp, float(a_S)
            if mps < best_mse_ps * (1.0 - 1e-9):
                best_mse_ps, best_a_ps = mps, float(a_S)

        # Full-fold refit & predict on eval (single eigh each for KS_f & KSh_f)
        KS_f, KS_e, sqS_f = _center_gram_tr_ev(G_tr_tr, G_ev_tr)
        KSh_f, KSh_e, sqSh_f = _center_gram_tr_ev(G_sh_tr, G_sh_ev)
        ev_Sf, U_Sf = np.linalg.eigh(KS_f)
        ev_Sf = np.maximum(ev_Sf, 0.0)
        ev_Shf, U_Shf = np.linalg.eigh(KSh_f)
        ev_Shf = np.maximum(ev_Shf, 0.0)
        KSe_U = KS_e @ U_Sf
        KShe_U = KSh_e @ U_Shf
        Ocj_f, Ocj_e, sqOj_f = _center_block(O_joint_tr, O_joint_ev)
        Oca_f, Oca_e, sqOa_f = _center_block(O_add_tr, O_add_ev)
        Cc_f, Cc_e, sqC_f = _center_block(Cov_tr, Cov_ev)
        mu_y_f = Y_single.mean(axis=0)
        Yc_f = Y_single - mu_y_f[None, :]
        UtY_f = U_Sf.T @ Yc_f
        preds_s = [np.empty(n_ev, dtype=np.float64) for _ in range(4)]
        for t in range(4):
            lam = max(1e-12, float(best_a_s[t]) * sqS_f)
            preds_s[t] = (KSe_U @ (UtY_f[:, t] / (ev_Sf + lam))) + mu_y_f[t]
        mu_yvf, mu_ypf = float(y_val_tr.mean()), float(y_prev_tr.mean())
        ycv_f, ycp_f = y_val_tr - mu_yvf, y_prev_tr - mu_ypf
        pred_j = _woodbury_dual_predict_from_eig(ev_Sf, KSe_U, U_Sf.T @ Ocj_f, Ocj_f, Ocj_e, U_Sf.T @ ycv_f, ycv_f, mu_yvf, best_a_j, sqS_f, a_O_joint, sqOj_f)
        pred_a = _woodbury_dual_predict_from_eig(ev_Sf, KSe_U, U_Sf.T @ Oca_f, Oca_f, Oca_e, U_Sf.T @ ycv_f, ycv_f, mu_yvf, best_a_a, sqS_f, a_O_add, sqOa_f)
        pred_p = _woodbury_dual_predict_from_eig(ev_Sf, KSe_U, U_Sf.T @ Cc_f, Cc_f, Cc_e, U_Sf.T @ ycp_f, ycp_f, mu_ypf, best_a_p, sqS_f, a_cov_prev, sqC_f)
        pred_ps = _woodbury_dual_predict_from_eig(ev_Shf, KShe_U, U_Shf.T @ Cc_f, Cc_f, Cc_e, U_Shf.T @ ycp_f, ycp_f, mu_ypf, best_a_ps, sqSh_f, a_cov_prev, sqC_f)
        return {
            "val_alone": preds_s[0],
            "prev_alone": preds_s[1],
            "val_perm": preds_s[2],
            "prev_perm": preds_s[3],
            "val_plus_op_joint": pred_j,
            "val_plus_op_add": pred_a,
            "prev_plus_op_pos": pred_p,
            "prev_plus_op_pos_shuf": pred_ps,
        }

    # Primal path (`n_tr > d_S + d_Cov`, e.g. E4B on test_5fold_cv): exact spectral + Schur complement
    Xtr = np.asarray(X_tr, dtype=np.float64)
    Xev = np.asarray(X_ev, dtype=np.float64)
    Xtr_sh = Xtr[perm_tr]
    Xev_sh = Xev[perm_ev]
    in_cache_p = []
    for inf in range(n_in):
        itr = inner_folds != inf
        iva = inner_folds == inf
        Sc_i, Sc_v, sqS_i = _center_block(Xtr[itr], Xtr[iva])
        Scsh_i, Scsh_v, sqSh_i = _center_block(Xtr_sh[itr], Xtr_sh[iva])
        ev_S, V_S = np.linalg.eigh(Sc_i.T @ Sc_i)
        ev_S = np.maximum(ev_S, 0.0)
        ev_Sh, V_Sh = np.linalg.eigh(Scsh_i.T @ Scsh_i)
        ev_Sh = np.maximum(ev_Sh, 0.0)
        Scv_V = Sc_v @ V_S
        Scshv_V = Scsh_v @ V_Sh
        Ocj_i, Ocj_v, sqOj_i = _center_block(O_joint_tr[itr], O_joint_tr[iva])
        Oca_i, Oca_v, sqOa_i = _center_block(O_add_tr[itr], O_add_tr[iva])
        Cc_i, Cc_v, sqC_i = _center_block(Cov_tr[itr], Cov_tr[iva])
        Yi = Y_single[itr]
        mu_ys = Yi.mean(axis=0)
        Yci = Yi - mu_ys[None, :]
        VtXtY_s = V_S.T @ (Sc_i.T @ Yci)
        yv_i, yp_i = y_val_tr[itr], y_prev_tr[itr]
        mu_yv, mu_yp = float(yv_i.mean()), float(yp_i.mean())
        ycv_i, ycp_i = yv_i - mu_yv, yp_i - mu_yp
        in_cache_p.append((
            iva, ev_S, Scv_V, sqS_i, ev_Sh, Scshv_V, sqSh_i,
            VtXtY_s, mu_ys,
            V_S.T @ (Sc_i.T @ Ocj_i), Ocj_i.T @ Ocj_i, Ocj_i.T @ ycv_i, Ocj_v, sqOj_i,
            V_S.T @ (Sc_i.T @ Oca_i), Oca_i.T @ Oca_i, Oca_i.T @ ycv_i, Oca_v, sqOa_i,
            V_S.T @ (Sc_i.T @ Cc_i), V_Sh.T @ (Scsh_i.T @ Cc_i), Cc_i.T @ Cc_i, Cc_i.T @ ycp_i, Cc_v, sqC_i,
            V_S.T @ (Sc_i.T @ ycv_i), mu_yv,
            V_S.T @ (Sc_i.T @ ycp_i), V_Sh.T @ (Scsh_i.T @ ycp_i), mu_yp,
        ))

    best_a_s = [float(PCA_BAND_RIDGE_ALPHA_MULT_GRID[0])] * 4
    best_mse_s = [float("inf")] * 4
    for a_m in PCA_BAND_RIDGE_ALPHA_MULT_GRID:
        in_oof = np.empty_like(Y_single)
        for item in in_cache_p:
            iva, ev_S, Scv_V, sqS_i = item[0], item[1], item[2], item[3]
            VtXtY_s, mu_ys = item[7], item[8]
            lam = max(1e-12, float(a_m) * sqS_i)
            in_oof[iva] = (Scv_V @ (VtXtY_s / (ev_S[:, None] + lam))) + mu_ys[None, :]
        mses = np.mean((Y_single - in_oof) ** 2, axis=0)
        for t in range(4):
            if float(mses[t]) < best_mse_s[t]:
                best_mse_s[t], best_a_s[t] = float(mses[t]), float(a_m)

    oof_j_inf = np.empty(n_tr, dtype=np.float64)
    oof_a_inf = np.empty(n_tr, dtype=np.float64)
    oof_p_inf = np.empty(n_tr, dtype=np.float64)
    for item in in_cache_p:
        (iva, ev_S, Scv_V, sqS_i, ev_Sh, Scshv_V, sqSh_i, _VtYs, _muys,
         VtSOj, OOj, Ojy, Ocj_v, sqOj_i, VtSOa, OOa, Oay, Oca_v, sqOa_i,
         VtSC, VshSC, CC, Cy, Cc_v, sqC_i, VtSyv, mu_yv, VtSyp, VshSyp, mu_yp) = item
        oof_j_inf[iva] = _schur_primal_predict_from_eig(ev_S, Scv_V, VtSOj, VtSyv, OOj, Ojy, Ocj_v, mu_yv, float("inf"), sqS_i, a_O_joint, sqOj_i)
        oof_a_inf[iva] = _schur_primal_predict_from_eig(ev_S, Scv_V, VtSOa, VtSyv, OOa, Oay, Oca_v, mu_yv, float("inf"), sqS_i, a_O_add, sqOa_i)
        oof_p_inf[iva] = _schur_primal_predict_from_eig(ev_S, Scv_V, VtSC, VtSyp, CC, Cy, Cc_v, mu_yp, float("inf"), sqS_i, a_cov_prev, sqC_i)
    best_a_j, best_mse_j = float("inf"), float(np.mean((y_val_tr - oof_j_inf) ** 2))
    best_a_a, best_mse_a = float("inf"), float(np.mean((y_val_tr - oof_a_inf) ** 2))
    best_a_p, best_mse_p = float("inf"), float(np.mean((y_prev_tr - oof_p_inf) ** 2))
    best_a_ps, best_mse_ps = float("inf"), float(np.mean((y_prev_tr - oof_p_inf) ** 2))
    for a_S in JOINT_STATE_ALPHA_MULT_GRID:
        if not np.isfinite(a_S):
            continue
        oof_j = np.empty(n_tr, dtype=np.float64)
        oof_a = np.empty(n_tr, dtype=np.float64)
        oof_p = np.empty(n_tr, dtype=np.float64)
        oof_ps = np.empty(n_tr, dtype=np.float64)
        for item in in_cache_p:
            (iva, ev_S, Scv_V, sqS_i, ev_Sh, Scshv_V, sqSh_i, _VtYs, _muys,
             VtSOj, OOj, Ojy, Ocj_v, sqOj_i, VtSOa, OOa, Oay, Oca_v, sqOa_i,
             VtSC, VshSC, CC, Cy, Cc_v, sqC_i, VtSyv, mu_yv, VtSyp, VshSyp, mu_yp) = item
            oof_j[iva] = _schur_primal_predict_from_eig(ev_S, Scv_V, VtSOj, VtSyv, OOj, Ojy, Ocj_v, mu_yv, a_S, sqS_i, a_O_joint, sqOj_i)
            oof_a[iva] = _schur_primal_predict_from_eig(ev_S, Scv_V, VtSOa, VtSyv, OOa, Oay, Oca_v, mu_yv, a_S, sqS_i, a_O_add, sqOa_i)
            oof_p[iva] = _schur_primal_predict_from_eig(ev_S, Scv_V, VtSC, VtSyp, CC, Cy, Cc_v, mu_yp, a_S, sqS_i, a_cov_prev, sqC_i)
            oof_ps[iva] = _schur_primal_predict_from_eig(ev_Sh, Scshv_V, VshSC, VshSyp, CC, Cy, Cc_v, mu_yp, a_S, sqSh_i, a_cov_prev, sqC_i)
        mj, ma = float(np.mean((y_val_tr - oof_j) ** 2)), float(np.mean((y_val_tr - oof_a) ** 2))
        mp, mps = float(np.mean((y_prev_tr - oof_p) ** 2)), float(np.mean((y_prev_tr - oof_ps) ** 2))
        if mj < best_mse_j * (1.0 - 1e-9):
            best_mse_j, best_a_j = mj, float(a_S)
        if ma < best_mse_a * (1.0 - 1e-9):
            best_mse_a, best_a_a = ma, float(a_S)
        if mp < best_mse_p * (1.0 - 1e-9):
            best_mse_p, best_a_p = mp, float(a_S)
        if mps < best_mse_ps * (1.0 - 1e-9):
            best_mse_ps, best_a_ps = mps, float(a_S)

    # Full-fold refit & predict on eval
    Sc_f, Sc_e, sqS_f = _center_block(Xtr, Xev)
    Scsh_f, Scsh_e, sqSh_f = _center_block(Xtr_sh, Xev_sh)
    ev_Sf, V_Sf = np.linalg.eigh(Sc_f.T @ Sc_f)
    ev_Sf = np.maximum(ev_Sf, 0.0)
    ev_Shf, V_Shf = np.linalg.eigh(Scsh_f.T @ Scsh_f)
    ev_Shf = np.maximum(ev_Shf, 0.0)
    Sce_V = Sc_e @ V_Sf
    Scshe_V = Scsh_e @ V_Shf
    Ocj_f, Ocj_e, sqOj_f = _center_block(O_joint_tr, O_joint_ev)
    Oca_f, Oca_e, sqOa_f = _center_block(O_add_tr, O_add_ev)
    Cc_f, Cc_e, sqC_f = _center_block(Cov_tr, Cov_ev)
    mu_yf = Y_single.mean(axis=0)
    Yc_f = Y_single - mu_yf[None, :]
    VtXtY_f = V_Sf.T @ (Sc_f.T @ Yc_f)
    preds_s = [np.empty(n_ev, dtype=np.float64) for _ in range(4)]
    for t in range(4):
        lam = max(1e-12, float(best_a_s[t]) * sqS_f)
        preds_s[t] = (Sce_V @ (VtXtY_f[:, t] / (ev_Sf + lam))) + mu_yf[t]
    mu_yvf, mu_ypf = float(y_val_tr.mean()), float(y_prev_tr.mean())
    ycv_f, ycp_f = y_val_tr - mu_yvf, y_prev_tr - mu_ypf
    pred_j = _schur_primal_predict_from_eig(ev_Sf, Sce_V, V_Sf.T @ (Sc_f.T @ Ocj_f), V_Sf.T @ (Sc_f.T @ ycv_f), Ocj_f.T @ Ocj_f, Ocj_f.T @ ycv_f, Ocj_e, mu_yvf, best_a_j, sqS_f, a_O_joint, sqOj_f)
    pred_a = _schur_primal_predict_from_eig(ev_Sf, Sce_V, V_Sf.T @ (Sc_f.T @ Oca_f), V_Sf.T @ (Sc_f.T @ ycv_f), Oca_f.T @ Oca_f, Oca_f.T @ ycv_f, Oca_e, mu_yvf, best_a_a, sqS_f, a_O_add, sqOa_f)
    pred_p = _schur_primal_predict_from_eig(ev_Sf, Sce_V, V_Sf.T @ (Sc_f.T @ Cc_f), V_Sf.T @ (Sc_f.T @ ycp_f), Cc_f.T @ Cc_f, Cc_f.T @ ycp_f, Cc_e, mu_ypf, best_a_p, sqS_f, a_cov_prev, sqC_f)
    pred_ps = _schur_primal_predict_from_eig(ev_Shf, Scshe_V, V_Shf.T @ (Scsh_f.T @ Cc_f), V_Shf.T @ (Scsh_f.T @ ycp_f), Cc_f.T @ Cc_f, Cc_f.T @ ycp_f, Cc_e, mu_ypf, best_a_ps, sqSh_f, a_cov_prev, sqC_f)
    return {
        "val_alone": preds_s[0],
        "prev_alone": preds_s[1],
        "val_perm": preds_s[2],
        "prev_perm": preds_s[3],
        "val_plus_op_joint": pred_j,
        "val_plus_op_add": pred_a,
        "prev_plus_op_pos": pred_p,
        "prev_plus_op_pos_shuf": pred_ps,
    }


def _score_main_eq_tok_predictions(
    preds: dict[str, np.ndarray],
    boot_ctx: dict[str, Any],
    sst_val: dict[str, Any],
    sst_prev: dict[str, Any],
    eval_op_joint: dict[str, Any],
    eval_op_add: dict[str, Any],
    eval_pos_prev: dict[str, Any],
    train_mode_val: int,
    train_mode_prev: int,
) -> dict[str, Any]:
    e_val_alone = _eval_scalar_draws(preds["val_alone"], boot_ctx, sst_val, train_mode_val=train_mode_val)
    e_val_perm = _eval_scalar_draws(preds["val_perm"], boot_ctx, sst_val)
    e_val_j = _eval_scalar_draws(preds["val_plus_op_joint"], boot_ctx, sst_val, train_mode_val=train_mode_val)
    e_val_a = _eval_scalar_draws(preds["val_plus_op_add"], boot_ctx, sst_val, train_mode_val=train_mode_val)
    e_prev_alone = _eval_scalar_draws(preds["prev_alone"], boot_ctx, sst_prev, train_mode_val=train_mode_prev)
    e_prev_perm = _eval_scalar_draws(preds["prev_perm"], boot_ctx, sst_prev)
    e_prev_j = _eval_scalar_draws(preds["prev_plus_op_pos"], boot_ctx, sst_prev, train_mode_val=train_mode_prev)
    e_prev_shuf = _eval_scalar_draws(preds["prev_plus_op_pos_shuf"], boot_ctx, sst_prev, train_mode_val=train_mode_prev)

    c_val_j, _, _ = _score_paired_contrast_from_draws(e_val_j, eval_op_joint)
    c_val_a, _, _ = _score_paired_contrast_from_draws(e_val_a, eval_op_add)
    c_prev_shuf, _, _ = _score_paired_contrast_from_draws(e_prev_j, e_prev_shuf)
    c_prev_pos_sec, _, _ = _score_paired_contrast_from_draws(e_prev_alone, eval_pos_prev)
    c_prev_pos_sec["permuted_model_r2"] = e_prev_perm["summary"]["r2"]

    val_alone_d = dict(e_val_alone["summary"])
    val_alone_d["permuted_r2"] = e_val_perm["summary"]["r2"]
    return {
        "n_eval_steps": int(boot_ctx["n_steps"]),
        "n_eval_problems": int(boot_ctx["n_problems"]),
        "running_val_states_alone": val_alone_d,
        "running_val_states_plus_operand_vs_operand_joint_29d": c_val_j,
        "running_val_states_plus_operand_vs_operand_add_11d_sensitivity": c_val_a,
        "prev_val_states_plus_op_pos_vs_shuffled_states_primary": c_prev_shuf,
        "prev_val_states_alone_vs_position_only_secondary": c_prev_pos_sec,
        "single_model_reading_check": {
            "revised_locked_reading_2026_12_03_1237pt": {
                "beats_operand_joint_29d_r2_ci95": c_val_j["beats_baseline_r2_ci95"],
                "beats_operand_joint_29d_exact_round_acc_ci95": c_val_j["beats_baseline_exact_round_acc_ci95"],
                "beats_operand_add_11d_r2_ci95_sensitivity": c_val_a["beats_baseline_r2_ci95"],
                "prev_val_beats_shuffled_states_r2_ci95": c_prev_shuf["beats_baseline_r2_ci95"],
                "prev_val_beats_shuffled_states_exact_round_acc_ci95": c_prev_shuf["beats_baseline_exact_round_acc_ci95"],
                "prev_val_beats_position_only_r2_ci95_secondary": c_prev_pos_sec["beats_baseline_r2_ci95"],
                "meets_single_model_carries_running_value_r2": c_val_j["beats_baseline_r2_ci95"],
            },
            "superseded_old_reading_pre_1220pt": {
                "status": SUPERSEDED_TAG,
                "unadjusted_running_val_r2_ci95_gt_0": bool(val_alone_d["r2_ci95"][0] > 0.0),
                "unadjusted_running_val_r2": val_alone_d["r2"],
            },
        },
    }


def _run_main_eq_tok_controls_cv5(
    X: np.ndarray, meta: dict[str, Any], base_cv: dict[str, Any], perm_seed: int
) -> dict[str, Any]:
    """Run main full-state `eq_tok` operand-controlled (`[states + operand] - operand`) and
    referenced-variable recall (`[states + op + pos] - [SHUFFLED(states) + op + pos]` primary;
    `states - position_only` secondary) on the EXACT shared 5-fold CV & bootstrap."""
    X64 = np.asarray(X, dtype=np.float64)
    n, d_S = X64.shape
    folds = base_cv["folds"]
    n_folds = int(base_cv["n_folds"])
    y_val, y_prev = meta["y"], meta["prev_y"]
    O_joint, O_add = meta["operand_joint_29d"], meta["operand_add_11d"]
    rng = np.random.default_rng(perm_seed)
    y_val_perm = rng.permutation(y_val)
    y_prev_perm = rng.permutation(y_prev)

    # Precompute full raw Gram ONCE if dual branch will be used on folds
    d_cov_max = max(int(c_tr.shape[1]) for c_tr, _ in base_cv["fold_cov_tr_ev"])
    use_gram = (int(np.max([np.sum(folds != f) for f in range(n_folds)])) <= d_S + d_cov_max)
    G_full = (X64 @ X64.T) if use_gram else None

    oof = {
        k: np.empty(n, dtype=np.float64)
        for k in ("val_alone", "prev_alone", "val_perm", "prev_perm", "val_plus_op_joint", "val_plus_op_add", "prev_plus_op_pos", "prev_plus_op_pos_shuf")
    }
    for f in range(n_folds):
        tr, va = folds != f, folds == f
        G_tr_tr = G_full[np.ix_(tr, tr)] if G_full is not None else None
        G_va_tr = G_full[np.ix_(va, tr)] if G_full is not None else None
        cov_tr, cov_va = base_cv["fold_cov_tr_ev"][f]
        p_f = _fit_predict_full_state_single_and_joint_fold(
            X64[tr], X64[va], G_tr_tr, G_va_tr,
            O_joint[tr], O_joint[va], O_add[tr], O_add[va],
            cov_tr, cov_va,
            y_val[tr], y_prev[tr], y_val_perm[tr], y_prev_perm[tr],
            base_cv["inner_folds_by_f"][f],
            base_cv["fold_a_op_joint"][f],
            base_cv["fold_a_op_add"][f],
            base_cv["fold_a_cov_prev"][f],
            shuf_seed=perm_seed + 500 + f,
        )
        for k, arr in p_f.items():
            oof[k][va] = arr

    vals_u, vals_c = np.unique(np.rint(y_val).astype(np.int64), return_counts=True)
    prev_u, prev_c = np.unique(np.rint(y_prev).astype(np.int64), return_counts=True)
    return _score_main_eq_tok_predictions(
        oof,
        base_cv["boot_ctx"],
        base_cv["sst_val"],
        base_cv["sst_prev"],
        base_cv["eval_op_joint"],
        base_cv["eval_op_add"],
        base_cv["eval_pos_prev"],
        int(vals_u[int(np.argmax(vals_c))]),
        int(prev_u[int(np.argmax(prev_c))]),
    )


def _run_main_eq_tok_controls_fit_to_test(
    X_fit: np.ndarray, fit_meta: dict[str, Any], X_test: np.ndarray, test_meta: dict[str, Any], base_f2t: dict[str, Any], perm_seed: int
) -> dict[str, Any]:
    """Fit full-state `eq_tok` probes on `fit`, predict on `test`, and score paired contrasts against the
    EXACT shared operand-only, shuffled-state, & position-only baselines on identical bootstrap draws."""
    Xf64 = np.asarray(X_fit, dtype=np.float64)
    Xt64 = np.asarray(X_test, dtype=np.float64)
    n_tr, d_S = Xf64.shape
    y_val_f, y_prev_f = fit_meta["y"], fit_meta["prev_y"]
    rng = np.random.default_rng(perm_seed)
    y_val_perm = rng.permutation(y_val_f)
    y_prev_perm = rng.permutation(y_prev_f)
    use_gram = (n_tr <= d_S + base_f2t["cov_fit"].shape[1])
    G_tr_tr = (Xf64 @ Xf64.T) if use_gram else None
    G_te_tr = (Xt64 @ Xf64.T) if use_gram else None

    preds = _fit_predict_full_state_single_and_joint_fold(
        Xf64, Xt64, G_tr_tr, G_te_tr,
        fit_meta["operand_joint_29d"], test_meta["operand_joint_29d"],
        fit_meta["operand_add_11d"], test_meta["operand_add_11d"],
        base_f2t["cov_fit"], base_f2t["cov_test"],
        y_val_f, y_prev_f, y_val_perm, y_prev_perm,
        base_f2t["inner_folds"],
        base_f2t["a_op_joint"],
        base_f2t["a_op_add"],
        base_f2t["a_cov_prev"],
        shuf_seed=perm_seed + 600,
    )
    vals_u, vals_c = np.unique(np.rint(y_val_f).astype(np.int64), return_counts=True)
    prev_u, prev_c = np.unique(np.rint(y_prev_f).astype(np.int64), return_counts=True)
    mode_val = int(vals_u[int(np.argmax(vals_c))])
    mode_prev = int(prev_u[int(np.argmax(prev_c))])

    out: dict[str, Any] = {}
    for sname, sctx in base_f2t["subsets"].items():
        m = sctx["mask"]
        out[sname] = _score_main_eq_tok_predictions(
            {k: v[m] for k, v in preds.items()},
            sctx["boot_ctx"],
            sctx["sst_val"],
            sctx["sst_prev"],
            sctx["eval_op_joint"],
            sctx["eval_op_add"],
            sctx["eval_pos_prev"],
            mode_val,
            mode_prev,
        )
    return out


def _auroc_binary(y_bin: np.ndarray, scores: np.ndarray) -> float:
    yb = np.asarray(y_bin, dtype=np.int32)
    sc = np.asarray(scores, dtype=np.float64)
    n1 = int(np.sum(yb == 1))
    n0 = int(np.sum(yb == 0))
    if n1 == 0 or n0 == 0:
        return 0.5
    order = np.argsort(sc, kind="mergesort")
    sc_s = sc[order]
    yb_s = yb[order]
    ranks = np.empty(len(sc_s), dtype=np.float64)
    i = 0
    while i < len(sc_s):
        j = i + 1
        while j < len(sc_s) and sc_s[j] == sc_s[i]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_r
        i = j
    sum_r1 = float(np.sum(ranks[yb_s == 1]))
    return float((sum_r1 - n1 * (n1 + 1) / 2.0) / float(n1 * n0))


def _within_problem_same_chain_cos_acc(
    Z_ev: np.ndarray, chain_ids: np.ndarray, pids: np.ndarray, boot_idx: np.ndarray
) -> dict[str, Any]:
    """Label-convention-free check on problems with >=2 steps per chain (L>=3): per step, is mean cosine
    similarity higher to other steps of the SAME chain than to steps of the OTHER chain? (chance = 0.50)."""
    Z = np.asarray(Z_ev, dtype=np.float64)
    norms = np.linalg.norm(Z, axis=1, keepdims=True)
    Zn = Z / np.maximum(norms, 1e-12)
    uniq_p, inv = np.unique(pids, return_inverse=True)
    n_p = len(uniq_p)
    p_hits = np.zeros(n_p, dtype=np.float64)
    p_cnt = np.zeros(n_p, dtype=np.float64)
    for pi in range(n_p):
        m = inv == pi
        idxs = np.flatnonzero(m)
        cids = chain_ids[idxs]
        if int(np.sum(cids == 0)) < 2 or int(np.sum(cids == 1)) < 2:
            continue
        Zp = Zn[idxs]
        S = Zp @ Zp.T
        for a in range(len(idxs)):
            same = (cids == cids[a])
            same[a] = False
            diff = cids != cids[a]
            ms = float(np.mean(S[a, same]))
            md = float(np.mean(S[a, diff]))
            p_hits[pi] += 1.0 if ms > md else (0.5 if ms == md else 0.0)
            p_cnt[pi] += 1.0
    tot_cnt = float(np.sum(p_cnt))
    if tot_cnt < 1.0:
        return {"n_eligible_steps": 0, "acc": None, "acc_ci95": None, "chance_acc": 0.5}
    acc = float(np.sum(p_hits) / tot_cnt)
    b_cnt = p_cnt[boot_idx].sum(axis=1)
    valid_b = b_cnt > 0.0
    b_acc = p_hits[boot_idx].sum(axis=1)[valid_b] / b_cnt[valid_b]
    lo, hi = np.quantile(b_acc, [0.025, 0.975])
    return {
        "n_eligible_steps": int(tot_cnt),
        "acc": round(acc, 5),
        "acc_ci95": [round(float(lo), 5), round(float(hi), 5)],
        "chance_acc": 0.5,
    }


def _score_pca_12band_predictions(
    preds_val_by_band: dict[str, np.ndarray],
    preds_val_plus_op_joint_by_band: dict[str, np.ndarray],
    preds_val_plus_op_add_by_band: dict[str, np.ndarray],
    preds_prev_by_band: dict[str, np.ndarray],
    preds_prev_plus_cov_by_band: dict[str, np.ndarray],
    preds_prev_plus_cov_shuf_by_band: dict[str, np.ndarray],
    preds_first_by_band: dict[str, np.ndarray],
    preds_asked_by_band: dict[str, np.ndarray],
    preds_rawcid_by_band: dict[str, np.ndarray],
    perm_val_by_band: dict[str, np.ndarray],
    perm_prev_by_band: dict[str, np.ndarray],
    perm_first_by_band: dict[str, np.ndarray],
    perm_asked_by_band: dict[str, np.ndarray],
    Z_ev_by_band: dict[str, np.ndarray],
    y_first_ev: np.ndarray,
    y_asked_ev: np.ndarray,
    y_rawcid_ev: np.ndarray,
    pids_ev: np.ndarray,
    boot_ctx: dict[str, Any],
    sst_val: dict[str, Any],
    sst_prev: dict[str, Any],
    eval_op_joint: dict[str, Any],
    eval_op_add: dict[str, Any],
    eval_pos_prev: dict[str, Any],
    train_mode_val: int,
    train_mean_round_val: int,
    train_mode_prev: int,
    band_var_total: list[float],
    band_var_top384: list[float],
    t1c_band_var_total: list[float] | None = None,
) -> dict[str, Any]:
    """Score all 12 bands + pooled bands 9-12 concat + top-384 concat using the EXACT shared
    problem-grouped bootstrap matrix & baselines (`operand_joint_29d`, `operand_add_11d`,
    `shuffled-band + operand + pos` [primary recall], and `position_only` [secondary recall]).
    Reports revised 12:37 PT locked reading, secondary 12:20 PT position-only row, and superseded 11:56 PT reading."""
    yt = sst_val["yt"]
    yt_int = sst_val["yt_int"]
    yf = np.asarray(y_first_ev, dtype=np.int32)
    ya = np.asarray(y_asked_ev, dtype=np.int32)
    yr = np.asarray(y_rawcid_ev, dtype=np.int32)
    inv, n_p, boot_idx, b_cnt = boot_ctx["inv"], boot_ctx["n_problems"], boot_ctx["boot_idx"], boot_ctx["b_cnt"]

    chance_exact_mode = float(np.mean(yt_int == int(train_mode_val)))
    chance_first = max(float(np.mean(yf == 1)), float(np.mean(yf == 0)))
    chance_asked = max(float(np.mean(ya == 1)), float(np.mean(ya == 0)))

    def _boot_binary(yb: np.ndarray, yp: np.ndarray, chance_val: float) -> dict[str, Any]:
        hit = ((yp >= 0.5).astype(np.int32) == yb).astype(np.float64)
        acc = float(np.mean(hit))
        p_hit = np.bincount(inv, weights=hit, minlength=n_p)
        b_acc = p_hit[boot_idx].sum(axis=1) / b_cnt
        lo, hi = np.quantile(b_acc, [0.025, 0.975])
        auroc = _auroc_binary(yb, yp)
        yb_f = yb.astype(np.float64)
        sst_b = max(1e-18, float(np.sum((yb_f - yb_f.mean()) ** 2)))
        r2_b = 1.0 - float(np.sum((yb_f - yp) ** 2)) / sst_b
        return {
            "acc": round(acc, 5),
            "acc_ci95": [round(float(lo), 5), round(float(hi), 5)],
            "chance_acc": round(float(chance_val), 5),
            "auroc": round(float(auroc), 5),
            "r2": round(float(r2_b), 5),
        }

    bands_out: dict[str, Any] = {}
    b_r2_draws: dict[str, np.ndarray] = {}
    b_ex_draws: dict[str, np.ndarray] = {}
    b_dval_j_r2: dict[str, np.ndarray] = {}
    b_dval_j_ex: dict[str, np.ndarray] = {}
    b_dval_a_r2: dict[str, np.ndarray] = {}
    b_dprev_shuf_r2: dict[str, np.ndarray] = {}
    b_dprev_shuf_ex: dict[str, np.ndarray] = {}
    b_dprev_pos_r2: dict[str, np.ndarray] = {}
    b_dprev_pos_ex: dict[str, np.ndarray] = {}
    band_keys = (
        [f"band_{b:02d}" for b in range(1, PCA_BAND_N_BANDS + 1)]
        + ["bands_09_12_concat_128d", "top384_all_12bands_concat_384d"]
    )

    for bk in band_keys:
        if bk.startswith("band_"):
            bi = int(bk.split("_")[1])
            pc_start = (bi - 1) * PCA_BAND_WIDTH + 1
            pc_end = bi * PCA_BAND_WIDTH
            v_tot = band_var_total[bi - 1]
            v_top = band_var_top384[bi - 1]
            v_t1c = t1c_band_var_total[bi - 1] if t1c_band_var_total is not None else None
        elif bk == "bands_09_12_concat_128d":
            pc_start, pc_end = 8 * PCA_BAND_WIDTH + 1, PCA_BAND_TOTAL_PCS
            v_tot = float(sum(band_var_total[8:12]))
            v_top = float(sum(band_var_top384[8:12]))
            v_t1c = float(sum(t1c_band_var_total[8:12])) if t1c_band_var_total is not None else None
        else:
            pc_start, pc_end = 1, PCA_BAND_TOTAL_PCS
            v_tot = float(sum(band_var_total))
            v_top = float(sum(band_var_top384))
            v_t1c = float(sum(t1c_band_var_total)) if t1c_band_var_total is not None else None

        ev_val = _eval_scalar_draws(
            preds_val_by_band[bk], boot_ctx, sst_val, train_mode_val=train_mode_val, train_mean_round_val=train_mean_round_val
        )
        ev_val_perm = _eval_scalar_draws(perm_val_by_band[bk], boot_ctx, sst_val)
        val_d = dict(ev_val["summary"])
        val_d["permuted_r2"] = ev_val_perm["summary"]["r2"]
        val_d["permuted_exact_round_acc"] = ev_val_perm["summary"]["exact_round_acc"]

        ev_vj = _eval_scalar_draws(preds_val_plus_op_joint_by_band[bk], boot_ctx, sst_val, train_mode_val=train_mode_val)
        ev_va = _eval_scalar_draws(preds_val_plus_op_add_by_band[bk], boot_ctx, sst_val, train_mode_val=train_mode_val)
        c_vj, bd_vj_r2, bd_vj_ex = _score_paired_contrast_from_draws(ev_vj, eval_op_joint)
        c_va, bd_va_r2, _ = _score_paired_contrast_from_draws(ev_va, eval_op_add)

        # Primary recall (12:37 PT): [band + operand + pos] vs [SHUFFLED(band) + operand + pos]
        ev_prev_cov = _eval_scalar_draws(preds_prev_plus_cov_by_band[bk], boot_ctx, sst_prev, train_mode_val=train_mode_prev)
        ev_prev_shuf = _eval_scalar_draws(preds_prev_plus_cov_shuf_by_band[bk], boot_ctx, sst_prev, train_mode_val=train_mode_prev)
        c_prev_shuf, bd_prev_shuf_r2, bd_prev_shuf_ex = _score_paired_contrast_from_draws(ev_prev_cov, ev_prev_shuf)

        # Secondary recall row: states-alone vs position-only
        ev_prev_alone = _eval_scalar_draws(preds_prev_by_band[bk], boot_ctx, sst_prev, train_mode_val=train_mode_prev)
        ev_prev_perm = _eval_scalar_draws(perm_prev_by_band[bk], boot_ctx, sst_prev)
        c_prev_pos_sec, bd_prev_pos_r2, bd_prev_pos_ex = _score_paired_contrast_from_draws(ev_prev_alone, eval_pos_prev)
        c_prev_pos_sec["permuted_model_r2"] = ev_prev_perm["summary"]["r2"]
        c_prev_pos_sec["permuted_model_exact_round_acc"] = ev_prev_perm["summary"]["exact_round_acc"]

        first_d = _boot_binary(yf, preds_first_by_band[bk], chance_first)
        first_d["permuted_acc"] = _boot_binary(yf, perm_first_by_band[bk], chance_first)["acc"]
        asked_d = _boot_binary(ya, preds_asked_by_band[bk], chance_asked)
        asked_d["permuted_acc"] = _boot_binary(ya, perm_asked_by_band[bk], chance_asked)["acc"]
        rawcid_d = _boot_binary(yr, preds_rawcid_by_band[bk], 0.5)
        cos_chain_d = _within_problem_same_chain_cos_acc(Z_ev_by_band[bk], yr, pids_ev, boot_idx)

        b_r2_draws[bk] = ev_val["b_r2"]
        b_ex_draws[bk] = ev_val["b_ex"]
        b_dval_j_r2[bk] = bd_vj_r2
        b_dval_j_ex[bk] = bd_vj_ex
        b_dval_a_r2[bk] = bd_va_r2
        b_dprev_shuf_r2[bk] = bd_prev_shuf_r2
        b_dprev_shuf_ex[bk] = bd_prev_shuf_ex
        b_dprev_pos_r2[bk] = bd_prev_pos_r2
        b_dprev_pos_ex[bk] = bd_prev_pos_ex
        b_entry: dict[str, Any] = {
            "pc_range_1indexed": [pc_start, pc_end],
            "n_pcs": pc_end - pc_start + 1,
            "var_share_of_total": round(float(v_tot), 6),
            "var_share_of_top384": round(float(v_top), 6),
            "fast_state_step_value": val_d,
            "fast_state_step_value_plus_operand_vs_operand_joint_29d": c_vj,
            "fast_state_step_value_plus_operand_vs_operand_add_11d_sensitivity": c_va,
            "referenced_var_prev_val_vs_shuffled_band_primary": c_prev_shuf,
            "referenced_var_prev_val_vs_position_only_secondary": c_prev_pos_sec,
            "slow_context_chain_first_introduced": first_d,
            "slow_context_chain_is_asked": asked_d,
            "slow_context_same_chain_within_problem_cos": cos_chain_d,
            "sanity_raw_generator_chain_id_unidentifiable": rawcid_d,
        }
        if v_t1c is not None:
            b_entry["t1c_var_share_of_total"] = round(float(v_t1c), 6)
        bands_out[bk] = b_entry

    q_keys = [f"band_{b:02d}" for b in PCA_QUIET_THIRD_BANDS]

    def _eval_revised_reading_for_recall_key(
        recall_key: str, b_dprev_r2_map: dict[str, np.ndarray], b_dprev_ex_map: dict[str, np.ndarray], rule_str: str
    ) -> dict[str, Any]:
        q_dval_j_r2_mean = float(np.mean([bands_out[k]["fast_state_step_value_plus_operand_vs_operand_joint_29d"]["delta_r2"] for k in q_keys]))
        q_dval_j_r2_boot = np.mean(np.stack([b_dval_j_r2[k] for k in q_keys], axis=0), axis=0)
        q_dval_j_r2_lo, q_dval_j_r2_hi = np.quantile(q_dval_j_r2_boot, [0.025, 0.975])

        q_dval_j_ex_mean = float(np.mean([bands_out[k]["fast_state_step_value_plus_operand_vs_operand_joint_29d"]["delta_exact_round_acc"] for k in q_keys]))
        q_dval_j_ex_boot = np.mean(np.stack([b_dval_j_ex[k] for k in q_keys], axis=0), axis=0)
        q_dval_j_ex_lo, q_dval_j_ex_hi = np.quantile(q_dval_j_ex_boot, [0.025, 0.975])

        q_dval_a_r2_mean = float(np.mean([bands_out[k]["fast_state_step_value_plus_operand_vs_operand_add_11d_sensitivity"]["delta_r2"] for k in q_keys]))
        q_dval_a_r2_boot = np.mean(np.stack([b_dval_a_r2[k] for k in q_keys], axis=0), axis=0)
        q_dval_a_r2_lo, q_dval_a_r2_hi = np.quantile(q_dval_a_r2_boot, [0.025, 0.975])

        b1_dprev_r2 = float(bands_out["band_01"][recall_key]["delta_r2"])
        b1_dprev_ex = float(bands_out["band_01"][recall_key]["delta_exact_round_acc"])
        q_dprev_r2_mean = float(np.mean([bands_out[k][recall_key]["delta_r2"] for k in q_keys]))
        q_dprev_r2_boot = np.mean(np.stack([b_dprev_r2_map[k] for k in q_keys], axis=0), axis=0)
        q_dprev_r2_lo, q_dprev_r2_hi = np.quantile(q_dprev_r2_boot, [0.025, 0.975])
        diff_half_dprev_lo, diff_half_dprev_hi = np.quantile(q_dprev_r2_boot - 0.5 * b_dprev_r2_map["band_01"], [0.025, 0.975])

        q_dprev_ex_mean = float(np.mean([bands_out[k][recall_key]["delta_exact_round_acc"] for k in q_keys]))
        q_dprev_ex_boot = np.mean(np.stack([b_dprev_ex_map[k] for k in q_keys], axis=0), axis=0)
        q_dprev_ex_lo, q_dprev_ex_hi = np.quantile(q_dprev_ex_boot, [0.025, 0.975])

        cond_a_r2 = bool(q_dval_j_r2_lo > CI_POSITIVE_EPS)
        cond_a_add11_r2 = bool(q_dval_a_r2_lo > CI_POSITIVE_EPS)
        cond_b_r2 = bool(q_dprev_r2_lo > CI_POSITIVE_EPS)
        cond_c_r2 = bool(q_dprev_r2_mean >= 0.5 * max(0.0, b1_dprev_r2))
        meets_rev_mean_r2 = bool(cond_a_r2 and cond_b_r2 and cond_c_r2)
        meets_rev_mean_r2_add11 = bool(cond_a_add11_r2 and cond_b_r2 and cond_c_r2)

        cond_a_ex = bool(q_dval_j_ex_lo > CI_POSITIVE_EPS)
        cond_b_ex = bool(q_dprev_ex_lo > CI_POSITIVE_EPS)
        cond_c_ex = bool(q_dprev_ex_mean >= 0.5 * max(0.0, b1_dprev_ex))
        meets_rev_mean_ex = bool(cond_a_ex and cond_b_ex and cond_c_ex)

        qc_vj = bands_out["bands_09_12_concat_128d"]["fast_state_step_value_plus_operand_vs_operand_joint_29d"]
        qc_va = bands_out["bands_09_12_concat_128d"]["fast_state_step_value_plus_operand_vs_operand_add_11d_sensitivity"]
        qc_pv = bands_out["bands_09_12_concat_128d"][recall_key]
        meets_rev_concat_r2 = bool(
            qc_vj["beats_baseline_r2_ci95"]
            and qc_pv["beats_baseline_r2_ci95"]
            and float(qc_pv["delta_r2"]) >= 0.5 * max(0.0, b1_dprev_r2)
        )
        meets_rev_concat_r2_add11 = bool(
            qc_va["beats_baseline_r2_ci95"]
            and qc_pv["beats_baseline_r2_ci95"]
            and float(qc_pv["delta_r2"]) >= 0.5 * max(0.0, b1_dprev_r2)
        )
        meets_rev_concat_ex = bool(
            qc_vj["beats_baseline_exact_round_acc_ci95"]
            and qc_pv["beats_baseline_exact_round_acc_ci95"]
            and float(qc_pv["delta_exact_round_acc"]) >= 0.5 * max(0.0, b1_dprev_ex)
        )

        ratio_dprev_r2 = (q_dprev_r2_mean / b1_dprev_r2) if b1_dprev_r2 > 1e-9 else None
        ratio_concat_dprev_r2 = (float(qc_pv["delta_r2"]) / b1_dprev_r2) if b1_dprev_r2 > 1e-9 else None

        return {
            "rule": rule_str,
            "quiet_bands_09_12_mean_delta_val_vs_op_joint_29d_r2": round(q_dval_j_r2_mean, 5),
            "quiet_bands_09_12_mean_delta_val_vs_op_joint_29d_r2_ci95": [round(float(q_dval_j_r2_lo), 5), round(float(q_dval_j_r2_hi), 5)],
            "quiet_bands_09_12_mean_delta_val_vs_op_add_11d_r2": round(q_dval_a_r2_mean, 5),
            "quiet_bands_09_12_mean_delta_val_vs_op_add_11d_r2_ci95": [round(float(q_dval_a_r2_lo), 5), round(float(q_dval_a_r2_hi), 5)],
            "cond_a_adds_to_operand_joint_29d_r2_ci95": cond_a_r2,
            "cond_a_adds_to_operand_add_11d_r2_ci95_sensitivity": cond_a_add11_r2,
            "loudest_band_01_delta_prev_r2": round(b1_dprev_r2, 5),
            "quiet_bands_09_12_mean_delta_prev_r2": round(q_dprev_r2_mean, 5),
            "quiet_bands_09_12_mean_delta_prev_r2_ci95": [round(float(q_dprev_r2_lo), 5), round(float(q_dprev_r2_hi), 5)],
            "quiet_mean_to_loudest_delta_prev_r2_ratio": round(float(ratio_dprev_r2), 5) if ratio_dprev_r2 is not None else None,
            "quiet_mean_minus_half_loudest_delta_prev_r2_ci95": [round(float(diff_half_dprev_lo), 5), round(float(diff_half_dprev_hi), 5)],
            "cond_b_prev_beats_baseline_r2_ci95": cond_b_r2,
            "all_4_quiet_bands_prev_beat_baseline_r2_ci95": bool(all(bands_out[k][recall_key]["beats_baseline_r2_ci95"] for k in q_keys)),
            "cond_c_quiet_ge_half_band01_on_prev_r2": cond_c_r2,
            "meets_single_model_criterion_r2_mean_of_bands_9_12": meets_rev_mean_r2,
            "meets_single_model_criterion_r2_mean_add11_sensitivity": meets_rev_mean_r2_add11,
            "quiet_concat_128d_delta_val_vs_op_joint_29d_r2": qc_vj["delta_r2"],
            "quiet_concat_128d_delta_val_vs_op_joint_29d_r2_ci95": qc_vj["delta_r2_ci95"],
            "quiet_concat_128d_delta_prev_r2": qc_pv["delta_r2"],
            "quiet_concat_128d_delta_prev_r2_ci95": qc_pv["delta_r2_ci95"],
            "quiet_concat_to_loudest_delta_prev_r2_ratio": round(float(ratio_concat_dprev_r2), 5) if ratio_concat_dprev_r2 is not None else None,
            "meets_single_model_criterion_r2_concat_128d": meets_rev_concat_r2,
            "meets_single_model_criterion_r2_concat_128d_add11_sensitivity": meets_rev_concat_r2_add11,
            "quiet_bands_09_12_mean_delta_val_vs_op_joint_29d_exact_acc": round(q_dval_j_ex_mean, 5),
            "quiet_bands_09_12_mean_delta_val_vs_op_joint_29d_exact_acc_ci95": [round(float(q_dval_j_ex_lo), 5), round(float(q_dval_j_ex_hi), 5)],
            "loudest_band_01_delta_prev_exact_acc": round(b1_dprev_ex, 5),
            "quiet_bands_09_12_mean_delta_prev_exact_acc": round(q_dprev_ex_mean, 5),
            "quiet_bands_09_12_mean_delta_prev_exact_acc_ci95": [round(float(q_dprev_ex_lo), 5), round(float(q_dprev_ex_hi), 5)],
            "meets_single_model_criterion_exact_round_acc_mean_of_bands_9_12": meets_rev_mean_ex,
            "meets_single_model_criterion_exact_round_acc_concat_128d": meets_rev_concat_ex,
        }

    # --- REVISED LOCKED READING (2026-12-03 12:37 PT + 13:18 PT: shuffled-band + operand + pos + recent3 recall baseline) ---
    revised_reading_1237 = _eval_revised_reading_for_recall_key(
        "referenced_var_prev_val_vs_shuffled_band_primary",
        b_dprev_shuf_r2,
        b_dprev_shuf_ex,
        "quiet directions carry reasoning state ONLY IF bands 9-12 (a) add to operand for running_val AND (b) predict prev_val above the same model with band rows SHUFFLED (same operand, position, and recent3 last-3-written-values columns, 95% CIs > 0), at both models, and at least half as well as band_01 on (b)",
    )
    # --- SECONDARY ROW (12:20 PT position-only recall baseline) ---
    secondary_reading_pos = _eval_revised_reading_for_recall_key(
        "referenced_var_prev_val_vs_position_only_secondary",
        b_dprev_pos_r2,
        b_dprev_pos_ex,
        "SECONDARY (position-only recall baseline; does not control bounded-value operand-to-prev_val leak): bands 9-12 (a) add to operand for running_val AND (b) predict prev_val above position-only (95% CIs > 0) and >= 0.5*band_01 on (b)",
    )

    # --- SUPERSEDED OLD READING (2026-12-03 11:56 PT, kept beside new reading and explicitly labelled superseded) ---
    b1_r2 = float(bands_out["band_01"]["fast_state_step_value"]["r2"])
    b1_ex = float(bands_out["band_01"]["fast_state_step_value"]["exact_round_acc"])
    q_mean_r2 = float(np.mean([bands_out[k]["fast_state_step_value"]["r2"] for k in q_keys]))
    q_mean_ex = float(np.mean([bands_out[k]["fast_state_step_value"]["exact_round_acc"] for k in q_keys]))
    q_r2_boot = np.mean(np.stack([b_r2_draws[k] for k in q_keys], axis=0), axis=0)
    q_ex_boot = np.mean(np.stack([b_ex_draws[k] for k in q_keys], axis=0), axis=0)
    q_r2_lo, q_r2_hi = np.quantile(q_r2_boot, [0.025, 0.975])
    q_ex_lo, q_ex_hi = np.quantile(q_ex_boot, [0.025, 0.975])
    diff_half_r2_lo, diff_half_r2_hi = np.quantile(q_r2_boot - 0.5 * b_r2_draws["band_01"], [0.025, 0.975])
    q_concat_r2 = float(bands_out["bands_09_12_concat_128d"]["fast_state_step_value"]["r2"])
    q_concat_r2_ci = bands_out["bands_09_12_concat_128d"]["fast_state_step_value"]["r2_ci95"]
    q_concat_ex = float(bands_out["bands_09_12_concat_128d"]["fast_state_step_value"]["exact_round_acc"])
    q_concat_ex_ci = bands_out["bands_09_12_concat_128d"]["fast_state_step_value"]["exact_round_acc_ci95"]
    ratio_r2 = (q_mean_r2 / b1_r2) if b1_r2 > 1e-9 else None
    ratio_concat_r2 = (q_concat_r2 / b1_r2) if b1_r2 > 1e-9 else None
    b1_ex_excess = b1_ex - chance_exact_mode
    q_ex_excess = q_mean_ex - chance_exact_mode
    ratio_ex_excess = (q_ex_excess / b1_ex_excess) if b1_ex_excess > 1e-9 else None
    quiet_mean_beats_chance_r2 = bool(q_r2_lo > 0.0)
    quiet_ge_half_loudest_r2 = bool(q_mean_r2 >= 0.5 * max(0.0, b1_r2))
    quiet_concat_meets_r2 = bool(q_concat_r2_ci[0] > 0.0 and q_concat_r2 >= 0.5 * max(0.0, b1_r2))
    quiet_mean_beats_chance_ex = bool(q_ex_lo > chance_exact_mode)
    quiet_ge_half_loudest_ex = bool(q_ex_excess >= 0.5 * max(0.0, b1_ex_excess))
    quiet_concat_meets_ex = bool(q_concat_ex_ci[0] > chance_exact_mode and (q_concat_ex - chance_exact_mode) >= 0.5 * max(0.0, b1_ex_excess))

    superseded_old_reading = {
        "status": SUPERSEDED_TAG,
        "loudest_band_01_r2": round(b1_r2, 5),
        "quiet_bands_09_12_mean_r2": round(q_mean_r2, 5),
        "quiet_bands_09_12_mean_r2_ci95": [round(float(q_r2_lo), 5), round(float(q_r2_hi), 5)],
        "quiet_mean_to_loudest_r2_ratio": round(float(ratio_r2), 5) if ratio_r2 is not None else None,
        "quiet_mean_minus_half_loudest_r2_ci95": [round(float(diff_half_r2_lo), 5), round(float(diff_half_r2_hi), 5)],
        "quiet_mean_beats_chance_r2_ci95": quiet_mean_beats_chance_r2,
        "quiet_mean_ge_half_loudest_r2": quiet_ge_half_loudest_r2,
        "meets_single_model_criterion_r2_mean_of_bands_9_12": bool(quiet_mean_beats_chance_r2 and quiet_ge_half_loudest_r2),
        "quiet_bands_09_12_concat_128d_r2": round(q_concat_r2, 5),
        "quiet_bands_09_12_concat_128d_r2_ci95": q_concat_r2_ci,
        "quiet_concat_to_loudest_r2_ratio": round(float(ratio_concat_r2), 5) if ratio_concat_r2 is not None else None,
        "meets_single_model_criterion_r2_concat_128d": quiet_concat_meets_r2,
        "loudest_band_01_exact_round_acc": round(b1_ex, 5),
        "quiet_bands_09_12_mean_exact_round_acc": round(q_mean_ex, 5),
        "quiet_bands_09_12_mean_exact_round_acc_ci95": [round(float(q_ex_lo), 5), round(float(q_ex_hi), 5)],
        "chance_train_mode_exact_round_acc": round(chance_exact_mode, 5),
        "quiet_mean_to_loudest_exact_excess_ratio": round(float(ratio_ex_excess), 5) if ratio_ex_excess is not None else None,
        "meets_single_model_criterion_exact_round_acc": bool(quiet_mean_beats_chance_ex and quiet_ge_half_loudest_ex),
        "quiet_bands_09_12_concat_128d_exact_round_acc": round(q_concat_ex, 5),
        "quiet_bands_09_12_concat_128d_exact_round_acc_ci95": q_concat_ex_ci,
        "meets_single_model_criterion_exact_round_acc_concat_128d": quiet_concat_meets_ex,
    }
    return {
        "n_eval_steps": int(len(yt)),
        "n_eval_problems": int(n_p),
        "bands": bands_out,
        "referee_reading_check": {
            "revised_locked_reading_2026_12_03_1237pt": revised_reading_1237,
            "secondary_position_only_recall_reading_1220pt": secondary_reading_pos,
            "superseded_old_reading_2026_12_03_1156pt": superseded_old_reading,
        },
    }


def _make_random_32d_subsets(
    n_subsets: int = SPREAD_N_RANDOM_SUBSETS,
    width: int = PCA_BAND_WIDTH,
    total_pcs: int = PCA_BAND_TOTAL_PCS,
    seed: int = SPREAD_SUBSET_SEED,
) -> list[np.ndarray]:
    """Sample `n_subsets` deterministic random `width`-direction subsets of `0..total_pcs-1`."""
    rng = np.random.default_rng(seed)
    return [np.sort(rng.choice(total_pcs, size=width, replace=False)) for _ in range(n_subsets)]


def _score_spread_check_20_random_32d(
    preds_rand_vj: list[np.ndarray],
    preds_rand_prev_cov: list[np.ndarray],
    preds_rand_prev_shuf: list[np.ndarray],
    scored_12band: dict[str, Any],
    boot_ctx: dict[str, Any],
    sst_val: dict[str, Any],
    sst_prev: dict[str, Any],
    eval_op_joint: dict[str, Any],
    train_mode_val: int,
    train_mode_prev: int,
) -> dict[str, Any]:
    """Score the 20 random 32-direction subsets of top-384 on BOTH checks (`[subset+op]-op` on
    running_val and `[subset+op+pos]-[SHUFFLED(subset)+op+pos]` on prev_val) using the EXACT SAME
    bootstrap draws as the 12 bands, and evaluate the locked 2026-12-03 13:08 PT spread interpretation."""
    n_sub = len(preds_rand_vj)
    r_val_r2, r_val_ex, r_val_beats = [], [], 0
    r_prev_r2, r_prev_ex, r_prev_beats = [], [], 0
    for i in range(n_sub):
        ev_vj = _eval_scalar_draws(preds_rand_vj[i], boot_ctx, sst_val, train_mode_val=train_mode_val)
        c_vj, _, _ = _score_paired_contrast_from_draws(ev_vj, eval_op_joint)
        ev_pc = _eval_scalar_draws(preds_rand_prev_cov[i], boot_ctx, sst_prev, train_mode_val=train_mode_prev)
        ev_ps = _eval_scalar_draws(preds_rand_prev_shuf[i], boot_ctx, sst_prev, train_mode_val=train_mode_prev)
        c_pr, _, _ = _score_paired_contrast_from_draws(ev_pc, ev_ps)
        r_val_r2.append(float(c_vj["delta_r2"]))
        r_val_ex.append(float(c_vj["delta_exact_round_acc"]))
        r_val_beats += int(bool(c_vj["beats_baseline_r2_ci95"]))
        r_prev_r2.append(float(c_pr["delta_r2"]))
        r_prev_ex.append(float(c_pr["delta_exact_round_acc"]))
        r_prev_beats += int(bool(c_pr["beats_baseline_r2_ci95"]))

    bands_out = scored_12band["bands"]
    rev = scored_12band["referee_reading_check"]["revised_locked_reading_2026_12_03_1237pt"]
    q_keys = [f"band_{b:02d}" for b in PCA_QUIET_THIRD_BANDS]

    def _classify_quiet(val: float, r_min: float, r_max: float) -> str:
        if val > r_max:
            return "quiet directions are special"
        if val >= r_min:
            return "spread"
        return "below_random_range"

    def _classify_band01(val: float, r_min: float, r_max: float) -> str:
        if val > r_max:
            return "above_random_range"
        if val >= r_min:
            return "inside_random_range"
        return "below_random_range"

    rv_min, rv_med, rv_max = float(np.min(r_val_r2)), float(np.median(r_val_r2)), float(np.max(r_val_r2))
    rp_min, rp_med, rp_max = float(np.min(r_prev_r2)), float(np.median(r_prev_r2)), float(np.max(r_prev_r2))
    rv_ex_min, rv_ex_med, rv_ex_max = float(np.min(r_val_ex)), float(np.median(r_val_ex)), float(np.max(r_val_ex))
    rp_ex_min, rp_ex_med, rp_ex_max = float(np.min(r_prev_ex)), float(np.median(r_prev_ex)), float(np.max(r_prev_ex))

    b1_val = float(bands_out["band_01"]["fast_state_step_value_plus_operand_vs_operand_joint_29d"]["delta_r2"])
    b1_val_ex = float(bands_out["band_01"]["fast_state_step_value_plus_operand_vs_operand_joint_29d"]["delta_exact_round_acc"])
    q_val_per = [float(bands_out[k]["fast_state_step_value_plus_operand_vs_operand_joint_29d"]["delta_r2"]) for k in q_keys]
    q_val_mean = float(rev["quiet_bands_09_12_mean_delta_val_vs_op_joint_29d_r2"])
    q_val_ex_mean = float(rev["quiet_bands_09_12_mean_delta_val_vs_op_joint_29d_exact_acc"])

    b1_prev = float(rev["loudest_band_01_delta_prev_r2"])
    b1_prev_ex = float(rev["loudest_band_01_delta_prev_exact_acc"])
    q_prev_per = [float(bands_out[k]["referenced_var_prev_val_vs_shuffled_band_primary"]["delta_r2"]) for k in q_keys]
    q_prev_mean = float(rev["quiet_bands_09_12_mean_delta_prev_r2"])
    q_prev_ex_mean = float(rev["quiet_bands_09_12_mean_delta_prev_exact_acc"])

    lbl_a = _classify_quiet(q_val_mean, rv_min, rv_max)
    lbl_b = _classify_quiet(q_prev_mean, rp_min, rp_max)
    both_exceed = bool(q_val_mean > rv_max and q_prev_mean > rp_max)
    both_inside = bool(rv_min <= q_val_mean <= rv_max and rp_min <= q_prev_mean <= rp_max)
    both_below = bool(q_val_mean < rv_min and q_prev_mean < rp_min)
    if both_exceed:
        overall_lbl = "quiet directions are special"
    elif both_inside:
        overall_lbl = "spread"
    elif both_below:
        overall_lbl = "below_random_range"
    else:
        overall_lbl = "mixed_across_checks"

    return {
        "n_random_subsets": int(n_sub),
        "subset_width": int(PCA_BAND_WIDTH),
        "pool_width": int(PCA_BAND_TOTAL_PCS),
        "subset_seed": int(SPREAD_SUBSET_SEED),
        "check_a_running_val_vs_op_joint_29d": {
            "band_01_delta_r2": round(b1_val, 5),
            "bands_09_12_mean_delta_r2": round(q_val_mean, 5),
            "bands_09_12_per_band_delta_r2": [round(x, 5) for x in q_val_per],
            "bands_09_12_max_delta_r2": round(float(max(q_val_per)), 5),
            "random_20_median_delta_r2": round(rv_med, 5),
            "random_20_range_delta_r2": [round(rv_min, 5), round(rv_max, 5)],
            "random_20_per_subset_delta_r2": [round(x, 5) for x in r_val_r2],
            "random_20_n_beating_baseline_ci95": int(r_val_beats),
            "band_01_vs_random_range": _classify_band01(b1_val, rv_min, rv_max),
            "quiet_bands_09_12_mean_label": lbl_a,
            "quiet_bands_09_12_any_band_exceeds_random_max": bool(max(q_val_per) > rv_max),
            "band_01_delta_exact_acc": round(b1_val_ex, 5),
            "bands_09_12_mean_delta_exact_acc": round(q_val_ex_mean, 5),
            "random_20_median_delta_exact_acc": round(rv_ex_med, 5),
            "random_20_range_delta_exact_acc": [round(rv_ex_min, 5), round(rv_ex_max, 5)],
        },
        "check_b_prev_val_vs_shuffled_primary": {
            "band_01_delta_r2": round(b1_prev, 5),
            "bands_09_12_mean_delta_r2": round(q_prev_mean, 5),
            "bands_09_12_per_band_delta_r2": [round(x, 5) for x in q_prev_per],
            "bands_09_12_max_delta_r2": round(float(max(q_prev_per)), 5),
            "random_20_median_delta_r2": round(rp_med, 5),
            "random_20_range_delta_r2": [round(rp_min, 5), round(rp_max, 5)],
            "random_20_per_subset_delta_r2": [round(x, 5) for x in r_prev_r2],
            "random_20_n_beating_baseline_ci95": int(r_prev_beats),
            "band_01_vs_random_range": _classify_band01(b1_prev, rp_min, rp_max),
            "quiet_bands_09_12_mean_label": lbl_b,
            "quiet_bands_09_12_any_band_exceeds_random_max": bool(max(q_prev_per) > rp_max),
            "band_01_delta_exact_acc": round(b1_prev_ex, 5),
            "bands_09_12_mean_delta_exact_acc": round(q_prev_ex_mean, 5),
            "random_20_median_delta_exact_acc": round(rp_ex_med, 5),
            "random_20_range_delta_exact_acc": [round(rp_ex_min, 5), round(rp_ex_max, 5)],
        },
        "locked_spread_interpretation_2026_12_03_1308pt": {
            "rule": "quiet directions are special ONLY IF bands 9-12 exceed the 20-subset random 32-direction range; spread if they sit inside it.",
            "check_a_label": lbl_a,
            "check_b_label": lbl_b,
            "both_checks_exceed_random_range": both_exceed,
            "both_checks_inside_random_range": both_inside,
            "overall_label": overall_lbl,
        },
    }


def _per_problem_flip_binary(y_bin: np.ndarray, pids: np.ndarray, seed: int) -> np.ndarray:
    """Flip each problem's 0/1 chain label with probability 0.5 (exact balanced null preserving per-problem 50/50 split)."""
    rng = np.random.default_rng(seed)
    uniq_p, inv = np.unique(pids, return_inverse=True)
    flips = rng.integers(0, 2, size=len(uniq_p), dtype=np.int32)
    return np.asarray(y_bin, dtype=np.int32) ^ flips[inv]


def _run_pca_12band_fit_to_test(
    X_fit: np.ndarray,
    fit_meta: dict[str, Any],
    X_test: np.ndarray,
    test_meta: dict[str, Any],
    base_f2t: dict[str, Any],
    seed_base: int,
    ext_basis: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit 12x32 PCA strictly on `fit` rows (or project onto fixed public-domain general-text `ext_basis`),
    ridge-probe fast state (+ operand control), prev_val recall (vs shuffled-band primary & position-only secondary),
    and slow chain context per band on raw and whitened states, using EXACT shared inner CV & bootstrap draws."""
    if ext_basis is None:
        pca = _fit_pca_top_k_train_only(X_fit, X_test, n_pcs=PCA_BAND_TOTAL_PCS)
        basis_tag = "t1c_train_variance_pca"
    else:
        pca = _project_onto_external_pca_train_only(X_fit, X_test, ext_basis)
        basis_tag = "public_domain_general_text_variance_pca"

    y_fit = fit_meta["y"]
    prev_fit = fit_meta["prev_y"]
    pids_fit = fit_meta["pids"]
    f_fit = fit_meta["is_first_introduced_chain"].astype(np.float64)
    a_fit = fit_meta["is_asked_chain"].astype(np.float64)
    r_fit = fit_meta["chain_ids"].astype(np.float64)
    O_j_fit, O_j_test = fit_meta["operand_joint_29d"], test_meta["operand_joint_29d"]
    O_a_fit, O_a_test = fit_meta["operand_add_11d"], test_meta["operand_add_11d"]
    cov_fit, cov_test = base_f2t["cov_fit"], base_f2t["cov_test"]
    n_fit_rows, n_test_rows = len(y_fit), len(test_meta["y"])

    y_fit_perm = np.random.default_rng(seed_base + 701).permutation(y_fit)
    prev_fit_perm = np.random.default_rng(seed_base + 704).permutation(prev_fit)
    f_fit_perm = _per_problem_flip_binary(fit_meta["is_first_introduced_chain"], pids_fit, seed_base + 702).astype(np.float64)
    a_fit_perm = _per_problem_flip_binary(fit_meta["is_asked_chain"], pids_fit, seed_base + 703).astype(np.float64)

    vals_u, vals_c = np.unique(np.rint(y_fit).astype(np.int64), return_counts=True)
    train_mode_val = int(vals_u[int(np.argmax(vals_c))])
    train_mean_round_val = int(np.rint(float(np.mean(y_fit))))
    prev_u, prev_c = np.unique(np.rint(prev_fit).astype(np.int64), return_counts=True)
    train_mode_prev = int(prev_u[int(np.argmax(prev_c))])

    band_slices = {f"band_{b:02d}": slice((b - 1) * PCA_BAND_WIDTH, b * PCA_BAND_WIDTH) for b in range(1, PCA_BAND_N_BANDS + 1)}
    band_slices["bands_09_12_concat_128d"] = slice(8 * PCA_BAND_WIDTH, PCA_BAND_TOTAL_PCS)
    band_slices["top384_all_12bands_concat_384d"] = slice(0, PCA_BAND_TOTAL_PCS)

    targets_fit = [y_fit, prev_fit, f_fit, a_fit, r_fit, y_fit_perm, prev_fit_perm, f_fit_perm, a_fit_perm]
    inner_folds = base_f2t["inner_folds"]
    a_op_j = float(base_f2t["a_op_joint"])
    a_op_a = float(base_f2t["a_op_add"])
    a_cov_p = float(base_f2t["a_cov_prev"])
    rand_subsets = _make_random_32d_subsets() if ext_basis is not None else []

    out_modes: dict[str, Any] = {}
    for m_idx, (mode_name, Z_tr_all, Z_ev_all) in enumerate(
        [("raw", pca["Z_tr_raw"], pca["Z_ev_raw"]), ("whitened", pca["Z_tr_white"], pca["Z_ev_white"])]
    ):
        preds_val, preds_vj, preds_va, preds_prev = {}, {}, {}, {}
        preds_prev_cov, preds_prev_shuf = {}, {}
        preds_first, preds_asked, preds_rawcid = {}, {}, {}
        perm_val, perm_prev, perm_first, perm_asked = {}, {}, {}, {}
        Z_ev_by_band = {}
        for b_idx, (bk, sl) in enumerate(band_slices.items()):
            Ztr_b = Z_tr_all[:, sl]
            Zev_b = Z_ev_all[:, sl]
            Z_ev_by_band[bk] = Zev_b
            sb = seed_base + 1000 * m_idx + 20 * b_idx
            p_list, _ = _tune_and_predict_ridge_band_multi(Ztr_b, targets_fit, pids_fit, Zev_b, sb + 1, inner_folds=inner_folds)
            (
                preds_val[bk], preds_prev[bk], preds_first[bk], preds_asked[bk], preds_rawcid[bk],
                perm_val[bk], perm_prev[bk], perm_first[bk], perm_asked[bk],
            ) = p_list
            preds_vj[bk], _ = _tune_and_predict_joint_ridge_primal(Ztr_b, O_j_fit, y_fit, inner_folds, Zev_b, O_j_test, a_op_j)
            preds_va[bk], _ = _tune_and_predict_joint_ridge_primal(Ztr_b, O_a_fit, y_fit, inner_folds, Zev_b, O_a_test, a_op_a)
            preds_prev_cov[bk], _ = _tune_and_predict_joint_ridge_primal(Ztr_b, cov_fit, prev_fit, inner_folds, Zev_b, cov_test, a_cov_p)
            rng_sh = np.random.default_rng(sb + 17)
            p_tr_sh = rng_sh.permutation(n_fit_rows)
            p_te_sh = rng_sh.permutation(n_test_rows)
            preds_prev_shuf[bk], _ = _tune_and_predict_joint_ridge_primal(
                Ztr_b[p_tr_sh], cov_fit, prev_fit, inner_folds, Zev_b[p_te_sh], cov_test, a_cov_p
            )

        rand_vj, rand_pc, rand_ps = [], [], []
        for r_idx, r_cols in enumerate(rand_subsets):
            Ztr_r = Z_tr_all[:, r_cols]
            Zev_r = Z_ev_all[:, r_cols]
            p_rj, _ = _tune_and_predict_joint_ridge_primal(Ztr_r, O_j_fit, y_fit, inner_folds, Zev_r, O_j_test, a_op_j)
            p_rc, _ = _tune_and_predict_joint_ridge_primal(Ztr_r, cov_fit, prev_fit, inner_folds, Zev_r, cov_test, a_cov_p)
            rng_rsh = np.random.default_rng(seed_base + 50000 + 1000 * m_idx + r_idx)
            p_rs, _ = _tune_and_predict_joint_ridge_primal(
                Ztr_r[rng_rsh.permutation(n_fit_rows)], cov_fit, prev_fit, inner_folds,
                Zev_r[rng_rsh.permutation(n_test_rows)], cov_test, a_cov_p,
            )
            rand_vj.append(p_rj)
            rand_pc.append(p_rc)
            rand_ps.append(p_rs)

        sub_out: dict[str, Any] = {}
        for sub_name, sctx in base_f2t["subsets"].items():
            mask = sctx["mask"]
            scored_sub = _score_pca_12band_predictions(
                {k: v[mask] for k, v in preds_val.items()},
                {k: v[mask] for k, v in preds_vj.items()},
                {k: v[mask] for k, v in preds_va.items()},
                {k: v[mask] for k, v in preds_prev.items()},
                {k: v[mask] for k, v in preds_prev_cov.items()},
                {k: v[mask] for k, v in preds_prev_shuf.items()},
                {k: v[mask] for k, v in preds_first.items()},
                {k: v[mask] for k, v in preds_asked.items()},
                {k: v[mask] for k, v in preds_rawcid.items()},
                {k: v[mask] for k, v in perm_val.items()},
                {k: v[mask] for k, v in perm_prev.items()},
                {k: v[mask] for k, v in perm_first.items()},
                {k: v[mask] for k, v in perm_asked.items()},
                {k: v[mask] for k, v in Z_ev_by_band.items()},
                test_meta["is_first_introduced_chain"][mask],
                test_meta["is_asked_chain"][mask],
                test_meta["chain_ids"][mask],
                test_meta["pids"][mask],
                sctx["boot_ctx"],
                sctx["sst_val"],
                sctx["sst_prev"],
                sctx["eval_op_joint"],
                sctx["eval_op_add"],
                sctx["eval_pos_prev"],
                train_mode_val,
                train_mean_round_val,
                train_mode_prev,
                pca["band_var_share_of_total"],
                pca["band_var_share_of_top384"],
                t1c_band_var_total=pca.get("t1c_band_var_share_of_total"),
            )
            if rand_subsets:
                scored_sub["spread_check_20_random_32d"] = _score_spread_check_20_random_32d(
                    [p[mask] for p in rand_vj],
                    [p[mask] for p in rand_pc],
                    [p[mask] for p in rand_ps],
                    scored_sub,
                    sctx["boot_ctx"],
                    sctx["sst_val"],
                    sctx["sst_prev"],
                    sctx["eval_op_joint"],
                    train_mode_val,
                    train_mode_prev,
                )
            sub_out[sub_name] = scored_sub
        out_modes[mode_name] = sub_out

    res_out: dict[str, Any] = {
        "protocol": f"fit_to_test_{basis_tag}_shared_baselines",
        "basis_type": basis_tag,
        "n_train_steps": int(n_fit_rows),
        "n_test_steps": int(n_test_rows),
        "top384_var_share_of_total": round(float(pca["top384_var_share_of_total"]), 6),
        "tail_residual_var_share": round(float(pca["tail_residual_var_share"]), 6),
        "max_pc_std_top384": round(float(pca["max_pc_std_top384"]), 6),
        "min_pc_std_top384": round(float(pca["min_pc_std_top384"]), 6),
        "band_var_share_of_total": [round(float(x), 6) for x in pca["band_var_share_of_total"]],
        "band_var_share_of_top384": [round(float(x), 6) for x in pca["band_var_share_of_top384"]],
        "raw": out_modes["raw"],
        "whitened": out_modes["whitened"],
    }
    if ext_basis is not None:
        res_out["t1c_top384_var_share_of_total"] = round(float(pca["t1c_top384_var_share_of_total"]), 6)
        res_out["t1c_band_var_share_of_total"] = [round(float(x), 6) for x in pca["t1c_band_var_share_of_total"]]
    return res_out


def _run_pca_12band_cv5(
    X: np.ndarray,
    meta: dict[str, Any],
    base_cv: dict[str, Any],
    seed_base: int,
    ext_basis: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Problem-grouped 5-fold CV where 12x32 PCA & whitening are fitted strictly on each outer fold's
    training rows ONLY (or projected onto fixed public-domain general-text `ext_basis`), using the EXACT
    shared CV folds, baselines, shuffled-band controls, and bootstrap draws."""
    y_val = meta["y"]
    y_prev = meta["prev_y"]
    pids = meta["pids"]
    y_first = meta["is_first_introduced_chain"].astype(np.float64)
    y_asked = meta["is_asked_chain"].astype(np.float64)
    y_rawcid = meta["chain_ids"].astype(np.float64)
    O_j = meta["operand_joint_29d"]
    O_a = meta["operand_add_11d"]
    n = len(y_val)
    folds = base_cv["folds"]
    n_folds = int(base_cv["n_folds"])
    basis_tag = "t1c_train_variance_pca" if ext_basis is None else "public_domain_general_text_variance_pca"

    y_val_perm = np.random.default_rng(seed_base + 701).permutation(y_val)
    y_prev_perm = np.random.default_rng(seed_base + 704).permutation(y_prev)
    y_first_perm = _per_problem_flip_binary(meta["is_first_introduced_chain"], pids, seed_base + 702).astype(np.float64)
    y_asked_perm = _per_problem_flip_binary(meta["is_asked_chain"], pids, seed_base + 703).astype(np.float64)

    band_slices = {f"band_{b:02d}": slice((b - 1) * PCA_BAND_WIDTH, b * PCA_BAND_WIDTH) for b in range(1, PCA_BAND_N_BANDS + 1)}
    band_slices["bands_09_12_concat_128d"] = slice(8 * PCA_BAND_WIDTH, PCA_BAND_TOTAL_PCS)
    band_slices["top384_all_12bands_concat_384d"] = slice(0, PCA_BAND_TOTAL_PCS)

    single_names = ("val", "prev", "first", "asked", "rawcid", "perm_val", "perm_prev", "perm_first", "perm_asked")
    single_arrays = [y_val, y_prev, y_first, y_asked, y_rawcid, y_val_perm, y_prev_perm, y_first_perm, y_asked_perm]
    all_t_names = single_names + ("val_plus_op_joint", "val_plus_op_add", "prev_plus_cov", "prev_plus_cov_shuf")
    oof: dict[str, dict[str, dict[str, np.ndarray]]] = {
        m: {t: {bk: np.empty(n, dtype=np.float64) for bk in band_slices} for t in all_t_names}
        for m in ("raw", "whitened")
    }
    Z_oof: dict[str, dict[str, np.ndarray]] = {
        m: {bk: np.empty((n, sl.stop - sl.start), dtype=np.float64) for bk, sl in band_slices.items()}
        for m in ("raw", "whitened")
    }
    rand_subsets = _make_random_32d_subsets() if ext_basis is not None else []
    rand_oof: dict[str, dict[str, list[np.ndarray]]] = {
        m: {t: [np.empty(n, dtype=np.float64) for _ in rand_subsets] for t in ("vj", "pc", "ps")}
        for m in ("raw", "whitened")
    }
    fold_var_tot, fold_var_top, fold_top384_share, fold_tail_share, fold_max_std, fold_min_std = [], [], [], [], [], []
    fold_t1c_var_tot, fold_t1c_top_share = [], []

    for f in range(n_folds):
        tr = folds != f
        va = folds == f
        inf_f = base_cv["inner_folds_by_f"][f]
        a_op_j = float(base_cv["fold_a_op_joint"][f])
        a_op_a = float(base_cv["fold_a_op_add"][f])
        a_cov_p = float(base_cv["fold_a_cov_prev"][f])
        cov_tr, cov_va = base_cv["fold_cov_tr_ev"][f]
        if ext_basis is None:
            pca = _fit_pca_top_k_train_only(X[tr], X[va], n_pcs=PCA_BAND_TOTAL_PCS)
        else:
            pca = _project_onto_external_pca_train_only(X[tr], X[va], ext_basis)
            fold_t1c_var_tot.append(pca["t1c_band_var_share_of_total"])
            fold_t1c_top_share.append(pca["t1c_top384_var_share_of_total"])
        fold_var_tot.append(pca["band_var_share_of_total"])
        fold_var_top.append(pca["band_var_share_of_top384"])
        fold_top384_share.append(pca["top384_var_share_of_total"])
        fold_tail_share.append(pca["tail_residual_var_share"])
        fold_max_std.append(pca["max_pc_std_top384"])
        fold_min_std.append(pca["min_pc_std_top384"])
        t_tr_list = [arr[tr] for arr in single_arrays]
        n_tr_f, n_va_f = int(tr.sum()), int(va.sum())
        for m_idx, (mode_name, Z_tr_all, Z_va_all) in enumerate(
            [("raw", pca["Z_tr_raw"], pca["Z_ev_raw"]), ("whitened", pca["Z_tr_white"], pca["Z_ev_white"])]
        ):
            for b_idx, (bk, sl) in enumerate(band_slices.items()):
                Ztr_b = Z_tr_all[:, sl]
                Zva_b = Z_va_all[:, sl]
                Z_oof[mode_name][bk][va] = Zva_b
                sb = seed_base + 10000 * m_idx + 1000 * f + 20 * b_idx
                p_list, _ = _tune_and_predict_ridge_band_multi(Ztr_b, t_tr_list, pids[tr], Zva_b, sb + 1, inner_folds=inf_f)
                for t_name, p_arr in zip(single_names, p_list):
                    oof[mode_name][t_name][bk][va] = p_arr
                oof[mode_name]["val_plus_op_joint"][bk][va], _ = _tune_and_predict_joint_ridge_primal(
                    Ztr_b, O_j[tr], y_val[tr], inf_f, Zva_b, O_j[va], a_op_j
                )
                oof[mode_name]["val_plus_op_add"][bk][va], _ = _tune_and_predict_joint_ridge_primal(
                    Ztr_b, O_a[tr], y_val[tr], inf_f, Zva_b, O_a[va], a_op_a
                )
                oof[mode_name]["prev_plus_cov"][bk][va], _ = _tune_and_predict_joint_ridge_primal(
                    Ztr_b, cov_tr, y_prev[tr], inf_f, Zva_b, cov_va, a_cov_p
                )
                rng_sh = np.random.default_rng(sb + 17)
                p_tr_sh = rng_sh.permutation(n_tr_f)
                p_va_sh = rng_sh.permutation(n_va_f)
                oof[mode_name]["prev_plus_cov_shuf"][bk][va], _ = _tune_and_predict_joint_ridge_primal(
                    Ztr_b[p_tr_sh], cov_tr, y_prev[tr], inf_f, Zva_b[p_va_sh], cov_va, a_cov_p
                )
            for r_idx, r_cols in enumerate(rand_subsets):
                Ztr_r = Z_tr_all[:, r_cols]
                Zva_r = Z_va_all[:, r_cols]
                rand_oof[mode_name]["vj"][r_idx][va], _ = _tune_and_predict_joint_ridge_primal(
                    Ztr_r, O_j[tr], y_val[tr], inf_f, Zva_r, O_j[va], a_op_j
                )
                rand_oof[mode_name]["pc"][r_idx][va], _ = _tune_and_predict_joint_ridge_primal(
                    Ztr_r, cov_tr, y_prev[tr], inf_f, Zva_r, cov_va, a_cov_p
                )
                rng_rsh = np.random.default_rng(seed_base + 50000 + 10000 * m_idx + 1000 * f + r_idx)
                rand_oof[mode_name]["ps"][r_idx][va], _ = _tune_and_predict_joint_ridge_primal(
                    Ztr_r[rng_rsh.permutation(n_tr_f)], cov_tr, y_prev[tr], inf_f,
                    Zva_r[rng_rsh.permutation(n_va_f)], cov_va, a_cov_p,
                )

    mean_var_tot = np.mean(np.array(fold_var_tot, dtype=np.float64), axis=0).tolist()
    mean_var_top = np.mean(np.array(fold_var_top, dtype=np.float64), axis=0).tolist()
    mean_t1c_var_tot = np.mean(np.array(fold_t1c_var_tot, dtype=np.float64), axis=0).tolist() if fold_t1c_var_tot else None
    vals_u, vals_c = np.unique(np.rint(y_val).astype(np.int64), return_counts=True)
    mode_val = int(vals_u[int(np.argmax(vals_c))])
    mean_round_val = int(np.rint(float(np.mean(y_val))))
    prev_u, prev_c = np.unique(np.rint(y_prev).astype(np.int64), return_counts=True)
    mode_prev = int(prev_u[int(np.argmax(prev_c))])

    out_modes = {}
    for mode_name in ("raw", "whitened"):
        scored_m = _score_pca_12band_predictions(
            oof[mode_name]["val"],
            oof[mode_name]["val_plus_op_joint"],
            oof[mode_name]["val_plus_op_add"],
            oof[mode_name]["prev"],
            oof[mode_name]["prev_plus_cov"],
            oof[mode_name]["prev_plus_cov_shuf"],
            oof[mode_name]["first"],
            oof[mode_name]["asked"],
            oof[mode_name]["rawcid"],
            oof[mode_name]["perm_val"],
            oof[mode_name]["perm_prev"],
            oof[mode_name]["perm_first"],
            oof[mode_name]["perm_asked"],
            Z_oof[mode_name],
            meta["is_first_introduced_chain"],
            meta["is_asked_chain"],
            meta["chain_ids"],
            pids,
            base_cv["boot_ctx"],
            base_cv["sst_val"],
            base_cv["sst_prev"],
            base_cv["eval_op_joint"],
            base_cv["eval_op_add"],
            base_cv["eval_pos_prev"],
            mode_val,
            mean_round_val,
            mode_prev,
            mean_var_tot,
            mean_var_top,
            t1c_band_var_total=mean_t1c_var_tot,
        )
        if rand_subsets:
            scored_m["spread_check_20_random_32d"] = _score_spread_check_20_random_32d(
                rand_oof[mode_name]["vj"],
                rand_oof[mode_name]["pc"],
                rand_oof[mode_name]["ps"],
                scored_m,
                base_cv["boot_ctx"],
                base_cv["sst_val"],
                base_cv["sst_prev"],
                base_cv["eval_op_joint"],
                mode_val,
                mode_prev,
            )
        out_modes[mode_name] = scored_m

    res_out: dict[str, Any] = {
        "protocol": f"5fold_problem_grouped_cv_{basis_tag}_shared_baselines",
        "basis_type": basis_tag,
        "n_steps": int(n),
        "n_problems": int(len(np.unique(pids))),
        "top384_var_share_of_total_mean_across_folds": round(float(np.mean(fold_top384_share)), 6),
        "tail_residual_var_share_mean_across_folds": round(float(np.mean(fold_tail_share)), 6),
        "max_pc_std_top384_mean_across_folds": round(float(np.mean(fold_max_std)), 6),
        "min_pc_std_top384_mean_across_folds": round(float(np.mean(fold_min_std)), 6),
        "band_var_share_of_total_mean_across_folds": [round(float(x), 6) for x in mean_var_tot],
        "band_var_share_of_top384_mean_across_folds": [round(float(x), 6) for x in mean_var_top],
        "raw": out_modes["raw"],
        "whitened": out_modes["whitened"],
    }
    if mean_t1c_var_tot is not None:
        res_out["t1c_top384_var_share_of_total_mean_across_folds"] = round(float(np.mean(fold_t1c_top_share)), 6)
        res_out["t1c_band_var_share_of_total_mean_across_folds"] = [round(float(x), 6) for x in mean_t1c_var_tot]
    return res_out


def _run_cv_probe_with_permuted_control_exact(
    X: np.ndarray,
    y: np.ndarray,
    problem_ids: np.ndarray,
    n_folds: int = 5,
    seed: int = 167700,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Exact spectral-decomposition equivalent of `R1.run_cv_probe_with_permuted_control`
    (identical outer/inner folds, seeds, alpha grid, and float64 Ridge solutions; precomputes
    Gram/eigendecomposition once per inner fold instead of repeating GEMM + solve across alphas)."""
    X64 = np.asarray(X, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    n, d = X64.shape
    folds = R1._make_problem_folds(problem_ids, n_folds=n_folds, seed=seed)
    # Precompute full Gram matrix once when dual path will be used (n <= d)
    G_full = (X64 @ X64.T) if (n <= d) else None

    def _run_one(y_vec: np.ndarray, s_tag: int) -> tuple[dict[str, Any], float]:
        oof = np.empty(len(y_vec), dtype=np.float64)
        chosen: list[float] = []
        for f in range(n_folds):
            tr_mask = folds != f
            va_mask = folds == f
            idx_tr = np.flatnonzero(tr_mask)
            idx_va = np.flatnonzero(va_mask)
            y_tr_f = y_vec[idx_tr]
            inner_folds = R1._make_problem_folds(problem_ids[idx_tr], n_folds=4, seed=s_tag + f)

            in_cache = []
            for inf in range(4):
                itr_rel = inner_folds != inf
                iva_rel = inner_folds == inf
                idx_i = idx_tr[itr_rel]
                idx_v = idx_tr[iva_rel]
                yi = y_tr_f[itr_rel]
                mu_y = float(yi.mean())
                yc_i = yi - mu_y
                if len(idx_i) <= d:
                    if G_full is not None:
                        K_i, K_v, sq_i = _center_gram_tr_ev(G_full[np.ix_(idx_i, idx_i)], G_full[np.ix_(idx_v, idx_i)])
                    else:
                        Xi = X64[idx_i]
                        mu_x = Xi.mean(axis=0, keepdims=True)
                        Xc_i, Xc_v = Xi - mu_x, X64[idx_v] - mu_x
                        sq_i = max(1e-12, float(np.sum(Xc_i * Xc_i) / max(1, len(idx_i))))
                        K_i, K_v = Xc_i @ Xc_i.T, Xc_v @ Xc_i.T
                    ev, U = np.linalg.eigh(K_i)
                    ev = np.maximum(ev, 0.0)
                    in_cache.append((iva_rel, ev, K_v @ U, U.T @ yc_i, mu_y, sq_i))
                else:
                    Xi = X64[idx_i]
                    mu_x = Xi.mean(axis=0, keepdims=True)
                    Xc_i, Xc_v = Xi - mu_x, X64[idx_v] - mu_x
                    sq_i = max(1e-12, float(np.sum(Xc_i * Xc_i) / max(1, len(idx_i))))
                    ev, V = np.linalg.eigh(Xc_i.T @ Xc_i)
                    ev = np.maximum(ev, 0.0)
                    in_cache.append((iva_rel, ev, Xc_v @ V, V.T @ (Xc_i.T @ yc_i), mu_y, sq_i))

            best_a = float(R1.RIDGE_ALPHA_MULT_GRID[0])
            best_mse = float("inf")
            for a_m in R1.RIDGE_ALPHA_MULT_GRID:
                in_oof = np.empty(len(y_tr_f), dtype=np.float64)
                for iva_rel, ev, proj_v, proj_y, mu_y, sq_i in in_cache:
                    lam = max(1e-12, float(a_m) * max(1e-12, sq_i))
                    in_oof[iva_rel] = (proj_v @ (proj_y / (ev + lam))) + mu_y
                mse = float(np.mean((y_tr_f - in_oof) ** 2))
                if mse < best_mse:
                    best_mse, best_a = mse, float(a_m)
            chosen.append(best_a)

            # Outer fold fit & predict
            mu_yf = float(y_tr_f.mean())
            yc_f = y_tr_f - mu_yf
            if len(idx_tr) <= d:
                if G_full is not None:
                    K_f, K_e, sq_f = _center_gram_tr_ev(G_full[np.ix_(idx_tr, idx_tr)], G_full[np.ix_(idx_va, idx_tr)])
                else:
                    Xf = X64[idx_tr]
                    mu_x = Xf.mean(axis=0, keepdims=True)
                    Xc_f, Xc_e = Xf - mu_x, X64[idx_va] - mu_x
                    sq_f = max(1e-12, float(np.sum(Xc_f * Xc_f) / max(1, len(idx_tr))))
                    K_f, K_e = Xc_f @ Xc_f.T, Xc_e @ Xc_f.T
                lam_f = max(1e-12, float(best_a) * max(1e-12, sq_f))
                M = K_f.copy()
                M[np.arange(len(idx_tr)), np.arange(len(idx_tr))] += lam_f
                oof[idx_va] = (K_e @ np.linalg.solve(M, yc_f)) + mu_yf
            else:
                Xf = X64[idx_tr]
                mu_x = Xf.mean(axis=0, keepdims=True)
                Xc_f, Xc_e = Xf - mu_x, X64[idx_va] - mu_x
                sq_f = max(1e-12, float(np.sum(Xc_f * Xc_f) / max(1, len(idx_tr))))
                lam_f = max(1e-12, float(best_a) * max(1e-12, sq_f))
                Gf = Xc_f.T @ Xc_f
                Gf[np.arange(d), np.arange(d)] += lam_f
                oof[idx_va] = (Xc_e @ np.linalg.solve(Gf, Xc_f.T @ yc_f)) + mu_yf

        return R1._score_scalar_predictions(y_vec, oof, problem_ids, n_boot=n_boot, seed=s_tag + 99), float(np.median(chosen))

    true_stats, med_a_t = _run_one(y64, seed + 1)
    y_perm = np.random.default_rng(seed + 777).permutation(y64)
    perm_stats, med_a_p = _run_one(y_perm, seed + 2)
    return {
        "true_label": {**true_stats, "median_cv_alpha_mult": med_a_t},
        "permuted_label_control": {**perm_stats, "median_cv_alpha_mult": med_a_p},
        "r2_gap_true_minus_perm": round(true_stats["r2"] - perm_stats["r2"], 5),
    }


def _probe_with_within_sign(
    X: np.ndarray,
    y: np.ndarray,
    pids: np.ndarray,
    seed_base: int,
    include_within_sign: bool = True,
) -> dict[str, Any]:
    """Run problem-grouped 5-fold CV linear probe + permuted control on all steps, and (optionally)
    separately on leak-free constant-sign subsets (`val >= 0` and `val < 0`)."""
    res: dict[str, Any] = {
        "all_steps": _run_cv_probe_with_permuted_control_exact(X, y, pids, n_folds=5, seed=seed_base),
    }
    if include_within_sign:
        m_pos = y >= 0.0
        m_neg = y < 0.0
        res["within_sign_nonneg_only"] = (
            _run_cv_probe_with_permuted_control_exact(X[m_pos], y[m_pos], pids[m_pos], n_folds=5, seed=seed_base + 31)
            if int(m_pos.sum()) >= 40
            else None
        )
        res["within_sign_neg_only"] = (
            _run_cv_probe_with_permuted_control_exact(X[m_neg], y[m_neg], pids[m_neg], n_folds=5, seed=seed_base + 67)
            if int(m_neg.sum()) >= 40
            else None
        )
    return res


def _save_preval_npz(
    path: Path,
    r0_pack_sha: str,
    model_hf_id: str,
    rev_sha: str,
    layers_saved: tuple[int, ...],
    acts: dict[str, dict[str, dict[int, np.ndarray]]],
    logit_lens: dict[str, Any],
) -> str:
    arrays: dict[str, Any] = {
        "r0_pack_sha": np.array(r0_pack_sha),
        "model_hf_id": np.array(model_hf_id),
        "rev_sha": np.array(rev_sha),
        "layers_saved": np.array(layers_saved, dtype=np.int32),
        "logit_lens_json": np.array(json.dumps(logit_lens)),
    }
    for sp_name, pos_d in acts.items():
        for pname, layer_d in pos_d.items():
            for li, arr in layer_d.items():
                arrays[f"{sp_name}_{pname}_L{li}"] = arr.astype(np.float16)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    return _sha256_file(path)


def _load_preval_npz(
    path: Path, expected_r0_pack_sha: str, expected_layers: tuple[int, ...], split_names: tuple[str, ...]
) -> tuple[str, dict[str, dict[str, dict[int, np.ndarray]]], dict[str, Any], str]:
    sha = _sha256_file(path)
    with np.load(path, allow_pickle=False) as z:
        assert str(z["r0_pack_sha"].item()) == expected_r0_pack_sha, "R0 pack SHA mismatch with pre-captured NPZ!"
        rev_sha = str(z["rev_sha"].item())
        ll = json.loads(str(z["logit_lens_json"].item()))
        acts: dict[str, dict[str, dict[int, np.ndarray]]] = {}
        for sp_name in split_names:
            acts[sp_name] = {
                pname: {li: z[f"{sp_name}_{pname}_L{li}"] for li in expected_layers}
                for pname in POS_NAMES
            }
    return rev_sha, acts, ll, sha


def _summarize_final_layer_task_accuracy(ll_dict: dict[str, Any], model_tag: str) -> dict[str, Any]:
    """Extract the model's OWN final-layer next-token accuracy on each step's digit/value from the
    exact output logits already computed during the logit-lens pass (zero extra forward passes)."""
    out: dict[str, Any] = {
        "model": model_tag,
        "tokenization_note": (
            "In Gemma-4 SentencePiece, `eq_tok` (' =') is followed by ' ' (val >= 0) or ' -' (val < 0), "
            "and the first numeral token '0'..'9' is predicted at `pv_digit_tok` (eq_tok + 1). "
            "Accordingly we report: (1) `eq_tok_sign_token_top1` (literal next token at eq_tok), "
            "(2) `eq_tok_restricted_digit_0_9_top1` (10-way argmax over '0'..'9' directly at eq_tok, chance=0.10), "
            "(3) `pv_char_first_token_top1` (full-vocab top-1 of value's first char), "
            "(4) `pv_digit_first_numeral_top1` (full-vocab top-1 of first numeral '0'..'9'), and "
            "(5) `full_value_span_top1` (exact full integer span, teacher-forced)."
        ),
        "splits": {},
    }
    for sp_name, sp_ll in ll_dict.items():
        final_row = sp_ll["per_layer"][-1]
        assert int(final_row["layer"]) == int(sp_ll["n_layers_total"]) - 1, (
            f"Expected final layer {sp_ll['n_layers_total'] - 1}, got {final_row['layer']}"
        )
        out["splits"][sp_name] = {
            "final_layer": int(final_row["layer"]),
            "n_steps": int(sp_ll["n_steps"]),
            "n_nonneg_steps": int(sp_ll["n_nonneg_steps"]),
            "n_neg_steps": int(sp_ll["n_neg_steps"]),
            "eq_tok_sign_token_top1": final_row["eq_tok_sign_token_top1"],
            "eq_tok_restricted_digit_0_9_top1": final_row["eq_tok_restricted_digit_0_9_top1"],
            "pv_char_first_token_top1": final_row["pv_char_first_token_top1"],
            "pv_digit_first_numeral_top1": final_row["pv_digit_first_numeral_top1"],
            "pv_digit_nonneg_top1": final_row["pv_digit_nonneg_top1"],
            "pv_digit_neg_top1": final_row["pv_digit_neg_top1"],
            "full_value_span_top1": final_row["full_value_span_top1"],
            "by_length": final_row["by_length"],
        }
    return out


def _summarize_first_passing_depth(
    ctrl_model: dict[str, Any],
    ordered_specs: list[tuple[str, float, int, Any]],
    model_tag: str,
) -> dict[str, Any]:
    """Report the exact depth ladder and the earliest depth at which the model's `eq_tok` state
    first passes the revised main reading (`[states + operand] - operand` on running_val, 95% CI > 0)
    and referenced-variable recall (`[states + op + pos] - [SHUFFLED(states) + op + pos]`, 95% CI > 0)."""
    out: dict[str, Any] = {"model": model_tag, "protocols": {}}
    for proto_name, proto_key, sub_key in (
        ("fit_5fold_cv", "fit_5fold_cv", None),
        ("test_5fold_cv", "test_5fold_cv", None),
        ("fit_to_test_all", "fit_to_test", "test_all"),
    ):
        rows = []
        first_val_depth = None
        first_val_layer = None
        first_prev_depth = None
        first_prev_layer = None
        earlier_pending_before_val = False
        earlier_pending_before_prev = False
        any_pending_so_far = False
        eval_depths, pend_depths = [], []
        for d_tag, d_pct, l_idx, blk in ordered_specs:
            if isinstance(blk, dict) and isinstance(blk.get(proto_key), dict):
                ev = blk[proto_key] if sub_key is None else blk[proto_key][sub_key]
                chk = ev["single_model_reading_check"]["revised_locked_reading_2026_12_03_1237pt"]
                c_val = ev["running_val_states_plus_operand_vs_operand_joint_29d"]
                c_prv = ev["prev_val_states_plus_op_pos_vs_shuffled_states_primary"]
                p_val = bool(chk["meets_single_model_carries_running_value_r2"])
                p_prv = bool(chk["prev_val_beats_shuffled_states_r2_ci95"])
                eval_depths.append(d_tag)
                if p_val and first_val_depth is None:
                    first_val_depth, first_val_layer = d_tag, int(l_idx)
                    earlier_pending_before_val = any_pending_so_far
                if p_prv and first_prev_depth is None:
                    first_prev_depth, first_prev_layer = d_tag, int(l_idx)
                    earlier_pending_before_prev = any_pending_so_far
                rows.append({
                    "depth_tag": d_tag,
                    "depth_pct": round(float(d_pct), 2),
                    "layer": int(l_idx),
                    "evaluated": True,
                    "delta_val_vs_op_r2": c_val["delta_r2"],
                    "delta_val_vs_op_r2_ci95": c_val["delta_r2_ci95"],
                    "passes_main_reading_val_r2": p_val,
                    "delta_prev_vs_shuf_r2": c_prv["delta_r2"],
                    "delta_prev_vs_shuf_r2_ci95": c_prv["delta_r2_ci95"],
                    "passes_prev_recall_shuf_r2": p_prv,
                })
            else:
                any_pending_so_far = True
                pend_depths.append(d_tag)
                rows.append({
                    "depth_tag": d_tag,
                    "depth_pct": round(float(d_pct), 2),
                    "layer": int(l_idx),
                    "evaluated": False,
                    "status": "PENDING_NEXT_G4_SESSION_FULL_G4_MODE",
                })
        out["protocols"][proto_name] = {
            "first_depth_passing_main_reading": first_val_depth if first_val_depth is not None else "NONE_OF_EVALUATED_DEPTHS",
            "first_layer_passing_main_reading": first_val_layer,
            "earlier_depths_pending_g4_before_first_val_pass": bool(earlier_pending_before_val),
            "first_depth_passing_prev_val_recall": first_prev_depth if first_prev_depth is not None else "NONE_OF_EVALUATED_DEPTHS",
            "first_layer_passing_prev_val_recall": first_prev_layer,
            "earlier_depths_pending_g4_before_first_prev_pass": bool(earlier_pending_before_prev),
            "evaluated_depths": eval_depths,
            "pending_depths": pend_depths,
            "by_depth_ascending": rows,
        }
    return out


def _self_test() -> None:
    rng = np.random.default_rng(167991)
    # 1) Verify eval layer builder includes every 2nd layer, final layer, and all band/grid layers
    e4b_ll = _eval_layers_for_model(42, R1.STUDENT_ALL_LAYERS)
    t31b_ll = _eval_layers_for_model(60, R0.TEACHER_ALL_LAYERS)
    assert set(R1.STUDENT_ALL_LAYERS).issubset(set(e4b_ll)) and 41 in e4b_ll
    assert set(R0.TEACHER_ALL_LAYERS).issubset(set(t31b_ll)) and 59 in t31b_ll

    # 2) Verify band-only CKA + within-sign probe on synthetic signed targets
    n_probs, spp = 60, 4
    n = n_probs * spp
    pids = np.repeat(np.arange(n_probs, dtype=np.int32), spp)
    Z = rng.normal(size=(n, 6))
    y = np.rint(12.0 * Z[:, 0] - 5.0 * Z[:, 1]).astype(np.float64)
    A, _ = np.linalg.qr(rng.normal(size=(24, 6)))
    B, _ = np.linalg.qr(rng.normal(size=(32, 6)))
    e4b_d = {li: (Z @ A.T + rng.normal(scale=0.05, size=(n, 24))).astype(np.float16) for li in R1.STUDENT_BAND_157}
    t31b_d = {li: (Z @ B.T + rng.normal(scale=0.05, size=(n, 32))).astype(np.float16) for li in R0.TEACHER_BAND_157}
    ck = _compute_band_only_cka(e4b_d, t31b_d, seed=167992)
    assert ck["band_e4b_L14_19_vs_t31b_L29_33"]["concat_band_cka"] > 0.95
    assert ck["band_e4b_L14_19_vs_t31b_L29_33"]["concat_band_permuted_null_cka"] < 0.25
    pr = _probe_with_within_sign(e4b_d[16].astype(np.float32), y, pids, seed_base=167993, include_within_sign=True)
    assert pr["all_steps"]["true_label"]["r2"] > 0.90
    assert pr["all_steps"]["permuted_label_control"]["r2"] < 0.10
    assert pr["within_sign_nonneg_only"]["true_label"]["r2"] > 0.80
    assert pr["within_sign_neg_only"]["true_label"]["r2"] > 0.80

    # 3) Verify Gram-centering & primal==dual exact parity for two-penalty joint Ridge (both wide & tall)
    X_pd_tr = rng.normal(size=(120, 180))
    X_pd_ev = rng.normal(size=(35, 180))
    O_pd_tr = rng.normal(size=(120, 18))
    O_pd_ev = rng.normal(size=(35, 18))
    y_pd_tr = rng.normal(size=120)
    KS_c, KS_ev_c, sqS_c = _center_gram_tr_ev(X_pd_tr @ X_pd_tr.T, X_pd_ev @ X_pd_tr.T)
    X_pd_mu = X_pd_tr.mean(axis=0, keepdims=True)
    assert float(np.max(np.abs(KS_c - (X_pd_tr - X_pd_mu) @ (X_pd_tr - X_pd_mu).T))) < 1e-10
    KO_c, KO_ev_c, sqO_c = _center_gram_tr_ev(O_pd_tr @ O_pd_tr.T, O_pd_ev @ O_pd_tr.T)
    for a_test in (1e-4, 1.0, float("inf")):
        p_primal = _joint_ridge_primal_fit_predict_exact(X_pd_tr, O_pd_tr, y_pd_tr, X_pd_ev, O_pd_ev, a_test, 0.1)
        p_dual = _joint_ridge_dual_fit_predict_from_centered_grams(KS_c, KS_ev_c, sqS_c, KO_c, KO_ev_c, sqO_c, y_pd_tr, a_test, 0.1)
        assert float(np.max(np.abs(p_primal - p_dual))) < 1e-9, f"Primal/dual mismatch at a_S={a_test}"
    X_tall_tr, X_tall_ev = rng.normal(size=(180, 40)), rng.normal(size=(30, 40))
    O_tall_tr, O_tall_ev = rng.normal(size=(180, 18)), rng.normal(size=(30, 18))
    y_tall_tr = rng.normal(size=180)
    KSt, KSte, sqSt = _center_gram_tr_ev(X_tall_tr @ X_tall_tr.T, X_tall_ev @ X_tall_tr.T)
    KOt, KOte, sqOt = _center_gram_tr_ev(O_tall_tr @ O_tall_tr.T, O_tall_ev @ O_tall_tr.T)
    assert float(np.max(np.abs(
        _joint_ridge_primal_fit_predict_exact(X_tall_tr, O_tall_tr, y_tall_tr, X_tall_ev, O_tall_ev, 0.5, 0.1)
        - _joint_ridge_dual_fit_predict_from_centered_grams(KSt, KSte, sqSt, KOt, KOte, sqOt, y_tall_tr, 0.5, 0.1)
    ))) < 1e-9

    # 4) Verify Gram/cov PCA parity & batched multi-target Ridge parity
    X_wide_tr, X_wide_ev = rng.normal(size=(410, 600)), rng.normal(size=(20, 600))
    p_wide = _fit_pca_top_k_train_only(X_wide_tr, X_wide_ev, n_pcs=PCA_BAND_TOTAL_PCS)
    Xc_w = X_wide_tr - X_wide_tr.mean(axis=0, keepdims=True)
    _, sv_w, _ = np.linalg.svd(Xc_w, full_matrices=False)
    assert abs(p_wide["top384_var_share_of_total"] - float(np.sum(sv_w[:PCA_BAND_TOTAL_PCS] ** 2)) / float(np.sum(sv_w ** 2))) < 1e-10

    n_p_tr, n_p_te, spp_b = 600, 150, 4  # 2,400 train rows, 600 test rows
    n_tr_b, n_te_b, d_syn = n_p_tr * spp_b, n_p_te * spp_b, 400
    pids_tr_b = np.repeat(np.arange(n_p_tr, dtype=np.int32), spp_b)
    pids_te_b = np.repeat(np.arange(n_p_te, dtype=np.int32), spp_b)
    first_tr = np.tile(np.array([1, 1, 0, 0], dtype=np.int32), n_p_tr)
    first_te = np.tile(np.array([1, 1, 0, 0], dtype=np.int32), n_p_te)
    asked_tr = np.tile(np.array([0, 1, 0, 1], dtype=np.int32), n_p_tr)
    asked_te = np.tile(np.array([0, 1, 0, 1], dtype=np.int32), n_p_te)
    raw_tr = _per_problem_flip_binary(first_tr, pids_tr_b, 167994)
    raw_te = _per_problem_flip_binary(first_te, pids_te_b, 167995)

    band_tiers = np.geomspace(100.0, 0.25, PCA_BAND_N_BANDS)
    sigmas = np.concatenate([np.repeat(band_tiers, PCA_BAND_WIDTH), np.full(d_syn - PCA_BAND_TOTAL_PCS, 0.02)])
    U_tr = rng.normal(size=(n_tr_b, d_syn))
    U_te = rng.normal(size=(n_te_b, d_syn))
    Q_rot, _ = np.linalg.qr(rng.normal(size=(d_syn, d_syn)))

    p_multi, a_multi = _tune_and_predict_ridge_band_multi(
        U_tr[:300, :32], [3.0 * U_tr[:300, 0] - 2.0 * U_tr[:300, 5], (U_tr[:300, 2] > 0.0).astype(np.float64)],
        pids_tr_b[:300], U_te[:80, :32], seed=167999,
    )
    assert float(np.max(np.abs(p_multi[0] - R1._ridge_scalar_fit_predict(U_tr[:300, :32], 3.0 * U_tr[:300, 0] - 2.0 * U_tr[:300, 5], U_te[:80, :32], a_multi[0])))) < 1e-11
    assert float(np.max(np.abs(p_multi[1] - R1._ridge_scalar_fit_predict(U_tr[:300, :32], (U_tr[:300, 2] > 0.0).astype(np.float64), U_te[:80, :32], a_multi[1])))) < 1e-11

    def _encode_operands_and_pos(sd_arr: np.ndarray, n_probs_loc: int):
        n_rows = len(sd_arr)
        o_add = np.zeros((n_rows, 11), dtype=np.float64)
        o_j = np.zeros((n_rows, 29), dtype=np.float64)
        for i in range(n_rows):
            sd_i = int(sd_arr[i])
            assert sd_i != 0 and -9 <= sd_i <= 9
            s_i = 0 if sd_i > 0 else 1
            d_i = abs(sd_i) - 1
            o_add[i, s_i] = 1.0
            o_add[i, 2 + d_i] = 1.0
            o_j[i, :11] = o_add[i]
            o_j[i, 11 + (0 if sd_i > 0 else 9) + d_i] = 1.0
        pos_f = np.column_stack([
            np.tile(np.array([1.0, 1.0, 2.0, 2.0]), n_probs_loc),
            np.tile(np.array([0.0, 1.0, 2.0, 3.0]), n_probs_loc),
            np.full(n_rows, 3.0),
        ])
        return o_j, o_add, pos_f

    def _sample_bounded_0_9_sd_given_prev(prev_arr: np.ndarray) -> np.ndarray:
        """Sample valid non-zero signed operand in [-9..9] such that prev_val + sd in [0..9].
        Creates strong bounded-value operand-to-prev_val correlation (r ~ -0.70, r^2 ~ 0.50)."""
        out_sd = np.empty(len(prev_arr), dtype=np.float64)
        for i, pv in enumerate(prev_arr):
            pv_i = int(pv)
            cands = [v - pv_i for v in range(10) if v != pv_i]
            out_sd[i] = float(cands[int(rng.integers(0, len(cands)))])
        return out_sd

    def _make_meta(
        y_a: np.ndarray,
        prev_a: np.ndarray,
        sd_a: np.ndarray,
        pids_a: np.ndarray,
        n_probs_loc: int,
        f_a: np.ndarray,
        a_a: np.ndarray,
        r_a: np.ndarray,
        recent3_a: list[tuple[int | None, int | None, int | None]] | None = None,
    ) -> dict[str, Any]:
        oj, oa, pf = _encode_operands_and_pos(sd_a, n_probs_loc)
        if recent3_a is None:
            # Independent synthetic recent-3 written values (every 4th row missing slot 3, mirroring line 0)
            r1 = rng.integers(0, 10, size=len(y_a))
            r2 = rng.integers(0, 10, size=len(y_a))
            r3 = rng.integers(0, 10, size=len(y_a))
            recent3_a = [
                (int(r1[i]), int(r2[i]), None if (i % 4 == 0) else int(r3[i]))
                for i in range(len(y_a))
            ]
        return {
            "y": y_a, "prev_y": prev_a, "operand_joint_29d": oj, "operand_add_11d": oa, "pos_feats": pf,
            "recent3_raw": recent3_a,
            "pids": pids_a, "lengths": np.full(len(y_a), 3, dtype=np.int32),
            "is_first_introduced_chain": f_a, "is_asked_chain": a_a, "chain_ids": r_a,
        }

    # =========================================================================
    # FOUR REQUIRED PRE-RUN SELF-TESTS (Author's Replies 12:37 PT & 12:41 PT):
    #   Test 1: pure noise (nothing passes)
    #   Test 2: planted previous value only (recall check passes; running_val check does not)
    #   Test 3: planted value + previous value (both pass; raw, whitened, f2t, cv5, & external GT basis)
    #   Test 4: strong operand-only band on bounded 0..9 values (old & pos-only fire; revised NOTHING passes!)
    # =========================================================================

    # --- SELF-TEST 1: PURE NOISE (bounded 0..9 labels, zero signal in X -> NOTHING PASSES) ---
    prev1_tr = rng.integers(0, 10, size=n_tr_b).astype(np.float64)
    prev1_te = rng.integers(0, 10, size=n_te_b).astype(np.float64)
    sd1_tr = _sample_bounded_0_9_sd_given_prev(prev1_tr)
    sd1_te = _sample_bounded_0_9_sd_given_prev(prev1_te)
    X1_tr = (U_tr * sigmas[None, :]) @ Q_rot.T
    X1_te = (U_te * sigmas[None, :]) @ Q_rot.T
    m1_tr = _make_meta(prev1_tr + sd1_tr, prev1_tr, sd1_tr, pids_tr_b, n_p_tr, first_tr, asked_tr, raw_tr)
    m1_te = _make_meta(prev1_te + sd1_te, prev1_te, sd1_te, pids_te_b, n_p_te, first_te, asked_te, raw_te)
    base1 = _compute_shared_baselines_fit_to_test(m1_tr, m1_te, cv_seed=167910, boot_seed=167920, n_boot=300)
    main1 = _run_main_eq_tok_controls_fit_to_test(X1_tr, m1_tr, X1_te, m1_te, base1, perm_seed=167930)["test_all"]
    res1 = _run_pca_12band_fit_to_test(X1_tr, m1_tr, X1_te, m1_te, base1, seed_base=167940)
    m1_chk = main1["single_model_reading_check"]["revised_locked_reading_2026_12_03_1237pt"]
    assert m1_chk["beats_operand_joint_29d_r2_ci95"] is False, f"Test 1 pure noise main val passed: {main1['running_val_states_plus_operand_vs_operand_joint_29d']}"
    assert m1_chk["prev_val_beats_shuffled_states_r2_ci95"] is False, f"Test 1 pure noise main recall passed: {main1['prev_val_states_plus_op_pos_vs_shuffled_states_primary']}"
    for sm in ("raw", "whitened"):
        r1_rev = res1[sm]["test_all"]["referee_reading_check"]["revised_locked_reading_2026_12_03_1237pt"]
        assert r1_rev["cond_a_adds_to_operand_joint_29d_r2_ci95"] is False, f"Test 1 pure noise bands {sm} cond_a passed"
        assert r1_rev["cond_b_prev_beats_baseline_r2_ci95"] is False, f"Test 1 pure noise bands {sm} cond_b passed"
        assert r1_rev["meets_single_model_criterion_r2_mean_of_bands_9_12"] is False
        assert r1_rev["meets_single_model_criterion_r2_concat_128d"] is False

    # --- SELF-TEST 2: PLANTED PREVIOUS VALUE ONLY (recall passes; running_val decoupled -> val fails) ---
    prev2_tr = np.clip(np.rint(4.5 + 2.2 * U_tr[:, 290] + 0.6 * U_tr[:, 0]), 0.0, 9.0)
    prev2_te = np.clip(np.rint(4.5 + 2.2 * U_te[:, 290] + 0.6 * U_te[:, 0]), 0.0, 9.0)
    sd2_tr = _sample_bounded_0_9_sd_given_prev(prev2_tr)
    sd2_te = _sample_bounded_0_9_sd_given_prev(prev2_te)
    # Decouple running_val from prev_val (independent noise + operand) so X knows prev_val ONLY
    val2_tr = np.rint(rng.normal(scale=3.0, size=n_tr_b)) + sd2_tr
    val2_te = np.rint(rng.normal(scale=3.0, size=n_te_b)) + sd2_te
    m2_tr = _make_meta(val2_tr, prev2_tr, sd2_tr, pids_tr_b, n_p_tr, first_tr, asked_tr, raw_tr)
    m2_te = _make_meta(val2_te, prev2_te, sd2_te, pids_te_b, n_p_te, first_te, asked_te, raw_te)
    base2 = _compute_shared_baselines_fit_to_test(m2_tr, m2_te, cv_seed=167911, boot_seed=167921, n_boot=300)
    main2 = _run_main_eq_tok_controls_fit_to_test(X1_tr, m2_tr, X1_te, m2_te, base2, perm_seed=167931)["test_all"]
    res2 = _run_pca_12band_fit_to_test(X1_tr, m2_tr, X1_te, m2_te, base2, seed_base=167941)
    m2_chk = main2["single_model_reading_check"]["revised_locked_reading_2026_12_03_1237pt"]
    assert m2_chk["prev_val_beats_shuffled_states_r2_ci95"] is True, "Test 2 planted prev_val main recall failed!"
    assert m2_chk["beats_operand_joint_29d_r2_ci95"] is False, "Test 2 decoupled running_val main unexpectedly passed!"
    for sm in ("raw", "whitened"):
        r2_rev = res2[sm]["test_all"]["referee_reading_check"]["revised_locked_reading_2026_12_03_1237pt"]
        assert r2_rev["cond_b_prev_beats_baseline_r2_ci95"] is True, f"Test 2 bands {sm} recall cond_b failed"
        assert r2_rev["cond_c_quiet_ge_half_band01_on_prev_r2"] is True, f"Test 2 bands {sm} recall cond_c failed"
        assert r2_rev["cond_a_adds_to_operand_joint_29d_r2_ci95"] is False, f"Test 2 bands {sm} decoupled cond_a unexpectedly passed"
        assert r2_rev["meets_single_model_criterion_r2_mean_of_bands_9_12"] is False
    t2_b10_dprev = res2["raw"]["test_all"]["bands"]["band_10"]["referenced_var_prev_val_vs_shuffled_band_primary"]["delta_r2"]
    assert t2_b10_dprev > 0.30, f"Expected Test 2 band_10 delta_prev > 0.30, got {t2_b10_dprev}"

    # --- SELF-TEST 3: PLANTED VALUE + PREVIOUS VALUE (BOTH PASS: raw, whitened, f2t, cv5, & external GT basis) ---
    prev3_tr = np.clip(np.rint(4.5 + 2.2 * U_tr[:, 290] + 0.6 * U_tr[:, 0]), 0.0, 9.0)
    prev3_te = np.clip(np.rint(4.5 + 2.2 * U_te[:, 290] + 0.6 * U_te[:, 0]), 0.0, 9.0)
    sd3_tr = _sample_bounded_0_9_sd_given_prev(prev3_tr)
    sd3_te = _sample_bounded_0_9_sd_given_prev(prev3_te)
    val3_tr = prev3_tr + sd3_tr
    val3_te = prev3_te + sd3_te
    U3_tr, U3_te = U_tr.copy(), U_te.copy()
    U3_tr[:, 291] = (val3_tr - 4.5) / 2.5 + rng.normal(scale=0.15, size=n_tr_b)
    U3_te[:, 291] = (val3_te - 4.5) / 2.5 + rng.normal(scale=0.15, size=n_te_b)
    U3_tr[:, 325] = (2.0 * first_tr - 1.0) * 1.4 + rng.normal(scale=0.2, size=n_tr_b)
    U3_te[:, 325] = (2.0 * first_te - 1.0) * 1.4 + rng.normal(scale=0.2, size=n_te_b)
    X3_tr = (U3_tr * sigmas[None, :]) @ Q_rot.T
    X3_te = (U3_te * sigmas[None, :]) @ Q_rot.T
    m3_tr = _make_meta(val3_tr, prev3_tr, sd3_tr, pids_tr_b, n_p_tr, first_tr, asked_tr, raw_tr)
    m3_te = _make_meta(val3_te, prev3_te, sd3_te, pids_te_b, n_p_te, first_te, asked_te, raw_te)
    base3_f2t = _compute_shared_baselines_fit_to_test(m3_tr, m3_te, cv_seed=167912, boot_seed=167922, n_boot=300)
    base3_cv = _compute_shared_baselines_cv5(m3_tr, cv_seed=167912, boot_seed=167923, n_folds=5, n_boot=200)
    main3 = _run_main_eq_tok_controls_fit_to_test(X3_tr, m3_tr, X3_te, m3_te, base3_f2t, perm_seed=167932)["test_all"]
    m3_chk = main3["single_model_reading_check"]["revised_locked_reading_2026_12_03_1237pt"]
    assert m3_chk["beats_operand_joint_29d_r2_ci95"] is True
    assert m3_chk["prev_val_beats_shuffled_states_r2_ci95"] is True
    res3 = _run_pca_12band_fit_to_test(X3_tr, m3_tr, X3_te, m3_te, base3_f2t, seed_base=167942)
    b10_dval = res3["raw"]["test_all"]["bands"]["band_10"]["fast_state_step_value_plus_operand_vs_operand_joint_29d"]["delta_r2"]
    b10_dprev = res3["raw"]["test_all"]["bands"]["band_10"]["referenced_var_prev_val_vs_shuffled_band_primary"]["delta_r2"]
    b11_facc = res3["raw"]["test_all"]["bands"]["band_11"]["slow_context_chain_first_introduced"]["acc"]
    b11_rawcid = res3["raw"]["test_all"]["bands"]["band_11"]["sanity_raw_generator_chain_id_unidentifiable"]["acc"]
    assert b10_dval > 0.20 and b10_dprev > 0.35 and b11_facc > 0.85 and 0.35 <= b11_rawcid <= 0.65
    assert res3["raw"]["test_all"]["referee_reading_check"]["revised_locked_reading_2026_12_03_1237pt"]["meets_single_model_criterion_r2_mean_of_bands_9_12"] is True
    assert res3["raw"]["test_all"]["referee_reading_check"]["revised_locked_reading_2026_12_03_1237pt"]["meets_single_model_criterion_r2_concat_128d"] is True
    assert res3["whitened"]["test_all"]["referee_reading_check"]["revised_locked_reading_2026_12_03_1237pt"]["meets_single_model_criterion_r2_mean_of_bands_9_12"] is True
    res3_cv = _run_pca_12band_cv5(X3_tr, m3_tr, base3_cv, seed_base=167943)
    assert res3_cv["raw"]["referee_reading_check"]["revised_locked_reading_2026_12_03_1237pt"]["meets_single_model_criterion_r2_mean_of_bands_9_12"] is True
    # Also verify external general-text PCA basis path + 20-random-32D spread check (BOTH branches:
    # "quiet directions are special" vs "spread") end-to-end!
    X_gt_syn = (rng.normal(size=(1500, d_syn)) * sigmas[None, :]) @ Q_rot.T
    gt_basis_syn = _fit_general_text_pca_basis(X_gt_syn, n_pcs=PCA_BAND_TOTAL_PCS)
    res3_gt = _run_pca_12band_fit_to_test(X3_tr, m3_tr, X3_te, m3_te, base3_f2t, seed_base=167944, ext_basis=gt_basis_syn)
    assert res3_gt["basis_type"] == "public_domain_general_text_variance_pca"
    assert res3_gt["raw"]["test_all"]["referee_reading_check"]["revised_locked_reading_2026_12_03_1237pt"]["meets_single_model_criterion_r2_mean_of_bands_9_12"] is True
    assert "spread_check_20_random_32d" in res3_gt["raw"]["test_all"]
    assert res3_gt["raw"]["test_all"]["spread_check_20_random_32d"]["n_random_subsets"] == SPREAD_N_RANDOM_SUBSETS

    # Spread-check branch A ("quiet directions are special"): fresh noise + signal planted ONLY in quiet bands (9..12)
    U_qspec_tr = rng.normal(size=(n_tr_b, d_syn))
    U_qspec_te = rng.normal(size=(n_te_b, d_syn))
    for qb_pc in (260, 292, 324, 356):
        U_qspec_tr[:, qb_pc] = (prev3_tr - 4.5) / 2.5 + rng.normal(scale=0.35, size=n_tr_b)
        U_qspec_te[:, qb_pc] = (prev3_te - 4.5) / 2.5 + rng.normal(scale=0.35, size=n_te_b)
        U_qspec_tr[:, qb_pc + 1] = (val3_tr - 4.5) / 2.5 + rng.normal(scale=0.35, size=n_tr_b)
        U_qspec_te[:, qb_pc + 1] = (val3_te - 4.5) / 2.5 + rng.normal(scale=0.35, size=n_te_b)
    X_qspec_tr = (U_qspec_tr * sigmas[None, :]) @ Q_rot.T
    X_qspec_te = (U_qspec_te * sigmas[None, :]) @ Q_rot.T
    res_qspec = _run_pca_12band_fit_to_test(X_qspec_tr, m3_tr, X_qspec_te, m3_te, base3_f2t, seed_base=167948, ext_basis=gt_basis_syn)
    sc_qspec = res_qspec["raw"]["test_all"]["spread_check_20_random_32d"]["locked_spread_interpretation_2026_12_03_1308pt"]
    assert sc_qspec["overall_label"] == "quiet directions are special", f"Expected quiet-special, got {sc_qspec}"

    # Spread-check branch B ("spread"): fresh noise + signal spread isotropically across ALL 384 PCs (zero quiet concentration)
    U_spr_tr = rng.normal(size=(n_tr_b, d_syn))
    U_spr_te = rng.normal(size=(n_te_b, d_syn))
    w_spr_p = rng.normal(size=PCA_BAND_TOTAL_PCS)
    w_spr_p = w_spr_p / np.linalg.norm(w_spr_p) * 3.5
    w_spr_v = rng.normal(size=PCA_BAND_TOTAL_PCS)
    w_spr_v = w_spr_v / np.linalg.norm(w_spr_v) * 3.5
    U_spr_tr[:, :PCA_BAND_TOTAL_PCS] += ((prev3_tr - 4.5) / 2.5)[:, None] * w_spr_p[None, :] + ((val3_tr - 4.5) / 2.5)[:, None] * w_spr_v[None, :]
    U_spr_te[:, :PCA_BAND_TOTAL_PCS] += ((prev3_te - 4.5) / 2.5)[:, None] * w_spr_p[None, :] + ((val3_te - 4.5) / 2.5)[:, None] * w_spr_v[None, :]
    X_spr_tr = (U_spr_tr * sigmas[None, :]) @ Q_rot.T
    X_spr_te = (U_spr_te * sigmas[None, :]) @ Q_rot.T
    res_spr = _run_pca_12band_fit_to_test(X_spr_tr, m3_tr, X_spr_te, m3_te, base3_f2t, seed_base=167949, ext_basis=gt_basis_syn)
    sc_spr = res_spr["whitened"]["test_all"]["spread_check_20_random_32d"]["locked_spread_interpretation_2026_12_03_1308pt"]
    assert sc_spr["overall_label"] == "spread", f"Expected spread, got {sc_spr}"

    # Verify first-passing-depth summary helper (late pass at d85 + pending earlier depth flag)
    dummy_fail = {"fit_5fold_cv": main1, "test_5fold_cv": main1, "fit_to_test": {"test_all": main1}}
    dummy_pass = {"fit_5fold_cv": main3, "test_5fold_cv": main3, "fit_to_test": {"test_all": main3}}
    fp_e = _summarize_first_passing_depth({}, [("d30", 30.0, 12, dummy_fail), ("d50", 50.0, 20, dummy_fail), ("d85", 85.0, 35, dummy_pass), ("d100_final_L41", 100.0, 41, dummy_pass)], "SYN_E4B")
    assert fp_e["protocols"]["fit_5fold_cv"]["first_depth_passing_main_reading"] == "d85"
    assert fp_e["protocols"]["fit_5fold_cv"]["earlier_depths_pending_g4_before_first_val_pass"] is False
    fp_t = _summarize_first_passing_depth({}, [("d30", 30.0, 18, "PENDING_NEXT_G4_SESSION_FULL_G4_MODE"), ("d50", 50.0, 30, dummy_pass)], "SYN_31B")
    assert fp_t["protocols"]["fit_5fold_cv"]["first_depth_passing_main_reading"] == "d50"
    assert fp_t["protocols"]["fit_5fold_cv"]["earlier_depths_pending_g4_before_first_val_pass"] is True

    # Also verify loud-only band_01 signal FAILS quiet-band reading while band_01 itself passes
    prev3_loud_tr = np.clip(np.rint(4.5 + 2.5 * U_tr[:, 0]), 0.0, 9.0)
    prev3_loud_te = np.clip(np.rint(4.5 + 2.5 * U_te[:, 0]), 0.0, 9.0)
    sd3l_tr = _sample_bounded_0_9_sd_given_prev(prev3_loud_tr)
    sd3l_te = _sample_bounded_0_9_sd_given_prev(prev3_loud_te)
    m3l_tr = _make_meta(prev3_loud_tr + sd3l_tr, prev3_loud_tr, sd3l_tr, pids_tr_b, n_p_tr, first_tr, asked_tr, raw_tr)
    m3l_te = _make_meta(prev3_loud_te + sd3l_te, prev3_loud_te, sd3l_te, pids_te_b, n_p_te, first_te, asked_te, raw_te)
    base3l = _compute_shared_baselines_fit_to_test(m3l_tr, m3l_te, cv_seed=167913, boot_seed=167924, n_boot=300)
    res3l = _run_pca_12band_fit_to_test(X1_tr, m3l_tr, X1_te, m3l_te, base3l, seed_base=167945)
    assert res3l["raw"]["test_all"]["bands"]["band_01"]["referenced_var_prev_val_vs_shuffled_band_primary"]["delta_r2"] > 0.35
    assert res3l["raw"]["test_all"]["referee_reading_check"]["revised_locked_reading_2026_12_03_1237pt"]["meets_single_model_criterion_r2_mean_of_bands_9_12"] is False

    # --- SELF-TEST 4: STRONG OPERAND-ONLY BAND ON BOUNDED 0..9 VALUES (NOTHING PASSES REVISED!) ---
    # Exact bounded 0..9 labels create strong operand-to-prev_val leak (corr ~ -0.70, r^2 ~ 0.50).
    # Plant strong operand features (sd, sign, |digit|) ONLY in quiet band_10 with ZERO independent prev_val.
    # Old 11:56 PT reading AND secondary position-only recall BOTH fire false positives; revised 12:37 PT MUST reject ALL!
    U4_tr, U4_te = U_tr.copy(), U_te.copy()
    U4_tr[:, 290] = sd1_tr / 4.2 + rng.normal(scale=0.05, size=n_tr_b)
    U4_te[:, 290] = sd1_te / 4.2 + rng.normal(scale=0.05, size=n_te_b)
    U4_tr[:, 291] = np.sign(sd1_tr) + rng.normal(scale=0.05, size=n_tr_b)
    U4_te[:, 291] = np.sign(sd1_te) + rng.normal(scale=0.05, size=n_te_b)
    U4_tr[:, 292] = (np.abs(sd1_tr) - 3.5) / 2.2 + rng.normal(scale=0.05, size=n_tr_b)
    U4_te[:, 292] = (np.abs(sd1_te) - 3.5) / 2.2 + rng.normal(scale=0.05, size=n_te_b)
    X4_tr = (U4_tr * sigmas[None, :]) @ Q_rot.T
    X4_te = (U4_te * sigmas[None, :]) @ Q_rot.T
    main4 = _run_main_eq_tok_controls_fit_to_test(X4_tr, m1_tr, X4_te, m1_te, base1, perm_seed=167934)["test_all"]
    res4 = _run_pca_12band_fit_to_test(X4_tr, m1_tr, X4_te, m1_te, base1, seed_base=167946)
    m4_chk = main4["single_model_reading_check"]["revised_locked_reading_2026_12_03_1237pt"]
    t4_b10_pos = res4["raw"]["test_all"]["bands"]["band_10"]["referenced_var_prev_val_vs_position_only_secondary"]["delta_r2"]
    t4_b10_shuf = res4["raw"]["test_all"]["bands"]["band_10"]["referenced_var_prev_val_vs_shuffled_band_primary"]["delta_r2"]
    assert main4["single_model_reading_check"]["superseded_old_reading_pre_1220pt"]["unadjusted_running_val_r2_ci95_gt_0"] is True
    assert m4_chk["prev_val_beats_position_only_r2_ci95_secondary"] is True, f"Expected pos-only recall false positive, got {t4_b10_pos}"
    assert t4_b10_pos > 0.30, f"Expected strong bounded-value pos-only false positive (>0.30), got {t4_b10_pos}"
    assert m4_chk["beats_operand_joint_29d_r2_ci95"] is False, f"Test 4 main val false positive: {main4['running_val_states_plus_operand_vs_operand_joint_29d']}"
    assert m4_chk["prev_val_beats_shuffled_states_r2_ci95"] is False, f"Test 4 main shuffled recall false positive: {main4['prev_val_states_plus_op_pos_vs_shuffled_states_primary']}"
    for sm in ("raw", "whitened"):
        r4_old = res4[sm]["test_all"]["referee_reading_check"]["superseded_old_reading_2026_12_03_1156pt"]
        r4_sec = res4[sm]["test_all"]["referee_reading_check"]["secondary_position_only_recall_reading_1220pt"]
        r4_rev = res4[sm]["test_all"]["referee_reading_check"]["revised_locked_reading_2026_12_03_1237pt"]
        assert r4_old["meets_single_model_criterion_r2_mean_of_bands_9_12"] is True
        assert r4_sec["cond_b_prev_beats_baseline_r2_ci95"] is True
        assert r4_rev["cond_a_adds_to_operand_joint_29d_r2_ci95"] is False, f"Test 4 bands {sm} cond_a false positive: {r4_rev}"
        assert r4_rev["cond_b_prev_beats_baseline_r2_ci95"] is False, f"Test 4 bands {sm} cond_b false positive: {r4_rev}"
        assert r4_rev["meets_single_model_criterion_r2_mean_of_bands_9_12"] is False
        assert r4_rev["meets_single_model_criterion_r2_concat_128d"] is False

    # --- SELF-TEST 5: RECENCY-ONLY QUIET BAND (13:18 PT) -> MUST NOT PASS RECALL CHECK! ---
    # Realistic recency structure: prev_val == last-1 (56%), last-2 (30%), last-3 (7%), older (7%) -> 93% in last-3.
    # Plant ONLY the last three written values (v1, v2, v3, plus nonlinear indicator) in quiet band_10, with ZERO
    # independent prev_val anywhere in X. Secondary position-only recall fires a large false positive (>+0.25),
    # while primary `[band + operand + position + recent3]` vs `[SHUFFLED(band) + operand + position + recent3]` MUST reject ALL!
    def _sample_recency_split(n_rows: int) -> tuple[np.ndarray, np.ndarray, list[tuple[int | None, int | None, int | None]], np.ndarray]:
        v1 = rng.integers(0, 10, size=n_rows)
        v2 = rng.integers(0, 10, size=n_rows)
        v3 = rng.integers(0, 10, size=n_rows)
        older = rng.integers(0, 10, size=n_rows)
        u_sel = rng.random(size=n_rows)
        pv = np.where(u_sel < 0.56, v1, np.where(u_sel < 0.86, v2, np.where(u_sel < 0.93, v3, older))).astype(np.float64)
        # Keep slot 3 missing on line 0 (every 4th row) only when not selected from v3
        r3_list: list[tuple[int | None, int | None, int | None]] = []
        r3_num = np.zeros((n_rows, 4), dtype=np.float64)
        for i in range(n_rows):
            miss3 = (i % 4 == 0) and (u_sel[i] < 0.86 or u_sel[i] >= 0.93)
            r3_list.append((int(v1[i]), int(v2[i]), None if miss3 else int(v3[i])))
            r3_num[i, 0] = (float(v1[i]) - 4.5) / 2.9
            r3_num[i, 1] = (float(v2[i]) - 4.5) / 2.9
            r3_num[i, 2] = 0.0 if miss3 else (float(v3[i]) - 4.5) / 2.9
            r3_num[i, 3] = 1.0 if int(v1[i]) >= 5 else -1.0
        sd_loc = _sample_bounded_0_9_sd_given_prev(pv)
        return pv, sd_loc, r3_list, r3_num

    prev5_tr, sd5_tr, r3_5_tr, r3n_5_tr = _sample_recency_split(n_tr_b)
    prev5_te, sd5_te, r3_5_te, r3n_5_te = _sample_recency_split(n_te_b)
    m5_tr = _make_meta(prev5_tr + sd5_tr, prev5_tr, sd5_tr, pids_tr_b, n_p_tr, first_tr, asked_tr, raw_tr, recent3_a=r3_5_tr)
    m5_te = _make_meta(prev5_te + sd5_te, prev5_te, sd5_te, pids_te_b, n_p_te, first_te, asked_te, raw_te, recent3_a=r3_5_te)
    base5 = _compute_shared_baselines_fit_to_test(m5_tr, m5_te, cv_seed=167915, boot_seed=167925, n_boot=300)
    assert "recent3_only_on_prev_val" in base5["summary_json"]["test_all"]
    assert "operand_plus_pos_plus_recent3_on_prev_val" in base5["summary_json"]["test_all"]
    t5_rec_only_r2 = base5["summary_json"]["test_all"]["recent3_only_on_prev_val"]["r2"]
    assert t5_rec_only_r2 > 0.25, f"Expected recency-only baseline R^2 > 0.25, got {t5_rec_only_r2}"
    U5_tr = rng.normal(size=(n_tr_b, d_syn))
    U5_te = rng.normal(size=(n_te_b, d_syn))
    U5_tr[:, 290:294] = r3n_5_tr + rng.normal(scale=0.05, size=r3n_5_tr.shape)
    U5_te[:, 290:294] = r3n_5_te + rng.normal(scale=0.05, size=r3n_5_te.shape)
    X5_tr = (U5_tr * sigmas[None, :]) @ Q_rot.T
    X5_te = (U5_te * sigmas[None, :]) @ Q_rot.T
    main5 = _run_main_eq_tok_controls_fit_to_test(X5_tr, m5_tr, X5_te, m5_te, base5, perm_seed=167935)["test_all"]
    res5 = _run_pca_12band_fit_to_test(X5_tr, m5_tr, X5_te, m5_te, base5, seed_base=167947)
    m5_chk = main5["single_model_reading_check"]["revised_locked_reading_2026_12_03_1237pt"]
    t5_b10_pos = res5["raw"]["test_all"]["bands"]["band_10"]["referenced_var_prev_val_vs_position_only_secondary"]["delta_r2"]
    t5_b10_shuf = res5["raw"]["test_all"]["bands"]["band_10"]["referenced_var_prev_val_vs_shuffled_band_primary"]["delta_r2"]
    assert m5_chk["prev_val_beats_position_only_r2_ci95_secondary"] is True and t5_b10_pos > 0.25, (
        f"Expected Test 5 position-only recency shortcut false positive >0.25, got {t5_b10_pos}"
    )
    assert m5_chk["prev_val_beats_shuffled_states_r2_ci95"] is False, (
        f"Test 5 main recall passed on recency-only state: {main5['prev_val_states_plus_op_pos_vs_shuffled_states_primary']}"
    )
    for sm in ("raw", "whitened"):
        r5_rev = res5[sm]["test_all"]["referee_reading_check"]["revised_locked_reading_2026_12_03_1237pt"]
        assert r5_rev["cond_b_prev_beats_baseline_r2_ci95"] is False, f"Test 5 bands {sm} recall cond_b passed: {r5_rev}"
        assert r5_rev["meets_single_model_criterion_r2_mean_of_bands_9_12"] is False
        assert r5_rev["meets_single_model_criterion_r2_concat_128d"] is False

    # Exact algebraic parity self-check: spectral / Woodbury / Schur vs naive primal & dual solvers
    rng_eq = np.random.default_rng(167999)
    for tag_eq, (n_eq, d_eq) in [("dual", (45, 70)), ("primal", (90, 24))]:
        X_eq = rng_eq.normal(size=(n_eq, d_eq))
        O_eq = rng_eq.normal(size=(n_eq, 9))
        y_eq = X_eq[:, 0] * 2.0 - O_eq[:, 1] * 1.5 + rng_eq.normal(scale=0.3, size=n_eq)
        pids_eq = np.repeat(np.arange(n_eq // 3, dtype=np.int32), 3)
        p_ref = R1.run_cv_probe_with_permuted_control(X_eq, y_eq, pids_eq, n_folds=5, seed=167991, n_boot=100)
        p_fast = _run_cv_probe_with_permuted_control_exact(X_eq, y_eq, pids_eq, n_folds=5, seed=167991, n_boot=100)
        assert p_ref["true_label"]["r2"] == p_fast["true_label"]["r2"], f"{tag_eq} R1 parity mismatch: {p_ref} vs {p_fast}"
        assert p_ref["permuted_label_control"]["r2"] == p_fast["permuted_label_control"]["r2"], f"{tag_eq} R1 perm mismatch"
        tr_eq, ev_eq = slice(0, int(0.75 * n_eq)), slice(int(0.75 * n_eq), n_eq)
        Str_e, Sev_e, Otr_e, Oev_e, ytr_e = X_eq[tr_eq], X_eq[ev_eq], O_eq[tr_eq], O_eq[ev_eq], y_eq[tr_eq]
        mu_s, mu_o, mu_y_e = Str_e.mean(0, keepdims=True), Otr_e.mean(0, keepdims=True), float(ytr_e.mean())
        Sc_tr_e, Sc_ev_e = Str_e - mu_s, Sev_e - mu_s
        Oc_tr_e, Oc_ev_e = Otr_e - mu_o, Oev_e - mu_o
        yc_tr_e = ytr_e - mu_y_e
        sq_s_e = float(np.sum(Sc_tr_e ** 2) / len(Str_e))
        sq_o_e = float(np.sum(Oc_tr_e ** 2) / len(Otr_e))
        ev_d, U_d = np.linalg.eigh(Sc_tr_e @ Sc_tr_e.T)
        ev_d = np.maximum(ev_d, 0.0)
        ev_p, V_p = np.linalg.eigh(Sc_tr_e.T @ Sc_tr_e)
        ev_p = np.maximum(ev_p, 0.0)
        for aS_e in (0.01, 1.0, 100.0, float("inf")):
            pred_naive = _joint_ridge_primal_fit_predict_exact(Str_e, Otr_e, ytr_e, Sev_e, Oev_e, aS_e, 0.1)
            pred_wood = _woodbury_dual_predict_from_eig(
                ev_d, (Sc_ev_e @ Sc_tr_e.T) @ U_d, U_d.T @ Oc_tr_e, Oc_tr_e, Oc_ev_e,
                U_d.T @ yc_tr_e, yc_tr_e, mu_y_e, aS_e, sq_s_e, 0.1, sq_o_e,
            )
            pred_schur = _schur_primal_predict_from_eig(
                ev_p, Sc_ev_e @ V_p, V_p.T @ (Sc_tr_e.T @ Oc_tr_e), V_p.T @ (Sc_tr_e.T @ yc_tr_e),
                Oc_tr_e.T @ Oc_tr_e, Oc_tr_e.T @ yc_tr_e, Oc_ev_e, mu_y_e, aS_e, sq_s_e, 0.1, sq_o_e,
            )
            assert float(np.max(np.abs(pred_naive - pred_wood))) < 1e-9, f"Woodbury mismatch ({tag_eq}, aS={aS_e})"
            assert float(np.max(np.abs(pred_naive - pred_schur))) < 1e-9, f"Schur mismatch ({tag_eq}, aS={aS_e})"

    print(
        f"[ITEM167_R1C_SELF_TEST] PASS (5/5 REQUIRED + GT_BASIS + SPREAD_CHECK + FIRST_DEPTH + SOLVER_PARITY_1E-9) | e4b_ll={len(e4b_ll)} t31b_ll={len(t31b_ll)} | "
        f"band_cka={ck['band_e4b_L14_19_vs_t31b_L29_33']['concat_band_cka']:.4f} "
        f"| T1_pure_noise(main_val=False, main_rec=False, bands_rev=False) "
        f"| T2_planted_prev_only(main_rec=True, main_val=False, b10_dprev={t2_b10_dprev:+.3f}, bands_cond_b=True, bands_cond_a=False) "
        f"| T3_planted_val_and_prev(b10_dval={b10_dval:+.3f}, b10_dprev={b10_dprev:+.3f}, b11_chain={b11_facc:.3f}, raw=True, white=True, cv5=True, gt_basis=True) "
        f"| T4_strong_operand_only_0_9(pos_only_false_pos={t4_b10_pos:+.3f}, shuf_b10={t4_b10_shuf:+.4f}, main_rev=False, bands_rev=False) "
        f"| T5_recency_only_56_93(rec_only_r2={t5_rec_only_r2:.3f}, pos_only_false_pos={t5_b10_pos:+.3f}, shuf_b10={t5_b10_shuf:+.4f}, main_rec=False, bands_rec=False) "
        f"| spread_check(quiet_special='{sc_qspec['overall_label']}', uniform='{sc_spr['overall_label']}') | first_depth(d85, pending_flag=True)"
    )


def main() -> None:
    repo_root = Path(__file__).resolve().parents[5]
    ap = argparse.ArgumentParser(description="Item 167 R1c (T1c): Pre-value token CKA, running-value probes, and logit lens")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--mode", choices=("band_e4b_only", "full_g4"), default="band_e4b_only")
    ap.add_argument("--r0-pack-npz", type=Path, default=repo_root.parent / "item167_t1c_out" / "item167_t1c_r0_teacher_pack_local.npz")
    ap.add_argument("--e4b-preval-npz", type=Path, default=None, help="Optional pre-captured E4B pre-value states + logit lens NPZ.")
    ap.add_argument("--save-e4b-preval-npz", type=Path, default=None, help="Optional path to save E4B pre-value states + logit lens NPZ.")
    ap.add_argument("--t31b-preval-npz", type=Path, default=None, help="Optional pre-captured 31B pre-value states + logit lens NPZ (full_g4).")
    ap.add_argument("--save-t31b-preval-npz", type=Path, default=None, help="Optional path to save 31B pre-value states + logit lens NPZ (full_g4).")
    ap.add_argument("--e4b-general-text-npz", type=Path, default=None, help="Optional Sec 4.1 E4B base-model states NPZ for public-domain Gutenberg general-text PCA basis.")
    ap.add_argument("--t31b-general-text-npz", type=Path, default=None, help="Optional Sec 4.1 31B base-model states NPZ for public-domain Gutenberg general-text PCA basis.")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return

    if args.out_json is None:
        fname = (
            "exploratory_item167_t1c_r1c_prevalue_band_e4b_report.json"
            if args.mode == "band_e4b_only"
            else "exploratory_item167_t1c_r1c_prevalue_full_report.json"
        )
        args.out_json = SCRIPT_DIR.parent / "v4_reasoning_unlock" / fname

    t0_all = time.time()
    hf_token = os.environ.get("HF_TOKEN") or None
    r0_pack_sha = _sha256_file(args.r0_pack_npz)
    z = np.load(args.r0_pack_npz, allow_pickle=False)
    pack = {k: z[k] for k in z.files}
    assert np.all(pack["fit_step_chain_step_idxs"] >= 1) and np.all(pack["test_step_chain_step_idxs"] >= 1)

    ds = T1C.generate_item167_t1c_datasets()
    assert ds["manifest"]["sha256"]["fit"] == str(pack["fit_dataset_sha256"])
    assert ds["manifest"]["sha256"]["test"] == str(pack["test_dataset_sha256"])

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(STUDENT_HF_ID, token=hf_token)

    print("[ITEM167_R1C] Locating exact pre-value token positions & auditing sign-token leakage...", flush=True)
    fit_meta = _locate_prevalue_records_for_split(
        tok, ds["fit"], ds["fewshot"],
        pack["fit_kept_item_idx"], pack["fit_full_ids_flat"], pack["fit_full_ids_offsets"],
        pack["fit_step_end_in_full_flat"], pack["fit_step_end_offsets"],
        pack["fit_trace_tok_in_full_flat"], pack["fit_trace_offsets"],
    )
    test_meta = _locate_prevalue_records_for_split(
        tok, ds["test"], ds["fewshot"],
        pack["test_kept_global_idx"], pack["test_full_ids_flat"], pack["test_full_ids_offsets"],
        pack["test_step_end_in_full_flat"], pack["test_step_end_offsets"],
    )
    assert np.array_equal(fit_meta["y"].astype(np.int64), pack["fit_step_running_vals"].astype(np.int64))
    assert np.array_equal(test_meta["y"].astype(np.int64), pack["test_step_running_vals"].astype(np.int64))
    print(f"  [ITEM167_R1C AUDIT] fit_leakage={fit_meta['token_leakage_audit']}", flush=True)
    print(f"  [ITEM167_R1C AUDIT] test_leakage={test_meta['token_leakage_audit']}", flush=True)

    # 1) Slice saved 31B L29..L33 fit pre-value states directly from R0 pack (100% coverage)
    t31b_fit_band_from_pack = _extract_t31b_fit_band_from_r0_pack(pack, fit_meta)
    teacher_rev_sha = str(pack["teacher_rev_sha"])

    # 2) E4B extraction + logit lens (or load pre-captured NPZ; includes final layer L41 with zero extra passes!)
    e4b_npz_sha = None
    if args.e4b_preval_npz is not None:
        rev_e4b, e4b_acts, e4b_ll, e4b_npz_sha = _load_preval_npz(
            args.e4b_preval_npz, r0_pack_sha, STUDENT_CAPTURE_LAYERS, ("fit", "test")
        )
    else:
        assert torch.cuda.is_available(), "CUDA GPU required unless --e4b-preval-npz is supplied"
        dev = torch.device("cuda")
        rev_e4b, e4b_acts, e4b_ll = _extract_model_preval_acts_and_logit_lens(
            STUDENT_HF_ID, "E4B", STUDENT_CAPTURE_LAYERS, {"fit": fit_meta, "test": test_meta}, hf_token, dev
        )
        if args.save_e4b_preval_npz is not None:
            e4b_npz_sha = _save_preval_npz(
                args.save_e4b_preval_npz, r0_pack_sha, STUDENT_HF_ID, rev_e4b, STUDENT_CAPTURE_LAYERS, e4b_acts, e4b_ll
            )
            print(f"  [ITEM167_R1C] Saved E4B pre-value NPZ sha={e4b_npz_sha[:12]}", flush=True)

    # 3) Optional 31B full_g4 extraction + depth-grid + final layer L59 + logit lens
    t31b_acts = None
    t31b_ll = None
    t31b_npz_sha = None
    pack_parity_max_abs_diff = None
    if args.mode == "full_g4":
        if args.t31b_preval_npz is not None:
            t31b_rev_chk, t31b_acts, t31b_ll, t31b_npz_sha = _load_preval_npz(
                args.t31b_preval_npz, r0_pack_sha, TEACHER_CAPTURE_LAYERS, ("fit", "test")
            )
        else:
            assert torch.cuda.is_available(), "CUDA GPU required for --mode full_g4 unless --t31b-preval-npz is supplied"
            dev = torch.device("cuda")
            t31b_rev_chk, t31b_acts, t31b_ll = _extract_model_preval_acts_and_logit_lens(
                TEACHER_HF_ID, "31B", TEACHER_CAPTURE_LAYERS, {"fit": fit_meta, "test": test_meta}, hf_token, dev
            )
            if args.save_t31b_preval_npz is not None:
                t31b_npz_sha = _save_preval_npz(
                    args.save_t31b_preval_npz, r0_pack_sha, TEACHER_HF_ID, t31b_rev_chk, TEACHER_CAPTURE_LAYERS, t31b_acts, t31b_ll
                )
                print(f"  [ITEM167_R1C] Saved 31B pre-value NPZ sha={t31b_npz_sha[:12]}", flush=True)
        # Cross-verify freshly extracted 31B fit L29..L33 against saved R0 pack slices
        max_d = 0.0
        for pname in POS_NAMES:
            for li in R0.TEACHER_BAND_157:
                d = float(np.max(np.abs(t31b_acts["fit"][pname][li].astype(np.float32) - t31b_fit_band_from_pack[pname][li].astype(np.float32))))
                max_d = max(max_d, d)
        pack_parity_max_abs_diff = round(max_d, 6)
        assert max_d < 0.05, f"31B fit L29..L33 pre-value parity vs R0 pack failed: max_d={max_d}"
        print(f"  [ITEM167_R1C] 31B vs saved R0 pack fit L29..L33 max_abs_diff={pack_parity_max_abs_diff}", flush=True)

    # 4) Compute CKA (a) and Running-Value Linear Probes (b) on CPU
    fit_y, fit_pids = fit_meta["y"], fit_meta["pids"]
    test_y, test_pids, test_lens = test_meta["y"], test_meta["pids"], test_meta["lengths"]
    fit_m_pos, fit_m_neg = (fit_y >= 0.0), (fit_y < 0.0)
    test_m_pos, test_m_neg = (test_y >= 0.0), (test_y < 0.0)

    cka_report: dict[str, Any] = {}
    probes_report: dict[str, Any] = {}

    for pidx, pname in enumerate(POS_NAMES):
        s_off = pidx * 1000
        print(f"[ITEM167_R1C] Computing CKA & running-value probes at position={pname}...", flush=True)

        # (a) CKA
        t_fit_use = t31b_acts["fit"][pname] if t31b_acts is not None else t31b_fit_band_from_pack[pname]
        if t31b_acts is not None:
            cka_fit_all = R1._compute_cka_suite(e4b_acts["fit"][pname], t31b_acts["fit"][pname], seed=167801 + s_off)
            cka_fit_pos = R1._compute_cka_suite(
                {li: e4b_acts["fit"][pname][li][fit_m_pos] for li in R1.STUDENT_ALL_LAYERS},
                {li: t31b_acts["fit"][pname][li][fit_m_pos] for li in R0.TEACHER_ALL_LAYERS},
                seed=167803 + s_off,
            )
            cka_fit_neg = R1._compute_cka_suite(
                {li: e4b_acts["fit"][pname][li][fit_m_neg] for li in R1.STUDENT_ALL_LAYERS},
                {li: t31b_acts["fit"][pname][li][fit_m_neg] for li in R0.TEACHER_ALL_LAYERS},
                seed=167804 + s_off,
            )
            cka_test_all = R1._compute_cka_suite(e4b_acts["test"][pname], t31b_acts["test"][pname], seed=167802 + s_off)
            cka_test_pos = R1._compute_cka_suite(
                {li: e4b_acts["test"][pname][li][test_m_pos] for li in R1.STUDENT_ALL_LAYERS},
                {li: t31b_acts["test"][pname][li][test_m_pos] for li in R0.TEACHER_ALL_LAYERS},
                seed=167805 + s_off,
            )
            cka_test_neg = R1._compute_cka_suite(
                {li: e4b_acts["test"][pname][li][test_m_neg] for li in R1.STUDENT_ALL_LAYERS},
                {li: t31b_acts["test"][pname][li][test_m_neg] for li in R0.TEACHER_ALL_LAYERS},
                seed=167806 + s_off,
            )
            m_long = test_lens >= 6
            cka_test_long = R1._compute_cka_suite(
                {li: e4b_acts["test"][pname][li][m_long] for li in R1.STUDENT_ALL_LAYERS},
                {li: t31b_acts["test"][pname][li][m_long] for li in R0.TEACHER_ALL_LAYERS},
                seed=167807 + s_off,
            )
            cka_test_by_len = {}
            for L in T1C.TEST_LENGTHS:
                ml = test_lens == L
                if int(ml.sum()) >= 10:
                    cka_test_by_len[f"L{L}"] = R1._compute_cka_suite(
                        {li: e4b_acts["test"][pname][li][ml] for li in R1.STUDENT_ALL_LAYERS},
                        {li: t31b_acts["test"][pname][li][ml] for li in R0.TEACHER_ALL_LAYERS},
                        seed=167810 + s_off + L,
                    )
            cka_report[pname] = {
                "token_leakage_audit_fit": fit_meta["token_leakage_audit"][pname],
                "fit_L2_4_all": cka_fit_all,
                "fit_L2_4_within_sign_nonneg": cka_fit_pos,
                "fit_L2_4_within_sign_neg": cka_fit_neg,
                "test_all_L2_16": cka_test_all,
                "test_all_within_sign_nonneg": cka_test_pos,
                "test_all_within_sign_neg": cka_test_neg,
                "test_long_L6_16": cka_test_long,
                "test_by_length": cka_test_by_len,
            }
        else:
            cka_fit_all = _compute_band_only_cka(e4b_acts["fit"][pname], t_fit_use, seed=167801 + s_off)
            cka_fit_pos = _compute_band_only_cka(
                {li: e4b_acts["fit"][pname][li][fit_m_pos] for li in R1.STUDENT_BAND_157},
                {li: t_fit_use[li][fit_m_pos] for li in R0.TEACHER_BAND_157},
                seed=167803 + s_off,
            )
            cka_fit_neg = _compute_band_only_cka(
                {li: e4b_acts["fit"][pname][li][fit_m_neg] for li in R1.STUDENT_BAND_157},
                {li: t_fit_use[li][fit_m_neg] for li in R0.TEACHER_BAND_157},
                seed=167804 + s_off,
            )
            cka_report[pname] = {
                "token_leakage_audit_fit": fit_meta["token_leakage_audit"][pname],
                "fit_L2_4_band_only_all": cka_fit_all,
                "fit_L2_4_band_only_within_sign_nonneg": cka_fit_pos,
                "fit_L2_4_band_only_within_sign_neg": cka_fit_neg,
                "depth_grid_and_test_cka_status": "PENDING_NEXT_G4_SESSION_FULL_G4_MODE",
            }

        # (b) Running-value linear probes (+ permuted control)
        # Depth-grid probes
        grid_probes: dict[str, Any] = {}
        for dp, sl, tl in zip(R0.DEPTH_GRID_PCTS, R1.STUDENT_DEPTH_GRID_LAYERS, R0.TEACHER_DEPTH_GRID_LAYERS):
            s_fit_p = _probe_with_within_sign(e4b_acts["fit"][pname][sl], fit_y, fit_pids, seed_base=167710 + s_off + dp)
            s_test_p = _probe_with_within_sign(e4b_acts["test"][pname][sl], test_y, test_pids, seed_base=167730 + s_off + dp)
            s_pred_te = R1._ridge_scalar_fit_predict(
                e4b_acts["fit"][pname][sl], fit_y, e4b_acts["test"][pname][sl],
                s_fit_p["all_steps"]["true_label"]["median_cv_alpha_mult"],
            )
            s_f2t_by_l = {
                f"L{L}": R1._score_scalar_predictions(test_y[test_lens == L], s_pred_te[test_lens == L], test_pids[test_lens == L], n_boot=1000, seed=167750 + s_off + dp + L)
                for L in T1C.TEST_LENGTHS
                if int((test_lens == L).sum()) >= 5
            }

            if t31b_acts is not None:
                t_fit_p = _probe_with_within_sign(t31b_acts["fit"][pname][tl], fit_y, fit_pids, seed_base=167700 + s_off + dp)
                t_test_p = _probe_with_within_sign(t31b_acts["test"][pname][tl], test_y, test_pids, seed_base=167720 + s_off + dp)
                t_pred_te = R1._ridge_scalar_fit_predict(
                    t31b_acts["fit"][pname][tl], fit_y, t31b_acts["test"][pname][tl],
                    t_fit_p["all_steps"]["true_label"]["median_cv_alpha_mult"],
                )
                t_f2t_by_l = {
                    f"L{L}": R1._score_scalar_predictions(test_y[test_lens == L], t_pred_te[test_lens == L], test_pids[test_lens == L], n_boot=1000, seed=167740 + s_off + dp + L)
                    for L in T1C.TEST_LENGTHS
                    if int((test_lens == L).sum()) >= 5
                }
                t_f2t_all = R1._score_scalar_predictions(test_y, t_pred_te, test_pids, n_boot=2000, seed=167760 + s_off + dp)
            elif tl in t_fit_use:
                t_fit_p = _probe_with_within_sign(t_fit_use[tl], fit_y, fit_pids, seed_base=167700 + s_off + dp)
                t_test_p = "PENDING_NEXT_G4_SESSION_FULL_G4_MODE"
                t_f2t_all = "PENDING_NEXT_G4_SESSION_FULL_G4_MODE"
                t_f2t_by_l = "PENDING_NEXT_G4_SESSION_FULL_G4_MODE"
            else:
                t_fit_p = "PENDING_NEXT_G4_SESSION_FULL_G4_MODE"
                t_test_p = "PENDING_NEXT_G4_SESSION_FULL_G4_MODE"
                t_f2t_all = "PENDING_NEXT_G4_SESSION_FULL_G4_MODE"
                t_f2t_by_l = "PENDING_NEXT_G4_SESSION_FULL_G4_MODE"

            grid_probes[f"d{dp}"] = {
                "depth_pct": int(dp),
                "teacher_layer": int(tl),
                "student_layer": int(sl),
                "fit_5fold_cv": {"teacher_31b": t_fit_p, "student_e4b": s_fit_p},
                "test_5fold_cv": {"teacher_31b": t_test_p, "student_e4b": s_test_p},
                "fit_to_test_transfer": {
                    "teacher_31b_all": t_f2t_all,
                    "student_e4b_all": R1._score_scalar_predictions(test_y, s_pred_te, test_pids, n_boot=2000, seed=167770 + s_off + dp),
                    "teacher_31b_by_length": t_f2t_by_l,
                    "student_e4b_by_length": s_f2t_by_l,
                },
            }

        # Band-concat probes (ALWAYS available for 31B on fit from saved R0 pack, plus E4B fit+test, plus 31B test in full_g4)
        t_fit_bcat = np.concatenate([t_fit_use[tl].astype(np.float32) for tl in R0.TEACHER_BAND_157], axis=1)
        s_fit_bcat = np.concatenate([e4b_acts["fit"][pname][sl].astype(np.float32) for sl in R1.STUDENT_BAND_157], axis=1)
        s_test_bcat = np.concatenate([e4b_acts["test"][pname][sl].astype(np.float32) for sl in R1.STUDENT_BAND_157], axis=1)
        band_probe: dict[str, Any] = {
            "fit_5fold_cv": {
                "teacher_L29_33": _probe_with_within_sign(t_fit_bcat, fit_y, fit_pids, seed_base=167780 + s_off),
                "student_L14_19": _probe_with_within_sign(s_fit_bcat, fit_y, fit_pids, seed_base=167781 + s_off),
            },
            "test_5fold_cv": {
                "teacher_L29_33": (
                    _probe_with_within_sign(
                        np.concatenate([t31b_acts["test"][pname][tl].astype(np.float32) for tl in R0.TEACHER_BAND_157], axis=1),
                        test_y, test_pids, seed_base=167782 + s_off,
                    )
                    if t31b_acts is not None
                    else "PENDING_NEXT_G4_SESSION_FULL_G4_MODE"
                ),
                "student_L14_19": _probe_with_within_sign(s_test_bcat, test_y, test_pids, seed_base=167783 + s_off),
            },
        }
        del t_fit_bcat, s_fit_bcat, s_test_bcat

        probes_report[pname] = {
            "token_leakage_audit_fit": fit_meta["token_leakage_audit"][pname],
            "token_leakage_audit_test": test_meta["token_leakage_audit"][pname],
            "by_depth_grid": grid_probes,
            "band_concat_L14_19_vs_L29_33": band_probe,
        }
        t_b = band_probe["fit_5fold_cv"]["teacher_L29_33"]["all_steps"]["true_label"]["r2"]
        s_b = band_probe["fit_5fold_cv"]["student_L14_19"]["all_steps"]["true_label"]["r2"]
        c_b = (
            cka_report[pname]["fit_L2_4_all"]["band_e4b_L14_19_vs_t31b_L29_33"]["concat_band_cka"]
            if t31b_acts is not None
            else cka_report[pname]["fit_L2_4_band_only_all"]["band_e4b_L14_19_vs_t31b_L29_33"]["concat_band_cka"]
        )
        print(
            f"  [ITEM167_R1C:{pname}] fit_band_concat_CKA={c_b:.4f} | fit_band_probe R^2: 31B={t_b:.4f} E4B={s_b:.4f} "
            f"(tok_id_leakage_R^2={fit_meta['token_leakage_audit'][pname]['cur_tok_identity_r2_on_running_val']:.4f})",
            flush=True,
        )

    # 4b) Shared Operand-Only, Position-Only, & Shuffled-State Baselines + Main `eq_tok` Controls & Referenced-Variable Recall
    #     (Author's Replies 2026-12-03 12:20 PT, 12:37 PT, & 12:41 PT; EXACT same CV folds & bootstrap draws shared with Step 5!)
    print("[ITEM167_R1C] Computing shared operand-only & position-only baselines and main eq_tok controls...", flush=True)
    t_ctrl0 = time.time()
    base_fit_cv = _compute_shared_baselines_cv5(fit_meta, cv_seed=SHARED_FIT_CV_SEED, boot_seed=SHARED_BOOT_SEED_FIT, n_folds=5, n_boot=2000)
    base_test_cv = _compute_shared_baselines_cv5(test_meta, cv_seed=SHARED_TEST_CV_SEED, boot_seed=SHARED_BOOT_SEED_TEST, n_folds=5, n_boot=2000)
    base_f2t = _compute_shared_baselines_fit_to_test(fit_meta, test_meta, cv_seed=SHARED_FIT_CV_SEED, boot_seed=SHARED_BOOT_SEED_TEST + 100, n_boot=2000)
    print(
        f"  [BASELINES:fit_cv5] op_joint_29d_r2={base_fit_cv['summary_json']['operand_joint_29d_on_running_val']['r2']:.5f} "
        f"op_add_11d_r2={base_fit_cv['summary_json']['operand_add_11d_on_running_val']['r2']:.5f} "
        f"pos_val_r2={base_fit_cv['summary_json']['position_only_on_running_val']['r2']:.5f} "
        f"pos_prev_r2={base_fit_cv['summary_json']['position_only_on_prev_val']['r2']:.5f} "
        f"rec3_prev_r2={base_fit_cv['summary_json']['recent3_only_on_prev_val']['r2']:.5f} "
        f"rec3_val_r2={base_fit_cv['summary_json']['recent3_only_on_running_val']['r2']:.5f} "
        f"op_pos_rec3_prev_r2={base_fit_cv['summary_json']['operand_plus_pos_plus_recent3_on_prev_val']['r2']:.5f}",
        flush=True,
    )
    print(f"  [RECENCY_AUDIT] fit={fit_meta['recency_audit']} | test={test_meta['recency_audit']}", flush=True)

    e4b_eq_fit = e4b_acts["fit"]["eq_tok"]
    e4b_eq_test = e4b_acts["test"]["eq_tok"]
    t31b_eq_fit = t31b_acts["fit"]["eq_tok"] if t31b_acts is not None else t31b_fit_band_from_pack["eq_tok"]
    t31b_eq_test = t31b_acts["test"]["eq_tok"] if t31b_acts is not None else None
    e4b_mid_l, t31b_mid_l = 16, 31

    main_ctrl_e4b: dict[str, Any] = {"by_depth_grid": {}, "mid_band_single_layer": {}, "band_concat_L14_19": {}}
    main_ctrl_31b: dict[str, Any] = {"by_depth_grid": {}, "mid_band_single_layer": {}, "band_concat_L29_33": {}}
    for dp, sl, tl in zip(R0.DEPTH_GRID_PCTS, R1.STUDENT_DEPTH_GRID_LAYERS, R0.TEACHER_DEPTH_GRID_LAYERS):
        print(f"  [MAIN_CTRL:eq_tok] E4B d{dp} (L{sl})...", flush=True)
        main_ctrl_e4b["by_depth_grid"][f"d{dp}"] = {
            "depth_pct": int(dp),
            "layer": int(sl),
            "fit_5fold_cv": _run_main_eq_tok_controls_cv5(e4b_eq_fit[sl], fit_meta, base_fit_cv, perm_seed=169100 + dp),
            "test_5fold_cv": _run_main_eq_tok_controls_cv5(e4b_eq_test[sl], test_meta, base_test_cv, perm_seed=169200 + dp),
            "fit_to_test": _run_main_eq_tok_controls_fit_to_test(e4b_eq_fit[sl], fit_meta, e4b_eq_test[sl], test_meta, base_f2t, perm_seed=169300 + dp),
        }
        if t31b_eq_test is not None:
            print(f"  [MAIN_CTRL:eq_tok] 31B d{dp} (L{tl})...", flush=True)
            main_ctrl_31b["by_depth_grid"][f"d{dp}"] = {
                "depth_pct": int(dp),
                "layer": int(tl),
                "fit_5fold_cv": _run_main_eq_tok_controls_cv5(t31b_eq_fit[tl], fit_meta, base_fit_cv, perm_seed=169400 + dp),
                "test_5fold_cv": _run_main_eq_tok_controls_cv5(t31b_eq_test[tl], test_meta, base_test_cv, perm_seed=169500 + dp),
                "fit_to_test": _run_main_eq_tok_controls_fit_to_test(t31b_eq_fit[tl], fit_meta, t31b_eq_test[tl], test_meta, base_f2t, perm_seed=169600 + dp),
            }
        elif tl in t31b_eq_fit:
            print(f"  [MAIN_CTRL:eq_tok] 31B d{dp} (L{tl}, fit_5fold_cv from saved R0 pack)...", flush=True)
            main_ctrl_31b["by_depth_grid"][f"d{dp}"] = {
                "depth_pct": int(dp),
                "layer": int(tl),
                "fit_5fold_cv": _run_main_eq_tok_controls_cv5(t31b_eq_fit[tl], fit_meta, base_fit_cv, perm_seed=169400 + dp),
                "test_5fold_cv": "PENDING_NEXT_G4_SESSION_FULL_G4_MODE",
                "fit_to_test": "PENDING_NEXT_G4_SESSION_FULL_G4_MODE",
            }
        else:
            main_ctrl_31b["by_depth_grid"][f"d{dp}"] = "PENDING_NEXT_G4_SESSION_FULL_G4_MODE"

    print(f"  [MAIN_CTRL:eq_tok] Mid-band single layers E4B L{e4b_mid_l} & 31B L{t31b_mid_l}...", flush=True)
    main_ctrl_e4b["mid_band_single_layer"] = {
        "layer": e4b_mid_l,
        "fit_5fold_cv": _run_main_eq_tok_controls_cv5(e4b_eq_fit[e4b_mid_l], fit_meta, base_fit_cv, perm_seed=169710),
        "test_5fold_cv": _run_main_eq_tok_controls_cv5(e4b_eq_test[e4b_mid_l], test_meta, base_test_cv, perm_seed=169711),
        "fit_to_test": _run_main_eq_tok_controls_fit_to_test(e4b_eq_fit[e4b_mid_l], fit_meta, e4b_eq_test[e4b_mid_l], test_meta, base_f2t, perm_seed=169712),
    }
    main_ctrl_31b["mid_band_single_layer"] = {
        "layer": t31b_mid_l,
        "fit_5fold_cv": _run_main_eq_tok_controls_cv5(t31b_eq_fit[t31b_mid_l], fit_meta, base_fit_cv, perm_seed=169720),
        "test_5fold_cv": (
            _run_main_eq_tok_controls_cv5(t31b_eq_test[t31b_mid_l], test_meta, base_test_cv, perm_seed=169721)
            if t31b_eq_test is not None
            else "PENDING_NEXT_G4_SESSION_FULL_G4_MODE"
        ),
        "fit_to_test": (
            _run_main_eq_tok_controls_fit_to_test(t31b_eq_fit[t31b_mid_l], fit_meta, t31b_eq_test[t31b_mid_l], test_meta, base_f2t, perm_seed=169722)
            if t31b_eq_test is not None
            else "PENDING_NEXT_G4_SESSION_FULL_G4_MODE"
        ),
    }

    print("  [MAIN_CTRL:eq_tok] Band concat E4B L14..19 & 31B L29..33...", flush=True)
    e4b_eq_fit_cat = np.concatenate([e4b_eq_fit[li].astype(np.float32) for li in R1.STUDENT_BAND_157], axis=1)
    e4b_eq_test_cat = np.concatenate([e4b_eq_test[li].astype(np.float32) for li in R1.STUDENT_BAND_157], axis=1)
    t31b_eq_fit_cat = np.concatenate([t31b_eq_fit[li].astype(np.float32) for li in R0.TEACHER_BAND_157], axis=1)
    main_ctrl_e4b["band_concat_L14_19"] = {
        "layers": list(R1.STUDENT_BAND_157),
        "fit_5fold_cv": _run_main_eq_tok_controls_cv5(e4b_eq_fit_cat, fit_meta, base_fit_cv, perm_seed=169730),
        "test_5fold_cv": _run_main_eq_tok_controls_cv5(e4b_eq_test_cat, test_meta, base_test_cv, perm_seed=169731),
        "fit_to_test": _run_main_eq_tok_controls_fit_to_test(e4b_eq_fit_cat, fit_meta, e4b_eq_test_cat, test_meta, base_f2t, perm_seed=169732),
    }
    if t31b_eq_test is not None:
        t31b_eq_test_cat = np.concatenate([t31b_eq_test[li].astype(np.float32) for li in R0.TEACHER_BAND_157], axis=1)
        t31b_m_test_cv: Any = _run_main_eq_tok_controls_cv5(t31b_eq_test_cat, test_meta, base_test_cv, perm_seed=169741)
        t31b_m_f2t: Any = _run_main_eq_tok_controls_fit_to_test(t31b_eq_fit_cat, fit_meta, t31b_eq_test_cat, test_meta, base_f2t, perm_seed=169742)
    else:
        t31b_eq_test_cat = None
        t31b_m_test_cv = "PENDING_NEXT_G4_SESSION_FULL_G4_MODE"
        t31b_m_f2t = "PENDING_NEXT_G4_SESSION_FULL_G4_MODE"
    main_ctrl_31b["band_concat_L29_33"] = {
        "layers": list(R0.TEACHER_BAND_157),
        "fit_5fold_cv": _run_main_eq_tok_controls_cv5(t31b_eq_fit_cat, fit_meta, base_fit_cv, perm_seed=169740),
        "test_5fold_cv": t31b_m_test_cv,
        "fit_to_test": t31b_m_f2t,
    }

    # Final layer (`d100`: E4B L41, 31B L59; captured in same forward pass with ZERO extra passes!)
    print(f"  [MAIN_CTRL:eq_tok] Final layer E4B L{STUDENT_FINAL_LAYER}...", flush=True)
    main_ctrl_e4b["final_layer"] = {
        "depth_pct": 100.0,
        "layer": STUDENT_FINAL_LAYER,
        "fit_5fold_cv": _run_main_eq_tok_controls_cv5(e4b_eq_fit[STUDENT_FINAL_LAYER], fit_meta, base_fit_cv, perm_seed=169750),
        "test_5fold_cv": _run_main_eq_tok_controls_cv5(e4b_eq_test[STUDENT_FINAL_LAYER], test_meta, base_test_cv, perm_seed=169751),
        "fit_to_test": _run_main_eq_tok_controls_fit_to_test(e4b_eq_fit[STUDENT_FINAL_LAYER], fit_meta, e4b_eq_test[STUDENT_FINAL_LAYER], test_meta, base_f2t, perm_seed=169752),
    }
    if t31b_eq_test is not None and TEACHER_FINAL_LAYER in t31b_eq_fit:
        print(f"  [MAIN_CTRL:eq_tok] Final layer 31B L{TEACHER_FINAL_LAYER}...", flush=True)
        main_ctrl_31b["final_layer"] = {
            "depth_pct": 100.0,
            "layer": TEACHER_FINAL_LAYER,
            "fit_5fold_cv": _run_main_eq_tok_controls_cv5(t31b_eq_fit[TEACHER_FINAL_LAYER], fit_meta, base_fit_cv, perm_seed=169760),
            "test_5fold_cv": _run_main_eq_tok_controls_cv5(t31b_eq_test[TEACHER_FINAL_LAYER], test_meta, base_test_cv, perm_seed=169761),
            "fit_to_test": _run_main_eq_tok_controls_fit_to_test(t31b_eq_fit[TEACHER_FINAL_LAYER], fit_meta, t31b_eq_test[TEACHER_FINAL_LAYER], test_meta, base_f2t, perm_seed=169762),
        }
    else:
        main_ctrl_31b["final_layer"] = "PENDING_NEXT_G4_SESSION_FULL_G4_MODE"

    def _pair_main_reading_verdict(e4b_blk: dict[str, Any], t31b_blk: Any, proto: str, sub: str | None) -> dict[str, Any]:
        eb = e4b_blk[proto] if sub is None else e4b_blk[proto][sub]
        er_rev = eb["single_model_reading_check"]["revised_locked_reading_2026_12_03_1237pt"]
        er_old = eb["single_model_reading_check"]["superseded_old_reading_pre_1220pt"]
        ec_j = eb["running_val_states_plus_operand_vs_operand_joint_29d"]
        ec_p_shuf = eb["prev_val_states_plus_op_pos_vs_shuffled_states_primary"]
        ec_p_pos = eb["prev_val_states_alone_vs_position_only_secondary"]
        if isinstance(t31b_blk, dict) and isinstance(t31b_blk.get(proto), dict):
            tb = t31b_blk[proto] if sub is None else t31b_blk[proto][sub]
            tr_rev = tb["single_model_reading_check"]["revised_locked_reading_2026_12_03_1237pt"]
            tr_old = tb["single_model_reading_check"]["superseded_old_reading_pre_1220pt"]
            tc_j = tb["running_val_states_plus_operand_vs_operand_joint_29d"]
            tc_p_shuf = tb["prev_val_states_plus_op_pos_vs_shuffled_states_primary"]
            tc_p_pos = tb["prev_val_states_alone_vs_position_only_secondary"]
            both_rev_r2 = bool(er_rev["meets_single_model_carries_running_value_r2"] and tr_rev["meets_single_model_carries_running_value_r2"])
            both_rev_ex = bool(er_rev["beats_operand_joint_29d_exact_round_acc_ci95"] and tr_rev["beats_operand_joint_29d_exact_round_acc_ci95"])
            both_rev_add11 = bool(er_rev["beats_operand_add_11d_r2_ci95_sensitivity"] and tr_rev["beats_operand_add_11d_r2_ci95_sensitivity"])
            both_prev_shuf = bool(er_rev["prev_val_beats_shuffled_states_r2_ci95"] and tr_rev["prev_val_beats_shuffled_states_r2_ci95"])
            both_prev_pos = bool(er_rev["prev_val_beats_position_only_r2_ci95_secondary"] and tr_rev["prev_val_beats_position_only_r2_ci95_secondary"])
            both_old = bool(er_old["unadjusted_running_val_r2_ci95_gt_0"] and tr_old["unadjusted_running_val_r2_ci95_gt_0"])
            return {
                "revised_locked_reading_2026_12_03_1237pt": {
                    "e4b_delta_val_vs_op_r2": ec_j["delta_r2"],
                    "e4b_delta_val_vs_op_r2_ci95": ec_j["delta_r2_ci95"],
                    "e4b_delta_prev_vs_shuf_r2": ec_p_shuf["delta_r2"],
                    "e4b_delta_prev_vs_shuf_r2_ci95": ec_p_shuf["delta_r2_ci95"],
                    "e4b_delta_prev_vs_pos_r2_secondary": ec_p_pos["delta_r2"],
                    "t31b_delta_val_vs_op_r2": tc_j["delta_r2"],
                    "t31b_delta_val_vs_op_r2_ci95": tc_j["delta_r2_ci95"],
                    "t31b_delta_prev_vs_shuf_r2": tc_p_shuf["delta_r2"],
                    "t31b_delta_prev_vs_shuf_r2_ci95": tc_p_shuf["delta_r2_ci95"],
                    "t31b_delta_prev_vs_pos_r2_secondary": tc_p_pos["delta_r2"],
                    "both_models_beat_operand_joint_29d_r2": both_rev_r2,
                    "both_models_beat_operand_joint_29d_exact_acc": both_rev_ex,
                    "both_models_beat_operand_add_11d_r2_sensitivity": both_rev_add11,
                    "both_models_prev_val_beats_shuffled_states_r2_primary": both_prev_shuf,
                    "both_models_prev_val_beats_position_only_r2_secondary": both_prev_pos,
                    "verdict_carries_running_value": "PRE_VALUE_STATE_CARRIES_RUNNING_VALUE" if both_rev_r2 else "NOT_MET",
                },
                "superseded_old_reading_pre_1220pt": {
                    "status": SUPERSEDED_TAG,
                    "e4b_unadjusted_r2": er_old["unadjusted_running_val_r2"],
                    "t31b_unadjusted_r2": tr_old["unadjusted_running_val_r2"],
                    "both_models_unadjusted_r2_gt_0": both_old,
                },
            }
        return {
            "revised_locked_reading_2026_12_03_1237pt": {
                "e4b_delta_val_vs_op_r2": ec_j["delta_r2"],
                "e4b_delta_val_vs_op_r2_ci95": ec_j["delta_r2_ci95"],
                "e4b_delta_prev_vs_shuf_r2": ec_p_shuf["delta_r2"],
                "e4b_delta_prev_vs_shuf_r2_ci95": ec_p_shuf["delta_r2_ci95"],
                "e4b_delta_prev_vs_pos_r2_secondary": ec_p_pos["delta_r2"],
                "e4b_meets_carries_running_value_r2": er_rev["meets_single_model_carries_running_value_r2"],
                "e4b_prev_val_beats_shuffled_states_r2": er_rev["prev_val_beats_shuffled_states_r2_ci95"],
                "t31b_status": "PENDING_NEXT_G4_SESSION_FULL_G4_MODE",
                "verdict_carries_running_value": "PARTIAL_E4B_ONLY_PENDING_31B_G4",
            },
            "superseded_old_reading_pre_1220pt": {
                "status": SUPERSEDED_TAG,
                "e4b_unadjusted_r2": er_old["unadjusted_running_val_r2"],
                "t31b_status": "PENDING_NEXT_G4_SESSION_FULL_G4_MODE",
            },
        }

    main_two_model_summary: dict[str, Any] = {
        "mid_band_L16_vs_L31_fit_5fold_cv": _pair_main_reading_verdict(main_ctrl_e4b["mid_band_single_layer"], main_ctrl_31b["mid_band_single_layer"], "fit_5fold_cv", None),
        "band_concat_L14_19_vs_L29_33_fit_5fold_cv": _pair_main_reading_verdict(main_ctrl_e4b["band_concat_L14_19"], main_ctrl_31b["band_concat_L29_33"], "fit_5fold_cv", None),
        "mid_band_L16_vs_L31_fit_to_test_all": _pair_main_reading_verdict(main_ctrl_e4b["mid_band_single_layer"], main_ctrl_31b["mid_band_single_layer"], "fit_to_test", "test_all"),
        "band_concat_L14_19_vs_L29_33_fit_to_test_all": _pair_main_reading_verdict(main_ctrl_e4b["band_concat_L14_19"], main_ctrl_31b["band_concat_L29_33"], "fit_to_test", "test_all"),
    }
    for dp in R0.DEPTH_GRID_PCTS:
        main_two_model_summary[f"depth_d{dp}_fit_5fold_cv"] = _pair_main_reading_verdict(main_ctrl_e4b["by_depth_grid"][f"d{dp}"], main_ctrl_31b["by_depth_grid"][f"d{dp}"], "fit_5fold_cv", None)
        main_two_model_summary[f"depth_d{dp}_fit_to_test_all"] = _pair_main_reading_verdict(main_ctrl_e4b["by_depth_grid"][f"d{dp}"], main_ctrl_31b["by_depth_grid"][f"d{dp}"], "fit_to_test", "test_all")
    main_two_model_summary["final_layer_L41_vs_L59_fit_5fold_cv"] = _pair_main_reading_verdict(main_ctrl_e4b["final_layer"], main_ctrl_31b["final_layer"], "fit_5fold_cv", None)
    main_two_model_summary["final_layer_L41_vs_L59_fit_to_test_all"] = _pair_main_reading_verdict(main_ctrl_e4b["final_layer"], main_ctrl_31b["final_layer"], "fit_to_test", "test_all")

    e4b_first_pass = _summarize_first_passing_depth(
        main_ctrl_e4b,
        [
            ("d30", 30.0, 12, main_ctrl_e4b["by_depth_grid"]["d30"]),
            ("d38_mid_L16", 40.48, e4b_mid_l, main_ctrl_e4b["mid_band_single_layer"]),
            ("d50", 50.0, 20, main_ctrl_e4b["by_depth_grid"]["d50"]),
            ("d70", 70.0, 29, main_ctrl_e4b["by_depth_grid"]["d70"]),
            ("d85", 85.0, 35, main_ctrl_e4b["by_depth_grid"]["d85"]),
            ("d100_final_L41", 100.0, STUDENT_FINAL_LAYER, main_ctrl_e4b["final_layer"]),
        ],
        "google/gemma-4-E4B",
    )
    t31b_first_pass = _summarize_first_passing_depth(
        main_ctrl_31b,
        [
            ("d30", 30.0, 18, main_ctrl_31b["by_depth_grid"]["d30"]),
            ("d50", 50.0, 30, main_ctrl_31b["by_depth_grid"]["d50"]),
            ("d52_mid_L31", 53.33, t31b_mid_l, main_ctrl_31b["mid_band_single_layer"]),
            ("d70", 70.0, 41, main_ctrl_31b["by_depth_grid"]["d70"]),
            ("d85", 85.0, 50, main_ctrl_31b["by_depth_grid"]["d85"]),
            ("d100_final_L59", 100.0, TEACHER_FINAL_LAYER, main_ctrl_31b["final_layer"]),
        ],
        "google/gemma-4-31B",
    )

    probes_report["eq_tok_operand_and_prev_val_controls"] = {
        "source_directive": "AUTHOR'S REPLIES 2026-12-03 12:20 PT, 12:37 PT, 12:41 PT, 13:08 PT, & 13:18 PT (operand-only, position-only, recent3-only, & shuffled-state+operand+position+recent3 baselines; [states + operand] - operand on running_val stays unchanged with recency overlap reported; prev_val recall vs shuffled-state+op+pos+recent3 primary & position-only secondary; depth of first passing main reading including final layer)",
        "position": "eq_tok",
        "operand_feature_note": "Primary operand baseline (`operand_joint_29d`) encodes [sign_onehot(2), digit_onehot(9), sign_x_digit_onehot(18)] (rank 18, spanning ALL functions of (sign, digit) including signed +-digit so nonlinear sign*digit composition on the current line cannot falsely beat operand alone); literal additive [sign_onehot(2), digit_onehot(9)] (`operand_add_11d`) is reported alongside as sensitivity. The running_val `[states + operand] - operand` check stays unchanged per 13:18 PT Pt 3, with its recency overlap and recency-only baseline score reported.",
        "position_feature_note": "Position-only baseline encodes [chain_step_idx, trace_line_idx, chain_length], standardized strictly on training rows only.",
        "recent3_feature_note": "Last-3-written-values recency covariate (`recent3`, 13:18 PT Pt 1) encodes one-hot indicators per slot (last-1, last-2, last-3 written values by text order: problem init values + prior trace values; train-only vocab + explicit missing/OOV bin) PLUS train-standardized numeric `(last1, last2, last3, missing3)` built from those exact 3 written values so fit_to_test covers out-of-range L=6..16 values (`[-78..80]`) without high-DOF one-hot shrinkage leak.",
        "shuffled_state_recall_note": "Primary referenced-variable recall (`prev_val`) compares `[states + operand_joint_29d + pos_3d + recent3]` against the exact same model with the state rows SHUFFLED (`[SHUFFLED(states) + operand_joint_29d + pos_3d + recent3]`, same unshuffled operand, position, & recent3 columns), removing both bounded-value operand leak and recent-digit recency shortcut. Position-only comparison (`states_alone - position_only`) is kept beside it as a secondary row.",
        "t1c_recency_audit": {
            "fit": fit_meta["recency_audit"],
            "test": test_meta["recency_audit"],
        },
        "shared_baselines": {
            "fit_5fold_cv": base_fit_cv["summary_json"],
            "test_5fold_cv": base_test_cv["summary_json"],
            "fit_to_test": base_f2t["summary_json"],
        },
        "depth_of_first_passing_main_reading": {
            "pre_run_prediction_2026_12_03_1308pt": "E4B's running-value state will be weak or unreadable at d50/d70 and appear by d85 or the final layer, even though its final-layer digit accuracy is high (on the other setup, a Gemma model predicted the digit at 0.968 with no readable state at 50-70%). 31B may show it earlier.",
            "student_e4b": e4b_first_pass,
            "teacher_31b": t31b_first_pass,
        },
        "elapsed_s": round(time.time() - t_ctrl0, 1),
        "main_r1c_reading_two_model_summary": main_two_model_summary,
        "student_e4b": main_ctrl_e4b,
        "teacher_31b": main_ctrl_31b,
    }
    mc_mb = main_two_model_summary["mid_band_L16_vs_L31_fit_5fold_cv"]["revised_locked_reading_2026_12_03_1237pt"]
    e4b_fp_fit = e4b_first_pass["protocols"]["fit_5fold_cv"]["first_depth_passing_main_reading"]
    e4b_fp_f2t = e4b_first_pass["protocols"]["fit_to_test_all"]["first_depth_passing_main_reading"]
    t31b_fp_fit = t31b_first_pass["protocols"]["fit_5fold_cv"]["first_depth_passing_main_reading"]
    print(
        f"  [MAIN_CTRL:eq_tok] DONE in {probes_report['eq_tok_operand_and_prev_val_controls']['elapsed_s']}s | "
        f"mid_band fit_5fold: E4B(dVal={mc_mb['e4b_delta_val_vs_op_r2']:+.4f}, dPrev_shuf={mc_mb['e4b_delta_prev_vs_shuf_r2']:+.4f}) "
        f"31B(dVal={mc_mb.get('t31b_delta_val_vs_op_r2')}, dPrev_shuf={mc_mb.get('t31b_delta_prev_vs_shuf_r2')}) -> {mc_mb['verdict_carries_running_value']} | "
        f"[FIRST_PASS_DEPTH] E4B(fit={e4b_fp_fit}, f2t={e4b_fp_f2t}) 31B(fit={t31b_fp_fit})",
        flush=True,
    )

    # 5) 12-Band (12 x 32 = 384 PCs) Quiet-vs-Loud PCA Readout at `eq_tok` (Author's Replies 11:56/12:20/12:37/12:41 PT;
    #    ZERO additional forward passes; reported on BOTH T1c-variance bands AND public-domain Gutenberg general-text bands!)
    print("[ITEM167_R1C] Running 12-band (12x32 PCA) quiet-vs-loud readout at eq_tok (T1c basis + public-domain general-text basis)...", flush=True)
    t_pca0 = time.time()

    pca12_e4b: dict[str, Any] = {"by_depth_grid": {}, "mid_band_single_layer": {}, "band_concat_L14_19": {}}
    pca12_31b: dict[str, Any] = {"by_depth_grid": {}, "mid_band_single_layer": {}, "band_concat_L29_33": {}}

    for dp, sl, tl in zip(R0.DEPTH_GRID_PCTS, R1.STUDENT_DEPTH_GRID_LAYERS, R0.TEACHER_DEPTH_GRID_LAYERS):
        print(f"  [PCA12:eq_tok:t1c_basis] E4B d{dp} (L{sl})...", flush=True)
        pca12_e4b["by_depth_grid"][f"d{dp}"] = {
            "depth_pct": int(dp),
            "layer": int(sl),
            "fit_5fold_cv": _run_pca_12band_cv5(e4b_eq_fit[sl], fit_meta, base_fit_cv, seed_base=168100 + dp),
            "fit_to_test": _run_pca_12band_fit_to_test(e4b_eq_fit[sl], fit_meta, e4b_eq_test[sl], test_meta, base_f2t, seed_base=168200 + dp),
        }
        if t31b_eq_test is not None:
            print(f"  [PCA12:eq_tok:t1c_basis] 31B d{dp} (L{tl})...", flush=True)
            pca12_31b["by_depth_grid"][f"d{dp}"] = {
                "depth_pct": int(dp),
                "layer": int(tl),
                "fit_5fold_cv": _run_pca_12band_cv5(t31b_eq_fit[tl], fit_meta, base_fit_cv, seed_base=168300 + dp),
                "fit_to_test": _run_pca_12band_fit_to_test(t31b_eq_fit[tl], fit_meta, t31b_eq_test[tl], test_meta, base_f2t, seed_base=168400 + dp),
            }
        elif tl in t31b_eq_fit:
            print(f"  [PCA12:eq_tok:t1c_basis] 31B d{dp} (L{tl}, fit_5fold_cv from saved R0 pack)...", flush=True)
            pca12_31b["by_depth_grid"][f"d{dp}"] = {
                "depth_pct": int(dp),
                "layer": int(tl),
                "fit_5fold_cv": _run_pca_12band_cv5(t31b_eq_fit[tl], fit_meta, base_fit_cv, seed_base=168300 + dp),
                "fit_to_test": "PENDING_NEXT_G4_SESSION_FULL_G4_MODE",
            }
        else:
            pca12_31b["by_depth_grid"][f"d{dp}"] = "PENDING_NEXT_G4_SESSION_FULL_G4_MODE"

    # Matched single mid-band layers (E4B L16 vs 31B L31 — both available immediately in band_e4b_only!)
    print(f"  [PCA12:eq_tok:t1c_basis] Mid-band single layers E4B L{e4b_mid_l} & 31B L{t31b_mid_l}...", flush=True)
    pca12_e4b["mid_band_single_layer"] = {
        "layer": e4b_mid_l,
        "fit_5fold_cv": _run_pca_12band_cv5(e4b_eq_fit[e4b_mid_l], fit_meta, base_fit_cv, seed_base=168510),
        "fit_to_test": _run_pca_12band_fit_to_test(e4b_eq_fit[e4b_mid_l], fit_meta, e4b_eq_test[e4b_mid_l], test_meta, base_f2t, seed_base=168520),
    }
    pca12_31b["mid_band_single_layer"] = {
        "layer": t31b_mid_l,
        "fit_5fold_cv": _run_pca_12band_cv5(t31b_eq_fit[t31b_mid_l], fit_meta, base_fit_cv, seed_base=168530),
        "fit_to_test": (
            _run_pca_12band_fit_to_test(t31b_eq_fit[t31b_mid_l], fit_meta, t31b_eq_test[t31b_mid_l], test_meta, base_f2t, seed_base=168540)
            if t31b_eq_test is not None
            else "PENDING_NEXT_G4_SESSION_FULL_G4_MODE"
        ),
    }

    # Matched band-concat (E4B L14..19 vs 31B L29..33)
    print("  [PCA12:eq_tok:t1c_basis] Band concat E4B L14..19 & 31B L29..33...", flush=True)
    pca12_e4b["band_concat_L14_19"] = {
        "layers": list(R1.STUDENT_BAND_157),
        "fit_5fold_cv": _run_pca_12band_cv5(e4b_eq_fit_cat, fit_meta, base_fit_cv, seed_base=168610),
        "fit_to_test": _run_pca_12band_fit_to_test(e4b_eq_fit_cat, fit_meta, e4b_eq_test_cat, test_meta, base_f2t, seed_base=168620),
    }
    if t31b_eq_test_cat is not None:
        t31b_cat_f2t: Any = _run_pca_12band_fit_to_test(t31b_eq_fit_cat, fit_meta, t31b_eq_test_cat, test_meta, base_f2t, seed_base=168640)
        del t31b_eq_test_cat
    else:
        t31b_cat_f2t = "PENDING_NEXT_G4_SESSION_FULL_G4_MODE"
    pca12_31b["band_concat_L29_33"] = {
        "layers": list(R0.TEACHER_BAND_157),
        "fit_5fold_cv": _run_pca_12band_cv5(t31b_eq_fit_cat, fit_meta, base_fit_cv, seed_base=168630),
        "fit_to_test": t31b_cat_f2t,
    }
    del e4b_eq_fit_cat, e4b_eq_test_cat, t31b_eq_fit_cat

    def _pair_reading_verdict(e4b_blk: dict[str, Any], t31b_blk: Any, proto: str, sub: str | None) -> dict[str, Any]:
        out_v: dict[str, Any] = {}
        for smode in ("raw", "whitened"):
            eb = e4b_blk[proto][smode] if sub is None else e4b_blk[proto][smode][sub]
            er_rev = eb["referee_reading_check"]["revised_locked_reading_2026_12_03_1237pt"]
            er_sec = eb["referee_reading_check"]["secondary_position_only_recall_reading_1220pt"]
            er_old = eb["referee_reading_check"]["superseded_old_reading_2026_12_03_1156pt"]
            e_b1_dval = eb["bands"]["band_01"]["fast_state_step_value_plus_operand_vs_operand_joint_29d"]["delta_r2"]
            if isinstance(t31b_blk, dict) and isinstance(t31b_blk.get(proto), dict):
                tb = t31b_blk[proto][smode] if sub is None else t31b_blk[proto][smode][sub]
                tr_rev = tb["referee_reading_check"]["revised_locked_reading_2026_12_03_1237pt"]
                tr_sec = tb["referee_reading_check"]["secondary_position_only_recall_reading_1220pt"]
                tr_old = tb["referee_reading_check"]["superseded_old_reading_2026_12_03_1156pt"]
                t_b1_dval = tb["bands"]["band_01"]["fast_state_step_value_plus_operand_vs_operand_joint_29d"]["delta_r2"]
                both_rev_mean = bool(er_rev["meets_single_model_criterion_r2_mean_of_bands_9_12"] and tr_rev["meets_single_model_criterion_r2_mean_of_bands_9_12"])
                both_rev_concat = bool(er_rev["meets_single_model_criterion_r2_concat_128d"] and tr_rev["meets_single_model_criterion_r2_concat_128d"])
                both_rev_add11 = bool(er_rev["meets_single_model_criterion_r2_mean_add11_sensitivity"] and tr_rev["meets_single_model_criterion_r2_mean_add11_sensitivity"])
                both_rev_ex = bool(er_rev["meets_single_model_criterion_exact_round_acc_mean_of_bands_9_12"] and tr_rev["meets_single_model_criterion_exact_round_acc_mean_of_bands_9_12"])
                both_sec_mean = bool(er_sec["meets_single_model_criterion_r2_mean_of_bands_9_12"] and tr_sec["meets_single_model_criterion_r2_mean_of_bands_9_12"])
                both_old_mean = bool(er_old["meets_single_model_criterion_r2_mean_of_bands_9_12"] and tr_old["meets_single_model_criterion_r2_mean_of_bands_9_12"])
                both_old_concat = bool(er_old["meets_single_model_criterion_r2_concat_128d"] and tr_old["meets_single_model_criterion_r2_concat_128d"])
                out_v[smode] = {
                    "revised_locked_reading_2026_12_03_1237pt": {
                        "e4b_loud_b1_delta_val_vs_op_r2": e_b1_dval,
                        "e4b_quiet_delta_val_vs_op_r2": er_rev["quiet_bands_09_12_mean_delta_val_vs_op_joint_29d_r2"],
                        "e4b_loud_b1_delta_prev_vs_shuf_r2": er_rev["loudest_band_01_delta_prev_r2"],
                        "e4b_quiet_delta_prev_vs_shuf_r2": er_rev["quiet_bands_09_12_mean_delta_prev_r2"],
                        "e4b_cond_a": er_rev["cond_a_adds_to_operand_joint_29d_r2_ci95"],
                        "e4b_cond_b": er_rev["cond_b_prev_beats_baseline_r2_ci95"],
                        "e4b_cond_c": er_rev["cond_c_quiet_ge_half_band01_on_prev_r2"],
                        "e4b_meets_revised_r2_mean": er_rev["meets_single_model_criterion_r2_mean_of_bands_9_12"],
                        "t31b_loud_b1_delta_val_vs_op_r2": t_b1_dval,
                        "t31b_quiet_delta_val_vs_op_r2": tr_rev["quiet_bands_09_12_mean_delta_val_vs_op_joint_29d_r2"],
                        "t31b_loud_b1_delta_prev_vs_shuf_r2": tr_rev["loudest_band_01_delta_prev_r2"],
                        "t31b_quiet_delta_prev_vs_shuf_r2": tr_rev["quiet_bands_09_12_mean_delta_prev_r2"],
                        "t31b_cond_a": tr_rev["cond_a_adds_to_operand_joint_29d_r2_ci95"],
                        "t31b_cond_b": tr_rev["cond_b_prev_beats_baseline_r2_ci95"],
                        "t31b_cond_c": tr_rev["cond_c_quiet_ge_half_band01_on_prev_r2"],
                        "t31b_meets_revised_r2_mean": tr_rev["meets_single_model_criterion_r2_mean_of_bands_9_12"],
                        "both_models_meet_revised_r2_mean": both_rev_mean,
                        "both_models_meet_revised_r2_concat_128d": both_rev_concat,
                        "both_models_meet_revised_r2_mean_add11_sensitivity": both_rev_add11,
                        "both_models_meet_revised_exact_round_acc_mean": both_rev_ex,
                        "verdict_r2_mean": "QUIET_DIRECTIONS_CARRY_REASONING_STATE" if both_rev_mean else "NOT_MET",
                    },
                    "secondary_position_only_recall_reading_1220pt": {
                        "e4b_quiet_delta_prev_vs_pos_r2": er_sec["quiet_bands_09_12_mean_delta_prev_r2"],
                        "e4b_loud_b1_delta_prev_vs_pos_r2": er_sec["loudest_band_01_delta_prev_r2"],
                        "e4b_meets_secondary_r2_mean": er_sec["meets_single_model_criterion_r2_mean_of_bands_9_12"],
                        "t31b_quiet_delta_prev_vs_pos_r2": tr_sec["quiet_bands_09_12_mean_delta_prev_r2"],
                        "t31b_loud_b1_delta_prev_vs_pos_r2": tr_sec["loudest_band_01_delta_prev_r2"],
                        "t31b_meets_secondary_r2_mean": tr_sec["meets_single_model_criterion_r2_mean_of_bands_9_12"],
                        "both_models_meet_secondary_r2_mean": both_sec_mean,
                    },
                    "superseded_old_reading_2026_12_03_1156pt": {
                        "status": SUPERSEDED_TAG,
                        "e4b_quiet_mean_r2": er_old["quiet_bands_09_12_mean_r2"],
                        "e4b_loud_b1_r2": er_old["loudest_band_01_r2"],
                        "t31b_quiet_mean_r2": tr_old["quiet_bands_09_12_mean_r2"],
                        "t31b_loud_b1_r2": tr_old["loudest_band_01_r2"],
                        "both_models_meet_superseded_r2_mean": both_old_mean,
                        "both_models_meet_superseded_r2_concat_128d": both_old_concat,
                        "verdict_r2_mean_superseded": "QUIET_DIRECTIONS_CARRY_REASONING_STATE" if both_old_mean else "NOT_MET",
                    },
                }
                if "spread_check_20_random_32d" in eb and "spread_check_20_random_32d" in tb:
                    es, ts = eb["spread_check_20_random_32d"], tb["spread_check_20_random_32d"]
                    out_v[smode]["spread_check_20_random_32d"] = {
                        "e4b_check_a_val": {
                            "band_01": es["check_a_running_val_vs_op_joint_29d"]["band_01_delta_r2"],
                            "bands_09_12_mean": es["check_a_running_val_vs_op_joint_29d"]["bands_09_12_mean_delta_r2"],
                            "rand20_median": es["check_a_running_val_vs_op_joint_29d"]["random_20_median_delta_r2"],
                            "rand20_range": es["check_a_running_val_vs_op_joint_29d"]["random_20_range_delta_r2"],
                            "label": es["check_a_running_val_vs_op_joint_29d"]["quiet_bands_09_12_mean_label"],
                        },
                        "e4b_check_b_prev": {
                            "band_01": es["check_b_prev_val_vs_shuffled_primary"]["band_01_delta_r2"],
                            "bands_09_12_mean": es["check_b_prev_val_vs_shuffled_primary"]["bands_09_12_mean_delta_r2"],
                            "rand20_median": es["check_b_prev_val_vs_shuffled_primary"]["random_20_median_delta_r2"],
                            "rand20_range": es["check_b_prev_val_vs_shuffled_primary"]["random_20_range_delta_r2"],
                            "label": es["check_b_prev_val_vs_shuffled_primary"]["quiet_bands_09_12_mean_label"],
                        },
                        "e4b_overall_label": es["locked_spread_interpretation_2026_12_03_1308pt"]["overall_label"],
                        "t31b_check_a_val": {
                            "band_01": ts["check_a_running_val_vs_op_joint_29d"]["band_01_delta_r2"],
                            "bands_09_12_mean": ts["check_a_running_val_vs_op_joint_29d"]["bands_09_12_mean_delta_r2"],
                            "rand20_median": ts["check_a_running_val_vs_op_joint_29d"]["random_20_median_delta_r2"],
                            "rand20_range": ts["check_a_running_val_vs_op_joint_29d"]["random_20_range_delta_r2"],
                            "label": ts["check_a_running_val_vs_op_joint_29d"]["quiet_bands_09_12_mean_label"],
                        },
                        "t31b_check_b_prev": {
                            "band_01": ts["check_b_prev_val_vs_shuffled_primary"]["band_01_delta_r2"],
                            "bands_09_12_mean": ts["check_b_prev_val_vs_shuffled_primary"]["bands_09_12_mean_delta_r2"],
                            "rand20_median": ts["check_b_prev_val_vs_shuffled_primary"]["random_20_median_delta_r2"],
                            "rand20_range": ts["check_b_prev_val_vs_shuffled_primary"]["random_20_range_delta_r2"],
                            "label": ts["check_b_prev_val_vs_shuffled_primary"]["quiet_bands_09_12_mean_label"],
                        },
                        "t31b_overall_label": ts["locked_spread_interpretation_2026_12_03_1308pt"]["overall_label"],
                    }
            else:
                out_v[smode] = {
                    "revised_locked_reading_2026_12_03_1237pt": {
                        "e4b_loud_b1_delta_val_vs_op_r2": e_b1_dval,
                        "e4b_quiet_delta_val_vs_op_r2": er_rev["quiet_bands_09_12_mean_delta_val_vs_op_joint_29d_r2"],
                        "e4b_loud_b1_delta_prev_vs_shuf_r2": er_rev["loudest_band_01_delta_prev_r2"],
                        "e4b_quiet_delta_prev_vs_shuf_r2": er_rev["quiet_bands_09_12_mean_delta_prev_r2"],
                        "e4b_cond_a": er_rev["cond_a_adds_to_operand_joint_29d_r2_ci95"],
                        "e4b_cond_b": er_rev["cond_b_prev_beats_baseline_r2_ci95"],
                        "e4b_cond_c": er_rev["cond_c_quiet_ge_half_band01_on_prev_r2"],
                        "e4b_meets_revised_r2_mean": er_rev["meets_single_model_criterion_r2_mean_of_bands_9_12"],
                        "t31b_status": "PENDING_NEXT_G4_SESSION_FULL_G4_MODE",
                        "verdict_r2_mean": "PARTIAL_E4B_ONLY_PENDING_31B_G4",
                    },
                    "secondary_position_only_recall_reading_1220pt": {
                        "e4b_quiet_delta_prev_vs_pos_r2": er_sec["quiet_bands_09_12_mean_delta_prev_r2"],
                        "e4b_loud_b1_delta_prev_vs_pos_r2": er_sec["loudest_band_01_delta_prev_r2"],
                        "e4b_meets_secondary_r2_mean": er_sec["meets_single_model_criterion_r2_mean_of_bands_9_12"],
                        "t31b_status": "PENDING_NEXT_G4_SESSION_FULL_G4_MODE",
                    },
                    "superseded_old_reading_2026_12_03_1156pt": {
                        "status": SUPERSEDED_TAG,
                        "e4b_quiet_mean_r2": er_old["quiet_bands_09_12_mean_r2"],
                        "e4b_loud_b1_r2": er_old["loudest_band_01_r2"],
                        "t31b_status": "PENDING_NEXT_G4_SESSION_FULL_G4_MODE",
                    },
                }
                if "spread_check_20_random_32d" in eb:
                    es = eb["spread_check_20_random_32d"]
                    out_v[smode]["spread_check_20_random_32d"] = {
                        "e4b_check_a_val": {
                            "band_01": es["check_a_running_val_vs_op_joint_29d"]["band_01_delta_r2"],
                            "bands_09_12_mean": es["check_a_running_val_vs_op_joint_29d"]["bands_09_12_mean_delta_r2"],
                            "rand20_median": es["check_a_running_val_vs_op_joint_29d"]["random_20_median_delta_r2"],
                            "rand20_range": es["check_a_running_val_vs_op_joint_29d"]["random_20_range_delta_r2"],
                            "label": es["check_a_running_val_vs_op_joint_29d"]["quiet_bands_09_12_mean_label"],
                        },
                        "e4b_check_b_prev": {
                            "band_01": es["check_b_prev_val_vs_shuffled_primary"]["band_01_delta_r2"],
                            "bands_09_12_mean": es["check_b_prev_val_vs_shuffled_primary"]["bands_09_12_mean_delta_r2"],
                            "rand20_median": es["check_b_prev_val_vs_shuffled_primary"]["random_20_median_delta_r2"],
                            "rand20_range": es["check_b_prev_val_vs_shuffled_primary"]["random_20_range_delta_r2"],
                            "label": es["check_b_prev_val_vs_shuffled_primary"]["quiet_bands_09_12_mean_label"],
                        },
                        "e4b_overall_label": es["locked_spread_interpretation_2026_12_03_1308pt"]["overall_label"],
                        "t31b_status": "PENDING_NEXT_G4_SESSION_FULL_G4_MODE",
                    }
        return out_v

    two_model_summary: dict[str, Any] = {
        "mid_band_L16_vs_L31_fit_5fold_cv": _pair_reading_verdict(pca12_e4b["mid_band_single_layer"], pca12_31b["mid_band_single_layer"], "fit_5fold_cv", None),
        "band_concat_L14_19_vs_L29_33_fit_5fold_cv": _pair_reading_verdict(pca12_e4b["band_concat_L14_19"], pca12_31b["band_concat_L29_33"], "fit_5fold_cv", None),
        "mid_band_L16_vs_L31_fit_to_test_all": _pair_reading_verdict(pca12_e4b["mid_band_single_layer"], pca12_31b["mid_band_single_layer"], "fit_to_test", "test_all"),
        "band_concat_L14_19_vs_L29_33_fit_to_test_all": _pair_reading_verdict(pca12_e4b["band_concat_L14_19"], pca12_31b["band_concat_L29_33"], "fit_to_test", "test_all"),
    }
    for dp in R0.DEPTH_GRID_PCTS:
        two_model_summary[f"depth_d{dp}_fit_5fold_cv"] = _pair_reading_verdict(pca12_e4b["by_depth_grid"][f"d{dp}"], pca12_31b["by_depth_grid"][f"d{dp}"], "fit_5fold_cv", None)
        two_model_summary[f"depth_d{dp}_fit_to_test_all"] = _pair_reading_verdict(pca12_e4b["by_depth_grid"][f"d{dp}"], pca12_31b["by_depth_grid"][f"d{dp}"], "fit_to_test", "test_all")

    # 5b) Public-Domain General-Text-Variance PCA Basis (Author's Replies 12:37 PT Pt 3 & 12:41 PT Pt 2)
    #     Auto-discovers cached Sec 4.1 base-model states (STRICTLY slicing 2,399 public-domain Project Gutenberg
    #     passages = 13,936 states; excluding `proc` and OASST2 `chat`). Zero new forward passes!
    def _find_gt_npz(explicit_p: Path | None, fname: str) -> Path | None:
        if explicit_p is not None:
            return explicit_p if explicit_p.exists() else None
        for cand in (
            repo_root.parent / "partb_gpu_states" / "sec41_states" / fname,
            Path.home() / "systemone" / "partb_gpu_states" / "sec41_states" / fname,
        ):
            if cand.exists():
                return cand
        return None

    e4b_gt_path = _find_gt_npz(args.e4b_general_text_npz, "sec41_states_gemma4_e4b_base.npz")
    t31b_gt_path = _find_gt_npz(args.t31b_general_text_npz, "sec41_states_gemma4_31b_base.npz")
    gt_basis_report: dict[str, Any] = {
        "basis_caveat_and_limitations": (
            "Bands ranked by variance on T1c put the running value in loud bands almost by construction. "
            "To remove task-variance circularity, we ALSO evaluate the exact same 12-band readout on PCA bases "
            "fitted strictly on 2,399 public-domain Project Gutenberg passages (13,936 clause-end states: "
            "gut [0:1199] + myth [2398:3598], strictly excluding `proc` and OASST2 `chat`) from the cached "
            "Section 4.1 base-model extractions (`google/gemma-4-E4B` and `google/gemma-4-31B`, matched layers "
            "d30/50/70/85). Limitation: cached general-text states exist at depth-grid layers d30/50/70/85 "
            "(E4B L12/20/29/35, 31B L18/30/41/50), NOT at mid-band L16/L31 or band_concat L14..19/L29..33; "
            "in `--mode band_e4b_only`, 31B general-text-basis states cover d50 (L30) on fit_5fold_cv (giving a "
            "complete two-model d50 general-text verdict immediately), while 31B d30/70/85 and fit_to_test complete in `--mode full_g4`."
        ),
        "e4b_general_text_npz_name": e4b_gt_path.name if e4b_gt_path is not None else None,
        "e4b_general_text_npz_sha256": None,
        "t31b_general_text_npz_name": t31b_gt_path.name if t31b_gt_path is not None else None,
        "t31b_general_text_npz_sha256": None,
        "student_e4b_by_depth_grid": {},
        "teacher_31b_by_depth_grid": {},
        "referee_reading_two_model_summary_general_text_basis": {},
    }
    if e4b_gt_path is not None:
        print(f"  [PCA12:eq_tok:gt_basis] Loading public-domain Gutenberg PCA bases for E4B ({e4b_gt_path.name})...", flush=True)
        e4b_gt_sha, e4b_gt_bases = _load_pd_gutenberg_general_text_bases(e4b_gt_path, R0.DEPTH_GRID_PCTS)
        gt_basis_report["e4b_general_text_npz_sha256"] = e4b_gt_sha
        for dp, sl in zip(R0.DEPTH_GRID_PCTS, R1.STUDENT_DEPTH_GRID_LAYERS):
            print(f"  [PCA12:eq_tok:gt_basis] E4B d{dp} (L{sl})...", flush=True)
            gt_basis_report["student_e4b_by_depth_grid"][f"d{dp}"] = {
                "depth_pct": int(dp),
                "layer": int(sl),
                "n_pd_gutenberg_passages": int(e4b_gt_bases[dp]["n_pd_passages"]),
                "n_pd_gutenberg_states": int(e4b_gt_bases[dp]["n_gt_states"]),
                "fit_5fold_cv": _run_pca_12band_cv5(e4b_eq_fit[sl], fit_meta, base_fit_cv, seed_base=178100 + dp, ext_basis=e4b_gt_bases[dp]),
                "fit_to_test": _run_pca_12band_fit_to_test(e4b_eq_fit[sl], fit_meta, e4b_eq_test[sl], test_meta, base_f2t, seed_base=178200 + dp, ext_basis=e4b_gt_bases[dp]),
            }
        del e4b_gt_bases
    else:
        gt_basis_report["student_e4b_by_depth_grid"] = "GENERAL_TEXT_CACHE_NOT_PRESENT_LIMITATION_NOTED"

    if t31b_gt_path is not None:
        avail_31b_depths = tuple(
            int(dp) for dp, tl in zip(R0.DEPTH_GRID_PCTS, R0.TEACHER_DEPTH_GRID_LAYERS)
            if (t31b_eq_test is not None) or (tl in t31b_eq_fit)
        )
        print(f"  [PCA12:eq_tok:gt_basis] Loading public-domain Gutenberg PCA bases for 31B ({t31b_gt_path.name}, depths={avail_31b_depths})...", flush=True)
        t31b_gt_sha, t31b_gt_bases = _load_pd_gutenberg_general_text_bases(t31b_gt_path, avail_31b_depths)
        gt_basis_report["t31b_general_text_npz_sha256"] = t31b_gt_sha
        for dp, tl in zip(R0.DEPTH_GRID_PCTS, R0.TEACHER_DEPTH_GRID_LAYERS):
            if t31b_eq_test is not None:
                print(f"  [PCA12:eq_tok:gt_basis] 31B d{dp} (L{tl})...", flush=True)
                gt_basis_report["teacher_31b_by_depth_grid"][f"d{dp}"] = {
                    "depth_pct": int(dp),
                    "layer": int(tl),
                    "n_pd_gutenberg_passages": int(t31b_gt_bases[dp]["n_pd_passages"]),
                    "n_pd_gutenberg_states": int(t31b_gt_bases[dp]["n_gt_states"]),
                    "fit_5fold_cv": _run_pca_12band_cv5(t31b_eq_fit[tl], fit_meta, base_fit_cv, seed_base=178300 + dp, ext_basis=t31b_gt_bases[dp]),
                    "fit_to_test": _run_pca_12band_fit_to_test(t31b_eq_fit[tl], fit_meta, t31b_eq_test[tl], test_meta, base_f2t, seed_base=178400 + dp, ext_basis=t31b_gt_bases[dp]),
                }
            elif tl in t31b_eq_fit:
                print(f"  [PCA12:eq_tok:gt_basis] 31B d{dp} (L{tl}, fit_5fold_cv from saved R0 pack)...", flush=True)
                gt_basis_report["teacher_31b_by_depth_grid"][f"d{dp}"] = {
                    "depth_pct": int(dp),
                    "layer": int(tl),
                    "n_pd_gutenberg_passages": int(t31b_gt_bases[dp]["n_pd_passages"]),
                    "n_pd_gutenberg_states": int(t31b_gt_bases[dp]["n_gt_states"]),
                    "fit_5fold_cv": _run_pca_12band_cv5(t31b_eq_fit[tl], fit_meta, base_fit_cv, seed_base=178300 + dp, ext_basis=t31b_gt_bases[dp]),
                    "fit_to_test": "PENDING_NEXT_G4_SESSION_FULL_G4_MODE",
                }
            else:
                gt_basis_report["teacher_31b_by_depth_grid"][f"d{dp}"] = "PENDING_NEXT_G4_SESSION_FULL_G4_MODE"
        del t31b_gt_bases
    else:
        gt_basis_report["teacher_31b_by_depth_grid"] = "GENERAL_TEXT_CACHE_NOT_PRESENT_LIMITATION_NOTED"

    if isinstance(gt_basis_report["student_e4b_by_depth_grid"], dict):
        t31b_gt_d = gt_basis_report["teacher_31b_by_depth_grid"]
        for dp in R0.DEPTH_GRID_PCTS:
            t_blk = t31b_gt_d.get(f"d{dp}") if isinstance(t31b_gt_d, dict) else None
            gt_basis_report["referee_reading_two_model_summary_general_text_basis"][f"depth_d{dp}_fit_5fold_cv"] = _pair_reading_verdict(
                gt_basis_report["student_e4b_by_depth_grid"][f"d{dp}"], t_blk, "fit_5fold_cv", None
            )
            gt_basis_report["referee_reading_two_model_summary_general_text_basis"][f"depth_d{dp}_fit_to_test_all"] = _pair_reading_verdict(
                gt_basis_report["student_e4b_by_depth_grid"][f"d{dp}"], t_blk, "fit_to_test", "test_all"
            )

    pca12_report = {
        "source_directive": "AUTHOR'S REPLIES 2026-12-03 11:56 PT, 12:20 PT, 12:37 PT, 12:41 PT, & 13:08 PT (12-band PCA readout + operand-control + shuffled-band prev_val recall + public-domain Gutenberg general-text basis + 20-random-32D spread check; zero new forward passes; pre-committed before R1c runs)",
        "position": "eq_tok",
        "n_bands": PCA_BAND_N_BANDS,
        "pcs_per_band": PCA_BAND_WIDTH,
        "total_pcs": PCA_BAND_TOTAL_PCS,
        "quiet_third_bands_1indexed": list(PCA_QUIET_THIRD_BANDS),
        "pca_and_whitening_fit_scope": "strictly train rows only (fit split for fit_to_test; outer fold train split for fit_5fold_cv); for general-text basis, orthogonal basis fixed on 2,399 public-domain Project Gutenberg passages while T1c centering & whitening std fit strictly on T1c train rows only",
        "shared_baselines_note": "Uses the EXACT same CV folds, inner folds, operand-only, position-only, & shuffled-band baselines, and 2,000 problem-grouped bootstrap draws as `b_running_value_probes_by_position.eq_tok_operand_and_prev_val_controls`.",
        "pre_run_prediction_2026_12_03_1241pt": "On T1c-variance bands, the running value will sit mainly in band_01 (replicating the other setup where Llama reached 0.997 in its loudest 32 task-variance directions and quiet bands were at chance). The informative readings are the general-text-basis bands and whether E4B's state is readable at all.",
        "spread_check_rule_locked_2026_12_03_1308pt": "In the general-text basis, run both checks on 20 random 32-direction subsets of the top-384 using the same draws; report median and range beside band_01 and bands 9-12. Locked interpretation: 'quiet directions are special' ONLY IF bands 9-12 exceed the random range; 'spread' if they sit inside it.",
        "targets": {
            "fast_state_step_value_plus_operand_vs_operand_joint_29d": "PRIMARY operand-controlled fast-state contrast (unchanged per 13:18 PT Pt 3): probe([band + operand_joint_29d]) minus probe(operand_joint_29d) on running_val (paired over identical draws; R^2 & exact_round_acc; additive 11D sensitivity alongside; recency overlap & recency-only score reported)",
            "referenced_var_prev_val_vs_shuffled_band_primary": "PRIMARY recall target (12:37 PT + 13:18 PT): probe([band + operand_joint_29d + pos_3d + recent3]) minus probe([SHUFFLED(band) + operand_joint_29d + pos_3d + recent3]) on prev_val (same unshuffled operand, position, & last-3-written-values columns; eliminates both bounded-value operand leak and recency shortcut)",
            "referenced_var_prev_val_vs_position_only_secondary": "SECONDARY recall row (12:20 PT): probe(band alone) minus probe(position_only) on prev_val (kept beside primary shuffled-band+recent3 row for reference)",
            "fast_state_step_value": "unadjusted current step running integer value (kept for continuity & superseded 11:56 PT reading)",
            "slow_context_chain_first_introduced": "text-identifiable chain membership: 1 if step belongs to chain introduced first in problem (interleave[0]), else 0 (exact 50/50 per problem, chance=0.50)",
            "slow_context_chain_is_asked": "text-identifiable goal-relevant chain membership: 1 if step belongs to asked chain, else 0 (exact 50/50 per problem, chance=0.50)",
            "slow_context_same_chain_within_problem_cos": "label-convention-free diagnostic (L>=3): per step, whether mean band cosine to same-chain steps exceeds other-chain steps within the same problem (chance=0.50)",
            "sanity_raw_generator_chain_id_unidentifiable": "raw generator coin-flip chain_id in {0,1} (expected ~0.50; confirms zero generator leakage)",
        },
        "referee_reading_rule_revised_2026_12_03_1237pt_and_1318pt": "quiet directions carry reasoning state ONLY IF bands 9-12 (a) add to the operand for running_val AND (b) predict the referenced variable's value (prev_val) above the same model with the band's rows SHUFFLED (same operand, position, and recent3 last-3-written-values columns, 95% CIs excluding 0), at both models, and at least half as well as band_01 on (b)",
        "referee_reading_rule_secondary_position_only_1220pt": "SECONDARY (position-only recall baseline): bands 9-12 (a) add to operand for running_val AND (b) predict prev_val above position-only (95% CIs > 0), at both models, and >= 0.5*band_01 on (b)",
        "referee_reading_rule_superseded_2026_12_03_1156pt": f"[{SUPERSEDED_TAG}] quiet directions carry reasoning state ONLY IF quietest third of bands (9-12) predicts unadjusted step value above chance with 95% CI excluding chance, at both models, and at least half as well as band_01",
        "elapsed_s": round(time.time() - t_pca0, 1),
        "referee_reading_two_model_summary_t1c_basis": two_model_summary,
        "student_e4b_t1c_basis": pca12_e4b,
        "teacher_31b_t1c_basis": pca12_31b,
        "general_text_basis_pd_gutenberg": gt_basis_report,
    }
    mb_s = two_model_summary["mid_band_L16_vs_L31_fit_5fold_cv"]["raw"]["revised_locked_reading_2026_12_03_1237pt"]
    print(
        f"  [PCA12:eq_tok] DONE in {pca12_report['elapsed_s']}s | T1c mid_band fit_5fold raw (REVISED 12:37 PT): "
        f"E4B(b1_dVal={mb_s['e4b_loud_b1_delta_val_vs_op_r2']:+.4f}, q_dVal={mb_s['e4b_quiet_delta_val_vs_op_r2']:+.4f}, q_dPrev_shuf={mb_s['e4b_quiet_delta_prev_vs_shuf_r2']:+.4f}, b1_dPrev_shuf={mb_s['e4b_loud_b1_delta_prev_vs_shuf_r2']:+.4f}) "
        f"31B(b1_dVal={mb_s.get('t31b_loud_b1_delta_val_vs_op_r2')}, q_dVal={mb_s.get('t31b_quiet_delta_val_vs_op_r2')}, q_dPrev_shuf={mb_s.get('t31b_quiet_delta_prev_vs_shuf_r2')}, b1_dPrev_shuf={mb_s.get('t31b_loud_b1_delta_prev_vs_shuf_r2')}) -> {mb_s['verdict_r2_mean']}",
        flush=True,
    )
    if "depth_d50_fit_5fold_cv" in gt_basis_report["referee_reading_two_model_summary_general_text_basis"]:
        gt_d50 = gt_basis_report["referee_reading_two_model_summary_general_text_basis"]["depth_d50_fit_5fold_cv"]["raw"]["revised_locked_reading_2026_12_03_1237pt"]
        print(
            f"  [PCA12:eq_tok:GT_BASIS] d50 (E4B L20 vs 31B L30) fit_5fold raw (REVISED 12:37 PT): "
            f"E4B(b1_dVal={gt_d50['e4b_loud_b1_delta_val_vs_op_r2']:+.4f}, q_dVal={gt_d50['e4b_quiet_delta_val_vs_op_r2']:+.4f}, q_dPrev_shuf={gt_d50['e4b_quiet_delta_prev_vs_shuf_r2']:+.4f}, b1_dPrev_shuf={gt_d50['e4b_loud_b1_delta_prev_vs_shuf_r2']:+.4f}) "
            f"31B(b1_dVal={gt_d50.get('t31b_loud_b1_delta_val_vs_op_r2')}, q_dVal={gt_d50.get('t31b_quiet_delta_val_vs_op_r2')}, q_dPrev_shuf={gt_d50.get('t31b_quiet_delta_prev_vs_shuf_r2')}, b1_dPrev_shuf={gt_d50.get('t31b_loud_b1_delta_prev_vs_shuf_r2')}) -> {gt_d50['verdict_r2_mean']}",
            flush=True,
        )

    # 6) Model-Own Final-Layer Next-Token Task Accuracy at `eq_tok` & `pv_digit_tok` (Author's Reply 12:41 PT Pt 3; ZERO extra forward passes!)
    e4b_own_acc = _summarize_final_layer_task_accuracy(e4b_ll, "google/gemma-4-E4B")
    t31b_own_acc: Any = (
        _summarize_final_layer_task_accuracy(t31b_ll, "google/gemma-4-31B")
        if t31b_ll is not None
        else {
            "status": "PENDING_NEXT_G4_SESSION_FULL_G4_MODE",
            "note": "In `--mode band_e4b_only`, 31B forward passes are not run (states come from the saved R0 fit pack). For reference, committed R0 (`exploratory_item167_t1c_r0_teacher_report.json`) measured 31B greedy free-generation exact-trace accuracy = 98.5% on fit (985/1000) and 97.9% on test (685/700); exact teacher-forced final-layer per-step next-token accuracy at eq_tok / pv_digit_tok completes in `--mode full_g4`.",
        }
    )
    e4b_fit_own = e4b_own_acc["splits"]["fit"]
    e4b_test_own = e4b_own_acc["splits"]["test"]
    print(
        f"  [MODEL_OWN_ACC:E4B L{e4b_fit_own['final_layer']}] "
        f"fit(eq_sign={e4b_fit_own['eq_tok_sign_token_top1']:.4f}, eq_dig10={e4b_fit_own['eq_tok_restricted_digit_0_9_top1']:.4f}, pv_dig={e4b_fit_own['pv_digit_first_numeral_top1']:.4f}, full_val={e4b_fit_own['full_value_span_top1']:.4f}) | "
        f"test(eq_sign={e4b_test_own['eq_tok_sign_token_top1']:.4f}, eq_dig10={e4b_test_own['eq_tok_restricted_digit_0_9_top1']:.4f}, pv_dig={e4b_test_own['pv_digit_first_numeral_top1']:.4f}, full_val={e4b_test_own['full_value_span_top1']:.4f})",
        flush=True,
    )

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "item": "item167_t1c_r1c_prevalue_probe_cka_logitlens",
        "mode": args.mode,
        "source_directive": "REFEREE NOTE 2026-12-02 20:25 PT Points 2 & 3 + AUTHOR'S REPLIES 2026-12-03 11:56 PT (12-band PCA), 12:20 PT (operand/position baselines & prev_val recall), 12:37 PT (shuffled-band recall, 4 self-tests, general-text basis), 12:41 PT (pre-run prediction & model-own next-token accuracy), 13:08 PT (20-random-32D spread check & first-passing depth including final layer), & 13:18 PT (recent3 last-3-written-values control on both sides of recall, recency audit, & Self-Test 5)",
        "student_training_performed": False,
        "prior_r1_step_end_label": PRIOR_R1_STEP_END_LABEL,
        "prior_r1_report_sha256": "9e67c9c43bb6",
        "position_definitions_and_tokenizer_audit": {
            "eq_tok": "PRIMARY STRICTLY LEAK-FREE PRE-VALUE TOKEN: always 100% identically ' =' (zero current-token value/sign leakage; cur_tok_identity_r2 == 0.0; current-line operand confound controlled via [states + operand] - operand and prev_val recall controlled via [states + operand + pos + recent3] - [SHUFFLED(states) + operand + pos + recent3]).",
            "pv_char_tok": "LITERAL LAST TOKEN BEFORE VALUE'S FIRST TOKEN (digit_toks[0] - 1): next token is value's first char (' -' for neg, '0'..'9' for non-neg). NOTE: Gemma-4 SentencePiece merges ' -' for negatives vs standalone ' ' for non-negatives, so cur_tok (' =' vs ' ') leaks sign(val) with 1-bit R^2 ~ 0.674 — use eq_tok or within-sign subsets for leak-free probes/CKA!",
            "pv_digit_tok": "TOKEN STRICTLY BEFORE FIRST NUMERAL '0'..'9' (' ' for non-neg, ' -' for neg): exact 10-way first-digit logit lens; within-sign subsets ('val >= 0' at ' ', 'val < 0' at ' -') are 100% constant input token (zero sign leakage).",
            "fit_audit": fit_meta["token_leakage_audit"],
            "test_audit": test_meta["token_leakage_audit"],
            "fit_operand_and_prev_val_audit": fit_meta["operand_and_prev_val_audit"],
            "test_operand_and_prev_val_audit": test_meta["operand_and_prev_val_audit"],
            "fit_recency_audit": fit_meta["recency_audit"],
            "test_recency_audit": test_meta["recency_audit"],
        },
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "r0_pack_npz_name": args.r0_pack_npz.name,
        "r0_pack_npz_sha256": r0_pack_sha,
        "e4b_preval_npz_sha256": e4b_npz_sha,
        "t31b_preval_npz_sha256": t31b_npz_sha,
        "t31b_vs_r0_pack_fit_band_max_abs_diff": pack_parity_max_abs_diff,
        "models": {
            "teacher": {
                "hf_id": TEACHER_HF_ID,
                "rev_sha": teacher_rev_sha,
                "band_157": list(R0.TEACHER_BAND_157),
                "depth_grid_layers": list(R0.TEACHER_DEPTH_GRID_LAYERS),
                "depth_grid_and_logit_lens_status": "COMPLETE" if args.mode == "full_g4" else "PENDING_NEXT_G4_SESSION_EXCEPT_D50_L30_FIT_FROM_R0_PACK",
            },
            "student": {
                "hf_id": STUDENT_HF_ID,
                "rev_sha": rev_e4b,
                "band_157": list(R1.STUDENT_BAND_157),
                "depth_grid_layers": list(R1.STUDENT_DEPTH_GRID_LAYERS),
                "depth_grid_and_logit_lens_status": "COMPLETE",
            },
        },
        "computed_step_counts": {
            "fit_n_problems": int(fit_meta["n_problems"]),
            "fit_n_computed_steps": int(fit_meta["n_steps"]),
            "test_n_problems": int(test_meta["n_problems"]),
            "test_n_computed_steps": int(test_meta["n_steps"]),
        },
        "a_cka_by_position": cka_report,
        "b_running_value_probes_by_position": probes_report,
        "c_logit_lens": {
            "student_e4b": e4b_ll,
            "teacher_31b": t31b_ll if t31b_ll is not None else "PENDING_NEXT_G4_SESSION_FULL_G4_MODE",
        },
        "d_eq_tok_pca_12band_quiet_vs_loud": pca12_report,
        "e_model_own_final_layer_task_accuracy": {
            "source_directive": "AUTHOR'S REPLY 2026-12-03 12:41 PT Pt 3 (model-own top-1 next-token accuracy on each step's digit/value from final-layer logits already computed by R1c; zero extra forward passes)",
            "student_e4b": e4b_own_acc,
            "teacher_31b": t31b_own_acc,
        },
        "elapsed_s": round(time.time() - t0_all, 1),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_sha = _sha256_file(args.out_json)
    print(f"[ITEM167_R1C] DONE_OK mode={args.mode} json={args.out_json.name} sha={out_sha[:12]} elapsed_s={report['elapsed_s']}", flush=True)


if __name__ == "__main__":
    main()
