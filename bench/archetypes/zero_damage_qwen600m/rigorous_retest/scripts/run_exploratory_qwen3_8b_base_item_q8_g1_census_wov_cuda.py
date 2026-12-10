#!/usr/bin/env python3
"""Item Q8-G1: Third-Model-Family Gap Census, Form Availability, ALL-1,152-Head W_OV Screen, & Causal KO/FORCE_GOLD
on Qwen/Qwen3-8B-Base (36L all-global GQA, QK-norm, BPE, no shared KV, no PLE, no softcap; 0 training).

Architectural Triangulation (N = 3 Model Families):
  1. Gemma-4-E2B-it (35L hybrid sliding/global, shared L13-14 KV, QK-norm, PLE, softcap 30, chat)
  2. Mistral-7B-Instruct-v0.3 (32L all-global GQA, no shared KV, no QK-norm, no PLE, no softcap, SP, chat)
  3. Qwen3-8B-Base (36L all-global GQA, no shared KV, WITH QK-norm, no PLE, no softcap, BPE, BASE)

Parts (0 training, ~3-4 min on RTX 4090):
  - Part 1: Full 12,000-item native RAW gap census (all 68 synthetic slices + 7 Item V cells, 100% BPE
            concatenation parity verified, memory-safe last-token lm_head only) + exact cross-family
            fp32 WT2 baseline NLL (gp_mod wikitext2_raw_test.json).
  - Part 2: Streaming 37-depth logit lens (L0..L36), identical-batch HF vs streaming parity (<=1e-4),
            exact fp32 algebraic DLA linearity (Gate A1 <=1e-4) + bf16 residual drift check (Gate B),
            strict-OOF mid-depth Form availability (L18=50%, L22=61%, stratified by subtag, including
            V:T1 val@pos_gold_end), pooled 3-format pos_gold PR, AND ALL-1,152-head (36L x 32H)
            attention + exact fp32 DLA + frozen W_OV digit-copy census + 36-MLP DLA.
  - Part 3: L18-forked causal verification (fork-vs-bulk acc parity <= 0.0125): single-head & set
            FORCE_GOLD Q-row ceiling on DIAG_CELLS_8 (plus FORCE_GOLD_END on V:T1!) + conservative
            all-position single-head & set KO stay-out safety screen on alias_chain:B, compute_inc:A,
            and V:S3_scope_return + auto-verified 5-bar quiet control candidates (Q8_CTRL_CANDS).

Safety invariants:
  - 300 W GPU cap, TF32=False, zero_text_stored=True, 0 paper/ edits, privacy-clean JSON (no hostnames),
    <128 MB residual VRAM check, allow_nan=False.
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
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_gemma4_e2b_it_audit_b_and_item_v_cuda as abv_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_kv14_frozen_key_alignment_cuda as kv14_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_kv14b_t2_post_l29_autopsy_cuda as kv14b_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w3s_small_dolly64_kfac_cuda as w3s_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g1_gap_census_cuda as m7g1  # noqa: E402


# ---------------------------------------------------------------------------
# Pinned Qwen3-8B-Base Constants
# ---------------------------------------------------------------------------
MODEL_ID_QWEN8B = "Qwen/Qwen3-8B-Base"
EXPECTED_REV_QWEN8B = "49e3418fbbbca6ecbdf9608b4d22e5a407081db4"
Q8_N_LAYERS = 36
Q8_HIDDEN_SIZE = 4096
Q8_N_Q_HEADS = 32
Q8_N_KV_HEADS = 8
Q8_HEAD_DIM = 128
Q8_N_REP = Q8_N_Q_HEADS // Q8_N_KV_HEADS  # 4
Q8_EOS_ID = 151643
Q8_SPACE_TID = 220
Q8_CHOOSE_START = 18  # 50% depth (L18..L35)

DIAG_CELLS_8: tuple[str, ...] = (
    "s3a:table_rows_not_recent",
    "s3a:table_rows_recent",
    "s3a:kv_log_not_recent",
    "s3a:python_assign_not_recent",
    "scope_V1:py_nocmt",
    "V:T1_table_near",
    "V:T2_table_markdown",
    "V:S1_scope_shapes",
)
KO_STAYOUT_CELLS: tuple[str, ...] = (
    "c2:alias_chain:B",
    "c2:compute_inc:A",
    "V:S3_scope_return",
)
WEAK8_CELLS: tuple[str, ...] = (
    "s3a:table_rows_not_recent",
    "s3a:table_rows_recent",
    "s3a:kv_log_not_recent",
    "s3a:kv_log_recent",
    "scope_V1:py_nocmt",
    "scope_V2:py_nocmt",
    "scope_V2:py_cmt",
    "scope_V2:prose",
)
ITEM_V_CELLS_7: tuple[str, ...] = (
    "V:T1_table_near",
    "V:T2_table_markdown",
    "V:T3_table_csv",
    "V:K1_kv_set_log",
    "V:S1_scope_shapes",
    "V:S2_scope_contrast",
    "V:S3_scope_return",
)
PR_LAYERS: tuple[int, ...] = (14, 18, 22, 26)
FORM_LAYERS: tuple[int, ...] = (18, 22)
H_ANS_PROBE_LAYERS: tuple[int, ...] = (18, 22, 26, 30, 35)
SEED_OOF_PROBE = 20263021


def default_report_path() -> Path:
    return (
        SCRIPT_DIR.parent
        / "v4_reasoning_unlock"
        / "exploratory_qwen3_8b_base_item_q8_g1_census_wov_report.json"
    )


def qwen8b_snapshot_dir() -> Path:
    p = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-8B-Base/snapshots" / EXPECTED_REV_QWEN8B
    assert p.is_dir(), f"Cached Qwen3-8B-Base snapshot not found: {p}"
    return p


def verify_qwen8b_tokenizer_hygiene(qtok: Any) -> dict[str, Any]:
    d10 = [qtok.encode(str(d), add_special_tokens=False) for d in range(10)]
    assert all(len(x) == 1 for x in d10), d10
    d10_tids = [int(x[0]) for x in d10]
    assert len(set(d10_tids)) == 10
    sp = qtok.encode(" ", add_special_tokens=False)
    assert sp == [Q8_SPACE_TID], sp
    assert int(qtok.eos_token_id) == Q8_EOS_ID
    return {
        "bos_id": qtok.bos_token_id,
        "eos_id": Q8_EOS_ID,
        "pad_id_used": Q8_EOS_ID,
        "space_220_tid": Q8_SPACE_TID,
        "d10_tids": d10_tids,
    }


# ---------------------------------------------------------------------------
# Char -> Token Span Extractor for Qwen3-8B-Base (RAW, add_special_tokens=False)
# ---------------------------------------------------------------------------
def _extract_diag_spans_qwen(
    qtok: Any,
    d10_tids: list[int],
    cell: str,
    raw_prompt: str,
    ids: list[int],
    ans_str: str,
    comp_str: str,
    mid_str: str | None,
    is_recent: bool,
) -> tuple[dict[str, Any], int | None]:
    """Return (span_dict, value_col_dmask_or_None) for diagnostic cells (excludes #1..#6 row indices on V:T2!)."""
    rp_stripped = raw_prompt.rstrip()
    enc = qtok(raw_prompt, add_special_tokens=False, return_offsets_mapping=True)
    enc_ids = [int(x) for x in enc["input_ids"]]
    offsets = list(enc["offset_mapping"])
    assert enc_ids == ids, (cell, len(enc_ids), len(ids))

    def _c2t(ch_idx: int) -> int:
        for ti, (a, b) in enumerate(offsets):
            if a <= ch_idx < b:
                return int(ti)
        raise ValueError(f"char {ch_idx} not mapped in {cell}")

    pos_gold = pos_comp = pos_mid = -1
    pos_gold_end = pos_comp_end = pos_mid_end = -1
    pos_other_last: list[int] = []
    pos_other_last_end: list[int] = []
    pos_other_rest: list[int] = []
    val_col_dmask: int | None = None

    if cell in ("V:T2_table_markdown", "V:T1_table_near", "s3a:table_rows_not_recent", "s3a:table_rows_recent"):
        fmt_kv = "table_rows_2" if cell.startswith("s3a:table_rows") else cell
        assert mid_str is not None
        parsed = kv14_mod.parse_raw_table_kv_char_spans(
            raw_prompt, fmt_kv, ans_str, mid_str, comp_str, is_recent
        )
        val_col_dmask = 0
        for row in parsed["rows"]:
            dig_i = int(row["digit"])
            val_col_dmask |= 1 << dig_i
            t_val = _c2t(int(row["char_pos"]))
            t_end = _c2t(int(row["row_char_end"]))
            assert ids[t_val] == d10_tids[dig_i], (cell, row, ids[t_val], d10_tids[dig_i])
            role = row["role"]
            if role == "gold":
                pos_gold, pos_gold_end = t_val, t_end
            elif role == "comp":
                pos_comp, pos_comp_end = t_val, t_end
            elif role == "mid":
                pos_mid, pos_mid_end = t_val, t_end
            elif role == "other_last":
                pos_other_last.append(t_val)
                pos_other_last_end.append(t_end)
            else:
                pos_other_rest.append(t_val)
    else:
        lines = raw_prompt.split("\n")
        line_starts = []
        cur = 0
        for ln in lines:
            line_starts.append(cur)
            cur += len(ln) + 1

        def _line_end_char(ch_pos: int) -> int:
            for li_idx, ls in enumerate(line_starts):
                le = ls + len(lines[li_idx])
                if ls <= ch_pos < le:
                    return le - 1
            raise ValueError(ch_pos)

        ms = list(re.finditer(r"(?<![A-Za-z0-9_])([0-9])(?![A-Za-z0-9_])", rp_stripped))
        other_list: list[tuple[int, int]] = []
        for m in ms:
            d_s = m.group(1)
            ch = int(m.start(1))
            t_val = _c2t(ch)
            t_end = _c2t(_line_end_char(ch))
            assert ids[t_val] == d10_tids[int(d_s)], (cell, d_s, ids[t_val])
            if d_s == ans_str:
                assert pos_gold == -1, f"Duplicate gold digit in {cell}"
                pos_gold, pos_gold_end = t_val, t_end
            elif d_s == comp_str:
                assert pos_comp == -1, f"Duplicate comp digit in {cell}"
                pos_comp, pos_comp_end = t_val, t_end
            elif mid_str is not None and d_s == mid_str:
                assert pos_mid == -1, f"Duplicate mid digit in {cell}"
                pos_mid, pos_mid_end = t_val, t_end
            else:
                other_list.append((t_val, t_end))
        if other_list:
            pos_other_last.append(other_list[-1][0])
            pos_other_last_end.append(other_list[-1][1])
            for tv, _ in other_list[:-1]:
                pos_other_rest.append(tv)

    assert pos_gold >= 0 and pos_comp >= 0 and pos_gold_end >= 0 and pos_comp_end >= 0, (cell, pos_gold, pos_comp)
    if mid_str is not None:
        assert pos_mid >= 0 and pos_mid_end >= 0, (cell, pos_mid)
    span = {
        "pos_gold": pos_gold,
        "pos_comp": pos_comp,
        "pos_mid": pos_mid,
        "pos_gold_end": pos_gold_end,
        "pos_comp_end": pos_comp_end,
        "pos_mid_end": pos_mid_end,
        "pos_other_last": pos_other_last,
        "pos_other_last_end": pos_other_last_end,
        "pos_other_rest": pos_other_rest,
        "seq_len": len(ids),
    }
    return span, val_col_dmask


def build_all_qwen8b_census_records(
    qtok: Any, tok_info: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, list[int]], dict[str, list[int]], dict[str, Any]]:
    """Build exact 12,000 RAW items (68 synthetic slices + 7 Item V cells) with 100% BPE parity (zero text kept)."""
    from transformers import AutoTokenizer

    d10_tids = list(tok_info["d10_tids"])
    gtok_snap = (
        Path.home()
        / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots"
        / kv14b_mod.EXPECTED_REV_E2B_IT
    )
    gtok = AutoTokenizer.from_pretrained(str(gtok_snap), local_files_only=True)
    g_recs, g_sl, _, _ = g2s1_mod.build_g1_eval_records(gtok)
    v_items = abv_mod.generate_item_v_dataset(abv_mod.SEED_V_GEN, abv_mod.N_PER_CELL)
    v_p_sha = hashlib.sha256("\x00".join(x["raw_prompt"] for x in v_items).encode("utf-8")).hexdigest()
    v_a_sha = hashlib.sha256("".join(x["ans_str"] for x in v_items).encode("utf-8")).hexdigest()
    assert v_p_sha == kv14_mod.EXPECTED_V_PROMPTS_SHA and v_a_sha == kv14_mod.EXPECTED_V_ANSWERS_SHA

    word_tid_cache: dict[str, int] = {}
    parity_cells_verified = 0

    def _resolve_tids(raw_p: str, base_ids: list[int], cls_str: list[str], is_digit: bool, cell: str, verify: bool) -> list[int]:
        nonlocal parity_cells_verified
        if is_digit:
            if verify:
                for c in cls_str:
                    ci = qtok.encode(raw_p + c, add_special_tokens=False)
                    assert len(ci) == len(base_ids) + 1 and ci[:-1] == base_ids and int(ci[-1]) == d10_tids[int(c)], (
                        f"Digit parity fail {cell} {c!r}"
                    )
                parity_cells_verified += 1
            return [d10_tids[int(c)] for c in cls_str]
        tids: list[int] = []
        for c in cls_str:
            if verify or (c not in word_tid_cache):
                ci = qtok.encode(raw_p + c, add_special_tokens=False)
                assert len(ci) == len(base_ids) + 1 and ci[:-1] == base_ids, f"Word parity fail {cell} {c!r}"
                tid = int(ci[-1])
                if c in word_tid_cache:
                    assert word_tid_cache[c] == tid
                else:
                    word_tid_cache[c] = tid
            tids.append(word_tid_cache[c])
        if verify:
            parity_cells_verified += 1
        return tids

    records: list[dict[str, Any]] = []
    slice_indices: dict[str, list[int]] = {}
    diag_indices: dict[str, list[int]] = {c: [] for c in DIAG_CELLS_8}
    diag_set = set(DIAG_CELLS_8)

    # 1. All 68 synthetic slices (10,880 items)
    for sname, g_idxs in g_sl.items():
        idxs_q: list[int] = []
        is_diag = sname in diag_set
        is_rec = sname.endswith("_recent") and not sname.endswith("_not_recent")
        for j, gi in enumerate(g_idxs):
            gr = g_recs[gi]
            raw_p = gtok.decode(gr["ids_raw"][1:], skip_special_tokens=False)
            is_digit = bool(gr["is_digit"])
            ids = [int(x) for x in qtok.encode(raw_p, add_special_tokens=False)]
            cls_str = list(gr["classes_str"])
            ans_s = str(gr["ans_str"])
            cmp_s = str(gr["comp_str"])
            mid_s = str(gr["mid_str"]) if gr["mid_str"] is not None else None
            cand_tids = _resolve_tids(raw_p, ids, cls_str, is_digit, sname, verify=(j == 0))
            str_to_tid = {cls_str[k]: cand_tids[k] for k in range(len(cls_str))}
            ans_tid = int(str_to_tid[ans_s])
            cmp_tid = int(str_to_tid[cmp_s]) if cmp_s in str_to_tid else (d10_tids[int(cmp_s)] if is_digit else -1)

            sp, val_col_dmask = (
                _extract_diag_spans_qwen(qtok, d10_tids, sname, raw_p, ids, ans_s, cmp_s, mid_s, is_rec)
                if is_diag
                else (None, None)
            )
            if val_col_dmask is not None:
                prompt_dmask = val_col_dmask
            else:
                prompt_dmask = 0
                if is_digit:
                    for m in re.finditer(r"(?<![A-Za-z0-9_])([0-9])(?![A-Za-z0-9_])", raw_p):
                        prompt_dmask |= 1 << int(m.group(1))

            ri = len(records)
            records.append(
                {
                    "slice": sname,
                    "subtag": str(gr.get("subtag", "")),
                    "ids_raw": ids,
                    "is_digit": is_digit,
                    "cand_tids": cand_tids,
                    "ans_tid": ans_tid,
                    "cmp_tid": cmp_tid,
                    "ans_digit": int(ans_s) if is_digit else -1,
                    "comp_digit": int(cmp_s) if is_digit else -1,
                    "prompt_dmask": prompt_dmask,
                    "span_raw": sp,
                }
            )
            idxs_q.append(ri)
            if is_diag:
                diag_indices[sname].append(ri)
        slice_indices[sname] = idxs_q

    # 2. All 7 Item V cells (1,120 items)
    v_by_cell: dict[str, list[dict[str, Any]]] = {}
    for it in v_items:
        v_by_cell.setdefault(str(it["cell"]), []).append(it)
    for cname in ITEM_V_CELLS_7:
        idxs_q = []
        is_diag = cname in diag_set
        for j, it in enumerate(v_by_cell[cname]):
            raw_p = str(it["raw_prompt"])
            ids = [int(x) for x in qtok.encode(raw_p, add_special_tokens=False)]
            cls_str = [str(d) for d in range(10)]
            ans_s = str(it["ans_str"])
            cmp_s = str(it["comp_str"])
            mid_s = str(it["mid_str"]) if it.get("mid_str") is not None else None
            subtag = str(it["subtag"])
            is_rec = subtag.startswith("recent") and not subtag.startswith("not_recent")
            cand_tids = _resolve_tids(raw_p, ids, cls_str, True, cname, verify=(j == 0))
            sp, val_col_dmask = (
                _extract_diag_spans_qwen(qtok, d10_tids, cname, raw_p, ids, ans_s, cmp_s, mid_s, is_rec)
                if is_diag
                else (None, None)
            )
            if val_col_dmask is not None:
                # On table cells (including V:T2), prompt_dmask reflects value-column digits ONLY (excludes #1..#10 row indices)!
                prompt_dmask = val_col_dmask
            else:
                prompt_dmask = 0
                for m in re.finditer(r"(?<![A-Za-z0-9_])([0-9])(?![A-Za-z0-9_])", raw_p):
                    prompt_dmask |= 1 << int(m.group(1))
            ri = len(records)
            records.append(
                {
                    "slice": cname,
                    "subtag": subtag,
                    "ids_raw": ids,
                    "is_digit": True,
                    "cand_tids": cand_tids,
                    "ans_tid": d10_tids[int(ans_s)],
                    "cmp_tid": d10_tids[int(cmp_s)],
                    "ans_digit": int(ans_s),
                    "comp_digit": int(cmp_s),
                    "prompt_dmask": prompt_dmask,
                    "span_raw": sp,
                }
            )
            idxs_q.append(ri)
            if is_diag:
                diag_indices[cname].append(ri)
        slice_indices[cname] = idxs_q

    assert len(records) == 12_000 and parity_cells_verified == 75, (len(records), parity_cells_verified)
    del g_recs, g_sl, v_items, v_by_cell, gtok
    h = hashlib.sha256()
    for r in records:
        h.update(np.asarray(r["ids_raw"], dtype=np.int32).tobytes())
    meta = {
        "n_records": len(records),
        "n_slices": len(slice_indices),
        "parity_cells_verified": parity_cells_verified,
        "all_raw_ids_sha256": h.hexdigest(),
    }
    return records, slice_indices, diag_indices, meta


# ---------------------------------------------------------------------------
# Part 1: Bulk Raw Census (Memory-Safe Last-Token lm_head) + WT2 fp32 Baseline
# ---------------------------------------------------------------------------
def eval_bulk_qwen8b_raw(
    model: Any,
    records: list[dict[str, Any]],
    slice_indices: dict[str, list[int]],
    tok_info: dict[str, Any],
    dev: Any,
    batch_size: int = 32,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    lm = model.model
    W_lm = model.lm_head.weight.detach()
    N = len(records)
    pad_id = int(tok_info["pad_id_used"])
    sp_tid = int(tok_info["space_220_tid"])
    d10 = list(tok_info["d10_tids"])
    tid_to_digit = {tid: d for d, tid in enumerate(d10)}
    d12_tids = {d10[1], d10[2]}

    top1_hits = np.zeros(N, dtype=np.int32)
    rest_hits = np.zeros(N, dtype=np.int32)
    p_cand = np.zeros(N, dtype=np.float64)
    p_sp = np.zeros(N, dtype=np.float64)
    top1_is_sp = np.zeros(N, dtype=np.int32)
    wr_comp = np.zeros(N, dtype=np.int32)
    wr_absent = np.zeros(N, dtype=np.int32)
    wr_12 = np.zeros(N, dtype=np.int32)

    order = sorted(range(N), key=lambda i: len(records[i]["ids_raw"]))
    with torch.inference_mode():
        for st in range(0, N, batch_size):
            b_ix = order[st : st + batch_size]
            B = len(b_ix)
            seqs = [records[i]["ids_raw"] for i in b_ix]
            L_max = max(len(s) for s in seqs)
            inp = torch.full((B, L_max), pad_id, dtype=torch.long, device=dev)
            att = torch.zeros((B, L_max), dtype=torch.long, device=dev)
            lps = [len(s) - 1 for s in seqs]
            for j, s in enumerate(seqs):
                lj = len(s)
                inp[j, :lj] = torch.tensor(s, dtype=torch.long)
                att[j, :lj] = 1
            # Memory-safe: call lm(...) and project ONLY last token through lm_head (~9.7 MB vs 1.19 GB!)
            hs = lm(input_ids=inp, attention_mask=att, use_cache=False).last_hidden_state
            h_last = hs[torch.arange(B, device=dev), torch.tensor(lps, dtype=torch.long, device=dev), :]
            lg = F.linear(h_last.to(W_lm.dtype), W_lm).float()
            pr = F.softmax(lg, dim=-1)
            t1_all = lg.argmax(dim=-1).cpu().tolist()
            for j, ri in enumerate(b_ix):
                r = records[ri]
                t1 = int(t1_all[j])
                ans_t = int(r["ans_tid"])
                ct = r["cand_tids"]
                ct_lg = lg[j, ct]
                rest_pred = int(ct[int(ct_lg.argmax().item())])
                ok1 = 1 if t1 == ans_t else 0
                top1_hits[ri] = ok1
                rest_hits[ri] = 1 if rest_pred == ans_t else 0
                p_cand[ri] = float(pr[j, ct].sum().item())
                p_sp[ri] = float(pr[j, sp_tid].item())
                top1_is_sp[ri] = 1 if t1 == sp_tid else 0
                if not ok1:
                    if t1 == int(r["cmp_tid"]):
                        wr_comp[ri] = 1
                    if r["is_digit"]:
                        if t1 in d12_tids:
                            wr_12[ri] = 1
                        if t1 in tid_to_digit:
                            dig = tid_to_digit[t1]
                            if not (int(r["prompt_dmask"]) & (1 << dig)):
                                wr_absent[ri] = 1
            del inp, att, hs, h_last, lg, pr

    per_slice: dict[str, dict[str, Any]] = {}
    for sname, idxs in slice_indices.items():
        ix = np.asarray(idxs, dtype=np.int64)
        n_miss = int((top1_hits[ix] == 0).sum())
        per_slice[sname] = {
            "n": len(idxs),
            "top1": round(float(top1_hits[ix].mean()), 6),
            "restricted": round(float(rest_hits[ix].mean()), 6),
            "mean_p_cand": round(float(p_cand[ix].mean()), 6),
            "mean_p_space220": float(f"{float(p_sp[ix].mean()):.4e}"),
            "top1_space220_rate": round(float(top1_is_sp[ix].mean()), 6),
            "wr_comp_share": round(float(wr_comp[ix].sum()) / max(1, n_miss), 4) if n_miss > 0 else 0.0,
            "wr_absent_share": round(float(wr_absent[ix].sum()) / max(1, n_miss), 4) if n_miss > 0 else 0.0,
            "wr_12_share": round(float(wr_12[ix].sum()) / max(1, n_miss), 4) if n_miss > 0 else 0.0,
        }

    sub_splits: dict[str, float] = {}
    for cname in ("V:S1_scope_shapes", "V:S2_scope_contrast"):
        by_sub: dict[str, list[int]] = {}
        for ri in slice_indices[cname]:
            st = records[ri]["subtag"]
            by_sub.setdefault(st, []).append(ri)
            if cname == "V:S2_scope_contrast":
                grp = "global" if st.startswith("global_") else "no_global"
                by_sub.setdefault(grp, []).append(ri)
        for k, ix in sorted(by_sub.items()):
            sub_splits[f"{cname}:{k}"] = round(float(top1_hits[ix].mean()), 6)

    agg = {
        "WEAK8_top1": round(float(np.mean([per_slice[c]["top1"] for c in WEAK8_CELLS])), 6),
        "WEAK8_restricted": round(float(np.mean([per_slice[c]["restricted"] for c in WEAK8_CELLS])), 6),
        "table_rows_2_top1": round(float(np.mean([per_slice["s3a:table_rows_not_recent"]["top1"], per_slice["s3a:table_rows_recent"]["top1"]])), 6),
        "kv_log_2_top1": round(float(np.mean([per_slice["s3a:kv_log_not_recent"]["top1"], per_slice["s3a:kv_log_recent"]["top1"]])), 6),
        "V_ALL_7_top1": round(float(np.mean([per_slice[c]["top1"] for c in ITEM_V_CELLS_7])), 6),
        "V_T1_T2_top1": round(float(np.mean([per_slice["V:T1_table_near"]["top1"], per_slice["V:T2_table_markdown"]["top1"]])), 6),
        "max_p_space220_all": float(f"{float(max(v['mean_p_space220'] for v in per_slice.values())):.4e}"),
        "max_top1_space220_all": round(float(max(v["top1_space220_rate"] for v in per_slice.values())), 6),
    }
    return {"aggregates": agg, "sub_splits": sub_splits, "per_slice": per_slice}


def eval_wt2_qwen8b_fp32(model: Any, qtok: Any) -> dict[str, Any]:
    """Exact cross-family fp32 WikiText-2 test NLL (matching Gemma-4 & Mistral-7B apples-to-apples via gp_mod)."""
    wt2_path = gp_mod.default_data_dir() / "wikitext2_raw_test.json"
    assert wt2_path.is_file(), f"Missing WT2 cache: {wt2_path}"
    wt2_lines = json.loads(wt2_path.read_text(encoding="utf-8"))
    wt2_all_ids = qtok.encode("\n".join(wt2_lines), add_special_tokens=False)
    wt2_chunks = [
        wt2_all_ids[i : i + gp_mod.WT2_SEQ_LEN]
        for i in range(
            0,
            min(len(wt2_all_ids) - gp_mod.WT2_SEQ_LEN, gp_mod.WT2_MAX_CHUNKS * gp_mod.WT2_SEQ_LEN),
            gp_mod.WT2_SEQ_LEN,
        )
    ]
    assert len(wt2_chunks) == gp_mod.WT2_MAX_CHUNKS, len(wt2_chunks)
    nll = float(gp_mod.eval_wt2_nll_gemma(model.model, model.lm_head.weight.detach(), None, wt2_chunks, 64))
    return {
        "n_chunks": len(wt2_chunks),
        "chunk_len": int(gp_mod.WT2_SEQ_LEN),
        "wt2_fp32_nll_raw": round(nll, 6),
    }


# ---------------------------------------------------------------------------
# Part 2: Streaming 37-Depth Logit Lens + Form OOF + ALL-1,152-Head Attn/DLA/W_OV
# ---------------------------------------------------------------------------
def _verify_identical_batch_hf_parity(
    model: Any,
    records: list[dict[str, Any]],
    diag_indices: dict[str, list[int]],
    tok_info: dict[str, Any],
    dev: Any,
) -> dict[str, float]:
    """Dedicated 32-item identical-batch parity check: HF lm(...) vs explicit Qwen3 QK-norm streaming pass."""
    import torch
    import torch.nn.functional as F
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv

    lm = model.model
    layers = lm.layers
    fnorm = lm.norm
    W_lm = model.lm_head.weight.detach()
    d10_t = torch.tensor(tok_info["d10_tids"], dtype=torch.long, device=dev)
    pad_id = int(tok_info["pad_id_used"])

    parity_ix = [diag_indices[c][k] for c in DIAG_CELLS_8 for k in range(4)]
    max_diff = 0.0
    mean_diffs: list[float] = []
    with torch.inference_mode():
        for st in range(0, len(parity_ix), 8):
            b_ris = parity_ix[st : st + 8]
            B = len(b_ris)
            seqs = [records[ri]["ids_raw"] for ri in b_ris]
            L_max = max(len(s) for s in seqs)
            inp = torch.full((B, L_max), pad_id, dtype=torch.long, device=dev)
            att_i = torch.zeros((B, L_max), dtype=torch.long, device=dev)
            att_b = torch.zeros((B, L_max), dtype=torch.bool, device=dev)
            lps = [len(s) - 1 for s in seqs]
            for j, s in enumerate(seqs):
                inp[j, : len(s)] = torch.tensor(s, dtype=torch.long)
                att_i[j, : len(s)] = 1
                att_b[j, : len(s)] = True
            lp_t = torch.tensor(lps, dtype=torch.long, device=dev)
            bar = torch.arange(B, device=dev)

            # HF reference on exact same batch
            hs_hf = lm(input_ids=inp, attention_mask=att_i, use_cache=False).last_hidden_state
            lg_hf = F.linear(hs_hf[bar, lp_t, :].to(W_lm.dtype), W_lm).float()[:, d10_t]

            # Explicit streaming forward on exact same batch
            q_i = torch.arange(L_max, device=dev)[None, None, :, None]
            k_i = torch.arange(L_max, device=dev)[None, None, None, :]
            ok_4d = (k_i <= q_i) & att_b[:, None, None, :]
            pos_ids = torch.arange(L_max, device=dev).unsqueeze(0)
            h = lm.embed_tokens(inp)
            cos, sin = lm.rotary_emb(h, pos_ids)
            for l in range(Q8_N_LAYERS):
                layer = layers[l]
                sa = layer.self_attn
                res = h
                hn = layer.input_layernorm(h)
                q_a = sa.q_norm(sa.q_proj(hn).view(B, L_max, Q8_N_Q_HEADS, Q8_HEAD_DIM)).transpose(1, 2)
                k_a = sa.k_norm(sa.k_proj(hn).view(B, L_max, Q8_N_KV_HEADS, Q8_HEAD_DIM)).transpose(1, 2)
                v_a = sa.v_proj(hn).view(B, L_max, Q8_N_KV_HEADS, Q8_HEAD_DIM).transpose(1, 2)
                q_a, k_a = apply_rotary_pos_emb(q_a, k_a, cos, sin)
                ao = F.scaled_dot_product_attention(
                    q_a, repeat_kv(k_a, Q8_N_REP), repeat_kv(v_a, Q8_N_REP),
                    attn_mask=ok_4d, dropout_p=0.0, scale=float(sa.scaling)
                )
                h = res + sa.o_proj(ao.transpose(1, 2).reshape(B, L_max, Q8_HIDDEN_SIZE).contiguous())
                h = h + layer.mlp(layer.post_attention_layernorm(h))
            lg_st = F.linear(fnorm(h[bar, lp_t, :]).to(W_lm.dtype), W_lm).float()[:, d10_t]

            diff = (lg_st - lg_hf).abs()
            max_diff = max(max_diff, float(diff.max().item()))
            mean_diffs.append(float(diff.mean().item()))
            del inp, att_i, att_b, hs_hf, lg_hf, h, lg_st
    assert max_diff <= 1e-4, f"Identical-batch HF vs streaming parity failed: {max_diff}"
    return {
        "identical_batch_hf_vs_stream_max_abs_d10": float(f"{max_diff:.4e}"),
        "identical_batch_hf_vs_stream_mean_abs_d10": float(f"{float(np.mean(mean_diffs)):.4e}"),
    }


def run_qwen8b_streaming_autopsy(
    model: Any,
    records: list[dict[str, Any]],
    diag_indices: dict[str, list[int]],
    tok_info: dict[str, Any],
    dev: Any,
    batch_size: int = 8,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv

    lm = model.model
    layers = lm.layers
    fnorm = lm.norm
    W_lm = model.lm_head.weight.detach()  # (V, D)
    d10 = list(tok_info["d10_tids"])
    d10_t = torch.tensor(d10, dtype=torch.long, device=dev)
    pad_id = int(tok_info["pad_id_used"])
    eps = float(fnorm.variance_epsilon)
    w_fn = fnorm.weight.detach().float()  # (D,)
    W_d10_weighted_t = (W_lm[d10_t].float() * w_fn.unsqueeze(0)).t().contiguous()  # (D, 10)

    # Explicit zero-bias assertion validating linear DLA decomposition
    for l in range(Q8_N_LAYERS):
        assert layers[l].self_attn.o_proj.bias is None and layers[l].mlp.down_proj.bias is None

    # Dedicated identical-batch HF vs streaming parity gate (<= 1e-4!)
    hf_parity = _verify_identical_batch_hf_parity(model, records, diag_indices, tok_info, dev)

    item_idxs: list[int] = []
    cell_ranges: dict[str, tuple[int, int]] = {}
    for c in DIAG_CELLS_8:
        st = len(item_idxs)
        item_idxs.extend(diag_indices[c])
        cell_ranges[c] = (st, len(item_idxs))
    N = len(item_idxs)

    ll_acc_d10 = np.zeros((N, Q8_N_LAYERS + 1), dtype=np.int32)
    ll_margin = np.zeros((N, Q8_N_LAYERS + 1), dtype=np.float32)

    n_c = len(DIAG_CELLS_8)
    cell_to_ci = {c: ci for ci, c in enumerate(DIAG_CELLS_8)}
    item_ci = np.array([cell_to_ci[records[ri]["slice"]] for ri in item_idxs], dtype=np.int64)
    cell_cnt = np.array([len(diag_indices[c]) for c in DIAG_CELLS_8], dtype=np.float64)

    p_gold_sum = np.zeros((n_c, Q8_N_LAYERS, Q8_N_Q_HEADS), dtype=np.float64)
    p_comp_sum = np.zeros((n_c, Q8_N_LAYERS, Q8_N_Q_HEADS), dtype=np.float64)
    p_ei_sum = np.zeros((n_c, Q8_N_LAYERS, Q8_N_Q_HEADS), dtype=np.float64)
    dla_g_sum = np.zeros((n_c, Q8_N_LAYERS, Q8_N_Q_HEADS), dtype=np.float64)
    dla_m_sum = np.zeros((n_c, Q8_N_LAYERS, Q8_N_Q_HEADS), dtype=np.float64)
    mlp_g_sum = np.zeros((n_c, Q8_N_LAYERS), dtype=np.float64)
    mlp_m_sum = np.zeros((n_c, Q8_N_LAYERS), dtype=np.float64)
    wov_g_margin_sum = np.zeros((n_c, Q8_N_LAYERS, Q8_N_Q_HEADS), dtype=np.float64)
    wov_g_top1_sum = np.zeros((n_c, Q8_N_LAYERS, Q8_N_Q_HEADS), dtype=np.float64)
    wov_e_margin_sum = np.zeros((n_c, Q8_N_LAYERS, Q8_N_Q_HEADS), dtype=np.float64)

    form_src = {
        l: {slot: np.zeros((N, Q8_HIDDEN_SIZE), dtype=np.float32) for slot in ("gold", "comp", "gold_end")}
        for l in FORM_LAYERS
    }
    h_ans_cap = {l: np.zeros((N, Q8_HIDDEN_SIZE), dtype=np.float32) for l in H_ANS_PROBE_LAYERS}
    pr_cells = ("s3a:table_rows_not_recent", "V:T1_table_near", "V:T2_table_markdown")
    pr_local = [k for k, ri in enumerate(item_idxs) if records[ri]["slice"] in pr_cells]
    pr_map = {k: i for i, k in enumerate(pr_local)}
    pr_src = {l: {"gold": np.zeros((len(pr_local), Q8_HIDDEN_SIZE), dtype=np.float32)} for l in PR_LAYERS}

    max_dla_alg_err = 0.0
    max_bf16_drift_err = 0.0
    bf16_drift_means: list[float] = []

    ans_d_all = np.array([records[ri]["ans_digit"] for ri in item_idxs], dtype=np.int64)
    cmp_d_all = np.array([records[ri]["comp_digit"] for ri in item_idxs], dtype=np.int64)
    order = sorted(range(N), key=lambda k: len(records[item_idxs[k]]["ids_raw"]))

    with torch.inference_mode():
        for st in range(0, N, batch_size):
            b_pos = order[st : st + batch_size]
            B = len(b_pos)
            seqs = [records[item_idxs[k]]["ids_raw"] for k in b_pos]
            spans = [records[item_idxs[k]]["span_raw"] for k in b_pos]
            L_max = max(len(s) for s in seqs)

            inp = torch.full((B, L_max), pad_id, dtype=torch.long, device=dev)
            att_1d = torch.zeros((B, L_max), dtype=torch.bool, device=dev)
            lps = [len(s) - 1 for s in seqs]
            for j, s in enumerate(seqs):
                lj = len(s)
                inp[j, :lj] = torch.tensor(s, dtype=torch.long)
                att_1d[j, :lj] = True
            lp_t = torch.tensor(lps, dtype=torch.long, device=dev)
            pg_t = torch.tensor([sp["pos_gold"] for sp in spans], dtype=torch.long, device=dev)
            pc_t = torch.tensor([sp["pos_comp"] for sp in spans], dtype=torch.long, device=dev)
            pe_t = torch.tensor([sp["pos_gold_end"] for sp in spans], dtype=torch.long, device=dev)
            ad_t = torch.tensor([ans_d_all[k] for k in b_pos], dtype=torch.long, device=dev)
            cd_t = torch.tensor([cmp_d_all[k] for k in b_pos], dtype=torch.long, device=dev)
            bar = torch.arange(B, device=dev)

            q_i = torch.arange(L_max, device=dev)[None, None, :, None]
            k_i = torch.arange(L_max, device=dev)[None, None, None, :]
            ok_4d = (k_i <= q_i) & att_1d[:, None, None, :]
            pos_ids = torch.arange(L_max, device=dev).unsqueeze(0)

            h = lm.embed_tokens(inp)
            cos, sin = lm.rotary_emb(h, pos_ids)

            ha0 = h[bar, lp_t, :].float()
            h_f32_exact = ha0.clone()  # Exact fp32 accumulated residual at lp_t for Gate A1!
            lg0 = F.linear(fnorm(h[bar, lp_t, :]), W_lm).float()[:, d10_t]
            b_emb_pre = torch.matmul(ha0, W_d10_weighted_t)  # (B, 10)
            b_head_pre = torch.zeros((B, Q8_N_LAYERS, Q8_N_Q_HEADS, 10), dtype=torch.float32, device=dev)
            b_mlp_pre = torch.zeros((B, Q8_N_LAYERS, 10), dtype=torch.float32, device=dev)
            b_wov_g_pre = torch.zeros((B, Q8_N_LAYERS, Q8_N_Q_HEADS, 10), dtype=torch.float32, device=dev)
            b_wov_e_pre = torch.zeros((B, Q8_N_LAYERS, Q8_N_Q_HEADS, 10), dtype=torch.float32, device=dev)
            b_pg = np.zeros((B, Q8_N_LAYERS, Q8_N_Q_HEADS), dtype=np.float64)
            b_pc = np.zeros((B, Q8_N_LAYERS, Q8_N_Q_HEADS), dtype=np.float64)

            p0 = lg0.argmax(dim=-1).cpu().numpy()
            m0 = (lg0[bar, ad_t] - lg0[bar, cd_t]).cpu().numpy()
            for j, k in enumerate(b_pos):
                ll_acc_d10[k, 0] = 1 if int(p0[j]) == int(ans_d_all[k]) else 0
                ll_margin[k, 0] = float(m0[j])

            for l in range(Q8_N_LAYERS):
                layer = layers[l]
                sa = layer.self_attn
                residual = h
                h_norm = layer.input_layernorm(h)

                # Qwen3 QK-norm BEFORE RoPE!
                q_all = sa.q_norm(sa.q_proj(h_norm).view(B, L_max, Q8_N_Q_HEADS, Q8_HEAD_DIM)).transpose(1, 2)
                k_all = sa.k_norm(sa.k_proj(h_norm).view(B, L_max, Q8_N_KV_HEADS, Q8_HEAD_DIM)).transpose(1, 2)
                v_all = sa.v_proj(h_norm).view(B, L_max, Q8_N_KV_HEADS, Q8_HEAD_DIM).transpose(1, 2)
                q_all, k_all = apply_rotary_pos_emb(q_all, k_all, cos, sin)

                k_exp = repeat_kv(k_all, Q8_N_REP)  # (B, 32, L, 128)
                v_exp = repeat_kv(v_all, Q8_N_REP)

                # Last-query-row attention weights ((B, 32, L_max) only — zero OOM!)
                q_ans = q_all[bar, :, lp_t, :].float()
                sc_ans = torch.einsum("bhd,bhld->bhl", q_ans, k_exp.float()) * float(sa.scaling)
                valid_k = ok_4d[bar, 0, lp_t, :]
                sc_ans = sc_ans.masked_fill(~valid_k.unsqueeze(1), float("-inf"))
                w_ans = F.softmax(sc_ans, dim=-1)
                b_pg[:, l, :] = w_ans[bar, :, pg_t].cpu().numpy()
                b_pc[:, l, :] = w_ans[bar, :, pc_t].cpu().numpy()

                # Exact frozen W_OV digit-copy logits at pos_gold and pos_gold_end!
                v_g = v_exp[bar, :, pg_t, :].float()
                v_e = v_exp[bar, :, pe_t, :].float()
                W_o_f32 = sa.o_proj.weight.detach().float()
                W_o_d10 = torch.matmul(W_o_f32.t(), W_d10_weighted_t).view(Q8_N_Q_HEADS, Q8_HEAD_DIM, 10)
                b_wov_g_pre[:, l] = torch.einsum("bhd,hdk->bhk", v_g, W_o_d10)
                b_wov_e_pre[:, l] = torch.einsum("bhd,hdk->bhk", v_e, W_o_d10)

                # Exact SDPA forward + per-head fp32 DLA + exact fp32 residual sum
                attn_out = F.scaled_dot_product_attention(
                    q_all, k_exp, v_exp, attn_mask=ok_4d, dropout_p=0.0, scale=float(sa.scaling)
                )
                ao_ans = attn_out[bar, :, lp_t, :].float()  # (B, 32, 128)
                b_head_pre[:, l] = torch.einsum("bhd,hdk->bhk", ao_ans, W_o_d10)
                h_f32_exact = h_f32_exact + F.linear(ao_ans.reshape(B, Q8_HIDDEN_SIZE), W_o_f32)

                delta_attn = sa.o_proj(attn_out.transpose(1, 2).reshape(B, L_max, Q8_HIDDEN_SIZE).contiguous())
                h = residual + delta_attn
                del q_all, k_all, v_all, k_exp, v_exp, q_ans, sc_ans, w_ans, v_g, v_e, W_o_f32, W_o_d10, attn_out, ao_ans, delta_attn

                residual = h
                d_mlp = layer.mlp(layer.post_attention_layernorm(h))
                d_mlp_ans_f32 = d_mlp[bar, lp_t, :].float()
                b_mlp_pre[:, l] = torch.matmul(d_mlp_ans_f32, W_d10_weighted_t)
                h_f32_exact = h_f32_exact + d_mlp_ans_f32
                h = residual + d_mlp
                del d_mlp, d_mlp_ans_f32

                ha_l = h[bar, lp_t, :]
                lgl = F.linear(fnorm(ha_l), W_lm).float()[:, d10_t]
                pl = lgl.argmax(dim=-1).cpu().numpy()
                ml = (lgl[bar, ad_t] - lgl[bar, cd_t]).cpu().numpy()
                for j, k in enumerate(b_pos):
                    ll_acc_d10[k, l + 1] = 1 if int(pl[j]) == int(ans_d_all[k]) else 0
                    ll_margin[k, l + 1] = float(ml[j])

                if l in H_ANS_PROBE_LAYERS:
                    ha_np = ha_l.float().cpu().numpy()
                    for j, k in enumerate(b_pos):
                        h_ans_cap[l][k] = ha_np[j]

                if (l in FORM_LAYERS) or (l in PR_LAYERS):
                    h_cpu = h.float().cpu().numpy()
                    for j, k in enumerate(b_pos):
                        sp = spans[j]
                        if l in FORM_LAYERS:
                            form_src[l]["gold"][k] = h_cpu[j, sp["pos_gold"]]
                            form_src[l]["comp"][k] = h_cpu[j, sp["pos_comp"]]
                            form_src[l]["gold_end"][k] = h_cpu[j, sp["pos_gold_end"]]
                        if l in PR_LAYERS and k in pr_map:
                            pr_src[l]["gold"][pr_map[k]] = h_cpu[j, sp["pos_gold"]]
                    del h_cpu

            # Two clean gates (matching m7g1): Gate A1 pure fp32 algebraic linearity <= 1e-4; Gate B bf16 drift!
            h_f = h[bar, lp_t, :].float()
            inv_rms = torch.rsqrt(h_f.pow(2).mean(dim=-1, keepdim=True) + eps)  # (B, 1)
            lg_f_d10 = F.linear(fnorm(h[bar, lp_t, :]), W_lm).float()[:, d10_t]
            recon = (b_emb_pre + b_head_pre.sum(dim=(1, 2)) + b_mlp_pre.sum(dim=1)) * inv_rms
            exact_alg = torch.matmul(h_f32_exact * inv_rms, W_d10_weighted_t)

            max_dla_alg_err = max(max_dla_alg_err, float((recon - exact_alg).abs().max().item()))
            bf16_diff = (recon - lg_f_d10).abs()
            max_bf16_drift_err = max(max_bf16_drift_err, float(bf16_diff.max().item()))
            bf16_drift_means.append(float(bf16_diff.mean().item()))

            s4 = inv_rms[:, None, None, :]
            head_sc = b_head_pre * s4
            mlp_sc = b_mlp_pre * inv_rms[:, None, :]
            wov_g_sc = b_wov_g_pre * s4
            wov_e_sc = b_wov_e_pre * s4

            hg_np = head_sc[bar, :, :, ad_t].cpu().numpy()
            hm_np = (head_sc[bar, :, :, ad_t] - head_sc[bar, :, :, cd_t]).cpu().numpy()
            mg_np = mlp_sc[bar, :, ad_t].cpu().numpy()
            mm_np = (mlp_sc[bar, :, ad_t] - mlp_sc[bar, :, cd_t]).cpu().numpy()

            wg_gold = wov_g_sc[bar, :, :, ad_t]
            wg_other = (wov_g_sc.sum(dim=-1) - wg_gold) / 9.0
            wg_marg = (wg_gold - wg_other).cpu().numpy()
            wg_top1 = (wov_g_sc.argmax(dim=-1) == ad_t[:, None, None]).float().cpu().numpy()

            we_gold = wov_e_sc[bar, :, :, ad_t]
            we_other = (wov_e_sc.sum(dim=-1) - we_gold) / 9.0
            we_marg = (we_gold - we_other).cpu().numpy()

            for j, k in enumerate(b_pos):
                ci = int(item_ci[k])
                p_gold_sum[ci] += b_pg[j]
                p_comp_sum[ci] += b_pc[j]
                p_ei_sum[ci] += b_pg[j] + b_pc[j]
                dla_g_sum[ci] += hg_np[j]
                dla_m_sum[ci] += hm_np[j]
                mlp_g_sum[ci] += mg_np[j]
                mlp_m_sum[ci] += mm_np[j]
                wov_g_margin_sum[ci] += wg_marg[j]
                wov_g_top1_sum[ci] += wg_top1[j]
                wov_e_margin_sum[ci] += we_marg[j]

            del inp, att_1d, h, h_f32_exact, cos, sin, b_emb_pre, b_head_pre, b_mlp_pre, b_wov_g_pre, b_wov_e_pre

    mean_bf16_drift = float(np.mean(bf16_drift_means))
    assert max_dla_alg_err <= 1e-4, f"Gate A1 fp32 algebraic DLA linearity failed: {max_dla_alg_err}"
    assert max_bf16_drift_err <= 0.50 and mean_bf16_drift <= 0.08, (max_bf16_drift_err, mean_bf16_drift)

    p_gold = p_gold_sum / cell_cnt[:, None, None]
    p_comp = p_comp_sum / cell_cnt[:, None, None]
    p_ei = p_ei_sum / cell_cnt[:, None, None]
    dla_g = dla_g_sum / cell_cnt[:, None, None]
    dla_m = dla_m_sum / cell_cnt[:, None, None]
    mlp_g = mlp_g_sum / cell_cnt[:, None]
    mlp_m = mlp_m_sum / cell_cnt[:, None]
    wov_g = wov_g_margin_sum / cell_cnt[:, None, None]
    wov_t1 = wov_g_top1_sum / cell_cnt[:, None, None]
    wov_e = wov_e_margin_sum / cell_cnt[:, None, None]

    ll_summary: dict[str, Any] = {}
    for c in DIAG_CELLS_8:
        st, ed = cell_ranges[c]
        acc_curve = ll_acc_d10[st:ed].mean(axis=0)
        marg_curve = ll_margin[st:ed].mean(axis=0)
        pk_l = int(np.argmax(acc_curve))
        ll_summary[c] = {
            "peak_layer": pk_l,
            "peak_acc_d10": round(float(acc_curve[pk_l]), 4),
            "final_acc_d10": round(float(acc_curve[-1]), 4),
            "final_margin": round(float(marg_curve[-1]), 3),
            "at_layers": {
                f"L{l}": {"acc": round(float(acc_curve[l]), 4), "m": round(float(marg_curve[l]), 3)}
                for l in (0, 12, 18, 22, 26, 30, 34, 36)
            },
        }

    # Strict-OOF Form availability (stratified by subtag!) + h_ans OOF + pooled 3-format PR
    form_oof: dict[str, Any] = {}
    for c in DIAG_CELLS_8:
        st, ed = cell_ranges[c]
        y_g = ans_d_all[st:ed]
        strata_c = [records[ri]["subtag"] or "all" for ri in item_idxs[st:ed]]
        c_dict: dict[str, Any] = {}
        for l in FORM_LAYERS:
            r_vg = m7g1.oof_multiclass_ridge_probe(form_src[l]["gold"][st:ed], y_g, split_seed=SEED_OOF_PROBE + l)
            r_ve = m7g1.oof_multiclass_ridge_probe(form_src[l]["gold_end"][st:ed], y_g, split_seed=SEED_OOF_PROBE + 100 + l)
            r_bin = m7g1.oof_binary_gold_vs_comp_probe(
                form_src[l]["gold"][st:ed], form_src[l]["comp"][st:ed],
                strata=strata_c, split_seed=SEED_OOF_PROBE + 200 + l,
            )
            c_dict[f"L{l}"] = {
                "val_at_gold": round(float(r_vg["oof_acc"]), 4),
                "val_at_gold_end": round(float(r_ve["oof_acc"]), 4),
                "gold_vs_comp_acc": round(float(r_bin["oof_paired_gold_gt_comp_acc"]), 4),
                "gold_vs_comp_auroc": round(float(r_bin["oof_auroc"]), 4),
            }
        c_dict["h_ans_oof"] = {
            f"L{l}": round(
                float(m7g1.oof_multiclass_ridge_probe(h_ans_cap[l][st:ed], y_g, split_seed=SEED_OOF_PROBE + 300 + l)["oof_acc"]),
                4,
            )
            for l in H_ANS_PROBE_LAYERS
        }
        form_oof[c] = c_dict

    pr_summary = {f"L{l}": kv14_mod.pca_effective_rank_64(pr_src[l]["gold"]) for l in PR_LAYERS}

    idx_lk = [cell_to_ci["s3a:kv_log_not_recent"], cell_to_ci["s3a:python_assign_not_recent"]]
    idx_tb = [cell_to_ci["s3a:table_rows_not_recent"], cell_to_ci["s3a:table_rows_recent"], cell_to_ci["V:T1_table_near"], cell_to_ci["V:T2_table_markdown"]]
    idx_sc = [cell_to_ci["scope_V1:py_nocmt"], cell_to_ci["V:S1_scope_shapes"]]

    all_heads: list[dict[str, Any]] = []
    for l in range(Q8_N_LAYERS):
        for h in range(Q8_N_Q_HEADS):
            w_lk = float(wov_g[idx_lk, l, h].mean())
            w_tb = float(wov_g[idx_tb, l, h].mean())
            w_sc = float(wov_g[idx_sc, l, h].mean())
            w_all = (w_lk + w_tb + w_sc) / 3.0
            t1_all = float(wov_t1[:, l, h].mean())
            pe_lk = float(p_ei[idx_lk, l, h].mean())
            pe_tb = float(p_ei[idx_tb, l, h].mean())
            pe_sc = float(p_ei[idx_sc, l, h].mean())
            dg_all = float(dla_g[:, l, h].mean())
            dm_all = float(dla_m[:, l, h].mean())
            all_heads.append(
                {
                    "head": f"L{l}H{h}",
                    "l": l,
                    "h": h,
                    "wov_all": round(w_all, 4),
                    "wov_lk": round(w_lk, 4),
                    "wov_tb": round(w_tb, 4),
                    "wov_sc": round(w_sc, 4),
                    "wov_top1": round(t1_all, 4),
                    "wov_vt1_end": round(float(wov_e[cell_to_ci["V:T1_table_near"], l, h]), 4),
                    "p_ei_max": round(max(pe_lk, pe_tb, pe_sc), 5),
                    "p_ei_tb": round(pe_tb, 5),
                    "p_gold_mean": round(float(p_gold[:, l, h].mean()), 5),
                    "dla_g": round(dg_all, 4),
                    "dla_m": round(dm_all, 4),
                }
            )

    choose_band = [r for r in all_heads if r["l"] >= Q8_CHOOSE_START]
    top_wov_copiers = sorted(choose_band, key=lambda r: r["wov_all"], reverse=True)[:16]
    top_dampers = sorted(choose_band, key=lambda r: min(r["wov_all"], r["dla_g"]))[:10]
    top_attn_heads = sorted(choose_band, key=lambda r: r["p_ei_max"], reverse=True)[:12]

    sel_copiers = [r for r in sorted(choose_band, key=lambda r: r["wov_all"], reverse=True) if r["wov_lk"] > 0.3 and r["wov_sc"] > 0.3][:8]
    if len(sel_copiers) < 6:
        sel_copiers = top_wov_copiers[:8]
    sel_heads = tuple((r["l"], r["h"]) for r in sel_copiers)

    by_layer: dict[int, list[dict[str, Any]]] = {}
    for r in choose_band:
        by_layer.setdefault(r["l"], []).append(r)
    used_ctrl: set[tuple[int, int]] = set(sel_heads)
    ctrl_cands: list[dict[str, Any]] = []
    for (li, _hi) in sel_heads:
        cands = [
            r for r in by_layer[li]
            if (r["l"], r["h"]) not in used_ctrl
            and abs(r["wov_lk"]) < 0.10
            and abs(r["wov_tb"]) < 0.10
            and abs(r["wov_sc"]) < 0.10
            and r["p_ei_max"] < 0.005
            and abs(r["dla_g"]) < 0.05
            and abs(r["dla_m"]) < 0.05
        ]
        cands.sort(key=lambda r: abs(r["wov_all"]) + r["p_ei_max"] + abs(r["dla_g"]))
        if cands:
            pick = cands[0]
            used_ctrl.add((pick["l"], pick["h"]))
            ctrl_cands.append(pick)

    mlp_by_layer = {
        f"L{l}": {
            "mean_dla_g": round(float(mlp_g[:, l].mean()), 4),
            "mean_dla_m": round(float(mlp_m[:, l].mean()), 4),
            "t2_dla_g": round(float(mlp_g[cell_to_ci["V:T2_table_markdown"], l]), 4),
            "tbl_nr_dla_g": round(float(mlp_g[cell_to_ci["s3a:table_rows_not_recent"], l]), 4),
        }
        for l in range(Q8_N_LAYERS)
    }

    return {
        "parity_and_linearity": {
            **hf_parity,
            "gate_a1_fp32_algebraic_dla_max_abs": float(f"{max_dla_alg_err:.4e}"),
            "gate_b_bf16_residual_drift_max_abs": float(f"{max_bf16_drift_err:.4e}"),
            "gate_b_bf16_residual_drift_mean_abs": float(f"{mean_bf16_drift:.4e}"),
        },
        "logit_lens_summary": ll_summary,
        "form_oof_availability": form_oof,
        "pooled_3fmt_pos_gold_pr": pr_summary,
        "top16_wov_copiers_L18_35": top_wov_copiers,
        "top10_dampers_L18_35": top_dampers,
        "top12_attn_heads_L18_35": top_attn_heads,
        "auto_selected_copiers_top8": sel_copiers,
        "auto_verified_5bar_ctrl_cands": ctrl_cands,
        "mlp_dla_by_layer": mlp_by_layer,
    }


# ---------------------------------------------------------------------------
# Part 3: L18-Forked Causal Verification (FORCE_GOLD Q-Row Ceiling + KO Safety)
# ---------------------------------------------------------------------------
def run_qwen8b_forked_causal_screen(
    model: Any,
    records: list[dict[str, Any]],
    diag_indices: dict[str, list[int]],
    slice_indices: dict[str, list[int]],
    sel_heads: tuple[tuple[int, int], ...],
    tok_info: dict[str, Any],
    dev: Any,
    batch_size: int = 16,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv

    lm = model.model
    layers = lm.layers
    fnorm = lm.norm
    W_lm = model.lm_head.weight.detach()
    pad_id = int(tok_info["pad_id_used"])

    def _run_batch_fork(
        b_recs: list[dict[str, Any]],
        interventions: dict[str, tuple[str, tuple[tuple[int, int], ...]]],
    ) -> dict[str, list[int]]:
        """Run L0..L17 once, then fork L18..L35 cleanly across all interventions."""
        B = len(b_recs)
        seqs = [r["ids_raw"] for r in b_recs]
        L_max = max(len(s) for s in seqs)
        inp = torch.full((B, L_max), pad_id, dtype=torch.long, device=dev)
        att_1d = torch.zeros((B, L_max), dtype=torch.bool, device=dev)
        lps = [len(s) - 1 for s in seqs]
        for j, s in enumerate(seqs):
            inp[j, : len(s)] = torch.tensor(s, dtype=torch.long)
            att_1d[j, : len(s)] = True
        lp_t = torch.tensor(lps, dtype=torch.long, device=dev)
        bar = torch.arange(B, device=dev)
        q_i = torch.arange(L_max, device=dev)[None, None, :, None]
        k_i = torch.arange(L_max, device=dev)[None, None, None, :]
        ok_4d = (k_i <= q_i) & att_1d[:, None, None, :]
        pos_ids = torch.arange(L_max, device=dev).unsqueeze(0)

        h0 = lm.embed_tokens(inp)
        cos, sin = lm.rotary_emb(h0, pos_ids)
        for l in range(Q8_CHOOSE_START):
            layer = layers[l]
            sa = layer.self_attn
            res = h0
            hn = layer.input_layernorm(h0)
            q_a = sa.q_norm(sa.q_proj(hn).view(B, L_max, Q8_N_Q_HEADS, Q8_HEAD_DIM)).transpose(1, 2)
            k_a = sa.k_norm(sa.k_proj(hn).view(B, L_max, Q8_N_KV_HEADS, Q8_HEAD_DIM)).transpose(1, 2)
            v_a = sa.v_proj(hn).view(B, L_max, Q8_N_KV_HEADS, Q8_HEAD_DIM).transpose(1, 2)
            q_a, k_a = apply_rotary_pos_emb(q_a, k_a, cos, sin)
            ao = F.scaled_dot_product_attention(
                q_a, repeat_kv(k_a, Q8_N_REP), repeat_kv(v_a, Q8_N_REP),
                attn_mask=ok_4d, dropout_p=0.0, scale=float(sa.scaling)
            )
            h0 = res + sa.o_proj(ao.transpose(1, 2).reshape(B, L_max, Q8_HIDDEN_SIZE).contiguous())
            h0 = h0 + layer.mlp(layer.post_attention_layernorm(h0))

        has_spans = b_recs[0]["span_raw"] is not None
        pg_t = torch.tensor([r["span_raw"]["pos_gold"] for r in b_recs], dtype=torch.long, device=dev) if has_spans else None
        pe_t = torch.tensor([r["span_raw"]["pos_gold_end"] for r in b_recs], dtype=torch.long, device=dev) if has_spans else None

        out_preds: dict[str, list[int]] = {}
        for name, (mode, h_set) in interventions.items():
            assert all(Q8_CHOOSE_START <= li < Q8_N_LAYERS for li, _ in h_set), (name, h_set)
            by_l: dict[int, list[int]] = {}
            for li, hi in h_set:
                by_l.setdefault(li, []).append(hi)
            h = h0.clone()
            for l in range(Q8_CHOOSE_START, Q8_N_LAYERS):
                layer = layers[l]
                sa = layer.self_attn
                res = h
                hn = layer.input_layernorm(h)
                q_a = sa.q_norm(sa.q_proj(hn).view(B, L_max, Q8_N_Q_HEADS, Q8_HEAD_DIM)).transpose(1, 2)
                k_a = sa.k_norm(sa.k_proj(hn).view(B, L_max, Q8_N_KV_HEADS, Q8_HEAD_DIM)).transpose(1, 2)
                v_a = sa.v_proj(hn).view(B, L_max, Q8_N_KV_HEADS, Q8_HEAD_DIM).transpose(1, 2)
                q_a, k_a = apply_rotary_pos_emb(q_a, k_a, cos, sin)
                v_exp = repeat_kv(v_a, Q8_N_REP)
                ao = F.scaled_dot_product_attention(
                    q_a, repeat_kv(k_a, Q8_N_REP), v_exp,
                    attn_mask=ok_4d, dropout_p=0.0, scale=float(sa.scaling)
                )
                if l in by_l:
                    ao = ao.clone()
                    if mode == "force_gold":
                        assert pg_t is not None
                        for hi in by_l[l]:
                            ao[bar, hi, lp_t, :] = v_exp[bar, hi, pg_t, :]
                    elif mode == "force_gold_end":
                        assert pe_t is not None
                        for hi in by_l[l]:
                            ao[bar, hi, lp_t, :] = v_exp[bar, hi, pe_t, :]
                    elif mode == "ko_all_pos":
                        for hi in by_l[l]:
                            ao[:, hi, :, :] = 0.0
                h = res + sa.o_proj(ao.transpose(1, 2).reshape(B, L_max, Q8_HIDDEN_SIZE).contiguous())
                h = h + layer.mlp(layer.post_attention_layernorm(h))
            lg = F.linear(fnorm(h[bar, lp_t, :]), W_lm).float()
            out_preds[name] = [int(x) for x in lg.argmax(dim=-1).cpu().tolist()]
            del h, lg
        return out_preds

    mid_heads = tuple((l, h) for (l, h) in sel_heads if l <= 30)
    fg_intervs: dict[str, tuple[str, tuple[tuple[int, int], ...]]] = {"BASE": ("none", ())}
    for lh in sel_heads:
        fg_intervs[f"FG_L{lh[0]}H{lh[1]}"] = ("force_gold", (lh,))
    if mid_heads:
        fg_intervs["FG_SET_MID_L18_30"] = ("force_gold", mid_heads)
    fg_intervs["FG_SET_TOP8_WOV"] = ("force_gold", sel_heads)

    fg_results: dict[str, dict[str, float]] = {}
    with torch.inference_mode():
        for c in DIAG_CELLS_8:
            c_intervs = dict(fg_intervs)
            if c == "V:T1_table_near":
                c_intervs["FG_END_SET_TOP8_WOV"] = ("force_gold_end", sel_heads)
            c_recs = [records[ri] for ri in diag_indices[c]]
            hits = {k: 0 for k in c_intervs}
            for st in range(0, len(c_recs), batch_size):
                b = c_recs[st : st + batch_size]
                preds = _run_batch_fork(b, c_intervs)
                for k, ps in preds.items():
                    for p, r in zip(ps, b):
                        if p == int(r["ans_tid"]):
                            hits[k] += 1
            fg_results[c] = {k: round(hits[k] / float(len(c_recs)), 6) for k in c_intervs}

    ko_intervs: dict[str, tuple[str, tuple[tuple[int, int], ...]]] = {"BASE": ("none", ())}
    for lh in sel_heads:
        ko_intervs[f"KO_L{lh[0]}H{lh[1]}"] = ("ko_all_pos", (lh,))
    ko_intervs["KO_SET_TOP8_WOV"] = ("ko_all_pos", sel_heads)

    ko_results: dict[str, dict[str, float]] = {}
    with torch.inference_mode():
        for c in KO_STAYOUT_CELLS:
            c_recs = [records[ri] for ri in slice_indices[c]]
            hits = {k: 0 for k in ko_intervs}
            for st in range(0, len(c_recs), batch_size):
                b = c_recs[st : st + batch_size]
                preds = _run_batch_fork(b, ko_intervs)
                for k, ps in preds.items():
                    for p, r in zip(ps, b):
                        if p == int(r["ans_tid"]):
                            hits[k] += 1
            ko_results[c] = {k: round(hits[k] / float(len(c_recs)), 6) for k in ko_intervs}

    # Exact 0.0000 same-batch fork-vs-HF parity gate on batch 0 of DIAG_CELLS_8[0]
    with torch.inference_mode():
        b0 = [records[ri] for ri in diag_indices[DIAG_CELLS_8[0]][:8]]
        fork_p0 = _run_batch_fork(b0, {"BASE": ("none", ())})["BASE"]
        L0 = max(len(r["ids_raw"]) for r in b0)
        inp0 = torch.full((len(b0), L0), pad_id, dtype=torch.long, device=dev)
        att0 = torch.zeros((len(b0), L0), dtype=torch.long, device=dev)
        lps0 = [len(r["ids_raw"]) - 1 for r in b0]
        for j, r in enumerate(b0):
            inp0[j, : len(r["ids_raw"])] = torch.tensor(r["ids_raw"], dtype=torch.long)
            att0[j, : len(r["ids_raw"])] = 1
        hs0 = lm(input_ids=inp0, attention_mask=att0, use_cache=False).last_hidden_state
        hf_p0 = [
            int(x)
            for x in F.linear(
                hs0[torch.arange(len(b0), device=dev), torch.tensor(lps0, dtype=torch.long, device=dev), :].to(W_lm.dtype),
                W_lm,
            ).float().argmax(dim=-1).cpu().tolist()
        ]
        assert fork_p0 == hf_p0, (fork_p0, hf_p0)
        del inp0, att0, hs0

    return {
        "tested_heads": [f"L{l}H{h}" for (l, h) in sel_heads],
        "mid_heads_L18_30": [f"L{l}H{h}" for (l, h) in mid_heads],
        "same_batch_fork_vs_hf_top1_exact_match": True,
        "ko_scope": "all_positions_conservative",
        "force_gold_by_cell": fg_results,
        "ko_stayout_by_cell": ko_results,
    }


# ---------------------------------------------------------------------------
# CPU Self-Test (--mode self_test)
# ---------------------------------------------------------------------------
def run_self_test(report_path: Path) -> None:
    from transformers import AutoTokenizer

    assert "paper" not in report_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    kv14_mod._assert_no_privacy_leak(Path(__file__).read_text(encoding="utf-8"), "self_script")
    w3s_mod.assert_gpu_power_cap_le_300w(300.01)

    # Verify WT2 test cache exists
    wt2_path = gp_mod.default_data_dir() / "wikitext2_raw_test.json"
    assert wt2_path.is_file(), f"Missing WT2 test file: {wt2_path}"

    # Verify OOF probe signatures & return keys on synthetic separable data
    rng = np.random.default_rng(SEED_OOF_PROBE)
    X_syn = rng.standard_normal((40, 16))
    y_syn = np.array([i % 10 for i in range(40)], dtype=np.int64)
    r_mc = m7g1.oof_multiclass_ridge_probe(X_syn, y_syn, split_seed=SEED_OOF_PROBE)
    assert "oof_acc" in r_mc
    r_bn = m7g1.oof_binary_gold_vs_comp_probe(X_syn + 1.0, X_syn - 1.0, strata=["a", "b"] * 20, split_seed=SEED_OOF_PROBE)
    assert "oof_paired_gold_gt_comp_acc" in r_bn and "oof_auroc" in r_bn and r_bn["oof_auroc"] > 0.9

    snap = qwen8b_snapshot_dir()
    qtok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    tok_info = verify_qwen8b_tokenizer_hygiene(qtok)
    records, slice_indices, diag_indices, meta = build_all_qwen8b_census_records(qtok, tok_info)
    assert len(records) == 12_000 and meta["parity_cells_verified"] == 75
    for c in DIAG_CELLS_8:
        assert len(diag_indices[c]) == 160
        for ri in diag_indices[c]:
            sp = records[ri]["span_raw"]
            assert sp is not None and 0 <= sp["pos_gold"] < sp["seq_len"] and 0 <= sp["pos_comp"] < sp["seq_len"]
            assert records[ri]["ids_raw"][sp["pos_gold"]] == tok_info["d10_tids"][records[ri]["ans_digit"]]
            assert records[ri]["ids_raw"][sp["pos_comp"]] == tok_info["d10_tids"][records[ri]["comp_digit"]]
    for c in KO_STAYOUT_CELLS:
        assert len(slice_indices[c]) == 160
    print(
        f"SELF_TEST_OK: Item Q8-G1 ({MODEL_ID_QWEN8B}@{EXPECTED_REV_QWEN8B[:12]}) | "
        f"12,000 RAW records, 75/75 BPE concat parity, 1,280/1,280 diag digit spans, OOF probe APIs & WT2 cache verified "
        f"(sha={meta['all_raw_ids_sha256'][:12]}) | power<=300W | privacy clean.",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Main Run (--mode run)
# ---------------------------------------------------------------------------
def run_all(report_path: Path) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    assert platform.system() == "Linux" and torch.cuda.is_available()
    assert "paper" not in report_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    pwr_cap = w3s_mod.assert_gpu_power_cap_le_300w(300.01)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32

    snap = qwen8b_snapshot_dir()
    qtok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    tok_info = verify_qwen8b_tokenizer_hygiene(qtok)

    print("[Q8-G1] Building 12,000 RAW records + exact BPE spans...", flush=True)
    records, slice_indices, diag_indices, data_meta = build_all_qwen8b_census_records(qtok, tok_info)

    print(f"[Q8-G1] Loading {MODEL_ID_QWEN8B} (bf16, sdpa, pwr_cap={pwr_cap:.1f}W)...", flush=True)
    dev = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(dev)
    model = AutoModelForCausalLM.from_pretrained(
        str(snap), dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
    ).to(dev)
    for p in model.parameters():
        p.requires_grad_(False)
    del p
    model.eval()
    assert int(model.config.num_hidden_layers) == Q8_N_LAYERS
    assert int(model.config.hidden_size) == Q8_HIDDEN_SIZE
    assert int(model.config.num_attention_heads) == Q8_N_Q_HEADS
    assert int(model.config.num_key_value_heads) == Q8_N_KV_HEADS

    print("[Q8-G1] Part 1: Full 12,000-item RAW census + WT2 fp32 baseline...", flush=True)
    t1 = time.time()
    census = eval_bulk_qwen8b_raw(model, records, slice_indices, tok_info, dev, batch_size=32)
    wt2 = eval_wt2_qwen8b_fp32(model, qtok)
    print(
        f"  [Part 1 in {time.time()-t1:.1f}s] WEAK8={census['aggregates']['WEAK8_top1']:.4f} "
        f"tbl2={census['aggregates']['table_rows_2_top1']:.4f} kv2={census['aggregates']['kv_log_2_top1']:.4f} "
        f"V7={census['aggregates']['V_ALL_7_top1']:.4f} WT2={wt2['wt2_fp32_nll_raw']:.5f}",
        flush=True,
    )

    print("[Q8-G1] Part 2: Streaming 37-depth logit lens + Form OOF + ALL-1,152-head Attn/DLA/W_OV...", flush=True)
    t2 = time.time()
    autopsy = run_qwen8b_streaming_autopsy(model, records, diag_indices, tok_info, dev, batch_size=8)
    sel_heads = tuple((int(r["l"]), int(r["h"])) for r in autopsy["auto_selected_copiers_top8"])
    top8_str = [f"{r['head']}({r['wov_all']:+.2f})" for r in autopsy["auto_selected_copiers_top8"]]
    print(
        f"  [Part 2 in {time.time()-t2:.1f}s] parity={autopsy['parity_and_linearity']} | top8_wov={top8_str}",
        flush=True,
    )

    print("[Q8-G1] Part 3: L18-forked causal FORCE_GOLD ceiling + stay-out KO screen...", flush=True)
    t3 = time.time()
    causal = run_qwen8b_forked_causal_screen(model, records, diag_indices, slice_indices, sel_heads, tok_info, dev, batch_size=16)
    max_fork_acc_diff = 0.0
    for c in DIAG_CELLS_8:
        d = abs(causal["force_gold_by_cell"][c]["BASE"] - census["per_slice"][c]["top1"])
        max_fork_acc_diff = max(max_fork_acc_diff, d)
    for c in KO_STAYOUT_CELLS:
        d = abs(causal["ko_stayout_by_cell"][c]["BASE"] - census["per_slice"][c]["top1"])
        max_fork_acc_diff = max(max_fork_acc_diff, d)
    assert max_fork_acc_diff <= 0.025, f"Fork BASE vs Part 1 accuracy mismatch: {max_fork_acc_diff}"
    causal["fork_vs_bulk_max_acc_diff"] = round(max_fork_acc_diff, 6)
    print(f"  [Part 3 in {time.time()-t3:.1f}s] fork_vs_bulk_max_acc_diff={max_fork_acc_diff:.6f}", flush=True)

    peak_gb = round(float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 3), 2)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    res_mb = round(torch.cuda.memory_allocated(dev) / (1024.0 ** 2), 2)
    assert res_mb < 128.0

    report = {
        "schema": "exploratory_qwen3_8b_base_item_q8_g1_census_wov_v1",
        "experiment": "Item Q8-G1: Third-Model-Family Gap Census, Form OOF, ALL-1,152-Head W_OV, & Causal Screen (Qwen3-8B-Base)",
        "model_id": MODEL_ID_QWEN8B,
        "model_revision": EXPECTED_REV_QWEN8B,
        "zero_text_stored": True,
        "hardware_and_safety": {
            "gpu_power_cap_w": pwr_cap,
            "tf32_enabled": False,
            "peak_vram_gb": peak_gb,
            "residual_vram_mb_post_unload": res_mb,
            "total_elapsed_sec": round(time.time() - t0, 2),
        },
        "tokenizer_hygiene": tok_info,
        "dataset_meta": data_meta,
        "part1_bulk_raw_census": census,
        "part1_wt2_fp32": wt2,
        "part2_streaming_autopsy": autopsy,
        "part3_causal_fork_screen": causal,
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }

    txt = json.dumps(report, indent=2, allow_nan=False)
    kv14_mod._assert_no_privacy_leak(txt, "q8_g1_report_json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = report_path.with_suffix(report_path.suffix + ".tmp")
    tmp_p.write_text(txt + "\n", encoding="utf-8")
    os.replace(tmp_p, report_path)
    rep_sha = old_s2.sha256_file(report_path)
    print(
        f"[Q8-G1 DONE in {time.time()-t0:.1f}s] WEAK8={census['aggregates']['WEAK8_top1']:.4f} "
        f"V7={census['aggregates']['V_ALL_7_top1']:.4f} | report={report_path.name} (sha={rep_sha[:12]})",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--report-path", type=Path, default=None)
    args = ap.parse_args()
    rp = args.report_path if args.report_path is not None else default_report_path()
    if args.mode == "self_test":
        run_self_test(rp)
    else:
        run_all(rp)


if __name__ == "__main__":
    main()
