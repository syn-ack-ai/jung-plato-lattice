#!/usr/bin/env python3
"""Item M7-G1: Mistral-7B-Instruct-v0.3 Zero-Training Gap Census, Form Availability, & 1,024-Head Localization.

Second-model-family replication (32L standard GQA Transformer, all global attention, no shared KV,
no PLE, no logit softcap; offline snapshot `c170c708c41d`, ~3-5 min on RTX 4090, TF32=False,
300 W cap, zero_text_stored=True, 0 paper/ diffs).

Implements all 4 technical guards:
  1. SentencePiece ▁ (29473) & concatenation parity hygiene:
     - Verifies exact concatenation parity `encode(prompt + cand) == encode(prompt) + [tid]` across
       pri_space ("Answer: "), pri_colon ("Answer:"), raw, and free for all digits 0..9 & WORD_FAMS.
     - Logs BOTH full-vocab top-1 accuracy AND candidate-restricted accuracy, plus total P(cand),
       P(29473 / ▁), top1_is_space_29473_rate, top-3 non-candidate token IDs, wrong_eq_comp_rate,
       and wrong_in_12_rate.
  2. Form availability at BOTH h_ans AND mid-depth source tokens (L12/L16/L20/L24):
     - Full 33-depth h_ans logit lens (emb + L0..L31) + strict 50/50 OOF h_ans digit probe.
     - Strict 50/50 OOF mid-depth source-token readouts: (a) 10-class value readout at pos_gold &
       pos_gold_end (row-end token), (b) binary gold-vs-comp role/recency readout, and
       (c) bilinear query-to-source matching accuracy (testing whether a Q-row head can select gold
       from frozen mid-depth source representations before choosing happens).
  3. 24 GiB VRAM safety:
     - Uses SDPA for full-sequence attention + streams ONLY the final query row `q_ans` ((B, 32, 1, L))
       per layer for 1,024-head candidate attention & exact 1,057-component linear DLA (emb + 1,024 heads
       + 32 MLPs), discarding per-layer attention tensors immediately. Peak VRAM < 18 GB.
  4. Full uncompromised coverage:
     - All 68 synthetic cells (10,880 items) + all 7 Item V cells (1,120 items) = 12,000 items on
       pri_space and raw; core 5,440 items (34 cells: WEAK-8, s3a, scope_V1/V2, Item V, key stay-out
       families) also on pri_colon and free; WT2 exact fp32 NLL (raw + with_BOS); untouched chat50
       48-token greedy reference (zero text stored).

Modes:
  --mode self_test : CPU unit tests (Mistral tokenizer concatenation parity across all forms & cells,
                     100% unique span-to-token verification on all 8 diagnostic cells, exact OOF probe
                     & bilinear matcher math tests, power cap <= 300 W, zero-text & privacy scan).
  --mode run       : Full GPU census + report write.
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
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_audit_b_and_item_v_cuda as abv_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_kv14_frozen_key_alignment_cuda as kv14_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_kv14b_t2_post_l29_autopsy_cuda as kv14b_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w3s_small_dolly64_kfac_cuda as w3s_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402


# ---------------------------------------------------------------------------
# Pinned Constants (Mistral-7B-Instruct-v0.3 offline snapshot)
# ---------------------------------------------------------------------------
MODEL_ID_MISTRAL = "mistralai/Mistral-7B-Instruct-v0.3"
EXPECTED_REV_MISTRAL = "c170c708c41dac9275d15a8fff4eca08d52bab71"
MISTRAL_N_LAYERS = 32
MISTRAL_N_Q_HEADS = 32
MISTRAL_N_KV_HEADS = 8
MISTRAL_HEAD_DIM = 128
MISTRAL_HIDDEN_SIZE = 4096
MISTRAL_BOS_ID = 1
MISTRAL_EOS_ID = 2
MISTRAL_PAD_ID = 2  # explicit attention_mask=0 on pad positions
MISTRAL_SPACE_TID = 29473  # SentencePiece ▁

PROBE_LAYERS_ANS: tuple[int, ...] = (12, 16, 20, 24, 28, 31)
PROBE_LAYERS_SRC: tuple[int, ...] = (12, 16, 20, 24)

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

DIAG_CELLS_8: tuple[str, ...] = (
    "V:T2_table_markdown",
    "V:T1_table_near",
    "s3a:table_rows_not_recent",
    "s3a:table_rows_recent",
    "s3a:python_assign_not_recent",
    "s3a:kv_log_not_recent",
    "scope_V1:py_nocmt",
    "V:S1_scope_shapes",
)

# Core cells evaluated on ALL 4 prompt forms (pri_space, pri_colon, raw, free)
CORE_4FORM_CELLS: tuple[str, ...] = (
    "s3a:python_assign_not_recent",
    "s3a:python_assign_recent",
    "s3a:prose_ledger_not_recent",
    "s3a:prose_ledger_recent",
    "s3a:kv_log_not_recent",
    "s3a:kv_log_recent",
    "s3a:table_rows_not_recent",
    "s3a:table_rows_recent",
    "scope_V1:py_cmt",
    "scope_V1:py_nocmt",
    "scope_V1:prose",
    "scope_V2:py_cmt",
    "scope_V2:py_nocmt",
    "scope_V2:prose",
    "V:T1_table_near",
    "V:T2_table_markdown",
    "V:T3_table_csv",
    "V:K1_kv_set_log",
    "V:S1_scope_shapes",
    "V:S2_scope_contrast",
    "V:S3_scope_return",
    "c2:alias_chain:A",
    "c2:alias_chain:B",
    "c2:compute_inc:A",
    "c2:compute_inc:A2",
    "c2:compute_inc:A3",
    "c2:compute_inc:B",
    "c2:func_arg_binding:B",
    "c2:var_shadowing:A",
    "c2:var_shadowing:B",
    "c2:instruction_override:A",
    "c2:instruction_override:B",
    "c2:latest_status:A",
    "c2:latest_status:B",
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


def default_report_path() -> Path:
    return (
        SCRIPT_DIR.parent
        / "v4_reasoning_unlock"
        / "exploratory_mistral7b_it_item_m7_g1_gap_census_report.json"
    )


def mistral_snapshot_dir() -> Path:
    p = (
        Path.home()
        / ".cache/huggingface/hub/models--mistralai--Mistral-7B-Instruct-v0.3/snapshots"
        / EXPECTED_REV_MISTRAL
    )
    assert p.is_dir(), f"Missing offline Mistral snapshot: {p}"
    return p


# ---------------------------------------------------------------------------
# Tokenizer & Prompt Rendering Helpers (Guard #1: SentencePiece Hygiene)
# ---------------------------------------------------------------------------
def verify_mistral_tokenizer_hygiene(mtok: Any) -> dict[str, Any]:
    """Verify BOS/EOS, space token 29473, and exact 10/10 single-token digit concatenation parity."""
    assert int(mtok.bos_token_id) == MISTRAL_BOS_ID
    assert int(mtok.eos_token_id) == MISTRAL_EOS_ID
    assert mtok.is_fast is True

    enc0 = mtok.encode("0", add_special_tokens=False)
    assert len(enc0) == 2 and int(enc0[0]) == MISTRAL_SPACE_TID, f"Unexpected bare '0' enc: {enc0}"

    sample_q = "Row | Name | Value\n1 | Mia | 7\nQuery | Mia | "
    tpl = mtok.apply_chat_template(
        [{"role": "user", "content": g1_mod.PRIMARY_USER_PREFIX + sample_q.rstrip()}],
        tokenize=False,
        add_generation_prompt=True,
    )
    tpl_ids = mtok.encode(tpl, add_special_tokens=False)
    assert tpl_ids[0] == MISTRAL_BOS_ID and (len(tpl_ids) < 2 or tpl_ids[1] != MISTRAL_BOS_ID), tpl_ids[:4]

    d10_tids: list[int] | None = None
    parity: dict[str, Any] = {}
    for tag, base_txt, add_sp in (
        ("pri_space", tpl + "Answer: ", False),
        ("pri_colon", tpl + "Answer:", False),
        ("free", tpl, False),
        ("raw", sample_q, True),
    ):
        b_ids = mtok.encode(base_txt, add_special_tokens=add_sp)
        assert b_ids[0] == MISTRAL_BOS_ID and (len(b_ids) < 2 or b_ids[1] != MISTRAL_BOS_ID)
        tids = []
        for d in range(10):
            c_ids = mtok.encode(base_txt + str(d), add_special_tokens=add_sp)
            assert len(c_ids) == len(b_ids) + 1 and c_ids[:-1] == b_ids, (tag, d, b_ids[-3:], c_ids[-4:])
            tids.append(int(c_ids[-1]))
        assert len(set(tids)) == 10
        if d10_tids is None:
            d10_tids = tids
        else:
            assert tids == d10_tids, f"Digit TID mismatch on {tag}: {tids} vs {d10_tids}"
        parity[tag] = {"concat_ok_of_10": 10, "base_tail_3": [int(x) for x in b_ids[-3:]]}

    assert d10_tids is not None
    nl_ids = mtok.encode("a\n", add_special_tokens=False)
    a_ids = mtok.encode("a", add_special_tokens=False)
    nl_tid = int(nl_ids[-1]) if len(nl_ids) == len(a_ids) + 1 else -1

    return {
        "bos_id": MISTRAL_BOS_ID,
        "eos_id": MISTRAL_EOS_ID,
        "pad_id_used": MISTRAL_PAD_ID,
        "space_29473_tid": MISTRAL_SPACE_TID,
        "newline_tid": nl_tid,
        "d10_tids": d10_tids,
        "digit_concat_parity": parity,
    }


def render_mistral_forms(mtok: Any, raw_prompt: str) -> dict[str, tuple[str, list[int]]]:
    """Render pri_space (canonical primary), pri_colon, free, and raw texts + single-BOS token IDs."""
    user_text = g1_mod.PRIMARY_USER_PREFIX + raw_prompt.rstrip()
    free_txt = str(
        mtok.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False,
            add_generation_prompt=True,
        )
    )
    # Canonical primary matches Gemma render_primary_text: "Answer: " when raw_prompt ends in space, else "Answer:"
    stem_can = g1_mod.STEM_SPACE if raw_prompt.endswith(" ") else g1_mod.STEM_NOSPACE
    pri_space_txt = free_txt + stem_can
    pri_colon_txt = free_txt + g1_mod.STEM_NOSPACE

    out: dict[str, tuple[str, list[int]]] = {}
    for tag, txt, add_sp in (
        ("pri_space", pri_space_txt, False),
        ("pri_colon", pri_colon_txt, False),
        ("free", free_txt, False),
        ("raw", raw_prompt, True),
    ):
        ids = [int(x) for x in mtok.encode(txt, add_special_tokens=add_sp)]
        if not ids or ids[0] != MISTRAL_BOS_ID:
            ids = [MISTRAL_BOS_ID] + ids
        assert ids[0] == MISTRAL_BOS_ID and (len(ids) < 2 or ids[1] != MISTRAL_BOS_ID), (tag, ids[:4])
        out[tag] = (txt, ids)
    return out


def _extract_diag_spans_mistral(
    mtok: Any,
    d10_tids: list[int],
    cell: str,
    raw_prompt: str,
    full_text: str,
    ids: list[int],
    ans_str: str,
    comp_str: str,
    mid_str: str | None,
    is_recent: bool,
    add_special_tokens: bool,
) -> dict[str, Any]:
    """Exact char->token span mapper for all 8 diagnostic cells on Mistral (zero raw text retained)."""
    rp_stripped = raw_prompt.rstrip()
    base_off = full_text.find(rp_stripped)
    assert base_off >= 0, f"Could not locate raw_prompt inside full_text for {cell}"

    # Tokenize once with offsets
    enc = mtok(full_text, add_special_tokens=add_special_tokens, return_offsets_mapping=True)
    enc_ids = [int(x) for x in enc["input_ids"]]
    offsets = list(enc["offset_mapping"])
    if not enc_ids or enc_ids[0] != MISTRAL_BOS_ID:
        enc_ids = [MISTRAL_BOS_ID] + enc_ids
        offsets = [(0, 0)] + offsets
    assert enc_ids == ids

    def _c2t(ch_idx_in_raw: int) -> int:
        g_ch = base_off + ch_idx_in_raw
        for ti, (a, b) in enumerate(offsets):
            if a <= g_ch < b:
                return int(ti)
        raise ValueError(f"char {g_ch} not mapped in {cell}")

    rp_start_tok = _c2t(0)
    rp_end_tok = _c2t(len(rp_stripped) - 1)
    pos_chat_prefix = list(range(0, rp_start_tok))
    pos_chat_suffix = list(range(rp_end_tok + 1, len(ids)))

    pos_gold: int = -1
    pos_comp: int = -1
    pos_mid: int = -1
    pos_gold_end: int = -1
    pos_comp_end: int = -1
    pos_mid_end: int = -1
    pos_other_last: list[int] = []
    pos_other_last_end: list[int] = []
    pos_other_rest: list[int] = []

    if cell in ("V:T2_table_markdown", "V:T1_table_near", "s3a:table_rows_not_recent", "s3a:table_rows_recent"):
        fmt_kv = "table_rows_2" if cell.startswith("s3a:table_rows") else cell
        assert mid_str is not None
        parsed = kv14_mod.parse_raw_table_kv_char_spans(
            raw_prompt, fmt_kv, ans_str, mid_str, comp_str, is_recent
        )
        for row in parsed["rows"]:
            t_val = _c2t(int(row["char_pos"]))
            t_end = _c2t(int(row["row_char_end"]))
            assert ids[t_val] == d10_tids[int(row["digit"])], (cell, row, ids[t_val], d10_tids[int(row["digit"])])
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
        # s3a:python_assign_not_recent, s3a:kv_log_not_recent, scope_V1:py_nocmt, V:S1_scope_shapes
        # Every gold/comp/mid digit is verified 100% unique!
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
            # Last other digit (or last line's other digit)
            pos_other_last.append(other_list[-1][0])
            pos_other_last_end.append(other_list[-1][1])
            for tv, _ in other_list[:-1]:
                pos_other_rest.append(tv)

    assert pos_gold >= 0 and pos_comp >= 0 and pos_gold_end >= 0 and pos_comp_end >= 0, (cell, pos_gold, pos_comp)
    if mid_str is not None:
        assert pos_mid >= 0 and pos_mid_end >= 0, (cell, pos_mid)

    return {
        "pos_gold": pos_gold,
        "pos_comp": pos_comp,
        "pos_mid": pos_mid,
        "pos_gold_end": pos_gold_end,
        "pos_comp_end": pos_comp_end,
        "pos_mid_end": pos_mid_end,
        "pos_other_last": pos_other_last,
        "pos_other_last_end": pos_other_last_end,
        "pos_other_rest": pos_other_rest,
        "pos_chat_prefix": pos_chat_prefix,
        "pos_chat_suffix": pos_chat_suffix,
        "seq_len": len(ids),
    }


def build_all_mistral_census_records(
    mtok: Any, tok_info: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, list[int]], dict[str, list[int]], dict[str, Any]]:
    """Build exact 12,000 items (10,880 synthetic 68 slices + 1,120 Item V 7 cells) for Mistral-7B-Instruct-v0.3.

    Zero raw prompt strings retained in returned dicts. Also verifies 100% concatenation parity on WORD_FAMS
    and builds exact char->token spans for all 8 diagnostic cells (pri_space and raw).
    """
    from transformers import AutoTokenizer

    d10_tids = list(tok_info["d10_tids"])
    # Reuse exact upstream prompt generators via Gemma record builder (bit-identical raw prompts to Gemma track!)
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

    # Cache exact WORD_FAMS class->tid lookup (verified by concatenation parity!)
    word_cls_tid_cache: dict[str, int] = {}
    word_concat_checked: dict[str, int] = {}

    def _resolve_cand_tids(
        base_txt: str,
        base_ids: list[int],
        add_sp: bool,
        classes_str: list[str],
        is_digit: bool,
        cell_key: str,
        force_verify: bool = False,
    ) -> list[int]:
        if is_digit:
            if force_verify:
                for c in classes_str:
                    c_ids = mtok.encode(base_txt + c, add_special_tokens=add_sp)
                    if not c_ids or c_ids[0] != MISTRAL_BOS_ID:
                        c_ids = [MISTRAL_BOS_ID] + c_ids
                    assert len(c_ids) == len(base_ids) + 1 and c_ids[:-1] == base_ids, (
                        f"Digit concat parity fail {cell_key} {c!r}: {base_ids[-3:]} vs {c_ids[-4:]}"
                    )
                    assert int(c_ids[-1]) == d10_tids[int(c)], (cell_key, c, c_ids[-1], d10_tids[int(c)])
            return [d10_tids[int(c)] for c in classes_str]
        tids: list[int] = []
        for c in classes_str:
            if force_verify or (c not in word_cls_tid_cache):
                c_ids = mtok.encode(base_txt + c, add_special_tokens=add_sp)
                if not c_ids or c_ids[0] != MISTRAL_BOS_ID:
                    c_ids = [MISTRAL_BOS_ID] + c_ids
                assert len(c_ids) == len(base_ids) + 1 and c_ids[:-1] == base_ids, (
                    f"Word concat parity fail {cell_key} {c!r}: {base_ids[-3:]} vs {c_ids[-4:]}"
                )
                tid = int(c_ids[-1])
                if c in word_cls_tid_cache:
                    assert word_cls_tid_cache[c] == tid, (
                        f"Word TID mismatch across forms {cell_key} {c!r}: {word_cls_tid_cache[c]} vs {tid}"
                    )
                else:
                    word_cls_tid_cache[c] = tid
            tids.append(word_cls_tid_cache[c])
        word_concat_checked[cell_key] = len(classes_str)
        return tids

    records: list[dict[str, Any]] = []
    slice_indices: dict[str, list[int]] = {}
    diag_indices: dict[str, list[int]] = {c: [] for c in DIAG_CELLS_8}
    core_set = set(CORE_4FORM_CELLS)
    diag_set = set(DIAG_CELLS_8)

    # 1. All 68 synthetic slices (10,880 items)
    for sname, g_idxs in g_sl.items():
        idxs_m: list[int] = []
        is_core = sname in core_set
        is_diag = sname in diag_set
        is_rec_cell = sname.endswith("_recent") and not sname.endswith("_not_recent")
        for j, gi in enumerate(g_idxs):
            gr = g_recs[gi]
            raw_p = gtok.decode(gr["ids_raw"][1:], skip_special_tokens=False)
            is_digit = bool(gr["is_digit"])
            forms = render_mistral_forms(mtok, raw_p)
            cls_str = list(gr["classes_str"])
            ans_s = str(gr["ans_str"])
            cmp_s = str(gr["comp_str"])
            mid_s = str(gr["mid_str"]) if gr["mid_str"] is not None else None

            cand_tids = _resolve_cand_tids(
                forms["pri_space"][0], forms["pri_space"][1], False, cls_str, is_digit, sname, force_verify=(j == 0)
            )
            # On item 0 of each cell, force-verify concat parity across raw (and pri_colon + free on core cells)!
            if j == 0:
                _resolve_cand_tids(
                    forms["raw"][0], forms["raw"][1], True, cls_str, is_digit, sname + ":raw", force_verify=True
                )
                if is_core:
                    _resolve_cand_tids(
                        forms["pri_colon"][0], forms["pri_colon"][1], False, cls_str, is_digit, sname + ":pri_colon", force_verify=True
                    )
                    _resolve_cand_tids(
                        forms["free"][0], forms["free"][1], False, cls_str, is_digit, sname + ":free", force_verify=True
                    )

            str_to_tid = {cls_str[k]: cand_tids[k] for k in range(len(cls_str))}
            ans_tid = int(str_to_tid[ans_s])
            cmp_tid = int(str_to_tid[cmp_s]) if cmp_s in str_to_tid else (d10_tids[int(cmp_s)] if is_digit else -1)
            mid_tid = int(str_to_tid[mid_s]) if (mid_s is not None and mid_s in str_to_tid) else -1

            span_pri = None
            span_raw = None
            if is_diag:
                span_pri = _extract_diag_spans_mistral(
                    mtok, d10_tids, sname, raw_p, forms["pri_space"][0], forms["pri_space"][1],
                    ans_s, cmp_s, mid_s, is_rec_cell, False,
                )
                span_raw = _extract_diag_spans_mistral(
                    mtok, d10_tids, sname, raw_p, forms["raw"][0], forms["raw"][1],
                    ans_s, cmp_s, mid_s, is_rec_cell, True,
                )

            rec_idx = len(records)
            idxs_m.append(rec_idx)
            if is_diag:
                diag_indices[sname].append(rec_idx)
            records.append(
                {
                    "slice": sname,
                    "subtag": "recent" if is_rec_cell else "not_recent",
                    "n_lines": raw_p.count("\n") + 1,
                    "is_digit": is_digit,
                    "is_recent": is_rec_cell,
                    "ans_digit": int(ans_s) if is_digit else -1,
                    "comp_digit": int(cmp_s) if is_digit else -1,
                    "mid_digit": int(mid_s) if (is_digit and mid_s is not None) else -1,
                    "ans_tid": ans_tid,
                    "comp_tid": cmp_tid,
                    "mid_tid": mid_tid,
                    "cand_tids": cand_tids,
                    "ids_pri_space": forms["pri_space"][1],
                    "ids_raw": forms["raw"][1],
                    "ids_pri_colon": forms["pri_colon"][1] if is_core else None,
                    "ids_free": forms["free"][1] if is_core else None,
                    "span_pri": span_pri,
                    "span_raw": span_raw,
                }
            )
        slice_indices[sname] = idxs_m

    # 2. All 7 Item V cells (1,120 items)
    for cell in ITEM_V_CELLS_7:
        sub = [x for x in v_items if x["cell"] == cell]
        assert len(sub) == 160
        idxs_m = []
        is_diag = cell in diag_set
        for j, x in enumerate(sub):
            raw_p = str(x["raw_prompt"])
            forms = render_mistral_forms(mtok, raw_p)
            ans_s = str(x["ans_str"])
            cmp_s = str(x["comp_str"]) if x.get("comp_str") is not None else None
            mid_s = str(x["mid_str"]) if x.get("mid_str") is not None else None
            is_rec = str(x["subtag"]).startswith("recent_")
            if j == 0:
                for fm_k, add_sp in (("pri_space", False), ("pri_colon", False), ("raw", True), ("free", False)):
                    _resolve_cand_tids(
                        forms[fm_k][0], forms[fm_k][1], add_sp, [str(d) for d in range(10)], True, f"{cell}:{fm_k}", force_verify=True
                    )

            span_pri = None
            span_raw = None
            if is_diag:
                assert cmp_s is not None
                span_pri = _extract_diag_spans_mistral(
                    mtok, d10_tids, cell, raw_p, forms["pri_space"][0], forms["pri_space"][1],
                    ans_s, cmp_s, mid_s, is_rec, False,
                )
                span_raw = _extract_diag_spans_mistral(
                    mtok, d10_tids, cell, raw_p, forms["raw"][0], forms["raw"][1],
                    ans_s, cmp_s, mid_s, is_rec, True,
                )

            rec_idx = len(records)
            idxs_m.append(rec_idx)
            if is_diag:
                diag_indices[cell].append(rec_idx)
            records.append(
                {
                    "slice": cell,
                    "subtag": str(x["subtag"]),
                    "n_lines": raw_p.count("\n") + 1,
                    "is_digit": True,
                    "is_recent": is_rec,
                    "ans_digit": int(ans_s),
                    "comp_digit": int(cmp_s) if cmp_s is not None else -1,
                    "mid_digit": int(mid_s) if mid_s is not None else -1,
                    "ans_tid": int(d10_tids[int(ans_s)]),
                    "comp_tid": int(d10_tids[int(cmp_s)]) if cmp_s is not None else -1,
                    "mid_tid": int(d10_tids[int(mid_s)]) if mid_s is not None else -1,
                    "cand_tids": list(d10_tids),
                    "ids_pri_space": forms["pri_space"][1],
                    "ids_raw": forms["raw"][1],
                    "ids_pri_colon": forms["pri_colon"][1],
                    "ids_free": forms["free"][1],
                    "span_pri": span_pri,
                    "span_raw": span_raw,
                }
            )
        slice_indices[cell] = idxs_m

    assert len(records) == 12_000
    for c in DIAG_CELLS_8:
        assert len(diag_indices[c]) == 160

    # Hash tokenized pri_space & raw for reproducibility (zero text!)
    hashes = {}
    for fk, key in (("pri_space", "ids_pri_space"), ("raw", "ids_raw")):
        hh = hashlib.sha256()
        for r in records:
            hh.update(f"{r['slice']}|{r[key]}|{r['ans_tid']}|{r['comp_tid']}\n".encode("utf-8"))
        hashes[fk] = hh.hexdigest()

    meta = {
        "n_total_records": len(records),
        "n_slices": len(slice_indices),
        "n_diag_items": sum(len(v) for v in diag_indices.values()),
        "word_fams_concat_verified": word_concat_checked,
        "tokenized_hashes": hashes,
    }
    return records, slice_indices, diag_indices, meta


# ---------------------------------------------------------------------------
# Strict-OOF Linear Probes & Bilinear Query-to-Source Matcher (Guard #2)
# ---------------------------------------------------------------------------
def _make_seeded_stratified_half_mask(strata: list[Any] | np.ndarray, seed: int) -> np.ndarray:
    """Deterministic seeded stratified 50/50 split with zero stride-2/4 generator aliasing."""
    n = int(len(strata))
    rng = np.random.default_rng(int(seed))
    mask = np.zeros(n, dtype=bool)
    by_st: dict[str, list[int]] = {}
    for i, s in enumerate(strata):
        by_st.setdefault(str(s), []).append(i)
    leftover: list[int] = []
    for _, idxs in sorted(by_st.items()):
        if len(idxs) >= 2:
            perm = list(rng.permutation(idxs))
            for k, i in enumerate(perm):
                if k % 2 == 0:
                    mask[int(i)] = True
        else:
            leftover.extend(idxs)
    if leftover:
        for k, i in enumerate(rng.permutation(leftover)):
            if k % 2 == 0:
                mask[int(i)] = True
    return mask


def oof_multiclass_ridge_probe(
    X: np.ndarray,
    y: np.ndarray,
    n_classes: int = 10,
    alphas: tuple[float, ...] = (1.0, 10.0, 100.0, 1000.0),
    split_seed: int = 20262941,
) -> dict[str, Any]:
    """Strict 2-fold seeded stratified OOF regularized linear multiclass probe in float64.

    Includes unpenalized class-prior intercept `+ mu_y` and selects alpha on a nested inner
    seeded stratified 50/50 split of the training fold (zero test-fold peeking!).
    """
    X64 = np.asarray(X, dtype=np.float64)
    y_i = np.asarray(y, dtype=np.int64)
    N, D = X64.shape
    m0 = _make_seeded_stratified_half_mask(y_i, seed=split_seed)
    preds = np.full(N, -1, dtype=np.int64)
    chosen_alphas: list[float] = []

    def _fit_pred(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, alpha: float) -> np.ndarray:
        mu_x = Xtr.mean(axis=0, keepdims=True)
        Xc = Xtr - mu_x
        Xt = Xte - mu_x
        Y_oh = np.zeros((len(ytr), n_classes), dtype=np.float64)
        Y_oh[np.arange(len(ytr)), ytr] = 1.0
        mu_y = Y_oh.mean(axis=0, keepdims=True)
        K = Xc @ Xc.T
        K[np.diag_indices_from(K)] += float(alpha)
        dual = np.linalg.solve(K, Y_oh - mu_y)
        scores = (Xt @ Xc.T) @ dual + mu_y
        return np.argmax(scores, axis=-1)

    for fi, tr_mask in enumerate((m0, ~m0)):
        te_mask = ~tr_mask
        Xtr, ytr = X64[tr_mask], y_i[tr_mask]
        Xte = X64[te_mask]
        in_m = _make_seeded_stratified_half_mask(ytr, seed=split_seed + 100 + fi)
        best_a, best_acc = alphas[0], -1.0
        for a in alphas:
            p_in = _fit_pred(Xtr[in_m], ytr[in_m], Xtr[~in_m], a)
            acc_in = float(np.mean(p_in == ytr[~in_m]))
            if acc_in > best_acc:
                best_acc = acc_in
                best_a = a
        chosen_alphas.append(best_a)
        preds[te_mask] = _fit_pred(Xtr, ytr, Xte, best_a)

    return {
        "n": N,
        "oof_acc": round(float(np.mean(preds == y_i)), 6),
        "chosen_alphas": chosen_alphas,
    }


def oof_binary_gold_vs_comp_probe(
    X_gold: np.ndarray,
    X_comp: np.ndarray,
    strata: list[Any] | None = None,
    alphas: tuple[float, ...] = (1.0, 10.0, 100.0, 1000.0),
    split_seed: int = 20262943,
) -> dict[str, Any]:
    """Strict 2-fold seeded stratified item-paired OOF binary linear scorer: can mid-depth source
    states distinguish pos_gold (latest/outer) from pos_comp (earliest/inner)?"""
    Xg = np.asarray(X_gold, dtype=np.float64)
    Xc = np.asarray(X_comp, dtype=np.float64)
    N, D = Xg.shape
    assert Xc.shape == (N, D)
    st_arr = np.asarray([str(s) for s in strata] if strata is not None else ["all"] * N)
    m0 = _make_seeded_stratified_half_mask(st_arr, seed=split_seed)
    sg_oof = np.zeros(N, dtype=np.float64)
    sc_oof = np.zeros(N, dtype=np.float64)

    def _fit_scores(Gtr: np.ndarray, Ctr: np.ndarray, Gte: np.ndarray, Cte: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
        Xtr = np.concatenate([Gtr, Ctr], axis=0)
        ytr = np.concatenate([np.ones(len(Gtr)), -np.ones(len(Ctr))], axis=0)
        mu = Xtr.mean(axis=0, keepdims=True)
        Xtr_c = Xtr - mu
        K = Xtr_c @ Xtr_c.T
        K[np.diag_indices_from(K)] += float(alpha)
        dual = np.linalg.solve(K, ytr)
        sg = ((Gte - mu) @ Xtr_c.T) @ dual
        sc = ((Cte - mu) @ Xtr_c.T) @ dual
        return sg, sc

    for fi, tr_m in enumerate((m0, ~m0)):
        te_m = ~tr_m
        Gtr, Ctr = Xg[tr_m], Xc[tr_m]
        st_tr = st_arr[tr_m]
        in_m = _make_seeded_stratified_half_mask(st_tr, seed=split_seed + 100 + fi)
        best_a, best_acc = alphas[0], -1.0
        for a in alphas:
            sgi, sci = _fit_scores(Gtr[in_m], Ctr[in_m], Gtr[~in_m], Ctr[~in_m], a)
            acc = float(np.mean(sgi > sci))
            if acc > best_acc:
                best_acc = acc
                best_a = a
        sg_te, sc_te = _fit_scores(Gtr, Ctr, Xg[te_m], Xc[te_m], best_a)
        sg_oof[te_m] = sg_te
        sc_oof[te_m] = sc_te

    pair_acc = float(np.mean(sg_oof > sc_oof))
    all_pos = sg_oof[:, None]
    all_neg = sc_oof[None, :]
    auroc = float(np.mean((all_pos > all_neg) + 0.5 * (all_pos == all_neg)))
    return {
        "n_items": N,
        "oof_paired_gold_gt_comp_acc": round(pair_acc, 6),
        "oof_auroc": round(auroc, 6),
    }


def oof_bilinear_query_to_source_match(
    H_ans: np.ndarray,
    cand_states: list[np.ndarray],
    cand_names: list[str],
    strata: list[Any] | None = None,
    pca_k: int = 32,
    alphas: tuple[float, ...] = (1.0, 10.0, 100.0, 1000.0),
    split_seed: int = 20262945,
) -> dict[str, Any]:
    """Strict 2-fold seeded stratified OOF bilinear Q->K matching test (Guard #2):
    Fit ridge projection W (WITH unpenalized intercept `+ mu_y` preserving constant role/recency
    offset!) mapping h_ans -> h_gold in training-fold PCA-k space of source states; score strictly
    OOS by picking argmax_c <W h_ans_i + b, h_cand_{i,c}> among clean non-zero candidates."""
    Ha = np.asarray(H_ans, dtype=np.float64)
    N = Ha.shape[0]
    C = len(cand_states)
    assert C >= 2 and cand_names[0] == "gold"
    H_cands = [np.asarray(x, dtype=np.float64) for x in cand_states]
    st_arr = np.asarray([str(s) for s in strata] if strata is not None else ["all"] * N)

    m0 = _make_seeded_stratified_half_mask(st_arr, seed=split_seed)
    picked = np.full(N, -1, dtype=np.int64)

    def _fit_pick(tr_idx: np.ndarray, te_idx: np.ndarray, alpha: float) -> np.ndarray:
        # Fit source PCA strictly on training fold candidates (zero test-fold leakage!)
        src_tr = np.concatenate([hc[tr_idx] for hc in H_cands], axis=0)
        mu_s = src_tr.mean(axis=0, keepdims=True)
        _, _, Vt = np.linalg.svd(src_tr - mu_s, full_matrices=False)
        k_use = min(int(pca_k), int(Vt.shape[0]))
        V = Vt[:k_use].T  # (D, k_use)

        # Target in PCA space: gold candidate state of training items, preserving unpenalized mean mu_y!
        Y_tr = (H_cands[0][tr_idx] - mu_s) @ V  # (N_tr, k_use)
        mu_y = Y_tr.mean(axis=0, keepdims=True)  # (1, k_use)
        X_tr = Ha[tr_idx]
        mu_a = X_tr.mean(axis=0, keepdims=True)
        Xc = X_tr - mu_a
        K = Xc @ Xc.T
        K[np.diag_indices_from(K)] += float(alpha)
        dual = np.linalg.solve(K, Y_tr - mu_y)  # (N_tr, k_use)
        Q_te = ((Ha[te_idx] - mu_a) @ Xc.T) @ dual + mu_y  # (N_te, k_use)

        # Score dot product against each test item's C candidate source vectors in PCA space
        scores = np.zeros((len(te_idx), C), dtype=np.float64)
        for ci in range(C):
            Kc = (H_cands[ci][te_idx] - mu_s) @ V  # (N_te, k_use)
            scores[:, ci] = np.sum(Q_te * Kc, axis=-1)
        return np.argmax(scores, axis=-1)

    for fi, tr_m in enumerate((m0, ~m0)):
        tr_idx = np.where(tr_m)[0]
        te_idx = np.where(~tr_m)[0]
        in_m = _make_seeded_stratified_half_mask(st_arr[tr_idx], seed=split_seed + 100 + fi)
        in_tr = tr_idx[in_m]
        in_val = tr_idx[~in_m]
        best_a, best_acc = alphas[0], -1.0
        for a in alphas:
            pv = _fit_pick(in_tr, in_val, a)
            acc = float(np.mean(pv == 0))
            if acc > best_acc:
                best_acc = acc
                best_a = a
        picked[te_idx] = _fit_pick(tr_idx, te_idx, best_a)

    return {
        "n_items": N,
        "candidates": cand_names,
        "chance": round(1.0 / C, 4),
        "oof_pick_gold_acc": round(float(np.mean(picked == 0)), 6),
        "pick_rates": {cand_names[ci]: round(float(np.mean(picked == ci)), 5) for ci in range(C)},
    }


# ---------------------------------------------------------------------------
# GPU Part 1: Bulk Multi-Form Census (SDPA bf16, length-sorted, Guard #1 metrics)
# ---------------------------------------------------------------------------
def eval_bulk_census_form(
    lm: Any,
    W_lm: Any,
    records: list[dict[str, Any]],
    item_idxs: list[int],
    ids_key: str,
    d10_tids: list[int],
    space_tid: int,
    nl_tid: int,
    dev: Any,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Run exact next-token census over `item_idxs` using length-sorted SDPA bf16 batches.

    Returns per-slice Guard #1 metrics (top1 acc, restricted acc, P(cand), P(29473),
    top1_is_space_29473_rate, top-3 non-cand token IDs, wrong_eq_comp_rate, wrong_in_12_rate).
    """
    import torch
    import torch.nn.functional as F

    N = len(item_idxs)
    order = sorted(range(N), key=lambda k: len(records[item_idxs[k]][ids_key]))
    pred_top1 = np.zeros(N, dtype=np.int64)
    pred_restr = np.zeros(N, dtype=np.int64)
    p_cand_arr = np.zeros(N, dtype=np.float32)
    p_space_arr = np.zeros(N, dtype=np.float32)

    with torch.inference_mode():
        for st in range(0, N, batch_size):
            b_pos = order[st : st + batch_size]
            seqs = [records[item_idxs[k]][ids_key] for k in b_pos]
            B = len(seqs)
            L_max = max(len(s) for s in seqs)
            inp = torch.full((B, L_max), MISTRAL_PAD_ID, dtype=torch.long, device=dev)
            att = torch.zeros((B, L_max), dtype=torch.long, device=dev)
            lp = torch.empty(B, dtype=torch.long, device=dev)
            for j, s in enumerate(seqs):
                lj = len(s)
                inp[j, :lj] = torch.tensor(s, dtype=torch.long)
                att[j, :lj] = 1
                lp[j] = lj - 1
            out = lm(input_ids=inp, attention_mask=att, use_cache=False).last_hidden_state
            h_last = out[torch.arange(B, device=dev), lp, :]  # (B, D) bf16
            logits = F.linear(h_last, W_lm).float()  # (B, 32768) fp32 (Mistral has no softcap)
            probs = torch.softmax(logits, dim=-1)
            top1_b = logits.argmax(dim=-1).cpu().numpy()
            pspace_b = probs[:, space_tid].cpu().numpy()

            # Group by candidate token set inside batch for vectorized restricted argmax & mass
            cand_groups: dict[tuple[int, ...], list[int]] = {}
            for j, k in enumerate(b_pos):
                ct = tuple(records[item_idxs[k]]["cand_tids"])
                cand_groups.setdefault(ct, []).append(j)
            for ct, j_list in cand_groups.items():
                ct_t = torch.tensor(ct, dtype=torch.long, device=dev)
                jl_t = torch.tensor(j_list, dtype=torch.long, device=dev)
                sub_lg = logits[jl_t][:, ct_t]
                sub_pr = probs[jl_t][:, ct_t]
                r_arg = sub_lg.argmax(dim=-1).cpu().numpy()
                r_mass = sub_pr.sum(dim=-1).cpu().numpy()
                for m_i, j in enumerate(j_list):
                    k = b_pos[j]
                    pred_top1[k] = int(top1_b[j])
                    pred_restr[k] = int(ct[int(r_arg[m_i])])
                    p_cand_arr[k] = float(r_mass[m_i])
                    p_space_arr[k] = float(pspace_b[j])
            del inp, att, lp, out, h_last, logits, probs

    # Aggregate by slice (plus V:S2 global/no_global and V:S1 4-way shape/order splits!)
    by_slice: dict[str, list[int]] = {}
    for k, ri in enumerate(item_idxs):
        sl_name = records[ri]["slice"]
        by_slice.setdefault(sl_name, []).append(k)
        if sl_name == "V:S2_scope_contrast":
            st_tag = str(records[ri]["subtag"])
            sub_k = "V:S2_global" if st_tag.startswith("global_") else "V:S2_no_global"
            by_slice.setdefault(sub_k, []).append(k)
        elif sl_name == "V:S1_scope_shapes":
            st_tag = str(records[ri]["subtag"])
            by_slice.setdefault(f"V:S1_{st_tag}", []).append(k)

    d12_set = {int(d10_tids[1]), int(d10_tids[2])}

    def _cat_tid(tid: int) -> str:
        if tid == space_tid:
            return "space_29473"
        if tid == nl_tid:
            return "newline"
        return "other"

    slice_stats: dict[str, Any] = {}
    for sname, k_list in sorted(by_slice.items()):
        ks = np.asarray(k_list, dtype=np.int64)
        ans_t = np.asarray([records[item_idxs[k]]["ans_tid"] for k in ks], dtype=np.int64)
        cmp_t = np.asarray([records[item_idxs[k]]["comp_tid"] for k in ks], dtype=np.int64)
        is_dig = bool(records[item_idxs[ks[0]]]["is_digit"])
        cand_set = set(records[item_idxs[ks[0]]]["cand_tids"])

        p1 = pred_top1[ks]
        pr = pred_restr[ks]
        ok1 = p1 == ans_t
        okr = pr == ans_t
        w_mask = ~ok1
        nw = int(np.sum(w_mask))

        non_cand_m = np.asarray([int(t) not in cand_set for t in p1], dtype=bool)
        nc_counts = Counter(int(t) for t in p1[non_cand_m])
        top3_nc = [
            {"tid": int(tid), "count": int(cnt), "rate": round(cnt / len(ks), 5), "cat": _cat_tid(int(tid))}
            for tid, cnt in nc_counts.most_common(3)
        ]

        valid_w = w_mask & (cmp_t >= 0)
        w_eq_comp = float(np.mean(p1[valid_w] == cmp_t[valid_w])) if bool(np.any(valid_w)) else 0.0
        w_in_12 = (
            float(np.mean([int(t) in d12_set for t in p1[w_mask]])) if (nw > 0 and is_dig) else 0.0
        )

        acc1 = float(np.mean(ok1))
        if acc1 < 0.15:
            band = "FLOOR_UNINFORMATIVE"
        elif acc1 > 0.98:
            band = "CEILING_NEAR1"
        else:
            band = "INFORMATIVE"

        slice_stats[sname] = {
            "n": int(len(ks)),
            "acc_top1": round(acc1, 6),
            "acc_restricted": round(float(np.mean(okr)), 6),
            "p_cand_mass": round(float(np.mean(p_cand_arr[ks])), 6),
            "p_space_29473": round(float(np.mean(p_space_arr[ks])), 6),
            "top1_is_space_29473_rate": round(float(np.mean(p1 == space_tid)), 6),
            "non_cand_top1_rate": round(float(np.mean(non_cand_m)), 6),
            "top3_non_cand_tids": top3_nc,
            "n_wrong_top1": nw,
            "wrong_eq_comp_rate": round(w_eq_comp, 5),
            "wrong_in_12_rate": round(w_in_12, 5),
            "informativeness": band,
        }

    # Standard aggregate rollups
    aggs: dict[str, Any] = {}
    if all(c in slice_stats for c in WEAK8_CELLS):
        aggs["WEAK8_top1"] = round(float(np.mean([slice_stats[c]["acc_top1"] for c in WEAK8_CELLS])), 6)
        aggs["WEAK8_restricted"] = round(float(np.mean([slice_stats[c]["acc_restricted"] for c in WEAK8_CELLS])), 6)
        aggs["table_rows_2_top1"] = round(
            0.5 * (slice_stats["s3a:table_rows_not_recent"]["acc_top1"] + slice_stats["s3a:table_rows_recent"]["acc_top1"]),
            6,
        )
        aggs["table_rows_2_restricted"] = round(
            0.5 * (slice_stats["s3a:table_rows_not_recent"]["acc_restricted"] + slice_stats["s3a:table_rows_recent"]["acc_restricted"]),
            6,
        )
    if all(c in slice_stats for c in ITEM_V_CELLS_7):
        aggs["V_ALL_7_top1"] = round(float(np.mean([slice_stats[c]["acc_top1"] for c in ITEM_V_CELLS_7])), 6)
        aggs["V_ALL_7_restricted"] = round(float(np.mean([slice_stats[c]["acc_restricted"] for c in ITEM_V_CELLS_7])), 6)
        aggs["V_T1_T2_top1"] = round(
            0.5 * (slice_stats["V:T1_table_near"]["acc_top1"] + slice_stats["V:T2_table_markdown"]["acc_top1"]), 6
        )
        aggs["V_T1_T2_restricted"] = round(
            0.5 * (slice_stats["V:T1_table_near"]["acc_restricted"] + slice_stats["V:T2_table_markdown"]["acc_restricted"]), 6
        )

    return {"aggregates": aggs, "slices": slice_stats}


# ---------------------------------------------------------------------------
# GPU Part 2 + Part 3 Combined Streaming Pass (Guard #2 & Guard #3: Zero OOM!)
# ---------------------------------------------------------------------------
def run_mistral_streaming_autopsy(
    lm: Any,
    W_lm: Any,
    records: list[dict[str, Any]],
    item_idxs: list[int],
    ids_key: str,
    span_key: str,
    d10_tids: list[int],
    dev: Any,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Single streaming layer-by-layer pass over `item_idxs` on Mistral-7B-Instruct-v0.3.

    Computes simultaneously with < 2 MB attention overhead (Guard #3: NEVER caches (B, 32, L, L)):
      - 33-depth h_ans logit lens (emb + L0..L31): top1, d10_logits, h_rms
      - h_ans states at PROBE_LAYERS_ANS (L12, L16, L20, L24, L28, L31) for strict-OOF digit probes
      - Source candidate token states at PROBE_LAYERS_SRC (L12, L16, L20, L24) for pos_gold, pos_comp,
        pos_mid (if present), pos_gold_end, pos_other_last (if present) for Guard #2 Form availability!
      - Streaming q_ans ((B, 32, 1, L)) attention mass onto gold/comp/mid/other_last/other_rest/gold_end/
        chat_prefix/chat_suffix for ALL 32x32 = 1,024 heads!
      - Exact algebraic 1,057-component linear DLA (emb + 1,024 heads + 32 MLPs) onto all 10 digits,
        with Gate A1 (exact fp32 head-sum linearity <= 1e-4), Gate A2 (bf16 o_proj diff <= 0.15), and
        Gate B (total 64-step bf16 residual drift vs actual logits <= 0.35 max / <= 0.08 mean)!
    """
    import torch
    import torch.nn.functional as F
    from transformers.models.mistral.modeling_mistral import apply_rotary_pos_emb, repeat_kv

    layers = lm.layers
    n_layers = len(layers)
    assert n_layers == MISTRAL_N_LAYERS
    D = int(lm.config.hidden_size)
    n_q = int(lm.config.num_attention_heads)
    n_kv = int(lm.config.num_key_value_heads)
    hd = D // n_q
    n_rep = n_q // n_kv
    assert n_q == MISTRAL_N_Q_HEADS and n_kv == MISTRAL_N_KV_HEADS and hd == MISTRAL_HEAD_DIM

    d10_t = torch.tensor(d10_tids, dtype=torch.long, device=dev)
    W_d10_f32 = W_lm[d10_t].detach().float()  # (10, D)
    fnorm = lm.norm
    fnorm_w_f32 = fnorm.weight.detach().float()  # (D,)
    fnorm_eps = float(fnorm.variance_epsilon)
    # Precompute weighted unembedding for fast exact pre-RMS DLA projection: (10, D)
    W_d10_weighted_t = (W_d10_f32 * fnorm_w_f32.unsqueeze(0)).t().contiguous()  # (D, 10)

    N = len(item_idxs)
    n_depths = 1 + n_layers  # 33: emb, L0..L31

    # Output CPU buffers
    ll_top1 = np.zeros((n_depths, N), dtype=np.int64)
    ll_d10_logits = np.zeros((n_depths, N, 10), dtype=np.float32)
    ll_h_rms = np.zeros((n_depths, N), dtype=np.float32)
    final_top1 = np.zeros(N, dtype=np.int64)
    final_d10_logits = np.zeros((N, 10), dtype=np.float32)

    h_ans_probes = {l: np.zeros((N, D), dtype=np.float32) for l in PROBE_LAYERS_ANS}
    src_probes: dict[int, dict[str, np.ndarray]] = {
        l: {
            "gold": np.zeros((N, D), dtype=np.float32),
            "comp": np.zeros((N, D), dtype=np.float32),
            "mid": np.zeros((N, D), dtype=np.float32),
            "gold_end": np.zeros((N, D), dtype=np.float32),
            "other_last": np.zeros((N, D), dtype=np.float32),
        }
        for l in PROBE_LAYERS_SRC
    }

    # Streaming 1,024-head attention accumulators (per item -> (N, 32, 32) float32; 8 arrays x 1280 x 1024 x 4B = ~40 MB CPU!)
    attn_keys = ("p_gold", "p_comp", "p_mid", "p_gold_end", "p_other_last", "p_other_rest", "p_chat_prefix", "p_chat_suffix")
    attn_arrs = {k: np.zeros((N, n_layers, n_q), dtype=np.float32) for k in attn_keys}

    # Exact linear DLA arrays on CPU (divided by final RMS_f at end of each batch!)
    dla_emb = np.zeros((N, 10), dtype=np.float32)
    dla_heads = np.zeros((N, n_layers, n_q, 10), dtype=np.float32)  # 1280 x 32 x 32 x 10 x 4B = 52 MB CPU!
    dla_mlps = np.zeros((N, n_layers, 10), dtype=np.float32)
    rms_final_arr = np.zeros(N, dtype=np.float32)

    dla_alg_f32_max_err = 0.0
    dla_bf16_oproj_max_err = 0.0
    dla_max_abs_err = 0.0
    dla_mean_abs_err_sum = 0.0
    dla_err_cnt = 0

    probe_ans_set = set(PROBE_LAYERS_ANS)
    probe_src_set = set(PROBE_LAYERS_SRC)

    order = sorted(range(N), key=lambda k: len(records[item_idxs[k]][ids_key]))

    with torch.inference_mode():
        for st in range(0, N, batch_size):
            b_pos = order[st : st + batch_size]
            B = len(b_pos)
            seqs = [records[item_idxs[k]][ids_key] for k in b_pos]
            spans = [records[item_idxs[k]][span_key] for k in b_pos]
            L_max = max(len(s) for s in seqs)

            inp = torch.full((B, L_max), MISTRAL_PAD_ID, dtype=torch.long, device=dev)
            att_1d = torch.zeros((B, L_max), dtype=torch.bool, device=dev)
            lp_list = [len(s) - 1 for s in seqs]
            for j, s in enumerate(seqs):
                lj = len(s)
                inp[j, :lj] = torch.tensor(s, dtype=torch.long)
                att_1d[j, :lj] = True
            lp_t = torch.tensor(lp_list, dtype=torch.long, device=dev)
            bar = torch.arange(B, device=dev)

            # Build exact causal+pad 4D bool mask for SDPA (B, 1, L, L) matching HF MistralModel, and 1-row mask for q_ans
            q_i = torch.arange(L_max, device=dev)[None, None, :, None]
            k_i = torch.arange(L_max, device=dev)[None, None, None, :]
            ok_4d = (k_i <= q_i) & att_1d[:, None, None, :]
            ok_ans = (k_i <= lp_t[:, None, None, None]) & att_1d[:, None, None, :]

            pos_ids = torch.arange(L_max, device=dev).unsqueeze(0)
            h = lm.embed_tokens(inp)  # (B, L, D) bf16
            cos, sin = lm.rotary_emb(h, pos_ids)

            # Depth 0 (emb) logit lens + DLA pre-RMS
            h_ans_0 = h[bar, lp_t, :]  # (B, D) bf16
            h_ans_0_f32 = h_ans_0.float()
            rms0 = torch.sqrt(h_ans_0_f32.pow(2).mean(dim=-1, keepdim=True) + fnorm_eps)
            lg0 = F.linear(fnorm(h_ans_0), W_lm).float()
            t1_0 = lg0.argmax(dim=-1).cpu().numpy()
            d10_0 = lg0[:, d10_t].cpu().numpy()
            rms0_np = rms0[:, 0].cpu().numpy()
            for j, k in enumerate(b_pos):
                ll_top1[0, k] = int(t1_0[j])
                ll_d10_logits[0, k] = d10_0[j]
                ll_h_rms[0, k] = float(rms0_np[j])

            # Pre-RMS DLA buffers for current batch (on GPU, divided by final rms_f at layer 31!)
            b_emb_pre = torch.matmul(h_ans_0_f32, W_d10_weighted_t)  # (B, 10)
            b_heads_pre = torch.zeros((B, n_layers, n_q, 10), dtype=torch.float32, device=dev)
            b_mlps_pre = torch.zeros((B, n_layers, 10), dtype=torch.float32, device=dev)
            b_recon_h_f32_exact = h_ans_0_f32.clone()  # pure fp32 o_proj head sum + mlp sum
            b_recon_h_bf16_delta = h_ans_0_f32.clone()  # bf16 delta_attn + delta_mlp sum

            for l in range(n_layers):
                layer = layers[l]
                sa = layer.self_attn
                assert sa.o_proj.bias is None and layer.mlp.down_proj.bias is None

                # --- Self-Attention (SDPA full sequence + streaming single-row q_ans eager!) ---
                residual = h
                h_norm = layer.input_layernorm(h)

                q_all = sa.q_proj(h_norm).view(B, L_max, n_q, hd).transpose(1, 2)  # (B, 32, L, 128)
                k_all = sa.k_proj(h_norm).view(B, L_max, n_kv, hd).transpose(1, 2)  # (B, 8, L, 128)
                v_all = sa.v_proj(h_norm).view(B, L_max, n_kv, hd).transpose(1, 2)  # (B, 8, L, 128)
                q_all, k_all = apply_rotary_pos_emb(q_all, k_all, cos, sin)

                # Expand KV for GQA (B, 32, L, 128) — only ~20 MB at B=16, L=160!
                k_exp = repeat_kv(k_all, n_rep)
                v_exp = repeat_kv(v_all, n_rep)

                # 1. Full sequence via memory-efficient SDPA (bool mask matches HF MistralModel!)
                attn_out = F.scaled_dot_product_attention(
                    q_all, k_exp, v_exp, attn_mask=ok_4d, dropout_p=0.0, scale=float(sa.scaling)
                )  # (B, 32, L, 128)
                attn_flat = attn_out.transpose(1, 2).reshape(B, L_max, D).contiguous()
                delta_attn = sa.o_proj(attn_flat)

                # 2. Streaming final-query row q_ans ONLY: (B, 32, 1, 128) @ (B, 32, 128, L) -> (B, 32, 1, L) < 0.5 MB!
                q_ans = q_all[bar, :, lp_t, :].unsqueeze(2)  # (B, 32, 1, 128)
                scores_ans = torch.matmul(q_ans.float(), k_exp.float().transpose(-2, -1)) * float(sa.scaling)
                scores_ans = torch.where(ok_ans, scores_ans, torch.full_like(scores_ans, float("-inf")))
                probs_ans = torch.softmax(scores_ans, dim=-1)  # (B, 32, 1, L) fp32
                probs_ans_2d = probs_ans[:, :, 0, :].cpu().numpy()  # (B, 32, L)

                # Aggregate candidate-span attention immediately on CPU & discard
                for j, k in enumerate(b_pos):
                    sp = spans[j]
                    pj = probs_ans_2d[j]  # (32, L)
                    attn_arrs["p_gold"][k, l] = pj[:, sp["pos_gold"]]
                    attn_arrs["p_comp"][k, l] = pj[:, sp["pos_comp"]]
                    if sp["pos_mid"] >= 0:
                        attn_arrs["p_mid"][k, l] = pj[:, sp["pos_mid"]]
                    attn_arrs["p_gold_end"][k, l] = pj[:, sp["pos_gold_end"]]
                    if sp["pos_other_last"]:
                        attn_arrs["p_other_last"][k, l] = pj[:, sp["pos_other_last"]].sum(axis=-1)
                    if sp["pos_other_rest"]:
                        attn_arrs["p_other_rest"][k, l] = pj[:, sp["pos_other_rest"]].sum(axis=-1)
                    if sp["pos_chat_prefix"]:
                        attn_arrs["p_chat_prefix"][k, l] = pj[:, sp["pos_chat_prefix"]].sum(axis=-1)
                    if sp["pos_chat_suffix"]:
                        attn_arrs["p_chat_suffix"][k, l] = pj[:, sp["pos_chat_suffix"]].sum(axis=-1)

                # Exact per-head residual contribution at t_ans -> project directly onto W_d10_weighted_t!
                # Use SDPA's exact attn_out[bar, :, lp_t, :] (matches delta_attn[bar, lp_t] identically!)
                head_ctx_ans = attn_out[bar, :, lp_t, :].float()  # (B, 32, 128)
                # W_o is (D, 32*128) -> reshape to (D, 32, 128); contract W_o with W_d10_weighted_t (D, 10) -> (32, 128, 10)
                W_o_f32 = sa.o_proj.weight.detach().float()  # (D, 4096)
                W_o_d10 = torch.matmul(W_o_f32.t(), W_d10_weighted_t).view(n_q, hd, 10)  # (32, 128, 10)
                b_heads_pre[:, l, :, :] = torch.einsum("bhd,hdk->bhk", head_ctx_ans, W_o_d10)
                b_recon_h_f32_exact = b_recon_h_f32_exact + F.linear(attn_flat[bar, lp_t, :].float(), W_o_f32)
                b_recon_h_bf16_delta = b_recon_h_bf16_delta + delta_attn[bar, lp_t, :].float()

                h = residual + delta_attn
                del q_all, k_all, v_all, k_exp, v_exp, attn_out, attn_flat, delta_attn, q_ans, scores_ans, probs_ans, head_ctx_ans, W_o_f32, W_o_d10

                # --- MLP block ---
                residual = h
                delta_mlp = layer.mlp(layer.post_attention_layernorm(h))
                d_mlp_ans_f32 = delta_mlp[bar, lp_t, :].float()
                b_mlps_pre[:, l, :] = torch.matmul(d_mlp_ans_f32, W_d10_weighted_t)
                b_recon_h_f32_exact = b_recon_h_f32_exact + d_mlp_ans_f32
                b_recon_h_bf16_delta = b_recon_h_bf16_delta + d_mlp_ans_f32
                h = residual + delta_mlp
                del delta_mlp, d_mlp_ans_f32

                # Logit lens at layer l (depth 1 + l)
                h_ans_l = h[bar, lp_t, :]
                h_ans_l_f32 = h_ans_l.float()
                rmsl = torch.sqrt(h_ans_l_f32.pow(2).mean(dim=-1, keepdim=True) + fnorm_eps)
                lgl = F.linear(fnorm(h_ans_l), W_lm).float()
                t1_l = lgl.argmax(dim=-1).cpu().numpy()
                d10_l = lgl[:, d10_t].cpu().numpy()
                rmsl_np = rmsl[:, 0].cpu().numpy()
                d_idx = 1 + l
                for j, k in enumerate(b_pos):
                    ll_top1[d_idx, k] = int(t1_l[j])
                    ll_d10_logits[d_idx, k] = d10_l[j]
                    ll_h_rms[d_idx, k] = float(rmsl_np[j])

                # Capture h_ans & source token probes at requested layers
                if l in probe_ans_set:
                    ha_np = h_ans_l_f32.cpu().numpy()
                    for j, k in enumerate(b_pos):
                        h_ans_probes[l][k] = ha_np[j]
                if l in probe_src_set:
                    h_cpu = h.float().cpu().numpy()  # (B, L, D) ~16 x 160 x 4096 x 4B = 40 MB temporary
                    for j, k in enumerate(b_pos):
                        sp = spans[j]
                        src_probes[l]["gold"][k] = h_cpu[j, sp["pos_gold"]]
                        src_probes[l]["comp"][k] = h_cpu[j, sp["pos_comp"]]
                        src_probes[l]["gold_end"][k] = h_cpu[j, sp["pos_gold_end"]]
                        if sp["pos_mid"] >= 0:
                            src_probes[l]["mid"][k] = h_cpu[j, sp["pos_mid"]]
                        if sp["pos_other_last"]:
                            src_probes[l]["other_last"][k] = h_cpu[j, sp["pos_other_last"][0]]
                    del h_cpu

            # Final logits & exact algebraic DLA verification!
            h_f = h[bar, lp_t, :]
            h_f_f32 = h_f.float()
            rms_f = torch.sqrt(h_f_f32.pow(2).mean(dim=-1, keepdim=True) + fnorm_eps)  # (B, 1)
            lg_f = F.linear(fnorm(h_f), W_lm).float()
            t1_f = lg_f.argmax(dim=-1).cpu().numpy()
            d10_f = lg_f[:, d10_t]

            # Normalize DLA components by final RMS_f
            b_emb_norm = b_emb_pre / rms_f
            b_heads_norm = b_heads_pre / rms_f[:, None, None, :]
            b_mlps_norm = b_mlps_pre / rms_f[:, None, :]

            # Gate A1: pure fp32 algebraic head-sum linearity check (must be <= 1e-4!)
            recon_d10 = b_emb_norm + b_heads_norm.sum(dim=(1, 2)) + b_mlps_norm.sum(dim=1)
            alg_d10_exact = torch.matmul(b_recon_h_f32_exact / rms_f, W_d10_weighted_t)
            alg_err_f32 = float((recon_d10 - alg_d10_exact).abs().max().item())
            dla_alg_f32_max_err = max(dla_alg_f32_max_err, alg_err_f32)
            assert alg_err_f32 <= 1e-4, f"Gate A1 exact fp32 head-sum linearity error: {alg_err_f32}"

            # Gate A2: bf16 o_proj GEMM rounding diff across 32 layers
            alg_d10_bf16 = torch.matmul(b_recon_h_bf16_delta / rms_f, W_d10_weighted_t)
            oproj_err = float((recon_d10 - alg_d10_bf16).abs().max().item())
            dla_bf16_oproj_max_err = max(dla_bf16_oproj_max_err, oproj_err)
            assert oproj_err <= 0.15, f"Gate A2 bf16 o_proj diff unexpectedly large: {oproj_err}"

            # Gate B: total 64-step bf16 residual accumulation drift vs actual logits
            diff = (recon_d10 - d10_f).abs()
            dla_max_abs_err = max(dla_max_abs_err, float(diff.max().item()))
            dla_mean_abs_err_sum += float(diff.sum().item())
            dla_err_cnt += int(diff.numel())

            d10_f_np = d10_f.cpu().numpy()
            rms_f_np = rms_f[:, 0].cpu().numpy()
            b_emb_np = b_emb_norm.cpu().numpy()
            b_heads_np = b_heads_norm.cpu().numpy()
            b_mlps_np = b_mlps_norm.cpu().numpy()
            for j, k in enumerate(b_pos):
                final_top1[k] = int(t1_f[j])
                final_d10_logits[k] = d10_f_np[j]
                rms_final_arr[k] = float(rms_f_np[j])
                dla_emb[k] = b_emb_np[j]
                dla_heads[k] = b_heads_np[j]
                dla_mlps[k] = b_mlps_np[j]

            del inp, att_1d, lp_t, bar, ok_4d, ok_ans, pos_ids, cos, sin, h
            del h_ans_0, h_ans_0_f32, rms0, lg0, h_ans_l, h_ans_l_f32, rmsl, lgl
            del h_f, h_f_f32, rms_f, lg_f, d10_f, b_emb_pre, b_heads_pre, b_mlps_pre
            del b_recon_h_f32_exact, b_recon_h_bf16_delta
            del b_emb_norm, b_heads_norm, b_mlps_norm, recon_d10, alg_d10_exact, alg_d10_bf16, diff

    assert int(np.sum(ll_top1[-1] != final_top1)) == 0
    assert float(np.max(np.abs(ll_d10_logits[-1] - final_d10_logits))) <= 1e-4
    dla_mean_err = dla_mean_abs_err_sum / max(1, dla_err_cnt)
    assert dla_max_abs_err <= 0.35 and dla_mean_err <= 0.08, (dla_max_abs_err, dla_mean_err)

    return {
        "final_top1": final_top1,
        "final_d10_logits": final_d10_logits,
        "ll_top1": ll_top1,
        "ll_d10_logits": ll_d10_logits,
        "ll_h_rms": ll_h_rms,
        "h_ans_probes": h_ans_probes,
        "src_probes": src_probes,
        "attn": attn_arrs,
        "dla_emb": dla_emb,
        "dla_heads": dla_heads,
        "dla_mlps": dla_mlps,
        "rms_final": rms_final_arr,
        "dla_alg_f32_max_err": round(dla_alg_f32_max_err, 8),
        "dla_bf16_oproj_max_err": round(dla_bf16_oproj_max_err, 6),
        "dla_max_abs_err": round(dla_max_abs_err, 6),
        "dla_mean_abs_err": round(dla_mean_err, 6),
    }


# ---------------------------------------------------------------------------
# Untouched chat50 Greedy Reference on Mistral (Zero Text Stored)
# ---------------------------------------------------------------------------
def eval_mistral_chat50_untouched(
    model: Any, mtok: Any, dev: Any, max_new_tokens: int = 48
) -> dict[str, Any]:
    """Generate untouched greedy 48-token replies on the exact 50 chat50 prompts (zero text stored)."""
    import torch

    chat50_p = v0935.default_chat50_path()
    chat50_sha = old_s2.sha256_file(chat50_p)
    assert chat50_sha == v0935.EXPECTED_CHAT50_SHA
    reqs = list(json.loads(chat50_p.read_text(encoding="utf-8"))["requests"])
    assert len(reqs) == 50

    prompt_ids = []
    for r in reqs:
        txt = str(mtok.apply_chat_template([{"role": "user", "content": r}], tokenize=False, add_generation_prompt=True))
        ids = [int(x) for x in mtok.encode(txt, add_special_tokens=False)]
        assert ids[0] == MISTRAL_BOS_ID and (len(ids) < 2 or ids[1] != MISTRAL_BOS_ID)
        prompt_ids.append(ids)

    hsh = hashlib.sha256()
    lens: list[int] = []
    n_eos = 0
    with torch.inference_mode():
        # Batch greedy generation (left-padded with explicit attention_mask!)
        for st in range(0, 50, 10):
            batch_seqs = prompt_ids[st : st + 10]
            B = len(batch_seqs)
            L_max = max(len(s) for s in batch_seqs)
            inp = torch.full((B, L_max), MISTRAL_PAD_ID, dtype=torch.long, device=dev)
            att = torch.zeros((B, L_max), dtype=torch.long, device=dev)
            for j, s in enumerate(batch_seqs):
                lj = len(s)
                inp[j, L_max - lj :] = torch.tensor(s, dtype=torch.long)
                att[j, L_max - lj :] = 1
            gen = model.generate(
                input_ids=inp,
                attention_mask=att,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=MISTRAL_PAD_ID,
                eos_token_id=MISTRAL_EOS_ID,
            )
            for j in range(B):
                rep_toks = [int(t) for t in gen[j, L_max:].tolist()]
                hit_eos = False
                clean_toks = []
                for t in rep_toks:
                    if t == MISTRAL_EOS_ID:
                        hit_eos = True
                        break
                    clean_toks.append(t)
                if hit_eos:
                    n_eos += 1
                lens.append(len(clean_toks))
                hsh.update((",".join(str(x) for x in clean_toks) + "\n").encode("utf-8"))
            del inp, att, gen

    return {
        "chat50_requests_sha256": chat50_sha,
        "n_prompts": 50,
        "max_new_tokens": max_new_tokens,
        "replies_tok_ids_sha256": hsh.hexdigest(),
        "mean_reply_len": round(float(np.mean(lens)), 2),
        "eos_rate": round(n_eos / 50.0, 4),
    }


# ---------------------------------------------------------------------------
# Analysis Helpers: Logit Lens, Head Rankings, & Control Selection
# ---------------------------------------------------------------------------
def summarize_33depth_logit_lens(
    aut: dict[str, Any],
    local_idxs: np.ndarray,
    ans_digits: np.ndarray,
    comp_digits: np.ndarray,
    d10_tids: list[int],
) -> dict[str, Any]:
    """Summarize 33-depth logit lens (every 4th layer + L24..L31) for a diagnostic cell."""
    ans_d = ans_digits[local_idxs]
    cmp_d = comp_digits[local_idxs]
    ans_t = np.asarray([d10_tids[int(d)] for d in ans_d], dtype=np.int64)
    rows = np.arange(len(local_idxs))

    key_depths = {0, 5, 9, 13, 17, 19, 21, 23, 25, 26, 27, 28, 29, 30, 31, 32}  # emb, L4, L8, L12, L16, L18, L20, L22, L24..L31
    out: dict[str, Any] = {}
    best_d10 = -1.0
    best_layer = "emb"
    best_di = 0
    all_summaries: dict[int, dict[str, Any]] = {}
    for di in range(aut["ll_d10_logits"].shape[0]):
        name = "emb" if di == 0 else f"L{di - 1}_out"
        t1 = float(np.mean(aut["ll_top1"][di, local_idxs] == ans_t))
        lg = aut["ll_d10_logits"][di, local_idxs, :]
        d10_acc = float(np.mean(np.argmax(lg, axis=-1) == ans_d))
        m_gc = float(np.mean(lg[rows, ans_d] - lg[rows, cmp_d]))
        rms_m = float(np.mean(aut["ll_h_rms"][di, local_idxs]))
        s_row = {
            "top1_acc": round(t1, 5),
            "d10_acc": round(d10_acc, 5),
            "margin_gold_minus_comp": round(m_gc, 4),
            "h_rms": round(rms_m, 4),
        }
        all_summaries[di] = s_row
        if d10_acc > best_d10:
            best_d10 = d10_acc
            best_layer = name
            best_di = di
    for di in sorted(key_depths | {best_di}):
        name = "emb" if di == 0 else f"L{di - 1}_out"
        out[name] = all_summaries[di]
    final_d10 = out["L31_out"]["d10_acc"]
    return {
        "n": int(len(local_idxs)),
        "best_d10_acc": round(best_d10, 5),
        "best_d10_layer": best_layer,
        "final_top1_acc": out["L31_out"]["top1_acc"],
        "final_d10_acc": final_d10,
        "internal_drop_best_minus_final_d10": round(best_d10 - final_d10, 5),
        "depths": out,
    }


def rank_1024_heads_and_32_mlps(
    aut: dict[str, Any],
    local_idxs: np.ndarray,
    ans_digits: np.ndarray,
    comp_digits: np.ndarray,
    has_mid: bool,
    aut_raw: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Rank all 1,024 heads (attention + exact linear DLA) and all 32 MLPs on `local_idxs`."""
    N_sub = len(local_idxs)
    ans_d = ans_digits[local_idxs]
    cmp_d = comp_digits[local_idxs]
    rows = np.arange(N_sub)

    p_g = aut["attn"]["p_gold"][local_idxs].mean(axis=0)  # (32, 32)
    p_c = aut["attn"]["p_comp"][local_idxs].mean(axis=0)
    p_m = aut["attn"]["p_mid"][local_idxs].mean(axis=0) if has_mid else np.zeros_like(p_g)
    p_ge = aut["attn"]["p_gold_end"][local_idxs].mean(axis=0)
    p_ol = aut["attn"]["p_other_last"][local_idxs].mean(axis=0)
    p_either = p_g + p_c + p_m

    # Exact DLA per head (32, 32) onto gold, comp, margin = gold - comp, and mean('1','2')
    dh = aut["dla_heads"][local_idxs]  # (N_sub, 32, 32, 10)
    dla_g = dh[rows, :, :, ans_d].mean(axis=0)  # (32, 32)
    dla_c = dh[rows, :, :, cmp_d].mean(axis=0)  # (32, 32)
    dla_margin = dla_g - dla_c
    dla_12 = 0.5 * (dh[:, :, :, 1] + dh[:, :, :, 2]).mean(axis=0)
    frac_with_ol = float(np.mean(aut["attn"]["p_other_last"][local_idxs].max(axis=(1, 2)) > 0.0))

    head_rows = []
    for l in range(MISTRAL_N_LAYERS):
        for h in range(MISTRAL_N_Q_HEADS):
            head_rows.append(
                {
                    "head": f"L{l}H{h}",
                    "layer": l,
                    "h_idx": h,
                    "p_either": round(float(p_either[l, h]), 5),
                    "p_gold": round(float(p_g[l, h]), 5),
                    "p_comp": round(float(p_c[l, h]), 5),
                    "p_mid": round(float(p_m[l, h]), 5),
                    "p_gold_end": round(float(p_ge[l, h]), 5),
                    "p_other_last": round(float(p_ol[l, h]), 5),
                    "dla_gold": round(float(dla_g[l, h]), 4),
                    "dla_comp": round(float(dla_c[l, h]), 4),
                    "dla_margin": round(float(dla_margin[l, h]), 4),
                    "dla_12": round(float(dla_12[l, h]), 4),
                }
            )

    top15_attn_either = sorted(head_rows, key=lambda x: x["p_either"], reverse=True)[:15]
    top15_attn_gold = sorted(head_rows, key=lambda x: x["p_gold"], reverse=True)[:15]
    top15_dla_pos_margin = sorted(head_rows, key=lambda x: x["dla_margin"], reverse=True)[:15]
    top12_dla_neg_margin = sorted(head_rows, key=lambda x: x["dla_margin"])[:12]
    top12_dampers_neg_gold = sorted(head_rows, key=lambda x: x["dla_gold"])[:12]

    # 32-layer MLP DLA breakdown
    dm = aut["dla_mlps"][local_idxs]  # (N_sub, 32, 10)
    mlp_g = dm[rows, :, ans_d].mean(axis=0)
    mlp_c = dm[rows, :, cmp_d].mean(axis=0)
    mlp_m = mlp_g - mlp_c
    mlp_12 = 0.5 * (dm[:, :, 1] + dm[:, :, 2]).mean(axis=0)

    mlp_rows = []
    for l in range(MISTRAL_N_LAYERS):
        rec = {
            "layer": f"L{l}_MLP",
            "dla_gold": round(float(mlp_g[l]), 4),
            "dla_comp": round(float(mlp_c[l]), 4),
            "dla_margin": round(float(mlp_m[l]), 4),
            "dla_12": round(float(mlp_12[l]), 4),
        }
        if aut_raw is not None:
            dm_r = aut_raw["dla_mlps"][local_idxs]
            rm_l = (dm_r[rows, :, ans_d] - dm_r[rows, :, cmp_d]).mean(axis=0)
            rec["raw_dla_margin"] = round(float(rm_l[l]), 4)
            rec["shift_pri_minus_raw"] = round(float(mlp_m[l] - rm_l[l]), 4)
        mlp_rows.append(rec)

    top10_mlp_neg = sorted(mlp_rows, key=lambda x: x["dla_margin"])[:10]
    top10_mlp_pos = sorted(mlp_rows, key=lambda x: x["dla_margin"], reverse=True)[:10]

    # Size-matched same-layer control suggestions for the top-6 attn_either heads (lowest p_either + |dla_margin|)
    chosen_top6 = top15_attn_either[:6]
    chosen_set = {(x["layer"], x["h_idx"]) for x in chosen_top6}
    by_layer: dict[int, list[dict[str, Any]]] = {}
    for hr in head_rows:
        by_layer.setdefault(hr["layer"], []).append(hr)
    ctrl_suggestions = []
    used_ctrl: set[tuple[int, int]] = set()
    for ch in chosen_top6:
        cands = [
            x for x in by_layer[ch["layer"]]
            if (x["layer"], x["h_idx"]) not in chosen_set and (x["layer"], x["h_idx"]) not in used_ctrl
        ]
        cands.sort(key=lambda x: (x["p_either"] + 0.1 * abs(x["dla_margin"])))
        pick = cands[0]
        used_ctrl.add((pick["layer"], pick["h_idx"]))
        ctrl_suggestions.append(
            {
                "matched_to": ch["head"],
                "control_head": pick["head"],
                "p_either": pick["p_either"],
                "dla_margin": pick["dla_margin"],
            }
        )

    return {
        "frac_items_with_other_last": round(frac_with_ol, 4),
        "top15_attn_either": top15_attn_either,
        "top15_attn_gold": top15_attn_gold,
        "top15_dla_pos_margin": top15_dla_pos_margin,
        "top12_dla_neg_margin": top12_dla_neg_margin,
        "top12_dampers_neg_gold": top12_dampers_neg_gold,
        "top10_mlp_neg_margin": top10_mlp_neg,
        "top10_mlp_pos_margin": top10_mlp_pos,
        "mlp_sum_L24_31_margin": round(float(np.sum(mlp_m[24:32])), 4),
        "mlp_sum_L28_31_margin": round(float(np.sum(mlp_m[28:32])), 4),
        "suggested_same_layer_controls_for_top6": ctrl_suggestions,
    }


# ---------------------------------------------------------------------------
# Unit Tests (--mode self_test, CPU-only)
# ---------------------------------------------------------------------------
def _unit_test_oof_probes() -> None:
    rng = np.random.default_rng(20262940)
    N, D = 160, 64
    # Unbalanced 9-class (0 absent, counts spanning ~2.5x, matching real table/scope cells!)
    probs_9 = np.array([0.0, 0.17, 0.15, 0.13, 0.11, 0.10, 0.09, 0.09, 0.08, 0.08])
    y = rng.choice(10, size=N, p=probs_9)
    protos = rng.standard_normal((10, D)) * 2.5
    X_sig = protos[y] + rng.standard_normal((N, D)) * 0.3
    r_sig = oof_multiclass_ridge_probe(X_sig, y, n_classes=10)
    assert r_sig["oof_acc"] >= 0.95, r_sig
    X_noi = rng.standard_normal((N, D))
    r_noi = oof_multiclass_ridge_probe(X_noi, y, n_classes=10)
    assert r_noi["oof_acc"] <= 0.25, r_noi

    # Periodic period-4 generator strata test (must NOT alias with outer/inner splits!)
    per4_strata = [["not_recent_r6", "recent_r6", "not_recent_r7", "recent_r7"][i % 4] for i in range(N)]
    m_out = _make_seeded_stratified_half_mask(per4_strata, seed=20262943)
    for st_val in ("not_recent_r6", "recent_r6", "not_recent_r7", "recent_r7"):
        c_tr = sum(1 for i in range(N) if per4_strata[i] == st_val and m_out[i])
        c_te = sum(1 for i in range(N) if per4_strata[i] == st_val and not m_out[i])
        assert c_tr == 20 and c_te == 20, (st_val, c_tr, c_te)

    # Binary gold-vs-comp probe with periodic strata
    u = rng.standard_normal(D)
    u /= np.linalg.norm(u)
    Xg = rng.standard_normal((N, D)) * 0.5 + 1.5 * u[None, :]
    Xc = rng.standard_normal((N, D)) * 0.5 - 1.5 * u[None, :]
    rb = oof_binary_gold_vs_comp_probe(Xg, Xc, strata=per4_strata)
    assert rb["oof_paired_gold_gt_comp_acc"] >= 0.95 and rb["oof_auroc"] >= 0.95, rb

    # Bilinear query-to-source match:
    # Case A: rotated query + noise (zero mean offset)
    Q_mat, _ = np.linalg.qr(rng.standard_normal((D, D)))
    Ha = rng.standard_normal((N, D))
    H_gold = Ha @ Q_mat + rng.standard_normal((N, D)) * 0.2
    H_c1 = rng.standard_normal((N, D))
    H_c2 = rng.standard_normal((N, D))
    rm = oof_bilinear_query_to_source_match(Ha, [H_gold, H_c1, H_c2], ["gold", "comp", "other"], strata=per4_strata, pca_k=32)
    assert rm["oof_pick_gold_acc"] >= 0.90, rm

    # Case B (regression test for unpenalized + mu_y intercept!):
    # gold & comp share the exact same query name projection Ha @ Q_mat, separated ONLY by a constant role vector!
    u_role = rng.standard_normal(D)
    u_role /= np.linalg.norm(u_role)
    Z_oth = rng.standard_normal((N, D))
    Hg_role = Ha @ Q_mat + 3.0 * u_role[None, :] + rng.standard_normal((N, D)) * 0.3
    Hc_role = Ha @ Q_mat - 3.0 * u_role[None, :] + rng.standard_normal((N, D)) * 0.3
    Ho_role = Z_oth @ Q_mat + 3.0 * u_role[None, :] + rng.standard_normal((N, D)) * 0.3
    rm_role = oof_bilinear_query_to_source_match(
        Ha, [Hg_role, Hc_role, Ho_role], ["gold", "comp", "other_last"], strata=per4_strata, pca_k=32
    )
    assert rm_role["oof_pick_gold_acc"] >= 0.85, rm_role


def run_self_test() -> None:
    from transformers import AutoTokenizer

    _unit_test_oof_probes()
    w3s_mod.assert_gpu_power_cap_le_300w(300.01)

    snap = mistral_snapshot_dir()
    mtok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    tok_info = verify_mistral_tokenizer_hygiene(mtok)

    records, slice_indices, diag_indices, ds_meta = build_all_mistral_census_records(mtok, tok_info)
    assert len(records) == 12_000
    assert all(c in slice_indices for c in WEAK8_CELLS)
    assert all(c in slice_indices for c in ITEM_V_CELLS_7)
    assert all(c in slice_indices for c in CORE_4FORM_CELLS)
    assert len([r for r in records if r["ids_pri_colon"] is not None]) == len(CORE_4FORM_CELLS) * 160
    assert all(len(diag_indices[c]) == 160 for c in DIAG_CELLS_8)

    # Check WT2 offline file & chat50 SHA
    wt2_p = gp_mod.default_data_dir() / "wikitext2_raw_test.json"
    assert wt2_p.is_file()
    assert old_s2.sha256_file(v0935.default_chat50_path()) == v0935.EXPECTED_CHAT50_SHA

    # Verify zero prompt text retained in any record
    for r in records:
        assert "raw_prompt" not in r and "prompt" not in r

    rep_path = default_report_path()
    assert "paper" not in rep_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    kv14_mod._assert_no_privacy_leak(Path(__file__).read_text(encoding="utf-8"), "self_script")
    print(
        f"SELF_TEST_OK: Mistral-7B-Instruct-v0.3 ({EXPECTED_REV_MISTRAL[:12]}) | "
        f"10/10 digit & WORD_FAMS concat parity across all 4 forms | "
        f"{ds_meta['n_total_records']} records ({ds_meta['n_slices']} slices) + "
        f"{ds_meta['n_diag_items']} diag spans 100% mapped | "
        f"OOF multiclass/binary/bilinear probe tests passed | power cap <= 300 W | privacy clean.",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Main GPU Run (~3-5 min on RTX 4090)
# ---------------------------------------------------------------------------
def run_all() -> None:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    assert platform.system() == "Linux", "HARD_BLOCK: runs on Linux CUDA host!"
    assert torch.cuda.is_available()
    pwr_cap = w3s_mod.assert_gpu_power_cap_le_300w(300.01)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    assert not torch.backends.cuda.matmul.allow_tf32
    assert not torch.backends.cudnn.allow_tf32

    rep_path = default_report_path()
    assert "paper" not in rep_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    rep_path.parent.mkdir(parents=True, exist_ok=True)

    snap = mistral_snapshot_dir()
    mtok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    tok_info = verify_mistral_tokenizer_hygiene(mtok)
    d10_tids = list(tok_info["d10_tids"])
    space_tid = int(tok_info["space_29473_tid"])
    nl_tid = int(tok_info["newline_tid"])

    print("[M7-G1] Building 12,000 census records (68 synthetic + 7 Item V) & 1,280 diag spans...", flush=True)
    records, slice_indices, diag_indices, ds_meta = build_all_mistral_census_records(mtok, tok_info)

    print(f"[M7-G1] Loading {MODEL_ID_MISTRAL}@{EXPECTED_REV_MISTRAL[:12]} (bf16, sdpa, pwr_cap={pwr_cap:.1f}W)...", flush=True)
    dev = torch.device("cuda")
    model = AutoModelForCausalLM.from_pretrained(
        str(snap),
        dtype=torch.bfloat16,
        local_files_only=True,
        attn_implementation="sdpa",
    ).to(dev)
    for p in model.parameters():
        p.requires_grad_(False)
    del p
    model.eval()
    lm = model.model
    W_lm = model.lm_head.weight.detach()
    assert int(lm.config.num_hidden_layers) == MISTRAL_N_LAYERS
    assert int(lm.config.num_attention_heads) == MISTRAL_N_Q_HEADS
    assert int(lm.config.num_key_value_heads) == MISTRAL_N_KV_HEADS
    assert lm.config.sliding_window is None
    load_vram_gb = round(float(torch.cuda.memory_allocated() / (1024.0**3)), 2)
    print(f"[M7-G1] Model loaded ({load_vram_gb:.2f} GB VRAM).", flush=True)

    # ---- PART 1: Bulk 4-Form Untouched Census (Guard #1 + Guard #4) ----
    all_12k = list(range(len(records)))
    core_idxs = [i for i, r in enumerate(records) if r["ids_pri_colon"] is not None]
    print(f"[M7-G1] Part 1: Bulk census — pri_space ({len(all_12k)}), raw ({len(all_12k)}), pri_colon ({len(core_idxs)}), free ({len(core_idxs)})...", flush=True)

    census_by_form: dict[str, Any] = {}
    for fm_name, idxs_use, ids_k in (
        ("pri_space", all_12k, "ids_pri_space"),
        ("raw", all_12k, "ids_raw"),
        ("pri_colon", core_idxs, "ids_pri_colon"),
        ("free", core_idxs, "ids_free"),
    ):
        tf0 = time.time()
        res_f = eval_bulk_census_form(
            lm, W_lm, records, idxs_use, ids_k, d10_tids, space_tid, nl_tid, dev, batch_size=32
        )
        census_by_form[fm_name] = res_f
        ag = res_f["aggregates"]
        sl = res_f["slices"]
        print(
            f"  [Census {fm_name:9s} {time.time()-tf0:5.1f}s] "
            f"WEAK8 top1={ag.get('WEAK8_top1', -1):.4f} restr={ag.get('WEAK8_restricted', -1):.4f} | "
            f"tbl2={ag.get('table_rows_2_top1', -1):.4f} sv1={sl['scope_V1:py_nocmt']['acc_top1']:.4f} | "
            f"V:T1={sl['V:T1_table_near']['acc_top1']:.4f} V:T2={sl['V:T2_table_markdown']['acc_top1']:.4f} "
            f"V:S1={sl['V:S1_scope_shapes']['acc_top1']:.4f} | "
            f"acB={sl['c2:alias_chain:B']['acc_top1']:.4f} incA={sl['c2:compute_inc:A']['acc_top1']:.4f} | "
            f"P(29473)@T2={sl['V:T2_table_markdown']['p_space_29473']:.4f}",
            flush=True,
        )

    # ---- PART 1b: WT2 Baseline NLL (raw + with_BOS) & Untouched chat50 Reference ----
    print("[M7-G1] Part 1b: Evaluating WT2 fp32 NLL (raw & with_BOS) + untouched chat50 48-tok ref...", flush=True)
    wt2_lines = json.loads((gp_mod.default_data_dir() / "wikitext2_raw_test.json").read_text(encoding="utf-8"))
    wt2_all_ids = [int(x) for x in mtok.encode("\n\n".join(x for x in wt2_lines if str(x).strip()), add_special_tokens=False)]
    wt2_chunks_raw = [
        wt2_all_ids[i : i + gp_mod.WT2_SEQ_LEN]
        for i in range(
            0,
            min(len(wt2_all_ids) - gp_mod.WT2_SEQ_LEN, gp_mod.WT2_MAX_CHUNKS * gp_mod.WT2_SEQ_LEN),
            gp_mod.WT2_SEQ_LEN,
        )
    ]
    wt2_chunks_bos = [[MISTRAL_BOS_ID] + ch[:-1] for ch in wt2_chunks_raw]
    wt2_nll_raw = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, None, wt2_chunks_raw, 64))
    wt2_nll_bos = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, None, wt2_chunks_bos, 64))
    chat50_ref = eval_mistral_chat50_untouched(model, mtok, dev, max_new_tokens=48)
    print(
        f"  [WT2 & chat50] wt2_raw={wt2_nll_raw:.6f} wt2_bos={wt2_nll_bos:.6f} | "
        f"chat50 mean_len={chat50_ref['mean_reply_len']} eos={chat50_ref['eos_rate']} "
        f"sha={chat50_ref['replies_tok_ids_sha256'][:12]}",
        flush=True,
    )

    # ---- LIVE PARITY GATE: Streaming Autopsy Loop vs HF model() on 32 Mixed Items ----
    diag_flat: list[int] = []
    for c in DIAG_CELLS_8:
        diag_flat.extend(diag_indices[c])
    assert len(diag_flat) == 1280
    # Sort chk_32 identically to run_mistral_streaming_autopsy so both use identical length-sorted batches!
    chk_32 = sorted(
        [diag_indices[c][k] for c in DIAG_CELLS_8 for k in range(4)],
        key=lambda ri: len(records[ri]["ids_pri_space"]),
    )
    aut_chk = run_mistral_streaming_autopsy(
        lm, W_lm, records, chk_32, "ids_pri_space", "span_pri", d10_tids, dev, batch_size=16
    )
    hf_d10 = np.zeros((32, 10), dtype=np.float32)
    hf_t1 = np.zeros(32, dtype=np.int64)
    d10_t = torch.tensor(d10_tids, dtype=torch.long, device=dev)
    with torch.inference_mode():
        for st in range(0, 32, 16):
            seqs = [records[ri]["ids_pri_space"] for ri in chk_32[st : st + 16]]
            B = len(seqs)
            Lm = max(len(s) for s in seqs)
            inp = torch.full((B, Lm), MISTRAL_PAD_ID, dtype=torch.long, device=dev)
            att = torch.zeros((B, Lm), dtype=torch.long, device=dev)
            lp = torch.tensor([len(s) - 1 for s in seqs], dtype=torch.long, device=dev)
            for j, s in enumerate(seqs):
                inp[j, : len(s)] = torch.tensor(s, dtype=torch.long)
                att[j, : len(s)] = 1
            out_hf = lm(input_ids=inp, attention_mask=att, use_cache=False).last_hidden_state
            lg_hf = F.linear(out_hf[torch.arange(B, device=dev), lp, :], W_lm).float()
            hf_d10[st : st + B] = lg_hf[:, d10_t].cpu().numpy()
            hf_t1[st : st + B] = lg_hf.argmax(dim=-1).cpu().numpy()
            del inp, att, lp, out_hf, lg_hf
    del d10_t
    stream_vs_hf_max_diff = float(np.max(np.abs(aut_chk["final_d10_logits"] - hf_d10)))
    stream_vs_hf_top1_agree = int(np.sum(aut_chk["final_top1"] == hf_t1))
    assert stream_vs_hf_max_diff <= 1e-5 and stream_vs_hf_top1_agree == 32, (
        stream_vs_hf_max_diff,
        stream_vs_hf_top1_agree,
    )
    print(
        f"[M7-G1] Streaming-vs-HF 32-item parity OK: max_d10_logit_diff={stream_vs_hf_max_diff:.5f}, "
        f"top1_agree={stream_vs_hf_top1_agree}/32, DLA_max_err={aut_chk['dla_max_abs_err']:.5f}",
        flush=True,
    )
    del aut_chk
    gc.collect()

    # ---- PART 2 + PART 3: Combined Streaming Autopsy on 8 Diagnostic Cells (pri_space & raw) ----
    print("[M7-G1] Parts 2-3: Streaming 33L logit lens + 1,024-head attn/DLA + source probes (1,280 x 2 forms)...", flush=True)
    ts0 = time.time()
    aut_pri = run_mistral_streaming_autopsy(
        lm, W_lm, records, diag_flat, "ids_pri_space", "span_pri", d10_tids, dev, batch_size=16
    )
    peak_vram_gb = round(float(torch.cuda.max_memory_allocated() / (1024.0**3)), 2)
    aut_raw = run_mistral_streaming_autopsy(
        lm, W_lm, records, diag_flat, "ids_raw", "span_raw", d10_tids, dev, batch_size=16
    )
    peak_vram_gb = max(peak_vram_gb, round(float(torch.cuda.max_memory_allocated() / (1024.0**3)), 2))
    print(
        f"  [Streaming Autopsy OK in {time.time()-ts0:.1f}s] peak_vram={peak_vram_gb:.2f} GB | "
        f"DLA err pri={aut_pri['dla_max_abs_err']:.4f}/{aut_pri['dla_mean_abs_err']:.4f} "
        f"raw={aut_raw['dla_max_abs_err']:.4f}/{aut_raw['dla_mean_abs_err']:.4f}",
        flush=True,
    )

    # Free GPU model immediately before CPU OOF probes so VRAM is clean!
    del model, lm, W_lm
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    post_vram_mb = round(float(torch.cuda.memory_allocated() / (1024.0 * 1024.0)), 2)
    assert post_vram_mb < 128.0, f"Post-unload VRAM leak: {post_vram_mb} MB"

    # ---- CPU Analysis: 33L Logit Lens, Guard #2 OOF Probes, & 1,024-Head Localization ----
    print("[M7-G1] Running strict-OOF h_ans + source-token Form probes & 1,024-head rankings on CPU...", flush=True)
    ans_d_flat = np.asarray([records[ri]["ans_digit"] for ri in diag_flat], dtype=np.int64)
    cmp_d_flat = np.asarray([records[ri]["comp_digit"] for ri in diag_flat], dtype=np.int64)

    part2_form_avail: dict[str, Any] = {}
    part3_head_loc: dict[str, Any] = {}

    for c_i, cell in enumerate(DIAG_CELLS_8):
        loc_ix = np.arange(c_i * 160, (c_i + 1) * 160, dtype=np.int64)
        has_mid_all = all(records[diag_flat[k]]["mid_digit"] >= 0 for k in loc_ix)
        ol_mask_pri = np.asarray(
            [len(records[diag_flat[k]]["span_pri"]["pos_other_last"]) > 0 for k in loc_ix], dtype=bool
        )
        ol_mask_raw = np.asarray(
            [len(records[diag_flat[k]]["span_raw"]["pos_other_last"]) > 0 for k in loc_ix], dtype=bool
        )
        assert np.array_equal(ol_mask_pri, ol_mask_raw), f"other_last mask mismatch pri vs raw on {cell}"
        has_ol_all = bool(np.all(ol_mask_pri))
        n_with_ol = int(np.sum(ol_mask_pri))
        strata_cell = [f"{records[diag_flat[k]]['subtag']}|L{records[diag_flat[k]]['n_lines']}" for k in loc_ix]
        # Check whether pos_gold_end != pos_gold on this cell (e.g. V:T1, V:T2)
        frac_end_diff = float(
            np.mean(
                [
                    records[diag_flat[k]]["span_pri"]["pos_gold_end"] != records[diag_flat[k]]["span_pri"]["pos_gold"]
                    for k in loc_ix
                ]
            )
        )

        # Logit lens (pri_space & raw)
        ll_p = summarize_33depth_logit_lens(aut_pri, loc_ix, ans_d_flat, cmp_d_flat, d10_tids)
        ll_r = summarize_33depth_logit_lens(aut_raw, loc_ix, ans_d_flat, cmp_d_flat, d10_tids)

        # Guard #2 OOF probes (pri_space & raw)
        probes_by_fm: dict[str, Any] = {}
        for fm_name, aut_use in (("pri_space", aut_pri), ("raw", aut_raw)):
            ans_probe_res = {
                f"L{l}": oof_multiclass_ridge_probe(aut_use["h_ans_probes"][l][loc_ix], ans_d_flat[loc_ix], n_classes=10)
                for l in PROBE_LAYERS_ANS
            }
            src_probe_res: dict[str, Any] = {}
            for l in PROBE_LAYERS_SRC:
                sp_l = aut_use["src_probes"][l]
                g_st = sp_l["gold"][loc_ix]
                c_st = sp_l["comp"][loc_ix]
                ge_st = sp_l["gold_end"][loc_ix]
                cands = [g_st, c_st]
                cnames = ["gold", "comp"]
                if has_mid_all:
                    cands.append(sp_l["mid"][loc_ix])
                    cnames.append("mid")
                if has_ol_all:
                    cands.append(sp_l["other_last"][loc_ix])
                    cnames.append("other_last")
                entry_l: dict[str, Any] = {
                    "val_at_pos_gold": oof_multiclass_ridge_probe(g_st, ans_d_flat[loc_ix], n_classes=10)["oof_acc"],
                    "val_at_pos_gold_end": oof_multiclass_ridge_probe(ge_st, ans_d_flat[loc_ix], n_classes=10)["oof_acc"],
                    "gold_vs_comp_role": oof_binary_gold_vs_comp_probe(g_st, c_st, strata=strata_cell),
                    "bilinear_q_to_src": oof_bilinear_query_to_source_match(
                        aut_use["h_ans_probes"][l][loc_ix], cands, cnames, strata=strata_cell, pca_k=32
                    ),
                }
                # On mixed cells (V:T2, V:T1: 80 not_recent with other_last, 80 recent without), also run clean 4-way on the 80 not_recent items!
                if 0 < n_with_ol < len(loc_ix):
                    ol_loc = loc_ix[ol_mask_pri]
                    strata_ol = [strata_cell[j] for j in range(len(loc_ix)) if ol_mask_pri[j]]
                    cands_4 = [sp_l["gold"][ol_loc], sp_l["comp"][ol_loc]]
                    cnames_4 = ["gold", "comp"]
                    if has_mid_all:
                        cands_4.append(sp_l["mid"][ol_loc])
                        cnames_4.append("mid")
                    cands_4.append(sp_l["other_last"][ol_loc])
                    cnames_4.append("other_last")
                    entry_l["bilinear_q_to_src_not_recent_4way"] = oof_bilinear_query_to_source_match(
                        aut_use["h_ans_probes"][l][ol_loc], cands_4, cnames_4, strata=strata_ol, pca_k=32
                    )
                src_probe_res[f"L{l}"] = entry_l
            probes_by_fm[fm_name] = {"h_ans_oof_digit": ans_probe_res, "src_token_oof": src_probe_res}

        part2_form_avail[cell] = {
            "frac_pos_gold_end_ne_pos_gold": round(frac_end_diff, 4),
            "n_items_with_other_last": n_with_ol,
            "logit_lens_pri_space": ll_p,
            "logit_lens_raw": ll_r,
            "oof_probes": probes_by_fm,
        }

        part3_head_loc[cell] = {
            "pri_space": rank_1024_heads_and_32_mlps(aut_pri, loc_ix, ans_d_flat, cmp_d_flat, has_mid_all, aut_raw=aut_raw),
            "raw": rank_1024_heads_and_32_mlps(aut_raw, loc_ix, ans_d_flat, cmp_d_flat, has_mid_all, aut_raw=None),
        }

        # Console summary line per diagnostic cell
        l20_src = probes_by_fm["pri_space"]["src_token_oof"]["L20"]
        top3_h = [x["head"] for x in part3_head_loc[cell]["pri_space"]["top15_attn_either"][:3]]
        print(
            f"  [Diag {cell:26s}] pri={ll_p['final_top1_acc']:.3f} (best_d10={ll_p['best_d10_acc']:.3f}@{ll_p['best_d10_layer']}) "
            f"raw={ll_r['final_top1_acc']:.3f} | L20_src: V_end={l20_src['val_at_pos_gold_end']:.3f} "
            f"g>c={l20_src['gold_vs_comp_role']['oof_paired_gold_gt_comp_acc']:.3f} "
            f"bilin={l20_src['bilinear_q_to_src']['oof_pick_gold_acc']:.3f} | top3_attn={top3_h}",
            flush=True,
        )

    # Pooled head ranking across the 4 table/lookup cells AND across the 2 scope cells (pri_space)
    tbl_ix = np.arange(0, 4 * 160, dtype=np.int64)  # V:T2, V:T1, table_rows_nr, table_rows_r
    all_lk_ix = np.arange(0, 6 * 160, dtype=np.int64)  # + py_nr, kv_nr
    scope_ix = np.arange(6 * 160, 8 * 160, dtype=np.int64)  # scope_V1, V:S1
    part3_pooled = {
        "tables_4cells_pri": rank_1024_heads_and_32_mlps(aut_pri, tbl_ix, ans_d_flat, cmp_d_flat, True, aut_raw=aut_raw),
        "lookup_6cells_pri": rank_1024_heads_and_32_mlps(aut_pri, all_lk_ix, ans_d_flat, cmp_d_flat, True, aut_raw=aut_raw),
        "scope_2cells_pri": rank_1024_heads_and_32_mlps(aut_pri, scope_ix, ans_d_flat, cmp_d_flat, False, aut_raw=aut_raw),
    }

    # Summarize all 12 stay-out cost families informativeness on pri_space
    cost_family_audit: dict[str, Any] = {}
    sl_pri = census_by_form["pri_space"]["slices"]
    sl_raw = census_by_form["raw"]["slices"]
    for fam in gc_mod.FAMILIES_12:
        cost_family_audit[fam] = {}
        for suf in ("A", "B", "A2", "A3"):
            ck = f"c2:{fam}:{suf}"
            if ck in sl_pri:
                cost_family_audit[fam][suf] = {
                    "pri_top1": sl_pri[ck]["acc_top1"],
                    "pri_restricted": sl_pri[ck]["acc_restricted"],
                    "pri_p_cand": sl_pri[ck]["p_cand_mass"],
                    "raw_top1": sl_raw[ck]["acc_top1"],
                    "informativeness": sl_pri[ck]["informativeness"],
                }

    elapsed = round(time.time() - t0, 2)
    report: dict[str, Any] = {
        "status": "COMPLETE",
        "schema_version": "item_m7_g1_v1",
        "experiment": "item_m7_g1_mistral7b_it_gap_census",
        "model_id": MODEL_ID_MISTRAL,
        "model_revision": EXPECTED_REV_MISTRAL,
        "architecture": {
            "n_layers": MISTRAL_N_LAYERS,
            "n_q_heads": MISTRAL_N_Q_HEADS,
            "n_kv_heads": MISTRAL_N_KV_HEADS,
            "head_dim": MISTRAL_HEAD_DIM,
            "hidden_size": MISTRAL_HIDDEN_SIZE,
            "sliding_window": None,
            "shared_kv_layers": 0,
            "ple": False,
            "logit_softcap": None,
        },
        "zero_text_stored": True,
        "allow_tf32": False,
        "gpu_power_cap_watts_verified": pwr_cap,
        "load_vram_gb": load_vram_gb,
        "peak_vram_gb": peak_vram_gb,
        "post_unload_vram_mb": post_vram_mb,
        "tokenizer_hygiene": tok_info,
        "dataset_meta": ds_meta,
        "parity_checks": {
            "streaming_vs_hf_32_max_d10_logit_diff": round(stream_vs_hf_max_diff, 6),
            "streaming_vs_hf_32_top1_agree_of_32": stream_vs_hf_top1_agree,
            "dla_pri_alg_f32_max_err": aut_pri["dla_alg_f32_max_err"],
            "dla_pri_bf16_oproj_max_err": aut_pri["dla_bf16_oproj_max_err"],
            "dla_pri_max_abs_err": aut_pri["dla_max_abs_err"],
            "dla_pri_mean_abs_err": aut_pri["dla_mean_abs_err"],
            "dla_raw_alg_f32_max_err": aut_raw["dla_alg_f32_max_err"],
            "dla_raw_bf16_oproj_max_err": aut_raw["dla_bf16_oproj_max_err"],
            "dla_raw_max_abs_err": aut_raw["dla_max_abs_err"],
            "dla_raw_mean_abs_err": aut_raw["dla_mean_abs_err"],
        },
        "wt2_and_chat50_baselines": {
            "wt2_fp32_nll_raw": round(wt2_nll_raw, 6),
            "wt2_fp32_nll_with_bos": round(wt2_nll_bos, 6),
            "wt2_n_chunks": len(wt2_chunks_raw),
            "wt2_seq_len": gp_mod.WT2_SEQ_LEN,
            "chat50_untouched_ref": chat50_ref,
        },
        "part1_bulk_census_by_form": census_by_form,
        "part1_cost_families_12_audit": cost_family_audit,
        "part2_form_availability_8cells": part2_form_avail,
        "part3_head_localization_8cells": part3_head_loc,
        "part3_pooled_head_rankings": part3_pooled,
        "elapsed_sec": elapsed,
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }

    txt = json.dumps(report, indent=2, sort_keys=False)
    kv14_mod._assert_no_privacy_leak(txt, "m7_g1_report_json")
    rep_path.write_text(txt + "\n", encoding="utf-8")
    rep_sha = old_s2.sha256_file(rep_path)
    print(
        f"[M7-G1] DONE in {elapsed:.1f}s | peak_vram={peak_vram_gb:.2f} GB | post_vram={post_vram_mb:.2f} MB | "
        f"report={rep_path.name} ({len(txt)} B, sha={rep_sha[:12]})",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Item M7-G1: Mistral-7B-Instruct-v0.3 gap census & head localization.")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "self_test":
        run_self_test()
    else:
        run_all()


if __name__ == "__main__":
    main()
