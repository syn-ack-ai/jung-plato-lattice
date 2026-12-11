#!/usr/bin/env python3
"""Item M7-G2-pilot (Option C): Mistral-7B-Instruct-v0.3 Native K-FAC & 1-Seed (s101) Calibration Pilot on M7_WOV7.

Second-model-family surgical Q-row repair pilot (32L standard GQA, all global, no shared KV, no PLE,
no logit softcap; TF32=False, 300 W cap, zero_text_stored=True, 0 paper/ diffs).

Target head set:
  M7_WOV7 = L18H0, L19H8, L19H9, L20H28, L21H7, L24H6 + L30H26 (7 Q-row heads = 3,670,016 params = 0.051% of 7.25B).
  (6 unique layers: L18, L19, L20, L21, L24, L30; cleanly sliceable to 6-head mid-band subset M7_WOV6_MID.)

Three locked technical guards:
  1. SentencePiece 29473 (▁) K-FAC & training assert:
     - --mode self_test verifies 100% exact single-token concat parity, tid != 29473, single BOS, and
       zero Gemma <thought>/<start_of_turn> tags across ALL 14 X_struct cells (1,120 items), ALL 9,600
       Y2-G Mix A training items (4,800 pri_space + 4,800 raw), and ALL 1,024 curated Dolly prompts.
     - --mode run verifies live GPU mean P(29473) < 0.01 and top1_is_space_29473_rate == 0.0 across
       EVERY ONE of the 14 X_struct cells before building K-FAC.
  2. L30H26 (+8.16 W_OV) audit & zero-rebuild M7_WOV6_MID fallback:
     - Caches kfac_m7_wov7_bigchat_1024.pt with mixed (A_mix, G_mix) AND per-component (A_part, G_part)
       (wt2, chat, xstruct), logs per-head curvature norms & unit-probe penalties (L30H26 vs 6 mid heads),
       logs per-head ||dQ|| & penalty across training, and evaluates frozen ZERO_dQ_L30H26 ablations on
       both step-500 and step-1,000 deltas (WEAK-8, Item V pri & raw, 12 stay-out families, WT2, and
       layer-streamed exact IEEE fp32 chat50 KL + KD fresh KL + bf16 greedy id48).
  3. Explicit (LR, mu_kfac) calibration logging:
     - Logs task CE vs component-wise K-FAC penalty (X_struct / WT2 / Dolly-1,024 / mixed) at steps
       1, 50, 100, 250, 400, 500, 700, 900, 1,000 + peak VRAM under L0..L17 no_grad + L18..L31 gradient
       checkpointing (with live exact gradient-checkpointing parity check before step 1).
     - Also audits and recommends a clean M7_CTRL7 same-layer control head set from committed M7-G1/G1b
       reports (requiring |wov| < 0.1 and p_either < 0.004, avoiding L30 dampers L30H24/27/28).

Modes:
  --mode self_test : CPU unit tests (100% Mix A + 14-cell X_struct + Dolly-1,024 SentencePiece &
                     disjointness checks, K-FAC penalty & layer-streaming fp32 KL math unit tests,
                     M7_CTRL7 audit from M7-G1/G1b reports, power cap <= 300 W, privacy clean).
  --mode run       : Build & cache Mistral K-FAC, run s101 1,000-step pilot, evaluate @500, @1000,
                     and frozen ZERO_dQ_L30H26 ablations, and write report JSON.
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
import time
from contextlib import contextmanager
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
import run_exploratory_gemma4_e2b_it_chat50_fp32_cuda as c50_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_kv14_frozen_key_alignment_cuda as kv14_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w3_bigchat_kfac_cuda as w3_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w3s_small_dolly64_kfac_cuda as w3s_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_y2g_spec4_l29h5_cuda as y2g_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g1_gap_census_cuda as m7g1  # noqa: E402


# ---------------------------------------------------------------------------
# Pinned Constants (Mistral-7B-Instruct-v0.3 Option C Pilot)
# ---------------------------------------------------------------------------
M7_WOV7_HEADS: tuple[tuple[int, int], ...] = (
    (18, 0),
    (19, 8),
    (19, 9),
    (20, 28),
    (21, 7),
    (24, 6),
    (30, 26),
)
M7_WOV6_MID_HEADS: tuple[tuple[int, int], ...] = (
    (18, 0),
    (19, 8),
    (19, 9),
    (20, 28),
    (21, 7),
    (24, 6),
)
M7_WOV7_LAYERS: tuple[int, ...] = (18, 19, 20, 21, 24, 30)
START_LAYER_M7 = 18  # L0..L17 have zero trainable params -> run under no_grad()!
EXPECTED_M7_WOV7_PARAMS = len(M7_WOV7_HEADS) * m7g1.MISTRAL_HEAD_DIM * m7g1.MISTRAL_HIDDEN_SIZE  # 3,670,016

# Exact Gemma component weights (1024/3168, 1024/3168, 1120/3168)
KFAC_PARTS: tuple[str, ...] = ("wt2", "chat", "xstruct")
KFAC_PART_WEIGHTS: dict[str, float] = {
    "wt2": 1024.0 / 3168.0,
    "chat": 1024.0 / 3168.0,
    "xstruct": 1120.0 / 3168.0,
}
KFAC_MC_SAMPLES = 2
SEED_M7_KFAC_MC = 20262960
SEED_M7_TRAIN_S101 = 20262961
SEED_M7_PROBE = 20262962

# Calibration anchor hyperparameters (identical to Y2-G / W3)
PILOT_SEED = 101
PILOT_STEPS = 1000
PILOT_EARLY_STEP = 500
PILOT_LR = 3e-4
PILOT_WARMUP = 30
PILOT_COSINE_MIN_MULT = 0.1
PILOT_MU = 2000.0
PILOT_WEIGHT_DECAY = 0.01
PILOT_GRAD_ACCUM = 2
PILOT_LOOKUP_MB = 8
PILOT_GRAD_CLIP = 1.0
PILOT_LOG_STEPS: tuple[int, ...] = (1, 50, 100, 250, 400, 500, 700, 900, 1000)

EXPECTED_M7_CHAT50_SHA = "a92fcd4e1b85caf57b23d28abeb7cd299ab67aff0be82044bf86cc13a7da9579"

# Comprehensive eval slices (WEAK-8 + s3a + scope_V1/V2 + all 7 Item V + all 12 stay-out cost families)
EVAL_PRI_CELLS: tuple[str, ...] = (
    # All 8 s3a + 6 scope
    "s3a:table_rows_not_recent",
    "s3a:table_rows_recent",
    "s3a:kv_log_not_recent",
    "s3a:kv_log_recent",
    "s3a:python_assign_not_recent",
    "s3a:python_assign_recent",
    "s3a:prose_ledger_not_recent",
    "s3a:prose_ledger_recent",
    "scope_V1:py_nocmt",
    "scope_V1:py_cmt",
    "scope_V1:prose",
    "scope_V2:py_nocmt",
    "scope_V2:py_cmt",
    "scope_V2:prose",
    # All 7 Item V
    "V:T1_table_near",
    "V:T2_table_markdown",
    "V:T3_table_csv",
    "V:K1_kv_set_log",
    "V:S1_scope_shapes",
    "V:S2_scope_contrast",
    "V:S3_scope_return",
    # All 12 stay-out cost families (30 cells)
    "c2:lookup_2assign:A",
    "c2:lookup_2assign:B",
    "c2:lookup_2assign:A2",
    "c2:lookup_2assign:A3",
    "c2:lookup_3assign:A",
    "c2:lookup_3assign:B",
    "c2:lookup_3assign:A2",
    "c2:lookup_3assign:A3",
    "c2:alias_chain:A",
    "c2:alias_chain:B",
    "c2:dict_lookup:A",
    "c2:dict_lookup:B",
    "c2:list_indexing:A",
    "c2:list_indexing:B",
    "c2:func_arg_binding:A",
    "c2:func_arg_binding:B",
    "c2:var_shadowing:A",
    "c2:var_shadowing:B",
    "c2:entity_in_box:A",
    "c2:entity_in_box:B",
    "c2:latest_status:A",
    "c2:latest_status:B",
    "c2:instruction_override:A",
    "c2:instruction_override:B",
    "c2:pronoun_reference:A",
    "c2:pronoun_reference:B",
    "c2:compute_inc:A",
    "c2:compute_inc:B",
    "c2:compute_inc:A2",
    "c2:compute_inc:A3",
)
EVAL_RAW_CELLS: tuple[str, ...] = (
    "s3a:table_rows_not_recent",
    "s3a:table_rows_recent",
    "s3a:kv_log_not_recent",
    "s3a:kv_log_recent",
    "scope_V1:py_nocmt",
    "scope_V2:py_nocmt",
    "scope_V2:py_cmt",
    "scope_V2:prose",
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
        / "exploratory_mistral7b_it_item_m7_g2_pilot_s101_wov7_report.json"
    )


def default_ckpt_dir() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts" / "mistral7b_it_item_m7_g2_pilot"


def cosine_lr(step: int, total_steps: int = PILOT_STEPS) -> float:
    if step <= PILOT_WARMUP:
        return PILOT_LR * (step / float(PILOT_WARMUP))
    prog = (step - PILOT_WARMUP) / float(max(1, total_steps - PILOT_WARMUP))
    return PILOT_LR * (PILOT_COSINE_MIN_MULT + (1.0 - PILOT_COSINE_MIN_MULT) * 0.5 * (1.0 + math.cos(math.pi * prog)))


# ---------------------------------------------------------------------------
# CPU Builders: Mix A (9,600), 14-Cell X_struct (1,120), Dolly-1,024, WT2, KD fresh, chat50
# ---------------------------------------------------------------------------
def build_xstruct_14_raw_prompts(exclude_prompts: set[str], n_per: int = 80) -> tuple[list[str], list[str], list[str]]:
    """Exact bit-for-bit raw prompts + gold answer strings of the 14 X_struct cells (zero alias_chain/fab!)."""
    tb = y2g_mod.tb_mod
    excl = set(exclude_prompts)
    prompts_out: list[str] = []
    tags_out: list[str] = []
    ans_out: list[str] = []

    def _take(tag: str, pairs: list[tuple[str, str]]) -> None:
        assert "alias_chain" not in tag and "func_arg_binding" not in tag
        kept = 0
        for p, a in pairs:
            if p in excl:
                continue
            excl.add(p)
            prompts_out.append(p)
            tags_out.append(tag)
            ans_out.append(a)
            kept += 1
            if kept == n_per:
                break
        assert kept == n_per, f"{tag}: only {kept}/{n_per}"

    s3 = gc_mod.pa_mod.generate_three_assign_dataset(tb.SEED_TB_S3A, n_per_cell=160)
    for lay in ("prose_ledger", "python_assign"):
        for is_r, suf in ((False, "not_recent"), (True, "recent")):
            _take(
                f"s3a:{lay}_{suf}",
                [(str(x["prompt"]), str(x["ans_val"])) for x in s3 if x["layout"] == lay and bool(x["is_recent"]) == is_r],
            )
    sc = tb.fb_mod.generate_scope_v1_v2(tb.SEED_TB_SCOPE, n_per_cell=160, exclude_prompts=set())
    _take("scope_V1:prose", [(str(x["prompt"]), str(x["ans_str"])) for x in sc["V1"]["B"]])
    _take("scope_V1:py_cmt", [(str(x["prompt"]), str(x["ans_str"])) for x in sc["V1"]["A"]])

    c2 = gc_mod.generate_census_dataset(tb.SEED_TB_C2, n_per_form=160)
    for fam in ("var_shadowing", "pronoun_reference"):
        for fm in ("A", "B"):
            _take(f"c2:{fam}:{fm}", [(str(x["prompt"]), str(x["ans_str"])) for x in c2[fam][fm]])
    _take("c2:compute_inc:A", [(str(x["prompt"]), str(x["ans_str"])) for x in c2["compute_inc"]["A"]])
    _take("c2:compute_inc:B", [(str(x["prompt"]), str(x["ans_str"])) for x in c2["compute_inc"]["B"]])
    _take("c2:compute_inc:A2", [(g1_mod.cor_mod.cw_mod.to_form_a2(str(x["prompt"])), str(x["ans_str"])) for x in c2["compute_inc"]["A"]])
    _take("c2:compute_inc:A3", [(g1_mod.cor_mod.cw_mod.to_form_a3(str(x["prompt"])), str(x["ans_str"])) for x in c2["compute_inc"]["A"]])

    assert len(prompts_out) == 14 * n_per == 1120
    assert len(set(prompts_out) & set(exclude_prompts)) == 0
    return prompts_out, tags_out, ans_out


def build_dolly_1024_mistral_prompts(
    mtok: Any,
    gtok: Any,
    forbid_raw_sets: dict[str, list[str]],
    forbid_gemma_ids: dict[str, list[list[int]]],
    mix_a_raw: list[str],
) -> tuple[list[list[int]], dict[str, Any]]:
    """Select the exact same 1,024 curated Dolly user prompts as W3/Y2-G and render in native Mistral [INST]...[/INST]."""
    import pyarrow.parquet as pq

    dolly_p = w3_mod.default_dolly_path()
    assert dolly_p.is_file(), f"Missing curated Dolly parquet: {dolly_p}"
    # 1. Verify exact W3/Y2-G selection SHA using gtok so the exact 1,024 rows match bit-for-bit!
    dolly_g_ids, dolly_audit = w3_mod.build_dolly_w3_chat_pool_and_audit(
        gtok, dolly_p, forbid_raw_sets, forbid_gemma_ids,
        n_per_cat=w3_mod.N_CHAT_PER_CAT, seed=w3_mod.SEED_W3_DOLLY_PICK,
    )
    assert dolly_audit["prompt_ids_sha256"] == w3s_mod.EXPECTED_W3_DOLLY_PROMPT_IDS_SHA
    assert dolly_audit["selected_row_indices_sha256"] == w3s_mod.EXPECTED_W3_DOLLY_ROW_IDXS_SHA

    # 2. Extract the exact 1,024 user texts directly from parquet using the exact same filter + RNG + final shuffle!
    tbl = pq.read_table(dolly_p)
    cols = tbl.to_pydict()
    forbid_norm = {w3_mod._norm_ws(t) for xs in forbid_raw_sets.values() for t in xs if str(t).strip()}
    forbid_g12: set[tuple[str, ...]] = set()
    for xs in forbid_raw_sets.values():
        for t in xs:
            forbid_g12 |= w3_mod._grams12(str(t))
    forbid_id_set = {tuple(int(t) for t in ids) for id_lists in forbid_gemma_ids.values() for ids in id_lists}

    by_cat: dict[str, list[tuple[int, str, list[int]]]] = {c: [] for c in w3_mod.DOLLY_CATEGORIES_8}
    seen_norm: set[str] = set()
    for idx in range(int(tbl.num_rows)):
        cat = str(cols["category"][idx] or "").strip()
        if cat not in by_cat:
            continue
        inst = w3_mod._extract_argilla_curated_text(cols["new-instruction"][idx], cols["original-instruction"][idx])
        ctx = w3_mod._extract_argilla_curated_text(cols["new-context"][idx], cols["original-context"][idx])
        user_txt = inst if not ctx else f"{inst}\n\n{ctx}"
        if not (15 <= len(user_txt) <= 600):
            continue
        nw = w3_mod._norm_ws(user_txt)
        if not nw or nw in seen_norm or nw in forbid_norm:
            continue
        if bool(w3_mod._grams12(user_txt) & forbid_g12):
            continue
        u_g = str(
            gtok.apply_chat_template(
                [{"role": "user", "content": user_txt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
        g_ids = [int(t) for t in gtok.encode(u_g, add_special_tokens=False)]
        if not (12 <= len(g_ids) <= 160 and g_ids[0] == y2g_mod.BOS_ID and g_ids[1] != y2g_mod.BOS_ID):
            continue
        if tuple(g_ids) in forbid_id_set:
            continue
        seen_norm.add(nw)
        by_cat[cat].append((idx, user_txt, g_ids))

    rng = np.random.default_rng(int(w3_mod.SEED_W3_DOLLY_PICK))
    picked_meta: list[tuple[int, str, list[int]]] = []
    for cat in w3_mod.DOLLY_CATEGORIES_8:
        pool = by_cat[cat]
        perm = rng.permutation(len(pool))[: w3_mod.N_CHAT_PER_CAT].tolist()
        for pi in perm:
            picked_meta.append(pool[int(pi)])
    final_order = rng.permutation(len(picked_meta)).tolist()
    picked_meta = [picked_meta[i] for i in final_order]
    selected_users = [x[1] for x in picked_meta]
    selected_g_check = [x[2] for x in picked_meta]
    assert selected_g_check == dolly_g_ids, "Dolly user extraction drift vs w3_mod!"

    # 3. Verify zero overlap vs Mix A 9,600 prompts and render in native Mistral [INST]...[/INST] (zero <thought>!)
    mix_norm = {w3_mod._norm_ws(t) for t in mix_a_raw}
    mix_g12: set[tuple[str, ...]] = set()
    for t in mix_a_raw:
        mix_g12 |= w3_mod._grams12(t)
    m_prompt_ids: list[list[int]] = []
    for utxt in selected_users:
        assert w3_mod._norm_ws(utxt) not in mix_norm
        assert len(w3_mod._grams12(utxt) & mix_g12) == 0
        txt = str(mtok.apply_chat_template([{"role": "user", "content": utxt}], tokenize=False, add_generation_prompt=True))
        assert "<thought>" not in txt and "<start_of_turn>" not in txt
        ids = [int(x) for x in mtok.encode(txt, add_special_tokens=False)]
        assert ids[0] == m7g1.MISTRAL_BOS_ID and (len(ids) < 2 or ids[1] != m7g1.MISTRAL_BOS_ID)
        m_prompt_ids.append(ids)

    assert len(m_prompt_ids) == 1024
    m_lens = [len(x) for x in m_prompt_ids]
    out_audit = {
        "source_file_sha256": dolly_audit["source_file_sha256"],
        "selected_row_indices_sha256": dolly_audit["selected_row_indices_sha256"],
        "n_prompts": 1024,
        "mistral_prompt_ids_sha256": v0935.sha256_id_lists(m_prompt_ids),
        "mistral_prompt_len_min": int(min(m_lens)),
        "mistral_prompt_len_median": int(sorted(m_lens)[len(m_lens) // 2]),
        "mistral_prompt_len_max": int(max(m_lens)),
        "zero_gemma_tags_verified": True,
        "zero_overlap_vs_mix_a_verified": True,
    }
    return m_prompt_ids, out_audit


def build_all_option_c_cpu_inputs(mtok: Any, tok_info: dict[str, Any]) -> dict[str, Any]:
    """Build and verify ALL CPU datasets for Mistral Option C with strict Guard #1 SentencePiece asserts."""
    from transformers import AutoTokenizer

    gtok_snap = (
        Path.home()
        / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots"
        / y2g_mod.EXPECTED_REV_E2B_IT
    )
    gtok = AutoTokenizer.from_pretrained(str(gtok_snap), local_files_only=True)
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)

    # 1. Exact M7-G1 eval records (12,000 items: 68 synthetic + 7 Item V)
    records, slice_indices, _, eval_meta = m7g1.build_all_mistral_census_records(mtok, tok_info)

    # 2. Exact Y2-G Mix A raw prompts (9,600 items: 4,800 pri + 4,800 raw) & exact answer strings!
    v_items = abv_mod.generate_item_v_dataset(abv_mod.SEED_V_GEN, abv_mod.N_PER_CELL)
    g_recs, _, _, _ = g2s1_mod.build_g1_eval_records(gtok)
    eval_raw = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in g_recs]
    mix = v0935.build_training_mixes(qtok, gtok, eval_raw)
    assert v0935.sha256_id_lists(mix["broad_ids"]) == y2g_mod.iw_mod.EXPECTED_BROAD_MIX_SHA
    g_d10 = [int(x) for x in mix["d10_tids"]]
    broad_raw = [gtok.decode(x[1:], skip_special_tokens=False) for x in mix["broad_ids"]]

    # Exact 14-cell X_struct raw prompts & gold answers (verified against Gemma EXPECTED_XSTRUCT_FULL_SHA!)
    xs_raw_prompts, xs_tags, xs_ans_strs = build_xstruct_14_raw_prompts(set(eval_raw), n_per=80)
    xs_g_ids = [g1_mod.encode_primary(gtok, p) for p in xs_raw_prompts]
    assert v0935.sha256_id_lists(xs_g_ids) == y2g_mod.iw_mod.EXPECTED_XSTRUCT_FULL_SHA
    xs_g_dec = [gtok.decode(x[1:], skip_special_tokens=False) for x in xs_g_ids]

    # Rebuild Item W -> Mix A bit-for-bit identically to Y2-G!
    w_ids, w_ans, w_repl, w_audit = y2g_mod.iw_mod.build_item_w_training_mix(
        mix["broad_items"], mix["broad_ids"], [int(x) for x in mix["broad_ans"]],
        g_d10, gtok, eval_raw, xs_g_dec, v_items, y2g_mod.w2_mod.SEED_W_GEN_REUSED,
    )
    assert w_audit["w_ids_sha256"] == y2g_mod.w2_mod.EXPECTED_W_MIX_IDS_SHA
    varied_w_raw = [gtok.decode(x[1:], skip_special_tokens=False) for x in w_ids]

    mix_g_ids, mix_g_ans, mix_raw, mix_a_audit = y2g_mod.build_item_y2g_mix_a(
        mix["broad_items"], mix["broad_ids"], [int(x) for x in mix["broad_ans"]],
        g_d10, gtok, eval_raw, xs_g_dec, v_items,
        w_ids, w_ans, w_repl, w_audit, y2g_mod.SEED_Y2G_MIX_A_SCOPE,
    )
    assert len(mix_raw) == 9600

    # Re-tokenize ALL 9,600 Mix A items into native Mistral pri_space / raw AND verify Guard #1 on 100% of items!
    tr_ids: list[list[int]] = []
    tr_ans: list[int] = []
    n_pri = 0
    n_raw = 0
    for i in range(9600):
        rp = str(mix_raw[i])
        is_raw = (mix_g_ids[i] == g1_mod.encode_raw(gtok, rp))
        if not is_raw:
            assert mix_g_ids[i] == g1_mod.encode_primary(gtok, rp), f"Mix A form mismatch at {i}"
        ans_s = gtok.decode([int(mix_g_ans[i])], skip_special_tokens=False)
        forms = m7g1.render_mistral_forms(mtok, rp)
        if is_raw:
            n_raw += 1
            base_txt, base_ids = forms["raw"]
            add_sp = True
        else:
            n_pri += 1
            base_txt, base_ids = forms["pri_space"]
            add_sp = False
            assert "<thought>" not in base_txt and "<start_of_turn>" not in base_txt
        # Guard #1: exact single-token concatenation parity on EVERY ONE of the 9,600 training items!
        c_ids = [int(x) for x in mtok.encode(base_txt + ans_s, add_special_tokens=add_sp)]
        if not c_ids or c_ids[0] != m7g1.MISTRAL_BOS_ID:
            c_ids = [m7g1.MISTRAL_BOS_ID] + c_ids
        assert len(c_ids) == len(base_ids) + 1 and c_ids[:-1] == base_ids, (
            f"Guard #1 Mix A concat parity fail at i={i} is_raw={is_raw} ans={ans_s!r}"
        )
        ans_tid = int(c_ids[-1])
        assert ans_tid != m7g1.MISTRAL_SPACE_TID, f"Guard #1 hit 29473 on Mix A i={i}!"
        assert base_ids[0] == m7g1.MISTRAL_BOS_ID and (len(base_ids) < 2 or base_ids[1] != m7g1.MISTRAL_BOS_ID)
        tr_ids.append(base_ids)
        tr_ans.append(ans_tid)
    assert n_pri == 4800 and n_raw == 4800

    # Re-tokenize ALL 1,120 X_struct items (14 cells) into native Mistral pri_space AND verify Guard #1 on 100%!
    xs_m_ids: list[list[int]] = []
    xs_m_ans: list[int] = []
    xs_cells_checked: dict[str, int] = {}
    for i in range(len(xs_raw_prompts)):
        rp = xs_raw_prompts[i]
        tag = xs_tags[i]
        ans_s = xs_ans_strs[i]
        forms = m7g1.render_mistral_forms(mtok, rp)
        base_txt, base_ids = forms["pri_space"]
        assert "<thought>" not in base_txt and "<start_of_turn>" not in base_txt
        # Verify space rule: digit cells end with "Answer: ", WORD_FAMS end with "Answer:"
        if rp.endswith(" "):
            assert base_txt.endswith("Answer: "), (tag, base_txt[-20:])
        else:
            assert base_txt.endswith("Answer:"), (tag, base_txt[-20:])
        c_ids = [int(x) for x in mtok.encode(base_txt + ans_s, add_special_tokens=False)]
        assert len(c_ids) == len(base_ids) + 1 and c_ids[:-1] == base_ids, (
            f"Guard #1 X_struct concat parity fail on {tag} i={i} ans={ans_s!r}"
        )
        ans_tid = int(c_ids[-1])
        assert ans_tid != m7g1.MISTRAL_SPACE_TID, f"Guard #1 hit 29473 on X_struct {tag}!"
        xs_m_ids.append(base_ids)
        xs_m_ans.append(ans_tid)
        xs_cells_checked[tag] = xs_cells_checked.get(tag, 0) + 1
    assert len(xs_cells_checked) == 14 and all(v == 80 for v in xs_cells_checked.values())

    # 3. WT2 Fisher chunks (64 x 256 starting at offset 20,000, disjoint from WT2 eval 0..16,384)
    wt2_lines = json.loads((gp_mod.default_data_dir() / "wikitext2_raw_test.json").read_text(encoding="utf-8"))
    wt2_all_ids = [int(x) for x in mtok.encode("\n\n".join(x for x in wt2_lines if str(x).strip()), add_special_tokens=False)]
    tb = y2g_mod.tb_mod
    eval_end = gp_mod.WT2_SEQ_LEN * gp_mod.WT2_MAX_CHUNKS  # 16,384
    assert tb.WT2_FISHER_START > eval_end
    assert tb.WT2_FISHER_START + tb.WT2_FISHER_N * tb.WT2_CHUNK_LEN <= len(wt2_all_ids)
    wt2_eval_raw = [wt2_all_ids[i : i + gp_mod.WT2_SEQ_LEN] for i in range(0, eval_end, gp_mod.WT2_SEQ_LEN)]
    wt2_eval_bos = [[m7g1.MISTRAL_BOS_ID] + ch[:-1] for ch in wt2_eval_raw]
    wt2_fisher_chunks = [
        [m7g1.MISTRAL_BOS_ID] + wt2_all_ids[tb.WT2_FISHER_START + i * tb.WT2_CHUNK_LEN : tb.WT2_FISHER_START + (i + 1) * tb.WT2_CHUNK_LEN - 1]
        for i in range(tb.WT2_FISHER_N)
    ]
    assert len(wt2_eval_raw) == 32 and len(wt2_fisher_chunks) == 64

    # 4. chat50 + KD fresh (OASST2 100) + Curated Dolly-1,024 in native Mistral [INST]...[/INST]
    chat50_p = v0935.default_chat50_path()
    chat50_sha = old_s2.sha256_file(chat50_p)
    assert chat50_sha == v0935.EXPECTED_CHAT50_SHA
    chat50_reqs = list(json.loads(chat50_p.read_text(encoding="utf-8"))["requests"])
    chat50_m_ids: list[list[int]] = []
    for req in chat50_reqs:
        txt = str(mtok.apply_chat_template([{"role": "user", "content": req}], tokenize=False, add_generation_prompt=True))
        ids = [int(x) for x in mtok.encode(txt, add_special_tokens=False)]
        assert ids[0] == m7g1.MISTRAL_BOS_ID and (len(ids) < 2 or ids[1] != m7g1.MISTRAL_BOS_ID)
        chat50_m_ids.append(ids)

    kd_fresh_p = y2g_mod.kd_mod.default_chat_held_prompts_path()
    kd_raw_txt = [str(json.loads(l)["user"]).strip() for l in kd_fresh_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(kd_raw_txt) == 100
    kd_m_ids: list[list[int]] = []
    for utxt in kd_raw_txt:
        txt = str(mtok.apply_chat_template([{"role": "user", "content": utxt}], tokenize=False, add_generation_prompt=True))
        ids = [int(x) for x in mtok.encode(txt, add_special_tokens=False)]
        assert ids[0] == m7g1.MISTRAL_BOS_ID and (len(ids) < 2 or ids[1] != m7g1.MISTRAL_BOS_ID)
        kd_m_ids.append(ids)

    # Exact W3 forbid sets for Dolly-1,024 bit-exact row selection
    chat50_g_ids, _ = c50_mod.build_chat50_prompt_ids(gtok)
    wt_g_fish, _, cf_g_prompts, ch_g_prompts, _ = tb.build_disjoint_wt2_and_chat_prompts(qtok, gtok, chat50_reqs)
    kd_g_ids, kd_g_audit = y2g_mod.kd_mod.build_fresh_chat_prompts_and_audit(
        kd_fresh_p, gtok, chat50_reqs, cf_g_prompts + ch_g_prompts, wt_g_fish, xs_g_ids, eval_raw, v_items, broad_raw, varied_w_raw,
    )
    assert kd_g_audit["prompt_ids_sha256"] == w3_mod.EXPECTED_KD_FRESH_PROMPT_IDS_SHA
    forbid_for_dolly = {
        "chat50": chat50_reqs,
        "r0_chat_96": [gtok.decode(ids, skip_special_tokens=True) for ids in (cf_g_prompts + ch_g_prompts)],
        "kd_fresh_100": kd_raw_txt,
        "eval_raw": eval_raw,
        "item_v": [str(x["raw_prompt"]) for x in v_items],
        "xstruct_14": xs_g_dec,
        "broad_9600": broad_raw,
        "w_mix_9600": varied_w_raw,
    }
    forbid_g_ids = {"chat50": chat50_g_ids, "r0_chat_96": cf_g_prompts + ch_g_prompts, "kd_fresh_100": kd_g_ids}
    dolly_m_ids, dolly_audit = build_dolly_1024_mistral_prompts(mtok, gtok, forbid_for_dolly, forbid_g_ids, mix_raw)

    # Free all raw text immediately so zero prompt text lingers!
    del eval_raw, broad_raw, varied_w_raw, mix_raw, xs_raw_prompts, xs_g_dec, kd_raw_txt, forbid_for_dolly, v_items

    return {
        "records": records,
        "slice_indices": slice_indices,
        "tr_ids": tr_ids,
        "tr_ans": tr_ans,
        "tr_ids_sha256": v0935.sha256_id_lists(tr_ids),
        "xs_ids": xs_m_ids,
        "xs_tags": xs_tags,
        "xs_ans": xs_m_ans,
        "xs_ids_sha256": v0935.sha256_id_lists(xs_m_ids),
        "xs_cells_checked": xs_cells_checked,
        "wt2_eval_raw": wt2_eval_raw,
        "wt2_eval_bos": wt2_eval_bos,
        "wt2_fisher_chunks": wt2_fisher_chunks,
        "chat50_ids": chat50_m_ids,
        "chat50_requests_sha256": chat50_sha,
        "kd_fresh_ids": kd_m_ids,
        "kd_fresh_prompt_ids_sha256": v0935.sha256_id_lists(kd_m_ids),
        "dolly_prompt_ids": dolly_m_ids,
        "dolly_audit": dolly_audit,
        "mix_a_audit_summary": {
            "n_total": 9600,
            "n_pri_space": n_pri,
            "n_raw": n_raw,
            "guard1_concat_parity_ok_of_9600": 9600,
            "guard1_zero_29473_targets": True,
            "y2g_mix_a_sha256": str(mix_a_audit.get("mix_a_ids_sha256", "")),
        },
        "eval_meta": eval_meta,
    }


def audit_m7_ctrl7_candidates_from_reports() -> dict[str, Any]:
    """Audit committed M7-G1 & M7-G1b reports to recommend a clean 7-head same-layer M7_CTRL7 for Option A."""
    v4 = SCRIPT_DIR.parent / "v4_reasoning_unlock"
    g1_p = v4 / "exploratory_mistral7b_it_item_m7_g1_gap_census_report.json"
    g1b_p = v4 / "exploratory_mistral7b_it_item_m7_g1b_wov_ko_paradox_report.json"
    assert g1_p.is_file() and g1b_p.is_file(), "Need committed M7-G1 & M7-G1b reports for M7_CTRL7 audit!"
    g1 = json.loads(g1_p.read_text(encoding="utf-8"))
    g1b = json.loads(g1b_p.read_text(encoding="utf-8"))

    # Collect high-activity / high-W_OV heads to explicitly exclude from controls
    avoid: set[tuple[int, int]] = set(M7_WOV7_HEADS) | {(19, 10), (30, 24), (30, 27), (30, 28), (30, 29), (30, 30)}
    for pk in ("tables_4cells_pri", "lookup_6cells_pri", "scope_2cells_pri"):
        pd = g1["part3_pooled_head_rankings"][pk]
        for key in ("top15_attn_either", "top15_dla_pos_margin", "top12_dla_neg_margin", "top12_dampers_neg_gold"):
            for x in pd[key]:
                avoid.add((int(x["layer"]), int(x["h_idx"])))
    for grp in ("lookup_6cells", "scope_2cells"):
        wd = g1b["part1_wov_digit_copy_census_1024"]["pos_gold_by_group"][grp]
        for key in ("top15_positive_copiers_all1024", "top10_negative_anticopiers_all1024"):
            for x in wd[key]:
                avoid.add((int(x["layer"]), int(x["h_idx"])))

    # Pick exact same-layer controls using M7-G1's verified control list where available, else lowest-index clean head
    known_clean = {}
    for pk in ("lookup_6cells_pri", "scope_2cells_pri"):
        for x in g1["part3_pooled_head_rankings"][pk]["suggested_same_layer_controls_for_top6"]:
            ch = str(x["control_head"])
            li, hi = int(ch.split("H")[0][1:]), int(ch.split("H")[1])
            if (li, hi) not in avoid:
                known_clean.setdefault(li, []).append((hi, float(x["p_either"]), float(x["dla_margin"])))

    ctrl7: list[dict[str, Any]] = []
    used: set[tuple[int, int]] = set()
    for (li, hi_tgt) in M7_WOV7_HEADS:
        pick_h = None
        note = ""
        for (cand_h, pe, dm) in known_clean.get(li, []):
            if (li, cand_h) not in used and (li, cand_h) not in avoid:
                pick_h = cand_h
                note = f"verified M7-G1 quiet control (p_ei={pe:.5f}, dla_m={dm:+.4f})"
                break
        if pick_h is None:
            for cand_h in range(m7g1.MISTRAL_N_Q_HEADS):
                if (li, cand_h) not in used and (li, cand_h) not in avoid:
                    pick_h = cand_h
                    note = "not in any M7-G1 top-attn/DLA/damper or M7-G1b top-W_OV list (verify |wov|<0.1 & p_ei<0.004 live)"
                    break
        assert pick_h is not None
        used.add((li, pick_h))
        ctrl7.append({"matched_to": f"L{li}H{hi_tgt}", "control_head": f"L{li}H{pick_h}", "layer": li, "h_idx": pick_h, "note": note})
    return {"recommended_m7_ctrl7": ctrl7, "n_avoided_active_heads": len(avoid)}


# ---------------------------------------------------------------------------
# GPU Helpers: Guard #1 Live Check, Greedy Gen, Native Mistral K-FAC, Checkpointed Training
# ---------------------------------------------------------------------------
def verify_guard1_xstruct_live_gpu(
    lm: Any, W_lm: Any, xs_ids: list[list[int]], xs_tags: list[str], xs_ans: list[int], dev: Any
) -> dict[str, Any]:
    """Live GPU Guard #1: assert mean P(29473) < 0.01 & top1_is_space_29473 == 0 on ALL 14 X_struct cells!"""
    import torch
    import torch.nn.functional as F

    N = len(xs_ids)
    order = sorted(range(N), key=lambda k: len(xs_ids[k]))
    p_sp = np.zeros(N, dtype=np.float32)
    t1_arr = np.zeros(N, dtype=np.int64)
    with torch.inference_mode():
        for st in range(0, N, 32):
            b_pos = order[st : st + 32]
            seqs = [xs_ids[k] for k in b_pos]
            B, Lm = len(seqs), max(len(s) for s in seqs)
            inp = torch.full((B, Lm), m7g1.MISTRAL_PAD_ID, dtype=torch.long, device=dev)
            att = torch.zeros((B, Lm), dtype=torch.long, device=dev)
            lp = torch.tensor([len(s) - 1 for s in seqs], dtype=torch.long, device=dev)
            for j, s in enumerate(seqs):
                inp[j, : len(s)] = torch.tensor(s, dtype=torch.long)
                att[j, : len(s)] = 1
            h = lm(input_ids=inp, attention_mask=att, use_cache=False).last_hidden_state
            lg = F.linear(h[torch.arange(B, device=dev), lp, :], W_lm).float()
            pr = torch.softmax(lg, dim=-1)
            ps_b = pr[:, m7g1.MISTRAL_SPACE_TID].cpu().numpy()
            t1_b = lg.argmax(dim=-1).cpu().numpy()
            for j, k in enumerate(b_pos):
                p_sp[k] = float(ps_b[j])
                t1_arr[k] = int(t1_b[j])
            del inp, att, lp, h, lg, pr

    by_tag: dict[str, list[int]] = {}
    for k, tg in enumerate(xs_tags):
        by_tag.setdefault(tg, []).append(k)
    summary: dict[str, Any] = {}
    max_p_sp = 0.0
    for tg, ks in sorted(by_tag.items()):
        ks_np = np.asarray(ks, dtype=np.int64)
        ans_np = np.asarray([xs_ans[k] for k in ks], dtype=np.int64)
        mp = float(np.mean(p_sp[ks_np]))
        sp_r = float(np.mean(t1_arr[ks_np] == m7g1.MISTRAL_SPACE_TID))
        acc = float(np.mean(t1_arr[ks_np] == ans_np))
        max_p_sp = max(max_p_sp, mp)
        assert mp < 0.01 and sp_r == 0.0, f"Guard #1 LIVE FAIL on X_struct {tg}: mean_P(29473)={mp:.5f}, top1_29473={sp_r:.4f}"
        summary[tg] = {"n": len(ks), "mean_p_29473": round(mp, 6), "top1_is_29473_rate": round(sp_r, 5), "untouched_acc": round(acc, 5)}
    return {"all_14_cells_pass_p29473_lt_0p01": True, "max_cell_mean_p_29473": round(max_p_sp, 6), "by_cell": summary}


def batch_greedy_generate_mistral(
    model: Any, prompt_ids: list[list[int]], max_new_tokens: int, batch_size: int, dev: Any
) -> tuple[list[list[int]], str, dict[str, Any]]:
    """Left-padded deterministic greedy generation on Mistral (zero text stored, exact EOS truncation)."""
    import torch

    replies: list[list[int]] = []
    hsh = hashlib.sha256()
    n_eos = 0
    with torch.inference_mode():
        for st in range(0, len(prompt_ids), batch_size):
            batch_seqs = prompt_ids[st : st + batch_size]
            B = len(batch_seqs)
            L_max = max(len(s) for s in batch_seqs)
            inp = torch.full((B, L_max), m7g1.MISTRAL_PAD_ID, dtype=torch.long, device=dev)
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
                pad_token_id=m7g1.MISTRAL_PAD_ID,
                eos_token_id=m7g1.MISTRAL_EOS_ID,
            )
            for j in range(B):
                rep_toks = [int(t) for t in gen[j, L_max:].tolist()]
                clean: list[int] = []
                hit_eos = False
                for t in rep_toks:
                    if t == m7g1.MISTRAL_EOS_ID:
                        hit_eos = True
                        break
                    clean.append(t)
                if hit_eos:
                    n_eos += 1
                replies.append(clean)
                hsh.update((",".join(str(x) for x in clean) + "\n").encode("utf-8"))
            del inp, att, gen

    lens = [len(r) for r in replies]
    stats = {
        "n_prompts": len(prompt_ids),
        "max_new_tokens": max_new_tokens,
        "replies_tok_ids_sha256": hsh.hexdigest(),
        "mean_reply_len": round(float(np.mean(lens)), 2),
        "eos_rate": round(n_eos / max(1, len(prompt_ids)), 4),
    }
    return replies, hsh.hexdigest(), stats


def _mistral_forward_from_layer(
    lm: Any,
    h_in: Any,
    cos: Any,
    sin: Any,
    ok_4d: Any,
    start_layer: int,
    use_checkpoint: bool = False,
) -> Any:
    """Exact Mistral forward pass from `start_layer`..31 + final RMSNorm (supports gradient checkpointing)."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    from transformers.models.mistral.modeling_mistral import apply_rotary_pos_emb, repeat_kv

    D = int(lm.config.hidden_size)
    n_q = int(lm.config.num_attention_heads)
    n_kv = int(lm.config.num_key_value_heads)
    hd = D // n_q
    n_rep = n_q // n_kv

    def _run_layer(layer_mod: Any, x: Any) -> Any:
        B, L_max, _ = x.shape
        sa = layer_mod.self_attn
        res = x
        hn = layer_mod.input_layernorm(x)
        q_a = sa.q_proj(hn).view(B, L_max, n_q, hd).transpose(1, 2)
        k_a = sa.k_proj(hn).view(B, L_max, n_kv, hd).transpose(1, 2)
        v_a = sa.v_proj(hn).view(B, L_max, n_kv, hd).transpose(1, 2)
        q_a, k_a = apply_rotary_pos_emb(q_a, k_a, cos, sin)
        ao = F.scaled_dot_product_attention(
            q_a, repeat_kv(k_a, n_rep), repeat_kv(v_a, n_rep),
            attn_mask=ok_4d, dropout_p=0.0, scale=float(sa.scaling),
        )
        x = res + sa.o_proj(ao.transpose(1, 2).reshape(B, L_max, D).contiguous())
        x = x + layer_mod.mlp(layer_mod.post_attention_layernorm(x))
        return x

    h = h_in
    for l in range(start_layer, len(lm.layers)):
        layer = lm.layers[l]
        if use_checkpoint:
            h = checkpoint(lambda x_, ly=layer: _run_layer(ly, x_), h, use_reentrant=False)
        else:
            h = _run_layer(layer, h)
    return lm.norm(h)


def _mistral_prefix_to_layer(lm: Any, seqs: list[list[int]], stop_layer: int, dev: Any) -> tuple[Any, Any, Any, Any, Any]:
    """Run L0..stop_layer-1 under torch.no_grad(), returning (h_stop, cos, sin, ok_4d, lp_t)."""
    import torch

    B = len(seqs)
    L_max = max(len(s) for s in seqs)
    inp = torch.full((B, L_max), m7g1.MISTRAL_PAD_ID, dtype=torch.long, device=dev)
    att_1d = torch.zeros((B, L_max), dtype=torch.bool, device=dev)
    lp_list = [len(s) - 1 for s in seqs]
    for j, s in enumerate(seqs):
        lj = len(s)
        inp[j, :lj] = torch.tensor(s, dtype=torch.long)
        att_1d[j, :lj] = True
    lp_t = torch.tensor(lp_list, dtype=torch.long, device=dev)
    q_i = torch.arange(L_max, device=dev)[None, None, :, None]
    k_i = torch.arange(L_max, device=dev)[None, None, None, :]
    ok_4d = (k_i <= q_i) & att_1d[:, None, None, :]
    pos_ids = torch.arange(L_max, device=dev).unsqueeze(0)

    with torch.no_grad():
        h = lm.embed_tokens(inp)
        cos, sin = lm.rotary_emb(h, pos_ids)
        # Reuse _mistral_forward_from_layer inner logic without norm
        import torch.nn.functional as F
        from transformers.models.mistral.modeling_mistral import apply_rotary_pos_emb, repeat_kv
        D = int(lm.config.hidden_size)
        n_q = int(lm.config.num_attention_heads)
        n_kv = int(lm.config.num_key_value_heads)
        hd = D // n_q
        n_rep = n_q // n_kv
        for l in range(stop_layer):
            layer = lm.layers[l]
            sa = layer.self_attn
            res = h
            hn = layer.input_layernorm(h)
            q_a = sa.q_proj(hn).view(B, L_max, n_q, hd).transpose(1, 2)
            k_a = sa.k_proj(hn).view(B, L_max, n_kv, hd).transpose(1, 2)
            v_a = sa.v_proj(hn).view(B, L_max, n_kv, hd).transpose(1, 2)
            q_a, k_a = apply_rotary_pos_emb(q_a, k_a, cos, sin)
            ao = F.scaled_dot_product_attention(
                q_a, repeat_kv(k_a, n_rep), repeat_kv(v_a, n_rep),
                attn_mask=ok_4d, dropout_p=0.0, scale=float(sa.scaling),
            )
            h = res + sa.o_proj(ao.transpose(1, 2).reshape(B, L_max, D).contiguous())
            h = h + layer.mlp(layer.post_attention_layernorm(h))
            del res, hn, q_a, k_a, v_a, ao
    del inp, att_1d, pos_ids
    return h.detach(), cos.detach(), sin.detach(), ok_4d, lp_t


def accumulate_mistral_kfac_part(
    lm: Any,
    W_lm: Any,
    seqs: list[list[int]],
    sel_positions_fn: Any,
    heads: tuple[tuple[int, int], ...],
    layers: tuple[int, ...],
    start_layer: int,
    mc_samples: int,
    gen: Any,
    dev: Any,
    batch_size: int = 8,
) -> tuple[dict[int, Any], dict[tuple[int, int], Any], int, int]:
    """Exact streaming true-Fisher K-FAC accumulation on Mistral-7B for one pool (wt2 / chat / xstruct).

    Runs L0..start_layer-1 under torch.no_grad() and backprops through L18..L31 ONLY via zero-leaf
    q_proj forward hooks (exact same algorithm as y2g_mod/w3_mod, adapted cleanly for Mistral's no-softcap,
    no-q_norm architecture).
    """
    import torch
    import torch.nn.functional as F

    D = int(lm.config.hidden_size)
    hd = m7g1.MISTRAL_HEAD_DIM
    n_q = m7g1.MISTRAL_N_Q_HEADS
    heads_by_l: dict[int, list[int]] = {}
    for l, h in heads:
        heads_by_l.setdefault(l, []).append(h)

    A_acc = {li: torch.zeros((D, D), dtype=torch.float64) for li in layers}
    G_acc = {lh: torch.zeros((hd, hd), dtype=torch.float64) for lh in heads}
    pos_cnt = 0
    draw_cnt = 0

    for st in range(0, len(seqs), batch_size):
        ed = min(len(seqs), st + batch_size)
        b_seqs = seqs[st:ed]
        sb, sp = sel_positions_fn(st, b_seqs)
        M = len(sb)
        if M == 0:
            continue
        h_pref, cos, sin, ok_4d, _ = _mistral_prefix_to_layer(lm, b_seqs, start_layer, dev)
        sb_t = torch.tensor(sb, dtype=torch.long, device=dev)
        sp_t = torch.tensor(sp, dtype=torch.long, device=dev)

        dq_leaves: dict[int, Any] = {}
        x_caps: dict[int, Any] = {}
        hooks = []
        for li in layers:
            def _mk(layer_i: int) -> Any:
                def _post(_mod: Any, args: Any, out: Any) -> Any:
                    x_caps[layer_i] = args[0][sb_t, sp_t, :].detach().to(torch.float64)
                    dl = torch.zeros((M, out.shape[2]), dtype=torch.float32, device=out.device, requires_grad=True)
                    dq_leaves[layer_i] = dl
                    o2 = out.clone()
                    o2[sb_t, sp_t, :] = o2[sb_t, sp_t, :] + dl.to(out.dtype)
                    return o2
                return _post
            hooks.append(lm.layers[li].self_attn.q_proj.register_forward_hook(_mk(li)))

        try:
            for mc in range(mc_samples):
                dq_leaves.clear()
                x_caps.clear()
                h_out = _mistral_forward_from_layer(lm, h_pref, cos, sin, ok_4d, start_layer, use_checkpoint=False)
                hr = h_out[sb_t, sp_t, :]  # (M, D)
                lg = F.linear(hr.to(W_lm.dtype), W_lm).float()  # (M, V), Mistral has no softcap
                with torch.no_grad():
                    p0 = F.softmax(lg, dim=-1)
                    y_samp = torch.multinomial(p0, num_samples=1, generator=gen).squeeze(-1)
                loss = F.cross_entropy(lg, y_samp, reduction="sum")
                leaves = [dq_leaves[li] for li in layers]
                grads = torch.autograd.grad(loss, leaves, retain_graph=False, create_graph=False)
                if mc == 0:
                    for li in layers:
                        xc = x_caps[li]
                        A_acc[li] += (xc.t() @ xc).cpu()
                    pos_cnt += M
                for li, g_raw in zip(layers, grads):
                    g = g_raw.detach().to(torch.float64).view(M, n_q, hd)
                    for h2 in heads_by_l[li]:
                        gh = g[:, h2, :]
                        G_acc[(li, h2)] += (gh.t() @ gh).cpu()
                draw_cnt += M
                del h_out, hr, lg, p0, y_samp, loss, leaves, grads
        finally:
            for hk in hooks:
                hk.remove()
            dq_leaves.clear()
            x_caps.clear()
        del h_pref, cos, sin, ok_4d, sb_t, sp_t

    assert pos_cnt > 0 and draw_cnt == pos_cnt * mc_samples
    A_norm = {li: 0.5 * (A_acc[li] + A_acc[li].t()) / float(pos_cnt) for li in layers}
    G_norm = {lh: 0.5 * (G_acc[lh] + G_acc[lh].t()) / float(draw_cnt) for lh in heads}
    return A_norm, G_norm, pos_cnt, draw_cnt


def kfac_quad_penalty(dW: Any, G: Any, A: Any) -> Any:
    """Exact 0.5 * Tr(dW^T @ G @ dW @ A) without materializing Kronecker product (matches tb_mod)."""
    return 0.5 * ((G @ dW) * (dW @ A)).sum()


def eval_kfac_breakdown(
    dq_map: dict[tuple[int, int], Any],
    A_mix: dict[int, Any],
    G_mix: dict[tuple[int, int], Any],
    A_parts: dict[str, dict[int, Any]],
    G_parts: dict[str, dict[tuple[int, int], Any]],
    heads: tuple[tuple[int, int], ...],
) -> dict[str, Any]:
    """Compute mixed AND per-component (wt2 / chat / xstruct) K-FAC penalties + per-head breakdown."""
    import torch

    with torch.no_grad():
        tot_mix = 0.0
        per_head_mix: dict[str, float] = {}
        per_head_l2: dict[str, float] = {}
        by_part = {p: 0.0 for p in KFAC_PARTS}
        per_head_by_part: dict[str, dict[str, float]] = {p: {} for p in KFAC_PARTS}
        sq_tot = 0.0
        for (li, hi) in heads:
            dt = dq_map[(li, hi)].detach().to(dtype=torch.float32)
            sq = float((dt * dt).sum().item())
            sq_tot += sq
            hname = f"L{li}H{hi}"
            per_head_l2[hname] = round(math.sqrt(sq), 6)
            pm = float(kfac_quad_penalty(dt, G_mix[(li, hi)], A_mix[li]).item())
            tot_mix += pm
            per_head_mix[hname] = float(f"{pm:.6e}")
            for p in KFAC_PARTS:
                pp = float(kfac_quad_penalty(dt, G_parts[p][(li, hi)], A_parts[p][li]).item())
                by_part[p] += pp
                per_head_by_part[p][hname] = float(f"{pp:.6e}")
        weighted_unmixed = sum(KFAC_PART_WEIGHTS[p] * by_part[p] for p in KFAC_PARTS)
    return {
        "delta_l2": round(math.sqrt(sq_tot), 6),
        "fpen_mixed_total": float(f"{tot_mix:.6e}"),
        "fpen_weighted_unmixed_sum": float(f"{weighted_unmixed:.6e}"),
        "fpen_by_part_raw": {p: float(f"{by_part[p]:.6e}") for p in KFAC_PARTS},
        "fpen_by_part_weighted": {p: float(f"{KFAC_PART_WEIGHTS[p] * by_part[p]:.6e}") for p in KFAC_PARTS},
        "per_head_l2": per_head_l2,
        "per_head_fpen_mixed": per_head_mix,
        "per_head_fpen_by_part_raw": per_head_by_part,
    }


@contextmanager
def sparse_mistral_qrow_patch(lm: Any, heads: tuple[tuple[int, int], ...], dev: Any) -> Any:
    """Attach trainable fp32 Q-row deltas to specified Mistral heads via q_proj forward hooks (base weights frozen)."""
    import torch

    hd = m7g1.MISTRAL_HEAD_DIM
    D = int(lm.config.hidden_size)
    dq: dict[tuple[int, int], Any] = {}
    by_l: dict[int, list[int]] = {}
    for l, h in heads:
        dq[(l, h)] = torch.nn.Parameter(torch.zeros((hd, D), dtype=torch.float32, device=dev))
        by_l.setdefault(l, []).append(h)
    state: dict[str, Any] = {"dq": dq, "params": [dq[lh] for lh in heads], "enabled": True}

    hooks = []
    for li, h_list in sorted(by_l.items()):
        def _mk(layer_i: int, hs: list[int]) -> Any:
            def _post(_mod: Any, args: Any, out: Any) -> Any:
                if not state["enabled"]:
                    return out
                x = args[0]  # (B, L, D) bf16
                o2 = out.clone()
                for h_i in hs:
                    delta = torch.matmul(x, state["dq"][(layer_i, h_i)].to(x.dtype).t())  # (B, L, 128)
                    o2[:, :, h_i * hd : (h_i + 1) * hd] = o2[:, :, h_i * hd : (h_i + 1) * hd] + delta
                return o2
            return _post
        hooks.append(lm.layers[li].self_attn.q_proj.register_forward_hook(_mk(li, h_list)))

    try:
        yield state
    finally:
        for hk in hooks:
            hk.remove()


def apply_or_restore_mistral_q_deltas(
    lm: Any, orig_q_slices: dict[tuple[int, int], Any], dq_cpu: dict[tuple[int, int], Any] | None
) -> None:
    """Apply fp32 Q-row deltas onto bf16 Mistral weights (or restore exact original slices if dq_cpu is None)."""
    import torch

    hd = m7g1.MISTRAL_HEAD_DIM
    with torch.no_grad():
        for (li, hi), orig_s in orig_q_slices.items():
            w = lm.layers[li].self_attn.q_proj.weight
            if dq_cpu is None:
                w[hi * hd : (hi + 1) * hd, :].copy_(orig_s.to(device=w.device, dtype=w.dtype))
            else:
                updated = orig_s.to(device=w.device, dtype=torch.float32) + dq_cpu[(li, hi)].to(device=w.device, dtype=torch.float32)
                w[hi * hd : (hi + 1) * hd, :].copy_(updated.to(dtype=w.dtype))


# ---------------------------------------------------------------------------
# Layer-Streaming Exact IEEE fp32 KL Evaluator (Fits 7.25B in < 3 GB VRAM!)
# ---------------------------------------------------------------------------
def _stream_mistral_layer_fp32(
    layer_cpu: Any,
    h_gpu: Any,
    cos_gpu: Any,
    sin_gpu: Any,
    ok_4d_gpu: Any,
    dq_layer: dict[int, Any] | None,
    n_q: int,
    n_kv: int,
    hd: int,
    n_rep: int,
    scaling: float,
    eps: float,
) -> Any:
    """Run one Mistral decoder layer in strict IEEE fp32 on GPU by upcasting bf16 weights on the fly (exact!)."""
    import torch
    import torch.nn.functional as F
    from transformers.models.mistral.modeling_mistral import apply_rotary_pos_emb, repeat_kv

    dev = h_gpu.device
    B, L_max, D = h_gpu.shape
    sa = layer_cpu.self_attn

    # Input RMSNorm in exact fp32
    w_in = layer_cpu.input_layernorm.weight.detach().to(device=dev, dtype=torch.float32)
    hn = h_gpu * torch.rsqrt(h_gpu.pow(2).mean(dim=-1, keepdim=True) + eps) * w_in
    del w_in

    # Q/K/V projections in exact fp32 (with exact fp32 dQ added in fp32 if present!)
    wq = sa.q_proj.weight.detach().to(device=dev, dtype=torch.float32)
    if dq_layer:
        for hi, dmat in dq_layer.items():
            wq[hi * hd : (hi + 1) * hd, :] += dmat.to(device=dev, dtype=torch.float32)
    wk = sa.k_proj.weight.detach().to(device=dev, dtype=torch.float32)
    wv = sa.v_proj.weight.detach().to(device=dev, dtype=torch.float32)

    q_a = F.linear(hn, wq).view(B, L_max, n_q, hd).transpose(1, 2)
    k_a = F.linear(hn, wk).view(B, L_max, n_kv, hd).transpose(1, 2)
    v_a = F.linear(hn, wv).view(B, L_max, n_kv, hd).transpose(1, 2)
    del wq, wk, wv, hn

    q_a, k_a = apply_rotary_pos_emb(q_a, k_a, cos_gpu, sin_gpu)
    ao = F.scaled_dot_product_attention(
        q_a, repeat_kv(k_a, n_rep), repeat_kv(v_a, n_rep),
        attn_mask=ok_4d_gpu, dropout_p=0.0, scale=scaling,
    )
    del q_a, k_a, v_a

    wo = sa.o_proj.weight.detach().to(device=dev, dtype=torch.float32)
    h1 = h_gpu + F.linear(ao.transpose(1, 2).reshape(B, L_max, D).contiguous(), wo)
    del ao, wo

    # Post-attention RMSNorm + SwiGLU MLP in exact fp32
    w_pa = layer_cpu.post_attention_layernorm.weight.detach().to(device=dev, dtype=torch.float32)
    hn2 = h1 * torch.rsqrt(h1.pow(2).mean(dim=-1, keepdim=True) + eps) * w_pa
    del w_pa

    mlp = layer_cpu.mlp
    wg = mlp.gate_proj.weight.detach().to(device=dev, dtype=torch.float32)
    wu = mlp.up_proj.weight.detach().to(device=dev, dtype=torch.float32)
    act = F.silu(F.linear(hn2, wg)) * F.linear(hn2, wu)
    del wg, wu, hn2
    wd = mlp.down_proj.weight.detach().to(device=dev, dtype=torch.float32)
    h2 = h1 + F.linear(act, wd)
    del act, wd, h1
    return h2


def build_fp32_stream_context(
    lm_cpu: Any,
    full_seqs: list[list[int]],
    prompt_lens: list[int],
    start_layer: int,
    dev: Any,
    batch_size: int = 10,
) -> dict[str, Any]:
    """Cache exact IEEE fp32 h_in_start_layer + untouched final hidden states for reply tokens (0..31 and 0..47).

    Note: bf16 -> fp32 upcast is bit-for-bit lossless, and streaming 1 layer at a time keeps VRAM < 2.5 GB!
    For early-EOS prompts (n_rep_toks < 48), k48 includes the EOS-predicting position len(s)-1 so
    compute_exact_greedy_match_from_argmax's induction precondition holds strictly!
    """
    import torch

    n_q = int(lm_cpu.config.num_attention_heads)
    n_kv = int(lm_cpu.config.num_key_value_heads)
    hd = m7g1.MISTRAL_HEAD_DIM
    n_rep = n_q // n_kv
    eps = float(lm_cpu.config.rms_norm_eps)
    scaling = float(lm_cpu.layers[0].self_attn.scaling)
    assert lm_cpu.rotary_emb.inv_freq.dtype == torch.float32, lm_cpu.rotary_emb.inv_freq.dtype
    w_emb_cpu = lm_cpu.embed_tokens.weight.detach()
    w_fnorm_gpu = lm_cpu.norm.weight.detach().to(device=dev, dtype=torch.float32)

    batches_cache: list[dict[str, Any]] = []
    h0_32_list: list[Any] = []
    h0_48_list: list[Any] = []
    rep_lens_48: list[int] = []
    rep_lens_32: list[int] = []

    rot_emb = lm_cpu.rotary_emb.to(dev)
    try:
        with torch.inference_mode():
            for st in range(0, len(full_seqs), batch_size):
                b_seqs = full_seqs[st : st + batch_size]
                b_plens = prompt_lens[st : st + batch_size]
                B = len(b_seqs)
                L_max = max(len(s) for s in b_seqs)
                inp = torch.full((B, L_max), m7g1.MISTRAL_PAD_ID, dtype=torch.long)
                att_1d = torch.zeros((B, L_max), dtype=torch.bool, device=dev)
                for j, s in enumerate(b_seqs):
                    lj = len(s)
                    inp[j, :lj] = torch.tensor(s, dtype=torch.long)
                    att_1d[j, :lj] = True

                # Embedding lookup on CPU -> fp32 on GPU (exact!)
                h = w_emb_cpu[inp].to(device=dev, dtype=torch.float32)
                pos_ids = torch.arange(L_max, device=dev).unsqueeze(0)
                cos, sin = rot_emb(h, pos_ids)
                cos = cos.to(torch.float32)
                sin = sin.to(torch.float32)
                q_i = torch.arange(L_max, device=dev)[None, None, :, None]
                k_i = torch.arange(L_max, device=dev)[None, None, None, :]
                ok_4d = (k_i <= q_i) & att_1d[:, None, None, :]

                for l in range(start_layer):
                    h = _stream_mistral_layer_fp32(lm_cpu.layers[l], h, cos, sin, ok_4d, None, n_q, n_kv, hd, n_rep, scaling, eps)

                # Save exact fp32 prefix state entering start_layer on CPU!
                sel32_b, sel32_p = [], []
                sel48_b, sel48_p = [], []
                for j, (s, pl) in enumerate(zip(b_seqs, b_plens)):
                    # Reply positions predicting reply token 0..n_rep-1 sit at pl-1 .. pl+n_rep-2;
                    # if early EOS (n_rep_toks < 48), also include EOS-predicting position pl+n_rep-1 = len(s)-1!
                    n_rep_toks = max(0, len(s) - pl)
                    k48 = min(48, n_rep_toks + (1 if n_rep_toks < 48 else 0))
                    k32 = min(32, n_rep_toks)
                    rep_lens_48.append(k48)
                    rep_lens_32.append(k32)
                    for t in range(k48):
                        sel48_b.append(j)
                        sel48_p.append(pl - 1 + t)
                    for t in range(k32):
                        sel32_b.append(j)
                        sel32_p.append(pl - 1 + t)

                batches_cache.append({
                    "h_start_cpu": h.cpu(),
                    "cos_cpu": cos.cpu(),
                    "sin_cpu": sin.cpu(),
                    "ok_4d_cpu": ok_4d.cpu(),
                    "sel32_b": sel32_b,
                    "sel32_p": sel32_p,
                    "sel48_b": sel48_b,
                    "sel48_p": sel48_p,
                })

                # Finish untouched layers start_layer..31 for h0 reference!
                for l in range(start_layer, len(lm_cpu.layers)):
                    h = _stream_mistral_layer_fp32(lm_cpu.layers[l], h, cos, sin, ok_4d, None, n_q, n_kv, hd, n_rep, scaling, eps)
                h_normed = h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + eps) * w_fnorm_gpu
                if sel32_b:
                    h0_32_list.append(h_normed[sel32_b, sel32_p, :].cpu())
                if sel48_b:
                    h0_48_list.append(h_normed[sel48_b, sel48_p, :].cpu())
                del h, h_normed, cos, sin, ok_4d, att_1d, pos_ids, inp
    finally:
        del w_fnorm_gpu
        lm_cpu.rotary_emb.to("cpu")

    return {
        "batches": batches_cache,
        "h0_32": torch.cat(h0_32_list, dim=0),
        "h0_48": torch.cat(h0_48_list, dim=0),
        "rep_lens_32": rep_lens_32,
        "rep_lens_48": rep_lens_48,
        "start_layer": start_layer,
    }


def eval_fp32_stream_kl(
    lm_cpu: Any,
    W_lm_cpu: Any,
    ctx: dict[str, Any],
    dq_cpu: dict[tuple[int, int], Any] | None,
    dev: Any,
) -> dict[str, Any]:
    """Evaluate exact IEEE fp32 full-vocab KL(p_0 || p_t) on 32-tok & 48-tok replies + tf_id48."""
    import torch

    n_q = int(lm_cpu.config.num_attention_heads)
    n_kv = int(lm_cpu.config.num_key_value_heads)
    hd = m7g1.MISTRAL_HEAD_DIM
    n_rep = n_q // n_kv
    eps = float(lm_cpu.config.rms_norm_eps)
    scaling = float(lm_cpu.layers[0].self_attn.scaling)
    start_layer = int(ctx["start_layer"])
    w_fnorm_gpu = lm_cpu.norm.weight.detach().to(device=dev, dtype=torch.float32)

    dq_by_l: dict[int, dict[int, Any]] = {}
    if dq_cpu is not None:
        for (li, hi), mat in dq_cpu.items():
            dq_by_l.setdefault(li, {})[hi] = mat

    ht_32_list: list[Any] = []
    ht_48_list: list[Any] = []
    with torch.inference_mode():
        for bc in ctx["batches"]:
            h = bc["h_start_cpu"].to(device=dev, dtype=torch.float32)
            cos = bc["cos_cpu"].to(device=dev, dtype=torch.float32)
            sin = bc["sin_cpu"].to(device=dev, dtype=torch.float32)
            ok_4d = bc["ok_4d_cpu"].to(device=dev)
            for l in range(start_layer, len(lm_cpu.layers)):
                h = _stream_mistral_layer_fp32(
                    lm_cpu.layers[l], h, cos, sin, ok_4d, dq_by_l.get(l), n_q, n_kv, hd, n_rep, scaling, eps
                )
            h_normed = h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + eps) * w_fnorm_gpu
            if bc["sel32_b"]:
                ht_32_list.append(h_normed[bc["sel32_b"], bc["sel32_p"], :].cpu())
            if bc["sel48_b"]:
                ht_48_list.append(h_normed[bc["sel48_b"], bc["sel48_p"], :].cpu())
            del h, h_normed, cos, sin, ok_4d

    del w_fnorm_gpu
    ht_32 = torch.cat(ht_32_list, dim=0)
    ht_48 = torch.cat(ht_48_list, dim=0)
    W_gpu = W_lm_cpu.detach().to(device=dev, dtype=torch.float32)
    r32 = c50_mod.fp32_kl_and_argmax_from_hidden(ctx["h0_32"], ht_32, W_gpu, softcap=None, chunk=32)
    r48 = c50_mod.fp32_kl_and_argmax_from_hidden(ctx["h0_48"], ht_48, W_gpu, softcap=None, chunk=32)
    id48_tf = c50_mod.compute_exact_greedy_match_from_argmax(r48["arg0"], r48["argt"], ctx["rep_lens_48"], cap_toks=48)
    del W_gpu, ht_32, ht_48
    return {
        "n_toks_32": int(ctx["h0_32"].shape[0]),
        "n_toks_48": int(ctx["h0_48"].shape[0]),
        "kl_full_32": float(f"{r32['mean_kl_full_vocab']:.8e}"),
        "kl_top32_32": float(f"{r32['mean_kl_top32']:.8e}"),
        "kl_full_48": float(f"{r48['mean_kl_full_vocab']:.8e}"),
        "tf_id48_identical_rate": round(float(id48_tf["frac_identical"]), 5),
        "tf_tok48_match_rate": round(float(id48_tf["tok_match_rate"]), 5),
    }


def eval_bf16_checkpoint_full(
    model: Any,
    lm: Any,
    W_lm: Any,
    records: list[dict[str, Any]],
    pri_eval_idxs: list[int],
    raw_eval_idxs: list[int],
    wt2_eval_raw: list[list[int]],
    wt2_eval_bos: list[list[int]],
    chat50_ids: list[list[int]],
    untouched_chat50_replies: list[list[int]],
    tok_info: dict[str, Any],
    dev: Any,
) -> dict[str, Any]:
    """Full bf16 eval of one checkpoint: WEAK-8 + Item V (pri & raw) + 12 stay-out families + WT2 + bf16 greedy id48."""
    d10_tids = list(tok_info["d10_tids"])
    sp_tid = int(tok_info["space_29473_tid"])
    nl_tid = int(tok_info["newline_tid"])

    res_pri = m7g1.eval_bulk_census_form(lm, W_lm, records, pri_eval_idxs, "ids_pri_space", d10_tids, sp_tid, nl_tid, dev, batch_size=32)
    res_raw = m7g1.eval_bulk_census_form(lm, W_lm, records, raw_eval_idxs, "ids_raw", d10_tids, sp_tid, nl_tid, dev, batch_size=32)
    wt2_raw = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, None, wt2_eval_raw, 64))
    wt2_bos = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, None, wt2_eval_bos, 64))

    reps, rep_sha, rep_stats = batch_greedy_generate_mistral(model, chat50_ids, max_new_tokens=48, batch_size=10, dev=dev)
    n_id = sum(1 for a, b in zip(untouched_chat50_replies, reps) if a == b)
    tok_eq = sum(sum(1 for x, y in zip(a, b) if x == y) for a, b in zip(untouched_chat50_replies, reps))
    tok_tot = sum(max(len(a), len(b)) for a, b in zip(untouched_chat50_replies, reps))

    sl_p = res_pri["slices"]
    sl_r = res_raw["slices"]
    cost_summary = {}
    for fam in gc_mod.FAMILIES_12:
        cost_summary[fam] = {
            suf: sl_p[f"c2:{fam}:{suf}"]["acc_top1"]
            for suf in ("A", "B", "A2", "A3")
            if f"c2:{fam}:{suf}" in sl_p
        }

    max_p_29473_pri = max(float(v["p_space_29473"]) for v in sl_p.values())
    max_t1_29473_pri = max(float(v["top1_is_space_29473_rate"]) for v in sl_p.values())

    return {
        "pri_aggregates": res_pri["aggregates"],
        "raw_aggregates": res_raw["aggregates"],
        "guard1_post_edit_pri": {
            "max_cell_p_space_29473": round(max_p_29473_pri, 6),
            "max_cell_top1_is_space_29473_rate": round(max_t1_29473_pri, 6),
        },
        "key_cells_pri": {
            c: sl_p[c]["acc_top1"]
            for c in (
                *m7g1.WEAK8_CELLS,
                "V:T1_table_near", "V:T2_table_markdown", "V:T3_table_csv", "V:K1_kv_set_log",
                "V:S1_scope_shapes", "V:S1_nested_before", "V:S1_nested_after", "V:S1_loop_before", "V:S1_loop_after",
                "V:S2_scope_contrast", "V:S2_global", "V:S2_no_global", "V:S3_scope_return",
                "c2:alias_chain:B", "c2:compute_inc:A", "c2:compute_inc:B", "c2:func_arg_binding:B",
                "c2:entity_in_box:B", "c2:var_shadowing:B", "c2:latest_status:B", "c2:instruction_override:B",
            )
            if c in sl_p
        },
        "key_cells_raw": {
            c: sl_r[c]["acc_top1"]
            for c in (
                *m7g1.WEAK8_CELLS,
                "V:T1_table_near", "V:T2_table_markdown", "V:T3_table_csv", "V:K1_kv_set_log",
                "V:S1_scope_shapes", "V:S2_global", "V:S2_no_global", "V:S3_scope_return",
            )
            if c in sl_r
        },
        "cost_families_12_pri": cost_summary,
        "wt2_fp32_nll_raw": round(wt2_raw, 6),
        "wt2_fp32_nll_with_bos": round(wt2_bos, 6),
        "bf16_greedy_chat50": {
            "n_identical_of_50": n_id,
            "id48_rate": round(n_id / 50.0, 5),
            "tok_match_rate": round(tok_eq / max(1, tok_tot), 5),
            "replies_sha256": rep_sha,
            "mean_reply_len": rep_stats["mean_reply_len"],
        },
    }


# ---------------------------------------------------------------------------
# Unit Tests (--mode self_test, CPU-only)
# ---------------------------------------------------------------------------
def _unit_test_kfac_and_fp32_math() -> None:
    import torch

    rng = np.random.default_rng(20262969)
    # 1. Verify kfac_quad_penalty == 0.5 * vec(dW)^T (A kron G) vec(dW) exactly!
    hd, D = 8, 12
    M_a = torch.tensor(rng.standard_normal((D, D)), dtype=torch.float64)
    A = M_a.t() @ M_a / D
    M_g = torch.tensor(rng.standard_normal((hd, hd)), dtype=torch.float64)
    G = M_g.t() @ M_g / hd
    dW = torch.tensor(rng.standard_normal((hd, D)), dtype=torch.float64)
    p_fast = float(kfac_quad_penalty(dW, G, A).item())
    # Exact Kronecker: vec_row(G dW A) = (G kron A) vec_row(dW)
    kron_mat = torch.kron(G, A)
    v = dW.reshape(-1)
    p_exact = 0.5 * float((v @ kron_mat @ v).item())
    assert abs(p_fast - p_exact) / max(1e-12, abs(p_exact)) <= 1e-12, (p_fast, p_exact)

    # 2. Verify c50_mod.fp32_kl_and_argmax_from_hidden zero-KL invariance
    h0 = torch.tensor(rng.standard_normal((16, 32)), dtype=torch.float32)
    W = torch.tensor(rng.standard_normal((64, 32)), dtype=torch.float32)
    r0 = c50_mod.fp32_kl_and_argmax_from_hidden(h0, h0.clone(), W, softcap=None, chunk=8)
    assert r0["mean_kl_full_vocab"] == 0.0 and r0["arg0"] == r0["argt"]

    # 3. Verify cosine_lr schedule endpoints
    assert abs(cosine_lr(1) - PILOT_LR / PILOT_WARMUP) <= 1e-12
    assert abs(cosine_lr(PILOT_WARMUP) - PILOT_LR) <= 1e-12
    assert abs(cosine_lr(PILOT_STEPS) - PILOT_LR * PILOT_COSINE_MIN_MULT) <= 1e-12


def run_self_test() -> None:
    from transformers import AutoTokenizer

    _unit_test_kfac_and_fp32_math()
    w3s_mod.assert_gpu_power_cap_le_300w(300.01)

    snap = m7g1.mistral_snapshot_dir()
    mtok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    tok_info = m7g1.verify_mistral_tokenizer_hygiene(mtok)
    cpu = build_all_option_c_cpu_inputs(mtok, tok_info)
    ctrl_audit = audit_m7_ctrl7_candidates_from_reports()

    assert len(cpu["tr_ids"]) == 9600 and len(cpu["xs_ids"]) == 1120 and len(cpu["dolly_prompt_ids"]) == 1024
    assert all(c in cpu["slice_indices"] for c in EVAL_PRI_CELLS)
    assert all(c in cpu["slice_indices"] for c in EVAL_RAW_CELLS)
    assert len(ctrl_audit["recommended_m7_ctrl7"]) == 7

    rep_path = default_report_path()
    assert "paper" not in rep_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    kv14_mod._assert_no_privacy_leak(Path(__file__).read_text(encoding="utf-8"), "self_script")
    print(
        f"SELF_TEST_OK: Item M7-G2-pilot (Option C, M7_WOV7 = {EXPECTED_M7_WOV7_PARAMS:,} params) | "
        f"Guard #1 CPU 9,600/9,600 Mix A + 14/14 X_struct (1,120) + 1,024 Dolly concat/zero-29473/zero-Gemma-tags OK | "
        f"K-FAC Kronecker & zero-KL math OK | M7_CTRL7={[x['control_head'] for x in ctrl_audit['recommended_m7_ctrl7']]} | "
        f"power cap <= 300 W | privacy clean.",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Main GPU Run (Option C: Native Mistral K-FAC + s101 Pilot + ZERO_dQ_L30H26)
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
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32

    rep_path = default_report_path()
    assert "paper" not in rep_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_dir = default_ckpt_dir()
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    snap = m7g1.mistral_snapshot_dir()
    mtok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    tok_info = m7g1.verify_mistral_tokenizer_hygiene(mtok)

    print("[M7-G2-pilot] Building CPU datasets (Mix A 9,600 + 14 X_struct + Dolly-1,024 + WT2 + chat50 + KD fresh)...", flush=True)
    cpu = build_all_option_c_cpu_inputs(mtok, tok_info)
    ctrl_audit = audit_m7_ctrl7_candidates_from_reports()

    pri_eval_idxs = [i for c in EVAL_PRI_CELLS for i in cpu["slice_indices"][c]]
    raw_eval_idxs = [i for c in EVAL_RAW_CELLS for i in cpu["slice_indices"][c]]

    print(f"[M7-G2-pilot] Loading {m7g1.MODEL_ID_MISTRAL}@{m7g1.EXPECTED_REV_MISTRAL[:12]} (bf16, sdpa, pwr_cap={pwr_cap:.1f}W)...", flush=True)
    dev = torch.device("cuda")
    model = AutoModelForCausalLM.from_pretrained(
        str(snap), dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
    ).to(dev)
    for p in model.parameters():
        p.requires_grad_(False)
    del p
    model.eval()
    lm = model.model
    W_lm = model.lm_head.weight.detach()
    hd = m7g1.MISTRAL_HEAD_DIM
    orig_q_slices = {
        (li, hi): lm.layers[li].self_attn.q_proj.weight.detach()[hi * hd : (hi + 1) * hd, :].cpu().clone()
        for (li, hi) in M7_WOV7_HEADS
    }

    # ---- GUARD #1 LIVE GPU CHECK ON ALL 14 X_STRUCT CELLS ----
    print("[M7-G2-pilot] Guard #1 LIVE GPU check: verifying P(29473) < 0.01 across ALL 14 X_struct cells...", flush=True)
    guard1_live = verify_guard1_xstruct_live_gpu(lm, W_lm, cpu["xs_ids"], cpu["xs_tags"], cpu["xs_ans"], dev)
    print(f"  [Guard #1 LIVE OK] max_cell_mean_P(29473)={guard1_live['max_cell_mean_p_29473']:.6f} (< 0.01)", flush=True)

    # ---- UNTOUCHED GREEDY GENERATION: chat50 (verify M7-G1 SHA!), KD fresh (100), Dolly-1,024 ----
    tg0 = time.time()
    print("[M7-G2-pilot] Generating untouched greedy 48-tok replies (chat50, KD fresh 100, Dolly-1,024)...", flush=True)
    chat50_reps, chat50_rep_sha, chat50_gen_stats = batch_greedy_generate_mistral(model, cpu["chat50_ids"], 48, 10, dev)
    assert chat50_rep_sha == EXPECTED_M7_CHAT50_SHA, (chat50_rep_sha, EXPECTED_M7_CHAT50_SHA)
    kd_reps, kd_rep_sha, kd_gen_stats = batch_greedy_generate_mistral(model, cpu["kd_fresh_ids"], 48, 20, dev)
    dolly_reps, dolly_rep_sha, dolly_gen_stats = batch_greedy_generate_mistral(model, cpu["dolly_prompt_ids"], 48, 32, dev)
    chat50_full = [p + r for p, r in zip(cpu["chat50_ids"], chat50_reps)]
    chat50_plens = [len(p) for p in cpu["chat50_ids"]]
    kd_full = [p + r for p, r in zip(cpu["kd_fresh_ids"], kd_reps)]
    kd_plens = [len(p) for p in cpu["kd_fresh_ids"]]
    dolly_full = [p + r for p, r in zip(cpu["dolly_prompt_ids"], dolly_reps)]
    dolly_plens = [len(p) for p in cpu["dolly_prompt_ids"]]
    print(
        f"  [GEN OK in {time.time()-tg0:.1f}s] chat50={chat50_rep_sha[:12]} (exact M7-G1!) | "
        f"KD={kd_rep_sha[:12]} (len={kd_gen_stats['mean_reply_len']}) | "
        f"Dolly-1,024={dolly_rep_sha[:12]} (len={dolly_gen_stats['mean_reply_len']})",
        flush=True,
    )

    # ---- BUILD & CACHE NATIVE MISTRAL K-FAC (WT2 + Dolly-1,024 + 14-cell X_struct, MC=2) ----
    kfac_path = ckpt_dir / "kfac_m7_wov7_bigchat_1024.pt"
    tk0 = time.time()
    print("[M7-G2-pilot] Accumulating native Mistral true-Fisher K-FAC (WT2 + Dolly-1,024 + 14 X_struct, MC=2)...", flush=True)
    gen_kf = torch.Generator(device=dev).manual_seed(SEED_M7_KFAC_MC)

    def _sel_wt2(_st: int, b_seqs: list[list[int]]) -> tuple[list[int], list[int]]:
        sb, sp = [], []
        for j, s in enumerate(b_seqs):
            pts = sorted(set(np.linspace(4, len(s) - 2, y2g_mod.tb_mod.WT2_FISHER_POS_PER, dtype=int).tolist()))
            for pt in pts:
                sb.append(j)
                sp.append(int(pt))
        return sb, sp

    # Length-sort dolly_full alongside dolly_plens + use batch_size=4 (wt2/dolly) & 8 (xs) for >6 GiB VRAM headroom!
    dolly_order = sorted(range(len(dolly_full)), key=lambda i: len(dolly_full[i]))
    dolly_full_sorted = [dolly_full[i] for i in dolly_order]
    dolly_plens_sorted = [dolly_plens[i] for i in dolly_order]

    def _sel_dolly_sorted(st: int, b_seqs: list[list[int]]) -> tuple[list[int], list[int]]:
        sb, sp = [], []
        for j, s in enumerate(b_seqs):
            pl = dolly_plens_sorted[st + j]
            lo, hi_p = max(1, pl - 1), len(s) - 2
            if hi_p >= lo:
                k_take = min(w3_mod.CHAT_W3_POS_PER, hi_p - lo + 1)
                pts = sorted(set(np.linspace(lo, hi_p, k_take, dtype=int).tolist()))
                for pt in pts:
                    sb.append(j)
                    sp.append(int(pt))
        return sb, sp

    def _sel_xstruct(_st: int, b_seqs: list[list[int]]) -> tuple[list[int], list[int]]:
        return list(range(len(b_seqs))), [len(s) - 1 for s in b_seqs]

    torch.cuda.reset_peak_memory_stats(dev)
    A_wt2, G_wt2, pos_wt2, dr_wt2 = accumulate_mistral_kfac_part(
        lm, W_lm, cpu["wt2_fisher_chunks"], _sel_wt2, M7_WOV7_HEADS, M7_WOV7_LAYERS, START_LAYER_M7, KFAC_MC_SAMPLES, gen_kf, dev, batch_size=4
    )
    A_xs, G_xs, pos_xs, dr_xs = accumulate_mistral_kfac_part(
        lm, W_lm, cpu["xs_ids"], _sel_xstruct, M7_WOV7_HEADS, M7_WOV7_LAYERS, START_LAYER_M7, KFAC_MC_SAMPLES, gen_kf, dev, batch_size=8
    )
    A_ch, G_ch, pos_ch, dr_ch = accumulate_mistral_kfac_part(
        lm, W_lm, dolly_full_sorted, _sel_dolly_sorted, M7_WOV7_HEADS, M7_WOV7_LAYERS, START_LAYER_M7, KFAC_MC_SAMPLES, gen_kf, dev, batch_size=4
    )
    kfac_peak_vram_gb = round(float(torch.cuda.max_memory_allocated(dev) / (1024.0**3)), 2)
    assert pos_wt2 == 1024 and pos_xs == 1120 and pos_ch >= 10000, (pos_wt2, pos_xs, pos_ch)

    A_parts_f64 = {"wt2": A_wt2, "chat": A_ch, "xstruct": A_xs}
    G_parts_f64 = {"wt2": G_wt2, "chat": G_ch, "xstruct": G_xs}
    A_mix_f64 = {
        li: 0.5 * (sum(KFAC_PART_WEIGHTS[p] * A_parts_f64[p][li] for p in KFAC_PARTS) + sum(KFAC_PART_WEIGHTS[p] * A_parts_f64[p][li] for p in KFAC_PARTS).t())
        for li in M7_WOV7_LAYERS
    }
    G_mix_f64 = {
        lh: 0.5 * (sum(KFAC_PART_WEIGHTS[p] * G_parts_f64[p][lh] for p in KFAC_PARTS) + sum(KFAC_PART_WEIGHTS[p] * G_parts_f64[p][lh] for p in KFAC_PARTS).t())
        for lh in M7_WOV7_HEADS
    }

    # Guard #2: Per-head curvature norms & fixed unit-norm step-0 probe penalty (L30H26 vs 6 mid heads!)
    rng_pr = np.random.default_rng(SEED_M7_PROBE)
    probe_dq_f32: dict[tuple[int, int], Any] = {}
    for lh in M7_WOV7_HEADS:
        z = rng_pr.standard_normal((hd, m7g1.MISTRAL_HIDDEN_SIZE))
        z = z / np.linalg.norm(z) / math.sqrt(float(len(M7_WOV7_HEADS)))
        probe_dq_f32[lh] = torch.tensor(z, dtype=torch.float32)

    A_mix_cpu_f32 = {li: A_mix_f64[li].to(torch.float32) for li in M7_WOV7_LAYERS}
    G_mix_cpu_f32 = {lh: G_mix_f64[lh].to(torch.float32) for lh in M7_WOV7_HEADS}
    A_parts_cpu_f32 = {p: {li: A_parts_f64[p][li].to(torch.float32) for li in M7_WOV7_LAYERS} for p in KFAC_PARTS}
    G_parts_cpu_f32 = {p: {lh: G_parts_f64[p][lh].to(torch.float32) for lh in M7_WOV7_HEADS} for p in KFAC_PARTS}

    probe_audit = eval_kfac_breakdown(probe_dq_f32, A_mix_cpu_f32, G_mix_cpu_f32, A_parts_cpu_f32, G_parts_cpu_f32, M7_WOV7_HEADS)
    curv_norms: dict[str, Any] = {"A_trace_by_layer": {}, "G_trace_by_head": {}, "psd_min_eig_G": {}}
    for li in M7_WOV7_LAYERS:
        curv_norms["A_trace_by_layer"][f"L{li}"] = {
            p: round(float(torch.trace(A_parts_f64[p][li]).item()), 4) for p in KFAC_PARTS
        } | {"mix": round(float(torch.trace(A_mix_f64[li]).item()), 4)}
    for (li, hi) in M7_WOV7_HEADS:
        hn = f"L{li}H{hi}"
        curv_norms["G_trace_by_head"][hn] = {
            p: float(f"{float(torch.trace(G_parts_f64[p][(li, hi)]).item()):.6e}") for p in KFAC_PARTS
        } | {"mix": float(f"{float(torch.trace(G_mix_f64[(li, hi)]).item()):.6e}")}
        ev = torch.linalg.eigvalsh(G_mix_f64[(li, hi)])
        curv_norms["psd_min_eig_G"][hn] = float(f"{float(ev.min().item()):.4e}")
        assert float(ev.min().item()) >= -1e-10

    kfac_sec = round(time.time() - tk0, 2)
    kfac_meta = {
        "schema": "m7_g2_pilot_kfac_v1",
        "model_id": m7g1.MODEL_ID_MISTRAL,
        "model_revision": m7g1.EXPECTED_REV_MISTRAL,
        "heads": [f"L{l}H{h}" for l, h in M7_WOV7_HEADS],
        "layers": list(M7_WOV7_LAYERS),
        "weights": KFAC_PART_WEIGHTS,
        "pos_counts": {"wt2": pos_wt2, "chat": pos_ch, "xstruct": pos_xs},
        "draw_counts": {"wt2": dr_wt2, "chat": dr_ch, "xstruct": dr_xs},
        "mc_samples": KFAC_MC_SAMPLES,
        "kfac_mc_seed": SEED_M7_KFAC_MC,
        "dolly_replies_sha256": dolly_rep_sha,
        "curv_norms": curv_norms,
        "unit_probe_audit": probe_audit,
        "kfac_peak_vram_gb": kfac_peak_vram_gb,
        "accum_sec": kfac_sec,
    }
    old_s2.atomic_torch_save(
        kfac_path,
        {
            "A_mix": A_mix_cpu_f32,
            "G_mix": G_mix_cpu_f32,
            "A_parts": A_parts_cpu_f32,
            "G_parts": G_parts_cpu_f32,
            "heads": [[l, h] for l, h in M7_WOV7_HEADS],
            "layers": list(M7_WOV7_LAYERS),
            "meta_json": json.dumps(kfac_meta, allow_nan=False),
        },
    )
    kfac_sha = old_s2.sha256_file(kfac_path)
    del A_wt2, G_wt2, A_xs, G_xs, A_ch, G_ch, A_parts_f64, G_parts_f64, A_mix_f64, G_mix_f64, dolly_full, dolly_full_sorted, dolly_reps
    gc.collect()
    torch.cuda.empty_cache()
    print(
        f"  [K-FAC OK in {kfac_sec:.1f}s] sha={kfac_sha[:12]} | pos(wt2/chat/xs)={pos_wt2}/{pos_ch}/{pos_xs} | "
        f"unit_probe mix={probe_audit['fpen_mixed_total']:.3e} L30H26={probe_audit['per_head_fpen_mixed']['L30H26']:.3e} "
        f"L19H9={probe_audit['per_head_fpen_mixed']['L19H9']:.3e}",
        flush=True,
    )

    # ---- UNTOUCHED BF16 BASELINE EVAL (before training) ----
    print("[M7-G2-pilot] Evaluating untouched Mistral baseline on eval suite...", flush=True)
    eval_untouched = eval_bf16_checkpoint_full(
        model, lm, W_lm, cpu["records"], pri_eval_idxs, raw_eval_idxs,
        cpu["wt2_eval_raw"], cpu["wt2_eval_bos"], cpu["chat50_ids"], chat50_reps, tok_info, dev,
    )
    assert eval_untouched["bf16_greedy_chat50"]["n_identical_of_50"] == 50

    # ---- TRAIN 1-SEED CALIBRATION PILOT (s101, 1,000 steps, M7_WOV7, L0..L17 no_grad + L18..L31 checkpointed!) ----
    print(f"[M7-G2-pilot] Training s{PILOT_SEED} on M7_WOV7 ({EXPECTED_M7_WOV7_PARAMS:,} params, mu={PILOT_MU}, lr={PILOT_LR}, {PILOT_STEPS} steps)...", flush=True)
    A_mix_gpu = {li: A_mix_cpu_f32[li].to(dev) for li in M7_WOV7_LAYERS}
    G_mix_gpu = {lh: G_mix_cpu_f32[lh].to(dev) for lh in M7_WOV7_HEADS}

    tr_ids = cpu["tr_ids"]
    tr_ans = cpu["tr_ans"]
    n_tr = len(tr_ids)
    torch.manual_seed(SEED_M7_TRAIN_S101)
    rng = np.random.default_rng(SEED_M7_TRAIN_S101)
    lk_perm = rng.permutation(n_tr)
    lk_ptr = 0

    train_hist: list[dict[str, Any]] = []
    dq_step500: dict[tuple[int, int], Any] = {}
    dq_step1000: dict[tuple[int, int], Any] = {}
    t_tr0 = time.time()
    torch.cuda.reset_peak_memory_stats(dev)

    with sparse_mistral_qrow_patch(lm, M7_WOV7_HEADS, dev) as sp:
        assert sum(int(p.numel()) for p in sp["params"]) == EXPECTED_M7_WOV7_PARAMS

        # Live parity check 1: step-0 zero-delta invariance
        h_p0, cos0, sin0, ok0, lp0 = _mistral_prefix_to_layer(lm, tr_ids[:2], START_LAYER_M7, dev)
        with torch.inference_mode():
            sp["enabled"] = False
            o0 = _mistral_forward_from_layer(lm, h_p0, cos0, sin0, ok0, START_LAYER_M7, use_checkpoint=False)
            sp["enabled"] = True
            o1 = _mistral_forward_from_layer(lm, h_p0, cos0, sin0, ok0, START_LAYER_M7, use_checkpoint=False)
            assert float((o1 - o0).abs().max().item()) == 0.0

        # Live parity check 2: checkpointed vs uncheckpointed gradient exactness!
        ans0 = torch.tensor(tr_ans[:2], dtype=torch.long, device=dev)
        o_nc = _mistral_forward_from_layer(lm, h_p0, cos0, sin0, ok0, START_LAYER_M7, use_checkpoint=False)
        l_nc = F.cross_entropy(F.linear(o_nc[torch.arange(2, device=dev), lp0, :].to(W_lm.dtype), W_lm).float(), ans0)
        g_nc = torch.autograd.grad(l_nc, sp["params"])
        o_ck = _mistral_forward_from_layer(lm, h_p0, cos0, sin0, ok0, START_LAYER_M7, use_checkpoint=True)
        l_ck = F.cross_entropy(F.linear(o_ck[torch.arange(2, device=dev), lp0, :].to(W_lm.dtype), W_lm).float(), ans0)
        g_ck = torch.autograd.grad(l_ck, sp["params"])
        max_gdiff = max(float((a - b).abs().max().item()) for a, b in zip(g_nc, g_ck))
        assert all(float(g.abs().max().item()) > 0.0 for g in g_ck), "Zero gradient under checkpoint!"
        assert max_gdiff <= 1e-4, f"Gradient checkpointing mismatch: {max_gdiff}"
        print(f"  [Pre-train Parity OK] zero_delta_diff=0.0 | grad_ckpt_vs_nockpt_max_diff={max_gdiff:.2e}", flush=True)
        del h_p0, cos0, sin0, ok0, lp0, o0, o1, ans0, o_nc, l_nc, g_nc, o_ck, l_ck, g_ck

        opt = torch.optim.AdamW(sp["params"], lr=PILOT_LR, weight_decay=PILOT_WEIGHT_DECAY)
        for step in range(1, PILOT_STEPS + 1):
            cur_lr = cosine_lr(step, PILOT_STEPS)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            s_ce = 0.0
            for _ga in range(PILOT_GRAD_ACCUM):
                if lk_ptr + PILOT_LOOKUP_MB > n_tr:
                    lk_perm = rng.permutation(n_tr)
                    lk_ptr = 0
                bi = lk_perm[lk_ptr : lk_ptr + PILOT_LOOKUP_MB].tolist()
                lk_ptr += PILOT_LOOKUP_MB
                seqs_b = [tr_ids[g] for g in bi]
                ans_b = torch.tensor([tr_ans[g] for g in bi], dtype=torch.long, device=dev)
                h_pref, cos_b, sin_b, ok_b, lp_b = _mistral_prefix_to_layer(lm, seqs_b, START_LAYER_M7, dev)
                h_out = _mistral_forward_from_layer(lm, h_pref, cos_b, sin_b, ok_b, START_LAYER_M7, use_checkpoint=True)
                hr = h_out[torch.arange(PILOT_LOOKUP_MB, device=dev), lp_b, :]
                lg = F.linear(hr.to(W_lm.dtype), W_lm).float()
                l_ce = F.cross_entropy(lg, ans_b)
                s_ce += float(l_ce.item()) / float(PILOT_GRAD_ACCUM)
                (l_ce / float(PILOT_GRAD_ACCUM)).backward()
                del h_pref, cos_b, sin_b, ok_b, lp_b, h_out, hr, lg, l_ce, ans_b

            fpen = torch.zeros((), dtype=torch.float32, device=dev)
            for lh in M7_WOV7_HEADS:
                fpen = fpen + kfac_quad_penalty(sp["dq"][lh], G_mix_gpu[lh], A_mix_gpu[lh[0]])
            fpen_pre = float(fpen.item())
            (PILOT_MU * fpen).backward()
            del fpen

            gnorm = float(torch.nn.utils.clip_grad_norm_(sp["params"], PILOT_GRAD_CLIP).item())
            assert math.isfinite(s_ce) and math.isfinite(fpen_pre) and math.isfinite(gnorm)
            opt.step()

            if step in PILOT_LOG_STEPS:
                dq_cur_cpu = {lh: sp["dq"][lh].detach().to(torch.float32).cpu().clone() for lh in M7_WOV7_HEADS}
                bd = eval_kfac_breakdown(dq_cur_cpu, A_mix_cpu_f32, G_mix_cpu_f32, A_parts_cpu_f32, G_parts_cpu_f32, M7_WOV7_HEADS)
                row_h = {
                    "step": step,
                    "lr": round(cur_lr, 7),
                    "loss_ce": round(s_ce, 5),
                    "fpen_pre": float(f"{fpen_pre:.6e}"),
                    "mu_times_fpen_pre": round(PILOT_MU * fpen_pre, 5),
                    "grad_norm": round(gnorm, 4),
                    "breakdown_post": bd,
                }
                train_hist.append(row_h)
                print(
                    f"  [step {step:4d}/{PILOT_STEPS}] lr={cur_lr:.2e} ce={s_ce:.4f} mu*fp={PILOT_MU*fpen_pre:.4f} "
                    f"fp(mix={bd['fpen_mixed_total']:.2e} xs={bd['fpen_by_part_raw']['xstruct']:.2e} "
                    f"wt2={bd['fpen_by_part_raw']['wt2']:.2e} ch={bd['fpen_by_part_raw']['chat']:.2e}) "
                    f"||dQ||={bd['delta_l2']:.3f} L30H26={bd['per_head_l2']['L30H26']:.3f} gnorm={gnorm:.3f}",
                    flush=True,
                )
            if step == PILOT_EARLY_STEP:
                dq_step500 = {lh: sp["dq"][lh].detach().to(torch.float32).cpu().clone() for lh in M7_WOV7_HEADS}
                old_s2.atomic_torch_save(
                    ckpt_dir / "m7_wov7_s101_step500.pt",
                    {"dq": {f"{l}:{h}": v for (l, h), v in dq_step500.items()}, "heads": [[l, h] for l, h in M7_WOV7_HEADS], "step": 500, "seed": PILOT_SEED},
                )
            if step == PILOT_STEPS:
                dq_step1000 = {lh: sp["dq"][lh].detach().to(torch.float32).cpu().clone() for lh in M7_WOV7_HEADS}
                old_s2.atomic_torch_save(
                    ckpt_dir / "m7_wov7_s101_step1000.pt",
                    {"dq": {f"{l}:{h}": v for (l, h), v in dq_step1000.items()}, "heads": [[l, h] for l, h in M7_WOV7_HEADS], "step": 1000, "seed": PILOT_SEED},
                )

    train_peak_vram_gb = round(float(torch.cuda.max_memory_allocated(dev) / (1024.0**3)), 2)
    train_sec = round(time.time() - t_tr0, 2)
    del sp, opt, A_mix_gpu, G_mix_gpu
    gc.collect()
    torch.cuda.empty_cache()
    print(f"  [Train OK in {train_sec:.1f}s] peak_train_vram={train_peak_vram_gb:.2f} GB", flush=True)

    # ---- PHASE A (bf16): EVALUATE @500, @1000, AND FROZEN ZERO_dQ_L30H26 ABLATIONS ----
    def _zero_l30h26(dq_in: dict[tuple[int, int], Any]) -> dict[tuple[int, int], Any]:
        return {lh: (torch.zeros_like(v) if lh == (30, 26) else v.clone()) for lh, v in dq_in.items()}

    arms_dq: dict[str, dict[tuple[int, int], Any]] = {
        "M7_WOV7_step500": dq_step500,
        "M7_WOV7_step1000": dq_step1000,
        "ZERO_dQ_L30H26_step500": _zero_l30h26(dq_step500),
        "ZERO_dQ_L30H26_step1000": _zero_l30h26(dq_step1000),
    }

    bf16_evals: dict[str, Any] = {"UNTOUCHED": eval_untouched}
    for aname, dq_map in arms_dq.items():
        te0 = time.time()
        apply_or_restore_mistral_q_deltas(lm, orig_q_slices, dq_map)
        ev = eval_bf16_checkpoint_full(
            model, lm, W_lm, cpu["records"], pri_eval_idxs, raw_eval_idxs,
            cpu["wt2_eval_raw"], cpu["wt2_eval_bos"], cpu["chat50_ids"], chat50_reps, tok_info, dev,
        )
        bf16_evals[aname] = ev
        kp = ev["key_cells_pri"]
        kr = ev["key_cells_raw"]
        print(
            f"  [Eval {aname:24s} {time.time()-te0:4.1f}s] WEAK8={ev['pri_aggregates']['WEAK8_top1']:.4f} "
            f"(raw={ev['raw_aggregates']['WEAK8_top1']:.4f}) tbl2={ev['pri_aggregates']['table_rows_2_top1']:.4f} "
            f"sv1={kp['scope_V1:py_nocmt']:.4f} | V7={ev['pri_aggregates']['V_ALL_7_top1']:.4f} "
            f"T1={kp['V:T1_table_near']:.4f} T2={kp['V:T2_table_markdown']:.4f} S1={kp['V:S1_scope_shapes']:.4f} "
            f"S3={kp['V:S3_scope_return']:.3f}/{kr['V:S3_scope_return']:.3f} | "
            f"acB={kp['c2:alias_chain:B']:.4f} incA={kp['c2:compute_inc:A']:.4f} eibB={kp['c2:entity_in_box:B']:.4f} | "
            f"id48={ev['bf16_greedy_chat50']['id48_rate']:.3f} wt2={ev['wt2_fp32_nll_raw']:.4f}",
            flush=True,
        )
    # Restore exact untouched weights & verify before moving model to CPU for Phase B fp32 streaming!
    apply_or_restore_mistral_q_deltas(lm, orig_q_slices, None)
    for (li, hi), orig_s in orig_q_slices.items():
        cur_s = lm.layers[li].self_attn.q_proj.weight.detach()[hi * hd : (hi + 1) * hd, :].cpu()
        assert torch.equal(cur_s, orig_s), f"Restore mismatch at L{li}H{hi}"

    # ---- PHASE B (Layer-Streaming Exact IEEE fp32 KL on chat50 & KD fresh, < 3 GB VRAM!) ----
    print("[M7-G2-pilot] Phase B: Moving bf16 model to CPU & streaming exact IEEE fp32 KL on chat50 + KD fresh...", flush=True)
    tf0 = time.time()
    del W_lm
    model.to("cpu")
    lm_cpu = model.model
    W_lm_cpu = model.lm_head.weight.detach().cpu()
    gc.collect()
    torch.cuda.empty_cache()

    ctx_c50 = build_fp32_stream_context(lm_cpu, chat50_full, chat50_plens, START_LAYER_M7, dev, batch_size=10)
    ctx_kd = build_fp32_stream_context(lm_cpu, kd_full, kd_plens, START_LAYER_M7, dev, batch_size=10)

    # Zero-control check: dQ = 0 must give exact 0.0 fp32 KL!
    zc_c50 = eval_fp32_stream_kl(lm_cpu, W_lm_cpu, ctx_c50, None, dev)
    assert zc_c50["kl_full_32"] == 0.0 and zc_c50["tf_id48_identical_rate"] == 1.0, zc_c50

    fp32_kl_results: dict[str, Any] = {"ZERO_CONTROL_chat50": zc_c50}
    for aname, dq_map in arms_dq.items():
        r_c50 = eval_fp32_stream_kl(lm_cpu, W_lm_cpu, ctx_c50, dq_map, dev)
        r_kd = eval_fp32_stream_kl(lm_cpu, W_lm_cpu, ctx_kd, dq_map, dev)
        fp32_kl_results[aname] = {"chat50_fp32": r_c50, "kd_fresh_fp32": r_kd}
        print(
            f"  [fp32 KL {aname:24s}] chat50_kl32={r_c50['kl_full_32']:.3e} (kl48={r_c50['kl_full_48']:.3e}, tf_id48={r_c50['tf_id48_identical_rate']:.3f}) | "
            f"kd_fresh_kl32={r_kd['kl_full_32']:.3e}",
            flush=True,
        )
    fp32_sec = round(time.time() - tf0, 2)

    # Cleanup & verify VRAM < 128 MB
    del model, lm, lm_cpu, W_lm_cpu, ctx_c50, ctx_kd
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    post_vram_mb = round(float(torch.cuda.memory_allocated(dev) / (1024.0 * 1024.0)), 2)
    assert post_vram_mb < 128.0, f"Post-unload VRAM leak: {post_vram_mb} MB"

    elapsed = round(time.time() - t0, 2)
    report: dict[str, Any] = {
        "status": "COMPLETE",
        "schema_version": "item_m7_g2_pilot_v1",
        "experiment": "item_m7_g2_pilot_mistral7b_it_s101_wov7",
        "model_id": m7g1.MODEL_ID_MISTRAL,
        "model_revision": m7g1.EXPECTED_REV_MISTRAL,
        "zero_text_stored": True,
        "allow_tf32": False,
        "gpu_power_cap_watts_verified": pwr_cap,
        "heads_wov7": [f"L{l}H{h}" for l, h in M7_WOV7_HEADS],
        "n_trainable_params": EXPECTED_M7_WOV7_PARAMS,
        "hyperparameters": {
            "seed": PILOT_SEED,
            "rng_seed": SEED_M7_TRAIN_S101,
            "steps": PILOT_STEPS,
            "early_step": PILOT_EARLY_STEP,
            "lr": PILOT_LR,
            "warmup_steps": PILOT_WARMUP,
            "cosine_min_mult": PILOT_COSINE_MIN_MULT,
            "mu_kfac_summed": PILOT_MU,
            "weight_decay": PILOT_WEIGHT_DECAY,
            "grad_accum": PILOT_GRAD_ACCUM,
            "lookup_mb": PILOT_LOOKUP_MB,
            "eff_batch_size": PILOT_GRAD_ACCUM * PILOT_LOOKUP_MB,
            "grad_clip": PILOT_GRAD_CLIP,
            "start_layer_autograd": START_LAYER_M7,
        },
        "guard1_sentencepiece_29473_audit": {
            "cpu_mix_a_summary": cpu["mix_a_audit_summary"],
            "cpu_xstruct_14_cells_checked": cpu["xs_cells_checked"],
            "live_gpu_xstruct_14_p29473": guard1_live,
        },
        "datasets_and_kfac": {
            "tr_ids_sha256": cpu["tr_ids_sha256"],
            "xs_ids_sha256": cpu["xs_ids_sha256"],
            "dolly_audit": cpu["dolly_audit"],
            "chat50_gen_stats": chat50_gen_stats,
            "kd_fresh_gen_stats": kd_gen_stats,
            "dolly_gen_stats": dolly_gen_stats,
            "kfac_file_sha256": kfac_sha,
            "kfac_meta": kfac_meta,
        },
        "training_calibration_s101": {
            "pre_train_zero_delta_diff": 0.0,
            "pre_train_grad_ckpt_max_diff": float(f"{max_gdiff:.4e}"),
            "train_peak_vram_gb": train_peak_vram_gb,
            "train_elapsed_sec": train_sec,
            "step500_ckpt_sha256": old_s2.sha256_file(ckpt_dir / "m7_wov7_s101_step500.pt"),
            "step1000_ckpt_sha256": old_s2.sha256_file(ckpt_dir / "m7_wov7_s101_step1000.pt"),
            "history": train_hist,
        },
        "bf16_evals": bf16_evals,
        "fp32_stream_kl_evals": fp32_kl_results,
        "fp32_stream_elapsed_sec": fp32_sec,
        "option_a_m7_ctrl7_audit": ctrl_audit,
        "post_unload_vram_mb": post_vram_mb,
        "elapsed_sec": elapsed,
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }

    txt = json.dumps(report, indent=2, sort_keys=False, allow_nan=False)
    kv14_mod._assert_no_privacy_leak(txt, "m7_g2_pilot_report_json")
    rep_path.write_text(txt + "\n", encoding="utf-8")
    rep_sha = old_s2.sha256_file(rep_path)
    print(
        f"[M7-G2-pilot] DONE in {elapsed:.1f}s | train_peak_vram={train_peak_vram_gb:.2f} GB | "
        f"post_vram={post_vram_mb:.2f} MB | report={rep_path.name} ({len(txt)} B, sha={rep_sha[:12]})",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Item M7-G2-pilot: Mistral-7B native K-FAC & s101 calibration pilot on M7_WOV7.")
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
