#!/usr/bin/env python3
"""Item Q8-G2: Third-Model-Family Causal Q-Row Repair (Q8_WOV8 vs Matched Same-Layer 5-Bar Q8_CTRL8)
on Qwen/Qwen3-8B-Base (36L all-global GQA, WITH QK-norm, BPE, 0 shared KV, 0 PLE, 0 softcap, BASE).

Completes N = 3 Model-Family Causal Triangulation (Gemma-4-E2B-it + Mistral-7B-Instruct-v0.3 + Qwen3-8B-Base):
  - Tests whether pure directional Q-row editing under QK-norm (q_proj hook BEFORE q_norm!) on ONLY 8
    W_OV-selected Chooser heads (4,194,304 params = 0.0512% of 8.2B) across L28, L29, L32, L33 repairs
    Qwen3-8B-Base's massive single-pass gap (WEAK-8 0.329, table_rows_2 0.053, kv_log_2 0.103, V:T1 0.119,
    V:T2 0.075, V:S1 0.100) while preserving stay-out cells, WT2, and held-out prose/OASST2 fp32 KL —
    and directly defeats matched same-layer 5-bar quiet control Q8_CTRL8 on the EXACT same 4 layers!
  - Exact same 9,600 varied-surface Mix A prompts (rendered natively in RAW BPE, 100% concat parity),
    exact same 14 X_struct cells (RAW), disjoint WT2 Fisher chunks (offset 20,000), and exact W3/Y2-G
    1,024 curated Dolly prompts (RAW, Qwen3-8B-Base own 48-token greedy continuations, 16 evenly spaced
    positions across 0..47) in one shared 16-head K-FAC pass (start_layer = 28 -> ONLY 8 layers L28..L35!).
  - Configurable --lr (default 1.5e-4), --mu (default 2000.0), and --seeds (default 101; supports 101 102 103
    with exact seed-paired opt_a.paired_item_bootstrap_diff & token-weighted opt_a.paired_prompt_kl_bootstrap).

Safety invariants:
  - 300 W GPU cap, TF32=False, zero_text_stored=True, 0 paper/ edits, privacy-clean JSON (no hostnames).
  - Exact 0.0 zero-delta & grad-ckpt parity; exact 0.000e+00 Phase B IEEE fp32 ZERO_CONTROL parity
    (including exact fp32 q_norm & k_norm + EOS-predicting reply positions!); <128 MB residual VRAM check;
    allow_nan=False.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import json
import math
import os
import platform
import sys
import tempfile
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
import run_exploratory_mistral7b_it_item_m7_g2_3seed_option_a_cuda as opt_a  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g2_pilot_lr15_cuda as m7lr15  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g2_pilot_s101_wov7_cuda as m7p  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_lora_r8_qrow_cuda as m7lora  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_s3_bal_5050_cuda as m7bal  # noqa: E402
import run_exploratory_qwen3_8b_base_item_q8_g1_census_wov_cuda as q8g1  # noqa: E402


# ---------------------------------------------------------------------------
# Pinned Constants & Verified Q8_WOV8 vs Matched Same-Layer 5-Bar Q8_CTRL8
# ---------------------------------------------------------------------------
Q8_WOV8_HEADS: tuple[tuple[int, int], ...] = (
    (28, 16), (29, 15), (29, 6), (29, 17), (32, 10), (33, 22), (33, 28), (33, 8),
)
Q8_CTRL8_HEADS: tuple[tuple[int, int], ...] = (
    (28, 28), (29, 24), (29, 25), (29, 26), (32, 13), (33, 1), (33, 25), (33, 3),
)
assert len(Q8_WOV8_HEADS) == 8 and len(Q8_CTRL8_HEADS) == 8
assert set(Q8_WOV8_HEADS).isdisjoint(set(Q8_CTRL8_HEADS))
assert sorted(l for l, _ in Q8_WOV8_HEADS) == sorted(l for l, _ in Q8_CTRL8_HEADS)

Q8_ALL16_HEADS: tuple[tuple[int, int], ...] = Q8_WOV8_HEADS + Q8_CTRL8_HEADS
Q8_TOUCHED_LAYERS: tuple[int, ...] = (28, 29, 32, 33)
START_LAYER_Q8 = 28  # Backprop & fp32 streaming touch ONLY 8 layers L28..L35!
EXPECTED_Q8_ARM_PARAMS = 8 * q8g1.Q8_HEAD_DIM * q8g1.Q8_HIDDEN_SIZE  # 4,194,304 (0.0512% of 8.2B)

TRAIN_RNG_BY_SEED: dict[int, int] = {101: 20263031, 102: 20263032, 103: 20263033}
SEED_Q8_KFAC_MC = 20263034
SEED_Q8_PROBE = 20263035
BOOT_SEED_Q8_G2 = 20263039

DEFAULT_LR = m7lr15.LR15_PEAK  # 1.5e-4
DEFAULT_MU = m7lr15.LR15_MU  # 2000.0
DEFAULT_STEPS = m7lr15.LR15_STEPS  # 1000
EARLY_STEP = m7lr15.LR15_EARLY_STEP  # 500
WARMUP_STEPS = m7lr15.LR15_WARMUP  # 30
COSINE_MIN_MULT = m7lr15.LR15_COSINE_MIN_MULT  # 0.1
KFAC_MC_SAMPLES = m7p.KFAC_MC_SAMPLES  # 2
KFAC_PARTS = m7p.KFAC_PARTS  # ("wt2", "chat", "xstruct")
KFAC_PART_WEIGHTS = m7p.KFAC_PART_WEIGHTS
DOLLY_KFAC_MAX_NEW = int(w3_mod.CHAT_W3_MAX_NEW)  # 48 (matches Gemma W3/Y2-G & Mistral M7-G2!)
DOLLY_KFAC_POS_PER = int(w3_mod.CHAT_W3_POS_PER)  # 16 evenly spaced across 0..47!

# Exact cross-family 51 cells from m7p.EVAL_PRI_CELLS (8 s3a + 6 scope + 7 Item V + ALL 30 c2: stay-out cells!)
EVAL_RAW_CELLS: tuple[str, ...] = tuple(m7p.EVAL_PRI_CELLS)
COST_CELLS_30: tuple[str, ...] = tuple(c for c in EVAL_RAW_CELLS if c.startswith("c2:"))
assert len(COST_CELLS_30) == 30


def format_mu_tag(mu_kfac: float) -> str:
    if abs(mu_kfac - round(mu_kfac)) < 1e-6:
        return f"mu{int(round(mu_kfac))}"
    return f"mu{mu_kfac:.2e}".replace("+", "").replace("-", "m").replace(".", "p")


def default_ckpt_dir(lr_peak: float, mu_kfac: float) -> Path:
    lr_tag = m7lora.format_lr_tag(lr_peak)
    mu_tag = format_mu_tag(mu_kfac)
    return Path.home() / "systemone" / "saved_livesync_ckpts" / f"qwen3_8b_base_item_q8_g2_{lr_tag}_{mu_tag}"


def kfac_cache_path() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts" / "qwen3_8b_base_item_q8_g2_shared" / "kfac_q8_all16_bigdolly_1024_gen48.pt"


def default_report_path(seeds: tuple[int, ...], lr_peak: float, mu_kfac: float) -> Path:
    s_tag = f"{len(seeds)}seed" if len(seeds) > 1 else f"s{seeds[0]}"
    lr_tag = m7lora.format_lr_tag(lr_peak)
    mu_tag = format_mu_tag(mu_kfac)
    return (
        SCRIPT_DIR.parent
        / "v4_reasoning_unlock"
        / f"exploratory_qwen3_8b_base_item_q8_g2_{s_tag}_{lr_tag}_{mu_tag}_report.json"
    )


# ---------------------------------------------------------------------------
# Native RAW Base-Model Dataset Builder (Zero Text Retained)
# ---------------------------------------------------------------------------
def _fmt_q8_raw_qa(req: str) -> str:
    return f"Question: {req.strip()}\nAnswer:"


def build_dolly_1024_qwen_raw_prompts(
    qtok: Any,
    gtok: Any,
    forbid_raw_sets: dict[str, list[str]],
    forbid_gemma_ids: dict[str, list[list[int]]],
    mix_a_raw: list[str],
) -> tuple[list[list[int]], dict[str, Any]]:
    """Select the exact same 1,024 curated Dolly prompts as W3/Y2-G/M7-G2 and render in native RAW QA BPE."""
    import pyarrow.parquet as pq

    dolly_p = w3_mod.default_dolly_path()
    assert dolly_p.is_file(), f"Missing curated Dolly parquet: {dolly_p}"

    # 1. Verify exact W3/Y2-G/M7-G2 row selection SHA via gtok
    dolly_g_ids, dolly_audit = w3_mod.build_dolly_w3_chat_pool_and_audit(
        gtok, dolly_p, forbid_raw_sets, forbid_gemma_ids,
        n_per_cat=w3_mod.N_CHAT_PER_CAT, seed=w3_mod.SEED_W3_DOLLY_PICK,
    )
    assert dolly_audit["prompt_ids_sha256"] == w3s_mod.EXPECTED_W3_DOLLY_PROMPT_IDS_SHA
    assert dolly_audit["selected_row_indices_sha256"] == w3s_mod.EXPECTED_W3_DOLLY_ROW_IDXS_SHA

    # 2. Extract exact 1,024 user texts with identical filter + RNG + final shuffle (matching m7p:299-363!)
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

    # 3. Verify zero overlap vs Mix A 9,600 prompts and encode in native RAW QA BPE
    mix_norm = {w3_mod._norm_ws(t) for t in mix_a_raw}
    mix_g12: set[tuple[str, ...]] = set()
    for t in mix_a_raw:
        mix_g12 |= w3_mod._grams12(t)
    q_prompt_ids: list[list[int]] = []
    for utxt in selected_users:
        assert w3_mod._norm_ws(utxt) not in mix_norm
        assert len(w3_mod._grams12(utxt) & mix_g12) == 0
        ids = [int(x) for x in qtok.encode(_fmt_q8_raw_qa(utxt), add_special_tokens=False)]
        if len(ids) > 256:
            ids = ids[:256]
        q_prompt_ids.append(ids)
    assert len(q_prompt_ids) == 1024

    out_audit = {
        "source_file_sha256": dolly_audit["source_file_sha256"],
        "selected_row_indices_sha256": dolly_audit["selected_row_indices_sha256"],
        "n_prompts": 1024,
        "qwen_raw_prompt_ids_sha256": v0935.sha256_id_lists(q_prompt_ids),
        "zero_overlap_vs_mix_a_verified": True,
    }
    return q_prompt_ids, out_audit


def build_all_q8_cpu_inputs(qtok: Any, tok_info: dict[str, Any]) -> dict[str, Any]:
    """Build all Qwen3-8B-Base RAW CPU datasets with 100% BPE concat parity & zero train/eval overlap."""
    from transformers import AutoTokenizer

    gtok_snap = (
        Path.home()
        / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots"
        / y2g_mod.EXPECTED_REV_E2B_IT
    )
    gtok = AutoTokenizer.from_pretrained(str(gtok_snap), local_files_only=True)
    q06_tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)

    # 1. Exact Q8-G1 eval records (12,000 RAW items)
    records, slice_indices, _, eval_meta = q8g1.build_all_qwen8b_census_records(qtok, tok_info)
    for c in EVAL_RAW_CELLS:
        assert c in slice_indices and len(slice_indices[c]) == 160, (c, c in slice_indices)

    # 2. Exact Y2-G Mix A raw prompts (9,600) + 14-cell X_struct raw prompts (1,120)
    v_items = abv_mod.generate_item_v_dataset(abv_mod.SEED_V_GEN, abv_mod.N_PER_CELL)
    g_recs, _, _, _ = g2s1_mod.build_g1_eval_records(gtok)
    eval_raw = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in g_recs]
    mix = v0935.build_training_mixes(q06_tok, gtok, eval_raw)
    assert v0935.sha256_id_lists(mix["broad_ids"]) == y2g_mod.iw_mod.EXPECTED_BROAD_MIX_SHA
    g_d10 = [int(x) for x in mix["d10_tids"]]
    broad_raw = [gtok.decode(x[1:], skip_special_tokens=False) for x in mix["broad_ids"]]

    xs_raw_prompts, xs_tags, xs_ans_strs = m7p.build_xstruct_14_raw_prompts(set(eval_raw), n_per=80)
    xs_g_ids = [g1_mod.encode_primary(gtok, p) for p in xs_raw_prompts]
    assert v0935.sha256_id_lists(xs_g_ids) == y2g_mod.iw_mod.EXPECTED_XSTRUCT_FULL_SHA
    xs_g_dec = [gtok.decode(x[1:], skip_special_tokens=False) for x in xs_g_ids]

    w_ids, w_ans, w_repl, w_audit = y2g_mod.iw_mod.build_item_w_training_mix(
        mix["broad_items"], mix["broad_ids"], [int(x) for x in mix["broad_ans"]],
        g_d10, gtok, eval_raw, xs_g_dec, v_items, y2g_mod.w2_mod.SEED_W_GEN_REUSED,
    )
    assert w_audit["w_ids_sha256"] == y2g_mod.w2_mod.EXPECTED_W_MIX_IDS_SHA
    varied_w_raw = [gtok.decode(x[1:], skip_special_tokens=False) for x in w_ids]

    _, mix_g_ans, mix_raw, _ = y2g_mod.build_item_y2g_mix_a(
        mix["broad_items"], mix["broad_ids"], [int(x) for x in mix["broad_ans"]],
        g_d10, gtok, eval_raw, xs_g_dec, v_items,
        w_ids, w_ans, w_repl, w_audit, y2g_mod.SEED_Y2G_MIX_A_SCOPE,
    )
    assert len(mix_raw) == 9600

    sp_tid = int(tok_info["space_220_tid"])
    tr_ids: list[list[int]] = []
    tr_ans: list[int] = []
    for i in range(9600):
        rp = str(mix_raw[i])
        ans_s = gtok.decode([int(mix_g_ans[i])], skip_special_tokens=False)
        base_ids = [int(x) for x in qtok.encode(rp, add_special_tokens=False)]
        c_ids = [int(x) for x in qtok.encode(rp + ans_s, add_special_tokens=False)]
        assert len(c_ids) == len(base_ids) + 1 and c_ids[:-1] == base_ids, f"Mix A BPE parity fail i={i} ans={ans_s!r}"
        ans_tid = int(c_ids[-1])
        assert ans_tid != sp_tid, f"Space token target on Mix A i={i}!"
        tr_ids.append(base_ids)
        tr_ans.append(ans_tid)

    eval_seq_set = {tuple(r["ids_raw"]) for r in records}
    tr_seq_set = {tuple(s) for s in tr_ids}
    assert len(eval_seq_set & tr_seq_set) == 0, f"Train/eval overlap: {len(eval_seq_set & tr_seq_set)}"

    xs_q_ids: list[list[int]] = []
    xs_q_ans: list[int] = []
    xs_counts: dict[str, int] = {}
    for i, (rp, tag, ans_s) in enumerate(zip(xs_raw_prompts, xs_tags, xs_ans_strs)):
        base_ids = [int(x) for x in qtok.encode(rp, add_special_tokens=False)]
        c_ids = [int(x) for x in qtok.encode(rp + ans_s, add_special_tokens=False)]
        assert len(c_ids) == len(base_ids) + 1 and c_ids[:-1] == base_ids, f"X_struct BPE parity fail {tag} i={i} ans={ans_s!r}"
        ans_tid = int(c_ids[-1])
        assert ans_tid != sp_tid, f"Space token target on X_struct {tag}!"
        xs_q_ids.append(base_ids)
        xs_q_ans.append(ans_tid)
        xs_counts[tag] = xs_counts.get(tag, 0) + 1
    assert len(xs_counts) == 14 and all(v == 80 for v in xs_counts.values())

    # 3. WT2 eval (0..16,384) & strictly disjoint WT2 Fisher chunks (offset 20,000, 64 x 256; matches Gemma/Mistral join!)
    wt2_lines = json.loads((gp_mod.default_data_dir() / "wikitext2_raw_test.json").read_text(encoding="utf-8"))
    wt2_all_ids = [int(x) for x in qtok.encode("\n\n".join(x for x in wt2_lines if str(x).strip()), add_special_tokens=False)]
    tb = y2g_mod.tb_mod
    eval_end = gp_mod.WT2_SEQ_LEN * gp_mod.WT2_MAX_CHUNKS
    assert tb.WT2_FISHER_START > eval_end
    assert tb.WT2_FISHER_START + tb.WT2_FISHER_N * tb.WT2_CHUNK_LEN <= len(wt2_all_ids)
    wt2_eval_raw = [wt2_all_ids[i : i + gp_mod.WT2_SEQ_LEN] for i in range(0, eval_end, gp_mod.WT2_SEQ_LEN)]
    wt2_fisher_chunks = [
        wt2_all_ids[tb.WT2_FISHER_START + i * tb.WT2_CHUNK_LEN : tb.WT2_FISHER_START + (i + 1) * tb.WT2_CHUNK_LEN]
        for i in range(tb.WT2_FISHER_N)
    ]
    assert len(wt2_eval_raw) == 32 and len(wt2_fisher_chunks) == 64

    # 4. Held-out prose50, kd_fresh_100, & Disjoint Curated Dolly-1,024 (exact W3 row selection!)
    chat50_p = v0935.default_chat50_path()
    assert old_s2.sha256_file(chat50_p) == v0935.EXPECTED_CHAT50_SHA
    chat50_reqs = list(json.loads(chat50_p.read_text(encoding="utf-8"))["requests"])
    prose50_ids = [[int(x) for x in qtok.encode(_fmt_q8_raw_qa(req), add_special_tokens=False)] for req in chat50_reqs]

    kd_fresh_p = y2g_mod.kd_mod.default_chat_held_prompts_path()
    kd_raw_txt = [str(json.loads(l)["user"]).strip() for l in kd_fresh_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(kd_raw_txt) == 100
    kd_ids = [[int(x) for x in qtok.encode(_fmt_q8_raw_qa(u), add_special_tokens=False)] for u in kd_raw_txt]

    chat50_g_ids, _ = c50_mod.build_chat50_prompt_ids(gtok)
    wt_g_fish, _, cf_g_prompts, ch_g_prompts, _ = tb.build_disjoint_wt2_and_chat_prompts(q06_tok, gtok, chat50_reqs)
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
    dolly_q_ids, dolly_audit = build_dolly_1024_qwen_raw_prompts(qtok, gtok, forbid_for_dolly, forbid_g_ids, mix_raw)

    d_set = {tuple(s) for s in dolly_q_ids}
    assert len(d_set & {tuple(s) for s in prose50_ids}) == 0
    assert len(d_set & {tuple(s) for s in kd_ids}) == 0
    assert len(d_set & eval_seq_set) == 0

    shas = {
        "tr_raw_9600_sha256": v0935.sha256_id_lists(tr_ids),
        "xs_raw_1120_sha256": v0935.sha256_id_lists(xs_q_ids),
        "wt2_fisher_64_sha256": v0935.sha256_id_lists(wt2_fisher_chunks),
        "dolly_raw_1024_sha256": dolly_audit["qwen_raw_prompt_ids_sha256"],
        "dolly_row_indices_sha256": dolly_audit["selected_row_indices_sha256"],
        "prose50_raw_sha256": v0935.sha256_id_lists(prose50_ids),
        "kd_fresh_raw_sha256": v0935.sha256_id_lists(kd_ids),
    }

    del gtok, q06_tok, v_items, g_recs, eval_raw, mix, broad_raw, xs_raw_prompts, xs_g_ids, xs_g_dec
    del w_ids, varied_w_raw, mix_raw, wt2_lines, chat50_reqs, kd_raw_txt, forbid_for_dolly, forbid_g_ids

    return {
        "records": records,
        "slice_indices": slice_indices,
        "eval_meta": eval_meta,
        "tr_ids": tr_ids,
        "tr_ans": tr_ans,
        "xs_ids": xs_q_ids,
        "xs_ans": xs_q_ans,
        "xs_tags": xs_tags,
        "wt2_eval_raw": wt2_eval_raw,
        "wt2_fisher_chunks": wt2_fisher_chunks,
        "prose50_ids": prose50_ids,
        "kd_fresh_ids": kd_ids,
        "dolly_ids": dolly_q_ids,
        "shas": shas,
    }


# ---------------------------------------------------------------------------
# Qwen3-8B-Base Prefix/Suffix Split Forward (Boolean ok_4d for Fast SDPA!)
# ---------------------------------------------------------------------------
def _q8_prefix_to_layer(
    lm: Any, seqs: list[list[int]], start_layer: int, dev: Any
) -> tuple[Any, Any, Any, Any, Any]:
    import torch

    B = len(seqs)
    L_max = max(len(s) for s in seqs)
    inp = torch.full((B, L_max), q8g1.Q8_EOS_ID, dtype=torch.long, device=dev)
    att_1d = torch.zeros((B, L_max), dtype=torch.bool, device=dev)
    lps = [len(s) - 1 for s in seqs]
    for j, s in enumerate(seqs):
        lj = len(s)
        inp[j, :lj] = torch.tensor(s, dtype=torch.long)
        att_1d[j, :lj] = True
    lp_t = torch.tensor(lps, dtype=torch.long, device=dev)
    pos_ids = torch.arange(L_max, device=dev).unsqueeze(0)

    q_i = torch.arange(L_max, device=dev)[None, None, :, None]
    k_i = torch.arange(L_max, device=dev)[None, None, None, :]
    ok_4d = (k_i <= q_i) & att_1d[:, None, None, :]  # torch.bool (True = attend), native SDPA!

    with torch.no_grad():
        h = lm.embed_tokens(inp)
        cos, sin = lm.rotary_emb(h, pos_ids)
        for li in range(start_layer):
            h = lm.layers[li](h, attention_mask=ok_4d, position_ids=pos_ids, position_embeddings=(cos, sin), use_cache=False)
            if isinstance(h, tuple):
                h = h[0]
    return h.detach(), cos.detach(), sin.detach(), ok_4d.detach(), lp_t


def _q8_forward_from_layer(
    lm: Any, h: Any, cos: Any, sin: Any, ok_4d: Any, start_layer: int, use_checkpoint: bool = False
) -> Any:
    import torch
    from torch.utils.checkpoint import checkpoint

    pos_ids = torch.arange(h.shape[1], device=h.device).unsqueeze(0)
    for li in range(start_layer, q8g1.Q8_N_LAYERS):
        layer = lm.layers[li]
        if use_checkpoint:
            def _fn(x_in: Any, _layer: Any = layer) -> Any:
                o = _layer(x_in, attention_mask=ok_4d, position_ids=pos_ids, position_embeddings=(cos, sin), use_cache=False)
                return o[0] if isinstance(o, tuple) else o
            h = checkpoint(_fn, h, use_reentrant=False)
        else:
            h = layer(h, attention_mask=ok_4d, position_ids=pos_ids, position_embeddings=(cos, sin), use_cache=False)
            if isinstance(h, tuple):
                h = h[0]
    return lm.norm(h)


def batch_greedy_generate_qwen8b(
    model: Any, prompt_ids_list: list[list[int]], max_new_tokens: int, batch_size: int, dev: Any
) -> tuple[list[list[int]], str]:
    import torch

    N = len(prompt_ids_list)
    replies: list[list[int]] = [[] for _ in range(N)]
    order = sorted(range(N), key=lambda i: len(prompt_ids_list[i]))
    pad_id = q8g1.Q8_EOS_ID
    with torch.inference_mode():
        for st in range(0, N, batch_size):
            b_ix = order[st : st + batch_size]
            B = len(b_ix)
            seqs = [prompt_ids_list[i] for i in b_ix]
            L_max = max(len(s) for s in seqs)
            inp = torch.full((B, L_max), pad_id, dtype=torch.long, device=dev)
            att = torch.zeros((B, L_max), dtype=torch.long, device=dev)
            for j, s in enumerate(seqs):
                lj = len(s)
                inp[j, L_max - lj :] = torch.tensor(s, dtype=torch.long)
                att[j, L_max - lj :] = 1
            gen = model.generate(
                input_ids=inp,
                attention_mask=att,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_id,
                eos_token_id=pad_id,
            )
            new_toks = gen[:, L_max:].cpu().tolist()
            for j, idx in enumerate(b_ix):
                toks = []
                for t in new_toks[j]:
                    ti = int(t)
                    if ti == pad_id:
                        break
                    toks.append(ti)
                replies[idx] = toks
            del inp, att, gen
    return replies, v0935.sha256_id_lists(replies)


# ---------------------------------------------------------------------------
# True-Fisher K-FAC Accumulation on Qwen3-8B-Base (All 16 Heads, L28..35 ONLY!)
# ---------------------------------------------------------------------------
def accumulate_q8_kfac_part(
    lm: Any, W_lm: Any, seqs: list[list[int]], sel_positions_fn: Any,
    heads: tuple[tuple[int, int], ...], layers: tuple[int, ...],
    start_layer: int, mc_samples: int, gen: Any, dev: Any, batch_size: int = 8,
) -> tuple[dict[int, Any], dict[tuple[int, int], Any], int, int]:
    import torch
    import torch.nn.functional as F

    D = q8g1.Q8_HIDDEN_SIZE
    hd = q8g1.Q8_HEAD_DIM
    n_q = q8g1.Q8_N_Q_HEADS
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
        h_pref, cos, sin, ok_4d, _ = _q8_prefix_to_layer(lm, b_seqs, start_layer, dev)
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
                h_out = _q8_forward_from_layer(lm, h_pref, cos, sin, ok_4d, start_layer, use_checkpoint=False)
                hr = h_out[sb_t, sp_t, :]
                lg = F.linear(hr.to(W_lm.dtype), W_lm).float()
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


def build_or_load_q8_all16_kfac(
    model: Any, cpu: dict[str, Any], dev: Any
) -> tuple[dict[int, Any], dict[tuple[int, int], Any], dict[str, dict[int, Any]], dict[str, dict[tuple[int, int], Any]], dict[str, Any], str]:
    import torch

    cp = kfac_cache_path()
    cp.parent.mkdir(parents=True, exist_ok=True)
    if cp.is_file():
        pl = torch.load(cp, map_location="cpu", weights_only=False)
        assert pl.get("model_revision") == q8g1.EXPECTED_REV_QWEN8B
        assert pl.get("xs_sha256") == cpu["shas"]["xs_raw_1120_sha256"]
        assert pl.get("wt2_sha256") == cpu["shas"]["wt2_fisher_64_sha256"]
        assert pl.get("dolly_sha256") == cpu["shas"]["dolly_raw_1024_sha256"]
        assert int(pl.get("dolly_max_new_tokens", -1)) == DOLLY_KFAC_MAX_NEW
        assert int(pl.get("kfac_mc_samples", -1)) == KFAC_MC_SAMPLES
        assert int(pl.get("seed_kfac_mc", -1)) == SEED_Q8_KFAC_MC
        assert tuple((int(x[0]), int(x[1])) for x in pl["heads"]) == Q8_ALL16_HEADS
        assert tuple(int(x) for x in pl["layers"]) == Q8_TOUCHED_LAYERS
        A_mix = {int(k): v.float().cpu() for k, v in pl["A_mix"].items()}
        G_mix = {(int(k[0]), int(k[1])): v.float().cpu() for k, v in pl["G_mix"].items()}
        A_parts = {pk: {int(k): v.float().cpu() for k, v in pv.items()} for pk, pv in pl["A_parts"].items()}
        G_parts = {pk: {(int(k[0]), int(k[1])): v.float().cpu() for k, v in pv.items()} for pk, pv in pl["G_parts"].items()}
        meta = dict(pl["meta"])
        meta["loaded_from_cache"] = True
        return A_mix, G_mix, A_parts, G_parts, meta, old_s2.sha256_file(cp)

    print(f"[Q8-G2] Generating Qwen3-8B-Base {DOLLY_KFAC_MAX_NEW}-tok greedy continuations on 1,024 disjoint Dolly prompts...", flush=True)
    t_kf0 = time.time()
    lm = model.model
    W_lm = model.lm_head.weight.detach()
    dolly_reps, dolly_rep_sha = batch_greedy_generate_qwen8b(model, cpu["dolly_ids"], DOLLY_KFAC_MAX_NEW, 32, dev)
    dolly_full = [p + r for p, r in zip(cpu["dolly_ids"], dolly_reps)]
    dolly_plens = [len(p) for p in cpu["dolly_ids"]]
    d_order = sorted(range(len(dolly_full)), key=lambda i: len(dolly_full[i]))
    dolly_sorted = [dolly_full[i] for i in d_order]
    dolly_plens_sorted = [dolly_plens[i] for i in d_order]

    def _sel_wt2(_st: int, b_seqs: list[list[int]]) -> tuple[list[int], list[int]]:
        sb, sp = [], []
        for j, s in enumerate(b_seqs):
            pts = sorted(set(np.linspace(4, len(s) - 2, y2g_mod.tb_mod.WT2_FISHER_POS_PER, dtype=int).tolist()))
            for pt in pts:
                sb.append(j); sp.append(int(pt))
        return sb, sp

    def _sel_xs(_st: int, b_seqs: list[list[int]]) -> tuple[list[int], list[int]]:
        return list(range(len(b_seqs))), [len(s) - 1 for s in b_seqs]

    def _sel_dolly(st: int, b_seqs: list[list[int]]) -> tuple[list[int], list[int]]:
        sb, sp = [], []
        for j, s in enumerate(b_seqs):
            pl = dolly_plens_sorted[st + j]
            n_gen = len(s) - pl
            hi_pos = min(len(s) - 1, pl - 1 + n_gen)
            if hi_pos <= pl - 1:
                sb.append(j); sp.append(len(s) - 1)
            else:
                # 16 evenly spaced positions across the full 48-token reply span (matching W3/Y2-G/M7-G2!)
                n_pts = min(DOLLY_KFAC_POS_PER, hi_pos - (pl - 1) + 1)
                pts = sorted(set(np.linspace(pl - 1, hi_pos, n_pts, dtype=int).tolist()))
                for pt in pts:
                    sb.append(j); sp.append(int(pt))
        return sb, sp

    print("[Q8-G2] Accumulating shared 16-head true-Fisher K-FAC (L28..35, MC=2)...", flush=True)
    gen_kf = torch.Generator(device=dev).manual_seed(SEED_Q8_KFAC_MC)
    A_wt2, G_wt2, pos_wt2, _ = accumulate_q8_kfac_part(
        lm, W_lm, cpu["wt2_fisher_chunks"], _sel_wt2, Q8_ALL16_HEADS, Q8_TOUCHED_LAYERS, START_LAYER_Q8, KFAC_MC_SAMPLES, gen_kf, dev, batch_size=4
    )
    A_xs, G_xs, pos_xs, _ = accumulate_q8_kfac_part(
        lm, W_lm, cpu["xs_ids"], _sel_xs, Q8_ALL16_HEADS, Q8_TOUCHED_LAYERS, START_LAYER_Q8, KFAC_MC_SAMPLES, gen_kf, dev, batch_size=8
    )
    A_ch, G_ch, pos_ch, _ = accumulate_q8_kfac_part(
        lm, W_lm, dolly_sorted, _sel_dolly, Q8_ALL16_HEADS, Q8_TOUCHED_LAYERS, START_LAYER_Q8, KFAC_MC_SAMPLES, gen_kf, dev, batch_size=4
    )
    assert pos_wt2 == 1024 and pos_xs == 1120 and pos_ch >= 10000, (pos_wt2, pos_xs, pos_ch)

    A_parts_f64 = {"wt2": A_wt2, "chat": A_ch, "xstruct": A_xs}
    G_parts_f64 = {"wt2": G_wt2, "chat": G_ch, "xstruct": G_xs}
    A_mix_f64 = {
        li: 0.5 * (sum(KFAC_PART_WEIGHTS[p] * A_parts_f64[p][li] for p in KFAC_PARTS) + sum(KFAC_PART_WEIGHTS[p] * A_parts_f64[p][li] for p in KFAC_PARTS).t())
        for li in Q8_TOUCHED_LAYERS
    }
    G_mix_f64 = {
        lh: 0.5 * (sum(KFAC_PART_WEIGHTS[p] * G_parts_f64[p][lh] for p in KFAC_PARTS) + sum(KFAC_PART_WEIGHTS[p] * G_parts_f64[p][lh] for p in KFAC_PARTS).t())
        for lh in Q8_ALL16_HEADS
    }
    for li in Q8_TOUCHED_LAYERS:
        assert torch.isfinite(A_mix_f64[li]).all() and float(torch.trace(A_mix_f64[li]).item()) > 0.0
    for lh in Q8_ALL16_HEADS:
        assert torch.isfinite(G_mix_f64[lh]).all() and float(torch.linalg.eigvalsh(G_mix_f64[lh])[0].item()) >= -1e-10

    A_mix_f32 = {li: A_mix_f64[li].to(torch.float32).cpu() for li in Q8_TOUCHED_LAYERS}
    G_mix_f32 = {lh: G_mix_f64[lh].to(torch.float32).cpu() for lh in Q8_ALL16_HEADS}
    A_parts_f32 = {p: {li: A_parts_f64[p][li].to(torch.float32).cpu() for li in Q8_TOUCHED_LAYERS} for p in KFAC_PARTS}
    G_parts_f32 = {p: {lh: G_parts_f64[p][lh].to(torch.float32).cpu() for lh in Q8_ALL16_HEADS} for p in KFAC_PARTS}

    rng_pr = np.random.default_rng(SEED_Q8_PROBE)
    probe_audits = {}
    for nm, hset in (("Q8_WOV8", Q8_WOV8_HEADS), ("Q8_CTRL8", Q8_CTRL8_HEADS)):
        pr_dq = {}
        for lh in hset:
            z = rng_pr.standard_normal((q8g1.Q8_HEAD_DIM, q8g1.Q8_HIDDEN_SIZE))
            z = z / np.linalg.norm(z) / math.sqrt(float(len(hset)))
            pr_dq[lh] = torch.tensor(z, dtype=torch.float32)
        probe_audits[nm] = m7p.eval_kfac_breakdown(pr_dq, A_mix_f32, G_mix_f32, A_parts_f32, G_parts_f32, hset)

    meta = {
        "loaded_from_cache": False,
        "pos_counts": {"wt2": pos_wt2, "xstruct": pos_xs, "chat": pos_ch},
        "dolly_max_new_tokens": DOLLY_KFAC_MAX_NEW,
        "dolly_replies_sha256": dolly_rep_sha,
        "weights": KFAC_PART_WEIGHTS,
        "unit_probe_audits": probe_audits,
        "build_elapsed_sec": round(time.time() - t_kf0, 2),
    }
    old_s2.atomic_torch_save(
        cp,
        {
            "model_revision": q8g1.EXPECTED_REV_QWEN8B,
            "xs_sha256": cpu["shas"]["xs_raw_1120_sha256"],
            "wt2_sha256": cpu["shas"]["wt2_fisher_64_sha256"],
            "dolly_sha256": cpu["shas"]["dolly_raw_1024_sha256"],
            "dolly_max_new_tokens": DOLLY_KFAC_MAX_NEW,
            "kfac_mc_samples": KFAC_MC_SAMPLES,
            "seed_kfac_mc": SEED_Q8_KFAC_MC,
            "heads": [[l, h] for (l, h) in Q8_ALL16_HEADS],
            "layers": list(Q8_TOUCHED_LAYERS),
            "A_mix": A_mix_f32,
            "G_mix": G_mix_f32,
            "A_parts": A_parts_f32,
            "G_parts": G_parts_f32,
            "meta": meta,
        },
    )
    del A_wt2, G_wt2, A_xs, G_xs, A_ch, G_ch, A_parts_f64, G_parts_f64, A_mix_f64, G_mix_f64
    return A_mix_f32, G_mix_f32, A_parts_f32, G_parts_f32, meta, old_s2.sha256_file(cp)


# ---------------------------------------------------------------------------
# Sparse Q-Row Patch & Single-Seed Training on Qwen3-8B-Base (Through q_norm!)
# ---------------------------------------------------------------------------
@contextmanager
def sparse_q8_qrow_patch(lm: Any, heads: tuple[tuple[int, int], ...], dev: Any) -> Any:
    import torch

    hd = q8g1.Q8_HEAD_DIM
    D = q8g1.Q8_HIDDEN_SIZE
    dq = {lh: torch.nn.Parameter(torch.zeros((hd, D), dtype=torch.float32, device=dev)) for lh in heads}
    by_l: dict[int, list[int]] = {}
    for l, h in heads:
        by_l.setdefault(l, []).append(h)
    state: dict[str, Any] = {"dq": dq, "params": [dq[lh] for lh in heads], "enabled": True}
    hooks = []
    for li, h_list in sorted(by_l.items()):
        def _mk(layer_i: int, hs: list[int]) -> Any:
            def _post(_mod: Any, args: Any, out: Any) -> Any:
                if not state["enabled"]:
                    return out
                x = args[0]
                o2 = out.clone()
                for h_i in hs:
                    delta = torch.matmul(x, state["dq"][(layer_i, h_i)].to(x.dtype).t())
                    o2[:, :, h_i * hd : (h_i + 1) * hd] = o2[:, :, h_i * hd : (h_i + 1) * hd] + delta
                return o2
            return _post
        hooks.append(lm.layers[li].self_attn.q_proj.register_forward_hook(_mk(li, h_list)))
    try:
        yield state
    finally:
        for hk in hooks:
            hk.remove()


def apply_or_restore_q8_q_deltas(
    lm: Any, orig_q_slices: dict[tuple[int, int], Any], dq_cpu: dict[tuple[int, int], Any] | None
) -> None:
    import torch

    hd = q8g1.Q8_HEAD_DIM
    with torch.no_grad():
        for (li, hi), orig_s in orig_q_slices.items():
            w = lm.layers[li].self_attn.q_proj.weight
            if dq_cpu is None or (li, hi) not in dq_cpu:
                w[hi * hd : (hi + 1) * hd, :].copy_(orig_s.to(device=w.device, dtype=w.dtype))
            else:
                upd = orig_s.to(device=w.device, dtype=torch.float32) + dq_cpu[(li, hi)].to(device=w.device, dtype=torch.float32)
                w[hi * hd : (hi + 1) * hd, :].copy_(upd.to(dtype=w.dtype))


def try_resume_q8_ckpts(
    p500: Path, p1000: Path, heads: tuple[tuple[int, int], ...], seed: int, rng_seed: int,
    arm_tag: str, lr_peak: float, mu_kfac: float, kfac_sha: str,
) -> tuple[dict[tuple[int, int], Any], dict[tuple[int, int], Any], dict[str, Any]] | None:
    import torch

    if not (p500.is_file() and p1000.is_file()):
        return None
    loaded = []
    for p, exp_step in ((p500, EARLY_STEP), (p1000, DEFAULT_STEPS)):
        pl = torch.load(p, map_location="cpu", weights_only=False)
        assert pl.get("arm") == arm_tag and int(pl.get("seed", -1)) == seed and int(pl.get("rng_seed", -1)) == rng_seed
        assert int(pl.get("step", -1)) == exp_step
        assert abs(float(pl.get("lr_peak", -1.0)) - lr_peak) <= 1e-12
        assert abs(float(pl.get("mu_kfac", -1.0)) - mu_kfac) <= 1e-12
        assert pl.get("kfac_sha256") == kfac_sha
        assert tuple((int(x[0]), int(x[1])) for x in pl["heads"]) == tuple(heads)
        dq = {(l, h): pl["dq"][f"{l}:{h}"].detach().cpu().float().clone() for (l, h) in heads}
        for lh, mat in dq.items():
            assert tuple(mat.shape) == (q8g1.Q8_HEAD_DIM, q8g1.Q8_HIDDEN_SIZE), (lh, mat.shape)
        loaded.append((dq, pl))
    info = {
        "arm": arm_tag, "seed": seed, "rng_seed": rng_seed, "lr_peak": lr_peak, "mu_kfac": mu_kfac,
        "resumed_from_verified_ckpts": True,
        "step500_ckpt_sha256": old_s2.sha256_file(p500),
        "step1000_ckpt_sha256": old_s2.sha256_file(p1000),
        "history": list(loaded[1][1].get("history", [])),
    }
    return loaded[0][0], loaded[1][0], info


def train_one_seed_q8(
    lm: Any, W_lm: Any, heads: tuple[tuple[int, int], ...],
    lr_peak: float, mu_kfac: float,
    A_mix_cpu_f32: dict[int, Any], G_mix_cpu_f32: dict[tuple[int, int], Any],
    A_parts_cpu_f32: dict[str, dict[int, Any]], G_parts_cpu_f32: dict[str, dict[tuple[int, int], Any]],
    kfac_sha: str, tr_ids: list[list[int]], tr_ans: list[int],
    seed: int, rng_seed: int, p500: Path, p1000: Path, arm_tag: str, dev: Any,
) -> tuple[dict[tuple[int, int], Any], dict[tuple[int, int], Any], dict[str, Any]]:
    import torch
    import torch.nn.functional as F

    A_mix_gpu = {li: A_mix_cpu_f32[li].to(dev) for li in Q8_TOUCHED_LAYERS}
    G_mix_gpu = {lh: G_mix_cpu_f32[lh].to(dev) for lh in heads}
    n_tr = len(tr_ids)
    torch.manual_seed(rng_seed)
    rng = np.random.default_rng(rng_seed)
    lk_perm = rng.permutation(n_tr)
    lk_ptr = 0

    train_hist: list[dict[str, Any]] = []
    dq_500: dict[tuple[int, int], Any] = {}
    dq_1000: dict[tuple[int, int], Any] = {}
    t_tr0 = time.time()
    torch.cuda.reset_peak_memory_stats(dev)

    with sparse_q8_qrow_patch(lm, heads, dev) as sp:
        assert sum(int(p.numel()) for p in sp["params"]) == EXPECTED_Q8_ARM_PARAMS

        h_p0, cos0, sin0, ok0, lp0 = _q8_prefix_to_layer(lm, tr_ids[:2], START_LAYER_Q8, dev)
        with torch.inference_mode():
            sp["enabled"] = False
            o0 = _q8_forward_from_layer(lm, h_p0, cos0, sin0, ok0, START_LAYER_Q8, use_checkpoint=False)
            sp["enabled"] = True
            o1 = _q8_forward_from_layer(lm, h_p0, cos0, sin0, ok0, START_LAYER_Q8, use_checkpoint=False)
            assert float((o1 - o0).abs().max().item()) == 0.0
        ans0 = torch.tensor(tr_ans[:2], dtype=torch.long, device=dev)
        o_nc = _q8_forward_from_layer(lm, h_p0, cos0, sin0, ok0, START_LAYER_Q8, use_checkpoint=False)
        l_nc = F.cross_entropy(F.linear(o_nc[torch.arange(2, device=dev), lp0, :].to(W_lm.dtype), W_lm).float(), ans0)
        g_nc = torch.autograd.grad(l_nc, sp["params"])
        o_ck = _q8_forward_from_layer(lm, h_p0, cos0, sin0, ok0, START_LAYER_Q8, use_checkpoint=True)
        l_ck = F.cross_entropy(F.linear(o_ck[torch.arange(2, device=dev), lp0, :].to(W_lm.dtype), W_lm).float(), ans0)
        g_ck = torch.autograd.grad(l_ck, sp["params"])
        max_gdiff = max(float((a - b).abs().max().item()) for a, b in zip(g_nc, g_ck))
        assert all(float(g.abs().max().item()) > 0.0 for g in g_ck) and max_gdiff <= 1e-4, max_gdiff
        del h_p0, cos0, sin0, ok0, lp0, o0, o1, ans0, o_nc, l_nc, g_nc, o_ck, l_ck, g_ck

        opt = torch.optim.AdamW(sp["params"], lr=lr_peak, weight_decay=m7p.PILOT_WEIGHT_DECAY)
        for step in range(1, DEFAULT_STEPS + 1):
            cur_lr = m7lr15.cosine_lr_custom(step, DEFAULT_STEPS, lr_peak, WARMUP_STEPS, COSINE_MIN_MULT)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            s_ce = 0.0
            for _ga in range(m7p.PILOT_GRAD_ACCUM):
                if lk_ptr + m7p.PILOT_LOOKUP_MB > n_tr:
                    lk_perm = rng.permutation(n_tr)
                    lk_ptr = 0
                b_ix = lk_perm[lk_ptr : lk_ptr + m7p.PILOT_LOOKUP_MB]
                lk_ptr += m7p.PILOT_LOOKUP_MB
                b_seqs = [tr_ids[int(j)] for j in b_ix]
                b_ans = torch.tensor([tr_ans[int(j)] for j in b_ix], dtype=torch.long, device=dev)
                h_pre, cos, sin, ok_4d, lp = _q8_prefix_to_layer(lm, b_seqs, START_LAYER_Q8, dev)
                h_out = _q8_forward_from_layer(lm, h_pre, cos, sin, ok_4d, START_LAYER_Q8, use_checkpoint=True)
                logits = F.linear(h_out[torch.arange(len(b_seqs), device=dev), lp, :].to(W_lm.dtype), W_lm).float()
                ce = F.cross_entropy(logits, b_ans)
                (ce / float(m7p.PILOT_GRAD_ACCUM)).backward()
                s_ce += float(ce.item()) / float(m7p.PILOT_GRAD_ACCUM)
                del h_pre, cos, sin, ok_4d, lp, h_out, logits, ce

            fpen = torch.zeros((), dtype=torch.float32, device=dev)
            for (li, hi) in heads:
                fpen = fpen + m7p.kfac_quad_penalty(sp["dq"][(li, hi)], G_mix_gpu[(li, hi)], A_mix_gpu[li])
            fpen_pre = float(fpen.item())
            (float(mu_kfac) * fpen).backward()
            del fpen
            gnorm = float(torch.nn.utils.clip_grad_norm_(sp["params"], m7p.PILOT_GRAD_CLIP).item())
            assert math.isfinite(s_ce) and math.isfinite(fpen_pre) and math.isfinite(gnorm)
            opt.step()

            if step in (1, 50, 100, 250, 500, 700, 1000):
                with torch.no_grad():
                    dq_snap = {lh: sp["dq"][lh].detach().cpu().float() for lh in heads}
                bd = m7p.eval_kfac_breakdown(dq_snap, A_mix_cpu_f32, G_mix_cpu_f32, A_parts_cpu_f32, G_parts_cpu_f32, heads)
                row = {
                    "step": step, "lr": round(cur_lr, 8), "loss_ce": round(s_ce, 5),
                    "mu_times_fpen_pre": round(float(mu_kfac) * fpen_pre, 5),
                    "fp_mix": float(f"{float(bd['fpen_mixed_total']):.6e}"),
                    "fp_xstruct_raw": float(f"{float(bd['fpen_by_part_raw']['xstruct']):.6e}"),
                    "fp_chat_raw": float(f"{float(bd['fpen_by_part_raw']['chat']):.6e}"),
                    "fp_wt2_raw": float(f"{float(bd['fpen_by_part_raw']['wt2']):.6e}"),
                    "dq_l2": round(float(bd["delta_l2"]), 5), "gnorm_raw": round(gnorm, 4),
                }
                train_hist.append(row)
                print(
                    f"    [{arm_tag} s{seed} step {step:4d}] ce={s_ce:.4f} mu*fp={row['mu_times_fpen_pre']:.4f} "
                    f"fp_mix={bd['fpen_mixed_total']:.2e} ||dQ||={bd['delta_l2']:.3f} gnorm={gnorm:.1f}",
                    flush=True,
                )

            if step == EARLY_STEP:
                with torch.no_grad():
                    dq_500 = {lh: sp["dq"][lh].detach().cpu().float().clone() for lh in heads}
                old_s2.atomic_torch_save(
                    p500,
                    {
                        "arm": arm_tag, "seed": seed, "rng_seed": rng_seed, "step": EARLY_STEP,
                        "lr_peak": lr_peak, "mu_kfac": mu_kfac, "kfac_sha256": kfac_sha,
                        "heads": [[l, h] for (l, h) in heads],
                        "dq": {f"{l}:{h}": v for (l, h), v in dq_500.items()},
                    },
                )
            elif step == DEFAULT_STEPS:
                with torch.no_grad():
                    dq_1000 = {lh: sp["dq"][lh].detach().cpu().float().clone() for lh in heads}
                old_s2.atomic_torch_save(
                    p1000,
                    {
                        "arm": arm_tag, "seed": seed, "rng_seed": rng_seed, "step": DEFAULT_STEPS,
                        "lr_peak": lr_peak, "mu_kfac": mu_kfac, "kfac_sha256": kfac_sha,
                        "heads": [[l, h] for (l, h) in heads],
                        "dq": {f"{l}:{h}": v for (l, h), v in dq_1000.items()},
                        "history": train_hist,
                    },
                )
        del opt

    del A_mix_gpu, G_mix_gpu, sp
    gc.collect()
    torch.cuda.empty_cache()
    info = {
        "arm": arm_tag, "seed": seed, "rng_seed": rng_seed, "lr_peak": lr_peak, "mu_kfac": mu_kfac,
        "resumed_from_verified_ckpts": False, "grad_ckpt_max_diff": float(f"{max_gdiff:.3e}"),
        "train_elapsed_sec": round(time.time() - t_tr0, 2),
        "train_peak_vram_gb": round(float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 3), 2),
        "step500_ckpt_sha256": old_s2.sha256_file(p500),
        "step1000_ckpt_sha256": old_s2.sha256_file(p1000),
        "history": train_hist,
    }
    return dq_500, dq_1000, info


# ---------------------------------------------------------------------------
# Fast bf16 Evaluation + Exact IEEE fp32 Layer-Streamed KL (L28..35 with QK-norm!)
# ---------------------------------------------------------------------------
def _nest_cost_30(per_cell: dict[str, float]) -> dict[str, dict[str, float]]:
    """Build exact nested {family: {suffix: acc}} schema expected by m7bal.compute_stayout_bars."""
    nested: dict[str, dict[str, float]] = {}
    for fam in m7bal.gc_mod.FAMILIES_12:
        f_dict: dict[str, float] = {}
        for suf in ("A", "B", "A2", "A3"):
            ck = f"c2:{fam}:{suf}"
            if ck in per_cell:
                f_dict[suf] = per_cell[ck]
        assert len(f_dict) >= 2, (fam, f_dict)
        nested[fam] = f_dict
    assert sum(len(v) for v in nested.values()) == 30
    return nested


def eval_q8_bf16_arm(
    model: Any, records: list[dict[str, Any]], slice_indices: dict[str, list[int]],
    wt2_eval_raw: list[list[int]], prose50_ids: list[list[int]], prose50_ref: list[list[int]],
    dev: Any,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    import torch
    import torch.nn.functional as F

    lm = model.model
    W_lm = model.lm_head.weight.detach()
    pad_id = q8g1.Q8_EOS_ID
    sp_tid = q8g1.Q8_SPACE_TID

    eval_idxs = [i for c in EVAL_RAW_CELLS for i in slice_indices[c]]
    N = len(eval_idxs)
    hits_top1 = np.zeros(N, dtype=np.int32)
    p_sp = np.zeros(N, dtype=np.float64)
    top1_sp = np.zeros(N, dtype=np.int32)

    order = sorted(range(N), key=lambda k: len(records[eval_idxs[k]]["ids_raw"]))
    with torch.inference_mode():
        for st in range(0, N, 32):
            b_k = order[st : st + 32]
            B = len(b_k)
            seqs = [records[eval_idxs[k]]["ids_raw"] for k in b_k]
            L_max = max(len(s) for s in seqs)
            inp = torch.full((B, L_max), pad_id, dtype=torch.long, device=dev)
            att = torch.zeros((B, L_max), dtype=torch.long, device=dev)
            lps = [len(s) - 1 for s in seqs]
            for j, s in enumerate(seqs):
                inp[j, : len(s)] = torch.tensor(s, dtype=torch.long)
                att[j, : len(s)] = 1
            hs = lm(input_ids=inp, attention_mask=att, use_cache=False).last_hidden_state
            lg = F.linear(hs[torch.arange(B, device=dev), torch.tensor(lps, dtype=torch.long, device=dev), :].to(W_lm.dtype), W_lm).float()
            pr = F.softmax(lg, dim=-1)
            t1_all = lg.argmax(dim=-1).cpu().tolist()
            for j, k in enumerate(b_k):
                r = records[eval_idxs[k]]
                t1 = int(t1_all[j])
                hits_top1[k] = 1 if t1 == int(r["ans_tid"]) else 0
                p_sp[k] = float(pr[j, sp_tid].item())
                top1_sp[k] = 1 if t1 == sp_tid else 0
            del inp, att, hs, lg, pr

    per_cell: dict[str, float] = {}
    hits_by_cell: dict[str, np.ndarray] = {}
    ptr = 0
    for c in EVAL_RAW_CELLS:
        n_c = len(slice_indices[c])
        arr = hits_top1[ptr : ptr + n_c].copy()
        hits_by_cell[c] = arr
        per_cell[c] = round(float(arr.mean()), 6)
        ptr += n_c

    sub_splits: dict[str, float] = {}
    for cname in ("V:S1_scope_shapes", "V:S2_scope_contrast"):
        arr = hits_by_cell[cname]
        by_sub: dict[str, list[int]] = {}
        for j, ri in enumerate(slice_indices[cname]):
            st = records[ri]["subtag"]
            by_sub.setdefault(st, []).append(j)
            if cname == "V:S2_scope_contrast":
                by_sub.setdefault("global" if st.startswith("global_") else "no_global", []).append(j)
        for sk, jx in sorted(by_sub.items()):
            sub_splits[f"{cname}:{sk}"] = round(float(arr[jx].mean()), 6)

    wt2_nll = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, None, wt2_eval_raw, 64))
    reps, rep_sha = batch_greedy_generate_qwen8b(model, prose50_ids, 48, 10, dev)
    n_id = sum(1 for a, b in zip(reps, prose50_ref) if a == b)
    tok_m = [sum(1 for x, y in zip(a, b) if x == y) / max(1, max(len(a), len(b))) for a, b in zip(reps, prose50_ref)]

    agg = {
        "WEAK8_top1": round(float(np.mean([per_cell[c] for c in q8g1.WEAK8_CELLS])), 6),
        "table_rows_2_top1": round(float(np.mean([per_cell["s3a:table_rows_not_recent"], per_cell["s3a:table_rows_recent"]])), 6),
        "kv_log_2_top1": round(float(np.mean([per_cell["s3a:kv_log_not_recent"], per_cell["s3a:kv_log_recent"]])), 6),
        "V_ALL_7_top1": round(float(np.mean([per_cell[c] for c in q8g1.ITEM_V_CELLS_7])), 6),
        "V_T1_T2_top1": round(float(np.mean([per_cell["V:T1_table_near"], per_cell["V:T2_table_markdown"]])), 6),
        "max_p_space220": float(f"{float(p_sp.max()):.4e}"),
        "top1_space220_rate": round(float(top1_sp.mean()), 6),
    }
    cost_30_nested = _nest_cost_30(per_cell)
    out = {
        "aggregates": agg,
        "sub_splits": sub_splits,
        "per_cell_raw": per_cell,
        "cost_30_nested": cost_30_nested,
        "wt2_fp32_nll_raw": round(wt2_nll, 6),
        "bf16_greedy_prose50": {
            "n_identical_of_50": n_id,
            "id48_rate": round(n_id / 50.0, 4),
            "tok_match_rate": round(float(np.mean(tok_m)), 5),
            "replies_sha256": rep_sha,
        },
    }
    return out, hits_by_cell


def _q8_fp32_layer_forward(
    layer_cpu: Any, h_gpu: Any, cos_f32: Any, sin_f32: Any, ok_4d: Any,
    dq_layer: dict[int, Any] | None,
) -> Any:
    import torch
    import torch.nn.functional as F
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv

    dev = h_gpu.device
    B, L_max, D = h_gpu.shape
    sa = layer_cpu.self_attn
    hd = q8g1.Q8_HEAD_DIM
    n_q = q8g1.Q8_N_Q_HEADS
    n_kv = q8g1.Q8_N_KV_HEADS
    eps_in = float(layer_cpu.input_layernorm.variance_epsilon)
    eps_qn = float(sa.q_norm.variance_epsilon)
    eps_kn = float(sa.k_norm.variance_epsilon)

    w_in = layer_cpu.input_layernorm.weight.detach().to(device=dev, dtype=torch.float32)
    hn = h_gpu * torch.rsqrt(h_gpu.pow(2).mean(dim=-1, keepdim=True) + eps_in) * w_in
    del w_in

    wq = sa.q_proj.weight.detach().to(device=dev, dtype=torch.float32)
    if dq_layer:
        for hi, dmat in dq_layer.items():
            wq[hi * hd : (hi + 1) * hd, :] += dmat.to(device=dev, dtype=torch.float32)
    wk = sa.k_proj.weight.detach().to(device=dev, dtype=torch.float32)
    wv = sa.v_proj.weight.detach().to(device=dev, dtype=torch.float32)

    q_raw = F.linear(hn, wq).view(B, L_max, n_q, hd)
    k_raw = F.linear(hn, wk).view(B, L_max, n_kv, hd)
    v_a = F.linear(hn, wv).view(B, L_max, n_kv, hd).transpose(1, 2)
    del hn, wq, wk, wv

    w_qn = sa.q_norm.weight.detach().to(device=dev, dtype=torch.float32)
    w_kn = sa.k_norm.weight.detach().to(device=dev, dtype=torch.float32)
    q_a = (q_raw * torch.rsqrt(q_raw.pow(2).mean(dim=-1, keepdim=True) + eps_qn) * w_qn).transpose(1, 2)
    k_a = (k_raw * torch.rsqrt(k_raw.pow(2).mean(dim=-1, keepdim=True) + eps_kn) * w_kn).transpose(1, 2)
    del q_raw, k_raw, w_qn, w_kn

    q_a, k_a = apply_rotary_pos_emb(q_a, k_a, cos_f32, sin_f32)
    ao = F.scaled_dot_product_attention(
        q_a, repeat_kv(k_a, q8g1.Q8_N_REP), repeat_kv(v_a, q8g1.Q8_N_REP),
        attn_mask=ok_4d, dropout_p=0.0, scale=float(sa.scaling),
    )
    del q_a, k_a, v_a
    wo = sa.o_proj.weight.detach().to(device=dev, dtype=torch.float32)
    h1 = h_gpu + F.linear(ao.transpose(1, 2).reshape(B, L_max, D).contiguous(), wo)
    del ao, wo

    eps_p = float(layer_cpu.post_attention_layernorm.variance_epsilon)
    w_p = layer_cpu.post_attention_layernorm.weight.detach().to(device=dev, dtype=torch.float32)
    hp = h1 * torch.rsqrt(h1.pow(2).mean(dim=-1, keepdim=True) + eps_p) * w_p
    del w_p
    mlp = layer_cpu.mlp
    wg = mlp.gate_proj.weight.detach().to(device=dev, dtype=torch.float32)
    wu = mlp.up_proj.weight.detach().to(device=dev, dtype=torch.float32)
    wd = mlp.down_proj.weight.detach().to(device=dev, dtype=torch.float32)
    act = F.silu(F.linear(hp, wg)) * F.linear(hp, wu)
    h2 = h1 + F.linear(act, wd)
    del hp, wg, wu, wd, act, h1
    return h2


def build_q8_fp32_stream_context(
    lm_cpu: Any, full_seqs: list[list[int]], plens: list[int], start_layer: int, dev: Any, batch_size: int = 10
) -> dict[str, Any]:
    """Stream L0..L27 in exact IEEE fp32 -> cache h_28 + exact fp32 base states on reply + EOS-predicting positions."""
    import torch
    import torch.nn.functional as F

    assert lm_cpu.rotary_emb.inv_freq.dtype == torch.float32, lm_cpu.rotary_emb.inv_freq.dtype
    N = len(full_seqs)
    batches: list[dict[str, Any]] = []
    rot = lm_cpu.rotary_emb.to(dev)
    w_emb_cpu = lm_cpu.embed_tokens.weight.detach()
    w_fn = lm_cpu.norm.weight.detach().to(device=dev, dtype=torch.float32)
    eps_fn = float(lm_cpu.norm.variance_epsilon)

    try:
        with torch.inference_mode():
            for st in range(0, N, batch_size):
                ed = min(N, st + batch_size)
                b_seqs = full_seqs[st:ed]
                b_plens = plens[st:ed]
                B = len(b_seqs)
                L_max = max(len(s) for s in b_seqs)
                inp_cpu = torch.full((B, L_max), q8g1.Q8_EOS_ID, dtype=torch.long)
                att_1d = torch.zeros((B, L_max), dtype=torch.bool, device=dev)
                for j, s in enumerate(b_seqs):
                    inp_cpu[j, : len(s)] = torch.tensor(s, dtype=torch.long)
                    att_1d[j, : len(s)] = True
                q_i = torch.arange(L_max, device=dev)[None, None, :, None]
                k_i = torch.arange(L_max, device=dev)[None, None, None, :]
                ok_4d = (k_i <= q_i) & att_1d[:, None, None, :]
                pos_ids = torch.arange(L_max, device=dev).unsqueeze(0)

                h = F.embedding(inp_cpu, w_emb_cpu).to(device=dev, dtype=torch.float32)
                cos, sin = rot(h, pos_ids)
                cos = cos.to(torch.float32)
                sin = sin.to(torch.float32)
                for li in range(start_layer):
                    h = _q8_fp32_layer_forward(lm_cpu.layers[li], h, cos, sin, ok_4d, None)
                h_start_cpu = h.cpu().clone()

                for li in range(start_layer, q8g1.Q8_N_LAYERS):
                    h = _q8_fp32_layer_forward(lm_cpu.layers[li], h, cos, sin, ok_4d, None)
                h_normed = h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + eps_fn) * w_fn

                # Include EOS-predicting position on early-EOS replies (matches m7p:1175-1188!)
                sel_b, sel_p, sel_tok_pos, sel_item = [], [], [], []
                for j, (s, pl) in enumerate(zip(b_seqs, b_plens)):
                    n_rep_toks = len(s) - pl
                    k48 = min(48, n_rep_toks + (1 if n_rep_toks < 48 else 0))
                    assert k48 >= 1 and (pl - 1 + k48 - 1) < len(s), (pl, len(s), k48)
                    for k in range(k48):
                        sel_b.append(j)
                        sel_p.append(pl - 1 + k)
                        sel_tok_pos.append(k)
                        sel_item.append(st + j)

                sb_t = torch.tensor(sel_b, dtype=torch.long, device=dev)
                sp_t = torch.tensor(sel_p, dtype=torch.long, device=dev)
                h_base_sel_cpu = h_normed[sb_t, sp_t, :].cpu().clone()
                batches.append(
                    {
                        "h_start_cpu": h_start_cpu,
                        "cos_cpu": cos.cpu(),
                        "sin_cpu": sin.cpu(),
                        "ok_4d_cpu": ok_4d.cpu(),
                        "sel_b": sel_b,
                        "sel_p": sel_p,
                        "sel_tok_pos": sel_tok_pos,
                        "sel_item": sel_item,
                        "h_base_sel_cpu": h_base_sel_cpu,
                    }
                )
                del h, h_normed, cos, sin, ok_4d, att_1d, sb_t, sp_t
    finally:
        rot.to("cpu")
        del w_fn
    return {"n_items": N, "batches": batches, "start_layer": start_layer}


def eval_q8_fp32_stream_kl(
    lm_cpu: Any, W_lm_cpu: Any, ctx: dict[str, Any], dq_cpu: dict[tuple[int, int], Any] | None, dev: Any
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Exact IEEE fp32 KL(base || edited) -> returns (stats, per_prompt_kl32_sum, per_prompt_kl32_cnt)."""
    import torch
    import torch.nn.functional as F

    by_l: dict[int, dict[int, Any]] = {}
    if dq_cpu is not None:
        for (li, hi), mat in dq_cpu.items():
            by_l.setdefault(li, {})[hi] = mat
    w_fn = lm_cpu.norm.weight.detach().to(device=dev, dtype=torch.float32)
    eps_fn = float(lm_cpu.norm.variance_epsilon)
    W_lm_gpu = W_lm_cpu.detach().to(device=dev, dtype=torch.float32)
    start_l = int(ctx["start_layer"])

    N = int(ctx["n_items"])
    item_kl32_sum = np.zeros(N, dtype=np.float64)
    item_kl32_cnt = np.zeros(N, dtype=np.int64)
    item_all_match = np.ones(N, dtype=np.int32)
    tot_kl32 = 0.0; n32 = 0
    tot_kl48 = 0.0; n48 = 0
    tok_match = 0

    try:
        with torch.inference_mode():
            for b in ctx["batches"]:
                h = b["h_start_cpu"].to(dev)
                cos = b["cos_cpu"].to(dev)
                sin = b["sin_cpu"].to(dev)
                ok_4d = b["ok_4d_cpu"].to(dev)
                for li in range(start_l, q8g1.Q8_N_LAYERS):
                    h = _q8_fp32_layer_forward(lm_cpu.layers[li], h, cos, sin, ok_4d, by_l.get(li))
                h_n = h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + eps_fn) * w_fn
                sb_t = torch.tensor(b["sel_b"], dtype=torch.long, device=dev)
                sp_t = torch.tensor(b["sel_p"], dtype=torch.long, device=dev)
                he = h_n[sb_t, sp_t, :]
                hb = b["h_base_sel_cpu"].to(dev)
                M = he.shape[0]
                for cs in range(0, M, 64):
                    ce = min(M, cs + 64)
                    lb = F.linear(hb[cs:ce], W_lm_gpu)
                    le = F.linear(he[cs:ce], W_lm_gpu)
                    lpb = F.log_softmax(lb, dim=-1)
                    lpe = F.log_softmax(le, dim=-1)
                    pb = lpb.exp()
                    kls = (pb * (lpb - lpe)).sum(dim=-1).clamp_min(0.0).cpu().numpy()
                    mb = (lb.argmax(dim=-1) == le.argmax(dim=-1)).cpu().numpy()
                    for k_off in range(ce - cs):
                        gi = cs + k_off
                        tpos = int(b["sel_tok_pos"][gi])
                        it_i = int(b["sel_item"][gi])
                        kl_v = float(kls[k_off])
                        tot_kl48 += kl_v; n48 += 1
                        if mb[k_off]:
                            tok_match += 1
                        else:
                            item_all_match[it_i] = 0
                        if tpos < 32:
                            tot_kl32 += kl_v; n32 += 1
                            item_kl32_sum[it_i] += kl_v
                            item_kl32_cnt[it_i] += 1
                    del lb, le, lpb, lpe, pb
                del h, h_n, cos, sin, ok_4d, he, hb, sb_t, sp_t
    finally:
        del W_lm_gpu, w_fn

    assert int(item_kl32_cnt.min()) >= 1
    stats = {
        "n_toks_32": n32,
        "n_toks_48": n48,
        "kl_full_32": float(f"{tot_kl32 / max(1, n32):.8e}"),
        "kl_full_48": float(f"{tot_kl48 / max(1, n48):.8e}"),
        "tf_id48_identical_rate": round(float(item_all_match.mean()), 4),
        "tf_tok48_match_rate": round(float(tok_match) / max(1, n48), 5),
    }
    return stats, item_kl32_sum, item_kl32_cnt


# ---------------------------------------------------------------------------
# CPU Self-Test (--mode self_test)
# ---------------------------------------------------------------------------
def run_self_test(seeds: tuple[int, ...], lr_peak: float, mu_kfac: float, report_path: Path) -> None:
    import torch
    from transformers import AutoTokenizer

    assert all(s in TRAIN_RNG_BY_SEED for s in seeds) and math.isfinite(lr_peak) and lr_peak > 0.0 and mu_kfac >= 0.0
    assert "paper" not in report_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    kv14_mod._assert_no_privacy_leak(Path(__file__).read_text(encoding="utf-8"), "self_script")
    w3s_mod.assert_gpu_power_cap_le_300w(300.01)

    snap = q8g1.qwen8b_snapshot_dir()
    qtok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    tok_info = q8g1.verify_qwen8b_tokenizer_hygiene(qtok)
    cpu = build_all_q8_cpu_inputs(qtok, tok_info)
    assert len(cpu["tr_ids"]) == 9600 and len(cpu["xs_ids"]) == 1120 and len(cpu["dolly_ids"]) == 1024
    assert len(cpu["prose50_ids"]) == 50 and len(cpu["kd_fresh_ids"]) == 100
    assert all(c in cpu["slice_indices"] for c in EVAL_RAW_CELLS)

    # Unit-test nested cost_30 -> m7bal.compute_stayout_bars contract!
    fake_per_cell = {c: 0.90 for c in EVAL_RAW_CELLS}
    nested_b = _nest_cost_30(fake_per_cell)
    fake_per_cell_e = dict(fake_per_cell)
    fake_per_cell_e["c2:alias_chain:B"] = 0.85
    nested_e = _nest_cost_30(fake_per_cell_e)
    sb = m7bal.compute_stayout_bars(nested_b, nested_e)
    assert sb["n_cells_checked"] == 30 and sb["n_missed"] == 1 and sb["worst_cell"] == "c2:alias_chain:B"

    # Unit-test resume guard & opt_a paired bootstrap (multi-seed shape (S, N) & token-weighted KL ratio!)
    synth_dq = {lh: torch.zeros((q8g1.Q8_HEAD_DIM, q8g1.Q8_HIDDEN_SIZE), dtype=torch.float32) for lh in Q8_WOV8_HEADS}
    with tempfile.TemporaryDirectory() as td:
        p5, p10 = Path(td) / "s500.pt", Path(td) / "s1000.pt"
        for tp, stp in ((p5, EARLY_STEP), (p10, DEFAULT_STEPS)):
            torch.save(
                {
                    "arm": "Q8_WOV8", "seed": 101, "rng_seed": TRAIN_RNG_BY_SEED[101], "step": stp,
                    "lr_peak": lr_peak, "mu_kfac": mu_kfac, "kfac_sha256": "ksha",
                    "heads": [[l, h] for (l, h) in Q8_WOV8_HEADS],
                    "dq": {f"{l}:{h}": synth_dq[(l, h)] for (l, h) in Q8_WOV8_HEADS}, "history": [],
                },
                tp,
            )
        assert try_resume_q8_ckpts(p5, p10, Q8_WOV8_HEADS, 101, TRAIN_RNG_BY_SEED[101], "Q8_WOV8", lr_peak, mu_kfac, "ksha") is not None
        caught = False
        try:
            try_resume_q8_ckpts(p5, p10, Q8_WOV8_HEADS, 101, TRAIN_RNG_BY_SEED[101], "Q8_WOV8", lr_peak * 2.0, mu_kfac, "ksha")
        except AssertionError:
            caught = True
        assert caught

    bd = opt_a.paired_item_bootstrap_diff(np.ones((2, 160)), np.zeros((2, 160)), boot_seed=BOOT_SEED_Q8_G2)
    assert bd["n_items"] == 160 and bd["n_seeds"] == 2 and bd["excludes_0"]
    bk = opt_a.paired_prompt_kl_bootstrap(np.ones((2, 50)) * 0.01, np.ones((2, 50)) * 0.05, np.full(50, 32), boot_seed=BOOT_SEED_Q8_G2 + 1)
    assert abs(bk["ratio_a_over_b"] - 0.2) < 1e-4

    print(
        f"SELF_TEST_OK: Item Q8-G2 ({q8g1.MODEL_ID_QWEN8B}@{q8g1.EXPECTED_REV_QWEN8B[:12]}) | "
        f"9,600 RAW Mix A (0 eval overlap, 100% BPE parity), 1,120 RAW X_struct, 1,024 exact W3 Dolly RAW, "
        f"51/51 eval cells & 30/30 nested c2: stayout contract verified, Q8_WOV8 vs Q8_CTRL8 ({EXPECTED_Q8_ARM_PARAMS:,} params) | "
        f"power<=300W | privacy clean.",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Main Run (--mode run)
# ---------------------------------------------------------------------------
def run_all(seeds: tuple[int, ...], lr_peak: float, mu_kfac: float, report_path: Path) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    assert all(s in TRAIN_RNG_BY_SEED for s in seeds) and math.isfinite(lr_peak) and lr_peak > 0.0 and mu_kfac >= 0.0
    assert platform.system() == "Linux" and torch.cuda.is_available()
    assert "paper" not in report_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    pwr_cap = w3s_mod.assert_gpu_power_cap_le_300w(300.01)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32

    snap = q8g1.qwen8b_snapshot_dir()
    qtok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    tok_info = q8g1.verify_qwen8b_tokenizer_hygiene(qtok)

    print(f"[Q8-G2] Building CPU RAW datasets (seeds={seeds}, lr={lr_peak:.1e}, mu={mu_kfac})...", flush=True)
    cpu = build_all_q8_cpu_inputs(qtok, tok_info)

    print(f"[Q8-G2] Loading {q8g1.MODEL_ID_QWEN8B} (bf16, sdpa, pwr_cap={pwr_cap:.1f}W)...", flush=True)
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
    hd = q8g1.Q8_HEAD_DIM
    orig_q_slices = {
        (li, hi): lm.layers[li].self_attn.q_proj.weight.detach()[hi * hd : (hi + 1) * hd, :].cpu().clone()
        for (li, hi) in Q8_ALL16_HEADS
    }

    A_mix, G_mix, A_parts, G_parts, kfac_meta, kfac_sha = build_or_load_q8_all16_kfac(model, cpu, dev)

    prose50_reps, prose50_rep_sha = batch_greedy_generate_qwen8b(model, cpu["prose50_ids"], 48, 10, dev)
    kd_reps, kd_rep_sha = batch_greedy_generate_qwen8b(model, cpu["kd_fresh_ids"], 48, 20, dev)
    prose50_full = [p + r for p, r in zip(cpu["prose50_ids"], prose50_reps)]
    prose50_plens = [len(p) for p in cpu["prose50_ids"]]
    kd_full = [p + r for p, r in zip(cpu["kd_fresh_ids"], kd_reps)]
    kd_plens = [len(p) for p in cpu["kd_fresh_ids"]]

    print("[Q8-G2] Evaluating UNTOUCHED baseline...", flush=True)
    ev_base, _ = eval_q8_bf16_arm(
        model, cpu["records"], cpu["slice_indices"], cpu["wt2_eval_raw"], cpu["prose50_ids"], prose50_reps, dev
    )
    assert ev_base["bf16_greedy_prose50"]["n_identical_of_50"] == 50

    ckpt_dir = default_ckpt_dir(lr_peak, mu_kfac)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    arms = (("Q8_WOV8", Q8_WOV8_HEADS), ("Q8_CTRL8", Q8_CTRL8_HEADS))

    train_infos: dict[str, dict[str, Any]] = {}
    saved_dqs: dict[str, dict[tuple[int, int], Any]] = {}
    bf16_evals: dict[str, Any] = {"UNTOUCHED": ev_base}
    stayout_bars: dict[str, Any] = {}
    hits_by_arm_seed: dict[tuple[str, int], dict[str, np.ndarray]] = {}

    for arm_name, hset in arms:
        for seed in seeds:
            rng_seed = TRAIN_RNG_BY_SEED[seed]
            p500 = ckpt_dir / f"{arm_name.lower()}_s{seed}_step500.pt"
            p1000 = ckpt_dir / f"{arm_name.lower()}_s{seed}_step1000.pt"
            resumed = try_resume_q8_ckpts(p500, p1000, hset, seed, rng_seed, arm_name, lr_peak, mu_kfac, kfac_sha)
            if resumed is not None:
                dq_500, dq_1000, tr_info = resumed
                print(f"[Q8-G2] Resumed {arm_name} s{seed} from verified ckpts!", flush=True)
            else:
                assert not p500.exists() and not p1000.exists(), f"Refusing overwrite: {p500}/{p1000}"
                print(f"[Q8-G2] Training {arm_name} s{seed} (8 heads, L28..35, {DEFAULT_STEPS} steps)...", flush=True)
                dq_500, dq_1000, tr_info = train_one_seed_q8(
                    lm, W_lm, hset, lr_peak, mu_kfac, A_mix, G_mix, A_parts, G_parts,
                    kfac_sha, cpu["tr_ids"], cpu["tr_ans"], seed, rng_seed, p500, p1000, arm_name, dev,
                )
            train_infos[f"{arm_name}_s{seed}"] = tr_info
            saved_dqs[f"{arm_name}_s{seed}_step500"] = dq_500
            saved_dqs[f"{arm_name}_s{seed}_step1000"] = dq_1000

            for stp_lbl, dq_cur in (("step500", dq_500), ("step1000", dq_1000)):
                key = f"{arm_name}_s{seed}_{stp_lbl}"
                apply_or_restore_q8_q_deltas(lm, orig_q_slices, dq_cur)
                ev_cur, h_cur = eval_q8_bf16_arm(
                    model, cpu["records"], cpu["slice_indices"], cpu["wt2_eval_raw"],
                    cpu["prose50_ids"], prose50_reps, dev,
                )
                bf16_evals[key] = ev_cur
                stayout_bars[key] = m7bal.compute_stayout_bars(ev_base["cost_30_nested"], ev_cur["cost_30_nested"])
                if stp_lbl == "step1000":
                    hits_by_arm_seed[(arm_name, seed)] = h_cur
            apply_or_restore_q8_q_deltas(lm, orig_q_slices, None)

    for (li, hi), orig_s in orig_q_slices.items():
        assert torch.equal(lm.layers[li].self_attn.q_proj.weight.detach()[hi * hd : (hi + 1) * hd, :].cpu(), orig_s)

    print("[Q8-G2] Phase B: Exact IEEE fp32 layer-streamed KL on prose50_raw & OASST2 kd_fresh_raw...", flush=True)
    model_cpu = model.to("cpu")
    del model, lm, W_lm, cpu
    gc.collect()
    torch.cuda.empty_cache()

    lm_cpu = model_cpu.model
    W_lm_cpu = model_cpu.lm_head.weight.detach()
    p50_ctx = build_q8_fp32_stream_context(lm_cpu, prose50_full, prose50_plens, START_LAYER_Q8, dev, batch_size=10)
    kd_ctx = build_q8_fp32_stream_context(lm_cpu, kd_full, kd_plens, START_LAYER_Q8, dev, batch_size=10)

    kl_p50_z, _, p50_tc = eval_q8_fp32_stream_kl(lm_cpu, W_lm_cpu, p50_ctx, None, dev)
    kl_kd_z, _, kd_tc = eval_q8_fp32_stream_kl(lm_cpu, W_lm_cpu, kd_ctx, None, dev)
    assert kl_p50_z["kl_full_32"] == 0.0 and kl_p50_z["tf_id48_identical_rate"] == 1.0
    assert kl_kd_z["kl_full_32"] == 0.0 and kl_kd_z["tf_id48_identical_rate"] == 1.0

    fp32_kl: dict[str, Any] = {
        "prose50_raw": {"ZERO_CONTROL": kl_p50_z},
        "kd_fresh_raw": {"ZERO_CONTROL": kl_kd_z},
    }
    kl_sum_p50: dict[tuple[str, int], np.ndarray] = {}
    kl_sum_kd: dict[tuple[str, int], np.ndarray] = {}
    for arm_name, _ in arms:
        for seed in seeds:
            for stp_lbl in ("step500", "step1000"):
                key = f"{arm_name}_s{seed}_{stp_lbl}"
                st_p, sum_p, _ = eval_q8_fp32_stream_kl(lm_cpu, W_lm_cpu, p50_ctx, saved_dqs[key], dev)
                st_k, sum_k, _ = eval_q8_fp32_stream_kl(lm_cpu, W_lm_cpu, kd_ctx, saved_dqs[key], dev)
                fp32_kl["prose50_raw"][key] = st_p
                fp32_kl["kd_fresh_raw"][key] = st_k
                if stp_lbl == "step1000":
                    kl_sum_p50[(arm_name, seed)] = sum_p
                    kl_sum_kd[(arm_name, seed)] = sum_k

    del model_cpu, lm_cpu, W_lm_cpu, p50_ctx, kd_ctx
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    res_mb = round(torch.cuda.memory_allocated(dev) / (1024.0 ** 2), 2)
    assert res_mb < 128.0

    # Exact seed-paired (S, N) item-level & token-weighted prompt-level bootstrap via opt_a!
    def _stack_cells(arm_nm: str, cells: tuple[str, ...]) -> np.ndarray:
        return np.stack([np.concatenate([hits_by_arm_seed[(arm_nm, s)][c] for c in cells], axis=0) for s in seeds], axis=0)

    paired_wov_vs_ctrl = {
        "WEAK8_top1": opt_a.paired_item_bootstrap_diff(_stack_cells("Q8_WOV8", q8g1.WEAK8_CELLS), _stack_cells("Q8_CTRL8", q8g1.WEAK8_CELLS), BOOT_SEED_Q8_G2),
        "table_rows_2_top1": opt_a.paired_item_bootstrap_diff(_stack_cells("Q8_WOV8", ("s3a:table_rows_not_recent", "s3a:table_rows_recent")), _stack_cells("Q8_CTRL8", ("s3a:table_rows_not_recent", "s3a:table_rows_recent")), BOOT_SEED_Q8_G2 + 1),
        "kv_log_2_top1": opt_a.paired_item_bootstrap_diff(_stack_cells("Q8_WOV8", ("s3a:kv_log_not_recent", "s3a:kv_log_recent")), _stack_cells("Q8_CTRL8", ("s3a:kv_log_not_recent", "s3a:kv_log_recent")), BOOT_SEED_Q8_G2 + 2),
        "V_ALL_7_top1": opt_a.paired_item_bootstrap_diff(_stack_cells("Q8_WOV8", q8g1.ITEM_V_CELLS_7), _stack_cells("Q8_CTRL8", q8g1.ITEM_V_CELLS_7), BOOT_SEED_Q8_G2 + 3),
        "V:T1_table_near": opt_a.paired_item_bootstrap_diff(_stack_cells("Q8_WOV8", ("V:T1_table_near",)), _stack_cells("Q8_CTRL8", ("V:T1_table_near",)), BOOT_SEED_Q8_G2 + 4),
        "V:T2_table_markdown": opt_a.paired_item_bootstrap_diff(_stack_cells("Q8_WOV8", ("V:T2_table_markdown",)), _stack_cells("Q8_CTRL8", ("V:T2_table_markdown",)), BOOT_SEED_Q8_G2 + 5),
        "V:S1_scope_shapes": opt_a.paired_item_bootstrap_diff(_stack_cells("Q8_WOV8", ("V:S1_scope_shapes",)), _stack_cells("Q8_CTRL8", ("V:S1_scope_shapes",)), BOOT_SEED_Q8_G2 + 6),
        "V:S3_scope_return": opt_a.paired_item_bootstrap_diff(_stack_cells("Q8_WOV8", ("V:S3_scope_return",)), _stack_cells("Q8_CTRL8", ("V:S3_scope_return",)), BOOT_SEED_Q8_G2 + 7),
        "prose50_kl32_wov_over_ctrl": opt_a.paired_prompt_kl_bootstrap(
            np.stack([kl_sum_p50[("Q8_WOV8", s)] for s in seeds], axis=0),
            np.stack([kl_sum_p50[("Q8_CTRL8", s)] for s in seeds], axis=0),
            p50_tc, BOOT_SEED_Q8_G2 + 8,
        ),
        "kd_fresh_kl32_wov_over_ctrl": opt_a.paired_prompt_kl_bootstrap(
            np.stack([kl_sum_kd[("Q8_WOV8", s)] for s in seeds], axis=0),
            np.stack([kl_sum_kd[("Q8_CTRL8", s)] for s in seeds], axis=0),
            kd_tc, BOOT_SEED_Q8_G2 + 9,
        ),
    }

    report = {
        "schema": "exploratory_qwen3_8b_base_item_q8_g2_causal_repair_v1",
        "experiment": f"Item Q8-G2: Third-Model-Family Causal Q-Row Repair (Q8_WOV8 vs Q8_CTRL8, seeds={list(seeds)})",
        "model_id": q8g1.MODEL_ID_QWEN8B,
        "model_revision": q8g1.EXPECTED_REV_QWEN8B,
        "zero_text_stored": True,
        "hardware_and_safety": {
            "gpu_power_cap_w": pwr_cap,
            "tf32_enabled": False,
            "residual_vram_mb_post_unload": res_mb,
            "total_elapsed_sec": round(time.time() - t0, 2),
        },
        "config": {
            "q8_wov8_heads": [f"L{l}H{h}" for l, h in Q8_WOV8_HEADS],
            "q8_ctrl8_heads": [f"L{l}H{h}" for l, h in Q8_CTRL8_HEADS],
            "n_params_per_arm": EXPECTED_Q8_ARM_PARAMS,
            "seeds": list(seeds),
            "lr_peak": lr_peak,
            "mu_kfac": mu_kfac,
            "steps": DEFAULT_STEPS,
            "kfac_sha256": kfac_sha,
            "prose50_ref_sha256": prose50_rep_sha,
            "kd_fresh_ref_sha256": kd_rep_sha,
        },
        "kfac_meta": kfac_meta,
        "train_infos": train_infos,
        "bf16_evals": bf16_evals,
        "stayout_bars": stayout_bars,
        "fp32_stream_kl_evals": fp32_kl,
        "paired_bootstrap_wov8_vs_ctrl8_step1000": paired_wov_vs_ctrl,
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }

    txt = json.dumps(report, indent=2, allow_nan=False)
    kv14_mod._assert_no_privacy_leak(txt, "q8_g2_report_json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = report_path.with_suffix(report_path.suffix + ".tmp")
    tmp_p.write_text(txt + "\n", encoding="utf-8")
    os.replace(tmp_p, report_path)
    rep_sha = old_s2.sha256_file(report_path)

    s0 = seeds[0]
    ew = bf16_evals[f"Q8_WOV8_s{s0}_step1000"]["aggregates"]
    ec = bf16_evals[f"Q8_CTRL8_s{s0}_step1000"]["aggregates"]
    kw = fp32_kl["prose50_raw"][f"Q8_WOV8_s{s0}_step1000"]["kl_full_32"]
    kc = fp32_kl["prose50_raw"][f"Q8_CTRL8_s{s0}_step1000"]["kl_full_32"]
    print(
        f"[Q8-G2 DONE in {time.time()-t0:.1f}s] WOV8(s{s0}): WEAK8={ew['WEAK8_top1']:.4f} tbl2={ew['table_rows_2_top1']:.4f} "
        f"V7={ew['V_ALL_7_top1']:.4f} kl={kw:.3e} | CTRL8(s{s0}): WEAK8={ec['WEAK8_top1']:.4f} tbl2={ec['table_rows_2_top1']:.4f} "
        f"V7={ec['V_ALL_7_top1']:.4f} kl={kc:.3e} | report={report_path.name} (sha={rep_sha[:12]})",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[101])
    ap.add_argument("--lr", type=float, default=DEFAULT_LR)
    ap.add_argument("--mu", type=float, default=DEFAULT_MU)
    ap.add_argument("--report-path", type=Path, default=None)
    args = ap.parse_args()
    seeds = tuple(int(s) for s in args.seeds)
    rp = args.report_path if args.report_path is not None else default_report_path(seeds, args.lr, args.mu)
    if args.mode == "self_test":
        run_self_test(seeds, args.lr, args.mu, rp)
    else:
        run_all(seeds, args.lr, args.mu, rp)


if __name__ == "__main__":
    main()
