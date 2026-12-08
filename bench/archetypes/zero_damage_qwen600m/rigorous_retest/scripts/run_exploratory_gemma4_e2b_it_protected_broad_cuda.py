#!/usr/bin/env python3
"""Queue D: PROTECTED_BROAD (BROAD_9600 + frozen mu=2000 true-Fisher K-FAC, 6+1 deltas).

Implements AUTHOR'S NOTE (2026-12-07 16:13 PT Sec 4(b) + 17:00 PT Queue D):
  - Training mix: BROAD_9600 (9,600 items = c67f00ed 8,000 + ADDED_8 1,600), exact
    BROAD rng_seeds 20261350 + seed = 20261451..20261453 (seeds 101, 102, 103).
  - IMPORTANT: func_arg_binding, entity_in_box, list_indexing, and dict_lookup ARE
    TRAINED in BROAD_9600; therefore held-out indirection reading is alias_chain:A/B ONLY!
  - Penalty recipe: frozen mu = 2000.0, steps = 500, lambda_kl = 0.0, LR = 3e-4,
    WARMUP = 30, cosine to 0.1*LR, WD = 0.01, GRAD_CLIP = 1.0, eff_bs = 16, NO custom
    gradient hooks (via tc_mod.train_one_kfac_delta).
  - Strict zero-trained-family protection pool (primary arm & matched control):
    * Fluency pool UNCHANGED from Test C (apples-to-apples):
        - wt2_fisher (BOS-prefixed, 64x16 = 1,024 pos, SHA 15d6303f...)
        - chat_fisher (64x16 = 1,024 pos, SHA 1912eb84...)
    * Structural guard pool (strictly audited against ALL 14 Test C X_struct cells):
        - DROPPED (10 trained-family overlap cells = 800 items):
            s3a:prose_ledger_not_recent, s3a:prose_ledger_recent   (overlaps lk2/lk3 prose_ledger)
            s3a:python_assign_not_recent, s3a:python_assign_recent (overlaps lk2/lk3 python_assign)
            scope_V1:prose, scope_V1:py_cmt                        (overlaps scope_V1_A/B)
            c2:compute_inc:A, c2:compute_inc:A2, A3, B             (overlaps cinc_A3/B)
        - KEPT (4 strictly untrained-family cells = 320 items):
            c2:var_shadowing:A (80), c2:var_shadowing:B (80),
            c2:pronoun_reference:A (80), c2:pronoun_reference:B (80)
        - CONFIRMED ABSENT (0 items ever):
            entity_in_box, func_arg_binding, list_indexing, dict_lookup,
            alias_chain, instruction_override, latest_status, kv_log, table_rows, scope_V2.
        - Total positions: 1,024 + 1,024 + 320 = 2,368 (M=2 Categorical(p_0) = 4,736 draws).
        - mu = 2000.0 unchanged per 17:00 PT Queue D.
  - Primary groups (6 deltas, strict 0-trained-family pool):
      * PROTECTED_BROAD      : CHAT_OWN      (L29H1, L27H7, L29H5) x 3 seeds
      * CTRL_PROTECTED_BROAD : CTRL_CHAT_OWN (L24H0, L27H0, L29H6) x 3 seeds
  - Companion (1 delta, clearly tagged companion):
      * PROTECTED_BROAD_TESTCPOOL_s101 : CHAT_OWN x s101 using exact Test C 14-cell
        frozen_testb_bundle.pt (3,168 pos; 0 ADDED_8 overlap, retains 10 c67f00ed-family cells)
        for direct apples-to-apples readout of dropping the 10 cells.
  - Separate 1-seed BOS-free WT2 pool arm is NOT inside this run (queued immediately after).

Exploratory open-book scores only (0 paper/ diffs; zero raw prompt/reply text stored).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import tempfile
import time
from collections import Counter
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
import run_exploratory_gemma4_e2b_it_alias_line_swap_cuda as sw_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step0_loop_cuda as s0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_step0b_and_m2b_qnear_cuda as s0b_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_step4_m4_testa_cuda as s4_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testb_replay_fisher_cuda as tb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testc_kfac_cuda as tc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_wt2_pos_split_and_boot_cuda as qc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
PAD_ID = g1_mod.PAD_ID
BOS_ID = g1_mod.BOS_ID
EVAL_SCHEMA_VERSION = "gemma4_e2b_it_protected_broad_v1"

FROZEN_MU = 2000.0
FROZEN_STEPS = 500
FROZEN_LAMBDA_KL = 0.0
SEED_BOOT_PB = 20262625  # strictly above Queue C 20262621

EXPECTED_STEP2_SHA = "6612d13fb86b9ba948a580fc04bd5d638ff871f401a3bfab3b60aabf6a90c753"
EXPECTED_PARTC_SHA = "68e749ea7a006227074808a0d3e8479c70258e6b450bfcfc861a956488b757cb"
EXPECTED_TESTC_SHA = "035559f2b4b9365f2c941984f0a90b9a97392723f1cf69355424c721b7cc8c44"
EXPECTED_BUNDLE_SHA = "cb1a08bd473aaced8cf15694484a32a273e1fa6b5a3dedcc554917629b3ebd20"
EXPECTED_XSTRUCT_FULL_SHA = "4244700dc2c0a7ed56424ded9e292c3bc9649cbc8312350564316ae64e2014f3"
EXPECTED_WT2_FISH_SHA = "15d6303f6eb5744d8099368f89a1b7a5439c3dded75c8002a9833f139b1de024"
EXPECTED_CHAT_FISH_SHA = "1912eb84f48a2641dc2fc6bfafe4c0d320cd56782b50ee7af93a0e253200ec60"

KEPT_UNTRAINED_XSTRUCT_CELLS = (
    "c2:var_shadowing:A",
    "c2:var_shadowing:B",
    "c2:pronoun_reference:A",
    "c2:pronoun_reference:B",
)
DROPPED_TRAINED_OVERLAP_CELLS = (
    "s3a:prose_ledger_not_recent",
    "s3a:prose_ledger_recent",
    "s3a:python_assign_not_recent",
    "s3a:python_assign_recent",
    "scope_V1:prose",
    "scope_V1:py_cmt",
    "c2:compute_inc:A",
    "c2:compute_inc:A2",
    "c2:compute_inc:A3",
    "c2:compute_inc:B",
)
FORBIDDEN_SUBSTRINGS = (
    "entity_in_box",
    "func_arg_binding",
    "list_indexing",
    "dict_lookup",
    "alias_chain",
    "instruction_override",
    "latest_status",
    "kv_log",
    "table_rows",
    "prose_ledger",
    "python_assign",
    "scope_V1",
    "scope_V2",
    "compute_inc",
)

PB_GROUPS: dict[str, tuple[tuple[int, int], ...]] = {
    "PROTECTED_BROAD": v0935.CHAT_OWN,
    "CTRL_PROTECTED_BROAD": v0935.CTRL_CHAT_OWN,
}


def default_out_dir() -> Path:
    return Path.home() / "systemone/saved_livesync_ckpts/gemma4_e2b_it_protected_broad"


def default_v4_dir() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock"


def default_report_path() -> Path:
    return default_v4_dir() / "exploratory_gemma4_e2b_it_protected_broad_report.json"


def filter_xstruct_zero_trained_overlap(
    xs_ids: list[list[int]], xs_tags: list[str]
) -> tuple[list[list[int]], list[str], dict[str, Any]]:
    """Filter Test B's 1,120 X_struct down to strictly untrained families (320 items)."""
    assert len(xs_ids) == len(xs_tags) == 1120
    full_cnt = Counter(xs_tags)
    assert set(full_cnt.keys()) == set(KEPT_UNTRAINED_XSTRUCT_CELLS) | set(DROPPED_TRAINED_OVERLAP_CELLS)
    assert set(KEPT_UNTRAINED_XSTRUCT_CELLS).isdisjoint(set(DROPPED_TRAINED_OVERLAP_CELLS))

    kept_set = set(KEPT_UNTRAINED_XSTRUCT_CELLS)
    f_ids: list[list[int]] = []
    f_tags: list[str] = []
    for ids, tg in zip(xs_ids, xs_tags):
        if tg in kept_set:
            for bad in FORBIDDEN_SUBSTRINGS:
                assert bad not in tg, f"Trained/held-out family leaked into protection pool: {tg}"
            f_ids.append(ids)
            f_tags.append(tg)
    assert len(f_ids) == 320, len(f_ids)
    kept_cnt = dict(sorted(Counter(f_tags).items()))
    dropped_cnt = {k: int(full_cnt[k]) for k in DROPPED_TRAINED_OVERLAP_CELLS}
    audit = {
        "full_testc_xstruct_n": 1120,
        "kept_untrained_n": len(f_ids),
        "dropped_trained_overlap_n": sum(dropped_cnt.values()),
        "kept_cells": kept_cnt,
        "dropped_overlap_cells": dropped_cnt,
        "confirmed_zero_in_pool": list(FORBIDDEN_SUBSTRINGS),
        "kept_ids_sha256": v0935.sha256_id_lists(f_ids),
        "note_var_shadowing_B": "c2:var_shadowing:B is untrained in BROAD_9600 (kept as GUARD_8 untrained family); note Fix #5 pinning caveat.",
        "note_fluency_pool": "Identical to Test C: wt2_fisher (BOS-prefixed, 1,024 pos) + chat_fisher (1,024 pos). Total pos = 2,368 vs Test C 3,168; mu = 2000.0 unchanged.",
    }
    return f_ids, f_tags, audit


def build_h2h_row(lbl: str, gs: dict[str, Any], cb: dict[str, Any], v8: str, unt_pri: dict[str, Any]) -> dict[str, Any]:
    return {
        "arm": lbl,
        "WEAK_8": gs["aggregates_by_form"]["primary"]["WEAK_8"]["mean"],
        "WEAK_6": gs["aggregates_by_form"]["primary"]["WEAK_6"]["mean"],
        "verdict_W8": v8,
        "sV1_nc": gs["cell_means_primary"]["scope_V1:py_nocmt"]["mean"],
        "sV2_nc": gs["cell_means_primary"]["scope_V2:py_nocmt"]["mean"],
        "kv_nr": gs["cell_means_primary"]["s3a:kv_log_not_recent"]["mean"],
        "acA_heldout": gs["cell_means_primary"]["c2:alias_chain:A"]["mean"],
        "acA_drop": round(float(unt_pri["c2:alias_chain:A"]["acc"]) - float(gs["cell_means_primary"]["c2:alias_chain:A"]["mean"]), 5),
        "acB_heldout": gs["cell_means_primary"]["c2:alias_chain:B"]["mean"],
        "acB_drop": round(float(unt_pri["c2:alias_chain:B"]["acc"]) - float(gs["cell_means_primary"]["c2:alias_chain:B"]["mean"]), 5),
        "acA_q_near": gs["cell_means_q_near"]["c2:alias_chain:A"]["mean"],
        "acB_q_near": gs["cell_means_q_near"]["c2:alias_chain:B"]["mean"],
        "fabA": gs["cell_means_primary"]["c2:func_arg_binding:A"]["mean"],
        "fabB": gs["cell_means_primary"]["c2:func_arg_binding:B"]["mean"],
        "fabB_q_near": gs["cell_means_q_near"]["c2:func_arg_binding:B"]["mean"],
        "eibB": gs["cell_means_primary"]["c2:entity_in_box:B"]["mean"],
        "vsA": gs["cell_means_primary"]["c2:var_shadowing:A"]["mean"],
        "vsB": gs["cell_means_primary"]["c2:var_shadowing:B"]["mean"],
        "dWT2_with_BOS": gs["dWT2_with_BOS"]["mean"],
        "dWT2_without_BOS": gs["dWT2_without_BOS_companion"]["mean"],
        "chat50_kl_full": gs["chat_cost_50_mean"]["mean_kl_first32_full_vocab_mean"],
        "chat50_ident": gs["chat_cost_50_mean"]["frac_identical_text_mean"],
        "n_missed_cost_bars": int(cb["n_missed_cost_bars"]),
    }


def mode_self_test() -> None:
    t0 = time.time()
    from transformers import AutoTokenizer

    # 1. Mock filter test
    m_tags = [c for c in KEPT_UNTRAINED_XSTRUCT_CELLS + DROPPED_TRAINED_OVERLAP_CELLS for _ in range(80)]
    m_ids = [[2, i % 100 + 10] for i in range(len(m_tags))]
    fi, ft, fa = filter_xstruct_zero_trained_overlap(m_ids, m_tags)
    assert len(fi) == 320 and fa["dropped_trained_overlap_n"] == 800
    assert set(ft) == set(KEPT_UNTRAINED_XSTRUCT_CELLS)

    # 2. Verify real BROAD_9600 family list has zero intersection with KEPT_UNTRAINED_XSTRUCT_CELLS
    snap = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    gtok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    recs, _, _, _ = g2s1_mod.build_g1_eval_records(gtok)
    raw_p = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in recs]
    mv = v0935.build_training_mixes(qtok, gtok, raw_p)
    b_ftags = set(Counter(x["family_tag"] for x in mv["broad_items"]).keys())
    for bft in b_ftags:
        assert "var_shadowing" not in bft and "pronoun_ref" not in bft and "alias_chain" not in bft, bft
    assert any("func_arg_binding" in bft for bft in b_ftags)
    excl = set(raw_p) | {str(x["prompt"]) for x in mv["broad_items"]}
    xs_ids, xs_tags, _ = tb_mod.build_fresh_xstruct_nontest(gtok, excl)
    assert v0935.sha256_id_lists(xs_ids) == EXPECTED_XSTRUCT_FULL_SHA
    _, _, ra = filter_xstruct_zero_trained_overlap(xs_ids, xs_tags)
    print(f"  [filter OK] kept_n={ra['kept_untrained_n']} dropped_n={ra['dropped_trained_overlap_n']} sha={ra['kept_ids_sha256'][:16]}...")

    # 3. Upstream SHAs, 1-elem evaluate_cost_bars, real h2h schema check & atomic IO
    v4 = default_v4_dir()
    s2_p = v4 / "exploratory_gemma4_e2b_it_g2_step2_v0935_report.json"
    pc_p = v4 / "exploratory_gemma4_e2b_it_g2_step2_partc_loop_distill_report.json"
    tc_p = v4 / "exploratory_gemma4_e2b_it_testc_kfac_report.json"
    assert old_s2.sha256_file(s2_p) == EXPECTED_STEP2_SHA
    assert old_s2.sha256_file(pc_p) == EXPECTED_PARTC_SHA
    assert old_s2.sha256_file(tc_p) == EXPECTED_TESTC_SHA
    assert old_s2.sha256_file(tb_mod.default_out_dir() / "frozen_testb_bundle.pt") == EXPECTED_BUNDLE_SHA
    s2_r = json.loads(s2_p.read_text(encoding="utf-8"))
    pc_r = json.loads(pc_p.read_text(encoding="utf-8"))
    tc_r = json.loads(tc_p.read_text(encoding="utf-8"))
    chat_r = json.loads((v0935.default_out_dir() / "eval_chat_alone.json").read_text(encoding="utf-8"))
    cb1 = v0935.evaluate_cost_bars(chat_r["forms"]["primary"], [chat_r["forms"]["primary"]], [0.0], float(chat_r["wt2_bos_nll"]))
    json.dumps(cb1, allow_nan=False)
    for k in ("NARROW", "BASE_HEADS", "BROAD", "CONSOLIDATE"):
        _ = build_h2h_row(k, s2_r["group_summaries"][k], s2_r["arm_readings"][k]["cost_bars"], s2_r["arm_readings"][k]["weak_8"]["label"], chat_r["forms"]["primary"])
    _ = build_h2h_row("LOOP_DISTILL", pc_r["group_summaries"]["LOOP_DISTILL"], pc_r["cost_bars"], pc_r["verdict_weak_8"]["label"], chat_r["forms"]["primary"])
    _ = build_h2h_row("TESTC_KFAC", tc_r["group_summaries"]["TESTC_KFAC"], tc_r["cost_bars_arm"], tc_r["verdict_weak_8"]["label"], chat_r["forms"]["primary"])
    _ = build_h2h_row("CTRL_TESTC_KFAC", tc_r["group_summaries"]["CTRL_TESTC_KFAC"], tc_r["cost_bars_ctrl_reference"], "CTRL_REF", chat_r["forms"]["primary"])
    print(f"  [schema OK] 1-elem cost_bars allow_nan=False & 7 real upstream h2h rows verified; BROAD ftags={sorted(b_ftags)}")
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "pb.json"
        old_s2.atomic_write_json(tp, {"status": "OK", "audit": ra})
        assert json.loads(tp.read_text())["status"] == "OK"
    print(f"[self_test] ALL CHECKS PASSED in {time.time() - t0:.2f}s")


def mode_run(args: argparse.Namespace) -> None:
    t0 = time.time()
    import torch
    from transformers import AutoTokenizer

    assert torch.cuda.is_available()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    v4 = default_v4_dir()

    s2_p = v4 / "exploratory_gemma4_e2b_it_g2_step2_v0935_report.json"
    pc_p = v4 / "exploratory_gemma4_e2b_it_g2_step2_partc_loop_distill_report.json"
    tc_p = v4 / "exploratory_gemma4_e2b_it_testc_kfac_report.json"
    bundle_p = tb_mod.default_out_dir() / "frozen_testb_bundle.pt"
    assert old_s2.sha256_file(s2_p) == EXPECTED_STEP2_SHA
    assert old_s2.sha256_file(pc_p) == EXPECTED_PARTC_SHA
    assert old_s2.sha256_file(tc_p) == EXPECTED_TESTC_SHA
    assert old_s2.sha256_file(bundle_p) == EXPECTED_BUNDLE_SHA
    s2_rep = json.loads(s2_p.read_text(encoding="utf-8"))
    pc_rep = json.loads(pc_p.read_text(encoding="utf-8"))
    tc_rep = json.loads(tc_p.read_text(encoding="utf-8"))

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    assert g1_mod.format_spec_hashes() == g2s1_mod.EXPECTED_SPEC_HASHES

    records, slice_indices, all_cls, _ = g2s1_mod.build_g1_eval_records(gtok)
    raw_prompts = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in records]
    pri_ids = [r["ids_pri"] for r in records]
    raw_ids = [r["ids_raw"] for r in records]
    fre_ids = [r["ids_fre"] for r in records]
    qn_ids = [s0b_mod.encode_q_near(gtok, rp) for rp in raw_prompts]
    aux = v0935.build_g1h_metas_and_e2_tables(gtok, records, slice_indices, raw_prompts)
    mix = v0935.build_training_mixes(qtok, gtok, raw_prompts)
    broad_ids = mix["broad_ids"]
    broad_ans = [int(x) for x in mix["broad_ans"]]
    assert len(broad_ids) == 9600 and len(broad_ans) == 9600
    broad_ids_sha = v0935.sha256_id_lists(broad_ids)
    broad_ftag_counts = dict(sorted(Counter(str(x["family_tag"]) for x in mix["broad_items"]).items()))
    d10_tids = mix["d10_tids"]
    d10_set = set(d10_tids)
    tid_to_digit = {int(tid): str(d) for d, tid in enumerate(d10_tids)}

    chat50_p = v0935.default_chat50_path()
    assert old_s2.sha256_file(chat50_p) == v0935.EXPECTED_CHAT50_SHA
    chat50_reqs = list(json.loads(chat50_p.read_text(encoding="utf-8"))["requests"])
    chat50_ids = [
        gtok.encode(
            gtok.apply_chat_template([{"role": "user", "content": r}], tokenize=False, add_generation_prompt=True, enable_thinking=False),
            add_special_tokens=False,
        )
        for r in chat50_reqs
    ]

    # Exact Test C fluency pool + strictly filtered 320-item untrained X_struct
    wt_fish, _, cf_prompts, _, pool_hashes = tb_mod.build_disjoint_wt2_and_chat_prompts(qtok, gtok, chat50_reqs)
    assert pool_hashes["wt2_fisher_sha256"] == EXPECTED_WT2_FISH_SHA
    assert pool_hashes["chat_fisher_prompts_sha256"] == EXPECTED_CHAT_FISH_SHA
    excl = set(raw_prompts) | {str(x["prompt"]) for x in mix["broad_items"]}
    xs_full_ids, xs_full_tags, _ = tb_mod.build_fresh_xstruct_nontest(gtok, excl)
    assert v0935.sha256_id_lists(xs_full_ids) == EXPECTED_XSTRUCT_FULL_SHA
    xs_noov_ids, _xs_noov_tags, pool_audit = filter_xstruct_zero_trained_overlap(xs_full_ids, xs_full_tags)
    del xs_full_ids, xs_full_tags

    dd = gp_mod.default_data_dir()
    _, kl_dv_raw, kl_dv_tpl, _ = old_s2.build_mixed_kl_pool(
        dd / "live_sync_frames_pack.npz", qtok, gtok,
        gp_mod.KL_POOL_TRAIN_N, gp_mod.KL_DEV_N, gp_mod.KL_MAX_LEN,
        gp_mod.SEED_KL_SAMPLE, v0935.SEED_KL_SPLIT, chat50_reqs,
    )
    del qtok

    wt2_lines = json.loads((dd / "wikitext2_raw_test.json").read_text(encoding="utf-8"))
    wt2_all = gtok.encode("\n\n".join(x for x in wt2_lines if str(x).strip()), add_special_tokens=False)
    wt2_raw = [wt2_all[i : i + gp_mod.WT2_SEQ_LEN] for i in range(0, min(len(wt2_all) - gp_mod.WT2_SEQ_LEN, gp_mod.WT2_MAX_CHUNKS * gp_mod.WT2_SEQ_LEN), gp_mod.WT2_SEQ_LEN)]
    wt2_bos = [[BOS_ID] + ch[:-1] for ch in wt2_raw]

    ans_arr = np.asarray([r["ans_tid"] for r in records], dtype=np.int64)
    cmp_arr = np.asarray([r["comp_tid"] for r in records], dtype=np.int64)
    mid_arr = np.asarray([r["mid_tid"] for r in records], dtype=np.int64)

    def _sum_st(t1_arr: np.ndarray) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for sn, idxs in slice_indices.items():
            ix = np.asarray(idxs, dtype=np.int64)
            st_ = t1_arr[ix]
            rec: dict[str, Any] = {"acc": round(float((st_ == ans_arr[ix]).mean()), 5), "said_comp": round(float((st_ == cmp_arr[ix]).mean()), 5), "said_other": round(float(((st_ != ans_arr[ix]) & (st_ != cmp_arr[ix])).mean()), 5)}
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
                tg = g1_mod.score_free_digit(replies[i], rr["ans_str"], rr["comp_str"], rr["mid_str"]) if is_d else g1_mod.score_free_word(replies[i], rr["ans_str"], rr["comp_str"], rr["classes_str"])
                if tg == "ans": ca += 1
                elif tg == "comp": cc += 1
                elif tg == "mid": cm += 1
                elif tg in ("no_number", "no_match"): cn_ += 1
            rec = {"acc": round(ca / n, 5), "said_comp": round(cc / n, 5), "said_other": round((n - ca - cc) / n, 5), "no_parse_rate": round(cn_ / n, 5)}
            if records[idxs[0]]["mid_str"] is not None:
                rec["said_mid"] = round(cm / n, 5)
            out[sn] = rec
        for dt in ("s2a", "s3a", "lk2_fresh", "lk3_fresh"):
            ks = [k for k in slice_indices if k.startswith(f"{dt}:")]
            out[f"{dt}:all_1280"] = {k: round(float(np.mean([out[c][k] for c in ks])), 5) for k in ("acc", "said_comp", "said_other", "no_parse_rate")}
        return out, hr.hexdigest()

    # Load SINGLE GPU model
    print(f"[MODEL] Loading google/gemma-4-E2B-it@{REV_E2B_IT[:12]}...", flush=True)
    model, lm, layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    sc_val = float(softcap)
    assert abs(sc_val - 30.0) < 1e-6
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, v0935.ALL_TOUCHED_LAYERS)

    # 1. Build/load strict zero-trained-family K-FAC factors for L24, L27, L29 (shared by arm & ctrl!)
    kfac_p = out_dir / "pb_kfac_no_overlap_all.pt"
    if kfac_p.exists():
        ck = torch.load(kfac_p, map_location="cpu", weights_only=True)
        noov_A = {int(k): v.float() for k, v in ck["A_all"].items()}
        noov_G = {tuple(map(int, k.split(":"))): v.float() for k, v in ck["G_all"].items()}
        kfac_meta = json.loads(str(ck["meta_json"]))
        del ck
        print(f"[K-FAC] Loaded cached {kfac_p.name}", flush=True)
    else:
        tf0 = time.time()
        print("[K-FAC] Accumulating strict 0-trained-family L24/L27/L29 K-FAC (wt2+chat+320 untrained guards, M=2)...", flush=True)
        cf_tks, _, cf_cuts = s0_mod.batch_greedy_with_cutoff(model, gtok, cf_prompts, tb_mod.CHAT_FISHER_MAX_NEW, 32, dev)
        cf_full = [p + r for p, r in zip(cf_prompts, cf_tks)]
        cf_plens = [len(p) for p in cf_prompts]
        del cf_tks

        gp_mod.set_gemma_attn_impl(model, "eager")
        c24_x = tb_mod.cache_single_token_prefix(lm, xs_noov_ids, 24, dev, batch_size=64)
        b24_w = tb_mod.cache_full_seq_prefix(lm, wt_fish, 24, dev, batch_size=8)
        b24_c = tb_mod.cache_full_seq_prefix(lm, cf_full, 24, dev, batch_size=8)
        A24, G24_all, fm24 = tb_mod.accumulate_true_fisher_kfac(
            lm, W_lm, sc_val, 24, [24, 27, 29], b24_w, b24_c, cf_plens, c24_x,
            mc_samples=2, seed=tb_mod.SEED_TB_FISHER_MC + 100, dev=dev,
        )
        del c24_x, b24_w, b24_c, cf_full
        need_heads = tuple(sorted(set(v0935.CHAT_OWN) | set(v0935.CTRL_CHAT_OWN)))
        noov_A = {li: A24[li].float().cpu().clone() for li in (24, 27, 29)}
        noov_G = {lh: G24_all[lh].float().cpu().clone() for lh in need_heads}
        del A24, G24_all
        gc.collect()
        torch.cuda.empty_cache()
        gp_mod.set_gemma_attn_impl(model, "sdpa")

        assert int(fm24["n_pos_A"]) == 2368 and int(fm24["n_guard_used"]) == 320, fm24
        kfac_meta = {**fm24, "chat_cuts": cf_cuts, "pool_hashes": pool_hashes, "elapsed_sec": round(time.time() - tf0, 2)}
        old_s2.atomic_torch_save(
            kfac_p,
            {
                "A_all": {str(k): v for k, v in noov_A.items()},
                "G_all": {f"{l}:{h}": v for (l, h), v in noov_G.items()},
                "meta_json": json.dumps(kfac_meta),
            },
        )
        print(f"  [K-FAC OK] saved {kfac_p.name} (n_pos={fm24['n_pos_A']}, guards={fm24['n_guard_used']}, {kfac_meta['elapsed_sec']}s)", flush=True)

    psd_audit = {
        "A": {f"L{li}": tc_mod.check_sym_psd(noov_A[li], f"noov_A[{li}]") for li in (24, 27, 29)},
        "G": {f"L{li}H{hi}": tc_mod.check_sym_psd(noov_G[(li, hi)], f"noov_G[{li}:{hi}]") for li, hi in sorted(noov_G)},
    }
    del wt_fish, cf_prompts, xs_noov_ids

    # Also load Test C 14-cell bundle for the 1-seed companion PROTECTED_BROAD_TESTCPOOL_s101
    bundle = torch.load(bundle_p, map_location="cpu", weights_only=True)
    tc_A = {int(k): v.float().clone() for k, v in bundle["A_all"].items()}
    tc_G = {tuple(map(int, k.split(":"))): v.float().clone() for k, v in bundle["G_all"].items()}
    tc_A_flu = {int(k): v.float().clone() for k, v in bundle["A_flu"].items()}
    tc_G_flu = {tuple(map(int, k.split(":"))): v.float().clone() for k, v in bundle["G_flu"].items()}
    del bundle

    # 2. Verified Step 2 chat_alone cache + chat50 parity
    s2_dir = v0935.default_out_dir()
    chat_rec = json.loads((s2_dir / "eval_chat_alone.json").read_text(encoding="utf-8"))
    t1_p0 = np.load(s2_dir / "preds_chat_alone_pri.npy").astype(np.int64)
    cc_0, ref_chat_cache = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, None)
    assert cc_0["replies_sha256"] == chat_rec["chat_cost_50"]["replies_sha256"]
    _, base_cls_map = v0935.summarize_g1h_for_preds(t1_p0, slice_indices, aux["g1h_metas"], gtok, None)
    u_wt2_bos = float(chat_rec["wt2_bos_nll"])
    u_wt2_raw = float(chat_rec["wt2_raw_nll"])
    dev_ref_raw = old_s2.build_local_dev_ref_cache(lm, W_lm, softcap, kl_dv_raw, PAD_ID, dev, batch_size=4)
    dev_ref_tpl = old_s2.build_local_dev_ref_cache(lm, W_lm, softcap, kl_dv_tpl, PAD_ID, dev, batch_size=4)

    def _eval_e2() -> dict[str, Any]:
        e2_out: dict[str, Any] = {}
        for ek, ed in aux["e2_cells"].items():
            at = np.asarray(ed["ans_tids"], dtype=np.int64)
            ct = np.asarray(ed["comp_tids"], dtype=np.int64)
            e2_out[ek] = {}
            for fm, ik in (("primary", "ids_pri"), ("raw", "ids_raw"), ("q_near", "ids_q_near")):
                t1, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, ed[ik], PAD_ID, d10_tids, batch_size=32)
                e2_out[ek][fm] = {"acc": round(float((t1 == at).mean()), 5), "said_comp": round(float((t1 == ct).mean()), 5), "non_digit": round(float(np.mean([int(x) not in d10_set for x in t1])), 5)}
        return e2_out

    # 3. Train & eval 6 primary deltas + 1 TestC-pool s101 companion
    jobs = (
        [("PROTECTED_BROAD", s, v0935.CHAT_OWN, noov_A, noov_G, "no_overlap_2368") for s in v0935.SEEDS_3]
        + [("CTRL_PROTECTED_BROAD", s, v0935.CTRL_CHAT_OWN, noov_A, noov_G, "no_overlap_2368") for s in v0935.SEEDS_3]
        + [("PROTECTED_BROAD_TESTCPOOL", 101, v0935.CHAT_OWN, tc_A, tc_G, "testc_14cell_3168")]
    )
    out_recs: dict[str, list[dict[str, Any]]] = {"PROTECTED_BROAD": [], "CTRL_PROTECTED_BROAD": [], "PROTECTED_BROAD_TESTCPOOL": []}
    for ji, (gn, s, heads, Am, Gm, pool_tag) in enumerate(jobs, 1):
        an = f"{gn}_s{s}"
        dp = out_dir / f"delta_{an}.pt"
        ep = out_dir / f"eval_{an}.json"
        pp = out_dir / f"preds_{an}_pri.npy"

        if dp.exists():
            dsha = old_s2.sha256_file(dp)
            pay = torch.load(dp, map_location="cpu", weights_only=True)
            tmeta = json.loads(str(pay["meta_json"]))
            print(f"[TRAIN SKIP {ji}/7] {an}: cached (L2={tmeta['delta_l2']:.4f})", flush=True)
        else:
            print(f"[TRAIN {ji}/7] {an} pool={pool_tag} mu={FROZEN_MU:g} steps={FROZEN_STEPS}...", flush=True)
            tmeta = tc_mod.train_one_kfac_delta(
                an, gn, s, heads, broad_ids, broad_ans, Am, Gm,
                FROZEN_MU, FROZEN_STEPS, lm, W_lm, sc_val, orig_snap, dp,
                v0935.SEED_TRAIN_BASE_BROAD + s, dev,
                A_flu_cpu=tc_A_flu if heads == v0935.CHAT_OWN else None,
                G_flu_cpu=tc_G_flu if heads == v0935.CHAT_OWN else None,
            )
            dsha = old_s2.sha256_file(dp)
            print(f"  [SAVED] {dp.name} sha={dsha[:12]} L2={tmeta['delta_l2']:.4f} fpen={tmeta['final_fisher_pen_all']:.2e} ({tmeta['elapsed_train_sec']:.1f}s)", flush=True)

        loaded = False
        if ep.exists() and pp.exists():
            ec = json.loads(ep.read_text(encoding="utf-8"))
            if ec.get("schema_version") == EVAL_SCHEMA_VERSION and ec.get("delta_sha256") == dsha:
                out_recs[gn].append(ec)
                loaded = True
                print(f"[EVAL SKIP {ji}/7] {an}: cached", flush=True)

        if not loaded:
            te = time.time()
            ai = old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dp)
            iv = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(heads))
            assert iv["untargeted_q_o_and_donor_k_exact_match"] is True
            t1_p, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, pri_ids, PAD_ID, all_cls, batch_size=32)
            sc_p = _sum_st(t1_p)
            t1_r, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, raw_ids, PAD_ID, all_cls, batch_size=32)
            sc_r = _sum_st(t1_r)
            t1_q, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, qn_ids, PAD_ID, all_cls, batch_size=32)
            sc_q = _sum_st(t1_q)
            rep_f = g1_mod.batch_greedy_generate_gemma(model, gtok, fre_ids, max_new_tokens=16, batch_size=64, device=dev)
            sc_f, fre_sha = _sum_free(rep_f)
            del rep_f
            e2_r = _eval_e2()
            w_raw = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_raw, 64))
            w_bos = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_bos, 64))
            dk_r = old_s2.eval_dev_kl_gemma(lm, W_lm, softcap, dev_ref_raw, dev)
            dk_t = old_s2.eval_dev_kl_gemma(lm, W_lm, softcap, dev_ref_tpl, dev)
            cc_r, _ = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, ref_chat_cache)
            g1h_r, _ = v0935.summarize_g1h_for_preds(t1_p, slice_indices, aux["g1h_metas"], gtok, base_cls_map)
            old_s2.restore_q_weights_any_hd(lm, orig_snap)

            tmp_p = out_dir / f"preds_{an}_pri.tmp.npy"
            np.save(tmp_p, t1_p.astype(np.uint32))
            os.replace(tmp_p, pp)
            rec = {
                "schema_version": EVAL_SCHEMA_VERSION, "arm": an, "group": gn, "seed": s, "pool_tag": pool_tag,
                "heads": [f"L{l}H{h}" for l, h in heads], "delta_l2": tmeta["delta_l2"], "delta_sha256": dsha,
                "train_meta": tmeta, "apply_info": ai, "invariance": iv,
                "wt2_bos_nll": round(w_bos, 6), "d_wt2_bos_nll": round(w_bos - u_wt2_bos, 6),
                "wt2_raw_nll": round(w_raw, 6), "d_wt2_raw_nll": round(w_raw - u_wt2_raw, 6),
                "dev_kl_raw_bos": round(dk_r, 6), "dev_kl_template": round(dk_t, 6),
                "chat_cost_50": cc_r, "free_replies_sha256": fre_sha,
                "e2_tables": e2_r, "g1h_primary": g1h_r,
                "forms": {"primary": sc_p, "raw": sc_r, "free": sc_f, "q_near": sc_q},
                "elapsed_eval_sec": round(time.time() - te, 2),
            }
            old_s2.atomic_write_json(ep, rec)
            out_recs[gn].append(rec)
            ap = v0935.compute_aggregates(sc_p)
            print(
                f"  [EVAL {ji}/7 OK] {an}: W8={ap['WEAK_8']:.4f} W6={ap['WEAK_6']:.4f} "
                f"sV1={sc_p['scope_V1:py_nocmt']['acc']:.3f} sV2={sc_p['scope_V2:py_nocmt']['acc']:.3f} kv={sc_p['s3a:kv_log_not_recent']['acc']:.3f} | "
                f"acA={sc_p['c2:alias_chain:A']['acc']:.3f} acB={sc_p['c2:alias_chain:B']['acc']:.3f} | "
                f"fabB(tr)={sc_p['c2:func_arg_binding:B']['acc']:.3f} eibB(tr)={sc_p['c2:entity_in_box:B']['acc']:.3f} | "
                f"dWTb={rec['d_wt2_bos_nll']:+.5f} dWTr={rec['d_wt2_raw_nll']:+.5f} c50kl={cc_r['mean_kl_first32_full_vocab']:.6f} ({rec['elapsed_eval_sec']:.1f}s)",
                flush=True,
            )

    # 4. Eager original-order alias_chain:A/B line-level delta_alpha (all 7 deltas)
    gp_mod.set_gemma_attn_impl(model, "eager")
    eval_ac_ids = {fm: [pri_ids[i] for i in slice_indices[f"c2:alias_chain:{fm}"]] for fm in ("A", "B")}
    eval_ac_rpos = {
        fm: [s4_mod.locate_alias_chain_line_tokens(gtok, pri_ids[i], s4_mod.parse_alias_chain(raw_prompts[i], fm, str(records[i]["ans_str"]), str(records[i]["comp_str"]))) for i in slice_indices[f"c2:alias_chain:{fm}"]]
        for fm in ("A", "B")
    }
    def _ad(cur, base):
        return {
            "by_role": {k: round(cur["by_role"][k] - base["by_role"][k], 5) for k in sw_mod.ALL_SEM_ROLES},
            "by_slot": {k: round(cur["by_slot"][k] - base["by_slot"][k], 5) for k in ("slot_1", "slot_2", "slot_3", "slot_4")},
        }
    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    unt_att = {
        hnm: {
            fm: sw_mod._extract_eager_att_by_role_and_slot(lm, layers, eval_ac_ids[fm], eval_ac_rpos[fm], ("b", "c", "a", "d"), hset, dev, batch_size=32, check_softmax_sum=(hnm == "CHAT_OWN" and fm == "A"))
            for fm in ("A", "B")
        }
        for hnm, hset in (("CHAT_OWN", v0935.CHAT_OWN), ("CTRL_CHAT_OWN", v0935.CTRL_CHAT_OWN))
    }
    eval_ac_da: dict[str, Any] = {"untouched": unt_att, "groups": {}}
    for gn, seeds_l, hnm, hset in (
        ("PROTECTED_BROAD", v0935.SEEDS_3, "CHAT_OWN", v0935.CHAT_OWN),
        ("CTRL_PROTECTED_BROAD", v0935.SEEDS_3, "CTRL_CHAT_OWN", v0935.CTRL_CHAT_OWN),
        ("PROTECTED_BROAD_TESTCPOOL", (101,), "CHAT_OWN", v0935.CHAT_OWN),
    ):
        ps_d = {}
        for s in seeds_l:
            old_s2.apply_gemma_delta_any_hd(lm, orig_snap, out_dir / f"delta_{gn}_s{s}.pt")
            ps_d[f"s{s}"] = {
                fm: {"delta_alpha_signed": _ad(sw_mod._extract_eager_att_by_role_and_slot(lm, layers, eval_ac_ids[fm], eval_ac_rpos[fm], ("b", "c", "a", "d"), hset, dev, batch_size=32), unt_att[hnm][fm])}
                for fm in ("A", "B")
            }
        eval_ac_da["groups"][gn] = {
            "per_seed": ps_d,
            "mean_delta_by_role": {
                fm: {rk: round(float(np.mean([ps_d[f"s{s}"][fm]["delta_alpha_signed"]["by_role"][rk] for s in seeds_l])), 5) for rk in sw_mod.ALL_SEM_ROLES}
                for fm in ("A", "B")
            },
            "mean_delta_by_slot": {
                fm: {sk: round(float(np.mean([ps_d[f"s{s}"][fm]["delta_alpha_signed"]["by_slot"][sk] for s in seeds_l])), 5) for sk in ("slot_1", "slot_2", "slot_3", "slot_4")}
                for fm in ("A", "B")
            },
        }
    old_s2.restore_q_weights_any_hd(lm, orig_snap)

    del orig_snap, dev_ref_raw, dev_ref_tpl, ref_chat_cache, W_lm, lm_head, _norm, layers, lm, model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    resid_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB"

    # Assemble report (reusing tc_mod.summarize_group_recs)
    unt_pri = chat_rec["forms"]["primary"]
    unt_aggs = {fm: v0935.compute_aggregates(chat_rec["forms"][fm]) for fm in ("primary", "q_near", "raw", "free")}
    gs_arm = tc_mod.summarize_group_recs("PROTECTED_BROAD", v0935.CHAT_OWN, out_recs["PROTECTED_BROAD"], unt_aggs, u_wt2_bos, u_wt2_raw)
    gs_ctrl = tc_mod.summarize_group_recs("CTRL_PROTECTED_BROAD", v0935.CTRL_CHAT_OWN, out_recs["CTRL_PROTECTED_BROAD"], unt_aggs, u_wt2_bos, u_wt2_raw)
    gs_arm["mix"] = "BROAD_9600"
    gs_ctrl["mix"] = "BROAD_9600"
    gs_arm["frozen_config"] = {"name": "kfac_pen_mu2000_s500_no_overlap_2368", "mu": FROZEN_MU, "steps": FROZEN_STEPS, "lambda_kl": FROZEN_LAMBDA_KL, "pool_n_pos": 2368, "n_guard_used": 320}
    gs_ctrl["frozen_config"] = dict(gs_arm["frozen_config"])

    cb_arm = v0935.evaluate_cost_bars(unt_pri, [r["forms"]["primary"] for r in out_recs["PROTECTED_BROAD"]], [float(r["d_wt2_bos_nll"]) for r in out_recs["PROTECTED_BROAD"]], u_wt2_bos)
    cb_ctrl = v0935.evaluate_cost_bars(unt_pri, [r["forms"]["primary"] for r in out_recs["CTRL_PROTECTED_BROAD"]], [float(r["d_wt2_bos_nll"]) for r in out_recs["CTRL_PROTECTED_BROAD"]], u_wt2_bos)
    w8 = v0935.classify_target_and_verdict(unt_aggs["primary"]["WEAK_8"], [v0935.compute_aggregates(r["forms"]["primary"])["WEAK_8"] for r in out_recs["PROTECTED_BROAD"]], [v0935.compute_aggregates(r["forms"]["primary"])["WEAK_8"] for r in out_recs["CTRL_PROTECTED_BROAD"]], cb_arm["all_cost_bars_pass"], cb_arm["distinct_missed_labels"])
    w6 = v0935.classify_target_and_verdict(unt_aggs["primary"]["WEAK_6"], [v0935.compute_aggregates(r["forms"]["primary"])["WEAK_6"] for r in out_recs["PROTECTED_BROAD"]], [v0935.compute_aggregates(r["forms"]["primary"])["WEAK_6"] for r in out_recs["CTRL_PROTECTED_BROAD"]], cb_arm["all_cost_bars_pass"], cb_arm["distinct_missed_labels"])

    # Companion s101 compact summary
    cr1 = out_recs["PROTECTED_BROAD_TESTCPOOL"][0]
    cr1_agg = {fm: {k: round(float(v), 6) for k, v in v0935.compute_aggregates(cr1["forms"][fm]).items()} for fm in ("primary", "q_near", "raw", "free")}
    cb_comp = v0935.evaluate_cost_bars(unt_pri, [cr1["forms"]["primary"]], [float(cr1["d_wt2_bos_nll"])], u_wt2_bos)
    comp_summary = {
        "label": "companion_testc_14cell_pool_s101",
        "pool_n_pos": 3168,
        "delta_sha256": cr1["delta_sha256"],
        "delta_l2": cr1["delta_l2"],
        "fisher_pen_all": cr1["train_meta"]["final_fisher_pen_all"],
        "aggregates_by_form": cr1_agg,
        "dWT2_with_BOS": cr1["d_wt2_bos_nll"],
        "dWT2_without_BOS": cr1["d_wt2_raw_nll"],
        "chat50": cr1["chat_cost_50"],
        "n_missed_cost_bars": cb_comp["n_missed_cost_bars"],
        "missed_cost_bars": cb_comp["distinct_missed_labels"],
        "key_cells_primary": {c: cr1["forms"]["primary"][c]["acc"] for c in (
            "scope_V1:py_nocmt","scope_V2:py_nocmt","scope_V2:py_cmt","scope_V2:prose","s3a:kv_log_not_recent","s3a:kv_log_recent",
            "c2:alias_chain:A","c2:alias_chain:B","c2:func_arg_binding:A","c2:func_arg_binding:B",
            "c2:entity_in_box:A","c2:entity_in_box:B","c2:list_indexing:A","c2:list_indexing:B","c2:dict_lookup:A","c2:dict_lookup:B",
            "c2:var_shadowing:A","c2:var_shadowing:B","c2:pronoun_reference:B",
        )},
        "key_cells_q_near": {c: cr1["forms"]["q_near"][c]["acc"] for c in ("c2:alias_chain:A","c2:alias_chain:B","c2:func_arg_binding:A","c2:func_arg_binding:B")},
        "slot1_da_A": eval_ac_da["groups"]["PROTECTED_BROAD_TESTCPOOL"]["mean_delta_by_role"]["A"]["mid_prior_lit_line"],
        "slot1_da_B": eval_ac_da["groups"]["PROTECTED_BROAD_TESTCPOOL"]["mean_delta_by_role"]["B"]["mid_prior_lit_line"],
    }

    # 7-class held-out alias_chain:A/B + paired per-item bootstrap 95% CIs (func_arg_binding is TRAINED!)
    brng = np.random.default_rng(SEED_BOOT_PB)
    ac_bd: dict[str, Any] = {}
    ac_boot: dict[str, Any] = {}
    for fm in ("A", "B"):
        cn = f"c2:alias_chain:{fm}"
        ix = np.asarray(slice_indices[cn], dtype=np.int64)
        pm = [s4_mod.parse_alias_chain(raw_prompts[i], fm, str(records[i]["ans_str"]), str(records[i]["comp_str"])) for i in ix]
        ok_u = (t1_p0[ix] == ans_arr[ix]).astype(np.float64)
        ac_bd[cn] = {"untouched": s4_mod.classify_alias_chain_7class(t1_p0[ix], pm, tid_to_digit)}
        ac_boot[cn] = {}
        for gn in ("PROTECTED_BROAD", "CTRL_PROTECTED_BROAD"):
            ps = [np.load(out_dir / f"preds_{gn}_s{s}_pri.npy").astype(np.int64)[ix] for s in v0935.SEEDS_3]
            ac_bd[cn][gn] = {
                "pooled_480": s4_mod.classify_alias_chain_7class(np.concatenate(ps), pm * 3, tid_to_digit),
                "per_seed_frac_all": {f"s{v0935.SEEDS_3[k]}": s4_mod.classify_alias_chain_7class(ps[k], pm, tid_to_digit)["frac_of_all"] for k in range(3)},
            }
            s_oks = [(p == ans_arr[ix]).astype(np.float64) for p in ps]
            ac_boot[cn][gn] = {
                "seed_avg_per_item_n160": qc_mod.paired_item_boot(np.mean(s_oks, axis=0), ok_u, brng),
                "per_seed": {f"s{v0935.SEEDS_3[k]}": qc_mod.paired_item_boot(s_oks[k], ok_u, brng) for k in range(3)},
            }
        p_c1 = np.load(out_dir / "preds_PROTECTED_BROAD_TESTCPOOL_s101_pri.npy").astype(np.int64)[ix]
        ac_bd[cn]["PROTECTED_BROAD_TESTCPOOL_s101"] = s4_mod.classify_alias_chain_7class(p_c1, pm, tid_to_digit)

    # Head-to-head vs NARROW, BASE_HEADS, BROAD, CONSOLIDATE, LOOP_DISTILL, TESTC_KFAC, CTRL_TESTC_KFAC
    h2h = [
        build_h2h_row("NARROW", s2_rep["group_summaries"]["NARROW"], s2_rep["arm_readings"]["NARROW"]["cost_bars"], s2_rep["arm_readings"]["NARROW"]["weak_8"]["label"], unt_pri),
        build_h2h_row("BASE_HEADS", s2_rep["group_summaries"]["BASE_HEADS"], s2_rep["arm_readings"]["BASE_HEADS"]["cost_bars"], s2_rep["arm_readings"]["BASE_HEADS"]["weak_8"]["label"], unt_pri),
        build_h2h_row("BROAD", s2_rep["group_summaries"]["BROAD"], s2_rep["arm_readings"]["BROAD"]["cost_bars"], s2_rep["arm_readings"]["BROAD"]["weak_8"]["label"], unt_pri),
        build_h2h_row("CONSOLIDATE", s2_rep["group_summaries"]["CONSOLIDATE"], s2_rep["arm_readings"]["CONSOLIDATE"]["cost_bars"], s2_rep["arm_readings"]["CONSOLIDATE"]["weak_8"]["label"], unt_pri),
        build_h2h_row("LOOP_DISTILL", pc_rep["group_summaries"]["LOOP_DISTILL"], pc_rep["cost_bars"], pc_rep["verdict_weak_8"]["label"], unt_pri),
        build_h2h_row("TESTC_KFAC", tc_rep["group_summaries"]["TESTC_KFAC"], tc_rep["cost_bars_arm"], tc_rep["verdict_weak_8"]["label"], unt_pri),
        build_h2h_row("CTRL_TESTC_KFAC", tc_rep["group_summaries"]["CTRL_TESTC_KFAC"], tc_rep["cost_bars_ctrl_reference"], "CTRL_REF", unt_pri),
        build_h2h_row("PROTECTED_BROAD", gs_arm, cb_arm, w8["label"], unt_pri),
        build_h2h_row("CTRL_PROTECTED_BROAD", gs_ctrl, cb_ctrl, "CTRL_REF", unt_pri),
    ]
    arm_row, ctrl_row = h2h[-2], h2h[-1]
    arm_minus_ctrl = {
        k: round(float(arm_row[k]) - float(ctrl_row[k]), 6)
        for k in ("WEAK_8", "WEAK_6", "sV1_nc", "sV2_nc", "kv_nr", "acA_heldout", "acB_heldout", "acA_q_near", "acB_q_near", "fabA", "fabB", "fabB_q_near", "eibB", "vsA", "vsB", "dWT2_with_BOS", "dWT2_without_BOS", "chat50_kl_full")
    }

    # Locked half-bars on held-out alias_chain:A/B ONLY (func_arg_binding is trained in BROAD_9600!)
    acA_d = round(float(unt_pri["c2:alias_chain:A"]["acc"]) - float(gs_arm["cell_means_primary"]["c2:alias_chain:A"]["mean"]), 5)
    acB_d = round(float(unt_pri["c2:alias_chain:B"]["acc"]) - float(gs_arm["cell_means_primary"]["c2:alias_chain:B"]["mean"]), 5)
    heldout_bars = {
        "note": "func_arg_binding, entity_in_box, list_indexing, dict_lookup are TRAINED in BROAD_9600; held-out read is STAY_OUT_8 / alias_chain:A/B ONLY.",
        "c2:alias_chain:A_drop": acA_d,
        "c2:alias_chain:A_half_bar": 0.228125,
        "c2:alias_chain:A_below_half": acA_d < 0.228125,
        "c2:alias_chain:B_drop": acB_d,
        "c2:alias_chain:B_half_bar": 0.160415,
        "c2:alias_chain:B_below_half": acB_d < 0.160415,
        "max_stayout_drop_arm": float(cb_arm["stay_out_8"]["max_observed_drop_mean"]),
        "max_stayout_drop_ctrl": float(cb_ctrl["stay_out_8"]["max_observed_drop_mean"]),
        "all_step2_cost_bars_pass_arm": bool(cb_arm["all_cost_bars_pass"]),
        "all_step2_cost_bars_pass_ctrl": bool(cb_ctrl["all_cost_bars_pass"]),
        "dWT2_bos_le_001_arm": gs_arm["dWT2_with_BOS"]["mean"] <= 0.01 + 1e-12,
    }

    report: dict[str, Any] = {
        "status": "OK",
        "experiment": "GEMMA4_E2B_IT_PROTECTED_BROAD_3SEED",
        "authority_ref": "AUTHOR'S NOTE 16:13 PT Sec 4(b) + 17:00 PT Queue D",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "upstream_hashes": {"step2": EXPECTED_STEP2_SHA, "partc": EXPECTED_PARTC_SHA, "testc": EXPECTED_TESTC_SHA, "bundle": EXPECTED_BUNDLE_SHA, "broad_9600_ids": broad_ids_sha},
        "broad_9600_trained_ftag_counts": broad_ftag_counts,
        "protection_pool_overlap_audit": pool_audit,
        "kfac_meta": kfac_meta,
        "kfac_psd_audit": psd_audit,
        "frozen_config": {"mu": FROZEN_MU, "steps": FROZEN_STEPS, "lambda_kl": FROZEN_LAMBDA_KL, "rng_seeds": [v0935.SEED_TRAIN_BASE_BROAD + s for s in v0935.SEEDS_3], "custom_grad_hooks": False},
        "verdict_weak_8": w8,
        "verdict_weak_6": w6,
        "heldout_alias_chain_bars_only": heldout_bars,
        "cost_bars_arm": cb_arm,
        "cost_bars_ctrl_reference": cb_ctrl,
        "heldout_alias_chain_7class_primary": ac_bd,
        "heldout_alias_chain_paired_boot_primary": ac_boot,
        "eval_alias_chain_line_delta_alpha_eager": eval_ac_da,
        "companion_testc_14cell_pool_s101": comp_summary,
        "head_to_head_primary": h2h,
        "arm_minus_ctrl_two_sided_diff": arm_minus_ctrl,
        "group_summaries": {"PROTECTED_BROAD": gs_arm, "CTRL_PROTECTED_BROAD": gs_ctrl},
        "wording_locks": {
            "func_arg_binding_trained": "func_arg_binding is trained in BROAD_9600; report as trained, NOT generalization.",
            "overlap_lock_1231": tc_mod.WORDING_LOCK_1231,
            "alias_chain_lock_1613": "Not general or order-invariant chaining; untouched scores 0.00 when b moves after a.",
        },
        "open_book_disclaimer": "OPEN-BOOK SCORES ONLY: exploratory Gemma-4-E2B-it run, stays out of paper/. Never report as coding results.",
        "zero_text_stored": True,
        "script_sha256": old_s2.sha256_file(Path(__file__).resolve()),
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    sw_mod.assert_zero_raw_text_in_json(report, [raw_prompts[i] for i in slice_indices["c2:alias_chain:A"][:5]])
    out_p = Path(args.report)
    old_s2.atomic_write_json(out_p, report)
    print(f"[DONE] Wrote {out_p} ({out_p.stat().st_size} B, sha256={old_s2.sha256_file(out_p)})")
    print(
        f"  PROTECTED_BROAD (no-ov 2368): W8={w8['rep_mean']:.5f}({w8['label']}) W6={w6['rep_mean']:.5f}({w6['label']}) | "
        f"acA={gs_arm['cell_means_primary']['c2:alias_chain:A']['mean']:.4f}(drop {acA_d:+.4f}) "
        f"acB={gs_arm['cell_means_primary']['c2:alias_chain:B']['mean']:.4f}(drop {acB_d:+.4f}) | "
        f"dWTb={gs_arm['dWT2_with_BOS']['mean']:+.5f} dWTr={gs_arm['dWT2_without_BOS_companion']['mean']:+.5f} "
        f"c50kl={gs_arm['chat_cost_50_mean']['mean_kl_first32_full_vocab_mean']:.6f} miss={cb_arm['n_missed_cost_bars']} {cb_arm['distinct_missed_labels']}"
    )
    print(f"  COMPANION TESTCPOOL_s101: W8={cr1_agg['primary']['WEAK_8']:.5f} W6={cr1_agg['primary']['WEAK_6']:.5f} acA={comp_summary['key_cells_primary']['c2:alias_chain:A']:.4f} acB={comp_summary['key_cells_primary']['c2:alias_chain:B']:.4f} miss={cb_comp['n_missed_cost_bars']} {cb_comp['distinct_missed_labels']}")
    print(f"  post_unload_vram_mb={resid_mb:.2f} elapsed_sec={report['elapsed_sec']:.2f}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Queue D: PROTECTED_BROAD (BROAD_9600 + frozen K-FAC).")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--out-dir", type=str, default=str(default_out_dir()))
    ap.add_argument("--report", type=str, default=str(default_report_path()))
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
