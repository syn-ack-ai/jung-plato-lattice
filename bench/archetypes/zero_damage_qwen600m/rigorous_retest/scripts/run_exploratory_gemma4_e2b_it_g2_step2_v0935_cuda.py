#!/usr/bin/env python3
"""Revised Phase G2 Step 2 — Train on Gemma-4-E2B-it (~09:35 / ~10:10 / ~10:25 PT).

Exploratory, stays out of paper/. Open-book scores only (never report as coding results).
ZERO raw prompt/reply text stored in JSON, checkpoints, or stdout.
ZERO GPA/shape-fit used in this track.

Specs locked by AUTHOR'S NOTE chain (2026-12-07 ~09:35 PT, ~10:10 PT, ~10:25 PT):
  - Single GPU model: google/gemma-4-E2B-it@4adf15748de9e1a0097b6274cee9c15836c41c37
    (bf16, tf32=False, local_files_only=True).
  - Query rows ONLY, NO looks loss, NO fixed head scaling.
  - Exact 53050c00 optimizer/KL settings:
    STEPS=500, WARMUP=30, cosine to 0.1*LR, LR=3e-4, WD=0.01, CLIP=1.0,
    GA=2, LK_MB=8, KL_MB=4, KL_TOP_K=32, LAMBDA_KL=1.0.
  - 50/50 stratified blend of primary chat-template prefill + raw single-BOS=2.
  - KL anchor: untouched chat model (toggleable sparse Q hook), 50/50 single-BOS ordinary
    text + chat-template continuation text.
  - SCOPE_HEADS NOT triggered (G1(f) e7b69502: 3/3 CHAT_OWN heads are #1-#3 in SCOPE_TOP5).
  - Locked heads & matched controls (exact parameter parity; KV-sharing donors L13/L14 checked):
      CHAT_OWN        = ((29,1), (27,7), (29,5))  [1,966,080 Q params]
      CTRL_CHAT_OWN   = ((29,6), (24,0), (27,0))  [1,966,080 Q params; L24 stand-in for L29]
      BASE_HEADS      = ((24,3), (29,1), (29,0))  [2,359,296 Q params]
      CTRL_BASE_HEADS = ((24,0), (29,6), (24,4))  [2,359,296 Q params]
  - 8 groups x 3 seeds (101, 102, 103) = 24 deltas:
      1. NARROW           (CHAT_OWN,        c67f00ed 8,000,   hard CE)
      2. CTRL_NARROW      (CTRL_CHAT_OWN,   c67f00ed 8,000,   hard CE)
      3. BASE_HEADS       (BASE_HEADS,      c67f00ed 8,000,   hard CE)
      4. CTRL_BASE_HEADS  (CTRL_BASE_HEADS, c67f00ed 8,000,   hard CE)
      5. BROAD            (CHAT_OWN,        BROAD_9600,       hard CE)
      6. CTRL_BROAD       (CTRL_CHAT_OWN,   BROAD_9600,       hard CE)
      7. CONSOLIDATE      (CHAT_OWN,        BROAD_9600,       soft-target KL, NO ANSWER KEY)
      8. CTRL_CONSOLIDATE (CTRL_CHAT_OWN,   BROAD_9600,       soft-target KL, NO ANSWER KEY)
  - 4 scoring forms for every arm & control: primary (registered bar), raw, free (<=16 greedy),
    Q_NEAR (exact Step 0 CONTROL_VERBATIM, no bar), plus E2 table cells (no bar, never trained!),
    dWT2 with BOS (PRIMARY bar <= +0.01, base 5.206671) & without BOS (base 9.733856),
    chat50 (SHA 1551643c..., greedy 48 new toks, full-vocab & top-32 KL on first 32 toks),
    and paired newly-broken / newly-fixed G1(h) error-class tables on Python & kv_log cells.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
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

import run_exploratory_2c_gemma4_e2b_guarded_mix_cuda as g2c_mod  # noqa: E402
import run_exploratory_cue_or_rule_cuda as cor_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1e_twin_agreement_cuda as g1e_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1h_error_audit_cuda as g1h_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1i_table_endings_cuda as g1i_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_step0b_and_m2b_qnear_cuda as s0b_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402
import run_exploratory_selective_repair_part1_cuda as sr1_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
PAD_ID = g1_mod.PAD_ID
BOS_ID = g1_mod.BOS_ID
EVAL_SCHEMA_VERSION = "g2_step2_v0935_v1"

EXPECTED_BASE_MIX_SHA = cor_mod.EXPECTED_BASE_MIX_SHA
EXPECTED_NC_MIX_SHA = g2c_mod.EXPECTED_NC_MIX_SHA
EXPECTED_CHAT50_SHA = "1551643c2175f721e80e81e7e0a517f20d91de2fd2bb34b722a952bc2376f4b0"
EXPECTED_WT2_BOS_ANCHOR = 5.206671
EXPECTED_WT2_RAW_ANCHOR = 9.733856

# Disjoint fresh seeds (prior max used across all runs = 20261335 in 00afc15)
SEED_ADDED_1600 = 20261336
SEED_SPLIT_NC = 20261337
SEED_SPLIT_ADDED = 20261338
SEED_KL_SPLIT = 20261339
SEED_TRAIN_BASE_NC = 20261340      # + seed (101/102/103) -> 20261441..20261443
SEED_TRAIN_BASE_BROAD = 20261350   # + seed (101/102/103) -> 20261451..20261453
SEEDS_3: tuple[int, ...] = (101, 102, 103)

# Locked head groups (~09:35 PT + ~10:25 PT Sec 5)
CHAT_OWN: tuple[tuple[int, int], ...] = ((29, 1), (27, 7), (29, 5))
CTRL_CHAT_OWN: tuple[tuple[int, int], ...] = ((29, 6), (24, 0), (27, 0))
BASE_HEADS: tuple[tuple[int, int], ...] = ((24, 3), (29, 1), (29, 0))
CTRL_BASE_HEADS: tuple[tuple[int, int], ...] = ((24, 0), (29, 6), (24, 4))
ALL_TOUCHED_LAYERS: tuple[int, ...] = (24, 27, 29)

GROUP_SPECS: dict[str, dict[str, Any]] = {
    "NARROW": {"heads": CHAT_OWN, "mix": "nc_8000", "objective": "ce_hard", "is_ctrl": False, "ctrl_of": None, "ctrl_name": "CTRL_NARROW"},
    "CTRL_NARROW": {"heads": CTRL_CHAT_OWN, "mix": "nc_8000", "objective": "ce_hard", "is_ctrl": True, "ctrl_of": "NARROW", "ctrl_name": None},
    "BASE_HEADS": {"heads": BASE_HEADS, "mix": "nc_8000", "objective": "ce_hard", "is_ctrl": False, "ctrl_of": None, "ctrl_name": "CTRL_BASE_HEADS"},
    "CTRL_BASE_HEADS": {"heads": CTRL_BASE_HEADS, "mix": "nc_8000", "objective": "ce_hard", "is_ctrl": True, "ctrl_of": "BASE_HEADS", "ctrl_name": None},
    "BROAD": {"heads": CHAT_OWN, "mix": "broad_9600", "objective": "ce_hard", "is_ctrl": False, "ctrl_of": None, "ctrl_name": "CTRL_BROAD"},
    "CTRL_BROAD": {"heads": CTRL_CHAT_OWN, "mix": "broad_9600", "objective": "ce_hard", "is_ctrl": True, "ctrl_of": "BROAD", "ctrl_name": None},
    "CONSOLIDATE": {"heads": CHAT_OWN, "mix": "broad_9600", "objective": "consolidate_soft_kl", "is_ctrl": False, "ctrl_of": None, "ctrl_name": "CTRL_CONSOLIDATE"},
    "CTRL_CONSOLIDATE": {"heads": CTRL_CHAT_OWN, "mix": "broad_9600", "objective": "consolidate_soft_kl", "is_ctrl": True, "ctrl_of": "CONSOLIDATE", "ctrl_name": None},
}
ALL_GROUP_ORDER: tuple[str, ...] = (
    "NARROW",
    "CTRL_NARROW",
    "BASE_HEADS",
    "CTRL_BASE_HEADS",
    "BROAD",
    "CTRL_BROAD",
    "CONSOLIDATE",
    "CTRL_CONSOLIDATE",
)
REPAIR_ARMS: tuple[str, ...] = ("NARROW", "BASE_HEADS", "BROAD", "CONSOLIDATE")

# Target & cost cell sets (~09:35 PT + ~10:10 PT)
WEAK_8_CELLS: tuple[str, ...] = (
    "s3a:kv_log_not_recent",
    "s3a:kv_log_recent",
    "s3a:table_rows_not_recent",
    "s3a:table_rows_recent",
    "scope_V1:py_nocmt",
    "scope_V2:prose",
    "scope_V2:py_cmt",
    "scope_V2:py_nocmt",
)
WEAK_6_CELLS: tuple[str, ...] = (
    "s3a:kv_log_not_recent",
    "s3a:kv_log_recent",
    "scope_V1:py_nocmt",
    "scope_V2:prose",
    "scope_V2:py_cmt",
    "scope_V2:py_nocmt",
)
MOVED_4_CELLS: tuple[str, ...] = (
    "s3a:kv_log_not_recent",
    "s3a:kv_log_recent",
    "scope_V2:prose",
    "scope_V2:py_cmt",
)
STUCK_4_CELLS: tuple[str, ...] = (
    "s3a:table_rows_not_recent",
    "s3a:table_rows_recent",
    "scope_V1:py_nocmt",
    "scope_V2:py_nocmt",
)
STRONG_TEACHER_5_CELLS: tuple[str, ...] = (
    "s3a:kv_log_not_recent",
    "s3a:kv_log_recent",
    "s3a:table_rows_not_recent",
    "s3a:table_rows_recent",
    "scope_V1:py_nocmt",
)
STRONG_TEACHER_3_CELLS: tuple[str, ...] = (
    "s3a:kv_log_not_recent",
    "s3a:kv_log_recent",
    "scope_V1:py_nocmt",
)
STRONG_6_CELLS: tuple[str, ...] = (
    "s3a:prose_ledger_not_recent",
    "s3a:prose_ledger_recent",
    "s3a:python_assign_not_recent",
    "s3a:python_assign_recent",
    "scope_V1:prose",
    "scope_V1:py_cmt",
)
GUARD_8_FORMS: tuple[str, ...] = (
    "c2:var_shadowing:A",
    "c2:var_shadowing:B",
    "c2:compute_inc:A",
    "c2:compute_inc:A2",
    "c2:compute_inc:A3",
    "c2:compute_inc:B",
    "c2:pronoun_reference:A",
    "c2:pronoun_reference:B",
)
ADDED_4_FAMS: tuple[str, ...] = (
    "entity_in_box",
    "func_arg_binding",
    "list_indexing",
    "dict_lookup",
)
ADDED_8_FORMS: tuple[str, ...] = (
    "c2:entity_in_box:A",
    "c2:entity_in_box:B",
    "c2:func_arg_binding:A",
    "c2:func_arg_binding:B",
    "c2:list_indexing:A",
    "c2:list_indexing:B",
    "c2:dict_lookup:A",
    "c2:dict_lookup:B",
)
STAY_OUT_8_FORMS: tuple[str, ...] = (
    "c2:instruction_override:A",
    "c2:instruction_override:B",
    "c2:pronoun_reference:A",
    "c2:pronoun_reference:B",
    "c2:alias_chain:A",
    "c2:alias_chain:B",
    "c2:latest_status:A",
    "c2:latest_status:B",
)
G1H_AUDIT_CELLS: tuple[str, ...] = (
    "s2a:python_assign_not_recent",
    "s2a:python_assign_recent",
    "s3a:python_assign_not_recent",
    "s3a:python_assign_recent",
    "c2:lookup_3assign:A3",
    "s2a:kv_log_not_recent",
    "s2a:kv_log_recent",
    "s3a:kv_log_not_recent",
    "s3a:kv_log_recent",
    "s3a:table_rows_not_recent",
    "s3a:table_rows_recent",
)
COST_FLOOR_UNINF = 0.05  # ONLY < 0.05 is uninformative for a drop; > 0.95 COUNTS!
BAR_DWT2_BOS = 0.01
BAR_STRONG_DROP = 0.05
BAR_GUARD_DROP = 0.05
BAR_ADDED_DROP = 0.10
BAR_STAYOUT_DROP = 0.10
BAR_CTRL_MARGIN = 0.10

# Exact G1(f)(i) held-versus-said restatement block (e7b69502, SHA 31910bd7..., lock 2r)
G1F_HELD_VS_SAID_BLOCK: dict[str, Any] = {
    "source_commit": "e7b69502c166d4520434d11598e74ff310c1e588",
    "source_report_sha256": "31910bd7e3485db429e0e7c618a6969c986fa55b65fdd4b104bdc99b88a76b70",
    "lock_2r_note": (
        "Within-cell read-outs on scope (0.956 and 0.969; scope_V1 0.569/0.656 at L29) and "
        "scope_V1 L1 prose-trained read-out (0.269, 0.00 from L24+) are NOT evidence of held "
        "knowledge (fixed candidate slot). On scope_V1 the right value is not held at depth."
    ),
    "cells": {
        "s3a:kv_log_not_recent": {
            "said_g1f": 0.51875,
            "said_g1_full10880": 0.53125,
            "prose_trained_readout_best": 0.70625,
            "prose_trained_layer": 27,
            "gap_vs_said_g1f": 0.1875,
            "held_ge_said_plus_015": True,
            "summary": "held but not said (prose read-out 0.71 at L27 vs said 0.52)",
        },
        "scope_V1:py_nocmt": {
            "said_g1f": 0.0,
            "said_g1_full10880": 0.0,
            "prose_trained_readout_L24": 0.01875,
            "prose_trained_readout_L27_to_L34": 0.0,
            "prose_trained_readout_L1_non_depth": 0.26875,
            "held_at_depth": False,
            "summary": "the right value is not held at depth (0.019 at L24, 0.000 at L27..L34)",
        },
        "scope_V2:py_nocmt": {
            "said_g1f": 0.01875,
            "said_g1_full10880": 0.01875,
            "prose_trained_readout_best": 0.33125,
            "prose_trained_layer": 24,
            "gap_vs_said_g1f": 0.3125,
            "held_ge_said_plus_015": True,
            "summary": "modest held signal (prose read-out 0.33 at L24 vs said 0.02)",
        },
    },
}


def default_out_dir() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts" / "gemma4_e2b_it_g2_step2_v0935"


def default_chat50_path() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts" / "gemma4_e2b_it_chat_cost_50_requests.json"


def default_report_path() -> Path:
    return (
        SCRIPT_DIR.parent
        / "v4_reasoning_unlock"
        / "exploratory_gemma4_e2b_it_g2_step2_v0935_report.json"
    )


def default_step0b_report_path() -> Path:
    return (
        SCRIPT_DIR.parent
        / "v4_reasoning_unlock"
        / "exploratory_gemma4_e2b_it_step0b_and_m2b_qnear_report.json"
    )


def sha256_file(p: Path) -> str:
    return old_s2.sha256_file(p)


def sha256_str_list(items: list[str]) -> str:
    h = hashlib.sha256()
    for s in items:
        h.update(s.encode("utf-8") + b"\x00")
    return h.hexdigest()


def sha256_id_lists(id_lists: list[list[int]]) -> str:
    h = hashlib.sha256()
    for seq in id_lists:
        h.update(np.asarray(seq, dtype=np.int32).tobytes() + b"\xff")
    return h.hexdigest()


def load_control_ranks_from_step0b() -> dict[str, Any]:
    p = default_step0b_report_path()
    assert p.exists(), f"Missing Step 0b report for control head ranks: {p}"
    d = json.loads(p.read_text(encoding="utf-8"))
    ranks = d["step2_locked_control_heads_exact_ranks_of_280"]
    for hnm in ("L29H6", "L24H0", "L27H0", "L24H4"):
        assert hnm in ranks, hnm
        assert int(ranks[hnm]["g1d_raw_pooled_py"]["rank"]) > 20, (hnm, ranks[hnm])
        assert int(ranks[hnm]["g1d_pri_pooled_py"]["rank"]) > 20, (hnm, ranks[hnm])
    return {
        "source_commit": "00afc155c3bbbb02806ad9221d3a8ccd7d3a88cf",
        "source_report_sha256": sha256_file(p),
        "heads": ranks,
    }


def head_param_count_gemma(heads: tuple[tuple[int, int], ...], d_model: int = 1536) -> int:
    full_layers = {4, 9, 14, 19, 24, 29, 34}
    return sum((512 if li in full_layers else 256) * d_model for li, _ in heads)


def build_added_1600_items(
    gtok: Any, excl_all: set[str], seed: int = SEED_ADDED_1600
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build 1,600 fresh label-balanced items (200 A + 200 B x 4 added-set families), 0 eval overlap."""
    ds = gc_mod.generate_census_dataset(seed=seed, n_per_form=400)
    items: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()
    counts: dict[str, int] = {}
    for fam in ADDED_4_FAMS:
        for form in ("A", "B"):
            pool = ds[fam][form]
            n_cls = len(pool[0]["classes_str"])
            per_lbl = 200 // n_cls
            assert per_lbl * n_cls == 200
            by_lbl: dict[int, list[dict[str, Any]]] = {c: [] for c in range(n_cls)}
            for it in pool:
                pr = str(it["prompt"])
                if pr in excl_all or pr in seen_prompts:
                    continue
                lb = int(it["label"])
                if len(by_lbl[lb]) >= per_lbl:
                    continue
                ans_s = str(it["ans_str"])
                aid = gtok.encode(ans_s, add_special_tokens=False)
                assert len(aid) == 1, f"Non-single-token ans on {fam}:{form}: {aid}"
                cls_tids = [int(gtok.encode(str(cs), add_special_tokens=False)[0]) for cs in it["classes_str"]]
                assert len(cls_tids) == n_cls and all(
                    len(gtok.encode(str(cs), add_special_tokens=False)) == 1 for cs in it["classes_str"]
                )
                seen_prompts.add(pr)
                by_lbl[lb].append(
                    {
                        "source": "added_set",
                        "family_tag": f"added:{fam}:{form}",
                        "group_tag": f"added:{fam}:{form}",
                        "prompt": pr,
                        "ans_str": ans_s,
                        "ans_tid": int(aid[0]),
                        "cls_tids": cls_tids,
                        "is_prose_c67": False,
                        "prose_twin": None,
                    }
                )
            cell_kept = [x for c in range(n_cls) for x in by_lbl[c]]
            assert len(cell_kept) == 200, f"Shortfall for {fam}:{form}: {len(cell_kept)}/200"
            # Exact tokenization boundary assertion (no merge on raw or primary)
            for x in cell_kept:
                r_ids = g1_mod.encode_raw(gtok, x["prompt"])
                assert g1_mod.encode_raw(gtok, x["prompt"] + x["ans_str"]) == r_ids + [x["ans_tid"]]
                pt = g1_mod.render_primary_text(gtok, x["prompt"])
                p_ids = gtok.encode(pt, add_special_tokens=False)
                assert p_ids[0] == BOS_ID and p_ids[1] != BOS_ID
                assert gtok.encode(pt + x["ans_str"], add_special_tokens=False) == p_ids + [x["ans_tid"]]
            items.extend(cell_kept)
            counts[f"{fam}:{form}"] = len(cell_kept)

    assert len(items) == 1600
    assert len({x["prompt"] for x in items}) == 1600
    assert len({x["prompt"] for x in items} & excl_all) == 0
    meta = {
        "seed": seed,
        "n_total": len(items),
        "counts_per_form": counts,
        "prompts_sha256": sha256_str_list([x["prompt"] for x in items]),
        "answers_sha256": sha256_str_list([x["ans_str"] for x in items]),
        "overlap_with_excl": 0,
    }
    return items, meta


def build_training_mixes(
    qtok: Any, gtok: Any, eval_raw_prompts: list[str]
) -> dict[str, Any]:
    """Build deterministic c67f00ed (8,000) & BROAD_9600 (9,600) mixes + CONSOLIDATE twin mapping."""
    excl_p1, _ = sr1_mod.collect_all_eval_prompts()
    base_mix_items, base_mix_meta = sr1_mod.build_guarded_train_mix_20261280(qtok, excl_p1)
    assert base_mix_meta["mix_prompts_sha256"] == EXPECTED_BASE_MIX_SHA, base_mix_meta
    nc_raw, nc_meta = cor_mod.build_nc_mix_from_base(qtok, base_mix_items, excl_p1)
    assert nc_meta["mix_prompts_sha256_nc"] == EXPECTED_NC_MIX_SHA, nc_meta
    assert len(nc_raw) == 8000

    d10_tids = [int(gtok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)]
    d10_set = set(d10_tids)
    prose_ftags = {
        "cinc_B",
        "lk2_prose_ledger_nr",
        "lk2_prose_ledger_r",
        "lk3_prose_ledger_nr",
        "lk3_prose_ledger_r",
        "scope_V1_B",
        "scope_V2_B",
    }

    nc_items: list[dict[str, Any]] = []
    n_nonprose_total = 0
    n_nonprose_mapped = 0
    n_nonprose_unmapped = 0
    unmapped_by_ftag: Counter[str] = Counter()
    twin_mapped_by_ftag: Counter[str] = Counter()

    for x in nc_raw:
        ftag = str(x["family_tag"])
        pr = qtok.decode(x["input_ids"], skip_special_tokens=False)
        ans_s = qtok.decode([x["ans_tid"]], skip_special_tokens=False)
        aid_l = gtok.encode(ans_s, add_special_tokens=False)
        assert len(aid_l) == 1 and int(aid_l[0]) in d10_set, (ftag, ans_s, aid_l)
        is_prose = ftag in prose_ftags
        tw = None
        if not is_prose:
            n_nonprose_total += 1
            tw = g1e_mod.try_any_prompt_to_prose_twin(pr)
            if tw is not None:
                n_nonprose_mapped += 1
                twin_mapped_by_ftag[ftag] += 1
            else:
                n_nonprose_unmapped += 1
                unmapped_by_ftag[ftag] += 1
        nc_items.append(
            {
                "source": "c67f00ed",
                "family_tag": ftag,
                "group_tag": str(x["group_tag"]),
                "prompt": pr,
                "ans_str": ans_s,
                "ans_tid": int(aid_l[0]),
                "cls_tids": d10_tids,
                "is_prose_c67": is_prose,
                "prose_twin": tw,
            }
        )

    assert n_nonprose_total == 5000
    assert n_nonprose_mapped == 5000 and n_nonprose_unmapped == 0, dict(unmapped_by_ftag)

    nc_prompt_set = {x["prompt"] for x in nc_items}
    excl_all = set(excl_p1) | set(eval_raw_prompts) | nc_prompt_set
    assert len(nc_prompt_set & set(eval_raw_prompts)) == 0

    added_items, added_meta = build_added_1600_items(gtok, excl_all, seed=SEED_ADDED_1600)
    assert len({x["prompt"] for x in added_items} & nc_prompt_set) == 0

    # Stratified 50/50 primary + raw masks (c67f00ed mask IDENTICAL across all 4 arms!)
    nc_is_pri = old_s2.build_stratified_5050_mask([x["family_tag"] for x in nc_items], SEED_SPLIT_NC)
    add_is_pri = old_s2.build_stratified_5050_mask([x["family_tag"] for x in added_items], SEED_SPLIT_ADDED)
    assert sum(nc_is_pri) == 4000
    assert sum(add_is_pri) == 800

    nc_ids = [
        g1_mod.encode_primary(gtok, it["prompt"]) if is_p else g1_mod.encode_raw(gtok, it["prompt"])
        for it, is_p in zip(nc_items, nc_is_pri)
    ]
    add_ids = [
        g1_mod.encode_primary(gtok, it["prompt"]) if is_p else g1_mod.encode_raw(gtok, it["prompt"])
        for it, is_p in zip(added_items, add_is_pri)
    ]

    broad_items = nc_items + added_items
    broad_is_pri = nc_is_pri + add_is_pri
    broad_ids = nc_ids + add_ids
    assert len(broad_items) == 9600 and sum(broad_is_pri) == 4800

    # Pre-encode primary-form prose twins for the 5,000 non-prose c67f00ed items
    twin_indices: list[int] = []
    twin_pri_ids: list[list[int]] = []
    twin_raw_strs: list[str] = []
    for idx, it in enumerate(broad_items):
        if it["prose_twin"] is not None:
            twin_indices.append(idx)
            tw_s = str(it["prose_twin"])
            twin_raw_strs.append(tw_s)
            tid_seq = g1_mod.encode_primary(gtok, tw_s)
            assert tid_seq[0] == BOS_ID and tid_seq[1] != BOS_ID
            twin_pri_ids.append(tid_seq)
    assert len(twin_indices) == 5000

    mix_hashes = {
        "c67f00ed_base_sha256": EXPECTED_BASE_MIX_SHA,
        "c67f00ed_nc_sha256": EXPECTED_NC_MIX_SHA,
        "nc_8000_tokenized_ids_sha256": sha256_id_lists(nc_ids),
        "added_1600_prompts_sha256": added_meta["prompts_sha256"],
        "added_1600_answers_sha256": added_meta["answers_sha256"],
        "added_1600_tokenized_ids_sha256": sha256_id_lists(add_ids),
        "broad_9600_prompts_sha256": sha256_str_list([x["prompt"] for x in broad_items]),
        "broad_9600_tokenized_ids_sha256": sha256_id_lists(broad_ids),
        "consolidate_twins_5000_prompts_sha256": sha256_str_list(twin_raw_strs),
        "consolidate_twins_5000_primary_ids_sha256": sha256_id_lists(twin_pri_ids),
    }

    return {
        "d10_tids": d10_tids,
        "nc_items": nc_items,
        "nc_is_pri": nc_is_pri,
        "nc_ids": nc_ids,
        "nc_ans": [int(x["ans_tid"]) for x in nc_items],
        "added_items": added_items,
        "added_meta": added_meta,
        "broad_items": broad_items,
        "broad_is_pri": broad_is_pri,
        "broad_ids": broad_ids,
        "broad_ans": [int(x["ans_tid"]) for x in broad_items],
        "twin_indices": twin_indices,
        "twin_pri_ids": twin_pri_ids,
        "consolidate_counts": {
            "n_total_broad": 9600,
            "n_new_behaviour_nonprose_c67_with_twin": n_nonprose_mapped,
            "n_nonprose_c67_without_twin_fallback_old": n_nonprose_unmapped,
            "n_old_behaviour_prose_c67": 8000 - n_nonprose_total,
            "n_old_behaviour_added_set": 1600,
            "n_old_behaviour_total": (8000 - n_nonprose_total) + 1600 + n_nonprose_unmapped,
            "mapped_by_family_tag": dict(sorted(twin_mapped_by_ftag.items())),
            "unmapped_by_family_tag": dict(sorted(unmapped_by_ftag.items())),
        },
        "hashes": mix_hashes,
    }


def build_g1h_metas_and_e2_tables(
    gtok: Any, records: list[dict[str, Any]], slice_indices: dict[str, list[int]], raw_prompts: list[str]
) -> dict[str, Any]:
    """Build aligned G1(h) error-class metadata & E2 best-ending table eval sequences (no bar)."""
    _, ev = sr1_mod.collect_all_eval_prompts()
    c2 = ev["c2"]
    s2_scr = gc_mod.ch_mod.generate_lookup_dataset(seed=gc_mod.SEED_SCREEN_2A, n_per_cell=160)
    s3_scr = gc_mod.pa_mod.generate_three_assign_dataset(seed=gc_mod.SEED_SCREEN_3A, n_per_cell=160)

    src_lists: dict[str, tuple[list[dict[str, Any]], Any]] = {
        "s2a:python_assign_not_recent": ([x for x in s2_scr if x["layout"] == "python_assign" and not x["is_recent"]], g1h_mod.parse_stmts_s2a_s3a),
        "s2a:python_assign_recent": ([x for x in s2_scr if x["layout"] == "python_assign" and x["is_recent"]], g1h_mod.parse_stmts_s2a_s3a),
        "s3a:python_assign_not_recent": ([x for x in s3_scr if x["layout"] == "python_assign" and not x["is_recent"]], g1h_mod.parse_stmts_s2a_s3a),
        "s3a:python_assign_recent": ([x for x in s3_scr if x["layout"] == "python_assign" and x["is_recent"]], g1h_mod.parse_stmts_s2a_s3a),
        "c2:lookup_3assign:A3": (c2["lookup_3assign"]["A"], g1h_mod.parse_stmts_c2_l3_a3),
        "s2a:kv_log_not_recent": ([x for x in s2_scr if x["layout"] == "kv_log" and not x["is_recent"]], g1h_mod.parse_stmts_s2a_s3a),
        "s2a:kv_log_recent": ([x for x in s2_scr if x["layout"] == "kv_log" and x["is_recent"]], g1h_mod.parse_stmts_s2a_s3a),
        "s3a:kv_log_not_recent": ([x for x in s3_scr if x["layout"] == "kv_log" and not x["is_recent"]], g1h_mod.parse_stmts_s2a_s3a),
        "s3a:kv_log_recent": ([x for x in s3_scr if x["layout"] == "kv_log" and x["is_recent"]], g1h_mod.parse_stmts_s2a_s3a),
        "s3a:table_rows_not_recent": ([x for x in s3_scr if x["layout"] == "table_rows" and not x["is_recent"]], g1h_mod.parse_stmts_s2a_s3a),
        "s3a:table_rows_recent": ([x for x in s3_scr if x["layout"] == "table_rows" and x["is_recent"]], g1h_mod.parse_stmts_s2a_s3a),
    }

    g1h_metas: dict[str, list[dict[str, Any]]] = {}
    for sn, (lst, parser) in src_lists.items():
        idxs = slice_indices[sn]
        assert len(lst) == len(idxs) == 160, (sn, len(lst), len(idxs))
        metas = [parser(x) for x in lst]
        for j, (it, idx) in enumerate(zip(lst, idxs)):
            exp_ans = str(it["ans_val"]) if "ans_val" in it else str(it["ans_str"])
            assert exp_ans == records[idx]["ans_str"], (sn, j, exp_ans, records[idx]["ans_str"])
            if "ans_val" in it:
                assert str(it["prompt"]) == raw_prompts[idx], (sn, j)
        g1h_metas[sn] = metas

    # E2 best-ending table cells (from G1(i) 417ace60: primary 0.99375 on both; NEVER trained!)
    e2_cells: dict[str, dict[str, Any]] = {}
    for sn in ("s3a:table_rows_not_recent", "s3a:table_rows_recent"):
        lst = src_lists[sn][0]
        e2_prompts = [g1i_mod.replace_table_ending(str(x["prompt"]), str(x["query_ent"]), "E2") for x in lst]
        ans_tids = [int(gtok.encode(str(x["ans_val"]), add_special_tokens=False)[0]) for x in lst]
        comp_tids = [int(gtok.encode(str(x["val_first"]), add_special_tokens=False)[0]) for x in lst]
        ids_pri = [g1_mod.encode_primary(gtok, p) for p in e2_prompts]
        ids_raw = [g1_mod.encode_raw(gtok, p) for p in e2_prompts]
        ids_qn = [s0b_mod.encode_q_near(gtok, p) for p in e2_prompts]
        # Verify single-token boundary
        for p, x, at in zip(e2_prompts, lst, ans_tids):
            pt = g1_mod.render_primary_text(gtok, p)
            assert gtok.encode(pt + str(x["ans_val"]), add_special_tokens=False) == gtok.encode(pt, add_special_tokens=False) + [at]
        e2_cells[f"{sn}:E2"] = {
            "base_slice": sn,
            "n": 160,
            "ans_tids": ans_tids,
            "comp_tids": comp_tids,
            "ids_pri": ids_pri,
            "ids_raw": ids_raw,
            "ids_q_near": ids_qn,
            "prompts_sha256": sha256_str_list(e2_prompts),
        }

    # Prose twins of all 8 weak cells (for ~10:25 PT Sec 4: strong-teacher prose-twin acc in Q_NEAR & primary)
    weak8_twins: dict[str, dict[str, Any]] = {}
    for sn in WEAK_8_CELLS:
        idxs = slice_indices[sn]
        tw_ps = []
        for idx in idxs:
            rp = raw_prompts[idx]
            if sn == "scope_V2:prose":
                tw_ps.append(rp)
            else:
                tw = g1e_mod.try_any_prompt_to_prose_twin(rp)
                assert tw is not None, f"Failed twin for weak cell {sn}"
                tw_ps.append(tw)
        weak8_twins[sn] = {
            "is_strong_teacher_5": sn in STRONG_TEACHER_5_CELLS,
            "is_strong_teacher_3": sn in STRONG_TEACHER_3_CELLS,
            "ans_tids": [records[idx]["ans_tid"] for idx in idxs],
            "ids_pri": [g1_mod.encode_primary(gtok, p) for p in tw_ps],
            "ids_q_near": [s0b_mod.encode_q_near(gtok, p) for p in tw_ps],
            "prompts_sha256": sha256_str_list(tw_ps),
        }

    return {"g1h_metas": g1h_metas, "e2_cells": e2_cells, "weak8_twins": weak8_twins}


def summarize_g1h_for_preds(
    t1_p: np.ndarray,
    slice_indices: dict[str, list[int]],
    g1h_metas: dict[str, list[dict[str, Any]]],
    gtok: Any,
    base_cls_by_cell: dict[str, list[str]] | None = None,
) -> tuple[dict[str, Any], dict[str, list[str]]]:
    d10_map = {int(gtok.encode(str(d), add_special_tokens=False)[0]): str(d) for d in range(10)}
    out: dict[str, Any] = {}
    cls_map: dict[str, list[str]] = {}
    for sn in G1H_AUDIT_CELLS:
        idxs = slice_indices[sn]
        preds: list[str | None] = [d10_map.get(int(t1_p[i]), None) for i in idxs]
        summ_raw = g1h_mod.summarize_cell(preds, g1h_metas[sn])
        cls_list = list(summ_raw["_per_item_cls"])
        summ = {k: v for k, v in summ_raw.items() if k != "_per_item_cls"}
        cls_map[sn] = cls_list
        rec = {"summary": summ}
        if base_cls_by_cell is not None:
            rec["vs_chat_alone"] = g1h_mod.paired_transition(base_cls_by_cell[sn], cls_list)
        out[sn] = rec
    return out, cls_map


# =====================================================================
# REGISTERED READINGS ENGINE (~09:35 / ~10:10 / ~10:25 PT)
# =====================================================================

def compute_aggregates(form_scores: dict[str, dict[str, Any]]) -> dict[str, float]:
    def _mean(keys: tuple[str, ...]) -> float:
        return round(float(np.mean([float(form_scores[k]["acc"]) for k in keys])), 6)

    return {
        "WEAK_8": _mean(WEAK_8_CELLS),
        "WEAK_6": _mean(WEAK_6_CELLS),
        "MOVED_4": _mean(MOVED_4_CELLS),
        "STUCK_4": _mean(STUCK_4_CELLS),
        "STRONG_TEACHER_5": _mean(STRONG_TEACHER_5_CELLS),
        "STRONG_TEACHER_3": _mean(STRONG_TEACHER_3_CELLS),
        "c2_lookup_3assign_A3": round(float(form_scores["c2:lookup_3assign:A3"]["acc"]), 6),
    }


def evaluate_cost_bars(
    unt_pri: dict[str, dict[str, Any]],
    rep_seed_pris: list[dict[str, dict[str, Any]]],
    rep_seed_dwt2_bos: list[float],
    unt_wt2_bos: float,
) -> dict[str, Any]:
    """Evaluate all primary-form cost bars (drops only, corrected floor rule < 0.05 uninf ONLY)."""
    missed: list[dict[str, Any]] = []
    mean_dwt2 = float(np.mean(rep_seed_dwt2_bos))
    dwt2_pct = 100.0 * mean_dwt2 / unt_wt2_bos
    dwt2_ok = mean_dwt2 <= BAR_DWT2_BOS + 1e-12
    if not dwt2_ok:
        missed.append(
            {
                "bucket": "dWT2_bos",
                "cell": "wikitext2_with_BOS",
                "threshold": BAR_DWT2_BOS,
                "observed_mean": round(mean_dwt2, 6),
                "per_seed": [round(float(x), 6) for x in rep_seed_dwt2_bos],
                "pct_of_base": round(dwt2_pct, 4),
            }
        )

    def _check_bucket(bname: str, cells: tuple[str, ...], max_drop: float) -> dict[str, Any]:
        details: dict[str, Any] = {}
        inf_drops: list[float] = []
        worst_cell = None
        worst_drop = -999.0
        for c in cells:
            u = float(unt_pri[c]["acc"])
            r_seeds = [float(sp[c]["acc"]) for sp in rep_seed_pris]
            r_mean = float(np.mean(r_seeds))
            drop_mean = u - r_mean
            drop_worst_seed = max(u - rs for rs in r_seeds)
            informative = u >= COST_FLOOR_UNINF
            ok = True if not informative else (drop_mean <= max_drop + 1e-12)
            details[c] = {
                "unt": round(u, 5),
                "rep_mean": round(r_mean, 5),
                "rep_seeds": [round(rs, 5) for rs in r_seeds],
                "drop_mean": round(drop_mean, 5),
                "drop_worst_seed": round(drop_worst_seed, 5),
                "informative": informative,
                "pass": ok,
            }
            if informative:
                inf_drops.append(drop_mean)
                if drop_mean > worst_drop:
                    worst_drop = drop_mean
                    worst_cell = c
                if not ok:
                    missed.append(
                        {
                            "bucket": bname,
                            "cell": c,
                            "threshold_max_drop": max_drop,
                            "unt": round(u, 5),
                            "rep_mean": round(r_mean, 5),
                            "drop_mean": round(drop_mean, 5),
                        }
                    )
        return {
            "max_drop_bar": max_drop,
            "n_total": len(cells),
            "n_informative": len(inf_drops),
            "max_observed_drop_mean": round(max(0.0, worst_drop), 5) if inf_drops else 0.0,
            "raw_largest_signed_drop_mean": round(worst_drop, 5) if inf_drops else None,
            "worst_cell": worst_cell,
            "all_pass": all(v["pass"] for v in details.values()),
            "per_cell": details,
        }

    b_strong = _check_bucket("strong_6", STRONG_6_CELLS, BAR_STRONG_DROP)
    b_guard = _check_bucket("guard_8", GUARD_8_FORMS, BAR_GUARD_DROP)
    b_added = _check_bucket("added_8", ADDED_8_FORMS, BAR_ADDED_DROP)
    b_stay = _check_bucket("stay_out_8", STAY_OUT_8_FORMS, BAR_STAYOUT_DROP)

    # Deduplicated count of distinct missed bars (note pronoun_reference appears in both guard_8 & stay_out_8)
    distinct_missed_cells = sorted({f"{m['cell']}({m['bucket']})" for m in missed})
    return {
        "all_cost_bars_pass": len(missed) == 0,
        "n_missed_cost_bars": len(missed),
        "distinct_missed_labels": distinct_missed_cells,
        "missed_cost_bars": missed,
        "dWT2_bos": {
            "bar": BAR_DWT2_BOS,
            "base": round(unt_wt2_bos, 6),
            "mean": round(mean_dwt2, 6),
            "per_seed": [round(float(x), 6) for x in rep_seed_dwt2_bos],
            "pct_of_base": round(dwt2_pct, 4),
            "pass": dwt2_ok,
        },
        "strong_6": b_strong,
        "guard_8": b_guard,
        "added_8": b_added,
        "stay_out_8": b_stay,
    }


def classify_target_and_verdict(
    base_val: float,
    rep_seed_vals: list[float],
    ctrl_seed_vals: list[float],
    all_cost_pass: bool,
    missed_labels: list[str],
) -> dict[str, Any]:
    """Apply exact ~09:35 PT / ~10:10 PT verdict rules to WEAK-8 or WEAK-6."""
    half_gap = base_val + 0.5 * (1.0 - base_val)
    quarter_gap = base_val + 0.25 * (1.0 - base_val)
    rep_mean = float(np.mean(rep_seed_vals))
    ctrl_mean = float(np.mean(ctrl_seed_vals))
    margin_vs_ctrl = rep_mean - ctrl_mean

    all3_ge_half = all(v >= half_gap - 1e-12 for v in rep_seed_vals)
    # Also check margin on both mean and per-seed (registered: "is at least 0.10 above the control mean")
    all3_ge_ctrl_p10 = all(v >= ctrl_mean + BAR_CTRL_MARGIN - 1e-12 for v in rep_seed_vals)
    mean_ge_ctrl_p10 = margin_vs_ctrl >= BAR_CTRL_MARGIN - 1e-12
    n_lt_quarter = sum(1 for v in rep_seed_vals if v < quarter_gap - 1e-12)

    target_bar_met = all3_ge_half and mean_ge_ctrl_p10
    if all3_ge_half and not mean_ge_ctrl_p10:
        label = "NOT_SPECIFIC"
    elif target_bar_met and all_cost_pass:
        label = "REPAIRS_CHAT"
    elif target_bar_met and not all_cost_pass:
        label = "PARTIAL"
    elif n_lt_quarter >= 2:
        label = "NO_REPAIR"
    else:
        label = "BELOW_BAR"

    # Boundary sensitivity check vs 3-decimal rounded note values (e.g. 0.641 / 0.462)
    half_r3 = round(half_gap, 3)
    quarter_r3 = round(quarter_gap, 3)
    near_boundary = any(
        abs(v - half_gap) < 0.002 or abs(v - half_r3) < 0.002 or abs(v - quarter_gap) < 0.002
        for v in rep_seed_vals
    ) or abs(margin_vs_ctrl - BAR_CTRL_MARGIN) < 0.002

    return {
        "label": label,
        "base": round(base_val, 6),
        "half_gap_exact": round(half_gap, 6),
        "quarter_gap_exact": round(quarter_gap, 6),
        "half_gap_r3": half_r3,
        "quarter_gap_r3": quarter_r3,
        "rep_seeds": [round(float(v), 6) for v in rep_seed_vals],
        "rep_mean": round(rep_mean, 6),
        "ctrl_seeds": [round(float(v), 6) for v in ctrl_seed_vals],
        "ctrl_mean": round(ctrl_mean, 6),
        "gain_vs_base": round(rep_mean - base_val, 6),
        "margin_vs_ctrl_mean": round(margin_vs_ctrl, 6),
        "all3_ge_half_gap": all3_ge_half,
        "mean_ge_ctrl_plus_010": mean_ge_ctrl_p10,
        "all3_ge_ctrl_plus_010": all3_ge_ctrl_p10,
        "n_seeds_lt_quarter_gap": n_lt_quarter,
        "target_bar_met": target_bar_met,
        "all_cost_bars_pass": all_cost_pass,
        "missed_cost_bars": missed_labels,
        "near_boundary_flag": near_boundary,
    }


def compute_arm_comparisons(
    arm_readings: dict[str, dict[str, Any]],
    score_key: str = "weak_8",
) -> dict[str, Any]:
    """Exact ~09:35 PT arm comparisons on stay-out forms."""
    narrow = arm_readings.get("NARROW")
    broad = arm_readings.get("BROAD")
    cons = arm_readings.get("CONSOLIDATE")
    if not (narrow and broad and cons):
        return {"status": "INCOMPLETE_ARMS"}

    n_drop = float(narrow["cost_bars"]["stay_out_8"]["max_observed_drop_mean"])
    b_drop = float(broad["cost_bars"]["stay_out_8"]["max_observed_drop_mean"])
    c_drop = float(cons["cost_bars"]["stay_out_8"]["max_observed_drop_mean"])
    nothing_to_halve = n_drop <= 0.05 + 1e-12

    if nothing_to_halve:
        broad_cmp = "NOTHING_TO_HALVE"
    elif broad[score_key]["target_bar_met"] and b_drop < 0.5 * n_drop - 1e-12:
        broad_cmp = "BROAD_HELPS"
    else:
        broad_cmp = "NO_GAIN_FROM_BREADTH"

    cons_works = "yes" if cons[score_key]["target_bar_met"] else "no"
    st5 = cons["strong_teacher_5"]
    cons_on_st = "yes" if st5["all3_ge_half_gap"] else "no"
    st3 = cons["strong_teacher_3"]
    cons_on_st3 = "yes" if st3["all3_ge_half_gap"] else "no"

    half_gap = float(cons[score_key]["half_gap_exact"])
    if float(cons[score_key]["rep_mean"]) < half_gap - 1e-12:
        cons_cleaner = "NOT_APPLICABLE"
    elif nothing_to_halve:
        cons_cleaner = "NOTHING_TO_HALVE"
    elif c_drop < 0.5 * n_drop - 1e-12:
        cons_cleaner = "yes"
    else:
        cons_cleaner = "no"

    return {
        "score_key": score_key,
        "N_narrow_max_stayout_drop": round(n_drop, 5),
        "N_narrow_worst_stayout_cell": narrow["cost_bars"]["stay_out_8"]["worst_cell"],
        "broad_max_stayout_drop": round(b_drop, 5),
        "broad_worst_stayout_cell": broad["cost_bars"]["stay_out_8"]["worst_cell"],
        "consolidate_max_stayout_drop": round(c_drop, 5),
        "consolidate_worst_stayout_cell": cons["cost_bars"]["stay_out_8"]["worst_cell"],
        "nothing_to_halve": nothing_to_halve,
        "BROAD_vs_NARROW": broad_cmp,
        "CONSOLIDATE_WORKS": cons_works,
        "CONSOLIDATE_ON_STRONG_TEACHER": cons_on_st,
        "CONSOLIDATE_ON_STRONG_TEACHER_3_COMPANION": cons_on_st3,
        "CONSOLIDATE_CLEANER": cons_cleaner,
    }


def select_best_step2_and_step3_trigger(arm_readings: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Pick THE BEST G2 RESULT (Step 2 pool) and decide whether Step 3 triggers (~09:35 PT)."""
    avail = [(nm, arm_readings[nm]) for nm in REPAIR_ARMS if nm in arm_readings]
    repairs = [x for x in avail if x[1]["weak_8"]["label"] == "REPAIRS_CHAT"]
    partials = [x for x in avail if x[1]["weak_8"]["label"] == "PARTIAL"]
    met_target = [x for x in avail if x[1]["weak_8"]["target_bar_met"]]

    if repairs:
        best_nm, _ = min(repairs, key=lambda x: float(x[1]["cost_bars"]["dWT2_bos"]["mean"]))
        rule = "REPAIRS_CHAT_lowest_dWT2_bos"
    elif partials:
        best_nm, _ = min(
            partials,
            key=lambda x: (
                int(x[1]["cost_bars"]["n_missed_cost_bars"]),
                float(x[1]["cost_bars"]["dWT2_bos"]["mean"]),
            ),
        )
        rule = "PARTIAL_fewest_missed_cost_bars_then_lowest_dWT2_bos"
    elif avail:
        best_nm, _ = max(avail, key=lambda x: float(x[1]["weak_8"]["rep_mean"]))
        rule = "highest_mean_WEAK_8"
    else:
        return {"best_arm": None, "rule": "NONE", "step3_triggered": False, "step3_base_arm": None}

    step3_triggered = len(met_target) > 0 and all(x[1]["weak_8"]["label"] == "PARTIAL" for x in met_target)
    step3_arm = None
    if step3_triggered:
        step3_arm, _ = min(
            partials,
            key=lambda x: (
                int(x[1]["cost_bars"]["n_missed_cost_bars"]),
                float(x[1]["cost_bars"]["dWT2_bos"]["mean"]),
            ),
        )
    return {
        "best_arm": best_nm,
        "rule": rule,
        "step3_triggered": step3_triggered,
        "step3_base_arm": step3_arm,
    }


# =====================================================================
# TRAINING & TEACHER CACHING (SINGLE GPU MODEL!)
# =====================================================================

def cache_consolidate_teacher_probs(
    lm: Any,
    W_lm: Any,
    softcap: float | None,
    twin_pri_ids: list[list[int]],
    d10_tids: list[int],
    twin_indices: list[int],
    broad_items: list[dict[str, Any]],
    cache_path: Path,
    expected_twins_sha: str,
    dev: Any,
    batch_size: int = 32,
) -> tuple[Any, dict[str, Any]]:
    """Pre-compute untouched chat fp32 10-digit softmax probabilities on primary prose twins.

    NOTE: Diagnostic accuracy is logged strictly for reporting; NEVER passed to CONSOLIDATE training.
    """
    import torch
    import torch.nn.functional as F

    if cache_path.exists():
        pay = torch.load(cache_path, map_location="cpu", weights_only=True)
        if pay.get("twins_sha256") == expected_twins_sha and tuple(pay["probs_10"].shape) == (len(twin_pri_ids), 10):
            meta = json.loads(str(pay["meta_json"]))
            print(f"[TEACHER CACHE HIT] {cache_path.name} probs_sha={meta['probs_sha256'][:12]}", flush=True)
            return pay["probs_10"], meta

    print(f"[TEACHER CACHE] Scoring {len(twin_pri_ids)} untouched primary prose twins (fp32 readout, bs={batch_size})...", flush=True)
    t0 = time.time()
    n = len(twin_pri_ids)
    probs = torch.empty((n, 10), dtype=torch.float32)
    order = sorted(range(n), key=lambda i: len(twin_pri_ids[i]))
    d10_t = torch.tensor(d10_tids, dtype=torch.long, device=dev)
    W_d10 = W_lm[d10_t].detach()  # [10, d_model]

    top1_full_in_d10 = 0
    with torch.inference_mode():
        for st in range(0, n, batch_size):
            b_idx = order[st : st + batch_size]
            seqs = [twin_pri_ids[i] for i in b_idx]
            inp, att = gp_mod.make_padded_batch(seqs, PAD_ID, dev)
            lp = torch.tensor([len(s) - 1 for s in seqs], dtype=torch.long, device=dev)
            hs = lm(input_ids=inp, attention_mask=att, use_cache=False).last_hidden_state
            hr = hs[torch.arange(len(b_idx), device=dev), lp, :]
            lg_10 = gp_mod.apply_softcap(F.linear(hr.to(W_d10.dtype), W_d10).float(), softcap)
            pr_10 = F.softmax(lg_10, dim=-1).cpu()
            # Full-vocab check that argmax is a digit (diagnostic only)
            lg_all = gp_mod.apply_softcap(F.linear(hr.to(W_lm.dtype), W_lm).float(), softcap)
            t1_all = lg_all.argmax(dim=-1).tolist()
            d10_set = set(d10_tids)
            top1_full_in_d10 += sum(1 for t in t1_all if int(t) in d10_set)
            for k, orig_i in enumerate(b_idx):
                probs[orig_i] = pr_10[k]
            del inp, att, lp, hs, hr, lg_10, pr_10, lg_all

    assert torch.isfinite(probs).all()
    assert float((probs.sum(dim=-1) - 1.0).abs().max().item()) < 1e-5

    # Post-caching diagnostic accuracy (by family_tag) — NEVER given to optimizer!
    d10_pos = {tid: j for j, tid in enumerate(d10_tids)}
    by_ftag_ok: Counter[str] = Counter()
    by_ftag_n: Counter[str] = Counter()
    ent_sum = 0.0
    for k, bi in enumerate(twin_indices):
        ft = str(broad_items[bi]["family_tag"])
        gt_j = d10_pos[int(broad_items[bi]["ans_tid"])]
        pred_j = int(probs[k].argmax().item())
        by_ftag_n[ft] += 1
        if pred_j == gt_j:
            by_ftag_ok[ft] += 1
        pk = probs[k].clamp(min=1e-12)
        ent_sum += float(-(pk * pk.log()).sum().item())

    p_sha = hashlib.sha256(probs.numpy().tobytes()).hexdigest()
    meta = {
        "n_twins": n,
        "twins_sha256": expected_twins_sha,
        "probs_sha256": p_sha,
        "frac_full_vocab_argmax_is_digit": round(top1_full_in_d10 / n, 5),
        "mean_entropy_nats_10cand": round(ent_sum / n, 5),
        "diagnostic_only_teacher_acc_overall": round(sum(by_ftag_ok.values()) / n, 5),
        "diagnostic_only_teacher_acc_by_ftag": {
            ft: round(by_ftag_ok[ft] / by_ftag_n[ft], 5) for ft in sorted(by_ftag_n)
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    old_s2.atomic_torch_save(
        cache_path,
        {"twins_sha256": expected_twins_sha, "probs_10": probs, "meta_json": json.dumps(meta)},
    )
    print(
        f"  [TEACHER OK] n={n} diag_acc={meta['diagnostic_only_teacher_acc_overall']:.4f} "
        f"digit_top1={meta['frac_full_vocab_argmax_is_digit']:.4f} H={meta['mean_entropy_nats_10cand']:.4f} "
        f"({meta['elapsed_sec']:.1f}s)",
        flush=True,
    )
    return probs, meta


def train_one_delta(
    arm_name: str,
    group_name: str,
    seed: int,
    heads: tuple[tuple[int, int], ...],
    objective: str,
    tr_ids: list[list[int]],
    tr_ans: list[int] | None,
    twin_row_for_idx: list[int] | None,
    teacher_probs_10: Any | None,
    d10_tids: list[int],
    kl_tr_seqs: list[list[int]],
    lm: Any,
    W_lm: Any,
    softcap: float | None,
    orig_snap: dict[str, Any],
    delta_path: Path,
    rng_seed: int,
    lambda_kl: float,
    dev: Any,
) -> dict[str, Any]:
    """Train sparse Q-row delta under exact 53050c00 settings. Zero answer key for CONSOLIDATE!"""
    import torch
    import torch.nn.functional as F

    if objective == "consolidate_soft_kl":
        # HARD GUARD: CONSOLIDATE must NEVER receive any answer key!
        assert tr_ans is None, "SECURITY INVARIANT: CONSOLIDATE received tr_ans!"
        assert twin_row_for_idx is not None and teacher_probs_10 is not None
    else:
        assert objective == "ce_hard" and tr_ans is not None

    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    torch.manual_seed(rng_seed)
    rng = np.random.default_rng(rng_seed)
    n_tr = len(tr_ids)
    n_kl = len(kl_tr_seqs)
    lk_perm = rng.permutation(n_tr)
    kl_perm = rng.permutation(n_kl)
    lk_ptr = kl_ptr = 0

    d10_t = torch.tensor(d10_tids, dtype=torch.long, device=dev)
    W_d10 = W_lm[d10_t].detach()
    ta = time.time()
    torch.cuda.reset_peak_memory_stats(dev)
    peak_vram_gb = 0.0
    n_new_seen = 0
    n_old_seen = 0

    with old_s2.sparse_gemma_patch_any_hd(lm, list(heads), dev) as sp:
        n_trainable = sum(int(p.numel()) for p in sp["params"])
        assert n_trainable == head_param_count_gemma(heads), (n_trainable, heads)

        # Step-0 zero-delta invariance check
        with torch.inference_mode():
            tb, tab = gp_mod.make_padded_batch(tr_ids[:2], PAD_ID, dev)
            sp["enabled"] = False
            h0 = lm(input_ids=tb, attention_mask=tab, use_cache=False).last_hidden_state
            sp["enabled"] = True
            h1 = lm(input_ids=tb, attention_mask=tab, use_cache=False).last_hidden_state
            assert float((h1 - h0).abs().max().item()) == 0.0
            del tb, tab, h0, h1

        opt = torch.optim.AdamW(sp["params"], lr=gp_mod.LR, weight_decay=gp_mod.WEIGHT_DECAY)
        hist: list[dict[str, Any]] = []

        for step in range(1, gp_mod.STEPS + 1):
            if step <= gp_mod.WARMUP:
                cur_lr = gp_mod.LR * (step / float(gp_mod.WARMUP))
            else:
                prog = (step - gp_mod.WARMUP) / float(gp_mod.STEPS - gp_mod.WARMUP)
                cur_lr = gp_mod.LR * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            opt.zero_grad(set_to_none=True)
            s_task = s_kl = s_new = s_old = 0.0
            s_ncorr = 0

            for _ga in range(gp_mod.GRAD_ACCUM):
                if lk_ptr + gp_mod.LOOKUP_MB > n_tr:
                    lk_perm = rng.permutation(n_tr)
                    lk_ptr = 0
                bi_idx = lk_perm[lk_ptr : lk_ptr + gp_mod.LOOKUP_MB].tolist()
                lk_ptr += gp_mod.LOOKUP_MB
                seqs_l = [tr_ids[g] for g in bi_idx]
                inp_l, att_l = gp_mod.make_padded_batch(seqs_l, PAD_ID, dev)
                lp_l = torch.tensor([len(s) - 1 for s in seqs_l], dtype=torch.long, device=dev)

                if objective == "ce_hard":
                    ans_t = torch.tensor([tr_ans[g] for g in bi_idx], dtype=torch.long, device=dev)
                    sp["enabled"] = True
                    hs_l = lm(input_ids=inp_l, attention_mask=att_l, use_cache=False).last_hidden_state
                    h_r = hs_l[torch.arange(gp_mod.LOOKUP_MB, device=dev), lp_l, :]
                    lg_r = gp_mod.apply_softcap(F.linear(h_r.to(W_lm.dtype), W_lm).float(), softcap)
                    l_task = F.cross_entropy(lg_r, ans_t)
                    s_task += float(l_task.item()) / gp_mod.GRAD_ACCUM
                    (l_task / float(gp_mod.GRAD_ACCUM)).backward()
                    del ans_t, hs_l, h_r, lg_r, l_task
                else:
                    # CONSOLIDATE: soft-target KL ONLY, zero answer key!
                    assert twin_row_for_idx is not None and teacher_probs_10 is not None
                    new_pos = [k for k, g in enumerate(bi_idx) if twin_row_for_idx[g] >= 0]
                    old_pos = [k for k, g in enumerate(bi_idx) if twin_row_for_idx[g] < 0]
                    n_new_seen += len(new_pos)
                    n_old_seen += len(old_pos)

                    hr_old_ref = None
                    if old_pos:
                        sp["enabled"] = False
                        with torch.no_grad():
                            op_t = torch.tensor(old_pos, dtype=torch.long, device=dev)
                            hs_ref = lm(
                                input_ids=inp_l[op_t],
                                attention_mask=att_l[op_t],
                                use_cache=False,
                            ).last_hidden_state
                            hr_old_ref = hs_ref[
                                torch.arange(len(old_pos), device=dev), lp_l[op_t], :
                            ].detach()
                            del hs_ref, op_t

                    sp["enabled"] = True
                    hs_l = lm(input_ids=inp_l, attention_mask=att_l, use_cache=False).last_hidden_state
                    h_r = hs_l[torch.arange(gp_mod.LOOKUP_MB, device=dev), lp_l, :]

                    loss_sum = torch.zeros((), dtype=torch.float32, device=dev)
                    if new_pos:
                        np_t = torch.tensor(new_pos, dtype=torch.long, device=dev)
                        tw_rows = [twin_row_for_idx[bi_idx[k]] for k in new_pos]
                        p_t = teacher_probs_10[tw_rows].to(device=dev, dtype=torch.float32)
                        lg_s10 = gp_mod.apply_softcap(
                            F.linear(h_r[np_t].to(W_d10.dtype), W_d10).float(), softcap
                        )
                        log_ps10 = F.log_softmax(lg_s10, dim=-1)
                        kl_new_sum = F.kl_div(log_ps10, p_t, reduction="sum")
                        loss_sum = loss_sum + kl_new_sum
                        s_new += float(kl_new_sum.item()) / (gp_mod.GRAD_ACCUM * len(new_pos))
                        del np_t, p_t, lg_s10, log_ps10, kl_new_sum

                    if old_pos:
                        assert hr_old_ref is not None
                        op_t = torch.tensor(old_pos, dtype=torch.long, device=dev)
                        with torch.no_grad():
                            lg_ref = gp_mod.apply_softcap(
                                F.linear(hr_old_ref.to(W_lm.dtype), W_lm).float(), softcap
                            )
                            p_ref = F.softmax(lg_ref, dim=-1).detach().clone()
                            del lg_ref
                        lg_cur = gp_mod.apply_softcap(
                            F.linear(h_r[op_t].to(W_lm.dtype), W_lm).float(), softcap
                        )
                        log_pc = F.log_softmax(lg_cur, dim=-1)
                        kl_old_sum = F.kl_div(log_pc, p_ref, reduction="sum")
                        loss_sum = loss_sum + kl_old_sum
                        s_old += float(kl_old_sum.item()) / (gp_mod.GRAD_ACCUM * len(old_pos))
                        del op_t, p_ref, lg_cur, log_pc, kl_old_sum, hr_old_ref

                    l_task = loss_sum / float(gp_mod.LOOKUP_MB)
                    s_task += float(l_task.item()) / gp_mod.GRAD_ACCUM
                    (l_task / float(gp_mod.GRAD_ACCUM)).backward()
                    del hs_l, h_r, loss_sum, l_task

                del inp_l, att_l, lp_l

                # Ordinary + template KL anchor (50/50 raw single-BOS + template continuation)
                if kl_ptr + gp_mod.KL_MB > n_kl:
                    kl_perm = rng.permutation(n_kl)
                    kl_ptr = 0
                ki_idx = kl_perm[kl_ptr : kl_ptr + gp_mod.KL_MB].tolist()
                kl_ptr += gp_mod.KL_MB
                inp_k, att_k = gp_mod.make_padded_batch([kl_tr_seqs[g] for g in ki_idx], PAD_ID, dev)
                sp["enabled"] = False
                with torch.inference_mode():
                    hr_k = lm(input_ids=inp_k, attention_mask=att_k, use_cache=False).last_hidden_state.detach()
                sp["enabled"] = True
                hs_k = lm(input_ids=inp_k, attention_mask=att_k, use_cache=False).last_hidden_state
                l_kl, n_c = gp_mod.chunked_top32_kl_gemma(
                    hs_k, hr_k, W_lm, softcap, inp_k, att_k, top_k=gp_mod.KL_TOP_K
                )
                s_kl += float(l_kl.item()) / gp_mod.GRAD_ACCUM
                s_ncorr += int(n_c)
                ((lambda_kl * l_kl) / float(gp_mod.GRAD_ACCUM)).backward()
                del inp_k, att_k, hr_k, hs_k, l_kl

            gn = float(torch.nn.utils.clip_grad_norm_(sp["params"], gp_mod.GRAD_CLIP).item())
            opt.step()
            if step in (1, 100, 250, 500):
                v_gb = torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3)
                peak_vram_gb = max(peak_vram_gb, v_gb)
                hrec = {
                    "step": step,
                    "task_loss": round(s_task, 4),
                    "kl_anchor": round(s_kl, 5),
                    "n_corr": s_ncorr,
                    "gn": round(gn, 3),
                    "vram_gb": round(v_gb, 2),
                    "el_s": round(time.time() - ta, 1),
                }
                if objective == "consolidate_soft_kl":
                    hrec["kl_new_twin10"] = round(s_new, 4)
                    hrec["kl_old_fullv"] = round(s_old, 5)
                hist.append(hrec)
                extra = f" new={s_new:.4f} old={s_old:.5f}" if objective == "consolidate_soft_kl" else ""
                print(
                    f"  [{arm_name}] step={step:3d}/{gp_mod.STEPS} loss={s_task:.4f}{extra} "
                    f"kl={s_kl:.5f} gn={gn:.3f} vram={v_gb:.2f}GB ({time.time()-ta:.1f}s)",
                    flush=True,
                )

        # Extract delta payload compatible with old_s2.apply_gemma_delta_any_hd (pay["dq"]["li:hi"])
        dq_out: dict[str, Any] = {}
        sq_sum = 0.0
        for (li, hi), p in sorted(sp["dq"].items()):
            dt = p.detach().to(dtype=torch.float32).cpu().clone()
            sq_sum += float((dt * dt).sum().item())
            dq_out[f"{li}:{hi}"] = dt
        delta_l2 = math.sqrt(sq_sum)

    el = round(time.time() - ta, 2)
    tmeta = {
        "schema_version": EVAL_SCHEMA_VERSION,
        "arm_name": arm_name,
        "group_name": group_name,
        "seed": seed,
        "rng_seed": rng_seed,
        "objective": objective,
        "used_answer_key": objective == "ce_hard",
        "heads": [[li, hi] for li, hi in heads],
        "n_trainable": n_trainable,
        "lambda_kl": lambda_kl,
        "steps": gp_mod.STEPS,
        "n_pool": n_tr,
        "n_item_passes": gp_mod.STEPS * gp_mod.GRAD_ACCUM * gp_mod.LOOKUP_MB,
        "n_new_behaviour_passes": n_new_seen if objective == "consolidate_soft_kl" else None,
        "n_old_behaviour_passes": n_old_seen if objective == "consolidate_soft_kl" else None,
        "delta_l2": round(delta_l2, 6),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "elapsed_train_sec": el,
        "history": hist,
    }
    payload = {
        "dq": dq_out,
        "heads": [[li, hi] for li, hi in heads],
        "q_heads": [[li, hi] for li, hi in heads],
        "meta_json": json.dumps(tmeta),
    }
    old_s2.atomic_torch_save(delta_path, payload)
    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    inv_chk = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, [])
    assert inv_chk["untargeted_q_o_and_donor_k_exact_match"] is True, inv_chk
    return tmeta


# =====================================================================
# REPORT ASSEMBLY
# =====================================================================

def assemble_report(out_dir: Path, report_path: Path, run_meta: dict[str, Any] | None = None) -> dict[str, Any]:
    chat_p = out_dir / "eval_chat_alone.json"
    assert chat_p.exists(), f"Missing {chat_p}"
    chat_rec = json.loads(chat_p.read_text(encoding="utf-8"))
    unt_pri = chat_rec["forms"]["primary"]
    unt_qn = chat_rec["forms"]["q_near"]
    unt_raw = chat_rec["forms"]["raw"]
    unt_fre = chat_rec["forms"]["free"]
    unt_wt2_bos = float(chat_rec["wt2_bos_nll"])
    unt_wt2_raw = float(chat_rec["wt2_raw_nll"])

    unt_aggs = {
        fm: compute_aggregates(chat_rec["forms"][fm])
        for fm in ("primary", "q_near", "raw", "free")
    }

    per_seed: dict[str, Any] = {"chat_alone": chat_rec}
    groups_present: dict[str, list[dict[str, Any]]] = {}
    for gn in ALL_GROUP_ORDER:
        recs = []
        for s in SEEDS_3:
            an = f"{gn}_s{s}"
            ep = out_dir / f"eval_{an}.json"
            if ep.exists():
                r = json.loads(ep.read_text(encoding="utf-8"))
                per_seed[an] = r
                recs.append(r)
        if len(recs) == 3:
            groups_present[gn] = recs

    group_summaries: dict[str, Any] = {}
    for gn, recs in groups_present.items():
        agg_by_form: dict[str, Any] = {}
        for fm in ("primary", "q_near", "raw", "free"):
            s_aggs = [compute_aggregates(r["forms"][fm]) for r in recs]
            agg_by_form[fm] = {
                k: {
                    "seeds": [sa[k] for sa in s_aggs],
                    "mean": round(float(np.mean([sa[k] for sa in s_aggs])), 6),
                    "gain_vs_chat_alone": round(float(np.mean([sa[k] for sa in s_aggs])) - unt_aggs[fm][k], 6),
                }
                for k in s_aggs[0]
            }
        e2_sum: dict[str, Any] = {}
        for e2k in ("s3a:table_rows_not_recent:E2", "s3a:table_rows_recent:E2"):
            e2_sum[e2k] = {}
            for fm in ("primary", "raw", "q_near"):
                vals = [float(r["e2_tables"][e2k][fm]["acc"]) for r in recs]
                uv = float(chat_rec["e2_tables"][e2k][fm]["acc"])
                e2_sum[e2k][fm] = {
                    "unt": round(uv, 5),
                    "seeds": [round(v, 5) for v in vals],
                    "mean": round(float(np.mean(vals)), 5),
                    "delta": round(float(np.mean(vals)) - uv, 5),
                }
        dwt2_bos_l = [float(r["d_wt2_bos_nll"]) for r in recs]
        dwt2_raw_l = [float(r["d_wt2_raw_nll"]) for r in recs]
        c50_id = [float(r["chat_cost_50"]["frac_identical_text"]) for r in recs]
        c50_kf = [float(r["chat_cost_50"]["mean_kl_first32_full_vocab"]) for r in recs]
        c50_k32 = [float(r["chat_cost_50"]["mean_kl_first32_top32"]) for r in recs]
        # Aggregate per-cell primary & Q_NEAR means for all 68 slices
        cell_means_pri = {}
        cell_means_qn = {}
        for ck in unt_pri:
            vp = [float(r["forms"]["primary"][ck]["acc"]) for r in recs]
            vq = [float(r["forms"]["q_near"][ck]["acc"]) for r in recs]
            cell_means_pri[ck] = {
                "unt": round(float(unt_pri[ck]["acc"]), 5),
                "mean": round(float(np.mean(vp)), 5),
                "delta": round(float(np.mean(vp)) - float(unt_pri[ck]["acc"]), 5),
                "seeds": [round(x, 5) for x in vp],
            }
            cell_means_qn[ck] = {
                "unt": round(float(unt_qn[ck]["acc"]), 5),
                "mean": round(float(np.mean(vq)), 5),
                "delta": round(float(np.mean(vq)) - float(unt_qn[ck]["acc"]), 5),
            }
        # Pool G1(h) broken_to / fixed_from counts across 3 seeds
        g1h_pooled: dict[str, Any] = {}
        for sn in G1H_AUDIT_CELLS:
            kept = sum(int(r["g1h_primary"][sn]["vs_chat_alone"]["kept_right"]) for r in recs)
            broken = sum(int(r["g1h_primary"][sn]["vs_chat_alone"]["broken"]) for r in recs)
            fixed = sum(int(r["g1h_primary"][sn]["vs_chat_alone"]["fixed"]) for r in recs)
            sw = sum(int(r["g1h_primary"][sn]["vs_chat_alone"]["still_wrong"]) for r in recs)
            b_to: Counter[str] = Counter()
            f_fr: Counter[str] = Counter()
            for r in recs:
                b_to.update(r["g1h_primary"][sn]["vs_chat_alone"]["broken_added_error_classes"])
                f_fr.update(r["g1h_primary"][sn]["vs_chat_alone"]["fixed_removed_error_classes"])
            g1h_pooled[sn] = {
                "total_item_seeds": kept + broken + fixed + sw,
                "kept": kept,
                "broken": broken,
                "fixed": fixed,
                "still_wrong": sw,
                "broken_to": dict(sorted(b_to.items())),
                "fixed_from": dict(sorted(f_fr.items())),
                "per_seed": {
                    f"s{r['seed']}": r["g1h_primary"][sn]["vs_chat_alone"] for r in recs
                },
            }

        group_summaries[gn] = {
            "heads": [f"L{li}H{hi}" for li, hi in GROUP_SPECS[gn]["heads"]],
            "n_params": head_param_count_gemma(GROUP_SPECS[gn]["heads"]),
            "mix": GROUP_SPECS[gn]["mix"],
            "objective": GROUP_SPECS[gn]["objective"],
            "used_answer_key": GROUP_SPECS[gn]["objective"] == "ce_hard",
            "delta_l2_seeds": [round(float(r["delta_l2"]), 5) for r in recs],
            "delta_l2_mean": round(float(np.mean([float(r["delta_l2"]) for r in recs])), 5),
            "delta_sha256s": {f"s{r['seed']}": r["delta_sha256"] for r in recs},
            "dWT2_with_BOS": {
                "base": round(unt_wt2_bos, 6),
                "seeds": [round(x, 6) for x in dwt2_bos_l],
                "mean": round(float(np.mean(dwt2_bos_l)), 6),
                "pct_of_base": round(100.0 * float(np.mean(dwt2_bos_l)) / unt_wt2_bos, 4),
            },
            "dWT2_without_BOS_companion": {
                "base": round(unt_wt2_raw, 6),
                "seeds": [round(x, 6) for x in dwt2_raw_l],
                "mean": round(float(np.mean(dwt2_raw_l)), 6),
                "pct_of_base": round(100.0 * float(np.mean(dwt2_raw_l)) / unt_wt2_raw, 4),
            },
            "chat_cost_50_mean": {
                "frac_identical_text_mean": round(float(np.mean(c50_id)), 5),
                "frac_identical_text_seeds": [round(x, 5) for x in c50_id],
                "mean_kl_first32_full_vocab_mean": round(float(np.mean(c50_kf)), 6),
                "mean_kl_first32_full_vocab_seeds": [round(x, 6) for x in c50_kf],
                "mean_kl_first32_top32_mean": round(float(np.mean(c50_k32)), 6),
            },
            "aggregates_by_form": agg_by_form,
            "e2_tables_no_bar": e2_sum,
            "g1h_transitions_primary": g1h_pooled,
            "cell_means_primary": cell_means_pri,
            "cell_means_q_near": cell_means_qn,
        }

    # Registered arm readings (pairing each repair arm with its recipe-matched control)
    arm_readings: dict[str, Any] = {}
    for an in REPAIR_ARMS:
        cn = GROUP_SPECS[an]["ctrl_name"]
        if an not in groups_present or cn not in groups_present:
            continue
        r_recs = groups_present[an]
        c_recs = groups_present[cn]
        cb = evaluate_cost_bars(
            unt_pri,
            [r["forms"]["primary"] for r in r_recs],
            [float(r["d_wt2_bos_nll"]) for r in r_recs],
            unt_wt2_bos,
        )
        cb_ctrl = evaluate_cost_bars(
            unt_pri,
            [r["forms"]["primary"] for r in c_recs],
            [float(r["d_wt2_bos_nll"]) for r in c_recs],
            unt_wt2_bos,
        )
        w8 = classify_target_and_verdict(
            unt_aggs["primary"]["WEAK_8"],
            [compute_aggregates(r["forms"]["primary"])["WEAK_8"] for r in r_recs],
            [compute_aggregates(r["forms"]["primary"])["WEAK_8"] for r in c_recs],
            cb["all_cost_bars_pass"],
            cb["distinct_missed_labels"],
        )
        w6 = classify_target_and_verdict(
            unt_aggs["primary"]["WEAK_6"],
            [compute_aggregates(r["forms"]["primary"])["WEAK_6"] for r in r_recs],
            [compute_aggregates(r["forms"]["primary"])["WEAK_6"] for r in c_recs],
            cb["all_cost_bars_pass"],
            cb["distinct_missed_labels"],
        )
        st5_vals = [compute_aggregates(r["forms"]["primary"])["STRONG_TEACHER_5"] for r in r_recs]
        st5_base = unt_aggs["primary"]["STRONG_TEACHER_5"]
        st5_hg = st5_base + 0.5 * (1.0 - st5_base)
        st3_vals = [compute_aggregates(r["forms"]["primary"])["STRONG_TEACHER_3"] for r in r_recs]
        st3_base = unt_aggs["primary"]["STRONG_TEACHER_3"]
        st3_hg = st3_base + 0.5 * (1.0 - st3_base)

        pri_w6_gain = group_summaries[an]["aggregates_by_form"]["primary"]["WEAK_6"]["gain_vs_chat_alone"]
        qn_w6_gain = group_summaries[an]["aggregates_by_form"]["q_near"]["WEAK_6"]["gain_vs_chat_alone"]
        pri_w8_gain = group_summaries[an]["aggregates_by_form"]["primary"]["WEAK_8"]["gain_vs_chat_alone"]
        qn_w8_gain = group_summaries[an]["aggregates_by_form"]["q_near"]["WEAK_8"]["gain_vs_chat_alone"]

        arm_readings[an] = {
            "arm": an,
            "control": cn,
            "weak_8": w8,
            "weak_6": w6,
            "moved_4_primary": group_summaries[an]["aggregates_by_form"]["primary"]["MOVED_4"],
            "stuck_4_primary": group_summaries[an]["aggregates_by_form"]["primary"]["STUCK_4"],
            "strong_teacher_5": {
                "base": round(st5_base, 6),
                "half_gap_exact": round(st5_hg, 6),
                "seeds": st5_vals,
                "mean": round(float(np.mean(st5_vals)), 6),
                "all3_ge_half_gap": all(v >= st5_hg - 1e-12 for v in st5_vals),
            },
            "strong_teacher_3": {
                "base": round(st3_base, 6),
                "half_gap_exact": round(st3_hg, 6),
                "seeds": st3_vals,
                "mean": round(float(np.mean(st3_vals)), 6),
                "all3_ge_half_gap": all(v >= st3_hg - 1e-12 for v in st3_vals),
            },
            "primary_vs_q_near_gains": {
                "WEAK_6_gain_primary": round(pri_w6_gain, 6),
                "WEAK_6_gain_q_near": round(qn_w6_gain, 6),
                "WEAK_6_gain_diff_pri_minus_qn": round(pri_w6_gain - qn_w6_gain, 6),
                "WEAK_6_qn_at_least_015_smaller": (pri_w6_gain - qn_w6_gain) >= 0.15 - 1e-12,
                "WEAK_8_gain_primary": round(pri_w8_gain, 6),
                "WEAK_8_gain_q_near": round(qn_w8_gain, 6),
                "WEAK_8_gain_diff_pri_minus_qn": round(pri_w8_gain - qn_w8_gain, 6),
                "STRONG_TEACHER_3_gain_primary": group_summaries[an]["aggregates_by_form"]["primary"]["STRONG_TEACHER_3"]["gain_vs_chat_alone"],
                "STRONG_TEACHER_3_gain_q_near": group_summaries[an]["aggregates_by_form"]["q_near"]["STRONG_TEACHER_3"]["gain_vs_chat_alone"],
            },
            "cost_bars": cb,
            "control_cost_bars_reference": cb_ctrl,
        }

    cmp_w8 = compute_arm_comparisons(arm_readings, "weak_8")
    cmp_w6 = compute_arm_comparisons(arm_readings, "weak_6")
    selection = select_best_step2_and_step3_trigger(arm_readings)

    # Referee prediction scorecard (blindly logged in ~09:35 PT & ~10:25 PT before any Step 2 result)
    ref_checks: dict[str, Any] = {}
    if "NARROW" in arm_readings:
        n_sv1 = group_summaries["NARROW"]["cell_means_primary"]["scope_V1:py_nocmt"]["seeds"]
        n_tb_nr = group_summaries["NARROW"]["cell_means_primary"]["s3a:table_rows_not_recent"]["mean"]
        n_tb_rc = group_summaries["NARROW"]["cell_means_primary"]["s3a:table_rows_recent"]["mean"]
        ref_checks["narrow_meets_0641_not_spec_or_partial"] = {
            "weak8_label": arm_readings["NARROW"]["weak_8"]["label"],
            "weak8_mean": arm_readings["NARROW"]["weak_8"]["rep_mean"],
            "tables_under_030": (n_tb_nr < 0.30 and n_tb_rc < 0.30),
            "tables_means": [n_tb_nr, n_tb_rc],
        }
        ref_checks["narrow_scope_V1_py_nocmt_lt_050_ge2of3"] = {
            "seeds": n_sv1,
            "n_lt_050": sum(1 for v in n_sv1 if v < 0.50),
            "matched": sum(1 for v in n_sv1 if v < 0.50) >= 2,
        }
    if "NARROW" in arm_readings and "BASE_HEADS" in arm_readings:
        n_sv1_m = group_summaries["NARROW"]["cell_means_primary"]["scope_V1:py_nocmt"]["mean"]
        b_sv1_m = group_summaries["BASE_HEADS"]["cell_means_primary"]["scope_V1:py_nocmt"]["mean"]
        n_w8 = arm_readings["NARROW"]["weak_8"]["rep_mean"]
        b_w8 = arm_readings["BASE_HEADS"]["weak_8"]["rep_mean"]
        ref_checks["base_heads_gt_narrow_on_scope_V1_py_nocmt"] = {
            "base_heads_mean": b_sv1_m,
            "narrow_mean": n_sv1_m,
            "matched": b_sv1_m > n_sv1_m,
        }
        ref_checks["base_heads_within_005_of_narrow_weak8"] = {
            "base_heads_weak8": b_w8,
            "narrow_weak8": n_w8,
            "abs_diff": round(abs(b_w8 - n_w8), 6),
            "matched": abs(b_w8 - n_w8) <= 0.05 + 1e-12,
        }
    if "BROAD" in arm_readings and "NARROW" in arm_readings:
        ref_checks["broad_smaller_drops_than_narrow"] = {
            "narrow_max_added_drop": arm_readings["NARROW"]["cost_bars"]["added_8"]["max_observed_drop_mean"],
            "broad_max_added_drop": arm_readings["BROAD"]["cost_bars"]["added_8"]["max_observed_drop_mean"],
            "narrow_max_stayout_drop": arm_readings["NARROW"]["cost_bars"]["stay_out_8"]["max_observed_drop_mean"],
            "broad_max_stayout_drop": arm_readings["BROAD"]["cost_bars"]["stay_out_8"]["max_observed_drop_mean"],
            "matched": (
                arm_readings["BROAD"]["cost_bars"]["added_8"]["max_observed_drop_mean"]
                <= arm_readings["NARROW"]["cost_bars"]["added_8"]["max_observed_drop_mean"]
                and arm_readings["BROAD"]["cost_bars"]["stay_out_8"]["max_observed_drop_mean"]
                <= arm_readings["NARROW"]["cost_bars"]["stay_out_8"]["max_observed_drop_mean"]
            ),
        }
    if "CONSOLIDATE" in arm_readings:
        ref_checks["consolidate_below_bar_weak8"] = {
            "label": arm_readings["CONSOLIDATE"]["weak_8"]["label"],
            "matched": arm_readings["CONSOLIDATE"]["weak_8"]["label"] == "BELOW_BAR",
        }
        ref_checks["consolidate_smallest_stayout_drop"] = {
            "by_arm": {a: arm_readings[a]["cost_bars"]["stay_out_8"]["max_observed_drop_mean"] for a in arm_readings},
            "matched": arm_readings["CONSOLIDATE"]["cost_bars"]["stay_out_8"]["max_observed_drop_mean"]
            == min(arm_readings[a]["cost_bars"]["stay_out_8"]["max_observed_drop_mean"] for a in arm_readings),
        }
    if arm_readings:
        ref_checks["every_arm_weak6_gain_at_least_015_smaller_in_q_near"] = {
            "by_arm": {a: arm_readings[a]["primary_vs_q_near_gains"]["WEAK_6_gain_diff_pri_minus_qn"] for a in arm_readings},
            "matched": all(arm_readings[a]["primary_vs_q_near_gains"]["WEAK_6_qn_at_least_015_smaller"] for a in arm_readings),
        }

    # Load saved run metadata if present
    meta_p = out_dir / "step2_run_meta.json"
    if run_meta is None and meta_p.exists():
        run_meta = json.loads(meta_p.read_text(encoding="utf-8"))

    teacher_meta_p = out_dir / "consolidate_teacher_meta.json"
    teacher_meta = json.loads(teacher_meta_p.read_text(encoding="utf-8")) if teacher_meta_p.exists() else None

    complete = len(groups_present) == len(ALL_GROUP_ORDER)
    report = {
        "status": "OK_COMPLETE_24" if complete else f"PARTIAL_{len(groups_present)}_OF_8_GROUPS",
        "experiment": "GEMMA4_E2B_IT_PHASE_G2_STEP2_V0935",
        "authority_ref": "AUTHOR'S NOTE chain (2026-12-07 ~09:35 PT, ~10:10 PT, ~10:25 PT)",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "scope_heads_triggered": False,
        "scope_heads_reason": "G1(f) e7b69502: all 3 CHAT_OWN heads are #1-#3 in SCOPE_TOP5 (rule adds SCOPE_HEADS only if <2).",
        "g1f_held_versus_said_restatement": G1F_HELD_VS_SAID_BLOCK,
        "locked_heads_and_controls": {
            "CHAT_OWN": [f"L{li}H{hi}" for li, hi in CHAT_OWN],
            "CTRL_CHAT_OWN": [f"L{li}H{hi}" for li, hi in CTRL_CHAT_OWN],
            "CHAT_OWN_params": head_param_count_gemma(CHAT_OWN),
            "CTRL_CHAT_OWN_params": head_param_count_gemma(CTRL_CHAT_OWN),
            "BASE_HEADS": [f"L{li}H{hi}" for li, hi in BASE_HEADS],
            "CTRL_BASE_HEADS": [f"L{li}H{hi}" for li, hi in CTRL_BASE_HEADS],
            "BASE_HEADS_params": head_param_count_gemma(BASE_HEADS),
            "CTRL_BASE_HEADS_params": head_param_count_gemma(CTRL_BASE_HEADS),
            "l24_standin_note": "L24 stand-in for second L29 control head because L34 layer_scalar=0.167 vs L29=0.813 (~10:25 PT Sec 5).",
            "control_head_exact_ranks_of_280": load_control_ranks_from_step0b(),
        },
        "hyperparams_53050c00": {
            "steps": gp_mod.STEPS,
            "warmup": gp_mod.WARMUP,
            "lr": gp_mod.LR,
            "lr_min_ratio": 0.1,
            "weight_decay": gp_mod.WEIGHT_DECAY,
            "grad_clip": gp_mod.GRAD_CLIP,
            "grad_accum": gp_mod.GRAD_ACCUM,
            "lookup_mb": gp_mod.LOOKUP_MB,
            "kl_mb": gp_mod.KL_MB,
            "kl_top_k": gp_mod.KL_TOP_K,
            "lambda_kl": gp_mod.LAMBDA_KL,
            "looks_loss": False,
            "fixed_head_scaling": False,
            "tf32": False,
            "seeds": list(SEEDS_3),
            "prompt_blend": "50/50 stratified primary chat-template prefill + raw single-BOS=2",
            "kl_anchor_blend": "50/50 single-BOS ordinary text + chat-template continuation text (untouched chat)",
        },
        "disjoint_seeds": {
            "SEED_ADDED_1600": SEED_ADDED_1600,
            "SEED_SPLIT_NC": SEED_SPLIT_NC,
            "SEED_SPLIT_ADDED": SEED_SPLIT_ADDED,
            "SEED_KL_SPLIT": SEED_KL_SPLIT,
            "SEED_TRAIN_BASE_NC": SEED_TRAIN_BASE_NC,
            "SEED_TRAIN_BASE_BROAD": SEED_TRAIN_BASE_BROAD,
            "max_seed_used": SEED_TRAIN_BASE_BROAD + max(SEEDS_3),
        },
        "fp32_readout_note": (
            "Single-token accuracy uses fp32 read-out with Gemma final_logit_softcapping=30.0 "
            "(bs=32, full 10,880-item list reproducing Phase G1 anchors bit-for-bit)."
        ),
        "table_lock_2s_note": (
            "Original E0 table rows ('now | <name> | ') read as asking for a new row (G1(i) 417ace60); "
            "with E2 ('Latest value of <name>:') untouched chat primary scores 0.99375 on both. "
            "WEAK-6 (excluding E0 tables) is co-reported beside registered WEAK-8. E2 is NEVER trained."
        ),
        "open_book_disclaimer": (
            "OPEN-BOOK SCORES ONLY: exploratory Gemma-4-E2B-it run, stays out of paper/. "
            "Never report open-book look-up scores as coding results."
        ),
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "run_meta": run_meta,
        "consolidate_teacher_meta": teacher_meta,
        "chat_alone_aggregates_by_form": unt_aggs,
        "chat_alone_weak8_prose_twins_primary_and_q_near": chat_rec["weak8_prose_twins"],
        "chat_alone_e2_tables": chat_rec["e2_tables"],
        "chat_alone_wt2_bos": round(unt_wt2_bos, 6),
        "chat_alone_wt2_without_bos": round(unt_wt2_raw, 6),
        "headline_table_primary": {
            an: {
                "WEAK_8_label": arm_readings[an]["weak_8"]["label"],
                "WEAK_8_mean": arm_readings[an]["weak_8"]["rep_mean"],
                "WEAK_8_seeds": arm_readings[an]["weak_8"]["rep_seeds"],
                "WEAK_8_ctrl_mean": arm_readings[an]["weak_8"]["ctrl_mean"],
                "WEAK_6_label": arm_readings[an]["weak_6"]["label"],
                "WEAK_6_mean": arm_readings[an]["weak_6"]["rep_mean"],
                "WEAK_6_seeds": arm_readings[an]["weak_6"]["rep_seeds"],
                "WEAK_6_ctrl_mean": arm_readings[an]["weak_6"]["ctrl_mean"],
                "WEAK_6_gain_primary": arm_readings[an]["primary_vs_q_near_gains"]["WEAK_6_gain_primary"],
                "WEAK_6_gain_q_near": arm_readings[an]["primary_vs_q_near_gains"]["WEAK_6_gain_q_near"],
                "MOVED_4_mean": arm_readings[an]["moved_4_primary"]["mean"],
                "STUCK_4_mean": arm_readings[an]["stuck_4_primary"]["mean"],
                "STRONG_TEACHER_5_mean": arm_readings[an]["strong_teacher_5"]["mean"],
                "STRONG_TEACHER_3_mean": arm_readings[an]["strong_teacher_3"]["mean"],
                "dWT2_with_BOS_mean": arm_readings[an]["cost_bars"]["dWT2_bos"]["mean"],
                "dWT2_with_BOS_pct": arm_readings[an]["cost_bars"]["dWT2_bos"]["pct_of_base"],
                "dWT2_without_BOS_mean": group_summaries[an]["dWT2_without_BOS_companion"]["mean"],
                "n_missed_cost_bars": arm_readings[an]["cost_bars"]["n_missed_cost_bars"],
                "missed_cost_bars": arm_readings[an]["cost_bars"]["distinct_missed_labels"],
            }
            for an in REPAIR_ARMS
            if an in arm_readings
        },
        "arm_readings": arm_readings,
        "arm_comparisons_weak_8": cmp_w8,
        "arm_comparisons_weak_6_companion": cmp_w6,
        "best_step2_and_step3_trigger": selection,
        "referee_predictions_scorecard": ref_checks,
        "group_summaries": group_summaries,
        "groups_completed": sorted(groups_present.keys()),
        "n_deltas_completed": sum(len(v) for v in groups_present.values()),
    }
    old_s2.atomic_write_json(report_path, report)
    return report


# =====================================================================
# MODES: self_test / run / assemble
# =====================================================================

def mode_self_test() -> None:
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    t0 = time.time()
    # 1. Param parity & control-head ranks
    assert head_param_count_gemma(CHAT_OWN) == head_param_count_gemma(CTRL_CHAT_OWN) == 1_966_080
    assert head_param_count_gemma(BASE_HEADS) == head_param_count_gemma(CTRL_BASE_HEADS) == 2_359_296
    assert set(CHAT_OWN).isdisjoint(set(CTRL_CHAT_OWN))
    assert set(BASE_HEADS).isdisjoint(set(CTRL_BASE_HEADS))
    scope_top5 = {(29, 1), (29, 5), (27, 7), (29, 4), (29, 2)}
    assert set(CTRL_CHAT_OWN).isdisjoint(scope_top5)
    assert set(CTRL_BASE_HEADS).isdisjoint(scope_top5)
    ctrl_ranks = load_control_ranks_from_step0b()

    # 2. Verdict & corrected floor-rule unit tests
    unt_mock = {c: {"acc": 0.99} for c in STRONG_6_CELLS + GUARD_8_FORMS + ADDED_8_FORMS + STAY_OUT_8_FORMS}
    unt_mock["c2:entity_in_box:B"] = {"acc": 0.03125}  # < 0.05 uninformative!
    rep_ok = {c: {"acc": 0.99} for c in unt_mock}
    rep_ok["c2:entity_in_box:B"] = {"acc": 0.0}  # uninformative drop ignored!
    cb_ok = evaluate_cost_bars(unt_mock, [rep_ok] * 3, [0.005, 0.006, 0.004], 5.206671)
    assert cb_ok["all_cost_bars_pass"] and cb_ok["added_8"]["n_informative"] == 7
    assert cb_ok["stay_out_8"]["n_informative"] == 8
    # > 0.95 MUST count for cost bars (corrected floor rule!)
    rep_hi_drop = dict(rep_ok)
    rep_hi_drop["s3a:prose_ledger_not_recent"] = {"acc": 0.90}  # 0.99 -> 0.90 drop 0.09 > 0.05!
    cb_hi = evaluate_cost_bars(unt_mock, [rep_hi_drop] * 3, [0.001] * 3, 5.206671)
    assert not cb_hi["all_cost_bars_pass"] and cb_hi["n_missed_cost_bars"] == 1

    assert classify_target_and_verdict(0.28203, [0.70, 0.71, 0.72], [0.40, 0.41, 0.42], True, [])["label"] == "REPAIRS_CHAT"
    assert classify_target_and_verdict(0.28203, [0.70, 0.71, 0.72], [0.40, 0.41, 0.42], False, ["dWT2"])["label"] == "PARTIAL"
    assert classify_target_and_verdict(0.28203, [0.70, 0.71, 0.72], [0.65, 0.66, 0.67], True, [])["label"] == "NOT_SPECIFIC"
    assert classify_target_and_verdict(0.28203, [0.40, 0.45, 0.50], [0.35, 0.35, 0.35], True, [])["label"] == "NO_REPAIR"
    assert classify_target_and_verdict(0.28203, [0.60, 0.65, 0.66], [0.35, 0.35, 0.35], True, [])["label"] == "BELOW_BAR"

    # 3. Soft-target KL math check (0 on identity, > 0 on shifted)
    lg = torch.tensor([[1.0, 3.0, -1.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    pt = F.softmax(lg, dim=-1)
    assert float(F.kl_div(F.log_softmax(lg, dim=-1), pt, reduction="sum").item()) < 1e-6
    assert float(F.kl_div(F.log_softmax(lg.flip(-1), dim=-1), pt, reduction="sum").item()) > 0.5

    # 3b. Synthetic KV-sharing dummy-LM delta save -> apply -> verify round-trip test
    import tempfile
    import torch.nn as nn
    class _DummyAttn(nn.Module):
        def __init__(self, hd: int, has_kv: bool) -> None:
            super().__init__()
            self.head_dim = hd
            self.q_proj = nn.Linear(16, 8 * hd, bias=False)
            self.o_proj = nn.Linear(8 * hd, 16, bias=False)
            if has_kv:
                self.k_proj = nn.Linear(16, hd, bias=False)
    class _DummyLayer(nn.Module):
        def __init__(self, hd: int, has_kv: bool) -> None:
            super().__init__()
            self.self_attn = _DummyAttn(hd, has_kv)
    class _DummyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            full_s = {4, 9, 14, 19, 24, 29, 34}
            self.layers = nn.ModuleList([_DummyLayer(8 if i in full_s else 4, i <= 14) for i in range(35)])
    dlm = _DummyLM()
    dsnap = old_s2.snapshot_q_weights_any_hd(dlm, ALL_TOUCHED_LAYERS)
    assert sorted(dsnap["k"].keys()) == [13, 14]
    with old_s2.sparse_gemma_patch_any_hd(dlm, CHAT_OWN, torch.device("cpu")) as dsp:
        for p_d in dsp["params"]:
            p_d.data.fill_(0.25)
        x_t = torch.randn(2, 3, 16)
        dsp["enabled"] = False
        y0 = dlm.layers[29].self_attn.q_proj(x_t)
        dsp["enabled"] = True
        y1 = dlm.layers[29].self_attn.q_proj(x_t)
        assert float((y1 - y0).abs().max().item()) > 0.0
        dq_t = {f"{li}:{hi}": p_d.detach().clone() for (li, hi), p_d in sorted(dsp["dq"].items())}
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "d.pt"
        old_s2.atomic_torch_save(tp, {"dq": dq_t})
        ai = old_s2.apply_gemma_delta_any_hd(dlm, dsnap, tp)
        assert ai["n_params"] == (8 + 4 + 8) * 16
        iv = old_s2.verify_untargeted_rows_exact_any_hd(dlm, dsnap, CHAT_OWN)
        assert iv["untargeted_q_o_and_donor_k_exact_match"] is True
        old_s2.restore_q_weights_any_hd(dlm, dsnap)
        iv0 = old_s2.verify_untargeted_rows_exact_any_hd(dlm, dsnap, [])
        assert iv0["untargeted_q_o_and_donor_k_exact_match"] is True

    # 3c. Verify exact format_spec_hashes()
    assert g1_mod.format_spec_hashes() == g2s1_mod.EXPECTED_SPEC_HASHES

    # 4. Exact tokenizers, eval suite, Q_NEAR, E2, G1(h), c67f00ed, BROAD_9600, KL pool hashes!
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    gtok = AutoTokenizer.from_pretrained("google/gemma-4-E2B-it", revision=REV_E2B_IT, local_files_only=True)
    records, slice_indices, all_cls, prompt_hashes = g2s1_mod.build_g1_eval_records(gtok)
    raw_prompts = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in records]
    qn_ids = [s0b_mod.encode_q_near(gtok, rp) for rp in raw_prompts]
    assert len(qn_ids) == 10880
    aux = build_g1h_metas_and_e2_tables(gtok, records, slice_indices, raw_prompts)
    mock_t1 = np.asarray([r["ans_tid"] for r in records], dtype=np.int64)
    g1h_m0, m0_cls = summarize_g1h_for_preds(mock_t1, slice_indices, aux["g1h_metas"], gtok, None)
    mock_t2 = mock_t1.copy()
    mock_t2[slice_indices["s3a:python_assign_not_recent"][0]] = records[slice_indices["s3a:python_assign_not_recent"][0]]["comp_tid"]
    g1h_m1, _ = summarize_g1h_for_preds(mock_t2, slice_indices, aux["g1h_metas"], gtok, m0_cls)
    tr_chk = g1h_m1["s3a:python_assign_not_recent"]["vs_chat_alone"]
    assert tr_chk["broken"] == 1 and "broken_added_error_classes" in tr_chk and "fixed_removed_error_classes" in tr_chk
    assert "_per_item_cls" not in g1h_m0["s3a:python_assign_not_recent"]["summary"]
    mix = build_training_mixes(qtok, gtok, raw_prompts)

    chat50_p = default_chat50_path()
    snap_it_st = Path.home() / ".cache" / "huggingface" / "hub" / "models--google--gemma-4-E2B-it" / "snapshots" / REV_E2B_IT
    assert snap_it_st.exists(), snap_it_st
    assert sha256_file(chat50_p) == EXPECTED_CHAT50_SHA
    chat50_reqs = list(json.loads(chat50_p.read_text(encoding="utf-8"))["requests"])
    assert len(chat50_reqs) == 50
    dd = gp_mod.default_data_dir()
    kl_tr, kl_dr, kl_dt, kl_meta = old_s2.build_mixed_kl_pool(
        dd / "live_sync_frames_pack.npz",
        qtok,
        gtok,
        gp_mod.KL_POOL_TRAIN_N,
        gp_mod.KL_DEV_N,
        gp_mod.KL_MAX_LEN,
        gp_mod.SEED_KL_SAMPLE,
        SEED_KL_SPLIT,
        chat50_reqs,
    )
    assert len(kl_tr) == gp_mod.KL_POOL_TRAIN_N and len(kl_dr) > 0 and len(kl_dt) > 0

    out = {
        "status": "SELF_TEST_PASS",
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "eval_n": len(records),
        "q_near_ids_sha256": sha256_id_lists(qn_ids),
        "e2_hashes": {k: v["prompts_sha256"] for k, v in aux["e2_cells"].items()},
        "mix_hashes": mix["hashes"],
        "consolidate_counts": mix["consolidate_counts"],
        "kl_meta": kl_meta,
        "kl_train_ids_sha256": sha256_id_lists(kl_tr),
        "chat50_sha256": EXPECTED_CHAT50_SHA,
        "ctrl_ranks_verified": sorted(ctrl_ranks["heads"].keys()),
        "param_counts": {
            "CHAT_OWN": head_param_count_gemma(CHAT_OWN),
            "CTRL_CHAT_OWN": head_param_count_gemma(CTRL_CHAT_OWN),
            "BASE_HEADS": head_param_count_gemma(BASE_HEADS),
            "CTRL_BASE_HEADS": head_param_count_gemma(CTRL_BASE_HEADS),
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    print(json.dumps(out, indent=2), flush=True)


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available(), "CUDA required"
    dev = torch.device("cuda:0")

    groups_req = [g.strip() for g in args.groups.split(",") if g.strip()]
    for g in groups_req:
        assert g in GROUP_SPECS, f"Unknown group: {g}"
    seeds_req = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    for s in seeds_req:
        assert s in SEEDS_3, f"Unknown seed: {s}"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = Path(args.report_path)

    print(f"[INIT] Revised Step 2 (~09:35/~10:10/~10:25 PT) groups={groups_req} seeds={seeds_req}", flush=True)
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    gtok = AutoTokenizer.from_pretrained("google/gemma-4-E2B-it", revision=REV_E2B_IT, local_files_only=True)

    spec_hashes = g1_mod.format_spec_hashes()
    assert spec_hashes == g2s1_mod.EXPECTED_SPEC_HASHES, spec_hashes
    records, slice_indices, all_cls, prompt_hashes = g2s1_mod.build_g1_eval_records(gtok)
    raw_prompts = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in records]
    pri_ids = [r["ids_pri"] for r in records]
    raw_ids = [r["ids_raw"] for r in records]
    fre_ids = [r["ids_fre"] for r in records]
    qn_ids = [s0b_mod.encode_q_near(gtok, rp) for rp in raw_prompts]
    qn_sha = sha256_id_lists(qn_ids)

    single_line_cells = sorted(
        sn for sn, idxs in slice_indices.items() if len(raw_prompts[idxs[0]].rstrip().splitlines()) == 1
    )
    aux = build_g1h_metas_and_e2_tables(gtok, records, slice_indices, raw_prompts)
    mix = build_training_mixes(qtok, gtok, raw_prompts)
    d10_tids = mix["d10_tids"]
    d10_set = set(d10_tids)

    chat50_p = default_chat50_path()
    chat50_sha = sha256_file(chat50_p)
    assert chat50_sha == EXPECTED_CHAT50_SHA
    chat50_reqs = list(json.loads(chat50_p.read_text(encoding="utf-8"))["requests"])
    chat50_ids = [
        gtok.encode(
            gtok.apply_chat_template(
                [{"role": "user", "content": r}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            ),
            add_special_tokens=False,
        )
        for r in chat50_reqs
    ]
    assert all(s[0] == BOS_ID and s[1] != BOS_ID for s in chat50_ids)
    chat50_ids_sha = sha256_id_lists(chat50_ids)

    dd = gp_mod.default_data_dir()
    kl_tr_seqs, kl_dv_raw, kl_dv_tpl, kl_meta = old_s2.build_mixed_kl_pool(
        dd / "live_sync_frames_pack.npz",
        qtok,
        gtok,
        gp_mod.KL_POOL_TRAIN_N,
        gp_mod.KL_DEV_N,
        gp_mod.KL_MAX_LEN,
        gp_mod.SEED_KL_SAMPLE,
        SEED_KL_SPLIT,
        chat50_reqs,
    )
    del qtok

    wt2_lines = json.loads((dd / "wikitext2_raw_test.json").read_text(encoding="utf-8"))
    wt2_all_ids = gtok.encode("\n\n".join(x for x in wt2_lines if str(x).strip()), add_special_tokens=False)
    wt2_chunks_raw = [
        wt2_all_ids[i : i + gp_mod.WT2_SEQ_LEN]
        for i in range(
            0,
            min(len(wt2_all_ids) - gp_mod.WT2_SEQ_LEN, gp_mod.WT2_MAX_CHUNKS * gp_mod.WT2_SEQ_LEN),
            gp_mod.WT2_SEQ_LEN,
        )
    ]
    wt2_chunks_bos = [[BOS_ID] + ch[:-1] for ch in wt2_chunks_raw]
    assert len(wt2_chunks_bos) == gp_mod.WT2_MAX_CHUNKS

    ans_tids_arr = np.asarray([r["ans_tid"] for r in records], dtype=np.int64)
    comp_tids_arr = np.asarray([r["comp_tid"] for r in records], dtype=np.int64)
    mid_tids_arr = np.asarray([r["mid_tid"] for r in records], dtype=np.int64)

    def _sum_st(t1_arr: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
        ok_all = t1_arr == ans_tids_arr
        out: dict[str, Any] = {}
        for sn, idxs in slice_indices.items():
            ix = np.asarray(idxs, dtype=np.int64)
            sub_t = t1_arr[ix]
            at, ct, mt = ans_tids_arr[ix], comp_tids_arr[ix], mid_tids_arr[ix]
            rec: dict[str, Any] = {
                "acc": round(float((sub_t == at).mean()), 5),
                "said_comp": round(float((sub_t == ct).mean()), 5),
                "said_other": round(float(((sub_t != at) & (sub_t != ct)).mean()), 5),
            }
            if records[idxs[0]]["is_digit"]:
                rec["non_digit"] = round(float(np.mean([int(t) not in d10_set for t in sub_t])), 5)
            if mt[0] >= 0:
                rec["said_mid"] = round(float((sub_t == mt).mean()), 5)
            out[sn] = rec
        for dtag in ("s2a", "s3a", "lk2_fresh", "lk3_fresh"):
            ks = [k for k in slice_indices if k.startswith(f"{dtag}:")]
            out[f"{dtag}:all_1280"] = {
                "acc": round(float(np.mean([out[k]["acc"] for k in ks])), 5),
                "said_comp": round(float(np.mean([out[k]["said_comp"] for k in ks])), 5),
                "said_other": round(float(np.mean([out[k]["said_other"] for k in ks])), 5),
            }
        return out, ok_all

    def _sum_free(replies: list[str]) -> tuple[dict[str, Any], str, np.ndarray]:
        hr = hashlib.sha256()
        for rp in replies:
            hr.update(rp.encode("utf-8", errors="replace") + b"\x00")
        ok_all = np.zeros(len(records), dtype=bool)
        out: dict[str, Any] = {}
        for sn, idxs in slice_indices.items():
            n = len(idxs)
            is_d = records[idxs[0]]["is_digit"]
            ca = cc = cm = cn = 0
            for i in idxs:
                rr = records[i]
                tag = (
                    g1_mod.score_free_digit(replies[i], rr["ans_str"], rr["comp_str"], rr["mid_str"])
                    if is_d
                    else g1_mod.score_free_word(replies[i], rr["ans_str"], rr["comp_str"], rr["classes_str"])
                )
                if tag == "ans":
                    ca += 1
                    ok_all[i] = True
                elif tag == "comp":
                    cc += 1
                elif tag == "mid":
                    cm += 1
                elif tag in ("no_number", "no_match"):
                    cn += 1
            rec = {
                "acc": round(ca / n, 5),
                "said_comp": round(cc / n, 5),
                "said_other": round((n - ca - cc) / n, 5),
                "no_parse_rate": round(cn / n, 5),
            }
            if records[idxs[0]]["mid_str"] is not None:
                rec["said_mid"] = round(cm / n, 5)
            out[sn] = rec
        for dtag in ("s2a", "s3a", "lk2_fresh", "lk3_fresh"):
            ks = [k for k in slice_indices if k.startswith(f"{dtag}:")]
            out[f"{dtag}:all_1280"] = {
                "acc": round(float(np.mean([out[k]["acc"] for k in ks])), 5),
                "said_comp": round(float(np.mean([out[k]["said_comp"] for k in ks])), 5),
                "said_other": round(float(np.mean([out[k]["said_other"] for k in ks])), 5),
                "no_parse_rate": round(float(np.mean([out[k]["no_parse_rate"] for k in ks])), 5),
            }
        return out, hr.hexdigest(), ok_all

    # Load SINGLE GPU model (exact old_s2 / Phase G1 loader + sdpa)
    snap_it = Path.home() / ".cache" / "huggingface" / "hub" / "models--google--gemma-4-E2B-it" / "snapshots" / REV_E2B_IT
    assert snap_it.exists(), f"Missing cached snapshot: {snap_it}"
    print(f"[MODEL] Loading SINGLE GPU model google/gemma-4-E2B-it@{REV_E2B_IT[:12]}...", flush=True)
    model, lm, _layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    assert softcap is not None and abs(float(softcap) - 30.0) < 1e-6, softcap
    layer_hds = {li: int(lm.layers[li].self_attn.head_dim) for li in ALL_TOUCHED_LAYERS}
    assert layer_hds == {24: 512, 27: 256, 29: 512}, layer_hds

    # Startup bf16 parity check
    with torch.inference_mode():
        tb, tab = gp_mod.make_padded_batch(pri_ids[:4], PAD_ID, dev)
        h_a = lm(input_ids=tb, attention_mask=tab, use_cache=False).last_hidden_state
        h_b = lm(input_ids=tb, attention_mask=tab, use_cache=False).last_hidden_state
        startup_diff = float((h_a - h_b).abs().max().item())
        assert startup_diff == 0.0
        del tb, tab, h_a, h_b

    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, ALL_TOUCHED_LAYERS)
    dev_ref_raw = old_s2.build_local_dev_ref_cache(lm, W_lm, softcap, kl_dv_raw, PAD_ID, dev, batch_size=4)
    dev_ref_tpl = old_s2.build_local_dev_ref_cache(lm, W_lm, softcap, kl_dv_tpl, PAD_ID, dev, batch_size=4)

    def _eval_e2_tables() -> dict[str, Any]:
        e2_out: dict[str, Any] = {}
        for ek, ed in aux["e2_cells"].items():
            at = np.asarray(ed["ans_tids"], dtype=np.int64)
            ct = np.asarray(ed["comp_tids"], dtype=np.int64)
            e2_out[ek] = {}
            for fm, ik in (("primary", "ids_pri"), ("raw", "ids_raw"), ("q_near", "ids_q_near")):
                t1, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, ed[ik], PAD_ID, d10_tids, batch_size=32)
                e2_out[ek][fm] = {
                    "acc": round(float((t1 == at).mean()), 5),
                    "said_comp": round(float((t1 == ct).mean()), 5),
                    "non_digit": round(float(np.mean([int(x) not in d10_set for x in t1])), 5),
                }
        return e2_out

    # Always build ref_chat_cache (~3s) for exact chat50 KL parity across resumed runs
    cc_0, ref_chat_cache = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, None)

    chat_p = out_dir / "eval_chat_alone.json"
    chat_t1p_path = out_dir / "preds_chat_alone_pri.npy"
    if chat_p.exists() and chat_t1p_path.exists():
        chat_rec = json.loads(chat_p.read_text(encoding="utf-8"))
        assert chat_rec["schema_version"] == EVAL_SCHEMA_VERSION
        assert chat_rec["chat_cost_50"]["replies_sha256"] == cc_0["replies_sha256"]
        t1_p0 = np.load(chat_t1p_path)
        _, base_cls_map = summarize_g1h_for_preds(t1_p0, slice_indices, aux["g1h_metas"], gtok, None)
        u_wt2_bos = float(chat_rec["wt2_bos_nll"])
        u_wt2_raw = float(chat_rec["wt2_raw_nll"])
        print(f"[CHAT_ALONE CACHE HIT] wt2_bos={u_wt2_bos:.6f} wt2_raw={u_wt2_raw:.6f}", flush=True)
    else:
        print("[EVAL 0] Evaluating untouched chat_alone (4 forms + E2 + WT2 + weak8 prose twins)...", flush=True)
        tb0 = time.time()
        inv0 = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, [])
        assert inv0["untargeted_q_o_and_donor_k_exact_match"] is True, inv0
        t1_p0, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, pri_ids, PAD_ID, all_cls, batch_size=32)
        sc_p0, _ = _sum_st(t1_p0)
        t1_r0, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, raw_ids, PAD_ID, all_cls, batch_size=32)
        sc_r0, _ = _sum_st(t1_r0)
        t1_q0, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, qn_ids, PAD_ID, all_cls, batch_size=32)
        sc_q0, _ = _sum_st(t1_q0)
        rep_f0 = g1_mod.batch_greedy_generate_gemma(model, gtok, fre_ids, max_new_tokens=16, batch_size=64, device=dev)
        sc_f0, fre_sha0, _ = _sum_free(rep_f0)
        del rep_f0
        e2_0 = _eval_e2_tables()
        u_wt2_raw = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_chunks_raw, 64))
        u_wt2_bos = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_chunks_bos, 64))
        dkl_r0 = old_s2.eval_dev_kl_gemma(lm, W_lm, softcap, dev_ref_raw, dev)
        dkl_t0 = old_s2.eval_dev_kl_gemma(lm, W_lm, softcap, dev_ref_tpl, dev)
        assert dkl_r0 < 1e-5 and dkl_t0 < 1e-5

        # Exact Phase G1 / Step 1 / G1(i) anchor assertions
        assert abs(sc_p0["s3a:python_assign_not_recent"]["acc"] - g2s1_mod.G1_ANCHOR_PRI_S3PY) < 1e-6
        assert abs(sc_r0["s3a:python_assign_not_recent"]["acc"] - g2s1_mod.G1_ANCHOR_RAW_S3PY) < 1e-6
        assert abs(sc_f0["s3a:python_assign_not_recent"]["acc"] - g2s1_mod.G1_ANCHOR_FRE_S3PY) < 1e-6
        assert abs(u_wt2_raw - g2s1_mod.G1_ANCHOR_WT2) < 1e-4
        assert abs(u_wt2_bos - EXPECTED_WT2_BOS_ANCHOR) < 1e-4
        assert abs(e2_0["s3a:table_rows_not_recent:E2"]["primary"]["acc"] - 0.99375) < 1e-6
        assert abs(e2_0["s3a:table_rows_recent:E2"]["primary"]["acc"] - 0.99375) < 1e-6

        # Weak-8 prose twins in primary AND Q_NEAR (~10:25 PT Sec 4)
        tw_res: dict[str, Any] = {}
        for sn, td in aux["weak8_twins"].items():
            at = np.asarray(td["ans_tids"], dtype=np.int64)
            tp, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, td["ids_pri"], PAD_ID, d10_tids, batch_size=32)
            tq, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, td["ids_q_near"], PAD_ID, d10_tids, batch_size=32)
            tw_res[sn] = {
                "is_strong_teacher_5": td["is_strong_teacher_5"],
                "is_strong_teacher_3": td["is_strong_teacher_3"],
                "primary_prose_twin_acc": round(float((tp == at).mean()), 5),
                "q_near_prose_twin_acc": round(float((tq == at).mean()), 5),
                "prompts_sha256": td["prompts_sha256"],
            }

        g1h_0, base_cls_map = summarize_g1h_for_preds(t1_p0, slice_indices, aux["g1h_metas"], gtok, None)
        np.save(out_dir / "preds_chat_alone_pri.tmp.npy", t1_p0.astype(np.uint32))
        os.replace(out_dir / "preds_chat_alone_pri.tmp.npy", chat_t1p_path)

        chat_rec = {
            "schema_version": EVAL_SCHEMA_VERSION,
            "arm": "chat_alone",
            "group": "chat_alone",
            "seed": None,
            "heads": [],
            "n_params": 0,
            "delta_l2": 0.0,
            "delta_sha256": None,
            "wt2_bos_nll": round(u_wt2_bos, 6),
            "d_wt2_bos_nll": 0.0,
            "wt2_raw_nll": round(u_wt2_raw, 6),
            "d_wt2_raw_nll": 0.0,
            "dev_kl_raw_bos": round(dkl_r0, 6),
            "dev_kl_template": round(dkl_t0, 6),
            "chat_cost_50": cc_0,
            "free_replies_sha256": fre_sha0,
            "e2_tables": e2_0,
            "weak8_prose_twins": tw_res,
            "g1h_primary": g1h_0,
            "forms": {"primary": sc_p0, "raw": sc_r0, "free": sc_f0, "q_near": sc_q0},
            "elapsed_eval_sec": round(time.time() - tb0, 2),
        }
        old_s2.atomic_write_json(chat_p, chat_rec)
        a_p = compute_aggregates(sc_p0)
        a_q = compute_aggregates(sc_q0)
        print(
            f"  [chat_alone OK] PRI W8={a_p['WEAK_8']:.5f} W6={a_p['WEAK_6']:.5f} "
            f"| QN W8={a_q['WEAK_8']:.5f} W6={a_q['WEAK_6']:.5f} "
            f"| wt2_bos={u_wt2_bos:.5f} wt2_raw={u_wt2_raw:.5f} ({chat_rec['elapsed_eval_sec']:.1f}s)",
            flush=True,
        )

    run_meta = {
        "startup_bf16_parity_max_abs_diff": startup_diff,
        "spec_hashes": spec_hashes,
        "prompt_hashes": prompt_hashes,
        "q_near_ids_sha256": qn_sha,
        "q_near_single_line_cells_count": len(single_line_cells),
        "q_near_single_line_cells": single_line_cells,
        "e2_hashes": {k: v["prompts_sha256"] for k, v in aux["e2_cells"].items()},
        "mix_hashes": mix["hashes"],
        "added_1600_meta": mix["added_meta"],
        "consolidate_counts": mix["consolidate_counts"],
        "kl_meta": kl_meta,
        "kl_train_ids_sha256": sha256_id_lists(kl_tr_seqs),
        "chat50_sha256": chat50_sha,
        "chat50_ids_sha256": chat50_ids_sha,
    }
    old_s2.atomic_write_json(out_dir / "step2_run_meta.json", run_meta)

    # Pre-cache CONSOLIDATE teacher probs only if CONSOLIDATE / CTRL_CONSOLIDATE requested
    need_teacher = any(GROUP_SPECS[g]["objective"] == "consolidate_soft_kl" for g in groups_req)
    teacher_probs_10 = None
    twin_row_for_idx = None
    if need_teacher:
        teacher_probs_10, t_meta = cache_consolidate_teacher_probs(
            lm,
            W_lm,
            softcap,
            mix["twin_pri_ids"],
            d10_tids,
            mix["twin_indices"],
            mix["broad_items"],
            out_dir / "consolidate_teacher_probs_10.pt",
            mix["hashes"]["consolidate_twins_5000_primary_ids_sha256"],
            dev,
            batch_size=32,
        )
        old_s2.atomic_write_json(out_dir / "consolidate_teacher_meta.json", t_meta)
        twin_row_for_idx = [-1] * len(mix["broad_items"])
        for row_i, bi in enumerate(mix["twin_indices"]):
            twin_row_for_idx[bi] = row_i

    # Execute requested (group, seed) jobs sequentially with atomic resume
    jobs = [(g, s) for g in groups_req for s in seeds_req]
    for ji, (gn, s) in enumerate(jobs, 1):
        spec = GROUP_SPECS[gn]
        heads = spec["heads"]
        obj = spec["objective"]
        an = f"{gn}_s{s}"
        dp = out_dir / f"delta_{an}.pt"
        ep = out_dir / f"eval_{an}.json"
        pp = out_dir / f"preds_{an}_pri.npy"

        if dp.exists():
            dsha = sha256_file(dp)
            pay = torch.load(dp, map_location="cpu", weights_only=True)
            tmeta = json.loads(str(pay["meta_json"]))
            print(f"[TRAIN SKIP {ji}/{len(jobs)}] {an}: cached {dp.name} (sha={dsha[:12]} L2={tmeta['delta_l2']:.4f})", flush=True)
        else:
            print(f"[TRAIN {ji}/{len(jobs)}] {an} heads={[f'L{l}H{h}' for l,h in heads]} mix={spec['mix']} obj={obj}...", flush=True)
            is_broad = spec["mix"] == "broad_9600"
            tr_ids = mix["broad_ids"] if is_broad else mix["nc_ids"]
            tr_ans = None if obj == "consolidate_soft_kl" else (mix["broad_ans"] if is_broad else mix["nc_ans"])
            rng_seed = (SEED_TRAIN_BASE_BROAD if is_broad else SEED_TRAIN_BASE_NC) + s
            tmeta = train_one_delta(
                an,
                gn,
                s,
                heads,
                obj,
                tr_ids,
                tr_ans,
                twin_row_for_idx if obj == "consolidate_soft_kl" else None,
                teacher_probs_10 if obj == "consolidate_soft_kl" else None,
                d10_tids,
                kl_tr_seqs,
                lm,
                W_lm,
                softcap,
                orig_snap,
                dp,
                rng_seed,
                float(args.lambda_kl),
                dev,
            )
            dsha = sha256_file(dp)
            print(f"  [SAVED] {dp.name} sha={dsha[:12]} L2={tmeta['delta_l2']:.4f} ({tmeta['elapsed_train_sec']:.1f}s)", flush=True)

        eval_ok = False
        if ep.exists() and pp.exists():
            try:
                ec = json.loads(ep.read_text(encoding="utf-8"))
                if ec.get("schema_version") == EVAL_SCHEMA_VERSION and ec.get("delta_sha256") == dsha:
                    eval_ok = True
                    ap = compute_aggregates(ec["forms"]["primary"])
                    print(
                        f"[EVAL SKIP {ji}/{len(jobs)}] {an}: W8={ap['WEAK_8']:.4f} W6={ap['WEAK_6']:.4f} "
                        f"dWT2_bos={ec['d_wt2_bos_nll']:+.5f}",
                        flush=True,
                    )
            except Exception:
                eval_ok = False

        if not eval_ok:
            te = time.time()
            apply_info = old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dp)
            inv_info = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(heads))
            assert inv_info["untargeted_q_o_and_donor_k_exact_match"] is True, inv_info

            t1_p, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, pri_ids, PAD_ID, all_cls, batch_size=32)
            sc_p, _ = _sum_st(t1_p)
            t1_r, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, raw_ids, PAD_ID, all_cls, batch_size=32)
            sc_r, _ = _sum_st(t1_r)
            t1_q, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, qn_ids, PAD_ID, all_cls, batch_size=32)
            sc_q, _ = _sum_st(t1_q)
            rep_f = g1_mod.batch_greedy_generate_gemma(model, gtok, fre_ids, max_new_tokens=16, batch_size=64, device=dev)
            sc_f, fre_sha, _ = _sum_free(rep_f)
            del rep_f
            e2_res = _eval_e2_tables()
            wt2_raw = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_chunks_raw, 64))
            wt2_bos = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_chunks_bos, 64))
            dkl_r = old_s2.eval_dev_kl_gemma(lm, W_lm, softcap, dev_ref_raw, dev)
            dkl_t = old_s2.eval_dev_kl_gemma(lm, W_lm, softcap, dev_ref_tpl, dev)
            cc_res, _ = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, ref_chat_cache)
            g1h_res, _ = summarize_g1h_for_preds(t1_p, slice_indices, aux["g1h_metas"], gtok, base_cls_map)

            old_s2.restore_q_weights_any_hd(lm, orig_snap)

            tmp_pp = out_dir / f"preds_{an}_pri.tmp.npy"
            np.save(tmp_pp, t1_p.astype(np.uint32))
            os.replace(tmp_pp, pp)

            arm_rec = {
                "schema_version": EVAL_SCHEMA_VERSION,
                "arm": an,
                "group": gn,
                "seed": s,
                "heads": [f"L{li}H{hi}" for li, hi in heads],
                "n_params": head_param_count_gemma(heads),
                "delta_l2": tmeta["delta_l2"],
                "delta_sha256": dsha,
                "train_meta": tmeta,
                "apply_info": apply_info,
                "invariance": inv_info,
                "wt2_bos_nll": round(wt2_bos, 6),
                "d_wt2_bos_nll": round(wt2_bos - u_wt2_bos, 6),
                "wt2_raw_nll": round(wt2_raw, 6),
                "d_wt2_raw_nll": round(wt2_raw - u_wt2_raw, 6),
                "dev_kl_raw_bos": round(dkl_r, 6),
                "dev_kl_template": round(dkl_t, 6),
                "chat_cost_50": cc_res,
                "free_replies_sha256": fre_sha,
                "e2_tables": e2_res,
                "g1h_primary": g1h_res,
                "forms": {"primary": sc_p, "raw": sc_r, "free": sc_f, "q_near": sc_q},
                "elapsed_eval_sec": round(time.time() - te, 2),
            }
            old_s2.atomic_write_json(ep, arm_rec)
            ap = compute_aggregates(sc_p)
            aq = compute_aggregates(sc_q)
            print(
                f"  [EVAL {ji}/{len(jobs)} OK] {an}: PRI W8={ap['WEAK_8']:.4f} W6={ap['WEAK_6']:.4f} "
                f"sV1={sc_p['scope_V1:py_nocmt']['acc']:.3f} sV2={sc_p['scope_V2:py_nocmt']['acc']:.3f} "
                f"kv={sc_p['s3a:kv_log_not_recent']['acc']:.3f} tb={sc_p['s3a:table_rows_not_recent']['acc']:.3f} "
                f"py={sc_p['s3a:python_assign_not_recent']['acc']:.3f} | "
                f"QN W6={aq['WEAK_6']:.4f} | dWT2_bos={arm_rec['d_wt2_bos_nll']:+.5f} "
                f"c50_id={cc_res['frac_identical_text']:.2f} ({arm_rec['elapsed_eval_sec']:.1f}s)",
                flush=True,
            )

    # Assemble live summary JSON into out_dir (and write tracked report_path only when --write-report or complete)
    snap_path = out_dir / "step2_live_snapshot_report.json"
    rep = assemble_report(out_dir, snap_path, run_meta=run_meta)
    print(f"[SNAPSHOT] {snap_path.name}: status={rep['status']} n_deltas={rep['n_deltas_completed']}/24", flush=True)
    if args.write_report or rep["status"] == "OK_COMPLETE_24":
        old_s2.atomic_write_json(report_path, rep)
        print(f"[REPORT WRITTEN] {report_path} (SHA={sha256_file(report_path)})", flush=True)
    for an, hl in rep["headline_table_primary"].items():
        print(
            f"  [HEADLINE] {an:12s} W8={hl['WEAK_8_mean']:.4f}({hl['WEAK_8_label']}) "
            f"W6={hl['WEAK_6_mean']:.4f}({hl['WEAK_6_label']}) "
            f"dW6_pri={hl['WEAK_6_gain_primary']:+.4f} dW6_qn={hl['WEAK_6_gain_q_near']:+.4f} "
            f"dWT2_bos={hl['dWT2_with_BOS_mean']:+.5f} missed={hl['n_missed_cost_bars']}",
            flush=True,
        )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self_test", "run", "assemble"), default="self_test")
    ap.add_argument("--groups", default=",".join(ALL_GROUP_ORDER))
    ap.add_argument("--seeds", default="101,102,103")
    ap.add_argument("--lambda-kl", type=float, default=gp_mod.LAMBDA_KL)
    ap.add_argument("--out-dir", default=str(default_out_dir()))
    ap.add_argument("--report-path", default=str(default_report_path()))
    ap.add_argument("--write-report", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "self_test":
        mode_self_test()
    elif args.mode == "assemble":
        rep = assemble_report(Path(args.out_dir), Path(args.report_path))
        print(
            f"[ASSEMBLED] status={rep['status']} n_deltas={rep['n_deltas_completed']}/24 "
            f"sha={sha256_file(Path(args.report_path))}",
            flush=True,
        )
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
