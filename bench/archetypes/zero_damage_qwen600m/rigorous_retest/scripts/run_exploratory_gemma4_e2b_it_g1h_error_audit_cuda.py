#!/usr/bin/env python3
"""
Exploratory Phase G1(h) — WHAT THE WRONG ANSWER IS (`google/gemma-4-E2B-it`).

Authority:
  AUTHOR'S NOTE (2026-12-07 ~09:35 PT) (paper agent), Phase G1(h) (forward-only).
  Primary prompt form (chat template with answer stem prefilled, enable_thinking=False).

Evaluates:
  - Untouched chat (`google/gemma-4-E2B-it@4adf1574`):
      * s3a:python_assign_not_recent (160)
      * s3a:kv_log_not_recent (160)
      * s3a:table_rows_not_recent (160)
      * s3a:table_rows_recent (160)
      * c2:lookup_3assign:A3 (160)
      * companion baseline: s2a:python_assign_not_recent (160)
  - Chat + saved 53050c00 `Q_only` seed 101 delta (`delta_Q_only_s101.pt`):
      * s2a:python_assign_not_recent (160)
      * s3a:python_assign_not_recent (160)
    Plus exact paired error transition matrices (untouched -> chat+Q_only_s101).

Error classes (counts only, zero prompt or reply text stored):
  1. last_line_other_name   : the last line's value, when that line belongs to another name
  2. earlier_line_other_name: another name's value from an earlier line
  3. older_val_asked_name   : an older value of the asked name (first or middle; sub-counts reported)
  4. prompt_digit_non_value : a digit in the prompt that is no line's value
  5. digit_not_in_prompt    : a digit that is not in the prompt
  (Plus non_digit tracked separately if top-1 token is not an ASCII single digit '0'..'9'.)

Referee prediction (~09:35 PT, logged before running):
  - On Python cells, classes 1 and 2 together hold >= 0.60 of wrong answers, and class 1 > class 2.
  - On tables, one class holds >= 0.70, it is the same class in both table cells, and it is not class 3.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_boundary_cuda as bnd_mod  # noqa: E402
import run_exploratory_clean_wording_and_hint_cuda as cw_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REV_E2B_IT = g1_mod.REV_E2B_IT
PAD_ID = g1_mod.PAD_ID
BOS_ID = g1_mod.BOS_ID

CLASS_KEYS: tuple[str, ...] = (
    "c1_last_line_other_name",
    "c2_earlier_line_other_name",
    "c3_older_val_asked_name",
    "c4_prompt_digit_non_value",
    "c5_digit_not_in_prompt",
    "c6_non_digit_token",
)

# Exact anchors from G1 (0e8bbca) and G2 Step 1 (3283d986), primary prompt form
EXPECTED_PRIMARY_SPEC_SHA = "69c3c95ddff2e12e0c2e615dab32bebcc6240830d88f84c99800e451998640a7"
EXPECTED_ANCHORS_UNT = {
    "s3a:python_assign_not_recent": 0.81875,
    "s3a:kv_log_not_recent": 0.53125,
    "s3a:table_rows_not_recent": 0.0,
    "s3a:table_rows_recent": 0.0,
    "c2:lookup_3assign:A3": 0.34375,
    "s2a:python_assign_not_recent": 0.8125,
}
EXPECTED_ANCHORS_Q101 = {
    "s2a:python_assign_not_recent": 0.70625,
    "s3a:python_assign_not_recent": 0.74375,
}

REFEREE_PRED = (
    "On the Python cells, classes 1 and 2 together hold 0.60 or more of the wrong answers, "
    "and class 1 is the larger. On tables one class holds 0.70 or more, it is the same class "
    "in both table cells, and it is not class 3."
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def parse_stmts_s2a_s3a(item: dict[str, Any]) -> dict[str, Any]:
    """Extract canonical statement list & candidate sets for s2a/s3a items."""
    stmts = [(str(ent), str(val)) for ent, val in item["stmts"]]
    q_ent = str(item["query_ent"])
    ans_str = str(item["ans_val"])
    assert stmts[int(item["k_ans"])] == (q_ent, ans_str)
    all_line_vals = [v for _, v in stmts]
    all_prompt_digits = set(re.findall(r"\d", str(item["prompt"])))
    non_val_digits = all_prompt_digits - set(all_line_vals)
    last_ent, last_val = stmts[-1]
    asked_older_first = str(item["val_first"]) if "val_first" in item else str(item["stale_vals"][0])
    asked_older_mid = str(item["val_mid"]) if "val_mid" in item else None
    asked_older = {str(v) for v in item["stale_vals"]}
    earlier_other = {v for ent, v in stmts[:-1] if ent != q_ent}
    last_other = {last_val} if last_ent != q_ent else set()
    return {
        "prompt": str(item["prompt"]),
        "stmts": stmts,
        "query_ent": q_ent,
        "ans_str": ans_str,
        "c1_vals": last_other,
        "c2_vals": earlier_other,
        "c3_vals": asked_older,
        "c3_first": asked_older_first,
        "c3_mid": asked_older_mid,
        "c4_vals": non_val_digits,
        "all_prompt_digits": all_prompt_digits,
        "has_dup_line_vals": len(all_line_vals) != len(set(all_line_vals)),
    }


def parse_stmts_c2_l3_a3(item: dict[str, Any]) -> dict[str, Any]:
    """Extract canonical var=digit lines & candidate sets for c2:lookup_3assign:A3."""
    p3 = cw_mod.to_form_a3(str(item["prompt"]))
    assigns = [(m.group(1), m.group(2)) for m in re.finditer(r"^([A-Za-z_]\w*)\s*=\s*(\d+)\s*$", p3, flags=re.M)]
    assert len(assigns) >= 4, f"Unexpected assign count: {len(assigns)}"
    ans_str = str(item["ans_str"])
    comp_str = str(item["comp_str"])
    mid_str = str(item["mid_str"])
    # Identify asked variable strictly from the line matching ans_str (unique digits verified)
    all_line_vals = [v for _, v in assigns]
    assert len(all_line_vals) == len(set(all_line_vals)), "Duplicate line values in c2:lookup_3assign:A3!"
    ans_matches = [i for i, (_, v) in enumerate(assigns) if v == ans_str]
    assert len(ans_matches) == 1
    q_ent = assigns[ans_matches[0]][0]
    asked_idxs = [i for i, (e, _) in enumerate(assigns) if e == q_ent]
    assert len(asked_idxs) == 3, f"Expected 3 assigns to asked var, got {len(asked_idxs)}"
    assert assigns[asked_idxs[0]][1] == comp_str
    assert assigns[asked_idxs[1]][1] == mid_str
    assert assigns[asked_idxs[2]][1] == ans_str

    all_prompt_digits = set(re.findall(r"\d", p3))
    non_val_digits = all_prompt_digits - set(all_line_vals)
    last_ent, last_val = assigns[-1]
    last_other = {last_val} if last_ent != q_ent else set()
    earlier_other = {v for e, v in assigns[:-1] if e != q_ent}
    asked_older = {comp_str, mid_str}
    return {
        "prompt": p3,
        "stmts": assigns,
        "query_ent": q_ent,
        "ans_str": ans_str,
        "c1_vals": last_other,
        "c2_vals": earlier_other,
        "c3_vals": asked_older,
        "c3_first": comp_str,
        "c3_mid": mid_str,
        "c4_vals": non_val_digits,
        "all_prompt_digits": all_prompt_digits,
        "has_dup_line_vals": False,
    }


def classify_prediction(pred_digit: str | None, meta: dict[str, Any]) -> dict[str, Any]:
    """Classify a single top-1 prediction into correct or one of G1(h) classes 1..5 (+non_digit)."""
    if pred_digit is None:
        return {"is_correct": False, "cls": "c6_non_digit_token", "c3_sub": None, "line_idx": "non_digit", "multi_match": False}
    if pred_digit == meta["ans_str"]:
        li = next((i for i, (_, v) in enumerate(meta["stmts"]) if v == pred_digit), -1)
        return {"is_correct": True, "cls": "correct", "c3_sub": None, "line_idx": str(li), "multi_match": False}

    hits = []
    if pred_digit in meta["c1_vals"]:
        hits.append("c1_last_line_other_name")
    if pred_digit in meta["c2_vals"]:
        hits.append("c2_earlier_line_other_name")
    if pred_digit in meta["c3_vals"]:
        hits.append("c3_older_val_asked_name")
    if pred_digit in meta["c4_vals"]:
        hits.append("c4_prompt_digit_non_value")
    if not hits:
        assert pred_digit not in meta["all_prompt_digits"], f"Missed prompt digit {pred_digit}"
        hits.append("c5_digit_not_in_prompt")

    cls = hits[0]
    c3_sub = None
    if cls == "c3_older_val_asked_name":
        if pred_digit == meta["c3_first"]:
            c3_sub = "first"
        elif meta["c3_mid"] is not None and pred_digit == meta["c3_mid"]:
            c3_sub = "mid"
        else:
            c3_sub = "other_stale"

    line_idxs = [i for i, (_, v) in enumerate(meta["stmts"]) if v == pred_digit]
    li_tag = str(line_idxs[-1]) if line_idxs else "not_in_lines"
    return {
        "is_correct": False,
        "cls": cls,
        "c3_sub": c3_sub,
        "line_idx": li_tag,
        "multi_match": len(hits) > 1,
    }


def summarize_cell(preds: list[str | None], metas: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(metas)
    counts = {k: 0 for k in CLASS_KEYS}
    c3_sub_counts = {"first": 0, "mid": 0}
    digit_hist_wrong = {str(d): 0 for d in range(10)}
    line_idx_wrong: dict[str, int] = {}
    dist_from_end_wrong: dict[str, int] = {}
    n_correct = 0
    n_multi = 0
    per_item_cls: list[str] = []

    avail = {
        "c1_last_line_other_name": sum(1 for m in metas if len(m["c1_vals"]) > 0),
        "c2_earlier_line_other_name": sum(1 for m in metas if len(m["c2_vals"]) > 0),
        "c3_older_val_asked_name": sum(1 for m in metas if len(m["c3_vals"]) > 0),
        "c4_prompt_digit_non_value": sum(1 for m in metas if len(m["c4_vals"]) > 0),
        "c5_digit_not_in_prompt": sum(1 for m in metas if len(set("0123456789") - m["all_prompt_digits"]) > 0),
    }

    for pd, m in zip(preds, metas):
        res = classify_prediction(pd, m)
        per_item_cls.append(res["cls"])
        if res["is_correct"]:
            n_correct += 1
            continue
        counts[res["cls"]] += 1
        if res["multi_match"]:
            n_multi += 1
        if res["c3_sub"] in c3_sub_counts:
            c3_sub_counts[res["c3_sub"]] += 1
        if pd is not None and pd in digit_hist_wrong:
            digit_hist_wrong[pd] += 1
        lt = res["line_idx"]
        line_idx_wrong[lt] = line_idx_wrong.get(lt, 0) + 1
        if lt.isdigit():
            k_tot = len(m["stmts"])
            df = f"end-{k_tot - 1 - int(lt)}"
            dist_from_end_wrong[df] = dist_from_end_wrong.get(df, 0) + 1
        else:
            dist_from_end_wrong[lt] = dist_from_end_wrong.get(lt, 0) + 1

    n_wrong = n - n_correct
    assert sum(counts.values()) == n_wrong
    fracs = {k: (round(counts[k] / n_wrong, 5) if n_wrong > 0 else 0.0) for k in CLASS_KEYS}
    non_existent_classes = [k for k, v in avail.items() if v == 0]
    top_cls = max(CLASS_KEYS, key=lambda k: counts[k]) if n_wrong > 0 else None

    return {
        "n_items": n,
        "n_correct": n_correct,
        "n_wrong": n_wrong,
        "acc": round(n_correct / n, 5),
        "n_items_with_dup_line_vals": sum(1 for m in metas if m["has_dup_line_vals"]),
        "n_wrong_multi_class_overlap": n_multi,
        "class_exists_item_counts": avail,
        "classes_that_do_not_exist": non_existent_classes,
        "wrong_counts": counts,
        "wrong_fracs_of_wrong": fracs,
        "c1_plus_c2_count": counts["c1_last_line_other_name"] + counts["c2_earlier_line_other_name"],
        "c1_plus_c2_frac_of_wrong": round((counts["c1_last_line_other_name"] + counts["c2_earlier_line_other_name"]) / n_wrong, 5) if n_wrong > 0 else 0.0,
        "c3_sub_counts": c3_sub_counts,
        "dominant_wrong_class": top_cls,
        "dominant_wrong_frac": fracs[top_cls] if top_cls else 0.0,
        "wrong_by_line_idx": dict(sorted(line_idx_wrong.items())),
        "wrong_by_dist_from_last_line": dict(sorted(dist_from_end_wrong.items())),
        "wrong_digit_histogram": digit_hist_wrong,
        "_per_item_cls": per_item_cls,
    }


def paired_transition(cls_before: list[str], cls_after: list[str]) -> dict[str, Any]:
    assert len(cls_before) == len(cls_after)
    kept = broken = fixed = still_wrong = 0
    broken_to: dict[str, int] = {}
    fixed_from: dict[str, int] = {}
    still_wrong_trans: dict[str, int] = {}
    for b, a in zip(cls_before, cls_after):
        if b == "correct" and a == "correct":
            kept += 1
        elif b == "correct" and a != "correct":
            broken += 1
            broken_to[a] = broken_to.get(a, 0) + 1
        elif b != "correct" and a == "correct":
            fixed += 1
            fixed_from[b] = fixed_from.get(b, 0) + 1
        else:
            still_wrong += 1
            tk = f"{b}->{a}"
            still_wrong_trans[tk] = still_wrong_trans.get(tk, 0) + 1
    return {
        "n": len(cls_before),
        "kept_right": kept,
        "broken": broken,
        "fixed": fixed,
        "still_wrong": still_wrong,
        "net_acc_delta": round((fixed - broken) / len(cls_before), 5),
        "broken_added_error_classes": dict(sorted(broken_to.items(), key=lambda kv: -kv[1])),
        "fixed_removed_error_classes": dict(sorted(fixed_from.items(), key=lambda kv: -kv[1])),
        "still_wrong_transitions": dict(sorted(still_wrong_trans.items(), key=lambda kv: -kv[1])),
    }


def evaluate_referee_checks(unt_cells: dict[str, Any], q101_cells: dict[str, Any]) -> dict[str, Any]:
    py_checks = {}
    for label, rec in [
        ("unt:s3a:python_assign_not_recent", unt_cells["s3a:python_assign_not_recent"]),
        ("unt:s2a:python_assign_not_recent", unt_cells["s2a:python_assign_not_recent"]),
        ("unt:c2:lookup_3assign:A3", unt_cells["c2:lookup_3assign:A3"]),
        ("q101:s3a:python_assign_not_recent", q101_cells["s3a:python_assign_not_recent"]),
        ("q101:s2a:python_assign_not_recent", q101_cells["s2a:python_assign_not_recent"]),
    ]:
        c1 = rec["wrong_counts"]["c1_last_line_other_name"]
        c2 = rec["wrong_counts"]["c2_earlier_line_other_name"]
        f12 = rec["c1_plus_c2_frac_of_wrong"]
        py_checks[label] = {
            "n_wrong": rec["n_wrong"],
            "c1": c1,
            "c2": c2,
            "c1_plus_c2_frac": f12,
            "ge_060": bool(f12 >= 0.60 - 1e-12),
            "c1_gt_c2": bool(c1 > c2),
            "both_met": bool(f12 >= 0.60 - 1e-12 and c1 > c2),
        }
    tbn = unt_cells["s3a:table_rows_not_recent"]
    tbr = unt_cells["s3a:table_rows_recent"]
    tbl_check = {
        "tb_nr_dominant": tbn["dominant_wrong_class"],
        "tb_nr_frac": tbn["dominant_wrong_frac"],
        "tb_rc_dominant": tbr["dominant_wrong_class"],
        "tb_rc_frac": tbr["dominant_wrong_frac"],
        "both_ge_070": bool(tbn["dominant_wrong_frac"] >= 0.70 - 1e-12 and tbr["dominant_wrong_frac"] >= 0.70 - 1e-12),
        "same_class": bool(tbn["dominant_wrong_class"] == tbr["dominant_wrong_class"] and tbn["dominant_wrong_class"] is not None),
        "not_class_3": bool(tbn["dominant_wrong_class"] != "c3_older_val_asked_name" and tbr["dominant_wrong_class"] != "c3_older_val_asked_name"),
    }
    tbl_check["all_met"] = bool(tbl_check["both_ge_070"] and tbl_check["same_class"] and tbl_check["not_class_3"])
    return {
        "python_cells": py_checks,
        "all_python_cells_met": all(v["both_met"] for v in py_checks.values()),
        "tables": tbl_check,
    }


def mode_self_test() -> None:
    t0 = time.time()
    meta = {
        "prompt": "A = 1\nB = 2\nA = 3\nC = 4\n# v8\nQ A?",
        "stmts": [("A", "1"), ("B", "2"), ("A", "3"), ("C", "4")],
        "query_ent": "A",
        "ans_str": "3",
        "c1_vals": {"4"},
        "c2_vals": {"2"},
        "c3_vals": {"1"},
        "c3_first": "1",
        "c3_mid": None,
        "c4_vals": {"8"},
        "all_prompt_digits": {"1", "2", "3", "4", "8"},
        "has_dup_line_vals": False,
    }
    assert classify_prediction("3", meta)["cls"] == "correct"
    assert classify_prediction("4", meta)["cls"] == "c1_last_line_other_name"
    assert classify_prediction("2", meta)["cls"] == "c2_earlier_line_other_name"
    assert classify_prediction("1", meta)["cls"] == "c3_older_val_asked_name"
    assert classify_prediction("1", meta)["c3_sub"] == "first"
    assert classify_prediction("8", meta)["cls"] == "c4_prompt_digit_non_value"
    assert classify_prediction("9", meta)["cls"] == "c5_digit_not_in_prompt"
    assert classify_prediction(None, meta)["cls"] == "c6_non_digit_token"

    # Parse actual real generated datasets on CPU (zero GPU, counts only)
    s2a = gc_mod.ch_mod.generate_lookup_dataset(seed=gc_mod.SEED_SCREEN_2A, n_per_cell=160)
    s3a = gc_mod.pa_mod.generate_three_assign_dataset(seed=gc_mod.SEED_SCREEN_3A, n_per_cell=160)
    cd = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_DISC, n_per_form=160)
    cc = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_CONF, n_per_form=160)
    prior = {x["prompt"] for fd in (cd, cc) for fdict in fd.values() for lst in fdict.values() for x in lst}
    c2 = gc_mod.generate_census_dataset(seed=bnd_mod.SEED_CENSUS_CONF2, n_per_form=160, exclude_prompts=prior)

    parsed_counts = {}
    for nm, lst, fn in [
        ("s2a:py_nr", [x for x in s2a if x["layout"] == "python_assign" and not x["is_recent"]], parse_stmts_s2a_s3a),
        ("s3a:py_nr", [x for x in s3a if x["layout"] == "python_assign" and not x["is_recent"]], parse_stmts_s2a_s3a),
        ("s3a:kv_nr", [x for x in s3a if x["layout"] == "kv_log" and not x["is_recent"]], parse_stmts_s2a_s3a),
        ("s3a:tb_nr", [x for x in s3a if x["layout"] == "table_rows" and not x["is_recent"]], parse_stmts_s2a_s3a),
        ("s3a:tb_rc", [x for x in s3a if x["layout"] == "table_rows" and x["is_recent"]], parse_stmts_s2a_s3a),
        ("c2:l3:A3", c2["lookup_3assign"]["A"], parse_stmts_c2_l3_a3),
    ]:
        ms = [fn(x) for x in lst]
        assert len(ms) == 160 and all(not m["has_dup_line_vals"] for m in ms)
        parsed_counts[nm] = {
            "n": len(ms),
            "c1_avail": sum(1 for m in ms if m["c1_vals"]),
            "c2_avail": sum(1 for m in ms if m["c2_vals"]),
            "c3_avail": sum(1 for m in ms if m["c3_vals"]),
            "c4_avail": sum(1 for m in ms if m["c4_vals"]),
        }

    pt = paired_transition(["correct", "correct", "c1_last_line_other_name", "c2_earlier_line_other_name"],
                           ["correct", "c1_last_line_other_name", "correct", "c1_last_line_other_name"])
    assert pt["kept_right"] == 1 and pt["broken"] == 1 and pt["fixed"] == 1 and pt["still_wrong"] == 1

    print(
        json.dumps(
            {
                "status": "SELF_TEST_PASS",
                "script_sha256": sha256_file(Path(__file__).resolve()),
                "parsed_availability": parsed_counts,
                "elapsed_sec": round(time.time() - t0, 3),
            }
        )
    )


def mode_run(args: argparse.Namespace) -> None:
    t_start = time.time()
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    home = Path.home()
    snap_it = gp_mod.default_hf_hub() / "models--google--gemma-4-E2B-it" / "snapshots" / REV_E2B_IT
    delta_q101 = Path(args.delta_q101)
    assert snap_it.exists() and delta_q101.exists(), (snap_it, delta_q101)
    delta_q101_sha = sha256_file(delta_q101)

    spec_hashes = g1_mod.format_spec_hashes()
    assert spec_hashes["primary"] == EXPECTED_PRIMARY_SPEC_SHA

    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    digit_tid_by_str = {str(d): int(gtok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)}
    str_by_digit_tid = {v: k for k, v in digit_tid_by_str.items()}
    d10_tids = sorted(digit_tid_by_str.values())

    # Build canonical datasets (exact G1/G2 seeds)
    s2a = gc_mod.ch_mod.generate_lookup_dataset(seed=gc_mod.SEED_SCREEN_2A, n_per_cell=160)
    s3a = gc_mod.pa_mod.generate_three_assign_dataset(seed=gc_mod.SEED_SCREEN_3A, n_per_cell=160)
    cd = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_DISC, n_per_form=160)
    cc = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_CONF, n_per_form=160)
    prior = {x["prompt"] for fd in (cd, cc) for fdict in fd.values() for lst in fdict.values() for x in lst}
    c2 = gc_mod.generate_census_dataset(seed=bnd_mod.SEED_CENSUS_CONF2, n_per_form=160, exclude_prompts=prior)

    cell_metas: dict[str, list[dict[str, Any]]] = {
        "s3a:python_assign_not_recent": [parse_stmts_s2a_s3a(x) for x in s3a if x["layout"] == "python_assign" and not x["is_recent"]],
        "s3a:kv_log_not_recent": [parse_stmts_s2a_s3a(x) for x in s3a if x["layout"] == "kv_log" and not x["is_recent"]],
        "s3a:table_rows_not_recent": [parse_stmts_s2a_s3a(x) for x in s3a if x["layout"] == "table_rows" and not x["is_recent"]],
        "s3a:table_rows_recent": [parse_stmts_s2a_s3a(x) for x in s3a if x["layout"] == "table_rows" and x["is_recent"]],
        "c2:lookup_3assign:A3": [parse_stmts_c2_l3_a3(x) for x in c2["lookup_3assign"]["A"]],
        "s2a:python_assign_not_recent": [parse_stmts_s2a_s3a(x) for x in s2a if x["layout"] == "python_assign" and not x["is_recent"]],
    }

    cell_ids_pri: dict[str, list[list[int]]] = {}
    cell_hashes: dict[str, str] = {}
    for cn, ms in cell_metas.items():
        ids_l = [g1_mod.encode_primary(gtok, m["prompt"]) for m in ms]
        cell_ids_pri[cn] = ids_l
        hh = hashlib.sha256()
        for seq, m in zip(ids_l, ms):
            hh.update(bytes(f"{cn}|{seq}|{m['ans_str']}\n", "utf-8"))
        cell_hashes[cn] = hh.hexdigest()

    # Load SINGLE GPU model
    model, lm, _layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    orig_w = gp_mod.snapshot_target_weights(lm)

    # Startup bf16 parity check
    with torch.inference_mode():
        pi, pa = gp_mod.make_padded_batch(cell_ids_pri["s3a:python_assign_not_recent"][:4], PAD_ID, dev)
        rl = model(input_ids=pi, attention_mask=pa, logits_to_keep=1, use_cache=False).logits[:, -1, :]
        hl = lm(input_ids=pi, attention_mask=pa, use_cache=False).last_hidden_state[:, -1, :]
        ob = gp_mod.apply_softcap(F.linear(hl, W_lm), softcap)
        bf16_par = float((ob.float() - rl.float()).abs().max().item())
        assert bf16_par < 1e-3, bf16_par
        del pi, pa, rl, hl, ob

    # Build exact G1/G2 10,880-item primary list so length-sorted bs=32 padding matches 0e8bbca & 3283d986 bit-for-bit
    g1_records, g1_slice_indices, _g1_all_cls, g1_prompt_hashes = g2s1_mod.build_g1_eval_records(gtok)
    all_pri_ids = [r["ids_pri"] for r in g1_records]
    for cn, ids_l in cell_ids_pri.items():
        ix = g1_slice_indices[cn]
        assert [all_pri_ids[i] for i in ix] == ids_l, f"Token ID mismatch vs G1 on {cn}!"

    def _eval_cells(names: list[str]) -> tuple[dict[str, Any], dict[str, list[str]]]:
        t1_all, cls_lg_all = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, all_pri_ids, PAD_ID, d10_tids, batch_size=32)
        res_out: dict[str, Any] = {}
        cls_map: dict[str, list[str]] = {}
        for cn in names:
            ix = np.asarray(g1_slice_indices[cn], dtype=np.int64)
            t1_full = t1_all[ix]
            cls_lg = cls_lg_all[ix]
            # Track both full-vocab top-1 and restricted 10-digit top-1 (note if any non-digit occurs)
            preds_full = [str_by_digit_tid.get(int(t), None) for t in t1_full]
            sc = summarize_cell(preds_full, cell_metas[cn])
            cls_map[cn] = sc.pop("_per_item_cls")
            # Restricted 10-digit top-1 summary if any non-digit appeared
            if sc["wrong_counts"]["c6_non_digit_token"] > 0:
                best_d_idx = np.argmax(cls_lg, axis=-1).tolist()
                preds_d10 = [str_by_digit_tid[d10_tids[j]] for j in best_d_idx]
                sc_d10 = summarize_cell(preds_d10, cell_metas[cn])
                sc_d10.pop("_per_item_cls")
                sc["restricted_d10_summary"] = {
                    "acc": sc_d10["acc"],
                    "wrong_counts": sc_d10["wrong_counts"],
                    "wrong_fracs_of_wrong": sc_d10["wrong_fracs_of_wrong"],
                }
            # Track mean logit margin & non-digit top-1 token ID histogram (IDs only, no text!)
            nondig_tid_counts: dict[str, int] = {}
            for t in t1_full:
                if int(t) not in str_by_digit_tid:
                    k = str(int(t))
                    nondig_tid_counts[k] = nondig_tid_counts.get(k, 0) + 1
            if nondig_tid_counts:
                sc["non_digit_top1_token_id_counts"] = dict(sorted(nondig_tid_counts.items(), key=lambda kv: -kv[1])[:10])
            res_out[cn] = sc
            print(
                f"  {cn:30s} acc={sc['acc']:.5f} (wrong={sc['n_wrong']:3d}) | "
                f"c1={sc['wrong_counts']['c1_last_line_other_name']:3d} "
                f"c2={sc['wrong_counts']['c2_earlier_line_other_name']:3d} "
                f"c3={sc['wrong_counts']['c3_older_val_asked_name']:3d} "
                f"c4={sc['wrong_counts']['c4_prompt_digit_non_value']:3d} "
                f"c5={sc['wrong_counts']['c5_digit_not_in_prompt']:3d} "
                f"nonD={sc['wrong_counts']['c6_non_digit_token']:3d} | "
                f"dom={sc['dominant_wrong_class']} ({sc['dominant_wrong_frac']:.3f})",
                flush=True,
            )
        return res_out, cls_map

    print("[1/2] Untouched google/gemma-4-E2B-it (primary form):", flush=True)
    unt_names = list(cell_metas.keys())
    unt_cells, unt_cls = _eval_cells(unt_names)
    for k, exp in EXPECTED_ANCHORS_UNT.items():
        assert abs(unt_cells[k]["acc"] - exp) < 1e-6, f"Anchor mismatch {k}: {unt_cells[k]['acc']} vs {exp}"
    print("  [ALL 6 UNTOUCHED G1 ANCHORS EXACT MATCH!]", flush=True)

    print(f"[2/2] Chat + Q_only s101 (53050c00, sha={delta_q101_sha[:12]}, primary form):", flush=True)
    apply_info = gp_mod.apply_gemma_delta_file(lm, orig_w, delta_q101)
    inv_info = g2s1_mod.verify_untargeted_rows_exact(lm, orig_w, list(g1_mod.BASE_REPAIR_3))
    q101_names = ["s2a:python_assign_not_recent", "s3a:python_assign_not_recent"]
    q101_cells, q101_cls = _eval_cells(q101_names)
    for k, exp in EXPECTED_ANCHORS_Q101.items():
        assert abs(q101_cells[k]["acc"] - exp) < 1e-6, f"Q101 anchor mismatch {k}: {q101_cells[k]['acc']} vs {exp}"
    gp_mod.restore_target_weights(lm, orig_w)

    paired = {
        cn: paired_transition(unt_cls[cn], q101_cls[cn])
        for cn in q101_names
    }
    ref_checks = evaluate_referee_checks(unt_cells, q101_cells)

    report = {
        "status": "OK",
        "experiment": "GEMMA4_E2B_IT_G1H_WHAT_WRONG_ANSWER_IS",
        "authority_ref": "AUTHOR'S NOTE (2026-12-07 ~09:35 PT) (paper agent), Phase G1(h) (forward-only)",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "prompt_form": "primary (chat template with Answer stem prefilled, enable_thinking=False)",
        "primary_spec_sha256": spec_hashes["primary"],
        "cell_tokenized_sha256s": cell_hashes,
        "g1_full_primary_tokenized_sha256": g1_prompt_hashes["primary"],
        "delta_q_only_s101_source": "53050c00 (gemma4_e2b_guarded_mix/delta_Q_only_s101.pt)",
        "delta_q_only_s101_sha256": delta_q101_sha,
        "delta_q_only_s101_apply": apply_info,
        "delta_q_only_s101_invariance": inv_info,
        "startup_bf16_parity_max_abs_diff": round(bf16_par, 6),
        "anchors_verified_exact": True,
        "fp32_readout_note": g1_mod.FP32_NOTE,
        "open_book_disclaimer": g1_mod.OPEN_BOOK_NOTE,
        "referee_prediction": REFEREE_PRED,
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "untouched_chat_primary": unt_cells,
        "chat_plus_Q_only_s101_primary": q101_cells,
        "paired_unt_to_Q_only_s101": paired,
        "referee_prediction_checks": ref_checks,
        "elapsed_sec": round(time.time() - t_start, 2),
    }

    out_path = Path(args.out)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, out_path)
    print(f"[DONE] Saved {out_path} ({out_path.stat().st_size} B, SHA={sha256_file(out_path)}) in {report['elapsed_sec']:.1f}s", flush=True)


def parse_args() -> argparse.Namespace:
    home = Path.home()
    ap = argparse.ArgumentParser(description="Phase G1(h): What the wrong answer is (forward-only)")
    ap.add_argument("--mode", choices=("self-test", "run"), required=True)
    ap.add_argument(
        "--delta-q101",
        default=str(home / "systemone/saved_livesync_ckpts/gemma4_e2b_guarded_mix/delta_Q_only_s101.pt"),
    )
    ap.add_argument(
        "--out",
        default=str(
            SCRIPT_DIR.parent
            / "v4_reasoning_unlock"
            / "exploratory_gemma4_e2b_it_g1h_error_audit_report.json"
        ),
    )
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.mode == "self-test":
        mode_self_test()
    else:
        mode_run(args)
