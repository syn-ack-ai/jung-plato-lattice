#!/usr/bin/env python3
"""Phase G2 Step 0c — The Rewrite Without the Second User Turn (~10:55 PT Sec 3).

Forward-only, zero weight edits, exploratory (stays out of paper/).
Open-book scores only (never report as coding results).
ZERO raw prompt or reply text stored in JSON or stdout (counts & SHA-256 hashes only).

Forms tested on identical Stage 1 greedy rewrites (max_new=256, enable_thinking=False):
  - LOOP_1TURN : single user turn (Step 0b rewrite instruction + data lines); same assistant
                 turn appends rewrite.rstrip() + "\\n" + orig_question_line + "\\nAnswer: ".
                 NO second user turn.
  - CTRL_1TURN : exact same single-turn structure with rewrite replaced verbatim by
                 orig_question_line.
  - LOOP_QNEAR : exact Step 0b two-turn structure (user1=rewrite req, asst1=rewrite,
                 user2="Now answer: " + qln), assistant2 starts with qln + "\\nAnswer: ".
  - CTRL_QNEAR : exact same structure with rewrite replaced verbatim by orig_question_line.

Scored cells (11 x 160 = 1,760 items):
  - WEAK-6 (headline, incl. both kv_log cells)
  - s3a:python_assign_not_recent, c2:lookup_3assign:A3, c2:compute_inc:A
  - s3a:table_rows_not_recent, s3a:table_rows_recent (original E0, WEAK-8 companion only,
    excluded from BUILD_FAULT per ~10:25 PT Sec 3 & lock 2s).
Also loads stored Step 0b (00afc155) PRIMARY, Q_NEAR, CTRL_2TURN, LOOP_2TURN for the 10
shared cells and evaluates those 4 reference forms on c2:compute_inc:A directly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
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
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1h_error_audit_cuda as g1h_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step0_loop_cuda as s0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_step0b_and_m2b_qnear_cuda as s0b_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402
import run_exploratory_selective_repair_part1_cuda as sr1_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
PAD_ID = g1_mod.PAD_ID
BOS_ID = g1_mod.BOS_ID
MAX_NEW = s0b_mod.MAX_NEW_S0B  # 256

EXPECTED_S0B_REPORT_SHA = "c31121e643ffb59ecda7dd60a7ecf59f1f58ecac0ac06952b3f7f8dd6dbe51c9"
EXPECTED_S0B_REPLIES_SHA = "e01190f8e5c162663bcb1c23ec69dafc49aa8f23a6e73372b03c7c921cbb106f"

WEAK_6: tuple[str, ...] = s0b_mod.WEAK_6
WEAK_8: tuple[str, ...] = s0b_mod.WEAK_8
SHARED_10: tuple[str, ...] = s0b_mod.ALL_10
ALL_11: tuple[str, ...] = SHARED_10 + ("c2:compute_inc:A",)
BUILD_FAULT_CELLS_9: tuple[str, ...] = s0b_mod.BUILD_FAULT_CELLS + ("c2:compute_inc:A",)
BUILD_FAULT_CELLS_8: tuple[str, ...] = s0b_mod.BUILD_FAULT_CELLS
NEW_FORMS: tuple[str, ...] = ("loop_1turn", "ctrl_1turn", "loop_qnear", "ctrl_qnear")

SPECS: dict[str, Any] = {
    "stage1_prefix": s0b_mod.S0B_STAGE1_PREFIX,
    "stage1_max_new_tokens": MAX_NEW,
    "stage1_decoding": "greedy (do_sample=False, enable_thinking=False, no prefill)",
    "loop_1turn_rule": "single user turn (stage1_prefix + body); same assistant turn: rewrite.rstrip() + '\\n' + qln + '\\nAnswer: '",
    "ctrl_1turn_rule": "same as loop_1turn with rewrite replaced verbatim by qln",
    "loop_qnear_rule": "two-turn (user1=stage1_prefix+body, asst1=rewrite.rstrip(), user2='Now answer: '+qln, asst2=qln+'\\nAnswer: ')",
    "ctrl_qnear_rule": "same as loop_qnear with rewrite replaced verbatim by qln",
}


def default_s0b_report_path() -> Path:
    return (
        SCRIPT_DIR.parent
        / "v4_reasoning_unlock"
        / "exploratory_gemma4_e2b_it_step0b_and_m2b_qnear_report.json"
    )


def default_report_path() -> Path:
    return (
        SCRIPT_DIR.parent
        / "v4_reasoning_unlock"
        / "exploratory_gemma4_e2b_it_step0c_loop_forms_report.json"
    )


def encode_stage1_prompt(gtok: Any, body: str) -> list[int]:
    txt = str(
        gtok.apply_chat_template(
            [{"role": "user", "content": s0b_mod.S0B_STAGE1_PREFIX + body}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    )
    ids = [int(t) for t in gtok.encode(txt, add_special_tokens=False)]
    assert ids[0] == BOS_ID and ids[1] != BOS_ID
    return ids


def encode_loop_1turn(gtok: Any, body: str, asst_body: str, qln: str) -> list[int]:
    u_txt = str(
        gtok.apply_chat_template(
            [{"role": "user", "content": s0b_mod.S0B_STAGE1_PREFIX + body}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    )
    full = u_txt + asst_body.rstrip() + "\n" + qln + "\nAnswer: "
    ids = [int(t) for t in gtok.encode(full, add_special_tokens=False)]
    assert ids[0] == BOS_ID and ids[1] != BOS_ID
    return ids


def encode_loop_2turn_plain(gtok: Any, body: str, asst_body: str, qln: str) -> list[int]:
    msgs = [
        {"role": "user", "content": s0b_mod.S0B_STAGE1_PREFIX + body},
        {"role": "assistant", "content": asst_body.rstrip()},
        {"role": "user", "content": s0b_mod.S0B_STAGE2_USER_PREFIX + qln},
    ]
    u_txt = str(
        gtok.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    )
    full = u_txt + "Answer: "
    ids = [int(t) for t in gtok.encode(full, add_special_tokens=False)]
    assert ids[0] == BOS_ID and ids[1] != BOS_ID
    return ids


def encode_loop_qnear(gtok: Any, body: str, asst_body: str, qln: str) -> list[int]:
    msgs = [
        {"role": "user", "content": s0b_mod.S0B_STAGE1_PREFIX + body},
        {"role": "assistant", "content": asst_body.rstrip()},
        {"role": "user", "content": s0b_mod.S0B_STAGE2_USER_PREFIX + qln},
    ]
    u_txt = str(
        gtok.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    )
    full = u_txt + qln + "\nAnswer: "
    ids = [int(t) for t in gtok.encode(full, add_special_tokens=False)]
    assert ids[0] == BOS_ID and ids[1] != BOS_ID
    return ids


def decide_form_verdict(
    form_name: str,
    per_cell: dict[str, dict[str, Any]],
    q_near_acc_by_cell: dict[str, float],
    cut_rate_by_cell: dict[str, float],
    uses_rewrite: bool,
) -> dict[str, Any]:
    """Apply exact ~10:55 PT Sec 3 BUILD_FAULT + BEST_FORM / NOT_BEST reading per form."""
    bf_reasons_9: list[str] = []
    bf_reasons_8: list[str] = []
    for cn in BUILD_FAULT_CELLS_9:
        nd = float(per_cell[cn][form_name]["non_digit"])
        cr = float(cut_rate_by_cell[cn]) if uses_rewrite else 0.0
        if nd > 0.10 + 1e-12:
            msg = f"{cn}:non_digit={nd:.5f}>0.10"
            bf_reasons_9.append(msg)
            if cn in BUILD_FAULT_CELLS_8:
                bf_reasons_8.append(msg)
        if cr > 0.10 + 1e-12:
            msg = f"{cn}:cutoff={cr:.5f}>0.10"
            bf_reasons_9.append(msg)
            if cn in BUILD_FAULT_CELLS_8:
                bf_reasons_8.append(msg)

    w6_form = float(np.mean([float(per_cell[c][form_name]["acc"]) for c in WEAK_6]))
    w6_qn = float(np.mean([float(q_near_acc_by_cell[c]) for c in WEAK_6]))
    delta_w6 = w6_form - w6_qn
    cell_deltas = {c: round(float(per_cell[c][form_name]["acc"]) - float(q_near_acc_by_cell[c]), 6) for c in WEAK_6}
    min_cell = min(cell_deltas, key=lambda k: cell_deltas[k])
    min_cell_delta = float(cell_deltas[min_cell])

    ge_010_w6 = delta_w6 >= 0.10 - 1e-12
    no_cell_drop_gt_010 = min_cell_delta >= -0.10 - 1e-12

    if bf_reasons_9:
        label = "BUILD_FAULT"
    elif ge_010_w6 and no_cell_drop_gt_010:
        label = "BEST_FORM"
    else:
        label = "NOT_BEST"

    return {
        "form": form_name,
        "label": label,
        "build_fault_reasons_9cell": bf_reasons_9,
        "build_fault_reasons_8cell_s0b_exact": bf_reasons_8,
        "weak6_acc": round(w6_form, 6),
        "weak6_q_near_ref": round(w6_qn, 6),
        "delta_weak6_vs_q_near": round(delta_w6, 6),
        "weak6_ge_q_near_plus_010": ge_010_w6,
        "weak6_cell_deltas_vs_q_near": cell_deltas,
        "worst_weak6_cell_vs_q_near": min_cell,
        "worst_weak6_cell_delta": round(min_cell_delta, 6),
        "no_weak6_cell_lt_q_near_minus_010": no_cell_drop_gt_010,
    }


def select_part_c_teacher(v_1t: dict[str, Any], v_qn: dict[str, Any]) -> dict[str, Any]:
    """Select Step 2 Part C (LOOP_DISTILL) teacher strictly per ~10:55 PT Sec 3."""
    ok_1t = v_1t["label"] == "BEST_FORM"
    ok_qn = v_qn["label"] == "BEST_FORM"
    if ok_1t and ok_qn:
        pick = "loop_1turn" if float(v_1t["weak6_acc"]) >= float(v_qn["weak6_acc"]) else "loop_qnear"
        return {
            "selected_teacher_form": pick,
            "applies_to": "non_prose_lookup_and_scope_of_c67f00ed",
            "reason": f"both BEST_FORM; picked higher WEAK-6 ({v_1t['weak6_acc']:.5f} vs {v_qn['weak6_acc']:.5f})",
            "is_fallback": False,
        }
    if ok_1t:
        return {
            "selected_teacher_form": "loop_1turn",
            "applies_to": "non_prose_lookup_and_scope_of_c67f00ed",
            "reason": "only loop_1turn read BEST_FORM",
            "is_fallback": False,
        }
    if ok_qn:
        return {
            "selected_teacher_form": "loop_qnear",
            "applies_to": "non_prose_lookup_and_scope_of_c67f00ed",
            "reason": "only loop_qnear read BEST_FORM",
            "is_fallback": False,
        }
    return {
        "selected_teacher_form": "loop_2turn",
        "applies_to": "non_prose_scope_of_c67f00ed_only",
        "reason": "neither loop_1turn nor loop_qnear read BEST_FORM -> fallback LOOP_2TURN for scope only",
        "is_fallback": True,
    }


def build_eval_items_11(gtok: Any) -> dict[str, list[dict[str, Any]]]:
    """Build exact 11 x 160 = 1,760 items aligned with G1 / Step 0b + aligned G1(h) metas."""
    records, slice_indices, _, _ = g2s1_mod.build_g1_eval_records(gtok)
    raw_prompts = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in records]
    _, ev = sr1_mod.collect_all_eval_prompts()
    c2 = ev["c2"]
    s3_scr = gc_mod.pa_mod.generate_three_assign_dataset(seed=gc_mod.SEED_SCREEN_3A, n_per_cell=160)

    meta_src: dict[str, list[dict[str, Any]]] = {
        "s3a:kv_log_not_recent": [g1h_mod.parse_stmts_s2a_s3a(x) for x in s3_scr if x["layout"] == "kv_log" and not x["is_recent"]],
        "s3a:kv_log_recent": [g1h_mod.parse_stmts_s2a_s3a(x) for x in s3_scr if x["layout"] == "kv_log" and x["is_recent"]],
        "s3a:table_rows_not_recent": [g1h_mod.parse_stmts_s2a_s3a(x) for x in s3_scr if x["layout"] == "table_rows" and not x["is_recent"]],
        "s3a:table_rows_recent": [g1h_mod.parse_stmts_s2a_s3a(x) for x in s3_scr if x["layout"] == "table_rows" and x["is_recent"]],
        "s3a:python_assign_not_recent": [g1h_mod.parse_stmts_s2a_s3a(x) for x in s3_scr if x["layout"] == "python_assign" and not x["is_recent"]],
        "c2:lookup_3assign:A3": [g1h_mod.parse_stmts_c2_l3_a3(x) for x in c2["lookup_3assign"]["A"]],
    }

    by_cell: dict[str, list[dict[str, Any]]] = {}
    for cn in ALL_11:
        idxs = slice_indices[cn]
        assert len(idxs) == 160, (cn, len(idxs))
        metas = meta_src.get(cn)
        lst = []
        for j, idx in enumerate(idxs):
            rp = raw_prompts[idx]
            assert rp.endswith(" "), f"Expected trailing space on digit cell {cn}"
            body, qln = s0b_mod.split_data_and_question_line(rp)
            r = records[idx]
            assert r["is_digit"] is True, cn
            gm = metas[j] if metas is not None else None
            if gm is not None:
                assert str(gm["ans_str"]) == str(r["ans_str"]), (cn, j, gm["ans_str"], r["ans_str"])
            lst.append(
                {
                    "slice": cn,
                    "prompt": rp,
                    "body": body,
                    "qln": qln,
                    "ans_str": str(r["ans_str"]),
                    "comp_str": str(r["comp_str"]),
                    "ans_tid": int(r["ans_tid"]),
                    "comp_tid": int(r["comp_tid"]),
                    "g1h_meta": gm,
                }
            )
        by_cell[cn] = lst
    return by_cell


def score_cell_preds(
    sub_tids: np.ndarray,
    cell_items: list[dict[str, Any]],
    str_by_tid: dict[int, str],
) -> dict[str, Any]:
    ans_t = np.asarray([it["ans_tid"] for it in cell_items], dtype=np.int64)
    cmp_t = np.asarray([it["comp_tid"] for it in cell_items], dtype=np.int64)
    ok = sub_tids == ans_t
    out: dict[str, Any] = {
        "acc": round(float(ok.mean()), 5),
        "n_correct": int(ok.sum()),
        "said_comp": round(float((sub_tids == cmp_t).mean()), 5),
        "non_digit": round(float(np.mean([int(t) not in str_by_tid for t in sub_tids])), 5),
    }
    if cell_items[0]["g1h_meta"] is not None:
        preds = [str_by_tid.get(int(t), None) for t in sub_tids]
        sh = g1h_mod.summarize_cell(preds, [it["g1h_meta"] for it in cell_items])
        sh.pop("_per_item_cls", None)
        out["g1h_wrong_counts"] = sh["wrong_counts"]
    return out


def build_report_dict(
    per_cell: dict[str, dict[str, Any]],
    stage1_stats: dict[str, dict[str, Any]],
    s0b_ref_sha: str,
    s1_sha_shared10: str,
    s1_sha_cincA: str,
    startup_bf16_diff: float,
    elapsed_sec: float,
) -> dict[str, Any]:
    q_near_ref = {cn: float(per_cell[cn]["q_near_ref"]["acc"]) for cn in ALL_11}
    cut_rates = {cn: float(stage1_stats[cn]["frac_cutoff"]) for cn in ALL_11}

    verdicts = {
        "loop_1turn": decide_form_verdict("loop_1turn", per_cell, q_near_ref, cut_rates, True),
        "loop_qnear": decide_form_verdict("loop_qnear", per_cell, q_near_ref, cut_rates, True),
        "ctrl_1turn": decide_form_verdict("ctrl_1turn", per_cell, q_near_ref, cut_rates, False),
        "ctrl_qnear": decide_form_verdict("ctrl_qnear", per_cell, q_near_ref, cut_rates, False),
    }
    part_c = select_part_c_teacher(verdicts["loop_1turn"], verdicts["loop_qnear"])

    all_forms = (
        "primary_ref",
        "q_near_ref",
        "ctrl_2turn_ref",
        "loop_2turn_ref",
        "ctrl_1turn",
        "loop_1turn",
        "ctrl_qnear",
        "loop_qnear",
    )
    aggs: dict[str, dict[str, float]] = {}
    for gname, keys in (
        ("WEAK_6", WEAK_6),
        ("WEAK_8", WEAK_8),
        ("MOVED_4", s0b_mod.MOVED_4),
        ("STUCK_4", s0b_mod.STUCK_4),
    ):
        aggs[gname] = {
            fm: round(float(np.mean([float(per_cell[c][fm]["acc"]) for c in keys])), 5)
            for fm in all_forms
        }

    # Blind referee prediction check (~10:55 PT Sec 3)
    kv_nr_1t = float(per_cell["s3a:kv_log_not_recent"]["loop_1turn"]["acc"])
    kv_rc_1t = float(per_cell["s3a:kv_log_recent"]["loop_1turn"]["acc"])
    sv1_1t = float(per_cell["scope_V1:py_nocmt"]["loop_1turn"]["acc"])
    kv_nr_qn = float(per_cell["s3a:kv_log_not_recent"]["loop_qnear"]["acc"])
    kv_rc_qn = float(per_cell["s3a:kv_log_recent"]["loop_qnear"]["acc"])
    sv1_qn = float(per_cell["scope_V1:py_nocmt"]["loop_qnear"]["acc"])
    ref_pred = {
        "prediction_text": (
            "LOOP_1TURN reads BEST_FORM, with s3a:kv_log_not_recent >= 0.75, "
            "s3a:kv_log_recent >= 0.90, and scope_V1:py_nocmt >= 0.70. "
            "LOOP_QNEAR keeps scope but not all of key-value."
        ),
        "loop_1turn_is_BEST_FORM": verdicts["loop_1turn"]["label"] == "BEST_FORM",
        "loop_1turn_kv_nr_ge_075": {"acc": kv_nr_1t, "matched": kv_nr_1t >= 0.75 - 1e-12},
        "loop_1turn_kv_rc_ge_090": {"acc": kv_rc_1t, "matched": kv_rc_1t >= 0.90 - 1e-12},
        "loop_1turn_sv1_ge_070": {"acc": sv1_1t, "matched": sv1_1t >= 0.70 - 1e-12},
        "loop_qnear_snapshot": {
            "label": verdicts["loop_qnear"]["label"],
            "scope_V1_py_nocmt": sv1_qn,
            "kv_log_nr": kv_nr_qn,
            "kv_log_rc": kv_rc_qn,
        },
    }

    specs_sha = hashlib.sha256(json.dumps(SPECS, sort_keys=True).encode("utf-8")).hexdigest()
    return {
        "status": "OK",
        "experiment": "GEMMA4_E2B_IT_STEP0C_LOOP_FORMS",
        "authority_ref": "AUTHOR'S NOTE (2026-12-07 ~10:55 PT) Sec 3 (forward-only)",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "specs": SPECS,
        "specs_sha256": specs_sha,
        "step0b_ref_commit": "00afc155c3bbbb02806ad9221d3a8ccd7d3a88cf",
        "step0b_ref_report_sha256": s0b_ref_sha,
        "stage1_replies_shared10_sha256": s1_sha_shared10,
        "stage1_matches_step0b_exact": s1_sha_shared10 == EXPECTED_S0B_REPLIES_SHA,
        "stage1_replies_cincA_sha256": s1_sha_cincA,
        "startup_bf16_parity_max_abs_diff": round(startup_bf16_diff, 8),
        "total_items": 160 * len(ALL_11),
        "total_cutoffs_at_256": sum(int(stage1_stats[c]["n_cutoff_at_256"]) for c in ALL_11),
        "fp32_readout_note": "Single-token accuracy uses fp32 readout with final_logit_softcapping=30.0 (bs=32).",
        "table_lock_2s_note": "Original E0 tables excluded from BUILD_FAULT and WEAK-6 (not counted as model faults per lock 2s).",
        "open_book_disclaimer": (
            "OPEN-BOOK SCORES ONLY: exploratory Gemma-4-E2B-it run, stays out of paper/. "
            "Never report open-book look-up scores as coding results."
        ),
        "zero_text_stored": True,
        "script_sha256": old_s2.sha256_file(Path(__file__).resolve()),
        "verdicts": verdicts,
        "part_c_teacher_selection": part_c,
        "referee_prediction_checks": ref_pred,
        "aggregate_scores": aggs,
        "stage1_stats": stage1_stats,
        "per_cell": per_cell,
        "elapsed_sec": round(elapsed_sec, 2),
    }


def mode_self_test() -> None:
    from transformers import AutoTokenizer

    t0 = time.time()
    snap_it = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--google--gemma-4-E2B-it"
        / "snapshots"
        / REV_E2B_IT
    )
    assert snap_it.exists(), f"Missing snapshot: {snap_it}"
    s0b_p = default_s0b_report_path()
    assert old_s2.sha256_file(s0b_p) == EXPECTED_S0B_REPORT_SHA

    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    d10_tids = [int(gtok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)]
    str_by_tid = {tid: str(d) for d, tid in enumerate(d10_tids)}

    # 1. Verify all 11 x 160 = 1,760 splits & encoding boundaries (zero digit merges!)
    by_cell = build_eval_items_11(gtok)
    for cn in ALL_11:
        assert len(by_cell[cn]) == 160
        it0 = by_cell[cn][0]
        _ = encode_stage1_prompt(gtok, it0["body"])
        for fn in (encode_loop_1turn, encode_loop_qnear, encode_loop_2turn_plain):
            ids_base = fn(gtok, it0["body"], "Alpha is 1. Beta is 2.\n", it0["qln"])
            assert ids_base[0] == BOS_ID and ids_base[1] != BOS_ID
        # Boundary no-merge check against digits 0..9 on first item of every cell
        u1 = str(
            gtok.apply_chat_template(
                [{"role": "user", "content": s0b_mod.S0B_STAGE1_PREFIX + it0["body"]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
        f1 = u1 + "Line one." + "\n" + it0["qln"] + "\nAnswer: "
        b1 = gtok.encode(f1, add_special_tokens=False)
        for d, dt in enumerate(d10_tids):
            assert gtok.encode(f1 + str(d), add_special_tokens=False) == b1 + [dt], (cn, d)
        m2 = [
            {"role": "user", "content": s0b_mod.S0B_STAGE1_PREFIX + it0["body"]},
            {"role": "assistant", "content": "Line one."},
            {"role": "user", "content": s0b_mod.S0B_STAGE2_USER_PREFIX + it0["qln"]},
        ]
        u2 = str(gtok.apply_chat_template(m2, tokenize=False, add_generation_prompt=True, enable_thinking=False))
        f2 = u2 + it0["qln"] + "\nAnswer: "
        b2 = gtok.encode(f2, add_special_tokens=False)
        for d, dt in enumerate(d10_tids):
            assert gtok.encode(f2 + str(d), add_special_tokens=False) == b2 + [dt], (cn, d)

    # 2. Full-branch unit tests for decide_form_verdict & select_part_c_teacher
    qn_mock = {c: 0.70 for c in ALL_11}
    cut_zero = {c: 0.0 for c in ALL_11}
    pc_best = {c: {"f": {"acc": 0.85, "non_digit": 0.0}} for c in ALL_11}
    assert decide_form_verdict("f", pc_best, qn_mock, cut_zero, True)["label"] == "BEST_FORM"
    # Single WEAK-6 cell drops > 0.10 despite high mean -> NOT_BEST
    pc_drop = {c: {"f": {"acc": 0.95, "non_digit": 0.0}} for c in ALL_11}
    pc_drop["s3a:kv_log_not_recent"] = {"f": {"acc": 0.55, "non_digit": 0.0}}
    assert decide_form_verdict("f", pc_drop, qn_mock, cut_zero, True)["label"] == "NOT_BEST"
    # Mean gain < 0.10 -> NOT_BEST
    pc_low = {c: {"f": {"acc": 0.78, "non_digit": 0.0}} for c in ALL_11}
    assert decide_form_verdict("f", pc_low, qn_mock, cut_zero, True)["label"] == "NOT_BEST"
    # Cutoff > 0.10 on checked cell -> BUILD_FAULT (only when uses_rewrite=True)
    cut_bad = dict(cut_zero)
    cut_bad["c2:compute_inc:A"] = 0.15
    assert decide_form_verdict("f", pc_best, qn_mock, cut_bad, True)["label"] == "BUILD_FAULT"
    assert decide_form_verdict("f", pc_best, qn_mock, cut_bad, False)["label"] == "BEST_FORM"
    # Table E0 non-digit > 0.10 does NOT trigger BUILD_FAULT
    pc_tnd = {c: {"f": {"acc": 0.85, "non_digit": 0.0}} for c in ALL_11}
    pc_tnd["s3a:table_rows_not_recent"] = {"f": {"acc": 0.0, "non_digit": 0.99}}
    assert decide_form_verdict("f", pc_tnd, qn_mock, cut_zero, True)["label"] == "BEST_FORM"

    assert select_part_c_teacher({"label": "BEST_FORM", "weak6_acc": 0.90}, {"label": "BEST_FORM", "weak6_acc": 0.85})["selected_teacher_form"] == "loop_1turn"
    assert select_part_c_teacher({"label": "BEST_FORM", "weak6_acc": 0.82}, {"label": "BEST_FORM", "weak6_acc": 0.88})["selected_teacher_form"] == "loop_qnear"
    assert select_part_c_teacher({"label": "NOT_BEST", "weak6_acc": 0.70}, {"label": "BEST_FORM", "weak6_acc": 0.85})["selected_teacher_form"] == "loop_qnear"
    assert select_part_c_teacher({"label": "NOT_BEST", "weak6_acc": 0.70}, {"label": "BUILD_FAULT", "weak6_acc": 0.0})["selected_teacher_form"] == "loop_2turn"

    # 3. End-to-end mock build_report_dict + atomic_write_json round-trip test!
    mock_pc: dict[str, dict[str, Any]] = {}
    mock_st: dict[str, dict[str, Any]] = {}
    for cn in ALL_11:
        ans_arr = np.asarray([it["ans_tid"] for it in by_cell[cn]], dtype=np.int64)
        sc = score_cell_preds(ans_arr, by_cell[cn], str_by_tid)
        mock_pc[cn] = {
            "n": 160,
            "is_weak6": cn in WEAK_6,
            "is_weak8": cn in WEAK_8,
            "primary_ref": sc,
            "q_near_ref": sc,
            "ctrl_2turn_ref": sc,
            "loop_2turn_ref": sc,
            "ctrl_1turn": sc,
            "loop_1turn": sc,
            "ctrl_qnear": sc,
            "loop_qnear": sc,
        }
        mock_st[cn] = {"n": 160, "n_cutoff_at_256": 0, "frac_cutoff": 0.0, "mean_tok_len": 32.0, "max_tok_len": 48}
    mrep = build_report_dict(mock_pc, mock_st, EXPECTED_S0B_REPORT_SHA, "0" * 64, "1" * 64, 0.0, 1.0)
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "mock_s0c.json"
        old_s2.atomic_write_json(tp, mrep)
        reloaded = json.loads(tp.read_text(encoding="utf-8"))
        assert reloaded["status"] == "OK" and reloaded["total_items"] == 1760

    print(
        json.dumps(
            {
                "status": "SELF_TEST_PASS",
                "script_sha256": old_s2.sha256_file(Path(__file__).resolve()),
                "n_cells": len(ALL_11),
                "n_items": 160 * len(ALL_11),
                "step0b_ref_sha_verified": EXPECTED_S0B_REPORT_SHA,
                "elapsed_sec": round(time.time() - t0, 2),
            },
            indent=2,
        ),
        flush=True,
    )


def mode_run(args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available(), "CUDA required"

    s0b_p = default_s0b_report_path()
    s0b_sha = old_s2.sha256_file(s0b_p)
    assert s0b_sha == EXPECTED_S0B_REPORT_SHA, s0b_sha
    s0b_data = json.loads(s0b_p.read_text(encoding="utf-8"))["step0b_loop_rebuild"]["per_cell"]

    snap_it = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--google--gemma-4-E2B-it"
        / "snapshots"
        / REV_E2B_IT
    )
    assert snap_it.exists(), snap_it
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    d10_tids = [int(gtok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)]
    str_by_tid = {tid: str(d) for d, tid in enumerate(d10_tids)}

    by_cell = build_eval_items_11(gtok)
    flat_10 = [it for cn in SHARED_10 for it in by_cell[cn]]
    flat_cinc = list(by_cell["c2:compute_inc:A"])
    s1_ids_10 = [encode_stage1_prompt(gtok, it["body"]) for it in flat_10]
    s1_ids_cinc = [encode_stage1_prompt(gtok, it["body"]) for it in flat_cinc]

    print(f"[MODEL] Loading SINGLE GPU model google/gemma-4-E2B-it@{REV_E2B_IT[:12]}...", flush=True)
    model, lm, _layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    assert softcap is not None and abs(float(softcap) - 30.0) < 1e-6

    with torch.inference_mode():
        pi, pa = gp_mod.make_padded_batch(s1_ids_10[:4], PAD_ID, dev)
        rl = model(input_ids=pi, attention_mask=pa, logits_to_keep=1, use_cache=False).logits[:, -1, :]
        hl = lm(input_ids=pi, attention_mask=pa, use_cache=False).last_hidden_state[:, -1, :]
        bf16_diff = float((gp_mod.apply_softcap(F.linear(hl, W_lm), softcap).float() - rl.float()).abs().max().item())
        assert bf16_diff < 1e-3, bf16_diff
        del pi, pa, rl, hl

    print(f"[STEP 0c S1] Generating Stage 1 rewrites: 1,600 shared (Step 0b exact batch) + 160 compute_inc:A...", flush=True)
    ts1 = time.time()
    tks_10, txts_10, cuts_10 = s0_mod.batch_greedy_with_cutoff(model, gtok, s1_ids_10, MAX_NEW, 64, dev)
    tks_ci, txts_ci, cuts_ci = s0_mod.batch_greedy_with_cutoff(model, gtok, s1_ids_cinc, MAX_NEW, 64, dev)
    h10 = hashlib.sha256()
    for t in txts_10:
        h10.update(t.encode("utf-8", errors="replace") + b"\x00")
    sha_10 = h10.hexdigest()
    hci = hashlib.sha256()
    for t in txts_ci:
        hci.update(t.encode("utf-8", errors="replace") + b"\x00")
    sha_ci = hci.hexdigest()
    print(
        f"  [S1 OK] cutoffs={sum(cuts_10)+sum(cuts_ci)}/1760 "
        f"shared10_matches_s0b={sha_10 == EXPECTED_S0B_REPLIES_SHA} ({time.time()-ts1:.1f}s)",
        flush=True,
    )

    flat_all = flat_10 + flat_cinc
    all_tks = tks_10 + tks_ci
    all_txts = txts_10 + txts_ci
    all_cuts = cuts_10 + cuts_ci

    l1_ids = [encode_loop_1turn(gtok, it["body"], rt, it["qln"]) for it, rt in zip(flat_all, all_txts)]
    c1_ids = [encode_loop_1turn(gtok, it["body"], it["qln"], it["qln"]) for it in flat_all]
    lq_ids = [encode_loop_qnear(gtok, it["body"], rt, it["qln"]) for it, rt in zip(flat_all, all_txts)]
    cq_ids = [encode_loop_qnear(gtok, it["body"], it["qln"], it["qln"]) for it in flat_all]

    print("[STEP 0c S2] Scoring LOOP_1TURN, CTRL_1TURN, LOOP_QNEAR, CTRL_QNEAR (fp32 readout, bs=32)...", flush=True)
    p_l1, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, l1_ids, PAD_ID, d10_tids, batch_size=32)
    p_c1, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, c1_ids, PAD_ID, d10_tids, batch_size=32)
    p_lq, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, lq_ids, PAD_ID, d10_tids, batch_size=32)
    p_cq, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, cq_ids, PAD_ID, d10_tids, batch_size=32)

    # Also score reference 4 forms on c2:compute_inc:A (not in Step 0b report)
    ci_pri, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, [g1_mod.encode_primary(gtok, it["prompt"]) for it in flat_cinc], PAD_ID, d10_tids, batch_size=32)
    ci_qn, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, [s0b_mod.encode_q_near(gtok, it["prompt"]) for it in flat_cinc], PAD_ID, d10_tids, batch_size=32)
    ci_c2, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, [encode_loop_2turn_plain(gtok, it["body"], it["qln"], it["qln"]) for it in flat_cinc], PAD_ID, d10_tids, batch_size=32)
    ci_l2, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, [encode_loop_2turn_plain(gtok, it["body"], rt, it["qln"]) for it, rt in zip(flat_cinc, txts_ci)], PAD_ID, d10_tids, batch_size=32)

    per_cell: dict[str, dict[str, Any]] = {}
    stage1_stats: dict[str, dict[str, Any]] = {}
    off = 0
    for cn in ALL_11:
        items = by_cell[cn]
        n = len(items)
        sl = slice(off, off + n)
        off += n
        lens = [len(x) for x in all_tks[sl]]
        nc = int(sum(all_cuts[sl]))
        stage1_stats[cn] = {
            "n": n,
            "n_cutoff_at_256": nc,
            "frac_cutoff": round(nc / n, 5),
            "mean_tok_len": round(float(np.mean(lens)), 2),
            "max_tok_len": int(max(lens)),
        }
        if cn in s0b_data:
            ref_p = s0b_data[cn]["primary"]
            ref_q = s0b_data[cn]["q_near"]
            ref_c2 = s0b_data[cn]["ctrl_2turn"]
            ref_l2 = s0b_data[cn]["loop"]
        else:
            ref_p = score_cell_preds(ci_pri, items, str_by_tid)
            ref_q = score_cell_preds(ci_qn, items, str_by_tid)
            ref_c2 = score_cell_preds(ci_c2, items, str_by_tid)
            ref_l2 = score_cell_preds(ci_l2, items, str_by_tid)

        sc_c1 = score_cell_preds(p_c1[sl], items, str_by_tid)
        sc_l1 = score_cell_preds(p_l1[sl], items, str_by_tid)
        sc_cq = score_cell_preds(p_cq[sl], items, str_by_tid)
        sc_lq = score_cell_preds(p_lq[sl], items, str_by_tid)
        per_cell[cn] = {
            "n": n,
            "is_weak6": cn in WEAK_6,
            "is_weak8": cn in WEAK_8,
            "counts_for_build_fault": cn in BUILD_FAULT_CELLS_9,
            "ref_source": "step0b_00afc155_stored" if cn in s0b_data else "evaluated_live",
            "primary_ref": ref_p,
            "q_near_ref": ref_q,
            "ctrl_2turn_ref": ref_c2,
            "loop_2turn_ref": ref_l2,
            "ctrl_1turn": sc_c1,
            "loop_1turn": sc_l1,
            "ctrl_qnear": sc_cq,
            "loop_qnear": sc_lq,
        }
        print(
            f"  {cn:28s} pri={ref_p['acc']:.4f} qn={ref_q['acc']:.4f} l2t={ref_l2['acc']:.4f} | "
            f"c1t={sc_c1['acc']:.4f} L1T={sc_l1['acc']:.4f}(nd={sc_l1['non_digit']:.3f}) | "
            f"cqn={sc_cq['acc']:.4f} LQN={sc_lq['acc']:.4f}(nd={sc_lq['non_digit']:.3f}) | cut={nc}",
            flush=True,
        )

    rep = build_report_dict(per_cell, stage1_stats, s0b_sha, sha_10, sha_ci, bf16_diff, time.time() - t0)
    rp = Path(args.report_path)
    old_s2.atomic_write_json(rp, rep)
    rsha = old_s2.sha256_file(rp)
    print(f"\n[VERDICT loop_1turn] {rep['verdicts']['loop_1turn']['label']} W6={rep['verdicts']['loop_1turn']['weak6_acc']:.5f} (d_qn={rep['verdicts']['loop_1turn']['delta_weak6_vs_q_near']:+.5f}, worst_cell={rep['verdicts']['loop_1turn']['worst_weak6_cell_vs_q_near']} {rep['verdicts']['loop_1turn']['worst_weak6_cell_delta']:+.5f})", flush=True)
    print(f"[VERDICT loop_qnear] {rep['verdicts']['loop_qnear']['label']} W6={rep['verdicts']['loop_qnear']['weak6_acc']:.5f} (d_qn={rep['verdicts']['loop_qnear']['delta_weak6_vs_q_near']:+.5f}, worst_cell={rep['verdicts']['loop_qnear']['worst_weak6_cell_vs_q_near']} {rep['verdicts']['loop_qnear']['worst_weak6_cell_delta']:+.5f})", flush=True)
    print(f"[PART C TEACHER] {rep['part_c_teacher_selection']}", flush=True)
    print(f"[DONE] Saved {rp} ({rp.stat().st_size} B, SHA={rsha}) in {rep['elapsed_sec']:.1f}s", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self_test", "run"), default="self_test")
    ap.add_argument("--report-path", default=str(default_report_path()))
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
