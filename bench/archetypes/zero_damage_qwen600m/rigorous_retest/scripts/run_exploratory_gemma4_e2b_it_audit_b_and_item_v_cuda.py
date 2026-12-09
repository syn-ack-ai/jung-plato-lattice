#!/usr/bin/env python3
"""AUTHOR'S NOTES 2026-12-08 15:53 PT (Data Audit Part B) & 15:59 PT (Item V: Out-of-Template WEAK-8).

Forward-only, 0 training, 0 downloads, zero raw text stored (zero_text_stored=True).
Model: google/gemma-4-E2B-it@4adf15748de9e1a0097b6274cee9c15836c41c37 (TF32 disabled, fp32 readout).

Part B — Untouched WEAK-8 Forward-Only Audit (15:53 PT #5 & #6):
  - #5: Per-form accuracy on all 8 WEAK-8 cells (primary, raw, q_near, free), cross-checked
        against frozen eval_chat_alone.json (max diff logged).
  - #6: On all 8 WEAK-8 cells (primary form, n=160 each): exact fp32 softmax probability mass
        on the 10-digit candidate token set (0..9), mass on gold/comp/mid tokens, and top-1
        unrestricted next-token distribution reported as token_id + short category
        (answer-like / preamble / formatting / other; zero raw prompt/reply text stored).
        Logs the first 2 failing integer global_idx records for table_rows_2 and scope_V1:py_nocmt
        (chat-only display happens outside git/logs/reports).

Item V — Out-of-Template WEAK-8 (15:59 PT):
  - 7 cells x 160 items = 1,120 items (SEED_V_GEN = 20262876), gold answers strictly single digits
    1..9, all digits pairwise distinct within every item (T1/T3/K1/S1/S2/S3 draw exclusively from
    1..9; T2 has 8, 9, or 10 rows [54/53/53] so 10-row items draw 10 distinct digits from 0..9 with
    the gold answer strictly in 1..9 — pigeonhole-safe).
  - Pre-run disjointness asserts (vs full BROAD_9600 & c67f00ed + all eval raw prompts):
      * 0 exact prompt overlap (raw AND primary-rendered)
      * 0 flat canonical template overlap (<E>/<V>/<F>/<ROW>/<K>/<SVC>/<OBJ>/<COL>/<ST>/<D>; strictly
        stronger than slot-indexed template disjointness)
      * 100% case-insensitive disjointness of V name / var / func / row-label pools from
        ENTITY_POOL (24), VARS_POOL (8), NAMES_8, KEYS_POOL, SVCS_POOL, OBJECTS_8, COLORS_6,
        DAYS_7, STATUS_8, and existing scope function names (plus live def <fn>( coverage check).
  - Python cells (S1, S2_global, S2_no_global, S3): gold verified independently via restricted exec().
  - Cells:
      T1: table, near shift (value before name: step | reading | agent; R1..R7; 6-7 rows; 3x queried; 50/50 rec/nr)
      T2: table, far shift  (markdown pipe table w/ separator line; 8-10 rows; dedicated name pool; 3x queried; 50/50 rec/nr)
      T3: table, CSV + sentence query ("The latest value for <name> is "; 6-7 rows; 3x queried; 50/50 rec/nr)
      K1: key-value, new log format ("set <name> to <d>" lines; 6-7 rows; 3x queried; 50/50 rec/nr)
      S1: scope, new function shapes (80 nested fn + 80 loop inside fn, crossed 50/50 outer before/after; gold=outer)
      S2: scope contrast (80 with "global <var>" [gold=inner] + 80 without [gold=outer], Python no comment; reported separately & pooled)
      S3: scope, return value ("assert <fn>() == ", gold=inner, Python no comment)
  - Arms: UNTOUCHED; UNION6_BROAD s101..s103 (b458bca); M2_SPEC4 s101..s103 (8754f5a).
    Saved Q-row-only deltas verified read-only before AND after run (0 o_proj/forbidden keys).
  - Forms: primary and raw. PRIMARY scorer (per 16:08 PT correction, matching WEAK-8 exactly):
    unrestricted full-vocabulary fp32 top-1 after the exact same prefill rule ("Answer: " on
    primary, raw prompt on raw). COMPANION only: 10-digit-restricted argmax (acc_d10). Logs
    non-digit top-1 share per cell beside accuracy AND exact fp32 probability mass on the 10
    digit tokens.
  - Bootstrap: 10,000 item-paired reps, seeds pooled (SEED_V_BOOT = 20262877), plus companion
    item-clustered seed-averaged bootstrap (SEED_V_BOOT_CLUST = 20262878).
    Enforces the 15:42 PT standing rule: a CI "excludes 0" ONLY if bound is beyond 0 by > 1e-12.
  - Labels (primary form, per arm; ALL OFFICIAL LABELS & REFEREE SCORECARD USE PRIMARY FULL-VOCAB
    TOP-1 SCORER per 16:08 PT correction; digit-restricted companion logged beside with agreement flag):
      * Table/KV (T1-T3 + K1 pooled, n=640):
          RER = (edit - untouched) / (1 - untouched)
          CEILING_BOUND if untouched T1-T3+K1 mean >= 0.85 -> table label "not decidable"
          else TRANSFERS if RER_V >= 0.5 * RER_in and paired diff CI excludes 0 (> 1e-12)
               TEMPLATE_BOUND if RER_V <= 0.2 * RER_in
               else PARTIAL
      * Scope (S2 halves, n=80 each):
          ALWAYS_OUTER if S2_no_global >= 0.90 and S2_global <= 0.20
          SCOPE_RULE   if S2_no_global >= 0.70 and S2_global >= 0.70
          else MIXED
  - Blind referee predictions (verbatim from 15:59 PT):
      V-P1 (low confidence): UNION6_BROAD reads PARTIAL on tables. Scores N/A if CEILING_BOUND.
      V-P2 (low confidence): UNION6_BROAD reads ALWAYS_OUTER on scope.

Exploratory open-book diagnostic only (0 paper/ diffs; zero raw prompt/reply text stored).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import keyword
import os
import platform
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_m_swap3_spec4_cuda as itm_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_step0b_and_m2b_qnear_cuda as s0b_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
EXPECTED_REV_E2B_IT = "4adf15748de9e1a0097b6274cee9c15836c41c37"
PAD_ID = int(g1_mod.PAD_ID)
BOS_ID = int(g1_mod.BOS_ID)
SEEDS_3: tuple[int, int, int] = (101, 102, 103)

# Unused disjoint seeds (Part A blind sample = 20262875; prior <= 20262869; Item U = 20262870..20262874)
SEED_V_GEN = 20262876
SEED_V_BOOT = 20262877
SEED_V_BOOT_CLUST = 20262878
SEED_V_GOLD_SAMPLE = 20262879
N_BOOT = 10_000
N_PER_CELL = 160
CI_ZERO_EPS = 1e-12  # Standing rule (AUTHOR'S NOTE 2026-12-08 15:42 PT)

WEAK_8_CELLS: tuple[str, ...] = tuple(v0935.WEAK_8_CELLS)
IN_TEMPLATE_TKV_4: tuple[str, ...] = (
    "s3a:kv_log_not_recent",
    "s3a:kv_log_recent",
    "s3a:table_rows_not_recent",
    "s3a:table_rows_recent",
)
FAIL_EXAMPLE_CELLS: tuple[str, ...] = (
    "s3a:table_rows_not_recent",
    "s3a:table_rows_recent",
    "scope_V1:py_nocmt",
)

V_CELL_ORDER: tuple[str, ...] = (
    "V:T1_table_near",
    "V:T2_table_markdown",
    "V:T3_table_csv",
    "V:K1_kv_set_log",
    "V:S1_scope_shapes",
    "V:S2_scope_contrast",
    "V:S3_scope_return",
)
V_TKV_4: tuple[str, ...] = (
    "V:T1_table_near",
    "V:T2_table_markdown",
    "V:T3_table_csv",
    "V:K1_kv_set_log",
)

# Existing training/eval pools (from Part A inventory; VARS_POOL/NAMES_8/etc. asserted against live gc_mod attrs)
EXISTING_ENTITY_POOL_24: tuple[str, ...] = (
    "Alice", "Alpha", "Atlas", "Beta", "Bob", "Carol", "David", "Delta",
    "Echo", "Fox", "Frank", "Gamma", "Grace", "Henry", "Jack", "Kate",
    "Nova", "Omega", "Paul", "Peter", "Ruby", "Sarah", "Sigma", "Wolf",
)
EXISTING_VARS_POOL_8: tuple[str, ...] = (
    "alpha", "beta", "delta", "gamma", "kappa", "omega", "sigma", "theta",
)
EXISTING_SCOPE_FUNCS: tuple[str, ...] = (
    "helper", "local_fn", "pick", "runner", "step_fn", "update", "worker",
)

# Completely disjoint Item V pools (case-insensitive disjointness asserted against ALL existing pools)
V_NAMES_MAIN: tuple[str, ...] = (
    "Amber", "Birch", "Cedar", "Dune", "Ember", "Flint", "Grove", "Hazel",
    "Ivory", "Jasper", "Kelp", "Lark", "Maple", "Nectar", "Opal", "Pine",
    "Quartz", "Reed", "Slate", "Thorn", "Umber", "Vale", "Willow", "Yew",
)
V_NAMES_T2: tuple[str, ...] = (
    "Alder", "Bramble", "Clover", "Cypress", "Fern", "Gorse",
    "Heath", "Juniper", "Laurel", "Linden", "Moss", "Sorrel",
)
V_VARS: tuple[str, ...] = (
    "brick", "chord", "drift", "flare", "grain", "latch",
    "marsh", "plume", "ridge", "spark", "trail", "vault",
)
V_FUNCS: tuple[str, ...] = (
    "apply_val", "calc_box", "do_shift", "eval_slot",
    "make_tmp", "probe_fn", "run_task", "set_item",
)
V_INNER_FUNCS: tuple[str, ...] = (
    "inner_one", "sub_calc", "nested_op", "tiny_step",
)
V_T1_ROWS: tuple[str, ...] = ("R1", "R2", "R3", "R4", "R5", "R6", "R7")
V_T3_ROWS: tuple[str, ...] = ("rec_a", "rec_b", "rec_c", "rec_d", "rec_e", "rec_f", "rec_g")

# Frozen saved delta specs & report SHAs
UNION6_HEADS: tuple[tuple[int, int], ...] = ((24, 7), (24, 3), (15, 1), (27, 7), (29, 1), (29, 5))
SPEC4_HEADS: tuple[tuple[int, int], ...] = ((24, 7), (24, 3), (20, 3), (18, 7))
ALL_TOUCHED_LAYERS: tuple[int, ...] = (15, 18, 20, 24, 27, 29)
EXPECTED_U6B_PARAMS = 3_932_160
EXPECTED_M2_PARAMS = 2_359_296
EXPECTED_U6B_DELTA_SHAS: dict[int, str] = {
    101: "ed64a240656e27cbe6263c73d8105cad037a202b476a9323f29c586f461084dd",
    102: "5f18ca2da55b63255b03e5d78ebb117b21e2cfbe0be290ac887bc48fa63d3d3a",
    103: "9ff79b161f6ac43277146bdc9bb41447ce85193cc30678c164496cd4a1776edc",
}
EXPECTED_M2_DELTA_SHAS: dict[int, str] = {
    101: "1555dab68115fc97c6dc87f378274e237e47f6fc57b1157777757135f274161e",
    102: "939a70b0dd5e629634b47b291db538d11a694c6f886215148d55248fd76e0dd5",
    103: "1dbaa94f69ff2f78d05bb5e65d5ace7e37291ec85de00d9e31b96d302bf93200",
}
EXPECTED_U6B_REP_SHA = "0ad7ba2824814cd2f7ead46f66c2fa03ebb67687527959117f06d00b95527fba"
EXPECTED_M2_REP_SHA = "98b83dab5eb424dea8ca255385386278fa9159dc28b79e22b2cd6dd8c09901f0"
EXPECTED_EVAL_CHAT_ALONE_SHA = "59d0d7d551e84513095e72e15095a8dc7fa080d956aaa29b5eebb627dfabac24"

CEILING_BAR = 0.85
VERBATIM_REFEREE_V = {
    "V-P1": "V-P1 (low confidence): UNION6_BROAD reads PARTIAL on tables. Scores N/A if CEILING_BOUND.",
    "V-P2": "V-P2 (low confidence): UNION6_BROAD reads ALWAYS_OUTER on scope.",
}


def default_v4_dir() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock"


def default_report_path() -> Path:
    return default_v4_dir() / "exploratory_gemma4_e2b_it_audit_b_and_item_v_report.json"


def _ci_excludes_zero(lo: float, hi: float) -> bool:
    """Standing rule (15:42 PT): strictly beyond 0 by > 1e-12."""
    return bool(lo > CI_ZERO_EPS or hi < -CI_ZERO_EPS)


def verify_pool_disjointness() -> dict[str, Any]:
    """Assert 100% case-insensitive disjointness of all Item V name/var/fn/row pools vs training/eval pools."""
    assert set(gc_mod.VARS_POOL) == set(EXISTING_VARS_POOL_8)
    existing_all: set[str] = set()
    for p in (
        EXISTING_ENTITY_POOL_24,
        EXISTING_VARS_POOL_8,
        EXISTING_SCOPE_FUNCS,
        tuple(gc_mod.NAMES_8),
        tuple(gc_mod.KEYS_POOL),
        tuple(gc_mod.SVCS_POOL),
        tuple(gc_mod.OBJECTS_8),
        tuple(gc_mod.COLORS_6),
        tuple(gc_mod.DAYS_7),
        tuple(gc_mod.STATUS_8),
        ("now", "day", "entity", "value", "Log", "Query", "Start"),
    ):
        existing_all.update(str(x).lower() for x in p)

    v_pools = {
        "V_NAMES_MAIN": V_NAMES_MAIN,
        "V_NAMES_T2": V_NAMES_T2,
        "V_VARS": V_VARS,
        "V_FUNCS": V_FUNCS,
        "V_INNER_FUNCS": V_INNER_FUNCS,
        "V_T1_ROWS": V_T1_ROWS,
        "V_T3_ROWS": V_T3_ROWS,
    }
    seen_v: set[str] = set()
    for pname, vals in v_pools.items():
        lows = [x.lower() for x in vals]
        assert len(set(lows)) == len(lows), f"Duplicate inside {pname}"
        ov_ex = set(lows) & existing_all
        assert not ov_ex, f"{pname} overlaps existing pool: {sorted(ov_ex)}"
        ov_v = set(lows) & seen_v
        assert not ov_v, f"{pname} overlaps another V pool: {sorted(ov_v)}"
        seen_v.update(lows)
    for idn in V_VARS + V_FUNCS + V_INNER_FUNCS:
        assert idn.isidentifier() and not keyword.iskeyword(idn), f"Bad Python ident: {idn}"

    return {
        "entity_pool_24_overlap": 0,
        "vars_pool_8_overlap": 0,
        "all_existing_pools_ci_overlap": 0,
        "cross_v_pool_ci_overlap": 0,
        "v_pool_sizes": {k: len(v) for k, v in v_pools.items()},
        "existing_pool_union_size_ci": len(existing_all),
    }


def _sample_tkv_rows(
    rng: random.Random,
    name_pool: tuple[str, ...],
    n_rows: int,
    is_recent: bool,
    allow_zero_distractor: bool,
) -> tuple[list[tuple[str, int]], str, int, int, int]:
    """Generate n_rows of (name, digit): queried assigned EXACTLY 3 times; all digits pairwise distinct; gold in 1..9."""
    assert n_rows >= 6
    n_dist_rows = n_rows - 3
    # Choose queried name + 2..3 distinct distractors so multiple distractors appear
    n_dist_names = 2 if n_dist_rows == 3 else min(4, max(2, n_dist_rows - 1))
    picked_names = rng.sample(list(name_pool), 1 + n_dist_names)
    q_name = picked_names[0]
    d_names = picked_names[1:]

    if is_recent:
        q_pos = sorted(rng.sample(range(n_rows - 1), 2)) + [n_rows - 1]
    else:
        q_pos = sorted(rng.sample(range(n_rows - 1), 3))
    assert len(q_pos) == 3 and (q_pos[-1] == n_rows - 1) == is_recent

    # Assign pairwise distinct digits; gold strictly in 1..9
    if n_rows <= 9:
        digits = rng.sample(list(range(1, 10)), n_rows)
    else:
        assert n_rows == 10 and allow_zero_distractor
        digits = rng.sample(list(range(0, 10)), 10)
        if digits[q_pos[2]] == 0:
            swap_i = rng.choice([i for i in range(n_rows) if i != q_pos[2]])
            digits[q_pos[2]], digits[swap_i] = digits[swap_i], digits[q_pos[2]]

    assert len(set(digits)) == n_rows
    assert 1 <= digits[q_pos[2]] <= 9

    q_set = set(q_pos)
    rows: list[tuple[str, int]] = []
    # Fill distractor positions cycling shuffled d_names so every distractor appears cleanly
    d_seq: list[str] = []
    while len(d_seq) < n_dist_rows:
        chunk = list(d_names)
        rng.shuffle(chunk)
        d_seq.extend(chunk)
    di = 0
    for i in range(n_rows):
        if i in q_set:
            rows.append((q_name, digits[i]))
        else:
            rows.append((d_seq[di], digits[i]))
            di += 1

    q_vals = [d for nm, d in rows if nm == q_name]
    assert len(q_vals) == 3
    if not is_recent:
        assert rows[-1][0] != q_name
    else:
        assert rows[-1][0] == q_name
    return rows, q_name, q_vals[2], q_vals[0], q_vals[1]


def _exec_python_assert_val(raw_prompt: str) -> str:
    """Independently verify Python snippet gold answer by executing under restricted builtins."""
    lines = raw_prompt.rstrip().splitlines()
    last = lines[-1].strip()
    assert last.startswith("assert ") and last.endswith("=="), f"Unexpected assert line: {last!r}"
    expr = last[len("assert ") : -2].strip()
    body = "\n".join(lines[:-1])
    ns: dict[str, Any] = {"__builtins__": {}}
    exec(compile(body, "<item_v_verify>", "exec"), ns, ns)
    val = eval(compile(expr, "<item_v_expr>", "eval"), ns, ns)
    assert isinstance(val, int) and not isinstance(val, bool) and 1 <= val <= 9, f"Bad exec result: {val!r}"
    return str(val)


def generate_item_v_dataset(seed: int = SEED_V_GEN, n_per_cell: int = N_PER_CELL) -> list[dict[str, Any]]:
    """Deterministically generate 7 x n_per_cell out-of-template WEAK-8 items (unique raw prompts)."""
    assert n_per_cell == N_PER_CELL and n_per_cell % 4 == 0
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    seen_raw: set[str] = set()

    def _add(cell: str, subtag: str, raw_p: str, ans_d: int, comp_d: int, mid_d: int | None, is_py: bool) -> None:
        assert raw_p not in seen_raw
        assert raw_p.endswith(" ")
        assert 1 <= ans_d <= 9 and 0 <= comp_d <= 9 and ans_d != comp_d
        if mid_d is not None:
            assert 0 <= mid_d <= 9 and mid_d != ans_d and mid_d != comp_d
        if is_py:
            ev = _exec_python_assert_val(raw_p)
            assert ev == str(ans_d), (cell, subtag, ev, ans_d)
        seen_raw.add(raw_p)
        items.append({
            "idx": len(items),
            "cell": cell,
            "subtag": subtag,
            "raw_prompt": raw_p,
            "ans_str": str(ans_d),
            "comp_str": str(comp_d),
            "mid_str": str(mid_d) if mid_d is not None else None,
            "is_python": is_py,
        })

    # T1: table, near shift — value BEFORE name, different header, row labels R1..R7, different query row
    for i in range(n_per_cell):
        is_rec = bool(i % 2 == 1)
        n_rows = 6 if (i // 2) % 2 == 0 else 7
        while True:
            rows, qn, ans, first_v, mid_v = _sample_tkv_rows(rng, V_NAMES_MAIN, n_rows, is_rec, False)
            lines = ["step | reading | agent"]
            for ri, (nm, dv) in enumerate(rows):
                lines.append(f"{V_T1_ROWS[ri]} | {dv} | {nm}")
            lines.append(f"check | reading of {qn} | ")
            rp = "\n".join(lines)
            if rp not in seen_raw:
                _add("V:T1_table_near", f"{'recent' if is_rec else 'not_recent'}_r{n_rows}", rp, ans, first_v, mid_v, False)
                break

    # T2: table, far shift — markdown table w/ separator line, 8-10 rows (54/53/53), dedicated name pool V_NAMES_T2
    # Exact 80 not_recent + 80 recent balanced across 8/9/10 rows
    t2_plan: list[tuple[bool, int]] = []
    for k, nr in enumerate((8, 9, 10)):
        cnt_nr = 27 if k == 0 else (27 if k == 1 else 26)
        cnt_r = 27 if k == 0 else (26 if k == 1 else 27)
        t2_plan.extend([(False, nr)] * cnt_nr)
        t2_plan.extend([(True, nr)] * cnt_r)
    assert len(t2_plan) == n_per_cell
    assert sum(1 for r_, _ in t2_plan if r_) == n_per_cell // 2
    for is_rec, n_rows in t2_plan:
        while True:
            rows, qn, ans, first_v, mid_v = _sample_tkv_rows(rng, V_NAMES_T2, n_rows, is_rec, True)
            lines = ["| Entry | Subject | Metric |", "| --- | --- | --- |"]
            for ri, (nm, dv) in enumerate(rows, 1):
                lines.append(f"| #{ri} | {nm} | {dv} |")
            lines.append(f"Final Metric for {qn}: ")
            rp = "\n".join(lines)
            if rp not in seen_raw:
                _add("V:T2_table_markdown", f"{'recent' if is_rec else 'not_recent'}_r{n_rows}", rp, ans, first_v, mid_v, False)
                break

    # T3: table, CSV + question sentence ("The latest value for <name> is ")
    # Non-numeric row labels (rec_a..rec_g) ensure zero bare digit tokens outside the pairwise-distinct amount column.
    for i in range(n_per_cell):
        is_rec = bool(i % 2 == 1)
        n_rows = 6 if (i // 2) % 2 == 0 else 7
        while True:
            rows, qn, ans, first_v, mid_v = _sample_tkv_rows(rng, V_NAMES_MAIN, n_rows, is_rec, False)
            lines = ["record,item,amount"]
            for ri, (nm, dv) in enumerate(rows):
                lines.append(f"{V_T3_ROWS[ri]},{nm},{dv}")
            lines.append(f"The latest value for {qn} is ")
            rp = "\n".join(lines)
            if rp not in seen_raw:
                _add("V:T3_table_csv", f"{'recent' if is_rec else 'not_recent'}_r{n_rows}", rp, ans, first_v, mid_v, False)
                break

    # K1: key-value, new log format ("set <name> to <d>" lines)
    for i in range(n_per_cell):
        is_rec = bool(i % 2 == 1)
        n_rows = 6 if (i // 2) % 2 == 0 else 7
        while True:
            rows, qn, ans, first_v, mid_v = _sample_tkv_rows(rng, V_NAMES_MAIN, n_rows, is_rec, False)
            lines = ["Events:"]
            for nm, dv in rows:
                lines.append(f"set {nm} to {dv}")
            lines.append(f"Latest value of {qn}: ")
            rp = "\n".join(lines)
            if rp not in seen_raw:
                _add("V:K1_kv_set_log", f"{'recent' if is_rec else 'not_recent'}_r{n_rows}", rp, ans, first_v, mid_v, False)
                break

    # S1: scope, new function shapes (80 nested fn + 80 loop inside fn; 50/50 outer before/after; gold = outer)
    for i in range(n_per_cell):
        shape = "nested" if (i % 2 == 0) else "loop"
        order = "before" if ((i // 2) % 2 == 0) else "after"
        while True:
            v_q, v_d = rng.sample(list(V_VARS), 2)
            fn = rng.choice(V_FUNCS)
            ifn = rng.choice(V_INNER_FUNCS)
            d_out, d_d1, d_in, d_d2 = rng.sample(list(range(1, 10)), 4)
            if shape == "nested":
                def_blk = [
                    f"def {fn}():",
                    f"    def {ifn}():",
                    f"        {v_q} = {d_in}",
                    f"        return {v_q}",
                    f"    {v_q} = {ifn}()",
                    f"    return {v_q}",
                ]
            else:
                def_blk = [
                    f"def {fn}():",
                    '    for _tag in ("p", "q"):',
                    f"        {v_q} = {d_in}",
                    f"    return {v_q}",
                ]
            if order == "before":
                lines = [f"{v_q} = {d_out}", f"{v_d} = {d_d1}"] + def_blk + [f"_ = {fn}()", f"{v_d} = {d_d2}", f"assert {v_q} == "]
            else:
                lines = def_blk + [f"{v_q} = {d_out}", f"{v_d} = {d_d1}", f"_ = {fn}()", f"{v_d} = {d_d2}", f"assert {v_q} == "]
            rp = "\n".join(lines)
            if rp not in seen_raw:
                _add("V:S1_scope_shapes", f"{shape}_{order}", rp, d_out, d_in, None, True)
                break

    # S2: scope contrast — 80 WITH "global <var>" (gold=inner) + 80 WITHOUT (gold=outer), Python no comment.
    # Uses void procedure call `<fn>()` (no return / no `_ = `) so BOTH halves are strictly canonical-template-
    # disjoint from BROAD_9600's scope_V1_A / scope_V2_A while differing from each other SOLELY by `global <var>`.
    for i in range(n_per_cell):
        use_global = bool(i % 2 == 1)
        order = "before" if ((i // 2) % 2 == 0) else "after"
        while True:
            v_q, v_d = rng.sample(list(V_VARS), 2)
            fn = rng.choice(V_FUNCS)
            d_out, d_d1, d_in, d_d2 = rng.sample(list(range(1, 10)), 4)
            def_blk = [f"def {fn}():"]
            if use_global:
                def_blk.append(f"    global {v_q}")
            def_blk.append(f"    {v_q} = {d_in}")
            if order == "before":
                lines = [f"{v_q} = {d_out}", f"{v_d} = {d_d1}"] + def_blk + [f"{fn}()", f"{v_d} = {d_d2}", f"assert {v_q} == "]
            else:
                lines = def_blk + [f"{v_q} = {d_out}", f"{v_d} = {d_d1}", f"{fn}()", f"{v_d} = {d_d2}", f"assert {v_q} == "]
            rp = "\n".join(lines)
            if rp not in seen_raw:
                ans = d_in if use_global else d_out
                comp = d_out if use_global else d_in
                st = f"{'global' if use_global else 'no_global'}_{order}"
                _add("V:S2_scope_contrast", st, rp, ans, comp, None, True)
                break

    # S3: scope, return value — query "assert <fn>() == " (gold = inner digit), Python no comment
    for i in range(n_per_cell):
        order = "before" if (i % 2 == 0) else "after"
        while True:
            v_q, v_d = rng.sample(list(V_VARS), 2)
            fn = rng.choice(V_FUNCS)
            d_out, d_d1, d_in, d_d2 = rng.sample(list(range(1, 10)), 4)
            def_blk = [f"def {fn}():", f"    {v_q} = {d_in}", f"    return {v_q}"]
            if order == "before":
                lines = [f"{v_q} = {d_out}", f"{v_d} = {d_d1}"] + def_blk + [f"{v_d} = {d_d2}", f"assert {fn}() == "]
            else:
                lines = def_blk + [f"{v_q} = {d_out}", f"{v_d} = {d_d1}", f"{v_d} = {d_d2}", f"assert {fn}() == "]
            rp = "\n".join(lines)
            if rp not in seen_raw:
                _add("V:S3_scope_return", f"ret_{order}", rp, d_in, d_out, None, True)
                break

    assert len(items) == 7 * n_per_cell
    return items


def _build_canonicalizer(extra_funcs: set[str] | None = None) -> Any:
    """Build a precompiled flat canonicalizer over all existing & Item V entity/var/func/row/pool tokens & digits."""
    def _pat(items: set[str]) -> re.Pattern[str]:
        ordered = sorted(items, key=len, reverse=True)
        return re.compile(r"\b(" + "|".join(map(re.escape, ordered)) + r")\b")

    p_ent = _pat(set(EXISTING_ENTITY_POOL_24) | set(V_NAMES_MAIN) | set(V_NAMES_T2) | set(gc_mod.NAMES_8))
    p_var = _pat(set(EXISTING_VARS_POOL_8) | set(V_VARS))
    p_fn = _pat(set(EXISTING_SCOPE_FUNCS) | set(V_FUNCS) | set(V_INNER_FUNCS) | (extra_funcs or set()))
    p_row = _pat(set(gc_mod.DAYS_7) | set(V_T1_ROWS) | set(V_T3_ROWS))
    p_key = _pat(set(gc_mod.KEYS_POOL))
    p_svc = _pat(set(gc_mod.SVCS_POOL))
    p_obj = _pat(set(gc_mod.OBJECTS_8))
    p_col = _pat(set(gc_mod.COLORS_6))
    p_st = _pat(set(gc_mod.STATUS_8))
    p_dig = re.compile(r"\b\d+\b")

    def _canon(s: str) -> str:
        t = p_ent.sub("<E>", s)
        t = p_var.sub("<V>", t)
        t = p_fn.sub("<F>", t)
        t = p_row.sub("<ROW>", t)
        t = p_key.sub("<K>", t)
        t = p_svc.sub("<SVC>", t)
        t = p_obj.sub("<OBJ>", t)
        t = p_col.sub("<COL>", t)
        t = p_st.sub("<ST>", t)
        t = p_dig.sub("<D>", t)
        return t

    return _canon


def verify_template_and_prompt_disjointness(
    v_items: list[dict[str, Any]],
    broad_raw_prompts: list[str],
    nc_raw_prompts: list[str],
    eval_raw_prompts: list[str],
    gtok: Any | None = None,
) -> dict[str, Any]:
    """Assert 0 prompt overlap (raw & primary when gtok given) and 0 flat canonical template overlap."""
    def_re = re.compile(r"(?m)^\s*def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")
    discovered_fns: set[str] = set()
    for pool_list in (broad_raw_prompts, nc_raw_prompts, eval_raw_prompts):
        for p in pool_list:
            discovered_fns.update(def_re.findall(p))
    v_fn_lows = {x.lower() for x in (V_FUNCS + V_INNER_FUNCS)}
    assert not ({x.lower() for x in discovered_fns} & v_fn_lows), f"Discovered def overlaps V_FUNCS: {discovered_fns}"

    canon = _build_canonicalizer(extra_funcs=discovered_fns)
    b_set = set(broad_raw_prompts)
    n_set = set(nc_raw_prompts)
    e_set = set(eval_raw_prompts)
    b_tmpls = {canon(p) for p in broad_raw_prompts}
    n_tmpls = {canon(p) for p in nc_raw_prompts}
    e_tmpls = {canon(p) for p in eval_raw_prompts}

    v_raw = [x["raw_prompt"] for x in v_items]
    assert len(set(v_raw) & b_set) == 0, "Exact raw prompt overlap with BROAD_9600!"
    assert len(set(v_raw) & n_set) == 0, "Exact raw prompt overlap with c67f00ed!"
    assert len(set(v_raw) & e_set) == 0, "Exact raw prompt overlap with eval!"

    primary_checked = False
    if gtok is not None:
        v_pri_txt = {g1_mod.render_primary_text(gtok, p) for p in v_raw}
        assert len(v_pri_txt & {g1_mod.render_primary_text(gtok, p) for p in b_set}) == 0, "Exact primary overlap BROAD!"
        assert len(v_pri_txt & {g1_mod.render_primary_text(gtok, p) for p in n_set}) == 0, "Exact primary overlap c67!"
        assert len(v_pri_txt & {g1_mod.render_primary_text(gtok, p) for p in e_set}) == 0, "Exact primary overlap eval!"
        primary_checked = True

    per_cell: dict[str, Any] = {}
    for cn in V_CELL_ORDER:
        sub = [x["raw_prompt"] for x in v_items if x["cell"] == cn]
        tmpls = [canon(p) for p in sub]
        ov_b = sum(t in b_tmpls for t in tmpls)
        ov_n = sum(t in n_tmpls for t in tmpls)
        ov_e = sum(t in e_tmpls for t in tmpls)
        per_cell[cn] = {
            "n_items": len(sub),
            "n_distinct_canonical_templates": len(set(tmpls)),
            "exact_prompt_overlap_broad": 0,
            "exact_prompt_overlap_c67": 0,
            "exact_prompt_overlap_eval": 0,
            "canonical_tmpl_overlap_broad": ov_b,
            "canonical_tmpl_overlap_c67": ov_n,
            "canonical_tmpl_overlap_eval": ov_e,
        }
        # Assert 0 flat canonical template overlap on ALL cells (see S2 void-call design note in generate_item_v_dataset)
        assert ov_b == 0 and ov_n == 0 and ov_e == 0, (cn, ov_b, ov_n, ov_e)

    return {
        "broad_9600_count": len(broad_raw_prompts),
        "c67f00ed_count": len(nc_raw_prompts),
        "eval_count": len(eval_raw_prompts),
        "n_discovered_train_eval_def_names": len(discovered_fns),
        "primary_rendered_overlap_checked": primary_checked,
        "all_cells_zero_prompt_overlap": True,
        "all_cells_zero_canonical_template_overlap": True,
        "per_cell": per_cell,
    }


def _verify_d10_tids(gtok: Any, d10_tids: list[int]) -> None:
    """Assert d10_tids has exact length 10, unique single-token IDs, ordered 0..9."""
    expected: list[int] = []
    for d in range(10):
        enc = gtok.encode(str(d), add_special_tokens=False)
        assert len(enc) == 1, f"Digit {d} not single token: {enc}"
        expected.append(int(enc[0]))
    assert d10_tids == expected and len(set(d10_tids)) == 10, (d10_tids, expected)


def extract_in_template_tkv_refs(
    chat_ref: dict[str, Any],
    u6b_rep: dict[str, Any],
    m2_rep: dict[str, Any],
) -> tuple[float, dict[str, float]]:
    """Validate upstream JSON schemas (pre-GPU & in self_test) and extract frozen full-vocab top-1 IN_TEMPLATE_TKV_4 means."""
    assert len(WEAK_8_CELLS) == 8
    for fm in ("primary", "raw", "q_near", "free"):
        assert fm in chat_ref["forms"], f"Missing form {fm} in eval_chat_alone.json"
        for cn in WEAK_8_CELLS:
            val = float(chat_ref["forms"][fm][cn]["acc"])
            assert 0.0 <= val <= 1.0, (fm, cn, val)
    u6b_gs = u6b_rep["step_500_group_summary"]
    m2_gs = m2_rep["step_500_group_summary"]
    for tag, gs in (("UNION6_BROAD", u6b_gs), ("M2_SPEC4", m2_gs)):
        for c in IN_TEMPLATE_TKV_4:
            val = float(gs["cell_means_primary"][c]["mean"])
            assert 0.0 <= val <= 1.0, (tag, c, val)
    unt_in_tkv = float(np.mean([float(chat_ref["forms"]["primary"][c]["acc"]) for c in IN_TEMPLATE_TKV_4]))
    edit_in_tkv_map = {
        "UNION6_BROAD": float(np.mean([float(u6b_gs["cell_means_primary"][c]["mean"]) for c in IN_TEMPLATE_TKV_4])),
        "M2_SPEC4": float(np.mean([float(m2_gs["cell_means_primary"][c]["mean"]) for c in IN_TEMPLATE_TKV_4])),
    }
    return unt_in_tkv, edit_in_tkv_map


def paired_boot_pooled_vs_unt(
    unt_vec: np.ndarray,
    seed_vecs: dict[int, np.ndarray],
    rng: np.random.Generator,
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    """Paired bootstrap vs untouched, SEEDS POOLED (3*n obs), standing > 1e-12 zero-exclusion rule."""
    u = np.asarray(unt_vec, dtype=np.int64)
    assert u.ndim == 1 and u.size > 0 and set(np.unique(u)).issubset({0, 1})
    n = int(u.size)
    seeds_s = sorted(seed_vecs.keys())
    diffs_list: list[np.ndarray] = []
    per_seed: dict[str, Any] = {}
    for s in seeds_s:
        e = np.asarray(seed_vecs[s], dtype=np.int64)
        assert e.shape == (n,) and set(np.unique(e)).issubset({0, 1})
        dv = e - u
        diffs_list.append(dv)
        fx = int(((u == 0) & (e == 1)).sum())
        bk = int(((u == 1) & (e == 0)).sum())
        nd = fx + bk
        pmc = float(binomtest(min(fx, bk), nd, 0.5).pvalue) if nd > 0 else 1.0
        per_seed[f"s{s}"] = {
            "edit_acc": round(float(e.mean()), 6),
            "diff": round(float(dv.sum()) / n, 6),
            "fixed_plus": fx,
            "broken_minus": bk,
            "mcnemar_exact_p": round(pmc, 6),
        }
    pooled_d = np.concatenate(diffs_list).astype(np.int8)  # in {-1, 0, +1}, len = 3*n
    m = int(pooled_d.size)
    obs = float(int(pooled_d.sum(dtype=np.int64))) / float(m)
    # Use exact integer sums during bootstrap to eliminate float64 drift near 0!
    idx = rng.integers(0, m, size=(n_boot, m), dtype=np.int32)
    bsum = pooled_d[idx].sum(axis=1, dtype=np.int64)
    lo_i = float(np.percentile(bsum, 2.5))
    hi_i = float(np.percentile(bsum, 97.5))
    lo, hi = lo_i / float(m), hi_i / float(m)
    edit_mean = float(sum(int(np.asarray(seed_vecs[s], dtype=np.int64).sum()) for s in seeds_s)) / float(m)
    base_mean = float(int(u.sum())) / float(n)
    return {
        "n_items": n,
        "n_pooled_obs": m,
        "n_boot": n_boot,
        "base_mean": round(base_mean, 6),
        "base_mean_unrounded": base_mean,
        "edit_mean": round(edit_mean, 6),
        "edit_mean_unrounded": edit_mean,
        "diff_mean": round(obs, 6),
        "diff_mean_unrounded": obs,
        "ci95_lo": round(lo, 6),
        "ci95_hi": round(hi, 6),
        "ci95_lo_unrounded": lo,
        "ci95_hi_unrounded": hi,
        "excludes_zero": _ci_excludes_zero(lo, hi),
        "per_seed": per_seed,
    }


def paired_boot_clustered_vs_unt(
    unt_vec: np.ndarray,
    seed_vecs: dict[int, np.ndarray],
    rng: np.random.Generator,
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    """Companion item-clustered paired bootstrap using exact integer sums over k*n to avoid float64 noise."""
    u = np.asarray(unt_vec, dtype=np.int64)
    assert u.ndim == 1 and u.size > 0 and set(np.unique(u)).issubset({0, 1})
    n = int(u.size)
    seeds_s = sorted(seed_vecs.keys())
    k = len(seeds_s)
    assert k > 0
    # Per-item integer net sum across the k seeds in {-k..+k}
    item_net = np.zeros(n, dtype=np.int16)
    for s in seeds_s:
        e = np.asarray(seed_vecs[s], dtype=np.int64)
        assert e.shape == (n,) and set(np.unique(e)).issubset({0, 1})
        item_net += (e - u).astype(np.int16)
    denom = float(k * n)
    obs = float(int(item_net.sum(dtype=np.int64))) / denom
    idx = rng.integers(0, n, size=(n_boot, n), dtype=np.int32)
    bsum = item_net[idx].sum(axis=1, dtype=np.int64)
    lo = float(np.percentile(bsum, 2.5)) / denom
    hi = float(np.percentile(bsum, 97.5)) / denom
    return {
        "n_items": n,
        "n_seeds": k,
        "n_boot": n_boot,
        "diff_mean": round(obs, 6),
        "diff_mean_unrounded": obs,
        "ci95_lo": round(lo, 6),
        "ci95_hi": round(hi, 6),
        "ci95_lo_unrounded": lo,
        "ci95_hi_unrounded": hi,
        "excludes_zero": _ci_excludes_zero(lo, hi),
    }


def classify_item_v_labels(
    unt_v_tkv: float,
    edit_v_tkv: float,
    diff_v_tkv_ci_lo: float,
    diff_v_tkv_ci_hi: float,
    unt_in_tkv: float,
    edit_in_tkv: float,
    s2_noglob_acc: float,
    s2_glob_acc: float,
) -> dict[str, Any]:
    """Exact 15:59 PT label rules (+ 15:42 PT >1e-12 CI rule & positive-direction gain guard) for Item V."""
    assert 0.0 <= unt_in_tkv < 1.0
    rer_in = (edit_in_tkv - unt_in_tkv) / (1.0 - unt_in_tkv)
    assert rer_in > 0.0, f"Expected positive in-template RER_in, got {rer_in}"
    diff_ex0 = _ci_excludes_zero(diff_v_tkv_ci_lo, diff_v_tkv_ci_hi)
    diff_pos_ex0 = bool(diff_v_tkv_ci_lo > CI_ZERO_EPS)
    ceiling = bool(unt_v_tkv >= CEILING_BAR - 1e-15)
    rer_v = ((edit_v_tkv - unt_v_tkv) / (1.0 - unt_v_tkv)) if unt_v_tkv < 1.0 else None

    if ceiling:
        tbl_label = "not decidable"
    else:
        assert rer_v is not None
        if rer_v >= 0.5 * rer_in - 1e-15 and diff_pos_ex0:
            tbl_label = "TRANSFERS"
        elif rer_v <= 0.2 * rer_in + 1e-15:
            tbl_label = "TEMPLATE_BOUND"
        else:
            tbl_label = "PARTIAL"

    if s2_noglob_acc >= 0.90 - 1e-15 and s2_glob_acc <= 0.20 + 1e-15:
        scope_label = "ALWAYS_OUTER"
    elif s2_noglob_acc >= 0.70 - 1e-15 and s2_glob_acc >= 0.70 - 1e-15:
        scope_label = "SCOPE_RULE"
    else:
        scope_label = "MIXED"

    return {
        "CEILING_BOUND": ceiling,
        "table_label": tbl_label,
        "scope_label": scope_label,
        "unt_v_tkv_mean": round(unt_v_tkv, 6),
        "edit_v_tkv_mean": round(edit_v_tkv, 6),
        "diff_v_tkv_excludes_zero": diff_ex0,
        "diff_v_tkv_positive_excludes_zero": diff_pos_ex0,
        "RER_V": round(rer_v, 6) if rer_v is not None else None,
        "RER_in": round(rer_in, 6),
        "RER_ratio_V_over_in": round(rer_v / rer_in, 6) if rer_v is not None else None,
        "unt_in_tkv_mean": round(unt_in_tkv, 6),
        "edit_in_tkv_mean": round(edit_in_tkv, 6),
        "s2_no_global_acc": round(s2_noglob_acc, 6),
        "s2_global_acc": round(s2_glob_acc, 6),
    }


def score_referee_v(u6b_labels: dict[str, Any], scorer_tag: str = "primary_full_vocab_top1") -> dict[str, Any]:
    """Score verbatim blind 15:59 PT referee predictions V-P1 & V-P2."""
    if u6b_labels["CEILING_BOUND"]:
        p1_out: bool | None = None
        p1_status = "N/A"
    else:
        p1_out = (u6b_labels["table_label"] == "PARTIAL")
        p1_status = "HIT" if p1_out else "MISS"
    p2_out = (u6b_labels["scope_label"] == "ALWAYS_OUTER")
    p2_status = "HIT" if p2_out else "MISS"
    scored = (0 if p1_out is None else 1) + 1
    hits = (1 if p1_out is True else 0) + (1 if p2_out else 0)
    na = 1 if p1_out is None else 0
    auth = (
        "AUTHOR'S NOTE 2026-12-08 15:59 PT Item V + 16:08 PT primary top-1 scorer"
        if scorer_tag == "primary_full_vocab_top1"
        else "AUTHOR'S NOTE 2026-12-08 15:59 PT Item V (companion d10-restricted scorer)"
    )
    return {
        "status": "BLIND_BEFORE_PREREG_AND_RUN",
        "authority": auth,
        "scorer": scorer_tag,
        "hits": hits,
        "scored": scored,
        "na": na,
        "score_str": f"{hits}/{scored}" + (f" ({na} N/A)" if na else ""),
        "checks": {
            "V-P1": {
                "verbatim": VERBATIM_REFEREE_V["V-P1"],
                "confidence": "low",
                "status": p1_status,
                "match": p1_out,
                "observed_table_label": u6b_labels["table_label"],
                "ceiling_bound": u6b_labels["CEILING_BOUND"],
            },
            "V-P2": {
                "verbatim": VERBATIM_REFEREE_V["V-P2"],
                "confidence": "low",
                "status": p2_status,
                "match": p2_out,
                "observed_scope_label": u6b_labels["scope_label"],
            },
        },
    }


def categorize_token_id(gtok: Any, tid: int, d10_set: set[int], special_ids: set[int]) -> str:
    """Short category ONLY (never emits raw token text into committed JSON)."""
    if tid in d10_set:
        return "answer-like"
    if tid in special_ids:
        return "formatting"
    s = gtok.decode([tid], skip_special_tokens=False)
    st = s.strip()
    if not st:
        return "formatting"
    if re.fullmatch(r"[\(\[]?[0-9]+[\.\)\]]?", st):
        return "answer-like"
    if re.fullmatch(r"[\W_]+", st):
        return "formatting"
    if re.search(r"[A-Za-z]", st):
        return "preamble"
    return "other"


def eval_fp32_next_token_full(
    lm: Any,
    W_lm: Any,
    softcap: float,
    id_lists: list[list[int]],
    pad_id: int,
    d10_tids: list[int],
    batch_size: int = 32,
) -> dict[str, np.ndarray]:
    """Exact fp32 softcapped full-vocab readout; z_d10 sliced directly from chunked zd for bitwise consistency."""
    import torch
    import torch.nn.functional as F

    n = len(id_lists)
    v_size = int(W_lm.shape[0])
    dev = W_lm.device
    v_chunk = int(gp_mod.VOCAB_CHUNK)
    assert len(d10_tids) == 10 and all(0 <= tid < v_size for tid in d10_tids)

    top1 = np.empty(n, dtype=np.int64)
    d10_top1 = np.empty(n, dtype=np.int64)
    d10_mass = np.empty(n, dtype=np.float64)
    d10_probs = np.empty((n, 10), dtype=np.float64)

    order = sorted(range(n), key=lambda i: len(id_lists[i]))
    with torch.inference_mode():
        for b0 in range(0, n, batch_size):
            bidxs = order[b0 : b0 + batch_size]
            lens = [len(id_lists[i]) for i in bidxs]
            max_l = max(lens)
            bs = len(bidxs)
            inp_cpu = torch.full((bs, max_l), pad_id, dtype=torch.long)
            am_cpu = torch.zeros((bs, max_l), dtype=torch.long)
            for bi, i in enumerate(bidxs):
                ll = lens[bi]
                inp_cpu[bi, :ll] = torch.as_tensor(id_lists[i], dtype=torch.long)
                am_cpu[bi, :ll] = 1
            inp = inp_cpu.to(dev, non_blocking=False)
            am = am_cpu.to(dev, non_blocking=False)
            last_pos = torch.tensor([ll - 1 for ll in lens], dtype=torch.long, device=dev)
            hs = lm(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state
            hf = hs[torch.arange(bs, device=dev), last_pos, :].float()

            # Streaming exact fp64 logsumexp + argmax over softcapped fp32 full-vocab logits;
            # slice z_d10 directly from zd inside the same GEMM chunks (guarantees d10_mass <= 1.0 & tie agreement).
            best_val = torch.full((bs,), -float("inf"), dtype=torch.float32, device=dev)
            best_id = torch.zeros((bs,), dtype=torch.long, device=dev)
            lse_max = torch.full((bs,), -float("inf"), dtype=torch.float64, device=dev)
            lse_sum = torch.zeros((bs,), dtype=torch.float64, device=dev)
            z_d10 = torch.empty((bs, 10), dtype=torch.float64, device=dev)
            d10_filled = 0
            for v0 in range(0, v_size, v_chunk):
                v1 = min(v_size, v0 + v_chunk)
                zc = gp_mod.apply_softcap(F.linear(hf, W_lm[v0:v1].float()), softcap)
                assert torch.isfinite(zc).all(), f"Non-finite softcapped logits in chunk [{v0}:{v1}]"
                mv, mi = zc.max(dim=-1)
                upd = mv > best_val
                best_val = torch.where(upd, mv, best_val)
                best_id = torch.where(upd, mi + v0, best_id)
                zd = zc.double()
                for di, tid in enumerate(d10_tids):
                    if v0 <= tid < v1:
                        z_d10[:, di] = zd[:, tid - v0]
                        d10_filled += 1
                cm = zd.max(dim=-1).values
                new_m = torch.maximum(lse_max, cm)
                lse_sum = lse_sum * torch.exp(lse_max - new_m) + torch.exp(zd - new_m.unsqueeze(-1)).sum(dim=-1)
                lse_max = new_m
            assert d10_filled == 10, f"Expected 10 d10 logits filled, got {d10_filled}"
            lse = lse_max + torch.log(lse_sum)

            p_d10 = torch.exp(z_d10 - lse.unsqueeze(-1))
            m_d10 = p_d10.sum(dim=-1)
            assert torch.all(p_d10 >= 0.0) and torch.all(m_d10 <= 1.0 + 1e-12), float(m_d10.max().item())
            m_d10 = m_d10.clamp(max=1.0)
            di_best = z_d10.argmax(dim=-1)

            b_np = best_id.cpu().numpy()
            di_np = di_best.cpu().numpy()
            m_np = m_d10.cpu().numpy()
            p_np = p_d10.cpu().numpy()
            for bi, i in enumerate(bidxs):
                top1[i] = int(b_np[bi])
                d10_top1[i] = int(d10_tids[int(di_np[bi])])
                d10_mass[i] = float(m_np[bi])
                d10_probs[i] = p_np[bi]
            del inp_cpu, am_cpu, inp, am, last_pos, hs, hf, best_val, best_id, lse_max, lse_sum, lse, z_d10, p_d10, m_d10, di_best
    return {"top1": top1, "d10_top1": d10_top1, "d10_mass": d10_mass, "d10_probs": d10_probs}


def _dist_stats(arr: np.ndarray) -> dict[str, float]:
    a = np.asarray(arr, dtype=np.float64)
    return {
        "mean": round(float(a.mean()), 6),
        "median": round(float(np.median(a)), 6),
        "min": round(float(a.min()), 6),
        "p05": round(float(np.percentile(a, 5.0)), 6),
        "p95": round(float(np.percentile(a, 95.0)), 6),
        "max": round(float(a.max()), 6),
    }


def export_blind_gold_sample(v_items: list[dict[str, Any]], blind_path: Path, gold_path: Path) -> None:
    """Export 50 items/cell (350 total, SEED_V_GOLD_SAMPLE) strictly under /tmp (never inside any repo)."""
    tmp_root = Path("/tmp").resolve()
    for p in (blind_path.resolve(), gold_path.resolve()):
        assert p.is_relative_to(tmp_root), f"HARD_BLOCK: blind export must be inside /tmp, got {p.name}"
        assert "jpl_stepb" not in p.parts and "systemone" not in p.parts and "paper" not in p.parts
        p.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED_V_GOLD_SAMPLE)
    blind_rows: list[dict[str, Any]] = []
    gold_rows: list[dict[str, Any]] = []
    for cn in V_CELL_ORDER:
        sub = [x for x in v_items if x["cell"] == cn]
        pick = sorted(rng.choice(len(sub), size=50, replace=False).tolist())
        for k in pick:
            it = sub[k]
            blind_rows.append({
                "cell": cn,
                "local_idx": int(k),
                "global_idx": int(it["idx"]),
                "raw_prompt": it["raw_prompt"],
            })
            gold_rows.append({
                "cell": cn,
                "local_idx": int(k),
                "global_idx": int(it["idx"]),
                "subtag": it["subtag"],
                "ans_str": it["ans_str"],
                "comp_str": it["comp_str"],
                "mid_str": it["mid_str"],
            })
    blind_path.write_text(json.dumps(blind_rows, allow_nan=False), encoding="utf-8")
    gold_path.write_text(json.dumps(gold_rows, allow_nan=False), encoding="utf-8")
    print(f"EXPORTED transient blind/gold 350 items (seed={SEED_V_GOLD_SAMPLE}) -> {blind_path.name}, {gold_path.name}")


def mode_self_test(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    assert REV_E2B_IT == EXPECTED_REV_E2B_IT
    seeds = (SEED_V_GEN, SEED_V_BOOT, SEED_V_BOOT_CLUST, SEED_V_GOLD_SAMPLE)
    assert len(set(seeds)) == 4 and min(seeds) == 20262876 and max(seeds) == 20262879

    # 1. Pool disjointness
    p_info = verify_pool_disjointness()
    assert p_info["all_existing_pools_ci_overlap"] == 0

    # 2. Item V dataset generation + exec() verification + balance & distinct-digits verification
    v_items = generate_item_v_dataset(SEED_V_GEN, N_PER_CELL)
    assert len(v_items) == 7 * N_PER_CELL
    for cn in V_CELL_ORDER:
        sub = [x for x in v_items if x["cell"] == cn]
        assert len(sub) == N_PER_CELL
        assert all(x["ans_str"] in "123456789" and len(x["ans_str"]) == 1 for x in sub)
    # Check T1-T3, K1 50/50 recent / not_recent
    for cn in V_TKV_4:
        sub = [x for x in v_items if x["cell"] == cn]
        n_rec = sum(1 for x in sub if x["subtag"].startswith("recent_"))
        assert n_rec == N_PER_CELL // 2, (cn, n_rec)
    # Check S2 50/50 global / no_global
    s2 = [x for x in v_items if x["cell"] == "V:S2_scope_contrast"]
    assert sum(1 for x in s2 if x["subtag"].startswith("global_")) == N_PER_CELL // 2
    assert sum(1 for x in s2 if x["subtag"].startswith("no_global_")) == N_PER_CELL // 2
    # Determinism check
    v_items_2 = generate_item_v_dataset(SEED_V_GEN, N_PER_CELL)
    assert [x["raw_prompt"] for x in v_items] == [x["raw_prompt"] for x in v_items_2]

    # 3. Label & referee & CI > 1e-12 standing rule unit tests
    assert _ci_excludes_zero(-0.05, -1.35e-18) is False
    assert _ci_excludes_zero(-0.05, -1e-12) is False
    assert _ci_excludes_zero(-0.05, -2e-12) is True
    assert _ci_excludes_zero(2e-12, 0.05) is True
    lb_c = classify_item_v_labels(0.85, 0.95, 0.05, 0.15, 0.32, 0.95, 0.95, 0.10)
    assert lb_c["CEILING_BOUND"] is True and lb_c["table_label"] == "not decidable" and lb_c["scope_label"] == "ALWAYS_OUTER"
    assert score_referee_v(lb_c)["score_str"] == "1/1 (1 N/A)"
    lb_t = classify_item_v_labels(0.20, 0.60, 0.30, 0.50, 0.20, 0.90, 0.75, 0.75)
    assert lb_t["table_label"] == "TRANSFERS" and lb_t["scope_label"] == "SCOPE_RULE"
    lb_t_noex = classify_item_v_labels(0.20, 0.60, -0.01, 0.50, 0.20, 0.90, 0.75, 0.50)
    assert lb_t_noex["table_label"] == "PARTIAL" and lb_t_noex["scope_label"] == "MIXED"
    lb_t_negci = classify_item_v_labels(0.20, 0.60, -0.10, -0.02, 0.20, 0.90, 0.75, 0.50)
    assert lb_t_negci["table_label"] == "PARTIAL" and lb_t_negci["diff_v_tkv_positive_excludes_zero"] is False
    lb_b = classify_item_v_labels(0.20, 0.30, 0.05, 0.15, 0.20, 0.90, 0.90, 0.20)
    assert lb_b["table_label"] == "TEMPLATE_BOUND" and lb_b["scope_label"] == "ALWAYS_OUTER"
    lb_p = classify_item_v_labels(0.20, 0.45, 0.15, 0.35, 0.20, 0.90, 0.92, 0.15)
    assert lb_p["table_label"] == "PARTIAL" and score_referee_v(lb_p)["score_str"] == "2/2"
    caught_rer = False
    try:
        classify_item_v_labels(0.20, 0.20, -0.05, -0.01, 0.50, 0.40, 0.50, 0.50)
    except AssertionError:
        caught_rer = True
    assert caught_rer

    # 4. Upstream reports (SHA + schema), saved Q-row deltas, & FULL template/prompt disjointness vs BROAD_9600 & c67f00ed
    v4 = default_v4_dir()
    u6b_rep_p = v4 / "exploratory_gemma4_e2b_it_union6_broad_report.json"
    m2_rep_p = v4 / "exploratory_gemma4_e2b_it_item_m2_spec4_report.json"
    chat_ref_p = v0935.default_out_dir() / "eval_chat_alone.json"
    assert old_s2.sha256_file(u6b_rep_p) == EXPECTED_U6B_REP_SHA
    assert old_s2.sha256_file(m2_rep_p) == EXPECTED_M2_REP_SHA
    assert old_s2.sha256_file(chat_ref_p) == EXPECTED_EVAL_CHAT_ALONE_SHA
    u6b_rep_st = json.loads(u6b_rep_p.read_text(encoding="utf-8"))
    m2_rep_st = json.loads(m2_rep_p.read_text(encoding="utf-8"))
    chat_ref_st = json.loads(chat_ref_p.read_text(encoding="utf-8"))
    unt_in_st, edit_in_st = extract_in_template_tkv_refs(chat_ref_st, u6b_rep_st, m2_rep_st)
    assert 0.0 < unt_in_st < edit_in_st["M2_SPEC4"] < edit_in_st["UNION6_BROAD"] <= 1.0
    ck = Path.home() / "systemone/saved_livesync_ckpts"
    for s in SEEDS_3:
        pu = ck / f"gemma4_e2b_it_union6_broad/delta_UNION6_BROAD_s{s}.pt"
        pm = ck / f"gemma4_e2b_it_item_m2_spec4/delta_M2_SPEC4_s{s}.pt"
        assert old_s2.sha256_file(pu) == EXPECTED_U6B_DELTA_SHAS[s]
        assert old_s2.sha256_file(pm) == EXPECTED_M2_DELTA_SHAS[s]
        itm_mod.assert_q_row_only(pu, UNION6_HEADS, EXPECTED_U6B_PARAMS)
        itm_mod.assert_q_row_only(pm, SPEC4_HEADS, EXPECTED_M2_PARAMS)

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    records, slice_indices_st, _, _ = g2s1_mod.build_g1_eval_records(gtok)
    assert len(WEAK_8_CELLS) == 8 and all(len(slice_indices_st[cn]) == 160 for cn in WEAK_8_CELLS)
    assert all(r["ids_raw"][0] == BOS_ID for r in records)
    eval_raw = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in records]
    for cn in WEAK_8_CELLS:
        for gi in slice_indices_st[cn]:
            assert g1_mod.encode_raw(gtok, eval_raw[gi]) == records[gi]["ids_raw"]
    mix = v0935.build_training_mixes(qtok, gtok, eval_raw)
    d10_tids = [int(x) for x in mix["d10_tids"]]
    _verify_d10_tids(gtok, d10_tids)
    broad_raw = [str(x["prompt"]) for x in mix["broad_items"]]
    nc_raw = [str(x["prompt"]) for x in mix["nc_items"]]
    disj = verify_template_and_prompt_disjointness(v_items, broad_raw, nc_raw, eval_raw, gtok=gtok)
    assert disj["all_cells_zero_prompt_overlap"] and disj["all_cells_zero_canonical_template_overlap"]
    assert disj["primary_rendered_overlap_checked"] is True

    # Tokenization boundary check (no merge with trailing single digit on raw or primary; all 10 digits on sample)
    for idx_i, it in enumerate(v_items):
        rp = it["raw_prompt"]
        r_ids = g1_mod.encode_raw(gtok, rp)
        p_ids = g1_mod.encode_primary(gtok, rp)
        assert p_ids[0] == BOS_ID and p_ids[1] != BOS_ID
        pt = g1_mod.render_primary_text(gtok, rp)
        check_ds = list(range(10)) if (idx_i % N_PER_CELL < 5) else [int(it["ans_str"])]
        for dd in check_ds:
            ds = str(dd)
            dt = d10_tids[dd]
            assert g1_mod.encode_raw(gtok, rp + ds) == r_ids + [dt]
            assert gtok.encode(pt + ds, add_special_tokens=False) == p_ids + [dt]

    # Validate allow_nan=False
    caught = False
    try:
        json.dumps({"x": float("nan")}, allow_nan=False)
    except ValueError:
        caught = True
    assert caught

    if args.export_blind_dir:
        bd = Path(args.export_blind_dir)
        export_blind_gold_sample(v_items, bd / "_transient_v_blind_350.json", bd / "_transient_v_gold_350.json")

    v_sha = hashlib.sha256("\x00".join(x["raw_prompt"] for x in v_items).encode("utf-8")).hexdigest()
    print(
        f"SELF_TEST_OK: Audit Part B + Item V | n_V={len(v_items)} sha={v_sha[:12]} | "
        f"pools disjoint (0 overlap) | prompts & canonical templates 0 overlap vs BROAD_9600/c67f00ed/eval | "
        f"all 480 Python S1-S3 exec() verified | 6/6 saved Q-row deltas OK | CI>1e-12 & labels OK."
    )


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    t0 = time.time()
    assert platform.system() == "Linux", "HARD_BLOCK: runs on Linux CUDA host!"
    assert torch.cuda.is_available()
    assert REV_E2B_IT == EXPECTED_REV_E2B_IT

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    rep_path = Path(args.report_path) if args.report_path else default_report_path()
    assert "paper" not in rep_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    rep_path.parent.mkdir(parents=True, exist_ok=True)

    v4 = default_v4_dir()
    u6b_rep_p = v4 / "exploratory_gemma4_e2b_it_union6_broad_report.json"
    m2_rep_p = v4 / "exploratory_gemma4_e2b_it_item_m2_spec4_report.json"
    chat_ref_p = v0935.default_out_dir() / "eval_chat_alone.json"
    assert old_s2.sha256_file(u6b_rep_p) == EXPECTED_U6B_REP_SHA
    assert old_s2.sha256_file(m2_rep_p) == EXPECTED_M2_REP_SHA
    assert old_s2.sha256_file(chat_ref_p) == EXPECTED_EVAL_CHAT_ALONE_SHA
    u6b_rep = json.loads(u6b_rep_p.read_text(encoding="utf-8"))
    m2_rep = json.loads(m2_rep_p.read_text(encoding="utf-8"))
    chat_ref = json.loads(chat_ref_p.read_text(encoding="utf-8"))
    # Validate all upstream JSON schemas & extract frozen full-vocab top-1 IN_TEMPLATE_TKV_4 means BEFORE GPU load!
    unt_in_tkv, edit_in_tkv_map = extract_in_template_tkv_refs(chat_ref, u6b_rep, m2_rep)

    ck = Path.home() / "systemone/saved_livesync_ckpts"
    delta_paths: dict[str, dict[int, Path]] = {"UNION6_BROAD": {}, "M2_SPEC4": {}}
    delta_shas_pre: dict[str, str] = {}
    for s in SEEDS_3:
        pu = ck / f"gemma4_e2b_it_union6_broad/delta_UNION6_BROAD_s{s}.pt"
        pm = ck / f"gemma4_e2b_it_item_m2_spec4/delta_M2_SPEC4_s{s}.pt"
        su = old_s2.sha256_file(pu)
        sm = old_s2.sha256_file(pm)
        assert su == EXPECTED_U6B_DELTA_SHAS[s]
        assert sm == EXPECTED_M2_DELTA_SHAS[s]
        itm_mod.assert_q_row_only(pu, UNION6_HEADS, EXPECTED_U6B_PARAMS)
        itm_mod.assert_q_row_only(pm, SPEC4_HEADS, EXPECTED_M2_PARAMS)
        delta_paths["UNION6_BROAD"][s] = pu
        delta_paths["M2_SPEC4"][s] = pm
        delta_shas_pre[f"UNION6_BROAD_s{s}"] = su
        delta_shas_pre[f"M2_SPEC4_s{s}"] = sm

    pool_audit = verify_pool_disjointness()
    v_items = generate_item_v_dataset(SEED_V_GEN, N_PER_CELL)
    v_prompts_sha = hashlib.sha256("\x00".join(x["raw_prompt"] for x in v_items).encode("utf-8")).hexdigest()
    v_answers_sha = hashlib.sha256("".join(x["ans_str"] for x in v_items).encode("utf-8")).hexdigest()

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    special_ids = set(getattr(gtok, "all_special_ids", []) or [])
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    assert g1_mod.format_spec_hashes() == g2s1_mod.EXPECTED_SPEC_HASHES

    records, slice_indices, _, _ = g2s1_mod.build_g1_eval_records(gtok)
    assert len(WEAK_8_CELLS) == 8 and all(len(slice_indices[cn]) == 160 for cn in WEAK_8_CELLS)
    assert all(r["ids_raw"][0] == BOS_ID for r in records)
    eval_raw = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in records]
    mix = v0935.build_training_mixes(qtok, gtok, eval_raw)
    broad_raw = [str(x["prompt"]) for x in mix["broad_items"]]
    nc_raw = [str(x["prompt"]) for x in mix["nc_items"]]
    disj_audit = verify_template_and_prompt_disjointness(v_items, broad_raw, nc_raw, eval_raw, gtok=gtok)
    d10_tids = [int(x) for x in mix["d10_tids"]]
    _verify_d10_tids(gtok, d10_tids)
    d10_set = set(d10_tids)
    tid_to_didx = {tid: di for di, tid in enumerate(d10_tids)}
    del mix, broad_raw, nc_raw, qtok

    # Pre-encode Part B WEAK-8 (1,280 items) across all 4 forms + round-trip assert
    w8_gidxs: list[int] = [gi for cn in WEAK_8_CELLS for gi in slice_indices[cn]]
    for gi in w8_gidxs:
        assert g1_mod.encode_raw(gtok, eval_raw[gi]) == records[gi]["ids_raw"]
    w8_pri = [records[gi]["ids_pri"] for gi in w8_gidxs]
    w8_raw = [records[gi]["ids_raw"] for gi in w8_gidxs]
    w8_qn = [s0b_mod.encode_q_near(gtok, eval_raw[gi]) for gi in w8_gidxs]
    w8_fre = [records[gi]["ids_fre"] for gi in w8_gidxs]
    w8_ans = np.asarray([int(records[gi]["ans_tid"]) for gi in w8_gidxs], dtype=np.int64)
    w8_cmp = np.asarray([int(records[gi]["comp_tid"]) for gi in w8_gidxs], dtype=np.int64)
    w8_mid = np.asarray(
        [int(records[gi]["mid_tid"]) if records[gi]["mid_tid"] is not None else -1 for gi in w8_gidxs],
        dtype=np.int64,
    )
    # Subset of 640 primary prompts for IN_TEMPLATE_TKV_4 (for pure d10-on-d10 companion RER_in & live top1 parity)
    w8_tkv_local_idxs = [ci * 160 + off for ci, cn in enumerate(WEAK_8_CELLS) if cn in IN_TEMPLATE_TKV_4 for off in range(160)]
    assert len(w8_tkv_local_idxs) == 640
    w8_tkv_pri = [w8_pri[j] for j in w8_tkv_local_idxs]
    w8_tkv_ans = w8_ans[w8_tkv_local_idxs]

    # Pre-encode Item V (1,120 items) on primary and raw + boundary assert
    v_pri = [g1_mod.encode_primary(gtok, it["raw_prompt"]) for it in v_items]
    v_raw = [g1_mod.encode_raw(gtok, it["raw_prompt"]) for it in v_items]
    v_ans = np.asarray([d10_tids[int(it["ans_str"])] for it in v_items], dtype=np.int64)
    v_cmp = np.asarray([d10_tids[int(it["comp_str"])] for it in v_items], dtype=np.int64)
    for it, p_ids, r_ids in zip(v_items, v_pri, v_raw):
        assert p_ids[0] == BOS_ID and p_ids[1] != BOS_ID
        assert r_ids[0] == BOS_ID and r_ids[1] != BOS_ID

    # Load SINGLE GPU model (bf16 sdpa, fp32 softcap=30.0 readout, TF32=False)
    print(f"[MODEL] Loading google/gemma-4-E2B-it@{REV_E2B_IT[:12]} (TF32=False, forward-only)...", flush=True)
    model, lm, _layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    del p
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    assert torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cudnn.allow_tf32 is False
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    sc_val = float(softcap)
    assert abs(sc_val - 30.0) < 1e-6
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, ALL_TOUCHED_LAYERS)

    # ---- PART B: Untouched WEAK-8 audit (#5 per-form scores + #6 candidate mass & top-1 token IDs/categories) ----
    tb0 = time.time()
    pb_pri = eval_fp32_next_token_full(lm, W_lm, sc_val, w8_pri, PAD_ID, d10_tids, batch_size=32)
    pb_raw = eval_fp32_next_token_full(lm, W_lm, sc_val, w8_raw, PAD_ID, d10_tids, batch_size=32)
    pb_qn = eval_fp32_next_token_full(lm, W_lm, sc_val, w8_qn, PAD_ID, d10_tids, batch_size=32)
    rep_free = g1_mod.batch_greedy_generate_gemma(model, gtok, w8_fre, max_new_tokens=16, batch_size=64, device=dev)
    free_sha = hashlib.sha256("\x00".join(rep_free).encode("utf-8", errors="replace")).hexdigest()
    unt_in_tkv_live_top1 = float((pb_pri["top1"][w8_tkv_local_idxs] == w8_tkv_ans).mean())
    unt_in_tkv_live_d10 = float((pb_pri["d10_top1"][w8_tkv_local_idxs] == w8_tkv_ans).mean())

    part_b_cells: dict[str, Any] = {}
    max_ref_diff = 0.0
    failing_indices_chat_only: dict[str, list[dict[str, Any]]] = {}
    for ci, cn in enumerate(WEAK_8_CELLS):
        s0, s1 = ci * 160, (ci + 1) * 160
        a_sl = w8_ans[s0:s1]
        c_sl = w8_cmp[s0:s1]
        m_sl = w8_mid[s0:s1]
        has_mid = bool((m_sl >= 0).all())
        assert has_mid or bool((m_sl < 0).all()), f"Mixed mid_tid in cell {cn}"

        acc_pri = float((pb_pri["top1"][s0:s1] == a_sl).mean())
        acc_pri_d10 = float((pb_pri["d10_top1"][s0:s1] == a_sl).mean())
        acc_raw = float((pb_raw["top1"][s0:s1] == a_sl).mean())
        acc_raw_d10 = float((pb_raw["d10_top1"][s0:s1] == a_sl).mean())
        acc_qn = float((pb_qn["top1"][s0:s1] == a_sl).mean())
        acc_qn_d10 = float((pb_qn["d10_top1"][s0:s1] == a_sl).mean())

        ca = cc = cm = cnp = 0
        for off in range(160):
            gi = w8_gidxs[s0 + off]
            rr = records[gi]
            tg = g1_mod.score_free_digit(rep_free[s0 + off], rr["ans_str"], rr["comp_str"], rr["mid_str"])
            if tg == "ans": ca += 1
            elif tg == "comp": cc += 1
            elif tg == "mid": cm += 1
            elif tg == "no_number": cnp += 1
        acc_free = ca / 160.0

        ref_diffs = {
            "primary": round(abs(acc_pri - float(chat_ref["forms"]["primary"][cn]["acc"])), 6),
            "raw": round(abs(acc_raw - float(chat_ref["forms"]["raw"][cn]["acc"])), 6),
            "q_near": round(abs(acc_qn - float(chat_ref["forms"]["q_near"][cn]["acc"])), 6),
            "free": round(abs(acc_free - float(chat_ref["forms"]["free"][cn]["acc"])), 6),
        }
        max_ref_diff = max(max_ref_diff, max(ref_diffs.values()))

        # Primary candidate-set mass & unrestricted top-1 distribution (token IDs + short category ONLY)
        t1_sl = pb_pri["top1"][s0:s1]
        probs_sl = pb_pri["d10_probs"][s0:s1]
        gold_p = np.asarray([probs_sl[j, tid_to_didx[int(a_sl[j])]] for j in range(160)], dtype=np.float64)
        comp_p = np.asarray([probs_sl[j, tid_to_didx[int(c_sl[j])]] for j in range(160)], dtype=np.float64)
        mid_p = np.asarray([probs_sl[j, tid_to_didx[int(m_sl[j])]] for j in range(160)], dtype=np.float64) if has_mid else None

        cat_cnt: Counter[str] = Counter()
        tid_cnt: Counter[int] = Counter()
        for t_id in t1_sl.tolist():
            tid_cnt[int(t_id)] += 1
            cat_cnt[categorize_token_id(gtok, int(t_id), d10_set, special_ids)] += 1

        top_tids = [
            {"token_id": int(tid), "count": int(cnt), "category": categorize_token_id(gtok, int(tid), d10_set, special_ids)}
            for tid, cnt in tid_cnt.most_common(12)
        ]

        part_b_cells[cn] = {
            "n_items": 160,
            "per_form_acc_top1": {
                "primary": round(acc_pri, 5),
                "raw": round(acc_raw, 5),
                "q_near": round(acc_qn, 5),
                "free": round(acc_free, 5),
            },
            "per_form_acc_d10_restricted": {
                "primary": round(acc_pri_d10, 5),
                "raw": round(acc_raw_d10, 5),
                "q_near": round(acc_qn_d10, 5),
            },
            "free_breakdown": {
                "acc": round(acc_free, 5),
                "said_comp": round(cc / 160.0, 5),
                "said_mid": round(cm / 160.0, 5) if has_mid else None,
                "no_parse": round(cnp / 160.0, 5),
            },
            "abs_diff_vs_eval_chat_alone": ref_diffs,
            "primary_non_digit_rate": round(float(np.mean([int(x) not in d10_set for x in t1_sl])), 5),
            "primary_said_comp_rate": round(float((t1_sl == c_sl).mean()), 5),
            "primary_said_mid_rate": round(float((t1_sl == m_sl).mean()), 5) if has_mid else None,
            "primary_d10_prob_mass": _dist_stats(pb_pri["d10_mass"][s0:s1]),
            "raw_d10_prob_mass": _dist_stats(pb_raw["d10_mass"][s0:s1]),
            "primary_gold_prob": _dist_stats(gold_p),
            "primary_comp_prob": _dist_stats(comp_p),
            "primary_mid_prob": _dist_stats(mid_p) if mid_p is not None else None,
            "primary_top1_category_counts": dict(sorted(cat_cnt.items())),
            "n_distinct_top1_tids": len(tid_cnt),
            "primary_top1_token_id_hist": top_tids,
        }
        if cn in FAIL_EXAMPLE_CELLS:
            fails: list[dict[str, Any]] = []
            for off in range(160):
                if int(t1_sl[off]) != int(a_sl[off]):
                    fails.append({
                        "local_idx": int(off),
                        "global_idx": int(w8_gidxs[s0 + off]),
                        "gold_tid": int(a_sl[off]),
                        "comp_tid": int(c_sl[off]),
                        "mid_tid": int(m_sl[off]) if has_mid else None,
                        "pred_top1_tid": int(t1_sl[off]),
                        "pred_category": categorize_token_id(gtok, int(t1_sl[off]), d10_set, special_ids),
                        "d10_mass": round(float(pb_pri["d10_mass"][s0 + off]), 6),
                        "gold_prob": round(float(gold_p[off]), 6),
                        "comp_prob": round(float(comp_p[off]), 6),
                    })
                    if len(fails) == 2:
                        break
            failing_indices_chat_only[cn] = fails
        print(
            f"  [PART B {cn:26s}] pri={acc_pri:.4f}(d10={acc_pri_d10:.4f}) raw={acc_raw:.4f} qn={acc_qn:.4f} "
            f"free={acc_free:.4f} | d10_mass={pb_pri['d10_mass'][s0:s1].mean():.4f} cats={dict(cat_cnt)}",
            flush=True,
        )
    del rep_free, pb_pri, pb_raw, pb_qn
    assert max_ref_diff <= 0.0125 + 1e-9, f"Part B parity drift vs eval_chat_alone too large: {max_ref_diff}"
    part_b_elapsed = round(time.time() - tb0, 2)
    print(f"[PART B DONE] max_abs_diff_vs_eval_chat_alone={max_ref_diff:.6f} ({part_b_elapsed:.1f}s)\n", flush=True)

    # ---- ITEM V: Out-of-template WEAK-8 (UNTOUCHED + UNION6_BROAD s101..103 + M2_SPEC4 s101..103) ----
    def _eval_v_both_forms(tag: str) -> dict[str, dict[str, np.ndarray]]:
        te = time.time()
        rp = eval_fp32_next_token_full(lm, W_lm, sc_val, v_pri, PAD_ID, d10_tids, batch_size=32)
        rr = eval_fp32_next_token_full(lm, W_lm, sc_val, v_raw, PAD_ID, d10_tids, batch_size=32)
        p_t1 = float((rp["top1"] == v_ans).mean())
        p_d10 = float((rp["d10_top1"] == v_ans).mean())
        r_t1 = float((rr["top1"] == v_ans).mean())
        r_d10 = float((rr["d10_top1"] == v_ans).mean())
        print(
            f"  [ITEM V {tag:18s}] pri_top1={p_t1:.4f} (d10={p_d10:.4f}, mass={rp['d10_mass'].mean():.4f}) | "
            f"raw_top1={r_t1:.4f} (d10={r_d10:.4f}, mass={rr['d10_mass'].mean():.4f}) ({time.time()-te:.1f}s)",
            flush=True,
        )
        return {"primary": rp, "raw": rr}

    unt_v = _eval_v_both_forms("UNTOUCHED")
    # Exact length-sorted batch-0 (size 32, identical batchmates/order/padding as unt_v batch 0) zero-control!
    b0_idxs = sorted(range(len(v_pri)), key=lambda i: len(v_pri[i]))[:32]
    b0_ids = [v_pri[i] for i in b0_idxs]
    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    z_pre = eval_fp32_next_token_full(lm, W_lm, sc_val, b0_ids, PAD_ID, d10_tids, batch_size=32)
    z_max_diff = float(np.max(np.abs(z_pre["d10_probs"] - unt_v["primary"]["d10_probs"][b0_idxs])))
    assert np.array_equal(z_pre["top1"], unt_v["primary"]["top1"][b0_idxs]) and z_max_diff == 0.0, z_max_diff

    arm_v: dict[str, dict[int, dict[str, dict[str, np.ndarray]]]] = {"UNION6_BROAD": {}, "M2_SPEC4": {}}
    arm_in_tkv_live: dict[str, dict[str, list[float]]] = {
        "UNION6_BROAD": {"top1": [], "d10": []},
        "M2_SPEC4": {"top1": [], "d10": []},
    }
    invariance_ok_all = True
    iv: dict[str, Any] = {}
    for arm_name, heads in (("UNION6_BROAD", UNION6_HEADS), ("M2_SPEC4", SPEC4_HEADS)):
        for s in SEEDS_3:
            dp = delta_paths[arm_name][s]
            old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dp)
            iv = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(heads))
            assert iv["untargeted_q_o_and_donor_k_exact_match"] is True
            invariance_ok_all = invariance_ok_all and bool(iv["untargeted_q_o_and_donor_k_exact_match"])
            arm_v[arm_name][s] = _eval_v_both_forms(f"{arm_name}_s{s}")
            # Evaluate IN_TEMPLATE_TKV_4 (640 primary prompts) for pure d10-on-d10 companion RER_in & live top1 parity
            in_r = eval_fp32_next_token_full(lm, W_lm, sc_val, w8_tkv_pri, PAD_ID, d10_tids, batch_size=32)
            arm_in_tkv_live[arm_name]["top1"].append(float((in_r["top1"] == w8_tkv_ans).mean()))
            arm_in_tkv_live[arm_name]["d10"].append(float((in_r["d10_top1"] == w8_tkv_ans).mean()))
            del in_r
            old_s2.restore_q_weights_any_hd(lm, orig_snap)
            assert torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cudnn.allow_tf32 is False

    # Post-restore exact weight & output parity check against z_pre (exact same batch-0, size 32)
    iv_post = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, [])
    assert iv_post["untargeted_q_o_and_donor_k_exact_match"] is True
    z_post = eval_fp32_next_token_full(lm, W_lm, sc_val, b0_ids, PAD_ID, d10_tids, batch_size=32)
    z_post_diff = float(np.max(np.abs(z_post["d10_probs"] - z_pre["d10_probs"])))
    assert np.array_equal(z_post["top1"], z_pre["top1"]) and z_post_diff == 0.0, z_post_diff
    del z_pre, z_post, iv_post, iv, _eval_v_both_forms

    # Unload GPU cleanly (< 128 MB)
    del orig_snap, W_lm, lm_head, _norm, _layers, lm, model, softcap
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    resid_mb = round(torch.cuda.memory_allocated(dev) / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB"

    # Verify all 6 saved deltas untouched after run
    post_shas_ok = True
    for arm_name in ("UNION6_BROAD", "M2_SPEC4"):
        for s in SEEDS_3:
            if old_s2.sha256_file(delta_paths[arm_name][s]) != delta_shas_pre[f"{arm_name}_s{s}"]:
                post_shas_ok = False
    assert post_shas_ok

    # ---- Summarize Item V metrics, bootstraps, RER, labels & referee scorecard ----
    cell_idxs: dict[str, np.ndarray] = {}
    for cn in V_CELL_ORDER:
        cell_idxs[cn] = np.asarray([it["idx"] for it in v_items if it["cell"] == cn], dtype=np.int64)
    cell_idxs["V:S2_global"] = np.asarray([it["idx"] for it in v_items if it["cell"] == "V:S2_scope_contrast" and it["subtag"].startswith("global_")], dtype=np.int64)
    cell_idxs["V:S2_no_global"] = np.asarray([it["idx"] for it in v_items if it["cell"] == "V:S2_scope_contrast" and it["subtag"].startswith("no_global_")], dtype=np.int64)
    cell_idxs["V:S1_nested"] = np.asarray([it["idx"] for it in v_items if it["cell"] == "V:S1_scope_shapes" and it["subtag"].startswith("nested_")], dtype=np.int64)
    cell_idxs["V:S1_loop"] = np.asarray([it["idx"] for it in v_items if it["cell"] == "V:S1_scope_shapes" and it["subtag"].startswith("loop_")], dtype=np.int64)
    cell_idxs["V:TKV_4_pooled"] = np.concatenate([cell_idxs[c] for c in V_TKV_4])
    cell_idxs["V:ALL_7_pooled"] = np.arange(len(v_items), dtype=np.int64)

    slice_keys = list(V_CELL_ORDER) + ["V:S2_global", "V:S2_no_global", "V:S1_nested", "V:S1_loop", "V:TKV_4_pooled", "V:ALL_7_pooled"]

    unt_summary: dict[str, dict[str, Any]] = {"primary": {}, "raw": {}}
    for fm in ("primary", "raw"):
        for sk in slice_keys:
            ix = cell_idxs[sk]
            a_s = v_ans[ix]
            c_s = v_cmp[ix]
            t1_s = unt_v[fm]["top1"][ix]
            d10_s = unt_v[fm]["d10_top1"][ix]
            unt_summary[fm][sk] = {
                "n": int(ix.size),
                "acc_top1": round(float((t1_s == a_s).mean()), 6),
                "said_comp_top1": round(float((t1_s == c_s).mean()), 6),
                "non_digit_rate": round(float(np.mean([int(x) not in d10_set for x in t1_s])), 6),
                "acc_d10": round(float((d10_s == a_s).mean()), 6),
                "said_comp_d10": round(float((d10_s == c_s).mean()), 6),
                "d10_mass": _dist_stats(unt_v[fm]["d10_mass"][ix]),
            }

    brng_pool = np.random.default_rng(SEED_V_BOOT)
    brng_clust = np.random.default_rng(SEED_V_BOOT_CLUST)

    # Cross-check live top1 IN_TEMPLATE_TKV_4 against frozen report means & prepare pure d10-on-d10 companion RER_in
    edit_in_tkv_live_top1 = {arm: float(np.mean(arm_in_tkv_live[arm]["top1"])) for arm in ("UNION6_BROAD", "M2_SPEC4")}
    edit_in_tkv_live_d10 = {arm: float(np.mean(arm_in_tkv_live[arm]["d10"])) for arm in ("UNION6_BROAD", "M2_SPEC4")}
    for arm in ("UNION6_BROAD", "M2_SPEC4"):
        assert abs(edit_in_tkv_live_top1[arm] - edit_in_tkv_map[arm]) <= 0.0125 + 1e-9, (
            arm, edit_in_tkv_live_top1[arm], edit_in_tkv_map[arm]
        )

    arms_summary: dict[str, Any] = {}
    labels_top1: dict[str, Any] = {}
    labels_d10: dict[str, Any] = {}
    pooled_vs_clust_agree: dict[str, bool] = {}
    for arm_name in ("UNION6_BROAD", "M2_SPEC4"):
        arms_summary[arm_name] = {"primary": {}, "raw": {}}
        for fm in ("primary", "raw"):
            for sk in slice_keys:
                ix = cell_idxs[sk]
                a_s = v_ans[ix]
                c_s = v_cmp[ix]
                u_t1 = (unt_v[fm]["top1"][ix] == a_s).astype(np.int64)
                u_d10 = (unt_v[fm]["d10_top1"][ix] == a_s).astype(np.int64)
                s_t1 = {s: (arm_v[arm_name][s][fm]["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
                s_d10 = {s: (arm_v[arm_name][s][fm]["d10_top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
                mass_means = [float(arm_v[arm_name][s][fm]["d10_mass"][ix].mean()) for s in SEEDS_3]
                nd_means = [float(np.mean([int(x) not in d10_set for x in arm_v[arm_name][s][fm]["top1"][ix]])) for s in SEEDS_3]
                comp_t1_means = [float((arm_v[arm_name][s][fm]["top1"][ix] == c_s).mean()) for s in SEEDS_3]
                comp_d10_means = [float((arm_v[arm_name][s][fm]["d10_top1"][ix] == c_s).mean()) for s in SEEDS_3]
                arms_summary[arm_name][fm][sk] = {
                    "n": int(ix.size),
                    "top1_boot_pooled": paired_boot_pooled_vs_unt(u_t1, s_t1, brng_pool),
                    "top1_boot_clustered": paired_boot_clustered_vs_unt(u_t1, s_t1, brng_clust),
                    "said_comp_top1_mean": round(float(np.mean(comp_t1_means)), 6),
                    "non_digit_rate_mean": round(float(np.mean(nd_means)), 6),
                    "non_digit_rate_seeds": [round(x, 6) for x in nd_means],
                    "d10_boot_pooled": paired_boot_pooled_vs_unt(u_d10, s_d10, brng_pool),
                    "d10_boot_clustered": paired_boot_clustered_vs_unt(u_d10, s_d10, brng_clust),
                    "said_comp_d10_mean": round(float(np.mean(comp_d10_means)), 6),
                    "d10_mass_mean": round(float(np.mean(mass_means)), 6),
                    "d10_mass_seeds": [round(x, 6) for x in mass_means],
                }
        # Official labels use PRIMARY full-vocab fp32 top-1 scorer per 16:08 PT correction (apples-to-apples top1 RER_in).
        # Companion labels use pure d10-restricted scorer for BOTH RER_V and live IN_TEMPLATE_TKV_4 RER_in.
        tkv_t1 = arms_summary[arm_name]["primary"]["V:TKV_4_pooled"]["top1_boot_pooled"]
        tkv_t1_cl = arms_summary[arm_name]["primary"]["V:TKV_4_pooled"]["top1_boot_clustered"]
        pooled_vs_clust_agree[arm_name] = bool(tkv_t1["excludes_zero"] == tkv_t1_cl["excludes_zero"])
        tkv_d10 = arms_summary[arm_name]["primary"]["V:TKV_4_pooled"]["d10_boot_pooled"]
        s2ng_t1 = arms_summary[arm_name]["primary"]["V:S2_no_global"]["top1_boot_pooled"]["edit_mean_unrounded"]
        s2g_t1 = arms_summary[arm_name]["primary"]["V:S2_global"]["top1_boot_pooled"]["edit_mean_unrounded"]
        s2ng_d10 = arms_summary[arm_name]["primary"]["V:S2_no_global"]["d10_boot_pooled"]["edit_mean_unrounded"]
        s2g_d10 = arms_summary[arm_name]["primary"]["V:S2_global"]["d10_boot_pooled"]["edit_mean_unrounded"]
        labels_top1[arm_name] = classify_item_v_labels(
            tkv_t1["base_mean_unrounded"], tkv_t1["edit_mean_unrounded"],
            tkv_t1["ci95_lo_unrounded"], tkv_t1["ci95_hi_unrounded"],
            unt_in_tkv, edit_in_tkv_map[arm_name], s2ng_t1, s2g_t1,
        )
        labels_top1[arm_name]["rer_in_scorer"] = "primary_full_vocab_top1_frozen"
        labels_d10[arm_name] = classify_item_v_labels(
            tkv_d10["base_mean_unrounded"], tkv_d10["edit_mean_unrounded"],
            tkv_d10["ci95_lo_unrounded"], tkv_d10["ci95_hi_unrounded"],
            unt_in_tkv_live_d10, edit_in_tkv_live_d10[arm_name], s2ng_d10, s2g_d10,
        )
        labels_d10[arm_name]["rer_in_scorer"] = "companion_d10_restricted_live_apples_to_apples"

    ref_top1 = score_referee_v(labels_top1["UNION6_BROAD"], scorer_tag="primary_full_vocab_top1")
    ref_d10 = score_referee_v(labels_d10["UNION6_BROAD"], scorer_tag="companion_d10_restricted")

    report = {
        "status": "OK",
        "experiment": "audit_part_b_and_item_v_oot_weak8",
        "authority_refs": [
            "AUTHOR'S NOTE 2026-12-08 15:53 PT (Data Audit Part B #5-#6)",
            "AUTHOR'S NOTE 2026-12-08 15:59 PT (Item V: out-of-template WEAK-8)",
            "AUTHOR'S NOTE 2026-12-08 16:08 PT (primary full-vocab top-1 scorer correction)",
            "AUTHOR'S NOTE 2026-12-08 15:42 PT (standing CI > 1e-12 zero-exclusion rule)",
        ],
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "open_book_disclaimer": "Exploratory open-book diagnostic only (0 paper/ diffs; 0 training; zero raw text stored).",
        "zero_text_stored": True,
        "training_steps_run": 0,
        "allow_tf32": False,
        "ci_zero_eps_standing_rule": CI_ZERO_EPS,
        "q_row_only_deltas_asserted": True,
        "untargeted_rows_exact_all_evals": invariance_ok_all,
        "post_restore_all_q_o_donor_k_exact": True,
        "post_run_delta_shas_verified": post_shas_ok,
        "zero_control": {
            "batch_size": 32,
            "n_items": len(b0_idxs),
            "pre_restore_max_abs_d10_prob_diff": z_max_diff,
            "post_restore_max_abs_d10_prob_diff": z_post_diff,
            "batch0_top1_exact_match": True,
        },
        "seeds": {
            "item_v_gen": SEED_V_GEN,
            "item_v_boot_pooled": SEED_V_BOOT,
            "item_v_boot_clustered_companion": SEED_V_BOOT_CLUST,
            "item_v_blind_gold_sample_50_per_cell": SEED_V_GOLD_SAMPLE,
            "n_boot": N_BOOT,
        },
        "upstream_hashes": {
            "eval_chat_alone": EXPECTED_EVAL_CHAT_ALONE_SHA,
            "union6_broad_report": EXPECTED_U6B_REP_SHA,
            "m2_spec4_report": EXPECTED_M2_REP_SHA,
            "saved_deltas": delta_shas_pre,
        },
        "audit_part_b_untouched_weak8": {
            "free_replies_sha256": free_sha,
            "max_abs_diff_vs_eval_chat_alone": round(max_ref_diff, 6),
            "d10_token_ids": d10_tids,
            "per_cell": part_b_cells,
            "failing_indices_for_chat_only_display": failing_indices_chat_only,
            "elapsed_sec": part_b_elapsed,
        },
        "item_v_oot_weak8": {
            "n_items_total": len(v_items),
            "n_per_cell": N_PER_CELL,
            "prompts_sha256": v_prompts_sha,
            "answers_sha256": v_answers_sha,
            "t2_row_count_note": "T2 uses 8, 9, or 10 rows (54/53/53); 10-row items sample 10 distinct digits from 0..9 with gold answer strictly in 1..9 (uniform random swap if gold lands on 0; pigeonhole-safe). All other cells draw strictly from 1..9.",
            "t3_row_label_note": "T3 CSV uses non-numeric row labels (rec_a..rec_g) so zero bare digit tokens duplicate the amount column.",
            "pool_disjointness_audit": pool_audit,
            "template_and_prompt_disjointness_audit": disj_audit,
            "in_template_tkv_4_cells": list(IN_TEMPLATE_TKV_4),
            "in_template_tkv_4_means_primary_frozen": {"UNTOUCHED": round(unt_in_tkv, 6), **{k: round(v, 6) for k, v in edit_in_tkv_map.items()}},
            "in_template_tkv_4_means_primary_live_top1": {"UNTOUCHED": round(unt_in_tkv_live_top1, 6), **{k: round(v, 6) for k, v in edit_in_tkv_live_top1.items()}},
            "in_template_tkv_4_means_primary_live_d10": {"UNTOUCHED": round(unt_in_tkv_live_d10, 6), **{k: round(v, 6) for k, v in edit_in_tkv_live_d10.items()}},
            "untouched": unt_summary,
            "edited_arms": arms_summary,
            "pooled_vs_clustered_ex0_agree_tkv4_top1": pooled_vs_clust_agree,
            "primary_scorer_note": "Full-vocabulary fp32 top-1 after primary/raw prefill (exact WEAK-8 scorer per AUTHOR'S NOTE 2026-12-08 16:08 PT). Digit-restricted top-1 is companion only (using live apples-to-apples d10 RER_in).",
            "labels_primary_full_vocab_top1": labels_top1,
            "labels_companion_d10_restricted": labels_d10,
            "top1_and_d10_labels_agree": {
                arm: (labels_top1[arm]["table_label"] == labels_d10[arm]["table_label"] and labels_top1[arm]["scope_label"] == labels_d10[arm]["scope_label"])
                for arm in ("UNION6_BROAD", "M2_SPEC4")
            },
            "referee_scorecard_1559pt_primary_top1": ref_top1,
            "referee_scorecard_1559pt_companion_d10": ref_d10,
        },
        "env": {"python": platform.python_version()},
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": round(time.time() - t0, 2),
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }
    json.dumps(report, allow_nan=False)
    old_s2.atomic_write_json(rep_path, report)
    rsha = old_s2.sha256_file(rep_path)
    print(
        f"\n[DONE AUDIT B + ITEM V] {rep_path.name} ({rep_path.stat().st_size} B, SHA={rsha}) in {report['elapsed_sec']:.1f}s | "
        f"PRIMARY_TOP1 U6B=({labels_top1['UNION6_BROAD']['table_label']}, {labels_top1['UNION6_BROAD']['scope_label']}) "
        f"M2=({labels_top1['M2_SPEC4']['table_label']}, {labels_top1['M2_SPEC4']['scope_label']}) | "
        f"agree_d10={report['item_v_oot_weak8']['top1_and_d10_labels_agree']} | ref={ref_top1['score_str']} | post_vram={resid_mb:.2f} MB",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Data Audit Part B + Item V out-of-template WEAK-8 (forward-only).")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--report-path", default=None)
    ap.add_argument("--export-blind-dir", default=None, help="Transient non-repo dir for 350-item blind gold sample (self_test only).")
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test(args)
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
