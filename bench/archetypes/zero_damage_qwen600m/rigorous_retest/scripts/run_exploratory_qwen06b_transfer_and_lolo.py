#!/usr/bin/env python3
"""
Pre-Registered TRANSFER (3a-3e), SAME OUTPUT ON CODE (4), & LEAVE ONE LAYOUT OUT (5).
Authority: Author's Note (2026-12-06 ~06:05 PT) (paper agent), replacing ~05:50 note.

Fresh disjoint seeds (continuing 20261205..20261232 = 28 datasets -> 37 total datasets):
  - 20261233: 3a THREE ASSIGNMENTS (N=1,280, 4 layouts x 2 recency x 160, 3d generator k in {6,7})
  - 20261234: 3b(i) NEW VALUES two-digit 10-99 (N=1,280, 4 trained layouts x 2 x 160)
  - 20261235: 3b(ii) NEW VALUES short common words (N=1,280, 36 exact-prefix words: 29 1-tok + 7 2-tok)
  - 20261236: 3c NEW LAYOUTS (N=1,280, 4 unseen layouts x 2 x 160: json_updates, yaml_lines, c_typed_assign, py_func_distractors)
  - 20261237: 3d(i) PYTHON TRACE single-digit (N=1,280, 5-12 runnable lines, print(x), no arithmetic)
  - 20261238: 3d(ii) PYTHON TRACE two-digit 10-99 (N=1,280, 5-12 runnable lines, print(x), no arithmetic)
  - 20261239: 3d_inc PYTHON TRACE single increment x = x + 1 (N=640 descriptive: 320 1-digit + 320 2-digit)
  - 3e: MBPP OUTPUT (descriptive, local sanitized-mbpp.json only, no download, literal <= 8 tokens)
  - Item 4: SAME OUTPUT ON CODE (HumanEval 164 + MBPP 427 byte-identity & final-token 4-head attn shift vs lookup 20261227)
  - 20261240: Item 5 LOLO train pool (n_per_cell=1334 -> 8,004 unique items per 3-layout fold = 1.0 epoch at 500 steps x 16)
  - 20261241: Item 5 LOLO fresh test set (N=1,280, 4 layouts x 2 x 160 = 320 per held-out layout)

Arms in Item 3: untouched_step0, TASK s101..s103, CONTROL s101..s103, AIM_s101, S2_L19_KV2_s101.
Arms in Item 4: untouched_step0, TASK_s101, AIM_s101, CONTROL_s101, S2_L19_KV2_s101.
Arms in Item 5: 4 folds x (TASK [lr=3e-4], AIM [lr=1e-4], + sensitivity S2_L19_KV2 [TASK lr=3e-4]), 500 steps, bf16, KL anchor.

Zero downloads (--local-files-only). Zero Mac writes. Zero paper/ edits. ZERO prompt/completion text stored in JSON.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import re
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import run_exploratory_qwen06b_cold_heads_cuda as base_mod  # noqa: E402
import run_exploratory_qwen06b_cool_uncool as cu_mod  # noqa: E402
import run_exploratory_qwen06b_aimed_dial_part3 as p3_mod  # noqa: E402
import run_exploratory_qwen06b_chooser_retrain as rt_mod  # noqa: E402
import run_exploratory_qwen06b_final_confirm_and_cool_chooser as fc_mod  # noqa: E402
import run_exploratory_qwen06b_post_coding_addons as add_mod  # noqa: E402

sync_mod = rt_mod.sync_mod

EXPECTED_RT_SHA = "fd6a575a18ddb528360f3aa3044f24c018f552ed0070149715b2844ae015c793"
EXPECTED_FC_SHA = "f1200464fd69e49f421a0f2e9a1989caee0fb706b7e6087590c06f8d90f567cb"
EXPECTED_ADD_SHA = "31bce587dfbc3e4b6cd80724ce3bbc6d6b67be5a38c323b58e950481d8763e59"

SEED_3A_THREE_ASSIGN = 20261233
SEED_3B_TWO_DIGIT = 20261234
SEED_3B_WORDS = 20261235
SEED_3C_NEW_LAYOUTS = 20261236
SEED_3D_PYTRACE_1D = 20261237
SEED_3D_PYTRACE_2D = 20261238
SEED_3D_PYTRACE_INC = 20261239
SEED_5_LOLO_TRAIN = 20261240
SEED_5_LOLO_TEST = 20261241

N_PER_CELL_STD = 160     # 4 x 2 x 160 = 1,280
N_PER_COND_TRACE = 640   # 2 x 640 = 1,280
N_PER_CELL_INC = 160     # 2 digit-widths x 2 recency x 160 = 640
N_PER_CELL_LOLO_TR = 1334  # 3 layouts x 2 x 1334 = 8,004 unique items (= 1.0 epoch of 500 x 16)

BOOT_SEED_TR = 202612331
BOOT_SEED_LOLO = 202612411

# Locked exact-prefix short common words (disjoint from ENTITY_POOL; verified for leading-space BPE parity):
# 29 1-token words + 7 2-token words = 36 total
WORDS_1TOK: tuple[str, ...] = (
    "red", "blue", "green", "gold", "pink", "gray", "warm", "cold",
    "cat", "dog", "owl", "bee", "ant", "cup", "pen", "box",
    "key", "hat", "map", "sea", "sky", "sun", "apple", "stone",
    "river", "cloud", "star", "tree", "rain",
)
WORDS_2TOK: tuple[str, ...] = (
    "birch", "zebra", "tulip", "daisy", "acorn", "otter", "moose",
)
WORD_POOL: tuple[str, ...] = WORDS_1TOK + WORDS_2TOK

NEW_LAYOUTS: tuple[str, ...] = (
    "json_updates",
    "yaml_lines",
    "c_typed_assign",
    "py_func_distractors",
)

# Harmless distractor Python statements containing ZERO digits and ZERO ENTITY_POOL names
PY_DISTRACTOR_LINES: tuple[str, ...] = (
    'status = "ok"',
    "flag = True",
    "ready = False",
    "items = []",
    'note = "run"',
    'mode = "fast"',
    "check = None",
    "cache = {}",
    'tag = "init"',
    "active = True",
)

# 24 realistic lowercase 1-token Python variable names (case-insensitive disjoint from ENTITY_POOL)
PY_TRACE_VARS: tuple[str, ...] = (
    "count", "total", "score", "level", "index", "limit", "value", "stage",
    "depth", "width", "scale", "speed", "price", "grade", "state", "ratio",
    "bonus", "shift", "bound", "order", "phase", "batch", "chunk", "power",
)

S4_HEADS: tuple[tuple[int, int], ...] = ((19, 4), (19, 5), (20, 14), (21, 8))
S2_HEADS: tuple[tuple[int, int], ...] = ((19, 4), (19, 5))
MON_HEADS: tuple[tuple[int, int], ...] = ((19, 5), (19, 4), (20, 14), (21, 8), (19, 3))

LR_TASK_LOCKED = 3e-4
LR_AIM_LOCKED = 1e-4
LOLO_STEPS = 500
LOLO_WARMUP = 25


def verify_parent_shas() -> None:
    add_mod.verify_parent_shas()
    assert base_mod.sha256_file(Path(rt_mod.__file__)) == EXPECTED_RT_SHA
    assert base_mod.sha256_file(Path(fc_mod.__file__)) == EXPECTED_FC_SHA
    assert base_mod.sha256_file(Path(add_mod.__file__)) == EXPECTED_ADD_SHA


def decide_transfer_reading(
    task_vs_unt_ci_lo: float,
    task_vs_ctrl_ci_lo: float,
) -> str:
    """Locked Item 3 (~06:05 PT) reading on all items, 97.5% paired CI."""
    if task_vs_unt_ci_lo > 0.0 and task_vs_ctrl_ci_lo > 0.0:
        return "TRANSFERS"
    if task_vs_unt_ci_lo > 0.0:
        return "CONTROL_LEVEL"
    return "NO_TRANSFER"


def decide_lolo_reading(
    held_lift: float,
    held_ci_lo: float,
    all_layout_lift: float,
) -> str:
    """Locked Item 5 (~06:05 PT) reading per fold: CARRIES if 97.5% CI > 0 AND lift >= 0.5 * all_layout_lift."""
    if held_ci_lo > 0.0 and all_layout_lift > 0.0 and held_lift >= 0.5 * all_layout_lift - 1e-12:
        return "CARRIES"
    if held_ci_lo > 0.0:
        return "PARTIAL_CARRY"
    return "NO_CARRY"


def _sample_entity_seq(rng: random.Random, k_stmts: int, k_ans: int, pool: tuple[str, ...]) -> tuple[list[str], str]:
    ents3 = rng.sample(pool, 3)
    q_ent, d1, d2 = ents3[0], ents3[1], ents3[2]
    for _ in range(500):
        arr: list[str | None] = [None] * k_stmts
        arr[k_ans] = q_ent
        k_stale = rng.randrange(0, k_ans - 1)
        arr[k_stale] = q_ent
        ok = True
        for t in range(k_ans + 1, k_stmts):
            opts = [e for e in (d1, d2) if e != arr[t - 1]]
            arr[t] = rng.choice(opts)
        for t in range(k_ans):
            if arr[t] is not None:
                if t > 0 and arr[t] == arr[t - 1]:
                    ok = False
                    break
                continue
            prev_e = arr[t - 1] if t > 0 else None
            next_e = arr[t + 1] if arr[t + 1] is not None else None
            epool = [d1, d2]
            if rng.random() < 0.15:
                epool.append(q_ent)
            opts = [e for e in epool if e != prev_e and e != next_e]
            if not opts:
                opts = [e for e in (d1, d2, q_ent) if e != prev_e and e != next_e]
            if not opts:
                ok = False
                break
            arr[t] = rng.choice(opts)
        if not ok or any(x is None for x in arr):
            continue
        fin = [str(x) for x in arr]
        if any(fin[t] == fin[t - 1] for t in range(1, k_stmts)):
            continue
        if set(fin) != {q_ent, d1, d2}:
            continue
        if sum(x == q_ent for x in fin) < 2 or fin[k_ans] != q_ent:
            continue
        if any(fin[t] == q_ent for t in range(k_ans + 1, k_stmts)):
            continue
        return fin, q_ent
    raise RuntimeError(f"Failed entity seq k={k_stmts} k_ans={k_ans}")


def render_new_layout_with_spans(
    layout: str,
    stmts: list[tuple[str, Any]],
    query_ent: str,
    rng: random.Random,
) -> tuple[str, list[dict[str, int]], tuple[int, int]]:
    parts: list[str] = []
    spans: list[dict[str, int]] = []
    cur = 0

    def emit(s: str) -> tuple[int, int]:
        nonlocal cur
        parts.append(s)
        st = cur
        cur += len(s)
        return st, cur

    if layout == "json_updates":
        for ent, val in stmts:
            emit('{"set": "')
            es = emit(ent)
            emit('", "value": ')
            vs = emit(str(val))
            emit("}\n")
            spans.append({"ent_s": es[0], "ent_e": es[1], "val_s": vs[0], "val_e": vs[1]})
        emit('{"get": "')
        qes = emit(query_ent)
        emit('", "value": ')
    elif layout == "yaml_lines":
        for ent, val in stmts:
            emit("- {key: ")
            es = emit(ent)
            emit(", val: ")
            vs = emit(str(val))
            emit("}\n")
            spans.append({"ent_s": es[0], "ent_e": es[1], "val_s": vs[0], "val_e": vs[1]})
        emit("# lookup\n")
        qes = emit(query_ent)
        emit(": ")
    elif layout == "c_typed_assign":
        seen: set[str] = set()
        for ent, val in stmts:
            if ent not in seen:
                emit("int ")
                seen.add(ent)
            es = emit(ent)
            emit(" = ")
            vs = emit(str(val))
            emit(";\n")
            spans.append({"ent_s": es[0], "ent_e": es[1], "val_s": vs[0], "val_e": vs[1]})
        emit("assert(")
        qes = emit(query_ent)
        emit(" == ")
    elif layout == "py_func_distractors":
        n_d = rng.choice([2, 3])
        d_lines = rng.sample(PY_DISTRACTOR_LINES, n_d)
        d_slots = sorted(rng.sample(range(len(stmts)), n_d))
        d_map = {sl: dl for sl, dl in zip(d_slots, d_lines)}
        emit("def run():\n")
        for idx, (ent, val) in enumerate(stmts):
            emit("    ")
            es = emit(ent)
            emit(" = ")
            vs = emit(str(val))
            emit("\n")
            spans.append({"ent_s": es[0], "ent_e": es[1], "val_s": vs[0], "val_e": vs[1]})
            if idx in d_map:
                emit(f"    {d_map[idx]}\n")
        emit("    return ")
        qes = emit(query_ent)
        emit("\nassert run() == ")
    else:
        raise ValueError(f"Unknown new layout: {layout}")

    prompt = "".join(parts)
    for (ent, val), sp in zip(stmts, spans):
        assert prompt[sp["ent_s"]:sp["ent_e"]] == ent
        assert prompt[sp["val_s"]:sp["val_e"]] == str(val)
    assert prompt[qes[0]:qes[1]] == query_ent
    return prompt, spans, qes


def generate_two_digit_dataset(seed: int = SEED_3B_TWO_DIGIT, n_per_cell: int = N_PER_CELL_STD) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    iid = 0
    for layout in base_mod.LAYOUTS:
        for is_recent in (False, True):
            for c_idx in range(n_per_cell):
                k_stmts = (5, 6, 7)[c_idx % 3]
                lag = 0 if is_recent else ((1, 2)[c_idx % 2] if k_stmts == 5 else (1, 2, 3)[c_idx % 3])
                k_ans = k_stmts - 1 - lag
                seq_ents, q_ent = _sample_entity_seq(rng, k_stmts, k_ans, base_mod.ENTITY_POOL)
                vals = [str(v) for v in rng.sample(range(10, 100), k_stmts)]
                stmts = list(zip(seq_ents, vals))
                prompt, spans, qes = base_mod.render_item_with_spans(layout, stmts, q_ent)
                stale_idxs = [t for t in range(k_ans) if seq_ents[t] == q_ent]
                items.append({
                    "item_id": iid, "family": "two_digit", "layout": layout,
                    "is_recent": bool(is_recent), "k_stmts": k_stmts, "lag": lag, "k_ans": k_ans,
                    "stale_stmt_idxs": stale_idxs, "query_ent": q_ent,
                    "ans_str": vals[k_ans], "rec_str": vals[-1],
                    "stale_strs": [vals[t] for t in stale_idxs], "all_strs": vals,
                    "stmts": stmts, "prompt": prompt, "spans": spans, "q_ent_span": qes,
                    "leading_space_target": False,
                })
                iid += 1
    return items


def generate_word_dataset(
    seed: int = SEED_3B_WORDS,
    n_per_cell: int = N_PER_CELL_STD,
    strip_trailing_space: bool = True,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    iid = 0
    w2_set = set(WORDS_2TOK)
    for layout in base_mod.LAYOUTS:
        for is_recent in (False, True):
            for c_idx in range(n_per_cell):
                k_stmts = (5, 6, 7)[c_idx % 3]
                lag = 0 if is_recent else ((1, 2)[c_idx % 2] if k_stmts == 5 else (1, 2, 3)[c_idx % 3])
                k_ans = k_stmts - 1 - lag
                seq_ents, q_ent = _sample_entity_seq(rng, k_stmts, k_ans, base_mod.ENTITY_POOL)
                vals = rng.sample(WORD_POOL, k_stmts)
                stmts = list(zip(seq_ents, vals))
                prompt, spans, qes = base_mod.render_item_with_spans(layout, stmts, q_ent)
                if strip_trailing_space:
                    assert prompt.endswith(" ")
                    prompt = prompt[:-1]
                stale_idxs = [t for t in range(k_ans) if seq_ents[t] == q_ent]
                items.append({
                    "item_id": iid, "family": "words", "layout": layout,
                    "is_recent": bool(is_recent), "k_stmts": k_stmts, "lag": lag, "k_ans": k_ans,
                    "stale_stmt_idxs": stale_idxs, "query_ent": q_ent,
                    "ans_str": vals[k_ans], "rec_str": vals[-1],
                    "ans_is_2tok": bool(vals[k_ans] in w2_set),
                    "stale_strs": [vals[t] for t in stale_idxs], "all_strs": vals,
                    "stmts": stmts, "prompt": prompt, "spans": spans, "q_ent_span": qes,
                    "leading_space_target": bool(strip_trailing_space),
                })
                iid += 1
    return items


def generate_new_layouts_dataset(seed: int = SEED_3C_NEW_LAYOUTS, n_per_cell: int = N_PER_CELL_STD) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    iid = 0
    for layout in NEW_LAYOUTS:
        for is_recent in (False, True):
            for c_idx in range(n_per_cell):
                k_stmts = (5, 6, 7)[c_idx % 3]
                lag = 0 if is_recent else ((1, 2)[c_idx % 2] if k_stmts == 5 else (1, 2, 3)[c_idx % 3])
                k_ans = k_stmts - 1 - lag
                seq_ents, q_ent = _sample_entity_seq(rng, k_stmts, k_ans, base_mod.ENTITY_POOL)
                vals = [str(v) for v in rng.sample(range(1, 10), k_stmts)]
                stmts = list(zip(seq_ents, vals))
                prompt, spans, qes = render_new_layout_with_spans(layout, stmts, q_ent, rng)
                stale_idxs = [t for t in range(k_ans) if seq_ents[t] == q_ent]
                items.append({
                    "item_id": iid, "family": "new_layouts", "layout": layout,
                    "is_recent": bool(is_recent), "k_stmts": k_stmts, "lag": lag, "k_ans": k_ans,
                    "stale_stmt_idxs": stale_idxs, "query_ent": q_ent,
                    "ans_str": vals[k_ans], "rec_str": vals[-1],
                    "stale_strs": [vals[t] for t in stale_idxs], "all_strs": vals,
                    "stmts": stmts, "prompt": prompt, "spans": spans, "q_ent_span": qes,
                    "leading_space_target": False,
                })
                iid += 1
    return items


def generate_python_trace_dataset(
    seed: int,
    n_per_cond: int = N_PER_COND_TRACE,
    two_digit: bool = False,
) -> list[dict[str, Any]]:
    """Short runnable Python (5-12 lines, re-assignments, no arithmetic), ending in print(x)\\n# Output: ."""
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    iid = 0
    lo, hi = (10, 100) if two_digit else (1, 10)
    fam = "pytrace_2d" if two_digit else "pytrace_1d"
    for is_recent in (False, True):
        for c_idx in range(n_per_cond):
            k_stmts = (4, 5, 6, 7)[c_idx % 4]
            if is_recent:
                lag = 0
            else:
                if k_stmts == 4:
                    lag = 1
                elif k_stmts == 5:
                    lag = (1, 2)[c_idx % 2]
                else:
                    lag = (1, 2, 3)[c_idx % 3]
            k_ans = k_stmts - 1 - lag
            assert k_ans >= 2
            seq_ents, q_ent = _sample_entity_seq(rng, k_stmts, k_ans, PY_TRACE_VARS)
            vals = [str(v) for v in rng.sample(range(lo, hi), k_stmts)]
            stmts = list(zip(seq_ents, vals))
            # Total Python lines (assignments + harmless non-numeric lines + print(x)) in [5, 12]
            max_noise = min(4, 12 - k_stmts - 1)
            n_noise = rng.randint(0, max_noise)
            noise_lines = rng.sample(PY_DISTRACTOR_LINES, n_noise) if n_noise > 0 else []
            noise_slots = sorted(rng.sample(range(k_stmts), n_noise)) if n_noise > 0 else []
            nmap = {sl: nl for sl, nl in zip(noise_slots, noise_lines)}

            parts: list[str] = []
            spans: list[dict[str, int]] = []
            cur = 0

            def emit(s: str) -> tuple[int, int]:
                nonlocal cur
                parts.append(s)
                st = cur
                cur += len(s)
                return st, cur

            for idx, (ent, val) in enumerate(stmts):
                es = emit(ent)
                emit(" = ")
                vs = emit(val)
                emit("\n")
                spans.append({"ent_s": es[0], "ent_e": es[1], "val_s": vs[0], "val_e": vs[1]})
                if idx in nmap:
                    emit(f"{nmap[idx]}\n")
            emit("print(")
            qes = emit(q_ent)
            emit(")\n")
            code_body = "".join(parts)
            n_lines = len(code_body.strip().splitlines())
            assert 5 <= n_lines <= 12, f"Expected 5..12 lines, got {n_lines}"
            emit("# Output: ")
            prompt = "".join(parts)

            # Pure-Python state check
            env_sim: dict[str, str] = {}
            for ent, val in stmts:
                env_sim[ent] = val
            assert env_sim[q_ent] == vals[k_ans]
            stale_idxs = [t for t in range(k_ans) if seq_ents[t] == q_ent]
            items.append({
                "item_id": iid, "family": fam, "layout": fam,
                "is_recent": bool(is_recent), "k_stmts": k_stmts, "n_lines": n_lines,
                "n_noise": n_noise, "lag": lag, "k_ans": k_ans,
                "stale_stmt_idxs": stale_idxs, "query_ent": q_ent,
                "ans_str": vals[k_ans], "rec_str": vals[-1],
                "stale_strs": [vals[t] for t in stale_idxs], "all_strs": vals,
                "stmts": stmts, "prompt": prompt, "code_body": code_body,
                "spans": spans, "q_ent_span": qes, "leading_space_target": False,
            })
            iid += 1
    return items


def generate_python_trace_inc_dataset(
    seed: int = SEED_3D_PYTRACE_INC,
    n_per_cell: int = N_PER_CELL_INC,
) -> list[dict[str, Any]]:
    """Descriptive 3d extra: runnable Python with a single `x = x + 1` increment after the latest assignment."""
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    iid = 0
    for width_tag, lo, hi in [("inc_1d", 1, 9), ("inc_2d", 10, 99)]:
        for is_recent in (False, True):
            for c_idx in range(n_per_cell):
                k_stmts = (4, 5, 6)[c_idx % 3]
                lag = 0 if is_recent else (1 if k_stmts == 4 else (1, 2)[c_idx % 2])
                k_ans = k_stmts - 1 - lag
                seq_ents, q_ent = _sample_entity_seq(rng, k_stmts, k_ans, PY_TRACE_VARS)
                # Ensure ans_base + 1 never collides with any stale value for clean diagnostics
                while True:
                    vals_i = rng.sample(range(lo, hi), k_stmts)
                    base_v = vals_i[k_ans]
                    stale_vi = [vals_i[t] for t in range(k_ans) if seq_ents[t] == q_ent]
                    if (base_v + 1) not in stale_vi and all((sv + 1) != (base_v + 1) for sv in stale_vi):
                        break
                vals = [str(v) for v in vals_i]
                stmts = list(zip(seq_ents, vals))
                n_noise = rng.randint(0, min(2, 12 - k_stmts - 2))
                noise_lines = rng.sample(PY_DISTRACTOR_LINES, n_noise) if n_noise > 0 else []
                noise_slots = sorted(rng.sample(range(k_stmts), n_noise)) if n_noise > 0 else []
                nmap = {sl: nl for sl, nl in zip(noise_slots, noise_lines)}
                inc_after = rng.randint(k_ans, k_stmts - 1)

                parts: list[str] = []
                spans: list[dict[str, int]] = []
                cur = 0

                def emit(s: str) -> tuple[int, int]:
                    nonlocal cur
                    parts.append(s)
                    st = cur
                    cur += len(s)
                    return st, cur

                for idx, (ent, val) in enumerate(stmts):
                    es = emit(ent)
                    emit(" = ")
                    vs = emit(val)
                    emit("\n")
                    spans.append({"ent_s": es[0], "ent_e": es[1], "val_s": vs[0], "val_e": vs[1]})
                    if idx == inc_after:
                        emit(f"{q_ent} = {q_ent} + 1\n")
                    if idx in nmap:
                        emit(f"{nmap[idx]}\n")
                emit("print(")
                qes = emit(q_ent)
                emit(")\n")
                code_body = "".join(parts)
                n_lines = len(code_body.strip().splitlines())
                assert 5 <= n_lines <= 12
                emit("# Output: ")
                prompt = "".join(parts)

                stale_idxs = [t for t in range(k_ans) if seq_ents[t] == q_ent]
                first_v = vals_i[stale_idxs[0]]
                items.append({
                    "item_id": iid, "family": "pytrace_inc", "layout": width_tag,
                    "is_recent": bool(is_recent), "k_stmts": k_stmts, "n_lines": n_lines,
                    "lag": lag, "k_ans": k_ans, "inc_after": inc_after,
                    "stale_stmt_idxs": stale_idxs, "query_ent": q_ent,
                    "ans_str": str(base_v + 1), "base_latest_str": str(base_v),
                    "first_stale_str": str(first_v), "first_stale_plus1_str": str(first_v + 1),
                    "rec_str": vals[-1], "stale_strs": [vals[t] for t in stale_idxs],
                    "all_strs": vals, "stmts": stmts, "prompt": prompt, "code_body": code_body,
                    "spans": spans, "q_ent_span": qes, "leading_space_target": False,
                })
                iid += 1
    return items


def tokenize_generic_items(items: list[dict[str, Any]], tok: Any) -> list[dict[str, Any]]:
    """Locate exact token spans (first token & full token span) for every statement value via offset mapping."""
    out: list[dict[str, Any]] = []
    for it in items:
        prompt = it["prompt"]
        enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
        ids = list(enc["input_ids"])
        offs = [(int(a), int(b)) for a, b in enc["offset_mapping"]]
        n_tok = len(ids)

        val_tok_spans: list[list[int]] = []
        for (_ent, val), sp in zip(it["stmts"], it["spans"]):
            cs, ce = int(sp["val_s"]), int(sp["val_e"])
            hits = [ti for ti, (a, b) in enumerate(offs) if a < ce and b > cs]
            assert len(hits) >= 1, f"Empty span for {val!r} in {it['layout']}"
            dec = tok.decode([ids[h] for h in hits]).strip()
            assert dec == str(val), f"Decoded {dec!r} != {str(val)!r} in {it['layout']}"
            val_tok_spans.append(hits)

        k_ans = int(it["k_ans"])
        lat_span = val_tok_spans[k_ans]
        stl_spans = [val_tok_spans[k] for k in it["stale_stmt_idxs"]]
        tgt_text = (" " + str(it["ans_str"])) if it.get("leading_space_target") else str(it["ans_str"])
        tgt_ids = tok.encode(tgt_text, add_special_tokens=False)
        assert len(tgt_ids) >= 1
        # Verify exact BPE prefix match for clean target evaluation (when leading_space_target matches prompt ending)
        if it.get("check_prefix", True):
            full_ids = tok.encode(prompt + tgt_text, add_special_tokens=False)
            assert full_ids == ids + tgt_ids, f"Prefix mismatch on {it['layout']} tgt={tgt_text!r}"

        out.append({
            "item_id": it["item_id"],
            "layout": it["layout"],
            "is_recent": bool(it["is_recent"]),
            "ans_str": str(it["ans_str"]),
            "stale_strs": list(it["stale_strs"]),
            "tgt_ids": tgt_ids,
            "tgt_first_id": int(tgt_ids[0]),
            "input_ids": ids,
            "t_read": n_tok - 1,
            "pos_prev": int(lat_span[0]),
            "pos_prev_span": lat_span,
            "pos_stale_firsts": [int(s[0]) for s in stl_spans],
            "pos_stale_all": sorted({int(p) for s in stl_spans for p in s}),
            "ans_is_2tok": bool(it.get("ans_is_2tok", len(tgt_ids) >= 2)),
            "base_latest_str": it.get("base_latest_str"),
            "first_stale_str": it.get("first_stale_str"),
            "first_stale_plus1_str": it.get("first_stale_plus1_str"),
            "val_first_str": str(it["val_first"]) if "val_first" in it else None,
            "val_mid_str": str(it["val_mid"]) if "val_mid" in it else None,
        })
    return out


def extract_predicted_value(gen_text: str, kind: str) -> str:
    """Deterministic greedy completion parser (no LLM judge)."""
    s = gen_text.lstrip(" \t")
    if kind in ("digit1", "digit2", "int"):
        m = re.match(r"^(-?\d+)", s)
        return m.group(1) if m else s.split("\n", 1)[0].strip()
    if kind == "word":
        m = re.match(r"^([A-Za-z]+)", s)
        return m.group(1).lower() if m else s.split("\n", 1)[0].strip().lower()
    # mbpp literal: first line stripped
    line = s.split("\n", 1)[0].strip()
    return line


def build_mbpp_output_items(mbpp_path: Path, tok: Any, max_tokens: int = 8) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Build local verified 3e MBPP OUTPUT prompts (zero download, isolated subprocess verify)."""
    rows = json.load(mbpp_path.open("r", encoding="utf-8"))
    counts = {"total_mbpp": len(rows), "assert_eq": 0, "literal_rhs": 0, "tok_le_max": 0, "exec_verified": 0}
    out: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as td:
        for r in rows:
            code = str(r.get("code", "")).strip()
            tlist = r.get("test_list", [])
            if not code or not tlist:
                continue
            tl = str(tlist[0]).strip()
            try:
                mod = ast.parse(tl)
                st = mod.body[0]
                if not (isinstance(st, ast.Assert) and isinstance(st.test, ast.Compare) and len(st.test.ops) == 1 and isinstance(st.test.ops[0], ast.Eq)):
                    continue
                counts["assert_eq"] += 1
                rhs = st.test.comparators[0]
                val = ast.literal_eval(rhs)
                counts["literal_rhs"] += 1
                exp_str = str(val).strip()
                if "\n" in exp_str or len(exp_str) == 0:
                    continue
                if len(tok.encode(exp_str, add_special_tokens=False)) > max_tokens:
                    continue
                counts["tok_le_max"] += 1
                lhs_src = ast.get_source_segment(tl, st.test.left)
                if not lhs_src:
                    continue
                imps = "\n".join(str(x).strip() for x in r.get("test_imports", []) if str(x).strip())
                prog = (imps + "\n" if imps else "") + code + f"\nprint({lhs_src})\n"
                fp = Path(td) / f"t_{r['task_id']}.py"
                fp.write_text(prog, encoding="utf-8")
                res = subprocess.run(
                    [sys.executable, "-I", str(fp)],
                    capture_output=True, text=True, timeout=2.0,
                )
                if res.returncode != 0:
                    continue
                got_out = res.stdout.strip()
                if got_out != exp_str:
                    continue
                counts["exec_verified"] += 1
                prompt = prog + "# Output: "
                out.append({
                    "task_id": int(r["task_id"]),
                    "prompt": prompt,
                    "expected_str": exp_str,
                    "expected_val": val,
                    "expected_n_tok": len(tok.encode(exp_str, add_special_tokens=False)),
                })
            except Exception:
                continue
    return out, counts


def verify_all_37_datasets_disjoint() -> dict[str, Any]:
    prior = add_mod.verify_all_28_datasets_disjoint()
    seen: dict[str, set[str]] = {}
    for nm, meta in prior.items():
        if nm == "which_old_value_wins_3assign":
            its = add_mod.generate_three_assign_dataset(int(meta["seed"]), int(meta["n_per_cell"]))
        else:
            its = base_mod.generate_lookup_dataset(int(meta["seed"]), int(meta["n_per_cell"]))
        seen[nm] = {it["prompt"] for it in its}

    new_specs = [
        ("transfer_3a_three_assign", SEED_3A_THREE_ASSIGN, add_mod.generate_three_assign_dataset(SEED_3A_THREE_ASSIGN, N_PER_CELL_STD)),
        ("transfer_3b_two_digit", SEED_3B_TWO_DIGIT, generate_two_digit_dataset(SEED_3B_TWO_DIGIT, N_PER_CELL_STD)),
        ("transfer_3b_words", SEED_3B_WORDS, generate_word_dataset(SEED_3B_WORDS, N_PER_CELL_STD, True)),
        ("transfer_3c_new_layouts", SEED_3C_NEW_LAYOUTS, generate_new_layouts_dataset(SEED_3C_NEW_LAYOUTS, N_PER_CELL_STD)),
        ("transfer_3d_pytrace_1d", SEED_3D_PYTRACE_1D, generate_python_trace_dataset(SEED_3D_PYTRACE_1D, N_PER_COND_TRACE, False)),
        ("transfer_3d_pytrace_2d", SEED_3D_PYTRACE_2D, generate_python_trace_dataset(SEED_3D_PYTRACE_2D, N_PER_COND_TRACE, True)),
        ("transfer_3d_pytrace_inc", SEED_3D_PYTRACE_INC, generate_python_trace_inc_dataset(SEED_3D_PYTRACE_INC, N_PER_CELL_INC)),
        ("lolo_5_train_pool", SEED_5_LOLO_TRAIN, base_mod.generate_lookup_dataset(SEED_5_LOLO_TRAIN, N_PER_CELL_LOLO_TR)),
        ("lolo_5_test", SEED_5_LOLO_TEST, base_mod.generate_lookup_dataset(SEED_5_LOLO_TEST, N_PER_CELL_STD)),
    ]
    out = dict(prior)
    for nm, sd, its in new_specs:
        ps = {it["prompt"] for it in its}
        assert len(ps) == len(its), f"Internal duplicate prompt in {nm}: {len(ps)} vs {len(its)}"
        for pn, prev in seen.items():
            ov = len(ps.intersection(prev))
            assert ov == 0, f"Overlap ({ov}) between {nm} and {pn}"
        seen[nm] = ps
        out[nm] = {"seed": sd, "n": len(its), "prompts_sha256": cu_mod.prompts_sha256(its)}
    return out


def mode_self_test(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    t0 = time.time()
    verify_parent_shas()

    # Check pools disjoint (case-insensitive)
    ent_lo = {e.lower() for e in base_mod.ENTITY_POOL}
    assert ent_lo.isdisjoint({w.lower() for w in WORD_POOL})
    assert ent_lo.isdisjoint({v.lower() for v in PY_TRACE_VARS})
    assert len(set(WORD_POOL)) == 36 and len(WORDS_1TOK) == 29 and len(WORDS_2TOK) == 7
    assert len(set(PY_TRACE_VARS)) == 24

    # Reading logic tests
    assert decide_transfer_reading(0.05, 0.02) == "TRANSFERS"
    assert decide_transfer_reading(0.05, -0.01) == "CONTROL_LEVEL"
    assert decide_transfer_reading(0.05, 0.0) == "CONTROL_LEVEL"
    assert decide_transfer_reading(-0.01, 0.02) == "NO_TRANSFER"
    assert decide_transfer_reading(0.0, 0.05) == "NO_TRANSFER"
    assert decide_lolo_reading(0.40, 0.30, 0.70) == "CARRIES"
    assert decide_lolo_reading(0.35, 0.20, 0.70) == "CARRIES"
    assert decide_lolo_reading(0.20, 0.10, 0.70) == "PARTIAL_CARRY"
    assert decide_lolo_reading(0.05, -0.02, 0.70) == "NO_CARRY"

    # AST syntax verify all py_func_distractors & pytrace datasets
    nl = generate_new_layouts_dataset(SEED_3C_NEW_LAYOUTS, N_PER_CELL_STD)
    for it in nl:
        if it["layout"] == "py_func_distractors":
            ast.parse(it["prompt"] + it["ans_str"] + "\n")
    for its_t in [
        generate_python_trace_dataset(SEED_3D_PYTRACE_1D, N_PER_COND_TRACE, False),
        generate_python_trace_dataset(SEED_3D_PYTRACE_2D, N_PER_COND_TRACE, True),
        generate_python_trace_inc_dataset(SEED_3D_PYTRACE_INC, N_PER_CELL_INC),
    ]:
        for it in its_t:
            ast.parse(it["code_body"])

    # Tokenizer span + prefix parity on all transfer sets
    tok = AutoTokenizer.from_pretrained(base_mod.MODEL_ID, local_files_only=True)
    for nm, its in [
        ("3b_2d", generate_two_digit_dataset(SEED_3B_TWO_DIGIT, N_PER_CELL_STD)),
        ("3b_w", generate_word_dataset(SEED_3B_WORDS, N_PER_CELL_STD, True)),
        ("3c", nl),
        ("3d_1d", generate_python_trace_dataset(SEED_3D_PYTRACE_1D, N_PER_COND_TRACE, False)),
        ("3d_2d", generate_python_trace_dataset(SEED_3D_PYTRACE_2D, N_PER_COND_TRACE, True)),
        ("3d_inc", generate_python_trace_inc_dataset(SEED_3D_PYTRACE_INC, N_PER_CELL_INC)),
    ]:
        ti = tokenize_generic_items(its, tok)
        assert len(ti) == len(its), nm

    # Disjointness across all 37 datasets
    ds = verify_all_37_datasets_disjoint()
    assert len(ds) == 37

    mb_items, mb_counts = build_mbpp_output_items(Path(args.mbpp_json), tok, max_tokens=8)
    print(json.dumps({
        "status": "SELF_TEST_PASS",
        "script_sha256": base_mod.sha256_file(Path(__file__)),
        "datasets_disjoint": len(ds),
        "total_prompts_disjoint": sum(int(v["n"]) for v in ds.values()),
        "mbpp_3e_counts": mb_counts,
        "new_digests": {
            k: {"seed": ds[k]["seed"], "n": ds[k]["n"], "sha12": ds[k]["prompts_sha256"][:12]}
            for k in (
                "transfer_3a_three_assign", "transfer_3b_two_digit", "transfer_3b_words",
                "transfer_3c_new_layouts", "transfer_3d_pytrace_1d", "transfer_3d_pytrace_2d",
                "transfer_3d_pytrace_inc", "lolo_5_train_pool", "lolo_5_test",
            )
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }), flush=True)


def eval_generic_transfer_arm(
    model: Any,
    tok: Any,
    tok_items: list[dict[str, Any]],
    kind: str,
    max_new: int,
    pad_id: int,
    device: Any,
    batch_size: int = 16,
    capture_attn: bool = True,
) -> dict[str, Any]:
    """Greedy generation (exact match + stale match) + exact 1st-token top1 + eager 4-head attn on newest value."""
    import torch

    n = len(tok_items)
    exact_hits = np.zeros(n, dtype=np.float64)
    first_hits = np.zeros(n, dtype=np.float64)
    stale_exact = np.zeros(n, dtype=np.float64)
    extra_base_lat = np.zeros(n, dtype=np.float64)
    extra_first_stl = np.zeros(n, dtype=np.float64)
    extra_first_stl_p1 = np.zeros(n, dtype=np.float64)
    extra_mid_stl = np.zeros(n, dtype=np.float64)

    order = sorted(range(n), key=lambda i: len(tok_items[i]["input_ids"]))

    if max_new == 1:
        # Fast exact 1-step forward (no generate overhead)
        with torch.inference_mode():
            for s0 in range(0, n, batch_size):
                ix = order[s0 : s0 + batch_size]
                bs_ = len(ix)
                ml = max(len(tok_items[g]["input_ids"]) for g in ix)
                inp = torch.full((bs_, ml), pad_id, dtype=torch.long, device=device)
                att = torch.zeros((bs_, ml), dtype=torch.long, device=device)
                tr_l = [int(tok_items[g]["t_read"]) for g in ix]
                for j, g in enumerate(ix):
                    ids = tok_items[g]["input_ids"]
                    inp[j, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                    att[j, : len(ids)] = 1
                lg = model(input_ids=inp, attention_mask=att, use_cache=False).logits
                t1 = lg[torch.arange(bs_, device=device), torch.tensor(tr_l, device=device), :].argmax(dim=-1).cpu().tolist()
                for j, g in enumerate(ix):
                    it = tok_items[g]
                    tid = int(t1[j])
                    pred = extract_predicted_value(tok.decode([tid], skip_special_tokens=True), kind)
                    first_hits[g] = 1.0 if tid == it["tgt_first_id"] else 0.0
                    exact_hits[g] = 1.0 if pred == it["ans_str"].lower() else 0.0
                    if pred in {s.lower() for s in it["stale_strs"]}:
                        stale_exact[g] = 1.0
                    if it["val_first_str"] is not None and pred == it["val_first_str"]:
                        extra_first_stl[g] = 1.0
                    if it["val_mid_str"] is not None and pred == it["val_mid_str"]:
                        extra_mid_stl[g] = 1.0
    else:
        # Left-padded exact greedy generate
        with torch.inference_mode():
            for s0 in range(0, n, batch_size):
                ix = order[s0 : s0 + batch_size]
                bs_ = len(ix)
                ml = max(len(tok_items[g]["input_ids"]) for g in ix)
                inp = torch.full((bs_, ml), pad_id, dtype=torch.long, device=device)
                att = torch.zeros((bs_, ml), dtype=torch.long, device=device)
                for j, g in enumerate(ix):
                    ids = tok_items[g]["input_ids"]
                    L = len(ids)
                    inp[j, ml - L :] = torch.tensor(ids, dtype=torch.long, device=device)
                    att[j, ml - L :] = 1
                gen = model.generate(
                    input_ids=inp, attention_mask=att,
                    max_new_tokens=max_new, do_sample=False,
                    pad_token_id=pad_id, eos_token_id=tok.eos_token_id,
                )
                for j, g in enumerate(ix):
                    it = tok_items[g]
                    new_ids = gen[j, ml:].cpu().tolist()
                    first_hits[g] = 1.0 if (len(new_ids) > 0 and int(new_ids[0]) == it["tgt_first_id"]) else 0.0
                    pred = extract_predicted_value(tok.decode(new_ids, skip_special_tokens=True), kind)
                    ans_lo = it["ans_str"].lower()
                    exact_hits[g] = 1.0 if pred == ans_lo else 0.0
                    if pred in {s.lower() for s in it["stale_strs"]}:
                        stale_exact[g] = 1.0
                    if it["base_latest_str"] is not None:
                        if pred == it["base_latest_str"]:
                            extra_base_lat[g] = 1.0
                        if pred == it["first_stale_str"]:
                            extra_first_stl[g] = 1.0
                        if pred == it["first_stale_plus1_str"]:
                            extra_first_stl_p1[g] = 1.0

    attn_arrs: dict[str, dict[str, np.ndarray]] = {}
    if capture_attn:
        for l, h in MON_HEADS:
            ht = f"L{l}H{h}"
            attn_arrs[ht] = {
                "lat_first": np.zeros(n, dtype=np.float64),
                "lat_span": np.zeros(n, dtype=np.float64),
                "stl_first": np.zeros(n, dtype=np.float64),
                "stl_span": np.zeros(n, dtype=np.float64),
                "tok0": np.zeros(n, dtype=np.float64),
            }
        orig_impl = model.config._attn_implementation
        model.config._attn_implementation = "eager"
        try:
            with torch.inference_mode():
                for s0 in range(0, n, batch_size):
                    ix = order[s0 : s0 + batch_size]
                    bs_ = len(ix)
                    ml = max(len(tok_items[g]["input_ids"]) for g in ix)
                    inp = torch.full((bs_, ml), pad_id, dtype=torch.long, device=device)
                    att = torch.zeros((bs_, ml), dtype=torch.long, device=device)
                    for j, g in enumerate(ix):
                        ids = tok_items[g]["input_ids"]
                        inp[j, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                        att[j, : len(ids)] = 1
                    attns = model(input_ids=inp, attention_mask=att, output_attentions=True, use_cache=False).attentions
                    for l, h in MON_HEADS:
                        ht = f"L{l}H{h}"
                        al = attns[l][:, h, :, :].float()
                        for j, g in enumerate(ix):
                            it = tok_items[g]
                            row = al[j, int(it["t_read"]), :].cpu().numpy()
                            attn_arrs[ht]["lat_first"][g] = float(row[int(it["pos_prev"])])
                            attn_arrs[ht]["lat_span"][g] = float(sum(row[int(p)] for p in it["pos_prev_span"]))
                            attn_arrs[ht]["stl_first"][g] = float(sum(row[int(p)] for p in it["pos_stale_firsts"]))
                            attn_arrs[ht]["stl_span"][g] = float(sum(row[int(p)] for p in it["pos_stale_all"]))
                            attn_arrs[ht]["tok0"][g] = float(row[0])
                    del attns
        finally:
            model.config._attn_implementation = orig_impl

    return {
        "exact": exact_hits,
        "first": first_hits,
        "stale": stale_exact,
        "base_lat": extra_base_lat,
        "first_stl": extra_first_stl,
        "first_stl_p1": extra_first_stl_p1,
        "mid_stl": extra_mid_stl,
        "attn": attn_arrs,
    }


def summarize_transfer_test(
    tname: str,
    tok_items: list[dict[str, Any]],
    per_arm_raw: dict[str, dict[str, Any]],
    seed_base: int,
    primary_metric: str = "exact",
    extra_slices: list[tuple[str, np.ndarray]] | None = None,
) -> dict[str, Any]:
    n = len(tok_items)
    layouts = sorted({it["layout"] for it in tok_items})
    slices: list[tuple[str, np.ndarray]] = [
        ("all", np.ones(n, dtype=bool)),
        ("not_recent", np.array([not it["is_recent"] for it in tok_items], dtype=bool)),
        ("most_recent", np.array([it["is_recent"] for it in tok_items], dtype=bool)),
    ]
    if len(layouts) > 1:
        for lay in layouts:
            slices.append((f"{lay}_all", np.array([it["layout"] == lay for it in tok_items], dtype=bool)))
            slices.append((f"{lay}_not_recent", np.array([it["layout"] == lay and not it["is_recent"] for it in tok_items], dtype=bool)))
    if extra_slices:
        slices.extend(extra_slices)

    def _pack_attn(ar: dict[str, Any], m: np.ndarray) -> dict[str, Any]:
        out_a = {}
        for ht, d in ar["attn"].items():
            out_a[ht] = {k: round(float(v[m].mean()), 5) for k, v in d.items()}
        return out_a

    def _contrast(a: np.ndarray, b: np.ndarray, sd: int) -> dict[str, Any]:
        return p3_mod.boot_ci_975(a - b, seed=sd)

    by_slice: dict[str, Any] = {}
    for si, (sn, m) in enumerate(slices):
        if int(m.sum()) == 0:
            continue
        unt_e = per_arm_raw["untouched_step0"]["exact"][m]
        unt_f = per_arm_raw["untouched_step0"]["first"][m]
        t_e_m = np.mean([per_arm_raw[f"TASK_s{s}"]["exact"][m] for s in (101, 102, 103)], axis=0)
        t_f_m = np.mean([per_arm_raw[f"TASK_s{s}"]["first"][m] for s in (101, 102, 103)], axis=0)
        c_e_m = np.mean([per_arm_raw[f"CONTROL_s{s}"]["exact"][m] for s in (101, 102, 103)], axis=0)
        c_f_m = np.mean([per_arm_raw[f"CONTROL_s{s}"]["first"][m] for s in (101, 102, 103)], axis=0)

        t_vs_u_e = _contrast(t_e_m, unt_e, seed_base + si * 100 + 1)
        t_vs_c_e = _contrast(t_e_m, c_e_m, seed_base + si * 100 + 2)
        c_vs_u_e = _contrast(c_e_m, unt_e, seed_base + si * 100 + 3)
        t_vs_u_f = _contrast(t_f_m, unt_f, seed_base + si * 100 + 4)
        t_vs_c_f = _contrast(t_f_m, c_f_m, seed_base + si * 100 + 5)

        aim_e = per_arm_raw["AIM_s101"]["exact"][m]
        aim_f = per_arm_raw["AIM_s101"]["first"][m]
        s2_e = per_arm_raw["S2_L19_KV2_s101"]["exact"][m]
        s2_f = per_arm_raw["S2_L19_KV2_s101"]["first"][m]

        arm_rates = {}
        for anm, ar in per_arm_raw.items():
            rec_a = {
                "exact": round(float(ar["exact"][m].mean()), 6),
                "first_tok": round(float(ar["first"][m].mean()), 6),
                "stale_exact": round(float(ar["stale"][m].mean()), 6),
            }
            if tname == "3a_three_assign":
                rec_a["first_assign"] = round(float(ar["first_stl"][m].mean()), 6)
                rec_a["mid_assign"] = round(float(ar["mid_stl"][m].mean()), 6)
            if tname == "3d_pytrace_inc":
                rec_a["copied_latest_no_inc"] = round(float(ar["base_lat"][m].mean()), 6)
                rec_a["copied_first_stale"] = round(float(ar["first_stl"][m].mean()), 6)
                rec_a["first_stale_plus1"] = round(float(ar["first_stl_p1"][m].mean()), 6)
            if sn in ("all", "not_recent") or sn.endswith("_not_recent"):
                rec_a["chooser_attn"] = _pack_attn(ar, m)
            arm_rates[anm] = rec_a

        aim_vs_u_e = _contrast(aim_e, unt_e, seed_base + si * 100 + 6)
        aim_vs_c_e = _contrast(aim_e, c_e_m, seed_base + si * 100 + 7)
        s2_vs_u_e = _contrast(s2_e, unt_e, seed_base + si * 100 + 8)
        s2_vs_c_e = _contrast(s2_e, c_e_m, seed_base + si * 100 + 9)

        by_slice[sn] = {
            "n": int(m.sum()),
            "untouched_exact": round(float(unt_e.mean()), 6),
            "task_3seed_exact": round(float(t_e_m.mean()), 6),
            "control_3seed_exact": round(float(c_e_m.mean()), 6),
            "aim_s101_exact": round(float(aim_e.mean()), 6),
            "s2_s101_exact": round(float(s2_e.mean()), 6),
            "untouched_first_tok": round(float(unt_f.mean()), 6),
            "task_3seed_first_tok": round(float(t_f_m.mean()), 6),
            "control_3seed_first_tok": round(float(c_f_m.mean()), 6),
            "aim_s101_first_tok": round(float(aim_f.mean()), 6),
            "s2_s101_first_tok": round(float(s2_f.mean()), 6),
            "task_minus_untouched_exact": t_vs_u_e,
            "task_minus_control_exact": t_vs_c_e,
            "control_minus_untouched_exact": c_vs_u_e,
            "task_minus_untouched_first_tok": t_vs_u_f,
            "task_minus_control_first_tok": t_vs_c_f,
            "aim_s101_minus_untouched_exact": aim_vs_u_e,
            "aim_s101_minus_control_exact": aim_vs_c_e,
            "s2_s101_minus_untouched_exact": s2_vs_u_e,
            "s2_s101_minus_control_exact": s2_vs_c_e,
            "reading_task_exact": decide_transfer_reading(t_vs_u_e["ci975_bonf"][0], t_vs_c_e["ci975_bonf"][0]),
            "reading_task_first_tok": decide_transfer_reading(t_vs_u_f["ci975_bonf"][0], t_vs_c_f["ci975_bonf"][0]),
            "reading_aim_s101_exact": decide_transfer_reading(aim_vs_u_e["ci975_bonf"][0], aim_vs_c_e["ci975_bonf"][0]),
            "reading_s2_s101_exact": decide_transfer_reading(s2_vs_u_e["ci975_bonf"][0], s2_vs_c_e["ci975_bonf"][0]),
            "per_arm": arm_rates,
        }

    all_s = by_slice["all"]
    rd_key = "reading_task_exact" if primary_metric == "exact" else "reading_task_first_tok"
    return {
        "n": n,
        "primary_verdict": all_s[rd_key],
        "aim_s101_verdict": all_s["reading_aim_s101_exact"],
        "s2_s101_verdict": all_s["reading_s2_s101_exact"],
        "by_slice": by_slice,
    }


def mode_transfer(args: argparse.Namespace) -> None:
    """Item 3 (~06:05 PT): TRANSFER 3a-3e on saved deltas (bf16, zero text stored)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    verify_parent_shas()
    t0 = time.time()
    device, dtype, env = cu_mod.setup_device_dtype("cuda:0", "bf16", args.cpu_threads)
    ckpt_dir = Path(args.ckpt_dir)
    tok = AutoTokenizer.from_pretrained(base_mod.MODEL_ID, local_files_only=args.local_files_only)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    # Build all datasets upfront
    raw_3a = add_mod.generate_three_assign_dataset(SEED_3A_THREE_ASSIGN, N_PER_CELL_STD)
    for it in raw_3a:
        it["ans_str"] = str(it["ans_val"])
        it["stale_strs"] = [str(x) for x in it["stale_vals"]]
        it["leading_space_target"] = False
    raw_3b_2d = generate_two_digit_dataset(SEED_3B_TWO_DIGIT, N_PER_CELL_STD)
    raw_3b_w = generate_word_dataset(SEED_3B_WORDS, N_PER_CELL_STD, strip_trailing_space=True)
    raw_3b_w_sp = generate_word_dataset(SEED_3B_WORDS, N_PER_CELL_STD, strip_trailing_space=False)
    for it in raw_3b_w_sp:
        it["check_prefix"] = False
    raw_3c = generate_new_layouts_dataset(SEED_3C_NEW_LAYOUTS, N_PER_CELL_STD)
    raw_3d_1d = generate_python_trace_dataset(SEED_3D_PYTRACE_1D, N_PER_COND_TRACE, two_digit=False)
    raw_3d_2d = generate_python_trace_dataset(SEED_3D_PYTRACE_2D, N_PER_COND_TRACE, two_digit=True)
    raw_3d_inc = generate_python_trace_inc_dataset(SEED_3D_PYTRACE_INC, N_PER_CELL_INC)

    mb_items, mb_counts = build_mbpp_output_items(Path(args.mbpp_json), tok, max_tokens=8)
    mb_tok_ids = [tok.encode(it["prompt"], add_special_tokens=False) for it in mb_items]

    specs = [
        ("3a_three_assign", raw_3a, tokenize_generic_items(raw_3a, tok), "digit1", 1, SEED_3A_THREE_ASSIGN, True, None),
        ("3b_i_two_digit", raw_3b_2d, tokenize_generic_items(raw_3b_2d, tok), "digit2", 4, SEED_3B_TWO_DIGIT, True, None),
        ("3b_ii_words", raw_3b_w, tokenize_generic_items(raw_3b_w, tok), "word", 5, SEED_3B_WORDS, True, "words_toklen"),
        ("3b_ii_words_trailspace_desc", raw_3b_w_sp, tokenize_generic_items(raw_3b_w_sp, tok), "word", 5, SEED_3B_WORDS, False, None),
        ("3c_new_layouts", raw_3c, tokenize_generic_items(raw_3c, tok), "digit1", 1, SEED_3C_NEW_LAYOUTS, True, None),
        ("3d_i_pytrace_1d", raw_3d_1d, tokenize_generic_items(raw_3d_1d, tok), "digit1", 4, SEED_3D_PYTRACE_1D, True, None),
        ("3d_ii_pytrace_2d", raw_3d_2d, tokenize_generic_items(raw_3d_2d, tok), "digit2", 5, SEED_3D_PYTRACE_2D, True, None),
        ("3d_inc_desc", raw_3d_inc, tokenize_generic_items(raw_3d_inc, tok), "int", 5, SEED_3D_PYTRACE_INC, True, None),
    ]

    model = AutoModelForCausalLM.from_pretrained(
        base_mod.MODEL_ID, dtype=dtype, attn_implementation="sdpa", local_files_only=args.local_files_only
    ).to(device)
    model.eval()
    base_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    arm_order = [
        "untouched_step0",
        "TASK_s101", "TASK_s102", "TASK_s103",
        "CONTROL_s101", "CONTROL_s102", "CONTROL_s103",
        "AIM_s101", "S2_L19_KV2_s101",
    ]
    delta_metas: dict[str, Any] = {}
    results_raw: dict[str, dict[str, dict[str, Any]]] = {sp[0]: {} for sp in specs}
    mb_hits_raw: dict[str, dict[str, np.ndarray]] = {}

    for anm in arm_order:
        ta = time.time()
        if anm == "untouched_step0":
            model.load_state_dict(base_sd_cpu, strict=True)
        else:
            dp = ckpt_dir / f"delta_{anm}.pt"
            assert dp.exists(), f"Missing {dp}"
            delta_metas[anm] = rt_mod.apply_saved_delta(model, base_sd_cpu, dp)

        for tname, _raw, tok_its, kind, mnew, _sd, cap_a, _ex in specs:
            results_raw[tname][anm] = eval_generic_transfer_arm(
                model, tok, tok_its, kind, mnew, pad_id, device,
                batch_size=args.batch_size, capture_attn=cap_a,
            )

        # 3e MBPP OUTPUT (descriptive)
        nm = len(mb_items)
        h_str = np.zeros(nm, dtype=np.float64)
        h_lit = np.zeros(nm, dtype=np.float64)
        mord = sorted(range(nm), key=lambda i: len(mb_tok_ids[i]))
        with torch.inference_mode():
            for s0 in range(0, nm, 8):
                ix = mord[s0 : s0 + 8]
                bs_ = len(ix)
                ml = max(len(mb_tok_ids[g]) for g in ix)
                inp = torch.full((bs_, ml), pad_id, dtype=torch.long, device=device)
                att = torch.zeros((bs_, ml), dtype=torch.long, device=device)
                for j, g in enumerate(ix):
                    ids = mb_tok_ids[g]
                    inp[j, ml - len(ids) :] = torch.tensor(ids, dtype=torch.long, device=device)
                    att[j, ml - len(ids) :] = 1
                gen = model.generate(
                    input_ids=inp, attention_mask=att,
                    max_new_tokens=16, do_sample=False,
                    pad_token_id=pad_id, eos_token_id=tok.eos_token_id,
                )
                for j, g in enumerate(ix):
                    pred = extract_predicted_value(tok.decode(gen[j, ml:], skip_special_tokens=True), "mbpp")
                    exp = mb_items[g]["expected_str"]
                    if pred == exp:
                        h_str[g] = 1.0
                        h_lit[g] = 1.0
                    else:
                        try:
                            if ast.literal_eval(pred) == mb_items[g]["expected_val"]:
                                h_lit[g] = 1.0
                        except Exception:
                            pass
        mb_hits_raw[anm] = {"exact_str": h_str, "literal_eq": h_lit}
        print(
            f"  [ARM {anm:<18}] "
            f"3a={results_raw['3a_three_assign'][anm]['exact'].mean():.4f} "
            f"3b2d={results_raw['3b_i_two_digit'][anm]['exact'].mean():.4f} "
            f"3bw={results_raw['3b_ii_words'][anm]['exact'].mean():.4f} "
            f"(sp={results_raw['3b_ii_words_trailspace_desc'][anm]['exact'].mean():.4f}) "
            f"3c={results_raw['3c_new_layouts'][anm]['exact'].mean():.4f} "
            f"3d1={results_raw['3d_i_pytrace_1d'][anm]['exact'].mean():.4f} "
            f"3d2={results_raw['3d_ii_pytrace_2d'][anm]['exact'].mean():.4f} "
            f"3di={results_raw['3d_inc_desc'][anm]['exact'].mean():.4f} "
            f"3e={h_str.mean():.4f} ({time.time()-ta:.1f}s)",
            flush=True,
        )

    tests_out: dict[str, Any] = {}
    for ti, (tname, raw_its, tok_its, _kind, _mnew, sd, _cap_a, ex_kind) in enumerate(specs):
        ex_sl = None
        if ex_kind == "words_toklen":
            ex_sl = [
                ("target_1tok", np.array([not it["ans_is_2tok"] for it in tok_its], dtype=bool)),
                ("target_2tok", np.array([it["ans_is_2tok"] for it in tok_its], dtype=bool)),
            ]
        sm = summarize_transfer_test(tname, tok_its, results_raw[tname], BOOT_SEED_TR + ti * 10000, extra_slices=ex_sl)
        sm["dataset"] = {"seed": sd, "n": len(raw_its), "prompts_sha256": cu_mod.prompts_sha256(raw_its)}
        tests_out[tname] = sm

    # 3e summary (descriptive)
    u_mb = mb_hits_raw["untouched_step0"]["exact_str"]
    t_mb = np.mean([mb_hits_raw[f"TASK_s{s}"]["exact_str"] for s in (101, 102, 103)], axis=0)
    c_mb = np.mean([mb_hits_raw[f"CONTROL_s{s}"]["exact_str"] for s in (101, 102, 103)], axis=0)
    mb_summary = {
        "n_verified": len(mb_items),
        "filter_counts": mb_counts,
        "per_arm": {
            anm: {
                "exact_str": round(float(mb_hits_raw[anm]["exact_str"].mean()), 6),
                "exact_str_count": int(mb_hits_raw[anm]["exact_str"].sum()),
                "literal_eq": round(float(mb_hits_raw[anm]["literal_eq"].mean()), 6),
                "literal_eq_count": int(mb_hits_raw[anm]["literal_eq"].sum()),
            }
            for anm in arm_order
        },
        "task_3seed_exact_str": round(float(t_mb.mean()), 6),
        "control_3seed_exact_str": round(float(c_mb.mean()), 6),
        "task_minus_untouched": p3_mod.boot_ci_975(t_mb - u_mb, seed=BOOT_SEED_TR + 91001),
        "task_minus_control": p3_mod.boot_ci_975(t_mb - c_mb, seed=BOOT_SEED_TR + 91002),
        "aim_s101_minus_untouched": p3_mod.boot_ci_975(mb_hits_raw["AIM_s101"]["exact_str"] - u_mb, seed=BOOT_SEED_TR + 91003),
        "s2_s101_minus_untouched": p3_mod.boot_ci_975(mb_hits_raw["S2_L19_KV2_s101"]["exact_str"] - u_mb, seed=BOOT_SEED_TR + 91004),
    }

    primary_tests = ["3a_three_assign", "3b_i_two_digit", "3b_ii_words", "3c_new_layouts", "3d_i_pytrace_1d", "3d_ii_pytrace_2d"]
    verdict_map = {k: tests_out[k]["primary_verdict"] for k in primary_tests}
    triggered_by = [k for k, v in verdict_map.items() if v in ("NO_TRANSFER", "CONTROL_LEVEL")]

    print("\n=== ITEM 3 TRANSFER VERDICTS (primary exact match, all items, 97.5% paired CI) ===", flush=True)
    for k in primary_tests:
        al = tests_out[k]["by_slice"]["all"]
        print(
            f"  {k:<20} {verdict_map[k]:<14} | unt={al['untouched_exact']:.4f} TASK={al['task_3seed_exact']:.4f} "
            f"CTRL={al['control_3seed_exact']:.4f} AIM={al['aim_s101_exact']:.4f} S2={al['s2_s101_exact']:.4f} | "
            f"T-U={al['task_minus_untouched_exact']['mean']:+.4f} {al['task_minus_untouched_exact']['ci975_bonf']} | "
            f"T-C={al['task_minus_control_exact']['mean']:+.4f} {al['task_minus_control_exact']['ci975_bonf']} | "
            f"1stTok={al['task_3seed_first_tok']:.4f}",
            flush=True,
        )
    print(f"  BROAD_RETRAIN_TRIGGERED={bool(triggered_by)} by={triggered_by}", flush=True)

    rep = {
        "status": "OK",
        "authority_ref": "Author Note 2026-12-06 ~06:05 PT, Item 3 (TRANSFER 3a-3e)",
        "zero_text_stored": True,
        "script_sha256": base_mod.sha256_file(Path(__file__)),
        "delta_metas": delta_metas,
        "primary_verdicts": verdict_map,
        "broad_retrain_triggered": bool(triggered_by),
        "broad_retrain_triggered_by": triggered_by,
        "tests": tests_out,
        "test_3e_mbpp_output_desc": mb_summary,
        "runtime_env": env,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    sha = cu_mod.check_privacy_and_write(rep, Path(args.out_json))
    print(f"[TRANSFER DONE] sha={sha[:12]} elapsed={rep['elapsed_sec']:.1f}s", flush=True)


def mode_same_output_on_code(args: argparse.Namespace) -> None:
    """Item 4 (~06:05 PT): byte-identical HE/MBPP greedy completions & 4-head attn shift vs lookup 20261227."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    verify_parent_shas()
    t0 = time.time()
    device, dtype, env = cu_mod.setup_device_dtype("cuda:0", "bf16", args.cpu_threads)
    ckpt_dir = Path(args.ckpt_dir)
    tok = AutoTokenizer.from_pretrained(base_mod.MODEL_ID, local_files_only=args.local_files_only)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    he_rows = json.load(Path(args.humaneval_json).open("r", encoding="utf-8"))
    mb_rows = json.load(Path(args.mbpp_json).open("r", encoding="utf-8"))
    he_prompts = [r["prompt"] for r in he_rows]
    mb_prompts = []
    for r in mb_rows:
        sig = ""
        for ln in str(r["code"]).splitlines():
            if ln.lstrip().startswith("def "):
                sig = ln
                break
        tests_str = "\n".join(r["test_list"][:1])
        mb_prompts.append(f'"""\n{r["prompt"]}\nExample test:\n{tests_str}\n"""\n{sig}\n')

    # Lookup prompts reference: FINAL CONFIRM 20261227 (N=1,280; plus py_nr 160 subset)
    lk_raw = base_mod.generate_lookup_dataset(seed=fc_mod.SEED_FINAL_CONFIRM, n_per_cell=fc_mod.N_PER_CELL_FC)
    lk_prompts = [it["prompt"] for it in lk_raw]
    lk_py_nr_mask = np.array([it["layout"] == "python_assign" and not it["is_recent"] for it in lk_raw], dtype=bool)

    he_ids = [tok.encode(p, add_special_tokens=False) for p in he_prompts]
    mb_ids = [tok.encode(p, add_special_tokens=False) for p in mb_prompts]
    lk_ids = [tok.encode(p, add_special_tokens=False) for p in lk_prompts]

    model = AutoModelForCausalLM.from_pretrained(
        base_mod.MODEL_ID, dtype=dtype, attn_implementation="sdpa", local_files_only=args.local_files_only
    ).to(device)
    model.eval()
    base_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    def _gen_hashes(prompts: list[str], batch_size: int = 16) -> tuple[list[str], list[str]]:
        orig_side = tok.padding_side
        tok.padding_side = "left"
        raw_h = [""] * len(prompts)
        tr_h = [""] * len(prompts)
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        try:
            with torch.inference_mode():
                for st in range(0, len(order), batch_size):
                    chunk = order[st : st + batch_size]
                    enc = tok([prompts[i] for i in chunk], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
                    in_len = enc["input_ids"].shape[1]
                    g = model.generate(
                        **enc, max_new_tokens=192, do_sample=False,
                        pad_token_id=pad_id, eos_token_id=tok.eos_token_id,
                    )
                    for bi, ci in enumerate(chunk):
                        txt = tok.decode(g[bi, in_len:], skip_special_tokens=True)
                        raw_h[ci] = hashlib.sha256(txt.encode("utf-8")).hexdigest()
                        comp = sync_mod._truncate_python_completion(txt)
                        tr_h[ci] = hashlib.sha256(comp.encode("utf-8")).hexdigest()
        finally:
            tok.padding_side = orig_side
        return raw_h, tr_h

    def _cap_final_tok_attn(id_seqs: list[list[int]], batch_size: int = 4) -> dict[str, list[np.ndarray]]:
        """Capture exact eager attention distribution at the final prompt token for S4 heads."""
        res = {f"L{l}H{h}": [None] * len(id_seqs) for l, h in S4_HEADS}
        order = sorted(range(len(id_seqs)), key=lambda i: len(id_seqs[i]))
        orig_impl = model.config._attn_implementation
        model.config._attn_implementation = "eager"
        try:
            with torch.inference_mode():
                for s0 in range(0, len(order), batch_size):
                    ix = order[s0 : s0 + batch_size]
                    bs_ = len(ix)
                    ml = max(len(id_seqs[g]) for g in ix)
                    inp = torch.full((bs_, ml), pad_id, dtype=torch.long, device=device)
                    att = torch.zeros((bs_, ml), dtype=torch.long, device=device)
                    for j, g in enumerate(ix):
                        L = len(id_seqs[g])
                        inp[j, :L] = torch.tensor(id_seqs[g], dtype=torch.long, device=device)
                        att[j, :L] = 1
                    attns = model(input_ids=inp, attention_mask=att, output_attentions=True, use_cache=False).attentions
                    for l, h in S4_HEADS:
                        ht = f"L{l}H{h}"
                        al = attns[l][:, h, :, :].float()
                        for j, g in enumerate(ix):
                            L = len(id_seqs[g])
                            res[ht][g] = al[j, L - 1, :L].cpu().numpy().astype(np.float32)
                    del attns
        finally:
            model.config._attn_implementation = orig_impl
        return res

    def _attn_diff_stats(ref_d: dict[str, list[np.ndarray]], arm_d: dict[str, list[np.ndarray]], idxs: list[int]) -> dict[str, Any]:
        per_h = {}
        for l, h in S4_HEADS:
            ht = f"L{l}H{h}"
            tvs, l1s, mxs, same_t1, dhs = [], [], [], [], []
            for g in idxs:
                p0 = ref_d[ht][g].astype(np.float64)
                p1 = arm_d[ht][g].astype(np.float64)
                l1 = float(np.abs(p1 - p0).sum())
                l1s.append(l1)
                tvs.append(0.5 * l1)
                mxs.append(float(np.abs(p1 - p0).max()))
                same_t1.append(1.0 if int(np.argmax(p1)) == int(np.argmax(p0)) else 0.0)
                t0_q = p0[1:] / max(1e-12, p0[1:].sum())
                t1_q = p1[1:] / max(1e-12, p1[1:].sum())
                h0 = float(-(t0_q[t0_q > 0] * np.log(t0_q[t0_q > 0])).sum())
                h1 = float(-(t1_q[t1_q > 0] * np.log(t1_q[t1_q > 0])).sum())
                dhs.append(h1 - h0)
            per_h[ht] = {
                "mean_tv": round(float(np.mean(tvs)), 5),
                "median_tv": round(float(np.median(tvs)), 5),
                "mean_l1": round(float(np.mean(l1s)), 5),
                "mean_max_abs": round(float(np.mean(mxs)), 5),
                "top1_pos_same_rate": round(float(np.mean(same_t1)), 5),
                "mean_dH_no0": round(float(np.mean(dhs)), 5),
            }
        mean4 = {
            k: round(float(np.mean([per_h[f"L{l}H{h}"][k] for l, h in S4_HEADS])), 5)
            for k in ("mean_tv", "mean_l1", "mean_max_abs", "top1_pos_same_rate", "mean_dH_no0")
        }
        return {"n": len(idxs), "mean_4heads": mean4, "per_head": per_h}

    arms = ["untouched_step0", "TASK_s101", "AIM_s101", "CONTROL_s101", "S2_L19_KV2_s101"]
    ref_he_r = ref_he_t = ref_mb_r = ref_mb_t = None
    ref_a_he = ref_a_mb = ref_a_lk = None
    out_arms: dict[str, Any] = {}
    he_all_ix = list(range(len(he_ids)))
    mb_all_ix = list(range(len(mb_ids)))
    lk_all_ix = list(range(len(lk_ids)))
    lk_py_ix = np.where(lk_py_nr_mask)[0].tolist()

    for anm in arms:
        ta = time.time()
        dm = None
        if anm == "untouched_step0":
            model.load_state_dict(base_sd_cpu, strict=True)
        else:
            dm = rt_mod.apply_saved_delta(model, base_sd_cpu, ckpt_dir / f"delta_{anm}.pt")
        he_r, he_t = _gen_hashes(he_prompts, batch_size=16)
        mb_r, mb_t = _gen_hashes(mb_prompts, batch_size=16)
        a_he = _cap_final_tok_attn(he_ids, batch_size=4)
        a_mb = _cap_final_tok_attn(mb_ids, batch_size=4)
        a_lk = _cap_final_tok_attn(lk_ids, batch_size=16)
        if anm == "untouched_step0":
            ref_he_r, ref_he_t, ref_mb_r, ref_mb_t = he_r, he_t, mb_r, mb_t
            ref_a_he, ref_a_mb, ref_a_lk = a_he, a_mb, a_lk
            print(f"  [REF untouched_step0] captured HE={len(he_ids)} MBPP={len(mb_ids)} LK={len(lk_ids)} ({time.time()-ta:.1f}s)", flush=True)
            continue

        he_sr = sum(a == b for a, b in zip(he_r, ref_he_r))
        he_st = sum(a == b for a, b in zip(he_t, ref_he_t))
        mb_sr = sum(a == b for a, b in zip(mb_r, ref_mb_r))
        mb_st = sum(a == b for a, b in zip(mb_t, ref_mb_t))
        s_he = _attn_diff_stats(ref_a_he, a_he, he_all_ix)
        s_mb = _attn_diff_stats(ref_a_mb, a_mb, mb_all_ix)
        s_lk = _attn_diff_stats(ref_a_lk, a_lk, lk_all_ix)
        s_lp = _attn_diff_stats(ref_a_lk, a_lk, lk_py_ix)
        out_arms[anm] = {
            "delta_meta": dm,
            "humaneval_byte_identical_raw": {"count": he_sr, "n": len(he_ids), "share": round(he_sr / len(he_ids), 6)},
            "humaneval_byte_identical_trunc": {"count": he_st, "n": len(he_ids), "share": round(he_st / len(he_ids), 6)},
            "mbpp_byte_identical_raw": {"count": mb_sr, "n": len(mb_ids), "share": round(mb_sr / len(mb_ids), 6)},
            "mbpp_byte_identical_trunc": {"count": mb_st, "n": len(mb_ids), "share": round(mb_st / len(mb_ids), 6)},
            "attn_shift_humaneval": s_he,
            "attn_shift_mbpp": s_mb,
            "attn_shift_lookup_all_1280": s_lk,
            "attn_shift_lookup_py_nr_160": s_lp,
            "ratio_tv_he_over_lookup_all": round(s_he["mean_4heads"]["mean_tv"] / max(1e-9, s_lk["mean_4heads"]["mean_tv"]), 5),
            "ratio_tv_mbpp_over_lookup_all": round(s_mb["mean_4heads"]["mean_tv"] / max(1e-9, s_lk["mean_4heads"]["mean_tv"]), 5),
        }
        print(
            f"  [SAME {anm:<16}] HE raw={he_sr}/{len(he_ids)} ({he_sr/len(he_ids):.3f}) trunc={he_st}/{len(he_ids)} ({he_st/len(he_ids):.3f}) | "
            f"MBPP raw={mb_sr}/{len(mb_ids)} ({mb_sr/len(mb_ids):.3f}) trunc={mb_st}/{len(mb_ids)} ({mb_st/len(mb_ids):.3f}) | "
            f"TV(4h) HE={s_he['mean_4heads']['mean_tv']:.4f} MBPP={s_mb['mean_4heads']['mean_tv']:.4f} vs LK_all={s_lk['mean_4heads']['mean_tv']:.4f} LK_py={s_lp['mean_4heads']['mean_tv']:.4f} ({time.time()-ta:.1f}s)",
            flush=True,
        )

    rep = {
        "status": "OK",
        "authority_ref": "Author Note 2026-12-06 ~06:05 PT, Item 4 (SAME OUTPUT ON CODE, descriptive)",
        "zero_text_stored": True,
        "script_sha256": base_mod.sha256_file(Path(__file__)),
        "lookup_ref_seed": fc_mod.SEED_FINAL_CONFIRM,
        "s4_heads": [f"L{l}H{h}" for l, h in S4_HEADS],
        "prompt_len_stats": {
            "humaneval": {"n": len(he_ids), "max_tok": max(len(x) for x in he_ids), "mean_tok": round(float(np.mean([len(x) for x in he_ids])), 1)},
            "mbpp": {"n": len(mb_ids), "max_tok": max(len(x) for x in mb_ids), "mean_tok": round(float(np.mean([len(x) for x in mb_ids])), 1)},
            "lookup_20261227": {"n": len(lk_ids), "max_tok": max(len(x) for x in lk_ids), "mean_tok": round(float(np.mean([len(x) for x in lk_ids])), 1)},
        },
        "arms": out_arms,
        "runtime_env": env,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    sha = cu_mod.check_privacy_and_write(rep, Path(args.out_json))
    print(f"[SAME_OUTPUT_ON_CODE DONE] sha={sha[:12]} elapsed={rep['elapsed_sec']:.1f}s", flush=True)


def mode_lolo(args: argparse.Namespace) -> None:
    """Item 5 (~06:05 PT): LEAVE ONE LAYOUT OUT (4 folds x TASK/AIM [+ S2 sens], 500 steps, bf16)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    verify_parent_shas()
    t0 = time.time()
    device, dtype, env = cu_mod.setup_device_dtype("cuda:0", "bf16", args.cpu_threads)
    ckpt_dir = Path(args.ckpt_dir)
    lolo_dir = Path(args.lolo_ckpt_dir)
    lolo_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(base_mod.MODEL_ID, local_files_only=args.local_files_only)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    bench = rt_mod.load_eval_benchmarks(args)
    pack = rt_mod.load_frames_pack_ids(args.frames_pack)

    tr_raw = base_mod.generate_lookup_dataset(seed=SEED_5_LOLO_TRAIN, n_per_cell=N_PER_CELL_LOLO_TR)
    te_raw = base_mod.generate_lookup_dataset(seed=SEED_5_LOLO_TEST, n_per_cell=N_PER_CELL_STD)
    tr_dig = cu_mod.prompts_sha256(tr_raw)
    te_dig = cu_mod.prompts_sha256(te_raw)
    tr_tok, d_ids = base_mod.tokenize_and_locate(tr_raw, tok)
    te_tok, d_ids_te = base_mod.tokenize_and_locate(te_raw, tok)
    assert d_ids == d_ids_te
    cu_mod.enrich_tok_items(tr_tok)
    cu_mod.enrich_tok_items(te_tok)

    stu = AutoModelForCausalLM.from_pretrained(
        base_mod.MODEL_ID, dtype=dtype, attn_implementation="sdpa", local_files_only=args.local_files_only
    ).to(device)
    ref = AutoModelForCausalLM.from_pretrained(
        base_mod.MODEL_ID, dtype=dtype, attn_implementation="sdpa", local_files_only=args.local_files_only
    ).to(device)
    stu.eval(); ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    base_sd_cpu = {k: v.detach().cpu().clone() for k, v in stu.state_dict().items()}

    # Reference evaluations on LOLO test seed=20261241: untouched + all-layout TASK s101..103, AIM_s101, S2_L19_KV2_s101
    unt_ev, unt_h = rt_mod.eval_lookup_full(stu, te_tok, d_ids, pad_id, device, batch_size=args.batch_size, boot_seed=BOOT_SEED_LOLO, with_lens_and_aim=True)
    unt_w, _ = sync_mod._eval_wikitext2_nll(stu, tok, bench["wt2_lines"])
    unt_v, _ = sync_mod._eval_lm_nll_per_item(stu, tok, bench["vault_texts"])
    ref_hits: dict[str, np.ndarray] = {"untouched_step0": unt_h}
    for anm in ["TASK_s101", "TASK_s102", "TASK_s103", "AIM_s101", "S2_L19_KV2_s101"]:
        rt_mod.apply_saved_delta(stu, base_sd_cpu, ckpt_dir / f"delta_{anm}.pt")
        _ev, vh = rt_mod.eval_lookup_full(stu, te_tok, d_ids, pad_id, device, batch_size=args.batch_size, boot_seed=BOOT_SEED_LOLO + 10, with_lens_and_aim=False)
        ref_hits[anm] = vh
    task_all_mean_h = np.mean([ref_hits[f"TASK_s{s}"] for s in (101, 102, 103)], axis=0)

    def _lay_masks(lay: str) -> dict[str, np.ndarray]:
        return {
            "heldout_all_320": np.array([it["layout"] == lay for it in te_tok], dtype=bool),
            "heldout_nr_160": np.array([it["layout"] == lay and not it["is_recent"] for it in te_tok], dtype=bool),
            "heldout_mr_160": np.array([it["layout"] == lay and it["is_recent"] for it in te_tok], dtype=bool),
            "seen3_all_960": np.array([it["layout"] != lay for it in te_tok], dtype=bool),
            "all_1280": np.ones(len(te_tok), dtype=bool),
        }

    ref_by_layout = {}
    for lay in base_mod.LAYOUTS:
        m = _lay_masks(lay)["heldout_all_320"]
        mnr = _lay_masks(lay)["heldout_nr_160"]
        ref_by_layout[lay] = {
            "all_320": {
                "untouched": round(float(unt_h[m].mean()), 6),
                "TASK_3seed_mean": round(float(task_all_mean_h[m].mean()), 6),
                "TASK_s101": round(float(ref_hits["TASK_s101"][m].mean()), 6),
                "AIM_s101": round(float(ref_hits["AIM_s101"][m].mean()), 6),
                "S2_L19_KV2_s101": round(float(ref_hits["S2_L19_KV2_s101"][m].mean()), 6),
            },
            "nr_160": {
                "untouched": round(float(unt_h[mnr].mean()), 6),
                "TASK_3seed_mean": round(float(task_all_mean_h[mnr].mean()), 6),
                "AIM_s101": round(float(ref_hits["AIM_s101"][mnr].mean()), 6),
                "S2_L19_KV2_s101": round(float(ref_hits["S2_L19_KV2_s101"][mnr].mean()), 6),
            },
        }
    print(f"[LOLO BASE seed={SEED_5_LOLO_TEST}] wt2={unt_w:.5f} vault={unt_v:.5f} | refs={ {l: ref_by_layout[l]['all_320']['untouched'] for l in base_mod.LAYOUTS} }", flush=True)

    folds_out: dict[str, Any] = {}
    arm_cfgs = [
        ("TASK", S4_HEADS, "TASK", LR_TASK_LOCKED, task_all_mean_h, False),
        ("AIM", S4_HEADS, "AIM", LR_AIM_LOCKED, ref_hits["AIM_s101"], False),
        ("S2_L19_KV2_sens", S2_HEADS, "TASK", LR_TASK_LOCKED, ref_hits["S2_L19_KV2_s101"], True),
    ]

    for fi, held_lay in enumerate(base_mod.LAYOUTS):
        fold_tr = [it for it in tr_tok if it["layout"] != held_lay]
        assert len(fold_tr) == 3 * 2 * N_PER_CELL_LOLO_TR
        assert all(it["layout"] != held_lay for it in fold_tr)
        masks = _lay_masks(held_lay)
        folds_out[held_lay] = {}

        for ci, (tag, heads, lkind, lr, all_ref_h, is_sens) in enumerate(arm_cfgs):
            t_arm = time.time()
            key = f"lolo_drop_{held_lay}_{tag}_s101"
            dp = lolo_dir / f"delta_{key}.pt"
            tmeta = rt_mod.train_one_arm(
                stu=stu, ref=ref, init_sd_cpu=base_sd_cpu,
                train_tok_items=fold_tr, digit_id_list=d_ids,
                pack=pack, pad_id=pad_id, device=device,
                heads=heads, loss_kind=lkind, lr=lr,
                steps=LOLO_STEPS, warmup=LOLO_WARMUP,
                seed=101 + fi * 10 + ci,
                base_tag="step0", save_delta_path=dp,
                verify_aim_parity=(fi == 0 and lkind == "AIM"),
            )
            ev, vh = rt_mod.eval_lookup_full(
                stu, te_tok, d_ids, pad_id, device, batch_size=args.batch_size,
                base_hits=unt_h, boot_seed=BOOT_SEED_LOLO + fi * 1000 + ci * 100,
                with_lens_and_aim=True,
            )
            w_f, _ = sync_mod._eval_wikitext2_nll(stu, tok, bench["wt2_lines"])
            v_f, _ = sync_mod._eval_lm_nll_per_item(stu, tok, bench["vault_texts"])

            sl_stats = {}
            for sk, sm in masks.items():
                db = p3_mod.boot_ci_975(vh[sm] - unt_h[sm], seed=BOOT_SEED_LOLO + fi * 1000 + ci * 100 + hash(sk) % 97)
                all_lift = float((all_ref_h[sm] - unt_h[sm]).mean())
                ratio = round(db["mean"] / all_lift, 4) if all_lift > 1e-9 else None
                sl_stats[sk] = {
                    "n": int(sm.sum()),
                    "untouched": round(float(unt_h[sm].mean()), 6),
                    "fold_rate": round(float(vh[sm].mean()), 6),
                    "all_layout_ref": round(float(all_ref_h[sm].mean()), 6),
                    "all_layout_lift": round(all_lift, 6),
                    "delta_vs_untouched": db,
                    "lift_ratio_vs_all_layout": ratio,
                    "reading": decide_lolo_reading(db["mean"], db["ci975_bonf"][0], all_lift),
                }

            ca_held = ev["chooser_attention"][f"{held_lay}_not_recent"]
            h_all = sl_stats["heldout_all_320"]
            h_nr = sl_stats["heldout_nr_160"]
            folds_out[held_lay][tag] = {
                "is_sensitivity": is_sens,
                "train_n": len(fold_tr),
                "lr": lr,
                "loss_kind": lkind,
                "heads": [f"L{l}H{h}" for l, h in heads],
                "merge_audit": tmeta["merge_audit"],
                "wt2_nll_bf16": round(float(w_f), 6),
                "vault_nll_bf16": round(float(v_f), 6),
                "delta_wt2": round(float(w_f - unt_w), 6),
                "delta_vault": round(float(v_f - unt_v), 6),
                "primary_reading_all_320": h_all["reading"],
                "nr_160_reading": h_nr["reading"],
                "fold_slices": sl_stats,
                "heldout_nr_chooser_attn": ca_held,
                "heldout_nr_shares_9d": ev["by_slice"][f"{held_lay}_not_recent"]["shares_9d"],
                "elapsed_sec": round(time.time() - t_arm, 2),
            }
            print(
                f"  [LOLO drop={held_lay:<14} {tag:<15}] {h_all['reading']:<13} | "
                f"held320={h_all['fold_rate']:.4f} (unt={h_all['untouched']:.4f}, allref={h_all['all_layout_ref']:.4f}, "
                f"d={h_all['delta_vs_untouched']['mean']:+.4f} {h_all['delta_vs_untouched']['ci975_bonf']}, ratio={h_all['lift_ratio_vs_all_layout']}) | "
                f"nr160={h_nr['fold_rate']:.4f} ({h_nr['reading']}) | seen3={sl_stats['seen3_all_960']['fold_rate']:.4f} | "
                f"H5={ca_held['L19H5']['p_latest']:.2f}/{ca_held['L19H5']['p_stale']:.2f} "
                f"H14={ca_held['L20H14']['p_latest']:.2f}/{ca_held['L20H14']['p_stale']:.2f} | "
                f"dW={w_f-unt_w:+.5f} dV={v_f-unt_v:+.5f} ({time.time()-t_arm:.1f}s)",
                flush=True,
            )

    summary_matrix = {
        lay: {tag: folds_out[lay][tag]["primary_reading_all_320"] for tag in ("TASK", "AIM", "S2_L19_KV2_sens")}
        for lay in base_mod.LAYOUTS
    }
    rep = {
        "status": "OK",
        "authority_ref": "Author Note 2026-12-06 ~06:05 PT, Item 5 (LEAVE ONE LAYOUT OUT, 4 folds x TASK/AIM + S2 sens)",
        "zero_text_stored": True,
        "script_sha256": base_mod.sha256_file(Path(__file__)),
        "datasets": {
            "train_pool": {"seed": SEED_5_LOLO_TRAIN, "n_total": len(tr_raw), "n_per_fold": 3 * 2 * N_PER_CELL_LOLO_TR, "prompts_sha256": tr_dig},
            "test": {"seed": SEED_5_LOLO_TEST, "n": len(te_raw), "n_per_heldout_layout": 320, "prompts_sha256": te_dig},
        },
        "untouched_nll_bf16": {"wt2": round(float(unt_w), 6), "vault": round(float(unt_v), 6)},
        "ref_by_layout": ref_by_layout,
        "summary_matrix_all_320": summary_matrix,
        "folds": folds_out,
        "runtime_env": env,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    sha = cu_mod.check_privacy_and_write(rep, Path(args.out_json))
    print(f"[LOLO DONE] matrix={summary_matrix} | sha={sha[:12]} elapsed={rep['elapsed_sec']:.1f}s", flush=True)


def main() -> None:
    warnings.filterwarnings("ignore", message=".*copying from a non-meta parameter.*")
    ap = argparse.ArgumentParser(description="Items 3 (TRANSFER), 4 (SAME OUTPUT ON CODE), & 5 (LOLO)")
    ap.add_argument("--mode", choices=("self_test", "transfer", "same_code", "lolo"), required=True)
    ap.add_argument("--cpu-threads", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--ckpt-dir", type=str, default="")
    ap.add_argument("--lolo-ckpt-dir", type=str, default="")
    ap.add_argument("--frames-pack", type=str, default="/tmp/livesync_dreamer/data/live_sync_frames_pack.npz")
    ap.add_argument("--wikitext2-json", type=str, default="/tmp/livesync_dreamer/data/wikitext2_raw_test.json")
    ap.add_argument("--vault-jsonl", type=str, default="/tmp/livesync_dreamer/data/fresh_code_vault_1000.jsonl")
    ap.add_argument("--humaneval-json", type=str, default="/tmp/livesync_dreamer/data/humaneval_164.json")
    ap.add_argument("--mbpp-json", type=str, default="/tmp/livesync_dreamer/data/sanitized-mbpp.json")
    ap.add_argument("--out-json", type=str, default="")
    ap.add_argument("--local-files-only", action="store_true")
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test(args)
    elif args.mode == "transfer":
        mode_transfer(args)
    elif args.mode == "same_code":
        mode_same_output_on_code(args)
    elif args.mode == "lolo":
        mode_lolo(args)


if __name__ == "__main__":
    main()
