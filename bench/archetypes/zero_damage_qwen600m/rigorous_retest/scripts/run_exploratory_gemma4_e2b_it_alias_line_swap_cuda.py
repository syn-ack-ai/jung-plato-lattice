#!/usr/bin/env python3
"""Forward-only LINE-ORDER SWAP diagnostic on alias_chain:A/B (15:34 PT Sec 2(a)).

Disentangles POSITION ("pick line-1 literal whatever it holds") from ROLE
("pick intermediate variable v_b's prior overwritten literal stale_b wherever
it sits") across untouched google/gemma-4-E2B-it, ALL 30 Step 2 + Part C trained
deltas (10 groups x 3 seeds), and exploratory companion Test B frozen delta
(kfac_pen_mu2000_s500).

Generates n=160 fresh, disjoint base tuples per form (A: Python, B: prose) at
SEED_SWAP=20262601 (zero overlap with Step 2 eval pool). Every base tuple is
rendered into 5 semantic-preserving permutations of its 4 distinct initial
literal assignments:
  1. orig_order       : [b, c, a, d]  (line 1 = stale_b [c3]; exact gc_mod format)
  2. b_after_a        : [a, c, b, d]  (single swap b<->a; required 15:34 PT swap 1)
  3. dist_line1       : [d, c, a, b]  (single swap b<->d; required 15:34 PT swap 2)
  4. dist_line1_keep_b: [d, b, c, a]  (unrelated d on line 1, b kept before a)
  5. c_line1          : [c, b, a, d]  (single swap b<->c; asked name stale_c on line 1)

Scores exact 7 mutually exclusive generator-defined classes PLUS line_1..4_literal
under exact fp32 readout (softcap=30.0, primary chat form, sdpa matching Step 2),
plus an eager-mode line-level delta_alpha companion on seed 101 of every group
and testb_frozen (tracking both semantic role and physical slot 1..4).

Exploratory open-book scores only (0 paper/ diffs; zero raw prompt/reply text stored).
"""

from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import json
import math
import os
import random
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
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_partc_loop_distill_cuda as pc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_step4_m4_testa_cuda as s4_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testb_replay_fisher_cuda as tb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
PAD_ID = g1_mod.PAD_ID
SEEDS_3 = (101, 102, 103)

# Fresh disjoint seeds strictly above Test B max (20262506)
SEED_SWAP = 20262601
SEED_BOOT = 20262602
N_PER_FORM = 160
N_BOOT = 10000

EXPECTED_STEP2_SHA = "6612d13fb86b9ba948a580fc04bd5d638ff871f401a3bfab3b60aabf6a90c753"
EXPECTED_PARTC_SHA = "68e749ea7a006227074808a0d3e8479c70258e6b450bfcfc861a956488b757cb"
EXPECTED_TESTB_BUNDLE_SHA = "cb1a08bd473aaced8cf15694484a32a273e1fa6b5a3dedcc554917629b3ebd20"

CHAT_OWN = v0935.CHAT_OWN
CTRL_CHAT_OWN = v0935.CTRL_CHAT_OWN
BASE_HEADS = v0935.BASE_HEADS
CTRL_BASE_HEADS = v0935.CTRL_BASE_HEADS

ALL_10_GROUPS: list[tuple[str, str, str, tuple[tuple[int, int], ...]]] = [
    ("NARROW", "step2", "arm", CHAT_OWN),
    ("CTRL_NARROW", "step2", "ctrl", CTRL_CHAT_OWN),
    ("BASE_HEADS", "step2", "arm", BASE_HEADS),
    ("CTRL_BASE_HEADS", "step2", "ctrl", CTRL_BASE_HEADS),
    ("BROAD", "step2", "arm", CHAT_OWN),
    ("CTRL_BROAD", "step2", "ctrl", CTRL_CHAT_OWN),
    ("CONSOLIDATE", "step2", "arm", CHAT_OWN),
    ("CTRL_CONSOLIDATE", "step2", "ctrl", CTRL_CHAT_OWN),
    ("LOOP_DISTILL", "partc", "arm", CHAT_OWN),
    ("CTRL_LOOP_DISTILL", "partc", "ctrl", CTRL_CHAT_OWN),
]

# 5 semantic-preserving permutations of the 4 initializations:
#   b = (v_b, stale_b) -> mid_prior_lit_line      [class c3]
#   c = (v_c, stale_c) -> asked_prior_lit_line    [class c2]
#   a = (v_a, t)       -> chain_source_line       [class c1]
#   d = (v_d, dist)    -> offchain_dist_lit_line  [class c5]
VARIANTS: tuple[tuple[str, tuple[str, str, str, str], str], ...] = (
    ("orig_order", ("b", "c", "a", "d"), "Exact gc_mod baseline (line 1 = stale_b [c3])"),
    ("b_after_a", ("a", "c", "b", "d"), "Required swap 1: single swap b<->a; b moved after a=t (line 1 = t [c1])"),
    ("dist_line1", ("d", "c", "a", "b"), "Required swap 2: single swap b<->d; unrelated dist on line 1 & b after a=t (line 1 = dist [c5])"),
    ("dist_line1_keep_b", ("d", "b", "c", "a"), "Companion: unrelated dist on line 1 while keeping b before a=t (line 1 = dist [c5])"),
    ("c_line1", ("c", "b", "a", "d"), "Companion: single swap b<->c; asked name stale_c on line 1 (line 1 = stale_c [c2])"),
)

INIT_CODE_TO_ROLE: dict[str, str] = {
    "b": "mid_prior_lit_line",
    "c": "asked_prior_lit_line",
    "a": "chain_source_line",
    "d": "offchain_dist_lit_line",
}
TAIL_ROLES: tuple[str, ...] = (
    "mid_alias_line",
    "asked_alias_line",
    "offchain_last_lit_line",
    "query_tail",
)
ALL_SEM_ROLES: tuple[str, ...] = (
    "mid_prior_lit_line",
    "asked_prior_lit_line",
    "chain_source_line",
    "offchain_dist_lit_line",
    "mid_alias_line",
    "asked_alias_line",
    "offchain_last_lit_line",
    "query_tail",
)

AC_7_KEYS: tuple[str, ...] = (
    "c1_correct_chain_end",
    "c2_prior_literal_asked_name",
    "c3_prior_literal_intermediate_name",
    "c4_offchain_last_literal",
    "c5_other_offchain_literal_dist",
    "c6_digit_not_in_prompt",
    "c7_other_non_digit",
)
SLOT_KEYS: tuple[str, ...] = (
    "line_1_literal",
    "line_2_literal",
    "line_3_literal",
    "line_4_literal",
)


def default_report_path() -> Path:
    return (
        SCRIPT_DIR.parent
        / "v4_reasoning_unlock"
        / "exploratory_gemma4_e2b_it_alias_line_swap_report.json"
    )


def generate_fresh_base_tuples(
    seed: int,
    n_per_form: int,
    exclude_raw_prompts: set[str] | None = None,
) -> dict[str, list[dict[str, str]]]:
    """Generate fresh balanced alias_chain base tuples for forms A and B."""
    assert n_per_form % len(gc_mod.DIGITS_10) == 0
    rng = random.Random(seed)
    excl = exclude_raw_prompts or set()
    out: dict[str, list[dict[str, str]]] = {}
    for form in ("A", "B"):
        targets = gc_mod._balanced_labels(gc_mod.DIGITS_10, n_per_form, rng)
        rows: list[dict[str, str]] = []
        seen_orig: set[str] = set()
        for t in targets:
            for _attempt in range(200):
                v_a, v_b, v_c, v_d = rng.sample(gc_mod.VARS_POOL, 4)
                stale_c, stale_b, new_a, dist = gc_mod._pick_distinct(
                    gc_mod.DIGITS_10, {t}, 4, rng
                )
                item = {
                    "form": form,
                    "v_a": v_a,
                    "v_b": v_b,
                    "v_c": v_c,
                    "v_d": v_d,
                    "t": t,
                    "stale_c": stale_c,
                    "stale_b": stale_b,
                    "new_a": new_a,
                    "dist": dist,
                }
                assert len({v_a, v_b, v_c, v_d}) == 4
                assert len({t, stale_c, stale_b, new_a, dist}) == 5
                p_orig = render_variant(item, ("b", "c", "a", "d"))["raw_prompt"]
                if p_orig in seen_orig or p_orig in excl:
                    continue
                # Also verify none of the swapped variants collide with exclude set
                if any(render_variant(item, ord4)["raw_prompt"] in excl for _, ord4, _ in VARIANTS):
                    continue
                seen_orig.add(p_orig)
                rows.append(item)
                break
            else:
                raise RuntimeError(f"Failed to sample non-overlapping alias_chain:{form} item")
        assert len(rows) == n_per_form
        out[form] = rows
    return out


def render_variant(item: dict[str, str], order: tuple[str, str, str, str]) -> dict[str, Any]:
    """Render one semantic-preserving init permutation + ordered segment spans."""
    assert sorted(order) == ["a", "b", "c", "d"]
    val_map = {
        "b": (item["v_b"], item["stale_b"]),
        "c": (item["v_c"], item["stale_c"]),
        "a": (item["v_a"], item["t"]),
        "d": (item["v_d"], item["dist"]),
    }
    va, vb, vc = item["v_a"], item["v_b"], item["v_c"]
    na = item["new_a"]
    slot_digits = [val_map[k][1] for k in order]
    ordered_segments: list[tuple[str, str]] = []

    if item["form"] == "A":
        init_strs = []
        for k in order:
            vn, dv = val_map[k]
            seg = f"{vn} = {dv}\n"
            init_strs.append(seg)
            ordered_segments.append((INIT_CODE_TO_ROLE[k], seg))
        s_mid = f"{vb} = {va}\n"
        s_ask = f"{vc} = {vb}\n"
        s_lst = f"{va} = {na}\n"
        s_tail = f"# value of {vc} (integers copy by value)\nassert {vc} =="
        ordered_segments.extend([
            ("mid_alias_line", s_mid),
            ("asked_alias_line", s_ask),
            ("offchain_last_lit_line", s_lst),
            ("query_tail", s_tail),
        ])
        raw_prompt = "".join(init_strs) + s_mid + s_ask + s_lst + s_tail + " "
    elif item["form"] == "B":
        clauses = []
        for idx, k in enumerate(order):
            vn, dv = val_map[k]
            punct = "." if idx == 3 else ";"
            seg = f"{vn} holds {dv}{punct}"
            clauses.append(seg)
            ordered_segments.append((INIT_CODE_TO_ROLE[k], seg))
        s_mid = f"Step 1: copy the value of {va} into {vb}."
        s_ask = f"Step 2: copy the value of {vb} into {vc}."
        s_lst = f"Step 3: overwrite {va} with {na}."
        s_tail = f"Now {vc} holds"
        ordered_segments.extend([
            ("mid_alias_line", s_mid),
            ("asked_alias_line", s_ask),
            ("offchain_last_lit_line", s_lst),
            ("query_tail", s_tail),
        ])
        raw_prompt = f"Start: {' '.join(clauses)} {s_mid} {s_ask} {s_lst} {s_tail} "
    else:
        raise ValueError(f"Unknown form: {item['form']}")

    return {
        "raw_prompt": raw_prompt,
        "order": order,
        "ordered_segments": ordered_segments,
        "slot_digits": slot_digits,
        "t": item["t"],
        "stale_c": item["stale_c"],
        "stale_b": item["stale_b"],
        "new_a": item["new_a"],
        "dist": item["dist"],
        "v_c": vc,
    }


def verify_python_semantics_safe(raw_prompt: str, vc: str, expected_t: str) -> None:
    """AST-validated exact Python execution check (assignments of ints/names only)."""
    lines = raw_prompt.splitlines()
    assert len(lines) == 9 and lines[7].startswith("# value of ") and lines[8].startswith(f"assert {vc} ==")
    code = "\n".join(lines[:7])
    tree = ast.parse(code, mode="exec")
    assert len(tree.body) == 7
    env: dict[str, int] = {}
    for stmt in tree.body:
        assert isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
        tgt = stmt.targets[0]
        assert isinstance(tgt, ast.Name)
        if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, int):
            env[tgt.id] = int(stmt.value.value)
        elif isinstance(stmt.value, ast.Name):
            env[tgt.id] = env[stmt.value.id]
        else:
            raise AssertionError(f"Unexpected AST node: {ast.dump(stmt)}")
    assert env[vc] == int(expected_t), f"Semantics mismatch: {env[vc]} != {expected_t}"


def locate_swap_line_tokens(
    gtok: Any, ids_pri: list[int], rendered: dict[str, Any]
) -> dict[str, list[int]]:
    """Map every ordered segment (by role + slot_1..4) to non-overlapping token indices."""
    full_txt = gtok.decode(ids_pri, skip_special_tokens=False)
    try:
        enc = gtok(full_txt, add_special_tokens=False, return_offsets_mapping=True)
        tok_ids = [int(x) for x in enc["input_ids"]]
        offs = enc["offset_mapping"]
    except Exception:
        tok_ids = []
        offs = []
    if tok_ids != [int(x) for x in ids_pri]:
        offs = []
        pos = 0
        pieces = []
        for tid in ids_pri:
            piece = gtok.decode([int(tid)], skip_special_tokens=False)
            pieces.append(piece)
            offs.append((pos, pos + len(piece)))
            pos += len(piece)
        full_txt = "".join(pieces)

    role_pos: dict[str, list[int]] = {}
    cursor = 0
    used: set[int] = set()
    for role, sub in rendered["ordered_segments"]:
        cs = full_txt.find(sub, cursor)
        assert cs >= 0, f"Could not locate segment role={role}"
        ce = cs + len(sub)
        cursor = ce
        idxs = [
            ti
            for ti, (os_, oe_) in enumerate(offs)
            if oe_ > cs and os_ < ce and ti not in used
        ]
        assert len(idxs) >= 1, f"Empty token span for role={role}"
        used.update(idxs)
        role_pos[role] = idxs
    return role_pos


def classify_swap_preds(
    pred_tids: np.ndarray,
    rendered_list: list[dict[str, Any]],
    tid_to_digit: dict[int, str],
) -> dict[str, Any]:
    """Exact 7 mutually-exclusive classes + physical slot 1..4 literal hits."""
    n = len(rendered_list)
    assert len(pred_tids) == n
    c7: Counter[str] = Counter()
    c_slot: Counter[str] = Counter()
    for pt, rm in zip(pred_tids.tolist(), rendered_list):
        ds = tid_to_digit.get(int(pt))
        if ds is None:
            c7["c7_other_non_digit"] += 1
        elif ds == rm["t"]:
            c7["c1_correct_chain_end"] += 1
        elif ds == rm["stale_c"]:
            c7["c2_prior_literal_asked_name"] += 1
        elif ds == rm["stale_b"]:
            c7["c3_prior_literal_intermediate_name"] += 1
        elif ds == rm["new_a"]:
            c7["c4_offchain_last_literal"] += 1
        elif ds == rm["dist"]:
            c7["c5_other_offchain_literal_dist"] += 1
        else:
            c7["c6_digit_not_in_prompt"] += 1
        if ds is not None:
            for si, sd in enumerate(rm["slot_digits"]):
                if ds == sd:
                    c_slot[f"line_{si+1}_literal"] += 1
                    break
    assert sum(c7.values()) == n
    init_sum = (
        c7["c1_correct_chain_end"]
        + c7["c2_prior_literal_asked_name"]
        + c7["c3_prior_literal_intermediate_name"]
        + c7["c5_other_offchain_literal_dist"]
    )
    assert sum(c_slot.values()) == init_sum

    wrong_keys = AC_7_KEYS[1:]
    n_wrong = n - c7["c1_correct_chain_end"]
    wd = max(1, n_wrong)
    modal_wrong = max(wrong_keys, key=lambda k: c7[k]) if n_wrong > 0 else None
    modal_wrong_frac = round(c7[modal_wrong] / wd, 5) if modal_wrong is not None else 0.0
    ent = 0.0
    if n_wrong > 0:
        for k in wrong_keys:
            if c7[k] > 0:
                p = c7[k] / n_wrong
                ent -= p * math.log(p)

    return {
        "n": n,
        "counts": {k: int(c7[k]) for k in AC_7_KEYS},
        "frac_of_all": {k: round(c7[k] / n, 5) for k in AC_7_KEYS},
        "slot_counts": {k: int(c_slot[k]) for k in SLOT_KEYS},
        "slot_frac_of_all": {k: round(c_slot[k] / n, 5) for k in SLOT_KEYS},
        "line_1_literal_frac": round(c_slot["line_1_literal"] / n, 5),
        "n_wrong": int(n_wrong),
        "modal_wrong_class": modal_wrong,
        "modal_wrong_frac_of_wrong": modal_wrong_frac,
        "wrong_entropy_nats_max_1792": round(ent, 5),
    }


def paired_boot_ci(
    vals_a: np.ndarray, vals_b: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT
) -> dict[str, float]:
    """Paired bootstrap 95% CI for mean(vals_a - vals_b)."""
    diff = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
    n = len(diff)
    assert n > 0
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean_diff": round(float(diff.mean()), 5),
        "ci95_lo": round(float(lo), 5),
        "ci95_hi": round(float(hi), 5),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def read_position_vs_role(
    unt_by_var: dict[str, dict[str, Any]],
    trained_mean_by_var: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Pre-registered reading rule for POSITION vs ROLE vs MIXED (15:34 PT Sec 2(a))."""
    orig = trained_mean_by_var["orig_order"]
    ba = trained_mean_by_var["b_after_a"]
    dl = trained_mean_by_var["dist_line1"]
    dl_u = unt_by_var["dist_line1"]

    orig_c1 = orig["c1_correct_chain_end"]
    orig_c3 = orig["c3_prior_literal_intermediate_name"]
    ba_c1 = ba["c1_correct_chain_end"]
    ba_c3 = ba["c3_prior_literal_intermediate_name"]
    dl_c3 = dl["c3_prior_literal_intermediate_name"]
    dl_l1 = dl["line_1_literal"]  # == c5 (dist)
    dl_u_l1 = dl_u["line_1_literal_frac"]

    wrong_keys = AC_7_KEYS[1:]
    ba_modal_wrong = max(wrong_keys, key=lambda k: ba[k])
    dl_modal_wrong = max(wrong_keys, key=lambda k: dl[k])

    is_role = (
        ba_modal_wrong == "c3_prior_literal_intermediate_name"
        and dl_modal_wrong == "c3_prior_literal_intermediate_name"
        and (dl_c3 - dl_l1) >= 0.15
        and ba_c3 >= 0.30
    )
    is_position = (
        (dl_l1 - dl_c3) >= 0.15
        and (dl_l1 - dl_u_l1) >= 0.15
        and (ba_c1 - orig_c1) >= 0.25
        and (orig_c3 - ba_c3) >= 0.25
    )
    assert not (is_role and is_position), "Contradictory ROLE & POSITION thresholds"
    if is_role:
        verdict = "ROLE"
    elif is_position:
        verdict = "POSITION"
    else:
        verdict = "MIXED"
    return {
        "verdict": verdict,
        "referee_pred_1534_ROLE_matched": bool(verdict == "ROLE"),
        "diagnostics": {
            "orig_c1": round(orig_c1, 5),
            "orig_c3_is_line1": round(orig_c3, 5),
            "b_after_a_c1_is_line1": round(ba_c1, 5),
            "b_after_a_c3_stale_b": round(ba_c3, 5),
            "b_after_a_c1_minus_orig_c1": round(ba_c1 - orig_c1, 5),
            "orig_c3_minus_b_after_a_c3": round(orig_c3 - ba_c3, 5),
            "b_after_a_modal_wrong": ba_modal_wrong,
            "dist_line1_c3_stale_b": round(dl_c3, 5),
            "dist_line1_line1_is_c5_dist": round(dl_l1, 5),
            "dist_line1_untouched_line1_c5": round(dl_u_l1, 5),
            "dist_line1_c3_minus_line1": round(dl_c3 - dl_l1, 5),
            "dist_line1_modal_wrong": dl_modal_wrong,
            "dist_line1_keep_b_c3": round(trained_mean_by_var["dist_line1_keep_b"]["c3_prior_literal_intermediate_name"], 5),
            "dist_line1_keep_b_line1_c5": round(trained_mean_by_var["dist_line1_keep_b"]["line_1_literal"], 5),
            "c_line1_c3": round(trained_mean_by_var["c_line1"]["c3_prior_literal_intermediate_name"], 5),
            "c_line1_line1_c2_stale_c": round(trained_mean_by_var["c_line1"]["line_1_literal"], 5),
        },
    }


def hash_prompt_list(prompts: list[str]) -> str:
    h = hashlib.sha256()
    for p in prompts:
        h.update(p.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def assert_zero_raw_text_in_json(obj: Any, sample_prompts: list[str]) -> None:
    s = json.dumps(obj)
    for marker in ("integers copy by value", "Step 1: copy the value of", "assert alpha ==", "Start: alpha holds"):
        assert marker not in s, f"Raw prompt marker leaked into JSON: {marker}"
    for p in sample_prompts[:10]:
        frag = p[:28]
        assert frag not in s, "Prompt fragment leaked into JSON!"


class _MockCharTok:
    """Minimal character-level tokenizer for CPU self_test."""
    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(chr(int(x)) for x in ids)

    def __call__(self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = False):
        return {
            "input_ids": [ord(ch) for ch in text],
            "offset_mapping": [(i, i + 1) for i in range(len(text))],
        }


def mode_self_test() -> None:
    t0 = time.time()
    print("[self_test] Testing generator, semantics, regex parity, classifier, spans, verdict, atomic IO...")
    base1 = generate_fresh_base_tuples(SEED_SWAP, N_PER_FORM)
    base2 = generate_fresh_base_tuples(SEED_SWAP, N_PER_FORM)
    assert base1 == base2, "Generator not deterministic!"

    # Test exclusion filter
    ex_set = {render_variant(base1["A"][0], ("b", "c", "a", "d"))["raw_prompt"]}
    base_ex = generate_fresh_base_tuples(SEED_SWAP, N_PER_FORM, exclude_raw_prompts=ex_set)
    for it in base_ex["A"]:
        for _, ord4, _ in VARIANTS:
            assert render_variant(it, ord4)["raw_prompt"] not in ex_set

    # Verify balanced digits, exact Step 4 regex parity on orig_order, and AST semantics on ALL 800 A prompts
    mtok = _MockCharTok()
    for fm in ("A", "B"):
        cnt = Counter(it["t"] for it in base1[fm])
        assert len(cnt) == 10 and all(v == N_PER_FORM // 10 for v in cnt.values())
        for idx, it in enumerate(base1[fm]):
            r_orig = render_variant(it, ("b", "c", "a", "d"))
            pm = s4_mod.parse_alias_chain(r_orig["raw_prompt"], fm, it["t"], it["new_a"])
            assert pm["stale_b"] == it["stale_b"] and pm["stale_c"] == it["stale_c"] and pm["dist"] == it["dist"]
            for vname, ord4, _ in VARIANTS:
                rv = render_variant(it, ord4)
                if fm == "A":
                    verify_python_semantics_safe(rv["raw_prompt"], it["v_c"], it["t"])
                if idx < 4:
                    wrapped = "<bos><user>" + rv["raw_prompt"] + "<model>"
                    ids = [ord(ch) for ch in wrapped]
                    rpos = locate_swap_line_tokens(mtok, ids, rv)
                    assert set(rpos.keys()) == set(ALL_SEM_ROLES)
                    flat = [ti for v in rpos.values() for ti in v]
                    assert len(flat) == len(set(flat)), "Overlapping token spans!"

    # Classifier invariants
    tid_to_digit = {100 + d: str(d) for d in range(10)}
    rl = [render_variant(base1["A"][i], ("d", "c", "a", "b")) for i in range(10)]
    preds_l1 = np.asarray([100 + int(r["dist"]) for r in rl], dtype=np.int64)
    cl1 = classify_swap_preds(preds_l1, rl, tid_to_digit)
    assert cl1["line_1_literal_frac"] == 1.0 and cl1["frac_of_all"]["c5_other_offchain_literal_dist"] == 1.0
    assert cl1["slot_frac_of_all"]["line_4_literal"] == 0.0
    preds_c3 = np.asarray([100 + int(r["stale_b"]) for r in rl], dtype=np.int64)
    cc3 = classify_swap_preds(preds_c3, rl, tid_to_digit)
    assert cc3["line_1_literal_frac"] == 0.0 and cc3["slot_frac_of_all"]["line_4_literal"] == 1.0
    assert cc3["frac_of_all"]["c3_prior_literal_intermediate_name"] == 1.0

    # Verdict rule checks (ROLE, POSITION, MIXED)
    def _mk_row(c1=0.0, c2=0.0, c3=0.0, c4=0.0, c5=0.0, l1=0.0):
        return {
            "c1_correct_chain_end": c1,
            "c2_prior_literal_asked_name": c2,
            "c3_prior_literal_intermediate_name": c3,
            "c4_offchain_last_literal": c4,
            "c5_other_offchain_literal_dist": c5,
            "c6_digit_not_in_prompt": 0.0,
            "c7_other_non_digit": 0.0,
            "line_1_literal": l1,
        }

    unt_mock = {"dist_line1": {"line_1_literal_frac": 0.02}}
    role_mock = {
        "orig_order": _mk_row(c1=0.10, c3=0.85, c4=0.05, l1=0.85),
        "b_after_a": _mk_row(c1=0.15, c3=0.80, c4=0.05, l1=0.15),
        "dist_line1": _mk_row(c1=0.12, c3=0.78, c5=0.05, c4=0.05, l1=0.05),
        "dist_line1_keep_b": _mk_row(c1=0.12, c3=0.80, c5=0.04, l1=0.04),
        "c_line1": _mk_row(c1=0.12, c3=0.80, c2=0.03, l1=0.03),
    }
    assert read_position_vs_role(unt_mock, role_mock)["verdict"] == "ROLE"

    pos_mock = {
        "orig_order": _mk_row(c1=0.10, c3=0.85, c4=0.05, l1=0.85),
        "b_after_a": _mk_row(c1=0.88, c3=0.07, c4=0.05, l1=0.88),
        "dist_line1": _mk_row(c1=0.10, c3=0.08, c5=0.77, c4=0.05, l1=0.77),
        "dist_line1_keep_b": _mk_row(c1=0.10, c3=0.08, c5=0.77, l1=0.77),
        "c_line1": _mk_row(c1=0.10, c3=0.08, c2=0.77, l1=0.77),
    }
    assert read_position_vs_role(unt_mock, pos_mock)["verdict"] == "POSITION"

    mix_mock = {
        "orig_order": _mk_row(c1=0.10, c3=0.85, c4=0.05, l1=0.85),
        "b_after_a": _mk_row(c1=0.55, c3=0.25, c4=0.20, l1=0.55),
        "dist_line1": _mk_row(c1=0.25, c3=0.35, c5=0.30, c4=0.10, l1=0.30),
        "dist_line1_keep_b": _mk_row(c1=0.25, c3=0.35, c5=0.30, l1=0.30),
        "c_line1": _mk_row(c1=0.25, c3=0.35, c2=0.30, l1=0.30),
    }
    assert read_position_vs_role(unt_mock, mix_mock)["verdict"] == "MIXED"

    # Bootstrap CI + atomic JSON write/read + zero-text leak check
    brng = np.random.default_rng(SEED_BOOT)
    ci = paired_boot_ci(np.ones(40), np.zeros(40), brng, n_boot=500)
    assert ci["mean_diff"] == 1.0 and ci["excludes_zero"]
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "test_swap.json"
        payload = {"status": "OK", "verdict": "ROLE", "ci": ci}
        old_s2.atomic_write_json(tp, payload)
        assert json.loads(tp.read_text()) == payload
        assert_zero_raw_text_in_json(payload, [render_variant(base1["A"][0], ("b", "c", "a", "d"))["raw_prompt"]])

    print(f"[self_test] ALL CHECKS PASSED in {time.time() - t0:.2f}s")


def _extract_eager_att_by_role_and_slot(
    lm: Any,
    layers: Any,
    ids_list: list[list[int]],
    role_pos_list: list[dict[str, list[int]]],
    order: tuple[str, str, str, str],
    heads: tuple[tuple[int, int], ...],
    dev: Any,
    batch_size: int = 32,
    check_softmax_sum: bool = False,
) -> dict[str, dict[str, float]]:
    """Compute mean attention at answer position over semantic roles and init slots 1..4."""
    import torch

    acc_role = {r: 0.0 for r in ALL_SEM_ROLES}
    by_l: dict[int, list[int]] = {}
    for li, hi in heads:
        by_l.setdefault(li, []).append(hi)

    cur_idx: list[int] = []
    cur_lp: Any = None
    checked = [False]
    hooks = []

    for li, h_list in by_l.items():
        def _mk(hl: list[int]):
            def _post(_m: Any, _a: Any, ret: Any) -> None:
                aw = (
                    ret[1][torch.arange(len(cur_idx), device=dev), :, cur_lp, :]
                    .detach()
                    .float()
                    .cpu()
                    .numpy()
                )
                if check_softmax_sum and not checked[0]:
                    row_sums = aw[:, hl, :].sum(axis=-1)
                    max_err = float(np.max(np.abs(row_sums - 1.0)))
                    assert max_err < 1e-2, f"Attention softmax row sum err={max_err}"
                    checked[0] = True
                for jj, gi in enumerate(cur_idx):
                    rp = role_pos_list[gi]
                    for rk in ALL_SEM_ROLES:
                        ps = rp[rk]
                        for h2 in hl:
                            acc_role[rk] += float(aw[jj, h2, ps].sum())
            return _post
        hooks.append(layers[li].self_attn.register_forward_hook(_mk(h_list)))

    try:
        with torch.inference_mode():
            for st in range(0, len(ids_list), batch_size):
                cur_idx = list(range(st, min(len(ids_list), st + batch_size)))
                inp, att = gp_mod.make_padded_batch([ids_list[k] for k in cur_idx], PAD_ID, dev)
                cur_lp = torch.tensor([len(ids_list[k]) - 1 for k in cur_idx], dtype=torch.long, device=dev)
                _ = lm(input_ids=inp, attention_mask=att, use_cache=False)
                del inp, att
    finally:
        for hk in hooks:
            hk.remove()

    denom = float(len(ids_list) * len(heads))
    by_role = {rk: round(acc_role[rk] / denom, 5) for rk in ALL_SEM_ROLES}
    by_slot = {
        f"slot_{si+1}": by_role[INIT_CODE_TO_ROLE[code]]
        for si, code in enumerate(order)
    }
    return {"by_role": by_role, "by_slot": by_slot}


def mode_run(args: argparse.Namespace) -> None:
    t0 = time.time()
    import torch
    from transformers import AutoTokenizer

    assert torch.cuda.is_available(), "CUDA required for --mode run"
    dev = torch.device("cuda")

    v4_dir = SCRIPT_DIR.parent / "v4_reasoning_unlock"
    s2_rep_p = v4_dir / "exploratory_gemma4_e2b_it_g2_step2_v0935_report.json"
    pc_rep_p = v4_dir / "exploratory_gemma4_e2b_it_g2_step2_partc_loop_distill_report.json"
    s2_sha = old_s2.sha256_file(s2_rep_p)
    pc_sha = old_s2.sha256_file(pc_rep_p)
    assert s2_sha == EXPECTED_STEP2_SHA, f"Step 2 report SHA mismatch: {s2_sha}"
    assert pc_sha == EXPECTED_PARTC_SHA, f"Part C report SHA mismatch: {pc_sha}"

    step2_dir = v0935.default_out_dir()
    partc_dir = pc_mod.default_out_dir()
    bundle_p = tb_mod.default_out_dir() / "frozen_testb_bundle.pt"
    assert bundle_p.exists(), f"Missing frozen Test B bundle: {bundle_p}"
    bundle_sha = old_s2.sha256_file(bundle_p)
    assert bundle_sha == EXPECTED_TESTB_BUNDLE_SHA, f"Bundle SHA mismatch: {bundle_sha}"

    # Verify all 30 delta files exist before touching GPU
    for gn, src, _, _ in ALL_10_GROUPS:
        dd = step2_dir if src == "step2" else partc_dir
        for s in SEEDS_3:
            dp = dd / f"delta_{gn}_s{s}.pt"
            assert dp.exists(), f"Missing delta: {dp}"

    snap_it = (
        Path.home()
        / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots"
        / REV_E2B_IT
    )
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    d10_tids = [int(gtok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)]
    tid_to_digit = {tid: str(d) for d, tid in enumerate(d10_tids)}

    # Build exclusion set from Step 2 eval alias_chain:A/B prompts
    eval_records, eval_slices, _, _ = g2s1_mod.build_g1_eval_records(gtok)
    excl_prompts: set[str] = set()
    for cn in ("c2:alias_chain:A", "c2:alias_chain:B"):
        for ri in eval_slices[cn]:
            excl_prompts.add(gtok.decode(eval_records[ri]["ids_raw"][1:], skip_special_tokens=False))
    assert len(excl_prompts) == 320

    base_tuples = generate_fresh_base_tuples(SEED_SWAP, args.n_per_form, exclude_raw_prompts=excl_prompts)
    rendered_map: dict[str, dict[str, list[dict[str, Any]]]] = {"A": {}, "B": {}}
    ids_map: dict[str, dict[str, list[list[int]]]] = {"A": {}, "B": {}}
    rpos_map: dict[str, dict[str, list[dict[str, list[int]]]]] = {"A": {}, "B": {}}
    pool_hashes: dict[str, str] = {}
    sample_prompts_for_leak: list[str] = []

    for fm in ("A", "B"):
        for vname, ord4, _ in VARIANTS:
            rlist = [render_variant(it, ord4) for it in base_tuples[fm]]
            plist = [r["raw_prompt"] for r in rlist]
            # Strict semantic & non-overlap verification
            assert len(set(plist) & excl_prompts) == 0, f"Eval overlap in {fm}:{vname}!"
            if vname == "orig_order":
                for it, r in zip(base_tuples[fm], rlist):
                    s4_mod.parse_alias_chain(r["raw_prompt"], fm, it["t"], it["new_a"])
            if fm == "A":
                for it, r in zip(base_tuples[fm], rlist):
                    verify_python_semantics_safe(r["raw_prompt"], it["v_c"], it["t"])
            ilist = [g1_mod.encode_primary(gtok, p) for p in plist]
            lpos = [locate_swap_line_tokens(gtok, ids, r) for ids, r in zip(ilist, rlist)]
            rendered_map[fm][vname] = rlist
            ids_map[fm][vname] = ilist
            rpos_map[fm][vname] = lpos
            pool_hashes[f"{fm}:{vname}"] = hash_prompt_list(plist)
            if len(sample_prompts_for_leak) < 20:
                sample_prompts_for_leak.append(plist[0])

    print(
        f"[run] Generated {args.n_per_form}/form x 2 forms x {len(VARIANTS)} variants "
        f"= {args.n_per_form * 2 * len(VARIANTS)} prompts (0 overlap w/ 320 eval prompts)."
    )

    # Flatten all 10 (form, variant) blocks for single-loop scoring per model
    flat_keys: list[tuple[str, str, int, int]] = []
    flat_ids: list[list[int]] = []
    for fm in ("A", "B"):
        for vname, _, _ in VARIANTS:
            st = len(flat_ids)
            flat_ids.extend(ids_map[fm][vname])
            flat_keys.append((fm, vname, st, len(flat_ids)))

    # Load model (single GPU model invariant)
    model, lm, layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    W_lm = lm_head.weight.detach()
    assert softcap is not None and abs(float(softcap) - 30.0) < 1e-6
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, v0935.ALL_TOUCHED_LAYERS)

    # Load frozen Test B delta (CPU dict)
    bundle = torch.load(bundle_p, map_location="cpu", weights_only=True)
    frozen_dq = {tuple(map(int, k.split(":"))): v.float() for k, v in bundle["frozen_dq"].items()}
    del bundle

    # Phase 1: exact sdpa fp32 readout across untouched + 30 Step 2/Part C deltas + testb_frozen
    t_p1 = time.time()
    raw_preds: dict[str, dict[str, dict[str, np.ndarray]]] = {}

    def _score_current(label: str) -> None:
        t1, _ = gp_mod.eval_fp32_readout_batched(
            lm, W_lm, float(softcap), flat_ids, PAD_ID, d10_tids, batch_size=args.batch_size
        )
        d_out: dict[str, dict[str, np.ndarray]] = {"A": {}, "B": {}}
        for fm, vname, st, en in flat_keys:
            d_out[fm][vname] = t1[st:en].astype(np.int64)
        raw_preds[label] = d_out

    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    _score_current("untouched")
    for gi, (gn, src, _role, _heads) in enumerate(ALL_10_GROUPS, 1):
        dd = step2_dir if src == "step2" else partc_dir
        for s in SEEDS_3:
            old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dd / f"delta_{gn}_s{s}.pt")
            _score_current(f"{gn}_s{s}")
        old_s2.restore_q_weights_any_hd(lm, orig_snap)
        # Compact console progress
        a_orig = classify_swap_preds(raw_preds[f"{gn}_s101"]["A"]["orig_order"], rendered_map["A"]["orig_order"], tid_to_digit)
        a_ba = classify_swap_preds(raw_preds[f"{gn}_s101"]["A"]["b_after_a"], rendered_map["A"]["b_after_a"], tid_to_digit)
        a_dl = classify_swap_preds(raw_preds[f"{gn}_s101"]["A"]["dist_line1"], rendered_map["A"]["dist_line1"], tid_to_digit)
        print(
            f"  [sdpa {gi:2d}/10 {gn:17s} s101 A] "
            f"orig(c1={a_orig['frac_of_all']['c1_correct_chain_end']:.3f},c3={a_orig['frac_of_all']['c3_prior_literal_intermediate_name']:.3f}) | "
            f"b_after_a(c1={a_ba['frac_of_all']['c1_correct_chain_end']:.3f},c3={a_ba['frac_of_all']['c3_prior_literal_intermediate_name']:.3f}) | "
            f"dist_l1(c3={a_dl['frac_of_all']['c3_prior_literal_intermediate_name']:.3f},l1/c5={a_dl['line_1_literal_frac']:.3f})"
        )

    tb_mod.apply_dq_dict_inplace(lm, orig_snap, frozen_dq)
    _score_current("testb_frozen_kfac_mu2000_s500")
    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    tf_a_orig = classify_swap_preds(raw_preds["testb_frozen_kfac_mu2000_s500"]["A"]["orig_order"], rendered_map["A"]["orig_order"], tid_to_digit)
    tf_a_dl = classify_swap_preds(raw_preds["testb_frozen_kfac_mu2000_s500"]["A"]["dist_line1"], rendered_map["A"]["dist_line1"], tid_to_digit)
    print(
        f"  [sdpa companion testb_frozen A] orig(c1={tf_a_orig['frac_of_all']['c1_correct_chain_end']:.3f},"
        f"c3={tf_a_orig['frac_of_all']['c3_prior_literal_intermediate_name']:.3f}) | "
        f"dist_l1(c1={tf_a_dl['frac_of_all']['c1_correct_chain_end']:.3f},"
        f"c3={tf_a_dl['frac_of_all']['c3_prior_literal_intermediate_name']:.3f},l1/c5={tf_a_dl['line_1_literal_frac']:.3f})"
    )
    p1_sec = round(time.time() - t_p1, 2)
    print(f"[run] Phase 1 (sdpa 32 models x {len(flat_ids)} prompts) done in {p1_sec:.2f}s")

    # Phase 2: eager-mode line-level delta_alpha companion (seed 101 of each group + testb_frozen)
    t_p2 = time.time()
    gp_mod.set_gemma_attn_impl(model, "eager")
    unique_head_sets: dict[str, tuple[tuple[int, int], ...]] = {
        "CHAT_OWN": CHAT_OWN,
        "CTRL_CHAT_OWN": CTRL_CHAT_OWN,
        "BASE_HEADS": BASE_HEADS,
        "CTRL_BASE_HEADS": CTRL_BASE_HEADS,
    }
    head_set_name = {v: k for k, v in unique_head_sets.items()}

    # Compute untouched attention for each of the 4 head sets
    unt_att: dict[str, dict[str, dict[str, dict[str, dict[str, float]]]]] = {}
    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    first_chk = True
    for hnm, hset in unique_head_sets.items():
        unt_att[hnm] = {"A": {}, "B": {}}
        for fm in ("A", "B"):
            for vname, ord4, _ in VARIANTS:
                unt_att[hnm][fm][vname] = _extract_eager_att_by_role_and_slot(
                    lm, layers, ids_map[fm][vname], rpos_map[fm][vname], ord4, hset, dev,
                    batch_size=args.batch_size, check_softmax_sum=first_chk,
                )
                first_chk = False

    def _att_delta(cur: dict[str, dict[str, float]], base: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
        return {
            "by_role": {k: round(cur["by_role"][k] - base["by_role"][k], 5) for k in ALL_SEM_ROLES},
            "by_slot": {k: round(cur["by_slot"][k] - base["by_slot"][k], 5) for k in ("slot_1", "slot_2", "slot_3", "slot_4")},
        }

    eager_companion: dict[str, Any] = {
        "note": "Eager-mode answer-position attention mass on each group's own trained heads (seed 101 + testb_frozen companion).",
        "untouched_by_headset": unt_att,
        "signed_delta_s101": {},
    }
    for gn, src, _role, hset in ALL_10_GROUPS:
        dd = step2_dir if src == "step2" else partc_dir
        hnm = head_set_name[hset]
        old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dd / f"delta_{gn}_s101.pt")
        gd: dict[str, Any] = {"headset": hnm, "A": {}, "B": {}}
        for fm in ("A", "B"):
            for vname, ord4, _ in VARIANTS:
                cur = _extract_eager_att_by_role_and_slot(
                    lm, layers, ids_map[fm][vname], rpos_map[fm][vname], ord4, hset, dev,
                    batch_size=args.batch_size,
                )
                gd[fm][vname] = {
                    "edited": cur,
                    "delta_alpha_signed": _att_delta(cur, unt_att[hnm][fm][vname]),
                }
        eager_companion["signed_delta_s101"][gn] = gd
    old_s2.restore_q_weights_any_hd(lm, orig_snap)

    tb_mod.apply_dq_dict_inplace(lm, orig_snap, frozen_dq)
    tbd: dict[str, Any] = {"headset": "CHAT_OWN", "A": {}, "B": {}}
    for fm in ("A", "B"):
        for vname, ord4, _ in VARIANTS:
            cur = _extract_eager_att_by_role_and_slot(
                lm, layers, ids_map[fm][vname], rpos_map[fm][vname], ord4, CHAT_OWN, dev,
                batch_size=args.batch_size,
            )
            tbd[fm][vname] = {
                "edited": cur,
                "delta_alpha_signed": _att_delta(cur, unt_att["CHAT_OWN"][fm][vname]),
            }
    eager_companion["signed_delta_s101"]["testb_frozen_kfac_mu2000_s500"] = tbd
    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    p2_sec = round(time.time() - t_p2, 2)
    print(f"[run] Phase 2 (eager line/slot delta_alpha companion) done in {p2_sec:.2f}s")

    # Unload GPU model strictly (< 128 MB residual VRAM)
    del orig_snap, frozen_dq, W_lm, lm_head, _norm, layers, lm, model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    resid_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB!"

    # Aggregate 7-class + line_1..4_literal statistics, group summaries, grand means & paired CIs
    brng = np.random.default_rng(SEED_BOOT)
    results_by_form: dict[str, Any] = {}
    verdicts: dict[str, Any] = {}

    for fm in ("A", "B"):
        unt_v: dict[str, Any] = {}
        tf_v: dict[str, Any] = {}
        grp_v: dict[str, dict[str, Any]] = {gn: {} for gn, _, _, _ in ALL_10_GROUPS}
        grand_all30: dict[str, dict[str, float]] = {}
        grand_arm15: dict[str, dict[str, float]] = {}
        grand_ctrl15: dict[str, dict[str, float]] = {}
        per_group_verdicts: dict[str, Any] = {}

        for vname, ord4, vdesc in VARIANTS:
            rlist = rendered_map[fm][vname]
            unt_v[vname] = classify_swap_preds(raw_preds["untouched"][fm][vname], rlist, tid_to_digit)
            tf_v[vname] = classify_swap_preds(raw_preds["testb_frozen_kfac_mu2000_s500"][fm][vname], rlist, tid_to_digit)

            all30_rows, arm15_rows, ctrl15_rows = [], [], []
            for gn, _src, role_kind, _hset in ALL_10_GROUPS:
                per_s = [classify_swap_preds(raw_preds[f"{gn}_s{s}"][fm][vname], rlist, tid_to_digit) for s in SEEDS_3]
                pooled = classify_swap_preds(
                    np.concatenate([raw_preds[f"{gn}_s{s}"][fm][vname] for s in SEEDS_3]),
                    rlist * 3,
                    tid_to_digit,
                )
                grp_v[gn][vname] = {
                    "pooled_480": pooled,
                    "per_seed_frac_all": {f"s{SEEDS_3[k]}": per_s[k]["frac_of_all"] for k in range(3)},
                    "per_seed_line1_frac": {f"s{SEEDS_3[k]}": per_s[k]["line_1_literal_frac"] for k in range(3)},
                    "per_seed_slot_frac": {f"s{SEEDS_3[k]}": per_s[k]["slot_frac_of_all"] for k in range(3)},
                }
                for ps_row in per_s:
                    flat_r = dict(ps_row["frac_of_all"])
                    flat_r["line_1_literal"] = ps_row["line_1_literal_frac"]
                    for sk in SLOT_KEYS:
                        flat_r[sk] = ps_row["slot_frac_of_all"][sk]
                    all30_rows.append(flat_r)
                    (arm15_rows if role_kind == "arm" else ctrl15_rows).append(flat_r)

            def _avg(rows_l: list[dict[str, float]]) -> dict[str, float]:
                ks = list(AC_7_KEYS) + list(SLOT_KEYS)
                return {k: round(float(np.mean([r[k] for r in rows_l])), 5) for k in ks}

            grand_all30[vname] = _avg(all30_rows)
            grand_arm15[vname] = _avg(arm15_rows)
            grand_ctrl15[vname] = _avg(ctrl15_rows)

        # Item-level paired bootstrap CIs (n = 160 base items, averaging indicator across all 30 deltas per item)
        def _item_indicator_30(vname: str, mode: str) -> np.ndarray:
            rlist = rendered_map[fm][vname]
            n_it = len(rlist)
            acc = np.zeros(n_it, dtype=np.float64)
            for gn, _, _, _ in ALL_10_GROUPS:
                for s in SEEDS_3:
                    pr = raw_preds[f"{gn}_s{s}"][fm][vname]
                    for ii in range(n_it):
                        ds = tid_to_digit.get(int(pr[ii]))
                        if mode == "c1" and ds == rlist[ii]["t"]:
                            acc[ii] += 1.0
                        elif mode == "c3" and ds == rlist[ii]["stale_b"]:
                            acc[ii] += 1.0
                        elif mode == "line1" and ds == rlist[ii]["slot_digits"][0]:
                            acc[ii] += 1.0
                        elif mode == "c2" and ds == rlist[ii]["stale_c"]:
                            acc[ii] += 1.0
                        elif mode == "c5" and ds == rlist[ii]["dist"]:
                            acc[ii] += 1.0
            return acc / 30.0

        cis_all30 = {
            "dist_line1_c3_minus_line1_c5": paired_boot_ci(_item_indicator_30("dist_line1", "c3"), _item_indicator_30("dist_line1", "line1"), brng),
            "dist_line1_keep_b_c3_minus_line1_c5": paired_boot_ci(_item_indicator_30("dist_line1_keep_b", "c3"), _item_indicator_30("dist_line1_keep_b", "line1"), brng),
            "b_after_a_c1_minus_orig_c1": paired_boot_ci(_item_indicator_30("b_after_a", "c1"), _item_indicator_30("orig_order", "c1"), brng),
            "b_after_a_c3_minus_orig_c3": paired_boot_ci(_item_indicator_30("b_after_a", "c3"), _item_indicator_30("orig_order", "c3"), brng),
            "c_line1_c3_minus_line1_c2": paired_boot_ci(_item_indicator_30("c_line1", "c3"), _item_indicator_30("c_line1", "line1"), brng),
        }

        for gn, _, _, _ in ALL_10_GROUPS:
            gm = {}
            for vname, _, _ in VARIANTS:
                pf = grp_v[gn][vname]["pooled_480"]
                row_m = dict(pf["frac_of_all"])
                row_m["line_1_literal"] = pf["line_1_literal_frac"]
                gm[vname] = row_m
            per_group_verdicts[gn] = read_position_vs_role(unt_v, gm)["verdict"]

        v_all30 = read_position_vs_role(unt_v, grand_all30)
        v_arm15 = read_position_vs_role(unt_v, grand_arm15)
        v_ctrl15 = read_position_vs_role(unt_v, grand_ctrl15)
        verdicts[f"c2:alias_chain:{fm}"] = {
            "all_30_deltas": v_all30,
            "arm_15_deltas": v_arm15,
            "ctrl_15_deltas": v_ctrl15,
            "per_group_verdict": per_group_verdicts,
        }
        results_by_form[f"c2:alias_chain:{fm}"] = {
            "untouched": unt_v,
            "grand_mean_all_30_deltas": grand_all30,
            "grand_mean_arm_15_deltas": grand_arm15,
            "grand_mean_ctrl_15_deltas": grand_ctrl15,
            "paired_item_boot_ci95_all30": cis_all30,
            "groups": grp_v,
            "companion_testb_frozen_kfac_mu2000_s500": tf_v,
        }

    report: dict[str, Any] = {
        "status": "OK",
        "experiment": "GEMMA4_E2B_IT_ALIAS_CHAIN_LINE_ORDER_SWAP",
        "authority_ref": "AUTHOR'S NOTE 2026-12-07 15:34 PT Sec 2(a)",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "prompt_form": "primary",
        "readout": "sdpa bf16 weights + exact fp32 final-logit readout (softcap=30.0)",
        "step2_report_sha256": s2_sha,
        "partc_report_sha256": pc_sha,
        "testb_bundle_sha256": bundle_sha,
        "seeds": {"swap_data": SEED_SWAP, "bootstrap": SEED_BOOT},
        "n_per_form": args.n_per_form,
        "n_eval_prompts_excluded": len(excl_prompts),
        "n_eval_overlaps": 0,
        "variants_spec": [
            {"name": nm, "order": list(ord4), "line_1_role": INIT_CODE_TO_ROLE[ord4[0]], "description": desc}
            for nm, ord4, desc in VARIANTS
        ],
        "variant_prompt_list_sha256": pool_hashes,
        "verdicts": verdicts,
        "results": results_by_form,
        "eager_line_slot_delta_alpha_companion": eager_companion,
        "open_book_disclaimer": "Exploratory open-book scores only; never report as coding results. 0 paper/ diffs.",
        "zero_text_stored": True,
        "script_sha256": old_s2.sha256_file(Path(__file__).resolve()),
        "timing_sec": {
            "phase1_sdpa_32_models": p1_sec,
            "phase2_eager_att_companion": p2_sec,
            "total": round(time.time() - t0, 2),
        },
        "post_unload_vram_mb": resid_mb,
    }
    assert_zero_raw_text_in_json(report, sample_prompts_for_leak)
    out_p = Path(args.report)
    old_s2.atomic_write_json(out_p, report)
    rep_sha = old_s2.sha256_file(out_p)
    print(f"[DONE] Wrote {out_p} ({out_p.stat().st_size} B, sha256={rep_sha})")
    print(
        f"  VERDICT A (all30/arm15/ctrl15): "
        f"{verdicts['c2:alias_chain:A']['all_30_deltas']['verdict']} / "
        f"{verdicts['c2:alias_chain:A']['arm_15_deltas']['verdict']} / "
        f"{verdicts['c2:alias_chain:A']['ctrl_15_deltas']['verdict']}"
    )
    print(
        f"  VERDICT B (all30/arm15/ctrl15): "
        f"{verdicts['c2:alias_chain:B']['all_30_deltas']['verdict']} / "
        f"{verdicts['c2:alias_chain:B']['arm_15_deltas']['verdict']} / "
        f"{verdicts['c2:alias_chain:B']['ctrl_15_deltas']['verdict']}"
    )
    print(f"  post_unload_vram_mb={resid_mb:.2f} total_sec={report['timing_sec']['total']:.2f}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Forward-only alias_chain line-order swap test.")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--n-per-form", type=int, default=N_PER_FORM)
    ap.add_argument("--batch-size", type=int, default=32)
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
