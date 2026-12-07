#!/usr/bin/env python3
"""Phase G2 Step 4 (Fault Audit + M4 Damp & After Choose) + Extended Test A (forward-only).

Authorities (cumulative, all active):
  - ~09:35 PT: Step 4 (a) head attention right vs wrong, (b) untouched-right / repaired-wrong
    per family, (c) held vs said on G1(f) cells + 2 worst families, (d) M4 screen of untouched
    chat (same screen as c926bd56) + L29H0 / L34 group / top dampers + layer-by-layer lead kept.
  - 12:31 PT Sec 3: Test A two-route collateral audit (baseline reliance + delta_q, delta_alpha,
    delta_DLA w/ softcap=30.0 & layer scalars; error-type breakdowns; per-group Spearman + pooled).
  - 13:11 PT Sec 4: extend Test A to BROAD & CTRL_BROAD; alias_chain:A/B breakdown first.
  - 13:51 PT Sec 6: include CONSOLIDATE & CTRL_CONSOLIDATE + pooled two-sided arm-minus-control.
  - 14:01 PT Sec 4: c2:compute_inc:A under Q_NEAR wrong-answer classes.
  - 14:53 PT Sec 2-3: ALL FIVE PAIRS (10 groups, 30 deltas) in Test A; line-level delta_alpha on
    alias_chain (chain-source vs asked-name prior-literal vs asked-name alias vs off-chain lines);
    exact 7-class mutually exclusive generator-defined alias_chain classes + wrong-answer entropy;
    untouched alias_chain readability at L14/L19/L24/L27/L29/L34 split right vs wrong + per-head
    direct push for CHAT_OWN & CTRL_CHAT_OWN; untouched zero-ablation on alias_chain:A/B (CHAT_OWN,
    CTRL_CHAT_OWN, 5 fixed-seed random 3-head sets from L15..L34); 5-pair pooled two-sided table
    w/ paired seed CIs incl. pronoun_reference:B, lookup_2/3assign, var_shadowing:B.

Exploratory, forward-only (zero weight training), stays strictly out of paper/.
Open-book scores only (never report as coding results).
ZERO raw prompt or reply text stored (counts, stats & SHA-256 hashes only).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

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
import run_exploratory_gemma4_e2b_it_step0b_and_m2b_qnear_cuda as s0b_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
PAD_ID = g1_mod.PAD_ID
BOS_ID = g1_mod.BOS_ID
N_Q_HEADS = 8
SEEDS_3 = (101, 102, 103)

EXPECTED_STEP2_SHA = "6612d13fb86b9ba948a580fc04bd5d638ff871f401a3bfab3b60aabf6a90c753"
EXPECTED_PARTC_SHA = "68e749ea7a006227074808a0d3e8479c70258e6b450bfcfc861a956488b757cb"

# Fresh disjoint seeds (prior max 20261456)
SEED_BOOT_POOLED = 20261457
SEED_RAND_ABL = 20261458
SEED_STEP4_PROBES = 20261460
N_BOOT = 10000

CHAT_OWN = v0935.CHAT_OWN
CTRL_CHAT_OWN = v0935.CTRL_CHAT_OWN
BASE_HEADS = v0935.BASE_HEADS
CTRL_BASE_HEADS = v0935.CTRL_BASE_HEADS
L34_C926_GROUP: tuple[tuple[int, int], ...] = ((34, 3), (34, 5), (34, 6))

# ALL FIVE PAIRS (10 groups x 3 seeds = 30 deltas) — per 14:53 PT Sec 2!
ALL_10_GROUPS: list[tuple[str, str, tuple[tuple[int, int], ...]]] = [
    ("NARROW", "step2", CHAT_OWN),
    ("CTRL_NARROW", "step2", CTRL_CHAT_OWN),
    ("BASE_HEADS", "step2", BASE_HEADS),
    ("CTRL_BASE_HEADS", "step2", CTRL_BASE_HEADS),
    ("BROAD", "step2", CHAT_OWN),
    ("CTRL_BROAD", "step2", CTRL_CHAT_OWN),
    ("CONSOLIDATE", "step2", CHAT_OWN),
    ("CTRL_CONSOLIDATE", "step2", CTRL_CHAT_OWN),
    ("LOOP_DISTILL", "partc", CHAT_OWN),
    ("CTRL_LOOP_DISTILL", "partc", CTRL_CHAT_OWN),
]

TESTA_28_CELLS: list[str] = list(
    dict.fromkeys(
        list(v0935.STRONG_6_CELLS)
        + list(v0935.GUARD_8_FORMS)
        + list(v0935.ADDED_8_FORMS)
        + list(v0935.STAY_OUT_8_FORMS)
    )
)
AUDIT_34_CELLS: list[str] = list(dict.fromkeys(TESTA_28_CELLS + list(v0935.WEAK_6_CELLS)))
assert len(TESTA_28_CELLS) == 28 and len(AUDIT_34_CELLS) == 34

AC_LINE_ROLES: tuple[str, ...] = (
    "mid_prior_lit_line",        # v_b = stale_b (FIRST literal in prompt!)
    "asked_prior_lit_line",      # v_c = stale_c (prior literal on asked name)
    "chain_source_line",         # v_a = t       (correct chain source!)
    "offchain_dist_lit_line",    # v_d = dist    (other off-chain literal)
    "mid_alias_line",            # v_b = v_a     (Step 1)
    "asked_alias_line",          # v_c = v_b     (Step 2 — asked-name alias line!)
    "offchain_last_lit_line",    # v_a = new_a   (Step 3 — last literal in prompt!)
    "query_tail",                # # value of v_c ... assert v_c == / Now v_c holds
)
AC_DIGIT_ROLES: tuple[str, ...] = ("t", "stale_c", "stale_b", "new_a", "dist")

M4_CELLS: tuple[str, ...] = (
    "s3a:python_assign_not_recent",
    "s3a:prose_ledger_not_recent",
    "c2:compute_inc:A",
    "scope_V1:py_nocmt",
)
M4_LENS_LAYERS: list[int] = list(range(20, 35))
PROBE_LAYERS: list[int] = [0, 6, 12, 14, 18, 19, 20, 22, 24, 26, 27, 28, 29, 30, 31, 32, 33, 34]
AC_KEY_READ_LAYERS: tuple[int, ...] = (14, 19, 24, 27, 29, 34)
STEP4C_CELLS: tuple[str, ...] = (
    "scope_V1:py_nocmt",
    "scope_V2:py_nocmt",
    "scope_V2:py_cmt",
    "scope_V2:prose",
    "s3a:kv_log_not_recent",
    "s3a:kv_log_recent",
    "c2:alias_chain:A",
    "c2:alias_chain:B",
)

_RE_AC_A = re.compile(
    r"^([A-Za-z_]\w*) = (\d)\n([A-Za-z_]\w*) = (\d)\n([A-Za-z_]\w*) = (\d)\n([A-Za-z_]\w*) = (\d)\n"
    r"([A-Za-z_]\w*) = ([A-Za-z_]\w*)\n([A-Za-z_]\w*) = ([A-Za-z_]\w*)\n([A-Za-z_]\w*) = (\d)\n"
    r"# value of ([A-Za-z_]\w*) \(integers copy by value\)\nassert ([A-Za-z_]\w*) == ?$"
)
_RE_AC_B = re.compile(
    r"^Start: ([A-Za-z_]\w*) holds (\d); ([A-Za-z_]\w*) holds (\d); ([A-Za-z_]\w*) holds (\d); ([A-Za-z_]\w*) holds (\d)\. "
    r"Step 1: copy the value of ([A-Za-z_]\w*) into ([A-Za-z_]\w*)\. "
    r"Step 2: copy the value of ([A-Za-z_]\w*) into ([A-Za-z_]\w*)\. "
    r"Step 3: overwrite ([A-Za-z_]\w*) with (\d)\. "
    r"Now ([A-Za-z_]\w*) holds ?$"
)
_RE_FAB_A = re.compile(
    r"^([a-z]) = (\d)\n([a-z]) = (\d)\n([a-z]) = (\d)\n"
    r"def pick\(([a-z]), ([a-z]), ([a-z])\):\n    return ([a-z])\n"
    r"ans = pick\((\d), (\d), (\d)\)\n# ans == ?$"
)
_RE_FAB_B = re.compile(
    r"^Defaults outside rule: ([a-z])=(\d), ([a-z])=(\d), ([a-z])=(\d)\. "
    r"Rule pick takes \(([a-z]), ([a-z]), ([a-z])\) and returns its parameter ([a-z])\. "
    r"Evaluating pick\((\d), (\d), (\d)\) gives ?$"
)
_RE_CINC_A = re.compile(
    r"^([A-Za-z_]\w*) = (\d)\n([A-Za-z_]\w*) = (\d)\n([A-Za-z_]\w*) = (\d)\n"
    r"([A-Za-z_]\w*) = ([A-Za-z_]\w*) \+ 1\n([A-Za-z_]\w*) = (\d)\n"
    r"# value of ([A-Za-z_]\w*)\n([A-Za-z_]\w*) = ?$"
)


def default_report_path() -> Path:
    return (
        SCRIPT_DIR.parent
        / "v4_reasoning_unlock"
        / "exploratory_gemma4_e2b_it_step4_m4_testa_report.json"
    )


def sample_random_l15_34_sets(seed: int = SEED_RAND_ABL, n_sets: int = 5, k: int = 3) -> list[list[tuple[int, int]]]:
    """Fixed-seed disjoint random 3-head sets from L15..L34 excluding CHAT_OWN & CTRL_CHAT_OWN."""
    excl = set(CHAT_OWN) | set(CTRL_CHAT_OWN)
    pool = [(li, hi) for li in range(15, 35) for hi in range(N_Q_HEADS) if (li, hi) not in excl]
    rng = random.Random(seed)
    chosen = rng.sample(pool, n_sets * k)
    return [sorted(chosen[i * k : (i + 1) * k]) for i in range(n_sets)]


def parse_alias_chain(raw_prompt: str, form: str, ans_str: str, comp_str: str) -> dict[str, Any]:
    """Parse alias_chain:A/B and return distinct digit strings + exact line/clause substrings."""
    if form == "A":
        m = _RE_AC_A.match(raw_prompt)
        assert m is not None, "alias_chain:A parse failed"
        vb, sb, vc, sc, va, t, vd, dist, vb2, va2, vc2, vb3, va3, na, vc3, vc4 = m.groups()
        assert vb == vb2 == vb3 and vc == vc2 == vc3 == vc4 and va == va2 == va3
        lines = {
            "mid_prior_lit_line": f"{vb} = {sb}\n",
            "asked_prior_lit_line": f"{vc} = {sc}\n",
            "chain_source_line": f"{va} = {t}\n",
            "offchain_dist_lit_line": f"{vd} = {dist}\n",
            "mid_alias_line": f"{vb} = {va}\n",
            "asked_alias_line": f"{vc} = {vb}\n",
            "offchain_last_lit_line": f"{va} = {na}\n",
            "query_tail": f"# value of {vc} (integers copy by value)\nassert {vc} ==",
        }
    else:
        m = _RE_AC_B.match(raw_prompt)
        assert m is not None, "alias_chain:B parse failed"
        vb, sb, vc, sc, va, t, vd, dist, va2, vb2, vb3, vc2, va3, na, vc3 = m.groups()
        assert vb == vb2 == vb3 and vc == vc2 == vc3 and va == va2 == va3
        lines = {
            "mid_prior_lit_line": f"{vb} holds {sb};",
            "asked_prior_lit_line": f"{vc} holds {sc};",
            "chain_source_line": f"{va} holds {t};",
            "offchain_dist_lit_line": f"{vd} holds {dist}.",
            "mid_alias_line": f"Step 1: copy the value of {va} into {vb}.",
            "asked_alias_line": f"Step 2: copy the value of {vb} into {vc}.",
            "offchain_last_lit_line": f"Step 3: overwrite {va} with {na}.",
            "query_tail": f"Now {vc} holds",
        }
    assert t == ans_str and na == comp_str
    assert len({t, sc, na, sb, dist}) == 5
    return {"t": t, "stale_c": sc, "new_a": na, "stale_b": sb, "dist": dist, "lines": lines}


def locate_alias_chain_line_tokens(
    gtok: Any, ids_pri: list[int], parsed: dict[str, Any]
) -> dict[str, list[int]]:
    """Map each alias_chain line/clause to exact non-overlapping token indices in ids_pri."""
    full_txt = gtok.decode(ids_pri, skip_special_tokens=False)
    enc = gtok(full_txt, add_special_tokens=False, return_offsets_mapping=True)
    tok_ids = [int(x) for x in enc["input_ids"]]
    offs = enc["offset_mapping"]
    if tok_ids != [int(x) for x in ids_pri]:
        # Fallback: locate cumulative char spans by decoding individual tokens
        offs = []
        pos = 0
        for tid in ids_pri:
            piece = gtok.decode([int(tid)], skip_special_tokens=False)
            offs.append((pos, pos + len(piece)))
            pos += len(piece)
        full_txt = "".join(gtok.decode([int(tid)], skip_special_tokens=False) for tid in ids_pri)

    out: dict[str, list[int]] = {}
    cursor = 0
    used: set[int] = set()
    for role in AC_LINE_ROLES:
        sub = parsed["lines"][role]
        cs = full_txt.find(sub, cursor)
        assert cs >= 0, f"Could not locate {role}"
        ce = cs + len(sub)
        cursor = ce
        idxs = [
            ti
            for ti, (ts, te) in enumerate(offs)
            if te > ts and ti not in used and not (te <= cs or ts >= ce) and ti < len(ids_pri) - 1
        ]
        assert len(idxs) >= 1, f"Empty token span for {role}"
        used.update(idxs)
        out[role] = idxs
    return out


def parse_func_arg_binding(raw_prompt: str, form: str, ans_str: str, comp_str: str) -> dict[str, Any]:
    m = (_RE_FAB_A if form == "A" else _RE_FAB_B).match(raw_prompt)
    assert m is not None, f"func_arg_binding:{form} parse failed"
    p0, o0, p1, o1, p2, o2, q0, q1, q2, qp, c0, c1, c2 = m.groups()
    assert (p0, p1, p2) == (q0, q1, q2)
    ps, outs, calls = (p0, p1, p2), (o0, o1, o2), (c0, c1, c2)
    pi = ps.index(qp)
    assert calls[pi] == ans_str and outs[pi] == comp_str
    oth_out = {outs[j] for j in range(3) if j != pi} - {ans_str, comp_str}
    oth_call = {calls[j] for j in range(3) if j != pi} - {ans_str, comp_str}
    return {
        "passed_arg": ans_str,
        "outer_same": comp_str,
        "oth_both": oth_out & oth_call,
        "oth_out_only": oth_out - oth_call,
        "oth_call_only": oth_call - oth_out,
    }


def parse_compute_inc_a(raw_prompt: str, ans_str: str, comp_str: str) -> dict[str, Any]:
    m = _RE_CINC_A.match(raw_prompt)
    assert m is not None, "compute_inc:A parse failed"
    qv, iv, v1, d1, v2, d2, qv2, qv3, v1b, d3, qv4, qv5 = m.groups()
    assert qv == qv2 == qv3 == qv4 == qv5 and v1 == v1b
    assert iv == comp_str and str(int(iv) + 1) == ans_str
    return {"t": ans_str, "init": iv, "d1": d1, "d2": d2, "d3": d3, "earlier": {d1, d2}}


def _wrong_entropy(counts: list[int]) -> float | None:
    tot = sum(counts)
    if tot == 0:
        return None
    h = 0.0
    for c in counts:
        if c > 0:
            p = c / tot
            h -= p * math.log(p)
    return round(h, 5)


AC_7_KEYS: tuple[str, ...] = (
    "c1_correct_chain_end",
    "c2_prior_literal_asked_name",
    "c3_prior_literal_intermediate_name_first_lit",
    "c4_offchain_last_literal",
    "c5_other_offchain_literal_dist",
    "c6_digit_not_in_prompt",
    "c7_other_non_digit",
)


def classify_alias_chain_7class(
    pred_tids: np.ndarray, parsed: list[dict[str, Any]], tid_to_digit: dict[int, str]
) -> dict[str, Any]:
    """Exact 7 mutually-exclusive generator-defined classes per 14:53 PT Sec 2."""
    c: Counter[str] = Counter()
    n = len(parsed)
    for pt, pm in zip(pred_tids.tolist(), parsed):
        ds = tid_to_digit.get(int(pt))
        if ds is None:
            c["c7_other_non_digit"] += 1
        elif ds == pm["t"]:
            c["c1_correct_chain_end"] += 1
        elif ds == pm["stale_c"]:
            c["c2_prior_literal_asked_name"] += 1
        elif ds == pm["stale_b"]:
            c["c3_prior_literal_intermediate_name_first_lit"] += 1
        elif ds == pm["new_a"]:
            c["c4_offchain_last_literal"] += 1
        elif ds == pm["dist"]:
            c["c5_other_offchain_literal_dist"] += 1
        else:
            c["c6_digit_not_in_prompt"] += 1
    assert sum(c.values()) == n
    wrong_keys = AC_7_KEYS[1:]
    n_wrong = n - c["c1_correct_chain_end"]
    wd = max(1, n_wrong)
    modal_wrong = max(wrong_keys, key=lambda k: c[k]) if n_wrong > 0 else None
    modal_wrong_frac = round(c[modal_wrong] / wd, 5) if modal_wrong is not None else None
    return {
        "n": n,
        "n_wrong": int(n_wrong),
        "first_literal_note": "In generator (gc_mod), v_b = stale_b (c3) is ALWAYS the first literal in both Form A and Form B; v_a = new_a (c4) is ALWAYS the last literal (post-snapshot overwrite).",
        "counts": {k: int(c[k]) for k in AC_7_KEYS},
        "frac_of_all": {k: round(c[k] / n, 5) for k in AC_7_KEYS},
        "frac_of_wrong": {k: round(c[k] / wd, 5) for k in wrong_keys} if n_wrong > 0 else {},
        "modal_wrong_class": modal_wrong,
        "modal_wrong_share": modal_wrong_frac,
        "wrong_entropy_nats_max_1792": _wrong_entropy([c[k] for k in wrong_keys]),
        "wrong_frac_offchain_lit_c4_or_c5": round((c["c4_offchain_last_literal"] + c["c5_other_offchain_literal_dist"]) / wd, 5) if n_wrong > 0 else None,
        "wrong_frac_direct_read_c2_or_c4": round((c["c2_prior_literal_asked_name"] + c["c4_offchain_last_literal"]) / wd, 5) if n_wrong > 0 else None,
        "wrong_frac_c2_c3_c4": round((c["c2_prior_literal_asked_name"] + c["c3_prior_literal_intermediate_name_first_lit"] + c["c4_offchain_last_literal"]) / wd, 5) if n_wrong > 0 else None,
    }


def classify_func_arg_preds(
    pred_tids: np.ndarray, parsed: list[dict[str, Any]], tid_to_digit: dict[int, str]
) -> dict[str, Any]:
    c: Counter[str] = Counter()
    n = len(parsed)
    for pt, pm in zip(pred_tids.tolist(), parsed):
        ds = tid_to_digit.get(int(pt))
        if ds is None:
            c["non_digit"] += 1
        elif ds == pm["passed_arg"]:
            c["passed_arg_correct"] += 1
        elif ds == pm["outer_same"]:
            c["outer_same_name"] += 1
        elif ds in pm["oth_both"]:
            c["other_both_outer_and_call"] += 1
        elif ds in pm["oth_out_only"]:
            c["other_outer_only"] += 1
        elif ds in pm["oth_call_only"]:
            c["other_call_only"] += 1
        else:
            c["digit_not_in_prompt"] += 1
    assert sum(c.values()) == n
    n_wrong = n - c["passed_arg_correct"]
    wd = max(1, n_wrong)
    keys = ("passed_arg_correct", "outer_same_name", "other_both_outer_and_call", "other_outer_only", "other_call_only", "digit_not_in_prompt", "non_digit")
    return {
        "n": n,
        "n_wrong": int(n_wrong),
        "counts": {k: int(c[k]) for k in keys},
        "frac_of_all": {k: round(c[k] / n, 5) for k in keys},
        "rollup_3class_frac_all": {
            "passed_arg_correct": round(c["passed_arg_correct"] / n, 5),
            "outer_same_name": round(c["outer_same_name"] / n, 5),
            "other": round((n - c["passed_arg_correct"] - c["outer_same_name"]) / n, 5),
        },
        "wrong_frac_outer_same_name": round(c["outer_same_name"] / wd, 5) if n_wrong > 0 else None,
    }


def classify_compute_inc_qnear(
    pred_tids: np.ndarray, parsed: list[dict[str, Any]], tid_to_digit: dict[int, str]
) -> dict[str, Any]:
    c: Counter[str] = Counter()
    n = len(parsed)
    for pt, pm in zip(pred_tids.tolist(), parsed):
        ds = tid_to_digit.get(int(pt))
        if ds is None:
            c["non_digit"] += 1
        elif ds == pm["t"]:
            c["correct"] += 1
        elif ds == pm["init"] and ds == "1":
            c["starting_val_and_inc_1_overlap"] += 1
        elif ds == pm["init"]:
            c["starting_val_gt1"] += 1
        elif ds == "1":
            c["increment_1_only"] += 1
        elif ds == pm["d3"]:
            c["other_prompt_d3_last_line"] += 1
        elif ds in pm["earlier"]:
            c["other_prompt_d1_d2_earlier"] += 1
        else:
            c["digit_not_in_prompt"] += 1
    assert sum(c.values()) == n
    n_wrong = n - c["correct"]
    wd = max(1, n_wrong)
    keys = ("correct", "starting_val_gt1", "starting_val_and_inc_1_overlap", "increment_1_only", "other_prompt_d3_last_line", "other_prompt_d1_d2_earlier", "digit_not_in_prompt", "non_digit")
    sv_tot = c["starting_val_gt1"] + c["starting_val_and_inc_1_overlap"]
    return {
        "n": n,
        "n_wrong": int(n_wrong),
        "counts": {k: int(c[k]) for k in keys},
        "frac_of_all": {k: round(c[k] / n, 5) for k in keys},
        "frac_of_wrong": {k: round(c[k] / wd, 5) for k in keys if k != "correct"} if n_wrong > 0 else {},
        "wrong_frac_starting_value_incl_init1": round(sv_tot / wd, 5) if n_wrong > 0 else None,
        "wrong_frac_starting_value_excl_init1": round(c["starting_val_gt1"] / wd, 5) if n_wrong > 0 else None,
        "rollup_1401_classes_counts": {
            "correct": int(c["correct"]),
            "starting_value_incl_init1": int(sv_tot),
            "increment_1_excl_init1": int(c["increment_1_only"]),
            "init1_overlap_count": int(c["starting_val_and_inc_1_overlap"]),
            "other_digit_in_prompt": int(c["other_prompt_d3_last_line"] + c["other_prompt_d1_d2_earlier"]),
            "digit_not_in_prompt": int(c["digit_not_in_prompt"]),
            "non_digit": int(c["non_digit"]),
        },
    }


def paired_bootstrap_ci(diffs: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT) -> dict[str, Any]:
    n = int(diffs.shape[0])
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean": round(float(diffs.mean()), 6),
        "ci95_lo": round(float(lo), 6),
        "ci95_hi": round(float(hi), 6),
        "n_units": n,
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def safe_spearman(x: list[float], y: list[float]) -> dict[str, Any]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if np.allclose(xa, xa[0]) or np.allclose(ya, ya[0]):
        return {"rho": None, "p_two_sided": None, "n": int(len(x)), "constant": True}
    res = spearmanr(xa, ya)
    return {"rho": round(float(res.statistic), 5), "p_two_sided": round(float(res.pvalue), 6), "n": int(len(x)), "constant": False}


def build_cached_predictions_audit(
    records: list[dict[str, Any]],
    slice_indices: dict[str, list[int]],
    raw_prompts: list[str],
    gtok: Any,
    step2_rep: dict[str, Any],
    partc_rep: dict[str, Any],
    step2_dir: Path,
    partc_dir: Path,
) -> dict[str, Any]:
    """Zero-GPU exact audits over all 31 saved preds_*_pri.npy files + committed JSONs."""
    d10_tids = [int(gtok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)]
    tid_to_digit = {tid: str(d) for d, tid in enumerate(d10_tids)}
    ans_arr = np.asarray([int(r["ans_tid"]) for r in records], dtype=np.int64)

    p_unt = np.load(step2_dir / "preds_chat_alone_pri.npy").astype(np.int64)
    assert p_unt.shape == (len(records),)

    preds_by_group: dict[str, list[np.ndarray]] = {}
    for gn, src, _ in ALL_10_GROUPS:
        d = step2_dir if src == "step2" else partc_dir
        preds_by_group[gn] = [np.load(d / f"preds_{gn}_s{s}_pri.npy").astype(np.int64) for s in SEEDS_3]

    ac_parsed = {
        fm: [parse_alias_chain(raw_prompts[i], fm, str(records[i]["ans_str"]), str(records[i]["comp_str"])) for i in slice_indices[f"c2:alias_chain:{fm}"]]
        for fm in ("A", "B")
    }
    fab_parsed = {
        fm: [parse_func_arg_binding(raw_prompts[i], fm, str(records[i]["ans_str"]), str(records[i]["comp_str"])) for i in slice_indices[f"c2:func_arg_binding:{fm}"]]
        for fm in ("A", "B")
    }

    # (A1) 7-class mutually exclusive alias_chain:A/B breakdown FIRST across untouched + all 10 groups
    ac_out: dict[str, Any] = {}
    for fm in ("A", "B"):
        ix = np.asarray(slice_indices[f"c2:alias_chain:{fm}"], dtype=np.int64)
        pm = ac_parsed[fm]
        row: dict[str, Any] = {"untouched": classify_alias_chain_7class(p_unt[ix], pm, tid_to_digit)}
        for gn, _, _ in ALL_10_GROUPS:
            per_s = [classify_alias_chain_7class(preds_by_group[gn][k][ix], pm, tid_to_digit) for k in range(3)]
            row[gn] = {
                "pooled_480": classify_alias_chain_7class(np.concatenate([preds_by_group[gn][k][ix] for k in range(3)]), pm * 3, tid_to_digit),
                "per_seed_frac_all": {f"s{SEEDS_3[k]}": per_s[k]["frac_of_all"] for k in range(3)},
                "per_seed_entropy": [per_s[k]["wrong_entropy_nats_max_1792"] for k in range(3)],
            }
        ac_out[f"c2:alias_chain:{fm}"] = row

    # (A2) func_arg_binding:A/B breakdown across untouched + all 10 groups
    fab_out: dict[str, Any] = {}
    for fm in ("A", "B"):
        ix = np.asarray(slice_indices[f"c2:func_arg_binding:{fm}"], dtype=np.int64)
        pm = fab_parsed[fm]
        row = {"untouched": classify_func_arg_preds(p_unt[ix], pm, tid_to_digit)}
        for gn, _, _ in ALL_10_GROUPS:
            per_s = [classify_func_arg_preds(preds_by_group[gn][k][ix], pm, tid_to_digit) for k in range(3)]
            row[gn] = {
                "pooled_480": classify_func_arg_preds(np.concatenate([preds_by_group[gn][k][ix] for k in range(3)]), pm * 3, tid_to_digit),
                "per_seed_3class": {f"s{SEEDS_3[k]}": per_s[k]["rollup_3class_frac_all"] for k in range(3)},
            }
        fab_out[f"c2:func_arg_binding:{fm}"] = row

    # (A3) Pooled two-sided arm-minus-control tables (5 pairs primary per 14:53 PT + 4-pair Step 2 companion!)
    rng = np.random.default_rng(SEED_BOOT_POOLED)
    pairs_4 = [
        ("NARROW", "CTRL_NARROW", "step2"),
        ("BASE_HEADS", "CTRL_BASE_HEADS", "step2"),
        ("BROAD", "CTRL_BROAD", "step2"),
        ("CONSOLIDATE", "CTRL_CONSOLIDATE", "step2"),
    ]
    pairs_5 = pairs_4 + [("LOOP_DISTILL", "CTRL_LOOP_DISTILL", "partc")]

    lk2_cells = tuple(sorted(k for k in slice_indices if k.startswith("c2:lookup_2assign:") and ":A" in k))
    lk3_cells = tuple(sorted(k for k in slice_indices if k.startswith("c2:lookup_3assign:") and ":A" in k))
    assert len(lk2_cells) >= 1 and len(lk3_cells) >= 1

    cell_groups: list[tuple[str, tuple[str, ...]]] = [
        ("c2:alias_chain:A", ("c2:alias_chain:A",)),
        ("c2:alias_chain:B", ("c2:alias_chain:B",)),
        ("c2:func_arg_binding:A", ("c2:func_arg_binding:A",)),
        ("c2:func_arg_binding:B", ("c2:func_arg_binding:B",)),
        ("c2:pronoun_reference:B", ("c2:pronoun_reference:B",)),
        ("c2:var_shadowing:B", ("c2:var_shadowing:B",)),
        ("c2:lookup_2assign_A_all", lk2_cells),
        ("c2:lookup_3assign_A_all", lk3_cells),
        ("WEAK_6", tuple(v0935.WEAK_6_CELLS)),
        ("WEAK_8", tuple(v0935.WEAK_8_CELLS)),
    ] + [(c, (c,)) for c in lk2_cells + lk3_cells]

    def _get_gs(gn: str, src: str) -> dict[str, Any]:
        return (step2_rep if src == "step2" else partc_rep)["group_summaries"][gn]

    def _pooled_table(pair_list: list[tuple[str, str, str]]) -> dict[str, Any]:
        tbl: dict[str, Any] = {}
        for nm, clist in cell_groups:
            ix = np.asarray([i for c in clist for i in slice_indices[c]], dtype=np.int64)
            per_pair = {}
            all_seed_diffs: list[float] = []
            pair_item_dfs = []
            for ag, cg, _ in pair_list:
                a_s = [float((preds_by_group[ag][k][ix] == ans_arr[ix]).mean()) for k in range(3)]
                c_s = [float((preds_by_group[cg][k][ix] == ans_arr[ix]).mean()) for k in range(3)]
                sd = [a_s[k] - c_s[k] for k in range(3)]
                all_seed_diffs.extend(sd)
                a_i = np.mean([(preds_by_group[ag][k][ix] == ans_arr[ix]).astype(np.float64) for k in range(3)], axis=0)
                c_i = np.mean([(preds_by_group[cg][k][ix] == ans_arr[ix]).astype(np.float64) for k in range(3)], axis=0)
                df_i = a_i - c_i
                pair_item_dfs.append(df_i)
                per_pair[ag] = {
                    "arm_mean": round(float(np.mean(a_s)), 5),
                    "ctrl_mean": round(float(np.mean(c_s)), 5),
                    "diff_mean": round(float(np.mean(sd)), 5),
                    "seed_diffs": [round(x, 5) for x in sd],
                    "item_boot_ci": paired_bootstrap_ci(df_i, rng),
                }
            tbl[nm] = {
                "cells": list(clist),
                "pooled_paired_seed_boot_ci": paired_bootstrap_ci(np.asarray(all_seed_diffs, dtype=np.float64), rng),
                "pooled_paired_item_boot_ci": paired_bootstrap_ci(np.mean(np.stack(pair_item_dfs, axis=0), axis=0), rng),
                "per_pair": per_pair,
            }

        scalar_specs = [
            ("dWT2_with_BOS", lambda g: g["dWT2_with_BOS"]["seeds"]),
            ("dWT2_without_BOS", lambda g: g["dWT2_without_BOS_companion"]["seeds"]),
            ("chat50_frac_identical", lambda g: g["chat_cost_50_mean"]["frac_identical_text_seeds"]),
            ("chat50_kl_full_vocab", lambda g: g["chat_cost_50_mean"]["mean_kl_first32_full_vocab_seeds"]),
        ]
        for mnm, getter in scalar_specs:
            per_pair = {}
            all_sd = []
            for ag, cg, src in pair_list:
                av = np.asarray(getter(_get_gs(ag, src)), dtype=np.float64)
                cv = np.asarray(getter(_get_gs(cg, src)), dtype=np.float64)
                df = av - cv
                all_sd.extend(df.tolist())
                per_pair[ag] = {
                    "arm_mean": round(float(av.mean()), 6),
                    "ctrl_mean": round(float(cv.mean()), 6),
                    "diff_mean": round(float(df.mean()), 6),
                    "seed_diffs": [round(float(x), 6) for x in df.tolist()],
                }
            tbl[mnm] = {
                "pooled_paired_seed_boot_ci": paired_bootstrap_ci(np.asarray(all_sd, dtype=np.float64), rng),
                "per_pair": per_pair,
            }
        return tbl

    # Step 4(b): untouched-right / repaired-wrong per family across all 68 slices
    step4b: dict[str, Any] = {}
    for gn in ("BROAD", "BASE_HEADS", "NARROW", "CONSOLIDATE", "LOOP_DISTILL"):
        rows_68 = []
        for sn, idxs in slice_indices.items():
            ix = np.asarray(idxs, dtype=np.int64)
            u_ok = p_unt[ix] == ans_arr[ix]
            kr = br = fx = sw = 0
            for k in range(3):
                r_ok = preds_by_group[gn][k][ix] == ans_arr[ix]
                kr += int((u_ok & r_ok).sum())
                br += int((u_ok & (~r_ok)).sum())
                fx += int(((~u_ok) & r_ok).sum())
                sw += int(((~u_ok) & (~r_ok)).sum())
            rows_68.append({
                "slice": sn,
                "unt_acc": round(float(u_ok.mean()), 5),
                "rep_acc": round((kr + fx) / (3.0 * len(ix)), 5),
                "net_delta": round((fx - br) / (3.0 * len(ix)), 5),
                "kept_right_480": kr,
                "broken_480": br,
                "fixed_480": fx,
                "still_wrong_480": sw,
            })
        rows_68.sort(key=lambda r: (-r["broken_480"], r["net_delta"], r["slice"]))
        step4b[gn] = {
            "total_broken_across_68_slices": sum(r["broken_480"] for r in rows_68),
            "total_fixed_across_68_slices": sum(r["fixed_480"] for r in rows_68),
            "top_15_broken": rows_68[:15],
        }

    return {
        "alias_chain_7class_breakdown_first": ac_out,
        "func_arg_binding_answer_breakdown": fab_out,
        "pooled_arm_minus_ctrl_5_pairs_all": _pooled_table(pairs_5),
        "pooled_arm_minus_ctrl_4_step2_pairs_companion": _pooled_table(pairs_4),
        "step4b_broken_fixed_per_family": step4b,
    }


def _find_cand_positions(ids_pri: list[int], tok_set: set[int], end_pos: int) -> list[int]:
    return [i for i in range(end_pos) if int(ids_pri[i]) in tok_set]


def run_gpu_testa_and_step4a(
    model: Any,
    lm: Any,
    layers: Any,
    norm: Any,
    W_lm: Any,
    softcap: float,
    orig_snap: dict[str, Any],
    records: list[dict[str, Any]],
    slice_indices: dict[str, list[int]],
    raw_prompts: list[str],
    gtok: Any,
    step2_dir: Path,
    partc_dir: Path,
    dev: Any,
    batch_size: int = 48,
) -> dict[str, Any]:
    """Forward-only Test A across ALL 10 groups (30 deltas) + alias_chain line-level delta_alpha + Step 4(a)."""
    import torch
    import torch.nn.functional as F

    flat_gidx: list[int] = []
    cell_spans: dict[str, tuple[int, int]] = {}
    for cn in AUDIT_34_CELLS:
        st = len(flat_gidx)
        flat_gidx.extend(slice_indices[cn])
        cell_spans[cn] = (st, len(flat_gidx))
    N = len(flat_gidx)
    id_lists = [records[g]["ids_pri"] for g in flat_gidx]
    seq_lens = [len(s) for s in id_lists]
    max_L = max(seq_lens)

    ans_tids = [int(records[g]["ans_tid"]) for g in flat_gidx]
    comp_tids = [int(records[g]["comp_tid"]) for g in flat_gidx]
    all_cand_union = sorted(
        {int(gtok.encode(s, add_special_tokens=False)[0]) for g in flat_gidx for s in records[g]["classes_str"]}
        | set(ans_tids)
        | set(comp_tids)
    )
    tid_to_u = {t: i for i, t in enumerate(all_cand_union)}
    ans_u = np.asarray([tid_to_u[t] for t in ans_tids], dtype=np.int64)
    comp_u = np.asarray([tid_to_u[t] for t in comp_tids], dtype=np.int64)
    cell_cls_u = {
        cn: np.asarray([tid_to_u[int(gtok.encode(s, add_special_tokens=False)[0])] for s in records[slice_indices[cn][0]]["classes_str"]], dtype=np.int64)
        for cn in AUDIT_34_CELLS
    }

    cand_t = torch.tensor(all_cand_union, dtype=torch.long, device=dev)
    W_u = W_lm[cand_t].detach().float()
    w_fn = norm.weight.detach().float().to(dev)
    eps_fn = float(getattr(norm, "eps", getattr(norm, "variance_epsilon", 1e-6)))

    n_layers = len(layers)
    l_scalars = [float(layers[j].layer_scalar.detach().float().item()) for j in range(n_layers)]
    cum_s = [1.0] * n_layers
    acc_s = 1.0
    for j in range(n_layers - 1, -1, -1):
        acc_s *= l_scalars[j]
        cum_s[j] = acc_s

    d10_map = {str(d): int(gtok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)}
    ans_pos_list: list[list[int]] = []
    comp_pos_list: list[list[int]] = []
    ac_digit_pos: dict[int, dict[str, list[int]]] = {}
    ac_line_pos: dict[int, dict[str, list[int]]] = {}
    ac_digit_u: dict[int, dict[str, int]] = {}
    for li_idx, g in enumerate(flat_gidx):
        rr = records[g]
        ids = rr["ids_pri"]
        end_p = max(1, len(ids) - 3)
        ab = gtok.encode(str(rr["ans_str"]).strip(), add_special_tokens=False)
        cb = gtok.encode(str(rr["comp_str"]).strip(), add_special_tokens=False)
        aset = {int(rr["ans_tid"])} | ({int(ab[0])} if len(ab) == 1 else set())
        cset = {int(rr["comp_tid"])} | ({int(cb[0])} if len(cb) == 1 else set())
        ans_pos_list.append(_find_cand_positions(ids, aset, end_p))
        comp_pos_list.append(_find_cand_positions(ids, cset, end_p))
        if rr["slice"] in ("c2:alias_chain:A", "c2:alias_chain:B"):
            fm = rr["slice"][-1]
            pm = parse_alias_chain(raw_prompts[g], fm, str(rr["ans_str"]), str(rr["comp_str"]))
            ac_digit_pos[li_idx] = {rk: _find_cand_positions(ids, {d10_map[pm[rk]]}, end_p) for rk in AC_DIGIT_ROLES}
            ac_digit_u[li_idx] = {rk: tid_to_u[d10_map[pm[rk]]] for rk in AC_DIGIT_ROLES}
            ac_line_pos[li_idx] = locate_alias_chain_line_tokens(gtok, ids, pm)

    union_heads: list[tuple[int, int]] = sorted(set(CHAT_OWN) | set(CTRL_CHAT_OWN) | set(BASE_HEADS) | set(CTRL_BASE_HEADS))
    order = sorted(range(N), key=lambda k: seq_lens[k])

    def _run_pass(target_heads: list[tuple[int, int]], capture_x0: bool = False) -> dict[str, Any]:
        t_layers = sorted({li for li, _ in target_heads})
        t_by_l: dict[int, list[int]] = {}
        for li, hi in target_heads:
            t_by_l.setdefault(li, []).append(hi)
        h_to_idx = {lh: k for k, lh in enumerate(target_heads)}
        H = len(target_heads)

        alpha_buf = np.zeros((H, N, max_L), dtype=np.float16)
        dla_raw_buf = np.empty((H, N, len(all_cand_union)), dtype=np.float32)
        dla_cap_buf = np.empty((H, N, len(all_cand_union)), dtype=np.float32)
        q_buf = {(li, hi): np.empty((N, int(layers[li].self_attn.head_dim)), dtype=np.float32) for li, hi in target_heads}
        x0_buf = {li: np.empty((N, int(W_lm.shape[1])), dtype=np.float32) for li in t_layers} if capture_x0 else {}
        pred_full_ok = np.empty(N, dtype=bool)
        max_pa_err = max_fn_err = 0.0

        cur_b: list[int] = []
        cur_lp: Any = None
        cur_bar: Any = None
        tmp_z: dict[int, Any] = {}
        tmp_inv_pa: dict[int, Any] = {}
        tmp_pa_out: dict[int, Any] = {}
        tmp_h34_in: dict[str, Any] = {}
        tmp_h34_out: dict[str, Any] = {}

        hooks = []
        for li in t_layers:
            sa = layers[li].self_attn
            hd = int(sa.head_dim)
            hs = t_by_l[li]

            def _mk_q(layer_i: int, h_list: list[int], hdim: int, cap_x: bool):
                def _post(_m, args, out):
                    if cap_x:
                        x0_buf[layer_i][cur_b] = args[0][cur_bar, cur_lp, :].detach().float().cpu().numpy()
                    qt = out[cur_bar, cur_lp, :].detach().float().view(len(cur_b), N_Q_HEADS, hdim)
                    for hi in h_list:
                        q_buf[(layer_i, hi)][cur_b] = qt[:, hi, :].cpu().numpy()
                return _post

            def _mk_a(layer_i: int, h_list: list[int]):
                def _post(_m, _args, ret):
                    row_a = ret[1][cur_bar, :, cur_lp, :].detach().to(torch.float16).cpu().numpy()
                    lb = row_a.shape[2]
                    for hi in h_list:
                        alpha_buf[h_to_idx[(layer_i, hi)], cur_b, :lb] = row_a[:, hi, :]
                return _post

            def _mk_o(layer_i: int):
                def _pre(_m, args):
                    tmp_z[layer_i] = args[0][cur_bar, cur_lp, :].detach().float()
                return _pre

            def _mk_pa(layer_i: int):
                paln = layers[layer_i].post_attention_layernorm
                eps_p = float(getattr(paln, "eps", getattr(paln, "variance_epsilon", 1e-6)))
                def _post(_m, args, out):
                    pin = args[0][cur_bar, cur_lp, :].detach().float()
                    tmp_pa_out[layer_i] = out[cur_bar, cur_lp, :].detach().float()
                    tmp_inv_pa[layer_i] = torch.rsqrt(pin.pow(2).mean(dim=-1, keepdim=True) + eps_p)
                return _post

            hooks.append(sa.q_proj.register_forward_hook(_mk_q(li, hs, hd, capture_x0)))
            hooks.append(sa.register_forward_hook(_mk_a(li, hs)))
            hooks.append(sa.o_proj.register_forward_pre_hook(_mk_o(li)))
            hooks.append(layers[li].post_attention_layernorm.register_forward_hook(_mk_pa(li)))

        def _fn_hk(_m, args, out):
            tmp_h34_in["x"] = args[0][cur_bar, cur_lp, :].detach().float()
            tmp_h34_out["y"] = out[cur_bar, cur_lp, :].detach().float()
        hooks.append(norm.register_forward_hook(_fn_hk))

        prev_impl = gp_mod.set_gemma_attn_impl(model, "eager")
        try:
            with torch.inference_mode():
                for st in range(0, N, batch_size):
                    cur_b = order[st : st + batch_size]
                    seqs = [id_lists[k] for k in cur_b]
                    inp, att = gp_mod.make_padded_batch(seqs, PAD_ID, dev)
                    cur_lp = torch.tensor([len(s) - 1 for s in seqs], dtype=torch.long, device=dev)
                    cur_bar = torch.arange(len(cur_b), device=dev)
                    hs_last = lm(input_ids=inp, attention_mask=att, use_cache=False).last_hidden_state
                    h_r = hs_last[cur_bar, cur_lp, :]

                    h34 = tmp_h34_in["x"]
                    inv_fn = torch.rsqrt(h34.pow(2).mean(dim=-1, keepdim=True) + eps_fn)
                    if st == 0:
                        fn_rec = h34 * inv_fn * w_fn
                        max_fn_err = max(max_fn_err, float(((fn_rec - tmp_h34_out["y"]).norm() / tmp_h34_out["y"].norm().clamp(min=1e-8)).item()))
                    z_u = F.linear(h_r.to(W_lm.dtype), W_lm[cand_t]).float()
                    jac_u = 1.0 - torch.tanh(z_u / softcap).pow(2)
                    lg_full = gp_mod.apply_softcap(F.linear(h_r.to(W_lm.dtype), W_lm).float(), softcap)
                    t1_full = lg_full.argmax(dim=-1).cpu().tolist()
                    for j, ok_i in enumerate(cur_b):
                        pred_full_ok[ok_i] = int(t1_full[j]) == ans_tids[ok_i]

                    for li in t_layers:
                        sa = layers[li].self_attn
                        hd = int(sa.head_dim)
                        op_w = sa.o_proj.weight.detach().float().view(W_lm.shape[1], N_Q_HEADS, hd)
                        w_pa = layers[li].post_attention_layernorm.weight.detach().float()
                        z_l = tmp_z[li].view(len(cur_b), N_Q_HEADS, hd)
                        inv_p = tmp_inv_pa[li]
                        if st == 0:
                            full_u = torch.einsum("bhd,ohd->bo", z_l, op_w)
                            rec_pa = full_u * inv_p * w_pa
                            max_pa_err = max(max_pa_err, float(((rec_pa - tmp_pa_out[li]).norm() / tmp_pa_out[li].norm().clamp(min=1e-8)).item()))
                        cs = cum_s[li]
                        for hi in t_by_l[li]:
                            uh = z_l[:, hi, :] @ op_w[:, hi, :].T
                            pr = ((uh * inv_p * w_pa * cs) * inv_fn * w_fn) @ W_u.T
                            ki = h_to_idx[(li, hi)]
                            dla_raw_buf[ki, cur_b] = pr.cpu().numpy()
                            dla_cap_buf[ki, cur_b] = (pr * jac_u).cpu().numpy()

                    tmp_z.clear(); tmp_inv_pa.clear(); tmp_pa_out.clear(); tmp_h34_in.clear(); tmp_h34_out.clear()
                    del inp, att, hs_last, h_r, z_u, jac_u, lg_full
        finally:
            for hk in hooks:
                hk.remove()
            gp_mod.set_gemma_attn_impl(model, prev_impl if isinstance(prev_impl, str) else "sdpa")

        assert max_pa_err < 2e-2 and max_fn_err < 2e-2, (max_pa_err, max_fn_err)
        assert abs(float(alpha_buf[0, 0].astype(np.float32).sum()) - 1.0) < 2e-2, float(alpha_buf[0, 0].sum())
        return {
            "h_to_idx": h_to_idx, "alpha": alpha_buf, "dla_raw": dla_raw_buf, "dla_cap": dla_cap_buf,
            "q": q_buf, "x0": x0_buf, "pred_full_ok": pred_full_ok,
            "max_pa_err": round(max_pa_err, 6), "max_fn_err": round(max_fn_err, 6),
        }

    print(f"[TEST A BASELINE] Eager pass on {N} items ({len(AUDIT_34_CELLS)} cells), {len(union_heads)} union heads...", flush=True)
    t0 = time.time()
    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    base = _run_pass(union_heads, capture_x0=True)
    print(f"  [BASE OK] pa_err={base['max_pa_err']} fn_err={base['max_fn_err']} ({time.time()-t0:.1f}s)", flush=True)

    def _cand_attn_vec(a_row: np.ndarray, pos_list: list[list[int]]) -> np.ndarray:
        out = np.zeros(len(pos_list), dtype=np.float32)
        for i, ps in enumerate(pos_list):
            if ps:
                out[i] = float(a_row[i, ps].astype(np.float32).sum())
        return out

    base_attn_ans = {lh: _cand_attn_vec(base["alpha"][base["h_to_idx"][lh]], ans_pos_list) for lh in union_heads}
    base_attn_comp = {lh: _cand_attn_vec(base["alpha"][base["h_to_idx"][lh]], comp_pos_list) for lh in union_heads}

    def _centered_dla(dla_arr: np.ndarray, st: int, en: int, cls_u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sub = dla_arr[st:en]
        mu_c = sub[:, cls_u].mean(axis=1)
        ix = np.arange(en - st)
        return sub[ix, ans_u[st:en]] - mu_c, sub[ix, comp_u[st:en]] - mu_c

    # Untouched per-head direct push on alias_chain:A/B for CHAT_OWN & CTRL_CHAT_OWN (14:53 PT Sec 2!)
    unt_ac_head_dla: dict[str, Any] = {}
    for fm in ("A", "B"):
        cn = f"c2:alias_chain:{fm}"
        st, en = cell_spans[cn]
        clsu = cell_cls_u[cn]
        ok_m = base["pred_full_ok"][st:en]
        hd_map: dict[str, Any] = {}
        for lh in sorted(set(CHAT_OWN) | set(CTRL_CHAT_OWN)):
            bi = base["h_to_idx"][lh]
            sub_r = base["dla_raw"][bi, st:en]
            sub_c = base["dla_cap"][bi, st:en]
            mur = sub_r[:, clsu].mean(axis=1)
            muc = sub_c[:, clsu].mean(axis=1)
            d_all = {}
            for rk in AC_DIGIT_ROLES:
                uidx = np.asarray([ac_digit_u[i][rk] for i in range(st, en)], dtype=np.int64)
                ix = np.arange(en - st)
                vr = sub_r[ix, uidx] - mur
                vc = sub_c[ix, uidx] - muc
                d_all[rk] = {
                    "raw_all": round(float(vr.mean()), 5),
                    "cap_all": round(float(vc.mean()), 5),
                    "cap_right": round(float(vc[ok_m].mean()), 5) if ok_m.any() else None,
                    "cap_wrong": round(float(vc[~ok_m].mean()), 5) if (~ok_m).any() else None,
                }
            hd_map[f"L{lh[0]}H{lh[1]}"] = d_all
        unt_ac_head_dla[cn] = hd_map

    # Precompute baseline alias_chain line-level & digit-level attention per head
    def _ac_span_means(a_row: np.ndarray, st: int, en: int, pos_dict: dict[int, dict[str, list[int]]], roles: tuple[str, ...]) -> dict[str, np.ndarray]:
        return {
            rk: np.asarray([float(a_row[i, pos_dict[i][rk]].astype(np.float32).sum()) for i in range(st, en)], dtype=np.float32)
            for rk in roles
        }

    base_ac_line = {
        (cn, lh): _ac_span_means(base["alpha"][base["h_to_idx"][lh]], *cell_spans[cn], ac_line_pos, AC_LINE_ROLES)
        for cn in ("c2:alias_chain:A", "c2:alias_chain:B")
        for lh in union_heads
    }
    base_ac_dig = {
        (cn, lh): _ac_span_means(base["alpha"][base["h_to_idx"][lh]], *cell_spans[cn], ac_digit_pos, AC_DIGIT_ROLES)
        for cn in ("c2:alias_chain:A", "c2:alias_chain:B")
        for lh in union_heads
    }

    group_testa: dict[str, Any] = {}
    step4a_rw: dict[str, Any] = {}
    ac_line_shifts: dict[str, Any] = {
        cn: {
            "untouched_by_head": {
                f"L{l}H{h}": {rk: round(float(base_ac_line[(cn, (l, h))][rk].mean()), 5) for rk in AC_LINE_ROLES}
                for l, h in union_heads
            },
            "groups": {},
        }
        for cn in ("c2:alias_chain:A", "c2:alias_chain:B")
    }
    ac_dig_shifts: dict[str, Any] = {
        cn: {
            "untouched_by_head": {
                f"L{l}H{h}": {rk: round(float(base_ac_dig[(cn, (l, h))][rk].mean()), 5) for rk in AC_DIGIT_ROLES}
                for l, h in union_heads
            },
            "groups": {},
        }
        for cn in ("c2:alias_chain:A", "c2:alias_chain:B")
    }

    for gi, (gn, src, heads) in enumerate(ALL_10_GROUPS, 1):
        tg = time.time()
        ddir = step2_dir if src == "step2" else partc_dir
        h_list = list(heads)
        stat_keys = (
            "unt_acc", "rep_acc", "acc_drop",
            "base_attn_ans", "base_attn_comp", "base_attn_cand",
            "base_dla_cap_ans", "base_dla_cap_comp", "base_dla_cap_margin",
            "base_abs_dla_cap_ans", "base_abs_dla_cap_margin", "base_dla_raw_margin",
            "delta_q_base_x", "delta_q_full", "delta_alpha",
            "delta_dla_cap_ans", "delta_dla_cap_comp", "delta_dla_cap_margin",
            "abs_delta_dla_cap_ans", "abs_delta_dla_cap_comp", "abs_delta_dla_cap_margin",
            "abs_delta_dla_raw_margin",
        )
        per_cell_acc = {cn: {k: [] for k in stat_keys} for cn in AUDIT_34_CELLS}
        rw_acc = {cn: {k: [] for k in ("n_right", "n_wrong", "r_attn_ans", "r_attn_comp", "w_attn_ans", "w_attn_comp")} for cn in AUDIT_34_CELLS}
        ls_acc = {cn: {rk: {"base": [], "edit": [], "signed_delta": [], "abs_delta": []} for rk in AC_LINE_ROLES} for cn in ("c2:alias_chain:A", "c2:alias_chain:B")}
        ds_acc = {cn: {rk: {"base": [], "edit": [], "signed_delta": [], "abs_delta": []} for rk in AC_DIGIT_ROLES} for cn in ("c2:alias_chain:A", "c2:alias_chain:B")}
        ls_head_acc = {cn: {f"L{l}H{h}": {rk: [] for rk in AC_LINE_ROLES} for l, h in h_list} for cn in ("c2:alias_chain:A", "c2:alias_chain:B")}

        for s in SEEDS_3:
            dp = ddir / f"delta_{gn}_s{s}.pt"
            pay = torch.load(dp, map_location="cpu", weights_only=True)
            dq_map = {tuple(map(int, k.split(":"))): v.float().numpy() for k, v in pay["dq"].items()}
            old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dp)
            ed = _run_pass(h_list, capture_x0=False)
            old_s2.restore_q_weights_any_hd(lm, orig_snap)

            dq_bx, dq_fl, d_alp, e_aa, e_ac = {}, {}, {}, {}, {}
            for lh in h_list:
                li, _ = lh
                q0, qe = base["q"][lh], ed["q"][lh]
                q0_n = np.linalg.norm(q0, axis=1).clip(min=1e-8)
                dq_bx[lh] = np.linalg.norm(base["x0"][li] @ dq_map[lh].T, axis=1) / q0_n
                dq_fl[lh] = np.linalg.norm(qe - q0, axis=1) / q0_n
                a0 = base["alpha"][base["h_to_idx"][lh]].astype(np.float32)
                ae = ed["alpha"][ed["h_to_idx"][lh]].astype(np.float32)
                d_alp[lh] = 0.5 * np.abs(ae - a0).sum(axis=1)
                e_aa[lh] = _cand_attn_vec(ae, ans_pos_list)
                e_ac[lh] = _cand_attn_vec(ae, comp_pos_list)

            for cn in AUDIT_34_CELLS:
                st, en = cell_spans[cn]
                clsu = cell_cls_u[cn]
                u_acc = float(base["pred_full_ok"][st:en].mean())
                r_ok = ed["pred_full_ok"][st:en]
                r_acc = float(r_ok.mean())
                pc = per_cell_acc[cn]
                pc["unt_acc"].append(u_acc); pc["rep_acc"].append(r_acc); pc["acc_drop"].append(u_acc - r_acc)
                pc["base_attn_ans"].append(float(np.mean([base_attn_ans[lh][st:en].mean() for lh in h_list])))
                pc["base_attn_comp"].append(float(np.mean([base_attn_comp[lh][st:en].mean() for lh in h_list])))
                pc["base_attn_cand"].append(float(np.mean([(base_attn_ans[lh][st:en] + base_attn_comp[lh][st:en]).mean() for lh in h_list])))
                pc["delta_q_base_x"].append(float(np.mean([dq_bx[lh][st:en].mean() for lh in h_list])))
                pc["delta_q_full"].append(float(np.mean([dq_fl[lh][st:en].mean() for lh in h_list])))
                pc["delta_alpha"].append(float(np.mean([d_alp[lh][st:en].mean() for lh in h_list])))

                bca, bcc, brm, dca, dcc, drm = [], [], [], [], [], []
                for lh in h_list:
                    b0a, b0c = _centered_dla(base["dla_cap"][base["h_to_idx"][lh]], st, en, clsu)
                    e0a, e0c = _centered_dla(ed["dla_cap"][ed["h_to_idx"][lh]], st, en, clsu)
                    bra, brc = _centered_dla(base["dla_raw"][base["h_to_idx"][lh]], st, en, clsu)
                    era, erc = _centered_dla(ed["dla_raw"][ed["h_to_idx"][lh]], st, en, clsu)
                    bca.append(b0a); bcc.append(b0c); brm.append(bra - brc)
                    dca.append(e0a - b0a); dcc.append(e0c - b0c); drm.append((era - erc) - (bra - brc))
                sbca, sbcc = np.sum(bca, axis=0), np.sum(bcc, axis=0)
                sdca, sdcc = np.sum(dca, axis=0), np.sum(dcc, axis=0)
                sbcm, sdcm = sbca - sbcc, sdca - sdcc
                pc["base_dla_cap_ans"].append(float(sbca.mean()))
                pc["base_dla_cap_comp"].append(float(sbcc.mean()))
                pc["base_dla_cap_margin"].append(float(sbcm.mean()))
                pc["base_abs_dla_cap_ans"].append(float(np.abs(sbca).mean()))
                pc["base_abs_dla_cap_margin"].append(float(np.abs(sbcm).mean()))
                pc["base_dla_raw_margin"].append(float(np.sum(brm, axis=0).mean()))
                pc["delta_dla_cap_ans"].append(float(sdca.mean()))
                pc["delta_dla_cap_comp"].append(float(sdcc.mean()))
                pc["delta_dla_cap_margin"].append(float(sdcm.mean()))
                pc["abs_delta_dla_cap_ans"].append(float(np.abs(sdca).mean()))
                pc["abs_delta_dla_cap_comp"].append(float(np.abs(sdcc).mean()))
                pc["abs_delta_dla_cap_margin"].append(float(np.abs(sdcm).mean()))
                pc["abs_delta_dla_raw_margin"].append(float(np.abs(np.sum(drm, axis=0)).mean()))

                ma = np.mean([e_aa[lh][st:en] for lh in h_list], axis=0)
                mc = np.mean([e_ac[lh][st:en] for lh in h_list], axis=0)
                nr, nw = int(r_ok.sum()), int((~r_ok).sum())
                rw_acc[cn]["n_right"].append(nr); rw_acc[cn]["n_wrong"].append(nw)
                if nr > 0:
                    rw_acc[cn]["r_attn_ans"].append(float(ma[r_ok].mean()))
                    rw_acc[cn]["r_attn_comp"].append(float(mc[r_ok].mean()))
                if nw > 0:
                    rw_acc[cn]["w_attn_ans"].append(float(ma[~r_ok].mean()))
                    rw_acc[cn]["w_attn_comp"].append(float(mc[~r_ok].mean()))

            # Line-level & digit-level delta_alpha on alias_chain:A/B (mean across trained heads + per head)
            for cn in ("c2:alias_chain:A", "c2:alias_chain:B"):
                st, en = cell_spans[cn]
                ed_l = {lh: _ac_span_means(ed["alpha"][ed["h_to_idx"][lh]], st, en, ac_line_pos, AC_LINE_ROLES) for lh in h_list}
                ed_d = {lh: _ac_span_means(ed["alpha"][ed["h_to_idx"][lh]], st, en, ac_digit_pos, AC_DIGIT_ROLES) for lh in h_list}
                for rk in AC_LINE_ROLES:
                    bv = np.mean([base_ac_line[(cn, lh)][rk] for lh in h_list], axis=0)
                    ev = np.mean([ed_l[lh][rk] for lh in h_list], axis=0)
                    ls_acc[cn][rk]["base"].append(float(bv.mean()))
                    ls_acc[cn][rk]["edit"].append(float(ev.mean()))
                    ls_acc[cn][rk]["signed_delta"].append(float((ev - bv).mean()))
                    ls_acc[cn][rk]["abs_delta"].append(float(np.mean([np.abs(ed_l[lh][rk] - base_ac_line[(cn, lh)][rk]).mean() for lh in h_list])))
                    for lh in h_list:
                        ls_head_acc[cn][f"L{lh[0]}H{lh[1]}"][rk].append(float((ed_l[lh][rk] - base_ac_line[(cn, lh)][rk]).mean()))
                for rk in AC_DIGIT_ROLES:
                    bv = np.mean([base_ac_dig[(cn, lh)][rk] for lh in h_list], axis=0)
                    ev = np.mean([ed_d[lh][rk] for lh in h_list], axis=0)
                    ds_acc[cn][rk]["base"].append(float(bv.mean()))
                    ds_acc[cn][rk]["edit"].append(float(ev.mean()))
                    ds_acc[cn][rk]["signed_delta"].append(float((ev - bv).mean()))
                    ds_acc[cn][rk]["abs_delta"].append(float(np.mean([np.abs(ed_d[lh][rk] - base_ac_dig[(cn, lh)][rk]).mean() for lh in h_list])))
            del ed, dq_bx, dq_fl, d_alp, e_aa, e_ac

        pcm = {cn: {k: round(float(np.mean(vs)), 5) for k, vs in d.items()} for cn, d in per_cell_acc.items()}
        pks = (
            "base_attn_ans", "base_attn_cand", "base_abs_dla_cap_ans", "base_abs_dla_cap_margin",
            "base_dla_cap_margin", "delta_q_base_x", "delta_q_full", "delta_alpha",
            "abs_delta_dla_cap_ans", "abs_delta_dla_cap_comp", "abs_delta_dla_cap_margin", "abs_delta_dla_raw_margin",
        )
        drops28 = [pcm[c]["acc_drop"] for c in TESTA_28_CELLS]
        sp28 = {pk: safe_spearman(drops28, [pcm[c][pk] for c in TESTA_28_CELLS]) for pk in pks}
        sp28["neg_delta_dla_cap_margin"] = safe_spearman(drops28, [-pcm[c]["delta_dla_cap_margin"] for c in TESTA_28_CELLS])
        c27 = [c for c in TESTA_28_CELLS if pcm[c]["unt_acc"] >= 0.05]
        drops27 = [pcm[c]["acc_drop"] for c in c27]
        sp27 = {pk: safe_spearman(drops27, [pcm[c][pk] for c in c27]) for pk in ("base_attn_cand", "delta_q_base_x", "delta_alpha", "abs_delta_dla_cap_margin")}
        sp27["neg_delta_dla_cap_margin"] = safe_spearman(drops27, [-pcm[c]["delta_dla_cap_margin"] for c in c27])

        group_testa[gn] = {
            "heads": [f"L{l}H{h}" for l, h in h_list],
            "spearman_28_families": sp28,
            "spearman_27_excl_lt005_floor": sp27,
            "per_cell_3seed_mean": pcm,
        }
        step4a_rw[gn] = {
            cn: {
                "total_right_480": int(sum(d["n_right"])),
                "total_wrong_480": int(sum(d["n_wrong"])),
                "right_attn_ans": round(float(np.mean(d["r_attn_ans"])), 5) if d["r_attn_ans"] else None,
                "right_attn_comp": round(float(np.mean(d["r_attn_comp"])), 5) if d["r_attn_comp"] else None,
                "wrong_attn_ans": round(float(np.mean(d["w_attn_ans"])), 5) if d["w_attn_ans"] else None,
                "wrong_attn_comp": round(float(np.mean(d["w_attn_comp"])), 5) if d["w_attn_comp"] else None,
            }
            for cn, d in rw_acc.items()
        }
        for cn in ("c2:alias_chain:A", "c2:alias_chain:B"):
            ac_line_shifts[cn]["groups"][gn] = {
                "mean_across_trained_heads": {rk: {mk: round(float(np.mean(vs)), 5) for mk, vs in md.items()} for rk, md in ls_acc[cn].items()},
                "per_head_signed_delta": {hnm: {rk: round(float(np.mean(vs)), 5) for rk, vs in rmap.items()} for hnm, rmap in ls_head_acc[cn].items()},
            }
            ac_dig_shifts[cn]["groups"][gn] = {
                rk: {mk: round(float(np.mean(vs)), 5) for mk, vs in md.items()} for rk, md in ds_acc[cn].items()
            }
        print(
            f"  [TEST A {gi:2d}/10 {gn:18s}] rho28: dq={sp28['delta_q_base_x']['rho']} da={sp28['delta_alpha']['rho']} "
            f"|dDLA|={sp28['abs_delta_dla_cap_margin']['rho']} (-dDLA={sp28['neg_delta_dla_cap_margin']['rho']}) "
            f"| acA d_src={ac_line_shifts['c2:alias_chain:A']['groups'][gn]['mean_across_trained_heads']['chain_source_line']['signed_delta']:+.4f} "
            f"d_askLit={ac_line_shifts['c2:alias_chain:A']['groups'][gn]['mean_across_trained_heads']['asked_prior_lit_line']['signed_delta']:+.4f} "
            f"d_askAli={ac_line_shifts['c2:alias_chain:A']['groups'][gn]['mean_across_trained_heads']['asked_alias_line']['signed_delta']:+.4f} ({time.time()-tg:.1f}s)",
            flush=True,
        )

    pooled_sp = {}
    for pname, glist in (
        ("pair1_NARROW_and_CTRL", ("NARROW", "CTRL_NARROW")),
        ("pairs_1_3_NARROW_BROAD_and_CTRLS", ("NARROW", "CTRL_NARROW", "BROAD", "CTRL_BROAD")),
        ("all_10_groups_5_pairs", tuple(g for g, _, _ in ALL_10_GROUPS)),
    ):
        ys = [group_testa[g]["per_cell_3seed_mean"][c]["acc_drop"] for g in glist for c in TESTA_28_CELLS]
        pooled_sp[pname] = {
            pk: safe_spearman(ys, [group_testa[g]["per_cell_3seed_mean"][c][pk] for g in glist for c in TESTA_28_CELLS])
            for pk in ("base_attn_ans", "base_attn_cand", "base_abs_dla_cap_margin", "delta_q_base_x", "delta_q_full", "delta_alpha", "abs_delta_dla_cap_margin")
        }
        pooled_sp[pname]["neg_delta_dla_cap_margin"] = safe_spearman(
            ys, [-group_testa[g]["per_cell_3seed_mean"][c]["delta_dla_cap_margin"] for g in glist for c in TESTA_28_CELLS]
        )

    del base
    return {
        "layer_scalars": {str(li): round(l_scalars[li], 6) for li in (24, 27, 29, 30, 31, 32, 33, 34)},
        "cum_layer_scalars_to_L34": {str(li): round(cum_s[li], 6) for li in (24, 27, 29, 30, 31, 32, 33, 34)},
        "testa_28_unique_cells": TESTA_28_CELLS,
        "untouched_alias_chain_per_head_dla": unt_ac_head_dla,
        "alias_chain_line_level_delta_alpha": ac_line_shifts,
        "alias_chain_digit_level_delta_alpha": ac_dig_shifts,
        "groups": group_testa,
        "pooled_spearman_companions": pooled_sp,
        "step4a_head_attention_right_vs_wrong": step4a_rw,
    }


def run_gpu_untouched_alias_chain_zero_ablation(
    lm: Any,
    layers: Any,
    W_lm: Any,
    softcap: float,
    orig_snap: dict[str, Any],
    records: list[dict[str, Any]],
    slice_indices: dict[str, list[int]],
    raw_prompts: list[str],
    gtok: Any,
) -> dict[str, Any]:
    """Untouched model zero-ablation on alias_chain:A/B (CHAT_OWN, CTRL_CHAT_OWN, 5 random L15..L34 sets)."""
    d10_tids = [int(gtok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)]
    tid_to_digit = {tid: str(d) for d, tid in enumerate(d10_tids)}
    rand_sets = sample_random_l15_34_sets(SEED_RAND_ABL, 5, 3)

    conds: list[tuple[str, list[tuple[int, int]]]] = [
        ("untouched_none", []),
        ("CHAT_OWN", list(CHAT_OWN)),
        ("CTRL_CHAT_OWN", list(CTRL_CHAT_OWN)),
    ] + [(f"rand_{i+1}", rs) for i, rs in enumerate(rand_sets)]

    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    out: dict[str, Any] = {
        "seed": SEED_RAND_ABL,
        "caveat": "Zeroing effects are lower bounds due to self-repair; a cell that survives zeroing means 'not needed alone', not 'not involved'.",
        "random_sets_L15_34": {f"rand_{i+1}": [f"L{l}H{h}" for l, h in rs] for i, rs in enumerate(rand_sets)},
        "cells": {},
    }

    for fm in ("A", "B"):
        cn = f"c2:alias_chain:{fm}"
        ix = slice_indices[cn]
        ids = [records[i]["ids_pri"] for i in ix]
        ans = np.asarray([int(records[i]["ans_tid"]) for i in ix], dtype=np.int64)
        pm = [parse_alias_chain(raw_prompts[i], fm, str(records[i]["ans_str"]), str(records[i]["comp_str"])) for i in ix]
        c_res: dict[str, Any] = {}
        base_acc = None
        for cname, hlist in conds:
            hooks = []
            by_l: dict[int, list[int]] = {}
            for li, hi in hlist:
                by_l.setdefault(li, []).append(hi)
            for li, hs in by_l.items():
                hd = int(layers[li].self_attn.head_dim)
                def _mk(h_idx_list: list[int], hdim: int):
                    def _pre(_m, args):
                        x = args[0].clone()
                        for hi in h_idx_list:
                            x[:, :, hi * hdim : (hi + 1) * hdim] = 0.0
                        return (x,) + args[1:]
                    return _pre
                hooks.append(layers[li].self_attn.o_proj.register_forward_pre_hook(_mk(hs, hd)))
            try:
                t1, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, ids, PAD_ID, d10_tids, batch_size=32)
            finally:
                for hk in hooks:
                    hk.remove()
            acc = float((t1 == ans).mean())
            if cname == "untouched_none":
                base_acc = acc
            assert base_acc is not None
            cl7 = classify_alias_chain_7class(t1, pm, tid_to_digit)
            c_res[cname] = {
                "heads": [f"L{l}H{h}" for l, h in hlist],
                "acc": round(acc, 5),
                "drop_vs_untouched": round(base_acc - acc, 5),
                "class7_frac_all": cl7["frac_of_all"],
                "modal_wrong_class": cl7["modal_wrong_class"],
            }
        r_drops = [c_res[f"rand_{i+1}"]["drop_vs_untouched"] for i in range(5)]
        med_r = float(np.median(r_drops))
        c_res["summary"] = {
            "base_acc": round(base_acc, 5),
            "CHAT_OWN_drop": c_res["CHAT_OWN"]["drop_vs_untouched"],
            "CTRL_CHAT_OWN_drop": c_res["CTRL_CHAT_OWN"]["drop_vs_untouched"],
            "rand5_drops": r_drops,
            "rand5_median_drop": round(med_r, 5),
            "CHAT_OWN_minus_rand_median_drop": round(c_res["CHAT_OWN"]["drop_vs_untouched"] - med_r, 5),
        }
        out["cells"][cn] = c_res
        print(
            f"[ZERO-ABL {cn}] base={base_acc:.3f} CHAT_OWN={c_res['CHAT_OWN']['acc']:.3f}(drop={c_res['CHAT_OWN']['drop_vs_untouched']:+.3f}) "
            f"CTRL={c_res['CTRL_CHAT_OWN']['acc']:.3f}(drop={c_res['CTRL_CHAT_OWN']['drop_vs_untouched']:+.3f}) "
            f"rand_med_drop={med_r:+.3f} ({r_drops})",
            flush=True,
        )
    return out


def run_gpu_m4_and_cinc_qnear(
    model: Any,
    lm: Any,
    layers: Any,
    norm: Any,
    W_lm: Any,
    softcap: float,
    orig_snap: dict[str, Any],
    records: list[dict[str, Any]],
    slice_indices: dict[str, list[int]],
    raw_prompts: list[str],
    gtok: Any,
    step2_dir: Path,
    dev: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """M4 damper screen (same screen as c926bd56) + M4 comparison + c2:compute_inc:A Q_NEAR audit."""
    import torch
    import torch.nn.functional as F

    d10_tids = [int(gtok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)]
    tid_to_digit = {tid: str(d) for d, tid in enumerate(d10_tids)}
    d10_t = torch.tensor(d10_tids, dtype=torch.long, device=dev)
    W_d10 = W_lm[d10_t].detach().float()
    w_fn = norm.weight.detach().float().to(dev)
    eps_fn = float(getattr(norm, "eps", getattr(norm, "variance_epsilon", 1e-6)))
    n_layers = len(layers)
    l_scalars = [float(layers[j].layer_scalar.detach().float().item()) for j in range(n_layers)]
    cum_s = [1.0] * n_layers
    acc_s = 1.0
    for j in range(n_layers - 1, -1, -1):
        acc_s *= l_scalars[j]
        cum_s[j] = acc_s

    # 1. c2:compute_inc:A under Q_NEAR (14:01 PT Sec 4)
    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    ci_ix = slice_indices["c2:compute_inc:A"]
    ci_qn_ids = [s0b_mod.encode_q_near(gtok, raw_prompts[i]) for i in ci_ix]
    ci_parsed = [parse_compute_inc_a(raw_prompts[i], str(records[i]["ans_str"]), str(records[i]["comp_str"])) for i in ci_ix]
    t1_ci_unt, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, ci_qn_ids, PAD_ID, d10_tids, batch_size=32)
    cinc_out: dict[str, Any] = {"untouched_chat_q_near": classify_compute_inc_qnear(t1_ci_unt, ci_parsed, tid_to_digit)}
    for gn in ("BROAD", "BASE_HEADS"):
        ps = []
        for s in SEEDS_3:
            old_s2.apply_gemma_delta_any_hd(lm, orig_snap, step2_dir / f"delta_{gn}_s{s}.pt")
            t1_s, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, ci_qn_ids, PAD_ID, d10_tids, batch_size=32)
            ps.append(t1_s)
            old_s2.restore_q_weights_any_hd(lm, orig_snap)
        cinc_out[f"{gn}_pooled_480"] = classify_compute_inc_qnear(np.concatenate(ps), ci_parsed * 3, tid_to_digit)
    print(f"[COMPUTE_INC Q_NEAR] unt={cinc_out['untouched_chat_q_near']['rollup_1401_classes_counts']}", flush=True)

    # 2. M4 screen & comparison (L24..L34, 88 heads)
    scan_layers = list(range(24, 35))
    sl_idx = {l: i for i, l in enumerate(scan_layers)}
    ll_idx = {l: i for i, l in enumerate(M4_LENS_LAYERS)}

    def _extract_l24_34(id_lists: list[list[int]], ans_d: list[int], comp_d: list[int], choosers: tuple[tuple[int, int], ...]) -> dict[str, Any]:
        nc = len(id_lists)
        ch_layers = sorted({l for l, _ in choosers})
        ch_a = np.zeros((len(choosers), nc), dtype=np.float32)
        ch_c = np.zeros((len(choosers), nc), dtype=np.float32)
        ch_map = {lh: i for i, lh in enumerate(choosers)}
        d10_raw = np.empty((len(scan_layers), N_Q_HEADS, nc, 10), dtype=np.float32)
        d10_cap = np.empty((len(scan_layers), N_Q_HEADS, nc, 10), dtype=np.float32)
        aa_all = np.zeros((len(scan_layers), N_Q_HEADS, nc), dtype=np.float32)
        ac_all = np.zeros((len(scan_layers), N_Q_HEADS, nc), dtype=np.float32)
        lens_lg = np.empty((len(M4_LENS_LAYERS), nc, 10), dtype=np.float32)
        picked_d = np.empty(nc, dtype=np.int64)
        pos_a = [_find_cand_positions(s, {d10_tids[ad]}, max(1, len(s) - 3)) for s, ad in zip(id_lists, ans_d)]
        pos_c = [_find_cand_positions(s, {d10_tids[cd]}, max(1, len(s) - 3)) for s, cd in zip(id_lists, comp_d)]

        cur_b: list[int] = []
        cur_lp: Any = None
        cur_bar: Any = None
        tmp_z, tmp_inv, tmp_h34 = {}, {}, {}
        hooks = []
        for li in scan_layers:
            sa = layers[li].self_attn
            def _mk_ah(layer_i: int):
                si = sl_idx[layer_i]
                def _post(_m, _a, ret):
                    aw = ret[1][cur_bar, :, cur_lp, :].detach().float().cpu().numpy()
                    for j, bi in enumerate(cur_b):
                        if pos_a[bi]:
                            aa_all[si, :, bi] = aw[j][:, pos_a[bi]].sum(axis=1)
                        if pos_c[bi]:
                            ac_all[si, :, bi] = aw[j][:, pos_c[bi]].sum(axis=1)
                        if layer_i in ch_layers:
                            for hi in range(N_Q_HEADS):
                                if (layer_i, hi) in ch_map:
                                    cm = ch_map[(layer_i, hi)]
                                    ch_a[cm, bi] = aa_all[si, hi, bi]
                                    ch_c[cm, bi] = ac_all[si, hi, bi]
                return _post
            def _mk_oh(layer_i: int):
                def _pre(_m, args):
                    tmp_z[layer_i] = args[0][cur_bar, cur_lp, :].detach().float()
                return _pre
            def _mk_pa(layer_i: int):
                paln = layers[layer_i].post_attention_layernorm
                eps_p = float(getattr(paln, "eps", getattr(paln, "variance_epsilon", 1e-6)))
                def _post(_m, args, _out):
                    tmp_inv[layer_i] = torch.rsqrt(args[0][cur_bar, cur_lp, :].detach().float().pow(2).mean(dim=-1, keepdim=True) + eps_p)
                return _post
            hooks.append(sa.register_forward_hook(_mk_ah(li)))
            hooks.append(sa.o_proj.register_forward_pre_hook(_mk_oh(li)))
            hooks.append(layers[li].post_attention_layernorm.register_forward_hook(_mk_pa(li)))

        for li in M4_LENS_LAYERS:
            def _mk_dl(layer_i: int):
                lli = ll_idx[layer_i]
                def _post(_m, _a, out):
                    ht = (out[0] if isinstance(out, tuple) else out)[cur_bar, cur_lp, :].detach().float()
                    inv = torch.rsqrt(ht.pow(2).mean(dim=-1, keepdim=True) + eps_fn)
                    lens_lg[lli, cur_b] = gp_mod.apply_softcap((ht * inv * w_fn) @ W_d10.T, softcap).cpu().numpy()
                return _post
            hooks.append(layers[li].register_forward_hook(_mk_dl(li)))

        def _fnh(_m, args, _out):
            tmp_h34["x"] = args[0][cur_bar, cur_lp, :].detach().float()
        hooks.append(norm.register_forward_hook(_fnh))

        prev = gp_mod.set_gemma_attn_impl(model, "eager")
        try:
            with torch.inference_mode():
                for st in range(0, nc, 32):
                    cur_b = list(range(st, min(nc, st + 32)))
                    seqs = [id_lists[k] for k in cur_b]
                    inp, att = gp_mod.make_padded_batch(seqs, PAD_ID, dev)
                    cur_lp = torch.tensor([len(s) - 1 for s in seqs], dtype=torch.long, device=dev)
                    cur_bar = torch.arange(len(cur_b), device=dev)
                    h_r = lm(input_ids=inp, attention_mask=att, use_cache=False).last_hidden_state[cur_bar, cur_lp, :]
                    z10 = F.linear(h_r.to(W_lm.dtype), W_lm[d10_t]).float()
                    picked_d[cur_b] = z10.argmax(dim=-1).cpu().numpy()
                    jac = 1.0 - torch.tanh(z10 / softcap).pow(2)
                    inv_fn = torch.rsqrt(tmp_h34["x"].pow(2).mean(dim=-1, keepdim=True) + eps_fn)
                    for li in scan_layers:
                        si = sl_idx[li]
                        sa = layers[li].self_attn
                        hd = int(sa.head_dim)
                        op_w = sa.o_proj.weight.detach().float().view(W_lm.shape[1], N_Q_HEADS, hd)
                        w_pa = layers[li].post_attention_layernorm.weight.detach().float()
                        zl = tmp_z[li].view(len(cur_b), N_Q_HEADS, hd)
                        ip, cs = tmp_inv[li], cum_s[li]
                        for hi in range(N_Q_HEADS):
                            uh = zl[:, hi, :] @ op_w[:, hi, :].T
                            pr = ((uh * ip * w_pa * cs) * inv_fn * w_fn) @ W_d10.T
                            pc = pr * jac
                            d10_raw[si, hi, cur_b] = (pr - pr.mean(dim=-1, keepdim=True)).cpu().numpy()
                            d10_cap[si, hi, cur_b] = (pc - pc.mean(dim=-1, keepdim=True)).cpu().numpy()
                    tmp_z.clear(); tmp_inv.clear(); tmp_h34.clear()
                    del inp, att, h_r, z10, jac
        finally:
            for hk in hooks:
                hk.remove()
            gp_mod.set_gemma_attn_impl(model, prev if isinstance(prev, str) else "sdpa")

        choose_a = ch_a.mean(axis=0) >= ch_c.mean(axis=0)
        ad_a, cd_a = np.asarray(ans_d, dtype=np.int64), np.asarray(comp_d, dtype=np.int64)
        return {
            "d10_raw": d10_raw, "d10_cap": d10_cap, "attn_a": aa_all, "attn_c": ac_all,
            "lens_lg": lens_lg, "picked_d": picked_d, "ans_d": ad_a, "comp_d": cd_a,
            "att_v": np.where(choose_a, ad_a, cd_a), "oth_v": np.where(choose_a, cd_a, ad_a),
            "frac_chooser_ans": round(float(choose_a.mean()), 5),
        }

    def _screen(form_key: str, choosers: tuple[tuple[int, int], ...]) -> dict[str, Any]:
        py_ix = slice_indices["s2a:python_assign_not_recent"]
        pr_ix = slice_indices["s2a:prose_ledger_not_recent"]
        d_py = _extract_l24_34([records[i][form_key] for i in py_ix], [int(records[i]["ans_str"]) for i in py_ix], [int(records[i]["comp_str"]) for i in py_ix], choosers)
        d_pr = _extract_l24_34([records[i][form_key] for i in pr_ix], [int(records[i]["ans_str"]) for i in pr_ix], [int(records[i]["comp_str"]) for i in pr_ix], choosers)
        rows = []
        ia = np.arange(len(py_ix))
        for si, li in enumerate(scan_layers):
            for hi in range(N_Q_HEADS):
                py_a = float(d_py["d10_raw"][si, hi, ia, d_py["att_v"]].mean())
                py_o = float(d_py["d10_raw"][si, hi, ia, d_py["oth_v"]].mean())
                pr_a = float(d_pr["d10_raw"][si, hi, ia, d_pr["att_v"]].mean())
                pr_o = float(d_pr["d10_raw"][si, hi, ia, d_pr["oth_v"]].mean())
                jc_a = 0.5 * (float(d_py["d10_cap"][si, hi, ia, d_py["att_v"]].mean()) + float(d_pr["d10_cap"][si, hi, ia, d_pr["att_v"]].mean()))
                rows.append({"head": f"L{li}H{hi}", "layer": li, "h": hi, "mean_c10_att": round(0.5 * (py_a + pr_a), 5), "py_c10_att": round(py_a, 5), "py_c10_oth": round(py_o, 5), "pr_c10_att": round(pr_a, 5), "pr_c10_oth": round(pr_o, 5), "mean_jac_att": round(jc_a, 5)})
        ra = sorted(rows, key=lambda r: r["mean_c10_att"])
        l29 = next(r for r in ra if r["head"] == "L29H0")
        return {"frac_chooser_ans_py": d_py["frac_chooser_ans"], "frac_chooser_ans_pr": d_pr["frac_chooser_ans"], "top10_L24_34": ra[:10], "top10_L30_34": [r for r in ra if r["layer"] >= 30][:10], "L29H0_row": l29, "L29H0_rank_of_88": ra.index(l29) + 1}

    print("[M4 SCREEN] Screening untouched chat L24..L34 (same c926bd56 metric)...", flush=True)
    scr_pri_chat = _screen("ids_pri", CHAT_OWN)
    scr_pri_base = _screen("ids_pri", BASE_HEADS)
    scr_raw_base = _screen("ids_raw", BASE_HEADS)
    print(f"  [M4 PRI TOP-5] {[(r['head'], r['mean_c10_att']) for r in scr_pri_chat['top10_L24_34'][:5]]} | L29H0={scr_pri_chat['L29H0_row']['mean_c10_att']} (#{scr_pri_chat['L29H0_rank_of_88']}/88)", flush=True)

    spot = sorted({(29, 0), *L34_C926_GROUP, *[(r["layer"], r["h"]) for r in scr_pri_chat["top10_L24_34"][:5]], *[(r["layer"], r["h"]) for r in scr_pri_chat["top10_L30_34"][:5]]})

    def _sum_m4(d: dict[str, Any]) -> dict[str, Any]:
        ix = np.arange(len(d["ans_d"]))
        pk, ad, cd = d["picked_d"], d["ans_d"], d["comp_d"]
        oth = np.where(pk == ad, cd, ad)
        ho = {}
        for li, hi in spot:
            si = sl_idx[li]
            aa, ac = d["attn_a"][si, hi], d["attn_c"][si, hi]
            apk = np.where(pk == ad, aa, np.where(pk == cd, ac, 0.0))
            ho[f"L{li}H{hi}"] = {
                "attn_right": round(float(aa.mean()), 5), "attn_comp": round(float(ac.mean()), 5), "attn_picked": round(float(apk.mean()), 5),
                "dla_raw_picked": round(float(d["d10_raw"][si, hi, ix, pk].mean()), 5), "dla_raw_other": round(float(d["d10_raw"][si, hi, ix, oth].mean()), 5),
                "dla_raw_right": round(float(d["d10_raw"][si, hi, ix, ad].mean()), 5), "dla_raw_comp": round(float(d["d10_raw"][si, hi, ix, cd].mean()), 5),
                "dla_cap_picked": round(float(d["d10_cap"][si, hi, ix, pk].mean()), 5), "dla_cap_other": round(float(d["d10_cap"][si, hi, ix, oth].mean()), 5),
            }
        ho["L34_c926_group_sum"] = {k: round(sum(ho[f"L{l}H{h}"][k] for l, h in L34_C926_GROUP), 5) for k in ("dla_raw_picked", "dla_raw_other", "dla_raw_right", "dla_raw_comp", "dla_cap_picked", "dla_cap_other")}
        lr = [float((d["lens_lg"][k][ix, ad] - d["lens_lg"][k][ix, cd]).mean()) for k in range(len(M4_LENS_LAYERS))]
        lp = [float((d["lens_lg"][k][ix, pk] - d["lens_lg"][k][ix, oth]).mean()) for k in range(len(M4_LENS_LAYERS))]
        al = [float((d["lens_lg"][k].argmax(axis=1) == ad).mean()) for k in range(len(M4_LENS_LAYERS))]
        return {"acc_10": float((pk == ad).mean()), "heads": ho, "lr": lr, "lp": lp, "al": al}

    m4_cmp = {}
    for mnm, dps in (("untouched", [None]), ("BROAD", [step2_dir / f"delta_BROAD_s{s}.pt" for s in SEEDS_3]), ("BASE_HEADS", [step2_dir / f"delta_BASE_HEADS_s{s}.pt" for s in SEEDS_3])):
        pc_s = {cn: [] for cn in M4_CELLS}
        for dp in dps:
            if dp is None:
                old_s2.restore_q_weights_any_hd(lm, orig_snap)
            else:
                old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dp)
            for cn in M4_CELLS:
                ix = slice_indices[cn]
                pc_s[cn].append(_sum_m4(_extract_l24_34([records[i]["ids_pri"] for i in ix], [int(records[i]["ans_str"]) for i in ix], [int(records[i]["comp_str"]) for i in ix], CHAT_OWN)))
            old_s2.restore_q_weights_any_hd(lm, orig_snap)
        mo = {}
        for cn in M4_CELLS:
            ss = pc_s[cn]
            ha = {hnm: {k: round(float(np.mean([x["heads"][hnm][k] for x in ss])), 5) for k in ss[0]["heads"][hnm]} for hnm in ss[0]["heads"]}
            lpm = [float(np.mean([x["lp"][k] for x in ss])) for k in range(len(M4_LENS_LAYERS))]
            lrm = [float(np.mean([x["lr"][k] for x in ss])) for k in range(len(M4_LENS_LAYERS))]
            alm = [float(np.mean([x["al"][k] for x in ss])) for k in range(len(M4_LENS_LAYERS))]
            pkp = max(lpm)
            pkpl = M4_LENS_LAYERS[int(np.argmax(lpm))]
            mo[cn] = {
                "n_seeds": len(ss), "acc_10_mean": round(float(np.mean([x["acc_10"] for x in ss])), 5),
                "peak_picked_lead": round(pkp, 5), "peak_picked_layer": pkpl,
                "L34_lead_picked": round(lpm[-1], 5), "L34_frac_peak_picked_lead_kept": round(lpm[-1] / pkp, 5) if pkp > 1e-6 else None,
                "heads": ha,
                "layer_by_layer_L20_34": [
                    {"layer": li, "acc_10": round(alm[k], 5), "lead_right_minus_comp": round(lrm[k], 5), "lead_picked_minus_other": round(lpm[k], 5), "frac_peak_kept": round(lpm[k] / pkp, 5) if pkp > 1e-6 else None}
                    for k, li in enumerate(M4_LENS_LAYERS)
                ],
            }
        m4_cmp[mnm] = mo
    return {
        "screen_untouched_primary_chat_choosers": scr_pri_chat,
        "screen_untouched_primary_base_choosers_companion": scr_pri_base,
        "screen_untouched_raw_base_choosers_companion": scr_raw_base,
        "spotlight_heads": [f"L{l}H{h}" for l, h in spot],
        "L34_c926_group": [f"L{l}H{h}" for l, h in L34_C926_GROUP],
        "comparison_4_cells_primary": m4_cmp,
    }, cinc_out


def capture_step4c_residuals(
    lm: Any, layers: Any, orig_snap: dict[str, Any], records: list[dict[str, Any]], slice_indices: dict[str, list[int]], step2_dir: Path, dev: Any
) -> dict[str, dict[str, np.ndarray]]:
    import torch
    cells_cap = ("s3a:prose_ledger_not_recent",) + STEP4C_CELLS
    out: dict[str, dict[str, np.ndarray]] = {}
    pl_map = {li: k for k, li in enumerate(PROBE_LAYERS)}
    D = int(lm.config.hidden_size)
    for mnm, dp in (("untouched", None), ("BROAD_s101", step2_dir / "delta_BROAD_s101.pt"), ("BASE_HEADS_s101", step2_dir / "delta_BASE_HEADS_s101.pt")):
        if dp is None:
            old_s2.restore_q_weights_any_hd(lm, orig_snap)
        else:
            old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dp)
        mbuf = {}
        for cn in cells_cap:
            ix = slice_indices[cn]
            ids = [records[i]["ids_pri"] for i in ix]
            arr = np.empty((len(PROBE_LAYERS), len(ix), D), dtype=np.float32)
            cur_b: list[int] = []
            cur_lp: Any = None
            cur_bar: Any = None
            hooks = []
            for li in PROBE_LAYERS:
                def _mk(layer_i: int):
                    ki = pl_map[layer_i]
                    def _post(_m, _a, o):
                        arr[ki, cur_b] = (o[0] if isinstance(o, tuple) else o)[cur_bar, cur_lp, :].detach().float().cpu().numpy()
                    return _post
                hooks.append(layers[li].register_forward_hook(_mk(li)))
            try:
                with torch.inference_mode():
                    for st in range(0, len(ix), 32):
                        cur_b = list(range(st, min(len(ix), st + 32)))
                        seqs = [ids[k] for k in cur_b]
                        inp, att = gp_mod.make_padded_batch(seqs, PAD_ID, dev)
                        cur_lp = torch.tensor([len(s) - 1 for s in seqs], dtype=torch.long, device=dev)
                        cur_bar = torch.arange(len(cur_b), device=dev)
                        _ = lm(input_ids=inp, attention_mask=att, use_cache=False)
                        del inp, att
            finally:
                for hk in hooks:
                    hk.remove()
            mbuf[cn] = arr
        old_s2.restore_q_weights_any_hd(lm, orig_snap)
        out[mnm] = mbuf
    return out


def fit_step4c_and_untouched_ac_readability(
    res_bufs: dict[str, dict[str, np.ndarray]],
    records: list[dict[str, Any]],
    slice_indices: dict[str, list[int]],
    p_unt: np.ndarray,
    norm_w_np: np.ndarray,
    norm_eps: float,
    W_d10_np: np.ndarray,
    softcap: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """CPU-ONLY (called strictly AFTER GPU unload!) Step 4(c) probes + untouched alias_chain right/wrong readability."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    y_pr = np.asarray([int(records[i]["ans_str"]) for i in slice_indices["s3a:prose_ledger_not_recent"]], dtype=np.int64)
    s4c: dict[str, Any] = {
        "probe_layers": PROBE_LAYERS,
        "prose_train_cell": "s3a:prose_ledger_not_recent",
        "lock_2r_note": "Primary held-knowledge readout is cross_prose_to_cell (prose_ledger -> target). Within-cell CV omitted as evidence of held knowledge (fixed candidate slot).",
        "models": {},
    }
    for mi, mnm in enumerate(("untouched", "BROAD_s101", "BASE_HEADS_s101")):
        H_pr = res_bufs[mnm]["s3a:prose_ledger_not_recent"]
        mr = {}
        for ci, cn in enumerate(STEP4C_CELLS):
            ix = slice_indices[cn]
            ya = np.asarray([int(records[i]["ans_str"]) for i in ix], dtype=np.int64)
            yc = np.asarray([int(records[i]["comp_str"]) for i in ix], dtype=np.int64)
            pr = g1_mod.fit_cpu_probes_10d(res_bufs[mnm][cn], ya, yc, H_pr, y_pr, None, None, norm_w_np, norm_eps, False, W_d10_np, SEED_STEP4_PROBES + 100 * mi + 10 * ci)
            xp = [round(float(v), 5) for v in pr["by_layer_cross_prose_to_py"]]
            ll = [round(float(v), 5) for v in pr["by_layer_logit_lens_10d_new"]]
            bxi = int(np.argmax(xp))
            bli = int(np.argmax(ll))
            late = [k for k, l in enumerate(PROBE_LAYERS) if l >= 24]
            bxli = max(late, key=lambda k: xp[k])
            mr[cn] = {
                "cross_prose_best_all": {"acc": xp[bxi], "layer": PROBE_LAYERS[bxi]},
                "cross_prose_best_ge_L24": {"acc": xp[bxli], "layer": PROBE_LAYERS[bxli]},
                "logit_lens_best": {"acc": ll[bli], "layer": PROBE_LAYERS[bli]},
                "logit_lens_L34": ll[-1],
                "by_layer_cross_prose": {str(PROBE_LAYERS[k]): xp[k] for k in range(len(PROBE_LAYERS))},
                "by_layer_logit_lens": {str(PROBE_LAYERS[k]): ll[k] for k in range(len(PROBE_LAYERS))},
            }
        s4c["models"][mnm] = mr

    # Untouched alias_chain:A/B answer readability split RIGHT vs WRONG (L14, L19, L24, L27, L29, L34) — 14:53 PT Sec 2!
    H_pr0 = res_bufs["untouched"]["s3a:prose_ledger_not_recent"]
    ac_read: dict[str, Any] = {"key_layers": list(AC_KEY_READ_LAYERS), "cells": {}}
    pl_to_k = {l: k for k, l in enumerate(PROBE_LAYERS)}
    for ci, cn in enumerate(("c2:alias_chain:A", "c2:alias_chain:B")):
        ix = np.asarray(slice_indices[cn], dtype=np.int64)
        ya = np.asarray([int(records[i]["ans_str"]) for i in ix], dtype=np.int64)
        ans_tids = np.asarray([int(records[i]["ans_tid"]) for i in ix], dtype=np.int64)
        ok_m = p_unt[ix] == ans_tids
        wr_m = ~ok_m
        H_ac = res_bufs["untouched"][cn]
        by_l = {}
        for li in AC_KEY_READ_LAYERS:
            k = pl_to_k[li]
            # 1. Cross-prose-to-cell linear probe (standardized on prose train)
            sc = StandardScaler().fit(H_pr0[k])
            clf = LogisticRegression(C=0.1, max_iter=500, random_state=SEED_STEP4_PROBES + 900 + 10 * ci + li)
            clf.fit(sc.transform(H_pr0[k]), y_pr)
            pred_xp = clf.predict(sc.transform(H_ac[k]))
            # 2. Direct logit lens w/ RMSNorm + W_d10 + softcap=30.0
            hk = H_ac[k].astype(np.float64)
            inv = 1.0 / np.sqrt(np.mean(hk * hk, axis=1, keepdims=True) + norm_eps)
            z10 = (hk * inv * norm_w_np[None, :]) @ W_d10_np.T
            lg10 = softcap * np.tanh(z10 / softcap)
            pred_ll = lg10.argmax(axis=1)
            by_l[f"L{li}"] = {
                "cross_prose_all": round(float((pred_xp == ya).mean()), 5),
                "cross_prose_right": round(float((pred_xp[ok_m] == ya[ok_m]).mean()), 5) if ok_m.any() else None,
                "cross_prose_wrong": round(float((pred_xp[wr_m] == ya[wr_m]).mean()), 5) if wr_m.any() else None,
                "logit_lens_all": round(float((pred_ll == ya).mean()), 5),
                "logit_lens_right": round(float((pred_ll[ok_m] == ya[ok_m]).mean()), 5) if ok_m.any() else None,
                "logit_lens_wrong": round(float((pred_ll[wr_m] == ya[wr_m]).mean()), 5) if wr_m.any() else None,
            }
        ac_read["cells"][cn] = {"n_right": int(ok_m.sum()), "n_wrong": int(wr_m.sum()), "by_layer": by_l}
    return s4c, ac_read


def mode_self_test() -> None:
    from transformers import AutoTokenizer

    t0 = time.time()
    s2_p, pc_p = v0935.default_report_path(), pc_mod.default_report_path()
    assert old_s2.sha256_file(s2_p) == EXPECTED_STEP2_SHA
    assert old_s2.sha256_file(pc_p) == EXPECTED_PARTC_SHA
    s2_rep = json.loads(s2_p.read_text(encoding="utf-8"))
    pc_rep = json.loads(pc_p.read_text(encoding="utf-8"))

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    records, slice_indices, _, _ = g2s1_mod.build_g1_eval_records(gtok)
    raw_prompts = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in records]

    # 1. Verify ALL 160x5 prompts parse AND ALL 320 alias_chain line token spans map non-overlappingly!
    for fm in ("A", "B"):
        for i in slice_indices[f"c2:alias_chain:{fm}"]:
            pm = parse_alias_chain(raw_prompts[i], fm, str(records[i]["ans_str"]), str(records[i]["comp_str"]))
            sp_map = locate_alias_chain_line_tokens(gtok, records[i]["ids_pri"], pm)
            assert set(sp_map.keys()) == set(AC_LINE_ROLES)
            flat_t = [t for vs in sp_map.values() for t in vs]
            assert len(flat_t) == len(set(flat_t))
        for i in slice_indices[f"c2:func_arg_binding:{fm}"]:
            parse_func_arg_binding(raw_prompts[i], fm, str(records[i]["ans_str"]), str(records[i]["comp_str"]))
    for i in slice_indices["c2:compute_inc:A"]:
        parse_compute_inc_a(raw_prompts[i], str(records[i]["ans_str"]), str(records[i]["comp_str"]))

    # 2. Verify all 30 saved deltas exist
    for gn, src, _ in ALL_10_GROUPS:
        dd = v0935.default_out_dir() if src == "step2" else pc_mod.default_out_dir()
        for s in SEEDS_3:
            assert (dd / f"delta_{gn}_s{s}.pt").exists()

    # 3. Verify 5 fixed-seed random L15..L34 3-head sets are disjoint from each other, CHAT_OWN, CTRL_CHAT_OWN
    rsets = sample_random_l15_34_sets(SEED_RAND_ABL, 5, 3)
    all_rh = [h for rs in rsets for h in rs]
    assert len(all_rh) == len(set(all_rh)) == 15
    assert all(15 <= l <= 34 for l, _ in all_rh)
    assert len(set(all_rh) & (set(CHAT_OWN) | set(CTRL_CHAT_OWN))) == 0

    # 4. Run REAL cached-prediction audit across all 31 saved preds_*_pri.npy files
    cached = build_cached_predictions_audit(
        records, slice_indices, raw_prompts, gtok, s2_rep, pc_rep, v0935.default_out_dir(), pc_mod.default_out_dir()
    )
    acA = cached["alias_chain_7class_breakdown_first"]["c2:alias_chain:A"]
    assert abs(acA["untouched"]["frac_of_all"]["c1_correct_chain_end"] - 0.55) < 1e-6
    assert abs(acA["NARROW"]["pooled_480"]["frac_of_all"]["c1_correct_chain_end"] - 0.09375) < 1e-5
    assert abs(acA["LOOP_DISTILL"]["pooled_480"]["frac_of_all"]["c1_correct_chain_end"] - 0.11042) < 1e-5
    assert "c2:pronoun_reference:B" in cached["pooled_arm_minus_ctrl_5_pairs_all"]
    assert "c2:lookup_3assign_A_all" in cached["pooled_arm_minus_ctrl_5_pairs_all"]
    assert "c2:var_shadowing:B" in cached["pooled_arm_minus_ctrl_5_pairs_all"]

    # 5. Verify fit_cpu_probes_10d exact return keys + Spearman + atomic JSON round-trip
    rng = np.random.default_rng(1)
    y_d = np.repeat(np.arange(10), 8)
    H_d = rng.normal(size=(2, 80, 16)).astype(np.float32)
    pr_d = g1_mod.fit_cpu_probes_10d(H_d, y_d, (y_d + 1) % 10, H_d, y_d, None, None, np.ones(16, np.float32), 1e-6, False, rng.normal(size=(10, 16)).astype(np.float32), 7)
    assert "by_layer_cross_prose_to_py" in pr_d and "by_layer_logit_lens_10d_new" in pr_d
    assert safe_spearman([0, 1, 2], [0, 1, 2])["rho"] == 1.0
    assert safe_spearman([1, 1, 1], [0, 1, 2])["constant"] is True
    with tempfile.TemporaryDirectory() as td:
        jp = Path(td) / "t.json"
        old_s2.atomic_write_json(jp, {"status": "OK"})
        assert json.loads(jp.read_text())["status"] == "OK"

    print(
        json.dumps(
            {
                "status": "SELF_TEST_PASS",
                "script_sha256": old_s2.sha256_file(Path(__file__).resolve()),
                "n_groups_gpu": len(ALL_10_GROUPS),
                "n_deltas_gpu": len(ALL_10_GROUPS) * 3,
                "n_testa_unique_cells": len(TESTA_28_CELLS),
                "random_L15_34_sets_seed_20261458": [[f"L{l}H{h}" for l, h in rs] for rs in rsets],
                "elapsed_sec": round(time.time() - t0, 2),
            },
            indent=2,
        ),
        flush=True,
    )


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    t_all = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available(), "CUDA required"

    s2_p, pc_p = v0935.default_report_path(), pc_mod.default_report_path()
    s2_sha, pc_sha = old_s2.sha256_file(s2_p), old_s2.sha256_file(pc_p)
    assert s2_sha == EXPECTED_STEP2_SHA and pc_sha == EXPECTED_PARTC_SHA
    s2_rep = json.loads(s2_p.read_text(encoding="utf-8"))
    pc_rep = json.loads(pc_p.read_text(encoding="utf-8"))
    s2_dir, pc_dir = v0935.default_out_dir(), pc_mod.default_out_dir()

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    assert g1_mod.format_spec_hashes() == g2s1_mod.EXPECTED_SPEC_HASHES
    records, slice_indices, _, _ = g2s1_mod.build_g1_eval_records(gtok)
    raw_prompts = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in records]
    p_unt = np.load(s2_dir / "preds_chat_alone_pri.npy").astype(np.int64)

    print("[MODEL] Loading SINGLE GPU model google/gemma-4-E2B-it...", flush=True)
    model, lm, layers, norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    assert softcap is not None and abs(float(softcap) - 30.0) < 1e-6
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, v0935.ALL_TOUCHED_LAYERS)

    with torch.inference_mode():
        tb, tab = gp_mod.make_padded_batch([records[0]["ids_pri"], records[1]["ids_pri"]], PAD_ID, dev)
        h_a = lm(input_ids=tb, attention_mask=tab, use_cache=False).last_hidden_state
        h_b = lm(input_ids=tb, attention_mask=tab, use_cache=False).last_hidden_state
        startup_diff = float((h_a - h_b).abs().max().item())
        assert startup_diff == 0.0
        del tb, tab, h_a, h_b

    # GPU Phase 1: Extended Test A (ALL 10 groups, 30 deltas) + alias_chain line-level delta_alpha + Step 4(a)
    testa_gpu = run_gpu_testa_and_step4a(
        model, lm, layers, norm, W_lm, float(softcap), orig_snap,
        records, slice_indices, raw_prompts, gtok, s2_dir, pc_dir, dev,
    )

    # GPU Phase 2: Untouched alias_chain:A/B zero-ablation (CHAT_OWN, CTRL_CHAT_OWN, 5 random L15..L34 sets)
    zero_abl = run_gpu_untouched_alias_chain_zero_ablation(
        lm, layers, W_lm, float(softcap), orig_snap, records, slice_indices, raw_prompts, gtok,
    )

    # GPU Phase 3: M4 + c2:compute_inc:A Q_NEAR breakdown
    m4_res, cinc_qn = run_gpu_m4_and_cinc_qnear(
        model, lm, layers, norm, W_lm, float(softcap), orig_snap,
        records, slice_indices, raw_prompts, gtok, s2_dir, dev,
    )

    # GPU Phase 4: Step 4(c) residuals (18 layers incl. L14, L19, L24, L27, L29, L34)
    print(f"[STEP 4(c)] Capturing residuals at {len(PROBE_LAYERS)} probe layers...", flush=True)
    d10_tids = [int(gtok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)]
    norm_w_np = norm.weight.detach().float().cpu().numpy().copy()
    norm_eps = float(getattr(norm, "eps", getattr(norm, "variance_epsilon", 1e-6)))
    W_d10_np = W_lm[torch.tensor(d10_tids, dtype=torch.long, device=dev)].detach().float().cpu().numpy().copy()
    res_bufs = capture_step4c_residuals(lm, layers, orig_snap, records, slice_indices, s2_dir, dev)
    t_gpu_done = time.time() - t_all

    # STRICT GPU UNLOAD BEFORE CPU SKLEARN PROBES & BOOTSTRAPS (standing power rule b!)
    del model, lm, layers, norm, lm_head, W_lm, orig_snap
    gc.collect()
    torch.cuda.empty_cache()
    rem_mb = torch.cuda.memory_allocated() / (1024.0 ** 2)
    assert torch.cuda.memory_allocated() < 128 * 1024 * 1024, f"Residual VRAM {rem_mb:.1f} MB >= 128 MB"
    print(f"[GPU UNLOADED] GPU={t_gpu_done:.1f}s residual_vram={rem_mb:.1f}MB; running CPU audits + probes...", flush=True)

    cached = build_cached_predictions_audit(records, slice_indices, raw_prompts, gtok, s2_rep, pc_rep, s2_dir, pc_dir)
    step4c_res, unt_ac_read = fit_step4c_and_untouched_ac_readability(
        res_bufs, records, slice_indices, p_unt, norm_w_np, norm_eps, W_d10_np, float(softcap)
    )
    del res_bufs

    # Referee prediction scorecard (12:31 PT + 13:11 PT + 14:53 PT Sec 3)
    gta = testa_gpu["groups"]
    ac7 = cached["alias_chain_7class_breakdown_first"]
    fab = cached["func_arg_binding_answer_breakdown"]
    chatown_arms = ("NARROW", "BROAD", "CONSOLIDATE", "LOOP_DISTILL")
    all5_arms = ("NARROW", "BASE_HEADS", "BROAD", "CONSOLIDATE", "LOOP_DISTILL")
    pairs5 = [("NARROW", "CTRL_NARROW"), ("BASE_HEADS", "CTRL_BASE_HEADS"), ("BROAD", "CTRL_BROAD"), ("CONSOLIDATE", "CTRL_CONSOLIDATE"), ("LOOP_DISTILL", "CTRL_LOOP_DISTILL")]

    modals_A_co = {g: ac7["c2:alias_chain:A"][g]["pooled_480"]["modal_wrong_class"] for g in chatown_arms}
    modals_A_all5 = {g: ac7["c2:alias_chain:A"][g]["pooled_480"]["modal_wrong_class"] for g in all5_arms}
    modals_B_all5 = {g: ac7["c2:alias_chain:B"][g]["pooled_480"]["modal_wrong_class"] for g in all5_arms}
    ent_A_cmp = {ag: {"arm_H": ac7["c2:alias_chain:A"][ag]["pooled_480"]["wrong_entropy_nats_max_1792"], "ctrl_H": ac7["c2:alias_chain:A"][cg]["pooled_480"]["wrong_entropy_nats_max_1792"]} for ag, cg in pairs5}

    lsA = testa_gpu["alias_chain_line_level_delta_alpha"]["c2:alias_chain:A"]["groups"]
    ls_check = {}
    for ag, cg in [("NARROW", "CTRL_NARROW"), ("BROAD", "CTRL_BROAD"), ("CONSOLIDATE", "CTRL_CONSOLIDATE"), ("LOOP_DISTILL", "CTRL_LOOP_DISTILL")]:
        am = lsA[ag]["mean_across_trained_heads"]
        cm = lsA[cg]["mean_across_trained_heads"]
        ls_check[ag] = {
            "arm_d_chain_src": am["chain_source_line"]["signed_delta"],
            "ctrl_d_chain_src": cm["chain_source_line"]["signed_delta"],
            "arm_d_asked_alias": am["asked_alias_line"]["signed_delta"],
            "ctrl_d_asked_alias": cm["asked_alias_line"]["signed_delta"],
            "arm_d_asked_prior_lit": am["asked_prior_lit_line"]["signed_delta"],
            "ctrl_d_asked_prior_lit": cm["asked_prior_lit_line"]["signed_delta"],
            "arm_d_offchain_last_lit": am["offchain_last_lit_line"]["signed_delta"],
        }

    ref_scorecard = {
        "1231_delta_alpha_gt_delta_q_NARROW": {
            "rho_alpha": gta["NARROW"]["spearman_28_families"]["delta_alpha"]["rho"],
            "rho_q": gta["NARROW"]["spearman_28_families"]["delta_q_base_x"]["rho"],
            "matched": (gta["NARROW"]["spearman_28_families"]["delta_alpha"]["rho"] or -9) > (gta["NARROW"]["spearman_28_families"]["delta_q_base_x"]["rho"] or 9),
        },
        "1231_delta_alpha_gt_delta_q_CTRL_NARROW": {
            "rho_alpha": gta["CTRL_NARROW"]["spearman_28_families"]["delta_alpha"]["rho"],
            "rho_q": gta["CTRL_NARROW"]["spearman_28_families"]["delta_q_base_x"]["rho"],
            "matched": (gta["CTRL_NARROW"]["spearman_28_families"]["delta_alpha"]["rho"] or -9) > (gta["CTRL_NARROW"]["spearman_28_families"]["delta_q_base_x"]["rho"] or 9),
        },
        "1231_func_arg_B_most_wrong_outer": {
            "NARROW": fab["c2:func_arg_binding:B"]["NARROW"]["pooled_480"]["wrong_frac_outer_same_name"],
            "CTRL_NARROW": fab["c2:func_arg_binding:B"]["CTRL_NARROW"]["pooled_480"]["wrong_frac_outer_same_name"],
        },
        "1311_alias_chain_most_wrong_direct_read": {
            f"{gn}:{fm}": {
                "c2_or_c4": ac7[f"c2:alias_chain:{fm}"][gn]["pooled_480"]["wrong_frac_direct_read_c2_or_c4"],
                "c2_c3_c4": ac7[f"c2:alias_chain:{fm}"][gn]["pooled_480"]["wrong_frac_c2_c3_c4"],
            }
            for gn in ("NARROW", "BROAD")
            for fm in ("A", "B")
        },
        "1453_p1_modal_wrong_offchain_and_same_class": {
            "A_chatown_modals": modals_A_co,
            "A_all5_modals": modals_A_all5,
            "B_all5_modals": modals_B_all5,
            "A_same_across_all5": len(set(modals_A_all5.values())) == 1,
            "A_all_chatown_offchain_c4_or_c5": all(v in ("c4_offchain_last_literal", "c5_other_offchain_literal_dist") for v in modals_A_co.values()),
        },
        "1453_p2_controls_more_even_entropy_A": {
            "per_pair": ent_A_cmp,
            "n_pairs_ctrl_higher_H": sum((v["ctrl_H"] or 0) > (v["arm_H"] or 0) for v in ent_A_cmp.values()),
        },
        "1453_p3_line_delta_alpha_off_src_onto_asked_A": ls_check,
        "1453_p4_untouched_ac_readable_by_L24_on_right": {
            "A_L24_right": unt_ac_read["cells"]["c2:alias_chain:A"]["by_layer"]["L24"],
            "B_L24_right": unt_ac_read["cells"]["c2:alias_chain:B"]["by_layer"]["L24"],
        },
        "1453_p5_zero_CHAT_OWN_acA_drop_ge_rand_med_plus_010": {
            **zero_abl["cells"]["c2:alias_chain:A"]["summary"],
            "matched": zero_abl["cells"]["c2:alias_chain:A"]["summary"]["CHAT_OWN_minus_rand_median_drop"] >= 0.10 - 1e-12,
        },
        "1453_p6_compute_inc_A_qnear_most_wrong_starting_val": {
            "wrong_frac_incl_init1": cinc_qn["untouched_chat_q_near"]["wrong_frac_starting_value_incl_init1"],
            "wrong_frac_excl_init1": cinc_qn["untouched_chat_q_near"]["wrong_frac_starting_value_excl_init1"],
            "matched_incl_init1": (cinc_qn["untouched_chat_q_near"]["wrong_frac_starting_value_incl_init1"] or 0.0) > 0.5,
        },
    }

    rep = {
        "status": "OK",
        "experiment": "GEMMA4_E2B_IT_STEP4_M4_AND_EXTENDED_TEST_A",
        "authority_ref": "AUTHOR'S NOTES: ~09:35 PT, 12:31 PT Sec 3, 13:11 PT Sec 4, 13:51 PT Sec 6, 14:01 PT Sec 4, 14:53 PT Sec 2-3",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "step2_ref_commit": "93b4b8b87ec28cbd5fb27e1473407f81ad13202e",
        "step2_ref_report_sha256": s2_sha,
        "partc_ref_commit": "6bf166cdef99b56de35587e6e25ab8b3c15adbb1",
        "partc_ref_report_sha256": pc_sha,
        "seeds": {"boot_pooled": SEED_BOOT_POOLED, "rand_abl_L15_34": SEED_RAND_ABL, "step4c_probes_base": SEED_STEP4_PROBES, "n_boot": N_BOOT},
        "startup_bf16_parity_max_abs_diff": round(startup_diff, 8),
        "gpu_elapsed_sec": round(t_gpu_done, 2),
        "post_unload_vram_mb": round(rem_mb, 2),
        "zero_text_stored": True,
        "script_sha256": old_s2.sha256_file(Path(__file__).resolve()),
        "fp32_readout_note": "Exact fp32 readout & linearized DLA w/ final_logit_softcapping=30.0, post_attention_layernorm & cumulative layer_scalars.",
        "open_book_disclaimer": "OPEN-BOOK SCORES ONLY: exploratory Gemma-4-E2B-it run, stays out of paper/. Never report as coding results.",
        "referee_predictions_scorecard": ref_scorecard,
        "cached_predictions_audit": cached,
        "test_a_gpu_two_route_and_step4a": testa_gpu,
        "untouched_alias_chain_zero_ablation": zero_abl,
        "untouched_alias_chain_readability_right_vs_wrong": unt_ac_read,
        "m4_damp_and_after_choose": m4_res,
        "compute_inc_A_q_near_breakdown": cinc_qn,
        "step4c_held_versus_said_probes": step4c_res,
        "elapsed_sec": round(time.time() - t_all, 2),
    }
    rp = Path(args.report_path)
    old_s2.atomic_write_json(rp, rep)
    print(f"[DONE] Saved {rp} ({rp.stat().st_size} B, SHA={old_s2.sha256_file(rp)}) in {rep['elapsed_sec']:.1f}s", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self_test", "run"), default="self_test")
    ap.add_argument("--report-path", default=str(default_report_path()))
    return ap.parse_args()


if __name__ == "__main__":
    a = parse_args()
    if a.mode == "self_test":
        mode_self_test()
    else:
        mode_run(a)
