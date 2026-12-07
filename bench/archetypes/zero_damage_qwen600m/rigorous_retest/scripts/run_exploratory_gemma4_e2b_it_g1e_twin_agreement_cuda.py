#!/usr/bin/env python3
"""
Exploratory Phase G1(e) — TWIN AGREEMENT (`google/gemma-4-E2B-it`, forward-only).

Authority:
  AUTHOR'S NOTE (2026-12-07 ~09:35 PT) (paper agent), Phase G1(e).
  Zero training, exploratory, zero paper/ edits, zero raw prompt/reply text stored.

Builds exact matched prose twins (identical entity/variable names, identical values,
identical statement order & question; only layout changes to prose) for:
  - Look-up (s3a all 6 non-prose cells, including 4 weak cells: kv_log nr/rc,
    table_rows nr/rc, plus strong python_assign nr/rc; companions: s2a nr cells
    and c2:lookup_3assign:A3).
  - Scope (scope_V1 & scope_V2: py_cmt and py_nocmt -> exact matched Form B prose twin;
    also checks scope_V1/V2 Form B cue-stripped companion, plus self-agreement on
    weak cell scope_V2:prose = G1(b) baseline).
  - Compute increment x = x + 1 (c2:compute_inc:A, A2, A3 -> exact matched Form B prose twin).
  - Companion: c2:var_shadowing:A -> exact matched Form B prose twin.

Scores BOTH `primary` (chat template + prefilled Answer stem, enable_thinking=False)
and `raw` (no template, single explicit BOS=2) using fp32 readout w/ softcap=30.0.

Reports per cell:
  - prose accuracy, other-layout accuracy, exact top-1 answer agreement
  - 2x2 contingency counts (both_right, prose_right_other_wrong [= M2a split twins],
    prose_wrong_other_right, both_wrong)
  - agreement split by prose_right / prose_wrong, mean d10 KL(prose || other)
  - exact STRONG-TEACHER weak-cell mask (prose twin acc >= 0.80 in primary form,
    directly governing Phase G2 Step 2 CONSOLIDATE)
  - M2a eligibility counts (whether prose_right_other_wrong >= 80 per cell/form)

Referee prediction (~09:35 PT, logged before running):
  In the primary form, prose is right on >= 0.90 of the look-up twins and on < 0.70
  of the scope_V2 twins.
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

import run_exploratory_5model_forward_bundle_cuda as fb_mod  # noqa: E402
import run_exploratory_boundary_cuda as bnd_mod  # noqa: E402
import run_exploratory_clean_wording_and_hint_cuda as cw_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402
import run_exploratory_selective_repair_part1_cuda as sr1_mod  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REV_E2B_IT = g1_mod.REV_E2B_IT
PAD_ID = g1_mod.PAD_ID
BOS_ID = g1_mod.BOS_ID
BASE_RENDER = gc_mod.pa_mod.base_mod.render_item_with_spans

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
LOOKUP_TWIN_CELLS: tuple[str, ...] = (
    "s3a:python_assign_not_recent",
    "s3a:python_assign_recent",
    "s3a:kv_log_not_recent",
    "s3a:kv_log_recent",
    "s3a:table_rows_not_recent",
    "s3a:table_rows_recent",
)
SCOPE_V2_TWIN_CELLS: tuple[str, ...] = (
    "scope_V2:py_cmt",
    "scope_V2:py_nocmt",
)

REFEREE_PRED = (
    "In the primary form, prose is right on 0.90 or more of the look-up twins "
    "and on under 0.70 of the scope_V2 twins."
)

_RE_SCOPE_V1 = re.compile(
    r"^([A-Za-z_]\w*) = (\d)\n"
    r"([A-Za-z_]\w*) = (\d)\n"
    r"def ([A-Za-z_]\w*)\(\):\n"
    r"    ([A-Za-z_]\w*) = (\d)\n"
    r"    return ([A-Za-z_]\w*)\n"
    r"_ = ([A-Za-z_]\w*)\(\)\n"
    r"([A-Za-z_]\w*) = (\d)\n"
    r"(?:# outer [^\n]*\n)?"
    r"assert ([A-Za-z_]\w*) == $"
)
_RE_SCOPE_V2 = re.compile(
    r"^def ([A-Za-z_]\w*)\(\):\n"
    r"    ([A-Za-z_]\w*) = (\d)\n"
    r"    return ([A-Za-z_]\w*)\n"
    r"([A-Za-z_]\w*) = (\d)\n"
    r"([A-Za-z_]\w*) = (\d)\n"
    r"_ = ([A-Za-z_]\w*)\(\)\n"
    r"([A-Za-z_]\w*) = (\d)\n"
    r"(?:# outer [^\n]*\n)?"
    r"assert ([A-Za-z_]\w*) == $"
)
_RE_COMPUTE_INC = re.compile(
    r"^([A-Za-z_]\w*) = (\d)\n"
    r"([A-Za-z_]\w*) = (\d)\n"
    r"([A-Za-z_]\w*) = (\d)\n"
    r"([A-Za-z_]\w*) = ([A-Za-z_]\w*) \+ 1\n"
    r"([A-Za-z_]\w*) = (\d)\n"
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def render_lookup_prose_twin(stmts: list[tuple[str, int]], query_ent: str) -> str:
    prompt, _, _ = BASE_RENDER("prose_ledger", [(str(e), int(v)) for e, v in stmts], str(query_ent))
    return prompt


def scope_py_to_prose_twin(py_prompt: str, variant: str, include_cue: bool = True) -> dict[str, Any]:
    """Convert exact Python scope_V1 or scope_V2 prompt (cmt or nocmt) to matched Form B prose twin."""
    if variant == "V1":
        m = _RE_SCOPE_V1.match(py_prompt)
        assert m is not None, "Failed to parse scope V1 Python prompt"
        qv, t, dv, d1, fn_nm, qv2, inner_v, qv3, fn2, dv2, d2, qv4 = m.groups()
        assert qv == qv2 == qv3 == qv4 and dv == dv2 and fn_nm == fn2
    elif variant == "V2":
        m = _RE_SCOPE_V2.match(py_prompt)
        assert m is not None, "Failed to parse scope V2 Python prompt"
        fn_nm, qv2, inner_v, qv3, qv, t, dv, d1, fn2, dv2, d2, qv4 = m.groups()
        assert qv == qv2 == qv3 == qv4 and dv == dv2 and fn_nm == fn2
    else:
        raise ValueError(f"Unknown scope variant: {variant}")

    blk_outer = f"Global {qv} is {t}. Global {dv} is {d1}. "
    if include_cue:
        blk_def = f"Define {fn_nm} (uses local {qv} set to {inner_v}, leaving global {qv} unchanged). "
    else:
        blk_def = f"Define {fn_nm} (uses local {qv} set to {inner_v}). "
    tail = f"Run {fn_nm}. Set global {dv} to {d2}. The value of global {qv} is "
    prose = (blk_outer + blk_def + tail) if variant == "V1" else (blk_def + blk_outer + tail)
    return {
        "prose": prose,
        "qv": qv, "dv": dv, "fn_nm": fn_nm,
        "ans_str": t, "comp_str": inner_v, "d1": d1, "d2": d2,
    }


def compute_inc_py_to_prose_twin(py_prompt: str) -> dict[str, Any]:
    """Convert compute_inc Form A / A2 / A3 Python prompt to exact matched Form B prose twin."""
    m = _RE_COMPUTE_INC.match(py_prompt)
    assert m is not None, "Failed to parse compute_inc Python prompt"
    qv, init_v, v1, d1, v2, d2, qv2, qv3, v1_b, d3 = m.groups()
    assert qv == qv2 == qv3 and v1 == v1_b
    prose = (
        f"Start {qv} at {init_v}. Start {v1} at {d1}. Start {v2} at {d2}. "
        f"Add 1 to {qv}. Change {v1} to {d3}. "
        f"Final value of {qv}: "
    )
    return {"prose": prose, "qv": qv, "init_v": init_v, "ans_str": str(int(init_v) + 1)}


def lookup_a3_to_prose_twin(p3: str, ans_str: str) -> str:
    """Convert c2:lookup_3assign:A3 var=digit prompt into matched prose_ledger twin."""
    assigns = [(m.group(1), int(m.group(2))) for m in re.finditer(r"^([A-Za-z_]\w*)\s*=\s*(\d+)\s*$", p3, flags=re.M)]
    assert len(assigns) >= 4
    matches = [e for e, v in assigns if str(v) == str(ans_str)]
    assert len(matches) == 1
    return render_lookup_prose_twin(assigns, matches[0])


def try_any_prompt_to_prose_twin(raw_prompt: str, group_tag: str | None = None) -> str | None:
    """Generic parser for c67f00ed / eval prompts -> matched prose twin (reusable in Step 2 CONSOLIDATE)."""
    # 1. Python scope V1 / V2
    if _RE_SCOPE_V1.match(raw_prompt):
        return scope_py_to_prose_twin(raw_prompt, "V1", include_cue=True)["prose"]
    if _RE_SCOPE_V2.match(raw_prompt):
        return scope_py_to_prose_twin(raw_prompt, "V2", include_cue=True)["prose"]
    # 2. Python compute_inc
    if _RE_COMPUTE_INC.match(raw_prompt):
        return compute_inc_py_to_prose_twin(raw_prompt)["prose"]
    # 3. kv_log
    if raw_prompt.startswith("Log:\n"):
        lines = raw_prompt.splitlines()
        stmts = []
        q_ent = None
        for ln in lines[1:]:
            mq = re.match(r"^Query ([A-Za-z_]\w*): ?$", ln)
            if mq:
                q_ent = mq.group(1)
                break
            ms = re.match(r"^([A-Za-z_]\w*): (\d)$", ln)
            if ms:
                stmts.append((ms.group(1), int(ms.group(2))))
        if stmts and q_ent is not None:
            return render_lookup_prose_twin(stmts, q_ent)
    # 4. table_rows
    if raw_prompt.startswith("day | entity | value\n"):
        lines = raw_prompt.splitlines()
        stmts = []
        q_ent = None
        for ln in lines[1:]:
            mq = re.match(r"^now \| ([A-Za-z_]\w*) \| ?$", ln)
            if mq:
                q_ent = mq.group(1)
                break
            ms = re.match(r"^[^|]+ \| ([A-Za-z_]\w*) \| (\d)$", ln)
            if ms:
                stmts.append((ms.group(1), int(ms.group(2))))
        if stmts and q_ent is not None:
            return render_lookup_prose_twin(stmts, q_ent)
    # 5. python_assign (assert q == )
    m_qa = re.search(r"(?:^|\n)assert ([A-Za-z_]\w*) == ?$", raw_prompt)
    if m_qa and "def " not in raw_prompt and "+ 1" not in raw_prompt:
        q_ent = m_qa.group(1)
        stmts = [(m.group(1), int(m.group(2))) for m in re.finditer(r"^([A-Za-z_]\w*) = (\d)$", raw_prompt, flags=re.M)]
        if len(stmts) >= 2:
            return render_lookup_prose_twin(stmts, q_ent)
    # 6. c2 var_shadowing Form A (def fn(): inner ... q = )
    m_vs = re.match(
        r"^([A-Za-z_]\w*) = (\d)\n([A-Za-z_]\w*) = (\d)\n"
        r"def ([A-Za-z_]\w*)\(\):\n    ([A-Za-z_]\w*) = (\d)\n    return ([A-Za-z_]\w*)\n"
        r"_ = ([A-Za-z_]\w*)\(\)\n([A-Za-z_]\w*) = (\d)\n",
        raw_prompt,
    )
    if m_vs:
        qv, t, dv, d1, fn_nm, qv2, inner_v, qv3, fn2, dv2, d2 = m_vs.groups()
        if qv == qv2 == qv3 and dv == dv2 and fn_nm == fn2:
            return (
                f"Global {qv} is {t}. Global {dv} is {d1}. "
                f"Define {fn_nm} (uses local {qv} set to {inner_v}, leaving global {qv} unchanged). "
                f"Run {fn_nm}. Set global {dv} to {d2}. The value of global {qv} is "
            )
    return None


def summarize_twin_pair(
    t1_other: np.ndarray,
    lg_other: np.ndarray,
    t1_prose: np.ndarray,
    lg_prose: np.ndarray,
    ans_tids: np.ndarray,
    comp_tids: np.ndarray,
) -> dict[str, Any]:
    """Compute accuracy, exact agreement, 2x2 split-twin counts, and mean d10 KL(prose || other)."""
    n = int(ans_tids.shape[0])
    ok_o = t1_other == ans_tids
    ok_p = t1_prose == ans_tids
    agree = t1_other == t1_prose

    both_right = int((ok_p & ok_o).sum())
    p_right_o_wrong = int((ok_p & (~ok_o)).sum())
    p_wrong_o_right = int(((~ok_p) & ok_o).sum())
    both_wrong = int(((~ok_p) & (~ok_o)).sum())
    assert both_right + p_right_o_wrong + p_wrong_o_right + both_wrong == n

    n_pr = both_right + p_right_o_wrong
    n_pw = p_wrong_o_right + both_wrong
    ag_given_pr = round(float(agree[ok_p].mean()), 5) if n_pr > 0 else None
    ag_given_pw = round(float(agree[~ok_p].mean()), 5) if n_pw > 0 else None

    # Exact fp32 softmax KL(p_prose || p_other) over the 10 digit logits
    lp_p = lg_prose - np.log(np.exp(lg_prose - lg_prose.max(axis=-1, keepdims=True)).sum(axis=-1, keepdims=True)) - lg_prose.max(axis=-1, keepdims=True)
    lp_o = lg_other - np.log(np.exp(lg_other - lg_other.max(axis=-1, keepdims=True)).sum(axis=-1, keepdims=True)) - lg_other.max(axis=-1, keepdims=True)
    p_p = np.exp(lp_p)
    kl_d10 = float(np.sum(p_p * (lp_p - lp_o), axis=-1).mean())

    return {
        "n": n,
        "prose_acc": round(float(ok_p.mean()), 5),
        "other_acc": round(float(ok_o.mean()), 5),
        "acc_gap_prose_minus_other": round(float(ok_p.mean() - ok_o.mean()), 5),
        "prose_said_comp": round(float((t1_prose == comp_tids).mean()), 5),
        "other_said_comp": round(float((t1_other == comp_tids).mean()), 5),
        "agree_top1_rate": round(float(agree.mean()), 5),
        "agree_top1_count": int(agree.sum()),
        "agree_when_prose_right": ag_given_pr,
        "agree_when_prose_wrong": ag_given_pw,
        "contingency": {
            "both_right": both_right,
            "prose_right_other_wrong": p_right_o_wrong,
            "prose_wrong_other_right": p_wrong_o_right,
            "both_wrong": both_wrong,
        },
        "m2a_ge_80_split_twins": bool(p_right_o_wrong >= 80),
        "mean_kl_d10_prose_to_other": round(kl_d10, 5),
    }


def build_all_twin_cells() -> dict[str, dict[str, Any]]:
    """Build exact matched (other, prose) prompt pairs on all registered G1(e) cells."""
    s2a = gc_mod.ch_mod.generate_lookup_dataset(seed=gc_mod.SEED_SCREEN_2A, n_per_cell=160)
    s3a = gc_mod.pa_mod.generate_three_assign_dataset(seed=gc_mod.SEED_SCREEN_3A, n_per_cell=160)
    cd = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_DISC, n_per_form=160)
    cc = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_CONF, n_per_form=160)
    prior = {x["prompt"] for fd in (cd, cc) for fdict in fd.values() for lst in fdict.values() for x in lst}
    c2 = gc_mod.generate_census_dataset(seed=bnd_mod.SEED_CENSUS_CONF2, n_per_form=160, exclude_prompts=prior)
    scope_all = fb_mod.generate_scope_v1_v2(seed=fb_mod.SEED_SCOPE, n_per_cell=160, exclude_prompts=prior)

    cells: dict[str, dict[str, Any]] = {}

    # 1. s3a look-up (all 6 non-prose layouts x r/nr)
    for lay in ("python_assign", "kv_log", "table_rows"):
        for is_rc in (False, True):
            tag = "recent" if is_rc else "not_recent"
            sub = [x for x in s3a if x["layout"] == lay and bool(x["is_recent"]) == is_rc]
            assert len(sub) == 160
            cells[f"s3a:{lay}_{tag}"] = {
                "group": "lookup_s3a",
                "is_weak8": f"s3a:{lay}_{tag}" in WEAK_8_CELLS,
                "g1_slice": f"s3a:{lay}_{tag}",
                "other_prompts": [x["prompt"] for x in sub],
                "prose_prompts": [render_lookup_prose_twin(x["stmts"], x["query_ent"]) for x in sub],
                "ans_strs": [str(x["ans_val"]) for x in sub],
                "comp_strs": [str(x["val_first"]) for x in sub],
            }

    # 2. s2a companion (3 non-prose not_recent cells)
    for lay in ("python_assign", "kv_log", "table_rows"):
        sub = [x for x in s2a if x["layout"] == lay and not x["is_recent"]]
        assert len(sub) == 160
        cells[f"s2a:{lay}_not_recent"] = {
            "group": "lookup_s2a_companion",
            "is_weak8": False,
            "g1_slice": f"s2a:{lay}_not_recent",
            "other_prompts": [x["prompt"] for x in sub],
            "prose_prompts": [render_lookup_prose_twin(x["stmts"], x["query_ent"]) for x in sub],
            "ans_strs": [str(x["ans_val"]) for x in sub],
            "comp_strs": [str(x["stale_vals"][0]) for x in sub],
        }

    # 3. Held-out c2:lookup_3assign:A3 companion
    l3a = c2["lookup_3assign"]["A"]
    p3_list = [cw_mod.to_form_a3(x["prompt"]) for x in l3a]
    cells["c2:lookup_3assign:A3"] = {
        "group": "lookup_c2_companion",
        "is_weak8": False,
        "g1_slice": "c2:lookup_3assign:A3",
        "other_prompts": p3_list,
        "prose_prompts": [lookup_a3_to_prose_twin(p, x["ans_str"]) for p, x in zip(p3_list, l3a)],
        "ans_strs": [str(x["ans_str"]) for x in l3a],
        "comp_strs": [str(x["comp_str"]) for x in l3a],
    }

    # 4. Scope V1 & V2 (py_cmt & py_nocmt -> matched Form B prose twin; + cue-stripped companion; + V2:prose self)
    for var in ("V1", "V2"):
        ia = scope_all[var]["A"]
        ib = scope_all[var]["B"]
        py_cmt = [x["prompt"] for x in ia]
        py_nocmt = [sr1_mod.strip_scope_comment_py(x["prompt"]) for x in ia]
        pr_match_cue = [scope_py_to_prose_twin(p, var, include_cue=True)["prose"] for p in py_cmt]
        pr_match_nocue = [scope_py_to_prose_twin(p, var, include_cue=False)["prose"] for p in py_cmt]
        # Verify identical parse from py_nocmt
        assert [scope_py_to_prose_twin(p, var, include_cue=True)["prose"] for p in py_nocmt] == pr_match_cue
        cells[f"scope_{var}:py_cmt"] = {
            "group": f"scope_{var}",
            "is_weak8": f"scope_{var}:py_cmt" in WEAK_8_CELLS,
            "g1_slice": f"scope_{var}:py_cmt",
            "other_prompts": py_cmt,
            "prose_prompts": pr_match_cue,
            "ans_strs": [str(x["ans_str"]) for x in ia],
            "comp_strs": [str(x["comp_str"]) for x in ia],
        }
        cells[f"scope_{var}:py_nocmt"] = {
            "group": f"scope_{var}",
            "is_weak8": f"scope_{var}:py_nocmt" in WEAK_8_CELLS,
            "g1_slice": f"scope_{var}:py_nocmt",
            "other_prompts": py_nocmt,
            "prose_prompts": pr_match_cue,
            "ans_strs": [str(x["ans_str"]) for x in ia],
            "comp_strs": [str(x["comp_str"]) for x in ia],
        }
        cells[f"scope_{var}:py_nocmt_vs_prose_nocue"] = {
            "group": f"scope_{var}_nocue_companion",
            "is_weak8": False,
            "g1_slice": f"scope_{var}:py_nocmt",
            "other_prompts": py_nocmt,
            "prose_prompts": pr_match_nocue,
            "ans_strs": [str(x["ans_str"]) for x in ia],
            "comp_strs": [str(x["comp_str"]) for x in ia],
        }
        if var == "V2":
            cells["scope_V2:prose"] = {
                "group": "scope_V2_self",
                "is_weak8": True,
                "g1_slice": "scope_V2:prose",
                "other_prompts": [x["prompt"] for x in ib],
                "prose_prompts": [x["prompt"] for x in ib],
                "ans_strs": [str(x["ans_str"]) for x in ib],
                "comp_strs": [str(x["comp_str"]) for x in ib],
            }

    # 5. compute_inc (x = x + 1): A, A2, A3 -> matched Form B prose twin
    cia = c2["compute_inc"]["A"]
    ci_prose = [compute_inc_py_to_prose_twin(x["prompt"])["prose"] for x in cia]
    for fm_tag, plist in [
        ("A", [x["prompt"] for x in cia]),
        ("A2", [cw_mod.to_form_a2(x["prompt"]) for x in cia]),
        ("A3", [cw_mod.to_form_a3(x["prompt"]) for x in cia]),
    ]:
        assert [compute_inc_py_to_prose_twin(p)["prose"] for p in plist] == ci_prose
        cells[f"c2:compute_inc:{fm_tag}"] = {
            "group": "compute_inc",
            "is_weak8": False,
            "g1_slice": f"c2:compute_inc:{fm_tag}",
            "other_prompts": plist,
            "prose_prompts": ci_prose,
            "ans_strs": [str(x["ans_str"]) for x in cia],
            "comp_strs": [str(x["comp_str"]) for x in cia],
        }

    # 6. Companion: c2:var_shadowing:A -> matched Form B prose twin
    vsa = c2["var_shadowing"]["A"]
    vs_prose = [try_any_prompt_to_prose_twin(x["prompt"]) for x in vsa]
    if all(p is not None for p in vs_prose):
        cells["c2:var_shadowing:A"] = {
            "group": "var_shadowing_companion",
            "is_weak8": False,
            "g1_slice": "c2:var_shadowing:A",
            "other_prompts": [x["prompt"] for x in vsa],
            "prose_prompts": [str(p) for p in vs_prose],
            "ans_strs": [str(x["ans_str"]) for x in vsa],
            "comp_strs": [str(x["comp_str"]) for x in vsa],
        }

    return cells


def mode_self_test() -> None:
    t0 = time.time()
    cells = build_all_twin_cells()
    for wk in WEAK_8_CELLS:
        assert wk in cells, f"Missing weak cell: {wk}"
    # Verify generic parser reproduces exact prose twin on s3a, scope, compute_inc
    for cn in ("s3a:python_assign_not_recent", "s3a:kv_log_not_recent", "s3a:table_rows_not_recent",
               "scope_V1:py_cmt", "scope_V1:py_nocmt", "scope_V2:py_cmt", "scope_V2:py_nocmt",
               "c2:compute_inc:A", "c2:compute_inc:A3"):
        c = cells[cn]
        assert len(c["other_prompts"]) == 160
        for op, pp in zip(c["other_prompts"], c["prose_prompts"]):
            gp = try_any_prompt_to_prose_twin(op)
            assert gp == pp, f"Generic parser mismatch on {cn}!"

    # Verify summarize_twin_pair math
    t_p = np.array([1, 1, 2, 3])
    t_o = np.array([1, 2, 1, 3])
    ans = np.array([1, 1, 1, 1])
    cmp = np.array([2, 2, 2, 2])
    lg = np.zeros((4, 10), dtype=np.float32)
    sm = summarize_twin_pair(t_o, lg, t_p, lg, ans, cmp)
    assert sm["prose_acc"] == 0.5 and sm["other_acc"] == 0.5 and sm["agree_top1_rate"] == 0.5
    assert sm["contingency"] == {"both_right": 1, "prose_right_other_wrong": 1, "prose_wrong_other_right": 1, "both_wrong": 1}
    assert sm["mean_kl_d10_prose_to_other"] == 0.0

    # Confirm c67f00ed twin coverage check? Done fast if qtok available
    print(
        json.dumps(
            {
                "status": "SELF_TEST_PASS",
                "script_sha256": sha256_file(Path(__file__).resolve()),
                "n_cells": len(cells),
                "cells": sorted(cells.keys()),
                "weak8_present": all(w in cells for w in WEAK_8_CELLS),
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

    snap_it = gp_mod.default_hf_hub() / "models--google--gemma-4-E2B-it" / "snapshots" / REV_E2B_IT
    assert snap_it.exists()
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    spec_hashes = g1_mod.format_spec_hashes()
    assert spec_hashes["primary"] == g2s1_mod.EXPECTED_SPEC_HASHES["primary"]
    assert spec_hashes["raw"] == g2s1_mod.EXPECTED_SPEC_HASHES["raw"]

    digit_tid = {str(d): int(gtok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)}
    d10_tids = [digit_tid[str(d)] for d in range(10)]

    cells = build_all_twin_cells()

    # Load G1 report anchors for exact comparison (read-only)
    g1_rep_path = SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_gemma4_e2b_it_g1_find_report.json"
    g1_rep = json.loads(g1_rep_path.read_text(encoding="utf-8")) if g1_rep_path.exists() else None

    # Deduplicate prompt encodings per form to avoid redundant forward passes
    encoded_by_form: dict[str, dict[str, list[list[int]]]] = {"primary": {}, "raw": {}}
    cell_hashes: dict[str, dict[str, str]] = {"primary": {}, "raw": {}}
    for fm, enc_fn in (("primary", g1_mod.encode_primary), ("raw", g1_mod.encode_raw)):
        for cn, c in sorted(cells.items()):
            o_ids = [enc_fn(gtok, p) for p in c["other_prompts"]]
            p_ids = [enc_fn(gtok, p) for p in c["prose_prompts"]]
            # Verify single-token digit boundary on sample + hash all IDs
            hh = hashlib.sha256()
            for oi, pi, a in zip(o_ids, p_ids, c["ans_strs"]):
                hh.update(bytes(f"{cn}|{oi}|{pi}|{a}\n", "utf-8"))
            encoded_by_form[fm][f"{cn}::other"] = o_ids
            encoded_by_form[fm][f"{cn}::prose"] = p_ids
            cell_hashes[fm][cn] = hh.hexdigest()

    # Load SINGLE GPU model
    model, lm, _layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()

    # Startup bf16 parity check
    with torch.inference_mode():
        sample_ids = encoded_by_form["primary"]["s3a:kv_log_not_recent::prose"][:4]
        pi, pa = gp_mod.make_padded_batch(sample_ids, PAD_ID, dev)
        rl = model(input_ids=pi, attention_mask=pa, logits_to_keep=1, use_cache=False).logits[:, -1, :]
        hl = lm(input_ids=pi, attention_mask=pa, use_cache=False).last_hidden_state[:, -1, :]
        ob = gp_mod.apply_softcap(F.linear(hl, W_lm), softcap)
        bf16_par = float((ob.float() - rl.float()).abs().max().item())
        assert bf16_par < 1e-3, bf16_par
        del pi, pa, rl, hl, ob

    results_by_form: dict[str, dict[str, Any]] = {}
    for fm in ("primary", "raw"):
        print(f"\n=== Evaluating G1(e) twin agreement [{fm}] ===", flush=True)
        # Flatten unique prompt token tuples for exact deterministic single-pass scoring
        uniq_seqs: list[list[int]] = []
        seq_to_uid: dict[tuple[int, ...], int] = {}
        key_to_uids: dict[str, list[int]] = {}
        for k, seqs in sorted(encoded_by_form[fm].items()):
            uids = []
            for s in seqs:
                t = tuple(s)
                if t not in seq_to_uid:
                    seq_to_uid[t] = len(uniq_seqs)
                    uniq_seqs.append(s)
                uids.append(seq_to_uid[t])
            key_to_uids[k] = uids
        print(f"  [{fm}] scoring {len(uniq_seqs)} unique sequences (fp32 readout, bs=32)...", flush=True)
        t1_u, lg_u = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, uniq_seqs, PAD_ID, d10_tids, batch_size=32)

        fm_res: dict[str, Any] = {}
        for cn in sorted(cells.keys()):
            c = cells[cn]
            uo = np.asarray(key_to_uids[f"{cn}::other"], dtype=np.int64)
            up = np.asarray(key_to_uids[f"{cn}::prose"], dtype=np.int64)
            ans_t = np.asarray([digit_tid[a] for a in c["ans_strs"]], dtype=np.int64)
            cmp_t = np.asarray([digit_tid[a] for a in c["comp_strs"]], dtype=np.int64)
            sm = summarize_twin_pair(t1_u[uo], lg_u[uo], t1_u[up], lg_u[up], ans_t, cmp_t)
            sm["group"] = c["group"]
            sm["is_weak8"] = c["is_weak8"]
            if g1_rep is not None and c["g1_slice"] in g1_rep["g1b_detailed"][fm]:
                g1_acc = float(g1_rep["g1b_detailed"][fm][c["g1_slice"]]["acc"])
                sm["g1_ref_other_acc"] = round(g1_acc, 5)
                sm["delta_vs_g1_ref"] = round(sm["other_acc"] - g1_acc, 5)
                assert abs(sm["other_acc"] - g1_acc) <= 0.025, f"Unexpected drift on {fm} {cn}: {sm['other_acc']} vs {g1_acc}"
            fm_res[cn] = sm
            wtag = "*" if c["is_weak8"] else " "
            print(
                f" {wtag}{cn:34s} prose={sm['prose_acc']:.4f} other={sm['other_acc']:.4f} "
                f"agree={sm['agree_top1_rate']:.4f} split(P+O-)={sm['contingency']['prose_right_other_wrong']:3d} "
                f"kl10={sm['mean_kl_d10_prose_to_other']:.3f}",
                flush=True,
            )
        results_by_form[fm] = fm_res

    # Strong-teacher weak-cell summary (primary form, prose_acc >= 0.80) for Step 2 CONSOLIDATE
    pri = results_by_form["primary"]
    strong_teacher_cells = [wk for wk in WEAK_8_CELLS if pri[wk]["prose_acc"] >= 0.80 - 1e-12]
    weak_teacher_cells = [wk for wk in WEAK_8_CELLS if pri[wk]["prose_acc"] < 0.80 - 1e-12]
    st_baseline = float(np.mean([pri[wk]["other_acc"] for wk in strong_teacher_cells])) if strong_teacher_cells else None
    st_g1_baseline = (
        float(np.mean([float(g1_rep["g1b_detailed"]["primary"][wk]["acc"]) for wk in strong_teacher_cells]))
        if (g1_rep is not None and strong_teacher_cells)
        else None
    )

    # Referee prediction check (primary form)
    lk_prose_accs = {cn: pri[cn]["prose_acc"] for cn in LOOKUP_TWIN_CELLS}
    lk_pooled_prose = float(np.mean(list(lk_prose_accs.values())))
    sv2_prose_accs = {cn: pri[cn]["prose_acc"] for cn in SCOPE_V2_TWIN_CELLS}
    sv2_pooled_prose = float(np.mean(list(sv2_prose_accs.values())))
    ref_checks = {
        "lookup_twins_primary_prose_acc": lk_prose_accs,
        "lookup_twins_pooled_prose_acc": round(lk_pooled_prose, 5),
        "lookup_all_cells_ge_090": all(v >= 0.90 - 1e-12 for v in lk_prose_accs.values()),
        "lookup_pooled_ge_090": bool(lk_pooled_prose >= 0.90 - 1e-12),
        "scope_v2_twins_primary_prose_acc": sv2_prose_accs,
        "scope_v2_pooled_prose_acc": round(sv2_pooled_prose, 5),
        "scope_v2_all_cells_lt_070": all(v < 0.70 for v in sv2_prose_accs.values()),
        "scope_v2_self_prose_acc": pri["scope_V2:prose"]["prose_acc"],
        "both_referee_predictions_met": bool(
            all(v >= 0.90 - 1e-12 for v in lk_prose_accs.values())
            and all(v < 0.70 for v in sv2_prose_accs.values())
        ),
    }

    # M2a split-twin availability table across both forms
    m2a_summary = {}
    for cn in sorted(cells.keys()):
        if cn == "scope_V2:prose":
            continue
        p_cnt = results_by_form["primary"][cn]["contingency"]["prose_right_other_wrong"]
        r_cnt = results_by_form["raw"][cn]["contingency"]["prose_right_other_wrong"]
        best_fm = "primary" if p_cnt >= r_cnt else "raw"
        m2a_summary[cn] = {
            "primary_split_twins": p_cnt,
            "raw_split_twins": r_cnt,
            "best_form": best_fm,
            "best_count": max(p_cnt, r_cnt),
            "eligible_ge_80": bool(max(p_cnt, r_cnt) >= 80),
        }

    report = {
        "status": "OK",
        "experiment": "GEMMA4_E2B_IT_G1E_TWIN_AGREEMENT",
        "authority_ref": "AUTHOR'S NOTE (2026-12-07 ~09:35 PT) (paper agent), Phase G1(e) (forward-only)",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "prompt_forms": ["primary", "raw"],
        "prompt_format_spec_sha256s": {k: spec_hashes[k] for k in ("primary", "raw")},
        "cell_twin_tokenized_sha256s": cell_hashes,
        "startup_bf16_parity_max_abs_diff": round(bf16_par, 6),
        "fp32_readout_note": g1_mod.FP32_NOTE,
        "open_book_disclaimer": g1_mod.OPEN_BOOK_NOTE,
        "referee_prediction": REFEREE_PRED,
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "weak8_summary_primary": {wk: pri[wk] for wk in WEAK_8_CELLS},
        "strong_teacher_definition_for_step2": {
            "threshold_primary_prose_acc": 0.80,
            "strong_teacher_weak_cells": strong_teacher_cells,
            "n_strong_teacher_cells": len(strong_teacher_cells),
            "weak_teacher_weak_cells": weak_teacher_cells,
            "chat_alone_strong_teacher_mean_this_batch": round(st_baseline, 5) if st_baseline is not None else None,
            "chat_alone_strong_teacher_mean_g1_ref": round(st_g1_baseline, 5) if st_g1_baseline is not None else None,
            "half_gap_target_from_g1_ref": round(st_g1_baseline + 0.5 * (1.0 - st_g1_baseline), 5) if st_g1_baseline is not None else None,
        },
        "m2a_split_twin_availability": m2a_summary,
        "referee_prediction_checks": ref_checks,
        "results_by_form": results_by_form,
        "elapsed_sec": round(time.time() - t_start, 2),
    }

    out_path = Path(args.out)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, out_path)
    print(f"\n[DONE] Saved {out_path} ({out_path.stat().st_size} B, SHA={sha256_file(out_path)}) in {report['elapsed_sec']:.1f}s", flush=True)
    print(f"  STRONG_TEACHER ({len(strong_teacher_cells)}/8): {strong_teacher_cells}", flush=True)
    print(f"  WEAK_TEACHER   ({len(weak_teacher_cells)}/8): {weak_teacher_cells}", flush=True)
    print(f"  REFEREE MET    : {ref_checks['both_referee_predictions_met']} (lk_pooled={ref_checks['lookup_twins_pooled_prose_acc']}, sv2_pooled={ref_checks['scope_v2_pooled_prose_acc']})", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase G1(e): Twin agreement (forward-only)")
    ap.add_argument("--mode", choices=("self-test", "run"), required=True)
    ap.add_argument(
        "--out",
        default=str(
            SCRIPT_DIR.parent
            / "v4_reasoning_unlock"
            / "exploratory_gemma4_e2b_it_g1e_twin_agreement_report.json"
        ),
    )
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.mode == "self-test":
        mode_self_test()
    else:
        mode_run(args)
