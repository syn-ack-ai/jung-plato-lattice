#!/usr/bin/env python3
"""Item M7-S3-Bal: Exact 50/50 Scope-Balanced Retrain on Mistral-7B-Instruct-v0.3 (M7_WOV7, s101).

Single-factor scientific ablation vs Iter 1 (M7-G2-pilot-lr15, 1468ad5) & Option A (de159da):
  - Keeps EVERY architectural, optimizer, curvature, and non-scope data choice IDENTICAL to Iter 1:
      * Model: mistralai/Mistral-7B-Instruct-v0.3 (bf16, sdpa, TF32=False)
      * Heads: M7_WOV7 (L18H0, L19H8, L19H9, L20H28, L21H7, L24H6, L30H26; 3,670,016 params)
      * Cached native K-FAC: kfac_m7_wov7_bigchat_1024.pt (SHA b6492f6d9e99..., 0 K-FAC rebuild)
      * Schedule: LR=1.5e-4 -> 1.5e-5 (warmup 30, cosine 1,000 steps), mu=2000, s101 (RNG 20262961)
      * All 7,600 non-scope training slots (lk2, lk3, alias, fab, eib, etc.) 100% bit-for-bit identical
        to Item W / Mix A!
  - ONE controlled change: Scope Mix B_bal replaces Mix A's 1,250 outer / 750 inner (+500 net outer
    excess; 625 outer vs 375 inner on return-bearing Python items) with an EXACT 50/50 scope mix
    built 100% from Item W's audited templates (ZERO new templates, ZERO V:S1/S2/S3 overlap),
    stratified orthogonally across ALL 3-way (role, form, has_ret) AND (form, has_ret, order) cells:
      * 400 kept original outer (100/subtag = 50 pri + 50 raw each; 200 Python w/ return, 200 prose)
      * 600 varied minimal pairs = 1,200 slots (300 pri + 300 raw pairs; independently stratified per
        form -> 75/shape/form, 150T/150F per form, pooled 300 global / 150 list_mut / 150 dict_mut)
      * 400 extra varied inner-only slots (200 pri + 200 raw; independently stratified per form ->
        50/shape/form, 100T/100F per form, pooled 200 global / 100 list_mut / 100 dict_mut)
      => EXACT totals across 2,000 scope items:
         - Every one of the 8 (role, form, has_ret) cells == EXACTLY 250 (250 * 8 = 2,000)
         - Every one of the 8 (form, has_ret, order) cells across the 1,600 varied items == EXACTLY 200

Hypothesis tested:
  - Iter 1 Free Addition A proved V:S3's -37.5 pp drop (1.000 -> 0.625 pri; 0.994 -> 0.544 raw) is
    distributed across all 5 essential mid-layer heads rather than one bad head.
  - If exact 50/50 scope + return balance heals V:S3 (>= 0.775 pri) while holding V_ALL_7 >= 0.815,
    WEAK-8 >= 0.865, 0 missed c2: stay-out bars, and fp32 chat50 KL <= 5.5e-5, KEEP & scale to 3 seeds.
  - If V:S3 stays < 0.72 even at exact 50/50 balance, outer-frequency bias is ruled out and the next
    pivot is K-FAC curvature protection on disjoint synthetic function-return queries (0 task training
    on return values).

Safety invariants:
  - 300 W GPU cap, TF32=False, zero_text_stored=True, 0 paper/ edits, privacy-clean JSON (no hostnames),
    resume-safe checkpoints in dedicated mistral7b_it_item_m7_s3_bal_5050/ dir (never overwrites).
  - Exact Guard #1 SentencePiece concat parity + ans_tid != 29473 on 100% of 9,600 training items.
  - Exact 0.000e+00 Phase B IEEE fp32 ZERO_CONTROL parity gate + <128 MB residual VRAM check.
"""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import hashlib
import json
import os
import platform
import random
import re
import sys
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

import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_audit_b_and_item_v_cuda as abv_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_kv14_frozen_key_alignment_cuda as kv14_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w3s_small_dolly64_kfac_cuda as w3s_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_y2g_spec4_l29h5_cuda as y2g_mod  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g1_gap_census_cuda as m7g1  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g2_3seed_option_a_cuda as opt_a  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g2_pilot_lr15_cuda as m7lr15  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g2_pilot_s101_wov7_cuda as m7p  # noqa: E402


# ---------------------------------------------------------------------------
# Pinned Constants
# ---------------------------------------------------------------------------
SEED_M7_S3_BAL_SCOPE = 20262981
EXPECTED_KFAC_SHA_PREFIX = m7lr15.EXPECTED_KFAC_SHA_PREFIX  # "b6492f6d9e99"

# Pre-registered KEEP criteria vs Iter 1 (1468ad5: V:S3=0.625, V_ALL_7=0.8027, WEAK-8=0.8875, chat50=4.781e-5)
KEEP_MIN_V_S3_PRI = 0.775
PARTIAL_MIN_V_S3_PRI = 0.720
KEEP_MIN_V_ALL_7 = 0.815
KEEP_MIN_WEAK8 = 0.865
KEEP_MAX_CHAT50_KL32 = 5.5e-5


def default_report_path() -> Path:
    return (
        SCRIPT_DIR.parent
        / "v4_reasoning_unlock"
        / "exploratory_mistral7b_it_item_m7_s3_bal_5050_report.json"
    )


def default_ckpt_dir() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts" / "mistral7b_it_item_m7_s3_bal_5050"


def compute_stayout_bars(
    base_cost: dict[str, dict[str, float]],
    edit_cost: dict[str, dict[str, float]],
    tol: float = 0.02,
) -> dict[str, Any]:
    """Exact stay-out bar audit matching Option A (30 cells across FAMILIES_12, missed if edit - base < -tol)."""
    drops: dict[str, float] = {}
    worst_cell = ""
    worst_diff = float("inf")
    n_cells = 0
    for fam in gc_mod.FAMILIES_12:
        for suf, bval in base_cost[fam].items():
            diff = float(edit_cost[fam][suf]) - float(bval)
            cell = f"c2:{fam}:{suf}"
            n_cells += 1
            if diff < worst_diff:
                worst_diff = diff
                worst_cell = cell
            if diff < -float(tol):
                drops[cell] = round(diff, 5)
    assert n_cells == 30, n_cells
    return {
        "n_cells_checked": n_cells,
        "tol": float(tol),
        "n_missed": len(drops),
        "drops_gt_tol": drops,
        "worst_cell": worst_cell,
        "worst_diff": round(worst_diff, 5),
    }


# ---------------------------------------------------------------------------
# Exact 50/50 Scope Mix B_bal Builder (Orthogonally Stratified, 100% Audited W Templates)
# ---------------------------------------------------------------------------
def _expand_per_form_plan(
    spec: tuple[tuple[str, tuple[tuple[str, int, int], ...]], ...],
    expected_total: int,
) -> list[tuple[str, str, bool]]:
    plan: list[tuple[str, str, bool]] = []
    for sh, specs in spec:
        for mech, nt, nf in specs:
            assert abs(nt - nf) <= 1, (sh, mech, nt, nf)
            plan.extend([(sh, mech, True)] * nt)
            plan.extend([(sh, mech, False)] * nf)
    assert len(plan) == expected_total, (len(plan), expected_total)
    return plan


def build_mix_b_bal_5050_raw_and_audit(
    broad_items: list[dict[str, Any]],
    broad_ids: list[list[int]],
    broad_ans: list[int],
    d10_tids_gemma: list[int],
    gtok: Any,
    eval_raw: list[str],
    xs_raw_prompts: list[str],
    v_items: list[dict[str, Any]],
    w_ids: list[list[int]],
    w_ans: list[int],
    w_repl_records: list[dict[str, Any]],
    w_audit: dict[str, Any],
    seed_scope: int = SEED_M7_S3_BAL_SCOPE,
) -> tuple[list[list[int]], list[int], list[str], dict[str, Any]]:
    """Build Exact 50/50 Scope Mix B_bal:
      - 7,600 non-scope slots 100% bit-for-bit identical to Item W / Mix A.
      - 2,000 scope slots = 400 kept original outer (100/subtag: 50 pri + 50 raw)
                          + 600 varied minimal pairs (300 pri + 300 raw, independently stratified per form)
                          + 400 extra varied inner-only slots (200 pri + 200 raw, independently stratified per form).
      => Every one of the 8 (role, form, has_ret) cells == EXACTLY 250!
      => Every one of the 8 (form, has_ret, order) varied cells == EXACTLY 200!
    """
    iw_mod = y2g_mod.iw_mod
    assert len(broad_items) == len(broad_ids) == len(broad_ans) == len(w_ids) == len(w_ans) == 9600
    assert len(d10_tids_gemma) == 10

    orig_forms: list[str] = []
    for x, ids in zip(broad_items, broad_ids):
        rp = str(x["prompt"])
        if ids == g1_mod.encode_raw(gtok, rp):
            orig_forms.append("raw")
        else:
            assert ids == g1_mod.encode_primary(gtok, rp)
            orig_forms.append("pri")
    assert orig_forms.count("pri") == 4800 and orig_forms.count("raw") == 4800

    w_lk_by_slot: dict[int, dict[str, Any]] = {}
    for rec in w_repl_records:
        if rec["family"] in ("lk2", "lk3"):
            w_lk_by_slot[int(rec["slot_idx"])] = rec
    assert len(w_lk_by_slot) == 2000, len(w_lk_by_slot)

    scope_tags = ("scope_V1_A", "scope_V1_B", "scope_V2_A", "scope_V2_B")
    new_ids: list[list[int]] = [list(x) for x in broad_ids]
    new_ans: list[int] = list(broad_ans)
    new_raw: list[str] = [str(x["prompt"]) for x in broad_items]
    nonscope_indices: list[int] = []
    for i, x in enumerate(broad_items):
        if str(x["family_tag"]) not in scope_tags:
            new_ids[i] = list(w_ids[i])
            new_ans[i] = int(w_ans[i])
            if i in w_lk_by_slot:
                new_raw[i] = str(w_lk_by_slot[i]["raw_prompt"])
            nonscope_indices.append(i)
    assert len(nonscope_indices) == 7600, len(nonscope_indices)

    # Genuine raw-vs-raw forbidden set (using bare xs_raw_prompts, never Gemma-wrapped xs_g_dec!)
    forbidden_raw: set[str] = (
        set(eval_raw)
        | set(xs_raw_prompts)
        | {str(x["raw_prompt"]) for x in v_items}
        | {str(x["prompt"]) for x in broad_items}
        | set(new_raw)
    )

    rng = random.Random(int(seed_scope))
    np_rng = np.random.default_rng(int(seed_scope))

    pair_slots_by_form: dict[str, list[tuple[int, int, str, str]]] = {"pri": [], "raw": []}
    extra_slots_by_form: dict[str, list[tuple[int, str, str]]] = {"pri": [], "raw": []}
    kept_orig_by_subtag: dict[str, dict[str, int]] = {}

    for st_nm in scope_tags:
        ix_p = [i for i, x in enumerate(broad_items) if x["family_tag"] == st_nm and orig_forms[i] == "pri"]
        ix_r = [i for i, x in enumerate(broad_items) if x["family_tag"] == st_nm and orig_forms[i] == "raw"]
        assert len(ix_p) == 250 and len(ix_r) == 250

        perm_p = [int(ix_p[k]) for k in np_rng.permutation(250).tolist()]
        perm_r = [int(ix_r[k]) for k in np_rng.permutation(250).tolist()]
        for j in range(0, 150, 2):
            pair_slots_by_form["pri"].append((perm_p[j], perm_p[j + 1], st_nm, "pri"))
            pair_slots_by_form["raw"].append((perm_r[j], perm_r[j + 1], st_nm, "raw"))
        for j in range(150, 200):
            extra_slots_by_form["pri"].append((perm_p[j], st_nm, "pri"))
            extra_slots_by_form["raw"].append((perm_r[j], st_nm, "raw"))
        kept_orig_by_subtag[st_nm] = {"kept_pri": 50, "kept_raw": 50, "kept_total": 100}

    for fm in ("pri", "raw"):
        assert len(pair_slots_by_form[fm]) == 300 and len(extra_slots_by_form[fm]) == 200
        rng.shuffle(pair_slots_by_form[fm])
        rng.shuffle(extra_slots_by_form[fm])

    # Independent per-form 300-pair plans (exact 75/shape/form, 150T/150F per form, |nt-nf|<=1 in every cell,
    # mirrored list_mut/dict_mut across pri & raw so pooled == exact 300 global / 150 list_mut / 150 dict_mut!)
    pair_spec_pri: tuple[tuple[str, tuple[tuple[str, int, int], ...]], ...] = (
        ("if_else",     (("global", 19, 19), ("list_mut", 10, 9), ("dict_mut", 9, 9))),
        ("sibling_fn",  (("global", 18, 19), ("list_mut", 10, 9), ("dict_mut", 9, 10))),
        ("try_except",  (("global", 19, 19), ("list_mut", 9, 10), ("dict_mut", 9, 9))),
        ("try_finally", (("global", 19, 18), ("list_mut", 9, 10), ("dict_mut", 10, 9))),
    )
    pair_spec_raw: tuple[tuple[str, tuple[tuple[str, int, int], ...]], ...] = (
        ("if_else",     (("global", 19, 19), ("list_mut", 9, 9),  ("dict_mut", 9, 10))),
        ("sibling_fn",  (("global", 19, 18), ("list_mut", 10, 9), ("dict_mut", 9, 10))),
        ("try_except",  (("global", 19, 19), ("list_mut", 9, 9),  ("dict_mut", 10, 9))),
        ("try_finally", (("global", 18, 19), ("list_mut", 9, 10), ("dict_mut", 10, 9))),
    )
    pair_plans = {
        "pri": _expand_per_form_plan(pair_spec_pri, 300),
        "raw": _expand_per_form_plan(pair_spec_raw, 300),
    }

    # Independent per-form 200-extra-inner plan (exact 50/shape/form, 100T/100F per form,
    # exact 50T/50F global, 25T/25F list_mut, 25T/25F dict_mut INSIDE EACH FORM!)
    extra_spec_each: tuple[tuple[str, tuple[tuple[str, int, int], ...]], ...] = (
        ("if_else",     (("global", 13, 12), ("list_mut", 6, 7), ("dict_mut", 6, 6))),
        ("sibling_fn",  (("global", 12, 13), ("list_mut", 7, 6), ("dict_mut", 6, 6))),
        ("try_except",  (("global", 13, 12), ("list_mut", 6, 6), ("dict_mut", 6, 7))),
        ("try_finally", (("global", 12, 13), ("list_mut", 6, 6), ("dict_mut", 7, 6))),
    )
    extra_plans = {
        "pri": _expand_per_form_plan(extra_spec_each, 200),
        "raw": _expand_per_form_plan(extra_spec_each, 200),
    }
    for fm in ("pri", "raw"):
        rng.shuffle(pair_plans[fm])
        rng.shuffle(extra_plans[fm])

    ast_totals: Counter[str] = Counter()
    seen_scope_raw: set[str] = set()
    scope_repl_records: list[dict[str, Any]] = []
    counts_by_role_form_ret: Counter[tuple[str, str, bool]] = Counter()
    counts_varied_form_ret_order: Counter[tuple[str, bool, str]] = Counter()
    counts_varied_form_mech_ret: Counter[tuple[str, str, bool]] = Counter()
    counts_pair_shape_ret: Counter[tuple[str, bool]] = Counter()
    counts_extra_shape_ret: Counter[tuple[str, bool]] = Counter()
    ord_ctr: Counter[tuple[str, bool]] = Counter()

    def _next_order(fm: str, has_ret: bool) -> str:
        c = ord_ctr[(fm, has_ret)]
        ord_ctr[(fm, has_ret)] = c + 1
        return "before" if (c % 2 == 0) else "after"

    def _install_slot(
        slot_i: int,
        pp: str,
        ans_d: int,
        fm: str,
        sh: str,
        mech: str,
        is_inn: bool,
        has_ret: bool,
        order: str,
        ret_var: str | None,
        source_kind: str,
    ) -> None:
        sc_ast = iw_mod.scan_scope_mechanisms_ast(pp, expect_return_var=ret_var)
        for ak, av in sc_ast.items():
            if ak == "n_return_stmt":
                assert av == (1 if has_ret else 0), (sh, mech, has_ret, sc_ast)
            else:
                assert av == 0, (sh, mech, is_inn, has_ret, ak, av)
            ast_totals[ak] += av
        enc = g1_mod.encode_raw(gtok, pp) if fm == "raw" else g1_mod.encode_primary(gtok, pp)
        new_ids[slot_i] = enc
        new_ans[slot_i] = int(d10_tids_gemma[int(ans_d)])
        new_raw[slot_i] = pp
        counts_by_role_form_ret[("inner" if is_inn else "outer", fm, has_ret)] += 1
        counts_varied_form_ret_order[(fm, has_ret, order)] += 1
        counts_varied_form_mech_ret[(fm, mech, has_ret)] += 1
        scope_repl_records.append(
            {
                "slot_idx": int(slot_i),
                "form": fm,
                "subtag": sh,
                "mech": mech,
                "is_inner": bool(is_inn),
                "has_return": bool(has_ret),
                "order": order,
                "source_kind": source_kind,
                "raw_prompt": pp,
                "ans_str": str(ans_d),
            }
        )

    # 1. Populate 600 varied minimal pairs (300 pri + 300 raw, independently stratified per form!)
    for fm in ("pri", "raw"):
        for (s_in, s_out, _orig_st, fm_chk), (sh, mech, has_ret) in zip(pair_slots_by_form[fm], pair_plans[fm]):
            assert fm_chk == fm
            order = _next_order(fm, has_ret)
            while True:
                p_in, p_out, d_in, d_out, _pair_rule, ret_var = iw_mod._make_scope_minimal_pair(
                    rng, sh, mech, order, has_ret
                )
                if (
                    p_in not in forbidden_raw
                    and p_out not in forbidden_raw
                    and p_in not in seen_scope_raw
                    and p_out not in seen_scope_raw
                    and p_in != p_out
                ):
                    break
            assert d_in != d_out
            assert iw_mod._exec_w_scope_python(p_in) == str(d_in), (sh, mech, order, has_ret, d_in)
            assert iw_mod._exec_w_scope_python(p_out) == str(d_out), (sh, mech, order, has_ret, d_out)
            seen_scope_raw.add(p_in)
            seen_scope_raw.add(p_out)
            _install_slot(s_in, p_in, d_in, fm, sh, mech, True, has_ret, order, ret_var, "varied_pair")
            _install_slot(s_out, p_out, d_out, fm, sh, mech, False, has_ret, order, ret_var, "varied_pair")
            counts_pair_shape_ret[(sh, has_ret)] += 1

    # 2. Populate 400 extra varied inner-only slots (200 pri + 200 raw, independently stratified per form!)
    for fm in ("pri", "raw"):
        for (s_in, _orig_st, fm_chk), (sh, mech, has_ret) in zip(extra_slots_by_form[fm], extra_plans[fm]):
            assert fm_chk == fm
            order = _next_order(fm, has_ret)
            while True:
                p_in, _p_out, d_in, d_out, _pair_rule, ret_var = iw_mod._make_scope_minimal_pair(
                    rng, sh, mech, order, has_ret
                )
                if p_in not in forbidden_raw and p_in not in seen_scope_raw:
                    break
            assert d_in != d_out
            assert iw_mod._exec_w_scope_python(p_in) == str(d_in), (sh, mech, order, has_ret, d_in)
            seen_scope_raw.add(p_in)
            _install_slot(s_in, p_in, d_in, fm, sh, mech, True, has_ret, order, ret_var, "varied_extra_inner")
            counts_extra_shape_ret[(sh, has_ret)] += 1

    # 3. Verify bit-for-bit equality of all 7,600 non-scope slots vs Item W, and exact 400 kept original scope
    replaced_scope_slots = {r["slot_idx"] for r in scope_repl_records}
    assert len(replaced_scope_slots) == 1600, len(replaced_scope_slots)

    n_nonscope_match_w = sum(
        1 for i in nonscope_indices if new_ids[i] == w_ids[i] and new_ans[i] == w_ans[i]
    )
    assert n_nonscope_match_w == 7600, n_nonscope_match_w
    n_kept_broad = sum(1 for i in range(9600) if new_ids[i] == broad_ids[i] and new_ans[i] == broad_ans[i])
    assert n_kept_broad == 6000, n_kept_broad  # 9,600 - (1,000 lk2 + 1,000 lk3 + 1,600 scope)

    # AST-scan all 200 kept original Python scope items and record kept outer counts
    kept_py_n = 0
    kept_prose_n = 0
    for i, x in enumerate(broad_items):
        ft = str(x["family_tag"])
        if ft in scope_tags and i not in replaced_scope_slots:
            fm = orig_forms[i]
            if ft in ("scope_V1_A", "scope_V2_A"):
                sc_k = iw_mod.scan_scope_mechanisms_ast(
                    str(x["prompt"]),
                    expect_return_var="__ANY_TRAILING_VAR__",
                    allow_discard_underscore_call=True,
                )
                for ak, av in sc_k.items():
                    if ak == "n_return_stmt":
                        assert av == 1, (i, sc_k)
                    else:
                        assert av == 0, (i, ak, av)
                counts_by_role_form_ret[("outer", fm, True)] += 1
                kept_py_n += 1
            else:
                counts_by_role_form_ret[("outer", fm, False)] += 1
                kept_prose_n += 1
    assert kept_py_n == 200 and kept_prose_n == 200, (kept_py_n, kept_prose_n)

    # Strict 3-way orthogonality assertions across EVERY cell (zero confounds!)
    for role in ("inner", "outer"):
        for fm in ("pri", "raw"):
            for hr in (True, False):
                assert counts_by_role_form_ret[(role, fm, hr)] == 250, (
                    role, fm, hr, counts_by_role_form_ret[(role, fm, hr)]
                )
    for fm in ("pri", "raw"):
        for hr in (True, False):
            for od in ("before", "after"):
                assert counts_varied_form_ret_order[(fm, hr, od)] == 200, (
                    fm, hr, od, counts_varied_form_ret_order[(fm, hr, od)]
                )
    for sh in iw_mod.W_SCOPE_SHAPES:
        assert counts_pair_shape_ret[(sh, True)] == 75 and counts_pair_shape_ret[(sh, False)] == 75
        assert counts_extra_shape_ret[(sh, True)] == 50 and counts_extra_shape_ret[(sh, False)] == 50
    for fm in ("pri", "raw"):
        for mech in ("global", "list_mut", "dict_mut"):
            assert counts_varied_form_mech_ret[(fm, mech, True)] == counts_varied_form_mech_ret[(fm, mech, False)], (
                fm, mech, counts_varied_form_mech_ret[(fm, mech, True)], counts_varied_form_mech_ret[(fm, mech, False)]
            )
    assert ast_totals["n_return_stmt"] == 800

    # Genuine raw-vs-raw disjointness audits vs synthetic eval (10,880), X_struct (1,120), AND ALL Item V cells!
    mix_raw_set = set(new_raw)
    assert len(mix_raw_set & set(eval_raw)) == 0, "Mix B_bal overlaps synthetic eval!"
    assert len(mix_raw_set & set(xs_raw_prompts)) == 0, "Mix B_bal overlaps raw X_struct!"
    v_disj_base = abv_mod.verify_template_and_prompt_disjointness(v_items, new_raw, new_raw, eval_raw, gtok=gtok)
    assert v_disj_base["all_cells_zero_prompt_overlap"] and v_disj_base["all_cells_zero_canonical_template_overlap"]

    def_re = re.compile(r"(?m)^\s*def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")
    disc_fns: set[str] = set()
    for p in new_raw + eval_raw:
        disc_fns.update(def_re.findall(p))
    ext_canon = iw_mod._build_extended_canonicalizer(disc_fns)
    mix_tmpls_ext = {ext_canon(p) for p in new_raw}
    v_ext_ov: dict[str, int] = {}
    for cn in abv_mod.V_CELL_ORDER:
        sub = [x["raw_prompt"] for x in v_items if x["cell"] == cn]
        ov = sum(ext_canon(p) in mix_tmpls_ext for p in sub)
        assert ov == 0, f"Extended canonical template overlap on {cn}: {ov}"
        v_ext_ov[cn] = ov

    mix_ids_sha = v0935.sha256_id_lists(new_ids)
    mix_raw_sha = hashlib.sha256("\x00".join(new_raw).encode("utf-8")).hexdigest()
    audit = {
        "mix_name": "M7_MIX_B_BAL_5050_SCOPE_W_TABLES_EXACT",
        "seed_scope": int(seed_scope),
        "total_items": 9600,
        "kept_original_broad_items": n_kept_broad,
        "nonscope_exact_bit_match_vs_item_w": n_nonscope_match_w,
        "item_w_reference_ids_sha256": str(w_audit["w_ids_sha256"]),
        "replaced_by_family": {"lk2": 1000, "lk3": 1000, "scope": 1600},
        "scope_balance_3way_exact_250_each": {
            f"{r}_{f}_ret{int(hr)}": int(counts_by_role_form_ret[(r, f, hr)])
            for r in ("inner", "outer")
            for f in ("pri", "raw")
            for hr in (True, False)
        },
        "varied_order_balance_3way_exact_200_each": {
            f"{f}_ret{int(hr)}_{od}": int(counts_varied_form_ret_order[(f, hr, od)])
            for f in ("pri", "raw")
            for hr in (True, False)
            for od in ("before", "after")
        },
        "varied_form_mech_ret_counts": {
            f"{f}_{m}_ret{int(hr)}": int(counts_varied_form_mech_ret[(f, m, hr)])
            for f in ("pri", "raw")
            for m in ("global", "list_mut", "dict_mut")
            for hr in (True, False)
        },
        "kept_orig_by_subtag": kept_orig_by_subtag,
        "ast_totals_varied_1600": dict(ast_totals),
        "item_v_zero_prompt_and_template_overlap_verified": True,
        "item_v_extended_template_overlap": v_ext_ov,
        "gemma_mix_ids_sha256": mix_ids_sha,
        "mix_raw_sha256": mix_raw_sha,
        "_nonscope_indices": nonscope_indices,
    }
    return new_ids, new_ans, new_raw, audit


def build_mistral_mix_b_bal_tokens(
    mtok: Any, tok_info: dict[str, Any]
) -> tuple[list[list[int]], list[int], dict[str, Any], list[int]]:
    """Build exact Mix B_bal raw items + native Mistral tokenization with Guard #1 parity on 100% of 9,600 items."""
    from transformers import AutoTokenizer

    gtok_snap = (
        Path.home()
        / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots"
        / y2g_mod.EXPECTED_REV_E2B_IT
    )
    gtok = AutoTokenizer.from_pretrained(str(gtok_snap), local_files_only=True)
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)

    v_items = abv_mod.generate_item_v_dataset(abv_mod.SEED_V_GEN, abv_mod.N_PER_CELL)
    g_recs, _, _, _ = g2s1_mod.build_g1_eval_records(gtok)
    eval_raw = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in g_recs]
    mix = v0935.build_training_mixes(qtok, gtok, eval_raw)
    assert v0935.sha256_id_lists(mix["broad_ids"]) == y2g_mod.iw_mod.EXPECTED_BROAD_MIX_SHA
    g_d10 = [int(x) for x in mix["d10_tids"]]

    xs_raw_prompts, _, _ = m7p.build_xstruct_14_raw_prompts(set(eval_raw), n_per=80)
    xs_g_ids = [g1_mod.encode_primary(gtok, p) for p in xs_raw_prompts]
    assert v0935.sha256_id_lists(xs_g_ids) == y2g_mod.iw_mod.EXPECTED_XSTRUCT_FULL_SHA
    xs_g_dec = [gtok.decode(x[1:], skip_special_tokens=False) for x in xs_g_ids]

    # Pass xs_g_dec to build_item_w_training_mix to preserve exact EXPECTED_W_MIX_IDS_SHA bit-parity!
    w_ids, w_ans, w_repl, w_audit = y2g_mod.iw_mod.build_item_w_training_mix(
        mix["broad_items"],
        mix["broad_ids"],
        [int(x) for x in mix["broad_ans"]],
        g_d10,
        gtok,
        eval_raw,
        xs_g_dec,
        v_items,
        y2g_mod.w2_mod.SEED_W_GEN_REUSED,
    )
    assert w_audit["w_ids_sha256"] == y2g_mod.w2_mod.EXPECTED_W_MIX_IDS_SHA

    # Pass genuine bare xs_raw_prompts into Mix B_bal for true raw-vs-raw X_struct disjointness!
    mix_g_ids, mix_g_ans, mix_raw, bal_audit = build_mix_b_bal_5050_raw_and_audit(
        mix["broad_items"],
        mix["broad_ids"],
        [int(x) for x in mix["broad_ans"]],
        g_d10,
        gtok,
        eval_raw,
        xs_raw_prompts,
        v_items,
        w_ids,
        w_ans,
        w_repl,
        w_audit,
        SEED_M7_S3_BAL_SCOPE,
    )
    nonscope_indices = list(bal_audit.pop("_nonscope_indices"))

    tr_ids: list[list[int]] = []
    tr_ans: list[int] = []
    n_pri = 0
    n_raw = 0
    for i in range(9600):
        rp = str(mix_raw[i])
        is_raw = (mix_g_ids[i] == g1_mod.encode_raw(gtok, rp))
        if not is_raw:
            assert mix_g_ids[i] == g1_mod.encode_primary(gtok, rp), f"Mix B_bal form mismatch at {i}"
        ans_s = gtok.decode([int(mix_g_ans[i])], skip_special_tokens=False)
        forms = m7g1.render_mistral_forms(mtok, rp)
        if is_raw:
            n_raw += 1
            base_txt, base_ids = forms["raw"]
            add_sp = True
        else:
            n_pri += 1
            base_txt, base_ids = forms["pri_space"]
            add_sp = False
            assert "<thought>" not in base_txt and "<start_of_turn>" not in base_txt
        c_ids = [int(x) for x in mtok.encode(base_txt + ans_s, add_special_tokens=add_sp)]
        if not c_ids or c_ids[0] != m7g1.MISTRAL_BOS_ID:
            c_ids = [m7g1.MISTRAL_BOS_ID] + c_ids
        assert len(c_ids) == len(base_ids) + 1 and c_ids[:-1] == base_ids, (
            f"Guard #1 Mix B_bal concat parity fail at i={i} is_raw={is_raw} ans={ans_s!r}"
        )
        ans_tid = int(c_ids[-1])
        assert ans_tid != m7g1.MISTRAL_SPACE_TID, f"Guard #1 hit 29473 on Mix B_bal i={i}!"
        assert base_ids[0] == m7g1.MISTRAL_BOS_ID and (len(base_ids) < 2 or base_ids[1] != m7g1.MISTRAL_BOS_ID)
        tr_ids.append(base_ids)
        tr_ans.append(ans_tid)
    assert n_pri == 4800 and n_raw == 4800
    bal_audit["mistral_tr_ids_sha256"] = v0935.sha256_id_lists(tr_ids)
    bal_audit["mistral_guard1_concat_parity_100pct"] = True
    return tr_ids, tr_ans, bal_audit, nonscope_indices


# ---------------------------------------------------------------------------
# CPU Self-Test (--mode self_test)
# ---------------------------------------------------------------------------
def run_self_test(report_path: Path) -> None:
    import torch
    from transformers import AutoTokenizer

    assert "paper" not in report_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    kv14_mod._assert_no_privacy_leak(Path(__file__).read_text(encoding="utf-8"), "self_script")
    w3s_mod.assert_gpu_power_cap_le_300w(300.01)

    # Verify compute_stayout_bars helper on synthetic cost dict
    dummy_b = {fam: {"A": 0.9, "B": 0.9} for fam in gc_mod.FAMILIES_12}
    dummy_b["lookup_2assign"].update({"A2": 0.9, "A3": 0.9})
    dummy_b["lookup_3assign"].update({"A2": 0.9, "A3": 0.9})
    dummy_b["compute_inc"].update({"A2": 0.9, "A3": 0.9})
    dummy_e = {fam: dict(v) for fam, v in dummy_b.items()}
    dummy_e["alias_chain"]["B"] = 0.87
    sb = compute_stayout_bars(dummy_b, dummy_e, tol=0.02)
    assert sb["n_missed"] == 1 and "c2:alias_chain:B" in sb["drops_gt_tol"]

    kfac_path = m7p.default_ckpt_dir() / "kfac_m7_wov7_bigchat_1024.pt"
    ref_lr15_path = m7lr15.default_report_path()
    ref_3e4_path = m7p.default_report_path()
    assert kfac_path.is_file(), f"Missing cached K-FAC: {kfac_path}"
    assert ref_lr15_path.is_file(), f"Missing committed Iter 1 lr15 report: {ref_lr15_path}"
    assert ref_3e4_path.is_file(), f"Missing committed 3e-4 report: {ref_3e4_path}"
    kfac_sha = old_s2.sha256_file(kfac_path)
    assert kfac_sha.startswith(EXPECTED_KFAC_SHA_PREFIX), (kfac_sha, EXPECTED_KFAC_SHA_PREFIX)

    # Verify exact schemas of BOTH upstream committed reports read by run_all()!
    ref_lr15 = json.loads(ref_lr15_path.read_text(encoding="utf-8"))
    ref1 = ref_lr15["bf16_evals"]["M7_WOV7_lr15_step1000"]
    assert "WEAK8_top1" in ref1["pri_aggregates"] and "V_ALL_7_top1" in ref1["pri_aggregates"]
    assert "table_rows_2_top1" in ref1["pri_aggregates"]
    kl_blk = ref_lr15["fp32_stream_kl_evals"]["M7_WOV7_lr15_step1000"]
    assert float(kl_blk["chat50_fp32"]["kl_full_32"]) > 0.0
    assert float(kl_blk["kd_fresh_fp32"]["kl_full_32"]) > 0.0
    ref_3e4 = json.loads(ref_3e4_path.read_text(encoding="utf-8"))
    assert len(str(ref_3e4["datasets_and_kfac"]["kd_fresh_gen_stats"]["replies_tok_ids_sha256"])) == 64

    snap = m7g1.mistral_snapshot_dir()
    mtok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    tok_info = m7g1.verify_mistral_tokenizer_hygiene(mtok)

    # Full Mix B_bal build + 3-way exact balance asserts + Item V zero-overlap + Guard #1 on 100% of 9,600 items!
    tr_ids, tr_ans, bal_audit, nonscope_indices = build_mistral_mix_b_bal_tokens(mtok, tok_info)
    assert len(tr_ids) == 9600 and len(tr_ans) == 9600 and len(nonscope_indices) == 7600

    # Verify ALL 7,600 non-scope Mistral (tr_ids, tr_ans) slots match Mix A bit-for-bit individually!
    cpu = m7p.build_all_option_c_cpu_inputs(mtok, tok_info)
    n_nonscope_eq = sum(
        1 for i in nonscope_indices if tr_ids[i] == cpu["tr_ids"][i] and tr_ans[i] == cpu["tr_ans"][i]
    )
    assert n_nonscope_eq == 7600, f"Expected all 7,600 non-scope Mistral slots identical to Mix A, got {n_nonscope_eq}"

    kf = torch.load(kfac_path, map_location="cpu", weights_only=False)
    for li in m7p.M7_WOV7_LAYERS:
        assert tuple(kf["A_mix"][li].shape) == (m7g1.MISTRAL_HIDDEN_SIZE, m7g1.MISTRAL_HIDDEN_SIZE)
    for lh in m7p.M7_WOV7_HEADS:
        assert tuple(kf["G_mix"][lh].shape) == (m7g1.MISTRAL_HEAD_DIM, m7g1.MISTRAL_HEAD_DIM)
    del kf, cpu
    assert json.dumps({"bal_audit": bal_audit, "sb": sb}, allow_nan=False)

    print(
        f"SELF_TEST_OK: Mix B_bal exact 3-way 50/50 verified (all 8 role x form x ret == 250, "
        f"all 8 form x ret x order == 200, 0 Item V & raw X_struct overlap, 100% Guard #1 SP parity, "
        f"7600/7600 non-scope Mistral slots match Mix A, tr_sha={bal_audit['mistral_tr_ids_sha256'][:12]}, "
        f"kfac={kfac_sha[:12]}, privacy clean).",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Main Run (--mode run)
# ---------------------------------------------------------------------------
def run_all(report_path: Path) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    assert platform.system() == "Linux", "HARD_BLOCK: runs on Linux CUDA host!"
    assert torch.cuda.is_available()
    assert "paper" not in report_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    pwr_cap = w3s_mod.assert_gpu_power_cap_le_300w(300.01)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32

    kfac_path = m7p.default_ckpt_dir() / "kfac_m7_wov7_bigchat_1024.pt"
    assert kfac_path.is_file(), f"Missing cached K-FAC: {kfac_path}"
    kfac_sha = old_s2.sha256_file(kfac_path)
    assert kfac_sha.startswith(EXPECTED_KFAC_SHA_PREFIX), (kfac_sha, EXPECTED_KFAC_SHA_PREFIX)
    kf_payload = torch.load(kfac_path, map_location="cpu", weights_only=False)
    A_mix_cpu_f32 = {int(k): v.float().cpu() for k, v in kf_payload["A_mix"].items()}
    G_mix_cpu_f32 = {(int(k[0]), int(k[1])): v.float().cpu() for k, v in kf_payload["G_mix"].items()}
    A_parts_cpu_f32 = {
        pk: {int(k): v.float().cpu() for k, v in pv.items()}
        for pk, pv in kf_payload["A_parts"].items()
    }
    G_parts_cpu_f32 = {
        pk: {(int(k[0]), int(k[1])): v.float().cpu() for k, v in pv.items()}
        for pk, pv in kf_payload["G_parts"].items()
    }

    ref_lr15 = json.loads(m7lr15.default_report_path().read_text(encoding="utf-8"))
    ref_3e4 = json.loads(m7p.default_report_path().read_text(encoding="utf-8"))

    snap = m7g1.mistral_snapshot_dir()
    mtok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    tok_info = m7g1.verify_mistral_tokenizer_hygiene(mtok)

    print("[M7-S3-Bal] Building Mix B_bal (exact 3-way 50/50 scope) + eval datasets on CPU...", flush=True)
    tr_ids, tr_ans, bal_audit, _ = build_mistral_mix_b_bal_tokens(mtok, tok_info)
    cpu = m7p.build_all_option_c_cpu_inputs(mtok, tok_info)
    pri_eval_idxs = [i for c in m7p.EVAL_PRI_CELLS for i in cpu["slice_indices"][c]]
    raw_eval_idxs = [i for c in m7p.EVAL_RAW_CELLS for i in cpu["slice_indices"][c]]

    print(f"[M7-S3-Bal] Loading {m7g1.MODEL_ID_MISTRAL} (bf16, sdpa, pwr_cap={pwr_cap:.1f}W)...", flush=True)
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
    hd = m7g1.MISTRAL_HEAD_DIM
    orig_q_slices = {
        (li, hi): lm.layers[li].self_attn.q_proj.weight.detach()[hi * hd : (hi + 1) * hd, :].cpu().clone()
        for (li, hi) in m7p.M7_WOV7_HEADS
    }

    # Verify untouched chat50 & KD fresh reply SHAs against committed 7a00847
    chat50_reps, chat50_rep_sha, _ = m7p.batch_greedy_generate_mistral(model, cpu["chat50_ids"], 48, 10, dev)
    assert chat50_rep_sha == m7p.EXPECTED_M7_CHAT50_SHA, (chat50_rep_sha, m7p.EXPECTED_M7_CHAT50_SHA)
    kd_reps, kd_rep_sha, _ = m7p.batch_greedy_generate_mistral(model, cpu["kd_fresh_ids"], 48, 20, dev)
    exp_kd_sha = ref_3e4["datasets_and_kfac"]["kd_fresh_gen_stats"]["replies_tok_ids_sha256"]
    assert kd_rep_sha == exp_kd_sha, (kd_rep_sha, exp_kd_sha)
    chat50_full = [p + r for p, r in zip(cpu["chat50_ids"], chat50_reps)]
    chat50_plens = [len(p) for p in cpu["chat50_ids"]]
    kd_full = [p + r for p, r in zip(cpu["kd_fresh_ids"], kd_reps)]
    kd_plens = [len(p) for p in cpu["kd_fresh_ids"]]

    # Resume-safe training (never silently overwrites partial or existing checkpoints!)
    ckpt_dir = default_ckpt_dir()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    p500 = ckpt_dir / "m7_wov7_s101_s3bal_step500.pt"
    p1000 = ckpt_dir / "m7_wov7_s101_s3bal_step1000.pt"

    resumed = opt_a.try_resume_seed_ckpts(
        p500, p1000, m7p.M7_WOV7_HEADS, 101, m7p.SEED_M7_TRAIN_S101, "M7_WOV7_S3BAL"
    )
    if resumed is not None:
        dq_500, dq_1000, tr_info = resumed
        print("[M7-S3-Bal] Resumed verified existing s101 s3bal checkpoints!", flush=True)
    else:
        assert not p500.exists() and not p1000.exists(), (
            f"Refusing to overwrite partial/existing checkpoint(s): p500={p500.exists()}, p1000={p1000.exists()}"
        )
        print("[M7-S3-Bal] Training M7_WOV7 s101 on Exact 50/50 Mix B_bal (LR=1.5e-4, mu=2000, 1,000 steps)...", flush=True)
        dq_500, dq_1000, tr_info = opt_a.train_one_seed_qrow(
            lm,
            W_lm,
            m7p.M7_WOV7_HEADS,
            m7p.M7_WOV7_LAYERS,
            A_mix_cpu_f32,
            G_mix_cpu_f32,
            A_parts_cpu_f32,
            G_parts_cpu_f32,
            tr_ids,
            tr_ans,
            seed=101,
            rng_seed=m7p.SEED_M7_TRAIN_S101,
            ckpt_500_path=p500,
            ckpt_1000_path=p1000,
            arm_tag="M7_WOV7_S3BAL",
            dev=dev,
            run_grad_parity=True,
        )

    # Full bf16 evaluations: UNTOUCHED, step 500, step 1,000
    print("[M7-S3-Bal] Evaluating UNTOUCHED, step 500, and step 1,000 (bf16)...", flush=True)
    m7p.apply_or_restore_mistral_q_deltas(lm, orig_q_slices, None)
    ev_base, _, _ = opt_a.eval_bf16_arm_with_hits(
        model, lm, W_lm, cpu["records"], pri_eval_idxs, raw_eval_idxs,
        cpu["wt2_eval_raw"], cpu["wt2_eval_bos"], cpu["chat50_ids"], chat50_reps, tok_info, dev,
    )
    assert ev_base["bf16_greedy_chat50"]["n_identical_of_50"] == 50
    m7p.apply_or_restore_mistral_q_deltas(lm, orig_q_slices, dq_500)
    ev_500, _, _ = opt_a.eval_bf16_arm_with_hits(
        model, lm, W_lm, cpu["records"], pri_eval_idxs, raw_eval_idxs,
        cpu["wt2_eval_raw"], cpu["wt2_eval_bos"], cpu["chat50_ids"], chat50_reps, tok_info, dev,
    )
    m7p.apply_or_restore_mistral_q_deltas(lm, orig_q_slices, dq_1000)
    ev_1000, _, _ = opt_a.eval_bf16_arm_with_hits(
        model, lm, W_lm, cpu["records"], pri_eval_idxs, raw_eval_idxs,
        cpu["wt2_eval_raw"], cpu["wt2_eval_bos"], cpu["chat50_ids"], chat50_reps, tok_info, dev,
    )

    # 7-head ZERO_dQ screen on step 1,000 (V:S3, V:T1, V:S1, scope_V1, table_rows_2)
    print("[M7-S3-Bal] Running 7-head ZERO_dQ attribution screen on s3bal@1000...", flush=True)
    fa_a_s3bal = m7lr15.run_free_addition_a_7head_screen(
        lm, W_lm, orig_q_slices, dq_1000, cpu["records"], cpu["slice_indices"], tok_info, dev, label="s3bal_step1000"
    )

    # Restore exact untouched weights & verify before Phase B fp32 streaming
    m7p.apply_or_restore_mistral_q_deltas(lm, orig_q_slices, None)
    for (li, hi), orig_s in orig_q_slices.items():
        cur_s = lm.layers[li].self_attn.q_proj.weight.detach()[hi * hd : (hi + 1) * hd, :].cpu()
        assert torch.equal(cur_s, orig_s), f"Pre-PhaseB restore mismatch at L{li}H{hi}"

    # Stay-out bars audit vs UNTOUCHED
    stayout_500 = compute_stayout_bars(ev_base["cost_families_12_pri"], ev_500["cost_families_12_pri"])
    stayout_1000 = compute_stayout_bars(ev_base["cost_families_12_pri"], ev_1000["cost_families_12_pri"])

    # Phase B: Exact layer-streamed IEEE fp32 KL on chat50 & OASST2 KD fresh (batch_size=10 matching m7p/lr15/opt_a)
    print("[M7-S3-Bal] Phase B: Moving model to CPU for exact layer-streamed IEEE fp32 KL...", flush=True)
    model_cpu = model.to("cpu")
    del model, lm, W_lm, cpu
    gc.collect()
    torch.cuda.empty_cache()

    lm_cpu = model_cpu.model
    W_lm_cpu = model_cpu.lm_head.weight.detach()
    chat50_ctx = m7p.build_fp32_stream_context(lm_cpu, chat50_full, chat50_plens, m7p.START_LAYER_M7, dev, batch_size=10)
    kd_ctx = m7p.build_fp32_stream_context(lm_cpu, kd_full, kd_plens, m7p.START_LAYER_M7, dev, batch_size=10)

    kl_c50_z = m7p.eval_fp32_stream_kl(lm_cpu, W_lm_cpu, chat50_ctx, None, dev)
    kl_kd_z = m7p.eval_fp32_stream_kl(lm_cpu, W_lm_cpu, kd_ctx, None, dev)
    assert kl_c50_z["kl_full_32"] == 0.0 and kl_c50_z["tf_id48_identical_rate"] == 1.0, kl_c50_z
    assert kl_kd_z["kl_full_32"] == 0.0 and kl_kd_z["tf_id48_identical_rate"] == 1.0, kl_kd_z

    kl_c50_500 = m7p.eval_fp32_stream_kl(lm_cpu, W_lm_cpu, chat50_ctx, dq_500, dev)
    kl_c50_1000 = m7p.eval_fp32_stream_kl(lm_cpu, W_lm_cpu, chat50_ctx, dq_1000, dev)
    kl_kd_500 = m7p.eval_fp32_stream_kl(lm_cpu, W_lm_cpu, kd_ctx, dq_500, dev)
    kl_kd_1000 = m7p.eval_fp32_stream_kl(lm_cpu, W_lm_cpu, kd_ctx, dq_1000, dev)

    del model_cpu, lm_cpu, W_lm_cpu, chat50_ctx, kd_ctx
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    res_mb = round(torch.cuda.memory_allocated(dev) / (1024.0 ** 2), 2)
    assert res_mb < 128.0, f"Residual GPU VRAM {res_mb} MB >= 128 MB"

    # Decision vs Iter 1 (1468ad5, Mix A LR=1.5e-4)
    w8_1000 = float(ev_1000["pri_aggregates"]["WEAK8_top1"])
    v7_1000 = float(ev_1000["pri_aggregates"]["V_ALL_7_top1"])
    vs3_pri = float(ev_1000["key_cells_pri"]["V:S3_scope_return"])
    vs3_raw = float(ev_1000["key_cells_raw"]["V:S3_scope_return"])
    c50_kl = float(kl_c50_1000["kl_full_32"])
    kd_kl = float(kl_kd_1000["kl_full_32"])
    n_miss = int(stayout_1000["n_missed"])

    keep_checks = {
        "V_S3_pri_ge_0775": vs3_pri >= KEEP_MIN_V_S3_PRI,
        "V_ALL_7_ge_0815": v7_1000 >= KEEP_MIN_V_ALL_7,
        "WEAK8_ge_0865": w8_1000 >= KEEP_MIN_WEAK8,
        "zero_missed_c2_bars": n_miss == 0,
        "chat50_kl32_le_5p5e5": c50_kl <= KEEP_MAX_CHAT50_KL32,
    }
    verdict = "KEEP_AND_SCALE_3SEED" if all(keep_checks.values()) else (
        "PARTIAL_OR_TRADEOFF" if vs3_pri >= PARTIAL_MIN_V_S3_PRI else "OUTER_FREQ_RULED_OUT_PIVOT_KFAC_RETURN_GUARD"
    )

    ref1 = ref_lr15["bf16_evals"]["M7_WOV7_lr15_step1000"]
    ref1_kl_blk = ref_lr15["fp32_stream_kl_evals"]["M7_WOV7_lr15_step1000"]
    ref1_kl_c50 = float(ref1_kl_blk["chat50_fp32"]["kl_full_32"])
    ref1_kl_kd = float(ref1_kl_blk["kd_fresh_fp32"]["kl_full_32"])

    comparison_vs_iter1 = {
        "iter1_mix_a_step1000": {
            "WEAK8_pri": float(ref1["pri_aggregates"]["WEAK8_top1"]),
            "WEAK8_raw": float(ref1["raw_aggregates"]["WEAK8_top1"]),
            "table_rows_2_pri": float(ref1["pri_aggregates"]["table_rows_2_top1"]),
            "V_ALL_7_pri": float(ref1["pri_aggregates"]["V_ALL_7_top1"]),
            "V_T1_pri": float(ref1["key_cells_pri"]["V:T1_table_near"]),
            "V_T2_pri": float(ref1["key_cells_pri"]["V:T2_table_markdown"]),
            "V_S1_pri": float(ref1["key_cells_pri"]["V:S1_scope_shapes"]),
            "V_S2_global_pri": float(ref1["key_cells_pri"]["V:S2_global"]),
            "V_S2_no_global_pri": float(ref1["key_cells_pri"]["V:S2_no_global"]),
            "V_S3_pri": float(ref1["key_cells_pri"]["V:S3_scope_return"]),
            "V_S3_raw": float(ref1["key_cells_raw"]["V:S3_scope_return"]),
            "scope_V1_pri": float(ref1["key_cells_pri"]["scope_V1:py_nocmt"]),
            "alias_chain_B": float(ref1["key_cells_pri"]["c2:alias_chain:B"]),
            "chat50_fp32_kl32": ref1_kl_c50,
            "kd_fresh_fp32_kl32": ref1_kl_kd,
        },
        "s3bal_mix_b_step1000": {
            "WEAK8_pri": w8_1000,
            "WEAK8_raw": float(ev_1000["raw_aggregates"]["WEAK8_top1"]),
            "table_rows_2_pri": float(ev_1000["pri_aggregates"]["table_rows_2_top1"]),
            "V_ALL_7_pri": v7_1000,
            "V_T1_pri": float(ev_1000["key_cells_pri"]["V:T1_table_near"]),
            "V_T2_pri": float(ev_1000["key_cells_pri"]["V:T2_table_markdown"]),
            "V_S1_pri": float(ev_1000["key_cells_pri"]["V:S1_scope_shapes"]),
            "V_S2_global_pri": float(ev_1000["key_cells_pri"]["V:S2_global"]),
            "V_S2_no_global_pri": float(ev_1000["key_cells_pri"]["V:S2_no_global"]),
            "V_S3_pri": vs3_pri,
            "V_S3_raw": vs3_raw,
            "scope_V1_pri": float(ev_1000["key_cells_pri"]["scope_V1:py_nocmt"]),
            "alias_chain_B": float(ev_1000["key_cells_pri"]["c2:alias_chain:B"]),
            "chat50_fp32_kl32": c50_kl,
            "kd_fresh_fp32_kl32": kd_kl,
        },
        "delta_s3bal_minus_iter1": {
            "WEAK8_pri": round(w8_1000 - float(ref1["pri_aggregates"]["WEAK8_top1"]), 5),
            "V_ALL_7_pri": round(v7_1000 - float(ref1["pri_aggregates"]["V_ALL_7_top1"]), 5),
            "V_S3_pri": round(vs3_pri - float(ref1["key_cells_pri"]["V:S3_scope_return"]), 5),
            "V_S3_raw": round(vs3_raw - float(ref1["key_cells_raw"]["V:S3_scope_return"]), 5),
            "V_S1_pri": round(float(ev_1000["key_cells_pri"]["V:S1_scope_shapes"]) - float(ref1["key_cells_pri"]["V:S1_scope_shapes"]), 5),
            "scope_V1_pri": round(float(ev_1000["key_cells_pri"]["scope_V1:py_nocmt"]) - float(ref1["key_cells_pri"]["scope_V1:py_nocmt"]), 5),
            "chat50_kl_ratio": round(c50_kl / ref1_kl_c50, 4),
            "kd_fresh_kl_ratio": round(kd_kl / ref1_kl_kd, 4),
        },
    }

    report = {
        "schema": "exploratory_mistral7b_it_item_m7_s3_bal_5050_v1",
        "experiment": "Item M7-S3-Bal: Exact 50/50 Scope-Balanced Retrain (M7_WOV7, s101, LR=1.5e-4, mu=2000)",
        "model_id": m7g1.MODEL_ID_MISTRAL,
        "model_revision": m7g1.EXPECTED_REV_MISTRAL,
        "zero_text_stored": True,
        "hardware_and_safety": {
            "gpu_power_cap_w": pwr_cap,
            "tf32_enabled": False,
            "residual_vram_mb_post_unload": res_mb,
            "total_elapsed_sec": round(time.time() - t0, 2),
        },
        "config": {
            "heads": [f"L{l}H{h}" for l, h in m7p.M7_WOV7_HEADS],
            "kfac_sha256": kfac_sha,
            "lr_peak": m7lr15.LR15_PEAK,
            "mu_kfac": m7lr15.LR15_MU,
            "steps": m7lr15.LR15_STEPS,
            "seed": 101,
            "rng_seed": m7p.SEED_M7_TRAIN_S101,
            "ckpt_500_sha256": old_s2.sha256_file(p500),
            "ckpt_1000_sha256": old_s2.sha256_file(p1000),
        },
        "mix_b_bal_audit": bal_audit,
        "train_info": tr_info,
        "bf16_evals": {
            "UNTOUCHED": ev_base,
            "S3BAL_step500": ev_500,
            "S3BAL_step1000": ev_1000,
        },
        "stayout_bars": {
            "S3BAL_step500": stayout_500,
            "S3BAL_step1000": stayout_1000,
        },
        "free_addition_a_7head_zero_dq_step1000": fa_a_s3bal,
        "fp32_stream_kl_evals": {
            "chat50": {
                "ZERO_CONTROL": kl_c50_z,
                "S3BAL_step500": kl_c50_500,
                "S3BAL_step1000": kl_c50_1000,
            },
            "kd_fresh_oasst2": {
                "ZERO_CONTROL": kl_kd_z,
                "S3BAL_step500": kl_kd_500,
                "S3BAL_step1000": kl_kd_1000,
            },
        },
        "comparison_vs_iter1_lr15": comparison_vs_iter1,
        "decision": {
            "keep_checks": keep_checks,
            "verdict": verdict,
        },
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }

    txt = json.dumps(report, indent=2, allow_nan=False)
    kv14_mod._assert_no_privacy_leak(txt, "m7_s3_bal_report_json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(txt + "\n", encoding="utf-8")
    rep_sha = old_s2.sha256_file(report_path)
    print(
        f"[M7-S3-Bal DONE in {time.time()-t0:.1f}s] verdict={verdict} | "
        f"V:S3={vs3_pri:.4f} (raw {vs3_raw:.4f}) | V_ALL_7={v7_1000:.4f} | WEAK-8={w8_1000:.4f} | "
        f"missed_c2={n_miss} | chat50_kl32={c50_kl:.3e} | report={report_path.name} (sha={rep_sha[:12]})",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--report-path", type=Path, default=default_report_path())
    args = ap.parse_args()
    if args.mode == "self_test":
        run_self_test(args.report_path)
    else:
        run_all(args.report_path)


if __name__ == "__main__":
    main()
