#!/usr/bin/env python3
"""Exploratory Gemma-4-E2B-IT Item Y2-G: SPEC4 + L29H5 (5 Q-row heads) + Dolly-1,024 K-FAC + Scope Mix A.

Scientific purpose (post-KV14 / KV14b, 2026-12-09):
  - KV14b proved L24-L28 MLPs crush L24_out's table lead (0.477 -> 0.140) before L29 rescues it (0.785),
    explaining why SPEC4 (L24H7, L24H3, L20H3, L18H7 — zero edited heads past L24) under-delivered on tables.
  - Item Y2-G adds ONE clean global L14-reading head at L29 (L29H5: 98.8% L14 V_end stream for T1,
    real table_rows_2 load in W3D, clean on alias_chain:B and raw S3) while omitting L29H1, L27H7, and L29H0.
  - Uses kfac_y2g_bigchat_1024 built on W3's exact 1,024 curated Dolly prompts + R0 WT2 + 14 X_struct cells
    (exact 93e324f1 weights), asserting < 1e-5 parity vs ed05fb96 / sqrt(s_w3) on the 3 shared heads
    (L24H7, L24H3, L29H5) and layers (L24, L29) BEFORE applying the 5-head global sqrt(s_y2g) scale-match.
  - Uses Scope Mix A: W's exact lk2/lk3/non-scope 7,600 items bit-for-bit + 500 original outer scope items
    (124/126/126/124 across scope_V1_A/B, scope_V2_A/B; exact 250 pri / 250 raw) + 750 W varied minimal
    pairs (750 inner / 750 outer; clean +/-1 stratification across 4 audited shapes and 3 mechanisms;
    exact 375/375 return-line balance; zero new synthetic templates; V:S1/S2/S3 strictly zero-shot).
  - Trains 3 seeds (s101..s103), 1,000 steps (mu 2000 summed over 5 heads, LR 3e-4, warmup 30, cosine to 0.1x),
    saving & fully evaluating BOTH step 500 and step 1,000 on WEAK-8, all cost bars (including alias_chain:B
    and c2:compute_inc), all Item V cells (primary & raw), IEEE fp32 chat50 KL + id48, and 10-step IEEE fp32
    KD fresh monitor (steps 100..1,000), paired against UNTOUCHED, Item Y (SPEC4@500), W3@500, and W3@1000.

Hard invariants:
  - Q-row-only on the 5 target heads (L13-L14 frozen, exact 3,145,728 trainable params); untargeted exact match.
  - GPU power.limit <= 300 W enforced before GPU work; TF32 strictly False; zero_text_stored = True.
  - Zero edits to any upstream checkpoint/delta; upstream SHAs verified pre- and post-run; zero paper/ edits.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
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

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_audit_b_and_item_v_cuda as abv_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_chat50_fp32_cuda as c50_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step0_loop_cuda as s0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_kd_drift_leak_cuda as kd_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_m_swap3_spec4_cuda as itm_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w2_1000steps_cuda as w2_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w3_bigchat_kfac_cuda as w3_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w3s_small_dolly64_kfac_cuda as w3s_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w_varied_surface_cuda as iw_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_shead_d0_curvature_cuda as sd0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_shead_followups_cuda as fu_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_step0b_and_m2b_qnear_cuda as s0b_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_step4_m4_testa_cuda as s4_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testb_replay_fisher_cuda as tb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testd_d0_curvature_cuda as d0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
EXPECTED_REV_E2B_IT = w3_mod.EXPECTED_REV_E2B_IT
BOS_ID = int(g1_mod.BOS_ID)
PAD_ID = int(g1_mod.PAD_ID)
START_LAYER = 15
N_Q_HEADS = 8
D_MODEL = 1536

EVAL_SCHEMA_VERSION = "gemma4_e2b_it_item_y2g_spec4_l29h5_mixa_v1"
GROUP_NAME = "Y2G_SPEC4_L29H5"
SEEDS_3: tuple[int, int, int] = w3_mod.SEEDS_3

# Target 5-head set: SPEC4 + L29H5 (2 sliding 256d + 3 global 512d = 2,048 * 1,536 = 3,145,728 Q-row params)
Y2G_HEADS: tuple[tuple[int, int], ...] = ((24, 7), (24, 3), (20, 3), (18, 7), (29, 5))
Y2G_LAYERS: tuple[int, ...] = (18, 20, 24, 29)
EXPECTED_HEAD_DIMS_Y2G: dict[int, int] = {18: 256, 20: 256, 24: 512, 29: 512}
EXPECTED_Y2G_PARAMS = 3_145_728

SPEC4_HEADS: tuple[tuple[int, int], ...] = iw_mod.SPEC4  # ((24, 7), (24, 3), (20, 3), (18, 7))
UNION6_HEADS: tuple[tuple[int, int], ...] = w3_mod.UNION6
SHARED_W3_LAYERS: tuple[int, ...] = (24, 29)
SHARED_W3_HEADS: tuple[tuple[int, int], ...] = ((24, 7), (24, 3), (29, 5))
ALL_EVAL_LAYERS: tuple[int, ...] = (15, 18, 20, 24, 27, 29)

FROZEN_MU = float(w3_mod.FROZEN_MU)  # 2000.0 summed over heads
Y2G_TOTAL_STEPS = int(w3_mod.W3_TOTAL_STEPS)  # 1000
Y2G_EARLY_STEP = int(w3_mod.W3_EARLY_STEP)  # 500
MONITOR_STEPS: tuple[int, ...] = w3_mod.MONITOR_STEPS  # (100, 200, ..., 1000)
FROZEN_LR = float(w3_mod.FROZEN_LR)
FROZEN_WARMUP_STEPS = int(w3_mod.FROZEN_WARMUP_STEPS)
FROZEN_COSINE_MIN_MULT = float(w3_mod.FROZEN_COSINE_MIN_MULT)
R0_WEIGHTS: dict[str, float] = dict(w3_mod.R0_WEIGHTS)
R0_PARTS: tuple[str, str, str] = ("wt2", "chat", "xstruct")
EXPECTED_R0_POS_COUNTS: dict[str, int] = dict(kd_mod.EXPECTED_R0_POS_COUNTS)
EXPECTED_R0_TOTAL_POS = int(kd_mod.EXPECTED_R0_TOTAL_POS)
TABLE_2_CELLS: tuple[str, str] = iw_mod.TABLE_2_CELLS
COMPUTE_INC_CELLS: tuple[str, ...] = (
    "c2:compute_inc:A",
    "c2:compute_inc:A2",
    "c2:compute_inc:A3",
    "c2:compute_inc:B",
)

# Pinned W3 (ed05fb96) & Item Y (3c53f0a3) references for exact pre-scale & live parity checks
EXPECTED_W3_KFAC_SHA = w3s_mod.EXPECTED_W3_KFAC_SHA
EXPECTED_W3_SCALE_S = 0.981785075285378
EXPECTED_W3_SQRT_S = 0.9908506826385992
EXPECTED_Y_REPORT_SHA = "3c53f0a3fb4c7ee8f40a6588a469d96b37ce0f8da72d58708ac220a812e735c9"
EXPECTED_Y_DELTA_SHAS_500: dict[int, str] = {
    101: "168d0a6e378ea235a33db0882faa1baa4b435a19de964c75358ae33163da59ed",
    102: "eeefe82f0ccb64cb99eb7ba985ec0cb9b13d5115f46a85d517a10f3208c3c31b",
    103: "429f5b561167cc2f1fc661fdffa248149582d8d91c93ff7849a17b1ff4587ef3",
}
EXPECTED_Y_PREDS_SHAS_500: dict[int, str] = {
    101: "f45fc7467aaed294301a311d3e66791908764308c64a5fab7fe4a6c03497462f",
    102: "d98fabbb724301235db15e5311dac0e0f250da781ea0a2b924ea610aa98767b7",
    103: "5a3c63ced1208317a0474f962fcb295ac1a6b4ab5db540c1bd16ed13a4576917",
}
EXPECTED_Y_CHAT50_S500_SEEDS: tuple[float, float, float] = (
    2.70420877e-05,
    2.81877371e-05,
    2.63356627e-05,
)
EXPECTED_U6B_CHAT50_MEAN = float(w3_mod.EXPECTED_U6B_CHAT50_KL_UNROUNDED)
N_BOOT = 10_000
CI_ZERO_TOL = 1e-12

# Fresh Disjoint Seed Registry (prior global max across all scripts = 20262930)
SEED_Y2G_MIX_A_SCOPE = 20262940
SEED_Y2G_PROBE = 20262941
SEED_Y2G_BOOT_SYNTH = 20262942
SEED_Y2G_BOOT_V_POOL = 20262943
SEED_Y2G_BOOT_V_CLUST = 20262944
SEED_Y2G_BOOT_KL = 20262945
SEED_Y2G_UNIT = 20262946


def default_report_path() -> Path:
    return iw_mod.default_v4_dir() / "exploratory_gemma4_e2b_it_item_y2g_spec4_l29h5_report.json"


def default_out_dir() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts" / "gemma4_e2b_it_item_y2g_spec4_l29h5"


def _item_y_dir() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts" / "gemma4_e2b_it_item_y_spec4_varied_w"


# ==============================================================================
# 1. Scope Mix A Builder (W's exact 7,600 non-scope items + 500 orig outer + 750 varied pairs)
# ==============================================================================
def build_item_y2g_mix_a(
    broad_items: list[dict[str, Any]],
    broad_ids: list[list[int]],
    broad_ans: list[int],
    d10_tids: list[int],
    gtok: Any,
    eval_raw: list[str],
    xs_raw: list[str],
    v_items: list[dict[str, Any]],
    w_ids: list[list[int]],
    w_ans: list[int],
    w_repl_records: list[dict[str, Any]],
    w_audit: dict[str, Any],
    seed_scope: int = SEED_Y2G_MIX_A_SCOPE,
) -> tuple[list[list[int]], list[int], list[str], dict[str, Any]]:
    """Build Mix A: exact W non-scope (7,600) + 500 original outer scope + 750 W varied minimal pairs (1,500)."""
    assert len(broad_items) == 9600 and len(w_ids) == 9600 and len(w_ans) == 9600
    assert str(w_audit["w_ids_sha256"]) == str(w2_mod.EXPECTED_W_MIX_IDS_SHA), w_audit["w_ids_sha256"]

    orig_forms: list[str] = []
    for x, ids in zip(broad_items, broad_ids):
        rp = str(x["prompt"])
        if ids == g1_mod.encode_raw(gtok, rp):
            orig_forms.append("raw")
        else:
            assert ids == g1_mod.encode_primary(gtok, rp)
            orig_forms.append("pri")
    assert orig_forms.count("pri") == 4800 and orig_forms.count("raw") == 4800

    # Map W's 2,000 replaced lk2/lk3 records by slot_idx for bit-for-bit reuse
    w_lk_by_slot: dict[int, dict[str, Any]] = {}
    for rec in w_repl_records:
        if rec["family"] in ("lk2", "lk3"):
            w_lk_by_slot[int(rec["slot_idx"])] = rec
    assert len(w_lk_by_slot) == 2000, len(w_lk_by_slot)

    # Start from BROAD_9600, then copy ALL 7,600 non-scope slots bit-for-bit from W
    scope_tags = ("scope_V1_A", "scope_V1_B", "scope_V2_A", "scope_V2_B")
    new_ids: list[list[int]] = [list(x) for x in broad_ids]
    new_ans: list[int] = list(broad_ans)
    new_raw: list[str] = [str(x["prompt"]) for x in broad_items]
    n_nonscope = 0
    for i, x in enumerate(broad_items):
        if str(x["family_tag"]) not in scope_tags:
            new_ids[i] = list(w_ids[i])
            new_ans[i] = int(w_ans[i])
            if i in w_lk_by_slot:
                new_raw[i] = str(w_lk_by_slot[i]["raw_prompt"])
            n_nonscope += 1
    assert n_nonscope == 7600, n_nonscope

    # Build forbidden raw set (eval + X_struct + Item V + full BROAD_9600 + all W lk2/lk3 replacements)
    forbidden_raw: set[str] = (
        set(eval_raw)
        | set(xs_raw)
        | {str(x["raw_prompt"]) for x in v_items}
        | {str(x["prompt"]) for x in broad_items}
        | set(new_raw)
    )

    # Scope Mix A: replace 1,500 of 2,000 original scope slots (= 750 minimal pairs), keep 500 original outer!
    # Clean +/-1 stratification per subtag (376/374/374/376 replaced -> 124/126/126/124 kept = 125 +/- 1),
    # with EVEN pri/raw counts in every subtag so BOTH twins share subtag AND prompt form,
    # and EXACT 250 pri / 250 raw kept original + EXACT 375 pri pairs / 375 raw pairs replaced!
    rng = random.Random(int(seed_scope))
    np_rng = np.random.default_rng(int(seed_scope))
    scope_slot_plan: tuple[tuple[str, int, int], ...] = (
        ("scope_V1_A", 188, 188),  # 376 replaced (188 pairs), 124 kept (62 pri, 62 raw)
        ("scope_V1_B", 188, 186),  # 374 replaced (187 pairs), 126 kept (62 pri, 64 raw)
        ("scope_V2_A", 186, 188),  # 374 replaced (187 pairs), 126 kept (64 pri, 62 raw)
        ("scope_V2_B", 188, 188),  # 376 replaced (188 pairs), 124 kept (62 pri, 62 raw)
    )
    scope_pair_slots: list[tuple[int, int, str, str]] = []
    kept_orig_by_subtag: dict[str, dict[str, int]] = {}
    for st_nm, kp, kr in scope_slot_plan:
        assert kp % 2 == 0 and kr % 2 == 0 and abs((500 - kp - kr) - 125) <= 1
        ix_p = [i for i, x in enumerate(broad_items) if x["family_tag"] == st_nm and orig_forms[i] == "pri"]
        ix_r = [i for i, x in enumerate(broad_items) if x["family_tag"] == st_nm and orig_forms[i] == "raw"]
        assert len(ix_p) == 250 and len(ix_r) == 250
        pk_p = sorted(int(z) for z in np_rng.choice(ix_p, size=kp, replace=False))
        pk_r = sorted(int(z) for z in np_rng.choice(ix_r, size=kr, replace=False))
        for j in range(0, kp, 2):
            scope_pair_slots.append((pk_p[j], pk_p[j + 1], st_nm, "pri"))
        for j in range(0, kr, 2):
            scope_pair_slots.append((pk_r[j], pk_r[j + 1], st_nm, "raw"))
        kept_orig_by_subtag[st_nm] = {"kept_pri": 250 - kp, "kept_raw": 250 - kr, "kept_total": 500 - kp - kr}

    assert len(scope_pair_slots) == 750
    assert sum(1 for _, _, _, f in scope_pair_slots if f == "pri") == 375
    assert sum(1 for _, _, _, f in scope_pair_slots if f == "raw") == 375
    assert sum(v["kept_total"] for v in kept_orig_by_subtag.values()) == 500
    assert sum(v["kept_pri"] for v in kept_orig_by_subtag.values()) == 250
    assert sum(v["kept_raw"] for v in kept_orig_by_subtag.values()) == 250
    rng.shuffle(scope_pair_slots)

    # 750 varied minimal pairs across W's 4 audited shapes (188/187/188/187 = +/-1),
    # 3 audited mechanisms (375 global / 188 list_mut / 187 dict_mut = +/-1),
    # exact 375/375 return-line balance, and |nt - nf| <= 1 in EVERY (shape, mech) cell!
    per_shape_ret_plan: tuple[tuple[str, tuple[tuple[str, int, int], ...]], ...] = (
        ("if_else",     (("global", 47, 47), ("list_mut", 24, 23), ("dict_mut", 23, 24))),  # 188: 94T, 94F
        ("sibling_fn",  (("global", 47, 46), ("list_mut", 24, 23), ("dict_mut", 23, 24))),  # 187: 94T, 93F
        ("try_except",  (("global", 47, 47), ("list_mut", 23, 24), ("dict_mut", 24, 23))),  # 188: 94T, 94F
        ("try_finally", (("global", 47, 47), ("list_mut", 23, 24), ("dict_mut", 23, 23))),  # 187: 93T, 94F
    )
    shape_mech_ret_plan: list[tuple[str, str, bool]] = []
    for sh, specs in per_shape_ret_plan:
        for mech, nt, nf in specs:
            assert abs(nt - nf) <= 1, (sh, mech, nt, nf)
            shape_mech_ret_plan.extend([(sh, mech, True)] * nt)
            shape_mech_ret_plan.extend([(sh, mech, False)] * nf)
    assert len(shape_mech_ret_plan) == 750
    assert Counter(m for _, m, _ in shape_mech_ret_plan) == {"global": 375, "list_mut": 188, "dict_mut": 187}
    assert sum(1 for _, _, hr in shape_mech_ret_plan if hr) == 375

    ast_totals: Counter[str] = Counter()
    scope_shape_inner: Counter[tuple[str, bool]] = Counter()
    scope_shape_ret_inner: Counter[tuple[str, bool, bool]] = Counter()
    scope_mech_ret_pairs: Counter[tuple[str, bool]] = Counter()
    scope_mech_counts: Counter[str] = Counter()
    scope_repl_records: list[dict[str, Any]] = []
    seen_scope_raw: set[str] = set()

    for pid, ((s_in, s_out, _orig_st, fm), (sh, mech, has_ret)) in enumerate(zip(scope_pair_slots, shape_mech_ret_plan)):
        order = "before" if (pid % 2 == 0) else "after"
        while True:
            p_in, p_out, d_in, d_out, pair_rule, ret_var = iw_mod._make_scope_minimal_pair(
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

        for slot_i, pp, ans_d, comp_d, is_inn in (
            (s_in, p_in, d_in, d_out, True),
            (s_out, p_out, d_out, d_in, False),
        ):
            sc_ast = iw_mod.scan_scope_mechanisms_ast(pp, expect_return_var=ret_var)
            for ak, av in sc_ast.items():
                if ak == "n_return_stmt":
                    assert av == (1 if has_ret else 0), (sh, mech, has_ret, sc_ast)
                else:
                    assert av == 0, (sh, mech, is_inn, has_ret, ak, av)
                ast_totals[ak] += av
            new_raw[slot_i] = pp
            enc_ids = g1_mod.encode_raw(gtok, pp) if fm == "raw" else g1_mod.encode_primary(gtok, pp)
            assert len(enc_ids) >= 2 and enc_ids[0] == BOS_ID and enc_ids[1] != BOS_ID, (slot_i, fm, enc_ids[:4])
            new_ids[slot_i] = enc_ids
            new_ans[slot_i] = d10_tids[ans_d]
            scope_shape_inner[(sh, is_inn)] += 1
            scope_shape_ret_inner[(sh, has_ret, is_inn)] += 1
            scope_repl_records.append({
                "slot_idx": slot_i,
                "family": "scope",
                "subtag": sh,
                "form": fm,
                "cue_key": None,
                "is_recent": None,
                "raw_prompt": pp,
                "ans_str": str(ans_d),
                "comp_str": str(comp_d),
                "pair_id": pid,
                "mech": mech,
                "is_inner": is_inn,
                "has_return": has_ret,
                "pair_rule": pair_rule,
            })
        scope_mech_counts[mech] += 1
        scope_mech_ret_pairs[(mech, has_ret)] += 1

    # Verify exact non-scope bit-for-bit equality vs Item W, and exact kept counts vs BROAD_9600
    n_nonscope_match_w = sum(
        1 for i, x in enumerate(broad_items)
        if str(x["family_tag"]) not in scope_tags and new_ids[i] == w_ids[i] and new_ans[i] == w_ans[i]
    )
    assert n_nonscope_match_w == 7600, n_nonscope_match_w
    n_kept_broad = sum(1 for i in range(9600) if new_ids[i] == broad_ids[i] and new_ans[i] == broad_ans[i])
    assert n_kept_broad == 6100, n_kept_broad  # 9,600 - (1,000 lk2 + 1,000 lk3 + 1,500 scope)

    # Verify +/-1 shape balance & exact 50/50 inner/outer + return balance inside EVERY varied shape
    shape_pair_counts = []
    for sh in iw_mod.W_SCOPE_SHAPES:
        n_in = scope_shape_inner[(sh, True)]
        n_out = scope_shape_inner[(sh, False)]
        assert n_in == n_out and n_in in (187, 188), (sh, n_in, n_out)
        shape_pair_counts.append(n_in)
        rt_in = scope_shape_ret_inner[(sh, True, True)]
        rt_out = scope_shape_ret_inner[(sh, True, False)]
        nr_in = scope_shape_ret_inner[(sh, False, True)]
        nr_out = scope_shape_ret_inner[(sh, False, False)]
        assert rt_in == rt_out and nr_in == nr_out and rt_in + nr_in == n_in and abs(rt_in - nr_in) <= 1
    assert sum(shape_pair_counts) == 750 and max(shape_pair_counts) - min(shape_pair_counts) <= 1
    assert ast_totals["n_return_stmt"] == 750  # 375 inner + 375 outer, never queried

    # AST-scan all 250 kept original Python scope items (124 scope_V1_A + 126 scope_V2_A) for 0 forbidden constructs
    replaced_scope_slots = {r["slot_idx"] for r in scope_repl_records}
    assert len(replaced_scope_slots) == 1500
    kept_py_scope_ast: Counter[str] = Counter()
    kept_py_n = 0
    for i, x in enumerate(broad_items):
        if i not in replaced_scope_slots and str(x["family_tag"]) in ("scope_V1_A", "scope_V2_A"):
            sc_k = iw_mod.scan_scope_mechanisms_ast(
                str(x["prompt"]),
                expect_return_var="__ANY_TRAILING_VAR__",
                allow_discard_underscore_call=True,
            )
            for ak, av in sc_k.items():
                if ak == "n_return_stmt":
                    assert av == 1
                else:
                    assert av == 0, (i, ak, av)
                kept_py_scope_ast[ak] += av
            kept_py_n += 1
    assert kept_py_n == 250, kept_py_n

    # Disjointness audits: 0 overlap vs synthetic eval (10,880), X_struct (1,120), & ALL Item V cells (base + extended)
    mix_raw_set = set(new_raw)
    assert len(mix_raw_set & set(eval_raw)) == 0, "Mix A overlaps synthetic eval!"
    assert len(mix_raw_set & set(xs_raw)) == 0, "Mix A overlaps X_struct!"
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

    # Tokenization boundary check on ALL 1,500 new Mix A scope items + all 10 digits across all 16 (shape, form, has_ret) combos
    checked_scope_combos: set[tuple[str, str, str]] = set()
    for rec in scope_repl_records:
        key = (rec["subtag"], rec["form"], f"ret_{int(bool(rec['has_return']))}")
        rp = rec["raw_prompt"]
        a_s = rec["ans_str"]
        a_t = d10_tids[int(a_s)]
        if rec["form"] == "raw":
            r_ids = g1_mod.encode_raw(gtok, rp)
            assert g1_mod.encode_raw(gtok, rp + a_s) == r_ids + [a_t], (key, a_s)
        else:
            p_ids = g1_mod.encode_primary(gtok, rp)
            pt = g1_mod.render_primary_text(gtok, rp)
            assert gtok.encode(pt + a_s, add_special_tokens=False) == p_ids + [a_t], (key, a_s)
        if key not in checked_scope_combos:
            checked_scope_combos.add(key)
            for dd in range(10):
                ds = str(dd)
                dt = d10_tids[dd]
                if rec["form"] == "raw":
                    assert g1_mod.encode_raw(gtok, rp + ds) == g1_mod.encode_raw(gtok, rp) + [dt], (key, ds)
                else:
                    pt = g1_mod.render_primary_text(gtok, rp)
                    assert gtok.encode(pt + ds, add_special_tokens=False) == g1_mod.encode_primary(gtok, rp) + [dt], (key, ds)
    assert len(checked_scope_combos) == 16, len(checked_scope_combos)

    mix_ids_sha = v0935.sha256_id_lists(new_ids)
    mix_raw_sha = hashlib.sha256("\x00".join(new_raw).encode("utf-8")).hexdigest()
    audit = {
        "mix_name": "Y2G_MIX_A_SCOPE750_W_TABLES_EXACT",
        "seed_scope": int(seed_scope),
        "total_items": 9600,
        "kept_original_broad_items": n_kept_broad,
        "nonscope_exact_bit_match_vs_item_w": n_nonscope_match_w,
        "item_w_reference_ids_sha256": str(w_audit["w_ids_sha256"]),
        "replaced_by_family": {"lk2": 1000, "lk3": 1000, "scope": 1500},
        "form_counts_preserved": {"primary": 4800, "raw": 4800},
        "scope_total_items": 2000,
        "scope_kept_original_outer_total": 500,
        "scope_kept_original_outer_by_subtag": kept_orig_by_subtag,
        "scope_varied_minimal_pairs_total": 750,
        "scope_inner_total": 750,
        "scope_outer_total": 1250,
        "scope_inner_share_overall": 0.375,
        "scope_net_outer_excess": 500,
        "scope_inner_outer_by_shape": {
            sh: {"inner": scope_shape_inner[(sh, True)], "outer": scope_shape_inner[(sh, False)], "inner_share": 0.5}
            for sh in iw_mod.W_SCOPE_SHAPES
        },
        "scope_return_line_balance": {
            "total_pairs_with_return": 375,
            "total_pairs_without_return": 375,
            "return_value_ever_queried": False,
            "by_shape": {
                sh: {
                    "with_return_pairs": int(scope_shape_ret_inner[(sh, True, True)]),
                    "without_return_pairs": int(scope_shape_ret_inner[(sh, False, True)]),
                }
                for sh in iw_mod.W_SCOPE_SHAPES
            },
            "by_mech_pairs": {
                m: {"with_return": int(scope_mech_ret_pairs[(m, True)]), "without_return": int(scope_mech_ret_pairs[(m, False)])}
                for m in ("dict_mut", "global", "list_mut")
            },
        },
        "scope_pair_mechanisms": dict(sorted(scope_mech_counts.items())),
        "scope_all_1500_exec_verified": True,
        "scope_ast_mechanism_scan": {k: int(v) for k, v in sorted(ast_totals.items())},
        "kept_python_scope_ast_scan_250": {
            "n_checked": kept_py_n,
            "n_return_stmt_unqueried_trailing": int(kept_py_scope_ast["n_return_stmt"]),
            "n_forbidden_total": int(sum(v for k, v in kept_py_scope_ast.items() if k != "n_return_stmt")),
        },
        "overlap_vs_eval_10880": 0,
        "overlap_vs_xstruct_1120": 0,
        "item_v_disjointness_base": v_disj_base,
        "item_v_disjointness_extended_w_pools_masked": v_ext_ov,
        "scope_tokenization_boundary_combos_checked": len(checked_scope_combos),
        "mix_a_ids_sha256": mix_ids_sha,
        "mix_a_raw_prompts_sha256": mix_raw_sha,
    }
    return new_ids, new_ans, new_raw, audit


# ==============================================================================
# 2. General Head-Set K-FAC Helpers (R0 rebuild, Dolly-1,024 streaming, Probe & Scale-Match)
# ==============================================================================
def eval_kfac_quad_general(
    dq: dict[tuple[int, int], Any],
    A_map: dict[int, Any],
    G_map: dict[tuple[int, int], Any],
    heads: tuple[tuple[int, int], ...],
) -> tuple[float, dict[str, float]]:
    """Exact 0.5 * sum_{h in heads} Tr(dW_h^T G_h dW_h A_l) in fp64 (KL quadratic scale)."""
    import torch

    tot = 0.0
    per_h: dict[str, float] = {}
    for l, h in heads:
        dw = dq[(l, h)].to(torch.float64)
        a = A_map[l].to(torch.float64)
        g = G_map[(l, h)].to(torch.float64)
        v = float((0.5 * ((g @ dw) * (dw @ a)).sum()).item())
        assert math.isfinite(v) and v >= -1e-15, ((l, h), v)
        v = max(0.0, v)
        per_h[f"L{l}H{h}"] = v
        tot += v
    return tot, per_h


def build_fixed_step0_probe_delta_general(
    heads: tuple[tuple[int, int], ...],
    head_dims: dict[int, int],
    seed: int,
) -> dict[tuple[int, int], Any]:
    """Deterministic zero-leakage step-0 probe delta over `heads` (fp64, each head Frob 1/sqrt(K), total L2 = 1.0)."""
    import torch

    g = torch.Generator().manual_seed(int(seed))
    out: dict[tuple[int, int], Any] = {}
    head_target = 1.0 / math.sqrt(float(len(heads)))
    for l, h in heads:
        hd = int(head_dims[l])
        z = torch.randn((hd, D_MODEL), generator=g, dtype=torch.float64)
        z = z * (head_target / float(z.norm().item()))
        out[(l, h)] = z
    tot = math.sqrt(sum(float((v * v).sum().item()) for v in out.values()))
    assert abs(tot - 1.0) <= 1e-12, tot
    return out


def scale_match_kfac_general(
    A_raw: dict[int, Any],
    G_raw: dict[tuple[int, int], Any],
    A_ref: dict[int, Any],
    G_ref: dict[tuple[int, int], Any],
    probe_dq: dict[tuple[int, int], Any],
    heads: tuple[tuple[int, int], ...],
    layers: tuple[int, ...],
    probe_seed: int,
) -> tuple[dict[int, Any], dict[tuple[int, int], Any], dict[str, Any]]:
    """Scale-match (A_raw, G_raw) symmetrically by sqrt(s) so 5-head penalty(probe_dq) == 93e324f1_penalty(probe_dq)."""
    p_ref, ph_ref = eval_kfac_quad_general(probe_dq, A_ref, G_ref, heads)
    p_raw, ph_raw = eval_kfac_quad_general(probe_dq, A_raw, G_raw, heads)
    assert p_ref > 0.0 and p_raw > 0.0 and math.isfinite(p_ref) and math.isfinite(p_raw), (p_ref, p_raw)
    s_match = p_ref / p_raw
    sqrt_s = math.sqrt(s_match)
    A_sc = {li: (0.5 * (A_raw[li] + A_raw[li].t())) * sqrt_s for li in layers}
    G_sc = {lh: (0.5 * (G_raw[lh] + G_raw[lh].t())) * sqrt_s for lh in heads}
    p_after, ph_after = eval_kfac_quad_general(probe_dq, A_sc, G_sc, heads)
    rel_err = abs(p_after - p_ref) / max(abs(p_ref), 1e-15)
    assert rel_err <= 1e-12, (p_ref, p_after, rel_err)
    meta = {
        "probe_seed": int(probe_seed),
        "n_heads": len(heads),
        "heads": [f"L{l}H{h}" for l, h in heads],
        "probe_total_l2": 1.0,
        "probe_per_head_l2": round(1.0 / math.sqrt(float(len(heads))), 8),
        "p_ref_93e324f1_probe_5head": float(f"{p_ref:.8e}"),
        "p_ref_93e324f1_probe_5head_unrounded": float(p_ref),
        "p_y2g_raw_probe": float(f"{p_raw:.8e}"),
        "p_y2g_matched_probe": float(f"{p_after:.8e}"),
        "s_y2g": s_match,
        "s_y2g_rounded": round(s_match, 8),
        "sqrt_s_y2g_applied_to_A_and_G": sqrt_s,
        "sqrt_s_y2g_rounded": round(sqrt_s, 8),
        "post_match_rel_err": float(f"{rel_err:.3e}"),
        "w3_reference_s_w3": EXPECTED_W3_SCALE_S,
        "w3_reference_sqrt_s_w3": EXPECTED_W3_SQRT_S,
        "per_head_ref_probe": {k: float(f"{v:.6e}") for k, v in ph_ref.items()},
        "per_head_raw_probe": {k: float(f"{v:.6e}") for k, v in ph_raw.items()},
        "per_head_matched_probe": {k: float(f"{v:.6e}") for k, v in ph_after.items()},
    }
    return A_sc, G_sc, meta


def verify_prescale_parity_vs_w3_ed05fb96(
    A_y2g_raw: dict[int, Any],
    G_y2g_raw: dict[tuple[int, int], Any],
    A_w3_scaled: dict[int, Any],
    G_w3_scaled: dict[tuple[int, int], Any],
    sqrt_s_w3: float,
    tol: float = 1e-5,
) -> dict[str, Any]:
    """Assert < 1e-5 parity on shared layers (24, 29) & heads (L24H7, L24H3, L29H5) BEFORE applying sqrt(s_y2g)."""
    assert sqrt_s_w3 > 0.0 and abs(sqrt_s_w3 - EXPECTED_W3_SQRT_S) <= 1e-12, sqrt_s_w3
    rel_a: dict[str, float] = {}
    rel_g: dict[str, float] = {}
    for li in SHARED_W3_LAYERS:
        a_ref_unscaled = A_w3_scaled[li].to(dtype=A_y2g_raw[li].dtype) / float(sqrt_s_w3)
        rel_a[f"L{li}"] = float((A_y2g_raw[li] - a_ref_unscaled).norm() / a_ref_unscaled.norm())
    for l, h in SHARED_W3_HEADS:
        g_ref_unscaled = G_w3_scaled[(l, h)].to(dtype=G_y2g_raw[(l, h)].dtype) / float(sqrt_s_w3)
        rel_g[f"L{l}H{h}"] = float((G_y2g_raw[(l, h)] - g_ref_unscaled).norm() / g_ref_unscaled.norm())
    max_rel = max(list(rel_a.values()) + list(rel_g.values()))
    assert max_rel <= tol, (max_rel, rel_a, rel_g)
    return {
        "w3_ed05fb96_sqrt_s_divided_out": float(sqrt_s_w3),
        "tol": float(tol),
        "rel_diff_A_shared_layers": {k: float(f"{v:.3e}") for k, v in rel_a.items()},
        "rel_diff_G_shared_heads": {k: float(f"{v:.3e}") for k, v in rel_g.items()},
        "max_rel_diff": float(f"{max_rel:.3e}"),
        "max_rel_diff_unrounded": max_rel,
        "pass": bool(max_rel <= tol),
    }


def accumulate_r0_kfac_by_part_general(
    lm: Any,
    W_lm: Any,
    softcap: float,
    start_layer: int,
    wt2_blks: list[dict[str, Any]],
    chat_blks: list[dict[str, Any]],
    chat_prompt_lens: list[int],
    guard_cache: dict[str, Any],
    heads: tuple[tuple[int, int], ...],
    layers: tuple[int, ...],
    head_dims: dict[int, int],
    mc_samples: int,
    seed: int,
    dev: Any,
) -> dict[str, Any]:
    """Exact tb_mod/kd_mod draw sequence over (wt2, chat, xstruct) parameterized for arbitrary Q-row head sets."""
    import torch
    import torch.nn.functional as F

    D = int(lm.config.hidden_size)
    A_part = {p: {li: torch.zeros((D, D), dtype=torch.float64) for li in layers} for p in R0_PARTS}
    G_part = {p: {(l, h): torch.zeros((head_dims[l], head_dims[l]), dtype=torch.float64) for l, h in heads} for p in R0_PARTS}
    pos_cnt = {p: 0 for p in R0_PARTS}
    draw_cnt = {p: 0 for p in R0_PARTS}
    gen = torch.Generator(device=dev).manual_seed(int(seed))

    def _run_sel(part: str, h_seq_fn: Any, sel_b: list[int], sel_p: list[int], is_single: bool) -> None:
        M = len(sel_b)
        if M == 0:
            return
        sb_t = torch.tensor(sel_b, dtype=torch.long, device=dev)
        sp_t = torch.tensor(sel_p, dtype=torch.long, device=dev)
        dq_leaves: dict[int, Any] = {}
        x_caps: dict[int, Any] = {}
        hooks = []
        for li in layers:
            def _mk(layer_i: int) -> Any:
                def _post(_mod: Any, args: Any, out: Any) -> Any:
                    if is_single:
                        x_caps[layer_i] = args[0][:, 0, :].detach().to(torch.float64)
                        dl = torch.zeros_like(out, dtype=torch.float32, requires_grad=True)
                        dq_leaves[layer_i] = dl
                        return out + dl.to(out.dtype)
                    x_caps[layer_i] = args[0][sb_t, sp_t, :].detach().to(torch.float64)
                    dl = torch.zeros((M, out.shape[2]), dtype=torch.float32, device=out.device, requires_grad=True)
                    dq_leaves[layer_i] = dl
                    o2 = out.clone()
                    o2[sb_t, sp_t, :] = o2[sb_t, sp_t, :] + dl.to(out.dtype)
                    return o2
                return _post
            hooks.append(lm.layers[li].self_attn.q_proj.register_forward_hook(_mk(li)))

        try:
            for mc in range(mc_samples):
                dq_leaves.clear()
                x_caps.clear()
                h_last = h_seq_fn()
                hr = h_last if is_single else h_last[sb_t, sp_t, :]
                lg = gp_mod.apply_softcap(F.linear(hr.to(W_lm.dtype), W_lm).float(), softcap)
                with torch.no_grad():
                    p0 = F.softmax(lg, dim=-1)
                    y_samp = torch.multinomial(p0, num_samples=1, generator=gen).squeeze(-1)
                loss = F.cross_entropy(lg, y_samp, reduction="sum")
                loss.backward()
                if mc == 0:
                    for li in layers:
                        xc = x_caps[li]
                        A_part[part][li] += (xc.t() @ xc).cpu()
                    pos_cnt[part] += M
                for li in layers:
                    hd = int(head_dims[li])
                    g = dq_leaves[li].grad.detach()
                    if is_single:
                        g = g[:, 0, :]
                    g = g.view(M, N_Q_HEADS, hd).to(torch.float64)
                    for l2, h2 in heads:
                        if l2 != li:
                            continue
                        gh = g[:, h2, :]
                        G_part[part][(li, h2)] += (gh.t() @ gh).cpu()
                draw_cnt[part] += M
                del h_last, hr, lg, p0, y_samp, loss
        finally:
            for hk in hooks:
                hk.remove()
            dq_leaves.clear()
            x_caps.clear()

    # Exact draw order identical to 93e324f1 / KD: 1. WT2, 2. chat, 3. X_struct
    for blk in wt2_blks:
        sb, sp = [], []
        for j, lj in enumerate(blk["lens"]):
            pts = sorted(set(np.linspace(4, lj - 2, tb_mod.WT2_FISHER_POS_PER, dtype=int).tolist()))
            for pt in pts:
                sb.append(j)
                sp.append(int(pt))
        _run_sel("wt2", lambda b=blk: tb_mod.replay_full_seq_batch(lm, b, start_layer, dev), sb, sp, False)

    c_off = 0
    for blk in chat_blks:
        sb, sp = [], []
        for j, lj in enumerate(blk["lens"]):
            pl = chat_prompt_lens[c_off + j]
            lo, hi_p = max(1, pl - 1), lj - 2
            if hi_p >= lo:
                k_take = min(tb_mod.CHAT_FISHER_POS_PER, hi_p - lo + 1)
                pts = sorted(set(np.linspace(lo, hi_p, k_take, dtype=int).tolist()))
                for pt in pts:
                    sb.append(j)
                    sp.append(int(pt))
        c_off += len(blk["lens"])
        _run_sel("chat", lambda b=blk: tb_mod.replay_full_seq_batch(lm, b, start_layer, dev), sb, sp, False)

    ng = int(guard_cache["n"])
    for st in range(0, ng, 32):
        idxs = list(range(st, min(ng, st + 32)))
        _run_sel(
            "xstruct",
            lambda ix=idxs: tb_mod.replay_single_token_batch(lm, guard_cache, ix, dev),
            list(range(len(idxs))),
            [0] * len(idxs),
            True,
        )

    assert pos_cnt == EXPECTED_R0_POS_COUNTS, (pos_cnt, EXPECTED_R0_POS_COUNTS)
    tot_pos = sum(pos_cnt.values())
    tot_draws = sum(draw_cnt.values())
    assert tot_pos == EXPECTED_R0_TOTAL_POS and tot_draws == tot_pos * mc_samples

    A_norm = {p: {li: 0.5 * (A_part[p][li] + A_part[p][li].t()) / float(pos_cnt[p]) for li in layers} for p in R0_PARTS}
    G_norm = {p: {lh: 0.5 * (G_part[p][lh] + G_part[p][lh].t()) / float(draw_cnt[p]) for lh in heads} for p in R0_PARTS}
    A_mix = {
        li: 0.5 * (sum(A_part[p][li] for p in R0_PARTS) + sum(A_part[p][li] for p in R0_PARTS).t()) / float(tot_pos)
        for li in layers
    }
    G_mix = {
        lh: 0.5 * (sum(G_part[p][lh] for p in R0_PARTS) + sum(G_part[p][lh] for p in R0_PARTS).t()) / float(tot_draws)
        for lh in heads
    }
    return {
        "pos_counts": pos_cnt,
        "draw_counts": draw_cnt,
        "weights": {p: pos_cnt[p] / float(tot_pos) for p in R0_PARTS},
        "A_part": A_norm,
        "G_part": G_norm,
        "A_mix": A_mix,
        "G_mix": G_mix,
    }


def accumulate_chat_kfac_streaming_general(
    lm: Any,
    W_lm: Any,
    softcap: float,
    start_layer: int,
    full_seqs: list[list[int]],
    prompt_lens: list[int],
    heads: tuple[tuple[int, int], ...],
    layers: tuple[int, ...],
    head_dims: dict[int, int],
    mc_samples: int,
    seed: int,
    dev: Any,
    chunk_size: int = w3_mod.CHAT_STREAM_CHUNK_N,
) -> dict[str, Any]:
    """Exact W3 streaming true-Fisher K-FAC accumulation over Dolly-1,024 parameterized for arbitrary heads."""
    import torch
    import torch.nn.functional as F

    assert len(full_seqs) == len(prompt_lens) and len(full_seqs) == 1024
    D = int(lm.config.hidden_size)
    A_acc = {li: torch.zeros((D, D), dtype=torch.float64) for li in layers}
    G_acc = {(l, h): torch.zeros((head_dims[l], head_dims[l]), dtype=torch.float64) for l, h in heads}
    pos_cnt = 0
    draw_cnt = 0
    gen = torch.Generator(device=dev).manual_seed(int(seed))

    def _run_block(blk: dict[str, Any], plens_blk: list[int]) -> None:
        nonlocal pos_cnt, draw_cnt
        sb, sp = [], []
        for j, lj in enumerate(blk["lens"]):
            pl = plens_blk[j]
            lo, hi_p = max(1, pl - 1), lj - 2
            if hi_p >= lo:
                k_take = min(w3_mod.CHAT_W3_POS_PER, hi_p - lo + 1)
                pts = sorted(set(np.linspace(lo, hi_p, k_take, dtype=int).tolist()))
                for pt in pts:
                    sb.append(j)
                    sp.append(int(pt))
        M = len(sb)
        if M == 0:
            return
        sb_t = torch.tensor(sb, dtype=torch.long, device=dev)
        sp_t = torch.tensor(sp, dtype=torch.long, device=dev)
        dq_leaves: dict[int, Any] = {}
        x_caps: dict[int, Any] = {}
        hooks = []
        for li in layers:
            def _mk(layer_i: int) -> Any:
                def _post(_mod: Any, args: Any, out: Any) -> Any:
                    x_caps[layer_i] = args[0][sb_t, sp_t, :].detach().to(torch.float64)
                    dl = torch.zeros((M, out.shape[2]), dtype=torch.float32, device=out.device, requires_grad=True)
                    dq_leaves[layer_i] = dl
                    o2 = out.clone()
                    o2[sb_t, sp_t, :] = o2[sb_t, sp_t, :] + dl.to(out.dtype)
                    return o2
                return _post
            hooks.append(lm.layers[li].self_attn.q_proj.register_forward_hook(_mk(li)))

        try:
            for mc in range(mc_samples):
                dq_leaves.clear()
                x_caps.clear()
                h_seq = tb_mod.replay_full_seq_batch(lm, blk, start_layer, dev)
                hr = h_seq[sb_t, sp_t, :]
                lg = gp_mod.apply_softcap(F.linear(hr.to(W_lm.dtype), W_lm).float(), softcap)
                with torch.no_grad():
                    p0 = F.softmax(lg, dim=-1)
                    y_samp = torch.multinomial(p0, num_samples=1, generator=gen).squeeze(-1)
                loss = F.cross_entropy(lg, y_samp, reduction="sum")
                loss.backward()
                if mc == 0:
                    for li in layers:
                        xc = x_caps[li]
                        A_acc[li] += (xc.t() @ xc).cpu()
                    pos_cnt += M
                for li in layers:
                    hd = int(head_dims[li])
                    g = dq_leaves[li].grad.detach().view(M, N_Q_HEADS, hd).to(torch.float64)
                    for l2, h2 in heads:
                        if l2 != li:
                            continue
                        gh = g[:, h2, :]
                        G_acc[(li, h2)] += (gh.t() @ gh).cpu()
                draw_cnt += M
                del h_seq, hr, lg, p0, y_samp, loss
        finally:
            for hk in hooks:
                hk.remove()
            dq_leaves.clear()
            x_caps.clear()

    for st in range(0, len(full_seqs), chunk_size):
        ed = min(len(full_seqs), st + chunk_size)
        blks = tb_mod.cache_full_seq_prefix(lm, full_seqs[st:ed], start_layer, dev, batch_size=8)
        off = 0
        for blk in blks:
            nb = len(blk["lens"])
            _run_block(blk, prompt_lens[st + off : st + off + nb])
            off += nb
        del blks
        gc.collect()
        torch.cuda.empty_cache()

    assert pos_cnt == w3s_mod.EXPECTED_W3_CHAT_POS_COUNT and draw_cnt == pos_cnt * mc_samples, (pos_cnt, draw_cnt)
    A_norm = {li: 0.5 * (A_acc[li] + A_acc[li].t()) / float(pos_cnt) for li in layers}
    G_norm = {lh: 0.5 * (G_acc[lh] + G_acc[lh].t()) / float(draw_cnt) for lh in heads}
    return {
        "n_prompts": len(full_seqs),
        "pos_count": pos_cnt,
        "draw_count": draw_cnt,
        "mc_samples": mc_samples,
        "seed": int(seed),
        "A_chat": A_norm,
        "G_chat": G_norm,
    }


def compute_cosines_on_heads(
    dq_a_by_seed: dict[int, dict[tuple[int, int], Any]],
    dq_b_by_seed: dict[int, dict[tuple[int, int], Any]],
    heads: tuple[tuple[int, int], ...],
) -> dict[str, Any]:
    """Per-head and joint fp64 cosine similarities across paired seeds."""
    import torch

    per_head: dict[str, list[float]] = {f"L{l}H{h}": [] for l, h in heads}
    joint: list[float] = []
    for s in SEEDS_3:
        va, vb = [], []
        for l, h in heads:
            a = dq_a_by_seed[s][(l, h)].to(torch.float64).reshape(-1)
            b = dq_b_by_seed[s][(l, h)].to(torch.float64).reshape(-1)
            na, nb = float(a.norm().item()), float(b.norm().item())
            c = float((a @ b).item() / (na * nb)) if (na > 0.0 and nb > 0.0) else float("nan")
            per_head[f"L{l}H{h}"].append(round(c, 6))
            va.append(a)
            vb.append(b)
        ja, jb = torch.cat(va), torch.cat(vb)
        jc = float((ja @ jb).item() / (float(ja.norm().item()) * float(jb.norm().item())))
        joint.append(round(jc, 6))
    return {
        "heads": [f"L{l}H{h}" for l, h in heads],
        "joint_mean": round(float(np.mean(joint)), 6),
        "joint_seeds": joint,
        "per_head_mean": {k: round(float(np.mean(v)), 6) for k, v in per_head.items()},
        "per_head_seeds": per_head,
    }


# ==============================================================================
# 3. Upstream Verification & CPU Input Builder
# ==============================================================================
def _load_and_verify_upstream(ans_arr: np.ndarray, slice_indices: dict[str, Any], v_items: list[dict[str, Any]]) -> dict[str, Any]:
    import torch

    up_iw = iw_mod.validate_upstream_schemas(ans_arr, slice_indices, check_ext_psd=True)
    up_w3 = w3_mod._load_and_verify_w2_kd_dolly(ans_arr)
    v4 = iw_mod.default_v4_dir()

    # Verify committed Item W3 report & saved K-FAC ed05fb96 & deltas/preds
    w3_rep_p = w3_mod.default_report_path()
    assert old_s2.sha256_file(w3_rep_p) == w3s_mod.EXPECTED_W3_REPORT_SHA
    w3_rep = json.loads(w3_rep_p.read_text(encoding="utf-8"))
    w3_dir = w3_mod.default_out_dir()
    w3_kfac_p = w3_dir / "kfac_w3_bigchat_1024_union6.pt"
    assert old_s2.sha256_file(w3_kfac_p) == EXPECTED_W3_KFAC_SHA
    kf_w3_raw = torch.load(w3_kfac_p, map_location="cpu", weights_only=True)
    kf_w3_meta = json.loads(kf_w3_raw["meta_json"])
    sqrt_s_w3 = float(kf_w3_meta["scale_match"]["sqrt_scale_factor_applied_to_A_and_G"])
    s_w3 = float(kf_w3_meta["scale_match"]["scale_factor"])
    assert abs(sqrt_s_w3 - EXPECTED_W3_SQRT_S) <= 1e-12, (sqrt_s_w3, EXPECTED_W3_SQRT_S)
    assert abs(sqrt_s_w3 * sqrt_s_w3 - s_w3) <= 1e-12 and abs(s_w3 - EXPECTED_W3_SCALE_S) <= 1e-12
    del kf_w3_raw

    w3_d500: dict[int, Path] = {}
    w3_d1000: dict[int, Path] = {}
    w3_p500: dict[int, np.ndarray] = {}
    w3_p1000: dict[int, np.ndarray] = {}
    for s in SEEDS_3:
        p5 = w3_dir / f"delta_UNION6_VARIED_W3_s{s}_step500.pt"
        p10 = w3_dir / f"delta_UNION6_VARIED_W3_s{s}.pt"
        assert old_s2.sha256_file(p5) == w3s_mod.EXPECTED_W3_DELTA_SHAS_500[s]
        assert old_s2.sha256_file(p10) == w3s_mod.EXPECTED_W3_DELTA_SHAS_1000[s]
        w3_d500[s] = p5
        w3_d1000[s] = p10
        n5 = w3_dir / f"preds_UNION6_VARIED_W3_s{s}_step500_pri.npy"
        n10 = w3_dir / f"preds_UNION6_VARIED_W3_s{s}_pri.npy"
        assert old_s2.sha256_file(n5) == w3s_mod.EXPECTED_W3_PREDS_SHAS_500[s]
        assert old_s2.sha256_file(n10) == w3s_mod.EXPECTED_W3_PREDS_SHAS_1000[s]
        w3_p500[s] = np.load(n5).astype(np.int64)
        w3_p1000[s] = np.load(n10).astype(np.int64)
        assert w3_p500[s].shape == ans_arr.shape and w3_p1000[s].shape == ans_arr.shape

    # Verify committed Item Y (SPEC4@500) report, chat50 KL seeds, & saved deltas/preds
    y_rep_p = v4 / "exploratory_gemma4_e2b_it_item_y_spec4_varied_w_report.json"
    assert old_s2.sha256_file(y_rep_p) == EXPECTED_Y_REPORT_SHA
    y_rep = json.loads(y_rep_p.read_text(encoding="utf-8"))
    y_rep_c50_seeds = [float(x) for x in y_rep["chat50_fp32_l15_tail_primary"]["step_500_kl_seeds"]]
    assert len(y_rep_c50_seeds) == 3 and max(abs(a - b) for a, b in zip(y_rep_c50_seeds, EXPECTED_Y_CHAT50_S500_SEEDS)) <= 1e-12, (
        y_rep_c50_seeds,
        EXPECTED_Y_CHAT50_S500_SEEDS,
    )
    y_dir = _item_y_dir()
    y_d500: dict[int, Path] = {}
    y_p500: dict[int, np.ndarray] = {}
    for s in SEEDS_3:
        dp = y_dir / f"delta_Y_SPEC4_VARIED_W_s{s}.pt"
        np_p = y_dir / f"preds_Y_SPEC4_VARIED_W_s{s}_pri.npy"
        assert old_s2.sha256_file(dp) == EXPECTED_Y_DELTA_SHAS_500[s]
        assert old_s2.sha256_file(np_p) == EXPECTED_Y_PREDS_SHAS_500[s]
        y_d500[s] = dp
        y_p500[s] = np.load(np_p).astype(np.int64)
        assert y_p500[s].shape == ans_arr.shape

    # Verify 93e324f1 covers all 4 Y2G layers and all 5 Y2G heads
    kf93_p = Path(str(up_iw["ext_kp"]))
    kf93 = torch.load(kf93_p, map_location="cpu", weights_only=True)
    for li in Y2G_LAYERS:
        assert str(li) in kf93["A_all"], f"93e324f1 missing A layer {li}"
    for l, h in Y2G_HEADS:
        assert f"{l}:{h}" in kf93["G_all"], f"93e324f1 missing G head {l}:{h}"
    del kf93

    return {
        "up_iw": up_iw,
        "up_w3": up_w3,
        "w3_rep": w3_rep,
        "w3_kfac_path": w3_kfac_p,
        "w3_sqrt_s": sqrt_s_w3,
        "w3_s": s_w3,
        "w3_d500": w3_d500,
        "w3_d1000": w3_d1000,
        "w3_p500": w3_p500,
        "w3_p1000": w3_p1000,
        "y_rep": y_rep,
        "y_d500": y_d500,
        "y_p500": y_p500,
    }


def _build_all_cpu_inputs(gtok: Any, qtok: Any) -> dict[str, Any]:
    iw_mod.verify_w_pool_disjointness()
    v_items = abv_mod.generate_item_v_dataset(abv_mod.SEED_V_GEN, abv_mod.N_PER_CELL)
    v_p_sha = hashlib.sha256("\x00".join(x["raw_prompt"] for x in v_items).encode("utf-8")).hexdigest()
    v_a_sha = hashlib.sha256("".join(x["ans_str"] for x in v_items).encode("utf-8")).hexdigest()
    assert v_p_sha == iw_mod.EXPECTED_V_PROMPTS_SHA and v_a_sha == iw_mod.EXPECTED_V_ANSWERS_SHA
    cix, v_ref_keys, skeys = iw_mod._build_v_slice_idxs(v_items)

    assert g1_mod.format_spec_hashes() == g2s1_mod.EXPECTED_SPEC_HASHES
    records, slice_indices, all_cls, _ = g2s1_mod.build_g1_eval_records(gtok)
    raw_prompts = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in records]
    ans_arr = np.asarray([int(r["ans_tid"]) for r in records], dtype=np.int64)
    cmp_arr = np.asarray([int(r["comp_tid"]) for r in records], dtype=np.int64)
    mid_arr = np.asarray([int(r["mid_tid"]) if r["mid_tid"] is not None else -1 for r in records], dtype=np.int64)

    up_all = _load_and_verify_upstream(ans_arr, slice_indices, v_items)
    up_w3 = up_all["up_w3"]

    mix = v0935.build_training_mixes(qtok, gtok, raw_prompts)
    assert v0935.sha256_id_lists(mix["broad_ids"]) == iw_mod.EXPECTED_BROAD_MIX_SHA
    d10_tids = [int(x) for x in mix["d10_tids"]]
    abv_mod._verify_d10_tids(gtok, d10_tids)
    broad_raw = [gtok.decode(x[1:], skip_special_tokens=False) for x in mix["broad_ids"]]

    xs_ids, xs_tags, _ = tb_mod.build_fresh_xstruct_nontest(gtok, set(raw_prompts))
    assert len(set(xs_tags)) == 14 and len(xs_ids) == 1120 and v0935.sha256_id_lists(xs_ids) == iw_mod.EXPECTED_XSTRUCT_FULL_SHA
    xs_raw = [gtok.decode(x[1:], skip_special_tokens=False) for x in xs_ids]

    # Step 1: Rebuild exact Item W mix (verify 3ce2ef4c) so non-scope 7,600 items are bit-for-bit identical
    w_ids, w_ans, w_repl, w_audit = iw_mod.build_item_w_training_mix(
        mix["broad_items"], mix["broad_ids"], [int(x) for x in mix["broad_ans"]],
        d10_tids, gtok, raw_prompts, xs_raw, v_items, w2_mod.SEED_W_GEN_REUSED,
    )
    assert w_audit["w_ids_sha256"] == w2_mod.EXPECTED_W_MIX_IDS_SHA
    assert w_audit["w_raw_prompts_sha256"] == w2_mod.EXPECTED_W_RAW_PROMPTS_SHA
    varied_w_raw = [gtok.decode(x[1:], skip_special_tokens=False) for x in w_ids]

    # Step 2: Build Mix A (bit-for-bit W non-scope 7,600 + 500 orig outer + 750 varied pairs)
    mix_ids, mix_ans, mix_raw, mix_a_audit = build_item_y2g_mix_a(
        mix["broad_items"], mix["broad_ids"], [int(x) for x in mix["broad_ans"]],
        d10_tids, gtok, raw_prompts, xs_raw, v_items,
        w_ids, w_ans, w_repl, w_audit, SEED_Y2G_MIX_A_SCOPE,
    )

    # Step 3: Build R0 pools, KD fresh pool, & W3's exact 1,024 curated Dolly pool
    chat50_ids, chat50_sha = c50_mod.build_chat50_prompt_ids(gtok)
    chat50_reqs = list(json.loads(v0935.default_chat50_path().read_text(encoding="utf-8"))["requests"])
    wt_fish, wt_hold, cf_prompts, ch_prompts, r0_pool_hashes = tb_mod.build_disjoint_wt2_and_chat_prompts(qtok, gtok, chat50_reqs)
    wt2_eval_raw, wt2_eval_bos = w2_mod._build_wt2_chunks(gtok)

    kd_prompt_ids, kd_fresh_audit = kd_mod.build_fresh_chat_prompts_and_audit(
        up_w3["kd_fresh_path"], gtok, chat50_reqs, cf_prompts + ch_prompts, wt_fish, xs_ids, raw_prompts, v_items, broad_raw, varied_w_raw,
    )
    assert kd_fresh_audit["prompt_ids_sha256"] == w3_mod.EXPECTED_KD_FRESH_PROMPT_IDS_SHA
    kd_raw_txt = [str(json.loads(l)["user"]).strip() for l in up_w3["kd_fresh_path"].read_text(encoding="utf-8").splitlines() if l.strip()]

    # Exact W3 forbid set so Dolly-1,024 prompt selection matches W3 bit-for-bit (54951f77 / c06bb696)
    forbid_for_dolly: dict[str, list[str]] = {
        "chat50": chat50_reqs,
        "kd_fresh_100": kd_raw_txt,
        "r0_chat_pool": [gtok.decode(x, skip_special_tokens=True) for x in (cf_prompts + ch_prompts)],
        "r0_wt2_pool": [gtok.decode(x, skip_special_tokens=True) for x in wt_fish],
        "wt2_holdback": [gtok.decode(x, skip_special_tokens=True) for x in wt_hold],
        "wt2_eval": [gtok.decode(x, skip_special_tokens=True) for x in wt2_eval_raw],
        "xstruct_14cell": xs_raw,
        "eval_synthetic": raw_prompts,
        "item_v": [str(it["raw_prompt"]) for it in v_items],
        "broad_9600": broad_raw,
        "varied_w_9600": varied_w_raw,
    }
    forbid_ids_for_dolly = {"chat50": chat50_ids, "r0_chat_96": cf_prompts + ch_prompts, "kd_fresh_100": kd_prompt_ids}
    dolly_prompt_ids, dolly_audit = w3_mod.build_dolly_w3_chat_pool_and_audit(
        gtok, up_w3["dolly_path"], forbid_for_dolly, forbid_ids_for_dolly,
        w3_mod.N_CHAT_PER_CAT, w3_mod.SEED_W3_DOLLY_PICK,
    )
    assert dolly_audit["prompt_ids_sha256"] == w3s_mod.EXPECTED_W3_DOLLY_PROMPT_IDS_SHA
    assert dolly_audit["selected_row_indices_sha256"] == w3s_mod.EXPECTED_W3_DOLLY_ROW_IDXS_SHA

    # Independently assert 0 exact-string, 0 token-ID, & 0 12-gram overlap between Mix A and Dolly-1,024 / KD fresh / chat50 / Item V
    mix_norm_set = {w3_mod._norm_ws(p) for p in mix_raw}
    mix_dec_norm_set = {w3_mod._norm_ws(gtok.decode(ids, skip_special_tokens=True)) for ids in mix_ids}
    mix_id_tuples = {tuple(int(t) for t in ids) for ids in mix_ids}
    mix_g12_set: set[tuple[str, ...]] = set()
    for p in mix_raw:
        mix_g12_set.update(w3_mod._grams12(p))

    dolly_decoded = [gtok.decode(ids, skip_special_tokens=True) for ids in dolly_prompt_ids]
    dolly_ex_raw = sum(1 for t in dolly_decoded if w3_mod._norm_ws(t) in mix_norm_set)
    dolly_ex_dec = sum(1 for t in dolly_decoded if w3_mod._norm_ws(t) in mix_dec_norm_set)
    dolly_tok_ov = sum(1 for ids in dolly_prompt_ids if tuple(int(t) for t in ids) in mix_id_tuples)
    dolly_g12_ov = sum(1 for t in dolly_decoded if len(w3_mod._grams12(t) & mix_g12_set) > 0)
    assert dolly_ex_raw == 0 and dolly_ex_dec == 0 and dolly_tok_ov == 0 and dolly_g12_ov == 0, (
        dolly_ex_raw, dolly_ex_dec, dolly_tok_ov, dolly_g12_ov,
    )
    dolly_audit["exact_overlap_vs_y2g_mix_a_9600"] = 0
    dolly_audit["decoded_exact_overlap_vs_y2g_mix_a_9600"] = 0
    dolly_audit["token_id_overlap_vs_y2g_mix_a_9600"] = 0
    dolly_audit["ngram12_overlap_vs_y2g_mix_a_9600"] = 0

    for pool_nm, pool_txts in (
        ("kd_fresh_100", kd_raw_txt),
        ("chat50", chat50_reqs),
        ("item_v_1120", [str(it["raw_prompt"]) for it in v_items]),
    ):
        p_ex = sum(1 for t in pool_txts if w3_mod._norm_ws(t) in mix_norm_set)
        p_g12 = sum(1 for t in pool_txts if len(w3_mod._grams12(t) & mix_g12_set) > 0)
        assert p_ex == 0 and p_g12 == 0, (pool_nm, p_ex, p_g12)
        mix_a_audit[f"overlap_exact_vs_{pool_nm}"] = 0
        mix_a_audit[f"overlap_ngram12_vs_{pool_nm}"] = 0

    del w_ids, w_ans, w_repl, varied_w_raw, mix, broad_raw, dolly_decoded, mix_norm_set, mix_dec_norm_set, mix_id_tuples, mix_g12_set
    return {
        "v_items": v_items, "cix": cix, "v_ref_keys": v_ref_keys, "skeys": skeys,
        "d10_tids": d10_tids,
        "records": records, "slice_indices": slice_indices, "raw_prompts": raw_prompts, "all_cls": all_cls,
        "ans_arr": ans_arr, "cmp_arr": cmp_arr, "mid_arr": mid_arr,
        "up_all": up_all, "xs_ids": xs_ids, "mix_ids": mix_ids, "mix_ans": mix_ans, "mix_a_audit": mix_a_audit,
        "chat50_reqs": chat50_reqs, "chat50_ids": chat50_ids, "chat50_sha": chat50_sha,
        "wt_fish": wt_fish, "cf_prompts": cf_prompts, "r0_pool_hashes": r0_pool_hashes,
        "wt2_raw": wt2_eval_raw, "wt2_bos": wt2_eval_bos,
        "kd_prompt_ids": kd_prompt_ids, "kd_fresh_audit": kd_fresh_audit,
        "dolly_prompt_ids": dolly_prompt_ids, "dolly_audit": dolly_audit,
    }


# ==============================================================================
# 4. Unit Tests & Self-Test (CPU-Only, Zero GPU, Zero Artifacts Written)
# ==============================================================================
def _unit_test_item_y2g() -> None:
    import torch

    # 1. Head set, parameter count, and disjoint seed registry
    assert len(Y2G_HEADS) == 5 and len(set(Y2G_HEADS)) == 5
    assert v0935.head_param_count_gemma(Y2G_HEADS) == EXPECTED_Y2G_PARAMS
    assert set(Y2G_LAYERS) == {l for l, _ in Y2G_HEADS}
    y2g_seeds = (
        SEED_Y2G_MIX_A_SCOPE, SEED_Y2G_PROBE, SEED_Y2G_BOOT_SYNTH,
        SEED_Y2G_BOOT_V_POOL, SEED_Y2G_BOOT_V_CLUST, SEED_Y2G_BOOT_KL, SEED_Y2G_UNIT,
    )
    assert len(set(y2g_seeds)) == len(y2g_seeds) and min(y2g_seeds) > 20262930

    # 2. 5-head probe delta determinism & exact unit norm
    p1 = build_fixed_step0_probe_delta_general(Y2G_HEADS, EXPECTED_HEAD_DIMS_Y2G, SEED_Y2G_PROBE)
    p2 = build_fixed_step0_probe_delta_general(Y2G_HEADS, EXPECTED_HEAD_DIMS_Y2G, SEED_Y2G_PROBE)
    for lh in Y2G_HEADS:
        assert torch.equal(p1[lh], p2[lh])
        assert abs(float(p1[lh].norm().item()) - 1.0 / math.sqrt(5.0)) <= 1e-12

    # 3. Pre-scale parity vs W3 (ed05fb96 / sqrt(s_w3)) & 5-head scale_match unit test
    gen = torch.Generator().manual_seed(SEED_Y2G_UNIT)
    A_ref, A_raw = {}, {}
    for li in Y2G_LAYERS:
        m0 = torch.randn((D_MODEL, 8), generator=gen, dtype=torch.float64)
        m1 = torch.randn((D_MODEL, 8), generator=gen, dtype=torch.float64)
        A_ref[li] = m0 @ m0.t() + 0.1 * torch.eye(D_MODEL, dtype=torch.float64)
        A_raw[li] = m1 @ m1.t() + 0.1 * torch.eye(D_MODEL, dtype=torch.float64)
    G_ref, G_raw = {}, {}
    for l, h in Y2G_HEADS:
        hd = EXPECTED_HEAD_DIMS_Y2G[l]
        g0 = torch.randn((hd, 8), generator=gen, dtype=torch.float64)
        g1 = torch.randn((hd, 8), generator=gen, dtype=torch.float64)
        G_ref[(l, h)] = g0 @ g0.t() + 0.1 * torch.eye(hd, dtype=torch.float64)
        G_raw[(l, h)] = g1 @ g1.t() + 0.1 * torch.eye(hd, dtype=torch.float64)

    A_w3_sim = {li: A_raw[li] * EXPECTED_W3_SQRT_S for li in SHARED_W3_LAYERS}
    G_w3_sim = {lh: G_raw[lh] * EXPECTED_W3_SQRT_S for lh in SHARED_W3_HEADS}
    par = verify_prescale_parity_vs_w3_ed05fb96(A_raw, G_raw, A_w3_sim, G_w3_sim, EXPECTED_W3_SQRT_S, tol=1e-5)
    assert par["pass"] and par["max_rel_diff_unrounded"] <= 1e-12

    # Confirm post-scale mismatch is caught loudly when sqrt(s_y2g) != 1
    A_sc, G_sc, sm = scale_match_kfac_general(A_raw, G_raw, A_ref, G_ref, p1, Y2G_HEADS, Y2G_LAYERS, SEED_Y2G_PROBE)
    assert sm["post_match_rel_err"] <= 1e-12
    assert abs(sm["sqrt_s_y2g_applied_to_A_and_G"] ** 2 - sm["s_y2g"]) <= 1e-12
    if abs(sm["sqrt_s_y2g_applied_to_A_and_G"] - 1.0) > 1e-4:
        tripped = False
        try:
            verify_prescale_parity_vs_w3_ed05fb96(A_sc, G_sc, A_w3_sim, G_w3_sim, EXPECTED_W3_SQRT_S, tol=1e-5)
        except AssertionError:
            tripped = True
        assert tripped, "Post-scale parity check should have failed loudly when sqrt(s_y2g) != 1!"

    # 4. Privacy & broken MODEL_ID check
    src_txt = Path(__file__).read_text(encoding="utf-8")
    assert ("MODEL_ID_" + "E2B_IT") not in src_txt, "Broken g1_mod attribute reference!"
    iw_mod._assert_no_privacy_leak(json.dumps({"scale_meta": sm, "prescale_par": par}), "unit_y2g")


def build_compact_step_verdict(
    st_n: int,
    recs: list[dict[str, Any]],
    cb: dict[str, Any],
    w8_u: float,
    st_key: str,
    bnm: str,
    item_v_paired: dict[str, Any],
    c50_full_res: dict[str, Any],
    monitor_curve: dict[str, Any],
) -> dict[str, Any]:
    """Assemble compact step-500 / step-1,000 verdict row (exercised in BOTH mode_self_test and mode_run)."""
    c50_m = float(np.mean([c50_full_res[bnm][f"s{s}"]["mean_kl_first32_full_vocab_unrounded"] for s in SEEDS_3]))
    id48_m = float(np.mean([c50_full_res[bnm][f"s{s}"]["frac_identical_tok_seq_48"] for s in SEEDS_3]))
    mon_m = float(monitor_curve[f"step_{st_n}"]["mean_kl_unrounded"])
    raw_w8 = float(np.mean([v0935.compute_aggregates(r["forms"]["raw"])["WEAK_8"] for r in recs]))
    tbl2_m = float(np.mean([0.5 * (r["forms"]["primary"][TABLE_2_CELLS[0]]["acc"] + r["forms"]["primary"][TABLE_2_CELLS[1]]["acc"]) for r in recs]))
    dwt2_bos_m = float(np.mean([float(r["d_wt2_bos_nll"]) for r in recs]))
    return {
        "step": st_n,
        "WEAK_8_primary": round(w8_u, 6),
        "WEAK_8_raw": round(raw_w8, 6),
        "table_rows_2_primary": round(tbl2_m, 6),
        "scope_V1_py_nocmt_primary": round(float(np.mean([r["forms"]["primary"]["scope_V1:py_nocmt"]["acc"] for r in recs])), 6),
        "alias_chain_A_primary": round(float(np.mean([r["forms"]["primary"]["c2:alias_chain:A"]["acc"] for r in recs])), 6),
        "alias_chain_B_primary": round(float(np.mean([r["forms"]["primary"]["c2:alias_chain:B"]["acc"] for r in recs])), 6),
        "compute_inc_cells_primary": {
            c: round(float(np.mean([r["forms"]["primary"][c]["acc"] for r in recs])), 6) for c in COMPUTE_INC_CELLS
        },
        "fab_B_primary": round(float(np.mean([r["forms"]["primary"]["c2:func_arg_binding:B"]["acc"] for r in recs])), 6),
        "n_missed_cost_bars": int(cb["n_missed_cost_bars"]),
        "missed_cost_bars": list(cb["distinct_missed_labels"]),
        "dWT2_bos_mean": round(dwt2_bos_m, 6),
        "V_T1_pri": item_v_paired[st_key]["primary"]["V:T1_table_near"]["y2g_top1_mean"],
        "V_T2_pri": item_v_paired[st_key]["primary"]["V:T2_table_markdown"]["y2g_top1_mean"],
        "V_T1_T2_pri": item_v_paired[st_key]["primary"]["V:T1_T2_pooled"]["y2g_top1_mean"],
        "V_T1_raw": item_v_paired[st_key]["raw"]["V:T1_table_near"]["y2g_top1_mean"],
        "V_T2_raw": item_v_paired[st_key]["raw"]["V:T2_table_markdown"]["y2g_top1_mean"],
        "V_T1_T2_raw": item_v_paired[st_key]["raw"]["V:T1_T2_pooled"]["y2g_top1_mean"],
        "V_S1_pri": item_v_paired[st_key]["primary"]["V:S1_scope_shapes"]["y2g_top1_mean"],
        "V_S2_global_pri": item_v_paired[st_key]["primary"]["V:S2_global"]["y2g_top1_mean"],
        "V_S2_noglobal_pri": item_v_paired[st_key]["primary"]["V:S2_no_global"]["y2g_top1_mean"],
        "V_S3_pri": item_v_paired[st_key]["primary"]["V:S3_scope_return"]["y2g_top1_mean"],
        "V_S3_raw": item_v_paired[st_key]["raw"]["V:S3_scope_return"]["y2g_top1_mean"],
        "V_ALL_7_pri": item_v_paired[st_key]["primary"]["V:ALL_7_pooled"]["y2g_top1_mean"],
        "V_ALL_7_raw": item_v_paired[st_key]["raw"]["V:ALL_7_pooled"]["y2g_top1_mean"],
        "chat50_fp32_kl": float(f"{c50_m:.8e}"),
        "chat50_ratio_vs_U6B": round(c50_m / EXPECTED_U6B_CHAT50_MEAN, 6),
        "chat50_id48_mean": round(id48_m, 6),
        "kd_fresh_fp32_kl": float(f"{mon_m:.8e}"),
    }


def mode_self_test() -> None:
    import torch
    from transformers import AutoTokenizer

    t0 = time.time()
    print("[ITEM Y2-G SELF-TEST] Running unit tests + real Mix A / Dolly-1,024 / upstream SHA / Phase-4 smoke audits (CPU-only)...", flush=True)
    _unit_test_item_y2g()
    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    assert int(gtok.bos_token_id) == BOS_ID and int(gtok.pad_token_id) == PAD_ID

    cpu = _build_all_cpu_inputs(gtok, qtok)
    si_keys = set(cpu["slice_indices"].keys())
    for req_k in (
        *v0935.WEAK_8_CELLS, *TABLE_2_CELLS, *COMPUTE_INC_CELLS,
        "scope_V1:py_nocmt", "c2:alias_chain:A", "c2:alias_chain:B", "c2:func_arg_binding:B",
    ):
        assert req_k in si_keys, f"Missing required slice_indices key: {req_k}"

    # Verify ALL referenced upstream report JSON schema paths in self_test (prevents post-training KeyErrors!)
    v_ref_iv = cpu["up_all"]["up_iw"]["v_rep"]["item_v_oot_weak8"]
    y_v_ref = cpu["up_all"]["y_rep"]["item_v_paired_results"]
    w3_v_500 = cpu["up_all"]["w3_rep"]["step_500_eval"]["item_v_paired"]
    w3_v_1000 = cpu["up_all"]["w3_rep"]["step_1000_eval"]["item_v_paired"]
    for fm in ("primary", "raw"):
        for sk in cpu["v_ref_keys"]:
            _ = float(v_ref_iv["untouched"][fm][sk]["acc_top1"])
        for sk in ("V:T1_table_near", "V:T2_table_markdown", "V:S3_scope_return", "V:T1_T2_pooled", "V:ALL_7_pooled"):
            _ = float(y_v_ref[fm][sk]["top1_vs_untouched"]["edit_mean_unrounded"])
            _ = float(w3_v_500[fm][sk]["top1_vs_untouched"]["edit_mean_unrounded"])
            _ = float(w3_v_1000[fm][sk]["top1_vs_untouched"]["edit_mean_unrounded"])

    # Phase 4 CPU smoke test: evaluate_cost_bars, summarize_group_any_n, bootstraps, cosines, & build_compact_step_verdict
    chat_rec = cpu["up_all"]["up_iw"]["chat_rec"]
    _ = chat_rec["chat_cost_50"]["replies_sha256"]
    unt_pri = chat_rec["forms"]["primary"]
    u_wt2_bos = float(chat_rec["wt2_bos_nll"])
    u_wt2_raw = float(chat_rec["wt2_raw_nll"])
    unt_aggs = {fm: v0935.compute_aggregates(chat_rec["forms"][fm]) for fm in ("primary", "q_near", "raw", "free")}
    mock_g1h = {
        sn: {
            "vs_chat_alone": {
                "kept_right": 100, "broken": 0, "fixed": 0, "still_wrong": 60,
                "broken_added_error_classes": {}, "fixed_removed_error_classes": {},
            }
        }
        for sn in v0935.G1H_AUDIT_CELLS
    }
    mock_recs = [
        {
            "arm": f"{GROUP_NAME}_s{s}_step500",
            "seed": s,
            "delta_l2": 3.5,
            "delta_sha256": "0" * 64,
            "train_meta": {"final_fisher_pen_all": 4.0e-5},
            "wt2_bos_nll": u_wt2_bos,
            "d_wt2_bos_nll": 0.0,
            "wt2_raw_nll": u_wt2_raw,
            "d_wt2_raw_nll": 0.0,
            "dev_kl_raw_bos": 0.0,
            "dev_kl_template": 0.0,
            "chat_cost_50": dict(chat_rec["chat_cost_50"]),
            "e2_tables": {},
            "g1h_primary": mock_g1h,
            "forms": chat_rec["forms"],
        }
        for s in SEEDS_3
    ]
    gs_mock = fu_mod.summarize_group_any_n(f"{GROUP_NAME}_smoke", Y2G_HEADS, mock_recs, unt_aggs, u_wt2_bos, u_wt2_raw)
    cb_mock = v0935.evaluate_cost_bars(unt_pri, [r["forms"]["primary"] for r in mock_recs], [0.0] * 3, u_wt2_bos)
    assert cb_mock["n_missed_cost_bars"] == 0 and isinstance(gs_mock, dict)
    rng_sm = np.random.default_rng(SEED_Y2G_UNIT)
    b_ok = {s: np.array([1, 0, 1, 0, 1, 0], dtype=np.int64) for s in SEEDS_3}
    e_ok = {s: np.array([1, 1, 1, 0, 1, 1], dtype=np.int64) for s in SEEDS_3}
    _ = iw_mod.paired_binary_boot_both(b_ok, e_ok, rng_sm, rng_sm, n_boot=64)
    p_tok = np.full(10, 16, dtype=np.int64)
    s_base = {s: np.full(10, 1e-4, dtype=np.float64) for s in SEEDS_3}
    s_edit = {s: np.full(10, 0.7e-4, dtype=np.float64) for s in SEEDS_3}
    _ = w3s_mod.single_arm_prompt_kl_ci(s_edit, p_tok, rng_sm, n_boot=64)
    _ = w3s_mod.paired_prompt_kl_bootstrap(s_base, s_edit, p_tok, rng_sm, n_boot=64)
    dq_mock = {s: build_fixed_step0_probe_delta_general(Y2G_HEADS, EXPECTED_HEAD_DIMS_Y2G, SEED_Y2G_PROBE + s) for s in SEEDS_3}
    cos_mock = compute_cosines_on_heads(dq_mock, dq_mock, Y2G_HEADS)
    assert abs(cos_mock["joint_mean"] - 1.0) <= 1e-6
    mock_v_cell = {"y2g_top1_mean": 0.5}
    mock_v_all = {"step_500": {fm: {sk: mock_v_cell for sk in cpu["skeys"]} for fm in ("primary", "raw")}}
    mock_c50 = {"Y2G@500": {f"s{s}": {"mean_kl_first32_full_vocab_unrounded": 2.5e-5, "frac_identical_tok_seq_48": 0.96} for s in SEEDS_3}}
    mock_mon = {"step_500": {"mean_kl_unrounded": 3.0e-5}}
    cv_mock = build_compact_step_verdict(500, mock_recs, cb_mock, 0.5, "step_500", "Y2G@500", mock_v_all, mock_c50, mock_mon)
    assert cv_mock["dWT2_bos_mean"] == 0.0 and cv_mock["n_missed_cost_bars"] == 0
    iw_mod._assert_no_privacy_leak(json.dumps(cv_mock, allow_nan=False), "smoke_compact_verdict")

    ma = cpu["mix_a_audit"]
    da = cpu["dolly_audit"]
    print(
        f"SELF_TEST_OK | Y2G_HEADS={len(Y2G_HEADS)} ({EXPECTED_Y2G_PARAMS:,} params) | "
        f"MixA sha={ma['mix_a_ids_sha256'][:12]} (nonscope_W_exact={ma['nonscope_exact_bit_match_vs_item_w']}/7600, "
        f"orig_outer={ma['scope_kept_original_outer_total']}, varied_pairs={ma['scope_varied_minimal_pairs_total']}, "
        f"inner={ma['scope_inner_total']}/outer={ma['scope_outer_total']}, V_ext_ov=0, scope_tok_combos={ma['scope_tokenization_boundary_combos_checked']}) | "
        f"Dolly1024 sha={da['prompt_ids_sha256'][:12]} (exact/dec/tok/12g_ov_mixA=0, kd/c50/V_12g=0) | "
        f"Phase-4 smoke + 93e324f1+ed05fb96+Y+W3 SHAs verified | elapsed={time.time() - t0:.1f}s",
        flush=True,
    )


# ==============================================================================
# 5. Full GPU Run (Phase 1 K-FAC -> Phase 2 Train + Synth/V Eval -> Phase 3a/3b fp32 KL & Monitor -> Phase 4 Bootstraps)
# ==============================================================================
def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    t0_all = time.time()
    assert platform.system() == "Linux" and torch.cuda.is_available() and REV_E2B_IT == EXPECTED_REV_E2B_IT
    pwr_lim = w3s_mod.assert_gpu_power_cap_le_300w(300.01)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    assert torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cudnn.allow_tf32 is False

    rep_path = Path(args.report_path).resolve()
    out_dir = Path(args.out_dir).resolve()
    assert "paper" not in rep_path.parts and "paper" not in out_dir.parts, "HARD_BLOCK: zero paper/ writes allowed!"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[ITEM Y2-G] GPU cap={pwr_lim:.2f}W | TF32=False | heads={[f'L{l}H{h}' for l, h in Y2G_HEADS]} ({EXPECTED_Y2G_PARAMS:,} params)", flush=True)

    # ==== PHASE 0: CPU inputs, Mix A, Dolly-1,024, & Upstream SHA verification ====
    print("[PHASE 0] Building Mix A, R0 pools, KD fresh (100), W3 Dolly-1,024, & eval sets...", flush=True)
    _unit_test_item_y2g()
    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    assert int(gtok.bos_token_id) == BOS_ID and int(gtok.pad_token_id) == PAD_ID
    cpu = _build_all_cpu_inputs(gtok, qtok)

    up_all = cpu["up_all"]
    up_iw = up_all["up_iw"]
    v_items = cpu["v_items"]
    cix, v_ref_keys, skeys = cpu["cix"], cpu["v_ref_keys"], cpu["skeys"]
    d10_tids = cpu["d10_tids"]
    d10_set = set(d10_tids)
    tid_to_digit = {tid: str(d) for d, tid in enumerate(d10_tids)}
    records, slice_indices = cpu["records"], cpu["slice_indices"]
    raw_prompts, all_cls = cpu["raw_prompts"], cpu["all_cls"]
    ans_arr, cmp_arr, mid_arr = cpu["ans_arr"], cpu["cmp_arr"], cpu["mid_arr"]
    mix_ids, mix_ans, mix_a_audit = cpu["mix_ids"], cpu["mix_ans"], cpu["mix_a_audit"]
    chat50_reqs, chat50_ids = cpu["chat50_reqs"], cpu["chat50_ids"]
    wt_fish, cf_prompts, r0_pool_hashes = cpu["wt_fish"], cpu["cf_prompts"], cpu["r0_pool_hashes"]
    wt2_raw, wt2_bos = cpu["wt2_raw"], cpu["wt2_bos"]
    kd_prompt_ids, kd_fresh_audit = cpu["kd_prompt_ids"], cpu["kd_fresh_audit"]
    dolly_prompt_ids, dolly_audit = cpu["dolly_prompt_ids"], cpu["dolly_audit"]
    xs_ids = cpu["xs_ids"]
    del cpu

    pri_ids = [r["ids_pri"] for r in records]
    raw_ids = [r["ids_raw"] for r in records]
    free_ids = [r["ids_fre"] for r in records]
    qn_ids = [s0b_mod.encode_q_near(gtok, rp) for rp in raw_prompts]

    chat_rec = up_iw["chat_rec"]
    v_rep = up_iw["v_rep"]
    unt_pri = chat_rec["forms"]["primary"]
    u_wt2_bos = float(chat_rec["wt2_bos_nll"])
    u_wt2_raw = float(chat_rec["wt2_raw_nll"])
    t1_p0 = up_iw["t1_p0"]
    u6b_delta_paths = up_iw["u6b_delta_paths"]
    ext_kp = Path(str(up_iw["ext_kp"]))

    aux = v0935.build_g1h_metas_and_e2_tables(gtok, records, slice_indices, raw_prompts)
    _, base_cls_map = v0935.summarize_g1h_for_preds(t1_p0, slice_indices, aux["g1h_metas"], gtok, None)

    v_pri = [g1_mod.encode_primary(gtok, it["raw_prompt"]) for it in v_items]
    v_raw = [g1_mod.encode_raw(gtok, it["raw_prompt"]) for it in v_items]
    v_ans = np.asarray([d10_tids[int(it["ans_str"])] for it in v_items], dtype=np.int64)

    dd = gp_mod.default_data_dir()
    _, kl_dv_raw, kl_dv_tpl, _ = old_s2.build_mixed_kl_pool(
        dd / "live_sync_frames_pack.npz", qtok, gtok,
        gp_mod.KL_POOL_TRAIN_N, gp_mod.KL_DEV_N, gp_mod.KL_MAX_LEN,
        gp_mod.SEED_KL_SAMPLE, v0935.SEED_KL_SPLIT, chat50_reqs,
    )
    del qtok

    # Load upstream delta tensors & pin upstream SHAs pre-run
    y_d500 = up_all["y_d500"]
    w3_d500 = up_all["w3_d500"]
    w3_d1000 = up_all["w3_d1000"]
    ref_deltas: dict[str, dict[int, dict[tuple[int, int], Any]]] = {}
    for bnm, dmap in (("U6B@500", u6b_delta_paths), ("Y@500", y_d500), ("W3@500", w3_d500), ("W3@1000", w3_d1000)):
        ref_deltas[bnm] = {}
        for s in SEEDS_3:
            dq_s, _, _ = d0_mod.load_delta_dq(dmap[s])
            ref_deltas[bnm][s] = dq_s

    upstream_pin_paths: dict[str, Path] = {
        "kfac_93e324f1": ext_kp,
        "kfac_w3_ed05fb96": up_all["w3_kfac_path"],
    }
    for s in SEEDS_3:
        upstream_pin_paths[f"U6B_s{s}"] = u6b_delta_paths[s]
        upstream_pin_paths[f"Y_s{s}"] = y_d500[s]
        upstream_pin_paths[f"W3_500_s{s}"] = w3_d500[s]
        upstream_pin_paths[f"W3_1000_s{s}"] = w3_d1000[s]
    upstream_shas_pre = {k: old_s2.sha256_file(p) for k, p in upstream_pin_paths.items()}

    # Load 93e324f1 (5-head R0 reference) & ed05fb96 (shared-head pre-scale parity reference)
    kf93_raw = torch.load(ext_kp, map_location="cpu", weights_only=True)
    A93_f64 = {li: kf93_raw["A_all"][str(li)].to(dtype=torch.float64).cpu() for li in Y2G_LAYERS}
    G93_f64 = {(l, h): kf93_raw["G_all"][f"{l}:{h}"].to(dtype=torch.float64).cpu() for l, h in Y2G_HEADS}
    del kf93_raw

    kf_w3_raw = torch.load(up_all["w3_kfac_path"], map_location="cpu", weights_only=True)
    A_w3_ed05 = {li: kf_w3_raw["A_all"][str(li)].to(dtype=torch.float64).cpu() for li in SHARED_W3_LAYERS}
    G_w3_ed05 = {(l, h): kf_w3_raw["G_all"][f"{l}:{h}"].to(dtype=torch.float64).cpu() for l, h in SHARED_W3_HEADS}
    del kf_w3_raw

    # ==== PHASE 1: Load Gemma-4-E2B-IT, build kfac_y2g_bigchat_1024 + Pre-Scale < 1e-5 Parity vs ed05fb96 ====
    print(f"\n[PHASE 1] Loading google/gemma-4-E2B-it@{REV_E2B_IT[:12]} (bf16, TF32=False) & building kfac_y2g_bigchat_1024...", flush=True)
    model, lm, _layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    del p
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    assert torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cudnn.allow_tf32 is False
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    W_f32_cpu_saved = W_lm.detach().cpu().to(torch.float32).clone()
    sc_val = float(softcap)
    assert abs(sc_val - 30.0) < 1e-6
    for li, hd in EXPECTED_HEAD_DIMS_Y2G.items():
        assert int(lm.layers[li].self_attn.head_dim) == hd
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, ALL_EVAL_LAYERS)

    # 1a. Greedy replies for R0 chat (64), KD fresh (100), and W3's exact 1,024 curated Dolly prompts
    cf_tks, _, _ = s0_mod.batch_greedy_with_cutoff(model, gtok, cf_prompts, int(tb_mod.CHAT_FISHER_MAX_NEW), 32, dev)
    cf_full = [p + r for p, r in zip(cf_prompts, cf_tks)]
    cf_plens = [len(p) for p in cf_prompts]
    del cf_tks

    fr_tks, _, fr_cuts = s0_mod.batch_greedy_with_cutoff(model, gtok, kd_prompt_ids, w3_mod.CHAT_W3_MAX_NEW, 32, dev)
    fr_full = [p + r for p, r in zip(kd_prompt_ids, fr_tks)]
    fr_plens = [len(p) for p in kd_prompt_ids]
    fr_full_sha = v0935.sha256_id_lists(fr_full)
    assert fr_full_sha == w3_mod.EXPECTED_KD_FRESH_FULL_SEQS_SHA, fr_full_sha
    kd_fresh_audit["full_seqs_sha256"] = fr_full_sha
    kd_fresh_audit["n_hit_max_new_48"] = int(sum(1 for x in fr_cuts if x))
    kd_fresh_audit["reply_len_mean"] = round(float(np.mean([len(r) for r in fr_tks])), 2)
    del fr_tks, fr_cuts

    t_gen_d = time.time()
    dolly_tks, _, dolly_cuts = s0_mod.batch_greedy_with_cutoff(model, gtok, dolly_prompt_ids, w3_mod.CHAT_W3_MAX_NEW, 32, dev)
    dolly_full = [p + r for p, r in zip(dolly_prompt_ids, dolly_tks)]
    dolly_plens = [len(p) for p in dolly_prompt_ids]
    dolly_full_sha = v0935.sha256_id_lists(dolly_full)
    assert dolly_full_sha == w3s_mod.EXPECTED_W3_DOLLY_FULL_SEQS_SHA, dolly_full_sha
    dolly_audit["full_seqs_sha256"] = dolly_full_sha
    dolly_audit["n_hit_max_new_48"] = int(sum(1 for x in dolly_cuts if x))
    dolly_audit["reply_len_mean"] = round(float(np.mean([len(r) for r in dolly_tks])), 2)
    dolly_audit["greedy_gen_sec"] = round(time.time() - t_gen_d, 2)
    del dolly_tks, dolly_cuts
    print(f"  [GEN OK] KD fresh={fr_full_sha[:12]} | Dolly-1,024={dolly_full_sha[:12]} (exact match to W3!)", flush=True)

    # 1b. Switch to eager attention, cache L0..14 prefixes, rebuild R0 parts + assert 93e324f1 5-head parity
    gp_mod.set_gemma_attn_impl(model, "eager")
    c15_x = tb_mod.cache_single_token_prefix(lm, xs_ids, START_LAYER, dev, batch_size=64)
    b15_w = tb_mod.cache_full_seq_prefix(lm, wt_fish, START_LAYER, dev, batch_size=8)
    b15_c = tb_mod.cache_full_seq_prefix(lm, cf_full, START_LAYER, dev, batch_size=8)
    b15_f = tb_mod.cache_full_seq_prefix(lm, fr_full, START_LAYER, dev, batch_size=10)
    pos_fresh, n_pos_f = kd_mod._select_pos_lists_for_blocks(b15_f, "fresh_chat", fr_plens)
    assert n_pos_f == w3_mod.EXPECTED_KD_FRESH_N_POS, n_pos_f
    fresh_prompt_n_pos = [len(p) for blk_ps in pos_fresh for p in blk_ps]
    assert len(fresh_prompt_n_pos) == 100 and sum(fresh_prompt_n_pos) == n_pos_f
    kd_fresh_audit["n_positions"] = int(n_pos_f)
    del xs_ids, wt_fish, cf_prompts, cf_full, kd_prompt_ids, fr_full, fr_plens

    r0_rebuilt = accumulate_r0_kfac_by_part_general(
        lm, W_lm, sc_val, START_LAYER, b15_w, b15_c, cf_plens, c15_x,
        Y2G_HEADS, Y2G_LAYERS, EXPECTED_HEAD_DIMS_Y2G,
        w3_mod.W3_MC_SAMPLES, int(kd_mod.SEED_R0_KFAC_MC), dev,
    )
    rel_a_93 = {f"L{li}": float((r0_rebuilt["A_mix"][li] - A93_f64[li]).norm() / A93_f64[li].norm()) for li in Y2G_LAYERS}
    rel_g_93 = {f"L{l}H{h}": float((r0_rebuilt["G_mix"][(l, h)] - G93_f64[(l, h)]).norm() / G93_f64[(l, h)].norm()) for l, h in Y2G_HEADS}
    max_rel_93 = max(list(rel_a_93.values()) + list(rel_g_93.values()))
    assert max_rel_93 <= 1e-5, (rel_a_93, rel_g_93)
    print(f"  [93e324f1 5-HEAD PARITY OK] max_rel_diff={max_rel_93:.3e} | weights={r0_rebuilt['weights']}", flush=True)
    del c15_x, b15_w, b15_c, cf_plens
    gc.collect()
    torch.cuda.empty_cache()

    # 1c. Stream Dolly-1,024 K-FAC over all 1,024 sequences
    t_kf_big = time.time()
    big_chat = accumulate_chat_kfac_streaming_general(
        lm, W_lm, sc_val, START_LAYER, dolly_full, dolly_plens,
        Y2G_HEADS, Y2G_LAYERS, EXPECTED_HEAD_DIMS_Y2G,
        w3_mod.W3_MC_SAMPLES, w3_mod.SEED_W3_KFAC_MC, dev, w3_mod.CHAT_STREAM_CHUNK_N,
    )
    dolly_audit["kfac_pos_count"] = int(big_chat["pos_count"])
    dolly_audit["kfac_draw_count"] = int(big_chat["draw_count"])
    dolly_audit["kfac_accum_sec"] = round(time.time() - t_kf_big, 2)
    del dolly_prompt_ids, dolly_full, dolly_plens
    gc.collect()
    torch.cuda.empty_cache()

    # Combine with 93e324f1's exact component weights
    A_y2g_raw: dict[int, Any] = {}
    for li in Y2G_LAYERS:
        m = (
            R0_WEIGHTS["wt2"] * r0_rebuilt["A_part"]["wt2"][li]
            + R0_WEIGHTS["chat"] * big_chat["A_chat"][li]
            + R0_WEIGHTS["xstruct"] * r0_rebuilt["A_part"]["xstruct"][li]
        )
        A_y2g_raw[li] = 0.5 * (m + m.t())
    G_y2g_raw: dict[tuple[int, int], Any] = {}
    for lh in Y2G_HEADS:
        m = (
            R0_WEIGHTS["wt2"] * r0_rebuilt["G_part"]["wt2"][lh]
            + R0_WEIGHTS["chat"] * big_chat["G_chat"][lh]
            + R0_WEIGHTS["xstruct"] * r0_rebuilt["G_part"]["xstruct"][lh]
        )
        G_y2g_raw[lh] = 0.5 * (m + m.t())

    # PRE-SCALE < 1e-5 PARITY ASSERTION vs W3 ed05fb96 / sqrt(s_w3) BEFORE applying 5-head sqrt(s_y2g)!
    prescale_parity = verify_prescale_parity_vs_w3_ed05fb96(
        A_y2g_raw, G_y2g_raw, A_w3_ed05, G_w3_ed05, up_all["w3_sqrt_s"], tol=1e-5
    )
    print(
        f"  [PRE-SCALE ed05fb96 PARITY OK] max_rel_diff={prescale_parity['max_rel_diff']:.3e} "
        f"| A={prescale_parity['rel_diff_A_shared_layers']} | G={prescale_parity['rel_diff_G_shared_heads']}",
        flush=True,
    )
    del A_w3_ed05, G_w3_ed05

    # 5-head global symmetric scale match to 93e324f1 on deterministic step-0 probe delta
    probe_dq = build_fixed_step0_probe_delta_general(Y2G_HEADS, EXPECTED_HEAD_DIMS_Y2G, SEED_Y2G_PROBE)
    A_y2g_f64, G_y2g_f64, scale_meta = scale_match_kfac_general(
        A_y2g_raw, G_y2g_raw, A93_f64, G93_f64, probe_dq, Y2G_HEADS, Y2G_LAYERS, SEED_Y2G_PROBE
    )
    kfac_psd: dict[str, Any] = {"A": {}, "G": {}}
    for li in Y2G_LAYERS:
        kfac_psd["A"][f"L{li}"] = iw_mod.psd_audit_matrix(A_y2g_f64[li])
    for l, h in Y2G_HEADS:
        kfac_psd["G"][f"L{l}H{h}"] = iw_mod.psd_audit_matrix(G_y2g_f64[(l, h)])

    y2g_kfac_p = out_dir / "kfac_y2g_bigchat_1024_spec4_l29h5.pt"
    A_y2g_f32 = {li: A_y2g_f64[li].to(torch.float32).cpu() for li in Y2G_LAYERS}
    G_y2g_f32 = {lh: G_y2g_f64[lh].to(torch.float32).cpu() for lh in Y2G_HEADS}
    kfac_meta_str = json.dumps(
        {
            "schema": EVAL_SCHEMA_VERSION,
            "heads": [f"L{l}H{h}" for l, h in Y2G_HEADS],
            "weights": R0_WEIGHTS,
            "r0_93e324f1_5head_rebuild_max_rel_diff": float(f"{max_rel_93:.3e}"),
            "prescale_parity_vs_w3_ed05fb96": prescale_parity,
            "scale_match": scale_meta,
            "dolly_audit": dolly_audit,
        },
        allow_nan=False,
    )
    iw_mod._assert_no_privacy_leak(kfac_meta_str, "kfac_y2g_meta")
    old_s2.atomic_torch_save(
        y2g_kfac_p,
        {
            "A_all": {str(li): A_y2g_f32[li] for li in Y2G_LAYERS},
            "G_all": {f"{l}:{h}": G_y2g_f32[(l, h)] for l, h in Y2G_HEADS},
            "meta_json": kfac_meta_str,
        },
    )
    y2g_kfac_sha = old_s2.sha256_file(y2g_kfac_p)
    print(
        f"  [Y2-G K-FAC READY] sha={y2g_kfac_sha[:12]} | s_y2g={scale_meta['s_y2g']:.8f} "
        f"(sqrt_s_y2g={scale_meta['sqrt_s_y2g_applied_to_A_and_G']:.8f}, W3 sqrt_s={EXPECTED_W3_SQRT_S:.8f}) "
        f"| p_ref_5h={scale_meta['p_ref_93e324f1_probe_5head']:.6e}",
        flush=True,
    )
    del r0_rebuilt, big_chat, A_y2g_raw, G_y2g_raw, A_y2g_f64, G_y2g_f64, A93_f64, G93_f64, probe_dq
    gc.collect()
    torch.cuda.empty_cache()

    # ==== PHASE 2: Train Y2-G (1,000 steps x 3 seeds) + Full Synthetic Eval @ 500 & 1,000 ====
    print("\n[PHASE 2] Training Y2-G (5 heads, 1,000 steps x 3 seeds, Mix A + Dolly-1,024 K-FAC) & full eval @ 500/1,000...", flush=True)
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    dev_ref_raw = old_s2.build_local_dev_ref_cache(lm, W_lm, softcap, kl_dv_raw, PAD_ID, dev, batch_size=4)
    dev_ref_tpl = old_s2.build_local_dev_ref_cache(lm, W_lm, softcap, kl_dv_tpl, PAD_ID, dev, batch_size=4)
    cc_0, ref_chat_cache = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, None)
    assert cc_0["replies_sha256"] == chat_rec["chat_cost_50"]["replies_sha256"]

    def _sum_st(t1: np.ndarray) -> dict[str, Any]:
        return w2_mod._summarize_synthetic_top1(t1, records, slice_indices, ans_arr, cmp_arr, mid_arr, d10_set)

    def _sum_free(replies: list[str]) -> tuple[dict[str, Any], str]:
        return w2_mod._summarize_synthetic_free(replies, records, slice_indices)

    def _full_synth_eval(arm_tag: str, seed: int, step_n: int, dp: Path, dsha: str, tm: dict[str, Any]) -> tuple[dict[str, Any], np.ndarray]:
        ai = old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dp)
        iv = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(Y2G_HEADS))
        assert iv["untargeted_q_o_and_donor_k_exact_match"] is True
        t1_p, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, pri_ids, PAD_ID, all_cls, batch_size=32)
        t1_r, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, raw_ids, PAD_ID, all_cls, batch_size=32)
        t1_q, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, qn_ids, PAD_ID, all_cls, batch_size=32)
        sc_p, sc_r, sc_q = _sum_st(t1_p), _sum_st(t1_r), _sum_st(t1_q)
        rep_f = g1_mod.batch_greedy_generate_gemma(model, gtok, free_ids, max_new_tokens=16, batch_size=64, device=dev)
        sc_f, fre_sha = _sum_free(rep_f)
        del rep_f
        e2_r: dict[str, Any] = {}
        for ek, ed in aux["e2_cells"].items():
            at = np.asarray(ed["ans_tids"], dtype=np.int64)
            ct = np.asarray(ed["comp_tids"], dtype=np.int64)
            e2_r[ek] = {}
            for fm, ik in (("primary", "ids_pri"), ("raw", "ids_raw"), ("q_near", "ids_q_near")):
                t1, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, ed[ik], PAD_ID, d10_tids, batch_size=32)
                e2_r[ek][fm] = {
                    "acc": round(float((t1 == at).mean()), 5),
                    "said_comp": round(float((t1 == ct).mean()), 5),
                    "non_digit": round(float(np.mean([int(x) not in d10_set for x in t1])), 5),
                }
        w_raw = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_raw, 64))
        w_bos = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_bos, 64))
        dk_r = old_s2.eval_dev_kl_gemma(lm, W_lm, softcap, dev_ref_raw, dev)
        dk_t = old_s2.eval_dev_kl_gemma(lm, W_lm, softcap, dev_ref_tpl, dev)
        cc_r_leg, _ = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, ref_chat_cache)
        g1h_r, _ = v0935.summarize_g1h_for_preds(t1_p, slice_indices, aux["g1h_metas"], gtok, base_cls_map)
        old_s2.restore_q_weights_any_hd(lm, orig_snap)

        np_p = out_dir / f"preds_{arm_tag}_pri.npy"
        np.save(out_dir / f"preds_{arm_tag}_pri.tmp.npy", t1_p.astype(np.uint32))
        os.replace(out_dir / f"preds_{arm_tag}_pri.tmp.npy", np_p)
        rec = {
            "schema_version": EVAL_SCHEMA_VERSION, "arm": arm_tag, "group": GROUP_NAME,
            "seed": seed, "step": step_n, "total_schedule_steps": Y2G_TOTAL_STEPS,
            "heads": [f"L{l}H{h}" for l, h in Y2G_HEADS], "delta_l2": tm["delta_l2"], "delta_sha256": dsha,
            "train_meta": tm, "apply_info": ai, "invariance": iv,
            "wt2_bos_nll": round(w_bos, 6), "d_wt2_bos_nll": round(w_bos - u_wt2_bos, 6),
            "wt2_raw_nll": round(w_raw, 6), "d_wt2_raw_nll": round(w_raw - u_wt2_raw, 6),
            "dev_kl_raw_bos": round(dk_r, 6), "dev_kl_template": round(dk_t, 6),
            "chat_cost_50": cc_r_leg, "free_replies_sha256": fre_sha,
            "e2_tables": e2_r, "g1h_primary": g1h_r,
            "forms": {"primary": sc_p, "raw": sc_r, "free": sc_f, "q_near": sc_q},
        }
        iw_mod._assert_no_privacy_leak(json.dumps(rec, allow_nan=False), f"eval_{arm_tag}")
        old_s2.atomic_write_json(out_dir / f"eval_{arm_tag}.json", rec)
        ag = v0935.compute_aggregates(sc_p)
        ci_min = min(sc_p[c]["acc"] for c in COMPUTE_INC_CELLS)
        print(
            f"  [EVAL{step_n:4d} {arm_tag}] W8={ag['WEAK_8']:.4f} rawW8={v0935.compute_aggregates(sc_r)['WEAK_8']:.4f} "
            f"tbl2={0.5*(sc_p[TABLE_2_CELLS[0]]['acc']+sc_p[TABLE_2_CELLS[1]]['acc']):.4f} "
            f"sV1={sc_p['scope_V1:py_nocmt']['acc']:.4f} acB={sc_p['c2:alias_chain:B']['acc']:.4f} "
            f"ciMin={ci_min:.4f} dWTb={w_bos - u_wt2_bos:+.6f}",
            flush=True,
        )
        return rec, t1_p.astype(np.int64)

    dp_500: dict[int, Path] = {}
    dp_1000: dict[int, Path] = {}
    sha_500: dict[str, str] = {}
    sha_1000: dict[str, str] = {}
    preds_500: dict[int, np.ndarray] = {}
    preds_1000: dict[int, np.ndarray] = {}
    recs_500: list[dict[str, Any]] = []
    recs_1000: list[dict[str, Any]] = []
    monitor_dqs: dict[int, dict[int, dict[tuple[int, int], Any]]] = {}
    monitor_train_stats: dict[int, dict[int, dict[str, float]]] = {}

    for s in SEEDS_3:
        an = f"{GROUP_NAME}_s{s}"
        p5 = out_dir / f"delta_{an}_step500.pt"
        p10 = out_dir / f"delta_{an}.pt"
        dp_500[s] = p5
        dp_1000[s] = p10
        rng_seed = int(v0935.SEED_TRAIN_BASE_BROAD + s)
        tm5, tm10, mdq_s, mstat_s = w3_mod.train_one_kfac_delta_w3_monitored(
            an, GROUP_NAME, s, Y2G_HEADS, EXPECTED_Y2G_PARAMS,
            mix_ids, mix_ans, A_y2g_f32, G_y2g_f32,
            FROZEN_MU, Y2G_TOTAL_STEPS, Y2G_EARLY_STEP, MONITOR_STEPS,
            lm, W_lm, sc_val, orig_snap, p5, p10, rng_seed, dev,
            "wt2_1024_dolly1024_xstruct1120_y2g_scalematched", w3_mod.SEED_W3_KFAC_MC,
        )
        assert int(tm5["checkpoint_step"]) == 500 and int(tm10["checkpoint_step"]) == 1000
        itm_mod.assert_q_row_only(p5, Y2G_HEADS, EXPECTED_Y2G_PARAMS)
        itm_mod.assert_q_row_only(p10, Y2G_HEADS, EXPECTED_Y2G_PARAMS)
        assert torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cudnn.allow_tf32 is False
        sha_500[f"s{s}"] = old_s2.sha256_file(p5)
        sha_1000[f"s{s}"] = old_s2.sha256_file(p10)
        assert sha_500[f"s{s}"] != sha_1000[f"s{s}"]
        monitor_dqs[s] = mdq_s
        monitor_train_stats[s] = mstat_s

        r5, pr5 = _full_synth_eval(f"{an}_step500", s, 500, p5, sha_500[f"s{s}"], tm5)
        r10, pr10 = _full_synth_eval(an, s, 1000, p10, sha_1000[f"s{s}"], tm10)
        recs_500.append(r5)
        preds_500[s] = pr5
        recs_1000.append(r10)
        preds_1000[s] = pr10

    ref_deltas["Y2G@500"] = {s: d0_mod.load_delta_dq(dp_500[s])[0] for s in SEEDS_3}
    ref_deltas["Y2G@1000"] = {s: d0_mod.load_delta_dq(dp_1000[s])[0] for s in SEEDS_3}
    del dev_ref_raw, dev_ref_tpl, A_y2g_f32, G_y2g_f32, mix_ids, mix_ans, wt2_bos, wt2_raw, pri_ids, raw_ids, free_ids, qn_ids

    # ==== PHASE 2b: Item V Eval (primary & raw) across UNTOUCHED, Y@500, W3@500/1000, Y2G@500/1000 ====
    print("\n[PHASE 2b] Evaluating all Item V cells (primary & raw) across UNTOUCHED, Y@500, W3@500/1000, Y2G@500/1000...", flush=True)
    def _eval_v(tag: str) -> dict[str, dict[str, np.ndarray]]:
        rp = abv_mod.eval_fp32_next_token_full(lm, W_lm, sc_val, v_pri, PAD_ID, d10_tids, batch_size=32)
        rr = abv_mod.eval_fp32_next_token_full(lm, W_lm, sc_val, v_raw, PAD_ID, d10_tids, batch_size=32)
        print(
            f"  [ITEM V {tag:22s}] pri_top1={(rp['top1']==v_ans).mean():.4f} | raw_top1={(rr['top1']==v_ans).mean():.4f}",
            flush=True,
        )
        return {"primary": rp, "raw": rr}

    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, [])["untargeted_q_o_and_donor_k_exact_match"] is True
    unt_v = _eval_v("UNTOUCHED")
    b0_idxs = sorted(range(len(v_pri)), key=lambda i: len(v_pri[i]))[:32]
    b0_ids = [v_pri[i] for i in b0_idxs]
    z_pre = abv_mod.eval_fp32_next_token_full(lm, W_lm, sc_val, b0_ids, PAD_ID, d10_tids, batch_size=32)
    assert np.array_equal(z_pre["top1"], unt_v["primary"]["top1"][b0_idxs])
    assert float(np.max(np.abs(z_pre["d10_probs"] - unt_v["primary"]["d10_probs"][b0_idxs]))) == 0.0

    arms_v: dict[str, dict[int, dict[str, dict[str, np.ndarray]]]] = {
        "Y@500": {}, "W3@500": {}, "W3@1000": {}, "Y2G@500": {}, "Y2G@1000": {},
    }
    for nm, pmap, hset in (
        ("Y@500", y_d500, SPEC4_HEADS),
        ("W3@500", w3_d500, UNION6_HEADS),
        ("W3@1000", w3_d1000, UNION6_HEADS),
        ("Y2G@500", dp_500, Y2G_HEADS),
        ("Y2G@1000", dp_1000, Y2G_HEADS),
    ):
        for s in SEEDS_3:
            old_s2.apply_gemma_delta_any_hd(lm, orig_snap, pmap[s])
            assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(hset))["untargeted_q_o_and_donor_k_exact_match"] is True
            arms_v[nm][s] = _eval_v(f"{nm}_s{s}")
            old_s2.restore_q_weights_any_hd(lm, orig_snap)

    assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, [])["untargeted_q_o_and_donor_k_exact_match"] is True
    z_post = abv_mod.eval_fp32_next_token_full(lm, W_lm, sc_val, b0_ids, PAD_ID, d10_tids, batch_size=32)
    assert np.array_equal(z_post["top1"], unt_v["primary"]["top1"][b0_idxs])
    assert float(np.max(np.abs(z_post["d10_probs"] - unt_v["primary"]["d10_probs"][b0_idxs]))) == 0.0

    # Live Item V parity vs committed Item V (UNTOUCHED), Item Y (Y@500), and Item W3 (W3@500 & W3@1000)
    v_ref_iv = v_rep["item_v_oot_weak8"]
    y_v_ref = up_all["y_rep"]["item_v_paired_results"]
    w3_v_ref_500 = up_all["w3_rep"]["step_500_eval"]["item_v_paired"]
    w3_v_ref_1000 = up_all["w3_rep"]["step_1000_eval"]["item_v_paired"]
    max_v_par_err = 0.0
    for fm in ("primary", "raw"):
        for sk in v_ref_keys:
            ix = cix[sk]
            e_u = abs(float((unt_v[fm]["top1"][ix] == v_ans[ix]).mean()) - float(v_ref_iv["untouched"][fm][sk]["acc_top1"]))
            assert e_u <= 1e-6, (fm, sk, e_u)
            max_v_par_err = max(max_v_par_err, e_u)
        for sk in ("V:T1_table_near", "V:T2_table_markdown", "V:S3_scope_return", "V:T1_T2_pooled", "V:ALL_7_pooled"):
            ix = cix[sk]
            obs_y = float(np.mean([float((arms_v["Y@500"][s][fm]["top1"][ix] == v_ans[ix]).mean()) for s in SEEDS_3]))
            ref_y = float(y_v_ref[fm][sk]["top1_vs_untouched"]["edit_mean_unrounded"])
            e_y = abs(obs_y - ref_y)
            assert e_y <= 1e-6, (fm, sk, obs_y, ref_y)
            obs_w3_5 = float(np.mean([float((arms_v["W3@500"][s][fm]["top1"][ix] == v_ans[ix]).mean()) for s in SEEDS_3]))
            ref_w3_5 = float(w3_v_ref_500[fm][sk]["top1_vs_untouched"]["edit_mean_unrounded"])
            e_w3_5 = abs(obs_w3_5 - ref_w3_5)
            assert e_w3_5 <= 1e-6, (fm, sk, obs_w3_5, ref_w3_5)
            obs_w3_10 = float(np.mean([float((arms_v["W3@1000"][s][fm]["top1"][ix] == v_ans[ix]).mean()) for s in SEEDS_3]))
            ref_w3_10 = float(w3_v_ref_1000[fm][sk]["top1_vs_untouched"]["edit_mean_unrounded"])
            e_w3_10 = abs(obs_w3_10 - ref_w3_10)
            assert e_w3_10 <= 1e-6, (fm, sk, obs_w3_10, ref_w3_10)
            max_v_par_err = max(max_v_par_err, e_y, e_w3_5, e_w3_10)
    print(f"  [ITEM V PARITY OK] UNTOUCHED + Y@500 + W3@500 + W3@1000 max_abs_diff={max_v_par_err:.2e}", flush=True)
    del v_pri, v_raw

    # ==== PHASE 3a: IEEE fp32 L15-tail chat50 KL + id48 + per-prompt KL arrays ====
    print("\n[PHASE 3a] Running IEEE fp32 L15-tail chat50 KL (ALL_EVAL_LAYERS: U6B, Y@500, W3@500/1000, Y2G@500/1000)...", flush=True)
    fp32_ctx = c50_mod.build_chat50_fp32_context(
        model, lm, W_lm, sc_val, gtok, chat50_ids, ref_chat_cache, ALL_EVAL_LAYERS, START_LAYER, dev, batch_size=10,
    )
    zc_pp, zc_sums, c50_n_tok = w3s_mod.eval_chat50_fp32_with_per_prompt(fp32_ctx, lm, {}, dev, scale=0.0)
    assert zc_pp["mean_kl_first32_full_vocab"] == 0.0 and zc_pp["frac_identical_tok_seq_48"] == 1.0 and float(zc_sums.sum()) == 0.0

    # Live parity vs U6B@500 s101
    u6_pp, _, _ = w3s_mod.eval_chat50_fp32_with_per_prompt(fp32_ctx, lm, ref_deltas["U6B@500"][101], dev, scale=1.0)
    u6_c50_diff = abs(float(u6_pp["mean_kl_first32_full_vocab"]) - w2_mod.EXPECTED_U6B_CHAT50_S101_KL)
    assert u6_c50_diff <= 1e-11, u6_c50_diff

    c50_full_res: dict[str, dict[str, Any]] = {}
    c50_prompt_sums: dict[str, dict[int, np.ndarray]] = {}
    for bnm in ("Y@500", "W3@500", "W3@1000", "Y2G@500", "Y2G@1000"):
        c50_full_res[bnm] = {}
        c50_prompt_sums[bnm] = {}
        for s in SEEDS_3:
            r_s, ps_s, pl_s = w3s_mod.eval_chat50_fp32_with_per_prompt(fp32_ctx, lm, ref_deltas[bnm][s], dev, scale=1.0)
            assert np.array_equal(pl_s, c50_n_tok)
            c50_full_res[bnm][f"s{s}"] = r_s
            c50_prompt_sums[bnm][s] = ps_s

    # Exact parity vs committed Item Y and Item W3 chat50 KL seeds
    y_c50_live = [float(c50_full_res["Y@500"][f"s{s}"]["mean_kl_first32_full_vocab"]) for s in SEEDS_3]
    w3_500_live = [float(c50_full_res["W3@500"][f"s{s}"]["mean_kl_first32_full_vocab"]) for s in SEEDS_3]
    w3_1000_live = [float(c50_full_res["W3@1000"][f"s{s}"]["mean_kl_first32_full_vocab"]) for s in SEEDS_3]
    y_c50_err = max(abs(a - b) for a, b in zip(y_c50_live, EXPECTED_Y_CHAT50_S500_SEEDS))
    w3_c50_err = max(
        *[abs(a - b) for a, b in zip(w3_500_live, w3s_mod.EXPECTED_W3_CHAT50_S500_SEEDS)],
        *[abs(a - b) for a, b in zip(w3_1000_live, w3s_mod.EXPECTED_W3_CHAT50_S1000_SEEDS)],
    )
    assert y_c50_err <= 1e-11 and w3_c50_err <= 1e-11, (y_c50_err, w3_c50_err)
    y2g_c50_500 = float(np.mean([c50_full_res["Y2G@500"][f"s{s}"]["mean_kl_first32_full_vocab_unrounded"] for s in SEEDS_3]))
    y2g_c50_1000 = float(np.mean([c50_full_res["Y2G@1000"][f"s{s}"]["mean_kl_first32_full_vocab_unrounded"] for s in SEEDS_3]))
    print(
        f"  [CHAT50 PARITY OK] U6B={u6_c50_diff:.2e}, Y={y_c50_err:.2e}, W3={w3_c50_err:.2e} | "
        f"Y2G@500={y2g_c50_500:.4e} ({y2g_c50_500/EXPECTED_U6B_CHAT50_MEAN:.3f}x U6B) | "
        f"Y2G@1000={y2g_c50_1000:.4e} ({y2g_c50_1000/EXPECTED_U6B_CHAT50_MEAN:.3f}x U6B)",
        flush=True,
    )
    c50_mod.release_chat50_fp32_context(fp32_ctx)
    del fp32_ctx, ref_chat_cache, chat50_ids, W_lm, orig_snap, lm_head, _norm, _layers
    gc.collect()
    torch.cuda.empty_cache()

    # ==== PHASE 3b: IEEE fp32 KD Fresh Monitor (steps 100..1,000 + paired Y@500 & W3@500/1000) ====
    print(f"\n[PHASE 3b] Running IEEE fp32 KD fresh monitor ({n_pos_f} pos, steps 100..1,000 x 3 seeds + Y & W3 refs)...", flush=True)
    gp_mod.set_gemma_attn_impl(model, "eager")
    n_layers = int(lm.config.num_hidden_layers)
    lm.rotary_emb.to(dev)
    layers_f32 = torch.nn.ModuleList([copy.deepcopy(lm.layers[li]).to(dtype=torch.float32, device=dev) for li in range(START_LAYER, n_layers)])
    norm_f32 = copy.deepcopy(lm.norm).to(dtype=torch.float32, device=dev)
    for p in layers_f32.parameters():
        p.requires_grad_(False)
    for p in norm_f32.parameters():
        p.requires_grad_(False)
    del p
    layers_f32.eval()
    norm_f32.eval()
    orig_q_f32 = {li: layers_f32[li - START_LAYER].self_attn.q_proj.weight.detach().cpu().clone() for li in ALL_EVAL_LAYERS}
    W_f32 = W_f32_cpu_saved.to(dev)
    del W_f32_cpu_saved, model
    gc.collect()
    torch.cuda.empty_cache()

    def _extract_h_for(blks: list[dict[str, Any]], pos_lists: list[list[list[int]]]) -> Any:
        ps = []
        for blk, pl in zip(blks, pos_lists):
            hp, _ = kd_mod.replay_selected_pos_fp32_tail(layers_f32, norm_f32, lm, blk, pl, START_LAYER, dev, None)
            ps.append(hp)
        return torch.cat(ps, dim=0)

    def _eval_kd_fresh(dq: dict[tuple[int, int], Any], active_hds: tuple[tuple[int, int], ...]) -> dict[str, Any]:
        sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, START_LAYER, dq, 1.0, dev)
        assert sd0_mod.verify_fp32_untargeted_exact(layers_f32, orig_q_f32, START_LAYER, active_hds) is True
        ht = _extract_h_for(b15_f, pos_fresh)
        sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, START_LAYER, {}, 0.0, dev)
        assert sd0_mod.verify_fp32_untargeted_exact(layers_f32, orig_q_f32, START_LAYER, ()) is True
        res = w3s_mod.fp32_per_token_kl_and_argmax(h0_fr, ht, W_f32, sc_val, chunk=64)
        del ht
        p_sums, p_lens = w3s_mod.aggregate_per_prompt_kl(res["kl_per_tok"], fresh_prompt_n_pos)
        arg_m = float(np.mean([a == b for a, b in zip(res["arg0"], res["argt"])]))
        return {"kl": float(res["mean_kl_full_vocab"]), "argmax_match": round(arg_m, 6), "p_sums": p_sums, "p_lens": p_lens}

    h0_fr = _extract_h_for(b15_f, pos_fresh)
    z_fr = w3s_mod.fp32_per_token_kl_and_argmax(h0_fr, h0_fr, W_f32, sc_val, chunk=64)
    assert z_fr["mean_kl_full_vocab"] == 0.0

    kd_prompt_sums: dict[str, dict[int, np.ndarray]] = {}
    kd_n_tok = np.asarray(fresh_prompt_n_pos, dtype=np.int64)
    for bnm, hset in (("Y@500", SPEC4_HEADS), ("W3@500", UNION6_HEADS), ("W3@1000", UNION6_HEADS)):
        kd_prompt_sums[bnm] = {}
        for s in SEEDS_3:
            kd_prompt_sums[bnm][s] = _eval_kd_fresh(ref_deltas[bnm][s], hset)["p_sums"]

    w3_mon_500 = [float(kd_prompt_sums["W3@500"][s].sum() / kd_n_tok.sum()) for s in SEEDS_3]
    w3_mon_1000 = [float(kd_prompt_sums["W3@1000"][s].sum() / kd_n_tok.sum()) for s in SEEDS_3]
    w3_mon_rel = max(
        max(abs(a - b) / b for a, b in zip(w3_mon_500, w3s_mod.EXPECTED_W3_MON_S500_SEEDS)),
        max(abs(a - b) / b for a, b in zip(w3_mon_1000, w3s_mod.EXPECTED_W3_MON_S1000_SEEDS)),
    )
    assert w3_mon_rel <= 1e-8, w3_mon_rel

    monitor_curve: dict[str, Any] = {}
    kd_prompt_sums["Y2G@500"] = {}
    kd_prompt_sums["Y2G@1000"] = {}
    for st in MONITOR_STEPS:
        st_kls, st_args, st_l2s, st_fpens = [], [], [], []
        for s in SEEDS_3:
            res_st = _eval_kd_fresh(monitor_dqs[s][st], Y2G_HEADS)
            st_kls.append(res_st["kl"])
            st_args.append(res_st["argmax_match"])
            st_l2s.append(float(monitor_train_stats[s][st]["delta_l2"]))
            st_fpens.append(float(monitor_train_stats[s][st]["w3_kfac_pen_post"]))
            if st == 500:
                kd_prompt_sums["Y2G@500"][s] = res_st["p_sums"]
            elif st == 1000:
                kd_prompt_sums["Y2G@1000"][s] = res_st["p_sums"]
        m_kl = float(np.mean(st_kls))
        monitor_curve[f"step_{st}"] = {
            "step": int(st),
            "mean_kl": float(f"{m_kl:.8e}"),
            "mean_kl_unrounded": m_kl,
            "kl_seeds": st_kls,
            "argmax_match_mean": round(float(np.mean(st_args)), 6),
            "delta_l2_mean": round(float(np.mean(st_l2s)), 6),
            "y2g_kfac_pen_mean": float(f"{float(np.mean(st_fpens)):.6e}"),
        }
        print(
            f"  [KD MONITOR step={st:4d}] Y2G_KL={m_kl:.4e} | argmax={np.mean(st_args):.4f} | "
            f"l2={np.mean(st_l2s):.3f} | pen={np.mean(st_fpens):.4e}",
            flush=True,
        )
    y2g_mon_ratio = monitor_curve["step_1000"]["mean_kl_unrounded"] / monitor_curve["step_500"]["mean_kl_unrounded"]
    w3_mon_ratio = float(np.mean(w3_mon_1000)) / float(np.mean(w3_mon_500))
    print(f"  [KD MONITOR SUMMARY] Y2G 1000/500={y2g_mon_ratio:.4f}x (W3={w3_mon_ratio:.4f}x, rel_par={w3_mon_rel:.2e})", flush=True)

    # Unload GPU cleanly before CPU bootstraps
    del layers_f32, norm_f32, W_f32, orig_q_f32, b15_f, h0_fr, lm, monitor_dqs
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    post_unload_vram_mb = round(torch.cuda.memory_allocated(dev) / (1024.0 ** 2), 3)
    assert post_unload_vram_mb < 128.0, f"Post-unload VRAM too high: {post_unload_vram_mb} MB"

    # ==== PHASE 4: Paired Bootstraps, Cost Bars, Spectral/Cosine Anatomy, & Report ====
    print("\n[PHASE 4] Computing cost bars, paired bootstraps (synth, V, chat50 KL, KD fresh KL), and cosines...", flush=True)
    unt_aggs = {fm: v0935.compute_aggregates(chat_rec["forms"][fm]) for fm in ("primary", "q_near", "raw", "free")}
    y_p500 = up_all["y_p500"]
    w3_p500 = up_all["w3_p500"]
    w3_p1000 = up_all["w3_p1000"]

    gs_500 = fu_mod.summarize_group_any_n(f"{GROUP_NAME}_step500", Y2G_HEADS, recs_500, unt_aggs, u_wt2_bos, u_wt2_raw)
    gs_1000 = fu_mod.summarize_group_any_n(f"{GROUP_NAME}_step1000", Y2G_HEADS, recs_1000, unt_aggs, u_wt2_bos, u_wt2_raw)
    for st_n, gs_obj in ((500, gs_500), (1000, gs_1000)):
        gs_obj["mix"] = "Y2G_MIX_A_SCOPE750_W_TABLES_EXACT"
        gs_obj["checkpoint_step"] = st_n
        gs_obj["total_schedule_steps"] = Y2G_TOTAL_STEPS
        gs_obj["lr_at_checkpoint"] = round(w2_mod.cosine_lr_at_step(st_n, Y2G_TOTAL_STEPS), 8)
        gs_obj["frozen_config"] = {
            "name": "kfac_y2g_mu2000_s1000_bigchat1024",
            "mu": FROZEN_MU,
            "steps": Y2G_TOTAL_STEPS,
            "lambda_kl": 0.0,
        }
        gs_obj["chat_cost_50_legacy_bf16_note"] = "Legacy bf16 chat_cost_50_mean is RETIRED below 1e-3 (89851fa); use chat50_fp32_l15_tail."
    cb_500 = v0935.evaluate_cost_bars(unt_pri, [r["forms"]["primary"] for r in recs_500], [float(r["d_wt2_bos_nll"]) for r in recs_500], u_wt2_bos)
    cb_1000 = v0935.evaluate_cost_bars(unt_pri, [r["forms"]["primary"] for r in recs_1000], [float(r["d_wt2_bos_nll"]) for r in recs_1000], u_wt2_bos)
    cb_500["entity_in_box_B_caveat_1624pt"] = "c2:entity_in_box:B (untouched 0.03125) cannot detect damage."
    cb_1000["entity_in_box_B_caveat_1624pt"] = "c2:entity_in_box:B (untouched 0.03125) cannot detect damage."

    w8_ix = np.concatenate([np.asarray(slice_indices[c], dtype=np.int64) for c in v0935.WEAK_8_CELLS])
    assert w8_ix.size == 1280
    w8_500_hits = sum(int((preds_500[s][w8_ix] == ans_arr[w8_ix]).sum()) for s in SEEDS_3)
    w8_500_unr = float(w8_500_hits / float(3 * w8_ix.size))
    w8_1000_hits = sum(int((preds_1000[s][w8_ix] == ans_arr[w8_ix]).sum()) for s in SEEDS_3)
    w8_1000_unr = float(w8_1000_hits / float(3 * w8_ix.size))

    # 7-class alias_chain breakdown for steps 500 & 1,000
    ac7_by_step: dict[str, Any] = {}
    for st_k, pr_map in (("step_500", preds_500), ("step_1000", preds_1000)):
        ac7_by_step[st_k] = {}
        for fm in ("A", "B"):
            cn = f"c2:alias_chain:{fm}"
            ix = np.asarray(slice_indices[cn], dtype=np.int64)
            pm = [s4_mod.parse_alias_chain(raw_prompts[i], fm, str(records[i]["ans_str"]), str(records[i]["comp_str"])) for i in ix]
            ac7_by_step[st_k][cn] = {
                "pooled": s4_mod.classify_alias_chain_7class(np.concatenate([pr_map[s][ix] for s in SEEDS_3]), pm * 3, tid_to_digit),
            }

    # Synthetic item-paired bootstraps (pooled + clustered) vs UNTOUCHED, Y@500, W3@500, W3@1000, and 1000 vs 500
    synth_slices: dict[str, np.ndarray] = {
        "WEAK_8": w8_ix,
        "table_rows_2": np.concatenate([np.asarray(slice_indices[c], dtype=np.int64) for c in TABLE_2_CELLS]),
        "scope_V1:py_nocmt": np.asarray(slice_indices["scope_V1:py_nocmt"], dtype=np.int64),
        "c2:alias_chain:A": np.asarray(slice_indices["c2:alias_chain:A"], dtype=np.int64),
        "c2:alias_chain:B": np.asarray(slice_indices["c2:alias_chain:B"], dtype=np.int64),
        "c2:func_arg_binding:B": np.asarray(slice_indices["c2:func_arg_binding:B"], dtype=np.int64),
    }
    for c in v0935.WEAK_8_CELLS:
        synth_slices[c] = np.asarray(slice_indices[c], dtype=np.int64)
    for c in COMPUTE_INC_CELLS:
        synth_slices[c] = np.asarray(slice_indices[c], dtype=np.int64)

    rsy_p, rsy_c = [np.random.default_rng(c) for c in np.random.SeedSequence(SEED_Y2G_BOOT_SYNTH).spawn(2)]

    def _run_synth_pair(base_preds: dict[int, np.ndarray] | np.ndarray, edit_preds: dict[int, np.ndarray]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for sk, ix in synth_slices.items():
            if isinstance(base_preds, dict):
                bm = {s: (base_preds[s][ix] == ans_arr[ix]).astype(np.int64) for s in SEEDS_3}
            else:
                b0 = (base_preds[ix] == ans_arr[ix]).astype(np.int64)
                bm = {s: b0 for s in SEEDS_3}
            em = {s: (edit_preds[s][ix] == ans_arr[ix]).astype(np.int64) for s in SEEDS_3}
            out[sk] = iw_mod.paired_binary_boot_both(bm, em, rsy_p, rsy_c, n_boot=N_BOOT)
        return out

    paired_synth: dict[str, Any] = {
        "Y2G_500_vs_untouched": _run_synth_pair(t1_p0, preds_500),
        "Y2G_500_vs_Y_500": _run_synth_pair(y_p500, preds_500),
        "Y2G_500_vs_W3_500": _run_synth_pair(w3_p500, preds_500),
        "Y2G_1000_vs_untouched": _run_synth_pair(t1_p0, preds_1000),
        "Y2G_1000_vs_Y_500": _run_synth_pair(y_p500, preds_1000),
        "Y2G_1000_vs_W3_1000": _run_synth_pair(w3_p1000, preds_1000),
        "Y2G_1000_vs_Y2G_500": _run_synth_pair(preds_500, preds_1000),
    }

    # Item V paired bootstraps (primary & raw) for Y2G@500 and Y2G@1000 vs UNTOUCHED, Y@500, W3@500/1000, and 1000 vs 500
    rv_p = np.random.default_rng(SEED_Y2G_BOOT_V_POOL)
    rv_c = np.random.default_rng(SEED_Y2G_BOOT_V_CLUST)
    item_v_paired: dict[str, Any] = {"step_500": {}, "step_1000": {}}
    for st_key, arm_k, w3_k in (("step_500", "Y2G@500", "W3@500"), ("step_1000", "Y2G@1000", "W3@1000")):
        for fm in ("primary", "raw"):
            item_v_paired[st_key][fm] = {}
            for sk in skeys:
                ix = cix[sk]
                a_s = v_ans[ix]
                u_ok = {s: (unt_v[fm]["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
                y_ok = {s: (arms_v["Y@500"][s][fm]["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
                w3_ok = {s: (arms_v[w3_k][s][fm]["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
                e_ok = {s: (arms_v[arm_k][s][fm]["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
                e_d10 = [float((arms_v[arm_k][s][fm]["d10_top1"][ix] == a_s).mean()) for s in SEEDS_3]
                e_nd = [float(np.mean([int(x) not in d10_set for x in arms_v[arm_k][s][fm]["top1"][ix]])) for s in SEEDS_3]
                e_mass = [float(arms_v[arm_k][s][fm]["d10_mass"][ix].mean()) for s in SEEDS_3]
                e_mean = float(np.mean([float(e_ok[s].mean()) for s in SEEDS_3]))
                cell_d: dict[str, Any] = {
                    "n": int(ix.size),
                    "hits_of_3n": sum(int(e_ok[s].sum()) for s in SEEDS_3),
                    "y2g_top1_mean": round(e_mean, 6),
                    "y2g_top1_mean_unrounded": e_mean,
                    "y2g_top1_seeds": [round(float(e_ok[s].mean()), 6) for s in SEEDS_3],
                    "y2g_d10_seeds": [round(v, 6) for v in e_d10],
                    "y2g_non_digit_rate_mean": round(float(np.mean(e_nd)), 6),
                    "y2g_d10_mass_mean": round(float(np.mean(e_mass)), 6),
                    "top1_vs_untouched": iw_mod.paired_binary_boot_both(u_ok, e_ok, rv_p, rv_c, n_boot=N_BOOT),
                    "top1_vs_Y_500": iw_mod.paired_binary_boot_both(y_ok, e_ok, rv_p, rv_c, n_boot=N_BOOT),
                    f"top1_vs_{w3_k}": iw_mod.paired_binary_boot_both(w3_ok, e_ok, rv_p, rv_c, n_boot=N_BOOT),
                }
                if st_key == "step_1000":
                    e5_ok = {s: (arms_v["Y2G@500"][s][fm]["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
                    cell_d["top1_vs_Y2G_500"] = iw_mod.paired_binary_boot_both(e5_ok, e_ok, rv_p, rv_c, n_boot=N_BOOT)
                item_v_paired[st_key][fm][sk] = cell_d

    # Paired prompt-resampled KL bootstraps on chat50 (50 prompts) and KD fresh (100 prompts)
    r_kl = np.random.default_rng(SEED_Y2G_BOOT_KL)
    chat50_paired_boot = {
        "Y2G_500_single_ci": w3s_mod.single_arm_prompt_kl_ci(c50_prompt_sums["Y2G@500"], c50_n_tok, r_kl, N_BOOT),
        "Y2G_1000_single_ci": w3s_mod.single_arm_prompt_kl_ci(c50_prompt_sums["Y2G@1000"], c50_n_tok, r_kl, N_BOOT),
        "Y2G_500_vs_Y_500": w3s_mod.paired_prompt_kl_bootstrap(c50_prompt_sums["Y@500"], c50_prompt_sums["Y2G@500"], c50_n_tok, r_kl, N_BOOT),
        "Y2G_500_vs_W3_500": w3s_mod.paired_prompt_kl_bootstrap(c50_prompt_sums["W3@500"], c50_prompt_sums["Y2G@500"], c50_n_tok, r_kl, N_BOOT),
        "Y2G_1000_vs_W3_1000": w3s_mod.paired_prompt_kl_bootstrap(c50_prompt_sums["W3@1000"], c50_prompt_sums["Y2G@1000"], c50_n_tok, r_kl, N_BOOT),
        "Y2G_1000_vs_Y_500": w3s_mod.paired_prompt_kl_bootstrap(c50_prompt_sums["Y@500"], c50_prompt_sums["Y2G@1000"], c50_n_tok, r_kl, N_BOOT),
        "Y2G_1000_vs_Y2G_500": w3s_mod.paired_prompt_kl_bootstrap(c50_prompt_sums["Y2G@500"], c50_prompt_sums["Y2G@1000"], c50_n_tok, r_kl, N_BOOT),
    }
    kd_fresh_paired_boot = {
        "Y2G_500_single_ci": w3s_mod.single_arm_prompt_kl_ci(kd_prompt_sums["Y2G@500"], kd_n_tok, r_kl, N_BOOT),
        "Y2G_1000_single_ci": w3s_mod.single_arm_prompt_kl_ci(kd_prompt_sums["Y2G@1000"], kd_n_tok, r_kl, N_BOOT),
        "Y2G_500_vs_Y_500": w3s_mod.paired_prompt_kl_bootstrap(kd_prompt_sums["Y@500"], kd_prompt_sums["Y2G@500"], kd_n_tok, r_kl, N_BOOT),
        "Y2G_500_vs_W3_500": w3s_mod.paired_prompt_kl_bootstrap(kd_prompt_sums["W3@500"], kd_prompt_sums["Y2G@500"], kd_n_tok, r_kl, N_BOOT),
        "Y2G_1000_vs_W3_1000": w3s_mod.paired_prompt_kl_bootstrap(kd_prompt_sums["W3@1000"], kd_prompt_sums["Y2G@1000"], kd_n_tok, r_kl, N_BOOT),
        "Y2G_1000_vs_Y_500": w3s_mod.paired_prompt_kl_bootstrap(kd_prompt_sums["Y@500"], kd_prompt_sums["Y2G@1000"], kd_n_tok, r_kl, N_BOOT),
        "Y2G_1000_vs_Y2G_500": w3s_mod.paired_prompt_kl_bootstrap(kd_prompt_sums["Y2G@500"], kd_prompt_sums["Y2G@1000"], kd_n_tok, r_kl, N_BOOT),
    }

    # Per-head delta norm growth (step 500 -> step 1,000) and cosines vs Y@500 and W3@1000
    per_head_norm_anatomy: dict[str, Any] = {}
    for l, h in Y2G_HEADS:
        hk = f"L{l}H{h}"
        n5 = [float(ref_deltas["Y2G@500"][s][(l, h)].to(torch.float64).norm().item()) for s in SEEDS_3]
        n10 = [float(ref_deltas["Y2G@1000"][s][(l, h)].to(torch.float64).norm().item()) for s in SEEDS_3]
        per_head_norm_anatomy[hk] = {
            "step_500_mean": round(float(np.mean(n5)), 6),
            "step_500_seeds": [round(x, 6) for x in n5],
            "step_1000_mean": round(float(np.mean(n10)), 6),
            "step_1000_seeds": [round(x, 6) for x in n10],
            "ratio_1000_over_500": round(float(np.mean(n10) / np.mean(n5)), 6),
        }
    cosines = {
        "Y2G_500_vs_Y2G_1000_all5": compute_cosines_on_heads(ref_deltas["Y2G@500"], ref_deltas["Y2G@1000"], Y2G_HEADS),
        "Y2G_500_vs_Y_500_spec4": compute_cosines_on_heads(ref_deltas["Y2G@500"], ref_deltas["Y@500"], SPEC4_HEADS),
        "Y2G_1000_vs_Y_500_spec4": compute_cosines_on_heads(ref_deltas["Y2G@1000"], ref_deltas["Y@500"], SPEC4_HEADS),
        "Y2G_1000_vs_W3_1000_shared3": compute_cosines_on_heads(ref_deltas["Y2G@1000"], ref_deltas["W3@1000"], SHARED_W3_HEADS),
    }

    # Verify zero mutation of all upstream pinned files post-run
    upstream_shas_post = {k: old_s2.sha256_file(p) for k, p in upstream_pin_paths.items()}
    assert upstream_shas_pre == upstream_shas_post, "Upstream file SHA mutated during run!"

    report: dict[str, Any] = {
        "status": "OK",
        "schema_version": EVAL_SCHEMA_VERSION,
        "experiment": "item_y2g_spec4_l29h5_mixa_bigchat1024",
        "group_name": GROUP_NAME,
        "model_chat": "google/gemma-4-E2B-it",
        "model_revision": EXPECTED_REV_E2B_IT,
        "zero_text_stored": True,
        "q_row_only_deltas_asserted": True,
        "l13_l14_frozen": True,
        "allow_tf32": False,
        "gpu_power_cap_watts_verified": round(pwr_lim, 2),
        "all_upstream_shas_verified_post_run": True,
        "ci_zero_eps_standing_rule": CI_ZERO_TOL,
        "heads": [f"L{l}H{h}" for l, h in Y2G_HEADS],
        "n_params": EXPECTED_Y2G_PARAMS,
        "training_recipe": {
            "mu": FROZEN_MU,
            "penalty_aggregation": "sum_over_5_heads",
            "steps": Y2G_TOTAL_STEPS,
            "early_eval_step": Y2G_EARLY_STEP,
            "lr": FROZEN_LR,
            "warmup_steps": FROZEN_WARMUP_STEPS,
            "cosine_min_mult": FROZEN_COSINE_MIN_MULT,
            "eff_bs": gp_mod.GRAD_ACCUM * gp_mod.LOOKUP_MB,
            "seeds": list(SEEDS_3),
            "rng_seeds": [int(v0935.SEED_TRAIN_BASE_BROAD + s) for s in SEEDS_3],
            "non_thinking_empty_think_block": True,
        },
        "seeds": {
            "y2g_mix_a_scope": SEED_Y2G_MIX_A_SCOPE,
            "y2g_probe": SEED_Y2G_PROBE,
            "y2g_boot_synth_seedseq_spawn2": SEED_Y2G_BOOT_SYNTH,
            "y2g_boot_v_pooled": SEED_Y2G_BOOT_V_POOL,
            "y2g_boot_v_clustered": SEED_Y2G_BOOT_V_CLUST,
            "y2g_boot_kl": SEED_Y2G_BOOT_KL,
            "y2g_unit": SEED_Y2G_UNIT,
            "w_mix_nonscope_reused": w2_mod.SEED_W_GEN_REUSED,
            "w3_dolly_pick_reused": w3_mod.SEED_W3_DOLLY_PICK,
            "w3_kfac_mc_reused": w3_mod.SEED_W3_KFAC_MC,
            "r0_kfac_mc_reused": int(kd_mod.SEED_R0_KFAC_MC),
            "n_boot": N_BOOT,
        },
        "compact_verdict": {
            "step_500": build_compact_step_verdict(500, recs_500, cb_500, w8_500_unr, "step_500", "Y2G@500", item_v_paired, c50_full_res, monitor_curve),
            "step_1000": build_compact_step_verdict(1000, recs_1000, cb_1000, w8_1000_unr, "step_1000", "Y2G@1000", item_v_paired, c50_full_res, monitor_curve),
            "kd_fresh_monitor_1000_over_500_ratio": round(y2g_mon_ratio, 6),
            "w3_kd_fresh_monitor_1000_over_500_ratio": round(w3_mon_ratio, 6),
        },
        "mix_a_audit": mix_a_audit,
        "kfac_y2g_bigchat_spec": {
            "saved_kfac_sha256": y2g_kfac_sha,
            "component_weights_preserved_from_93e324f1": R0_WEIGHTS,
            "r0_93e324f1_5head_rebuild_max_rel_diff": float(f"{max_rel_93:.3e}"),
            "r0_93e324f1_5head_rel_diff_A": {k: float(f"{v:.3e}") for k, v in rel_a_93.items()},
            "r0_93e324f1_5head_rel_diff_G": {k: float(f"{v:.3e}") for k, v in rel_g_93.items()},
            "prescale_parity_vs_w3_ed05fb96": prescale_parity,
            "scale_match_5head_to_93e324f1": scale_meta,
            "r0_pool_hashes": r0_pool_hashes,
            "dolly_chat_pool_audit": dolly_audit,
            "kfac_psd_audit": kfac_psd,
        },
        "saved_deltas_sha256": {"step_500": sha_500, "step_1000": sha_1000},
        "saved_preds_pri_sha256": {
            "step_500": {f"s{s}": old_s2.sha256_file(out_dir / f"preds_{GROUP_NAME}_s{s}_step500_pri.npy") for s in SEEDS_3},
            "step_1000": {f"s{s}": old_s2.sha256_file(out_dir / f"preds_{GROUP_NAME}_s{s}_pri.npy") for s in SEEDS_3},
        },
        "upstream_hashes_verified": upstream_shas_pre,
        "parity_checks": {
            "item_v_live_max_abs_diff_vs_committed": float(f"{max_v_par_err:.3e}"),
            "chat50_u6b_s101_abs_diff": float(f"{u6_c50_diff:.3e}"),
            "chat50_item_y_max_abs_diff": float(f"{y_c50_err:.3e}"),
            "chat50_item_w3_max_abs_diff": float(f"{w3_c50_err:.3e}"),
            "kd_fresh_item_w3_max_rel_diff": float(f"{w3_mon_rel:.3e}"),
        },
        "step_500_group_summary": gs_500,
        "step_1000_group_summary": gs_1000,
        "step_500_weak8_primary_hits_of_3840": w8_500_hits,
        "step_500_weak8_primary_unrounded": w8_500_unr,
        "step_1000_weak8_primary_hits_of_3840": w8_1000_hits,
        "step_1000_weak8_primary_unrounded": w8_1000_unr,
        "step_500_cost_bars": cb_500,
        "step_1000_cost_bars": cb_1000,
        "alias_chain_7class_primary": ac7_by_step,
        "paired_synth_bootstraps": paired_synth,
        "item_v_paired_results": item_v_paired,
        "chat50_fp32_l15_tail": {
            "protocol": "common L15 IEEE fp32-tail (allow_tf32=False, exact 89851fa protocol, ALL_EVAL_LAYERS)",
            "per_build_per_seed": c50_full_res,
            "paired_prompt_bootstraps": chat50_paired_boot,
            "y2g_500_ratio_vs_u6b": round(y2g_c50_500 / EXPECTED_U6B_CHAT50_MEAN, 6),
            "y2g_1000_ratio_vs_u6b": round(y2g_c50_1000 / EXPECTED_U6B_CHAT50_MEAN, 6),
        },
        "kd_fresh_monitor": {
            "pool_audit": kd_fresh_audit,
            "curve_steps_100_to_1000": monitor_curve,
            "ratio_1000_over_500": round(y2g_mon_ratio, 6),
            "w3_ratio_1000_over_500": round(w3_mon_ratio, 6),
            "paired_prompt_bootstraps": kd_fresh_paired_boot,
        },
        "per_head_norm_anatomy": per_head_norm_anatomy,
        "cosines_f64": cosines,
        "post_unload_vram_mb": post_unload_vram_mb,
        "elapsed_sec": round(time.time() - t0_all, 2),
        "script_sha256": old_s2.sha256_file(Path(__file__).resolve()),
    }

    ser = json.dumps(report, indent=2, allow_nan=False)
    iw_mod._assert_no_privacy_leak(ser, "item_y2g_report")
    old_s2.atomic_write_json(rep_path, report)
    rep_sha = old_s2.sha256_file(rep_path)
    print(f"\n[ITEM Y2-G COMPLETE] report={rep_path.name} ({len(ser):,} B, sha={rep_sha[:12]}) | elapsed={report['elapsed_sec']:.1f}s | post_vram={post_unload_vram_mb} MB", flush=True)
    print(json.dumps(report["compact_verdict"], indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Exploratory Gemma-4-E2B-IT Item Y2-G (SPEC4 + L29H5, Mix A, Dolly-1,024 K-FAC)")
    ap.add_argument("--mode", choices=["self_test", "run"], default="self_test")
    ap.add_argument("--out-dir", type=str, default=str(default_out_dir()))
    ap.add_argument("--report-path", type=str, default=str(default_report_path()))
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
