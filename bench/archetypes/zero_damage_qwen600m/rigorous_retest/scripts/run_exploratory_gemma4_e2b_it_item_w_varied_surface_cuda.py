#!/usr/bin/env python3
"""AUTHOR'S NOTE 2026-12-08 17:11 PT (controlling revision of 17:02 & 17:06 PT) — Item W:
Varied-Surface Retrain of UNION6_BROAD.

Exploratory open-book capability + out-of-template transfer ablation on
google/gemma-4-E2B-it@4adf15748de9e1a0097b6274cee9c15836c41c37 (TF32 disabled, fp32 readout,
zero paper/ diffs, zero raw prompt/reply/token text stored).

One-factor ablation against UNION6_BROAD (b458bca) on training data:
  - Same 6 Q-row heads (L24H7, L24H3, L15H1, L29H1, L27H7, L29H5; 3,932,160 params; Q-row-only assert).
  - Same frozen K-FAC curvature factors: exact reuse of shead_kfac_ext_L15_18_20_21_24_27_29.pt
    (SHA 93e324f1..., all 14 X_struct cells + fluency; NO thinking curvature pool).
  - Same training recipe: mu=2000 summed, 500 steps, early_step=100, LR=3e-4, warmup=30, cosine to 0.1x,
    non-thinking (empty think block), seeds s101..s103 (rng = SEED_TRAIN_BASE_BROAD + s).
  - Pre-check (logged): exact share of BROAD_9600 scope items whose function body ends in
    `return <inner var>` and share whose answer is the outer value (1,000 Python + 1,000 prose).
  - ONLY factor changed: BROAD_9600 (9,600 items) with 50% of lk2 (1,000/2,000), lk3 (1,000/2,000),
    and scope (1,000/2,000) replaced item-for-item, preserving total size 9,600, prompt form
    (primary vs raw: exact 4,800/4,800), recency balance (500 nr + 500 r per lk2/lk3), and leaving
    cinc (2,000), added_set (1,600), and the 3,000 kept original lk2/lk3/scope items UNCHANGED.
    alias_chain stays strictly held out (0 items in mix).

Replacement data design (100% fresh pools disjoint from 87 existing + 74 Item V tokens):
  - Tables / key-value (8 new formats >= 6 required; 125 items/format each in lk2 and lk3):
      W_tsv, W_jsonl, W_updated_log, W_html_rows, W_units_twocol, W_sentence_ledger,
      W_yaml_items, W_bracket_kv.
      lk2 keeps 2-assignment structure (5-6 rows, distinct digits 1..9);
      lk3 keeps 3-assignment structure (6-7 rows, distinct digits 1..9).
      EXPLICIT CUE (17:11 PT): EVERY new table/KV item ends with one of 4 distinct explicit question
      phrasings (>= 3 required, uniformly balanced across all 8 formats: 500 each across 2,000 items)
      stating both the queried <name> AND that the latest value is wanted. ZERO unlabelled blank rows.
      ZERO exact, case-insensitive, or canonical cue-line match to ANY Item V cue (T1-T3, K1).
  - Scope (4 new Python shapes >= 3 required; 125 minimal pairs = 250 items per shape = 1,000 total):
      if_else, sibling_fn, try_except, try_finally.
      Exact 50/50 inner vs outer within every shape; EVERY inner item has a character-exact outer twin
      in the SAME shape, subtag, and prompt form (primary vs raw), identical except the single mechanism:
        (i) `global <var>` inside def (250 pairs: 63/62/63/62 across shapes);
        (ii) in-place container mutation (250 pairs: 125 list `box[0] = d` vs `box = [d]` +
             125 dict `box["k"] = d` vs `box = {"k": d}`, 62/63/62/63 across shapes).
      RETURN-LINE BALANCE (17:11 PT): in 50% of twin pairs chosen per shape (63/62/63/62 = exact 250/500
      pairs = 250 inner + 250 outer items), the target function in BOTH twins ends with `return <var>`
      (bare identifier `vq` or `box`); the return value is NEVER queried (bare `fn()` call only).
      Answers are single-token digits in 0..9 (matching original BROAD_9600 scope range), inner != outer,
      all value/guard digits pairwise distinct per item (list_mut uses fixed index [0]), 100% exec()-verified.
      FORBIDDEN (AST-asserted = 0 across all 1,000 replacements AND kept original Python scope items):
        return-value answers (assigned calls `res = fn()`, assert calls `assert fn() ==`, non-bare calls),
        nonlocal, nested defs, loop-body shapes (for/while/comprehensions), lambda/yield/walrus calls.

Hold-out guard (asserted & logged BEFORE training):
  - Extended Item V template_and_prompt_disjointness_audit (with W's fresh pools canonicalized too)
    against W's full 9,600-item mix: 0 exact raw/primary prompt overlap, 0 flat canonical template
    overlap, AND 0 exact/canonical question-cue overlap on EVERY Item V cell (T1-T3, K1, S1-S3).
  - 0 overlap with all 10,880 synthetic eval prompts & all 1,120 X_struct items (all 14 cells intact).
  - Exact mechanism scan = 0 forbidden constructs; exact minimal-pair twin check; exact 0.50 inner
    balance per shape; exact return-line balance (inner == outer per shape, 250/250 pairs total);
    explicit cue count logged per phrasing and per (format, phrasing).

Evaluation (17:11 PT):
  - Full UNION6_BROAD synthetic eval (4 forms, WEAK-8 cells, table_rows_2, scope_V1, alias_chain A/B
    [A carries hint comment; B cleanest held-out], fab:B [trained in BROAD_9600], entity_in_box:B
    [untouched 0.03125 cannot detect damage], cost bars, E2, G1h, paired dWT2 w/ & w/o BOS,
    IEEE fp32 L15-tail chat50 KL + id48 [89851fa]).
  - Immutable audit record of untouched WEAK-8 table/kv absent-digit share (from frozen preds_chat_alone_pri.npy).
  - ALL Item V cells on the exact frozen 1,120 V items (SHA 284648cd...), BOTH primary AND raw forms
    (PRIMARY full-vocab fp32 top-1 + companion d10-restricted), paired vs UNION6_BROAD, vs M2_SPEC4
    (report only), and vs UNTOUCHED, incl. S2 net change alongside halves & S1_nested/S1_loop CIs.

Labels (17:11 PT, 3-seed means, PRIMARY full-vocab fp32 top-1, standing CI > 1e-12 rule):
  - W_TRANSFER_UP: T1 + T2 pooled (320) >= U6B + 0.10 (paired CI ex0, lo > 1e-12) AND T3 >= U6B - 0.03 AND K1 >= U6B - 0.03.
  - W_SHORTCUT_GONE: S3 function-return >= 0.95 (primary) AND >= 0.875 (raw).
  - W_CONTRAST_LEARNED: S2_global >= 0.95 AND S2_no_global >= 0.70 (primary; report raw).
  - W_IN_TEMPLATE_KEPT: primary WEAK-8 >= 0.94 AND 0 missed cost bars.
  - W_CHAT_OK: fp32 chat50 KL (first-32 full vocab) <= 1.25x UNION6_BROAD unrounded (4.39320212e-5); report id48.

Blind referee predictions (verbatim from AUTHOR'S NOTE 2026-12-08 17:11 PT):
  - W-P1 (low confidence): W_TRANSFER_UP.
  - W-P2: W_SHORTCUT_GONE.
  - W-P3 (low confidence): W_IN_TEMPLATE_KEPT.
  - W-P4 (low confidence): W_CONTRAST_LEARNED.
  - W-P5: W_CHAT_OK.
"""
from __future__ import annotations

import argparse
import ast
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
import run_exploratory_gemma4_e2b_it_audit_b_and_item_v_cuda as abv_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_chat50_fp32_cuda as c50_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_m_swap3_spec4_cuda as itm_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_shead_followups_cuda as fu_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_step0b_and_m2b_qnear_cuda as s0b_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_step4_m4_testa_cuda as s4_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testb_replay_fisher_cuda as tb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testd_d0_curvature_cuda as d0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
EXPECTED_REV_E2B_IT = "4adf15748de9e1a0097b6274cee9c15836c41c37"
PAD_ID = int(g1_mod.PAD_ID)
BOS_ID = int(g1_mod.BOS_ID)
START_LAYER = 15
HIDDEN_SIZE = 1536
EXPECTED_HEAD_DIMS: dict[int, int] = {15: 256, 24: 512, 27: 256, 29: 512}
EVAL_SCHEMA_VERSION = "gemma4_e2b_it_item_w_varied_surface_v2_1711pt"

GROUP_NAME = "UNION6_VARIED_W"
SEEDS_3: tuple[int, int, int] = (101, 102, 103)
UNION6: tuple[tuple[int, int], ...] = ((24, 7), (24, 3), (15, 1), (29, 1), (27, 7), (29, 5))
SPEC4: tuple[tuple[int, int], ...] = ((24, 7), (24, 3), (20, 3), (18, 7))
TOUCHED_LAYERS_TRAIN: tuple[int, ...] = (15, 24, 27, 29)
ALL_EVAL_LAYERS: tuple[int, ...] = (15, 18, 20, 24, 27, 29)
EXPECTED_U6B_PARAMS = 3_932_160
EXPECTED_M2_PARAMS = 2_359_296
FROZEN_MU = 2000.0
FROZEN_STEPS = 500
EARLY_STEP = 100
FROZEN_LR = 3e-4
FROZEN_WARMUP_STEPS = 30
FROZEN_COSINE_MIN_MULT = 0.1
N_BOOT = 10_000
CI_ZERO_EPS = 1e-12  # Standing rule (AUTHOR'S NOTE 2026-12-08 15:42 PT)

# Unused disjoint seeds (Item U = 20262870..74; Part A = 20262875; Item V = 20262876..79)
SEED_W_GEN = 20262880
SEED_W_BOOT_SYNTH = 20262881
SEED_W_BOOT_V_POOL = 20262882
SEED_W_BOOT_V_CLUST = 20262883
SEED_W_GOLD_SAMPLE = 20262884

TABLE_2_CELLS: tuple[str, str] = ("s3a:table_rows_not_recent", "s3a:table_rows_recent")
KV_2_CELLS: tuple[str, str] = ("s3a:kv_log_not_recent", "s3a:kv_log_recent")

# Frozen upstream SHAs & Item V anchors
EXPECTED_EXT_KFAC_SHA = "93e324f126fcb9cb4b2b5a56b63c81f55176dd09aca75e54422af774d3910fab"
EXPECTED_BROAD_MIX_SHA = "db2b515d6bba012c9dda29051da7ad60f90f9aa864d5d1290b6dfa612296cb2b"
EXPECTED_XSTRUCT_FULL_SHA = str(fu_mod.EXPECTED_XSTRUCT_FULL_SHA)
EXPECTED_EVAL_CHAT_ALONE_SHA = "59d0d7d551e84513095e72e15095a8dc7fa080d956aaa29b5eebb627dfabac24"
EXPECTED_PREDS_CHAT_ALONE_PRI_SHA = "ff3518c446e114408a235996432d4c5e7144693976dd63a81db72824b3d0d475"
EXPECTED_U6B_REP_SHA = "0ad7ba2824814cd2f7ead46f66c2fa03ebb67687527959117f06d00b95527fba"
EXPECTED_M2_REP_SHA = "98b83dab5eb424dea8ca255385386278fa9159dc28b79e22b2cd6dd8c09901f0"
EXPECTED_ITEM_V_REP_SHA = "d38dfb45f3f38be7e2996d745f972a6ff9bfaf6d073c67de53bc83ab12f186de"
EXPECTED_V_PROMPTS_SHA = "284648cd0cf00e9d887dcf075795ae327cd7814565fcfe35e3441baf9ae50cd4"
EXPECTED_V_ANSWERS_SHA = "dafd021e30f81ffa0c92776f35538a7bb99b787e6cb6a6ee7cca16b81a9f8600"
EXPECTED_U6B_DELTA_SHAS: dict[int, str] = {
    101: "ed64a240656e27cbe6263c73d8105cad037a202b476a9323f29c586f461084dd",
    102: "5f18ca2da55b63255b03e5d78ebb117b21e2cfbe0be290ac887bc48fa63d3d3a",
    103: "9ff79b161f6ac43277146bdc9bb41447ce85193cc30678c164496cd4a1776edc",
}
EXPECTED_U6B_PREDS_PRI_SHAS: dict[int, str] = {
    101: "d8e51ece956d2f0bb9751a7a11eddb4918ef616b50ef81abdcad9b65e18f0e0e",
    102: "0767962c11141d7e37225348ad408c8cc42490f58e7d595fb3dff5e19a33183d",
    103: "d239ffc4a1a8399211d5f860fb98b4f32e26fe471abb9377aa611b2ff4c9be3a",
}
EXPECTED_M2_DELTA_SHAS: dict[int, str] = {
    101: "1555dab68115fc97c6dc87f378274e237e47f6fc57b1157777757135f274161e",
    102: "939a70b0dd5e629634b47b291db538d11a694c6f886215148d55248fd76e0dd5",
    103: "1dbaa94f69ff2f78d05bb5e65d5ace7e37291ec85de00d9e31b96d302bf93200",
}
EXPECTED_U6B_CHAT50_S101_KL = 4.77864382e-05
EXPECTED_U6B_CHAT50_KL_SEEDS: tuple[float, float, float] = (4.77864382e-05, 4.24705746e-05, 4.15390507e-05)
EXPECTED_U6B_CHAT50_KL_UNROUNDED = sum(EXPECTED_U6B_CHAT50_KL_SEEDS) / 3.0
EXPECTED_U6B_CHAT50_KL_NOTE = 4.39e-05

# Fresh Item W pools — 100% case-insensitive disjoint from ALL 87 existing + ALL 74 Item V tokens!
W_ENTITIES: tuple[str, ...] = (
    "Acorn", "Agate", "Anvil", "Aspen", "Basalt", "Beacon", "Beryl", "Brook",
    "Cairn", "Canopy", "Chalk", "Cinder", "Cobalt", "Coral", "Crag", "Creek",
    "Garnet", "Glade", "Granite", "Harbor", "Heron", "Hollow", "Indigo", "Kestrel",
    "Lichen", "Meadow", "Mica", "Ochre", "Orchard", "Osprey", "Pebble", "Pumice",
)
W_VARS: tuple[str, ...] = (
    "bale", "beam", "bolt", "cove", "dial", "dock", "fawn", "ford",
    "gear", "helm", "keel", "kiln", "loom", "mast", "mill", "nave",
)
W_BOX_VARS: tuple[str, ...] = (
    "bin_a", "bin_b", "cart", "crate", "flask", "pouch", "rack", "tray",
)
W_DICT_KEYS: tuple[str, ...] = (
    "amt", "cnt", "lvl", "num", "qty", "tag",
)
W_FUNCS: tuple[str, ...] = (
    "adjust_reg", "bump_cell", "edit_node", "flip_mark",
    "log_entry", "mend_row", "mut_state", "nudge_pin",
    "patch_var", "poke_unit", "revise_it", "tweak_box",
)
W_SIB_FUNCS: tuple[str, ...] = (
    "aux_clean", "side_ping", "noop_note", "prep_aux",
)
# Non-numeric row & event labels (zero stray digit tokens outside value columns!)
W_ROW_LABELS: tuple[str, ...] = (
    "slot_a", "slot_b", "slot_c", "slot_d", "slot_e", "slot_f", "slot_g",
)
W_TIME_TAGS: tuple[str, ...] = (
    "ev_a", "ev_b", "ev_c", "ev_d", "ev_e", "ev_f", "ev_g",
)
W_SENT_ORDS: tuple[str, ...] = (
    "First", "Second", "Third", "Fourth", "Fifth", "Sixth", "Seventh",
)

# 4 distinct explicit latest-value question phrasings (17:11 PT requires >= 3; 0 match vs ANY Item V cue!)
# Item V cues (for contrast): T1 "check | reading of <E> | ", T2 "Final Metric for <E>: ",
#                             T3 "The latest value for <E> is ", K1 "Latest value of <E>: "
W_TKV_CUE_PHRASINGS: tuple[tuple[str, str], ...] = (
    ("q_most_recent", "What is the most recent value recorded for {q}? "),
    ("q_final_updated", "State the final updated number for {q}: "),
    ("q_newest_entry", "Give the newest entry logged for {q}: "),
    ("q_last_assigned", "Report the last assigned figure for {q} -> "),
)

W_TKV_FORMATS: tuple[str, ...] = (
    "W_tsv",
    "W_jsonl",
    "W_updated_log",
    "W_html_rows",
    "W_units_twocol",
    "W_sentence_ledger",
    "W_yaml_items",
    "W_bracket_kv",
)
W_SCOPE_SHAPES: tuple[str, ...] = (
    "if_else",
    "sibling_fn",
    "try_except",
    "try_finally",
)

VERBATIM_REFEREE_W = {
    "W-P1": "W-P1 (low confidence): W_TRANSFER_UP.",
    "W-P2": "W-P2: W_SHORTCUT_GONE.",
    "W-P3": "W-P3 (low confidence): W_IN_TEMPLATE_KEPT.",
    "W-P4": "W-P4 (low confidence): W_CONTRAST_LEARNED.",
    "W-P5": "W-P5: W_CHAT_OK.",
}


def default_v4_dir() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock"


def default_out_dir() -> Path:
    return Path.home() / "systemone/saved_livesync_ckpts/gemma4_e2b_it_item_w_varied_surface"


def default_report_path() -> Path:
    return default_v4_dir() / "exploratory_gemma4_e2b_it_item_w_varied_surface_report.json"


def _ci_excludes_zero(lo: float, hi: float) -> bool:
    """Standing rule (15:42 PT): strictly beyond 0 by > 1e-12."""
    return bool(lo > CI_ZERO_EPS or hi < -CI_ZERO_EPS)


def _assert_no_privacy_leak(serialized_json: str, label: str = "report") -> None:
    """Post-serialization privacy firewall guard without literal forbidden strings in source."""
    bad_home = "/".join(("", "home", ""))
    bad_users = "/".join(("", "Users", ""))
    home_str = str(Path.home())
    assert bad_home not in serialized_json, f"Privacy leak ({bad_home}) in {label}!"
    assert bad_users not in serialized_json, f"Privacy leak ({bad_users}) in {label}!"
    if len(home_str) > 1:
        assert home_str not in serialized_json, f"Privacy leak (Path.home) in {label}!"


def psd_audit_matrix(mat: Any, rel_tol: float = 1e-6) -> dict[str, Any]:
    """Float64 eigenvalue & symmetry audit for reused K-FAC matrices."""
    import torch

    m = mat.detach().to(dtype=torch.float64, device="cpu")
    assert m.ndim == 2 and m.shape[0] == m.shape[1] and torch.isfinite(m).all()
    sym_err = float((m - m.T).abs().max().item())
    ms = 0.5 * (m + m.T)
    ev = torch.linalg.eigvalsh(ms)
    min_e, max_e = float(ev[0].item()), float(ev[-1].item())
    scale = max(1e-30, abs(max_e))
    assert sym_err <= max(1e-6, rel_tol) * scale, f"Asymmetric matrix: sym_err={sym_err}, scale={scale}"
    assert min_e >= -rel_tol * scale, f"Non-PSD matrix: min_eig={min_e}, max_eig={max_e}, rel_tol={rel_tol}"
    return {
        "shape": int(m.shape[0]),
        "dtype": str(mat.dtype).replace("torch.", ""),
        "rel_tol": float(f"{rel_tol:.1e}"),
        "trace": float(f"{float(ms.trace().item()):.6e}"),
        "max_eig": float(f"{max_e:.6e}"),
        "min_eig": float(f"{min_e:.6e}"),
        "sym_err": float(f"{sym_err:.3e}"),
    }


def compute_broad_9600_scope_precheck(broad_items: list[dict[str, Any]]) -> dict[str, Any]:
    """17:11 PT required pre-check: exact share of BROAD_9600 scope items ending in `return <inner var>` and having outer answer."""
    prose_outer_re = re.compile(r"Global\s+([A-Za-z_]\w*)\s+is\s+([0-9])\.")
    prose_inner_re = re.compile(r"uses\s+local\s+([A-Za-z_]\w*)\s+set\s+to\s+([0-9])")
    prose_query_re = re.compile(r"The\s+value\s+of\s+global\s+([A-Za-z_]\w*)\s+is\s*$")

    per_subtag: dict[str, dict[str, Any]] = {}
    tot_n = tot_ret_inner = tot_ret_qv = tot_outer = tot_inner = 0
    py_n = py_ret_inner = py_ret_qv = py_outer = py_inner = 0
    pr_n = pr_ret_inner = pr_outer = pr_inner = 0
    obs_ans_digits: set[str] = set()

    for st in ("scope_V1_A", "scope_V1_B", "scope_V2_A", "scope_V2_B"):
        sub = [x for x in broad_items if str(x["family_tag"]) == st]
        assert len(sub) == 500, (st, len(sub))
        is_py = st.endswith("_A")
        n_ret = n_ret_var = n_ret_in = n_ret_qv = n_out = n_in = 0
        for x in sub:
            p = str(x["prompt"])
            a = str(x["ans_str"])
            obs_ans_digits.add(a)
            if is_py:
                lines = p.rstrip().splitlines()
                assert lines[-1].strip().startswith("assert ") and lines[-1].strip().endswith("==")
                mq = re.match(r"^assert\s+([A-Za-z_]\w*)\s*==$", lines[-1].strip())
                assert mq is not None, f"Unparsed python assert in {st}"
                qv = mq.group(1)
                tr = ast.parse("\n".join(lines[:-1]), mode="exec")
                outer_map: dict[str, str] = {}
                funcs: list[ast.FunctionDef] = []
                for nd in tr.body:
                    if isinstance(nd, ast.Assign) and len(nd.targets) == 1 and isinstance(nd.targets[0], ast.Name) and isinstance(nd.value, ast.Constant):
                        outer_map[nd.targets[0].id] = str(nd.value.value)
                    elif isinstance(nd, ast.FunctionDef):
                        funcs.append(nd)
                assert len(funcs) == 1, f"Expected 1 function in {st}, got {len(funcs)}"
                fn = funcs[0]
                assert not any(isinstance(ch, ast.Global) for ch in ast.walk(fn))
                inner_map: dict[str, str] = {}
                for bnd in fn.body:
                    if isinstance(bnd, ast.Assign) and len(bnd.targets) == 1 and isinstance(bnd.targets[0], ast.Name) and isinstance(bnd.value, ast.Constant):
                        inner_map[bnd.targets[0].id] = str(bnd.value.value)
                assert qv in outer_map and qv in inner_map and outer_map[qv] != inner_map[qv]
                if any(isinstance(ch, ast.Return) for ch in ast.walk(fn)):
                    n_ret += 1
                last_stmt = fn.body[-1]
                if isinstance(last_stmt, ast.Return) and isinstance(last_stmt.value, ast.Name):
                    n_ret_var += 1
                    if last_stmt.value.id in inner_map:
                        n_ret_in += 1
                    if last_stmt.value.id == qv:
                        n_ret_qv += 1
                if a == outer_map[qv]:
                    n_out += 1
                elif a == inner_map[qv]:
                    n_in += 1
                else:
                    raise AssertionError(f"Answer neither outer nor inner in {st}")
            else:
                assert not re.search(r"\breturn\b", p)
                mq = prose_query_re.search(p)
                assert mq is not None, f"Unparsed prose query in {st}"
                qv = mq.group(1)
                outer_map_p = {m.group(1): m.group(2) for m in prose_outer_re.finditer(p)}
                inner_map_p = {m.group(1): m.group(2) for m in prose_inner_re.finditer(p)}
                assert qv in outer_map_p and qv in inner_map_p and outer_map_p[qv] != inner_map_p[qv]
                if a == outer_map_p[qv]:
                    n_out += 1
                elif a == inner_map_p[qv]:
                    n_in += 1
                else:
                    raise AssertionError(f"Prose answer neither outer nor inner in {st}")
        assert n_out + n_in == len(sub)
        per_subtag[st] = {
            "kind": "python" if is_py else "prose",
            "n": len(sub),
            "unparsed": 0,
            "has_return_count": n_ret,
            "ends_in_return_var_count": n_ret_var,
            "ends_in_return_inner_var_count": n_ret_in,
            "ends_in_return_queried_inner_var_count": n_ret_qv,
            "ends_in_return_inner_var_share": round(n_ret_in / float(len(sub)), 6),
            "answer_is_outer_count": n_out,
            "answer_is_outer_share": round(n_out / float(len(sub)), 6),
            "answer_is_inner_count": n_in,
        }
        tot_n += len(sub); tot_ret_inner += n_ret_in; tot_ret_qv += n_ret_qv; tot_outer += n_out; tot_inner += n_in
        if is_py:
            py_n += len(sub); py_ret_inner += n_ret_in; py_ret_qv += n_ret_qv; py_outer += n_out; py_inner += n_in
        else:
            pr_n += len(sub); pr_ret_inner += n_ret_in; pr_outer += n_out; pr_inner += n_in

    all_scope_check = sum(1 for x in broad_items if "scope" in str(x["family_tag"]))
    assert all_scope_check == tot_n == 2000
    assert obs_ans_digits == {str(d) for d in range(10)}, f"Unexpected BROAD_9600 scope digit range: {sorted(obs_ans_digits)}"
    return {
        "total_scope_items": tot_n,
        "all_scope_unparsed": 0,
        "observed_answer_digits_sorted": sorted(obs_ans_digits),
        "all_scope_ends_in_return_inner_var_count": tot_ret_inner,
        "all_scope_ends_in_return_queried_inner_var_count": tot_ret_qv,
        "all_scope_ends_in_return_inner_var_share": round(tot_ret_inner / float(tot_n), 6),
        "all_scope_answer_is_outer_count": tot_outer,
        "all_scope_answer_is_outer_share": round(tot_outer / float(tot_n), 6),
        "all_scope_answer_is_inner_count": tot_inner,
        "python_scope_only": {
            "n": py_n,
            "ends_in_return_inner_var_count": py_ret_inner,
            "ends_in_return_queried_inner_var_count": py_ret_qv,
            "ends_in_return_inner_var_share": round(py_ret_inner / float(py_n), 6),
            "answer_is_outer_count": py_outer,
            "answer_is_outer_share": round(py_outer / float(py_n), 6),
            "answer_is_inner_count": py_inner,
        },
        "prose_scope_only": {
            "n": pr_n,
            "ends_in_return_inner_var_count": pr_ret_inner,
            "ends_in_return_inner_var_share": round(pr_ret_inner / float(pr_n), 6),
            "answer_is_outer_count": pr_outer,
            "answer_is_outer_share": round(pr_outer / float(pr_n), 6),
            "answer_is_inner_count": pr_inner,
        },
        "per_subtag": per_subtag,
    }


def validate_upstream_schemas(
    ans_arr: np.ndarray,
    slice_indices: dict[str, list[int]],
    check_ext_psd: bool = True,
) -> dict[str, Any]:
    """Validate ALL upstream SHAs, 6 saved Q-row deltas, 4 .npy prediction arrays, K-FAC shapes/PSD & nested report keys pre-GPU."""
    import torch

    v4 = default_v4_dir()
    u6b_rep_p = v4 / "exploratory_gemma4_e2b_it_union6_broad_report.json"
    m2_rep_p = v4 / "exploratory_gemma4_e2b_it_item_m2_spec4_report.json"
    v_rep_p = v4 / "exploratory_gemma4_e2b_it_audit_b_and_item_v_report.json"
    chat_ref_p = v0935.default_out_dir() / "eval_chat_alone.json"
    t1_p0_p = v0935.default_out_dir() / "preds_chat_alone_pri.npy"
    ext_kp = fu_mod.default_ext_kfac_path()

    assert old_s2.sha256_file(u6b_rep_p) == EXPECTED_U6B_REP_SHA
    assert old_s2.sha256_file(m2_rep_p) == EXPECTED_M2_REP_SHA
    assert old_s2.sha256_file(v_rep_p) == EXPECTED_ITEM_V_REP_SHA
    assert old_s2.sha256_file(chat_ref_p) == EXPECTED_EVAL_CHAT_ALONE_SHA
    assert old_s2.sha256_file(t1_p0_p) == EXPECTED_PREDS_CHAT_ALONE_PRI_SHA
    assert old_s2.sha256_file(ext_kp) == EXPECTED_EXT_KFAC_SHA
    assert old_s2.sha256_file(v0935.default_chat50_path()) == v0935.EXPECTED_CHAT50_SHA

    u6b_rep = json.loads(u6b_rep_p.read_text(encoding="utf-8"))
    v_rep = json.loads(v_rep_p.read_text(encoding="utf-8"))
    chat_rec = json.loads(chat_ref_p.read_text(encoding="utf-8"))

    u6_w8_ref = float(u6b_rep["step_500_group_summary"]["aggregates_by_form"]["primary"]["WEAK_8"]["mean"])
    u6_acb_ref = float(u6b_rep["step_500_group_summary"]["cell_means_primary"]["c2:alias_chain:B"]["mean"])
    assert np.isfinite(u6_w8_ref) and np.isfinite(u6_acb_ref)
    # Cross-check ALL 3 hardcoded U6B fp32 chat50 KL seeds against frozen u6b_rep JSON!
    u6_c50_seeds_ref = [float(x) for x in u6b_rep["chat50_fp32_l15_tail_primary"]["step_500_kl_seeds"]]
    assert len(u6_c50_seeds_ref) == 3 and all(abs(a - b) <= 1e-12 for a, b in zip(u6_c50_seeds_ref, EXPECTED_U6B_CHAT50_KL_SEEDS)), (
        u6_c50_seeds_ref, EXPECTED_U6B_CHAT50_KL_SEEDS,
    )
    assert abs(float(gp_mod.LR) - FROZEN_LR) < 1e-12 and int(gp_mod.WARMUP) == FROZEN_WARMUP_STEPS, (gp_mod.LR, gp_mod.WARMUP)

    assert isinstance(chat_rec["chat_cost_50"]["replies_sha256"], str) and len(chat_rec["chat_cost_50"]["replies_sha256"]) == 64
    assert np.isfinite(float(chat_rec["wt2_bos_nll"])) and np.isfinite(float(chat_rec["wt2_raw_nll"]))
    for fm in ("primary", "q_near", "raw", "free"):
        assert fm in chat_rec["forms"] and isinstance(chat_rec["forms"][fm], dict)
        _ = v0935.compute_aggregates(chat_rec["forms"][fm])

    t1_p0 = np.load(t1_p0_p).astype(np.int64)
    assert t1_p0.shape == ans_arr.shape
    assert len(v0935.WEAK_8_CELLS) == 8 and all(len(slice_indices[c]) == 160 for c in v0935.WEAK_8_CELLS)
    w8_ix = np.concatenate([np.asarray(slice_indices[c], dtype=np.int64) for c in v0935.WEAK_8_CELLS])
    acb_ix = np.asarray(slice_indices["c2:alias_chain:B"], dtype=np.int64)
    unt_w8_ref = float(v0935.compute_aggregates(chat_rec["forms"]["primary"])["WEAK_8"])
    assert abs(float((t1_p0[w8_ix] == ans_arr[w8_ix]).mean()) - unt_w8_ref) <= 1e-4
    assert abs(float((t1_p0[acb_ix] == ans_arr[acb_ix]).mean()) - float(chat_rec["forms"]["primary"]["c2:alias_chain:B"]["acc"])) <= 1e-4

    ck = Path.home() / "systemone/saved_livesync_ckpts"
    u6b_delta_paths: dict[int, Path] = {}
    m2_delta_paths: dict[int, Path] = {}
    u6b_preds_pri: dict[int, np.ndarray] = {}
    for s in SEEDS_3:
        pu = ck / f"gemma4_e2b_it_union6_broad/delta_UNION6_BROAD_s{s}.pt"
        pm = ck / f"gemma4_e2b_it_item_m2_spec4/delta_M2_SPEC4_s{s}.pt"
        pp = ck / f"gemma4_e2b_it_union6_broad/preds_UNION6_BROAD_s{s}_pri.npy"
        assert old_s2.sha256_file(pu) == EXPECTED_U6B_DELTA_SHAS[s]
        assert old_s2.sha256_file(pm) == EXPECTED_M2_DELTA_SHAS[s]
        assert old_s2.sha256_file(pp) == EXPECTED_U6B_PREDS_PRI_SHAS[s]
        itm_mod.assert_q_row_only(pu, UNION6, EXPECTED_U6B_PARAMS)
        itm_mod.assert_q_row_only(pm, SPEC4, EXPECTED_M2_PARAMS)
        arr = np.load(pp).astype(np.int64)
        assert arr.shape == ans_arr.shape
        u6b_delta_paths[s] = pu
        m2_delta_paths[s] = pm
        u6b_preds_pri[s] = arr
    assert abs(float(np.mean([(u6b_preds_pri[s][w8_ix] == ans_arr[w8_ix]).mean() for s in SEEDS_3])) - u6_w8_ref) <= 1e-4
    assert abs(float(np.mean([(u6b_preds_pri[s][acb_ix] == ans_arr[acb_ix]).mean() for s in SEEDS_3])) - u6_acb_ref) <= 1e-4

    # Validate frozen 93e324f1 K-FAC tensor shapes, dtypes, & float32 PSD
    ext_ck = torch.load(ext_kp, map_location="cpu", weights_only=True)
    kfac_psd: dict[str, Any] = {"A": {}, "G": {}}
    for li in TOUCHED_LAYERS_TRAIN:
        ta = ext_ck["A_all"][str(li)]
        assert ta.shape == (HIDDEN_SIZE, HIDDEN_SIZE) and ta.dtype == torch.float32 and torch.isfinite(ta).all()
        if check_ext_psd:
            kfac_psd["A"][f"L{li}"] = psd_audit_matrix(ta, rel_tol=1e-6)
    for l, h in UNION6:
        tg = ext_ck["G_all"][f"{l}:{h}"]
        hd = EXPECTED_HEAD_DIMS[l]
        assert tg.shape == (hd, hd) and tg.dtype == torch.float32 and torch.isfinite(tg).all()
        if check_ext_psd:
            kfac_psd["G"][f"L{l}H{h}"] = psd_audit_matrix(tg, rel_tol=1e-6)
    del ext_ck

    # Validate all 13 x 2 Item V slice keys for UNTOUCHED, UNION6_BROAD, & M2_SPEC4
    iv_ref = v_rep["item_v_oot_weak8"]
    assert iv_ref["prompts_sha256"] == EXPECTED_V_PROMPTS_SHA
    assert iv_ref["answers_sha256"] == EXPECTED_V_ANSWERS_SHA
    v_ref_keys = list(abv_mod.V_CELL_ORDER) + [
        "V:S2_global", "V:S2_no_global", "V:S1_nested", "V:S1_loop", "V:TKV_4_pooled", "V:ALL_7_pooled",
    ]
    for fm in ("primary", "raw"):
        for sk in v_ref_keys:
            assert np.isfinite(float(iv_ref["untouched"][fm][sk]["acc_top1"]))
            for arm_nm in ("UNION6_BROAD", "M2_SPEC4"):
                bp = iv_ref["edited_arms"][arm_nm][fm][sk]["top1_boot_pooled"]
                assert np.isfinite(float(bp["edit_mean_unrounded"]))
                for s in SEEDS_3:
                    assert np.isfinite(float(bp["per_seed"][f"s{s}"]["edit_acc"]))

    return {
        "u6b_rep": u6b_rep,
        "v_rep": v_rep,
        "chat_rec": chat_rec,
        "t1_p0": t1_p0,
        "u6b_delta_paths": u6b_delta_paths,
        "m2_delta_paths": m2_delta_paths,
        "u6b_preds_pri": u6b_preds_pri,
        "ext_kp": ext_kp,
        "kfac_psd": kfac_psd,
    }


def verify_w_pool_disjointness() -> dict[str, Any]:
    """Assert 100% case-insensitive disjointness of W pools vs ALL existing (87) AND ALL Item V (74) tokens."""
    existing_all: set[str] = set()
    for p in (
        abv_mod.EXISTING_ENTITY_POOL_24,
        abv_mod.EXISTING_VARS_POOL_8,
        abv_mod.EXISTING_SCOPE_FUNCS,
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

    v_all: set[str] = set()
    for p in (
        abv_mod.V_NAMES_MAIN,
        abv_mod.V_NAMES_T2,
        abv_mod.V_VARS,
        abv_mod.V_FUNCS,
        abv_mod.V_INNER_FUNCS,
        abv_mod.V_T1_ROWS,
        abv_mod.V_T3_ROWS,
    ):
        v_all.update(str(x).lower() for x in p)

    assert set(gc_mod.VARS_POOL) == set(abv_mod.EXISTING_VARS_POOL_8)
    w_pools = {
        "W_ENTITIES": W_ENTITIES,
        "W_VARS": W_VARS,
        "W_BOX_VARS": W_BOX_VARS,
        "W_DICT_KEYS": W_DICT_KEYS,
        "W_FUNCS": W_FUNCS,
        "W_SIB_FUNCS": W_SIB_FUNCS,
        "W_ROW_LABELS": W_ROW_LABELS,
        "W_TIME_TAGS": W_TIME_TAGS,
        "W_SENT_ORDS": W_SENT_ORDS,
    }
    seen_w: set[str] = set()
    for pname, vals in w_pools.items():
        lows = [x.lower() for x in vals]
        assert len(set(lows)) == len(lows), f"Duplicate in {pname}"
        ov_e = set(lows) & existing_all
        ov_v = set(lows) & v_all
        ov_w = set(lows) & seen_w
        assert not ov_e, f"{pname} overlaps existing pool: {sorted(ov_e)}"
        assert not ov_v, f"{pname} overlaps Item V pool: {sorted(ov_v)}"
        assert not ov_w, f"{pname} overlaps another W pool: {sorted(ov_w)}"
        seen_w.update(lows)
    for idn in W_VARS + W_BOX_VARS + W_FUNCS + W_SIB_FUNCS:
        assert idn.isidentifier() and not keyword.iskeyword(idn), f"Invalid ident: {idn}"
    for lbl in W_ROW_LABELS + W_TIME_TAGS + W_SENT_ORDS:
        assert not any(ch.isdigit() for ch in lbl), f"Digit found in non-numeric label: {lbl}"

    return {
        "overlap_vs_existing_87": 0,
        "overlap_vs_item_v_74": 0,
        "cross_w_pool_overlap": 0,
        "existing_pool_union_size_ci": len(existing_all),
        "v_pool_union_size_ci": len(v_all),
        "w_pool_sizes": {k: len(v) for k, v in w_pools.items()},
    }


def _sample_lk_rows(
    rng: random.Random,
    n_assign: int,
    n_rows: int,
    is_recent: bool,
) -> tuple[list[tuple[str, int]], str, int, int]:
    """Generate n_rows of (entity, digit in 1..9); queried entity assigned EXACTLY n_assign times; distinct digits."""
    assert n_assign in (2, 3) and n_rows >= n_assign + 2 and n_rows <= 9
    n_dist_rows = n_rows - n_assign
    n_dist_names = min(4, max(2, n_dist_rows - 1)) if n_dist_rows >= 3 else 2
    picked = rng.sample(list(W_ENTITIES), 1 + n_dist_names)
    q_name, d_names = picked[0], picked[1:]
    if is_recent:
        q_pos = sorted(rng.sample(range(n_rows - 1), n_assign - 1)) + [n_rows - 1]
    else:
        q_pos = sorted(rng.sample(range(n_rows - 1), n_assign))
    digits = rng.sample(list(range(1, 10)), n_rows)
    q_set = set(q_pos)
    d_seq: list[str] = []
    while len(d_seq) < n_dist_rows:
        ch = list(d_names)
        rng.shuffle(ch)
        d_seq.extend(ch)
    rows: list[tuple[str, int]] = []
    di = 0
    for i in range(n_rows):
        if i in q_set:
            rows.append((q_name, digits[i]))
        else:
            rows.append((d_seq[di], digits[i]))
            di += 1
    q_vals = [d for nm, d in rows if nm == q_name]
    assert len(q_vals) == n_assign and (rows[-1][0] == q_name) == is_recent
    return rows, q_name, q_vals[-1], q_vals[0]


def _render_tkv_format(fmt: str, rows: list[tuple[str, int]], q_name: str, cue_tmpl: str) -> str:
    """Render one of 8 fresh table/KV formats ending in an EXPLICIT latest-value question line (17:11 PT).

    NO unlabelled blank rows (no trailing tab or pipe-blank). Every item ends with a single trailing space.
    """
    cue_line = cue_tmpl.format(q=q_name)
    assert cue_line.endswith(" ") and q_name in cue_line
    assert not cue_line.rstrip(" ").endswith(("|", "\t"))
    if fmt == "W_tsv":
        body = "\n".join(["slot\tname\tval"] + [f"{W_ROW_LABELS[i]}\t{nm}\t{dv}" for i, (nm, dv) in enumerate(rows)])
    elif fmt == "W_jsonl":
        body = "\n".join(f'{{"who": "{nm}", "val": {dv}}}' for nm, dv in rows)
    elif fmt == "W_updated_log":
        body = "\n".join(f"{nm} was updated to {dv}." for nm, dv in rows)
    elif fmt == "W_html_rows":
        body = "\n".join(["<table>"] + [f"<tr><td>{nm}</td><td>{dv}</td></tr>" for nm, dv in rows] + ["</table>"])
    elif fmt == "W_units_twocol":
        body = "\n".join(["ITEM  MEASURE"] + [f"{nm}  {dv} pts" for nm, dv in rows])
    elif fmt == "W_sentence_ledger":
        body = " ".join(f"{W_SENT_ORDS[i]}, {nm} held {dv}." for i, (nm, dv) in enumerate(rows))
    elif fmt == "W_yaml_items":
        body = "\n".join(["entries:"] + [f"- label: {nm}, score: {dv}" for nm, dv in rows])
    elif fmt == "W_bracket_kv":
        body = "\n".join(f"[{W_TIME_TAGS[i]}] {nm} <= {dv}" for i, (nm, dv) in enumerate(rows))
    else:
        raise ValueError(f"Unknown format: {fmt}")
    out = f"{body}\n{cue_line}"
    assert out.endswith(" ") and not out.endswith("\t") and not out.endswith("| ")
    return out


def _exec_w_scope_python(raw_prompt: str) -> str:
    """Execute replacement scope snippet under restricted builtins and verify integer digit in 0..9."""
    lines = raw_prompt.rstrip().splitlines()
    last = lines[-1].strip()
    assert last.startswith("assert ") and last.endswith("=="), last
    expr = last[len("assert ") : -2].strip()
    body = "\n".join(lines[:-1])
    ns: dict[str, Any] = {"__builtins__": {"ValueError": ValueError}}
    exec(compile(body, "<item_w_scope>", "exec"), ns, ns)
    val = eval(compile(expr, "<item_w_expr>", "eval"), ns, ns)
    assert isinstance(val, int) and not isinstance(val, bool) and 0 <= val <= 9, val
    return str(val)


def scan_scope_mechanisms_ast(
    raw_prompt: str,
    expect_return_var: str | None = None,
    allow_discard_underscore_call: bool = False,
) -> dict[str, int]:
    """AST scan enforcing 17:11 PT forbidden mechanisms + exact unqueried trailing `return <var>` balance."""
    lines = raw_prompt.rstrip().splitlines()
    assert lines[-1].strip().startswith("assert ") and lines[-1].strip().endswith("==")
    body = "\n".join(lines[:-1])
    expr_src = lines[-1].strip()[len("assert ") : -2].strip()
    tree = ast.parse(body, mode="exec")
    expr_tree = ast.parse(expr_src, mode="eval")

    c_ret = c_nonloc = c_nested = c_loop = c_call_assign = c_assert_call = c_nonbare_call = c_other_forbid = 0
    expr_names = {nd.id for nd in ast.walk(expr_tree) if isinstance(nd, ast.Name)}
    for node in ast.walk(expr_tree):
        if isinstance(node, ast.Call):
            c_assert_call += 1
    top_funcs = [nd for nd in tree.body if isinstance(nd, ast.FunctionDef)]
    assert len(top_funcs) in (1, 2), f"Unexpected top-level function count: {len(top_funcs)}"
    top_func_ids = {id(f) for f in top_funcs}

    def _is_discard_call(nd: ast.stmt) -> bool:
        return (
            allow_discard_underscore_call
            and isinstance(nd, ast.Assign)
            and len(nd.targets) == 1
            and isinstance(nd.targets[0], ast.Name)
            and nd.targets[0].id == "_"
            and "_" not in expr_names
            and isinstance(nd.value, ast.Call)
            and not any(isinstance(ch, ast.Call) and ch is not nd.value for ch in ast.walk(nd.value))
        )

    discard_assign_ids = {id(nd) for nd in tree.body if _is_discard_call(nd)}
    for nd in tree.body:
        if isinstance(nd, ast.Expr) and isinstance(nd.value, ast.Call):
            if any(isinstance(ch, ast.Call) and ch is not nd.value for ch in ast.walk(nd.value)):
                c_nonbare_call += 1
        elif id(nd) in discard_assign_ids:
            continue
        elif not isinstance(nd, ast.FunctionDef):
            if any(isinstance(ch, ast.Call) for ch in ast.walk(nd)):
                c_nonbare_call += 1
    for fn in top_funcs:
        if fn.decorator_list:
            c_other_forbid += len(fn.decorator_list)
        if any(isinstance(ch, ast.Call) for ch in ast.walk(fn)):
            c_nonbare_call += 1
    for node in ast.walk(tree):
        if isinstance(node, ast.Return):
            c_ret += 1
        elif isinstance(node, ast.Nonlocal):
            c_nonloc += 1
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.While, ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp)):
            c_loop += 1
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if id(node) not in top_func_ids:
                c_nested += 1
        elif isinstance(node, (ast.Lambda, ast.Yield, ast.YieldFrom, ast.NamedExpr, ast.ClassDef)):
            c_other_forbid += 1
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            if id(node) in discard_assign_ids:
                continue
            val_n = node.value
            if val_n is not None and any(isinstance(ch, ast.Call) for ch in ast.walk(val_n)):
                c_call_assign += 1

    # Strict return-line placement check (17:11 PT: unqueried trailing `return <var>` in target fn only)
    bad_ret = 0
    if expect_return_var is None:
        if c_ret != 0:
            bad_ret = c_ret
    elif expect_return_var != "__ANY_TRAILING_VAR__":
        target_fn = top_funcs[-1]
        sib_rets = sum(1 for f in top_funcs[:-1] for ch in ast.walk(f) if isinstance(ch, ast.Return))
        last_st = target_fn.body[-1]
        ok_last = isinstance(last_st, ast.Return) and isinstance(last_st.value, ast.Name) and last_st.value.id == expect_return_var
        if not (c_ret == 1 and sib_rets == 0 and ok_last):
            bad_ret = 1
    else:
        target_fn = top_funcs[-1]
        last_st = target_fn.body[-1]
        if not (c_ret == 1 and isinstance(last_st, ast.Return) and isinstance(last_st.value, ast.Name)):
            bad_ret = 1

    return {
        "n_return_stmt": c_ret,
        "n_bad_return_placement": bad_ret,
        "n_nonlocal": c_nonloc,
        "n_nested_def": c_nested,
        "n_loop_or_comp": c_loop,
        "n_assigned_call": c_call_assign,
        "n_assert_call": c_assert_call,
        "n_nonbare_call": c_nonbare_call,
        "n_other_forbidden": c_other_forbid,
    }


def _make_scope_minimal_pair(
    rng: random.Random,
    shape: str,
    mech: str,
    order: str,
    has_return: bool,
) -> tuple[str, str, int, int, str, str | None]:
    """Build exact (inner_prompt, outer_prompt, d_in, d_out, pair_rule, ret_var) minimal pair in 0..9.

    `mech` in {'global', 'list_mut', 'dict_mut'}. Both twins contain an inner write of d_in != d_out.
    When `has_return=True`, target fn in BOTH twins ends with `return <var>` (NEVER queried!).
    All 7 sampled value/guard digits are pairwise distinct (list_mut uses fixed index [0]).
    Removing the single mechanism maps inner_prompt byte-for-byte to outer_prompt.
    """
    assert shape in W_SCOPE_SHAPES and mech in ("global", "list_mut", "dict_mut") and order in ("before", "after")
    fn = rng.choice(W_FUNCS)
    sib = rng.choice(W_SIB_FUNCS)
    d_out, d_d1, d_in, d_d2, d_alt, d_g1, d_g2 = rng.sample(list(range(0, 10)), 7)
    hi_c, lo_c = max(d_g1, d_g2), min(d_g1, d_g2)
    assert d_in != d_out and hi_c > lo_c

    if mech == "global":
        vq, vd = rng.sample(list(W_VARS), 2)
        setup = [f"{vq} = {d_out}", f"{vd} = {d_d1}"]
        hdr_in = [f"    global {vq}"]
        hdr_out: list[str] = []
        stmt_in = f"{vq} = {d_in}"
        stmt_out = f"{vq} = {d_in}"
        alt_stmt = f"{vd} = {d_alt}"
        q_line = f"assert {vq} == "
        ret_var = vq if has_return else None
        pair_rule = f"del_global:{vq}"
    elif mech == "list_mut":
        box = rng.choice(W_BOX_VARS)
        vd = rng.choice(W_VARS)
        setup = [f"{box} = [{d_out}]", f"{vd} = {d_d1}"]
        hdr_in = []
        hdr_out = []
        stmt_in = f"{box}[0] = {d_in}"
        stmt_out = f"{box} = [{d_in}]"
        alt_stmt = f"{vd} = {d_alt}"
        q_line = f"assert {box}[0] == "
        ret_var = box if has_return else None
        pair_rule = f"list_mut_to_rebind:{box}:{d_in}"
    else:  # dict_mut
        box = rng.choice(W_BOX_VARS)
        dk = rng.choice(W_DICT_KEYS)
        vd = rng.choice(W_VARS)
        setup = [f'{box} = {{"{dk}": {d_out}}}', f"{vd} = {d_d1}"]
        hdr_in = []
        hdr_out = []
        stmt_in = f'{box}["{dk}"] = {d_in}'
        stmt_out = f'{box} = {{"{dk}": {d_in}}}'
        alt_stmt = f"{vd} = {d_alt}"
        q_line = f'assert {box}["{dk}"] == '
        ret_var = box if has_return else None
        pair_rule = f"dict_mut_to_rebind:{box}:{dk}:{d_in}"

    ret_tail = [f"    return {ret_var}"] if ret_var is not None else []

    def _build_def(hdr: list[str], w_stmt: str) -> list[str]:
        if shape == "if_else":
            return [f"def {fn}():"] + hdr + [
                f"    if {hi_c} > {lo_c}:",
                f"        {w_stmt}",
                "    else:",
                f"        {alt_stmt}",
            ] + ret_tail
        if shape == "sibling_fn":
            return [
                f"def {sib}():",
                f"    {alt_stmt}",
                f"def {fn}():",
            ] + hdr + [f"    {w_stmt}"] + ret_tail
        if shape == "try_except":
            return [f"def {fn}():"] + hdr + [
                "    try:",
                f"        {w_stmt}",
                "    except ValueError:",
                f"        {alt_stmt}",
            ] + ret_tail
        # try_finally
        return [f"def {fn}():"] + hdr + [
            "    try:",
            f"        {alt_stmt}",
            "    finally:",
            f"        {w_stmt}",
        ] + ret_tail

    call_lines = ([f"{sib}()", f"{fn}()"] if shape == "sibling_fn" else [f"{fn}()"]) + [f"{vd} = {d_d2}", q_line]
    def_in = _build_def(hdr_in, stmt_in)
    def_out = _build_def(hdr_out, stmt_out)
    if order == "before":
        p_in = "\n".join(setup + def_in + call_lines)
        p_out = "\n".join(setup + def_out + call_lines)
    else:
        p_in = "\n".join(def_in + setup + call_lines)
        p_out = "\n".join(def_out + setup + call_lines)

    # Exact byte-for-byte minimal-pair transformation check
    if mech == "global":
        transformed = p_in.replace(f"\n    global {vq}\n", "\n", 1)
    elif mech == "list_mut":
        transformed = p_in.replace(f"{box}[0] = {d_in}", f"{box} = [{d_in}]", 1)
    else:
        transformed = p_in.replace(f'{box}["{dk}"] = {d_in}', f'{box} = {{"{dk}": {d_in}}}', 1)
    assert transformed == p_out and p_in != p_out

    return p_in, p_out, d_in, d_out, pair_rule, ret_var


def _build_extended_canonicalizer(extra_funcs: set[str]) -> Any:
    """Extend Item V's flat canonicalizer to ALSO mask all Item W fresh pools so no template hides behind fresh names."""
    def _pat(items: set[str]) -> re.Pattern[str]:
        ordered = sorted(items, key=len, reverse=True)
        return re.compile(r"\b(" + "|".join(map(re.escape, ordered)) + r")\b")

    p_ent = _pat(
        set(abv_mod.EXISTING_ENTITY_POOL_24) | set(abv_mod.V_NAMES_MAIN) | set(abv_mod.V_NAMES_T2)
        | set(gc_mod.NAMES_8) | set(W_ENTITIES)
    )
    p_var = _pat(set(abv_mod.EXISTING_VARS_POOL_8) | set(abv_mod.V_VARS) | set(W_VARS) | set(W_BOX_VARS))
    p_fn = _pat(
        set(abv_mod.EXISTING_SCOPE_FUNCS) | set(abv_mod.V_FUNCS) | set(abv_mod.V_INNER_FUNCS)
        | set(W_FUNCS) | set(W_SIB_FUNCS) | extra_funcs
    )
    p_row = _pat(
        set(gc_mod.DAYS_7) | set(abv_mod.V_T1_ROWS) | set(abv_mod.V_T3_ROWS)
        | set(W_ROW_LABELS) | set(W_TIME_TAGS) | set(W_SENT_ORDS)
    )
    p_key = _pat(set(gc_mod.KEYS_POOL) | set(W_DICT_KEYS))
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


def build_item_w_training_mix(
    broad_items: list[dict[str, Any]],
    broad_ids: list[list[int]],
    broad_ans: list[int],
    d10_tids: list[int],
    gtok: Any,
    eval_raw: list[str],
    xs_raw: list[str],
    v_items: list[dict[str, Any]],
    seed: int = SEED_W_GEN,
) -> tuple[list[list[int]], list[int], list[dict[str, Any]], dict[str, Any]]:
    """Build Item W's 9,600-item mix: replace 50% of lk2 (1,000), lk3 (1,000), scope (1,000) item-for-item."""
    assert len(broad_items) == 9600 and len(broad_ids) == 9600 and len(broad_ans) == 9600
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    # Verify & tag each original item's exact prompt encoding form ('pri' vs 'raw')
    orig_forms: list[str] = []
    for it, ids in zip(broad_items, broad_ids):
        if ids == g1_mod.encode_primary(gtok, it["prompt"]):
            orig_forms.append("pri")
        else:
            assert ids == g1_mod.encode_raw(gtok, it["prompt"]), f"Unexpected encoding for {it['family_tag']}"
            orig_forms.append("raw")
    assert orig_forms.count("pri") == 4800 and orig_forms.count("raw") == 4800

    # Forbidden raw prompt set (all eval, X_struct, Item V, & existing BROAD_9600)
    forbidden_raw: set[str] = set(eval_raw) | set(xs_raw) | {x["raw_prompt"] for x in v_items} | {str(x["prompt"]) for x in broad_items}
    seen_new: set[str] = set()

    new_ids = list(broad_ids)
    new_ans = list(broad_ans)
    new_raw = [str(x["prompt"]) for x in broad_items]
    repl_records: list[dict[str, Any]] = []

    # 1 & 2. Replace 50% of lk2 (1,000) and 50% of lk3 (1,000) — exact 125 per subtag, exact 250 pri/raw x nr/r
    # Spread all 4 explicit latest-value question cue phrasings uniformly across all 8 formats (250/cue/family = 500/cue total)
    lk_bases = ("kv_log", "prose_ledger", "python_assign", "table_rows")
    lk_fmt_counts: Counter[tuple[str, str]] = Counter()
    lk_rec_counts: Counter[tuple[str, bool, str]] = Counter()
    lk_cue_counts: Counter[str] = Counter()
    lk_fam_cue_counts: Counter[tuple[str, str]] = Counter()
    lk_fmt_cue_counts: Counter[tuple[str, str]] = Counter()
    n_cues = len(W_TKV_CUE_PHRASINGS)
    assert n_cues == 4 and n_cues >= 3
    for fam_i, (fam, n_assign) in enumerate((("lk2", 2), ("lk3", 3))):
        # Collect the 500 not_recent & 500 recent replacement slots (each 250 pri + 250 raw)
        slots_nr_pri: list[int] = []
        slots_nr_raw: list[int] = []
        slots_r_pri: list[int] = []
        slots_r_raw: list[int] = []
        for bi_i, base_nm in enumerate(lk_bases):
            # Alternate (63, 62) / (62, 63) across the 4 bases -> exact 250 pri + 250 raw per recency!
            k_pri_nr = 63 if (bi_i % 2 == 0) else 62
            k_raw_nr = 125 - k_pri_nr
            k_pri_r = 62 if (bi_i % 2 == 0) else 63
            k_raw_r = 125 - k_pri_r
            for is_r, kp, kr, dst_p, dst_r in (
                (False, k_pri_nr, k_raw_nr, slots_nr_pri, slots_nr_raw),
                (True, k_pri_r, k_raw_r, slots_r_pri, slots_r_raw),
            ):
                ft = f"{fam}_{base_nm}_{'r' if is_r else 'nr'}"
                ix_p = [i for i, x in enumerate(broad_items) if x["family_tag"] == ft and orig_forms[i] == "pri"]
                ix_r = [i for i, x in enumerate(broad_items) if x["family_tag"] == ft and orig_forms[i] == "raw"]
                assert len(ix_p) == 125 and len(ix_r) == 125
                dst_p.extend(sorted(int(z) for z in np_rng.choice(ix_p, size=kp, replace=False)))
                dst_r.extend(sorted(int(z) for z in np_rng.choice(ix_r, size=kr, replace=False)))
        assert len(slots_nr_pri) == 250 and len(slots_nr_raw) == 250
        assert len(slots_r_pri) == 250 and len(slots_r_raw) == 250

        # Assign 125 items per each of 8 formats (balanced across nr/r and pri/raw)
        fmt_plan: list[tuple[int, bool, str, str]] = []
        rng.shuffle(slots_nr_pri); rng.shuffle(slots_nr_raw)
        rng.shuffle(slots_r_pri); rng.shuffle(slots_r_raw)
        p_nr = p_r = q_nr = q_r = 0
        for fi, fmt in enumerate(W_TKV_FORMATS):
            # 8 formats x 125 = 1,000; sum over fi=0..7 gives 250 each for (nr,pri), (nr,raw), (r,pri), (r,raw)
            a_np = 32 if fi < 2 else 31   # 64 + 186 = 250
            a_nr = 31 if fi < 6 else 32   # 186 + 64 = 250
            a_rp = 32 if (2 <= fi < 4) else 31  # 64 + 186 = 250
            a_rr = 32 if (4 <= fi < 6) else 31  # 64 + 186 = 250
            assert a_np + a_nr + a_rp + a_rr == 125
            for si in slots_nr_pri[p_nr : p_nr + a_np]: fmt_plan.append((si, False, "pri", fmt))
            for si in slots_nr_raw[q_nr : q_nr + a_nr]: fmt_plan.append((si, False, "raw", fmt))
            for si in slots_r_pri[p_r : p_r + a_rp]: fmt_plan.append((si, True, "pri", fmt))
            for si in slots_r_raw[q_r : q_r + a_rr]: fmt_plan.append((si, True, "raw", fmt))
            p_nr += a_np; q_nr += a_nr; p_r += a_rp; q_r += a_rr
        assert len(fmt_plan) == 1000 and p_nr == 250 and q_nr == 250 and p_r == 250 and q_r == 250

        cue_off = 2 * fam_i  # lk2 offset 0, lk3 offset 2 -> pooled format x cue in {62, 63}!
        for row_k, (slot_i, is_rec, fm, fmt) in enumerate(fmt_plan):
            # Alternate n_rows every n_cues=4 items so n_rows is decoupled from cue_key (125/125 per cue)!
            n_rows = (5 if (row_k // n_cues) % 2 == 0 else 6) if n_assign == 2 else (6 if (row_k // n_cues) % 2 == 0 else 7)
            cue_key, cue_tmpl = W_TKV_CUE_PHRASINGS[(row_k + cue_off) % n_cues]
            while True:
                rows, qn, ans_d, comp_d = _sample_lk_rows(rng, n_assign, n_rows, is_rec)
                rp = _render_tkv_format(fmt, rows, qn, cue_tmpl)
                if rp not in forbidden_raw and rp not in seen_new:
                    break
            assert rp.splitlines()[-1] == cue_tmpl.format(q=qn)
            seen_new.add(rp)
            enc_ids = g1_mod.encode_primary(gtok, rp) if fm == "pri" else g1_mod.encode_raw(gtok, rp)
            assert enc_ids[0] == BOS_ID and enc_ids[1] != BOS_ID
            a_tid = d10_tids[ans_d]
            new_ids[slot_i] = enc_ids
            new_ans[slot_i] = a_tid
            new_raw[slot_i] = rp
            lk_fmt_counts[(fam, fmt)] += 1
            lk_rec_counts[(fam, is_rec, fm)] += 1
            lk_cue_counts[cue_key] += 1
            lk_fam_cue_counts[(fam, cue_key)] += 1
            lk_fmt_cue_counts[(fmt, cue_key)] += 1
            repl_records.append({
                "slot_idx": slot_i, "family": fam, "subtag": fmt, "form": fm, "cue_key": cue_key,
                "is_recent": is_rec, "raw_prompt": rp, "ans_str": str(ans_d), "comp_str": str(comp_d),
                "pair_id": None, "mech": None, "is_inner": None, "has_return": None,
            })

    assert sum(lk_cue_counts.values()) == 2000
    for ck, _ in W_TKV_CUE_PHRASINGS:
        assert lk_cue_counts[ck] == 500, (ck, lk_cue_counts[ck])
        assert lk_fam_cue_counts[("lk2", ck)] == 250 and lk_fam_cue_counts[("lk3", ck)] == 250
    for fmt in W_TKV_FORMATS:
        f_vals = [lk_fmt_cue_counts[(fmt, ck)] for ck, _ in W_TKV_CUE_PHRASINGS]
        assert sum(f_vals) == 250 and max(f_vals) - min(f_vals) <= 1, (fmt, f_vals)

    # 3. Replace 50% of scope (1,000 = 500 minimal pairs!) — 250 per original scope subtag,
    # even pri/raw counts per subtag so BOTH twins of EVERY minimal pair share subtag AND prompt form!
    scope_pair_slots: list[tuple[int, int, str, str]] = []  # (slot_in, slot_out, subtag, form)
    for st_nm, kp, kr in (
        ("scope_V1_A", 126, 124),
        ("scope_V1_B", 124, 126),
        ("scope_V2_A", 126, 124),
        ("scope_V2_B", 124, 126),
    ):
        assert kp % 2 == 0 and kr % 2 == 0 and kp + kr == 250
        ix_p = [i for i, x in enumerate(broad_items) if x["family_tag"] == st_nm and orig_forms[i] == "pri"]
        ix_r = [i for i, x in enumerate(broad_items) if x["family_tag"] == st_nm and orig_forms[i] == "raw"]
        assert len(ix_p) == 250 and len(ix_r) == 250
        pk_p = sorted(int(z) for z in np_rng.choice(ix_p, size=kp, replace=False))
        pk_r = sorted(int(z) for z in np_rng.choice(ix_r, size=kr, replace=False))
        for j in range(0, kp, 2):
            scope_pair_slots.append((pk_p[j], pk_p[j + 1], st_nm, "pri"))
        for j in range(0, kr, 2):
            scope_pair_slots.append((pk_r[j], pk_r[j + 1], st_nm, "raw"))
    assert len(scope_pair_slots) == 500
    assert sum(1 for _, _, _, f in scope_pair_slots if f == "pri") == 250
    rng.shuffle(scope_pair_slots)

    # 125 pairs/shape x 4 shapes = 500 pairs; 250 global + 125 list_mut + 125 dict_mut
    # Exact 50% return-line balance (17:11 PT) per shape (63/62/63/62 = 250T/250F), per mech (125/125, 62/63, 63/62),
    # and |T - F| <= 1 in EVERY (shape, mech) cell! BOTH twins share identical `has_return` -> inner == outer exactly!
    per_shape_ret_plan: tuple[tuple[str, tuple[tuple[str, int, int], ...]], ...] = (
        ("if_else",     (("global", 32, 31), ("list_mut", 15, 16), ("dict_mut", 16, 15))),  # 63T, 62F
        ("sibling_fn",  (("global", 31, 31), ("list_mut", 16, 16), ("dict_mut", 15, 16))),  # 62T, 63F
        ("try_except",  (("global", 31, 32), ("list_mut", 16, 15), ("dict_mut", 16, 15))),  # 63T, 62F
        ("try_finally", (("global", 31, 31), ("list_mut", 15, 16), ("dict_mut", 16, 16))),  # 62T, 63F
    )
    shape_mech_ret_plan: list[tuple[str, str, bool]] = []
    for sh, specs in per_shape_ret_plan:
        for mech, nt, nf in specs:
            assert abs(nt - nf) <= 1
            shape_mech_ret_plan.extend([(sh, mech, True)] * nt)
            shape_mech_ret_plan.extend([(sh, mech, False)] * nf)
    assert len(shape_mech_ret_plan) == 500
    assert Counter(m for _, m, _ in shape_mech_ret_plan) == {"global": 250, "list_mut": 125, "dict_mut": 125}
    assert sum(1 for _, _, hr in shape_mech_ret_plan if hr) == 250

    ast_totals: Counter[str] = Counter()
    scope_shape_inner: Counter[tuple[str, bool]] = Counter()
    scope_shape_ret_inner: Counter[tuple[str, bool, bool]] = Counter()  # (shape, has_ret, is_inner)
    scope_mech_ret_pairs: Counter[tuple[str, bool]] = Counter()
    scope_mech_counts: Counter[str] = Counter()
    for pid, ((s_in, s_out, _orig_st, fm), (sh, mech, has_ret)) in enumerate(zip(scope_pair_slots, shape_mech_ret_plan)):
        order = "before" if (pid % 2 == 0) else "after"
        while True:
            p_in, p_out, d_in, d_out, pair_rule, ret_var = _make_scope_minimal_pair(rng, sh, mech, order, has_ret)
            if (p_in not in forbidden_raw and p_out not in forbidden_raw
                    and p_in not in seen_new and p_out not in seen_new):
                break
        assert (ret_var is not None) == has_ret
        assert _exec_w_scope_python(p_in) == str(d_in)
        assert _exec_w_scope_python(p_out) == str(d_out)
        assert d_in != d_out
        for pp in (p_in, p_out):
            sc_ast = scan_scope_mechanisms_ast(pp, expect_return_var=ret_var)
            for ak, av in sc_ast.items():
                if ak == "n_return_stmt":
                    assert av == (1 if has_ret else 0)
                else:
                    assert av == 0, f"Forbidden AST construct {ak}={av} in {sh}/{mech}/ret={has_ret}"
                ast_totals[ak] += av
        seen_new.add(p_in)
        seen_new.add(p_out)
        for slot_i, rp, ans_d, comp_d, is_inn in (
            (s_in, p_in, d_in, d_out, True),
            (s_out, p_out, d_out, d_in, False),
        ):
            enc_ids = g1_mod.encode_primary(gtok, rp) if fm == "pri" else g1_mod.encode_raw(gtok, rp)
            assert enc_ids[0] == BOS_ID and enc_ids[1] != BOS_ID
            new_ids[slot_i] = enc_ids
            new_ans[slot_i] = d10_tids[ans_d]
            new_raw[slot_i] = rp
            scope_shape_inner[(sh, is_inn)] += 1
            scope_shape_ret_inner[(sh, has_ret, is_inn)] += 1
            repl_records.append({
                "slot_idx": slot_i, "family": "scope", "subtag": sh, "form": fm, "cue_key": None,
                "is_recent": None, "raw_prompt": rp, "ans_str": str(ans_d), "comp_str": str(comp_d),
                "pair_id": pid, "mech": mech, "is_inner": is_inn, "has_return": has_ret, "pair_rule": pair_rule,
            })
        scope_mech_counts[mech] += 1
        scope_mech_ret_pairs[(mech, has_ret)] += 1

    assert len(repl_records) == 3000
    assert len({r["slot_idx"] for r in repl_records}) == 3000
    n_kept_exact = sum(1 for i in range(9600) if new_ids[i] == broad_ids[i] and new_ans[i] == broad_ans[i])
    assert n_kept_exact == 6600, n_kept_exact
    # Verify exact 0.50 inner balance & exact return-line balance inside EVERY shape
    for sh in W_SCOPE_SHAPES:
        assert scope_shape_inner[(sh, True)] == 125 and scope_shape_inner[(sh, False)] == 125
        rt_in = scope_shape_ret_inner[(sh, True, True)]
        rt_out = scope_shape_ret_inner[(sh, True, False)]
        nr_in = scope_shape_ret_inner[(sh, False, True)]
        nr_out = scope_shape_ret_inner[(sh, False, False)]
        assert rt_in == rt_out and nr_in == nr_out and rt_in + nr_in == 125 and abs(rt_in - nr_in) <= 1
    assert ast_totals["n_return_stmt"] == 500  # 250 inner + 250 outer, NEVER queried!

    # Also AST-scan all 500 kept original Python scope items (scope_V1_A / scope_V2_A) for 0 forbidden constructs
    replaced_slots = {r["slot_idx"] for r in repl_records}
    kept_py_scope_ast: Counter[str] = Counter()
    kept_py_n = 0
    for i, x in enumerate(broad_items):
        if i not in replaced_slots and str(x["family_tag"]) in ("scope_V1_A", "scope_V2_A"):
            sc_k = scan_scope_mechanisms_ast(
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
    assert kept_py_n == 500, kept_py_n

    # Verify alias_chain untouched (0 items in mix)
    assert all("alias_chain" not in str(x["family_tag"]) for x in broad_items)

    # Verify 0 overlap with synthetic eval (10,880) & X_struct (1,120)
    w_raw_set = set(new_raw)
    assert len(w_raw_set & set(eval_raw)) == 0, "W mix overlaps synthetic eval!"
    assert len(w_raw_set & set(xs_raw)) == 0, "W mix overlaps X_struct!"

    # Rerun Item V's template_and_prompt_disjointness_audit (both original & extended w/ W pools masked!)
    v_disj_base = abv_mod.verify_template_and_prompt_disjointness(v_items, new_raw, new_raw, eval_raw, gtok=gtok)
    assert v_disj_base["all_cells_zero_prompt_overlap"] and v_disj_base["all_cells_zero_canonical_template_overlap"]

    def_re = re.compile(r"(?m)^\s*def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")
    disc_fns: set[str] = set()
    for p in new_raw + eval_raw:
        disc_fns.update(def_re.findall(p))
    ext_canon = _build_extended_canonicalizer(disc_fns)
    w_tmpls_ext = {ext_canon(p) for p in new_raw}
    v_ext_ov: dict[str, int] = {}
    for cn in abv_mod.V_CELL_ORDER:
        sub = [x["raw_prompt"] for x in v_items if x["cell"] == cn]
        ov = sum(ext_canon(p) in w_tmpls_ext for p in sub)
        assert ov == 0, f"Extended canonical template overlap on {cn}: {ov}"
        v_ext_ov[cn] = ov

    # 17:11 PT explicit question-cue phrasing disjointness audit (last line, exact/lower/canonical!)
    w_tkv_cues_raw = {r["raw_prompt"].splitlines()[-1].strip() for r in repl_records if r["family"] in ("lk2", "lk3")}
    w_tkv_cues_can = {ext_canon(r["raw_prompt"].splitlines()[-1]).strip().lower() for r in repl_records if r["family"] in ("lk2", "lk3")}
    assert len(w_tkv_cues_can) == len(W_TKV_CUE_PHRASINGS), w_tkv_cues_can
    v_cue_ov: dict[str, int] = {}
    for cn in abv_mod.V_TKV_4:
        sub_cues_raw = {x["raw_prompt"].splitlines()[-1].strip() for x in v_items if x["cell"] == cn}
        sub_cues_can = {ext_canon(x["raw_prompt"].splitlines()[-1]).strip().lower() for x in v_items if x["cell"] == cn}
        assert len(w_tkv_cues_raw & sub_cues_raw) == 0, (cn, w_tkv_cues_raw & sub_cues_raw)
        assert len(w_tkv_cues_can & sub_cues_can) == 0, (cn, w_tkv_cues_can & sub_cues_can)
        v_cue_ov[cn] = 0
    # Also assert 0 canonical cue overlap vs original BROAD_9600 lk2/lk3 cues
    broad_tkv_cues_can = {
        ext_canon(str(x["prompt"]).splitlines()[-1]).strip().lower()
        for x in broad_items if str(x["family_tag"]).startswith(("lk2_", "lk3_"))
    }
    assert len(w_tkv_cues_can & broad_tkv_cues_can) == 0, w_tkv_cues_can & broad_tkv_cues_can

    # Tokenization boundary check (every replaced item + all 10 digits on every (subtag, form, cue/ret) combo!)
    checked_combos: set[tuple[str, str, str]] = set()
    for rec in repl_records:
        var_tag = str(rec["cue_key"]) if rec["cue_key"] is not None else f"ret_{int(bool(rec['has_return']))}"
        key = (rec["subtag"], rec["form"], var_tag)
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
        if key not in checked_combos:
            checked_combos.add(key)
            for dd in range(10):
                ds = str(dd); dt = d10_tids[dd]
                if rec["form"] == "raw":
                    assert g1_mod.encode_raw(gtok, rp + ds) == g1_mod.encode_raw(gtok, rp) + [dt], (key, ds)
                else:
                    pt = g1_mod.render_primary_text(gtok, rp)
                    assert gtok.encode(pt + ds, add_special_tokens=False) == g1_mod.encode_primary(gtok, rp) + [dt], (key, ds)

    assert len(checked_combos) == 80, f"Expected 8*2*4 + 4*2*2 = 80 boundary combos, got {len(checked_combos)}"
    w_ids_sha = v0935.sha256_id_lists(new_ids)
    w_raw_sha = hashlib.sha256("\x00".join(new_raw).encode("utf-8")).hexdigest()
    audit = {
        "total_items": 9600,
        "kept_original_broad_items": n_kept_exact,
        "replaced_total": 3000,
        "replaced_by_family": {"lk2": 1000, "lk3": 1000, "scope": 1000},
        "form_counts_preserved": {"primary": 4800, "raw": 4800},
        "alias_chain_items_in_mix": 0,
        "overlap_vs_eval_10880": 0,
        "overlap_vs_xstruct_1120": 0,
        "w_ids_sha256": w_ids_sha,
        "w_raw_prompts_sha256": w_raw_sha,
        "lk_n_distinct_formats": len(W_TKV_FORMATS),
        "lk_n_distinct_explicit_cues": len(W_TKV_CUE_PHRASINGS),
        "lk_all_2000_explicit_cue_zero_blank_row": True,
        "lk_cue_phrasing_templates": {ck: tmpl for ck, tmpl in W_TKV_CUE_PHRASINGS},
        "lk_cue_phrasing_counts_total": {ck: int(lk_cue_counts[ck]) for ck, _ in W_TKV_CUE_PHRASINGS},
        "lk_cue_phrasing_counts_by_family": {
            f"{fam}:{ck}": int(lk_fam_cue_counts[(fam, ck)])
            for fam in ("lk2", "lk3") for ck, _ in W_TKV_CUE_PHRASINGS
        },
        "lk_format_x_cue_counts": {
            f"{fmt}:{ck}": int(lk_fmt_cue_counts[(fmt, ck)])
            for fmt in W_TKV_FORMATS for ck, _ in W_TKV_CUE_PHRASINGS
        },
        "lk_format_counts": {f"{fam}:{fmt}": int(cnt) for (fam, fmt), cnt in sorted(lk_fmt_counts.items())},
        "lk_recency_form_counts": {
            f"{fam}:{'r' if is_r else 'nr'}:{fm}": int(cnt) for (fam, is_r, fm), cnt in sorted(lk_rec_counts.items())
        },
        "scope_minimal_pairs_total": 500,
        "scope_inner_outer_by_shape": {
            sh: {"inner": scope_shape_inner[(sh, True)], "outer": scope_shape_inner[(sh, False)], "inner_share": 0.5}
            for sh in W_SCOPE_SHAPES
        },
        "scope_return_line_balance_1711pt": {
            "total_pairs_with_return": 250,
            "total_pairs_without_return": 250,
            "total_items_with_return": {"inner": 250, "outer": 250},
            "total_items_without_return": {"inner": 250, "outer": 250},
            "return_value_ever_queried": False,
            "by_shape": {
                sh: {
                    "with_return_pairs": int(scope_shape_ret_inner[(sh, True, True)]),
                    "without_return_pairs": int(scope_shape_ret_inner[(sh, False, True)]),
                    "with_return_inner": int(scope_shape_ret_inner[(sh, True, True)]),
                    "with_return_outer": int(scope_shape_ret_inner[(sh, True, False)]),
                }
                for sh in W_SCOPE_SHAPES
            },
            "by_mech_pairs": {
                m: {"with_return": int(scope_mech_ret_pairs[(m, True)]), "without_return": int(scope_mech_ret_pairs[(m, False)])}
                for m in ("dict_mut", "global", "list_mut")
            },
        },
        "scope_pair_mechanisms": dict(sorted(scope_mech_counts.items())),
        "scope_all_inner_ne_outer": True,
        "scope_all_1000_exec_verified": True,
        "scope_ast_mechanism_scan": {
            "n_return_stmt_unqueried_trailing": int(ast_totals["n_return_stmt"]),
            "n_bad_return_placement": int(ast_totals["n_bad_return_placement"]),
            "n_nonlocal": int(ast_totals["n_nonlocal"]),
            "n_nested_def": int(ast_totals["n_nested_def"]),
            "n_loop_or_comp": int(ast_totals["n_loop_or_comp"]),
            "n_assigned_call": int(ast_totals["n_assigned_call"]),
            "n_assert_call": int(ast_totals["n_assert_call"]),
            "n_nonbare_call": int(ast_totals["n_nonbare_call"]),
            "n_other_forbidden": int(ast_totals["n_other_forbidden"]),
        },
        "kept_python_scope_ast_scan_500": {
            "n_checked": kept_py_n,
            "n_return_stmt_unqueried_trailing": int(kept_py_scope_ast["n_return_stmt"]),
            "n_forbidden_total": int(sum(v for k, v in kept_py_scope_ast.items() if k != "n_return_stmt")),
        },
        "item_v_disjointness_base": v_disj_base,
        "item_v_disjointness_extended_w_pools_masked": v_ext_ov,
        "item_v_cue_line_disjointness_canonical": v_cue_ov,
        "broad_9600_tkv_cue_line_overlap_canonical": 0,
        "tokenization_boundary_combos_checked": len(checked_combos),
    }
    return new_ids, new_ans, repl_records, audit


def export_w_blind_gold_sample(repl_records: list[dict[str, Any]], blind_path: Path, gold_path: Path) -> None:
    """Export 300 transient items (50 lk2 + 50 lk3 + 200 scope [25 pairs/shape, stratified by has_return]) under /tmp."""
    tmp_root = Path("/tmp").resolve()
    for p in (blind_path.resolve(), gold_path.resolve()):
        assert p.is_relative_to(tmp_root) and "jpl_stepb" not in p.parts and "systemone" not in p.parts and "paper" not in p.parts
        p.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED_W_GOLD_SAMPLE)
    picks: list[dict[str, Any]] = []
    for fam in ("lk2", "lk3"):
        sub = [r for r in repl_records if r["family"] == fam]
        for k in sorted(rng.choice(len(sub), size=50, replace=False).tolist()):
            picks.append(sub[k])
    for si, sh in enumerate(W_SCOPE_SHAPES):
        pids_ret = sorted({int(r["pair_id"]) for r in repl_records if r["family"] == "scope" and r["subtag"] == sh and r["has_return"]})
        pids_no = sorted({int(r["pair_id"]) for r in repl_records if r["family"] == "scope" and r["subtag"] == sh and not r["has_return"]})
        n_rt = 13 if (si % 2 == 0) else 12
        n_no = 25 - n_rt
        chosen = {int(pids_ret[k]) for k in rng.choice(len(pids_ret), size=n_rt, replace=False).tolist()} | {
            int(pids_no[k]) for k in rng.choice(len(pids_no), size=n_no, replace=False).tolist()
        }
        assert len(chosen) == 25
        picks.extend([r for r in repl_records if r["family"] == "scope" and r["pair_id"] in chosen])
    assert len(picks) == 300
    assert sum(1 for r in picks if r["family"] == "scope" and r["has_return"]) == 100
    blind_rows = [
        {"idx": i, "family": r["family"], "subtag": r["subtag"], "raw_prompt": r["raw_prompt"]}
        for i, r in enumerate(picks)
    ]
    gold_rows = [
        {
            "idx": i, "family": r["family"], "subtag": r["subtag"], "cue_key": r["cue_key"],
            "ans_str": r["ans_str"], "comp_str": r["comp_str"],
            "is_recent": r["is_recent"], "is_inner": r["is_inner"], "has_return": r["has_return"],
            "mech": r["mech"], "pair_id": r["pair_id"],
        }
        for i, r in enumerate(picks)
    ]
    blind_path.write_text(json.dumps(blind_rows, allow_nan=False), encoding="utf-8")
    gold_path.write_text(json.dumps(gold_rows, allow_nan=False), encoding="utf-8")
    print(f"EXPORTED transient W blind/gold 300 items (seed={SEED_W_GOLD_SAMPLE}, 100 scope w/ return + 100 w/o) -> {blind_path.name}, {gold_path.name}")


def paired_binary_boot_both(
    base_by_seed: dict[int, np.ndarray],
    edit_by_seed: dict[int, np.ndarray],
    rng_pool: np.random.Generator,
    rng_clust: np.random.Generator,
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    """Exact integer-sum paired binary bootstrap: BOTH pooled 3*n AND item-clustered n, standing >1e-12 rule."""
    n = int(np.asarray(edit_by_seed[101]).size)
    assert n > 0, "paired_binary_boot_both requires n > 0"
    item_net = np.zeros(n, dtype=np.int16)
    pooled_diffs: list[np.ndarray] = []
    per_seed: dict[str, Any] = {}
    bsum_tot = esum_tot = 0
    for s in SEEDS_3:
        b = np.asarray(base_by_seed[s], dtype=np.int64)
        e = np.asarray(edit_by_seed[s], dtype=np.int64)
        assert b.shape == (n,) and e.shape == (n,)
        assert set(np.unique(b)).issubset({0, 1}) and set(np.unique(e)).issubset({0, 1})
        dv = e - b
        item_net += dv.astype(np.int16)
        pooled_diffs.append(dv.astype(np.int8))
        bsum_tot += int(b.sum())
        esum_tot += int(e.sum())
        fx = int(((b == 0) & (e == 1)).sum())
        bk = int(((b == 1) & (e == 0)).sum())
        nd = fx + bk
        per_seed[f"s{s}"] = {
            "base_acc": round(float(b.sum()) / n, 6),
            "edit_acc": round(float(e.sum()) / n, 6),
            "diff": round(float(dv.sum()) / n, 6),
            "fixed_plus": fx, "broken_minus": bk,
            "mcnemar_exact_p": round(float(binomtest(min(fx, bk), nd, 0.5).pvalue), 6) if nd > 0 else 1.0,
        }
    m = 3 * n
    obs = float(int(item_net.sum(dtype=np.int64))) / float(m)
    pd_arr = np.concatenate(pooled_diffs)
    ip = rng_pool.integers(0, m, size=(n_boot, m), dtype=np.int32)
    sp = pd_arr[ip].sum(axis=1, dtype=np.int64)
    lo_p, hi_p = float(np.percentile(sp, 2.5)) / float(m), float(np.percentile(sp, 97.5)) / float(m)
    ic = rng_clust.integers(0, n, size=(n_boot, n), dtype=np.int32)
    sc = item_net[ic].sum(axis=1, dtype=np.int64)
    lo_c, hi_c = float(np.percentile(sc, 2.5)) / float(m), float(np.percentile(sc, 97.5)) / float(m)
    return {
        "n_items": n, "n_pooled_obs": m, "n_boot": n_boot,
        "base_mean": round(bsum_tot / float(m), 6), "base_mean_unrounded": bsum_tot / float(m),
        "edit_mean": round(esum_tot / float(m), 6), "edit_mean_unrounded": esum_tot / float(m),
        "diff_mean": round(obs, 6), "diff_mean_unrounded": obs,
        "pooled_ci95_lo": round(lo_p, 6), "pooled_ci95_hi": round(hi_p, 6),
        "pooled_ci95_lo_unrounded": lo_p, "pooled_ci95_hi_unrounded": hi_p,
        "pooled_excludes_zero": _ci_excludes_zero(lo_p, hi_p),
        "clustered_ci95_lo": round(lo_c, 6), "clustered_ci95_hi": round(hi_c, 6),
        "clustered_ci95_lo_unrounded": lo_c, "clustered_ci95_hi_unrounded": hi_c,
        "clustered_excludes_zero": _ci_excludes_zero(lo_c, hi_c),
        "pooled_vs_clustered_ex0_agree": bool(_ci_excludes_zero(lo_p, hi_p) == _ci_excludes_zero(lo_c, hi_c)),
        "per_seed": per_seed,
    }


def classify_item_w_and_score_referee(
    w_t12_pri: float, u6_t12_pri: float, t12_diff_pool_lo: float, t12_diff_clust_lo: float,
    w_t3_pri: float, u6_t3_pri: float, w_k1_pri: float, u6_k1_pri: float,
    w_s3_pri: float, w_s3_raw: float,
    w_s2g_pri: float, w_s2ng_pri: float,
    w_weak8_pri: float, n_missed_cost_bars: int,
    w_chat50_kl_unrounded: float,
    u6_chat50_kl_unrounded: float = EXPECTED_U6B_CHAT50_KL_UNROUNDED,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Exact controlling 17:11 PT Item W labels & verbatim blind referee scorecard (W-P1..W-P5)."""
    t12_gain_ok = bool(w_t12_pri >= u6_t12_pri + 0.10 - 1e-15)
    t3_ok = bool(w_t3_pri >= u6_t3_pri - 0.03 - 1e-15)
    k1_ok = bool(w_k1_pri >= u6_k1_pri - 0.03 - 1e-15)
    tr_up_pool = bool(t12_gain_ok and t12_diff_pool_lo > CI_ZERO_EPS and t3_ok and k1_ok)
    tr_up_clust = bool(t12_gain_ok and t12_diff_clust_lo > CI_ZERO_EPS and t3_ok and k1_ok)
    # 17:06 PT tightened: S3 >= 0.95 primary AND >= 0.875 raw!
    shortcut_gone = bool(w_s3_pri >= 0.95 - 1e-15 and w_s3_raw >= 0.875 - 1e-15)
    contrast_learned = bool(w_s2g_pri >= 0.95 - 1e-15 and w_s2ng_pri >= 0.70 - 1e-15)
    in_tmpl_kept = bool(w_weak8_pri >= 0.94 - 1e-15 and int(n_missed_cost_bars) == 0)
    kl_ratio_unr = w_chat50_kl_unrounded / u6_chat50_kl_unrounded
    kl_ratio_note = w_chat50_kl_unrounded / EXPECTED_U6B_CHAT50_KL_NOTE
    chat_ok = bool(kl_ratio_unr <= 1.25 + 1e-15)
    chat_ok_note = bool(kl_ratio_note <= 1.25 + 1e-15)

    labels = {
        "W_TRANSFER_UP": tr_up_clust,
        "W_TRANSFER_UP_pooled_ci_companion": tr_up_pool,
        "transfer_up_clust_vs_pool_agree": bool(tr_up_clust == tr_up_pool),
        "W_SHORTCUT_GONE": shortcut_gone,
        "W_SHORTCUT_GONE_components": {"s3_pri_ge_0p95": bool(w_s3_pri >= 0.95 - 1e-15), "s3_raw_ge_0p875": bool(w_s3_raw >= 0.875 - 1e-15)},
        "W_CONTRAST_LEARNED": contrast_learned,
        "W_CONTRAST_LEARNED_components": {"s2_global_pri_ge_0p95": bool(w_s2g_pri >= 0.95 - 1e-15), "s2_no_global_pri_ge_0p70": bool(w_s2ng_pri >= 0.70 - 1e-15)},
        "W_IN_TEMPLATE_KEPT": in_tmpl_kept,
        "W_CHAT_OK": chat_ok,
        "W_CHAT_OK_vs_rounded_4p39e5": chat_ok_note,
        "chat_ok_unrounded_vs_note_agree": bool(chat_ok == chat_ok_note),
        "inputs": {
            "w_t12_pri": round(w_t12_pri, 6), "u6_t12_pri": round(u6_t12_pri, 6),
            "diff_t12_pri": round(w_t12_pri - u6_t12_pri, 6),
            "t12_diff_clust_lo": round(t12_diff_clust_lo, 6), "t12_diff_pool_lo": round(t12_diff_pool_lo, 6),
            "w_t3_pri": round(w_t3_pri, 6), "u6_t3_pri": round(u6_t3_pri, 6),
            "w_k1_pri": round(w_k1_pri, 6), "u6_k1_pri": round(u6_k1_pri, 6),
            "w_s3_pri": round(w_s3_pri, 6), "w_s3_raw": round(w_s3_raw, 6),
            "w_s2_global_pri": round(w_s2g_pri, 6), "w_s2_no_global_pri": round(w_s2ng_pri, 6),
            "w_weak8_pri": round(w_weak8_pri, 6), "n_missed_cost_bars": int(n_missed_cost_bars),
            "w_chat50_kl_unrounded": w_chat50_kl_unrounded,
            "u6_chat50_kl_unrounded": u6_chat50_kl_unrounded,
            "chat50_kl_ratio": round(kl_ratio_unr, 6),
            "chat50_kl_ratio_unrounded": kl_ratio_unr,
        },
    }
    checks_spec = (
        ("W-P1", "low", tr_up_clust),
        ("W-P2", "standard", shortcut_gone),
        ("W-P3", "low", in_tmpl_kept),
        ("W-P4", "low", contrast_learned),
        ("W-P5", "standard", chat_ok),
    )
    hits = sum(int(m) for _, _, m in checks_spec)
    referee = {
        "status": "BLIND_BEFORE_PREREG_AND_RUN",
        "authority": "AUTHOR'S NOTE 2026-12-08 17:11 PT Item W (controlling revision of 17:02 & 17:06 PT)",
        "hits": hits, "scored": 5, "score_str": f"{hits}/5", "overall_match": bool(hits == 5),
        "checks": {
            k: {"verbatim": VERBATIM_REFEREE_W[k], "confidence": conf, "match": m, "status": "HIT" if m else "MISS"}
            for k, conf, m in checks_spec
        },
    }
    return labels, referee


def compute_untouched_table_kv_absent_digit_audit(
    records: list[dict[str, Any]],
    raw_prompts: list[str],
    slice_indices: dict[str, list[int]],
    t1_p0: np.ndarray,
    tid_to_digit: dict[int, str],
) -> dict[str, Any]:
    """Mutually exclusive digit provenance audit on frozen preds_chat_alone_pri.npy (17:11 PT)."""
    def _bd(idxs: list[int], is_tbl: bool) -> dict[str, Any]:
        n = len(idxs)
        assert n > 0
        gold = mid = comp = other_row = not_in_prompt = non_dig = 0
        for gi in idxs:
            r = records[gi]
            rp = raw_prompts[gi]
            ds = tid_to_digit.get(int(t1_p0[gi]))
            b_digs = set(re.findall(r"\b([0-9])\b", rp))
            if is_tbl:
                pipe_lines = [ln.strip() for ln in rp.splitlines() if re.search(r"\|\s*([0-9])\s*$", ln.strip())]
                assert len(pipe_lines) >= 3
                val_digs = {re.search(r"\|\s*([0-9])\s*$", ln).group(1) for ln in pipe_lines}
                assert val_digs == b_digs
            if ds is None: non_dig += 1
            elif ds == str(r["ans_str"]): gold += 1
            elif r["mid_str"] is not None and ds == str(r["mid_str"]): mid += 1
            elif ds == str(r["comp_str"]): comp += 1
            elif ds in b_digs: other_row += 1
            else: not_in_prompt += 1
        assert gold + mid + comp + other_row + not_in_prompt + non_dig == n
        return {
            "n": n,
            "counts": {
                "gold": gold, "mid": mid, "comp": comp,
                "other_row_digit_in_prompt": other_row,
                "digit_not_in_prompt": not_in_prompt,
                "non_digit": non_dig,
            },
            "rates": {
                "gold": round(gold / n, 6), "mid": round(mid / n, 6), "comp": round(comp / n, 6),
                "other_row_digit_in_prompt": round(other_row / n, 6),
                "digit_not_in_prompt": round(not_in_prompt / n, 6),
                "non_digit": round(non_dig / n, 6),
            },
        }

    per_cell = {cn: _bd(list(slice_indices[cn]), cn in TABLE_2_CELLS) for cn in TABLE_2_CELLS + KV_2_CELLS}
    return {
        "source_npy": "preds_chat_alone_pri.npy",
        "source_npy_sha256": EXPECTED_PREDS_CHAT_ALONE_PRI_SHA,
        "per_cell": per_cell,
        "table_rows_2_pooled": _bd(list(slice_indices[TABLE_2_CELLS[0]]) + list(slice_indices[TABLE_2_CELLS[1]]), True),
        "kv_log_2_pooled": _bd(list(slice_indices[KV_2_CELLS[0]]) + list(slice_indices[KV_2_CELLS[1]]), False),
    }


def _build_v_slice_idxs(v_items: list[dict[str, Any]]) -> tuple[dict[str, np.ndarray], list[str], list[str]]:
    """Build and verify non-empty Item V slice index arrays."""
    assert [int(it["idx"]) for it in v_items] == list(range(len(v_items)))
    cix: dict[str, np.ndarray] = {
        cn: np.asarray([it["idx"] for it in v_items if it["cell"] == cn], dtype=np.int64)
        for cn in abv_mod.V_CELL_ORDER
    }
    cix["V:T1_T2_pooled"] = np.concatenate([cix["V:T1_table_near"], cix["V:T2_table_markdown"]])
    cix["V:TKV_4_pooled"] = np.concatenate([cix[c] for c in abv_mod.V_TKV_4])
    cix["V:S2_global"] = np.asarray([it["idx"] for it in v_items if it["cell"] == "V:S2_scope_contrast" and it["subtag"].startswith("global_")], dtype=np.int64)
    cix["V:S2_no_global"] = np.asarray([it["idx"] for it in v_items if it["cell"] == "V:S2_scope_contrast" and it["subtag"].startswith("no_global_")], dtype=np.int64)
    cix["V:S1_nested"] = np.asarray([it["idx"] for it in v_items if it["cell"] == "V:S1_scope_shapes" and it["subtag"].startswith("nested_")], dtype=np.int64)
    cix["V:S1_loop"] = np.asarray([it["idx"] for it in v_items if it["cell"] == "V:S1_scope_shapes" and it["subtag"].startswith("loop_")], dtype=np.int64)
    cix["V:ALL_7_pooled"] = np.arange(len(v_items), dtype=np.int64)
    assert cix["V:T1_T2_pooled"].size == 320 and cix["V:TKV_4_pooled"].size == 640
    assert cix["V:S2_global"].size == 80 and cix["V:S2_no_global"].size == 80
    assert cix["V:S1_nested"].size == 80 and cix["V:S1_loop"].size == 80
    assert cix["V:ALL_7_pooled"].size == 1120
    ref_keys = list(abv_mod.V_CELL_ORDER) + ["V:S2_global", "V:S2_no_global", "V:S1_nested", "V:S1_loop", "V:TKV_4_pooled", "V:ALL_7_pooled"]
    all_keys = list(abv_mod.V_CELL_ORDER) + ["V:T1_T2_pooled", "V:TKV_4_pooled", "V:S2_global", "V:S2_no_global", "V:S1_nested", "V:S1_loop", "V:ALL_7_pooled"]
    return cix, ref_keys, all_keys


def mode_self_test(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    assert REV_E2B_IT == EXPECTED_REV_E2B_IT
    assert sum(EXPECTED_HEAD_DIMS[l] * HIDDEN_SIZE for l, _ in UNION6) == EXPECTED_U6B_PARAMS
    w_seeds = (SEED_W_GEN, SEED_W_BOOT_SYNTH, SEED_W_BOOT_V_POOL, SEED_W_BOOT_V_CLUST, SEED_W_GOLD_SAMPLE)
    assert len(set(w_seeds)) == 5 and min(w_seeds) == 20262880 and max(w_seeds) == 20262884
    pool_info = verify_w_pool_disjointness()
    assert pool_info["overlap_vs_existing_87"] == 0 and pool_info["overlap_vs_item_v_74"] == 0

    # Negative AST mechanism-scanner unit tests (verify forbidden patterns ARE caught!)
    assert scan_scope_mechanisms_ast("x = 1\ndef f():\n    def g():\n        pass\nf()\nassert x == ", None)["n_nested_def"] == 1
    assert scan_scope_mechanisms_ast("x = 1\ndef f():\n    for i in (1,):\n        x = i\nf()\nassert x == ", None)["n_loop_or_comp"] == 1
    assert scan_scope_mechanisms_ast("x = 1\ndef f():\n    nonlocal x\n    x = 2\nf()\nassert x == ", None)["n_nonlocal"] == 1
    assert scan_scope_mechanisms_ast("x = 1\ndef f():\n    return 2\nr = f()\nassert r == ", "x")["n_assigned_call"] == 1
    assert scan_scope_mechanisms_ast("x = 1\ndef f():\n    x = 2\n    return x\nassert f() == ", "x")["n_assert_call"] == 1
    assert scan_scope_mechanisms_ast("x = 1\ndef f():\n    x = 2\n    return x\nf()\nassert x == ", None)["n_bad_return_placement"] == 1
    assert scan_scope_mechanisms_ast("x = 1\ndef f():\n    g = lambda: 2\nf()\nassert x == ", None)["n_other_forbidden"] == 1
    assert scan_scope_mechanisms_ast("x = 1\ndef f():\n    yield 2\nf()\nassert x == ", None)["n_other_forbidden"] == 1
    assert scan_scope_mechanisms_ast("x = 1\ndef f():\n    x = 2\n    return x\n_ = f()\nassert x == ", "x")["n_assigned_call"] == 1
    ok_kept = scan_scope_mechanisms_ast("x = 1\ndef f():\n    x = 2\n    return x\n_ = f()\nassert x == ", "__ANY_TRAILING_VAR__", allow_discard_underscore_call=True)
    assert ok_kept["n_return_stmt"] == 1 and all(v == 0 for k, v in ok_kept.items() if k != "n_return_stmt")
    assert scan_scope_mechanisms_ast("x = 1\ndef f():\n    x = 2\n    return x\n_ = f()\nassert _ == ", "__ANY_TRAILING_VAR__", allow_discard_underscore_call=True)["n_assigned_call"] == 1
    ok_ret = scan_scope_mechanisms_ast("x = 1\ndef f():\n    x = 2\n    return x\nf()\nassert x == ", "x")
    assert ok_ret["n_return_stmt"] == 1 and all(v == 0 for k, v in ok_ret.items() if k != "n_return_stmt")

    # Label, standing >1e-12 CI rule, exact-zero tie boot, & tightened S3 raw >= 0.875 boundary checks
    assert _ci_excludes_zero(-0.05, -1.35e-18) is False and _ci_excludes_zero(-0.05, -1e-12) is False and _ci_excludes_zero(-0.05, -2e-12) is True
    tie_m = {s: np.array([1, 0, 1, 0, 1, 0], dtype=np.int64) for s in SEEDS_3}
    trng = np.random.default_rng(1)
    tie_b = paired_binary_boot_both(tie_m, tie_m, trng, trng, n_boot=200)
    assert tie_b["diff_mean_unrounded"] == 0.0 and not tie_b["pooled_excludes_zero"] and not tie_b["clustered_excludes_zero"]

    lb1, rf1 = classify_item_w_and_score_referee(0.55, 0.432, 0.08, 0.06, 0.79, 0.802, 0.97, 0.985, 0.95, 0.875, 0.95, 0.70, 0.94, 0, 5.49e-5)
    assert all(lb1[k] for k in ("W_TRANSFER_UP", "W_SHORTCUT_GONE", "W_CONTRAST_LEARNED", "W_IN_TEMPLATE_KEPT", "W_CHAT_OK"))
    assert rf1["score_str"] == "5/5"
    lb_s3_raw_fail, _ = classify_item_w_and_score_referee(0.55, 0.432, 0.08, 0.06, 0.79, 0.802, 0.97, 0.985, 0.99, 0.870, 0.95, 0.70, 0.94, 0, 5.49e-5)
    assert not lb_s3_raw_fail["W_SHORTCUT_GONE"]
    lb_t3_fail, _ = classify_item_w_and_score_referee(0.55, 0.432, 0.08, 0.06, 0.77, 0.802, 0.97, 0.985, 0.95, 0.875, 0.95, 0.70, 0.94, 0, 5.49e-5)
    assert not lb_t3_fail["W_TRANSFER_UP"]
    lb_kl_fail, _ = classify_item_w_and_score_referee(0.55, 0.432, 0.08, 0.06, 0.79, 0.802, 0.97, 0.985, 0.95, 0.875, 0.95, 0.70, 0.94, 0, 5.50e-5)
    assert not lb_kl_fail["W_CHAT_OK"]

    # allow_nan=False & privacy firewall self-check
    caught = False
    try:
        json.dumps({"x": float("nan")}, allow_nan=False)
    except ValueError:
        caught = True
    assert caught
    _assert_no_privacy_leak('{"ok": true}', "clean_probe")
    pc = False
    try:
        _assert_no_privacy_leak('{"p": "' + "/".join(("", "home", "alice")) + '"}', "dirty_probe")
    except AssertionError:
        pc = True
    assert pc

    # Full upstream schema/SHA/PSD/.npy validation + BROAD_9600 pre-check + Item W mix build + hold-out guard
    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    v_items = abv_mod.generate_item_v_dataset(abv_mod.SEED_V_GEN, abv_mod.N_PER_CELL)
    assert hashlib.sha256("\x00".join(x["raw_prompt"] for x in v_items).encode("utf-8")).hexdigest() == EXPECTED_V_PROMPTS_SHA
    assert hashlib.sha256("".join(x["ans_str"] for x in v_items).encode("utf-8")).hexdigest() == EXPECTED_V_ANSWERS_SHA
    _build_v_slice_idxs(v_items)

    records, slice_indices, _, _ = g2s1_mod.build_g1_eval_records(gtok)
    eval_raw = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in records]
    ans_arr = np.asarray([int(r["ans_tid"]) for r in records], dtype=np.int64)
    up = validate_upstream_schemas(ans_arr, slice_indices, check_ext_psd=True)
    unt_pri = up["chat_rec"]["forms"]["primary"]
    cb_chk = v0935.evaluate_cost_bars(unt_pri, [unt_pri, unt_pri, unt_pri], [0.0, 0.0, 0.0], float(up["chat_rec"]["wt2_bos_nll"]))
    assert "n_missed_cost_bars" in cb_chk and int(cb_chk["n_missed_cost_bars"]) == 0

    mix = v0935.build_training_mixes(qtok, gtok, eval_raw)
    assert v0935.sha256_id_lists(mix["broad_ids"]) == EXPECTED_BROAD_MIX_SHA
    d10_tids = [int(x) for x in mix["d10_tids"]]
    abv_mod._verify_d10_tids(gtok, d10_tids)
    tid_to_digit = {tid: str(d) for d, tid in enumerate(d10_tids)}

    abs_bd = compute_untouched_table_kv_absent_digit_audit(records, eval_raw, slice_indices, up["t1_p0"], tid_to_digit)
    assert abs_bd["table_rows_2_pooled"]["counts"]["digit_not_in_prompt"] == 289

    prechk = compute_broad_9600_scope_precheck(mix["broad_items"])
    assert prechk["all_scope_unparsed"] == 0 and prechk["total_scope_items"] == 2000

    xs_ids, xs_tags, _ = tb_mod.build_fresh_xstruct_nontest(gtok, set(eval_raw))
    assert len(set(xs_tags)) == 14 and len(xs_ids) == 1120 and v0935.sha256_id_lists(xs_ids) == EXPECTED_XSTRUCT_FULL_SHA
    xs_raw = [gtok.decode(x[1:], skip_special_tokens=False) for x in xs_ids]

    _, _, repl_recs, w_audit = build_item_w_training_mix(
        mix["broad_items"], mix["broad_ids"], [int(x) for x in mix["broad_ans"]],
        d10_tids, gtok, eval_raw, xs_raw, v_items, SEED_W_GEN,
    )
    if args.export_blind_dir:
        bd = Path(args.export_blind_dir)
        export_w_blind_gold_sample(repl_recs, bd / "_transient_w_blind_300.json", bd / "_transient_w_gold_300.json")

    print(
        f"SELF_TEST_OK: Item W v4 (17:11 PT) | w_ids_sha={w_audit['w_ids_sha256'][:12]} | "
        f"precheck py_ret={prechk['python_scope_only']['ends_in_return_inner_var_count']}/1000 "
        f"all_outer={prechk['all_scope_answer_is_outer_count']}/2000 | "
        f"3,000 replaced (8 TKV fmts x 4 explicit cues [500 ea]; 500 scope pairs [250 w/ ret, 250 w/o]), 6,600 kept | "
        f"0 forbidden AST | 1,000/1,000 exec() | 0 prompt/template/cue overlap vs Item V | "
        f"6/6 deltas, 4/4 .npy, 93e324f1 PSD, cost_bars, privacy OK."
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
    out_dir = default_out_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    pool_audit = verify_w_pool_disjointness()
    v_items = abv_mod.generate_item_v_dataset(abv_mod.SEED_V_GEN, abv_mod.N_PER_CELL)
    v_p_sha = hashlib.sha256("\x00".join(x["raw_prompt"] for x in v_items).encode("utf-8")).hexdigest()
    v_a_sha = hashlib.sha256("".join(x["ans_str"] for x in v_items).encode("utf-8")).hexdigest()
    assert v_p_sha == EXPECTED_V_PROMPTS_SHA and v_a_sha == EXPECTED_V_ANSWERS_SHA
    cix, v_ref_keys, skeys = _build_v_slice_idxs(v_items)

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    assert g1_mod.format_spec_hashes() == g2s1_mod.EXPECTED_SPEC_HASHES

    records, slice_indices, all_cls, _ = g2s1_mod.build_g1_eval_records(gtok)
    raw_prompts = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in records]
    pri_ids = [r["ids_pri"] for r in records]
    raw_ids = [r["ids_raw"] for r in records]
    free_ids = [r["ids_fre"] for r in records]
    qn_ids = [s0b_mod.encode_q_near(gtok, rp) for rp in raw_prompts]
    ans_arr = np.asarray([int(r["ans_tid"]) for r in records], dtype=np.int64)
    cmp_arr = np.asarray([int(r["comp_tid"]) for r in records], dtype=np.int64)
    mid_arr = np.asarray([int(r["mid_tid"]) if r["mid_tid"] is not None else -1 for r in records], dtype=np.int64)

    # Validate ALL upstream reports, SHA-256s, 6 Q-row deltas, 4 .npy arrays, K-FAC PSD & nested keys BEFORE GPU load
    up = validate_upstream_schemas(ans_arr, slice_indices, check_ext_psd=True)
    v_rep = up["v_rep"]
    chat_rec = up["chat_rec"]
    t1_p0 = up["t1_p0"]
    u6b_delta_paths = up["u6b_delta_paths"]
    m2_delta_paths = up["m2_delta_paths"]
    u6b_preds_pri = up["u6b_preds_pri"]
    ext_kp = up["ext_kp"]
    kfac_psd = up["kfac_psd"]
    unt_pri = chat_rec["forms"]["primary"]
    u_wt2_bos = float(chat_rec["wt2_bos_nll"])
    u_wt2_raw = float(chat_rec["wt2_raw_nll"])
    del up

    aux = v0935.build_g1h_metas_and_e2_tables(gtok, records, slice_indices, raw_prompts)
    _, base_cls_map = v0935.summarize_g1h_for_preds(t1_p0, slice_indices, aux["g1h_metas"], gtok, None)

    mix = v0935.build_training_mixes(qtok, gtok, raw_prompts)
    assert v0935.sha256_id_lists(mix["broad_ids"]) == EXPECTED_BROAD_MIX_SHA
    d10_tids = [int(x) for x in mix["d10_tids"]]
    abv_mod._verify_d10_tids(gtok, d10_tids)
    d10_set = set(d10_tids)
    tid_to_digit = {tid: str(d) for d, tid in enumerate(d10_tids)}

    absent_digit_audit = compute_untouched_table_kv_absent_digit_audit(records, raw_prompts, slice_indices, t1_p0, tid_to_digit)
    assert absent_digit_audit["table_rows_2_pooled"]["counts"]["digit_not_in_prompt"] == 289
    broad_scope_precheck = compute_broad_9600_scope_precheck(mix["broad_items"])
    print(
        f"[PRE-CHECK BROAD_9600 SCOPE] py_ret_inner={broad_scope_precheck['python_scope_only']['ends_in_return_inner_var_count']}/1000 "
        f"all_ret_inner={broad_scope_precheck['all_scope_ends_in_return_inner_var_count']}/2000 "
        f"all_outer={broad_scope_precheck['all_scope_answer_is_outer_count']}/2000",
        flush=True,
    )

    xs_ids, xs_tags, _ = tb_mod.build_fresh_xstruct_nontest(gtok, set(raw_prompts))
    assert len(set(xs_tags)) == 14 and len(xs_ids) == 1120 and v0935.sha256_id_lists(xs_ids) == EXPECTED_XSTRUCT_FULL_SHA
    xs_raw = [gtok.decode(x[1:], skip_special_tokens=False) for x in xs_ids]

    tr_ids, tr_ans, _repl_recs, w_mix_audit = build_item_w_training_mix(
        mix["broad_items"], mix["broad_ids"], [int(x) for x in mix["broad_ans"]],
        d10_tids, gtok, raw_prompts, xs_raw, v_items, SEED_W_GEN,
    )
    del _repl_recs, mix, xs_ids, xs_tags, xs_raw

    v_pri = [g1_mod.encode_primary(gtok, it["raw_prompt"]) for it in v_items]
    v_raw = [g1_mod.encode_raw(gtok, it["raw_prompt"]) for it in v_items]
    v_ans = np.asarray([d10_tids[int(it["ans_str"])] for it in v_items], dtype=np.int64)
    v_cmp = np.asarray([d10_tids[int(it["comp_str"])] for it in v_items], dtype=np.int64)

    chat50_ids, _ = c50_mod.build_chat50_prompt_ids(gtok)
    chat50_reqs = list(json.loads(v0935.default_chat50_path().read_text(encoding="utf-8"))["requests"])
    dd = gp_mod.default_data_dir()
    _, kl_dv_raw, kl_dv_tpl, _ = old_s2.build_mixed_kl_pool(
        dd / "live_sync_frames_pack.npz", qtok, gtok,
        gp_mod.KL_POOL_TRAIN_N, gp_mod.KL_DEV_N, gp_mod.KL_MAX_LEN,
        gp_mod.SEED_KL_SAMPLE, v0935.SEED_KL_SPLIT, chat50_reqs,
    )
    del qtok

    wt2_lines = json.loads((dd / "wikitext2_raw_test.json").read_text(encoding="utf-8"))
    wt2_all = gtok.encode("\n\n".join(x for x in wt2_lines if str(x).strip()), add_special_tokens=False)
    wt2_raw = [
        wt2_all[i : i + gp_mod.WT2_SEQ_LEN]
        for i in range(0, min(len(wt2_all) - gp_mod.WT2_SEQ_LEN, gp_mod.WT2_MAX_CHUNKS * gp_mod.WT2_SEQ_LEN), gp_mod.WT2_SEQ_LEN)
    ]
    wt2_bos = [[BOS_ID] + ch[:-1] for ch in wt2_raw]

    # Load exact frozen UNION6_BROAD K-FAC (93e324f1...; NO thinking pool!)
    ext_ck = torch.load(ext_kp, map_location="cpu", weights_only=True)
    A_map_cpu = {li: ext_ck["A_all"][str(li)].clone() for li in TOUCHED_LAYERS_TRAIN}
    G_map_cpu = {(l, h): ext_ck["G_all"][f"{l}:{h}"].clone() for l, h in UNION6}
    del ext_ck

    def _sum_st(t1_arr: np.ndarray) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for sn, idxs in slice_indices.items():
            ix = np.asarray(idxs, dtype=np.int64)
            st_ = t1_arr[ix]
            rec: dict[str, Any] = {
                "acc": round(float((st_ == ans_arr[ix]).mean()), 5),
                "said_comp": round(float((st_ == cmp_arr[ix]).mean()), 5),
                "said_other": round(float(((st_ != ans_arr[ix]) & (st_ != cmp_arr[ix])).mean()), 5),
            }
            if records[idxs[0]]["is_digit"]:
                rec["non_digit"] = round(float(np.mean([int(t) not in d10_set for t in st_])), 5)
            if mid_arr[ix][0] >= 0:
                rec["said_mid"] = round(float((st_ == mid_arr[ix]).mean()), 5)
            out[sn] = rec
        for dt in ("s2a", "s3a", "lk2_fresh", "lk3_fresh"):
            ks = [k for k in slice_indices if k.startswith(f"{dt}:")]
            out[f"{dt}:all_1280"] = {k: round(float(np.mean([out[c][k] for c in ks])), 5) for k in ("acc", "said_comp", "said_other")}
        return out

    def _sum_free(replies: list[str]) -> tuple[dict[str, Any], str]:
        hr = hashlib.sha256()
        for rp in replies:
            hr.update(rp.encode("utf-8", errors="replace") + b"\x00")
        out: dict[str, Any] = {}
        for sn, idxs in slice_indices.items():
            n = len(idxs)
            is_d = records[idxs[0]]["is_digit"]
            ca = cc = cm = cn_ = 0
            for i in idxs:
                rr = records[i]
                tg = (
                    g1_mod.score_free_digit(replies[i], rr["ans_str"], rr["comp_str"], rr["mid_str"])
                    if is_d
                    else g1_mod.score_free_word(replies[i], rr["ans_str"], rr["comp_str"], rr["classes_str"])
                )
                if tg == "ans": ca += 1
                elif tg == "comp": cc += 1
                elif tg == "mid": cm += 1
                elif tg in ("no_number", "no_match"): cn_ += 1
            rec: dict[str, Any] = {
                "acc": round(ca / n, 5), "said_comp": round(cc / n, 5),
                "said_other": round((n - ca - cc) / n, 5), "no_parse_rate": round(cn_ / n, 5),
            }
            if records[idxs[0]]["mid_str"] is not None:
                rec["said_mid"] = round(cm / n, 5)
            out[sn] = rec
        for dt in ("s2a", "s3a", "lk2_fresh", "lk3_fresh"):
            ks = [k for k in slice_indices if k.startswith(f"{dt}:")]
            out[f"{dt}:all_1280"] = {k: round(float(np.mean([out[c][k] for c in ks])), 5) for k in ("acc", "said_comp", "said_other", "no_parse_rate")}
        return out, hr.hexdigest()

    # Load SINGLE GPU model (bf16 sdpa, TF32=False)
    print(f"[MODEL] Loading google/gemma-4-E2B-it@{REV_E2B_IT[:12]} (TF32=False)...", flush=True)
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
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, ALL_EVAL_LAYERS)

    dev_ref_raw = old_s2.build_local_dev_ref_cache(lm, W_lm, softcap, kl_dv_raw, PAD_ID, dev, batch_size=4)
    dev_ref_tpl = old_s2.build_local_dev_ref_cache(lm, W_lm, softcap, kl_dv_tpl, PAD_ID, dev, batch_size=4)
    cc_0, ref_chat_cache = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, None)
    assert cc_0["replies_sha256"] == chat_rec["chat_cost_50"]["replies_sha256"]

    # ==== PHASE 1: Train UNION6_VARIED_W s101..s103 + full synthetic eval ====
    recs_100: list[dict[str, Any]] = []
    recs_500: list[dict[str, Any]] = []
    delta_paths_100: dict[int, Path] = {}
    delta_paths_500: dict[int, Path] = {}
    w_preds_pri: dict[int, np.ndarray] = {}
    delta_shas_100: dict[str, str] = {}
    delta_shas_500: dict[str, str] = {}

    for s in SEEDS_3:
        an = f"{GROUP_NAME}_s{s}"
        rng_seed = int(v0935.SEED_TRAIN_BASE_BROAD + s)
        dp100 = out_dir / f"delta_{an}_step100.pt"
        dp500 = out_dir / f"delta_{an}.pt"
        delta_paths_100[s] = dp100
        delta_paths_500[s] = dp500

        print(f"\n=== [TRAIN {an}] VARIED_9600 rng={rng_seed} mu={FROZEN_MU} (K-FAC 93e324f1 unchanged) ===", flush=True)
        tm100, tm500 = fu_mod.train_one_kfac_delta_general(
            an, GROUP_NAME, s, UNION6, EXPECTED_U6B_PARAMS, tr_ids, tr_ans,
            A_map_cpu, G_map_cpu, FROZEN_MU, FROZEN_STEPS, EARLY_STEP,
            lm, W_lm, sc_val, orig_snap, dp100, dp500, rng_seed, dev,
        )
        itm_mod.assert_q_row_only(dp100, UNION6, EXPECTED_U6B_PARAMS)
        itm_mod.assert_q_row_only(dp500, UNION6, EXPECTED_U6B_PARAMS)
        assert torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cudnn.allow_tf32 is False
        delta_shas_100[f"s{s}"] = old_s2.sha256_file(dp100)
        delta_shas_500[f"s{s}"] = old_s2.sha256_file(dp500)

        old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dp100)
        assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(UNION6))["untargeted_q_o_and_donor_k_exact_match"] is True
        t1p_100, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, pri_ids, PAD_ID, all_cls, batch_size=32)
        t1r_100, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, raw_ids, PAD_ID, all_cls, batch_size=32)
        t1q_100, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, qn_ids, PAD_ID, all_cls, batch_size=32)
        wb_100 = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_bos, 64))
        wr_100 = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_raw, 64))
        old_s2.restore_q_weights_any_hd(lm, orig_snap)
        recs_100.append({
            "seed": s, "step": EARLY_STEP, "delta_l2": tm100["delta_l2"],
            "d_wt2_bos_nll": round(wb_100 - u_wt2_bos, 6), "d_wt2_raw_nll": round(wr_100 - u_wt2_raw, 6),
            "forms": {"primary": _sum_st(t1p_100), "raw": _sum_st(t1r_100), "q_near": _sum_st(t1q_100)},
        })

        ai = old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dp500)
        iv = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(UNION6))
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
            at = np.asarray(ed["ans_tids"], dtype=np.int64); ct = np.asarray(ed["comp_tids"], dtype=np.int64)
            e2_r[ek] = {}
            for fm, ik in (("primary", "ids_pri"), ("raw", "ids_raw"), ("q_near", "ids_q_near")):
                t1, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, ed[ik], PAD_ID, d10_tids, batch_size=32)
                e2_r[ek][fm] = {"acc": round(float((t1 == at).mean()), 5), "said_comp": round(float((t1 == ct).mean()), 5), "non_digit": round(float(np.mean([int(x) not in d10_set for x in t1])), 5)}
        w_raw = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_raw, 64))
        w_bos = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_bos, 64))
        dk_r = old_s2.eval_dev_kl_gemma(lm, W_lm, softcap, dev_ref_raw, dev)
        dk_t = old_s2.eval_dev_kl_gemma(lm, W_lm, softcap, dev_ref_tpl, dev)
        cc_r_leg, _ = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, ref_chat_cache)
        g1h_r, _ = v0935.summarize_g1h_for_preds(t1_p, slice_indices, aux["g1h_metas"], gtok, base_cls_map)
        old_s2.restore_q_weights_any_hd(lm, orig_snap)

        w_preds_pri[s] = t1_p.astype(np.int64)
        np.save(out_dir / f"preds_{an}_pri.tmp.npy", t1_p.astype(np.uint32))
        os.replace(out_dir / f"preds_{an}_pri.tmp.npy", out_dir / f"preds_{an}_pri.npy")
        rec500 = {
            "schema_version": EVAL_SCHEMA_VERSION, "arm": an, "group": GROUP_NAME, "seed": s, "step": FROZEN_STEPS,
            "heads": [f"L{l}H{h}" for l, h in UNION6], "delta_l2": tm500["delta_l2"], "delta_sha256": delta_shas_500[f"s{s}"],
            "train_meta": tm500, "apply_info": ai, "invariance": iv,
            "wt2_bos_nll": round(w_bos, 6), "d_wt2_bos_nll": round(w_bos - u_wt2_bos, 6),
            "wt2_raw_nll": round(w_raw, 6), "d_wt2_raw_nll": round(w_raw - u_wt2_raw, 6),
            "dev_kl_raw_bos": round(dk_r, 6), "dev_kl_template": round(dk_t, 6),
            "chat_cost_50": cc_r_leg, "free_replies_sha256": fre_sha, "e2_tables": e2_r, "g1h_primary": g1h_r,
            "forms": {"primary": sc_p, "raw": sc_r, "free": sc_f, "q_near": sc_q},
        }
        _assert_no_privacy_leak(json.dumps(rec500, allow_nan=False), f"eval_{an}")
        old_s2.atomic_write_json(out_dir / f"eval_{an}.json", rec500)
        recs_500.append(rec500)
        a5 = v0935.compute_aggregates(sc_p)
        print(
            f"  [EVAL500 {an}] W8={a5['WEAK_8']:.4f} tbl2={0.5*(sc_p[TABLE_2_CELLS[0]]['acc']+sc_p[TABLE_2_CELLS[1]]['acc']):.4f} "
            f"sV1={sc_p['scope_V1:py_nocmt']['acc']:.4f} acA={sc_p['c2:alias_chain:A']['acc']:.4f} "
            f"acB={sc_p['c2:alias_chain:B']['acc']:.4f} dWTb={w_bos - u_wt2_bos:+.6f} dWTr={w_raw - u_wt2_raw:+.6f}",
            flush=True,
        )

    del dev_ref_raw, dev_ref_tpl, A_map_cpu, G_map_cpu, tr_ids, tr_ans, wt2_bos, wt2_raw, pri_ids, raw_ids, free_ids, qn_ids

    # ==== PHASE 2: Item V eval (primary & raw) on UNTOUCHED, U6B, M2 (exact parity vs d38dfb45!), & VARIED_W ====
    print("\n[PHASE 2] Evaluating all Item V cells (primary & raw) across UNTOUCHED, U6B, M2, & VARIED_W...", flush=True)
    def _eval_v(tag: str) -> dict[str, dict[str, np.ndarray]]:
        rp = abv_mod.eval_fp32_next_token_full(lm, W_lm, sc_val, v_pri, PAD_ID, d10_tids, batch_size=32)
        rr = abv_mod.eval_fp32_next_token_full(lm, W_lm, sc_val, v_raw, PAD_ID, d10_tids, batch_size=32)
        print(
            f"  [ITEM V {tag:22s}] pri_top1={(rp['top1']==v_ans).mean():.4f} (d10={(rp['d10_top1']==v_ans).mean():.4f}) | "
            f"raw_top1={(rr['top1']==v_ans).mean():.4f} (d10={(rr['d10_top1']==v_ans).mean():.4f})",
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

    arms_v: dict[str, dict[int, dict[str, dict[str, np.ndarray]]]] = {GROUP_NAME: {}, "UNION6_BROAD": {}, "M2_SPEC4": {}}
    for arm_nm, heads, pmap in (
        ("UNION6_BROAD", UNION6, u6b_delta_paths),
        ("M2_SPEC4", SPEC4, m2_delta_paths),
        (GROUP_NAME, UNION6, delta_paths_500),
    ):
        for s in SEEDS_3:
            old_s2.apply_gemma_delta_any_hd(lm, orig_snap, pmap[s])
            assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(heads))["untargeted_q_o_and_donor_k_exact_match"] is True
            arms_v[arm_nm][s] = _eval_v(f"{arm_nm}_s{s}")
            old_s2.restore_q_weights_any_hd(lm, orig_snap)

    assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, [])["untargeted_q_o_and_donor_k_exact_match"] is True
    z_post = abv_mod.eval_fp32_next_token_full(lm, W_lm, sc_val, b0_ids, PAD_ID, d10_tids, batch_size=32)
    z_post_diff = float(np.max(np.abs(z_post["d10_probs"] - z_pre["d10_probs"])))
    assert np.array_equal(z_post["top1"], z_pre["top1"]) and z_post_diff == 0.0
    del z_pre, z_post, _eval_v, v_pri, v_raw

    # Cross-check exact <=1e-6 Item V parity on ALL 13 slices x 2 forms (UNTOUCHED, U6B, & M2 incl. per-seed!) vs d38dfb45
    v_ref_iv = v_rep["item_v_oot_weak8"]
    for fm in ("primary", "raw"):
        for sk in v_ref_keys:
            ix = cix[sk]
            obs_u = float((unt_v[fm]["top1"][ix] == v_ans[ix]).mean())
            ref_u = float(v_ref_iv["untouched"][fm][sk]["acc_top1"])
            assert abs(obs_u - ref_u) <= 1e-6, ("ItemV unt parity", fm, sk, obs_u, ref_u)
            for arm_nm in ("UNION6_BROAD", "M2_SPEC4"):
                obs_m = float(np.mean([float((arms_v[arm_nm][s][fm]["top1"][ix] == v_ans[ix]).mean()) for s in SEEDS_3]))
                bp_ref = v_ref_iv["edited_arms"][arm_nm][fm][sk]["top1_boot_pooled"]
                assert abs(obs_m - float(bp_ref["edit_mean_unrounded"])) <= 1e-6, (arm_nm, fm, sk, obs_m)
                for s in SEEDS_3:
                    obs_s = float((arms_v[arm_nm][s][fm]["top1"][ix] == v_ans[ix]).mean())
                    assert abs(obs_s - float(bp_ref["per_seed"][f"s{s}"]["edit_acc"])) <= 1e-6, (arm_nm, s, fm, sk, obs_s)

    # ==== PHASE 3: IEEE fp32 L15-tail chat50 KL + id48 (89851fa protocol) ====
    print("\n[PHASE 3] Evaluating IEEE fp32 L15-tail chat50 KL + id48 (allow_tf32=False)...", flush=True)
    fp32_ctx = c50_mod.build_chat50_fp32_context(
        model, lm, W_lm, sc_val, gtok, chat50_ids, ref_chat_cache,
        TOUCHED_LAYERS_TRAIN, START_LAYER, dev, batch_size=10,
    )
    fp32_meta = dict(fp32_ctx["meta"])
    zc = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, {}, dev, scale=0.0)
    assert zc["mean_kl_first32_full_vocab"] == 0.0 and zc["frac_identical_tok_seq_48"] == 1.0
    du101, _, _ = d0_mod.load_delta_dq(u6b_delta_paths[101])
    u6_chk = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, du101, dev, scale=1.0)
    del du101
    u6_c50_diff = abs(float(u6_chk["mean_kl_first32_full_vocab"]) - EXPECTED_U6B_CHAT50_S101_KL)
    assert u6_c50_diff <= 1e-11, u6_c50_diff

    dw100, _, _ = d0_mod.load_delta_dq(delta_paths_100[101])
    fp32_s101_100 = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, dw100, dev, scale=1.0)
    del dw100
    fp32_500_by_seed: dict[str, Any] = {}
    for s in SEEDS_3:
        dws, _, _ = d0_mod.load_delta_dq(delta_paths_500[s])
        fp32_500_by_seed[f"s{s}"] = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, dws, dev, scale=1.0)
        del dws
    c50_mod.release_chat50_fp32_context(fp32_ctx)
    del fp32_ctx, ref_chat_cache, chat50_ids

    # Unload GPU cleanly (< 128 MB)
    del orig_snap, W_lm, lm_head, _norm, _layers, lm, model, softcap
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    resid_mb = round(torch.cuda.memory_allocated(dev) / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB"

    for s in SEEDS_3:
        assert old_s2.sha256_file(u6b_delta_paths[s]) == EXPECTED_U6B_DELTA_SHAS[s]
        assert old_s2.sha256_file(m2_delta_paths[s]) == EXPECTED_M2_DELTA_SHAS[s]

    # ==== PHASE 4: Summaries, paired bootstraps, labels & referee scorecard ====
    unt_aggs = {fm: v0935.compute_aggregates(chat_rec["forms"][fm]) for fm in ("primary", "q_near", "raw", "free")}
    gs500 = fu_mod.summarize_group_any_n(GROUP_NAME, UNION6, recs_500, unt_aggs, u_wt2_bos, u_wt2_raw)
    gs500["mix"] = "VARIED_9600_ITEM_W"
    gs500["chat_cost_50_legacy_bf16_note"] = "Legacy bf16 chat_cost_50_mean is RETIRED below 1e-3 (89851fa); use chat50_fp32_l15_tail_primary."
    cb500 = v0935.evaluate_cost_bars(
        unt_pri, [r["forms"]["primary"] for r in recs_500], [float(r["d_wt2_bos_nll"]) for r in recs_500], u_wt2_bos,
    )
    cb500["entity_in_box_B_caveat_1624pt"] = "c2:entity_in_box:B (untouched 0.03125) cannot detect damage."

    assert len(v0935.WEAK_8_CELLS) == 8 and all(len(slice_indices[c]) == 160 for c in v0935.WEAK_8_CELLS)
    w8_ix = np.concatenate([np.asarray(slice_indices[c], dtype=np.int64) for c in v0935.WEAK_8_CELLS])
    assert w8_ix.size == 1280
    w_weak8_exact = float(sum(int((w_preds_pri[s][w8_ix] == ans_arr[w8_ix]).sum()) for s in SEEDS_3)) / float(3 * w8_ix.size)
    acb_ix = np.asarray(slice_indices["c2:alias_chain:B"], dtype=np.int64)
    w_acb_exact = float(sum(int((w_preds_pri[s][acb_ix] == ans_arr[acb_ix]).sum()) for s in SEEDS_3)) / float(3 * acb_ix.size)

    # Single explicit logged RNG stream (SEED_W_BOOT_SYNTH) advancing sequentially for pooled & clustered draws
    rng_sy = np.random.default_rng(SEED_W_BOOT_SYNTH)
    synth_vs_unt: dict[str, Any] = {}
    synth_vs_u6b: dict[str, Any] = {}
    for lbl, ix in (
        ("WEAK_8_pooled_1280", w8_ix),
        ("table_rows_2_pooled_320", np.concatenate([np.asarray(slice_indices[c], dtype=np.int64) for c in TABLE_2_CELLS])),
        ("scope_V1:py_nocmt", np.asarray(slice_indices["scope_V1:py_nocmt"], dtype=np.int64)),
        ("c2:alias_chain:A", np.asarray(slice_indices["c2:alias_chain:A"], dtype=np.int64)),
        ("c2:alias_chain:B", acb_ix),
        ("c2:func_arg_binding:A", np.asarray(slice_indices["c2:func_arg_binding:A"], dtype=np.int64)),
        ("c2:func_arg_binding:B", np.asarray(slice_indices["c2:func_arg_binding:B"], dtype=np.int64)),
    ):
        u_ok = (t1_p0[ix] == ans_arr[ix]).astype(np.int64)
        wk = {s: (w_preds_pri[s][ix] == ans_arr[ix]).astype(np.int64) for s in SEEDS_3}
        uk = {s: (u6b_preds_pri[s][ix] == ans_arr[ix]).astype(np.int64) for s in SEEDS_3}
        synth_vs_unt[lbl] = paired_binary_boot_both({s: u_ok for s in SEEDS_3}, wk, rng_sy, rng_sy)
        synth_vs_u6b[lbl] = paired_binary_boot_both(uk, wk, rng_sy, rng_sy)

    ac_7class: dict[str, Any] = {}
    for fm in ("A", "B"):
        cn = f"c2:alias_chain:{fm}"
        ix = np.asarray(slice_indices[cn], dtype=np.int64)
        pm = [s4_mod.parse_alias_chain(raw_prompts[i], fm, str(records[i]["ans_str"]), str(records[i]["comp_str"])) for i in ix]
        ac_7class[cn] = {
            "note_1624pt": "alias_chain:A carries a hint comment." if fm == "A" else "alias_chain:B is the cleanest held-out cell (no hint line, 0.000 8-gram overlap).",
            "untouched": s4_mod.classify_alias_chain_7class(t1_p0[ix], pm, tid_to_digit),
            "pooled": s4_mod.classify_alias_chain_7class(np.concatenate([w_preds_pri[s][ix] for s in SEEDS_3]), pm * 3, tid_to_digit),
        }

    rv_p = np.random.default_rng(SEED_W_BOOT_V_POOL)
    rv_c = np.random.default_rng(SEED_W_BOOT_V_CLUST)
    item_v_paired: dict[str, Any] = {"primary": {}, "raw": {}}
    for fm in ("primary", "raw"):
        for sk in skeys:
            ix = cix[sk]; a_s = v_ans[ix]; c_s = v_cmp[ix]
            u_t1 = {s: (unt_v[fm]["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
            w_t1 = {s: (arms_v[GROUP_NAME][s][fm]["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
            u6_t1 = {s: (arms_v["UNION6_BROAD"][s][fm]["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
            m2_t1 = {s: (arms_v["M2_SPEC4"][s][fm]["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
            u_d10 = {s: (unt_v[fm]["d10_top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
            w_d10 = {s: (arms_v[GROUP_NAME][s][fm]["d10_top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
            u6_d10 = {s: (arms_v["UNION6_BROAD"][s][fm]["d10_top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
            m2_d10 = {s: (arms_v["M2_SPEC4"][s][fm]["d10_top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
            nd_s = [round(float(np.mean([int(x) not in d10_set for x in arms_v[GROUP_NAME][s][fm]["top1"][ix]])), 6) for s in SEEDS_3]
            ms_s = [round(float(arms_v[GROUP_NAME][s][fm]["d10_mass"][ix].mean()), 6) for s in SEEDS_3]
            cmp_s = [float((arms_v[GROUP_NAME][s][fm]["top1"][ix] == c_s).mean()) for s in SEEDS_3]
            item_v_paired[fm][sk] = {
                "n": int(ix.size),
                "w_non_digit_rate_mean": round(float(np.mean(nd_s)), 6),
                "w_non_digit_rate_seeds": nd_s,
                "w_d10_mass_mean": round(float(np.mean(ms_s)), 6),
                "w_said_comp_top1_mean": round(float(np.mean(cmp_s)), 6),
                "top1_w_vs_untouched": paired_binary_boot_both(u_t1, w_t1, rv_p, rv_c),
                "top1_w_vs_union6_broad": paired_binary_boot_both(u6_t1, w_t1, rv_p, rv_c),
                "top1_w_vs_m2_spec4_report_only": paired_binary_boot_both(m2_t1, w_t1, rv_p, rv_c),
                "d10_companion_w_vs_untouched": paired_binary_boot_both(u_d10, w_d10, rv_p, rv_c),
                "d10_companion_w_vs_union6_broad": paired_binary_boot_both(u6_d10, w_d10, rv_p, rv_c),
                "d10_companion_w_vs_m2_spec4_report_only": paired_binary_boot_both(m2_d10, w_d10, rv_p, rv_c),
            }

    fp32_kls = [float(fp32_500_by_seed[f"s{s}"]["mean_kl_first32_full_vocab"]) for s in SEEDS_3]
    fp32_kls_r = [float(fp32_500_by_seed[f"s{s}"]["mean_kl_first32_fp32ref_full_vocab"]) for s in SEEDS_3]
    fp32_id48s = [float(fp32_500_by_seed[f"s{s}"]["frac_identical_tok_seq_48"]) for s in SEEDS_3]
    w_c50_mean = float(np.mean(fp32_kls))

    pv = item_v_paired["primary"]; rv = item_v_paired["raw"]
    t12_cmp = pv["V:T1_T2_pooled"]["top1_w_vs_union6_broad"]
    labels, referee = classify_item_w_and_score_referee(
        w_t12_pri=t12_cmp["edit_mean_unrounded"],
        u6_t12_pri=t12_cmp["base_mean_unrounded"],
        t12_diff_pool_lo=t12_cmp["pooled_ci95_lo_unrounded"],
        t12_diff_clust_lo=t12_cmp["clustered_ci95_lo_unrounded"],
        w_t3_pri=pv["V:T3_table_csv"]["top1_w_vs_union6_broad"]["edit_mean_unrounded"],
        u6_t3_pri=pv["V:T3_table_csv"]["top1_w_vs_union6_broad"]["base_mean_unrounded"],
        w_k1_pri=pv["V:K1_kv_set_log"]["top1_w_vs_union6_broad"]["edit_mean_unrounded"],
        u6_k1_pri=pv["V:K1_kv_set_log"]["top1_w_vs_union6_broad"]["base_mean_unrounded"],
        w_s3_pri=pv["V:S3_scope_return"]["top1_w_vs_untouched"]["edit_mean_unrounded"],
        w_s3_raw=rv["V:S3_scope_return"]["top1_w_vs_untouched"]["edit_mean_unrounded"],
        w_s2g_pri=pv["V:S2_global"]["top1_w_vs_untouched"]["edit_mean_unrounded"],
        w_s2ng_pri=pv["V:S2_no_global"]["top1_w_vs_untouched"]["edit_mean_unrounded"],
        w_weak8_pri=w_weak8_exact,
        n_missed_cost_bars=int(cb500["n_missed_cost_bars"]),
        w_chat50_kl_unrounded=w_c50_mean,
    )

    # Shared-6 cosines vs UNION6_BROAD
    cos_seeds: dict[str, Any] = {}; c_all: list[float] = []
    h_map: dict[str, list[float]] = {f"L{l}H{h}": [] for l, h in UNION6}
    for s in SEEDS_3:
        dw, _, _ = d0_mod.load_delta_dq(delta_paths_500[s])
        du, _, _ = d0_mod.load_delta_dq(u6b_delta_paths[s])
        va_l = []; vb_l = []; ph: dict[str, float] = {}
        for l, h in UNION6:
            a = dw[(l, h)].detach().to(torch.float64).reshape(-1)
            b = du[(l, h)].detach().to(torch.float64).reshape(-1)
            cc = float(torch.dot(a, b).item() / (a.norm().item() * b.norm().item()))
            ph[f"L{l}H{h}"] = round(cc, 6); h_map[f"L{l}H{h}"].append(cc)
            va_l.append(a); vb_l.append(b)
        va, vb = torch.cat(va_l), torch.cat(vb_l)
        cm = float(torch.dot(va, vb).item() / (va.norm().item() * vb.norm().item()))
        c_all.append(cm); cos_seeds[f"s{s}"] = {"combined": round(cm, 6), "per_head": ph}

    s2_contrast_summary = {
        fm: {
            sk: {
                "w_mean": item_v_paired[fm][sk]["top1_w_vs_untouched"]["edit_mean"],
                "diff_vs_untouched": item_v_paired[fm][sk]["top1_w_vs_untouched"]["diff_mean"],
                "clust_ci_vs_unt": [
                    item_v_paired[fm][sk]["top1_w_vs_untouched"]["clustered_ci95_lo"],
                    item_v_paired[fm][sk]["top1_w_vs_untouched"]["clustered_ci95_hi"],
                ],
                "diff_vs_union6_broad": item_v_paired[fm][sk]["top1_w_vs_union6_broad"]["diff_mean"],
                "clust_ci_vs_u6b": [
                    item_v_paired[fm][sk]["top1_w_vs_union6_broad"]["clustered_ci95_lo"],
                    item_v_paired[fm][sk]["top1_w_vs_union6_broad"]["clustered_ci95_hi"],
                ],
                "diff_vs_m2_spec4_report_only": item_v_paired[fm][sk]["top1_w_vs_m2_spec4_report_only"]["diff_mean"],
            }
            for sk in ("V:S2_scope_contrast", "V:S2_no_global", "V:S2_global")
        }
        for fm in ("primary", "raw")
    }
    s1_zero_shot_summary = {
        "report_only_no_label": True,
        "forms": {
            fm: {
                sk: {
                    "w_mean": item_v_paired[fm][sk]["top1_w_vs_untouched"]["edit_mean"],
                    "diff_vs_untouched": item_v_paired[fm][sk]["top1_w_vs_untouched"]["diff_mean"],
                    "clust_ci_vs_unt": [
                        item_v_paired[fm][sk]["top1_w_vs_untouched"]["clustered_ci95_lo"],
                        item_v_paired[fm][sk]["top1_w_vs_untouched"]["clustered_ci95_hi"],
                    ],
                    "diff_vs_union6_broad": item_v_paired[fm][sk]["top1_w_vs_union6_broad"]["diff_mean"],
                    "clust_ci_vs_u6b": [
                        item_v_paired[fm][sk]["top1_w_vs_union6_broad"]["clustered_ci95_lo"],
                        item_v_paired[fm][sk]["top1_w_vs_union6_broad"]["clustered_ci95_hi"],
                    ],
                }
                for sk in ("V:S1_scope_shapes", "V:S1_nested", "V:S1_loop")
            }
            for fm in ("primary", "raw")
        },
    }

    report = {
        "status": "OK",
        "experiment": "item_w_varied_surface_retrain",
        "group_name": GROUP_NAME,
        "authority_ref": "AUTHOR'S NOTE 2026-12-08 17:11 PT (controlling revision of 17:02 & 17:06 PT)",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "open_book_disclaimer": (
            "Exploratory open-book chat-model diagnostic only (0 paper/ diffs; zero raw text stored). "
            "WEAK-8 measures single-pass accuracy on new items of trained task templates; always report alias_chain:B beside it. "
            "fab and eib are trained in BROAD_9600 (not held out); entity_in_box:B (untouched 0.03125) cannot detect damage. "
            "Do not describe the untouched model as unable to look up table values (cite Item V T1/T2); do not attribute the "
            "scope_V2 raw-vs-primary gap to chat post-training or head routing."
        ),
        "zero_text_stored": True,
        "q_row_only_deltas_asserted": True,
        "allow_tf32": False,
        "ci_zero_eps_standing_rule": CI_ZERO_EPS,
        "one_factor_ablation_note": "Reuses exact UNION6_BROAD K-FAC (93e324f1, 14 X_struct cells + fluency; NO thinking pool).",
        "heads": [f"L{l}H{h}" for l, h in UNION6],
        "n_params": EXPECTED_U6B_PARAMS,
        "training_recipe": {
            "mix": "VARIED_9600_ITEM_W",
            "mix_n": 9600,
            "base_mix_sha256": EXPECTED_BROAD_MIX_SHA,
            "w_mix_ids_sha256": w_mix_audit["w_ids_sha256"],
            "mode": "non_thinking_empty_think_block",
            "mu_summed": FROZEN_MU,
            "steps": FROZEN_STEPS,
            "early_step": EARLY_STEP,
            "lr": FROZEN_LR,
            "warmup_steps": FROZEN_WARMUP_STEPS,
            "cosine_min_mult": FROZEN_COSINE_MIN_MULT,
            "seeds": list(SEEDS_3),
            "rng_seeds": [int(v0935.SEED_TRAIN_BASE_BROAD + s) for s in SEEDS_3],
        },
        "seeds": {
            "w_mix_gen": SEED_W_GEN, "w_boot_synth_shared_stream": SEED_W_BOOT_SYNTH,
            "w_boot_v_pooled": SEED_W_BOOT_V_POOL, "w_boot_v_clustered": SEED_W_BOOT_V_CLUST,
            "w_blind_gold_sample_300": SEED_W_GOLD_SAMPLE, "n_boot": N_BOOT,
        },
        "upstream_hashes": {
            "ext_kfac_reused": EXPECTED_EXT_KFAC_SHA,
            "broad_9600_base_ids": EXPECTED_BROAD_MIX_SHA,
            "eval_chat_alone": EXPECTED_EVAL_CHAT_ALONE_SHA,
            "preds_chat_alone_pri_npy": EXPECTED_PREDS_CHAT_ALONE_PRI_SHA,
            "union6_broad_report": EXPECTED_U6B_REP_SHA,
            "m2_spec4_report": EXPECTED_M2_REP_SHA,
            "audit_b_item_v_report": EXPECTED_ITEM_V_REP_SHA,
            "u6b_saved_deltas": {f"s{s}": EXPECTED_U6B_DELTA_SHAS[s] for s in SEEDS_3},
            "u6b_preds_pri_npy": {f"s{s}": EXPECTED_U6B_PREDS_PRI_SHAS[s] for s in SEEDS_3},
            "m2_saved_deltas": {f"s{s}": EXPECTED_M2_DELTA_SHAS[s] for s in SEEDS_3},
        },
        "kfac_psd_audit_reused_93e324f1": kfac_psd,
        "saved_deltas_sha256": {"step500": delta_shas_500, "step100": delta_shas_100},
        "broad_9600_scope_return_and_outer_precheck": broad_scope_precheck,
        "pool_disjointness_audit": pool_audit,
        "training_mix_holdout_guard_audit": w_mix_audit,
        "untouched_table_kv_absent_digit_audit_preds_chat_alone_pri": absent_digit_audit,
        "labels_1711pt": labels,
        "referee_scorecard_1711pt": referee,
        "s2_contrast_summary": s2_contrast_summary,
        "s1_zero_shot_shapes_summary": s1_zero_shot_summary,
        "wt2_baselines": {"with_bos": u_wt2_bos, "without_bos": u_wt2_raw},
        "step_100_summary": {
            "delta_l2_mean": round(float(np.mean([r["delta_l2"] for r in recs_100])), 5),
            "dWT2_with_BOS_mean": round(float(np.mean([r["d_wt2_bos_nll"] for r in recs_100])), 6),
            "dWT2_without_BOS_mean": round(float(np.mean([r["d_wt2_raw_nll"] for r in recs_100])), 6),
            "s101_fp32_chat50_kl": float(fp32_s101_100["mean_kl_first32_full_vocab"]),
            "s101_fp32_id48": float(fp32_s101_100["frac_identical_tok_seq_48"]),
            "primary_WEAK_8_mean": round(float(np.mean([v0935.compute_aggregates(r["forms"]["primary"])["WEAK_8"] for r in recs_100])), 5),
        },
        "step_500_group_summary": gs500,
        "step_500_weak8_primary_unrounded": w_weak8_exact,
        "step_500_cost_bars": cb500,
        "step_500_alias_chain_7class_primary": ac_7class,
        "step_500_paired_boot_vs_untouched": synth_vs_unt,
        "step_500_paired_boot_vs_union6_broad": synth_vs_u6b,
        "shared6_cosines_vs_union6_broad_f64": {
            "mean_combined": round(float(np.mean(c_all)), 6),
            "mean_per_head": {k: round(float(np.mean(v)), 6) for k, v in h_map.items()},
            "per_seed": cos_seeds,
        },
        "item_v_eval_exact_parity_verified_vs_d38dfb45": True,
        "item_v_zero_control_post_diff": z_post_diff,
        "item_v_prompts_sha256": v_p_sha,
        "item_v_answers_sha256": v_a_sha,
        "item_v_paired_results": item_v_paired,
        "chat50_fp32_l15_tail_primary": {
            "protocol": "common L15 IEEE fp32-tail (allow_tf32=False, exact 89851fa protocol)",
            "parity_checks": {"ZERO_CONTROL_kl": 0.0, "ZERO_CONTROL_id48": 1.0, "U6B_s101_abs_diff": float(f"{u6_c50_diff:.3e}")},
            "reference_meta": fp32_meta,
            "step_500_mean_kl_first32_full_vocab": float(f"{w_c50_mean:.8e}"),
            "step_500_mean_kl_unrounded": w_c50_mean,
            "ratio_vs_union6_broad": round(w_c50_mean / EXPECTED_U6B_CHAT50_KL_UNROUNDED, 6),
            "ratio_vs_union6_broad_unrounded": w_c50_mean / EXPECTED_U6B_CHAT50_KL_UNROUNDED,
            "step_500_kl_seeds": fp32_kls,
            "step_500_mean_kl_fp32ref_full_vocab": float(f"{float(np.mean(fp32_kls_r)):.8e}"),
            "step_500_mean_id48_teacher_forced": round(float(np.mean(fp32_id48s)), 5),
            "step_500_id48_seeds": fp32_id48s,
            "step_500_per_seed_full": fp32_500_by_seed,
            "step_100_s101": fp32_s101_100,
        },
        "env": {"python": platform.python_version()},
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": round(time.time() - t0, 2),
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }
    rep_str = json.dumps(report, allow_nan=False)
    _assert_no_privacy_leak(rep_str, "item_w_report")
    old_s2.atomic_write_json(rep_path, report)
    rsha = old_s2.sha256_file(rep_path)
    print(
        f"\n[DONE ITEM W] {rep_path.name} ({rep_path.stat().st_size} B, SHA={rsha}) in {report['elapsed_sec']:.1f}s | "
        f"W8={w_weak8_exact:.4f} acB={w_acb_exact:.4f} miss={cb500['n_missed_cost_bars']} | "
        f"c50={w_c50_mean:.4e} ({w_c50_mean/EXPECTED_U6B_CHAT50_KL_UNROUNDED:.3f}x) | "
        f"T12={t12_cmp['edit_mean']:.4f} (vs U6B {t12_cmp['base_mean']:.4f}) | "
        f"S3 pri={labels['inputs']['w_s3_pri']:.4f} raw={labels['inputs']['w_s3_raw']:.4f} | "
        f"S2g={labels['inputs']['w_s2_global_pri']:.4f} S2ng={labels['inputs']['w_s2_no_global_pri']:.4f} | "
        f"ref={referee['score_str']} | post_vram={resid_mb:.2f} MB",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Item W: varied-surface retrain of UNION6_BROAD.")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--report-path", default=None)
    ap.add_argument("--export-blind-dir", default=None, help="Transient /tmp dir for 300-item W blind gold check (self_test only).")
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test(args)
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
