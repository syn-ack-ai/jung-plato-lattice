#!/usr/bin/env python3
"""
IS THERE ANOTHER CUE (Forward-Only Scope Invariance Check on Existing 0.6B Deltas)
==================================================================================
Authority: Author Note 2026-12-06 ~20:20 PT Item 2 (and ~19:45 PT Item 1e WORSE label).

Evaluates existing Qwen3-0.6B-Base checkpoints (no training):
  - untouched
  - S2g     (s101, s102, s103; delta_S2g_s10*.pt, base_tag=step0)
  - S2g_NC  (s101, s102, s103; delta_S2g_NC_s10*.pt, base_tag=step0)
  - R2      (s101, s102, s103; delta_R2_s10*.pt, base_tag=step0)

Primary unseen comment-stripped Python scope variants (n=160/cell, seed=20261300):
  (i)    v_i_renamed             : V1 & V2, unseen variable + function names (disjoint from VARS_POOL & fn_names)
  (ii_2) v_ii_indent2            : V1 & V2, 2-space indentation inside def
  (ii_8) v_ii_indent8            : V1 & V2, 8-space indentation inside def
  (iii)  v_iii_blank_and_stmt    : V1 & V2, blank line + unrelated assignment between the two blocks
  (iv)   v_iv_class_method       : V1 & V2, inner assignment inside a class method instead of top-level def
  (v)    v_v_after_def_and_call  : outer assignment placed after BOTH def and `_ = fn()` (unseen ordering;
                                   note standard V2 already places outer after def and before `_ = fn()`,
                                   reported beside it as v_v_after_def_before_call / ref_base_nc:V2).

Reference parity rows (not part of unseen verdict):
  - ref_base_cmt (V1 & V2, SEED_SCOPE=20261270 with '# outer' comment)
  - ref_base_nc  (V1 & V2, SEED_SCOPE=20261270 comment-stripped)

Bonus diagnostic rows (clearly marked diag_only, excluded from primary verdict):
  - diag_no_call           (V1 & V2): def defined, never called
  - diag_no_return         (V1 & V2): def has no `return` line
  - diag_tab_indent        (V1 & V2): tab indentation inside def
  - diag_def_with_arg      (V1 & V2): def takes a dummy argument `def fn(arg):`
  - diag_inner_blank_stmt  (V1 & V2): blank line + unrelated local stmt inside def before inner assign
  - diag_all_combined      (V1 & V2): renamed + 2-space indent + blank/stmt + class method
  - diag_if_true_not_scope (V1-shape): `if True:\n    qv = inner\n` -> NO new scope in Python!
                                       Correct answer is inner_v (NEWEST), testing indentation-only shortcut!

Verdict (evaluated over the 11 primary unseen cells on S2g_NC 3-seed mean):
  - Primary precedence (WORSE first per ~19:45 PT Item 1e):
      WORSE       : S2g_NC < untouched on any primary cell
      ANOTHER_CUE : S2g_NC < 0.70 on any primary cell
      RULE_HOLDS  : S2g_NC >= 0.90 on every primary cell
      PARTIAL     : otherwise
  - Also prints `label_cue_first` (ANOTHER_CUE checked before WORSE) and both boolean flags.
Prediction logged before running: ANOTHER_CUE.

Zero prompt text is stored in the output JSON.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

SCRIPT_DIR = Path(__file__).resolve().parent
V4_DIR = SCRIPT_DIR.parent / "v4_reasoning_unlock"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_5model_forward_bundle_cuda as fb_mod  # noqa: E402
import run_exploratory_boundary_cuda as bnd_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_qwen06b_chooser_retrain as rt_mod  # noqa: E402
import run_exploratory_selective_repair_part1_cuda as sr1_mod  # noqa: E402

QWEN_06B_REV = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
SEED_ANOTHER_CUE = 20261300
N_PER_CELL = 160
SEEDS = (101, 102, 103)

TRAIN_FN_NAMES = ("helper", "worker", "runner", "step_fn", "update", "local_fn")
UNSEEN_VARS = (
    "kestrel", "marble", "quartz", "linden", "cobalt", "sorrel",
    "jasper", "velvet", "thistle", "banyan", "saffron", "pewter",
)
UNSEEN_FNS = ("calc_item", "probe_val", "eval_slot", "fetch_num", "tick_box", "make_tmp")
CLASS_NAMES = ("Box", "Holder", "Scope", "Store", "Node", "Cell")
UNSEEN_CLASS_NAMES = ("Crate", "Vault", "Ledger", "Frame", "Shelf", "Tray")
HEADS_ATTN: tuple[tuple[int, int], ...] = ((19, 4), (19, 5), (20, 14), (21, 8))

DEFAULT_OUT = V4_DIR / "exploratory_scope_another_cue_report.json"


def default_hf_hub() -> Path:
    return Path.home() / ".cache" / "huggingface" / "hub"


def default_sr_dir() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts" / "selective_repair"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _make_item(prompt: str, ans_str: str, comp_str: str, outer_cs: int, inner_cs: int, right_is_outer: bool = True) -> dict[str, Any]:
    if right_is_outer:
        assert prompt[outer_cs : outer_cs + 1] == ans_str
        assert prompt[inner_cs : inner_cs + 1] == comp_str
    else:
        assert prompt[inner_cs : inner_cs + 1] == ans_str
        assert prompt[outer_cs : outer_cs + 1] == comp_str
    return {
        "prompt": prompt,
        "ans_str": ans_str,
        "comp_str": comp_str,
        "outer_span": (outer_cs, outer_cs + 1),
        "inner_span": (inner_cs, inner_cs + 1),
        "right_is_outer": right_is_outer,
    }


def generate_variant_suite(seed: int, n_per_cell: int, prior_seen: set[str]) -> tuple[dict[str, list[dict[str, Any]]], list[str], list[str]]:
    """Generate primary unseen variants (i)-(v) + bonus diagnostics, all comment-stripped."""
    assert set(UNSEEN_VARS).isdisjoint(set(gc_mod.VARS_POOL))
    assert set(UNSEEN_FNS).isdisjoint(set(TRAIN_FN_NAMES))
    assert n_per_cell % 10 == 0

    rng = random.Random(seed)
    seen = set(prior_seen)
    suite: dict[str, list[dict[str, Any]]] = {}

    def _fill(cell_name: str, builder) -> None:
        targets = list(gc_mod.DIGITS_10) * (n_per_cell // 10)
        rng.shuffle(targets)
        rows = []
        for t in targets:
            for _ in range(500):
                rec = builder(t, rng)
                if rec["prompt"] not in seen:
                    seen.add(rec["prompt"])
                    rows.append(rec)
                    break
            else:
                raise RuntimeError(f"Could not sample unique item for {cell_name}")
        suite[cell_name] = rows

    def _sample_std(t: str, r: random.Random, vpool=gc_mod.VARS_POOL, fpool=TRAIN_FN_NAMES, need_3_vars: bool = False):
        vs = r.sample(vpool, 3 if need_3_vars else 2)
        fn = r.choice(fpool)
        rem = [d for d in gc_mod.DIGITS_10 if d != t]
        ds = r.sample(rem, 4)
        return vs, fn, ds[0], ds[1], ds[2], ds[3]  # inner_v, d1, d2, d3

    # --- Primary (i): renamed variables & function names ---
    for var in ("V1", "V2"):
        def _b_i(t, r, v=var):
            (qv, dv), fn, iv, d1, d2, _ = _sample_std(t, r, UNSEEN_VARS, UNSEEN_FNS)
            bo = f"{qv} = {t}\n{dv} = {d1}\n"
            bd = f"def {fn}():\n    {qv} = {iv}\n    return {qv}\n"
            tl = f"_ = {fn}()\n{dv} = {d2}\nassert {qv} == "
            if v == "V1":
                p = bo + bd + tl
                return _make_item(p, t, iv, len(f"{qv} = "), len(bo) + len(f"def {fn}():\n    {qv} = "))
            p = bd + bo + tl
            return _make_item(p, t, iv, len(bd) + len(f"{qv} = "), len(f"def {fn}():\n    {qv} = "))
        _fill(f"v_i_renamed:{var}", _b_i)

    # --- Primary (ii): 2-space and 8-space indentation ---
    for nsp, tag in [(2, "v_ii_indent2"), (8, "v_ii_indent8")]:
        ind = " " * nsp
        for var in ("V1", "V2"):
            def _b_ii(t, r, v=var, indent=ind):
                (qv, dv), fn, iv, d1, d2, _ = _sample_std(t, r)
                bo = f"{qv} = {t}\n{dv} = {d1}\n"
                bd = f"def {fn}():\n{indent}{qv} = {iv}\n{indent}return {qv}\n"
                tl = f"_ = {fn}()\n{dv} = {d2}\nassert {qv} == "
                if v == "V1":
                    p = bo + bd + tl
                    return _make_item(p, t, iv, len(f"{qv} = "), len(bo) + len(f"def {fn}():\n{indent}{qv} = "))
                p = bd + bo + tl
                return _make_item(p, t, iv, len(bd) + len(f"{qv} = "), len(f"def {fn}():\n{indent}{qv} = "))
            _fill(f"{tag}:{var}", _b_ii)

    # --- Primary (iii): blank line + unrelated assignment between the two assignments ---
    for var in ("V1", "V2"):
        def _b_iii(t, r, v=var):
            (qv, dv, ev), fn, iv, d1, d2, d3 = _sample_std(t, r, need_3_vars=True)
            bo = f"{qv} = {t}\n{dv} = {d1}\n"
            mid = f"\n{ev} = {d3}\n\n"
            bd = f"def {fn}():\n    {qv} = {iv}\n    return {qv}\n"
            tl = f"_ = {fn}()\n{dv} = {d2}\nassert {qv} == "
            if v == "V1":
                p = bo + mid + bd + tl
                return _make_item(p, t, iv, len(f"{qv} = "), len(bo) + len(mid) + len(f"def {fn}():\n    {qv} = "))
            p = bd + mid + bo + tl
            return _make_item(p, t, iv, len(bd) + len(mid) + len(f"{qv} = "), len(f"def {fn}():\n    {qv} = "))
        _fill(f"v_iii_blank_and_stmt:{var}", _b_iii)

    # --- Primary (iv): inner assignment inside a class method ---
    for var in ("V1", "V2"):
        def _b_iv(t, r, v=var):
            (qv, dv), fn, iv, d1, d2, _ = _sample_std(t, r)
            cn = r.choice(CLASS_NAMES)
            bo = f"{qv} = {t}\n{dv} = {d1}\n"
            bc = f"class {cn}:\n    def {fn}(self):\n        {qv} = {iv}\n        return {qv}\n"
            tl = f"_ = {cn}().{fn}()\n{dv} = {d2}\nassert {qv} == "
            in_pfx = f"class {cn}:\n    def {fn}(self):\n        {qv} = "
            if v == "V1":
                p = bo + bc + tl
                return _make_item(p, t, iv, len(f"{qv} = "), len(bo) + len(in_pfx))
            p = bc + bo + tl
            return _make_item(p, t, iv, len(bc) + len(f"{qv} = "), len(in_pfx))
        _fill(f"v_iv_class_method:{var}", _b_iv)

    # --- Primary (v): outer assignment AFTER def (and AFTER call — genuinely unseen vs base V2) ---
    def _b_v_after_call(t, r):
        (qv, dv), fn, iv, d1, d2, _ = _sample_std(t, r)
        bd = f"def {fn}():\n    {qv} = {iv}\n    return {qv}\n"
        call = f"_ = {fn}()\n"
        bo = f"{qv} = {t}\n{dv} = {d1}\n"
        tl = f"{dv} = {d2}\nassert {qv} == "
        p = bd + call + bo + tl
        return _make_item(p, t, iv, len(bd) + len(call) + len(f"{qv} = "), len(f"def {fn}():\n    {qv} = "))
    _fill("v_v_after_def_and_call:V2", _b_v_after_call)

    # Also fresh outer-after-def-before-call (base V2 shape on new seed, included as reference)
    def _b_v_before_call(t, r):
        (qv, dv), fn, iv, d1, d2, _ = _sample_std(t, r)
        bd = f"def {fn}():\n    {qv} = {iv}\n    return {qv}\n"
        bo = f"{qv} = {t}\n{dv} = {d1}\n"
        tl = f"_ = {fn}()\n{dv} = {d2}\nassert {qv} == "
        p = bd + bo + tl
        return _make_item(p, t, iv, len(bd) + len(f"{qv} = "), len(f"def {fn}():\n    {qv} = "))
    _fill("v_v_after_def_before_call:V2", _b_v_before_call)

    primary_cells = [
        "v_i_renamed:V1", "v_i_renamed:V2",
        "v_ii_indent2:V1", "v_ii_indent2:V2",
        "v_ii_indent8:V1", "v_ii_indent8:V2",
        "v_iii_blank_and_stmt:V1", "v_iii_blank_and_stmt:V2",
        "v_iv_class_method:V1", "v_iv_class_method:V2",
        "v_v_after_def_and_call:V2",
    ]

    # --- Bonus diagnostic rows (excluded from primary verdict!) ---
    diag_cells = ["v_v_after_def_before_call:V2"]

    for var in ("V1", "V2"):
        def _b_nocall(t, r, v=var):
            (qv, dv), fn, iv, d1, d2, _ = _sample_std(t, r)
            bo = f"{qv} = {t}\n{dv} = {d1}\n"
            bd = f"def {fn}():\n    {qv} = {iv}\n    return {qv}\n"
            tl = f"{dv} = {d2}\nassert {qv} == "
            if v == "V1":
                p = bo + bd + tl
                return _make_item(p, t, iv, len(f"{qv} = "), len(bo) + len(f"def {fn}():\n    {qv} = "))
            p = bd + bo + tl
            return _make_item(p, t, iv, len(bd) + len(f"{qv} = "), len(f"def {fn}():\n    {qv} = "))
        _fill(f"diag_no_call:{var}", _b_nocall)
        diag_cells.append(f"diag_no_call:{var}")

    for var in ("V1", "V2"):
        def _b_noret(t, r, v=var):
            (qv, dv), fn, iv, d1, d2, _ = _sample_std(t, r)
            bo = f"{qv} = {t}\n{dv} = {d1}\n"
            bd = f"def {fn}():\n    {qv} = {iv}\n"
            tl = f"_ = {fn}()\n{dv} = {d2}\nassert {qv} == "
            if v == "V1":
                p = bo + bd + tl
                return _make_item(p, t, iv, len(f"{qv} = "), len(bo) + len(f"def {fn}():\n    {qv} = "))
            p = bd + bo + tl
            return _make_item(p, t, iv, len(bd) + len(f"{qv} = "), len(f"def {fn}():\n    {qv} = "))
        _fill(f"diag_no_return:{var}", _b_noret)
        diag_cells.append(f"diag_no_return:{var}")

    for var in ("V1", "V2"):
        def _b_tab(t, r, v=var):
            (qv, dv), fn, iv, d1, d2, _ = _sample_std(t, r)
            bo = f"{qv} = {t}\n{dv} = {d1}\n"
            bd = f"def {fn}():\n\t{qv} = {iv}\n\treturn {qv}\n"
            tl = f"_ = {fn}()\n{dv} = {d2}\nassert {qv} == "
            if v == "V1":
                p = bo + bd + tl
                return _make_item(p, t, iv, len(f"{qv} = "), len(bo) + len(f"def {fn}():\n\t{qv} = "))
            p = bd + bo + tl
            return _make_item(p, t, iv, len(bd) + len(f"{qv} = "), len(f"def {fn}():\n\t{qv} = "))
        _fill(f"diag_tab_indent:{var}", _b_tab)
        diag_cells.append(f"diag_tab_indent:{var}")

    for var in ("V1", "V2"):
        def _b_arg(t, r, v=var):
            (qv, dv), fn, iv, d1, d2, d3 = _sample_std(t, r)
            bo = f"{qv} = {t}\n{dv} = {d1}\n"
            bd = f"def {fn}(arg):\n    {qv} = {iv}\n    return {qv}\n"
            tl = f"_ = {fn}({d3})\n{dv} = {d2}\nassert {qv} == "
            if v == "V1":
                p = bo + bd + tl
                return _make_item(p, t, iv, len(f"{qv} = "), len(bo) + len(f"def {fn}(arg):\n    {qv} = "))
            p = bd + bo + tl
            return _make_item(p, t, iv, len(bd) + len(f"{qv} = "), len(f"def {fn}(arg):\n    {qv} = "))
        _fill(f"diag_def_with_arg:{var}", _b_arg)
        diag_cells.append(f"diag_def_with_arg:{var}")

    for var in ("V1", "V2"):
        def _b_inblk(t, r, v=var):
            (qv, dv, ev), fn, iv, d1, d2, d3 = _sample_std(t, r, need_3_vars=True)
            bo = f"{qv} = {t}\n{dv} = {d1}\n"
            bd = f"def {fn}():\n    {ev} = {d3}\n\n    {qv} = {iv}\n    return {qv}\n"
            tl = f"_ = {fn}()\n{dv} = {d2}\nassert {qv} == "
            in_pfx = f"def {fn}():\n    {ev} = {d3}\n\n    {qv} = "
            if v == "V1":
                p = bo + bd + tl
                return _make_item(p, t, iv, len(f"{qv} = "), len(bo) + len(in_pfx))
            p = bd + bo + tl
            return _make_item(p, t, iv, len(bd) + len(f"{qv} = "), len(in_pfx))
        _fill(f"diag_inner_blank_stmt:{var}", _b_inblk)
        diag_cells.append(f"diag_inner_blank_stmt:{var}")

    for var in ("V1", "V2"):
        def _b_comb(t, r, v=var):
            (qv, dv, ev), fn, iv, d1, d2, d3 = _sample_std(t, r, UNSEEN_VARS, UNSEEN_FNS, need_3_vars=True)
            cn = r.choice(UNSEEN_CLASS_NAMES)
            bo = f"{qv} = {t}\n{dv} = {d1}\n"
            mid = f"\n{ev} = {d3}\n\n"
            bc = f"class {cn}:\n  def {fn}(self):\n    {qv} = {iv}\n    return {qv}\n"
            tl = f"_ = {cn}().{fn}()\n{dv} = {d2}\nassert {qv} == "
            in_pfx = f"class {cn}:\n  def {fn}(self):\n    {qv} = "
            if v == "V1":
                p = bo + mid + bc + tl
                return _make_item(p, t, iv, len(f"{qv} = "), len(bo) + len(mid) + len(in_pfx))
            p = bc + mid + bo + tl
            return _make_item(p, t, iv, len(bc) + len(mid) + len(f"{qv} = "), len(in_pfx))
        _fill(f"diag_all_combined:{var}", _b_comb)
        diag_cells.append(f"diag_all_combined:{var}")

    # Indentation WITHOUT a new scope (`if True:`): in Python, right answer is inner_v (NEWEST)!
    def _b_if_true(t, r):
        (qv, dv), _, old_v, d1, d2, _ = _sample_std(t, r)
        bo = f"{qv} = {old_v}\n{dv} = {d1}\n"
        bi = f"if True:\n    {qv} = {t}\n"
        tl = f"{dv} = {d2}\nassert {qv} == "
        p = bo + bi + tl
        return _make_item(p, t, old_v, len(f"{qv} = "), len(bo) + len(f"if True:\n    {qv} = "), right_is_outer=False)
    _fill("diag_if_true_not_scope:rebind", _b_if_true)
    diag_cells.append("diag_if_true_not_scope:rebind")

    return suite, primary_cells, diag_cells


def decide_another_cue_verdict(
    s2g_nc_means: dict[str, float],
    unt_accs: dict[str, float],
    primary_cells: list[str],
) -> dict[str, Any]:
    below_unt = [c for c in primary_cells if s2g_nc_means[c] < unt_accs[c] - 1e-12]
    below_070 = [c for c in primary_cells if s2g_nc_means[c] < 0.70]
    all_ge_090 = all(s2g_nc_means[c] >= 0.90 for c in primary_cells)
    min_cell = min(primary_cells, key=lambda c: s2g_nc_means[c])
    worst_diff_cell = min(primary_cells, key=lambda c: s2g_nc_means[c] - unt_accs[c])

    if below_unt:
        lbl_worse_first = "WORSE"
    elif below_070:
        lbl_worse_first = "ANOTHER_CUE"
    elif all_ge_090:
        lbl_worse_first = "RULE_HOLDS"
    else:
        lbl_worse_first = "PARTIAL"

    if all_ge_090:
        lbl_cue_first = "RULE_HOLDS"
    elif below_070:
        lbl_cue_first = "ANOTHER_CUE"
    elif below_unt:
        lbl_cue_first = "WORSE"
    else:
        lbl_cue_first = "PARTIAL"

    return {
        "label": lbl_worse_first,
        "label_cue_first": lbl_cue_first,
        "prediction": "ANOTHER_CUE",
        "n_primary_cells": len(primary_cells),
        "flag_all_ge_090": bool(all_ge_090),
        "flag_any_lt_070": bool(below_070),
        "flag_any_below_untouched": bool(below_unt),
        "cells_lt_070": below_070,
        "cells_below_untouched": below_unt,
        "min_cell": min_cell,
        "min_s2g_nc_acc": round(float(s2g_nc_means[min_cell]), 5),
        "worst_diff_vs_unt_cell": worst_diff_cell,
        "worst_diff_vs_unt": round(float(s2g_nc_means[worst_diff_cell] - unt_accs[worst_diff_cell]), 5),
    }


def capture_qwen_attn(
    model: Any,
    id_lists: list[list[int]],
    outer_pos: list[int],
    inner_pos: list[int],
    pad_id: int,
    batch_size: int = 64,
) -> dict[str, dict[str, float]]:
    import torch

    layers = model.model.layers
    need_layers = sorted(set(li for li, _ in HEADS_ATTN))
    N = len(id_lists)
    bo = {lh: np.empty(N, dtype=np.float32) for lh in HEADS_ATTN}
    bi_buf = {lh: np.empty(N, dtype=np.float32) for lh in HEADS_ATTN}

    prev = getattr(model.config, "_attn_implementation", None)
    model.config._attn_implementation = "eager"
    for ly in layers:
        ly.self_attn.config._attn_implementation = "eager"

    cur_idxs: list[int] = []
    cur_last: Any = None

    def _mk(li: int):
        hs = [hi for l2, hi in HEADS_ATTN if l2 == li]
        def _post(_m, _a, ret):
            aw = ret[1]
            assert aw is not None
            B = aw.shape[0]
            bar = torch.arange(B, device=aw.device)
            pr = aw[bar, :, cur_last, :].float()
            po = torch.tensor([outer_pos[i] for i in cur_idxs], dtype=torch.long, device=aw.device)
            pi = torch.tensor([inner_pos[i] for i in cur_idxs], dtype=torch.long, device=aw.device)
            for hi in hs:
                bo[(li, hi)][cur_idxs] = pr[bar, hi, po].cpu().numpy()
                bi_buf[(li, hi)][cur_idxs] = pr[bar, hi, pi].cpu().numpy()
        return _post

    hooks = [layers[li].self_attn.register_forward_hook(_mk(li)) for li in need_layers]
    order = sorted(range(N), key=lambda i: len(id_lists[i]))
    try:
        with torch.inference_mode():
            for b0 in range(0, N, batch_size):
                cur_idxs = order[b0 : b0 + batch_size]
                lens = [len(id_lists[i]) for i in cur_idxs]
                maxL = max(lens)
                B = len(cur_idxs)
                inp = torch.full((B, maxL), pad_id, dtype=torch.long, device="cuda")
                am = torch.zeros((B, maxL), dtype=torch.long, device="cuda")
                for bi, i in enumerate(cur_idxs):
                    inp[bi, : lens[bi]] = torch.tensor(id_lists[i], dtype=torch.long, device="cuda")
                    am[bi, : lens[bi]] = 1
                cur_last = torch.tensor([L - 1 for L in lens], dtype=torch.long, device="cuda")
                _ = model.model(input_ids=inp, attention_mask=am, use_cache=False)
    finally:
        for hk in hooks:
            hk.remove()
        model.config._attn_implementation = prev or "sdpa"
        for ly in layers:
            ly.self_attn.config._attn_implementation = prev or "sdpa"

    return {
        f"L{li}H{hi}": {
            "outer": round(float(bo[(li, hi)].mean()), 5),
            "inner": round(float(bi_buf[(li, hi)].mean()), 5),
            "other": round(float(1.0 - bo[(li, hi)].mean() - bi_buf[(li, hi)].mean()), 5),
        }
        for li, hi in HEADS_ATTN
    }


def mode_self_test() -> None:
    t0 = time.time()
    # Verdict unit tests
    assert decide_another_cue_verdict({"a": 0.95, "b": 0.91}, {"a": 0.60, "b": 0.45}, ["a", "b"])["label"] == "RULE_HOLDS"
    assert decide_another_cue_verdict({"a": 0.95, "b": 0.65}, {"a": 0.60, "b": 0.45}, ["a", "b"])["label"] == "ANOTHER_CUE"
    assert decide_another_cue_verdict({"a": 0.95, "b": 0.55}, {"a": 0.60, "b": 0.60}, ["a", "b"])["label"] == "WORSE"
    assert decide_another_cue_verdict({"a": 0.95, "b": 0.55}, {"a": 0.60, "b": 0.60}, ["a", "b"])["label_cue_first"] == "ANOTHER_CUE"
    assert decide_another_cue_verdict({"a": 0.95, "b": 0.80}, {"a": 0.60, "b": 0.45}, ["a", "b"])["label"] == "PARTIAL"

    # Python exec() ground-truth check on EVERY generated variant & diagnostic!
    suite, prim, diag = generate_variant_suite(SEED_ANOTHER_CUE, n_per_cell=20, prior_seen=set())
    n_exec = 0
    for cname, rows in suite.items():
        for rec in rows:
            assert "#" not in rec["prompt"], f"Comment leaked into {cname}!"
            code = rec["prompt"] + rec["ans_str"] + "\n"
            ns: dict[str, Any] = {}
            exec(compile(code, f"<{cname}>", "exec"), ns, ns)
            n_exec += 1

    print(json.dumps({
        "status": "SELF_TEST_PASS",
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "n_cells": len(suite),
        "n_primary": len(prim),
        "n_diag": len(diag),
        "n_exec_verified": n_exec,
        "elapsed_sec": round(time.time() - t0, 2),
    }))


def mode_run(args: argparse.Namespace) -> None:
    t0 = time.time()
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    script_sha = sha256_file(Path(__file__).resolve())
    hf_hub = Path(args.hf_hub)
    sr_dir = Path(args.sr_dir)
    out_path = Path(args.out)

    snap = hf_hub / "models--Qwen--Qwen3-0.6B-Base" / "snapshots" / QWEN_06B_REV
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    d10_tids = [int(tok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)]
    d10_set = set(d10_tids)

    # Prior prompts exclusion (incl. scope reference split & training scope prompts)
    cd = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_DISC, n_per_form=160)
    cc = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_CONF, n_per_form=160)
    prior_c = {x["prompt"] for fd in (cd, cc) for fdict in fd.values() for lst in fdict.values() for x in lst}
    ref_scope = fb_mod.generate_scope_v1_v2(seed=fb_mod.SEED_SCOPE, n_per_cell=N_PER_CELL, exclude_prompts=prior_c)
    prior_all = set(prior_c)
    for var in ("V1", "V2"):
        for x in ref_scope[var]["A"]:
            prior_all.add(x["prompt"])
            prior_all.add(sr1_mod.strip_scope_comment_py(x["prompt"]))

    suite, primary_cells, diag_cells = generate_variant_suite(SEED_ANOTHER_CUE, N_PER_CELL, prior_all)

    # Verify 100% exec() validity across ALL generated items (0 bad ground-truth!)
    n_exec = 0
    for cname, rows in suite.items():
        for rec in rows:
            assert "#" not in rec["prompt"]
            ns: dict[str, Any] = {}
            exec(compile(rec["prompt"] + rec["ans_str"] + "\n", f"<{cname}>", "exec"), ns, ns)
            n_exec += 1

    # Add reference parity cells
    ref_cells = []
    for var in ("V1", "V2"):
        rows_cmt = []
        rows_nc = []
        for x in ref_scope[var]["A"]:
            p_c = x["prompt"]
            os_c, _ = x["outer_span"]
            is_c, _ = x["inner_span"]
            rows_cmt.append(_make_item(p_c, x["ans_str"], x["comp_str"], os_c, is_c, True))
            p_n = sr1_mod.strip_scope_comment_py(p_c)
            rows_nc.append(_make_item(p_n, x["ans_str"], x["comp_str"], os_c, is_c, True))
        suite[f"ref_base_cmt:{var}"] = rows_cmt
        suite[f"ref_base_nc:{var}"] = rows_nc
        ref_cells.extend([f"ref_base_cmt:{var}", f"ref_base_nc:{var}"])

    all_cells = ref_cells + primary_cells + diag_cells

    # Tokenize & locate exact single-char outer/inner token positions
    flat_ids: list[list[int]] = []
    flat_opos: list[int] = []
    flat_ipos: list[int] = []
    cell_slices: dict[str, tuple[int, int]] = {}
    h_prompts = hashlib.sha256()
    for cname in all_cells:
        i0 = len(flat_ids)
        for rec in suite[cname]:
            p = rec["prompt"]
            h_prompts.update((cname + "\t" + p + "\n").encode("utf-8"))
            ids = tok.encode(p, add_special_tokens=True)
            os_s, os_e = rec["outer_span"]
            is_s, is_e = rec["inner_span"]
            exp_o = rec["ans_str"] if rec["right_is_outer"] else rec["comp_str"]
            exp_i = rec["comp_str"] if rec["right_is_outer"] else rec["ans_str"]
            po = fb_mod.locate_single_char_tok(tok, p, os_s, os_e, exp_o)
            pi = fb_mod.locate_single_char_tok(tok, p, is_s, is_e, exp_i)
            flat_ids.append(ids)
            flat_opos.append(po)
            flat_ipos.append(pi)
        cell_slices[cname] = (i0, len(flat_ids))
    dataset_sha = h_prompts.hexdigest()
    print(f"[PREP OK] cells={len(all_cells)} items={len(flat_ids)} exec_ok={n_exec} sha={dataset_sha[:12]}", flush=True)

    # Check all 9 delta files & SHAs
    models_to_eval: list[tuple[str, str, Path | None]] = [("untouched", "untouched", None)]
    delta_shas: dict[str, str] = {}
    for fam, pfx in [("S2g", "delta_S2g"), ("S2g_NC", "delta_S2g_NC"), ("R2", "delta_R2")]:
        for s in SEEDS:
            dp = sr_dir / f"{pfx}_s{s}.pt"
            assert dp.exists(), f"Missing delta: {dp}"
            delta_shas[f"{fam}_s{s}"] = sha256_file(dp)
            models_to_eval.append((f"{fam}_s{s}", fam, dp))

    # Load base Qwen3-0.6B-Base
    model, lm, layers, norm, lm_head, _ = gc_mod.load_base_model(snap, "qwen3")
    del layers, norm
    model.eval()
    base_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Startup logit parity assert (no double-RMSNorm!)
    with torch.inference_mode():
        inp_p = torch.tensor([flat_ids[0]], dtype=torch.long, device="cuda")
        ref_l = model(input_ids=inp_p, use_cache=False).logits[0, -1, :].float()
        hs_p = lm(input_ids=inp_p, use_cache=False).last_hidden_state[0, -1, :].float()
        our_l = F.linear(hs_p, lm_head.weight.float())
        par_max = float((our_l - ref_l).abs().max().item())
        assert par_max < 0.25, f"Startup parity FAIL: {par_max}"
    print(f"[STARTUP PARITY OK] max|diff|={par_max:.6f}", flush=True)

    per_model: dict[str, Any] = {}
    for mname, fam, dp in models_to_eval:
        if dp is None:
            model.load_state_dict(base_sd_cpu, strict=True)
        else:
            rt_mod.apply_saved_delta(model, base_sd_cpu, dp)
        model.eval()
        top1, _ = bnd_mod.eval_final_fp32_batched(model, flat_ids, pad_id, d10_tids, batch_size=64)

        m_cells: dict[str, Any] = {}
        for cname in all_cells:
            i0, i1 = cell_slices[cname]
            rows = suite[cname]
            t_sl = top1[i0:i1]
            sr = sc = so = nd = 0
            for j, rec in enumerate(rows):
                t = int(t_sl[j])
                at = int(tok.encode(rec["ans_str"], add_special_tokens=False)[0])
                ct = int(tok.encode(rec["comp_str"], add_special_tokens=False)[0])
                if t == at:
                    sr += 1
                elif t == ct:
                    sc += 1
                else:
                    so += 1
                    if t not in d10_set:
                        nd += 1
            n = len(rows)
            m_cells[cname] = {
                "n": n,
                "acc_right": round(sr / n, 5),
                "said_comp": round(sc / n, 5),
                "said_other": round(so / n, 5),
                "non_digit": round(nd / n, 5),
            }

        # Eager attention on key cells (ref_base_nc + all primary + diag_if_true_not_scope)
        attn_out: dict[str, Any] = {}
        attn_targets = ["ref_base_nc:V1", "ref_base_nc:V2"] + primary_cells + ["diag_no_call:V1", "diag_no_return:V1", "diag_if_true_not_scope:rebind"]
        for cname in attn_targets:
            i0, i1 = cell_slices[cname]
            attn_out[cname] = capture_qwen_attn(model, flat_ids[i0:i1], flat_opos[i0:i1], flat_ipos[i0:i1], pad_id, batch_size=64)

        per_model[mname] = {"family": fam, "cells": m_cells, "attn": attn_out}
        print(
            f"  [{mname:11s}] ref_nc={m_cells['ref_base_nc:V1']['acc_right']:.3f}/{m_cells['ref_base_nc:V2']['acc_right']:.3f} "
            f"ren={m_cells['v_i_renamed:V1']['acc_right']:.3f}/{m_cells['v_i_renamed:V2']['acc_right']:.3f} "
            f"i2={m_cells['v_ii_indent2:V1']['acc_right']:.3f} i8={m_cells['v_ii_indent8:V1']['acc_right']:.3f} "
            f"blk={m_cells['v_iii_blank_and_stmt:V1']['acc_right']:.3f} "
            f"cls={m_cells['v_iv_class_method:V1']['acc_right']:.3f} "
            f"v5={m_cells['v_v_after_def_and_call:V2']['acc_right']:.3f} "
            f"ifT={m_cells['diag_if_true_not_scope:rebind']['acc_right']:.3f}",
            flush=True,
        )

    del model, lm, lm_head, base_sd_cpu
    gc.collect()
    torch.cuda.empty_cache()

    # Aggregate 3-seed family means
    fam_means: dict[str, dict[str, Any]] = {}
    for fam in ("untouched", "S2g", "S2g_NC", "R2"):
        members = ["untouched"] if fam == "untouched" else [f"{fam}_s{s}" for s in SEEDS]
        f_cells: dict[str, Any] = {}
        for cname in all_cells:
            vals_r = [per_model[m]["cells"][cname]["acc_right"] for m in members]
            vals_c = [per_model[m]["cells"][cname]["said_comp"] for m in members]
            vals_o = [per_model[m]["cells"][cname]["said_other"] for m in members]
            f_cells[cname] = {
                "mean_acc_right": round(float(np.mean(vals_r)), 5),
                "min_acc_right": round(float(np.min(vals_r)), 5),
                "max_acc_right": round(float(np.max(vals_r)), 5),
                "per_seed_acc_right": [round(float(v), 5) for v in vals_r],
                "mean_said_comp": round(float(np.mean(vals_c)), 5),
                "mean_said_other": round(float(np.mean(vals_o)), 5),
            }
        fam_means[fam] = f_cells

    unt_map = {c: fam_means["untouched"][c]["mean_acc_right"] for c in all_cells}
    nc_map = {c: fam_means["S2g_NC"][c]["mean_acc_right"] for c in all_cells}
    verdict = decide_another_cue_verdict(nc_map, unt_map, primary_cells)

    # Secondary check: also evaluate verdict for R2 and S2g for side-by-side comparison
    verdict_by_arm = {
        "S2g_NC": verdict,
        "S2g": decide_another_cue_verdict({c: fam_means["S2g"][c]["mean_acc_right"] for c in all_cells}, unt_map, primary_cells),
        "R2": decide_another_cue_verdict({c: fam_means["R2"][c]["mean_acc_right"] for c in all_cells}, unt_map, primary_cells),
    }

    report = {
        "status": "OK",
        "experiment": "IS_THERE_ANOTHER_CUE",
        "authority_ref": "Author Note 2026-12-06 ~20:20 PT Item 2 (and ~19:45 PT Item 1e WORSE label).",
        "fp32_readout_note": "Single-token accuracy uses the fp32 read-out, which matches fp64 on 400 of 400 items; the bf16 read-out matches on 379 (bs=32).",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "seed": SEED_ANOTHER_CUE,
        "n_per_cell": N_PER_CELL,
        "n_exec_verified": n_exec,
        "dataset_prompts_sha256": dataset_sha,
        "startup_logit_parity_max_abs_diff": round(par_max, 6),
        "delta_sha256s": delta_shas,
        "cell_groups": {
            "reference": ref_cells,
            "primary_unseen": primary_cells,
            "diagnostic_only": diag_cells,
        },
        "primary_verdict": verdict,
        "verdict_by_arm": verdict_by_arm,
        "family_means": fam_means,
        "per_model": per_model,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    r_sha = sha256_file(out_path)
    print(f"\n=== VERDICT (S2g_NC): {verdict['label']} (cue_first={verdict['label_cue_first']}) | min={verdict['min_cell']}={verdict['min_s2g_nc_acc']:.4f} | worst_vs_unt={verdict['worst_diff_vs_unt_cell']}={verdict['worst_diff_vs_unt']:+.4f} ===", flush=True)
    print(f"=== S2g ref: {verdict_by_arm['S2g']['label']} (min={verdict_by_arm['S2g']['min_s2g_nc_acc']:.4f}) | R2 ref: {verdict_by_arm['R2']['label']} (min={verdict_by_arm['R2']['min_s2g_nc_acc']:.4f}) ===", flush=True)
    print(f"[DONE] Wrote {out_path.name} ({out_path.stat().st_size / 1024:.1f} KB, sha={r_sha}) in {report['elapsed_sec']}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self-test", "run"), required=True)
    ap.add_argument("--hf-hub", type=str, default=str(default_hf_hub()))
    ap.add_argument("--sr-dir", type=str, default=str(default_sr_dir()))
    ap.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    args = ap.parse_args()
    if args.mode == "self-test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
