#!/usr/bin/env python3
"""TRAIN THE DAMPERS — Steps 1, 2 (McDougall a-f), and 3 on Qwen3-0.6B-Base.

Single base-model load (Qwen/Qwen3-0.6B-Base @ da87bfb608c14b7cf20ba1ce41287e8de496c0cd),
emitting THREE separate zero-text JSON reports:
  1. exploratory_damper_dial_report.json (~21:25 PT Step 1: DAMPER DIAL)
     - Scale D={L22H7,L22H8}, D3={L21H10,L22H7,L22H8}, and 2 disjoint matched random
       controls each (excl. L22H7,L22H8,L22H9 and L21H8,L21H10) by
       alpha in {0, 0.5, 1, 1.5, 2, 3} on untouched 0.6B + S2g_NC (3 seeds).
  2. exploratory_damper_copy_suppression_report.json (~20:40 PT Item 1 + ~21:35 PT a-f)
     - Untouched 0.6B forward-only McDougall et al. 2023 (arXiv 2310.04625) battery:
       (a) LOOK, (b) ABSENT [with exact ~20:40 a+b verdict],
       (c) WHAT IT WRITES (OV 10x10 c10 + full-vocab self-rank),
       (d) WHERE IT LOOKS FOLLOWS THE PREDICTION (QK unembed push, exact bisection),
       (e) DOSE (scale choosers {L19H4,L19H5,L20H14,L21H8} by beta in {0,0.5,1,1.5,2}),
       (f) SHARE EXPLAINED (CSPA-style 1 - KL_cspa / KL_meanablate on look-ups+cInc & WT2),
       plus summary label (SAME_MECHANISM / PARTLY / DIFFERENT_MECHANISM).
  3. exploratory_damper_aimed_brake_report.json (~21:25 PT Step 3: AIMED BRAKE CEILING)
     - Exact t_read attention overwrite to 1.0 on (a) wrong, (b) right (look-ups/scope),
       (c) token 0 (parked brake), (d) natural on untouched 0.6B + S2g_NC (3 seeds).

Exploratory, forward-only, zero paper/ edits, zero raw text stored in JSON.
Single-token accuracy uses exact fp32 read-out (matches fp64 on 400/400; bf16 379/400, bs=32).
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
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_5model_forward_bundle_cuda as fb_mod  # noqa: E402
import run_exploratory_boundary_cuda as bnd_mod  # noqa: E402
import run_exploratory_clean_wording_and_hint_cuda as cw_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_qwen06b_chooser_retrain as rt_mod  # noqa: E402
import run_exploratory_selective_repair_part1_cuda as p1_mod  # noqa: E402
import run_exploratory_suppressors_cuda as sup_mod  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REV_Q06 = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
D_HEADS: tuple[tuple[int, int], ...] = ((22, 7), (22, 8))
D3_HEADS: tuple[tuple[int, int], ...] = ((21, 10), (22, 7), (22, 8))
CHOOSER_HEADS: tuple[tuple[int, int], ...] = ((19, 4), (19, 5), (20, 14), (21, 8))
SEEDS_3 = (101, 102, 103)
ALPHAS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
BETAS = (0.0, 0.5, 1.0, 1.5, 2.0)

# Strictly disjoint new seeds (>= 20261312)
SEED_CTRL_L22 = 20261312
SEED_CTRL_L21 = 20261313
SEED_RAND_D_06B = 20261314
SEED_CSPA_WT2 = 20261315

V4_DIR = SCRIPT_DIR.parent / "v4_reasoning_unlock"
OUT_DIAL = V4_DIR / "exploratory_damper_dial_report.json"
OUT_CS = V4_DIR / "exploratory_damper_copy_suppression_report.json"
OUT_BRAKE = V4_DIR / "exploratory_damper_aimed_brake_report.json"

FP32_NOTE = (
    "Single-token accuracy uses the fp32 read-out, which matches fp64 on 400 of 400 items; "
    "the bf16 read-out matches on 379 (bs=32)."
)
SELF_REPAIR_NOTE = (
    "Later heads can compensate (self-repair, McDougall et al. 2023), "
    "so zeroing effects are lower bounds."
)
OPEN_BOOK_NOTE = "OPEN-BOOK SCORES ONLY. Exploratory, zero paper/ edits."

HELD_OUT_FAMS = (
    "dict_lookup",
    "list_indexing",
    "func_arg_binding",
    "var_shadowing",
    "entity_in_box",
    "latest_status",
    "instruction_override",
    "pronoun_reference",
    "alias_chain",
)


def default_hf_hub() -> Path:
    return Path.home() / ".cache" / "huggingface" / "hub"


def default_ckpt_dir() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts" / "selective_repair"


def default_data_dir() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts" / "dreamer_data_backup" / "data"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def fmt_h(hs: tuple[tuple[int, int], ...]) -> list[str]:
    return [f"L{li}H{hi}" for li, hi in hs]


def build_controls() -> dict[str, tuple[tuple[int, int], ...]]:
    """2 disjoint matched random L22 pairs (excl. L22H7,L22H8,L22H9) & L21 heads (excl. L21H8,L21H10)."""
    r22 = random.Random(SEED_CTRL_L22)
    pool22 = [h for h in range(16) if h not in (7, 8, 9)]
    pick22 = r22.sample(pool22, 4)
    ca2 = tuple(sorted([(22, pick22[0]), (22, pick22[1])]))
    cb2 = tuple(sorted([(22, pick22[2]), (22, pick22[3])]))

    r21 = random.Random(SEED_CTRL_L21)
    pool21 = [h for h in range(16) if h not in (8, 10)]
    pick21 = r21.sample(pool21, 2)
    ca3 = ((21, pick21[0]),) + ca2
    cb3 = ((21, pick21[1]),) + cb2
    return {
        "CTRL_D_a": ca2,
        "CTRL_D_b": cb2,
        "CTRL_D3_a": ca3,
        "CTRL_D3_b": cb3,
    }


def decide_dial_verdict(
    pr_by_a: dict[float, float],
    ci_by_a: dict[float, float],
    ctrl_a_pr: dict[float, float],
    ctrl_b_pr: dict[float, float],
    ctrl_a_ci: dict[float, float],
    ctrl_b_ci: dict[float, float],
) -> dict[str, Any]:
    """Registered Step 1 rule (~21:25 PT) on untouched model (explicit WORSE & ceiling note)."""
    alphas = sorted(pr_by_a.keys())
    pr_vals = [pr_by_a[a] for a in alphas]
    ci_vals = [ci_by_a[a] for a in alphas]
    pr_max, pr_min = max(pr_vals), min(pr_vals)
    ci_max, ci_min = max(ci_vals), min(ci_vals)
    pr_span = pr_max - pr_min
    ci_span = ci_max - ci_min

    pr_best_alphas = [a for a in alphas if abs(pr_by_a[a] - pr_max) < 1e-12]
    ci_best_alphas = [a for a in alphas if abs(ci_by_a[a] - ci_max) < 1e-12]

    ctrl_pr_all = list(ctrl_a_pr.values()) + list(ctrl_b_pr.values())
    ctrl_ci_all = list(ctrl_a_ci.values()) + list(ctrl_b_ci.values())
    ctrl_pr_max, ctrl_pr_min = max(ctrl_pr_all), min(ctrl_pr_all)
    ctrl_ci_max, ctrl_ci_min = max(ctrl_ci_all), min(ctrl_ci_all)

    pr_beyond = pr_max > ctrl_pr_max + 1e-12
    ci_beyond = ci_max > ctrl_ci_max + 1e-12
    # Also check whether ci at alpha>=1 stays above controls' alpha=0 or whether ci span exceeds controls
    ci_at_0 = ci_by_a[0.0]
    ci_drop_0_beyond_ctrl = (ci_max - ci_at_0) > max(
        max(ctrl_a_ci.values()) - min(ctrl_a_ci.values()),
        max(ctrl_b_ci.values()) - min(ctrl_b_ci.values()),
    ) + 1e-12

    one_alphas = [a for a in alphas if (pr_max - pr_by_a[a]) <= 0.02 + 1e-12 and (ci_max - ci_by_a[a]) <= 0.02 + 1e-12]
    base_pr, base_ci = pr_by_a[1.0], ci_by_a[1.0]
    any_ceiling = (base_pr >= 0.95) or (base_ci >= 0.95)

    opp_strict = (
        any(a <= 0.5 for a in pr_best_alphas)
        and all(a <= 0.5 for a in pr_best_alphas)
        and any(a >= 1.0 for a in ci_best_alphas)
        and all(a >= 1.0 for a in ci_best_alphas)
        and pr_beyond
        and (ci_beyond or (base_ci == ci_max and ci_drop_0_beyond_ctrl))
    )
    opp_literal_max = (
        all(a <= 0.5 for a in pr_best_alphas)
        and all(a >= 1.0 for a in ci_best_alphas)
        and pr_beyond
        and ci_beyond
    )

    if pr_span < 0.05 - 1e-12 and ci_span < 0.05 - 1e-12:
        lbl = "FLAT"
    elif one_alphas:
        lbl = "ONE_SETTING_FITS"
    elif opp_literal_max:
        lbl = "OPPOSITE_OPTIMA"
    elif all(pr_by_a[a] < base_pr - 0.02 and ci_by_a[a] < base_ci - 0.02 for a in alphas if a != 1.0):
        lbl = "WORSE"
    else:
        lbl = "MIXED"

    # Also report opp_with_ci_drop_note if cInc peaks at alpha=1.0 (tied with ctrl alpha=1.0!)
    return {
        "label": lbl,
        "prediction": "OPPOSITE_OPTIMA",
        "label_if_ci_range_by_span_when_peak_at_1": (
            "OPPOSITE_OPTIMA" if (lbl == "MIXED" and opp_strict) else lbl
        ),
        "base_pr_a1": round(base_pr, 5),
        "base_ci_a1": round(base_ci, 5),
        "any_base_ge_095_ceiling": bool(any_ceiling),
        "pr_max": round(pr_max, 5),
        "pr_min": round(pr_min, 5),
        "pr_span": round(pr_span, 5),
        "pr_best_alphas": pr_best_alphas,
        "ctrl_pr_range": [round(ctrl_pr_min, 5), round(ctrl_pr_max, 5)],
        "pr_max_beyond_ctrl_max": bool(pr_beyond),
        "ci_max": round(ci_max, 5),
        "ci_min": round(ci_min, 5),
        "ci_span": round(ci_span, 5),
        "ci_best_alphas": ci_best_alphas,
        "ctrl_ci_range": [round(ctrl_ci_min, 5), round(ctrl_ci_max, 5)],
        "ci_max_beyond_ctrl_max": bool(ci_beyond),
        "ci_drop_a0_beyond_ctrl_span": bool(ci_drop_0_beyond_ctrl),
        "one_setting_alphas_within_002": one_alphas,
    }


def decide_ab_verdict(
    att_lens_first: float,
    att_other_cand: float,
    n_absent: int,
    absent_c10: float,
    present_c10: float,
) -> dict[str, Any]:
    """Registered ~20:40 PT Item 1 verdict (a+b) + individual pass_a / pass_b booleans."""
    ratio_a = (att_lens_first / att_other_cand) if att_other_cand > 1e-12 else (999.0 if att_lens_first > 0 else 0.0)
    pass_a = bool(att_lens_first >= 2.0 * att_other_cand and att_lens_first > 0.0)
    neg_pres = -present_c10
    neg_abs = -absent_c10
    ratio_b = (neg_abs / neg_pres) if neg_pres > 1e-12 else None
    if n_absent < 40:
        lbl = "UNTESTABLE"
        pass_b = False
    elif neg_pres <= 0.0:
        lbl = "WORSE"
        pass_b = False
    else:
        pass_b = bool(neg_abs < 0.5 * neg_pres)
        if pass_a and pass_b:
            lbl = "COPY_SUPPRESSION"
        elif neg_abs >= 0.8 * neg_pres:
            lbl = "GENERAL_DAMPER"
        else:
            lbl = "MIXED"
    return {
        "label": lbl,
        "prediction": "COPY_SUPPRESSION",
        "pass_a": bool(pass_a),
        "pass_b": bool(pass_b),
        "att_lens_first": round(att_lens_first, 5),
        "att_other_cand": round(att_other_cand, 5),
        "att_ratio_a": round(ratio_a, 4),
        "n_absent": int(n_absent),
        "present_c10": round(present_c10, 5),
        "absent_c10": round(absent_c10, 5),
        "absent_to_present_neg_ratio_b": round(ratio_b, 4) if ratio_b is not None else None,
    }


def decide_cs_summary(passes_ae: dict[str, bool], pass_f: bool) -> dict[str, Any]:
    """Registered ~21:35 PT summary verdict counting a, b, c, d, e + f."""
    keys = ("a", "b", "c", "d", "e")
    n_pass = sum(1 for k in keys if passes_ae[k])
    failed = [k for k in keys if not passes_ae[k]] + ([] if pass_f else ["f"])
    if n_pass >= 4 and pass_f:
        lbl = "SAME_MECHANISM"
    elif n_pass <= 1:
        lbl = "DIFFERENT_MECHANISM"
    else:
        lbl = "PARTLY"
    return {
        "label": lbl,
        "prediction": "SAME_MECHANISM",
        "n_pass_a_to_e": int(n_pass),
        "pass_f": bool(pass_f),
        "passes": {**{k: bool(passes_ae[k]) for k in keys}, "f": bool(pass_f)},
        "failed_parts": failed,
    }


def decide_brake_verdict(
    acc_nat: float,
    acc_wrong_d: float,
    acc_wrong_ca: float,
    acc_wrong_cb: float,
) -> dict[str, Any]:
    """Registered Step 3 rule (~21:25 PT) on untouched s2a:python_assign_nr (incl. WORSE)."""
    d_d = acc_wrong_d - acc_nat
    d_ca = acc_wrong_ca - acc_nat
    d_cb = acc_wrong_cb - acc_nat
    margin_ctrl = d_d - max(d_ca, d_cb)
    if d_d < -0.05 - 1e-12:
        lbl = "WORSE"
    elif d_d >= 0.15 - 1e-12 and margin_ctrl >= 0.15 - 1e-12:
        lbl = "BRAKE_CAN_STEER"
    elif d_d < 0.05 - 1e-12:
        lbl = "BRAKE_TOO_WEAK"
    else:
        lbl = "MIXED"
    return {
        "label": lbl,
        "prediction": "BRAKE_TOO_WEAK",
        "acc_natural": round(acc_nat, 5),
        "acc_wrong_D": round(acc_wrong_d, 5),
        "acc_wrong_CTRL_a": round(acc_wrong_ca, 5),
        "acc_wrong_CTRL_b": round(acc_wrong_cb, 5),
        "d_wrong_D": round(d_d, 5),
        "d_wrong_CTRL_a": round(d_ca, 5),
        "d_wrong_CTRL_b": round(d_cb, 5),
        "d_beyond_max_ctrl": round(margin_ctrl, 5),
    }


def solve_flip_scale_rms(h_vec: Any, u_dir: Any, w_fav: Any, w_unfav: Any, norm_w: Any, eps: float) -> float:
    """Exact 1D bisection for smallest s > 0 so rmsnorm(h + s*u) . (w_unfav - w_fav) == -gap(0)."""
    import torch

    dw = (w_unfav - w_fav) * norm_w

    def _gap(s: float) -> float:
        x = h_vec + s * u_dir
        inv_r = torch.rsqrt(x.pow(2).mean() + eps)
        return float((x * inv_r * dw).sum().item())

    g0 = _gap(0.0)
    if g0 >= 0.0:
        return 0.0
    target = -g0
    lo, hi = 0.0, 1.0
    for _ in range(25):
        if _gap(hi) >= target or hi > 1e5:
            break
        hi *= 2.0
    if _gap(hi) < target:
        return hi
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        if _gap(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def make_right_padded(batch_ids: list[list[int]], pad_id: int, device: Any) -> tuple[Any, Any, Any]:
    import torch

    bs = len(batch_ids)
    ml = max(len(x) for x in batch_ids)
    inp = torch.full((bs, ml), pad_id, dtype=torch.long, device=device)
    am = torch.zeros((bs, ml), dtype=torch.long, device=device)
    last = torch.empty(bs, dtype=torch.long, device=device)
    for i, seq in enumerate(batch_ids):
        n = len(seq)
        inp[i, :n] = torch.tensor(seq, dtype=torch.long, device=device)
        am[i, :n] = 1
        last[i] = n - 1
    return inp, am, last


def set_qwen_attn_impl(model: Any, impl: str) -> str:
    prev = str(getattr(model.config, "_attn_implementation", "sdpa"))
    model.config._attn_implementation = impl
    lm = getattr(model, "model", model)
    if hasattr(lm, "config"):
        lm.config._attn_implementation = impl
    for lay in lm.layers:
        if hasattr(lay, "self_attn") and hasattr(lay.self_attn, "config"):
            lay.self_attn.config._attn_implementation = impl
    return prev


def mode_self_test() -> None:
    t0 = time.time()
    ct = build_controls()
    s_a, s_b = set(ct["CTRL_D_a"]), set(ct["CTRL_D_b"])
    assert len(s_a) == 2 and len(s_b) == 2 and s_a.isdisjoint(s_b)
    for li, hi in s_a | s_b:
        assert li == 22 and hi not in (7, 8, 9)
    assert ct["CTRL_D3_a"][0] != ct["CTRL_D3_b"][0]
    assert ct["CTRL_D3_a"][0][1] not in (8, 10) and ct["CTRL_D3_b"][0][1] not in (8, 10)

    # Dial tests
    c0 = {a: 0.60 for a in ALPHAS}
    c1 = {a: 0.80 for a in ALPHAS}
    assert decide_dial_verdict(
        {0.0: 0.80, 0.5: 0.72, 1.0: 0.60, 1.5: 0.50, 2.0: 0.42, 3.0: 0.30},
        {0.0: 0.50, 0.5: 0.70, 1.0: 0.80, 1.5: 0.85, 2.0: 0.82, 3.0: 0.75},
        c0, c0, c1, c1,
    )["label"] == "OPPOSITE_OPTIMA"
    assert decide_dial_verdict(
        {a: 0.60 for a in ALPHAS}, {a: 0.80 for a in ALPHAS}, c0, c0, c1, c1
    )["label"] == "FLAT"
    assert decide_dial_verdict(
        {0.0: 0.50, 0.5: 0.60, 1.0: 0.80, 1.5: 0.70, 2.0: 0.60, 3.0: 0.40},
        {0.0: 0.50, 0.5: 0.65, 1.0: 0.85, 1.5: 0.75, 2.0: 0.60, 3.0: 0.40},
        c0, c0, c1, c1,
    )["label"] == "ONE_SETTING_FITS"

    # a+b & summary tests
    assert decide_ab_verdict(0.40, 0.15, 60, -0.05, -0.40)["label"] == "COPY_SUPPRESSION"
    assert decide_ab_verdict(0.40, 0.15, 60, -0.35, -0.40)["label"] == "GENERAL_DAMPER"
    assert decide_ab_verdict(0.40, 0.15, 25, -0.05, -0.40)["label"] == "UNTESTABLE"
    assert decide_ab_verdict(0.40, 0.15, 60, -0.05, +0.10)["label"] == "WORSE"
    assert decide_cs_summary({"a": True, "b": True, "c": True, "d": True, "e": False}, True)["label"] == "SAME_MECHANISM"
    assert decide_cs_summary({"a": True, "b": True, "c": True, "d": True, "e": True}, False)["label"] == "PARTLY"
    assert decide_cs_summary({"a": True, "b": False, "c": False, "d": False, "e": False}, False)["label"] == "DIFFERENT_MECHANISM"

    # Brake tests
    assert decide_brake_verdict(0.10, 0.30, 0.12, 0.11)["label"] == "BRAKE_CAN_STEER"
    assert decide_brake_verdict(0.10, 0.12, 0.10, 0.11)["label"] == "BRAKE_TOO_WEAK"
    assert decide_brake_verdict(0.10, 0.02, 0.10, 0.10)["label"] == "WORSE"
    assert decide_brake_verdict(0.10, 0.20, 0.10, 0.10)["label"] == "MIXED"

    out = {
        "status": "SELF_TEST_PASS",
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "controls": {k: fmt_h(v) for k, v in ct.items()},
        "elapsed_sec": round(time.time() - t0, 3),
    }
    print(json.dumps(out))


def build_datasets(tok: Any, d10_tids: list[int]) -> tuple[list[dict[str, Any]], dict[str, list[int]], list[dict[str, Any]]]:
    """Build exact unified eval pack for Steps 1, 2, 3 (zero text saved to JSON)."""
    _, ev = p1_mod.collect_all_eval_prompts()
    s2a = gc_mod.ch_mod.generate_lookup_dataset(seed=gc_mod.SEED_SCREEN_2A, n_per_cell=160)
    s3a = gc_mod.pa_mod.generate_three_assign_dataset(seed=gc_mod.SEED_SCREEN_3A, n_per_cell=160)
    d10_set = set(d10_tids)

    items: list[dict[str, Any]] = []
    slices: dict[str, list[int]] = {}

    def _add(sl_list: list[str], rec: dict[str, Any]) -> None:
        idx = len(items)
        items.append(rec)
        for sn in sl_list:
            slices.setdefault(sn, []).append(idx)

    # 1. s2a not_recent (py_nr, pr_nr)
    for lay, tag in (("python_assign", "py_nr"), ("prose_ledger", "pr_nr")):
        for x in s2a:
            if x["layout"] == lay and not x["is_recent"]:
                p = x["prompt"]
                ids = tok.encode(p, add_special_tokens=True)
                sn = x["spans"][x["k_ans"]]
                sf = x["spans"][x["stale_stmt_idxs"][0]]
                pn = sup_mod.locate_span_tok(tok, p, sn["val_s"], sn["val_e"], True)
                pf = sup_mod.locate_span_tok(tok, p, sf["val_s"], sf["val_e"], True)
                an, af = int(x["ans_val"]), int(x["stale_vals"][0])
                assert ids[pn] == d10_tids[an] and ids[pf] == d10_tids[af]
                _add([f"s2a:{tag}"], {
                    "ids": ids, "ans_tid": d10_tids[an], "comp_tid": d10_tids[af], "mid_tid": -1,
                    "is_digit_cell": True, "pos_right": pn, "pos_wrong": pf,
                    "val_right": an, "val_wrong": af, "present_digits": sorted(set(int(v) for v in x["all_vals"])),
                    "prompt_chars_digits": sorted({int(c) for c in p if c.isdigit()}),
                })

    # 2. s3a not_recent (py_nr, pr_nr)
    for lay, tag in (("python_assign", "py_nr"), ("prose_ledger", "pr_nr")):
        for x in s3a:
            if x["layout"] == lay and not x["is_recent"]:
                p = x["prompt"]
                ids = tok.encode(p, add_special_tokens=True)
                sn = x["spans"][x["k_ans"]]
                sf = x["spans"][x["k_first"]]
                pn = sup_mod.locate_span_tok(tok, p, sn["val_s"], sn["val_e"], True)
                pf = sup_mod.locate_span_tok(tok, p, sf["val_s"], sf["val_e"], True)
                an, af, am = int(x["ans_val"]), int(x["val_first"]), int(x["val_mid"])
                assert ids[pn] == d10_tids[an] and ids[pf] == d10_tids[af]
                _add([f"s3a:{tag}"], {
                    "ids": ids, "ans_tid": d10_tids[an], "comp_tid": d10_tids[af], "mid_tid": d10_tids[am],
                    "is_digit_cell": True, "pos_right": pn, "pos_wrong": pf,
                    "val_right": an, "val_wrong": af, "present_digits": sorted(set(int(v) for v in x["all_vals"])),
                    "prompt_chars_digits": sorted({int(c) for c in p if c.isdigit()}),
                })

    # 3. lk2_fresh (all 4 layouts x recent/not_recent = 1280)
    for x in ev["lk2_fresh"]:
        p = x["prompt"]
        ids = tok.encode(p, add_special_tokens=True)
        sn = x["spans"][x["k_ans"]]
        sf = x["spans"][x["stale_stmt_idxs"][0]]
        pn = sup_mod.locate_span_tok(tok, p, sn["val_s"], sn["val_e"], True)
        pf = sup_mod.locate_span_tok(tok, p, sf["val_s"], sf["val_e"], True)
        an, af = int(x["ans_val"]), int(x["stale_vals"][0])
        assert ids[pn] == d10_tids[an] and ids[pf] == d10_tids[af]
        rec_s = "recent" if x["is_recent"] else "not_recent"
        lay = x["layout"]
        _add([f"lk2_fresh:{lay}:{rec_s}", f"lk2_fresh:{lay}", "lk2_fresh:all"], {
            "ids": ids, "ans_tid": d10_tids[an], "comp_tid": d10_tids[af], "mid_tid": -1,
            "is_digit_cell": True, "pos_right": pn, "pos_wrong": pf,
            "val_right": an, "val_wrong": af,
        })

    # 4. compute_inc A3, A2, B (c2, 160 each)
    for fm, src_fm, xform in (
        ("A3", "A", cw_mod.to_form_a3),
        ("A2", "A", cw_mod.to_form_a2),
        ("B", "B", lambda s: s),
    ):
        for x in ev["c2"]["compute_inc"][src_fm]:
            p = xform(x["prompt"])
            ids = tok.encode(p, add_special_tokens=True)
            an, aw = int(x["ans_str"]), int(x["comp_str"])
            at, wt = d10_tids[an], d10_tids[aw]
            # starting value position (first match of init_x token in prompt)
            p_ix = next((k for k, t in enumerate(ids) if t == wt), -1)
            assert p_ix >= 0, f"init_x not found in cInc {fm}"
            _add([f"cinc:{fm}"], {
                "ids": ids, "ans_tid": at, "comp_tid": wt, "mid_tid": -1,
                "is_digit_cell": True, "pos_right": -1, "pos_wrong": p_ix,
                "val_right": an, "val_wrong": aw,
                "prompt_chars_digits": sorted({int(c) for c in p if c.isdigit()}),
                "prompt_tids_digits": sorted({d for d in range(10) if d10_tids[d] in ids}),
            })

    # 5. scope V1/V2 comment-free (primary) + commented + prose
    for v in ("V1", "V2"):
        for x in ev["scope_eval"][v]["A"]:
            p_c = x["prompt"]
            an, aw = int(x["ans_str"]), int(x["comp_str"])
            at, wt = d10_tids[an], d10_tids[aw]
            ids_c = tok.encode(p_c, add_special_tokens=True)
            pr_c = sup_mod.locate_span_tok(tok, p_c, x["outer_span"][0], x["outer_span"][1], True)
            pw_c = sup_mod.locate_span_tok(tok, p_c, x["inner_span"][0], x["inner_span"][1], True)
            _add([f"scope:{v}:py_cmt"], {
                "ids": ids_c, "ans_tid": at, "comp_tid": wt, "mid_tid": -1,
                "is_digit_cell": True, "pos_right": pr_c, "pos_wrong": pw_c,
                "val_right": an, "val_wrong": aw,
            })
            p_nc = p1_mod.strip_scope_comment_py(p_c)
            ids_nc = tok.encode(p_nc, add_special_tokens=True)
            pr_nc = next((k for k, t in enumerate(ids_nc) if t == at), -1)
            pw_nc = next((k for k, t in enumerate(ids_nc) if t == wt), -1)
            assert pr_nc >= 0 and pw_nc >= 0
            _add([f"scope:{v}:py_nc"], {
                "ids": ids_nc, "ans_tid": at, "comp_tid": wt, "mid_tid": -1,
                "is_digit_cell": True, "pos_right": pr_nc, "pos_wrong": pw_nc,
                "val_right": an, "val_wrong": aw,
            })
        for x in ev["scope_eval"][v]["B"]:
            p_b = x["prompt"]
            an, aw = int(x["ans_str"]), int(x["comp_str"])
            at, wt = d10_tids[an], d10_tids[aw]
            ids_b = tok.encode(p_b, add_special_tokens=True)
            pr_b = sup_mod.locate_span_tok(tok, p_b, x["outer_span"][0], x["outer_span"][1], True)
            pw_b = sup_mod.locate_span_tok(tok, p_b, x["inner_span"][0], x["inner_span"][1], True)
            _add([f"scope:{v}:prose"], {
                "ids": ids_b, "ans_tid": at, "comp_tid": wt, "mid_tid": -1,
                "is_digit_cell": True, "pos_right": pr_b, "pos_wrong": pw_b,
                "val_right": an, "val_wrong": aw,
            })

    # 6. All 9 held-out c2 families (A & B)
    for fam in HELD_OUT_FAMS:
        for fm in ("A", "B"):
            for x in ev["c2"][fam][fm]:
                ids = tok.encode(x["prompt"], add_special_tokens=True)
                at = int(tok.encode(str(x["ans_str"]), add_special_tokens=False)[0])
                wt = int(tok.encode(str(x["comp_str"]), add_special_tokens=False)[0])
                is_dig = (at in d10_set) and (wt in d10_set)
                _add([f"heldout:{fam}:{fm}"], {
                    "ids": ids, "ans_tid": at, "comp_tid": wt, "mid_tid": -1,
                    "is_digit_cell": is_dig, "pos_right": -1, "pos_wrong": -1,
                })

    return items, slices, s2a


def summarize_preds(
    pred_tids: np.ndarray,
    items: list[dict[str, Any]],
    slices: dict[str, list[int]],
    d10_set: set[int],
    sl_names: list[str],
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for sn in sl_names:
        idxs = slices[sn]
        n = len(idxs)
        is_dig = items[idxs[0]]["is_digit_cell"]
        n_ans = n_comp = n_mid = n_nd = 0
        for i in idxs:
            pt = int(pred_tids[i])
            it = items[i]
            if pt == it["ans_tid"]:
                n_ans += 1
            elif pt == it["comp_tid"]:
                n_comp += 1
            elif it["mid_tid"] >= 0 and pt == it["mid_tid"]:
                n_mid += 1
            elif is_dig and pt not in d10_set:
                n_nd += 1
        acc = n_ans / n
        comp = n_comp / n
        if is_dig:
            mid = n_mid / n
            nd = n_nd / n
            other = (n - n_ans - n_comp - n_nd) / n
            rec: dict[str, float] = {
                "acc": round(acc, 5),
                "said_comp": round(comp, 5),
                "said_other": round(other, 5),
                "non_digit": round(nd, 5),
            }
            if items[idxs[0]]["mid_tid"] >= 0:
                rec["said_mid"] = round(mid, 5)
                rec["said_other_excl_mid"] = round((n - n_ans - n_comp - n_mid - n_nd) / n, 5)
        else:
            rec = {
                "acc": round(acc, 5),
                "said_comp": round(comp, 5),
                "said_other": round((n - n_ans - n_comp) / n, 5),
            }
        out[sn] = rec
    return out


def eval_fp32_argmax(
    lm: Any,
    W_lm_f: Any,
    items: list[dict[str, Any]],
    order: list[int],
    pad_id: int,
    device: Any,
    bs: int = 32,
) -> np.ndarray:
    """Exact fp32 read-out argmax over full vocab (length-bucketed bs=32)."""
    import torch

    preds = np.full(len(items), -1, dtype=np.int64)
    with torch.inference_mode():
        for b0 in range(0, len(order), bs):
            bidxs = order[b0 : b0 + bs]
            inp, am, last = make_right_padded([items[i]["ids"] for i in bidxs], pad_id, device)
            hout = lm(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state
            hr = hout[torch.arange(len(bidxs), device=device), last, :].float()
            lg = hr @ W_lm_f.T
            top1 = lg.argmax(dim=-1).cpu().numpy()
            for bi, ii in enumerate(bidxs):
                preds[ii] = int(top1[bi])
    return preds


def mode_run(args: argparse.Namespace) -> None:
    t_all = time.time()
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    script_sha = sha256_file(Path(__file__).resolve())
    hf_hub = Path(args.hf_hub)
    ckpt_dir = Path(args.ckpt_dir)
    data_dir = Path(args.data_dir)
    snap = hf_hub / "models--Qwen--Qwen3-0.6B-Base" / "snapshots" / REV_Q06
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    d10_tids = [int(tok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)]
    d10_set = set(d10_tids)

    ctrls = build_controls()
    print(f"[CONTROLS] { {k: fmt_h(v) for k, v in ctrls.items()} }", flush=True)

    items, slices, s2a_raw = build_datasets(tok, d10_tids)
    all_order = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))
    all_sl_names = sorted(slices.keys())
    print(f"[DATA] total_items={len(items)} slices={len(all_sl_names)}", flush=True)

    # Load Qwen3-0.6B-Base ONCE
    model, lm, layers, norm, lm_head, _ = gc_mod.load_base_model(snap, "qwen3")
    model.eval()
    set_qwen_attn_impl(model, "sdpa")
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    W_lm_f = W_lm.float()
    V_full = int(W_lm_f.shape[0])
    d_model = int(W_lm_f.shape[1])
    W_d10_f = W_lm_f.index_select(0, torch.tensor(d10_tids, dtype=torch.long, device=dev))
    fn_w = norm.weight.detach().float()
    fn_eps = float(getattr(norm, "eps", getattr(norm, "variance_epsilon", 1e-6)))
    hd = int(layers[22].self_attn.head_dim)
    assert hd == 128 and d_model == 1024

    # Snapshot base CPU state_dict for exact delta loading & restore
    base_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Startup exact bf16 parity check
    with torch.inference_mode():
        pi, pa, pl = make_right_padded([items[0]["ids"], items[1]["ids"]], pad_id, dev)
        rl = model(input_ids=pi, attention_mask=pa, use_cache=False).logits[torch.arange(2, device=dev), pl, :]
        hl = lm(input_ids=pi, attention_mask=pa, use_cache=False).last_hidden_state[torch.arange(2, device=dev), pl, :]
        par_bf16 = float((F.linear(hl, W_lm).float() - rl.float()).abs().max().item())
        assert par_bf16 < 1e-3, f"Startup parity fail: {par_bf16}"
    print(f"[STARTUP PARITY OK] bf16_max={par_bf16:.6f}", flush=True)

    # Verify Step 3 exact v_proj 1-hot attention overwrite == eager 1-hot attention!
    with torch.inference_mode():
        test_i = slices["s2a:py_nr"][:4]
        ti, ta, tl = make_right_padded([items[i]["ids"] for i in test_i], pad_id, dev)
        tp = torch.tensor([items[i]["pos_wrong"] for i in test_i], dtype=torch.long, device=dev)
        bar4 = torch.arange(4, device=dev)
        v_cap: list[Any] = []
        sa22 = layers[22].self_attn
        def _cap_v_test(_m, _a, out):
            v_cap.append(out.view(out.shape[0], out.shape[1], -1, hd))
        def _ovr_test(_m, args):
            z = args[0].clone()
            vv = v_cap[-1]
            for _, hh in D_HEADS:
                z[bar4, tl, hh * hd : (hh + 1) * hd] = vv[bar4, tp, hh // 2, :]
            return (z,) + args[1:]
        hk1 = sa22.v_proj.register_forward_hook(_cap_v_test)
        hk2 = sa22.o_proj.register_forward_pre_hook(_ovr_test)
        h_fast = lm(input_ids=ti, attention_mask=ta, use_cache=False).last_hidden_state[bar4, tl, :].float()
        hk1.remove(); hk2.remove()
        # Compare against manual eager 1-hot softmax for L22H7, L22H8
        h_in_22: list[Any] = []
        hk_in = layers[22].register_forward_pre_hook(lambda _m, a: h_in_22.append(a[0].clone()) or None)
        _ = lm(input_ids=ti, attention_mask=ta, use_cache=False)
        hk_in.remove()
        xn = layers[22].input_layernorm(h_in_22[0])
        vv_ref = sa22.v_proj(xn).view(4, ti.shape[1], -1, hd)
        oh_ref = (vv_ref[bar4, tp, 7 // 2, :] - v_cap[-1][bar4, tp, 7 // 2, :]).abs().max().item()
        assert oh_ref == 0.0, f"1-hot v_proj mismatch: {oh_ref}"
        print(f"[STEP3 1-HOT V_PROJ PARITY OK] max_diff={oh_ref:.6f}", flush=True)

    delta_paths = {f"S2g_NC_s{s}": ckpt_dir / f"delta_S2g_NC_s{s}.pt" for s in SEEDS_3}
    delta_shas = {}
    for k, dp in delta_paths.items():
        assert dp.exists(), f"Missing delta: {dp}"
        delta_shas[k] = sha256_file(dp)

    # =========================================================================
    # STEP 2 (first while untouched is cleanly loaded!): IS THE DAMPER COPY SUPPRESSION (a-f)
    # =========================================================================
    t_cs = time.time()
    print("\n=== [STEP 2] IS THE DAMPER COPY SUPPRESSION (McDougall et al. 2023 a-f, untouched 0.6B) ===", flush=True)

    # --- (a) LOOK & L21 lens on s2a/s3a py_nr & pr_nr ---
    def capture_l21_l22_attn_and_dla(item_idxs: list[int], need_attn: bool = True) -> dict[str, Any]:
        N = len(item_idxs)
        h21_out = np.empty((N, d_model), dtype=np.float32)
        fn_scale = np.empty((N, d_model), dtype=np.float32)
        # capture o_proj inputs at L21 & L22 for DLA
        z21 = np.empty((N, 16, hd), dtype=np.float32)
        z22 = np.empty((N, 16, hd), dtype=np.float32)
        # capture L19H4,H5, L20H14, L21H8 attention on right/wrong too if need_attn
        att21_rw = np.empty((N, 16, 2), dtype=np.float32) if need_attn else None
        att22_rw = np.empty((N, 16, 2), dtype=np.float32) if need_attn else None
        prev_impl = set_qwen_attn_impl(model, "eager") if need_attn else None
        cur_last: Any = None
        cur_pos_r: Any = None
        cur_pos_w: Any = None
        cur_sl = (0, 0)
        hks = []

        def _h22_in(_m, args):
            x = args[0]
            bar = torch.arange(x.shape[0], device=x.device)
            h21_out[cur_sl[0]:cur_sl[1]] = x[bar, cur_last, :].float().cpu().numpy()

        def _fn_hk(_m, args, _out):
            x = args[0]
            bar = torch.arange(x.shape[0], device=x.device)
            xt = x[bar, cur_last, :].float()
            ir = torch.rsqrt(xt.pow(2).mean(dim=-1, keepdim=True) + fn_eps)
            fn_scale[cur_sl[0]:cur_sl[1]] = (ir * fn_w.view(1, -1)).cpu().numpy()

        def _z21_hk(_m, args):
            z = args[0]
            bar = torch.arange(z.shape[0], device=z.device)
            z21[cur_sl[0]:cur_sl[1]] = z[bar, cur_last, :].view(z.shape[0], 16, hd).float().cpu().numpy()

        def _z22_hk(_m, args):
            z = args[0]
            bar = torch.arange(z.shape[0], device=z.device)
            z22[cur_sl[0]:cur_sl[1]] = z[bar, cur_last, :].view(z.shape[0], 16, hd).float().cpu().numpy()

        hks.extend([
            layers[22].register_forward_pre_hook(_h22_in),
            norm.register_forward_hook(_fn_hk),
            layers[21].self_attn.o_proj.register_forward_pre_hook(_z21_hk),
            layers[22].self_attn.o_proj.register_forward_pre_hook(_z22_hk),
        ])
        if need_attn:
            def _mk_att(buf: np.ndarray):
                def _hk(_m, _a, ret):
                    aw = ret[1]  # [B, 16, L, L]
                    B = aw.shape[0]
                    bar = torch.arange(B, device=aw.device)
                    pr = aw[bar, :, cur_last, :].float()  # [B, 16, L]
                    buf[cur_sl[0]:cur_sl[1], :, 0] = pr[bar, :, cur_pos_r].cpu().numpy()
                    buf[cur_sl[0]:cur_sl[1], :, 1] = pr[bar, :, cur_pos_w].cpu().numpy()
                return _hk
            hks.append(layers[21].self_attn.register_forward_hook(_mk_att(att21_rw)))
            hks.append(layers[22].self_attn.register_forward_hook(_mk_att(att22_rw)))

        try:
            with torch.inference_mode():
                for b0 in range(0, N, 32):
                    b1 = min(N, b0 + 32)
                    cur_sl = (b0, b1)
                    sub = item_idxs[b0:b1]
                    inp, am, last = make_right_padded([items[i]["ids"] for i in sub], pad_id, dev)
                    cur_last = last
                    if need_attn:
                        cur_pos_r = torch.tensor([max(0, items[i]["pos_right"]) for i in sub], dtype=torch.long, device=dev)
                        cur_pos_w = torch.tensor([max(0, items[i]["pos_wrong"]) for i in sub], dtype=torch.long, device=dev)
                    _ = lm(input_ids=inp, attention_mask=am, use_cache=False)
        finally:
            for hk in hks:
                hk.remove()
            if prev_impl is not None:
                set_qwen_attn_impl(model, prev_impl)

        # Compute L21 lens 10-digit logits & per-head linear c10 [N, 10]
        with torch.inference_mode():
            ht = torch.tensor(h21_out, dtype=torch.float32, device=dev)
            ir = torch.rsqrt(ht.pow(2).mean(dim=-1, keepdim=True) + fn_eps)
            l21_d10 = ((ht * ir * fn_w.view(1, -1)) @ W_d10_f.T).cpu().numpy()  # [N, 10]
            fs = torch.tensor(fn_scale, dtype=torch.float32, device=dev)
            wo21 = layers[21].self_attn.o_proj.weight.detach().float()
            wo22 = layers[22].self_attn.o_proj.weight.detach().float()
            c10_21 = np.empty((N, 16, 10), dtype=np.float32)
            c10_22 = np.empty((N, 16, 10), dtype=np.float32)
            z21t = torch.tensor(z21, dtype=torch.float32, device=dev)
            z22t = torch.tensor(z22, dtype=torch.float32, device=dev)
            for hh in range(16):
                o21 = (z21t[:, hh, :] @ wo21[:, hh * hd : (hh + 1) * hd].T) * fs
                lg = o21 @ W_d10_f.T
                c10_21[:, hh, :] = (lg - lg.mean(dim=-1, keepdim=True)).cpu().numpy()
                o22 = (z22t[:, hh, :] @ wo22[:, hh * hd : (hh + 1) * hd].T) * fs
                lg = o22 @ W_d10_f.T
                c10_22[:, hh, :] = (lg - lg.mean(dim=-1, keepdim=True)).cpu().numpy()
        return {
            "h21_out": h21_out, "l21_d10": l21_d10, "fn_scale": fn_scale,
            "c10_21": c10_21, "c10_22": c10_22,
            "att21_rw": att21_rw, "att22_rw": att22_rw,
        }

    def get_head_att(cap: dict[str, Any], li: int, hi: int) -> np.ndarray:
        return cap["att21_rw"][:, hi, :] if li == 21 else cap["att22_rw"][:, hi, :]

    def get_head_c10(cap: dict[str, Any], li: int, hi: int) -> np.ndarray:
        return cap["c10_21"][:, hi, :] if li == 21 else cap["c10_22"][:, hi, :]

    part_a_cells = {}
    s2a_caps = {}
    for ckey in ("s2a:py_nr", "s2a:pr_nr", "s3a:py_nr", "s3a:pr_nr"):
        idxs = slices[ckey]
        cap = capture_l21_l22_attn_and_dla(idxs, need_attn=True)
        if ckey.startswith("s2a:"):
            s2a_caps[ckey] = (idxs, cap)
        vr = np.array([items[i]["val_right"] for i in idxs])
        vw = np.array([items[i]["val_wrong"] for i in idxs])
        l21 = cap["l21_d10"]
        ar = np.arange(len(idxs))
        top1_all = l21.argmax(axis=1)
        r_wins = l21[ar, vr] >= l21[ar, vw]
        strict_mask = (top1_all == vr) | (top1_all == vw)
        cell_d: dict[str, Any] = {
            "n": len(idxs),
            "n_l21_r_gt_w": int(r_wins.sum()),
            "n_strict_top1_in_cand": int(strict_mask.sum()),
            "between_candidates": {},
            "strict_top1_in_candidates": {},
        }
        groups_ab = {
            "L22H7": ((22, 7),),
            "L22H8": ((22, 8),),
            "L21H10": ((21, 10),),
            "D_mean": D_HEADS,
            "D3_mean": D3_HEADS,
            "CTRL_D_a": ctrls["CTRL_D_a"],
            "CTRL_D_b": ctrls["CTRL_D_b"],
            "CTRL_D3_a": ctrls["CTRL_D3_a"],
            "CTRL_D3_b": ctrls["CTRL_D3_b"],
        }
        for gnm, ghs in groups_ab.items():
            att_g = np.mean([get_head_att(cap, li, hi) for li, hi in ghs], axis=0)  # [N, 2] (r, w)
            af = np.where(r_wins, att_g[:, 0], att_g[:, 1])
            ao = np.where(r_wins, att_g[:, 1], att_g[:, 0])
            c_g_sum = np.sum([get_head_c10(cap, li, hi) for li, hi in ghs], axis=0)  # [N, 10]
            c_g_mean = c_g_sum / len(ghs)
            df_dig = np.where(r_wins, vr, vw)
            do_dig = np.where(r_wins, vw, vr)
            cell_d["between_candidates"][gnm] = {
                "att_lens_first": round(float(af.mean()), 5),
                "att_other_cand": round(float(ao.mean()), 5),
                "ratio": round(float(af.mean() / max(ao.mean(), 1e-12)), 4),
                "c10_mean_lens_first": round(float(c_g_mean[ar, df_dig].mean()), 5),
                "c10_mean_other_cand": round(float(c_g_mean[ar, do_dig].mean()), 5),
                "c10_sum_lens_first": round(float(c_g_sum[ar, df_dig].mean()), 5),
            }
            if strict_mask.sum() > 0:
                sm = strict_mask
                ars = ar[sm]
                cell_d["strict_top1_in_candidates"][gnm] = {
                    "n": int(sm.sum()),
                    "att_lens_first": round(float(af[sm].mean()), 5),
                    "att_other_cand": round(float(ao[sm].mean()), 5),
                    "ratio": round(float(af[sm].mean() / max(ao[sm].mean(), 1e-12)), 4),
                    "c10_mean_lens_first": round(float(c_g_mean[ars, top1_all[sm]].mean()), 5),
                    "c10_sum_lens_first": round(float(c_g_sum[ars, top1_all[sm]].mean()), 5),
                }
        part_a_cells[ckey] = cell_d

    # Pooled s2a (py_nr + pr_nr, n=320) for (a) & present push in (b)
    pool_s2a_idxs = slices["s2a:py_nr"] + slices["s2a:pr_nr"]
    cap_s2a_pool = capture_l21_l22_attn_and_dla(pool_s2a_idxs, need_attn=True)
    vr_p = np.array([items[i]["val_right"] for i in pool_s2a_idxs])
    vw_p = np.array([items[i]["val_wrong"] for i in pool_s2a_idxs])
    ar_p = np.arange(len(pool_s2a_idxs))
    top1_p = cap_s2a_pool["l21_d10"].argmax(axis=1)
    rw_p = cap_s2a_pool["l21_d10"][ar_p, vr_p] >= cap_s2a_pool["l21_d10"][ar_p, vw_p]
    pres_mask_p = np.array([int(top1_p[k]) in items[pool_s2a_idxs[k]]["prompt_chars_digits"] for k in range(len(pool_s2a_idxs))])

    # --- (b) ABSENT on compute_inc A3 (primary) and pooled A3+A2+B ---
    part_b_splits = {}
    for bnm, b_idxs in (
        ("cinc_A3", slices["cinc:A3"]),
        ("cinc_A3_A2_B", slices["cinc:A3"] + slices["cinc:A2"] + slices["cinc:B"]),
    ):
        cap_ci = capture_l21_l22_attn_and_dla(b_idxs, need_attn=False)
        top1_ci = cap_ci["l21_d10"].argmax(axis=1)
        abs_mask = np.array([
            (int(top1_ci[k]) not in items[b_idxs[k]]["prompt_chars_digits"])
            and (int(top1_ci[k]) not in items[b_idxs[k]]["prompt_tids_digits"])
            for k in range(len(b_idxs))
        ])
        n_abs = int(abs_mask.sum())
        n_pres_ci = int((~abs_mask).sum())
        ar_ci = np.arange(len(b_idxs))
        split_res: dict[str, Any] = {
            "n_total": len(b_idxs),
            "n_absent_lens_first": n_abs,
            "n_present_in_cinc": n_pres_ci,
            "n_present_in_s2a_pool": int(pres_mask_p.sum()),
            "groups": {},
        }
        groups_ab = {
            "L22H7": ((22, 7),),
            "L22H8": ((22, 8),),
            "L21H10": ((21, 10),),
            "D": D_HEADS,
            "D3": D3_HEADS,
            "CTRL_D_a": ctrls["CTRL_D_a"],
            "CTRL_D_b": ctrls["CTRL_D_b"],
            "CTRL_D3_a": ctrls["CTRL_D3_a"],
            "CTRL_D3_b": ctrls["CTRL_D3_b"],
        }
        for gnm, ghs in groups_ab.items():
            # Present push on s2a pool (where L21 top-1 digit is in prompt)
            c_pres_sum = np.sum([get_head_c10(cap_s2a_pool, li, hi) for li, hi in ghs], axis=0)
            pres_v_sum = float(c_pres_sum[ar_p[pres_mask_p], top1_p[pres_mask_p]].mean())
            # Also between-candidate present push
            df_p = np.where(rw_p, vr_p, vw_p)
            pres_v_cand = float(c_pres_sum[ar_p, df_p].mean())
            # Absent push on compute_inc
            c_ci_sum = np.sum([get_head_c10(cap_ci, li, hi) for li, hi in ghs], axis=0)
            abs_v_sum = float(c_ci_sum[ar_ci[abs_mask], top1_ci[abs_mask]].mean()) if n_abs > 0 else 0.0
            ci_pres_v_sum = float(c_ci_sum[ar_ci[~abs_mask], top1_ci[~abs_mask]].mean()) if n_pres_ci > 0 else None
            # Also cInc push on init_x (which IS in the prompt!)
            ix_arr = np.array([items[i]["val_wrong"] for i in b_idxs])
            ci_ix_sum = float(c_ci_sum[ar_ci, ix_arr].mean())
            # Attention share on pooled s2a
            att_g = np.mean([get_head_att(cap_s2a_pool, li, hi) for li, hi in ghs], axis=0)
            af_m = float(np.where(rw_p, att_g[:, 0], att_g[:, 1]).mean())
            ao_m = float(np.where(rw_p, att_g[:, 1], att_g[:, 0]).mean())
            vd = decide_ab_verdict(af_m, ao_m, n_abs, abs_v_sum, pres_v_sum)
            vd["present_c10_between_cand"] = round(pres_v_cand, 5)
            vd["cinc_present_lens_first_c10"] = round(ci_pres_v_sum, 5) if ci_pres_v_sum is not None else None
            vd["cinc_init_x_c10"] = round(ci_ix_sum, 5)
            split_res["groups"][gnm] = vd
        part_b_splits[bnm] = split_res

    ab_primary_split = "cinc_A3" if part_b_splits["cinc_A3"]["n_absent_lens_first"] >= 40 else "cinc_A3_A2_B"
    ab_verdict_D3 = part_b_splits[ab_primary_split]["groups"]["D3"]
    ab_verdict_D = part_b_splits[ab_primary_split]["groups"]["D"]
    print(
        f"  [Parts a+b ({ab_primary_split}, n_abs={part_b_splits[ab_primary_split]['n_absent_lens_first']})] "
        f"D3={ab_verdict_D3['label']} (att {ab_verdict_D3['att_lens_first']:.3f}/{ab_verdict_D3['att_other_cand']:.3f}={ab_verdict_D3['att_ratio_a']:.2f}x, "
        f"abs={ab_verdict_D3['absent_c10']:+.4f} vs pres={ab_verdict_D3['present_c10']:+.4f}) | "
        f"D={ab_verdict_D['label']} (att {ab_verdict_D['att_lens_first']:.3f}/{ab_verdict_D['att_other_cand']:.3f}={ab_verdict_D['att_ratio_a']:.2f}x, "
        f"abs={ab_verdict_D['absent_c10']:+.4f} vs pres={ab_verdict_D['present_c10']:+.4f})",
        flush=True,
    )

    # --- (c) WHAT IT WRITES: OV 10x10 c10 + full-vocab self-rank (real L22 / L21 inputs) ---
    s2a_ids_c = [tok.encode(x["prompt"], add_special_tokens=True) for x in s2a_raw]
    dpos_by_d: dict[int, list[tuple[int, int]]] = {d: [] for d in range(10)}
    for i, x in enumerate(s2a_raw):
        for sp in x["spans"]:
            ch = x["prompt"][sp["val_s"] : sp["val_e"]]
            if ch.isdigit():
                tp = sup_mod.locate_span_tok(tok, x["prompt"], sp["val_s"], sp["val_e"], True)
                dpos_by_d[int(ch)].append((i, tp))
    # s2a uses digits 1..9 (0 occurrences of '0'); add 200 balanced (50/layout) single-span '0'-subs
    digit_0_added = 0
    if len(dpos_by_d[0]) < 200:
        by_lay: dict[str, int] = {}
        for i, x in enumerate(s2a_raw):
            lay = x["layout"]
            if by_lay.get(lay, 0) >= 50:
                continue
            sp = x["spans"][i % len(x["spans"])]
            p0 = x["prompt"][: sp["val_s"]] + "0" + x["prompt"][sp["val_e"] :]
            tp0 = sup_mod.locate_span_tok(tok, p0, sp["val_s"], sp["val_s"] + 1, True)
            ids0 = tok.encode(p0, add_special_tokens=True)
            assert ids0[tp0] == d10_tids[0]
            dpos_by_d[0].append((len(s2a_ids_c), tp0))
            s2a_ids_c.append(ids0)
            by_lay[lay] = by_lay.get(lay, 0) + 1
            digit_0_added += 1

    keep_map_c: dict[int, list[tuple[int, int]]] = {}
    counts_c = {}
    for d in range(10):
        sub_p = dpos_by_d[d][:200]
        assert len(sub_p) >= 100, f"Digit {d} count {len(sub_p)} < 100"
        counts_c[str(d)] = len(sub_p)
        for ii, tp in sub_p:
            keep_map_c.setdefault(ii, []).append((d, tp))
    needed_c = sorted(keep_map_c.keys())

    h_in_by_l_d: dict[int, dict[int, list[np.ndarray]]] = {
        22: {d: [] for d in range(10)},
        21: {d: [] for d in range(10)},
        19: {d: [] for d in range(10)},
    }
    fn_scales_c = []
    cur_pm: dict[int, list[tuple[int, int]]] = {}
    cur_last_c: Any = None

    def _mk_cap_in(li: int):
        def _pre(_m, args):
            x = args[0].float()
            for bi, pairs in cur_pm.items():
                for dig, tp in pairs:
                    h_in_by_l_d[li][dig].append(x[bi, tp].cpu().numpy())
        return _pre

    def _cap_fn_c(_m, args, _out):
        xt = args[0][torch.arange(args[0].shape[0], device=args[0].device), cur_last_c, :].float()
        ir = torch.rsqrt(xt.pow(2).mean(dim=-1, keepdim=True) + fn_eps)
        fn_scales_c.append((ir * fn_w.view(1, -1)).mean(dim=0).cpu().numpy())

    hks_c = [
        layers[22].register_forward_pre_hook(_mk_cap_in(22)),
        layers[21].register_forward_pre_hook(_mk_cap_in(21)),
        layers[19].register_forward_pre_hook(_mk_cap_in(19)),
        norm.register_forward_hook(_cap_fn_c),
    ]
    try:
        with torch.inference_mode():
            for b0 in range(0, len(needed_c), 32):
                bidxs = needed_c[b0 : b0 + 32]
                cur_pm = {bi: keep_map_c[ii] for bi, ii in enumerate(bidxs)}
                inp, am, last = make_right_padded([s2a_ids_c[ii] for ii in bidxs], pad_id, dev)
                cur_last_c = last
                _ = lm(input_ids=inp, attention_mask=am, use_cache=False)
    finally:
        for hk in hks_c:
            hk.remove()

    mean_fn_scale = torch.tensor(np.mean(fn_scales_c, axis=0), dtype=torch.float32, device=dev)
    ov_targets = [
        ("L22H7", 22, 7),
        ("L22H8", 22, 8),
        ("L21H10", 21, 10),
        (f"CTRL_a0_L22H{ctrls['CTRL_D_a'][0][1]}", 22, ctrls["CTRL_D_a"][0][1]),
        (f"CTRL_a1_L22H{ctrls['CTRL_D_a'][1][1]}", 22, ctrls["CTRL_D_a"][1][1]),
        (f"CTRL_b0_L22H{ctrls['CTRL_D_b'][0][1]}", 22, ctrls["CTRL_D_b"][0][1]),
        (f"CTRL_b1_L22H{ctrls['CTRL_D_b'][1][1]}", 22, ctrls["CTRL_D_b"][1][1]),
        ("L19H5_copier_ref", 19, 5),
    ]
    part_c_heads = {}
    with torch.inference_mode():
        for hnm, li, hi in ov_targets:
            in_ln = layers[li].input_layernorm
            sa = layers[li].self_attn
            kv = hi // 2
            wv = sa.v_proj.weight.detach().float()[kv * hd : (kv + 1) * hd, :]  # [128, 1024]
            wo = sa.o_proj.weight.detach().float()[:, hi * hd : (hi + 1) * hd]  # [1024, 128]
            iln_w = in_ln.weight.detach().float()
            iln_eps = float(getattr(in_ln, "eps", getattr(in_ln, "variance_epsilon", 1e-6)))
            mat = np.zeros((10, 10), dtype=np.float64)
            ranks_neg = []
            n_most_neg = 0
            for d in range(10):
                hd_t = torch.tensor(np.stack(h_in_by_l_d[li][d]), dtype=torch.float32, device=dev)
                ir = torch.rsqrt(hd_t.pow(2).mean(dim=-1, keepdim=True) + iln_eps)
                xn = hd_t * ir * iln_w.view(1, -1)
                vd = xn @ wv.T  # [M, 128]
                mu_out = (vd.mean(dim=0) @ wo.T) * mean_fn_scale  # [1024]
                lg_full = W_lm_f @ mu_out  # [151936] exact single matvec -> 1 <= rank <= V_full!
                lg10 = lg_full[d10_tids].cpu().numpy()
                c10 = lg10 - lg10.mean()
                mat[d] = c10
                if int(np.argmin(c10)) == d:
                    n_most_neg += 1
                sv = lg_full[d10_tids[d]]
                ranks_neg.append(int((lg_full < sv).sum().item()) + 1)
            n_neg_9 = int(sum(1 for dd in range(1, 10) if int(np.argmin(mat[dd, 1:])) + 1 == dd))
            part_c_heads[hnm] = {
                "n_rows_self_most_negative_of_10": int(n_most_neg),
                "n_rows_self_most_negative_of_9_untouched_1to9": n_neg_9,
                "diag_c10_mean": round(float(np.diag(mat).mean()), 5),
                "offdiag_c10_mean": round(float((mat.sum() - np.diag(mat).sum()) / 90.0), 5),
                "full_vocab_rank_most_neg_1_to_V": ranks_neg,
                "median_vocab_rank_most_neg": float(np.median(ranks_neg)),
                "c10_10x10_rounded": [[round(float(x), 4) for x in row] for row in mat],
            }
    ctrl_c_keys = [k for k in part_c_heads if k.startswith("CTRL_")]
    pass_c = bool(
        max(part_c_heads["L22H7"]["n_rows_self_most_negative_of_10"], part_c_heads["L22H8"]["n_rows_self_most_negative_of_10"]) >= 8
        and all(part_c_heads[k]["n_rows_self_most_negative_of_10"] <= 2 for k in ctrl_c_keys)
    )
    print(
        f"  [Part c OV] PASS={pass_c} | L22H7={part_c_heads['L22H7']['n_rows_self_most_negative_of_10']}/10 "
        f"(med_rank={part_c_heads['L22H7']['median_vocab_rank_most_neg']:.0f}/{V_full}, diag={part_c_heads['L22H7']['diag_c10_mean']:+.3f}) | "
        f"L22H8={part_c_heads['L22H8']['n_rows_self_most_negative_of_10']}/10 "
        f"(med_rank={part_c_heads['L22H8']['median_vocab_rank_most_neg']:.0f}/{V_full}, diag={part_c_heads['L22H8']['diag_c10_mean']:+.3f}) | "
        f"L21H10={part_c_heads['L21H10']['n_rows_self_most_negative_of_10']}/10 | "
        f"ctrls={[part_c_heads[k]['n_rows_self_most_negative_of_10'] for k in ctrl_c_keys]}",
        flush=True,
    )

    # --- (d) WHERE IT LOOKS FOLLOWS THE PREDICTION: QK unembed push before L22 ---
    rng_d = np.random.default_rng(SEED_RAND_D_06B)
    wo22_f = layers[22].self_attn.o_proj.weight.detach().float()
    d_head_idx = [7, 8, ctrls["CTRL_D_a"][0][1], ctrls["CTRL_D_a"][1][1], ctrls["CTRL_D_b"][0][1], ctrls["CTRL_D_b"][1][1]]
    part_d: dict[str, Any] = {}
    for basis_nm in ("raw_WU", "norm_WU"):
        part_d[basis_nm] = {}
        U_d10 = W_d10_f if basis_nm == "raw_WU" else (W_d10_f * fn_w.view(1, -1))
        U_d10 = U_d10 / U_d10.norm(dim=-1, keepdim=True)
        for ckey in ("s2a:py_nr", "s2a:pr_nr"):
            idxs, cap = s2a_caps[ckey]
            N = len(idxs)
            h21_all = cap["h21_out"]
            l21_all = cap["l21_d10"]
            fav_v, unf_v, abs_v, fav_p, unf_p, scales = [], [], [], [], [], []
            with torch.inference_mode():
                for k, ii in enumerate(idxs):
                    it = items[ii]
                    vr, vw = it["val_right"], it["val_wrong"]
                    if l21_all[k, vr] >= l21_all[k, vw]:
                        fv, uv, fp, up = vr, vw, it["pos_right"], it["pos_wrong"]
                    else:
                        fv, uv, fp, up = vw, vr, it["pos_wrong"], it["pos_right"]
                    pres = set(it["prompt_chars_digits"])
                    ab_pool = [dd for dd in range(10) if dd not in pres]
                    av = int(ab_pool[k % len(ab_pool)])
                    hv = torch.tensor(h21_all[k], dtype=torch.float32, device=dev)
                    s_val = solve_flip_scale_rms(hv, U_d10[uv], W_d10_f[fv], W_d10_f[uv], fn_w, fn_eps)
                    fav_v.append(fv); unf_v.append(uv); abs_v.append(av)
                    fav_p.append(fp); unf_p.append(up); scales.append(s_val)
            rand_dirs = rng_d.standard_normal((N, d_model)).astype(np.float32)
            rand_dirs /= np.linalg.norm(rand_dirs, axis=1, keepdims=True)
            cond_res: dict[str, dict[str, dict[str, float]]] = {}
            for cond in ("base", "i_unfav", "ii_absent", "iii_rand"):
                delta_mat = torch.zeros((N, d_model), dtype=torch.float32, device=dev)
                if cond == "i_unfav":
                    for k in range(N):
                        delta_mat[k] = scales[k] * U_d10[unf_v[k]]
                elif cond == "ii_absent":
                    for k in range(N):
                        delta_mat[k] = scales[k] * U_d10[abs_v[k]]
                elif cond == "iii_rand":
                    delta_mat = torch.tensor(rand_dirs, dtype=torch.float32, device=dev) * torch.tensor(scales, dtype=torch.float32, device=dev).unsqueeze(1)
                prev_impl = set_qwen_attn_impl(model, "eager")
                af_m = np.empty((N, 16), dtype=np.float32)
                au_m = np.empty((N, 16), dtype=np.float32)
                cf_m = np.empty((N, 16), dtype=np.float32)
                cu_m = np.empty((N, 16), dtype=np.float32)
                cur_sl_d = (0, 0)
                cur_ld: Any = None
                z22_tmp: list[Any] = []
                fn_tmp: list[Any] = []

                def _steer_d(_m, args):
                    if cond == "base":
                        return args
                    x = args[0].clone()
                    bar = torch.arange(x.shape[0], device=x.device)
                    x[bar, cur_ld, :] = (x[bar, cur_ld, :].float() + delta_mat[cur_sl_d[0]:cur_sl_d[1]]).to(x.dtype)
                    return (x,) + args[1:]

                def _att22_d(_m, _a, ret):
                    aw = ret[1]
                    B = aw.shape[0]
                    bar = torch.arange(B, device=aw.device)
                    pr = aw[bar, :, cur_ld, :].float()
                    b0, b1 = cur_sl_d
                    fp_t = torch.tensor(fav_p[b0:b1], dtype=torch.long, device=aw.device)
                    up_t = torch.tensor(unf_p[b0:b1], dtype=torch.long, device=aw.device)
                    af_m[b0:b1] = pr[bar, :, fp_t].cpu().numpy()
                    au_m[b0:b1] = pr[bar, :, up_t].cpu().numpy()

                def _o22_d(_m, args):
                    z = args[0]
                    bar = torch.arange(z.shape[0], device=z.device)
                    z22_tmp.append(z[bar, cur_ld, :].view(z.shape[0], 16, hd).float())

                def _fn_d(_m, args, _out):
                    xt = args[0][torch.arange(args[0].shape[0], device=args[0].device), cur_ld, :].float()
                    ir = torch.rsqrt(xt.pow(2).mean(dim=-1, keepdim=True) + fn_eps)
                    fn_tmp.append(ir * fn_w.view(1, -1))

                hks_d = [
                    layers[22].register_forward_pre_hook(_steer_d),
                    layers[22].self_attn.register_forward_hook(_att22_d),
                    layers[22].self_attn.o_proj.register_forward_pre_hook(_o22_d),
                    norm.register_forward_hook(_fn_d),
                ]
                try:
                    with torch.inference_mode():
                        for b0 in range(0, N, 32):
                            b1 = min(N, b0 + 32)
                            cur_sl_d = (b0, b1)
                            inp, am, last = make_right_padded([items[idxs[k]]["ids"] for k in range(b0, b1)], pad_id, dev)
                            cur_ld = last
                            z22_tmp.clear(); fn_tmp.clear()
                            _ = lm(input_ids=inp, attention_mask=am, use_cache=False)
                            zt, fst = z22_tmp[0], fn_tmp[0]
                            for hh in d_head_idx:
                                oh = (zt[:, hh, :] @ wo22_f[:, hh * hd : (hh + 1) * hd].T) * fst
                                lg = oh @ W_d10_f.T
                                cc = (lg - lg.mean(dim=-1, keepdim=True)).cpu().numpy()
                                for bi in range(b1 - b0):
                                    cf_m[b0 + bi, hh] = cc[bi, fav_v[b0 + bi]]
                                    cu_m[b0 + bi, hh] = cc[bi, unf_v[b0 + bi]]
                finally:
                    for hk in hks_d:
                        hk.remove()
                    set_qwen_attn_impl(model, prev_impl)

                grps = {
                    "L22H7": [7],
                    "L22H8": [8],
                    "D_mean": [7, 8],
                    "CTRL_D_a": [ctrls["CTRL_D_a"][0][1], ctrls["CTRL_D_a"][1][1]],
                    "CTRL_D_b": [ctrls["CTRL_D_b"][0][1], ctrls["CTRL_D_b"][1][1]],
                }
                cond_res[cond] = {}
                for gnm, hs in grps.items():
                    cond_res[cond][gnm] = {
                        "att_orig_fav": round(float(af_m[:, hs].mean()), 5),
                        "att_orig_unfav": round(float(au_m[:, hs].mean()), 5),
                        "c10_orig_fav": round(float(cf_m[:, hs].mean()), 5),
                        "c10_orig_unfav": round(float(cu_m[:, hs].mean()), 5),
                    }
            # Evaluate pass per group
            eval_d = {}
            for gnm in ("L22H7", "L22H8", "D_mean", "CTRL_D_a", "CTRL_D_b"):
                b = cond_res["base"][gnm]
                ci_r = cond_res["i_unfav"][gnm]
                c2_r = cond_res["ii_absent"][gnm]
                c3_r = cond_res["iii_rand"][gnm]
                du_i = ci_r["att_orig_unfav"] - b["att_orig_unfav"]
                df_i = ci_r["att_orig_fav"] - b["att_orig_fav"]
                m_ii = max(abs(c2_r["att_orig_unfav"] - b["att_orig_unfav"]), abs(c2_r["att_orig_fav"] - b["att_orig_fav"]))
                m_iii = max(abs(c3_r["att_orig_unfav"] - b["att_orig_unfav"]), abs(c3_r["att_orig_fav"] - b["att_orig_fav"]))
                push_moved = ci_r["c10_orig_unfav"] < ci_r["c10_orig_fav"]
                eval_d[gnm] = {
                    "pass": bool(du_i >= 0.15 and push_moved and m_ii < 0.05 and m_iii < 0.05),
                    "d_att_unfav_i": round(du_i, 5),
                    "d_att_fav_i": round(df_i, 5),
                    "larger_neg_push_moved_to_unfav": bool(push_moved),
                    "max_d_att_ii_absent": round(m_ii, 5),
                    "max_d_att_iii_rand": round(m_iii, 5),
                }
            part_d[basis_nm][ckey] = {
                "mean_scale_s": round(float(np.mean(scales)), 4),
                "mean_ratio_s_to_hnorm": round(float(np.mean(np.array(scales) / np.linalg.norm(h21_all, axis=1))), 4),
                "eval": eval_d,
                "conds": cond_res,
            }
    # Primary pass_d: raw_WU D_mean (passes on both cells OR either cell? report both clearly; pooled mean check too)
    d_py_ok = part_d["raw_WU"]["s2a:py_nr"]["eval"]["D_mean"]["pass"]
    d_pr_ok = part_d["raw_WU"]["s2a:pr_nr"]["eval"]["D_mean"]["pass"]
    pass_d = bool(d_py_ok and d_pr_ok)
    pass_d_any_head_any_cell = bool(any(
        part_d["raw_WU"][ck]["eval"][gn]["pass"]
        for ck in ("s2a:py_nr", "s2a:pr_nr") for gn in ("L22H7", "L22H8", "D_mean")
    ))
    print(
        f"  [Part d QK raw_WU] PASS_both={pass_d} (py={d_py_ok}, pr={d_pr_ok}) | "
        f"py D_mean d_unf={part_d['raw_WU']['s2a:py_nr']['eval']['D_mean']['d_att_unfav_i']:+.4f} "
        f"ii={part_d['raw_WU']['s2a:py_nr']['eval']['D_mean']['max_d_att_ii_absent']:.4f} "
        f"iii={part_d['raw_WU']['s2a:py_nr']['eval']['D_mean']['max_d_att_iii_rand']:.4f} | "
        f"pr D_mean d_unf={part_d['raw_WU']['s2a:pr_nr']['eval']['D_mean']['d_att_unfav_i']:+.4f} "
        f"ii={part_d['raw_WU']['s2a:pr_nr']['eval']['D_mean']['max_d_att_ii_absent']:.4f} "
        f"iii={part_d['raw_WU']['s2a:pr_nr']['eval']['D_mean']['max_d_att_iii_rand']:.4f}",
        flush=True,
    )

    # --- (e) DOSE: scale {L19H4, L19H5, L20H14, L21H8} by beta in {0, 0.5, 1, 1.5, 2} ---
    part_e: dict[str, Any] = {}
    ch_by_l: dict[int, list[int]] = {}
    for li, hi in CHOOSER_HEADS:
        ch_by_l.setdefault(li, []).append(hi)
    wo_by_l = {li: layers[li].self_attn.o_proj.weight.detach().float() for li in (19, 20, 21, 22)}

    for scope_pos in ("t_read", "all_pos"):
        part_e[scope_pos] = {}
        for ckey in ("s2a:py_nr", "s2a:pr_nr"):
            idxs = slices[ckey]
            N = len(idxs)
            # Determine exact per-item candidate attended more strongly by the 4 choosers at beta=1.0
            prev_impl = set_qwen_attn_impl(model, "eager")
            ch_att_rw = np.zeros((N, 2), dtype=np.float32)
            cur_sl_e = (0, 0); cur_le: Any = None; cur_pr_e: Any = None; cur_pw_e: Any = None
            hk_ca = []
            for li, hs in ch_by_l.items():
                def _mk_ca(hlist: list[int]):
                    def _hk(_m, _a, ret):
                        aw = ret[1]; B = aw.shape[0]; bar = torch.arange(B, device=aw.device)
                        pr = aw[bar, :, cur_le, :].float()
                        for hh in hlist:
                            ch_att_rw[cur_sl_e[0]:cur_sl_e[1], 0] += pr[bar, hh, cur_pr_e].cpu().numpy()
                            ch_att_rw[cur_sl_e[0]:cur_sl_e[1], 1] += pr[bar, hh, cur_pw_e].cpu().numpy()
                    return _hk
                hk_ca.append(layers[li].self_attn.register_forward_hook(_mk_ca(hs)))
            try:
                with torch.inference_mode():
                    for b0 in range(0, N, 32):
                        b1 = min(N, b0 + 32); cur_sl_e = (b0, b1)
                        inp, am, last = make_right_padded([items[idxs[k]]["ids"] for k in range(b0, b1)], pad_id, dev)
                        cur_le = last
                        cur_pr_e = torch.tensor([items[idxs[k]]["pos_right"] for k in range(b0, b1)], dtype=torch.long, device=dev)
                        cur_pw_e = torch.tensor([items[idxs[k]]["pos_wrong"] for k in range(b0, b1)], dtype=torch.long, device=dev)
                        _ = lm(input_ids=inp, attention_mask=am, use_cache=False)
            finally:
                for hk in hk_ca:
                    hk.remove()
                set_qwen_attn_impl(model, prev_impl)
            ch_att_rw /= len(CHOOSER_HEADS)
            att_d = np.array([
                items[idxs[k]]["val_right"] if ch_att_rw[k, 0] >= ch_att_rw[k, 1] else items[idxs[k]]["val_wrong"]
                for k in range(N)
            ])
            frac_right_att = float((ch_att_rw[:, 0] >= ch_att_rw[:, 1]).mean())

            by_beta: dict[str, dict[str, float]] = {}
            for beta in BETAS:
                cur_le2: Any = None
                c_h7 = np.empty(N, dtype=np.float32)
                c_h8 = np.empty(N, dtype=np.float32)
                c_21 = np.empty(N, dtype=np.float32)
                c_ca = np.empty(N, dtype=np.float32)
                c_cb = np.empty(N, dtype=np.float32)
                c_ch = np.empty(N, dtype=np.float32)
                c_tot = np.empty(N, dtype=np.float32)
                z_buf: dict[int, Any] = {}
                fn_b: list[Any] = []
                hks_e = []
                for li, hs in ch_by_l.items():
                    def _mk_sc(hlist: list[int], bt: float, sp: str):
                        def _pre(_m, args):
                            if bt == 1.0:
                                return args
                            z = args[0].clone()
                            if sp == "all_pos":
                                for hh in hlist:
                                    z[:, :, hh * hd : (hh + 1) * hd] *= bt
                            else:
                                bar = torch.arange(z.shape[0], device=z.device)
                                for hh in hlist:
                                    z[bar, cur_le2, hh * hd : (hh + 1) * hd] *= bt
                            return (z,) + args[1:]
                        return _pre
                    hks_e.append(layers[li].self_attn.o_proj.register_forward_pre_hook(_mk_sc(hs, beta, scope_pos)))
                for li in (19, 20, 21, 22):
                    def _mk_capz(lii: int):
                        def _pre(_m, args):
                            z = args[0]; bar = torch.arange(z.shape[0], device=z.device)
                            z_buf[lii] = z[bar, cur_le2, :].view(z.shape[0], 16, hd).float()
                        return _pre
                    hks_e.append(layers[li].self_attn.o_proj.register_forward_pre_hook(_mk_capz(li)))
                def _fne(_m, args, _out):
                    xt = args[0][torch.arange(args[0].shape[0], device=args[0].device), cur_le2, :].float()
                    fn_b.append(torch.rsqrt(xt.pow(2).mean(dim=-1, keepdim=True) + fn_eps) * fn_w.view(1, -1))
                hks_e.append(norm.register_forward_hook(_fne))
                try:
                    with torch.inference_mode():
                        for b0 in range(0, N, 32):
                            b1 = min(N, b0 + 32)
                            inp, am, last = make_right_padded([items[idxs[k]]["ids"] for k in range(b0, b1)], pad_id, dev)
                            cur_le2 = last; z_buf.clear(); fn_b.clear()
                            hout = lm(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state
                            hr = hout[torch.arange(b1 - b0, device=dev), last, :].float()
                            lt = hr @ W_d10_f.T
                            ct = (lt - lt.mean(dim=-1, keepdim=True)).cpu().numpy()
                            fst = fn_b[0]

                            def _hc(li: int, hi: int) -> np.ndarray:
                                oh = (z_buf[li][:, hi, :] @ wo_by_l[li][:, hi * hd : (hi + 1) * hd].T) * fst
                                lg = oh @ W_d10_f.T
                                return (lg - lg.mean(dim=-1, keepdim=True)).cpu().numpy()

                            m7, m8, m21 = _hc(22, 7), _hc(22, 8), _hc(21, 10)
                            mca = _hc(22, ctrls["CTRL_D_a"][0][1]) + _hc(22, ctrls["CTRL_D_a"][1][1])
                            mcb = _hc(22, ctrls["CTRL_D_b"][0][1]) + _hc(22, ctrls["CTRL_D_b"][1][1])
                            mch = sum(_hc(li, hi) for li, hi in CHOOSER_HEADS)
                            for bi in range(b1 - b0):
                                dd = att_d[b0 + bi]
                                c_h7[b0 + bi] = m7[bi, dd]; c_h8[b0 + bi] = m8[bi, dd]; c_21[b0 + bi] = m21[bi, dd]
                                c_ca[b0 + bi] = mca[bi, dd]; c_cb[b0 + bi] = mcb[bi, dd]
                                c_ch[b0 + bi] = mch[bi, dd]; c_tot[b0 + bi] = ct[bi, dd]
                finally:
                    for hk in hks_e:
                        hk.remove()
                by_beta[str(beta)] = {
                    "L22H7": round(float(c_h7.mean()), 5),
                    "L22H8": round(float(c_h8.mean()), 5),
                    "D_sum": round(float((c_h7 + c_h8).mean()), 5),
                    "D3_sum": round(float((c_h7 + c_h8 + c_21).mean()), 5),
                    "CTRL_D_a_sum": round(float(c_ca.mean()), 5),
                    "CTRL_D_b_sum": round(float(c_cb.mean()), 5),
                    "choosers_direct_sum": round(float(c_ch.mean()), 5),
                    "total_c10_att": round(float(c_tot.mean()), 5),
                }
            vals_d = [by_beta[str(b)]["D_sum"] for b in BETAS]
            mono = all(vals_d[i] >= vals_d[i + 1] - 1e-6 for i in range(len(vals_d) - 1))
            b0_v, b1_v = by_beta["0.0"]["D_sum"], by_beta["1.0"]["D_sum"]
            lt_third = bool(b1_v < 0.0 and b0_v > b1_v / 3.0)
            d_d = b0_v - b1_v
            ch_dir_1 = by_beta["1.0"]["choosers_direct_sum"]
            d_tot = by_beta["0.0"]["total_c10_att"] - by_beta["1.0"]["total_c10_att"]
            lost_no_d = -(d_tot - d_d)
            part_e[scope_pos][ckey] = {
                "pass": bool(mono and lt_third),
                "monotone_more_neg": bool(mono),
                "beta0_under_third_of_beta1": bool(lt_third),
                "ratio_b0_to_b1": round(b0_v / b1_v, 4) if abs(b1_v) > 1e-9 else None,
                "frac_items_choosers_attend_right": round(frac_right_att, 4),
                "comp_frac_vs_direct_chooser_c10": round(d_d / ch_dir_1, 4) if abs(ch_dir_1) > 1e-6 else None,
                "comp_frac_vs_total_excl_D_loss": round(d_d / lost_no_d, 4) if abs(lost_no_d) > 1e-6 else None,
                "by_beta": by_beta,
            }
    pass_e_py = part_e["t_read"]["s2a:py_nr"]["pass"]
    pass_e_pr = part_e["t_read"]["s2a:pr_nr"]["pass"]
    pass_e = bool(pass_e_py and pass_e_pr)
    print(
        f"  [Part e dose t_read] PASS_both={pass_e} (py={pass_e_py}, pr={pass_e_pr}) | "
        f"pr D_sum={[part_e['t_read']['s2a:pr_nr']['by_beta'][str(b)]['D_sum'] for b in BETAS]} "
        f"comp_dir={part_e['t_read']['s2a:pr_nr']['comp_frac_vs_direct_chooser_c10']} | "
        f"py D_sum={[part_e['t_read']['s2a:py_nr']['by_beta'][str(b)]['D_sum'] for b in BETAS]} "
        f"comp_dir={part_e['t_read']['s2a:py_nr']['comp_frac_vs_direct_chooser_c10']}",
        flush=True,
    )

    # --- (f) SHARE EXPLAINED (CSPA-style: 1 - KL_cspa / KL_meanablate) ---
    k5 = int(round(0.05 * V_full))  # 7597 of 151936
    U_raw_all = W_lm_f / (W_lm_f.norm(dim=-1, keepdim=True) + 1e-12)
    Wn_tmp = W_lm_f * fn_w.view(1, -1)
    U_norm_all = Wn_tmp / (Wn_tmp.norm(dim=-1, keepdim=True) + 1e-12)
    del Wn_tmp

    def run_cspa_tread(idxs: list[int], head_groups: dict[str, tuple[int, tuple[int, ...]]]) -> dict[str, Any]:
        """Exact CSPA at t_read over full vocab (fp32 KL(p_clean || p_mod)) + 10-digit KL ref."""
        N = len(idxs)
        # First capture clean log_probs (keep top/full on GPU per batch), h_in, v_proj, attn weights, o_clean
        needed_layers = sorted({li for li, _ in head_groups.values()})
        clean_o: dict[tuple[int, int], np.ndarray] = {}
        for li, hs in head_groups.values():
            for hh in hs:
                clean_o[(li, hh)] = np.empty((N, d_model), dtype=np.float32)

        # Compute mu_o per head across dataset first (fast sdpa pass)
        cur_sl = (0, 0); cur_l: Any = None
        hks_mu = []
        for li in needed_layers:
            hs_l = sorted({hh for l2, hs in head_groups.values() if l2 == li for hh in hs})
            wo_l = layers[li].self_attn.o_proj.weight.detach().float()
            def _mk_mu(lii: int, hlist: list[int], wol: Any):
                def _pre(_m, args):
                    z = args[0]; bar = torch.arange(z.shape[0], device=z.device)
                    zt = z[bar, cur_l, :].view(z.shape[0], 16, hd).float()
                    for hh in hlist:
                        clean_o[(lii, hh)][cur_sl[0]:cur_sl[1]] = (zt[:, hh, :] @ wol[:, hh * hd : (hh + 1) * hd].T).cpu().numpy()
                return _pre
            hks_mu.append(layers[li].self_attn.o_proj.register_forward_pre_hook(_mk_mu(li, hs_l, wo_l)))
        try:
            with torch.inference_mode():
                for b0 in range(0, N, 32):
                    b1 = min(N, b0 + 32); cur_sl = (b0, b1)
                    inp, am, last = make_right_padded([items[idxs[k]]["ids"] for k in range(b0, b1)], pad_id, dev)
                    cur_l = last
                    _ = lm(input_ids=inp, attention_mask=am, use_cache=False)
        finally:
            for hk in hks_mu:
                hk.remove()
        mu_o_t = {kh: torch.tensor(arr.mean(axis=0), dtype=torch.float32, device=dev) for kh, arr in clean_o.items()}

        # Accumulate exact KL(p_clean || p_mod) per (group, variant)
        variants = ("meanablate", "raw_literal", "raw_centered", "norm_literal", "norm_centered")
        kl_full = {gnm: {v: 0.0 for v in variants} for gnm in head_groups}
        kl_d10 = {gnm: {v: 0.0 for v in variants} for gnm in head_groups}
        top5_att_sum = {gnm: 0.0 for gnm in head_groups}
        d10_t = torch.tensor(d10_tids, dtype=torch.long, device=dev)

        for b0 in range(0, N, 16):
            b1 = min(N, b0 + 16); B = b1 - b0
            inp, am, last = make_right_padded([items[idxs[k]]["ids"] for k in range(b0, b1)], pad_id, dev)
            bar = torch.arange(B, device=dev)
            # Eager clean pass capturing h_in, v_proj, attn[t_read], and clean logits
            h_in_b: dict[int, Any] = {}; v_b: dict[int, Any] = {}; a_b: dict[int, Any] = {}
            prev_impl = set_qwen_attn_impl(model, "eager")
            hks_cap = []
            for li in needed_layers:
                hks_cap.append(layers[li].register_forward_pre_hook(lambda _m, a, lii=li: h_in_b.__setitem__(lii, a[0][bar, last, :].float())))
                hks_cap.append(layers[li].self_attn.v_proj.register_forward_hook(lambda _m, _a, o, lii=li: v_b.__setitem__(lii, o.view(B, inp.shape[1], 8, hd).float())))
                hks_cap.append(layers[li].self_attn.register_forward_hook(lambda _m, _a, ret, lii=li: a_b.__setitem__(lii, ret[1][bar, :, last, :].float())))
            try:
                with torch.inference_mode():
                    hc = lm(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state[bar, last, :].float()
                    lg_c = hc @ W_lm_f.T
                    logp_c = F.log_softmax(lg_c, dim=-1)
                    p_c = logp_c.exp()
                    lg10_c = lg_c.index_select(-1, d10_t)
                    logp10_c = F.log_softmax(lg10_c, dim=-1)
                    p10_c = logp10_c.exp()
            finally:
                for hk in hks_cap:
                    hk.remove()
                set_qwen_attn_impl(model, prev_impl)

            # Precompute top-5% mask per layer for this batch
            in_top5_l: dict[int, Any] = {}
            with torch.inference_mode():
                for li in needed_layers:
                    hi_t = h_in_b[li]
                    ir = torch.rsqrt(hi_t.pow(2).mean(dim=-1, keepdim=True) + fn_eps)
                    l_pre = (hi_t * ir * fn_w.view(1, -1)) @ W_lm_f.T  # [B, V]
                    thr = torch.topk(l_pre, k5, dim=-1).values[:, -1:]  # [B, 1]
                    l_src = torch.gather(l_pre, 1, inp)  # [B, L]
                    in_top5_l[li] = (l_src >= thr) & (am > 0)

                u_raw_b = U_raw_all[inp]    # [B, L, d]
                u_norm_b = U_norm_all[inp]  # [B, L, d]

                for gnm, (li, hs) in head_groups.items():
                    wo_l = layers[li].self_attn.o_proj.weight.detach().float()
                    t5 = in_top5_l[li]  # [B, L]
                    # Compute replacement delta [B, d] for each variant
                    deltas: dict[str, Any] = {v: torch.zeros((B, d_model), dtype=torch.float32, device=dev) for v in variants}
                    t5_att_g = 0.0
                    for hh in hs:
                        mu = mu_o_t[(li, hh)]  # [d]
                        oc = torch.tensor(clean_o[(li, hh)][b0:b1], dtype=torch.float32, device=dev)  # [B, d]
                        ah = a_b[li][:, hh, :]  # [B, L]
                        at5 = ah * t5.float()   # [B, L]
                        w_t5 = at5.sum(dim=-1, keepdim=True)  # [B, 1]
                        t5_att_g += float(w_t5.sum().item()) / len(hs)
                        ys = v_b[li][:, :, hh // 2, :] @ wo_l[:, hh * hd : (hh + 1) * hd].T  # [B, L, d]

                        deltas["meanablate"] += (mu.unsqueeze(0) - oc)
                        for bkey, ub in (("raw", u_raw_b), ("norm", u_norm_b)):
                            proj_lit = (ys * ub).sum(dim=-1).clamp(max=0.0)  # [B, L]
                            o_lit = torch.einsum("bl,bld->bd", at5 * proj_lit, ub) + (1.0 - w_t5) * mu.unsqueeze(0)
                            deltas[f"{bkey}_literal"] += (o_lit - oc)
                            proj_cen = ((ys - mu.view(1, 1, -1)) * ub).sum(dim=-1).clamp(max=0.0)
                            o_cen = mu.unsqueeze(0) + torch.einsum("bl,bld->bd", at5 * proj_cen, ub)
                            deltas[f"{bkey}_centered"] += (o_cen - oc)
                    top5_att_sum[gnm] += t5_att_g

                    for v in variants:
                        dv = deltas[v]
                        def _patch(_m, _a, out, dvec=dv):
                            oc2 = out.clone()
                            oc2[bar, last, :] = (oc2[bar, last, :].float() + dvec).to(oc2.dtype)
                            return oc2
                        hk_p = layers[li].self_attn.o_proj.register_forward_hook(_patch)
                        try:
                            hm = lm(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state[bar, last, :].float()
                        finally:
                            hk_p.remove()
                        lg_m = hm @ W_lm_f.T
                        logp_m = F.log_softmax(lg_m, dim=-1)
                        kl_b = (p_c * (logp_c - logp_m)).sum(dim=-1).clamp(min=0.0).sum().item()
                        kl_full[gnm][v] += float(kl_b)
                        lg10_m = lg_m.index_select(-1, d10_t)
                        logp10_m = F.log_softmax(lg10_m, dim=-1)
                        kl10_b = (p10_c * (logp10_c - logp10_m)).sum(dim=-1).clamp(min=0.0).sum().item()
                        kl_d10[gnm][v] += float(kl10_b)

        res = {}
        for gnm in head_groups:
            km = kl_full[gnm]["meanablate"] / N
            km10 = kl_d10[gnm]["meanablate"] / N
            row: dict[str, Any] = {
                "n": N,
                "mean_attn_in_top5pct": round(top5_att_sum[gnm] / N, 5),
                "kl_full_meanablate": round(km, 6),
                "kl_d10_meanablate": round(km10, 6),
            }
            for v in ("raw_literal", "raw_centered", "norm_literal", "norm_centered"):
                kc = kl_full[gnm][v] / N
                kc10 = kl_d10[gnm][v] / N
                row[f"kl_full_{v}"] = round(kc, 6)
                row[f"share_full_{v}"] = round(1.0 - kc / km, 5) if km > 1e-12 else None
                row[f"share_d10_{v}"] = round(1.0 - kc10 / km10, 5) if km10 > 1e-12 else None
            res[gnm] = row
        return res

    cspa_groups = {
        "L22H7": (22, (7,)),
        "L22H8": (22, (8,)),
        "D_joint": (22, (7, 8)),
        "L21H10": (21, (10,)),
        "CTRL_D_a": (22, (ctrls["CTRL_D_a"][0][1], ctrls["CTRL_D_a"][1][1])),
        "CTRL_D_b": (22, (ctrls["CTRL_D_b"][0][1], ctrls["CTRL_D_b"][1][1])),
    }
    lk_idxs_f = slices["s2a:py_nr"] + slices["s2a:pr_nr"] + slices["s3a:py_nr"] + slices["s3a:pr_nr"]
    ci_idxs_f = slices["cinc:A3"]
    cspa_task_all = run_cspa_tread(lk_idxs_f + ci_idxs_f, cspa_groups)
    cspa_task_lk = run_cspa_tread(lk_idxs_f, cspa_groups)
    cspa_task_ci = run_cspa_tread(ci_idxs_f, cspa_groups)

    # Dataset (2): ordinary text sample from wikitext2_raw_test.json (16 x 128 = 2048 tokens)
    wt2_lines = json.loads((data_dir / "wikitext2_raw_test.json").read_text())
    wt2_text = "\n".join(s for s in wt2_lines if isinstance(s, str) and s.strip())
    wt2_toks = tok.encode(wt2_text, add_special_tokens=False)
    n_blk, blk_len = 16, 128
    wt2_blks = [wt2_toks[i * blk_len : (i + 1) * blk_len] for i in range(n_blk)]
    wt2_groups = {k: v for k, v in cspa_groups.items() if k != "L21H10"}
    # Mean o_h over WT2 blocks
    wt2_o_sum = {(22, hh): torch.zeros(d_model, dtype=torch.float64, device=dev) for hh in (7, 8, ctrls["CTRL_D_a"][0][1], ctrls["CTRL_D_a"][1][1], ctrls["CTRL_D_b"][0][1], ctrls["CTRL_D_b"][1][1])}
    wo22_wt = layers[22].self_attn.o_proj.weight.detach().float()
    def _wt_mu(_m, args):
        z = args[0].view(args[0].shape[0], args[0].shape[1], 16, hd).float()
        for (_, hh) in wt2_o_sum:
            oh = z[:, :, hh, :] @ wo22_wt[:, hh * hd : (hh + 1) * hd].T
            wt2_o_sum[(22, hh)] += oh.double().sum(dim=(0, 1))
    hk_wm = layers[22].self_attn.o_proj.register_forward_pre_hook(_wt_mu)
    with torch.inference_mode():
        for b0 in range(0, n_blk, 4):
            inp = torch.tensor(wt2_blks[b0:b0+4], dtype=torch.long, device=dev)
            _ = lm(input_ids=inp, use_cache=False)
    hk_wm.remove()
    n_wt_pos = n_blk * blk_len
    wt2_mu = {k: (v / n_wt_pos).float() for k, v in wt2_o_sum.items()}

    wt_vars = ("meanablate", "raw_literal", "raw_centered", "norm_literal", "norm_centered")
    wt_kl = {gnm: {v: 0.0 for v in wt_vars} for gnm in wt2_groups}
    wt_t5_att = {gnm: 0.0 for gnm in wt2_groups}
    causal_m = torch.tril(torch.ones((blk_len, blk_len), dtype=torch.bool, device=dev)).unsqueeze(0)
    for b0 in range(0, n_blk, 2):
        inp = torch.tensor(wt2_blks[b0:b0+2], dtype=torch.long, device=dev)
        B, T = inp.shape
        hi_l: list[Any] = []; v_l: list[Any] = []; a_l: list[Any] = []; z_l: list[Any] = []
        prev_impl = set_qwen_attn_impl(model, "eager")
        hk_w = [
            layers[22].register_forward_pre_hook(lambda _m, a: hi_l.append(a[0].float())),
            layers[22].self_attn.v_proj.register_forward_hook(lambda _m, _a, o: v_l.append(o.view(B, T, 8, hd).float())),
            layers[22].self_attn.register_forward_hook(lambda _m, _a, ret: a_l.append(ret[1].float())),
            layers[22].self_attn.o_proj.register_forward_pre_hook(lambda _m, a: z_l.append(a[0].view(B, T, 16, hd).float())),
        ]
        try:
            with torch.inference_mode():
                hc = lm(input_ids=inp, use_cache=False).last_hidden_state.float()
                logp_c = F.log_softmax(hc @ W_lm_f.T, dim=-1)
                p_c = logp_c.exp()
        finally:
            for hk in hk_w:
                hk.remove()
            set_qwen_attn_impl(model, prev_impl)
        with torch.inference_mode():
            hi_t = hi_l[0]
            ir = torch.rsqrt(hi_t.pow(2).mean(dim=-1, keepdim=True) + fn_eps)
            l_pre = (hi_t * ir * fn_w.view(1, 1, -1)) @ W_lm_f.T  # [B, T, V]
            thr = torch.topk(l_pre, k5, dim=-1).values[..., -1:]  # [B, T, 1]
            l_src = torch.gather(l_pre, 2, inp.unsqueeze(1).expand(B, T, T))
            in_t5 = (l_src >= thr) & causal_m  # [B, T, T]
            del l_pre
            u_rb = U_raw_all[inp]
            u_nb = U_norm_all[inp]
            for gnm, (_, hs) in wt2_groups.items():
                deltas_w = {v: torch.zeros((B, T, d_model), dtype=torch.float32, device=dev) for v in wt_vars}
                t5s = 0.0
                for hh in hs:
                    mu = wt2_mu[(22, hh)]
                    oc = z_l[0][:, :, hh, :] @ wo22_wt[:, hh * hd : (hh + 1) * hd].T
                    ah = a_l[0][:, hh, :, :]  # [B, T, T]
                    at5 = ah * in_t5.float()
                    wt5 = at5.sum(dim=-1, keepdim=True)
                    t5s += float(wt5.sum().item()) / len(hs)
                    ys = v_l[0][:, :, hh // 2, :] @ wo22_wt[:, hh * hd : (hh + 1) * hd].T
                    deltas_w["meanablate"] += (mu.view(1, 1, -1) - oc)
                    for bkey, ub in (("raw", u_rb), ("norm", u_nb)):
                        pl = (ys * ub).sum(dim=-1).clamp(max=0.0)
                        o_lit = torch.bmm(at5, pl.unsqueeze(-1) * ub) + (1.0 - wt5) * mu.view(1, 1, -1)
                        deltas_w[f"{bkey}_literal"] += (o_lit - oc)
                        pc = ((ys - mu.view(1, 1, -1)) * ub).sum(dim=-1).clamp(max=0.0)
                        o_cen = mu.view(1, 1, -1) + torch.bmm(at5, pc.unsqueeze(-1) * ub)
                        deltas_w[f"{bkey}_centered"] += (o_cen - oc)
                wt_t5_att[gnm] += t5s
                for v in wt_vars:
                    dv = deltas_w[v]
                    hk_p = layers[22].self_attn.o_proj.register_forward_hook(lambda _m, _a, o, dvec=dv: (o.float() + dvec).to(o.dtype))
                    try:
                        hm = lm(input_ids=inp, use_cache=False).last_hidden_state.float()
                    finally:
                        hk_p.remove()
                    logp_m = F.log_softmax(hm @ W_lm_f.T, dim=-1)
                    wt_kl[gnm][v] += float((p_c * (logp_c - logp_m)).sum(dim=-1).clamp(min=0.0).sum().item())

    cspa_wt2 = {}
    for gnm in wt2_groups:
        km = wt_kl[gnm]["meanablate"] / n_wt_pos
        row = {"n_tokens": n_wt_pos, "mean_attn_in_top5pct": round(wt_t5_att[gnm] / n_wt_pos, 5), "kl_full_meanablate": round(km, 6)}
        for v in ("raw_literal", "raw_centered", "norm_literal", "norm_centered"):
            kc = wt_kl[gnm][v] / n_wt_pos
            row[f"kl_full_{v}"] = round(kc, 6)
            row[f"share_full_{v}"] = round(1.0 - kc / km, 5) if km > 1e-12 else None
        cspa_wt2[gnm] = row

    del U_raw_all, U_norm_all
    torch.cuda.empty_cache()

    f_d_joint_raw_lit = cspa_task_all["D_joint"]["share_full_raw_literal"] or -999.0
    f_h7_raw_lit = cspa_task_all["L22H7"]["share_full_raw_literal"] or -999.0
    f_h8_raw_lit = cspa_task_all["L22H8"]["share_full_raw_literal"] or -999.0
    pass_f = bool(f_d_joint_raw_lit >= 0.50)
    pass_f_any_head = bool(max(f_h7_raw_lit, f_h8_raw_lit) >= 0.50)
    pass_f_norm_lit = bool((cspa_task_all["D_joint"]["share_full_norm_literal"] or -999.0) >= 0.50)
    pass_f_raw_cen = bool((cspa_task_all["D_joint"]["share_full_raw_centered"] or -999.0) >= 0.50)

    print(
        f"  [Part f CSPA (task n=800)] D_joint raw_lit={f_d_joint_raw_lit:.4f} (raw_cen={cspa_task_all['D_joint']['share_full_raw_centered']}, "
        f"norm_lit={cspa_task_all['D_joint']['share_full_norm_literal']}) | "
        f"L22H7={f_h7_raw_lit:.4f} L22H8={f_h8_raw_lit:.4f} | "
        f"CTRL={cspa_task_all['CTRL_D_a']['share_full_raw_literal']}/{cspa_task_all['CTRL_D_b']['share_full_raw_literal']} | "
        f"WT2 D_joint raw_lit={cspa_wt2['D_joint']['share_full_raw_literal']} (cen={cspa_wt2['D_joint']['share_full_raw_centered']})",
        flush=True,
    )

    passes_ae_D = {"a": ab_verdict_D["pass_a"], "b": ab_verdict_D["pass_b"], "c": pass_c, "d": pass_d, "e": pass_e}
    passes_ae_D3 = {"a": ab_verdict_D3["pass_a"], "b": ab_verdict_D3["pass_b"], "c": pass_c, "d": pass_d, "e": pass_e}
    summary_D = decide_cs_summary(passes_ae_D, pass_f)
    summary_D3 = decide_cs_summary(passes_ae_D3, pass_f)
    print(f"  >>> [STEP 2 SUMMARY] D={summary_D['label']} ({summary_D['n_pass_a_to_e']}/5, f={pass_f}, failed={summary_D['failed_parts']}) | D3={summary_D3['label']}", flush=True)

    rep_cs = {
        "status": "OK",
        "experiment": "IS_THE_DAMPER_COPY_SUPPRESSION_MCDOUGALL_AF",
        "authority_ref": "Author Notes 2026-12-06 ~20:40 PT Item 1, ~21:25 PT Step 2, ~21:35 PT Parts c-f (McDougall et al. 2023, arXiv 2310.04625).",
        "model": f"Qwen/Qwen3-0.6B-Base@{REV_Q06}",
        "fp32_readout_note": FP32_NOTE,
        "self_repair_note": SELF_REPAIR_NOTE,
        "open_book_disclaimer": OPEN_BOOK_NOTE,
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "startup_bf16_parity_max_abs_diff": round(par_bf16, 6),
        "seeds": {
            "SEED_CTRL_L22": SEED_CTRL_L22,
            "SEED_CTRL_L21": SEED_CTRL_L21,
            "SEED_RAND_D_06B": SEED_RAND_D_06B,
            "SEED_CSPA_WT2": SEED_CSPA_WT2,
        },
        "heads": {"D": fmt_h(D_HEADS), "D3": fmt_h(D3_HEADS), "choosers": fmt_h(CHOOSER_HEADS), **{k: fmt_h(v) for k, v in ctrls.items()}},
        "ab_primary_split": ab_primary_split,
        "ab_verdict_D3_2040": ab_verdict_D3,
        "ab_verdict_D": ab_verdict_D,
        "summary_verdict_D": summary_D,
        "summary_verdict_D3": summary_D3,
        "part_a_look": part_a_cells,
        "part_b_absent": part_b_splits,
        "part_c_ov_10x10": {
            "pass": pass_c,
            "digit_0_substituted_s2a_count": int(digit_0_added),
            "digit_0_note": "s2a uses digits 1..9; digit 0 uses 200 balanced (50/layout) single-span 0-substituted s2a lookup prompts; 9x9 untouched 1..9 count co-reported.",
            "counts_per_digit": counts_c,
            "vocab_size": V_full,
            "heads": part_c_heads,
        },
        "part_d_qk_unembed_steer": {
            "pass_both_cells_D_mean_raw_WU": pass_d,
            "pass_any_head_any_cell_raw_WU": pass_d_any_head_any_cell,
            "by_basis": part_d,
        },
        "part_e_chooser_dose": {
            "pass_both_cells_t_read_D_sum": pass_e,
            "by_scope": part_e,
        },
        "part_f_cspa": {
            "pass_D_joint_raw_literal": pass_f,
            "pass_any_D_head_raw_literal": pass_f_any_head,
            "pass_D_joint_norm_literal": pass_f_norm_lit,
            "pass_D_joint_raw_centered": pass_f_raw_cen,
            "top5pct_k": k5,
            "vocab_size": V_full,
            "paper_reference_figure": 0.769,
            "task_all_800": cspa_task_all,
            "task_lookups_640": cspa_task_lk,
            "task_cinc_A3_160": cspa_task_ci,
            "wikitext2_2048": cspa_wt2,
        },
        "elapsed_sec": round(time.time() - t_cs, 2),
    }
    Path(args.out_cs).write_text(json.dumps(rep_cs, indent=2) + "\n")
    print(f"[WROTE] {Path(args.out_cs).name} sha={sha256_file(Path(args.out_cs))} ({rep_cs['elapsed_sec']}s)", flush=True)

    # =========================================================================
    # STEP 1 (DAMPER DIAL) & STEP 3 (AIMED BRAKE CEILING) per model (untouched + S2g_NC x3)
    # =========================================================================
    t_db = time.time()
    print("\n=== [STEPS 1 & 3] DAMPER DIAL + AIMED BRAKE CEILING (untouched + S2g_NC s101..103) ===", flush=True)

    dial_groups = {
        "D": D_HEADS,
        "D3": D3_HEADS,
        "CTRL_D_a": ctrls["CTRL_D_a"],
        "CTRL_D_b": ctrls["CTRL_D_b"],
        "CTRL_D3_a": ctrls["CTRL_D3_a"],
        "CTRL_D3_b": ctrls["CTRL_D3_b"],
    }
    brake_groups = {
        "D": D_HEADS,
        "CTRL_D_a": ctrls["CTRL_D_a"],
        "CTRL_D_b": ctrls["CTRL_D_b"],
        "L22H7": ((22, 7),),
        "L22H8": ((22, 8),),
    }
    brake_sl_names = (
        ["s2a:py_nr", "s2a:pr_nr", "s3a:py_nr", "s3a:pr_nr", "lk2_fresh:all"]
        + [f"lk2_fresh:{lay}" for lay in ("python_assign", "prose_ledger", "kv_log", "table_rows")]
        + [f"lk2_fresh:{lay}:{rc}" for lay in ("python_assign", "prose_ledger", "kv_log", "table_rows") for rc in ("not_recent", "recent")]
        + ["cinc:A3", "cinc:A2", "cinc:B", "scope:V1:py_nc", "scope:V2:py_nc"]
    )
    brake_item_set = sorted({i for sn in brake_sl_names for i in slices[sn]}, key=lambda i: len(items[i]["ids"]))
    brake_right_set = [i for i in brake_item_set if items[i]["pos_right"] >= 0]

    dial_models: dict[str, Any] = {}
    brake_models: dict[str, Any] = {}
    arm_list: list[tuple[str, Path | None]] = [("untouched", None)] + [(f"S2g_NC_s{s}", delta_paths[f"S2g_NC_s{s}"]) for s in SEEDS_3]

    for an, dp in arm_list:
        tm0 = time.time()
        if dp is None:
            model.load_state_dict(base_sd_cpu, strict=True)
        else:
            rt_mod.apply_saved_delta(model, base_sd_cpu, dp)
        model.eval()
        set_qwen_attn_impl(model, "sdpa")

        # Shared baseline alpha=1.0 / natural
        p_base = eval_fp32_argmax(lm, W_lm_f, items, all_order, pad_id, dev, bs=32)
        base_sum = summarize_preds(p_base, items, slices, d10_set, all_sl_names)

        # --- Step 1: Dial ---
        dm: dict[str, dict[str, Any]] = {}
        for gnm, ghs in dial_groups.items():
            by_l_g: dict[int, list[int]] = {}
            for li, hi in ghs:
                by_l_g.setdefault(li, []).append(hi)
            dm[gnm] = {"1.0": base_sum}
            for alpha in ALPHAS:
                if alpha == 1.0:
                    continue
                hks = []
                for li, hs in by_l_g.items():
                    def _mk_al(hlist: list[int], al: float):
                        def _pre(_m, args):
                            z = args[0].clone()
                            for hh in hlist:
                                z[:, :, hh * hd : (hh + 1) * hd] *= al
                            return (z,) + args[1:]
                        return _pre
                    hks.append(layers[li].self_attn.o_proj.register_forward_pre_hook(_mk_al(hs, alpha)))
                try:
                    pa_pred = eval_fp32_argmax(lm, W_lm_f, items, all_order, pad_id, dev, bs=32)
                finally:
                    for hk in hks:
                        hk.remove()
                dm[gnm][str(alpha)] = summarize_preds(pa_pred, items, slices, d10_set, all_sl_names)
        dial_models[an] = dm

        # --- Step 3: Aimed brake ceiling ---
        bm: dict[str, dict[str, Any]] = {"natural": {sn: base_sum[sn] for sn in brake_sl_names}}
        sa22 = layers[22].self_attn
        for gnm, ghs in brake_groups.items():
            hlist = [hi for _, hi in ghs]
            bm[gnm] = {}
            for cond in ("wrong", "right", "first_tok"):
                order_c = brake_right_set if cond == "right" else brake_item_set
                sl_c = [sn for sn in brake_sl_names if not sn.startswith("cinc:")] if cond == "right" else brake_sl_names
                preds_c = np.full(len(items), -1, dtype=np.int64)
                v_hold: list[Any] = []
                cur_last_b: Any = None
                cur_tgt_b: Any = None

                def _cap_vb(_m, _a, out):
                    v_hold.append(out.view(out.shape[0], out.shape[1], 8, hd))

                def _ovr_b(_m, args):
                    z = args[0].clone()
                    vv = v_hold[-1]
                    bar = torch.arange(z.shape[0], device=z.device)
                    for hh in hlist:
                        z[bar, cur_last_b, hh * hd : (hh + 1) * hd] = vv[bar, cur_tgt_b, hh // 2, :]
                    return (z,) + args[1:]

                hk1 = sa22.v_proj.register_forward_hook(_cap_vb)
                hk2 = sa22.o_proj.register_forward_pre_hook(_ovr_b)
                try:
                    with torch.inference_mode():
                        for b0 in range(0, len(order_c), 32):
                            bidxs = order_c[b0 : b0 + 32]
                            inp, am, last = make_right_padded([items[i]["ids"] for i in bidxs], pad_id, dev)
                            cur_last_b = last
                            if cond == "wrong":
                                cur_tgt_b = torch.tensor([items[i]["pos_wrong"] for i in bidxs], dtype=torch.long, device=dev)
                            elif cond == "right":
                                cur_tgt_b = torch.tensor([items[i]["pos_right"] for i in bidxs], dtype=torch.long, device=dev)
                            else:
                                cur_tgt_b = torch.zeros(len(bidxs), dtype=torch.long, device=dev)
                            v_hold.clear()
                            hout = lm(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state
                            hr = hout[torch.arange(len(bidxs), device=dev), last, :].float()
                            top1 = (hr @ W_lm_f.T).argmax(dim=-1).cpu().numpy()
                            for bi, ii in enumerate(bidxs):
                                preds_c[ii] = int(top1[bi])
                finally:
                    hk1.remove(); hk2.remove()
                bm[gnm][cond] = summarize_preds(preds_c, items, slices, d10_set, sl_c)
        brake_models[an] = bm

        print(
            f"  [{an:12s}] ({time.time()-tm0:.1f}s) "
            f"dial D 2a_pr={[dm['D'][str(a)]['s2a:pr_nr']['acc'] for a in ALPHAS]} "
            f"cIncA3={[dm['D'][str(a)]['cinc:A3']['acc'] for a in ALPHAS]} | "
            f"brake D 2a_py nat={base_sum['s2a:py_nr']['acc']:.4f} w={bm['D']['wrong']['s2a:py_nr']['acc']:.4f} "
            f"r={bm['D']['right']['s2a:py_nr']['acc']:.4f} t0={bm['D']['first_tok']['s2a:py_nr']['acc']:.4f} | "
            f"2a_pr t0={bm['D']['first_tok']['s2a:pr_nr']['acc']:.4f}",
            flush=True,
        )

    # Restore untouched before unload
    model.load_state_dict(base_sd_cpu, strict=True)
    del model, lm, layers, norm, lm_head, W_lm, W_lm_f, W_d10_f, base_sd_cpu
    gc.collect()
    torch.cuda.empty_cache()

    # Build S2g_NC 3-seed mean curves (Dial & Brake)
    dial_s2g_mean: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for gnm in dial_groups:
        dial_s2g_mean[gnm] = {}
        for a in ALPHAS:
            ak = str(a)
            dial_s2g_mean[gnm][ak] = {}
            for sn in all_sl_names:
                ks = dial_models["S2g_NC_s101"][gnm][ak][sn].keys()
                dial_s2g_mean[gnm][ak][sn] = {
                    mk: round(float(np.mean([dial_models[f"S2g_NC_s{s}"][gnm][ak][sn][mk] for s in SEEDS_3])), 5)
                    for mk in ks
                }

    # Step 1 verdicts on untouched model (D primary, D3 companion; s2a:pr_nr & s3a:pr_nr vs cinc:A3)
    ud = dial_models["untouched"]
    dial_verdicts = {}
    for gnm, ca_k, cb_k in (("D", "CTRL_D_a", "CTRL_D_b"), ("D3", "CTRL_D3_a", "CTRL_D3_b")):
        for pr_cell in ("s2a:pr_nr", "s3a:pr_nr"):
            dial_verdicts[f"{gnm}|{pr_cell}"] = decide_dial_verdict(
                {a: ud[gnm][str(a)][pr_cell]["acc"] for a in ALPHAS},
                {a: ud[gnm][str(a)]["cinc:A3"]["acc"] for a in ALPHAS},
                {a: ud[ca_k][str(a)][pr_cell]["acc"] for a in ALPHAS},
                {a: ud[cb_k][str(a)][pr_cell]["acc"] for a in ALPHAS},
                {a: ud[ca_k][str(a)]["cinc:A3"]["acc"] for a in ALPHAS},
                {a: ud[cb_k][str(a)]["cinc:A3"]["acc"] for a in ALPHAS},
            )
    print(f"  >>> [STEP 1 DIAL VERDICTS] { {k: v['label'] for k, v in dial_verdicts.items()} }", flush=True)

    rep_dial = {
        "status": "OK",
        "experiment": "TRAIN_THE_DAMPERS_STEP1_DAMPER_DIAL",
        "authority_ref": "Author Note 2026-12-06 ~21:25 PT Step 1 (DAMPER DIAL).",
        "model": f"Qwen/Qwen3-0.6B-Base@{REV_Q06}",
        "fp32_readout_note": FP32_NOTE,
        "self_repair_note": SELF_REPAIR_NOTE,
        "open_book_disclaimer": OPEN_BOOK_NOTE,
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "startup_bf16_parity_max_abs_diff": round(par_bf16, 6),
        "seeds": {"SEED_CTRL_L22": SEED_CTRL_L22, "SEED_CTRL_L21": SEED_CTRL_L21},
        "alphas": list(ALPHAS),
        "groups": {k: fmt_h(v) for k, v in dial_groups.items()},
        "delta_sha256s": delta_shas,
        "primary_verdict": dial_verdicts["D|s2a:pr_nr"],
        "verdicts_untouched": dial_verdicts,
        "s2g_nc_3seed_mean_no_label": dial_s2g_mean,
        "per_model": dial_models,
        "elapsed_sec": round(time.time() - t_db, 2),
    }
    Path(args.out_dial).write_text(json.dumps(rep_dial, indent=2) + "\n")
    print(f"[WROTE] {Path(args.out_dial).name} sha={sha256_file(Path(args.out_dial))}", flush=True)

    # Step 3 verdict on untouched s2a:py_nr (+ s3a:py_nr & S2g_NC 3-seed mean companion)
    ub = brake_models["untouched"]
    bv_2a = decide_brake_verdict(
        ub["natural"]["s2a:py_nr"]["acc"],
        ub["D"]["wrong"]["s2a:py_nr"]["acc"],
        ub["CTRL_D_a"]["wrong"]["s2a:py_nr"]["acc"],
        ub["CTRL_D_b"]["wrong"]["s2a:py_nr"]["acc"],
    )
    bv_3a = decide_brake_verdict(
        ub["natural"]["s3a:py_nr"]["acc"],
        ub["D"]["wrong"]["s3a:py_nr"]["acc"],
        ub["CTRL_D_a"]["wrong"]["s3a:py_nr"]["acc"],
        ub["CTRL_D_b"]["wrong"]["s3a:py_nr"]["acc"],
    )
    brake_s2g_mean: dict[str, Any] = {
        "natural": {
            sn: {mk: round(float(np.mean([brake_models[f"S2g_NC_s{s}"]["natural"][sn][mk] for s in SEEDS_3])), 5)
                 for mk in brake_models["S2g_NC_s101"]["natural"][sn]}
            for sn in brake_sl_names
        }
    }
    for gnm in brake_groups:
        brake_s2g_mean[gnm] = {}
        for cond in ("wrong", "right", "first_tok"):
            sl_c = list(brake_models["S2g_NC_s101"][gnm][cond].keys())
            brake_s2g_mean[gnm][cond] = {
                sn: {mk: round(float(np.mean([brake_models[f"S2g_NC_s{s}"][gnm][cond][sn][mk] for s in SEEDS_3])), 5)
                     for mk in brake_models["S2g_NC_s101"][gnm][cond][sn]}
                for sn in sl_c
            }

    print(f"  >>> [STEP 3 BRAKE VERDICT] 2a_py={bv_2a['label']} (d={bv_2a['d_wrong_D']:+.4f}, vs_ctrl={bv_2a['d_beyond_max_ctrl']:+.4f}) | 3a_py={bv_3a['label']}", flush=True)

    rep_brake = {
        "status": "OK",
        "experiment": "TRAIN_THE_DAMPERS_STEP3_AIMED_BRAKE_CEILING",
        "authority_ref": "Author Note 2026-12-06 ~21:25 PT Step 3 (AIMED BRAKE CEILING).",
        "model": f"Qwen/Qwen3-0.6B-Base@{REV_Q06}",
        "fp32_readout_note": FP32_NOTE,
        "self_repair_note": SELF_REPAIR_NOTE,
        "open_book_disclaimer": OPEN_BOOK_NOTE,
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "startup_bf16_parity_max_abs_diff": round(par_bf16, 6),
        "seeds": {"SEED_CTRL_L22": SEED_CTRL_L22},
        "groups": {k: fmt_h(v) for k, v in brake_groups.items()},
        "delta_sha256s": delta_shas,
        "primary_verdict_2a_py_nr": bv_2a,
        "companion_verdict_3a_py_nr": bv_3a,
        "s2g_nc_3seed_mean_no_label": brake_s2g_mean,
        "per_model": brake_models,
        "elapsed_sec": round(time.time() - t_db, 2),
        "total_script_elapsed_sec": round(time.time() - t_all, 2),
    }
    Path(args.out_brake).write_text(json.dumps(rep_brake, indent=2) + "\n")
    print(f"[WROTE] {Path(args.out_brake).name} sha={sha256_file(Path(args.out_brake))} | total={rep_brake['total_script_elapsed_sec']}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self-test", "run"), required=True)
    ap.add_argument("--hf-hub", type=str, default=str(default_hf_hub()))
    ap.add_argument("--ckpt-dir", type=str, default=str(default_ckpt_dir()))
    ap.add_argument("--data-dir", type=str, default=str(default_data_dir()))
    ap.add_argument("--out-dial", type=str, default=str(OUT_DIAL))
    ap.add_argument("--out-cs", type=str, default=str(OUT_CS))
    ap.add_argument("--out-brake", type=str, default=str(OUT_BRAKE))
    args = ap.parse_args()
    if args.mode == "self-test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
