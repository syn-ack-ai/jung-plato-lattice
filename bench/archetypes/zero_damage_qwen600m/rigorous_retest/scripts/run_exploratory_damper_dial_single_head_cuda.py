#!/usr/bin/env python3
"""DAMPER DIAL, ONE HEAD AT A TIME on Qwen3-0.6B-Base (AUTHOR'S NOTE 2026-12-07 ~06:30 PT).

Reuses the exact Step 1 dial dataset, cell list, seed-20261312 L22 controls,
fp32 read-out, and o_proj pre-hook scaling from:
  run_exploratory_damper_steps123_06b_cuda.py (commit cfb4b98).

- Models: untouched Qwen3-0.6B-Base (@da87bfb608c14b7cf20ba1ce41287e8de496c0cd)
  and S2g_NC (3 seeds: s101, s102, s103).
- Single-head sweep: L22H7 alone and L22H8 alone over alpha in {0, 0.5, 1, 1.5, 2, 3},
  with the other head left at 1.0.
- Controls: one random L22 head per Step 1 control pair (CTRL_a = L22H5 from CTRL_D_a,
  CTRL_b = L22H11 from CTRL_D_b; drawn deterministically by SEED_CTRL_L22 = 20261312).
- Anchors: pair D = {L22H7, L22H8} at (0, 0) and (3, 3) to cross-check Step 1 cfb4b98
  baselines (pr_nr a0 = 0.79375, cInc A3 a3 = 0.80000) and compute exact 2x2 marginal
  downstream logit deltas.
- Registered shares (untouched):
    prose_share = (s2a:pr_nr at alpha=0 - 0.6312) / (0.7937 - 0.6312)
    sum_share   = (cinc:A3   at alpha=3 - 0.2500) / (0.8000 - 0.2500)
  (Exact 1/160 anchor constants 0.63125 / 0.79375 also co-reported.)
- Registered verdict:
    SPLIT_BY_HEAD if one head has prose_share >= 0.6 and sum_share <= 0.4 and the other
      the reverse (prose_share <= 0.4 and sum_share >= 0.6);
    SHARED if all four shares lie in [0.3, 0.7];
    MIXED otherwise.
- Reports L22H7's push with L22H8 at 0 (both direct linear c10 through final_norm RMS
  captured under L22H8=0 vs L22H8=1, asserting exact z22_h7 invariance, AND exact
  downstream marginal c10 logit delta c10(1,0) - c10(0,0) vs c10(1,1) - c10(0,1);
  symmetric L22H8 stats co-reported).
- If SPLIT_BY_HEAD, runs one additional pass across all cells (untouched + S2g_NC x3)
  with each head set to its own best untouched setting.

Naming lock: "L22H7 follows the pick; L22H8 has its own aim".
Exploratory, forward-only, zero paper/ edits, zero raw text stored in JSON.
Single-token accuracy uses the fp32 read-out, which matches fp64 on 400 of 400 items;
the bf16 read-out matches on 379 (bs=32).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_damper_steps123_06b_cuda as s123_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_qwen06b_chooser_retrain as rt_mod  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REV_Q06 = s123_mod.REV_Q06
SEEDS_3 = s123_mod.SEEDS_3
ALPHAS = s123_mod.ALPHAS

V4_DIR = SCRIPT_DIR.parent / "v4_reasoning_unlock"
OUT_JSON = V4_DIR / "exploratory_damper_dial_single_head_report.json"

# Registered truncated constants verbatim from AUTHOR'S NOTE 2026-12-07 ~06:30 PT
REG_PR_BASE = 0.6312
REG_PR_A0_PAIR = 0.7937
REG_CI_BASE = 0.2500
REG_CI_A3_PAIR = 0.8000

# Exact 1/160 Step 1 cfb4b98 constants (co-reported)
EXACT_PR_BASE = 0.63125
EXACT_PR_A0_PAIR = 0.79375
EXACT_CI_BASE = 0.25000
EXACT_CI_A3_PAIR = 0.80000

FP32_NOTE = (
    "Single-token accuracy uses the fp32 read-out, which matches fp64 on 400 of 400 items; "
    "the bf16 read-out matches on 379 (bs=32)."
)
SELF_REPAIR_NOTE = (
    "Single-head and pair zeroing effects are lower bounds on direct contribution whenever "
    "downstream layers (L23..L27) partially self-repair."
)
OPEN_BOOK_NOTE = (
    "OPEN-BOOK SCORES ONLY: all accuracy numbers measure closed-context single-token readout "
    "with the relevant facts present in the prompt."
)
NAMING_LOCK = "L22H7 follows the pick; L22H8 has its own aim"
REFEREE_PRED = (
    "SPLIT_BY_HEAD, with L22H8 carrying the prose cost and L22H7 the gain on sums."
)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_single_head_controls() -> dict[str, tuple[tuple[int, int], ...]]:
    """One random L22 head per Step 1 control pair (sorted first element, SEED_CTRL_L22=20261312)."""
    c = s123_mod.build_controls()
    return {
        "CTRL_a": (c["CTRL_D_a"][0],),
        "CTRL_b": (c["CTRL_D_b"][0],),
    }


def compute_shares(
    pr_a0: float,
    ci_a3: float,
    pr_base: float,
    pr_pair: float,
    ci_base: float,
    ci_pair: float,
) -> dict[str, float]:
    ps = (pr_a0 - pr_base) / (pr_pair - pr_base)
    ss = (ci_a3 - ci_base) / (ci_pair - ci_base)
    return {
        "pr_nr_a0": round(float(pr_a0), 6),
        "cinc_a3_a3": round(float(ci_a3), 6),
        "prose_share": round(float(ps), 6),
        "sum_share": round(float(ss), 6),
    }


def decide_single_head_verdict(
    pr_h7_a0: float,
    ci_h7_a3: float,
    pr_h8_a0: float,
    ci_h8_a3: float,
    pr_base: float = REG_PR_BASE,
    pr_pair: float = REG_PR_A0_PAIR,
    ci_base: float = REG_CI_BASE,
    ci_pair: float = REG_CI_A3_PAIR,
) -> dict[str, Any]:
    s7 = compute_shares(pr_h7_a0, ci_h7_a3, pr_base, pr_pair, ci_base, ci_pair)
    s8 = compute_shares(pr_h8_a0, ci_h8_a3, pr_base, pr_pair, ci_base, ci_pair)
    ps7, ss7 = (pr_h7_a0 - pr_base) / (pr_pair - pr_base), (ci_h7_a3 - ci_base) / (ci_pair - ci_base)
    ps8, ss8 = (pr_h8_a0 - pr_base) / (pr_pair - pr_base), (ci_h8_a3 - ci_base) / (ci_pair - ci_base)

    h8_prose_h7_sum = (ps8 >= 0.6) and (ss8 <= 0.4) and (ps7 <= 0.4) and (ss7 >= 0.6)
    h7_prose_h8_sum = (ps7 >= 0.6) and (ss7 <= 0.4) and (ps8 <= 0.4) and (ss8 >= 0.6)
    all_shared = all(0.3 <= x <= 0.7 for x in (ps7, ss7, ps8, ss8))

    if h8_prose_h7_sum:
        label = "SPLIT_BY_HEAD"
        assignment = {"prose_head": "L22H8", "sum_head": "L22H7", "matches_referee_direction": True}
    elif h7_prose_h8_sum:
        label = "SPLIT_BY_HEAD"
        assignment = {"prose_head": "L22H7", "sum_head": "L22H8", "matches_referee_direction": False}
    elif all_shared:
        label = "SHARED"
        assignment = None
    else:
        label = "MIXED"
        assignment = None

    worse_flag = (ps7 < 0.0) and (ps8 < 0.0) and (ss7 < 0.0) and (ss8 < 0.0)
    return {
        "label": label,
        "assignment": assignment,
        "prediction": REFEREE_PRED,
        "matches_referee_label": label == "SPLIT_BY_HEAD",
        "constants": {
            "pr_base": pr_base,
            "pr_a0_pair": pr_pair,
            "pr_denom": round(pr_pair - pr_base, 6),
            "ci_base": ci_base,
            "ci_a3_pair": ci_pair,
            "ci_denom": round(ci_pair - ci_base, 6),
        },
        "L22H7": s7,
        "L22H8": s8,
        "prose_share_sum": round(float(ps7 + ps8), 6),
        "sum_share_sum": round(float(ss7 + ss8), 6),
        "worse_diagnostic_all_shares_negative": bool(worse_flag),
    }


def pick_best_alpha(
    group_sweep: dict[str, dict[str, dict[str, float]]],
    primary_cell: str,
    tie_cell: str,
) -> float:
    """Pick alpha in ALPHAS maximizing primary_cell acc; tie-break tie_cell acc, then smallest |alpha-1|."""
    best_a = 1.0
    best_key = (-1.0, -1.0, -999.0)
    for a in ALPHAS:
        row = group_sweep[str(float(a))]
        key = (float(row[primary_cell]["acc"]), float(row[tie_cell]["acc"]), -abs(float(a) - 1.0))
        if key > best_key:
            best_key = key
            best_a = float(a)
    return best_a


def c10_center(x: np.ndarray) -> np.ndarray:
    """Center [..., 10] digit logits over the 10 digits."""
    return x - x.mean(axis=-1, keepdims=True)


def summarize_push_for_slice(
    idxs: list[int],
    ans_d: np.ndarray,
    comp_d: np.ndarray,
    l21_top1_d: np.ndarray,
    lin_h7_h8_1: np.ndarray,
    lin_h7_h8_0: np.ndarray,
    lin_h8_h7_1: np.ndarray,
    lin_h8_h7_0: np.ndarray,
    lg10_11: np.ndarray,
    lg10_01: np.ndarray,
    lg10_10: np.ndarray,
    lg10_00: np.ndarray,
    ir_11: np.ndarray,
    ir_10: np.ndarray,
    ir_01: np.ndarray,
    u7_norm: np.ndarray,
    u8_norm: np.ndarray,
) -> dict[str, Any]:
    ix = np.asarray(idxs, dtype=np.int64)
    ad = ans_d[ix]
    cd = comp_d[ix]
    ld = l21_top1_d[ix]
    ar = np.arange(len(ix))

    def _agg_raw_and_c10(mat10: np.ndarray) -> dict[str, float]:
        sub = mat10[ix]
        c = c10_center(sub)
        ca = c[ar, ad]
        cc = c[ar, cd]
        cl = c[ar, ld]
        # mean over remaining 8 digits (when ad != cd)
        csum = c.sum(axis=-1)
        co = np.where(ad != cd, (csum - ca - cc) / 8.0, (csum - ca) / 9.0)
        ra = sub[ar, ad]
        rc = sub[ar, cd]
        return {
            "c10_ans": round(float(ca.mean()), 5),
            "c10_comp": round(float(cc.mean()), 5),
            "c10_diff_ans_minus_comp": round(float((ca - cc).mean()), 5),
            "c10_other_mean": round(float(co.mean()), 5),
            "c10_l21_lens_first": round(float(cl.mean()), 5),
            "raw_ans": round(float(ra.mean()), 5),
            "raw_comp": round(float(rc.mean()), 5),
        }

    ex_h7_given_h8_1 = lg10_11 - lg10_01
    ex_h7_given_h8_0 = lg10_10 - lg10_00
    ex_h8_given_h7_1 = lg10_11 - lg10_10
    ex_h8_given_h7_0 = lg10_01 - lg10_00

    # Interaction = exact_h7(h8=0) - exact_h7(h8=1) = exact_h8(h7=0) - exact_h8(h7=1)
    inter = ex_h7_given_h8_0 - ex_h7_given_h8_1

    return {
        "n": int(len(ix)),
        "rms_inv_11": round(float(ir_11[ix].mean()), 6),
        "rms_inv_10": round(float(ir_10[ix].mean()), 6),
        "rms_inv_01": round(float(ir_01[ix].mean()), 6),
        "rms_ratio_h8_0_over_1": round(float((ir_10[ix] / ir_11[ix]).mean()), 6),
        "rms_ratio_h7_0_over_1": round(float((ir_01[ix] / ir_11[ix]).mean()), 6),
        "u7_l2_norm": round(float(u7_norm[ix].mean()), 4),
        "u8_l2_norm": round(float(u8_norm[ix].mean()), 4),
        "L22H7_linear_with_L22H8_at_1": _agg_raw_and_c10(lin_h7_h8_1),
        "L22H7_linear_with_L22H8_at_0": _agg_raw_and_c10(lin_h7_h8_0),
        "L22H7_exact_marginal_with_L22H8_at_1": _agg_raw_and_c10(ex_h7_given_h8_1),
        "L22H7_exact_marginal_with_L22H8_at_0": _agg_raw_and_c10(ex_h7_given_h8_0),
        "L22H8_linear_with_L22H7_at_1": _agg_raw_and_c10(lin_h8_h7_1),
        "L22H8_linear_with_L22H7_at_0": _agg_raw_and_c10(lin_h8_h7_0),
        "L22H8_exact_marginal_with_L22H7_at_1": _agg_raw_and_c10(ex_h8_given_h7_1),
        "L22H8_exact_marginal_with_L22H7_at_0": _agg_raw_and_c10(ex_h8_given_h7_0),
        "exact_interaction_h8_0_minus_h8_1": _agg_raw_and_c10(inter),
    }


def mode_self_test() -> None:
    ctrls = build_single_head_controls()
    assert ctrls == {"CTRL_a": ((22, 5),), "CTRL_b": ((22, 11),)}, ctrls

    # SPLIT_BY_HEAD: L22H8 prose, L22H7 sum (matches referee)
    v1 = decide_single_head_verdict(
        pr_h7_a0=0.65, ci_h7_a3=0.70,
        pr_h8_a0=0.77, ci_h8_a3=0.35,
    )
    assert v1["label"] == "SPLIT_BY_HEAD" and v1["assignment"]["prose_head"] == "L22H8"
    assert v1["assignment"]["matches_referee_direction"] is True

    # SPLIT_BY_HEAD reversed: L22H7 prose, L22H8 sum
    v2 = decide_single_head_verdict(
        pr_h7_a0=0.78, ci_h7_a3=0.30,
        pr_h8_a0=0.64, ci_h8_a3=0.72,
    )
    assert v2["label"] == "SPLIT_BY_HEAD" and v2["assignment"]["prose_head"] == "L22H7"
    assert v2["assignment"]["matches_referee_direction"] is False

    # SHARED: all four in [0.3, 0.7]
    v3 = decide_single_head_verdict(
        pr_h7_a0=0.6312 + 0.5 * 0.1625, ci_h7_a3=0.25 + 0.5 * 0.55,
        pr_h8_a0=0.6312 + 0.5 * 0.1625, ci_h8_a3=0.25 + 0.5 * 0.55,
    )
    assert v3["label"] == "SHARED", v3

    # MIXED: one head does both
    v4 = decide_single_head_verdict(
        pr_h7_a0=0.79, ci_h7_a3=0.78,
        pr_h8_a0=0.6312, ci_h8_a3=0.25,
    )
    assert v4["label"] == "MIXED", v4

    # Boundary exact 0.6 / 0.4
    v5 = decide_single_head_verdict(
        pr_h7_a0=0.6312 + 0.4 * 0.1625, ci_h7_a3=0.25 + 0.6 * 0.55,
        pr_h8_a0=0.6312 + 0.6 * 0.1625, ci_h8_a3=0.25 + 0.4 * 0.55,
    )
    assert v5["label"] == "SPLIT_BY_HEAD", v5

    # Exact negative worse diagnostic
    v6 = decide_single_head_verdict(
        pr_h7_a0=0.50, ci_h7_a3=0.10,
        pr_h8_a0=0.50, ci_h8_a3=0.10,
    )
    assert v6["label"] == "MIXED" and v6["worse_diagnostic_all_shares_negative"] is True

    # Tie-breaker on pick_best_alpha
    fake_sw = {
        str(float(a)): {
            "s2a:pr_nr": {"acc": 0.75 if a in (0.0, 0.5) else 0.60},
            "cinc:A3": {"acc": 0.20 if a == 0.0 else 0.25},
        }
        for a in ALPHAS
    }
    assert pick_best_alpha(fake_sw, "s2a:pr_nr", "cinc:A3") == 0.5

    # Centering property
    arr = np.arange(20, dtype=np.float32).reshape(2, 10)
    cc = c10_center(arr)
    assert np.allclose(cc.mean(axis=-1), 0.0, atol=1e-6)

    print("SELF_TEST_PASS")


def eval_with_l22_scales(
    lm: Any,
    layers: Any,
    norm: Any,
    W_lm_f: Any,
    W_d10_f: Any,
    fn_w: Any,
    fn_eps: float,
    hd: int,
    items: list[dict[str, Any]],
    order: list[int],
    pad_id: int,
    device: Any,
    head_scales: dict[int, float],
    capture_corner: bool = False,
    capture_l21_lens: bool = False,
    bs: int = 32,
) -> dict[str, Any]:
    """Exact fp32 read-out argmax with optional L22 o_proj pre-hook scaling & corner stats."""
    import torch

    n_tot = len(items)
    preds = np.full(n_tot, -1, dtype=np.int64)
    lg10 = np.empty((n_tot, 10), dtype=np.float32) if capture_corner else None
    inv_rms = np.empty((n_tot,), dtype=np.float32) if capture_corner else None
    z22_h7 = np.empty((n_tot, hd), dtype=np.float32) if capture_corner else None
    z22_h8 = np.empty((n_tot, hd), dtype=np.float32) if capture_corner else None
    l21_top1_d = np.full((n_tot,), -1, dtype=np.int64) if capture_l21_lens else None

    cur_last: Any = None
    cur_bidxs: list[int] = []
    hks: list[Any] = []

    if head_scales or capture_corner:
        def _o_pre(_m: Any, args: tuple[Any, ...]) -> tuple[Any, ...] | None:
            z_in = args[0]
            if capture_corner:
                bar = torch.arange(z_in.shape[0], device=z_in.device)
                zt = z_in[bar, cur_last, :]
                z7_np = zt[:, 7 * hd : 8 * hd].float().cpu().numpy()
                z8_np = zt[:, 8 * hd : 9 * hd].float().cpu().numpy()
                for bi, ii in enumerate(cur_bidxs):
                    z22_h7[ii] = z7_np[bi]
                    z22_h8[ii] = z8_np[bi]
            if head_scales:
                z = z_in.clone()
                for hh, al in head_scales.items():
                    if al != 1.0:
                        z[:, :, hh * hd : (hh + 1) * hd] *= al
                return (z,) + args[1:]
            return None

        hks.append(layers[22].self_attn.o_proj.register_forward_pre_hook(_o_pre))

    if capture_corner:
        def _fn_hk(_m: Any, args: tuple[Any, ...], _out: Any) -> None:
            x = args[0]
            bar = torch.arange(x.shape[0], device=x.device)
            xt = x[bar, cur_last, :].float()
            ir = torch.rsqrt(xt.pow(2).mean(dim=-1) + fn_eps).cpu().numpy()
            for bi, ii in enumerate(cur_bidxs):
                inv_rms[ii] = ir[bi]

        hks.append(norm.register_forward_hook(_fn_hk))

    if capture_l21_lens:
        def _l22_in(_m: Any, args: tuple[Any, ...]) -> None:
            x = args[0]
            bar = torch.arange(x.shape[0], device=x.device)
            xt = x[bar, cur_last, :].float()
            ir = torch.rsqrt(xt.pow(2).mean(dim=-1, keepdim=True) + fn_eps)
            xn = xt * ir * fn_w.view(1, -1)
            d_lg = xn @ W_d10_f.T
            topd = d_lg.argmax(dim=-1).cpu().numpy()
            for bi, ii in enumerate(cur_bidxs):
                l21_top1_d[ii] = int(topd[bi])

        hks.append(layers[22].register_forward_pre_hook(_l22_in))

    try:
        with torch.inference_mode():
            for b0 in range(0, len(order), bs):
                cur_bidxs = order[b0 : b0 + bs]
                inp, am, cur_last = s123_mod.make_right_padded(
                    [items[i]["ids"] for i in cur_bidxs], pad_id, device
                )
                hout = lm(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state
                bar = torch.arange(len(cur_bidxs), device=device)
                hr = hout[bar, cur_last, :].float()
                lg = hr @ W_lm_f.T
                top1 = lg.argmax(dim=-1).cpu().numpy()
                for bi, ii in enumerate(cur_bidxs):
                    preds[ii] = int(top1[bi])
                if capture_corner:
                    l10 = (hr @ W_d10_f.T).cpu().numpy()
                    for bi, ii in enumerate(cur_bidxs):
                        lg10[ii] = l10[bi]
    finally:
        for hk in hks:
            hk.remove()

    out: dict[str, Any] = {"preds": preds}
    if capture_corner:
        out["lg10"] = lg10
        out["inv_rms"] = inv_rms
        out["z22_h7"] = z22_h7
        out["z22_h8"] = z22_h8
    if capture_l21_lens:
        out["l21_top1_d"] = l21_top1_d
    return out


def mode_run(args: argparse.Namespace) -> None:
    t0 = time.time()
    import torch
    from transformers import AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    script_sha = sha256_file(Path(__file__).resolve())
    s123_sha = sha256_file(Path(s123_mod.__file__).resolve())

    hf_hub = Path(args.hf_hub)
    ckpt_dir = Path(args.ckpt_dir)
    snap = hf_hub / "models--Qwen--Qwen3-0.6B-Base" / "snapshots" / REV_Q06
    assert snap.exists(), f"Missing snapshot: {snap}"

    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    d10_tids = [int(tok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)]
    d10_set = set(d10_tids)
    tid_to_d = {tid: d for d, tid in enumerate(d10_tids)}

    ctrls = build_single_head_controls()
    dial_groups: dict[str, tuple[tuple[int, int], ...]] = {
        "L22H7": ((22, 7),),
        "L22H8": ((22, 8),),
        "CTRL_a": ctrls["CTRL_a"],
        "CTRL_b": ctrls["CTRL_b"],
    }
    print(f"[GROUPS] { {k: s123_mod.fmt_h(v) for k, v in dial_groups.items()} }", flush=True)

    items, slices, _ = s123_mod.build_datasets(tok, d10_tids)
    all_order = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))
    all_sl_names = sorted(slices.keys())
    digit_sl_names = [sn for sn in all_sl_names if items[slices[sn][0]]["is_digit_cell"]]

    # Hash exact prompt token IDs & targets (zero raw text)
    h_prom = hashlib.sha256()
    for it in items:
        h_prom.update(bytes(f"{it['ids']}|{it['ans_tid']}|{it['comp_tid']}\n", "utf-8"))
    prompts_sha = h_prom.hexdigest()
    print(
        f"[DATA] total_items={len(items)} slices={len(all_sl_names)} "
        f"digit_slices={len(digit_sl_names)} prompts_sha256={prompts_sha[:16]}...",
        flush=True,
    )

    ans_d = np.array([tid_to_d.get(int(it["ans_tid"]), 0) for it in items], dtype=np.int64)
    comp_d = np.array([tid_to_d.get(int(it["comp_tid"]), 0) for it in items], dtype=np.int64)

    delta_paths = {f"S2g_NC_s{s}": ckpt_dir / f"delta_S2g_NC_s{s}.pt" for s in SEEDS_3}
    delta_shas: dict[str, str] = {}
    for k, dp in delta_paths.items():
        assert dp.exists(), f"Missing delta: {dp}"
        delta_shas[k] = sha256_file(dp)

    # Load Qwen3-0.6B-Base ONCE
    model, lm, layers, norm, lm_head, _ = gc_mod.load_base_model(snap, "qwen3")
    model.eval()
    s123_mod.set_qwen_attn_impl(model, "sdpa")
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    W_lm_f = W_lm.float()
    d_model = int(W_lm_f.shape[1])
    W_d10_f = W_lm_f.index_select(0, torch.tensor(d10_tids, dtype=torch.long, device=dev))
    fn_w = norm.weight.detach().float()
    fn_eps = float(getattr(norm, "eps", getattr(norm, "variance_epsilon", 1e-6)))
    hd = int(layers[22].self_attn.head_dim)
    assert hd == 128 and d_model == 1024

    base_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Startup exact bf16 parity check
    with torch.inference_mode():
        pi, pa, pl = s123_mod.make_right_padded([items[0]["ids"], items[1]["ids"]], pad_id, dev)
        bar2 = torch.arange(2, device=dev)
        rl = model(input_ids=pi, attention_mask=pa, use_cache=False).logits[bar2, pl, :]
        hl = lm(input_ids=pi, attention_mask=pa, use_cache=False).last_hidden_state[bar2, pl, :]
        ml = hl @ W_lm.T
        bf16_max = float((rl - ml).abs().max().item())
        assert bf16_max < 1e-3, f"Startup bf16 parity failed: {bf16_max}"
    print(f"[STARTUP PARITY OK] bf16_max={bf16_max:.6f}", flush=True)

    per_model: dict[str, Any] = {}
    pair_anchors: dict[str, Any] = {}
    push_reports: dict[str, Any] = {}
    z22_invariance: dict[str, Any] = {}
    best_combo_spec: dict[str, Any] | None = None
    best_combo_results: dict[str, Any] | None = None
    verdict_reg: dict[str, Any] = {}
    verdict_exact: dict[str, Any] = {}

    arm_list: list[tuple[str, Path | None]] = [("untouched", None)] + [
        (f"S2g_NC_s{s}", delta_paths[f"S2g_NC_s{s}"]) for s in SEEDS_3
    ]

    for an, dp in arm_list:
        tm0 = time.time()
        if dp is None:
            model.load_state_dict(base_sd_cpu, strict=True)
        else:
            rt_mod.apply_saved_delta(model, base_sd_cpu, dp)
        model.eval()
        s123_mod.set_qwen_attn_impl(model, "sdpa")

        # Pull current L22 o_proj weights (unchanged by S2g_NC which only touches L19, verify directly)
        W_o22 = layers[22].self_attn.o_proj.weight.detach().float().cpu().numpy()  # [1024, 2048]
        Wo_h7 = W_o22[:, 7 * hd : 8 * hd]  # [1024, 128]
        Wo_h8 = W_o22[:, 8 * hd : 9 * hd]  # [1024, 128]
        Wd10_np = W_d10_f.cpu().numpy()  # [10, 1024]
        fn_w_np = fn_w.cpu().numpy()  # [1024]

        # Corner (1, 1): shared alpha=1.0 baseline + L21 lens
        c11 = eval_with_l22_scales(
            lm, layers, norm, W_lm_f, W_d10_f, fn_w, fn_eps, hd,
            items, all_order, pad_id, dev, {},
            capture_corner=True, capture_l21_lens=True, bs=32,
        )
        base_sum = s123_mod.summarize_preds(c11["preds"], items, slices, d10_set, all_sl_names)

        # Single-head sweeps
        dm: dict[str, dict[str, Any]] = {}
        c01: dict[str, Any] | None = None
        c10: dict[str, Any] | None = None

        for gnm, ghs in dial_groups.items():
            hi = ghs[0][1]
            dm[gnm] = {"1.0": base_sum}
            for alpha in ALPHAS:
                if alpha == 1.0:
                    continue
                is_c01 = (gnm == "L22H7" and alpha == 0.0)
                is_c10 = (gnm == "L22H8" and alpha == 0.0)
                ev_r = eval_with_l22_scales(
                    lm, layers, norm, W_lm_f, W_d10_f, fn_w, fn_eps, hd,
                    items, all_order, pad_id, dev, {hi: float(alpha)},
                    capture_corner=(is_c01 or is_c10), capture_l21_lens=False, bs=32,
                )
                dm[gnm][str(float(alpha))] = s123_mod.summarize_preds(
                    ev_r["preds"], items, slices, d10_set, all_sl_names
                )
                if is_c01:
                    c01 = ev_r
                if is_c10:
                    c10 = ev_r

        assert c01 is not None and c10 is not None

        # Pair anchor (0, 0) [also completes 2x2 corner grid for exact marginal deltas!]
        c00 = eval_with_l22_scales(
            lm, layers, norm, W_lm_f, W_d10_f, fn_w, fn_eps, hd,
            items, all_order, pad_id, dev, {7: 0.0, 8: 0.0},
            capture_corner=True, capture_l21_lens=False, bs=32,
        )
        # Pair anchor (3, 3) [cross-checks Step 1 cfb4b98 cInc A3 = 0.8000]
        c33 = eval_with_l22_scales(
            lm, layers, norm, W_lm_f, W_d10_f, fn_w, fn_eps, hd,
            items, all_order, pad_id, dev, {7: 3.0, 8: 3.0},
            capture_corner=False, capture_l21_lens=False, bs=32,
        )
        sum_00 = s123_mod.summarize_preds(c00["preds"], items, slices, d10_set, all_sl_names)
        sum_33 = s123_mod.summarize_preds(c33["preds"], items, slices, d10_set, all_sl_names)
        pair_anchors[an] = {
            "D_a0_0": sum_00,
            "D_a3_3": sum_33,
        }

        # Verify exact z22_h7 invariance when L22H8=0 (same layer L22 input)
        diff_z7 = float(np.abs(c10["z22_h7"] - c11["z22_h7"]).max())
        diff_z8 = float(np.abs(c01["z22_h8"] - c11["z22_h8"]).max())
        assert diff_z7 == 0.0, f"Unexpected z22_h7 shift under L22H8=0: {diff_z7}"
        assert diff_z8 == 0.0, f"Unexpected z22_h8 shift under L22H7=0: {diff_z8}"
        z22_invariance[an] = {
            "max_abs_diff_z22_h7_when_h8_zero": diff_z7,
            "max_abs_diff_z22_h8_when_h7_zero": diff_z8,
        }

        # Compute unscaled residual outputs u7, u8 and pre-RMS weighted digit logits
        u7 = c11["z22_h7"] @ Wo_h7.T  # [N, 1024]
        u8 = c11["z22_h8"] @ Wo_h8.T  # [N, 1024]
        u7_norm = np.linalg.norm(u7, axis=-1)
        u8_norm = np.linalg.norm(u8, axis=-1)
        W_eff_T = (Wd10_np * fn_w_np[None, :]).T  # [1024, 10]
        base_d10_u7 = u7 @ W_eff_T  # [N, 10]
        base_d10_u8 = u8 @ W_eff_T  # [N, 10]

        lin_h7_h8_1 = base_d10_u7 * c11["inv_rms"][:, None]
        lin_h7_h8_0 = base_d10_u7 * c10["inv_rms"][:, None]
        lin_h8_h7_1 = base_d10_u8 * c11["inv_rms"][:, None]
        lin_h8_h7_0 = base_d10_u8 * c01["inv_rms"][:, None]

        pr_arm: dict[str, Any] = {}
        for sn in digit_sl_names:
            pr_arm[sn] = summarize_push_for_slice(
                slices[sn], ans_d, comp_d, c11["l21_top1_d"],
                lin_h7_h8_1, lin_h7_h8_0, lin_h8_h7_1, lin_h8_h7_0,
                c11["lg10"], c01["lg10"], c10["lg10"], c00["lg10"],
                c11["inv_rms"], c10["inv_rms"], c01["inv_rms"],
                u7_norm, u8_norm,
            )
        push_reports[an] = pr_arm
        per_model[an] = dm

        # On untouched: assert exact Step 1 cfb4b98 anchor reproduction & compute verdict
        if an == "untouched":
            assert abs(base_sum["s2a:pr_nr"]["acc"] - EXACT_PR_BASE) < 1e-6, base_sum["s2a:pr_nr"]
            assert abs(base_sum["cinc:A3"]["acc"] - EXACT_CI_BASE) < 1e-6, base_sum["cinc:A3"]
            assert abs(sum_00["s2a:pr_nr"]["acc"] - EXACT_PR_A0_PAIR) < 1e-6, sum_00["s2a:pr_nr"]
            assert abs(sum_33["cinc:A3"]["acc"] - EXACT_CI_A3_PAIR) < 1e-6, sum_33["cinc:A3"]
            print(
                f"[STEP1 ANCHOR PARITY OK] pr_base={base_sum['s2a:pr_nr']['acc']:.5f} "
                f"pr_D0={sum_00['s2a:pr_nr']['acc']:.5f} ci_base={base_sum['cinc:A3']['acc']:.5f} "
                f"ci_D3={sum_33['cinc:A3']['acc']:.5f}",
                flush=True,
            )

            pr_h7 = dm["L22H7"]["0.0"]["s2a:pr_nr"]["acc"]
            ci_h7 = dm["L22H7"]["3.0"]["cinc:A3"]["acc"]
            pr_h8 = dm["L22H8"]["0.0"]["s2a:pr_nr"]["acc"]
            ci_h8 = dm["L22H8"]["3.0"]["cinc:A3"]["acc"]

            verdict_reg = decide_single_head_verdict(
                pr_h7, ci_h7, pr_h8, ci_h8,
                REG_PR_BASE, REG_PR_A0_PAIR, REG_CI_BASE, REG_CI_A3_PAIR,
            )
            verdict_exact = decide_single_head_verdict(
                pr_h7, ci_h7, pr_h8, ci_h8,
                EXACT_PR_BASE, EXACT_PR_A0_PAIR, EXACT_CI_BASE, EXACT_CI_A3_PAIR,
            )
            print(
                f">>> [VERDICT REG] {verdict_reg['label']} | "
                f"L22H7 ps={verdict_reg['L22H7']['prose_share']:.4f} ss={verdict_reg['L22H7']['sum_share']:.4f} | "
                f"L22H8 ps={verdict_reg['L22H8']['prose_share']:.4f} ss={verdict_reg['L22H8']['sum_share']:.4f}",
                flush=True,
            )
            print(
                f">>> [VERDICT EXACT] {verdict_exact['label']} | "
                f"L22H7 ps={verdict_exact['L22H7']['prose_share']:.4f} ss={verdict_exact['L22H7']['sum_share']:.4f} | "
                f"L22H8 ps={verdict_exact['L22H8']['prose_share']:.4f} ss={verdict_exact['L22H8']['sum_share']:.4f}",
                flush=True,
            )

            # Decide conditional best-setting combo run if SPLIT_BY_HEAD
            active_v = verdict_reg if verdict_reg["label"] == "SPLIT_BY_HEAD" else (
                verdict_exact if verdict_exact["label"] == "SPLIT_BY_HEAD" else None
            )
            if active_v is not None and active_v["assignment"] is not None:
                hp = active_v["assignment"]["prose_head"]
                hs = active_v["assignment"]["sum_head"]
                a_prose = pick_best_alpha(dm[hp], "s2a:pr_nr", "cinc:A3")
                a_sum = pick_best_alpha(dm[hs], "cinc:A3", "s2a:pr_nr")
                scales = {
                    (7 if hp == "L22H7" else 8): a_prose,
                    (7 if hs == "L22H7" else 8): a_sum,
                }
                best_combo_spec = {
                    "triggered": True,
                    "prose_head": hp,
                    "prose_head_best_alpha": a_prose,
                    "sum_head": hs,
                    "sum_head_best_alpha": a_sum,
                    "alpha_L22H7": scales[7],
                    "alpha_L22H8": scales[8],
                    "tie_break_rule": "maximize primary acc, then secondary acc, then smallest |alpha - 1.0|",
                }
                best_combo_results = {}
                print(
                    f"[SPLIT_BY_HEAD COMBO] Running L22H7={scales[7]}, L22H8={scales[8]} across all models",
                    flush=True,
                )

        if best_combo_spec is not None and best_combo_results is not None:
            sc = {7: float(best_combo_spec["alpha_L22H7"]), 8: float(best_combo_spec["alpha_L22H8"])}
            ev_cb = eval_with_l22_scales(
                lm, layers, norm, W_lm_f, W_d10_f, fn_w, fn_eps, hd,
                items, all_order, pad_id, dev, sc,
                capture_corner=False, capture_l21_lens=False, bs=32,
            )
            best_combo_results[an] = s123_mod.summarize_preds(
                ev_cb["preds"], items, slices, d10_set, all_sl_names
            )

        print(
            f"  [ARM {an}] {time.time() - tm0:.1f}s | "
            f"pr_base={base_sum['s2a:pr_nr']['acc']:.4f} "
            f"h7_a0={dm['L22H7']['0.0']['s2a:pr_nr']['acc']:.4f} "
            f"h8_a0={dm['L22H8']['0.0']['s2a:pr_nr']['acc']:.4f} "
            f"D_a0={sum_00['s2a:pr_nr']['acc']:.4f} | "
            f"ci_base={base_sum['cinc:A3']['acc']:.4f} "
            f"h7_a3={dm['L22H7']['3.0']['cinc:A3']['acc']:.4f} "
            f"h8_a3={dm['L22H8']['3.0']['cinc:A3']['acc']:.4f} "
            f"D_a3={sum_33['cinc:A3']['acc']:.4f}",
            flush=True,
        )

    # Restore untouched before exit
    model.load_state_dict(base_sd_cpu, strict=True)

    # Control shares on untouched (context)
    ctrl_shares_untouched = {
        cn: {
            "reg_constants": compute_shares(
                per_model["untouched"][cn]["0.0"]["s2a:pr_nr"]["acc"],
                per_model["untouched"][cn]["3.0"]["cinc:A3"]["acc"],
                REG_PR_BASE, REG_PR_A0_PAIR, REG_CI_BASE, REG_CI_A3_PAIR,
            ),
            "exact_constants": compute_shares(
                per_model["untouched"][cn]["0.0"]["s2a:pr_nr"]["acc"],
                per_model["untouched"][cn]["3.0"]["cinc:A3"]["acc"],
                EXACT_PR_BASE, EXACT_PR_A0_PAIR, EXACT_CI_BASE, EXACT_CI_A3_PAIR,
            ),
        }
        for cn in ("CTRL_a", "CTRL_b")
    }

    # Companion Step 1 OPPOSITE_OPTIMA verdict per single head on untouched (vs single-head controls)
    ud = per_model["untouched"]
    step1_style_per_head = {
        f"{hn}|{pr_cell}": s123_mod.decide_dial_verdict(
            {float(a): ud[hn][str(float(a))][pr_cell]["acc"] for a in ALPHAS},
            {float(a): ud[hn][str(float(a))]["cinc:A3"]["acc"] for a in ALPHAS},
            {float(a): ud["CTRL_a"][str(float(a))][pr_cell]["acc"] for a in ALPHAS},
            {float(a): ud["CTRL_b"][str(float(a))][pr_cell]["acc"] for a in ALPHAS},
            {float(a): ud["CTRL_a"][str(float(a))]["cinc:A3"]["acc"] for a in ALPHAS},
            {float(a): ud["CTRL_b"][str(float(a))]["cinc:A3"]["acc"] for a in ALPHAS},
        )
        for hn in ("L22H7", "L22H8")
        for pr_cell in ("s2a:pr_nr", "s3a:pr_nr")
    }

    # S2g_NC 3-seed mean summary (descriptive, no verdict label)
    s2g_keys = [f"S2g_NC_s{s}" for s in SEEDS_3]
    s2g_mean: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for gnm in dial_groups:
        s2g_mean[gnm] = {}
        for a in ALPHAS:
            ak = str(float(a))
            s2g_mean[gnm][ak] = {}
            for sn in all_sl_names:
                mk = list(per_model[s2g_keys[0]][gnm][ak][sn].keys())
                s2g_mean[gnm][ak][sn] = {
                    m: round(float(np.mean([per_model[sk][gnm][ak][sn][m] for sk in s2g_keys])), 5)
                    for m in mk
                }

    s2g_pair_mean: dict[str, dict[str, dict[str, float]]] = {}
    for pk in ("D_a0_0", "D_a3_3"):
        s2g_pair_mean[pk] = {}
        for sn in all_sl_names:
            mk = list(pair_anchors[s2g_keys[0]][pk][sn].keys())
            s2g_pair_mean[pk][sn] = {
                m: round(float(np.mean([pair_anchors[sk][pk][sn][m] for sk in s2g_keys])), 5)
                for m in mk
            }

    s2g_combo_mean: dict[str, dict[str, float]] | None = None
    if best_combo_results is not None:
        s2g_combo_mean = {}
        for sn in all_sl_names:
            mk = list(best_combo_results[s2g_keys[0]][sn].keys())
            s2g_combo_mean[sn] = {
                m: round(float(np.mean([best_combo_results[sk][sn][m] for sk in s2g_keys])), 5)
                for m in mk
            }

    # Descriptive S2g_NC 3-seed single-head shares relative to S2g_NC's own (1,1), D(0,0), D(3,3)
    s2g_base_pr = s2g_mean["L22H7"]["1.0"]["s2a:pr_nr"]["acc"]
    s2g_pair_pr = s2g_pair_mean["D_a0_0"]["s2a:pr_nr"]["acc"]
    s2g_base_ci = s2g_mean["L22H7"]["1.0"]["cinc:A3"]["acc"]
    s2g_pair_ci = s2g_pair_mean["D_a3_3"]["cinc:A3"]["acc"]
    s2g_desc_shares = {
        "own_anchors": {
            "pr_base": s2g_base_pr,
            "pr_D_a0": s2g_pair_pr,
            "pr_denom": round(s2g_pair_pr - s2g_base_pr, 5),
            "ci_base": s2g_base_ci,
            "ci_D_a3": s2g_pair_ci,
            "ci_denom": round(s2g_pair_ci - s2g_base_ci, 5),
        },
        "note": "Descriptive only; registered verdict is on untouched.",
        "L22H7_a0_pr": s2g_mean["L22H7"]["0.0"]["s2a:pr_nr"]["acc"],
        "L22H8_a0_pr": s2g_mean["L22H8"]["0.0"]["s2a:pr_nr"]["acc"],
        "L22H7_a3_ci": s2g_mean["L22H7"]["3.0"]["cinc:A3"]["acc"],
        "L22H8_a3_ci": s2g_mean["L22H8"]["3.0"]["cinc:A3"]["acc"],
        "L22H7_sum_share_own": (
            round((s2g_mean["L22H7"]["3.0"]["cinc:A3"]["acc"] - s2g_base_ci) / (s2g_pair_ci - s2g_base_ci), 6)
            if abs(s2g_pair_ci - s2g_base_ci) > 1e-6 else None
        ),
        "L22H8_sum_share_own": (
            round((s2g_mean["L22H8"]["3.0"]["cinc:A3"]["acc"] - s2g_base_ci) / (s2g_pair_ci - s2g_base_ci), 6)
            if abs(s2g_pair_ci - s2g_base_ci) > 1e-6 else None
        ),
        "L22H7_prose_share_own": (
            round((s2g_mean["L22H7"]["0.0"]["s2a:pr_nr"]["acc"] - s2g_base_pr) / (s2g_pair_pr - s2g_base_pr), 6)
            if abs(s2g_pair_pr - s2g_base_pr) > 1e-6 else None
        ),
        "L22H8_prose_share_own": (
            round((s2g_mean["L22H8"]["0.0"]["s2a:pr_nr"]["acc"] - s2g_base_pr) / (s2g_pair_pr - s2g_base_pr), 6)
            if abs(s2g_pair_pr - s2g_base_pr) > 1e-6 else None
        ),
    }

    report = {
        "status": "OK",
        "experiment": "DAMPER_DIAL_ONE_HEAD_AT_A_TIME",
        "authority_ref": "AUTHOR'S NOTE (2026-12-07 ~06:30 PT) addendum to ~06:15 PT note",
        "model": f"Qwen/Qwen3-0.6B-Base@{REV_Q06}",
        "naming_lock": NAMING_LOCK,
        "fp32_readout_note": FP32_NOTE,
        "self_repair_note": SELF_REPAIR_NOTE,
        "open_book_disclaimer": OPEN_BOOK_NOTE,
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "reused_step1_script_sha256": s123_sha,
        "prompts_sha256": prompts_sha,
        "n_total_items": len(items),
        "n_slices": len(all_sl_names),
        "n_digit_slices": len(digit_sl_names),
        "startup_bf16_parity_max_abs_diff": bf16_max,
        "seeds": {
            "SEED_CTRL_L22": s123_mod.SEED_CTRL_L22,
            "S2g_NC_seeds": list(SEEDS_3),
        },
        "alphas": list(ALPHAS),
        "groups": {k: s123_mod.fmt_h(v) for k, v in dial_groups.items()},
        "control_selection_note": (
            "Sorted first head of each Step 1 (cfb4b98) matched random L22 pair "
            "(CTRL_D_a=['L22H5','L22H15'] -> CTRL_a=['L22H5']; "
            "CTRL_D_b=['L22H11','L22H12'] -> CTRL_b=['L22H11'])."
        ),
        "delta_sha256s": delta_shas,
        "primary_verdict": verdict_reg,
        "verdict_exact_160th_constants": verdict_exact,
        "ctrl_shares_untouched": ctrl_shares_untouched,
        "step1_style_per_head_verdicts_untouched": step1_style_per_head,
        "best_setting_combo": (
            {
                "spec": best_combo_spec,
                "per_model": best_combo_results,
                "s2g_nc_3seed_mean": s2g_combo_mean,
            }
            if best_combo_spec is not None
            else {"spec": {"triggered": False, "reason": f"verdict={verdict_reg['label']} != SPLIT_BY_HEAD"}}
        ),
        "z22_invariance_checks": z22_invariance,
        "l22h7_push_with_l22h8_at_0": push_reports,
        "pair_anchors": pair_anchors,
        "s2g_nc_3seed_mean_no_label": s2g_mean,
        "s2g_nc_3seed_pair_anchors_mean": s2g_pair_mean,
        "s2g_nc_3seed_descriptive_shares": s2g_desc_shares,
        "per_model": per_model,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    out_sha = sha256_file(out_path)
    print(
        f"[WROTE] {out_path.name} bytes={out_path.stat().st_size} "
        f"sha256={out_sha} elapsed={report['elapsed_sec']}s",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="DAMPER DIAL, ONE HEAD AT A TIME (Qwen3-0.6B-Base)")
    ap.add_argument("--mode", choices=("self-test", "run"), required=True)
    ap.add_argument("--hf-hub", default=str(s123_mod.default_hf_hub()))
    ap.add_argument("--ckpt-dir", default=str(s123_mod.default_ckpt_dir()))
    ap.add_argument("--out-json", default=str(OUT_JSON))
    args = ap.parse_args()
    if args.mode == "self-test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
