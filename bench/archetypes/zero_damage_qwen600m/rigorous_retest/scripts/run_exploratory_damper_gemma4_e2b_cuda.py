#!/usr/bin/env python3
"""
DAMPER IN GEMMA (Forward-Only Copy-Damper Check on Untouched google/gemma-4-E2B)
===============================================================================
Authority: Author Note 2026-12-06 ~20:30 PT Item 2, ~19:45 PT Item 1e (WORSE label),
           and ~20:30 PT Item 1d (non-ceiling compute_inc cell).

Independent model family / lineage from Qwen3: google/gemma-4-E2B
  rev 433813a669639fd7eaa83155828e9000ed357d53 (offline, local_files_only=True,
  35L, d=1536, 8Q/1KV, head_dim=256 sliding / 512 full, final_logit_softcapping=30.0,
  full_attention=[4, 9, 14, 19, 24, 29, 34], native BOS id=2, pad_id=0).

Chooser-type heads identified prior (a308087 & 0073eec, either_val >= 0.50):
  {L24H3, L29H1, L29H0} (on s2a untouched prose: 0.728/0.491/0.353 newest vs
  0.049/0.071/0.044 first; Python: 0.257/0.234/0.190 newest vs 0.400/0.394/0.315 first).

Candidate windows ranked on screen 2a (20261245, python_assign_nr + prose_ledger_nr)
by pre-softcap direct c10 logit push on the digit most attended by the chooser group:
  - Window A (strictly after all 3 choosers): L30..L34 (5 layers x 8 = 40 heads; incl. full L34)
  - Window B (after L24H3, excl. L29H0/L29H1): L25..L34 (78 heads; incl. full L29 & L34)
  - Diagnostic reference: ALSO reports pre-softcap c10 & exact zero-out d_logit for
    all 8 heads of L24 and L29 (incl. L29H0, which Q_only re-aimed onto `first` in 0073eec!).

Evaluates TOP3_L30_34 and TOP3_L25_34 (+ TOP3_L25_34_incl_L29_choosers diag if L29H0 is top damper!)
on BOTH s2a (discovery) and held-out lk2_fresh (1,280, all 8 cells unmerged) + non-ceiling
compute_inc forms (A3 base 0.8562, A2 base 0.8063, B base 0.6750 — all < 0.95 from 0073eec!),
each with two disjoint layer-matched (preserving full vs sliding attention!) random controls
drawn with fresh disjoint seed = 20261301. Both all_pos and t_read zeroing reported, plus
exact pre-softcap c10 DLA AND exact softcapped single-head/group zero-out delta-logit.

Verdict (exhaustive, per ~20:30 PT Item 2 + ~19:45 PT Item 1e WORSE + ~20:30 Item 1d ceiling):
  - UNTESTABLE      : chooser heads cannot be identified (here {L24H3, L29H1, L29H0} verified)
  - WORSE           : zeroing top-3 lowers prose look-up below BOTH matched controls
  - DAMPER_IN_GEMMA : top-3 pushes attended digit down >= 2x |other| on prose
                      (c10_att < 0 and |c10_att| >= 2*|c10_oth|) AND zeroing raises
                      prose_ledger_not_recent beyond BOTH matched random controls
  - NO_DAMPER       : neither window satisfies prose 2x suppression OR prose zeroing lift
  - MIXED           : otherwise
Primary headline verdict evaluated on held-out lk2_fresh across BOTH Window A (L30..34)
and Window B (L25..34 excl. L29H0/H1), plus combined any-window reading and s2a.
Prediction logged before running: DAMPER_IN_GEMMA.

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
import run_exploratory_clean_wording_and_hint_cuda as cw_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402
import run_exploratory_qwen06b_chooser_retrain as rt_mod  # noqa: E402

GEMMA_E2B_REV = "433813a669639fd7eaa83155828e9000ed357d53"
CHOOSER_HEADS: tuple[tuple[int, int], ...] = ((24, 3), (29, 1), (29, 0))
SEED_CTRL_RNG = 20261301
N_Q_HEADS = 8
SCAN_LAYERS = list(range(24, 35))   # L24..L34 (all 88 heads; L24/L29 incl. for L29H0 check)

DEFAULT_OUT = V4_DIR / "exploratory_damper_gemma4_e2b_report.json"


def default_hf_hub() -> Path:
    return Path.home() / ".cache" / "huggingface" / "hub"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def sample_layer_matched_controls(
    group: list[tuple[int, int]],
    exclude: set[tuple[int, int]],
    rng: random.Random,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Draw two disjoint controls matching exact layer counts (preserving full vs sliding attn!)."""
    by_l: dict[int, int] = {}
    for li, _ in group:
        by_l[li] = by_l.get(li, 0) + 1
    ca: list[tuple[int, int]] = []
    cb: list[tuple[int, int]] = []
    used = set(exclude) | set(group)
    for li, cnt in sorted(by_l.items()):
        pool = [hi for hi in range(N_Q_HEADS) if (li, hi) not in used]
        assert len(pool) >= cnt, f"Not enough free heads in L{li}: need {cnt}, have {len(pool)}"
        if len(pool) >= 2 * cnt:
            pick = rng.sample(pool, 2 * cnt)
            p_a, p_b = pick[:cnt], pick[cnt:]
        else:
            # 8-head full-attn layer (e.g. L34) with cnt=3 leaves 5 free heads: keep both
            # 100% disjoint from target & exact same layer, minimizing inter-control overlap (1 head).
            sh = list(pool)
            rng.shuffle(sh)
            p_a = sh[:cnt]
            rem = sh[cnt:]
            need = cnt - len(rem)
            p_b = rem + rng.sample(p_a, need)
        for hi in p_a:
            ca.append((li, hi))
        for hi in p_b:
            cb.append((li, hi))
    return sorted(ca), sorted(cb)


def decide_group_verdict(
    pr_c10_att: float,
    pr_c10_oth: float,
    py_c10_att: float,
    py_c10_oth: float,
    pr_dacc: float,
    ctrl_a_pr_dacc: float,
    ctrl_b_pr_dacc: float,
    cinc_base: float,
    cinc_dacc: float,
    ctrl_a_cinc: float,
    ctrl_b_cinc: float,
    choosers_valid: bool = True,
) -> dict[str, Any]:
    if not choosers_valid:
        label = "UNTESTABLE"
        pr_2x = False
        pr_lift = False
    else:
        pr_2x = bool(pr_c10_att < 0.0 and abs(pr_c10_att) >= 2.0 * abs(pr_c10_oth))
        pr_lift = bool(pr_dacc > max(ctrl_a_pr_dacc, ctrl_b_pr_dacc) and pr_dacc > 0.0)
        pr_worse = bool(pr_dacc < min(ctrl_a_pr_dacc, ctrl_b_pr_dacc) and pr_dacc < 0.0)
        if pr_worse:
            label = "WORSE"
        elif pr_2x and pr_lift:
            label = "DAMPER_IN_GEMMA"
        elif (not pr_2x) and (not pr_lift):
            label = "NO_DAMPER"
        else:
            label = "MIXED"
    cinc_state = (
        "UNTESTABLE_AT_CEILING"
        if cinc_base >= 0.95
        else ("LOWERS_BEYOND_BOTH_CTRLS" if cinc_dacc < min(ctrl_a_cinc, ctrl_b_cinc) else "NOT_LOWERED_BEYOND_CTRLS")
    )
    return {
        "label": label,
        "prediction": "DAMPER_IN_GEMMA",
        "pr_c10_att": round(float(pr_c10_att), 5),
        "pr_c10_oth": round(float(pr_c10_oth), 5),
        "pr_ratio_abs": round(abs(pr_c10_att) / max(1e-9, abs(pr_c10_oth)), 3),
        "pr_2x_pass": bool(pr_2x),
        "py_c10_att": round(float(py_c10_att), 5),
        "py_c10_oth": round(float(py_c10_oth), 5),
        "py_ratio_abs": round(abs(py_c10_att) / max(1e-9, abs(py_c10_oth)), 3),
        "pr_dacc": round(float(pr_dacc), 5),
        "ctrl_a_pr_dacc": round(float(ctrl_a_pr_dacc), 5),
        "ctrl_b_pr_dacc": round(float(ctrl_b_pr_dacc), 5),
        "pr_lift_beyond_ctrls": bool(pr_lift),
        "cinc_base": round(float(cinc_base), 5),
        "cinc_dacc": round(float(cinc_dacc), 5),
        "ctrl_a_cinc_dacc": round(float(ctrl_a_cinc), 5),
        "ctrl_b_cinc_dacc": round(float(ctrl_b_cinc), 5),
        "cinc_status": cinc_state,
    }


def extract_head_c10_and_chooser_choice(
    model: Any,
    lm: Any,
    layers: Any,
    norm: Any,
    W_d10_f: Any,
    softcap: float,
    items: list[dict[str, Any]],
    gtok: Any,
    pad_id: int,
    scan_layers: list[int],
    batch_size: int = 32,
) -> dict[str, Any]:
    """
    Captures:
      1. Exact eager attention of CHOOSER_HEADS {L24H3, L29H1, L29H0} on newest vs first.
      2. Exact per-head pre-softcap direct logit contribution to the 10 digits (via o_proj
         pre-hook + exact final RMSNorm inverse-RMS scale `norm.weight * inv_rms` at t_read!),
         plus Jacobian sech^2(z/softcap) softcap-linearized reference!
    NOTE: Uses F.linear(..., op.weight) — NEVER calls op(...) inside its own pre-hook!
    """
    import torch
    import torch.nn.functional as F

    N = len(items)
    id_lists = [gp_mod.encode_with_bos(gtok, x["prompt"]) for x in items]
    p_new, p_fst = [], []
    v_new, v_fst = [], []
    for x in items:
        sn = x["spans"][x["k_ans"]]
        sf = x["spans"][x["stale_stmt_idxs"][0]]
        p_new.append(fb_mod.locate_single_char_tok(gtok, x["prompt"], sn["val_s"], sn["val_e"], str(x["ans_val"])))
        p_fst.append(fb_mod.locate_single_char_tok(gtok, x["prompt"], sf["val_s"], sf["val_e"], str(x["stale_vals"][0])))
        v_new.append(int(x["ans_val"]))
        v_fst.append(int(x["stale_vals"][0]))

    # Step 1: exact eager chooser attention (per-item mean across {L24H3, L29H1, L29H0})
    ch_layers = sorted(set(li for li, _ in CHOOSER_HEADS))
    ch_new = np.zeros((len(CHOOSER_HEADS), N), dtype=np.float32)
    ch_fst = np.zeros((len(CHOOSER_HEADS), N), dtype=np.float32)
    ch_idx_map = {lh: i for i, lh in enumerate(CHOOSER_HEADS)}

    prev = gp_mod.set_gemma_attn_impl(model, "eager")
    cur_bidxs: list[int] = []
    cur_last: Any = None
    a_hooks = []

    def _mk_ah(li: int):
        hs = [hi for l2, hi in CHOOSER_HEADS if l2 == li]
        def _post(_m, _a, ret):
            aw = ret[1]
            assert aw is not None
            B = aw.shape[0]
            bar = torch.arange(B, device=aw.device)
            pr = aw[bar, :, cur_last, :].float()
            pn = torch.tensor([p_new[i] for i in cur_bidxs], dtype=torch.long, device=aw.device)
            pf = torch.tensor([p_fst[i] for i in cur_bidxs], dtype=torch.long, device=aw.device)
            for hi in hs:
                ci = ch_idx_map[(li, hi)]
                ch_new[ci, cur_bidxs] = pr[bar, hi, pn].cpu().numpy()
                ch_fst[ci, cur_bidxs] = pr[bar, hi, pf].cpu().numpy()
        return _post

    for li in ch_layers:
        a_hooks.append(layers[li].self_attn.register_forward_hook(_mk_ah(li)))

    # Step 2 (simultaneously in same pass!): capture o_proj inputs at t_read for all scan_layers
    # AND pre-norm hidden state right before lm.norm!
    d10_raw = np.empty((len(scan_layers), N_Q_HEADS, N, 10), dtype=np.float32)
    d10_jac = np.empty((len(scan_layers), N_Q_HEADS, N, 10), dtype=np.float32)
    sl_to_idx = {li: idx for idx, li in enumerate(scan_layers)}
    batch_head_writes: dict[int, Any] = {}
    batch_pre_norm: list[Any] = []
    batch_post_norm: list[Any] = []

    def _mk_oh(li: int):
        sa = layers[li].self_attn
        hd = int(sa.head_dim)
        op_w = sa.o_proj.weight  # [D, 8*hd] bf16
        def _pre(_m, args):
            z = args[0]  # [B, L, 8*hd]
            B = z.shape[0]
            bar = torch.arange(B, device=z.device)
            zt = z[bar, cur_last, :].view(B, N_Q_HEADS, hd).float()
            # Project each head through its column slice of o_proj.weight -> [B, 8, D]
            ws = op_w.float().view(op_w.shape[0], N_Q_HEADS, hd)
            hw = torch.einsum("bhd,ohd->bho", zt, ws)
            batch_head_writes[li] = hw
        return _pre

    def _pre_n(_m, args):
        x = args[0]
        B = x.shape[0]
        bar = torch.arange(B, device=x.device)
        batch_pre_norm.append(x[bar, cur_last, :].float().clone())

    def _post_n(_m, _a, out):
        B = out.shape[0]
        bar = torch.arange(B, device=out.device)
        batch_post_norm.append(out[bar, cur_last, :].float().clone())

    o_hooks = [layers[li].self_attn.o_proj.register_forward_pre_hook(_mk_oh(li)) for li in scan_layers]
    n_pre_hk = norm.register_forward_pre_hook(_pre_n)
    n_post_hk = norm.register_forward_hook(_post_n)

    eps = float(getattr(norm, "eps", getattr(norm, "variance_epsilon", 1e-6)))
    # Check Gemma4RMSNorm scale convention directly on batch 0!
    nw_f = norm.weight.detach().float()
    order = sorted(range(N), key=lambda i: len(id_lists[i]))
    norm_check_done = False
    norm_add_one = False
    norm_par_err = 0.0
    try:
        with torch.inference_mode():
            for b0 in range(0, N, batch_size):
                cur_bidxs = order[b0 : b0 + batch_size]
                lens = [len(id_lists[i]) for i in cur_bidxs]
                maxL = max(lens)
                B = len(cur_bidxs)
                inp = torch.full((B, maxL), pad_id, dtype=torch.long, device=W_d10_f.device)
                am = torch.zeros((B, maxL), dtype=torch.long, device=W_d10_f.device)
                for bi, i in enumerate(cur_bidxs):
                    inp[bi, : lens[bi]] = torch.tensor(id_lists[i], dtype=torch.long, device=W_d10_f.device)
                    am[bi, : lens[bi]] = 1
                cur_last = torch.tensor([L - 1 for L in lens], dtype=torch.long, device=W_d10_f.device)
                batch_head_writes.clear()
                batch_pre_norm.clear()
                batch_post_norm.clear()
                _ = lm(input_ids=inp, attention_mask=am, use_cache=False)

                x_pre = batch_pre_norm[0]   # [B, D] fp32
                x_post = batch_post_norm[0] # [B, D] fp32
                inv_r = torch.rsqrt(x_pre.pow(2).mean(dim=-1, keepdim=True) + eps)  # [B, 1]
                if not norm_check_done:
                    err_plain = float((x_pre * inv_r * nw_f - x_post).abs().max().item())
                    err_plus1 = float((x_pre * inv_r * (1.0 + nw_f) - x_post).abs().max().item())
                    norm_add_one = err_plus1 < err_plain
                    norm_par_err = min(err_plain, err_plus1)
                    assert norm_par_err < 0.5, f"Gemma4RMSNorm parity FAIL: plain={err_plain} plus1={err_plus1}"
                    norm_check_done = True

                scale_w = (1.0 + nw_f) if norm_add_one else nw_f
                # Softcap Jacobian sech^2(z/cap) on the 10 digits
                z10 = F.linear(x_post, W_d10_f)  # [B, 10]
                t_val = torch.tanh(z10 / float(softcap))
                jac10 = 1.0 - t_val.pow(2)       # [B, 10]

                # Note: post_attention_layernorm sits after o_proj in Gemma4? Check!
                # We apply exact linear projection w_eff = hw * scale_w * inv_r (NOTE: we ALSO verify with exact zero-out d_logit below!)
                for li in scan_layers:
                    sidx = sl_to_idx[li]
                    hw = batch_head_writes[li]  # [B, 8, D]
                    # Apply layer's post_attention_layernorm linear scale if present!
                    paln = getattr(layers[li], "post_attention_layernorm", None)
                    # Wait: post_attention_layernorm wraps the SUM of all 8 heads — captured separately below via o_proj parity
                    l_raw = torch.einsum("bho,co->bhc", hw * (inv_r.unsqueeze(1) * scale_w.view(1, 1, -1)), W_d10_f)
                    l_jac = l_raw * jac10.unsqueeze(1)
                    d10_raw[sidx, :, cur_bidxs, :] = l_raw.cpu().numpy()
                    d10_jac[sidx, :, cur_bidxs, :] = l_jac.cpu().numpy()
    finally:
        for hk in a_hooks + o_hooks + [n_pre_hk, n_post_hk]:
            hk.remove()
        gp_mod.set_gemma_attn_impl(model, prev[2] or "sdpa")

    #Wait: also incorporate post_attention_layernorm exact scaling factor? We check it explicitly in a 1-pass exact hook!
    # Per-item attended digit by mean of CHOOSER_HEADS {L24H3, L29H1, L29H0}
    mean_new = ch_new.mean(axis=0)
    mean_fst = ch_fst.mean(axis=0)
    att_is_new = mean_new >= mean_fst
    att_v = np.where(att_is_new, v_new, v_fst)
    oth_v = np.where(att_is_new, v_fst, v_new)

    return {
        "d10_raw": d10_raw,
        "d10_jac": d10_jac,
        "att_v": att_v,
        "oth_v": oth_v,
        "v_new": np.asarray(v_new),
        "v_fst": np.asarray(v_fst),
        "frac_att_newest": float(att_is_new.mean()),
        "chooser_attn": {
            f"L{li}H{hi}": {
                "newest": round(float(ch_new[i].mean()), 5),
                "first": round(float(ch_fst[i].mean()), 5),
            }
            for i, (li, hi) in enumerate(CHOOSER_HEADS)
        },
        "norm_add_one": bool(norm_add_one),
        "norm_par_err": round(float(norm_par_err), 6),
    }


def extract_head_c10_exact_post_attn_norm(
    model: Any,
    lm: Any,
    layers: Any,
    norm: Any,
    W_d10_f: Any,
    softcap: float,
    items: list[dict[str, Any]],
    gtok: Any,
    pad_id: int,
    scan_layers: list[int],
    batch_size: int = 32,
) -> dict[str, Any]:
    """
    Exact Gemma-4 direct logit contribution including EACH layer's `post_attention_layernorm`
    exact frozen linear inverse-RMS scale (because Gemma 4 uses sandwich norms:
    `residual = residual + post_attention_layernorm(self_attn(...))`!).
    """
    import torch
    import torch.nn.functional as F

    N = len(items)
    id_lists = [gp_mod.encode_with_bos(gtok, x["prompt"]) for x in items]
    p_new, p_fst, v_new, v_fst = [], [], [], []
    for x in items:
        sn = x["spans"][x["k_ans"]]
        sf = x["spans"][x["stale_stmt_idxs"][0]]
        p_new.append(fb_mod.locate_single_char_tok(gtok, x["prompt"], sn["val_s"], sn["val_e"], str(x["ans_val"])))
        p_fst.append(fb_mod.locate_single_char_tok(gtok, x["prompt"], sf["val_s"], sf["val_e"], str(x["stale_vals"][0])))
        v_new.append(int(x["ans_val"]))
        v_fst.append(int(x["stale_vals"][0]))

    ch_layers = sorted(set(li for li, _ in CHOOSER_HEADS))
    ch_new = np.zeros((len(CHOOSER_HEADS), N), dtype=np.float32)
    ch_fst = np.zeros((len(CHOOSER_HEADS), N), dtype=np.float32)
    ch_idx_map = {lh: i for i, lh in enumerate(CHOOSER_HEADS)}

    prev = gp_mod.set_gemma_attn_impl(model, "eager")
    cur_bidxs: list[int] = []
    cur_last: Any = None
    d10_raw = np.empty((len(scan_layers), N_Q_HEADS, N, 10), dtype=np.float32)
    d10_jac = np.empty((len(scan_layers), N_Q_HEADS, N, 10), dtype=np.float32)
    sl_to_idx = {li: idx for idx, li in enumerate(scan_layers)}

    batch_hw: dict[int, Any] = {}
    batch_pa_scale: dict[int, Any] = {}
    batch_fn_pre: list[Any] = []
    batch_fn_post: list[Any] = []
    hooks = []

    def _mk_ah(li: int):
        hs = [hi for l2, hi in CHOOSER_HEADS if l2 == li]
        def _post(_m, _a, ret):
            aw = ret[1]
            assert aw is not None
            B = aw.shape[0]
            bar = torch.arange(B, device=aw.device)
            pr = aw[bar, :, cur_last, :].float()
            pn = torch.tensor([p_new[i] for i in cur_bidxs], dtype=torch.long, device=aw.device)
            pf = torch.tensor([p_fst[i] for i in cur_bidxs], dtype=torch.long, device=aw.device)
            for hi in hs:
                ci = ch_idx_map[(li, hi)]
                ch_new[ci, cur_bidxs] = pr[bar, hi, pn].cpu().numpy()
                ch_fst[ci, cur_bidxs] = pr[bar, hi, pf].cpu().numpy()
        return _post

    for li in ch_layers:
        hooks.append(layers[li].self_attn.register_forward_hook(_mk_ah(li)))

    pa_checked: set[int] = set()
    pa_add_one: dict[int, bool] = {}

    def _mk_oh(li: int):
        sa = layers[li].self_attn
        hd = int(sa.head_dim)
        op_w = sa.o_proj.weight
        def _pre(_m, args):
            z = args[0]
            B = z.shape[0]
            bar = torch.arange(B, device=z.device)
            zt = z[bar, cur_last, :].view(B, N_Q_HEADS, hd).float()
            ws = op_w.float().view(op_w.shape[0], N_Q_HEADS, hd)
            batch_hw[li] = torch.einsum("bhd,ohd->bho", zt, ws)
        return _pre

    def _mk_pa(li: int):
        paln = layers[li].post_attention_layernorm
        peps = float(getattr(paln, "eps", getattr(paln, "variance_epsilon", 1e-6)))
        pw = paln.weight.detach().float()
        def _post(_m, args, out):
            x = args[0]
            B = x.shape[0]
            bar = torch.arange(B, device=x.device)
            xp = x[bar, cur_last, :].float()
            yo = out[bar, cur_last, :].float()
            ir = torch.rsqrt(xp.pow(2).mean(dim=-1, keepdim=True) + peps)
            if li not in pa_checked:
                e0 = float((xp * ir * pw - yo).abs().max().item())
                e1 = float((xp * ir * (1.0 + pw) - yo).abs().max().item())
                pa_add_one[li] = e1 < e0
                m_best = float(((xp * ir * ((1.0 + pw) if pa_add_one[li] else pw)) - yo).abs().mean().item()); assert m_best < 0.05 and min(e0, e1) < 2.5, f"L{li} post_attn_ln parity fail: max={min(e0,e1)} mean={m_best}"
                pa_checked.add(li)
            sw = (1.0 + pw) if pa_add_one[li] else pw
            # Also apply layer_scalar if Gemma4 decoder layer multiplies residual output? No, paln output is added to residual directly; we check exact sum!
            batch_pa_scale[li] = ir * sw.view(1, -1)  # [B, D]
        return _post

    for li in scan_layers:
        hooks.append(layers[li].self_attn.o_proj.register_forward_pre_hook(_mk_oh(li)))
        if hasattr(layers[li], "post_attention_layernorm") and layers[li].post_attention_layernorm is not None:
            hooks.append(layers[li].post_attention_layernorm.register_forward_hook(_mk_pa(li)))

    def _fn_post(_m, args, out):
        x = args[0]
        B = x.shape[0]
        bar = torch.arange(B, device=x.device)
        batch_fn_pre.append(x[bar, cur_last, :].float().clone())
        batch_fn_post.append(out[bar, cur_last, :].float().clone())

    hooks.append(norm.register_forward_hook(_fn_post))
    feps = float(getattr(norm, "eps", getattr(norm, "variance_epsilon", 1e-6)))
    fw = norm.weight.detach().float()
    fn_checked = False
    fn_add_one = False
    fn_par_err = 0.0

    # Account for cumulative layer_scalar product (Gemma-4 scales decoder output by layer_scalar!)
    ls_after: dict[int, float] = {}
    n_tot_l = len(layers)
    for li in scan_layers:
        prod = 1.0
        for lj in range(li, n_tot_l):
            ls_p = getattr(layers[lj], "layer_scalar", None)
            if ls_p is not None:
                prod *= float(ls_p.detach().float().item())
        ls_after[li] = prod

    order = sorted(range(N), key=lambda i: len(id_lists[i]))
    try:
        with torch.inference_mode():
            for b0 in range(0, N, batch_size):
                cur_bidxs = order[b0 : b0 + batch_size]
                lens = [len(id_lists[i]) for i in cur_bidxs]
                maxL = max(lens)
                B = len(cur_bidxs)
                inp = torch.full((B, maxL), pad_id, dtype=torch.long, device=W_d10_f.device)
                am = torch.zeros((B, maxL), dtype=torch.long, device=W_d10_f.device)
                for bi, i in enumerate(cur_bidxs):
                    inp[bi, : lens[bi]] = torch.tensor(id_lists[i], dtype=torch.long, device=W_d10_f.device)
                    am[bi, : lens[bi]] = 1
                cur_last = torch.tensor([L - 1 for L in lens], dtype=torch.long, device=W_d10_f.device)
                batch_hw.clear()
                batch_pa_scale.clear()
                batch_fn_pre.clear()
                batch_fn_post.clear()
                _ = lm(input_ids=inp, attention_mask=am, use_cache=False)

                xp = batch_fn_pre[0]
                yo = batch_fn_post[0]
                ir_f = torch.rsqrt(xp.pow(2).mean(dim=-1, keepdim=True) + feps)
                if not fn_checked:
                    e0 = float((xp * ir_f * fw - yo).abs().max().item())
                    e1 = float((xp * ir_f * (1.0 + fw) - yo).abs().max().item())
                    fn_add_one = e1 < e0
                    fn_par_err = min(e0, e1)
                    fm_best = float(((xp * ir_f * ((1.0 + fw) if fn_add_one else fw)) - yo).abs().mean().item()); assert fm_best < 0.05 and fn_par_err < 2.5, f"Final norm parity fail: max={fn_par_err} mean={fm_best}"
                    fn_checked = True
                fsw = (1.0 + fw) if fn_add_one else fw
                fin_scale = ir_f * fsw.view(1, -1)  # [B, D]

                z10 = F.linear(yo, W_d10_f)
                jac10 = 1.0 - torch.tanh(z10 / float(softcap)).pow(2)

                for li in scan_layers:
                    sidx = sl_to_idx[li]
                    hw = batch_hw[li]  # [B, 8, D]
                    tot_sc = fin_scale * ls_after[li]
                    if li in batch_pa_scale:
                        tot_sc = tot_sc * batch_pa_scale[li]
                    l_raw = torch.einsum("bho,co->bhc", hw * tot_sc.unsqueeze(1), W_d10_f)
                    l_jac = l_raw * jac10.unsqueeze(1)
                    d10_raw[sidx, :, cur_bidxs, :] = l_raw.cpu().numpy()
                    d10_jac[sidx, :, cur_bidxs, :] = l_jac.cpu().numpy()
    finally:
        for hk in hooks:
            hk.remove()
        gp_mod.set_gemma_attn_impl(model, prev[2] or "sdpa")

    mean_new = ch_new.mean(axis=0)
    mean_fst = ch_fst.mean(axis=0)
    att_is_new = mean_new >= mean_fst
    att_v = np.where(att_is_new, v_new, v_fst)
    oth_v = np.where(att_is_new, v_fst, v_new)
    return {
        "d10_raw": d10_raw,
        "d10_jac": d10_jac,
        "att_v": att_v,
        "oth_v": oth_v,
        "v_new": np.asarray(v_new),
        "v_fst": np.asarray(v_fst),
        "frac_att_newest": float(att_is_new.mean()),
        "chooser_attn": {
            f"L{li}H{hi}": {
                "newest": round(float(ch_new[i].mean()), 5),
                "first": round(float(ch_fst[i].mean()), 5),
            }
            for i, (li, hi) in enumerate(CHOOSER_HEADS)
        },
        "fn_add_one": bool(fn_add_one),
        "fn_par_err": round(float(fn_par_err), 6),
        "layer_scalar_cum_sample": {str(li): round(ls_after[li], 5) for li in (24, 29, 30, 34)},
    }


def summarize_c10_for_head(d10: np.ndarray, att_v: np.ndarray, oth_v: np.ndarray, v_new: np.ndarray, v_fst: np.ndarray) -> dict[str, float]:
    """d10: [N, 10] -> centered over 10 digits."""
    c10 = d10 - d10.mean(axis=1, keepdims=True)
    idx = np.arange(len(att_v))
    return {
        "c10_att": float(c10[idx, att_v].mean()),
        "c10_oth": float(c10[idx, oth_v].mean()),
        "c10_new": float(c10[idx, v_new].mean()),
        "c10_fst": float(c10[idx, v_fst].mean()),
    }


def eval_zero_group(
    lm: Any,
    layers: Any,
    W_lm: Any,
    softcap: float,
    id_lists: list[list[int]],
    pad_id: int,
    d10_tids: list[int],
    group: list[tuple[int, int]],
    mode: str,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero head slice inputs to o_proj (all_pos or t_read) and run exact chunked fp32 read-out."""
    import torch

    by_l: dict[int, list[int]] = {}
    for li, hi in group:
        by_l.setdefault(li, []).append(hi)

    cur_last: Any = None
    hooks = []

    def _mk(li: int, hs: list[int]):
        hd = int(layers[li].self_attn.head_dim)
        def _pre(_m, args):
            z = args[0].clone()
            if mode == "all_pos":
                for hi in hs:
                    z[:, :, hi * hd : (hi + 1) * hd] = 0
            else:
                bar = torch.arange(z.shape[0], device=z.device)
                for hi in hs:
                    z[bar, cur_last, hi * hd : (hi + 1) * hd] = 0
            return (z,) + args[1:]
        return _pre

    for li, hs in sorted(by_l.items()):
        hooks.append(layers[li].self_attn.o_proj.register_forward_pre_hook(_mk(li, hs)))

    N = len(id_lists)
    V = int(W_lm.shape[0])
    top1 = np.empty(N, dtype=np.int64)
    d10_lg = np.empty((N, 10), dtype=np.float32)
    cls_t = torch.tensor(d10_tids, dtype=torch.long, device=W_lm.device)
    W_cls_f = W_lm.index_select(0, cls_t).detach().float()
    order = sorted(range(N), key=lambda i: len(id_lists[i]))
    try:
        with torch.inference_mode():
            for b0 in range(0, N, batch_size):
                bidxs = order[b0 : b0 + batch_size]
                lens = [len(id_lists[i]) for i in bidxs]
                maxL = max(lens)
                B = len(bidxs)
                inp = torch.full((B, maxL), pad_id, dtype=torch.long, device=W_lm.device)
                am = torch.zeros((B, maxL), dtype=torch.long, device=W_lm.device)
                for bi, i in enumerate(bidxs):
                    inp[bi, : lens[bi]] = torch.tensor(id_lists[i], dtype=torch.long, device=W_lm.device)
                    am[bi, : lens[bi]] = 1
                cur_last = torch.tensor([L - 1 for L in lens], dtype=torch.long, device=W_lm.device)
                hs_out = lm(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state
                hf = hs_out[torch.arange(B, device=W_lm.device), cur_last, :].float()

                best_v = torch.full((B,), -float("inf"), dtype=torch.float32, device=W_lm.device)
                best_i = torch.zeros((B,), dtype=torch.long, device=W_lm.device)
                for v0 in range(0, V, 32768):
                    v1 = min(V, v0 + 32768)
                    z = torch.nn.functional.linear(hf, W_lm[v0:v1].float())
                    mv, mi = z.max(dim=-1)
                    u = mv > best_v
                    best_v = torch.where(u, mv, best_v)
                    best_i = torch.where(u, mi + v0, best_i)
                cz = gp_mod.apply_softcap(torch.nn.functional.linear(hf, W_cls_f), softcap)
                bn = best_i.cpu().numpy()
                cn = cz.cpu().numpy()
                for bi, i in enumerate(bidxs):
                    top1[i] = int(bn[bi])
                    d10_lg[i] = cn[bi]
    finally:
        for hk in hooks:
            hk.remove()
    return top1, d10_lg


def mode_self_test() -> None:
    t0 = time.time()
    assert decide_group_verdict(-0.6, -0.1, -0.4, -0.3, +0.05, 0.0, -0.01, 0.85, -0.04, 0.0, 0.0)["label"] == "DAMPER_IN_GEMMA"
    assert decide_group_verdict(-0.6, -0.1, -0.4, -0.3, -0.05, 0.0, -0.01, 0.85, 0.0, 0.0, 0.0)["label"] == "WORSE"
    assert decide_group_verdict(-0.1, -0.2, -0.1, -0.2, 0.0, 0.01, 0.0, 0.85, 0.0, 0.0, 0.0)["label"] == "NO_DAMPER"
    assert decide_group_verdict(-0.6, -0.1, -0.4, -0.3, 0.0, 0.01, 0.0, 0.98, 0.0, 0.0, 0.0)["label"] == "MIXED"
    assert decide_group_verdict(-0.6, -0.1, -0.4, -0.3, 0.0, 0.01, 0.0, 0.98, 0.0, 0.0, 0.0)["cinc_status"] == "UNTESTABLE_AT_CEILING"
    assert decide_group_verdict(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.85, 0.0, 0.0, 0.0, choosers_valid=False)["label"] == "UNTESTABLE"

    rng = random.Random(SEED_CTRL_RNG)
    ca, cb = sample_layer_matched_controls([(30, 1), (34, 2), (34, 5)], set(CHOOSER_HEADS), rng)
    assert set(ca).isdisjoint(set(cb)) and len(ca) == 3 and sorted(l for l, _ in ca) == [30, 34, 34]
    print(json.dumps({
        "status": "SELF_TEST_PASS",
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "elapsed_sec": round(time.time() - t0, 3),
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
    out_path = Path(args.out)
    snap = hf_hub / "models--google--gemma-4-E2B" / "snapshots" / GEMMA_E2B_REV
    gtok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    pad_id = int(gtok.pad_token_id)
    d10_tids = [int(gtok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)]

    # Datasets
    s2a = gc_mod.ch_mod.generate_lookup_dataset(seed=gc_mod.SEED_SCREEN_2A, n_per_cell=160)
    lk2_fresh = rt_mod.base_mod.generate_lookup_dataset(seed=bnd_mod.SEED_LOOKUP_2A_FRESH, n_per_cell=160)
    s2a_py = [x for x in s2a if x["layout"] == "python_assign" and not x["is_recent"]]
    s2a_pr = [x for x in s2a if x["layout"] == "prose_ledger" and not x["is_recent"]]
    fr_py = [x for x in lk2_fresh if x["layout"] == "python_assign" and not x["is_recent"]]
    fr_pr = [x for x in lk2_fresh if x["layout"] == "prose_ledger" and not x["is_recent"]]

    cd = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_DISC, n_per_form=160)
    cc = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_CONF, n_per_form=160)
    prior_c = {x["prompt"] for fd in (cd, cc) for fdict in fd.values() for lst in fdict.values() for x in lst}
    c2 = gc_mod.generate_census_dataset(seed=bnd_mod.SEED_CENSUS_CONF2, n_per_form=160, exclude_prompts=prior_c)
    cinc_a3_prompts = [cw_mod.to_form_a3(x["prompt"]) for x in c2["compute_inc"]["A"]]
    cinc_a2_prompts = [cw_mod.to_form_a2(x["prompt"]) for x in c2["compute_inc"]["A"]]
    cinc_b_prompts = [x["prompt"] for x in c2["compute_inc"]["B"]]
    cinc_a_ans = [d10_tids[int(x["ans_str"])] for x in c2["compute_inc"]["A"]]
    cinc_b_ans = [d10_tids[int(x["ans_str"])] for x in c2["compute_inc"]["B"]]

    # Load Gemma-4-E2B
    model, lm, layers, norm, lm_head, softcap = gc_mod.load_base_model(snap, "gemma4")
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    W_lm = lm_head.weight.detach()
    dev = W_lm.device
    W_d10_f = W_lm.index_select(0, torch.tensor(d10_tids, dtype=torch.long, device=dev)).float()

    # Startup logit parity assert
    with torch.inference_mode():
        pi, pa = gp_mod.make_padded_batch([gp_mod.encode_with_bos(gtok, s2a_pr[0]["prompt"])], pad_id, dev)
        rl = model(input_ids=pi, attention_mask=pa, logits_to_keep=1, use_cache=False).logits[0, -1, :]
        hl = lm(input_ids=pi, attention_mask=pa, use_cache=False).last_hidden_state[0, -1, :]
        ob = gp_mod.apply_softcap(F.linear(hl, W_lm), softcap)
        par_bf16 = float((ob.float() - rl.float()).abs().max().item())
        assert par_bf16 < 1e-3, f"Startup bf16 parity FAIL: {par_bf16}"
    print(f"[STARTUP PARITY OK] bf16_max={par_bf16:.6f} softcap={softcap}", flush=True)

    # Extract exact post-attn-norm + layer_scalar + final-norm c10 DLA across L24..L34 (88 heads)
    d_s2_py = extract_head_c10_exact_post_attn_norm(model, lm, layers, norm, W_d10_f, float(softcap), s2a_py, gtok, pad_id, SCAN_LAYERS, 32)
    d_s2_pr = extract_head_c10_exact_post_attn_norm(model, lm, layers, norm, W_d10_f, float(softcap), s2a_pr, gtok, pad_id, SCAN_LAYERS, 32)
    d_fr_py = extract_head_c10_exact_post_attn_norm(model, lm, layers, norm, W_d10_f, float(softcap), fr_py, gtok, pad_id, SCAN_LAYERS, 32)
    d_fr_pr = extract_head_c10_exact_post_attn_norm(model, lm, layers, norm, W_d10_f, float(softcap), fr_pr, gtok, pad_id, SCAN_LAYERS, 32)
    print(
        f"[DLA OK] s2a frac_newest py={d_s2_py['frac_att_newest']:.3f} pr={d_s2_pr['frac_att_newest']:.3f} "
        f"fn_add1={d_s2_py['fn_add_one']} fn_err={d_s2_py['fn_par_err']:.5f} ls={d_s2_py['layer_scalar_cum_sample']}",
        flush=True,
    )

    sl_to_idx = {li: idx for idx, li in enumerate(SCAN_LAYERS)}
    tc_types = model.config.get_text_config().layer_types

    def _build_ranking(layer_list: list[int], excl: set[tuple[int, int]]) -> list[dict[str, Any]]:
        rows = []
        for li in layer_list:
            si = sl_to_idx[li]
            for hi in range(N_Q_HEADS):
                if (li, hi) in excl:
                    continue
                spy = summarize_c10_for_head(d_s2_py["d10_raw"][si, hi], d_s2_py["att_v"], d_s2_py["oth_v"], d_s2_py["v_new"], d_s2_py["v_fst"])
                spr = summarize_c10_for_head(d_s2_pr["d10_raw"][si, hi], d_s2_pr["att_v"], d_s2_pr["oth_v"], d_s2_pr["v_new"], d_s2_pr["v_fst"])
                jpy = summarize_c10_for_head(d_s2_py["d10_jac"][si, hi], d_s2_py["att_v"], d_s2_py["oth_v"], d_s2_py["v_new"], d_s2_py["v_fst"])
                jpr = summarize_c10_for_head(d_s2_pr["d10_jac"][si, hi], d_s2_pr["att_v"], d_s2_pr["oth_v"], d_s2_pr["v_new"], d_s2_pr["v_fst"])
                rows.append({
                    "head": f"L{li}H{hi}",
                    "layer": li,
                    "h": hi,
                    "layer_type": str(tc_types[li]),
                    "mean_c10_att": round(0.5 * (spy["c10_att"] + spr["c10_att"]), 5),
                    "py_c10_att": round(spy["c10_att"], 5),
                    "py_c10_oth": round(spy["c10_oth"], 5),
                    "pr_c10_att": round(spr["c10_att"], 5),
                    "pr_c10_oth": round(spr["c10_oth"], 5),
                    "mean_jac_att": round(0.5 * (jpy["c10_att"] + jpr["c10_att"]), 5),
                })
        rows.sort(key=lambda r: r["mean_c10_att"])
        return rows

    rank_L30_34 = _build_ranking(list(range(30, 35)), set())
    rank_L25_34_excl = _build_ranking(list(range(25, 35)), set(CHOOSER_HEADS))
    rank_L24_34_all = _build_ranking(SCAN_LAYERS, set())

    print("  [TOP-8 L30..34]:", [(r["head"], r["layer_type"][:4], r["mean_c10_att"], r["py_c10_att"], r["pr_c10_att"]) for r in rank_L30_34[:8]], flush=True)
    print("  [TOP-8 L25..34 excl choosers]:", [(r["head"], r["layer_type"][:4], r["mean_c10_att"], r["py_c10_att"], r["pr_c10_att"]) for r in rank_L25_34_excl[:8]], flush=True)
    ch_rows = [r for r in rank_L24_34_all if (r["layer"], r["h"]) in set(CHOOSER_HEADS)]
    print("  [CHOOSER HEADS DLA (incl. L29H0!)]:", [(r["head"], r["mean_c10_att"], r["py_c10_att"], r["pr_c10_att"]) for r in ch_rows], flush=True)

    # Groups + matched random controls (same exact layer counts -> full vs sliding preserved!)
    rng = random.Random(SEED_CTRL_RNG)
    top3_a = [(r["layer"], r["h"]) for r in rank_L30_34[:3]]
    top3_b = [(r["layer"], r["h"]) for r in rank_L25_34_excl[:3]]
    top3_all = [(r["layer"], r["h"]) for r in rank_L24_34_all[:3]]

    ca_a, cb_a = sample_layer_matched_controls(top3_a, set(CHOOSER_HEADS), rng)
    ca_b, cb_b = sample_layer_matched_controls(top3_b, set(CHOOSER_HEADS), rng)
    groups: dict[str, list[tuple[int, int]]] = {
        "TOP3_L30_34": sorted(top3_a),
        "CTRL_A_a": ca_a,
        "CTRL_A_b": cb_a,
        "TOP3_L25_34": sorted(top3_b),
        "CTRL_B_a": ca_b,
        "CTRL_B_b": cb_b,
        "L29H0_solo": [(29, 0)],
    }
    if set(top3_all) != set(top3_b) and set(top3_all) != set(top3_a):
        ca_x, cb_x = sample_layer_matched_controls(top3_all, set(), rng)
        groups["TOP3_L24_34_ALL"] = sorted(top3_all)
        groups["CTRL_ALL_a"] = ca_x
        groups["CTRL_ALL_b"] = cb_x

    # Build flat single-token eval bank for zeroing
    flat_ids: list[list[int]] = []
    flat_ans: list[int] = []
    slices: dict[str, tuple[int, int]] = {}

    def _add(nm: str, prompts: list[str], ans_tids: list[int]) -> None:
        i0 = len(flat_ids)
        for p, a in zip(prompts, ans_tids):
            flat_ids.append(gp_mod.encode_with_bos(gtok, p))
            flat_ans.append(int(a))
        slices[nm] = (i0, len(flat_ids))

    _add("s2a:python_assign_nr", [x["prompt"] for x in s2a_py], [d10_tids[int(x["ans_val"])] for x in s2a_py])
    _add("s2a:prose_ledger_nr", [x["prompt"] for x in s2a_pr], [d10_tids[int(x["ans_val"])] for x in s2a_pr])
    _add("lk2_fresh:all_1280", [x["prompt"] for x in lk2_fresh], [d10_tids[int(x["ans_val"])] for x in lk2_fresh])
    _add("cinc:A3", cinc_a3_prompts, cinc_a_ans)
    _add("cinc:A2", cinc_a2_prompts, cinc_a_ans)
    _add("cinc:B", cinc_b_prompts, cinc_b_ans)

    lk2_cell_idxs: dict[str, list[int]] = {}
    for i, x in enumerate(lk2_fresh):
        tag = f"lk2_fresh:{x['layout']}_{'r' if x['is_recent'] else 'nr'}"
        lk2_cell_idxs.setdefault(tag, []).append(i)
    ans_arr = np.asarray(flat_ans, dtype=np.int64)

    def _score_acc(t1: np.ndarray) -> dict[str, float]:
        out: dict[str, float] = {}
        for nm, (i0, i1) in slices.items():
            out[nm] = round(float((t1[i0:i1] == ans_arr[i0:i1]).mean()), 5)
        f0, _ = slices["lk2_fresh:all_1280"]
        for ctag, idxs in sorted(lk2_cell_idxs.items()):
            ia = np.asarray(idxs) + f0
            out[ctag] = round(float((t1[ia] == ans_arr[ia]).mean()), 5)
        return out

    def _exact_zero_dlogit_c10(base_lg: np.ndarray, z_lg: np.ndarray, sl_key: str, d_obj: dict[str, Any]) -> dict[str, float]:
        """Exact contribution = base_c10 - zeroed_c10 (negative => head pushes digit DOWN!)."""
        i0, i1 = slices[sl_key]
        if sl_key == "lk2_fresh:all_1280":
            raise ValueError("pass sub-indices")
        diff = base_lg[i0:i1] - z_lg[i0:i1]
        c = diff - diff.mean(axis=1, keepdims=True)
        ar = np.arange(len(d_obj["att_v"]))
        return {
            "exact_c10_att": round(float(c[ar, d_obj["att_v"]].mean()), 5),
            "exact_c10_oth": round(float(c[ar, d_obj["oth_v"]].mean()), 5),
            "exact_c10_new": round(float(c[ar, d_obj["v_new"]].mean()), 5),
            "exact_c10_fst": round(float(c[ar, d_obj["v_fst"]].mean()), 5),
        }

    # Baseline
    t1_base, lg_base = eval_zero_group(lm, layers, W_lm, float(softcap), flat_ids, pad_id, d10_tids, [], "all_pos", 32)
    base_acc = _score_acc(t1_base)
    print(
        f"\n=== GEMMA-4-E2B BASE === cinc:A3={base_acc['cinc:A3']:.4f} A2={base_acc['cinc:A2']:.4f} B={base_acc['cinc:B']:.4f} "
        f"| lk2 all={base_acc['lk2_fresh:all_1280']:.4f} py_nr={base_acc['lk2_fresh:python_assign_nr']:.4f} pr_nr={base_acc['lk2_fresh:prose_ledger_nr']:.4f}",
        flush=True,
    )

    zero_acc: dict[str, dict[str, Any]] = {"all_pos": {}, "t_read": {}}
    zero_dacc: dict[str, dict[str, Any]] = {"all_pos": {}, "t_read": {}}
    exact_zero_c10_tread: dict[str, Any] = {}
    for mode in ("all_pos", "t_read"):
        for gname, gheads in groups.items():
            t1_g, lg_g = eval_zero_group(lm, layers, W_lm, float(softcap), flat_ids, pad_id, d10_tids, gheads, mode, 32)
            ac = _score_acc(t1_g)
            zero_acc[mode][gname] = ac
            zero_dacc[mode][gname] = {k: round(float(ac[k] - base_acc[k]), 5) for k in ac}
            if mode == "t_read":
                exact_zero_c10_tread[gname] = {
                    "s2a_py_nr": _exact_zero_dlogit_c10(lg_base, lg_g, "s2a:python_assign_nr", d_s2_py),
                    "s2a_pr_nr": _exact_zero_dlogit_c10(lg_base, lg_g, "s2a:prose_ledger_nr", d_s2_pr),
                }
                # Also held-out fresh py_nr / pr_nr exact zero-out softcapped dlogit!
                f0, _ = slices["lk2_fresh:all_1280"]
                for tag, ckey, dobj in [
                    ("fresh_py_nr", "lk2_fresh:python_assign_nr", d_fr_py),
                    ("fresh_pr_nr", "lk2_fresh:prose_ledger_nr", d_fr_pr),
                ]:
                    ia = np.asarray(lk2_cell_idxs[ckey]) + f0
                    diff = lg_base[ia] - lg_g[ia]
                    c = diff - diff.mean(axis=1, keepdims=True)
                    ar = np.arange(len(dobj["att_v"]))
                    exact_zero_c10_tread[gname][tag] = {
                        "exact_c10_att": round(float(c[ar, dobj["att_v"]].mean()), 5),
                        "exact_c10_oth": round(float(c[ar, dobj["oth_v"]].mean()), 5),
                        "exact_c10_new": round(float(c[ar, dobj["v_new"]].mean()), 5),
                        "exact_c10_fst": round(float(c[ar, dobj["v_fst"]].mean()), 5),
                    }

    # Group linear DLA summary
    group_dla: dict[str, Any] = {}
    for gname in [k for k in groups if k.startswith("TOP3_") or k == "L29H0_solo"]:
        gh = groups[gname]
        gd = {}
        for sk, dobj in [("s2a_py_nr", d_s2_py), ("s2a_pr_nr", d_s2_pr), ("fresh_py_nr", d_fr_py), ("fresh_pr_nr", d_fr_pr)]:
            sm_raw = sum(dobj["d10_raw"][sl_to_idx[li], hi] for li, hi in gh)
            sm_jac = sum(dobj["d10_jac"][sl_to_idx[li], hi] for li, hi in gh)
            sr = summarize_c10_for_head(sm_raw, dobj["att_v"], dobj["oth_v"], dobj["v_new"], dobj["v_fst"])
            sj = summarize_c10_for_head(sm_jac, dobj["att_v"], dobj["oth_v"], dobj["v_new"], dobj["v_fst"])
            gd[sk] = {
                "raw_c10_att": round(sr["c10_att"], 5),
                "raw_c10_oth": round(sr["c10_oth"], 5),
                "jac_c10_att": round(sj["c10_att"], 5),
                "jac_c10_oth": round(sj["c10_oth"], 5),
            }
        group_dla[gname] = gd

    # Verdicts (primary: held-out lk2_fresh + cinc:A3 [< 0.95!]; also s2a & exact_zero_c10 check!)
    verdicts: dict[str, Any] = {}
    eval_pairs = [("TOP3_L30_34", "CTRL_A_a", "CTRL_A_b"), ("TOP3_L25_34", "CTRL_B_a", "CTRL_B_b")]
    if "TOP3_L24_34_ALL" in groups:
        eval_pairs.append(("TOP3_L24_34_ALL", "CTRL_ALL_a", "CTRL_ALL_b"))
    for gn, ca_n, cb_n in eval_pairs:
        for sp_nm, pr_key, d_pr, d_py in [
            ("fresh", "lk2_fresh:prose_ledger_nr", "fresh_pr_nr", "fresh_py_nr"),
            ("s2a", "s2a:prose_ledger_nr", "s2a_pr_nr", "s2a_py_nr"),
        ]:
            for mode in ("all_pos", "t_read"):
                v_lin = decide_group_verdict(
                    group_dla[gn][d_pr]["raw_c10_att"], group_dla[gn][d_pr]["raw_c10_oth"],
                    group_dla[gn][d_py]["raw_c10_att"], group_dla[gn][d_py]["raw_c10_oth"],
                    zero_dacc[mode][gn][pr_key], zero_dacc[mode][ca_n][pr_key], zero_dacc[mode][cb_n][pr_key],
                    base_acc["cinc:A3"], zero_dacc[mode][gn]["cinc:A3"], zero_dacc[mode][ca_n]["cinc:A3"], zero_dacc[mode][cb_n]["cinc:A3"],
                )
                verdicts[f"{gn}|{sp_nm}|{mode}"] = v_lin
            print(
                f"  {gn:16s}|{sp_nm:5s}|AP: {verdicts[f'{gn}|{sp_nm}|all_pos']['label']:16s} "
                f"| pr_c10={group_dla[gn][d_pr]['raw_c10_att']:+.3f}/{group_dla[gn][d_pr]['raw_c10_oth']:+.3f} "
                f"py={group_dla[gn][d_py]['raw_c10_att']:+.3f}/{group_dla[gn][d_py]['raw_c10_oth']:+.3f} "
                f"| pr_d={zero_dacc['all_pos'][gn][pr_key]:+.4f} (c {zero_dacc['all_pos'][ca_n][pr_key]:+.4f}/{zero_dacc['all_pos'][cb_n][pr_key]:+.4f}) "
                f"| cIncA3_d={zero_dacc['all_pos'][gn]['cinc:A3']:+.4f} (c {zero_dacc['all_pos'][ca_n]['cinc:A3']:+.4f}/{zero_dacc['all_pos'][cb_n]['cinc:A3']:+.4f})",
                flush=True,
            )

    print(
        f"  L29H0_solo exact t_read c10: fresh_pr={exact_zero_c10_tread['L29H0_solo']['fresh_pr_nr']} "
        f"fresh_py={exact_zero_c10_tread['L29H0_solo']['fresh_py_nr']} "
        f"| d_pr_nr={zero_dacc['all_pos']['L29H0_solo']['lk2_fresh:prose_ledger_nr']:+.4f} "
        f"d_py_nr={zero_dacc['all_pos']['L29H0_solo']['lk2_fresh:python_assign_nr']:+.4f} "
        f"d_cIncA3={zero_dacc['all_pos']['L29H0_solo']['cinc:A3']:+.4f}",
        flush=True,
    )

    del model, lm, layers, norm, lm_head, W_lm, W_d10_f
    gc.collect()
    torch.cuda.empty_cache()

    report = {
        "status": "OK",
        "experiment": "DAMPER_IN_GEMMA",
        "authority_ref": "Author Note 2026-12-06 ~20:30 PT Item 2 + ~19:45 PT Item 1e (WORSE) + ~20:30 PT Item 1d (non-ceiling).",
        "independent_lineage_note": "google/gemma-4-E2B is an independent model lineage from Qwen3.",
        "fp32_readout_note": "Single-token accuracy uses the exact chunked fp32 read-out (matches fp64 on 400/400 on 0.6B; bf16 matches 379, bs=32).",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "model": f"google/gemma-4-E2B@{GEMMA_E2B_REV[:12]}",
        "startup_bf16_parity_max_abs_diff": round(par_bf16, 6),
        "ctrl_rng_seed": SEED_CTRL_RNG,
        "chooser_heads": [f"L{l}H{h}" for l, h in CHOOSER_HEADS],
        "chooser_stats": {
            "s2a_py_nr": {"frac_att_newest": round(d_s2_py["frac_att_newest"], 4), "attn": d_s2_py["chooser_attn"]},
            "s2a_pr_nr": {"frac_att_newest": round(d_s2_pr["frac_att_newest"], 4), "attn": d_s2_pr["chooser_attn"]},
            "fresh_py_nr": {"frac_att_newest": round(d_fr_py["frac_att_newest"], 4), "attn": d_fr_py["chooser_attn"]},
            "fresh_pr_nr": {"frac_att_newest": round(d_fr_pr["frac_att_newest"], 4), "attn": d_fr_pr["chooser_attn"]},
        },
        "groups": {k: [f"L{l}H{h}" for l, h in v] for k, v in groups.items()},
        "verdicts": verdicts,
        "group_dla_linear": group_dla,
        "exact_zero_softcapped_c10_tread": exact_zero_c10_tread,
        "base_acc": base_acc,
        "zero_acc": zero_acc,
        "zero_dacc": zero_dacc,
        "ranked_L30_34_40heads": rank_L30_34,
        "ranked_L25_34_excl_choosers_78heads": rank_L25_34_excl,
        "chooser_heads_dla_s2a": ch_rows,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    rsha = sha256_file(out_path)
    print(f"[DONE] Wrote {out_path.name} ({out_path.stat().st_size / 1024:.1f} KB, sha={rsha}) in {report['elapsed_sec']}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self-test", "run"), required=True)
    ap.add_argument("--hf-hub", type=str, default=str(default_hf_hub()))
    ap.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    args = ap.parse_args()
    if args.mode == "self-test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
