#!/usr/bin/env python3
"""Test D — D0 Curvature Audit: does the frozen K-FAC protection measure go stale along the edit?

Implements AUTHOR'S NOTE (2026-12-07 17:50 PT + 18:00 PT Queue B):
  - Forward/backward ONLY, ZERO training, ZERO held-out items ever loaded onto GPU
    (no alias_chain, no func_arg_binding, no eval items).
  - Shared frozen non-test pool (exact Test B / Test C / PROTECTED_BROAD pool, 3,168 pos, M = 2):
      * wt2_fisher  (64 x 16 = 1,024 pos, BOS-prefixed, SHA 15d6303f...)
      * chat_fisher (64 x 16 = 1,024 pos, SHA 1912eb84..., untouched greedy replies <= 48 toks)
      * X_struct    (14 cells x 80 = 1,120 pos, SHA 4244700d...)
  - Held-back chat for line test (disjoint cal_local prompts, 0 overlap w/ chat_fisher, KL_POOL,
    chat50, or eval): chat_hold (32 x 16 = 512 pos), plus wt_hold (32 x 16 = 512 pos) companion.
  - Required deltas (13):
      * TESTC_KFAC x 3      (CHAT_OWN, L27/29, frozen_testb_bundle.pt cb1a08bd...)
      * CTRL_TESTC_KFAC x 3 (CTRL_CHAT_OWN, L24/27/29, ctrl_kfac_all.pt 73815776...)
      * PROTECTED_BROAD x 3 (CHAT_OWN, L27/29, frozen_testb_bundle.pt cb1a08bd...)
      * NARROW x 3          (unprotected positive control, CHAT_OWN, 93b4b8b)
      * NOPEN_KL0_s101 x 1  (unprotected positive control, CHAT_OWN, d7d94a4)
  - Tagged exploratory companions (4):
      * CTRL_PROTECTED_BROAD x 3    (CTRL_CHAT_OWN, L24/27/29, ctrl_kfac_all.pt)
      * PROTECTED_BROAD_NOOV_s101   (CHAT_OWN, L27/29, its own 4-cell 2,368-pos pool)
  - Measurements:
      (a) Noise floor at W_0: rebuild (A_0', G_0') twice with fresh draw seeds
          (20262631, 20262632). Parity: rel_diff(A_0', A_0) <= 1e-4. Report G drift & R_floor.
      (b) Curvature at W_end: rebuild (A_end, G_end) with Categorical(p_end) draws
          (seed 20262633). Parity: A at earliest edited layer rel_diff <= 1e-4 (+ direct
          L0..start_layer h_in check on sample items). Report per-layer drift, R_curv, R_curv/R_floor.
      (c) Line test: W_t = W_0 + t*dW, t in {0.25, 0.5, 0.75, 1.0}. Exact fp32 full-vocab
          KL(p_0 || p_t) with float64 accumulation on non-test pool & held-back chat.
          Report KL(t)/t^2, ratio to K-FAC prediction (t^2/2)*Tr(dW^T G_0 dW A_0), forward dtype,
          plus an fp32-tail (L27..L34) rounding diagnostic on TESTC_KFAC_s101 & NARROW_s101.
  - Also exposes reusable helpers so D0 can be repeated cleanly on S_HEAD_ARM deltas later.

Exploratory open-book audit only (0 paper/ diffs; zero raw prompt/reply text stored).
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import sys
import tempfile
import time
from collections import UserDict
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
import run_exploratory_gemma4_e2b_it_alias_line_swap_cuda as sw_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step0_loop_cuda as s0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_protected_broad_cuda as pb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testb_replay_fisher_cuda as tb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
MC_SAMPLES = 2
T_GRID = (0.25, 0.5, 0.75, 1.0)
A_PARITY_TOL = 1e-4
KFAC_FLAT_LO = 0.67
KFAC_FLAT_HI = 1.50
LINE_KL1_MIN = 1e-4
LINE_REL_TOL = 0.30

# Disjoint seeds strictly above PROTECTED_BROAD (20262625)
SEED_D0_FLOOR_1 = 20262631
SEED_D0_FLOOR_2 = 20262632
SEED_D0_END = 20262633

EXPECTED_BUNDLE_SHA = "cb1a08bd473aaced8cf15694484a32a273e1fa6b5a3dedcc554917629b3ebd20"
EXPECTED_CTRL_KFAC_SHA = "73815776b7d8af6e775963aeb164f8157fd3c82d586dab411739b6753f1dc8b4"
EXPECTED_XSTRUCT_FULL_SHA = "4244700dc2c0a7ed56424ded9e292c3bc9649cbc8312350564316ae64e2014f3"
EXPECTED_WT2_FISH_SHA = "15d6303f6eb5744d8099368f89a1b7a5439c3dded75c8002a9833f139b1de024"
EXPECTED_CHAT_FISH_SHA = "1912eb84f48a2641dc2fc6bfafe4c0d320cd56782b50ee7af93a0e253200ec60"
EXPECTED_STEP2_SHA = "6612d13fb86b9ba948a580fc04bd5d638ff871f401a3bfab3b60aabf6a90c753"
EXPECTED_TESTC_SHA = "035559f2b4b9365f2c941984f0a90b9a97392723f1cf69355424c721b7cc8c44"
EXPECTED_NOPEN_SHA = "994af079d91dd55b427ebf5c876725abcd517d1c2c6769ca38f5c4e85ecc8a45"
EXPECTED_PB_SHA = "89d3ff2beb9367292357f6df89660b7e90971c435843e9c928e50ad8289cd387"


def default_v4_dir() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock"


def default_report_path() -> Path:
    return default_v4_dir() / "exploratory_gemma4_e2b_it_testd_d0_curvature_report.json"


def rel_frob_diff(a: Any, b: Any) -> float:
    import torch
    af = a.detach().to(torch.float64)
    bf = b.detach().to(torch.float64)
    nb = float(bf.norm().item())
    if nb == 0.0:
        return float(af.norm().item())
    return float((af - bf).norm().item() / nb)


def quad_tr_f64(dW: Any, G: Any, A: Any) -> float:
    """Exact float64 Tr(dW^T @ G @ dW @ A) for symmetric A, G (NO 0.5 factor)."""
    import torch
    dw = dW.detach().to(torch.float64)
    g = G.detach().to(torch.float64)
    a = A.detach().to(torch.float64)
    return float(((g @ dw) * (dw @ a.T)).sum().item())


def sum_quad_tr(
    dq: dict[tuple[int, int], Any],
    G_map: dict[tuple[int, int], Any],
    A_map: dict[int, Any],
) -> tuple[float, dict[str, float]]:
    tot = 0.0
    per_h: dict[str, float] = {}
    for (li, hi), dw in sorted(dq.items()):
        v = quad_tr_f64(dw, G_map[(li, hi)], A_map[li])
        per_h[f"L{li}H{hi}"] = v
        tot += v
    return tot, per_h


def load_delta_dq(pt_path: Path) -> tuple[dict[tuple[int, int], Any], dict[str, Any], str]:
    import torch
    sha = old_s2.sha256_file(pt_path)
    pay = torch.load(pt_path, map_location="cpu", weights_only=True)
    dq: dict[tuple[int, int], Any] = {}
    for k, v in sorted(pay["dq"].items()):
        li_s, hi_s = str(k).split(":")
        dq[(int(li_s), int(hi_s))] = v.detach().to(torch.float32).cpu().clone()
    meta = json.loads(str(pay["meta_json"])) if "meta_json" in pay else {}
    return dq, meta, sha


def apply_scaled_delta_bf16(
    lm: Any,
    orig_snap: dict[str, Any],
    dq: dict[tuple[int, int], Any],
    scale: float,
) -> None:
    """Apply W_t = W_0 + scale * dW in bf16 (exact match to apply_gemma_delta_any_hd at scale=1)."""
    import torch
    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    if scale == 0.0:
        return
    with torch.no_grad():
        for (li, hi), d_cpu in sorted(dq.items()):
            sa = lm.layers[li].self_attn
            hd = int(sa.head_dim)
            w = sa.q_proj.weight
            r0, r1 = hi * hd, (hi + 1) * hd
            w_new = (orig_snap["q"][li][r0:r1].float() + float(scale) * d_cpu.float()).to(dtype=w.dtype, device=w.device)
            w[r0:r1].copy_(w_new)


def select_wt2_positions(blks: list[dict[str, Any]], pos_per: int = tb_mod.WT2_FISHER_POS_PER) -> list[tuple[list[int], list[int]]]:
    """Exact position selection matching tb_mod.accumulate_true_fisher_kfac lines 90-95."""
    out: list[tuple[list[int], list[int]]] = []
    for blk in blks:
        sb, sp = [], []
        for j, lj in enumerate(blk["lens"]):
            pts = sorted(set(np.linspace(4, lj - 2, pos_per, dtype=int).tolist()))
            for pt in pts:
                sb.append(j); sp.append(int(pt))
        out.append((sb, sp))
    return out


def select_chat_positions(
    blks: list[dict[str, Any]],
    prompt_lens: list[int],
    pos_per: int = tb_mod.CHAT_FISHER_POS_PER,
) -> list[tuple[list[int], list[int]]]:
    """Exact position selection matching tb_mod.accumulate_true_fisher_kfac lines 99-110."""
    out: list[tuple[list[int], list[int]]] = []
    c_off = 0
    for blk in blks:
        sb, sp = [], []
        for j, lj in enumerate(blk["lens"]):
            pl = prompt_lens[c_off + j]
            lo, hi_p = max(1, pl - 1), lj - 2
            if hi_p >= lo:
                k_take = min(pos_per, hi_p - lo + 1)
                pts = sorted(set(np.linspace(lo, hi_p, k_take, dtype=int).tolist()))
                for pt in pts:
                    sb.append(j); sp.append(int(pt))
        c_off += len(blk["lens"])
        out.append((sb, sp))
    return out


def exact_fp64_kl_sum_from_hidden(
    h0_cpu_or_gpu: Any,
    ht_gpu: Any,
    W_lm: Any,
    softcap: float,
    chunk: int = 32,
) -> tuple[float, int]:
    """Exact fp32 softcapped full-vocab log_softmax with float64 KL(p_0 || p_t) sum."""
    import torch
    import torch.nn.functional as F
    assert h0_cpu_or_gpu.shape == ht_gpu.shape and h0_cpu_or_gpu.ndim == 2
    n = int(h0_cpu_or_gpu.shape[0])
    dev = W_lm.device
    tot = 0.0
    with torch.no_grad():
        for st in range(0, n, chunk):
            ed = min(n, st + chunk)
            h0_c = h0_cpu_or_gpu[st:ed].to(dev, dtype=W_lm.dtype)
            ht_c = ht_gpu[st:ed].to(dev, dtype=W_lm.dtype)
            lg0 = gp_mod.apply_softcap(F.linear(h0_c, W_lm).float(), softcap)
            lgt = gp_mod.apply_softcap(F.linear(ht_c, W_lm).float(), softcap)
            lp0 = F.log_softmax(lg0, dim=-1).double()
            lpt = F.log_softmax(lgt, dim=-1).double()
            p0 = lp0.exp()
            kl = (p0 * (lp0 - lpt)).sum(dim=-1)
            tot += float(kl.sum().item())
            del h0_c, ht_c, lg0, lgt, lp0, lpt, p0, kl
    return tot, n


def collect_hidden_full_seq(
    lm: Any,
    blks: list[dict[str, Any]],
    sel_list: list[tuple[list[int], list[int]]],
    start_layer: int,
    dev: Any,
) -> Any:
    import torch
    parts = []
    with torch.no_grad():
        for blk, (sb, sp) in zip(blks, sel_list):
            if not sb:
                continue
            hl = tb_mod.replay_full_seq_batch(lm, blk, start_layer, dev)
            sb_t = torch.tensor(sb, dtype=torch.long, device=dev)
            sp_t = torch.tensor(sp, dtype=torch.long, device=dev)
            parts.append(hl[sb_t, sp_t, :].detach().cpu())
            del hl, sb_t, sp_t
    return torch.cat(parts, dim=0)


def collect_hidden_single_tok(
    lm: Any,
    guard_cache: dict[str, Any],
    dev: Any,
    batch_size: int = 32,
) -> Any:
    import torch
    ng = int(guard_cache["n"])
    parts = []
    with torch.no_grad():
        for st in range(0, ng, batch_size):
            idxs = list(range(st, min(ng, st + batch_size)))
            parts.append(tb_mod.replay_single_token_batch(lm, guard_cache, idxs, dev).detach().cpu())
    return torch.cat(parts, dim=0)


def replay_full_seq_fp32_tail(
    layers_f32: Any,
    norm_f32: Any,
    lm_ref: Any,
    blk: dict[str, Any],
    start_layer: int,
    dev: Any,
) -> Any:
    """True fp32 replay of cached prefix through start_layer..34 + final norm (rounding check)."""
    import torch
    h = blk["h_in"].to(dev, dtype=torch.float32)
    ple = blk["ple"].to(dev, dtype=torch.float32)
    att = blk["att"].to(dev)
    B, L, _ = h.shape
    k_i = torch.arange(L, device=dev)[None, None, None, :]
    q_i = torch.arange(L, device=dev)[None, None, :, None]
    ok_full = (k_i <= q_i) & att[:, None, None, :].bool()
    ok_slid = ok_full & (k_i > q_i - tb_mod.SLIDING_WINDOW)
    neg = torch.finfo(torch.float32).min
    z0 = torch.zeros((), dtype=torch.float32, device=dev)
    mn = torch.full((), neg, dtype=torch.float32, device=dev)
    masks = {"full_attention": torch.where(ok_full, z0, mn), "sliding_attention": torch.where(ok_slid, z0, mn)}
    pos_ids = torch.arange(L, device=dev).unsqueeze(0)
    pe = {}
    for lt in lm_ref.unique_layer_types:
        cs, sn = lm_ref.rotary_emb(h, pos_ids, lt)
        pe[lt] = (cs.float(), sn.float())
    skv = UserDict({
        "sliding_attention": (blk["ks"].to(dev, dtype=torch.float32), blk["vs"].to(dev, dtype=torch.float32)),
        "full_attention": (blk["kf"].to(dev, dtype=torch.float32), blk["vf"].to(dev, dtype=torch.float32)),
    })
    for off, li in enumerate(range(start_layer, int(lm_ref.config.num_hidden_layers))):
        lt = lm_ref.config.layer_types[li]
        h = layers_f32[off](h, ple[:, :, off, :], shared_kv_states=skv, position_embeddings=pe[lt], attention_mask=masks[lt], position_ids=pos_ids)
    return norm_f32(h)


def replay_single_tok_fp32_tail(
    layers_f32: Any,
    norm_f32: Any,
    lm_ref: Any,
    cache: dict[str, Any],
    idxs: list[int],
    start_layer: int,
    dev: Any,
) -> Any:
    import torch
    B = len(idxs)
    t_b = cache["t_pos"][idxs].to(dev)
    Lmax = int(t_b.max().item()) + 1
    h = cache["h_in"][idxs].to(dev, dtype=torch.float32).unsqueeze(1)
    ple = cache["ple"][idxs].to(dev, dtype=torch.float32)
    ks = torch.zeros((B, 1, Lmax, 256), dtype=torch.float32, device=dev)
    vs = torch.zeros((B, 1, Lmax, 256), dtype=torch.float32, device=dev)
    kf = torch.zeros((B, 1, Lmax, 512), dtype=torch.float32, device=dev)
    vf = torch.zeros((B, 1, Lmax, 512), dtype=torch.float32, device=dev)
    for j, oi in enumerate(idxs):
        lj = int(cache["t_pos"][oi].item()) + 1
        ks[j, 0, :lj] = cache["ks"][oi].to(dev, dtype=torch.float32)
        vs[j, 0, :lj] = cache["vs"][oi].to(dev, dtype=torch.float32)
        kf[j, 0, :lj] = cache["kf"][oi].to(dev, dtype=torch.float32)
        vf[j, 0, :lj] = cache["vf"][oi].to(dev, dtype=torch.float32)
    k_i = torch.arange(Lmax, device=dev)[None, :]
    ok_full = (k_i <= t_b[:, None])[:, None, None, :]
    ok_slid = ok_full & (k_i > (t_b[:, None] - tb_mod.SLIDING_WINDOW))[:, None, None, :]
    neg = torch.finfo(torch.float32).min
    z0 = torch.zeros((), dtype=torch.float32, device=dev)
    mn = torch.full((), neg, dtype=torch.float32, device=dev)
    masks = {"full_attention": torch.where(ok_full, z0, mn), "sliding_attention": torch.where(ok_slid, z0, mn)}
    pos_ids = t_b.unsqueeze(1)
    pe = {}
    for lt in lm_ref.unique_layer_types:
        cs, sn = lm_ref.rotary_emb(h, pos_ids, lt)
        pe[lt] = (cs.float(), sn.float())
    skv = UserDict({"sliding_attention": (ks, vs), "full_attention": (kf, vf)})
    for off, li in enumerate(range(start_layer, int(lm_ref.config.num_hidden_layers))):
        lt = lm_ref.config.layer_types[li]
        h = layers_f32[off](h, ple[:, off : off + 1, :], shared_kv_states=skv, position_embeddings=pe[lt], attention_mask=masks[lt], position_ids=pos_ids)
    return norm_f32(h)[:, 0, :]


def exact_fp64_kl_sum_from_hidden_fp32_head(
    h0_f32: Any,
    ht_f32: Any,
    W_f32: Any,
    softcap: float,
    chunk: int = 32,
) -> tuple[float, int]:
    """True fp32 matmul + fp32 softcap + fp64 full-vocab KL(p_0 || p_t) sum."""
    import torch
    import torch.nn.functional as F
    n = int(h0_f32.shape[0])
    dev = W_f32.device
    tot = 0.0
    with torch.no_grad():
        for st in range(0, n, chunk):
            ed = min(n, st + chunk)
            lg0 = gp_mod.apply_softcap(F.linear(h0_f32[st:ed].to(dev), W_f32), softcap)
            lgt = gp_mod.apply_softcap(F.linear(ht_f32[st:ed].to(dev), W_f32), softcap)
            lp0 = F.log_softmax(lg0, dim=-1).double()
            lpt = F.log_softmax(lgt, dim=-1).double()
            tot += float((lp0.exp() * (lp0 - lpt)).sum().item())
            del lg0, lgt, lp0, lpt
    return tot, n


def summarize_line_curve(kl_by_t: dict[str, float], tr0: float | None) -> dict[str, Any]:
    """Summarize KL(t), KL(t)/t^2, ratio to (t^2/2)*Tr0, and t=0.5 vs t=1.0 curvature stats."""
    q_by_t: dict[str, float] = {}
    ratio_kfac: dict[str, float] | None = {} if tr0 is not None else None
    for t in T_GRID:
        tk = f"{t:.2f}"
        kl = float(kl_by_t[tk])
        q_by_t[tk] = kl / (t * t)
        if tr0 is not None and ratio_kfac is not None:
            pred = 0.5 * (t * t) * tr0
            ratio_kfac[tk] = (kl / pred) if pred > 0.0 else float("nan")
    kl1 = float(kl_by_t["1.00"])
    q05 = q_by_t["0.50"]
    q10 = q_by_t["1.00"]
    eligible = kl1 >= LINE_KL1_MIN
    if q05 > 0.0 and q10 > 0.0:
        r_10_over_05 = q10 / q05
        sym_ratio = max(r_10_over_05, q05 / q10)
        asym_rel_vs_05 = abs(q10 - q05) / q05
        abs_log_ratio = abs(math.log(r_10_over_05))
    else:
        r_10_over_05 = float("nan")
        sym_ratio = float("inf") if (q10 != q05) else 1.0
        asym_rel_vs_05 = float("inf") if (q10 != q05) else 0.0
        abs_log_ratio = float("inf") if (q10 != q05) else 0.0
    curved_sym = bool(eligible and (sym_ratio > 1.0 + LINE_REL_TOL))
    curved_asym = bool(eligible and (asym_rel_vs_05 > LINE_REL_TOL))
    direction = "UNDER_COUNTS" if (q10 > q05) else ("OVER_CHARGES" if (q10 < q05) else "EXACT_1")
    out: dict[str, Any] = {
        "kl_by_t": {k: float(f"{v:.8e}") for k, v in kl_by_t.items()},
        "kl_over_t2_by_t": {k: float(f"{v:.8e}") for k, v in q_by_t.items()},
        "kl_1p0_ge_1e4_eligible": eligible,
        "q1p0_over_q0p5": round(r_10_over_05, 6) if math.isfinite(r_10_over_05) else None,
        "sym_ratio_max_q1_q05": round(sym_ratio, 6) if math.isfinite(sym_ratio) else None,
        "asym_rel_diff_vs_q0p5": round(asym_rel_vs_05, 6) if math.isfinite(asym_rel_vs_05) else None,
        "abs_log_q1_over_q05": round(abs_log_ratio, 6) if math.isfinite(abs_log_ratio) else None,
        "curved_sym_gt_30pct": curved_sym,
        "curved_asym_gt_30pct": curved_asym,
        "sym_asym_disagree": bool(curved_sym != curved_asym),
        "direction_q1_vs_q05": direction,
    }
    if ratio_kfac is not None:
        out["ratio_actual_kl_over_kfac_pred"] = {k: round(v, 6) if math.isfinite(v) else None for k, v in ratio_kfac.items()}
    return out


def classify_d0_delta(
    r_curv_over_r_floor: float,
    line_nontest: dict[str, Any],
    line_chat_hold: dict[str, Any],
) -> dict[str, Any]:
    """Pre-registered 17:50 PT per-delta D0 label."""
    c_kfac = bool(r_curv_over_r_floor < KFAC_FLAT_LO or r_curv_over_r_floor > KFAC_FLAT_HI)
    c_nt = bool(line_nontest["curved_sym_gt_30pct"])
    c_ch = bool(line_chat_hold["curved_sym_gt_30pct"])
    is_curved = c_kfac or c_nt or c_ch
    reasons = []
    if c_kfac:
        reasons.append(f"kfac_ratio={r_curv_over_r_floor:.4f}_outside_0.67_1.50")
    if c_nt:
        reasons.append(f"line_nontest_sym={line_nontest['sym_ratio_max_q1_q05']}")
    if c_ch:
        reasons.append(f"line_chat_hold_sym={line_chat_hold['sym_ratio_max_q1_q05']}")
    kfac_dir = "UNDER_COUNTS" if r_curv_over_r_floor > 1.0 else ("OVER_CHARGES" if r_curv_over_r_floor < 1.0 else "EXACT_1")
    return {
        "label": "CURVED" if is_curved else "FLAT_ENOUGH",
        "curved_by_kfac": c_kfac,
        "curved_by_line_nontest": c_nt,
        "curved_by_line_chat_hold": c_ch,
        "reasons": reasons,
        "kfac_direction": kfac_dir,
        "abs_log_r_curv_over_r_floor": round(abs(math.log(max(r_curv_over_r_floor, 1e-30))), 6),
    }


def classify_d0_group(delta_recs: list[dict[str, Any]]) -> dict[str, Any]:
    """Group label: CURVED if >= 2/3 seeds are CURVED (or 1/1 for single-seed groups)."""
    n = len(delta_recs)
    n_c = sum(1 for r in delta_recs if r["verdict"]["label"] == "CURVED")
    req = 2 if n == 3 else (n // 2 + 1)
    lbl = "CURVED" if n_c >= req else "FLAT_ENOUGH"
    ratios = [float(r["kfac_curvature"]["r_curv_over_r_floor_mean"]) for r in delta_recs]
    r_floors = [float(r["noise_floor"]["r_floor_mean"]) for r in delta_recs]
    r_curvs = [float(r["kfac_curvature"]["r_curv"]) for r in delta_recs]
    rm = float(np.mean(ratios))
    return {
        "label": lbl,
        "n_curved": n_c,
        "n_seeds": n,
        "threshold_curved": req,
        "direction_mean_kfac": "UNDER_COUNTS" if rm > 1.0 else ("OVER_CHARGES" if rm < 1.0 else "EXACT_1"),
        "r_floor_mean_across_seeds": round(float(np.mean(r_floors)), 6),
        "r_curv_mean_across_seeds": round(float(np.mean(r_curvs)), 6),
        "r_curv_over_r_floor_mean_across_seeds": round(rm, 6),
        "r_curv_over_r_floor_seeds": [round(x, 6) for x in ratios],
        "nontest_kl_1p0_mean": float(f"{float(np.mean([r['line_test_bf16']['nontest_pool']['kl_by_t']['1.00'] for r in delta_recs])):.6e}"),
        "nontest_q1_over_q05_seeds": [r["line_test_bf16"]["nontest_pool"]["q1p0_over_q0p5"] for r in delta_recs],
        "heldback_chat_kl_1p0_mean": float(f"{float(np.mean([r['line_test_bf16']['heldback_chat']['kl_by_t']['1.00'] for r in delta_recs])):.6e}"),
        "heldback_chat_q1_over_q05_seeds": [r["line_test_bf16"]["heldback_chat"]["q1p0_over_q0p5"] for r in delta_recs],
    }


def score_referee_d0(
    required_recs: list[dict[str, Any]],
    group_summaries: dict[str, dict[str, Any]],
    by_group: dict[str, list[dict[str, Any]]],
    floor_a_parity_ok: bool,
) -> dict[str, Any]:
    """Score blind 17:50 PT referee predictions D0-1 .. D0-4."""
    d0_1 = bool(floor_a_parity_ok and all(r["kfac_curvature"]["earliest_layer_a_parity_ok"] for r in required_recs))
    tc_recs = by_group["TESTC_KFAC"]
    d0_2_mean = all(float(r["noise_floor"]["r_floor_mean"]) >= 1.0 for r in tc_recs)
    d0_2_both = all(float(r["noise_floor"]["r_floor_draw1"]) >= 1.0 and float(r["noise_floor"]["r_floor_draw2"]) >= 1.0 for r in tc_recs)
    d0_3 = (group_summaries["TESTC_KFAC"]["label"] == "FLAT_ENOUGH") and (group_summaries["CTRL_TESTC_KFAC"]["label"] == "FLAT_ENOUGH")

    unprot = by_group["NARROW"] + by_group["NOPEN_KL0_s101"]
    max_tc_kfac = max(float(r["verdict"]["abs_log_r_curv_over_r_floor"]) for r in tc_recs)
    min_un_kfac = min(float(r["verdict"]["abs_log_r_curv_over_r_floor"]) for r in unprot)
    max_tc_nt = max(float(r["line_test_bf16"]["nontest_pool"]["abs_log_q1_over_q05"]) for r in tc_recs)
    min_un_nt = min(float(r["line_test_bf16"]["nontest_pool"]["abs_log_q1_over_q05"]) for r in unprot)
    max_tc_ch = max(float(r["line_test_bf16"]["heldback_chat"]["abs_log_q1_over_q05"]) for r in tc_recs)
    min_un_ch = min(float(r["line_test_bf16"]["heldback_chat"]["abs_log_q1_over_q05"]) for r in unprot)
    d0_4_kfac = min_un_kfac > max_tc_kfac
    d0_4_nt = min_un_nt > max_tc_nt
    d0_4_ch = min_un_ch > max_tc_ch
    d0_4 = bool(d0_4_kfac and d0_4_nt)

    preds = {
        "D0_1_both_A_parity_hold_every_delta": {"match": d0_1, "floor_a_ok": floor_a_parity_ok, "n_required_end_a_ok": sum(1 for r in required_recs if r["kfac_curvature"]["earliest_layer_a_parity_ok"]), "n_required": len(required_recs)},
        "D0_2_r_floor_ge_1_every_TESTC_delta": {"match": d0_2_mean, "match_both_draws_individually": d0_2_both, "r_floor_mean_seeds": [round(float(r["noise_floor"]["r_floor_mean"]), 6) for r in tc_recs], "draw1": [round(float(r["noise_floor"]["r_floor_draw1"]), 6) for r in tc_recs], "draw2": [round(float(r["noise_floor"]["r_floor_draw2"]), 6) for r in tc_recs]},
        "D0_3_TESTC_and_CTRL_TESTC_FLAT_ENOUGH": {"match": d0_3, "TESTC_KFAC": group_summaries["TESTC_KFAC"]["label"], "CTRL_TESTC_KFAC": group_summaries["CTRL_TESTC_KFAC"]["label"]},
        "D0_4_unprotected_farther_from_flat_than_every_TESTC": {
            "match": d0_4,
            "kfac_strict_sep": d0_4_kfac,
            "line_nontest_strict_sep": d0_4_nt,
            "line_heldback_chat_strict_sep": d0_4_ch,
            "max_TESTC_abs_log_kfac": round(max_tc_kfac, 6),
            "min_UNPROT_abs_log_kfac": round(min_un_kfac, 6),
            "max_TESTC_abs_log_line_nontest": round(max_tc_nt, 6),
            "min_UNPROT_abs_log_line_nontest": round(min_un_nt, 6),
            "max_TESTC_abs_log_line_chat_hold": round(max_tc_ch, 6),
            "min_UNPROT_abs_log_line_chat_hold": round(min_un_ch, 6),
        },
    }
    return {
        "status": "BLIND_BEFORE_PREREG_AND_RUN",
        "authority": "AUTHOR'S NOTE 2026-12-07 17:50 PT",
        "n_matched": sum(1 for v in preds.values() if v["match"]),
        "n_total": 4,
        "predictions": preds,
    }


def mode_self_test() -> None:
    t0 = time.time()
    import torch
    import torch.nn.functional as F

    # 1. Exact Kronecker identity & 0.5 factor parity with tb_mod.fisher_quad_penalty
    g = torch.Generator().manual_seed(42)
    M_a = torch.randn(11, 11, generator=g, dtype=torch.float64)
    A = M_a @ M_a.T
    M_g = torch.randn(7, 7, generator=g, dtype=torch.float64)
    G = M_g @ M_g.T
    dW = torch.randn(7, 11, generator=g, dtype=torch.float64)
    kron_val = float((dW.reshape(-1) @ torch.kron(G, A) @ dW.reshape(-1)).item())
    q_val = quad_tr_f64(dW, G, A)
    assert abs(kron_val - q_val) / max(abs(kron_val), 1e-12) < 1e-12, (kron_val, q_val)
    fp_val = float(tb_mod.fisher_quad_penalty(dW.float(), G.float(), A.float()).item())
    assert abs(0.5 * q_val - fp_val) / max(abs(fp_val), 1e-12) < 1e-5, (0.5 * q_val, fp_val)

    # 2. Exact softmax KL second-order Taylor check: KL(p0 || pt) / (0.5 * t^2 * dW^T F dW) -> 1
    x = torch.randn(1, 5, generator=g, dtype=torch.float64)
    W0 = torch.randn(6, 5, generator=g, dtype=torch.float64)
    d = torch.randn(6, 5, generator=g, dtype=torch.float64)
    lg0 = x @ W0.T
    p0 = F.softmax(lg0, dim=-1)
    lp0 = F.log_softmax(lg0, dim=-1)
    G_ex = torch.diag(p0[0]) - p0.T @ p0
    A_ex = x.T @ x
    tr_ex = quad_tr_f64(d, G_ex, A_ex)
    t_small = 1e-4
    lpt = F.log_softmax(x @ (W0 + t_small * d).T, dim=-1)
    kl_ex = float((p0 * (lp0 - lpt)).sum().item())
    ratio_ex = kl_ex / (0.5 * t_small * t_small * tr_ex)
    assert abs(ratio_ex - 1.0) < 1e-3, ratio_ex

    # 3. Label boundary unit tests (incl. KL(1.0) < 1e-4 eligibility gate!)
    tiny_noisy = summarize_line_curve({"0.25": 1e-6, "0.50": 1e-5, "0.75": 4e-5, "1.00": 9e-5}, 1e-4)
    assert not tiny_noisy["kl_1p0_ge_1e4_eligible"] and not tiny_noisy["curved_sym_gt_30pct"]
    big_flat = summarize_line_curve({"0.25": 0.25 * 0.25 * 2e-4, "0.50": 0.25 * 2e-4, "0.75": 0.5625 * 2e-4, "1.00": 1.29 * 2e-4}, 4e-4)
    assert big_flat["kl_1p0_ge_1e4_eligible"] and not big_flat["curved_sym_gt_30pct"]
    big_curv = summarize_line_curve({"0.25": 0.25 * 0.25 * 2e-4, "0.50": 0.25 * 2e-4, "0.75": 0.5625 * 2e-4, "1.00": 1.31 * 2e-4}, 4e-4)
    assert big_curv["curved_sym_gt_30pct"] and big_curv["direction_q1_vs_q05"] == "UNDER_COUNTS"
    big_over = summarize_line_curve({"0.25": 0.25 * 0.25 * 2e-4, "0.50": 0.25 * 2e-4, "0.75": 0.5625 * 2e-4, "1.00": 0.75 * 2e-4}, 4e-4)
    assert big_over["curved_sym_gt_30pct"] and big_over["direction_q1_vs_q05"] == "OVER_CHARGES"
    assert classify_d0_delta(1.50, big_flat, tiny_noisy)["label"] == "FLAT_ENOUGH"
    assert classify_d0_delta(1.51, big_flat, tiny_noisy)["label"] == "CURVED"
    assert classify_d0_delta(0.66, big_flat, tiny_noisy)["label"] == "CURVED"
    assert classify_d0_delta(1.00, big_curv, tiny_noisy)["label"] == "CURVED"

    # 4. Group label & referee scorecard unit test
    def _mk_rec(lbl, rf, rc, a_ok, al_nt, al_ch):
        return {
            "noise_floor": {"r_floor_draw1": rf, "r_floor_draw2": rf, "r_floor_mean": rf},
            "kfac_curvature": {"r_curv": rc, "r_curv_over_r_floor_mean": rc / rf, "earliest_layer_a_parity_ok": a_ok},
            "line_test_bf16": {
                "nontest_pool": {"kl_by_t": {"1.00": 1e-4}, "q1p0_over_q0p5": math.exp(al_nt), "abs_log_q1_over_q05": al_nt},
                "heldback_chat": {"kl_by_t": {"1.00": 1e-4}, "q1p0_over_q0p5": math.exp(al_ch), "abs_log_q1_over_q05": al_ch},
            },
            "verdict": {"label": lbl, "abs_log_r_curv_over_r_floor": abs(math.log(rc / rf))},
        }
    bg = {
        "TESTC_KFAC": [_mk_rec("FLAT_ENOUGH", 1.1, 1.15, True, 0.05, 0.04) for _ in range(3)],
        "CTRL_TESTC_KFAC": [_mk_rec("FLAT_ENOUGH", 1.1, 1.2, True, 0.06, 0.05) for _ in range(3)],
        "NARROW": [_mk_rec("CURVED", 1.0, 2.5, True, 0.50, 0.40) for _ in range(3)],
        "NOPEN_KL0_s101": [_mk_rec("CURVED", 1.0, 2.8, True, 0.60, 0.45)],
    }
    gs = {k: classify_d0_group(v) for k, v in bg.items()}
    sc_ok = score_referee_d0([r for v in bg.values() for r in v], gs, bg, True)
    assert sc_ok["n_matched"] == 4, sc_ok

    # 5. Upstream SHA locks & all 17 checkpoint files exist
    v4 = default_v4_dir()
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_g2_step2_v0935_report.json") == EXPECTED_STEP2_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_testc_kfac_report.json") == EXPECTED_TESTC_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_nopen_kl0_s101_report.json") == EXPECTED_NOPEN_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_protected_broad_report.json") == EXPECTED_PB_SHA
    assert old_s2.sha256_file(tb_mod.default_out_dir() / "frozen_testb_bundle.pt") == EXPECTED_BUNDLE_SHA
    assert old_s2.sha256_file(pb_mod.default_ctrl_kfac_path()) == EXPECTED_CTRL_KFAC_SHA
    noov_kfac = pb_mod.default_out_dir() / "pb_kfac_companion_noov_L27_L29.pt"
    assert noov_kfac.exists()

    ck_root = Path.home() / "systemone/saved_livesync_ckpts"
    paths = (
        [ck_root / f"gemma4_e2b_it_testc_kfac/delta_TESTC_KFAC_s{s}.pt" for s in (101, 102, 103)]
        + [ck_root / f"gemma4_e2b_it_testc_kfac/delta_CTRL_TESTC_KFAC_s{s}.pt" for s in (101, 102, 103)]
        + [ck_root / f"gemma4_e2b_it_protected_broad/delta_PROTECTED_BROAD_s{s}.pt" for s in (101, 102, 103)]
        + [ck_root / f"gemma4_e2b_it_g2_step2_v0935/delta_NARROW_s{s}.pt" for s in (101, 102, 103)]
        + [ck_root / "gemma4_e2b_it_nopen_kl0/delta_NOPEN_KL0_s101.pt"]
        + [ck_root / f"gemma4_e2b_it_protected_broad/delta_CTRL_PROTECTED_BROAD_s{s}.pt" for s in (101, 102, 103)]
        + [ck_root / "gemma4_e2b_it_protected_broad/delta_PROTECTED_BROAD_NOOV_s101.pt"]
    )
    for pp in paths:
        assert pp.exists(), f"Missing delta: {pp}"

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "d0.json"
        old_s2.atomic_write_json(tp, {"status": "OK", "ratio_ex": ratio_ex})
        assert json.loads(tp.read_text())["status"] == "OK"

    print(f"  [math OK] kron_err={abs(kron_val - q_val):.2e} taylor_kl_ratio={ratio_ex:.6f}")
    print(f"  [locks OK] 6 upstream SHAs + {len(paths)} delta files verified; D0-1..4 unit test PASS.")
    print(f"[self_test] ALL CHECKS PASSED in {time.time() - t0:.2f}s")


def mode_run(args: argparse.Namespace) -> None:
    t0 = time.time()
    import torch
    from transformers import AutoTokenizer

    assert torch.cuda.is_available()
    v4 = default_v4_dir()
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_g2_step2_v0935_report.json") == EXPECTED_STEP2_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_testc_kfac_report.json") == EXPECTED_TESTC_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_nopen_kl0_s101_report.json") == EXPECTED_NOPEN_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_protected_broad_report.json") == EXPECTED_PB_SHA
    bundle_p = tb_mod.default_out_dir() / "frozen_testb_bundle.pt"
    ctrl_kp = pb_mod.default_ctrl_kfac_path()
    noov_kp = pb_mod.default_out_dir() / "pb_kfac_companion_noov_L27_L29.pt"
    assert old_s2.sha256_file(bundle_p) == EXPECTED_BUNDLE_SHA
    assert old_s2.sha256_file(ctrl_kp) == EXPECTED_CTRL_KFAC_SHA
    noov_kp_sha = old_s2.sha256_file(noov_kp)

    # Build ONLY non-test pools on CPU (ZERO held-out prompts ever touch GPU!)
    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    chat50_p = v0935.default_chat50_path()
    assert old_s2.sha256_file(chat50_p) == v0935.EXPECTED_CHAT50_SHA
    chat50_reqs = list(json.loads(chat50_p.read_text(encoding="utf-8"))["requests"])

    wt_fish, wt_hold, cf_prompts, ch_prompts, pool_hashes = tb_mod.build_disjoint_wt2_and_chat_prompts(qtok, gtok, chat50_reqs)
    assert pool_hashes["wt2_fisher_sha256"] == EXPECTED_WT2_FISH_SHA
    assert pool_hashes["chat_fisher_prompts_sha256"] == EXPECTED_CHAT_FISH_SHA

    # Build exclusion set strictly on CPU to verify exact X_struct SHA 4244700d..., then delete immediately
    recs_cpu, _, _, _ = g2s1_mod.build_g1_eval_records(gtok)
    excl_eval = {gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in recs_cpu}
    sample_leak_probe = sorted(excl_eval)[:5]
    del recs_cpu
    xs_ids, xs_tags, _ = tb_mod.build_fresh_xstruct_nontest(gtok, excl_eval)
    del excl_eval, qtok
    assert v0935.sha256_id_lists(xs_ids) == EXPECTED_XSTRUCT_FULL_SHA
    kept4 = set(pb_mod.TESTC_XSTRUCT_UNTRAINED_4)
    xs_noov_ids = [ids for ids, tg in zip(xs_ids, xs_tags) if tg in kept4]
    assert len(xs_noov_ids) == 320
    del xs_tags

    # Load stored (A_0, G_0)
    bun = torch.load(bundle_p, map_location="cpu", weights_only=True)
    stored_arm_A = {int(k): v.detach().to(torch.float64).clone() for k, v in bun["A_all"].items()}
    stored_arm_G = {tuple(map(int, k.split(":"))): v.detach().to(torch.float64).clone() for k, v in bun["G_all"].items()}
    del bun
    ckc = torch.load(ctrl_kp, map_location="cpu", weights_only=True)
    stored_ctrl_A = {int(k): v.detach().to(torch.float64).clone() for k, v in ckc["A_all"].items()}
    stored_ctrl_G = {tuple(map(int, k.split(":"))): v.detach().to(torch.float64).clone() for k, v in ckc["G_all"].items()}
    del ckc
    ckn = torch.load(noov_kp, map_location="cpu", weights_only=True)
    stored_noov_A = {int(k): v.detach().to(torch.float64).clone() for k, v in ckn["A_all"].items()}
    stored_noov_G = {tuple(map(int, k.split(":"))): v.detach().to(torch.float64).clone() for k, v in ckn["G_all"].items()}
    del ckn

    # Load SINGLE GPU model
    print(f"[MODEL] Loading google/gemma-4-E2B-it@{REV_E2B_IT[:12]} (ZERO held-out items)...", flush=True)
    model, lm, _layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    sc_val = float(softcap)
    assert abs(sc_val - 30.0) < 1e-6
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, (24, 27, 29))

    # Generate untouched greedy replies on chat_fisher (matches Test B/C sdpa generation!) & chat_hold
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    cf_tks, _, cf_cuts = s0_mod.batch_greedy_with_cutoff(model, gtok, cf_prompts, tb_mod.CHAT_FISHER_MAX_NEW, 32, dev)
    ch_tks, _, ch_cuts = s0_mod.batch_greedy_with_cutoff(model, gtok, ch_prompts, tb_mod.CHAT_FISHER_MAX_NEW, 32, dev)
    cf_full = [p + r for p, r in zip(cf_prompts, cf_tks)]
    ch_full = [p + r for p, r in zip(ch_prompts, ch_tks)]
    cf_plens = [len(p) for p in cf_prompts]
    ch_plens = [len(p) for p in ch_prompts]
    cf_full_sha = v0935.sha256_id_lists(cf_full)
    ch_full_sha = v0935.sha256_id_lists(ch_full)
    del cf_tks, ch_tks

    # Switch to eager to match exact Test B/C K-FAC accumulation!
    gp_mod.set_gemma_attn_impl(model, "eager")

    print("[CACHE] Caching W_0 prefixes at start_layer=27 and start_layer=24...", flush=True)
    cache_27 = {
        "wt_f": tb_mod.cache_full_seq_prefix(lm, wt_fish, 27, dev, batch_size=8),
        "ch_f": tb_mod.cache_full_seq_prefix(lm, cf_full, 27, dev, batch_size=8),
        "xs_full": tb_mod.cache_single_token_prefix(lm, xs_ids, 27, dev, batch_size=64),
        "xs_noov": tb_mod.cache_single_token_prefix(lm, xs_noov_ids, 27, dev, batch_size=64),
        "ch_h": tb_mod.cache_full_seq_prefix(lm, ch_full, 27, dev, batch_size=8),
        "wt_h": tb_mod.cache_full_seq_prefix(lm, wt_hold, 27, dev, batch_size=8),
    }
    cache_24 = {
        "wt_f": tb_mod.cache_full_seq_prefix(lm, wt_fish, 24, dev, batch_size=8),
        "ch_f": tb_mod.cache_full_seq_prefix(lm, cf_full, 24, dev, batch_size=8),
        "xs_full": tb_mod.cache_single_token_prefix(lm, xs_ids, 24, dev, batch_size=64),
        "ch_h": tb_mod.cache_full_seq_prefix(lm, ch_full, 24, dev, batch_size=8),
        "wt_h": tb_mod.cache_full_seq_prefix(lm, wt_hold, 24, dev, batch_size=8),
    }
    sel_wf_27 = select_wt2_positions(cache_27["wt_f"])
    sel_cf_27 = select_chat_positions(cache_27["ch_f"], cf_plens)
    sel_ch_27 = select_chat_positions(cache_27["ch_h"], ch_plens)
    sel_wh_27 = select_wt2_positions(cache_27["wt_h"])
    sel_wf_24 = select_wt2_positions(cache_24["wt_f"])
    sel_cf_24 = select_chat_positions(cache_24["ch_f"], cf_plens)
    sel_ch_24 = select_chat_positions(cache_24["ch_h"], ch_plens)
    sel_wh_24 = select_wt2_positions(cache_24["wt_h"])

    n_wf = sum(len(s[0]) for s in sel_wf_27)
    n_cf = sum(len(s[0]) for s in sel_cf_27)
    n_ch = sum(len(s[0]) for s in sel_ch_27)
    n_wh = sum(len(s[0]) for s in sel_wh_27)
    assert n_wf == 1024 and n_cf == 1024 and n_wf + n_cf + 1120 == 3168, (n_wf, n_cf)
    print(f"  [CACHE OK] n_wf={n_wf} n_cf={n_cf} n_xs=1120 (total=3168) | n_chat_hold={n_ch} n_wt_hold={n_wh}", flush=True)

    h0_27 = {
        "wt_f": collect_hidden_full_seq(lm, cache_27["wt_f"], sel_wf_27, 27, dev),
        "ch_f": collect_hidden_full_seq(lm, cache_27["ch_f"], sel_cf_27, 27, dev),
        "xs_full": collect_hidden_single_tok(lm, cache_27["xs_full"], dev),
        "xs_noov": collect_hidden_single_tok(lm, cache_27["xs_noov"], dev),
        "ch_h": collect_hidden_full_seq(lm, cache_27["ch_h"], sel_ch_27, 27, dev),
        "wt_h": collect_hidden_full_seq(lm, cache_27["wt_h"], sel_wh_27, 27, dev),
    }
    h0_24 = {
        "wt_f": collect_hidden_full_seq(lm, cache_24["wt_f"], sel_wf_24, 24, dev),
        "ch_f": collect_hidden_full_seq(lm, cache_24["ch_f"], sel_cf_24, 24, dev),
        "xs_full": collect_hidden_single_tok(lm, cache_24["xs_full"], dev),
        "ch_h": collect_hidden_full_seq(lm, cache_24["ch_h"], sel_ch_24, 24, dev),
        "wt_h": collect_hidden_full_seq(lm, cache_24["wt_h"], sel_wh_24, 24, dev),
    }
    kl0_chk, _ = exact_fp64_kl_sum_from_hidden(h0_27["xs_full"][:32], h0_27["xs_full"][:32], W_lm, sc_val)
    assert abs(kl0_chk) < 1e-12, kl0_chk

    # (a) NOISE FLOOR AT W_0: 2 fresh MC draws per pool
    print("[PART A] Rebuilding (A_0', G_0') twice at W_0 with fresh draw seeds...", flush=True)
    floor_27: list[tuple[dict[int, Any], dict[tuple[int, int], Any]]] = []
    floor_24: list[tuple[dict[int, Any], dict[tuple[int, int], Any]]] = []
    floor_noov: list[tuple[dict[int, Any], dict[tuple[int, int], Any]]] = []
    for fseed in (SEED_D0_FLOOR_1, SEED_D0_FLOOR_2):
        A27, G27, m27 = tb_mod.accumulate_true_fisher_kfac(
            lm, W_lm, sc_val, 27, [27, 29], cache_27["wt_f"], cache_27["ch_f"], cf_plens, cache_27["xs_full"],
            mc_samples=MC_SAMPLES, seed=fseed, dev=dev,
        )
        assert m27["n_pos_A"] == 3168
        floor_27.append((A27, {lh: G27[lh] for lh in v0935.CHAT_OWN}))
        A24, G24, m24 = tb_mod.accumulate_true_fisher_kfac(
            lm, W_lm, sc_val, 24, [24, 27, 29], cache_24["wt_f"], cache_24["ch_f"], cf_plens, cache_24["xs_full"],
            mc_samples=MC_SAMPLES, seed=fseed, dev=dev,
        )
        assert m24["n_pos_A"] == 3168
        floor_24.append((A24, {lh: G24[lh] for lh in v0935.CTRL_CHAT_OWN}))
        Anv, Gnv, mnv = tb_mod.accumulate_true_fisher_kfac(
            lm, W_lm, sc_val, 27, [27, 29], cache_27["wt_f"], cache_27["ch_f"], cf_plens, cache_27["xs_noov"],
            mc_samples=MC_SAMPLES, seed=fseed, dev=dev,
        )
        assert mnv["n_pos_A"] == 2368
        floor_noov.append((Anv, {lh: Gnv[lh] for lh in v0935.CHAT_OWN}))

    floor_audit: dict[str, Any] = {}
    all_req_floor_a_ok = True
    for tag, f_list, sA, sG, lays, hds, is_req in (
        ("arm_14cell_L27_29", floor_27, stored_arm_A, stored_arm_G, (27, 29), v0935.CHAT_OWN, True),
        ("ctrl_14cell_L24_27_29", floor_24, stored_ctrl_A, stored_ctrl_G, (24, 27, 29), v0935.CTRL_CHAT_OWN, True),
        ("companion_noov_4cell_L27_29", floor_noov, stored_noov_A, stored_noov_G, (27, 29), v0935.CHAT_OWN, False),
    ):
        a_d, g_d = {}, {}
        ok = True
        for di, (Af, Gf) in enumerate(f_list, 1):
            a_d[f"draw{di}"] = {f"L{l}": float(f"{rel_frob_diff(Af[l], sA[l]):.4e}") for l in lays}
            g_d[f"draw{di}"] = {f"L{l}H{h}": round(rel_frob_diff(Gf[(l, h)], sG[(l, h)]), 6) for l, h in hds}
            for l in lays:
                if rel_frob_diff(Af[l], sA[l]) > A_PARITY_TOL:
                    ok = False
        if is_req and not ok:
            all_req_floor_a_ok = False
        floor_audit[tag] = {
            "a_rel_frob_vs_stored": a_d,
            "a_parity_all_le_1e4": ok,
            "g_rel_frob_vs_stored": g_d,
            "g_rel_frob_draw1_vs_draw2": {f"L{l}H{h}": round(rel_frob_diff(f_list[0][1][(l, h)], f_list[1][1][(l, h)]), 6) for l, h in hds},
        }
        print(f"  [FLOOR {tag}] a_ok={ok} a_diff_d1={a_d['draw1']} g_diff_d1={g_d['draw1']}", flush=True)

    # Evaluate all 13 required + 4 companion deltas
    ck_root = Path.home() / "systemone/saved_livesync_ckpts"
    specs = (
        [("TESTC_KFAC", s, True, ck_root / f"gemma4_e2b_it_testc_kfac/delta_TESTC_KFAC_s{s}.pt", "arm_3168") for s in (101, 102, 103)]
        + [("CTRL_TESTC_KFAC", s, True, ck_root / f"gemma4_e2b_it_testc_kfac/delta_CTRL_TESTC_KFAC_s{s}.pt", "ctrl_3168") for s in (101, 102, 103)]
        + [("PROTECTED_BROAD", s, True, ck_root / f"gemma4_e2b_it_protected_broad/delta_PROTECTED_BROAD_s{s}.pt", "arm_3168") for s in (101, 102, 103)]
        + [("NARROW", s, True, ck_root / f"gemma4_e2b_it_g2_step2_v0935/delta_NARROW_s{s}.pt", "arm_3168") for s in (101, 102, 103)]
        + [("NOPEN_KL0_s101", 101, True, ck_root / "gemma4_e2b_it_nopen_kl0/delta_NOPEN_KL0_s101.pt", "arm_3168")]
        + [("CTRL_PROTECTED_BROAD", s, False, ck_root / f"gemma4_e2b_it_protected_broad/delta_CTRL_PROTECTED_BROAD_s{s}.pt", "ctrl_3168") for s in (101, 102, 103)]
        + [("PROTECTED_BROAD_NOOV_s101", 101, False, ck_root / "gemma4_e2b_it_protected_broad/delta_PROTECTED_BROAD_NOOV_s101.pt", "noov_2368")]
    )

    by_group: dict[str, list[dict[str, Any]]] = {}
    required_recs: list[dict[str, Any]] = []
    direct_hin_checks: dict[str, float] = {}

    for ji, (gn, s, is_req, dp, pkind) in enumerate(specs, 1):
        an = f"{gn}_s{s}" if not gn.endswith(f"_s{s}") else gn
        td0 = time.time()
        dq, _dmeta, dsha = load_delta_dq(dp)
        if pkind == "arm_3168":
            sl, t_lays, hds = 27, [27, 29], v0935.CHAT_OWN
            sA, sG, fl = stored_arm_A, stored_arm_G, floor_27
            cc, h0m, xs_key = cache_27, h0_27, "xs_full"
            sw, sc_, sch, swh = sel_wf_27, sel_cf_27, sel_ch_27, sel_wh_27
        elif pkind == "ctrl_3168":
            sl, t_lays, hds = 24, [24, 27, 29], v0935.CTRL_CHAT_OWN
            sA, sG, fl = stored_ctrl_A, stored_ctrl_G, floor_24
            cc, h0m, xs_key = cache_24, h0_24, "xs_full"
            sw, sc_, sch, swh = sel_wf_24, sel_cf_24, sel_ch_24, sel_wh_24
        else:
            sl, t_lays, hds = 27, [27, 29], v0935.CHAT_OWN
            sA, sG, fl = stored_noov_A, stored_noov_G, floor_noov
            cc, h0m, xs_key = cache_27, h0_27, "xs_noov"
            sw, sc_, sch, swh = sel_wf_27, sel_cf_27, sel_ch_27, sel_wh_27

        assert set(dq.keys()) == set(hds), (an, dq.keys(), hds)
        tr0, tr0_h = sum_quad_tr(dq, sG, sA)
        trf1, trf1_h = sum_quad_tr(dq, fl[0][1], fl[0][0])
        trf2, trf2_h = sum_quad_tr(dq, fl[1][1], fl[1][0])
        rf1, rf2 = trf1 / tr0, trf2 / tr0
        rf_mean = 0.5 * (rf1 + rf2)

        # (b) W_end K-FAC (Categorical(p_end) draws, same fixed pool)
        apply_scaled_delta_bf16(lm, orig_snap, dq, 1.0)
        iv = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(hds))
        assert iv["untargeted_q_o_and_donor_k_exact_match"] is True

        if an in ("TESTC_KFAC_s101", "CTRL_TESTC_KFAC_s101", "NARROW_s101"):
            # Match exact first length-sorted bucket of cache_single_token_prefix (global sort + B=64)
            b_idx = sorted(range(len(xs_ids)), key=lambda i: len(xs_ids[i]))[:64]
            chk_p = tb_mod.cache_single_token_prefix(lm, [xs_ids[k] for k in b_idx], sl, dev, batch_size=64)
            ref_h = cc["xs_full"]["h_in"][b_idx]
            md = float((chk_p["h_in"].float() - ref_h.float()).abs().max().item())
            rd = rel_frob_diff(chk_p["h_in"], ref_h)
            direct_hin_checks[an] = {"max_abs_diff": md, "rel_frob_diff": float(f"{rd:.4e}")}
            assert md == 0.0 and rd == 0.0, f"Upstream h_in changed for {an}: max={md} rel={rd}"
            del chk_p, ref_h

        Ae, Ge_all, me = tb_mod.accumulate_true_fisher_kfac(
            lm, W_lm, sc_val, sl, t_lays, cc["wt_f"], cc["ch_f"], cf_plens, cc[xs_key],
            mc_samples=MC_SAMPLES, seed=SEED_D0_END, dev=dev,
        )
        Ge = {lh: Ge_all[lh] for lh in hds}
        del Ge_all
        tre, tre_h = sum_quad_tr(dq, Ge, Ae)
        rc = tre / tr0
        rc_over_rf = rc / rf_mean

        a_drift_e = {f"L{l}": float(f"{rel_frob_diff(Ae[l], sA[l]):.4e}") for l in t_lays}
        g_drift_e_vs0 = {f"L{l}H{h}": round(rel_frob_diff(Ge[(l, h)], sG[(l, h)]), 6) for l, h in hds}
        g_drift_e_vsf1 = {f"L{l}H{h}": round(rel_frob_diff(Ge[(l, h)], fl[0][1][(l, h)]), 6) for l, h in hds}
        earliest_l = min(t_lays)
        earliest_a_diff = rel_frob_diff(Ae[earliest_l], sA[earliest_l])
        earliest_a_ok = earliest_a_diff <= A_PARITY_TOL
        del Ae, Ge

        # (c) Line test: t in {0.25, 0.5, 0.75, 1.0}
        kl_nt, kl_wf, kl_cf, kl_xs, kl_ch, kl_wh = {}, {}, {}, {}, {}, {}
        for t in T_GRID:
            tk = f"{t:.2f}"
            apply_scaled_delta_bf16(lm, orig_snap, dq, t)
            ht_wf = collect_hidden_full_seq(lm, cc["wt_f"], sw, sl, dev)
            ht_cf = collect_hidden_full_seq(lm, cc["ch_f"], sc_, sl, dev)
            ht_xs = collect_hidden_single_tok(lm, cc[xs_key], dev)
            ht_ch = collect_hidden_full_seq(lm, cc["ch_h"], sch, sl, dev)
            ht_wh = collect_hidden_full_seq(lm, cc["wt_h"], swh, sl, dev)
            swf_v, c_wf = exact_fp64_kl_sum_from_hidden(h0m["wt_f"], ht_wf, W_lm, sc_val)
            scf_v, c_cf = exact_fp64_kl_sum_from_hidden(h0m["ch_f"], ht_cf, W_lm, sc_val)
            sxs_v, c_xs = exact_fp64_kl_sum_from_hidden(h0m[xs_key], ht_xs, W_lm, sc_val)
            sch_v, c_ch = exact_fp64_kl_sum_from_hidden(h0m["ch_h"], ht_ch, W_lm, sc_val)
            swh_v, c_wh = exact_fp64_kl_sum_from_hidden(h0m["wt_h"], ht_wh, W_lm, sc_val)
            del ht_wf, ht_cf, ht_xs, ht_ch, ht_wh
            kl_wf[tk] = swf_v / c_wf
            kl_cf[tk] = scf_v / c_cf
            kl_xs[tk] = sxs_v / c_xs
            kl_nt[tk] = (swf_v + scf_v + sxs_v) / (c_wf + c_cf + c_xs)
            kl_ch[tk] = sch_v / c_ch
            kl_wh[tk] = swh_v / c_wh

        old_s2.restore_q_weights_any_hd(lm, orig_snap)
        ln_nt = summarize_line_curve(kl_nt, tr0)
        ln_ch = summarize_line_curve(kl_ch, None)
        ln_wh = summarize_line_curve(kl_wh, None)
        ln_sub = {
            "wt2_fisher": summarize_line_curve(kl_wf, None),
            "chat_fisher": summarize_line_curve(kl_cf, None),
            "x_struct": summarize_line_curve(kl_xs, None),
        }
        vd = classify_d0_delta(rc_over_rf, ln_nt, ln_ch)
        l2_val = math.sqrt(sum(float(v.double().pow(2).sum().item()) for v in dq.values()))
        rec = {
            "arm": an,
            "group": gn,
            "seed": s,
            "required": is_req,
            "pool_kind": pkind,
            "n_pos_pool": int(me["n_pos_A"]),
            "start_layer": sl,
            "heads": [f"L{l}H{h}" for l, h in hds],
            "delta_sha256": dsha,
            "delta_l2": round(l2_val, 6),
            "stored_tr0": float(f"{tr0:.8e}"),
            "stored_fpen_half_tr0": float(f"{0.5 * tr0:.8e}"),
            "noise_floor": {
                "r_floor_draw1": round(rf1, 6),
                "r_floor_draw2": round(rf2, 6),
                "r_floor_mean": round(rf_mean, 6),
                "per_head_r_floor_mean": {k: round(0.5 * (trf1_h[k] + trf2_h[k]) / tr0_h[k], 6) for k in sorted(tr0_h)},
            },
            "kfac_curvature": {
                "tr_end": float(f"{tre:.8e}"),
                "r_curv": round(rc, 6),
                "r_curv_over_r_floor_mean": round(rc_over_rf, 6),
                "r_curv_over_r_floor_draw1": round(rc / rf1, 6),
                "r_curv_over_r_floor_draw2": round(rc / rf2, 6),
                "per_head_r_curv_over_r_floor": {k: round(tre_h[k] / (0.5 * (trf1_h[k] + trf2_h[k])), 6) for k in sorted(tr0_h)},
                "a_rel_frob_end_vs_0": a_drift_e,
                "earliest_layer": f"L{earliest_l}",
                "earliest_layer_a_rel_frob": float(f"{earliest_a_diff:.4e}"),
                "earliest_layer_a_parity_ok": earliest_a_ok,
                "g_rel_frob_end_vs_stored0": g_drift_e_vs0,
                "g_rel_frob_end_vs_floor_draw1": g_drift_e_vsf1,
            },
            "line_test_bf16": {
                "forward_dtype": "bf16_layers_bf16_weights_fp32_logits_fp64_kl_accum",
                "nontest_pool": ln_nt,
                "heldback_chat": ln_ch,
                "heldback_wt2_companion": ln_wh,
                "nontest_subpools": ln_sub,
            },
            "verdict": vd,
            "elapsed_sec": round(time.time() - td0, 2),
        }
        by_group.setdefault(gn, []).append(rec)
        if is_req:
            required_recs.append(rec)
        print(
            f"  [{ji:2d}/{len(specs)}] {an:26s} | Rf={rf_mean:.3f} Rc={rc:.3f} Rc/Rf={rc_over_rf:.3f} | "
            f"NT_KL1={kl_nt['1.00']:.2e} (q1/q.5={ln_nt['q1p0_over_q0p5']}, kl/kfac={ln_nt['ratio_actual_kl_over_kfac_pred']['1.00']}) | "
            f"CH_KL1={kl_ch['1.00']:.2e} (q1/q.5={ln_ch['q1p0_over_q0p5']}) | {vd['label']} ({vd['kfac_direction']}) [{rec['elapsed_sec']:.1f}s]",
            flush=True,
        )

    # Bonus diagnostic: true fp32 L27..L34 tail rounding check on 3 representative s101 deltas
    print("[FP32 CHECK] Running fp32 L27..L34 line-test rounding check on 3 representative s101 deltas...", flush=True)
    gc.collect(); torch.cuda.empty_cache()
    tf32 = time.time()
    layers_f32 = torch.nn.ModuleList([copy.deepcopy(lm.layers[li]).to(device=dev, dtype=torch.float32) for li in range(27, 35)])
    norm_f32 = copy.deepcopy(lm.norm).to(device=dev, dtype=torch.float32)
    W_f32 = W_lm.float()
    orig_q_f32 = {li: layers_f32[li - 27].self_attn.q_proj.weight.detach().cpu().clone() for li in (27, 29)}
    with torch.no_grad():
        h0_wf_f32 = torch.cat([replay_full_seq_fp32_tail(layers_f32, norm_f32, lm, b, 27, dev)[torch.tensor(sb, device=dev), torch.tensor(sp, device=dev)].cpu() for b, (sb, sp) in zip(cache_27["wt_f"], sel_wf_27) if sb], dim=0)
        h0_cf_f32 = torch.cat([replay_full_seq_fp32_tail(layers_f32, norm_f32, lm, b, 27, dev)[torch.tensor(sb, device=dev), torch.tensor(sp, device=dev)].cpu() for b, (sb, sp) in zip(cache_27["ch_f"], sel_cf_27) if sb], dim=0)
        h0_xs_f32 = torch.cat([replay_single_tok_fp32_tail(layers_f32, norm_f32, lm, cache_27["xs_full"], list(range(st, min(1120, st + 32))), 27, dev).cpu() for st in range(0, 1120, 32)], dim=0)
        h0_ch_f32 = torch.cat([replay_full_seq_fp32_tail(layers_f32, norm_f32, lm, b, 27, dev)[torch.tensor(sb, device=dev), torch.tensor(sp, device=dev)].cpu() for b, (sb, sp) in zip(cache_27["ch_h"], sel_ch_27) if sb], dim=0)

    fp32_diag: dict[str, Any] = {}
    for lbl, dp in (
        ("TESTC_KFAC_s101", ck_root / "gemma4_e2b_it_testc_kfac/delta_TESTC_KFAC_s101.pt"),
        ("PROTECTED_BROAD_s101", ck_root / "gemma4_e2b_it_protected_broad/delta_PROTECTED_BROAD_s101.pt"),
        ("NARROW_s101", ck_root / "gemma4_e2b_it_g2_step2_v0935/delta_NARROW_s101.pt"),
    ):
        dq, _, _ = load_delta_dq(dp)
        tr0, _ = sum_quad_tr(dq, stored_arm_G, stored_arm_A)
        k_nt32, k_ch32 = {}, {}
        for t in T_GRID:
            tk = f"{t:.2f}"
            with torch.no_grad():
                for li in (27, 29):
                    layers_f32[li - 27].self_attn.q_proj.weight.copy_(orig_q_f32[li].to(dev))
                for (li, hi), d_cpu in dq.items():
                    sa = layers_f32[li - 27].self_attn
                    hd = int(sa.head_dim)
                    r0, r1 = hi * hd, (hi + 1) * hd
                    sa.q_proj.weight[r0:r1].copy_(orig_q_f32[li][r0:r1].to(dev) + float(t) * d_cpu.to(dev))
                ht_wf = torch.cat([replay_full_seq_fp32_tail(layers_f32, norm_f32, lm, b, 27, dev)[torch.tensor(sb, device=dev), torch.tensor(sp, device=dev)].cpu() for b, (sb, sp) in zip(cache_27["wt_f"], sel_wf_27) if sb], dim=0)
                ht_cf = torch.cat([replay_full_seq_fp32_tail(layers_f32, norm_f32, lm, b, 27, dev)[torch.tensor(sb, device=dev), torch.tensor(sp, device=dev)].cpu() for b, (sb, sp) in zip(cache_27["ch_f"], sel_cf_27) if sb], dim=0)
                ht_xs = torch.cat([replay_single_tok_fp32_tail(layers_f32, norm_f32, lm, cache_27["xs_full"], list(range(st, min(1120, st + 32))), 27, dev).cpu() for st in range(0, 1120, 32)], dim=0)
                ht_ch = torch.cat([replay_full_seq_fp32_tail(layers_f32, norm_f32, lm, b, 27, dev)[torch.tensor(sb, device=dev), torch.tensor(sp, device=dev)].cpu() for b, (sb, sp) in zip(cache_27["ch_h"], sel_ch_27) if sb], dim=0)
            s1, c1 = exact_fp64_kl_sum_from_hidden_fp32_head(h0_wf_f32, ht_wf, W_f32, sc_val)
            s2, c2 = exact_fp64_kl_sum_from_hidden_fp32_head(h0_cf_f32, ht_cf, W_f32, sc_val)
            s3, c3 = exact_fp64_kl_sum_from_hidden_fp32_head(h0_xs_f32, ht_xs, W_f32, sc_val)
            s4, c4 = exact_fp64_kl_sum_from_hidden_fp32_head(h0_ch_f32, ht_ch, W_f32, sc_val)
            del ht_wf, ht_cf, ht_xs, ht_ch
            k_nt32[tk] = (s1 + s2 + s3) / (c1 + c2 + c3)
            k_ch32[tk] = s4 / c4
        fp32_diag[lbl] = {
            "forward_dtype": "fp32_tail_L27_34_fp32_weights_fp32_logits_fp64_kl_accum (cached bf16 h_in cast to fp32)",
            "nontest_pool": summarize_line_curve(k_nt32, tr0),
            "heldback_chat": summarize_line_curve(k_ch32, None),
        }
        print(f"  [FP32] {lbl:22s} NT_KL1={k_nt32['1.00']:.2e} q1/q.5={fp32_diag[lbl]['nontest_pool']['q1p0_over_q0p5']} kl/kfac={fp32_diag[lbl]['nontest_pool']['ratio_actual_kl_over_kfac_pred']['1.00']} | CH_KL1={k_ch32['1.00']:.2e} q1/q.5={fp32_diag[lbl]['heldback_chat']['q1p0_over_q0p5']}", flush=True)
    del layers_f32, norm_f32, W_f32, orig_q_f32, h0_wf_f32, h0_cf_f32, h0_xs_f32, h0_ch_f32
    fp32_diag["elapsed_sec"] = round(time.time() - tf32, 2)

    # Full GPU cleanup & assert < 128 MB residual VRAM
    del cache_27, cache_24, h0_27, h0_24, floor_27, floor_24, floor_noov
    del orig_snap, W_lm, lm_head, _norm, _layers, lm, model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    resid_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB"

    group_summaries = {gn: classify_d0_group(recs) for gn, recs in by_group.items()}
    d1_gate_mixes = {g: (group_summaries[g]["label"] == "CURVED") for g in ("TESTC_KFAC", "PROTECTED_BROAD")}
    d1_gated_in = any(d1_gate_mixes.values())
    ref_sc = score_referee_d0(required_recs, group_summaries, by_group, all_req_floor_a_ok)

    report: dict[str, Any] = {
        "status": "OK",
        "experiment": "GEMMA4_E2B_IT_TESTD_D0_CURVATURE_AUDIT",
        "authority_ref": "AUTHOR'S NOTE 2026-12-07 17:50 PT + 18:00 PT Queue B",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "heldout_items_read": 0,
        "training_steps_run": 0,
        "upstream_hashes": {
            "step2": EXPECTED_STEP2_SHA,
            "testc": EXPECTED_TESTC_SHA,
            "nopen_kl0": EXPECTED_NOPEN_SHA,
            "protected_broad": EXPECTED_PB_SHA,
            "bundle_arm_kfac": EXPECTED_BUNDLE_SHA,
            "ctrl_kfac": EXPECTED_CTRL_KFAC_SHA,
            "companion_noov_kfac": noov_kp_sha,
            "pool_hashes": pool_hashes,
            "chat_fisher_full_seqs_sha256": cf_full_sha,
            "chat_hold_full_seqs_sha256": ch_full_sha,
        },
        "pool_sizes": {"wt2_fisher_pos": n_wf, "chat_fisher_pos": n_cf, "x_struct_full_pos": 1120, "x_struct_noov_pos": 320, "heldback_chat_pos": n_ch, "heldback_wt2_pos": n_wh, "chat_fisher_cuts": cf_cuts, "chat_hold_cuts": ch_cuts},
        "seeds": {"floor_draw_1": SEED_D0_FLOOR_1, "floor_draw_2": SEED_D0_FLOOR_2, "w_end_draw": SEED_D0_END, "mc_samples": MC_SAMPLES},
        "thresholds": {"a_parity_tol": A_PARITY_TOL, "kfac_flat_interval": [KFAC_FLAT_LO, KFAC_FLAT_HI], "line_kl1_min": LINE_KL1_MIN, "line_rel_tol": LINE_REL_TOL, "t_grid": list(T_GRID), "line_criterion": "symmetric max(q1/q05, q05/q1) > 1.30 (asym |q1-q05|/q05 also logged)"},
        "part_a_noise_floor_audit": floor_audit,
        "direct_upstream_hin_max_abs_diff": direct_hin_checks,
        "group_summaries": group_summaries,
        "d1_gate": {
            "gated_in_for_any_protected_chat_own_mix": d1_gated_in,
            "by_mix": d1_gate_mixes,
            "note": "Author can override. Repeat D0 on S_HEAD_ARM deltas when they exist before finalizing D1.",
        },
        "referee_predictions_scorecard_1750pt_d0": ref_sc,
        "per_delta_results": by_group,
        "fp32_tail_rounding_diagnostic_s101": fp32_diag,
        "open_book_disclaimer": "OPEN-BOOK AUDIT ONLY: zero held-out items read; exploratory Gemma-4-E2B-it run, stays out of paper/.",
        "zero_text_stored": True,
        "script_sha256": old_s2.sha256_file(Path(__file__).resolve()),
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    sw_mod.assert_zero_raw_text_in_json(report, sample_leak_probe)
    out_p = Path(args.report)
    old_s2.atomic_write_json(out_p, report)
    print(f"[DONE] Wrote {out_p} ({out_p.stat().st_size} B, sha256={old_s2.sha256_file(out_p)})")
    print(f"  D1_GATE={d1_gate_mixes} (any={d1_gated_in}) | REFEREE D0={ref_sc['n_matched']}/4 | VRAM={resid_mb:.2f} MB | {report['elapsed_sec']:.1f}s")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Test D — D0 K-FAC curvature audit (forward/backward only).")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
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
