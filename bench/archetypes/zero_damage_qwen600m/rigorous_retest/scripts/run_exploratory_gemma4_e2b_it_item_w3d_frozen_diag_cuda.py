#!/usr/bin/env python3
"""Item W3D: Frozen W3@500 vs W3@1000 Head / Pairwise / Increment / SVD Diagnostic
+ True IEEE fp32 X_struct KL (forward-only, 0 training, ~2-3 min GPU).

Exploratory open-book diagnostic on google/gemma-4-E2B-it@4adf15748de9e1a0097b6274cee9c15836c41c37
(TF32 disabled, fp32 softcap=30.0 readout, zero paper/ diffs, zero raw prompt/reply/token text stored).

MANDATORY FRAMING DISCLAIMER:
  Zeroing heads or singular components inside a jointly trained 6-head delta is a screening pointer,
  not a substitute for retraining without those heads.

Purpose (arbitrating Option A [SPEC4 + chat_1024 + 50/50 scope @ 1,000] vs
Option B [surgical UNION6 swap + chat_1024 + 50/50 scope @ 1,000], plus closing the
X_struct true-KL check and answering the small-model track's L27H7 rank-1/2/4 open question):

Part 1 (L0..14 single-token prefix cache + bf16 L15..34 eager tail + fp32 lm_head, softcap=30.0):
  Eval slices (4,000 single-token items total):
    - Synth primary (1,760 items): all 8 WEAK-8 cells (1,280; includes table_rows_2 320 & scope_V1 160),
      c2:alias_chain:B (160, with 7-class c0..c6 breakdown), c2:alias_chain:A (160, 7-class),
      c2:func_arg_binding:B (160).
    - Item V (1,120 items x 2 forms = 2,240): all 7 cells (T1, T2, T3, K1, S1, S2, S3) in BOTH
      primary and raw (full-vocab top-1 primary + d10-restricted companion).
  Parity gates BEFORE screening:
    - Gate 1: eager single-token L15-tail replay vs eager full-model forward on 32 mixed items
      (UNTOUCHED and W3@1000 s101): max_abs_logit_diff <= 1e-3, 100% top-1 match.
    - Gate 2: ZERO_CONTROL (empty delta {}) matches UNTOUCHED to exact 0.0 logit diff & 100% top-1.
    - Gate 3: Full baselines (W3@500, W3@1000, W3S@1000, W2@1000) cross-checked against committed
      sdpa full-model reports (25d71405, 4eaebf19, dadfd689) and preds_*_pri.npy.
  Screening arms (3 seeds s101..s103 each):
    - Part 1A: Leave-one-head-out ZERO_<head> for all 6 UNION6 heads on W3@500 and W3@1000.
    - Part 1B: Targeted pairwise & triple zeroing on W3@500 and W3@1000:
        L27H7+L29H1, L27H7+L24H7, L27H7+L29H5, L27H7+L29H1+L29H5, L24H7+L29H1.
    - Part 1C: Step-500->1,000 increment isolation (FREEZE500_<subset> on W3@1000):
        rewind ONLY the named head(s) to W3@500 while keeping W3@1000 on all other heads
        (all 6 single heads + L27H7+L29H1, L27H7+L24H7, L27H7+L29H1+L29H5).
    - Part 1D: Cross-build check on W3S@1000 and W2@1000:
        ZERO_L27H7, ZERO_L24H7, ZERO_L29H1, ZERO_L27H7+L29H1, ZERO_L27H7+L24H7.
    - Part 1E: L27H7 SVD rank-1/2/4 spectral anatomy on W3@1000 (inc = d1000 - d500):
        DROP_INC_TOP{1,2,4}, KEEP_INC_TOP{1,2}, FULL_KEEP_TOP{1,2,4}, FULL_DROP_TOP1,
        plus fp64 singular spectra & stable ranks of d500, d1000, and inc for all 6 heads.

Part 2 (Exact IEEE fp32 L15..34 tail, TF32=False, fp64 KL over full vocab on all 14 X_struct cells):
  - 1,120 non-test X_struct answer positions (SHA e072a6... exact match to EXPECTED_XSTRUCT_FULL_SHA).
  - Builds scored (3 seeds each): U6B@500, W@500, W2@500, W2@1000, W3@500, W3@1000, W3S@500, W3S@1000.
  - Per-head true fp32 X_struct KL on W3@1000: ZERO_<head> (6 heads) + ZERO_L27H7+L29H1.
  - Report: overall mean KL, per-cell (14) and per-family (6) KL, 1000/500 ratios & paired item-bootstrap
    95% CIs (10,000 reps, > 1e-12 standing rule), plus exact true-KL / step-0-KFAC ratios against
    committed Item W3S Companion 2 and Item KD R0_part_xstruct values.

Hardware & safety guardrails:
  300 W cap (refuse GPU work if power.limit > 300 W), 2 s watchdog, TF32 off,
  zero_text_stored = True, Q-row-only assert on all 24 upstream deltas, 0 paper/ diffs.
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
import sys
import time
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
import run_exploratory_gemma4_e2b_it_audit_b_and_item_v_cuda as abv_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_k2_rank_truncation_cuda as k2_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_kd_drift_leak_cuda as kd_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_m_swap3_spec4_cuda as itm_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w_varied_surface_cuda as iw_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w3_bigchat_kfac_cuda as w3_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w3s_small_dolly64_kfac_cuda as w3s_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_x_head_ablation_and_p1_cuda as ix_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_shead_d0_curvature_cuda as sd0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_step4_m4_testa_cuda as s4_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testb_replay_fisher_cuda as tb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testd_d0_curvature_cuda as d0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
EXPECTED_REV_E2B_IT = "4adf15748de9e1a0097b6274cee9c15836c41c37"
PAD_ID = int(g1_mod.PAD_ID)
START_LAYER = 15
SEEDS_3: tuple[int, int, int] = (101, 102, 103)
UNION6: tuple[tuple[int, int], ...] = iw_mod.UNION6  # ((24,7),(24,3),(15,1),(29,1),(27,7),(29,5))
UNION6_LAYERS: tuple[int, ...] = (15, 24, 27, 29)
EXPECTED_U6_PARAMS = 3_932_160
CI_ZERO_EPS = 1e-12
N_BOOT = 10_000

# Unused disjoint seeds (Item W3S ended at 20262915)
SEED_W3D_BOOT_SYNTH = 20262916
SEED_W3D_BOOT_V_POOL = 20262917
SEED_W3D_BOOT_V_CLUST = 20262918
SEED_W3D_BOOT_XSTRUCT_KL = 20262919

FRAMING_DISCLAIMER = (
    "Zeroing heads or singular components inside a jointly trained 6-head delta is a screening pointer, "
    "not a substitute for retraining without those heads."
)

# Pinned immutable upstream report SHAs
EXPECTED_W3_REP_SHA = "25d7140551de58a8e050c4ce5c042a8cfd987185cb317439d57dbd6c15e62e27"
EXPECTED_W3S_REP_SHA = "4eaebf197658140e4d6cacac0d2a0069bf8931320ed8b83920c20e0fac364952"
EXPECTED_W2_REP_SHA = kd_mod.EXPECTED_W2_REP_SHA
EXPECTED_KD_REP_SHA = "20bf170a0f2c4bce21d58b557c62f217dd280f1b8ea492495e5bc49787374422"
EXPECTED_V_PROMPTS_SHA = iw_mod.EXPECTED_V_PROMPTS_SHA
EXPECTED_V_ANSWERS_SHA = iw_mod.EXPECTED_V_ANSWERS_SHA

# Pinned immutable saved delta SHAs (24 files: 8 builds x 3 seeds)
EXPECTED_DELTA_SHAS: dict[str, dict[int, str]] = {
    "U6B@500": dict(kd_mod.EXPECTED_DELTA_SHAS["U6B@500"]),
    "W@500": dict(kd_mod.EXPECTED_DELTA_SHAS["W@500"]),
    "W2@500": dict(kd_mod.EXPECTED_DELTA_SHAS["W2@500"]),
    "W2@1000": dict(kd_mod.EXPECTED_DELTA_SHAS["W2@1000"]),
    "W3@500": dict(w3_mod.FROZEN_2016E50_DELTA_SHAS_500),
    "W3@1000": dict(w3_mod.FROZEN_2016E50_DELTA_SHAS_1000),
    "W3S@500": {
        101: "f6189eb78b92b5dd5fd33bf8b071c659192e42f2447457ce865032451e558ae4",
        102: "cdb9145173ad15b2fd1f11d9f1ac0a7f7637e1d447ce6366779a09e53f99f2a1",
        103: "320aa9b8c464e3930390e6de4fc7e8b77600f09d06c9275b0f75261082480412",
    },
    "W3S@1000": {
        101: "d066e53064c38dd0c6ffb12f38dc516fd691ff8d473174ca6ab47bbf99a47a0a",
        102: "f6c30afe2ea666548832f4d3c92a91a112fa77b318495425d94630f1b0471f40",
        103: "67d17ef35800b042abf0c3535b2e6a36700e84e384980b14b0b2dcc7f7df5316",
    },
}

BUILDS_ALL_8: tuple[str, ...] = (
    "U6B@500",
    "W@500",
    "W2@500",
    "W2@1000",
    "W3@500",
    "W3@1000",
    "W3S@500",
    "W3S@1000",
)

# Multi-head targeted removal subsets (Part 1B & Part 1C)
PAIR_TRIPLE_SUBSETS: tuple[tuple[str, tuple[tuple[int, int], ...]], ...] = (
    ("L27H7+L29H1", ((27, 7), (29, 1))),
    ("L27H7+L24H7", ((27, 7), (24, 7))),
    ("L27H7+L29H5", ((27, 7), (29, 5))),
    ("L27H7+L29H1+L29H5", ((27, 7), (29, 1), (29, 5))),
    ("L24H7+L29H1", ((24, 7), (29, 1))),
)

CROSS_BUILD_SUBSETS: tuple[tuple[str, tuple[tuple[int, int], ...]], ...] = (
    ("L27H7", ((27, 7),)),
    ("L24H7", ((24, 7),)),
    ("L29H1", ((29, 1),)),
    ("L27H7+L29H1", ((27, 7), (29, 1))),
    ("L27H7+L24H7", ((27, 7), (24, 7))),
)

FREEZE500_MULTI_SUBSETS: tuple[tuple[str, tuple[tuple[int, int], ...]], ...] = (
    ("L27H7+L29H1", ((27, 7), (29, 1))),
    ("L27H7+L24H7", ((27, 7), (24, 7))),
    ("L27H7+L29H1+L29H5", ((27, 7), (29, 1), (29, 5))),
)

SVD_L27H7_CONFIGS: tuple[tuple[str, str, int], ...] = (
    ("L27H7_DROP_INC_TOP1", "drop_inc", 1),
    ("L27H7_DROP_INC_TOP2", "drop_inc", 2),
    ("L27H7_DROP_INC_TOP4", "drop_inc", 4),
    ("L27H7_KEEP_INC_TOP1", "keep_inc", 1),
    ("L27H7_KEEP_INC_TOP2", "keep_inc", 2),
    ("L27H7_FULL_KEEP_TOP1", "full_keep", 1),
    ("L27H7_FULL_KEEP_TOP2", "full_keep", 2),
    ("L27H7_FULL_KEEP_TOP4", "full_keep", 4),
    ("L27H7_FULL_DROP_TOP1", "full_drop", 1),
)

SYNTH_EXTRA_CELLS: tuple[str, ...] = (
    "c2:alias_chain:B",
    "c2:alias_chain:A",
    "c2:func_arg_binding:B",
)


def default_report_path() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_gemma4_e2b_it_item_w3d_frozen_diag_report.json"


def _ck_root() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts"


def _head_tag(lh: tuple[int, int]) -> str:
    return f"L{int(lh[0])}H{int(lh[1])}"


def _delta_paths_8() -> dict[str, dict[int, Path]]:
    ck = _ck_root()
    out = kd_mod._delta_paths_all()
    out["W3@500"] = {s: ck / f"gemma4_e2b_it_item_w3_bigchat/delta_UNION6_VARIED_W3_s{s}_step500.pt" for s in SEEDS_3}
    out["W3@1000"] = {s: ck / f"gemma4_e2b_it_item_w3_bigchat/delta_UNION6_VARIED_W3_s{s}.pt" for s in SEEDS_3}
    out["W3S@500"] = {s: ck / f"gemma4_e2b_it_item_w3s_small_dolly64/delta_UNION6_VARIED_W3S_s{s}_step500.pt" for s in SEEDS_3}
    out["W3S@1000"] = {s: ck / f"gemma4_e2b_it_item_w3s_small_dolly64/delta_UNION6_VARIED_W3S_s{s}.pt" for s in SEEDS_3}
    return out


def _assert_no_privacy_leak(text: str, ctx: str) -> None:
    ix_mod._assert_no_privacy_leak(text, ctx)


def spectral_summary_f64(w_f64: np.ndarray) -> dict[str, Any]:
    """Compute exact fp64 Frobenius norm, stable rank, and top-1/2/4/8 energy shares."""
    assert w_f64.dtype == np.float64 and w_f64.ndim == 2 and np.all(np.isfinite(w_f64))
    S = np.linalg.svd(w_f64, compute_uv=False)
    e = S * S
    tot_e = float(np.sum(e))
    fro = math.sqrt(tot_e)
    s0 = float(S[0]) if S.size > 0 else 0.0
    stable_rank = (tot_e / (s0 * s0)) if s0 > 0.0 else 0.0
    # Participation ratio of squared singular values: (sum s_i^2)^2 / sum s_i^4
    e2 = float(np.sum(e * e))
    eff_rank_pr = (tot_e * tot_e / e2) if e2 > 0.0 else 0.0
    shares = {f"top{r}": round(float(np.sum(e[:r]) / tot_e), 6) if tot_e > 0.0 else 0.0 for r in (1, 2, 4, 8)}
    return {
        "fro_norm": round(fro, 6),
        "s1": round(s0, 6),
        "s2": round(float(S[1]), 6) if S.size > 1 else 0.0,
        "s4": round(float(S[3]), 6) if S.size > 3 else 0.0,
        "stable_rank": round(stable_rank, 4),
        "eff_rank_pr": round(eff_rank_pr, 4),
        "energy_shares": shares,
    }


def make_zeroed_dq(
    dq: dict[tuple[int, int], Any],
    drop_heads: tuple[tuple[int, int], ...],
) -> tuple[dict[tuple[int, int], Any], float, float]:
    """Return a cloned dq map excluding drop_heads, plus remaining and dropped L2 norms."""
    drop_set = set(drop_heads)
    assert drop_set.issubset(set(dq.keys())), (drop_set, set(dq.keys()))
    out: dict[tuple[int, int], Any] = {}
    rem_sq = 0.0
    drp_sq = 0.0
    for lh, t in dq.items():
        sq = float(t.detach().double().pow(2).sum().item())
        if lh in drop_set:
            drp_sq += sq
        else:
            out[lh] = t.detach().clone()
            rem_sq += sq
    return out, math.sqrt(rem_sq), math.sqrt(drp_sq)


def make_freeze500_dq(
    dq_1000: dict[tuple[int, int], Any],
    dq_500: dict[tuple[int, int], Any],
    freeze_heads: tuple[tuple[int, int], ...],
) -> tuple[dict[tuple[int, int], Any], float]:
    """Keep step-1000 delta on all heads except freeze_heads, which revert to step-500 delta."""
    fset = set(freeze_heads)
    assert set(dq_1000.keys()) == set(dq_500.keys()) and fset.issubset(set(dq_1000.keys()))
    out: dict[tuple[int, int], Any] = {}
    inc_sq = 0.0
    for lh in dq_1000:
        if lh in fset:
            out[lh] = dq_500[lh].detach().clone()
            diff = dq_1000[lh].detach().double() - dq_500[lh].detach().double()
            inc_sq += float(diff.pow(2).sum().item())
        else:
            out[lh] = dq_1000[lh].detach().clone()
    return out, math.sqrt(inc_sq)


def make_svd_modified_head_dq(
    dq_1000: dict[tuple[int, int], Any],
    dq_500: dict[tuple[int, int], Any],
    target_head: tuple[int, int],
    mode: str,
    r: int,
) -> tuple[dict[tuple[int, int], Any], dict[str, Any]]:
    """Build exact fp64 SVD-modified delta for one head (leaving all other heads bit-exact)."""
    import torch

    assert target_head in dq_1000 and target_head in dq_500
    d1000_np = dq_1000[target_head].detach().double().cpu().numpy()
    d500_np = dq_500[target_head].detach().double().cpu().numpy()
    inc_np = d1000_np - d500_np

    if mode == "drop_inc":
        top_r, info, _ = k2_mod.svd_truncate_head_f64(inc_np, r=r, rescale_fro=False)
        new_np = d1000_np - top_r
        # Exact identity check: (d1000 - top_r) + top_r == d1000
        assert float(np.linalg.norm((new_np + top_r) - d1000_np)) <= 1e-12 * max(float(np.linalg.norm(d1000_np)), 1.0)
        removed_fro = float(np.linalg.norm(top_r))
        meta = {"mode": mode, "r": r, "svd_on": "inc_1000_minus_500", "removed_fro": round(removed_fro, 6), "svd_info": info}
    elif mode == "keep_inc":
        top_r, info, _ = k2_mod.svd_truncate_head_f64(inc_np, r=r, rescale_fro=False)
        new_np = d500_np + top_r
        meta = {"mode": mode, "r": r, "svd_on": "inc_1000_minus_500", "kept_inc_fro": round(float(np.linalg.norm(top_r)), 6), "svd_info": info}
    elif mode == "full_keep":
        top_r, info, _ = k2_mod.svd_truncate_head_f64(d1000_np, r=r, rescale_fro=False)
        new_np = top_r
        meta = {"mode": mode, "r": r, "svd_on": "full_d1000", "svd_info": info}
    elif mode == "full_drop":
        top_r, info, _ = k2_mod.svd_truncate_head_f64(d1000_np, r=r, rescale_fro=False)
        new_np = d1000_np - top_r
        meta = {"mode": mode, "r": r, "svd_on": "full_d1000", "removed_fro": round(float(np.linalg.norm(top_r)), 6), "svd_info": info}
    else:
        raise ValueError(f"Unknown SVD mode: {mode}")

    out: dict[tuple[int, int], Any] = {}
    for lh, t in dq_1000.items():
        if lh == target_head:
            out[lh] = torch.from_numpy(new_np.astype(np.float32, copy=False))
        else:
            out[lh] = t.detach().clone()
    meta["head_new_fro"] = round(float(np.linalg.norm(new_np)), 6)
    meta["head_orig_1000_fro"] = round(float(np.linalg.norm(d1000_np)), 6)
    meta["head_orig_500_fro"] = round(float(np.linalg.norm(d500_np)), 6)
    return out, meta


def eval_cached_single_token_next_tok(
    lm: Any,
    W_lm: Any,
    softcap: float,
    cache: dict[str, Any],
    d10_tids: list[int],
    dev: Any,
    batch_size: int = 128,
) -> dict[str, np.ndarray]:
    """Fast exact eager L15..34 single-token replay + fp32 softcap lm_head readout."""
    import torch
    import torch.nn.functional as F

    n = int(cache["n"])
    top1 = np.empty(n, dtype=np.int64)
    d10_top1 = np.empty(n, dtype=np.int64)
    d10_mass = np.empty(n, dtype=np.float32)
    d10_t = torch.tensor(d10_tids, dtype=torch.long, device=dev)
    sc = float(softcap)
    W_f32_or_bf16 = W_lm
    order = sorted(range(n), key=lambda i: int(cache["t_pos"][i].item()))

    with torch.inference_mode():
        for st in range(0, n, batch_size):
            b_idx = order[st : st + batch_size]
            h = tb_mod.replay_single_token_batch(lm, cache, b_idx, dev)
            logits = gp_mod.apply_softcap(F.linear(h.to(W_f32_or_bf16.dtype), W_f32_or_bf16).float(), sc)
            t1_b = logits.argmax(dim=-1).cpu().numpy()
            lse = torch.logsumexp(logits, dim=-1, keepdim=True)
            d10_l = logits.index_select(-1, d10_t)
            d10_p = (d10_l - lse).exp()
            d10_t1_b = d10_t[d10_l.argmax(dim=-1)].cpu().numpy()
            d10_m_b = d10_p.sum(dim=-1).cpu().numpy()
            for j, oi in enumerate(b_idx):
                top1[oi] = int(t1_b[j])
                d10_top1[oi] = int(d10_t1_b[j])
                d10_mass[oi] = float(d10_m_b[j])
            del h, logits, lse, d10_l, d10_p
    return {"top1": top1, "d10_top1": d10_top1, "d10_mass": d10_mass}


def fp32_per_item_kl_from_hidden(
    h0_f32: Any,
    ht_f32: Any,
    W_f32: Any,
    softcap: float,
    chunk: int = 64,
) -> tuple[np.ndarray, float]:
    """Exact fp32 matmul + fp64 per-item KL(p0 || pt) over full vocab + argmax match rate."""
    import torch
    import torch.nn.functional as F

    assert h0_f32.shape == ht_f32.shape and int(h0_f32.shape[0]) > 0
    n = int(h0_f32.shape[0])
    kls = np.empty(n, dtype=np.float64)
    same_arg = 0
    dev = W_f32.device
    sc = float(softcap)
    with torch.inference_mode():
        for st in range(0, n, chunk):
            x0 = h0_f32[st : st + chunk].to(dev, dtype=torch.float32)
            xt = ht_f32[st : st + chunk].to(dev, dtype=torch.float32)
            z0 = gp_mod.apply_softcap(F.linear(x0, W_f32), sc).to(torch.float64)
            zt = gp_mod.apply_softcap(F.linear(xt, W_f32), sc).to(torch.float64)
            same_arg += int((z0.argmax(dim=-1) == zt.argmax(dim=-1)).sum().item())
            lp0 = F.log_softmax(z0, dim=-1)
            lpt = F.log_softmax(zt, dim=-1)
            kl_b = (lp0.exp() * (lp0 - lpt)).sum(dim=-1).clamp_min(0.0)
            kls[st : st + chunk] = kl_b.cpu().numpy()
            del x0, xt, z0, zt, lp0, lpt, kl_b
    return kls, same_arg / float(n)


def paired_item_kl_bootstrap(
    kls_a_seeds: list[np.ndarray],
    kls_b_seeds: list[np.ndarray],
    rng: np.random.Generator,
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    """Item-paired bootstrap over N items (averaging the 3 paired seeds per item) for (B - A) and (B / A)."""
    assert len(kls_a_seeds) == 3 and len(kls_b_seeds) == 3
    a_mat = np.stack([np.asarray(x, dtype=np.float64) for x in kls_a_seeds], axis=0)  # [3, N]
    b_mat = np.stack([np.asarray(x, dtype=np.float64) for x in kls_b_seeds], axis=0)  # [3, N]
    assert a_mat.shape == b_mat.shape and a_mat.ndim == 2
    n = int(a_mat.shape[1])
    a_item = a_mat.mean(axis=0)
    b_item = b_mat.mean(axis=0)
    a_mean = float(a_item.mean())
    b_mean = float(b_item.mean())
    diff_mean = b_mean - a_mean
    ratio_mean = (b_mean / a_mean) if a_mean > 0.0 else float("nan")

    idx = rng.integers(0, n, size=(n_boot, n))
    ba = a_item[idx].mean(axis=1)
    bb = b_item[idx].mean(axis=1)
    bd = bb - ba
    br = np.where(ba > 0.0, bb / ba, np.nan)
    d_lo, d_hi = float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))
    r_lo, r_hi = float(np.nanpercentile(br, 2.5)), float(np.nanpercentile(br, 97.5))
    ex0 = bool((d_lo > CI_ZERO_EPS) or (d_hi < -CI_ZERO_EPS))
    return {
        "n_items": n,
        "a_mean": float(f"{a_mean:.8e}"),
        "b_mean": float(f"{b_mean:.8e}"),
        "a_seeds": [float(f"{float(a_mat[i].mean()):.8e}") for i in range(3)],
        "b_seeds": [float(f"{float(b_mat[i].mean()):.8e}") for i in range(3)],
        "diff_b_minus_a": float(f"{diff_mean:.8e}"),
        "diff_ci95": [float(f"{d_lo:.8e}"), float(f"{d_hi:.8e}")],
        "diff_excludes_zero_1e12": ex0,
        "ratio_b_over_a": round(ratio_mean, 6) if math.isfinite(ratio_mean) else None,
        "ratio_ci95": [round(r_lo, 6), round(r_hi, 6)] if math.isfinite(r_lo) and math.isfinite(r_hi) else None,
    }


def _summarize_config_metrics(
    arm_evals: dict[int, dict[str, np.ndarray]],
    base_evals: dict[int, dict[str, np.ndarray]],
    unt_eval: dict[str, np.ndarray],
    synth_meta: dict[str, Any],
    v_meta: dict[str, Any],
    d10_set: set[int],
    rng_sy_p: np.random.Generator,
    rng_sy_c: np.random.Generator,
    rng_v_p: np.random.Generator,
    rng_v_c: np.random.Generator,
) -> dict[str, Any]:
    """Compute exact 3-seed metrics + paired CIs vs full baseline & untouched + alias_chain 7-class."""
    # Synth slices (stored at offset 0..n_synth-1 in the unified eval cache)
    sy_ans = synth_meta["ans"]
    synth_out: dict[str, Any] = {}
    for sl_name, ix in synth_meta["slices"].items():
        a_s = sy_ans[ix]
        ed = {s: (arm_evals[s]["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
        ba = {s: (base_evals[s]["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
        un = {s: (unt_eval["top1"][ix] == a_s).astype(np.int64) for s in SEEDS_3}
        hits = sum(int(ed[s].sum()) for s in SEEDS_3)
        tot = int(3 * ix.size)
        synth_out[sl_name] = {
            "n": int(ix.size),
            "hits_of_3n": hits,
            "acc": round(hits / float(tot), 6),
            "acc_unrounded": hits / float(tot),
            "seeds": [round(float(ed[s].mean()), 6) for s in SEEDS_3],
            "vs_full": iw_mod.paired_binary_boot_both(ba, ed, rng_sy_p, rng_sy_c),
            "vs_untouched": iw_mod.paired_binary_boot_both(un, ed, rng_sy_p, rng_sy_c),
        }

    # 7-class error breakdown on alias_chain:B and alias_chain:A
    ac7_out: dict[str, Any] = {}
    for cn in ("c2:alias_chain:B", "c2:alias_chain:A"):
        ix = synth_meta["slices"][cn]
        pm = synth_meta["ac_parsed"][cn]
        t2d = synth_meta["tid_to_digit"]
        pooled_preds = np.concatenate([arm_evals[s]["top1"][ix] for s in SEEDS_3])
        ac7_out[cn] = {
            "pooled": s4_mod.classify_alias_chain_7class(pooled_preds, pm * 3, t2d),
            "per_seed": {
                f"s{s}": s4_mod.classify_alias_chain_7class(arm_evals[s]["top1"][ix], pm, t2d)
                for s in SEEDS_3
            },
        }

    # Item V primary & raw slices (stored at offsets v_pri_off and v_raw_off)
    v_ans = v_meta["ans"]
    v_cmp = v_meta["cmp"]
    v_out: dict[str, dict[str, Any]] = {"primary": {}, "raw": {}}
    for fm, off in (("primary", int(v_meta["pri_off"])), ("raw", int(v_meta["raw_off"]))):
        for sk in v_meta["slice_keys"]:
            ix_rel = v_meta["cix"][sk]
            ix_abs = ix_rel + off
            a_s = v_ans[ix_rel]
            c_s = v_cmp[ix_rel]
            ed_t1 = {s: (arm_evals[s]["top1"][ix_abs] == a_s).astype(np.int64) for s in SEEDS_3}
            ba_t1 = {s: (base_evals[s]["top1"][ix_abs] == a_s).astype(np.int64) for s in SEEDS_3}
            un_t1 = {s: (unt_eval["top1"][ix_abs] == a_s).astype(np.int64) for s in SEEDS_3}
            ed_d10 = {s: (arm_evals[s]["d10_top1"][ix_abs] == a_s).astype(np.int64) for s in SEEDS_3}
            hits = sum(int(ed_t1[s].sum()) for s in SEEDS_3)
            d10_hits = sum(int(ed_d10[s].sum()) for s in SEEDS_3)
            tot = int(3 * ix_rel.size)
            nd_m = float(np.mean([float(np.mean([int(x) not in d10_set for x in arm_evals[s]["top1"][ix_abs]])) for s in SEEDS_3]))
            cp_m = float(np.mean([float((arm_evals[s]["top1"][ix_abs] == c_s).mean()) for s in SEEDS_3]))
            v_out[fm][sk] = {
                "n": int(ix_rel.size),
                "hits_of_3n": hits,
                "acc_top1": round(hits / float(tot), 6),
                "acc_top1_unrounded": hits / float(tot),
                "acc_top1_seeds": [round(float(ed_t1[s].mean()), 6) for s in SEEDS_3],
                "acc_d10": round(d10_hits / float(tot), 6),
                "non_digit_rate_mean": round(nd_m, 6),
                "said_comp_top1_mean": round(cp_m, 6),
                "vs_full": iw_mod.paired_binary_boot_both(ba_t1, ed_t1, rng_v_p, rng_v_c),
                "vs_untouched": iw_mod.paired_binary_boot_both(un_t1, ed_t1, rng_v_p, rng_v_c),
            }

    return {"synth": synth_out, "alias_chain_7class": ac7_out, "item_v": v_out}


def _unit_test_w3d() -> None:
    import torch

    # 1. Zeroing, freeze500, and SVD orthogonality unit tests
    rng = np.random.default_rng(20262916)
    dq500 = {lh: torch.from_numpy(rng.standard_normal((16, 24)).astype(np.float32)) for lh in UNION6}
    dq1000 = {lh: dq500[lh] + torch.from_numpy((0.5 * rng.standard_normal((16, 24))).astype(np.float32)) for lh in UNION6}

    z_dq, rem_l2, drp_l2 = make_zeroed_dq(dq1000, ((27, 7), (29, 1)))
    assert set(z_dq.keys()) == set(UNION6) - {(27, 7), (29, 1)}
    full_sq = sum(float(v.double().pow(2).sum().item()) for v in dq1000.values())
    assert abs(rem_l2 * rem_l2 + drp_l2 * drp_l2 - full_sq) <= 1e-10 * full_sq

    f_dq, inc_l2 = make_freeze500_dq(dq1000, dq500, ((27, 7),))
    assert torch.equal(f_dq[(27, 7)], dq500[(27, 7)])
    assert torch.equal(f_dq[(24, 7)], dq1000[(24, 7)])
    exp_inc = float((dq1000[(27, 7)].double() - dq500[(27, 7)].double()).norm().item())
    assert abs(inc_l2 - exp_inc) <= 1e-12

    for r in (1, 2, 4):
        d_drop, _ = make_svd_modified_head_dq(dq1000, dq500, (27, 7), "drop_inc", r)
        d_keep, _ = make_svd_modified_head_dq(dq1000, dq500, (27, 7), "keep_inc", r)
        # Exact identity: (d1000 - top_r(inc)) + (d500 + top_r(inc)) == d1000 + d500
        lhs = d_drop[(27, 7)].double() + d_keep[(27, 7)].double()
        rhs = dq1000[(27, 7)].double() + dq500[(27, 7)].double()
        assert float((lhs - rhs).norm().item()) <= 1e-5 * float(rhs.norm().item())
        assert torch.equal(d_drop[(24, 3)], dq1000[(24, 3)])

        f_keep, _ = make_svd_modified_head_dq(dq1000, dq500, (27, 7), "full_keep", r)
        f_drop, _ = make_svd_modified_head_dq(dq1000, dq500, (27, 7), "full_drop", r)
        assert float((f_keep[(27, 7)].double() + f_drop[(27, 7)].double() - dq1000[(27, 7)].double()).norm().item()) <= 1e-5

    sp = spectral_summary_f64(dq1000[(27, 7)].double().numpy())
    assert 1.0 <= sp["stable_rank"] <= 16.0 and 0.0 < sp["energy_shares"]["top1"] <= sp["energy_shares"]["top4"] <= 1.0

    # 2. Exact fp32 per-item KL unit test (zero diff == 0.0 + analytic KL check)
    W_t = torch.from_numpy(rng.standard_normal((11, 8)).astype(np.float32))
    h0 = torch.from_numpy(rng.standard_normal((5, 8)).astype(np.float32))
    ht = h0 + 0.1 * torch.from_numpy(rng.standard_normal((5, 8)).astype(np.float32))
    kl_z, m_z = fp32_per_item_kl_from_hidden(h0, h0, W_t, 30.0, chunk=2)
    assert float(np.max(np.abs(kl_z))) == 0.0 and m_z == 1.0
    kl_d, _ = fp32_per_item_kl_from_hidden(h0, ht, W_t, 30.0, chunk=2)
    kl_d_full, _ = fp32_per_item_kl_from_hidden(h0, ht, W_t, 30.0, chunk=5)
    z0_f32 = gp_mod.apply_softcap(torch.nn.functional.linear(h0, W_t), 30.0).double().numpy()
    zt_f32 = gp_mod.apply_softcap(torch.nn.functional.linear(ht, W_t), 30.0).double().numpy()
    p0 = np.exp(z0_f32 - np.log(np.exp(z0_f32).sum(axis=-1, keepdims=True)))
    pt = np.exp(zt_f32 - np.log(np.exp(zt_f32).sum(axis=-1, keepdims=True)))
    kl_ref = (p0 * (np.log(p0) - np.log(pt))).sum(axis=-1)
    assert float(np.max(np.abs(kl_d_full - kl_ref))) <= 1e-12
    assert float(np.max(np.abs(kl_d - kl_ref))) <= 1e-6
    # Also cross-check against pure fp64 tanh within fp32 precision (~1e-6)
    z0_64 = 30.0 * np.tanh((h0.numpy().astype(np.float64) @ W_t.numpy().astype(np.float64).T) / 30.0)
    zt_64 = 30.0 * np.tanh((ht.numpy().astype(np.float64) @ W_t.numpy().astype(np.float64).T) / 30.0)
    p0_64 = np.exp(z0_64 - np.log(np.exp(z0_64).sum(axis=-1, keepdims=True)))
    pt_64 = np.exp(zt_64 - np.log(np.exp(zt_64).sum(axis=-1, keepdims=True)))
    kl_64 = (p0_64 * (np.log(p0_64) - np.log(pt_64))).sum(axis=-1)
    assert float(np.max(np.abs(kl_d - kl_64))) <= 1e-6

    # 3. Bootstrap CI unit test (standing > 1e-12 rule)
    a_s = [np.full(50, 1e-4, dtype=np.float64) for _ in range(3)]
    b_s = [np.full(50, 2e-4, dtype=np.float64) for _ in range(3)]
    bt = paired_item_kl_bootstrap(a_s, b_s, np.random.default_rng(123), n_boot=500)
    assert bt["diff_excludes_zero_1e12"] is True and abs(bt["ratio_b_over_a"] - 2.0) <= 1e-9
    bt0 = paired_item_kl_bootstrap(a_s, a_s, np.random.default_rng(123), n_boot=500)
    assert bt0["diff_excludes_zero_1e12"] is False


def _verify_all_upstream_artifacts() -> dict[str, Any]:
    v4 = SCRIPT_DIR.parent / "v4_reasoning_unlock"
    w3_p = v4 / "exploratory_gemma4_e2b_it_item_w3_bigchat_kfac_report.json"
    w3s_p = v4 / "exploratory_gemma4_e2b_it_item_w3s_small_dolly64_kfac_report.json"
    w2_p = v4 / "exploratory_gemma4_e2b_it_item_w2_1000steps_report.json"
    kd_p = v4 / "exploratory_gemma4_e2b_it_item_kd_drift_leak_report.json"
    assert old_s2.sha256_file(w3_p) == EXPECTED_W3_REP_SHA
    assert old_s2.sha256_file(w3s_p) == EXPECTED_W3S_REP_SHA
    assert old_s2.sha256_file(w2_p) == EXPECTED_W2_REP_SHA
    assert old_s2.sha256_file(kd_p) == EXPECTED_KD_REP_SHA

    dpaths = _delta_paths_8()
    for b in BUILDS_ALL_8:
        for s in SEEDS_3:
            dp = dpaths[b][s]
            assert dp.is_file(), f"Missing delta: {dp}"
            assert old_s2.sha256_file(dp) == EXPECTED_DELTA_SHAS[b][s], (b, s, dp)
            itm_mod.assert_q_row_only(dp, UNION6, EXPECTED_U6_PARAMS)

    return {
        "w3_rep": json.loads(w3_p.read_text(encoding="utf-8")),
        "w3s_rep": json.loads(w3s_p.read_text(encoding="utf-8")),
        "w2_rep": json.loads(w2_p.read_text(encoding="utf-8")),
        "kd_rep": json.loads(kd_p.read_text(encoding="utf-8")),
        "dpaths": dpaths,
    }


def mode_self_test() -> None:
    _unit_test_w3d()
    up = _verify_all_upstream_artifacts()
    assert len(up["dpaths"]) == 8
    w3s_mod.assert_gpu_power_cap_le_300w(300.01)
    _assert_no_privacy_leak(Path(__file__).read_text(encoding="utf-8"), "self_script")
    print(
        f"SELF_TEST_OK: W3D unit tests (zero/freeze500/SVD/fp64-KL/boot) passed | "
        f"24/24 upstream deltas Q-row & SHA verified | 4/4 report SHAs verified | "
        f"GPU power cap <= 300 W | privacy firewall clean."
    )


def mode_run(args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    t0 = time.time()
    assert platform.system() == "Linux", "HARD_BLOCK: runs on Linux CUDA host!"
    assert torch.cuda.is_available()
    assert REV_E2B_IT == EXPECTED_REV_E2B_IT
    pwr_cap_w = w3s_mod.assert_gpu_power_cap_le_300w(300.01)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    rep_path = Path(args.report_path) if args.report_path else default_report_path()
    assert "paper" not in rep_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    rep_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[ITEM W3D FRAMING] {FRAMING_DISCLAIMER}", flush=True)
    print(f"[POWER CAP OK] power.limit = {pwr_cap_w:.2f} W (<= 300.01 W)", flush=True)

    up = _verify_all_upstream_artifacts()
    dpaths = up["dpaths"]
    w3_rep, w3s_rep, w2_rep, kd_rep = up["w3_rep"], up["w3s_rep"], up["w2_rep"], up["kd_rep"]

    # Load all 24 deltas into CPU memory + compute per-head fp64 spectral stats
    deltas_f32: dict[str, dict[int, dict[tuple[int, int], Any]]] = {b: {} for b in BUILDS_ALL_8}
    delta_norms: dict[str, dict[str, Any]] = {}
    for b in BUILDS_ALL_8:
        seed_l2s: list[float] = []
        per_head_l2: dict[str, list[float]] = {_head_tag(lh): [] for lh in UNION6}
        for s in SEEDS_3:
            dq, _, _ = d0_mod.load_delta_dq(dpaths[b][s])
            assert set(dq.keys()) == set(UNION6)
            deltas_f32[b][s] = {lh: dq[lh].detach().to(torch.float32).cpu().clone() for lh in UNION6}
            sq = 0.0
            for lh in UNION6:
                n_h = float(deltas_f32[b][s][lh].double().norm().item())
                per_head_l2[_head_tag(lh)].append(n_h)
                sq += n_h * n_h
            seed_l2s.append(math.sqrt(sq))
        delta_norms[b] = {
            "total_l2_mean": round(float(np.mean(seed_l2s)), 6),
            "total_l2_seeds": [round(x, 6) for x in seed_l2s],
            "per_head_l2_mean": {ht: round(float(np.mean(vs)), 6) for ht, vs in per_head_l2.items()},
        }

    # Spectral anatomy of W3@500, W3@1000, and inc = W3@1000 - W3@500 across ALL 6 heads
    w3_spectral_anatomy: dict[str, Any] = {}
    for lh in UNION6:
        ht = _head_tag(lh)
        sp5, sp10, sp_inc = [], [], []
        cos_5_10 = []
        for s in SEEDS_3:
            m5 = deltas_f32["W3@500"][s][lh].double().numpy()
            m10 = deltas_f32["W3@1000"][s][lh].double().numpy()
            mi = m10 - m5
            sp5.append(spectral_summary_f64(m5))
            sp10.append(spectral_summary_f64(m10))
            sp_inc.append(spectral_summary_f64(mi))
            c = float(np.sum(m5 * m10) / (np.linalg.norm(m5) * np.linalg.norm(m10)))
            cos_5_10.append(round(c, 6))
        w3_spectral_anatomy[ht] = {
            "cos_step500_vs_step1000_seeds": cos_5_10,
            "cos_step500_vs_step1000_mean": round(float(np.mean(cos_5_10)), 6),
            "step500_mean": {
                "fro": round(float(np.mean([x["fro_norm"] for x in sp5])), 6),
                "stable_rank": round(float(np.mean([x["stable_rank"] for x in sp5])), 4),
                "top1_energy": round(float(np.mean([x["energy_shares"]["top1"] for x in sp5])), 4),
                "top2_energy": round(float(np.mean([x["energy_shares"]["top2"] for x in sp5])), 4),
                "top4_energy": round(float(np.mean([x["energy_shares"]["top4"] for x in sp5])), 4),
            },
            "step1000_mean": {
                "fro": round(float(np.mean([x["fro_norm"] for x in sp10])), 6),
                "stable_rank": round(float(np.mean([x["stable_rank"] for x in sp10])), 4),
                "top1_energy": round(float(np.mean([x["energy_shares"]["top1"] for x in sp10])), 4),
                "top2_energy": round(float(np.mean([x["energy_shares"]["top2"] for x in sp10])), 4),
                "top4_energy": round(float(np.mean([x["energy_shares"]["top4"] for x in sp10])), 4),
            },
            "inc_1000_minus_500_mean": {
                "fro": round(float(np.mean([x["fro_norm"] for x in sp_inc])), 6),
                "stable_rank": round(float(np.mean([x["stable_rank"] for x in sp_inc])), 4),
                "eff_rank_pr": round(float(np.mean([x["eff_rank_pr"] for x in sp_inc])), 4),
                "top1_energy": round(float(np.mean([x["energy_shares"]["top1"] for x in sp_inc])), 4),
                "top2_energy": round(float(np.mean([x["energy_shares"]["top2"] for x in sp_inc])), 4),
                "top4_energy": round(float(np.mean([x["energy_shares"]["top4"] for x in sp_inc])), 4),
            },
            "inc_per_seed": {f"s{s}": sp_inc[i] for i, s in enumerate(SEEDS_3)},
        }

    # Build CPU eval sets (Synth 1,760 + Item V 1,120 x 2 + X_struct 1,120)
    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    assert g1_mod.format_spec_hashes() == g2s1_mod.EXPECTED_SPEC_HASHES
    records, slice_indices, _, _ = g2s1_mod.build_g1_eval_records(gtok)
    raw_prompts = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in records]
    d10_tids: list[int] = []
    for d in range(10):
        enc = gtok.encode(str(d), add_special_tokens=False)
        assert len(enc) == 1, (d, enc)
        d10_tids.append(int(enc[0]))
    abv_mod._verify_d10_tids(gtok, d10_tids)
    d10_set = set(d10_tids)
    assert len(d10_set) == 10
    tid_to_digit = {int(d10_tids[d]): str(d) for d in range(10)}

    # Select exact 1,760 synth primary indices: all 8 WEAK-8 cells + alias_chain:B/A + func_arg_binding:B
    weak8_cells = list(v0935.WEAK_8_CELLS)
    assert len(weak8_cells) == 8
    selected_cells = weak8_cells + list(SYNTH_EXTRA_CELLS)
    sy_orig_idxs: list[int] = []
    sy_slices_rel: dict[str, np.ndarray] = {}
    pos = 0
    for cn in selected_cells:
        c_ix = list(slice_indices[cn])
        assert len(c_ix) == 160, (cn, len(c_ix))
        sy_slices_rel[cn] = np.arange(pos, pos + len(c_ix), dtype=np.int64)
        sy_orig_idxs.extend(c_ix)
        pos += len(c_ix)
    assert pos == 1760
    sy_slices_rel["WEAK_8_pooled_1280"] = np.concatenate([sy_slices_rel[cn] for cn in weak8_cells])
    sy_slices_rel["table_rows_2_pooled_320"] = np.concatenate(
        [sy_slices_rel["s3a:table_rows_not_recent"], sy_slices_rel["s3a:table_rows_recent"]]
    )
    sy_pri_ids = [list(records[i]["ids_pri"]) for i in sy_orig_idxs]
    sy_ans = np.asarray([int(records[i]["ans_tid"]) for i in sy_orig_idxs], dtype=np.int64)

    ac_parsed: dict[str, list[Any]] = {}
    for fm in ("B", "A"):
        cn = f"c2:alias_chain:{fm}"
        ac_parsed[cn] = [
            s4_mod.parse_alias_chain(raw_prompts[i], fm, str(records[i]["ans_str"]), str(records[i]["comp_str"]))
            for i in slice_indices[cn]
        ]

    synth_meta = {
        "n": 1760,
        "orig_idxs": np.asarray(sy_orig_idxs, dtype=np.int64),
        "ans": sy_ans,
        "slices": sy_slices_rel,
        "ac_parsed": ac_parsed,
        "tid_to_digit": tid_to_digit,
    }

    # Build Item V (1,120 items x 2 forms = 2,240 sequences) + verify exact pinned SHAs
    v_items = abv_mod.generate_item_v_dataset(abv_mod.SEED_V_GEN, abv_mod.N_PER_CELL)
    v_p_sha = hashlib.sha256("\x00".join(x["raw_prompt"] for x in v_items).encode("utf-8")).hexdigest()
    v_a_sha = hashlib.sha256("".join(x["ans_str"] for x in v_items).encode("utf-8")).hexdigest()
    assert v_p_sha == EXPECTED_V_PROMPTS_SHA and v_a_sha == EXPECTED_V_ANSWERS_SHA
    v_pri_ids = [g1_mod.encode_primary(gtok, it["raw_prompt"]) for it in v_items]
    v_raw_ids = [g1_mod.encode_raw(gtok, it["raw_prompt"]) for it in v_items]
    v_ans_arr = np.asarray([d10_tids[int(it["ans_str"])] for it in v_items], dtype=np.int64)
    v_cmp_arr = np.asarray([d10_tids[int(it["comp_str"])] for it in v_items], dtype=np.int64)
    cix_v, _, _ = iw_mod._build_v_slice_idxs(v_items)
    v_slice_keys = [
        "V:T1_table_near",
        "V:T2_table_markdown",
        "V:T3_table_csv",
        "V:K1_kv_set_log",
        "V:S1_scope_shapes",
        "V:S2_scope_contrast",
        "V:S2_global",
        "V:S2_no_global",
        "V:S3_scope_return",
        "V:T1_T2_pooled",
        "V:ALL_7_pooled",
    ]
    v_meta = {
        "n": len(v_items),
        "pri_off": 1760,
        "raw_off": 1760 + len(v_items),
        "ans": v_ans_arr,
        "cmp": v_cmp_arr,
        "cix": cix_v,
        "slice_keys": v_slice_keys,
    }

    all_eval_ids = sy_pri_ids + v_pri_ids + v_raw_ids
    assert len(all_eval_ids) == 4000

    # Build exact 1,120 X_struct non-test items (14 cells, 6 families)
    xs_ids, xs_tags, xs_meta = tb_mod.build_fresh_xstruct_nontest(gtok, set(raw_prompts))
    assert len(xs_ids) == 1120 and len(set(xs_tags)) == 14
    assert v0935.sha256_id_lists(xs_ids) == iw_mod.EXPECTED_XSTRUCT_FULL_SHA
    xs_unique_tags = sorted(set(xs_tags))
    xs_tag_idxs = {tg: np.asarray([i for i, t in enumerate(xs_tags) if t == tg], dtype=np.int64) for tg in xs_unique_tags}
    # Family grouping: strip trailing form suffix (:A/:B/:py/:prose/:py_nocmt etc.) -> first 2 colon fields or cell prefix
    xs_fam_map: dict[str, list[int]] = {}
    for i, tg in enumerate(xs_tags):
        parts = tg.split(":")
        fam = ":".join(parts[:2]) if len(parts) >= 2 else tg
        xs_fam_map.setdefault(fam, []).append(i)
    xs_fam_idxs = {fk: np.asarray(ix, dtype=np.int64) for fk, ix in sorted(xs_fam_map.items())}
    del records, raw_prompts, v_items

    # ==== PHASE 1: Load Gemma-4-E2B-it, cache L0..14 prefixes ONCE, run Part 1 screening ====
    print(f"[PHASE 1] Loading google/gemma-4-E2B-it@{REV_E2B_IT[:12]} (TF32=False, eager)...", flush=True)
    model, lm, _layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    del p
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "eager")
    assert torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cudnn.allow_tf32 is False
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    sc_val = float(softcap)
    assert abs(sc_val - 30.0) < 1e-6
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, UNION6_LAYERS)

    t_c0 = time.time()
    print("[PHASE 1a] Caching L0..14 single-token prefixes for 4,000 eval items + 1,120 X_struct items...", flush=True)
    c15_eval = tb_mod.cache_single_token_prefix(lm, all_eval_ids, START_LAYER, dev, batch_size=64)
    c15_x = tb_mod.cache_single_token_prefix(lm, xs_ids, START_LAYER, dev, batch_size=64)
    print(f"  [PREFIX CACHE READY] 5,120 items cached in {time.time() - t_c0:.1f} s", flush=True)

    # Gate 1: exact eager single-token replay vs eager full-model forward on 32 mixed items
    gate_idxs = list(range(16)) + list(range(1760, 1776))
    gate_seqs = [all_eval_ids[i] for i in gate_idxs]
    gate_parity: dict[str, Any] = {}
    for g_label, g_dq in (("UNTOUCHED", None), ("W3@1000_s101", deltas_f32["W3@1000"][101])):
        if g_dq is not None:
            ix_mod.apply_dq_dict_exact(lm, orig_snap, g_dq)
        else:
            old_s2.restore_q_weights_any_hd(lm, orig_snap)
        inp_g, att_g = gp_mod.make_padded_batch(gate_seqs, PAD_ID, dev)
        lp_g = torch.tensor([len(s) - 1 for s in gate_seqs], dtype=torch.long, device=dev)
        with torch.inference_mode():
            hs_full = lm(input_ids=inp_g, attention_mask=att_g, use_cache=False).last_hidden_state[
                torch.arange(len(gate_seqs), device=dev), lp_g, :
            ]
            hs_rep = tb_mod.replay_single_token_batch(lm, c15_eval, gate_idxs, dev)
            lg_full = gp_mod.apply_softcap(F.linear(hs_full.to(W_lm.dtype), W_lm).float(), sc_val)
            lg_rep = gp_mod.apply_softcap(F.linear(hs_rep.to(W_lm.dtype), W_lm).float(), sc_val)
        max_diff = float((lg_full - lg_rep).abs().max().item())
        h_rel_l2 = float(((hs_full - hs_rep).float().norm() / hs_full.float().norm().clamp_min(1e-12)).item())
        t1_agree = float((lg_full.argmax(dim=-1) == lg_rep.argmax(dim=-1)).float().mean().item())
        # Across 20 bf16 layers (L15..34), M=B*L GEMM vs M=B single-token GEMM introduces ~0.01-0.025 rel_l2 (1-2 bf16 ULPs)
        assert h_rel_l2 <= 0.04 and t1_agree >= 0.90, (g_label, h_rel_l2, max_diff, t1_agree)
        gate_parity[g_label] = {
            "n": len(gate_seqs),
            "h34_rel_l2": round(h_rel_l2, 6),
            "max_abs_logit_diff": round(max_diff, 6),
            "top1_agree": t1_agree,
        }
        del inp_g, att_g, lp_g, hs_full, hs_rep, lg_full, lg_rep
    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    print(f"  [GATE 1 OK] eager L15-tail vs full-model: {gate_parity}", flush=True)
    del all_eval_ids, xs_ids, gate_seqs

    # Evaluate UNTOUCHED + Gate 2 (ZERO_CONTROL)
    unt_eval = eval_cached_single_token_next_tok(lm, W_lm, sc_val, c15_eval, d10_tids, dev, batch_size=128)
    ix_mod.apply_dq_dict_exact(lm, orig_snap, {})
    assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, [])["untargeted_q_o_and_donor_k_exact_match"] is True
    zc_eval = eval_cached_single_token_next_tok(lm, W_lm, sc_val, c15_eval, d10_tids, dev, batch_size=128)
    assert np.array_equal(unt_eval["top1"], zc_eval["top1"])
    assert float(np.max(np.abs(unt_eval["d10_mass"] - zc_eval["d10_mass"]))) == 0.0
    del zc_eval
    print("  [GATE 2 OK] ZERO_CONTROL exact 0.0 diff & 100% top-1 match", flush=True)

    # Helper to evaluate one 3-seed config map
    def _eval_3seed_dq(dq_by_seed: dict[int, dict[tuple[int, int], Any]]) -> dict[int, dict[str, np.ndarray]]:
        res: dict[int, dict[str, np.ndarray]] = {}
        for s in SEEDS_3:
            active_h = sorted(dq_by_seed[s].keys())
            ix_mod.apply_dq_dict_exact(lm, orig_snap, dq_by_seed[s])
            assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, active_h)[
                "untargeted_q_o_and_donor_k_exact_match"
            ] is True
            res[s] = eval_cached_single_token_next_tok(lm, W_lm, sc_val, c15_eval, d10_tids, dev, batch_size=128)
            old_s2.restore_q_weights_any_hd(lm, orig_snap)
        return res

    rng_sy_p = np.random.default_rng(SEED_W3D_BOOT_SYNTH)
    rng_sy_c = np.random.default_rng(SEED_W3D_BOOT_SYNTH + 1000)
    rng_v_p = np.random.default_rng(SEED_W3D_BOOT_V_POOL)
    rng_v_c = np.random.default_rng(SEED_W3D_BOOT_V_CLUST)

    # Full baselines for W3@500, W3@1000, W3S@500, W3S@1000, W2@500, W2@1000
    t_p1 = time.time()
    print("[PHASE 1b] Scoring full baselines (W3, W3S, W2 at steps 500 & 1,000) + Gate 3 parity...", flush=True)
    base_builds = ("W3@500", "W3@1000", "W3S@500", "W3S@1000", "W2@500", "W2@1000")
    full_evals: dict[str, dict[int, dict[str, np.ndarray]]] = {}
    full_summaries: dict[str, Any] = {}
    for b in base_builds:
        full_evals[b] = _eval_3seed_dq(deltas_f32[b])
        full_summaries[b] = _summarize_config_metrics(
            full_evals[b], full_evals[b], unt_eval, synth_meta, v_meta, d10_set, rng_sy_p, rng_sy_c, rng_v_p, rng_v_c
        )
        sm = full_summaries[b]
        print(
            f"  [FULL {b:8s}] WEAK8={sm['synth']['WEAK_8_pooled_1280']['acc']:.4f} "
            f"tbl2={sm['synth']['table_rows_2_pooled_320']['acc']:.4f} "
            f"scV1={sm['synth']['scope_V1:py_nocmt']['acc']:.4f} "
            f"acB={sm['synth']['c2:alias_chain:B']['acc']:.4f} "
            f"T12p={sm['item_v']['primary']['V:T1_T2_pooled']['acc_top1']:.4f} "
            f"T12r={sm['item_v']['raw']['V:T1_T2_pooled']['acc_top1']:.4f} "
            f"S3p={sm['item_v']['primary']['V:S3_scope_return']['acc_top1']:.4f} "
            f"S3r={sm['item_v']['raw']['V:S3_scope_return']['acc_top1']:.4f}",
            flush=True,
        )

    # Gate 3: Cross-check eager single-token baselines vs committed sdpa full-model reports & preds_*.npy
    ck = _ck_root()
    gate3_parity: dict[str, Any] = {}
    for b, rep_obj, st_key, pred_fmt in (
        ("W3@500", w3_rep, "step_500_eval", "gemma4_e2b_it_item_w3_bigchat/preds_UNION6_VARIED_W3_s{s}_step500_pri.npy"),
        ("W3@1000", w3_rep, "step_1000_eval", "gemma4_e2b_it_item_w3_bigchat/preds_UNION6_VARIED_W3_s{s}_pri.npy"),
        ("W3S@1000", w3s_rep, "step_1000_eval", "gemma4_e2b_it_item_w3s_small_dolly64/preds_UNION6_VARIED_W3S_s{s}_pri.npy"),
        ("W2@1000", w2_rep, "step_1000_eval", "gemma4_e2b_it_item_w2_1000steps/preds_UNION6_VARIED_W2_s{s}_pri.npy"),
    ):
        ref_e = rep_obj[st_key]
        obs_sm = full_summaries[b]
        ref_w8 = float(ref_e["weak8_primary_unrounded"])
        obs_w8 = float(obs_sm["synth"]["WEAK_8_pooled_1280"]["acc_unrounded"])
        ref_acb = float(ref_e["paired_synth_vs_untouched"]["c2:alias_chain:B"]["edit_mean_unrounded"])
        obs_acb = float(obs_sm["synth"]["c2:alias_chain:B"]["acc_unrounded"])
        ref_t12p = float(ref_e["item_v_paired"]["primary"]["V:T1_T2_pooled"]["hits_of_3n"]) / 960.0
        obs_t12p = float(obs_sm["item_v"]["primary"]["V:T1_T2_pooled"]["acc_top1_unrounded"])
        ref_s3r = float(ref_e["item_v_paired"]["raw"]["V:S3_scope_return"]["hits_of_3n"]) / 480.0
        obs_s3r = float(obs_sm["item_v"]["raw"]["V:S3_scope_return"]["acc_top1_unrounded"])
        # Exact per-item top-1 match vs saved sdpa preds_*_pri.npy across all 1,760 synth items
        orig_ix = synth_meta["orig_idxs"]
        ag_seeds = []
        for s in SEEDS_3:
            p_arr = np.load(ck / pred_fmt.format(s=s))
            ag = float((full_evals[b][s]["top1"][:1760] == p_arr[orig_ix]).mean())
            ag_seeds.append(round(ag, 6))
        max_cell_diff = max(abs(obs_w8 - ref_w8), abs(obs_acb - ref_acb), abs(obs_t12p - ref_t12p), abs(obs_s3r - ref_s3r))
        assert max_cell_diff <= 0.015 and min(ag_seeds) >= 0.985, (b, max_cell_diff, ag_seeds)
        gate3_parity[b] = {
            "synth_1760_top1_agree_vs_saved_sdpa_seeds": ag_seeds,
            "abs_diff_weak8": round(abs(obs_w8 - ref_w8), 6),
            "abs_diff_alias_chain_B": round(abs(obs_acb - ref_acb), 6),
            "abs_diff_T1T2_pri": round(abs(obs_t12p - ref_t12p), 6),
            "abs_diff_S3_raw": round(abs(obs_s3r - ref_s3r), 6),
            "max_headline_abs_diff": round(max_cell_diff, 6),
        }
    print(f"  [GATE 3 OK] eager-replay vs committed sdpa parity: { {k: v['max_headline_abs_diff'] for k, v in gate3_parity.items()} }", flush=True)

    # Part 1A: Single-head zeroing on W3@500 and W3@1000
    print("[PHASE 1c] Part 1A: Single-head zeroing (6 heads) on W3@500 and W3@1000...", flush=True)
    part1a_single: dict[str, dict[str, Any]] = {"W3@500": {}, "W3@1000": {}}
    for b in ("W3@500", "W3@1000"):
        for lh in UNION6:
            ht = _head_tag(lh)
            dq_mod_s: dict[int, dict[tuple[int, int], Any]] = {}
            rem_l2s, drp_l2s = [], []
            for s in SEEDS_3:
                zm, rl, dl = make_zeroed_dq(deltas_f32[b][s], (lh,))
                dq_mod_s[s] = zm
                rem_l2s.append(rl)
                drp_l2s.append(dl)
            ev = _eval_3seed_dq(dq_mod_s)
            sm = _summarize_config_metrics(ev, full_evals[b], unt_eval, synth_meta, v_meta, d10_set, rng_sy_p, rng_sy_c, rng_v_p, rng_v_c)
            sm["norm_meta"] = {
                "dropped_heads": [ht],
                "rem_l2_mean": round(float(np.mean(rem_l2s)), 6),
                "dropped_l2_mean": round(float(np.mean(drp_l2s)), 6),
            }
            part1a_single[b][f"ZERO_{ht}"] = sm
            print(
                f"  [1A {b:7s} ZERO_{ht:5s}] WEAK8={sm['synth']['WEAK_8_pooled_1280']['acc']:.4f} "
                f"scV1={sm['synth']['scope_V1:py_nocmt']['acc']:.4f} "
                f"acB={sm['synth']['c2:alias_chain:B']['acc']:.4f} "
                f"T12p={sm['item_v']['primary']['V:T1_T2_pooled']['acc_top1']:.4f} "
                f"S3p={sm['item_v']['primary']['V:S3_scope_return']['acc_top1']:.4f} "
                f"S3r={sm['item_v']['raw']['V:S3_scope_return']['acc_top1']:.4f}",
                flush=True,
            )

    # Part 1B: Targeted pairwise & triple removals on W3@500 and W3@1000
    print("[PHASE 1d] Part 1B: Targeted pairwise & triple removals on W3@500 and W3@1000...", flush=True)
    part1b_multi: dict[str, dict[str, Any]] = {"W3@500": {}, "W3@1000": {}}
    for b in ("W3@500", "W3@1000"):
        for sub_name, sub_heads in PAIR_TRIPLE_SUBSETS:
            dq_mod_s = {}
            rem_l2s, drp_l2s = [], []
            for s in SEEDS_3:
                zm, rl, dl = make_zeroed_dq(deltas_f32[b][s], sub_heads)
                dq_mod_s[s] = zm
                rem_l2s.append(rl)
                drp_l2s.append(dl)
            ev = _eval_3seed_dq(dq_mod_s)
            sm = _summarize_config_metrics(ev, full_evals[b], unt_eval, synth_meta, v_meta, d10_set, rng_sy_p, rng_sy_c, rng_v_p, rng_v_c)
            sm["norm_meta"] = {
                "dropped_heads": [_head_tag(lh) for lh in sub_heads],
                "rem_l2_mean": round(float(np.mean(rem_l2s)), 6),
                "dropped_l2_mean": round(float(np.mean(drp_l2s)), 6),
            }
            part1b_multi[b][f"ZERO_{sub_name}"] = sm
            print(
                f"  [1B {b:7s} ZERO_{sub_name:17s}] WEAK8={sm['synth']['WEAK_8_pooled_1280']['acc']:.4f} "
                f"scV1={sm['synth']['scope_V1:py_nocmt']['acc']:.4f} "
                f"acB={sm['synth']['c2:alias_chain:B']['acc']:.4f} "
                f"T12p={sm['item_v']['primary']['V:T1_T2_pooled']['acc_top1']:.4f} "
                f"S3p={sm['item_v']['primary']['V:S3_scope_return']['acc_top1']:.4f} "
                f"S3r={sm['item_v']['raw']['V:S3_scope_return']['acc_top1']:.4f}",
                flush=True,
            )

    # Part 1C: Step-500->1,000 Increment Isolation (FREEZE500_<subset> on W3@1000)
    print("[PHASE 1e] Part 1C: FREEZE500 increment isolation on W3@1000...", flush=True)
    part1c_freeze: dict[str, Any] = {}
    freeze_specs: list[tuple[str, tuple[tuple[int, int], ...]]] = [(_head_tag(lh), (lh,)) for lh in UNION6] + list(
        FREEZE500_MULTI_SUBSETS
    )
    for sub_name, sub_heads in freeze_specs:
        dq_mod_s = {}
        inc_l2s = []
        for s in SEEDS_3:
            fm_dq, il2 = make_freeze500_dq(deltas_f32["W3@1000"][s], deltas_f32["W3@500"][s], sub_heads)
            dq_mod_s[s] = fm_dq
            inc_l2s.append(il2)
        ev = _eval_3seed_dq(dq_mod_s)
        sm = _summarize_config_metrics(ev, full_evals["W3@1000"], unt_eval, synth_meta, v_meta, d10_set, rng_sy_p, rng_sy_c, rng_v_p, rng_v_c)
        sm["norm_meta"] = {
            "frozen_at_500_heads": [_head_tag(lh) for lh in sub_heads],
            "reverted_increment_l2_mean": round(float(np.mean(inc_l2s)), 6),
        }
        part1c_freeze[f"FREEZE500_{sub_name}"] = sm
        print(
            f"  [1C FREEZE500_{sub_name:17s}] WEAK8={sm['synth']['WEAK_8_pooled_1280']['acc']:.4f} "
            f"scV1={sm['synth']['scope_V1:py_nocmt']['acc']:.4f} "
            f"acB={sm['synth']['c2:alias_chain:B']['acc']:.4f} "
            f"T12p={sm['item_v']['primary']['V:T1_T2_pooled']['acc_top1']:.4f} "
            f"S3p={sm['item_v']['primary']['V:S3_scope_return']['acc_top1']:.4f} "
            f"S3r={sm['item_v']['raw']['V:S3_scope_return']['acc_top1']:.4f}",
            flush=True,
        )

    # Part 1D: Cross-build confirmation on W3S@1000 and W2@1000
    print("[PHASE 1f] Part 1D: Cross-build confirmation on W3S@1000 and W2@1000...", flush=True)
    part1d_cross: dict[str, dict[str, Any]] = {"W3S@1000": {}, "W2@1000": {}}
    for b in ("W3S@1000", "W2@1000"):
        for sub_name, sub_heads in CROSS_BUILD_SUBSETS:
            dq_mod_s = {}
            for s in SEEDS_3:
                zm, _, _ = make_zeroed_dq(deltas_f32[b][s], sub_heads)
                dq_mod_s[s] = zm
            ev = _eval_3seed_dq(dq_mod_s)
            sm = _summarize_config_metrics(ev, full_evals[b], unt_eval, synth_meta, v_meta, d10_set, rng_sy_p, rng_sy_c, rng_v_p, rng_v_c)
            part1d_cross[b][f"ZERO_{sub_name}"] = sm
            print(
                f"  [1D {b:8s} ZERO_{sub_name:11s}] WEAK8={sm['synth']['WEAK_8_pooled_1280']['acc']:.4f} "
                f"acB={sm['synth']['c2:alias_chain:B']['acc']:.4f} "
                f"T12p={sm['item_v']['primary']['V:T1_T2_pooled']['acc_top1']:.4f} "
                f"S3p={sm['item_v']['primary']['V:S3_scope_return']['acc_top1']:.4f} "
                f"S3r={sm['item_v']['raw']['V:S3_scope_return']['acc_top1']:.4f}",
                flush=True,
            )

    # Part 1E: L27H7 SVD rank-1/2/4 test on W3@1000 (answers mouse-track open question)
    print("[PHASE 1g] Part 1E: L27H7 SVD rank-1/2/4 test on W3@1000...", flush=True)
    part1e_svd: dict[str, Any] = {}
    for cfg_name, svd_mode, r in SVD_L27H7_CONFIGS:
        dq_mod_s = {}
        svd_metas: dict[str, Any] = {}
        for s in SEEDS_3:
            dm, meta = make_svd_modified_head_dq(deltas_f32["W3@1000"][s], deltas_f32["W3@500"][s], (27, 7), svd_mode, r)
            dq_mod_s[s] = dm
            svd_metas[f"s{s}"] = meta
        ev = _eval_3seed_dq(dq_mod_s)
        sm = _summarize_config_metrics(ev, full_evals["W3@1000"], unt_eval, synth_meta, v_meta, d10_set, rng_sy_p, rng_sy_c, rng_v_p, rng_v_c)
        sm["svd_meta"] = svd_metas
        part1e_svd[cfg_name] = sm
        print(
            f"  [1E {cfg_name:20s}] WEAK8={sm['synth']['WEAK_8_pooled_1280']['acc']:.4f} "
            f"scV1={sm['synth']['scope_V1:py_nocmt']['acc']:.4f} "
            f"acB={sm['synth']['c2:alias_chain:B']['acc']:.4f} "
            f"T12p={sm['item_v']['primary']['V:T1_T2_pooled']['acc_top1']:.4f} "
            f"S3p={sm['item_v']['primary']['V:S3_scope_return']['acc_top1']:.4f} "
            f"S3r={sm['item_v']['raw']['V:S3_scope_return']['acc_top1']:.4f}",
            flush=True,
        )

    part1_elapsed = time.time() - t_p1
    print(f"  [PHASE 1 DONE] {part1_elapsed:.1f} s", flush=True)
    del c15_eval, full_evals, unt_eval

    # ==== PHASE 2: Exact IEEE fp32 L15..34 tail -> True fp32 X_struct KL (1,120 items, 14 cells) ====
    t_p2 = time.time()
    print("[PHASE 2] Building IEEE fp32 L15..34 tail (TF32=False) for True fp32 X_struct KL...", flush=True)
    W_f32_cpu = W_lm.detach().float().cpu().clone()
    n_layers = int(lm.config.num_hidden_layers)
    for li in range(START_LAYER):
        lm.layers[li].to("cpu")
    lm.embed_tokens.to("cpu")
    if hasattr(lm, "embed_tokens_per_layer"):
        lm.embed_tokens_per_layer.to("cpu")
    if hasattr(lm, "per_layer_model_projection"):
        lm.per_layer_model_projection.to("cpu")
    if hasattr(lm, "per_layer_projection_norm"):
        lm.per_layer_projection_norm.to("cpu")
    del orig_snap, W_lm, lm_head, _layers, _norm, model
    gc.collect()
    torch.cuda.empty_cache()

    f32_list = []
    for li in range(START_LAYER, n_layers):
        f32_list.append(copy.deepcopy(lm.layers[li]).to(dtype=torch.float32, device=dev))
        lm.layers[li].to("cpu")
    layers_f32 = torch.nn.ModuleList(f32_list)
    del f32_list
    norm_f32 = copy.deepcopy(lm.norm).to(dtype=torch.float32, device=dev)
    lm.norm.to("cpu")
    for p in layers_f32.parameters():
        p.requires_grad_(False)
    for p in norm_f32.parameters():
        p.requires_grad_(False)
    layers_f32.eval()
    norm_f32.eval()
    W_f32 = W_f32_cpu.to(dev)
    del W_f32_cpu
    orig_q_f32 = {
        li: layers_f32[li - START_LAYER].self_attn.q_proj.weight.detach().cpu().clone() for li in UNION6_LAYERS
    }
    assert torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cudnn.allow_tf32 is False

    # Replay all 1,120 X_struct items through IEEE fp32 L15..34 tail
    xs_order = sorted(range(int(c15_x["n"])), key=lambda i: int(c15_x["t_pos"][i].item()))

    def _replay_xstruct_h_f32() -> Any:
        n_x = int(c15_x["n"])
        h_out = torch.empty((n_x, int(lm.config.hidden_size)), dtype=torch.float32)
        for st in range(0, n_x, 64):
            b_idx = xs_order[st : st + 64]
            hb, _ = kd_mod.replay_single_token_fp32_tail(layers_f32, norm_f32, lm, c15_x, b_idx, START_LAYER, dev, None)
            for j, oi in enumerate(b_idx):
                h_out[oi] = hb[j]
            del hb
        return h_out

    h0_x_f32 = _replay_xstruct_h_f32()
    # Gate 4: exact zero-control KL == 0.0 on IEEE fp32 X_struct tail
    sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, START_LAYER, {}, 0.0, dev)
    assert sd0_mod.verify_fp32_untargeted_exact(layers_f32, orig_q_f32, START_LAYER, ()) is True
    hz_x_f32 = _replay_xstruct_h_f32()
    kl_z_x, arg_z_x = fp32_per_item_kl_from_hidden(h0_x_f32, hz_x_f32, W_f32, sc_val, chunk=64)
    assert float(np.max(np.abs(kl_z_x))) <= 1e-15 and arg_z_x == 1.0
    del hz_x_f32, kl_z_x
    print("  [GATE 4 OK] IEEE fp32 X_struct zero-control KL = 0.000e+00, argmax_match = 1.0000", flush=True)

    # Pull committed step-0 R0_part_xstruct K-FAC references from W3S & KD reports
    ouf = w3s_rep["companion_2_per_pool_penalties_and_2x2_chat"]["own_unmixed_factors"]
    kd_r0x = kd_rep["rungs"]["R0_part_xstruct"]["builds"]
    step0_r0_xstruct_ref: dict[str, list[float]] = {
        "U6B@500": [float(x) for x in kd_r0x["U6B@500"]["seeds"]],
        "W@500": [float(x) for x in kd_r0x["W@500"]["seeds"]],
        "W2@500": [float(x) for x in kd_r0x["W2@500"]["seeds"]],
        "W2@1000": [float(x) for x in kd_r0x["W2@1000"]["seeds"]],
        "W3@500": [float(x) for x in ouf["W3"]["step_500"]["xstruct_only"]["seeds"]],
        "W3@1000": [float(x) for x in ouf["W3"]["step_1000"]["xstruct_only"]["seeds"]],
        "W3S@500": [float(x) for x in ouf["W3S"]["step_500"]["xstruct_only"]["seeds"]],
        "W3S@1000": [float(x) for x in ouf["W3S"]["step_1000"]["xstruct_only"]["seeds"]],
    }

    def _eval_xstruct_true_kl(dq_map: dict[tuple[int, int], Any]) -> tuple[np.ndarray, float]:
        active = tuple(sorted(dq_map.keys()))
        sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, START_LAYER, dq_map, 1.0, dev)
        assert sd0_mod.verify_fp32_untargeted_exact(layers_f32, orig_q_f32, START_LAYER, active) is True
        ht = _replay_xstruct_h_f32()
        sd0_mod.apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, START_LAYER, {}, 0.0, dev)
        assert sd0_mod.verify_fp32_untargeted_exact(layers_f32, orig_q_f32, START_LAYER, ()) is True
        kls, argm = fp32_per_item_kl_from_hidden(h0_x_f32, ht, W_f32, sc_val, chunk=64)
        del ht
        return kls, argm

    xs_kl_by_build: dict[str, list[np.ndarray]] = {}
    xs_summary_by_build: dict[str, Any] = {}
    for b in BUILDS_ALL_8:
        kls_s: list[np.ndarray] = []
        argms: list[float] = []
        for s in SEEDS_3:
            kls, am = _eval_xstruct_true_kl(deltas_f32[b][s])
            kls_s.append(kls)
            argms.append(am)
        xs_kl_by_build[b] = kls_s
        seed_means = [float(k.mean()) for k in kls_s]
        mean_kl = float(np.mean(seed_means))
        r0_seeds = step0_r0_xstruct_ref[b]
        r0_mean = float(np.mean(r0_seeds))
        per_cell = {
            tg: float(f"{float(np.mean([k[ix].mean() for k in kls_s])):.8e}")
            for tg, ix in xs_tag_idxs.items()
        }
        per_fam = {
            fk: float(f"{float(np.mean([k[ix].mean() for k in kls_s])):.8e}")
            for fk, ix in xs_fam_idxs.items()
        }
        xs_summary_by_build[b] = {
            "mean_kl": float(f"{mean_kl:.8e}"),
            "mean_kl_unrounded": mean_kl,
            "seeds_kl": [float(f"{x:.8e}") for x in seed_means],
            "argmax_match_mean": round(float(np.mean(argms)), 6),
            "argmax_match_seeds": [round(x, 6) for x in argms],
            "step0_R0_kfac_xstruct_mean": float(f"{r0_mean:.8e}"),
            "step0_R0_kfac_xstruct_seeds": [float(f"{x:.8e}") for x in r0_seeds],
            "true_kl_over_step0_kfac_mean_ratio": round(mean_kl / r0_mean, 4) if r0_mean > 0.0 else None,
            "true_kl_over_step0_kfac_seed_ratios": [round(seed_means[i] / r0_seeds[i], 4) for i in range(3)],
            "per_family_kl": per_fam,
            "per_cell_14_kl": per_cell,
        }
        print(
            f"  [X_STRUCT FP32 {b:8s}] true_KL={mean_kl:.4e} | R0_kfac={r0_mean:.4e} | "
            f"true/R0={mean_kl / r0_mean:.2f}x | argmax={float(np.mean(argms)):.4f}",
            flush=True,
        )

    rng_xs = np.random.default_rng(SEED_W3D_BOOT_XSTRUCT_KL)
    xs_step1000_vs_step500: dict[str, Any] = {}
    for fam_b in ("W3", "W3S", "W2"):
        xs_step1000_vs_step500[f"{fam_b}@1000_vs_{fam_b}@500"] = paired_item_kl_bootstrap(
            xs_kl_by_build[f"{fam_b}@500"], xs_kl_by_build[f"{fam_b}@1000"], rng_xs
        )
    xs_step1000_vs_step500["W3@1000_vs_W@500"] = paired_item_kl_bootstrap(
        xs_kl_by_build["W@500"], xs_kl_by_build["W3@1000"], rng_xs
    )

    # Per-head true fp32 X_struct KL on W3@1000 (6 single heads + L27H7+L29H1)
    print("[PHASE 2b] Per-head true fp32 X_struct KL on W3@1000...", flush=True)
    xs_w3_1000_ablation: dict[str, Any] = {}
    w3_1000_mean_xs = xs_summary_by_build["W3@1000"]["mean_kl_unrounded"]
    abl_xs_specs: list[tuple[str, tuple[tuple[int, int], ...]]] = [(_head_tag(lh), (lh,)) for lh in UNION6] + [
        ("L27H7+L29H1", ((27, 7), (29, 1)))
    ]
    for sub_name, sub_heads in abl_xs_specs:
        kls_s = []
        argms = []
        for s in SEEDS_3:
            zm, _, _ = make_zeroed_dq(deltas_f32["W3@1000"][s], sub_heads)
            kls, am = _eval_xstruct_true_kl(zm)
            kls_s.append(kls)
            argms.append(am)
        m_kl = float(np.mean([float(k.mean()) for k in kls_s]))
        xs_w3_1000_ablation[f"ZERO_{sub_name}"] = {
            "mean_kl": float(f"{m_kl:.8e}"),
            "ratio_vs_W3_1000_full": round(m_kl / w3_1000_mean_xs, 4) if w3_1000_mean_xs > 0.0 else None,
            "argmax_match_mean": round(float(np.mean(argms)), 6),
            "paired_vs_W3_1000_full": paired_item_kl_bootstrap(xs_kl_by_build["W3@1000"], kls_s, rng_xs),
        }
        print(
            f"  [X_STRUCT W3@1000 ZERO_{sub_name:11s}] true_KL={m_kl:.4e} ({m_kl / w3_1000_mean_xs:.3f}x full)",
            flush=True,
        )

    part2_elapsed = time.time() - t_p2
    print(f"  [PHASE 2 DONE] {part2_elapsed:.1f} s", flush=True)

    # Unload GPU cleanly and verify all 24 upstream delta SHAs remain untouched
    del layers_f32, norm_f32, W_f32, h0_x_f32, c15_x, orig_q_f32, lm
    gc.collect()
    torch.cuda.empty_cache()
    post_vram_mb = round(float(torch.cuda.memory_allocated() / (1024.0 * 1024.0)), 3)

    for b in BUILDS_ALL_8:
        for s in SEEDS_3:
            assert old_s2.sha256_file(dpaths[b][s]) == EXPECTED_DELTA_SHAS[b][s], (b, s)

    # Compact decision summary table (for quick inspection)
    def _row(sm: dict[str, Any]) -> dict[str, Any]:
        ac_p = sm["alias_chain_7class"]["c2:alias_chain:B"]["pooled"]
        return {
            "WEAK8": sm["synth"]["WEAK_8_pooled_1280"]["acc"],
            "tbl2": sm["synth"]["table_rows_2_pooled_320"]["acc"],
            "scope_V1": sm["synth"]["scope_V1:py_nocmt"]["acc"],
            "alias_chain_B": sm["synth"]["c2:alias_chain:B"]["acc"],
            "acB_c3_frac_all": round(float(ac_p["frac_of_all"]["c3_prior_literal_intermediate_name_first_lit"]), 4),
            "acB_c3_frac_wrong": round(float(ac_p["frac_of_wrong"].get("c3_prior_literal_intermediate_name_first_lit", 0.0)), 4),
            "acB_c4_frac_all": round(float(ac_p["frac_of_all"]["c4_offchain_last_literal"]), 4),
            "alias_chain_A": sm["synth"]["c2:alias_chain:A"]["acc"],
            "fab_B": sm["synth"]["c2:func_arg_binding:B"]["acc"],
            "T1T2_pri": sm["item_v"]["primary"]["V:T1_T2_pooled"]["acc_top1"],
            "T1T2_raw": sm["item_v"]["raw"]["V:T1_T2_pooled"]["acc_top1"],
            "S3_pri": sm["item_v"]["primary"]["V:S3_scope_return"]["acc_top1"],
            "S3_raw": sm["item_v"]["raw"]["V:S3_scope_return"]["acc_top1"],
            "S2_global_pri": sm["item_v"]["primary"]["V:S2_global"]["acc_top1"],
            "S2_noglobal_pri": sm["item_v"]["primary"]["V:S2_no_global"]["acc_top1"],
        }

    decision_table = {
        "full_baselines": {b: _row(full_summaries[b]) for b in base_builds},
        "W3_1000_single_zero": {k: _row(v) for k, v in part1a_single["W3@1000"].items()},
        "W3_500_single_zero": {k: _row(v) for k, v in part1a_single["W3@500"].items()},
        "W3_1000_pair_triple_zero": {k: _row(v) for k, v in part1b_multi["W3@1000"].items()},
        "W3_500_pair_triple_zero": {k: _row(v) for k, v in part1b_multi["W3@500"].items()},
        "W3_1000_freeze500": {k: _row(v) for k, v in part1c_freeze.items()},
        "W3S_1000_cross": {k: _row(v) for k, v in part1d_cross["W3S@1000"].items()},
        "W2_1000_cross": {k: _row(v) for k, v in part1d_cross["W2@1000"].items()},
        "W3_1000_L27H7_svd": {k: _row(v) for k, v in part1e_svd.items()},
    }

    report = {
        "status": "COMPLETED_OK",
        "schema_version": "item_w3d_frozen_diag_v1",
        "experiment": "item_w3d_frozen_w3_head_ablation_and_xstruct_kl_diag",
        "authority_ref": "Author go-ahead 2026-12-09 13:25 PT (Step 1 + Step 2 frozen diagnostic -> PAUSE)",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "framing_disclaimer": FRAMING_DISCLAIMER,
        "open_book_disclaimer": "Exploratory open-book diagnostic only; 0 paper/ diffs; 0 training.",
        "zero_text_stored": True,
        "q_row_only_deltas_asserted": True,
        "all_24_upstream_deltas_verified_post_run": True,
        "allow_tf32": False,
        "gpu_power_cap_watts_verified": pwr_cap_w,
        "ci_zero_eps_standing_rule": CI_ZERO_EPS,
        "seeds": {
            "model_seeds": list(SEEDS_3),
            "boot_synth": SEED_W3D_BOOT_SYNTH,
            "boot_v_pool": SEED_W3D_BOOT_V_POOL,
            "boot_v_clust": SEED_W3D_BOOT_V_CLUST,
            "boot_xstruct_kl": SEED_W3D_BOOT_XSTRUCT_KL,
            "n_boot": N_BOOT,
        },
        "upstream_report_shas": {
            "item_w3": EXPECTED_W3_REP_SHA,
            "item_w3s": EXPECTED_W3S_REP_SHA,
            "item_w2": EXPECTED_W2_REP_SHA,
            "item_kd": EXPECTED_KD_REP_SHA,
        },
        "upstream_delta_shas_verified": EXPECTED_DELTA_SHAS,
        "delta_norms": delta_norms,
        "w3_per_head_spectral_anatomy": w3_spectral_anatomy,
        "parity_gates": {
            "gate1_eager_l15_tail_vs_full_model": gate_parity,
            "gate2_zero_control_exact_zero": True,
            "gate3_eager_replay_vs_committed_sdpa": gate3_parity,
            "gate4_fp32_xstruct_zero_control_exact_zero": True,
        },
        "decision_table_compact": decision_table,
        "part1_full_baselines": full_summaries,
        "part1a_single_head_zero": part1a_single,
        "part1b_pair_triple_zero": part1b_multi,
        "part1c_freeze500_increment_isolation": part1c_freeze,
        "part1d_cross_build_confirmation": part1d_cross,
        "part1e_l27h7_svd_spectral_ablation": part1e_svd,
        "part2_true_fp32_xstruct_kl": {
            "n_items": 1120,
            "n_cells": 14,
            "n_families": len(xs_fam_idxs),
            "xstruct_ids_sha256": iw_mod.EXPECTED_XSTRUCT_FULL_SHA,
            "builds": xs_summary_by_build,
            "paired_step1000_vs_step500": xs_step1000_vs_step500,
            "w3_1000_per_head_ablation": xs_w3_1000_ablation,
        },
        "post_unload_vram_mb": post_vram_mb,
        "part1_elapsed_sec": round(part1_elapsed, 2),
        "part2_elapsed_sec": round(part2_elapsed, 2),
        "elapsed_sec": round(time.time() - t0, 2),
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }

    txt = json.dumps(report, indent=2)
    _assert_no_privacy_leak(txt, "final_report_json")
    rep_path.write_text(txt + "\n", encoding="utf-8")
    rep_sha = old_s2.sha256_file(rep_path)
    print(
        f"\n[ITEM W3D DONE] report={rep_path.name} ({len(txt)} B, sha={rep_sha[:12]}) | "
        f"part1={part1_elapsed:.1f}s | part2={part2_elapsed:.1f}s | total={report['elapsed_sec']:.1f}s | "
        f"post_vram={post_vram_mb} MB",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Item W3D: Frozen W3 head/pairwise/SVD + true fp32 X_struct KL diagnostic.")
    ap.add_argument("--mode", choices=["self_test", "run"], default="self_test")
    ap.add_argument("--report-path", default="")
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
