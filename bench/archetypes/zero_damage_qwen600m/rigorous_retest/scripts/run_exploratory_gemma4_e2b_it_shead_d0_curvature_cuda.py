#!/usr/bin/env python3
"""Test D — D0 Curvature Audit Repeat on S_HEAD_ARM Deltas (fp32 tail primary line test).

Implements AUTHOR'S NOTE 2026-12-07 17:50 PT, 19:20 PT (Queue B), and 19:52 PT (Queue A part 2):
  - Forward/backward ONLY, ZERO training, ZERO held-out items ever touch GPU.
  - Reuses stored true-Fisher K-FAC from S_HEAD_ARM: shead_kfac_all.pt
    (start_layer=15, layers [15, 21, 24, 29], exact Test C 3,168-pos pool, M=2, seed=20262641).
  - Required deltas (6, step 500):
      * S_HEAD_TOP3 x 3 (s101, s102, s103): (L24H7, L24H3, L15H1) — fp32 tail L15..L34
      * S_HEAD_MED3 x 3 (s101, s102, s103): (L24H1, L29H3, L21H0) — fp32 tail L21..L34
  - Tagged exploratory companions (2, step 100):
      * S_HEAD_TOP3_s101_step100 (fp32 tail L15..L34)
      * S_HEAD_MED3_s101_step100 (fp32 tail L21..L34)
    Plus a start-layer cross-check of S_HEAD_MED3_s101 replayed in fp32 from L15..L34 vs L21..L34.
  - Measurements:
      (a) Noise floor at W_0: rebuild (A_0', G_0') twice at start_layer=15 with fresh draw seeds
          (20262651, 20262652). Assert rel_frob_diff(A_0', A_0) <= 1e-4 across all 4 layers.
      (b) Curvature at W_end: rebuild (A_end, G_end) with Categorical(p_end) draws (seed 20262653)
          at start_layer=15 (matching shead_kfac_all.pt replay path). Assert earliest edited layer
          A parity <= 1e-4 (L15 for TOP3, L21 for MED3) + direct L0..sl h_in == 0.0 parity on
          exact first length-sorted 64-item bucket of X_struct for s101 of each arm.
      (c) PRIMARY valid line test (true fp32 tail, per 19:20 PT & 19:52 PT notes; bf16 line test
          retired as invalid at these KL sizes): W_t = W_0 + t * dW in fp32, t in
          {0.25, 0.50, 0.75, 1.00}, fp32 layers (L15..L34 for TOP3, L21..L34 for MED3) + fp32 norm
          + fp32 W_lm + fp32 softcap (30.0) + fp64 full-vocab KL(p_0 || p_t) accumulation on
          nontest_pool (3,168 pos + wt2/chat/x_struct sub-pools), heldback_chat (512 pos), and
          heldback_wt2_companion (512 pos). Quadratic+quartic fit q(t) = c_2 + c_4 * t^2 decomposes
          KL(1.0) / (0.5 * tr_0) into draw selection x Kronecker gap x finite-step growth.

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
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step0_loop_cuda as s0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_testb_replay_fisher_cuda as tb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testd_d0_curvature_cuda as d0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
MC_SAMPLES = 2
T_GRID = d0_mod.T_GRID
A_PARITY_TOL = d0_mod.A_PARITY_TOL

S_HEAD_TOP3: tuple[tuple[int, int], ...] = ((24, 7), (24, 3), (15, 1))
S_HEAD_MED3: tuple[tuple[int, int], ...] = ((24, 1), (29, 3), (21, 0))
TOUCHED_LAYERS: tuple[int, ...] = (15, 21, 24, 29)

# Disjoint seeds strictly above S_head shuffle control (20262645)
SEED_SH_D0_FLOOR_1 = 20262651
SEED_SH_D0_FLOOR_2 = 20262652
SEED_SH_D0_END = 20262653

EXPECTED_SHEAD_ARM_SHA = "42b6c733352c3986ab0ea44b8b07f2b5de7df1dd891db0e690e70e27ea464375"
EXPECTED_SHEAD_KFAC_SHA = "a6c75a1d7312fe0ecdde421917d2fe5cb561a51662f55c752f81f0ed88536013"
EXPECTED_D0_ORIG_SHA = "13fdb47763b45e2478431cf2e7a4b0696de15aa8d265f77497e2ff377df3535f"
EXPECTED_XSTRUCT_FULL_SHA = d0_mod.EXPECTED_XSTRUCT_FULL_SHA
EXPECTED_WT2_FISH_SHA = d0_mod.EXPECTED_WT2_FISH_SHA
EXPECTED_CHAT_FISH_SHA = d0_mod.EXPECTED_CHAT_FISH_SHA


def default_v4_dir() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock"


def default_report_path() -> Path:
    return default_v4_dir() / "exploratory_gemma4_e2b_it_shead_d0_curvature_report.json"


def default_shead_ckpt_dir() -> Path:
    return Path.home() / "systemone/saved_livesync_ckpts/gemma4_e2b_it_shead_arm"


def apply_scaled_delta_fp32_tail(
    layers_f32: Any,
    orig_q_f32: dict[int, Any],
    base_start_layer: int,
    dq: dict[tuple[int, int], Any],
    scale: float,
    dev: Any,
) -> None:
    """Restore all tracked fp32 q_proj weights, then add scale * dW in fp32 on targeted heads."""
    import torch

    with torch.no_grad():
        for li, orig_w in orig_q_f32.items():
            layers_f32[li - base_start_layer].self_attn.q_proj.weight.copy_(orig_w.to(dev))
        if scale == 0.0:
            return
        by_layer: dict[int, list[tuple[int, Any]]] = {}
        for (li, hi), dw in sorted(dq.items()):
            by_layer.setdefault(li, []).append((hi, dw))
        for li, items in by_layer.items():
            sa = layers_f32[li - base_start_layer].self_attn
            hd = int(sa.head_dim)
            w = orig_q_f32[li].clone()
            for hi, dw in items:
                r0, r1 = hi * hd, (hi + 1) * hd
                assert tuple(dw.shape) == (hd, int(w.shape[1])), (li, hi, dw.shape, hd, w.shape)
                w[r0:r1].add_(dw.detach().to(torch.float32), alpha=float(scale))
            sa.q_proj.weight.copy_(w.to(dev))


def verify_fp32_untargeted_exact(
    layers_f32: Any,
    orig_q_f32: dict[int, Any],
    base_start_layer: int,
    hds: tuple[tuple[int, int], ...],
) -> bool:
    """Assert every untargeted q_proj row across all tracked fp32 layers is bit-identical to W_0."""
    import torch

    tgt = set(hds)
    with torch.no_grad():
        for li, orig_w in orig_q_f32.items():
            sa = layers_f32[li - base_start_layer].self_attn
            hd = int(sa.head_dim)
            cur = sa.q_proj.weight.detach().cpu()
            n_heads = int(cur.shape[0]) // hd
            assert n_heads * hd == int(cur.shape[0]), (li, cur.shape, hd)
            for hi in range(n_heads):
                if (li, hi) not in tgt:
                    r0, r1 = hi * hd, (hi + 1) * hd
                    if not torch.equal(cur[r0:r1], orig_w[r0:r1]):
                        return False
    return True


def decompose_kl_over_kfac(
    kl_by_t: dict[str, float],
    tr0: float,
    rf_mean: float,
) -> dict[str, Any]:
    """Decompose KL(1.0) / (0.5 * tr0) into draw_selection * kron_gap * finite_step_growth.

    Fits q(t) = KL(t) / t^2 ~= c_2 + c_4 * t^2 via OLS on t in {0.25, 0.50, 0.75, 1.00}.
    Exact product identity when c_2 > 0:
      total_ratio = rf_mean * (c_2 / (0.5 * tr0 * rf_mean)) * (q(1.0) / c_2).
    """
    ts = np.array([float(t) for t in T_GRID], dtype=np.float64)
    qs = np.array([float(kl_by_t[f"{t:.2f}"]) / (t * t) for t in T_GRID], dtype=np.float64)
    X = np.column_stack([np.ones_like(ts), ts * ts])
    coef, _, _, _ = np.linalg.lstsq(X, qs, rcond=None)
    c2 = float(coef[0])
    c4 = float(coef[1])
    pred_q = c2 + c4 * (ts * ts)
    ss_res = float(np.sum((qs - pred_q) ** 2))
    ss_tot = float(np.sum((qs - np.mean(qs)) ** 2))
    r2 = (1.0 - ss_res / ss_tot) if ss_tot > 0.0 else 1.0

    pred_stored_1 = 0.5 * tr0
    pred_floor_1 = 0.5 * tr0 * rf_mean
    q1 = float(qs[-1])
    q025 = float(qs[0])
    total_ratio = (q1 / pred_stored_1) if pred_stored_1 > 0.0 else float("nan")
    kron_t025 = (q025 / pred_floor_1) if pred_floor_1 > 0.0 else float("nan")
    growth_vs_025 = (q1 / q025) if q025 > 0.0 else float("nan")
    kron_c2 = (c2 / pred_floor_1) if (pred_floor_1 > 0.0 and c2 > 0.0) else None
    growth_vs_c2 = (q1 / c2) if c2 > 0.0 else None
    prod_chk = (
        rf_mean * kron_c2 * growth_vs_c2
        if (kron_c2 is not None and growth_vs_c2 is not None)
        else None
    )
    return {
        "c2_intercept_kl_over_t2": float(f"{c2:.8e}"),
        "c4_quartic_slope": float(f"{c4:.8e}"),
        "fit_r2": round(r2, 6),
        "total_kl1_over_stored_kfac": round(total_ratio, 6) if math.isfinite(total_ratio) else None,
        "draw_selection_r_floor_mean": round(rf_mean, 6),
        "kron_gap_at_t0_via_c2": round(kron_c2, 6) if kron_c2 is not None else None,
        "finite_step_growth_q1_over_c2": round(growth_vs_c2, 6) if growth_vs_c2 is not None else None,
        "product_check_c2": round(prod_chk, 6) if prod_chk is not None else None,
        "kron_gap_at_t0p25": round(kron_t025, 6) if math.isfinite(kron_t025) else None,
        "finite_step_growth_q1_over_q0p25": round(growth_vs_025, 6) if math.isfinite(growth_vs_025) else None,
    }


def collect_fp32_hidden_suite(
    layers_sub_f32: Any,
    norm_f32: Any,
    lm_ref: Any,
    cc: dict[str, Any],
    sels: dict[str, list[tuple[list[int], list[int]]]],
    start_layer: int,
    dev: Any,
    xs_batch: int = 32,
) -> dict[str, Any]:
    """Replay all 5 non-test/holdback pools in true fp32 through start_layer..34 + final norm."""
    import torch

    def _full(key: str) -> Any:
        parts = []
        for blk, (sb, sp) in zip(cc[key], sels[key]):
            if sb:
                ht = d0_mod.replay_full_seq_fp32_tail(layers_sub_f32, norm_f32, lm_ref, blk, start_layer, dev)
                idx_b = torch.tensor(sb, device=dev, dtype=torch.long)
                idx_p = torch.tensor(sp, device=dev, dtype=torch.long)
                parts.append(ht[idx_b, idx_p].cpu())
                del ht
        return torch.cat(parts, dim=0)

    n_xs = int(cc["xs_full"]["h_in"].shape[0])
    with torch.no_grad():
        h_wf = _full("wt_f")
        h_cf = _full("ch_f")
        h_xs = torch.cat(
            [
                d0_mod.replay_single_tok_fp32_tail(
                    layers_sub_f32, norm_f32, lm_ref, cc["xs_full"],
                    list(range(st, min(n_xs, st + xs_batch))), start_layer, dev,
                ).cpu()
                for st in range(0, n_xs, xs_batch)
            ],
            dim=0,
        )
        h_ch = _full("ch_h")
        h_wh = _full("wt_h")
    return {"wt_f": h_wf, "ch_f": h_cf, "xs_full": h_xs, "ch_h": h_ch, "wt_h": h_wh}


def run_fp32_line_test_for_delta(
    layers_f32: Any,
    orig_q_f32: dict[int, Any],
    base_start_layer: int,
    arm_start_layer: int,
    norm_f32: Any,
    W_f32: Any,
    lm_ref: Any,
    cc: dict[str, Any],
    sels: dict[str, list[tuple[list[int], list[int]]]],
    h0_f32: dict[str, Any],
    dq: dict[tuple[int, int], Any],
    hds: tuple[tuple[int, int], ...],
    tr0: float,
    rf_mean: float,
    sc_val: float,
    dev: Any,
) -> dict[str, Any]:
    """Run true fp32 tail line test at t in {0.25, 0.50, 0.75, 1.00}."""
    sub_off = arm_start_layer - base_start_layer
    assert sub_off >= 0, (arm_start_layer, base_start_layer)
    layers_sub = layers_f32[sub_off:]

    kl_nt: dict[str, float] = {}
    kl_ch: dict[str, float] = {}
    kl_wh: dict[str, float] = {}
    kl_sub: dict[str, dict[str, float]] = {"wt2_fisher": {}, "chat_fisher": {}, "x_struct": {}}
    untargeted_ok_all = True

    for t in T_GRID:
        tk = f"{t:.2f}"
        apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, base_start_layer, dq, t, dev)
        if t == 1.0:
            untargeted_ok_all = verify_fp32_untargeted_exact(layers_f32, orig_q_f32, base_start_layer, hds)
            assert untargeted_ok_all, f"Untargeted fp32 q_proj row changed for heads {hds}"
        ht = collect_fp32_hidden_suite(layers_sub, norm_f32, lm_ref, cc, sels, arm_start_layer, dev)
        s_wf, c_wf = d0_mod.exact_fp64_kl_sum_from_hidden_fp32_head(h0_f32["wt_f"], ht["wt_f"], W_f32, sc_val)
        s_cf, c_cf = d0_mod.exact_fp64_kl_sum_from_hidden_fp32_head(h0_f32["ch_f"], ht["ch_f"], W_f32, sc_val)
        s_xs, c_xs = d0_mod.exact_fp64_kl_sum_from_hidden_fp32_head(h0_f32["xs_full"], ht["xs_full"], W_f32, sc_val)
        s_ch, c_ch = d0_mod.exact_fp64_kl_sum_from_hidden_fp32_head(h0_f32["ch_h"], ht["ch_h"], W_f32, sc_val)
        s_wh, c_wh = d0_mod.exact_fp64_kl_sum_from_hidden_fp32_head(h0_f32["wt_h"], ht["wt_h"], W_f32, sc_val)
        del ht
        assert c_wf == 1024 and c_cf == 1024 and c_xs == 1120, (c_wf, c_cf, c_xs)
        kl_nt[tk] = (s_wf + s_cf + s_xs) / (c_wf + c_cf + c_xs)
        kl_ch[tk] = s_ch / c_ch
        kl_wh[tk] = s_wh / c_wh
        kl_sub["wt2_fisher"][tk] = s_wf / c_wf
        kl_sub["chat_fisher"][tk] = s_cf / c_cf
        kl_sub["x_struct"][tk] = s_xs / c_xs

    # Always restore W_0 in fp32 after finishing each delta
    apply_scaled_delta_fp32_tail(layers_f32, orig_q_f32, base_start_layer, dq, 0.0, dev)
    assert verify_fp32_untargeted_exact(layers_f32, orig_q_f32, base_start_layer, ())

    ln_nt = d0_mod.summarize_line_curve(kl_nt, tr0)
    ln_ch = d0_mod.summarize_line_curve(kl_ch, None)
    ln_wh = d0_mod.summarize_line_curve(kl_wh, None)
    ln_sub = {k: d0_mod.summarize_line_curve(v, None) for k, v in kl_sub.items()}
    decomp = decompose_kl_over_kfac(kl_nt, tr0, rf_mean)
    return {
        "forward_dtype": f"fp32_tail_L{arm_start_layer}_34_fp32_weights_fp32_delta_fp32_logits_fp64_kl_accum (cached bf16 h_in cast to fp32)",
        "start_layer": arm_start_layer,
        "untargeted_fp32_rows_exact": untargeted_ok_all,
        "nontest_pool": ln_nt,
        "heldback_chat": ln_ch,
        "heldback_wt2_companion": ln_wh,
        "nontest_subpools": ln_sub,
        "kl_over_kfac_decomposition": decomp,
    }


def summarize_group_ext(delta_recs: list[dict[str, Any]]) -> dict[str, Any]:
    """Group D0 label (>=2/3 curved, or 1/1 single-seed) + fp32 line-test & decomposition means."""
    n = len(delta_recs)
    n_c = sum(1 for r in delta_recs if r["verdict"]["label"] == "CURVED")
    req = 2 if n == 3 else (n // 2 + 1)
    lbl = "CURVED" if n_c >= req else "FLAT_ENOUGH"
    rm = float(np.mean([float(r["kfac_curvature"]["r_curv_over_r_floor_mean"]) for r in delta_recs]))
    base = {
        "label": lbl,
        "n_curved": n_c,
        "n_seeds": n,
        "threshold_curved": req,
        "direction_mean_kfac": "UNDER_COUNTS" if rm > 1.0 else ("OVER_CHARGES" if rm < 1.0 else "EXACT_1"),
        "nontest_q1_over_q05_seeds": [r["line_test_fp32_primary"]["nontest_pool"]["q1p0_over_q0p5"] for r in delta_recs],
        "heldback_chat_q1_over_q05_seeds": [r["line_test_fp32_primary"]["heldback_chat"]["q1p0_over_q0p5"] for r in delta_recs],
    }
    rfs = [r["noise_floor"]["r_floor_mean"] for r in delta_recs]
    rcs = [r["kfac_curvature"]["r_curv"] for r in delta_recs]
    rr = [r["kfac_curvature"]["r_curv_over_r_floor_mean"] for r in delta_recs]
    tr0s = [r["stored_kfac_tr0"] for r in delta_recs]
    l2s = [r["delta_l2"] for r in delta_recs]
    nt_kl1 = [r["line_test_fp32_primary"]["nontest_pool"]["kl_by_t"]["1.00"] for r in delta_recs]
    nt_q = [r["line_test_fp32_primary"]["nontest_pool"]["q1p0_over_q0p5"] for r in delta_recs]
    nt_rat = [r["line_test_fp32_primary"]["nontest_pool"]["ratio_actual_kl_over_kfac_pred"]["1.00"] for r in delta_recs]
    ch_kl1 = [r["line_test_fp32_primary"]["heldback_chat"]["kl_by_t"]["1.00"] for r in delta_recs]
    ch_q = [r["line_test_fp32_primary"]["heldback_chat"]["q1p0_over_q0p5"] for r in delta_recs]
    wh_kl1 = [r["line_test_fp32_primary"]["heldback_wt2_companion"]["kl_by_t"]["1.00"] for r in delta_recs]
    c2_k = [r["line_test_fp32_primary"]["kl_over_kfac_decomposition"]["kron_gap_at_t0_via_c2"] for r in delta_recs]
    c2_g = [r["line_test_fp32_primary"]["kl_over_kfac_decomposition"]["finite_step_growth_q1_over_c2"] for r in delta_recs]
    return {
        **base,
        "n_deltas": len(delta_recs),
        "delta_l2_mean": round(float(np.mean(l2s)), 6),
        "stored_tr0_mean": float(f"{float(np.mean(tr0s)):.8e}"),
        "r_floor_mean_avg": round(float(np.mean(rfs)), 6),
        "r_curv_avg": round(float(np.mean(rcs)), 6),
        "r_curv_over_r_floor_avg": round(float(np.mean(rr)), 6),
        "r_curv_over_r_floor_per_seed": [round(x, 6) for x in rr],
        "fp32_nontest_kl1_mean": float(f"{float(np.mean(nt_kl1)):.8e}"),
        "fp32_nontest_q1_over_q05_mean": round(float(np.mean(nt_q)), 6),
        "fp32_nontest_kl_over_kfac_mean": round(float(np.mean(nt_rat)), 6),
        "fp32_kron_gap_c2_mean": round(float(np.mean(c2_k)), 6) if all(x is not None for x in c2_k) else None,
        "fp32_growth_q1_over_c2_mean": round(float(np.mean(c2_g)), 6) if all(x is not None for x in c2_g) else None,
        "fp32_heldback_chat_kl1_mean": float(f"{float(np.mean(ch_kl1)):.8e}"),
        "fp32_heldback_chat_q1_over_q05_mean": round(float(np.mean(ch_q)), 6),
        "fp32_heldback_wt2_kl1_mean": float(f"{float(np.mean(wh_kl1)):.8e}"),
    }


def load_orig_d0_fp32_reference(v4_dir: Path) -> dict[str, Any]:
    """Load verified 56c95da fp32 tail references & K-FAC ratios for side-by-side comparison."""
    p = v4_dir / "exploratory_gemma4_e2b_it_testd_d0_curvature_report.json"
    assert old_s2.sha256_file(p) == EXPECTED_D0_ORIG_SHA, f"D0 report SHA mismatch: {p}"
    d = json.loads(p.read_text(encoding="utf-8"))
    ref: dict[str, Any] = {"report_sha256": EXPECTED_D0_ORIG_SHA, "groups_kfac": {}, "fp32_s101_diag": {}}
    gs = d.get("group_summaries", {})
    for gn in ("TESTC_KFAC", "CTRL_TESTC_KFAC", "PROTECTED_BROAD", "CTRL_PROTECTED_BROAD", "NARROW", "NOPEN_KL0_s101"):
        if gn in gs:
            ref["groups_kfac"][gn] = gs[gn]
    for k, v in d.items():
        if "fp32" in k.lower() and isinstance(v, dict):
            ref["fp32_s101_diag"][k] = v
    return ref


def mode_self_test() -> None:
    """Zero-GPU unit tests: fp32 delta apply/restore, quartic decomposition, upstream locks, seeds."""
    import torch

    # 1. Disjoint seeds strictly > 20262645
    seeds = (SEED_SH_D0_FLOOR_1, SEED_SH_D0_FLOOR_2, SEED_SH_D0_END)
    assert len(set(seeds)) == 3 and min(seeds) > 20262645, seeds

    # 2. Exact quartic fit q(t) = c2 + c4 * t^2 and product identity
    c2_true, c4_true = 2.0e-4, 2.0e-4
    tr0_syn = 5.0e-5
    rf_syn = 1.5
    kl_syn = {f"{t:.2f}": (c2_true + c4_true * (t * t)) * (t * t) for t in T_GRID}
    dec = decompose_kl_over_kfac(kl_syn, tr0_syn, rf_syn)
    assert abs(dec["c2_intercept_kl_over_t2"] - c2_true) < 1e-12, dec
    assert abs(dec["c4_quartic_slope"] - c4_true) < 1e-12, dec
    assert abs(dec["fit_r2"] - 1.0) < 1e-9, dec
    assert abs(dec["product_check_c2"] - dec["total_kl1_over_stored_kfac"]) < 1e-5, dec
    assert abs(dec["finite_step_growth_q1_over_c2"] - 2.0) < 1e-6, dec

    # 3. Synthetic fp32 tail delta apply / untargeted check / exact restore
    class _SA:
        def __init__(self, hd: int, d_model: int) -> None:
            self.head_dim = hd
            self.q_proj = torch.nn.Linear(d_model, 8 * hd, bias=False)

    class _Lay:
        def __init__(self, hd: int, d_model: int) -> None:
            self.self_attn = _SA(hd, d_model)

    torch.manual_seed(0)
    # Represent layers 15..29 (base_start_layer=15)
    hds_map = {li: (512 if li in (24, 29) else 256) for li in range(15, 30)}
    lays = [_Lay(hds_map[li] // 16, 16) for li in range(15, 30)]
    orig = {li: lays[li - 15].self_attn.q_proj.weight.detach().cpu().clone() for li in TOUCHED_LAYERS}
    dq_top = {(24, 7): torch.ones(32, 16) * 0.5, (24, 3): torch.ones(32, 16) * -0.25, (15, 1): torch.ones(16, 16) * 0.75}
    apply_scaled_delta_fp32_tail(lays, orig, 15, dq_top, 0.5, torch.device("cpu"))
    assert verify_fp32_untargeted_exact(lays, orig, 15, S_HEAD_TOP3) is True
    assert verify_fp32_untargeted_exact(lays, orig, 15, S_HEAD_MED3) is False
    hd24 = lays[24 - 15].self_attn.head_dim
    diff_24_7 = lays[24 - 15].self_attn.q_proj.weight[7 * hd24 : 8 * hd24] - orig[24][7 * hd24 : 8 * hd24]
    assert torch.allclose(diff_24_7, torch.full((32, 16), 0.25)), diff_24_7.abs().max()
    apply_scaled_delta_fp32_tail(lays, orig, 15, dq_top, 0.0, torch.device("cpu"))
    assert verify_fp32_untargeted_exact(lays, orig, 15, ()) is True

    # 4. Classification parity check (fp32 flat vs curved)
    ln_flat = d0_mod.summarize_line_curve({f"{t:.2f}": 2.0e-4 * (t * t) for t in T_GRID}, 5.0e-5)
    ln_tiny = d0_mod.summarize_line_curve({f"{t:.2f}": 1.5e-5 * (t * t) for t in T_GRID}, None)
    ln_curv = d0_mod.summarize_line_curve(kl_syn, tr0_syn)  # q1/q0.5 = 4/2.5 = 1.60 > 1.30
    assert d0_mod.classify_d0_delta(1.10, ln_flat, ln_tiny)["label"] == "FLAT_ENOUGH"
    assert d0_mod.classify_d0_delta(1.10, ln_curv, ln_tiny)["label"] == "CURVED"
    assert d0_mod.classify_d0_delta(1.80, ln_flat, ln_tiny)["label"] == "CURVED"
    # Verify summarize_group_ext end-to-end with exact line_test_fp32_primary schema
    fake_rec = {
        "delta_l2": 3.5, "stored_kfac_tr0": tr0_syn,
        "noise_floor": {"r_floor_mean": rf_syn},
        "kfac_curvature": {"r_curv": 3.0, "r_curv_over_r_floor_mean": 2.0},
        "line_test_fp32_primary": {
            "nontest_pool": ln_curv, "heldback_chat": ln_tiny,
            "heldback_wt2_companion": ln_tiny, "kl_over_kfac_decomposition": dec,
        },
        "verdict": d0_mod.classify_d0_delta(2.0, ln_curv, ln_tiny),
    }
    gs_syn = summarize_group_ext([fake_rec, fake_rec, fake_rec])
    assert gs_syn["label"] == "CURVED" and gs_syn["n_curved"] == 3 and gs_syn["n_seeds"] == 3, gs_syn

    # 5. Upstream SHA locks & saved delta presence
    v4 = default_v4_dir()
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_shead_arm_report.json") == EXPECTED_SHEAD_ARM_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_testd_d0_curvature_report.json") == EXPECTED_D0_ORIG_SHA
    ck = default_shead_ckpt_dir()
    assert old_s2.sha256_file(ck / "shead_kfac_all.pt") == EXPECTED_SHEAD_KFAC_SHA
    for g in ("S_HEAD_TOP3", "S_HEAD_MED3"):
        for s in (101, 102, 103):
            assert (ck / f"delta_{g}_s{s}.pt").exists(), f"missing {g} s{s}"
        assert (ck / f"delta_{g}_s101_step100.pt").exists(), f"missing {g} s101 step100"

    # 6. Exact atomic JSON serialization check
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "t.json"
        tp.write_text(json.dumps({"ok": True, "dec": dec}), encoding="utf-8")
        assert json.loads(tp.read_text(encoding="utf-8"))["ok"] is True

    print("SELF_TEST_OK: all 6 unit checks passed (seeds, quartic decomp, fp32 apply/restore, classify, SHAs, json).")


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    t_start = time.time()
    v4 = default_v4_dir()
    out_p = Path(args.report_path)
    ck_dir = default_shead_ckpt_dir()

    # Verify upstream report & K-FAC locks
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_shead_arm_report.json") == EXPECTED_SHEAD_ARM_SHA
    orig_d0_ref = load_orig_d0_fp32_reference(v4)
    kfac_p = ck_dir / "shead_kfac_all.pt"
    assert old_s2.sha256_file(kfac_p) == EXPECTED_SHEAD_KFAC_SHA

    ck_k = torch.load(kfac_p, map_location="cpu", weights_only=True)
    stored_A = {int(k): v.detach().to(torch.float64).clone() for k, v in ck_k["A_all"].items()}
    stored_G = {tuple(map(int, k.split(":"))): v.detach().to(torch.float64).clone() for k, v in ck_k["G_all"].items()}
    stored_kfac_meta = json.loads(str(ck_k["meta_json"]))
    del ck_k
    assert set(stored_A.keys()) == set(TOUCHED_LAYERS), stored_A.keys()
    all_need_heads = tuple(sorted(set(S_HEAD_TOP3) | set(S_HEAD_MED3)))
    assert set(stored_G.keys()) == set(all_need_heads), stored_G.keys()

    # Build ONLY non-test pools on CPU (ZERO held-out items ever touch GPU!)
    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    chat50_p = v0935.default_chat50_path()
    assert old_s2.sha256_file(chat50_p) == v0935.EXPECTED_CHAT50_SHA
    chat50_reqs = list(json.loads(chat50_p.read_text(encoding="utf-8"))["requests"])

    wt_fish, wt_hold, cf_prompts, ch_prompts, pool_hashes = tb_mod.build_disjoint_wt2_and_chat_prompts(qtok, gtok, chat50_reqs)
    assert pool_hashes["wt2_fisher_sha256"] == EXPECTED_WT2_FISH_SHA
    assert pool_hashes["chat_fisher_prompts_sha256"] == EXPECTED_CHAT_FISH_SHA

    recs_cpu, _, _, _ = g2s1_mod.build_g1_eval_records(gtok)
    excl_eval = {gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in recs_cpu}
    del recs_cpu
    xs_ids, _xs_tags, _ = tb_mod.build_fresh_xstruct_nontest(gtok, excl_eval)
    del excl_eval, qtok, _xs_tags
    assert v0935.sha256_id_lists(xs_ids) == EXPECTED_XSTRUCT_FULL_SHA
    assert len(xs_ids) == 1120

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
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, TOUCHED_LAYERS)

    # Generate untouched greedy replies on chat_fisher (matches shead_arm sdpa!) & chat_hold
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    cf_tks, _, cf_cuts = s0_mod.batch_greedy_with_cutoff(model, gtok, cf_prompts, tb_mod.CHAT_FISHER_MAX_NEW, 32, dev)
    ch_tks, _, ch_cuts = s0_mod.batch_greedy_with_cutoff(model, gtok, ch_prompts, tb_mod.CHAT_FISHER_MAX_NEW, 32, dev)
    assert list(cf_cuts) == list(stored_kfac_meta["chat_cuts"]), "chat_fisher greedy cutoff mismatch vs shead_kfac_all!"
    cf_full = [p + r for p, r in zip(cf_prompts, cf_tks)]
    ch_full = [p + r for p, r in zip(ch_prompts, ch_tks)]
    cf_plens = [len(p) for p in cf_prompts]
    ch_plens = [len(p) for p in ch_prompts]
    cf_full_sha = v0935.sha256_id_lists(cf_full)
    ch_full_sha = v0935.sha256_id_lists(ch_full)
    del cf_tks, ch_tks

    # Switch to eager to match exact Test B/C / S_HEAD_ARM K-FAC accumulation!
    gp_mod.set_gemma_attn_impl(model, "eager")

    print("[CACHE] Caching W_0 prefixes at start_layer=15 and start_layer=21...", flush=True)
    cache_15 = {
        "wt_f": tb_mod.cache_full_seq_prefix(lm, wt_fish, 15, dev, batch_size=8),
        "ch_f": tb_mod.cache_full_seq_prefix(lm, cf_full, 15, dev, batch_size=8),
        "xs_full": tb_mod.cache_single_token_prefix(lm, xs_ids, 15, dev, batch_size=64),
        "ch_h": tb_mod.cache_full_seq_prefix(lm, ch_full, 15, dev, batch_size=8),
        "wt_h": tb_mod.cache_full_seq_prefix(lm, wt_hold, 15, dev, batch_size=8),
    }
    cache_21 = {
        "wt_f": tb_mod.cache_full_seq_prefix(lm, wt_fish, 21, dev, batch_size=8),
        "ch_f": tb_mod.cache_full_seq_prefix(lm, cf_full, 21, dev, batch_size=8),
        "xs_full": tb_mod.cache_single_token_prefix(lm, xs_ids, 21, dev, batch_size=64),
        "ch_h": tb_mod.cache_full_seq_prefix(lm, ch_full, 21, dev, batch_size=8),
        "wt_h": tb_mod.cache_full_seq_prefix(lm, wt_hold, 21, dev, batch_size=8),
    }
    sels_15 = {
        "wt_f": d0_mod.select_wt2_positions(cache_15["wt_f"]),
        "ch_f": d0_mod.select_chat_positions(cache_15["ch_f"], cf_plens),
        "ch_h": d0_mod.select_chat_positions(cache_15["ch_h"], ch_plens),
        "wt_h": d0_mod.select_wt2_positions(cache_15["wt_h"]),
    }
    sels_21 = {
        "wt_f": d0_mod.select_wt2_positions(cache_21["wt_f"]),
        "ch_f": d0_mod.select_chat_positions(cache_21["ch_f"], cf_plens),
        "ch_h": d0_mod.select_chat_positions(cache_21["ch_h"], ch_plens),
        "wt_h": d0_mod.select_wt2_positions(cache_21["wt_h"]),
    }
    n_wf = sum(len(s[0]) for s in sels_15["wt_f"])
    n_cf = sum(len(s[0]) for s in sels_15["ch_f"])
    n_ch = sum(len(s[0]) for s in sels_15["ch_h"])
    n_wh = sum(len(s[0]) for s in sels_15["wt_h"])
    assert n_wf == 1024 and n_cf == 1024 and n_wf + n_cf + 1120 == 3168, (n_wf, n_cf)
    print(f"  [CACHE OK] n_wf={n_wf} n_cf={n_cf} n_xs=1120 (total=3168) | n_ch={n_ch} n_wh={n_wh}", flush=True)

    # (a) NOISE FLOOR AT W_0: 2 fresh MC draws at start_layer=15 covering L15/21/24/29
    print("[PART A] Rebuilding (A_0', G_0') twice at W_0 (start_layer=15, seeds 20262651/20262652)...", flush=True)
    floor_list: list[tuple[dict[int, Any], dict[tuple[int, int], Any]]] = []
    for fseed in (SEED_SH_D0_FLOOR_1, SEED_SH_D0_FLOOR_2):
        Af, Gf_all, mf = tb_mod.accumulate_true_fisher_kfac(
            lm, W_lm, sc_val, 15, list(TOUCHED_LAYERS),
            cache_15["wt_f"], cache_15["ch_f"], cf_plens, cache_15["xs_full"],
            mc_samples=MC_SAMPLES, seed=fseed, dev=dev,
        )
        assert int(mf["n_pos_A"]) == 3168 and int(mf["n_draws_G"]) == 6336, mf
        floor_list.append((
            {li: Af[li].detach().to(torch.float64).cpu().clone() for li in TOUCHED_LAYERS},
            {lh: Gf_all[lh].detach().to(torch.float64).cpu().clone() for lh in all_need_heads},
        ))
        del Af, Gf_all

    # Also log 1-shot start_layer=21 A[21/24/29] cross-check vs start_layer=15 stored shead_kfac_all
    A21_chk, _G21_chk, _ = tb_mod.accumulate_true_fisher_kfac(
        lm, W_lm, sc_val, 21, [21, 24, 29],
        cache_21["wt_f"], cache_21["ch_f"], cf_plens, cache_21["xs_full"],
        mc_samples=MC_SAMPLES, seed=SEED_SH_D0_FLOOR_1, dev=dev,
    )
    sl21_vs_sl15_a_diff = {f"L{li}": float(f"{d0_mod.rel_frob_diff(A21_chk[li], stored_A[li]):.4e}") for li in (21, 24, 29)}
    del A21_chk, _G21_chk

    a_diff_d = {}
    g_diff_d = {}
    floor_a_parity_ok = True
    for di, (Af, Gf) in enumerate(floor_list, 1):
        dk = f"draw{di}"
        a_diff_d[dk] = {f"L{li}": float(f"{d0_mod.rel_frob_diff(Af[li], stored_A[li]):.4e}") for li in TOUCHED_LAYERS}
        g_diff_d[dk] = {f"L{l}H{h}": round(d0_mod.rel_frob_diff(Gf[(l, h)], stored_G[(l, h)]), 6) for l, h in all_need_heads}
        for li in TOUCHED_LAYERS:
            if d0_mod.rel_frob_diff(Af[li], stored_A[li]) > A_PARITY_TOL:
                floor_a_parity_ok = False
    assert floor_a_parity_ok, f"W_0 A_0' parity FAILED: {a_diff_d}"
    floor_summary = {
        "seeds": [SEED_SH_D0_FLOOR_1, SEED_SH_D0_FLOOR_2],
        "start_layer": 15,
        "a_parity_tol": A_PARITY_TOL,
        "a_parity_all_le_1e4": floor_a_parity_ok,
        "a_rel_frob_vs_stored": a_diff_d,
        "g_rel_frob_vs_stored": g_diff_d,
        "g_rel_frob_draw1_vs_draw2": {
            f"L{l}H{h}": round(d0_mod.rel_frob_diff(floor_list[0][1][(l, h)], floor_list[1][1][(l, h)]), 6)
            for l, h in all_need_heads
        },
        "diagnostic_sl21_vs_sl15_a_rel_frob": sl21_vs_sl15_a_diff,
    }
    print(f"  [FLOOR OK] a_d1={a_diff_d['draw1']} | g_d1={g_diff_d['draw1']} | sl21_vs_sl15={sl21_vs_sl15_a_diff}", flush=True)

    # Delta specifications: 6 required (step 500) + 2 exploratory companions (step 100)
    specs = (
        [("S_HEAD_TOP3", s, 500, True, ck_dir / f"delta_S_HEAD_TOP3_s{s}.pt", S_HEAD_TOP3, [15, 24], 15) for s in (101, 102, 103)]
        + [("S_HEAD_MED3", s, 500, True, ck_dir / f"delta_S_HEAD_MED3_s{s}.pt", S_HEAD_MED3, [21, 24, 29], 21) for s in (101, 102, 103)]
        + [("S_HEAD_TOP3_step100", 101, 100, False, ck_dir / "delta_S_HEAD_TOP3_s101_step100.pt", S_HEAD_TOP3, [15, 24], 15)]
        + [("S_HEAD_MED3_step100", 101, 100, False, ck_dir / "delta_S_HEAD_MED3_s101_step100.pt", S_HEAD_MED3, [21, 24, 29], 21)]
    )

    # (b) W_end K-FAC CURVATURE AT start_layer=15 (matching exact shead_kfac_all.pt replay path)
    print("[PART B] Computing W_end K-FAC curvature (Categorical(p_end), seed 20262653)...", flush=True)
    part_b_recs: dict[str, dict[str, Any]] = {}
    loaded_dqs: dict[str, tuple[dict[tuple[int, int], Any], str, float, float]] = {}
    direct_hin_checks: dict[str, dict[str, float]] = {}

    for ji, (gn, s, step_tag, is_req, dp, hds, t_lays, arm_sl) in enumerate(specs, 1):
        an = f"{gn}_s{s}" if step_tag == 500 else f"{gn.replace('_step100', '')}_s{s}_step100"
        tb0 = time.time()
        dq, _dmeta, dsha = d0_mod.load_delta_dq(dp)
        assert set(dq.keys()) == set(hds), (an, dq.keys(), hds)
        delta_l2 = math.sqrt(sum(float(v.detach().to(torch.float64).pow(2).sum().item()) for v in dq.values()))
        tr0, tr0_h = d0_mod.sum_quad_tr(dq, stored_G, stored_A)
        trf1, trf1_h = d0_mod.sum_quad_tr(dq, floor_list[0][1], floor_list[0][0])
        trf2, trf2_h = d0_mod.sum_quad_tr(dq, floor_list[1][1], floor_list[1][0])
        rf1, rf2 = trf1 / tr0, trf2 / tr0
        rf_mean = 0.5 * (rf1 + rf2)
        loaded_dqs[an] = (dq, dsha, tr0, rf_mean)

        d0_mod.apply_scaled_delta_bf16(lm, orig_snap, dq, 1.0)
        iv = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(hds))
        assert iv["untargeted_q_o_and_donor_k_exact_match"] is True

        # Direct L0..arm_sl h_in == 0.0 check on exact first length-sorted 64-item bucket
        if an in ("S_HEAD_TOP3_s101", "S_HEAD_MED3_s101"):
            b_idx = sorted(range(len(xs_ids)), key=lambda i: len(xs_ids[i]))[:64]
            chk_p = tb_mod.cache_single_token_prefix(lm, [xs_ids[k] for k in b_idx], arm_sl, dev, batch_size=64)
            ref_cc = cache_15 if arm_sl == 15 else cache_21
            ref_h = ref_cc["xs_full"]["h_in"][b_idx]
            md = float((chk_p["h_in"].float() - ref_h.float()).abs().max().item())
            rd = d0_mod.rel_frob_diff(chk_p["h_in"], ref_h)
            direct_hin_checks[an] = {"start_layer": arm_sl, "max_abs_diff": md, "rel_frob_diff": float(f"{rd:.4e}")}
            assert md == 0.0 and rd == 0.0, f"Upstream h_in changed for {an}: max={md} rel={rd}"
            del chk_p, ref_h

        Ae, Ge_all, me = tb_mod.accumulate_true_fisher_kfac(
            lm, W_lm, sc_val, 15, t_lays,
            cache_15["wt_f"], cache_15["ch_f"], cf_plens, cache_15["xs_full"],
            mc_samples=MC_SAMPLES, seed=SEED_SH_D0_END, dev=dev,
        )
        assert int(me["n_pos_A"]) == 3168 and int(me["n_draws_G"]) == 6336, me
        Ge = {lh: Ge_all[lh].detach().to(torch.float64).cpu().clone() for lh in hds}
        Ae_cpu = {li: Ae[li].detach().to(torch.float64).cpu().clone() for li in t_lays}
        del Ae, Ge_all

        tre, tre_h = d0_mod.sum_quad_tr(dq, Ge, Ae_cpu)
        rc = tre / tr0
        rc_over_rf = rc / rf_mean
        earliest_l = min(t_lays)
        earliest_a_diff = d0_mod.rel_frob_diff(Ae_cpu[earliest_l], stored_A[earliest_l])
        earliest_a_ok = earliest_a_diff <= A_PARITY_TOL
        assert earliest_a_ok, f"{an} earliest layer L{earliest_l} A parity FAILED: {earliest_a_diff}"

        part_b_recs[an] = {
            "arm_name": an,
            "group_name": gn,
            "seed": s,
            "checkpoint_step": step_tag,
            "required": is_req,
            "heads": [f"L{l}H{h}" for l, h in hds],
            "arm_start_layer": arm_sl,
            "delta_sha256": dsha,
            "delta_l2": round(delta_l2, 6),
            "per_head_l2": {f"L{l}H{h}": round(float(dq[(l, h)].detach().to(torch.float64).norm().item()), 6) for l, h in hds},
            "stored_kfac_tr0": float(f"{tr0:.8e}"),
            "stored_kfac_pred_kl1_half_tr0": float(f"{0.5 * tr0:.8e}"),
            "per_head_tr0": {k: float(f"{v:.8e}") for k, v in sorted(tr0_h.items())},
            "noise_floor": {
                "r_floor_draw1": round(rf1, 6),
                "r_floor_draw2": round(rf2, 6),
                "r_floor_mean": round(rf_mean, 6),
                "per_head_r_floor_mean": {k: round(0.5 * (trf1_h[k] + trf2_h[k]) / tr0_h[k], 6) for k in sorted(tr0_h)},
            },
            "kfac_curvature": {
                "replay_start_layer": 15,
                "tr_end": float(f"{tre:.8e}"),
                "r_curv": round(rc, 6),
                "r_curv_over_r_floor_mean": round(rc_over_rf, 6),
                "r_curv_over_r_floor_draw1": round(rc / rf1, 6),
                "r_curv_over_r_floor_draw2": round(rc / rf2, 6),
                "per_head_r_curv_over_r_floor": {k: round(tre_h[k] / (0.5 * (trf1_h[k] + trf2_h[k])), 6) for k in sorted(tr0_h)},
                "a_rel_frob_end_vs_0": {f"L{li}": float(f"{d0_mod.rel_frob_diff(Ae_cpu[li], stored_A[li]):.4e}") for li in t_lays},
                "earliest_layer": f"L{earliest_l}",
                "earliest_layer_a_rel_frob": float(f"{earliest_a_diff:.4e}"),
                "earliest_layer_a_parity_ok": earliest_a_ok,
                "g_rel_frob_end_vs_stored0": {f"L{l}H{h}": round(d0_mod.rel_frob_diff(Ge[(l, h)], stored_G[(l, h)]), 6) for l, h in hds},
                "g_rel_frob_end_vs_floor_draw1": {f"L{l}H{h}": round(d0_mod.rel_frob_diff(Ge[(l, h)], floor_list[0][1][(l, h)]), 6) for l, h in hds},
            },
            "part_b_sec": round(time.time() - tb0, 2),
        }
        print(
            f"  [B {ji}/{len(specs)}] {an:28s} L2={delta_l2:.3f} tr0={tr0:.3e} Rf={rf_mean:.3f} Rc={rc:.3f} "
            f"Rc/Rf={rc_over_rf:.3f} A_L{earliest_l}={earliest_a_diff:.2e} [{part_b_recs[an]['part_b_sec']:.1f}s]",
            flush=True,
        )

    # Restore exact W_0 before cloning fp32 tail layers!
    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, [])["untargeted_q_o_and_donor_k_exact_match"] is True

    # (c) PRIMARY VALID LINE TEST: True fp32 tail (L15..L34 for TOP3, L21..L34 for MED3)
    print("[PART C] Offloading bf16 model to CPU and building fp32 tail L15..L34 + norm + W_lm...", flush=True)
    tc0 = time.time()
    W_f32_cpu = W_lm.detach().float().cpu().clone()
    del W_lm
    model.to("cpu")
    gc.collect()
    torch.cuda.empty_cache()
    lm.rotary_emb.to(dev)

    layers_f32 = torch.nn.ModuleList([copy.deepcopy(lm.layers[li]).to(dtype=torch.float32, device=dev) for li in range(15, 35)])
    norm_f32 = copy.deepcopy(lm.norm).to(dtype=torch.float32, device=dev)
    W_f32 = W_f32_cpu.to(dev)
    del W_f32_cpu
    orig_q_f32 = {li: layers_f32[li - 15].self_attn.q_proj.weight.detach().cpu().clone() for li in TOUCHED_LAYERS}
    vram_fp32_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
    print(f"  [FP32 READY] L15..L34 (20 layers) + norm + W_lm allocated VRAM={vram_fp32_mb:.1f} MB", flush=True)

    # Untouched fp32 baseline hidden states at start_layer=15 and start_layer=21
    h0_15 = collect_fp32_hidden_suite(layers_f32, norm_f32, lm, cache_15, sels_15, 15, dev)
    h0_21 = collect_fp32_hidden_suite(layers_f32[6:], norm_f32, lm, cache_21, sels_21, 21, dev)
    kl0_15, _ = d0_mod.exact_fp64_kl_sum_from_hidden_fp32_head(h0_15["xs_full"][:32], h0_15["xs_full"][:32], W_f32, sc_val)
    kl0_21, _ = d0_mod.exact_fp64_kl_sum_from_hidden_fp32_head(h0_21["xs_full"][:32], h0_21["xs_full"][:32], W_f32, sc_val)
    assert abs(kl0_15) < 1e-12 and abs(kl0_21) < 1e-12, (kl0_15, kl0_21)

    by_group: dict[str, list[dict[str, Any]]] = {}
    required_recs: list[dict[str, Any]] = []
    companion_recs: list[dict[str, Any]] = []

    for ji, (gn, s, step_tag, is_req, _dp, hds, _t_lays, arm_sl) in enumerate(specs, 1):
        an = f"{gn}_s{s}" if step_tag == 500 else f"{gn.replace('_step100', '')}_s{s}_step100"
        tl0 = time.time()
        dq, _dsha, tr0, rf_mean = loaded_dqs[an]
        cc_use = cache_15 if arm_sl == 15 else cache_21
        sels_use = sels_15 if arm_sl == 15 else sels_21
        h0_use = h0_15 if arm_sl == 15 else h0_21
        lt_res = run_fp32_line_test_for_delta(
            layers_f32, orig_q_f32, 15, arm_sl, norm_f32, W_f32, lm,
            cc_use, sels_use, h0_use, dq, hds, tr0, rf_mean, sc_val, dev,
        )
        rec = part_b_recs[an]
        rec["line_test_fp32_primary"] = lt_res
        rc_over_rf = rec["kfac_curvature"]["r_curv_over_r_floor_mean"]
        rec["verdict"] = d0_mod.classify_d0_delta(rc_over_rf, lt_res["nontest_pool"], lt_res["heldback_chat"])
        rec["part_c_fp32_sec"] = round(time.time() - tl0, 2)
        by_group.setdefault(gn, []).append(rec)
        if is_req:
            required_recs.append(rec)
        else:
            companion_recs.append(rec)
        nt = lt_res["nontest_pool"]
        ch = lt_res["heldback_chat"]
        dc = lt_res["kl_over_kfac_decomposition"]
        print(
            f"  [C {ji}/{len(specs)}] {an:28s} L{arm_sl}..34 | NT_KL1={nt['kl_by_t']['1.00']:.3e} "
            f"q1/q.5={nt['q1p0_over_q0p5']} kl/kfac={nt['ratio_actual_kl_over_kfac_pred']['1.00']} "
            f"(Rf={dc['draw_selection_r_floor_mean']} kron={dc['kron_gap_at_t0_via_c2']} grow={dc['finite_step_growth_q1_over_c2']}) | "
            f"CH_KL1={ch['kl_by_t']['1.00']:.3e} q1/q.5={ch['q1p0_over_q0p5']} | "
            f"{rec['verdict']['label']} ({rec['verdict']['kfac_direction']}) [{rec['part_c_fp32_sec']:.1f}s]",
            flush=True,
        )

    # Bonus sanity cross-check: S_HEAD_MED3_s101 replayed in fp32 from L15..L34 vs primary L21..L34
    print("[CROSS-CHECK] S_HEAD_MED3_s101 fp32 tail from L15..L34 vs L21..L34...", flush=True)
    dq_m1, _, tr0_m1, rf_m1 = loaded_dqs["S_HEAD_MED3_s101"]
    med3_sl15_chk = run_fp32_line_test_for_delta(
        layers_f32, orig_q_f32, 15, 15, norm_f32, W_f32, lm,
        cache_15, sels_15, h0_15, dq_m1, S_HEAD_MED3, tr0_m1, rf_m1, sc_val, dev,
    )
    kl1_l21 = part_b_recs["S_HEAD_MED3_s101"]["line_test_fp32_primary"]["nontest_pool"]["kl_by_t"]["1.00"]
    kl1_l15 = med3_sl15_chk["nontest_pool"]["kl_by_t"]["1.00"]
    med3_tail_rel_diff = abs(kl1_l15 - kl1_l21) / max(kl1_l21, 1e-30)
    print(f"  [MED3 L15 vs L21] NT_KL1 L21={kl1_l21:.4e} L15={kl1_l15:.4e} rel_diff={med3_tail_rel_diff:.4e}", flush=True)

    fp32_elapsed = round(time.time() - tc0, 2)

    # Group summaries
    group_summaries = {gn: summarize_group_ext(recs) for gn, recs in by_group.items()}

    # Full GPU cleanup & assert < 128 MB residual VRAM
    del layers_f32, norm_f32, W_f32, orig_q_f32, h0_15, h0_21
    del cache_15, cache_21, floor_list, loaded_dqs, orig_snap, lm_head, _norm, _layers, lm, model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    resid_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB"

    elapsed = round(time.time() - t_start, 2)
    report = {
        "status": "OK",
        "experiment": "testd_d0_curvature_repeat_shead_arm",
        "authority_ref": "AUTHOR'S NOTE 2026-12-07 17:50 PT + 19:20 PT (Queue B) + 19:52 PT (Queue A part 2)",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "open_book_disclaimer": "Exploratory open-book diagnostic audit only (0 paper/ diffs; not a coding benchmark).",
        "zero_text_stored": True,
        "heldout_items_read": 0,
        "training_steps_run": 0,
        "line_test_policy": "True fp32 tail replay is the PRIMARY valid line test (L15..L34 for TOP3, L21..L34 for MED3); bf16 line test retired per 19:20 PT note.",
        "thresholds": {
            "a_parity_tol": A_PARITY_TOL,
            "kfac_flat_band": [d0_mod.KFAC_FLAT_LO, d0_mod.KFAC_FLAT_HI],
            "line_kl1_min": d0_mod.LINE_KL1_MIN,
            "line_rel_tol": d0_mod.LINE_REL_TOL,
            "t_grid": list(T_GRID),
            "mc_samples": MC_SAMPLES,
        },
        "seeds": {
            "stored_kfac_seed": int(stored_kfac_meta["seed"]),
            "floor_draw1": SEED_SH_D0_FLOOR_1,
            "floor_draw2": SEED_SH_D0_FLOOR_2,
            "w_end_draw": SEED_SH_D0_END,
        },
        "upstream_hashes": {
            "shead_arm_report_sha256": EXPECTED_SHEAD_ARM_SHA,
            "shead_kfac_all_sha256": EXPECTED_SHEAD_KFAC_SHA,
            "orig_d0_report_sha256": EXPECTED_D0_ORIG_SHA,
            "x_struct_nontest_sha256": EXPECTED_XSTRUCT_FULL_SHA,
            "pool_hashes": pool_hashes,
            "chat_fisher_full_greedy_sha256": cf_full_sha,
            "chat_holdback_full_greedy_sha256": ch_full_sha,
            "chat_fisher_n_cutoffs": int(sum(cf_cuts)),
            "chat_holdback_n_cutoffs": int(sum(ch_cuts)),
        },
        "pool_counts": {
            "wt2_fisher_pos": n_wf,
            "chat_fisher_pos": n_cf,
            "x_struct_pos": 1120,
            "nontest_total_pos": n_wf + n_cf + 1120,
            "heldback_chat_pos": n_ch,
            "heldback_wt2_pos": n_wh,
        },
        "part_a_noise_floor": floor_summary,
        "direct_upstream_hin_checks": direct_hin_checks,
        "group_summaries": group_summaries,
        "required_deltas_step500": required_recs,
        "exploratory_companions_step100": companion_recs,
        "diagnostic_med3_s101_fp32_L15_vs_L21": {
            "primary_L21_nontest_kl1": float(f"{kl1_l21:.8e}"),
            "crosscheck_L15_nontest_kl1": float(f"{kl1_l15:.8e}"),
            "rel_diff_nontest_kl1": float(f"{med3_tail_rel_diff:.4e}"),
            "crosscheck_L15_full": med3_sl15_chk,
        },
        "reference_orig_d0_56c95da": orig_d0_ref,
        "vram_fp32_tail_allocated_mb": vram_fp32_mb,
        "post_unload_vram_mb": resid_mb,
        "fp32_part_c_elapsed_sec": fp32_elapsed,
        "elapsed_sec": elapsed,
        "script_sha256": old_s2.sha256_file(Path(__file__).resolve()),
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(".json.tmp")
    tmp_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_p, out_p)
    rsha = old_s2.sha256_file(out_p)
    print(f"[DONE] Wrote {out_p.name} ({out_p.stat().st_size} B, SHA-256={rsha}) in {elapsed:.1f}s | post_vram={resid_mb} MB", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Test D — D0 curvature audit repeat on S_HEAD_ARM deltas (fp32 tail primary).")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--report-path", default=str(default_report_path()))
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
