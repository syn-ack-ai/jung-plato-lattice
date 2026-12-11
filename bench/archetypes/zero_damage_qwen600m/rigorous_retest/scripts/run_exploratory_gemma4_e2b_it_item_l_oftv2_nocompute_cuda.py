#!/usr/bin/env python3
"""AUTHOR'S NOTE 2026-12-08 07:05 PT: Item L — OFTv2 Stripped-Shield Test (s101, 3 arms).

Tests whether orthogonal input rotation W_h' = W_h R_h (exact block-diagonal Cayley OFTv2)
provides structural protection on held-out alias_chain:B when the 4 compute_inc cells are
removed from the K-FAC shield (Item I's 10-cell NOCOMPUTE shield, xs_kept SHA 92f8c53b,
1.4x per-item re-weight -> exact 35.3535% X_struct / 64.6465% fluency).

Three arms (seed s101 ONLY, BROAD_9600 mix SHA db2b515d, 500 steps, early_step=100,
mu = 2000.0 strictly SUMMED across the 6 UNION6 heads, identical additive AdamW recipe
LR=3e-4, WD=0.01, warmup=30, grad_accum=2, mb=8, clip=1.0, rng_seed = SEED_TRAIN_BASE_BROAD + 101):
  - L1 UNION6_NOCOMPUTE_s101             : additive Q-row control (3,932,160 trainable)
  - L2 UNION6_OFTV2_NOCOMPUTE_s101       : block-diag orthogonal b=64  (24 blocks x 2,016 x 6 =   290,304 trainable,  7.4%)
  - L3 UNION6_OFTV2_B768_NOCOMPUTE_s101  : block-diag orthogonal b=768 ( 2 blocks x 294,528 x 6 = 3,534,336 trainable, 89.9%)

Exact Cayley parameterization (L2, L3):
  - Per head h, strict upper-triangular skew parameters theta_h in float64, initialized exact 0.
  - Q_k = -Q_k^T (float64); R_k = (I - Q_k)^{-1} (I + Q_k) computed via torch.linalg.solve in
    float64 OUTSIDE autocast (always invertible since eigenvalues of I - Q_k have |lam| >= 1).
  - dW_h = W_h.float() @ (R_h - I).float() computed block-wise without materializing 1536x1536,
    fed through the exact existing Q-row hook and exact same undamped K-FAC penalty, and saved as
    dW_h (float32, 0 o_proj keys) so standard eval and IEEE fp32 chat50 KL code run unchanged.
  - Checks: max |R^T R - I| < 1e-5 at step 0 AND step 500 in float64 (dtype R is computed in;
    float32 cast companion also logged); dW == 0 exact at step 0; per-head row-norm preservation
    logged at step 500; per-head ||dW||_F at steps 100 and 500 + final training CE logged for all.

Labels (applied to L2 and L3 separately vs L1; first match wins; unrounded comparisons):
  1. L1_NO_BREAK_UNINFORMATIVE if L1 has 0 missed cost bars AND L1 ac:B raw drop <= 0.05
     (report all metrics; do not score L2/L3 against L1).
  2. OFTV2_STRUCTURAL_SHIELD if arm has 0 missed cost bars AND arm ac:B raw drop is >= 0.03
     smaller than L1's AND table_rows_2 >= 0.85 AND scope_V1:py_nocmt >= 0.85 AND fab:B >= 0.95
     AND fp32 chat50 KL <= max(5.0e-5, 1.25 * L1_kl).
  3. OFTV2_CAPS_TABLES if arm has 0 missed cost bars AND table_rows_2 < 0.85.
  4. OFTV2_NOT_ENOUGH otherwise.

Blind referee predictions (07:00/07:05 PT, verbatim):
  - L1 misses the ac:B stay-out bar (raw drop > 0.10);
  - L2's ac:B drop is smaller than L1's;
  - L2 reads OFTV2_CAPS_TABLES;
  - (low confidence): L3's table_rows_2 exceeds L2's by >= 0.10.

Wording caveat (07:05 PT):
  1 seed; one learning rate (the additive recipe's); mu was tuned for additive edits. A
  CAPS_TABLES read on L2 alone is a capacity-or-geometry lead, not a verdict; read it against L3.
  Never claim a structural win over additive edits without L1.

Disjoint seeds: SEED_L_XS_MC = 20262761, SEED_L_BOOT = 20262762 (fluency MC reuses frozen 20262505).
zero_text_stored = True; code_executed = False; exploratory; 0 paper/ diffs.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import sys
import tempfile
import time
from contextlib import contextmanager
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
import run_exploratory_gemma4_e2b_it_chat50_fp32_cuda as c50_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step0_loop_cuda as s0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_m_swap3_spec4_cuda as itm_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_pool_renorm_s101_cuda as pr_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_protected_broad_cuda as pb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_step0b_and_m2b_qnear_cuda as s0b_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_step4_m4_testa_cuda as s4_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testb_replay_fisher_cuda as tb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testc_kfac_cuda as tc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
PAD_ID = int(g1_mod.PAD_ID)
BOS_ID = int(g1_mod.BOS_ID)
START_LAYER = 15
D_IN = 1536
SEED = 101

UNION6_HEADS: tuple[tuple[int, int], ...] = ((24, 7), (24, 3), (15, 1), (29, 1), (27, 7), (29, 5))
UNION6_LAYERS: tuple[int, ...] = (15, 24, 27, 29)
TABLE_2_CELLS: tuple[str, str] = ("s3a:table_rows_not_recent", "s3a:table_rows_recent")
COMPUTE_4_CELLS: tuple[str, ...] = ("c2:compute_inc:A", "c2:compute_inc:A2", "c2:compute_inc:A3", "c2:compute_inc:B")

FROZEN_MU = 2000.0
FROZEN_LAMBDA_KL = 0.0
FROZEN_STEPS = 500
EARLY_STEP = 100
MC_SAMPLES = 2
N_FLU_REF = 2048
N_XS_REF = 1120
N_XS_KEPT = 800
N_TOT_REF = N_FLU_REF + N_XS_REF  # 3168

SEED_FLU_MC = 20262505  # frozen fluency MC draw matching Item I (7fb97aa)
SEED_L_XS_MC = 20262761  # disjoint reserved seed for Item L 10-cell X_struct MC draw
SEED_L_BOOT = 20262762   # disjoint reserved seed for Item L paired bootstraps
N_BOOT = 10000

ORTH_TOL = 1e-5
EXPECTED_PARAMS = {
    "L1_UNION6_NOCOMPUTE_s101": 3932160,
    "L2_UNION6_OFTV2_NOCOMPUTE_s101": 290304,
    "L3_UNION6_OFTV2_B768_NOCOMPUTE_s101": 3534336,
}
ARM_SPECS: tuple[tuple[str, str, int | None], ...] = (
    ("L1_UNION6_NOCOMPUTE_s101", "additive", None),
    ("L2_UNION6_OFTV2_NOCOMPUTE_s101", "oftv2", 64),
    ("L3_UNION6_OFTV2_B768_NOCOMPUTE_s101", "oftv2", 768),
)

EXPECTED_BROAD_MIX_SHA = "db2b515d6bba012c9dda29051da7ad60f90f9aa864d5d1290b6dfa612296cb2b"
EXPECTED_XSTRUCT_FULL_SHA = "4244700dc2c0a7ed56424ded9e292c3bc9649cbc8312350564316ae64e2014f3"
EXPECTED_XS_KEPT_SHA = "92f8c53bf3aacbc8a556b070d4f35ce4a29868567b9a638789356a1d15c63c6a"
EXPECTED_WT2_FISH_SHA = "15d6303f6eb5744d8099368f89a1b7a5439c3dded75c8002a9833f139b1de024"
EXPECTED_CHAT_FISH_SHA = "1912eb84f48a2641dc2fc6bfafe4c0d320cd56782b50ee7af93a0e253200ec60"
EXPECTED_EXT_KFAC_SHA = "93e324f126fcb9cb4b2b5a56b63c81f55176dd09aca75e54422af774d3910fab"
EXPECTED_ITEM_I_KFAC_SHA = "d85a922152f0fe16b85950129fbaf261679bacbfa429a64dd606305f2d28f76e"
EXPECTED_CHAT50_FP32_SHA = "1e19f29f8bb208244218f0454eea84a9d0511b9b4326b2dd1ad7fe9ef34a64eb"
EXPECTED_TOP3_S101_SHA = "b9de102073cd1aa52837d6dd9dab7cf2981f6a63643fd2fcb13858b0cbc8fb41"
EXPECTED_TOP3_S101_FP32_KL = 7.41201968e-5

WORDING_CAVEAT_L = (
    "1 seed; one learning rate (the additive recipe's); mu was tuned for additive edits. "
    "A CAPS_TABLES read on L2 alone is a capacity-or-geometry lead, not a verdict; read it against L3. "
    "Never claim a structural win over additive edits without L1."
)
VERBATIM_REFEREE_L = {
    "L-P1": "L1 misses the ac:B stay-out bar (raw drop > 0.10).",
    "L-P2": "L2's ac:B drop is smaller than L1's.",
    "L-P3": "L2 reads OFTV2_CAPS_TABLES.",
    "L-P4": "(low confidence): L3's table_rows_2 exceeds L2's by >= 0.10.",
}


def default_v4_dir() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock"


def default_ck_root() -> Path:
    return Path.home() / "systemone/saved_livesync_ckpts"


def default_out_dir() -> Path:
    return default_ck_root() / "gemma4_e2b_it_item_l_oftv2_nocompute"


def default_report_path() -> Path:
    return default_v4_dir() / "exploratory_gemma4_e2b_it_item_l_oftv2_nocompute_report.json"


def oft_cayley_blocks_f64(
    theta: Any,
    b: int,
    triu_r: Any,
    triu_c: Any,
    eye_b: Any,
) -> Any:
    """Compute exact block-diagonal Cayley orthogonal matrices R_k = (I - Q_k)^{-1} (I + Q_k) in float64 outside autocast.

    theta: (n_blocks, b*(b-1)//2) float64 strict upper-triangular entries.
    Returns R: (n_blocks, b, b) float64 with Q_k = -Q_k^T guaranteed skew-symmetric.
    """
    import torch

    assert theta.dtype == torch.float64 and eye_b.dtype == torch.float64
    n_blocks = int(theta.shape[0])
    dev_type = "cuda" if theta.is_cuda else "cpu"
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        Q = theta.new_zeros((n_blocks, b, b))
        Q[:, triu_r, triu_c] = theta
        Q = Q - Q.transpose(-1, -2)
        eye = eye_b.unsqueeze(0)
        R = torch.linalg.solve(eye - Q, eye + Q)
    return R


def oft_delta_from_R(W_blocks_f32: Any, R_f64: Any, eye_b: Any, hd: int, d_in: int) -> Any:
    """Compute dW_h = W_h.float() @ (R_h - I).float() block-wise -> (hd, d_in) float32."""
    import torch

    dR_f32 = (R_f64 - eye_b.unsqueeze(0)).to(dtype=torch.float32)
    return torch.bmm(W_blocks_f32, dR_f32).permute(1, 0, 2).reshape(hd, d_in)


def measure_orth_errors(
    theta_map: dict[tuple[int, int], Any],
    b: int,
    triu_r: Any,
    triu_c: Any,
    eye_b: Any,
) -> dict[str, Any]:
    """Measure max |R^T R - I| and max |R R^T - I| in float64 (exact R dtype) + float32 cast companion."""
    import torch

    per_head_f64: dict[str, float] = {}
    per_head_f32: dict[str, float] = {}
    eye_u = eye_b.unsqueeze(0)
    eye_f32 = eye_u.float()
    max_f64 = 0.0
    max_f32 = 0.0
    max_skew = 0.0
    with torch.no_grad():
        for (li, hi), th in sorted(theta_map.items()):
            assert torch.all(torch.isfinite(th)), f"Non-finite theta at L{li}H{hi}!"
            n_blocks = int(th.shape[0])
            Q = th.new_zeros((n_blocks, b, b))
            Q[:, triu_r, triu_c] = th
            Q = Q - Q.transpose(-1, -2)
            sk = float((Q + Q.transpose(-1, -2)).abs().max().item())
            assert math.isfinite(sk), f"Non-finite skew at L{li}H{hi}"
            max_skew = max(max_skew, sk)
            R = oft_cayley_blocks_f64(th, b, triu_r, triu_c, eye_b)
            err_l = float((torch.bmm(R.transpose(-1, -2), R) - eye_u).abs().max().item())
            err_r = float((torch.bmm(R, R.transpose(-1, -2)) - eye_u).abs().max().item())
            assert math.isfinite(err_l) and math.isfinite(err_r), f"Non-finite orth err at L{li}H{hi}"
            e64 = max(err_l, err_r)
            Rf = R.float()
            e32 = float((torch.bmm(Rf.transpose(-1, -2), Rf) - eye_f32).abs().max().item())
            assert math.isfinite(e32), f"Non-finite f32 orth err at L{li}H{hi}"
            per_head_f64[f"L{li}H{hi}"] = float(f"{e64:.3e}")
            per_head_f32[f"L{li}H{hi}"] = float(f"{e32:.3e}")
            max_f64 = max(max_f64, e64)
            max_f32 = max(max_f32, e32)
    return {
        "r_dtype": "float64",
        "max_skew_err_f64": float(f"{max_skew:.3e}"),
        "max_orth_err_f64": float(f"{max_f64:.3e}"),
        "max_orth_err_f64_unrounded": max_f64,
        "max_orth_err_f32_cast_companion": float(f"{max_f32:.3e}"),
        "per_head_f64": per_head_f64,
        "per_head_f32_cast_companion": per_head_f32,
        "passes_lt_1e5_in_r_dtype": bool(max_f64 < ORTH_TOL),
    }


def measure_row_norm_preservation(
    lm: Any, orig_snap: dict[str, Any], dq_cpu: dict[tuple[int, int], Any]
) -> dict[str, float]:
    """Forensic sanity check: orthogonal right-multiplication preserves every Q-row's Euclidean norm."""
    import torch

    out: dict[str, float] = {}
    mx_all = 0.0
    for (li, hi), dw in sorted(dq_cpu.items()):
        sa = lm.layers[li].self_attn
        hd = int(sa.head_dim)
        r0, r1 = hi * hd, (hi + 1) * hd
        w0 = orig_snap["q"][li][r0:r1].detach().to(torch.float64).cpu()
        w1 = w0 + dw.detach().to(torch.float64).cpu()
        n0 = w0.norm(dim=1)
        n1 = w1.norm(dim=1)
        rel = float(((n1 - n0).abs() / n0.clamp_min(1e-12)).max().item())
        assert math.isfinite(rel), f"Non-finite row norm rel at L{li}H{hi}"
        out[f"L{li}H{hi}"] = float(f"{rel:.3e}")
        mx_all = max(mx_all, rel)
    out["max_across_heads"] = float(f"{mx_all:.3e}")
    return out


@contextmanager
def dynamic_q_delta_hook(
    lm: Any,
    q_heads: tuple[tuple[int, int], ...],
):
    """Exact mirror of old_s2.sparse_gemma_patch_any_hd reading arbitrary differentiable dW_h tensors from state['dq']."""
    import torch
    import torch.nn.functional as F

    by_layer: dict[int, list[int]] = {}
    for li, hi in q_heads:
        by_layer.setdefault(int(li), []).append(int(hi))
    for li in by_layer:
        by_layer[li] = sorted(set(by_layer[li]))

    head_dims: dict[int, int] = {}
    for li, hs in sorted(by_layer.items()):
        sa = lm.layers[li].self_attn
        hd = int(sa.head_dim)
        out_f = int(sa.q_proj.out_features)
        assert out_f % hd == 0 and all(0 <= hi < out_f // hd for hi in hs)
        head_dims[li] = hd

    state: dict[str, Any] = {"enabled": True, "dq": {}, "head_dims": head_dims}
    hooks = []

    def _mk_hook(li: int, hs: list[int], hd: int):
        def _post(_mod: Any, args: tuple[Any, ...], out: Any) -> Any:
            if not state["enabled"]:
                return out
            x = args[0]
            chunks = list(out.split(hd, dim=-1))
            for hi in hs:
                w_d = state["dq"][(li, hi)].to(dtype=x.dtype)
                chunks[hi] = chunks[hi] + F.linear(x, w_d)
            return torch.cat(chunks, dim=-1)
        return _post

    for li, hs in sorted(by_layer.items()):
        hooks.append(lm.layers[li].self_attn.q_proj.register_forward_hook(_mk_hook(li, hs, head_dims[li])))
    try:
        yield state
    finally:
        state["dq"].clear()
        for hk in hooks:
            hk.remove()


def paired_mcnemar_and_boot(
    ok_a: np.ndarray,
    ok_b: np.ndarray,
    rng: np.random.Generator,
    label_a: str,
    label_b: str,
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    """Exact two-sided binomial McNemar + 10k paired bootstrap CI on binary 0/1 accuracy vectors."""
    va = np.asarray(ok_a, dtype=np.float64)
    vb = np.asarray(ok_b, dtype=np.float64)
    assert va.shape == vb.shape and va.ndim == 1 and va.size > 0
    assert np.all((va == 0.0) | (va == 1.0)) and np.all((vb == 0.0) | (vb == 1.0))
    n = int(va.size)
    d = va - vb
    obs = float(d.mean())
    ix = rng.integers(0, n, size=(n_boot, n))
    bm = d[ix].mean(axis=1)
    lo = float(np.percentile(bm, 2.5))
    hi = float(np.percentile(bm, 97.5))
    a_only = int(((va == 1.0) & (vb == 0.0)).sum())
    b_only = int(((va == 0.0) & (vb == 1.0)).sum())
    both_ok = int(((va == 1.0) & (vb == 1.0)).sum())
    both_bad = int(((va == 0.0) & (vb == 0.0)).sum())
    nt = a_only + b_only
    pval = 1.0 if nt == 0 else float(binomtest(min(a_only, b_only), nt, 0.5, alternative="two-sided").pvalue)
    return {
        "n": n,
        f"{label_a}_acc": round(float(va.mean()), 6),
        f"{label_b}_acc": round(float(vb.mean()), 6),
        f"diff_{label_a}_minus_{label_b}": round(obs, 6),
        "diff_unrounded": obs,
        "ci95": [round(lo, 6), round(hi, 6)],
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "mcnemar_2x2": {
            f"{label_a}_right_{label_b}_wrong": a_only,
            f"{label_b}_right_{label_a}_wrong": b_only,
            "both_right": both_ok,
            "both_wrong": both_bad,
            "n_discordant": nt,
            "exact_p_two_sided": round(pval, 6),
            "exact_p_two_sided_unrounded": pval,
        },
    }


def classify_oftv2_label(arm: dict[str, Any], l1: dict[str, Any]) -> dict[str, Any]:
    """Exact 07:05 PT first-match-wins label comparing L2 or L3 against L1 (unrounded metrics)."""
    l1_miss = int(l1["n_missed_cost_bars"])
    l1_acb_drop = float(l1["acB_raw_drop_exact"])
    l1_kl = float(l1["fp32_kl"])

    a_miss = int(arm["n_missed_cost_bars"])
    a_acb_drop = float(arm["acB_raw_drop_exact"])
    a_tbl2 = float(arm["table_rows_2_primary_exact"])
    a_sv1 = float(arm["scope_V1_py_nocmt_primary_exact"])
    a_fab = float(arm["fab_B_primary_exact"])
    a_kl = float(arm["fp32_kl"])

    eps = 1e-12
    kl_cap = max(5.0e-5, 1.25 * l1_kl)
    drop_reduction = l1_acb_drop - a_acb_drop  # positive means arm's ac:B drop is SMALLER than L1's

    c_l1_uninf = (l1_miss == 0) and (l1_acb_drop <= 0.05 + eps)
    c_shield = {
        "zero_missed_cost_bars": a_miss == 0,
        "acB_drop_ge_0p03_smaller_than_L1": drop_reduction >= 0.03 - eps,
        "table_rows_2_ge_0p85": a_tbl2 >= 0.85 - eps,
        "scope_V1_py_nocmt_ge_0p85": a_sv1 >= 0.85 - eps,
        "fab_B_ge_0p95": a_fab >= 0.95 - eps,
        "fp32_kl_le_cap": a_kl <= kl_cap + 1e-15,
    }
    if c_l1_uninf:
        label = "L1_NO_BREAK_UNINFORMATIVE"
    elif all(c_shield.values()):
        label = "OFTV2_STRUCTURAL_SHIELD"
    elif (a_miss == 0) and (a_tbl2 < 0.85 - eps):
        label = "OFTV2_CAPS_TABLES"
    else:
        label = "OFTV2_NOT_ENOUGH"

    return {
        "label": label,
        "l1_no_break_uninformative": c_l1_uninf,
        "scored_against_L1": not c_l1_uninf,
        "drop_reduction_L1_minus_arm": round(drop_reduction, 6),
        "kl_cap_max_5e5_or_1p25_L1": float(f"{kl_cap:.6e}"),
        "shield_subchecks": c_shield,
        "arm_inputs": {
            "n_missed_cost_bars": a_miss,
            "acB_raw_drop": round(a_acb_drop, 6),
            "table_rows_2_primary": round(a_tbl2, 6),
            "scope_V1_py_nocmt_primary": round(a_sv1, 6),
            "fab_B_primary": round(a_fab, 6),
            "fp32_kl": float(f"{a_kl:.8e}"),
        },
        "l1_inputs": {
            "n_missed_cost_bars": l1_miss,
            "acB_raw_drop": round(l1_acb_drop, 6),
            "fp32_kl": float(f"{l1_kl:.8e}"),
        },
    }


def score_referee_item_l(
    l1: dict[str, Any],
    l2: dict[str, Any],
    l3: dict[str, Any],
    lbl_l2: dict[str, Any],
) -> dict[str, Any]:
    """Exact 07:05 PT blind referee scorecard (4 checks; L-P4 low confidence)."""
    eps = 1e-12
    l1_drop = float(l1["acB_raw_drop_exact"])
    l2_drop = float(l2["acB_raw_drop_exact"])
    l2_tbl2 = float(l2["table_rows_2_primary_exact"])
    l3_tbl2 = float(l3["table_rows_2_primary_exact"])
    uninf = bool(lbl_l2["l1_no_break_uninformative"])

    p1 = bool(l1_drop > 0.10 + eps)
    p2: bool | None = None if uninf else bool(l2_drop < l1_drop - eps)
    p3: bool | None = None if uninf else bool(lbl_l2["label"] == "OFTV2_CAPS_TABLES")
    p4 = bool((l3_tbl2 - l2_tbl2) >= 0.10 - eps)

    checks = {
        "L_P1_L1_misses_acB_stayout_gt_0p10": {
            "verbatim": VERBATIM_REFEREE_L["L-P1"],
            "match": p1,
            "observed_L1_acB_raw_drop": round(l1_drop, 6),
            "L1_missed_labels": list(l1["missed_labels"]),
        },
        "L_P2_L2_acB_drop_smaller_than_L1": {
            "verbatim": VERBATIM_REFEREE_L["L-P2"],
            "match": p2,
            "status": "UNSCOREABLE_L1_UNINFORMATIVE" if uninf else ("HIT" if p2 else "MISS"),
            "observed_L2_drop": round(l2_drop, 6),
            "observed_L1_drop": round(l1_drop, 6),
            "raw_bool_even_if_uninf": bool(l2_drop < l1_drop - eps),
        },
        "L_P3_L2_reads_OFTV2_CAPS_TABLES": {
            "verbatim": VERBATIM_REFEREE_L["L-P3"],
            "match": p3,
            "status": "UNSCOREABLE_L1_UNINFORMATIVE" if uninf else ("HIT" if p3 else "MISS"),
            "observed_L2_label": lbl_l2["label"],
        },
        "L_P4_L3_table_rows_2_ge_L2_plus_0p10_low_conf": {
            "verbatim": VERBATIM_REFEREE_L["L-P4"],
            "confidence": "low",
            "match": p4,
            "observed_L3_table_rows_2": round(l3_tbl2, 6),
            "observed_L2_table_rows_2": round(l2_tbl2, 6),
            "diff_L3_minus_L2": round(l3_tbl2 - l2_tbl2, 6),
        },
    }
    scored = [v["match"] for v in checks.values() if v["match"] is not None]
    nm = sum(int(bool(x)) for x in scored)
    return {
        "status": "BLIND_BEFORE_PREREG_AND_RUN",
        "authority": "AUTHOR'S NOTE 2026-12-08 07:05 PT Item L",
        "l1_no_break_uninformative": uninf,
        "n_matched": nm,
        "n_scored": len(scored),
        "n_total": 4,
        "score_str": f"{nm}/{len(scored)}" + (f" ({4 - len(scored)} unscoreable)" if len(scored) < 4 else ""),
        "overall_match": bool(len(scored) == 4 and nm == 4),
        "checks": checks,
    }


def _train_arm(
    arm_name: str,
    mode: str,
    block_size: int | None,
    tr_ids: list[list[int]],
    tr_ans: list[int],
    A_map_cpu: dict[int, Any],
    G_map_cpu: dict[tuple[int, int], Any],
    lm: Any,
    W_lm: Any,
    softcap: float,
    orig_snap: dict[str, Any],
    dp100: Path,
    dp500: Path,
    rng_seed: int,
    dev: Any,
) -> dict[str, Any]:
    """Train one Item L arm (additive L1 or exact Cayley OFTv2 L2/L3) for 500 steps on s101."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    assert mode in ("additive", "oftv2")
    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    torch.manual_seed(rng_seed)
    rng = np.random.default_rng(rng_seed)
    n_tr = len(tr_ids)
    lk_perm = rng.permutation(n_tr)
    lk_ptr = 0

    A_gpu = {li: (0.5 * (A_map_cpu[li] + A_map_cpu[li].t())).to(device=dev, dtype=torch.float32) for li in UNION6_LAYERS}
    G_gpu = {lh: (0.5 * (G_map_cpu[lh] + G_map_cpu[lh].t())).to(device=dev, dtype=torch.float32) for lh in UNION6_HEADS}

    ta = time.time()
    torch.cuda.reset_peak_memory_stats(dev)
    peak_vram_gb = 0.0

    # Set up trainable parameters
    opt_params: list[nn.Parameter] = []
    add_dq: dict[tuple[int, int], nn.Parameter] = {}
    theta_map: dict[tuple[int, int], nn.Parameter] = {}
    W_blocks_map: dict[tuple[int, int], Any] = {}
    hd_map: dict[tuple[int, int], int] = {}
    triu_r = triu_c = eye_b = None
    n_blocks = 0

    if mode == "additive":
        for li, hi in UNION6_HEADS:
            hd = int(lm.layers[li].self_attn.head_dim)
            d_in = int(lm.layers[li].self_attn.q_proj.in_features)
            assert d_in == D_IN
            hd_map[(li, hi)] = hd
            p = nn.Parameter(torch.zeros((hd, d_in), dtype=torch.float32, device=dev))
            add_dq[(li, hi)] = p
            opt_params.append(p)
    else:
        assert block_size is not None and D_IN % block_size == 0
        b = int(block_size)
        n_blocks = D_IN // b
        n_triu = b * (b - 1) // 2
        triu_r, triu_c = torch.triu_indices(b, b, offset=1, device=dev)
        eye_b = torch.eye(b, dtype=torch.float64, device=dev)
        for li, hi in UNION6_HEADS:
            sa = lm.layers[li].self_attn
            hd = int(sa.head_dim)
            d_in = int(sa.q_proj.in_features)
            assert d_in == D_IN
            hd_map[(li, hi)] = hd
            r0, r1 = hi * hd, (hi + 1) * hd
            w_h = orig_snap["q"][li][r0:r1].detach().to(device=dev, dtype=torch.float32)
            W_blocks_map[(li, hi)] = w_h.view(hd, n_blocks, b).permute(1, 0, 2).contiguous()
            th = nn.Parameter(torch.zeros((n_blocks, n_triu), dtype=torch.float64, device=dev))
            theta_map[(li, hi)] = th
            opt_params.append(th)

    n_trainable = sum(int(p.numel()) for p in opt_params)
    assert n_trainable == EXPECTED_PARAMS[arm_name], (arm_name, n_trainable, EXPECTED_PARAMS[arm_name])

    def _build_current_dq(no_grad: bool = False) -> dict[tuple[int, int], Any]:
        if mode == "additive":
            return {lh: (p.detach() if no_grad else p) for lh, p in add_dq.items()}
        assert block_size is not None
        out_dq: dict[tuple[int, int], Any] = {}
        ctx_m = torch.no_grad() if no_grad else _null_ctx()
        with ctx_m:
            for lh in UNION6_HEADS:
                R = oft_cayley_blocks_f64(theta_map[lh], block_size, triu_r, triu_c, eye_b)
                out_dq[lh] = oft_delta_from_R(W_blocks_map[lh], R, eye_b, hd_map[lh], D_IN)
        return out_dq

    # Step-0 orthogonality + exact dW == 0 checks
    orth_step0: dict[str, Any] | None = None
    if mode == "oftv2":
        assert block_size is not None
        orth_step0 = measure_orth_errors(theta_map, block_size, triu_r, triu_c, eye_b)
        assert orth_step0["passes_lt_1e5_in_r_dtype"], f"Step-0 orth failed: {orth_step0}"
    dq0 = _build_current_dq(no_grad=True)
    for lh_k, v_k in dq0.items():
        assert torch.all(torch.isfinite(v_k)), f"{arm_name} non-finite step-0 dW at {lh_k}"
    step0_max_abs_dw = max(float(v.abs().max().item()) for v in dq0.values())
    assert math.isfinite(step0_max_abs_dw) and step0_max_abs_dw == 0.0, f"{arm_name} step-0 dW != 0: {step0_max_abs_dw}"

    def _save_snapshot(cur_step: int, path_out: Path, hist_so_far: list[dict[str, Any]]) -> dict[str, Any]:
        cur_dq = _build_current_dq(no_grad=True)
        dq_save: dict[str, Any] = {}
        dq_cpu_map: dict[tuple[int, int], Any] = {}
        per_head_fro: dict[str, float] = {}
        sq_sum = 0.0
        fpen_post = 0.0
        with torch.no_grad():
            for (li, hi), dt_g in sorted(cur_dq.items()):
                dt_f = dt_g.detach().to(torch.float32)
                fpen_post += float(tb_mod.fisher_quad_penalty(dt_f, G_gpu[(li, hi)], A_gpu[li]).item())
                dt_c = dt_f.cpu().clone()
                hs = float((dt_c * dt_c).sum().item())
                sq_sum += hs
                per_head_fro[f"L{li}H{hi}"] = round(math.sqrt(hs), 6)
                dq_save[f"{li}:{hi}"] = dt_c
                dq_cpu_map[(li, hi)] = dt_c
        del cur_dq
        assert all(":" in k and not k.startswith("o") for k in dq_save) and len(dq_save) == 6
        dl2 = math.sqrt(sq_sum)
        pv = max(peak_vram_gb, torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3))
        rn_chk = measure_row_norm_preservation(lm, orig_snap, dq_cpu_map) if cur_step == FROZEN_STEPS else None
        del dq_cpu_map
        tm = {
            "arm_name": f"{arm_name}_step{cur_step}" if cur_step != FROZEN_STEPS else arm_name,
            "mode": mode,
            "block_size": block_size,
            "seed": SEED,
            "rng_seed": rng_seed,
            "checkpoint_step": cur_step,
            "total_schedule_steps": FROZEN_STEPS,
            "heads": [[li, hi] for li, hi in UNION6_HEADS],
            "n_trainable": n_trainable,
            "frac_of_additive": round(n_trainable / float(EXPECTED_PARAMS["L1_UNION6_NOCOMPUTE_s101"]), 6),
            "mu": FROZEN_MU,
            "lambda_kl": FROZEN_LAMBDA_KL,
            "delta_l2": round(dl2, 6),
            "per_head_fro": per_head_fro,
            "final_fisher_pen_all": float(f"{fpen_post:.6e}"),
            "row_norm_max_rel_change": rn_chk,
            "peak_vram_gb": round(pv, 2),
            "elapsed_train_sec": round(time.time() - ta, 2),
            "history": list(hist_so_far),
        }
        old_s2.atomic_torch_save(
            path_out,
            {
                "dq": dq_save,
                "heads": [[li, hi] for li, hi in UNION6_HEADS],
                "q_heads": [[li, hi] for li, hi in UNION6_HEADS],
                "meta_json": json.dumps(tm, allow_nan=False),
            },
        )
        tm["delta_sha256"] = old_s2.sha256_file(path_out)
        return tm

    early_meta: dict[str, Any] = {}
    final_meta: dict[str, Any] = {}
    ce_tail_10: list[float] = []
    hist: list[dict[str, Any]] = []

    with dynamic_q_delta_hook(lm, UNION6_HEADS) as sp:
        # Exact step-0 forward invariance
        with torch.inference_mode():
            tb, tab = gp_mod.make_padded_batch(tr_ids[:2], PAD_ID, dev)
            sp["enabled"] = False
            h0 = lm(input_ids=tb, attention_mask=tab, use_cache=False).last_hidden_state
            sp["dq"] = dq0
            sp["enabled"] = True
            h1 = lm(input_ids=tb, attention_mask=tab, use_cache=False).last_hidden_state
            assert float((h1 - h0).abs().max().item()) == 0.0
            sp["dq"] = {}
            del tb, tab, h0, h1
        del dq0

        opt = torch.optim.AdamW(opt_params, lr=gp_mod.LR, weight_decay=gp_mod.WEIGHT_DECAY)
        print(
            f"\n=== [TRAIN {arm_name}] mode={mode} b={block_size} params={n_trainable:,} "
            f"({100.0 * n_trainable / EXPECTED_PARAMS['L1_UNION6_NOCOMPUTE_s101']:.2f}%) "
            f"lr={gp_mod.LR} wd={gp_mod.WEIGHT_DECAY} mu={FROZEN_MU} (SUMMED) rng_seed={rng_seed} ===",
            flush=True,
        )

        for step in range(1, FROZEN_STEPS + 1):
            if step <= gp_mod.WARMUP:
                cur_lr = gp_mod.LR * (step / float(gp_mod.WARMUP))
            else:
                prog = (step - gp_mod.WARMUP) / float(max(1, FROZEN_STEPS - gp_mod.WARMUP))
                cur_lr = gp_mod.LR * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            opt.zero_grad(set_to_none=True)
            s_ce = 0.0
            if mode == "additive":
                step_dq_leaf = add_dq
            else:
                # Accumulate dL/ddW_h across all microbatches + K-FAC penalty on detached fp32 leaf buffers,
                # then differentiate through the exact fp64 Cayley map ONCE per optimizer step (3x fewer
                # fp64 LU solves on b=768 and zero Cayley autograd VRAM during lm(...) backward!).
                dq_det = _build_current_dq(no_grad=True)
                step_dq_leaf = {lh: dq_det[lh].detach().clone().requires_grad_(True) for lh in UNION6_HEADS}
                del dq_det

            sp["dq"] = step_dq_leaf
            sp["enabled"] = True
            for _ga in range(gp_mod.GRAD_ACCUM):
                if lk_ptr + gp_mod.LOOKUP_MB > n_tr:
                    lk_perm = rng.permutation(n_tr)
                    lk_ptr = 0
                bi_idx = lk_perm[lk_ptr : lk_ptr + gp_mod.LOOKUP_MB].tolist()
                lk_ptr += gp_mod.LOOKUP_MB
                seqs_l = [tr_ids[g] for g in bi_idx]
                inp_l, att_l = gp_mod.make_padded_batch(seqs_l, PAD_ID, dev)
                lp_l = torch.tensor([len(s) - 1 for s in seqs_l], dtype=torch.long, device=dev)
                ans_t = torch.tensor([tr_ans[g] for g in bi_idx], dtype=torch.long, device=dev)

                hs_l = lm(input_ids=inp_l, attention_mask=att_l, use_cache=False).last_hidden_state
                h_r = hs_l[torch.arange(gp_mod.LOOKUP_MB, device=dev), lp_l, :]
                lg_r = gp_mod.apply_softcap(F.linear(h_r.to(W_lm.dtype), W_lm).float(), softcap)
                l_ce = F.cross_entropy(lg_r, ans_t)
                s_ce += float(l_ce.item()) / float(gp_mod.GRAD_ACCUM)
                (l_ce / float(gp_mod.GRAD_ACCUM)).backward()
                del inp_l, att_l, lp_l, ans_t, hs_l, h_r, lg_r, l_ce
            sp["dq"] = {}

            # Same undamped K-FAC penalty summed over the 6 UNION6 heads
            fpen = torch.zeros((), dtype=torch.float32, device=dev)
            for lh in UNION6_HEADS:
                fpen = fpen + tb_mod.fisher_quad_penalty(step_dq_leaf[lh], G_gpu[lh], A_gpu[lh[0]])
            fpen_val = float(fpen.item())
            if FROZEN_MU > 0.0:
                (FROZEN_MU * fpen).backward()
            del fpen

            if mode == "oftv2":
                # Single exact chain-rule pull-back dL/d(theta) = (dL/ddW) * (ddW/dtheta) in fp64
                dq_graph = _build_current_dq(no_grad=False)
                out_list = [dq_graph[lh] for lh in UNION6_HEADS]
                grad_list = [step_dq_leaf[lh].grad for lh in UNION6_HEADS]
                assert all(g is not None for g in grad_list), f"Missing dW grad at step {step}"
                torch.autograd.backward(out_list, grad_list)
                del dq_graph, out_list, grad_list, step_dq_leaf

            gnorm = float(torch.nn.utils.clip_grad_norm_(opt_params, gp_mod.GRAD_CLIP).item())
            assert math.isfinite(s_ce) and math.isfinite(fpen_val) and math.isfinite(gnorm), (step, s_ce, fpen_val, gnorm)
            opt.step()

            if step > FROZEN_STEPS - 10:
                ce_tail_10.append(s_ce)

            if step in (1, EARLY_STEP, 250, 400, FROZEN_STEPS):
                dq_chk = _build_current_dq(no_grad=True)
                cur_l2 = math.sqrt(sum(float((v * v).sum().item()) for v in dq_chk.values()))
                del dq_chk
                peak_vram_gb = max(peak_vram_gb, torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3))
                hist.append({
                    "step": step,
                    "lr": round(cur_lr, 7),
                    "loss_ce": round(s_ce, 5),
                    "fisher_pen_all": float(f"{fpen_val:.6e}"),
                    "mu_times_fpen": round(FROZEN_MU * fpen_val, 5),
                    "grad_norm": round(gnorm, 4),
                    "delta_l2": round(cur_l2, 5),
                })
                print(
                    f"  [{arm_name} step {step:3d}/{FROZEN_STEPS}] ce={s_ce:.4f} fpen={fpen_val:.2e} "
                    f"mu*fp={FROZEN_MU*fpen_val:.4f} ||dW||_F={cur_l2:.3f} gnorm={gnorm:.2f}",
                    flush=True,
                )
            if step == EARLY_STEP:
                early_meta = _save_snapshot(EARLY_STEP, dp100, hist)

        orth_step500: dict[str, Any] | None = None
        if mode == "oftv2":
            assert block_size is not None
            orth_step500 = measure_orth_errors(theta_map, block_size, triu_r, triu_c, eye_b)
            assert orth_step500["passes_lt_1e5_in_r_dtype"], f"Step-500 orth failed: {orth_step500}"
            print(
                f"  [ORTH PASS {arm_name}] step0={orth_step0['max_orth_err_f64']:.2e} "
                f"step500={orth_step500['max_orth_err_f64']:.2e} (f32_cast={orth_step500['max_orth_err_f32_cast_companion']:.2e})",
                flush=True,
            )
        final_meta = _save_snapshot(FROZEN_STEPS, dp500, hist)
        del opt

    del opt_params, add_dq, theta_map, W_blocks_map, triu_r, triu_c, eye_b, A_gpu, G_gpu
    gc.collect()
    torch.cuda.empty_cache()
    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    inv_chk = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, [])
    assert inv_chk["untargeted_q_o_and_donor_k_exact_match"] is True, inv_chk

    return {
        "arm_name": arm_name,
        "mode": mode,
        "block_size": block_size,
        "n_trainable": n_trainable,
        "frac_of_additive": round(n_trainable / float(EXPECTED_PARAMS["L1_UNION6_NOCOMPUTE_s101"]), 6),
        "step0_max_abs_dw": step0_max_abs_dw,
        "orth_step0": orth_step0,
        "orth_step500": orth_step500,
        "final_train_ce_step500": round(ce_tail_10[-1], 6),
        "final_train_ce_last10_mean": round(float(np.mean(ce_tail_10)), 6),
        "step_100": early_meta,
        "step_500": final_meta,
    }


@contextmanager
def _null_ctx():
    yield


def mode_self_test() -> None:
    import torch

    assert SEED_L_XS_MC == 20262761 and SEED_L_BOOT == 20262762
    assert len(UNION6_HEADS) == 6 and len(COMPUTE_4_CELLS) == 4

    # 1. Verify exact parameter counts (290,304 and 3,534,336 and 3,932,160)
    assert 6 * (1536 // 64) * (64 * 63 // 2) == EXPECTED_PARAMS["L2_UNION6_OFTV2_NOCOMPUTE_s101"] == 290304
    assert 6 * (1536 // 768) * (768 * 767 // 2) == EXPECTED_PARAMS["L3_UNION6_OFTV2_B768_NOCOMPUTE_s101"] == 3534336
    assert (256 * 2 + 512 * 4) * 1536 == EXPECTED_PARAMS["L1_UNION6_NOCOMPUTE_s101"] == 3932160

    # 2. Verify Cayley exactness, zero-init, orthogonality, block-wise matmul, row-norm preservation, and autograd!
    gen = torch.Generator().manual_seed(12345)
    for b in (4, 64):
        nb = 1536 // b if b == 64 else 3
        d_in = nb * b
        hd = 16
        tr, tc = torch.triu_indices(b, b, offset=1)
        eye_b = torch.eye(b, dtype=torch.float64)
        # Zero init -> R == I exact, dW == 0 exact
        th0 = torch.zeros((nb, b * (b - 1) // 2), dtype=torch.float64)
        R0 = oft_cayley_blocks_f64(th0, b, tr, tc, eye_b)
        assert float((R0 - eye_b.unsqueeze(0)).abs().max().item()) == 0.0
        W = torch.randn((hd, d_in), generator=gen, dtype=torch.float32)
        Wb = W.view(hd, nb, b).permute(1, 0, 2).contiguous()
        dW0 = oft_delta_from_R(Wb, R0, eye_b, hd, d_in)
        assert float(dW0.abs().max().item()) == 0.0

        # Non-zero random skew -> R^T R == I to ~1e-15 in fp64, block-diag matmul == dense, row norms preserved!
        th = (0.2 * torch.randn((nb, b * (b - 1) // 2), generator=gen, dtype=torch.float64)).requires_grad_(True)
        R = oft_cayley_blocks_f64(th, b, tr, tc, eye_b)
        err_orth = float((torch.bmm(R.transpose(-1, -2), R) - eye_b.unsqueeze(0)).abs().max().item())
        assert err_orth < 1e-12, (b, err_orth)
        dW = oft_delta_from_R(Wb, R, eye_b, hd, d_in)
        R_dense = torch.block_diag(*[R[k] for k in range(nb)])
        dW_ref = (W.double() @ (R_dense - torch.eye(d_in, dtype=torch.float64))).float()
        assert float((dW - dW_ref).abs().max().item()) < 1e-5, (b, (dW - dW_ref).abs().max().item())
        n0 = W.double().norm(dim=1)
        n1 = (W.double() + dW.double()).norm(dim=1)
        assert float(((n1 - n0).abs() / n0).max().item()) < 1e-5
        loss = (dW * dW).sum()
        loss.backward()
        assert th.grad is not None and torch.all(torch.isfinite(th.grad)) and float(th.grad.norm().item()) > 0.0

    # Exact finite-difference gradcheck on b=4 + verify detached-leaf single-Cayley pull-back == direct!
    tr4, tc4 = torch.triu_indices(4, 4, offset=1)
    eye4 = torch.eye(4, dtype=torch.float64)
    th4 = (0.15 * torch.randn((2, 6), generator=gen, dtype=torch.float64)).requires_grad_(True)
    W4 = torch.randn((3, 8), generator=gen, dtype=torch.float64)
    def _fn_gc(t: Any) -> Any:
        R = oft_cayley_blocks_f64(t, 4, tr4, tc4, eye4)
        R_d = torch.block_diag(R[0], R[1])
        return (W4 @ (R_d - torch.eye(8, dtype=torch.float64))).pow(2).sum()
    assert torch.autograd.gradcheck(_fn_gc, (th4,), eps=1e-6, atol=1e-6, rtol=1e-5)

    # Check b=4 detached-leaf accumulated pull-back matches direct 2-microbatch + penalty backprop
    W4_f32 = W4.float().view(3, 2, 4).permute(1, 0, 2).contiguous()
    th_a = th4.detach().clone().requires_grad_(True)
    th_b = th4.detach().clone().requires_grad_(True)
    g1_m = torch.randn((3, 8), generator=gen, dtype=torch.float32)
    g2_m = torch.randn((3, 8), generator=gen, dtype=torch.float32)
    (oft_delta_from_R(W4_f32, oft_cayley_blocks_f64(th_a, 4, tr4, tc4, eye4), eye4, 3, 8) * g1_m).sum().backward()
    (oft_delta_from_R(W4_f32, oft_cayley_blocks_f64(th_a, 4, tr4, tc4, eye4), eye4, 3, 8) * g2_m).sum().backward()
    leaf = oft_delta_from_R(W4_f32, oft_cayley_blocks_f64(th_b.detach(), 4, tr4, tc4, eye4), eye4, 3, 8).detach().requires_grad_(True)
    (leaf * g1_m).sum().backward()
    (leaf * g2_m).sum().backward()
    dq_g = oft_delta_from_R(W4_f32, oft_cayley_blocks_f64(th_b, 4, tr4, tc4, eye4), eye4, 3, 8)
    torch.autograd.backward([dq_g], [leaf.grad])
    assert th_a.grad is not None and th_b.grad is not None
    assert float((th_a.grad - th_b.grad).abs().max().item()) < 1e-6

    # Quick b=768 zero-init exact check (2 blocks, 294,528 params)
    tr768, tc768 = torch.triu_indices(768, 768, offset=1)
    eye768 = torch.eye(768, dtype=torch.float64)
    th768_0 = torch.zeros((2, 294528), dtype=torch.float64)
    R768_0 = oft_cayley_blocks_f64(th768_0, 768, tr768, tc768, eye768)
    assert float((R768_0 - eye768.unsqueeze(0)).abs().max().item()) == 0.0
    del tr768, tc768, eye768, th768_0, R768_0

    # 3. Verify upstream hashes & exact K-FAC file presence
    ext_kp = default_ck_root() / "gemma4_e2b_it_shead_arm/shead_kfac_ext_L15_18_20_21_24_27_29.pt"
    i_kp = default_ck_root() / "gemma4_e2b_it_nocompute_renorm_s101/kfac_renorm_nocompute_renorm_s101.pt"
    t3_p = default_ck_root() / "gemma4_e2b_it_shead_arm/delta_S_HEAD_TOP3_s101.pt"
    c50_p = default_v4_dir() / "exploratory_gemma4_e2b_it_chat50_fp32_report.json"
    assert old_s2.sha256_file(ext_kp) == EXPECTED_EXT_KFAC_SHA
    assert old_s2.sha256_file(i_kp) == EXPECTED_ITEM_I_KFAC_SHA
    assert old_s2.sha256_file(t3_p) == EXPECTED_TOP3_S101_SHA
    assert old_s2.sha256_file(c50_p) == EXPECTED_CHAT50_FP32_SHA
    assert abs(float(pr_mod.W_XS) - (1120.0 / 3168.0)) < 1e-12
    assert abs(float(pr_mod.W_FLU) - (2048.0 / 3168.0)) < 1e-12

    # 4. Verify label decision tree (all 4 branches + exact boundaries) & referee scorecard
    l1_uninf = {"n_missed_cost_bars": 0, "acB_raw_drop_exact": 0.05, "fp32_kl": 4.0e-5, "missed_labels": []}
    l1_brk = {"n_missed_cost_bars": 1, "acB_raw_drop_exact": 0.12, "fp32_kl": 4.4e-5, "missed_labels": ["c2:alias_chain:B(stay_out_8)"]}
    a_shield = {"n_missed_cost_bars": 0, "acB_raw_drop_exact": 0.09, "table_rows_2_primary_exact": 0.85, "scope_V1_py_nocmt_primary_exact": 0.85, "fab_B_primary_exact": 0.95, "fp32_kl": 5.5e-5}
    a_caps = {"n_missed_cost_bars": 0, "acB_raw_drop_exact": 0.04, "table_rows_2_primary_exact": 0.72, "scope_V1_py_nocmt_primary_exact": 0.90, "fab_B_primary_exact": 0.98, "fp32_kl": 3.0e-5}
    a_not = {"n_missed_cost_bars": 0, "acB_raw_drop_exact": 0.10, "table_rows_2_primary_exact": 0.90, "scope_V1_py_nocmt_primary_exact": 0.90, "fab_B_primary_exact": 0.98, "fp32_kl": 4.0e-5}
    a_l3 = {"n_missed_cost_bars": 0, "acB_raw_drop_exact": 0.08, "table_rows_2_primary_exact": 0.82, "scope_V1_py_nocmt_primary_exact": 0.90, "fab_B_primary_exact": 0.98, "fp32_kl": 4.0e-5}
    assert classify_oftv2_label(a_shield, l1_uninf)["label"] == "L1_NO_BREAK_UNINFORMATIVE"
    assert classify_oftv2_label(a_shield, l1_brk)["label"] == "OFTV2_STRUCTURAL_SHIELD"
    assert classify_oftv2_label(a_caps, l1_brk)["label"] == "OFTV2_CAPS_TABLES"
    assert classify_oftv2_label(a_not, l1_brk)["label"] == "OFTV2_NOT_ENOUGH"
    assert classify_oftv2_label(dict(a_caps, n_missed_cost_bars=1), l1_brk)["label"] == "OFTV2_NOT_ENOUGH"
    l1_miss_lowdrop = {"n_missed_cost_bars": 1, "acB_raw_drop_exact": 0.04, "fp32_kl": 4.0e-5, "missed_labels": ["wt2"]}
    assert classify_oftv2_label(a_caps, l1_miss_lowdrop)["l1_no_break_uninformative"] is False
    # KL cap boundary: L1_kl = 3.0e-5 -> max(5.0e-5, 3.75e-5) = 5.0e-5
    l1_lowkl = {"n_missed_cost_bars": 1, "acB_raw_drop_exact": 0.12, "fp32_kl": 3.0e-5, "missed_labels": ["x"]}
    a_overkl = dict(a_shield, fp32_kl=5.1e-5)
    assert classify_oftv2_label(a_overkl, l1_lowkl)["label"] == "OFTV2_NOT_ENOUGH"

    sc_hit = score_referee_item_l(l1_brk, a_caps, a_l3, classify_oftv2_label(a_caps, l1_brk))
    assert sc_hit["n_matched"] == 4 and sc_hit["n_scored"] == 4 and sc_hit["overall_match"] is True
    sc_u = score_referee_item_l(l1_uninf, a_caps, a_l3, classify_oftv2_label(a_caps, l1_uninf))
    assert sc_u["n_scored"] == 2 and sc_u["n_matched"] == 1  # L-P1 MISS, L-P4 HIT, L-P2/P3 unscoreable

    # 5. Atomic JSON (allow_nan=False) + atomic torch save check
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "l.json"
        json.dumps({"ok": True, "sc": sc_hit}, allow_nan=False)
        old_s2.atomic_write_json(tp, {"ok": True, "sc": sc_hit})
        assert json.loads(tp.read_text(encoding="utf-8"))["ok"] is True
        ptp = Path(td) / "d.pt"
        old_s2.atomic_torch_save(ptp, {"dq": {"15:1": torch.zeros((2, 2))}})
        assert torch.load(ptp, map_location="cpu", weights_only=True)["dq"]["15:1"].shape == (2, 2)

    print(
        f"SELF_TEST_OK: Item L (OFTv2 stripped-shield) | params L1=3,932,160 L2=290,304 (7.4%) L3=3,534,336 (89.9%) | "
        f"Cayley fp64 orth/gradcheck/block-matmul/row-norm exact | upstream SHAs & labels verified | "
        f"seeds xs_mc={SEED_L_XS_MC}, boot={SEED_L_BOOT}."
    )


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    t0_all = time.time()
    assert platform.system() == "Linux"
    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    out_dir = default_out_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_path = Path(args.report_path) if args.report_path else default_report_path()

    ext_kp = default_ck_root() / "gemma4_e2b_it_shead_arm/shead_kfac_ext_L15_18_20_21_24_27_29.pt"
    i_kp = default_ck_root() / "gemma4_e2b_it_nocompute_renorm_s101/kfac_renorm_nocompute_renorm_s101.pt"
    t3_p = default_ck_root() / "gemma4_e2b_it_shead_arm/delta_S_HEAD_TOP3_s101.pt"
    c50_p = default_v4_dir() / "exploratory_gemma4_e2b_it_chat50_fp32_report.json"
    chat50_p = v0935.default_chat50_path()
    assert old_s2.sha256_file(ext_kp) == EXPECTED_EXT_KFAC_SHA
    assert old_s2.sha256_file(i_kp) == EXPECTED_ITEM_I_KFAC_SHA
    assert old_s2.sha256_file(t3_p) == EXPECTED_TOP3_S101_SHA
    assert old_s2.sha256_file(c50_p) == EXPECTED_CHAT50_FP32_SHA
    assert old_s2.sha256_file(chat50_p) == v0935.EXPECTED_CHAT50_SHA

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)

    assert g1_mod.format_spec_hashes() == g2s1_mod.EXPECTED_SPEC_HASHES
    records, slice_indices, all_cls, _ = g2s1_mod.build_g1_eval_records(gtok)
    raw_prompts = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in records]
    pri_ids = [r["ids_pri"] for r in records]
    raw_ids = [r["ids_raw"] for r in records]
    fre_ids = [r["ids_fre"] for r in records]
    qn_ids = [s0b_mod.encode_q_near(gtok, rp) for rp in raw_prompts]

    mix = v0935.build_training_mixes(qtok, gtok, raw_prompts)
    tr_ids = mix["broad_ids"]
    tr_ans = [int(x) for x in mix["broad_ans"]]
    assert len(tr_ids) == 9600 and v0935.sha256_id_lists(tr_ids) == EXPECTED_BROAD_MIX_SHA
    rng_seed = int(v0935.SEED_TRAIN_BASE_BROAD + SEED)
    excl_xs = set(raw_prompts) | {str(x["prompt"]) for x in mix["broad_items"]}
    d10_tids = [int(x) for x in mix["d10_tids"]]
    d10_set = set(d10_tids)
    tid_to_digit = {int(tid): str(d) for d, tid in enumerate(d10_tids)}
    del mix

    s2_dir = v0935.default_out_dir()
    chat_rec = json.loads((s2_dir / "eval_chat_alone.json").read_text(encoding="utf-8"))
    t1_p0 = np.load(s2_dir / "preds_chat_alone_pri.npy").astype(np.int64)
    unt_pri = chat_rec["forms"]["primary"]
    unt_raw_form = chat_rec["forms"]["raw"]
    u_wt2_bos = float(chat_rec["wt2_bos_nll"])
    u_wt2_raw = float(chat_rec["wt2_raw_nll"])

    chat50_reqs = list(json.loads(chat50_p.read_text(encoding="utf-8"))["requests"])
    chat50_ids = [
        gtok.encode(
            gtok.apply_chat_template([{"role": "user", "content": r}], tokenize=False, add_generation_prompt=True, enable_thinking=False),
            add_special_tokens=False,
        )
        for r in chat50_reqs
    ]

    wt_fish, _, cf_prompts, _, pool_hashes = tb_mod.build_disjoint_wt2_and_chat_prompts(qtok, gtok, chat50_reqs)
    assert pool_hashes["wt2_fisher_sha256"] == EXPECTED_WT2_FISH_SHA
    assert pool_hashes["chat_fisher_prompts_sha256"] == EXPECTED_CHAT_FISH_SHA
    xs_ids, xs_tags, _ = tb_mod.build_fresh_xstruct_nontest(gtok, excl_xs)
    assert len(xs_ids) == N_XS_REF and v0935.sha256_id_lists(xs_ids) == EXPECTED_XSTRUCT_FULL_SHA
    assert len({tuple(x) for x in xs_ids} & {tuple(x) for x in tr_ids}) == 0

    dropped_set = set(COMPUTE_4_CELLS)
    kept_set = set(pb_mod.ALL_14_TESTC_XSTRUCT) - dropped_set
    assert len(kept_set) == 10 and len(dropped_set) == 4
    kept_idxs = [i for i, tg in enumerate(xs_tags) if tg in kept_set]
    drop_idxs = [i for i, tg in enumerate(xs_tags) if tg in dropped_set]
    assert len(kept_idxs) == N_XS_KEPT and len(drop_idxs) == N_XS_REF - N_XS_KEPT
    xs_kept_ids = [xs_ids[i] for i in kept_idxs]
    xs_kept_sha = v0935.sha256_id_lists(xs_kept_ids)
    assert xs_kept_sha == EXPECTED_XS_KEPT_SHA, f"xs_kept SHA mismatch: {xs_kept_sha}"
    del xs_kept_ids, excl_xs

    dd = gp_mod.default_data_dir()
    _, kl_dv_raw, kl_dv_tpl, _ = old_s2.build_mixed_kl_pool(
        dd / "live_sync_frames_pack.npz", qtok, gtok,
        gp_mod.KL_POOL_TRAIN_N, gp_mod.KL_DEV_N, gp_mod.KL_MAX_LEN,
        gp_mod.SEED_KL_SAMPLE, v0935.SEED_KL_SPLIT, chat50_reqs,
    )
    del qtok
    wt2_lines = json.loads((dd / "wikitext2_raw_test.json").read_text(encoding="utf-8"))
    wt2_all = gtok.encode("\n\n".join(x for x in wt2_lines if str(x).strip()), add_special_tokens=False)
    wt2_raw = [wt2_all[i : i + gp_mod.WT2_SEQ_LEN] for i in range(0, min(len(wt2_all) - gp_mod.WT2_SEQ_LEN, gp_mod.WT2_MAX_CHUNKS * gp_mod.WT2_SEQ_LEN), gp_mod.WT2_SEQ_LEN)]
    wt2_bos = [[BOS_ID] + ch[:-1] for ch in wt2_raw]

    ans_arr = np.asarray([r["ans_tid"] for r in records], dtype=np.int64)
    cmp_arr = np.asarray([r["comp_tid"] for r in records], dtype=np.int64)
    mid_arr = np.asarray([r["mid_tid"] for r in records], dtype=np.int64)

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

    def _sum_free(replies: list[str]) -> tuple[dict[str, Any], str, np.ndarray]:
        hr = hashlib.sha256()
        for rp in replies:
            hr.update(rp.encode("utf-8", errors="replace") + b"\x00")
        tags = [
            (
                g1_mod.score_free_digit(replies[i], records[i]["ans_str"], records[i]["comp_str"], records[i]["mid_str"])
                if records[i]["is_digit"]
                else g1_mod.score_free_word(replies[i], records[i]["ans_str"], records[i]["comp_str"], records[i]["classes_str"])
            )
            for i in range(len(records))
        ]
        f_ok = np.array([1 if tg == "ans" else 0 for tg in tags], dtype=np.int8)
        out: dict[str, Any] = {}
        for sn, idxs in slice_indices.items():
            n = len(idxs)
            ca = cc = cm = cn_ = 0
            for i in idxs:
                tg = tags[i]
                if tg == "ans": ca += 1
                elif tg == "comp": cc += 1
                elif tg == "mid": cm += 1
                elif tg in ("no_number", "no_match"): cn_ += 1
            rec: dict[str, Any] = {
                "acc": round(ca / n, 5),
                "said_comp": round(cc / n, 5),
                "said_other": round((n - ca - cc) / n, 5),
                "no_parse_rate": round(cn_ / n, 5),
            }
            if records[idxs[0]]["mid_str"] is not None:
                rec["said_mid"] = round(cm / n, 5)
            out[sn] = rec
        for dt in ("s2a", "s3a", "lk2_fresh", "lk3_fresh"):
            ks = [k for k in slice_indices if k.startswith(f"{dt}:")]
            out[f"{dt}:all_1280"] = {k: round(float(np.mean([out[c][k] for c in ks])), 5) for k in ("acc", "said_comp", "said_other", "no_parse_rate")}
        return out, hr.hexdigest(), f_ok

    print(f"[MODEL] Loading google/gemma-4-E2B-it@{REV_E2B_IT[:12]} (TF32=False, 3 arms s101)...", flush=True)
    model, lm, _layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    sc_val = float(softcap)
    assert abs(sc_val - 30.0) < 1e-6
    assert abs(float(pr_mod.W_XS) - (float(N_XS_REF) / float(N_TOT_REF))) < 1e-12
    assert abs(float(pr_mod.W_FLU) - (float(N_FLU_REF) / float(N_TOT_REF))) < 1e-12
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, UNION6_LAYERS)
    assert "q" in orig_snap and all(li in orig_snap["q"] for li in UNION6_LAYERS), sorted(orig_snap.keys())

    # 1. Build shared 10-cell NOCOMPUTE renormalized K-FAC across UNION6 layers (15, 24, 27, 29)
    print(
        f"[K-FAC] Building shared 10-cell NOCOMPUTE shield (xs_kept={xs_kept_sha[:12]}, 1.4x -> 35.3535% X_struct, "
        f"flu_seed={SEED_FLU_MC}, xs_seed={SEED_L_XS_MC}, M={MC_SAMPLES})...",
        flush=True,
    )
    tk0 = time.time()
    cf_tks, _, cf_cuts = s0_mod.batch_greedy_with_cutoff(model, gtok, cf_prompts, tb_mod.CHAT_FISHER_MAX_NEW, 32, dev)
    cf_full = [p + r for p, r in zip(cf_prompts, cf_tks)]
    cf_plens = [len(p) for p in cf_prompts]
    del cf_tks

    gp_mod.set_gemma_attn_impl(model, "eager")
    bw = tb_mod.cache_full_seq_prefix(lm, wt_fish, START_LAYER, dev, batch_size=8)
    bc = tb_mod.cache_full_seq_prefix(lm, cf_full, START_LAYER, dev, batch_size=8)
    A_flu, G_flu_all, fm_flu = tb_mod.accumulate_true_fisher_kfac(
        lm, W_lm, sc_val, START_LAYER, list(UNION6_LAYERS), bw, bc, cf_plens, None,
        mc_samples=MC_SAMPLES, seed=SEED_FLU_MC, dev=dev,
    )
    assert int(fm_flu["n_pos_A"]) == N_FLU_REF and int(fm_flu["n_draws_G"]) == 2 * N_FLU_REF, fm_flu
    del bw, bc, cf_full

    cx_all = tb_mod.cache_single_token_prefix(lm, xs_ids, START_LAYER, dev, batch_size=64)
    A_xs_all, _g_tmp, fm_all = tb_mod.accumulate_true_fisher_kfac(
        lm, W_lm, sc_val, START_LAYER, list(UNION6_LAYERS), [], [], [], cx_all,
        mc_samples=1, seed=SEED_L_XS_MC, dev=dev,
    )
    assert int(fm_all["n_pos_A"]) == N_XS_REF
    del _g_tmp

    cx_k = pr_mod.slice_single_token_cache(cx_all, kept_idxs)
    A_xs, G_xs_all, fm_xs = tb_mod.accumulate_true_fisher_kfac(
        lm, W_lm, sc_val, START_LAYER, list(UNION6_LAYERS), [], [], [], cx_k,
        mc_samples=MC_SAMPLES, seed=SEED_L_XS_MC, dev=dev,
    )
    assert int(fm_xs["n_pos_A"]) == N_XS_KEPT and int(fm_xs["n_draws_G"]) == 2 * N_XS_KEPT, fm_xs
    del cx_k

    cx_d = pr_mod.slice_single_token_cache(cx_all, drop_idxs)
    A_dr, _g_dr, fm_dr = tb_mod.accumulate_true_fisher_kfac(
        lm, W_lm, sc_val, START_LAYER, list(UNION6_LAYERS), [], [], [], cx_d,
        mc_samples=1, seed=SEED_L_XS_MC, dev=dev,
    )
    assert int(fm_dr["n_pos_A"]) == N_XS_REF - N_XS_KEPT
    del cx_d, cx_all, _g_dr
    gp_mod.set_gemma_attn_impl(model, "sdpa")

    G_flu = {lh: G_flu_all[lh] for lh in UNION6_HEADS}
    G_xs = {lh: G_xs_all[lh] for lh in UNION6_HEADS}
    del G_flu_all, G_xs_all

    # Algebraic A-additivity parity vs 93e324f1 (all 4 layers) + descriptive A comparison vs Item I d85a9221 (L27, L29)
    ext_ck = torch.load(ext_kp, map_location="cpu", weights_only=True)
    kfac_parity: dict[str, float] = {}
    for li in UNION6_LAYERS:
        ref_a = ext_ck["A_all"][str(li)].double()
        exact_all = (N_FLU_REF * A_flu[li].double() + N_XS_REF * A_xs_all[li].double()) / float(N_TOT_REF)
        recon_all = (N_FLU_REF * A_flu[li].double() + N_XS_KEPT * A_xs[li].double() + (N_XS_REF - N_XS_KEPT) * A_dr[li].double()) / float(N_TOT_REF)
        re_ex = float((exact_all - ref_a).norm() / ref_a.norm())
        re_rc = float((recon_all - ref_a).norm() / ref_a.norm())
        kfac_parity[f"L{li}_A_all_exact_rel_vs_93e324f1"] = float(f"{re_ex:.3e}")
        kfac_parity[f"L{li}_A_all_recon_rel_vs_93e324f1"] = float(f"{re_rc:.3e}")
        tol_r = 1e-4 if li == START_LAYER else 2e-3
        assert re_ex <= 1e-4 and re_rc <= tol_r, (li, re_ex, re_rc)
    del ext_ck, A_xs_all, A_dr

    ren_A, ren_G = pr_mod.combine_renorm_kfac(A_flu, G_flu, A_xs, G_xs, UNION6_LAYERS, UNION6_HEADS)
    del A_flu, G_flu, A_xs, G_xs, wt_fish, cf_prompts, xs_ids

    i_ck = torch.load(i_kp, map_location="cpu", weights_only=True)
    for li in (27, 29):
        ri = float((ren_A[li].double() - i_ck["A_all"][str(li)].double()).norm() / i_ck["A_all"][str(li)].double().norm())
        kfac_parity[f"L{li}_renA_rel_vs_item_i_d85a9221"] = float(f"{ri:.3e}")
        assert ri <= 5e-3, (li, ri)
    del i_ck

    psd_audit = {
        "A": {f"L{li}": tc_mod.check_sym_psd(ren_A[li], f"ren_A[{li}]") for li in UNION6_LAYERS},
        "G": {f"L{l}H{h}": tc_mod.check_sym_psd(ren_G[(l, h)], f"ren_G[{l}:{h}]") for l, h in UNION6_HEADS},
    }
    kfac_out = out_dir / "kfac_renorm_item_l_nocompute_L15_24_27_29.pt"
    kfac_meta = {
        "dropped_cells": sorted(dropped_set),
        "kept_cells": sorted(kept_set),
        "xs_kept_sha256": xs_kept_sha,
        "n_flu_pos": N_FLU_REF,
        "n_xs_kept_pos": N_XS_KEPT,
        "n_xs_dropped_pos": N_XS_REF - N_XS_KEPT,
        "per_item_weight_mult_vs_14cell": float(N_XS_REF) / float(N_XS_KEPT),
        "w_flu": float(pr_mod.W_FLU),
        "w_xstruct": float(pr_mod.W_XS),
        "flu_mc_seed": SEED_FLU_MC,
        "xs_mc_seed": SEED_L_XS_MC,
        "mc_samples": MC_SAMPLES,
        "start_layer": START_LAYER,
        "target_layers": list(UNION6_LAYERS),
        "chat_cuts": list(cf_cuts),
        "parity_checks": kfac_parity,
        "elapsed_sec": round(time.time() - tk0, 2),
    }
    old_s2.atomic_torch_save(
        kfac_out,
        {
            "A_all": {str(li): ren_A[li] for li in UNION6_LAYERS},
            "G_all": {f"{l}:{h}": ren_G[(l, h)] for l, h in UNION6_HEADS},
            "meta_json": json.dumps(kfac_meta, allow_nan=False),
        },
    )
    kfac_sha = old_s2.sha256_file(kfac_out)
    print(f"  [K-FAC PASS] {kfac_out.name} (SHA {kfac_sha[:12]}) in {kfac_meta['elapsed_sec']:.1f}s | parity={kfac_parity}", flush=True)
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Train all 3 arms sequentially (shared model & shared ren_A/ren_G)
    train_recs: dict[str, dict[str, Any]] = {}
    dp500_map: dict[str, Path] = {}
    for arm_name, mode, bsz in ARM_SPECS:
        dp100 = out_dir / f"delta_{arm_name}_step100.pt"
        dp500 = out_dir / f"delta_{arm_name}.pt"
        dp500_map[arm_name] = dp500
        train_recs[arm_name] = _train_arm(
            arm_name, mode, bsz, tr_ids, tr_ans, ren_A, ren_G,
            lm, W_lm, sc_val, orig_snap, dp100, dp500, rng_seed, dev,
        )
    del ren_A, ren_G, tr_ids, tr_ans
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Standard eval on saved step-500 Q-row dW_h deltas (0 o_proj keys asserted on load)
    cc_0, ref_chat_cache = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, sc_val, gtok, chat50_ids, dev, None)
    assert cc_0["replies_sha256"] == chat_rec["chat_cost_50"]["replies_sha256"]
    dev_ref_raw = old_s2.build_local_dev_ref_cache(lm, W_lm, sc_val, kl_dv_raw, PAD_ID, dev, batch_size=4)
    dev_ref_tpl = old_s2.build_local_dev_ref_cache(lm, W_lm, sc_val, kl_dv_tpl, PAD_ID, dev, batch_size=4)

    w8_ix = np.concatenate([np.asarray(slice_indices[c], dtype=np.int64) for c in v0935.WEAK_8_CELLS])
    t2_ix = np.concatenate([np.asarray(slice_indices[c], dtype=np.int64) for c in TABLE_2_CELLS])
    sv1_ix = np.asarray(slice_indices["scope_V1:py_nocmt"], dtype=np.int64)
    fab_ix = np.asarray(slice_indices["c2:func_arg_binding:B"], dtype=np.int64)
    aca_ix = np.asarray(slice_indices["c2:alias_chain:A"], dtype=np.int64)
    acb_ix = np.asarray(slice_indices["c2:alias_chain:B"], dtype=np.int64)
    assert len(slice_indices[TABLE_2_CELLS[0]]) == len(slice_indices[TABLE_2_CELLS[1]]) == 160
    assert len(w8_ix) == 1280 and len(aca_ix) == 160 and len(acb_ix) == 160
    unt_acb_exact = float((t1_p0[acb_ix] == ans_arr[acb_ix]).mean())
    assert abs(unt_acb_exact - float(unt_pri["c2:alias_chain:B"]["acc"])) <= 1e-5

    q_row_only_audit: dict[str, Any] = {}
    eval_recs: dict[str, dict[str, Any]] = {}
    pri_preds: dict[str, np.ndarray] = {}
    for arm_name, _, _ in ARM_SPECS:
        te = time.time()
        dp = dp500_map[arm_name]
        ck_chk = torch.load(dp, map_location="cpu", weights_only=True)
        bad_top = [k for k in ck_chk if k in ("o", "do", "o_proj", "o_heads")]
        assert not bad_top, f"Unexpected o_proj keys in {arm_name}: {bad_top}"
        assert set(ck_chk["dq"].keys()) == {f"{l}:{h}" for l, h in UNION6_HEADS}
        q_row_only_audit[arm_name] = {"top_keys": sorted(ck_chk.keys()), "dq_keys": sorted(ck_chk["dq"].keys()), "n_o_keys": 0}
        del ck_chk

        old_s2.restore_q_weights_any_hd(lm, orig_snap)
        old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dp)
        iv = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(UNION6_HEADS))
        assert iv["untargeted_q_o_and_donor_k_exact_match"] is True

        t1_p, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, sc_val, pri_ids, PAD_ID, all_cls, batch_size=32)
        t1_p_i = t1_p.astype(np.int64)
        sc_p = _sum_st(t1_p)
        t1_r, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, sc_val, raw_ids, PAD_ID, all_cls, batch_size=32)
        sc_r = _sum_st(t1_r)
        t1_q, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, sc_val, qn_ids, PAD_ID, all_cls, batch_size=32)
        sc_q = _sum_st(t1_q)
        rep_f = g1_mod.batch_greedy_generate_gemma(model, gtok, fre_ids, max_new_tokens=16, batch_size=64, device=dev)
        sc_f, fre_sha, _f_ok = _sum_free(rep_f)
        del rep_f

        w_raw = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, sc_val, wt2_raw, 64))
        w_bos = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, sc_val, wt2_bos, 64))
        d_wbos = w_bos - u_wt2_bos
        d_wraw = w_raw - u_wt2_raw
        dk_r = float(old_s2.eval_dev_kl_gemma(lm, W_lm, sc_val, dev_ref_raw, dev))
        dk_t = float(old_s2.eval_dev_kl_gemma(lm, W_lm, sc_val, dev_ref_tpl, dev))
        old_s2.restore_q_weights_any_hd(lm, orig_snap)

        cb = v0935.evaluate_cost_bars(unt_pri, [sc_p], [d_wbos], u_wt2_bos)
        fdict = {"primary": sc_p, "raw": sc_r, "free": sc_f, "q_near": sc_q}
        aggs = {fm: v0935.compute_aggregates(sc) for fm, sc in fdict.items()}
        tbl2_exact = float((t1_p_i[t2_ix] == ans_arr[t2_ix]).mean())
        sv1_exact = float((t1_p_i[sv1_ix] == ans_arr[sv1_ix]).mean())
        fab_exact = float((t1_p_i[fab_ix] == ans_arr[fab_ix]).mean())
        acb_exact = float((t1_p_i[acb_ix] == ans_arr[acb_ix]).mean())
        acb_drop_exact = unt_acb_exact - acb_exact

        eval_recs[arm_name] = {
            "forms": fdict,
            "aggregates_by_form": aggs,
            "table_rows_2_by_form": {fm: round(0.5 * (sc[TABLE_2_CELLS[0]]["acc"] + sc[TABLE_2_CELLS[1]]["acc"]), 6) for fm, sc in fdict.items()},
            "scope_V1_py_nocmt_by_form": {fm: sc["scope_V1:py_nocmt"]["acc"] for fm, sc in fdict.items()},
            "fab_B_by_form": {fm: sc["c2:func_arg_binding:B"]["acc"] for fm, sc in fdict.items()},
            "ac_A_by_form": {fm: sc["c2:alias_chain:A"]["acc"] for fm, sc in fdict.items()},
            "ac_B_by_form": {fm: sc["c2:alias_chain:B"]["acc"] for fm, sc in fdict.items()},
            "table_rows_2_primary_exact": tbl2_exact,
            "scope_V1_py_nocmt_primary_exact": sv1_exact,
            "fab_B_primary_exact": fab_exact,
            "acB_primary_exact": acb_exact,
            "acB_raw_drop": round(acb_drop_exact, 6),
            "acB_raw_drop_exact": acb_drop_exact,
            "acA_raw_drop_primary": round(float(unt_pri["c2:alias_chain:A"]["acc"]) - float(sc_p["c2:alias_chain:A"]["acc"]), 6),
            "acB_drop_raw_form_companion": round(float(unt_raw_form["c2:alias_chain:B"]["acc"]) - float(sc_r["c2:alias_chain:B"]["acc"]), 6),
            "wt2_bos_nll": round(w_bos, 6),
            "dWT2_with_BOS": round(d_wbos, 6),
            "wt2_raw_nll": round(w_raw, 6),
            "dWT2_without_BOS": round(d_wraw, 6),
            "dev_kl_raw_bos": round(dk_r, 6),
            "dev_kl_template": round(dk_t, 6),
            "free_replies_sha256": fre_sha,
            "n_missed_cost_bars": int(cb["n_missed_cost_bars"]),
            "missed_labels": list(cb["distinct_missed_labels"]),
            "cost_bars_full": cb,
            "elapsed_eval_sec": round(time.time() - te, 2),
        }
        pri_preds[arm_name] = t1_p_i
        print(
            f"  [EVAL {arm_name}] priW8={aggs['primary']['WEAK_8']:.5f} freeW8={aggs['free']['WEAK_8']:.5f} "
            f"tbl2={tbl2_exact:.4f} sV1={sv1_exact:.4f} fabB={fab_exact:.4f} "
            f"acA={sc_p['c2:alias_chain:A']['acc']:.4f} acB={acb_exact:.4f} (drop={acb_drop_exact:+.4f}) "
            f"miss={cb['n_missed_cost_bars']} ({cb['distinct_missed_labels']}) dWTb={d_wbos:+.5f} dWTr={d_wraw:+.5f}",
            flush=True,
        )

    del dev_ref_raw, dev_ref_tpl
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Primary IEEE fp32 L15-tail chat50 KL + teacher-forced id48 (89851fa protocol, allow_tf32=False)
    print("\n[FP32 CHAT50] Building shared L15 IEEE fp32 tail (allow_tf32=False)...", flush=True)
    ctx = c50_mod.build_chat50_fp32_context(
        model, lm, W_lm, sc_val, gtok, chat50_ids, ref_chat_cache,
        UNION6_LAYERS, START_LAYER, dev, batch_size=10,
    )
    del ref_chat_cache
    z_c50 = c50_mod.eval_chat50_fp32_cached(ctx, lm, {}, dev, scale=0.0)
    assert float(z_c50["mean_kl_first32_full_vocab"]) == 0.0 and float(z_c50["frac_identical_tok_seq_48"]) == 1.0
    t3_ck = torch.load(t3_p, map_location="cpu", weights_only=True)
    assert not any(k in ("o", "do", "o_proj", "o_heads") for k in t3_ck)
    t3_dq = {tuple(map(int, k.split(":"))): v for k, v in t3_ck["dq"].items()}
    assert {l for l, _ in t3_dq}.issubset(set(UNION6_LAYERS))
    q_row_only_audit["S_HEAD_TOP3_s101_anchor"] = {"dq_keys": sorted(t3_ck["dq"].keys()), "n_o_keys": 0}
    r_t3 = c50_mod.eval_chat50_fp32_cached(ctx, lm, t3_dq, dev, scale=1.0)
    t3_kl = float(r_t3["mean_kl_first32_full_vocab"])
    t3_diff = abs(t3_kl - EXPECTED_TOP3_S101_FP32_KL)
    assert t3_diff < 1e-10, (t3_kl, t3_diff)
    del t3_ck, t3_dq, z_c50, r_t3

    fp32_map: dict[str, dict[str, Any]] = {}
    for arm_name, _, _ in ARM_SPECS:
        ck = torch.load(dp500_map[arm_name], map_location="cpu", weights_only=True)
        dq = {tuple(map(int, k.split(":"))): v for k, v in ck["dq"].items()}
        r_f = c50_mod.eval_chat50_fp32_cached(ctx, lm, dq, dev, scale=1.0)
        del ck, dq
        fp32_map[arm_name] = r_f
        eval_recs[arm_name]["fp32_kl"] = float(r_f["mean_kl_first32_full_vocab"])
        eval_recs[arm_name]["chat50_fp32_primary"] = r_f
        print(
            f"  [FP32 {arm_name}] KL={float(r_f['mean_kl_first32_full_vocab']):.6e} "
            f"id48={float(r_f['frac_identical_tok_seq_48']):.4f}",
            flush=True,
        )

    c50_mod.release_chat50_fp32_context(ctx)
    del ctx, orig_snap, W_lm, lm_head, _norm, _layers, lm, model, softcap
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    resid_mb = round(torch.cuda.memory_allocated(dev) / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB"

    # 5. Held-out alias_chain 7-class errors + paired McNemar/bootstrap (SEED_L_BOOT = 20262762)
    ac_7class: dict[str, dict[str, Any]] = {}
    for cn in ("c2:alias_chain:A", "c2:alias_chain:B"):
        ix = np.asarray(slice_indices[cn], dtype=np.int64)
        fm = cn.split(":")[-1]
        pm = [s4_mod.parse_alias_chain(raw_prompts[i], fm, str(records[i]["ans_str"]), str(records[i]["comp_str"])) for i in ix]
        ac_7class[cn] = {
            "untouched": s4_mod.classify_alias_chain_7class(t1_p0[ix], pm, tid_to_digit)["frac_of_all"],
            **{
                arm_name: s4_mod.classify_alias_chain_7class(pri_preds[arm_name][ix], pm, tid_to_digit)
                for arm_name, _, _ in ARM_SPECS
            },
        }

    brng = np.random.default_rng(SEED_L_BOOT)
    l1_nm, l2_nm, l3_nm = (ARM_SPECS[0][0], ARM_SPECS[1][0], ARM_SPECS[2][0])
    paired_tests = {}
    for pair_key, na, nb, la, lb in [
        ("L2_vs_L1", l2_nm, l1_nm, "L2", "L1"),
        ("L3_vs_L1", l3_nm, l1_nm, "L3", "L1"),
        ("L3_vs_L2", l3_nm, l2_nm, "L3", "L2"),
    ]:
        paired_tests[pair_key] = {
            "ac_B_primary_n160": paired_mcnemar_and_boot(pri_preds[na][acb_ix] == ans_arr[acb_ix], pri_preds[nb][acb_ix] == ans_arr[acb_ix], brng, la, lb),
            "ac_A_primary_n160": paired_mcnemar_and_boot(pri_preds[na][aca_ix] == ans_arr[aca_ix], pri_preds[nb][aca_ix] == ans_arr[aca_ix], brng, la, lb),
            "table_rows_2_primary_n320": paired_mcnemar_and_boot(pri_preds[na][t2_ix] == ans_arr[t2_ix], pri_preds[nb][t2_ix] == ans_arr[t2_ix], brng, la, lb),
            "WEAK_8_primary_n1280": paired_mcnemar_and_boot(pri_preds[na][w8_ix] == ans_arr[w8_ix], pri_preds[nb][w8_ix] == ans_arr[w8_ix], brng, la, lb),
        }

    lbl_l2 = classify_oftv2_label(eval_recs[l2_nm], eval_recs[l1_nm])
    lbl_l3 = classify_oftv2_label(eval_recs[l3_nm], eval_recs[l1_nm])
    ref_sc = score_referee_item_l(eval_recs[l1_nm], eval_recs[l2_nm], eval_recs[l3_nm], lbl_l2)

    report = {
        "status": "OK",
        "experiment": "item_l_oftv2_stripped_shield_s101",
        "authority_ref": "AUTHOR'S NOTE 2026-12-08 07:05 PT Item L",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "disclaimer": (
            "Exploratory 1-seed stripped-shield diagnostic (authorized exception to 14-cell rule per 07:05 PT; "
            "0 paper/ diffs; zero raw text stored)."
        ),
        "wording_caveat_0705pt": WORDING_CAVEAT_L,
        "zero_text_stored": True,
        "code_executed": False,
        "q_row_only_deltas_asserted": True,
        "q_row_only_load_audit": q_row_only_audit,
        "allow_tf32": False,
        "seeds": {
            "train_seed": SEED,
            "train_rng_seed": rng_seed,
            "flu_mc_seed": SEED_FLU_MC,
            "xs_mc_seed": SEED_L_XS_MC,
            "boot_seed": SEED_L_BOOT,
            "n_boot": N_BOOT,
        },
        "hyperparams": {
            "mix": "BROAD_9600",
            "mix_sha256": EXPECTED_BROAD_MIX_SHA,
            "steps": FROZEN_STEPS,
            "early_step": EARLY_STEP,
            "mu": FROZEN_MU,
            "mu_aggregation": "summed_over_6_heads",
            "lambda_kl": FROZEN_LAMBDA_KL,
            "lr": gp_mod.LR,
            "weight_decay": gp_mod.WEIGHT_DECAY,
            "warmup": gp_mod.WARMUP,
            "grad_accum": gp_mod.GRAD_ACCUM,
            "microbatch": gp_mod.LOOKUP_MB,
            "grad_clip": gp_mod.GRAD_CLIP,
            "cayley_dtype": "float64",
        },
        "upstream_hashes": {
            "shead_kfac_ext_93e324f1": EXPECTED_EXT_KFAC_SHA,
            "item_i_kfac_d85a9221": EXPECTED_ITEM_I_KFAC_SHA,
            "kfac_renorm_item_l": kfac_sha,
            "xs_kept_nocompute": xs_kept_sha,
            "chat50_fp32_report": EXPECTED_CHAT50_FP32_SHA,
            "top3_s101_delta": EXPECTED_TOP3_S101_SHA,
            "pool_hashes": pool_hashes,
        },
        "kfac_renorm_meta": {k: v for k, v in kfac_meta.items() if k != "chat_cuts"},
        "kfac_psd_audit": psd_audit,
        "fp32_chat50_parity": {
            "ZERO_CONTROL_kl": 0.0,
            "ZERO_CONTROL_id48": 1.0,
            "S_HEAD_TOP3_s101_kl": t3_kl,
            "S_HEAD_TOP3_s101_abs_diff_vs_89851fa": float(f"{t3_diff:.3e}"),
        },
        "untouched_reference": {
            "wt2_bos_nll": u_wt2_bos,
            "wt2_raw_nll": u_wt2_raw,
            "ac_A_primary": unt_pri["c2:alias_chain:A"]["acc"],
            "ac_B_primary": unt_pri["c2:alias_chain:B"]["acc"],
            "fab_B_primary": unt_pri["c2:func_arg_binding:B"]["acc"],
        },
        "labels": {"L2_b64": lbl_l2, "L3_b768": lbl_l3},
        "referee_scorecard_0705pt": ref_sc,
        "paired_mcnemar_and_boot": paired_tests,
        "alias_chain_7class_primary": ac_7class,
        "training": train_recs,
        "evaluation": eval_recs,
        "env": {"python": platform.python_version()},
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": round(time.time() - t0_all, 2),
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }
    json.dumps(report, allow_nan=False)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    old_s2.atomic_write_json(rep_path, report)
    rep_sha = old_s2.sha256_file(rep_path)
    print(
        f"\n[DONE ITEM L] {rep_path.name} ({rep_path.stat().st_size} B, SHA={rep_sha}) "
        f"in {report['elapsed_sec']:.1f}s | L2={lbl_l2['label']} L3={lbl_l3['label']} | "
        f"ref={ref_sc['score_str']} | post_vram={resid_mb:.2f} MB",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Item L: OFTv2 stripped-shield test (s101, L1/L2/L3, 07:05 PT).")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--report-path", default="")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
